"""Live model-driven execution loop — shared by the CLI and the API server.

Drives an OAS ScriptTask instance with the distilled policy: screenshot ->
symbolic state -> predict -> execute. Emits structured events to a sink and
honours a stop flag, so the same loop serves `run_task.py --execute` and
the HTTP service (server/runs.py) without duplication.

Safety rails (identical in both front-ends):
- conf < threshold -> backoff to (task, page) majority action
- unknown label (no matching asset) -> skip and count
- same (page, action) STUCK_LIMIT times -> circuit breaker stop
- stop_event checked every iteration (API stop button)

Vision page fusion (trace/vision_page.py, see there for semantics): when
TOMOE_VISION_PAGE_URL is set, every iteration's page is cross-checked by
the local page classifier and merged into the Pair. Service off / slow /
error -> the symbolic page is kept unchanged, so this can be enabled or
disabled without touching the loop code.
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .vision_page import VisionPage, encode_png  # noqa: F401 (used in run())

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
STUCK_LIMIT = 10
CONF = 0.7
# Transition settle: wait for a stable non-null page after clicks before
# handing the frame to the model. Does NOT lower CONF.
SETTLE_NEED = 3          # consecutive identical non-null page reads
SETTLE_SLEEP_S = 0.35    # pause between settle polls
SETTLE_MAX_POLLS = 14    # ~5s upper bound per transition
# Static menu pages measured with <6% identification flapping over 48h of live runs
# (vs 28-66% on battle/reward/prepare pages) only need 2 consecutive identical reads.
# Saves one ~1.1s poll per transition on the most frequent pages. Override via
# TOMOE_SETTLE_FAST_NEED (set to 3 to disable).
SETTLE_FAST_PAGES = frozenset({
    "page_main", "page_exploration", "page_kekkai_toppa", "page_realm_raid",
    "page_area_boss", "page_town", "page_guild_realm", "page_guild_realm_growth",
    "page_wanted", "page_activity", "page_demon_encounter", "page_draft_duel",
})


def settle_need_for(page) -> int:
    if page in SETTLE_FAST_PAGES:
        try:
            return max(1, min(SETTLE_NEED, int(os.environ.get("TOMOE_SETTLE_FAST_NEED", "2"))))
        except ValueError:
            return 2
    return SETTLE_NEED
TRANSITION_NULL_WAITS = 6  # extra null-page waits that are not abstain
# After OAS click-verify blocks a label (or RuleImage not appear), ban that
# label for a few steps so the model/backoff can try battle/filter instead.
# Does NOT lower CONF.
CLICK_COOLDOWN_STEPS = 4


class LiveRunner:
    def __init__(self, task: str, oas_repo, config_name: str = "tomoe1",
                 model=None, sink=None, stop_event=None, task_factory=None,
                 state_provider=None, continue_on_abstain: bool = False,
                 circuit_breaker: bool = True, unsupported_limit: int = 20,
                 device_backend=None):
        self.task = task
        self.oas_repo = Path(oas_repo)
        self.config_name = config_name
        self.sink = sink or (lambda ev: None)
        self.stop_event = stop_event or threading.Event()
        self.model = model
        self.script = None
        self.runner = None
        # task_factory(script) -> task instance; injected for replay-live
        # validation (fake device), None for production.
        self.task_factory = task_factory
        # state_provider(i) -> Pair: injected by replay-live to teacher-force
        # the recorded state (validates execution without state drift).
        self.state_provider = state_provider
        # production: an abstention STOPS the run (rules take over).
        # replay-live: keep going with the model's best guess so the whole
        # machinery path is exercised (counted as "low_conf").
        self.continue_on_abstain = continue_on_abstain
        # circuit_breaker: stop after STUCK_LIMIT identical (page, action)
        # pairs. Meaningful only in closed loop — teacher-forced replay
        # legitimately repeats the same click (e.g. claiming N rewards).
        self.circuit_breaker = circuit_breaker
        self.unsupported_limit = unsupported_limit
        # De-OAS: optional standalone device (screenshot/tap). Default None keeps
        # OAS Script/ScriptTask. Set device_backend="standalone" or env
        # TOMOE_DEVICE_BACKEND=standalone, then call attach_standalone_device().
        # Full native loop lives in standalone.native_runner.NativePlayLoop —
        # do not route Demon/Hunt through it until prefer/stop migrate.
        self.device_backend = device_backend or os.environ.get("TOMOE_DEVICE_BACKEND")
        self.standalone_device = None
        # vision page fusion: off unless TOMOE_VISION_PAGE_URL is set
        # (trace/vision_page.py; service side: vision/page_server.py)
        self.vision = VisionPage()
        self.stats = {"actions": 0, "backoff": 0, "abstain": 0,
                      "unsupported": 0, "random_taps": 0, "settlement": 0,
                      "low_conf": 0, "vision_agree": 0, "vision_fill": 0,
                      "vision_override": 0, "vision_unavailable": 0,
                      "transition_settles": 0, "transition_waits": 0,
                      "rule_page_fills": 0, "click_cooldowns": 0}
        self._click_cooldown = {}  # label -> remaining steps
        # AreaBoss: after detail FIRE is proven inert, close and try next battle.
        self._ab_invalid_fire = False
        self._ab_tried_battles = set()  # e.g. {"RES_BATTLE_1"}
        self._ab_current_battle = None
        self._ab_fire_nochange = 0  # consecutive FIRE that left us on detail
        self._ab_rotate_battles = False
        # KekkaiUtilize: OCR 育成 entry no-change / success latch.
        self._ku_shiki_nochange = 0
        self._ku_done_reason = None  # utilize_list / already_carded / no_cards
        # Optional seed so a short run can resume after known-invalid slots
        # without blind taps. File: data/ab_tried_seed.txt  (comma/semicolon)
        # or env TOMOE_AB_TRIED=RES_BATTLE_1,RES_BATTLE_2
        seed = os.environ.get("TOMOE_AB_TRIED", "").strip()
        if not seed:
            seed_path = Path(__file__).resolve().parents[1] / "data" / "ab_tried_seed.txt"
            try:
                if seed_path.is_file():
                    seed = seed_path.read_text(encoding="utf-8").strip()
            except Exception:
                seed = ""
        if seed:
            parts = []
            for chunk in seed.replace(";", ",").split(","):
                name = chunk.strip()
                if not name:
                    continue
                if name.startswith("click:"):
                    name = name.split(":", 1)[-1]
                parts.append(name)
            self._ab_tried_battles = set(parts)
            self._ab_rotate_battles = True
            self.stats["seed_tried"] = sorted(self._ab_tried_battles)
        if os.environ.get("TOMOE_AB_ROTATE", "").strip() in ("1", "true", "TRUE", "yes"):
            self._ab_rotate_battles = True
        self.stats.setdefault("invalid_fire", 0)
        self.stats.setdefault("battle_switches", 0)

    # ---- events ----
    def _emit(self, **ev):
        ev.setdefault("ts", time.time())
        try:
            self.sink(ev)
        except Exception:
            pass  # a broken sink must never kill a live run

    def attach_standalone_device(self, profile_name: str | None = None, *, read_only: bool = False):
        """Inject standalone Adb screenshot/tap without replacing OAS ScriptTask.

        Safe for diagnostics / gradual De-OAS. Does not alter Demon/Hunt prefer
        paths. For a Script-free loop use standalone.native_runner.NativePlayLoop.
        """
        from standalone.native_runner import live_runner_standalone_bridge
        return live_runner_standalone_bridge(
            self, profile_name or self.config_name, read_only=read_only)

    def standalone_screenshot(self):
        if self.standalone_device is None:
            self.attach_standalone_device()
        return self.standalone_device.screenshot()

    def standalone_tap(self, x: int, y: int):
        if self.standalone_device is None:
            self.attach_standalone_device(read_only=False)
        return self.standalone_device.tap(int(x), int(y))

    # ---- setup ----
    def _load_task_module(self):
        task_py = self.oas_repo / "tasks" / self.task / "script_task.py"
        if task_py.is_file():
            task_file = task_py
        else:
            task_pyc = task_py.with_suffix(".pyc")
            if task_pyc.is_file():
                task_file = task_pyc
            else:
                raise FileNotFoundError(
                    f"Missing OAS task script: neither {task_py} nor {task_pyc} exists"
                )
        spec = importlib.util.spec_from_file_location(
            f"live_task_{self.task}", task_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load OAS task spec from {task_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _setup(self):
        os.chdir(self.oas_repo)
        os.environ.setdefault("TOMOE_WORKER_RAISE_INIT_ERROR", "1")
        if str(self.oas_repo) not in sys.path:
            sys.path.insert(0, str(self.oas_repo))
        from script import Script
        self.script = Script(self.config_name)
        if self.task_factory is not None:
            self.runner = self.task_factory(self.script)
        else:
            mod = self._load_task_module()
            self.runner = mod.ScriptTask(config=self.script.config,
                                         device=self.script.device)
        # Timed / countdown PvP tasks must not block inside Control.click()
        # for randomized human-click session rests.
        if self.task in ("DraftDuel", "Chess", "Duel"):
            _dev = getattr(self.runner, "device", None)
            if _dev is not None:
                _dev._time_critical_clicks = True
        # End-to-end visual+CfC trajectory recorder & small-model-primary runtime.
        self._e2e_recorder = None
        self._e2e_runtime = None
        try:
            from e2e_policy.recorder import TrajectoryRecorder, should_record_task
            from e2e_policy.runtime import E2EPolicyRuntime, resolve_e2e_checkpoint

            _dev = getattr(self.runner, "device", None)
            if _dev is not None and should_record_task(self.task):
                self._e2e_recorder = TrajectoryRecorder(
                    task=self.task,
                    config=self.config_name,
                )
                _dev._e2e_recorder = self._e2e_recorder
            _ckpt, _e2e_mode = resolve_e2e_checkpoint(self.task)
            if _ckpt is not None:
                self._e2e_runtime = E2EPolicyRuntime(_ckpt, self.task)
                if self._e2e_recorder is not None:
                    self._e2e_recorder.on_external_action = (
                        lambda k, x1, y1, x2, y2, ch, _rt=self._e2e_runtime: _rt.observe_external_action(
                            k, x1, y1, x2, y2, changed=ch
                        )
                    )
                self._emit(
                    type="e2e_policy_ready",
                    task=self.task,
                    checkpoint=str(_ckpt),
                    mode=_e2e_mode,
                    device=str(self._e2e_runtime.device),
                )
            elif self._e2e_recorder is not None:
                # Not promoted yet: run the small model silently in shadow mode so every
                # executed step yields an on-policy accuracy sample (never executed).
                from e2e_policy.shadow import ShadowEvaluator, resolve_shadow_checkpoint, shadow_enabled

                _sh_ckpt = resolve_shadow_checkpoint(self.task) if shadow_enabled() else None
                if _sh_ckpt is not None:
                    self._e2e_recorder.shadow = ShadowEvaluator(_sh_ckpt, self.task)
                    self._emit(type="e2e_shadow_ready", task=self.task, checkpoint=str(_sh_ckpt))
        except Exception:
            pass
        # Pets: default courtyard I_PET_HOUSE may miss active skin; bind first
        # costume variant that appears so prefer/execute can enter 小屋.
        # Collective / touch-fish overlays can sit on shrine/guild; expose
        # their RuleImages so latch/prefer work outside CollectiveMissions.
        if getattr(self, "runner", None):
            try:
                from tasks.CollectiveMissions.assets import CollectiveMissionsAssets as _CM
                for _nm in ("I_CM_CLOSE", "I_CM_RECORDS", "I_CM_SWITCH",
                            "I_CM_CM", "I_CM_PRESENT", "I_CM_GET_REWARD",
                            "I_CM_REWARDS", "I_CM_SHRINE", "I_CM_MATTER",
                            "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4",
                            "I_FEED_SUBMIT", "I_SL_SUBMIT", "I_FEED_HEAP",
                            "C_CM_1", "C_CM_2", "C_CM_3"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_CM, _nm):
                        setattr(self.runner, _nm, getattr(_CM, _nm))
            except Exception:
                pass
            try:
                from tasks.WeeklyTrifles.assets import WeeklyTriflesAssets as _WT
                for _nm in ("I_CHECK_TOUCH_FISH", "I_GUILD_GOTO_TF",
                            "I_WT_OPEN_FOLD_WINDOW", "I_WT_FOLD_WINDOW",
                            "I_WT_HAPPY_GET", "I_WT_SAVE_ALL",
                            "I_WT_TF_CONFIRM", "I_WT_TF_GOTO_MAIN",
                            "I_WT_TF_SAVE_SUCCESS", "I_WT_LAST_SAVE"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_WT, _nm):
                        setattr(self.runner, _nm, getattr(_WT, _nm))
            except Exception:
                pass
            try:
                from tasks.WeeklyPurchase.assets import WeeklyPurchaseAssets as _WP
                for _nm in ("I_S_SUMMON_TO_SHRINE", "I_S_NEXT_PERIOD",
                            "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT", "I_E_EXIT_CANCEL",
                            "I_UI_CONFIRM_YES",
                            "I_S_TOKEN_PAY", "I_S_WHITE_FOUR", "I_S_WHITE_FIVE",
                            "I_S_BLACK", "I_S_BUY_WHITE_FOUR", "I_S_BUY_WHITE_FIVE",
                            "I_S_BUY_BLACK", "I_S_CONFIRM_WHITE_FOUR",
                            "I_S_CONFIRM_WHITE_FIVE", "I_S_CONFIRM_BLACK",
                            "I_S_BUY_UP", "I_S_CHECK_WHITE_FOUR",
                            "I_S_CHECK_WHITE_FIVE", "I_S_BUY_WHITE_FIVE"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_WP, _nm):
                        setattr(self.runner, _nm, getattr(_WP, _nm))
            except Exception:
                pass
            try:
                from tasks.DailyTrifles.assets import DailyTriflesAssets as _DT
                for _nm in ("I_ENTER_COURTYARD_AFFAIRS", "I_CHECK_COURTYARD_AFFAIRS",
                            "I_DT_COURTYARD_BACK", "I_ONE_COMPLETE", "I_HARVEST_MAIL", "I_HARVEST_MAIL_ALL",
                            "I_HARVEST_MAIL_CONFIRM", "I_READ_ALL_MAIL",
                            "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2", "I_UI_CONFIRM_YES",
                            "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT",
                            "I_ONE_CLICK_BLESS", "I_CLICK_BLESS", "I_ROOM_GIFT",
                            "I_GIFT_SIGN", "I_ENTER_DAILY", "I_UI_REWARD"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_DT, _nm):
                        setattr(self.runner, _nm, getattr(_DT, _nm))
            except Exception:
                pass
            try:
                from tasks.GlobalGame.assets import GlobalGameAssets as _GG
                for _nm in ("I_CHAT_CLOSE_BUTTON",):
                    if getattr(self.runner, _nm, None) is None and hasattr(_GG, _nm):
                        setattr(self.runner, _nm, getattr(_GG, _nm))
            except Exception:
                pass
            try:
                from tasks.GameUi.assets import GameUiAssets as _GUI
                for _nm in ("I_UI_BACK_CIRCLE", "I_UI_BACK_RED", "I_UI_BACK_YELLOW",
                            "I_UI_BACK_BLUE", "UI_UI_BACK_CIRCLE", "UI_UI_BACK_RED"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_GUI, _nm):
                        setattr(self.runner, _nm, getattr(_GUI, _nm))
            except Exception:
                pass
            try:
                from tasks.Restart.assets import RestartAssets as _RS
                for _nm in ("I_HARVEST_CHAT_CLOSE",):
                    if getattr(self.runner, _nm, None) is None and hasattr(_RS, _nm):
                        setattr(self.runner, _nm, getattr(_RS, _nm))
            except Exception:
                pass
            try:
                from tasks.WantedQuests.assets import WantedQuestsAssets as _WQ
                for _nm in ("I_WQ_SEAL", "I_WQ_DONE", "I_WQ_BOX",
                            "I_TRACE_ENABLE", "I_TRACE_DISABLE",
                            "I_TRACE_TRUE", "I_TRACE_FALSE",
                            "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4",
                            "I_WQC_FIRE", "I_WQSE_FIRE", "I_WQSE_SPECIAL_FIRE",
                            "I_WQC_LOCK", "I_WQC_UNLOCK", "I_WQ_CHECK_TASK",
                            "C_SPECIAL_MAIN"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_WQ, _nm):
                        setattr(self.runner, _nm, getattr(_WQ, _nm))
            except Exception:
                pass
            try:
                from tasks.RyouToppa.assets import RyouToppaAssets as _RT
                for _nm in ("I_RYOU_TOPPA", "I_SELECT_RYOU_BUTTON",
                            "I_START_TOPPA_BUTTON", "I_RYOU_REWARD",
                            "I_RYOU_REWARD_90"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_RT, _nm):
                        setattr(self.runner, _nm, getattr(_RT, _nm))
            except Exception:
                pass
            try:
                from tasks.RealmRaid.assets import RealmRaidAssets as _RR
                for _nm in ("I_FIRE", "I_FIRE_AGAIN", "I_FRESH", "I_LOCK",
                            "I_LOCK_2", "I_MEDAL_0", "I_MEDAL_1", "I_MEDAL_2",
                            "I_MEDAL_3", "I_MEDAL_4", "I_MEDAL_5",
                            "I_CHECK_REALM_RAID", "C_PARTITION_1",
                            "C_PARTITION_2", "C_PARTITION_3", "C_PARTITION_4",
                            "C_PARTITION_5", "C_PARTITION_6"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_RR, _nm):
                        setattr(self.runner, _nm, getattr(_RR, _nm))
            except Exception:
                pass
            try:
                from tasks.Sougenbi.assets import SougenbiAssets as _SG
                for _nm in ("I_S_SOUGENBI", "I_S_CHECK_SOUGENBI", "I_S_FIRE",
                            "I_S_FIRE_GREED", "I_S_FIRE_ANGER", "I_S_FIRE_FOOLERY"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_SG, _nm):
                        setattr(self.runner, _nm, getattr(_SG, _nm))
            except Exception:
                pass
            try:
                from tasks.AbyssShadows.assets import AbyssShadowsAssets as _AS
                for _nm in ("I_CHECK_ABYSS", "I_ABYSS_SHADOWS", "I_CHECK_FINISH",
                            "I_ABYSS_FIRE", "I_CHECK_SHENSHE", "I_ABYSS_NAVIGATION"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_AS, _nm):
                        setattr(self.runner, _nm, getattr(_AS, _nm))
            except Exception:
                pass
            try:
                from tasks.Secret.assets import SecretAssets as _SE
                for _nm in ("I_SE_ENTER", "I_SE_FIRE", "I_SE_PLACEMENT",
                            "I_SE_FINISHED_1", "I_SE_BATTLE_WIN"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_SE, _nm):
                        setattr(self.runner, _nm, getattr(_SE, _nm))
            except Exception:
                pass
            try:
                from tasks.GoryouRealm.assets import GoryouRealmAssets as _GR
                for _nm in ("I_GR_FIRE", "I_GR_LOCK", "I_GR_UNLOCK"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_GR, _nm):
                        setattr(self.runner, _nm, getattr(_GR, _nm))
            except Exception:
                pass
            try:
                from tasks.BondlingFairyland.assets import BondlingFairylandAssets as _BF
                for _nm in ("I_BF_SEARSH", "I_BF_STORE", "I_BF_RECORDS",
                            "I_BF_LOCK", "I_BF_UNLOCK", "I_BALL_FIRE",
                            "I_CHECK_AREA", "I_BALL_AREA"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_BF, _nm):
                        setattr(self.runner, _nm, getattr(_BF, _nm))
            except Exception:
                pass
            try:
                from tasks.Orochi.assets import OrochiAssets as _OR
                for _nm in ("I_OROCHI", "I_FORM_TEAM", "I_OROCHI_FIRE",
                            "I_OROCHI_WILD_FIRE", "I_OROCHI_LOCK",
                            "I_OROCHI_UNLOCK", "I_OROCHI_CHECK_10",
                            "I_OROCHI_CHECK_11", "I_OROCHI_CHECK_12",
                            "I_OROCHI_CHECK_13", "I_PET_PRESENT"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_OR, _nm):
                        setattr(self.runner, _nm, getattr(_OR, _nm))
            except Exception:
                pass
            try:
                from tasks.EvoZone.assets import EvoZoneAssets as _EZ
                for _nm in ("I_FORM_TEAM", "I_EVOZONE_FIRE", "I_EVOZONE_LOCK",
                            "I_EVOZONE_UNLOCK", "I_FIRE_KIRIN", "I_WIND_KIRIN",
                            "I_WATER_KIRIN", "I_LIGHTNING_KIRIN",
                            "I_PET_PRESENT"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_EZ, _nm):
                        setattr(self.runner, _nm, getattr(_EZ, _nm))
            except Exception:
                pass
            try:
                from tasks.Exploration.assets import ExplorationAssets as _EX
                for _nm in ("I_E_EXPLORATION_OPEN", "I_E_EXPLORATION_CLICK",
                            "I_E_SURE_BUTTON", "I_NORMAL_BATTLE_BUTTON",
                            "I_BOSS_BATTLE_BUTTON", "I_BATTLE_START",
                            "I_BATTLE_REWARD", "I_EXPLORATION_TITLE",
                            "I_RED_CLOSE", "I_GET_REWARD",
                            "I_E_OPEN_FOLDER", "I_EXP_CREATE_ENSURE",
                            "O_E_EXPLORATION_LEVEL_NUMBER",
                            "S_SWIPE_LEVEL_UP", "S_SWIPE_LEVEL_DOWN",
                            "I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON",
                            "I_E_AUTO_ROTATE_OFF",
                            "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT",
                            "I_E_EXIT_CANCEL"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_EX, _nm):
                        setattr(self.runner, _nm, getattr(_EX, _nm))
            except Exception:
                pass
            try:
                from tasks.Component.GeneralRoom.assets import GeneralRoomAssets as _GRM
                for _nm in ("I_CREATE_ROOM", "I_CREATE_ENSURE", "I_CREATE_ENSURE_2",
                            "I_ENSURE_PUBLIC", "I_ENSURE_PRIVATE",
                            "I_GR_BACK_YELLOW", "L_TEAM_LIST"):
                    if getattr(self.runner, _nm, None) is None and hasattr(_GRM, _nm):
                        setattr(self.runner, _nm, getattr(_GRM, _nm))
            except Exception:
                pass
        if self.task == "Pets" and getattr(self, "runner", None):
            try:
                self._pets_bind_house_template()
            except Exception:
                pass
        # KekkaiActivation: expose card-entry RuleImages for prefer/execute.
        if self.task == "KekkaiActivation" and getattr(self, "runner", None):
            try:
                from tasks.KekkaiUtilize.card_entry import (
                    I_CARD_ENTRY, I_CARD_ENTRY_NATIVE, I_CARD_ENTRY_TEXT,
                    I_CARD_ENTRY_TOMOE1, I_CARD_ENTRY_LIANXIN, I_CARD_ENTRY_HUAHAI)
                for nm, rule in (
                        ("I_CARD_ENTRY", I_CARD_ENTRY),
                        ("I_CARD_ENTRY_NATIVE", I_CARD_ENTRY_NATIVE),
                        ("I_CARD_ENTRY_TEXT", I_CARD_ENTRY_TEXT),
                        ("I_CARD_ENTRY_TOMOE1", I_CARD_ENTRY_TOMOE1),
                        ("I_CARD_ENTRY_LIANXIN", I_CARD_ENTRY_LIANXIN),
                        ("I_CARD_ENTRY_HUAHAI", I_CARD_ENTRY_HUAHAI)):
                    if getattr(self.runner, nm, None) is None:
                        setattr(self.runner, nm, rule)
            except Exception:
                pass
        if self.model is None:
            from .model import PolicyModel
            if self.task in ("Chess", "DraftDuel"):
                # Route chess tasks to the task-specialist model when present;
                # fall back to the mixed model on any failure so chess never
                # silently breaks the run. See tools/train_chess_specialist.py.
                spec_dir = MODEL_DIR / "chess_specialist"
                try:
                    self.model = PolicyModel.load(spec_dir, 1)
                except Exception:
                    self.model = PolicyModel.load(MODEL_DIR, 2)
            else:
                self.model = PolicyModel.load(MODEL_DIR, 2)

    # ---- feature providers ----
    def _probe_area_mask(self) -> int:
        """Duck-typed provider: tasks exposing check_area(i) -> bool
        (False = unavailable) get their area bitmask probed from the rule
        system's own perception."""
        mask = 0
        for i in range(8):
            try:
                if not self.runner.check_area(i):
                    mask |= 1 << i
            except Exception:
                break  # TaskEnd (raid complete) or probe failure
        return mask

    # ---- execution ----
    def _execute_label(self, label: str):
        """Execute one predicted label. Returns a tag, or None if the
        action is not executable in the current state."""
        kind, target = label.split(":", 1)
        if "RANDOM_CLICK" in target:
            x = random.randint(60, 1220)
            y = random.randint(60, 660)
            self.runner.device.click(x, y)
            return f"random_tap({x},{y})"
        if target in ("DELEGATION_DIALOGUE_ADVANCE",):
            try:
                from tasks.Delegation.dialogue import advance_delegation_dialogue
                if advance_delegation_dialogue(self.runner):
                    return "delegation_dialogue"
            except Exception:
                return None
            return None
        if target in ("DELEGATION_COMPLETED_ROW",):
            try:
                from tasks.Delegation.completed_row import click_completed_row
                if click_completed_row(self.runner):
                    return "delegation_completed_row"
            except Exception:
                return None
            return None
        if target in ("EXPLORATION_CHAPTER_SELECT",):
            tag = self._exploration_chapter_select()
            return tag
        if target in ("YOUDAI_ZONE_SELECT",):
            tag = self._youkai_zone_select()
            return tag
        if target in ("SETTLEMENT_CONTINUE", "SETTLEMENT_RESULT_CONTINUE"):
            # The canonical "dismiss result" action: try the task's own
            # settlement detector first (e.g. Secret rank layout), then the
            # generic OCR/marker handler. The model only decides *that* the
            # result should be dismissed, never which detector applies.
            click = None
            try:
                mod = importlib.import_module(
                    f"tasks.{self.task}.rank_settlement")
                click = mod.rank_settlement_click(self.runner)
            except Exception:
                click = None
            if click is None:
                from tasks.GameUi.settlement_prompt import settlement_continue_click
                click = settlement_continue_click(self.runner)
            if click is None:
                return None
            self.runner.click(click)
            return "settlement_handler"
        rule = self._resolve_rule(target) if target != "None" else None
        if rule is None:
            return None
        if kind == "click":
            self.runner.click(rule)
        else:
            self.runner.swipe(rule)
        return target

    def _resolve_rule(self, target: str):
        runner = self.runner
        rule = getattr(runner, target, None)
        if rule is not None:
            return rule
        for name in dir(runner):
            if name.startswith(("C_", "I_", "S_", "O_", "L_")):
                obj = getattr(runner, name, None)
                if obj is None:
                    continue
                raw = getattr(obj, "name", name)
                if self._model_resolve(raw) == target or \
                        self._model_resolve(name) == target:
                    return obj
        return None

    @staticmethod
    def _model_resolve(name: str) -> str:
        if name.startswith("MAIN17_") and name.endswith("_17"):
            mid = name[len("MAIN17_"):-3]
            # Courtyard pet house logs as PET_PET_HOUSE, not PAGE_PET_HOUSE.
            if mid == "PET_HOUSE":
                return "PET_PET_HOUSE"
            return "PAGE_" + mid
        return name

    # ---- frame change (last_changed parity with training) ----
    @staticmethod
    def _frame_signature(image):
        if image is None:
            return None
        try:
            return np.asarray(image)[::4, ::4].astype(np.int16)
        except Exception:
            return None

    @staticmethod
    def _frames_differ(prev, curr, min_fraction=0.002, pixel_delta=25):
        if prev is None or curr is None or prev.shape != curr.shape:
            return None
        diff = np.abs(curr - prev).max(axis=2) if curr.ndim == 3 else np.abs(curr - prev)
        return bool(float((diff > pixel_delta).mean()) >= min_fraction)


    # ---- page identity / transition settle ----
    def _identify_page(self, settled=None):
        """Symbolic page (+ optional vision merge). Does not screenshot."""
        try:
            page_obj = self.runner.get_current_page()
        except Exception:
            page_obj = None
        if page_obj is None:
            page = None
        else:
            page = getattr(page_obj, "name", None) or str(page_obj)
        if self.vision.enabled and self.state_provider is None:
            merged = self.vision.merge(
                page,
                encode_png(getattr(self.runner.device, "image", None)),
                settled=settled)
            if merged is not None:
                st_map = {"agree": "vision_agree",
                          "vision_fill": "vision_fill",
                          "vision_override": "vision_override",
                          "symbolic_wins": "vision_below_threshold",
                          "vision_unavailable": "vision_unavailable"}
                st_key = st_map.get(merged.get("source"))
                if st_key:
                    self.stats[st_key] = self.stats.get(st_key, 0) + 1
                self._emit(type="vision_page", **merged)
                page = merged.get("page", page)
        # Rule page latch (template evidence only): if symbolic page is null
        # but a known check/entry asset is on screen, fill the page id so the
        # model/backoff can decide. Never invent coordinates.
        if page is None:
            filled = self._rule_page_latch()
            if filled is not None:
                self.stats["rule_page_fills"] += 1
                self._emit(type="rule_page_fill", page=filled)
                page = filled
        # KekkaiUtilize: symbolic may still say guild_realm after 育成 opens;
        # upgrade when more-specific templates are visible.
        if self.task in ("KekkaiUtilize", "KekkaiActivation") and page in (
                None, "page_guild_realm", "page_guild"):
            upgraded = self._rule_page_latch()
            if upgraded in ("page_guild_realm_growth", "page_guild_realm_utilize",
                            "page_guild_card") and upgraded != page:
                self.stats["rule_page_fills"] = self.stats.get(
                    "rule_page_fills", 0) + 1
                self._emit(type="rule_page_fill", page=upgraded,
                           from_page=page, reason="kekkai_upgrade")
                page = upgraded
        # WantedQuests: seal opens a panel whose success mark is red-back;
        # TRACE/GOTO may be absent when all cards are sealed. Latch board.
        if self.task == "WantedQuests" and page in (None, "page_main"):
            upgraded = self._rule_page_latch()
            if upgraded == "page_wanted" and upgraded != page:
                self.stats["rule_page_fills"] = self.stats.get(
                    "rule_page_fills", 0) + 1
                self._emit(type="rule_page_fill", page=upgraded,
                           from_page=page, reason="wq_board_upgrade")
                page = upgraded
            elif (int(getattr(self, "_wq_seal_click", 0) or 0) > 0
                  and page != "page_wanted"
                  and self._kekkai_probe_appear(
                      "I_UI_BACK_RED", "UI_UI_BACK_RED")):
                # OAS: ui_click(seal, I_UI_BACK_RED) — board open without TRACE.
                self.stats["rule_page_fills"] = self.stats.get(
                    "rule_page_fills", 0) + 1
                self._emit(type="rule_page_fill", page="page_wanted",
                           from_page=page, reason="wq_redback_board")
                page = "page_wanted"
        return page

    def _rule_page_latch(self):
        """Map appear() of known check assets -> page id. No blind taps."""
        runner = self.runner
        probes = (
            # More specific pages first (appear order matters).
            ("page_guild_realm_utilize", ("I_U_ENTER_REALM", "I_UTILIZE_FRIEND_GROUP",
                                          "I_UTILIZE_ZONES_GROUP")),
            ("page_guild_realm_growth", ("I_RS_RECORDS_SHIKI", "I_UTILIZE_ADD",
                                         "I_U_ADD_1", "I_U_ADD_2")),
            ("page_guild_card", ("I_CHECK_GUILD_CARD", "I_A_CHECK_CARD")),
            ("page_guild_realm", ("I_REALM_SHIN",)),
            ("page_collective_missions", (
                "I_CM_RECORDS", "I_CM_SWITCH", "I_CM_CLOSE", "I_CM_PRESENT")),
            ("page_touch_fish", ("I_CHECK_TOUCH_FISH",)),
            ("page_shirin", ("I_CHECK_SHRIN", "I_CM_CM")),
            ("page_guild", ("I_CHECK_GUILD", "I_GUILD_REALM", "I_GUILD_EXPAND")),
            ("page_delegation", (
                "I_CHECK_DELEGATION", "I_REWARDS_MIN", "I_D_START",
                "I_REWARDS_GET", "I_REWARDS_DONE")),
            ("page_souls", ("I_ST_GREED", "I_ST_TIDY", "I_ST_FEED_NOW",
                             "I_ST_GREED_HABIT", "I_ST_GREED_CLOSE")),
            ("page_shikigami_records", ("I_ST_SOULS", "I_ST_BONGNA", "I_ST_REPLACE",
                                        "I_CHECK_RECORDS")),
            ("page_pet", ("I_PET_CLAW", "I_PET_FEAST", "I_PET_FEED")),
            ("page_awake_zones", (
                "I_CHECK_AWAKE", "I_EVOZONE_FIRE", "I_FORM_TEAM",
                "I_FIRE_KIRIN", "I_WIND_KIRIN", "I_WATER_KIRIN",
                "I_LIGHTNING_KIRIN")),
            ("page_soul_zones", (
                "I_CHECK_SOUL_ZONES", "I_OROCHI", "I_OROCHI_FIRE",
                "I_FORM_TEAM", "I_OROCHI_CHECK_10", "I_OROCHI_CHECK_11",
                "I_OROCHI_CHECK_12", "I_OROCHI_CHECK_13")),
            ("page_sougenbi", ("I_S_CHECK_SOUGENBI",)),
            ("page_realm_raid", ("I_CHECK_REALM_RAID",)),
            ("page_kekkai_toppa", ("I_RYOUTOPPA_GOTO_REALMRAID",
                                   "I_SELECT_RYOU_BUTTON",
                                   "I_START_TOPPA_BUTTON")),
            ("page_abyss", ("I_CHECK_ABYSS", "I_ABYSS_NAVIGATION")),
            ("page_wanted", ("I_TRACE_ENABLE", "I_TRACE_DISABLE",
                              "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4",
                              "I_WQ_CHECK_TASK", "I_WQC_FIRE", "I_WQSE_FIRE",
                              "I_TRACE_TRUE", "I_TRACE_FALSE")),
            ("page_secret_zones", ("I_CHECK_SECRET_ZONES", "I_SE_ENTER")),
            ("page_goryou_realm", ("I_CHECK_GORYOU", "I_GR_FIRE")),
            ("page_bondling_fairyland", (
                "I_CHECK_BONDLING_FAIRYLAND", "I_BF_SEARSH", "I_BF_STORE")),
                        ("page_demon_encounter", ("I_CHECK_DEMON_ENCOUNTER", "I_CHECK_DEMON_ENCOUNTER_2",
                                       "I_DE_FIND", "I_DE_BOSS", "I_DE_LOCATION",
                                       "I_DE_MAP_NODE", "I_DE_MAP_CHEST", "I_DE_BOX_CENTER")),
("page_exploration", (
                "I_CHECK_EXPLORATION", "I_EXPLORATION_GOTO_AREA_BOSS",
                "I_AREA_BOSS", "I_EXPLORATION_GOTO_DELEGATION",
                "I_EXPLORATION_GOTO_AWAKE_ZONE",
                "I_EXPLORATION_GOTO_SOUL_ZONE",
                "I_EXPLORATION_GOTO_REALM_RAID",
                "I_EXPLORATION_GOTO_SECRET_ZONES",
                "I_EXPLORATION_GOTO_GORYOU_REALM",
                "I_EXPLORATION_GOTO_BONDLING_FAIRYLAND",
                "I_E_EXPLORATION_OPEN", "I_E_EXPLORATION_CLICK",
                "I_EXPLORATION_TITLE", "I_NORMAL_BATTLE_BUTTON",
                "I_BOSS_BATTLE_BUTTON", "I_BATTLE_START")),
            ("page_area_boss", ("I_CHECK_AREA_BOSS", "I_FIRE", "I_AB_FILTER_OPENED")),
            ("page_team", ("I_CHECK_TEAM",)),
            ("page_summon", ("I_CHECK_SUMMON",)),
            ("page_daily", ("I_CHECK_DAILY",)),
            ("page_main", ("I_CHECK_MAIN", "I_MAIN_GOTO_EXPLORATION",
                           "I_MAIN_GOTO_GUILD", "I_MAIN_GOTO_DAILY",
                           "I_MAIN_GOTO_TEAM", "I_MAIN_GOTO_SUMMON",
                           "I_MAIN_GOTO_MALL", "I_PET_HOUSE")),
        )
        if hasattr(runner, "prepare_appear_cache"):
            try:
                batch_targets = []
                seen_ids = set()
                for _page_id, names in probes:
                    for name in names:
                        rule = getattr(runner, name, None)
                        if rule is not None and id(rule) not in seen_ids:
                            seen_ids.add(id(rule))
                            batch_targets.append(rule)
                if batch_targets:
                    runner.prepare_appear_cache(batch_targets)
            except Exception:
                pass
        for page_id, names in probes:
            for name in names:
                rule = getattr(runner, name, None)
                if rule is None:
                    continue
                try:
                    # OAS RuleImage.appear(image) / runner.appear(rule)
                    hit = False
                    if hasattr(runner, "appear"):
                        hit = bool(runner.appear(rule))
                    elif hasattr(rule, "match"):
                        img = getattr(runner.device, "image", None)
                        hit = bool(rule.match(img)) if img is not None else False
                    if hit:
                        return page_id
                except Exception:
                    continue
        return None


    def _cooldown_tick(self):
        cool = getattr(self, '_click_cooldown', None)
        if cool is None:
            self._click_cooldown = {}
            return
        dead = [k for k, v in cool.items() if v <= 1]
        for k in dead:
            self._click_cooldown.pop(k, None)
        for k in list(self._click_cooldown):
            self._click_cooldown[k] -= 1

    def _ban_label(self, label: str, steps: int = None):
        if not label:
            return
        self._click_cooldown[label] = int(steps or CLICK_COOLDOWN_STEPS)

    def _pick_unbanned(self, state, label, prob, source):
        """If label is on cooldown / deferred / abstain, try prefer + top-k.
        Prefer-gate uses appear()-proven RuleImages only. CONF unchanged."""
        banned = set(self._click_cooldown)
        defer = (
            self._hunt_should_defer(label, state)
            or self._demon_should_defer(label, state)
            or self._area_boss_should_defer_fire(label, state)
            or self._kekkai_should_defer(label, state)
            or self._talisman_should_defer(label, state)
            or self._delegation_should_defer(label, state)
            or self._pets_should_defer(label, state)
            or self._souls_should_defer(label, state)
            or self._evo_should_defer(label, state)
            or self._queue_should_defer(label, state)
            or self._backrow_should_defer(label, state)
        )
        # Abstain / non-executable labels still enter prefer-gate.
        if (label is not None and label not in banned and not defer
                and self._label_likely_executable(label)):
            return label, prob, source, None
        # Prefer explicit AreaBoss navigation when fire is not on screen.
        prefer = []
        page = getattr(state, "page", None)
        # 常驻：左侧聊天展开时先点右缘◀收起（遮挡庭院入口/关闭键）。
        if self._kekkai_probe_appear("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE"):
            prefer = ["click:I_CHAT_CLOSE_BUTTON", "click:I_HARVEST_CHAT_CLOSE"]
        # 庭院卷轴收起时优先点卷轴本体展开（常驻），否则日常等入口不可见。
        elif page == "page_main" and self._courtyard_scroll_ensure_on():
            try:
                from tasks.GameUi.courtyard import (
                    courtyard_menu_ready, collapsed_scroll_button)
                if (not self._courtyard_menu_ready_soft()
                        and collapsed_scroll_button(self.runner) is not None):
                    prefer = ["click:COURTYARD_SCROLL_EXPAND",
                              "click:I_MAIN_SCROLL_CLOSE"]
            except Exception:
                pass
        # Kekkai* nav preference (assets exist; no blind taps).
        if self.task in ("KekkaiUtilize", "KekkaiActivation"):
            if page == "page_main":
                # Expand courtyard scroll first when collapsed (tomoe1 FP wait loop).
                scroll_first = False
                try:
                    from tasks.GameUi.courtyard import (
                        courtyard_menu_ready, collapsed_scroll_button)
                    if (not self._courtyard_menu_ready_soft()
                            and collapsed_scroll_button(self.runner) is not None):
                        scroll_first = True
                except Exception:
                    pass
                if scroll_first:
                    prefer = ["click:COURTYARD_SCROLL_EXPAND",
                              "click:I_MAIN_SCROLL_CLOSE",
                              "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD"]
                else:
                    prefer = ["click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD"]
            elif page == "page_guild":
                prefer = ["click:KU_GUILD_REALM", "click:I_GUILD_REALM"]
                if self.task == "KekkaiUtilize":
                    prefer += ["click:KU_GUILD_EXPAND", "click:I_GUILD_EXPAND"]
            elif page == "page_guild_realm":
                if self.task == "KekkaiActivation":
                    # Harvest first; then card-entry templates; never OCR育成.
                    prefer = [
                        "click:I_A_HARVEST_EXP", "click:I_A_HARVEST_FISH4",
                        "click:I_A_HARVEST_KAIKO_6", "click:I_A_HARVEST_KAIKO_4",
                        "click:I_A_HARVEST_KAIKO_3", "click:I_A_HARVEST_FISH_6",
                        "click:I_A_HARVEST_FISH_3", "click:I_A_HARVEST_MOON_3",
                        "click:I_CARD_ENTRY_TOMOE1", "click:I_CARD_ENTRY_TEXT",
                        "click:I_CARD_ENTRY_NATIVE", "click:I_CARD_ENTRY",
                        "click:I_CARD_ENTRY_LIANXIN", "click:I_CARD_ENTRY_HUAHAI",
                        "click:I_BOX_AP", "click:I_BOX_EXP", "click:I_BOX_EXP_MAX",
                    ]
                else:
                    # Hang-card only on realm; never harvest AP/EXP mid-utilize (false nav to activity).
                    # Prefer OCR/育成 entry then +; never BACK while slot open.
                    prefer = ["click:I_UTILIZE_ADD", "click:I_U_ADD_1", "click:I_U_ADD_2",
                              "click:R_SHIKIGAMI", "click:KU_GUILD_REALM",
                              "click:I_RS_LEVEL_MAX"]
            elif page == "page_guild_realm_growth":
                if self.task == "KekkaiActivation":
                    # Activation path: leave growth back to realm.
                    prefer = ["click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                              "click:UI_BACK_BLUE"]
                else:
                    # Own growth: open +. Friend growth after enter: place/confirm.
                    if getattr(self, "_ku_enter_click", 0) or getattr(self, "_ku_saw_utilize", False):
                        # Friend path: empty 寄 pits are I_U_ADD_*; then N/confirm.
                        prefer = [
                            "click:I_U_ADD_1", "click:I_U_ADD_2",
                            "click:I_RS_NO_ADD",
                            "click:I_U_CONFIRM_SMALL", "click:I_U_CONFIRM_ALTERNATE",
                            "click:I_U_CIRCLE_ALTERNATE",
                            "click:I_RS_N", "click:I_RS_N_SELECTED",
                            "click:I_RS_MATERIAL", "click:I_RS_LEVEL_MAX",
                        ]
                    else:
                        prefer = ["click:I_UTILIZE_ADD", "click:I_U_ADD_1", "click:I_U_ADD_2",
                                  "click:I_RS_LEVEL_MAX"]
            elif page == "page_guild_realm_utilize":
                prefer = [
                    "click:I_U_TAIKO_6", "click:I_U_FISH_6",
                    "click:I_U_TAIKO_5", "click:I_U_FISH_5",
                    "click:I_U_TAIKO_4", "click:I_U_FISH_4",
                    "click:I_U_MOON_6", "click:I_U_MOON_5",
                    "click:I_SELECT_REALM_ON_1", "click:I_SELECT_REALM_ON_2",
                    "click:I_U_ENTER_REALM", "click:I_UTILIZE_FRIEND_GROUP",
                    "click:I_UTILIZE_ZONES_GROUP",
                    "click:I_U_ADD_1", "click:I_U_ADD_2",
                    "click:I_UI_CONFIRM", "click:I_UI_CONFIRM_YES",
                    "click:I_UTILIZE_CONFIRM"]
            elif page == "page_guild_card":
                prefer = [
                    "click:I_A_ACTIVATE_YELLOW",
                    "click:I_A_CARD_KAIKO", "click:I_A_CARD_FISH",
                    "click:I_A_CARD_ALL", "click:I_CARDS_KAIKO_6",
                    "click:I_CARDS_KAIKO_5", "click:I_CARDS_FISH_6",
                    "click:I_CARDS_FISH_5",
                ]
            elif page in ("page_team", "page_town"):
                prefer = ["click:UI_UI_BACK_YELLOW", "click:PAGE_TOWN_GOTO_MAIN",
                          "click:I_UI_BACK_YELLOW"]
        if self.task == "TalismanPass":
            if page == "page_main":
                prefer = ["click:PAGE_MAIN_GOTO_DAILY", "click:I_MAIN_GOTO_DAILY"]
            elif page == "page_daily":
                prefer = [
                    "click:I_TP_GET_ALL", "click:I_RED_POINT_TASK",
                    "click:I_RED_POINT_LEVEL", "click:I_RED_POINT_DAY",
                    "click:I_RED_POINT_WEEK", "click:I_TP_LEVEL_2",
                    "click:I_TP_GOTO", "click:I_TP_EXP",
                ]
        if self.task == "Delegation":
            if page in ("page_activity", "page_activity_map_home",
                        "page_activity_stage", "page_daily"):
                # Leave 花合战/活动叠层回庭院，再走探索→委派。
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:ACTIVITY_KOCHOU_BACK_CLICK",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:PAGE_EXPLORATION_GOTO_DELEGATION",
                    "click:I_EXPLORATION_GOTO_DELEGATION",
                ]
            elif page == "page_delegation":
                prefer = [
                    "click:DELEGATION_COMPLETED_ROW",
                    "click:I_REWARDS_GET", "click:REWARDS_REWARDS_GET",
                    "click:I_REWARDS_DONE", "click:REWARDS_REWARDS_DONE",
                    "click:I_REWARDS_CHAT", "click:REWARDS_REWARDS_CHAT",
                    "click:I_CHAT_1", "click:I_CHAT_2",
                    "click:I_REWARDS_FALSE",
                    "click:I_D_START", "click:D_D_START",
                    "click:I_D_CONFIRM", "click:D_D_CONFIRM",
                    "click:I_D_SKIP", "click:D_D_SKIP",
                    "click:DELEGATION_DIALOGUE_ADVANCE",
                ]
            elif page in ("page_team", "page_town", "page_guild"):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:PAGE_TOWN_GOTO_MAIN",
                ]
        if self.task == "Pets":
            if page == "page_main":
                prefer = [
                    "click:I_PET_HOUSE", "click:PET_PET_HOUSE",
                ]
            elif page == "page_pet":
                prefer = [
                    "click:I_PET_CLAW", "click:PET_PET_CLAW",
                    "click:I_PET_FEAST", "click:PET_PET_FEAST",
                    "click:I_PET_FEED", "click:PET_PET_FEED",
                    "click:I_PET_SKIP", "click:PET_PET_SKIP",
                ]
            elif page in ("page_activity", "page_daily", "page_exploration",
                          "page_delegation", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:UI_UI_BACK_CIRCLE", "click:I_UI_BACK_CIRCLE",
                ]
        if self.task == "DailyTrifles":
            # Mail panel overlays mis-page often; claim before any BACK.
            # Do NOT latch mail_open on I_READ_ALL_MAIL alone — it FPs on CM.
            mail_open = (
                getattr(self, "_dt_mail_open", False)
                or self._kekkai_probe_appear(
                    "I_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_CONFIRM",
                    "I_HARVEST_MAIL_COPY", "I_UI_REWARD")
                or (self._kekkai_probe_appear("I_READ_ALL_MAIL")
                    and self._kekkai_probe_appear(
                        "I_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_CONFIRM",
                        "I_HARVEST_MAIL_COPY", "I_HARVEST_MAIL",
                        "DT_HARVEST_MAIL", "DT_HARVEST_MAIL_ALL"))
            )
            if mail_open:
                # Confirm / secondary 确定 / reward first; close only when clean.
                if self._kekkai_probe_appear(
                        "I_HARVEST_MAIL_CONFIRM", "I_UI_REWARD"):
                    prefer = [
                        "click:I_HARVEST_MAIL_CONFIRM", "click:I_UI_CONFIRM_YES",
                        "click:I_UI_REWARD", "click:REWARDS_REWARDS_GET",
                    ]
                elif (getattr(self, "_dt_mail_claimed", 0) > 0
                      and not getattr(self, "_dt_mail_confirmed", False)):
                    prefer = [
                        "click:I_HARVEST_MAIL_CONFIRM",
                        "click:I_HARVEST_MAIL_ALL", "click:DT_HARVEST_MAIL_ALL",
                        "click:I_READ_ALL_MAIL",
                        "click:I_UI_REWARD", "click:REWARDS_REWARDS_GET",
                    ]
                elif getattr(self, "_dt_mail_confirmed", False):
                    # Claimed+confirmed: dismiss leftovers then close mailbox.
                    prefer = [
                        "click:I_HARVEST_MAIL_CONFIRM",
                        "click:I_UI_REWARD", "click:REWARDS_REWARDS_GET",
                        "click:I_HARVEST_MAIL_ALL", "click:DT_HARVEST_MAIL_ALL",
                        "click:I_READ_ALL_MAIL",
                        "click:I_DT_HARVEST_MAIL_COPY2",
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                    ]
                else:
                    prefer = [
                        "click:I_HARVEST_MAIL_CONFIRM",
                        "click:I_HARVEST_MAIL_ALL", "click:DT_HARVEST_MAIL_ALL",
                        "click:I_READ_ALL_MAIL",
                        "click:I_UI_REWARD", "click:REWARDS_REWARDS_GET",
                    ]
            elif page == "page_exploration" or self._kekkai_probe_appear(
                    "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT"):
                prefer = [
                    "click:I_E_EXIT_CONFIRM",
                    "click:I_UI_CONFIRM_YES", "click:I_HARVEST_MAIL_CONFIRM",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                ]
            elif page in ("page_collective_missions", "page_shirin"):
                # Real CM/shrine during DT = wrong panel (or mail mispage).
                # Leave via CLOSE/BACK; only harvest if true mail chrome present.
                real_mail = self._kekkai_probe_appear(
                    "I_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_CONFIRM",
                    "I_HARVEST_MAIL_COPY", "I_UI_REWARD")
                if real_mail:
                    prefer = [
                        "click:I_HARVEST_MAIL_CONFIRM",
                        "click:I_HARVEST_MAIL_ALL", "click:DT_HARVEST_MAIL_ALL",
                        "click:I_UI_REWARD", "click:REWARDS_REWARDS_GET",
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    ]
                else:
                    prefer = [
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                        "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                    ]
            elif page in ("page_summon", "page_mall", "page_mall_recommend",
                          "page_mall_special", "page_shop"):
                # Leave shop/summon ASAP; DT never buys tickets.
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                    "click:PAGE_SUMMON_GOTO_MAIN", "click:I_SUMMON_GOTO_MAIN",
                    "click:PAGE_MALL_GOTO_MAIN", "click:I_MALL_GOTO_MAIN",
                ]
            elif page in ("page_delegation", "page_activity", "page_guild", None):
                # Guild/delegation stray: back out; mail only if chrome real.
                real_mail = self._kekkai_probe_appear(
                    "I_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_CONFIRM",
                    "I_HARVEST_MAIL_COPY")
                prefer = [
                    "click:I_E_EXIT_CONFIRM",
                    "click:I_HARVEST_MAIL_CONFIRM",
                    "click:I_HARVEST_MAIL_ALL", "click:DT_HARVEST_MAIL_ALL",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                ]
                if not real_mail:
                    prefer = [
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                        "click:I_E_EXIT_CONFIRM",
                    ]
            elif page == "page_main":
                # I_READ_ALL_MAIL FPs on main/CM — do not block mail_pass_done.
                if not self._kekkai_probe_appear(
                        "I_HARVEST_MAIL", "DT_HARVEST_MAIL",
                        "I_HARVEST_MAIL_ALL", "DT_HARVEST_MAIL_ALL",
                        "I_HARVEST_MAIL_CONFIRM", "I_HARVEST_MAIL_COPY",
                        "I_DT_HARVEST_MAIL_COPY2", "DT_HARVEST_MAIL_COPY2"):
                    self._dt_mail_pass_done = True
                    self.stats["dt_mail_pass_done"] = 1
                prefer = [
                    "click:I_HARVEST_MAIL", "click:DT_HARVEST_MAIL_ALL",
                    "click:I_HARVEST_MAIL_ALL", "click:I_HARVEST_MAIL_CONFIRM",
                    "click:I_READ_ALL_MAIL",
                    "click:I_HARVEST_SIGN", "click:I_HARVEST_JADE",
                    "click:I_HARVEST_SOUL", "click:I_HARVEST_GUILD_REWARD",
                    "click:I_ONE_CLICK_BLESS", "click:I_CLICK_BLESS",
                ]
                if not getattr(self, "_dt_courtyard_done", False):
                    prefer += [
                        "click:DT_ENTER_COURTYARD_AFFAIRS",
                        "click:I_ENTER_COURTYARD_AFFAIRS",
                        "click:I_ENTER_DAILY", "click:I_WQ_DONE",
                    ]
            elif page == "page_courtyard_affairs":
                # Real leave control is LEFT gold back (I_UI_BACK_YELLOW / I_DT_COURTYARD_BACK).
                # Mis-ID guard: main UI false page + ONE_COMPLETE FP at ~1114,589.
                affairs = self._kekkai_probe_appear(
                    "I_CHECK_COURTYARD_AFFAIRS", "DT_CHECK_COURTYARD_AFFAIRS")
                leave_back = [
                    "click:I_DT_COURTYARD_BACK",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:I_GR_BACK_YELLOW", "click:GI_BACK_YELLOW_SEA",
                ]
                if not affairs:
                    self._dt_want_leave_courtyard = False
                    if not self._kekkai_probe_appear(
                            "I_HARVEST_MAIL", "DT_HARVEST_MAIL",
                            "I_HARVEST_MAIL_ALL", "DT_HARVEST_MAIL_ALL",
                            "I_HARVEST_MAIL_CONFIRM", "I_HARVEST_MAIL_COPY",
                            "I_DT_HARVEST_MAIL_COPY2", "DT_HARVEST_MAIL_COPY2"):
                        self._dt_mail_pass_done = True
                        self.stats["dt_mail_pass_done"] = 1
                    prefer = [
                        "click:I_HARVEST_MAIL", "click:DT_HARVEST_MAIL_ALL",
                        "click:I_HARVEST_MAIL_ALL", "click:I_HARVEST_MAIL_CONFIRM",
                        "click:I_READ_ALL_MAIL",
                        "click:I_HARVEST_SIGN", "click:I_HARVEST_JADE",
                        "click:I_HARVEST_SOUL", "click:I_HARVEST_GUILD_REWARD",
                    ]
                elif self._kekkai_probe_appear(
                        "I_UI_REWARD", "REWARDS_REWARDS_GET",
                        "I_UI_CONFIRM_YES", "I_HARVEST_MAIL_CONFIRM"):
                    # Dismiss 领取成功 / confirm before leave or next claim.
                    prefer = [
                        "click:I_UI_REWARD", "click:REWARDS_REWARDS_GET",
                        "click:I_UI_CONFIRM_YES", "click:I_HARVEST_MAIL_CONFIRM",
                        "click:DT_ONE_COMPLETE", "click:I_ONE_COMPLETE",
                    ]
                elif not getattr(self, "_dt_mail_pass_done", False):
                    # Mail first: leave courtyard via left back, then harvest mail on main.
                    self._dt_want_leave_courtyard = True
                    prefer = leave_back
                elif int(getattr(self, "_dt_done", 0) or 0) >= 1:
                    self._dt_want_leave_courtyard = True
                    prefer = leave_back
                elif not self._kekkai_probe_appear(
                        "DT_ONE_COMPLETE", "I_ONE_COMPLETE",
                        "I_ONE_CLICK_BLESS", "I_CLICK_BLESS"):
                    # No claimable courtyard items — leave and mark beans absent.
                    self._dt_want_leave_courtyard = True
                    self.stats["dt_beans"] = "already_claimed_or_absent"
                    prefer = leave_back
                else:
                    prefer = [
                        "click:DT_ONE_COMPLETE", "click:I_ONE_COMPLETE",
                        "click:I_ONE_CLICK_BLESS", "click:I_CLICK_BLESS",
                    ] + leave_back
            elif page == "page_daily":
                prefer = [
                    "click:I_ROOM_GIFT", "click:I_GIFT_SIGN",
                    "click:DT_ONE_COMPLETE", "click:I_ONE_COMPLETE",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                ]
        if self.task == "Orochi":
            # Shortest fight: 庭院→探索→御魂→挑战/准备 → STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_SOUL_ZONE",
                    "click:PAGE_EXPLORATION_GOTO_SOUL_ZONE",
                ]
            elif page == "page_soul_zones":
                prefer = [
                    "click:I_OROCHI_FIRE", "click:I_FORM_TEAM",
                    "click:I_OROCHI",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_delegation",
                          "page_pet", "page_guild", "page_awake_zones", None):
                prefer = [
                    "click:I_OROCHI_FIRE", "click:I_FORM_TEAM", "click:I_OROCHI",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "EvoZone":
            # Shortest fight: 庭院→探索→觉醒→选麒麟/挑战 → STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_AWAKE_ZONE",
                    "click:PAGE_EXPLORATION_GOTO_AWAKE_ZONE",
                ]
            elif page == "page_awake_zones":
                prefer = [
                    "click:I_EVOZONE_FIRE", "click:I_FORM_TEAM",
                    "click:I_FIRE_KIRIN", "click:I_WIND_KIRIN",
                    "click:I_WATER_KIRIN", "click:I_LIGHTNING_KIRIN",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_delegation",
                          "page_pet", "page_guild", "page_soul_zones", None):
                prefer = [
                    "click:I_EVOZONE_FIRE", "click:I_FORM_TEAM",
                    "click:I_FIRE_KIRIN", "click:I_WIND_KIRIN",
                    "click:I_WATER_KIRIN", "click:I_LIGHTNING_KIRIN",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "SoulsTidy":
            # Live: only I_ST_* / detail / nav. Never SIMPLE_* or RANDOM.
            # Depth: past entered_souls → one tidy/greed/feed/confirm then stop.
            st_enter = [
                "click:C_ST_DETAIL", "click:st_detail",
                "click:I_ST_SOULS", "click:I_ST_REPLACE",
                "click:I_ST_SOULS_CLOSE",
            ]
            st_core = [
                "click:I_ST_TIDY", "click:I_ST_GREED",
                "click:I_ST_GREED_HABIT", "click:I_ST_FEED_NOW",
                "click:I_ST_UNSELECTED", "click:I_ST_DONATE",
                "click:I_ST_GREED_CLOSE", "click:I_ST_BONGNA",
            ]
            on_souls = (page == "page_souls"
                        or self._kekkai_probe_appear("I_ST_GREED", "I_ST_TIDY"))
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_SHIKIGAMI_RECORDS",
                    "click:I_MAIN_GOTO_SHIKIGAMI_RECORDS",
                    "click:I_CHECK_RECORDS",
                ]
            elif page in ("page_shikigami_records", "page_souls", None):
                prefer = (list(st_core) + list(st_enter)) if on_souls else (
                    list(st_enter) + list(st_core))
            elif page in ("page_delegation", "page_exploration", "page_daily",
                          "page_activity", "page_pet", "page_guild"):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:UI_UI_BACK_CIRCLE", "click:I_UI_BACK_CIRCLE",
                ]
        if self.task == "CollectiveMissions":
            # 庭院→寮→神社→集体任务；提交后模板关窗/离神社，禁 BACK 空转假完成。
            worked = (int(getattr(self, "_cm_claimed", 0) or 0) > 0
                      or int(getattr(self, "_cm_submitted", 0) or 0) > 0)
            want_close = bool(getattr(self, "_cm_want_close", False))
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD",
                ]
            elif page == "page_guild":
                if worked or want_close:
                    prefer = [
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    ]
                else:
                    prefer = [
                        "click:PAGE_GUILD_TO_SHRIN", "click:I_GUILD_TO_SHRIN",
                        "click:I_CM_SHRINE",
                    ]
            elif page == "page_shirin":
                if worked or want_close:
                    prefer = [
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    ]
                else:
                    prefer = [
                        "click:CM_CM_CM", "click:I_CM_CM",
                    ]
            elif page == "page_collective_missions":
                if want_close and not self._kekkai_probe_appear(
                        "I_CM_GET_REWARD", "I_CM_REWARDS", "I_CM_PRESENT",
                        "I_FEED_SUBMIT", "I_SL_SUBMIT",
                        "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4"):
                    prefer = [
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    ]
                else:
                    prefer = [
                        "click:CM_CM_GET_REWARD", "click:I_CM_GET_REWARD",
                        "click:CM_CM_REWARDS", "click:I_CM_REWARDS",
                        "click:CM_CM_PRESENT", "click:I_CM_PRESENT",
                        "click:I_FEED_SUBMIT", "click:I_SL_SUBMIT",
                        "click:I_CM_ADD_1", "click:I_CM_ADD_2",
                        "click:I_CM_ADD_3", "click:I_CM_ADD_4",
                        "click:C_CM_1", "click:C_CM_2", "click:C_CM_3",
                        "click:CM_CM_SWITCH", "click:I_CM_SWITCH",
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    ]
            elif page in ("page_guild_realm", "page_guild_realm_growth",
                          "page_guild_realm_utilize", "page_guild_card",
                          "page_exploration", "page_daily", "page_activity",
                          "page_pet", "page_team", "page_summon", None):
                prefer = [
                    "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD",
                ]
        if self.task == "WeeklyTrifles":
            # 短证：庭院→寮→摸鱼；有领则领，进摸鱼页停。
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD",
                ]
            elif page == "page_guild":
                prefer = [
                    "click:I_WT_OPEN_FOLD_WINDOW",
                    "click:GUILD_TOUCH_FISH_ENTRY_ONCE",
                    "click:I_GUILD_GOTO_TF", "click:TOUCH_FISH_GUILD_GOTO_TF",
                ]
            elif page == "page_touch_fish":
                prefer = [
                    "click:I_WT_HAPPY_GET", "click:TOUCH_FISH_WT_HAPPY_GET",
                    "click:TOUCH_FISH_WT_SAVE_ALL", "click:I_WT_SAVE_ALL",
                    "click:TOUCH_FISH_WT_TF_CONFIRM", "click:I_WT_TF_CONFIRM",
                    "click:I_WT_LAST_SAVE", "click:TOUCH_FISH_WT_LAST_SAVE",
                ]
            elif page in ("page_exploration", "page_daily", "page_activity",
                          "page_pet", "page_team", "page_summon",
                          "page_shirin", "page_collective_missions", None):
                prefer = [
                    "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD",
                ]
        if self.task == "WeeklyPurchase":
            # 入口短证：庭院→召唤→神龛商店；不开买长刷。
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_SUMMON", "click:I_MAIN_GOTO_SUMMON",
                ]
            elif page == "page_summon":
                if getattr(self, "_wp_shrine_click", 0) > 0:
                    # Already in/near shrine shop (summon chrome reuse).
                    prefer = [
                        "click:I_S_CONFIRM_BLACK", "click:SHRINE_S_CONFIRM_BLACK",
                        "click:I_S_CONFIRM_WHITE_FOUR", "click:SHRINE_S_CONFIRM_WHITE_FOUR",
                        "click:I_S_CONFIRM_WHITE_FIVE", "click:SHRINE_S_CONFIRM_WHITE_FIVE",
                        "click:I_S_TOKEN_PAY", "click:SHRINE_S_TOKEN_PAY",
                        "click:I_S_BUY_BLACK", "click:SHRINE_S_BUY_BLACK",
                        "click:I_S_BLACK", "click:SHRINE_S_BLACK",
                        "click:I_S_BUY_WHITE_FOUR", "click:SHRINE_S_BUY_WHITE_FOUR",
                        "click:I_S_WHITE_FOUR", "click:SHRINE_S_WHITE_FOUR",
                        "click:I_S_BUY_WHITE_FIVE", "click:SHRINE_S_BUY_WHITE_FIVE",
                        "click:I_S_WHITE_FIVE", "click:SHRINE_S_WHITE_FIVE",
                        "click:I_S_BUY_UP", "click:SHRINE_S_BUY_UP",
                    ]
                else:
                    # Hard-enter shrine via coords; ban low-conf SHRINE_* thrash.
                    prefer = []
            elif page in ("page_guild", "page_shirin", "page_exploration",
                          "page_daily", "page_activity", "page_pet",
                          "page_team", "page_collective_missions",
                          "page_touch_fish", None):
                # Residual exploration exit dialog blocks all WP nav.
                if (page == "page_exploration"
                        or self._kekkai_probe_appear(
                            "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT")):
                    prefer = [
                        "click:I_E_EXIT_CONFIRM",
                        "click:I_UI_CONFIRM_YES", "click:I_HARVEST_MAIL_CONFIRM",
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    ]
                elif getattr(self, "_wp_shrine_click", 0) > 0:
                    # Shrine shop chrome often reports page=null; keep buying.
                    prefer = [
                        "click:I_S_CONFIRM_BLACK", "click:SHRINE_S_CONFIRM_BLACK",
                        "click:I_S_CONFIRM_WHITE_FOUR", "click:SHRINE_S_CONFIRM_WHITE_FOUR",
                        "click:I_S_CONFIRM_WHITE_FIVE", "click:SHRINE_S_CONFIRM_WHITE_FIVE",
                        "click:I_S_TOKEN_PAY", "click:SHRINE_S_TOKEN_PAY",
                        "click:I_S_BUY_BLACK", "click:SHRINE_S_BUY_BLACK",
                        "click:I_S_BLACK", "click:SHRINE_S_BLACK",
                        "click:I_S_BUY_WHITE_FOUR", "click:SHRINE_S_BUY_WHITE_FOUR",
                        "click:I_S_BUY_WHITE_FIVE", "click:SHRINE_S_BUY_WHITE_FIVE",
                        "click:I_S_WHITE_FOUR", "click:SHRINE_S_WHITE_FOUR",
                        "click:I_S_WHITE_FIVE", "click:SHRINE_S_WHITE_FIVE",
                        "click:I_S_BUY_UP", "click:SHRINE_S_BUY_UP",
                    ]
                elif page in ("page_guild", "page_shirin"):
                    # Guild yellow-back often inert (stuck last round). Close CM,
                    # hard-leave via coords, only then summon from main.
                    self._wp_want_leave_guild = True
                    prefer = [
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                        "click:PAGE_MAIN_GOTO_SUMMON", "click:I_MAIN_GOTO_SUMMON",
                        "click:I_DT_COURTYARD_BACK",
                        "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                    ]
                else:
                    prefer = [
                        "click:I_E_EXIT_CONFIRM",
                        "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                        "click:PAGE_MAIN_GOTO_SUMMON", "click:I_MAIN_GOTO_SUMMON",
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    ]
        if self.task in ("GoldYoukai", "ExperienceYoukai"):
            # Shortest fight: 庭院→组队→选区→建房/挑战 → STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_TEAM", "click:I_MAIN_GOTO_TEAM",
                ]
            elif page == "page_team":
                prefer = [
                    "click:YOUDAI_ZONE_SELECT",
                    "click:I_CREATE_ENSURE", "click:I_CREATE_ENSURE_2",
                    "click:I_CREATE_ROOM", "click:I_FORM_TEAM",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page == "page_battle_team":
                prefer = [
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                    "click:YOUDAI_ZONE_SELECT",
                ]
            elif page == "page_battle_team_exit":
                prefer = [
                    "click:I_UI_CANCEL", "click:UI_UI_CANCEL",
                    "click:I_FALSE", "click:I_E_EXIT_CANCEL",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_exploration", "page_guild", "page_daily",
                          "page_activity", "page_pet", "page_summon",
                          "page_shirin", "page_collective_missions",
                          "page_touch_fish", None):
                prefer = [
                    "click:I_CREATE_ENSURE", "click:I_CREATE_ENSURE_2",
                    "click:I_CREATE_ROOM", "click:I_FORM_TEAM",
                    "click:YOUDAI_ZONE_SELECT",
                    "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_TEAM", "click:I_MAIN_GOTO_TEAM",
                ]
        if self.task in ("FindJade", "MemoryScrolls"):
            # Clear residual exploration; do NOT ping-pong re-enter after exit.
            if (page == "page_exploration"
                    or self._kekkai_probe_appear(
                        "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT")):
                self._fj_seen_exploration = True
                prefer = [
                    "click:I_E_EXIT_CONFIRM",
                    "click:I_UI_CONFIRM_YES",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                ]
            elif page == "page_main":
                if getattr(self, "_fj_seen_exploration", False):
                    # Already left residual map — stay on main (cleanup done).
                    prefer = []
                    self._fj_nav_cleared = True
                    self.stats["fj_nav_cleared"] = 1
                else:
                    prefer = [
                        "click:PAGE_MAIN_GOTO_EXPLORATION",
                        "click:I_MAIN_GOTO_EXPLORATION",
                    ]
            elif page in ("page_guild", "page_daily", "page_activity",
                          "page_pet", "page_team", "page_summon",
                          "page_delegation", "page_shirin",
                          "page_collective_missions", "page_touch_fish", None):
                prefer = [
                    "click:I_E_EXIT_CONFIRM",
                    "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "Exploration":
            # Shortest chapter fight: 探索→章节→怪/挑战 → STOP_ON_BATTLE.
            # Ban yellow BACK on exploration gate (death-loop).
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:EXPLORATION_CHAPTER_SELECT",
                    "click:I_E_EXPLORATION_CLICK", "click:I_E_EXPLORATION_OPEN",
                    "click:I_NORMAL_BATTLE_BUTTON", "click:I_BOSS_BATTLE_BUTTON",
                    "click:I_BATTLE_START", "click:I_E_SURE_BUTTON",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_guild", "page_daily", "page_activity",
                          "page_pet", "page_team", "page_summon",
                          "page_delegation", "page_awake_zones",
                          "page_soul_zones", "page_shirin",
                          "page_collective_missions", "page_touch_fish", None):
                prefer = [
                    "click:I_NORMAL_BATTLE_BUTTON", "click:I_BOSS_BATTLE_BUTTON",
                    "click:I_BATTLE_START", "click:I_E_SURE_BUTTON",
                    "click:I_E_EXPLORATION_CLICK", "click:I_E_EXPLORATION_OPEN",
                    "click:EXPLORATION_CHAPTER_SELECT",
                    "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "RealmRaid":
            # Shortest fight: exploration -> realm raid -> target -> FIRE -> STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_REALM_RAID",
                    "click:PAGE_EXPLORATION_GOTO_REALM_RAID",
                ]
            elif page == "page_realm_raid":
                prefer = [
                    "click:I_FIRE", "click:I_FIRE_AGAIN",
                    "click:I_MEDAL_0", "click:I_MEDAL_1", "click:I_MEDAL_2",
                    "click:I_MEDAL_3", "click:I_MEDAL_4", "click:I_MEDAL_5",
                    "click:I_FRESH", "click:GI_FIRE", "click:RES_FIRE",
                    "click:C_PARTITION_1", "click:C_PARTITION_2",
                    "click:C_PARTITION_3", "click:C_PARTITION_4",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_guild",
                          "page_soul_zones", "page_awake_zones",
                          "page_kekkai_toppa", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "RyouToppa":
            # Shortest fight: realm raid -> ryou toppa -> start/FIRE -> STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_REALM_RAID",
                    "click:PAGE_EXPLORATION_GOTO_REALM_RAID",
                ]
            elif page == "page_realm_raid":
                prefer = [
                    "click:I_RYOU_TOPPA", "click:RYOU_TOPPA_RYOU_TOPPA",
                ]
            elif page == "page_kekkai_toppa":
                prefer = [
                    "click:I_START_TOPPA_BUTTON", "click:I_SELECT_RYOU_BUTTON",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_guild",
                          "page_soul_zones", "page_awake_zones", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "Sougenbi":
            # Shortest fight: 庭院→探索→御魂→业原火→挑战 → STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_SOUL_ZONE",
                    "click:PAGE_EXPLORATION_GOTO_SOUL_ZONE",
                ]
            elif page == "page_soul_zones":
                prefer = [
                    "click:I_S_SOUGENBI", "click:S_S_SOUGENBI",
                ]
            elif page == "page_sougenbi":
                prefer = [
                    "click:I_S_FIRE", "click:I_S_FIRE_GREED",
                    "click:I_S_FIRE_ANGER", "click:I_S_FIRE_FOOLERY",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_guild",
                          "page_awake_zones", "page_realm_raid", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "WantedQuests":
            # Shortest fight: seal -> board -> GOTO/FIRE -> STOP_ON_BATTLE.
            # Never prefer RED-BACK while hunting board/quests (9784a932 closed
            # the just-opened panel). Special courtyard may need C_SPECIAL_MAIN.
            if page == "page_main":
                prefer = [
                    "click:I_WQ_SEAL", "click:WQ_WQ_SEAL",
                    "click:I_WQ_DONE", "click:WQ_WQ_DONE",
                    "click:I_WQ_BOX", "click:WQ_WQ_BOX",
                ]
                if bool(getattr(self.runner, "special_main", False)):
                    prefer.append("click:C_SPECIAL_MAIN")
            elif page == "page_wanted":
                prefer = [
                    "click:I_WQC_FIRE", "click:I_WQSE_FIRE",
                    "click:I_WQSE_SPECIAL_FIRE",
                    "click:I_GOTO_1", "click:I_GOTO_2",
                    "click:I_GOTO_3", "click:I_GOTO_4",
                    "click:I_TRACE_ENABLE", "click:I_TRACE_DISABLE",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_exploration", "page_guild", "page_daily",
                          "page_activity", "page_team", None):
                # page=None often means board open but not yet latched — hunt
                # GOTO/FIRE/TRACE/seal; do NOT list BACK (would dismiss board)
                # and NEVER list blind RuleClick C_SPECIAL_MAIN on non-main/None pages!
                prefer = [
                    "click:I_WQC_FIRE", "click:I_WQSE_FIRE",
                    "click:I_WQSE_SPECIAL_FIRE",
                    "click:I_GOTO_1", "click:I_GOTO_2",
                    "click:I_GOTO_3", "click:I_GOTO_4",
                    "click:I_TRACE_ENABLE", "click:I_TRACE_DISABLE",
                    "click:I_WQ_SEAL", "click:WQ_WQ_SEAL",
                    "click:I_WQ_DONE", "click:WQ_WQ_DONE",
                ]
        if self.task == "AbyssShadows":
            # Entry short: 庭院→寮→神社→狭间；不开战。
            if page in ("page_battle", "page_battle_prepare", "page_battle_team",
                          "page_battle_team_exit"):
                # Leftover fight from prior short-proof: leave, do not stop.
                prefer = [
                    "click:GB_EXIT", "click:I_EXIT",
                    "click:GB_EXIT_ENSURE", "click:I_EXIT_ENSURE",
                    "click:GB_EXIT_ENSURE_NEW", "click:I_EXIT_ENSURE_NEW",
                    "click:GB_EXIT_DIALOG_NEW", "click:I_EXIT_DIALOG_NEW",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_RED", "click:I_UI_BACK_RED",
                ]
            elif page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD",
                ]
            elif page == "page_guild":
                prefer = [
                    "click:PAGE_GUILD_TO_SHRIN", "click:I_GUILD_TO_SHRIN",
                    "click:I_CM_SHRINE",
                ]
            elif page == "page_shirin":
                prefer = [
                    "click:I_ABYSS_SHADOWS", "click:RES_ABYSS_SHADOWS",
                    "click:C_ABYSS_SHENSHE_ENTER_ABYSS",
                ]
            elif page == "page_abyss":
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                ]
            elif page in ("page_exploration", "page_daily", "page_activity",
                          "page_collective_missions", "page_touch_fish", None):
                prefer = [
                    "click:CM_CM_CLOSE", "click:I_CM_CLOSE",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:PAGE_MAIN_GOTO_GUILD", "click:I_MAIN_GOTO_GUILD",
                ]
        if self.task == "Secret":
            # Shortest fight: secret zones -> enter -> FIRE -> STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_SECRET_ZONES",
                    "click:PAGE_EXPLORATION_GOTO_SECRET_ZONES",
                ]
            elif page == "page_secret_zones":
                prefer = [
                    "click:I_SE_FIRE", "click:SE_SE_FIRE",
                    "click:I_SE_ENTER", "click:SE_SE_ENTER",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_guild",
                          "page_soul_zones", "page_awake_zones",
                          "page_goryou_realm", "page_bondling_fairyland",
                          "page_shikigami_records", "page_team", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "Tako":
            # Shortest fight: team -> create/FIRE -> STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_TEAM", "click:I_MAIN_GOTO_TEAM",
                ]
            elif page == "page_team":
                prefer = [
                    "click:I_CREATE_ENSURE", "click:I_CREATE_ENSURE_2",
                    "click:I_CREATE_ROOM", "click:I_FORM_TEAM",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page == "page_battle_team":
                prefer = [
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                ]
            elif page == "page_battle_team_exit":
                prefer = [
                    "click:I_UI_CANCEL", "click:UI_UI_CANCEL",
                    "click:I_FALSE", "click:I_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_exploration", "page_guild", "page_daily",
                          "page_activity", "page_summon", "page_secret_zones",
                          "page_shikigami_records", "page_goryou_realm",
                          "page_bondling_fairyland", "page_soul_zones",
                          "page_awake_zones", None):
                prefer = [
                    "click:I_CREATE_ENSURE", "click:I_CREATE_ENSURE_2",
                    "click:I_CREATE_ROOM",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_TEAM", "click:I_MAIN_GOTO_TEAM",
                ]
        if self.task == "GoryouRealm":
            # Shortest fight: 庭院→探索→御灵→挑战 → STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_GORYOU_REALM",
                    "click:PAGE_EXPLORATION_GOTO_GORYOU_REALM",
                ]
            elif page == "page_goryou_realm":
                prefer = [
                    "click:I_GR_FIRE", "click:I_FIRE", "click:GI_FIRE",
                    "click:RES_FIRE",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_guild",
                          "page_soul_zones", "page_awake_zones",
                          "page_secret_zones", "page_bondling_fairyland",
                          "page_shikigami_records", "page_team", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "BondlingFairyland":
            # Shortest fight: bondling -> search/FIRE -> STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
            elif page == "page_exploration":
                prefer = [
                    "click:I_EXPLORATION_GOTO_BONDLING_FAIRYLAND",
                    "click:PAGE_EXPLORATION_GOTO_BONDLING_FAIRYLAND",
                ]
            elif page == "page_bondling_fairyland":
                prefer = [
                    "click:I_BALL_FIRE", "click:I_BF_SEARSH",
                    "click:I_FIRE", "click:GI_FIRE", "click:RES_FIRE",
                    "click:I_CREATE_TEAM",
                ]
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_activity", "page_daily", "page_guild",
                          "page_soul_zones", "page_awake_zones",
                          "page_secret_zones", "page_goryou_realm",
                          "page_shikigami_records", "page_team", None):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_EXPLORATION",
                    "click:I_MAIN_GOTO_EXPLORATION",
                ]
        if self.task == "DemonEncounter":
            # Shortest fight: town->demon map->map node/lantern/FIRE -> STOP_ON_BATTLE.
            # DE_FIND (现世逢魔 portal) is often ClickResponseUnchanged when map nodes
            # already spawned; prefer map node/chest/lantern/small-fire instead.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_TOWN", "click:I_MAIN_GOTO_TOWN",
                ]
            elif page == "page_town":
                prefer = [
                    "click:PAGE_TOWN_GOTO_DEMON_ENCOUNTER",
                    "click:I_TOWN_GOTO_DEMON_ENCOUNTER",
                ]
            elif page in ("page_demon_encounter", None):
                # OAS execute_boss phased:
                #   1) MUST click bottom 首领 (I_DE_BOSS) first — boss will not spawn otherwise
                #   2) then C_DM center to select the red 集结 boss
                #   3) then FIRE / PREPARE. Never FIND/battle without 首领 first.
                # Skip expired 集结 sheet; do not spam 现世 torii.
                # Normal closes: do NOT include top-right sheet X (only when 集结 full).
                closes = [
                    "click:I_JADE_50", "click:I_LETTER_CLOSE",
                ]
                fires = [
                    "click:I_DE_SMALL_FIRE", "click:I_BOSS_FIRE",
                    "click:I_BEST_BOSS_FIRE",
                    "click:I_PREPARE_HIGHLIGHT", "click:GI_PREPARE",
                ]
                boss_btn = ["click:I_DE_BOSS", "click:I_DE_BOSS_BEST"]
                center = ["click:C_DM_BOSS_CLICK"]
                phase = str(getattr(self, "_de_boss_phase", "need_boss") or "need_boss")
                # Already joined courtyard: wait countdown→battle; never exit.
                gather_exits = [
                    "click:I_DE_SHEET_CLOSE",
                    "click:I_LETTER_CLOSE",
                ]
                if self._demon_in_gather_courtyard():
                    self.stats["de_boss_phase"] = "gather_courtyard_wait"
                    prefer = [
                        "click:I_PREPARE_HIGHLIGHT", "click:GI_PREPARE",
                        "click:I_PREPARE_DARK",
                    ]
                elif self._demon_gather_full():
                    # Pre-join detail 300/300 only: top-right red X, then 首领.
                    self._de_boss_phase = "need_boss"
                    self._de_center_tries = 0
                    self.stats["de_boss_phase"] = "gather_full_reselect"
                    try:
                        self._demon_hard_sheet_red_x()
                    except Exception:
                        pass
                    prefer = gather_exits + boss_btn
                else:
                    # If FIRE already visible, take it regardless of phase.
                    fire_up = False
                    for nm in ("I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE"):
                        if self._kekkai_probe_appear(nm):
                            fire_up = True
                            break
                    if fire_up:
                        prefer = closes + fires + center
                    elif phase == "need_boss":
                        # Critical: 首领 first; C_DM is always-executable and must NOT starve 首领.
                        prefer = closes + boss_btn
                    else:
                        # After 首领: center-select boss, then FIRE; re-首领 only as fallback.
                        prefer = closes + fires + center + boss_btn
            elif page in ("page_battle_prepare", "page_battle"):
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:I_PREPARE_DARK",
                    "click:GI_PREPARE", "click:I_BATTLE_START",
                ]
            elif page in ("page_guild", "page_exploration",
                          "page_activity", "page_daily",
                          "page_summon", "page_team"):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_TOWN", "click:I_MAIN_GOTO_TOWN",
                ]

        if self.task == "Hunt":
            # Netherworld: CONFIRM ROI not question text; STOP_ON_BATTLE.
            if page == "page_main":
                prefer = [
                    "click:PAGE_MAIN_GOTO_TOWN", "click:I_MAIN_GOTO_TOWN",
                ]
            elif page == "page_town":
                prefer = [
                    "click:PAGE_TOWN_GOTO_HUNT", "click:I_TOWN_GOTO_HUNT",
                ]
            elif page in ("page_hunt", "page_demon_encounter", None):
                prefer = [
                    "click:I_NW_START_CONFIRM", "click:C_NW_START_CONFIRM",
                    "click:NETHERWORLD_START_CONFIRM", "click:I_UI_CONFIRM",
                    "click:I_UI_CONFIRM_YES", "click:UI_UI_CONFIRM",
                    "click:I_NW_CHALLAGE", "click:NETHERWORLD_NW_CHALLAGE",
                    "click:I_NW", "click:NETHERWORLD_NW",
                    "click:I_PREPARE_HIGHLIGHT", "click:GI_PREPARE",
                    "click:I_FIRE", "click:GI_FIRE",
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                ]
            elif page in ("page_battle_prepare", "page_battle_team"):
                # Must click 准备 drum first; never stop/stall on question here.
                prefer = [
                    "click:I_PREPARE_HIGHLIGHT", "click:GI_PREPARE",
                    "click:I_PREPARE_DARK", "click:I_BATTLE_PREPARE",
                    "click:C_PREPARE", "click:I_BATTLE_START",
                    "click:I_FIRE", "click:GI_FIRE",
                ]
            elif page == "page_battle":
                # Never BACK/exit/leave mid-fight. If 确认退出战斗, cancel only.
                prefer = [
                    "click:I_FALSE", "click:I_UI_CANCEL", "click:UI_UI_CANCEL",
                    "click:I_E_EXIT_CANCEL",
                    "click:I_PREPARE_HIGHLIGHT", "click:GI_PREPARE",
                    "click:I_FIRE",
                ]
            elif page in ("page_guild", "page_exploration", "page_activity",
                          "page_daily", "page_summon", "page_team"):
                prefer = [
                    "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                    "click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                    "click:PAGE_MAIN_GOTO_TOWN", "click:I_MAIN_GOTO_TOWN",
                ]

        if page == "page_area_boss_detail":
            # Invalid challenge: close detail (template-backed) then switch slot.
            if getattr(self, "_ab_invalid_fire", False):
                prefer = ["click:RES_AB_CLOSE_RED", "click:RES_CLOSE_RED",
                          "click:I_AB_CLOSE_RED"]
            else:
                prefer = ["click:RES_FIRE", "click:GI_FIRE"]
        elif page == "page_area_boss":
            # If filter panel already open, battle slots first; else open filter.
            filt_open = False
            runner = self.runner
            opened = getattr(runner, "I_AB_FILTER_OPENED", None)
            if opened is not None and hasattr(runner, "appear"):
                try:
                    filt_open = bool(runner.appear(opened))
                except Exception:
                    filt_open = False
            battles = [
                "click:RES_BATTLE_1",
                "click:RES_BATTLE_2",
                "click:RES_BATTLE_3",
            ]
            if getattr(self, "_ab_rotate_battles", False):
                battles = [
                    "click:RES_BATTLE_2",
                    "click:RES_BATTLE_3",
                    "click:RES_BATTLE_1",
                ]
            tried = getattr(self, "_ab_tried_battles", set()) or set()
            battles = [b for b in battles if b.split(":", 1)[-1] not in tried]
            if filt_open:
                prefer = battles + ["click:RES_FIRE"]
            else:
                prefer = ["click:RES_FILTER"] + battles
        cands = []
        try:
            cands = list(self.model.predict_topk(state, k=5))
        except Exception:
            cands = []
        # Merge preference order first, then topk
        ordered = []
        seen = set()
        for lab in prefer + [c[0] for c in cands] + ([label] if label else []):
            if lab and lab not in seen:
                seen.add(lab)
                ordered.append(lab)
        # Attach probs from topk where available
        pmap = {lab: p for lab, p in cands}
        if label is not None:
            pmap.setdefault(label, prob)
        for lab in ordered:
            if lab in banned:
                continue
            if (self._demon_should_defer(lab, state) or self._area_boss_should_defer_fire(lab, state)
                    or self._kekkai_should_defer(lab, state)
                    or self._talisman_should_defer(lab, state)
                    or self._delegation_should_defer(lab, state)
                    or self._pets_should_defer(lab, state)
                    or self._souls_should_defer(lab, state)
                    or self._evo_should_defer(lab, state)
                    or self._queue_should_defer(lab, state)
                    or self._backrow_should_defer(lab, state)):
                continue
            # Only accept if executable / appear when RuleImage
            if self._label_likely_executable(lab):
                src = source
                if lab != label:
                    src = "prefer_gate" if label is None else "cooldown_rerank"
                return lab, float(pmap.get(lab, prob or 0.0)), src, label
        return None, float(prob or 0.0), "cooldown_exhausted", label


    def _talisman_should_defer(self, label, state):
        if self.task != "TalismanPass" or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        if page == "page_main" and target in (
                "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD"):
            return True
        if page == "page_daily" and target in (
                "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW", "I_BACK_DAILY"):
            if self._kekkai_probe_appear(
                    "I_TP_GET_ALL", "I_RED_POINT_TASK", "I_RED_POINT_LEVEL"):
                return True
        return False


    def _delegation_should_defer(self, label, state):
        if self.task != "Delegation" or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        # On path to delegation: do not exit exploration via yellow-back.
        if page == "page_exploration" and target in (
                "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
            if self._kekkai_probe_appear(
                    "I_EXPLORATION_GOTO_DELEGATION", "I_CHECK_EXPLORATION"):
                return True
        if page == "page_main" and target in (
                "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM"):
            return True
        if page == "page_delegation" and target in (
                "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
            if self._kekkai_probe_appear(
                    "I_REWARDS_GET", "I_REWARDS_DONE", "I_REWARDS_CHAT",
                    "I_D_START", "I_D_CONFIRM", "I_REWARDS_MIN"):
                return True
        return False

    def _pets_should_defer(self, label, state):
        if self.task != "Pets" or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        if page == "page_main" and (
                target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                    "PET_PET_CLAW", "I_PET_CLAW")
                or ("PET_HOUSE" in target and target not in (
                    "I_PET_HOUSE", "PET_PET_HOUSE"))):
            # Claw is on pet page; on main prefer house entry.
            # Costume MAIN*_PET_HOUSE often false-positive — defer.
            return True
        if page == "page_pet" and target in (
                "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
                "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE"):
            # Stay on pet page until feed/skip done; claw opens feast panel.
            if self._kekkai_probe_appear(
                    "I_PET_FEAST", "I_PET_FEED", "I_PET_SKIP", "I_PET_CLAW"):
                return True
            # Even without probe hit, do not leave pet page until fed.
            if getattr(self, "_pets_fed", 0) <= 0:
                return True
        return False

    def _delegation_progress_stop(self, page):
        """Stop after one claim or one dispatch start. Template evidence only."""
        if self.task != "Delegation":
            return None
        if getattr(self, "_deleg_claimed", 0) > 0:
            return "claimed"
        if getattr(self, "_deleg_dispatched", 0) > 0:
            return "dispatched"
        if page == "page_delegation":
            # Completed-row OCR means work remains — never empty-stop.
            try:
                if self.runner.ocr_appear(self.runner.O_D_DONE):
                    self._deleg_seen = 0
                    return None
            except Exception:
                pass
            if self._kekkai_probe_appear("I_REWARDS_MIN", "I_CHECK_DELEGATION"):
                if not self._kekkai_probe_appear(
                        "I_REWARDS_GET", "I_REWARDS_DONE", "I_REWARDS_CHAT",
                        "I_REWARDS_FALSE", "I_D_START", "I_D_CONFIRM"):
                    seen = getattr(self, "_deleg_seen", 0) + 1
                    self._deleg_seen = seen
                    if seen >= 3:
                        return "nothing_to_do"
        return None


    def _evo_should_defer(self, label, state):
        if self.task not in ("EvoZone", "Orochi") or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        if "RANDOM_CLICK" in target:
            return True
        # Ban gacha / recharge / mall taps.
        if target in ("PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON",
                      "PAGE_MAIN_GOTO_MALL", "I_MAIN_GOTO_MALL",
                      "I_MALL", "I_SUMMON"):
            return True
        if page == "page_main" and target in (
                "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                "PAGE_MAIN_GOTO_SHIKIGAMI_RECORDS",
                "I_MAIN_GOTO_SHIKIGAMI_RECORDS",
                "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM"):
            return True
        if page == "page_exploration" and target in (
                "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                "I_EXPLORATION_GOTO_AREA_BOSS", "I_AREA_BOSS",
                "I_EXPLORATION_GOTO_DELEGATION",
                "I_EXPLORATION_GOTO_AWAKE_ZONE",
                "I_EXPLORATION_GOTO_SOUL_ZONE"):
            want = ("I_EXPLORATION_GOTO_AWAKE_ZONE"
                    if self.task == "EvoZone"
                    else "I_EXPLORATION_GOTO_SOUL_ZONE")
            # Keep the wanted entry; defer the other exploration exits.
            if target != want.split(":")[-1] and self._kekkai_probe_appear(want):
                return True
            if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW") and                     self._kekkai_probe_appear(want):
                return True
        # On soul/awake: defer BACK when challenge affordances are visible.
        if page == "page_soul_zones" and self.task == "Orochi":
            if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                if self._kekkai_probe_appear(
                        "I_OROCHI_FIRE", "I_OROCHI", "I_FORM_TEAM"):
                    return True
        if page == "page_awake_zones" and self.task == "EvoZone":
            if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                if self._kekkai_probe_appear(
                        "I_EVOZONE_FIRE", "I_FORM_TEAM", "I_FIRE_KIRIN",
                        "I_WIND_KIRIN", "I_WATER_KIRIN", "I_LIGHTNING_KIRIN"):
                    return True
        return False


    def _souls_should_defer(self, label, state):
        if self.task != "SoulsTidy" or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        # Hard ban: never random-tap during SoulsTidy live.
        if "RANDOM_CLICK" in target:
            return True
        # Only I_ST_* / detail / known nav/back are allowed on tidy path.
        allow_prefix = ("I_ST_", "C_ST_", "st_detail", "PAGE_MAIN_GOTO_SHIKIGAMI",
                        "I_MAIN_GOTO_SHIKIGAMI", "I_CHECK_RECORDS",
                        "UI_UI_BACK_", "I_UI_BACK_")
        if page in ("page_shikigami_records", "page_souls", None):
            if not any(target.startswith(p) or target == p for p in allow_prefix):
                if target not in ("st_detail",):
                    return True
        if page in ("page_shikigami_records", "page_souls") and target in (
                "st_detail", "C_ST_DETAIL"):
            if self._kekkai_probe_appear(
                    "I_ST_SOULS", "I_ST_TIDY", "I_ST_BONGNA", "I_ST_GREED"):
                return True
        if page == "page_main" and target in (
                "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY"):
            return True
        return False




    def _evo_progress_stop(self, page):
        # Battle-depth: do NOT stop at zone entry. STOP_ON_BATTLE handles fight.
        # Account block: challenge button missing / gray after entering zone.
        if self.task == "EvoZone":
            if getattr(self, "_evo_account_blocked", False):
                return "account_blocked"
            return None
        if self.task == "Orochi":
            if getattr(self, "_evo_account_blocked", False):
                return "account_blocked"
            return None
        return None

    def _backrow_should_defer(self, label, state):
        back = ("RealmRaid", "RyouToppa", "Sougenbi", "WantedQuests",
                "AbyssShadows", "Secret", "Tako", "GoryouRealm",
                "BondlingFairyland")
        if self.task not in back or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        if "RANDOM_CLICK" in target:
            return True
        battleish = ("I_FIRE", "GI_FIRE", "RES_FIRE", "I_FORM_TEAM",
                     "I_S_FIRE", "I_S_FIRE_GREED", "I_S_FIRE_ANGER",
                     "I_S_FIRE_FOOLERY", "I_ABYSS_FIRE", "I_START_TOPPA_BUTTON",
                     "WQC_FIRE", "I_WQC_FIRE", "WQ_WQSE_FIRE",
                     "I_SE_FIRE", "I_GR_FIRE", "I_BALL_FIRE",
                     "I_CREATE_ROOM", "I_ADD_5_1", "I_ADD_4_1")
        # Battle-depth tasks: allow their challenge buttons.
        _allow_fire = {
            "Sougenbi": ("I_S_FIRE", "I_S_FIRE_GREED", "I_S_FIRE_ANGER",
                         "I_S_FIRE_FOOLERY", "I_FIRE", "GI_FIRE", "RES_FIRE"),
            "GoryouRealm": ("I_GR_FIRE", "I_FIRE", "GI_FIRE", "RES_FIRE"),
            "RealmRaid": ("I_FIRE", "I_FIRE_AGAIN", "GI_FIRE", "RES_FIRE",
                          "C_PARTITION_1", "C_PARTITION_2", "C_PARTITION_3",
                          "C_PARTITION_4", "I_MEDAL_0", "I_MEDAL_1",
                          "I_MEDAL_2", "I_MEDAL_3", "I_MEDAL_4", "I_MEDAL_5"),
            "RyouToppa": ("I_START_TOPPA_BUTTON", "I_SELECT_RYOU_BUTTON",
                          "I_FIRE", "GI_FIRE", "RES_FIRE"),
            "WantedQuests": ("I_WQC_FIRE", "I_WQSE_FIRE", "I_WQSE_SPECIAL_FIRE",
                             "WQC_FIRE", "WQ_WQSE_FIRE", "I_GOTO_1", "I_GOTO_2",
                             "I_GOTO_3", "I_GOTO_4", "I_FIRE", "GI_FIRE",
                             "RES_FIRE"),
            "Secret": ("I_SE_FIRE", "I_SE_ENTER", "SE_SE_ENTER", "SE_SE_FIRE",
                       "I_FIRE", "GI_FIRE", "RES_FIRE"),
            "BondlingFairyland": ("I_BALL_FIRE", "I_BF_SEARSH", "I_CREATE_TEAM",
                                  "I_FIRE", "GI_FIRE", "RES_FIRE"),
            "Tako": ("I_CREATE_ROOM", "I_CREATE_ENSURE", "I_CREATE_ENSURE_2",
                     "I_FORM_TEAM", "I_FIRE", "GI_FIRE", "RES_FIRE",
                     "I_ADD_5_1", "I_ADD_4_1"),
        }
        # AbyssShadows is entry-only (不开战): never prepare/fire; leave leftover.
        if self.task == "AbyssShadows":
            if ("PREPARE" in target or target in battleish
                    or target.endswith("_FIRE")
                    or target in ("GI_FIRE", "RES_FIRE", "I_FIRE", "GI_PREPARE")):
                return True
        if self.task in _allow_fire and (
                target in _allow_fire[self.task] or target.endswith("_FIRE")):
            pass  # do not defer
        elif target in battleish or target.endswith("_FIRE"):
            return True
        if self.task in ("RealmRaid", "RyouToppa", "Sougenbi"):
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM"):
                return True
            if page == "page_exploration" and target in (
                    "I_EXPLORATION_GOTO_AREA_BOSS", "I_AREA_BOSS",
                    "I_EXPLORATION_GOTO_DELEGATION",
                    "I_EXPLORATION_GOTO_AWAKE_ZONE"):
                want = ("I_EXPLORATION_GOTO_REALM_RAID"
                        if self.task in ("RealmRaid", "RyouToppa")
                        else "I_EXPLORATION_GOTO_SOUL_ZONE")
                if target != want and self._kekkai_probe_appear(want):
                    return True
            if page == "page_realm_raid" and self.task == "RyouToppa":
                if target in ("UI_UI_BACK_RED", "I_UI_BACK_RED", "RES_FIRE",
                              "I_FIRE") and self._kekkai_probe_appear("I_RYOU_TOPPA"):
                    return True
            if page == "page_realm_raid" and self.task == "RealmRaid":
                if target in ("UI_UI_BACK_RED", "I_UI_BACK_RED",
                              "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                    return True
            if page == "page_kekkai_toppa" and self.task == "RyouToppa":
                if target in ("UI_UI_BACK_RED", "I_UI_BACK_RED",
                              "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                    return True
            if page == "page_soul_zones" and self.task == "Sougenbi":
                if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                    if self._kekkai_probe_appear("I_S_SOUGENBI"):
                        return True
            if page == "page_sougenbi" and self.task == "Sougenbi":
                if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                              "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                              "UI_UI_BACK_RED", "I_UI_BACK_RED"):
                    return True
        if self.task == "WantedQuests":
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY"):
                if self._kekkai_probe_appear("I_WQ_SEAL", "I_WQ_DONE", "I_WQ_BOX"):
                    return True
            # Board open OR seal just clicked on courtyard OR transitional null: never BACK.
            if target in ("UI_UI_BACK_RED", "I_UI_BACK_RED",
                          "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                          "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE"):
                if page in ("page_wanted", None) or (
                        page == "page_main"
                        and int(getattr(self, "_wq_seal_click", 0) or 0) > 0):
                    return True
        if self.task == "AbyssShadows":
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY"):
                return True
            if page == "page_guild" and target in (
                    "KU_GUILD_REALM", "I_GUILD_REALM"):
                if self._kekkai_probe_appear("I_GUILD_TO_SHRIN", "I_CM_SHRINE"):
                    return True
            if page == "page_shirin" and target in (
                    "CM_CM_CM", "I_CM_CM"):
                if self._kekkai_probe_appear("I_ABYSS_SHADOWS", "I_CHECK_ABYSS"):
                    return True
        if self.task in ("Secret", "GoryouRealm", "BondlingFairyland"):
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM"):
                return True
            if page == "page_goryou_realm" and self.task == "GoryouRealm":
                if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                              "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                              "UI_UI_BACK_RED", "I_UI_BACK_RED"):
                    return True
            if page == "page_exploration":
                want = {
                    "Secret": "I_EXPLORATION_GOTO_SECRET_ZONES",
                    "GoryouRealm": "I_EXPLORATION_GOTO_GORYOU_REALM",
                    "BondlingFairyland": "I_EXPLORATION_GOTO_BONDLING_FAIRYLAND",
                }[self.task]
                distractors = (
                    "I_EXPLORATION_GOTO_AREA_BOSS", "I_AREA_BOSS",
                    "I_EXPLORATION_GOTO_DELEGATION",
                    "I_EXPLORATION_GOTO_AWAKE_ZONE",
                    "I_EXPLORATION_GOTO_SOUL_ZONE",
                    "I_EXPLORATION_GOTO_REALM_RAID",
                    "I_EXPLORATION_GOTO_SECRET_ZONES",
                    "I_EXPLORATION_GOTO_GORYOU_REALM",
                    "I_EXPLORATION_GOTO_BONDLING_FAIRYLAND",
                )
                if target in distractors and target != want:
                    if self._kekkai_probe_appear(want):
                        return True
            if page in ("page_secret_zones", None, "") and self.task == "Secret":
                if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                              "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                              "UI_UI_BACK_RED", "I_UI_BACK_RED",
                              "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE"):
                    # Allow one intentional leave only after no-fire stop flagged.
                    if not getattr(self, "_se_no_fire", False):
                        return True
            if page == "page_goryou_realm" and self.task == "GoryouRealm":
                if target.startswith("C_GR_") or target in (
                        "GR_GR_C_1", "GR_GR_C_2", "GR_GR_C_3", "GR_GR_C_4"):
                    return True
            if page == "page_bondling_fairyland" and self.task == "BondlingFairyland":
                if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                              "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                              "UI_UI_BACK_RED", "I_UI_BACK_RED"):
                    return True
        if self.task == "Tako":
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_SHIKIGAMI_RECORDS",
                    "I_MAIN_GOTO_SHIKIGAMI_RECORDS",
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON",
                    "PAGE_MAIN_GOTO_MALL", "I_MAIN_GOTO_MALL"):
                return True
            if page in ("page_team", "page_battle_team") and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED"):
                return True
            # Only allow FIRE once in-room (same gate as Gold).
            if page == "page_team" and target in (
                    "I_FIRE", "GI_FIRE", "RES_FIRE"):
                if not (self._kekkai_probe_appear("I_ADD_5_1", "I_ADD_4_1")
                        or (hasattr(self.runner, "is_in_room")
                            and self.runner.is_in_room())):
                    return True
            if page == "page_shikigami_records" and target in (
                    "SS_SOUL_PRESET", "I_ST_SOULS", "I_ST_BONGNA"):
                return True
        return False

    def _backrow_progress_stop(self, page):
        if self.task == "RealmRaid":
            # Battle-depth: do not stop at entry; STOP_ON_BATTLE ends fight.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            if getattr(self, "_rr_no_target", False):
                return "ticket_insufficient"
            return None
        if self.task == "RyouToppa":
            # Battle-depth; reward-only board => already_done / not_open.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            if self._kekkai_probe_appear("I_RYOU_REWARD", "I_RYOU_REWARD_90"):
                if not self._kekkai_probe_appear(
                        "I_START_TOPPA_BUTTON", "I_SELECT_RYOU_BUTTON", "I_FIRE"):
                    return "already_done"
            return None
        if self.task == "Sougenbi":
            # Battle-depth: do not stop at entry; STOP_ON_BATTLE ends fight.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            return None
        if self.task == "WantedQuests":
            # Battle-depth: keep going past board; STOP_ON_BATTLE ends fight.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            if getattr(self, "_wq_already_done", False):
                return "already_done"
            if getattr(self, "_wq_no_target", False):
                return "no_target"
            seals = int(getattr(self, "_wq_seal_click", 0) or 0)
            boardish = (page == "page_wanted" or self._kekkai_probe_appear(
                "I_TRACE_ENABLE", "I_TRACE_DISABLE", "I_GOTO_1", "I_GOTO_2",
                "I_GOTO_3", "I_GOTO_4", "I_WQC_FIRE", "I_WQSE_FIRE",
                "I_WQ_CHECK_TASK"))
            actionable = self._kekkai_probe_appear(
                "I_TRACE_ENABLE", "I_TRACE_DISABLE", "I_GOTO_1", "I_GOTO_2",
                "I_GOTO_3", "I_GOTO_4", "I_WQC_FIRE", "I_WQSE_FIRE",
                "I_WQSE_SPECIAL_FIRE", "I_WQ_INVITE_ENSURE", "I_WQ_INVITE_CANCEL")
            # Require a couple of idle board polls so TRACE/GOTO can settle
            # before declaring already_done (avoid instant stop after seal).
            if page == "page_wanted" and not actionable:
                self._wq_board_idle = int(
                    getattr(self, "_wq_board_idle", 0) or 0) + 1
            elif actionable:
                self._wq_board_idle = 0
            idle = int(getattr(self, "_wq_board_idle", 0) or 0)
            if seals >= 1 and not actionable and idle >= 2 and (
                    page == "page_wanted"
                    or self._kekkai_probe_appear("I_UI_BACK_RED", "UI_UI_BACK_RED")):
                return "already_done"
            # Seal thrash still on courtyard, board never latched.
            if seals >= 3 and page == "page_main" and not boardish:
                return "no_target"
            return None
        if self.task == "AbyssShadows":
            if page == "page_abyss" or self._kekkai_probe_appear(
                    "I_CHECK_ABYSS", "I_ABYSS_NAVIGATION"):
                return "entered_abyss"
            if self._kekkai_probe_appear("I_CHECK_FINISH"):
                return "already_done"
            # On shrine with no abyss entry visible after arrival.
            if (page == "page_shirin"
                    and getattr(self, "_as_shrine_seen", 0) > 0
                    and not self._kekkai_probe_appear(
                        "I_ABYSS_SHADOWS", "I_CHECK_ABYSS")):
                return "not_open"
            return None
        if self.task == "Secret":
            # Battle-depth; finished mark / missing fire => account block.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            if getattr(self, "_se_no_fire", False):
                return "already_done"
            if self._kekkai_probe_appear("I_SE_FINISHED_1") and not self._kekkai_probe_appear(
                    "I_SE_FIRE", "I_FIRE"):
                return "already_done"
            return None
        if self.task == "Tako":
            # Battle-depth like Gold; create stuck / inert => ticket_insufficient.
            if getattr(self, "_queue_create_stuck", False) or int(
                    self.stats.get("ticket_insufficient", 0) or 0) > 0:
                return "ticket_insufficient"
            if getattr(self, "_backrow_account_blocked", False):
                return "ticket_insufficient"
            return None
        if self.task == "GoryouRealm":
            # Battle-depth: do not stop at entry; STOP_ON_BATTLE ends fight.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            return None
        if self.task == "BondlingFairyland":
            # Battle-depth: do not stop at entry; STOP_ON_BATTLE ends fight.
            if getattr(self, "_backrow_account_blocked", False):
                return "account_blocked"
            return None
        return None


    def _exploration_chapter_select(self):
        """Pick a chapter then press 探索; or fight buttons if already inside."""
        r = self.runner
        try:
            if hasattr(r, "screenshot"):
                r.screenshot()
        except Exception:
            pass
        # Already inside map / ready to explore / fight.
        for nm in ("I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                   "I_BATTLE_START", "I_E_EXPLORATION_CLICK",
                   "I_E_EXPLORATION_OPEN", "I_E_SURE_BUTTON"):
            rule = getattr(r, nm, None)
            if rule is None:
                continue
            try:
                if r.appear(rule):
                    r.click(rule)
                    return nm
            except Exception:
                continue
        # Prefer OAS chapter latch when available (config level + swipe + open).
        try:
            if hasattr(r, "open_expect_level"):
                if r.open_expect_level():
                    # After latch, press 探索 if visible.
                    for nm in ("I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN"):
                        rule = getattr(r, nm, None)
                        if rule is not None and r.appear(rule):
                            r.click(rule)
                            return f"open_expect_level+{nm}"
                    return "open_expect_level"
        except Exception:
            pass
        ocr = getattr(r, "O_E_EXPLORATION_LEVEL_NUMBER", None)
        if ocr is not None:
            texts = []
            try:
                results = ocr.detect_and_ocr(r.device.image)
                for res in results or []:
                    t = getattr(res, "ocr_text", None) or getattr(res, "text", "")
                    if t:
                        texts.append(str(t).strip())
            except Exception:
                texts = []
            for t in reversed(texts):
                try:
                    ocr.keyword = t
                    if r.ocr_appear_click(ocr, interval=0):
                        return f"chapter:{t}"
                except Exception:
                    continue
                finally:
                    try:
                        ocr.keyword = ""
                    except Exception:
                        pass
            if texts:
                try:
                    roi = getattr(ocr, "roi", None) or getattr(ocr, "area", None)
                    if roi and len(roi) >= 4:
                        x = int(roi[0] + roi[2] / 2)
                        y = int(roi[1] + roi[3] / 2)
                        if r.device.click(x=x, y=y,
                                         control_name="exploration_chapter_roi") is not False:
                            return "chapter_roi"
                except Exception:
                    pass
        for nm in ("S_SWIPE_LEVEL_DOWN", "S_SWIPE_LEVEL_UP"):
            swipe = getattr(r, nm, None)
            if swipe is None:
                continue
            try:
                r.swipe(swipe)
                return nm
            except Exception:
                continue
        try:
            if r.device.click(x=1127, y=400,
                             control_name="exploration_chapter_fallback") is not False:
                return "chapter_fallback"
        except Exception:
            pass
        return None

    def _youkai_zone_select(self):
        """Select 金币/经验妖怪, then click 创建房间/确认/挑战 when ready."""
        r = self.runner
        name = "金币妖怪" if self.task == "GoldYoukai" else "经验妖怪"
        try:
            if hasattr(r, "screenshot"):
                r.screenshot()
        except Exception:
            pass
        # Ensure popup first.
        for nm in ("I_CREATE_ENSURE", "I_CREATE_ENSURE_2"):
            rule = getattr(r, nm, None)
            if rule is None:
                continue
            try:
                if r.appear(rule):
                    r.click(rule)
                    return nm
            except Exception:
                continue
        # Fire only once inside a room (member slots present or fire button).
        in_room = False
        try:
            if hasattr(r, "is_in_room"):
                in_room = bool(r.is_in_room())
        except Exception:
            in_room = False
        if in_room or self._kekkai_probe_appear("I_ADD_5_1", "I_ADD_4_1"):
            for nm in ("I_FIRE", "GI_FIRE", "RES_FIRE"):
                rule = getattr(r, nm, None)
                if rule is None:
                    continue
                try:
                    if r.appear(rule):
                        r.click(rule)
                        return nm
                except Exception:
                    continue
        # Detect current zone title.
        selected = False
        try:
            if self.task == "GoldYoukai" and hasattr(r, "_gold_zone_selected"):
                selected = bool(getattr(r, "appear")(r.I_CHECK_TEAM) and r._gold_zone_selected())
            else:
                ocr = getattr(r, "O_GR_ZONES_NAME", None)
                if ocr is not None:
                    txt = str(ocr.ocr(r.device.image) or "")
                    key = "金币" if self.task == "GoldYoukai" else "经验"
                    selected = key in txt
        except Exception:
            selected = False
        if not selected:
            try:
                if hasattr(r, "check_zones") and r.check_zones(name):
                    return f"zone:{name}"
            except Exception:
                pass
            try:
                lst = getattr(r, "L_TEAM_LIST", None)
                if lst is not None and hasattr(r, "list_find"):
                    pos = r.list_find(lst, name, max_swipe=8)
                    if pos and isinstance(pos, tuple) and len(pos) >= 2:
                        if r.device.click(x=pos[0], y=pos[1],
                                         control_name="youkai_zone") is not False:
                            return f"zone_click:{name}"
            except Exception:
                pass
            return None
        # Zone OK → capped raw create (DO NOT call OAS create_room(): it can
        # spin forever when appear_then_click never increments). 3 inert creates
        # ⇒ 挑战票不足 / create stuck → stop.
        import time as _t
        fails = int(getattr(self, "_gold_create_fails", 0) or 0)
        create = getattr(r, "I_CREATE_ROOM", None)
        if create is not None:
            try:
                if r.appear(create):
                    r.click(create)
                    ensured = False
                    for _ in range(8):
                        try:
                            r.screenshot()
                        except Exception:
                            pass
                        for nm in ("I_CREATE_ENSURE", "I_CREATE_ENSURE_2"):
                            rule = getattr(r, nm, None)
                            if rule is not None and r.appear(rule):
                                r.click(rule)
                                self._gold_create_fails = 0
                                return "I_CREATE_ROOM+ENSURE"
                        # Already in room?
                        try:
                            if hasattr(r, "is_in_room") and r.is_in_room():
                                self._gold_create_fails = 0
                                return "I_CREATE_ROOM+IN_ROOM"
                        except Exception:
                            pass
                        if self._kekkai_probe_appear("I_ADD_5_1", "I_ADD_4_1",
                                                     "I_FIRE", "GI_FIRE"):
                            self._gold_create_fails = 0
                            return "I_CREATE_ROOM+IN_ROOM"
                        _t.sleep(0.2)
                    fails += 1
                    self._gold_create_fails = fails
                    if fails >= 3:
                        self._queue_create_stuck = True
                        self._queue_account_blocked = True
                        self.stats["ticket_insufficient"] = 1
                        return "ticket_insufficient"
                    return "I_CREATE_ROOM"
                # Zone selected but create button missing → also treat as no ticket.
                fails += 1
                self._gold_create_fails = fails
                if fails >= 3:
                    self._queue_create_stuck = True
                    self._queue_account_blocked = True
                    self.stats["ticket_insufficient"] = 1
                    return "ticket_insufficient"
                return f"zone_ok_no_create:{name}"
            except Exception:
                pass
        fails += 1
        self._gold_create_fails = fails
        if fails >= 3:
            self._queue_create_stuck = True
            self._queue_account_blocked = True
            self.stats["ticket_insufficient"] = 1
            return "ticket_insufficient"
        return f"zone_ok:{name}"


    def _queue_should_defer(self, label, state):
        """Low-cost queue: ban RANDOM / battles / off-path exits."""
        if not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        # ANY task: exploration 「确认退出」dialog — force prefer EXIT_CONFIRM.
        if self._kekkai_probe_appear("I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT"):
            if target in (
                    "I_E_EXIT_CONFIRM", "I_UI_CONFIRM_YES",
                    "I_HARVEST_MAIL_CONFIRM", "I_UI_CONFIRM",
                    "I_UI_CONFIRM_SAMLL"):
                return False
            # Defer BACK/CANCEL/fight so prefer-gate can click 确认.
            if target in (
                    "I_E_EXIT_CANCEL", "I_FALSE", "UI_UI_CANCEL", "I_UI_CANCEL",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
                    "EXPLORATION_CHAPTER_SELECT",
                    "I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN",
                    "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                    "I_BATTLE_START", "I_E_SURE_BUTTON",
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD"):
                return True
        queue = ("CollectiveMissions", "WeeklyTrifles", "WeeklyPurchase",
                 "GoldYoukai", "ExperienceYoukai", "Exploration",
                 "DailyTrifles", "FindJade", "MemoryScrolls")
        if self.task not in queue:
            return False
        if "RANDOM_CLICK" in target:
            return True
        battleish = ("I_FIRE", "GI_FIRE", "RES_FIRE", "I_FORM_TEAM",
                     "I_CREATE_ROOM", "I_ADD_5_1", "I_ADD_4_1")
        if target in battleish or target.endswith("_FIRE"):
            return True
        if self.task == "CollectiveMissions":
            worked = (int(getattr(self, "_cm_claimed", 0) or 0) > 0
                      or int(getattr(self, "_cm_submitted", 0) or 0) > 0)
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON"):
                return True
            if page == "page_guild" and target in (
                    "KU_GUILD_REALM", "I_GUILD_REALM",
                    "KU_GUILD_EXPAND", "I_GUILD_EXPAND"):
                if worked or getattr(self, "_cm_want_close", False):
                    return False
                if self._kekkai_probe_appear("I_GUILD_TO_SHRIN", "I_CM_SHRINE"):
                    return True
            if page == "page_shirin" and target in ("CM_CM_CM", "I_CM_CM"):
                if worked or getattr(self, "_cm_want_close", False):
                    return True
            if page == "page_collective_missions" and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "CM_CM_CLOSE", "I_CM_CLOSE"):
                if self._kekkai_probe_appear(
                        "I_CM_GET_REWARD", "I_CM_REWARDS", "I_CM_PRESENT",
                        "I_FEED_SUBMIT", "I_SL_SUBMIT",
                        "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4"):
                    return True
            if page == "page_collective_missions" and target in (
                    "C_CM_1", "C_CM_2", "C_CM_3",
                    "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4"):
                if getattr(self, "_cm_want_close", False):
                    return True
                if (int(getattr(self, "_cm_submitted", 0) or 0) >= 4
                        and not self._kekkai_probe_appear(
                            "I_FEED_SUBMIT", "I_SL_SUBMIT")):
                    self._cm_want_close = True
                    return True
            if page == "page_collective_missions" and target in (
                    "CM_CM_SWITCH", "I_CM_SWITCH"):
                if not self._kekkai_probe_appear(
                        "I_CM_GET_REWARD", "I_CM_REWARDS", "I_CM_PRESENT",
                        "I_FEED_SUBMIT", "I_SL_SUBMIT",
                        "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4"):
                    if getattr(self, "_cm_switch_clicks", 0) >= 2:
                        return True
        if self.task == "DailyTrifles":
            # Ban shop/summon wander — burns budget then BACK thrash.
            if target in (
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON",
                    "PAGE_MAIN_GOTO_MALL", "I_MAIN_GOTO_MALL",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "SM_BLUE_TICKET", "I_BLUE_TICKET", "I_TICKET_BUY",
                    "STORE_ROOM_GIFT",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION"):
                return True
            if page in ("page_mall", "page_mall_recommend", "page_summon",
                        "page_mall_special", "page_shop") and target in (
                    "I_ROOM_GIFT", "I_GIFT_SIGN", "STORE_ROOM_GIFT",
                    "SM_BLUE_TICKET", "I_BLUE_TICKET"):
                return True
            # Wrong panel: close CM/shrine; do not farm READ_ALL_MAIL FPs.
            if page in ("page_collective_missions", "page_shirin"):
                real_mail = self._kekkai_probe_appear(
                    "I_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_CONFIRM",
                    "I_HARVEST_MAIL_COPY", "I_UI_REWARD")
                if target in ("I_READ_ALL_MAIL", "I_HARVEST_MAIL",
                              "DT_HARVEST_MAIL", "I_HARVEST_MAIL_ALL",
                              "DT_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_COPY",
                              "I_DT_HARVEST_MAIL_COPY2",
                              "DT_HARVEST_MAIL_COPY2") and not real_mail:
                    return True
                if target in ("CM_CM_CLOSE", "I_CM_CLOSE",
                              "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                              "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                              "UI_UI_BACK_RED", "I_UI_BACK_RED"):
                    return False
            if (getattr(self, "_dt_want_leave_courtyard", False)
                    and page == "page_courtyard_affairs"
                    and target in ("DT_ONE_COMPLETE", "I_ONE_COMPLETE")):
                # Leaving via left gold back; do not keep tapping ONE_COMPLETE.
                return True
            # ONE_COMPLETE false-matches main UI (~1114,589). Require affairs check.
            if target in ("DT_ONE_COMPLETE", "I_ONE_COMPLETE"):
                if not self._kekkai_probe_appear(
                        "I_CHECK_COURTYARD_AFFAIRS", "DT_CHECK_COURTYARD_AFFAIRS"):
                    return True
            # Don't dive into courtyard until mail pass — unless main wait-stall.
            if target in ("DT_ENTER_COURTYARD_AFFAIRS", "I_ENTER_COURTYARD_AFFAIRS",
                          "I_ENTER_DAILY"):
                if getattr(self, "_dt_courtyard_done", False):
                    return True
                if (not getattr(self, "_dt_mail_pass_done", False)
                        and int(getattr(self, "_dt_wait_main", 0) or 0) < 2):
                    return True
            confirm_up = self._kekkai_probe_appear("I_HARVEST_MAIL_CONFIRM")
            reward_up = self._kekkai_probe_appear("I_UI_REWARD")
            # After 一键领取 / while 确定 visible: do not re-tap ALL.
            if (confirm_up or reward_up
                    or (getattr(self, "_dt_mail_claimed", 0) > 0
                        and not getattr(self, "_dt_mail_confirmed", False))):
                if target in (
                        "I_HARVEST_MAIL_ALL", "DT_HARVEST_MAIL_ALL",
                        "I_READ_ALL_MAIL", "I_HARVEST_MAIL_COPY",
                        "I_HARVEST_MAIL", "DT_HARVEST_MAIL"):
                    return True
            # Never BACK/CLOSE while confirm/reward overlays remain.
            if target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
                    "CM_CM_CLOSE", "I_CM_CLOSE",
                    "I_DT_HARVEST_MAIL_COPY2"):
                if confirm_up or reward_up:
                    return True
                if (getattr(self, "_dt_mail_open", False)
                        and not getattr(self, "_dt_mail_confirmed", False)):
                    if self._kekkai_probe_appear(
                            "I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL",
                            "I_HARVEST_MAIL_CONFIRM", "I_HARVEST_MAIL_COPY"):
                        return True
            # Keep harvesting mail entry off until panel claim done.
            if target in ("I_HARVEST_MAIL", "DT_HARVEST_MAIL") and (
                    getattr(self, "_dt_mail_claimed", 0) == 0
                    and getattr(self, "_dt_mail_open", False)):
                if self._kekkai_probe_appear(
                        "I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL",
                        "I_HARVEST_MAIL_CONFIRM"):
                    return True
        if self.task == "WeeklyTrifles":
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM"):
                return True
            if page == "page_touch_fish" and target in (
                    "I_WT_TF_GOTO_MAIN", "TOUCH_FISH_WT_TF_GOTO_MAIN",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                return True
            if page == "page_guild" and target in (
                    "KU_GUILD_REALM", "I_GUILD_REALM",
                    "PAGE_GUILD_TO_SHRIN", "I_GUILD_TO_SHRIN",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                if self._kekkai_probe_appear(
                        "I_GUILD_GOTO_TF", "I_WT_OPEN_FOLD_WINDOW",
                        "I_WT_FOLD_WINDOW", "I_CHECK_TOUCH_FISH"):
                    return True
        if self.task == "WeeklyPurchase":
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY"):
                return True
            # Do not thrash inert yellow/blue back on guild/shirin while leaving.
            if page in ("page_guild", "page_shirin") and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "PAGE_GUILD_TO_SHRIN", "I_GUILD_TO_SHRIN"):
                return True
            # Leaving exploration: confirm exit, never cancel.
            if target in ("I_E_EXIT_CANCEL", "I_FALSE", "UI_UI_CANCEL",
                          "I_UI_CANCEL"):
                if (page == "page_exploration"
                        or self._kekkai_probe_appear(
                            "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT")):
                    return True
            # While exit dialog up, don't thrash unrelated backs/summon.
            if self._kekkai_probe_appear("I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT"):
                if target not in (
                        "I_E_EXIT_CONFIRM", "I_UI_CONFIRM_YES",
                        "I_HARVEST_MAIL_CONFIRM", "I_UI_CONFIRM",
                        "I_UI_CONFIRM_SAMLL"):
                    # Allow yellow back only if confirm not yet mixed.
                    if target in (
                            "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON",
                            "PAGE_MAIN_GOTO_EXPLORATION",
                            "I_MAIN_GOTO_EXPLORATION",
                            "I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN",
                            "EXPLORATION_CHAPTER_SELECT",
                            "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON"):
                        return True
            if page == "page_summon" and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE"):
                if self._kekkai_probe_appear("I_S_SUMMON_TO_SHRINE"):
                    return True
        if self.task in ("GoldYoukai", "ExperienceYoukai"):
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON"):
                return True
            # Ban yellow BACK death-loop on team house / room while proving fight.
            if page in ("page_team", "page_battle_team",
                        "page_battle_team_exit") and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "I_GR_BACK_YELLOW"):
                return True
            # Model loves GI_FIRE on team list; only allow fire in-room.
            if page == "page_team" and target in (
                    "I_FIRE", "GI_FIRE", "RES_FIRE"):
                if not (self._kekkai_probe_appear("I_ADD_5_1", "I_ADD_4_1")
                        or (hasattr(self.runner, "is_in_room")
                            and self.runner.is_in_room())):
                    return True
            # On exit dialog, defer confirm-leave; prefer cancel.
            if page == "page_battle_team_exit" and target in (
                    "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL", "I_TRUE",
                    "I_E_EXIT_CONFIRM"):
                return True
        if self.task in ("FindJade", "MemoryScrolls"):
            if getattr(self, "_fj_seen_exploration", False) and target in (
                    "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION",
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                    "PAGE_MAIN_GOTO_PET", "I_MAIN_GOTO_PET"):
                return True
            # Confirm leave; never cancel; never dive into chapter while exiting.
            if target in ("I_E_EXIT_CANCEL", "I_FALSE", "UI_UI_CANCEL",
                          "I_UI_CANCEL"):
                if (page == "page_exploration"
                        or self._kekkai_probe_appear(
                            "I_E_EXIT_CONFIRM", "I_E_CHECK_EXIT")):
                    return True
            if page == "page_exploration" and target in (
                    "EXPLORATION_CHAPTER_SELECT",
                    "I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN",
                    "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                    "I_BATTLE_START"):
                return True
        if self.task == "Exploration":
            if page == "page_main" and target in (
                    "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                    "PAGE_MAIN_GOTO_DAILY", "I_MAIN_GOTO_DAILY",
                    "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                    "PAGE_MAIN_GOTO_SUMMON", "I_MAIN_GOTO_SUMMON"):
                return True
            # Force-defer BACK + off-path exits on exploration gate even when
            # chapter/monster templates have not appeared yet (ban yellow loop).
            if page == "page_exploration" and target in (
                    "I_EXPLORATION_GOTO_AREA_BOSS", "I_AREA_BOSS",
                    "I_EXPLORATION_GOTO_DELEGATION",
                    "I_EXPLORATION_GOTO_AWAKE_ZONE",
                    "I_EXPLORATION_GOTO_SOUL_ZONE",
                    "I_EXPLORATION_GOTO_REALM_RAID",
                    "I_EXPLORATION_GOTO_SECRET_ZONES",
                    "I_EXPLORATION_GOTO_GORYOU_REALM",
                    "I_EXPLORATION_GOTO_BONDLING_FAIRYLAND",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE"):
                return True
        if self.task == "KekkaiUtilize":
            # Never leave growth while a + slot is visible / mid hang.
            if page == "page_guild_realm_growth" and target in (
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE", "UI_BACK_BLUE",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "I_BOX_AP", "I_BOX_EXP", "I_BOX_EXP_MAX",
                    "R_SHIKIGAMI", "O_R_SHIKIGAMI"):
                return True
            # Own-growth after list opened but before friend-enter: I_U_ADD_2 is list chrome FP.
            if (page == "page_guild_realm_growth"
                    and int(getattr(self, "_ku_enter_click", 0) or 0) == 0
                    and getattr(self, "_ku_saw_utilize", False)
                    and target in ("I_U_ADD_2", "I_U_ADD_1")):
                return True
            if (page == "page_guild_realm"
                    and getattr(self, "_ku_has_slot", False)
                    and not getattr(self, "_ku_add_click", 0)
                    and target in (
                        "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                        "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                        "UI_UI_BACK_RED", "I_UI_BACK_RED")):
                return True
            if page == "page_guild_realm_utilize" and target in (
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE", "UI_BACK_BLUE",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                # Stay on list until hung / no_cards stop fires.
                if not getattr(self, "_ku_add_click", 0) and not getattr(
                        self, "_ku_saw_utilize", False):
                    return False
                return True
            # After list opened but BEFORE enter: do not thrash ADD on own growth.
            if (getattr(self, "_ku_saw_utilize", False)
                    and not getattr(self, "_ku_enter_click", 0)
                    and page == "page_guild_realm_growth"
                    and target in ("I_U_ADD_1", "I_U_ADD_2", "I_UTILIZE_ADD")):
                return True
        return False


    def _queue_progress_stop(self, page):
        """Drain-until-empty stops for low-cost queue tasks (no fake one-click done)."""
        if self.task == "CollectiveMissions":
            # Strict panel only — shrine FP on I_CM_CLOSE/ADD caused empty-never
            # and BACK thrash → circuit_breaker fake-done.
            on_panel = (page == "page_collective_missions")
            if on_panel:
                has_claim = self._kekkai_probe_appear(
                    "I_CM_GET_REWARD", "I_CM_REWARDS", "I_CM_PRESENT")
                has_submit = self._kekkai_probe_appear(
                    "I_FEED_SUBMIT", "I_SL_SUBMIT",
                    "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4",
                    "I_CM_MATTER")
                self._cm_entered = True
                if has_claim or has_submit:
                    self._cm_empty = 0
                    self._cm_want_close = False
                    return None
                self._cm_want_close = True
                empty = getattr(self, "_cm_empty", 0) + 1
                self._cm_empty = empty
                if empty < 2 and self._kekkai_probe_appear("I_CM_CLOSE"):
                    return None
                if (getattr(self, "_cm_claimed", 0) > 0
                        or getattr(self, "_cm_submitted", 0) > 0):
                    return "claimed"
                if empty >= 3:
                    return "already_done"
                return None
            if getattr(self, "_cm_entered", False) and page in (
                    "page_shirin", "page_guild", "page_main"):
                if (getattr(self, "_cm_claimed", 0) > 0
                        or getattr(self, "_cm_submitted", 0) > 0):
                    return "claimed"
                if getattr(self, "_cm_empty", 0) >= 2 or (
                        getattr(self, "_cm_want_close", False)
                        and getattr(self, "_cm_closed", 0) > 0):
                    return "already_done"
            return None
        if self.task == "WeeklyTrifles":
            has_claim = self._kekkai_probe_appear(
                    "I_WT_HAPPY_GET", "I_WT_SAVE_ALL", "I_WT_TF_CONFIRM",
                    "I_WT_LAST_SAVE")
            on_tf = (page == "page_touch_fish"
                     or self._kekkai_probe_appear("I_CHECK_TOUCH_FISH"))
            if has_claim:
                self._wt_empty = 0
                return None
            if on_tf:
                empty = getattr(self, "_wt_empty", 0) + 1
                self._wt_empty = empty
                if empty < 2:
                    return None
                if getattr(self, "_wt_claimed", 0) > 0:
                    return "claimed"
                return "already_done"
            if getattr(self, "_wt_claimed", 0) > 0 and page in (
                    "page_guild", "page_main"):
                return "claimed"
            return None
        if self.task == "WeeklyPurchase":
            if getattr(self, "_wp_exchanged", 0) > 0:
                # One confirm/pay is not done: black (and other) items may remain.
                if self._kekkai_probe_appear(
                        "I_S_BLACK", "I_S_BUY_BLACK", "I_S_CONFIRM_BLACK",
                        "I_S_CHECK_BLACK", "I_S_WHITE_FIVE",
                        "I_S_BUY_WHITE_FIVE", "I_S_CONFIRM_WHITE_FIVE",
                        "I_S_WHITE_FOUR", "I_S_BUY_WHITE_FOUR",
                        "I_S_CONFIRM_WHITE_FOUR", "I_S_TOKEN_PAY",
                        "I_S_BUY_UP"):
                    return None
                return "exchanged"
            # Never stop already_bought until shrine UI truly seen.
            if not getattr(self, "_wp_shrine_seen", False):
                # SUMMON_TO_SHRINE / NEXT_PERIOD alone are chrome — not shop seen.
                # Require an actual product/check/buy affordance (incl. black).
                if self._kekkai_probe_appear(
                        "I_S_WHITE_FOUR", "I_S_WHITE_FIVE", "I_S_BLACK",
                        "I_S_BUY_WHITE_FOUR", "I_S_BUY_WHITE_FIVE",
                        "I_S_BUY_BLACK",
                        "I_S_CHECK_WHITE_FOUR", "I_S_CHECK_WHITE_FIVE",
                        "I_S_CHECK_BLACK", "I_S_CONFIRM_BLACK",
                        "I_S_CONFIRM_WHITE_FOUR", "I_S_CONFIRM_WHITE_FIVE",
                        "I_S_TOKEN_PAY"):
                    self._wp_shrine_seen = True
                    self.stats["wp_shrine_seen"] = 1
                return None
            # NEXT_PERIOD is always-on shrine chrome. Do NOT treat as sold-out
            # while any buyable product (incl. black daruma) is still present.
            if self._kekkai_probe_appear("I_S_NEXT_PERIOD"):
                if not self._kekkai_probe_appear(
                        "I_S_CONFIRM_WHITE_FOUR", "I_S_TOKEN_PAY",
                        "I_S_BUY_WHITE_FOUR", "I_S_WHITE_FOUR",
                        "I_S_CONFIRM_WHITE_FIVE", "I_S_BUY_WHITE_FIVE",
                        "I_S_BUY_UP",
                        "I_S_BLACK", "I_S_BUY_BLACK", "I_S_CONFIRM_BLACK",
                        "I_S_CHECK_BLACK", "I_S_WHITE_FIVE",
                        "I_S_CONFIRM_WHITE_FIVE"):
                    return "already_bought"
            has_buy = self._kekkai_probe_appear(
                    "I_S_WHITE_FOUR", "I_S_BUY_WHITE_FOUR",
                    "I_S_CONFIRM_WHITE_FOUR", "I_S_TOKEN_PAY",
                    "I_S_BUY_UP", "I_S_WHITE_FIVE", "I_S_BUY_WHITE_FIVE",
                    "I_S_CONFIRM_WHITE_FIVE", "I_S_CHECK_WHITE_FOUR",
                    "I_S_CHECK_WHITE_FIVE", "I_S_BLACK", "I_S_BUY_BLACK",
                    "I_S_CONFIRM_BLACK", "I_S_CHECK_BLACK")
            if has_buy:
                self._wp_empty = 0
                return None
            empty = getattr(self, "_wp_empty", 0) + 1
            self._wp_empty = empty
            # Need longer grace; missing resources may look empty briefly.
            if empty < 6:
                return None
            # Distinguish sold-out vs never entered: only if shrine_seen.
            return "already_bought"
        if self.task in ("GoldYoukai", "ExperienceYoukai"):
            # Battle-depth: keep going past team house; STOP_ON_BATTLE ends fight.
            if getattr(self, "_queue_create_stuck", False) or int(
                    self.stats.get("ticket_insufficient", 0) or 0) > 0:
                return "ticket_insufficient"
            if getattr(self, "_queue_account_blocked", False):
                # Gold create inert ≈ 票不足; keep Exp as account_blocked.
                if self.task == "GoldYoukai":
                    return "ticket_insufficient"
                return "account_blocked"
            return None
        if self.task in ("FindJade", "MemoryScrolls"):
            if getattr(self, "_fj_nav_cleared", False):
                return "nav_cleared"
            return None
        if self.task == "Exploration":
            if getattr(self, "_queue_account_blocked", False):
                return "account_blocked"
            return None
        return None



    def _dt_hard_enter_courtyard(self):
        """Enter courtyard affairs via asset ROI when template miss stalls DT."""
        if self.task != "DailyTrifles" or getattr(self, "runner", None) is None:
            return False
        if getattr(self, "_dt_courtyard_done", False):
            return False
        if (not getattr(self, "_dt_mail_pass_done", False)
                and int(getattr(self, "_dt_wait_main", 0) or 0) < 2):
            return False
        # Prefer RuleImage click if present.
        for nm in ("I_ENTER_COURTYARD_AFFAIRS", "DT_ENTER_COURTYARD_AFFAIRS"):
            img = getattr(self.runner, nm, None)
            if img is None:
                continue
            try:
                if hasattr(self.runner, "appear_then_click"):
                    if self.runner.appear_then_click(img, interval=0.3):
                        self.stats["dt_hard_enter"] = nm
                        return True
                if hasattr(self.runner, "appear") and self.runner.appear(img):
                    self.runner.click(img)
                    self.stats["dt_hard_enter"] = nm
                    return True
            except Exception:
                pass
        # ROI center from assets I_ENTER_COURTYARD_AFFAIRS (990,372,25,30)
        coords = [(1002, 387), (995, 380), (1010, 395), (980, 370), (1020, 400)]
        n = int(getattr(self, "_dt_hard_enter_i", 0) or 0)
        x, y = coords[n % len(coords)]
        self._dt_hard_enter_i = n + 1
        try:
            self.runner.device.click(x=x, y=y)
            self.stats["dt_hard_enter"] = f"coord_{x}_{y}"
            return True
        except Exception:
            return False


    def _dt_hard_close_courtyard(self):
        """Leave courtyard affairs via LEFT gold back (ADB-proven ~40,40)."""
        if not getattr(self, "_dt_want_leave_courtyard", False):
            return False
        # Prefer hard coords first: RuleImage click path failed to leave on device.
        n = int(getattr(self, "_dt_hard_close_i", 0) or 0)
        coords = [(40, 40), (49, 40), (32, 38), (55, 45), (26, 35), (41, 39)]
        x, y = coords[n % len(coords)]
        self._dt_hard_close_i = n + 1
        try:
            self.runner.device.click(x=x, y=y)
            self.stats["dt_hard_close"] = f"coord_{x}_{y}"
            self._emit(type="daily_trifles", event="hard_close",
                       via=f"coord_{x}_{y}")
            return True
        except Exception:
            pass
        for name in ("I_DT_COURTYARD_BACK",
                     "I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW",
                     "I_GR_BACK_YELLOW", "GI_BACK_YELLOW_SEA"):
            img = getattr(self.runner, name, None)
            if img is None:
                continue
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    self.stats["dt_hard_close"] = name
                    self._emit(type="daily_trifles", event="hard_close", via=name)
                    return True
            except Exception:
                pass
        return False






    def _ku_foster_slot_available(self) -> bool:
        """Empty friend foster: OCR 「可放置」 tip only.

        Bare 「友」/「好友寄养」 stay visible after hung (with timer) — not availability.
        I_U_ADD_* also false-match the 友 chrome after fill.
        """
        try:
            img = getattr(getattr(self.runner, "device", None), "image", None)
            if img is None:
                return False
            from module.atom.ocr import RuleOcr
            ocr = RuleOcr(
                roi=(820, 0, 280, 180), area=(820, 0, 280, 180),
                mode="Full", method="Default", keyword="", name="ku_foster_tip")
            for res in ocr.detect_and_ocr(img) or []:
                t = str(getattr(res, "ocr_text", "") or getattr(res, "text", "") or "").strip()
                if "可放置" in t:
                    return True
        except Exception:
            pass
        return False

    def _ku_foster_timer_visible(self) -> bool:
        """Hung evidence: duration like 05:56:45 in top foster chrome.

        Friend growth keeps timer under the slot (~x820); 「我的寄养」 shifts it —
        scan a wide top-right ROI so either tab still proves hung.
        """
        try:
            import re as _re
            img = getattr(getattr(self.runner, "device", None), "image", None)
            if img is None:
                return False
            from module.atom.ocr import RuleOcr
            for roi in ((700, 0, 580, 220), (820, 0, 280, 200), (500, 0, 780, 220)):
                ocr = RuleOcr(
                    roi=roi, area=roi,
                    mode="Full", method="Default", keyword="", name="ku_foster_timer")
                for res in ocr.detect_and_ocr(img) or []:
                    t = str(getattr(res, "ocr_text", "") or getattr(res, "text", "") or "").strip()
                    if _re.search(r"\d{1,2}:\d{2}:\d{2}", t):
                        self.stats["ku_foster_timer"] = t
                        return True
        except Exception:
            pass
        return False

    def _ku_friend_realm_name(self) -> bool:
        """Top bar 「X的结界」 via OAS O_R_FRIEND_REALM (keyword 结界)."""
        try:
            ocr = getattr(self.runner, "O_R_FRIEND_REALM", None)
            img = getattr(getattr(self.runner, "device", None), "image", None)
            if ocr is None or img is None:
                return False
            val = str(ocr.ocr(img) or "")
            if "结界" in val:
                return True
        except Exception:
            pass
        try:
            from module.atom.ocr import RuleOcr
            img = getattr(getattr(self.runner, "device", None), "image", None)
            if img is None:
                return False
            probe = RuleOcr(
                roi=(400, 0, 480, 80), area=(400, 0, 480, 80),
                mode="Full", method="Default", keyword="结界", name="ku_realm_name")
            box = probe.ocr(img, keyword="结界")
            if box and box != (0, 0, 0, 0):
                return True
        except Exception:
            pass
        return False

    def _ku_own_foster_tip(self) -> bool:
        """Deprecated alias: tip means foster-available on friend UI (keep name for gates)."""
        return self._ku_foster_slot_available()

    def _ku_friend_foster_label(self) -> bool:
        """OCR 「好友寄养」 — remains after hung; proves friend foster chrome."""
        try:
            img = getattr(getattr(self.runner, "device", None), "image", None)
            if img is None:
                return False
            from module.atom.ocr import RuleOcr
            ocr = RuleOcr(
                roi=(700, 0, 580, 220), area=(700, 0, 580, 220),
                mode="Full", method="Default", keyword="", name="ku_friend_foster")
            for res in ocr.detect_and_ocr(img) or []:
                t = str(getattr(res, "ocr_text", "") or getattr(res, "text", "") or "").strip()
                if "好友寄养" in t:
                    return True
        except Exception:
            pass
        return False

    def _ku_in_friend_realm(self) -> bool:
        # Prefer realm-name / 好友寄养 / CHECK_FRIEND_2 (center) / latch after enter.
        if self._ku_friend_realm_name():
            return True
        if self._ku_friend_foster_label():
            return True
        if self._kekkai_probe_appear("I_CHECK_FRIEND_REALM_2"):
            return True
        if getattr(self, "_ku_enter_click", 0) and self._ku_foster_slot_available():
            # After utilize→enter, tip on friend place UI proves we landed.
            return True
        # CHECK_1/3 alone false-match; require tip or enter latch with them.
        if getattr(self, "_ku_enter_click", 0) and self._kekkai_probe_appear(
                "I_CHECK_FRIEND_REALM_1", "I_CHECK_FRIEND_REALM_3"):
            return True
        return False



    def _ku_hard_place_confirm(self):
        """Friend foster (user teaching): bottom-list any fosterable shiki → 「确定」.

        On friend 式神育成 (tip 可放置式神寄养 / 友): tap C_SHIKIGAMI_LEFT_* then
        confirm dialog 「确认寄养所选式神?」 gold 「确定」 (not 取消).
        「智能放入」 is own-realm training only — do not use for friend 寄养.
        """
        if self.task != "KekkaiUtilize":
            return False
        in_friend = bool(self._ku_in_friend_realm())
        can_foster = bool(self._ku_foster_slot_available())
        if not (getattr(self, "_ku_enter_click", 0)
                or getattr(self, "_ku_saw_utilize", False)
                or in_friend or can_foster):
            return False
        n = int(getattr(self, "_ku_hard_place_i", 0) or 0)
        if n >= 28:
            self.stats["ku_hard_place"] = "capped"
            self._emit(type="kekkai", event="hard_place_capped", n=n)
            return False
        self._ku_hard_place_i = n + 1

        def _tap_img(name) -> bool:
            img = getattr(self.runner, name, None)
            if img is None:
                return False
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    return True
            except Exception:
                return False
            return False

        def _tap_rule(name) -> bool:
            rule = getattr(self.runner, name, None)
            if rule is None:
                return False
            try:
                self.runner.click(rule)
                return True
            except Exception:
                return False

        def _mark(via: str) -> bool:
            self.stats["ku_hard_place"] = via
            self._emit(type="kekkai", event="hard_place", via=via, n=n + 1)
            return True

        def _tap_confirm_ok() -> str | None:
            """Gold 「确定」 on 确认寄养所选式神 dialog — never 取消."""
            # Prefer evidence of dialog text before template click.
            dlg = False
            try:
                img = getattr(getattr(self.runner, "device", None), "image", None)
                if img is not None:
                    from module.atom.ocr import RuleOcr
                    ocr = RuleOcr(
                        roi=(300, 120, 680, 420), area=(300, 120, 680, 420),
                        mode="Full", method="Default", keyword="", name="ku_dlg")
                    for res in ocr.detect_and_ocr(img) or []:
                        t = str(getattr(res, "ocr_text", "") or getattr(res, "text", "") or "")
                        if "确认寄养" in t or "所选式神" in t or ("确定" in t and "取消" not in t):
                            dlg = True
                            break
            except Exception:
                pass
            if dlg:
                for name in ("I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
                             "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL", "I_UI_CONFIRM_V2"):
                    if _tap_img(name):
                        return name
            elif int(getattr(self, "_ku_place_add", 0) or 0) > 0:
                # Templates only after pick; still try OCR 确定 below.
                for name in ("I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE"):
                    if _tap_img(name):
                        return name
            # OCR 「确定」 center/right of dialog; reject 「取消」.
            try:
                import numpy as _np
                img = getattr(getattr(self.runner, "device", None), "image", None)
                if img is None:
                    return None
                from module.atom.ocr import RuleOcr
                ocr = RuleOcr(
                    roi=(400, 350, 480, 220), area=(400, 350, 480, 220),
                    mode="Full", method="Default", keyword="", name="ku_confirm_ocr")
                for res in ocr.detect_and_ocr(img) or []:
                    t = str(getattr(res, "ocr_text", "") or getattr(res, "text", "") or "")
                    if "取消" in t:
                        continue
                    if "确定" not in t and "確認" not in t:
                        continue
                    box = getattr(res, "box", None)
                    if box is None:
                        continue
                    arr = _np.asarray(box)
                    if arr.ndim == 2 and arr.shape[0] >= 4:
                        xs, ys = arr[:, 0], arr[:, 1]
                        x = int((xs.min() + xs.max()) / 2)
                        y = int((ys.min() + ys.max()) / 2)
                    elif arr.ndim == 1 and arr.size >= 4:
                        x = int(arr[0] + arr[2] / 2)
                        y = int(arr[1] + arr[3] / 2)
                    else:
                        continue
                    # Gold 确定 is right side of dialog (~640+).
                    if x < 560:
                        continue
                    self.runner.device.click(x=x, y=y)
                    return f"ocr_ok_{x}_{y}"
            except Exception:
                pass
            return None

        try:
            self._ban_label("click:I_RS_RECORDS_SHIKI", steps=max(CLICK_COOLDOWN_STEPS, 8))
            self._ban_label("click:R_SHIKIGAMI", steps=max(CLICK_COOLDOWN_STEPS, 6))
            # Do not thrash 友 ADD from cooldown while picking bottom list.
            if in_friend or can_foster:
                self._ban_label("click:I_U_ADD_1", steps=max(CLICK_COOLDOWN_STEPS, 8))
                self._ban_label("click:I_U_ADD_2", steps=max(CLICK_COOLDOWN_STEPS, 8))
                self._ban_label("click:I_UTILIZE_ADD", steps=max(CLICK_COOLDOWN_STEPS, 8))
        except Exception:
            pass

        if can_foster:
            self._ku_has_slot = True
            self.stats["ku_has_slot"] = 1

        # Stage A: confirm dialog ONLY after a bottom-list pick (user teaching).
        # Bare I_U_CONFIRM_SMALL false-matches growth chrome before any pick.
        if int(getattr(self, "_ku_place_add", 0) or 0) > 0:
            via = _tap_confirm_ok()
            if via:
                self._ku_confirm_click = getattr(self, "_ku_confirm_click", 0) + 1
                self.stats["ku_confirm_click"] = self._ku_confirm_click
                import time as _t
                _t.sleep(0.8)
                return _mark(via)
            if _tap_img("I_U_CIRCLE_ALTERNATE"):
                return _mark("I_U_CIRCLE_ALTERNATE")

        # Friend place UI ready: tip visible or enter latch on growth.
        place_ready = bool(
            in_friend or can_foster
            or (getattr(self, "_ku_enter_click", 0)
                and not self._kekkai_probe_appear("I_U_ENTER_REALM")))
        if not place_ready:
            return False

        # Must actually be on 式神育成 (blue back / records / add slot / 可放置 tip),
        # never on a friend's realm courtyard where bottom C_SHIKIGAMI_LEFT_* taps water.
        on_growth = bool(
            can_foster
            or self._kekkai_probe_appear(
                "I_UI_BACK_BLUE", "UI_UI_BACK_BLUE",
                "I_RS_RECORDS_SHIKI", "I_U_ADD_1", "I_U_ADD_2",
            )
        )
        if not on_growth:
            self.stats["ku_hard_place"] = "left_growth"
            self._emit(type="kekkai", event="hard_place_left_growth", n=n + 1)
            return False

        # If 4 bottom-list shikigami taps produced 0 confirm dialogs, all friend foster
        # slots are already occupied — stop immediately instead of looping until timeout.
        if (int(getattr(self, "_ku_confirm_click", 0) or 0) == 0
                and int(getattr(self, "_ku_place_add", 0) or 0) >= 4):
            self.stats["ku_hard_place"] = "no_slot"
            self._emit(type="kekkai", event="hard_place_no_slot", n=n + 1,
                       place_add=int(getattr(self, "_ku_place_add", 0) or 0))
            return False

        # Stage B (user teaching): tap ANY bottom-list fosterable shiki.
        # Prefer leftmost slots (often daruma fodder); any unit that opens confirm is OK.
        shiki_i = int(getattr(self, "_ku_shiki_i", 0) or 0)
        self._ku_shiki_i = shiki_i + 1
        names = (
            "C_SHIKIGAMI_LEFT_1", "C_SHIKIGAMI_LEFT_2",
            "C_SHIKIGAMI_LEFT_3", "C_SHIKIGAMI_LEFT_4",
            "C_SHIKIGAMI_LEFT_5", "C_SHIKIGAMI_LEFT_6",
            "C_SHIKIGAMI_LEFT_7", "C_SHIKIGAMI_LEFT_8",
        )
        name = names[shiki_i % len(names)]
        if _tap_rule(name):
            self._ku_place_add = getattr(self, "_ku_place_add", 0) + 1
            self.stats["ku_place_add"] = self._ku_place_add
            import time as _t
            _t.sleep(0.7)
            # Immediately try confirm if dialog already up.
            via2 = _tap_confirm_ok()
            if via2:
                self._ku_confirm_click = getattr(self, "_ku_confirm_click", 0) + 1
                self.stats["ku_confirm_click"] = self._ku_confirm_click
                return _mark(via2)
            return _mark(name)

        self._emit(type="kekkai", event="shiki_pick_miss", n=n + 1,
                   place_add=int(getattr(self, "_ku_place_add", 0) or 0))
        return False



    def _ku_hard_select_card(self):
        """On utilize list: select a friend card row via templates/RuleClick (not 寄)."""
        if self.task != "KekkaiUtilize":
            return False
        n = int(getattr(self, "_ku_hard_select_i", 0) or 0)
        if n >= 12:
            self.stats["ku_hard_select"] = "capped"
            return False
        self._ku_hard_select_i = n + 1
        # Prefer visible resource cards, then realm-on markers, then row clicks.
        for name in (
            "I_U_TAIKO_6", "I_U_FISH_6", "I_U_TAIKO_5", "I_U_FISH_5",
            "I_U_TAIKO_4", "I_U_FISH_4", "I_U_MOON_6", "I_U_MOON_5", "I_U_MOON_4",
            "I_U_TAIKO_3", "I_U_FISH_3",
            "I_SELECT_REALM_ON_1", "I_SELECT_REALM_ON_2",
            "I_SELECT_REALM_ON_3", "I_SELECT_REALM_ON_4",
        ):
            img = getattr(self.runner, name, None)
            if img is None:
                continue
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    self._ku_card_selected = True
                    self.stats["ku_hard_select"] = name
                    self.stats["ku_card_selected"] = 1
                    self._emit(type="kekkai", event="hard_select", via=name, n=n + 1)
                    return True
            except Exception:
                continue
        # Never blind-click C_SELECT_REALM_* unless the utilize popup is actually visible.
        if not self._kekkai_probe_appear(
            "I_U_ENTER_REALM", "I_UTILIZE_FRIEND_GROUP", "I_UTILIZE_ZONES_GROUP"
        ):
            self.stats["ku_hard_select"] = "not_on_utilize"
            self._emit(type="kekkai", event="select_not_on_utilize", n=n + 1)
            return False
        for name in ("C_SELECT_REALM_1", "C_SELECT_REALM_2",
                     "C_SELECT_REALM_3", "C_SELECT_REALM_4"):
            rule = getattr(self.runner, name, None)
            if rule is None:
                continue
            try:
                self.runner.click(rule)
                self._ku_card_selected = True
                self.stats["ku_hard_select"] = name
                self.stats["ku_card_selected"] = 1
                self._emit(type="kekkai", event="hard_select", via=name, n=n + 1)
                return True
            except Exception:
                continue
        self.stats["ku_hard_select"] = "miss"
        self._emit(type="kekkai", event="select_miss", n=n + 1)
        return False

    def _ku_hard_enter_realm(self):
        """On utilize list after card select: tap 进入结界 (template/ROI, not 寄)."""
        if self.task != "KekkaiUtilize":
            return False
        if not getattr(self, "_ku_card_selected", False):
            return False
        n = int(getattr(self, "_ku_hard_enter_i", 0) or 0)
        if n >= 12:
            self.stats["ku_hard_enter"] = "capped"
            return False
        self._ku_hard_enter_i = n + 1
        # Ensure big-card preview / enter button.
        for name in ("I_U_BIG_6", "I_U_BIG_5", "I_U_BIG_4", "I_U_ENTER_REALM"):
            img = getattr(self.runner, name, None)
            if img is None:
                continue
            try:
                if name != "I_U_ENTER_REALM" and self.runner.appear(img):
                    # preview visible — fall through to enter
                    break
            except Exception:
                pass
        img = getattr(self.runner, "I_U_ENTER_REALM", None)
        if img is not None:
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    self.stats["ku_hard_enter"] = "I_U_ENTER_REALM"
                    self._emit(type="kekkai", event="hard_enter_realm",
                               via="I_U_ENTER_REALM", n=n + 1)
                    return True
            except Exception:
                pass
        for x, y in ((881, 564), (870, 555), (890, 570), (900, 565)):
            try:
                self.runner.device.click(x=x, y=y)
                self.stats["ku_hard_enter"] = f"coord_{x}_{y}"
                self._emit(type="kekkai", event="hard_enter_realm",
                           via=f"coord_{x}_{y}", n=n + 1)
                return True
            except Exception:
                continue
        return False

    def _ku_hard_click_add(self):
        """On growth with empty foster slot: tap + via templates first (not 寄)."""
        if self.task != "KekkaiUtilize":
            return False
        if int(getattr(self, "_ku_add_click", 0) or 0) > 0:
            return False
        has = bool(getattr(self, "_ku_has_slot", False)) or self._kekkai_probe_appear(
            "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2")
        if not has:
            return False
        n = int(getattr(self, "_ku_hard_add_i", 0) or 0)
        if n >= 6:
            self.stats["ku_hard_add"] = "capped"
            return False
        self._ku_hard_add_i = n + 1
        try:
            for lab in ("click:UI_UI_BACK_BLUE", "click:I_UI_BACK_BLUE",
                        "click:UI_UI_BACK_YELLOW", "click:I_UI_BACK_YELLOW",
                        "click:R_SHIKIGAMI", "click:O_R_SHIKIGAMI"):
                self._ban_label(lab, steps=max(CLICK_COOLDOWN_STEPS, 8))
        except Exception:
            pass
        for name in ("I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2"):
            img = getattr(self.runner, name, None)
            if img is None:
                continue
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    self._ku_add_click = getattr(self, "_ku_add_click", 0) + 1
                    self.stats["ku_add_click"] = self._ku_add_click
                    self.stats["ku_hard_add"] = name
                    self._emit(type="kekkai", event="hard_add", via=name, n=n + 1)
                    return True
            except Exception:
                continue
        # Fallback: OAS + ROI centers only (not 寄 glyph).
        coords = [(1186, 87), (1187, 93), (1175, 85), (1195, 90),
                  (1182, 88), (1017, 86), (1010, 90)]
        x, y = coords[n % len(coords)]
        try:
            self.runner.device.click(x=x, y=y)
            self._ku_add_click = getattr(self, "_ku_add_click", 0) + 1
            self.stats["ku_add_click"] = self._ku_add_click
            self.stats["ku_hard_add"] = f"coord_{x}_{y}"
            self._emit(type="kekkai", event="hard_add", via=f"coord_{x}_{y}",
                       n=n + 1)
            return True
        except Exception:
            return False



    def _wp_hard_enter_shrine(self):
        """page_summon: hard-tap 神龛 entry (OAS s_summon_to_shrine ~1243,372).

        Expanded right-rail sweep. Do not latch shrine_click until page leaves
        summon (or shrine markers seen) so stuck-summon can retry.
        """
        if self.task != "WeeklyPurchase":
            return False
        # Latch only after verified leave/seen; retries allowed while stuck on summon.
        if int(getattr(self, "_wp_shrine_latched", 0) or 0) > 0:
            return False
        n = int(getattr(self, "_wp_hard_shrine_i", 0) or 0)
        if n >= 14:
            return False
        # OAS roiFront 1235,353,16,38 center + expanded right-rail (skin / UI shift).
        coords = [
            (1243, 372), (1235, 360), (1240, 390), (1225, 345),
            (1210, 370), (1200, 400), (1185, 355), (1170, 380),
            (1155, 340), (1140, 390), (1120, 360), (1100, 320),
            (1260, 370), (1248, 420),
        ]
        x, y = coords[n % len(coords)]
        self._wp_hard_shrine_i = n + 1
        try:
            for lab in ("click:SHRINE_S_SUMMON_TO_SHRINE",
                        "click:I_S_SUMMON_TO_SHRINE"):
                self._ban_label(lab, steps=max(CLICK_COOLDOWN_STEPS, 6))
        except Exception:
            pass
        try:
            self.runner.device.click(x=x, y=y)
            self._wp_shrine_click = getattr(self, "_wp_shrine_click", 0) + 1
            self.stats["wp_shrine_click"] = self._wp_shrine_click
            self.stats["wp_hard_shrine"] = f"coord_{x}_{y}"
            self._emit(type="weekly_purchase", event="hard_shrine",
                       via=f"coord_{x}_{y}", n=n + 1)
            return True
        except Exception:
            return False

    def _wp_hard_leave_guild(self):
        """Leave guild/shirin via LEFT corner back (same ADB-proven coords as DT)."""
        if not getattr(self, "_wp_want_leave_guild", False):
            return False
        if getattr(self, "_wp_shrine_click", 0) > 0:
            return False
        n = int(getattr(self, "_wp_hard_leave_i", 0) or 0)
        coords = [(40, 40), (49, 40), (32, 38), (55, 45), (26, 35), (41, 39),
                  (60, 50), (35, 42)]
        x, y = coords[n % len(coords)]
        self._wp_hard_leave_i = n + 1
        # Ban inert yellow/blue backs while hard-leaving so prefer_gate cannot thrash.
        try:
            self._ban_label("click:UI_UI_BACK_YELLOW",
                            steps=max(CLICK_COOLDOWN_STEPS, 6))
            self._ban_label("click:I_UI_BACK_YELLOW",
                            steps=max(CLICK_COOLDOWN_STEPS, 6))
            self._ban_label("click:UI_UI_BACK_BLUE",
                            steps=max(CLICK_COOLDOWN_STEPS, 6))
            self._ban_label("click:I_UI_BACK_BLUE",
                            steps=max(CLICK_COOLDOWN_STEPS, 6))
        except Exception:
            pass
        try:
            self.runner.device.click(x=x, y=y)
            self.stats["wp_hard_leave"] = f"coord_{x}_{y}"
            self._emit(type="weekly_purchase", event="hard_leave_guild",
                       via=f"coord_{x}_{y}", n=n + 1)
            return True
        except Exception:
            pass
        for name in ("I_DT_COURTYARD_BACK",
                     "I_UI_BACK_RED", "UI_UI_BACK_RED",
                     "I_GR_BACK_YELLOW", "GI_BACK_YELLOW_SEA"):
            img = getattr(self.runner, name, None)
            if img is None:
                continue
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    self.stats["wp_hard_leave"] = name
                    self._emit(type="weekly_purchase", event="hard_leave_guild",
                               via=name)
                    return True
            except Exception:
                pass
        return False


    def _dt_progress_stop(self, page):
        """DailyTrifles: drain harvest/one-complete until nothing clickable."""
        if self.task != "DailyTrifles":
            return None
        # After courtyard claim/leave + mail pass: stop even if model wandered.
        if (getattr(self, "_dt_courtyard_done", False)
                and getattr(self, "_dt_mail_pass_done", False)):
            return "courtyard_drained"
        # Main with no real mail chrome: latch mail_pass so courtyard can run.
        if page == "page_main" and not self._kekkai_probe_appear(
                "I_HARVEST_MAIL", "DT_HARVEST_MAIL",
                "I_HARVEST_MAIL_ALL", "DT_HARVEST_MAIL_ALL",
                "I_HARVEST_MAIL_CONFIRM", "I_HARVEST_MAIL_COPY",
                "I_DT_HARVEST_MAIL_COPY2", "DT_HARVEST_MAIL_COPY2"):
            if not getattr(self, "_dt_mail_pass_done", False):
                self._dt_mail_pass_done = True
                self.stats["dt_mail_pass_done"] = 1
                self.stats["dt_mail_absent_latch"] = 1
            self._dt_mail_open = False
        # Stranded on CM/shrine with no real mail: drop mail_open latch so leave prefer runs.
        if page in ("page_collective_missions", "page_shirin"):
            if not self._kekkai_probe_appear(
                    "I_HARVEST_MAIL_ALL", "I_HARVEST_MAIL_CONFIRM",
                    "I_HARVEST_MAIL_COPY", "I_UI_REWARD"):
                if getattr(self, "_dt_mail_open", False):
                    self._dt_mail_open = False
                    self._dt_mail_pass_done = True
                    self.stats["dt_mail_pass_done"] = 1
                    self.stats["dt_cm_mispage_cleared"] = 1
                return None  # keep going; prefer CLOSE/BACK
        # Mail must be claimed+confirmed before any progress stop.
        if getattr(self, "_dt_mail_open", False):
            if self._kekkai_probe_appear("I_HARVEST_MAIL_CONFIRM"):
                self._dt_empty = 0
                return None
            if (not getattr(self, "_dt_mail_confirmed", False)
                    and self._kekkai_probe_appear(
                        "I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL",
                        "I_HARVEST_MAIL_COPY", "I_UI_REWARD")):
                self._dt_empty = 0
                return None
            if self._kekkai_probe_appear("I_UI_REWARD"):
                self._dt_empty = 0
                return None
            # Panel drained (or closed); clear latch after grace.
            empty_mail = getattr(self, "_dt_mail_empty", 0) + 1
            self._dt_mail_empty = empty_mail
            if empty_mail < 2:
                return None
            self._dt_mail_open = False
            self._dt_mail_pass_done = True
            self.stats["dt_mail_pass_done"] = 1
        has = self._kekkai_probe_appear(
                "I_ONE_COMPLETE", "I_HARVEST_MAIL", "I_HARVEST_MAIL_ALL",
                "I_HARVEST_MAIL_CONFIRM", "I_READ_ALL_MAIL",
                "I_HARVEST_SIGN", "I_HARVEST_JADE", "I_HARVEST_SOUL",
                "I_HARVEST_GUILD_REWARD", "I_ONE_CLICK_BLESS", "I_CLICK_BLESS",
                "I_ROOM_GIFT", "I_GIFT_SIGN", "I_ENTER_COURTYARD_AFFAIRS")
        if has:
            self._dt_empty = 0
            return None
        if page == "page_courtyard_affairs":
            # Never close DT while still in courtyard — leave first so mail runs.
            self._dt_empty = 0
            return None
        if page in ("page_main", "page_daily", None):
            # Require a mail pass (confirmed or empty panel) before progress stop.
            mail_ok = (
                getattr(self, "_dt_mail_confirmed", False)
                or getattr(self, "_dt_mail_empty", 0) >= 2
            )
            if not mail_ok and self._kekkai_probe_appear(
                    "I_HARVEST_MAIL", "DT_HARVEST_MAIL",
                    "I_HARVEST_MAIL_ALL", "DT_HARVEST_MAIL_ALL",
                    "I_READ_ALL_MAIL"):
                self._dt_empty = 0
                return None
            if getattr(self, "_dt_courtyard_done", False) and (
                    mail_ok or getattr(self, "_dt_mail_pass_done", False)):
                return "courtyard_drained"
            if getattr(self, "_dt_done", 0) > 0 or mail_ok:
                empty = getattr(self, "_dt_empty", 0) + 1
                self._dt_empty = empty
                if empty >= 3:
                    return "progress" if (
                        getattr(self, "_dt_done", 0) > 0
                        or getattr(self, "_dt_mail_confirmed", False)
                    ) else "already_done"
        return None


    def _souls_progress_stop(self, page):
        """Tidy-depth stop: one meaningful clean/feed/confirm, else already_tidy.
        Never stop at mere entered_souls; never RANDOM."""
        if self.task != "SoulsTidy":
            return None
        # Latch entry (贪吃鬼+整理) but keep going for one core action.
        if self._kekkai_probe_appear("I_ST_GREED") and self._kekkai_probe_appear(
                "I_ST_TIDY"):
            self._st_entered = True
            self.stats["st_entered"] = 1
        # Core tidy/greed/feed/donate click already taken → closed loop.
        if getattr(self, "_st_core", 0) > 0:
            return "tidied"
        # Confirm / abandon accept counts as meaningful clean.
        if getattr(self, "_st_confirm", 0) > 0:
            return "tidied"
        # Entered souls UI and no further actionable tidy templates → already tidy.
        if getattr(self, "_st_entered", False):
            if not self._kekkai_probe_appear(
                    "I_ST_GREED_HABIT", "I_ST_FEED_NOW", "I_ST_UNSELECTED",
                    "I_ST_DONATE", "I_ST_CAT"):
                # Still on main souls chrome with only greed/tidy/bongna:
                # if we already tried a core target and it was inert, mark tidy.
                if getattr(self, "_st_core_attempt", 0) >= 2:
                    return "already_tidy"
        # After I_ST_* clicks, if templates vanished and never entered → no_template.
        if getattr(self, "_st_done", 0) > 0 and page in (
                "page_shikigami_records", "page_souls", None):
            if not self._kekkai_probe_appear(
                    "I_ST_SOULS", "I_ST_GREED", "I_ST_TIDY", "I_ST_REPLACE",
                    "I_ST_FEED_NOW", "I_ST_BONGNA", "I_ST_GREED_HABIT"):
                if getattr(self, "_st_entered", False):
                    return "already_tidy"
                return "no_template"
        return None

    def _pets_bind_house_template(self):
        """Bind courtyard pet-house template. Screenshot first; require courtyard
        page_main before fallback CV/costume matching so non-courtyard screens
        (e.g. page_duel) never false-match. Uses the unobstructed doorway sub-crop
        so floating mail bubbles over the right roof never hide the pet house."""
        runner = self.runner
        try:
            runner.screenshot()
        except Exception:
            pass
        # Guard: only bind pet house when actually on courtyard (page_main).
        check_main = getattr(runner, "I_CHECK_MAIN", None)
        if check_main is not None and hasattr(runner, "appear"):
            try:
                if not runner.appear(check_main):
                    return False
            except Exception:
                pass
        house = getattr(runner, "I_PET_HOUSE", None)
        try:
            if house is not None and hasattr(runner, "appear") and runner.appear(house):
                try:
                    self._emit(type="pets", event="house_template",
                               template="I_PET_HOUSE",
                               file=getattr(house, "file", None))
                except Exception:
                    pass
                return True
        except Exception:
            pass
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None:
            return False
        # Fallback: match unobstructed lower-left doorway/paw sub-crop of pet_pet_house.png
        # (avoids top-right '新' badge and floating courtyard mail envelope bubble!).
        try:
            import cv2
            from pathlib import Path as _P
            from module.atom.click import RuleClick
            tpl_path = _P(self.oas_repo) / "tasks" / "Pets" / "pet" / "pet_pet_house.png"
            tpl_bgr = cv2.imread(str(tpl_path))
            if tpl_bgr is not None:
                tpl_rgb = cv2.cvtColor(tpl_bgr, cv2.COLOR_BGR2RGB)
                x0, y0, bw, bh = 960, 360, 220, 160
                h, w = img.shape[:2]
                x1, y1 = min(w, x0 + bw), min(h, y0 + bh)
                roi = img[y0:y1, x0:x1]
                # 1) Unobstructed doorway/paw sub-crop [24:68, 4:52] (robust to mail bubble & '新' badge)
                sub_rgb = tpl_rgb[24:68, 4:52]
                if roi.size and roi.shape[0] >= sub_rgb.shape[0] and roi.shape[1] >= sub_rgb.shape[1]:
                    roi_gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
                    sub_gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY)
                    _, mv_g, _, ml_g = cv2.minMaxLoc(cv2.matchTemplate(roi_gray, sub_gray, cv2.TM_CCOEFF_NORMED))
                    _, mv_c, _, ml_c = cv2.minMaxLoc(cv2.matchTemplate(roi, sub_rgb, cv2.TM_CCOEFF_NORMED))
                    if mv_g >= 0.85 and mv_c >= 0.72 and abs(int(ml_g[0]) - int(ml_c[0])) <= 12 and abs(int(ml_g[1]) - int(ml_c[1])) <= 12:
                        fx, fy = x0 + int(ml_g[0]), y0 + int(ml_g[1])
                        door_box = (fx + 6, fy + 8, 34, 30)
                        setattr(
                            runner,
                            "C_PET_HOUSE_DOOR",
                            RuleClick(roi_front=door_box, roi_back=door_box, name="pet_house_door"),
                        )
                        try:
                            self._emit(type="pets", event="house_template",
                                       template="C_PET_HOUSE_DOOR",
                                       score_gray=round(float(mv_g), 4),
                                       score_rgb=round(float(mv_c), 4),
                                       at=[fx, fy], door_box=list(door_box))
                        except Exception:
                            pass
                        return True
                # 2) Full template RGB fallback (when doorway sub-crop didn't match, e.g. slight scale diff)
                if roi.size and roi.shape[0] >= tpl_rgb.shape[0] and roi.shape[1] >= tpl_rgb.shape[1]:
                    res = cv2.matchTemplate(roi, tpl_rgb, cv2.TM_CCOEFF_NORMED)
                    _mn, mv, _ml, ml = cv2.minMaxLoc(res)
                    if mv >= 0.55 and house is not None:
                        fx, fy = x0 + int(ml[0]), y0 + int(ml[1])
                        th, tw = tpl_rgb.shape[:2]
                        try:
                            house.roi_front = [fx, fy, tw, th]
                            house.roi_back = [x0, y0, bw, bh]
                            house.threshold = 0.55
                        except Exception:
                            pass
                        try:
                            self._emit(type="pets", event="house_template",
                                       template="I_PET_HOUSE_CV", score=float(mv),
                                       at=[fx, fy])
                        except Exception:
                            pass
                        return True
        except Exception:
            pass
        try:
            from tasks.Component.Costume.assets import CostumeAssets
            ca = CostumeAssets()
        except Exception:
            return False
        candidates = []
        for i in range(1, 19):
            if i == 18:
                candidates.extend(["I_PET_HOUSE_18_A", "I_PET_HOUSE_18_B", "I_PET_HOUSE_18_C"])
            else:
                candidates.append(f"I_PET_HOUSE_{i}")
        best = None
        for nm in candidates:
            rule = getattr(ca, nm, None)
            if rule is None:
                continue
            try:
                if not rule.match(img):
                    continue
            except Exception:
                continue
            # Costume false-positives often hit left/top UI; require yard band.
            try:
                rf = getattr(rule, "roi_front", None) or getattr(rule, "button", None)
                if rf is None:
                    continue
                if hasattr(rf, "__iter__") and not isinstance(rf, (str, bytes)):
                    rx, ry = int(rf[0]), int(rf[1])
                else:
                    continue
                if not (900 <= rx <= 1200 and 300 <= ry <= 560):
                    continue
            except Exception:
                continue
            best = (nm, rule)
            break
        if not best:
            return False
        nm, rule = best
        try:
            if hasattr(runner, "replace_img"):
                runner.replace_img("I_PET_HOUSE", rule)
            else:
                setattr(runner, "I_PET_HOUSE", rule)
        except Exception:
            setattr(runner, "I_PET_HOUSE", rule)
        try:
            self._emit(type="pets", event="house_template", template=nm,
                       file=getattr(rule, "file", None))
        except Exception:
            pass
        return True

    def _pets_progress_stop(self, page):
        if self.task != "Pets":
            return None
        if getattr(self, "_pets_fed", 0) > 0:
            # Allow one extra settle after feed/skip before stop next iter.
            return "fed"
        return None

    def _kekkai_should_defer(self, label, state):
        """KekkaiUtilize/Activation: stay on path to guild realm; do not exit
        guild via yellow back / expand-only while realm entry is visible.
        Template evidence only."""
        if self.task not in ("KekkaiUtilize", "KekkaiActivation"):
            return False
        if not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        if page == "page_guild":
            realm = getattr(self.runner, "I_GUILD_REALM", None)
            realm_on = False
            try:
                if realm is not None and self.runner.appear(realm):
                    realm_on = True
            except Exception:
                realm_on = False
            if realm_on and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "KU_GUILD_EXPAND", "I_GUILD_EXPAND",
                    "PAGE_GUILD_TO_SHRIN", "I_GUILD_SHIRNE", "I_GUILD_WISH"):
                return True
            if target in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                return True
        # Activation: defer utilize/育成 path; stay toward harvest/card.
        if self.task == "KekkaiActivation":
            if page == "page_guild_realm_growth" and target in (
                    "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2",
                    "R_SHIKIGAMI", "O_R_SHIKIGAMI"):
                return True
            if page == "page_guild_realm" and target in (
                    "R_SHIKIGAMI", "O_R_SHIKIGAMI",
                    "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2"):
                return True
            if page == "page_guild_realm" and target in (
                    "I_BOX_AP", "I_BOX_EXP", "I_BOX_EXP_MAX"):
                if self._kekkai_probe_appear(
                        "I_CARD_ENTRY_TOMOE1", "I_CARD_ENTRY_TEXT",
                        "I_CARD_ENTRY_NATIVE", "I_CARD_ENTRY",
                        "I_CARD_ENTRY_LIANXIN", "I_CARD_ENTRY_HUAHAI"):
                    return True
            if page == "page_guild_card" and target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE"):
                # Stay on card page while activate/select possible.
                if self._kekkai_probe_appear(
                        "I_A_ACTIVATE_YELLOW", "I_A_CARD_KAIKO",
                        "I_A_CARD_FISH", "I_A_EMPTY"):
                    return True
        if page == "page_main" and target in (
                "PAGE_MAIN_GOTO_TEAM", "I_MAIN_GOTO_TEAM",
                "PAGE_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_EXPLORATION"):
            return True
        if page == "page_team" and target not in (
                "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                "PAGE_TOWN_GOTO_MAIN"):
            return True
        # OCR 式神育成: after failed/no-change taps, defer so templates can run.
        if target in ("R_SHIKIGAMI", "O_R_SHIKIGAMI") and getattr(
                self, "_ku_shiki_nochange", 0) >= 2:
            return True
        # Utilize: never leave friend/own growth mid-hang (queue defer is dead —
        # KekkaiUtilize not in queue gate). Keep BACK/AP deferred until hung.
        if self.task == "KekkaiUtilize":
            if page == "page_guild_realm_growth" and target in (
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE", "UI_BACK_BLUE",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "I_BOX_AP", "I_BOX_EXP", "I_BOX_EXP_MAX",
                    "R_SHIKIGAMI", "O_R_SHIKIGAMI"):
                if (int(getattr(self, "_ku_enter_click", 0) or 0) > 0
                        or getattr(self, "_ku_has_slot", False)
                        or self._ku_in_friend_realm()):
                    return True
            if page == "page_guild_realm_utilize" and target in (
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE", "UI_BACK_BLUE",
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW"):
                return True
            if (page == "page_guild_realm"
                    and self.stats.get("kekkai_harvest_exp_jug")
                    and target in ("REALM_BOX_EXP", "I_BOX_EXP", "I_BOX_EXP_MAX")):
                return True
            if (page == "page_guild_realm"
                    and self.stats.get("kekkai_harvest_ap_box")
                    and target in ("REALM_BOX_AP", "I_BOX_AP", "REALM_AP_EXTRACT")):
                return True
            if (page == "page_guild_realm"
                    and int(getattr(self, "_ku_enter_click", 0) or 0) > 0
                    and int(getattr(self, "_ku_confirm_click", 0) or 0) == 0
                    and target in (
                        "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                        "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE")):
                return True
        return False


    def _kekkai_probe_appear(self, *names) -> bool:
        runner = self.runner
        if not hasattr(runner, "appear"):
            return False
        for name in names:
            rule = getattr(runner, name, None)
            if rule is None:
                continue
            try:
                if bool(runner.appear(rule)):
                    return True
            except Exception:
                continue
        return False

    def _talisman_progress_stop(self, page):
        """Stop when rewards claimed, or daily open with nothing to claim."""
        if self.task != "TalismanPass":
            return None
        if getattr(self, "_tp_claimed", 0) > 0:
            if not self._kekkai_probe_appear(
                    "I_TP_GET_ALL", "I_RED_POINT_TASK", "I_RED_POINT_LEVEL",
                    "I_RED_POINT_DAY", "I_RED_POINT_WEEK"):
                return "claimed"
        if page == "page_daily":
            # Arrived daily; nothing claimable left.
            if not self._kekkai_probe_appear(
                    "I_TP_GET_ALL", "I_RED_POINT_TASK", "I_RED_POINT_LEVEL",
                    "I_RED_POINT_DAY", "I_RED_POINT_WEEK", "I_TP_GOTO", "I_TP_EXP"):
                # Need at least one settle on daily before empty-stop.
                if getattr(self, "_tp_seen_daily", 0) >= 2:
                    return "nothing_to_claim"
                self._tp_seen_daily = getattr(self, "_tp_seen_daily", 0) + 1
            else:
                self._tp_seen_daily = getattr(self, "_tp_seen_daily", 0) + 1
        return None

    def _kekkai_progress_stop(self, page):
        """Stop when utilize list reached, card already hung, or list empty.
        KekkaiActivation: stop on already-active card / harvested-done / activated.
        Template evidence only. Returns reason str or None."""
        if self.task == "KekkaiActivation":
            # Already-active card on card page (invite visible = effect on).
            if page == "page_guild_card" or self._kekkai_probe_appear(
                    "I_CHECK_GUILD_CARD", "I_A_CHECK_CARD"):
                if self._kekkai_probe_appear("I_A_INVITE"):
                    return "already_activated"
                if (self._kekkai_probe_appear("I_A_ACTIVATE_GRAY")
                        and not self._kekkai_probe_appear("I_A_EMPTY")):
                    return "already_activated"
                if getattr(self, "_ka_activated", False):
                    return "activated"
            # Harvest closed the loop: we clicked harvest and none remain.
            if getattr(self, "_ka_harvested", 0) > 0:
                if not self._kekkai_probe_appear(
                        "I_A_HARVEST_EXP", "I_A_HARVEST_FISH4",
                        "I_A_HARVEST_KAIKO_6", "I_A_HARVEST_KAIKO_4",
                        "I_A_HARVEST_KAIKO_3", "I_A_HARVEST_FISH_6",
                        "I_A_HARVEST_FISH_3", "I_A_HARVEST_MOON_3"):
                    # If card-entry still visible, keep going toward card page.
                    if self._kekkai_probe_appear(
                            "I_CARD_ENTRY_TOMOE1", "I_CARD_ENTRY_TEXT",
                            "I_CARD_ENTRY_NATIVE", "I_CARD_ENTRY",
                            "I_CARD_ENTRY_LIANXIN", "I_CARD_ENTRY_HUAHAI"):
                        return None
                    # Only stop-as-harvested when still on realm (not mid-nav).
                    if page == "page_guild_realm":
                        return "harvested"
            return None
        if self.task != "KekkaiUtilize":
            return None
        # Already hung: foster timer + no 「可放置」 tip (friend growth or 我的寄养).
        # Do not require X的结界 — runtime may sit on 我的寄养 where name OCR is empty.
        if page in ("page_guild_realm_growth", "page_guild_realm", None):
            timer = bool(self._ku_foster_timer_visible())
            tip = bool(self._ku_foster_slot_available())
            friendish = bool(
                self._ku_friend_realm_name()
                or self._ku_in_friend_realm()
                or self._ku_friend_foster_label())
            if timer and not tip and (
                    friendish
                    or page == "page_guild_realm_growth"
                    or int(getattr(self, "_ku_enter_click", 0) or 0) > 0):
                self.stats["ku_hung"] = 1
                self.stats["ku_hung_via"] = "foster_timer_preexist"
                return "hung"
        if page == "page_guild_realm_utilize" or self._kekkai_probe_appear(
                "I_U_ENTER_REALM", "I_UTILIZE_FRIEND_GROUP", "I_UTILIZE_ZONES_GROUP"):
            # Entered friend-card list: keep selecting/hanging; do not stop here.
            self.stats["ku_utilize_list"] = 1
            self._ku_saw_utilize = True
            if self._kekkai_probe_appear("I_U_EMPTY_CARD") and not self._kekkai_probe_appear(
                    "I_U_ENTER_REALM", "I_UTILIZE_FRIEND_GROUP",
                    "I_U_TAIKO_6", "I_U_FISH_6", "I_U_TAIKO_5", "I_U_FISH_5",
                    "I_U_TAIKO_4", "I_U_FISH_4"):
                return "no_cards"
            # Selected+enter attempts exhausted without friend realm => clear stop.
            if (int(getattr(self, "_ku_hard_enter_i", 0) or 0) >= 3
                    and getattr(self, "_ku_card_selected", False)
                    and int(getattr(self, "_ku_enter_click", 0) or 0) == 0):
                self.stats["ku_stop"] = "enter_failed"
                return "enter_failed"
            if (int(getattr(self, "_ku_hard_enter_i", 0) or 0) >= 8
                    and int(getattr(self, "_ku_enter_click", 0) or 0) == 0):
                self.stats["ku_stop"] = "enter_failed"
                return "enter_failed"
            if (int(getattr(self, "_ku_hard_select_i", 0) or 0) >= 10
                    and not getattr(self, "_ku_card_selected", False)):
                if self._kekkai_probe_appear("I_U_EMPTY_CARD"):
                    return "no_cards"
                self.stats["ku_stop"] = "no_cards"
                return "no_cards"
            return None
        # Friend realm: top-right ADD is own-growth only (false no_cards).
        # Slot presence = still in friend realm; place/confirm stages decide hung/carded.
        if (getattr(self, "_ku_enter_click", 0)
                and self._ku_in_friend_realm()):
            # Only no_cards when utilize empty-card template after leave attempt.
            if self._kekkai_probe_appear("I_U_EMPTY_CARD") and not self._kekkai_probe_appear(
                    "I_CHECK_FRIEND_REALM_1", "I_CHECK_FRIEND_REALM_2",
                    "I_CHECK_FRIEND_REALM_3"):
                return "no_cards"
            # Keep going — hard place handles 寄/N/confirm.
        # Never guess already_carded while empty 寄 pits still match (I_U_ADD_*).
        empty_ji = self._kekkai_probe_appear(
            "I_U_ADD_1", "I_U_ADD_2", "I_RS_NO_ADD",
            "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3",
            "I_DETECT_EMPTY_4", "I_DETECT_EMPTY_5", "I_DETECT_EMPTY_6")
        # Own growth still has + => can still open list / hang — not already_carded.
        own_add = self._kekkai_probe_appear("I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2")
        if empty_ji or (own_add and page in ("page_guild_realm_growth", "page_guild_realm")):
            pass  # keep hanging
        elif (int(getattr(self, "_ku_enter_click", 0) or 0) > 0
                and int(getattr(self, "_ku_confirm_click", 0) or 0) == 0
                and not getattr(self, "_ku_rs_seen", False)
                and not self._kekkai_probe_appear(
                    "I_RS_N", "I_RS_N_SELECTED", "I_U_CONFIRM_SMALL")
                and not self._ku_in_friend_realm()
                and int(getattr(self, "_ku_place_add", 0) or 0) == 0
                and int(getattr(self, "_ku_ji_miss", 0) or 0) >= 12):
            # Left friend with zero successful 寄 taps and no empty templates left.
            self.stats["ku_already_carded_guess"] = 1
            return "already_carded"
        if page == "page_guild_realm_growth":
            in_friend = bool(self._ku_in_friend_realm())
            # Friend realm: top-right ADD templates false-match; use confirm/寄 progress.
            if in_friend or int(getattr(self, "_ku_enter_click", 0) or 0) > 0:
                # Hung: confirm done and no 「可放置」 tip, or foster timer visible.
                if (int(getattr(self, "_ku_confirm_click", 0) or 0) > 0
                        or int(getattr(self, "_ku_place_add", 0) or 0) > 0
                        or int(getattr(self, "_ku_enter_click", 0) or 0) > 0):
                    tip_gone = not self._ku_foster_slot_available()
                    timer = bool(self._ku_foster_timer_visible())
                    dlg_gone = not self._kekkai_probe_appear(
                        "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE")
                    if timer or (tip_gone and dlg_gone and (
                            int(getattr(self, "_ku_confirm_click", 0) or 0) > 0
                            or int(getattr(self, "_ku_place_add", 0) or 0) > 0)):
                        miss = getattr(self, "_ku_friend_hung_miss", 0) + 1
                        self._ku_friend_hung_miss = miss
                        if miss >= (1 if timer else 2):
                            self.stats["ku_hung"] = 1
                            if timer:
                                self.stats["ku_hung_via"] = "foster_timer"
                            return "hung"
                if int(getattr(self, "_ku_confirm_click", 0) or 0) > 0:
                    # After confirm: if replace UI gone and still friend realm → hung.
                    still_replacing = self._kekkai_probe_appear(
                        "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
                        "I_RS_N", "I_RS_N_SELECTED", "I_RS_RECORDS_SHIKI")
                    if not still_replacing and int(getattr(self, "_ku_confirm_click", 0) or 0) >= 1:
                        # Grace 2 polls then hung.
                        miss = getattr(self, "_ku_friend_hung_miss", 0) + 1
                        self._ku_friend_hung_miss = miss
                        if miss >= 2:
                            self.stats["ku_hung"] = 1
                            return "hung"
                # Still have empty 寄 / ADD => keep hanging; never false already_carded.
                if self._kekkai_probe_appear(
                        "I_U_ADD_1", "I_U_ADD_2", "I_RS_NO_ADD",
                        "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3",
                        "I_DETECT_EMPTY_4", "I_DETECT_EMPTY_5", "I_DETECT_EMPTY_6"):
                    self._ku_has_slot = True
                    self.stats["ku_has_slot"] = 1
                elif (int(getattr(self, "_ku_place_add", 0) or 0) >= 14
                        and int(getattr(self, "_ku_confirm_click", 0) or 0) == 0
                        and not getattr(self, "_ku_rs_seen", False)
                        and not self._kekkai_probe_appear(
                            "I_RS_N", "I_RS_N_SELECTED", "I_U_CONFIRM_SMALL",
                            "I_RS_RECORDS_SHIKI", "I_U_ADD_1", "I_U_ADD_2")):
                    self.stats["ku_already_carded_guess"] = 1
                    return "already_carded"
                else:
                    self._ku_has_slot = True
                    self.stats["ku_has_slot"] = 1
            else:
                # Own growth: After confirm attempts: ADD gone => hung.
                if (int(getattr(self, "_ku_confirm_click", 0) or 0) > 0
                        and not self._kekkai_probe_appear(
                            "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2",
                            "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE")):
                    self.stats["ku_hung"] = 1
                    return "hung"
                # Match OAS: no + => already carded. With + => empty slot, keep hanging.
                if not self._kekkai_probe_appear("I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2"):
                    try:
                        ocr = getattr(self.runner, "O_UTILIZE_RES_TIME", None)
                        img = getattr(getattr(self.runner, "device", None), "image", None)
                        if ocr is not None and img is not None:
                            self.stats["ku_res_time"] = str(ocr.ocr(img))
                    except Exception:
                        pass
                    if getattr(self, "_ku_saw_utilize", False) or getattr(self, "_ku_add_click", 0):
                        if (int(getattr(self, "_ku_confirm_click", 0) or 0) > 0
                                or int(getattr(self, "_ku_place_add", 0) or 0) > 0
                                or int(getattr(self, "_ku_enter_click", 0) or 0) > 0):
                            self.stats["ku_hung"] = 1
                            return "hung"
                        if getattr(self, "_ku_add_click", 0):
                            self.stats["ku_hung"] = 1
                            return "hung"
                    if self._kekkai_probe_appear("I_U_EMPTY_CARD"):
                        return "no_cards"
                    # Timer in top chrome = already fostering — report hung, not already_carded.
                    if self._ku_foster_timer_visible():
                        self.stats["ku_hung"] = 1
                        self.stats["ku_hung_via"] = "foster_timer_own_path"
                        return "hung"
                    return "already_carded"
                self._ku_has_slot = True
                self.stats["ku_has_slot"] = 1
        # Empty-card only on utilize list (not growth — ADD present means slots exist).
        if page == "page_guild_realm_utilize" or (
                getattr(self, "_ku_saw_utilize", False)
                and self._kekkai_probe_appear(
                    "I_U_ENTER_REALM", "I_UTILIZE_FRIEND_GROUP")):
            if self._kekkai_probe_appear("I_U_EMPTY_CARD") and not self._kekkai_probe_appear(
                    "I_U_ENTER_REALM", "I_UTILIZE_FRIEND_GROUP", "I_U_ADD_1"):
                return "no_cards"
        return None

    def _demon_quota_exhausted(self) -> bool:
        """True when 今日挑战次数 remaining is 0.

        Display is REMAINING/MAX (not used/max):
          0/2 = finished / quota exhausted → stop
          2/2 = two remaining, ZERO fights done → MUST still play
        DigitCounter returns (first, total-first, total); first == remaining.
        """
        if self.task != "DemonEncounter":
            return False
        try:
            from module.atom.ocr import RuleOcr
            # Header under 逢魔之时 title: 今日挑战次数: remaining/max
            o = RuleOcr(roi=(520, 48, 240, 44), area=(520, 48, 240, 44),
                        mode="DigitCounter", method="Default",
                        keyword="", name="de_challenge")
            img = self.runner.device.image
            cu, re, total = o.ocr(img)
            # cu = remaining (first number); total = max (second)
            self.stats["de_challenge_ocr"] = {
                "cu": cu, "re": re, "total": total,
                "remaining": cu, "max": total}
            if total and int(cu) == 0:
                return True
        except Exception as exc:
            self.stats["de_challenge_ocr_err"] = (
                type(exc).__name__ + ":" + str(exc)[:120])
        return False

    def _demon_in_gather_courtyard(self) -> bool:
        """True after joining assembly courtyard (countdown→battle).

        User: once inside, stay even if 人数 full/exceeded; do NOT red-X exit.
        Detect via I_BOSS_GATHER/WAIT or OCR top-left 集结+人数 without detail FIRE.
        """
        if self.task != "DemonEncounter":
            return False
        try:
            img = self.runner.device.image
            img_id = id(img)
            cache = getattr(self, "_de_court_cache", None)
            if cache and cache[0] == img_id:
                return bool(cache[1])
            # Detail challenge sheet still open → not courtyard yet.
            if self._kekkai_probe_appear(
                    "I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE"):
                self._de_court_cache = (img_id, False)
                return False
            if self._kekkai_probe_appear("I_BOSS_GATHER", "I_BOSS_WAIT"):
                self.stats["de_gather_courtyard"] = 1
                self._de_court_cache = (img_id, True)
                return True
            from module.atom.ocr import RuleOcr
            o = RuleOcr(roi=(20, 40, 300, 150), area=(20, 40, 300, 150),
                        mode="Single", method="Default",
                        keyword="", name="de_court")
            txt = str(o.ocr(img) or "")
            hit = ("集结" in txt) and ("人数" in txt or "/" in txt)
            if hit:
                self.stats["de_gather_courtyard"] = 1
                self.stats["de_court_ocr"] = txt[:80]
            self._de_court_cache = (img_id, bool(hit))
            return bool(hit)
        except Exception as exc:
            self.stats["de_court_ocr_err"] = (
                type(exc).__name__ + ":" + str(exc)[:120])
            self._de_court_cache = (None, False)
        return False

    def _demon_gather_full(self) -> bool:
        """True only on pre-join boss DETAIL with 集结人数 full (e.g. 300/300).

        Unlike 今日挑战次数 (REMAINING/MAX), detail 集结人数 is USED/MAX.
        NEVER true after already joined courtyard (even if 人数 exceeds).
        Requires detail FIRE visible. Then red-X and 首领 for another boss.
        """
        if self.task != "DemonEncounter":
            return False
        try:
            img = self.runner.device.image
            img_id = id(img)
            cache = getattr(self, "_de_gather_cache", None)
            if cache and cache[0] == img_id:
                return bool(cache[1])
            # Already joined → never treat as full-detail exit.
            if self._demon_in_gather_courtyard():
                self._de_gather_cache = (img_id, False)
                return False
            # Must still be on boss detail / 集结挑战 sheet.
            if not self._kekkai_probe_appear(
                    "I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE"):
                self._de_gather_cache = (img_id, False)
                return False
            from module.atom.ocr import RuleOcr
            rois = ((880, 591, 100, 35), (902, 564, 100, 31))
            full = False
            for roi in rois:
                o = RuleOcr(roi=roi, area=roi, mode="DigitCounter",
                            method="Default", keyword="", name="de_gather")
                cu, re, total = o.ocr(img)
                if not total:
                    continue
                cu_i, tot_i = int(cu), int(total)
                full = (cu_i >= tot_i) or (tot_i == 300 and cu_i >= 290)
                self.stats["de_gather_ocr"] = {
                    "cu": cu, "re": re, "total": total,
                    "roi": list(roi), "full": bool(full)}
                if full:
                    self.stats["de_gather_full"] = 1
                    break
            self._de_gather_cache = (img_id, full)
            return bool(full)
        except Exception as exc:
            self.stats["de_gather_ocr_err"] = (
                type(exc).__name__ + ":" + str(exc)[:120])
            self._de_gather_cache = (None, False)
        return False

    def _demon_hard_sheet_red_x(self) -> bool:
        """Tap top-right red X on 集结 sheet (user: 退出点右上的红叉)."""
        if getattr(self, "runner", None) is None:
            return False
        tapped = False
        for x, y in ((1210, 70), (1220, 55), (1200, 60), (1235, 48)):
            try:
                self.runner.device.click(x=x, y=y)
                import time as _t
                _t.sleep(0.2)
                tapped = True
                break
            except Exception:
                continue
        if tapped:
            self.stats["de_sheet_red_x_hard"] = int(
                self.stats.get("de_sheet_red_x_hard", 0) or 0) + 1
            self._de_boss_phase = "need_boss"
            self._de_center_tries = 0
            try:
                if hasattr(self.runner, "device") and hasattr(
                        self.runner.device, "click_record_clear"):
                    self.runner.device.click_record_clear()
            except Exception:
                pass
        return tapped



    def _hunt_netherworld_start_visible(self) -> bool:
        # Both question banner and confirm button must match (OAS rule).
        return bool(
            self._kekkai_probe_appear(
                "I_NW_START_Q", "NETHERWORLD_START_QUESTION", "I_NW_START_QUESTION")
            and self._kekkai_probe_appear(
                "I_NW_START_CONFIRM", "NETHERWORLD_START_CONFIRM", "C_NW_START_CONFIRM"))

    def _hunt_hard_start_confirm(self) -> bool:
        # Click confirm ROI; clicking question text alone never advances.
        if getattr(self, "runner", None) is None:
            return False
        n = int(getattr(self, "_hunt_hard_confirm_i", 0) or 0)
        if n >= 12:
            self.stats["hunt_hard_confirm"] = "capped"
            return False
        self._hunt_hard_confirm_i = n + 1
        tapped = False
        # C_NW_START_CONFIRM roi_front=(684,421,141,37) center ~(754,439)
        # Gold 确定 (right). Never left 取消 (~479).
        for x, y in ((754, 439), (800, 450), (770, 445), (740, 430), (820, 440)):
            try:
                self.runner.device.click(x=x, y=y)
                import time as _t
                _t.sleep(0.25)
                tapped = True
                break
            except Exception:
                continue
        if tapped:
            self.stats["hunt_hard_confirm"] = int(
                self.stats.get("hunt_hard_confirm", 0) or 0) + 1
            try:
                if hasattr(self.runner, "device") and hasattr(
                        self.runner.device, "click_record_clear"):
                    self.runner.device.click_record_clear()
            except Exception:
                pass
            try:
                self._emit(type="action", page=None,
                           label="click:C_NW_START_CONFIRM", conf=0.0, source="hard",
                           tag="HUNT_START_CONFIRM_HARD")
            except Exception:
                pass
        return tapped


    def _hunt_hard_prepare(self) -> bool:
        # Coop/Hunt: must tap bottom-right 准备 drum before battle starts.
        if getattr(self, "runner", None) is None:
            return False
        n = int(getattr(self, "_hunt_hard_prepare_i", 0) or 0)
        if n >= 10:
            self.stats["hunt_hard_prepare"] = "capped"
            return False
        self._hunt_hard_prepare_i = n + 1
        tapped = False
        # Prefer template click if available.
        for nm in ("I_PREPARE_HIGHLIGHT", "GI_PREPARE", "I_PREPARE_DARK", "I_BATTLE_PREPARE"):
            try:
                img = getattr(self.runner, nm, None)
                if img is not None and hasattr(self.runner, "appear_then_click"):
                    if self.runner.appear_then_click(img, interval=0.3):
                        tapped = True
                        self.stats["hunt_hard_prepare"] = nm
                        break
            except Exception:
                pass
        if not tapped:
            # Drum 准备 bottom-right on 1280x720.
            for x, y in ((1178, 586), (1128, 586), (1178, 620), (1200, 600), (1150, 570), (1220, 630)):
                try:
                    self.runner.device.click(x=x, y=y)
                    import time as _t
                    _t.sleep(0.25)
                    tapped = True
                    self.stats["hunt_hard_prepare"] = "coord_%d_%d" % (x, y)
                    break
                except Exception:
                    continue
        if tapped:
            self._hunt_prepare_clicked = True
            try:
                if hasattr(self.runner, "device") and hasattr(self.runner.device, "click_record_clear"):
                    self.runner.device.click_record_clear()
            except Exception:
                pass
            try:
                self._emit(type="action", page="page_battle_prepare",
                           label="click:I_PREPARE_HIGHLIGHT", conf=0.0, source="hard",
                           tag="HUNT_PREPARE_HARD")
            except Exception:
                pass
        return tapped

    def _hunt_should_defer(self, label, state):
        # Ban clicking question text alone; force confirm ROI instead.
        # In battle: ban BACK/exit/confirm-leave; allow 取消 only.
        if self.task != "Hunt" or not label:
            return False
        target = label.split(":", 1)[-1]
        page = getattr(state, "page", None)
        if target in (
                "NETHERWORLD_START_QUESTION", "I_NW_START_Q", "I_NW_START_QUESTION",
                "NW_START_QUESTION"):
            return True
        # Netherworld start 「是否要从N轮…」: never click 取消; prefer gold 确定.
        if page in ("page_hunt", "page_demon_encounter", None):
            if target in ("I_FALSE", "UI_UI_CANCEL", "I_UI_CANCEL", "I_E_EXIT_CANCEL"):
                try:
                    if self._hunt_netherworld_start_visible():
                        return True
                except Exception:
                    pass
        if page in ("page_battle", "page_battle_prepare", "page_battle_team"):
            # Leaving fight is wrong. Defer BACK / exit / confirm-yes.
            if target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
                    "I_EXIT", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW",
                    "I_EXIT_DIALOG_NEW",
                    "I_UI_CONFIRM", "I_UI_CONFIRM_YES", "UI_UI_CONFIRM",
                    "I_HARVEST_MAIL_CONFIRM", "I_E_EXIT_CONFIRM",
                    "I_E_CHECK_EXIT", "I_UI_CONFIRM_SAMLL",
                    "PAGE_CHESS_EXIT", "I_CHESS_EXIT", "CHESS_EXIT"):
                return True
            # Allow 取消 on battle-exit dialog.
            if target in ("I_FALSE", "I_UI_CANCEL", "UI_UI_CANCEL", "I_E_EXIT_CANCEL"):
                return False
        return False

    def _demon_should_defer(self, label, state):
        """DemonEncounter map: ban BACK/RANDOM; phase-lock 首领 before center."""
        if self.task != "DemonEncounter" or not label:
            return False
        page = getattr(state, "page", None)
        target = label.split(":", 1)[-1]
        if page in ("page_demon_encounter", None):
            # Never leave demon map via chess/top-left exit.
            if target in ("PAGE_CHESS_EXIT", "I_CHESS_EXIT", "CHESS_EXIT"):
                return True
            in_court = self._demon_in_gather_courtyard()
            if in_court:
                # Joined: wait countdown→battle; ban exits / 首领 / FIRE / red-X.
                if target in (
                        "I_DE_SHEET_CLOSE", "I_LETTER_CLOSE",
                        "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                        "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                        "UI_UI_BACK_RED", "I_UI_BACK_RED",
                        "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
                        "I_BOSS_BACK_WHITE",
                        "PAGE_CHESS_EXIT", "I_CHESS_EXIT", "CHESS_EXIT",
                        "I_DE_BOSS", "I_DE_BOSS_BEST", "DEMON_DE_BOSS",
                        "C_DM_BOSS_CLICK", "DM_BOSS_CLICK",
                        "I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE",
                        "RANDOM_CLICK", "RANDOM",
                        "I_DE_FIND", "DEMON_DE_FIND",
                        "I_BOSS_GATHER"):
                    return True
                return False
            gather_full = self._demon_gather_full()
            # Pre-join detail full: allow red-X only; ban FIRE/center spam.
            if gather_full:
                if target in (
                        "I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE",
                        "I_PREPARE_HIGHLIGHT", "GI_PREPARE",
                        "C_DM_BOSS_CLICK", "DM_BOSS_CLICK",
                        "RANDOM_CLICK", "RANDOM",
                        "I_DE_FIND", "DEMON_DE_FIND",
                        "I_BOSS_GATHER"):
                    return True
                if target in ("I_DE_SHEET_CLOSE", "I_LETTER_CLOSE"):
                    return False
            if target in (
                    "UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_BLUE", "I_UI_BACK_BLUE",
                    "UI_UI_BACK_RED", "I_UI_BACK_RED",
                    "UI_UI_BACK_CIRCLE", "I_UI_BACK_CIRCLE",
                    "I_BOSS_BACK_WHITE",
                    "RANDOM_CLICK", "RANDOM",
                    "I_DE_FIND", "DEMON_DE_FIND"):
                return True
            if target in ("I_BOSS_GATHER",):
                return True
            phase = str(getattr(self, "_de_boss_phase", "need_boss") or "need_boss")
            # Before 首领: never center-click (C_DM always executable).
            if phase == "need_boss" and target in ("C_DM_BOSS_CLICK", "DM_BOSS_CLICK"):
                return True
            # Right after 首领: do not re-spam 首领; let center/FIRE run.
            if phase == "after_boss" and target in ("I_DE_BOSS", "I_DE_BOSS_BEST", "DEMON_DE_BOSS"):
                return True
        return False

    def _area_boss_should_defer_fire(self, label, state):
        """On page_area_boss: (1) do not leave via UI back; (2) do not tap
        RES_FIRE when fire template absent — open filter / pick battle first.
        Template evidence only."""
        page = getattr(state, "page", None)
        if self.task != "AreaBoss" or not label or page not in (
                "page_area_boss", "page_area_boss_detail"):
            return False
        target = label.split(":", 1)[-1]
        # Detail: defer close while FIRE may still work; ONLY allow close
        # after invalid_fire (ClickResponseUnchanged / inert challenge).
        if page == "page_area_boss_detail":
            if target in ("RES_AB_CLOSE_RED", "RES_CLOSE_RED", "I_AB_CLOSE_RED"):
                if getattr(self, "_ab_invalid_fire", False):
                    return False  # allow close so we can switch battle slots
                fire = getattr(self.runner, "I_FIRE", None)
                try:
                    if fire is not None and self.runner.appear(fire):
                        return True
                except Exception:
                    return True
            # Also defer FIRE once marked invalid (force close/switch).
            if target in ("RES_FIRE", "GI_FIRE") and getattr(
                    self, "_ab_invalid_fire", False):
                return True
            return False
        # Stay on the ghost-king page for AreaBoss trials.
        if target in ("UI_UI_BACK_YELLOW", "UI_BACK_YELLOW", "RES_BACK_BLUE",
                      "I_BACK_BLUE", "BACK_BLUE"):
            return True
        if target != "RES_FIRE":
            # If filter already open, also defer further FILTER taps so battle
            # slots get a chance.
            if target == "RES_FILTER":
                opened = getattr(self.runner, "I_AB_FILTER_OPENED", None)
                try:
                    if opened is not None and self.runner.appear(opened):
                        return True
                except Exception:
                    pass
            return False
        runner = self.runner
        fire = getattr(runner, "I_FIRE", None)
        filt = getattr(runner, "I_FILTER", None)
        try:
            fire_on = bool(runner.appear(fire)) if fire is not None else False
        except Exception:
            fire_on = False
        try:
            filt_on = bool(runner.appear(filt)) if filt is not None else False
        except Exception:
            filt_on = False
        return (not fire_on) and filt_on

    def _label_likely_executable(self, label: str) -> bool:
        if not label or ":" not in label:
            return False
        kind, target = label.split(":", 1)
        if "RANDOM_CLICK" in target:
            # SoulsTidy / EvoZone live: never treat random as executable.
            if self.task in ("SoulsTidy", "EvoZone", "Orochi",
                             "CollectiveMissions", "WeeklyTrifles",
                             "WeeklyPurchase", "GoldYoukai",
                             "ExperienceYoukai", "Exploration",
                             "RealmRaid", "RyouToppa", "Sougenbi",
                             "WantedQuests", "AbyssShadows",
                             "Secret", "Tako", "GoryouRealm",
                             "BondlingFairyland"):
                return False
            return True
        if target in (
                "SETTLEMENT_CONTINUE", "SETTLEMENT_RESULT_CONTINUE"):
            return True
        if target == "DELEGATION_DIALOGUE_ADVANCE":
            try:
                from tasks.Delegation.dialogue import dialogue_visible
                return bool(dialogue_visible(self.runner))
            except Exception:
                return False
        if target == "DELEGATION_COMPLETED_ROW":
            try:
                # Avoid click-interval throttle during prefer probes.
                return bool(self.runner.ocr_appear(
                    self.runner.O_D_DONE, interval=0))
            except Exception:
                try:
                    txt = self.runner.O_D_DONE.ocr(self.runner.device.image)
                    return bool(txt)
                except Exception:
                    return False
        if target == "EXPLORATION_CHAPTER_SELECT":
            # Always try on exploration gate: OPEN/CLICK or OCR chapter / swipe.
            return self.task == "Exploration"
        if target == "YOUDAI_ZONE_SELECT":
            return self.task in ("GoldYoukai", "ExperienceYoukai")
        rule = self._resolve_rule(target) if target != "None" else None
        if rule is None:
            return False
        # If it is an image rule, require appear(); clicks/swipes without
        # appear() still go through (coordinate rules).
        if hasattr(rule, "match") and hasattr(self.runner, "appear"):
            try:
                return bool(self.runner.appear(rule))
            except Exception:
                return True
        return True


    def _game_left_foreground(self) -> bool:
        """True when Onmyoji is confirmed NOT in foreground (crash / kicked to launcher).

        Only called on unidentified frames; rate-limited adb probe (>= 8s apart) and
        requires two consecutive non-foreground readings to avoid false alarms
        during loading screens. Disabled with TOMOE_GAME_GUARD=0 or when no serial.
        """
        if os.environ.get("TOMOE_GAME_GUARD", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        if self.state_provider is not None:
            return False
        now = time.monotonic()
        if now - float(getattr(self, "_game_guard_last", 0.0) or 0.0) < 8.0:
            return False
        self._game_guard_last = now
        serial = getattr(getattr(self.runner, "device", None), "serial", None)
        if not serial:
            return False
        try:
            from server.emulator_manager import inspect_game_state

            st = inspect_game_state(str(serial))
        except Exception:
            return False
        state = str(st.get("game_state") or "")
        self.stats["game_guard_checks"] = int(self.stats.get("game_guard_checks", 0) or 0) + 1
        if state in ("foreground", "not_installed", ""):
            self._game_guard_misses = 0
            return False
        self._game_guard_misses = int(getattr(self, "_game_guard_misses", 0) or 0) + 1
        self._emit(type="game_guard", event="not_foreground", game_state=state,
                   misses=self._game_guard_misses, serial=str(serial))
        if self._game_guard_misses < 2:
            self._game_guard_last = now - 5.0  # re-probe ~3s later for confirmation
            return False
        self.stats["game_exited_state"] = state
        return True

    def _relaunch_game_after_exit(self) -> None:
        """Bring the game back so the next scheduled task starts cleanly."""
        if os.environ.get("TOMOE_AUTO_LAUNCH_GAME", "1").strip().lower() in ("0", "false", "no"):
            return
        try:
            from server.emulator_manager import ensure_ready

            ens = ensure_ready(self.config_name, launch_emulator=False, launch_game=True, wait_game_s=40.0)
            first = (ens.get("results") or [{}])[0] if isinstance(ens, dict) else {}
            self.stats["game_relaunched"] = bool(ens.get("ok"))
            self._emit(type="game_guard", event="relaunch", ok=bool(ens.get("ok")),
                       game_state=first.get("game_state"), error=ens.get("error"))
        except Exception as exc:
            self._emit(type="game_guard", event="relaunch", ok=False, error=f"{type(exc).__name__}: {exc}"[:200])

    def _settle_page(self, i: int, settled_hint=None):
        """After a click / on null page: poll until N consecutive non-null
        identical page ids (or budget exhausted). Counts as transition_settles,
        never as abstain. CONF untouched."""
        stable = 0
        last = None
        page = None
        for poll in range(SETTLE_MAX_POLLS):
            if self.stop_event.is_set():
                break
            if poll > 0:
                time.sleep(SETTLE_SLEEP_S)
                try:
                    self.runner.screenshot()
                except Exception:
                    pass
            _settled = settled_hint if poll == 0 else True
            page = self._identify_page(settled=_settled)
            need = settle_need_for(page)
            self._emit(type="settle", i=i, poll=poll, page=page,
                       stable=stable, need=need)
            if page is not None and page == last:
                stable += 1
                if stable >= need:
                    self.stats["transition_settles"] += 1
                    return page
            else:
                stable = 1 if page is not None else 0
            last = page
        if page is not None:
            self.stats["transition_settles"] += 1
        return page

    # ---- main loop ----
    def _courtyard_scroll_ensure_on(self) -> bool:
        """常驻展开开关：默认开；TOMOE_ENSURE_COURTYARD_SCROLL=0 可关。"""
        env = os.environ.get("TOMOE_ENSURE_COURTYARD_SCROLL", "").strip().lower()
        if env in ("0", "false", "no", "off"):
            return False
        if env in ("1", "true", "yes", "on"):
            return True
        try:
            cand = self.oas_repo / "config" / f"{self.config_name}.json"
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                cs = (data.get("global_game") or {}).get("courtyard_scroll") or {}
                if "ensure_expanded" in cs:
                    return bool(cs.get("ensure_expanded"))
        except Exception:
            pass
        return True


    def _ensure_chat_sidebar_closed(self, reason: str = "start") -> bool:
        """常驻：庭院左侧聊天展开时点右缘◀收起。模板 GlobalGame I_CHAT_CLOSE_BUTTON。"""
        if getattr(self, "runner", None) is None:
            return False
        try:
            self.runner.screenshot()
        except Exception:
            pass
        closed = False
        for name in ("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE"):
            img = getattr(self.runner, name, None)
            if img is None:
                continue
            try:
                if self.runner.appear(img):
                    self.runner.click(img)
                    closed = True
                    self.stats["chat_sidebar"] = "closed"
                    self.stats["chat_close_via"] = name
                    self._emit(type="chat_sidebar", event="closed",
                               via=name, reason=reason)
                    break
            except Exception as exc:
                self._emit(type="chat_sidebar", event="click_fail",
                           via=name, error=str(exc), reason=reason)
        if not closed:
            # Coord fallback from template ROI center (632+24, 343+51) ~= (656,394)
            try:
                if self._kekkai_probe_appear("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE"):
                    self.runner.device.click(x=656, y=394)
                    closed = True
                    self.stats["chat_sidebar"] = "closed_coord"
                    self.stats["chat_close_via"] = "coord_656_394"
                    self._emit(type="chat_sidebar", event="closed",
                               via="coord_656_394", reason=reason)
            except Exception:
                pass
        if not closed:
            self.stats.setdefault("chat_sidebar", "already_closed_or_absent")
            self._emit(type="chat_sidebar", event="absent", reason=reason)
        return closed






    def _dt_escape_wrong_panel(self, page, reason: str = "loop") -> bool:
        """DailyTrifles: Android BACK out of mall/summon when yellow back thrash."""
        if self.task != "DailyTrifles" or getattr(self, "runner", None) is None:
            return False
        if page not in ("page_mall", "page_mall_recommend", "page_mall_special",
                        "page_shop", "page_summon"):
            return False
        n = int(getattr(self, "_dt_wrong_panel_backs", 0) or 0)
        if n >= 2:
            try:
                import time as _t
                dev = self.runner.device
                if hasattr(dev, "adb_shell"):
                    dev.adb_shell("input keyevent 4")
                elif hasattr(dev, "shell"):
                    dev.shell("input keyevent 4")
                else:
                    import subprocess
                    serial = getattr(dev, "serial", None) or ""
                    if serial:
                        subprocess.run(
                            ["adb", "-s", str(serial), "shell",
                             "input", "keyevent", "4"],
                            timeout=3, capture_output=True)
                _t.sleep(0.4)
                self._dt_wrong_panel_backs = 0
                self.stats["dt_wrong_panel_adb_back"] = n + 1
                self._emit(type="daily_trifles", event="adb_back_wrong_panel",
                           page=page, reason=reason)
                return True
            except Exception:
                return False
        self._dt_wrong_panel_backs = n + 1
        return False


    def _abyss_escape_leftover_battle(self, reason: str = "run_start") -> bool:
        """Abyss is entry-only; leave leftover prepare/battle from prior proofs."""
        if self.task != "AbyssShadows" or getattr(self, "runner", None) is None:
            return False
        import time as _t
        escaped = False
        # Template exit (top-left X) then confirm.
        for _ in range(3):
            clicked = False
            for nm in ("I_EXIT", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW",
                       "I_EXIT_DIALOG_NEW"):
                img = getattr(self.runner, nm, None)
                if img is None:
                    continue
                try:
                    if hasattr(self.runner, "appear_then_click"):
                        if self.runner.appear_then_click(img, interval=0.4):
                            clicked = True
                            escaped = True
                            _t.sleep(0.35)
                    elif hasattr(self.runner, "appear") and self.runner.appear(img):
                        self.runner.click(img)
                        clicked = True
                        escaped = True
                        _t.sleep(0.35)
                except Exception:
                    continue
            if not clicked:
                break
        # Android BACK as fallback (may open 退出确认 → tap ensure ROI).
        if not escaped:
            try:
                dev = self.runner.device
                if hasattr(dev, "adb_shell"):
                    dev.adb_shell("input keyevent 4")
                elif hasattr(dev, "shell"):
                    dev.shell("input keyevent 4")
                else:
                    import subprocess
                    serial = getattr(dev, "serial", None) or ""
                    if serial:
                        subprocess.run(
                            ["adb", "-s", str(serial), "shell",
                             "input", "keyevent", "4"],
                            timeout=3, capture_output=True)
                _t.sleep(0.4)
                escaped = True
                for nm in ("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW"):
                    img = getattr(self.runner, nm, None)
                    if img is None:
                        continue
                    try:
                        if hasattr(self.runner, "appear_then_click"):
                            self.runner.appear_then_click(img, interval=0.4)
                        elif hasattr(self.runner, "appear") and self.runner.appear(img):
                            self.runner.click(img)
                    except Exception:
                        pass
            except Exception:
                pass
        if escaped:
            self.stats["abyss_escape_battle"] = reason
            self._emit(type="abyss_escape", event="left_or_attempted", reason=reason)
        return escaped



    def _page_looks_battleish(self, page=None) -> bool:
        """True for prepare/battle pages where BACK opens 确认退出战斗."""
        if page is None:
            page = None
            try:
                if hasattr(self.runner, "ui_get_current_page"):
                    page = self.runner.ui_get_current_page()
            except Exception:
                page = None
        return page in (
            "page_battle", "page_battle_prepare", "page_battle_team",
            "page_battle_team_exit")

    def _battle_exit_confirm_visible(self) -> bool:
        """Detect mid-battle 确认退出战斗吗？ dialog (cancel left / confirm right)."""
        names = (
            "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW",
            "I_FALSE", "I_UI_CANCEL", "UI_UI_CANCEL", "I_E_EXIT_CANCEL",
            "I_UI_CONFIRM", "I_UI_CONFIRM_YES", "UI_UI_CONFIRM")
        try:
            if self._kekkai_probe_appear(*names):
                return True
        except Exception:
            pass
        # Color heuristic on 1280x720: red cancel ~479,431 and gold confirm ~800,431.
        try:
            shot = None
            if hasattr(self.runner, "screenshot"):
                shot = self.runner.screenshot()
            if shot is None and hasattr(self.runner, "device"):
                shot = getattr(self.runner.device, "image", None)
            if shot is not None:
                import numpy as np
                arr = np.asarray(shot)
                if arr.ndim == 3 and arr.shape[0] >= 450 and arr.shape[1] >= 820:
                    y0, y1, xl0, xl1, xr0, xr1 = 410, 450, 450, 510, 770, 830
                    left = arr[y0:y1, xl0:xl1].astype("float32")
                    right = arr[y0:y1, xr0:xr1].astype("float32")
                    lr, lg, lb = left[..., 0].mean(), left[..., 1].mean(), left[..., 2].mean()
                    rr, rg, rb = right[..., 0].mean(), right[..., 1].mean(), right[..., 2].mean()
                    left_red = lr > 140 and (lr - (lg + lb) / 2) > 35
                    right_gold = rr > 150 and rg > 120 and rb < 140 and ((rr + rg) / 2 - rb) > 45
                    if left_red and right_gold:
                        return True
        except Exception:
            pass
        return False

    def _cancel_battle_exit_dialog(self, reason: str = "battle_exit") -> bool:
        """Click LEFT 取消 on 确认退出战斗; NEVER 确定. Keep auto-battle running."""
        if getattr(self, "runner", None) is None:
            return False
        import time as _t
        tapped = False
        for nm in ("I_FALSE", "I_UI_CANCEL", "UI_UI_CANCEL", "I_E_EXIT_CANCEL"):
            img = getattr(self.runner, nm, None)
            if img is None:
                continue
            try:
                if hasattr(self.runner, "appear_then_click"):
                    if self.runner.appear_then_click(img, interval=0.3):
                        tapped = True
                        self.stats["battle_exit_cancel"] = nm
                        break
                elif hasattr(self.runner, "appear") and self.runner.appear(img):
                    self.runner.click(img)
                    tapped = True
                    self.stats["battle_exit_cancel"] = nm
                    break
            except Exception:
                continue
        if not tapped:
            # Verified cancel center ~(479,431) on 1280x720; stay left of mid.
            for idx, (x, y) in enumerate(((479, 431), (460, 425), (500, 440), (440, 420), (520, 435)), start=1):
                try:
                    self._click_device_named(x, y, f"BATTLE_EXIT_CANCEL_{idx}")
                    _t.sleep(0.25)
                    tapped = True
                    self.stats["battle_exit_cancel"] = "coord_%d_%d" % (x, y)
                    break
                except Exception:
                    continue
        if tapped:
            try:
                if hasattr(self.runner, "device") and hasattr(
                        self.runner.device, "click_record_clear"):
                    self.runner.device.click_record_clear()
            except Exception:
                pass
            try:
                self._emit(type="action", page="page_battle",
                           label="click:I_FALSE", conf=0.0, source="hard",
                           tag="BATTLE_EXIT_CANCEL", reason=reason)
            except Exception:
                pass
            _t.sleep(0.35)
        return tapped

    def _click_device_named(self, x: int, y: int, control_name: str):
        """Dispatch a coordinate tap with an explicit control_name so multi-point
        probing never collides under the default 'Click' name and arms the 60s
        repeated-click ESC timer. Falls back cleanly on minimal test doubles.
        """
        dev = getattr(getattr(self, "runner", None), "device", None)
        if dev is None:
            return False
        try:
            return dev.click(x=x, y=y, control_name=control_name)
        except TypeError:
            return dev.click(x=x, y=y)

    def _clear_helper_click_recovery(self, pre_armed: bool) -> None:
        """Clear click history and any click-recovery timer armed by a helper's
        own multi-point probing without disturbing pre-existing recovery state.
        """
        dev = getattr(getattr(self, "runner", None), "device", None)
        if dev is None:
            return
        try:
            if hasattr(dev, "click_record_clear"):
                dev.click_record_clear()
        except Exception:
            pass
        if not pre_armed and getattr(dev, "_click_recovery_at", None) is not None:
            try:
                dev._click_recovery_at = None
                dev._click_recovery_reason = ""
                btns = getattr(dev, "_click_recovery_buttons", None)
                if isinstance(btns, set):
                    btns.clear()
            except Exception:
                pass

    def _overlay_page_recovered(self) -> bool:
        """Return True if the screen is now a recognized OAS page or courtyard."""
        runner = getattr(self, "runner", None)
        if runner is None:
            return False
        for fn_name in ("ui_get_current_page", "get_current_page"):
            fn = getattr(runner, fn_name, None)
            if callable(fn):
                try:
                    if fn() is not None:
                        return True
                except Exception:
                    pass
        try:
            from tasks.GameUi.courtyard import courtyard_visible
            if courtyard_visible(runner):
                return True
        except Exception:
            pass
        return False

    def _hard_close_settings_overlay(self, reason: str = "start") -> bool:
        """Close profile/settings; BACK then cancel 退出游戏 if it appears (tomoe1).

        NEVER run destructive BACK while already in battle/prepare — that opens
        「确认退出战斗吗？」. If that dialog is already up, click LEFT 取消 only.
        """
        if getattr(self, "runner", None) is None:
            return False
        # If mid-battle exit dialog is showing, cancel it and stop (do not BACK).
        try:
            if self._battle_exit_confirm_visible():
                self._cancel_battle_exit_dialog(reason=f"overlay_{reason}")
                self.stats["settings_overlay"] = "skipped_battle_exit_cancel"
                self._emit(type="settings_overlay", event="skipped_battle_exit",
                           reason=reason)
                return False
        except Exception:
            pass
        # Skip entirely when UI is already battleish — BACK exits the fight.
        page_now = None
        try:
            if hasattr(self.runner, "ui_get_current_page"):
                page_now = self.runner.ui_get_current_page()
        except Exception:
            page_now = None
        if page_now in ("page_battle", "page_battle_prepare", "page_battle_team",
                        "page_battle_team_exit"):
            self.stats["settings_overlay"] = "skipped_in_battle"
            self._emit(type="settings_overlay", event="skipped_in_battle",
                       reason=reason, page=page_now)
            return False
        dev = getattr(self.runner, "device", None)
        pre_armed = getattr(dev, "_click_recovery_at", None) is not None
        closed = False
        try:
            # 1) Try panel X taps with unique control names so they never
            #    accumulate under default 'Click' and trip the 4-click ESC bomb.
            for idx, (x, y) in enumerate(
                ((1220, 55), (1185, 95), (1235, 48), (1200, 70), (1215, 60)),
                start=1,
            ):
                try:
                    self._click_device_named(x, y, f"SETTINGS_OVERLAY_X_{idx}")
                    import time as _t
                    _t.sleep(0.25)
                    closed = True
                except Exception:
                    continue
            # If those taps opened battle-exit, cancel LEFT and abort further BACK.
            try:
                if self._battle_exit_confirm_visible():
                    self._cancel_battle_exit_dialog(reason=f"overlay_x_{reason}")
                    self.stats["settings_overlay"] = "x_opened_battle_exit_canceled"
                    self._emit(type="settings_overlay", event="battle_exit_canceled",
                               reason=reason)
                    return True
            except Exception:
                pass
            # If X taps already restored a recognized page/courtyard, skip BACK
            # so we do not trigger the Android exit-game dialog unnecessarily.
            try:
                if hasattr(self.runner, "screenshot"):
                    self.runner.screenshot()
                if self._overlay_page_recovered():
                    self.stats["settings_overlay"] = "hard_closed"
                    self._emit(type="settings_overlay", event="hard_closed", reason=reason)
                    return True
            except Exception:
                pass
            # 2) Android BACK (proven to dismiss settings when X misses).
            try:
                if dev is not None:
                    if hasattr(dev, "adb_shell"):
                        dev.adb_shell("input keyevent 4")
                    elif hasattr(dev, "shell"):
                        dev.shell("input keyevent 4")
                    else:
                        import subprocess
                        serial = getattr(dev, "serial", None) or ""
                        if serial:
                            subprocess.run(
                                ["adb", "-s", str(serial), "shell", "input", "keyevent", "4"],
                                timeout=3, capture_output=True)
                import time as _t
                _t.sleep(0.45)
                closed = True
                self.stats["settings_overlay_back"] = 1
            except Exception:
                pass
            # Refresh frame after BACK so exit-dialog detection checks live state.
            try:
                if hasattr(self.runner, "screenshot"):
                    self.runner.screenshot()
            except Exception:
                pass
            # 3) If BACK summoned mid-battle exit, cancel LEFT (~479). Else only
            #    dismiss native Android 退出游戏 dialog when actually detected.
            try:
                if self._battle_exit_confirm_visible():
                    self._cancel_battle_exit_dialog(reason=f"overlay_back_{reason}")
                else:
                    try:
                        from module.device.escape_popup import (
                            game_exit_cancel_point,
                            game_exit_dialog_present,
                        )
                        from module.device.native_exit_cancel import cancel_game_exit_dialog
                        has_native_detector = True
                    except Exception:
                        has_native_detector = False
                    if has_native_detector:
                        img = getattr(dev, "image", None) if dev is not None else None
                        if game_exit_dialog_present(img):
                            handled = False
                            try:
                                handled = bool(cancel_game_exit_dialog(dev))
                            except Exception:
                                handled = False
                            if not handled:
                                pt = game_exit_cancel_point(img)
                                if pt is not None:
                                    self._click_device_named(
                                        int(pt[0]), int(pt[1]),
                                        "SETTINGS_OVERLAY_EXIT_CANCEL",
                                    )
                                    import time as _t
                                    _t.sleep(0.25)
                    else:
                        self._click_device_named(
                            479, 431, "SETTINGS_OVERLAY_EXIT_CANCEL_FALLBACK",
                        )
                        import time as _t
                        _t.sleep(0.2)
            except Exception:
                pass
            if closed:
                self.stats["settings_overlay"] = "hard_closed"
                self._emit(type="settings_overlay", event="hard_closed", reason=reason)
                try:
                    if hasattr(self.runner, "screenshot"):
                        self.runner.screenshot()
                except Exception:
                    pass
            return closed
        finally:
            self._clear_helper_click_recovery(pre_armed)

    def _courtyard_menu_ready_soft(self) -> bool:
        """Skin-tolerant menu-ready: lit_match-free bottom-nav appear (tomoe1)."""
        try:
            from tasks.GameUi.courtyard import courtyard_menu_ready
            if courtyard_menu_ready(self.runner):
                return True
        except Exception:
            pass
        # Without lit_match — skins tint icons and fail mean-diff.
        return bool(self._kekkai_probe_appear(
            "I_MAIN_GOTO_SHIKIGAMI_RECORDS", "I_MAIN_GOTO_TEAM",
            "I_MAIN_GOTO_GUILD", "I_MAIN_GOTO_FRIEND",
            "PAGE_MAIN_GOTO_GUILD", "PAGE_MAIN_GOTO_TEAM"))

    def _ensure_courtyard_scroll_expanded(self, reason: str = "start") -> bool:
        """进庭院/任务开始前确保卷轴展开，使日常等底部入口可见。"""
        if not self._courtyard_scroll_ensure_on():
            return True
        if getattr(self, "runner", None) is None:
            return False
        try:
            from tasks.GameUi.courtyard import (
                courtyard_menu_ready, force_expand_courtyard_scroll,
                courtyard_visible, collapsed_scroll_button)
        except Exception as exc:
            self._emit(type="courtyard_scroll", event="import_fail",
                       error=str(exc), reason=reason)
            return False
        try:
            self.runner.screenshot()
        except Exception:
            pass
        try:
            if self._courtyard_menu_ready_soft():
                self.stats["courtyard_scroll"] = "already_expanded"
                self._emit(type="courtyard_scroll", event="already_expanded",
                           reason=reason)
                return True
            # 仅在庭院或明确收起时尝试，避免误点其他页。
            collapsed = collapsed_scroll_button(self.runner) is not None
            on_yard = False
            try:
                on_yard = bool(courtyard_visible(self.runner))
            except Exception:
                on_yard = collapsed
            if not (collapsed or on_yard):
                # Overlay (settings) may hide courtyard markers — close then hard-expand.
                try:
                    self._hard_close_settings_overlay(reason=f"scroll_{reason}")
                except Exception:
                    pass
                try:
                    self.runner.screenshot()
                    collapsed = collapsed_scroll_button(self.runner) is not None
                    on_yard = bool(courtyard_visible(self.runner)) or collapsed
                except Exception:
                    on_yard = False
                if not (collapsed or on_yard):
                    # Still force hard scroll coords (tomoe1 expand_failed / FP wait).
                    dev_sc = getattr(self.runner, "device", None)
                    pre_armed_sc = getattr(dev_sc, "_click_recovery_at", None) is not None
                    hard_ok = False
                    try:
                        for idx, (x, y) in enumerate(
                            ((1160, 630), (1145, 615), (1175, 640), (1120, 600),
                             (1180, 650), (1100, 580), (1200, 620), (1150, 640)),
                            start=1,
                        ):
                            try:
                                self._click_device_named(x, y, f"COURTYARD_SCROLL_HARD_{idx}")
                                import time as _t
                                _t.sleep(0.7)
                                self.runner.screenshot()
                                if self._courtyard_menu_ready_soft():
                                    hard_ok = True
                                    self.stats["courtyard_scroll_hard"] = f"coord_{x}_{y}"
                                    break
                            except Exception:
                                continue
                    finally:
                        self._clear_helper_click_recovery(pre_armed_sc)
                    if hard_ok:
                        self.stats["courtyard_scroll"] = "expanded"
                        self.stats["courtyard_scroll_ok"] = 1
                        self._emit(type="courtyard_scroll", event="expanded",
                                   reason=reason, hard=True, via="overlay_fallback")
                        return True
                    self._emit(type="courtyard_scroll", event="skip_not_courtyard",
                               reason=reason)
                    return False
            ok = bool(force_expand_courtyard_scroll(self.runner, attempts=5))
            if not ok:
                # Hard fallback: SCROLL_BODY_SEARCH center + nearby (tomoe1 expand_failed).
                dev_sc2 = getattr(self.runner, "device", None)
                pre_armed_sc2 = getattr(dev_sc2, "_click_recovery_at", None) is not None
                try:
                    for idx, (x, y) in enumerate(
                        ((1160, 630), (1145, 615), (1175, 640), (1120, 600),
                         (1180, 650), (1100, 580), (1200, 620)),
                        start=1,
                    ):
                        try:
                            self._click_device_named(x, y, f"COURTYARD_SCROLL_FALLBACK_{idx}")
                            import time as _t
                            _t.sleep(0.85)
                            self.runner.screenshot()
                            if self._courtyard_menu_ready_soft():
                                ok = True
                                self.stats["courtyard_scroll_hard"] = f"coord_{x}_{y}"
                                break
                        except Exception:
                            continue
                finally:
                    self._clear_helper_click_recovery(pre_armed_sc2)
            self.stats["courtyard_scroll"] = "expanded" if ok else "expand_failed"
            self.stats["courtyard_scroll_ok"] = 1 if ok else 0
            self._emit(type="courtyard_scroll", event=(
                "expanded" if ok else "expand_failed"), reason=reason,
                       hard=bool(self.stats.get("courtyard_scroll_hard")))
            return ok
        except Exception as exc:
            self.stats["courtyard_scroll"] = f"error:{type(exc).__name__}"
            self._emit(type="courtyard_scroll", event="error",
                       error=f"{type(exc).__name__}: {exc}", reason=reason)
            return False


    def run(self, max_actions: int = 500) -> dict:
        from .pairs import Pair
        self._emit(type="start", task=self.task, config=self.config_name)
        try:
            self._setup()
        except Exception as exc:
            self._emit(type="error", where="setup",
                       error=f"{type(exc).__name__}: {exc}")
            self.stats["error"] = f"setup: {type(exc).__name__}: {exc}"
            return self.stats
        # 常驻：先收起左侧聊天，再展开庭院卷轴。
        try:
            self._ensure_chat_sidebar_closed(reason="run_start")
        except Exception as exc:
            self._emit(type="chat_sidebar", event="error",
                       error=f"{type(exc).__name__}: {exc}", reason="run_start")
        # tomoe1: settings/profile overlay blocks courtyard_visible + GOTO_GUILD.
        try:
            self._hard_close_settings_overlay(reason="run_start")
        except Exception as exc:
            self._emit(type="settings_overlay", event="error",
                       error=f"{type(exc).__name__}: {exc}", reason="run_start")
        try:
            self._abyss_escape_leftover_battle(reason="run_start")
        except Exception as exc:
            self._emit(type="abyss_escape", event="error",
                       error=f"{type(exc).__name__}: {exc}", reason="run_start")
        # 常驻：任务开始前展开庭院卷轴，保证日常等底部入口可用。
        try:
            self._ensure_courtyard_scroll_expanded(reason="run_start")
        except Exception as exc:
            self._emit(type="courtyard_scroll", event="start_ensure_error",
                       error=f"{type(exc).__name__}: {exc}")

        prev_target = None
        steps_in_page = 0
        episode_step = 0
        last_changed = None
        page = None
        last_page = None
        action_pending = False
        prev_frame = None
        area_mask = 0
        battle_count = 0
        was_in_battle = False
        mask_page, mask_step = None, -999
        stuck = 0
        last_key = None
        reason = "completed"
        _e2e_consec_fallbacks = 0
        # transition_waits budget is tracked in self.stats

        try:
            for i in range(max_actions):
                if self.stop_event.is_set():
                    reason = "stopped"
                    break
                # 仅当上一拍刚执行完 Control.click(..., control_check=True) 的双帧截屏（<0.25s）且无休眠时，
                # 安全复用 device.image 省掉 1 次多余截屏；swipe/drag/back/e2e_primary/wait 始终重新截屏。
                _dev_top = getattr(self.runner, "device", None)
                _fresh_verified = (
                    action_pending
                    and _dev_top is not None
                    and getattr(_dev_top, "image", None) is not None
                    and (time.monotonic() - float(getattr(_dev_top, "_last_verified_click_mono", 0.0) or 0.0)) < 0.25
                )
                if _fresh_verified:
                    try:
                        setattr(_dev_top, "_last_verified_click_mono", 0.0)
                    except Exception:
                        pass
                else:
                    self.runner.screenshot()
                _cur_img = getattr(self.runner.device, "image", None)
                _e2e_rec_flush = getattr(self, "_e2e_recorder", None)
                if _e2e_rec_flush is not None and _cur_img is not None:
                    try:
                        _e2e_rec_flush.finish_action(_cur_img)
                    except Exception:
                        pass
                frame = self._frame_signature(_cur_img)
                if action_pending and frame is not None:
                    changed = self._frames_differ(prev_frame, frame)
                    if changed is not None:
                        last_changed = changed
                prev_frame = frame
                pending = action_pending
                action_pending = False

                # Small-Model-Primary (E2E Visual + Liquid-CfC): when promoted or
                # explicitly enabled, decide directly from the raw screenshot BEFORE
                # OAS page/RuleImage matching or teacher_student rules run.
                _e2e_rt = getattr(self, "_e2e_runtime", None)
                if _e2e_rt is not None and self.state_provider is None:
                    _raw_img = getattr(getattr(self.runner, "device", None), "image", None)
                    if _raw_img is not None:
                        if pending:
                            _e2e_rt.observe_outcome(last_changed)
                        _e2e_act, _e2e_verdict, _e2e_ms = _e2e_rt.predict(
                            _raw_img, last_changed=last_changed
                        )
                        if _e2e_verdict.allowed and _e2e_verdict.sanitized is not None:
                            from e2e_policy.runtime import execute_pixel_action

                            _sa = _e2e_verdict.sanitized
                            _e2e_rec = getattr(self, "_e2e_recorder", None)
                            if _e2e_rec is not None:
                                _e2e_rec.set_context(source="e2e_primary", dagger_correction=False)
                            if _sa.kind == "done":
                                if _e2e_rec is not None:
                                    _e2e_rec.record_done(_raw_img, reason="e2e_done")
                                self.stats["e2e_primary_actions"] = self.stats.get("e2e_primary_actions", 0) + 1
                                self._emit(
                                    type="action", i=i, page=None, label="e2e:done",
                                    conf=round(_sa.conf, 3), source="e2e_primary",
                                    tag="E2E_DONE", latency_ms=round(_e2e_ms, 1),
                                )
                                reason = "e2e_done"
                                break
                            if _sa.kind == "wait":
                                if _e2e_rec is not None:
                                    _e2e_rec.record_wait(_raw_img, reason="e2e_wait")
                                self.stats["e2e_primary_actions"] = self.stats.get("e2e_primary_actions", 0) + 1
                                self._emit(
                                    type="action", i=i, page=None, label="e2e:wait",
                                    conf=round(_sa.conf, 3), source="e2e_primary",
                                    tag="E2E_WAIT", latency_ms=round(_e2e_ms, 1),
                                )
                                execute_pixel_action(self.runner.device, _sa, task=self.task)
                                action_pending = True
                                continue
                            _ok = execute_pixel_action(
                                self.runner.device,
                                _sa,
                                task=self.task,
                                jitter_px=5.0,
                                forbidden_rects=_e2e_rt.safety.forbidden_rects,
                            )
                            if _ok:
                                _lbl = (
                                    f"e2e:{_sa.kind}({_sa.x1},{_sa.y1})"
                                    if _sa.kind == "click"
                                    else f"e2e:{_sa.kind}({_sa.x1},{_sa.y1}->{_sa.x2},{_sa.y2})"
                                )
                                _e2e_consec_fallbacks = 0
                                self.stats["actions"] = self.stats.get("actions", 0) + 1
                                self.stats["e2e_primary_actions"] = self.stats.get("e2e_primary_actions", 0) + 1
                                self._emit(
                                    type="action", i=i, page=None, label=_lbl,
                                    conf=round(_sa.conf, 3), source="e2e_primary",
                                    tag=f"E2E_{_sa.kind.upper()}",
                                    action=_sa.as_dict(),
                                    latency_ms=round(_e2e_ms, 1),
                                )
                                # Give emulator time to render popups/page transitions before next screenshot
                                try:
                                    _post_wait = max(0.25, min(2.0, float(os.environ.get("TOMOE_E2E_POST_CLICK_WAIT", "0.9"))))
                                except Exception:
                                    _post_wait = 0.9
                                time.sleep(_post_wait)
                                action_pending = True
                                episode_step += 1
                                continue
                            # Physical execution returned False -> undo committed CfC state before DAgger fallback
                            _e2e_rt.rollback_last_step()
                        # Low confidence / safety-blocked -> fall back for 1 DAgger corrective step
                        _e2e_consec_fallbacks += 1
                        self.stats["e2e_fallbacks"] = self.stats.get("e2e_fallbacks", 0) + 1
                        self._emit(
                            type="e2e_fallback", i=i, reason=_e2e_verdict.reason,
                            action=_e2e_act.as_dict(), latency_ms=round(_e2e_ms, 1),
                        )
                        if (
                            self.stats["e2e_fallbacks"] >= 3
                            or _e2e_consec_fallbacks >= 2
                            or str(_e2e_verdict.reason or "").startswith(("oscillation_loop", "consecutive_unchanged_loop"))
                        ):
                            # Circuit-breaker: yield remainder of this run cleanly to OAS teacher
                            self._e2e_runtime = None
                            self._emit(
                                type="e2e_yield_to_oas", i=i,
                                reason=_e2e_verdict.reason,
                                fallbacks=self.stats["e2e_fallbacks"],
                            )
                        _e2e_rec = getattr(self, "_e2e_recorder", None)
                        if _e2e_rec is not None:
                            _e2e_rec.set_context(source="dagger_fallback", dagger_correction=True)

                # Identify page; after a click or on null, settle until the
                # page id is stable before the model decides. Transition
                # polls are never abstain.
                _settled = None
                if pending and last_changed is not None:
                    _settled = bool(last_changed)
                if self.state_provider is None:
                    # When an action just executed (pending), enter _settle_page directly so
                    # poll=0 identifies the fresh post-action frame once instead of twice.
                    if pending:
                        page = self._settle_page(i, settled_hint=_settled)
                    else:
                        page = self._identify_page(settled=_settled)
                        if page is None:
                            page = self._settle_page(i, settled_hint=_settled)
                    # Game crashed / kicked to launcher: stop clicking immediately (never
                    # tap the Android home screen) and relaunch for the next task.
                    if page is None and self._game_left_foreground():
                        self._emit(type="action", i=i, page=None, label=None, conf=0.0,
                                   source="stop", tag="GAME_EXITED")
                        self._relaunch_game_after_exit()
                        try:
                            from datetime import datetime as _dt, timedelta as _td
                            self.stats["next_run_seconds"] = 180
                            self.stats["recommended_next_run"] = (
                                _dt.now().astimezone() + _td(seconds=180)).isoformat(timespec="seconds")
                            self.stats["next_run_source"] = "backoff_game_exited_3m"
                        except Exception:
                            pass
                        reason = "game_exited"
                        break
                else:
                    page = self._identify_page(settled=_settled)
                if page != last_page:
                    if last_page is not None and pending:
                        last_changed = True
                    steps_in_page = 0
                    last_page = page
                    # 每次新进入庭院都再确认卷轴展开（常驻）。
                    if page == "page_main":
                        self._ensure_courtyard_scroll_expanded(
                            reason="enter_page_main")
                # Hunt/coop: page_battle_prepare still needs 准备 drum click; do not treat as battle yet.
                if self.task == "Hunt":
                    in_battle = page == "page_battle"
                else:
                    in_battle = page in ("page_battle", "page_battle_prepare")
                # Any task: if 确认退出战斗 dialog is up, cancel LEFT and keep fighting.
                if page in ("page_battle", "page_battle_prepare", "page_battle_team", None):
                    try:
                        if self._battle_exit_confirm_visible():
                            if self._cancel_battle_exit_dialog(reason="loop_visible"):
                                import time as _t
                                _t.sleep(0.5)
                                continue
                    except Exception:
                        pass
                # Hunt prepare: hard-tap 准备 before counting entered_battle / stop.
                if (self.task == "Hunt"
                        and page in ("page_battle_prepare", "page_battle_team",
                                     "page_battle")
                        and not getattr(self, "_hunt_prepare_clicked", False)):
                    # Only force prepare on prepare/team pages; on page_battle
                    # prepare may already have been pressed (resume mid-fight).
                    if page in ("page_battle_prepare", "page_battle_team"):
                        if self._hunt_hard_prepare():
                            import time as _t
                            _t.sleep(0.9)
                            continue
                        # Do not STOP solely on prepare page without 准备 click.
                        in_battle = False
                    elif page == "page_battle":
                        # Real battle page => treat prepare as done for stop gate.
                        self._hunt_prepare_clicked = True
                # in_battle set above for Hunt vs others
                if in_battle and not was_in_battle:
                    battle_count += 1
                    # Prove shortest fight then stop (no long farm). Opt out:
                    # TOMOE_STOP_ON_BATTLE=0.
                    _stop_battle_tasks = (
                        "AreaBoss", "DemonEncounter", "Orochi", "EvoZone", "Exploration",
                        "GoldYoukai", "ExperienceYoukai",
                        "Sougenbi", "GoryouRealm",
                        "RealmRaid", "Secret", "BondlingFairyland",
                        "RyouToppa", "WantedQuests", "Tako", "Hunt")
                    # AbyssShadows: entry-only; leftover battle must NOT false-stop.
                    # Hunt: only STOP after real battle start (page_battle after 准备),
                    # then IDLE stop without leaving battle.
                    if (os.environ.get("TOMOE_STOP_ON_BATTLE", "1") != "0"
                            and self.task in _stop_battle_tasks):
                        if self.task == "Hunt" and not getattr(
                                self, "_hunt_prepare_clicked", False):
                            # Safety: should not happen for page_battle path.
                            self._hunt_prepare_clicked = True
                        # Dismiss exit dialog before idling so fight keeps going.
                        try:
                            if self._battle_exit_confirm_visible():
                                self._cancel_battle_exit_dialog(
                                    reason="stop_on_battle")
                        except Exception:
                            pass
                        self._emit(type="action", i=i, page=page, label=None,
                                   conf=0.0, source="stop",
                                   tag="STOP_ON_BATTLE")
                        reason = "entered_battle"
                        break

                # Hunt: start-question modal - hard-click confirm ROI (question text is inert).
                if (self.task == "Hunt"
                        and page in ("page_hunt", None)
                        and (self._hunt_netherworld_start_visible()
                             or self._kekkai_probe_appear(
                                 "I_NW_START_Q", "NETHERWORLD_START_QUESTION",
                                 "I_NW_START_QUESTION", "I_NW_START_CONFIRM",
                                 "NETHERWORLD_START_CONFIRM"))):
                    if self._hunt_hard_start_confirm():
                        import time as _t
                        _t.sleep(0.8)
                        continue

                # DemonEncounter: already joined courtyard → wait countdown→battle (no exit).
                # Wait in-place (bounded) so lobby countdown does NOT burn max_actions budget
                # and leave DemonEncounter stranded on page_demon_encounter after boss settlement.
                if (self.task == "DemonEncounter"
                        and page in ("page_demon_encounter", None)
                        and self._demon_in_gather_courtyard()):
                    import time as _t
                    _gather_max_s = float(getattr(self, "_de_gather_max_wait_s", 180.0) or 180.0)
                    _gather_poll_s = float(getattr(self, "_de_gather_poll_s", 2.0) or 2.0)
                    _gather_t0 = _t.monotonic()
                    _gather_polls = 0
                    while not self.stop_event.is_set():
                        self.stats["de_gather_waiting"] = int(
                            self.stats.get("de_gather_waiting", 0) or 0) + 1
                        if _gather_polls == 0 or (_gather_polls % 5) == 0:
                            self._emit(type="action", i=i, page=page, label=None,
                                       conf=0.0, source="wait",
                                       tag="DE_GATHER_COURTYARD_WAIT")
                        _gather_polls += 1
                        if (_t.monotonic() - _gather_t0) >= _gather_max_s:
                            break
                        _t.sleep(_gather_poll_s)
                        if self.stop_event.is_set():
                            break
                        try:
                            self.runner.screenshot()
                        except Exception:
                            break
                        self._de_court_cache = None
                        if not self._demon_in_gather_courtyard():
                            break
                    continue
                # DemonEncounter: stop when 今日挑战次数 remaining is 0 (display REMAINING/MAX; 0/2 done, 2/2 still play).
                if (self.task == "DemonEncounter"
                        and page in ("page_demon_encounter", None, "page_town")
                        and self._demon_quota_exhausted()):
                    self.stats["quota_exhausted"] = 1
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag="QUOTA_EXHAUSTED")
                    reason = "quota_exhausted"
                    break
                was_in_battle = in_battle
                if (
                    hasattr(self.runner, "check_area")
                    and page == "page_kekkai_toppa"
                    and not hasattr(self.model, "_handle_task_oas_lifecycle")
                    and (page != mask_page or episode_step - mask_step >= 20)
                ):
                    area_mask = self._probe_area_mask()
                    mask_page, mask_step = page, episode_step

                if self.state_provider is not None:
                    state = self.state_provider(i)
                    if state is None:
                        reason = "replay_exhausted"
                        break
                else:
                    state = Pair(task=self.task, page=page,
                                 prev_target=prev_target, steps_in_page=steps_in_page,
                                 last_changed=last_changed, action_kind="click",
                                 action_target=None, x=0, y=0,
                                 episode_step=episode_step, area_mask=area_mask,
                                 battle_count=battle_count)
                self._last_page = page
                if self.task == "DailyTrifles":
                    try:
                        self._dt_escape_wrong_panel(page, reason="loop")
                    except Exception:
                        pass
                # 常驻：主城/庭院检测到聊天展开则收起（遮挡入口）。
                if page in ("page_main", "page_courtyard_affairs", None):
                    try:
                        if self._kekkai_probe_appear(
                                "I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE"):
                            self._ensure_chat_sidebar_closed(
                                reason="loop_" + str(page or "none"))
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                    except Exception:
                        pass
                if (self.task == "KekkaiUtilize"
                        and page == "page_guild_realm_growth"
                        and int(getattr(self, "_ku_enter_click", 0) or 0) == 0
                        and int(getattr(self, "_ku_add_click", 0) or 0) < 4
                        and (getattr(self, "_ku_has_slot", False)
                             or self._kekkai_probe_appear(
                                 "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2")
                             or self._ku_own_foster_tip())):
                    try:
                        if self._ku_hard_click_add():
                            import time as _t
                            _t.sleep(0.7)
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            self._emit(type="action", i=i, page=page,
                                       label="hard:KU_ADD",
                                       conf=1.0, source="hard_close",
                                       tag="KU_ADD")
                            self.stats["actions"] = self.stats.get("actions", 0) + 1
                            continue
                    except Exception:
                        pass
                if (self.task == "KekkaiUtilize"
                        and page == "page_guild_realm_utilize"
                        and not getattr(self, "_ku_card_selected", False)
                        and int(getattr(self, "_ku_hard_select_i", 0) or 0) < 12):
                    try:
                        if self._ku_hard_select_card():
                            import time as _t
                            _t.sleep(0.55)
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            self._emit(type="action", i=i, page=page,
                                       label="hard:KU_SELECT",
                                       conf=1.0, source="hard_close",
                                       tag="KU_SELECT")
                            self.stats["actions"] = self.stats.get("actions", 0) + 1
                            continue
                    except Exception:
                        pass
                if (self.task == "KekkaiUtilize"
                        and page == "page_guild_realm_utilize"
                        and getattr(self, "_ku_card_selected", False)
                        and int(getattr(self, "_ku_enter_click", 0) or 0) < 8
                        and int(getattr(self, "_ku_hard_enter_i", 0) or 0) < 12):
                    try:
                        if self._ku_hard_enter_realm():
                            import time as _t
                            _t.sleep(1.15)
                            try:
                                self.runner.screenshot()
                            except Exception:
                                pass
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            friend = bool(self._ku_in_friend_realm())
                            can_foster = bool(self._ku_foster_slot_available())
                            left_list = page not in ("page_guild_realm_utilize",)
                            # User teaching: friend place UI still shows 可放置式神寄养/友.
                            # Success = left utilize list onto growth with foster tip or friend markers.
                            entered = bool(
                                (left_list and page == "page_guild_realm_growth"
                                 and (friend or can_foster))
                                or friend)
                            if not entered:
                                self._emit(type="kekkai", event="enter_not_landed",
                                           page=page, friend=friend, can_foster=can_foster)
                                self.stats["ku_enter_not_landed"] = 1
                            if entered:
                                self._ku_enter_click = getattr(self, "_ku_enter_click", 0) + 1
                                self.stats["ku_enter_click"] = self._ku_enter_click
                                self._ku_enter_still_own = 0
                                self.stats["ku_enter_still_own"] = 0
                                import time as _t
                                _t.sleep(1.2)
                            self._emit(type="action", i=i, page=page,
                                       label="hard:KU_ENTER_REALM",
                                       conf=1.0, source="hard_close",
                                       tag="KU_ENTER_REALM",
                                       entered=bool(entered), friend=bool(friend))
                            self.stats["actions"] = self.stats.get("actions", 0) + 1
                            continue
                    except Exception:
                        pass
                if (self.task == "KekkaiUtilize"
                        and int(getattr(self, "_ku_enter_click", 0) or 0) > 0
                        and (page == "page_guild_realm_growth"
                             or self._kekkai_probe_appear(
                                 "I_UI_BACK_BLUE", "UI_UI_BACK_BLUE",
                                 "I_RS_RECORDS_SHIKI",
                                 "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
                                 "I_U_ADD_1", "I_U_ADD_2"))
                        and (self._ku_in_friend_realm()
                             or self._ku_foster_slot_available())
                        and int(getattr(self, "_ku_confirm_click", 0) or 0) < 12
                        and int(getattr(self, "_ku_hard_place_i", 0) or 0) < 28):
                    try:
                        if self._ku_hard_place_confirm():
                            import time as _t
                            _t.sleep(0.55)
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            self._emit(type="action", i=i, page=page,
                                       label="hard:KU_PLACE",
                                       conf=1.0, source="hard_close",
                                       tag="KU_PLACE")
                            self.stats["actions"] = self.stats.get("actions", 0) + 1
                            continue
                    except Exception:
                        pass
                if (self.task == "WeeklyPurchase"
                        and page == "page_summon"
                        and int(getattr(self, "_wp_shrine_latched", 0) or 0) == 0
                        and int(getattr(self, "_wp_hard_shrine_i", 0) or 0) < 14):
                    try:
                        if self._wp_hard_enter_shrine():
                            import time as _t
                            _t.sleep(0.75)
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            # Latch only once page left summon or shrine markers appear.
                            if page != "page_summon" or self._kekkai_probe_appear(
                                    "I_S_BLACK", "I_S_WHITE_FIVE", "I_S_WHITE_FOUR",
                                    "I_S_BUY_BLACK", "I_S_NEXT_PERIOD"):
                                self._wp_shrine_latched = 1
                                self.stats["wp_shrine_latched"] = 1
                            self._emit(type="action", i=i, page=page,
                                       label="hard:WP_ENTER_SHRINE",
                                       conf=1.0, source="hard_close",
                                       tag="WP_ENTER_SHRINE")
                            self.stats["actions"] = self.stats.get("actions", 0) + 1
                            continue
                    except Exception:
                        pass
                if (self.task == "WeeklyPurchase"
                        and getattr(self, "_wp_want_leave_guild", False)
                        and page in ("page_guild", "page_shirin")
                        and int(getattr(self, "_wp_shrine_click", 0) or 0) == 0):
                    try:
                        if self._wp_hard_leave_guild():
                            import time as _t
                            _t.sleep(0.55)
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            if page in ("page_guild", "page_shirin"):
                                self._emit(type="action", i=i, page=page,
                                           label="hard:WP_LEAVE_GUILD",
                                           conf=1.0, source="hard_close",
                                           tag="WP_LEAVE_GUILD")
                                self.stats["actions"] = self.stats.get("actions", 0) + 1
                                continue
                            self._wp_want_leave_guild = False
                            self.stats["wp_left_guild"] = 1
                            self._emit(type="weekly_purchase", event="left_guild",
                                       page=page)
                    except Exception:
                        pass
                if (self.task == "DailyTrifles"
                        and getattr(self, "_dt_want_leave_courtyard", False)
                        and page == "page_courtyard_affairs"):
                    try:
                        if self._dt_hard_close_courtyard():
                            import time as _t
                            _t.sleep(0.6)
                            try:
                                page = self._identify_page(settled=False) or page
                            except Exception:
                                pass
                            if page == "page_courtyard_affairs":
                                # spend the action slot on leave attempt
                                self._emit(type="action", i=i, page=page,
                                           label="hard:DT_LEAVE_COURTYARD",
                                           conf=1.0, source="hard_close",
                                           tag="DT_LEAVE_COURTYARD")
                                self.stats["actions"] = self.stats.get("actions", 0) + 1
                                continue
                            self._dt_want_leave_courtyard = False
                            # Left successfully — latch even when beans already claimed.
                            self._dt_courtyard_done = True
                            self.stats["dt_courtyard_done"] = 1
                            if int(getattr(self, "_dt_done", 0) or 0) == 0:
                                self.stats["dt_beans"] = "already_claimed_or_absent"
                            self._emit(type="daily_trifles", event="courtyard_done",
                                       via="left_after_claim",
                                       dt_done=int(getattr(self, "_dt_done", 0) or 0))
                    except Exception:
                        pass
                # TalismanPass: stop on claimed / empty daily.
                tp_stop = self._talisman_progress_stop(page)
                if tp_stop:
                    self.stats["tp_stop"] = tp_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop", tag=f"TP_{tp_stop.upper()}",
                               reason=tp_stop)
                    reason = tp_stop
                    break
                # Delegation: stop after one claim or dispatch.
                dg_stop = self._delegation_progress_stop(page)
                if dg_stop:
                    self.stats["deleg_stop"] = dg_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"DG_{dg_stop.upper()}", reason=dg_stop)
                    reason = dg_stop
                    break
                # Pets: stop after feed.
                pets_stop = self._pets_progress_stop(page)
                if pets_stop:
                    self.stats["pets_stop"] = pets_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"PETS_{pets_stop.upper()}", reason=pets_stop)
                    reason = pets_stop
                    break
                dt_stop = self._dt_progress_stop(page)
                if dt_stop:
                    self.stats["dt_stop"] = dt_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"DT_{dt_stop.upper()}", reason=dt_stop)
                    reason = dt_stop
                    break
                st_stop = self._souls_progress_stop(page)
                if st_stop:
                    self.stats["st_stop"] = st_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"ST_{st_stop.upper()}", reason=st_stop)
                    reason = st_stop
                    break
                evo_stop = self._evo_progress_stop(page)
                if evo_stop:
                    self.stats["evo_stop"] = evo_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"EVO_{evo_stop.upper()}", reason=evo_stop)
                    reason = evo_stop
                    break
                q_stop = self._queue_progress_stop(page)
                if q_stop:
                    self.stats["queue_stop"] = q_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"Q_{q_stop.upper()}", reason=q_stop)
                    reason = q_stop
                    break
                br_stop = self._backrow_progress_stop(page)
                if br_stop:
                    self.stats["backrow_stop"] = br_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop",
                               tag=f"BR_{br_stop.upper()}", reason=br_stop)
                    reason = br_stop
                    break
                # KekkaiUtilize: stop on utilize list / already carded / no cards.
                ku_stop = self._kekkai_progress_stop(page)
                if ku_stop:
                    self._ku_done_reason = ku_stop
                    self.stats["ku_stop"] = ku_stop
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=0.0, source="stop", tag=f"KU_{ku_stop.upper()}",
                               reason=ku_stop)
                    reason = ku_stop
                    break
                self._cooldown_tick()
                label, prob, source = self.model.predict_with_backoff(state, CONF)
                label, prob, source, deferred = self._pick_unbanned(
                    state, label, prob, source)
                if deferred is not None and label is not None:
                    self.stats["click_cooldowns"] = self.stats.get(
                        "click_cooldowns", 0) + 1
                    self._emit(type="cooldown_rerank", i=i, page=page,
                               from_label=deferred, to_label=label,
                               source=source)
                if label is None and source == "cooldown_exhausted":
                    # DT: template miss / mail FP / over-defer — force mail_pass then enter.
                    if self.task == "DailyTrifles" and page == "page_main":
                        self._dt_wait_main = int(getattr(self, "_dt_wait_main", 0) or 0) + 1
                        if self._dt_wait_main >= 2 and not getattr(self, "_dt_mail_pass_done", False):
                            self._dt_mail_pass_done = True
                            self._dt_mail_open = False
                            self.stats["dt_mail_pass_done"] = 1
                            self.stats["dt_mail_pass_forced_wait"] = self._dt_wait_main
                        if (getattr(self, "_dt_mail_pass_done", False)
                                and not getattr(self, "_dt_courtyard_done", False)
                                and int(getattr(self, "_dt_hard_enter_tries", 0) or 0) < 5):
                            try:
                                # Temporarily allow enter even if defer wanted mail first.
                                if self._dt_hard_enter_courtyard():
                                    self._dt_hard_enter_tries = int(
                                        getattr(self, "_dt_hard_enter_tries", 0) or 0) + 1
                                    self._emit(type="action", i=i, page=page,
                                               label="hard:DT_ENTER_COURTYARD",
                                               conf=1.0, source="hard_close",
                                               tag="DT_HARD_ENTER")
                                    self.stats["actions"] = self.stats.get("actions", 0) + 1
                                    import time as _t
                                    _t.sleep(0.55)
                                    continue
                            except Exception:
                                pass
                    elif self.task == "DailyTrifles":
                        self._dt_wait_main = 0
                    # Nothing executable under cooldown; wait one settle beat.
                    # Decay cooldowns so DT/mail labels can retry next beat.
                    try:
                        cool = getattr(self, "_click_cooldown", {}) or {}
                        for k in list(cool):
                            cool[k] = max(0, int(cool[k]) - 2)
                            if cool[k] <= 0:
                                cool.pop(k, None)
                    except Exception:
                        pass
                    self._emit(type="action", i=i, page=page, label=None,
                               conf=round(prob, 3), source="wait",
                               tag="CLICK_COOLDOWN_WAIT")
                    time.sleep(SETTLE_SLEEP_S)
                    continue
                if label is None:
                    # Transition / unrecognized frame: wait & retry instead of
                    # killing the run. CONF threshold itself is unchanged.
                    if (not self.continue_on_abstain
                            and page is None
                            and self.stats.get("transition_waits", 0) < TRANSITION_NULL_WAITS):
                        self.stats["transition_waits"] += 1
                        self._emit(type="action", i=i, page=page, label=None,
                                   conf=round(prob, 3), source="wait",
                                   tag="TRANSITION_WAIT")
                        time.sleep(SETTLE_SLEEP_S)
                        continue
                    if not self.continue_on_abstain:
                        self.stats["abstain"] += 1
                        self._emit(type="action", i=i, page=page, label=None,
                                   conf=round(prob, 3), source="abstain", tag=None)
                        reason = "abstain"
                        break
                    # replay-live: fall back to the model's raw argmax
                    label, prob = self.model.predict_one(state)
                    source = "low_conf"
                    self.stats["low_conf"] += 1
                if source == "backoff":
                    self.stats["backoff"] += 1

                key = (page, label)
                stuck = stuck + 1 if key == last_key else 0
                last_key = key
                if self.circuit_breaker and stuck >= STUCK_LIMIT:
                    if (self.task == "CollectiveMissions"
                            and (int(getattr(self, "_cm_claimed", 0) or 0) > 0
                                 or int(getattr(self, "_cm_submitted", 0) or 0) > 0)):
                        reason = "claimed"
                        self.stats["queue_stop"] = "claimed"
                        self.stats["cm_circuit_rewritten"] = 1
                        self._emit(type="action", i=i, page=page, label=None,
                                   conf=0.0, source="stop", tag="Q_CLAIMED",
                                   reason="claimed",
                                   note="rewrite_circuit_after_cm_work")
                        break
                    if (self.task == "CollectiveMissions"
                            and getattr(self, "_cm_entered", False)
                            and page in ("page_shirin", "page_guild", "page_main")):
                        reason = "already_done"
                        self.stats["queue_stop"] = "already_done"
                        self.stats["cm_circuit_rewritten"] = 1
                        self._emit(type="action", i=i, page=page, label=None,
                                   conf=0.0, source="stop", tag="Q_ALREADY_DONE",
                                   reason="already_done",
                                   note="rewrite_circuit_cm_empty")
                        break
                    self._emit(type="action", i=i, page=page, label=label,
                               conf=round(prob, 3), source=source,
                               tag="CIRCUIT_BREAKER")
                    reason = "circuit_breaker"
                    break

                try:
                    tag = self._execute_label(label)
                except Exception as click_exc:
                    # OAS click verification (e.g. ClickResponseUnchanged on
                    # a repeated RES_FIRE) must not kill the whole run —
                    # count as unsupported and keep deciding on a settled page.
                    ename = type(click_exc).__name__
                    if ename in ("ClickResponseUnchanged", "ClickResponseError"):
                        self.stats["unsupported"] += 1
                        self._ban_label(label)
                        # Orochi/EvoZone/Exploration: inert challenge => account_blocked.
                        _fire_targets = (
                            "I_OROCHI_FIRE", "I_EVOZONE_FIRE", "I_FORM_TEAM",
                            "I_FIRE", "GI_FIRE", "RES_FIRE", "I_BATTLE_START",
                            "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                            "I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN",
                            "I_CREATE_ROOM", "I_S_FIRE", "I_S_FIRE_GREED",
                            "I_S_FIRE_ANGER", "I_S_FIRE_FOOLERY", "I_GR_FIRE",
                            "I_FIRE_AGAIN", "I_START_TOPPA_BUTTON",
                            "I_SE_FIRE", "I_SE_ENTER", "I_BALL_FIRE",
                            "I_BF_SEARSH", "I_WQC_FIRE", "I_WQSE_FIRE",
                            "I_WQSE_SPECIAL_FIRE")
                        if (self.task in ("Orochi", "EvoZone", "Exploration",
                                          "GoldYoukai", "ExperienceYoukai",
                                          "Sougenbi", "GoryouRealm",
                                          "RealmRaid", "Secret",
                                          "BondlingFairyland", "RyouToppa",
                                          "WantedQuests", "Tako")
                                and label
                                and label.split(":", 1)[-1] in _fire_targets):
                            self._evo_account_blocked = True
                            self._queue_account_blocked = True
                            self._backrow_account_blocked = True
                            self.stats["invalid_fire"] = self.stats.get(
                                "invalid_fire", 0) + 1
                            self.stats["account_blocked"] = 1
                            self._emit(type="account_block", i=i, page=page,
                                       label=label, event="inert_challenge",
                                       ename=ename)
                            if self.task == "Tako" and label.split(":", 1)[-1] in (
                                    "I_CREATE_ROOM", "I_FORM_TEAM"):
                                self._queue_create_stuck = True
                                self.stats["ticket_insufficient"] = 1
                        # RealmRaid: inert partition/medal clicks without FIRE popup.
                        if (self.task == "RealmRaid" and label
                                and label.split(":", 1)[-1].startswith(
                                    ("C_PARTITION_", "I_MEDAL_"))):
                            self._rr_part_clicks = int(getattr(
                                self, "_rr_part_clicks", 0) or 0) + 1
                            self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                            if (self._rr_part_clicks >= 3
                                    and not self._kekkai_probe_appear(
                                        "I_FIRE", "I_FIRE_AGAIN")):
                                self._rr_no_target = True
                                self._backrow_account_blocked = True
                                self.stats["ticket_insufficient"] = 1
                                self._emit(type="account_block", i=i, page=page,
                                           label=label, event="rr_partition_inert",
                                           ename=ename)
                                                # DemonEncounter: DE_FIND portal often inert when map
                        # nodes already present; ban FIND and prefer map/lantern.
                        if (self.task == "DemonEncounter"
                                and label):
                            _tgt = label.split(":", 1)[-1]
                            # FIND: OAS spams until 现世 counter moves; Unchanged is OK.
                            if _tgt in ("I_DE_FIND", "DEMON_DE_FIND"):
                                self.stats["de_find_clicks"] = int(
                                    self.stats.get("de_find_clicks", 0) or 0) + 1
                                self._ban_label(label, steps=2)
                                self._emit(type="action", i=i, page=page,
                                           label=label, conf=0.0, source="prefer_gate",
                                           tag="DE_FIND_RETRY")
                            elif _tgt in ("I_DE_MAP_NODE", "I_DE_MAP_CHEST",
                                          "I_BOSS_GATHER"):
                                self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 8))
                                self._emit(type="action", i=i, page=page,
                                           label=label, conf=0.0, source="prefer_gate",
                                           tag="DE_MAP_SKIP")
                            elif _tgt in ("C_DM_BOSS_CLICK", "DM_BOSS_CLICK"):
                                # Center miss is expected until boss spawns; short cooldown only.
                                self._ban_label(label, steps=2)
                                self._de_center_tries = int(
                                    getattr(self, "_de_center_tries", 0) or 0) + 1
                                self.stats["de_center_tries"] = self._de_center_tries
                                if self._de_center_tries >= 2:
                                    self._de_boss_phase = "need_boss"
                                    self._de_center_tries = 0
                                    self.stats["de_boss_phase"] = "need_boss_retry"
                                self._emit(type="action", i=i, page=page,
                                           label=label, conf=0.0, source="prefer_gate",
                                           tag="DE_CENTER_RETRY")
# AreaBoss detail: inert FIRE => invalid_fire, allow close+switch.
                        if (self.task == "AreaBoss"
                                and page == "page_area_boss_detail"
                                and label
                                and label.split(":", 1)[-1] in (
                                    "RES_FIRE", "GI_FIRE", "I_FIRE")):
                            self._ab_invalid_fire = True
                            self.stats["invalid_fire"] = self.stats.get(
                                "invalid_fire", 0) + 1
                            # Resumed on detail with unknown slot: rotate
                            # preference toward later battles after close.
                            if not self._ab_current_battle:
                                self._ab_rotate_battles = True
                            # Keep FIRE banned while we close the detail.
                            self._ban_label(label, steps=max(
                                CLICK_COOLDOWN_STEPS, 8))
                            self._emit(type="area_boss", i=i, page=page,
                                       label=label, event="invalid_fire",
                                       battle=self._ab_current_battle,
                                       tried=sorted(self._ab_tried_battles),
                                       ename=ename)
                        self._emit(type="action", i=i, page=page, label=label,
                                   conf=round(prob, 3), source=source,
                                   tag=f"CLICK_BLOCKED:{ename}")
                        if self.stats["unsupported"] >= self.unsupported_limit:
                            reason = "too_many_unsupported"
                            break
                        time.sleep(SETTLE_SLEEP_S)
                        continue
                    raise
                if tag is None:
                    self.stats["unsupported"] += 1
                    self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                    self._emit(type="action", i=i, page=page, label=label,
                               conf=round(prob, 3), source=source,
                               tag="UNSUPPORTED")
                    if self.stats["unsupported"] >= self.unsupported_limit:
                        reason = "too_many_unsupported"
                        break
                    continue

                self.stats["actions"] += 1
                if self.task == "DemonEncounter" and label:
                    _tgt = label.split(":", 1)[-1]
                    if _tgt in ("I_DE_FIND", "DEMON_DE_FIND"):
                        self.stats["de_find_clicks"] = int(
                            self.stats.get("de_find_clicks", 0) or 0) + 1
                    if _tgt in ("I_DE_SHEET_CLOSE", "I_LETTER_CLOSE"):
                        # Top-right red X closed full-gather → 首领 for another boss.
                        self._de_boss_phase = "need_boss"
                        self._de_center_tries = 0
                        self._de_gather_cache = (None, False)
                        self.stats["de_gather_exits"] = int(
                            self.stats.get("de_gather_exits", 0) or 0) + 1
                        self.stats["de_boss_phase"] = "need_boss_after_gather_exit"
                        self._emit(type="action", i=i, page=page, label=label,
                                   conf=round(prob, 3), source=source,
                                   tag="DE_GATHER_FULL_EXIT")
                        try:
                            if hasattr(self.runner, "device") and hasattr(
                                    self.runner.device, "click_record_clear"):
                                self.runner.device.click_record_clear()
                        except Exception:
                            pass
                    if _tgt in ("I_DE_BOSS", "I_DE_BOSS_BEST", "DEMON_DE_BOSS"):
                        self._de_boss_phase = "after_boss"
                        self._de_center_tries = 0
                        self.stats["de_boss_clicks"] = int(
                            self.stats.get("de_boss_clicks", 0) or 0) + 1
                        self.stats["de_boss_phase"] = "after_boss"
                        self._emit(type="action", i=i, page=page, label=label,
                                   conf=round(prob, 3), source=source,
                                   tag="DE_BOSS_CLICKED")
                        # Clear OAS click-history pause so center/FIRE can proceed.
                        try:
                            if hasattr(self.runner, "device") and hasattr(
                                    self.runner.device, "click_record_clear"):
                                self.runner.device.click_record_clear()
                        except Exception:
                            pass
                    if _tgt in ("C_DM_BOSS_CLICK", "DM_BOSS_CLICK"):
                        self._de_center_tries = int(
                            getattr(self, "_de_center_tries", 0) or 0) + 1
                        self.stats["de_center_tries"] = self._de_center_tries
                        # OAS: after 2 center misses, re-click 首领.
                        if self._de_center_tries >= 2 and not self._kekkai_probe_appear(
                                "I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE"):
                            self._de_boss_phase = "need_boss"
                            self._de_center_tries = 0
                            self.stats["de_boss_phase"] = "need_boss_retry"
                    if _tgt in ("I_BOSS_FIRE", "I_BEST_BOSS_FIRE", "I_DE_SMALL_FIRE",
                                "I_PREPARE_HIGHLIGHT", "GI_PREPARE"):
                        self.stats["de_fire_clicks"] = int(
                            self.stats.get("de_fire_clicks", 0) or 0) + 1
                action_pending = True
                if tag.startswith("random_tap"):
                    self.stats["random_taps"] += 1
                elif tag == "settlement_handler":
                    self.stats["settlement"] += 1
                # AreaBoss: FIRE "ok" but still on detail => consecutive no-change.
                if (self.task == "AreaBoss"
                        and page == "page_area_boss_detail"
                        and label
                        and label.split(":", 1)[-1] in ("RES_FIRE", "GI_FIRE")
                        and not getattr(self, "_ab_invalid_fire", False)):
                    # Quick re-identify; if still detail, count toward invalid_fire.
                    try:
                        time.sleep(SETTLE_SLEEP_S)
                        still = self._identify_page(settled=False)
                    except Exception:
                        still = page
                    if still == "page_area_boss_detail" or still is None:
                        self._ab_fire_nochange = getattr(self, "_ab_fire_nochange", 0) + 1
                        self._emit(type="area_boss", i=i, page=page, label=label,
                                   event="fire_nochange",
                                   count=self._ab_fire_nochange,
                                   battle=self._ab_current_battle,
                                   still_page=still)
                        if self._ab_fire_nochange >= 2:
                            self._ab_invalid_fire = True
                            self.stats["invalid_fire"] = self.stats.get(
                                "invalid_fire", 0) + 1
                            if not self._ab_current_battle:
                                self._ab_rotate_battles = True
                            self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 8))
                            self._emit(type="area_boss", i=i, page=page,
                                       label=label, event="invalid_fire",
                                       battle=self._ab_current_battle,
                                       tried=sorted(self._ab_tried_battles),
                                       ename="FireNoPageChange")
                    else:
                        self._ab_fire_nochange = 0
                # After opening filter, briefly ban RES_FILTER so battle
                # slots are tried next (AreaBoss page only).
                if (page == "page_area_boss"
                        and label and label.endswith("RES_FILTER")):
                    self._ban_label(label, steps=CLICK_COOLDOWN_STEPS)
                if (self.task in ("KekkaiUtilize", "KekkaiActivation")
                        and page == "page_guild"
                        and label and label.split(":", 1)[-1] in (
                            "KU_GUILD_EXPAND", "I_GUILD_EXPAND")):
                    # Expand is rarely the utilize path; cool it so realm is tried.
                    self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                if (self.task in ("KekkaiUtilize", "KekkaiActivation")
                        and label and label.split(":", 1)[-1] in (
                            "PAGE_MAIN_GOTO_GUILD", "I_MAIN_GOTO_GUILD",
                            "KU_GUILD_REALM", "I_GUILD_REALM")):
                    self._ban_label("click:UI_UI_BACK_YELLOW",
                                    steps=max(CLICK_COOLDOWN_STEPS, 6))
                # OCR 育成: always cool after click; if page stuck, escalate ban.
                if (self.task == "TalismanPass" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_TP_GET_ALL", "I_RED_POINT_TASK",
                               "I_RED_POINT_LEVEL", "I_TP_LEVEL_1",
                               "I_TP_LEVEL_2", "I_TP_LEVEL_3"):
                        self._tp_claimed = getattr(self, "_tp_claimed", 0) + 1
                        self.stats["tp_claimed"] = self._tp_claimed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="talisman", i=i, page=page, label=label,
                                   event="claim_click", count=self._tp_claimed)
                if (self.task == "Delegation" and label):
                    tgt = label.split(":", 1)[-1]
                    # Opening the completed row is progress, not yet claimed.
                    if tgt == "DELEGATION_COMPLETED_ROW":
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="delegation", i=i, page=page, label=label,
                                   event="row_open")
                    if tgt in ("I_REWARDS_GET", "REWARDS_REWARDS_GET",
                               "I_REWARDS_DONE", "REWARDS_REWARDS_DONE",
                               "I_REWARDS_CHAT", "REWARDS_REWARDS_CHAT",
                               "I_CHAT_1", "I_CHAT_2", "I_REWARDS_FALSE"):
                        self._deleg_claimed = getattr(self, "_deleg_claimed", 0) + 1
                        self.stats["deleg_claimed"] = self._deleg_claimed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="delegation", i=i, page=page, label=label,
                                   event="claim_click", count=self._deleg_claimed)
                    if tgt in ("I_D_START", "D_D_START"):
                        # Confirm alone is offer; START is the real dispatch.
                        self._deleg_dispatched = getattr(
                            self, "_deleg_dispatched", 0) + 1
                        self.stats["deleg_dispatched"] = self._deleg_dispatched
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="delegation", i=i, page=page, label=label,
                                   event="dispatch_click",
                                   count=self._deleg_dispatched)
                if (self.task == "DailyTrifles" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_HARVEST_MAIL", "DT_HARVEST_MAIL",
                               "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"):
                        self._dt_mail_open = True
                        self._dt_mail_empty = 0
                        self.stats["dt_mail_open"] = 1
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                        self._emit(type="daily_trifles", i=i, page=page,
                                   label=label, event="mail_open")
                    if tgt in ("I_HARVEST_MAIL_ALL", "DT_HARVEST_MAIL_ALL",
                               "I_READ_ALL_MAIL"):
                        self._dt_mail_open = True
                        self._dt_mail_claimed = getattr(
                            self, "_dt_mail_claimed", 0) + 1
                        self.stats["dt_mail_claimed"] = self._dt_mail_claimed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="daily_trifles", i=i, page=page,
                                   label=label, event="mail_claim",
                                   count=self._dt_mail_claimed)
                    if tgt == "I_HARVEST_MAIL_CONFIRM":
                        self._dt_mail_open = True
                        self._dt_mail_confirmed = True
                        self._dt_mail_pass_done = True
                        self._dt_mail_claimed = getattr(
                            self, "_dt_mail_claimed", 0) + 1
                        self.stats["dt_mail_confirmed"] = 1
                        self.stats["dt_mail_claimed"] = self._dt_mail_claimed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="daily_trifles", i=i, page=page,
                                   label=label, event="mail_confirm",
                                   count=self._dt_mail_claimed)
                    if tgt == "I_DT_COURTYARD_BACK" or (
                            page == "page_courtyard_affairs"
                            and tgt in ("UI_UI_BACK_YELLOW", "I_UI_BACK_YELLOW",
                                        "I_GR_BACK_YELLOW", "GI_BACK_YELLOW_SEA")):
                        # Beans already claimed => dt_done may stay 0; still latch leave.
                        self._dt_courtyard_done = True
                        self.stats["dt_courtyard_done"] = 1
                        if int(getattr(self, "_dt_done", 0) or 0) == 0:
                            self.stats["dt_beans"] = "already_claimed_or_absent"
                        self._dt_want_leave_courtyard = False
                        self._emit(type="daily_trifles", i=i, page=page,
                                   label=label, event="courtyard_done",
                                   via="back_click",
                                   dt_done=int(getattr(self, "_dt_done", 0) or 0))
                    if ("HARVEST" in tgt or tgt in (
                            "DT_ONE_COMPLETE", "I_ONE_COMPLETE",
                            "STORE_ROOM_GIFT", "STORE_DAILY_TAB",
                            "SCREENSHOTS_CLICK_BLESS",
                            "I_ONE_CLICK_BLESS", "I_CLICK_BLESS")):
                        self._dt_done = getattr(self, "_dt_done", 0) + 1
                        self.stats["dt_done"] = self._dt_done
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="daily_trifles", i=i, page=page,
                                   label=label, event="progress_click",
                                   count=self._dt_done)
                if (self.task == "SoulsTidy" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt.startswith("I_ST_") or tgt in ("C_ST_DETAIL", "st_detail"):
                        self._st_done = getattr(self, "_st_done", 0) + 1
                        self.stats["st_done"] = self._st_done
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="souls_tidy", i=i, page=page, label=label,
                                   event="tidy_click", count=self._st_done)
                        if tgt in ("I_ST_GREED", "I_ST_FEED_NOW", "I_ST_TIDY",
                                   "I_ST_DONATE", "I_ST_GREED_HABIT"):
                            self._st_core_attempt = getattr(
                                self, "_st_core_attempt", 0) + 1
                            self.stats["st_core_attempt"] = self._st_core_attempt
                            # Count as core once click lands on these actions.
                            self._st_core = getattr(self, "_st_core", 0) + 1
                            self.stats["st_core"] = self._st_core
                        if tgt in ("I_ST_UNSELECTED",):
                            self._st_core_attempt = getattr(
                                self, "_st_core_attempt", 0) + 1
                    if tgt in ("I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL",
                               "I_ST_GOD_PRESENT", "SOULS_FEED_CONFIRM"):
                        self._st_confirm = getattr(self, "_st_confirm", 0) + 1
                        self.stats["st_confirm"] = self._st_confirm
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="souls_tidy", i=i, page=page, label=label,
                                   event="confirm_click", count=self._st_confirm)
                if (self.task == "CollectiveMissions" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_CM_GET_REWARD", "CM_CM_GET_REWARD",
                               "I_CM_REWARDS", "CM_CM_REWARDS",
                               "I_CM_PRESENT", "CM_CM_PRESENT"):
                        self._cm_claimed = getattr(self, "_cm_claimed", 0) + 1
                        self.stats["cm_claimed"] = self._cm_claimed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="collective", i=i, page=page, label=label,
                                   event="claim_click", count=self._cm_claimed)
                    if tgt in ("I_FEED_SUBMIT", "I_SL_SUBMIT",
                               "I_CM_ADD_1", "I_CM_ADD_2", "I_CM_ADD_3", "I_CM_ADD_4",
                               "C_CM_1", "C_CM_2", "C_CM_3"):
                        self._cm_submitted = getattr(self, "_cm_submitted", 0) + 1
                        self.stats["cm_submitted"] = self._cm_submitted
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="collective", i=i, page=page, label=label,
                                   event="submit_click", count=self._cm_submitted)
                        if (self._cm_submitted >= 2
                                and not self._kekkai_probe_appear(
                                    "I_FEED_SUBMIT", "I_SL_SUBMIT")):
                            self._cm_want_close = True
                    if tgt in ("I_CM_SWITCH", "CM_CM_SWITCH"):
                        self._cm_switch_clicks = getattr(
                            self, "_cm_switch_clicks", 0) + 1
                        self.stats["cm_switch"] = self._cm_switch_clicks
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 2))
                    if tgt in ("I_CM_CLOSE", "CM_CM_CLOSE"):
                        self._cm_entered = True
                        self._cm_closed = getattr(self, "_cm_closed", 0) + 1
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="collective", i=i, page=page, label=label,
                                   event="close_click")
                if (self.task == "WeeklyTrifles" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_WT_HAPPY_GET", "TOUCH_FISH_WT_HAPPY_GET",
                               "I_WT_SAVE_ALL", "TOUCH_FISH_WT_SAVE_ALL",
                               "I_WT_TF_CONFIRM", "TOUCH_FISH_WT_TF_CONFIRM"):
                        self._wt_claimed = getattr(self, "_wt_claimed", 0) + 1
                        self.stats["wt_claimed"] = self._wt_claimed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="weekly_trifles", i=i, page=page,
                                   label=label, event="claim_click",
                                   count=self._wt_claimed)
                if (self.task == "WeeklyPurchase" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_E_EXIT_CONFIRM", "I_UI_CONFIRM_YES"):
                        self.stats["wp_exit_confirm"] = (
                            getattr(self, "stats", {}).get("wp_exit_confirm", 0) + 1)
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="weekly_purchase", i=i, page=page,
                                   label=label, event="exploration_exit_confirm")
                    if tgt in ("SHRINE_S_SUMMON_TO_SHRINE", "I_S_SUMMON_TO_SHRINE"):
                        self._wp_shrine_click = getattr(
                            self, "_wp_shrine_click", 0) + 1
                        self.stats["wp_shrine_click"] = self._wp_shrine_click
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="weekly_purchase", i=i, page=page,
                                   label=label, event="shrine_entry_click",
                                   count=self._wp_shrine_click)
                    # Selecting shelf item != purchased. Only confirm/pay counts.
                    if tgt in ("I_S_WHITE_FOUR", "SHRINE_S_WHITE_FOUR",
                               "I_S_WHITE_FIVE", "SHRINE_S_WHITE_FIVE",
                               "I_S_BLACK", "SHRINE_S_BLACK",
                               "I_S_BUY_WHITE_FOUR", "SHRINE_S_BUY_WHITE_FOUR",
                               "I_S_BUY_WHITE_FIVE", "SHRINE_S_BUY_WHITE_FIVE",
                               "I_S_BUY_BLACK", "SHRINE_S_BUY_BLACK",
                               "I_S_BUY_UP", "SHRINE_S_BUY_UP"):
                        self._wp_shrine_seen = True
                        self.stats["wp_shrine_seen"] = 1
                        self._wp_item_pick = getattr(self, "_wp_item_pick", 0) + 1
                        self.stats["wp_item_pick"] = self._wp_item_pick
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="weekly_purchase", i=i, page=page,
                                   label=label, event="item_pick",
                                   count=self._wp_item_pick)
                    if tgt in ("I_S_CONFIRM_WHITE_FOUR",
                               "SHRINE_S_CONFIRM_WHITE_FOUR",
                               "I_S_CONFIRM_WHITE_FIVE",
                               "SHRINE_S_CONFIRM_WHITE_FIVE",
                               "I_S_CONFIRM_BLACK", "SHRINE_S_CONFIRM_BLACK",
                               "I_S_TOKEN_PAY", "SHRINE_S_TOKEN_PAY"):
                        self._wp_exchanged = getattr(self, "_wp_exchanged", 0) + 1
                        self.stats["wp_exchanged"] = self._wp_exchanged
                        self._wp_shrine_seen = True
                        self.stats["wp_shrine_seen"] = 1
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="weekly_purchase", i=i, page=page,
                                   label=label, event="exchange_click",
                                   count=self._wp_exchanged)
                if self.task == "Secret" and label:
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_SE_ENTER", "SE_SE_ENTER"):
                        self._se_enter_clicks = int(getattr(self, "_se_enter_clicks", 0) or 0) + 1
                        if (self._se_enter_clicks >= 3
                                and not self._kekkai_probe_appear("I_SE_FIRE", "I_FIRE")):
                            self._se_no_fire = True
                            self._backrow_account_blocked = True
                            self.stats["already_done"] = 1
                            self._emit(type="account_block", i=i, page=page,
                                       label=label, event="secret_enter_no_fire")
                    elif tgt in ("I_SE_FIRE", "SE_SE_FIRE", "I_FIRE", "GI_FIRE"):
                        self._se_enter_clicks = 0
                if self.task == "RealmRaid" and label:
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("C_PARTITION_1", "C_PARTITION_2", "C_PARTITION_3",
                               "C_PARTITION_4", "C_PARTITION_5", "C_PARTITION_6",
                               "I_MEDAL_0", "I_MEDAL_1", "I_MEDAL_2", "I_MEDAL_3",
                               "I_MEDAL_4", "I_MEDAL_5"):
                        self._rr_part_clicks = int(getattr(self, "_rr_part_clicks", 0) or 0) + 1
                        if (self._rr_part_clicks >= 4
                                and not self._kekkai_probe_appear("I_FIRE", "I_FIRE_AGAIN")):
                            self._rr_no_target = True
                            self._backrow_account_blocked = True
                            self.stats["ticket_insufficient"] = 1
                            self._emit(type="account_block", i=i, page=page,
                                       label=label, event="rr_no_fire_after_target")
                    elif tgt in ("I_FIRE", "I_FIRE_AGAIN", "GI_FIRE", "RES_FIRE"):
                        self._rr_part_clicks = 0
                if (self.task == "WantedQuests" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_WQ_SEAL", "WQ_WQ_SEAL", "I_WQ_DONE", "WQ_WQ_DONE",
                               "I_WQ_BOX", "WQ_WQ_BOX", "C_SPECIAL_MAIN"):
                        # Single increment (old path double-counted to +2/click).
                        self._wq_seal_click = int(
                            getattr(self, "_wq_seal_click", 0) or 0) + 1
                        self.stats["wq_seal_click"] = self._wq_seal_click
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="wanted", i=i, page=page, label=label,
                                   event="seal_click", count=self._wq_seal_click)
                        if (self._wq_seal_click >= 3
                                and page == "page_main"
                                and not self._kekkai_probe_appear(
                                    "I_TRACE_ENABLE", "I_TRACE_DISABLE",
                                    "I_GOTO_1", "I_WQC_FIRE", "I_UI_BACK_RED",
                                    "UI_UI_BACK_RED")):
                            self._wq_no_target = True
                            self.stats["no_target"] = 1
                            self._emit(type="account_block", i=i, page=page,
                                       label=label, event="wq_seal_no_board")
                    elif page == "page_wanted" or tgt in (
                            "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4",
                            "I_WQC_FIRE", "I_WQSE_FIRE", "I_WQSE_SPECIAL_FIRE",
                            "I_TRACE_ENABLE"):
                        # Reached board actions — keep seal count for diagnostics
                        # but clear premature no_target.
                        self._wq_no_target = False
                        self._emit(type="wanted", i=i, page=page, label=label,
                                   event="board_action", target=tgt)
                        actionable = self._kekkai_probe_appear(
                            "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4",
                            "I_WQC_FIRE", "I_WQSE_FIRE", "I_WQSE_SPECIAL_FIRE",
                            "I_TRACE_ENABLE", "I_TRACE_DISABLE")
                        if (page == "page_wanted" and not actionable
                                and int(getattr(self, "_wq_board_idle", 0) or 0) >= 2):
                            self._wq_already_done = True
                            self.stats["already_done"] = 1
                            self._emit(type="account_block", i=i, page=page,
                                       label=label, event="wq_board_no_quest")
                        if page == "page_wanted" and not actionable:
                            self._wq_board_idle = int(
                                getattr(self, "_wq_board_idle", 0) or 0) + 1
                        else:
                            self._wq_board_idle = 0
                if (self.task == "AbyssShadows" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("PAGE_GUILD_TO_SHRIN", "I_GUILD_TO_SHRIN",
                               "I_CM_SHRINE"):
                        self._as_shrine_seen = getattr(
                            self, "_as_shrine_seen", 0) + 1
                        self.stats["as_shrine_seen"] = self._as_shrine_seen
                if (self.task == "Pets" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt in ("I_PET_FEAST", "PET_PET_FEAST"):
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 3))
                        self._emit(type="pets", i=i, page=page, label=label,
                                   event="feast_click")
                    if tgt in ("I_PET_FEED", "PET_PET_FEED",
                               "I_PET_SKIP", "PET_PET_SKIP"):
                        self._pets_fed = getattr(self, "_pets_fed", 0) + 1
                        self.stats["pets_fed"] = self._pets_fed
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="pets", i=i, page=page, label=label,
                                   event="feed_click", count=self._pets_fed)
                if (self.task == "KekkaiActivation" and label):
                    tgt = label.split(":", 1)[-1]
                    if tgt.startswith("I_A_HARVEST_"):
                        self._ka_harvested = getattr(self, "_ka_harvested", 0) + 1
                        self.stats["ka_harvested"] = self._ka_harvested
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 4))
                        self._emit(type="kekkai", i=i, page=page, label=label,
                                   event="harvest_click",
                                   count=self._ka_harvested)
                    if tgt == "I_A_ACTIVATE_YELLOW":
                        self._ka_activated = True
                        self.stats["ka_activated"] = True
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                        self._emit(type="kekkai", i=i, page=page, label=label,
                                   event="activate_click")
                    if tgt.startswith("I_CARD_ENTRY"):
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                if (self.task == "KekkaiUtilize" and label
                        and label.split(":", 1)[-1] in (
                            "R_SHIKIGAMI", "O_R_SHIKIGAMI")):
                    self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 6))
                    try:
                        time.sleep(SETTLE_SLEEP_S)
                        still = self._identify_page(settled=False)
                    except Exception:
                        still = page
                    if still in (None, "page_guild_realm"):
                        self._ku_shiki_nochange = getattr(
                            self, "_ku_shiki_nochange", 0) + 1
                        self._ban_label(label, steps=max(CLICK_COOLDOWN_STEPS, 10))
                        self.stats["ku_shiki_nochange"] = self._ku_shiki_nochange
                        self._emit(type="kekkai", i=i, page=page, label=label,
                                   event="shiki_nochange",
                                   count=self._ku_shiki_nochange,
                                   still_page=still)
                    else:
                        self._ku_shiki_nochange = 0
                        if still in ("page_guild_realm_growth",
                                     "page_guild_realm_utilize"):
                            # Entry succeeded: shorten cooldown so if anything ever backs out
                            # to page_guild_realm we can re-enter 式神育成 cleanly.
                            self._ban_label(label, steps=2)
                            self._emit(type="kekkai", i=i, page=page,
                                       label=label, event="shiki_entered",
                                       still_page=still)
                # Template 蹭卡入口: cool OCR so we do not bounce back.
                if (self.task == "KekkaiUtilize" and label
                        and label.split(":", 1)[-1] in (
                            "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2")):
                    self._ku_add_click = getattr(self, "_ku_add_click", 0) + 1
                    self.stats["ku_add_click"] = self._ku_add_click
                    if getattr(self, "_ku_enter_click", 0):
                        self._ku_place_add = getattr(self, "_ku_place_add", 0) + 1
                        self.stats["ku_place_add"] = self._ku_place_add
                if (self.task == "KekkaiUtilize" and label
                        and label.split(":", 1)[-1] in (
                            "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
                            "I_U_CIRCLE_ALTERNATE")):
                    self._ku_confirm_click = getattr(self, "_ku_confirm_click", 0) + 1
                    self.stats["ku_confirm_click"] = self._ku_confirm_click
                    self._ban_label("click:R_SHIKIGAMI",
                                    steps=max(CLICK_COOLDOWN_STEPS, 8))
                    self._ban_label("click:O_R_SHIKIGAMI",
                                    steps=max(CLICK_COOLDOWN_STEPS, 8))
                    self._ban_label("click:UI_UI_BACK_BLUE",
                                    steps=max(CLICK_COOLDOWN_STEPS, 10))
                    self._ban_label("click:I_UI_BACK_BLUE",
                                    steps=max(CLICK_COOLDOWN_STEPS, 10))
                if self.task == "KekkaiUtilize" and label:
                    # Keep utilize path from draining AP boxes into activity overlays.
                    self._ban_label("click:I_BOX_AP", steps=max(CLICK_COOLDOWN_STEPS, 12))
                    self._ban_label("click:REALM_BOX_AP", steps=max(CLICK_COOLDOWN_STEPS, 12))
                    self._ban_label("click:REALM_AP_EXTRACT", steps=max(CLICK_COOLDOWN_STEPS, 12))
                    self._ban_label("click:I_BOX_EXP", steps=max(CLICK_COOLDOWN_STEPS, 12))
                    self._ban_label("click:I_BOX_EXP_MAX", steps=max(CLICK_COOLDOWN_STEPS, 12))
                    self._ban_label("click:REALM_BOX_EXP", steps=max(CLICK_COOLDOWN_STEPS, 12))
                # Track battle slot opens / invalid_fire close switches.
                if self.task == "AreaBoss" and label:
                    tgt = label.split(":", 1)[-1]
                    if page == "page_area_boss" and tgt.startswith("RES_BATTLE_"):
                        self._ab_current_battle = tgt
                        self._ab_invalid_fire = False
                        self._ab_fire_nochange = 0
                        self._ab_rotate_battles = False
                        self._emit(type="area_boss", i=i, page=page,
                                   label=label, event="battle_open",
                                   battle=tgt,
                                   tried=sorted(self._ab_tried_battles))
                    if (page == "page_area_boss_detail"
                            and tgt in ("RES_AB_CLOSE_RED", "RES_CLOSE_RED",
                                        "I_AB_CLOSE_RED")
                            and getattr(self, "_ab_invalid_fire", False)):
                        cur = self._ab_current_battle
                        if cur:
                            self._ab_tried_battles.add(cur)
                        self.stats["battle_switches"] = self.stats.get(
                            "battle_switches", 0) + 1
                        self._emit(type="area_boss", i=i, page=page,
                                   label=label, event="battle_switch",
                                   battle=cur,
                                   tried=sorted(self._ab_tried_battles))
                        self._ab_invalid_fire = False
                        self._ab_current_battle = None
                        # Ban FIRE briefly on list so next slot is preferred.
                        self._ban_label("click:RES_FIRE", steps=CLICK_COOLDOWN_STEPS)
                self._emit(type="action", i=i, page=page, label=label,
                           conf=round(prob, 3), source=source, tag=tag)
                prev_target = label.split(":", 1)[1]
                steps_in_page += 1
                episode_step += 1
            else:
                reason = "budget_exhausted"
        except KeyboardInterrupt:
            reason = "interrupted"
        except Exception as exc:
            reason = "exception"
            import traceback as _tb
            tb = _tb.format_exc()
            self._emit(type="error", where="loop",
                       error=f"{type(exc).__name__}: {exc}\n{tb}")
            self.stats["error"] = f"{type(exc).__name__}: {exc}\n{tb}"
            try:
                print(f"[live.py loop exception]\n{tb}", flush=True)
            except Exception:
                pass

        _e2e_rec = getattr(self, "_e2e_recorder", None)
        if _e2e_rec is not None:
            try:
                _last_img = getattr(getattr(self, "runner", None), "device", None)
                _last_rgb = getattr(_last_img, "image", None) if _last_img is not None else None
                _r_str = str(reason or "")
                _clean_done = (
                    _r_str not in ("stopped", "interrupted", "exception", "budget_exhausted", "abstain", "game_exited", "")
                    and not _r_str.endswith(("_failed", "_error", "_timeout"))
                )
                if _clean_done and _last_rgb is not None and reason != "e2e_done":
                    _e2e_rec.record_done(_last_rgb, reason=str(reason or "done"))
                _e2e_rec.close(reason=str(reason or ""), completed=_clean_done, last_image=_last_rgb)
                _sh = getattr(_e2e_rec, "shadow", None)
                if _sh is not None:
                    _sh_sum = _sh.summary()
                    self.stats["e2e_shadow_steps"] = _sh_sum.get("steps")
                    self.stats["e2e_shadow_hit60"] = _sh_sum.get("hit60")
                    self._emit(type="e2e_shadow_summary", **_sh_sum)
            except Exception:
                pass
        self.stats["reason"] = reason
        self._emit(type="done", task=self.task, reason=reason,
                   stats=dict(self.stats))
        return self.stats
