from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.teacher_student import HybridTeacherPolicy


def _make_bound_live(task: str = "Exploration", identify_seq=None, rule_latch_on_calls=None, img=None):
    seq = list(identify_seq or [])
    latch_calls = set(rule_latch_on_calls or [])
    calls = {"identify": 0, "screenshot": 0, "orig_hard_close": 0}
    emitted = []

    class _DummyRunner:
        def __init__(self):
            self.device = types.SimpleNamespace(image=img)
            self._page_calls = 0

        def screenshot(self):
            calls["screenshot"] += 1

        def get_current_page(self):
            return None

    runner = _DummyRunner()
    live = types.SimpleNamespace(
        runner=runner,
        stop_event=types.SimpleNamespace(is_set=lambda: False),
        stats={"rule_page_fills": 0, "transition_settles": 0},
        _emit=lambda **kw: emitted.append(kw),
        _settle_page=lambda i, settled_hint=None: "orig",
        _hard_close_settings_overlay=lambda reason="start": (
            calls.__setitem__("orig_hard_close", calls["orig_hard_close"] + 1) or True
        ),
    )

    def _identify_page(settled=None):
        idx = calls["identify"]
        calls["identify"] += 1
        if idx in latch_calls:
            live.stats["rule_page_fills"] += 1
        if idx < len(seq):
            return seq[idx]
        return seq[-1] if seq else None

    live._identify_page = _identify_page
    pol = HybridTeacherPolicy(
        task=task,
        base_model=types.SimpleNamespace(actions=[], predict_one=lambda _s: (None, 0.0)),
        llm_callable=lambda _m: "",
        enable_archive=False,
    )
    pol.bind_live_runner(live)
    return pol, live, calls, emitted


class FastSettleAndOverlayGuardTests(unittest.TestCase):
    def test_fast_new_page_settles_in_one_oas_read_without_sleep(self):
        _, live, calls, emitted = _make_bound_live("Exploration", ["page_exploration"])
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg = live._settle_page(1, settled_hint=True)
        self.assertEqual(pg, "page_exploration")
        self.assertEqual(calls["identify"], 1)
        self.assertEqual(sleeps, [])
        self.assertEqual(emitted[-1]["need"], 1)

    def test_null_then_fast_page_uses_015s_sleep_and_returns_on_poll1(self):
        _, live, calls, emitted = _make_bound_live("Exploration", [None, "page_reward"])
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg = live._settle_page(2, settled_hint=True)
        self.assertEqual(pg, "page_reward")
        self.assertEqual(calls["identify"], 2)
        self.assertEqual(sleeps, [0.15])
        self.assertEqual(emitted[-1]["poll"], 1)
        self.assertEqual(emitted[-1]["need"], 1)

    def test_same_page_on_poll0_requires_two_reads_to_prevent_double_click(self):
        _, live, calls, _ = _make_bound_live(
            "Exploration", ["page_exp_main", "page_exp_main", "page_exp_main"]
        )
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg1 = live._settle_page(1, settled_hint=True)
            self.assertEqual(pg1, "page_exp_main")
            self.assertEqual(calls["identify"], 1)
            # Next step sees same page on poll=0 -> requires 2 reads (1 sleep of 0.15s)
            pg2 = live._settle_page(2, settled_hint=True)
        self.assertEqual(pg2, "page_exp_main")
        self.assertEqual(calls["identify"], 3)
        self.assertEqual(sleeps, [0.15])

    def test_rule_page_latch_requires_two_reads(self):
        _, live, calls, emitted = _make_bound_live(
            "WantedQuests",
            ["page_wanted", "page_wanted"],
            rule_latch_on_calls={0, 1},
        )
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg = live._settle_page(1, settled_hint=True)
        self.assertEqual(pg, "page_wanted")
        self.assertEqual(calls["identify"], 2)
        self.assertEqual(sleeps, [0.15])
        self.assertEqual(emitted[0]["need"], 2)

    def test_non_fast_battle_page_requires_two_reads(self):
        _, live, calls, emitted = _make_bound_live("Exploration", ["page_battle", "page_battle"])
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg = live._settle_page(1, settled_hint=True)
        self.assertEqual(pg, "page_battle")
        self.assertEqual(calls["identify"], 2)
        self.assertEqual(sleeps, [0.15])
        self.assertEqual(emitted[0]["need"], 2)

    def test_env_overrides_sleep_and_need(self):
        _, live, calls, _ = _make_bound_live("Exploration", ["page_main", "page_main", "page_main"])
        sleeps = []
        with mock.patch.dict(os.environ, {"TOMOE_SETTLE_SLEEP_S": "0.15", "TOMOE_SETTLE_NEED_OVERRIDE": "3"}):
            with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
                pg = live._settle_page(1, settled_hint=True)
        self.assertEqual(pg, "page_main")
        self.assertEqual(calls["identify"], 3)
        self.assertEqual(sleeps, [0.15, 0.15])

    def test_cold_start_transient_none_retries_and_skips_blind_click(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pol, live, calls, _ = _make_bound_live("Exploration", [], img=frame)
        # First probe returns None (transient), second probe after 0.25s screenshot returns page_main
        probe_pages = [None, types.SimpleNamespace(name="page_main")]
        live.runner.get_current_page = lambda: probe_pages.pop(0) if probe_pages else types.SimpleNamespace(name="page_main")
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            res = live._hard_close_settings_overlay(reason="run_start")
        self.assertFalse(res)
        self.assertEqual(calls["orig_hard_close"], 0)
        self.assertEqual(calls["screenshot"], 1)
        self.assertEqual(sleeps, [0.25])
        self.assertEqual(live.stats.get("settings_overlay"), "skipped_clean_page")

    def test_live_py_pending_branch_skips_duplicate_identify_before_settle(self):
        src = (ROOT / "trace" / "live.py").read_text(encoding="utf-8")
        self.assertIn("if pending:\n                        page = self._settle_page(i, settled_hint=_settled)", src)
        self.assertIn('and page == "page_kekkai_toppa"', src)
        self.assertIn("_last_verified_click_mono", src)

    def test_liquid_cfc_never_spawns_subprocess_when_inprocess_unavailable(self):
        from tools import liquid_play
        pol, live, _, _ = _make_bound_live("RealmRaid", [])
        pol.enable_cfc = True
        pol.cfc_dir = ROOT
        with mock.patch.object(liquid_play, "_torch_available", return_value=False), \
                mock.patch.object(liquid_play, "decide_via_subprocess", side_effect=AssertionError("must not spawn subprocess")):
            lab, conf = pol._try_liquid_cfc(types.SimpleNamespace(page="page_exploration"), 0.7)
            res = liquid_play.decide({}, device="t", session="s", timestamp=0.0, legal_labels=["a"], allow_execute=True, model=ROOT, confidence=0.7, allow_subprocess=False)
        self.assertIsNone(lab)
        self.assertEqual(conf, 0.0)
        self.assertFalse(res["would_accept"])

    def test_rule_appears_batches_multiple_rules_into_prepare_appear_cache(self):
        pol, live, _, _ = _make_bound_live("Exploration", [])
        batched = []
        r1 = types.SimpleNamespace(match=lambda *_a, **_k: False)
        r2 = types.SimpleNamespace(match=lambda *_a, **_k: True)
        live.runner.R1 = r1
        live.runner.R2 = r2
        live.runner.prepare_appear_cache = lambda rules: batched.append(list(rules))
        live.runner.appear = lambda r: r is r2
        self.assertTrue(pol._rule_appears("R1", "R2"))
        self.assertEqual(len(batched), 1)
        self.assertEqual(batched[0], [r1, r2])

    def test_exploration_fast_identify_skips_orig_identify_on_exp_main(self):
        orig_calls = []
        pol, live, _, _ = _make_bound_live("Exploration", [])
        # Rebind with a spy orig_identify_page
        live._identify_page = lambda settled=None: (orig_calls.append(settled) or "page_exploration")
        r_main = types.SimpleNamespace(match=lambda *_a, **_k: True)
        live.runner.I_E_SETTINGS_BUTTON = r_main
        live.runner.appear = lambda r: r is r_main
        pol.bind_live_runner(live)
        pg = live._identify_page(settled=True)
        self.assertEqual(pg, "page_exp_main")
        self.assertEqual(orig_calls, [])

    def test_realm_raid_queue_progress_stop_does_not_abort_after_first_battle(self):
        pol, live, _, _ = _make_bound_live("RealmRaid", [])
        pol._generic_battle_saw_settlement = True
        live._queue_progress_stop = lambda pg: None
        pol.bind_live_runner(live)
        stop_rsn = live._queue_progress_stop("page_realm_raid")
        self.assertIsNone(stop_rsn)
        self.assertFalse(pol._cr.pending)

    def test_async_trajectory_recorder_preserves_jpeg_shadow_and_changed(self):
        import json, tempfile
        from e2e_policy.recorder import TrajectoryRecorder

        class _FakeShadow:
            def __init__(self):
                self.calls = 0

            def evaluate(self, _img, **_kw):
                self.calls += 1
                return {"shadow_hit60": True, "shadow_err_px": 12.0}

            def summary(self):
                return {"steps": self.calls, "hit60": 1.0}

        with tempfile.TemporaryDirectory() as td:
            rec = TrajectoryRecorder("Exploration", config="tomoe2", run_id="test_async", root=Path(td))
            sh = _FakeShadow()
            rec.shadow = sh
            img1 = np.zeros((720, 1280, 3), dtype=np.uint8)
            img2 = np.full((720, 1280, 3), 200, dtype=np.uint8)
            rec.begin_action("click", img1, x1=640, y1=360, control_name="TEST_BTN")
            rec.finish_action(img2)
            rec.record_done(img2, reason="done")
            rec.close(reason="done", completed=True, last_image=img2)
            lines = [json.loads(x) for x in rec.steps_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["kind"], "click")
            self.assertIs(lines[0]["changed"], True)
            self.assertIs(lines[0]["shadow_hit60"], True)
            self.assertTrue((rec.ep_dir / lines[0]["frame"]).is_file())
            self.assertEqual(sh.calls, 2)

    def test_image_runtime_retains_last_3_frames_and_600_templates(self):
        import pickle
        oas_root = str(ROOT / "oas_embedded")
        if oas_root not in sys.path:
            sys.path.append(oas_root)
        from module.image.runtime import ImageRuntime

        rt = ImageRuntime()
        try:
            self.assertEqual(rt.settings.template_cache_max_count, 600)
            payload = pickle.dumps(np.zeros((16, 16, 3), dtype=np.uint8))
            fids = [rt.register_frame(payload, config_name="tomoe2")["frame_id"] for _ in range(4)]
            # First frame evicted, last 3 retained!
            self.assertNotIn(fids[0], rt._frames)
            for fid in fids[1:]:
                self.assertIn(fid, rt._frames)
        finally:
            rt._stop_event.set()
            rt._scheduler.shutdown()

    def test_dark_fade_transition_does_not_abort_settle_early(self):
        # Regression for 2026-12-09 ff542b09: 1.5s black fade from page_main -> page_exploration
        # must not trigger null_static break at poll=1 and fall through to LLM BACK click.
        dark = np.full((720, 1280, 3), 8, dtype=np.uint8)
        bright = np.full((720, 1280, 3), 140, dtype=np.uint8)
        _, live, calls, _ = _make_bound_live("Exploration", [None, None, None, "page_exploration"], img=dark)
        orig_shot = live.runner.screenshot

        def _shot():
            orig_shot()
            if calls["screenshot"] >= 3:
                live.runner.device.image = bright

        live.runner.screenshot = _shot
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg = live._settle_page(1, settled_hint=True)
        self.assertEqual(pg, "page_exploration")
        self.assertEqual(calls["identify"], 4)

    def test_non_settle_identify_syncs_prev_settled_for_next_click(self):
        # Regression for 2026-12-09 40ca5dbd: step i=0 calls _identify_page() directly (not _settle_page()).
        # Right after clicking I_MAIN_GOTO_EXPLORATION, poll=0 still sees untransitioned page_main and
        # MUST treat it as same-page (need=2) so poll=1 catches the actual transition to page_exploration.
        _, live, calls, emitted = _make_bound_live(
            "RealmRaid", ["page_main", "page_main", "page_exploration"]
        )
        pg0 = live._identify_page(settled=None)
        self.assertEqual(pg0, "page_main")
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg1 = live._settle_page(1, settled_hint=True)
        self.assertEqual(pg1, "page_exploration")
        self.assertEqual(calls["identify"], 3)
        self.assertEqual(sleeps, [0.15])
        self.assertEqual(emitted[0]["page"], "page_main")
        self.assertEqual(emitted[0]["need"], 2)
        self.assertEqual(emitted[1]["page"], "page_exploration")
        self.assertEqual(emitted[1]["need"], 1)

    def test_exp_entrance_to_exploration_flash_requires_two_reads(self):
        # Regression for 2026-12-09 dd5184db: after clicking I_E_EXPLORATION_CLICK on page_exp_entrance,
        # the dismissing popup reveals 1 transient frame of page_exploration before entering page_exp_main.
        # poll=0 MUST require need=2 so poll=1 catches page_exp_main instead of mis-entering chapter select.
        _, live, calls, emitted = _make_bound_live(
            "Exploration", ["page_exp_entrance", "page_exploration", "page_exp_main"]
        )
        sleeps = []
        with mock.patch("server.teacher_student.time.sleep", side_effect=sleeps.append):
            pg0 = live._settle_page(1, settled_hint=True)
            self.assertEqual(pg0, "page_exp_entrance")
            pg1 = live._settle_page(2, settled_hint=True)
        self.assertEqual(pg1, "page_exp_main")
        self.assertEqual(calls["identify"], 3)
        self.assertEqual(sleeps, [0.15])
        self.assertEqual(emitted[1]["page"], "page_exploration")
        self.assertEqual(emitted[1]["need"], 2)
        self.assertEqual(emitted[2]["page"], "page_exp_main")
        self.assertEqual(emitted[2]["need"], 1)

    def test_wanted_quests_stray_hero_test_exits_deterministically(self):
        # Regression for 2026-12-10 2943c666: S_WQ_LIST_UP on page_exploration accidentally entered
        # page_hero_test and fell back to a 60s LLM call just to click I_UI_BACK_YELLOW.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "WantedQuests"
        adapter.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        adapter._generic_battle_saw_settlement = False
        adapter._run_max_actions = 120
        adapter._predict_calls = 18
        adapter._wq_current_route_type = None
        adapter._wq_invite_active_slot = None
        adapter._recent_actions = []
        adapter._unban_labels = lambda *a, **kw: None
        adapter._clear_device_click_history = lambda: None
        adapter._emit = lambda **kw: None
        adapter._rule_appears = lambda *names: any(n == "I_UI_BACK_YELLOW" for n in names)

        for stray_pg in ("page_hero_test", "page_six_gates"):
            state = SimpleNamespace(page=stray_pg, prev_target=None, last_changed=None, steps_in_page=1)
            decision = adapter._handle_task_oas_lifecycle(state, stray_pg)
            self.assertIsNotNone(decision, msg=stray_pg)
            self.assertEqual(decision[0], "click:I_UI_BACK_YELLOW", msg=stray_pg)

    def test_kekkai_page_guild_enters_realm_or_collapses_banner_deterministically(self):
        # Regression for 2026-12-11 31b731ba / 76ad6751 / dbe6487f: KekkaiUtilize & KekkaiActivation
        # fell back to 3 LLM calls (~136s, even misclicking I_GUILD_AP) on page_guild / expanded guild banner.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        for task in ("KekkaiUtilize", "KekkaiActivation"):
            adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
            adapter.task = task
            adapter.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
            adapter._recent_actions = []
            adapter._unban_labels = lambda *a, **kw: None
            adapter._clear_device_click_history = lambda: None
            adapter._emit = lambda **kw: None
            adapter._any_battle_or_settlement_visible = lambda: False

            # Case 1: page_guild with I_GUILD_REALM visible (alongside I_GUILD_AP) -> click I_GUILD_REALM
            visible = {"I_GUILD_REALM", "I_GUILD_AP", "I_GUILD_INFO"}
            adapter._rule_appears = lambda *names, v=visible: any(n in v for n in names)
            st = SimpleNamespace(page="page_guild", prev_target=None, last_changed=None, steps_in_page=1)
            dec = adapter._handle_task_oas_lifecycle(st, "page_guild")
            self.assertIsNotNone(dec)
            self.assertEqual(dec[0], "click:I_GUILD_REALM")

            # Case 2: page=None while guild banner expanded (I_GUILD_EXPAND + I_GUILD_REALM visible) -> click I_GUILD_REALM
            visible2 = {"I_GUILD_EXPAND", "I_GUILD_REALM"}
            adapter._rule_appears = lambda *names, v=visible2: any(n in v for n in names)
            st2 = SimpleNamespace(page=None, prev_target=None, last_changed=None, steps_in_page=1)
            dec2 = adapter._handle_task_oas_lifecycle(st2, None)
            self.assertIsNotNone(dec2)
            self.assertEqual(dec2[0], "click:I_GUILD_REALM")

            # Case 3: page=None with banner obscuring I_GUILD_REALM -> collapse banner via I_GUILD_EXPAND
            visible3 = {"I_GUILD_EXPAND"}
            adapter._rule_appears = lambda *names, v=visible3: any(n in v for n in names)
            dec3 = adapter._handle_task_oas_lifecycle(st2, None)
            self.assertIsNotNone(dec3)
            self.assertEqual(dec3[0], "click:I_GUILD_EXPAND")

    def test_fresh_scan_battle_settlement_short_circuits_before_llm(self):
        # Regression for 2026-12-11 bdb73e72 / 3618df2d: after a fast Exploration battle,
        # I_WIN faded in only on scan_visible_candidates(include_recovery=True)'s fresh frame,
        # previously burning 60s on external LLM fallback just to return click:I_WIN.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "Exploration"
        adapter.oas_repo = None
        adapter.verdict = "READY"
        adapter.config_name = "tomoe2"
        adapter.live = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=None)),
            _label_likely_executable=lambda lab: False,
        )
        adapter._cr = SimpleNamespace(pending=False)
        adapter._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
        adapter._recent_actions = []
        adapter._page_action_counts = {}
        adapter._predict_calls = 0
        adapter._inner_non_main_steps = 0
        adapter._visited_target_page = True
        adapter._target_page_steps = 1
        adapter._generic_battle_entered = False
        adapter._generic_battle_saw_settlement = False
        adapter._started_monotonic = 1e18
        adapter.enable_reference_fallback = True
        adapter.teacher_calls = 0
        adapter.small_model_hits = 0
        adapter.cfc_hits = 0
        adapter._commit_pending_if_verified = lambda st: None
        adapter._handle_wanted_invite_if_open = lambda: False
        adapter._confirm_oas_page_progress = lambda *a, **kw: None
        adapter._any_battle_or_settlement_visible = lambda: False
        adapter._rule_appears = lambda *names: False
        adapter._draft_temp_leave_appears = lambda runner: False
        adapter._handle_task_oas_lifecycle = lambda st, pg: None
        adapter._ensure_base_model = lambda: SimpleNamespace(predict_with_backoff=lambda st, th: (None, 0.0, "abstain"))
        adapter._try_liquid_cfc = lambda st, th: (None, 0.0)
        adapter._effective_time_budget_s = lambda: 1800.0
        adapter._get_target_pages = lambda: ("page_exp_main",)

        battle_calls = {"n": 0}
        def fake_battle_phase(pg):
            battle_calls["n"] += 1
            if battle_calls["n"] == 1:
                return None  # I_WIN not visible yet on stale settle frame
            return ("click:SETTLEMENT_RESULT_CONTINUE", 0.96, "battle_settlement_click")

        adapter._handle_battle_phase = fake_battle_phase
        adapter.scan_visible_candidates = lambda pg, include_recovery=False: ["click:I_WIN"]
        adapter._ensure_llm = lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called for I_WIN"))

        state = SimpleNamespace(page=None, prev_target="I_NORMAL_BATTLE_BUTTON", last_changed=True, steps_in_page=1)
        res = adapter.predict_with_backoff(state, threshold=0.7)
        self.assertEqual(res, ("click:SETTLEMENT_RESULT_CONTINUE", 0.96, "battle_settlement_click"))
        self.assertEqual(battle_calls["n"], 2)
        self.assertEqual(adapter.teacher_calls, 0)

    def test_kekkai_utilize_exits_friend_courtyard_after_shiki_modal_click(self):
        # Regression for 2026-12-11 b893f94e: clicking C_SHIKIGAMI_LEFT_1 incremented _ku_modal_shiki_tries
        # (not _ku_place_add), so dropping back to the friend's realm courtyard with only I_UI_BACK_YELLOW
        # previously burned 200s in LLM abstains until time_budget_courtyard_return.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "KekkaiUtilize"
        adapter.live = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=None)),
            _ku_enter_click=1,
            _ku_confirm_click=0,
            _ku_place_add=0,
            _ku_foster_timer_visible=lambda: False,
            stats={},
        )
        adapter._ku_placed_verified = False
        adapter._ku_shiki_clicked = True
        adapter._ku_modal_shiki_tries = 1
        adapter._ku_utilize_retries = 0
        adapter._kekkai_realm_harvest_done = True
        adapter._recent_actions = []
        adapter._any_battle_or_settlement_visible = lambda: False
        adapter._unban_labels = lambda *a, **kw: None
        adapter._clear_device_click_history = lambda: None
        adapter._emit = lambda **kw: None
        adapter._rule_appears = lambda *names: any(n == "I_UI_BACK_YELLOW" for n in names)

        latched = []
        adapter._latch_generic_courtyard_return = lambda pg, reason, **kw: latched.append((pg, reason))
        adapter._drive_generic_courtyard_return = lambda pg, **kw: ("click:I_UI_BACK_YELLOW", 0.96, "return_to_courtyard")

        st = SimpleNamespace(page=None, prev_target="C_SHIKIGAMI_LEFT_1", last_changed=True, steps_in_page=1)
        dec = adapter._handle_task_oas_lifecycle(st, None)
        self.assertEqual(dec, ("click:I_UI_BACK_YELLOW", 0.96, "return_to_courtyard"))
        self.assertEqual(latched, [(None, "utilize_failed")])

    def test_stale_page_main_refreshes_to_exploration_before_llm(self):
        # Regression for 2026-12-11 532a8141: animation lag left state.page='page_main' even though
        # the fresh scan frame was already on page_exploration; must refresh page and run OAS lifecycle
        # instead of calling LLM to misclick I_UI_BACK_YELLOW.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "Exploration"
        adapter.oas_repo = None
        adapter.verdict = "READY"
        adapter.config_name = "tomoe2"
        adapter.live = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=None)),
            _label_likely_executable=lambda lab: False,
            _identify_page=lambda settled=False: "page_exploration",
        )
        adapter._cr = SimpleNamespace(pending=False)
        adapter._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
        adapter._recent_actions = []
        adapter._page_action_counts = {}
        adapter._predict_calls = 0
        adapter._inner_non_main_steps = 0
        adapter._visited_target_page = False
        adapter._target_page_steps = 0
        adapter._generic_battle_entered = False
        adapter._generic_battle_saw_settlement = False
        adapter._started_monotonic = 1e18
        adapter.enable_reference_fallback = True
        adapter.teacher_calls = 0
        adapter.small_model_hits = 0
        adapter.cfc_hits = 0
        adapter._commit_pending_if_verified = lambda st: None
        adapter._handle_wanted_invite_if_open = lambda: False
        adapter._confirm_oas_page_progress = lambda *a, **kw: None
        adapter._handle_battle_phase = lambda pg: None
        adapter._any_battle_or_settlement_visible = lambda: False
        adapter._rule_appears = lambda *names: False
        adapter._draft_temp_leave_appears = lambda runner: False
        adapter._ensure_base_model = lambda: SimpleNamespace(predict_with_backoff=lambda st, th: (None, 0.0, "abstain"))
        adapter._try_liquid_cfc = lambda st, th: (None, 0.0)
        adapter._effective_time_budget_s = lambda: 1800.0
        adapter._get_target_pages = lambda: ("page_exp_main",)
        adapter.scan_visible_candidates = lambda pg, include_recovery=False: ["click:I_UI_BACK_YELLOW"]
        adapter._ensure_llm = lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called on stale page_main"))

        oas_pages = []
        def fake_oas(st, pg):
            oas_pages.append(pg)
            if pg == "page_exploration":
                return ("click:EXPLORATION_CHAPTER_SELECT", 0.96, "oas_modal_action")
            return None

        adapter._handle_task_oas_lifecycle = fake_oas

        state = SimpleNamespace(page="page_main", prev_target="I_MAIN_GOTO_EXPLORATION", last_changed=True, steps_in_page=1)
        res = adapter.predict_with_backoff(state, threshold=0.7)
        self.assertEqual(res, ("click:EXPLORATION_CHAPTER_SELECT", 0.96, "oas_modal_action"))
        self.assertEqual(oas_pages, ["page_main", "page_exploration"])
        self.assertEqual(state.page, "page_exploration")
        self.assertEqual(adapter.teacher_calls, 0)

    def test_demon_encounter_boss_hall_exit_confirms_instead_of_cancel_loop(self):
        # Regression for 2026-12-11 4d26e5a7: after DemonEncounter boss battle settled, clicking I_UI_BACK_CIRCLE
        # popped the leave-boss-hall confirmation dialog, which previously hit BATTLE_EXIT_CANCEL 10 times in a row.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "DemonEncounter"
        adapter._generic_battle_saw_settlement = True
        adapter._cr = SimpleNamespace(pending=True, steps=1, trigger_reason="battle_settled", hook_name="_queue_progress_stop")
        adapter.live = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=None)),
            _cancel_battle_exit_dialog=lambda **kw: (_ for _ in ()).throw(AssertionError("Must not cancel boss hall exit")),
        )
        adapter._recent_actions = []
        adapter._confirm_oas_page_progress = lambda *a, **kw: None
        adapter._unban_labels = lambda *a, **kw: None
        adapter._clear_device_click_history = lambda: None
        adapter._emit = lambda **kw: None
        adapter._rule_appears = lambda *names: any(n in ("I_EXIT_DIALOG_NEW", "I_UI_CONFIRM_YES") for n in names)

        res = adapter._drive_generic_courtyard_return("page_demon_encounter")
        self.assertEqual(res, ("click:I_UI_CONFIRM_YES", 0.96, "return_to_courtyard"))

    def test_mid_run_settings_overlay_over_page_main_dismisses_immediately(self):
        # Regression for 2026-12-11 fe862b91: accidental top-left tap opened the Settings overlay over page_main;
        # predict_with_backoff must dismiss via click:I_UI_BACK_RED instead of looping in teacher_abstain.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "Hunt"
        adapter.oas_repo = None
        adapter.verdict = "READY"
        adapter.config_name = "tomoe2"
        adapter.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        adapter._cr = SimpleNamespace(pending=False)
        adapter._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
        adapter._recent_actions = []
        adapter._predict_calls = 0
        adapter._inner_non_main_steps = 0
        adapter._visited_target_page = False
        adapter._target_page_steps = 0
        adapter._generic_battle_entered = False
        adapter._generic_battle_saw_settlement = False
        adapter._started_monotonic = 1e18
        adapter._commit_pending_if_verified = lambda st: None
        adapter._handle_wanted_invite_if_open = lambda: False
        adapter._confirm_oas_page_progress = lambda *a, **kw: None
        adapter._handle_battle_phase = lambda pg: None
        adapter._any_battle_or_settlement_visible = lambda: False
        adapter._rule_appears = lambda *names: False
        adapter._draft_temp_leave_appears = lambda runner: False
        adapter._settings_overlay_visible = lambda: True
        adapter._unban_labels = lambda *a, **kw: None
        adapter._clear_device_click_history = lambda: None
        adapter._effective_time_budget_s = lambda: 600.0
        adapter._get_target_pages = lambda: ("page_hunt",)

        st = SimpleNamespace(page="page_main", prev_target="I_TOWN_GOTO_HUNT", last_changed=False, steps_in_page=2)
        res = adapter.predict_with_backoff(st, threshold=0.7)
        self.assertEqual(res, ("click:I_UI_BACK_RED", 0.96, "stray_settings_overlay_dismiss"))

    def test_courtyard_return_transition_glow_waits_instead_of_abstain(self):
        # Regression for 2026-12-11 7393de07 / b7d9c3df: after clicking I_TOWN_GOTO_MAIN on page_town,
        # the signpost click-glow briefly hid I_TOWN_GOTO_MAIN on the next frame, causing
        # _drive_generic_courtyard_return to abort with abstain and lose trigger_reason='already_done'.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        adapter = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        adapter.task = "Hunt"
        adapter.oas_repo = None
        adapter.config_name = "tomoe2"
        adapter.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        adapter._cr = SimpleNamespace(pending=True, steps=3, trigger_reason="already_done", hook_name="_queue_progress_stop")
        adapter._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
        adapter._dt_all_succeeded = False
        adapter._recent_actions = []
        adapter._predict_calls = 6
        adapter._commit_pending_if_verified = lambda st: None
        adapter._handle_wanted_invite_if_open = lambda: False
        adapter._confirm_oas_page_progress = lambda *a, **kw: None
        adapter._handle_battle_phase = lambda pg: None
        adapter._rule_appears = lambda *names: False

        st = SimpleNamespace(page="page_town", prev_target="I_TOWN_GOTO_MAIN", last_changed=True, steps_in_page=1)
        res = adapter.predict_with_backoff(st, threshold=0.7)
        self.assertEqual(res, (None, 1.0, "cooldown_exhausted"))
        self.assertEqual(adapter._cr.steps, 4)

    def test_wrapped_identify_page_remaps_battle_frame_exploration_false_latch(self):
        # Regression for 2026-12-11 dc99dc4b / 6a9abff3 / e9fa17e8 / 2fa86258 / 10c5f64b:
        # frozen trace/live.py includes I_BATTLE_START inside page_exploration latch, so a single
        # battle frame where I_BATTLE_INFO blinks gets misclassified as page_exploration.
        pol, live, _, _ = _make_bound_live("RealmRaid", ["page_exploration", "page_exploration", "page_exploration"])
        visible = {"I_EXIT", "I_BATTLE_START"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        # Active combat frame -> remapped to page_battle
        self.assertEqual(live._identify_page(settled=False), "page_battle")

        # Prepare frame -> remapped to page_battle_prepare
        visible.add("I_PREPARE_HIGHLIGHT")
        self.assertEqual(live._identify_page(settled=False), "page_battle_prepare")

        # Real page_exploration with map anchor -> preserved as page_exploration
        visible.clear()
        visible.update({"I_EXIT", "I_EXPLORATION_GOTO_REALM_RAID"})
        self.assertEqual(live._identify_page(settled=False), "page_exploration")

    def test_battle_wait_ignores_single_frame_exploration_glitch_with_battle_icons(self):
        # Regression for dc99dc4b L0491-L0494: battle_wait must NOT abort to LLM on a bogus
        # page_exploration latch while I_EXIT/I_BATTLE_START are still on screen.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "RealmRaid"
        pol._ab = SimpleNamespace(in_active_fight=False)
        pol._generic_battle_entered = True
        pol._generic_battle_saw_settlement = False
        pol._recent_actions = []
        pol._post_settlement_overlay_clicks = 0
        pol._rr_exit_four_remaining = 0
        pol._rr_exit_four_reentry_pending = False

        frames = [
            {"page": "page_exploration", "rules": {"I_EXIT", "I_BATTLE_START"}},
            {"page": "page_battle_result", "rules": {"I_WIN"}},
        ]
        idx = {"n": -1}

        def _shot():
            idx["n"] = min(idx["n"] + 1, len(frames) - 1)

        def _rule(*names):
            cur = frames[idx["n"]]["rules"] if idx["n"] >= 0 else {"I_BATTLE_INFO", "I_EXIT"}
            return any(n in cur for n in names)

        runner = SimpleNamespace(screenshot=_shot, device=SimpleNamespace(_escape_attempts=0, image=None))
        pol.live = SimpleNamespace(
            runner=runner,
            stop_event=None,
            _identify_page=lambda settled=False: frames[idx["n"]]["page"],
        )
        pol._rule_appears = _rule
        pol._find_visible_rule_label = lambda names: next((f"click:{n}" for n in names if _rule(n)), None)
        pol._detect_battle_outcome = lambda r: "win" if _rule("I_WIN") else None
        pol._note_battle_settlement_outcome = lambda o: o
        pol._record_settlement_observation = lambda pg: None
        pol._pick_settlement_action = lambda pg: ("click:I_WIN", 0.96, "battle_settlement_click")
        pol._arm_battle_stuck_guard = lambda r: None
        pol._emit = lambda **kw: None
        pol._ab_fight_context_active = lambda: False

        old_poll = os.environ.get("TOMOE_BATTLE_WAIT_POLL_S")
        os.environ["TOMOE_BATTLE_WAIT_POLL_S"] = "0.01"
        try:
            res = pol._handle_battle_phase("page_battle")
        finally:
            if old_poll is None:
                os.environ.pop("TOMOE_BATTLE_WAIT_POLL_S", None)
            else:
                os.environ["TOMOE_BATTLE_WAIT_POLL_S"] = old_poll

        self.assertEqual(res, ("click:I_WIN", 0.96, "battle_settlement_click"))
        self.assertEqual(idx["n"], 1)

    def test_realm_raid_main_to_exploration_pan_waits_or_clicks_directly_without_llm(self):
        # Regression for dc99dc4b / e9fa17e8 / 2fa86258: right after clicking I_MAIN_GOTO_EXPLORATION
        # (changed=True), settle may return page_main while the camera is mid-pan and the lantern has
        # scrolled off-screen. Must short-wait or click I_EXPLORATION_GOTO_REALM_RAID directly, never LLM.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "RealmRaid"
        pol.oas_repo = None
        pol.config_name = "tomoe2"
        pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        pol._cr = SimpleNamespace(pending=False)
        pol._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
        pol._dt_all_succeeded = False
        pol._recent_actions = ["click:I_MAIN_GOTO_EXPLORATION"]
        pol._predict_calls = 1
        pol._inner_non_main_steps = 0
        pol._visited_target_page = False
        pol._target_page_steps = 0
        pol._generic_battle_entered = False
        pol._generic_battle_saw_settlement = False
        pol._started_monotonic = 1e18
        pol._rr_fire_unchanged = 0
        pol._rr_main_pan_waits = 0
        pol._commit_pending_if_verified = lambda st: None
        pol._handle_wanted_invite_if_open = lambda: False
        pol._confirm_oas_page_progress = lambda *a, **kw: None
        pol._handle_battle_phase = lambda pg: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._draft_temp_leave_appears = lambda runner: False
        pol._settings_overlay_visible = lambda: False
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._effective_time_budget_s = lambda: 600.0
        pol._get_target_pages = lambda: ("page_realm_raid",)
        pol._handle_task_oas_lifecycle = lambda st, pg: None

        visible = set()
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        st = SimpleNamespace(page="page_main", prev_target="I_MAIN_GOTO_EXPLORATION", last_changed=True, steps_in_page=1)
        # 1) Mid-pan: neither lantern nor realm-raid icon visible yet -> wait cleanly, no LLM
        res1 = pol.predict_with_backoff(st, threshold=0.7)
        self.assertEqual(res1, (None, 1.0, "cooldown_exhausted"))
        self.assertEqual(pol._rr_main_pan_waits, 1)

        # 2) Exploration map already rendered under stale page_main -> click I_EXPLORATION_GOTO_REALM_RAID directly
        visible.add("I_EXPLORATION_GOTO_REALM_RAID")
        res2 = pol.predict_with_backoff(st, threshold=0.7)
        self.assertEqual(res2, ("click:I_EXPLORATION_GOTO_REALM_RAID", 0.96, "oas_modal_action"))
        self.assertEqual(pol._rr_main_pan_waits, 0)

    def test_battle_prepare_auto_start_falls_through_to_battle_wait_without_llm(self):
        # Regression for 2026-12-12 e8528cfe L0025-L0026: when page_battle_prepare auto-starts
        # into combat (no I_PREPARE_HIGHLIGHT, only I_EXIT/I_BATTLE_START/I_BATTLE_INFO),
        # _handle_battle_phase must transition to battle_wait/settlement instead of returning None to LLM.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "RealmRaid"
        pol._ab = SimpleNamespace(in_active_fight=False)
        pol._generic_battle_entered = False
        pol._generic_battle_saw_settlement = False
        pol._recent_actions = []
        pol._post_settlement_overlay_clicks = 0
        pol._rr_exit_four_remaining = 0
        pol._rr_exit_four_reentry_pending = False

        # Frame 0 (first poll in prepare): I_BATTLE_INFO already appeared -> breaks out of prepare wait
        # Frame 1 (first poll in battle_wait): I_WIN -> settles deterministically
        frames = [
            {"page": "page_battle", "rules": {"I_EXIT", "I_BATTLE_START", "I_BATTLE_INFO"}},
            {"page": "page_battle_result", "rules": {"I_WIN"}},
        ]
        idx = {"n": -1}

        def _shot():
            idx["n"] = min(idx["n"] + 1, len(frames) - 1)

        def _rule(*names):
            cur = frames[idx["n"]]["rules"] if idx["n"] >= 0 else {"I_EXIT", "I_BATTLE_START"}
            return any(n in cur for n in names)

        runner = SimpleNamespace(screenshot=_shot, device=SimpleNamespace(_escape_attempts=0, image=None))
        pol.live = SimpleNamespace(
            runner=runner,
            stop_event=None,
            _identify_page=lambda settled=False: frames[idx["n"]]["page"],
        )
        pol._rule_appears = _rule
        pol._find_visible_rule_label = lambda names: next((f"click:{n}" for n in names if _rule(n)), None)
        pol._detect_battle_outcome = lambda r: "win" if _rule("I_WIN") else None
        pol._note_battle_settlement_outcome = lambda o: o
        pol._record_settlement_observation = lambda pg: None
        pol._pick_settlement_action = lambda pg: ("click:I_WIN", 0.96, "battle_settlement_click")
        pol._arm_battle_stuck_guard = lambda r: None
        pol._emit = lambda **kw: None
        pol._ab_fight_context_active = lambda: False

        old_poll = os.environ.get("TOMOE_BATTLE_WAIT_POLL_S")
        os.environ["TOMOE_BATTLE_WAIT_POLL_S"] = "0.01"
        try:
            with patch("server.teacher_student.time.sleep", lambda s: None):
                res = pol._handle_battle_phase("page_battle_prepare")
        finally:
            if old_poll is None:
                os.environ.pop("TOMOE_BATTLE_WAIT_POLL_S", None)
            else:
                os.environ["TOMOE_BATTLE_WAIT_POLL_S"] = old_poll

        self.assertEqual(res, ("click:I_WIN", 0.96, "battle_settlement_click"))
        self.assertTrue(pol._generic_battle_entered)

    def test_delegation_deterministic_entry_navigation_skips_llm(self):
        # Regression for 2026-12-12 a3a76dda: Delegation burned 3 LLM calls (~120s) just to click
        # I_MAIN_GOTO_EXPLORATION and I_EXPLORATION_GOTO_DELEGATION.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "Delegation"
        pol.oas_repo = None
        pol.config_name = "tomoe2"
        pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        pol._recent_actions = []
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False

        visible = {"I_MAIN_GOTO_EXPLORATION"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        st_main = SimpleNamespace(page="page_main", last_changed=None)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_main, "page_main"),
            ("click:I_MAIN_GOTO_EXPLORATION", 0.96, "oas_modal_action"),
        )

        visible.clear()
        visible.add("I_EXPLORATION_GOTO_DELEGATION")
        st_exp = SimpleNamespace(page="page_exploration", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_exp, "page_exploration"),
            ("click:I_EXPLORATION_GOTO_DELEGATION", 0.96, "oas_modal_action"),
        )

    def test_universal_main_nav_pan_waits_without_llm_across_tasks(self):
        # Regression for 2026-12-12 540c5e44 (Exploration 4x loop = 251s) / 510a1078 (RyouToppa 129s)
        # / f63650c6 (WantedQuests): after clicking I_MAIN_GOTO_EXPLORATION (changed=True), settle
        # may still return page_main while the camera pans and the lantern has scrolled away.
        # Must short-wait cleanly instead of invoking LLM or misclicking I_UI_BACK_YELLOW.
        from types import SimpleNamespace
        from unittest.mock import patch
        from server.teacher_student import HybridTeacherPolicy

        for task_name in ("Exploration", "RyouToppa", "WantedQuests"):
            pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
            pol.task = task_name
            pol.oas_repo = None
            pol.config_name = "tomoe2"
            pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
            pol._cr = SimpleNamespace(pending=False)
            pol._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
            pol._dt_all_succeeded = False
            pol._recent_actions = ["click:I_MAIN_GOTO_EXPLORATION"]
            pol._predict_calls = 1
            pol._inner_non_main_steps = 0
            pol._visited_target_page = False
            pol._target_page_steps = 0
            pol._generic_battle_entered = False
            pol._generic_battle_saw_settlement = False
            pol._started_monotonic = 1e18
            pol._main_nav_pan_waits = 0
            pol._commit_pending_if_verified = lambda st: None
            pol._handle_wanted_invite_if_open = lambda: False
            pol._confirm_oas_page_progress = lambda *a, **kw: None
            pol._handle_battle_phase = lambda pg: None
            pol._any_battle_or_settlement_visible = lambda: False
            pol._draft_temp_leave_appears = lambda runner: False
            pol._settings_overlay_visible = lambda: False
            pol._handle_task_oas_lifecycle = lambda st, pg: None
            pol._rule_appears = lambda *names: False
            pol._effective_time_budget_s = lambda: 600.0
            pol._get_target_pages = lambda: ("page_exploration",)
            pol._ensure_base_model = lambda: (_ for _ in ()).throw(AssertionError("LLM/model must not run mid-pan"))

            st = SimpleNamespace(page="page_main", prev_target="I_MAIN_GOTO_EXPLORATION", last_changed=True, steps_in_page=1)
            with patch("server.teacher_student.time.sleep", lambda s: None):
                res = pol.predict_with_backoff(st, threshold=0.7)
            self.assertEqual(res, (None, 1.0, "cooldown_exhausted"), msg=task_name)
            self.assertEqual(pol._main_nav_pan_waits, 1, msg=task_name)

    def test_fresh_scan_stale_none_page_refreshes_and_runs_lifecycle_without_llm(self):
        # Regression for 2026-12-12 540c5e44 L060: after clicking I_E_EXPLORATION_CLICK, settle
        # returned page=None during chapter load, then scan_visible_candidates took a fresh frame
        # where page_exp_main was already visible. Must refresh page and run OAS lifecycle without LLM.
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "Exploration"
        pol.verdict = "NEEDS_WORK"
        pol.oas_repo = None
        pol.config_name = "tomoe2"
        pol.live = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=None)),
            _identify_page=lambda settled=False: "page_exp_main",
        )
        pol._cr = SimpleNamespace(pending=False)
        pol._ab = SimpleNamespace(entered_area_boss=False, in_active_fight=False)
        pol._dt_all_succeeded = False
        pol._recent_actions = ["click:I_E_EXPLORATION_CLICK"]
        pol._predict_calls = 4
        pol._inner_non_main_steps = 2
        pol._visited_target_page = True
        pol._target_page_steps = 1
        pol._generic_battle_entered = False
        pol._generic_battle_saw_settlement = False
        pol._started_monotonic = 1e18
        pol._main_nav_pan_waits = 0
        pol._page_action_counts = {}
        pol._commit_pending_if_verified = lambda st: None
        pol._handle_wanted_invite_if_open = lambda: False
        pol._confirm_oas_page_progress = lambda *a, **kw: None
        pol._handle_battle_phase = lambda pg: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._draft_temp_leave_appears = lambda runner: False
        pol._settings_overlay_visible = lambda: False
        pol._rule_appears = lambda *names: False
        pol._effective_time_budget_s = lambda: 600.0
        pol._get_target_pages = lambda: ("page_exp_main",)
        pol._try_liquid_cfc = lambda st, th: (None, 0.0)
        pol._ensure_base_model = lambda: SimpleNamespace(predict_with_backoff=lambda st, th: (None, 0.0, "abstain"))
        pol.scan_visible_candidates = lambda pg, include_recovery=False: ["click:I_NORMAL_BATTLE_BUTTON"]
        pol._ensure_llm = lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called"))

        seen_pages = []
        def _fake_oas(st, pg):
            seen_pages.append(pg)
            if pg == "page_exp_main":
                return ("click:I_NORMAL_BATTLE_BUTTON", 0.96, "oas_modal_action")
            return None
        pol._handle_task_oas_lifecycle = _fake_oas

        st = SimpleNamespace(page=None, prev_target="I_E_EXPLORATION_CLICK", last_changed=True, steps_in_page=0)
        res = pol.predict_with_backoff(st, threshold=0.7)
        self.assertEqual(res, ("click:I_NORMAL_BATTLE_BUTTON", 0.96, "oas_modal_action"))
        self.assertEqual(seen_pages, [None, "page_exp_main"])
        self.assertEqual(st.page, "page_exp_main")

    def test_wanted_invite_inert_ensure_cancels_modal_immediately(self):
        # Regression for 2026-12-12 eb356906: clicking I_WQ_INVITE_ENSURE reset _wq_invite_modal_steps=0
        # without checking if ensure was inert (changed=False), looping ensure 3x until click-banned
        # and then stalling for 3.5m in C_SPECIAL_MAIN.
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "WantedQuests"
        pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        pol._generic_battle_saw_settlement = False
        pol._run_max_actions = 120
        pol._predict_calls = 15
        pol._wq_current_route_type = None
        pol._wq_invited_slots = set()
        pol._wq_invite_active_slot = 1
        pol._wq_invite_modal_picks = 5
        pol._wq_invite_modal_steps = 6
        pol._wq_invite_ensure_fails = 0
        pol._wq_invite_tried_diff_svr = False
        pol._wq_invite_clicked_boxes = set()
        pol._recent_actions = []
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        emitted = []
        pol._emit = lambda **kw: emitted.append(kw)
        pol._rule_appears = lambda *names: False
        pol._wq_get_invite_config = lambda r: (True, "")
        pol._wq_analyze_invite_modal = lambda r: {
            "is_open": True,
            "tpl_ensure": True,
            "tpl_cancel": True,
            "ensure_box": None,
            "cancel_box": None,
            "selected": False,
            "friend_items": [],
            "diff_svr_box": None,
        }

        # Step 1: picks=5 -> clicks I_WQ_INVITE_ENSURE once (does NOT reset _wq_invite_modal_steps to 0)
        st1 = SimpleNamespace(page="page_wanted", prev_target="C_WQ_INVITE_FRIEND", last_changed=False, steps_in_page=6)
        res1 = pol._handle_task_oas_lifecycle(st1, "page_wanted")
        self.assertEqual(res1, ("click:I_WQ_INVITE_ENSURE", 0.96, "oas_modal_action"))
        self.assertGreater(pol._wq_invite_modal_steps, 0)

        # Step 2: modal still open after ensure with last_changed=False -> must immediately cancel!
        st2 = SimpleNamespace(page="page_wanted", prev_target="I_WQ_INVITE_ENSURE", last_changed=False, steps_in_page=7)
        res2 = pol._handle_task_oas_lifecycle(st2, "page_wanted")
        self.assertEqual(res2, ("click:I_WQ_INVITE_CANCEL", 0.96, "oas_modal_action"))
        self.assertTrue(any(e.get("type") == "wanted_invite_cancel" and e.get("mode") == "ensure_inert" for e in emitted))

    def test_area_boss_share_page_exits_deterministically(self):
        # Regression for 2026-12-13 5876bb2e: AreaBoss abstained 8x on page_area_boss_share.
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "AreaBoss"
        runner = SimpleNamespace(device=SimpleNamespace(image=None))
        pol.live = SimpleNamespace(runner=runner)
        pol._ab = SimpleNamespace(target_bosses=1, entered_area_boss=True, in_active_fight=False)
        pol._recent_actions = []
        pol._ab_read_boss_config = lambda: (1, False)
        pol._ab_sync_prev_action = lambda st, pg: None
        pol._rule_appears = lambda *names: False
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None

        st = SimpleNamespace(page="page_area_boss_share", prev_target=None, last_changed=True, steps_in_page=1)
        res = pol._handle_area_boss_lifecycle(st, "page_area_boss_share")
        self.assertEqual(res, ("click:AREA_SHARE_RETURN_ONCE", 0.96, "area_boss_leave_share"))
        self.assertTrue(hasattr(runner, "AREA_SHARE_RETURN_ONCE"))

    def test_kekkai_utilize_budget_reserve_returns_to_courtyard_early(self):
        # Regression for 2026-12-13 2262021e (7/7 KekkaiUtilize budget_exhausted in friend realm):
        # when remaining action budget <= 6 on non-main page, must latch courtyard return immediately.
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "KekkaiUtilize"
        pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        pol._run_max_actions = 48
        pol._predict_calls = 43  # 5 remaining <= 6
        pol._generic_battle_saw_settlement = False
        pol._recent_actions = []
        latched = []
        pol._latch_generic_courtyard_return = lambda pg, rsn, **kw: latched.append((pg, rsn))
        pol._drive_generic_courtyard_return = lambda pg, **kw: ("click:I_UI_BACK_BLUE", 0.96, "return_to_courtyard")
        pol._rule_appears = lambda *names: False
        pol._any_battle_or_settlement_visible = lambda: False

        st = SimpleNamespace(page="page_guild_realm_growth", prev_target=None, last_changed=True, steps_in_page=1)
        res = pol._handle_task_oas_lifecycle(st, "page_guild_realm_growth")
        self.assertEqual(res, ("click:I_UI_BACK_BLUE", 0.96, "return_to_courtyard"))
        self.assertEqual(latched, [("page_guild_realm_growth", "kekkai_budget_return")])

    def test_exploration_stranded_on_page_guild_exits_deterministically(self):
        # Regression for 2026-12-13 f36a7b82: Exploration started on page_guild and burned 2 LLM calls (85s).
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "Exploration"
        pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None), config=None))
        pol._generic_battle_saw_settlement = False
        pol._exp_battles_settled = 0
        pol._exp_chapter_unavailable = False
        pol._started_monotonic = 1e18
        pol._run_max_actions = 200
        pol._predict_calls = 1
        pol._recent_actions = []
        pol._exp_target_chapter = lambda r: (28, "第二十八章")
        pol._exp_limits = lambda r: (100, 1800.0)
        pol._effective_time_budget_s = lambda: 1800.0
        pol._any_battle_or_settlement_visible = lambda: False
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._rule_appears = lambda *names: any(n == "I_UI_BACK_YELLOW" for n in names)

        st = SimpleNamespace(page="page_guild", prev_target=None, last_changed=None, steps_in_page=0)
        res = pol._handle_task_oas_lifecycle(st, "page_guild")
        self.assertEqual(res, ("click:I_UI_BACK_YELLOW", 0.96, "oas_modal_action"))

    def test_hunt_nightmare_none_page_challenge_and_battle_team_fire(self):
        # Regression for 2026-12-13 4fac920e: Hunt burned 43s LLM on page=None for I_NW_CHALLAGE
        # and 18s LLM on page_battle_team for I_FIRE.
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "Hunt"
        pol.live = SimpleNamespace(runner=SimpleNamespace(device=SimpleNamespace(image=None)))
        pol._generic_battle_saw_settlement = False
        pol._recent_actions = []
        pol._is_hunt_open_window = lambda: True
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None

        visible = {"I_NW_CHALLAGE"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)
        st1 = SimpleNamespace(page=None, prev_target="I_NW", last_changed=True, steps_in_page=1)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st1, None),
            ("click:I_NW_CHALLAGE", 0.96, "oas_modal_action"),
        )

        visible.clear()
        visible.add("I_FIRE")
        st2 = SimpleNamespace(page="page_battle_team", prev_target="C_NW_START_CONFIRM", last_changed=True, steps_in_page=1)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st2, "page_battle_team"),
            ("click:I_FIRE", 0.96, "oas_modal_action"),
        )

    def test_auto_enter_courtyard_skips_when_rule_latch_detects_ingame_subpage(self):
        # Regression for 2026-12-13 dbe26904 / 5c059e07: when game was NOT freshly launched and sits
        # on page_guild_realm_growth (get_current_page()==None), _auto_enter_courtyard_if_login must
        # NOT mistake it for the login screen and stall for 90s.
        import threading
        from types import SimpleNamespace
        from tools.model_run_worker import _auto_enter_courtyard_if_login

        sink_events = []
        runner = SimpleNamespace(
            device=SimpleNamespace(image=None),
            config=SimpleNamespace(restart=SimpleNamespace()),
            screenshot=lambda: None,
            get_current_page=lambda: None,
            appear=lambda r: False,
        )
        inst = SimpleNamespace(runner=runner, _rule_page_latch=lambda: "page_guild_realm_growth")
        args = SimpleNamespace(preflight_only=False)
        _auto_enter_courtyard_if_login(inst, args, threading.Event(), sink_events.append, game_launched=False)
        self.assertEqual(sink_events, [])

    def test_goryou_realm_multi_battle_continues_past_first_settlement_and_respects_limits(self):
        # Regression for 2026-12-13 406f2ee0 / 2fc720f6:
        # GoryouRealm configured with limit_count=300 exited after 1 battle with battle_settled.
        # Verify:
        # 1) Exits stray page_act_list deterministically without LLM;
        # 2) Continues past battle #1 instead of latching battle_settled;
        # 3) Stops with goryou_limit_reached once battles_fought == limit_count;
        # 4) Stops with goryou_tickets_exhausted after 3 inert I_GR_FIRE clicks (ignoring frozen _backrow_progress_stop);
        # 5) _resolve_goryou_action_budget scales budget for limit_count=300.
        import time
        from types import SimpleNamespace
        from tools.model_run_worker import _resolve_goryou_action_budget

        def _make_gr(limit_count=3, limit_time="00:30:00", lock_team=True):
            cfg = SimpleNamespace(
                goryou_realm=SimpleNamespace(
                    goryou_config=SimpleNamespace(
                        limit_count=limit_count,
                        limit_time=limit_time,
                        goryou_class="暗黑豹",
                    ),
                    general_battle_config=SimpleNamespace(lock_team_enable=lock_team),
                )
            )
            runner = SimpleNamespace(
                config=cfg,
                device=SimpleNamespace(image=None),
                C_GR_C_3=SimpleNamespace(name="C_GR_C_3"),
                C_GR_LEVEL_3=SimpleNamespace(name="C_GR_LEVEL_3"),
            )
            live = SimpleNamespace(runner=runner, stats={}, _backrow_account_blocked=False)
            pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
            pol.task = "GoryouRealm"
            pol.live = live
            pol.oas_repo = Path(".")
            pol.time_budget_s = 270.0
            pol._time_budget_explicit = False
            pol._started_monotonic = time.monotonic()
            pol._run_max_actions = 1830
            pol._predict_calls = 5
            pol._recent_actions = []
            pol._emitted = []
            pol._emit = lambda **kw: pol._emitted.append(kw)
            pol._unban_labels = lambda *a, **kw: None
            pol._clear_device_click_history = lambda: None
            pol._reset_device_stuck_timer = lambda: None
            pol._any_battle_or_settlement_visible = lambda: False
            pol._generic_battle_entered = False
            pol._generic_battle_saw_settlement = False
            pol._post_settlement_overlay_clicks = 0
            pol._cr = SimpleNamespace(
                pending=False,
                completed_emitted=False,
                trigger_reason=None,
                trigger_hook=None,
                steps=0,
                max_steps=8,
            )
            pol._gr_lifecycle_complete = False
            pol._gr_battles_fought = 0
            pol._gr_battles_won = 0
            pol._gr_battles_settled = 0
            pol._gr_fire_clicked = False
            pol._gr_fire_clicked_at = 0.0
            pol._gr_fire_wait_polls = 0
            pol._gr_fire_inert_retries = 0
            pol._gr_battle_entered_for_round = False
            pol._gr_last_outcome = None
            pol._gr_lock_clicks = 0
            pol._gr_enter_boss_tries = 0
            pol._gr_hit_configured_time_limit = False
            pol._gr_ticket_modal_seen = False
            pol._oas_task_cfg = lambda: cfg.goryou_realm
            pol._drive_generic_courtyard_return = lambda p, last_changed=None: ("click:I_UI_BACK_YELLOW", 0.96, "return_to_courtyard")
            return pol, live, cfg

        # 1) Stray page_act_list exits deterministically
        pol, live, cfg = _make_gr(limit_count=3)
        visible = {"I_UI_BACK_YELLOW"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)
        st_stray = SimpleNamespace(page="page_act_list", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_stray, "page_act_list"),
            ("click:I_UI_BACK_YELLOW", 0.96, "oas_modal_action"),
        )

        # 2) Battle #1 settles -> _intercept_progress_stop does NOT stop, lifecycle clicks I_GR_FIRE again
        visible = {"I_GR_FIRE", "I_GR_LOCK"}
        st_gr = SimpleNamespace(page="page_goryou_realm", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_gr, "page_goryou_realm"),
            ("click:I_GR_FIRE", 0.96, "oas_modal_action"),
        )
        # Simulate battle #1 completing
        pol._generic_battle_entered = True
        pol._generic_battle_saw_settlement = True
        pol._gr_battle_entered_for_round = True
        pol._gr_last_outcome = "win"
        self.assertIsNone(pol._intercept_progress_stop("_queue_progress_stop", lambda _p: None, "page_goryou_realm"))
        self.assertFalse(pol._cr.pending)
        # Next step in lifecycle settles round 1 and fires round 2!
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_gr, "page_goryou_realm"),
            ("click:I_GR_FIRE", 0.96, "oas_modal_action"),
        )
        self.assertEqual(pol._gr_battles_fought, 1)
        self.assertEqual(pol._gr_battles_settled, 1)

        # 3) Reaching limit_count=3 returns to courtyard with goryou_limit_reached
        pol._gr_battles_fought = 2
        pol._gr_battles_settled = 2
        pol._generic_battle_saw_settlement = True
        pol._gr_battle_entered_for_round = True
        act_done = pol._handle_task_oas_lifecycle(st_gr, "page_goryou_realm")
        self.assertEqual(act_done, ("click:I_UI_BACK_YELLOW", 0.96, "return_to_courtyard"))
        self.assertEqual(pol._gr_battles_fought, 3)
        self.assertEqual(pol._cr.trigger_reason, "goryou_limit_reached")
        self.assertTrue(pol._gr_lifecycle_complete)

        # 4) Frozen _backrow_progress_stop is blocked until 3 inert I_GR_FIRE retries exhaust tickets
        pol2, live2, _ = _make_gr(limit_count=300)
        visible2 = {"I_GR_FIRE", "I_GR_LOCK"}
        pol2._rule_appears = lambda *names: any(n in visible2 for n in names)
        self.assertIsNone(pol2._intercept_progress_stop("_backrow_progress_stop", lambda _p: "account_blocked", "page_goryou_realm"))
        st_inert = SimpleNamespace(page="page_goryou_realm", last_changed=False)
        for _ in range(4):
            act = pol2._handle_task_oas_lifecycle(st_inert, "page_goryou_realm")
            self.assertEqual(act, ("click:I_GR_FIRE", 0.96, "oas_modal_action"))
        # 5th inert poll exceeds 3 retries -> tickets exhausted
        act_end = pol2._handle_task_oas_lifecycle(st_inert, "page_goryou_realm")
        self.assertEqual(act_end, ("click:I_UI_BACK_YELLOW", 0.96, "return_to_courtyard"))
        self.assertEqual(pol2._cr.trigger_reason, "goryou_tickets_exhausted")

        # 5) Effective time budget & worker action budget scale with limit_count=300 / limit_time=00:30:00
        self.assertGreaterEqual(pol2._effective_time_budget_s(), 1860.0)
        inst = SimpleNamespace(runner=SimpleNamespace(config=SimpleNamespace(
            goryou_realm=SimpleNamespace(goryou_config=SimpleNamespace(limit_count=300))
        )))
        args = SimpleNamespace(oas=".", config="tomoe2")
        self.assertEqual(_resolve_goryou_action_budget(inst, args, 20), 1830)

    def test_find_orphan_model_workers_only_targets_dead_server_children(self):
        from server.loop_control import find_orphan_model_workers

        procs = {
            # New live run_server.py pair
            57040: (24684, "pythonw.exe -B F:/tomoe-ai/run_server.py --port 22271"),
            34748: (57040, "pythonw.exe -B F:/tomoe-ai/run_server.py --port 22271"),
            # Live worker owned by new run_server.py (must NOT be flagged)
            9001: (34748, "python.exe tools/model_run_worker.py --config tomoe2 --stop F:/runs/live/STOP"),
            9002: (9001, "python.exe tools/model_run_worker.py --config tomoe2 --stop F:/runs/live/STOP"),
            # Orphaned worker pair from dead previous run_server.py (ppid=37068 dead -> MUST be flagged)
            18612: (37068, "python.exe tools/model_run_worker.py --config tomoe2 --stop F:/runs/old/STOP"),
            61248: (18612, "python.exe tools/model_run_worker.py --config tomoe2 --stop F:/runs/old/STOP"),
            # Unrelated processes (must NEVER be flagged)
            37696: (15188, "pythonw.exe -m e2e_policy.flywheel --device cuda"),
            7777: (1000, "python.exe -m chess_pro.runner --config tomoe1"),
        }
        orphans = find_orphan_model_workers(procs)
        self.assertEqual({o["pid"] for o in orphans}, {18612, 61248})
        self.assertTrue(all(o["stop_path"] == "F:/runs/old/STOP" for o in orphans))

    def test_kekkai_utilize_clicks_i_u_confirm_small_and_returns_hung(self):
        # Regression for 2026-12-14 7d397136 / c476263b:
        # After clicking C_SHIKIGAMI_LEFT_1 inside a friend's realm, the foster confirmation modal
        # shows I_U_CONFIRM_SMALL while I_U_ADD_1 remains visible in the background. Must click
        # I_U_CONFIRM_SMALL (not re-click C_SHIKIGAMI_LEFT_2) and then return to courtyard with 'hung'.
        from types import SimpleNamespace

        runner = SimpleNamespace(
            device=SimpleNamespace(image=None),
            C_SHIKIGAMI_LEFT_1=SimpleNamespace(name="C_SHIKIGAMI_LEFT_1"),
            C_SHIKIGAMI_LEFT_2=SimpleNamespace(name="C_SHIKIGAMI_LEFT_2"),
        )
        live = SimpleNamespace(runner=runner, stats={}, _ku_enter_click=1, _ku_confirm_click=0, _ku_place_add=0)
        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "KekkaiUtilize"
        pol.oas_repo = None
        pol.live = live
        pol._recent_actions = []
        pol._emitted = []
        pol._emit = lambda **kw: pol._emitted.append(kw)
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._ku_shiki_clicked = False
        pol._ku_placed_verified = False
        pol._ku_modal_shiki_tries = 0
        pol._ku_utilize_retries = 0
        pol._ku_tab_switched = False
        pol._ku_best_choice = None
        pol._ku_failed_choices = set()
        pol._run_max_actions = 48
        pol._predict_calls = 10
        pol._cr = SimpleNamespace(pending=False, completed_emitted=False, trigger_reason=None, trigger_hook=None, steps=0, max_steps=8)
        pol._drive_generic_courtyard_return = lambda p, last_changed=None: ("click:I_UI_BACK_BLUE", 0.96, "return_to_courtyard")

        visible = {"I_U_ADD_1"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)
        st = SimpleNamespace(page="page_guild_realm_growth", last_changed=True)

        # Step 1: click shikigami
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st, "page_guild_realm_growth"),
            ("click:C_SHIKIGAMI_LEFT_1", 0.96, "oas_modal_action"),
        )
        # Step 2: confirmation modal opens with I_U_CONFIRM_SMALL while I_U_ADD_1 still visible behind it
        visible.add("I_U_CONFIRM_SMALL")
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st, "page_guild_realm_growth"),
            ("click:I_U_CONFIRM_SMALL", 0.96, "oas_modal_action"),
        )
        self.assertTrue(pol._ku_placed_verified)
        self.assertEqual(live._ku_confirm_click, 1)

        # Step 3: modal closes -> immediately return to courtyard with 'hung' even if a second slot still shows I_U_ADD_2
        visible.clear()
        visible.add("I_U_ADD_2")
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st, "page_guild_realm_growth"),
            ("click:I_UI_BACK_BLUE", 0.96, "return_to_courtyard"),
        )
        self.assertEqual(pol._cr.trigger_reason, "hung")
        self.assertEqual(live.stats.get("ku_hung"), 1)

    def test_ryou_toppa_tab_switch_retries_once_with_fresh_control_then_exits_cleanly(self):
        # Regression for 2026-12-14 e1985caa:
        # First I_RYOU_TOPPA tap during panel fade-in returned unchanged, causing 9 consecutive
        # CLICK_BLOCKED:ClickResponseUnchanged -> CIRCUIT_BREAKER. Must retry once via a fresh
        # RuleClick (C_RYOU_TOPPA_TAB_RETRY) and if still stuck on page_realm_raid, return cleanly.
        from types import SimpleNamespace

        runner = SimpleNamespace(
            device=SimpleNamespace(image=None),
            I_RYOU_TOPPA=SimpleNamespace(roi_front=(1191, 352, 78, 116)),
        )
        live = SimpleNamespace(runner=runner, stats={})
        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "RyouToppa"
        pol.live = live
        pol._recent_actions = []
        pol._emitted = []
        pol._emit = lambda **kw: pol._emitted.append(kw)
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._rt_tab_clicks = 0
        pol._rt_lifecycle_complete = False
        pol._cr = SimpleNamespace(pending=False, completed_emitted=False, trigger_reason=None, trigger_hook=None, steps=0, max_steps=8)
        pol._drive_generic_courtyard_return = lambda p, last_changed=None: ("click:I_UI_BACK_RED", 0.96, "return_to_courtyard")

        visible = {"I_RYOU_TOPPA", "I_REAL_RAID_REFRESH"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)
        st = SimpleNamespace(page="page_realm_raid", last_changed=False)

        self.assertEqual(
            pol._handle_task_oas_lifecycle(st, "page_realm_raid"),
            ("click:I_RYOU_TOPPA", 0.96, "oas_modal_action"),
        )
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st, "page_realm_raid"),
            ("click:C_RYOU_TOPPA_TAB_RETRY", 0.96, "oas_modal_action"),
        )
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st, "page_realm_raid"),
            ("click:I_UI_BACK_RED", 0.96, "return_to_courtyard"),
        )
        self.assertEqual(pol._cr.trigger_reason, "ryou_tab_unavailable")
        self.assertTrue(pol._rt_lifecycle_complete)

    def test_kekkai_utilize_auto_fill_before_foster_and_harvest_on_return(self):
        # Regression for 2026-12-14 user report: KekkaiUtilize with auto_fill=True must:
        # 1) Enter own page_guild_realm_growth first (only harvesting utilize_exp beforehand),
        # 2) Yield hard:KU_ADD and premature hung stop while I_AUTO_FILL is visible on own growth,
        # 3) Click I_AUTO_FILL until I_REMOVE_ALL appears, never clicking it in friend's realm,
        # 4) Harvest deferred card_exp/ap_box/exp_jug when returning through own page_guild_realm.
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            kekkai_utilize=SimpleNamespace(
                utilize_config=SimpleNamespace(auto_fill=True),
            ),
        )
        runner = SimpleNamespace(
            device=SimpleNamespace(image=None),
            config=cfg,
            O_R_SHIKIGAMI=SimpleNamespace(name="R_SHIKIGAMI"),
            I_UI_BACK_YELLOW=SimpleNamespace(name="I_UI_BACK_YELLOW"),
        )
        live = SimpleNamespace(
            runner=runner,
            stats={},
            _ku_enter_click=0,
            _ku_confirm_click=0,
            _ku_place_add=0,
            _ku_foster_timer_visible=lambda: True,
        )
        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "KekkaiUtilize"
        pol.oas_repo = None
        pol.live = live
        pol._recent_actions = []
        pol._emitted = []
        pol._emit = lambda **kw: pol._emitted.append(kw)
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._ku_shiki_clicked = False
        pol._ku_placed_verified = False
        pol._ku_modal_shiki_tries = 0
        pol._ku_utilize_retries = 0
        pol._ku_tab_switched = False
        pol._ku_best_choice = None
        pol._ku_failed_choices = set()
        pol._kekkai_realm_harvest_done = False
        pol._kekkai_utilize_exp_done = False
        pol._kekkai_card_exp_done = False
        pol._kekkai_ap_box_done = False
        pol._kekkai_exp_jug_done = False
        pol._kekkai_auto_fill_done = False
        pol._kekkai_auto_fill_clicks = 0
        pol._kekkai_growth_enter_tries = 0
        pol._ka_post_harvest_autofill_done = False
        pol._run_max_actions = 48
        pol._predict_calls = 4
        pol._cr = SimpleNamespace(pending=False, completed_emitted=False, trigger_reason=None, trigger_hook=None, steps=0, max_steps=8)
        pol._confirm_oas_page_progress = lambda *a, **kw: None
        pol._draft_temp_leave_appears = lambda r: False
        pol._duel_passive_prompt_ignore_action = lambda r, p: None

        harvest_calls = []

        def _fake_harvest(*, only_utilize_exp=False):
            harvest_calls.append(bool(only_utilize_exp))
            if only_utilize_exp:
                pol._kekkai_utilize_exp_done = True
                return {"utilize_exp": True, "card_exp": False}
            pol._kekkai_realm_harvest_done = True
            return {"utilize_exp": False, "card_exp": True, "exp_jug_status": "extracted"}

        pol._kekkai_collect_realm_rewards = _fake_harvest

        visible = {"I_REALM_SHIN"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        # Step 1: on page_guild_realm -> only harvest utilize_exp, defer card_exp/exp_jug, enter growth
        st_realm = SimpleNamespace(page="page_guild_realm", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_realm, "page_guild_realm"),
            ("click:O_R_SHIKIGAMI", 0.96, "oas_modal_action"),
        )
        self.assertEqual(harvest_calls, [True])
        self.assertFalse(pol._kekkai_realm_harvest_done)

        # Step 2: on own page_guild_realm_growth with I_AUTO_FILL + existing foster timer -> MUST yield & click I_AUTO_FILL!
        visible = {"I_AUTO_FILL"}
        self.assertTrue(pol._kekkai_should_yield_for_auto_fill("page_guild_realm_growth"))
        st_growth = SimpleNamespace(page="page_guild_realm_growth", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_growth, "page_guild_realm_growth"),
            ("click:I_AUTO_FILL", 0.96, "oas_modal_action"),
        )
        self.assertEqual(live.stats.get("kekkai_auto_fill_clicks"), 1)

        # Guard: NEVER auto_fill inside friend realm even if I_AUTO_FILL flag were somehow matched
        visible = {"I_AUTO_FILL", "I_CHECK_FRIEND_REALM_3"}
        self.assertFalse(pol._kekkai_should_yield_for_auto_fill("page_guild_realm_growth"))

        # Step 3: back to own growth where I_REMOVE_ALL now appears -> marks done and latches hung courtyard return
        visible = {"I_REMOVE_ALL", "I_UI_BACK_BLUE"}
        self.assertFalse(pol._kekkai_should_yield_for_auto_fill("page_guild_realm_growth"))
        pol._drive_generic_courtyard_return = HybridTeacherPolicy._drive_generic_courtyard_return.__get__(pol, HybridTeacherPolicy)
        pol._oas_nav_action_for_courtyard = lambda p: ("click:I_UI_BACK_BLUE" if p == "page_guild_realm_growth" else "click:I_UI_BACK_YELLOW")
        res = pol._handle_task_oas_lifecycle(st_growth, "page_guild_realm_growth")
        self.assertTrue(pol._kekkai_auto_fill_done)
        self.assertEqual(pol._cr.trigger_reason, "hung")
        self.assertEqual(res, ("click:I_UI_BACK_BLUE", 0.96, "return_to_courtyard"))

        # Step 4: returning through own page_guild_realm triggers full deferred harvest (card_exp + ap_box + exp_jug)!
        visible = {"I_REALM_SHIN", "I_UI_BACK_YELLOW"}
        ret_realm = pol._drive_generic_courtyard_return("page_guild_realm", last_changed=True)
        self.assertEqual(harvest_calls, [True, False])
        self.assertTrue(pol._kekkai_realm_harvest_done)
        self.assertEqual(ret_realm, ("click:I_UI_BACK_YELLOW", 0.96, "return_to_courtyard"))

    def test_kekkai_activation_auto_fill_before_and_after_card_harvest(self):
        # KekkaiActivation with auto_fill=True, exchange_before=True, exchange_max=True:
        # 1) Enters growth before harvesting card EXP -> clicks I_AUTO_FILL -> exits via I_UI_BACK_BLUE.
        # 2) Back on page_guild_realm -> harvests card EXP -> re-enters growth once (exchange_max).
        # 3) With auto_fill=False -> skips growth completely and harvests directly.
        from types import SimpleNamespace

        def _make_ka(auto_fill=True, exchange_before=True, exchange_max=True):
            cfg = SimpleNamespace(
                kekkai_activation=SimpleNamespace(
                    activation_config=SimpleNamespace(
                        auto_fill=auto_fill,
                        exchange_before=exchange_before,
                        exchange_max=exchange_max,
                    ),
                ),
            )
            runner = SimpleNamespace(
                device=SimpleNamespace(image=None),
                config=cfg,
                O_R_SHIKIGAMI=SimpleNamespace(name="R_SHIKIGAMI"),
            )
            pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
            pol.task = "KekkaiActivation"
            pol.live = SimpleNamespace(runner=runner, stats={})
            pol._recent_actions = []
            pol._emitted = []
            pol._emit = lambda **kw: pol._emitted.append(kw)
            pol._unban_labels = lambda *a, **kw: None
            pol._clear_device_click_history = lambda: None
            pol._any_battle_or_settlement_visible = lambda: False
            pol._kekkai_realm_harvest_done = False
            pol._kekkai_utilize_exp_done = False
            pol._kekkai_auto_fill_done = False
            pol._kekkai_auto_fill_clicks = 0
            pol._kekkai_growth_enter_tries = 0
            pol._ka_post_harvest_autofill_done = False
            pol._ka_activated_clicked = False
            pol._ka_invite_verified = False
            pol._ka_expired_harvest_attempts = 0
            pol._run_max_actions = 36
            pol._predict_calls = 3
            pol._cr = SimpleNamespace(pending=False, completed_emitted=False, trigger_reason=None, trigger_hook=None, steps=0, max_steps=8)
            return pol

        # Case A: auto_fill=True
        pol = _make_ka(auto_fill=True, exchange_before=True, exchange_max=True)
        harvest_calls = []

        def _fake_harvest(*, only_utilize_exp=False):
            harvest_calls.append(bool(only_utilize_exp))
            if only_utilize_exp:
                pol._kekkai_utilize_exp_done = True
                return {"utilize_exp": False, "card_exp": False}
            pol._kekkai_realm_harvest_done = True
            return {"utilize_exp": False, "card_exp": True, "exp_jug_status": "absent"}

        pol._kekkai_collect_realm_rewards = _fake_harvest
        visible = {"I_REALM_SHIN"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        st_r = SimpleNamespace(page="page_guild_realm", last_changed=True)
        st_g = SimpleNamespace(page="page_guild_realm_growth", last_changed=True)

        # 1) Pre-harvest growth entry
        self.assertEqual(pol._handle_task_oas_lifecycle(st_r, "page_guild_realm"), ("click:O_R_SHIKIGAMI", 0.96, "oas_modal_action"))
        # 2) Inside growth: click I_AUTO_FILL
        visible = {"I_AUTO_FILL", "I_UI_BACK_BLUE"}
        self.assertEqual(pol._handle_task_oas_lifecycle(st_g, "page_guild_realm_growth"), ("click:I_AUTO_FILL", 0.96, "oas_modal_action"))
        # 3) Next frame: I_REMOVE_ALL visible -> exit growth via I_UI_BACK_BLUE
        visible = {"I_REMOVE_ALL", "I_UI_BACK_BLUE"}
        self.assertEqual(pol._handle_task_oas_lifecycle(st_g, "page_guild_realm_growth"), ("click:I_UI_BACK_BLUE", 0.96, "oas_modal_action"))
        self.assertTrue(pol._kekkai_auto_fill_done)
        # 4) Back on realm: full harvest runs (card_exp=True) -> exchange_max re-enters growth once!
        visible = {"I_REALM_SHIN"}
        self.assertEqual(pol._handle_task_oas_lifecycle(st_r, "page_guild_realm"), ("click:O_R_SHIKIGAMI", 0.96, "oas_modal_action"))
        self.assertEqual(harvest_calls, [True, False])
        self.assertTrue(pol._ka_post_harvest_autofill_done)
        # 5) Inside growth (post-harvest): I_REMOVE_ALL already shown -> exit directly without re-entering again
        visible = {"I_REMOVE_ALL", "I_UI_BACK_BLUE"}
        self.assertEqual(pol._handle_task_oas_lifecycle(st_g, "page_guild_realm_growth"), ("click:I_UI_BACK_BLUE", 0.96, "oas_modal_action"))
        visible = {"I_REALM_SHIN"}
        self.assertIsNone(pol._handle_task_oas_lifecycle(st_r, "page_guild_realm"))

        # Case B: auto_fill=False skips growth and harvests immediately
        pol_off = _make_ka(auto_fill=False)
        off_harvests = []
        pol_off._kekkai_collect_realm_rewards = lambda *, only_utilize_exp=False: (
            off_harvests.append(bool(only_utilize_exp))
            or setattr(pol_off, "_kekkai_realm_harvest_done", True)
            or {"card_exp": True}
        )
        pol_off._rule_appears = lambda *names: "I_REALM_SHIN" in names
        self.assertIsNone(pol_off._handle_task_oas_lifecycle(st_r, "page_guild_realm"))
        self.assertEqual(off_harvests, [False])

    def test_kekkai_card_exp_bubble_detected_by_template_when_i_card_exp_misses(self):
        # Regression for 2026-12-14 cdfb7677 / 0cdf2611: OAS I_CARD_EXP missed the right-side EXP bubble
        # above 结界卡 (0.46), whereas I_UTILIZE_EXP template matches the identical EXP bubble in [820:1120, 90:330].
        from types import SimpleNamespace
        import numpy as np

        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        rng = np.random.default_rng(42)
        tpl = rng.integers(30, 240, size=(43, 58, 3), dtype=np.uint8)
        # Place the EXP bubble template at (919, 224) in the right card-exp ROI
        img[224:224 + 43, 919:919 + 58] = tpl

        runner = SimpleNamespace(
            device=SimpleNamespace(image=img),
            I_UTILIZE_EXP=SimpleNamespace(image=tpl),
        )
        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "KekkaiUtilize"
        pol.live = SimpleNamespace(runner=runner, stats={})

        click_rule = pol._kekkai_find_card_exp_bubble_click()
        self.assertIsNotNone(click_rule)
        self.assertEqual(click_rule.name, "KEKKAI_CARD_EXP_TPL")
        rx, ry, rw, rh = click_rule.roi_front
        cx, cy = rx + rw // 2, ry + rh // 2
        self.assertAlmostEqual(cx, 919 + 29, delta=2)
        self.assertAlmostEqual(cy, 224 + 21, delta=2)

        # Ensure left-only utilize EXP bubble (x=631, y=218) is NOT misdetected as card_exp
        img_left_only = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_left_only[218:218 + 43, 631:631 + 58] = tpl
        runner.device.image = img_left_only
        self.assertIsNone(pol._kekkai_find_card_exp_bubble_click())

    def test_souls_tidy_waits_for_shikigami_records_load_instead_of_backing_out(self):
        # Regression for 2026-12-14 cd517119:
        # After clicking I_MAIN_GOTO_SHIKIGAMI_RECORDS on page_main, the shikigami records header
        # (including I_UI_BACK_YELLOW) appears ~0.5s before the left grid (page_shikigami_records / I_CHECK_RECORDS).
        # SoulsTidy must wait for loading rather than clicking I_UI_BACK_YELLOW and looping until budget_exhausted.
        from types import SimpleNamespace

        runner = SimpleNamespace(device=SimpleNamespace(image=None), config=None)
        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "SoulsTidy"
        pol.live = SimpleNamespace(runner=runner, stats={})
        pol._recent_actions = []
        pol._emitted = []
        pol._emit = lambda **kw: pol._emitted.append(kw)
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._reset_device_stuck_timer = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._st_greed_done = False
        pol._st_bongna_done = False
        pol._st_in_bongna = False
        pol._st_donate_clicked = False
        pol._st_entering_records_at = 0.0
        pol._st_records_load_waits = 0
        pol._souls_feed_modal_state = lambda r: "none"
        pol._souls_bongna_entry_action = lambda r: None

        visible = {"I_MAIN_GOTO_SHIKIGAMI_RECORDS"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        # Step 1: click I_MAIN_GOTO_SHIKIGAMI_RECORDS on page_main
        st_main = SimpleNamespace(page="page_main", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_main, "page_main"),
            ("click:I_MAIN_GOTO_SHIKIGAMI_RECORDS", 0.96, "oas_modal_action"),
        )
        self.assertGreater(pol._st_entering_records_at, 0.0)

        # Step 2: mid-load frame (page=None, only I_UI_BACK_YELLOW visible) -> MUST wait, NOT click back!
        visible = {"I_UI_BACK_YELLOW"}
        st_none = SimpleNamespace(page=None, last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_none, None),
            (None, 1.0, "cooldown_exhausted"),
        )
        self.assertEqual(pol._st_records_load_waits, 1)

        # Step 3: grid finishes sliding in -> page_shikigami_records -> click C_ST_DETAIL
        visible = {"I_UI_BACK_YELLOW", "I_CHECK_RECORDS"}
        st_rec = SimpleNamespace(page="page_shikigami_records", last_changed=True)
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_rec, "page_shikigami_records"),
            ("click:C_ST_DETAIL", 0.96, "oas_modal_action"),
        )
        self.assertEqual(pol._st_entering_records_at, 0.0)

    def test_demon_encounter_gather_courtyard_uses_effective_budget_not_default_245s(self):
        # Regression for 2026-12-14 4588be75:
        # _wrapped_demon_in_gather_courtyard checked self.time_budget_s (245s -> 200s cutoff) instead of
        # _effective_time_budget_s() (620s -> 560s cutoff), causing DemonEncounter at +250s to exit the
        # active 鬼灵歌伎 gathering room via I_UI_BACK_YELLOW -> I_UI_CONFIRM_YES!
        from types import SimpleNamespace
        import time as _t

        pol = HybridTeacherPolicy(
            "DemonEncounter",
            base_model=SimpleNamespace(predict_with_backoff=lambda s, t: (None, 0.0, "abstain"), predict_one=lambda s: (None, 0.0)),
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        live = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=None)),
            stats={"de_gather_waiting": 5},
            _demon_in_gather_courtyard=lambda: True,
        )
        pol.bind_live_runner(live)
        # Simulate +250s elapsed (> default 245s - 45s = 200s, but well within 620s - 60s = 560s)
        pol._started_monotonic = _t.monotonic() - 250.0
        self.assertTrue(live._demon_in_gather_courtyard())
        # Once past 565s (near 620s effective budget), safely yields so courtyard return can run
        pol._started_monotonic = _t.monotonic() - 565.0
        self.assertFalse(live._demon_in_gather_courtyard())

    def test_cross_task_escapes_stray_version_activity_pages_without_llm(self):
        # Regression for 2026-12-14 4588be75 (DemonEncounter) & 2c597a25 (Hunt):
        # When VersionActivity is stopped mid-run, the next task starts on page_version_activity_map / hub / event
        # which registers as page=None for non-VA tasks and used to burn ~3.5 minutes in LLM fallback.
        from types import SimpleNamespace

        runner = SimpleNamespace(device=SimpleNamespace(image=None))
        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.task = "Hunt"
        pol.live = SimpleNamespace(runner=runner, stats={})
        pol._recent_actions = []
        pol._emitted = []
        pol._emit = lambda **kw: pol._emitted.append(kw)
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._stray_summon_result_confirm_action = lambda r, p: None

        visible = {"I_UI_BACK_YELLOW"}
        pol._rule_appears = lambda *names: any(n in visible for n in names)
        st_none = SimpleNamespace(page=None, last_changed=True)

        # Event modal -> closes via C_VA_EVENT_CLOSE
        pol._va_analyze_frame = lambda r: {"page": "page_version_activity_event"}
        self.assertEqual(
            pol._handle_task_oas_lifecycle(st_none, None),
            ("click:C_VA_EVENT_CLOSE", 0.96, "oas_modal_action"),
        )
        # Explore / Map / hub / trial / act_list -> immediately backs out via I_UI_BACK_YELLOW (0 LLM)
        for stray_p in (
            "page_version_activity_explore",
            "page_version_activity_map",
            "page_version_activity_hub",
            "page_version_activity_trial",
            "page_act_list",
        ):
            pol._va_analyze_frame = lambda r, p=stray_p: {"page": p}
            self.assertEqual(
                pol._handle_task_oas_lifecycle(st_none, None),
                ("click:I_UI_BACK_YELLOW", 0.96, "oas_modal_action"),
            )

    def test_network_connecting_overlay_waits_recovers_and_times_out_cleanly(self):
        # Regression for 2026-12-16 3c19b7fe:
        # During Wednesday maintenance or transient network reconnect, Onmyoji shows the center sakura
        # 「正在连接......」 scroll while page_main stays dimmed underneath. Previously predict_with_backoff
        # blindly spammed click:I_WQ_SEAL 10 times until CIRCUIT_BREAKER killed the run.
        from types import SimpleNamespace
        from pathlib import Path
        import numpy as np
        import cv2

        def _synth_connecting_img():
            img = np.full((720, 1280, 3), 40, dtype=np.uint8)
            # Center beige scroll [326..394, 560..795] (RGB)
            img[326:394, 560:795] = (232, 224, 210)
            # Left pink sakura blossom [315..410, 488..598] (RGB)
            img[315:410, 488:598] = (242, 162, 198)
            return img

        def _synth_clean_img():
            return np.full((720, 1280, 3), 60, dtype=np.uint8)

        emitted = []
        base = SimpleNamespace(
            predict_with_backoff=lambda s, t: ("click:I_WQ_SEAL", 0.96, "base"),
            predict_one=lambda s: ("click:I_WQ_SEAL", 0.96),
        )
        pol = HybridTeacherPolicy(
            "WantedQuests",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
            sink=emitted.append,
        )
        pol._net_connect_sleep_s = 0.0
        pol._net_connect_max_waits = 3
        ocr_calls = []
        pol._net_connect_ocr = SimpleNamespace(ocr=lambda img: (ocr_calls.append(1) or "正在连接..."))
        runner = SimpleNamespace(device=SimpleNamespace(image=_synth_clean_img()), appear=lambda r: False)
        live = SimpleNamespace(
            runner=runner,
            stats={},
            _queue_progress_stop=lambda p: None,
            _backrow_progress_stop=lambda p: None,
            _dt_wait_main=0,
        )
        pol.bind_live_runner(live)

        # 1) Clean frame: visual gate rejects immediately with 0 OCR calls
        self.assertFalse(pol._network_connecting_overlay_visible())
        self.assertEqual(len(ocr_calls), 0)

        # 2) Real captured connecting frames (if present on disk) vs real clean frames
        real_conn = Path(r"F:\tomoe-ai\data\e2e_trajectories\WantedQuests\20261216-074433-cbe4be83\frames\step_0000.jpg")
        real_clean = Path(r"F:\tomoe-ai\data\e2e_trajectories\WantedQuests\20261216-063557-11bba97e\frames\step_0069.jpg")
        if real_conn.exists() and real_clean.exists():
            runner.device.image = cv2.cvtColor(cv2.imread(str(real_conn)), cv2.COLOR_BGR2RGB)
            self.assertTrue(pol._network_connecting_overlay_visible())
            runner.device.image = cv2.cvtColor(cv2.imread(str(real_clean)), cv2.COLOR_BGR2RGB)
            self.assertFalse(pol._network_connecting_overlay_visible())

        # 3) Transient connecting overlay: waits without clicking, then resets counter when cleared
        st_main = SimpleNamespace(page="page_main", last_changed=False)
        runner.device.image = _synth_connecting_img()
        pol._handle_wanted_invite_if_open = lambda: False
        self.assertEqual(pol.predict_with_backoff(st_main), (None, 1.0, "cooldown_exhausted"))
        self.assertEqual(pol._net_connect_waits, 1)
        self.assertFalse(pol._net_connect_timed_out)
        self.assertEqual(emitted[-1]["type"], "network_connecting_wait")

        # Overlay disappears -> counter resets and normal task flow resumes
        runner.device.image = _synth_clean_img()
        pol._handle_task_oas_lifecycle = lambda s, p: ("click:I_WQ_SEAL", 0.96, "oas_modal_action")
        self.assertEqual(pol.predict_with_backoff(st_main), ("click:I_WQ_SEAL", 0.96, "oas_modal_action"))
        self.assertEqual(pol._net_connect_waits, 0)

        # 4) Persistent connecting overlay (maintenance) -> times out cleanly with task_completed=False
        runner.device.image = _synth_connecting_img()
        for expected_wait in (1, 2, 3):
            self.assertEqual(pol.predict_with_backoff(st_main), (None, 1.0, "cooldown_exhausted"))
            self.assertEqual(pol._net_connect_waits, expected_wait)
        self.assertTrue(pol._net_connect_timed_out)
        self.assertEqual(emitted[-1]["type"], "network_connecting_timeout")
        stop_reason = live._queue_progress_stop("page_main")
        self.assertEqual(stop_reason, "network_connecting_timeout")
        self.assertIs(live.stats["task_completed"], False)
        self.assertEqual(live.stats["network_connecting_timeout"], 3)

        # 5) AreaBoss also honors _consume_network_connecting_timeout_stop
        pol_ab = HybridTeacherPolicy(
            "AreaBoss",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        live_ab = SimpleNamespace(
            runner=SimpleNamespace(device=SimpleNamespace(image=_synth_connecting_img()), appear=lambda r: False),
            stats={},
            _queue_progress_stop=lambda p: None,
        )
        pol_ab.bind_live_runner(live_ab)
        pol_ab._net_connect_timed_out = True
        pol_ab._net_connect_waits = 16
        self.assertEqual(live_ab._queue_progress_stop("page_main"), "network_connecting_timeout")
        self.assertIs(live_ab.stats["task_completed"], False)

    def test_worker_auto_reconnects_server_disconnect_and_aborts_during_maintenance(self):
        # Regression for 2026-12-16 32380b41..22267116:
        # When game sits on 「已断开游戏服务器，需要重新连接 -> 确定」, BaseTask.screenshot() raises
        # TaskRecoveryFailed via reject_server_disconnect(). _auto_enter_courtyard_if_login must click
        # 确定, wait through 正在连接......, and recover to courtyard — or cleanly fail after 2 retries
        # if server maintenance is still ongoing.
        import os
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        import tools.model_run_worker as worker_mod
        from module.exception import TaskRecoveryFailed

        def _make_disconnect_img():
            from tasks.Component.server_disconnect import REGIONS, _template
            img = np.full((720, 1280, 3), 50, dtype=np.uint8)
            for name, (x, y, w, h) in REGIONS.items():
                img[y:y + h, x:x + w] = _template(name)
            return img

        def _make_connecting_img():
            img = np.full((720, 1280, 3), 40, dtype=np.uint8)
            img[326:394, 560:795] = (232, 224, 210)
            img[315:410, 488:598] = (242, 162, 198)
            return img

        def _make_clean_img():
            return np.full((720, 1280, 3), 80, dtype=np.uint8)

        disc_img = _make_disconnect_img()
        conn_img = _make_connecting_img()
        clean_img = _make_clean_img()
        self.assertTrue(worker_mod._is_server_disconnect_modal(disc_img))
        self.assertFalse(worker_mod._is_server_disconnect_modal(clean_img))
        self.assertTrue(worker_mod._is_connecting_banner(conn_img))
        self.assertFalse(worker_mod._is_connecting_banner(clean_img))

        def _run_case(frames_after_click, *, adb_cmds=None, recover_after_relaunch=False):
            state = {"idx": 0, "clicks": [], "events": [], "adb_cmds": adb_cmds if adb_cmds is not None else [], "relaunched": False}

            def _fake_adb_shell(cmd):
                state["adb_cmds"].append(list(cmd))
                if cmd and cmd[0] == "am" and len(cmd) > 1 and cmd[1] == "start":
                    state["relaunched"] = True
                return "Status: ok"

            dev = SimpleNamespace(
                image=disc_img,
                package="com.netease.onmyoji.wyzymnqsd_cps",
                adb_shell=_fake_adb_shell,
                stuck_record_clear=lambda: None,
                click_record_clear=lambda: None,
                click=lambda **kw: state["clicks"].append(kw),
            )

            def _next_frame_screenshot():
                if not state["clicks"]:
                    dev.image = disc_img
                    raise TaskRecoveryFailed("Server disconnected")
                if recover_after_relaunch and state["relaunched"]:
                    dev.image = clean_img
                    return dev.image
                seq = frames_after_click
                frame_kind = seq[min(state["idx"], len(seq) - 1)]
                state["idx"] += 1
                if frame_kind == "disconnect":
                    dev.image = disc_img
                    raise TaskRecoveryFailed("Server disconnected")
                elif frame_kind == "fade_disconnect":
                    dev.image = clean_img
                    raise TaskRecoveryFailed("Server disconnect question visible; modal identity incomplete")
                elif frame_kind == "connecting":
                    dev.image = conn_img
                elif frame_kind == "login_stuck":
                    dev.image = np.full((720, 1280, 3), 25, dtype=np.uint8)
                else:
                    dev.image = clean_img
                return dev.image

            task_obj = SimpleNamespace(
                device=dev,
                config=SimpleNamespace(restart=SimpleNamespace()),
                screenshot=_next_frame_screenshot,
                get_current_page=lambda: SimpleNamespace(key="page_main" if dev.image is clean_img else "page_login"),
                appear=lambda *a, **kw: False,
            )
            inst = SimpleNamespace(runner=task_obj)
            args = SimpleNamespace(preflight_only=False)
            stop_ev = threading.Event()

            class _FakeLoginService:
                I_MAIN_GOTO_SHIKIGAMI_RECORDS = object()
                I_CREATE_ACCOUNT = object()
                I_LOGIN_8 = object()
                I_LOGIN_SPECIFIC_SERVE = object()
                O_LOGIN_ENTER_GAME = object()
                O_LOGIN_ENTER_GAME_OLD = object()
                O_LOGIN_ANIMATION_SKIP = object()
                C_LOGIN_ANIMATION_CENTER = object()
                I_RETURN_CHESS_CANCEL = object()
                I_CANCEL_BATTLE = object()
                I_HARVEST_ZIDU = object()
                I_UI_CONFIRM_SAMLL = object()
                I_LOGIN_LOAD_DOWN = object()
                I_WATCH_VIDEO_CANCEL = object()
                I_LOGIN_RED_CLOSE = object()
                I_LOGIN_YELLOW_CLOSE = object()
                I_LOGIN_LOGIN_GOTO_BIND_PHONE = object()
                I_LOGIN_LOGIN_ONMYOJI_GENIE = object()
                I_CHARACTARS = object()
                I_EARLY_SERVER = object()
                character = ""
                def __init__(self, cfg, d):
                    self.device = d
                def screenshot(self):
                    return _next_frame_screenshot()
                def appear(self, rule, **kw):
                    return rule is self.I_MAIN_GOTO_SHIKIGAMI_RECORDS and dev.image is clean_img
                def appear_then_click(self, *a, **kw):
                    return False
                def _login_default_character(self):
                    return False
                def ocr_appear(self, rule, **kw):
                    return rule is self.O_LOGIN_ENTER_GAME_OLD and dev.image is not clean_img and dev.image is not disc_img and dev.image is not conn_img
                def ocr_appear_click(self, *a, **kw):
                    return False
                def click(self, *a, **kw):
                    return False
                def _login_enter_game_click(self, target, **kw):
                    if target is self.O_LOGIN_ENTER_GAME_OLD and self.ocr_appear(target):
                        state["clicks"].append({"control_name": "LOGIN_ENTER_GAME_OLD"})
                        return True
                    return False

            env_patch = {
                "TOMOE_AUTO_LOGIN_TIMEOUT_S": "10",
                "TOMOE_SERVER_DISCONNECT_MAX_RETRIES": "2",
                "TOMOE_SERVER_DISCONNECT_COOLDOWN_S": "0.01",
                "TOMOE_SERVER_DISCONNECT_WAIT_S": "0.0",
                "TOMOE_LOGIN_ENTER_GAME_MAX_RETRIES": "3",
                "TOMOE_LOGIN_ENTER_GAME_INTERVAL_S": "0.0",
            }
            with patch.dict(os.environ, env_patch, clear=False), \
                 patch("tasks.Component.Login.service.LoginService", _FakeLoginService), \
                 patch("tasks.GameUi.courtyard.courtyard_visible", lambda obj: getattr(obj.device, "image", None) is clean_img), \
                 patch("tasks.GameUi.courtyard.expand_courtyard_scroll", lambda obj: False), \
                 patch("time.sleep", lambda s: None):
                class _InstantTimer:
                    def __init__(self, *a, **kw): pass
                    def start(self): return self
                    def reset(self): return self
                    def reached(self): return True
                with patch("module.base.timer.Timer", _InstantTimer):
                    worker_mod._auto_enter_courtyard_if_login(inst, args, stop_ev, state["events"].append, game_launched=False)
            return state

        # Case 1: Click 确定 -> mid-fade incomplete modal (2c8817d6) -> Connecting banner -> Recovered courtyard!
        res_ok = _run_case(["fade_disconnect", "connecting", "clean", "clean", "clean"])
        self.assertEqual(len(res_ok["clicks"]), 1)
        self.assertEqual(res_ok["clicks"][0]["control_name"], "SERVER_DISCONNECT_RECONNECT")
        self.assertEqual((res_ok["clicks"][0]["x"], res_ok["clicks"][0]["y"]), (643, 405))
        ev_types = [e["type"] for e in res_ok["events"]]
        self.assertIn("server_disconnect_reconnect_click", ev_types)
        self.assertIn("game_login_ready", ev_types)

        # Case 2: Persistent disconnect (Wednesday maintenance) -> retries 2x then cleanly raises RuntimeError!
        with self.assertRaises(RuntimeError) as ctx:
            _run_case(["disconnect", "disconnect", "disconnect", "disconnect"])
        self.assertIn("服务器持续断开连接", str(ctx.exception))

        # Case 3: Stale process stuck on 「进入游戏」 (b4f5ae68) -> 1-shot am force-stop + am start -> recovers cleanly!
        res_rel = _run_case(["login_stuck"] * 12, recover_after_relaunch=True)
        self.assertIn("game_login_stale_relaunch", [e["type"] for e in res_rel["events"]])
        self.assertIn("game_login_ready", [e["type"] for e in res_rel["events"]])
        self.assertEqual(len([c for c in res_rel["adb_cmds"] if c[:2] == ["am", "force-stop"]]), 1)

        # Case 4: Real maintenance (still stuck even after 1-shot relaunch) -> aborts cleanly, NEVER restarts twice!
        adb_cmds_m = []
        with self.assertRaises(RuntimeError) as ctx4:
            _run_case(["login_stuck"] * 20, adb_cmds=adb_cmds_m, recover_after_relaunch=False)
        self.assertIn("连续点击「进入游戏」3 次", str(ctx4.exception))
        self.assertIn("app_restarted=True", str(ctx4.exception))
        self.assertEqual(len([c for c in adb_cmds_m if c[:2] == ["am", "force-stop"]]), 1)

    def test_courtyard_char_menu_dismiss_and_no_post_reward_during_courtyard_return(self):
        # Regression for 2026-12-16 9d0e3cad (DraftDuel) -> 62ee854d (WantedQuests):
        # 1) During courtyard return (self._cr.pending=True), a transition None frame after I_TOWN_GOTO_MAIN
        #    must NOT fire post_settlement_overlay C_RANDOM_RIGHT (which tapped the Onmyoji and zoomed the camera).
        # 2) If courtyard arrives zoomed-in with 「切换皮肤/观察/替换/姿度配饰」 open, predict_with_backoff must
        #    tap safe sky C_MAIN_DISMISS_CHAR_MENU so 「封」/「探索」 come back on screen.
        from types import SimpleNamespace
        from pathlib import Path
        import cv2
        import numpy as np

        base = SimpleNamespace(
            predict_with_backoff=lambda s, t: (None, 0.0, "abstain"),
            predict_one=lambda s: (None, 0.0),
        )
        # Part 1: _cr.pending blocks blind post_settlement_overlay click on transition None frame
        pol_dd = HybridTeacherPolicy(
            "DraftDuel",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        pol_dd._generic_battle_saw_settlement = True
        pol_dd._cr.pending = True
        runner_dd = SimpleNamespace(device=SimpleNamespace(image=np.zeros((720, 1280, 3), dtype=np.uint8)), appear=lambda r: False)
        pol_dd.bind_live_runner(SimpleNamespace(runner=runner_dd, stats={}, _resolve_rule=lambda name: None))
        pol_dd._rule_appears = lambda *names: False
        self.assertIsNone(pol_dd._handle_battle_phase(None))

        # Part 2: Zoomed-in courtyard character radial menu detected & dismissed cleanly
        pol_wq = HybridTeacherPolicy(
            "WantedQuests",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        runner_wq = SimpleNamespace(device=SimpleNamespace(image=np.zeros((720, 1280, 3), dtype=np.uint8)), appear=lambda r: False)
        pol_wq.bind_live_runner(SimpleNamespace(runner=runner_wq, stats={}))
        pol_wq._handle_wanted_invite_if_open = lambda: False
        pol_wq._network_connecting_overlay_visible = lambda: False
        pol_wq._any_battle_or_settlement_visible = lambda: False
        pol_wq._handle_battle_phase = lambda p: None

        # Normal courtyard (I_MAIN_GOTO_EXPLORATION visible) -> 0 OCR calls
        ocr_calls = []
        pol_wq._main_char_menu_ocr = SimpleNamespace(
            detect_and_ocr=lambda img: (ocr_calls.append(1) or [SimpleNamespace(ocr_text="切换"), SimpleNamespace(ocr_text="皮肤")])
        )
        pol_wq._rule_appears = lambda *names: "I_MAIN_GOTO_EXPLORATION" in names
        self.assertFalse(pol_wq._courtyard_character_menu_visible())
        self.assertEqual(len(ocr_calls), 0)

        # Zoomed-in courtyard (I_MAIN_GOTO_EXPLORATION hidden, radial menu visible) -> clicks C_MAIN_DISMISS_CHAR_MENU
        pol_wq._rule_appears = lambda *names: False
        self.assertTrue(pol_wq._courtyard_character_menu_visible())
        act = pol_wq.predict_with_backoff(SimpleNamespace(page="page_main", last_changed=False))
        self.assertEqual(act, ("click:C_MAIN_DISMISS_CHAR_MENU", 0.96, "stray_courtyard_char_menu_dismiss"))
        self.assertTrue(hasattr(runner_wq, "C_MAIN_DISMISS_CHAR_MENU"))

        # Real captured 62ee854d frame check (if present on disk)
        real_f = Path(r"F:\tomoe-ai\data\model-runs\62ee854d\cleanup\frame_01.png")
        if real_f.exists():
            pol_wq._main_char_menu_ocr = None
            runner_wq.device.image = cv2.cvtColor(cv2.imread(str(real_f)), cv2.COLOR_BGR2RGB)
            self.assertTrue(pol_wq._courtyard_character_menu_visible())

    def test_demon_encounter_deterministic_fast_boss_join_and_expired_reselect(self):
        # Regression for 2026-12-16 17345472:
        # DemonEncounter previously fell back to slow 65s external LLM on every map/sheet click,
        # letting the 53s boss gather countdown expire before clicking I_BOSS_FIRE, then looping 7x
        # on the dead 00:00 sheet until no_actionable_target_left.
        from types import SimpleNamespace

        llm_calls = []
        base = SimpleNamespace(
            predict_with_backoff=lambda s, t: (None, 0.0, "abstain"),
            predict_one=lambda s: (None, 0.0),
        )
        pol = HybridTeacherPolicy(
            "DemonEncounter",
            base_model=base,
            llm_callable=lambda *a, **kw: (llm_calls.append(1) or None),
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        pol._is_demon_encounter_open_window = lambda now=None: True
        pol._any_battle_or_settlement_visible = lambda: False

        people = [62, 238, 300]
        runner = SimpleNamespace(
            device=SimpleNamespace(image=None),
            config=None,
            C_DM_BOSS_CLICK=object(),
            O_DE_BOSS_PEOPLE=SimpleNamespace(ocr=lambda img: tuple(people)),
        )
        live = SimpleNamespace(runner=runner, stats={}, _demon_in_gather_courtyard=lambda: False)
        pol.bind_live_runner(live)

        visible = set()
        pol._rule_appears = lambda *names: any(n in visible for n in names)

        # 1) Courtyard -> Town -> DemonEncounter -> Search Boss -> Center Click -> Instant Fire (0 LLM!)
        visible = {"I_MAIN_GOTO_TOWN"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_main", last_changed=True), "page_main"),
                         ("click:I_MAIN_GOTO_TOWN", 0.96, "oas_modal_action"))
        visible = {"I_TOWN_GOTO_DEMON_ENCOUNTER"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_town", last_changed=True), "page_town"),
                         ("click:I_TOWN_GOTO_DEMON_ENCOUNTER", 0.96, "oas_modal_action"))
        visible = {"I_DE_BOSS", "I_DE_BOSS_BEST"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=True), "page_demon_encounter"),
                         ("click:I_DE_BOSS", 0.96, "oas_modal_action"))
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=True), "page_demon_encounter"),
                         ("click:C_DM_BOSS_CLICK", 0.96, "oas_modal_action"))

        # Boss sheet opens -> immediate click:I_BOSS_FIRE (0 LLM)
        visible = {"I_BOSS_FIRE", "I_DE_SHEET_CLOSE", "I_DE_BOSS"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=True), "page_demon_encounter"),
                         ("click:I_BOSS_FIRE", 0.96, "oas_modal_action"))

        # 2) If room expired (2 consecutive unchanged I_BOSS_FIRE clicks) -> close sheet & re-search fresh boss!
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=False), "page_demon_encounter"),
                         ("click:I_BOSS_FIRE", 0.96, "oas_modal_action"))
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=False), "page_demon_encounter"),
                         ("click:I_DE_SHEET_CLOSE", 0.96, "oas_modal_action"))
        self.assertEqual(pol._de_boss_reselects, 1)
        self.assertFalse(pol._de_boss_searched)

        # Map re-search picks a fresh boss immediately
        visible = {"I_DE_BOSS"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=True), "page_demon_encounter"),
                         ("click:I_DE_BOSS", 0.96, "oas_modal_action"))

        # 3) Confirm dialog -> click I_BOSS_CONFIRM -> gather courtyard waits cleanly
        visible = {"I_BOSS_CONFIRM"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page="page_demon_encounter", last_changed=True), "page_demon_encounter"),
                         ("click:I_BOSS_CONFIRM", 0.96, "oas_modal_action"))
        visible = {"I_BOSS_GATHER"}
        self.assertEqual(pol._handle_task_oas_lifecycle(SimpleNamespace(page=None, last_changed=True), None),
                         (None, 1.0, "cooldown_exhausted"))
        self.assertEqual(len(llm_calls), 0)

    def test_network_connecting_rejects_bright_exp_pink_sea_and_stray_exp_chapter_escapes(self):
        # Regression for 2026-12-16 89ad4416 (WantedQuests) & f8d1a40b (RyouToppa):
        # 1) Bright Exploration Ch.28 pink sea + pale clouds matched beige/pink ratios and OCR returned ""
        #    ("No text detected in ROI"), which previously fell through to pure-color fallback -> 16x false timeout.
        # 2) Subsequent non-Exploration task (RyouToppa) starting on residual Exploration Ch.28 / exit dialog
        #    must NOT click I_E_EXIT_CANCEL, and must deterministically escape via I_UI_BACK_YELLOW -> I_E_EXIT_CONFIRM.
        from types import SimpleNamespace
        from pathlib import Path
        import numpy as np
        import cv2

        base = SimpleNamespace(
            predict_with_backoff=lambda s, t: ("click:I_RT_FIRE", 0.9, "base"),
            predict_one=lambda s: ("click:I_RT_FIRE", 0.9),
        )
        pol = HybridTeacherPolicy(
            "RyouToppa",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        ocr_calls = []
        pol._net_connect_ocr = SimpleNamespace(ocr=lambda img: (ocr_calls.append(1) or ""))

        # Bright pink sea + pale cloud synthetic frame (no dimmed backdrop)
        bright_pink = np.full((720, 1280, 3), (235, 195, 205), dtype=np.uint8)
        bright_pink[326:394, 560:795] = (232, 224, 210)
        bright_pink[315:410, 488:598] = (242, 162, 198)

        visible = set()
        rule_names = (
            "I_E_CHECK_EXIT", "I_E_EXIT_CONFIRM", "I_E_EXIT_CANCEL",
            "I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF",
            "I_UI_BACK_YELLOW", "I_CHECK_EXPLORATION", "I_EXPLORATION_TITLE", "I_EXPLORATION_GOTO_REALM_RAID",
        )
        rules = {k: SimpleNamespace(name=k, match=lambda *a: True) for k in rule_names}
        runner = SimpleNamespace(
            device=SimpleNamespace(image=bright_pink, click_record_clear=lambda: None, stuck_record_clear=lambda: None),
            appear=lambda r: getattr(r, "name", None) in visible,
            **rules,
        )
        live = SimpleNamespace(
            runner=runner,
            stats={},
            _resolve_rule=lambda nm: getattr(runner, nm, None),
            _battle_exit_confirm_visible=lambda: False,
            _queue_progress_stop=lambda pg: None,
        )
        pol.bind_live_runner(live)

        # 1a) Bright pink sea rejected at dimmed-backdrop pre-gate with 0 OCR calls
        self.assertFalse(pol._network_connecting_overlay_visible())
        self.assertEqual(len(ocr_calls), 0)

        # 1b) Real captured false-positive frame (if present) rejected with 0 OCR calls
        real_fp = Path(r"F:\tomoe-ai\data\model-runs\89ad4416\cleanup\frame_01.png")
        if real_fp.exists():
            runner.device.image = cv2.cvtColor(cv2.imread(str(real_fp)), cv2.COLOR_BGR2RGB)
            self.assertFalse(pol._network_connecting_overlay_visible())
            self.assertEqual(len(ocr_calls), 0)

        # 1c) Dark backdrop with beige+pink shapes where OCR succeeds with "" -> MUST return False (no color fallback!)
        dark_empty = np.full((720, 1280, 3), 40, dtype=np.uint8)
        dark_empty[326:394, 560:795] = (232, 224, 210)
        dark_empty[315:410, 488:598] = (242, 162, 198)
        runner.device.image = dark_empty
        self.assertFalse(pol._network_connecting_overlay_visible())
        self.assertEqual(len(ocr_calls), 1)

        # 2a) Non-Exploration task MUST NOT trigger battle_exit_confirm_visible on I_E_EXIT_CANCEL
        visible.clear()
        visible.update({"I_E_CHECK_EXIT", "I_E_EXIT_CONFIRM", "I_E_EXIT_CANCEL"})
        self.assertFalse(live._battle_exit_confirm_visible())

        # 2b) Non-Exploration task starting inside stray page_exp_main (labeled page_exploration) clicks I_UI_BACK_YELLOW
        runner.device.image = bright_pink
        visible.clear()
        visible.update({"I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_UI_BACK_YELLOW"})
        self.assertEqual(
            pol.predict_with_backoff(SimpleNamespace(page="page_exploration", last_changed=True)),
            ("click:I_UI_BACK_YELLOW", 0.96, "stray_exp_chapter_back"),
        )

        # 2c) Exit dialog pops -> deterministically confirms I_E_EXIT_CONFIRM
        visible.clear()
        visible.update({"I_E_CHECK_EXIT", "I_E_EXIT_CONFIRM", "I_E_EXIT_CANCEL"})
        self.assertEqual(
            pol.predict_with_backoff(SimpleNamespace(page=None, last_changed=True)),
            ("click:I_E_EXIT_CONFIRM", 0.96, "stray_exp_chapter_exit_confirm"),
        )

    def test_already_in_team_modal_dismissed_and_hero_test_blocked_status(self):
        """回归 dfc3796e / 7fe50874：
        1) 「检测到您已经在队伍中了，请选择返回旧队伍还是退出当前队伍。」弹窗必须点右侧黄色「退出」解除旧队伍，严禁点「返回队伍」或「退出游戏」；
        2) HeroTest 点击挑战后遇到此弹窗时，点击「退出」并重置 _ht_fire_clicked/_ht_fire_inert_retries，绝不误停 hero_test_fire_blocked；
        3) 返庭院期间遇到此弹窗也会优先点「退出」解除遮挡；
        4) 若仍触发 courtyard_return_incomplete 或 hero_test_fire_blocked，必须标为 task_completed=False / blocked，严禁判完成。
        """
        import time as _t
        from pathlib import Path
        from types import SimpleNamespace
        import cv2
        import numpy as np
        import server.completion as completion_mod
        from server.teacher_student import HybridTeacherPolicy

        base = SimpleNamespace(
            predict_with_backoff=lambda *a, **kw: (None, 0.0, "abstain"),
            predict_one=lambda *a, **kw: (None, 0.0),
        )
        pol = HybridTeacherPolicy(
            "HeroTest",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        dummy_img = np.full((720, 1280, 3), 60, dtype=np.uint8)
        runner = SimpleNamespace(
            device=SimpleNamespace(image=dummy_img, click_record_clear=lambda: None, stuck_record_clear=lambda: None),
            appear=lambda r: False,
        )
        live = SimpleNamespace(
            runner=runner,
            stats={},
            _resolve_rule=lambda nm: getattr(runner, nm, None),
            _queue_progress_stop=lambda pg: None,
        )
        pol.bind_live_runner(live)

        def _fake_ocr_item(txt, x0, y0, w, h):
            box = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], dtype=np.float32)
            return SimpleNamespace(ocr_text=txt, box=box)

        # Mock OCR inside ROI (340, 220, 600, 290) — relative coordinates match dfc3796e/cleanup/frame_01.png
        ocr_items = [
            _fake_ocr_item("检测到您已经在队伍中了，请选择返", 86, 67, 430, 25),
            _fake_ocr_item("回旧队伍还是退出当前队伍。", 88, 97, 332, 24),
            _fake_ocr_item("返回队伍", 119, 201, 131, 31),
            _fake_ocr_item("退出", 377, 197, 69, 40),
        ]
        pol._already_in_team_modal_ocr = SimpleNamespace(detect_and_ocr=lambda img, **kw: list(ocr_items))

        # 1) HeroTest on page_hero_mode with _ht_fire_clicked=True -> clicks right yellow 「退出」 and resets fire counters
        pol._ht_fire_clicked = True
        pol._ht_fire_inert_retries = 2
        pol._ht_fire_wait_polls = 1
        act = pol.predict_with_backoff(SimpleNamespace(page="page_hero_mode", last_changed=False))
        self.assertEqual(act, ("click:C_ALREADY_IN_TEAM_EXIT", 0.96, "already_in_team_exit"))
        self.assertFalse(pol._ht_fire_clicked)
        self.assertEqual(pol._ht_fire_inert_retries, 0)
        self.assertEqual(pol._ht_fire_wait_polls, 0)
        rule_exit = getattr(runner, "C_ALREADY_IN_TEAM_EXIT", None)
        self.assertIsNotNone(rule_exit)
        rx, ry, rw, rh = rule_exit.roi_front
        cx, cy = rx + rw // 2, ry + rh // 2
        self.assertGreaterEqual(cx, 700)  # right yellow 退出, NOT left red 返回队伍 (~524)
        self.assertLessEqual(cx, 800)
        self.assertGreaterEqual(cy, 410)
        self.assertLessEqual(cy, 465)

        # 2) Courtyard return pending -> also dismisses modal via already_in_team_exit
        pol._latch_generic_courtyard_return("page_hero_mode", "hero_test_time_limit", hook_name="_queue_progress_stop")
        act_cr = pol._drive_generic_courtyard_return("page_hero_mode", last_changed=False)
        self.assertEqual(act_cr, ("click:C_ALREADY_IN_TEAM_EXIT", 0.96, "return_to_courtyard"))

        # 3) Safety guardrail: exit-game modal MUST NEVER trigger already_in_team_exit
        pol._cr.pending = False
        pol._already_in_team_modal_ocr = SimpleNamespace(
            detect_and_ocr=lambda img, **kw: [
                _fake_ocr_item("确定要退出游戏吗", 110, 90, 260, 30),
                _fake_ocr_item("退出", 377, 197, 69, 40),
            ]
        )
        self.assertIsNone(pol._already_in_team_exit_action(runner, "page_hero_mode"))

        # 4) Real screenshot regression (dfc3796e/cleanup/frame_01.png) with live RuleOcr if present
        real_modal = Path(r"F:\tomoe-ai\data\model-runs\dfc3796e\cleanup\frame_01.png")
        if real_modal.exists():
            pol._already_in_team_modal_ocr = None
            runner.device.image = cv2.imread(str(real_modal))
            self.assertEqual(pol._already_in_team_exit_action(runner, "page_hero_mode"), "click:C_ALREADY_IN_TEAM_EXIT")
            rx2, ry2, rw2, rh2 = runner.C_ALREADY_IN_TEAM_EXIT.roi_front
            self.assertGreaterEqual(rx2 + rw2 // 2, 700)

        # 5) courtyard_return_incomplete explicitly sets task_completed=False
        pol._latch_generic_courtyard_return("page_hero_mode", "hero_test_fire_blocked", hook_name="_queue_progress_stop")
        pol._cr.steps = pol._cr.max_steps
        stop_r = pol._intercept_progress_stop("_queue_progress_stop", lambda p: None, "page_hero_mode")
        self.assertEqual(stop_r, "hero_test_fire_blocked")
        self.assertIs(live.stats.get("courtyard_return_incomplete"), True)
        self.assertIs(live.stats.get("task_completed"), False)

        # 6) completion.verify_record rejects hero_test_fire_blocked even if wrongly marked finished
        now = _t.time()
        bad_st = {"reason": "hero_test_fire_blocked", "task_completed": False, "courtyard_verified": False}
        rec = {
            "id": "ht-blocked-1",
            "task": "HeroTest",
            "config": "tomoe2",
            "mode": "model",
            "status": "finished",
            "started": now - 40,
            "finished": now - 1,
            "worker_alive": False,
            "stats": dict(bad_st),
            "events": [
                {"type": "start", "run_id": "ht-blocked-1", "task": "HeroTest", "config": "tomoe2", "ts": now - 39},
                {"type": "done", "run_id": "ht-blocked-1", "task": "HeroTest", "config": "tomoe2", "terminal": True, "stats": dict(bad_st), "ts": now - 1},
            ],
        }
        v = completion_mod.verify_record(rec, expected_id="ht-blocked-1", expected_task="HeroTest", expected_config="tomoe2", now=now)
        self.assertEqual(v["state"], "needs_verification")
        self.assertFalse(v["can_advance"])

    def test_expansion_pack_download_modal_suppressed_and_cancelled(self):
        """回归 6f0f5af5/2532af3c/6d815dbb：遇到「式神音频」等扩展包下载弹窗时，先勾选30天不再提醒再点左侧红色「取消」，严禁点右侧「下载」。"""
        import cv2
        import numpy as np
        from pathlib import Path
        from types import SimpleNamespace
        from server.teacher_student import HybridTeacherPolicy

        def _fake_ocr_item(text: str, x: int, y: int, w: int, h: int):
            box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
            return SimpleNamespace(ocr_text=text, box=box)

        modal_items = [
            _fake_ocr_item("「式神音频」扩展包下载", 234, 39, 287, 28),
            _fake_ocr_item("下载2133MB资源后可体验所有式神的音频", 91, 129, 498, 26),
            _fake_ocr_item("资源，支持后台下载，是否下载？", 92, 158, 388, 25),
            _fake_ocr_item("30天内不再提醒，可在设置界面进行下载", 169, 266, 407, 24),
            _fake_ocr_item("取消", 149, 350, 71, 38),
            _fake_ocr_item("下载", 457, 350, 70, 39),
        ]

        base = SimpleNamespace(
            predict_with_backoff=lambda *a, **kw: (None, 0.0, "abstain"),
            predict_one=lambda *a, **kw: (None, 0.0),
        )
        pol = HybridTeacherPolicy(
            "SoulsTidy",
            base_model=base,
            llm_callable=lambda *a, **kw: None,
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
        )
        runner = SimpleNamespace(
            device=SimpleNamespace(
                image=np.zeros((720, 1280, 3), dtype=np.uint8),
                click_record_clear=lambda: None,
                stuck_record_clear=lambda: None,
            ),
            appear=lambda *a, **k: False,
        )
        live = SimpleNamespace(
            runner=runner,
            stats={},
            _resolve_rule=lambda nm: getattr(runner, nm, None),
            _queue_progress_stop=lambda pg: None,
        )
        pol.bind_live_runner(live)
        pol._handle_wanted_invite_if_open = lambda: False
        pol._network_connecting_overlay_visible = lambda: False
        pol._any_battle_or_settlement_visible = lambda: False
        pol._handle_battle_phase = lambda page: None
        pol._stray_exp_chapter_escape_action = lambda page: None
        pol._already_in_team_exit_action = lambda r, p: None
        pol._expansion_pack_modal_ocr = SimpleNamespace(detect_and_ocr=lambda img, **kw: list(modal_items))

        # 1) 进入 page_shikigami_records 时应立刻识别弹窗：第 1 步勾选「30天内不再提醒」，第 2 步点击左侧红色「取消」
        st1 = SimpleNamespace(page="page_shikigami_records", last_changed=True)
        act1 = pol.predict_with_backoff(st1)
        self.assertEqual(act1, ("click:C_EXPANSION_PACK_SUPPRESS", 0.96, "expansion_pack_download_dismiss"))
        sup_x, sup_y, sup_w, sup_h = runner.C_EXPANSION_PACK_SUPPRESS.roi_front
        self.assertTrue(415 <= sup_x + sup_w // 2 <= 455)
        self.assertTrue(400 <= sup_y + sup_h // 2 <= 436)
        self.assertTrue(pol._expansion_pack_cancel_pending)

        # 即使第 1 步勾选产生 last_changed=True 且在任意页面高步数，第 2 步仍因 _expansion_pack_cancel_pending 立刻点「取消」
        pol._predict_calls = 50
        st2 = SimpleNamespace(page="page_exploration", last_changed=True)
        act2 = pol.predict_with_backoff(st2)
        self.assertEqual(act2, ("click:C_EXPANSION_PACK_CANCEL", 0.96, "expansion_pack_download_dismiss"))
        self.assertFalse(pol._expansion_pack_cancel_pending)
        cx_box = runner.C_EXPANSION_PACK_CANCEL.roi_front
        cx = cx_box[0] + cx_box[2] // 2
        cy = cx_box[1] + cx_box[3] // 2
        self.assertTrue(420 <= cx <= 550)  # 左侧红色「取消」(~484)，绝不碰右侧「下载」(~792)
        self.assertTrue(480 <= cy <= 540)

        # 2) 返庭院阶段遇到该弹窗，也先关弹窗并清掉 stuck_set，避免反复点被遮挡的返回键
        pol._latch_generic_courtyard_return("page_shikigami_records", "time_budget_courtyard_return", hook_name="_queue_progress_stop")
        pol._cr_stuck_buttons = {("page_shikigami_records", "UI_UI_BACK_YELLOW")}
        act_cr = pol._drive_generic_courtyard_return("page_shikigami_records", last_changed=False)
        self.assertEqual(act_cr, ("click:C_EXPANSION_PACK_CANCEL", 0.96, "return_to_courtyard"))
        self.assertEqual(pol._cr_stuck_buttons, set())

        # 3) 安全护栏：退出游戏确认框绝不能误匹配
        pol._cr.pending = False
        pol._expansion_pack_modal_ocr = SimpleNamespace(
            detect_and_ocr=lambda img, **kw: [
                _fake_ocr_item("确定要退出游戏吗", 110, 90, 260, 30),
                _fake_ocr_item("取消", 149, 350, 71, 38),
                _fake_ocr_item("退出", 457, 350, 70, 39),
            ]
        )
        self.assertIsNone(pol._expansion_pack_download_action(runner, "page_shikigami_records"))

        # 4) 实机真图回归（6f0f5af5/cleanup/frame_01.png）
        real_modal = Path(r"F:\tomoe-ai\data\model-runs\6f0f5af5\cleanup\frame_01.png")
        if real_modal.exists():
            pol._expansion_pack_modal_ocr = None
            pol._expansion_pack_suppress_tapped = False
            pol._expansion_pack_cancel_pending = False
            runner.device.image = cv2.cvtColor(cv2.imread(str(real_modal)), cv2.COLOR_BGR2RGB)
            self.assertEqual(
                pol._expansion_pack_download_action(runner, "page_shikigami_records"),
                "click:C_EXPANSION_PACK_SUPPRESS",
            )
            self.assertEqual(
                pol._expansion_pack_download_action(runner, "page_shikigami_records"),
                "click:C_EXPANSION_PACK_CANCEL",
            )
            rx2, ry2, rw2, rh2 = runner.C_EXPANSION_PACK_CANCEL.roi_front
            self.assertTrue(420 <= rx2 + rw2 // 2 <= 550)
            self.assertTrue(480 <= ry2 + rh2 // 2 <= 540)


if __name__ == "__main__":
    unittest.main()
