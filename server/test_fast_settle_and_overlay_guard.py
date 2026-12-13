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


if __name__ == "__main__":
    unittest.main()
