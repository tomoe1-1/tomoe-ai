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


if __name__ == "__main__":
    unittest.main()
