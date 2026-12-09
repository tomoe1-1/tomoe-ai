import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.teacher_student import HybridTeacherPolicy
from trace.live import LiveRunner


class _StubModel:
    def __init__(self):
        self.calls = 0

    def predict_with_backoff(self, state, threshold=0.7):
        self.calls += 1
        return None, 0.0, "abstain"


class _StubRunner:
    def __init__(self):
        self.device = types.SimpleNamespace(image=object())
        self.screenshots = 0

    def screenshot(self):
        self.screenshots += 1
        self.device.image = object()
        return self.device.image


def _make_live_runner(gather_polls_true: int, max_wait_s: float = 30.0):
    lr = LiveRunner.__new__(LiveRunner)
    lr.task = "DemonEncounter"
    lr.config_name = "tomoe2"
    lr.stop_event = threading.Event()
    lr.runner = _StubRunner()
    lr.model = _StubModel()
    lr.state_provider = None
    lr._e2e_runtime = None
    lr._e2e_recorder = None
    lr._de_gather_max_wait_s = max_wait_s
    lr._de_gather_poll_s = 0.001
    lr.stats = {}
    lr._emitted = []
    lr._emit = lambda **kw: lr._emitted.append(kw)
    lr._setup = lambda: None
    lr._teardown = lambda: None
    lr._ensure_chat_sidebar_closed = lambda **kw: None
    lr._ensure_settings_overlay_closed = lambda **kw: None
    lr._ensure_courtyard_scroll_expanded = lambda **kw: None
    lr._frame_signature = lambda _img: None
    lr._frames_differ = lambda _a, _b: None
    lr._identify_page = lambda settled=False: "page_demon_encounter"
    lr._in_battle_or_settlement = lambda: False
    lr._kekkai_probe_appear = lambda *names: False
    lr._demon_quota_exhausted = lambda: False
    lr._evo_progress_stop = lambda _p: None
    lr._queue_progress_stop = lambda _p: None
    lr._backrow_progress_stop = lambda _p: None
    lr._kekkai_progress_stop = lambda _p: None
    lr._settlement_click = lambda: None
    lr._hunt_netherworld_start_visible = lambda: False
    lr._is_battle_page = lambda _p: False
    lr._step_budget_stop = lambda *a, **kw: None

    # First `gather_polls_true` checks return True (still in boss gather lobby), then False (battle/exit)
    checks = {"n": 0}

    def _in_gather():
        checks["n"] += 1
        return checks["n"] <= gather_polls_true

    lr._demon_in_gather_courtyard = _in_gather
    return lr


class TestDemonEncounterGatherWait(unittest.TestCase):
    def test_long_gather_wait_does_not_burn_max_actions(self):
        # 25 gather polls with max_actions=6: old code burned all 6 actions and exited budget_exhausted;
        # new code waits in-place, burns only 1 outer tick, and lets post-gather steps run normally.
        lr = _make_live_runner(gather_polls_true=25)
        lr._queue_progress_stop = lambda _p: "battle_settled"

        with patch("time.sleep", return_value=None):
            res = lr.run(max_actions=6)

        self.assertEqual(res.get("reason"), "battle_settled")
        self.assertGreaterEqual(lr.stats.get("de_gather_waiting", 0), 25)
        wait_events = [e for e in lr._emitted if e.get("tag") == "DE_GATHER_COURTYARD_WAIT"]
        # All wait events happened on outer step i=0 (only 1 outer iteration used!)
        self.assertTrue(len(wait_events) >= 1)
        self.assertTrue(all(e.get("i") == 0 for e in wait_events))

    def test_gather_wait_respects_stop_event(self):
        lr = _make_live_runner(gather_polls_true=100)
        orig_ss = lr.runner.screenshot

        def _ss_and_stop():
            img = orig_ss()
            if lr.runner.screenshots >= 3:
                lr.stop_event.set()
            return img

        lr.runner.screenshot = _ss_and_stop
        with patch("time.sleep", return_value=None):
            res = lr.run(max_actions=6)

        self.assertEqual(res.get("reason"), "stopped")
        self.assertLessEqual(lr.stats.get("de_gather_waiting", 0), 3)

    def test_demon_encounter_and_hunt_effective_time_budget(self):
        for task_name in ("DemonEncounter", "Hunt"):
            pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
            pol.task = task_name
            pol._time_budget_explicit = False
            pol.time_budget_s = 245.0
            self.assertEqual(pol._effective_time_budget_s(), 620.0)


if __name__ == "__main__":
    unittest.main()
