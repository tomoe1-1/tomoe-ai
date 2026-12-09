import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trace.live import LiveRunner


class CollectiveMissionsCloseStopTests(unittest.TestCase):
    def _make_live(self):
        live = LiveRunner.__new__(LiveRunner)
        live.task = "CollectiveMissions"
        live.runner = types.SimpleNamespace()
        live.stats = {}
        live._click_cooldown = {}
        live._kekkai_probe_appear = lambda *names: "I_CM_CLOSE" in names
        return live

    def test_already_done_board_stops_immediately_after_single_close_click(self):
        live = self._make_live()
        # Step 1: On empty page_collective_missions, allow I_CM_CLOSE first
        self.assertIsNone(live._queue_progress_stop("page_collective_missions"))
        self.assertTrue(live._cm_entered)
        self.assertTrue(live._cm_want_close)
        self.assertEqual(live._cm_empty, 1)

        # Simulate clicking I_CM_CLOSE -> returns to page_shirin
        live._cm_closed = 1
        self.assertEqual(live._queue_progress_stop("page_shirin"), "already_done")
        self.assertEqual(live._queue_progress_stop("page_guild"), "already_done")

    def test_does_not_false_stop_before_close_click_when_empty_is_one(self):
        live = self._make_live()
        self.assertIsNone(live._queue_progress_stop("page_collective_missions"))
        # No close click recorded yet -> should not prematurely stop on shrine
        self.assertIsNone(live._queue_progress_stop("page_shirin"))

    def test_page_guild_prefers_back_not_shrine_when_want_close(self):
        live = self._make_live()
        live._cm_want_close = True
        live._cm_entered = True
        live._label_likely_executable = lambda lab: lab in (
            "click:UI_UI_BACK_YELLOW",
            "click:PAGE_GUILD_TO_SHRIN",
        )
        live._hunt_should_defer = lambda *a: False
        live._demon_should_defer = lambda *a: False
        live._area_boss_should_defer_fire = lambda *a: False
        live._kekkai_should_defer = lambda *a: False
        live._talisman_should_defer = lambda *a: False
        live._delegation_should_defer = lambda *a: False
        live._pets_should_defer = lambda *a: False
        live._souls_should_defer = lambda *a: False
        live._evo_should_defer = lambda *a: False
        live._backrow_should_defer = lambda *a: False
        live._courtyard_scroll_ensure_on = lambda: False
        live.model = types.SimpleNamespace(predict_topk=lambda s, k=5: [])

        st = types.SimpleNamespace(page="page_guild")
        lab, _p, _src, _def = live._pick_unbanned(st, None, 0.0, "abstain")
        self.assertEqual(lab, "click:UI_UI_BACK_YELLOW")


if __name__ == "__main__":
    unittest.main()
