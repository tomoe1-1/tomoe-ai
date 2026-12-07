"""Adaptive settle: static low-flap pages need 2 identical reads, others keep 3."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace import live  # noqa: E402


class SettleNeedTests(unittest.TestCase):
    def test_fast_pages_need_two(self):
        for pg in ("page_main", "page_exploration", "page_kekkai_toppa", "page_realm_raid"):
            self.assertEqual(live.settle_need_for(pg), 2, pg)

    def test_flappy_and_unknown_pages_keep_three(self):
        for pg in ("page_battle", "page_reward", "page_battle_prepare", "page_guild", "page_delegation", None):
            self.assertEqual(live.settle_need_for(pg), live.SETTLE_NEED, pg)

    def test_env_override_can_disable_fast_path(self):
        old = os.environ.get("TOMOE_SETTLE_FAST_NEED")
        os.environ["TOMOE_SETTLE_FAST_NEED"] = "3"
        try:
            self.assertEqual(live.settle_need_for("page_main"), 3)
        finally:
            if old is None:
                os.environ.pop("TOMOE_SETTLE_FAST_NEED", None)
            else:
                os.environ["TOMOE_SETTLE_FAST_NEED"] = old


if __name__ == "__main__":
    unittest.main()
