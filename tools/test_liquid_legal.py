"""Frame-derived legalizer: no log answers, no model top-1, no execute."""
from __future__ import annotations

import unittest

from trace.liquid_legal import legal_labels_for
from trace.pairs import Pair


def _state(**kwargs):
    base = dict(task="RyouToppa", page="page_main", area_mask=0)
    base.update(kwargs)
    return base


class LegalizerTests(unittest.TestCase):
    def test_ignores_logged_action_and_coordinates(self):
        a = legal_labels_for(_state(page="page_main", action_target="RES_FIRE", x=1, y=2))
        b = legal_labels_for(_state(page="page_main", action_target="area_1", x=99, y=99))
        self.assertEqual(a, b)
        self.assertEqual(a, ["click:PAGE_MAIN_GOTO_EXPLORATION"])
        self.assertNotIn("click:RES_FIRE", a)

    def test_does_not_use_prediction_argument(self):
        # legal_labels_for has no prediction parameter; a sneakier mapping
        # must still ignore action_target if someone stuffs a top-1 into it.
        labs = legal_labels_for(_state(page="page_main", action_target="SETTLEMENT_RESULT_CONTINUE"))
        self.assertEqual(labs, ["click:PAGE_MAIN_GOTO_EXPLORATION"])

    def test_area_mask_drops_broken_slots_only(self):
        open_ = legal_labels_for(_state(page="page_kekkai_toppa", area_mask=0))
        self.assertIn("click:area_1", open_)
        self.assertIn("click:RES_FIRE", open_)
        masked = legal_labels_for(_state(page="page_kekkai_toppa", area_mask=0b001))
        self.assertNotIn("click:area_1", masked)
        self.assertIn("click:area_2", masked)
        self.assertIn("click:RES_FIRE", masked)

    def test_result_page_allows_settlement_not_fire(self):
        labs = legal_labels_for(_state(page="page_battle_result"))
        self.assertEqual(labs, ["click:SETTLEMENT_RESULT_CONTINUE"])
        reward = legal_labels_for(_state(page="page_reward"))
        self.assertEqual(reward, ["click:SETTLEMENT_RESULT_CONTINUE"])

    def test_unknown_page_is_empty_not_none(self):
        labs = legal_labels_for(_state(page="page_chess"))
        self.assertEqual(labs, [])
        self.assertIsNotNone(labs)

    def test_untrained_task_is_empty(self):
        labs = legal_labels_for(_state(task="CollectiveMissions", page="page_main"))
        self.assertEqual(labs, [])

    def test_pair_object_and_mapping_agree(self):
        mapping = legal_labels_for(_state(page="page_realm_raid"))
        pair = Pair(task="RyouToppa", page="page_realm_raid", prev_target=None,
                    steps_in_page=0, last_changed=None, action_kind="click",
                    action_target="ignored", x=0, y=0, area_mask=0)
        self.assertEqual(legal_labels_for(pair), mapping)
        self.assertEqual(mapping, ["click:RES_RYOU_TOPPA"])

    def test_vocab_filter_drops_unknown_spellings(self):
        labs = legal_labels_for(_state(page="page_main"), vocab={"click:RES_FIRE"})
        self.assertEqual(labs, [])


if __name__ == "__main__":
    unittest.main()
