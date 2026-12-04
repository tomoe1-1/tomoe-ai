"""Offline tests for the read-only OAS trace recorder.

Run with:
    toolkit\python.exe -m unittest tools.test_trace_recorder -v
or:
    toolkit\python.exe tools\test_trace_recorder.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

OAS_ROOT = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
sys.path.insert(0, str(OAS_ROOT))
import module.tomoe_trace as trace  # noqa: E402


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_dir = trace.TRACE_DIR
        self.old_enabled = trace.ENABLED
        self.old_run = trace.RUN_ID
        trace.TRACE_DIR = Path(self.temp.name)
        trace.ENABLED = True
        trace.RUN_ID = "test-run"

    def tearDown(self):
        trace.TRACE_DIR = self.old_dir
        trace.ENABLED = self.old_enabled
        trace.RUN_ID = self.old_run
        self.temp.cleanup()

    def events(self):
        lines = []
        for path in Path(self.temp.name).glob("*.jsonl"):
            lines.extend(json.loads(line) for line in path.read_text(
                encoding="utf-8").splitlines() if line.strip())
        return lines

    def test_chess_decision_is_jsonl_and_contains_board_state(self):
        owner = SimpleNamespace(
            chess_state=SimpleNamespace(
                game_number=7,
                observation=SimpleNamespace(
                    round_no=5, mode="备", level=6, gold=23,
                    remaining_seconds=31, in_game=True),
                board_lineup_names={"A", "B"},
                board_actual_positions={"A": (1, 2)},
                board_shikigami_attributes={"A": {"soul": "x"}},
                board_special_units={},
                player_deployed_positions={"A"},
                economy_pending=False,
                economy_step_state=None,
                formation_pending=True,
                shop_assumed_open=False,
            ),
            _active_lineup_key="test-lineup",
            device=SimpleNamespace(image_frame_id="frame-1"),
            _hand_card_rois=lambda: [(10, 540, 80, 120)],
            classify_hand_card=lambda roi: {
                "type": "shikigami", "name": "a", "score": 0.97,
                "bonds": ("bond-a",),
            },
        )
        progress = SimpleNamespace(
            phase="preparation", preparation_done=False,
            next_round_candidate=None,
        )
        self.assertTrue(trace.record_chess_decision(
            owner, 5, "备", progress, "BUY"))
        lines = self.events()
        self.assertEqual(len(lines), 1)
        event = lines[0]
        self.assertEqual(event["schema"], trace.SCHEMA_VERSION)
        self.assertEqual(event["task"], "Chess")
        self.assertEqual(event["event"], "decision")
        self.assertEqual(event["game"], 7)
        self.assertEqual(event["action"], "BUY")
        self.assertEqual(event["observation"]["gold"], 23)
        self.assertEqual(event["board"]["lineup"], ["A", "B"])
        self.assertEqual(event["mode_normalized"], "备")
        self.assertEqual(event["hand"]["cards"][0]["name"], "a")
        self.assertEqual(event["hand"]["shikigami"], 1)

    def test_chess_noisy_mode_is_normalized_for_training(self):
        owner = SimpleNamespace(
            chess_state=SimpleNamespace(game_number=1, observation=None),
            device=SimpleNamespace(image_frame_id="frame-2"),
            _hand_card_rois=lambda: [],
        )
        progress = SimpleNamespace(
            phase="await_preparation", preparation_done=False)
        self.assertTrue(trace.record_chess_decision(
            owner, 2, "\ufffd\ufffd", progress, "PREPARE"))
        event = self.events()[0]
        self.assertEqual(event["mode"], "\ufffd\ufffd")
        self.assertEqual(event["mode_normalized"], "备")
        self.assertEqual(event["hand"]["cards"], [])

    def test_chess_hand_snapshot_is_cached_and_fail_open(self):
        calls = []

        def classify(roi):
            calls.append(roi)
            return {"type": "soul", "name": "sou_x", "score": 0.8}

        owner = SimpleNamespace(
            device=SimpleNamespace(image_frame_id="frame-3"),
            _hand_card_rois=lambda: [(0, 0, 10, 10), (20, 0, 10, 10)],
            classify_hand_card=classify,
        )
        first = trace.capture_chess_hand(owner)
        second = trace.capture_chess_hand(owner)
        self.assertEqual(len(calls), 2)
        self.assertIs(first, second)
        self.assertEqual(first["souls"], 2)

        broken = SimpleNamespace(
            device=SimpleNamespace(image_frame_id="frame-4"),
            _hand_card_rois=lambda: (_ for _ in ()).throw(RuntimeError("x")),
        )
        self.assertIsNone(trace.capture_chess_hand(broken))

    def test_draft_pick_and_result_are_correlated(self):
        owner = SimpleNamespace(_verified_draft_names=["A", "B"])
        decision = SimpleNamespace(
            name="A", score=12.5, reasons=["bond"],
            suggested_souls=["soul-a"])
        self.assertTrue(trace.record_draft_offers(2, 1, ["A", "B"], []))
        self.assertTrue(trace.record_draft_pick(
            owner, 2, 1, decision, 0, True, ["A"], 2))
        self.assertTrue(trace.record_draft_result(owner, 2, "win"))
        self.assertFalse(trace.record_draft_result(owner, 2, "win"))
        self.assertTrue(trace.record_draft_match_end(owner, 2))
        lines = self.events()
        self.assertEqual([e["event"] for e in lines],
                         ["offers", "pick", "battle_result", "match_end"])
        self.assertEqual(lines[1]["chosen"], "A")
        self.assertEqual(lines[2]["result"], "win")
        self.assertEqual(lines[3]["result"], "win")

    def test_chess_shop_scan_records_offers_without_rule_objects(self):
        owner = SimpleNamespace(
            chess_state=SimpleNamespace(
                game_number=4,
                observation=SimpleNamespace(round_no=3, mode="备", gold=17),
            ),
        )
        self.assertTrue(trace.record_chess_shop_scan(
            owner,
            {1: "A", 2: "未识别"},
            [{"slot_index": 1, "matched_name": "A", "known_price": 3,
              "click_rule": object()}],
        ))
        event = self.events()[0]
        self.assertEqual(event["event"], "shop_scan")
        self.assertEqual(event["targets"],
                         [{"slot": 1, "name": "A", "price": 3}])
        self.assertEqual(event["slots"]["1"], "A")

    def test_lineup_falls_back_to_picks_without_detail(self):
        self.assertTrue(trace.record_draft_lineup(
            3, ["A", "B", "C"], None))
        event = self.events()[0]
        self.assertEqual(event["source"], "picks")
        self.assertEqual(event["lineup"], ["A", "B", "C"])

    def test_unwritable_directory_is_fail_open(self):
        blocker = Path(self.temp.name) / "blocker"
        blocker.write_text("x", encoding="utf-8")
        trace.TRACE_DIR = blocker / "cannot-create"
        self.assertFalse(trace.record_event("Chess", "probe"))
        self.assertEqual(self.events(), [])

    def test_disabled_switch_writes_nothing(self):
        trace.ENABLED = False
        self.assertFalse(trace.record_event("Chess", "probe"))
        self.assertEqual(self.events(), [])


if __name__ == "__main__":
    unittest.main()
