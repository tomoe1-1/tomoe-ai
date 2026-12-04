"""Tests for JSONL trace grouping and outcome joins."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import live_trace as lt  # noqa: E402


def event(task, kind, **fields):
    return {"task": task, "event": kind, "run_id": "r1",
            "ts": fields.pop("ts", "2026-10-22T00:00:00.000"), **fields}


class LiveTraceTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            event("Chess", "game_start", game=1),
            event("Chess", "shop_scan", game=1, gold=10,
                  slots={"1": "A"}, targets=[{"slot": 1, "name": "A"}]),
            event("Chess", "decision", game=1, round=2, action="BUY",
                  mode="\ufffd\ufffd", mode_normalized="备",
                  observation={"gold": 7, "level": 5},
                  board={"lineup": ["A"], "deployed_positions": [1]},
                  hand={"cards": [{"slot": 0, "type": "soul", "name": "sou_x"}],
                        "shikigami": 0, "souls": 1, "unknown": 0,
                        "truncated": False}),
            event("Chess", "game_end", game=1, rank=2),
            event("DraftDuel", "match_start", match=1),
            event("DraftDuel", "offers", match=1, round=1, offers=["A", "B"],
                  team=[]),
            event("DraftDuel", "pick", match=1, round=1, chosen="A",
                  score=9, reasons=["bond"], souls=[], team=["A"]),
            event("DraftDuel", "lineup", match=1, team=["A"],
                  lineup=["A", "B", "C"], source="lineup_detail"),
            event("DraftDuel", "battle_result", match=1, result="win"),
            event("DraftDuel", "match_end", match=1, result="win"),
        ]

    def test_groups_and_joins_chess_outcome(self):
        groups = lt.group_episodes(self.events)
        self.assertEqual([g["task"] for g in groups], ["Chess", "DraftDuel"])
        rows = lt.chess_rows(groups)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["action"], "BUY")
        self.assertTrue(rows[0]["outcome"]["top4"])
        self.assertEqual(rows[0]["state"]["gold"], 7)
        self.assertEqual(rows[0]["state"]["mode"], "\ufffd\ufffd")
        self.assertEqual(rows[0]["state"]["mode_normalized"], "备")
        self.assertEqual(rows[0]["state"]["hand"]["souls"], 1)
        self.assertEqual(rows[0]["shop"]["targets"][0]["name"], "A")

    def test_joins_draft_offers_and_result(self):
        rows = lt.draft_rows(lt.group_episodes(self.events))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["offers"], ["A", "B"])
        self.assertEqual(rows[0]["lineup"], ["A", "B", "C"])
        self.assertTrue(rows[0]["outcome"]["win"])

    def test_summary_counts(self):
        summary = lt.summarize(lt.group_episodes(self.events))
        self.assertEqual(summary["chess"]["games"], 1)
        self.assertEqual(summary["chess"]["top4"], 1)
        self.assertEqual(summary["draft"]["wins"], 1)
        self.assertEqual(summary["draft"]["matches"], 1)

    def test_cli_export_writes_labeled_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp) / "trace"
            out_dir = Path(tmp) / "out"
            trace_dir.mkdir()
            path = trace_dir / "2026-10-22.jsonl"
            path.write_text(
                "\n".join(json.dumps(e) for e in self.events) + "\n",
                encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = lt.main([
                    "--trace-dir", str(trace_dir),
                    "--export-dir", str(out_dir),
                ])
            self.assertEqual(code, 0)
            chess = (out_dir / "chess_decisions.jsonl").read_text(
                encoding="utf-8").splitlines()
            draft = (out_dir / "draft_picks.jsonl").read_text(
                encoding="utf-8").splitlines()
        self.assertEqual(len(chess), 1)
        self.assertEqual(len(draft), 1)

    def test_bad_json_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "2026-10-22.jsonl"
            path.write_text(
                "not-json\n" + json.dumps(self.events[0]) + "\n",
                encoding="utf-8")
            events = lt.read_events([path])
        self.assertEqual(len(events), 1)


if __name__ == "__main__":
    unittest.main()
