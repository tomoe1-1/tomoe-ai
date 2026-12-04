"""Offline tests for the authorized auto_chess supervisor.

Run with:
    toolkit\python.exe -m unittest tools.test_auto_chess -v
or:
    toolkit\python.exe tools\test_auto_chess.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_chess as a  # noqa: E402


class WindowTests(unittest.TestCase):
    def test_daily_window(self):
        policy = a.default_policy()
        policy["enabled"] = True
        policy["windows"] = [{
            "days": ["daily"], "start": "02:00", "end": "05:00",
        }]
        self.assertIsNotNone(a.active_window(
            policy, datetime(2026, 10, 22, 3, 0)))
        self.assertIsNone(a.active_window(
            policy, datetime(2026, 10, 22, 6, 0)))

    def test_overnight_window(self):
        policy = a.default_policy()
        policy["enabled"] = True
        policy["windows"] = [{
            "days": ["daily"], "start": "23:00", "end": "02:00",
        }]
        window = a.active_window(policy, datetime(2026, 10, 22, 0, 30))
        self.assertIsNotNone(window)
        assert window is not None
        self.assertEqual(window["end"].date(), datetime(2026, 10, 22).date())
        self.assertIsNone(a.active_window(
            policy, datetime(2026, 10, 22, 3, 0)))

    def test_weekday_filter(self):
        policy = a.default_policy()
        policy["enabled"] = True
        policy["windows"] = [{
            "days": ["Mon"], "start": "10:00", "end": "12:00",
        }]
        # 2026-10-19 is Monday
        self.assertIsNotNone(a.active_window(
            policy, datetime(2026, 10, 19, 11, 0)))
        self.assertIsNone(a.active_window(
            policy, datetime(2026, 10, 20, 11, 0)))

    def test_one_shot_and_disabled(self):
        policy = a.default_policy()
        now = datetime(2026, 10, 22, 0, 25)
        policy["enabled"] = True
        policy["one_shot_until"] = (now + timedelta(minutes=30)).isoformat()
        policy["authorization_started_at"] = now.isoformat()
        self.assertIsNotNone(a.active_window(policy, now))
        self.assertIsNone(a.active_window(policy, now + timedelta(minutes=31)))
        policy["enabled"] = False
        self.assertIsNone(a.active_window(policy, now))

    def test_one_shot_does_not_fall_back_to_recurring_window(self):
        policy = a.default_policy()
        policy["enabled"] = True
        policy["windows"] = [{
            "days": ["daily"], "start": "02:00", "end": "05:00",
        }]
        policy["one_shot_until"] = "2026-10-22T03:30:00"
        policy["authorization_started_at"] = "2026-10-22T03:00:00"
        policy["one_shot_only"] = True
        self.assertIsNotNone(a.active_window(
            policy, datetime(2026, 10, 22, 3, 15)))
        # Recurring window is still open, but the explicit authorization ended.
        self.assertIsNone(a.active_window(
            policy, datetime(2026, 10, 22, 3, 31)))


class ResultTests(unittest.TestCase):
    def test_scan_results_and_scheduler(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = root / "2026-10-22_tomoe1.txt"
            log.write_text(
                "2026-10-22 00:01:00.000 | INFO | Scheduler: Start task `Chess`\n"
                "2026-10-22 00:02:00.000 | INFO | Chess game ended: 第4名\n"
                "2026-10-22 00:03:00.000 | INFO | Chess game ended: 第7名\n"
                "2026-10-22 00:04:00.000 | INFO | DraftDuel victory settlement detected\n"
                "2026-10-22 00:05:00.000 | INFO | DraftDuel defeat settlement detected\n"
                "2026-10-22 00:06:00.000 | INFO | Scheduler: End task `Chess`\n",
                encoding="utf-8",
            )
            now = datetime(2026, 10, 22, 0, 7)
            events = a.scan_results(root, since=datetime(2026, 10, 22, 0, 0), now=now)
            self.assertEqual(len(events), 4)
            self.assertEqual(events[0]["task"], "Chess")
            self.assertEqual(events[0]["value"], 4)
            self.assertEqual(events[2]["kind"], "win")
            sched = a.scheduler_state(root, now=now)
            self.assertIsNone(sched["active_task"])
            self.assertEqual(sched["last_event_at"], datetime(2026, 10, 22, 0, 6))

    def test_scan_respects_since(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = root / "2026-10-22_tomoe1.txt"
            log.write_text(
                "2026-10-22 00:02:00.000 | INFO | Chess game ended: 第2名\n",
                encoding="utf-8",
            )
            events = a.scan_results(
                root, since=datetime(2026, 10, 22, 0, 3),
                now=datetime(2026, 10, 22, 0, 4))
            self.assertEqual(events, [])


class SessionTests(unittest.TestCase):
    def make_session(self, tasks=("Chess", "DraftDuel"), now=None):
        now = now or datetime(2026, 10, 22, 0, 25)
        policy = a.default_policy()
        policy["enabled"] = True
        window = {
            "kind": "one_shot", "name": "test",
            "start": now, "end": now + timedelta(hours=2),
        }
        session = a.new_session(policy, now, window)
        assert session is not None
        return policy, window, session

    def test_update_stats(self):
        policy, _, session = self.make_session()
        events = [
            {"ts": datetime(2026, 10, 22, 0, 30), "task": "Chess",
             "kind": "rank", "value": 4, "key": "c1"},
            {"ts": datetime(2026, 10, 22, 0, 31), "task": "Chess",
             "kind": "rank", "value": 7, "key": "c2"},
            {"ts": datetime(2026, 10, 22, 0, 32), "task": "DraftDuel",
             "kind": "win", "value": 1, "key": "d1"},
            {"ts": datetime(2026, 10, 22, 0, 33), "task": "DraftDuel",
             "kind": "loss", "value": 0, "key": "d2"},
        ]
        self.assertEqual(a.update_session_results(session, events), 4)
        self.assertEqual(a.update_session_results(session, events), 0)
        chess = a.chess_stats(session)
        self.assertEqual(chess["games"], 2)
        self.assertEqual(chess["top4"], 1)
        self.assertEqual(chess["non_top4_streak"], 1)
        self.assertEqual(chess["bottom_rank_streak"], 1)
        draft = a.draft_stats(session)
        self.assertEqual(draft["games"], 2)
        self.assertEqual(draft["wins"], 1)
        self.assertEqual(draft["loss_streak"], 1)

    def test_chess_top4_count_goal(self):
        policy, _, session = self.make_session()
        session["current_task"] = "Chess"
        for i in range(3):
            a.update_session_results(session, [{
                "ts": datetime(2026, 10, 22, 0, 30 + i), "task": "Chess",
                "kind": "rank", "value": 4, "key": f"c{i}",
            }])
        out = a.task_outcome(session, policy, "Chess")
        self.assertEqual(out, ("chess_top4_count", "success"))

    def test_chess_bad_streak_safety(self):
        policy, _, session = self.make_session()
        session["current_task"] = "Chess"
        for i in range(2):
            a.update_session_results(session, [{
                "ts": datetime(2026, 10, 22, 0, 30 + i), "task": "Chess",
                "kind": "rank", "value": 8, "key": f"c{i}",
            }])
        out = a.task_outcome(session, policy, "Chess")
        self.assertEqual(out, ("chess_bottom_rank_streak", "safety"))

    def test_draft_win_goal(self):
        policy, _, session = self.make_session()
        session["current_task"] = "DraftDuel"
        for i in range(5):
            a.update_session_results(session, [{
                "ts": datetime(2026, 10, 22, 0, 30 + i), "task": "DraftDuel",
                "kind": "win", "value": 1, "key": f"d{i}",
            }])
        out = a.task_outcome(session, policy, "DraftDuel")
        self.assertEqual(out, ("draft_wins", "success"))

    def test_draft_min_win_rate_safety(self):
        policy, _, session = self.make_session()
        policy["draft"]["target_wins"] = 99
        policy["draft"]["target_win_rate"] = 0.99
        policy["draft"]["min_win_rate"] = 0.6
        policy["draft"]["max_games"] = 12
        policy["draft"]["max_loss_streak"] = 99
        session["current_task"] = "DraftDuel"
        for i in range(4):
            a.update_session_results(session, [{
                "ts": datetime(2026, 10, 22, 0, 30 + i), "task": "DraftDuel",
                "kind": "win", "value": 1, "key": f"w{i}",
            }])
        for i in range(4):
            a.update_session_results(session, [{
                "ts": datetime(2026, 10, 22, 0, 40 + i), "task": "DraftDuel",
                "kind": "loss", "value": 0, "key": f"l{i}",
            }])
        out = a.task_outcome(session, policy, "DraftDuel")
        self.assertEqual(out, ("draft_min_win_rate", "safety"))

    def test_pending_stop_has_grace(self):
        policy, window, session = self.make_session()
        session["stop_requested"] = {
            "reason": "outside_authorization_window",
            "at": datetime(2026, 10, 22, 0, 30).isoformat(),
        }
        # No result after the request, but still inside grace.
        now = datetime(2026, 10, 22, 0, 32)
        out = a.session_outcome(session, policy, now, None)
        self.assertIsNone(out)
        # Grace expired.
        now = datetime(2026, 10, 22, 0, 40)
        out = a.session_outcome(session, policy, now, None)
        self.assertEqual(out, ("stop", "outside_authorization_window", True))

    def test_max_games_is_task_limit(self):
        policy, _, session = self.make_session()
        policy["chess"]["max_games"] = 1
        session["current_task"] = "Chess"
        a.update_session_results(session, [{
            "ts": datetime(2026, 10, 22, 0, 30), "task": "Chess",
            "kind": "rank", "value": 6, "key": "c1",
        }])
        out = a.task_outcome(session, policy, "Chess")
        self.assertEqual(out, ("chess_max_games", "limit"))


class AuthorizeTests(unittest.TestCase):
    def test_authorize_is_repeatable_and_one_shot_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_path = root / "policy.json"
            state_path = root / "state.json"
            now = datetime(2026, 10, 22, 0, 25)
            a._authorize(policy_path, state_path, 30, "Chess", now=now)
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            self.assertTrue(policy["enabled"])
            self.assertTrue(policy["one_shot_only"])
            self.assertEqual(policy["task_order"], ["Chess"])
            # The first call stores session=null; a second call must not crash.
            a._authorize(policy_path, state_path, 30, None,
                         now=now + timedelta(minutes=1))


class DryRunTests(unittest.TestCase):
    def setUp(self):
        self._old_log_file = a.LOG_FILE
        self._tmp = tempfile.TemporaryDirectory()
        a.LOG_FILE = Path(self._tmp.name) / "auto_chess_log.txt"

    def tearDown(self):
        a.LOG_FILE = self._old_log_file
        self._tmp.cleanup()

    def test_authorized_dry_run_starts_session(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_path = root / "policy.json"
            state_path = root / "state.json"
            policy = a.default_policy()
            policy["enabled"] = True
            policy["one_shot_until"] = "2026-10-22T02:00:00"
            policy["authorization_started_at"] = "2026-10-22T00:00:00"
            policy["limits"]["idle_minutes_before_start"] = 0
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            state = a.run_cycle(
                policy_path, state_path, root, dry_run=True, train=False,
                now=datetime(2026, 10, 22, 0, 25))
            session = state["session"]
            self.assertEqual(session["status"], "running")
            self.assertEqual(session["current_task"], "Chess")

    def test_disabled_does_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_path = root / "policy.json"
            state_path = root / "state.json"
            state = a.run_cycle(
                policy_path, state_path, root, dry_run=True, train=False,
                now=datetime(2026, 10, 22, 0, 25))
            self.assertIsNone(state.get("session"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
