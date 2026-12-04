"""Offline tests for the terminal task-spec parser and planner.

Run with:
    toolkit\python.exe -m unittest tools.test_task_spec -v
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_spec as t  # noqa: E402


class ParseTests(unittest.TestCase):
    def test_chess_collection_sentence(self):
        spec = t.parse_task_spec(
            "百鬼棋局刷 5 把，进前四 3 次就停，最多 40 分钟")
        self.assertEqual(spec.action, "collect")
        self.assertEqual(spec.tasks, ["Chess"])
        self.assertEqual(spec.max_games, 5)
        self.assertEqual(spec.max_minutes, 40)
        self.assertEqual(spec.chess_target_top4_count, 3)
        self.assertEqual(spec.authorize_minutes, 50)

    def test_draft_targets_and_loss_streak(self):
        spec = t.parse_task_spec("协同对弈赢5把，胜率60%，连败3把就停")
        self.assertEqual(spec.tasks, ["DraftDuel"])
        self.assertEqual(spec.draft_target_wins, 5)
        self.assertEqual(spec.draft_target_win_rate, 0.6)
        self.assertEqual(spec.draft_max_loss_streak, 3)

    def test_win_rate_floor_is_not_a_success_target(self):
        spec = t.parse_task_spec("协同对弈，胜率低于50%就停")
        self.assertEqual(spec.draft_min_win_rate, 0.5)
        self.assertIsNone(spec.draft_target_win_rate)
        self.assertEqual(spec.draft_min_games_for_rate, 8)

    def test_both_tasks_and_safety_sentences(self):
        spec = t.parse_task_spec(
            "两种都练，连续3把没进前四就停，连续2把后二也停")
        self.assertEqual(spec.tasks, ["Chess", "DraftDuel"])
        self.assertEqual(spec.chess_max_non_top4_streak, 3)
        self.assertEqual(spec.chess_max_bottom_rank_streak, 2)

    def test_stop_and_status_intents(self):
        self.assertEqual(t.parse_task_spec("停止下棋").action, "stop")
        self.assertEqual(t.parse_task_spec("现在进度怎么样了").action, "status")

    def test_unknown_task_defaults_to_chess(self):
        spec = t.parse_task_spec("刷 3 把")
        self.assertEqual(spec.tasks, ["Chess"])
        self.assertEqual(spec.max_games, 3)


class PolicyTests(unittest.TestCase):
    def policy(self):
        return t.ac.default_policy()

    def test_apply_disables_unrequested_mode_and_sets_limits(self):
        spec = t.parse_task_spec(
            "百鬼棋局 5 把，最多 30 分钟，平均名次不超过 5.5")
        out = t.apply_spec(spec, self.policy())
        self.assertTrue(out["chess"]["enabled"])
        self.assertFalse(out["draft"]["enabled"])
        self.assertEqual(out["task_order"], ["Chess"])
        self.assertEqual(out["chess"]["max_games"], 5)
        self.assertEqual(out["limits"]["max_session_minutes"], 30)
        self.assertEqual(out["chess"]["max_avg_rank"], 5.5)
        self.assertTrue(out["one_shot_only"])

    def test_draft_floor_is_written_to_policy(self):
        spec = t.parse_task_spec("协同对弈，胜率低于55%就停")
        out = t.apply_spec(spec, self.policy())
        self.assertEqual(out["draft"]["min_win_rate"], 0.55)
        self.assertFalse(out["chess"]["enabled"])

    def test_plan_states_one_shot_and_grace(self):
        spec = t.parse_task_spec("百鬼棋局 2 把，进前四 1 次")
        lines = t.plan_lines(spec, self.policy())
        text = "\n".join(lines)
        self.assertIn("一次性授权", text)
        self.assertIn("不会回落到夜间窗口", text)
        self.assertIn("绝不打断", text)
        self.assertIn("前四", text)


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.policy_path = Path(self.temp.name) / "policy.json"
        self.state_path = Path(self.temp.name) / "state.json"
        t.ac.save_json(self.policy_path, t.ac.default_policy())
        t.ac.save_state({"session": None}, self.state_path)

    def tearDown(self):
        self.temp.cleanup()

    def test_dry_run_writes_nothing(self):
        spec = t.parse_task_spec("百鬼棋局 3 把")
        before = self.policy_path.read_text(encoding="utf-8")
        with mock.patch.object(t, "_oas_active_task", return_value="Chess"):
            out = io.StringIO()
            with redirect_stdout(out):
                code = t.execute_spec(
                    spec, policy_path=self.policy_path,
                    state_path=self.state_path, dry_run=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.policy_path.read_text(encoding="utf-8"), before)
        self.assertIn("不会打断", out.getvalue())

    def test_execute_writes_one_shot_window_and_keeps_session(self):
        spec = t.parse_task_spec(
            "协同对弈赢2把，最多20分钟，胜率低于50%就停")
        with mock.patch.object(t, "_oas_active_task", return_value=None), \
                mock.patch.object(t, "_ensure_supervisor") as ensure, \
                redirect_stdout(io.StringIO()):
            code = t.execute_spec(
                spec, policy_path=self.policy_path,
                state_path=self.state_path, dry_run=False)
        self.assertEqual(code, 0)
        policy = json.loads(self.policy_path.read_text(encoding="utf-8"))
        self.assertTrue(policy["enabled"])
        self.assertTrue(policy["one_shot_only"])
        self.assertEqual(policy["task_order"], ["DraftDuel"])
        self.assertEqual(policy["draft"]["max_games"], 2)
        self.assertEqual(policy["draft"]["min_win_rate"], 0.5)
        self.assertEqual(policy["limits"]["max_session_minutes"], 20)
        ensure.assert_called_once()

    def test_stop_dry_run_does_not_disable_live_policy(self):
        spec = t.parse_task_spec("停止下棋")
        before = self.policy_path.read_text(encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            code = t.execute_spec(
                spec, policy_path=self.policy_path,
                state_path=self.state_path, dry_run=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.policy_path.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
