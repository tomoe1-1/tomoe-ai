"""action_policy + explorer 离线回归测试。

运行（F:/tomoe-ai 下）：
    & .stackvenv-313/Scripts/python.exe -m unittest server.test_explorer -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    from server import action_policy, explorer
except ModuleNotFoundError:
    import action_policy
    import explorer


class ActionPolicyTests(unittest.TestCase):
    def test_payment_and_gacha_denied(self):
        for t in ["I_S_BUY_UP", "click:PAGE_MAIN_GOTO_MALL", "I_SUMMON",
                  "I_TICKET_BUY", "I_S_TOKEN_PAY", "I_S_SUMMON_TO_SHRINE"]:
            self.assertEqual(action_policy.classify(t), "deny", t)
            self.assertFalse(action_policy.is_safe(t), t)

    def test_safe_navigation_allowed(self):
        for t in ["I_AREA_BOSS", "UI_UI_BACK_YELLOW", "I_REWARDS_GET",
                  "I_OROCHI_FIRE", "back"]:
            self.assertEqual(action_policy.classify(t), "allow", t)
            self.assertTrue(action_policy.is_safe(t), t)

    def test_fail_closed_unknown_and_empty(self):
        self.assertEqual(action_policy.classify("UNKNOWN_X"), "unknown")
        self.assertFalse(action_policy.is_safe("UNKNOWN_X"))  # 默认不放行
        self.assertTrue(action_policy.is_safe("UNKNOWN_X", allow_unknown=True))
        self.assertEqual(action_policy.classify(None), "deny")

    def test_deny_priority_over_allow(self):
        # 含付费关键词即便也含 GOTO 也必须 deny
        self.assertEqual(action_policy.classify("GOTO_MALL_BUY"), "deny")

    def test_filter_targets_audit(self):
        safe, rejected = action_policy.filter_targets(
            ["I_AREA_BOSS", "I_S_BUY_UP", "UNKNOWN_X"])
        self.assertEqual(safe, ["I_AREA_BOSS"])
        self.assertEqual(len(rejected), 2)
        self.assertEqual(rejected[0]["reason"], "purchase")


class ExplorerTests(unittest.TestCase):
    def test_build_filters_unsafe_and_marks_no_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            ev = Path(td) / "events.jsonl"
            ev.write_text("\n".join(json.dumps(x) for x in [
                {"type": "action", "tag": "I_AREA_BOSS", "page": "page_main", "ts": 1},
                {"type": "action", "tag": "I_S_BUY_UP", "ts": 2},
                {"type": "done", "ts": 3},
            ]), encoding="utf-8")
            traj = explorer.build_trajectory(ev, "AreaBoss", record=False)
            self.assertEqual(traj["step_count"], 2)
            self.assertEqual(traj["safe_step_count"], 1)
            self.assertEqual(len(traj["rejected"]), 1)
            self.assertFalse(traj["execution_dispatched"])

    def test_guide_empty_when_no_confirmed(self):
        # 不依赖真实数据：临时替换 DISCOVERY
        orig = explorer.discovery.CANDIDATES
        with tempfile.TemporaryDirectory() as td:
            explorer.discovery.CANDIDATES = Path(td) / "c.jsonl"
            try:
                self.assertEqual(explorer.guide(), [])
            finally:
                explorer.discovery.CANDIDATES = orig


if __name__ == "__main__":
    unittest.main()
