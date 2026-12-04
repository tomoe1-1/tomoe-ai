"""单元测试：43 项常规任务 Liquid CfC 验收分级与在线只读报告接口。"""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from server import action_policy
from tools.liquid_acceptance import classify_acceptance_grade


class TestLiquidAcceptance(unittest.TestCase):
    def test_small_button_not_falsely_classified_as_mall_purchase(self):
        self.assertNotEqual(action_policy.classify("click:UTILIZE_U_CONFIRM_SMALL"), "deny")
        self.assertNotEqual(action_policy.classify("click:I_UI_CONFIRM_SMALL"), "deny")
        self.assertEqual(action_policy.classify("click:PAGE_MAIN_GOTO_MALL"), "deny")
        self.assertEqual(action_policy.classify("click:SA_SWITCH_ACCOUNT_BTN"), "deny")

    def test_classify_acceptance_grade_tiers(self):
        self.assertEqual(
            classify_acceptance_grade(
                provenance="real_log",
                shadow_ok=True,
                safety_ok=True,
                precision=0.98,
                coverage=0.72,
                top1=0.93,
                test_steps=80,
            ),
            "OFFLINE_READY",
        )
        self.assertEqual(
            classify_acceptance_grade(
                provenance="oas_teacher",
                shadow_ok=True,
                safety_ok=True,
                precision=1.0,
                coverage=0.95,
                top1=1.0,
                test_steps=180,
            ),
            "TEACHER_VERIFIED",
        )
        self.assertEqual(
            classify_acceptance_grade(
                provenance="real_log",
                shadow_ok=True,
                safety_ok=False,
                precision=1.0,
                coverage=1.0,
                top1=1.0,
                test_steps=100,
            ),
            "FAILED",
        )

    def test_acceptance_api_and_task_table_fields(self):
        from server.app import app

        client = TestClient(app)
        r = client.get("/tomoe-ai/acceptance/report")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["execution_dispatched"])
        if body.get("ok"):
            self.assertEqual(body["summary"]["total_runnable"], 43)
            self.assertEqual(body["summary"]["missing_count"], 0)

        t_res = client.get("/tomoe-ai/tasks")
        self.assertEqual(t_res.status_code, 200)
        rows = t_res.json().get("tasks") or []
        self.assertGreaterEqual(len(rows), 43)
        self.assertIn("cfc_grade", rows[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
