"""单元测试：OAS 日志+源码+教师带教蒸馏器（teacher_distill_oas.py）。"""
from __future__ import annotations

import unittest

from server import action_policy
from server.oas_knowledge import EXCLUDED_PORTAL_ASSETS, resolve_oas_root
from tools.teacher_distill_oas import (
    DEFAULT_TEACHER_TASKS,
    OAS_TEACHER_BLUEPRINTS,
    load_oas_asset_catalog,
)


class TestTeacherDistillBlueprints(unittest.TestCase):
    def test_all_blueprint_targets_match_real_oas_assets_and_action_policy(self):
        oas_root = resolve_oas_root()
        for task in DEFAULT_TEACHER_TASKS:
            self.assertIn(task, OAS_TEACHER_BLUEPRINTS, f"missing blueprint for {task}")
            catalog = load_oas_asset_catalog(oas_root, task)
            for variant in OAS_TEACHER_BLUEPRINTS[task]:
                self.assertGreaterEqual(len(variant), 4)
                for page, target, _ in variant:
                    self.assertTrue(page.startswith("page_"), f"bad page {page} in {task}")
                    self.assertNotEqual(
                        action_policy.classify(target),
                        "deny",
                        f"denied target {target} in {task}",
                    )
                    self.assertNotIn(target, EXCLUDED_PORTAL_ASSETS)
                    self.assertIn(
                        target,
                        catalog,
                        f"target {target} for {task} not found in OAS assets catalog",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
