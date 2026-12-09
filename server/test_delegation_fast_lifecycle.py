"""Regression tests for Delegation fast deterministic lifecycle (2026-12-09 run 36dc0730)."""
import os
import sys
import types
import unittest
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from server.teacher_student import HybridTeacherPolicy  # noqa: E402

OAS = REPO / "oas_embedded"
STUCK_FRAME = Path(
    r"C:\Users\12296\.gemini\antigravity\brain\2b483bf4-340b-4913-8796-42bee5799875\scratch\tomoe2_stuck_now.png"
)


def _make_policy(visible_rules, *, image=None, done_appear=False, delegation_cfg=None, o_d_name=None):
    pol = HybridTeacherPolicy(
        task="Delegation",
        base_model=types.SimpleNamespace(
            actions=[],
            predict_one=lambda s: (None, 0.0),
        ),
        llm_callable=lambda msgs: (_ for _ in ()).throw(AssertionError("LLM must not be called")),
        enable_archive=False,
    )
    vis = set(visible_rules)
    cfg = types.SimpleNamespace(
        delegation=types.SimpleNamespace(
            delegation_config=delegation_cfg
            or types.SimpleNamespace(
                miyoshino_painting=True,
                bird_feather=False,
                find_earring=False,
                cat_boss=False,
                miyoshino=True,
                strange_trace=False,
            )
        )
    )
    runner = types.SimpleNamespace(
        config=cfg,
        device=types.SimpleNamespace(image=image, click_record_clear=lambda: None),
        O_D_DONE="O_D_DONE",
        O_D_NAME=o_d_name,
        ocr_appear=lambda rule: bool(done_appear) if rule == "O_D_DONE" else False,
        appear=lambda r: False,
    )
    live = types.SimpleNamespace(
        runner=runner,
        task="Delegation",
        stats={},
        _emit=lambda **kw: None,
    )
    pol.bind_live_runner(live)
    pol._rule_appears = lambda *names: any(n in vis for n in names)
    pol._unban_labels = lambda *args, **kwargs: None
    pol._clear_device_click_history = lambda: None
    return pol, runner, vis


class DelegationFastLifecycleTests(unittest.TestCase):
    def test_empty_configured_missions_returns_courtyard_immediately_without_llm(self):
        fake_ocr = types.SimpleNamespace(keyword="", ocr_full=lambda img: (0, 0, 0, 0))
        pol, _, _ = _make_policy(
            {"I_UI_BACK_YELLOW", "I_REWARDS_MIN"},
            image="dummy_img",
            done_appear=False,
            o_d_name=fake_ocr,
        )
        state = types.SimpleNamespace(last_changed=True)
        res = pol._handle_task_oas_lifecycle(state, "page_delegation")
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol._cr.trigger_reason, "nothing_to_do")

    def test_completed_row_takes_priority_over_nothing_to_do(self):
        fake_ocr = types.SimpleNamespace(keyword="", ocr_full=lambda img: (0, 0, 0, 0))
        pol, _, _ = _make_policy(
            {"I_UI_BACK_YELLOW", "I_REWARDS_MIN"},
            image="dummy_img",
            done_appear=True,
            o_d_name=fake_ocr,
        )
        state = types.SimpleNamespace(last_changed=True)
        res = pol._handle_task_oas_lifecycle(state, "page_delegation")
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "click:DELEGATION_COMPLETED_ROW")

    def test_configured_mission_dispatch_and_already_in_delegation_back(self):
        if str(OAS) not in sys.path:
            sys.path.append(str(OAS))
        fake_ocr = types.SimpleNamespace(
            keyword="",
            ocr_full=lambda img: (1168, 272, 65, 22) if fake_ocr.keyword == "猫老大" else (0, 0, 0, 0),
        )
        cfg = types.SimpleNamespace(
            miyoshino_painting=False,
            bird_feather=False,
            find_earring=False,
            cat_boss=True,
            miyoshino=False,
            strange_trace=False,
        )
        pol, runner, vis = _make_policy(
            {"I_UI_BACK_YELLOW", "I_REWARDS_MIN"},
            image="dummy_img",
            done_appear=False,
            delegation_cfg=cfg,
            o_d_name=fake_ocr,
        )
        state = types.SimpleNamespace(last_changed=True)

        # 1. Finds 猫老大 and binds DELEGATION_TARGET_ROW
        r1 = pol._handle_task_oas_lifecycle(state, "page_delegation")
        self.assertEqual(r1[0], "click:DELEGATION_TARGET_ROW")
        self.assertEqual(runner.DELEGATION_TARGET_ROW.roi_front, (1168, 272, 65, 22))

        # 2. Clicks 委派式神 (I_D_CONFIRM)
        vis.clear()
        vis.add("I_D_CONFIRM")
        self.assertEqual(pol._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:I_D_CONFIRM")

        # 3. Enters shikigami picker (I_D_START without I_D_SELECT_1 -> C_D_ALL -> C_D_5 -> I_D_START)
        vis.clear()
        vis.add("I_D_START")
        self.assertEqual(pol._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:C_D_ALL")
        vis.add("I_D_SELECT_1")
        self.assertEqual(pol._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:C_D_5")
        self.assertEqual(pol._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:I_D_START")

        # 4. Back on page_delegation: 猫老大 already tried -> returns courtyard with reason="dispatched"
        vis.clear()
        vis.update({"I_UI_BACK_YELLOW", "I_REWARDS_MIN"})
        r_end = pol._handle_task_oas_lifecycle(state, "page_delegation")
        self.assertEqual(r_end[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol._cr.trigger_reason, "dispatched")

        # 5. Separate run: I_D_BACK (already in delegation) marks keyword tried -> returns nothing_to_do
        pol2, _, vis2 = _make_policy(
            {"I_UI_BACK_YELLOW", "I_REWARDS_MIN"},
            image="dummy_img",
            done_appear=False,
            delegation_cfg=cfg,
            o_d_name=fake_ocr,
        )
        self.assertEqual(pol2._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:DELEGATION_TARGET_ROW")
        vis2.clear()
        vis2.add("I_D_BACK")
        self.assertEqual(pol2._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:I_D_BACK")
        vis2.clear()
        vis2.update({"I_UI_BACK_YELLOW", "I_REWARDS_MIN"})
        self.assertEqual(pol2._handle_task_oas_lifecycle(state, "page_delegation")[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol2._cr.trigger_reason, "nothing_to_do")

    @unittest.skipUnless(STUCK_FRAME.is_file(), "live 36dc0730 screenshot not available")
    def test_real_36dc0730_screenshot_matches_config_and_exits_instantly(self):
        if str(OAS) not in sys.path:
            sys.path.append(str(OAS))
        orig_cwd = os.getcwd()
        os.chdir(str(OAS))
        try:
            from tasks.Delegation.assets import DelegationAssets

            img = cv2.cvtColor(cv2.imread(str(STUCK_FRAME)), cv2.COLOR_BGR2RGB)
            # 1) User's tomoe2 config (only 画 & 接送): exits immediately with nothing_to_do
            pol, _, _ = _make_policy(
                {"I_UI_BACK_YELLOW", "I_REWARDS_MIN"},
                image=img,
                done_appear=False,
                o_d_name=DelegationAssets.O_D_NAME,
            )
            res = pol._handle_task_oas_lifecycle(types.SimpleNamespace(last_changed=True), "page_delegation")
            self.assertEqual(res[0], "click:I_UI_BACK_YELLOW")
            self.assertEqual(pol._cr.trigger_reason, "nothing_to_do")

            # 2) If cat_boss enabled: locates 猫老大 row directly on real screenshot
            cfg_cat = types.SimpleNamespace(
                miyoshino_painting=False,
                bird_feather=False,
                find_earring=False,
                cat_boss=True,
                miyoshino=False,
                strange_trace=False,
            )
            pol_cat, runner_cat, _ = _make_policy(
                {"I_UI_BACK_YELLOW", "I_REWARDS_MIN"},
                image=img,
                done_appear=False,
                delegation_cfg=cfg_cat,
                o_d_name=DelegationAssets.O_D_NAME,
            )
            res_cat = pol_cat._handle_task_oas_lifecycle(types.SimpleNamespace(last_changed=True), "page_delegation")
            self.assertEqual(res_cat[0], "click:DELEGATION_TARGET_ROW")
            rx, ry, rw, rh = runner_cat.DELEGATION_TARGET_ROW.roi_front
            self.assertTrue(1100 <= rx <= 1250 and 240 <= ry <= 320, f"unexpected 猫老大 ROI: {(rx, ry, rw, rh)}")
        finally:
            os.chdir(orig_cwd)

    def test_mystery_shop_exits_stray_exploration_page_without_llm(self):
        """Regression for 2026-12-09 c15f3a52: MysteryShop stranded on page_exploration exits immediately."""
        pol = HybridTeacherPolicy(
            task="MysteryShop",
            base_model=types.SimpleNamespace(actions=[], predict_one=lambda s: (None, 0.0)),
            llm_callable=lambda msgs: (_ for _ in ()).throw(AssertionError("LLM must not be called")),
            enable_archive=False,
        )
        vis = {"I_E_EXIT_CONFIRM", "I_UI_BACK_YELLOW"}
        runner = types.SimpleNamespace(
            config=types.SimpleNamespace(),
            device=types.SimpleNamespace(image=None, click_record_clear=lambda: None),
            appear=lambda r: False,
        )
        live = types.SimpleNamespace(runner=runner, task="MysteryShop", stats={}, _emit=lambda **kw: None)
        pol.bind_live_runner(live)
        pol._rule_appears = lambda *names: any(n in vis for n in names)
        pol._unban_labels = lambda *args, **kwargs: None
        pol._clear_device_click_history = lambda: None

        state = types.SimpleNamespace(last_changed=True)
        res = pol._handle_task_oas_lifecycle(state, "page_exploration")
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "click:I_E_EXIT_CONFIRM")

        # Once back on page_main, enters mall directly
        vis.clear()
        vis.add("I_MAIN_GOTO_MALL")
        res2 = pol._handle_task_oas_lifecycle(state, "page_main")
        self.assertEqual(res2[0], "click:I_MAIN_GOTO_MALL")

        # Inside MysteryShop sub-page (page=None) with I_MS_SHARE visible: returns immediately (no LLM/no spend)
        vis.clear()
        vis.update({"I_MS_SHARE", "I_UI_BACK_YELLOW"})
        res3 = pol._handle_task_oas_lifecycle(state, None)
        self.assertIsNotNone(res3)
        self.assertEqual(res3[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(pol._cr.trigger_reason, "target_checked_returned")


if __name__ == "__main__":
    unittest.main()
