"""Unit tests for WantedQuests cooperation friend invitation in teacher_student."""
from __future__ import annotations

import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2

from server.teacher_student import HybridTeacherPolicy


def _ocr_item(text: str, x: int, y: int, w: int = 80, h: int = 24, roi_x: int = 90, roi_y: int = 40):
    rx, ry = x - roi_x, y - roi_y
    box = [[rx, ry], [rx + w, ry], [rx + w, ry + h], [rx, ry + h]]
    return types.SimpleNamespace(ocr_text=text, box=box, score=0.98)


def _fake_runner(coop_type: str = "Any", vip_name: str = ""):
    cfg = types.SimpleNamespace(
        cooperation_type=types.SimpleNamespace(value=coop_type),
        invite_friend_name=vip_name,
    )
    return types.SimpleNamespace(
        device=types.SimpleNamespace(image=None),
        get_config=lambda: cfg,
        I_UI_BACK_RED=object(),
        I_WQ_INVITE_ENSURE=object(),
        I_WQ_INVITE_CANCEL=object(),
        I_WQ_INVITE_DIFF_SVR=object(),
        I_WQ_INVITE_SELECTED=object(),
        I_WQ_FRIEND_1=object(),
        I_WQ_FRIEND_2=object(),
    )


def _st(last_changed=True):
    return types.SimpleNamespace(last_changed=last_changed)


class WantedCoopInviteTests(unittest.TestCase):
    def _make_policy(self, runner) -> HybridTeacherPolicy:
        p = HybridTeacherPolicy(
            "WantedQuests",
            config_name="tomoe2",
            enable_archive=False,
            enable_cfc=False,
            enable_reference_fallback=False,
            enable_web_reference=False,
        )
        p.live = types.SimpleNamespace(runner=runner)
        p._emit = lambda **kw: None
        return p

    def test_batch_invite_after_trace_and_no_loop(self):
        runner = _fake_runner(coop_type="Any", vip_name="")
        p = self._make_policy(runner)

        # 1. Board open with trace_enable + uninvited cooperation card -> trace first
        panel_ocr_untraced = [
            _ocr_item("悬赏封印", 560, 80, 140, 30),
            _ocr_item("邀请好友", 192, 399, 97, 27),
            _ocr_item("自己击败山童", 177, 430, 134, 26),
            _ocr_item("0/5", 220, 456, 40, 20),
            _ocr_item("一键追踪", 1140, 620, 90, 30),
        ]
        with patch.object(p, "_wq_panel_ocr_results", return_value=panel_ocr_untraced), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_UI_BACK_RED" in ns):
            act1 = p._handle_task_oas_lifecycle(_st(True), "page_wanted")
        self.assertEqual(act1[0], "click:C_WQ_TRACE_ENABLE")

        # 2. Board now traced ("取消追踪") + uninvited card -> click C_WQ_INVITE_OPEN
        panel_ocr_traced = [
            _ocr_item("悬赏封印", 560, 80, 140, 30),
            _ocr_item("邀请好友", 192, 399, 97, 27),
            _ocr_item("自己击败山童", 177, 430, 134, 26),
            _ocr_item("0/5", 220, 456, 40, 20),
            _ocr_item("取消追踪", 1140, 620, 90, 30),
        ]
        with patch.object(p, "_wq_panel_ocr_results", return_value=panel_ocr_traced), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_UI_BACK_RED" in ns):
            act2 = p._handle_task_oas_lifecycle(_st(True), "page_wanted")
        self.assertEqual(act2[0], "click:C_WQ_INVITE_OPEN")
        self.assertEqual(p._wq_invite_active_slot, 0)

        # 3. Invite modal opens with 3 online friends -> clicks each, then clicks I_WQ_INVITE_ENSURE
        modal_ocr = [
            _ocr_item("好友", 175, 95, 50, 25),
            _ocr_item("跨区", 285, 95, 50, 25),
            _ocr_item("晴明大人", 250, 200, 120, 28),
            _ocr_item("神乐同学", 540, 200, 120, 28),
            _ocr_item("源博雅", 250, 300, 120, 28),
            _ocr_item("取消", 250, 555, 80, 30),
            _ocr_item("确定", 520, 555, 80, 30),
        ]
        picks = []
        for step in range(4):
            with patch.object(p, "_wq_panel_ocr_results", return_value=modal_ocr), \
                 patch.object(p, "_rule_appears", side_effect=lambda *ns, _s=step: (
                     "I_WQ_INVITE_ENSURE" in ns
                     or "I_WQ_INVITE_CANCEL" in ns
                     or (_s >= 1 and "I_WQ_INVITE_SELECTED" in ns)
                 )):
                act = p._handle_task_oas_lifecycle(_st(True), "page_wanted")
                picks.append(act[0])
        self.assertEqual(picks, [
            "click:C_WQ_INVITE_FRIEND",
            "click:C_WQ_INVITE_FRIEND",
            "click:C_WQ_INVITE_FRIEND",
            "click:I_WQ_INVITE_ENSURE",
        ])
        self.assertIn(0, p._wq_invited_slots)

        # 4. Back on page_wanted -> slot 0 already invited, closes panel to go to exploration
        with patch.object(p, "_wq_panel_ocr_results", return_value=panel_ocr_traced), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_UI_BACK_RED" in ns):
            act_close = p._handle_task_oas_lifecycle(_st(True), "page_wanted")
        self.assertEqual(act_close[0], "click:I_UI_BACK_RED")
        self.assertEqual(p._wq_phase, "goto_exploration")

    def test_vip_friend_switches_to_cross_server_then_confirms(self):
        runner = _fake_runner(coop_type="Any", vip_name="tomoe小号")
        p = self._make_policy(runner)
        p._wq_invite_active_slot = 0

        same_svr_ocr = [
            _ocr_item("好友", 175, 95, 50, 25),
            _ocr_item("跨区", 285, 95, 50, 25),
            _ocr_item("路人甲", 250, 200, 120, 28),
            _ocr_item("确定", 520, 555, 80, 30),
        ]
        with patch.object(p, "_wq_panel_ocr_results", return_value=same_svr_ocr), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: any(n in ns for n in ("I_WQ_INVITE_ENSURE", "I_WQ_INVITE_DIFF_SVR"))):
            act1 = p._handle_task_oas_lifecycle(_st(True), None)
        self.assertEqual(act1[0], "click:I_WQ_INVITE_DIFF_SVR")

        diff_svr_ocr = [
            _ocr_item("好友", 175, 95, 50, 25),
            _ocr_item("跨区", 285, 95, 50, 25),
            _ocr_item("tomoe小号", 250, 200, 120, 28),
            _ocr_item("确定", 520, 555, 80, 30),
        ]
        with patch.object(p, "_wq_panel_ocr_results", return_value=diff_svr_ocr), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_WQ_INVITE_ENSURE" in ns):
            act2 = p._handle_task_oas_lifecycle(_st(True), None)
        self.assertEqual(act2[0], "click:C_WQ_INVITE_FRIEND")

        with patch.object(p, "_wq_panel_ocr_results", return_value=diff_svr_ocr), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: any(n in ns for n in ("I_WQ_INVITE_ENSURE", "I_WQ_INVITE_SELECTED"))):
            act3 = p._handle_task_oas_lifecycle(_st(True), None)
        self.assertEqual(act3[0], "click:I_WQ_INVITE_ENSURE")

    def test_no_invite_config_skips_invitation(self):
        runner = _fake_runner(coop_type="NoInvite", vip_name="")
        p = self._make_policy(runner)
        panel_ocr = [
            _ocr_item("悬赏封印", 560, 80, 140, 30),
            _ocr_item("邀请好友", 192, 399, 97, 27),
            _ocr_item("0/5", 220, 456, 40, 20),
            _ocr_item("取消追踪", 1140, 620, 90, 30),
        ]
        with patch.object(p, "_wq_panel_ocr_results", return_value=panel_ocr), \
             patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_UI_BACK_RED" in ns):
            act = p._handle_task_oas_lifecycle(_st(True), "page_wanted")
        self.assertEqual(act[0], "click:I_UI_BACK_RED")

    def test_real_live_frame_detects_invite_button(self):
        real_jpg = Path("F:/tomoe-ai/data/e2e_trajectories/WantedQuests/20261206-181032-74b3784e/frames/step_0001.jpg")
        if not real_jpg.is_file():
            self.skipTest("live frame not present")
        img_rgb = cv2.resize(cv2.cvtColor(cv2.imread(str(real_jpg)), cv2.COLOR_BGR2RGB), (1280, 720))
        runner = _fake_runner()
        runner.device.image = img_rgb
        p = self._make_policy(runner)
        with patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_UI_BACK_RED" in ns):
            info = p._wq_analyze_panel(runner)
        self.assertTrue(info["invite_boxes"], f"expected invite button on real live frame, got {info}")
        slot_idx, (bx, by, bw, bh) = info["invite_boxes"][0]
        self.assertEqual(slot_idx, 0)
        self.assertTrue(110 <= bx <= 200 and 380 <= by <= 430, (bx, by, bw, bh))

    def test_backrow_defer_does_not_deadlock_back_on_stray_secret_zones(self):
        from trace.live import LiveRunner

        live = LiveRunner.__new__(LiveRunner)
        live.task = "WantedQuests"
        live.runner = types.SimpleNamespace()
        live._wq_seal_click = 2
        live._kekkai_probe_appear = lambda *names: False

        self.assertFalse(
            live._backrow_should_defer("click:I_UI_BACK_YELLOW", types.SimpleNamespace(page="page_secret_zones"))
        )
        self.assertFalse(
            live._backrow_should_defer("click:I_UI_BACK_YELLOW", types.SimpleNamespace(page="page_exploration"))
        )
        self.assertTrue(
            live._backrow_should_defer("click:I_UI_BACK_RED", types.SimpleNamespace(page="page_wanted"))
        )
        self.assertTrue(
            live._backrow_should_defer("click:I_UI_BACK_YELLOW", types.SimpleNamespace(page="page_main"))
        )
        self.assertTrue(
            live._backrow_should_defer("click:I_UI_BACK_YELLOW", types.SimpleNamespace(page=None))
        )

    def test_stray_secret_zones_exits_immediately_via_modal_action(self):
        runner = _fake_runner()
        p = self._make_policy(runner)
        with patch.object(p, "_rule_appears", side_effect=lambda *ns: "I_UI_BACK_YELLOW" in ns):
            act = p._handle_task_oas_lifecycle(_st(True), "page_secret_zones")
        self.assertIsNotNone(act)
        self.assertEqual(act[0], "click:I_UI_BACK_YELLOW")
        self.assertEqual(act[2], "oas_modal_action")


if __name__ == "__main__":
    unittest.main()
