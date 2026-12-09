"""Regression tests for DailyTrifles 2026-12-09 maintenance-day failures (run 24ce24ff):

1. one_summon: SSR event promo screen (召唤活动 / 前往召唤) overlaid over page_summon.
2. courtyard_affairs: dimmed transition frames after receipt + 2-layer milestone fortune card (第2065签).
3. pickup_email: multi-layer post-claim chain (获得第337款头像框 -> 获得奖励 -> 获得插画 -> 是否立即启用 -> drained).
"""
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OAS = REPO / "oas_embedded"
if str(OAS) not in sys.path:
    sys.path.insert(0, str(OAS))

from module.atom.click import RuleClick  # noqa: E402
from module.base.action_result import ActionStatus  # noqa: E402
from module.exception import TaskRecoveryFailed  # noqa: E402
from tasks.Component.Summon import summon as summon_mod  # noqa: E402
from tasks.DailyTrifles import courtyard_claim as cc  # noqa: E402
from tasks.DailyTrifles import mail_confirm as mc  # noqa: E402
from tasks.DailyTrifles import mail_illustration as mi  # noqa: E402
from tasks.DailyTrifles.assets import DailyTriflesAssets  # noqa: E402
from tasks.GlobalGame.assets import GlobalGameAssets  # noqa: E402

FRAMES_24CE = REPO / "data" / "e2e_trajectories" / "DailyTrifles" / "20261209-090359-d1f4c69e" / "frames"
FRAMES_TAKO_WH = REPO / "data" / "e2e_trajectories" / "Tako" / "20261209-094632-5d6ade61" / "frames"


def _load_frame(name: str, folder: Path = FRAMES_24CE) -> np.ndarray:
    bgr = cv2.imread(str(folder / name))
    assert bgr is not None, f"missing frame {folder / name}"
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (1280, 720))


class _RealMailTask:
    """Minimal real-image task harness exercising confirm_mail_once guards and transitions."""

    I_HARVEST_MAIL_CONFIRM = DailyTriflesAssets.I_HARVEST_MAIL_CONFIRM
    I_HARVEST_MAIL_ALL = DailyTriflesAssets.I_HARVEST_MAIL_ALL
    I_READ_ALL_MAIL = DailyTriflesAssets.I_READ_ALL_MAIL
    I_UI_REWARD = GlobalGameAssets.I_UI_REWARD
    I_UI_REWARD_NEW = GlobalGameAssets.I_UI_REWARD_NEW
    C_UI_REWARD = GlobalGameAssets.C_UI_REWARD

    def __init__(self, frames, *, drained_idx: int):
        self._frames = frames
        self._idx = 0
        self._drained_idx = drained_idx
        self.clicks = []
        guard = types.SimpleNamespace(task=self, device=None, _entered=True, command="DailyTrifles")
        self.device = types.SimpleNamespace(
            image=frames[0],
            image_frame_id=1,
            _mail_preview_confirm_pending=None,
            _task_flow_guard=guard,
            _handling_invitation=False,
            _await_recovery_frame=False,
            _escape_generation=0,
            _accepted_invitation_generation=0,
            performance=types.SimpleNamespace(timeout=lambda s: s),
        )
        guard.device = self.device

    def screenshot(self):
        self.device.image_frame_id += 1
        self.device.image = self._frames[self._idx]
        return self.device.image

    def appear(self, target, threshold=None):
        img = self.device.image
        if target is self.I_UI_REWARD:
            return bool(
                self.I_UI_REWARD.match(img, threshold=threshold)
                or self.I_UI_REWARD_NEW.match(img)
            )
        if target is self.I_HARVEST_MAIL_ALL and self._idx == self._drained_idx:
            # Simulate drained mailbox (step_0013 without harvest button).
            return False
        return bool(target.match(img, threshold=threshold))

    def click_result(self, control, before_dispatch=None, prepare_confirmation=False):
        x, y, w, h = control.roi_front
        pt = (int(x + w // 2), int(y + h // 2))
        if before_dispatch is not None and not before_dispatch(pt):
            return types.SimpleNamespace(status=ActionStatus.BLOCKED)
        self.clicks.append(getattr(control, "name", str(control)))
        if self._idx < len(self._frames) - 1:
            self._idx += 1
        return types.SimpleNamespace(status=ActionStatus.DISPATCHED)

    def verify_action_result(self, receipt, condition, controls, evidence="", timeout=12):
        stable = 0
        for _ in range(6):
            self.screenshot()
            if condition():
                stable += 1
                if stable >= 2:
                    return types.SimpleNamespace(
                        status=ActionStatus.VERIFIED,
                        after=types.SimpleNamespace(frame_id=self.device.image_frame_id),
                    )
            else:
                stable = 0
        raise TaskRecoveryFailed(f"Action postcondition not reached: {evidence}")


@unittest.skipUnless((FRAMES_24CE / "step_0018.jpg").is_file(), "24ce24ff live frames not available")
class DailyTriflesMaintenancePopupsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_cwd = os.getcwd()
        os.chdir(str(OAS))

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._orig_cwd)

    def test_summon_event_promo_detection_and_summon_one_recovery(self):
        im_main = _load_frame("step_0000.jpg")
        im_promo1 = _load_frame("step_0001.jpg")
        im_promo2 = _load_frame("step_0002.jpg")
        im_summon = _load_frame("step_0003.jpg")

        self.assertFalse(summon_mod.is_summon_event_promo(im_main))
        self.assertTrue(summon_mod.is_summon_event_promo(im_promo1))
        self.assertTrue(summon_mod.is_summon_event_promo(im_promo2))
        self.assertFalse(summon_mod.is_summon_event_promo(im_summon))

        # End-to-end Summon.summon_one starts on 召唤活动 promo, exits via yellow back to page_summon.
        state = {"idx": 0}
        frames = [im_promo1, im_summon]
        clicks = []

        class _FakeSummon(summon_mod.Summon):
            I_UI_BACK_YELLOW = GlobalGameAssets.I_UI_BACK_YELLOW

            def __init__(self):
                self.device = types.SimpleNamespace(image=frames[0])
                self.O_ONE_TICKET = types.SimpleNamespace(ocr=lambda img: "0")

            def screenshot(self):
                self.device.image = frames[state["idx"]]
                return self.device.image

            def appear(self, target, interval=None, threshold=None):
                return bool(target.match(self.device.image))

            def appear_then_click(self, target, interval=None):
                if target.match(self.device.image):
                    clicks.append(getattr(target, "name", "back"))
                    state["idx"] = min(state["idx"] + 1, len(frames) - 1)
                    return True
                return False

        runner = _FakeSummon()
        with mock.patch.object(summon_mod.time, "sleep", return_value=None):
            runner.summon_one()
        self.assertEqual(len(clicks), 1)
        self.assertEqual(state["idx"], 1)

    def test_courtyard_milestone_two_layer_sign_and_dimmed_transition(self):
        im_receipt = _load_frame("step_0007.jpg")
        im_dim = np.zeros((720, 1280, 3), dtype=np.uint8)
        im_sign1 = _load_frame("step_0008.jpg")
        im_sign2 = _load_frame("step_0009.jpg")
        im_receipt2 = _load_frame("step_0010.jpg")
        im_clean = _load_frame("step_0011.jpg")

        # Timeline: 2x receipt -> click -> 6x dimmed transition (not courtyard_affairs!) ->
        # 2x sign layer 1 -> click -> 2x sign layer 2 -> click ->
        # 2x re-exposed receipt -> click -> 3x clean page_courtyard_affairs.
        stages = [
            [im_receipt] * 3,
            [im_dim] * 6 + [im_sign1] * 3,
            [im_sign2] * 3,
            [im_receipt2] * 3,
            [im_clean] * 5,
        ]
        cursor = {"stage": 0, "pos": -1}
        clicks = []
        successes = []

        dev = types.SimpleNamespace(
            _escape_generation=0,
            image_frame_id=0,
            image=None,
            performance=types.SimpleNamespace(timeout=lambda s: s),
            confirm_control_progress=lambda names: None,
        )

        def _click(x, y, control_name=""):
            clicks.append(control_name)
            cursor["stage"] = min(cursor["stage"] + 1, len(stages) - 1)
            cursor["pos"] = -1
            return True

        dev.click = _click

        class _Task:
            I_CHECK_COURTYARD_AFFAIRS = DailyTriflesAssets.I_CHECK_COURTYARD_AFFAIRS

            def __init__(self):
                self.device = dev

            def screenshot(self):
                dev.image_frame_id += 1
                seq = stages[cursor["stage"]]
                cursor["pos"] = min(cursor["pos"] + 1, len(seq) - 1)
                dev.image = seq[cursor["pos"]]
                return dev.image

            def appear(self, rule):
                return bool(rule.match(dev.image))

        with mock.patch.object(cc, "sleep", return_value=None):
            handled = cc.close_courtyard_claim_popups(_Task(), on_success=lambda: successes.append(1))
        self.assertTrue(handled)
        self.assertEqual(
            clicks,
            [
                "COURTYARD_RECEIPT_CLOSE",
                "COURTYARD_SIGN_CLOSE",
                "COURTYARD_SIGN_CLOSE",
                "COURTYARD_RECEIPT_CLOSE",
            ],
        )
        self.assertEqual(successes, [1])

    def test_courtyard_stuck_unchanged_sign_never_replayed(self):
        im_sign1 = _load_frame("step_0008.jpg")
        clicks = []
        dev = types.SimpleNamespace(
            _escape_generation=0,
            image_frame_id=0,
            image=None,
            performance=types.SimpleNamespace(timeout=lambda s: s),
            click=lambda x, y, control_name="": (clicks.append(control_name) or True),
            confirm_control_progress=lambda names: None,
        )
        task = types.SimpleNamespace(
            device=dev,
            I_CHECK_COURTYARD_AFFAIRS=DailyTriflesAssets.I_CHECK_COURTYARD_AFFAIRS,
            appear=lambda rule: bool(rule.match(dev.image)),
        )

        def _shot():
            dev.image_frame_id += 1
            dev.image = im_sign1

        task.screenshot = _shot
        with mock.patch.object(cc, "sleep", return_value=None):
            with self.assertRaises(TaskRecoveryFailed):
                cc.close_courtyard_claim_popups(task)
        self.assertEqual(clicks, ["COURTYARD_SIGN_CLOSE"])

    def test_mail_post_claim_full_maintenance_chain_on_real_frames(self):
        im_confirm = _load_frame("step_0014.jpg")
        im_showcase = _load_frame("step_0015.jpg")
        im_reward = _load_frame("step_0016.jpg")
        im_illus = _load_frame("step_0017.jpg")
        im_enable = _load_frame("step_0018.jpg")
        im_mailbox = _load_frame("step_0013.jpg")

        # Unit detector assertions on real frames
        self.assertEqual(mc.preview_state(im_confirm), "full")
        self.assertEqual(mi.illustration_state(im_illus), "full")
        self.assertEqual(mi.illustration_state(im_mailbox), "none")
        self.assertEqual(mi.illustration_state(im_enable), "none")

        cancel_roi = mc.enable_prompt_cancel_roi(im_enable)
        self.assertIsNotNone(cancel_roi)
        cx = cancel_roi[0] + cancel_roi[2] // 2
        cy = cancel_roi[1] + cancel_roi[3] // 2
        self.assertTrue(440 <= cx <= 610 and 405 <= cy <= 470, f"unexpected cancel center ({cx},{cy})")
        self.assertIsNone(mc.enable_prompt_cancel_roi(im_mailbox))
        self.assertIsNone(mc.enable_prompt_cancel_roi(im_confirm))
        self.assertIsNone(mc.enable_prompt_cancel_roi(im_showcase))

        # Confirm _drained is False on step_0018 even though I_READ_ALL_MAIL matches behind the modal
        enable_task = _RealMailTask([im_enable], drained_idx=0)
        self.assertFalse(mc._drained(enable_task))

        # Full end-to-end confirm_mail_once replay across all 4 post-claim overlays -> drained mailbox
        frames = [im_confirm, im_showcase, im_reward, im_illus, im_enable, im_mailbox]
        task = _RealMailTask(frames, drained_idx=len(frames) - 1)
        with mock.patch.object(mc, "sleep", return_value=None):
            ok = mc.confirm_mail_once(task)

        self.assertTrue(ok)
        self.assertIsNone(task.device._mail_preview_confirm_pending)
        self.assertEqual(
            task.clicks,
            [
                "MAIL_PREVIEW_CONFIRM_ONCE",
                "MAIL_SHOWCASE_CLOSE",
                GlobalGameAssets.C_UI_REWARD.name,
                "MAIL_ILLUSTRATION_DISMISS_ONCE",
                "MAIL_ENABLE_PROMPT_CANCEL",
            ],
        )

    @unittest.skipUnless((FRAMES_TAKO_WH / "step_0004.jpg").is_file(), "wanhua live frames not available")
    def test_courtyard_wanhua_pack_opening_chain_on_real_frames(self):
        """Regression for 2026-12-09 09:41 (7b2b556e): 领取万华牌 -> 开启万华牌(跳过) -> 获得万华牌(X) -> 领取成功 -> 庭院事务."""
        im_receipt1 = _load_frame("step_0003.jpg", FRAMES_TAKO_WH)
        im_wh_open = _load_frame("step_0001.jpg", FRAMES_TAKO_WH)
        im_wh_res = _load_frame("step_0002.jpg", FRAMES_TAKO_WH)
        im_receipt2 = _load_frame("step_0003.jpg", FRAMES_TAKO_WH)
        im_affairs = _load_frame("step_0004.jpg", FRAMES_TAKO_WH)

        p_open = cc.courtyard_claim_popup(im_wh_open)
        self.assertIsNotNone(p_open)
        self.assertEqual(p_open[0], "wanhua_open")
        self.assertTrue(1150 <= p_open[1][0] <= 1245 and 20 <= p_open[1][1] <= 75, f"bad skip pt: {p_open}")

        p_res = cc.courtyard_claim_popup(im_wh_res)
        self.assertIsNotNone(p_res)
        self.assertEqual(p_res[0], "wanhua_result")
        self.assertTrue(1140 <= p_res[1][0] <= 1230 and 30 <= p_res[1][1] <= 95, f"bad close X pt: {p_res}")

        self.assertIsNone(cc.courtyard_claim_popup(im_affairs))

        stages = [
            [im_receipt1] * 3,
            [im_wh_open] * 3,
            [im_wh_res] * 3,
            [im_receipt2] * 3,
            [im_affairs] * 5,
        ]
        cursor = {"stage": 0, "pos": -1}
        clicks = []
        successes = []
        dev = types.SimpleNamespace(
            _escape_generation=0,
            image_frame_id=0,
            image=None,
            performance=types.SimpleNamespace(timeout=lambda s: s),
            confirm_control_progress=lambda names: None,
        )

        def _click(x, y, control_name=""):
            clicks.append(control_name)
            cursor["stage"] = min(cursor["stage"] + 1, len(stages) - 1)
            cursor["pos"] = -1
            return True

        dev.click = _click

        class _Task:
            I_CHECK_COURTYARD_AFFAIRS = DailyTriflesAssets.I_CHECK_COURTYARD_AFFAIRS

            def __init__(self):
                self.device = dev

            def screenshot(self):
                dev.image_frame_id += 1
                seq = stages[cursor["stage"]]
                cursor["pos"] = min(cursor["pos"] + 1, len(seq) - 1)
                dev.image = seq[cursor["pos"]]
                return dev.image

            def appear(self, rule):
                return bool(rule.match(dev.image))

        with mock.patch.object(cc, "sleep", return_value=None):
            handled = cc.close_courtyard_claim_popups(_Task(), on_success=lambda: successes.append(1))
        self.assertTrue(handled)
        self.assertEqual(
            clicks,
            [
                "COURTYARD_RECEIPT_CLOSE",
                "COURTYARD_WANHUA_OPEN_CLOSE",
                "COURTYARD_WANHUA_RESULT_CLOSE",
                "COURTYARD_RECEIPT_CLOSE",
            ],
        )
        self.assertEqual(successes, [1])


if __name__ == "__main__":
    unittest.main()
