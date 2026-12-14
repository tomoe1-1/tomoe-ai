import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OAS_ROOT = os.path.join(REPO_ROOT, "oas_embedded")
if OAS_ROOT not in sys.path:
    sys.path.insert(0, OAS_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from tasks.DailyTrifles import courtyard_claim, mail_confirm
from tasks.GameUi import recovery_exit


class _FakeOcrResult:
    def __init__(self, text, box=None):
        self.ocr_text = text
        self.box = box or [(20, 10), (70, 10), (70, 38), (20, 38)]


class _FakeOcr:
    def __init__(self, fn):
        self._fn = fn

    def detect_and_ocr(self, image):
        return self._fn(image)


def _dark_frame(marker=0):
    img = np.full((720, 1280, 3), 20, dtype=np.uint8)
    img[200:500, 300:900] = (marker * 37) % 250
    return img


class TestDailyTriflesWanhuaOverlay(unittest.TestCase):
    def test_wanhua_result_waits_for_close_cross_then_clicks_once(self):
        # State timeline across screenshots:
        #   0-1: receipt -> clicks COURTYARD_RECEIPT_CLOSE
        #   2-3: wanhua_open -> clicks COURTYARD_WANHUA_OPEN_CLOSE
        #   4-7: wanhua_result_wait (reveal animation, close X absent) -> MUST WAIT, NO CLICK
        #   8-9: wanhua_result (modal_close_point matches (1183, 66)) -> clicks (1183, 66)
        #   10-12: clean courtyard_affairs -> returns True
        states = [
            "receipt", "receipt",
            "wanhua_open", "wanhua_open",
            "wanhua_result_wait", "wanhua_result_wait", "wanhua_result_wait", "wanhua_result_wait",
            "wanhua_result", "wanhua_result",
            "clean", "clean", "clean",
        ]
        idx = {"n": 0}
        clicks = []
        confirmed = []

        class _Device:
            def __init__(self):
                self._escape_generation = 0
                self._accepted_invitation_generation = 0
                self.image_frame_id = 0
                self.image = _dark_frame(0)
                self.performance = SimpleNamespace(timeout=lambda s: s)

            def click(self, x, y, control_name=None):
                clicks.append((control_name, x, y, states[min(idx["n"] - 1, len(states) - 1)]))
                return True

            def confirm_control_progress(self, controls):
                confirmed.extend(controls)

        class _Task:
            def __init__(self):
                self.device = _Device()
                self.I_CHECK_COURTYARD_AFFAIRS = object()

            def screenshot(self):
                self.device.image_frame_id += 1
                self.device.image = _dark_frame(self.device.image_frame_id)
                idx["n"] += 1

            def appear(self, rule):
                cur = states[min(idx["n"] - 1, len(states) - 1)]
                return cur == "clean"

        def _fake_popup(_img):
            cur = states[min(idx["n"] - 1, len(states) - 1)]
            if cur == "receipt":
                return ("receipt", (640, 695))
            if cur == "wanhua_open":
                return ("wanhua_open", (1197, 49))
            if cur == "wanhua_result_wait":
                return ("wanhua_result_wait", None)
            if cur == "wanhua_result":
                return ("wanhua_result", (1183, 66))
            return None

        task = _Task()
        on_success_called = []
        with mock.patch.object(courtyard_claim, "courtyard_claim_popup", side_effect=_fake_popup), \
             mock.patch.object(courtyard_claim, "sleep", return_value=None):
            ok = courtyard_claim.close_courtyard_claim_popups(
                task, on_success=lambda: on_success_called.append(True)
            )

        self.assertTrue(ok)
        self.assertEqual(on_success_called, [True])
        self.assertEqual(
            [(c[0], c[1], c[2]) for c in clicks],
            [
                ("COURTYARD_RECEIPT_CLOSE", 640, 695),
                ("COURTYARD_WANHUA_OPEN_CLOSE", 1197, 49),
                ("COURTYARD_WANHUA_RESULT_CLOSE", 1183, 66),
            ],
        )
        # Ensure no click fired during wanhua_result_wait
        self.assertNotIn("wanhua_result_wait", [c[3] for c in clicks])

    def test_wanhua_popup_returns_wait_before_cross_and_uses_modal_close_point(self):
        frame = _dark_frame(1)
        fake_title = _FakeOcr(lambda _img: [_FakeOcrResult("获得万华牌")])
        fake_skip = _FakeOcr(lambda _img: [])

        class _NoMatchRule:
            roi_back = (1120, 15, 140, 110)
            roi_front = (1180, 50, 30, 30)

            def match(self, _img):
                return False

        with mock.patch.object(courtyard_claim, "_WANHUA_TITLE_OCR", fake_title), \
             mock.patch.object(courtyard_claim, "_WANHUA_SKIP_OCR", fake_skip), \
             mock.patch.object(courtyard_claim, "_WANHUA_CLOSE_RULE", _NoMatchRule()):
            with mock.patch.object(recovery_exit, "modal_close_point", return_value=None):
                self.assertEqual(courtyard_claim._wanhua_popup(frame), ("wanhua_result_wait", None))
            with mock.patch.object(recovery_exit, "modal_close_point", return_value=(1183, 66)):
                self.assertEqual(courtyard_claim._wanhua_popup(frame), ("wanhua_result", (1183, 66)))

    def test_mail_confirm_drains_reward_then_wanhua_open_wait_result_to_mailbox(self):
        # End-to-end simulation of the exact 2026-12-10 08:15 tomoe2 mail bug:
        # confirm modal -> reward -> wanhua_open -> wanhua_result_wait (2 frames) -> wanhua_result -> drained mailbox
        phase = {"state": "confirm"}
        wait_ticks = {"n": 0}
        dispatched = []

        class _Guard:
            def __init__(self, task, device):
                self.task = task
                self.device = device
                self._entered = True
                self.command = "DailyTrifles"

        class _Device:
            def __init__(self):
                self._escape_generation = 0
                self._accepted_invitation_generation = 0
                self._handling_invitation = False
                self._await_recovery_frame = False
                self._mail_preview_confirm_pending = None
                self.image_frame_id = 0
                self.image = _dark_frame(0)
                self.performance = SimpleNamespace(timeout=lambda s: s)

        class _Task:
            def __init__(self):
                self.device = _Device()
                self.device._task_flow_guard = _Guard(self, self.device)
                self.I_HARVEST_MAIL_CONFIRM = "confirm"
                self.I_UI_REWARD = "reward"
                self.C_UI_REWARD = RuleClick((1048, 195, 208, 368), (1048, 195, 208, 368), name="ui_reward")
                self.I_READ_ALL_MAIL = "read_all"
                self.I_HARVEST_MAIL_ALL = "harvest_all"

            def screenshot(self):
                self.device.image_frame_id += 1
                if phase["state"] == "wanhua_result_wait":
                    wait_ticks["n"] += 1
                    if wait_ticks["n"] >= 3:
                        phase["state"] = "wanhua_result"
                self.device.image = _dark_frame(self.device.image_frame_id)

            def appear(self, rule, threshold=None):
                st = phase["state"]
                if rule == self.I_UI_REWARD:
                    return st == "reward"
                if rule == self.I_READ_ALL_MAIL:
                    return st == "drained"
                if rule == self.I_HARVEST_MAIL_ALL:
                    return False
                if rule == self.I_HARVEST_MAIL_CONFIRM:
                    return False
                return False

            def click_result(self, control, before_dispatch=None, prepare_confirmation=False):
                rx, ry, rw, rh = [int(v) for v in control.roi_front]
                pt = (rx + rw // 2, ry + rh // 2)
                if before_dispatch is not None:
                    self.assert_ok = bool(before_dispatch(pt))
                    if not self.assert_ok:
                        return SimpleNamespace(status=ActionStatus.BLOCKED, name=control.name)
                dispatched.append((control.name, pt, phase["state"]))
                # Advance game state after valid click
                if control.name == "MAIL_PREVIEW_CONFIRM_ONCE":
                    phase["state"] = "reward"
                elif control.name == "ui_reward":
                    phase["state"] = "wanhua_open"
                elif control.name == "MAIL_WANHUA_OPEN_CLOSE":
                    phase["state"] = "wanhua_result_wait"
                elif control.name == "MAIL_WANHUA_RESULT_CLOSE":
                    phase["state"] = "drained"
                return SimpleNamespace(status=ActionStatus.DISPATCHED, name=control.name)

            def verify_action_result(self, receipt, predicate, controls, evidence="", timeout=12):
                stable = 0
                for _ in range(20):
                    self.screenshot()
                    if predicate():
                        stable += 1
                        if stable >= 2:
                            return True
                    else:
                        stable = 0
                raise AssertionError(f"Action postcondition not reached: {evidence} (state={phase['state']})")

        def _fake_preview(_img):
            return "full" if phase["state"] == "confirm" else "none"

        def _fake_wanhua(_img):
            st = phase["state"]
            if st == "wanhua_open":
                return ("wanhua_open", (1197, 49))
            if st == "wanhua_result_wait":
                return ("wanhua_result_wait", None)
            if st == "wanhua_result":
                return ("wanhua_result", (1183, 66))
            return None

        task = _Task()
        with mock.patch.object(mail_confirm, "preview_state", side_effect=_fake_preview), \
             mock.patch.object(mail_confirm, "enable_prompt_cancel_roi", return_value=None), \
             mock.patch.object(mail_confirm, "illustration_state", return_value="none"), \
             mock.patch.object(mail_confirm, "showcase_close_roi", return_value=None), \
             mock.patch.object(courtyard_claim, "_wanhua_popup", side_effect=_fake_wanhua), \
             mock.patch.object(mail_confirm, "sleep", return_value=None):
            ok = mail_confirm.confirm_mail_once(task)

        self.assertTrue(ok)
        self.assertIsNone(task.device._mail_preview_confirm_pending)
        self.assertEqual(
            [d[0] for d in dispatched],
            [
                "MAIL_PREVIEW_CONFIRM_ONCE",
                "ui_reward",
                "MAIL_WANHUA_OPEN_CLOSE",
                "MAIL_WANHUA_RESULT_CLOSE",
            ],
        )
        # Verify click coordinates stayed strictly inside button interior
        self.assertEqual(dispatched[2][1], (1197, 49))
        self.assertEqual(dispatched[3][1], (1183, 66))

    def test_recovery_exit_detects_live_wanhua_open_frame(self):
        sample = os.path.join(REPO_ROOT, "data", "model-runs", "f3e766e0", "cleanup", "frame_01.png")
        if not os.path.exists(sample):
            self.skipTest("Live f3e766e0 wanhua screenshot not present")
        bgr = cv2.imread(sample)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pt = recovery_exit.exit_point(rgb)
        self.assertIsNotNone(pt)
        self.assertEqual(pt[2], "wanhua_skip")
        self.assertTrue(1165 <= pt[0] <= 1230, f"unexpected skip x: {pt}")
        self.assertTrue(32 <= pt[1] <= 66, f"unexpected skip y: {pt}")

        ov = mail_confirm.wanhua_overlay_roi(rgb)
        self.assertIsNotNone(ov)
        self.assertEqual(ov[0], "wanhua_open")
        self.assertEqual(ov[2], "MAIL_WANHUA_OPEN_CLOSE")

    def test_run_luck_msg_closes_luck_modal_before_goto_main_and_persists_done(self):
        # Regression for 2026-12-11 495a2632: after blessings finished, page_friends_luck stayed open
        # on top of page_friends, causing goto_page(page_main) to mis-click I_UI_BACK_RED and fail luck_msg.
        from types import SimpleNamespace
        from tasks.DailyTrifles import script_task as dt_mod
        from module.exception import TaskRecoveryFailed

        task = dt_mod.ScriptTask.__new__(dt_mod.ScriptTask)
        saved = []
        done_rec = SimpleNamespace(luck_msg_dt=None)
        task.config = SimpleNamespace(
            daily_trifles=SimpleNamespace(today_is_done=lambda k: False, done_record=done_rec),
            save=lambda: saved.append(True),
        )
        task.I_CLICK_BLESS = SimpleNamespace(name="I_CLICK_BLESS")
        task.I_ONE_CLICK_BLESS = SimpleNamespace(name="I_ONE_CLICK_BLESS")
        task.I_FRIENDSHIP_UP = SimpleNamespace(name="I_FRIENDSHIP_UP")
        task.I_LUCK_TITLE = SimpleNamespace(name="I_LUCK_TITLE")
        task.I_CLOSE_LUCK_RED = SimpleNamespace(name="I_CLOSE_LUCK_RED", roi_front=(1063, 129, 30, 30))

        events = []
        state = {"luck_open": True}
        task.screenshot = lambda: None
        task.goto_page = lambda pg: (
            events.append(("goto", getattr(pg, "name", str(pg)), state["luck_open"])),
            (_ for _ in ()).throw(TaskRecoveryFailed("simulated post-close recovery"))
            if getattr(pg, "name", "") == "page_main" else None,
        )
        task.appear_then_click = lambda target, **kw: False
        task.ui_reward_appear_click = lambda: False
        task.appear = lambda target: (
            state["luck_open"] if target in (task.I_CLOSE_LUCK_RED, task.I_LUCK_TITLE) else False
        )

        def _fake_click(rule, **kw):
            events.append(("click", rule.name, rule.roi_front))
            if rule.name == "LUCK_MODAL_CLOSE":
                state["luck_open"] = False
            return True

        task.click = _fake_click

        class _FastTimer:
            def __init__(self, *a, **kw):
                pass
            def start(self):
                return self
            def reset(self):
                return self
            def reached(self):
                return True

        with mock.patch.object(dt_mod, "Timer", _FastTimer):
            task.run_luck_msg()

        # Verify LUCK_MODAL_CLOSE clicked the inset interior BEFORE goto_page(page_main)
        click_evs = [e for e in events if e[0] == "click"]
        self.assertEqual(len(click_evs), 1)
        self.assertEqual(click_evs[0][1], "LUCK_MODAL_CLOSE")
        self.assertEqual(click_evs[0][2], (1069, 135, 18, 18))
        goto_main = [e for e in events if e[0] == "goto" and e[1] == "page_main"]
        self.assertEqual(goto_main, [("goto", "page_main", False)])
        self.assertIsNotNone(done_rec.luck_msg_dt)
        self.assertTrue(saved)

    def test_milestone_sign_bonus_uses_dedicated_control_before_sign_close_and_wanhua(self):
        # Regression for 2026-12-14 86407f87 (第2070签 5-day milestone reward bowl over fortune card):
        # Must dismiss sign_bonus via COURTYARD_SIGN_BONUS_CLOSE (640, 695), then close the
        # underlying fortune card via COURTYARD_SIGN_CLOSE (871, 108), then clear 万华牌 overlays
        # cleanly without tripping ClickResponseUnchanged.
        states = [
            "receipt", "receipt",
            "sign_bonus", "sign_bonus",
            "sign", "sign",
            "wanhua_open", "wanhua_open",
            "wanhua_result", "wanhua_result",
            "clean", "clean", "clean",
        ]
        idx = {"n": 0}
        clicks = []
        confirmed = []

        class _Device:
            def __init__(self):
                self._escape_generation = 0
                self._accepted_invitation_generation = 0
                self.image_frame_id = 0
                self.image = _dark_frame(0)
                self.performance = SimpleNamespace(timeout=lambda s: s)

            def click(self, x, y, control_name=None):
                clicks.append((control_name, x, y))
                return True

            def confirm_control_progress(self, controls):
                confirmed.extend(controls)

        class _Task:
            def __init__(self):
                self.device = _Device()
                self.I_CHECK_COURTYARD_AFFAIRS = object()

            def screenshot(self):
                self.device.image_frame_id += 1
                self.device.image = _dark_frame(self.device.image_frame_id)
                idx["n"] += 1

            def appear(self, rule):
                return states[min(idx["n"] - 1, len(states) - 1)] == "clean"

        def _fake_popup(_img):
            cur = states[min(idx["n"] - 1, len(states) - 1)]
            return {
                "receipt": ("receipt", (640, 695)),
                "sign_bonus": ("sign_bonus", (640, 695)),
                "sign": ("sign", (871, 108)),
                "wanhua_open": ("wanhua_open", (1196, 49)),
                "wanhua_result": ("wanhua_result", (1183, 66)),
            }.get(cur)

        task = _Task()
        with mock.patch.object(courtyard_claim, "courtyard_claim_popup", side_effect=_fake_popup), \
             mock.patch.object(courtyard_claim, "sleep", return_value=None):
            ok = courtyard_claim.close_courtyard_claim_popups(task, on_success=lambda: None)

        self.assertTrue(ok)
        self.assertEqual(
            clicks,
            [
                ("COURTYARD_RECEIPT_CLOSE", 640, 695),
                ("COURTYARD_SIGN_BONUS_CLOSE", 640, 695),
                ("COURTYARD_SIGN_CLOSE", 871, 108),
                ("COURTYARD_WANHUA_OPEN_CLOSE", 1196, 49),
                ("COURTYARD_WANHUA_RESULT_CLOSE", 1183, 66),
            ],
        )
        self.assertIn("COURTYARD_SIGN_BONUS_CLOSE", confirmed)
        self.assertIn("COURTYARD_SIGN_REPLAY_CLOSE", confirmed)


if __name__ == "__main__":
    unittest.main()
