"""协助悬赏封印（好友悬赏浮窗）全链路自动接取单元测试。

覆盖：
1. standalone.wanted_invite：检测（BGR/RGB/分辨率缩放）、5 种 OAS 策略、连续排队浮窗顶替、配置持久化；
2. standalone.device.StandaloneDevice：screenshot() 自动接取与 read_only 保护；
3. standalone.native_runner.NativePlayLoop：short_run_step() / analyze_image() 浮窗拦截；
4. chess_pro.runner.LiveChessRunner：确保点击「接受」而非「拒绝」且支持排队连点；
5. vision.cv_ocr_fusion / server.action_policy / server.bot_permissions / HTTP 路由；
6. server.teacher_student.HybridTeacherPolicy：OAS 实机帧浮窗兜底接取。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from standalone.wanted_invite import (
    DEFAULT_ACCEPT_XY,
    DEFAULT_IGNORE_XY,
    DEFAULT_REJECT_XY,
    PLAY_DIR,
    detect_wanted_invite,
    get_wanted_invite_policy,
    handle_wanted_invite,
    invitation_identity_changed,
    invitation_identity_patch,
    save_policy_config,
)


def _compose_invite_frame(
    *,
    jade: bool = False,
    banner_color: tuple[int, int, int] = (145, 145, 145),
    reward_color: tuple[int, int, int] = (60, 160, 210),
) -> np.ndarray:
    """Compose a realistic 1280x720 BGR frame containing the calibrated 2026 wanted popup templates."""
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    # Sender banner & reward card region
    img[382:418, 565:780] = banner_color
    img[465:535, 565:745] = reward_color

    def _paste(fname: str, x: int, y: int) -> None:
        p = PLAY_DIR / fname
        tpl = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert tpl is not None, f"missing template {p}"
        h, w = tpl.shape[:2]
        img[y : y + h, x : x + w] = tpl

    _paste("I_G_ACCEPT.png", 844, 472)
    _paste("I_G_REJECT.png", 844, 562)
    _paste("I_G_IGNORE.png", 799, 79)
    _paste("I_G_WANTED_TITLE.png", 520, 44)
    if jade:
        _paste("I_G_JADE.png", 671, 478)
    return img


def _clean_frame() -> np.ndarray:
    return np.full((720, 1280, 3), 30, dtype=np.uint8)


class TestWantedInviteCore(unittest.TestCase):
    def test_detect_gold_and_jade_and_clean(self):
        gold = _compose_invite_frame(jade=False)
        jade = _compose_invite_frame(jade=True, banner_color=(70, 80, 190))
        clean = _clean_frame()

        d_clean = detect_wanted_invite(clean)
        self.assertFalse(d_clean["present"])
        self.assertTrue(d_clean["fast_rejected"])

        d_gold = detect_wanted_invite(gold, policy="accept")
        self.assertTrue(d_gold["present"])
        self.assertEqual(d_gold["action"], "accept")
        self.assertEqual(d_gold["reward_kind"], "other")
        self.assertEqual(d_gold["click_xy"], DEFAULT_ACCEPT_XY)

        d_jade = detect_wanted_invite(jade, policy="accept")
        self.assertTrue(d_jade["present"])
        self.assertEqual(d_jade["action"], "accept")
        self.assertEqual(d_jade["reward_kind"], "jade")
        self.assertEqual(d_jade["click_xy"], DEFAULT_ACCEPT_XY)

        # RGB input (used by chess_pro and OAS Device)
        gold_rgb = cv2.cvtColor(gold, cv2.COLOR_BGR2RGB)
        d_rgb = detect_wanted_invite(gold_rgb, input_color="rgb", policy="accept")
        self.assertTrue(d_rgb["present"])
        self.assertEqual(d_rgb["action"], "accept")
        self.assertEqual(d_rgb["click_xy"], DEFAULT_ACCEPT_XY)

        # Scaled resolution input (e.g. 1024x576) scales click_xy back cleanly
        scaled = cv2.resize(gold, (1024, 576))
        d_scaled = detect_wanted_invite(scaled, policy="accept")
        self.assertTrue(d_scaled["present"])
        self.assertAlmostEqual(d_scaled["click_xy"][0], int(round(DEFAULT_ACCEPT_XY[0] * 1024 / 1280)), delta=2)
        self.assertAlmostEqual(d_scaled["click_xy"][1], int(round(DEFAULT_ACCEPT_XY[1] * 576 / 720)), delta=2)

    def test_all_five_oas_policies(self):
        gold = _compose_invite_frame(jade=False)
        jade = _compose_invite_frame(jade=True, banner_color=(70, 80, 190))

        self.assertEqual(detect_wanted_invite(gold, policy="accept")["action"], "accept")
        self.assertEqual(detect_wanted_invite(gold, policy="reject")["action"], "reject")
        self.assertEqual(detect_wanted_invite(gold, policy="reject")["click_xy"], DEFAULT_REJECT_XY)
        self.assertEqual(detect_wanted_invite(gold, policy="ignore")["action"], "ignore")
        self.assertEqual(detect_wanted_invite(gold, policy="ignore")["click_xy"], DEFAULT_IGNORE_XY)

        self.assertEqual(detect_wanted_invite(gold, policy="only_jade")["action"], "ignore")
        self.assertEqual(detect_wanted_invite(jade, policy="only_jade")["action"], "accept")
        self.assertEqual(detect_wanted_invite(gold, policy="jade_and_food")["action"], "ignore")
        self.assertEqual(detect_wanted_invite(jade, policy="jade_and_food")["action"], "accept")

    def test_queued_back_to_back_invites_both_accepted(self):
        first = _compose_invite_frame(jade=False, banner_color=(140, 140, 140))
        second = _compose_invite_frame(jade=True, banner_color=(70, 80, 190))
        clean = _clean_frame()

        id1 = invitation_identity_patch(first)
        id2 = invitation_identity_patch(second)
        self.assertTrue(invitation_identity_changed(id1, id2))
        self.assertFalse(invitation_identity_changed(id1, id1))

        frames = [second, second, clean, clean]
        idx = [0]
        taps: list[tuple[int, int]] = []

        def _snap():
            f = frames[min(idx[0], len(frames) - 1)]
            idx[0] += 1
            return f

        res = handle_wanted_invite(
            _snap,
            lambda x, y: taps.append((x, y)),
            initial_image=first,
            policy="accept",
            poll_interval_s=0.0,
            verify_timeout_s=2.0,
            stable_frames=2,
        )
        self.assertTrue(res["handled"])
        self.assertEqual(res["count"], 2)
        self.assertEqual(res["accepted"], 2)
        self.assertEqual(taps, [DEFAULT_ACCEPT_XY, DEFAULT_ACCEPT_XY])
        self.assertTrue(res["actions"][0]["replaced"])
        self.assertTrue(res["actions"][1]["vanished"])

    def test_policy_config_persistence_and_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "policy.json"
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TOMOE_FRIEND_INVITATION", None)
                self.assertEqual(get_wanted_invite_policy("tomoe1", config_path=cfg_path), "accept")
                save_policy_config(friend_invitation="only_jade", config_path=cfg_path)
                self.assertEqual(get_wanted_invite_policy("tomoe1", config_path=cfg_path), "only_jade")
                save_policy_config(friend_invitation="accept", profile="tomoe2", config_path=cfg_path)
                self.assertEqual(get_wanted_invite_policy("tomoe2", config_path=cfg_path), "accept")
                self.assertEqual(get_wanted_invite_policy("tomoe1", config_path=cfg_path), "only_jade")
            with patch.dict(os.environ, {"TOMOE_FRIEND_INVITATION": "jade_and_food"}):
                self.assertEqual(get_wanted_invite_policy("tomoe1", config_path=cfg_path), "jade_and_food")


class TestStandaloneDeviceAndNativeIntegration(unittest.TestCase):
    def test_standalone_device_auto_accepts_and_respects_read_only(self):
        from standalone.adb import Frame
        from standalone.device import StandaloneDevice

        invite = _compose_invite_frame(jade=True, banner_color=(70, 80, 190))
        clean = _clean_frame()

        class FakeClient:
            def __init__(self, read_only: bool, seq: list[np.ndarray]):
                self.read_only = read_only
                self.seq = seq
                self.i = 0
                self.taps = []

            def capture(self):
                img = self.seq[min(self.i, len(self.seq) - 1)]
                self.i += 1
                return Frame(image=img, frame_id=f"f{self.i}", captured_at=0.0, serial="127.0.0.1:16448")

            def tap(self, x, y):
                if self.read_only:
                    raise AssertionError("read_only client must never tap")
                self.taps.append((x, y))

        # Writable device auto-accepts and returns the clean frame
        c_rw = FakeClient(read_only=False, seq=[invite, clean, clean])
        dev_rw = StandaloneDevice(client=c_rw, profile_name="tomoe2", serial="127.0.0.1:16448")
        with patch("standalone.wanted_invite.time.sleep", return_value=None):
            out = dev_rw.screenshot()
        self.assertEqual(c_rw.taps, [DEFAULT_ACCEPT_XY])
        self.assertEqual(dev_rw.accepted_wanted_invites, 1)
        self.assertFalse(detect_wanted_invite(out)["present"])

        # Read-only device never taps
        c_ro = FakeClient(read_only=True, seq=[invite])
        dev_ro = StandaloneDevice(client=c_ro, profile_name="tomoe2", serial="127.0.0.1:16448")
        out_ro = dev_ro.screenshot()
        self.assertEqual(c_ro.taps, [])
        self.assertTrue(detect_wanted_invite(out_ro)["present"])

    def test_native_play_loop_detects_and_accepts_wanted_invite(self):
        from standalone.native_runner import NativePlayLoop

        invite = _compose_invite_frame(jade=False)
        clean = _clean_frame()

        loop = NativePlayLoop(profile_name="tomoe2", read_only=True, task="WantedQuests")
        analysis = loop.analyze_image(invite)
        self.assertEqual(analysis["page"], "dialog_wanted_invite")
        self.assertTrue(analysis["wanted_invite"]["present"])

        class FakeLoopDev:
            def __init__(self):
                self.taps = []
                self.frames = [clean, clean]
                self.i = 0

            def screenshot(self):
                f = self.frames[min(self.i, len(self.frames) - 1)]
                self.i += 1
                return f

            def tap(self, x, y):
                self.taps.append((int(x), int(y)))

        events = []
        rw_loop = NativePlayLoop(profile_name="tomoe2", sink=events.append, read_only=False, task="DailyTrifles")
        rw_loop.device = FakeLoopDev()
        with patch("standalone.wanted_invite.time.sleep", return_value=None):
            step = rw_loop.short_run_step(image=invite, do_tap=True)
        self.assertEqual(rw_loop.device.taps, [DEFAULT_ACCEPT_XY])
        self.assertTrue(any(a.get("kind") == "wanted_invite" and a.get("accepted") == 1 for a in step["actions"]))
        self.assertTrue(any(e.get("tag") == "WANTED_INVITE_ACCEPT" for e in events))


class TestChessProAcceptsWantedInvite(unittest.TestCase):
    def test_chess_runner_accepts_instead_of_rejecting(self):
        from chess_pro.runner import LiveChessRunner
        from chess_pro.vision import ChessVision

        gold_rgb = cv2.cvtColor(_compose_invite_frame(jade=False), cv2.COLOR_BGR2RGB)
        jade_rgb = cv2.cvtColor(_compose_invite_frame(jade=True, banner_color=(70, 80, 190)), cv2.COLOR_BGR2RGB)
        clean_rgb = cv2.cvtColor(_clean_frame(), cv2.COLOR_BGR2RGB)

        class FakeChessDev:
            def __init__(self, frames):
                self.frames = frames
                self.idx = 0
                self.taps = []

            def screenshot(self):
                img = self.frames[min(self.idx, len(self.frames) - 1)]
                self.idx += 1
                return img

            def tap(self, x, y, **kwargs):
                self.taps.append((int(x), int(y)))

        dev = FakeChessDev([jade_rgb, clean_rgb, clean_rgb])
        vision = ChessVision.__new__(ChessVision)
        vision.store_shiki = {}
        vision.store_shiki_half = {}
        vision.hand_shiki_left_half = {}
        runner = LiveChessRunner(dev, vision, debug_shots=False, device_leased=True)

        with patch("standalone.wanted_invite.time.sleep", return_value=None):
            handled, after = runner._handle_wanted_invite(gold_rgb, game_id="", round_no=5)
        self.assertTrue(handled)
        self.assertEqual(len(dev.taps), 2)
        for tx, ty in dev.taps:
            # Must hit green checkmark Accept (~y=496), NEVER red X Reject (~y=588)!
            self.assertLess(abs(ty - DEFAULT_ACCEPT_XY[1]), 20)
            self.assertGreater(abs(ty - DEFAULT_REJECT_XY[1]), 60)
        self.assertFalse(detect_wanted_invite(after, input_color="rgb")["present"])


class TestServerAndVisionIntegration(unittest.TestCase):
    def test_action_policy_allows_accept_and_still_denies_payment(self):
        from server import action_policy

        self.assertEqual(action_policy.classify("click:I_G_ACCEPT"), "allow")
        self.assertTrue(action_policy.is_safe("click:I_G_ACCEPT"))
        self.assertEqual(action_policy.classify("click:I_G_ACCEPT_PAY"), "deny")
        self.assertFalse(action_policy.is_safe("click:I_G_ACCEPT_PAY"))

    def test_cv_ocr_fusion_recognizes_wanted_invite_modal(self):
        from vision.cv_ocr_fusion import recognize_screen

        gold = _compose_invite_frame(jade=False)
        res = recognize_screen(gold, run_ocr=False)
        self.assertEqual(res["page_guess"], "dialog_wanted_invite")
        self.assertTrue(res["wanted_invite"]["present"])
        self.assertTrue(any(b["label"] == "click:I_G_ACCEPT" for b in res["visible_safe_buttons"]))

    def test_self_heal_and_check_accept_wanted_invite(self):
        from server.bot_permissions import (
            check_and_accept_wanted_invite,
            self_heal_screen,
            set_permissions,
        )

        invite = _compose_invite_frame(jade=True, banner_color=(70, 80, 190))
        clean = _clean_frame()

        class FakeDev:
            def __init__(self, frames):
                self.frames = frames
                self.i = 0
                self.taps = []

            def screenshot(self):
                img = self.frames[min(self.i, len(self.frames) - 1)]
                self.i += 1
                return img

            def tap(self, x, y):
                self.taps.append((int(x), int(y)))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perms.json"
            set_permissions(screenshot_vision=True, direct_game_op=True, auto_self_heal=True, path=p)

            dev1 = FakeDev([invite, clean, clean, clean])
            with patch("standalone.wanted_invite.time.sleep", return_value=None):
                heal = self_heal_screen(
                    "tomoe2",
                    max_clicks=1,
                    perm_path=p,
                    device_factory=lambda prof, read_only=False: dev1,
                    use_lease=False,
                )
            self.assertTrue(heal["ok"])
            self.assertEqual(dev1.taps, [DEFAULT_ACCEPT_XY])
            self.assertEqual(heal["actions_taken"][0]["target"], "click:I_G_ACCEPT")
            self.assertEqual(heal["actions_taken"][0]["decision_source"], "wanted_invite_auto_accept")

            dev2 = FakeDev([invite, clean, clean])
            with patch("standalone.wanted_invite.time.sleep", return_value=None):
                chk = check_and_accept_wanted_invite(
                    "tomoe2",
                    perm_path=p,
                    device_factory=lambda prof, read_only=False: dev2,
                    use_lease=False,
                )
            self.assertTrue(chk["ok"])
            self.assertTrue(chk["handled"])
            self.assertEqual(chk["accepted"], 1)
            self.assertEqual(dev2.taps, [DEFAULT_ACCEPT_XY])

    def test_teacher_student_accepts_wanted_invite_on_rgb_device(self):
        from server.teacher_student import HybridTeacherPolicy

        invite_rgb = cv2.cvtColor(_compose_invite_frame(jade=False), cv2.COLOR_BGR2RGB)
        clean_rgb = cv2.cvtColor(_clean_frame(), cv2.COLOR_BGR2RGB)

        class FakeOasDev:
            def __init__(self):
                self.image = invite_rgb
                self.clicks = []
                self._n = 0

            def screenshot(self):
                self._n += 1
                self.image = clean_rgb
                return self.image

            def click(self, x, y):
                self.clicks.append((int(x), int(y)))

        class FakeRunner:
            def __init__(self):
                self.device = FakeOasDev()

            def screenshot(self):
                return self.device.screenshot()

        class FakeLive:
            def __init__(self):
                self.runner = FakeRunner()

        pol = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        pol.live = FakeLive()
        pol.config_name = "tomoe2"
        with patch("standalone.wanted_invite.time.sleep", return_value=None):
            ok = pol._handle_wanted_invite_if_open()
        self.assertTrue(ok)
        self.assertEqual(pol.live.runner.device.clicks, [DEFAULT_ACCEPT_XY])

    def test_http_wanted_invite_policy_endpoints(self):
        try:
            from fastapi.testclient import TestClient
            from server.app import app
        except ImportError:
            self.skipTest("fastapi not installed in this venv")

        import standalone.wanted_invite as wi

        with tempfile.TemporaryDirectory() as td:
            old_path = wi.POLICY_CONFIG_PATH
            wi.POLICY_CONFIG_PATH = Path(td) / "wanted_invite_policy.json"
            try:
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("TOMOE_FRIEND_INVITATION", None)
                    client = TestClient(app)
                    r1 = client.get("/tomoe-ai/wanted-invite/policy", params={"profile": "tomoe2"})
                    self.assertEqual(r1.status_code, 200)
                    self.assertTrue(r1.json()["ok"])
                    self.assertEqual(r1.json()["effective_policy"], "accept")

                    r2 = client.post(
                        "/tomoe-ai/wanted-invite/policy",
                        json={"friend_invitation": "only_jade", "profile": "tomoe2"},
                    )
                    self.assertEqual(r2.status_code, 200)
                    self.assertTrue(r2.json()["ok"])

                    r3 = client.get("/tomoe-ai/wanted-invite/policy", params={"profile": "tomoe2"})
                    self.assertEqual(r3.json()["effective_policy"], "only_jade")

                    r4 = client.get("/tomoe-ai/wanted-invite/status")
                    self.assertEqual(r4.status_code, 200)
                    self.assertTrue(r4.json()["ok"])
                    self.assertIn("default_policy", r4.json())
            finally:
                wi.POLICY_CONFIG_PATH = old_path

    def test_tomoe1_device_screenshot_auto_accepts_globally(self):
        from chess_pro.device import Tomoe1Device

        invite_rgb = cv2.cvtColor(_compose_invite_frame(jade=True, banner_color=(70, 80, 190)), cv2.COLOR_BGR2RGB)
        clean_rgb = cv2.cvtColor(_clean_frame(), cv2.COLOR_BGR2RGB)

        dev = Tomoe1Device.__new__(Tomoe1Device)
        dev.serial = "127.0.0.1:16384"
        dev.instance = 0
        dev.read_only = False
        dev.auto_handle_wanted_invite = True
        dev._handling_wanted_invite = False
        dev.accepted_wanted_invites = 0
        dev.last_rgb = None
        events = []
        dev.on_wanted_invite = events.append
        taps = []
        seq = [invite_rgb, clean_rgb, clean_rgb]
        idx = [0]

        def _fake_raw():
            f = seq[min(idx[0], len(seq) - 1)]
            idx[0] += 1
            dev.last_rgb = f
            return f

        dev._raw_screenshot = _fake_raw
        dev.tap = lambda x, y, **kw: taps.append((int(x), int(y)))

        with patch("standalone.wanted_invite.time.sleep", return_value=None):
            out = dev.screenshot()
        self.assertEqual(taps, [DEFAULT_ACCEPT_XY])
        self.assertEqual(dev.accepted_wanted_invites, 1)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["action"], "accept")
        self.assertFalse(detect_wanted_invite(out, input_color="rgb")["present"])

    def test_adb_client_capture_auto_accepts_globally(self):
        from standalone.adb import AdbClient, Frame

        invite = _compose_invite_frame(jade=False)
        clean = _clean_frame()

        cli = AdbClient.__new__(AdbClient)
        cli.serial = "127.0.0.1:16448"
        cli.read_only = False
        cli.auto_handle_wanted_invite = True
        cli.profile_name = "tomoe2"
        cli._handling_wanted_invite = False
        cli.accepted_wanted_invites = 0

        seq = [invite, clean, clean]
        idx = [0]
        taps = []

        def _raw():
            im = seq[min(idx[0], len(seq) - 1)]
            idx[0] += 1
            return Frame(image=im, frame_id=f"f{idx[0]}", captured_at=0.0, serial=cli.serial)

        cli._capture_raw = _raw
        cli.tap = lambda x, y: taps.append((int(x), int(y)))

        with patch("standalone.wanted_invite.time.sleep", return_value=None):
            frame = cli.capture()
        self.assertEqual(taps, [DEFAULT_ACCEPT_XY])
        self.assertEqual(cli.accepted_wanted_invites, 1)
        self.assertFalse(detect_wanted_invite(frame.image)["present"])

    def test_global_watcher_scans_all_emulators_and_respects_permissions(self):
        from server.bot_permissions import set_permissions
        from server.wanted_invite_watcher import GlobalWantedInviteWatcher

        gold = _compose_invite_frame(jade=False)
        jade = _compose_invite_frame(jade=True, banner_color=(70, 80, 190))
        clean = _clean_frame()

        with tempfile.TemporaryDirectory() as td:
            perm_p = Path(td) / "perms.json"
            cfg_p = Path(td) / "policy.json"
            save_policy_config(friend_invitation="accept", auto_watch=True, config_path=cfg_p)

            targets = [
                {"profile": "tomoe1", "serial": "127.0.0.1:16384", "provider": "mumu", "vm_index": 0},
                {"profile": "tomoe2", "serial": "127.0.0.1:16448", "provider": "mumu", "vm_index": 2},
            ]
            streams = {
                "tomoe1": [clean],
                "tomoe2": [gold, jade, jade, clean, clean],
            }
            pos = {"tomoe1": 0, "tomoe2": 0}
            taps: list[tuple[str, int, int]] = []

            def _cap(t):
                p = t["profile"]
                arr = streams[p]
                f = arr[min(pos[p], len(arr) - 1)]
                pos[p] += 1
                return f

            def _tap(t, x, y):
                taps.append((t["profile"], int(x), int(y)))
                return True

            watcher = GlobalWantedInviteWatcher(
                discover_fn=lambda: targets,
                capture_fn=_cap,
                tap_fn=_tap,
                perm_path=perm_p,
                config_path=cfg_p,
                use_lease=False,
                check_owners=False,
            )

            # Denied when permissions not granted
            denied = watcher.scan_once(force_discover=True)
            self.assertFalse(denied["ok"])
            self.assertEqual(denied["reason"], "permission_denied")
            self.assertEqual(taps, [])

            # Granted -> immediately accepts both queued invites on tomoe2 without touching tomoe1
            set_permissions(screenshot_vision=True, direct_game_op=True, auto_self_heal=True, path=perm_p)
            with patch("standalone.wanted_invite.time.sleep", return_value=None):
                res = watcher.scan_once(force_discover=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["handled"], 2)
            self.assertEqual(res["accepted"], 2)
            self.assertEqual(taps, [("tomoe2", *DEFAULT_ACCEPT_XY), ("tomoe2", *DEFAULT_ACCEPT_XY)])
            st = watcher.status()
            self.assertEqual(st["total_accepted"], 2)
            self.assertEqual(len(st["recent_events"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
