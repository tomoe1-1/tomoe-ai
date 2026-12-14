from __future__ import annotations

import collections
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
OAS_ROOT = ROOT / "oas_embedded"
for _p in (str(ROOT), str(OAS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _StrictClickDevice:
    """Minimal Device stand-in that enforces the same 4-click repeated-button
    recovery arming as oas_embedded/module/device/device.py."""

    def __init__(self, click_limit: int = 4):
        self.click_limit = click_limit
        self.click_record = collections.deque(maxlen=15)
        self._click_recovery_at = None
        self._click_recovery_reason = ""
        self._click_recovery_buttons = set()
        self.clicks: list[tuple[int, int, str]] = []
        self.adb_commands: list = []
        self.image = None

    def click_record_clear(self):
        self.click_record.clear()

    def click(self, x: int, y: int, control_check=True, control_name: str = "Click", **_kw):
        if control_check:
            self.click_record.append(str(control_name))
            counts = collections.Counter(self.click_record)
            top_name, top_count = counts.most_common(1)[0]
            if top_count >= self.click_limit:
                self._click_recovery_at = 12345.0
                self._click_recovery_reason = f"Too many click for a button: {top_name}"
                self._click_recovery_buttons = set(self.click_record)
                self.click_record.clear()
                return False
        self.clicks.append((x, y, str(control_name)))
        return True

    def adb_shell(self, cmd, **_kw):
        self.adb_commands.append(cmd)
        return ""


class SettingsOverlayAndScrollGuardTests(unittest.TestCase):
    def _make_live(self, dev: _StrictClickDevice, *, recovered_after_x: bool = False):
        from trace.live import LiveRunner

        live = LiveRunner.__new__(LiveRunner)
        live.stats = {}
        live._emit = lambda **_kw: None
        live._battle_exit_confirm_visible = lambda: False
        live._courtyard_scroll_ensure_on = lambda: True
        live._courtyard_menu_ready_soft = lambda: False

        state = {"screenshots": 0}

        def _screenshot():
            state["screenshots"] += 1

        def _get_page():
            if recovered_after_x and state["screenshots"] >= 1:
                return types.SimpleNamespace(name="page_main")
            return None

        live.runner = types.SimpleNamespace(
            device=dev,
            screenshot=_screenshot,
            ui_get_current_page=lambda: None,
            get_current_page=_get_page,
        )
        return live

    def test_hard_close_settings_overlay_uses_distinct_names_and_never_arms_esc_timer(self):
        dev = _StrictClickDevice(click_limit=4)
        live = self._make_live(dev, recovered_after_x=False)
        with mock.patch("time.sleep"), \
                mock.patch("module.device.escape_popup.game_exit_dialog_present", return_value=False):
            ok = live._hard_close_settings_overlay(reason="run_start")

        self.assertTrue(ok)
        names = [name for _, _, name in dev.clicks]
        self.assertEqual(
            names,
            [
                "SETTINGS_OVERLAY_X_1",
                "SETTINGS_OVERLAY_X_2",
                "SETTINGS_OVERLAY_X_3",
                "SETTINGS_OVERLAY_X_4",
                "SETTINGS_OVERLAY_X_5",
            ],
        )
        # No blind (479, 431) taps when no Android exit-game dialog was detected
        self.assertEqual(len(dev.clicks), 5)
        self.assertEqual(dev.adb_commands, ["input keyevent 4"])
        self.assertIsNone(dev._click_recovery_at)
        self.assertEqual(list(dev.click_record), [])

    def test_hard_close_settings_overlay_skips_back_when_x_taps_recover_page(self):
        dev = _StrictClickDevice(click_limit=4)
        live = self._make_live(dev, recovered_after_x=True)
        with mock.patch("time.sleep"):
            ok = live._hard_close_settings_overlay(reason="run_start")

        self.assertTrue(ok)
        self.assertEqual(dev.adb_commands, [])
        self.assertNotIn("settings_overlay_back", live.stats)
        self.assertEqual(live.stats.get("settings_overlay"), "hard_closed")
        self.assertIsNone(dev._click_recovery_at)

    def test_hard_close_settings_overlay_uses_native_cancel_when_exit_dialog_appears(self):
        dev = _StrictClickDevice(click_limit=4)
        live = self._make_live(dev, recovered_after_x=False)
        cancel_calls = []

        def _fake_cancel(device):
            cancel_calls.append(device)
            return True

        with mock.patch("time.sleep"), \
                mock.patch("module.device.escape_popup.game_exit_dialog_present", return_value=True), \
                mock.patch("module.device.native_exit_cancel.cancel_game_exit_dialog", side_effect=_fake_cancel):
            ok = live._hard_close_settings_overlay(reason="run_start")

        self.assertTrue(ok)
        self.assertEqual(cancel_calls, [dev])
        self.assertIsNone(dev._click_recovery_at)

    def test_clear_helper_click_recovery_preserves_pre_armed_state(self):
        dev = _StrictClickDevice(click_limit=4)
        dev._click_recovery_at = 999.0
        dev._click_recovery_reason = "existing"
        dev._click_recovery_buttons = {"BTN"}
        live = self._make_live(dev)

        live._clear_helper_click_recovery(pre_armed=True)
        self.assertEqual(dev._click_recovery_at, 999.0)
        self.assertEqual(dev._click_recovery_buttons, {"BTN"})

        live._clear_helper_click_recovery(pre_armed=False)
        self.assertIsNone(dev._click_recovery_at)
        self.assertEqual(dev._click_recovery_reason, "")
        self.assertEqual(dev._click_recovery_buttons, set())

    def test_courtyard_scroll_hard_fallback_uses_distinct_names_without_arming_esc(self):
        dev = _StrictClickDevice(click_limit=4)
        live = self._make_live(dev, recovered_after_x=False)
        live._hard_close_settings_overlay = lambda reason="start": False
        with mock.patch("time.sleep"), \
                mock.patch("tasks.GameUi.courtyard.collapsed_scroll_button", return_value=None), \
                mock.patch("tasks.GameUi.courtyard.courtyard_visible", return_value=False):
            ok = live._ensure_courtyard_scroll_expanded(reason="run_start")

        self.assertFalse(ok)
        names = [name for _, _, name in dev.clicks]
        self.assertEqual(len(names), 8)
        self.assertEqual(len(set(names)), 8)
        self.assertTrue(all(n.startswith("COURTYARD_SCROLL_HARD_") for n in names))
        self.assertIsNone(dev._click_recovery_at)
        self.assertEqual(list(dev.click_record), [])


class MinitouchCircuitBreakerAndAdbRetryTests(unittest.TestCase):
    def test_minitouch_allows_one_u2_install_then_trips_session_adb_fallback(self):
        from module.device.method import minitouch as mt
        from module.exception import RequestHumanTakeover

        class _FakeMini:
            _minitouch_port = 12345
            _minitouch_client = None

            def __init__(self):
                self.u2_installs = 0
                self.forward_removed = []
                self.calls = 0

            def install_uiautomator2(self):
                self.u2_installs += 1

            def adb_forward_remove(self, spec):
                self.forward_removed.append(spec)

            @mt.retry
            def do_click(self):
                self.calls += 1
                # Call 1 fails -> installs u2 -> Call 2 succeeds.
                # Later call 3 fails again -> must trip ADB fallback without reinstalling u2.
                if self.calls in (1, 3):
                    raise mt.MinitouchNotInstalledError("empty data")
                return "ok"

        fake = _FakeMini()
        with mock.patch.object(mt, "_u2_supports_minitouch_install", return_value=True), \
                mock.patch.object(mt, "retry_sleep"):
            self.assertEqual(fake.do_click(), "ok")
            self.assertEqual(fake.u2_installs, 1)
            self.assertFalse(getattr(fake, "_minitouch_fallback_adb", False))

            with self.assertRaises(RequestHumanTakeover):
                fake.do_click()

        # Must NOT call install_uiautomator2 a second time
        self.assertEqual(fake.u2_installs, 1)
        self.assertTrue(getattr(fake, "_minitouch_fallback_adb", False))
        self.assertEqual(fake._minitouch_not_installed_count, 2)

    def test_minitouch_trips_immediately_under_u2_3x_without_reinstall(self):
        from module.device.method import minitouch as mt
        from module.exception import RequestHumanTakeover

        class _FakeMini:
            _minitouch_port = 0
            _minitouch_client = None

            def __init__(self):
                self.u2_installs = 0

            def install_uiautomator2(self):
                self.u2_installs += 1

            @mt.retry
            def do_click(self):
                raise mt.MinitouchNotInstalledError("empty data")

        fake = _FakeMini()
        with mock.patch.object(mt, "_u2_supports_minitouch_install", return_value=False), \
                mock.patch.object(mt, "retry_sleep"):
            with self.assertRaises(RequestHumanTakeover):
                fake.do_click()

        self.assertEqual(fake.u2_installs, 0)
        self.assertTrue(getattr(fake, "_minitouch_fallback_adb", False))

    def test_minitouch_timeout_resets_socket_locally_first(self):
        from module.device.method import minitouch as mt

        closed = []

        class _Sock:
            def close(self):
                closed.append(True)

        class _FakeMini:
            _minitouch_port = 0

            def __init__(self):
                self._minitouch_client = _Sock()
                self.reconnects = 0
                self.calls = 0

            def adb_reconnect(self):
                self.reconnects += 1

            @mt.retry
            def do_click(self):
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("timed out")
                return "recovered"

        fake = _FakeMini()
        with mock.patch.object(mt, "retry_sleep"):
            self.assertEqual(fake.do_click(), "recovered")

        self.assertEqual(len(closed), 1)
        self.assertEqual(fake.reconnects, 0)

    def test_long_click_adb_retries_transient_adb_error_and_clamps_ms(self):
        from adbutils.errors import AdbError
        from module.device.method import adb as adb_mod

        class _FakeAdb(adb_mod.Adb):
            def __init__(self):
                self.cmds = []
                self.reconnects = 0
                self.attempts = 0

            def adb_reconnect(self):
                self.reconnects += 1

            def adb_shell(self, cmd, **_kw):
                self.attempts += 1
                if self.attempts == 1:
                    raise AdbError("device offline")
                self.cmds.append(cmd)
                return ""

        fake = _FakeAdb()
        with mock.patch.object(adb_mod, "retry_sleep"):
            fake.long_click_adb(100, 200, 0.0001)

        self.assertEqual(fake.reconnects, 1)
        self.assertEqual(fake.cmds, [["input", "swipe", 100, 200, 100, 200, 1]])

    def test_control_methods_include_lowercase_adb(self):
        from module.device.control import Control

        ctrl = Control.__new__(Control)
        self.assertIn("adb", ctrl.click_methods)
        self.assertIn("adb", ctrl.long_click_methods)
        self.assertEqual(ctrl.click_methods["adb"], ctrl.click_methods["ADB"])
        self.assertEqual(ctrl.long_click_methods["adb"], ctrl.long_click_methods["ADB"])

    def test_control_click_seamlessly_falls_back_to_adb_on_minitouch_circuit_break(self):
        from module.device.control import Control
        from module.device.method import minitouch as mt

        class _FakeControl(Control):
            _minitouch_port = 0
            _minitouch_client = None

            def __init__(self):
                self.config = types.SimpleNamespace(
                    script=types.SimpleNamespace(
                        device=types.SimpleNamespace(control_method="minitouch")
                    )
                )
                self._skip_human_click_gap = True
                self.u2_installs = 0
                self.mt_attempts = 0
                self.adb_clicks = []

            def install_uiautomator2(self):
                self.u2_installs += 1

            @mt.retry
            def long_click_minitouch(self, x, y, duration=1.0):
                self.mt_attempts += 1
                if self.mt_attempts in (1, 3):
                    raise mt.MinitouchNotInstalledError("empty data")
                return None

            def long_click_adb(self, x, y, duration):
                self.adb_clicks.append((x, y))

        ctrl = _FakeControl()
        with mock.patch.object(mt, "_u2_supports_minitouch_install", return_value=True), \
                mock.patch.object(mt, "retry_sleep"), \
                mock.patch("module.device.control.sample_dwell", return_value=0.05), \
                mock.patch("module.device.control.Session.after_click", return_value=None):
            # 1st click: minitouch fails once, reinstalls u2 once, succeeds via minitouch
            ctrl.click(100, 120, control_check=False, control_name="C1")
            self.assertEqual(ctrl.u2_installs, 1)
            self.assertEqual(ctrl.adb_clicks, [])
            self.assertFalse(getattr(ctrl, "_minitouch_fallback_adb", False))

            # 2nd click: minitouch drops again -> trips fallback immediately, executes via ADB
            ctrl.click(200, 220, control_check=False, control_name="C2")
            self.assertEqual(ctrl.u2_installs, 1)
            self.assertTrue(getattr(ctrl, "_minitouch_fallback_adb", False))
            self.assertEqual(ctrl.adb_clicks, [(200, 220)])

            # 3rd click: bypasses minitouch directly to ADB (mt_attempts unchanged)
            mt_before = ctrl.mt_attempts
            ctrl.click(300, 320, control_check=False, control_name="C3")
            self.assertEqual(ctrl.mt_attempts, mt_before)
            self.assertEqual(ctrl.adb_clicks, [(200, 220), (300, 320)])


if __name__ == "__main__":
    unittest.main()
