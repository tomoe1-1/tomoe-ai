"""Small safety regression for the bounded tomoe2 live collector."""
from contextlib import redirect_stderr
import io
import unittest
from unittest.mock import Mock, patch

from tools.liquid_live_collect import allowed_asset, parse_args
from standalone.mumu_capture import MuMuCaptureClient


class LiveCollectorSafetyTests(unittest.TestCase):
    def test_paid_destructive_and_battle_actions_are_not_allowed(self):
        for asset in ("I_S_BUY_BLACK", "I_MAIN_GOTO_SUMMON", "I_UI_CONFIRM_YES",
                      "I_REFRESH", "I_AUTO_FILL", "I_NORMAL_BATTLE_BUTTON", "I_PREPARE_HIGHLIGHT",
                      "I_CHECK_MAIN", "I_CHECK_DAILY"):
            self.assertFalse(allowed_asset(asset), asset)

    def test_navigation_is_allowed(self):
        for asset in ("I_MAIN_GOTO_GUILD", "I_MAIN_GOTO_EXPLORATION", "I_UI_BACK_YELLOW"):
            self.assertTrue(allowed_asset(asset), asset)

    def test_tomoe1_and_large_budgets_are_rejected(self):
        for args in (["--instance", "tomoe1", "--execute"],
                     ["--instance", "tomoe2", "--execute", "--actions-per-task", "100"],
                     ["--instance", "tomoe2", "--execute", "--max-seconds", "9999"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(args)

    def test_read_only_mumu_client_never_sends_touch(self):
        client = MuMuCaptureClient.__new__(MuMuCaptureClient)
        client.read_only = True
        client.lib = Mock()
        with self.assertRaises(PermissionError):
            client.tap(500, 600)
        client.lib.nemu_input_event_touch_down.assert_not_called()

    def test_touch_requires_a_captured_native_frame(self):
        client = MuMuCaptureClient.__new__(MuMuCaptureClient)
        client.read_only = False
        client._capture_sequence = 0
        client.lib = Mock()
        with self.assertRaises(ValueError):
            client.tap(500, 600)
        client.lib.nemu_input_event_touch_down.assert_not_called()

    def test_mumu_touch_releases_and_uses_documented_orientation(self):
        client = MuMuCaptureClient.__new__(MuMuCaptureClient)
        client.read_only = False
        client._capture_sequence = 1
        client.handle = 7
        client.lib = Mock()
        client.lib.nemu_input_event_touch_down.return_value = 0
        client.lib.nemu_input_event_touch_up.return_value = 0
        with patch('standalone.mumu_capture.time.sleep'):
            client.tap(569, 622)
        client.lib.nemu_input_event_touch_down.assert_called_once_with(7, 0, 622, 151)
        client.lib.nemu_input_event_touch_up.assert_called_once_with(7, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
