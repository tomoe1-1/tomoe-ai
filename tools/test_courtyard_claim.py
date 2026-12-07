"""Courtyard claim popups: receipt -> fortune card -> receipt again (live 2026-12-06)."""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2

OAS = Path(__file__).resolve().parents[1] / "oas_embedded"
sys.path.insert(0, str(OAS))

from tasks.DailyTrifles import courtyard_claim as cc  # noqa: E402

FRAMES = Path(__file__).resolve().parents[1] / "data" / "e2e_trajectories" / "DailyTrifles" / "20261206-080014-40c7837b" / "frames"


def _frame(name):
    return cv2.resize(cv2.cvtColor(cv2.imread(str(FRAMES / f"{name}.jpg")), cv2.COLOR_BGR2RGB), (1280, 720))


class _Device:
    def __init__(self, script):
        self._escape_generation = 0
        self.image_frame_id = 0
        self.image = None
        self.performance = types.SimpleNamespace(timeout=lambda s: s)
        self._script = script  # list of popup states; advances after each click
        self.clicks = []
        self.confirmed = []

    def click(self, x, y, control_name=""):
        self.clicks.append(control_name)
        self._script.pop(0)
        return True

    def confirm_control_progress(self, names):
        self.confirmed.append(tuple(names))


class CourtyardClaimTests(unittest.TestCase):
    @unittest.skipUnless((FRAMES / "step_0009.jpg").is_file(), "live frames not available")
    def test_real_frames_detect_sign_and_receipt(self):
        self.assertEqual(cc.courtyard_claim_popup(_frame("step_0009"))[0], "sign")
        self.assertEqual(cc.courtyard_claim_popup(_frame("step_0010"))[0], "receipt")
        self.assertIsNone(cc.courtyard_claim_popup(_frame("step_0011")))

    def test_receipt_sign_receipt_sequence_closes_all_layers(self):
        dev = _Device(["receipt", "sign", "receipt", None])
        task = types.SimpleNamespace(device=dev)

        def _shot():
            dev.image_frame_id += 1

        task.screenshot = _shot
        successes = []
        positions = {"receipt": ("receipt", (640, 695)), "sign": ("sign", (871, 108)), None: None}
        with mock.patch.object(cc, "courtyard_claim_popup", side_effect=lambda img: positions[dev._script[0]]):
            self.assertTrue(cc.close_courtyard_claim_popups(task, on_success=lambda: successes.append(1)))
        self.assertEqual(dev.clicks, ["COURTYARD_RECEIPT_CLOSE", "COURTYARD_SIGN_CLOSE", "COURTYARD_RECEIPT_CLOSE"])
        self.assertEqual(successes, [1])  # claim recorded once

    def test_receipt_never_replayed_without_sign(self):
        dev = _Device(["receipt", "receipt", "receipt", "receipt"])
        task = types.SimpleNamespace(device=dev)

        def _shot():
            dev.image_frame_id += 1

        task.screenshot = _shot
        with mock.patch.object(cc, "courtyard_claim_popup", side_effect=lambda img: ("receipt", (640, 695))):
            with self.assertRaises(cc.TaskRecoveryFailed):
                cc.close_courtyard_claim_popups(task)
        self.assertEqual(dev.clicks, ["COURTYARD_RECEIPT_CLOSE"])


if __name__ == "__main__":
    unittest.main()
