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

    def test_fast_nemu_captures_across_animation_and_fortune_card_transition(self):
        """Regression for 2026-12-08 08:00: fast nemu_ipc burns >20 frames waiting for
        领取成功 animation, leaving <12 frames for the delayed 第2064签 fortune card."""
        # 24 None frames before receipt, then 2 receipt frames -> click ->
        # 12 receipt/transition frames before sign fades in -> 2 sign frames -> click ->
        # 2 receipt frames -> click -> 2 None frames.
        timeline = (
            [None] * 24
            + ["receipt"] * 2
            + ["receipt"] * 12
            + ["sign"] * 2
            + ["receipt"] * 2
            + [None] * 4
        )
        idx = {"i": -1}
        clicks = []
        dev = types.SimpleNamespace(
            _escape_generation=0,
            image_frame_id=0,
            image=None,
            performance=types.SimpleNamespace(timeout=lambda s: s),
            click=lambda x, y, control_name="": (clicks.append(control_name) or True),
            confirm_control_progress=lambda names: None,
        )
        task = types.SimpleNamespace(device=dev)

        def _shot():
            dev.image_frame_id += 1
            idx["i"] = min(idx["i"] + 1, len(timeline) - 1)

        task.screenshot = _shot
        positions = {"receipt": ("receipt", (640, 695)), "sign": ("sign", (871, 108)), None: None}
        successes = []
        with mock.patch.object(cc, "courtyard_claim_popup", side_effect=lambda img: positions[timeline[idx["i"]]]):
            self.assertTrue(cc.close_courtyard_claim_popups(task, on_success=lambda: successes.append(1)))
        self.assertEqual(clicks, ["COURTYARD_RECEIPT_CLOSE", "COURTYARD_SIGN_CLOSE", "COURTYARD_RECEIPT_CLOSE"])
        self.assertEqual(successes, [1])


if __name__ == "__main__":
    unittest.main()
