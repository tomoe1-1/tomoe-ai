"""MuMu renderer capture and bounded touch on the verified tomoe2 instance."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import time

import cv2
import numpy as np

from standalone.adb import AdbClient, AdbError, Frame


def _default_mumu_root() -> str:
    env = os.environ.get("TOMOE_MUMU_ROOT", "").strip()
    if env:
        return env
    for cand in (
        r"D:\MuMuPlayer",
        r"C:\Program Files\Netease\MuMuPlayer-12.0",
        r"C:\Program Files\Netease\MuMu Player 12",
        r"D:\Program Files\Netease\MuMuPlayer-12.0",
    ):
        if Path(cand).is_dir():
            return cand
    return r"D:\MuMuPlayer"


class MuMuCaptureClient(AdbClient):
    def __init__(self, adb_path, serial, *, instance, mumu_root=None, read_only=True):
        mumu_root = mumu_root or _default_mumu_root()
        super().__init__(adb_path, serial, read_only=read_only)
        if instance != 2 or serial != "127.0.0.1:16448":
            raise ValueError("this collection backend is restricted to tomoe2")
        dll = Path(mumu_root) / "nx_device/15.0/shell/sdk/external_renderer_ipc.dll"
        self.lib = ctypes.CDLL(str(dll))
        self.lib.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        self.lib.nemu_connect.restype = ctypes.c_int
        self.lib.nemu_disconnect.argtypes = [ctypes.c_int]
        self.lib.nemu_capture_display.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_void_p]
        self.lib.nemu_input_event_touch_down.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.nemu_input_event_touch_up.argtypes = [ctypes.c_int, ctypes.c_int]
        self.handle = self.lib.nemu_connect(str(mumu_root), instance)
        if self.handle <= 0:
            raise AdbError("MuMu renderer connection failed")

    def _capture_raw(self):
        started = time.monotonic()
        width, height = ctypes.c_int(), ctypes.c_int()
        rc = self.lib.nemu_capture_display(self.handle, 0, 0, ctypes.byref(width), ctypes.byref(height), None)
        if rc != 0 or (width.value, height.value) != (1280, 720):
            raise AdbError("unexpected MuMu renderer dimensions")
        pixels = (ctypes.c_ubyte * (width.value * height.value * 4))()
        rc = self.lib.nemu_capture_display(self.handle, 0, len(pixels), ctypes.byref(width), ctypes.byref(height), pixels)
        if rc != 0:
            raise AdbError(f"MuMu renderer capture failed: {rc}")
        rgba = np.ctypeslib.as_array(pixels).reshape(height.value, width.value, 4)
        image = cv2.cvtColor(np.flipud(rgba), cv2.COLOR_RGBA2BGR)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        image.setflags(write=False)
        self._capture_sequence += 1
        return Frame(image, f"{digest}:{time.monotonic_ns()}:{self._capture_sequence}",
                     started, self.serial, time.monotonic())

    def close(self):
        if self.handle:
            self.lib.nemu_disconnect(self.handle)
            self.handle = 0

    def tap(self, x, y):
        if self.read_only:
            raise PermissionError("MuMu client is read-only")
        x, y = self._coordinate(x), self._coordinate(y)
        if x >= 1280 or y >= 720 or self._capture_sequence < 1:
            raise ValueError("a fresh native-resolution frame is required before touch")
        # This MuMu15 SDK applies (720-y_input, x_input) internally at rotation
        # 90. Supply the INVERSE transform, not the older Nemu transform again.
        # Example: desired (569,622) -> SDK input (622,151) -> (569,622).
        rc = self.lib.nemu_input_event_touch_down(self.handle, 0, y, 720 - x)
        if rc != 0:
            raise AdbError(f"MuMu touch-down failed: {rc}; no automatic retry")
        try:
            time.sleep(0.06)
        finally:
            released = self.lib.nemu_input_event_touch_up(self.handle, 0)
        if released != 0:
            raise AdbError(f"MuMu touch-up uncertain: {released}; no automatic retry")
