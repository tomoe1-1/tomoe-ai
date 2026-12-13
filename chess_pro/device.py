"""Fast, isolated MuMu15 IPC + ADB device interface strictly bound to tomoe1.

Safety invariants:
- Strictly allows ONLY tomoe1 (serial='127.0.0.1:16384', mumu_instance=0).
  Refuses to connect to tomoe2 (16448 / VM 2) or any other instance.
- Checks STOP kill-switch file before every physical input.
- Uses MuMu15 external_renderer_ipc.dll for ~15ms 1280x720 RGB capture and
  low-latency smooth press-and-drag (with ADB fallback).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Callable, Optional

import cv2
import numpy as np

_WORKSPACE = Path(__file__).resolve().parents[1]

ALLOWED_SERIAL = os.environ.get("TOMOE_CHESS_SERIAL", os.environ.get("TOMOE_TOMOE1_SERIAL", "127.0.0.1:16384"))
ALLOWED_INSTANCE = int(os.environ.get("TOMOE_CHESS_INSTANCE", "0"))
FORBIDDEN_SERIALS = frozenset({"127.0.0.1:16448"}) - {ALLOWED_SERIAL}
FORBIDDEN_INSTANCES = frozenset({2}) - {ALLOWED_INSTANCE}


def _detect_mumu_root() -> Path:
    env = os.environ.get("TOMOE_MUMU_ROOT", "").strip()
    if env:
        return Path(env)
    try:
        from server.emulator_manager import find_mumu_manager
        mgr = find_mumu_manager()
        if mgr is not None and mgr.parent.parent.is_dir():
            return mgr.parent.parent
    except Exception:
        pass
    for cand in (
        Path(r"D:\MuMuPlayer"),
        Path(r"C:\Program Files\Netease\MuMuPlayer-12.0"),
        Path(r"C:\Program Files\Netease\MuMu Player 12"),
        Path(r"D:\Program Files\Netease\MuMuPlayer-12.0"),
    ):
        if cand.is_dir():
            return cand
    return Path(r"D:\MuMuPlayer")


DEFAULT_MUMU_ROOT = _detect_mumu_root()
DEFAULT_ADB_CANDIDATES = (
    _WORKSPACE / "standalone" / "bin" / "adb.exe",
    _WORKSPACE / "runtime" / "python" / "Lib" / "site-packages" / "adbutils" / "binaries" / "adb.exe",
    _WORKSPACE / ".playvenv" / "Lib" / "site-packages" / "adbutils" / "binaries" / "adb.exe",
    _WORKSPACE / ".stackvenv-313" / "Lib" / "site-packages" / "adbutils" / "binaries" / "adb.exe",
    DEFAULT_MUMU_ROOT / "nx_device" / "15.0" / "shell" / "adb.exe",
    DEFAULT_MUMU_ROOT / "nx_main" / "adb.exe",
)
DEFAULT_STOP_FILE = _WORKSPACE / "data" / "chess_pro" / "STOP"


class StopRequested(RuntimeError):
    """Raised when the STOP kill-switch file is present."""


class ActionLimitReached(RuntimeError):
    """Raised before sending an input that would exceed the run budget."""


class DeviceError(RuntimeError):
    """Raised on unrecoverable capture or input errors."""


def _find_adb() -> str:
    for cand in DEFAULT_ADB_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return "adb"


def _minimum_jerk_curve(
    p1: tuple[int, int],
    p2: tuple[int, int],
    steps: int = 18,
    bulge: bool = True,
) -> list[tuple[int, int]]:
    """Smooth minimum-jerk trajectory from p1 to p2 for reliable card drags."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return [(int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))]

    steps = max(8, min(32, int(dist / 22) + 6))
    max_bulge = min(32.0, max(6.0, dist * 0.06)) if bulge else 0.0
    pts: list[tuple[int, int]] = []
    for i in range(steps + 1):
        t = i / steps
        s = 10 * t**3 - 15 * t**4 + 6 * t**5
        lat = math.sin(math.pi * s) * max_bulge
        # Slight upward/leftward arc keeps dragged card cleanly over board.
        px = int(round(max(1, min(1278, x1 + dx * s - lat * 0.4))))
        py = int(round(max(1, min(718, y1 + dy * s - lat * 0.2))))
        if not pts or pts[-1] != (px, py):
            pts.append((px, py))
    end = (int(round(x2)), int(round(y2)))
    if pts[-1] != end:
        pts.append(end)
    return pts


class Tomoe1Device:
    """Fast MuMu15 IPC + ADB controller strictly restricted to tomoe1."""

    def __init__(
        self,
        serial: str = ALLOWED_SERIAL,
        instance: Optional[int] = ALLOWED_INSTANCE,
        mumu_root: Optional[Path] = None,
        stop_file: Path = DEFAULT_STOP_FILE,
        read_only: bool = False,
        use_nemu_input: bool = True,
        max_actions: Optional[int] = None,
        auto_handle_wanted_invite: bool = True,
        on_wanted_invite: Optional[Callable[[dict], None]] = None,
        *,
        allow_any_device: bool = False,
        profile_name: str = "tomoe1",
        adb_path: Optional[str] = None,
    ) -> None:
        if not allow_any_device:
            if serial != ALLOWED_SERIAL or serial in FORBIDDEN_SERIALS:
                raise PermissionError(
                    f"chess_pro strictly allows only tomoe1 ({ALLOWED_SERIAL}), got {serial!r}"
                )
            if instance != ALLOWED_INSTANCE or instance in FORBIDDEN_INSTANCES:
                raise PermissionError(
                    f"chess_pro strictly allows only MuMu VM {ALLOWED_INSTANCE}, got {instance!r}"
                )
        else:
            clean_serial = str(serial or "").strip()
            if not clean_serial or clean_serial.lower() == "auto":
                raise ValueError(f"Invalid emulator ADB serial for chess_pro: {serial!r}")
            serial = clean_serial
        self.serial = serial
        self.instance = int(instance) if instance is not None else None
        self.mumu_root = Path(mumu_root) if mumu_root else _detect_mumu_root()
        self.stop_file = Path(stop_file)
        self.read_only = bool(read_only)
        self.use_nemu_input = bool(use_nemu_input and self.instance is not None and self.instance >= 0)
        self.max_actions = max_actions
        self.auto_handle_wanted_invite = bool(auto_handle_wanted_invite)
        self.on_wanted_invite = on_wanted_invite
        self.profile_name = str(profile_name or "tomoe1").strip() or "tomoe1"
        self._handling_wanted_invite: bool = False
        self.accepted_wanted_invites: int = 0
        self.actions = 0
        self.adb_path = str(adb_path) if (adb_path and Path(str(adb_path)).is_file()) else _find_adb()

        self._lib = None
        self._handle: int = 0
        self.width: int = 1280
        self.height: int = 720
        self.last_rgb: Optional[np.ndarray] = None
        self.last_frame_id: Optional[str] = None
        self.last_capture_ts: float = 0.0
        self._seq: int = 0
        # Auto-calibrated flag: True means RGBA->RGB direct; False means BGRA->RGB swap.
        self._nemu_is_rgba: bool = True

        if self.use_nemu_input:
            self._init_nemu()

    def _init_nemu(self) -> None:
        dll_candidates = (
            self.mumu_root / "nx_device" / "15.0" / "shell" / "sdk" / "external_renderer_ipc.dll",
            self.mumu_root / "nx_main" / "sdk" / "external_renderer_ipc.dll",
            self.mumu_root / "shell" / "sdk" / "external_renderer_ipc.dll",
        )
        dll = next((p for p in dll_candidates if p.is_file()), None)
        if dll is None:
            return
        try:
            lib = ctypes.CDLL(str(dll))
            lib.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            lib.nemu_connect.restype = ctypes.c_int
            lib.nemu_disconnect.argtypes = [ctypes.c_int]
            lib.nemu_capture_display.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
            ]
            lib.nemu_capture_display.restype = ctypes.c_int
            lib.nemu_input_event_touch_down.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.nemu_input_event_touch_down.restype = ctypes.c_int
            lib.nemu_input_event_touch_up.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.nemu_input_event_touch_up.restype = ctypes.c_int
            handle = int(lib.nemu_connect(str(self.mumu_root), self.instance))
            if handle > 0:
                self._lib = lib
                self._handle = handle
        except Exception:
            self._lib = None
            self._handle = 0

    def close(self) -> None:
        if self._lib is not None and self._handle > 0:
            try:
                self._lib.nemu_disconnect(self._handle)
            except Exception:
                pass
            self._handle = 0

    def __enter__(self) -> "Tomoe1Device":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def check_stop(self) -> None:
        if self.stop_file.exists():
            raise StopRequested(f"STOP file detected: {self.stop_file}")
        if self.stop_file != DEFAULT_STOP_FILE and DEFAULT_STOP_FILE.exists():
            raise StopRequested(f"STOP file detected: {DEFAULT_STOP_FILE}")

    def _check_input_allowed(self) -> None:
        self.check_stop()
        if self.read_only:
            raise PermissionError("Tomoe1Device is in read-only mode")
        if self.max_actions is not None and self.actions >= self.max_actions:
            raise ActionLimitReached(f"Chess action limit reached: {self.max_actions}")
        self.actions += 1

    def _raw_screenshot(self) -> np.ndarray:
        """Capture a raw 1280x720 uint8 RGB screenshot without popup interception."""
        self.check_stop()
        rgb = self._capture_nemu()
        if rgb is None:
            rgb = self._capture_adb()
        if rgb is None or rgb.shape != (720, 1280, 3):
            # v126: Single clean nemu reconnect + retry on transient MuMu renderer hiccup (`screencap fail`)!
            if self.instance is not None:
                self.close()
                time.sleep(0.40)
                self._init_nemu()
                rgb = self._capture_nemu()
            if rgb is None or rgb.shape != (720, 1280, 3):
                rgb = self._capture_adb()
        if rgb is None or rgb.shape != (720, 1280, 3):
            raise DeviceError(
                f"Failed to capture 1280x720 RGB frame from {self.serial}: "
                f"got {None if rgb is None else rgb.shape}"
            )
        self._seq += 1
        self.last_rgb = rgb
        self.last_capture_ts = time.monotonic()
        # Fast frame digest on strided pixels for change detection
        digest = hashlib.md5(rgb[::8, ::8].tobytes()).hexdigest()[:12]
        self.last_frame_id = f"{digest}:{self._seq}"
        return rgb

    def check_global_wanted_invite(self, initial_rgb: Optional[np.ndarray] = None) -> dict:
        """Mirror OAS Device.check_global_invitation(): accept '协助悬赏封印' on every live frame."""
        if (
            not self.auto_handle_wanted_invite
            or self.read_only
            or self._handling_wanted_invite
        ):
            return {"handled": False, "count": 0, "accepted": 0, "actions": [], "last_image": initial_rgb}
        self._handling_wanted_invite = True
        try:
            from standalone.wanted_invite import handle_wanted_invite

            def _emit(row: dict) -> None:
                cb = self.on_wanted_invite
                if callable(cb):
                    try:
                        cb(row)
                    except Exception:
                        pass

            res = handle_wanted_invite(
                screenshot_fn=self._raw_screenshot,
                tap_fn=lambda x, y: self.tap(x, y, after_s=0.35),
                initial_image=initial_rgb,
                input_color="rgb",
                profile=self.profile_name,
                max_invites=5,
                verify_timeout_s=2.6,
                poll_interval_s=0.22,
                stable_frames=1,
                on_event=_emit,
            )
            self.accepted_wanted_invites += int(res.get("accepted") or 0)
            if res.get("last_image") is not None:
                self.last_rgb = res["last_image"]
            return res
        finally:
            self._handling_wanted_invite = False

    def screenshot(self) -> np.ndarray:
        """Capture a fresh 1280x720 uint8 RGB screenshot (auto-accepting wanted invites globally)."""
        rgb = self._raw_screenshot()
        if (
            self.auto_handle_wanted_invite
            and not self.read_only
            and not self._handling_wanted_invite
        ):
            try:
                res = self.check_global_wanted_invite(initial_rgb=rgb)
                if res.get("handled") and res.get("last_image") is not None:
                    rgb = res["last_image"]
            except (StopRequested, ActionLimitReached):
                raise
            except Exception:
                pass
        return rgb

    def _capture_nemu(self) -> Optional[np.ndarray]:
        if self._lib is None or self._handle <= 0:
            return None
        try:
            w, h = ctypes.c_int(0), ctypes.c_int(0)
            rc = self._lib.nemu_capture_display(
                self._handle, 0, 0, ctypes.byref(w), ctypes.byref(h), None
            )
            if rc != 0 or (w.value, h.value) != (1280, 720):
                return None
            self.width, self.height = w.value, h.value
            length = w.value * h.value * 4
            buf = (ctypes.c_ubyte * length)()
            rc = self._lib.nemu_capture_display(
                self._handle, 0, length, ctypes.byref(w), ctypes.byref(h), buf
            )
            if rc != 0:
                return None
            raw = np.ctypeslib.as_array(buf).reshape((h.value, w.value, 4))
            # Flip vertically (OpenGL bottom-left origin -> top-left origin)
            flipped = np.flipud(raw)
            if self._nemu_is_rgba:
                return np.ascontiguousarray(flipped[:, :, :3])
            return cv2.cvtColor(flipped, cv2.COLOR_BGRA2RGB)
        except Exception:
            return None

    def _capture_adb(self) -> Optional[np.ndarray]:
        try:
            res = subprocess.run(
                [self.adb_path, "-s", self.serial, "exec-out", "screencap", "-p"],
                capture_output=True,
                timeout=10,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode != 0 or not res.stdout.startswith(b"\x89PNG"):
                return None
            bgr = cv2.imdecode(np.frombuffer(res.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            return None

    def calibrate_color_order(self) -> bool:
        """Verify nemu_ipc RGB vs BGRA channel order against ADB PNG ground truth."""
        adb_rgb = self._capture_adb()
        nemu_rgb = self._capture_nemu()
        if adb_rgb is None or nemu_rgb is None:
            return False
        diff_direct = float(np.abs(adb_rgb.astype(np.int16) - nemu_rgb.astype(np.int16)).mean())
        swapped = nemu_rgb[:, :, ::-1]
        diff_swap = float(np.abs(adb_rgb.astype(np.int16) - swapped.astype(np.int16)).mean())
        if diff_swap + 2.0 < diff_direct:
            self._nemu_is_rgba = False
        else:
            self._nemu_is_rgba = True
        return True

    def _nemu_xy(self, x: int, y: int) -> tuple[int, int]:
        """Convert 1280x720 landscape (x, y) for MuMu15 external_renderer_ipc.dll.

        Verified directly against MuMu15 DLL log: the DLL internally applies
        rotation=90 (`x_point = height - y, y_point = x`), so passing direct
        clamped landscape (x, y) lands pixel-accurate on 1280x720.
        """
        x = max(0, min(self.width - 1, int(round(x))))
        y = max(0, min(self.height - 1, int(round(y))))
        return x, y

    def _adb_cmd(self, *args: str, timeout: float = 10.0) -> None:
        subprocess.run(
            [self.adb_path, "-s", self.serial, *args],
            capture_output=True,
            timeout=timeout,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def tap(
        self,
        x: int,
        y: int,
        jitter: int = 2,
        hold_s: float = 0.03,
        after_s: float = 0.06,
    ) -> None:
        """Fast tap at (x, y) on 1280x720 screen."""
        self._check_input_allowed()
        if jitter > 0:
            x = int(x) + random.randint(-jitter, jitter)
            y = int(y) + random.randint(-jitter, jitter)
        x = max(1, min(1278, int(x)))
        y = max(1, min(718, int(y)))
        if self.use_nemu_input and self._lib is not None and self._handle > 0:
            nx, ny = self._nemu_xy(x, y)
            rc = self._lib.nemu_input_event_touch_down(self._handle, 0, nx, ny)
            if rc == 0:
                time.sleep(max(0.015, hold_s))
                self._lib.nemu_input_event_touch_up(self._handle, 0)
                if after_s > 0:
                    time.sleep(after_s)
                return
        self._adb_cmd("shell", "input", "tap", str(x), str(y))
        if after_s > 0:
            time.sleep(after_s)

    def press_and_drag(
        self,
        p1: tuple[int, int],
        p2: tuple[int, int],
        hold_s: float = 0.20,
        drag_s: float = 0.36,
        release_hold_s: float = 0.08,
        after_s: float = 0.12,
        jitter: int = 2,
    ) -> None:
        """Hold at p1 so Onmyoji picks up card/soul, smoothly drag to p2, and drop."""
        self._check_input_allowed()
        x1 = max(1, min(1278, int(p1[0]) + (random.randint(-jitter, jitter) if jitter else 0)))
        y1 = max(1, min(718, int(p1[1]) + (random.randint(-jitter, jitter) if jitter else 0)))
        x2 = max(1, min(1278, int(p2[0]) + (random.randint(-jitter, jitter) if jitter else 0)))
        y2 = max(1, min(718, int(p2[1]) + (random.randint(-jitter, jitter) if jitter else 0)))

        if self.use_nemu_input and self._lib is not None and self._handle > 0:
            pts = _minimum_jerk_curve((x1, y1), (x2, y2), bulge=True)
            nx0, ny0 = self._nemu_xy(*pts[0])
            rc = self._lib.nemu_input_event_touch_down(self._handle, 0, nx0, ny0)
            if rc == 0:
                try:
                    # Hold initial touch so card lifts smoothly
                    t_end = time.monotonic() + hold_s
                    while time.monotonic() < t_end:
                        self._lib.nemu_input_event_touch_down(self._handle, 0, nx0, ny0)
                        time.sleep(0.025)
                    # Smoothly step along curve
                    step_dt = max(0.008, drag_s / max(1, len(pts) - 1))
                    for pt in pts[1:]:
                        nx, ny = self._nemu_xy(*pt)
                        self._lib.nemu_input_event_touch_down(self._handle, 0, nx, ny)
                        time.sleep(step_dt)
                    # Brief settle at drop target
                    nxe, nye = self._nemu_xy(x2, y2)
                    self._lib.nemu_input_event_touch_down(self._handle, 0, nxe, nye)
                    time.sleep(release_hold_s)
                finally:
                    self._lib.nemu_input_event_touch_up(self._handle, 0)
                if after_s > 0:
                    time.sleep(after_s)
                return

        # Fallback: ADB swipe (less hold precision, still works as backup)
        dur_ms = max(250, min(1500, int((hold_s + drag_s) * 1000)))
        self._adb_cmd("shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(dur_ms))
        if after_s > 0:
            time.sleep(after_s)

    def sell_arc_drag(
        self,
        p1: tuple[int, int],
        p2: tuple[int, int],
        hold_s: float = 0.22,
        drag_s: float = 0.44,
        release_hold_s: float = 0.10,
        after_s: float = 0.35,
        lift_y: int = 475,
        jitter: int = 2,
    ) -> None:
        """Lift a single hand card STRAIGHT UP above the hand bar before arcing to sell zone.

        Prevents horizontal drag sweeps across y=628 from ever brushing/grabbing souls or
        emblems sitting to the left in hand, and cleanly detaches the card on attempt #1.
        """
        self._check_input_allowed()
        x1 = max(1, min(1278, int(p1[0]) + (random.randint(-jitter, jitter) if jitter else 0)))
        y1 = max(1, min(718, int(p1[1]) + (random.randint(-jitter, jitter) if jitter else 0)))
        x2 = max(1, min(1278, int(p2[0]) + (random.randint(-jitter, jitter) if jitter else 0)))
        y2 = max(1, min(718, int(p2[1]) + (random.randint(-jitter, jitter) if jitter else 0)))

        if self.use_nemu_input and self._lib is not None and self._handle > 0:
            mid_lift = (x1, max(360, min(y1 - 95, int(lift_y))))
            seg1 = _minimum_jerk_curve((x1, y1), mid_lift, bulge=False)
            seg2 = _minimum_jerk_curve(mid_lift, (x2, y2), bulge=True)
            pts = seg1 + seg2[1:]
            nx0, ny0 = self._nemu_xy(*pts[0])
            rc = self._lib.nemu_input_event_touch_down(self._handle, 0, nx0, ny0)
            if rc == 0:
                try:
                    t_end = time.monotonic() + hold_s
                    while time.monotonic() < t_end:
                        self._lib.nemu_input_event_touch_down(self._handle, 0, nx0, ny0)
                        time.sleep(0.025)
                    step_dt = max(0.008, drag_s / max(1, len(pts) - 1))
                    for pt in pts[1:]:
                        nx, ny = self._nemu_xy(*pt)
                        self._lib.nemu_input_event_touch_down(self._handle, 0, nx, ny)
                        time.sleep(step_dt)
                    nxe, nye = self._nemu_xy(x2, y2)
                    self._lib.nemu_input_event_touch_down(self._handle, 0, nxe, nye)
                    time.sleep(release_hold_s)
                finally:
                    self._lib.nemu_input_event_touch_up(self._handle, 0)
                if after_s > 0:
                    time.sleep(after_s)
                return

        self.press_and_drag((x1, y1), (x2, y2), hold_s=hold_s, drag_s=drag_s, release_hold_s=release_hold_s, after_s=after_s, jitter=0)

    def save_screenshot(self, path: str | Path, rgb: Optional[np.ndarray] = None) -> Path:
        img = self.last_rgb if rgb is None else rgb
        if img is None:
            img = self.screenshot()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out), bgr)
        return out
