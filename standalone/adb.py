"""Small direct ADB boundary; no OAS imports, task objects or reconnects."""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # uint8 BGR, in the emulator's native resolution
    frame_id: str
    captured_at: float  # monotonic, conservative capture START time
    serial: str
    capture_completed: float | None = None


class AdbError(RuntimeError):
    pass


class AdbClient:
    def __init__(self, adb_path, serial: str, timeout: float = 15.0,
                 *, read_only: bool = True, command_runner=None,
                 auto_handle_wanted_invite: bool = True, profile_name: str | None = None):
        self.adb_path = str(Path(adb_path).resolve())
        if not Path(self.adb_path).is_file():
            raise ValueError('ADB executable does not exist')
        if not isinstance(serial, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]+', serial):
            raise ValueError('an exact ADB serial is required')
        if serial in ('auto', '') or serial.startswith('-'):
            raise ValueError('automatic device selection is forbidden')
        if not math.isfinite(timeout) or not 0 < timeout <= 60:
            raise ValueError('timeout must be within (0, 60] seconds')
        self.serial = serial
        self.timeout = timeout
        self.read_only = bool(read_only)
        self._run = command_runner or subprocess.run
        self._capture_sequence = 0
        self.auto_handle_wanted_invite = bool(auto_handle_wanted_invite)
        self.profile_name = str(profile_name or '').strip() or self._infer_profile_name(serial)
        self._handling_wanted_invite = False
        self.accepted_wanted_invites = 0

    @staticmethod
    def _infer_profile_name(serial: str) -> str:
        s = str(serial or '').strip()
        if s.endswith(':16448') or s == 'emulator-5558':
            return 'tomoe2'
        return 'tomoe1'

    def _command(self, *args, targeted=True):
        cmd = [self.adb_path]
        if targeted:
            cmd += ['-s', self.serial]
        cmd += list(args)
        try:
            result = self._run(cmd, capture_output=True, timeout=self.timeout,
                               check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdbError(f'ADB transport failed: {type(exc).__name__}') from exc
        if result.returncode:
            detail = result.stderr.decode('utf-8', 'replace')[-500:]
            raise AdbError(f'ADB exited {result.returncode}: {detail}')
        return result.stdout

    def devices(self):
        text = self._command('devices', targeted=False).decode('utf-8', 'replace')
        return dict(line.split()[:2] for line in text.splitlines()[1:]
                    if len(line.split()) >= 2 and not line.startswith('*'))

    def check(self):
        if self.devices().get(self.serial) != 'device':
            raise AdbError(f'target {self.serial} is not online')
        return True

    def _capture_raw(self) -> Frame:
        started = time.monotonic()
        png = self._command('exec-out', 'screencap', '-p')
        if not png.startswith(b'\x89PNG\r\n\x1a\n') or len(png) > 32 * 1024 * 1024:
            raise AdbError('capture was not a bounded PNG image')
        image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.ndim != 3 or not 1 <= image.shape[0] <= 4320 or not 1 <= image.shape[1] <= 7680:
            raise AdbError('capture image could not be decoded')
        image.setflags(write=False)
        now = time.monotonic()
        self._capture_sequence += 1
        frame_id = f'{hashlib.sha256(png).hexdigest()}:{time.monotonic_ns()}:{self._capture_sequence}'
        return Frame(image, frame_id, started, self.serial, now)

    def capture(self) -> Frame:
        frame = self._capture_raw()
        if (
            self.auto_handle_wanted_invite
            and not self.read_only
            and not self._handling_wanted_invite
        ):
            self._handling_wanted_invite = True
            try:
                from standalone.wanted_invite import detect_wanted_invite, handle_wanted_invite
                wi = detect_wanted_invite(frame.image, input_color='bgr', profile=self.profile_name)
                if wi.get('present'):
                    last_frame = [frame]

                    def _raw_img():
                        f = self._capture_raw()
                        last_frame[0] = f
                        return f.image

                    res = handle_wanted_invite(
                        screenshot_fn=_raw_img,
                        tap_fn=self.tap,
                        initial_image=frame.image,
                        input_color='bgr',
                        profile=self.profile_name,
                    )
                    self.accepted_wanted_invites += int(res.get('accepted') or 0)
                    if res.get('handled'):
                        frame = last_frame[0]
            except Exception:
                pass
            finally:
                self._handling_wanted_invite = False
        return frame

    def _input(self, *args):
        if self.read_only:
            raise PermissionError('ADB client is read-only')
        return self._command('shell', 'input', *map(str, args))

    @staticmethod
    def _coordinate(value):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 7680:
            raise ValueError('coordinates must be non-negative integer pixels')
        return value

    def tap(self, x: int, y: int):
        self._input('tap', self._coordinate(x), self._coordinate(y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 500):
        if isinstance(duration, bool) or not isinstance(duration, int) or not 50 <= duration <= 3000:
            raise ValueError('swipe duration must be 50..3000 ms')
        self._input('swipe', *(self._coordinate(v) for v in (x1, y1, x2, y2)), duration)
