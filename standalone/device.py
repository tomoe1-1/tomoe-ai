"""Standalone device backend: screenshot/tap via AdbClient (no OAS Script/Device)."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

import numpy as np

from standalone.adb import AdbClient, AdbError, Frame
from standalone.profiles import profile


@dataclass
class StandaloneDevice:
    """Minimal device surface used by native play loop / LiveRunner overlay.

    Attributes mirror the bits LiveRunner touches most: image, screenshot,
    click(x,y). No OAS Device, image server, or ScriptTask.
    """
    client: AdbClient
    profile_name: str
    serial: str
    image: Optional[np.ndarray] = None
    last_frame: Optional[Frame] = None
    auto_handle_wanted_invite: bool = True
    _handling_wanted_invite: bool = field(default=False, init=False, repr=False)
    accepted_wanted_invites: int = field(default=0, init=False)

    @classmethod
    def from_profile(cls, name: str, *, read_only: bool = False) -> "StandaloneDevice":
        p = profile(name)
        client = AdbClient(p["adb"], p["serial"], read_only=read_only)
        try:
            client.check()
        except AdbError:
            # Local MuMu TCP serials (e.g. 127.0.0.1:16384) may be listening while not yet
            # registered via `adb connect`; attempt one exact loopback connect and re-check.
            if re.fullmatch(r"127\.0\.0\.1:\d+", p["serial"]):
                try:
                    client._command("connect", p["serial"], targeted=False)
                except AdbError:
                    pass
            client.check()
        return cls(client=client, profile_name=name, serial=p["serial"])

    def _raw_screenshot(self) -> np.ndarray:
        raw_fn = getattr(self.client, "_capture_raw", None)
        frame = raw_fn() if callable(raw_fn) else self.client.capture()
        self.last_frame = frame
        img = frame.image.copy()
        self.image = img
        return img

    def check_global_wanted_invite(self, initial_image: Optional[np.ndarray] = None) -> dict:
        """Mirror OAS Device.check_global_invitation(): accept '协助悬赏封印' on every live frame."""
        if (
            not self.auto_handle_wanted_invite
            or self._handling_wanted_invite
            or getattr(self.client, "read_only", False)
        ):
            return {"handled": False, "count": 0, "accepted": 0, "actions": [], "last_image": initial_image}
        self._handling_wanted_invite = True
        try:
            from standalone.wanted_invite import handle_wanted_invite
            res = handle_wanted_invite(
                screenshot_fn=self._raw_screenshot,
                tap_fn=self.tap,
                initial_image=initial_image,
                input_color="bgr",
                profile=self.profile_name,
            )
            self.accepted_wanted_invites += int(res.get("accepted") or 0)
            if res.get("last_image") is not None:
                self.image = res["last_image"]
            return res
        finally:
            self._handling_wanted_invite = False

    def screenshot(self) -> np.ndarray:
        img = self._raw_screenshot()
        if (
            self.auto_handle_wanted_invite
            and not self._handling_wanted_invite
            and not getattr(self.client, "read_only", False)
        ):
            try:
                res = self.check_global_wanted_invite(initial_image=img)
                if res.get("handled") and res.get("last_image") is not None:
                    img = res["last_image"]
            except Exception:
                pass
        return img

    def click(self, x: int = None, y: int = None, **kwargs) -> bool:
        if x is None or y is None:
            raise ValueError("standalone click requires integer x,y")
        self.client.tap(int(x), int(y))
        return True

    def tap(self, x: int, y: int) -> None:
        self.client.tap(int(x), int(y))

    def swipe(self, x1, y1, x2, y2, duration: int = 500) -> None:
        self.client.swipe(int(x1), int(y1), int(x2), int(y2), int(duration))

    def click_record_clear(self) -> None:
        return None
