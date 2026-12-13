"""Hard safety and anti-loop guardrails for pixel-coordinate E2E actions.

Operates strictly on pixel coordinates and visual-change history — zero OAS
button definitions required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Optional

from . import SCREEN_H, SCREEN_W, clamp_pixel


@dataclass(frozen=True)
class PixelAction:
    kind: str                 # click | drag | swipe | back | wait | done
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    conf: float = 0.0         # combined confidence (action_conf * spatial_conf)
    action_conf: float = 0.0
    spatial_conf: float = 1.0
    end_spatial_conf: float = 1.0
    wait_s: float = 1.5
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "conf": round(float(self.conf), 4),
            "action_conf": round(float(self.action_conf), 4),
            "spatial_conf": round(float(self.spatial_conf), 4),
            "end_spatial_conf": round(float(self.end_spatial_conf), 4),
            "wait_s": float(self.wait_s),
            "reason": self.reason,
        }


@dataclass
class SafetyVerdict:
    allowed: bool
    reason: str = "ok"
    sanitized: Optional[PixelAction] = None


@dataclass
class SafetyGuard:
    """Thin coordinate-level safety and anti-stuck guard."""

    min_conf: float = 0.55
    min_spatial_conf: float = 0.12
    min_done_conf: float = 0.85
    min_actions_before_done: int = 4
    min_drag_distance_px: float = 28.0
    same_spot_radius_px: float = 36.0
    max_same_spot_unchanged: int = 3
    max_consecutive_unchanged: int = 4
    oscillation_window: int = 8
    oscillation_radius_px: float = 45.0
    max_oscillation_repeats: int = 3
    max_consecutive_waits: int = 20
    # Optional forbidden pixel rects (x1, y1, x2, y2) per task/global
    forbidden_rects: tuple[tuple[int, int, int, int], ...] = ()

    _unchanged_streak: int = field(default=0, init=False)
    _any_unchanged_streak: int = field(default=0, init=False)
    _recent_spatial: list[tuple[str, int, int]] = field(default_factory=list, init=False)
    _last_point: Optional[tuple[str, int, int]] = field(default=None, init=False)
    _wait_streak: int = field(default=0, init=False)
    _executed_steps: int = field(default=0, init=False)

    def reset(self) -> None:
        self._unchanged_streak = 0
        self._any_unchanged_streak = 0
        self._recent_spatial.clear()
        self._last_point = None
        self._wait_streak = 0
        self._executed_steps = 0

    def clear_unchanged_streak(self) -> None:
        """Reset unchanged counters after a verified screen transition (e.g. DAgger recovery)."""
        self._unchanged_streak = 0
        self._any_unchanged_streak = 0

    def observe_external_step(self, changed: Optional[bool] = None) -> None:
        """Keep step/unchanged counters aligned when OAS teacher runs a DAgger step."""
        self._executed_steps += 1
        if changed is True:
            self.clear_unchanged_streak()

    def observe_outcome(self, action: PixelAction, changed: Optional[bool]) -> None:
        if action.kind != "done":
            self._executed_steps += 1
        if action.kind == "wait":
            self._wait_streak += 1
            self._any_unchanged_streak = 0
            self._recent_spatial.clear()
            return
        if action.kind == "done":
            self._recent_spatial.clear()
            return
        self._wait_streak = 0
        if action.kind in ("click", "drag", "swipe"):
            self._recent_spatial.append((action.kind, int(action.x1), int(action.y1)))
            if len(self._recent_spatial) > self.oscillation_window:
                del self._recent_spatial[:-self.oscillation_window]
            if changed is False:
                self._any_unchanged_streak += 1
                if (
                    self._last_point is not None
                    and self._last_point[0] == action.kind
                    and math.hypot(action.x1 - self._last_point[1], action.y1 - self._last_point[2])
                    <= self.same_spot_radius_px
                ):
                    self._unchanged_streak += 1
                else:
                    self._unchanged_streak = 1
                self._last_point = (action.kind, action.x1, action.y1)
            elif changed is True:
                self._unchanged_streak = 0
                self._any_unchanged_streak = 0
                self._last_point = (action.kind, action.x1, action.y1)

    def _in_forbidden(self, x: int, y: int) -> bool:
        for rx1, ry1, rx2, ry2 in self.forbidden_rects:
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                return True
        return False

    def check(self, action: PixelAction) -> SafetyVerdict:
        if action.kind not in ("click", "drag", "swipe", "back", "wait", "done"):
            return SafetyVerdict(False, f"invalid_action_kind:{action.kind}")

        if action.action_conf < self.min_conf:
            return SafetyVerdict(False, f"low_action_conf:{action.action_conf:.3f}<{self.min_conf}")

        x1, y1 = clamp_pixel(action.x1, action.y1, SCREEN_W, SCREEN_H)
        x2, y2 = clamp_pixel(action.x2, action.y2, SCREEN_W, SCREEN_H)

        if action.kind == "wait":
            if self._wait_streak >= self.max_consecutive_waits:
                return SafetyVerdict(False, f"wait_streak_exceeded:{self._wait_streak}")
            sanitized = PixelAction(
                kind="wait",
                conf=action.conf,
                action_conf=action.action_conf,
                spatial_conf=1.0,
                wait_s=max(0.5, min(5.0, float(action.wait_s))),
                reason=action.reason,
            )
            return SafetyVerdict(True, "ok", sanitized)

        if action.kind == "done":
            if action.action_conf < self.min_done_conf:
                return SafetyVerdict(
                    False,
                    f"low_done_conf:{action.action_conf:.3f}<{self.min_done_conf}",
                )
            if self._any_unchanged_streak > 0:
                return SafetyVerdict(
                    False,
                    f"done_after_unchanged:x{self._any_unchanged_streak}",
                )
            if self._executed_steps < self.min_actions_before_done:
                return SafetyVerdict(
                    False,
                    f"premature_done:steps={self._executed_steps}<{self.min_actions_before_done}",
                )
            sanitized = PixelAction(
                kind="done",
                conf=action.conf,
                action_conf=action.action_conf,
                spatial_conf=1.0,
                reason=action.reason,
            )
            return SafetyVerdict(True, "ok", sanitized)

        if action.kind == "back":
            sanitized = PixelAction(
                kind="back",
                conf=action.conf,
                action_conf=action.action_conf,
                spatial_conf=1.0,
                reason=action.reason,
            )
            return SafetyVerdict(True, "ok", sanitized)

        # Spatial actions: click / drag / swipe
        if action.spatial_conf < self.min_spatial_conf:
            return SafetyVerdict(
                False,
                f"low_spatial_conf:{action.spatial_conf:.3f}<{self.min_spatial_conf}",
            )

        if self._in_forbidden(x1, y1):
            return SafetyVerdict(False, f"forbidden_rect:({x1},{y1})")

        if action.kind in ("drag", "swipe"):
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist < self.min_drag_distance_px:
                return SafetyVerdict(False, f"degenerate_{action.kind}_dist:{dist:.1f}px")
            if self._in_forbidden(x2, y2):
                return SafetyVerdict(False, f"forbidden_end_rect:({x2},{y2})")

        if (
            self._unchanged_streak >= self.max_same_spot_unchanged
            and self._last_point is not None
            and self._last_point[0] == action.kind
            and math.hypot(x1 - self._last_point[1], y1 - self._last_point[2])
            <= self.same_spot_radius_px
        ):
            return SafetyVerdict(
                False,
                f"same_spot_loop:({x1},{y1})x{self._unchanged_streak}",
            )

        if self._any_unchanged_streak >= self.max_consecutive_unchanged:
            return SafetyVerdict(
                False,
                f"consecutive_unchanged_loop:x{self._any_unchanged_streak}",
            )

        if self._recent_spatial:
            recent_hits = sum(
                1
                for rk, rx, ry in self._recent_spatial
                if rk == action.kind and math.hypot(x1 - rx, y1 - ry) <= self.oscillation_radius_px
            )
            if recent_hits >= self.max_oscillation_repeats:
                return SafetyVerdict(
                    False,
                    f"oscillation_loop:({x1},{y1})x{recent_hits}",
                )

        sanitized = PixelAction(
            kind=action.kind,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            conf=action.conf,
            action_conf=action.action_conf,
            spatial_conf=action.spatial_conf,
            end_spatial_conf=action.end_spatial_conf,
            reason=action.reason,
        )
        return SafetyVerdict(True, "ok", sanitized)
