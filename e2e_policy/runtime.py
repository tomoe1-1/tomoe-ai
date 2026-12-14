"""Small-Model-Primary runtime engine for the End-to-End Visual + Liquid-CfC Policy.

When active for a task, the small model directly observes the raw RGB screenshot,
updates its continuous-time Liquid CfC state, and outputs a pixel-coordinate
action (click / drag / swipe / back / wait / done) — BEFORE any OAS RuleImage
matching or hand-written teacher_student.py rules run.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import ACTION_TO_IDX, ACTION_TYPES, MODEL_ROOT, REGISTRY_PATH, task_to_id
from .dataset import build_step_scalar, preprocess_rgb
from .model import E2EVisualCfCPolicy
from .safety import PixelAction, SafetyGuard, SafetyVerdict

_SPATIAL_ACTION_IDS = frozenset(ACTION_TO_IDX[k] for k in ("click", "drag", "swipe"))


def _resolve_portable_ckpt_path(
    p_str: str,
    *,
    registry_path: Path,
    model_root: Path,
) -> Optional[Path]:
    raw = str(p_str or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    norm = raw.replace("\\", "/")
    # Relative to model_root (e.g. "AreaBoss/checkpoint.pt") or repo root ("models/e2e_policy/AreaBoss/checkpoint.pt")
    candidates: list[Path] = []
    if not p.is_absolute():
        candidates.append(model_root / norm)
        candidates.append(registry_path.parent / norm)
        candidates.append(Path(__file__).resolve().parents[1] / norm)
    # Cross-machine absolute path from another PC containing "models/e2e_policy/<subpath>"
    marker = "models/e2e_policy/"
    idx = norm.lower().find(marker)
    if idx >= 0:
        tail = norm[idx + len(marker):].lstrip("/")
        if tail:
            candidates.append(model_root / tail)
            candidates.append(registry_path.parent / tail)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_e2e_checkpoint(
    task: str,
    *,
    registry_path: Path = REGISTRY_PATH,
    model_root: Path = MODEL_ROOT,
) -> tuple[Optional[Path], str]:
    """Decide whether E2E-primary mode should run for *task*.

    Activation rules:
      1. Env `TOMOE_E2E_PRIMARY_TASKS` == "none"/"0" -> disabled.
      2. Env `TOMOE_E2E_CHECKPOINT` -> force explicit checkpoint path.
      3. Env `TOMOE_E2E_PRIMARY_TASKS` lists *task* (or "all") -> load task specialist
         or multi-task checkpoint even in canary/unpromoted mode.
      4. Default (auto): load ONLY if `models/e2e_policy/registry.json` lists a
         gate-promoted checkpoint for *task*.
    """
    raw_env = os.environ.get("TOMOE_E2E_PRIMARY_TASKS", "").strip()
    if raw_env.lower() in ("0", "false", "none", "off"):
        return None, "disabled_by_env"

    explicit_ckpt = os.environ.get("TOMOE_E2E_CHECKPOINT", "").strip()
    if explicit_ckpt:
        p = Path(explicit_ckpt)
        if p.is_file():
            return p, "explicit_env_checkpoint"
        return None, "explicit_env_checkpoint_missing"

    forced = False
    if raw_env:
        if raw_env.lower() in ("1", "true", "all", "*"):
            forced = True
        else:
            forced = task in {x.strip() for x in raw_env.split(",") if x.strip()}

    # Check live demotion sidecar before promoted_by_task (fail-closed even while an
    # in-flight flywheel cycle runs with an older gate in memory).
    demoted_path = registry_path.with_name("demoted_tasks.json")
    demoted_entry = None
    if not forced and demoted_path.is_file():
        try:
            demoted_map = json.loads(demoted_path.read_text(encoding="utf-8"))
            if isinstance(demoted_map, dict) and isinstance(demoted_map.get(task), dict):
                demoted_entry = demoted_map[task]
        except Exception:
            demoted_entry = None

    # Check registry promoted entry first
    if registry_path.is_file():
        try:
            reg = json.loads(registry_path.read_text(encoding="utf-8"))
            p_str = (reg.get("promoted_by_task") or {}).get(task)
            resolved_p = _resolve_portable_ckpt_path(
                str(p_str or ""),
                registry_path=registry_path,
                model_root=model_root,
            )
            if resolved_p is not None:
                if demoted_entry is not None:
                    if demoted_entry.get("block_all"):
                        return None, "demoted_live_failure"
                    cur_ckpt_id = str(((reg.get("models") or {}).get(task) or {}).get("ckpt_id") or "")
                    blocked_ids = set(demoted_entry.get("ckpt_ids") or ())
                    if cur_ckpt_id and cur_ckpt_id in blocked_ids:
                        return None, "demoted_ckpt"
                return resolved_p, "promoted_registry"
        except Exception:
            pass

    if forced:
        for cand in (model_root / task / "checkpoint.pt", model_root / "multi" / "checkpoint.pt"):
            if cand.is_file():
                return cand, "forced_canary"
        return None, "forced_no_checkpoint"

    return None, "not_promoted"


class E2EPolicyRuntime:
    """Stateful per-episode inference wrapper around E2EVisualCfCPolicy."""

    def __init__(
        self,
        checkpoint_path: Path,
        task: str,
        *,
        device_str: Optional[str] = None,
        min_conf: float = 0.55,
        min_spatial_conf: float = 0.12,
        forbidden_rects: tuple[tuple[int, int, int, int], ...] = (),
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.task = str(task)
        self.device = torch.device(
            device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.ckpt_id = str(payload.get("ckpt_id") or hashlib.sha1(self.checkpoint_path.read_bytes()).hexdigest()[:8])
        cfg = payload.get("config") or {}
        self.model = E2EVisualCfCPolicy(
            num_tasks=int(cfg.get("num_tasks", 36)),
            num_actions=int(cfg.get("num_actions", len(ACTION_TYPES))),
            fpn_dim=int(cfg.get("fpn_dim", 128)),
            global_dim=int(cfg.get("global_dim", 192)),
            hidden_dim=int(cfg.get("hidden_dim", 192)),
            task_emb_dim=int(cfg.get("task_emb_dim", 32)),
            prev_action_emb_dim=int(cfg.get("prev_action_emb_dim", 16)),
            dropout=0.0,
            pretrained_backbone=False,
        ).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()

        self.safety = SafetyGuard(
            min_conf=min_conf,
            min_spatial_conf=min_spatial_conf,
            min_done_conf=(max(min_conf, 0.85) if min_conf > 0 else 0.0),
            min_actions_before_done=(4 if min_conf > 0 else 0),
            forbidden_rects=forbidden_rects,
        )
        self.reset()

    def reset(self) -> None:
        self._h: Optional[torch.Tensor] = None
        self._prev_h_snapshot: Optional[torch.Tensor] = None
        self._prev_state_snapshot: Optional[tuple] = None
        self._step_idx = 0
        self._last_mono: Optional[float] = None
        self._prev_action_idx = len(ACTION_TYPES)
        self._prev_x1 = self._prev_y1 = self._prev_x2 = self._prev_y2 = 0.0
        self._same_streak = 0
        self._last_action: Optional[PixelAction] = None
        self._outcome_observed = True
        self.safety.reset()

    def _apply_last_outcome(self, changed: Optional[bool]) -> None:
        if self._outcome_observed or changed is None:
            return
        if changed is False and self._prev_action_idx in _SPATIAL_ACTION_IDS:
            self._same_streak += 1
        elif changed is True:
            self._same_streak = 0
        self._outcome_observed = True

    def observe_outcome(self, changed: Optional[bool]) -> None:
        if self._last_action is not None:
            self.safety.observe_outcome(self._last_action, changed)
        elif changed is True:
            self.safety.clear_unchanged_streak()
        self._apply_last_outcome(changed)

    def observe_external_action(
        self,
        kind: str,
        x1: float = 0.0,
        y1: float = 0.0,
        x2: Optional[float] = None,
        y2: Optional[float] = None,
        *,
        changed: Optional[bool] = None,
    ) -> None:
        """Keep recurrent prev-action features synced when DAgger falls back to OAS teacher."""
        # `changed` here is the outcome of the previous step (if observe_outcome wasn't called yet)
        self._apply_last_outcome(changed)
        aid = ACTION_TO_IDX.get(str(kind), len(ACTION_TYPES))
        self._step_idx += 1
        self._prev_action_idx = aid
        self._prev_x1 = float(x1)
        self._prev_y1 = float(y1)
        self._prev_x2 = float(x1 if x2 is None else x2)
        self._prev_y2 = float(y1 if y2 is None else y2)
        self._last_action = None
        self._outcome_observed = False
        self.safety.observe_external_step(changed=changed)

    def rollback_last_step(self) -> None:
        """Undo committed hidden/prev-action state if physical execution failed or was rejected."""
        if self._prev_state_snapshot is not None:
            self._h = self._prev_h_snapshot
            (
                self._step_idx,
                self._prev_action_idx,
                self._prev_x1,
                self._prev_y1,
                self._prev_x2,
                self._prev_y2,
                self._last_action,
                self._outcome_observed,
            ) = self._prev_state_snapshot
            self._prev_state_snapshot = None
            self._prev_h_snapshot = None

    def predict(
        self,
        image_rgb: np.ndarray,
        *,
        last_changed: Optional[bool] = None,
        dt_s: Optional[float] = None,
    ) -> tuple[PixelAction, SafetyVerdict, float]:
        """Run one visual + temporal forward pass and check hard safety guard.

        Returns: (raw_action, safety_verdict, latency_ms)
        """
        t0 = time.perf_counter()
        now = t0
        if dt_s is None:
            dt_val = 1.0 if self._last_mono is None else max(0.05, min(120.0, now - self._last_mono))
        else:
            dt_val = max(0.05, min(120.0, float(dt_s)))
        self._last_mono = now

        img_chw = preprocess_rgb(image_rgb)
        img_t = torch.from_numpy(img_chw).unsqueeze(0).to(self.device, non_blocking=True)
        tid_t = torch.tensor([task_to_id(self.task)], dtype=torch.long, device=self.device)
        pact_t = torch.tensor([self._prev_action_idx], dtype=torch.long, device=self.device)
        sc_np = build_step_scalar(
            self._prev_x1,
            self._prev_y1,
            self._prev_x2,
            self._prev_y2,
            last_changed,
            dt_val,
            self._step_idx,
            self._same_streak,
        )
        sc_t = torch.from_numpy(sc_np).unsqueeze(0).to(self.device, non_blocking=True)
        dt_t = torch.tensor([[dt_val]], dtype=torch.float32, device=self.device)

        prev_h = self._h
        action, next_h = self.model.step(img_t, tid_t, pact_t, sc_t, dt_t, prev_h)
        verdict = self.safety.check(action)

        # Only commit hidden & prev-action state when safety allows the action
        if verdict.allowed and verdict.sanitized is not None:
            self._prev_h_snapshot = prev_h
            self._prev_state_snapshot = (
                self._step_idx,
                self._prev_action_idx,
                self._prev_x1,
                self._prev_y1,
                self._prev_x2,
                self._prev_y2,
                self._last_action,
                self._outcome_observed,
            )
            self._h = next_h
            act = verdict.sanitized
            self._step_idx += 1
            self._last_action = act
            self._prev_action_idx = ACTION_TO_IDX.get(act.kind, len(ACTION_TYPES))
            self._prev_x1, self._prev_y1 = float(act.x1), float(act.y1)
            self._prev_x2, self._prev_y2 = float(act.x2), float(act.y2)
            self._outcome_observed = False
        else:
            self._prev_h_snapshot = None
            self._prev_state_snapshot = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return action, verdict, latency_ms


def _jitter_click(
    x: int,
    y: int,
    *,
    jitter_px: float = 5.0,
    forbidden_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[int, int]:
    """Inject small human-like click dispersion while respecting screen & forbidden rects."""
    if jitter_px <= 0:
        return int(x), int(y)
    from . import SCREEN_H, SCREEN_W, clamp_pixel

    for _ in range(6):
        dx = random.gauss(0.0, jitter_px * 0.6)
        dy = random.gauss(0.0, jitter_px * 0.6)
        dx = max(-jitter_px, min(jitter_px, dx))
        dy = max(-jitter_px, min(jitter_px, dy))
        jx, jy = clamp_pixel(x + dx, y + dy, SCREEN_W, SCREEN_H)
        if not any(rx1 <= jx <= rx2 and ry1 <= jy <= ry2 for rx1, ry1, rx2, ry2 in forbidden_rects):
            return jx, jy
    return int(x), int(y)


def execute_pixel_action(
    device,
    action: PixelAction,
    *,
    task: str = "",
    jitter_px: float = 0.0,
    forbidden_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> bool:
    """Execute a pure pixel action directly on *device* without any OAS RuleImage."""
    if action.kind == "click":
        cx, cy = _jitter_click(action.x1, action.y1, jitter_px=jitter_px, forbidden_rects=forbidden_rects)
        ctrl = f"E2E_CLICK_{task or 'ACT'}"
        # Pass control_check=False so OAS's click_limit=4 never deadlocks on E2E's
        # single control name; SafetyGuard owns anti-loop and forbidden-rect protection.
        try:
            res = device.click(cx, cy, control_name=ctrl, control_check=False)
        except TypeError:
            res = device.click(cx, cy, control_name=ctrl)
        return res is not False

    if action.kind == "drag":
        # Prefer DraftDuel hold-drag-release for card deployment; fallback to device.drag/swipe
        if task == "DraftDuel":
            try:
                from tasks.DraftDuel.field_drag import drag_to_field

                return bool(drag_to_field(device, (action.x1, action.y1), (action.x2, action.y2), name="E2E_DRAG"))
            except Exception:
                pass
        if hasattr(device, "drag") and callable(device.drag):
            res = device.drag((action.x1, action.y1), (action.x2, action.y2), name="E2E_DRAG")
            return res is not False
        device.swipe((action.x1, action.y1), (action.x2, action.y2), control_name="E2E_DRAG_SWIPE")
        return True

    if action.kind == "swipe":
        res = device.swipe((action.x1, action.y1), (action.x2, action.y2), control_name="E2E_SWIPE")
        return res is not False

    if action.kind == "back":
        if hasattr(device, "press_escape") and callable(device.press_escape):
            try:
                device.press_escape()
                return True
            except Exception:
                return False
        return False

    if action.kind == "wait":
        time.sleep(max(0.5, min(5.0, float(action.wait_s))))
        return True

    if action.kind == "done":
        return True

    return False
