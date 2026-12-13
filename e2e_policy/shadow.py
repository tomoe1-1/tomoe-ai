"""Live shadow evaluation for the End-to-End Visual + Liquid-CfC policy.

While the OAS / teacher engine is still in control, the small model silently
predicts an action on the exact same pre-action frame for every executed step.
Its prediction is NEVER executed. We compare it with what the engine really did
and persist the comparison next to each recorded step, giving a large, honest,
on-policy accuracy signal (hundreds of steps per day) instead of relying only on
tiny offline holdouts.

The recurrent state is teacher-forced: after each comparison the previous-action
inputs are set to the engine's real action, exactly like training sequences.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import ACTION_TO_IDX, ACTION_TYPES, MODEL_ROOT, REGISTRY_PATH, TRAJECTORY_ROOT

SHADOW_HIT_PX = 60.0
SHADOW_HIGH_CONF = 0.55
SPATIAL_KINDS = ("click", "drag", "swipe")
_SPATIAL_ACTION_IDS = frozenset(ACTION_TO_IDX[k] for k in SPATIAL_KINDS)


def shadow_enabled() -> bool:
    raw = os.environ.get("TOMOE_E2E_SHADOW", "").strip().lower()
    return raw not in ("0", "false", "no", "off", "none")


def _specialist_healthy_in_registry(task: str, registry_path: Path) -> bool:
    """Reject tiny/overfit specialists (e.g. 0%-hit AreaBoss) so multi stays active."""
    if not registry_path.is_file():
        return True
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        entry = (reg.get("models") or {}).get(str(task))
        if not isinstance(entry, dict):
            return True
        if entry.get("promoted"):
            return True
        vm = entry.get("val_metrics") or {}
        return (
            int(vm.get("episodes") or 0) >= 2
            and int(vm.get("steps") or 0) >= 20
            and float(vm.get("coord_hit_60px") or 0.0) >= 0.40
        )
    except Exception:
        return True


def resolve_shadow_checkpoint(
    task: str,
    model_root: Path = MODEL_ROOT,
    *,
    registry_path: Optional[Path] = None,
) -> Optional[Path]:
    reg_p = registry_path if registry_path is not None else (model_root / "registry.json")
    spec = model_root / str(task) / "checkpoint.pt"
    if spec.is_file() and _specialist_healthy_in_registry(str(task), reg_p):
        return spec
    multi = model_root / "multi" / "checkpoint.pt"
    if multi.is_file():
        return multi
    return spec if spec.is_file() else None


class ShadowEvaluator:
    """Loads the checkpoint in a background thread on CPU (zero GPU VRAM contention)."""

    def __init__(self, checkpoint_path: Path, task: str, *, device_str: Optional[str] = None, background: bool = True):
        self.checkpoint_path = Path(checkpoint_path)
        self.task = str(task)
        self.model_key = self.checkpoint_path.parent.name
        self.ckpt_id = ""
        # Default to CPU so two MuMu emulators + GPU flywheel never contend for VRAM
        self._device_str = device_str or os.environ.get("TOMOE_E2E_SHADOW_DEVICE", "cpu").strip() or "cpu"
        self._ready = threading.Event()
        self._load_error: Optional[str] = None
        self._model = None
        self._device = None
        self._h = None
        self._step_idx = 0
        self._prev_action_idx = len(ACTION_TYPES)
        self._prev = (0.0, 0.0, 0.0, 0.0)
        self._same_streak = 0
        self._stats = {
            "steps": 0, "kind_match": 0, "spatial": 0, "hit60": 0,
            "high_conf_spatial": 0, "high_conf_hit60": 0,
            "err_sum": 0.0, "errs": [], "latency_ms_sum": 0.0, "skipped_not_ready": 0,
        }
        if background:
            threading.Thread(target=self._load, name="e2e-shadow-load", daemon=True).start()
        else:
            self._load()

    def _load(self) -> None:
        try:
            import torch
            from .model import E2EVisualCfCPolicy

            dev = torch.device(self._device_str)
            payload = torch.load(self.checkpoint_path, map_location=dev, weights_only=False)
            self.ckpt_id = str(payload.get("ckpt_id") or hashlib.sha1(self.checkpoint_path.read_bytes()).hexdigest()[:8])
            cfg = payload.get("config") or {}
            model = E2EVisualCfCPolicy(
                num_tasks=int(cfg.get("num_tasks", 36)),
                num_actions=int(cfg.get("num_actions", len(ACTION_TYPES))),
                fpn_dim=int(cfg.get("fpn_dim", 128)),
                global_dim=int(cfg.get("global_dim", 192)),
                hidden_dim=int(cfg.get("hidden_dim", 192)),
                task_emb_dim=int(cfg.get("task_emb_dim", 32)),
                prev_action_emb_dim=int(cfg.get("prev_action_emb_dim", 16)),
                dropout=0.0,
                pretrained_backbone=False,
            ).to(dev)
            model.load_state_dict(payload["state_dict"], strict=True)
            model.eval()
            self._model, self._device = model, dev
        except Exception as exc:  # never break the live run
            self._load_error = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            self._ready.set()

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self._model is not None

    def wait_ready(self, timeout: float = 30.0) -> bool:
        self._ready.wait(timeout)
        return self.ready

    def _update_streak_from_last_outcome(self, last_changed: Optional[bool]) -> None:
        if last_changed is False and self._prev_action_idx in _SPATIAL_ACTION_IDS:
            self._same_streak += 1
        elif last_changed is True:
            self._same_streak = 0

    def _advance_history(self, kind: str, x1: float, y1: float, x2: float, y2: float) -> None:
        aid = ACTION_TO_IDX.get(kind, len(ACTION_TYPES))
        self._step_idx += 1
        self._prev_action_idx = aid
        self._prev = (float(x1), float(y1), float(x2), float(y2))

    def evaluate(
        self,
        image_rgb: np.ndarray,
        *,
        kind: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        dt_s: float,
        last_changed: Optional[bool],
    ) -> Optional[dict]:
        kind = str(kind)
        # Strictly causal: update same_streak solely from the PREVIOUS step's kind & outcome
        self._update_streak_from_last_outcome(last_changed)
        if not self.ready:
            self._stats["skipped_not_ready"] += 1
            # Still keep causal prev_action / step_idx synced while background load finishes
            self._advance_history(kind, x1, y1, x2, y2)
            return None
        try:
            import torch
            from . import task_to_id
            from .dataset import build_step_scalar, preprocess_rgb

            t0 = time.perf_counter()
            dt_val = max(0.05, min(120.0, float(dt_s or 1.0)))
            img_t = torch.from_numpy(preprocess_rgb(image_rgb)).unsqueeze(0).to(self._device)
            tid_t = torch.tensor([task_to_id(self.task)], dtype=torch.long, device=self._device)
            pact_t = torch.tensor([self._prev_action_idx], dtype=torch.long, device=self._device)
            sc = build_step_scalar(*self._prev, last_changed, dt_val, self._step_idx, self._same_streak)
            sc_t = torch.from_numpy(sc).unsqueeze(0).to(self._device)
            dt_t = torch.tensor([[dt_val]], dtype=torch.float32, device=self._device)
            with torch.no_grad():
                pred, self._h = self._model.step(img_t, tid_t, pact_t, sc_t, dt_t, self._h)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            res = {
                "shadow_model": self.model_key,
                "shadow_ckpt_id": self.ckpt_id,
                "shadow_kind": pred.kind,
                "shadow_x": int(pred.x1),
                "shadow_y": int(pred.y1),
                "shadow_conf": round(float(pred.conf), 3),
                "shadow_kind_match": pred.kind == kind,
                "shadow_latency_ms": round(latency_ms, 1),
            }
            st = self._stats
            st["steps"] += 1
            st["kind_match"] += int(pred.kind == kind)
            st["latency_ms_sum"] += latency_ms
            if kind in SPATIAL_KINDS:
                err = math.hypot(float(pred.x1) - float(x1), float(pred.y1) - float(y1))
                hit = err <= SHADOW_HIT_PX
                res["shadow_err_px"] = round(err, 1)
                res["shadow_hit60"] = hit
                st["spatial"] += 1
                st["hit60"] += int(hit)
                if float(pred.conf) >= SHADOW_HIGH_CONF:
                    st["high_conf_spatial"] += 1
                    st["high_conf_hit60"] += int(hit)
                st["err_sum"] += err
                st["errs"].append(err)

            # Teacher forcing: next step conditions on the engine's real action.
            self._advance_history(kind, x1, y1, x2, y2)
            return res
        except Exception as exc:
            self._load_error = self._load_error or f"eval {type(exc).__name__}: {exc}"[:300]
            self._advance_history(kind, x1, y1, x2, y2)
            return None

    def summary(self) -> dict:
        st = self._stats
        errs = sorted(st["errs"])
        out = {
            "model": self.model_key,
            "ckpt_id": self.ckpt_id,
            "device": self._device_str,
            "checkpoint": str(self.checkpoint_path),
            "steps": st["steps"],
            "spatial_steps": st["spatial"],
            "kind_acc": round(st["kind_match"] / st["steps"], 4) if st["steps"] else None,
            "hit60": round(st["hit60"] / st["spatial"], 4) if st["spatial"] else None,
            "high_conf_spatial": st["high_conf_spatial"],
            "high_conf_hit60": (
                round(st["high_conf_hit60"] / st["high_conf_spatial"], 4)
                if st["high_conf_spatial"]
                else None
            ),
            "median_err_px": round(errs[len(errs) // 2], 1) if errs else None,
            "avg_latency_ms": round(st["latency_ms_sum"] / st["steps"], 1) if st["steps"] else None,
            "skipped_not_ready": st["skipped_not_ready"],
        }
        if self._load_error:
            out["error"] = self._load_error
        return out


def _empty_shadow_bucket() -> dict:
    return {
        "steps": 0,
        "kind_match": 0,
        "spatial": 0,
        "hit60": 0,
        "hc_spatial": 0,
        "hc_hit60": 0,
        "chg_spatial": 0,
        "chg_hit60": 0,
        "errs": [],
        "latest_ckpt_id": "",
        "latest_ts": 0.0,
    }


def _record_shadow_step(bucket: dict, rec: dict, ts: float) -> None:
    bucket["steps"] += 1
    bucket["kind_match"] += int(bool(rec.get("shadow_kind_match")))
    cid = str(rec.get("shadow_ckpt_id") or "")
    if cid and ts >= bucket["latest_ts"]:
        bucket["latest_ts"] = ts
        bucket["latest_ckpt_id"] = cid
    if "shadow_err_px" in rec:
        hit = int(bool(rec.get("shadow_hit60")))
        bucket["spatial"] += 1
        bucket["hit60"] += hit
        if float(rec.get("shadow_conf") or 0.0) >= SHADOW_HIGH_CONF:
            bucket["hc_spatial"] += 1
            bucket["hc_hit60"] += hit
        if rec.get("changed") is True:
            bucket["chg_spatial"] += 1
            bucket["chg_hit60"] += hit
        bucket["errs"].append(float(rec["shadow_err_px"]))


def _finalize_shadow_bucket(d: dict) -> dict:
    errs = sorted(d["errs"])
    out = {
        "steps": d["steps"],
        "spatial_steps": d["spatial"],
        "kind_acc": round(d["kind_match"] / d["steps"], 4) if d["steps"] else None,
        "hit60": round(d["hit60"] / d["spatial"], 4) if d["spatial"] else None,
        "high_conf_steps": d["hc_spatial"],
        "high_conf_hit60": round(d["hc_hit60"] / d["hc_spatial"], 4) if d["hc_spatial"] else None,
        "changed_true_hit60": round(d["chg_hit60"] / d["chg_spatial"], 4) if d["chg_spatial"] else None,
        "median_err_px": round(errs[len(errs) // 2], 1) if errs else None,
    }
    if d.get("latest_ckpt_id"):
        out["latest_ckpt_id"] = d["latest_ckpt_id"]
    return out


def _effective_shadow_hit60(metrics: Optional[dict]) -> float:
    if not metrics:
        return 0.0
    val = metrics.get("changed_true_hit60")
    if val is None:
        val = metrics.get("hit60")
    return float(val or 0.0)


def _select_gate_shadow(
    cur: Optional[dict],
    rec24: Optional[dict],
    *,
    target_ckpt_id: str = "",
    min_shadow_steps: int = 60,
    regression_guard_steps: int = 20,
) -> dict:
    """Choose promotion-gate shadow metrics: prefer current ckpt, fallback to recent 24h.

    Prevents 2-3 day old weak checkpoints from dragging down a strong current model,
    while guarding against a regressing new checkpoint riding on an older 24h average.
    """
    cur_sp = int((cur or {}).get("spatial_steps") or 0)
    rec_sp = int((rec24 or {}).get("spatial_steps") or 0)

    if cur and cur_sp >= min_shadow_steps:
        out = dict(cur)
        out["shadow_scope"] = "current_ckpt"
        if target_ckpt_id:
            out["target_ckpt_id"] = target_ckpt_id
        if rec24 and rec_sp > 0:
            out["recent_24h_spatial_steps"] = rec_sp
            out["recent_24h_hit60"] = round(_effective_shadow_hit60(rec24), 4)
        return out

    if rec24 and rec_sp >= min_shadow_steps:
        if cur and cur_sp >= regression_guard_steps and _effective_shadow_hit60(cur) < _effective_shadow_hit60(rec24):
            out = dict(cur)
            out["shadow_scope"] = "current_ckpt_guard"
            if target_ckpt_id:
                out["target_ckpt_id"] = target_ckpt_id
            out["recent_24h_spatial_steps"] = rec_sp
            out["recent_24h_hit60"] = round(_effective_shadow_hit60(rec24), 4)
            return out
        out = dict(rec24)
        out["shadow_scope"] = "recent_24h"
        if target_ckpt_id:
            out["target_ckpt_id"] = target_ckpt_id
        out["current_ckpt_spatial_steps"] = cur_sp
        if cur and cur_sp > 0:
            out["current_ckpt_hit60"] = round(_effective_shadow_hit60(cur), 4)
        return out

    # Neither window reached min_shadow_steps: report whichever has richer coverage.
    if cur and cur_sp >= rec_sp and (cur_sp > 0 or int(cur.get("steps") or 0) > 0):
        out = dict(cur)
        out["shadow_scope"] = "current_ckpt"
        if target_ckpt_id:
            out["target_ckpt_id"] = target_ckpt_id
        return out
    if rec24 and (rec_sp > 0 or int(rec24.get("steps") or 0) > 0):
        out = dict(rec24)
        out["shadow_scope"] = "recent_24h"
        if target_ckpt_id:
            out["target_ckpt_id"] = target_ckpt_id
        out["current_ckpt_spatial_steps"] = cur_sp
        if cur and cur_sp > 0:
            out["current_ckpt_hit60"] = round(_effective_shadow_hit60(cur), 4)
        return out
    out = _finalize_shadow_bucket(_empty_shadow_bucket())
    out["shadow_scope"] = "none"
    if target_ckpt_id:
        out["target_ckpt_id"] = target_ckpt_id
    return out


def _load_ckpt_ids_from_registry(registry_path: Path) -> dict[str, str]:
    if not registry_path.is_file():
        return {}
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        models = reg.get("models") or {}
        return {
            str(k): str(v.get("ckpt_id") or "")
            for k, v in models.items()
            if isinstance(v, dict) and v.get("ckpt_id")
        }
    except Exception:
        return {}


def aggregate_shadow(
    root: Path = TRAJECTORY_ROOT,
    since_hours: float = 72.0,
    ckpt_id_by_task: Optional[dict[str, str]] = None,
) -> dict:
    """Aggregate live shadow comparisons from recorded steps (per task + overall)."""
    cutoff = time.time() - since_hours * 3600.0
    by_task: dict[str, dict] = {}
    if not Path(root).is_dir():
        return {"since_hours": since_hours, "tasks": {}, "overall": {}}
    for steps_file in Path(root).glob("*/*/steps.jsonl"):
        try:
            if steps_file.stat().st_mtime < cutoff:
                continue
            for line in steps_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if '"shadow_kind"' not in line:
                    continue
                rec = json.loads(line)
                ts = float(rec.get("ts") or 0)
                if ts < cutoff:
                    continue
                task_name = str(rec.get("task"))
                if ckpt_id_by_task and task_name in ckpt_id_by_task:
                    want_id = ckpt_id_by_task[task_name]
                    if want_id and str(rec.get("shadow_ckpt_id") or "") != want_id:
                        continue
                t = by_task.setdefault(task_name, _empty_shadow_bucket())
                _record_shadow_step(t, rec, ts)
        except Exception:
            continue

    total = _empty_shadow_bucket()
    for d in by_task.values():
        for k in ("steps", "kind_match", "spatial", "hit60", "hc_spatial", "hc_hit60", "chg_spatial", "chg_hit60"):
            total[k] += d[k]
        total["errs"].extend(d["errs"])
    return {
        "since_hours": since_hours,
        "tasks": {k: _finalize_shadow_bucket(v) for k, v in sorted(by_task.items())},
        "overall": _finalize_shadow_bucket(total),
    }


def aggregate_shadow_for_gate(
    root: Path = TRAJECTORY_ROOT,
    *,
    registry_path: Optional[Path] = None,
    ckpt_id_by_model: Optional[dict[str, str]] = None,
    ckpt_since_hours: float = 72.0,
    fallback_since_hours: float = 24.0,
    min_shadow_steps: int = 60,
    regression_guard_steps: int = 20,
) -> dict:
    """Single-pass shadow aggregation for promotion gates and live monitoring.

    For each model (specialist task or ``multi``), prefers on-policy shadow metrics
    recorded by the model's current ``ckpt_id`` (up to ``ckpt_since_hours``) once it
    reaches ``min_shadow_steps``. Before enough steps accumulate on the new checkpoint,
    falls back to a shorter ``fallback_since_hours`` (default 24h) window—unless the
    current checkpoint already shows a regression over ``regression_guard_steps``.
    """
    reg_p = Path(registry_path) if registry_path is not None else REGISTRY_PATH
    ckpt_map = dict(ckpt_id_by_model) if ckpt_id_by_model is not None else _load_ckpt_ids_from_registry(reg_p)
    want_multi = str(ckpt_map.get("multi") or "")

    now = time.time()
    cutoff_ckpt = now - ckpt_since_hours * 3600.0
    cutoff_24h = now - fallback_since_hours * 3600.0
    cutoff_scan = min(cutoff_ckpt, cutoff_24h)

    cur_by_task: dict[str, dict] = {}
    cur_multi = _empty_shadow_bucket()
    rec24_by_task: dict[str, dict] = {}
    rec24_multi = _empty_shadow_bucket()
    rec24_overall = _empty_shadow_bucket()

    if Path(root).is_dir():
        for steps_file in Path(root).glob("*/*/steps.jsonl"):
            try:
                if steps_file.stat().st_mtime < cutoff_scan:
                    continue
                for line in steps_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if '"shadow_kind"' not in line:
                        continue
                    rec = json.loads(line)
                    ts = float(rec.get("ts") or 0)
                    if ts < cutoff_scan:
                        continue
                    task_name = str(rec.get("task"))
                    sh_model = str(rec.get("shadow_model") or "")
                    sh_ckpt = str(rec.get("shadow_ckpt_id") or "")

                    if ts >= cutoff_ckpt:
                        want_task = str(ckpt_map.get(task_name) or "")
                        if want_task and sh_ckpt == want_task and sh_model in ("", task_name):
                            _record_shadow_step(cur_by_task.setdefault(task_name, _empty_shadow_bucket()), rec, ts)
                        if want_multi and sh_ckpt == want_multi and sh_model in ("", "multi"):
                            _record_shadow_step(cur_multi, rec, ts)

                    if ts >= cutoff_24h:
                        _record_shadow_step(rec24_by_task.setdefault(task_name, _empty_shadow_bucket()), rec, ts)
                        _record_shadow_step(rec24_overall, rec, ts)
                        if sh_model == "multi":
                            _record_shadow_step(rec24_multi, rec, ts)
            except Exception:
                continue

    cur_tasks_fin = {k: _finalize_shadow_bucket(v) for k, v in sorted(cur_by_task.items())}
    rec24_tasks_fin = {k: _finalize_shadow_bucket(v) for k, v in sorted(rec24_by_task.items())}
    cur_multi_fin = _finalize_shadow_bucket(cur_multi)
    rec24_multi_fin = _finalize_shadow_bucket(rec24_multi)
    rec24_overall_fin = _finalize_shadow_bucket(rec24_overall)

    all_tasks = sorted(set(cur_tasks_fin) | set(rec24_tasks_fin))
    selected_tasks = {
        t: _select_gate_shadow(
            cur_tasks_fin.get(t),
            rec24_tasks_fin.get(t),
            target_ckpt_id=str(ckpt_map.get(t) or ""),
            min_shadow_steps=min_shadow_steps,
            regression_guard_steps=regression_guard_steps,
        )
        for t in all_tasks
    }
    multi_fallback = rec24_multi_fin if rec24_multi_fin["steps"] > 0 else rec24_overall_fin
    selected_multi = _select_gate_shadow(
        cur_multi_fin if cur_multi_fin["steps"] > 0 else None,
        multi_fallback if multi_fallback["steps"] > 0 else None,
        target_ckpt_id=want_multi,
        min_shadow_steps=min_shadow_steps,
        regression_guard_steps=regression_guard_steps,
    )

    return {
        "since_hours": fallback_since_hours,
        "ckpt_since_hours": ckpt_since_hours,
        "fallback_since_hours": fallback_since_hours,
        "min_shadow_steps": min_shadow_steps,
        "tasks": selected_tasks,
        "multi": selected_multi,
        "overall": rec24_overall_fin,
        "current_ckpt": {
            "tasks": cur_tasks_fin,
            "multi": cur_multi_fin,
        },
        "recent_24h": {
            "tasks": rec24_tasks_fin,
            "multi": rec24_multi_fin,
            "overall": rec24_overall_fin,
        },
    }
