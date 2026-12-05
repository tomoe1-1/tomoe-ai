"""Episode-level evaluation, latency/VRAM benchmark, and promotion gate for E2E policy."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import ACTION_TYPES, GRID_H, GRID_W, IDX_TO_ACTION, INPUT_H, INPUT_W, SCREEN_H, SCREEN_W
from .dataset import E2ESequenceDataset
from .model import E2EVisualCfCPolicy, STEP_SCALAR_DIM, compute_e2e_loss, decode_spatial_point


@torch.no_grad()
def evaluate_model(
    model: E2EVisualCfCPolicy,
    episodes: list[dict],
    device: torch.device,
    seq_len: int = 8,
    batch_size: int = 8,
) -> dict:
    """Evaluate action accuracy and pixel-coordinate accuracy on held-out episodes."""
    if not episodes:
        return {
            "episodes": 0,
            "steps": 0,
            "loss": 0.0,
            "action_acc": 0.0,
            "spatial_steps": 0,
            "coord_hit_40px": 0.0,
            "coord_hit_60px": 0.0,
            "mean_px_err": 0.0,
            "end_steps": 0,
            "end_hit_60px": 0.0,
            "per_action": {},
        }

    model.eval()
    ds = E2ESequenceDataset(episodes, seq_len=seq_len, augment=False, recency_half_life_days=0.0)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    total_loss = 0.0
    n_batches = 0
    total_steps = 0
    correct_actions = 0

    spatial_steps = 0
    hit_40 = 0
    hit_60 = 0
    px_errs: list[float] = []

    end_steps = 0
    end_hit_60 = 0
    end_errs: list[float] = []

    per_action_tot: dict[str, int] = {}
    per_action_ok: dict[str, int] = {}

    for batch in dl:
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model.forward_sequence(
            images=batch_dev["images"],
            task_ids=batch_dev["task_ids"],
            prev_actions=batch_dev["prev_actions"],
            step_scalars=batch_dev["step_scalars"],
            dts=batch_dev["dts"],
        )
        loss, _ = compute_e2e_loss(out, batch_dev)
        total_loss += float(loss.item())
        n_batches += 1

        B, T = batch_dev["action_ids"].shape
        pred_acts = out["action_logits"].argmax(dim=-1).cpu()
        tgt_acts = batch["action_ids"]
        valid = batch["valid_mask"]
        s_logits = out["start_logits"].cpu()
        s_off = out["start_offset"].cpu()
        e_logits = out["end_logits"].cpu()
        e_off = out["end_offset"].cpu()

        for b in range(B):
            for t in range(T):
                if valid[b, t].item() < 0.5:
                    continue
                total_steps += 1
                ta = int(tgt_acts[b, t].item())
                pa = int(pred_acts[b, t].item())
                tname = IDX_TO_ACTION[ta]
                per_action_tot[tname] = per_action_tot.get(tname, 0) + 1
                if pa == ta:
                    correct_actions += 1
                    per_action_ok[tname] = per_action_ok.get(tname, 0) + 1

                if ta <= 2:  # click / drag / swipe
                    spatial_steps += 1
                    px, py, _ = decode_spatial_point(s_logits[b, t], s_off[b, t])
                    tx = float(batch["x1"][b, t].item())
                    ty = float(batch["y1"][b, t].item())
                    err = math.hypot(px - tx, py - ty)
                    px_errs.append(err)
                    if err <= 40.0:
                        hit_40 += 1
                    if err <= 60.0:
                        hit_60 += 1

                if ta in (1, 2):  # drag / swipe end point
                    end_steps += 1
                    px2, py2, _ = decode_spatial_point(e_logits[b, t], e_off[b, t])
                    tx2 = float(batch["x2"][b, t].item())
                    ty2 = float(batch["y2"][b, t].item())
                    err2 = math.hypot(px2 - tx2, py2 - ty2)
                    end_errs.append(err2)
                    if err2 <= 60.0:
                        end_hit_60 += 1

    per_action = {
        k: {
            "count": per_action_tot[k],
            "acc": round(per_action_ok.get(k, 0) / max(1, per_action_tot[k]), 4),
        }
        for k in sorted(per_action_tot)
    }

    return {
        "episodes": len(episodes),
        "steps": total_steps,
        "loss": round(total_loss / max(1, n_batches), 4),
        "action_acc": round(correct_actions / max(1, total_steps), 4),
        "spatial_steps": spatial_steps,
        "coord_hit_40px": round(hit_40 / max(1, spatial_steps), 4) if spatial_steps else 0.0,
        "coord_hit_60px": round(hit_60 / max(1, spatial_steps), 4) if spatial_steps else 0.0,
        "mean_px_err": round(float(np.mean(px_errs)), 2) if px_errs else 0.0,
        "median_px_err": round(float(np.median(px_errs)), 2) if px_errs else 0.0,
        "end_steps": end_steps,
        "end_hit_60px": round(end_hit_60 / max(1, end_steps), 4) if end_steps else 0.0,
        "mean_end_px_err": round(float(np.mean(end_errs)), 2) if end_errs else 0.0,
        "per_action": per_action,
    }


@torch.no_grad()
def benchmark_inference(
    model: E2EVisualCfCPolicy,
    device: torch.device,
    warmup: int = 5,
    iters: int = 30,
) -> dict:
    """Measure single-step inference latency (ms) and peak VRAM (MB)."""
    model.eval()
    img = torch.randn((1, 3, INPUT_H, INPUT_W), device=device)
    tid = torch.zeros((1,), dtype=torch.long, device=device)
    pact = torch.full((1,), len(ACTION_TYPES), dtype=torch.long, device=device)
    sc = torch.zeros((1, STEP_SCALAR_DIM), device=device)
    dt = torch.ones((1, 1), device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    h = None
    for _ in range(warmup):
        _, h = model.step(img, tid, pact, sc, dt, h)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _, h = model.step(img, tid, pact, sc, dt, h)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "device": str(device),
        "params": n_params,
        "params_m": round(n_params / 1e6, 3),
        "latency_ms_per_step": round(elapsed_ms, 2),
        "peak_vram_mb": peak_vram_mb,
    }


def check_promotion_gate(
    val_metrics: dict,
    *,
    min_val_episodes: int = 3,
    min_val_steps: int = 30,
    min_action_acc: float = 0.85,
    min_coord_hit_60px: float = 0.80,
) -> tuple[bool, list[str]]:
    """Only promote a checkpoint to E2E-primary when held-out accuracy is proven."""
    reasons: list[str] = []
    if val_metrics.get("episodes", 0) < min_val_episodes:
        reasons.append(f"val_episodes={val_metrics.get('episodes', 0)}<{min_val_episodes}")
    if val_metrics.get("steps", 0) < min_val_steps:
        reasons.append(f"val_steps={val_metrics.get('steps', 0)}<{min_val_steps}")
    if val_metrics.get("action_acc", 0.0) < min_action_acc:
        reasons.append(f"action_acc={val_metrics.get('action_acc', 0.0):.3f}<{min_action_acc}")
    if val_metrics.get("spatial_steps", 0) > 0 and val_metrics.get("coord_hit_60px", 0.0) < min_coord_hit_60px:
        reasons.append(f"coord_hit_60px={val_metrics.get('coord_hit_60px', 0.0):.3f}<{min_coord_hit_60px}")
    return (len(reasons) == 0), reasons
