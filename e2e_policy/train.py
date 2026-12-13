"""GPU trainer for the End-to-End Visual + Liquid-CfC Coordinate Policy.

Usage:
    # Train unified policy on priority hard tasks (or all available trajectories):
    python -m e2e_policy.train --tasks DraftDuel WantedQuests KekkaiUtilize --epochs 25

    # Train single-task specialist:
    python -m e2e_policy.train --task DraftDuel --epochs 30

    # Train on all recorded + bootstrapped episodes:
    python -m e2e_policy.train --all --epochs 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import ACTION_TYPES, MODEL_ROOT, PRIORITY_TASKS, REGISTRY_PATH, TRAJECTORY_ROOT
from .dataset import E2ESequenceDataset, discover_episodes, is_live_episode, prepare_batch_images, split_episodes
from .eval import benchmark_inference, check_promotion_gate, composite_val_score, evaluate_model
from .model import E2EVisualCfCPolicy, compute_e2e_loss, load_compatible_state_dict


def _compute_action_weights(episodes: list[dict], device: torch.device) -> torch.Tensor:
    """Compute inverse-sqrt class weights ONLY over present action classes.

    Absent classes (count==0, e.g. drag/back in click+swipe tasks) stay at 1.0 and
    are excluded from the normalization mean so rare present classes like `swipe`
    and `done` are never crushed down to 0.5.
    """
    counts = torch.zeros(len(ACTION_TYPES), dtype=torch.float32)
    from . import ACTION_TO_IDX

    for ep in episodes:
        for s in ep["steps"]:
            if s.get("kind") in ("click", "drag", "swipe") and s.get("changed") is False:
                continue
            aid = ACTION_TO_IDX.get(s.get("kind"))
            if aid is not None:
                counts[aid] += 1.0

    present = counts > 0
    weights = torch.ones(len(ACTION_TYPES), dtype=torch.float32)
    if int(present.sum().item()) >= 2:
        total = counts[present].sum()
        inv = (total / counts[present]).sqrt()
        inv = inv / inv.mean()
        weights[present] = inv.clamp(0.5, 4.0)
    return weights.to(device)


def _freeze_backbone_bn(model: E2EVisualCfCPolicy) -> None:
    """Keep MobileNetV3 BatchNorm running stats frozen during small-batch warm-start fine-tuning."""
    for m in model.visual.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def _state_ckpt_id(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha1()
    for k in sorted(state_dict.keys()):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        # Hash lightweight deterministic slice + shape for fast stable id
        flat = t.reshape(-1)
        step = max(1, flat.numel() // 64)
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(flat[::step].float().numpy().tobytes())
    return h.hexdigest()[:8]


def _update_registry(
    registry_path: Path,
    model_key: str,
    tasks_covered: list[str],
    checkpoint_path: Path,
    promoted: bool,
    gate_reasons: list[str],
    val_metrics: dict,
    bench: dict,
    *,
    ckpt_id: str = "",
    promoted_checkpoint_path: Optional[Path] = None,
    shadow_metrics: Optional[dict] = None,
) -> dict:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    if registry_path.is_file():
        try:
            reg = json.loads(registry_path.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
    else:
        reg = {}

    models_map = reg.setdefault("models", {})
    entry = {
        "checkpoint": str(checkpoint_path),
        "ckpt_id": ckpt_id,
        "tasks": tasks_covered,
        "promoted": bool(promoted),
        "gate_reasons": list(gate_reasons),
        "val_metrics": val_metrics,
        "benchmark": bench,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if isinstance(shadow_metrics, dict) and shadow_metrics:
        entry["shadow_metrics"] = shadow_metrics
    models_map[model_key] = entry

    promoted_by_task = reg.setdefault("promoted_by_task", {})
    prom_path = str(promoted_checkpoint_path or checkpoint_path)
    for t in tasks_covered:
        if promoted:
            promoted_by_task[t] = prom_path

    reg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = registry_path.with_name(registry_path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, registry_path)
    return reg


def train_e2e_policy(
    *,
    tasks: Optional[Iterable[str]] = None,
    trajectory_root: Path = TRAJECTORY_ROOT,
    output_dir: Optional[Path] = None,
    model_key: Optional[str] = None,
    epochs: int = 20,
    batch_size: int = 4,
    seq_len: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 5e-4,
    dropout: float = 0.2,
    patience: int = 10,
    recency_half_life_days: float = 14.0,
    val_ratio: float = 0.2,
    seed: int = 42,
    pretrained_backbone: bool = True,
    device_str: Optional[str] = None,
    registry_path: Path = REGISTRY_PATH,
    min_val_episodes: int = 5,
    min_val_steps: int = 60,
    init_from: Optional[Path] = None,
    replay_episodes: Optional[list[dict]] = None,
    replay_ratio: float = 0.2,
    shared_frame_cache: Optional[dict] = None,
    require_live_val: bool = True,
    shadow_metrics: Optional[dict] = None,
    require_live_shadow: bool = False,
    keep_best_existing: bool = True,
    on_epoch: Optional[Callable[[int, int, dict], None]] = None,
) -> dict:
    torch.manual_seed(seed)
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_list = list(tasks) if tasks else None
    # Keep changed=False frames inside sequences (loss-masked in dataset) so CfC
    # observes real changed_false / same_spot_streak recovery transitions.
    episodes = discover_episodes([trajectory_root], tasks=task_list, include_unchanged=True)
    if not episodes:
        return {"ok": False, "error": f"No training episodes found under {trajectory_root} for tasks={task_list}"}

    train_eps, val_eps = split_episodes(episodes, val_ratio=val_ratio, seed=seed, live_only_val=True)
    eval_eps = val_eps if val_eps else train_eps

    covered_tasks = sorted({ep["task"] for ep in episodes})
    key = model_key or (covered_tasks[0] if len(covered_tasks) == 1 else "multi")
    out_dir = Path(output_dir) if output_dir else (MODEL_ROOT / key)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional replay mix for warm-started specialists (prevents forgetting shared courtyard/back/dialog UI)
    effective_train_eps = list(train_eps)
    replay_added = 0
    if replay_episodes and replay_ratio > 0 and len(covered_tasks) == 1:
        val_ids = {ep["episode_id"] for ep in val_eps}
        cand_replay = [
            ep for ep in replay_episodes
            if ep["task"] != covered_tasks[0] and ep["episode_id"] not in val_ids and is_live_episode(ep)
        ]
        if cand_replay:
            n_rep = max(1, min(len(cand_replay), int(round(len(train_eps) * replay_ratio))))
            rng_rep = random.Random(seed + len(train_eps))
            chosen = rng_rep.sample(cand_replay, n_rep)
            effective_train_eps.extend(chosen)
            replay_added = len(chosen)

    frame_cache = shared_frame_cache if shared_frame_cache is not None else {}
    pin_mem = device.type == "cuda"
    train_ds = E2ESequenceDataset(
        effective_train_eps,
        seq_len=seq_len,
        augment=True,
        seed=seed,
        recency_half_life_days=recency_half_life_days,
        mask_unchanged_loss=True,
        shared_frame_cache=frame_cache,
        raw_uint8=True,
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False, pin_memory=pin_mem)

    # Build persistent validation DataLoader ONCE (avoids re-decoding val JPEGs every epoch!)
    val_ds = E2ESequenceDataset(
        eval_eps,
        seq_len=seq_len,
        augment=False,
        recency_half_life_days=0.0,
        mask_unchanged_loss=True,
        shared_frame_cache=frame_cache,
        raw_uint8=True,
    )
    val_dl = DataLoader(val_ds, batch_size=max(batch_size, 8), shuffle=False, num_workers=0, pin_memory=pin_mem)

    warm_started = False
    model = E2EVisualCfCPolicy(dropout=dropout, pretrained_backbone=pretrained_backbone and init_from is None).to(device)
    if init_from is not None and Path(init_from).is_file():
        try:
            init_payload = torch.load(Path(init_from), map_location=device, weights_only=False)
            if isinstance(init_payload, dict) and isinstance(init_payload.get("state_dict"), dict):
                load_compatible_state_dict(model, init_payload["state_dict"])
                warm_started = True
        except Exception:
            warm_started = False

    action_weights = _compute_action_weights(effective_train_eps, device)
    # Differential LR: gently fine-tune MobileNetV3 backbone while training FPN/CfC/heads at full LR
    eff_lr = lr * 0.5 if warm_started else lr
    backbone_mult = 0.15 if warm_started else 0.25
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("visual.stage_")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("visual.stage_")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": eff_lr * backbone_mult},
            {"params": head_params, "lr": eff_lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"

    best_score = -1e9
    best_state = None
    best_val: dict = {}
    no_improve = 0
    history: list[dict] = []
    t_start = time.perf_counter()

    for ep_i in range(1, epochs + 1):
        model.train()
        if warm_started:
            _freeze_backbone_bn(model)
        ep_loss = 0.0
        n_steps = 0
        for batch in train_dl:
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            imgs_t = prepare_batch_images(batch_dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_sequence(
                    images=imgs_t,
                    task_ids=batch_dev["task_ids"],
                    prev_actions=batch_dev["prev_actions"],
                    step_scalars=batch_dev["step_scalars"],
                    dts=batch_dev["dts"],
                )
                loss, _ = compute_e2e_loss(out, batch_dev, action_weights=action_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        val_m = evaluate_model(model, eval_eps, device, seq_len=seq_len, batch_size=batch_size, dataloader=val_dl)
        score = composite_val_score(val_m)
        row = {
            "epoch": ep_i,
            "train_loss": round(ep_loss / max(1, n_steps), 4),
            "val_loss": val_m["loss"],
            "val_action_acc": val_m["action_acc"],
            "val_macro_action_acc": val_m.get("macro_action_acc", val_m["action_acc"]),
            "val_hit_40px": val_m["coord_hit_40px"],
            "val_hit_60px": val_m["coord_hit_60px"],
            "val_mean_px_err": val_m["mean_px_err"],
        }
        history.append(row)
        print(
            f"[e2e_train] ep {ep_i:02d}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} act_acc={row['val_action_acc']:.3f} "
            f"macro_act={row['val_macro_action_acc']:.3f} hit60={row['val_hit_60px']:.3f} "
            f"med_err={val_m['median_px_err']:.1f}px",
            flush=True,
        )
        if callable(on_epoch):
            try:
                on_epoch(ep_i, epochs, {**row, "val_median_px_err": val_m["median_px_err"]})
            except Exception:
                pass
        if score > best_score + 1e-4 or best_state is None:
            best_score = score
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience and ep_i >= 8:
                print(f"[e2e_train] early stop at ep {ep_i}/{epochs} (no improvement for {no_improve} epochs)", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Compare candidate against existing checkpoint.pt on the EXACT SAME deterministic val_dl
    ckpt_path = out_dir / "checkpoint.pt"
    cand_path = out_dir / "candidate.pt"
    replaced_existing = True
    prev_val_on_same_split: Optional[dict] = None
    if keep_best_existing and ckpt_path.is_file() and val_eps:
        try:
            old_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
            old_cfg = old_payload.get("config") or {}
            old_model = E2EVisualCfCPolicy(
                num_tasks=int(old_cfg.get("num_tasks", 36)),
                num_actions=int(old_cfg.get("num_actions", len(ACTION_TYPES))),
                fpn_dim=int(old_cfg.get("fpn_dim", 128)),
                global_dim=int(old_cfg.get("global_dim", 192)),
                hidden_dim=int(old_cfg.get("hidden_dim", 192)),
                task_emb_dim=int(old_cfg.get("task_emb_dim", 32)),
                prev_action_emb_dim=int(old_cfg.get("prev_action_emb_dim", 16)),
                dropout=0.0,
                pretrained_backbone=False,
            ).to(device)
            old_model.load_state_dict(old_payload["state_dict"], strict=True)
            prev_val_on_same_split = evaluate_model(
                old_model, eval_eps, device, seq_len=seq_len, batch_size=batch_size, dataloader=val_dl
            )
            old_score = composite_val_score(prev_val_on_same_split)
            if best_score < old_score - 1e-4:
                # Keep existing stronger checkpoint; still save candidate.pt for audit
                replaced_existing = False
                best_val = prev_val_on_same_split
                model = old_model
                best_state = {k: v.detach().cpu().clone() for k, v in old_model.state_dict().items()}
                print(
                    f"[e2e_train] kept existing {key} checkpoint "
                    f"(old_score={old_score:.4f} > cand_score={best_score:.4f})",
                    flush=True,
                )
        except Exception:
            replaced_existing = True

    # Only allow promotion when real held-out validation episodes exist
    strict_val_metrics = best_val if val_eps else {**best_val, "episodes": 0, "live_episodes": 0, "steps": 0}
    promoted, gate_reasons = check_promotion_gate(
        strict_val_metrics,
        min_val_episodes=min_val_episodes,
        min_val_steps=min_val_steps,
        require_live_val=require_live_val,
        shadow_metrics=shadow_metrics,
        require_live_shadow=require_live_shadow,
    )
    bench = benchmark_inference(model, device)

    final_state = best_state or model.state_dict()
    ckpt_id = _state_ckpt_id(final_state)
    payload_out = {
        "format": "tomoe_e2e_visual_cfc_v2",
        "ckpt_id": ckpt_id,
        "model_key": key,
        "tasks": covered_tasks,
        "config": model.config_dict(),
        "state_dict": final_state,
        "val_metrics": best_val,
        "has_heldout_val": bool(val_eps),
        "promoted": promoted,
        "gate_reasons": gate_reasons,
        "benchmark": bench,
        "warm_started": warm_started,
        "replay_added": replay_added,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # Always write candidate atomically; only replace checkpoint.pt when candidate won
    tmp_cand = cand_path.with_name(cand_path.name + f".{os.getpid()}.tmp")
    torch.save(payload_out, tmp_cand)
    os.replace(tmp_cand, cand_path)
    if replaced_existing or not ckpt_path.is_file():
        tmp_ckpt = ckpt_path.with_name(ckpt_path.name + f".{os.getpid()}.tmp")
        torch.save(payload_out, tmp_ckpt)
        os.replace(tmp_ckpt, ckpt_path)

    promoted_path: Optional[Path] = None
    if promoted:
        promoted_path = out_dir / "promoted.pt"
        tmp_prom = promoted_path.with_name(promoted_path.name + f".{os.getpid()}.tmp")
        torch.save(payload_out, tmp_prom)
        os.replace(tmp_prom, promoted_path)

    report = {
        "ok": True,
        "model_key": key,
        "ckpt_id": ckpt_id,
        "tasks": covered_tasks,
        "train_episodes": len(train_eps),
        "train_steps": sum(len(e["steps"]) for e in train_eps),
        "val_episodes": len(val_eps),
        "val_steps": sum(len(e["steps"]) for e in val_eps),
        "checkpoint": str(ckpt_path),
        "replaced_existing": replaced_existing,
        "warm_started": warm_started,
        "replay_added": replay_added,
        "promoted": promoted,
        "gate_reasons": gate_reasons,
        "best_val": best_val,
        "prev_val_on_same_split": prev_val_on_same_split,
        "shadow_metrics": shadow_metrics,
        "benchmark": bench,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "history_tail": history[-5:],
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _update_registry(
        registry_path,
        key,
        covered_tasks,
        ckpt_path,
        promoted,
        gate_reasons,
        best_val,
        bench,
        ckpt_id=ckpt_id,
        promoted_checkpoint_path=promoted_path,
        shadow_metrics=shadow_metrics,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tomoe AI E2E Visual + Liquid-CfC Coordinate Policy")
    ap.add_argument("--task", default=None, help="Train a single task specialist (e.g. DraftDuel)")
    ap.add_argument("--tasks", nargs="+", default=None, help="List of tasks to train jointly")
    ap.add_argument("--all", action="store_true", help="Train on all tasks found under data/e2e_trajectories")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--recency-half-life-days", type=float, default=14.0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.all:
        tasks = None
    elif args.task:
        tasks = [args.task]
    elif args.tasks:
        tasks = args.tasks
    else:
        tasks = list(PRIORITY_TASKS)

    report = train_e2e_policy(
        tasks=tasks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        recency_half_life_days=args.recency_half_life_days,
        pretrained_backbone=not args.no_pretrained,
        device_str=args.device,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
