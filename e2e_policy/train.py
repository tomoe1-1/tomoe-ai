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
import json
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
from torch.utils.data import DataLoader

from . import ACTION_TYPES, MODEL_ROOT, PRIORITY_TASKS, REGISTRY_PATH, TRAJECTORY_ROOT
from .dataset import E2ESequenceDataset, discover_episodes, split_episodes
from .eval import benchmark_inference, check_promotion_gate, evaluate_model
from .model import E2EVisualCfCPolicy, compute_e2e_loss


def _compute_action_weights(episodes: list[dict], device: torch.device) -> torch.Tensor:
    counts = torch.ones(len(ACTION_TYPES), dtype=torch.float32)
    from . import ACTION_TO_IDX

    for ep in episodes:
        for s in ep["steps"]:
            aid = ACTION_TO_IDX.get(s.get("kind"))
            if aid is not None:
                counts[aid] += 1.0
    # Mild inverse-sqrt weighting prevents rare drag/swipe/wait/done from vanishing
    inv = (counts.sum() / counts).sqrt()
    inv = inv / inv.mean()
    return inv.clamp(0.5, 4.0).to(device)


def _update_registry(
    registry_path: Path,
    model_key: str,
    tasks_covered: list[str],
    checkpoint_path: Path,
    promoted: bool,
    gate_reasons: list[str],
    val_metrics: dict,
    bench: dict,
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
    models_map[model_key] = {
        "checkpoint": str(checkpoint_path),
        "tasks": tasks_covered,
        "promoted": bool(promoted),
        "gate_reasons": list(gate_reasons),
        "val_metrics": val_metrics,
        "benchmark": bench,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    promoted_by_task = reg.setdefault("promoted_by_task", {})
    for t in tasks_covered:
        if promoted:
            promoted_by_task[t] = str(checkpoint_path)

    reg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    registry_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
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
    min_val_episodes: int = 3,
    min_val_steps: int = 30,
    on_epoch: Optional[Callable[[int, int, dict], None]] = None,
) -> dict:
    torch.manual_seed(seed)
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_list = list(tasks) if tasks else None
    episodes = discover_episodes([trajectory_root], tasks=task_list, include_unchanged=False)
    if not episodes:
        return {"ok": False, "error": f"No training episodes found under {trajectory_root} for tasks={task_list}"}

    train_eps, val_eps = split_episodes(episodes, val_ratio=val_ratio, seed=seed)
    eval_eps = val_eps if val_eps else train_eps

    covered_tasks = sorted({ep["task"] for ep in episodes})
    key = model_key or (covered_tasks[0] if len(covered_tasks) == 1 else "multi")
    out_dir = Path(output_dir) if output_dir else (MODEL_ROOT / key)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = E2ESequenceDataset(
        train_eps,
        seq_len=seq_len,
        augment=True,
        seed=seed,
        recency_half_life_days=recency_half_life_days,
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    model = E2EVisualCfCPolicy(dropout=dropout, pretrained_backbone=pretrained_backbone).to(device)
    action_weights = _compute_action_weights(train_eps, device)
    # Differential LR: gently fine-tune MobileNetV3 backbone while training FPN/CfC/heads at full LR
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("visual.stage_")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("visual.stage_")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.25},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"

    best_score = -1.0
    best_state = None
    best_val: dict = {}
    no_improve = 0
    history: list[dict] = []
    t_start = time.perf_counter()

    for ep_i in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in train_dl:
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_sequence(
                    images=batch_dev["images"],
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

        val_m = evaluate_model(model, eval_eps, device, seq_len=seq_len, batch_size=batch_size)
        # Composite score prioritizes both correct action type and pixel accuracy
        score = 0.45 * val_m["action_acc"] + 0.55 * val_m["coord_hit_60px"] - 0.02 * val_m["loss"]
        row = {
            "epoch": ep_i,
            "train_loss": round(ep_loss / max(1, n_steps), 4),
            "val_loss": val_m["loss"],
            "val_action_acc": val_m["action_acc"],
            "val_hit_40px": val_m["coord_hit_40px"],
            "val_hit_60px": val_m["coord_hit_60px"],
            "val_mean_px_err": val_m["mean_px_err"],
        }
        history.append(row)
        print(
            f"[e2e_train] ep {ep_i:02d}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} act_acc={row['val_action_acc']:.3f} "
            f"hit60={row['val_hit_60px']:.3f} med_err={val_m['median_px_err']:.1f}px",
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

    # Only allow promotion when real held-out validation episodes exist
    strict_val_metrics = best_val if val_eps else {**best_val, "episodes": 0, "steps": 0}
    promoted, gate_reasons = check_promotion_gate(
        strict_val_metrics,
        min_val_episodes=min_val_episodes,
        min_val_steps=min_val_steps,
    )
    bench = benchmark_inference(model, device)

    ckpt_path = out_dir / "checkpoint.pt"
    torch.save(
        {
            "format": "tomoe_e2e_visual_cfc_v1",
            "model_key": key,
            "tasks": covered_tasks,
            "config": model.config_dict(),
            "state_dict": best_state or model.state_dict(),
            "val_metrics": best_val,
            "has_heldout_val": bool(val_eps),
            "promoted": promoted,
            "gate_reasons": gate_reasons,
            "benchmark": bench,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        ckpt_path,
    )

    report = {
        "ok": True,
        "model_key": key,
        "tasks": covered_tasks,
        "train_episodes": len(train_eps),
        "train_steps": sum(len(e["steps"]) for e in train_eps),
        "val_episodes": len(val_eps),
        "val_steps": sum(len(e["steps"]) for e in val_eps),
        "checkpoint": str(ckpt_path),
        "promoted": promoted,
        "gate_reasons": gate_reasons,
        "best_val": best_val,
        "benchmark": bench,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "history_tail": history[-5:],
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _update_registry(registry_path, key, covered_tasks, ckpt_path, promoted, gate_reasons, best_val, bench)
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
