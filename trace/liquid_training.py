"""Episode-batched behaviour cloning; only validation selects checkpoints.

Truncated BPTT detaches memory, it does not reset it at chunk boundaries.
Padding/unknown labels never contribute to loss. Test labels are not inputs
to fitting, early stopping, temperature calibration or feature construction.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def collate(sequences, device):
    batch = len(sequences)
    length = max(len(s.labels) for s in sequences)
    dimension = sequences[0].features.shape[1]
    features = np.zeros((batch, length, dimension), dtype=np.float32)
    labels = np.full((batch, length), -1, dtype=np.int64)
    deltas = np.ones((batch, length), dtype=np.float32)
    resets = np.zeros((batch, length), dtype=np.bool_)
    valid = np.zeros((batch, length), dtype=np.bool_)
    for row, seq in enumerate(sequences):
        n = len(seq.labels)
        features[row, :n] = seq.features
        labels[row, :n] = seq.labels
        deltas[row, :n] = seq.deltas
        resets[row, :n] = seq.resets
        valid[row, :n] = True
    return tuple(torch.as_tensor(x, device=device)
                 for x in (features, labels, deltas, resets, valid))


def probabilities(model, sequences, device="cpu", batch=8, unroll=32):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch):
            selected = sequences[start:start + batch]
            features, _, deltas, resets, valid = collate(selected, device)
            hidden, chunks = None, []
            for offset in range(0, features.shape[1], unroll):
                sl = slice(offset, offset + unroll)
                logits, hidden = model(features[:, sl], deltas[:, sl], resets[:, sl],
                                       hidden, valid[:, sl])
                chunks.append(logits.softmax(-1).cpu().numpy())
            output = np.concatenate(chunks, axis=1)
            predictions.extend(output[row, :len(seq.labels)]
                               for row, seq in enumerate(selected))
    return np.concatenate(predictions, axis=0)


def known_nll(probs, labels):
    known = labels >= 0
    if not known.any():
        raise ValueError("validation has no labels known to the training vocabulary")
    return float(-np.log(np.clip(probs[known, labels[known]], 1e-12, 1.0)).mean())


def fit_policy(model, train, val, *, device="cpu", epochs=30, batch=8,
               unroll=32, lr=1e-3, l2=1e-4, patience=6, seed=0, on_epoch=None,
               label_smoothing=0.0, scheduler="none", adaptive_batch=False,
               min_steps_per_epoch=0, ema_decay=0.0):
    if any((s.labels < 0).any() for s in train):
        raise ValueError("training labels must all be in the training vocabulary")
    val_labels = np.concatenate([s.labels for s in val])
    if not (val_labels >= 0).any():
        raise ValueError("validation has no known labels; collect more expert data")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=l2)
    eff_batch = (max(1, min(batch, max(2, len(train) // 4)))
                 if adaptive_batch and len(train) < batch * 3 else batch)
    warmup_epochs = max(1, min(5, epochs // 10)) if scheduler == "cosine" and epochs >= 6 else 0
    use_ema = float(ema_decay) > 0.0
    ema_state = ({k: v.detach().clone() for k, v in model.state_dict().items()}
                 if use_ema else None)
    rng = np.random.default_rng(seed)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if scheduler == "cosine":
            if warmup_epochs and epoch <= warmup_epochs:
                cur_lr = lr * (0.2 + 0.8 * (epoch / warmup_epochs))
            else:
                denom = max(1, epochs - warmup_epochs)
                progress = min(1.0, max(0.0, (epoch - warmup_epochs) / denom))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress))))
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
        model.train()
        total_loss, total_steps, opt_steps = 0.0, 0, 0
        while True:
            order = rng.permutation(len(train))
            for start in range(0, len(order), eff_batch):
                selected = [train[i] for i in order[start:start + eff_batch]]
                features, labels, deltas, resets, valid = collate(selected, device)
                hidden = None
                for offset in range(0, features.shape[1], unroll):
                    sl = slice(offset, offset + unroll)
                    mask = valid[:, sl] & (labels[:, sl] >= 0)
                    n = int(mask.sum().item())
                    if n == 0:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    logits, hidden = model(features[:, sl], deltas[:, sl], resets[:, sl],
                                           hidden, valid[:, sl])
                    loss = nn.functional.cross_entropy(
                        logits[mask], labels[:, sl][mask],
                        label_smoothing=float(label_smoothing),
                    )
                    if not torch.isfinite(loss):
                        raise ValueError("non-finite training loss")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if use_ema:
                        with torch.no_grad():
                            d = float(ema_decay)
                            for k, v in model.state_dict().items():
                                if v.is_floating_point():
                                    ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                                else:
                                    ema_state[k].copy_(v.detach())
                    opt_steps += 1
                    if hidden is not None:
                        hidden = hidden.detach()
                    total_loss += float(loss.item()) * n
                    total_steps += n
            if opt_steps >= max(1, int(min_steps_per_epoch)):
                break
        pval = probabilities(model, val, device, batch, unroll)
        val_loss = known_nll(pval, val_labels)
        val_top1 = float(((pval.argmax(1) == val_labels) & (val_labels >= 0)).mean())
        chosen_state = None
        if use_ema and epoch >= max(3, warmup_epochs):
            raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            pval_ema = probabilities(model, val, device, batch, unroll)
            ema_val_loss = known_nll(pval_ema, val_labels)
            ema_val_top1 = float(((pval_ema.argmax(1) == val_labels) & (val_labels >= 0)).mean())
            model.load_state_dict(raw_backup)
            if ema_val_loss < val_loss:
                val_loss, val_top1 = ema_val_loss, ema_val_top1
                chosen_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
        history.append({"epoch": epoch, "train_loss": total_loss / total_steps,
                        "val_loss": val_loss, "val_top1": val_top1})
        if on_epoch is not None:
            on_epoch(history[-1])
        print(f"{model.kind:>3} epoch {epoch:02d}/{epochs} "
              f"train_loss={total_loss / total_steps:.4f} "
              f"val_loss={val_loss:.4f} val_top1={val_top1:.4f}", flush=True)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = (chosen_state if chosen_state is not None
                          else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "best_val_loss": best_loss, "history": history,
        "train_seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def forward_latency(model, sequences, device="cpu", max_steps=100):
    """Warm, single-observation forward latency, not screenshot/OCR latency."""
    synchronize = (torch.cuda.synchronize if str(device).startswith("cuda") else lambda: None)
    model.eval()
    x, _, dt, rst, _ = collate(sequences[:1], device)
    timings = []
    with torch.inference_mode():
        for _ in range(10):
            model(x[:, :1], dt[:, :1], rst[:, :1])
        synchronize()
        for seq in sequences:
            x, _, dt, rst, _ = collate([seq], device)
            hidden = None
            for step in range(len(seq.labels)):
                synchronize()
                started = time.perf_counter()
                _, hidden = model(x[:, step:step + 1], dt[:, step:step + 1],
                                  rst[:, step:step + 1], hidden)
                synchronize()
                timings.append((time.perf_counter() - started) * 1000)
                if len(timings) >= max_steps:
                    break
            if len(timings) >= max_steps:
                break
    return {"samples": len(timings), "device": str(device),
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "scope": "warm policy forward only; excludes perception and device I/O"}
