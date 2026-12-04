"""Shared training/evaluation helpers for the distillation pipeline.

Used by tools/train.py, tools/experiment.py and tools/gate.py. Pure numpy.

Data protocol
-------------
Training data are (symbolic state, action) pairs from OAS run logs. Episodes
are the unit of splitting: no episode may appear in two roles. The recommended
protocol is a *day split* (train on older days, validate on one day, test on
the newest day) with training restricted to successful episodes. Failed
episodes are kept for error analysis, never silently treated as expert data.

Unknown test labels are encoded as -1 and count as misses; they are never
silently mapped onto vocabulary entry 0.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np

from trace.episodes import segment
from trace.features import build_featurizer
from trace.pairs import extract_pairs
from trace.parse import parse_file
from trace.task_names import task_name

ROLES = ("train", "val", "test")


LOG_GLOB_PATTERNS = ("*_tomoe*.txt", "*_chess.txt")


def collect_log_paths(args):
    paths = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            for pat in LOG_GLOB_PATTERNS:
                paths.extend(sorted(p.glob(pat)))
        else:
            paths.append(p)
    return paths


def load_episodes(paths):
    episodes = []
    for path in paths:
        episodes.extend(segment(parse_file(path)))
    episodes.sort(key=lambda e: (e.start, e.task))
    return episodes


def episode_day(ep) -> str:
    return ep.start.strftime("%Y-%m-%d")


def episode_key(ep) -> str:
    return f"{ep.task}|{ep.start.isoformat()}"


def day_split(episodes, val_days=(), test_days=()):
    """Assign episodes to train/val/test by calendar day.

    Episodes on unlisted days go to train. A day may not appear in both val
    and test. Returns {role: [Episode]} with no episode in two roles.
    """
    val_days, test_days = set(val_days), set(test_days)
    if val_days & test_days:
        raise ValueError(f"day in both val and test: {sorted(val_days & test_days)}")
    out = {r: [] for r in ROLES}
    for ep in episodes:
        day = episode_day(ep)
        role = "test" if day in test_days else "val" if day in val_days else "train"
        out[role].append(ep)
    return out


def pairs_for(episodes, outcomes=None):
    """Extract pairs, optionally filtering by episode outcome."""
    if outcomes is not None:
        outcomes = set(outcomes)
        episodes = [ep for ep in episodes if ep.outcome in outcomes]
    out = []
    for ep in episodes:
        out.extend(extract_pairs(ep))
    return out


def build_dataset(paths, val_days=(), test_days=(), train_outcomes=("success",),
                  eval_outcomes=("success",)):
    """Parse logs -> episodes -> pairs with a frozen day split.

    Returns (train, val, test, meta). `meta` records exactly which episode
    keys landed in each role, so an experiment is reproducible.
    """
    episodes = load_episodes(collect_log_paths(paths))
    eps = day_split(episodes, val_days, test_days)
    train = pairs_for(eps["train"], train_outcomes)
    val = pairs_for(eps["val"], eval_outcomes)
    test = pairs_for(eps["test"], eval_outcomes)
    meta = {
        "val_days": sorted(set(val_days)),
        "test_days": sorted(set(test_days)),
        "train_outcomes": sorted(train_outcomes),
        "eval_outcomes": sorted(eval_outcomes),
        "episodes": {r: [episode_key(ep) for ep in eps[r]] for r in ROLES},
        "pairs": {"train": len(train), "val": len(val), "test": len(test)},
        "outcomes": {r: dict(Counter(ep.outcome for ep in eps[r])) for r in ROLES},
    }
    return train, val, test, meta


def temp_split(paths, val_days=(), test_days=(), train_outcomes=("success",)):
    """Legacy two-way 80/20 split, useful for ad-hoc inspection only.

    Kept for tools/errors.py and older notes; experiment runs must use
    build_dataset with an explicit day split.
    """
    episodes = load_episodes(paths)
    eps = [ep for ep in episodes if ep.outcome in set(train_outcomes)
           or not train_outcomes]
    ep_pairs = [(ep, extract_pairs(ep)) for ep in eps]
    ep_pairs = [(ep, ps) for ep, ps in ep_pairs if ps]
    cut = int(len(ep_pairs) * 0.8)
    train = [p for _, ps in ep_pairs[:cut] for p in ps]
    test = [p for _, ps in ep_pairs[cut:] for p in ps]
    return train, test, ep_pairs, episodes


def train_softmax(X, y, n_classes, epochs=120, batch=512, lr=0.1,
                  l2=1e-4, seed=0, log_every=None, sample_weight=None):
    rng = np.random.default_rng(seed)
    dim = X.shape[1]
    W = np.zeros((n_classes, dim), dtype=np.float32)
    b = np.zeros(n_classes, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    step = 0
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
    for epoch in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            sel = perm[s:s + batch]
            xb, yb = X[sel], y[sel]
            logits = xb @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            logits /= logits.sum(axis=1, keepdims=True)
            logits[np.arange(len(yb)), yb] -= 1.0
            if sw is not None:
                wb = sw[sel][:, None]
                gW = (logits.T @ xb) / wb.sum() + l2 * W
                gb = (logits * wb).sum(axis=0) / wb.sum()
            else:
                gW = (logits.T @ xb) / len(yb) + l2 * W
                gb = logits.mean(axis=0)
            step += 1
            for param, grad, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * (grad * grad)
                mhat = m / (1 - beta1 ** step)
                vhat = v / (1 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:4d}  train top-1 {accuracy(X, y, W, b) * 100:5.1f}%")
    return W, b


def train_mlp(X, y, n_classes, hidden=256, epochs=80, batch=256, lr=1e-3,
              l2=1e-4, seed=0, log_every=None):
    """One-hidden-layer ReLU MLP, trained with Adam + softmax cross-entropy.

    A small nonlinear model is the audited comparison against the linear
    softmax; it stays pure numpy and trains on CPU in minutes.
    """
    rng = np.random.default_rng(seed)
    n, dim = X.shape
    W1 = rng.normal(0, np.sqrt(2.0 / dim), (dim, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, n_classes)).astype(np.float32)
    b2 = np.zeros(n_classes, dtype=np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for epoch in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            sel = perm[s:s + batch]
            xb, yb = X[sel], y[sel]
            h = xb @ W1 + b1
            h = np.maximum(h, 0.0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            logits /= logits.sum(axis=1, keepdims=True)
            logits[np.arange(len(yb)), yb] -= 1.0
            gW2 = h.T @ logits / len(yb) + l2 * W2
            gb2 = logits.mean(axis=0)
            gh = logits @ W2.T
            gh[h <= 0] = 0.0
            gW1 = xb.T @ gh / len(yb) + l2 * W1
            gb1 = gh.mean(axis=0)
            step += 1
            for param, grad, mm, vv in zip(params, (gW1, gb1, gW2, gb2), m, v):
                mm *= beta1; mm += (1 - beta1) * grad
                vv *= beta2; vv += (1 - beta2) * (grad * grad)
                mhat = mm / (1 - beta1 ** step)
                vhat = vv / (1 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:4d}  train top-1 {accuracy(X, y, W1, b1, W2, b2) * 100:5.1f}%")
    return W1, b1, W2, b2


def _forward(X, params):
    if len(params) == 4:
        W1, b1, W2, b2 = params
        h = np.maximum(X @ W1 + b1, 0.0)
        z = h @ W2 + b2
    else:
        W, b = params
        z = X @ W.T + b
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def logits_of(X, W, b):
    return _forward(X, (W, b))


def accuracy(X, y, W, b):
    pred = logits_of(X, W, b).argmax(axis=1)
    ok = pred == y
    if (y < 0).any():
        ok = ok & (y >= 0)
    return float(ok.mean())


def topk_acc(X, y, W, b, k=3):
    p = logits_of(X, W, b)
    kk = min(k, p.shape[1])
    top = np.argpartition(-p, kk - 1, axis=1)[:, :kk]
    ok = np.array([y[i] >= 0 and y[i] in top[i] for i in range(len(y))])
    return float(ok.mean())


def majority_baseline(train, test, fz):
    """B1: (task, page) majority label — the Phase 1 counting baseline."""
    table = defaultdict(Counter)
    for p in train:
        table[p.context][fz.label(p)] += 1
    hit = 0
    for p in test:
        c = table.get(p.context)
        if c and c.most_common(1)[0][0] == fz.label(p):
            hit += 1
    return hit / max(1, len(test))


def encode_labels(pairs, fz, unknown=-1):
    """Label indices; labels absent from the TRAIN vocabulary become -1."""
    return np.array([fz.vocabs["label"].index.get(fz.label(p), unknown)
                     for p in pairs], dtype=np.int64)


def expected_calibration_error(probs, correct, bins=10):
    """ECE over max-probability bins (0 = perfectly calibrated)."""
    maxp = probs.max(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (maxp >= lo) & (maxp < hi if hi < 1.0 else maxp <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - maxp[sel].mean())
    return float(ece)


def evaluate(pairs, y, probs, fz, conf=0.7):
    """Global + per-task + calibration metrics for one role."""
    pred = probs.argmax(axis=1)
    maxp = probs.max(axis=1)
    ok = (pred == y) & (y >= 0)
    by_task = defaultdict(list)
    for i, p in enumerate(pairs):
        by_task[p.task].append(i)
    tasks = {}
    for task, idxs in by_task.items():
        idxs = np.array(idxs)
        t_ok = ok[idxs]
        safe = maxp[idxs] >= conf
        tasks[task] = {
            "name": task_name(task),
            "n": int(len(idxs)),
            "top1": round(float(t_ok.mean()), 4),
            "safe_n": int(safe.sum()),
            "precision": round(float(t_ok[safe].mean()), 4) if safe.any() else 0.0,
            "coverage": round(float(safe.mean()), 4),
        }
    macro = float(np.mean([v["top1"] for v in tasks.values()])) if tasks else 0.0
    safe = maxp >= conf
    return {
        "n": len(pairs),
        "top1": round(float(ok.mean()), 4) if len(pairs) else 0.0,
        "top3": round(topk_probs(probs, y, 3), 4) if len(pairs) else 0.0,
        "macro_top1": round(macro, 4),
        "unknown_labels": int((y < 0).sum()),
        "precision_at_conf": round(float(ok[safe].mean()), 4) if safe.any() else 0.0,
        "coverage_at_conf": round(float(safe.mean()), 4) if len(pairs) else 0.0,
        "ece": round(expected_calibration_error(probs, ok), 4),
        "tasks": tasks,
    }


def apply_temperature(probs, temperature):
    """Recalibrate softmax probabilities with p^(1/T), renormalised."""
    t = max(float(temperature), 1e-3)
    if abs(t - 1.0) < 1e-9:
        return probs
    z = np.log(np.clip(probs, 1e-12, 1.0)) / t
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def fit_temperature(probs, y, lo=0.25, hi=8.0, iters=80, prior_strength=0.0):
    """Fit one temperature on a validation role by minimising NLL.

    Test data must never be used here. Unknown labels (y < 0) are ignored.
    Optional ``prior_strength`` adds a gentle (prior_strength / n) * (log T)^2
    Bayesian prior around T=1.0 to prevent small, 100%-accurate validation
    splits from collapsing T to the lower bound.
    Returns 1.0 when there is nothing to fit.
    """
    keep = y >= 0
    if not keep.any():
        return 1.0
    logits = np.log(np.clip(probs[keep], 1e-12, 1.0))
    labels = y[keep]
    rows = np.arange(len(labels))
    log_lo, log_hi = np.log(lo), np.log(hi)
    prior_coeff = float(prior_strength) / max(1, len(labels)) if prior_strength > 0 else 0.0

    def nll(log_t):
        z = logits / np.exp(log_t)
        z -= z.max(axis=1, keepdims=True)
        z -= np.log(np.exp(z).sum(axis=1, keepdims=True))
        loss = float(-z[rows, labels].mean())
        if prior_coeff > 0.0:
            loss += prior_coeff * float(log_t * log_t)
        return loss

    # golden-section search in log space (NLL is convex in log T here)
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = log_lo, log_hi
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = nll(d)
    return float(np.exp((a + b) / 2.0))


def topk_probs(probs, y, k=3):
    kk = min(k, probs.shape[1])
    top = np.argpartition(-probs, kk - 1, axis=1)[:, :kk]
    ok = np.array([y[i] >= 0 and y[i] in top[i] for i in range(len(y))])
    return float(ok.mean())
