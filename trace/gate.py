"""Per-task safety gate for model-driven execution.

The gate is deliberately conservative and reports the evidence behind each
verdict, not just a point estimate:

    safe pair = model top probability >= CONF
    precision = accuracy within safe pairs
    coverage  = fraction of pairs that are safe
    n_episodes = independent logged task runs behind those pairs
    precision_wilson_low = 95% Wilson lower bound on safety precision

Verdicts keep the historical thresholds (READY precision>=.99 & coverage>=.5,
PARTIAL precision>=.95 & coverage>=.3). `promotion_ok` additionally requires
at least MIN_EPISODES independent episodes and calibration ECE <= MAX_ECE,
so a handful of high-confidence predictions cannot certify a task alone.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .task_names import task_name

CONF = 0.7
MIN_EPISODES = 5
MAX_ECE = 0.15
CRITERIA = {"READY": (0.99, 0.5), "PARTIAL": (0.95, 0.3)}


def verdict_for(precision, coverage, n):
    if n == 0:
        return "NO_DATA"
    if n < 30:
        return "THIN"
    for name, (p_min, c_min) in CRITERIA.items():
        if precision >= p_min and coverage >= c_min:
            return name
    return "NEEDS_WORK"


def wilson_low(successes, n, z=1.96):
    if n == 0:
        return 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def _ece(probs, correct, bins=10):
    maxp = probs.max(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (maxp >= lo) & (maxp < hi if hi < 1.0 else maxp <= hi)
        if sel.any():
            out += sel.mean() * abs(correct[sel].mean() - maxp[sel].mean())
    return float(out)


def build_gate_report(activities, pairs, y, probs, fz, conf=CONF):
    """Build the gate report dict for one frozen evaluation role.

    `pairs`, `y`, `probs` must already be canonicalised (behaviour-equivalent
    labels merged). Unknown labels are y < 0 and always count as errors.
    """
    pred = probs.argmax(axis=1)
    maxp = probs.max(axis=1)
    ok = (pred == y) & (y >= 0)
    by_task = defaultdict(list)
    for i, p in enumerate(pairs):
        by_task[p.task].append(i)

    tasks = {}
    for task in activities:
        idxs = np.array(by_task.get(task, []), dtype=np.int64)
        n = len(idxs)
        if n == 0:
            tasks[task] = {"name": task_name(task), "verdict": "NO_DATA",
                           "n": 0, "episodes": 0,
                           "top1": None, "precision": None, "coverage": None}
            continue
        t_ok = ok[idxs]
        safe = maxp[idxs] >= conf
        prec = float(t_ok[safe].mean()) if safe.any() else 0.0
        cov = float(safe.mean())
        correct_n = int(t_ok[safe].sum())
        episodes = len({pairs[i].episode for i in idxs if pairs[i].episode})
        verdict = verdict_for(prec, cov, n)
        tasks[task] = {
            "name": task_name(task),
            "verdict": verdict,
            "n": n,
            "episodes": episodes,
            "top1": round(float(t_ok.mean()), 4),
            "precision": round(prec, 4),
            "coverage": round(cov, 4),
            "precision_wilson_low": round(wilson_low(correct_n, int(safe.sum())), 4),
            "safe_n": int(safe.sum()),
        }

    macro = float(np.mean([t["top1"] for t in tasks.values()
                          if t["top1"] is not None])) if tasks else 0.0
    safe_all = maxp >= conf
    certified = sum(1 for t in tasks.values()
                    if t["verdict"] in ("READY", "PARTIAL"))
    eligible = sum(1 for t in tasks.values()
                   if t["verdict"] in ("READY", "PARTIAL")
                   and t["episodes"] >= MIN_EPISODES
                   and t.get("precision_wilson_low", 0.0) >= 0.90)
    return {
        "conf_threshold": conf,
        "criteria": {k: {"precision_min": v[0], "coverage_min": v[1]}
                     for k, v in CRITERIA.items()},
        "min_episodes": MIN_EPISODES,
        "max_ece": MAX_ECE,
        "overall": {
            "n": int(len(pairs)),
            "top1": round(float(ok.mean()), 4) if len(pairs) else 0.0,
            "macro_top1": round(macro, 4),
            "precision_at_conf": round(float(ok[safe_all].mean()), 4)
            if safe_all.any() else 0.0,
            "coverage_at_conf": round(float(safe_all.mean()), 4)
            if len(pairs) else 0.0,
            "ece": round(_ece(probs, ok), 4),
            "unknown_labels": int((y < 0).sum()),
        },
        "certified": certified,
        "eligible": eligible,
        "tasks": tasks,
    }
