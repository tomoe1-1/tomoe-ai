"""Offline replay: score the model on logged episodes (no device).

Shared by `run_task.py --dry-run` and the API's dry-run endpoint.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .episodes import segment
from .model import PolicyModel
from .pairs import extract_pairs
from .parse import parse_file
from .task_names import task_name

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def load_pairs_by_task(logs_dir):
    """task -> [Pair, ...] from every *_tomoe*.txt log in the directory."""
    by_task = defaultdict(list)
    for path in sorted(Path(logs_dir).glob("*_tomoe*.txt")):
        for ep in segment(parse_file(path)):
            by_task[ep.task].extend(extract_pairs(ep))
    return by_task


def score(pairs, model) -> dict:
    h1 = h3 = 0
    for p in pairs:
        top = model.predict_topk(p, 3)
        actual = model.featurizer.label(p)
        h1 += int(top[0][0] == actual)
        h3 += int(any(l == actual for l, _ in top))
    n = len(pairs)
    return {"n": n,
            "top1": round(h1 / n, 4) if n else 0.0,
            "top3": round(h3 / n, 4) if n else 0.0}


def replay_task(task: str, logs_dir, model=None) -> dict:
    model = model or PolicyModel.load(MODEL_DIR, 2)
    pairs = load_pairs_by_task(logs_dir).get(task, [])
    if not pairs:
        return {"task": task, "name": task_name(task),
                "n": 0, "top1": None, "top3": None,
                "note": "no logged data — only live --mode model can drive it"}
    out = {"task": task, "name": task_name(task)}
    out.update(score(pairs, model))
    return out


def replay_all(logs_dir, model=None) -> dict:
    model = model or PolicyModel.load(MODEL_DIR, 2)
    by_task = load_pairs_by_task(logs_dir)
    tasks = {}
    total = t1 = t3 = 0
    for task in sorted(by_task, key=lambda t: -len(by_task[t])):
        s = score(by_task[task], model)
        tasks[task] = {"task": task, "name": task_name(task), **s}
        total += s["n"]
        t1 += s["n"] * s["top1"]
        t3 += s["n"] * s["top3"]
    return {"tasks": tasks,
            "total_actions": total,
            "overall_top1": round(t1 / total, 4) if total else 0.0,
            "overall_top3": round(t3 / total, 4) if total else 0.0}
