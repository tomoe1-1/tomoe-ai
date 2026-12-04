"""Read-only analysis: can the takeover gate EVER fire at the wired hook point?

The live-control hook is wired to exactly one decision point: the economy
buy step (``economy.py`` calls ``_chess_control_takeover('buy')``). This
script replays the serving policy head over every confirmed transition and
asks, per expert action class, what the model would command -- and whether
that command passes the safety gate (conf >= 0.85, allowed family, and
different from the automation's plan).

Usage:
    python tools/chess_takeover_feasibility.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trace.chess_dataset import build_dataset
from trace.chess_features import ACTIONS

BRAIN = ROOT / "models" / "chess_brain"
DATA = ROOT / "data" / "live"

ALLOWED = ("buy", "deploy", "bean", "equip_soul")
FORBIDDEN = ("refresh", "level_up")
GATE = 0.85


def load_serving():
    ptr = json.loads((BRAIN / "current.json").read_text(encoding="utf-8"))
    ver = int(ptr["version"])
    with np.load(BRAIN / f"model_v{ver}.npz") as z:
        arr = {k: z[k] for k in z.files}
    return ver, arr


def make_predict(arr):
    W = arr["W"].astype(float)
    b = arr["b"].astype(float)
    mean = arr["mean"].astype(float)
    std = arr["std"].astype(float)

    def predict(state):
        x = (np.asarray(state, float) - mean) / std
        logits = x @ W.T + b
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        k = int(p.argmax())
        return ACTIONS[k], float(p[k])

    return predict


def main() -> int:
    ver, arr = load_serving()
    predict = make_predict(arr)
    ds = build_dataset(DATA)
    rows = [r for r in ds["rows"] if r["took_effect"] is True]

    print("=" * 72)
    print(f"1. confirmed transitions by expert action class (n={len(rows)})")
    print("=" * 72)
    by_class = collections.defaultdict(list)
    for r in rows:
        by_class[ACTIONS[r["action"]]].append(r)
    for cls in ACTIONS:
        rs = by_class.get(cls) or []
        if not rs:
            print(f"  {cls:12s} n=0    <- NO confirmed data for this class")
            continue
        print(f"  {cls:12s} n={len(rs)}")

    print()
    print("=" * 72)
    print("2. what the policy head commands where the expert did X")
    print("=" * 72)
    for cls in ACTIONS:
        rs = by_class.get(cls) or []
        if not rs:
            continue
        dist = collections.Counter()
        for r in rs:
            dist[predict(r["state"])[0]] += 1
        top = ", ".join(f"{k}={v}" for k, v in dist.most_common())
        print(f"  expert={cls:11s} n={len(rs):<3d} -> {top}")

    print()
    print("=" * 72)
    print("3. THE WIRED DECISION POINT (economy.py calls the hook with 'buy')")
    print("=" * 72)
    at_buy = by_class.get("buy") or []
    if not at_buy:
        print("  no confirmed buy states")
        return 0
    dist = collections.Counter()
    reasons = collections.Counter()
    for r in at_buy:
        action, conf = predict(r["state"])
        dist[action] += 1
        if conf < GATE:
            reasons["low_confidence"] += 1
        elif action in FORBIDDEN:
            reasons["forbidden_family"] += 1
        elif action == "buy":
            reasons["agrees_with_plan"] += 1
        elif action in ALLOWED:
            reasons["TAKEOVER FIRES"] += 1
    print(f"  n = {len(at_buy)} confirmed buy states")
    for k, v in dist.most_common():
        print(f"    model says {k:12s} {v:3d}  ({v/len(at_buy):5.1%})")
    print()
    for k, v in reasons.most_common():
        print(f"    {k:20s} {v:3d}  ({v/len(at_buy):5.1%})")

    fires = reasons.get("TAKEOVER FIRES", 0)
    print()
    if fires == 0:
        print("  >> THE GATE CANNOT FIRE AT THE WIRED POINT.")
        print("     The policy head always answers 'buy' where the automation")
        print("     was about to buy, so every consult ends in")
        print("     'agrees_with_plan' -> no takeover, ever.")
    else:
        print(f"  >> the gate fires on {fires}/{len(at_buy)} confirmed buy states")

    print()
    print("=" * 72)
    print("4. the classes the model would need to command")
    print("=" * 72)
    print(f"  the gate only accepts: {ALLOWED}")
    for cls in ALLOWED:
        if cls == "buy":
            continue
        n = len(by_class.get(cls) or [])
        print(f"    {cls:12s} confirmed samples: {n}"
              + ("   <- never seen in training" if n == 0 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
