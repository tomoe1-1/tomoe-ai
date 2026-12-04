"""Chess/DraftDuel decision-state probe (read-only, offline).

Review question: the chess policy tops out at ~27% held-out because the
main model only sees (page, prev_target) symbolic features. The logs DO
contain structured `Decision` events (round, mode, phase, prep_done,
action). This probe asks: *given only the log-available decision state,
can we predict the high-level chess action?*

If yes (top-1 >> majority baseline), the chess line is salvageable from
logs alone (no OAS runtime hook needed for most decisions). If no, the
missing economic state (gold/hand/lineup/shop) is the hard bottleneck and
a runtime hook is required -- exactly what review concluded.

This is an isolated experiment; it does NOT touch the deployed model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trace.episodes import segment
from trace.parse import parse_file
from trace.schema import Decision
from trace.training import train_softmax, accuracy, topk_acc

TASKS = ("Chess", "DraftDuel")


def features_for(dec, task, vocab_modes, vocab_phases):
    x = []
    x.append(1 if task == "Chess" else 0)
    x.append(1 if task == "DraftDuel" else 0)
    for m in vocab_modes:
        x.append(1 if dec.mode == m else 0)
    for p in vocab_phases:
        x.append(1 if dec.phase == p else 0)
    x.append(1 if dec.prep_done else 0)
    for r in range(13):
        x.append(1 if min(dec.round, 12) == r else 0)
    return np.array(x, dtype=np.float32)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    eps_dec = defaultdict(list)  # ep_key -> list of (task, Decision)
    for path in args.logs:
        p = Path(path)
        files = sorted(p.glob("*_tomoe*.txt")) if p.is_dir() else [p]
        for f in files:
            for ep in segment(parse_file(f)):
                if ep.task not in TASKS:
                    continue
                for ev in ep.events:
                    if isinstance(ev, Decision):
                        eps_dec[f"{ep.task}|{ep.start.isoformat()}"].append(
                            (ep.task, ev))

    if not eps_dec:
        print("no chess decisions found")
        return

    ep_keys = list(eps_dec.keys())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(ep_keys)
    n_train = int(0.7 * len(ep_keys))
    train_keys = set(ep_keys[:n_train])
    test_keys = set(ep_keys[n_train:])

    modes = sorted({dec.mode for k in train_keys for _, dec in eps_dec[k]})
    phases = sorted({dec.phase for k in train_keys for _, dec in eps_dec[k]})
    actions = sorted({dec.action for k in train_keys for _, dec in eps_dec[k]})
    print(f"episodes={len(ep_keys)} train={len(train_keys)} "
          f"test={len(test_keys)}")
    print(f"modes={modes}")
    print(f"phases={phases}")
    print(f"actions={actions}")

    def build(keys):
        X, y = [], []
        for k in keys:
            for task, dec in eps_dec[k]:
                X.append(features_for(dec, task, modes, phases))
                y.append(actions.index(dec.action))
        return (np.array(X, dtype=np.float32),
                np.array(y, dtype=np.int64))

    Xtr, ytr = build(train_keys)
    Xte, yte = build(test_keys)
    n_cls = len(actions)

    cnt = Counter(ytr.tolist())
    maj = cnt.most_common(1)[0][0]
    maj_acc = float((yte == maj).mean())
    print(f"majority baseline test acc = {maj_acc*100:.1f}%  "
          f"(class '{actions[maj]}')")

    W, b = train_softmax(Xtr, ytr, n_cls, epochs=200, lr=0.2, l2=1e-3,
                         seed=args.seed)
    acc = accuracy(Xte, yte, W, b)
    top3 = topk_acc(Xte, yte, W, b, k=3)
    print(f"decision-state model: test top-1 = {acc*100:.1f}%  "
          f"top-3 = {top3*100:.1f}%")

    pred = (Xte @ W.T + b).argmax(1)
    per = []
    for c in range(n_cls):
        sel = yte == c
        if sel.sum() == 0:
            continue
        per.append((actions[c], int(sel.sum()), (pred[sel] == c).mean()))
    macro = np.mean([p[2] for p in per])
    print(f"macro top-1 = {macro*100:.1f}%")
    for name, n, a in sorted(per, key=lambda t: -t[2]):
        print(f"  {name:14s} n={n:4d} acc={a*100:5.1f}%")


if __name__ == "__main__":
    main()
