"""Chess/DraftDuel CLICK-level probe: does adding decision-state features
raise the click-action accuracy (currently ~27% deployed for chess)?

Isolated experiment, read-only logs. Does NOT touch the deployed model.
We train two linear softmax models on Chess+DraftDuel Click pairs and
compare held-out click accuracy:

  baseline : (page, prev_target) only          -- what the deployed model sees
  full     : baseline + decision state (round/mode/phase/prep_done)
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trace.episodes import segment
from trace.parse import parse_file
from trace.schema import Click, Decision, PageArrived, PageSwitch
from trace.labels import canonical_target
from trace.training import train_softmax, accuracy, topk_acc

TASKS = ("Chess", "DraftDuel")
UNKNOWN = -1


def collect(logs):
    eps = []
    for p in logs:
        pp = Path(p)
        files = sorted(pp.glob("*_tomoe*.txt")) if pp.is_dir() else [pp]
        for f in files:
            for ep in segment(parse_file(f)):
                if ep.task in TASKS:
                    eps.append(ep)
    return eps


def build_samples(eps, use_decision):
    samples = []
    for ep in eps:
        page = None
        prev = None
        last_dec = None  # (mode, phase, prep_done, round)
        for ev in ep.events:
            if isinstance(ev, PageArrived):
                page = ev.page
            elif isinstance(ev, PageSwitch):
                if page is None:
                    page = ev.src
            elif isinstance(ev, Decision):
                last_dec = (ev.mode, ev.phase, ev.prep_done, ev.round)
            elif isinstance(ev, Click):
                tgt = canonical_target(ev.target)
                ds = last_dec if use_decision else None
                samples.append((page, prev, ds, tgt))
                prev = tgt
    return samples


def make_encoder(pages, prevs, modes, phases, actions):
    aidx = {a: i for i, a in enumerate(actions)}
    ncls = len(actions)

    def encode(samples, use_decision):
        X, y = [], []
        for (page, prev, ds, a) in samples:
            x = [1 if page else 0]
            x += [1 if page == pg else 0 for pg in pages]
            x += [1 if prev == pv else 0 for pv in prevs]
            if use_decision:
                if ds is not None:
                    mode, phase, prep, rnd = ds
                    x += [1 if mode == m else 0 for m in modes]
                    x += [1 if phase == ph else 0 for ph in phases]
                    x.append(1 if prep else 0)
                    x += [1 if min(rnd, 12) == rr else 0 for rr in range(13)]
                else:
                    x += [0] * (len(modes) + len(phases) + 1 + 13)
            X.append(x)
            y.append(aidx.get(a, UNKNOWN))
        return (np.array(X, dtype=np.float32),
                np.array(y, dtype=np.int64))

    return encode, ncls


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    eps = collect(args.logs)
    if not eps:
        print("no chess episodes"); return
    print(f"chess episodes={len(eps)}")

    rng = np.random.default_rng(args.seed)
    keys = list(dict.fromkeys(f"{e.task}|{e.start.isoformat()}" for e in eps))
    rng.shuffle(keys)
    ntr = int(0.7 * len(keys))
    tr_set, te_set = set(keys[:ntr]), set(keys[ntr:])
    tr_eps = [e for e in eps if f"{e.task}|{e.start.isoformat()}" in tr_set]
    te_eps = [e for e in eps if f"{e.task}|{e.start.isoformat()}" in te_set]

    tr_all = build_samples(tr_eps, True)
    pages = sorted({s[0] for s in tr_all if s[0]})
    prevs = sorted({s[1] for s in tr_all if s[1]})
    modes = sorted({d[0] for _, _, d, _ in tr_all if d})
    phases = sorted({d[1] for _, _, d, _ in tr_all if d})
    actions = sorted({s[3] for s in tr_all})
    encode, ncls = make_encoder(pages, prevs, modes, phases, actions)
    print(f"pages={len(pages)} prevs={len(prevs)} modes={modes} phases={phases} "
          f"actions={len(actions)}")

    for use_dec, tag in [(False, "baseline(page,prev)"),
                         (True, "full(+decision)")]:
        Xtr, ytr = encode(build_samples(tr_eps, use_dec), use_dec)
        Xte, yte = encode(build_samples(te_eps, use_dec), use_dec)
        ytr = ytr[ytr >= 0]
        Xtr = Xtr[ytr >= 0] if False else Xtr  # keep all; train has no -1
        W, b = train_softmax(Xtr, ytr, ncls, epochs=200, lr=0.2, l2=1e-3,
                             seed=args.seed)
        acc = accuracy(Xte, yte, W, b)
        top3 = topk_acc(Xte, yte, W, b, k=3)
        pred = (Xte @ W.T + b).argmax(1)
        vals = [(yte == c) for c in range(ncls)]
        macs = [((pred[sel] == c).mean()) for c in range(ncls)
                if (sel := (yte == c)).sum() > 0]
        macro = float(np.mean(macs)) if macs else 0.0
        print(f"[{tag}] n_test={len(yte)} top-1={acc*100:.1f}% "
              f"top-3={top3*100:.1f}% macro={macro*100:.1f}%")


if __name__ == "__main__":
    main()
