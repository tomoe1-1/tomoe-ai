"""Train a Chess/DraftDuel specialist model (isolated, read-only logs).

Evidence: a Chess+DraftDuel-only model reaches ~60% click top-1 on the
frozen snapshot, vs the mixed 32-task deployed model's ~27% on chess.
This script trains, evaluates, and saves such a specialist as a
PolicyModel under models/chess_specialist/ so the live runner can route
chess tasks to it. Does NOT modify OAS or the deployed mixed model.
"""
from __future__ import annotations

from collections import defaultdict, Counter
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trace.episodes import segment
from trace.parse import parse_file
from trace.pairs import extract_pairs
from trace.features import build_featurizer, RUNTIME_DROP
from trace.training import (train_softmax, accuracy, topk_acc,
                            encode_labels, logits_of)
from trace.model import PolicyModel

TASKS = ("Chess", "DraftDuel")


def collect_pairs(paths):
    pairs = []
    for p in paths:
        pp = Path(p)
        files = sorted(pp.glob("*_tomoe*.txt")) if pp.is_dir() else [pp]
        for f in files:
            for ep in segment(parse_file(f)):
                if ep.task in TASKS and ep.outcome == "success":
                    pairs.extend(extract_pairs(ep))
    return pairs


def ep_day(p):
    return p.episode.split("|")[1][:10]


def evaluate(W, b, fz, Xte, yte):
    top1 = accuracy(Xte, yte, W, b)
    top3 = topk_acc(Xte, yte, W, b, k=3)
    prob = logits_of(Xte, W, b)
    pred = prob.argmax(1)
    conf = prob.max(1)
    mask = yte >= 0
    correct = (pred == yte) & mask
    hi = mask & (conf >= 0.7)
    prec = float(correct[hi].mean()) if hi.sum() else 0.0
    macs = []
    for c in range(len(fz.vocabs["label"])):
        sel = (yte == c)
        if sel.sum() == 0:
            continue
        macs.append((pred[sel] == c).mean())
    macro = float(np.mean(macs)) if macs else 0.0
    return {"top1": top1, "top3": top3, "precision_at_conf": prec,
            "macro_top1": macro, "n_test": int(mask.sum())}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--test-day", default=None,
                    help="time-ordered eval; else episode-random 70/30")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "models" / "chess_specialist"))
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    pairs = collect_pairs(args.logs)
    print(f"chess success pairs: {len(pairs)}")

    if args.test_day:
        test_ep = {p.episode for p in pairs
                   if ep_day(p) in args.test_day.split(",")}
        train = [p for p in pairs if p.episode not in test_ep]
        test = [p for p in pairs if p.episode in test_ep]
    else:
        rng = np.random.default_rng(args.seed)
        keys = list({p.episode for p in pairs})
        rng.shuffle(keys)
        ntr = int(0.7 * len(keys))
        tr_set = set(keys[:ntr])
        train = [p for p in pairs if p.episode in tr_set]
        test = [p for p in pairs if p.episode not in tr_set]
    print(f"train={len(train)} test={len(test)} "
          f"(mode={'test-day '+args.test_day if args.test_day else 'ep-random'})")

    fz = build_featurizer(train, drop=RUNTIME_DROP)
    Xtr = fz.matrix(train)
    ytr = encode_labels(train, fz)
    Xte = fz.matrix(test)
    yte = encode_labels(test, fz)
    ncls = len(fz.vocabs["label"])
    print(f"feature_dim={fz.dim} n_labels={ncls}")

    W, b = train_softmax(Xtr, ytr, ncls, epochs=200, lr=0.2, l2=1e-3,
                         seed=args.seed)

    m = evaluate(W, b, fz, Xte, yte)
    print(f"top-1={m['top1']*100:.1f}% top-3={m['top3']*100:.1f}% "
          f"prec@0.7={m['precision_at_conf']*100:.1f}% "
          f"macro={m['macro_top1']*100:.1f}% n_test={m['n_test']}")

    if args.no_save:
        print("(no-save)")
        return

    table = defaultdict(Counter)
    for p in train:
        table[(p.task, p.page)][fz.label(p)] += 1
    backoff = {(t, pg): c.most_common(1)[0][0]
               for (t, pg), c in table.items() if c}
    meta = {"metrics": m,
            "data": {"train_pairs": len(train), "test_pairs": len(test),
                     "test_day": args.test_day, "tasks": list(TASKS)}}
    model = PolicyModel(W, b, fz, backoff=backoff)
    npz, jsn = model.save(Path(args.out), args.version, meta)
    print(f"saved: {npz}")
    print(f"       {jsn}")


if __name__ == "__main__":
    main()
