"""List high-confidence errors of an experiment candidate on its frozen test.

Usage: python tools/error_analysis.py experiments/run-candidate-003 [--limit 60]
"""
from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np

from trace.training import build_dataset, encode_labels
from tools.experiment import load_candidate


def main(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--conf", type=float, default=0.7)
    args = p.parse_args(argv)
    run_dir = WORKSPACE / args.run
    probs_fn, fz, payload = load_candidate(run_dir)
    import json
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    snap = WORKSPACE / "datasets" / result["snapshot_id"] / "logs"
    _, _, test, _ = build_dataset(
        [str(snap)], val_days=result["val_days"],
        test_days=result["test_days"])
    y = encode_labels(test, fz)
    labels = fz.vocabs["label"].values
    rows = []
    for pair, yi in zip(test, y):
        pr = probs_fn(pair)
        pred = int(pr.argmax())
        conf = float(pr[pred])
        correct = yi >= 0 and pred == yi
        rows.append((correct, conf, pair, yi, pred, pr))
    errors = [r for r in rows if not r[0] and r[1] >= args.conf]
    errors.sort(key=lambda r: -r[1])
    print(f"test={len(rows)} errors={sum(1 for r in rows if not r[0])} "
          f"confident_errors={len(errors)}")
    for correct, conf, pair, yi, pred, pr in errors[:args.limit]:
        truth = labels[yi] if yi >= 0 else "<unknown>"
        print(f"{conf:.3f} {pair.task:16s} page={str(pair.page):20s} "
              f"prev={str(pair.prev_target):22s} step={pair.episode_step:3d} "
              f"last_changed={pair.last_changed} nav={pair.nav_goal} "
              f"y={truth} pred={labels[pred]}")


if __name__ == "__main__":
    main(sys.argv[1:])
