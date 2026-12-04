"""Inference demo / roundtrip check for the persisted model.

Loads models/model_v1 and predicts on held-out pairs from a real log,
printing predicted-vs-actual for a sample. Doubles as proof the saved
artifact loads and runs outside the training script.

Usage:
    python tools/infer.py <log.txt> [n_samples]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.episodes import segment
from trace.model import PolicyModel
from trace.pairs import extract_pairs
from trace.parse import parse_file

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def main(args) -> int:
    model = PolicyModel.load(MODEL_DIR, 1)
    print(f"loaded model_v1: {model.n_labels} labels, "
          f"W{model.W.shape}")

    episodes = segment(parse_file(args[0]))
    pairs = []
    for ep in episodes:
        pairs.extend(extract_pairs(ep))
    if not pairs:
        print("no pairs in log")
        return 1

    hit1 = 0
    hit3 = 0
    shown = 0
    for p in pairs:
        top = model.predict_topk(p, 3)
        actual = f"{p.action_kind}:{p.action_target}"
        if top[0][0] == actual:
            hit1 += 1
        if any(l == actual for l, _ in top):
            hit3 += 1
        if shown < 8:
            print(f"  task={p.task:18s} page={str(p.page):24s} "
                  f"actual={actual:40s} pred={top[0][0]} ({top[0][1]:.2f})")
            shown += 1
    n = len(pairs)
    print(f"on this log: top-1 {hit1 / n * 100:.1f}%  top-3 {hit3 / n * 100:.1f}% "
          f"({hit1}/{n})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
