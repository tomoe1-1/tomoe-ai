"""Error analysis: where does the model confidently fail?

Usage:
    python tools/errors.py <log_dir> <Task>   one task
    python tools/errors.py <log_dir> ALL      global confusion scan

Loads the runtime model (models/model_v2, trained by tools/gate.py) and
dissects held-out errors: confidence buckets, confusion pairs, per-page
error rates, and full-state samples of high-confidence mistakes.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.model import PolicyModel
from trace.training import build_dataset, collect_log_paths, logits_of


def analyse(pairs, model, title):
    fz = model.featurizer
    if not pairs:
        print(f"{title}: no held-out pairs")
        return
    X = fz.matrix(pairs)
    y = [fz.vocabs["label"][fz.label(p)] for p in pairs]
    probs = logits_of(X, model.W, model.b)
    pred = probs.argmax(axis=1)
    maxp = probs.max(axis=1)
    n = len(pairs)
    correct = pred == y
    print(f"{title}: {n} held-out actions, top-1 {correct.mean() * 100:.1f}%")

    print("--- error rate by confidence ---")
    for lo, hi in [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8),
                   (0.8, 0.9), (0.9, 1.01)]:
        sel = (maxp >= lo) & (maxp < hi)
        if sel.any():
            err = 1 - correct[sel].mean()
            print(f"  conf [{lo:.1f},{hi:.1f}): n={int(sel.sum()):5d}  "
                  f"err={err * 100:5.1f}%")

    print("--- top confusions (actual -> predicted) ---")
    conf = Counter()
    for i, p in enumerate(pairs):
        if not correct[i]:
            conf[(fz.label(p), fz.vocabs["label"].values[pred[i]])] += 1
    for (a, pr), c in conf.most_common(15):
        print(f"  {c:4d}x  {a}  ->  {pr}")

    print("--- per-page error rate (worst 10) ---")
    by_page = defaultdict(lambda: [0, 0])
    for i, p in enumerate(pairs):
        by_page[p.page][0] += int(not correct[i])
        by_page[p.page][1] += 1
    rows = sorted(by_page.items(), key=lambda kv: -(kv[1][0] / kv[1][1]))
    for page, (errs, tot) in rows[:10]:
        if tot >= 5:
            print(f"  {str(page):34s} {errs / tot * 100:5.1f}%  ({errs}/{tot})")

    print("--- high-confidence errors (state samples) ---")
    err_idx = [i for i in range(n) if not correct[i]]
    err_idx.sort(key=lambda i: -maxp[i])
    for i in err_idx[:6]:
        p = pairs[i]
        print(f"  conf={maxp[i]:.2f} page={p.page} prev={p.prev_target} "
              f"steps={p.steps_in_page} changed={p.last_changed} "
              f"battle_count={p.battle_count} ep_step={p.episode_step}")
        print(f"      actual={fz.label(p)}  pred={fz.vocabs['label'].values[pred[i]]}")


def main(args) -> int:
    log_dir, task = args[0], args[1]
    paths = collect_log_paths([log_dir])
    days = sorted({p.name[:10] for p in paths})
    if len(days) < 3:
        print(f"need >=3 log days for a frozen split, got {days}")
        return 2
    # Same frozen protocol as tools/experiment.py: newest day is test,
    # second-newest is validation, older days train.
    train, test, _, _ = build_dataset(
        paths, val_days=days[-2:-1], test_days=days[-1:])
    model = PolicyModel.load(Path(__file__).resolve().parents[1] / "models", 2)
    payload = json.loads((Path(__file__).resolve().parents[1] / "models" /
                          "model_v2.json").read_text(encoding="utf-8"))
    if payload.get("kind") == "mlp":
        print("model_v2 is an MLP; errors.py currently supports softmax only")
        return 2

    if task == "ALL":
        analyse(test, model, f"ALL tasks (test day {days[-1]})")
    else:
        analyse([p for p in test if p.task == task], model, task)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
