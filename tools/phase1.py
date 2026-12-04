"""Phase 1: episode segmentation + imitation-learning baselines.

Usage:
    python tools/phase1.py <log_dir_or_file> [more...]

Baselines (pure-Python counting, zero dependencies):
    B0  global majority action
    B1  (task, page) majority action
    B2  (task, page, prev_target) majority action (+ top-3)
Split : temporal, last 20% of episodes (by start time) = test.
Metric: exact match on (kind, target).
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.episodes import segment
from trace.pairs import extract_pairs
from trace.parse import parse_file


def collect_log_paths(args):
    paths = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            paths.extend(sorted(p.glob("*_tomoe*.txt")))
        else:
            paths.append(p)
    return paths


def main(args) -> int:
    paths = collect_log_paths(args)
    if not paths:
        print("no log files found")
        return 1

    episodes = []
    for path in paths:
        episodes.extend(segment(parse_file(path)))
    episodes.sort(key=lambda e: e.start)

    outcomes = Counter(ep.outcome for ep in episodes)
    per_task = Counter(ep.task for ep in episodes)
    print(f"logs     : {len(paths)} files")
    print(f"episodes : {len(episodes)}  outcomes: {dict(outcomes)}")
    print("top tasks: " + ", ".join(f"{t}={n}" for t, n in per_task.most_common(12)))

    ep_pairs = [(ep, extract_pairs(ep)) for ep in episodes]
    ep_pairs = [(ep, ps) for ep, ps in ep_pairs if ps]
    if len(ep_pairs) < 10:
        print("too few episodes with actions")
        return 1
    cut = int(len(ep_pairs) * 0.8)
    train_eps, test_eps = ep_pairs[:cut], ep_pairs[cut:]
    train = [p for _, ps in train_eps for p in ps]
    test = [p for _, ps in test_eps for p in ps]
    print(f"split    : train<={train_eps[-1][0].start}  test>={test_eps[0][0].start}")
    print(f"train    : {len(train)} pairs / {len(train_eps)} episodes")
    print(f"test     : {len(test)} pairs / {len(test_eps)} episodes")

    def build(key_fn):
        table = defaultdict(Counter)
        for p in train:
            table[key_fn(p)][p.label] += 1
        return table

    key_fns = {
        "B0 global": lambda p: (),
        "B1 task+page": lambda p: p.context,
        "B2 +prev_target": lambda p: (p.task, p.page, p.prev_target),
    }
    tables = {name: build(fn) for name, fn in key_fns.items()}

    print("--- baselines (top-1 exact match on (kind,target)) ---")
    for name, table in tables.items():
        fn = key_fns[name]
        hit = sum(1 for p in test
                  if table.get(fn(p)) and table[fn(p)].most_common(1)[0][0] == p.label)
        print(f"{name:16s} {hit / len(test) * 100:5.1f}%  ({hit}/{len(test)})")

    t2 = tables["B2 +prev_target"]
    hit3 = sum(1 for p in test
               if p.label in [l for l, _ in t2.get(key_fns["B2 +prev_target"](p), Counter()).most_common(3)])
    oov = sum(1 for p in test if key_fns["B2 +prev_target"](p) not in t2)
    print(f"B2 top-3         {hit3 / len(test) * 100:5.1f}%")
    print(f"B2 context OOV   {oov / len(test) * 100:5.1f}%  (context unseen in train)")

    # B3: backoff B2 -> B1 -> B0, each level requires >= 3 observations.
    # Fixes the sparsity that made B2 worse than B1.
    t1, t0 = tables["B1 task+page"], tables["B0 global"]

    def predict_backoff(p):
        for table, key in ((t2, key_fns["B2 +prev_target"](p)),
                           (t1, p.context),
                           (t0, ())):
            c = table.get(key)
            if c:
                label, n = c.most_common(1)[0]
                if n >= 3:
                    return label
        return t0[()].most_common(1)[0][0]

    hit_b3 = sum(1 for p in test if predict_backoff(p) == p.label)
    print(f"B3 backoff       {hit_b3 / len(test) * 100:5.1f}%  ({hit_b3}/{len(test)})")

    print("--- per-task B3 top-1 (test) ---")
    by_task = defaultdict(lambda: [0, 0])
    for p in test:
        ok = predict_backoff(p) == p.label
        by_task[p.task][0] += ok
        by_task[p.task][1] += 1
    for task, (hit, n) in sorted(by_task.items(), key=lambda kv: -kv[1][1])[:15]:
        print(f"  {task:24s} {hit / n * 100:5.1f}%  ({hit}/{n})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
