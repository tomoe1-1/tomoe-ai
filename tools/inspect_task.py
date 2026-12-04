"""Inspect one task's pairs in a snapshot (labels, pages, episode sequences).

Usage: python tools/inspect_task.py Secret --snapshot snap-2026-10-21-8859f04f \
           --test-days 2026-10-21
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.task_names import task_name
from trace.training import build_dataset


def main(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--test-days", required=True)
    p.add_argument("--val-days", default="")
    p.add_argument("--role", default="test")
    p.add_argument("--max-episodes", type=int, default=3)
    args = p.parse_args(argv)
    snap = WORKSPACE / "datasets" / args.snapshot / "logs"
    train, val, test, meta = build_dataset(
        [str(snap)], val_days=[d for d in args.val_days.split(",") if d],
        test_days=[d for d in args.test_days.split(",") if d])
    role = {"train": train, "val": val, "test": test}[args.role]
    pairs = [p for p in role if p.task == args.task]
    print(f"{task_name(args.task)}（{args.task}） {args.role}: "
          f"{len(pairs)} pairs")
    print("pages:", Counter(p.page for p in pairs))
    print("labels:")
    for (kind, target), n in Counter(p.label for p in pairs).most_common():
        print(f"  {n:4d}  {kind:5s} {target}")
    print("nav_goals:", Counter(p.nav_goal for p in pairs).most_common(10))
    by_ep = {}
    for p in pairs:
        by_ep.setdefault(p.episode, []).append(p)
    for ep, ps in list(by_ep.items())[:args.max_episodes]:
        print(f"\nepisode {ep} ({len(ps)} pairs)")
        for p in ps[:40]:
            print(f"  step={p.episode_step:3d} page={str(p.page):22s} "
                  f"nav={str(p.nav_goal):18s} prev={str(p.prev_target):22s} "
                  f"-> {p.action_target}")


if __name__ == "__main__":
    main(sys.argv[1:])
