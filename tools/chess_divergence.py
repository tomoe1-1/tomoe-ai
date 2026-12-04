"""A/B divergence report: model advice vs the automation's actual actions.

The Chess trace records, on every tactical event, what the brain *would* have
done (``advice``). This tool lines that up against what the automation really
did, so we can answer two separate questions:

  1. Does the model imitate the expert? (divergence rate, per class, per
     confidence bucket -- a confidence-calibration check.)
  2. Has it actually learned something? (compare a segment before a model
     promotion against the segment after it.)

Imitation alone is NOT evidence of skill: a model trained on the automation's
own weak labels agrees with it almost by construction. Only segment 2 (after
the policy head started training on *verified* transitions) is informative.

Usage:
  python tools/chess_divergence.py [--data-dir F:\\tomoe-ai\\data\\live]
                                   [--cut 2026-10-22T17:05]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

KIND_TO_ACTION = {
    "buy": "buy", "buy_ok": "buy", "refresh": "refresh",
    "level_up": "level_up", "deploy": "deploy", "deploy_one": "deploy",
    "equip_soul": "equip_soul", "equip_emblem": "equip_soul",
    "bean": "bean", "grigri": "bean",
}


def load_rows(data_dir: Path) -> list:
    rows = []
    for path in sorted(Path(data_dir).glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if '"advice"' not in line or '"event":"tactical_' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("task") != "Chess":
                    continue
                name = ev.get("event", "")
                if name == "tactical_result" or not name.startswith("tactical_"):
                    continue
                actual = KIND_TO_ACTION.get(name[len("tactical_"):])
                adv = ev.get("advice") or {}
                if not actual or not adv.get("action"):
                    continue
                rows.append((ev.get("ts", ""), actual, adv["action"],
                             adv.get("confidence")))
    return rows


def bucket(conf) -> str:
    if not isinstance(conf, (int, float)):
        return "未知"
    if conf >= 0.8:
        return "高(>=0.8)"
    if conf >= 0.5:
        return "中(0.5-0.8)"
    return "低(<0.5)"


def report(rows: list, cut: str | None = None) -> None:
    print(f"带模型建议的战术动作: {len(rows)}")
    if not rows:
        print("暂无建议样本 (服务未运行或对局未产生战术动作)")
        return
    agree = sum(1 for ts, a, p, c in rows if a == p)
    print(f"整体一致率: {agree}/{len(rows)} = {agree/len(rows):.1%}\n")

    print("按实际动作类:")
    by_class = defaultdict(lambda: [0, 0])
    for ts, a, p, c in rows:
        by_class[a][0] += (a == p)
        by_class[a][1] += 1
    for k, (ok, n) in sorted(by_class.items(), key=lambda x: -x[1][1]):
        print(f"  {k:11s} {ok:4d}/{n:4d} = {ok/n:6.1%}")

    print("\n按模型置信度(校准检查):")
    by_conf = defaultdict(lambda: [0, 0])
    for ts, a, p, c in rows:
        b = bucket(c)
        by_conf[b][0] += (a == p)
        by_conf[b][1] += 1
    for b in ("高(>=0.8)", "中(0.5-0.8)", "低(<0.5)", "未知"):
        if b in by_conf:
            ok, n = by_conf[b]
            print(f"  {b:11s} {ok:4d}/{n:4d} = {ok/n:6.1%}")

    print("\n分歧明细 (实际 -> 模型建议):")
    conf_map = Counter()
    for ts, a, p, c in rows:
        if a != p:
            conf_map[(a, p)] += 1
    if not conf_map:
        print("  无分歧")
    for (a, p), n in conf_map.most_common(10):
        print(f"  {a:11s} -> {p:11s} {n:4d}")

    if cut:
        print(f"\n分段对比 (切点 {cut}):")
        seg = {"旧": [0, 0], "新": [0, 0]}
        for ts, a, p, c in rows:
            k = "旧" if ts < cut else "新"
            seg[k][0] += (a == p)
            seg[k][1] += 1
        for k, (ok, n) in seg.items():
            if n:
                note = ""
                if n < 30:
                    note = "  (样本过小, 不构成统计结论)"
                print(f"  {k}: {ok}/{n} = {ok/n:.1%}{note}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=r"F:\tomoe-ai\data\live")
    ap.add_argument("--cut", default=None,
                    help="ISO timestamp splitting before/after a promotion")
    args = ap.parse_args()
    report(load_rows(Path(args.data_dir)), args.cut)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())