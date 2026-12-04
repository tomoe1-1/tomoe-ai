"""Per-task readiness dashboard: which tasks can the AI actually play?

"Until the AI can play" needs a measurable bar. This tool grades every task
with the same gate the promotion rail uses (READY / PARTIAL / NEEDS_WORK /
THIN / NO_DATA) and reports the concrete gap to READY for each task, so the
training loop always knows what to fix next.

Data source, in order of preference:
  1. the newest experiments/run-*/result.json  (full gate: episodes + verdict)
  2. models/current.json                       (deployed metrics only)

Usage:
  python tools/task_readiness.py            # print dashboard
  python tools/task_readiness.py --write    # also write models/task_readiness.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
CURRENT = ROOT / "models" / "current.json"

# Same criteria as tools/experiment.py decide_promotion()/task gate.
READY_PRECISION, READY_COVERAGE = 0.99, 0.5
PARTIAL_PRECISION, PARTIAL_COVERAGE = 0.95, 0.3
MIN_EPISODES = 5
MIN_READY_N = 30          # a task needs enough test pairs to trust READY


def _verdict(episodes: int, n: int, precision, coverage) -> str:
    if not n or n <= 0:
        return "NO_DATA"
    if episodes < MIN_EPISODES or n < MIN_READY_N:
        return "THIN"
    if precision is None or coverage is None:
        return "NO_DATA"
    if precision >= READY_PRECISION and coverage >= READY_COVERAGE:
        return "READY"
    if precision >= PARTIAL_PRECISION and coverage >= PARTIAL_COVERAGE:
        return "PARTIAL"
    return "NEEDS_WORK"


def _gap_to_ready(row: dict) -> list:
    """Concrete, actionable distance to READY."""
    gaps = []
    precision = row.get("precision")
    coverage = row.get("coverage")
    n = int(row.get("n") or 0)
    episodes = int(row.get("episodes") or 0)
    if n < MIN_READY_N:
        gaps.append(f"need {MIN_READY_N - n} more test pairs "
                    f"(have {n}; run the task more)")
    if episodes and episodes < MIN_EPISODES:
        gaps.append(f"need {MIN_EPISODES - episodes} more episodes")
    if precision is not None and precision < READY_PRECISION:
        gaps.append(f"precision {precision:.3f} -> {READY_PRECISION} "
                    f"(+{READY_PRECISION - precision:.3f})")
    if coverage is not None and coverage < READY_COVERAGE:
        gaps.append(f"coverage {coverage:.3f} -> {READY_COVERAGE} "
                    f"(+{READY_COVERAGE - coverage:.3f})")
    return gaps


def load_rows() -> tuple:
    """Return (rows, source, meta). rows: {task: {...}}."""
    runs = sorted(EXPERIMENTS.glob("run-*"), key=lambda p: p.name, reverse=True)
    for run in runs:
        result = run / "result.json"
        if not result.exists():
            continue
        try:
            data = json.loads(result.read_text(encoding="utf-8"))
        except Exception:
            continue
        gate = data.get("current_gate") or data.get("cand_gate") or {}
        tasks = gate.get("tasks") or {}
        if not tasks:
            continue
        rows = {}
        for task, info in tasks.items():
            rows[task] = {
                "name": info.get("name"),
                "n": int(info.get("n") or 0),
                "episodes": int(info.get("episodes") or 0),
                "top1": info.get("top1"),
                "precision": info.get("precision"),
                "coverage": info.get("coverage"),
                "verdict": info.get("verdict"),
            }
        return rows, f"experiments/{run.name}", data.get("created_at")
    # Fallback: deployed metrics (no episodes/verdict in current.json).
    try:
        data = json.loads(CURRENT.read_text(encoding="utf-8"))
    except Exception:
        return {}, "none", None
    rows = {}
    for task, info in (data.get("metrics", {}).get("tasks") or {}).items():
        rows[task] = {
            "name": info.get("name"),
            "n": int(info.get("n") or 0),
            "episodes": 0,
            "top1": info.get("top1"),
            "precision": info.get("precision"),
            "coverage": info.get("coverage"),
            "verdict": None,
        }
    return rows, "models/current.json", data.get("promoted_at")


def build_report() -> dict:
    rows, source, stamp = load_rows()
    graded = {}
    for task, row in rows.items():
        verdict = row.get("verdict") or _verdict(
            row["episodes"], row["n"], row["precision"], row["coverage"])
        graded[task] = dict(row, verdict=verdict,
                            gaps=_gap_to_ready(row))
    order = ["READY", "PARTIAL", "NEEDS_WORK", "THIN", "NO_DATA"]
    buckets = {name: [] for name in order}
    for task, row in graded.items():
        buckets[row["verdict"]].append(task)
    for name in order:
        buckets[name].sort()
    return {"source": source, "stamp": stamp,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "counts": {name: len(v) for name, v in buckets.items()},
            "buckets": buckets, "tasks": graded}


def render_md(report: dict) -> str:
    lines = [
        "# 任务会玩进度 (task readiness)",
        "",
        f"- source: `{report['source']}` ({report.get('stamp') or 'n/a'})",
        f"- generated: {report['generated_at']}",
        f"- counts: " + ", ".join(
            f"{k}={v}" for k, v in report["counts"].items()),
        "",
        "Bar: READY = precision>=0.99 & coverage>=0.5 & n>=30 & episodes>=5; "
        "PARTIAL = precision>=0.95 & coverage>=0.3.",
        "",
    ]
    for name in ("READY", "PARTIAL", "NEEDS_WORK", "THIN", "NO_DATA"):
        tasks = report["buckets"][name]
        if not tasks:
            continue
        lines.append(f"## {name} ({len(tasks)})")
        lines.append("")
        lines.append("| task | n | top-1 | precision | coverage | gap to READY |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for task in tasks:
            row = report["tasks"][task]
            gap = "; ".join(row["gaps"]) or "-"
            fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
            lines.append(
                f"| {task} | {row['n']} | {fmt(row['top1'])} | "
                f"{fmt(row['precision'])} | {fmt(row['coverage'])} | {gap} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write models/task_readiness.md")
    args = ap.parse_args()
    report = build_report()
    print(f"source: {report['source']} ({report.get('stamp') or 'n/a'})")
    print("counts: " + ", ".join(f"{k}={v}" for k, v in report["counts"].items()))
    for name in ("READY", "PARTIAL", "NEEDS_WORK", "THIN", "NO_DATA"):
        tasks = report["buckets"][name]
        if not tasks:
            continue
        print(f"\n{name} ({len(tasks)}): {', '.join(tasks)}")
    needs = [t for t in report["buckets"]["NEEDS_WORK"]]
    if needs:
        print("\n最接近会玩的任务（NEEDS_WORK 差距）:")
        for task in needs:
            row = report["tasks"][task]
            print(f"  {task}: {'; '.join(row['gaps']) or '-'}")
    if args.write:
        out = ROOT / "models" / "task_readiness.md"
        out.write_text(render_md(report), encoding="utf-8")
        json_out = ROOT / "models" / "task_readiness.json"
        json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
