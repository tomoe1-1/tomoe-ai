# -*- coding: utf-8 -*-
"""CLI: force_once / dry-run schedule dispatch (no master enable required)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server import schedules as schedules_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default="deoas_force_proof")
    ap.add_argument("--timer", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--profiles", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-actions", type=int, default=8)
    ap.add_argument("--evidence", type=Path, default=ROOT / "data" / "deoas_night18")
    args = ap.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    result = schedules_mod.force_once(
        flow_id=args.flow,
        timer_id=args.timer,
        tasks=args.tasks,
        profiles=args.profiles,
        dry_run=args.dry_run,
        max_actions=args.max_actions,
        evidence_dir=args.evidence,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (args.evidence / ("force_once_dry.json" if args.dry_run else "force_once_result.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
