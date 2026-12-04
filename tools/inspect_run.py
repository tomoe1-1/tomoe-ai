"""Print a compact summary of one experiment run (read-only).

Usage: python tools/inspect_run.py experiments/run-candidate-002
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv):
    run_dir = Path(argv[0] if argv else "experiments/latest")
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    m = result["metrics"]
    keys = ("n", "top1", "macro_top1", "precision_at_conf",
            "coverage_at_conf", "ece", "unknown_labels")
    print(f"run: {result['run_id']}  snapshot: {result['snapshot_id']}")
    print(f"model: {result['model']} {result['hyperparams']}")
    print(f"days: val={result['val_days']} test={result['test_days']}")
    print(f"pairs: {result['counts']}  features={result['feature_dim']} "
          f"labels={result['n_labels']}  T={result.get('temperature')}")
    print()
    print("role              " + " ".join(f"{k:>10s}" for k in keys))
    for role in ("val", "test", "current_test"):
        d = m.get(role)
        if not d:
            continue
        print(f"{role:18s}" + " ".join(f"{d[k]:>10}" for k in keys))
    print()
    print("promotion:", result["promotion"]["decision"])
    for name, ok in result["promotion"]["checks"]:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    for role, gate in (("candidate", result["gate"]),
                       ("current", result.get("current_gate"))):
        if not gate:
            continue
        print()
        print(f"{role}: certified={gate['certified']} "
              f"eligible={gate['eligible']}")
        print("verdict     task                 n    ep   top1   prec    cov  safe")
        for task, t in sorted(gate["tasks"].items(),
                              key=lambda kv: -kv[1]["n"]):
            if not t["n"]:
                continue
            label = t.get("name") or task
            print(f"{t['verdict']:11s} {label:18s} {t['n']:5d} "
                  f"{t['episodes']:4d} {t['top1']:6.3f} {t['precision']:6.3f} "
                  f"{t['coverage']:6.3f} {t['safe_n']:5d}")


if __name__ == "__main__":
    main(sys.argv[1:])
