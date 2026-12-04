"""Smoke test: parse a real OAS log and report event coverage.

Usage:
    python tools/smoke.py <log.txt> [unknown_top_n]
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.parse import audit_file, parse_file


def main(log_path: str, top_n: int = 15) -> int:
    counts = Counter()
    samples = {}
    for ev in parse_file(log_path):
        name = type(ev).__name__
        counts[name] += 1
        samples.setdefault(name, ev)

    audit = audit_file(log_path)
    total = audit["total"]
    events = sum(counts.values())
    print(f"log file       : {log_path}")
    print(f"log lines      : {total}")
    print(f"typed events   : {events}")
    for name, n in counts.most_common():
        print(f"  {name:16s} {n:6d}   e.g. {samples[name]}")
    print(f"noise lines    : {audit['noise']}")
    print(f"nav plan lines : {audit['plan_lines']}")
    unknown = audit["unknown"]
    un = sum(unknown.values())
    print(f"unknown lines  : {un} ({un / total:.1%})  [parser iteration backlog]")
    for msg, n in Counter(unknown).most_common(top_n):
        pat = re.sub(r"\d+(?:\.\d+)?", "N", msg)[:100]
        print(f"  {n:5d}  {pat}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    sys.exit(main(sys.argv[1], n))
