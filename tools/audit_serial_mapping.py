"""Reproduce the collector's per-file serial detection and audit it.

Reads the last 2 MB of each当天 OAS log like tools/screenshot_capture.py,
counts AdbDevice(serial=...) lines, and prints each serial's first/last
matched-line timestamps together with the nearestChess decision lines so the
mapping can be judged directly against ground truth.
"""
import re
import sys
from collections import Counter
from pathlib import Path

LOGS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install\log")
_SERIAL_RE = re.compile(r"AdbDevice\(serial=([A-Za-z0-9_.:-]+)\)")
_TS_RE = re.compile(r"^\S+\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")

sys.stdout.reconfigure(encoding="utf-8", newline="\n")

for path in sorted(LOGS.glob("2026-10-27_tomoe*.txt")):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 2_000_000))
        fh.readline()
        lines = fh.read().splitlines()
    hits = []          # (ts, serial)
    chess = []         # decision-ish lines
    for ln in lines:
        m = _SERIAL_RE.search(ln)
        if m:
            ts = _TS_RE.match(ln)
            hits.append((ts.group(1) if ts else "?", m.group(1)))
        if "Chess" in ln and ("decision" in ln or "NEXT" in ln
                              or "START" in ln or "chess" in ln):
            ts = _TS_RE.match(ln)
            if ts:
                chess.append((ts.group(1), ln.strip()[:100]))
    counter = Counter(h[1] for h in hits)
    print(f"\n=== {path.name}  ({len(lines)} tail lines) ===")
    print(f"  AdbDevice hits: {len(hits)}  most_common={counter.most_common()}")
    if hits:
        for serial in counter:
            marks = [(ts, s) for ts, s in hits if s == serial]
            print(f"  serial {serial}: first={marks[0][0]}  last={marks[-1][0]}"
                  f"  n={len(marks)}")
    print(f"  Chess lines in tail: {len(chess)}")
    for ts, ln in chess[:3]:
        print(f"    {ts} {ln}")
    if chess:
        ts, ln = chess[-1]
        print(f"    ... {ts} {ln}")
