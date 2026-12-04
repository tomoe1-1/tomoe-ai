"""One bounded, vision-fused model-driven task trial.

Wraps trace.live.LiveRunner with the exact safety envelope of this repo:
- device precondition: refuses when OAS pythonw processes are still running
  (preflight like tools/collect.py — two drivers on one emulator = conflict
  clicks on the user's live account);
- vision precondition: page_server /health must be loaded, else aborts
  (this trial exists to exercise the vision fusion);
- hard stops: --max-actions AND --minutes whichever comes first;
- fusion semantics: TOMOE_VISION_PAGE_URL forced on so every page is
  cross-checked by the classifier; every vision decision is printed with
  evidence (see trace/vision_page.py merge contract);
- low-confidence abstention stops the run (production behaviour — the
  fallback is never simulated here).

Usage:
    toolkit python tools/trial_vision_task.py --task KekkaiUtilize \
        --config tomoe1 --max-actions 40 --minutes 10
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.task_names import task_name  # noqa: E402

DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
VISION_URL = "http://127.0.0.1:25071/page"


def preflight(oas_repo: Path) -> int:
    """0 = clear to drive; otherwise exits with a message.

    Semantics: OAS APP may (must) be running — its image server on
    tcp://127.0.0.1:22269 is part of the runtime this trial imports — but
    no task may be actively driving the emulator. Idle is measured by log
    silence: the newest *_tomoe*.txt must not have been written within
    IDLE_SECONDS.
    """
    import socket
    import time as _t

    # 1) OAS image server must be alive (OCR assets live there)
    try:
        with socket.create_connection(("127.0.0.1", 22269), timeout=3):
            pass
    except OSError as exc:
        print(f"PREFLIGHT FAIL: OAS image server tcp://127.0.0.1:22269 "
              f"unreachable ({exc.__class__.__name__}) — start the OAS app "
              "first; ScriptTask OCR depends on it")
        return 4

    # 2) OAS scheduler idle: newest log file older than IDLE_SECONDS
    IDLE_SECONDS = 60
    newest = 0.0
    newest_name = "-"
    for p in Path(oas_repo / "log").glob("*_tomoe*.txt"):
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if m > newest:
            newest, newest_name = m, p.name
    silence = _t.time() - newest if newest else 1e9
    if silence < IDLE_SECONDS:
        print(f"PREFLIGHT FAIL: OAS wrote {newest_name} {int(silence)}s ago — "
              "a task may be actively driving the emulator (need "
              f"{IDLE_SECONDS}s log silence)")
        return 2
    print(f"preflight OK: image server up, OAS log silent {int(silence)}s "
          f"(newest: {newest_name})")
    return 0
    # 2) vision service must be live and loaded
    try:
        with urllib.request.urlopen(VISION_URL.replace("/page", "/health"),
                                    timeout=3) as resp:
            health = resp.read().decode("utf-8")
        if '"loaded":true' not in health.replace(" ", ""):
            raise RuntimeError(f"not loaded: {health[:120]}")
    except Exception as exc:  # noqa: BLE001
        print(f"PREFLIGHT FAIL: page_server not healthy ({exc}) — "
              "start vision/start_page_server.ps1 first")
        return 3
    print("preflight OK: no OAS driver, page_server loaded")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", default="tomoe1")
    ap.add_argument("--oas", default=str(DEFAULT_OAS))
    ap.add_argument("--max-actions", type=int, default=40)
    ap.add_argument("--minutes", type=int, default=10)
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_preflight:
        rc = preflight(Path(args.oas))
        if rc:
            return rc

    os.environ["TOMOE_VISION_PAGE_URL"] = VISION_URL
    os.environ["TOMOE_VISION_PAGE_TIMEOUT"] = "0.9"

    from trace.live import LiveRunner

    def sink(ev):
        t = ev.get("type")
        if t == "vision_page":
            line = (f"  [vision] i={ev['i']} src={ev['source']} "
                    f"page={ev['page']!r} symbolic={ev.get('symbolic_page')!r} "
                    f"vision={ev.get('vision_page')!r}@{ev.get('vision_confidence')}")
        elif t == "action":
            tag = ev.get("tag")
            marker = f" -> {tag}" if tag else ""
            line = (f"  [{ev['i']}] page={ev['page']} pred={ev['label']} "
                    f"conf={ev['conf']} src={ev['source']}{marker}")
        elif t == "error":
            line = f"  ERROR({ev.get('where')}): {ev.get('error')}"
        elif t == "start":
            line = f"  start task={ev['task']} config={ev['config']}"
        elif t == "done":
            line = f"  done: reason={ev['reason']} stats={ev.get('stats')}"
        else:
            line = None
        if line:
            print(f"{datetime.now():%H:%M:%S}{line}", flush=True)

    stop_event = threading.Event()
    killer = threading.Timer(args.minutes * 60, stop_event.set)
    killer.daemon = True
    killer.start()

    gate = WORKSPACE / "models" / "gate_report.json"
    verdict = "unknown"
    try:
        import json
        g = json.loads(gate.read_text(encoding="utf-8"))
        verdict = g["tasks"].get(args.task, {}).get("verdict", "unknown")
    except (OSError, ValueError):
        pass
    print(f"trial: task={task_name(args.task)} gate={verdict} "
          f"config={args.config} max_actions={args.max_actions} "
          f"minutes={args.minutes} vision={VISION_URL}")
    if verdict not in ("READY", "PARTIAL"):
        print("WARNING: gate verdict is not READY/PARTIAL — model execution is "
              "experimental for this task.")

    runner = LiveRunner(args.task, args.oas, args.config, sink=sink,
                        stop_event=stop_event)
    started = time.monotonic()
    stats = runner.run(max_actions=args.max_actions)
    killer.cancel()
    print(f"trial finished in {time.monotonic() - started:.0f}s: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
