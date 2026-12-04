"""Data collection flywheel: run zero-data tasks under the rule system to
generate training logs.

The 28 tasks with no logged data cannot be distilled — this script runs them
under OAS's own rule implementation (mode=rule) purely to produce data.

HARD SAFETY RULE: never run while the user's OAS is active. Two processes
driving one emulator means conflicting clicks on a live account — and a
collector subprocess writing the shared config even WAKES the user's idle
scheduler (observed 2026-10-21: config auto-save -> config_watcher ->
scheduler refresh -> the user's OAS started a task mid-collection).
The pre-flight check therefore refuses to start when any OAS-related
process is alive; --force overrides (only with explicit user approval).

Also sequential BY DESIGN: OAS's OCR/image RPC ports are global
(deploy.yaml: OcrServerPort 22268 / ImageServerPort 22269) — only one OAS
process may run at a time.

Usage:
    python tools/collect.py [--config tomoe1] [--timeout 210] [--limit N]
                            [--tasks A,B,C] [--list] [--force]
"""
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "models"
DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
PYTHON = DEFAULT_OAS / "toolkit" / "python.exe"

sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from trace.replay import load_pairs_by_task  # noqa: E402


def oas_processes_alive() -> list:
    """Names of running OAS-related processes (tasklist sees everything,
    unlike Get-Process -Name python* which missed pythonw.exe)."""
    try:
        out = subprocess.run(["tasklist", "/fo", "csv", "/nh"],
                             capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        return []
    alive = []
    for line in out.splitlines():
        name = line.split(",", 1)[0].strip('"').lower()
        if name in ("pythonw.exe", "python.exe") or name.startswith("oas"):
            alive.append(name)
    return alive


def preflight(force: bool) -> bool:
    alive = oas_processes_alive()
    if alive and not force:
        print("REFUSING TO COLLECT: OAS-related processes are running:")
        print(f"  {alive}")
        print("Two drivers on one emulator = conflicting clicks on a live")
        print("account, and a collector config write wakes the user's")
        print("scheduler. Stop the user's OAS first, or re-run with --force")
        print("(only with explicit user approval).")
        return False
    if alive:
        print(f"WARNING: --force given; OAS processes alive: {alive}")
    return True


def log_path(config: str) -> Path:
    return DEFAULT_OAS / "log" / f"{date.today():%Y-%m-%d}_{config}.txt"


def episodes_today(config: str) -> Counter:
    from trace.episodes import segment
    from trace.parse import parse_file
    p = log_path(config)
    if not p.exists():
        return Counter()
    c = Counter()
    for ep in segment(parse_file(p)):
        c[ep.task] += 1
    return c


def all_activities() -> list:
    repo = DEFAULT_OAS
    non = {"GameUi", "GotoMain", "Restart", "Script", "Utils", "Component",
           "base_task.py", "__pycache__"}
    return sorted(p.name for p in (repo / "tasks").iterdir()
                  if p.is_dir() and p.name not in non)


def zero_data_tasks() -> list:
    """Activities with NO pairs in any log (true zero-data)."""
    by_task = load_pairs_by_task(DEFAULT_OAS / "log")
    return [t for t in all_activities() if not by_task.get(t)]


def run_one(task: str, config: str, timeout: int):
    """Run one task under the rule system. Returns (status, seconds)."""
    out = WORKSPACE / f"_collect_{task}.log"
    t0 = time.time()
    try:
        with open(out, "w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [str(PYTHON), "-B", str(WORKSPACE / "tools" / "run_task.py"),
                 task, "--execute", "--mode", "rule", "--config", config],
                timeout=timeout, stdout=fh, stderr=subprocess.STDOUT)
        status = "completed" if proc.returncode == 0 else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        status = "timeout"
    return status, time.time() - t0


def main(argv) -> int:
    config = "tomoe1"
    timeout = 210
    limit = None
    only = None
    if "--config" in argv:
        config = argv[argv.index("--config") + 1]
    if "--timeout" in argv:
        timeout = int(argv[argv.index("--timeout") + 1])
    if "--limit" in argv:
        limit = int(argv[argv.index("--limit") + 1])
    if "--tasks" in argv:
        only = argv[argv.index("--tasks") + 1].split(",")

    missing = zero_data_tasks()
    if only:
        missing = [t for t in missing if t in only]
    if limit:
        missing = missing[:limit]

    if "--list" in argv or not missing:
        print(f"zero-data tasks ({len(missing)}): {missing}")
        return 0

    force = "--force" in argv
    if not preflight(force):
        return 3

    print(f"collecting {len(missing)} tasks on config '{config}' "
          f"(timeout {timeout}s each, sequential)", flush=True)
    print(f"{'task':28s} {'status':10s} {'secs':>6s} {'new_eps':>8s}", flush=True)
    results = []
    for i, task in enumerate(missing, 1):
        before = episodes_today(config).get(task, 0)
        status, secs = run_one(task, config, timeout)
        after = episodes_today(config).get(task, 0)
        delta = after - before
        results.append((task, status, secs, delta))
        print(f"[{i}/{len(missing)}] {task:24s} {status:10s} {secs:6.0f} "
              f"{delta:8d}", flush=True)

    ok = [r for r in results if r[3] > 0]
    print()
    print(f"done: {len(ok)}/{len(results)} tasks produced data", flush=True)
    for task, status, secs, delta in results:
        mark = "DATA" if delta > 0 else "  - "
        print(f"  {mark} {task:28s} {status:10s} eps+={delta}", flush=True)
    print("next: re-run tools/gate.py to fold the new data into the model",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
