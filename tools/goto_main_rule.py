"""Exit whatever screen an emulator is stuck on, back to the main courtyard.

Production use of the *rule* system only (no model, no vision): imports OAS's
GotoMain ScriptTask — the same tested navigation the scheduler runs before
every task — with `recovery_navigation=True`, so unrecognized screens
(interrupted chess games, mid-battle leftovers) are exited through the
standard recovery chain.

Safety:
- preflight identical to tools/trial_vision_task.py (image server up +
  OAS scheduler log silence) so we never collide with a scheduled task;
- hard watchdog (--minutes, default 4) kills the process if OAS's own
  guards fail to end the run;
- post-verify: one adb screencap -> page classifier read (no clicks).

Usage:
    toolkit python tools/goto_main_rule.py --config tomoe1
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
ADB = WORKSPACE / "standalone" / "bin" / "adb.exe"
VISION_URL = "http://127.0.0.1:25071/page"

CONFIG_SERIAL = {"tomoe1": "127.0.0.1:16384", "tomoe2": "127.0.0.1:16448"}


def preflight(oas: Path, idle_seconds: int = 60) -> int:
    import time as _t
    try:
        with socket.create_connection(("127.0.0.1", 22269), timeout=3):
            pass
    except OSError as exc:
        print(f"PREFLIGHT FAIL: OAS image server 22269 unreachable "
              f"({exc.__class__.__name__})")
        return 4
    newest, name = 0.0, "-"
    p: Path
    for p in (oas / "log").glob("*_tomoe*.txt"):
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if m > newest:
            newest, name = m, p.name
    silence = _t.time() - newest if newest else 1e9
    if silence < idle_seconds:
        print(f"PREFLIGHT FAIL: OAS wrote {name} {int(silence)}s ago — a task "
              f"may be actively driving the emulator (need {idle_seconds}s)")
        return 2
    print(f"preflight OK: image server up, OAS log silent {int(silence)}s")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tomoe1")
    ap.add_argument("--oas", default=str(DEFAULT_OAS))
    ap.add_argument("--minutes", type=int, default=4)
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_preflight and (rc := preflight(Path(args.oas))):
        return rc

    def watchdog():
        print(f"WATCHDOG: {args.minutes}min elapsed — killing process",
              flush=True)
        os._exit(9)
    threading.Timer(args.minutes * 60, watchdog).start()

    os.chdir(args.oas)
    if args.oas not in sys.path:
        sys.path.insert(0, args.oas)

    from module.exception import TaskEnd  # noqa: E402
    from script import Script  # noqa: E402
    import importlib.util  # noqa: E402

    serial = CONFIG_SERIAL.get(args.config)
    print(f"{datetime.now():%H:%M:%S} goto-main (rule) config={args.config} "
          f"serial={serial}")
    script = Script(args.config)

    spec = importlib.util.spec_from_file_location(
        "goto_main_rule_task",
        Path(args.oas) / "tasks" / "GotoMain" / "script_task.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner = mod.ScriptTask(config=script.config, device=script.device)

    status = "unknown"
    try:
        runner.run()
        status = "completed"
    except TaskEnd as te:
        status = f"TaskEnd: {te}"
    except Exception as exc:  # noqa: BLE001
        status = f"{type(exc).__name__}: {exc}"
    print(f"{datetime.now():%H:%M:%S} goto-main finished: {status}")

    if serial:
        try:
            r = subprocess.run([str(ADB), "-s", serial, "exec-out",
                                "screencap", "-p"],
                               capture_output=True, timeout=30)
            png = r.stdout
            if png.startswith(b"\x89PNG\r\n\x1a\n"):
                req = urllib.request.Request(
                    VISION_URL, data=png, method="POST",
                    headers={"Content-Type": "image/png"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    print(f"verify screen: {resp.read().decode('utf-8')}")
        except Exception as exc:  # noqa: BLE001
            print(f"verify failed: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
