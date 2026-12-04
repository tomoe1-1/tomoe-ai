"""Page-classifier auto-retrain daemon (stdlib-only, watchdog-managed).

Watches the collector index for page_arrived-frame growth. When the count
grows by --threshold (default 40) since the last promotion, it:
    1. backs up vision/page_classifier.pt (+ classes json);
    2. rebuilds the dataset   (vision/build_page_dataset.py, training venv);
    3. retrains               (vision/train_classifier.py,  batch 8 @ 640);
    4. re-evaluates fresh     (vision/eval_classifier.py);
    5. promotes only if val >= max(PROMOTE_FLOOR, prev_val - 0.5pp), then
       hot-swaps page_server (stop + start launcher, /health verified);
       otherwise restores the backup and reports.
Failures are recorded and logged; the loop NEVER dies from a bad cycle
(watchdog would only respawn the daemon). Torch lives only inside the
training-venv subprocesses (house rule) and is freed after each trainer.

Usage:
    python vision/page_autotrain.py --interval 900          # daemon
    python vision/page_autotrain.py --once                  # one cycle
    python vision/page_autotrain.py --status
State/log: models/page_autotrain_state.json / models/page_autotrain.log
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
STATE = WORKSPACE / "models" / "page_autotrain_state.json"
LOCK = WORKSPACE / "models" / "page_autotrain.lock"
LOG = WORKSPACE / "models" / "page_autotrain.log"
SCREENSHOTS = WORKSPACE / "datasets" / "screenshots"
WEIGHTS = WORKSPACE / "vision" / "page_classifier.pt"
CLASSES = WORKSPACE / "vision" / "page_classes.json"
PY_VENV = WORKSPACE / ".stackvenv-313" / "Scripts" / "python.exe"
SERVER_PS1 = WORKSPACE / "vision" / "start_page_server.ps1"

PROMOTE_FLOOR = 92.0      # never promote below this val accuracy
PROMOTE_TOLERANCE = 0.5   # allow at most this many pp worse than the last val
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_VAL_RE = re.compile(r"reload check: (\d+)/(\d+) = ([\d.]+)%")

sys.stdout.reconfigure(encoding="utf-8", newline="\n")


def log(msg: str) -> None:
    if LOG.exists() and LOG.stat().st_size > 2 * 1024 * 1024:
        try:
            LOG.replace(LOG.with_suffix(".log.old"))
        except OSError:
            pass
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    try:
        print(line, flush=True)
    except Exception:
        pass


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(state: dict) -> None:
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1),
                     encoding="utf-8")


def pid_alive(pid: int) -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue) -ne $null"],
        capture_output=True, text=True, timeout=20,
        creationflags=_NO_WINDOW)
    return "True" in (out.stdout or "")


def count_frames() -> int:
    """Usable page_arrived records across all index files (png on disk)."""
    n = 0
    for idx in SCREENSHOTS.glob("index-*.jsonl"):
        try:
            for line in idx.read_text(encoding="utf-8").splitlines():
                if '"page_arrived"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("event") != "page_arrived":
                    continue
                if (SCREENSHOTS / r.get("file", "")).is_file():
                    n += 1
        except OSError:
            continue
    return n


def run_step(args: list[str], timeout: int, name: str) -> tuple[int, str]:
    out = subprocess.run(
        [str(PY_VENV), "-u", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, cwd=WORKSPACE, creationflags=_NO_WINDOW)
    tail = ((out.stdout or "") + (out.stderr or ""))[-4000:]
    log(f"  [{name}] rc={out.returncode} tail={tail.strip()[-600:] or '-'}")
    return out.returncode, tail


def swap_server(promote: bool) -> bool:
    """Hot-reload page_server to the weights CURRENTLY on disk."""
    out = subprocess.run(
        ["powershell", "-ExecutionPolicy", "Bypass", "-File",
         str(SERVER_PS1), "-Stop"],
        capture_output=True, text=True, timeout=120,
        creationflags=_NO_WINDOW)
    log(f"  [server] stop rc={out.returncode} {(out.stdout or '').strip()[:80]}")
    out = subprocess.run(
        ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(SERVER_PS1)],
        capture_output=True, text=True, timeout=120,
        creationflags=_NO_WINDOW)
    log(f"  [server] start rc={out.returncode} {(out.stdout or '').strip()[:80]}")
    time.sleep(10)
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:25071/health",
                                    timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
        ok = bool(health.get("loaded"))
        log(f"  [server] health loaded={ok}")
        return ok
    except Exception as exc:  # noqa: BLE001 — must never break the loop
        log(f"  [server] health check failed: {exc.__class__.__name__}: {exc}")
        return False


def cycle(threshold: int, batch: int, size: int, force: bool = False) -> bool:
    """Run at most one full train promotion. Returns True if it worked."""
    state = load_state()
    total = count_frames()
    trained_total = state.get("trained_total")
    if trained_total is None:
        state["trained_total"] = total
        state.setdefault("prev_val", None)
        write_state(state)
        log(f"seeded: trained_total={total} (no training on the first cycle)")
        return True

    if not force and total - trained_total < threshold:
        return True

    # lock against concurrent cycles (watchdog retry / orphan children).
    # The owner is THIS process; a lock whose owner has died is stale.
    if LOCK.exists():
        try:
            lock = json.loads(LOCK.read_text(encoding="utf-8"))
            if lock.get("owner_pid"):
                owner = int(lock["owner_pid"])
                if owner != os.getpid() and pid_alive(owner):
                    log(f"lock busy (owner pid {owner}), skip cycle")
                    return True
        except (OSError, ValueError):
            pass

    log(f"cycle start: frames {trained_total} -> {total} "
        f"(+{total - trained_total}, threshold {threshold})")
    LOCK.parent.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps({"start": datetime.now().isoformat(),
                                "owner_pid": os.getpid()}),
                    encoding="utf-8")
    prev_val = state.get("prev_val")
    promoted = False
    try:
        # 1. backup current weights
        bak_w, bak_c = WEIGHTS.with_suffix(".pt.prev"), CLASSES.with_suffix(
            ".json.prev")
        if WEIGHTS.exists():
            bak_w.write_bytes(WEIGHTS.read_bytes())
        if CLASSES.exists():
            bak_c.write_bytes(CLASSES.read_bytes())

        # 2. rebuild dataset
        rc, _ = run_step(["vision/build_page_dataset.py"], 600, "build")
        if rc != 0:
            raise RuntimeError(f"build rc={rc}")

        # 3. retrain (torch inside the training venv only)
        rc, out = run_step(
            ["vision/train_classifier.py", "--data", "datasets/screenshots",
             "--epochs", "20", "--batch", str(batch), "--size", str(size)],
            3600, "train")
        if rc != 0:
            raise RuntimeError(f"train rc={rc}")

        # 4. fresh evaluation
        rc, out = run_step(["vision/eval_classifier.py"], 900, "eval")
        m = _VAL_RE.search(out or "")
        val = float(m.group(3)) if m else 0.0
        log(f"  [eval] val={val:.1f}% prev={prev_val}")
        if val == 0.0 and rc == 0:
            raise RuntimeError("could not parse eval output")
        promote = (rc == 0 and val >= PROMOTE_FLOOR
                   and (prev_val is None
                        or val >= prev_val - PROMOTE_TOLERANCE))
        if promote:
            val2, ok = val, swap_server(True)
            promoted = ok
            if not ok:
                log("  [server] hot-swap FAILED — keeping new weights on "
                    "disk, server restart needed manually")
        else:
            # rollback to the previous weights
            if bak_w.exists():
                WEIGHTS.write_bytes(bak_w.read_bytes())
            if bak_c.exists():
                CLASSES.write_bytes(bak_c.read_bytes())
            log(f"  [gate] NOT promoted (floor {PROMOTE_FLOOR}, "
                f"tolerance {PROMOTE_TOLERANCE}) — weights restored")
        state.update({
            "trained_total": total,
            "prev_val": (val if promote else prev_val),
            "last_cycle": datetime.now().isoformat(timespec="seconds"),
            "last_val": val, "promoted": promoted,
            "runs": ([{"at": datetime.now().isoformat(timespec="seconds"),
                       "from": trained_total, "to": total, "val": val,
                       "promoted": promoted}] + state.get("runs", []))[-10:],
            "last_error": None,
        })
        write_state(state)
        log(f"cycle done: promoted={promoted} val={val}%")
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"cycle FAILED: {type(exc).__name__}: {exc}")
        state["last_error"] = f"{datetime.now():%m-%d %H:%M} {type(exc).__name__}: {exc}"
        write_state(state)
        try:
            # restore weights so the served model stays coherent with disk
            bak_w = WEIGHTS.with_suffix(".pt.prev")
            bak_c = CLASSES.with_suffix(".json.prev")
            if bak_w.exists():
                WEIGHTS.write_bytes(bak_w.read_bytes())
            if bak_c.exists():
                CLASSES.write_bytes(bak_c.read_bytes())
        except OSError:
            pass
        return False
    finally:
        try:
            LOCK.unlink()
        except OSError:
            pass


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=900)
    ap.add_argument("--threshold", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)

    if args.status:
        print(json.dumps(load_state(), ensure_ascii=False, indent=1))
        return 0
    if args.once:
        cycle(args.threshold, args.batch, args.size)
        return 0
    log(f"page_autotrain daemon start (pid {__import__('os').getpid()}, "
        f"interval {args.interval}s, threshold {args.threshold})")
    while True:
        try:
            cycle(args.threshold, args.batch, args.size)
        except Exception as exc:  # noqa: BLE001
            log(f"[ERROR] cycle crashed: {type(exc).__name__}: {exc}")
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
