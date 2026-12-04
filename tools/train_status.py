"""Shared live status for the autotrain flywheel.

Two small JSON files are written atomically:

``models/autotrain_status.json``
    Written by autotrain.py (cycle state, heartbeat, next-cycle ETA).
``experiments/<run_id>/status.json``
    Written by experiment.py (fine-grained training phase).

The console service only reads these files, so status collection can never
block or crash a training cycle.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "models"
EXPERIMENT_DIR = WORKSPACE / "experiments"
STATUS_FILE = MODEL_DIR / "autotrain_status.json"

_LOCK = threading.RLock()


def now_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time()) \
        .isoformat(timespec="seconds")


def _write_json(path: Path, data: dict) -> bool:
    """Atomic best-effort write; status must never break a cycle."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    payload = json.dumps(data, ensure_ascii=False, indent=1)
    tmp = path.with_name(path.name + ".tmp")
    with _LOCK:
        for attempt in range(4):
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, path)
                return True
            except OSError:
                time.sleep(0.05 * (attempt + 1))
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def read_status() -> dict:
    for _ in range(3):
        try:
            data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            time.sleep(0.03)
    return {}


def write_status(fields: dict, merge: bool = False) -> dict:
    """Replace (or merge) the autotrain status file."""
    with _LOCK:
        data = read_status() if merge else {}
        data.update(fields)
        ts = time.time()
        data["updated_at"] = now_iso(ts)
        data["updated_ts"] = ts
        _write_json(STATUS_FILE, data)
        return data


def update_status(**fields) -> dict:
    return write_status(fields, merge=True)


def write_run_status(run_id: str, fields: dict) -> bool:
    """Write the fine-grained phase of one experiment run."""
    ts = time.time()
    data = {"run_id": run_id, "updated_at": now_iso(ts), "updated_ts": ts}
    data.update(fields)
    return _write_json(EXPERIMENT_DIR / run_id / "status.json", data)


def start_heartbeat(interval: float = 10.0) -> None:
    """Keep ``heartbeat_ts`` fresh even while experiment.py is running."""
    def beat() -> None:
        while True:
            try:
                now = time.time()
                update_status(heartbeat_at=now_iso(now), heartbeat_ts=now)
            except Exception:
                pass
            time.sleep(interval)

    threading.Thread(target=beat, name="train-status-heartbeat",
                     daemon=True).start()
