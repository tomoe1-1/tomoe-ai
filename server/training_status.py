"""Read-only live view of the autotrain flywheel.

The console polls this once every few seconds. All data comes from small
JSON files and the append-only training log, so querying it never touches
the training subprocess or the emulator.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median

WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "models"
EXPERIMENT_DIR = WORKSPACE / "experiments"
STATUS_FILE = MODEL_DIR / "autotrain_status.json"
STATE_FILE = MODEL_DIR / "autotrain_state.json"
HISTORY_FILE = MODEL_DIR / "history.jsonl"
CURRENT_FILE = MODEL_DIR / "current.json"
MODEL_FILE = MODEL_DIR / "model_v2.json"
LOG_FILE = MODEL_DIR / "autotrain.log"
DEFAULT_INTERVAL = 900
HEARTBEAT_STALE = 45.0
DELAY_GRACE = 120.0

STATE_LABELS = {
    "starting": "启动中",
    "running": "训练中",
    "waiting": "等待下一轮",
    "delayed": "等待超时",
    "stopped": "未运行",
}

PHASE_LABELS = {
    "checking": "检查新日志",
    "experiment": "启动实验",
    "prepare": "准备数据",
    "snapshot": "冻结日志快照",
    "dataset": "构建训练集",
    "features": "提取特征",
    "train": "训练候选模型",
    "evaluate": "评估候选模型",
    "gate": "运行发布门禁",
    "promote": "发布模型",
    "done": "本轮完成",
    "waiting": "等待下一轮",
    "starting": "启动中",
    "stopped": "已停止",
}

PHASE_PROGRESS = {
    "checking": 0.02,
    "experiment": 0.05,
    "prepare": 0.12,
    "snapshot": 0.18,
    "dataset": 0.28,
    "features": 0.38,
    "train": 0.58,
    "evaluate": 0.78,
    "gate": 0.90,
    "promote": 0.96,
    "done": 1.0,
}

_LOG_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \| (.*)$")
_CYCLE_START = re.compile(r"cycle (\d+): frozen-snapshot experiment (\S+)")
_CYCLE_DONE = re.compile(
    r"cycle (\d+): cand .+? \| (promote|keep_current|would_promote) "
    r"\((\d+)s\)")
_SKIP = re.compile(r"no new log data")
_FAILED = re.compile(
    r"cycle (\d+): (?:experiment FAILED|experiment timed out|"
    r"result\.json unreadable)")

_PID_CACHE = {"at": 0.0, "pid": None}


def _load(path: Path, default=None):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data
    except (OSError, ValueError):
        return default


def _tail(path: Path, limit: int):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return list(deque(fh, maxlen=limit))
    except OSError:
        return []


def _log_ts(value: str):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").timestamp()
    except (TypeError, ValueError):
        return None


def _num_ts(value, fallback=None):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            pass
    return fallback


def _iso(ts):
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds") if ts else None


def _parse_log() -> dict:
    out = {
        "interval": None,
        "cycle": None,
        "run_id": None,
        "started_ts": None,
        "finished_ts": None,
        "last_ts": None,
        "last_event": None,
        "error": None,
    }
    for raw in _tail(LOG_FILE, 400):
        m = _LOG_LINE.match(raw.rstrip("\r\n"))
        if not m:
            continue
        ts = _log_ts(m.group(1))
        msg = m.group(2)
        out["last_ts"] = ts

        m2 = re.search(r"autotrain started \(interval=(\d+)s", msg)
        if m2:
            out["interval"] = int(m2.group(1))
            out["last_event"] = "started"
            continue

        m2 = _CYCLE_START.search(msg)
        if m2:
            out.update(cycle=int(m2.group(1)), run_id=m2.group(2),
                       started_ts=ts, finished_ts=None,
                       last_event="cycle_start", error=None)
            continue

        m2 = _CYCLE_DONE.search(msg)
        if m2:
            out.update(cycle=int(m2.group(1)), finished_ts=ts,
                       last_event="cycle_done", error=None)
            continue

        if _SKIP.search(msg):
            out.update(finished_ts=ts, last_event="skip", error=None)
            continue

        if _FAILED.search(msg):
            out.update(finished_ts=ts, last_event="failed",
                       error=msg[:400])
    return out


def _history(limit: int = 12) -> list:
    rows = []
    for raw in _tail(HISTORY_FILE, max(limit * 4, 80)):
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("cycle") is not None:
            rows.append(row)
    return rows[-limit:]


def _pid_ok(pid) -> bool:
    try:
        import psutil
        proc = psutil.Process(int(pid))
        name = (proc.name() or "").lower()
        return bool(proc.is_running()) and name.startswith("python") and \
            "autotrain.py" in " ".join(proc.cmdline())
    except Exception:
        return False


def _find_autotrain_pid(status: dict):
    """Find the autotrain process, preferring the PID in the status file."""
    pid = status.get("pid")
    if pid and _pid_ok(pid):
        return int(pid)

    now = time.time()
    if now - _PID_CACHE["at"] < 5:
        return _PID_CACHE["pid"]
    found = None
    try:
        import psutil
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmd = " ".join(proc.info.get("cmdline") or [])
            except Exception:
                continue
            if not name.startswith("python"):
                continue
            if "autotrain.py" in cmd and "tomoe-ai" in cmd.lower():
                found = int(proc.info["pid"])
                break
    except Exception:
        found = None
    _PID_CACHE.update(at=now, pid=found)
    return found


def _result_row(row: dict) -> dict:
    if not isinstance(row, dict):
        return {}
    return {
        "ts": row.get("ts"),
        "cycle": row.get("cycle"),
        "run_id": row.get("run_id"),
        "snapshot": row.get("snapshot"),
        "top1": row.get("top1"),
        "macro_top1": row.get("macro_top1"),
        "precision_at_conf": row.get("precision_at_conf"),
        "coverage_at_conf": row.get("coverage_at_conf"),
        "current_top1": row.get("current_top1"),
        "current_macro": row.get("current_macro"),
        "certified": row.get("certified"),
        "eligible": row.get("eligible"),
        "promoted": row.get("promoted"),
        "decision": row.get("decision")
        or ("promote" if row.get("promoted") else "keep_current"),
        "seconds": row.get("seconds"),
    }


def build_status() -> dict:
    now = time.time()
    status = _load(STATUS_FILE, {}) or {}
    state = _load(STATE_FILE, {}) or {}
    current = _load(CURRENT_FILE, {}) or {}
    model_payload = _load(MODEL_FILE, {}) or {}
    history = _history(12)
    log = _parse_log()

    pid = _find_autotrain_pid(status)
    hb_ts = _num_ts(status.get("heartbeat_ts"),
                    _num_ts(status.get("heartbeat_at")))
    hb_age = now - hb_ts if hb_ts else None
    alive = bool(pid) or (hb_age is not None and hb_age <= HEARTBEAT_STALE)

    raw_state = status.get("state") or ""
    log_started = log.get("started_ts")
    log_finished = log.get("finished_ts")
    log_in_cycle = bool(log_started) and (
        log_finished is None or log_started > log_finished)

    # The log is append-only and can lead the status file by a moment.
    if log_in_cycle and raw_state in ("", "starting", "waiting", "stopped"):
        raw_state = "running"
    if raw_state == "running" and log.get("last_event") in (
            "cycle_done", "skip", "failed"):
        raw_state = "waiting"
    if not raw_state:
        raw_state = ("running" if log_in_cycle else
                     "waiting" if alive else "stopped")
    if not alive:
        raw_state = "stopped"
    elif raw_state == "stopped":
        raw_state = "running" if log_in_cycle else "starting"

    interval = status.get("interval") or log.get("interval") or DEFAULT_INTERVAL
    try:
        interval = max(30, int(interval))
    except (TypeError, ValueError):
        interval = DEFAULT_INTERVAL

    cycle = status.get("cycle") or log.get("cycle") or state.get("cycles")
    run_id = status.get("run_id") or log.get("run_id") or \
        state.get("current_run")
    if raw_state == "running" and log.get("run_id"):
        # Newest cycle start wins over a stale waiting status.
        run_id = log["run_id"]
        cycle = log.get("cycle") or cycle

    run_status = {}
    if run_id:
        candidate = _load(EXPERIMENT_DIR / run_id / "status.json", {}) or {}
        if candidate.get("run_id") == run_id:
            run_status = candidate

    started_ts = _num_ts(status.get("started_ts"),
                         _num_ts(status.get("started_at"), log_started))
    finished_ts = _num_ts(status.get("finished_ts"),
                          _num_ts(status.get("finished_at"), log_finished))
    next_ts = _num_ts(status.get("next_cycle_ts"),
                      _num_ts(status.get("next_cycle_at")))

    if raw_state in ("waiting", "delayed") and not next_ts:
        base = finished_ts or log.get("last_ts") or started_ts or now
        next_ts = base + interval
    next_in = max(0.0, next_ts - now) if next_ts else 0.0

    if raw_state == "waiting" and next_ts and now > next_ts + DELAY_GRACE:
        raw_state = "delayed"

    last_row = _result_row(history[-1]) if history else \
        _result_row(status.get("last_result") or {})
    last_seconds = last_row.get("seconds")
    if last_seconds is None and finished_ts and started_ts:
        last_seconds = round(finished_ts - started_ts, 1)

    recent_seconds = [
        float(r["seconds"]) for r in history
        if isinstance(r.get("seconds"), (int, float))
    ][-8:]
    estimate = median(recent_seconds) if recent_seconds else 60.0
    estimate = min(600.0, max(15.0, float(estimate)))

    elapsed = 0.0
    eta = 0.0
    progress = 0.0
    phase_name = raw_state
    phase_label = STATE_LABELS.get(raw_state, "未知")

    if raw_state == "running":
        started_ts = started_ts or now
        elapsed = max(0.0, now - started_ts)
        phase_name = (run_status.get("phase") or status.get("phase")
                      or log.get("last_event") or "experiment")
        if phase_name in ("cycle_start", "started"):
            phase_name = "experiment"
        phase_label = (run_status.get("phase_label")
                       or PHASE_LABELS.get(phase_name, "训练中"))
        progress = PHASE_PROGRESS.get(phase_name, 0.05)
        if elapsed > estimate:
            progress = max(progress, 0.92)
        eta = max(0.0, estimate - elapsed)
    elif raw_state in ("waiting", "delayed"):
        phase_name = "waiting"
        phase_label = PHASE_LABELS["waiting"]
        progress = 0.0 if not next_ts else \
            min(1.0, max(0.0, 1.0 - next_in / interval))
        if raw_state == "delayed":
            progress = 1.0
    elif raw_state == "starting":
        phase_name = status.get("phase") or "starting"
        phase_label = (status.get("phase_label")
                       or PHASE_LABELS.get(phase_name, "启动中"))
        progress = PHASE_PROGRESS.get(phase_name, 0.02)
    elif raw_state == "stopped":
        phase_name = "stopped"
        phase_label = PHASE_LABELS["stopped"]

    if raw_state == "running" and len(history) and \
            elapsed > estimate * 1.5:
        note = "本轮耗时超过历史中位数，仍在运行"
    elif raw_state == "waiting" and log.get("last_event") == "skip":
        note = "上一轮日志无新数据，已跳过"
    elif raw_state == "waiting" and next_in <= 0:
        note = "即将开始下一轮"
    elif raw_state == "delayed":
        note = "已超过计划开始时间，可能在等待新日志或进程卡住"
    elif raw_state == "stopped":
        note = "训练进程未运行，看门狗会自动重启"
    else:
        note = ""
    err = status.get("error") or log.get("error")
    if err and raw_state != "running":
        note = f"上一轮异常：{err}"

    cur_metrics = current.get("metrics") or {}
    cur_gate = current.get("gate") or {}

    recent = []
    for row in history:
        r = _result_row(row)
        if r:
            recent.append(r)

    return {
        "alive": alive,
        "pid": pid,
        "state": raw_state,
        "state_label": STATE_LABELS.get(raw_state, "未知"),
        "phase": phase_name,
        "phase_label": phase_label,
        "cycle": cycle if cycle is not None else state.get("cycles"),
        "run_id": run_id,
        "snapshot": (last_row.get("snapshot") if raw_state != "running"
                     else (run_status.get("snapshot")
                           or status.get("snapshot"))),
        "interval_seconds": interval,
        "started_at": _iso(started_ts),
        "started_ts": started_ts,
        "finished_at": _iso(finished_ts),
        "finished_ts": finished_ts,
        "next_cycle_at": _iso(next_ts),
        "next_cycle_ts": next_ts,
        "next_in_seconds": round(next_in, 1),
        "elapsed_seconds": round(elapsed, 1),
        "last_seconds": last_seconds,
        "estimated_seconds": round(estimate, 1),
        "eta_seconds": round(eta, 1),
        "progress": round(progress, 3),
        "last_event": status.get("last_event") or log.get("last_event"),
        "note": note,
        "error": err,
        "last_result": last_row,
        "current": {
            "version": model_payload.get("version") or 2,
            "n_labels": model_payload.get("n_labels"),
            "experiment": current.get("experiment"),
            "snapshot": current.get("snapshot"),
            "promoted_at": current.get("promoted_at"),
            "top1": cur_metrics.get("top1"),
            "macro_top1": cur_metrics.get("macro_top1"),
            "precision_at_conf": cur_metrics.get("precision_at_conf"),
            "coverage_at_conf": cur_metrics.get("coverage_at_conf"),
            "certified": cur_gate.get("certified"),
            "eligible": cur_gate.get("eligible"),
        },
        "recent": recent,
        "best": {
            "macro": state.get("best_macro"),
            "certified": state.get("best_certified"),
        },
        "heartbeat_at": _iso(hb_ts),
        "heartbeat_age_seconds": round(hb_age, 1)
        if hb_age is not None else None,
        "source": "status_file" if status else "log",
        "server_time": _iso(now),
    }
