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
E2E_MODEL_DIR = MODEL_DIR / "e2e_policy"
E2E_STATUS_FILE = E2E_MODEL_DIR / "flywheel_status.json"
E2E_STATE_FILE = E2E_MODEL_DIR / "flywheel_state.json"
E2E_HISTORY_FILE = E2E_MODEL_DIR / "flywheel_history.jsonl"
E2E_REGISTRY_FILE = E2E_MODEL_DIR / "registry.json"
E2E_TRIGGER_FILE = E2E_MODEL_DIR / "TRIGGER"
E2E_TRAJ_DIR = WORKSPACE / "data" / "e2e_trajectories"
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
    for attempt in range(3):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return data
        except PermissionError:
            if attempt < 2:
                time.sleep(0.02)
                continue
            return default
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


def _e2e_pid_ok(pid) -> bool:
    try:
        import psutil
        proc = psutil.Process(int(pid))
        name = (proc.name() or "").lower()
        cmd = " ".join(proc.cmdline() or []).lower()
        return bool(proc.is_running()) and name.startswith("python") and "e2e_policy.flywheel" in cmd
    except Exception:
        return False


def _find_e2e_pid(status: dict):
    pid = status.get("pid")
    if pid and _e2e_pid_ok(pid):
        return int(pid)
    try:
        import psutil
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmd = " ".join(proc.info.get("cmdline") or []).lower()
            except Exception:
                continue
            if name.startswith("python") and "e2e_policy.flywheel" in cmd:
                return int(proc.info["pid"])
    except Exception:
        pass
    return None


def _e2e_history(limit: int = 12) -> list:
    rows = []
    for raw in _tail(E2E_HISTORY_FILE, max(limit * 4, 80)):
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("cycle") is not None:
            rows.append(row)
    return rows[-limit:]


def _quick_e2e_inventory() -> dict:
    """Fast filesystem scan of `data/e2e_trajectories` (counts steps without reading JPEGs)."""
    by_task: dict[str, dict] = {}
    total_eps = 0
    total_steps = 0
    live_steps = 0
    if not E2E_TRAJ_DIR.is_dir():
        return {"total_episodes": 0, "total_steps": 0, "live_steps": 0, "tasks_count": 0, "by_task": {}}
    try:
        for tdir in sorted(E2E_TRAJ_DIR.iterdir()):
            if not tdir.is_dir():
                continue
            tname = tdir.name
            t_eps = 0
            t_steps = 0
            t_live = 0
            for ep in tdir.iterdir():
                sf = ep / "steps.jsonl"
                if not sf.is_file():
                    continue
                try:
                    n = sum(1 for ln in sf.open("r", encoding="utf-8", errors="ignore") if ln.strip())
                except OSError:
                    continue
                if n <= 0:
                    continue
                t_eps += 1
                t_steps += n
                if not ep.name.startswith(("bootstrap", "vlm_")):
                    t_live += n
            if t_eps > 0:
                by_task[tname] = {"episodes": t_eps, "steps": t_steps, "live_steps": t_live}
                total_eps += t_eps
                total_steps += t_steps
                live_steps += t_live
    except OSError:
        pass
    return {
        "total_episodes": total_eps,
        "total_steps": total_steps,
        "live_steps": live_steps,
        "tasks_count": len(by_task),
        "by_task": by_task,
    }


def build_e2e_status() -> dict:
    """Read-only live view of the End-to-End Visual + Liquid-CfC training flywheel."""
    now = time.time()
    status = _load(E2E_STATUS_FILE, {}) or {}
    state = _load(E2E_STATE_FILE, {}) or {}
    reg = _load(E2E_REGISTRY_FILE, {}) or {}
    history = _e2e_history(12)

    pid = _find_e2e_pid(status)
    hb_ts = _num_ts(status.get("heartbeat_ts"), _num_ts(status.get("heartbeat_at")))
    hb_age = now - hb_ts if hb_ts else None
    alive = bool(pid) or (hb_age is not None and hb_age <= HEARTBEAT_STALE)

    raw_state = status.get("state") or ("waiting" if alive else "stopped")
    if not alive:
        raw_state = "stopped"

    interval = status.get("interval") or 1800
    try:
        interval = max(60, int(interval))
    except (TypeError, ValueError):
        interval = 1800

    cycle = status.get("cycle")
    if cycle is None:
        cycle = state.get("cycles") or (history[-1].get("cycle") if history else 0)

    started_ts = _num_ts(status.get("started_ts"), _num_ts(status.get("started_at")))
    finished_ts = _num_ts(status.get("finished_ts"), _num_ts(status.get("finished_at")))
    next_ts = _num_ts(status.get("next_cycle_ts"), _num_ts(status.get("next_cycle_at")))
    if raw_state == "waiting" and not next_ts:
        next_ts = (finished_ts or now) + interval
    next_in = max(0.0, next_ts - now) if next_ts else 0.0
    if raw_state == "waiting" and next_ts and now > next_ts + DELAY_GRACE:
        raw_state = "delayed"

    elapsed = max(0.0, now - started_ts) if (raw_state == "running" and started_ts) else 0.0
    last_row = _result_row(history[-1]) if history else _result_row(status.get("last_result") or {})
    last_seconds = status.get("last_seconds") or last_row.get("seconds")

    if raw_state == "running":
        progress = float(status.get("progress") or 0.1)
    elif raw_state == "waiting":
        progress = 0.0 if not next_ts else min(1.0, max(0.0, 1.0 - next_in / interval))
    elif raw_state == "delayed":
        progress = 1.0
    else:
        progress = 0.0

    inv = status.get("inventory") if (alive and isinstance(status.get("inventory"), dict) and status["inventory"]) else _quick_e2e_inventory()
    models_map = reg.get("models") if isinstance(reg.get("models"), dict) else {}
    promoted_by_task = reg.get("promoted_by_task") if isinstance(reg.get("promoted_by_task"), dict) else {}

    primary_model = models_map.get("multi") or (next(iter(models_map.values())) if models_map else {})
    pm_val = primary_model.get("val_metrics") or {}
    pm_bench = primary_model.get("benchmark") or {}

    by_task = inv.get("by_task") or {}
    dd_steps = (by_task.get("DraftDuel") or {}).get("steps", 0)
    wq_steps = (by_task.get("WantedQuests") or {}).get("steps", 0)
    ku_steps = (by_task.get("KekkaiUtilize") or {}).get("steps", 0)

    snapshot = status.get("snapshot") or f"E2E视觉CfC · {inv.get('tasks_count', 0)}任务 · {inv.get('total_steps', 0)}步"
    phase_name = status.get("phase") or raw_state
    phase_label = status.get("phase_label") or PHASE_LABELS.get(phase_name, STATE_LABELS.get(raw_state, "未知"))

    custom_note = status.get("note") or ""
    if raw_state == "running" and custom_note:
        note = custom_note
    elif status.get("error") and raw_state != "running":
        note = f"上一轮异常：{status.get('error')}"
    else:
        hit60 = pm_val.get("coord_hit_60px")
        med_err = pm_val.get("median_px_err")
        lat_ms = pm_bench.get("latency_ms_per_step")
        vram_mb = pm_bench.get("peak_vram_mb")
        parts = ["端到端视觉+CfC像素坐标飞轮"]
        if lat_ms is not None and vram_mb is not None:
            parts.append(f"{lat_ms}ms/步 · {vram_mb}MB显存")
        if hit60 is not None:
            err_s = f" (中位{med_err}px)" if med_err is not None else ""
            parts.append(f"60px命中 {hit60*100:.1f}%{err_s}")
        parts.append(f"难任务样本: 蹭卡{ku_steps}/悬赏{wq_steps}/协同{dd_steps}")
        if not alive:
            parts.append("飞轮进程未运行")
        elif status.get("last_event") == "skip":
            parts.append("本轮无新轨迹已跳过")
        note = " | ".join(parts)

    recent = [_result_row(r) for r in history if _result_row(r)]
    promoted_ratio = round(len(promoted_by_task) / max(1, len(models_map)), 4) if models_map else 0.0

    return {
        "ok": True,
        "engine": "e2e_visual_cfc",
        "alive": alive,
        "pid": pid,
        "state": raw_state,
        "state_label": STATE_LABELS.get(raw_state, "未知"),
        "phase": phase_name,
        "phase_label": phase_label,
        "cycle": cycle,
        "run_id": f"e2e-cycle-{int(cycle or 0):04d}",
        "snapshot": snapshot,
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
        "estimated_seconds": round(float(last_seconds or 120.0), 1),
        "eta_seconds": round(max(0.0, float(last_seconds or 120.0) - elapsed), 1) if raw_state == "running" else 0.0,
        "progress": round(progress, 3),
        "last_event": status.get("last_event"),
        "note": note,
        "error": status.get("error"),
        "last_result": last_row,
        "current": {
            "version": "E2E-1",
            "n_labels": 6,
            "experiment": "e2e_visual_cfc",
            "snapshot": snapshot,
            "promoted_at": primary_model.get("updated_at"),
            "top1": pm_val.get("action_acc"),
            "macro_top1": pm_val.get("coord_hit_60px"),
            "precision_at_conf": pm_val.get("coord_hit_40px"),
            "coverage_at_conf": promoted_ratio,
            "median_px_err": pm_val.get("median_px_err"),
            "latency_ms": pm_bench.get("latency_ms_per_step"),
            "peak_vram_mb": pm_bench.get("peak_vram_mb"),
            "certified": bool(promoted_by_task),
            "eligible": bool(promoted_by_task),
        },
        "recent": recent,
        "best": {
            "macro": pm_val.get("coord_hit_60px"),
            "certified": len(promoted_by_task),
        },
        "heartbeat_at": _iso(hb_ts),
        "heartbeat_age_seconds": round(hb_age, 1) if hb_age is not None else None,
        "source": "e2e_flywheel",
        "server_time": _iso(now),
        "inventory": inv,
        "models": models_map,
        "promoted_by_task": promoted_by_task,
        "live_shadow": _cached_live_shadow(),
    }


_SHADOW_CACHE: dict = {"ts": 0.0, "data": None}


def _cached_live_shadow(ttl_s: float = 60.0) -> dict:
    """On-policy shadow accuracy (current ckpt with 24h fallback, cached 60s)."""
    now = time.time()
    if _SHADOW_CACHE["data"] is not None and now - _SHADOW_CACHE["ts"] < ttl_s:
        return _SHADOW_CACHE["data"]
    try:
        from e2e_policy.shadow import aggregate_shadow_for_gate

        data = aggregate_shadow_for_gate(
            root=E2E_TRAJ_DIR,
            registry_path=E2E_REGISTRY_FILE,
            ckpt_since_hours=72.0,
            fallback_since_hours=24.0,
            min_shadow_steps=60,
        )
    except Exception as exc:
        data = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    _SHADOW_CACHE.update(ts=now, data=data)
    return data


def _build_legacy_status() -> dict:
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


def build_status() -> dict:
    """Return live flywheel status for the console Auto-Learning panel.

    Prefers the new End-to-End Visual + Liquid-CfC flywheel whenever its
    status/registry exists (and legacy autotrain is not active), while still
    embedding `legacy_cfc` and `e2e` sub-objects for full observability.
    """
    import os

    view = os.environ.get("TOMOE_FLYWHEEL_VIEW", "auto").strip().lower()
    legacy = _build_legacy_status()
    has_e2e = E2E_STATUS_FILE.is_file() or E2E_REGISTRY_FILE.is_file()
    e2e = build_e2e_status() if has_e2e else None

    if view == "legacy" or e2e is None:
        if e2e is not None:
            legacy["e2e"] = e2e
        return legacy

    if view == "e2e" or e2e.get("alive") or not legacy.get("alive"):
        out = dict(e2e)
        out["legacy_cfc"] = {
            "alive": legacy.get("alive"),
            "cycle": legacy.get("cycle"),
            "state": legacy.get("state"),
            "note": legacy.get("note"),
        }
        return out

    legacy["e2e"] = e2e
    return legacy
