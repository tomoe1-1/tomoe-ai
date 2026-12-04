"""Authorized Chess/DraftDuel data-collection supervisor (safety first).

This replaces the old "if no chess for 3h, start it" behaviour. Nothing is
started unless the user has explicitly authorized a time window. The default
policy is disabled; use ``--authorize MINUTES`` for a one-shot window or put a
recurring schedule into ``models/auto_chess_policy.json``.

What it does while authorized:
  1. Waits until the local driver is idle (it never interrupts a game that is
     already running).
  2. Starts only one chess task at a time (Chess first by default).
  3. Watches the local driver log (oas_embedded/log) for final results and
     applies stop conditions:
     - Chess: top-4 count/rate, average rank, bad-rank streak, max games,
       task timeout, session time limit, authorization-window end.
     - DraftDuel: wins, win rate, loss streak, max games, task timeout.
  4. Stops the local driver subprocess when a condition fires, and moves to the
     next task only when the current task reached its game/goal limit.

The supervisor starts/stops the local chess_live_driver subprocess directly
(no OAS REST 22288, no dependence on the original OAS directory).

Usage:
    python tools/auto_chess.py --status
    python tools/auto_chess.py --authorize 120          # one-shot, 2 hours
    python tools/auto_chess.py --authorize 120 --tasks Chess
    python tools/auto_chess.py --disable
    python tools/auto_chess.py --once                   # one supervisor cycle
    python tools/auto_chess.py --interval 60

Safety:
    ``enabled`` defaults to false. A window alone is not enough; the policy
    must be enabled and either a recurring window must match or a one-shot
    authorization must still be valid.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any

OAS_BASE = "http://127.0.0.1:22288"     # legacy: 仅保留参数兼容，已不再使用
SCRIPT = "tomoe1"
TASKS = ("Chess", "DraftDuel")   # tasks with dedicated result parsers
WORKSPACE = Path(__file__).resolve().parents[1]
OAS_EMBEDDED = WORKSPACE / "oas_embedded"   # 固化的 OAS 副本（脱离原 OAS 目录）
_DRIVER_PY = WORKSPACE / "tools" / "chess_live_driver.py"
DRIVER_SCRIPT = _DRIVER_PY if _DRIVER_PY.is_file() else _DRIVER_PY.with_suffix(".pyc")
DRIVER_REGISTRY = WORKSPACE / "models" / "auto_chess_driver.json"
LOG_DIR = OAS_EMBEDDED / "log"   # driver 运行期 OAS logger 输出目录（对局结果日志）
PYTHON = sys.executable
# Driver runs on the embedded OAS Python (3.10, OAS-locked deps, torch-free);
# falls back to the supervisor interpreter if the embedded copy is absent.
_OAS_PYTHON = WORKSPACE / ".oas-python-313" / "Scripts" / "python.exe"
DRIVER_PYTHON = str(_OAS_PYTHON) if _OAS_PYTHON.exists() else sys.executable
# Windows: chess retrain children must never allocate a visible console.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
POLICY_FILE = WORKSPACE / "models" / "auto_chess_policy.json"
STATE_FILE = WORKSPACE / "models" / "auto_chess_state.json"
LOG_FILE = WORKSPACE / "models" / "auto_chess_log.txt"
DEFAULT_INTERVAL = 60
TRAIN_GAP_HOURS = 1
MAX_TAIL_BYTES = 4 * 1024 * 1024

DAYS = {
    "mon": 0, "monday": 0,
    "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5,
    "sun": 6, "sunday": 6,
}

DEFAULT_POLICY: dict[str, Any] = {
    "enabled": False,
    "script": SCRIPT,
    "task_order": ["Chess", "DraftDuel"],
    "windows": [],
    "one_shot_until": None,
    "one_shot_only": False,
    "authorization_started_at": None,
    "cooldown_minutes": 60,
    "train_gap_hours": TRAIN_GAP_HOURS,
    "limits": {
        "max_session_minutes": 180,
        "max_total_games": 20,
        "idle_minutes_before_start": 5,
        "restart_cooldown_seconds": 90,
        "stop_grace_minutes": 5,
    },
    "chess": {
        "enabled": True,
        "target_top4_count": 3,
        "target_top4_rate": 0.35,
        "min_games_for_rate": 8,
        "max_games": 12,
        "max_non_top4_streak": 3,
        "max_bottom_rank_streak": 2,
        "max_avg_rank": 5.5,
        "task_timeout_minutes": 45,
    },
    "draft": {
        "enabled": True,
        "target_wins": 5,
        "target_win_rate": 0.60,
        "min_win_rate": 0.0,
        "min_games_for_rate": 8,
        "max_games": 12,
        "max_loss_streak": 3,
        "task_timeout_minutes": 25,
    },
    # Fallback rules for any other OAS task used for data collection.
    # Per-task overrides may be added as "<TaskName>" sections.
    "generic": {
        "enabled": True,
        "max_runs": 6,
        "max_fail_streak": 3,
        "task_timeout_minutes": 30,
    },
}


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    try:
        print(line, flush=True)
    except Exception:
        # stdout pipe may be gone (launcher session ended); the file log
        # below is the durable record. Never die on a print.
        pass
    try:
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > 2 * 1024 * 1024:
            try:
                os.replace(LOG_FILE, LOG_FILE.with_suffix(".old.txt"))
            except OSError:
                pass
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def default_policy() -> dict:
    return copy.deepcopy(DEFAULT_POLICY)


def load_policy(path: Path = POLICY_FILE) -> dict:
    if not path.exists():
        policy = default_policy()
        save_json(path, policy)
        return policy
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("policy root must be an object")
        return _deep_merge(DEFAULT_POLICY, raw)
    except (OSError, ValueError, TypeError) as exc:
        log(f"policy read failed ({exc}); using safe defaults")
        return default_policy()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    last: Exception | None = None
    for attempt in range(4):
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError as exc:
            last = exc
            time.sleep(0.05 * (attempt + 1))
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    raise OSError(f"could not write {path}: {last}")


def load_state(path: Path = STATE_FILE) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, OSError, ValueError):
        return {}


def save_state(state: dict, path: Path = STATE_FILE) -> None:
    save_json(path, state)


def _parse_hhmm(value: str) -> dtime:
    try:
        hour, minute = str(value).strip().split(":", 1)
        return dtime(int(hour), int(minute))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid time {value!r}; expected HH:MM") from exc


def _day_matches(days: Any, weekday: int) -> bool:
    if days is None:
        return True
    if isinstance(days, str):
        days = [days]
    if not isinstance(days, (list, tuple, set)):
        return True
    if not days:
        return True
    for item in days:
        text = str(item).strip().lower()
        if text in ("daily", "everyday", "all", "*", "每天"):
            return True
        if text in DAYS and DAYS[text] == weekday:
            return True
        if text.isdigit() and int(text) % 7 == weekday:
            return True
    return False


def window_bounds(window: dict, now: datetime) -> tuple[datetime, datetime] | None:
    """Return (start, end) for the window containing ``now``, if any.

    An end time earlier than the start time means the window crosses midnight;
    the previous calendar day is checked as well.
    """
    try:
        start_t = _parse_hhmm(window.get("start", "00:00"))
        end_t = _parse_hhmm(window.get("end", "23:59"))
    except ValueError:
        return None
    for day_offset in (-1, 0):
        day = now.date() + timedelta(days=day_offset)
        if not _day_matches(window.get("days"), day.weekday()):
            continue
        start = datetime.combine(day, start_t)
        end = datetime.combine(day, end_t)
        if end <= start:
            end += timedelta(days=1)
        if start <= now <= end:
            return start, end
    return None


def active_window(policy: dict, now: datetime | None = None) -> dict | None:
    """Return the active authorization window, or None.

    ``one_shot_until`` is an explicit authorization that expires at a fixed
    time. Recurring ``windows`` are still supported for nightly collection.
    """
    now = now or datetime.now()
    if not policy.get("enabled"):
        return None
    until_raw = policy.get("one_shot_until")
    if until_raw:
        try:
            until = datetime.fromisoformat(str(until_raw))
            if now <= until:
                start_raw = policy.get("authorization_started_at")
                try:
                    start = datetime.fromisoformat(str(start_raw))
                except (TypeError, ValueError):
                    start = now
                return {
                    "kind": "one_shot",
                    "start": start,
                    "end": until,
                    "name": "一次性授权",
                }
            # An explicit one-shot authorization must not silently fall back
            # into a recurring window after it expires.
            if policy.get("one_shot_only"):
                return None
        except (TypeError, ValueError):
            pass
    for window in policy.get("windows") or []:
        if not isinstance(window, dict):
            continue
        bounds = window_bounds(window, now)
        if bounds:
            return {
                "kind": "recurring",
                "start": bounds[0],
                "end": bounds[1],
                "name": str(window.get("name") or "定期授权"),
            }
    return None


def _tail_text(path: Path, max_bytes: int = MAX_TAIL_BYTES) -> str:
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read()
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _recent_logs(log_dir: Path, now: datetime, days: int = 3) -> list[Path]:
    cutoff = now - timedelta(days=days)
    files = []
    try:
        # OAS 任务日志（Chess game ended / settlement 等）与 driver 进程
        # stdout 日志（DRIVER_DONE 等生命周期行）都会进入扫描范围。
        for pattern in ("*_tomoe*.txt", "driver_*.out.log"):
            for path in log_dir.glob(pattern):
                try:
                    if datetime.fromtimestamp(path.stat().st_mtime) >= cutoff:
                        files.append(path)
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _line_ts(line: str) -> datetime | None:
    if len(line) < 19 or not line[:4].isdigit():
        return None
    try:
        return datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _parse_driver_done(path: Path, line: str,
                       since: datetime | None = None) -> dict | None:
    """Parse a ``DRIVER_DONE reason=... stats={...}`` line from a driver log.

    Driver stdout lines carry no leading timestamp, so the log file mtime is
    used as the event time. The task name is recovered from the log file name
    ``driver_<Task>_<ts>.out.log`` (task names must not contain underscores).
    """
    match = re.match(r"^driver_(.+?)_\d{8}_\d{6}\.out\.log$", path.name)
    if not match:
        return None
    task = match.group(1)
    # Chess/DraftDuel 有专用解析分支（rank/win/loss），DRIVER_DONE 只服务
    # 通用 OAS 任务，避免 model 模式的 DONE 行污染 Chess/DraftDuel 统计。
    if task in ("Chess", "DraftDuel"):
        return None
    try:
        ts = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None
    if since is not None and ts < since:
        return None
    detail = re.search(r"DRIVER_DONE\s+reason=(\w+)\s+stats=(\{.*\})", line)
    if not detail:
        return None
    reason = detail.group(1)
    try:
        stats = json.loads(detail.group(2))
    except (ValueError, TypeError):
        stats = {"raw": detail.group(2)}
    return {
        "ts": ts,
        "task": task,
        "kind": "run",
        "value": 1,
        "reason": reason,
        "stats": stats,
        "key": f"{ts:%Y-%m-%d %H:%M:%S}|{task}|driver_done",
    }


def scan_results(log_dir: Path = LOG_DIR, since: datetime | None = None,
                 now: datetime | None = None) -> list[dict]:
    """Read final game results from OAS logs.

    Chess rank lines may contain mojibake around the Chinese characters, but
    the digits are intact; the regex intentionally does not require Chinese.
    """
    now = now or datetime.now()
    events: list[dict] = []
    for path in _recent_logs(log_dir, now):
        for line in _tail_text(path).splitlines():
            if "DRIVER_DONE" in line:
                done = _parse_driver_done(path, line, since)
                if done is not None:
                    events.append(done)
                continue
            ts = _line_ts(line)
            if ts is None or (since is not None and ts < since):
                continue
            if "Chess game ended" in line:
                match = re.search(r"Chess game ended:\s*[^\d]*(\d{1,2})", line)
                if match:
                    rank = int(match.group(1))
                    if 1 <= rank <= 8:
                        events.append({
                            "ts": ts,
                            "task": "Chess",
                            "kind": "rank",
                            "value": rank,
                            "key": f"{ts:%Y-%m-%d %H:%M:%S}|Chess|rank|{rank}",
                        })
            elif "DraftDuel victory settlement detected" in line:
                events.append({
                    "ts": ts,
                    "task": "DraftDuel",
                    "kind": "win",
                    "value": 1,
                    "key": f"{ts:%Y-%m-%d %H:%M:%S}|DraftDuel|win",
                })
            elif "DraftDuel defeat settlement detected" in line:
                events.append({
                    "ts": ts,
                    "task": "DraftDuel",
                    "kind": "loss",
                    "value": 0,
                    "key": f"{ts:%Y-%m-%d %H:%M:%S}|DraftDuel|loss",
                })
            else:
                # Generic OAS task lifecycle events (any task name).
                end_match = re.search(r"Scheduler: End task `([^`]+)`", line)
                if end_match:
                    events.append({
                        "ts": ts,
                        "task": end_match.group(1),
                        "kind": "run",
                        "value": 1,
                        "key": f"{ts:%Y-%m-%d %H:%M:%S}|{end_match.group(1)}|end",
                    })
                    continue
                fail_match = re.search(r"Task `([^`]+)` failed; retry", line)
                if fail_match:
                    events.append({
                        "ts": ts,
                        "task": fail_match.group(1),
                        "kind": "fail",
                        "value": 0,
                        "key": f"{ts:%Y-%m-%d %H:%M:%S}|{fail_match.group(1)}|fail",
                    })
    events.sort(key=lambda event: event["ts"])
    return events


def scheduler_state(log_dir: Path = LOG_DIR, now: datetime | None = None) -> dict:
    """本地 driver 状态：active_task 来自 driver 注册表进程存活检查。

    替代旧版"从 OAS 日志推断 Scheduler: Start/End task"：本地驱动没有 OAS
    scheduler，只有 chess_live_driver 子进程。last_event_at 取本地日志中最近
    一次对局/结算事件，用于开局前 idle 判断；无日志视为空闲（可开局）。
    """
    now = now or datetime.now()
    reg = _load_driver_registry()
    active_task: str | None = None
    if reg.get("task") and _driver_alive(reg):
        active_task = reg.get("task")
    last_ts = last_chess_ts(log_dir, now)
    return {"active_task": active_task, "last_event_at": last_ts}


def _task_config(policy: dict, task: str) -> dict:
    if task == "DraftDuel":
        return policy.get("draft", {})
    if task == "Chess":
        return policy.get("chess", {})
    # Any other task: per-task override, else the generic collector rules.
    override = policy.get(task)
    if isinstance(override, dict):
        return {**policy.get("generic", {}), **override}
    return policy.get("generic", {})


def _enabled_tasks(policy: dict) -> list[str]:
    order = policy.get("task_order") or list(TASKS)
    tasks = []
    for task in order:
        if _task_config(policy, task).get("enabled", True):
            tasks.append(task)
    return tasks


def _empty_stats() -> dict:
    return {
        "Chess": {
            "games": 0, "top4": 0, "ranks": [],
            "non_top4_streak": 0, "bottom_rank_streak": 0,
        },
        "DraftDuel": {
            "games": 0, "wins": 0, "losses": 0, "loss_streak": 0,
        },
    }


def new_session(policy: dict, now: datetime, window: dict) -> dict | None:
    tasks = _enabled_tasks(policy)
    if not tasks:
        return None
    return {
        "id": now.strftime("%Y%m%d-%H%M%S"),
        "status": "running",
        "started_at": now.isoformat(timespec="seconds"),
        "window_start": window["start"].isoformat(timespec="seconds"),
        "window_end": window["end"].isoformat(timespec="seconds"),
        "tasks": tasks,
        "task_index": 0,
        "current_task": None,
        "current_task_started_at": None,
        "completed_tasks": [],
        "stats": _empty_stats(),
        "seen_events": [],
        "last_result_at": None,
        "last_start_at": None,
        "stop_requested": None,
        "stop_reason": None,
        "stop_kind": None,
        "stopped_at": None,
        "start_errors": 0,
    }


def _iso_to_dt(value: Any, fallback: datetime | None = None) -> datetime | None:
    if not value:
        return fallback
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return fallback


def update_session_results(session: dict, events: list[dict]) -> int:
    """Apply new result events; return how many were new."""
    seen = set(session.get("seen_events") or [])
    new_count = 0
    stats = session.setdefault("stats", _empty_stats())
    for event in events:
        key = event["key"]
        if key in seen:
            continue
        seen.add(key)
        new_count += 1
        session.setdefault("seen_events", []).append(key)
        task = event["task"]
        if task == "Chess":
            chess = stats.setdefault("Chess", _empty_stats()["Chess"])
            rank = int(event["value"])
            chess["games"] = int(chess.get("games", 0)) + 1
            chess.setdefault("ranks", []).append(rank)
            if rank <= 4:
                chess["top4"] = int(chess.get("top4", 0)) + 1
            chess["non_top4_streak"] = (
                int(chess.get("non_top4_streak", 0)) + 1 if rank > 4 else 0
            )
            chess["bottom_rank_streak"] = (
                int(chess.get("bottom_rank_streak", 0)) + 1 if rank >= 7 else 0
            )
        elif task == "DraftDuel":
            draft = stats.setdefault("DraftDuel", _empty_stats()["DraftDuel"])
            draft["games"] = int(draft.get("games", 0)) + 1
            if event["kind"] == "win":
                draft["wins"] = int(draft.get("wins", 0)) + 1
                draft["loss_streak"] = 0
            else:
                draft["losses"] = int(draft.get("losses", 0)) + 1
                draft["loss_streak"] = int(draft.get("loss_streak", 0)) + 1
        else:
            # Generic task: count finished runs and failed retries.
            generic = stats.setdefault(
                task, {"runs": 0, "fails": 0, "fail_streak": 0})
            if event["kind"] == "run":
                generic["runs"] = int(generic.get("runs", 0)) + 1
                generic["fail_streak"] = 0
                # DRIVER_DONE 事件携带 reason/stats，落入聚合以便状态查看。
                if event.get("reason"):
                    generic["last_reason"] = event["reason"]
                if event.get("stats") is not None:
                    generic["last_stats"] = event["stats"]
            else:
                generic["fails"] = int(generic.get("fails", 0)) + 1
                generic["fail_streak"] = int(generic.get("fail_streak", 0)) + 1
        session["last_result_at"] = event["ts"].isoformat(timespec="seconds")
    # Keep the dedup list bounded; sessions are small.
    if len(session.get("seen_events") or []) > 5000:
        session["seen_events"] = session["seen_events"][-5000:]
    return new_count


def chess_stats(session: dict) -> dict:
    chess = session.get("stats", {}).get("Chess", {})
    games = int(chess.get("games", 0))
    top4 = int(chess.get("top4", 0))
    ranks = [int(x) for x in chess.get("ranks", [])]
    return {
        "games": games,
        "top4": top4,
        "top4_rate": (top4 / games) if games else 0.0,
        "avg_rank": (sum(ranks) / len(ranks)) if ranks else None,
        "non_top4_streak": int(chess.get("non_top4_streak", 0)),
        "bottom_rank_streak": int(chess.get("bottom_rank_streak", 0)),
    }


def draft_stats(session: dict) -> dict:
    draft = session.get("stats", {}).get("DraftDuel", {})
    games = int(draft.get("games", 0))
    wins = int(draft.get("wins", 0))
    return {
        "games": games,
        "wins": wins,
        "losses": int(draft.get("losses", 0)),
        "win_rate": (wins / games) if games else 0.0,
        "loss_streak": int(draft.get("loss_streak", 0)),
    }


def task_outcome(session: dict, policy: dict, task: str,
                 now: datetime | None = None) -> tuple[str, str] | None:
    """Return (reason, kind) when the current task should end.

    kind is ``success`` (goal reached), ``limit`` (max games/time), or
    ``safety`` (bad streak / timeout). Only success/limit allow moving to the
    next task; safety stops the whole session.
    """
    now = now or datetime.now()
    cfg = _task_config(policy, task)
    if task == "Chess":
        stats = chess_stats(session)
        games = stats["games"]
        if games >= int(cfg.get("max_games", 12)):
            return "chess_max_games", "limit"
        if int(stats["top4"]) >= int(cfg.get("target_top4_count", 3)):
            return "chess_top4_count", "success"
        min_rate = int(cfg.get("min_games_for_rate", 8))
        if games >= min_rate:
            if (stats["top4_rate"] >= float(cfg.get("target_top4_rate", 0.35))
                    and stats["avg_rank"] is not None
                    and stats["avg_rank"] <= float(cfg.get("max_avg_rank", 5.5))):
                return "chess_top4_rate", "success"
            if (stats["avg_rank"] is not None
                    and stats["avg_rank"] > float(cfg.get("max_avg_rank", 5.5))):
                return "chess_avg_rank", "safety"
        if stats["non_top4_streak"] >= int(cfg.get("max_non_top4_streak", 3)):
            return "chess_non_top4_streak", "safety"
        if stats["bottom_rank_streak"] >= int(cfg.get("max_bottom_rank_streak", 2)):
            return "chess_bottom_rank_streak", "safety"
        started = _iso_to_dt(session.get("current_task_started_at"))
        if started and (now - started).total_seconds() > \
                float(cfg.get("task_timeout_minutes", 45)) * 60:
            return "chess_task_timeout", "safety"
    elif task == "DraftDuel":
        stats = draft_stats(session)
        games = stats["games"]
        if games >= int(cfg.get("max_games", 12)):
            return "draft_max_games", "limit"
        if int(stats["wins"]) >= int(cfg.get("target_wins", 5)):
            return "draft_wins", "success"
        min_rate = int(cfg.get("min_games_for_rate", 8))
        if games >= min_rate and stats["win_rate"] >= float(cfg.get("target_win_rate", 0.60)):
            return "draft_win_rate", "success"
        floor = float(cfg.get("min_win_rate", 0.0) or 0.0)
        if floor > 0 and games >= min_rate and stats["win_rate"] < floor:
            return "draft_min_win_rate", "safety"
        if stats["loss_streak"] >= int(cfg.get("max_loss_streak", 3)):
            return "draft_loss_streak", "safety"
        started = _iso_to_dt(session.get("current_task_started_at"))
        if started and (now - started).total_seconds() > \
                float(cfg.get("task_timeout_minutes", 25)) * 60:
            return "draft_task_timeout", "safety"
    else:
        # Generic OAS task: bounded runs, fail streak, timeout.
        generic = (session.get("stats", {}).get(task)
                   or {"runs": 0, "fails": 0, "fail_streak": 0})
        runs = int(generic.get("runs", 0))
        if runs >= int(cfg.get("max_runs", 6)):
            return "generic_max_runs", "limit"
        if int(generic.get("fail_streak", 0)) >= int(cfg.get("max_fail_streak", 3)):
            return "generic_fail_streak", "safety"
        started = _iso_to_dt(session.get("current_task_started_at"))
        if started and (now - started).total_seconds() > \
                float(cfg.get("task_timeout_minutes", 30)) * 60:
            return "generic_task_timeout", "safety"
    return None


def session_outcome(session: dict, policy: dict, now: datetime,
                    window: dict | None) -> tuple[str, str, bool] | None:
    """Return (action, reason, urgent).

    action is ``stop`` or ``next_task``. Window/session deadlines are
    non-urgent: they request a stop and allow a grace period for the current
    game to finish. Game-specific safety conditions are urgent.
    """
    if not policy.get("enabled"):
        return "stop", "policy_disabled", True

    limits = policy.get("limits", {})

    # A pending stop is allowed to finish the current game. Honour it before
    # checking the authorization window, otherwise an expired window would
    # turn the grace period into an immediate mid-game stop.
    pending = session.get("stop_requested")
    if pending:
        requested_at = _iso_to_dt(pending.get("at"), now)
        grace = float(limits.get("stop_grace_minutes", 5)) * 60
        last_result = _iso_to_dt(session.get("last_result_at"))
        got_result = bool(last_result and requested_at and last_result > requested_at)
        if got_result or (requested_at and (now - requested_at).total_seconds() >= grace):
            return "stop", str(pending.get("reason") or "requested"), True
        return None

    if window is None:
        return "stop", "outside_authorization_window", False

    started = _iso_to_dt(session.get("started_at"), now)
    elapsed_min = (now - started).total_seconds() / 60 if started else 0
    max_session = float(limits.get("max_session_minutes", 180))
    if elapsed_min > max_session:
        return "stop", "max_session_minutes", False

    games = chess_stats(session)["games"] + draft_stats(session)["games"]
    for task, stat in (session.get("stats") or {}).items():
        if task not in ("Chess", "DraftDuel"):
            games += int((stat or {}).get("runs", 0))
    if games >= int(limits.get("max_total_games", 20)):
        return "stop", "max_total_games", True

    task = session.get("current_task")
    if task:
        outcome = task_outcome(session, policy, task, now)
        if outcome:
            reason, kind = outcome
            if kind in ("success", "limit"):
                return "next_task", reason, False
            return "stop", reason, True
    return None


def _load_driver_registry() -> dict:
    try:
        return json.loads(DRIVER_REGISTRY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_driver_registry(reg: dict) -> None:
    DRIVER_REGISTRY.write_text(
        json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def _driver_alive(reg: dict) -> bool:
    """registry 中记录的 driver 进程是否仍在运行。"""
    pid = reg.get("pid")
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start_task(task: str, base: str = OAS_BASE, script: str = SCRIPT) -> bool:
    """本地启动 chess_live_driver 子进程（不再调用 OAS REST 22288）。"""
    reg = _load_driver_registry()
    if _driver_alive(reg):
        log(f"driver already running (pid={reg.get('pid')}, "
            f"task={reg.get('task')}); not starting a second instance")
        return True
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stdout_log = LOG_DIR / f"driver_{task}_{stamp}.out.log"
    try:
        proc = subprocess.Popen(
            [str(DRIVER_PYTHON), str(DRIVER_SCRIPT), "--task", task,
             "--config", "tomoe1", "--oas", str(OAS_EMBEDDED)],
            stdout=open(stdout_log, "ab", buffering=0),
            stderr=subprocess.STDOUT,
            creationflags=_NO_WINDOW,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"start driver {task} failed: {exc}")
        return False
    _save_driver_registry({
        "task": task,
        "pid": proc.pid,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "out_log": str(stdout_log),
    })
    # 给 driver 几秒完成初始化（chdir/import/设备连接）；若立即退出视为启动失败。
    time.sleep(5.0)
    if proc.poll() is not None:
        log(f"driver {task} exited early (rc={proc.returncode}); "
            f"see {stdout_log}")
        _save_driver_registry({})
        return False
    log(f"driver started for {task} (pid={proc.pid}, log={stdout_log})")
    return True


def stop_script(base: str = OAS_BASE, script: str = SCRIPT) -> bool:
    """停止本地 driver 子进程（不再调用 OAS REST 22288）。"""
    reg = _load_driver_registry()
    pid = reg.get("pid")
    if not pid:
        log("no driver registered; nothing to stop")
        return True
    if not _driver_alive(reg):
        log(f"driver pid={pid} not running; clearing registry")
        _save_driver_registry({})
        return True
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True, timeout=20, creationflags=_NO_WINDOW)
    except Exception as exc:  # noqa: BLE001
        log(f"stop driver pid={pid} failed: {exc}")
        return False
    _save_driver_registry({})
    log(f"driver stopped (pid={pid}, task={reg.get('task')})")
    return True


def _http(method: str, path: str, base: str = OAS_BASE,
          timeout: int = 30) -> str:
    """legacy: 旧版 OAS REST 调用，保留仅为兼容外部引用，当前无人调用。"""
    req = urllib.request.Request(base + path, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def last_chess_ts(log_dir: Path = LOG_DIR, now: datetime | None = None) -> datetime | None:
    now = now or datetime.now()
    latest = None
    for path in _recent_logs(log_dir, now):
        for line in _tail_text(path).splitlines():
            if not any(token in line for token in (
                    "Chess game ended", "DraftDuel victory settlement",
                    "DraftDuel defeat settlement", "PAGE_CHESS", "DRAFT_DUEL")):
                continue
            ts = _line_ts(line)
            if ts and (latest is None or ts > latest):
                latest = ts
    return latest


def train_chess(log_dir: Path = LOG_DIR) -> bool:
    """Retrain the existing chess specialist from all logs."""
    try:
        proc = subprocess.run(
            [PYTHON, "-B", "-u", str(WORKSPACE / "tools" / "train_chess_specialist.py"),
             str(log_dir)],
            capture_output=True, text=True, timeout=600,
            encoding="utf-8", errors="replace",
            creationflags=_NO_WINDOW,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"chess retrain exception: {exc}")
        return False
    for line in (proc.stdout or "").strip().splitlines()[-4:]:
        log(f"chess-train: {line}")
    if proc.returncode != 0:
        for line in (proc.stderr or "").strip().splitlines()[-3:]:
            log(f"chess-train ERR: {line}")
        return False
    return True


def train_brain() -> bool:
    """Retrain the board-aware brain (value + policy heads)."""
    try:
        proc = subprocess.run(
            [PYTHON, "-B", "-u", str(WORKSPACE / "tools" / "chess_brain.py")],
            capture_output=True, text=True, timeout=600,
            encoding="utf-8", errors="replace", cwd=str(WORKSPACE),
            creationflags=_NO_WINDOW,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"brain retrain exception: {exc}")
        return False
    for line in (proc.stdout or "").strip().splitlines()[-4:]:
        log(f"brain: {line}")
    if proc.returncode != 0:
        for line in (proc.stderr or "").strip().splitlines()[-3:]:
            log(f"brain ERR: {line}")
        return False
    return True


def _start_next_task(session: dict, policy: dict, now: datetime,
                     dry_run: bool = False) -> bool:
    tasks = session.get("tasks") or []
    index = int(session.get("task_index", 0))
    if index >= len(tasks):
        return False
    task = tasks[index]
    session["current_task"] = task
    session["current_task_started_at"] = now.isoformat(timespec="seconds")
    session["last_start_at"] = now.isoformat(timespec="seconds")
    if dry_run:
        log(f"[dry-run] would start {task}")
        return True
    if start_task(task):
        session["start_errors"] = 0
        return True
    session["start_errors"] = int(session.get("start_errors", 0)) + 1
    return False


def _finish_task(session: dict, reason: str) -> None:
    task = session.get("current_task")
    if task and task not in session.setdefault("completed_tasks", []):
        session["completed_tasks"].append(task)
    session["task_index"] = int(session.get("task_index", 0)) + 1
    session["current_task"] = None
    session["current_task_started_at"] = None
    session["last_task_end_reason"] = reason


def _mark_stopped(session: dict, reason: str, kind: str,
                  now: datetime) -> None:
    session["status"] = "stopped" if kind != "success" else "completed"
    session["stop_reason"] = reason
    session["stop_kind"] = kind
    session["stopped_at"] = now.isoformat(timespec="seconds")
    session["current_task"] = None
    session["current_task_started_at"] = None


def _maybe_train(state: dict, policy: dict, now: datetime,
                 force: bool = False) -> None:
    last = _iso_to_dt(state.get("last_train_ts"))
    gap_hours = float(policy.get("train_gap_hours", TRAIN_GAP_HOURS))
    if not force and last and (now - last).total_seconds() < gap_hours * 3600:
        return
    latest = last_chess_ts()
    if latest is None:
        return
    if last and latest <= last and not force:
        return
    if train_chess():
        state["last_train_ts"] = now.isoformat(timespec="seconds")
        log("chess specialist retrained")
    if train_brain():
        state["last_brain_train_ts"] = now.isoformat(timespec="seconds")
        log("chess brain retrained")


def run_cycle(policy_path: Path = POLICY_FILE, state_path: Path = STATE_FILE,
              log_dir: Path = LOG_DIR, base: str = OAS_BASE,
              dry_run: bool = False, train: bool = True,
              now: datetime | None = None) -> dict:
    """Run one supervisor cycle and return the state."""
    now = now or datetime.now()
    policy = load_policy(policy_path)
    state = load_state(state_path)
    state["last_cycle_at"] = now.isoformat(timespec="seconds")
    window = active_window(policy, now)
    session = state.get("session")
    script = str(policy.get("script") or SCRIPT)

    if not policy.get("enabled") and session and session.get("status") == "running":
        _mark_stopped(session, "policy_disabled", "safety", now)
        if not dry_run:
            stop_script(base=base, script=script)
        state["cooldown_until"] = (
            now + timedelta(minutes=float(policy.get("cooldown_minutes", 60)))
        ).isoformat(timespec="seconds")

    if session and session.get("status") == "running":
        since = _iso_to_dt(session.get("started_at"), now)
        events = scan_results(log_dir, since=since, now=now)
        new_count = update_session_results(session, events)
        if new_count:
            summary = {t: s for t, s in (session.get("stats") or {}).items()
                       if any(int(v or 0) for v in s.values()
                              if isinstance(v, (int, float)))}
            log(f"new results: {new_count}; {summary}")

        outcome = session_outcome(session, policy, now, window)
        if outcome:
            action, reason, urgent = outcome
            pending = session.get("stop_requested")
            if action == "stop":
                if not urgent and not pending:
                    session["stop_requested"] = {
                        "reason": reason,
                        "at": now.isoformat(timespec="seconds"),
                    }
                    log(f"stop requested: {reason} (finishing current game)")
                else:
                    _mark_stopped(session, reason, "safety" if urgent else "limit", now)
                    if not dry_run:
                        stop_script(base=base, script=script)
                    state["cooldown_until"] = (
                        now + timedelta(minutes=float(policy.get("cooldown_minutes", 60)))
                    ).isoformat(timespec="seconds")
                    log(f"session stopped: {reason}")
                    if train:
                        _maybe_train(state, policy, now)
            elif action == "next_task":
                _finish_task(session, reason)
                tasks = session.get("tasks") or []
                if int(session.get("task_index", 0)) >= len(tasks):
                    _mark_stopped(session, reason, "success", now)
                    if not dry_run:
                        stop_script(base=base, script=script)
                    state["cooldown_until"] = (
                        now + timedelta(minutes=float(policy.get("cooldown_minutes", 60)))
                    ).isoformat(timespec="seconds")
                    log(f"session completed: {reason}")
                    if train:
                        _maybe_train(state, policy, now)
                else:
                    if not dry_run:
                        stop_script(base=base, script=script)
                    _start_next_task(session, policy, now, dry_run=dry_run)
                    log(f"task complete ({reason}); next={session.get('current_task')}")
        else:
            # While a stop is pending, never start another game: wait for the
            # current result or the grace deadline enforced by session_outcome.
            if session.get("stop_requested"):
                log(f"stop pending ({session['stop_requested'].get('reason')}); "
                    "waiting for current game/grace")
                save_state(state, state_path)
                return state
            # Keep the current task running if OAS is idle and it is not
            # finished. Never restart while another OAS task is active.
            sched = scheduler_state(log_dir, now)
            active = sched.get("active_task")
            current = session.get("current_task")
            if current and not active:
                last_start = _iso_to_dt(session.get("last_start_at"), now)
                cooldown = float(policy.get("limits", {}).get(
                    "restart_cooldown_seconds", 90))
                if not last_start or (now - last_start).total_seconds() >= cooldown:
                    log(f"driver idle; restarting {current} (not finished)")
                    if not _start_next_task(session, policy, now, dry_run=dry_run):
                        if int(session.get("start_errors", 0)) >= 2:
                            _mark_stopped(session, "start_failed", "safety", now)
                            if not dry_run:
                                stop_script(base=base, script=script)
                            log("session stopped: repeated start failures")
            elif active and active != current:
                log(f"driver busy with {active}; waiting")
        save_state(state, state_path)
        return state

    # No running session: only start inside an authorized window, after
    # cooldown, and when OAS is idle.
    if window is None:
        if train:
            _maybe_train(state, policy, now)
        save_state(state, state_path)
        return state

    cooldown = _iso_to_dt(state.get("cooldown_until"))
    if cooldown and now < cooldown:
        log(f"in cooldown until {cooldown:%Y-%m-%d %H:%M:%S}")
        save_state(state, state_path)
        return state

    sched = scheduler_state(log_dir, now)
    active = sched.get("active_task")
    if active:
        log(f"driver busy with {active}; not starting")
        save_state(state, state_path)
        return state

    idle_min = float(policy.get("limits", {}).get("idle_minutes_before_start", 5))
    last_event = sched.get("last_event_at")
    if last_event and (now - last_event).total_seconds() < idle_min * 60:
        log(f"waiting for driver idle ({idle_min:.0f}m)")
        save_state(state, state_path)
        return state

    session = new_session(policy, now, window)
    if session is None:
        log("no enabled chess tasks in policy")
        save_state(state, state_path)
        return state
    state["session"] = session
    if _start_next_task(session, policy, now, dry_run=dry_run):
        log(f"session {session['id']} started with {session['current_task']}")
    else:
        log("could not start first chess task")
        if int(session.get("start_errors", 0)) >= 2:
            _mark_stopped(session, "start_failed", "safety", now)
    save_state(state, state_path)
    return state


def _print_status(policy_path: Path, state_path: Path,
                  now: datetime | None = None) -> None:
    now = now or datetime.now()
    policy = load_policy(policy_path)
    state = load_state(state_path)
    window = active_window(policy, now)
    print(f"policy: {policy_path}")
    print(f"enabled: {bool(policy.get('enabled'))}")
    print(f"script: {policy.get('script')}")
    print(f"tasks: {_enabled_tasks(policy)}")
    print(f"now: {now:%Y-%m-%d %H:%M:%S}")
    if window:
        print(f"authorized window: {window['name']} "
              f"{window['start']:%Y-%m-%d %H:%M} -> {window['end']:%Y-%m-%d %H:%M}")
    else:
        print("authorized window: none")
    cooldown = _iso_to_dt(state.get("cooldown_until"))
    if cooldown and now < cooldown:
        print(f"cooldown until: {cooldown:%Y-%m-%d %H:%M:%S}")
    session = state.get("session")
    if session:
        print(f"session: {session.get('id')} status={session.get('status')} "
              f"task={session.get('current_task')} stop={session.get('stop_reason')}")
        print(f"  chess: {chess_stats(session)}")
        print(f"  draft: {draft_stats(session)}")
        for task, stat in (session.get("stats") or {}).items():
            if task not in ("Chess", "DraftDuel"):
                print(f"  {task}: {stat}")
    else:
        print("session: none")
    print(f"last train: {state.get('last_train_ts')}")
    print(f"last brain train: {state.get('last_brain_train_ts')}")


def _authorize(policy_path: Path, state_path: Path, minutes: int,
               tasks: str | None, now: datetime | None = None) -> None:
    now = now or datetime.now()
    if minutes <= 0:
        raise SystemExit("--authorize must be a positive number of minutes")
    policy = load_policy(policy_path)
    policy["enabled"] = True
    policy["one_shot_only"] = True
    policy["authorization_started_at"] = now.isoformat(timespec="seconds")
    policy["one_shot_until"] = (
        now + timedelta(minutes=minutes)
    ).isoformat(timespec="seconds")
    if tasks:
        wanted = [part.strip() for part in tasks.split(",") if part.strip()]
        # Any OAS task name is accepted; OAS itself rejects unknown tasks at
        # sync time (start_task logs and refuses). Chess/DraftDuel keep their
        # dedicated result parsers; everything else uses generic rules.
        policy["task_order"] = wanted
    save_json(policy_path, policy)
    state = load_state(state_path)
    session = state.get("session")
    if not session or session.get("status") != "running":
        state["session"] = None
        state["cooldown_until"] = None
    save_state(state, state_path)
    print(f"authorized until {policy['one_shot_until']} for {policy['task_order']}")
    print("stop conditions:")
    print(json.dumps({
        "chess": policy.get("chess"),
        "draft": policy.get("draft"),
        "limits": policy.get("limits"),
    }, ensure_ascii=False, indent=2))


def _disable(policy_path: Path, state_path: Path,
             base: str = OAS_BASE, now: datetime | None = None) -> None:
    now = now or datetime.now()
    policy = load_policy(policy_path)
    policy["enabled"] = False
    policy["one_shot_until"] = None
    policy["one_shot_only"] = False
    save_json(policy_path, policy)
    state = load_state(state_path)
    session = state.get("session")
    if session and session.get("status") == "running":
        _mark_stopped(session, "user_disabled", "safety", now)
        state["cooldown_until"] = None
        save_state(state, state_path)
        stop_script(base=base, script=str(policy.get("script") or SCRIPT))
        print("disabled; active session stopped")
    else:
        save_state(state, state_path)
        print("disabled; no active session")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL,
                        help=f"seconds between checks (default {DEFAULT_INTERVAL})")
    parser.add_argument("--once", action="store_true", help="run one cycle and exit")
    parser.add_argument("--status", action="store_true", help="show policy/session status")
    parser.add_argument("--authorize", type=int, metavar="MINUTES",
                        help="enable a one-shot authorized window for N minutes")
    parser.add_argument("--tasks", help="comma-separated tasks for --authorize")
    parser.add_argument("--disable", action="store_true", help="disable and stop")
    parser.add_argument("--dry-run", action="store_true", help="log actions without starting/stopping OAS")
    parser.add_argument("--no-train", action="store_true", help="do not retrain the specialist")
    parser.add_argument("--policy", type=Path, default=POLICY_FILE)
    parser.add_argument("--state", type=Path, default=STATE_FILE)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--base", default=OAS_BASE)
    args = parser.parse_args(argv)

    try:
        if args.status:
            _print_status(args.policy, args.state)
            return 0
        if args.authorize is not None:
            _authorize(args.policy, args.state, args.authorize, args.tasks)
            return 0
        if args.disable:
            _disable(args.policy, args.state, base=args.base)
            return 0

        # Make the policy explicit on first run.
        load_policy(args.policy)
        if args.once:
            run_cycle(args.policy, args.state, args.log_dir, args.base,
                      dry_run=args.dry_run, train=not args.no_train)
            return 0

        policy = load_policy(args.policy)
        log(f"auto_chess supervisor started (interval={args.interval}s, "
            f"enabled={bool(policy.get('enabled'))}, tasks={_enabled_tasks(policy)})")
        print("no start without an authorized window; use --authorize MINUTES")
        while True:
            try:
                run_cycle(args.policy, args.state, args.log_dir, args.base,
                          dry_run=args.dry_run, train=not args.no_train)
            except Exception as exc:  # noqa: BLE001
                log(f"loop error: {exc}")
            time.sleep(max(10, args.interval))
    except KeyboardInterrupt:
        return 0
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        log(f"fatal: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
