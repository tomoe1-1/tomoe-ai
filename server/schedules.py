# -*- coding: utf-8 -*-
"""Tomoe-ai native schedules / flows engine (De-OAS night-18; not OAS scheduler).

Stub → real: peek_due still lists matches; dispatch/force_once actually spawn
tools/native_run_worker.py (standalone NativePlayLoop.short_run).

Safety:
- Global schedules.json enabled defaults false — tick() no-ops unless enabled.
- force_once / dry_run prove dispatch without flipping the master switch.
- Combat flows honor stop_on_battle via native short_run (TOMOE_STOP_ON_BATTLE=1).
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
import re

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_PATH = Path(__file__).resolve().parent / "schedules.json"
_lock = threading.RLock()

# Last dispatch audit (in-memory; also written under evidence when requested)
_LAST: dict = {}


def _load(path: Path | None = None) -> dict:
    p = Path(path or DEFAULT_PATH)
    if not p.is_file():
        return {"version": 1, "flows": [], "timers": [], "enabled": False}
    return json.loads(p.read_text(encoding="utf-8"))


def _save(data: dict, path: Path | None = None) -> None:
    p = Path(path or DEFAULT_PATH)
    tmp = p.with_suffix(".tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(p)


def _native_python() -> Path:
    for cand in (
        WORKSPACE / "runtime" / "python" / "python.exe",
        WORKSPACE / ".stackvenv-313" / "Scripts" / "python.exe",
        WORKSPACE / ".playvenv" / "Scripts" / "python.exe",
        WORKSPACE / ".stackvenv" / "Scripts" / "python.exe",
    ):
        if cand.is_file():
            return cand
    import sys
    return Path(sys.executable)


def list_schedules(path: Path | None = None) -> dict:
    with _lock:
        data = _load(path)
        data.setdefault("dynamic_next_runs", {})
        data["path"] = str(Path(path or DEFAULT_PATH))
        data["engine"] = "tomoe-ai-native-dispatch"
        data["oas_scheduler"] = False
        data["dispatch"] = True
        data["force_once"] = True
        data["last"] = dict(_LAST) if _LAST else None
        return data


def _parse_hms_seconds(raw) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        sec = int(round(float(raw)))
        return sec if sec > 0 else None
    text = str(raw).strip()
    m = re.search(r"(\d{1,3})\s*[:：]\s*([0-5]?\d)\s*[:：]\s*([0-5]?\d)", text)
    if not m:
        return None
    sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return sec if sec > 0 else None


def _fmt_hms(seconds: int) -> str:
    sec = max(0, int(seconds))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def record_dynamic_next_run(
    profile: str,
    task: str,
    *,
    next_run: str,
    remaining_seconds: int | None = None,
    remaining_text: str | None = None,
    source: str | None = None,
    run_id: str | None = None,
    extra: dict | None = None,
    path: Path | None = None,
) -> dict:
    """持久化任务运行后实测得到的动态下次执行时间（如结界挂卡按卡剩余时长、结界蹭卡按6小时倒计时）。"""
    prof = str(profile or "tomoe1").strip() or "tomoe1"
    tid = str(task or "").strip()
    if not tid or not next_run:
        raise ValueError("task and next_run required")
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    entry = {
        "profile": prof,
        "task": tid,
        "next_run": str(next_run),
        "remaining_seconds": int(remaining_seconds) if remaining_seconds is not None else None,
        "remaining_text": str(remaining_text) if remaining_text else (
            _fmt_hms(int(remaining_seconds)) if remaining_seconds else None
        ),
        "source": str(source or "runtime"),
        "run_id": str(run_id) if run_id else None,
        "updated": now_iso,
    }
    if isinstance(extra, dict):
        for k, v in extra.items():
            if v is not None:
                entry[k] = v
    with _lock:
        data = _load(path)
        dyn = data.setdefault("dynamic_next_runs", {})
        if not isinstance(dyn, dict):
            dyn = {}
            data["dynamic_next_runs"] = dyn
        prof_map = dyn.setdefault(prof, {})
        if not isinstance(prof_map, dict):
            prof_map = {}
            dyn[prof] = prof_map
        prof_map[tid] = entry
        data["updated"] = now_iso
        _save(data, path)
    return entry


def _sync_oas_config_next_run(profile: str, task: str, next_run_dt: datetime, oas_repo: Path | None = None) -> None:
    """同步更新嵌入式 OAS 配置文件中的 scheduler.next_run（同时清除固定跨天 server_update）。"""
    section_map = {
        "KekkaiActivation": "kekkai_activation",
        "KekkaiUtilize": "kekkai_utilize",
    }
    section = section_map.get(task)
    if not section:
        return
    base = Path(oas_repo) if oas_repo else (WORKSPACE / "oas_embedded")
    cfg_path = base / "config" / f"{profile}.json"
    if not cfg_path.is_file():
        return
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        sec_obj = raw.get(section)
        if not isinstance(sec_obj, dict):
            return
        sched = sec_obj.get("scheduler")
        if not isinstance(sched, dict):
            return
        sched["next_run"] = next_run_dt.strftime("%Y-%m-%d %H:%M:%S")
        # OAS ConfigModel defines scheduler.server_update as Pydantic Time; "09:00:00" is the
        # no-forced-daily-override sentinel (empty string "" causes ValidationError on load).
        if sched.get("server_update") != "09:00:00":
            sched["server_update"] = "09:00:00"
        tmp = cfg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cfg_path)
    except Exception:
        pass


def sync_dynamic_next_run_from_stats(
    profile: str,
    task: str,
    stats: dict | None,
    *,
    run_id: str | None = None,
    finished_at: float | None = None,
    path: Path | None = None,
    oas_repo: Path | None = None,
) -> dict | None:
    """从结界挂卡 / 结界蹭卡运行回执提取真实剩余时间并写入动态排程。"""
    if task not in ("KekkaiActivation", "KekkaiUtilize") or not isinstance(stats, dict):
        return None
    ref_dt = (
        datetime.fromtimestamp(float(finished_at)).astimezone()
        if finished_at is not None
        else datetime.now().astimezone()
    )
    rem_sec: int | None = None
    rem_text: str | None = None
    source: str = str(stats.get("next_run_source") or "")
    extra: dict = {}

    if task == "KekkaiActivation":
        rem_sec = (
            _parse_hms_seconds(stats.get("ka_card_res_seconds"))
            or _parse_hms_seconds(stats.get("next_run_seconds"))
            or _parse_hms_seconds(stats.get("ka_card_res_time"))
        )
        rem_text = str(stats.get("ka_card_res_time") or "") or (
            _fmt_hms(rem_sec) if rem_sec and source != "card_expired_retry_10m" else None
        )
        reason = str(stats.get("reason") or stats.get("ku_stop") or "").lower()
        if not rem_sec and reason == "card_expired_uncollected":
            rem_sec = 600
            rem_text = "00:10:00"
            source = source or "card_expired_retry_10m"
        if not source:
            source = "card_remaining_time"
    elif task == "KekkaiUtilize":
        rem_sec = (
            _parse_hms_seconds(stats.get("ku_res_seconds"))
            or _parse_hms_seconds(stats.get("next_run_seconds"))
            or _parse_hms_seconds(stats.get("ku_res_time"))
            or _parse_hms_seconds(stats.get("ku_foster_timer"))
        )
        rem_text = str(stats.get("ku_res_time") or stats.get("ku_foster_timer") or "") or (
            _fmt_hms(rem_sec) if rem_sec else None
        )
        reason = str(stats.get("reason") or stats.get("ku_stop") or "").lower()
        if not rem_sec:
            if reason == "hung" or stats.get("ku_placed_verified") is True:
                rem_sec = 6 * 3600
                rem_text = "06:00:00"
                source = source or "foster_default_6h"
            elif reason in ("utilize_failed", "no_cards", "enter_failed"):
                rem_sec = 600
                rem_text = "00:10:00"
                source = source or "foster_retry_10m"
        if not source:
            source = "foster_res_time"
        for k in ("ku_best_card_type", "ku_best_card_value", "ku_best_card_group", "ku_best_card_score"):
            if stats.get(k) is not None:
                extra[k] = stats.get(k)

    for hk in (
        "kekkai_harvest_utilize_exp",
        "kekkai_harvest_card_exp",
        "kekkai_harvest_ap_box",
        "kekkai_ap_box_extracted",
        "kekkai_harvest_exp_jug",
        "kekkai_exp_jug_status",
    ):
        if hk in stats:
            extra[hk] = stats.get(hk)

    next_dt: datetime | None = None
    raw_rec = str(stats.get("recommended_next_run") or "").strip()
    if raw_rec:
        try:
            next_dt = datetime.fromisoformat(raw_rec).astimezone()
        except Exception:
            next_dt = None
    if next_dt is None and rem_sec and rem_sec > 0:
        next_dt = ref_dt + timedelta(seconds=rem_sec)
    if next_dt is None:
        return None

    entry = record_dynamic_next_run(
        profile,
        task,
        next_run=next_dt.isoformat(timespec="seconds"),
        remaining_seconds=rem_sec,
        remaining_text=rem_text,
        source=source,
        run_id=run_id,
        extra=extra,
        path=path,
    )
    if oas_repo is not None or path is None:
        _sync_oas_config_next_run(profile, task, next_dt, oas_repo=oas_repo)
    return entry


def set_enabled(enabled: bool, path: Path | None = None) -> dict:
    with _lock:
        data = _load(path)
        data["enabled"] = bool(enabled)
        data["updated"] = datetime.now().astimezone().isoformat(timespec="seconds")
        _save(data, path)
        return list_schedules(path)


def upsert_timer(timer: dict, path: Path | None = None) -> dict:
    with _lock:
        data = _load(path)
        timers = data.setdefault("timers", [])
        tid = timer.get("id")
        if not tid:
            raise ValueError("timer.id required")
        for i, t in enumerate(timers):
            if t.get("id") == tid:
                timers[i] = {**t, **timer}
                break
        else:
            timers.append(timer)
        data["updated"] = datetime.now().astimezone().isoformat(timespec="seconds")
        _save(data, path)
        return list_schedules(path)


def list_native_flows(path: Path | None = None) -> list:
    with _lock:
        data = _load(path)
        return [f for f in (data.get("flows") or []) if (f.get("backend") == "standalone")]


def peek_due(now_hhmm: str | None = None, path: Path | None = None) -> dict:
    with _lock:
        data = _load(path)
        now = datetime.now()
        if now_hhmm:
            hh, mm = [int(x) for x in now_hhmm.split(":", 1)]
        else:
            hh, mm = now.hour, now.minute
        due = []
        for t in data.get("timers") or []:
            if not t.get("enabled"):
                continue
            cron = str(t.get("cron") or "").split()
            if len(cron) < 2:
                continue
            c_m, c_h = cron[0], cron[1]
            if c_m not in ("*", str(mm)):
                continue
            if c_h not in ("*", str(hh)):
                continue
            flow_id = t.get("flow")
            flow = next((f for f in (data.get("flows") or []) if f.get("id") == flow_id), None)
            due.append({
                "timer": t.get("id"),
                "flow": flow_id,
                "backend": (flow or {}).get("backend"),
                "tasks": (flow or {}).get("tasks") or [],
                "profiles": (flow or {}).get("profiles") or [],
                "stop_on_battle": bool((flow or {}).get("stop_on_battle")),
            })
        return {
            "engine": "tomoe-ai-native-dispatch",
            "oas_scheduler": False,
            "dispatch": True,
            "enabled": bool(data.get("enabled")),
            "now": f"{hh:02d}:{mm:02d}",
            "due": due,
            "note": "peek only; use POST /tomoe-ai/schedules/tick when enabled, or /dispatch force_once",
        }


def _get_flow(data: dict, flow_id: str) -> dict | None:
    return next((f for f in (data.get("flows") or []) if f.get("id") == flow_id), None)


def plan_jobs(
    *,
    flow_id: str | None = None,
    timer_id: str | None = None,
    tasks: list | None = None,
    profiles: list | None = None,
    path: Path | None = None,
) -> dict:
    """Build ordered native jobs from a flow, timer, or explicit task list."""
    with _lock:
        data = _load(path)
    flow = None
    timer = None
    if timer_id:
        timer = next((t for t in (data.get("timers") or []) if t.get("id") == timer_id), None)
        if not timer:
            raise ValueError(f"unknown timer: {timer_id}")
        flow_id = timer.get("flow") or flow_id
    if flow_id:
        flow = _get_flow(data, flow_id)
        if not flow:
            raise ValueError(f"unknown flow: {flow_id}")
    task_list = list(tasks or (flow or {}).get("tasks") or [])
    if not task_list:
        raise ValueError("no tasks to dispatch")
    prof_list = list(profiles or (flow or {}).get("profiles") or ["tomoe1"])
    backend = (flow or {}).get("backend") or "standalone"
    stop_on_battle = bool((flow or {}).get("stop_on_battle", True))
    # Prefer standalone for native engine; oas_live_until_native → still native short_run
    if backend in ("oas_live_until_native", "standalone", "native"):
        backend = "standalone"
    jobs = []
    for profile in prof_list:
        for task in task_list:
            jobs.append({
                "task": task,
                "profile": profile,
                "backend": backend,
                "stop_on_battle": stop_on_battle,
                "flow": (flow or {}).get("id"),
                "timer": (timer or {}).get("id") if timer else None,
            })
    return {
        "ok": True,
        "flow": (flow or {}).get("id"),
        "timer": (timer or {}).get("id") if timer else None,
        "backend": backend,
        "stop_on_battle": stop_on_battle,
        "jobs": jobs,
        "master_enabled": bool(data.get("enabled")),
    }


def _read_done_stats(events: Path) -> dict:
    if not events.is_file():
        return {"error": "no_events"}
    stats = {}
    try:
        for line in events.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("type") == "done":
                stats = ev.get("stats") or stats
            if ev.get("type") == "error":
                stats = {**stats, "error": ev.get("error") or stats.get("error")}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return stats


def run_native_job(
    job: dict,
    *,
    max_actions: int = 10,
    evidence_dir: Path | None = None,
    timeout_sec: float = 180.0,
    dry_run: bool = False,
) -> dict:
    """Spawn one native_run_worker short_run for task@profile."""
    task = job["task"]
    profile = job["profile"]
    run_id = uuid.uuid4().hex[:10]
    out = {
        "run_id": run_id,
        "task": task,
        "profile": profile,
        "backend": "standalone",
        "stop_on_battle": bool(job.get("stop_on_battle", True)),
        "max_actions": int(max_actions),
        "dry_run": bool(dry_run),
    }
    if dry_run:
        out["status"] = "dry_run"
        out["would_spawn"] = "tools/native_run_worker.py"
        return out

    base = Path(evidence_dir) if evidence_dir else (WORKSPACE / "data" / "model-runs")
    directory = base / f"sched_{run_id}"
    directory.mkdir(parents=True, exist_ok=True)
    events = directory / "events.jsonl"
    stop = directory / "STOP"
    log_path = directory / "worker.log"
    py = _native_python()
    worker_py = WORKSPACE / "tools" / "native_run_worker.py"
    worker_script = worker_py if worker_py.is_file() else worker_py.with_suffix(".pyc")
    cmd = [
        str(py), "-B", "-X", "utf8",
        str(worker_script),
        "--task", str(task),
        "--config", str(profile),
        "--events", str(events),
        "--stop", str(stop),
        "--max-actions", str(int(max_actions)),
    ]
    out["cmd"] = cmd
    out["directory"] = str(directory)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["TOMOE_STOP_ON_BATTLE"] = "1" if job.get("stop_on_battle", True) else "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd, cwd=str(WORKSPACE), stdout=log, stderr=log, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            proc.wait(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired:
            stop.write_text("sched_timeout", encoding="utf-8")
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            out["status"] = "timeout"
            out["stats"] = _read_done_stats(events)
            out["elapsed_sec"] = round(time.time() - t0, 2)
            return out
    out["returncode"] = proc.returncode
    out["stats"] = _read_done_stats(events)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    if proc.returncode:
        out["status"] = "error"
    else:
        reason = (out["stats"] or {}).get("reason") or (out["stats"] or {}).get("error")
        out["status"] = "ok" if not (out["stats"] or {}).get("error") else "error"
        out["reason"] = reason
    # copy tiny summary beside events
    (directory / "job_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def dispatch(
    *,
    flow_id: str | None = None,
    timer_id: str | None = None,
    tasks: list | None = None,
    profiles: list | None = None,
    dry_run: bool = False,
    force_once: bool = False,
    max_actions: int = 10,
    evidence_dir: str | Path | None = None,
    path: Path | None = None,
    require_enabled: bool = False,
) -> dict:
    """Dispatch planned native short_runs sequentially (dual-profile safe).

    force_once=True bypasses master enabled=false (explicit proof / manual fire).
    require_enabled=True (tick path) refuses when master switch is off.
    """
    plan = plan_jobs(flow_id=flow_id, timer_id=timer_id, tasks=tasks, profiles=profiles, path=path)
    if require_enabled and not plan.get("master_enabled") and not force_once:
        result = {
            "ok": False,
            "error": "schedules_disabled",
            "note": "master enabled=false; pass force_once=true or POST /schedules/enabled",
            "plan": plan,
            "engine": "tomoe-ai-native-dispatch",
        }
        _LAST.clear()
        _LAST.update({"ts": datetime.now().isoformat(timespec="seconds"), "result": "disabled", "plan": plan})
        return result

    evid = Path(evidence_dir) if evidence_dir else None
    if evid:
        evid.mkdir(parents=True, exist_ok=True)

    def _run_profile_jobs(prof_jobs: list[dict]) -> list[dict]:
        out_rows: list[dict] = []
        for job in prof_jobs:
            if job.get("backend") not in ("standalone", "native", None):
                out_rows.append({**job, "status": "skipped_backend", "backend": job.get("backend")})
                continue
            ma = int(max_actions)
            if job.get("stop_on_battle") and job["task"] in (
                "Hunt", "DemonEncounter", "Orochi", "Exploration", "EvoZone",
                "ExperienceYoukai", "Sougenbi", "GoryouRealm", "RealmRaid", "Secret",
            ):
                ma = min(ma, 8)
            row = run_native_job(
                job, max_actions=ma, evidence_dir=evid, dry_run=dry_run,
            )
            out_rows.append(row)
            if not dry_run and len(prof_jobs) > 1:
                time.sleep(0.25)
        return out_rows

    grouped: dict[str, list[dict]] = {}
    profile_order: list[str] = []
    for job in plan["jobs"]:
        prof = str(job.get("profile") or "tomoe1")
        if prof not in grouped:
            grouped[prof] = []
            profile_order.append(prof)
        grouped[prof].append(job)

    results = []
    if len(profile_order) > 1 and not dry_run:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(6, len(profile_order))) as pool:
            futs = [pool.submit(_run_profile_jobs, grouped[p]) for p in profile_order]
            for fut in futs:
                results.extend(fut.result())
    else:
        for p in profile_order:
            results.extend(_run_profile_jobs(grouped[p]))

    result = {
        "ok": True,
        "engine": "tomoe-ai-native-dispatch",
        "oas_scheduler": False,
        "dry_run": bool(dry_run),
        "force_once": bool(force_once),
        "master_enabled": plan.get("master_enabled"),
        "flow": plan.get("flow"),
        "timer": plan.get("timer"),
        "jobs_planned": len(plan["jobs"]),
        "results": results,
        "evidence_dir": str(evid) if evid else None,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tz": "Asia/Shanghai",
    }
    _LAST.clear()
    _LAST.update(result)
    if evid:
        (evid / "dispatch_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


def force_once(
    *,
    flow_id: str | None = None,
    timer_id: str | None = None,
    tasks: list | None = None,
    profiles: list | None = None,
    dry_run: bool = False,
    max_actions: int = 10,
    evidence_dir: str | Path | None = None,
    path: Path | None = None,
) -> dict:
    """Explicit one-shot dispatch; does not require master enabled."""
    return dispatch(
        flow_id=flow_id,
        timer_id=timer_id,
        tasks=tasks,
        profiles=profiles,
        dry_run=dry_run,
        force_once=True,
        max_actions=max_actions,
        evidence_dir=evidence_dir,
        path=path,
        require_enabled=False,
    )


def tick(
    now_hhmm: str | None = None,
    *,
    dry_run: bool = False,
    max_actions: int = 10,
    evidence_dir: str | Path | None = None,
    path: Path | None = None,
) -> dict:
    """If master enabled, dispatch all due timers; else refuse (unless dry_run plan only)."""
    due = peek_due(now_hhmm=now_hhmm, path=path)
    if not due.get("enabled"):
        return {
            "ok": False,
            "error": "schedules_disabled",
            "due": due,
            "note": "enable via POST /tomoe-ai/schedules/enabled or use force_once",
            "engine": "tomoe-ai-native-dispatch",
        }
    if not due.get("due"):
        return {"ok": True, "dispatched": [], "due": due, "note": "nothing due"}
    all_results = []
    for item in due["due"]:
        r = dispatch(
            flow_id=item.get("flow"),
            timer_id=item.get("timer"),
            dry_run=dry_run,
            force_once=False,
            max_actions=max_actions,
            evidence_dir=evidence_dir,
            path=path,
            require_enabled=True,
        )
        all_results.append(r)
    return {
        "ok": True,
        "due": due,
        "dispatched": all_results,
        "dry_run": dry_run,
        "engine": "tomoe-ai-native-dispatch",
    }
