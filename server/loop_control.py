"""Control plane for the existing tomoe1 cfc_play loop.

This does not start a second device loop. It reads the current cfc_play
process and heartbeat, and writes a cooperative pause/resume flag that
tools/cfc_play_tomoe1.py and start-stack-guard.ps1 both honor.

Default desired state is paused: bringing up the control service must not
begin tapping the game.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "data" / "cfc_play"
CONTROL = EV / "control.json"
HEART = EV / "heartbeat.json"
RESULT = EV / "result.json"
_PLAY_PY = ROOT / "tools" / "cfc_play_tomoe1.py"
PLAY_SCRIPT = _PLAY_PY if _PLAY_PY.is_file() else _PLAY_PY.with_suffix(".pyc")
PLAY_PATTERN = re.compile(r"cfc_play_tomoe1\.pyc?|cfc_exp_nov14\\_run_loop\.py")
DEVICE = os.environ.get("TOMOE_TOMOE1_SERIAL", "127.0.0.1:16384")
PROFILE = "tomoe1"
CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

_LOCK = threading.RLock()


def now_iso() -> str:
    return datetime.now(TZ).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def read_control() -> dict:
    data = _read_json(CONTROL)
    desired = data.get("desired")
    if desired not in ("running", "paused"):
        desired = "paused"
    data["desired"] = desired
    return data


def write_control(desired: str, *, reason: str = "", source: str = "api") -> dict:
    if desired not in ("running", "paused"):
        raise ValueError("desired must be running or paused")
    EV.mkdir(parents=True, exist_ok=True)
    data = {
        "desired": desired,
        "updated": now_iso(),
        "tz": "Asia/Shanghai",
        "reason": reason or "",
        "source": source,
    }
    tmp = CONTROL.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(CONTROL)
    return data


def tickets_done_today(result: dict | None = None) -> bool:
    data = result if result is not None else _read_json(RESULT)
    if data.get("stop_reason") != "tickets_zero":
        return False
    ts = str(data.get("started") or (data.get("final") or {}).get("ts") or data.get("ts") or "")
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    return ts.startswith(today)


def _iter_python_commandlines() -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    try:
        import psutil  # type: ignore
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            name = (proc.info.get("name") or "").lower()
            if name not in ("python.exe", "pythonw.exe"):
                continue
            cmd = " ".join(proc.info.get("cmdline") or [])
            rows.append((int(proc.info["pid"]), cmd))
        return rows
    except Exception:
        pass
    try:
        cmd = (
            "Get-CimInstance Win32_Process -Filter "
            "\"Name='python.exe' OR Name='pythonw.exe'\" | "
            "ForEach-Object { \"{0}`t{1}\" -f $_.ProcessId, $_.CommandLine }"
        )
        raw = subprocess.check_output(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
             "-WindowStyle", "Hidden", "-Command", cmd],
            creationflags=CREATE_NO_WINDOW,
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        text = raw.decode("utf-8", errors="replace")
        for line in text.splitlines():
            if "\t" not in line:
                continue
            pid_s, cl = line.split("\t", 1)
            try:
                rows.append((int(pid_s), cl or ""))
            except ValueError:
                continue
    except Exception as exc:
        raise RuntimeError("process_inspection_unavailable: " + str(exc)) from exc
    return rows


def list_play_pids() -> list[int]:
    found: list[int] = []
    for pid, cl in _iter_python_commandlines():
        if cl and PLAY_PATTERN.search(cl):
            found.append(pid)
    return found


WORKER_MARKERS = ('model_run_worker.py','native_run_worker.py','skill_worker.py',
                  'cfc_dailies_tomoe1.py','cfc_until17_tomoe1.py','cfc_wq_once_tomoe1.py',
                  'chess_pro.runner')

def _cmd_belongs_to_profile(cmd: str, profile: str = "tomoe1") -> bool:
    """Return True if a worker commandline targets `profile` (or has no explicit --config)."""
    m = re.search(r"--config\s+([^\s\"']+|\"[^\"]+\"|'[^']+')", cmd)
    if m:
        cfg = m.group(1).strip("\"'").strip()
        return cfg == profile
    # Legacy single-device scripts (cfc_play_tomoe1, chess_pro.runner) always belong to tomoe1
    return profile == "tomoe1"


def device_owners(profile: str = "tomoe1"):
    clean = str(profile or "tomoe1").strip() or "tomoe1"
    return [{'pid':pid,'kind':next((m for m in WORKER_MARKERS if m in cmd),'cfc_play')}
            for pid,cmd in _iter_python_commandlines()
            if (PLAY_PATTERN.search(cmd) or any(m in cmd for m in WORKER_MARKERS))
            and _cmd_belongs_to_profile(cmd, clean)]


def _iter_python_pid_ppid_cmd() -> dict[int, tuple[int, str]]:
    """Return {pid: (ppid, cmdline)} for all python.exe / pythonw.exe processes."""
    rows: dict[int, tuple[int, str]] = {}
    try:
        import psutil  # type: ignore
        for proc in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
            name = (proc.info.get("name") or "").lower()
            if name not in ("python.exe", "pythonw.exe"):
                continue
            pid = int(proc.info["pid"])
            ppid = int(proc.info.get("ppid") or 0)
            cmd = " ".join(proc.info.get("cmdline") or [])
            rows[pid] = (ppid, cmd)
        return rows
    except Exception:
        pass
    try:
        cmd = (
            "Get-CimInstance Win32_Process -Filter "
            "\"Name='python.exe' OR Name='pythonw.exe'\" | "
            "ForEach-Object { \"{0}`t{1}`t{2}\" -f $_.ProcessId, $_.ParentProcessId, $_.CommandLine }"
        )
        raw = subprocess.check_output(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
             "-WindowStyle", "Hidden", "-Command", cmd],
            creationflags=CREATE_NO_WINDOW,
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        for line in raw.decode("utf-8", errors="replace").splitlines():
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            try:
                rows[int(parts[0])] = (int(parts[1]), parts[2] or "")
            except ValueError:
                continue
    except Exception:
        pass
    return rows


def find_orphan_model_workers(procs: dict[int, tuple[int, str]] | None = None) -> list[dict]:
    """Identify model_run_worker.py processes whose ancestor run_server.py is dead.

    Never returns workers owned by any live run_server.py, and never touches
    flywheel, start_model.py, or standalone chess_pro.runner processes.
    """
    table = procs if procs is not None else _iter_python_pid_ppid_cmd()
    live_servers = {
        pid for pid, (_, cmd) in table.items()
        if "run_server.py" in cmd
    }

    def _has_live_server_ancestor(pid: int) -> bool:
        cur = pid
        seen: set[int] = set()
        for _ in range(6):
            if cur in seen or cur not in table:
                return False
            seen.add(cur)
            ppid = table[cur][0]
            if ppid in live_servers:
                return True
            if ppid <= 0 or ppid == cur:
                return False
            cur = ppid
        return False

    orphans: list[dict] = []
    for pid, (ppid, cmd) in table.items():
        if "model_run_worker.py" not in cmd:
            continue
        if _has_live_server_ancestor(pid):
            continue
        m_stop = re.search(r"--stop\s+(\"[^\"]+\"|'[^']+'|\S+)", cmd)
        if not m_stop:
            continue
        stop_path = m_stop.group(1).strip("\"'").strip()
        m_cfg = re.search(r"--config\s+(\"[^\"]+\"|'[^']+'|\S+)", cmd)
        cfg = m_cfg.group(1).strip("\"'").strip() if m_cfg else ""
        orphans.append({
            "pid": pid,
            "ppid": ppid,
            "config": cfg,
            "stop_path": stop_path,
        })
    return orphans


def reap_orphan_model_workers(wait_s: float = 3.0) -> list[dict]:
    """Cooperatively stop (via STOP file) and clean up orphaned model_run_worker.py processes.

    Called once on run_server.py startup so restarting the service never leaves
    stale workers from the dead previous run_server.py blocking devices with
    `*_device_busy: 检测到该窗口仍有未退出的执行进程`.
    """
    orphans = find_orphan_model_workers()
    if not orphans:
        return []
    written_stops: set[str] = set()
    for item in orphans:
        sp = item["stop_path"]
        if sp and sp not in written_stops:
            written_stops.add(sp)
            try:
                p = Path(sp)
                if p.parent.is_dir():
                    p.write_text("server_restart_orphan_cleanup\n", encoding="utf-8")
            except OSError:
                pass
    deadline = time.monotonic() + max(0.0, float(wait_s))
    remaining_pids = {item["pid"] for item in orphans}
    while remaining_pids and time.monotonic() < deadline:
        time.sleep(0.25)
        alive = set(_iter_python_pid_ppid_cmd().keys())
        remaining_pids &= alive
    if remaining_pids:
        for pid in sorted(remaining_pids):
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        creationflags=CREATE_NO_WINDOW,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                else:
                    os.kill(pid, 15)
            except Exception:
                pass
    return orphans


def device_status(profile: str = "tomoe1"):
    clean = str(profile or "tomoe1").strip() or "tomoe1"
    try:
        owners = device_owners(clean)
        return {
            'profile': clean,
            'state': 'occupied' if owners else 'free',
            'owners': owners,
            'reason': f'{clean} 有执行进程仍存活' if owners else f'{clean} 未发现已知执行进程（不代表模拟器当前页面）',
        }
    except Exception as exc:
        return {'profile': clean, 'state': 'unknown', 'owners': [], 'reason': str(exc)}


def all_device_statuses(profiles: list[str] | None = None) -> dict[str, dict]:
    """Inspect process occupancy across multiple emulator profiles in a single process scan."""
    if profiles is not None:
        target_profiles = [str(p).strip() for p in profiles if str(p).strip()]
        if not target_profiles:
            return {}
    else:
        target_profiles = ["tomoe1"]
    try:
        all_cmds = _iter_python_commandlines()
    except Exception as exc:
        return {
            p: {'profile': p, 'state': 'unknown', 'owners': [], 'reason': str(exc)}
            for p in target_profiles
        }
    worker_cmds = [
        (pid, cmd)
        for pid, cmd in all_cmds
        if PLAY_PATTERN.search(cmd) or any(m in cmd for m in WORKER_MARKERS)
    ]
    out: dict[str, dict] = {}
    for prof in target_profiles:
        owners = [
            {'pid': pid, 'kind': next((m for m in WORKER_MARKERS if m in cmd), 'cfc_play')}
            for pid, cmd in worker_cmds
            if _cmd_belongs_to_profile(cmd, prof)
        ]
        out[prof] = {
            'profile': prof,
            'state': 'occupied' if owners else 'free',
            'owners': owners,
            'reason': f'{prof} 有执行进程仍存活' if owners else f'{prof} 未发现已知执行进程（不代表模拟器当前页面）',
        }
    return out


def _pythonw() -> Path:
    for path in (
        ROOT / "runtime" / "python" / "pythonw.exe",
        ROOT / "runtime" / "python" / "python.exe",
        ROOT / ".playvenv" / "Scripts" / "pythonw.exe",
        ROOT / ".playvenv" / "Scripts" / "python.exe",
        ROOT / ".stackvenv-313" / "Scripts" / "pythonw.exe",
        ROOT / ".stackvenv-313" / "Scripts" / "python.exe",
    ):
        if path.exists():
            return path
    return Path(sys.executable)


def start_play_process() -> int | None:
    """Start the existing cfc_play script once, hidden, no extra console."""
    if not PLAY_SCRIPT.exists():
        raise FileNotFoundError(str(PLAY_SCRIPT))
    exe = str(_pythonw())
    flags = CREATE_NO_WINDOW | DETACHED_PROCESS
    proc = subprocess.Popen(
        [exe, "-B", str(PLAY_SCRIPT)],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=flags,
    )
    return proc.pid


def _page_of(heart: dict, result: dict) -> str | None:
    for key in ("page", "page_guess", "kind", "start_kind", "nav"):
        value = heart.get(key)
        if value:
            return str(value)
    final_page = result.get("final_page")
    if final_page:
        return str(final_page)
    return None


def _activity_of(state: str, heart: dict, result: dict, page: str | None) -> str:
    if state == "paused":
        last = page or heart.get("phase") or result.get("final_page")
        return f"已暂停（上次：{last}）" if last else "已暂停"
    if state == "running":
        phase = heart.get("phase")
        kind = heart.get("kind") or heart.get("nav") or page
        if phase and phase not in ("start", "init", "paused") and kind:
            return f"{phase} · {kind}"
        if kind:
            return f"结界突破循环 · {kind}"
        if phase:
            return f"结界突破循环 · {phase}"
        return "结界突破循环进行中"
    reason = result.get("stop_reason") or heart.get("stop_reason")
    if reason == "tickets_zero" and tickets_done_today(result):
        return "今日突破券已用完"
    if reason:
        return f"未在运行（{reason}）"
    return "未在运行"


def timestamp(value):
    try:
        dt = datetime.fromisoformat(str(value))
        return (dt.replace(tzinfo=TZ) if dt.tzinfo is None else dt).timestamp()
    except (ValueError, TypeError):
        return None


def snapshot(*, list_pids=None, now=None) -> dict:
    with _LOCK:
        control, heart, result = read_control(), _read_json(HEART), _read_json(RESULT)
        now = time.time() if now is None else now
        process_error = None
        try:
            pids = list((list_pids or list_play_pids)())
            alive = bool(pids)
        except Exception as exc:
            pids, alive, process_error = [], None, str(exc)
        beat = timestamp(heart.get('ts'))
        age = None if beat is None else max(0, now - beat)
        fresh = beat is not None and 0 <= now-beat <= 15
        requested = timestamp(control.get('updated'))
        ack = (fresh and heart.get('paused') is True and
               heart.get('phase') == 'paused' and heart.get('pid') in pids and
               requested is not None and beat >= requested)
        desired = control['desired']
        if alive is None:
            state, actual, activity = 'unknown', 'unknown', '进程检查失败，不能确认停止'
        elif not alive:
            state = 'paused' if desired == 'paused' else 'idle'
            actual, activity = 'stopped', '循环进程已退出；当前页面未知'
        elif desired == 'paused':
            state = 'paused' if ack else 'pausing'
            actual = 'paused' if ack else 'unconfirmed'
            activity = '进程已确认暂停，未证明游戏战斗停止' if ack else '暂停已请求，等待在途动作及进程回执'
        elif not fresh or heart.get('pid') not in pids:
            state, actual, activity = 'unknown', 'unconfirmed', '进程存在但心跳陈旧或不匹配，状态待核实'
        else:
            state, actual = 'running', 'running'
            activity = '结界突破专用循环 · ' + str(heart.get('kind') or heart.get('phase') or '初始化')
        # A paused heartbeat is not a new screenshot. Only stamped observations are current.
        page_at = timestamp(heart.get('page_observed_at'))
        page_fresh = bool(alive and heart.get('pid') in pids and page_at is not None and 0 <= now-page_at <= 15)
        return {
            'ok': True, 'state': state, 'actual': actual, 'desired': desired,
            'activity': activity, 'page': _page_of(heart, {}) if page_fresh else None,
            'last_observed_page': _page_of(heart, result),
            'page_observed_at': heart.get('page_observed_at'), 'page_stale': not page_fresh,
            'heartbeat_stale': not fresh, 'heartbeat_age_seconds': age,
            'pause_acknowledged': bool(ack), 'process_error': process_error,
            'pids': pids, 'pid': pids[0] if pids else None, 'alive': alive,
            'device': DEVICE, 'profile': PROFILE, 'loop': 'cfc_play_tomoe1',
            'tickets': heart.get('tickets') if fresh and alive else None,
            'stop_reason': result.get('stop_reason') if not alive else heart.get('stop_reason'),
            'tickets_done_today': tickets_done_today(result),
            'heartbeat': heart or None, 'control': control, 'updated': now_iso(),
        }


def pause(*, reason: str = "frontend_pause") -> dict:
    with _LOCK:
        write_control("paused", reason=reason, source="api")
    return snapshot()


def resume(*, reason: str = "frontend_resume", starter=None, list_pids=None) -> dict:
    """Set desired=running and start the existing loop if it is not alive.

    Does not create a second loop: if a cfc_play process is already up,
    only the control flag changes and that process continues.
    """
    finder = list_pids or list_play_pids
    with _LOCK:
        live = finder()
        if not live:
            owners=device_owners()
            if owners:raise RuntimeError('tomoe1_device_busy: '+str(owners))
            from .device_guard import DeviceLease
            # Probe only; cfc_play itself acquires the lifetime lease before boot.
            with DeviceLease():
                pass
            write_control('running', reason=reason, source='api')
            try:
                pid = (starter or start_play_process)()
            except Exception:
                write_control('paused', reason='start_failed', source='api')
                raise
            status = snapshot(list_pids=finder)
            status['started_pid'] = pid
            return status
        write_control('running', reason=reason, source='api')
    return snapshot(list_pids=finder)


def attach_routes(app):
    @app.get("/tomoe-ai/loop")
    def loop_status():
        return snapshot()

    @app.post("/tomoe-ai/loop/pause")
    def loop_pause(body: dict | None = None):
        body = body or {}
        return pause(reason=str(body.get("reason") or "frontend_pause"))

    @app.post("/tomoe-ai/loop/resume")
    def loop_resume(body: dict | None = None):
        body = body or {}
        from fastapi import HTTPException
        if body.get('confirm_execution') is not True:
            raise HTTPException(409, '需确认实机执行；打开工作台不会启动游戏')
        try:
            return resume(reason=str(body.get('reason') or 'frontend_resume'))
        except Exception as exc:
            raise HTTPException(409, str(exc))

    @app.post("/tomoe-ai/loop/start")
    def loop_start(body: dict | None = None):
        body = body or {}
        from fastapi import HTTPException
        if body.get('confirm_execution') is not True:
            raise HTTPException(409, '需确认实机执行；打开工作台不会启动游戏')
        try:
            return resume(reason=str(body.get('reason') or 'frontend_start'))
        except Exception as exc:
            raise HTTPException(409, str(exc))

    return app
