"""One interpreter per model run: ZeroRPC clients must not cross threads."""
import json
import math
import uuid
import os
from pathlib import Path
import subprocess
import time

from chess_pro import MATCH_TIME_LIMIT_S


def _resolve_script(path: Path) -> Path:
    if path.is_file():
        return path
    pyc = path.with_suffix('.pyc')
    return pyc if pyc.is_file() else path


def _worker_python(oas_repo) -> tuple[Path, list[str]]:
    toolkit_py = Path(oas_repo) / 'toolkit' / 'python.exe'
    if toolkit_py.is_file():
        return toolkit_py, ['-E', '-s', '-B', '-X', 'utf8']
    return _native_python(), ['-B', '-X', 'utf8']


def run_isolated(rec, oas_repo, max_actions):
    root = Path(__file__).resolve().parents[1]
    directory = root / 'data' / 'model-runs' / rec.id
    directory.mkdir(parents=True, exist_ok=False)
    events = directory / 'events.jsonl'
    stop = directory / 'STOP'
    chess_lineup = getattr(rec, 'chess_lineup', None)
    cleanup_token = None if chess_lineup is not None else uuid.uuid4().hex
    if chess_lineup is not None:
        play_python = root / '.playvenv' / 'Scripts' / 'python.exe'
        worker_py = play_python if play_python.is_file() else _native_python()
        py_flags = ['-B', '-X', 'utf8']
    else:
        worker_py, py_flags = _worker_python(oas_repo)
    cmd = [str(worker_py), *py_flags,
           str(_resolve_script(root / 'tools/model_run_worker.py')), '--task', rec.task,
           '--config', rec.config, '--oas', str(oas_repo), '--events', str(events),
           '--stop', str(stop), '--max-actions', str(max_actions)]
    if chess_lineup is not None:
        cmd.extend(['--chess-lineup', chess_lineup])
    else:
        cmd.extend(['--cleanup-token', cleanup_token])
    with (directory / 'worker.log').open('wb') as log:
        process = subprocess.Popen(cmd, cwd=root if chess_lineup is not None else oas_repo, stdout=log, stderr=log,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        rec.worker_process = process
        try:
            try:
                base_timeout = 540.0 if int(max_actions or 0) >= 35 else 360.0
            except (TypeError, ValueError):
                base_timeout = 360.0
            if getattr(rec, 'task', None) in ('OtherWorldTwilight', 'TrueOrochi', 'Secret'):
                base_timeout = max(base_timeout, 1500.0)
            if getattr(rec, 'task', None) == 'WantedQuests':
                base_timeout = max(base_timeout, 1200.0)
            if getattr(rec, 'task', None) == 'Duel':
                base_timeout = max(base_timeout, 900.0)
            if getattr(rec, 'task', None) == 'DraftDuel':
                base_timeout = max(base_timeout, 1800.0)
            if getattr(rec, 'task', None) == 'WeeklyPurchase':
                base_timeout = max(base_timeout, 600.0)
            if getattr(rec, 'task', None) == 'RyouToppa':
                base_timeout = max(base_timeout, 720.0)
            if getattr(rec, 'task', None) == 'RealmRaid':
                base_timeout = max(base_timeout, 1200.0)
            if getattr(rec, 'task', None) == 'HeroTest':
                ht_limit_s = 1800.0
                try:
                    cfg_path = Path(oas_repo) / 'config' / f'{rec.config}.json'
                    if cfg_path.is_file():
                        raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                        lt = str(((raw_cfg.get('hero_test') or {}).get('herotest') or {}).get('limit_time') or '').strip()
                        parts = [int(p) for p in lt.split(':')] if lt else []
                        if len(parts) == 3:
                            sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
                            if sec > 0:
                                ht_limit_s = float(sec)
                except Exception:
                    pass
                base_timeout = max(base_timeout, min(7500.0, max(1200.0, ht_limit_s + 180.0)))
            if getattr(rec, 'task', None) in ('Nian', 'DemonEncounter', 'Hunt'):
                base_timeout = max(base_timeout, 720.0)
            if getattr(rec, 'task', None) == 'Exploration':
                exp_limit_s = 1800.0
                try:
                    cfg_path = Path(oas_repo) / 'config' / f'{rec.config}.json'
                    if cfg_path.is_file():
                        raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                        lt = str(((raw_cfg.get('exploration') or {}).get('exploration_config') or {}).get('limit_time') or '').strip()
                        parts = [int(p) for p in lt.split(':')] if lt else []
                        if len(parts) == 3:
                            sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
                            if sec > 0:
                                exp_limit_s = float(sec)
                except Exception:
                    pass
                base_timeout = max(base_timeout, min(3600.0, max(1200.0, exp_limit_s + 180.0)))
            if getattr(rec, 'task', None) == 'VersionActivity':
                va_limit_s = 5400.0
                try:
                    cfg_path = Path(oas_repo) / 'config' / f'{rec.config}.json'
                    if cfg_path.is_file():
                        raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                        lt = str(((raw_cfg.get('version_activity') or {}).get('version_activity_config') or {}).get('limit_time') or '').strip()
                        parts = [int(p) for p in lt.split(':')] if lt else []
                        if len(parts) == 3:
                            sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
                            if sec > 0:
                                va_limit_s = float(sec)
                except Exception:
                    pass
                base_timeout = max(base_timeout, min(7200.0, max(1800.0, va_limit_s + 180.0)))
            if getattr(rec, 'task', None) == 'GoryouRealm':
                gr_limit_s = 1800.0
                try:
                    cfg_path = Path(oas_repo) / 'config' / f'{rec.config}.json'
                    if cfg_path.is_file():
                        raw_cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
                        lt = str(((raw_cfg.get('goryou_realm') or {}).get('goryou_config') or {}).get('limit_time') or '').strip()
                        parts = [int(p) for p in lt.split(':')] if lt else []
                        if len(parts) == 3:
                            sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
                            if sec > 0:
                                gr_limit_s = float(sec)
                except Exception:
                    pass
                base_timeout = max(base_timeout, min(11100.0, max(1200.0, gr_limit_s + 180.0)))
            if chess_lineup is not None:
                chess_limit = MATCH_TIME_LIMIT_S
                try:
                    from chess_pro.catalog import resolve_chess_runtime_config
                    cc = resolve_chess_runtime_config(
                        profile=getattr(rec, 'config', 'tomoe1'),
                        oas_repo=oas_repo,
                        lineup_override=chess_lineup,
                    )
                    chess_limit = max(60, min(14400, int(cc.get('limit_time_seconds', MATCH_TIME_LIMIT_S))))
                except Exception:
                    chess_limit = MATCH_TIME_LIMIT_S
                base_timeout = max(MATCH_TIME_LIMIT_S, chess_limit) + 45
            env_timeout = os.environ.get("TOMOE_WORKER_TIMEOUT_S", "").strip()
            timeout_s = float(env_timeout) if env_timeout else base_timeout
            _watch(process, directory, events, stop, rec, cleanup_token=cleanup_token, timeout_s=timeout_s)
        finally:
            if process.poll() is None:
                terminate_worker(process)


def _watch(process, directory, events, stop, rec, cleanup_token=None, timeout_s=360.0):
    started = time.monotonic()
    stop_at = None
    consumed = 0
    while process.poll() is None:
        if rec.stop_event.is_set() and stop_at is None:
            stop.write_text('user_stop', encoding='utf-8')
            stop_at = time.monotonic()
        if (stop_at and time.monotonic()-stop_at>10) or time.monotonic()-started>float(timeout_s):
            terminate_worker(process)
            rec.stats={'error':'worker_timeout: input outcome requires review; no automatic retry',
                       'log':str(directory/'worker.log')}
            rec.status='error'
            return
        if cleanup_token:
            from .cleanup_authority import serve_request
            serve_request(directory, rec, cleanup_token)
        consumed = read_events(events,consumed,rec)
        time.sleep(.1)
    read_events(events,consumed,rec)
    rec.stats['worker_exit_code'] = process.returncode
    if process.returncode or rec.stats.get('error'):
        rec.status='error'
    elif rec.stop_event.is_set() or rec.stats.get('reason') == 'user_stop': rec.status='stopped'
    elif (
        rec.stats.get('reason') in ('abstain','too_many_unsupported','circuit_breaker','network_connecting_timeout','hero_test_fire_blocked')
        or rec.stats.get('courtyard_return_incomplete') is True
    ):
        rec.status='blocked'
    elif rec.stats.get('reason')=='budget_exhausted': rec.status='budget_exhausted'
    else: rec.status='finished'
    if not any(k not in ('worker_exit_code','page','last_confidence','page_observed_at') for k in rec.stats):
        rec.stats.update(error='worker_exited_without_result',log=str(directory/'worker.log'));rec.status='error'

def read_events(path, consumed, rec):
    if not path.exists(): return consumed
    lines=path.read_text(encoding='utf-8').splitlines(keepends=True)
    for line in lines[consumed:]:
        if not line.endswith('\n'): break
        ev=json.loads(line)
        rec.sink(ev)
        if ev.get('type')=='done' and ev.get('terminal') is not False:
            rec.stats=ev.get('stats',{})
        if ev.get('type')=='action':
            observed_at = ev.get('ts')
            if type(observed_at) not in (int,float) or not math.isfinite(observed_at):
                observed_at = None
            rec.stats.update(page=ev.get('page'),last_confidence=ev.get('conf'),
                             page_observed_at=observed_at,
                             page_provenance='action_event_not_terminal_observation')
        if ev.get('type') == 'chess_lineup_selected':
            rec.stats.update(chess_lineup=ev['chess_lineup'], chess_lineup_name=ev['chess_lineup_name'])
        consumed+=1
    return consumed


def _native_python() -> Path:
    root = Path(__file__).resolve().parents[1]
    for cand in (
        root / "runtime" / "python" / "python.exe",
        root / ".stackvenv-313" / "Scripts" / "python.exe",
        root / ".playvenv" / "Scripts" / "python.exe",
        root / ".stackvenv" / "Scripts" / "python.exe",
    ):
        if cand.is_file():
            return cand
    import sys
    return Path(sys.executable)


def run_isolated_native(rec, max_actions, *, read_only=False, image=None):
    # Spawn native_run_worker with cwd=tomoe-ai (no OAS toolkit / image server).
    root = Path(__file__).resolve().parents[1]
    directory = root / "data" / "model-runs" / rec.id
    directory.mkdir(parents=True, exist_ok=False)
    events = directory / "events.jsonl"
    stop = directory / "STOP"
    py = _native_python()
    cmd = [str(py), "-B", "-X", "utf8",
           str(_resolve_script(root / "tools" / "native_run_worker.py")),
           "--task", rec.task, "--config", rec.config,
           "--events", str(events), "--stop", str(stop),
           "--max-actions", str(max_actions)]
    if read_only:
        cmd.append("--read-only")
    if image:
        cmd.extend(["--image", str(image)])
    with (directory / "worker.log").open("wb") as log:
        process = subprocess.Popen(
            cmd, cwd=str(root), stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        rec.worker_process = process
        try:
            _watch(process, directory, events, stop, rec)
        finally:
            if process.poll() is None:
                terminate_worker(process)
    try:
        rec.stats = {**(rec.stats or {}), "backend": "standalone", "oas_toolkit": False,
                     "worker_python": str(py), "cwd": str(root)}
    except Exception:
        pass



def terminate_worker(process):
    """Do not release the device lease while a worker might still send input."""
    try:
        process.terminate()
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
