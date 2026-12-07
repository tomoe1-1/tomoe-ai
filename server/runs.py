"""Run management: background LiveRunner threads + event ring buffer + locks.

Safety model (mirrors the CLI, enforced centrally here):
- at most ONE live run at a time (single device) — others get HTTP 409
- model mode on a non-certified task requires allow_experimental=True
- every run keeps a bounded event ring buffer for the frontend to poll or
  stream over WebSocket
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from chess_pro import AUTO_LINEUP, BOT_MATCH_ACTION_LIMIT, BOT_PROFILE
from chess_pro.catalog import PLAYBOOKS
from . import registry
from trace.task_names import task_name

EVENT_RING = 500
CERTIFIED = ("READY", "PARTIAL")
DEFAULT_MAX_CONCURRENT_RUNS = 4


def max_concurrent_runs() -> int:
    raw = os.environ.get("TOMOE_MAX_CONCURRENT_RUNS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return min(val, 16)
        except ValueError:
            pass
    return DEFAULT_MAX_CONCURRENT_RUNS


def _ensure_gevent_hub():
    """Give the run worker thread a live gevent hub.

    zerorpc (used by the OAS image client) hard-codes gevent queues and
    spawns sender/recver greenlets. In a bare worker thread the hub has no
    active watchers, so the first blocking put() raises LoopExit. Keeping a
    periodic timer greenlet alive guarantees the hub always has work, which
    lets zerorpc's greenlets make progress instead of dying instantly.
    """
    import gevent

    def _keepalive():
        while True:
            gevent.sleep(0.5)

    gevent.get_hub()
    gevent.spawn(_keepalive)


class RunRecord:
    def __init__(self, task, mode, config, experimental, *, chess_lineup=None, serial=None):
        self.id = uuid.uuid4().hex[:8]
        self.task = task
        self.mode = mode
        self.config = config
        self.serial = str(serial or "").strip() or None
        self.experimental = experimental
        self.chess_lineup = chess_lineup
        self.status = "running"          # running / done / error / stopped
        self.started = time.time()
        self.finished = None
        self.stats = {}
        self.events = deque(maxlen=EVENT_RING)
        self.stop_event = threading.Event()
        self.thread = None
        self.device_lease = None
        self.worker_process = None
        self.updated = time.time()

    def sink(self, ev):
        self.updated = time.time()
        self.events.append(ev)

    def to_dict(self, include_events=False):
        d = {"id": self.id, "task": self.task,
             "name": task_name(self.task), "mode": self.mode,
             "config": self.config, "experimental": self.experimental,
             "status": self.status, "started": self.started,
             "finished": self.finished, "stats": self.stats,
             "n_events": len(self.events), "updated": self.updated,
             "execution_alive": self.status in ("running", "stopping"),
             "reason": self.stats.get("error") or self.stats.get("reason"),
              "worker_pid": getattr(self.worker_process,'pid',None),
              "worker_alive": self.worker_process.poll() is None if self.worker_process else None}
        if self.serial:
            d["serial"] = self.serial
        if self.chess_lineup is not None:
            d["chess_lineup"] = self.chess_lineup
        if include_events:
            d["events"] = list(self.events)
        return d


class RunManager:
    def __init__(self):
        self._runs = {}
        self._lock = threading.Lock()
        self._device_lock = threading.Lock()   # held for the run's lifetime

    def start_skill(self, skill, oas_repo, finished):
        raise PermissionError("技能实机续接尚未接入确认式目标控制；仅支持保存/查看，不自动执行")
        with self._lock:
            if any(r.status in ('running','stopping') for r in self._runs.values()):
                raise BusyError('another run is active')
            rec=RunRecord('LearnedNavigation','model','tomoe1',True)
            rec.stats={'skill_id':skill['id'],'skill_version':skill['version']}
            self._runs[rec.id]=rec
        def work():
            try:
                with self._device_lock:
                    from .isolated_model import _watch, _worker_python, _resolve_script
                    root=Path(__file__).resolve().parents[1]
                    out=root/'data/skill-runs'/rec.id;out.mkdir(parents=True,exist_ok=False)
                    snapshot={**skill,'oas':str(oas_repo)}
                    (out/'skill.json').write_text(json.dumps(snapshot,ensure_ascii=False),encoding='utf-8')
                    wpy, wflags = _worker_python(oas_repo)
                    cmd=[str(wpy),*wflags,str(_resolve_script(root/'tools/skill_worker.py')),'--skill',str(out/'skill.json'),'--output',str(out)]
                    with (out/'worker.log').open('wb') as log:
                        proc=subprocess.Popen(cmd,cwd=oas_repo,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        try:_watch(proc,out,out/'events.jsonl',out/'STOP',rec)
                        finally:
                            if proc.poll() is None:proc.terminate();proc.wait(timeout=10)
            except Exception as exc:
                rec.status='error';rec.stats.update(error=str(exc))
            finally:
                rec.finished=time.time()
                try:finished(skill['id'],rec)
                except Exception as exc:rec.sink({'type':'skill_persistence_error','error':str(exc)})
        rec.thread=threading.Thread(target=work,daemon=True);rec.thread.start()
        return rec.to_dict()

    # ---- queries ----
    def list(self):
        with self._lock:
            return [r.to_dict() for r in sorted(self._runs.values(), key=lambda r: r.started, reverse=True)]

    def get(self, run_id):
        with self._lock:
            r = self._runs.get(run_id)
            return r.to_dict(include_events=True) if r else None

    def events_since(self, run_id, since: int):
        with self._lock:
            r = self._runs.get(run_id)
            if not r:
                return None
            return list(r.events)[since:]

    def active_for_task(self, task, config: str | None = None):
        with self._lock:
            return [
                r for r in self._runs.values()
                if r.task == task
                and r.status == "running"
                and (not config or r.config == config)
            ]

    def active_runs(self, config: str | None = None):
        with self._lock:
            return [
                r.to_dict()
                for r in self._runs.values()
                if r.status in ("running", "stopping")
                and (not config or r.config == config)
            ]

    def add_observation(self, run_id, report):
        with self._lock:
            rec = self._runs.get(run_id)
            if rec is None:
                return False
            rec.sink({'type': 'user_observation', 'source': 'user_report',
                      'page': report['page'], 'text': report['text'], 'ts': report['at']})
            return True

    @staticmethod
    def _resolve_serial_for_profile(config: str, oas_repo) -> str | None:
        clean = str(config or "").strip()
        if not clean:
            return None
        try:
            if oas_repo:
                cfg_file = Path(oas_repo) / "config" / f"{clean}.json"
                if cfg_file.is_file():
                    raw = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
                    s = str((((raw or {}).get("script") or {}).get("device") or {}).get("serial") or "").strip()
                    if s and s.lower() != "auto":
                        return s
        except Exception:
            pass
        try:
            from standalone.profiles import resolve_serial
            s = resolve_serial(clean, allow_discovery=False)
            if s:
                return s
        except Exception:
            pass
        return None

    @staticmethod
    def _is_allowed_profile(config: str, oas_repo) -> bool:
        clean = str(config or "").strip()
        if not clean:
            return False
        if clean == "tomoe1":
            return True
        try:
            if oas_repo and (Path(oas_repo) / "config" / f"{clean}.json").is_file():
                return True
        except Exception:
            pass
        try:
            from standalone.profiles import all_profiles
            if clean in all_profiles(include_mumu_discovery=False, include_ld_discovery=False):
                return True
            if clean in all_profiles():
                return True
        except Exception:
            pass
        return False

    # ---- control ----
    def start(self, task, mode, config, oas_repo, allow_experimental=False,
              max_actions=500, confirmed=False, *, chess_lineup=None):
        if confirmed is not True:
            raise PermissionError("execution_paused: 请在任务目标面板明确确认；旧对话/定时任务不会启动执行")
        if mode != "model":
            raise ValueError("本阶段仅接入现有 model 执行器")
        if not self._is_allowed_profile(config, oas_repo):
            raise ValueError(f"未知或未配置的模拟器实例：{config}")
        if chess_lineup is not None and task != "Chess":
            raise ValueError("阵容选择仅适用于百鬼棋局")
        if task == "Chess":
            if chess_lineup is None:
                from chess_pro.catalog import resolve_chess_runtime_config
                chess_lineup = resolve_chess_runtime_config(config, oas_repo)["lineup"]
            if not isinstance(chess_lineup, str) or (chess_lineup != AUTO_LINEUP and chess_lineup not in PLAYBOOKS):
                raise ValueError("未知的百鬼棋局阵容")
            if type(max_actions) is not int or not 1 <= max_actions <= BOT_MATCH_ACTION_LIMIT:
                raise ValueError(f"百鬼棋局动作上限1至{BOT_MATCH_ACTION_LIMIT}")
        if mode not in ("model", "rule", "native"):
            raise ValueError("mode must be 'model', 'rule', or 'native'")
        gate = registry.load_gate()["tasks"].get(task, {})
        verdict = gate.get("verdict", "UNKNOWN")
        experimental = mode == "model" and verdict not in CERTIFIED
        if experimental and not allow_experimental:
            raise PermissionError(
                f"{task_name(task)} 未通过认证（{verdict}）；model 模式需要"
                f"勾选实验模式（allow_experimental=true）")

        serial = self._resolve_serial_for_profile(config, oas_repo)
        limit_runs = max_concurrent_runs()
        with self._lock:
            active_list = [r for r in self._runs.values() if r.status in ("running", "stopping")]
            if any(r.config == config for r in active_list):
                raise BusyError(f"another run is active on {config} (per-device policy)")
            if serial and any(r.serial == serial for r in active_list):
                conflict = next(r for r in active_list if r.serial == serial)
                raise BusyError(
                    f"serial_busy: 物理设备 {serial} 正被窗口 {conflict.config} 占用，禁止双控冲突"
                )
            if len(active_list) >= limit_runs:
                raise BusyError(
                    f"max_concurrent_runs_reached: 当前已有 {len(active_list)}/{limit_runs} 个窗口并行执行"
                )
            from .device_guard import DeviceLease
            from . import loop_control
            with loop_control._LOCK:
                lease = DeviceLease(profile=config, serial=serial).acquire()
                try:
                    if loop_control.device_owners(config):
                        raise BusyError(f'{config}_device_busy: 检测到该窗口仍有未退出的执行进程')
                    if config == "tomoe1" and loop_control.read_control()['desired'] != 'paused':
                        raise BusyError('tomoe1_device_busy: 先暂停结界突破并确认进程退出')
                    rec = RunRecord(
                        task, mode, config, experimental,
                        chess_lineup=chess_lineup, serial=serial,
                    )
                    rec.device_lease = lease
                except Exception:
                    lease.release()
                    raise
            self._runs[rec.id] = rec

        if mode == "rule":
            t = threading.Thread(target=self._run_rule, args=(rec, oas_repo),
                                 daemon=True)
        elif mode == "native":
            t = threading.Thread(target=self._run_native,
                                 args=(rec, max_actions), daemon=True)
        else:
            t = threading.Thread(target=self._run_model,
                                 args=(rec, oas_repo, max_actions), daemon=True)
        rec.thread = t
        try:
            t.start()
        except Exception:
            rec.status='error';rec.finished=time.time()
            if rec.device_lease:rec.device_lease.release()
            raise
        return rec.to_dict()

    def stop(self, run_id):
        with self._lock:
            r = self._runs.get(run_id)
        if not r:
            return False
        r.stop_event.set()
        if r.status == "running":
            r.status = "stopping"
        return True

    def stop_task(self, task, config: str | None = None):
        stopped = []
        for r in self.active_for_task(task, config=config):
            self.stop(r.id)
            stopped.append(r.id)
        return stopped

    # ---- workers ----
    def _run_rule(self, rec: RunRecord, oas_repo):
        try:
            import os
            os.chdir(oas_repo)
            sys.path.insert(0, str(oas_repo))
            from script import Script
            rec.sink({"type": "start", "task": rec.task,
                      "name": task_name(rec.task), "mode": "rule",
                      "ts": time.time()})
            Script(rec.config).run(rec.task)
            rec.status = "done"
            rec.stats = {"reason": "rule task returned"}
        except Exception as exc:
            rec.status = "error"
            rec.stats = {"error": f"{type(exc).__name__}: {exc}"}
            rec.sink({"type": "error", "where": "rule",
                      "error": f"{type(exc).__name__}: {exc}",
                      "ts": time.time()})
        finally:
            rec.finished = time.time()
            rec.sink({"type": "done", "reason": rec.stats.get("reason",
                        rec.stats.get("error")), "ts": time.time()})

    def _run_model(self, rec: RunRecord, oas_repo, max_actions):
        try:
            from .isolated_model import run_isolated
            run_isolated(rec, oas_repo, max_actions)
        except Exception as exc:
            rec.status = 'error'
            rec.stats = {'error': f'{type(exc).__name__}: {exc}'}
            rec.sink({'type': 'error', 'error': rec.stats['error'], 'ts': time.time()})
        finally:
            if rec.status in ('running','stopping'):
                rec.status = 'error'
                rec.stats['error'] = 'worker_returned_without_terminal_result'
            child = rec.worker_process
            if child and child.poll() is None:
                rec.status='stopping'
                rec.stats['error']='worker_termination_unconfirmed: 仍持有设备锁，禁止新派发'
                def reap():
                    while child.poll() is None:time.sleep(.5)
                    rec.status='error';rec.finished=time.time()
                    if rec.device_lease:rec.device_lease.release();rec.device_lease=None
                threading.Thread(target=reap,daemon=True).start()
            else:
                rec.finished = time.time()
                if rec.task in ("KekkaiActivation", "KekkaiUtilize") and rec.status in ("finished", "done"):
                    try:
                        from . import schedules as _schedules_mod
                        _schedules_mod.sync_dynamic_next_run_from_stats(
                            rec.config,
                            rec.task,
                            rec.stats if isinstance(rec.stats, dict) else None,
                            run_id=rec.id,
                            finished_at=rec.finished,
                            oas_repo=oas_repo,
                        )
                    except Exception:
                        pass
                if rec.device_lease:
                    rec.device_lease.release()
                    rec.device_lease = None


class BusyError(Exception):
    pass


    def _run_native(self, rec: RunRecord, max_actions):
        # De-OAS worker: tomoe-ai venv + cwd=workspace, no OAS toolkit.
        try:
            from .isolated_model import run_isolated_native
            run_isolated_native(rec, max_actions)
        except Exception as exc:
            rec.status = "error"
            rec.stats = {"error": f"{type(exc).__name__}: {exc}", "backend": "standalone"}
            rec.sink({"type": "error", "error": rec.stats["error"], "ts": time.time()})
        finally:
            rec.finished = time.time()


class JobManager:
    """Background subprocess jobs (gate re-training)."""

    def __init__(self):
        self._jobs = {}

    def start_gate(self, oas_repo, logs_dir):
        job_id = uuid.uuid4().hex[:8]
        workspace = Path(__file__).resolve().parents[1]
        out_path = workspace / f"_job_{job_id}.log"
        from .isolated_model import _native_python, _resolve_script
        toolkit_py = Path(oas_repo) / "toolkit" / "python.exe"
        python = toolkit_py if toolkit_py.is_file() else _native_python()
        cmd = [str(python), "-B", str(_resolve_script(workspace / "tools" / "gate.py")),
               str(oas_repo), str(logs_dir)]
        proc = subprocess.Popen(cmd, stdout=open(out_path, "w"),
                                stderr=subprocess.STDOUT, cwd=workspace)
        self._jobs[job_id] = {"id": job_id, "kind": "gate", "proc": proc,
                              "out": str(out_path), "started": time.time()}
        return job_id

    def get(self, job_id):
        j = self._jobs.get(job_id)
        if not j:
            return None
        rc = j["proc"].poll()
        tail = ""
        try:
            with open(j["out"], "r", encoding="utf-8", errors="replace") as fh:
                tail = fh.read()[-2000:]
        except OSError:
            pass
        return {"id": job_id, "kind": j["kind"],
                "status": "running" if rc is None else
                          ("done" if rc == 0 else f"failed(rc={rc})"),
                "started": j["started"], "output_tail": tail}


run_manager = RunManager()
job_manager = JobManager()
