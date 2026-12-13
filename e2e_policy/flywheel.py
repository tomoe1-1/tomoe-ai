"""Scheduled training flywheel daemon for the End-to-End Visual + Liquid-CfC Policy.

Periodically checks `data/e2e_trajectories/` for newly recorded real gameplay
episodes, runs GPU training for the unified model + ready priority-task
specialists (`DraftDuel`, `WantedQuests`, `KekkaiUtilize`), evaluates on strict
episode-level holdouts, updates `models/e2e_policy/registry.json`, and writes
live heartbeat/progress JSON read by `server/training_status.py` for the
Tomoe Bot "自动学习" panel.

Usage:
    # Run as background scheduled flywheel (every 30 minutes):
    pythonw.exe -B -m e2e_policy.flywheel --interval 1800 --epochs 25 --device cuda

    # Run a single immediate cycle and exit:
    python.exe -B -m e2e_policy.flywheel --once --force --epochs 20 --device cuda
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import MODEL_ROOT, PRIORITY_TASKS, REGISTRY_PATH, TRAJECTORY_ROOT
from .dataset import discover_episodes

FLYWHEEL_STATUS_FILE = MODEL_ROOT / "flywheel_status.json"
FLYWHEEL_STATE_FILE = MODEL_ROOT / "flywheel_state.json"
FLYWHEEL_HISTORY_FILE = MODEL_ROOT / "flywheel_history.jsonl"
FLYWHEEL_LOG_FILE = MODEL_ROOT / "flywheel.log"
FLYWHEEL_LOCK_FILE = MODEL_ROOT / "flywheel.lock"
FLYWHEEL_TRIGGER_FILE = MODEL_ROOT / "TRIGGER"
FLYWHEEL_STOP_FILE = MODEL_ROOT / "STOP"

DEFAULT_INTERVAL_S = 1800  # 30 minutes
PIPELINE_VERSION = "v2-liveval-fixedweights-warmstart"
MULTI_MIN_NEW_LIVE_STEPS = 20


def _iso(ts: Optional[float]) -> Optional[str]:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds") if ts else None


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _log(msg: str, log_file: Path = FLYWHEEL_LOG_FILE) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass
    try:
        print(line, flush=True)
    except Exception:
        pass


def scan_trajectory_inventory(root: Path = TRAJECTORY_ROOT) -> dict:
    """Summarize all recorded episodes & compute global + per-task data fingerprints."""
    episodes = discover_episodes([root], tasks=None, include_unchanged=True)
    by_task: dict[str, dict] = {}
    sig_parts: list[str] = []
    task_sigs: dict[str, list[str]] = {}
    total_steps = 0
    live_steps = 0

    for ep in episodes:
        t = ep["task"]
        raw_n = len(ep["steps"])
        eff_n = sum(
            1 for s in ep["steps"]
            if not (s.get("kind") in ("click", "drag", "swipe") and s.get("changed") is False)
        )
        if eff_n == 0:
            continue
        total_steps += eff_n
        is_live = not ep["episode_id"].split("/", 1)[-1].startswith(("bootstrap", "vlm_"))
        if is_live:
            live_steps += eff_n
        info = by_task.setdefault(t, {"episodes": 0, "steps": 0, "live_episodes": 0, "live_steps": 0})
        info["episodes"] += 1
        info["steps"] += eff_n
        if is_live:
            info["live_episodes"] += 1
            info["live_steps"] += eff_n
        token = f"{ep['episode_id']}:{raw_n}:{eff_n}"
        sig_parts.append(token)
        task_sigs.setdefault(t, []).append(token)

    sig_parts.sort()
    fingerprint = hashlib.sha1((PIPELINE_VERSION + "|" + "|".join(sig_parts)).encode("utf-8")).hexdigest()[:16]
    task_fingerprints = {
        t: hashlib.sha1((PIPELINE_VERSION + "|" + "|".join(sorted(parts))).encode("utf-8")).hexdigest()[:16]
        for t, parts in task_sigs.items()
    }
    return {
        "fingerprint": fingerprint,
        "pipeline_version": PIPELINE_VERSION,
        "task_fingerprints": task_fingerprints,
        "total_episodes": sum(v["episodes"] for v in by_task.values()),
        "total_steps": total_steps,
        "live_steps": live_steps,
        "tasks_count": len(by_task),
        "by_task": by_task,
    }


def _pid_is_flywheel(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        import psutil

        proc = psutil.Process(int(pid))
        if not proc.is_running():
            return False
        name = (proc.name() or "").lower()
        cmd = " ".join(proc.cmdline() or []).lower()
        return name.startswith("python") and "e2e_policy.flywheel" in cmd
    except Exception:
        return False


def acquire_lock(lock_file: Path = FLYWHEEL_LOCK_FILE) -> bool:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if lock_file.is_file():
        try:
            old_pid = int(lock_file.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid() and _pid_is_flywheel(old_pid):
                return False
        except Exception:
            pass
    lock_file.write_text(str(os.getpid()), encoding="utf-8")
    return True


def release_lock(lock_file: Path = FLYWHEEL_LOCK_FILE) -> None:
    try:
        if lock_file.is_file() and lock_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_file.unlink()
    except Exception:
        pass


class E2EFlywheel:
    """Background scheduled trainer for the End-to-End Visual + Liquid-CfC policy."""

    def __init__(
        self,
        *,
        interval_s: int = DEFAULT_INTERVAL_S,
        epochs: int = 25,
        batch_size: int = 8,
        seq_len: int = 8,
        device_str: Optional[str] = None,
        trajectory_root: Path = TRAJECTORY_ROOT,
        model_root: Path = MODEL_ROOT,
    ):
        self.interval_s = max(60, int(interval_s))
        self.epochs = max(1, int(epochs))
        self.batch_size = max(1, int(batch_size))
        self.seq_len = max(1, int(seq_len))
        self.device_str = device_str
        self.trajectory_root = Path(trajectory_root)
        self.model_root = Path(model_root)
        self.status_file = self.model_root / "flywheel_status.json"
        self.state_file = self.model_root / "flywheel_state.json"
        self.history_file = self.model_root / "flywheel_history.jsonl"
        self.log_file = self.model_root / "flywheel.log"
        self.registry_path = self.model_root / "registry.json"
        self.trigger_file = self.model_root / "TRIGGER"
        self.stop_file = self.model_root / "STOP"

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._state_data = _load_json(self.state_file, {}) or {}
        self._cycles = int(self._state_data.get("cycles") or 0)
        self._status: dict = {
            "pid": os.getpid(),
            "engine": "e2e_visual_cfc",
            "state": "starting",
            "phase": "starting",
            "phase_label": "启动中",
            "progress": 0.02,
            "interval": self.interval_s,
            "cycle": self._cycles,
            "snapshot": None,
            "started_ts": None,
            "finished_ts": None,
            "next_cycle_ts": None,
            "last_seconds": self._state_data.get("last_seconds"),
            "last_event": "started",
            "error": None,
            "note": "",
            "inventory": {},
            "last_result": self._state_data.get("last_result") or {},
        }

    def _write_status(self, **updates) -> None:
        with self._lock:
            now = time.time()
            self._status.update(updates)
            self._status["pid"] = os.getpid()
            self._status["heartbeat_ts"] = now
            self._status["heartbeat_at"] = _iso(now)
            self._status["updated_ts"] = now
            self._status["updated_at"] = _iso(now)
            if self._status.get("started_ts"):
                self._status["started_at"] = _iso(self._status["started_ts"])
            if self._status.get("finished_ts"):
                self._status["finished_at"] = _iso(self._status["finished_ts"])
            if self._status.get("next_cycle_ts"):
                self._status["next_cycle_at"] = _iso(self._status["next_cycle_ts"])
            _atomic_write_json(self.status_file, dict(self._status))

    def _save_state(self) -> None:
        self._state_data["cycles"] = self._cycles
        self._state_data["updated_at"] = _iso(time.time())
        _atomic_write_json(self.state_file, self._state_data)

    def _heartbeat_loop(self) -> None:
        while not self._stop_evt.wait(5.0):
            try:
                self._write_status()
            except Exception:
                pass

    def _consume_trigger(self) -> bool:
        if self.trigger_file.is_file():
            try:
                self.trigger_file.unlink()
            except Exception:
                pass
            return True
        return False

    def run_cycle(self, *, force: bool = False) -> dict:
        t0 = time.time()
        self._write_status(
            state="running",
            phase="checking",
            phase_label="扫描实机与冷启动轨迹",
            progress=0.04,
            started_ts=t0,
            finished_ts=None,
            error=None,
        )

        inv = scan_trajectory_inventory(self.trajectory_root)
        snap_label = f"E2E视觉CfC · {inv['tasks_count']}任务 · {inv['total_steps']}步"
        last_fp = self._state_data.get("last_fingerprint")
        has_registry_multi = (self.model_root / "multi" / "checkpoint.pt").is_file()

        if inv["total_steps"] == 0:
            self._write_status(
                state="waiting",
                phase="waiting",
                phase_label="等待实机轨迹",
                progress=0.0,
                finished_ts=time.time(),
                next_cycle_ts=time.time() + self.interval_s,
                last_event="skip",
                snapshot=snap_label,
                inventory=inv,
                note="尚无端到端视觉轨迹，等待协同对弈/悬赏/蹭卡实机录制",
            )
            return {"skipped": True, "reason": "no_trajectories"}

        version_changed = self._state_data.get("pipeline_version") != PIPELINE_VERSION

        # If data & pipeline version haven't changed since last trained cycle and model exists, skip GPU work
        if not force and not version_changed and last_fp == inv["fingerprint"] and has_registry_multi:
            now = time.time()
            _log(f"cycle skip: no new trajectory data ({inv['total_steps']} steps, fp={inv['fingerprint']})", self.log_file)
            self._write_status(
                state="waiting",
                phase="waiting",
                phase_label="等待下一轮",
                progress=0.0,
                finished_ts=now,
                next_cycle_ts=now + self.interval_s,
                last_event="skip",
                snapshot=snap_label,
                inventory=inv,
            )
            return {"skipped": True, "reason": "no_new_data"}

        # Build incremental job list:
        # 1) Retrain unified `multi` when forced, missing, pipeline upgraded, or >=20 new live steps arrived.
        # 2) Retrain only specialists whose own task fingerprint changed (and meet strict live-sample gates
        #    so tiny/bootstrap-only tasks never create overfit poison checkpoints).
        prev_task_fps = dict(self._state_data.get("task_fingerprints") or {})
        prev_multi_live = int(self._state_data.get("last_multi_live_steps") or 0)

        jobs: list[tuple[str, Optional[list[str]]]] = []
        need_multi = (
            force
            or not has_registry_multi
            or version_changed
            or (inv["live_steps"] - prev_multi_live) >= MULTI_MIN_NEW_LIVE_STEPS
        )
        if need_multi:
            jobs.append(("multi", None))

        eligible_specialists: list[str] = []
        for pt in PRIORITY_TASKS:
            tinfo = inv["by_task"].get(pt)
            if tinfo and tinfo["live_episodes"] >= 3 and tinfo["live_steps"] >= 20:
                eligible_specialists.append(pt)
        other_specialists = sorted(
            (
                (t, info)
                for t, info in inv["by_task"].items()
                if t not in eligible_specialists
                and not t.startswith("_")
                and t != "Chess"
                and info["live_episodes"] >= 6
                and info["live_steps"] >= 80
            ),
            key=lambda kv: -kv[1]["live_steps"],
        )
        for t, _ in other_specialists:
            eligible_specialists.append(t)

        task_fps = inv.get("task_fingerprints") or {}
        for t in eligible_specialists:
            ckpt_exists = (self.model_root / t / "checkpoint.pt").is_file()
            if force or version_changed or not ckpt_exists or prev_task_fps.get(t) != task_fps.get(t):
                jobs.append((t, [t]))

        if not jobs:
            now = time.time()
            _log(
                f"cycle skip: delta live steps below threshold ({inv['live_steps'] - prev_multi_live} < {MULTI_MIN_NEW_LIVE_STEPS})",
                self.log_file,
            )
            self._write_status(
                state="waiting",
                phase="waiting",
                phase_label="等待下一轮",
                progress=0.0,
                finished_ts=now,
                next_cycle_ts=now + self.interval_s,
                last_event="skip",
                snapshot=snap_label,
                inventory=inv,
            )
            return {"skipped": True, "reason": "delta_below_threshold"}

        self._cycles += 1
        cycle_no = self._cycles
        _log(
            f"cycle {cycle_no}: start E2E Visual+CfC incremental training jobs={[k for k, _ in jobs]} | "
            f"eps={inv['total_episodes']} steps={inv['total_steps']} (live={inv['live_steps']}) fp={inv['fingerprint']}",
            self.log_file,
        )

        # Share decoded 512x288 uint8 RGB cache across all jobs in this cycle + prepare live replay pool
        shared_frame_cache: dict = {}
        all_episodes = discover_episodes([self.trajectory_root], tasks=None, include_unchanged=True)
        try:
            from .shadow import aggregate_shadow_for_gate
            shadow_agg = aggregate_shadow_for_gate(
                root=self.trajectory_root,
                registry_path=self.registry_path,
                ckpt_since_hours=72.0,
                fallback_since_hours=24.0,
                min_shadow_steps=60,
            )
        except Exception:
            shadow_agg = {"tasks": {}, "multi": {}, "overall": {}}

        results: dict[str, dict] = {}
        try:
            total_jobs = len(jobs)
            for j_idx, (m_key, t_list) in enumerate(jobs):
                if self._stop_evt.is_set() or self.stop_file.is_file():
                    break
                base_p = 0.08 + 0.80 * (j_idx / max(1, total_jobs))
                span_p = 0.80 / max(1, total_jobs)
                is_specialist = m_key != "multi"
                multi_ckpt = self.model_root / "multi" / "checkpoint.pt"
                init_from = multi_ckpt if (is_specialist and multi_ckpt.is_file()) else None
                job_epochs = min(self.epochs, 15) if init_from is not None else self.epochs

                def _on_ep(ep_i: int, ep_tot: int, row: dict, _k=m_key, _bp=base_p, _sp=span_p) -> None:
                    frac = ep_i / max(1, ep_tot)
                    self._write_status(
                        state="running",
                        phase="train",
                        phase_label=f"训练 {_k} ({ep_i}/{ep_tot})",
                        progress=round(min(0.92, _bp + _sp * frac), 3),
                        cycle=cycle_no,
                        snapshot=snap_label,
                        inventory=inv,
                        note=(
                            f"正在 RTX GPU 上训练端到端视觉+CfC ({_k}) · "
                            f"第 {ep_i}/{ep_tot} 轮 · 60px命中 {row['val_hit_60px']*100:.1f}% · "
                            f"中位误差 {row.get('val_median_px_err', 0.0):.1f}px"
                        ),
                    )

                self._write_status(
                    state="running",
                    phase="train",
                    phase_label=f"训练 {m_key} (0/{job_epochs})",
                    progress=round(base_p, 3),
                    cycle=cycle_no,
                    snapshot=snap_label,
                    inventory=inv,
                )
                import torch
                from .train import train_e2e_policy

                sh_metrics = (
                    (shadow_agg.get("tasks") or {}).get(m_key)
                    if m_key != "multi"
                    else (shadow_agg.get("multi") or shadow_agg.get("overall"))
                )
                rep = train_e2e_policy(
                    tasks=t_list,
                    trajectory_root=self.trajectory_root,
                    output_dir=self.model_root / m_key,
                    model_key=m_key,
                    epochs=job_epochs,
                    batch_size=self.batch_size,
                    seq_len=self.seq_len,
                    device_str=self.device_str,
                    registry_path=self.registry_path,
                    init_from=init_from,
                    replay_episodes=all_episodes if init_from is not None else None,
                    replay_ratio=0.2 if init_from is not None else 0.0,
                    shared_frame_cache=shared_frame_cache,
                    shadow_metrics=sh_metrics,
                    require_live_shadow=True,
                    keep_best_existing=(not version_changed),
                    on_epoch=_on_ep,
                )
                results[m_key] = rep
                if m_key != "multi" and m_key in task_fps:
                    prev_task_fps[m_key] = task_fps[m_key]
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            shared_frame_cache.clear()
            gc.collect()

            elapsed = round(time.time() - t0, 1)
            multi_rep = results.get("multi") or {}
            if multi_rep:
                mv = multi_rep.get("best_val") or {}
                bench = multi_rep.get("benchmark") or {}
            else:
                # Incremental specialist-only cycle: pull latest multi metrics from registry
                reg_now = _load_json(self.registry_path, {}) or {}
                m_entry = (reg_now.get("models") or {}).get("multi") or {}
                mv = m_entry.get("val_metrics") or {}
                bench = m_entry.get("benchmark") or {}
            any_promoted = any(bool(r.get("promoted")) for r in results.values())
            decision = "promote" if any_promoted else "keep_current"

            hist_row = {
                "ts": _iso(time.time()),
                "cycle": cycle_no,
                "run_id": f"e2e-cycle-{cycle_no:04d}",
                "snapshot": snap_label,
                "top1": mv.get("action_acc"),
                "macro_top1": mv.get("coord_hit_60px"),
                "precision_at_conf": mv.get("coord_hit_40px"),
                "coverage_at_conf": round(
                    sum(1 for r in results.values() if r.get("promoted")) / max(1, len(results)),
                    4,
                ),
                "median_px_err": mv.get("median_px_err"),
                "latency_ms": bench.get("latency_ms_per_step"),
                "peak_vram_mb": bench.get("peak_vram_mb"),
                "certified": any_promoted,
                "eligible": any_promoted,
                "promoted": any_promoted,
                "decision": decision,
                "seconds": elapsed,
                "jobs": {
                    k: {
                        "action_acc": (v.get("best_val") or {}).get("action_acc"),
                        "macro_action_acc": (v.get("best_val") or {}).get("macro_action_acc"),
                        "coord_hit_60px": (v.get("best_val") or {}).get("coord_hit_60px"),
                        "median_px_err": (v.get("best_val") or {}).get("median_px_err"),
                        "replaced_existing": bool(v.get("replaced_existing", True)),
                        "warm_started": bool(v.get("warm_started", False)),
                        "promoted": bool(v.get("promoted")),
                        "gate_reasons": v.get("gate_reasons") or [],
                        "shadow_scope": (v.get("shadow_metrics") or {}).get("shadow_scope"),
                        "shadow_steps": (v.get("shadow_metrics") or {}).get("spatial_steps"),
                        "shadow_hit60": (
                            (v.get("shadow_metrics") or {}).get("changed_true_hit60")
                            if (v.get("shadow_metrics") or {}).get("changed_true_hit60") is not None
                            else (v.get("shadow_metrics") or {}).get("hit60")
                        ),
                    }
                    for k, v in results.items()
                },
            }
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with self.history_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(hist_row, ensure_ascii=False) + "\n")

            self._state_data["last_fingerprint"] = inv["fingerprint"]
            self._state_data["pipeline_version"] = PIPELINE_VERSION
            self._state_data["task_fingerprints"] = prev_task_fps
            if "multi" in results:
                self._state_data["last_multi_live_steps"] = inv["live_steps"]
            self._state_data["last_seconds"] = elapsed
            self._state_data["last_result"] = hist_row
            self._save_state()

            now = time.time()
            self._write_status(
                state="waiting",
                phase="waiting",
                phase_label="等待下一轮",
                progress=0.0,
                cycle=cycle_no,
                finished_ts=now,
                next_cycle_ts=now + self.interval_s,
                last_seconds=elapsed,
                last_event="cycle_done",
                snapshot=snap_label,
                inventory=inv,
                last_result=hist_row,
                error=None,
            )
            _log(
                f"cycle {cycle_no}: done in {elapsed}s | decision={decision} "
                f"act_acc={mv.get('action_acc')} hit60={mv.get('coord_hit_60px')} "
                f"med_err={mv.get('median_px_err')}px",
                self.log_file,
            )
            return {"ok": True, "cycle": cycle_no, "result": hist_row}

        except Exception as exc:
            elapsed = round(time.time() - t0, 1)
            err_msg = f"{type(exc).__name__}: {exc}"
            _log(f"cycle {cycle_no}: FAILED ({elapsed}s): {err_msg}", self.log_file)
            now = time.time()
            self._write_status(
                state="waiting",
                phase="waiting",
                phase_label="等待下一轮",
                progress=0.0,
                finished_ts=now,
                next_cycle_ts=now + self.interval_s,
                last_event="failed",
                error=err_msg[:400],
            )
            return {"ok": False, "error": err_msg}

    def run_forever(self, *, once: bool = False, force_first: bool = False) -> None:
        hb = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb.start()
        _log(
            f"e2e flywheel started (pid={os.getpid()}, interval={self.interval_s}s, "
            f"epochs={self.epochs}, device={self.device_str or 'auto'})",
            self.log_file,
        )
        try:
            first = True
            while not self._stop_evt.is_set():
                if self.stop_file.is_file():
                    try:
                        self.stop_file.unlink()
                    except Exception:
                        pass
                    break
                triggered = self._consume_trigger()
                self.run_cycle(force=(force_first and first) or triggered)
                first = False
                if once:
                    break
                deadline = time.time() + self.interval_s
                while time.time() < deadline and not self._stop_evt.is_set():
                    if self.stop_file.is_file() or self.trigger_file.is_file():
                        break
                    time.sleep(1.0)
        finally:
            self._stop_evt.set()
            hb.join(timeout=1.5)
            self._write_status(state="stopped", phase="stopped", phase_label="已停止", progress=0.0)
            _log("e2e flywheel stopped", self.log_file)


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheduled E2E Visual + Liquid-CfC training flywheel")
    ap.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_S, help="Seconds between checks (default 1800)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--once", action="store_true", help="Run a single cycle and exit")
    ap.add_argument("--force", action="store_true", help="Force training even if fingerprint unchanged")
    args = ap.parse_args()

    if not acquire_lock():
        print("E2E flywheel already running; exiting.", flush=True)
        return
    try:
        fw = E2EFlywheel(
            interval_s=args.interval,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device_str=args.device,
        )
        fw.run_forever(once=args.once, force_first=args.force)
    finally:
        release_lock()


if __name__ == "__main__":
    main()
