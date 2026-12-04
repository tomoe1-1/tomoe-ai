"""Continuous action training: CfC primary, isolated and shadow-only.

Log-only BY DESIGN — reads log files and writes datasets/experiments, never
touches the emulator, so it is safe to run while the user's OAS is active.

Current default: training/liquid/auto_config.json. Complete successful task
inputs are deduplicated; new data runs the CfC/GRU/MLP comparison in the
isolated liquid environment. No default cycle publishes serving weights,
refreshes execution readiness or deletes datasets/experiments.

The legacy implementation below is retained for historical audit only:
  1. fingerprint the log directory (name -> size+mtime)
  2. if changed (or --force): freeze a read-only snapshot
  3. run tools/liquid_experiment.py (policy trainer only: liquid CfC).
     Vision, OCR and page-recognition trainers are not invoked here.
  4. compare the CfC candidate against MLP/GRU/incumbent in that isolated run
  5. never promote and never set execute=true; decision stays
     continue_read_only_shadow. models/ and live.py are untouched.

The old loop overwrote models/model_v2 before deciding whether to promote and
reused model_vN names for snapshots; both are fixed here.

Usage:
    python tools/autotrain.py --once
    python tools/autotrain.py --interval 21600
    python tools/autotrain.py --status
"""
import json
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_status import start_heartbeat, update_status, write_status

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
LOCK = WORKSPACE / "models" / "autotrain.lock"
MODEL_DIR = WORKSPACE / "models"
DATASET_DIR = WORKSPACE / "datasets"
EXPERIMENT_DIR = WORKSPACE / "experiments"
DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
PYTHON = Path(sys.executable)
# Policy trainer only. Isolated liquid venv (torch/ncps); not used for vision.
LIQUID_PYTHON = WORKSPACE / "training" / "liquid" / ".venv" / "Scripts" / "python.exe"
STATE = MODEL_DIR / "autotrain_state.json"
HISTORY = MODEL_DIR / "history.jsonl"
LOG = MODEL_DIR / "autotrain.log"
DEFAULT_INTERVAL = 6 * 3600
KEEP_EXPERIMENTS = 20
KEEP_SNAPSHOTS = 20
# Windows: child runs (experiment.py / task_readiness.py) must never allocate
# a visible console — with a hidden parent this is a no-op, but if the parent
# ever runs without a console the child would pop a black window every cycle.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_INSTANCE_MUTEX = None


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    try:
        print(line, flush=True)
    except Exception:
        # stdout pipe may be gone (launcher session ended); the file log
        # below is the durable record. Never die on a print.
        pass
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time()) \
        .isoformat(timespec="seconds")


def _mark_waiting(interval: int, **fields):
    """Record that the flywheel is sleeping until the next cycle."""
    ts = time.time()
    payload = {
        "state": "waiting",
        "phase": "waiting",
        "phase_label": "等待下一轮",
        "finished_at": datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
        "finished_ts": ts,
        "next_cycle_at": datetime.fromtimestamp(ts + interval)
        .isoformat(timespec="seconds"),
        "next_cycle_ts": ts + interval,
        "heartbeat_at": datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
        "heartbeat_ts": ts,
        "interval": interval,
    }
    payload.update(fields)
    update_status(**payload)


LOG_GLOB_PATTERNS = ("*_tomoe*.txt", "*_chess.txt")


def fingerprint(logs_dirs) -> dict:
    """Fingerprint one or more log directories.

    Each monitored pattern (*_tomoe*.txt, *_chess.txt) contributes its
    (size, mtime); keys are prefixed with the directory name so two source
    dirs can never collide even if they hold identically named files.
    """
    if isinstance(logs_dirs, (str, Path)):
        logs_dirs = [logs_dirs]
    fp = {}
    for logs_dir in logs_dirs:
        for pat in LOG_GLOB_PATTERNS:
            for p in sorted(Path(logs_dir).glob(pat)):
                try:
                    st = p.stat()
                    fp[f"{Path(logs_dir).name}/{p.name}"] = [st.st_size, int(st.st_mtime)]
                except OSError:
                    pass
    return fp


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"cycles": 0, "last_fingerprint": {}, "current_run": None,
            "best_macro": 0.0, "best_certified": 0}


def save_state(state: dict):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1),
                     encoding="utf-8")


def prune(root: Path, keep: int, prefix: str):
    dirs = sorted((p for p in root.glob(prefix + "*") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    for old in dirs[:-keep] if len(dirs) > keep else []:
        try:
            shutil.rmtree(old)
        except OSError:
            pass


def _logs_arg(logs_dirs) -> str:
    """Join multiple log dirs into a single --logs value (dir1;dir2;...)."""
    if isinstance(logs_dirs, (str, Path)):
        return str(logs_dirs)
    return ";".join(str(d) for d in logs_dirs)


def _run_legacy_cycle(oas_repo: Path, logs_dirs, state: dict, force=False,
                      interval: int = DEFAULT_INTERVAL) -> bool:
    """Historical path; the automatic scheduler no longer calls this."""
    checked = time.time()
    update_status(state="starting", phase="checking", phase_label="检查新日志",
                  last_event="checking", started_at=_iso(checked),
                  started_ts=checked, next_cycle_at=None, next_cycle_ts=None,
                  error=None, interval=interval, skipped=False)

    fp = fingerprint(logs_dirs)
    if fp == state.get("last_fingerprint") and not force:
        log("no new log data — skipping (use --force to override)")
        _mark_waiting(interval, cycle=state.get("cycles"),
                      last_event="no_new_data", skipped=True, error=None)
        return False

    cycle = int(state.get("cycles", 0)) + 1
    run_id = f"run-cycle{cycle:04d}-{datetime.now():%Y%m%d-%H%M%S}"
    started = time.time()
    update_status(state="running", phase="experiment", phase_label="启动实验",
                  cycle=cycle, run_id=run_id, started_at=_iso(started),
                  started_ts=started, finished_at=None, finished_ts=None,
                  next_cycle_at=None, next_cycle_ts=None,
                  last_event="cycle_start", skipped=False, error=None,
                  interval=interval, progress=0.03)
    log(f"cycle {cycle}: liquid CfC policy experiment {run_id} (no promote)")
    t0 = time.time()
    if not LIQUID_PYTHON.is_file():
        err = f"liquid venv missing: {LIQUID_PYTHON}"
        log(f"cycle {cycle}: {err} — current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id,
                      last_event="failed", skipped=False, error=err)
        return False
    cmd = [str(LIQUID_PYTHON), "-B", str(WORKSPACE / "tools" / "liquid_experiment.py"),
           "--task", "RyouToppa", "--run-id", run_id,
           "--logs", _logs_arg(logs_dirs)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=3600, encoding="utf-8",
                              errors="replace", creationflags=_NO_WINDOW)
    except subprocess.TimeoutExpired:
        log(f"cycle {cycle}: experiment timed out (3600s) — current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id,
                      last_event="timeout", skipped=False,
                      error="experiment timed out (3600s)")
        return False

    run_dir = EXPERIMENT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train.log").write_text(
        (proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""),
        encoding="utf-8")
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()
        err = f"experiment FAILED rc={proc.returncode}: {' | '.join(tail[-3:])}"
        log(f"cycle {cycle}: experiment FAILED rc={proc.returncode} — "
            f"current model kept; {' | '.join(tail[-3:])}")
        _mark_waiting(interval, cycle=cycle, run_id=run_id,
                      last_event="failed", skipped=False, error=err)
        return False

    try:
        r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    except Exception as exc:
        log(f"cycle {cycle}: result.json unreadable ({exc}) — current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id,
                      last_event="failed", skipped=False,
                      error=f"result.json unreadable: {exc}")
        return False

    if r.get("deployment") is None or "cfc" not in (r.get("models") or {}):
        err = "result.json is not a liquid CfC policy experiment; refusing promote"
        log(f"cycle {cycle}: {err} — current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id,
                      last_event="failed", skipped=False, error=err)
        return False
    dep = r["deployment"]
    m = r["models"]["cfc"]["metrics"]["test"]
    cur = ((r.get("incumbent") or {}).get("metrics") or {}).get("test") or {}
    g = r.get("cfc_gate") or {}
    seconds = round(time.time() - t0, 1)
    decision = dep.get("decision") or "continue_read_only_shadow"
    log(f"cycle {cycle}: cfc test top1 {m['top1'] * 100:.1f}% "
        f"prec@0.85 {m['precision_at_conf'] * 100:.1f}% "
        f"cov {m['coverage_at_conf'] * 100:.1f}% | "
        f"incumbent top1 {cur.get('top1', 0) * 100:.1f}% | "
        f"certified {g.get('certified', 0)}/{g.get('eligible', 0)} eligible | "
        f"{decision} execute={dep.get('execute')} ({seconds:.0f}s)")

    # Shadow-only: never promote liquid weights into models/.
    if dep.get("execute") or dep.get("promoted") or decision == "promote":
        log(f"cycle {cycle}: refusing promotion; liquid trainer is shadow-only")
    promoted = False
    r = dict(r)
    r["promotion"] = {"decision": decision, "promoted": False}
    r["snapshot_id"] = r.get("snapshot_id")
    state["cycles"] = cycle
    state["last_fingerprint"] = fp
    save_state(state)

    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "cycle": cycle, "run_id": run_id,
        "snapshot": r["snapshot_id"],
        "top1": m["top1"], "macro_top1": m["macro_top1"],
        "precision_at_conf": m["precision_at_conf"],
        "coverage_at_conf": m["coverage_at_conf"],
        "current_top1": cur.get("top1"),
        "current_macro": cur.get("macro_top1"),
        "certified": g.get("certified"), "eligible": g.get("eligible"),
        "promoted": promoted,
        "decision": r["promotion"]["decision"],
        "seconds": seconds,
    }
    with open(HISTORY, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    _mark_waiting(
        interval, cycle=cycle, run_id=run_id,
        last_event="cycle_done", skipped=False, error=None,
        snapshot=r["snapshot_id"], decision=r["promotion"]["decision"],
        promoted=promoted, seconds=seconds,
        metrics={
            "top1": m["top1"], "macro_top1": m["macro_top1"],
            "precision_at_conf": m["precision_at_conf"],
            "coverage_at_conf": m["coverage_at_conf"],
            "current_top1": cur.get("top1"),
            "current_macro_top1": cur.get("macro_top1"),
        },
        certified=g.get("certified"), eligible=g.get("eligible"),
        last_result=record)

    prune(EXPERIMENT_DIR, KEEP_EXPERIMENTS, "run-")
    prune(DATASET_DIR, KEEP_SNAPSHOTS, "snap-")

    _refresh_readiness()
    return True


def _cfc_record(result, cycle, seconds=None, reused=False):
    metrics = result["models"]["cfc"]["metrics"]["test"]
    current = (result.get("incumbent") or {}).get("metrics", {}).get("test", {})
    gate = result["cfc_gate"]
    return {
        "ts": _iso(), "cycle": cycle, "run_id": result["run_id"],
        "snapshot": result["snapshot_id"], "model": "cfc", "task": result["task"],
        "top1": metrics["top1"], "macro_top1": metrics["macro_top1"],
        "precision_at_conf": metrics["precision_at_conf"],
        "coverage_at_conf": metrics["coverage_at_conf"],
        "current_top1": current.get("top1"), "current_macro": current.get("macro_top1"),
        "certified": gate["certified"], "eligible": gate["eligible"],
        # Compatible with the existing dashboard: serving model is always kept.
        "promoted": False, "decision": "keep_current", "execute": False,
        "training_decision": result["deployment"]["decision"],
        "mode": "shadow_only", "seconds": seconds, "reused": reused,
        "trained_at": result["created_at"],
    }


def _remember_cfc(state, result, identity, record):
    previous = dict(state.get("liquid_training") or {})
    previous.update({
        "schema_version": 1, "primary_model": "cfc", "task": result["task"],
        "last_identity": identity, "last_run": result["run_id"],
        "last_snapshot": result["snapshot_id"],
        "candidate_checkpoint": f"experiments/{result['run_id']}/cfc",
        "offline_checks_passed": result["deployment"]["offline_checks_passed"],
        "mode": "shadow_only", "execute": False, "promoted": False,
        "last_result": record,
    })
    state["liquid_training"] = previous
    save_state(state)
    with HISTORY.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=False) + "\n")


def _cfc_waiting(interval, result, record, skipped, event):
    _mark_waiting(
        interval, cycle=record["cycle"], run_id=result["run_id"],
        last_event=event, skipped=skipped, error=None, progress=0.0,
        model="cfc", primary_model="cfc", training_task=result["task"],
        mode="shadow_only", execute=False, promoted=False,
        snapshot=result["snapshot_id"], decision="keep_current",
        training_decision=result["deployment"]["decision"],
        candidate_checkpoint=f"experiments/{result['run_id']}/cfc",
        metrics=result["models"]["cfc"]["metrics"]["test"],
        certified=record["certified"], eligible=record["eligible"], last_result=record)


def _remember_batch(state, result, interval, seconds=None, adopted=False):
    rows = [row for row in result["tasks"] if row["status"] in ("trained", "reused")]
    count = sum(row.get("metrics", {}).get("n", 0) for row in rows)
    def average(key):
        values = [row["metrics"][key] for row in rows if key in row.get("metrics", {})]
        return sum(values) / len(values) if values else None
    record = {"ts": _iso(), "cycle": state.get("cycles", 0), "run_id": result["run_id"],
              "snapshot": result["snapshot_id"], "model": "cfc", "task": "all",
              "instance": result["instance"],
              "top1": (sum(row["metrics"].get("top1", 0) * row["metrics"].get("n", 0)
                           for row in rows) / count if count else None),
              "macro_top1": average("top1"), "precision_at_conf": average("precision_at_conf"),
              "coverage_at_conf": average("coverage_at_conf"), "test_steps": count,
              "certified": sum(bool(row.get("offline_checks_passed")) for row in rows),
              "eligible": sum(bool(row.get("offline_checks_passed")) for row in rows),
              "counts": result["counts"], "promoted": False, "execute": False,
              "decision": "keep_current", "seconds": seconds, "adopted": adopted}
    batches = dict(state.get("liquid_batches") or {})
    batches[result["instance"]] = {
        "last_run": result["run_id"], "counts": result["counts"],
        "initial_adopted": True, "last_result": record,
        "checkpoints": {row["task"]: row["checkpoint"] for row in rows},
        "mode": "shadow_only", "execute": False, "promoted": False,
    }
    state["liquid_batches"] = batches
    save_state(state)
    with HISTORY.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    _mark_waiting(interval, cycle=record["cycle"], run_id=result["run_id"],
                  primary_model="cfc", model="cfc", training_task="all",
                  training_instance=result["instance"], training_tasks=[row["task"] for row in rows],
                  mode="shadow_only", execute=False, promoted=False, error=None,
                  last_event="batch_adopted" if adopted else "cycle_done", skipped=adopted,
                  snapshot=result["snapshot_id"], decision="keep_current", last_result=record,
                  batch_counts=result["counts"], progress=0.0)


def run_multitask_cycle(config, logs_dirs, state, force=False, interval=DEFAULT_INTERVAL):
    """Instance-scoped task queue; no task borrows another instance's labels."""
    from tools import liquid_auto
    scope = config["training_scope"]
    instance = scope["instance"]
    initial = scope.get("initial_batch")
    previous = (state.get("liquid_batches") or {}).get(instance, {})
    if initial and not previous.get("initial_adopted") and not force:
        path = EXPERIMENT_DIR / initial / "result.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            if (result.get("finished_at") and result.get("instance") == instance
                    and result.get("primary_model") == "cfc"
                    and result.get("execute") is False and result.get("promoted") is False
                    and result.get("counts", {}).get("pending", 1) == 0):
                _remember_batch(state, result, interval, adopted=True)
                log(f"no new log data — adopted completed {instance} multi-task batch {initial}")
                return False
        # The explicitly requested initial batch is managed independently until
        # completion. Do not start a duplicate while that known job is in flight.
        log(f"no new log data — waiting for requested multi-task batch {initial}")
        _mark_waiting(interval, primary_model="cfc", training_task="all",
                      training_instance=instance, run_id=initial, last_event="batch_in_progress",
                      skipped=True, error=None, execute=False, promoted=False)
        return False
    liquid_auto.select_snapshot(config, logs_dirs)  # Freeze fresh expert logs before archival selection.
    cycle = int(state.get("cycles", 0)) + 1
    run_id = f"liquid-{instance}-batch-cycle{cycle:04d}-{datetime.now():%Y%m%d-%H%M%S}"
    tasks = scope["tasks"] if scope["tasks"] == "all" else ",".join(scope["tasks"])
    command = [config["python"], "-B", str(WORKSPACE / "tools" / "liquid_batch.py"),
               "--instance", instance, "--tasks", tasks, "--run-id", run_id]
    if force:
        command.append("--force")
    started = time.time()
    update_status(state="running", phase="experiment", phase_label=f"{instance} 多任务 CfC 训练",
                  primary_model="cfc", training_task="all", training_instance=instance,
                  run_id=run_id, cycle=cycle, started_at=_iso(started), started_ts=started,
                  next_cycle_at=None, next_cycle_ts=None, error=None, execute=False, promoted=False)
    log(f"cycle {cycle}: frozen-snapshot experiment {run_id} (instance={instance}, tasks=all)")
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          cwd=str(WORKSPACE), timeout=10800, creationflags=_NO_WINDOW)
    directory = EXPERIMENT_DIR / run_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "train.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        log(f"cycle {cycle}: experiment FAILED multi-task rc={proc.returncode}")
        _mark_waiting(interval, last_event="failed", run_id=run_id, skipped=False,
                      error="multi-task CfC batch failed; serving models kept")
        return False
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if (result.get("instance") != instance or result.get("primary_model") != "cfc"
            or result.get("execute") is not False or result.get("promoted") is not False):
        raise ValueError("incompatible or executing multi-task training result")
    if result["counts"]["trained"]:
        state["cycles"] = cycle
    seconds = round(time.time() - started, 1)
    _remember_batch(state, result, interval, seconds=seconds)
    log(f"cycle {cycle}: cand {instance} multi-task CfC | keep_current ({seconds:.0f}s)")
    return bool(result["counts"]["trained"])


def run_cycle(oas_repo: Path, logs_dirs, state: dict, force=False,
              interval: int = DEFAULT_INTERVAL) -> bool:
    """Default automatic cycle. Never falls back to the publishing legacy path."""
    from tools import liquid_auto

    config = liquid_auto.load_config()
    if config.get("training_scope") and config["enabled"]:
        return run_multitask_cycle(config, logs_dirs, state, force, interval)
    update_status(state="starting", phase="checking", phase_label="检查 CfC 专家序列",
                  primary_model="cfc", model="cfc", training_task=config["task"],
                  mode="shadow_only", execute=False, promoted=False,
                  next_cycle_at=None, next_cycle_ts=None, error=None, skipped=False)
    if not config["enabled"]:
        log("no new log data — CfC automatic training is disabled")
        _mark_waiting(interval, last_event="disabled", skipped=True, error=None)
        return False
    snapshot = liquid_auto.select_snapshot(config, logs_dirs)
    if snapshot is None:
        log("no new log data — waiting for verified expert logs or a frozen snapshot")
        _mark_waiting(interval, last_event="no_expert_data", skipped=True, error=None)
        return False
    args = liquid_auto.training_args(config, snapshot)
    prepared = liquid_auto.liquid.prepare_dataset(snapshot, args)
    identity = liquid_auto.liquid.training_identity(prepared, args)
    previous = state.get("liquid_training") or {}
    completed = None if force else liquid_auto.find_completed(
        config, prepared, identity, preferred=previous.get("last_run"))
    if completed is not None:
        record = _cfc_record(completed, state.get("cycles", 0), reused=True)
        if (previous.get("last_identity") != identity
                or previous.get("last_run") != completed["run_id"]):
            # Adopt the already-trained manual pilot, without inventing a cycle.
            _remember_cfc(state, completed, identity, record)
        else:
            record = previous.get("last_result") or record
        log(f"no new log data — CfC task inputs/config unchanged; "
            f"reuse {completed['run_id']} (shadow-only, no training)")
        _cfc_waiting(interval, completed, record, True, "no_new_task_data")
        return False

    cycle = int(state.get("cycles", 0)) + 1
    run_id = f"liquid-cycle{cycle:04d}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    started = time.time()
    update_status(state="running", phase="experiment", phase_label="启动 CfC 时序实验",
                  cycle=cycle, run_id=run_id, started_at=_iso(started), started_ts=started,
                  finished_at=None, finished_ts=None, last_event="cycle_start",
                  skipped=False, error=None, interval=interval, progress=0.03,
                  snapshot=snapshot.name, candidate_checkpoint=None)
    log(f"cycle {cycle}: frozen-snapshot experiment {run_id} (primary=cfc, shadow-only)")
    try:
        proc = subprocess.run(
            liquid_auto.command(config, snapshot, run_id), capture_output=True, text=True,
            timeout=3600, encoding="utf-8", errors="replace", cwd=str(WORKSPACE),
            creationflags=_NO_WINDOW)
    except subprocess.TimeoutExpired:
        log(f"cycle {cycle}: experiment timed out (3600s) — current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id, last_event="timeout",
                      error="CfC experiment timed out (3600s)", skipped=False)
        return False
    run_dir = EXPERIMENT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train.log").write_text(
        (proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()
        error = f"CfC experiment failed rc={proc.returncode}: {' | '.join(tail[-3:])}"
        log(f"cycle {cycle}: experiment FAILED — {error}; current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id, last_event="failed",
                      error=error, skipped=False)
        return False
    result = liquid_auto._compatible_result(run_dir, config, prepared, identity)
    if result is None:
        log(f"cycle {cycle}: result.json unreadable or incompatible — current model kept")
        _mark_waiting(interval, cycle=cycle, run_id=run_id, last_event="failed",
                      error="CfC result/checkpoint/provenance validation failed", skipped=False)
        return False
    seconds = round(time.time() - started, 1)
    record = _cfc_record(result, cycle, seconds=seconds)
    state["cycles"] = cycle
    _remember_cfc(state, result, identity, record)
    log(f"cycle {cycle}: cand CfC top1 {record['top1'] * 100:.1f}% "
        f"prec {record['precision_at_conf'] * 100:.1f}% "
        f"cov {record['coverage_at_conf'] * 100:.1f}% | keep_current ({seconds:.0f}s)")
    _cfc_waiting(interval, result, record, False, "cycle_done")
    return True


def _refresh_readiness() -> None:
    """Refresh the per-task readiness dashboard after every cycle.

    Isolated subprocess: a dashboard failure must never break training.
    """
    try:
        proc = subprocess.run(
            [str(PYTHON), "-B", str(WORKSPACE / "tools" / "task_readiness.py"),
             "--write"],
            capture_output=True, text=True, timeout=120,
            encoding="utf-8", errors="replace", cwd=str(WORKSPACE),
            creationflags=_NO_WINDOW,
        )
        if proc.returncode == 0:
            log("task readiness refreshed (models/task_readiness.md)")
        else:
            log(f"readiness refresh rc={proc.returncode}: "
                f"{(proc.stderr or '').strip()[-200:]}")
    except Exception as exc:  # noqa: BLE001
        log(f"readiness refresh failed: {exc}")


def status():
    state = load_state()
    print(json.dumps(state, ensure_ascii=False, indent=1))
    cur = MODEL_DIR / "current.json"
    if cur.exists():
        print("--- current ---")
        print(cur.read_text(encoding="utf-8"))
    if HISTORY.exists():
        print("--- history (last 10) ---")
        for line in HISTORY.read_text(encoding="utf-8").splitlines()[-10:]:
            print(line)


def _split_logs(s: str):
    """Split a --logs value into dirs (supports ';' or ',' separators)."""
    return [Path(x) for x in re.split(r"[;,]", s) if x.strip()]



def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import ctypes
        k = ctypes.windll.kernel32
        SYNCHRONIZE = 0x00100000
        h = k.OpenProcess(SYNCHRONIZE, False, int(pid))
        if h:
            k.CloseHandle(h)
            return True
    except Exception:
        pass
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def acquire_single_instance() -> bool:
    """t87u-sg: only one autotrain.py. Exit quietly if another live PID holds the lock."""
    global _INSTANCE_MUTEX
    if os.name == "nt":
        # The PID file remains compatible with the existing launcher. A named
        # mutex also closes the restart race between two simultaneous watchdogs.
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        kernel.CreateMutexW.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        identity = hashlib.sha256(str(WORKSPACE.resolve()).casefold().encode()).hexdigest()[:16]
        handle = kernel.CreateMutexW(None, False, f"Local\\TomoeAI.Autotrain.{identity}")
        if not handle:
            raise ctypes.WinError()
        outcome = kernel.WaitForSingleObject(handle, 0)
        if outcome not in (0, 0x80):
            kernel.CloseHandle(handle)
            if outcome == 0x102:
                log("another autotrain owns the instance mutex; exit")
                return False
            raise RuntimeError("could not acquire autotrain instance mutex")
        _INSTANCE_MUTEX = handle  # Held until process exit; Windows releases it.
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    me = os.getpid()
    if LOCK.exists():
        try:
            old = int((LOCK.read_text(encoding="utf-8") or "0").strip().splitlines()[0])
        except Exception:
            old = 0
        if old and old != me and _pid_alive(old):
            try:
                import subprocess
                r = subprocess.run(
                    [
                        "powershell",
                        "-NoLogo",
                        "-NoProfile",
                        "-Command",
                        f'(Get-CimInstance Win32_Process -Filter "ProcessId={old}").CommandLine',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    creationflags=_NO_WINDOW,
                )
                cl = r.stdout or ""
                if "autotrain.py" in cl:
                    log(f"another autotrain alive pid={old}; exit")
                    return False
            except Exception:
                log(f"another process pid={old} holds lock; exit")
                return False
    LOCK.write_text(str(me) + "\n", encoding="utf-8")
    return True


def main(argv) -> int:
    oas_repo = DEFAULT_OAS
    # 默认同时消费原版 OAS 日志 + 本地 driver 日志（边玩边学）。
    logs_dirs = [DEFAULT_OAS / "log",
                 WORKSPACE / "oas_embedded" / "log"]
    interval = DEFAULT_INTERVAL
    cycles = None
    force = False
    if "--oas" in argv:
        oas_repo = Path(argv[argv.index("--oas") + 1])
        logs_dirs = [oas_repo / "log"]
    if "--logs" in argv:
        logs_dirs = _split_logs(argv[argv.index("--logs") + 1])
    if "--interval" in argv:
        interval = int(argv[argv.index("--interval") + 1])
    if "--cycles" in argv:
        cycles = int(argv[argv.index("--cycles") + 1])
    if "--force" in argv:
        force = True

    if "--status" in argv:
        status()
        return 0

    from tools import liquid_auto
    config = liquid_auto.load_config()

    if not acquire_single_instance():
        return 0
    state = load_state()
    started = time.time()
    write_status({
        "pid": os.getpid(),
        "state": "starting",
        "phase": "starting",
        "phase_label": "启动中",
        "interval": interval,
        "cycles": state.get("cycles", 0),
        "logs": _logs_arg(logs_dirs),
        "oas": str(oas_repo),
        "started_at": _iso(started),
        "started_ts": started,
        "heartbeat_at": _iso(started),
        "heartbeat_ts": started,
        "next_cycle_at": None,
        "next_cycle_ts": None,
        "error": None,
        "primary_model": "cfc",
        "model": "cfc",
        "training_task": "all" if config.get("training_scope") else config["task"],
        "training_instance": (config.get("training_scope") or {}).get("instance"),
        "training_python": config["python"],
        "mode": "shadow_only",
        "execute": False,
        "promoted": False,
    })
    start_heartbeat()
    log(f"autotrain started (interval={interval}s, primary=cfc, "
        f"task={'all' if config.get('training_scope') else config['task']}, "
        f"mode=shadow_only, logs={_logs_arg(logs_dirs)})")
    n = 0
    while True:
        try:
            run_cycle(oas_repo, logs_dirs, state, force=force,
                      interval=interval)
            force = False  # only the first cycle honours --force
        except Exception as exc:
            log(f"cycle error: {type(exc).__name__}: {exc}")
            _mark_waiting(interval, last_event="error", skipped=False,
                          error=f"{type(exc).__name__}: {exc}")
        n += 1
        if "--once" in argv or (cycles and n >= cycles):
            break
        time.sleep(interval)
    update_status(state="stopped", phase="stopped", phase_label="已停止",
                  next_cycle_at=None, next_cycle_ts=None,
                  finished_at=_iso(), finished_ts=time.time(), error=None)
    log("autotrain finished")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
