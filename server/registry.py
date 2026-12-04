"""Task registry for the API: OAS activity list + gate verdicts + replay cache."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from trace.task_groups import group_rows
from trace.task_names import task_name

MODEL_DIR = WORKSPACE / "models"


def _resolve_default_oas() -> Path:
    env = os.environ.get("TOMOE_OAS_DIR", "").strip()
    if env:
        return Path(env)
    embedded = WORKSPACE / "oas_embedded"
    if (embedded / "tasks").is_dir():
        return embedded
    legacy = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
    if legacy.is_dir():
        return legacy
    return embedded


DEFAULT_OAS = _resolve_default_oas()
NON_TASKS = {
    "GameUi", "GotoMain", "Restart", "Script", "Utils", "Component",
    "base_task.py", "__pycache__",
}


def oas_activities(oas_repo=None) -> list:
    repo = Path(oas_repo or DEFAULT_OAS)
    if not (repo / "tasks").is_dir():
        return []
    return sorted(p.name for p in (repo / "tasks").iterdir()
                  if p.is_dir() and p.name not in NON_TASKS)


def native_activities() -> list:
    """Prefer tomoe-ai native_tasks.json (De-OAS task availability)."""
    p = WORKSPACE / "server" / "native_tasks.json"
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    tasks = data.get("tasks") or []
    out = []
    for row in tasks:
        if isinstance(row, dict) and row.get("id"):
            out.append(str(row["id"]))
        elif isinstance(row, str):
            out.append(row)
    return out


def activity_names(oas_repo=None, source: str | None = None) -> list:
    """Default source=native (env TOMOE_TASK_SOURCE=oas to force OAS scan)."""
    src = (source or os.environ.get("TOMOE_TASK_SOURCE") or "native").strip().lower()
    if src in ("oas", "oas_scan", "legacy"):
        return oas_activities(oas_repo)
    names = native_activities()
    if names:
        return names
    # fallback if wedge missing
    return oas_activities(oas_repo)


def native_task_meta() -> dict:
    p = WORKSPACE / "server" / "native_tasks.json"
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {str(r["id"]): r for r in (data.get("tasks") or []) if isinstance(r, dict) and r.get("id")}


def load_gate() -> dict:
    p = MODEL_DIR / "gate_report.json"
    if not p.exists():
        return {"tasks": {}, "overall": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def load_liquid_acceptance() -> dict:
    p = MODEL_DIR / "liquid_acceptance_report.json"
    if not p.is_file():
        return {"summary": {}, "tasks": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"summary": {}, "tasks": []}


def model_info() -> dict:
    p = MODEL_DIR / "model_v2.json"
    if not p.exists():
        return {"error": "model_v2 not found — run tools/gate.py"}
    payload = json.loads(p.read_text(encoding="utf-8"))
    return {"version": payload.get("version"),
            "n_labels": payload.get("n_labels"),
            "feature_dim": payload.get("feature_dim"),
            "metrics": payload.get("metrics", {}),
            "data": payload.get("data", {})}


class ReplayCache:
    """Caches offline replay results, invalidated by log-dir mtime."""

    def __init__(self, ttl: float = 300.0):
        self.ttl = ttl
        self._cache = {}   # (logs_dir, task) -> (mtime_key, ts, result)

    def _mtime_key(self, logs_dir: Path):
        try:
            return max(p.stat().st_mtime for p in logs_dir.glob("*_tomoe*.txt"))
        except ValueError:
            return 0.0

    def get(self, task, logs_dir):
        key = (str(logs_dir), task)
        mk = self._mtime_key(Path(logs_dir))
        hit = self._cache.get(key)
        if hit and hit[0] == mk and time.time() - hit[1] < self.ttl:
            return hit[2]
        from trace.replay import replay_task
        result = replay_task(task, logs_dir)
        self._cache[key] = (mk, time.time(), result)
        return result


replay_cache = ReplayCache()


def task_groups(rows, oas_repo=None) -> list:
    """OAS-style collapsible groups for the console."""
    return group_rows(rows, oas_repo)


def task_table(oas_repo=None, source: str | None = None) -> list:
    """All activities with gate verdict and metrics (replay stats added
    lazily by the detail endpoint). Prefers server/native_tasks.json."""
    gate = load_gate()["tasks"]
    acc_rows = {r["task"]: r for r in (load_liquid_acceptance().get("tasks") or []) if isinstance(r, dict) and r.get("task")}
    meta = native_task_meta()
    src = (source or os.environ.get("TOMOE_TASK_SOURCE") or "native").strip().lower()
    rows = []
    for name in activity_names(oas_repo, source=src):
        g = gate.get(name, {})
        nm = meta.get(name) or {}
        acc = acc_rows.get(name)
        rows.append({"task": name,
                     "name": nm.get("name") or g.get("name") or task_name(name),
                     "verdict": g.get("verdict", "UNKNOWN"),
                     "n": g.get("n", 0),
                     "top1": g.get("top1"),
                     "precision": g.get("precision"),
                     "coverage": g.get("coverage"),
                     "cfc_grade": acc.get("grade") if acc else None,
                     "cfc_top1": acc.get("top1") if acc else None,
                     "cfc_precision": acc.get("precision_at_conf") if acc else None,
                     "cfc_coverage": acc.get("coverage_at_conf") if acc else None,
                     "cfc_provenance": acc.get("provenance") if acc else None,
                     "source": "native" if name in meta else "oas",
                     "depth": nm.get("depth")})
    order = {"READY": 0, "PARTIAL": 1, "NEEDS_WORK": 2, "THIN": 3,
             "NO_DATA": 4, "UNKNOWN": 5}
    rows.sort(key=lambda r: (order.get(r["verdict"], 9), -r["n"]))
    return rows
