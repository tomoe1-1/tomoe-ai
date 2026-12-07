"""FastAPI service: frontend control layer for the Tomoe AI policy.

Endpoint conventions follow OAS's own server (module/server): REST for
control + state, WebSocket for the live event stream.

    GET    /tomoe-ai/health
    GET    /tomoe-ai/tasks                    60 activities + gate verdicts
    GET    /tomoe-ai/tasks/{task}             detail + cached replay stats
    POST   /tomoe-ai/tasks/{task}/dry-run     offline replay (no device)
    POST   /tomoe-ai/tasks/{task}/run         start a run {mode, config,
                                                 allow_experimental}
                                                 mode=model|rule|native
    GET    /tomoe-ai/capabilities             run modes + native flag
    GET    /tomoe-ai/tasks/{task}/stop        stop this task's active run
    GET    /tomoe-ai/runs                     all runs
    GET    /tomoe-ai/runs/{id}                status + stats + events
    GET    /tomoe-ai/runs/{id}/events?since=N  incremental event poll
    WS     /tomoe-ai/runs/{id}/stream         live event stream
    GET    /tomoe-ai/model                     model info + metrics
    GET    /tomoe-ai/train/status              live autotrain flywheel status
    POST   /tomoe-ai/gate                      background gate re-train job
    GET    /tomoe-ai/jobs/{id}                 job status + output tail
    GET    /tomoe-ai/loop                      cfc_play loop: idle/running/paused
    POST   /tomoe-ai/loop/pause                pause the existing cfc_play loop
    POST   /tomoe-ai/loop/resume               resume or start the existing loop
    POST   /tomoe-ai/loop/start                alias of resume; does not auto-run
"""
from __future__ import annotations

import json
import os

import asyncio
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import registry, training_status, schedules as schedules_mod
from .runs import BusyError, job_manager, max_concurrent_runs, run_manager

app = FastAPI(title="Tomoe AI", version="1.0.0",
              description="Distilled-policy task runner for OAS")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_OAS = registry.DEFAULT_OAS


class RunRequest(BaseModel):
    mode: str = "model"               # model | rule | native
    config: str = "tomoe1"
    allow_experimental: bool = False  # required for uncertified model runs
    max_actions: int = 500
    confirm_execution: bool = False   # fail-closed: explicit confirmation required
    chess_lineup: str | None = None


@app.get("/", include_in_schema=False)
def console():
    """Serve the web console (web/console.html)."""
    from fastapi.responses import HTMLResponse
    page = Path(__file__).resolve().parents[1] / "web" / "console.html"
    if not page.exists():
        raise HTTPException(404, "console.html not found")
    return HTMLResponse(page.read_text(encoding="utf-8"))


@app.get("/tomoe-ai/health")
def health():
    import cv2
    return {
        "status": "ok",
        "service": "tomoe-ai",
        "version": app.version,
        "run_modes": ["model", "rule", "native"],
        "native_mode": True,
        "multi_window": True,
        "max_concurrent_runs": max_concurrent_runs(),
        "ocr_integrated": True,
        "ocr_engine": "tomoe-local-ppocrv6-onnx-cv",
        "ocr_version": "PP-OCRv6_medium",
        "opencv_version": cv2.__version__,
        "opencv_ocr_fusion": True,
        "uses_oas_22268": False,
    }


@app.get("/tomoe-ai/capabilities")
def capabilities():
    """Backend flag surface for frontend mode switch (no UI redesign here)."""
    import cv2
    sched = schedules_mod.list_schedules()
    return {
        "ok": True,
        "service": "tomoe-ai",
        "run_modes": ["model", "rule", "native"],
        "default_mode": "model",
        "multi_window": {
            "enabled": True,
            "max_concurrent_runs": max_concurrent_runs(),
            "providers": ["mumu", "ldplayer", "adb"],
            "endpoints": {
                "goals": "GET /tomoe-ai/goals",
                "batch_prepare": "POST /tomoe-ai/goals/batch/prepare",
                "batch_resume": "POST /tomoe-ai/goals/batch/resume",
                "batch_pause": "POST /tomoe-ai/goals/batch/pause",
                "emulators": "GET /tomoe-ai/emulators",
                "profiles": "POST /tomoe-ai/emulators/profiles",
            },
        },
        "ocr_vision": {
            "integrated": True,
            "engine": "tomoe-local-ppocrv6-onnx-cv",
            "ocr_version": "PP-OCRv6_medium",
            "opencv_version": cv2.__version__,
            "uses_oas_22268": False,
            "opencv_fusion": True,
            "endpoints": {
                "health": "GET /tomoe-ai/ocr/health",
                "single_line": "POST /tomoe-ai/ocr/single-line",
                "detect": "POST /tomoe-ai/ocr/detect",
                "match": "POST /tomoe-ai/vision/match",
                "recognize": "POST /tomoe-ai/vision/recognize",
            },
        },
        "native": {
            "available": True,
            "mode": "native",
            "oas_toolkit": False,
            "worker": "tools/native_run_worker.py",
            "cwd": "tomoe-ai",
            "backend": "standalone",
            "stop_on_battle": True,
            "note": "POST /tomoe-ai/tasks/{task}/run with body.mode=native",
        },
        "schedules": {
            "enabled": bool(sched.get("enabled")),
            "dispatch": True,
            "force_once": True,
            "engine": "tomoe-ai-native-dispatch",
            "endpoints": {
                "list": "GET /tomoe-ai/schedules",
                "enabled": "POST /tomoe-ai/schedules/enabled",
                "due": "GET /tomoe-ai/schedules/due",
                "dispatch": "POST /tomoe-ai/schedules/dispatch",
                "tick": "POST /tomoe-ai/schedules/tick",
            },
            "note": "Master enabled defaults false. force_once proves native short_run without enabling cron.",
        },
        "flutter_ui": "owned_elsewhere",
    }


@app.get("/tomoe-ai/play-progress")
def play_progress():
    """会玩深度清单：供前端任务页展示真机短证进度。"""
    from .play_progress_io import read as read_play_progress
    try:
        return read_play_progress()
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "title": "会玩清单", "depths": {}}


@app.post("/tomoe-ai/play-progress")
def play_progress_write(body: dict):
    """合并写回会玩进度（学/玩深度）。body 为浅合并补丁；depths 按 key 合并。"""
    from .play_progress_io import merge as merge_play_progress
    if not isinstance(body, dict):
        return {"ok": False, "error": "body must be object"}
    try:
        return merge_play_progress(body)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@app.get("/tomoe-ai/train/status")
def train_status():
    """Live view of the autotrain flywheel for the console panel."""
    return training_status.build_status()


@app.get("/tomoe-ai/e2e/status")
def e2e_train_status():
    """Detailed read-only status of the End-to-End Visual + Liquid-CfC flywheel & checkpoints."""
    return training_status.build_e2e_status()


@app.post("/tomoe-ai/e2e/flywheel/trigger")
def e2e_flywheel_trigger():
    """Request an immediate E2E Visual + Liquid-CfC training cycle on the running flywheel."""
    import time as _time
    trig = training_status.E2E_TRIGGER_FILE
    trig.parent.mkdir(parents=True, exist_ok=True)
    trig.write_text(str(_time.time()), encoding="utf-8")
    return {"ok": True, "triggered": True, "trigger_file": str(trig)}


@app.get("/tomoe-ai/schedules")
def get_schedules():
    """Native flow/timer stub (De-OAS). Not OAS scheduler."""
    return schedules_mod.list_schedules()


@app.post("/tomoe-ai/schedules/enabled")
def schedules_enabled(enabled: bool = True):
    return schedules_mod.set_enabled(bool(enabled))


@app.get("/tomoe-ai/schedules/due")
def schedules_due(now: str | None = None):
    """Peek enabled timers matching HH:MM (no dispatch)."""
    return schedules_mod.peek_due(now_hhmm=now)


@app.post("/tomoe-ai/schedules/dispatch")
def schedules_dispatch(body: dict | None = None):
    """Dispatch native short_runs for a flow/timer/tasks.

    Body:
      flow | timer: id
      tasks / profiles: optional overrides
      dry_run: bool — plan only
      force_once: bool — bypass master enabled=false (default true here)
      max_actions: int — short_run step budget
      evidence_dir: optional path
    Flutter: call this for manual fire; leave cron enable to user toggle.
    """
    body = body or {}
    try:
        return schedules_mod.dispatch(
            flow_id=body.get("flow") or body.get("flow_id"),
            timer_id=body.get("timer") or body.get("timer_id"),
            tasks=body.get("tasks"),
            profiles=body.get("profiles"),
            dry_run=bool(body.get("dry_run", False)),
            force_once=bool(body.get("force_once", True)),
            max_actions=int(body.get("max_actions") or 10),
            evidence_dir=body.get("evidence_dir"),
            require_enabled=False,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@app.post("/tomoe-ai/schedules/tick")
def schedules_tick(body: dict | None = None):
    """If master enabled, dispatch due timers now (or dry_run plan)."""
    body = body or {}
    try:
        return schedules_mod.tick(
            now_hhmm=body.get("now"),
            dry_run=bool(body.get("dry_run", False)),
            max_actions=int(body.get("max_actions") or 10),
            evidence_dir=body.get("evidence_dir"),
        )
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@app.get("/tomoe-ai/tasks")
def tasks(oas: str = Query(default=None)):
    rows = registry.task_table(oas)
    return {"tasks": rows,
            "groups": registry.task_groups(rows, oas),
            "counts": _counts(rows)}


@app.get("/tomoe-ai/task-models")
def task_models(profile: str = Query(default="tomoe1")):
    """Read-only model map for the frontend; task CFC weights are chosen by file mtime."""
    from .teacher_student import find_latest_cfc_checkpoint

    root = Path(__file__).resolve().parents[1]
    base_model = root / "models" / "model_v2.npz"
    clean_prof = str(profile or "tomoe1").strip() or "tomoe1"
    rows = {}
    for task in registry.activity_names():
        if task == "Chess":
            chess_pro_model = root / "models" / "chess_pro" / "chess_policy_v1.npz"
            chess_pro_critic = root / "models" / "chess_pro" / "value_critic.npz"
            if chess_pro_model.is_file():
                rows[task] = {
                    "source": "task",
                    "label": "ChessPro 专项小模型",
                    "path": chess_pro_model.relative_to(root).as_posix(),
                    "mtime": chess_pro_model.stat().st_mtime,
                    "fallback": chess_pro_critic.relative_to(root).as_posix() if chess_pro_critic.is_file() else None,
                }
                continue
        fallback_model = (
            root / "models" / "chess_specialist" / "model_v1.npz"
            if task in ("Chess", "DraftDuel")
            else base_model
        )
        if not fallback_model.is_file():
            fallback_model = base_model
        cfc = find_latest_cfc_checkpoint(task, config_name=clean_prof)
        if cfc is None and clean_prof != "tomoe1":
            cfc = find_latest_cfc_checkpoint(task, config_name="tomoe1")
        if cfc is not None:
            weights = cfc / "policy.pt"
            rows[task] = {
                "source": "task",
                "label": "任务小模型",
                "path": weights.relative_to(root).as_posix(),
                "mtime": weights.stat().st_mtime,
                "fallback": fallback_model.relative_to(root).as_posix() if fallback_model.is_file() else None,
            }
            continue
        chosen = fallback_model
        rows[task] = {
            "source": "fallback" if chosen.is_file() else "missing",
            "label": "专项模型回退" if task in ("Chess", "DraftDuel") and chosen.name == "model_v1.npz" else ("通用模型回退" if chosen.is_file() else "无可用模型"),
            "path": chosen.relative_to(root).as_posix() if chosen.is_file() else None,
            "mtime": chosen.stat().st_mtime if chosen.is_file() else None,
            "fallback": None,
        }
    return {"models": rows}


def _counts(rows):
    c = {}
    for r in rows:
        c[r["verdict"]] = c.get(r["verdict"], 0) + 1
    return c


@app.get("/tomoe-ai/tasks/{task}")
def task_detail(task: str, oas: str = Query(default=None),
                replay: bool = Query(default=False)):
    rows = {r["task"]: r for r in registry.task_table(oas)}
    if task not in rows:
        raise HTTPException(404, f"未知任务：{task}")
    detail = dict(rows[task])
    if replay:
        logs = Path(oas or DEFAULT_OAS) / "log"
        detail["replay"] = registry.replay_cache.get(task, logs)
    return detail


@app.post("/tomoe-ai/tasks/{task}/dry-run")
def dry_run(task: str, oas: str = Query(default=None)):
    rows = {r["task"]: r for r in registry.task_table(oas)}
    if task not in rows:
        raise HTTPException(404, f"未知任务：{task}")
    logs = Path(oas or DEFAULT_OAS) / "log"
    return registry.replay_cache.get(task, logs)


@app.post("/tomoe-ai/tasks/{task}/run")
def run(task: str, req: RunRequest, oas: str = Query(default=None)):
    rows = {r["task"]: r for r in registry.task_table(oas)}
    if task not in rows:
        raise HTTPException(404, f"未知任务：{task}")
    repo = Path(oas or DEFAULT_OAS)
    try:
        rec = run_manager.start(task, req.mode, req.config, repo,
                                allow_experimental=req.allow_experimental,
                                max_actions=req.max_actions,
                                confirmed=bool(req.confirm_execution),
                                chess_lineup=req.chess_lineup)
    except PermissionError as exc:
        raise HTTPException(403, str(exc))
    except BusyError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return rec


@app.get("/tomoe-ai/tasks/{task}/stop")
def stop_task(task: str, config: str | None = Query(default=None)):
    return {"stopped": run_manager.stop_task(task, config=config), "config": config}


@app.get("/tomoe-ai/runs")
def runs():
    return {"runs": run_manager.list()}


@app.get("/tomoe-ai/runs/{run_id}")
def run_detail(run_id: str):
    rec = run_manager.get(run_id)
    if not rec:
        raise HTTPException(404, f"未知运行：{run_id}")
    return rec


@app.get("/tomoe-ai/runs/{run_id}/events")
def run_events(run_id: str, since: int = Query(default=0)):
    evs = run_manager.events_since(run_id, since)
    if evs is None:
        raise HTTPException(404, f"未知运行：{run_id}")
    return {"since": since, "events": evs, "next": since + len(evs)}


@app.websocket("/tomoe-ai/runs/{run_id}/stream")
async def stream(websocket: WebSocket, run_id: str):
    await websocket.accept()
    if run_manager.get(run_id) is None:
        await websocket.close(code=4404)
        return
    cursor = 0
    try:
        while True:
            evs = run_manager.events_since(run_id, cursor) or []
            for ev in evs:
                await websocket.send_json(ev)
            cursor += len(evs)
            rec = run_manager.get(run_id)
            if rec and rec["status"] != "running" and not evs:
                await websocket.send_json({"type": "closed",
                                           "status": rec["status"]})
                break
            await asyncio.sleep(0.25)
    except Exception:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.get("/tomoe-ai/model")
def model():
    return registry.model_info()


# --- shadow-mode chess advisory -----------------------------------------
_ADVISOR = None
_ADVISOR_MTIME = None

_BRAIN_DIR = Path(__file__).resolve().parents[1] / "models" / "chess_brain"
_CURRENT_PTR = _BRAIN_DIR / "current.json"


def _serving_model_mtime():
    """mtime of the serving model pointer; changes whenever a promotion lands."""
    try:
        if _CURRENT_PTR.exists():
            return _CURRENT_PTR.stat().st_mtime
        # No pointer yet: fall back to the legacy model_v1 file.
        alt = _BRAIN_DIR / "model_v1.npz"
        if alt.exists():
            return alt.stat().st_mtime
    except Exception:
        pass
    return None


def _get_advisor():
    """Lazy, hot-reloading singleton.

    The chess brain is only loaded when OAS first consults it, and it is
    reloaded whenever a new promoted model is published (the promotion pointer's
    mtime changes). This keeps the live shadow advice in step with the training
    loop without restarting the server.
    """
    global _ADVISOR, _ADVISOR_MTIME
    mtime = _serving_model_mtime()
    if _ADVISOR is not None and _ADVISOR_MTIME == mtime:
        return _ADVISOR
    # (Re)load: a changed or newly-promoted model, or a first-time load.
    _ADVISOR = None
    if mtime is None:
        return None
    try:
        from tools.chess_advisor import ChessAdvisor
        _ADVISOR = ChessAdvisor()
        _ADVISOR_MTIME = mtime
    except Exception:
        _ADVISOR = None
        _ADVISOR_MTIME = None
    return _ADVISOR


@app.post("/tomoe-ai/chess/advise")
def chess_advise(payload: dict):
    """Shadow-mode advisory: suggest an action for a traced chess position.

    OAS calls this next to every tactical decision. The suggestion is logged
    beside the expert action but never drives the game. Always answers --
    even without a brain model (``ok=false``) -- so the caller never stalls
    on a missing or broken advisor.

    The response also carries ``ranking``: the *raw* policy head's top-3
    (action, probability) pairs, computed before the web-knowledge fallback
    may replace ``action``. The live-control path reads ``ranking[0]`` so a
    takeover decision rests on the trained policy head alone.
    """
    advisor = _get_advisor()
    if advisor is None:
        return {"ok": False, "reason": "no chess brain model"}
    try:
        result = advisor.advise(payload)
        return {"ok": True, **result}
    except Exception as exc:  # advisory must never break the caller
        return {"ok": False, "reason": f"advisory failed: {exc}"}


@app.post("/tomoe-ai/gate")
def start_gate(oas: str = Query(default=None)):
    repo = Path(oas or DEFAULT_OAS)
    logs = repo / "log"
    job_id = job_manager.start_gate(repo, logs)
    return {"job": job_id, "status": "running"}


@app.get("/tomoe-ai/jobs/{job_id}")
def job_status(job_id: str):
    j = job_manager.get(job_id)
    if not j:
        raise HTTPException(404, f"unknown job: {job_id}")
    return j


_WORKSPACE = Path(__file__).resolve().parents[1]


def _state_path(legacy_bot_name: str, local_name: str | None = None) -> Path:
    """Resolve persistent JSON state path portably across machines.

    Preserves ``F:/tomoe-bot`` on the original dev workspace so existing live
    state is untouched, while portable deployments on any folder/PC keep all
    state self-contained under ``<install_dir>/data/`` (or ``TOMOE_DATA_DIR``).
    """
    data_env = os.environ.get("TOMOE_DATA_DIR", "").strip()
    if data_env:
        return Path(data_env) / (local_name or legacy_bot_name)
    legacy_bot = Path("F:/tomoe-bot")
    try:
        if _WORKSPACE.resolve() == Path("F:/tomoe-ai").resolve() and legacy_bot.is_dir():
            return legacy_bot / legacy_bot_name
    except OSError:
        pass
    return _WORKSPACE / "data" / (local_name or legacy_bot_name)


# Shared, evidence-grounded conversation context; no model loading in this API.
from .grounded_chat import attach_routes
grounded_chat = attach_routes(app, run_manager, registry.task_table, DEFAULT_OAS,
                             _state_path('chat-context-tomoe1.json'))

from .automation import attach_routes as attach_automation
automation = attach_automation(app, run_manager, registry.task_table, DEFAULT_OAS,
                               _state_path('automation.json'))
grounded_chat.automation = automation


from .operation_skills import attach_routes as attach_skills
operation_skills = attach_skills(app, run_manager, DEFAULT_OAS,
                                 _state_path('operation-skills.json'))
grounded_chat.skills = operation_skills

from .task_agent import attach_routes as attach_agent
task_agent = attach_agent(app, run_manager, operation_skills, registry.task_table, DEFAULT_OAS,
                          _state_path('task-agent.json'))
grounded_chat.agent = task_agent

from .loop_control import attach_routes as attach_loop
attach_loop(app)

# Goal lifecycle reuses RunManager; prepare/read never dispatch device input.
from .mission import attach_routes as attach_missions
_goal_data_env = os.environ.get("TOMOE_DATA_DIR", "").strip()
_goal_path = (Path(_goal_data_env) if _goal_data_env else (_WORKSPACE / "data")) / "agent-goal.json"
missions = attach_missions(app, run_manager, registry.task_table, DEFAULT_OAS, _goal_path)
grounded_chat.mission = missions

# Read-only new-screen discovery: feeds the auto-learning loop, never dispatches input.
from .discovery import attach_routes as attach_discovery
attach_discovery(app)

# Read-only exploration: safety policy + trajectory audit, never dispatches input.
from .explorer import attach_routes as attach_explorer
attach_explorer(app)

# Learned-task registration + CfC bootstrap (confirm-gated, NO_DATA by default).
from .learned_tasks import attach_routes as attach_learned
attach_learned(app)

# Hybrid execution decision: local liquid -> free LLM (no proxy, discrete only)
# -> stop for human. Decision-only routes; never dispatch device input.
from .hybrid_router import attach_routes as attach_hybrid
attach_hybrid(app)
from .learning_archive import attach_routes as attach_learning_archive
attach_learning_archive(app)
from .reference_lookup import attach_routes as attach_reference_lookup
attach_reference_lookup(app, DEFAULT_OAS)
from .bot_permissions import attach_routes as attach_bot_permissions
attach_bot_permissions(app)
from .wanted_invite_watcher import attach_routes as attach_wanted_watcher
attach_wanted_watcher(app)
from .ocr_vision_service import attach_routes as attach_ocr_vision
attach_ocr_vision(app)
from .contribution_sync import attach_routes as attach_contribution
attach_contribution(app)
from .llm_config_api import attach_routes as attach_llm_config
attach_llm_config(app)
from .teacher_distill_api import attach_routes as attach_teacher_distill
attach_teacher_distill(app)
from .emulator_manager import attach_routes as attach_emulators
attach_emulators(app)
from .llm_agent import attach_routes as attach_llm_agent
attach_llm_agent(app, grounded_chat)
from .oas_task_config import attach_routes as attach_oas_task_config
attach_oas_task_config(app, DEFAULT_OAS)


@app.get("/tomoe-ai/oas/guide/{task}")
def oas_task_guide(task: str, page: str | None = Query(default=None)):
    """查看 OAS 对指定任务的实现指南与当前页面安全候选动作（供大模型带教与前端检视）。"""
    from .oas_knowledge import oas_guide_summary, candidate_labels_for_page
    from .task_scope import exclusion_reason
    guide = oas_guide_summary(task, page, DEFAULT_OAS)
    return {
        "ok": True,
        **guide,
        "exclude_reason": exclusion_reason(task, DEFAULT_OAS),
        "candidates": candidate_labels_for_page(task, page, DEFAULT_OAS),
    }


@app.get("/tomoe-ai/teacher/scope")
def teacher_scope():
    """汇总当前可跑常规任务（小模型直跑 vs OAS+大模型带教）与策略排除任务列表。"""
    from .teacher_student import find_latest_cfc_checkpoint
    cat = missions.catalog()
    runnable = [r for r in cat if r.get("supported")]
    excluded = [r for r in cat if not r.get("supported")]
    cfc_map = {r["task"]: find_latest_cfc_checkpoint(r["task"]) for r in runnable}
    cfc_ready = [t for t, p in cfc_map.items() if p is not None]
    cfc_teacher = [t for t, p in cfc_map.items() if p is not None and p.parent.name.startswith("liquid-teacher-")]
    cfc_real = [t for t, p in cfc_map.items() if p is not None and not p.parent.name.startswith("liquid-teacher-")]
    cfc_missing = [r["task"] for r in runnable if cfc_map.get(r["task"]) is None]
    return {
        "ok": True,
        "total_catalog": len(cat),
        "runnable_count": len(runnable),
        "excluded_count": len(excluded),
        "cfc_checkpoints_available": len(cfc_ready),
        "cfc_real_log_count": len(cfc_real),
        "cfc_teacher_distilled_count": len(cfc_teacher),
        "cfc_real_log_tasks": cfc_real,
        "cfc_teacher_distilled_tasks": cfc_teacher,
        "cfc_missing_tasks": cfc_missing,
        "reference_fallback_enabled": True,
        "acceptance_summary": registry.load_liquid_acceptance().get("summary") or None,
        "direct_small_model_tasks": [r["task"] for r in runnable if r.get("verdict") in ("READY", "PARTIAL")],
        "oas_teacher_distill_tasks": [r["task"] for r in runnable if r.get("verdict") not in ("READY", "PARTIAL")],
        "excluded_tasks": [{"task": r["task"], "name": r.get("name"), "reason": r.get("support_note")} for r in excluded],
    }


@app.get("/tomoe-ai/acceptance/report")
def acceptance_report():
    """读取最新 43 项常规任务 Liquid CfC 离线影子回放、安全审计与预检验收报告（只读，不派发输入）。"""
    rep = registry.load_liquid_acceptance()
    return {
        "ok": bool(rep.get("tasks")),
        "execution_dispatched": False,
        **rep,
    }
