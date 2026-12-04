"""大模型带教蒸馏 -> Liquid CfC 小模型训练的后台作业管理与 HTTP 接口。

安全不变量：
- 严格离线/影子蒸馏训练：调用 `tools/teacher_distill_oas.py`，绝不连接模拟器或发送任何游戏点击；
- 仅允许对策略准入（`is_task_allowed`）且具备 OAS 教学蓝图的常规任务发起蒸馏；
- 单并发控制（同时最多 1 个后台带教蒸馏作业），保留完整实时输出尾日志与训练结果摘要。
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Optional

from .task_scope import is_task_allowed

WORKSPACE = Path(__file__).resolve().parents[1]
SCRIPT_PATH = WORKSPACE / "tools" / "teacher_distill_oas.py"
LOG_DIR = WORKSPACE / "data" / "teacher_distill_jobs"


def _distill_python() -> Path:
    for cand in (
        WORKSPACE / "runtime" / "python" / "python.exe",
        WORKSPACE / ".stackvenv-313" / "Scripts" / "python.exe",
        WORKSPACE / ".stackvenv" / "Scripts" / "python.exe",
    ):
        if cand.is_file():
            return cand
    return Path(sys.executable)


def list_distillable_tasks() -> list[dict[str, Any]]:
    """返回支持 OAS+大模型带教蒸馏训练液态小模型的任务清单与当前 CfC 状态。"""
    from tools.teacher_distill_oas import DEFAULT_TEACHER_TASKS, OAS_TEACHER_BLUEPRINTS
    from trace.task_names import task_name
    from .teacher_student import find_latest_cfc_checkpoint

    rows: list[dict[str, Any]] = []
    for task in sorted(OAS_TEACHER_BLUEPRINTS.keys()):
        if not is_task_allowed(task):
            continue
        ckpt = find_latest_cfc_checkpoint(task, config_name="tomoe1")
        ckpt_kind = "missing"
        top1 = None
        if ckpt is not None:
            rname = ckpt.parent.name
            ckpt_kind = "teacher_distilled" if rname.startswith("liquid-teacher-") else "real_or_distilled"
            res_file = ckpt.parent / "result.json"
            if res_file.is_file():
                try:
                    rdata = json.loads(res_file.read_text(encoding="utf-8"))
                    top1 = float(
                        (((rdata.get("models") or {}).get("cfc") or {}).get("metrics") or {})
                        .get("test", {})
                        .get("top1")
                    )
                except Exception:
                    top1 = None
        rows.append({
            "task": task,
            "name": task_name(task),
            "default_teacher_task": task in DEFAULT_TEACHER_TASKS,
            "blueprint_variants": len(OAS_TEACHER_BLUEPRINTS.get(task) or []),
            "checkpoint_kind": ckpt_kind,
            "has_checkpoint": ckpt is not None,
            "top1": round(top1, 4) if isinstance(top1, float) else None,
        })
    return rows


def select_auto_weak_tasks(limit: int = 3) -> list[str]:
    """自动挑选最需要大模型带教强化的常规任务（缺检查点优先，其次 test top1 最低）。"""
    rows = list_distillable_tasks()
    def sort_key(r: dict[str, Any]):
        missing = 0 if not r["has_checkpoint"] else 1
        top1 = r["top1"] if isinstance(r["top1"], (int, float)) else 0.0
        default_pri = 0 if r["default_teacher_task"] else 1
        return (missing, top1, default_pri, r["task"])

    rows.sort(key=sort_key)
    cap = max(1, min(10, int(limit or 3)))
    return [r["task"] for r in rows[:cap]]


class TeacherDistillManager:
    def __init__(self, *, runner_fn=None):
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._runner_fn = runner_fn

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [self._serialize(j) for j in self._jobs.values()]
        items.sort(key=lambda x: x.get("started") or 0, reverse=True)
        return items

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return self._serialize(j) if j else None

    @staticmethod
    def _serialize(job: dict[str, Any]) -> dict[str, Any]:
        tail = list(job.get("tail") or [])
        return {
            "id": job["id"],
            "status": job["status"],
            "tasks": list(job["tasks"]),
            "consult_llm": bool(job["consult_llm"]),
            "dataset_only": bool(job["dataset_only"]),
            "epochs": int(job["epochs"]),
            "started": job["started"],
            "finished": job["finished"],
            "elapsed_s": round(
                (job["finished"] or time.time()) - float(job["started"]), 2
            ),
            "rc": job["rc"],
            "error": job.get("error"),
            "log_path": job.get("log_path"),
            "tail": "\n".join(tail[-40:]),
            "execution_dispatched": False,
        }

    def start(
        self,
        tasks: Optional[list[str] | str] = None,
        *,
        consult_llm: bool = True,
        dataset_only: bool = False,
        epochs: int = 12,
        auto_limit: int = 3,
    ) -> dict[str, Any]:
        from tools.teacher_distill_oas import OAS_TEACHER_BLUEPRINTS

        if isinstance(tasks, str):
            raw_t = tasks.strip()
            if raw_t.lower() in ("", "auto", "auto_weak", "weak"):
                resolved = select_auto_weak_tasks(limit=auto_limit)
            else:
                resolved = [x.strip() for x in raw_t.split(",") if x.strip()]
        elif isinstance(tasks, list) and tasks:
            resolved = [str(x).strip() for x in tasks if str(x).strip()]
        else:
            resolved = select_auto_weak_tasks(limit=auto_limit)

        allowed = [t for t in resolved if is_task_allowed(t) and t in OAS_TEACHER_BLUEPRINTS]
        rejected = [t for t in resolved if t not in allowed]
        if not allowed:
            avail = ", ".join(sorted(OAS_TEACHER_BLUEPRINTS.keys())[:10])
            raise ValueError(
                f"未匹配到支持大模型带教蒸馏蓝图的任务（传入：{resolved}）。可选示例：{avail}"
            )

        epochs_clamped = max(4, min(32, int(epochs or 12)))

        with self._lock:
            active = next((j for j in self._jobs.values() if j["status"] == "running"), None)
            if active is not None:
                raise RuntimeError(f"已有后台带教蒸馏作业正在运行：{active['id']}（任务：{', '.join(active['tasks'])}）")
            jid = "distill-" + uuid.uuid4().hex[:8]
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_file = LOG_DIR / f"{jid}.log"
            job: dict[str, Any] = {
                "id": jid,
                "status": "running",
                "tasks": allowed,
                "rejected_tasks": rejected,
                "consult_llm": bool(consult_llm),
                "dataset_only": bool(dataset_only),
                "epochs": epochs_clamped,
                "started": time.time(),
                "finished": None,
                "rc": None,
                "error": None,
                "log_path": str(log_file),
                "tail": deque(maxlen=120),
            }
            self._jobs[jid] = job

        def _worker():
            try:
                if self._runner_fn is not None:
                    rc, lines = self._runner_fn(allowed, consult_llm, dataset_only, epochs_clamped)
                    with self._lock:
                        for ln in lines:
                            job["tail"].append(str(ln))
                        job["rc"] = int(rc)
                        job["status"] = "done" if int(rc) == 0 else "error"
                        job["finished"] = time.time()
                    return

                py = _distill_python()
                script_target = SCRIPT_PATH if SCRIPT_PATH.is_file() else SCRIPT_PATH.with_suffix(".pyc")
                if script_target.is_file():
                    cmd = [
                        str(py), "-B", "-X", "utf8",
                        str(script_target),
                        "--tasks", ",".join(allowed),
                        "--epochs", str(epochs_clamped),
                    ]
                else:
                    cmd = [
                        str(py), "-B", "-X", "utf8",
                        "-c",
                        "import sys; from tools.teacher_distill_oas import main; raise SystemExit(main(sys.argv[1:]))",
                        "--tasks", ",".join(allowed),
                        "--epochs", str(epochs_clamped),
                    ]
                if consult_llm:
                    cmd.append("--consult-llm")
                if dataset_only:
                    cmd.append("--dataset-only")
                with log_file.open("w", encoding="utf-8") as fh:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(WORKSPACE),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        clean = line.rstrip("\r\n")
                        fh.write(clean + "\n")
                        fh.flush()
                        with self._lock:
                            job["tail"].append(clean)
                    rc = proc.wait()
                with self._lock:
                    job["rc"] = rc
                    job["status"] = "done" if rc == 0 else "error"
                    job["finished"] = time.time()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job["status"] = "error"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished"] = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        out = self.get_job(jid) or {}
        out["rejected_tasks"] = rejected
        return out


distill_manager = TeacherDistillManager()


def attach_routes(app) -> TeacherDistillManager:
    from fastapi import Body, HTTPException

    @app.get("/tomoe-ai/teacher/distill/jobs")
    def teacher_distill_jobs():
        return {
            "ok": True,
            "jobs": distill_manager.list_jobs(),
            "distillable_tasks": list_distillable_tasks(),
            "recommended_weak_tasks": select_auto_weak_tasks(limit=3),
            "execution_dispatched": False,
        }

    @app.get("/tomoe-ai/teacher/distill/jobs/{job_id}")
    def teacher_distill_job_detail(job_id: str):
        j = distill_manager.get_job(job_id)
        if not j:
            raise HTTPException(404, f"未知蒸馏作业：{job_id}")
        return {"ok": True, **j}

    @app.post("/tomoe-ai/teacher/distill")
    def teacher_distill_start(body: dict = Body(default={})):
        body = body if isinstance(body, dict) else {}
        try:
            job = distill_manager.start(
                tasks=body.get("tasks"),
                consult_llm=bool(body.get("consult_llm", True)),
                dataset_only=bool(body.get("dataset_only", False)),
                epochs=int(body.get("epochs") or 12),
                auto_limit=int(body.get("auto_limit") or 3),
            )
            return {"ok": True, "job": job}
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    return distill_manager
