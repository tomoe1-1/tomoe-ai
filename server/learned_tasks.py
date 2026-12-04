"""新任务注册 + CfC bootstrap 数据准备 — 自动学习闭环的「学习+注册」环节。

关键事实
--------
* autotrain 的 `training_scope.tasks = "all"`（training/liquid/auto_config.json），
  所以新任务进入 native_tasks.json 且有成功轨迹后会被自动纳入训练，无需改白名单。
* 注册默认 gate 占位 `verdict=NO_DATA`，新任务不能被实机执行，直到有证据。
* _train scope 不改现有白名单文件本体；只原子改 native_tasks.json + 写学习台账
  models/learned_tasks.json（审计用）。

写入安全
--------
* register_task 需要 confirm=True（防止误注册），写前备份 native_tasks.json。
* bootstrap 把 explorer 的安全轨迹转成训练快照清单，落 data/learned/<task>/，
  不伪造成功标签（只标记 candidate，需人工/回执确认后才成 expert 数据）。

CLI
---
    python server/learned_tasks.py --selftest
    python server/learned_tasks.py --register NewActivity --name 新活动 --confirm
    python server/learned_tasks.py --bootstrap AreaBoss --trajectory <id>
    python server/learned_tasks.py --list

HTTP（app.py 挂载）
------------------
    GET  /tomoe-ai/learned/tasks
    POST /tomoe-ai/learned/tasks/register   body {id,name,confirm:true}
    POST /tomoe-ai/learned/bootstrap        body {task, trajectory_id?}
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
NATIVE = WORKSPACE / "server" / "native_tasks.json"
LEDGER = WORKSPACE / "models" / "learned_tasks.json"
GATE = WORKSPACE / "models" / "gate_report.json"
TRAJ = WORKSPACE / "data" / "exploration" / "trajectories.jsonl"
LEARNED = WORKSPACE / "data" / "learned"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _read_json(p: Path, default=None):
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(p)


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(WORKSPACE))
    except ValueError:
        return str(p)


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def list_learned() -> list[dict]:
    return _read_json(LEDGER, {}).get("tasks", [])


def register_task(task_id: str, name: str | None = None, *, confirm: bool,
                  depth: str = "learned_candidate") -> dict:
    """原子注册新任务。confirm=False 时只返回预览不写入。"""
    if not confirm:
        return {"would_register": task_id, "confirm_required": True,
                "note": "需 confirm=true 才写入"}
    if not task_id or not isinstance(task_id, str):
        raise ValueError("task_id 无效")
    data = _read_json(NATIVE, {"version": 1, "tasks": []})
    tasks = data.get("tasks") or []
    existing = {str(t.get("id")) for t in tasks if isinstance(t, dict)}
    if task_id in existing:
        return {"registered": False, "reason": "already_exists", "id": task_id}
    # 备份
    if NATIVE.exists():
        bak = NATIVE.with_name(NATIVE.name + ".bak-learned-" +
                               datetime.now().strftime("%Y%m%d-%H%M%S"))
        shutil.copy2(NATIVE, bak)
    tasks.append({"id": task_id, "name": name or task_id,
                  "depth": depth, "learned": True,
                  "registered_at": _now()})
    data["tasks"] = tasks
    data["updated"] = _now()
    _write_json(NATIVE, data)
    # gate 占位：NO_DATA，禁止执行直到有证据
    gate = _read_json(GATE, {"tasks": {}})
    gate.setdefault("tasks", {})[task_id] = {
        "name": name or task_id, "verdict": "NO_DATA",
        "n": 0, "episodes": 0, "note": "learned task awaiting CfC evidence",
        "registered_at": _now(),
    }
    _write_json(GATE, gate)
    # 台账
    ledger = _read_json(LEDGER, {"schema_version": 1, "tasks": []})
    ledger["tasks"] = [t for t in ledger.get("tasks", [])
                       if t.get("id") != task_id]
    ledger["tasks"].append({
        "id": task_id, "name": name or task_id,
        "status": "registered", "registered_at": _now(),
        "bootstrap": None,
    })
    _write_json(LEDGER, ledger)
    return {"registered": True, "id": task_id, "name": name or task_id,
            "gate_verdict": "NO_DATA", "autotrain_auto_included": True}


def bootstrap(task: str, trajectory_id: str | None = None) -> dict:
    """把安全轨迹转成 bootstrap 快照清单（不伪造专家标签）。
    autotrain 之后会用真实成功轨迹训练；这里只准备数据与台账。"""
    trajs = [t for t in _read_jsonl(TRAJ) if t.get("task") == task]
    if trajectory_id:
        trajs = [t for t in trajs if t.get("id") == trajectory_id]
    if not trajs:
        return {"bootstrapped": False, "reason": "no_trajectory",
                "task": task}
    traj = trajs[-1]
    out_dir = LEARNED / task
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "task": task,
        "prepared_at": _now(),
        "source_trajectory": traj.get("id"),
        "step_count": traj.get("step_count"),
        "safe_step_count": traj.get("safe_step_count"),
        "execution_dispatched": traj.get("execution_dispatched", False),
        "note": ("candidate observations only; not expert labels. "
                 "CfC training requires success trajectories + gate evidence."),
        "steps": traj.get("steps", []),
    }
    snapshot = out_dir / "snapshot.json"
    _write_json(snapshot, manifest)
    # 更新台账
    ledger = _read_json(LEDGER, {"schema_version": 1, "tasks": []})
    found = False
    for t in ledger.get("tasks", []):
        if t.get("id") == task:
            t["bootstrap"] = {"prepared_at": _now(),
                              "trajectory": traj.get("id"),
                              "snapshot": _rel(snapshot)}
            t["status"] = "bootstrapped_pending_data"
            found = True
            break
    if not found:
        ledger.setdefault("tasks", []).append({
            "id": task, "status": "bootstrapped_pending_data",
            "bootstrap": {"prepared_at": _now(), "trajectory": traj.get("id")},
        })
    _write_json(LEDGER, ledger)
    return {"bootstrapped": True, "task": task,
            "trajectory": traj.get("id"),
            "snapshot": _rel(snapshot),
            "next": ("await success trajectories + gate; "
                     "autotrain tasks=all will include automatically")}


def _selftest() -> int:
    import tempfile
    global NATIVE, LEDGER, GATE, TRAJ, LEARNED
    orig = (NATIVE, LEDGER, GATE, TRAJ, LEARNED)
    rc = 1
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            NATIVE = root / "native_tasks.json"
            LEDGER = root / "learned_tasks.json"
            GATE = root / "gate_report.json"
            TRAJ = root / "trajectories.jsonl"
            LEARNED = root / "learned"
            _write_json(NATIVE, {"version": 1,
                                 "tasks": [{"id": "AreaBoss", "name": "地域鬼王"}]})
            preview = register_task("NewEvent", "新活动", confirm=False)
            if not preview.get("confirm_required"):
                print("SELFTEST FAIL: 未强制确认")
                return 1
            r = register_task("NewEvent", "新活动", confirm=True)
            if not r.get("registered"):
                print("SELFTEST FAIL: 注册失败", r)
                return 1
            g = _read_json(GATE, {})
            if g["tasks"]["NewEvent"]["verdict"] != "NO_DATA":
                print("SELFTEST FAIL: gate 占位错误")
                return 1
            b = bootstrap("NewEvent")
            if b.get("bootstrapped"):
                print("SELFTEST FAIL: 无轨迹却 bootstrap 成功")
                return 1
            with TRAJ.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": "t1", "task": "NewEvent",
                                    "step_count": 3, "safe_step_count": 2,
                                    "execution_dispatched": False,
                                    "steps": []}) + "\n")
            b = bootstrap("NewEvent")
            if not b.get("bootstrapped"):
                print("SELFTEST FAIL: bootstrap 失败", b)
                return 1
            print("SELFTEST PASS (register + gate placeholder + bootstrap)")
            rc = 0
    finally:
        NATIVE, LEDGER, GATE, TRAJ, LEARNED = orig
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="新任务注册与 CfC bootstrap")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--register", metavar="ID")
    ap.add_argument("--name", metavar="NAME")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--bootstrap", metavar="TASK")
    ap.add_argument("--trajectory", metavar="ID")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    if args.register:
        print(json.dumps(register_task(args.register, args.name,
                                       confirm=args.confirm), ensure_ascii=False))
        return 0

    if args.bootstrap:
        print(json.dumps(bootstrap(args.bootstrap, args.trajectory), ensure_ascii=False))
        return 0

    if args.list:
        print(json.dumps({"count": len(list_learned()),
                          "tasks": list_learned()}, ensure_ascii=False))
        return 0

    ap.print_help()
    return 0


def attach_routes(app) -> "object":
    from fastapi import HTTPException

    @app.get("/tomoe-ai/learned/tasks")
    def learned_tasks():
        return {"count": len(list_learned()), "tasks": list_learned()}

    @app.post("/tomoe-ai/learned/tasks/register")
    def learned_register(body: dict):
        try:
            return register_task(body.get("id"), body.get("name"),
                                 confirm=bool(body.get("confirm", False)))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/tomoe-ai/learned/bootstrap")
    def learned_bootstrap(body: dict):
        task = body.get("task")
        if not task:
            raise HTTPException(400, "需要 task")
        return bootstrap(task, body.get("trajectory_id"))

    return {"attached": True}


if __name__ == "__main__":
    sys.exit(main())
