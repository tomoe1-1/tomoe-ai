"""只读探索器 — 把「发现→采集→打标」串成可审计轨迹（不派发游戏输入）。

职责
----
* 消费 native_run_worker / model_run_worker 写出的 events.jsonl（只读），
  结合截图目录，构建 data/exploration/trajectories.jsonl。
* 每一步动作都过 server.action_policy 的 fail-closed 门禁：
  deny 动作不进可执行轨迹，只进审计（rejected）。
* 从 discovery 的 confirmed 候选读取引导清单，仅作「下一轮要采什么页面」的线索，
  不自动触发设备。
* 全程无设备输入、无 OAS 依赖，可用现有离线数据验证。

CLI
---
    python server/explorer.py --selftest
    python server/explorer.py --build-events <events.jsonl> --task AreaBoss \
        [--shots <dir>] [--label page_new]
    python server/explorer.py --guide   # 列出 discovery confirmed 候选的采集引导
    python server/explorer.py --trajectories [--task AreaBoss]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
TRAJ = WORKSPACE / "data" / "exploration" / "trajectories.jsonl"
DISCOVERY = WORKSPACE / "data" / "discovery" / "candidates.jsonl"

try:
    from server import action_policy, discovery
except ModuleNotFoundError:
    import action_policy
    import discovery


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _append_jsonl(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _target_of(ev: dict) -> str | None:
    """从 action 事件里提取 target（兼容 tag / label / target 字段）。"""
    for k in ("target", "tag", "label", "action"):
        v = ev.get(k)
        if isinstance(v, str) and v:
            return v
    return None


def build_trajectory(events_path: Path, task: str, *, shots: Path | None = None,
                     label: str | None = None, record: bool = True) -> dict:
    """从 events.jsonl 构建一条带安全审计的轨迹。"""
    events = _read_jsonl(events_path)
    # 只取 action/start/done，按 ts 排序（缺 ts 的保持原序）
    actions = [e for e in events if e.get("type") in ("action", "start", "done")]
    actions.sort(key=lambda e: e.get("ts") or 0)
    steps = []
    rejected = []
    for ev in actions:
        if ev.get("type") != "action":
            continue
        target = _target_of(ev)
        verdict = action_policy.classify(target)
        step = {
            "ts": ev.get("ts"),
            "page": ev.get("page"),
            "target": target,
            "verdict": verdict,
            "safe": verdict == "allow",
            "reason": (action_policy.deny_reason(target)
                       if verdict == "deny" else
                       action_policy.allow_category(target)),
            "source": ev.get("source"),
            "event": {k: v for k, v in ev.items() if k in
                      ("page", "tag", "reason", "would_stop", "offline_image")},
        }
        # 关联截图（若事件里带路径）
        for k in ("png", "png_path", "screenshot"):
            if ev.get(k):
                sp = Path(ev[k])
                if sp.exists():
                    step["png_sha256"] = hashlib.sha256(sp.read_bytes()).hexdigest()
                    step["png_path"] = str(sp)
                break
        steps.append(step)
        if verdict == "deny":
            rejected.append({"target": target, "reason": step["reason"]})

    traj = {
        "id": hashlib.sha256(
            f"{events_path}|{task}|{len(actions)}".encode()).hexdigest()[:12],
        "built_at": _now(),
        "task": task,
        "label": label,
        "events_file": str(events_path),
        "shots_dir": str(shots) if shots else None,
        "source": "offline_events",
        "step_count": len(steps),
        "safe_step_count": sum(1 for s in steps if s["safe"]),
        "rejected": rejected,
        "steps": steps,
        "execution_dispatched": False,  # 硬约束：本轨迹从未派发任何游戏输入
    }
    if record:
        _append_jsonl(TRAJ, traj)
    return traj


def guide() -> list[dict]:
    """列出 discovery confirmed 候选的采集引导（仅线索，不触发设备）。"""
    rows = discovery._load_candidates()
    return [{
        "sha8": r.get("id"),
        "label": r.get("label"),
        "detail": r.get("detail"),
        "why": "confirmed new screen — needs guided capture",
    } for r in rows if r.get("status") == "confirmed"]


# ---- selftest：用合成 events 验证构建 + 安全过滤 ---------------------------

def _selftest() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ev = Path(td) / "events.jsonl"
        ev.write_text("\n".join(json.dumps(x) for x in [
            {"type": "start", "task": "AreaBoss", "ts": 1},
            {"type": "action", "page": "page_main", "tag": "I_AREA_BOSS", "ts": 2},
            {"type": "action", "page": "page_main", "tag": "I_S_BUY_UP", "ts": 3},
            {"type": "action", "page": "page_main", "tag": "I_SUMMON", "ts": 4},
            {"type": "action", "page": "page_main", "tag": "UI_UI_BACK_YELLOW", "ts": 5},
            {"type": "done", "stats": {"actions": 4}, "ts": 6},
        ]), encoding="utf-8")
        traj = build_trajectory(ev, "AreaBoss", record=False)
        tags = [(s["target"], s["verdict"]) for s in traj["steps"]]
        print("SELFTEST steps:", tags)
        safe = traj["safe_step_count"]
        if safe != 2 or traj["step_count"] != 4 or len(traj["rejected"]) != 2:
            print(f"SELFTEST FAIL: safe={safe} steps={traj['step_count']} "
                  f"rejected={len(traj['rejected'])}")
            return 1
        if traj["execution_dispatched"]:
            print("SELFTEST FAIL: 轨迹标记了执行派发")
            return 1
        print("SELFTEST PASS (offline build + safety filter)")
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="只读探索器")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-events", metavar="JSONL")
    ap.add_argument("--task", metavar="TASK", default="AreaBoss")
    ap.add_argument("--shots", metavar="DIR")
    ap.add_argument("--label", metavar="LABEL")
    ap.add_argument("--guide", action="store_true")
    ap.add_argument("--trajectories", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    if args.build_events:
        traj = build_trajectory(Path(args.build_events), args.task,
                                shots=Path(args.shots) if args.shots else None,
                                label=args.label)
        print(json.dumps({
            "id": traj["id"], "task": traj["task"],
            "step_count": traj["step_count"],
            "safe_step_count": traj["safe_step_count"],
            "rejected": traj["rejected"],
        }, ensure_ascii=False))
        return 0

    if args.guide:
        rows = guide()
        print(json.dumps({"count": len(rows), "guide": rows}, ensure_ascii=False))
        return 0

    if args.trajectories:
        rows = _read_jsonl(TRAJ)
        if args.task:
            rows = [r for r in rows if r.get("task") == args.task]
        print(json.dumps({"count": len(rows), "trajectories": rows}, ensure_ascii=False))
        return 0

    ap.print_help()
    return 0


# ---- HTTP 路由（供 app.py 挂载；全部只读，不派发设备输入）-----------------

def attach_routes(app) -> "object":
    from fastapi import HTTPException  # 延迟导入：CLI 不需要 fastapi

    @app.get("/tomoe-ai/exploration/guide")
    def exploration_guide():
        rows = guide()
        return {"count": len(rows), "guide": rows}

    @app.get("/tomoe-ai/exploration/trajectories")
    def exploration_trajectories(task: str | None = None):
        rows = _read_jsonl(TRAJ)
        if task:
            rows = [r for r in rows if r.get("task") == task]
        return {"count": len(rows), "trajectories": rows}

    @app.post("/tomoe-ai/exploration/policy")
    def exploration_policy(body: dict):
        target = body.get("target")
        return {
            "target": target,
            "class": action_policy.classify(target),
            "safe": action_policy.is_safe(target),
            "deny_reason": action_policy.deny_reason(target),
            "allow_category": action_policy.allow_category(target),
        }

    return {"attached": True}


if __name__ == "__main__":
    sys.exit(main())
