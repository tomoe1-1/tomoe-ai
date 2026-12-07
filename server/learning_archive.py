"""成功步骤与完整任务轨迹 OAS 格式归档飞轮 —— 只记成功，失败不记。

大模型给出的只是离散动作 id；坐标只能来自本地模板命中(step.tap)。
归档写成 OAS 原生日志行(trace/parse.py + trace/episodes.py + trace/liquid_data.py 可解析)，
落 datasets/snap-auto-*/logs/，并可按 append-only 协议追加到 data/expert_logs/，
供 CfC 液态小模型训练(outcomes=("success",))与 gate 评估直接消费。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:  # trace 是 namespace package，优先于标准库 trace
    sys.path.insert(0, str(_ROOT))
DATASETS = _ROOT / "datasets"
EXPERT_LOGS = _ROOT / "data" / "expert_logs"

OAS_SCHED_START = "Scheduler: Start task `{task}`"
OAS_SCHED_END = "Scheduler: End task `{task}`"
OAS_UI_PAGE = "[UI] {page}"
OAS_CLICK = "[{dur:.2f}s] Click ( {x}, {y}) @ {target}"
OAS_OUTCOME = "Click result captured in two fresh frames: {target}; changed={changed}"
OAS_VERIFIED = "Click response verified before next input: {target}"
SOURCE = "control.py:0127"
SCHED_SOURCE = "script.py:0900"
UI_SOURCE = "game_ui.py:0180"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> datetime:
    return datetime.now()


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value)
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
    return _now()


def _bare_oas_target(target: str) -> str:
    """OAS Click 日志行里的 @ TARGET 不带 click: 前缀（parse.py / canonical_target 约定）。"""
    t = target.strip()
    if t.startswith("click:"):
        return t[len("click:"):]
    return t


def _is_success(step: Mapping) -> bool:
    """只有明确成功/已验证的步骤才归档；其余一律不记。"""
    if str(step.get("outcome", "")).lower() == "success":
        return True
    if step.get("verified") is True and step.get("changed", True) is not False:
        return True
    return False


def _validate_step(step: Mapping) -> tuple[dict | None, str | None]:
    if not _is_success(step):
        return None, "failed_or_unverified_not_recorded"
    target = step.get("target") or step.get("label") or step.get("action")
    if not isinstance(target, str) or not target.strip():
        return None, "no_discrete_target"
    tap = step.get("tap") or step.get("point") or {}
    x, y = tap.get("x"), tap.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None, "no_local_template_coordinate"
    x, y = int(x), int(y)
    if x < 0 or y < 0:
        return None, "invalid_coordinate"
    return {
        "target": target.strip(),
        "oas_target": _bare_oas_target(target),
        "x": x,
        "y": y,
        "dt": _parse_ts(step.get("ts")),
        "dur": float(step.get("duration") or 0.30),
        "changed": bool(step.get("changed", True)),
        "page": step.get("page"),
    }, None


def archive_step(step: Mapping, *, task=None, out_dir=None,
                 snapshot_id=None) -> dict:
    """归档单步成功动作（保持 3 行精简格式向后兼容）。"""
    parsed, err = _validate_step(step)
    raw_target = step.get("target") or step.get("label") or step.get("action")
    if err or parsed is None:
        return {"archived": False, "reason": err or "invalid_step", "target": raw_target}

    ts0 = _ts(parsed["dt"])
    root = Path(out_dir) if out_dir else DATASETS
    snap = root / (snapshot_id or f"snap-auto-{_now().strftime('%Y%m%d-%H%M%S')}-hybrid")
    logs = snap / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{parsed['dt'].strftime('%Y-%m-%d')}_tomoe2.txt"

    lines = [
        f"{ts0} | {SOURCE} | INFO | " + OAS_CLICK.format(
            dur=parsed["dur"], x=parsed["x"], y=parsed["y"], target=parsed["target"]) + "\n",
        f"{ts0} | {SOURCE} | INFO | " + OAS_OUTCOME.format(
            target=parsed["target"], changed=parsed["changed"]) + "\n",
        f"{ts0} | {SOURCE} | INFO | " + OAS_VERIFIED.format(target=parsed["target"]) + "\n",
    ]
    with log_path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)

    _write_manifest(snap)
    return {
        "archived": True, "target": parsed["target"], "task": task,
        "x": parsed["x"], "y": parsed["y"], "snapshot": str(snap), "log": str(log_path),
    }


def _seed_append_only_expert_log(expert_path: Path, datasets_root: Path) -> None:
    """若当日归档快照已存在同名日志，先复制最长已校验前缀，遵守 liquid_auto append-only 约束。"""
    if expert_path.exists():
        return
    best_bytes = b""
    for mf in datasets_root.glob("snap-*/manifest.json"):
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        raw_files = meta.get("files") or []
        if isinstance(raw_files, dict):
            items = [
                {"name": str(k), **(v if isinstance(v, dict) else {})}
                for k, v in raw_files.items()
            ]
        elif isinstance(raw_files, list):
            items = [x for x in raw_files if isinstance(x, dict)]
        else:
            items = []
        for item in items:
            if item.get("name") == expert_path.name:
                cand = mf.parent / "logs" / expert_path.name
                if cand.is_file():
                    raw = cand.read_bytes()
                    exp_size = item.get("size")
                    exp_sha = item.get("sha256")
                    size_ok = (exp_size is None) or (len(raw) == exp_size)
                    sha_ok = (not exp_sha) or (_sha256(raw) == exp_sha)
                    if size_ok and sha_ok and len(raw) > len(best_bytes):
                        best_bytes = raw
    expert_path.parent.mkdir(parents=True, exist_ok=True)
    if best_bytes:
        expert_path.write_bytes(best_bytes)


def archive_episode(
    steps: Iterable[Mapping],
    *,
    task: str,
    instance: str = "tomoe1",
    episode_outcome: str = "success",
    out_dir: str | Path | None = None,
    snapshot_id: str | None = None,
    sync_expert_logs: bool = False,
    expert_logs_dir: str | Path | None = None,
) -> dict:
    """归档完整任务成功轨迹（含 Scheduler Start/End 与 [UI] page_xxx），直接喂给 CfC 小模型训练。

    约束：
    - episode_outcome != 'success' 时整条轨迹拒绝写入，绝不把失败/中断轨迹冒充专家样本。
    - 仅保留通过本地模板坐标与帧变化验证的步骤；时间戳强制单调不减。
    """
    if not task or not isinstance(task, str):
        return {"archived": False, "reason": "missing_task", "archived_count": 0, "rejected_count": 0}
    if str(episode_outcome).lower() != "success":
        return {"archived": False, "reason": "episode_not_successful", "archived_count": 0, "rejected_count": 0}
    if instance not in ("tomoe1", "tomoe2"):
        instance = "tomoe1"

    valid_steps: list[dict] = []
    rejected: list[dict] = []
    for raw in steps:
        parsed, err = _validate_step(raw)
        if err or parsed is None:
            rejected.append({"target": raw.get("target") or raw.get("label"), "reason": err})
        else:
            valid_steps.append(parsed)

    if not valid_steps:
        return {
            "archived": False,
            "reason": "no_verified_steps",
            "archived_count": 0,
            "rejected_count": len(rejected),
            "rejected": rejected,
        }

    # 保证时间戳严格单调不减，且全部位于同一天内以符合跨日切分约束
    base_day = valid_steps[0]["dt"].date()
    cursor = valid_steps[0]["dt"]
    lines: list[str] = []
    start_dt = cursor
    lines.append(f"{_ts(start_dt)} | {SCHED_SOURCE} | INFO | " + OAS_SCHED_START.format(task=task) + "\n")

    last_page = None
    archived_items = []
    for s in valid_steps:
        dt = s["dt"]
        if dt.date() != base_day or dt < cursor:
            dt = cursor + timedelta(milliseconds=50)
        cursor = dt
        page = s.get("page")
        if isinstance(page, str) and page.startswith("page_") and page != last_page:
            lines.append(f"{_ts(cursor)} | {UI_SOURCE} | INFO | " + OAS_UI_PAGE.format(page=page) + "\n")
            last_page = page
        cursor = cursor + timedelta(milliseconds=10)
        t_str = _ts(cursor)
        oas_t = s["oas_target"]
        lines.append(f"{t_str} | {SOURCE} | INFO | " + OAS_CLICK.format(
            dur=s["dur"], x=s["x"], y=s["y"], target=oas_t) + "\n")
        lines.append(f"{t_str} | {SOURCE} | INFO | " + OAS_OUTCOME.format(
            target=oas_t, changed=s["changed"]) + "\n")
        lines.append(f"{t_str} | {SOURCE} | INFO | " + OAS_VERIFIED.format(target=oas_t) + "\n")
        archived_items.append({"target": s["target"], "oas_target": oas_t,
                               "page": page, "x": s["x"], "y": s["y"]})

    end_dt = cursor + timedelta(milliseconds=50)
    lines.append(f"{_ts(end_dt)} | {SCHED_SOURCE} | INFO | " + OAS_SCHED_END.format(task=task) + "\n")

    root = Path(out_dir) if out_dir else DATASETS
    snap = root / (snapshot_id or f"snap-auto-teacher-{_now().strftime('%Y%m%d-%H%M%S-%f')}")
    logs = snap / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fname = f"{base_day.isoformat()}_{instance}.txt"
    log_path = logs / fname
    with log_path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)
    _write_manifest(snap)

    expert_file = None
    if sync_expert_logs:
        exp_dir = Path(expert_logs_dir) if expert_logs_dir else EXPERT_LOGS
        ep = exp_dir / fname
        _seed_append_only_expert_log(ep, root)
        with ep.open("a", encoding="utf-8") as fh:
            fh.writelines(lines)
        expert_file = str(ep)

    return {
        "archived": True,
        "task": task,
        "instance": instance,
        "archived_count": len(archived_items),
        "rejected_count": len(rejected),
        "archived_steps": archived_items,
        "rejected": rejected,
        "snapshot": str(snap),
        "snapshot_id": snap.name,
        "log": str(log_path),
        "expert_log": expert_file,
    }


def _write_manifest(snap: Path):
    files = []
    for p in sorted((snap / "logs").glob("*.txt")):
        data = p.read_bytes()
        files.append({"name": p.name, "size": len(data),
                      "sha256": _sha256(data), "source_dir": "hybrid_archive"})
    digest = _sha256(json.dumps([(f["name"], f["sha256"]) for f in files]).encode("utf-8"))
    manifest = {
        "snapshot_id": snap.name,
        "created_at": _now().isoformat(timespec="seconds"),
        "content_sha256": digest,
        "files": files,
    }
    (snap / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def archive_steps(steps: Iterable[Mapping], *, task=None, out_dir=None,
                  snapshot_id=None) -> dict:
    """批量归档单步动作。成功写入、失败进 rejected 审计，绝不混入训练。"""
    archived, rejected = [], []
    for step in steps:
        r = archive_step(step, task=task, out_dir=out_dir, snapshot_id=snapshot_id)
        if r.get("archived"):
            archived.append({k: r[k] for k in ("target", "x", "y", "task")})
        else:
            rejected.append({"target": r.get("target"), "reason": r.get("reason")})
    return {
        "archived_count": len(archived),
        "rejected_count": len(rejected),
        "archived": archived,
        "rejected": rejected,
        "snapshot_id": snapshot_id,
    }


def attach_routes(app):
    from fastapi import Body

    @app.post("/tomoe-ai/learning/archive")
    def learning_archive(body: dict = Body(...)):
        steps = body.get("steps") or []
        if body.get("as_episode"):
            return archive_episode(
                steps,
                task=str(body.get("task") or ""),
                instance=str(body.get("instance") or "tomoe1"),
                episode_outcome=str(body.get("outcome") or "success"),
                sync_expert_logs=bool(body.get("sync_expert_logs", False)),
            )
        return archive_steps(steps, task=body.get("task"))

    @app.get("/tomoe-ai/learning/policy")
    def learning_policy():
        return {
            "archive_only_success": True,
            "episode_distillation_supported": True,
            "reject_failed": True,
            "coordinates_from_model": False,
            "coordinate_source": "local_template_tap",
            "oas_log_compatible": True,
            "training_consumer": "trace/liquid_data.py outcomes=('success',)",
            "execution_dispatched": False,
        }


def _selftest():
    import tempfile
    from trace.episodes import segment
    from trace.liquid_data import sequence_from_episode
    from trace.parse import parse_file

    steps = [
        {"outcome": "success", "page": "page_main",
         "target": "click:I_MAIN_GOTO_EXPLORATION",
         "tap": {"x": 520, "y": 160}, "ts": "2026-11-25 10:00:00.100"},
        {"outcome": "success", "page": "page_exploration",
         "target": "click:I_EXPLORATION_GOTO_SOUL_ZONE",
         "tap": {"x": 380, "y": 640}, "ts": "2026-11-25 10:00:02.200"},
    ]
    with tempfile.TemporaryDirectory() as td:
        ep_res = archive_episode(steps, task="FallenSun", instance="tomoe2",
                                 out_dir=td, snapshot_id="snap-ep-test")
        assert ep_res["archived"] and ep_res["archived_count"] == 2, ep_res
        eps = segment(parse_file(ep_res["log"]))
        assert len(eps) == 1 and eps[0].outcome == "success" and eps[0].task == "FallenSun", eps
        seq = sequence_from_episode(eps[0], Path(ep_res["log"]).name)
        assert len(seq.pairs) == 2 and seq.pairs[0].page == "page_main", seq
    print("SELFTEST PASS (episode distillation -> CfC ActionSequence)")


if __name__ == "__main__":
    _selftest()
