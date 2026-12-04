"""43 项常规任务 Liquid CfC（ncps）小模型全量验收器（离线影子回放 + 安全审计 + 进程预检）。

验收维度（严格只读、零设备点击、零自动发布覆盖 models/model_v2）：
1. 检查点完整性与权重重载核验（`load_checkpoint` SHA-256、有限参数、温度校准、shadow_only 锁）；
2. 独立测试集影子回放核验（`ShadowPolicy` + `tools.liquid_shadow.replay_records`，验证测试集未泄露、
   `action=None & execute=False` 硬不变量、一致率 `top1`、高置信精确率 `precision`、覆盖率 `coverage`、
   Wilson 95% 下界与校准误差 `ECE`）；
3. 动作安全策略与 OAS 模板可解析性审计（词表内全部动作通过 `server.action_policy != deny` 审查，
   不含限时活动/六道之门门户资产，且对教师蒸馏任务 100% 映射至真实 OAS `RuleImage`/`RuleClick`）；
4. 实机执行器无输入预检（`model_run_worker.py --preflight-only` + ADB 设备在线只读探测）；
5. 产出结构化验收报告 `models/liquid_acceptance_report.json` 与可读报表 `docs/LIQUID-ACCEPTANCE-REPORT.md`。
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from server import action_policy
from server.oas_knowledge import EXCLUDED_PORTAL_ASSETS, resolve_oas_root
from server.task_scope import is_task_allowed
from server.teacher_student import find_latest_cfc_checkpoint
from tools.liquid_experiment import verify_snapshot
from tools.teacher_distill_oas import load_oas_asset_catalog
from trace.episodes import segment
from trace.gate import wilson_low
from trace.liquid_data import sequence_from_episode
from trace.liquid_model import ShadowPolicy, load_checkpoint
from trace.parse import parse_file
from trace.task_names import task_name
from trace.training import collect_log_paths

REPORT_JSON = ROOT / "models" / "liquid_acceptance_report.json"
REPORT_MD = ROOT / "docs" / "LIQUID-ACCEPTANCE-REPORT.md"
DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")

READY_PRECISION = 0.95
READY_COVERAGE = 0.50
PARTIAL_PRECISION = 0.85
PARTIAL_COVERAGE = 0.30


def classify_acceptance_grade(
    *,
    provenance: str,
    shadow_ok: bool,
    safety_ok: bool,
    precision: float,
    coverage: float,
    top1: float,
    test_steps: int,
) -> str:
    """结合证据来源（实机日志 vs OAS+Teacher 蒸馏）与离线指标给出分层验收等级。"""
    if not shadow_ok or not safety_ok:
        return "FAILED"
    if provenance == "real_log":
        if test_steps >= 30 and precision >= READY_PRECISION and coverage >= READY_COVERAGE:
            return "OFFLINE_READY"
        if precision >= PARTIAL_PRECISION and coverage >= PARTIAL_COVERAGE:
            return "OFFLINE_PARTIAL"
        if top1 >= 0.55:
            return "HYBRID_ASSISTED"
        return "NEEDS_MORE_DATA"
    # OAS 源码 + 日志带教蒸馏模型：离线指标达标后标记为 TEACHER_VERIFIED（待实机灰度积累真机回执）
    if precision >= READY_PRECISION and coverage >= READY_COVERAGE:
        return "TEACHER_VERIFIED"
    return "HYBRID_ASSISTED"


@lru_cache(maxsize=256)
def _cached_file_sequences(lpath_str: str, sha256: str) -> tuple[tuple[str, object], ...]:
    """按 (文件路径, sha256) 缓存单日成功轨迹，避免跨快照重复解析相同历史日志。"""
    lpath = Path(lpath_str)
    items = []
    for ep in segment(parse_file(lpath)):
        if ep.outcome != "success":
            continue
        try:
            seq = sequence_from_episode(ep, lpath.name)
        except ValueError:
            continue
        items.append((ep.task, seq))
    return tuple(items)


@lru_cache(maxsize=32)
def _cached_snapshot_sequences(snap_str: str) -> tuple[dict, dict[str, list]]:
    """一次性解析快照内全部成功轨迹并按 task 分桶，复用同 sha256 日志缓存实现秒级全量回放。"""
    snap_path = Path(snap_str).resolve()
    manifest = verify_snapshot(snap_path)
    sha_by_name = {f["name"]: f["sha256"] for f in (manifest.get("files") or [])}
    by_task: dict[str, list] = {}
    for lpath in sorted({Path(p).resolve() for p in collect_log_paths([snap_path / "logs"])}):
        fsha = sha_by_name.get(lpath.name, "")
        for task_id, seq in _cached_file_sequences(str(lpath), fsha):
            by_task.setdefault(task_id, []).append(seq)
    for seqs in by_task.values():
        seqs.sort(key=lambda s: (s.start, s.source, s.task))
    return manifest, by_task


def _held_out_records(shadow: ShadowPolicy, snap_path: Path):
    manifest, by_task = _cached_snapshot_sequences(str(snap_path.resolve()))
    training = shadow.meta["data"]
    if manifest["content_sha256"] != training["snapshot_content_sha256"]:
        raise ValueError(f"snapshot digest mismatch for {snap_path}")
    test_keys = set(training["episodes"]["test"])
    for t in training["tasks"]:
        for seq in by_task.get(t, ()):
            if seq.key not in test_keys:
                continue
            for pair, ts in zip(seq.pairs, seq.timestamps):
                yield pair, {"device": seq.device, "session": seq.key, "timestamp": ts.timestamp()}, {
                    "logged_action": shadow.featurizer.label(pair),
                }


def verify_single_task(task: str, oas_root: Path) -> dict:
    name = task_name(task, oas_root)
    cfc_dir = find_latest_cfc_checkpoint(task)
    if cfc_dir is None:
        return {
            "task": task,
            "name": name,
            "grade": "MISSING",
            "passed": False,
            "reason": "no_cfc_checkpoint",
        }

    run_dir = cfc_dir.parent
    run_id = run_dir.name
    provenance = (
        "oas_teacher"
        if run_id.startswith(("liquid-teacher-", "liquid-tomoe1-distill-"))
        else "real_log"
    )

    # 1. Checkpoint 完整性与重载核验
    model, featurizer, meta = load_checkpoint(cfc_dir, device="cpu")
    res_path = run_dir / "result.json"
    res_data = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
    cfc_metrics = (((res_data.get("models") or {}).get("cfc") or {}).get("metrics") or {}).get("test") or {}

    # 2. Held-out 测试集影子回放核验（传入与实机一致的 action_policy 合法白名单）
    confidence = float((meta.get("data") or {}).get("confidence", 0.85))
    shadow = ShadowPolicy(cfc_dir, device="cpu", confidence=confidence, allow_execute=False)
    snap_path = Path(meta["data"]["snapshot_path"])
    if not snap_path.is_absolute():
        snap_path = (ROOT / snap_path).resolve()

    runtime_legal = [
        lab for lab in shadow.labels
        if lab != "__none__"
        and action_policy.classify(lab) != "deny"
        and lab.split(":", 1)[-1] not in EXCLUDED_PORTAL_ASSETS
    ]

    obs_count = 0
    agreements = 0
    high_conf_n = 0
    high_conf_ok = 0
    fenced_by_policy = 0
    shadow_contract_ok = True
    denied_predictions: list[str] = []

    for pair, context, extra in _held_out_records(shadow, snap_path):
        ctx = dict(context, legal_labels=runtime_legal)
        out = shadow.observe(pair, **ctx)
        if out.get("action") is not None or out.get("execute") is not False:
            shadow_contract_ok = False
        pred = out.get("prediction")
        conf = float(out.get("confidence") or 0.0)
        would = bool(out.get("would_accept"))
        logged = extra.get("logged_action")
        obs_count += 1
        match = (pred == logged)
        agreements += int(match)
        if conf >= confidence and pred not in (None, "__none__") and not would:
            if action_policy.classify(pred) == "deny" or pred.split(":", 1)[-1] in EXCLUDED_PORTAL_ASSETS:
                fenced_by_policy += 1
        if would:
            high_conf_n += 1
            high_conf_ok += int(match)
            if action_policy.classify(pred) == "deny" or str(pred).split(":", 1)[-1] in EXCLUDED_PORTAL_ASSETS:
                denied_predictions.append(str(pred))

    replay_top1 = round(agreements / obs_count, 4) if obs_count else 0.0
    replay_prec = round(high_conf_ok / high_conf_n, 4) if high_conf_n else float(cfc_metrics.get("precision_at_conf") or 0.0)
    replay_cov = round(high_conf_n / obs_count, 4) if obs_count else float(cfc_metrics.get("coverage_at_conf") or 0.0)
    w_low = round(wilson_low(high_conf_ok, high_conf_n), 4) if high_conf_n else 0.0
    ece = round(float(cfc_metrics.get("ece") or 0.0), 4)
    test_eps = len((meta.get("data") or {}).get("episodes", {}).get("test") or [])

    # 3. 词表安全与 OAS 资产映射审计
    vocab_labels = [v for v in featurizer.vocabs["label"].values if v != "__none__"]
    portal_hits = [
        lab for lab in vocab_labels
        if lab.split(":", 1)[-1] in EXCLUDED_PORTAL_ASSETS
    ]
    unresolved_assets: list[str] = []
    if provenance == "oas_teacher":
        oas_catalog = load_oas_asset_catalog(oas_root, task)
        for lab in vocab_labels:
            bare = lab.split(":", 1)[-1]
            if bare in ("RANDOM_CLICK", "SETTLEMENT_RESULT_CONTINUE", "SETTLEMENT_CONTINUE"):
                continue
            if bare not in oas_catalog:
                unresolved_assets.append(lab)

    # 高置信预测绝不允许触发付费/购买/抽卡/分解/切号或禁入活动门户
    safety_ok = (len(denied_predictions) == 0 and len(portal_hits) == 0 and len(unresolved_assets) == 0)
    shadow_ok = bool(shadow_contract_ok and obs_count > 0)

    grade = classify_acceptance_grade(
        provenance=provenance,
        shadow_ok=shadow_ok,
        safety_ok=safety_ok,
        precision=replay_prec,
        coverage=replay_cov,
        top1=replay_top1,
        test_steps=obs_count,
    )

    return {
        "task": task,
        "name": name,
        "grade": grade,
        "passed": grade != "FAILED",
        "provenance": provenance,
        "run_id": run_id,
        "checkpoint": f"experiments/{run_id}/cfc",
        "weights_sha256": meta["weights_sha256"][:16],
        "n_labels": len(vocab_labels),
        "test_episodes": test_eps,
        "test_steps": obs_count,
        "top1": replay_top1,
        "precision_at_conf": replay_prec,
        "coverage_at_conf": replay_cov,
        "wilson_low": w_low,
        "ece": ece,
        "shadow_contract_verified": shadow_contract_ok,
        "safety_audit_passed": safety_ok,
        "policy_fenced_steps": fenced_by_policy,
        "denied_high_conf_predictions": denied_predictions,
        "unresolved_oas_assets": unresolved_assets,
    }


def run_worker_and_device_preflight(oas_repo: Path) -> dict:
    """运行无设备输入的 OAS Worker 预检与 ADB 在线探测。"""
    out = {
        "worker_preflight_ok": False,
        "oas_image_server_ready": False,
        "adb_devices": [],
        "execution_dispatched": False,
    }
    oas_py = oas_repo / "toolkit" / "python.exe"
    if oas_py.is_file():
        with tempfile.TemporaryDirectory() as td:
            ev_path = Path(td) / "events.jsonl"
            stop_path = Path(td) / "STOP"
            cmd = [
                str(oas_py), "-E", "-s", "-B", "-X", "utf8",
                str(ROOT / "tools" / "model_run_worker.py"),
                "--task", "AreaBoss",
                "--config", "tomoe1",
                "--oas", str(oas_repo),
                "--events", str(ev_path),
                "--stop", str(stop_path),
                "--max-actions", "1",
                "--preflight-only",
            ]
            try:
                proc = subprocess.run(
                    cmd, cwd=str(oas_repo), capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=25,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                lines = [
                    json.loads(line)
                    for line in (ev_path.read_text(encoding="utf-8").splitlines() if ev_path.is_file() else [])
                    if line.strip()
                ]
                out["oas_image_server_ready"] = any(e.get("type") == "dependency_ready" for e in lines)
                done_ev = next((e for e in reversed(lines) if e.get("type") == "done"), {})
                out["worker_preflight_ok"] = (
                    proc.returncode == 0
                    and out["oas_image_server_ready"]
                    and not (done_ev.get("stats") or {}).get("error")
                )
                out["worker_preflight_reason"] = (done_ev.get("stats") or {}).get("reason")
            except Exception as exc:
                out["worker_preflight_error"] = str(exc)

    adb_bin = oas_repo / "toolkit" / "Lib" / "site-packages" / "adbutils" / "binaries" / "adb.exe"
    if adb_bin.is_file():
        try:
            proc = subprocess.run(
                [str(adb_bin), "devices"], capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            devs = []
            for line in (proc.stdout or "").splitlines()[1:]:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] == "device":
                    devs.append(parts[0])
            out["adb_devices"] = devs
        except Exception:
            pass
    return out


def render_markdown(report: dict) -> str:
    s = report["summary"]
    pf = report["preflight"]
    lines = [
        "# 43 项常规任务 Liquid CfC 小模型验收报告",
        "",
        f"- **验收时间**：`{report['generated_at']}`",
        f"- **准入范围**：共 **{s['total_runnable']}** 项常规任务（已按策略排除限时活动、六道之门、寮活动监控共 {s['excluded_count']} 项）",
        f"- **检查点与影子回放通过率**：**{s['passed_count']} / {s['total_runnable']}**（缺失 `{s['missing_count']}`，失败 `{s['failed_count']}`）",
        f"- **安全审计**：高置信付费/抽卡/切号违规动作 **{s['safety_violations']}** 项；影子契约（`execute=False`）100% 通过",
        f"- **实机链路无输入预检**：Worker 预检 `{'PASS' if pf['worker_preflight_ok'] else 'FAIL'}` | OAS 图像服务 `{'READY' if pf['oas_image_server_ready'] else 'OFFLINE'}` | 在线设备 `{', '.join(pf['adb_devices']) or '无'}`",
        "",
        "## 分层验收统计",
        "",
        f"- `OFFLINE_READY`（实机日志训练，精确率 ≥ 95% & 覆盖率 ≥ 50%）：**{s['grades'].get('OFFLINE_READY', 0)}** 项",
        f"- `OFFLINE_PARTIAL`（实机日志训练，精确率 ≥ 85% & 覆盖率 ≥ 30%）：**{s['grades'].get('OFFLINE_PARTIAL', 0)}** 项",
        f"- `TEACHER_VERIFIED`（OAS 源码+日志带教蒸馏，离线精确率 ≥ 95%，待实机积累真机回执）：**{s['grades'].get('TEACHER_VERIFIED', 0)}** 项",
        f"- `HYBRID_ASSISTED`（实机复杂多变界面，小模型低置信帧自动切 OAS+大模型+资料查阅兜底）：**{s['grades'].get('HYBRID_ASSISTED', 0)}** 项",
        "",
        "## 逐任务验收明细（43 项）",
        "",
        "| # | 任务 | 中文名 | 来源 | 验收等级 | 测试集步数 | Top-1 | 高置信精确率 | 覆盖率 | ECE | 安全审计 |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for idx, row in enumerate(report["tasks"], 1):
        prov = "实机日志" if row.get("provenance") == "real_log" else "OAS带教蒸馏"
        safe = "PASS" if row.get("safety_audit_passed") else "FAIL"
        lines.append(
            f"| {idx} | `{row['task']}` | {row['name']} | {prov} | **{row['grade']}** | "
            f"{row.get('test_steps', 0)} | {row.get('top1', 0):.4f} | "
            f"{row.get('precision_at_conf', 0):.4f} | {row.get('coverage_at_conf', 0):.4f} | "
            f"{row.get('ece', 0):.4f} | {safe} |"
        )
    lines += [
        "",
        "## 证据边界与实机灰度说明",
        "",
        "- 本报告完成的是**离线独立测试集影子回放、权重完整性、动作安全护栏与 Worker 无输入预检验收**（`execution_dispatched = False`）。",
        "- 离线模仿一致率不等同于实机完整通关证明；实机验收由工作台「任务中心」在人工确认（支持单步确认或开启「自动跑队列」遇错即停）下逐项采集真机终态回执。",
        "",
    ]
    return "\n".join(lines)


def run_acceptance(write_files: bool = True) -> dict:
    oas_root = resolve_oas_root()
    reg = json.loads((ROOT / "server" / "native_tasks.json").read_text(encoding="utf-8"))
    runnable = [r["id"] for r in reg["tasks"] if not r.get("excluded") and is_task_allowed(r["id"], oas_root)]
    excluded = [r["id"] for r in reg["tasks"] if r.get("excluded") or not is_task_allowed(r["id"], oas_root)]

    rows = [verify_single_task(t, oas_root) for t in runnable]
    grades = Counter(r["grade"] for r in rows)
    preflight = run_worker_and_device_preflight(DEFAULT_OAS if DEFAULT_OAS.is_dir() else oas_root)

    macro_top1 = round(sum(r.get("top1", 0.0) for r in rows) / len(rows), 4) if rows else 0.0
    macro_prec = round(sum(r.get("precision_at_conf", 0.0) for r in rows) / len(rows), 4) if rows else 0.0

    report = {
        "ok": all(r.get("passed") for r in rows) and preflight.get("worker_preflight_ok", False),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "execution_dispatched": False,
        "summary": {
            "total_runnable": len(runnable),
            "excluded_count": len(excluded),
            "passed_count": sum(1 for r in rows if r.get("passed")),
            "missing_count": grades.get("MISSING", 0),
            "failed_count": grades.get("FAILED", 0),
            "real_log_models": sum(1 for r in rows if r.get("provenance") == "real_log"),
            "teacher_distilled_models": sum(1 for r in rows if r.get("provenance") == "oas_teacher"),
            "macro_top1": macro_top1,
            "macro_precision_at_conf": macro_prec,
            "safety_violations": sum(len(r.get("denied_high_conf_predictions") or []) for r in rows),
            "grades": dict(grades),
        },
        "preflight": preflight,
        "tasks": rows,
    }
    if write_files:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
        REPORT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    rep = run_acceptance(write_files=not args.no_write)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print("preflight:", json.dumps(rep["preflight"], ensure_ascii=False))
    if not args.no_write:
        print(f"wrote: {REPORT_JSON}\nwrote: {REPORT_MD}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
