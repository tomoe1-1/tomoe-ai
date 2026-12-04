"""Isolated CfC/GRU/MLP comparison on successful, timed task episodes.

Defaults to the newest existing frozen snapshot and one task (RyouToppa).
There is intentionally no --promote or --execute. The automatic scheduler
may call this same isolated entrypoint; model/report files live in experiments/.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np

from trace.features import RUNTIME_DROP, RUNTIME_DROP_CATS, build_featurizer
from trace.gate import build_gate_report
from trace.labels import merge_labels, merge_probs
from trace.liquid_data import (TimeConfig, auto_days, encode_sequences, flatten,
                               load_sequences, split_sequences, time_statistics)
from trace.training import (ROLES, apply_temperature, collect_log_paths,
                            encode_labels, evaluate, fit_temperature)
from tools.experiment import freeze_snapshot, load_candidate, sha256_file, snapshot_files
from tools.train_status import write_run_status

TRAINING_OPTIONS = ("hidden", "epochs", "batch", "unroll", "lr", "l2", "patience",
                    "seed", "confidence", "threads", "device", "min_test_steps",
                    "min_test_episodes")
EXTENDED_DEFAULTS = {
    "arch": "v1",
    "dropout": 0.0,
    "label_smoothing": 0.0,
    "cfc_mode": "default",
    "backbone_layers": 1,
    "scheduler": "none",
    "adaptive_batch": False,
    "min_steps_per_epoch": 0,
    "ema_decay": 0.0,
}
IDENTITY_OPTIONS = tuple(key for key in TRAINING_OPTIONS if key not in ("device", "threads"))


def verify_snapshot(snapshot):
    snapshot = Path(snapshot).resolve()
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    actual = snapshot_files(snapshot / "logs")
    expected = manifest["files"]
    actual_keys = [(f["name"], f["size"], f["sha256"]) for f in actual]
    expected_keys = [(f["name"], f["size"], f["sha256"]) for f in expected]
    if not actual or actual_keys != expected_keys:
        raise ValueError(f"snapshot files no longer match the manifest: {snapshot}")
    digest = hashlib.sha256(json.dumps(
        [(f["name"], f["sha256"]) for f in actual]).encode()).hexdigest()
    if digest != manifest["content_sha256"]:
        raise ValueError(f"snapshot content digest mismatch: {snapshot}")
    return manifest


def resolve_snapshot(value=None):
    if value:
        path = Path(value)
        if not path.is_absolute():
            path = (ROOT / "datasets" / path if (ROOT / "datasets" / path).is_dir()
                    else ROOT / path)
        return path.resolve()
    candidates = []
    for file in (ROOT / "datasets").glob("snap-*/manifest.json"):
        if file.parent.name.startswith("snap-auto-"):
            continue
        meta = json.loads(file.read_text(encoding="utf-8"))
        candidates.append((meta["created_at"], file.parent.name, file.parent))
    if not candidates:
        raise ValueError("no frozen snapshots; supply --logs with verified expert log directories")
    return max(candidates)[2]


def code_fingerprint():
    paths = sorted((ROOT / "trace").glob("*.py"))
    paths += [ROOT / "tools" / name for name in
              ("liquid_experiment.py", "liquid_shadow.py", "experiment.py")]
    paths += [ROOT / "training" / "liquid" / "requirements.txt"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def pin_incumbent(source, run_dir):
    source = Path(source)
    paths = [source / "model_v2.npz", source / "model_v2.json"]
    if not all(path.is_file() for path in paths):
        return None
    content = [path.read_bytes() for path in paths]
    if any(path.read_bytes() != data for path, data in zip(paths, content)):
        raise ValueError("incumbent changed while being pinned; rerun the isolated experiment")
    target = run_dir / "incumbent"
    target.mkdir(exist_ok=False)
    for path, data in zip(paths, content):
        (target / path.name).write_bytes(data)
    return target


def incumbent_metrics(directory, pairs_by_role, confidence):
    if directory is None:
        return None
    predict, featurizer, payload = load_candidate(directory)
    metrics = {}
    for role in ("val", "test"):
        pairs = pairs_by_role[role]
        raw = np.stack([predict(p) for p in pairs])
        labels = merge_labels(encode_labels(pairs, featurizer), featurizer)
        probs = merge_probs(raw, featurizer)
        metrics[role] = evaluate(pairs, labels, probs, featurizer, confidence)
    return {"kind": payload.get("kind", "softmax"), "metrics": metrics,
            "weights_sha256": sha256_file(directory / "model_v2.npz"),
            "metadata_sha256": sha256_file(directory / "model_v2.json"),
            "note": "Frozen reference with its own full label vocabulary and historical calibration; not retrained."}


def shadow_checks(models, current, data, confidence, min_steps, min_episodes):
    candidate = models["cfc"]["metrics"]["test"]
    checks = [
        (f"test steps >= {min_steps}", data["steps"]["test"] >= min_steps),
        (f"independent test episodes >= {min_episodes}",
         data["episode_counts"]["test"] >= min_episodes),
        (f"precision@{confidence:g} >= 0.90", candidate["precision_at_conf"] >= 0.90),
        (f"coverage@{confidence:g} >= 0.30", candidate["coverage_at_conf"] >= 0.30),
        ("calibration ECE <= 0.15", candidate["ece"] <= 0.15),
        ("unknown test label rate <= 5%", candidate["unknown_labels"] / candidate["n"] <= 0.05),
        ("saved checkpoint reload matches", models["cfc"]["reload_verified"]),
    ]
    references = {kind: models[kind]["metrics"]["test"] for kind in ("mlp", "gru") if kind in models}
    if current is not None:
        references["incumbent"] = current["metrics"]["test"]
    for name, metrics in references.items():
        checks.append((f"test top-1 no worse than {name} by >1pp",
                       candidate["top1"] >= metrics["top1"] - 0.01))
    passed = all(ok for _, ok in checks)
    return {
        "mode": "shadow_only", "execute": False, "promoted": False,
        "offline_checks_passed": passed,
        "decision": "continue_read_only_shadow" if passed else "keep_existing_and_collect_data",
        "checks": [{"name": name, "passed": bool(ok)} for name, ok in checks],
        "live_success_rate_verified": False,
    }


def prepare_dataset(snapshot, args):
    """Shared preparation for manual training and scheduler deduplication."""
    manifest = verify_snapshot(snapshot)
    sequences, audit = load_sequences(collect_log_paths([snapshot / "logs"]), [args.task])
    return prepare_sequences(manifest, sequences, audit, args)


def prepare_sequences(manifest, sequences, audit, args):
    """Prepare already parsed task episodes; batch planning need not reparse logs."""
    if args.val_days or args.test_days:
        if not args.val_days or not args.test_days:
            raise ValueError("supply both --val-days and --test-days")
        val_days = [s.strip() for s in args.val_days.split(",") if s.strip()]
        test_days = [s.strip() for s in args.test_days.split(",") if s.strip()]
    else:
        val_days, test_days = auto_days(sequences, args.min_test_steps, args.min_test_episodes)
    roles, data = split_sequences(sequences, val_days, test_days)
    config = TimeConfig(max_delta_s=args.max_delta, reset_gap_s=args.reset_gap,
                        scale_s=args.time_scale)
    pairs = {r: flatten(roles[r]) for r in ROLES}
    featurizer = build_featurizer(pairs["train"],
                                 drop=tuple(RUNTIME_DROP) + tuple(RUNTIME_DROP_CATS))
    encoded = {r: encode_sequences(roles[r], featurizer, config) for r in ROLES}
    labels = {r: np.concatenate([s.labels for s in encoded[r]]) for r in ROLES}
    data.update(audit=audit, time_statistics={r: time_statistics(roles[r], config) for r in ROLES},
                time_config=asdict(config), feature_dim=featurizer.dim,
                n_labels=len(featurizer.vocabs["label"]),
                instances=sorted({s.device for items in roles.values() for s in items}),
                unknown_labels={r: int((labels[r] < 0).sum()) for r in ROLES})
    return {"manifest": manifest, "roles": roles, "data": data, "config": config,
            "pairs": pairs, "featurizer": featurizer, "encoded": encoded, "labels": labels}


def training_identity(prepared, args):
    """Hash actual task inputs/labels, not unrelated log growth or audit counts."""
    opts = {key: getattr(args, key) for key in IDENTITY_OPTIONS}
    for key, default in EXTENDED_DEFAULTS.items():
        val = getattr(args, key, default)
        if val != default:
            opts[key] = val
    digest = hashlib.sha256(json.dumps({
        "protocol_version": 2, "model": "cfc", "task": args.task,
        "options": opts,
        "time_config": asdict(prepared["config"]),
        "featurizer": prepared["featurizer"].to_dict(),
    }, sort_keys=True).encode())
    for role in ROLES:
        digest.update(role.encode())
        for seq in prepared["encoded"][role]:
            digest.update(seq.sequence.key.encode())
            for array, dtype in ((seq.features, "<f4"), (seq.labels, "<i8"),
                                 (seq.deltas, "<f4"), (seq.resets, "u1")):
                digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def phase(run_id, name, label, **extra):
    write_run_status(run_id, {"state": "running", "phase": name,
                             "phase_label": label, "primary_model": "cfc",
                             "mode": "shadow_only", "execute": False, **extra})


def write_report(directory, result):
    data = result["data"]
    lines = ["# CfC 时序策略对照实验", "",
             f"- 任务：`{result['task']}`；快照：`{result['snapshot_id']}`",
             f"- 日期：{data['days']}",
             f"- 完整任务数：{data['episode_counts']}；动作数：{data['steps']}",
             f"- 结果：**{result['deployment']['decision']}**；执行权限始终关闭。", "",
             "| 模型 | 验证 top-1 | 测试 top-1 | 高置信精确率 | 覆盖率 | ECE | 参数量 | 单步 p95 ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind, model in result["models"].items():
        val, test = model["metrics"]["val"], model["metrics"]["test"]
        lines.append(f"| {kind} | {val['top1']:.4f} | {test['top1']:.4f} | "
                     f"{test['precision_at_conf']:.4f} | {test['coverage_at_conf']:.4f} | "
                     f"{test['ece']:.4f} | {model['fit']['parameters']} | "
                     f"{model['latency']['p95_ms']:.3f} |")
    if result["incumbent"] is not None:
        model = result["incumbent"]
        val, test = model["metrics"]["val"], model["metrics"]["test"]
        lines.append(f"| incumbent ({model['kind']}) | {val['top1']:.4f} | "
                     f"{test['top1']:.4f} | {test['precision_at_conf']:.4f} | "
                     f"{test['coverage_at_conf']:.4f} | {test['ece']:.4f} | — | — |")
    lines += ["", f"置信阈值：{result['hyperparams']['confidence']}。"
              "MLP/GRU/CfC 使用同一训练特征、任务划分和时间特征。", "", "## 离线检查", ""]
    for check in result["deployment"]["checks"]:
        lines.append(f"- {'PASS' if check['passed'] else 'FAIL'} — {check['name']}")
    lines += ["", "## 证据边界", "",
              "- 这是使用真实历史状态/前序动作的模仿学习评估，不是模型自主执行后的任务成功率。",
              "- 动作不一致不等于实机误操作；没有测量真实胜率、卡死率或闭环收益。",
              "- 失败/中断轨迹未作为专家标签；词表和训练只用训练集，选模与温度校准只用验证集。",
              "- 单步延迟只含预热后的策略前向计算，不含截图、识别、合法性检查或设备通信。",
              "- 未修改 models/、视觉模型、启动器、自动训练任务或现有停止规则。", "",
              "## 只读影子回放", "", "```powershell",
              "& training/liquid/.venv/Scripts/python.exe tools/liquid_shadow.py "
              f"--model experiments/{result['run_id']}/cfc", "```", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    source_fingerprint = code_fingerprint()
    if args.logs:
        logs = [Path(value) for item in args.logs for value in item.split(";") if value]
        # The old freeze helper deduplicates names; reject conflicting content first.
        seen = {}
        for path in collect_log_paths(logs):
            digest = sha256_file(path)
            if path.name in seen and seen[path.name] != digest:
                raise ValueError(f"conflicting expert logs with the same name: {path.name}")
            seen[path.name] = digest
        snapshot, _, _ = freeze_snapshot(logs)
    else:
        snapshot = resolve_snapshot(args.snapshot)
    prepared = prepare_dataset(snapshot, args)
    manifest, data = prepared["manifest"], prepared["data"]
    config, pairs, featurizer = prepared["config"], prepared["pairs"], prepared["featurizer"]
    encoded, labels = prepared["encoded"], prepared["labels"]
    identity = training_identity(prepared, args)
    run_id = args.run_id or f"liquid-{datetime.now():%Y%m%d-%H%M%S-%f}-{args.task}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", run_id):
        raise ValueError("run ID must be a simple filename, not a path")
    run_dir = ROOT / "experiments" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "dataset.json").write_text(json.dumps({
        "snapshot_path": str(snapshot), "snapshot_id": manifest["snapshot_id"],
        "snapshot_content_sha256": manifest["content_sha256"],
        "code_sha256": source_fingerprint, "training_identity": identity,
        "training_identity_version": 2, "data": data,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"snapshot: {snapshot}\ntask: {args.task}\ndays: {data['days']}\n"
          f"episodes: {data['episode_counts']} steps: {data['steps']}\n"
          f"features: {featurizer.dim} labels: {len(featurizer.vocabs['label'])}\n"
          f"unknown labels: {data['unknown_labels']}\nartifacts: {run_dir}", flush=True)
    if args.inspect:
        print("Inspection only: no PyTorch import, training, promotion or device input.")
        return {"run_id": run_id, "data": data, "inspection_only": True}
    phase(run_id, "prepare", "准备 CfC 时序实验", snapshot=snapshot.name, task=args.task)
    try:
        import torch
        from trace.liquid_model import TemporalPolicy, load_checkpoint, save_checkpoint
        from trace.liquid_training import (fit_policy, forward_latency, known_nll,
                                           probabilities, seed_everything)
        from ncps.torch import CfCCell  # Preflight before spending time on any baseline.
    except ImportError as exc:
        raise ImportError("run training/liquid/setup.ps1, then use its .venv/Scripts/python.exe") from exc
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    torch.set_num_threads(args.threads)
    incumbent = incumbent_metrics(pin_incumbent(Path(args.current_model), run_dir), pairs, args.confidence)
    models = {}
    kinds = ("cfc",) if getattr(args, "models", "all") == "cfc" else ("mlp", "gru", "cfc")
    for kind in kinds:
        phase(run_id, "train", f"训练 {kind.upper()} {'主模型' if kind == 'cfc' else '对照模型'}",
              training_model=kind, task=args.task, epochs=args.epochs)
        seed_everything(args.seed)
        model = TemporalPolicy(
            kind, featurizer.dim, len(featurizer.vocabs["label"]),
            args.hidden, config,
            arch=args.arch, dropout=args.dropout,
            cfc_mode=args.cfc_mode, backbone_layers=args.backbone_layers,
        )
        fit = fit_policy(model, encoded["train"], encoded["val"], device=device,
                         epochs=args.epochs, batch=args.batch, unroll=args.unroll,
                         lr=args.lr, l2=args.l2, patience=args.patience, seed=args.seed,
                         label_smoothing=args.label_smoothing, scheduler=args.scheduler,
                         adaptive_batch=args.adaptive_batch,
                         min_steps_per_epoch=args.min_steps_per_epoch,
                         ema_decay=args.ema_decay,
                         on_epoch=lambda epoch, _kind=kind: phase(
                             run_id, "train", f"训练 {_kind.upper()}：{epoch['epoch']}/{args.epochs}",
                             training_model=_kind, task=args.task, epochs=args.epochs,
                             epoch=epoch["epoch"], val_loss=epoch["val_loss"]))
        phase(run_id, "evaluate", f"评估 {kind.upper()}", training_model=kind, task=args.task)
        raw = {r: probabilities(model, encoded[r], device, args.batch, args.unroll)
               for r in ("val", "test")}
        n_val_known = int((labels["val"] >= 0).sum())
        if args.arch == "v3":
            temp_lo = 0.90 if n_val_known < 100 else 0.75
            temp_prior = 10.0 if n_val_known < 100 else 5.0
        else:
            temp_lo = 0.85 if n_val_known < 80 else 0.70
            temp_prior = 8.0 if n_val_known < 80 else 4.0
        temperature = fit_temperature(raw["val"], labels["val"], lo=temp_lo, hi=8.0, prior_strength=temp_prior)
        calibrated = {r: apply_temperature(raw[r], temperature) for r in raw}
        val_nll_calibrated = known_nll(calibrated["val"], labels["val"])
        metrics = {r: evaluate(pairs[r], labels[r], calibrated[r], featurizer, args.confidence)
                   for r in raw}
        provenance = {
            "tasks": [args.task], "snapshot_path": str(snapshot),
            "instances": data["instances"],
            "snapshot_id": manifest["snapshot_id"],
            "snapshot_content_sha256": manifest["content_sha256"],
            "days": data["days"], "episodes": data["episodes"],
            "code_sha256": source_fingerprint, "seed": args.seed,
            "training_identity": identity,
            "training_identity_version": 2,
            "best_epoch": fit["best_epoch"], "confidence": args.confidence,
            "cadence": "one pre-action observation per actual controller decision",
        }
        checkpoint = save_checkpoint(run_dir / kind, model, featurizer, temperature, provenance)
        reloaded, _, _ = load_checkpoint(run_dir / kind, device)
        reloaded_probs = apply_temperature(
            probabilities(reloaded, encoded["test"], device, args.batch, args.unroll), temperature)
        reload_verified = bool(np.allclose(reloaded_probs, calibrated["test"], rtol=1e-5, atol=1e-6))
        if not reload_verified:
            raise ValueError(f"{kind} checkpoint reload changed predictions")
        models[kind] = {
            "fit": fit, "temperature": temperature,
            "val_nll_calibrated": round(float(val_nll_calibrated), 6),
            "metrics": metrics,
            "latency": forward_latency(reloaded, encoded["test"], device),
            "reload_verified": reload_verified, "weights_sha256": checkpoint["weights_sha256"],
        }
        print(f"{kind} test top1={metrics['test']['top1']:.4f} "
              f"precision={metrics['test']['precision_at_conf']:.4f} "
              f"coverage={metrics['test']['coverage_at_conf']:.4f} reload=PASS", flush=True)
        if kind == "cfc":
            gate = build_gate_report([args.task], pairs["test"], labels["test"],
                                     calibrated["test"], featurizer, args.confidence)
    if code_fingerprint() != source_fingerprint:
        raise ValueError("experiment source changed during training; rerun before using the candidate")
    result = {
        "run_id": run_id, "task": args.task, "snapshot_id": manifest["snapshot_id"],
        "snapshot_content_sha256": manifest["content_sha256"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "code_sha256": source_fingerprint, "training_identity": identity,
        "training_identity_version": 2, "data": data,
        "hyperparams": {
            **{key: getattr(args, key) for key in
               ("hidden", "epochs", "batch", "unroll", "lr", "l2", "patience",
                "seed", "confidence", "threads")},
            **{key: getattr(args, key) for key, default in EXTENDED_DEFAULTS.items()
               if getattr(args, key) != default},
        },
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "numpy": np.__version__, "ncps": importlib.metadata.version("ncps"),
                        "device": device},
        "models": models, "incumbent": incumbent, "cfc_gate": gate,
        "deployment": shadow_checks(models, incumbent, data, args.confidence,
                                    args.min_test_steps, args.min_test_episodes),
    }
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(run_dir, result)
    phase(run_id, "done", "CfC 本轮完成（仅影子模式）", state="done",
          decision=result["deployment"]["decision"], promoted=False,
          metrics=models["cfc"]["metrics"]["test"])
    print(f"decision: {result['deployment']['decision']} (execute=False, promoted=False)\n"
          f"report: {run_dir / 'report.md'}", flush=True)
    return result


def parse_args(argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--snapshot", help="frozen snapshot ID or directory; defaults to newest snapshot")
    source.add_argument("--logs", nargs="+", help="expert log directories to freeze; ';' separation also accepted")
    parser.add_argument("--task", default="RyouToppa")
    parser.add_argument("--run-id")
    parser.add_argument("--val-days")
    parser.add_argument("--test-days")
    parser.add_argument("--inspect", action="store_true", help="audit data without importing PyTorch")
    parser.add_argument("--current-model", default=str(ROOT / "models"))
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8, help="complete episodes per batch")
    parser.add_argument("--unroll", type=int, default=32, help="BPTT chunk length; memory carries across chunks")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.85)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--max-delta", type=float, default=60.0)
    parser.add_argument("--reset-gap", type=float, default=300.0)
    parser.add_argument("--min-test-steps", type=int, default=200)
    parser.add_argument("--min-test-episodes", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--arch", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--cfc-mode", choices=("default", "no_gate", "pure"), default="default")
    parser.add_argument("--backbone-layers", type=int, default=1)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--adaptive-batch", action="store_true")
    parser.add_argument("--min-steps-per-epoch", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--models", choices=("all", "cfc"), default="all")
    args = parser.parse_args(argv)
    for name in ("hidden", "epochs", "batch", "unroll", "patience", "threads",
                 "min_test_steps", "min_test_episodes", "backbone_layers"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.min_steps_per_epoch < 0:
        parser.error("--min-steps-per-epoch must be nonnegative")
    if not math.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    if not math.isfinite(args.label_smoothing) or not 0.0 <= args.label_smoothing < 0.5:
        parser.error("--label-smoothing must be in [0, 0.5)")
    if not math.isfinite(args.ema_decay) or not 0.0 <= args.ema_decay < 1.0:
        parser.error("--ema-decay must be in [0, 1)")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.l2) or args.l2 < 0:
        parser.error("learning rate must be positive and weight decay nonnegative")
    if not math.isfinite(args.confidence) or not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.task):
        parser.error("--task must be a task identifier, not a path")
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", args.run_id):
        parser.error("--run-id must be a simple filename, not a path")
    try:
        TimeConfig(max_delta_s=args.max_delta, reset_gap_s=args.reset_gap,
                   scale_s=args.time_scale)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None) -> int:
    try:
        run(parse_args(sys.argv[1:] if argv is None else argv))
        return 0
    except (ValueError, ImportError, FileExistsError) as exc:
        raise SystemExit(f"Liquid experiment stopped safely: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
