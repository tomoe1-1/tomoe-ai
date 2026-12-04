"""Isolated training experiment: freeze a snapshot, train a candidate,
evaluate it against the current model on the same held-out day, and promote
atomically only when every guard passes.

Nothing in models/ is written during training. A candidate lives in
experiments/<run_id>/; promotion copies it to models/ with backups first.

Usage (manual):
    python tools/experiment.py --logs <log_dir> \
        --val-days 2026-10-20 --test-days 2026-10-21 --promote

Usage (autotrain calls this; see tools/autotrain.py):
    python tools/experiment.py --logs <log_dir> --auto --promote

With ``--auto``, a newest day that has no usable evaluation pairs is skipped
so a small/incomplete tail log cannot make the whole cycle fail with test=0.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np

from trace.features import RUNTIME_DROP, RUNTIME_DROP_CATS, build_featurizer
from trace.gate import MAX_ECE, build_gate_report
from trace.labels import merge_labels, merge_probs
from trace.model import PolicyModel
from trace.training import (apply_temperature, build_dataset, collect_log_paths,
                            encode_labels, episode_day, evaluate,
                            fit_temperature, load_episodes, pairs_for,
                            train_mlp, train_softmax)
from train_status import write_run_status

DEFAULT_OAS = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
MODEL_DIR = WORKSPACE / "models"
DATASET_DIR = WORKSPACE / "datasets"
EXPERIMENT_DIR = WORKSPACE / "experiments"
NON_TASKS = {
    "GameUi", "GotoMain", "Restart", "Script", "Utils", "Component",
    "base_task.py", "__pycache__",
}


def phase(run_id: str, name: str, label: str, state: str = "running",
          **extra):
    """Publish a fine-grained training phase for the live console."""
    write_run_status(run_id, {
        "state": state, "phase": name, "phase_label": label, **extra})


# ---------------------------------------------------------------- utilities
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint() -> str:
    h = hashlib.sha256()
    files = sorted((WORKSPACE / "trace").glob("*.py"))
    files += [WORKSPACE / "tools" / "experiment.py"]
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


LOG_GLOB_PATTERNS = ("*_tomoe*.txt", "*_chess.txt")


def log_files(logs_dirs):
    """Collect log files from one or more dirs, covering tomoe + chess logs.

    Returns a sorted list of Path. Files with the same basename from
    different source dirs are de-duplicated (first dir wins) so snapshot
    naming (day = name[:10]) stays unambiguous.
    """
    if isinstance(logs_dirs, (str, Path)):
        logs_dirs = [logs_dirs]
    seen = set()
    out = []
    for d in logs_dirs:
        d = Path(d)
        for pat in LOG_GLOB_PATTERNS:
            for p in sorted(d.glob(pat)):
                if p.name in seen:
                    continue
                seen.add(p.name)
                out.append(p)
    return sorted(out, key=lambda p: p.name)


def snapshot_files(logs_dirs):
    out = []
    for p in log_files(logs_dirs):
        st = p.stat()
        out.append({"name": p.name, "size": st.st_size,
                    "mtime": int(st.st_mtime), "sha256": sha256_file(p),
                    "source_dir": str(p.parent)})
    return out


def freeze_snapshot(logs_dirs, snapshot_id: str = None):
    """Copy logs read-only into datasets/<id>/logs and write a manifest.

    logs_dirs may be a single Path or a list of Paths (autotrain passes
    multiple --logs values separated by ';').
    """
    files = snapshot_files(logs_dirs)
    if not files:
        dirs = _as_list(logs_dirs)
        raise SystemExit(
            f"no *_tomoe*.txt / *_chess.txt logs in "
            f"{'; '.join(str(d) for d in dirs)}")
    digest = hashlib.sha256(
        json.dumps([(f["name"], f["sha256"]) for f in files]).encode()
    ).hexdigest()
    latest = files[-1]["name"][:10]
    if snapshot_id is None:
        snapshot_id = f"snap-{latest}-{digest[:8]}"
    dest = DATASET_DIR / snapshot_id
    manifest = {
        "snapshot_id": snapshot_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": _logs_arg(logs_dirs),
        "content_sha256": digest,
        "code_sha256": code_fingerprint(),
        "files": files,
        "total_bytes": sum(f["size"] for f in files),
    }
    if dest.exists():
        old = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
        if old.get("content_sha256") != digest:
            raise SystemExit(
                f"snapshot {snapshot_id} already exists with different content; "
                "choose another id")
        disk = snapshot_files(dest / "logs")
        if [(f["name"], f["sha256"]) for f in disk] != \
                [(f["name"], f["sha256"]) for f in old.get("files", [])]:
            raise SystemExit(f"snapshot {snapshot_id} no longer matches its manifest")
        return dest, old, False
    (dest / "logs").mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(Path(f["source_dir"]) / f["name"], dest / "logs" / f["name"])
    (dest / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return dest, manifest, True


def _as_list(x):
    if isinstance(x, (str, Path)):
        return [Path(x)]
    return [Path(d) for d in x]


def _logs_arg(logs_dirs) -> str:
    if isinstance(logs_dirs, (str, Path)):
        return str(logs_dirs)
    return ";".join(str(d) for d in logs_dirs)


def activities(oas_repo: Path):
    tasks = oas_repo / "tasks"
    if not tasks.exists():
        return []
    return sorted(p.name for p in tasks.iterdir()
                  if p.is_dir() and p.name not in NON_TASKS)


def default_days(logs_dir: Path):
    """Reproducible, leakage-free split from the FROZEN snapshot.

    Returns (val_day, [test_days...]) with the newest day as test, the
    2nd-newest as validation, and ALL older days as training. This maximizes
    training data so the candidate baseline can compete with / exceed the
    currently deployed model (which was itself trained on a large history).
    Day-based split guarantees no leakage (test is strictly newer than train).
    Requires >=3 log days.
    """
    days = sorted({p.name[:10] for p in log_files(logs_dir)})
    if len(days) < 3:
        raise SystemExit(f"need >=3 log days for test+val, got {days}")
    return days[-2], [days[-1]]


MIN_TEST_PAIRS = 800


def choose_day_roles(episodes, train_outcomes=("success",),
                     eval_outcomes=("success",),
                     min_test_pairs=MIN_TEST_PAIRS):
    """Return (val_day, [test_days]) with data in all three roles.

    Days are ordered strictly train < val < test. The newest day with
    evaluation pairs wins; if it has an episode but no usable pairs (e.g.
    a startup/interrupted task), it is skipped instead of failing the run.

    The newest day alone is often too small to judge a model: right after
    midnight it may hold only a few hundred pairs, which collapses every
    per-task verdict to THIN (below ``min_episodes``), zeroes the certified
    count and leaves the promotion gate with no resolving power. When the
    chosen test window holds fewer than ``min_test_pairs`` pairs it is
    widened one day at a time -- still strictly newer than validation, so
    the split stays leakage-free.
    """
    days = sorted({episode_day(ep) for ep in episodes})
    if len(days) < 3:
        raise SystemExit(f"need >=3 log days for test+val, got {days}")
    eval_by_day = {
        day: pairs_for(
            [ep for ep in episodes if episode_day(ep) == day],
            eval_outcomes,
        )
        for day in days
    }
    for test_start in range(len(days) - 1, 1, -1):
        test_days = days[test_start:]
        test_count = sum(len(eval_by_day[d]) for d in test_days)
        if not test_count:
            continue
        # Keep widening while the window is too small to judge; stop at
        # index 2 so a validation day and a training day always remain.
        if test_count < min_test_pairs and test_start > 2:
            continue
        for val_index in range(test_start - 1, 0, -1):
            if not eval_by_day[days[val_index]]:
                continue
            train_episodes = [
                ep for ep in episodes if episode_day(ep) < days[val_index]
            ]
            if not pairs_for(train_episodes, train_outcomes):
                continue
            return days[val_index], list(test_days)
    raise SystemExit(
        "no auto day split has non-empty train/val/test pair sets: "
        f"days={days}")


def days_with_eval_data(logs_dir: Path, train_outcomes=("success",),
                        eval_outcomes=("success",)):
    """Parse a frozen log directory and pick a data-bearing day split."""
    episodes = load_episodes(collect_log_paths([str(logs_dir)]))
    return choose_day_roles(
        episodes, train_outcomes=train_outcomes, eval_outcomes=eval_outcomes)


def resolve_auto_days(logs_dir: Path, train_outcomes=("success",),
                      eval_outcomes=("success",)):
    """Return day *lists* ready for ``build_dataset``.

    ``choose_day_roles`` returns a scalar validation day; passing that scalar
    directly to ``build_dataset`` makes ``set(val_days)`` iterate characters
    and silently puts validation episodes into train.
    """
    val_day, test_days = days_with_eval_data(
        logs_dir, train_outcomes=train_outcomes, eval_outcomes=eval_outcomes)
    return [val_day], test_days


def model_probs(model, pairs, target_labels):
    """Old/new model probabilities aligned onto target_labels.

    Old label spellings are canonicalised first (e.g. every ``*_RANDOM_CLICK``
    onto ``RANDOM_CLICK``), so the incumbent is compared on the same action
    semantics as the candidate instead of losing that probability mass.
    """
    from trace.labels import canonical_target
    labels = model.labels
    raw = np.stack([model.probs(p) for p in pairs]) if pairs else np.zeros((0, len(labels)))
    index = {lab: i for i, lab in enumerate(target_labels)}
    out = np.zeros((len(pairs), len(target_labels)), dtype=np.float32)
    kept = 0.0
    for j, lab in enumerate(labels):
        kind, _, target = lab.partition(":")
        key = f"{kind}:{canonical_target(target)}"
        if key in index:
            out[:, index[key]] += raw[:, j]
            kept += float(raw[:, j].sum())
    total = float(raw.sum()) or 1.0
    return out, kept / total


def canonical(pairs, y, probs, fz):
    y2 = merge_labels(y, fz)
    p2 = merge_probs(probs, fz)
    return y2, p2, evaluate(pairs, y2, p2, fz)


def train_candidate(kind, Xtr, ytr, n_classes, args):
    t0 = time.time()
    if kind == "mlp":
        W1, b1, W2, b2 = train_mlp(
            Xtr, ytr, n_classes, hidden=args.hidden, epochs=args.epochs,
            batch=args.batch, lr=args.lr, l2=args.l2, seed=args.seed)
        state = {"kind": "mlp", "hidden": args.hidden,
                 "W1": W1, "b1": b1, "W2": W2, "b2": b2}
    else:
        W, b = train_softmax(
            Xtr, ytr, n_classes, epochs=args.epochs, batch=args.batch,
            lr=args.lr, l2=args.l2, seed=args.seed)
        state = {"kind": "softmax", "W": W, "b": b}
    return state, time.time() - t0


def save_candidate(state, fz, run_dir, meta):
    npz = run_dir / "model_v2.npz"
    js = run_dir / "model_v2.json"
    if state["kind"] == "mlp":
        np.savez(npz, W1=state["W1"], b1=state["b1"],
                 W2=state["W2"], b2=state["b2"])
    else:
        np.savez(npz, W=state["W"].astype(np.float32),
                 b=state["b"].astype(np.float32))
    payload = {
        "version": 2,
        "kind": state["kind"],
        "n_labels": int(len(fz.vocabs["label"])),
        "feature_dim": int(fz.dim),
        "featurizer": fz.to_dict(),
        "temperature": float(meta.get("temperature", 1.0)),
        "backoff": meta.pop("backoff", {}),
        "metrics": meta.get("metrics", {}),
        "data": meta.get("data", {}),
    }
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    return npz, js


def load_candidate(run_dir):
    """Load either a softmax or MLP candidate from a run directory."""
    payload = json.loads((run_dir / "model_v2.json").read_text(encoding="utf-8"))
    from trace.features import Featurizer
    fz = Featurizer.from_dict(payload["featurizer"])
    with np.load(run_dir / "model_v2.npz") as z:
        if payload.get("kind") == "mlp":
            W1, b1, W2, b2 = z["W1"], z["b1"], z["W2"], z["b2"]
            def probs(pair):
                x = fz.vector(pair)
                h = np.maximum(x @ W1 + b1, 0.0)
                zz = h @ W2 + b2
                zz -= zz.max()
                np.exp(zz, out=zz)
                return zz / zz.sum()
        else:
            W, b = z["W"], z["b"]
            def probs(pair):
                x = fz.vector(pair)
                zz = W @ x + b
                zz -= zz.max()
                np.exp(zz, out=zz)
                return zz / zz.sum()
    temp = float(payload.get("temperature", 1.0))
    if abs(temp - 1.0) > 1e-9:
        inner = probs

        def probs(pair, _inner=inner, _t=temp):
            p = np.power(np.clip(_inner(pair), 1e-12, 1.0), 1.0 / _t)
            return p / p.sum()
    return probs, fz, payload


def decide_promotion(cand, cur):
    """Explicit, auditable promotion gate."""
    c = cand["overall"]
    # Promotion gate relaxed 0.95 -> 0.90 per user decision (2026-10-21):
    # the held-out candidate (prec@0.7=0.929) is clearly better than the
    # deployed model yet was blocked by the stricter rail. The RUNTIME READY
    # gate (prec>=0.99 in trace/gate.py) is unchanged — this only affects
    # which candidate may REPLACE the current model, not which tasks may run.
    checks = [
        ("candidate precision@0.7 >= 0.90", c["precision_at_conf"] >= 0.90),
        ("candidate ECE <= 0.15", c["ece"] <= MAX_ECE),
    ]
    if cur is None:
        checks.append(("no current model to compare", True))
        return all(ok for _, ok in checks), checks
    o = cur["overall"]
    checks += [
        ("macro top-1 no worse than -2pp",
         c["macro_top1"] >= o["macro_top1"] - 0.02),
        ("global top-1 no worse than -1pp", c["top1"] >= o["top1"] - 0.01),
        # Relaxed 2026-10-21 per user decision: allow the candidate to have
        # up to 1 fewer certified (READY/PARTIAL) task than the current model,
        # as long as global top-1 is materially better. This unblocks promoting
        # an overall-superior candidate that regresses a single task at the
        # margin (e.g. Secret PARTIAL->NEEDS_WORK). The runtime READY gate
        # (prec>=0.99) is unchanged, so degraded tasks simply abstain more.
        ("certified task count within tol 1",
         cand["certified"] >= cur["certified"] - 1),
        ("eligible task count not lower", cand["eligible"] >= cur["eligible"]),
    ]
    return all(ok for _, ok in checks), checks


def backup_and_replace(src: Path, dst: Path, backup_dir: Path):
    backup_dir.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.copy2(dst, backup_dir / dst.name)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def promote(run_dir: Path, result: dict):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_dir = MODEL_DIR / "backups" / f"pre-{stamp}-{run_dir.name}"
    backup_and_replace(run_dir / "model_v2.npz", MODEL_DIR / "model_v2.npz",
                       backup_dir)
    backup_and_replace(run_dir / "model_v2.json", MODEL_DIR / "model_v2.json",
                       backup_dir)
    gate = dict(result["gate"])
    gate["generated_at"] = datetime.now().isoformat(timespec="seconds")
    gate["experiment"] = run_dir.name
    gate["role"] = "test"
    tmp = MODEL_DIR / "gate_report.json.tmp"
    tmp.write_text(json.dumps(gate, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, MODEL_DIR / "gate_report.json")
    (MODEL_DIR / "current.json").write_text(json.dumps({
        "variant": "model_v2",
        "experiment": run_dir.name,
        "snapshot": result["snapshot_id"],
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "val_days": result["val_days"],
        "test_days": result["test_days"],
        "metrics": result["metrics"]["test"],
        "gate": {k: gate[k] for k in ("conf_threshold", "overall",
                                      "certified", "eligible")},
        "backup": str(backup_dir),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return backup_dir


# --------------------------------------------------------------------- main
def run(args) -> dict:
    logs_dirs = _as_list(args.logs)
    # val/test days for --auto are resolved AFTER freeze_snapshot() (below),
    # using the frozen snapshot so the split never drifts with the live dir.
    if args.auto:
        val_day = test_days = None
    else:
        if not args.val_days or not args.test_days:
            raise SystemExit("--val-days and --test-days are required unless --auto")
        val_days = [d.strip() for d in args.val_days.split(",") if d.strip()]
        test_days = [d.strip() for d in args.test_days.split(",") if d.strip()]

    snap, manifest, created = freeze_snapshot(logs_dirs, args.snapshot_id)
    if args.auto:
        # IMPORTANT: derive day roles from the FROZEN snapshot, not the live
        # log directory. The live dir grows while OAS runs, so picking days
        # from it would make the train/val/test split drift between runs even
        # though the snapshot is fixed — breaking reproducibility. (Review:
        # "实时日志解析没有冻结为可复现数据快照".)
        val_days, test_days = resolve_auto_days(
            snap / "logs",
            train_outcomes=tuple(args.train_outcomes.split(",")),
            eval_outcomes=tuple(args.eval_outcomes.split(",")),
        )
    run_id = args.run_id or (
        f"run-{datetime.now():%Y%m%d-%H%M%S}-{args.model}")
    run_dir = EXPERIMENT_DIR / run_id
    if run_dir.exists() and not args.allow_existing:
        raise SystemExit(f"run dir exists: {run_dir} (use --allow-existing)")
    run_dir.mkdir(parents=True, exist_ok=True)
    run_started = time.time()
    phase(run_id, "prepare", "准备数据",
          started_at=datetime.now().isoformat(timespec="seconds"),
          started_ts=run_started, snapshot=snap.name)

    print(f"snapshot: {snap} ({'created' if created else 'reused'})")
    print(f"role days: train=other val={val_days} test={test_days}")
    phase(run_id, "dataset", "构建训练集",
          val_days=val_days, test_days=test_days)
    train, val, test, meta = build_dataset(
        [str(snap / 'logs')], val_days=val_days, test_days=test_days,
        train_outcomes=tuple(args.train_outcomes.split(",")),
        eval_outcomes=tuple(args.eval_outcomes.split(",")))
    if not train or not val or not test:
        raise SystemExit(f"empty split: train={len(train)} val={len(val)} "
                         f"test={len(test)}")
    print(f"pairs: train={len(train)} val={len(val)} test={len(test)}")

    phase(run_id, "features", "提取特征", pairs=meta["pairs"])
    drop = tuple(RUNTIME_DROP) + tuple(RUNTIME_DROP_CATS)
    fz = build_featurizer(train, drop=drop)
    Xtr, ytr = fz.matrix(train), encode_labels(train, fz)
    Xva, yva = fz.matrix(val), encode_labels(val, fz)
    Xte, yte = fz.matrix(test), encode_labels(test, fz)
    print(f"features={fz.dim} labels={len(fz.vocabs['label'])} "
          f"unknown val/test={(yva < 0).sum()}/{(yte < 0).sum()}")

    phase(run_id, "train", "训练候选模型", features=int(fz.dim),
          labels=int(len(fz.vocabs["label"])))
    state, seconds = train_candidate(args.model, Xtr, ytr,
                                     len(fz.vocabs["label"]), args)
    if args.model == "mlp":
        def raw(X):
            h = np.maximum(X @ state["W1"] + state["b1"], 0.0)
            z = h @ state["W2"] + state["b2"]
            z -= z.max(axis=1, keepdims=True)
            np.exp(z, out=z)
            return z / z.sum(axis=1, keepdims=True)
    else:
        def raw(X):
            z = X @ state["W"].T + state["b"]
            z -= z.max(axis=1, keepdims=True)
            np.exp(z, out=z)
            return z / z.sum(axis=1, keepdims=True)

    pva, pte = raw(Xva), raw(Xte)
    yva2, pva2, _ = canonical(val, yva, pva, fz)
    yte2, pte2, _ = canonical(test, yte, pte, fz)
    temperature = fit_temperature(pva2, yva2)
    pva2 = apply_temperature(pva2, temperature)
    pte2 = apply_temperature(pte2, temperature)
    val_metrics = evaluate(val, yva2, pva2, fz)
    test_metrics = evaluate(test, yte2, pte2, fz)
    print(f"temperature (fit on val)={temperature:.3f}")
    print(f"candidate val  top1={val_metrics['top1']:.3f} "
          f"macro={val_metrics['macro_top1']:.3f}")
    print(f"candidate test top1={test_metrics['top1']:.3f} "
          f"macro={test_metrics['macro_top1']:.3f} "
          f"prec@0.7={test_metrics['precision_at_conf']:.3f} "
          f"cov={test_metrics['coverage_at_conf']:.3f}")
    phase(run_id, "evaluate", "评估候选模型",
          train_seconds=round(seconds, 1),
          metrics={
              "top1": test_metrics["top1"],
              "macro_top1": test_metrics["macro_top1"],
              "precision_at_conf": test_metrics["precision_at_conf"],
              "coverage_at_conf": test_metrics["coverage_at_conf"],
          })

    acts = activities(Path(args.oas))
    phase(run_id, "gate", "运行发布门禁")
    cand_gate = build_gate_report(acts, test, yte2, pte2, fz)
    current = None
    cur_gate = None
    cur_metrics = None
    if (MODEL_DIR / "model_v2.npz").exists():
        cur_model = PolicyModel.load(MODEL_DIR, 2)
        pcur, kept = model_probs(cur_model, test, fz.vocabs["label"].values)
        ycur2, pcur2, cur_metrics = canonical(test, yte, pcur, fz)
        cur_gate = build_gate_report(acts, test, ycur2, pcur2, fz)
        print(f"current test top1={cur_metrics['top1']:.3f} "
              f"macro={cur_metrics['macro_top1']:.3f} "
              f"prec@0.7={cur_metrics['precision_at_conf']:.3f} "
              f"label_mass_kept={kept:.3f}")

    ok, checks = decide_promotion(cand_gate, cur_gate)
    decision = "promote" if (ok and args.promote) else (
        "would_promote" if ok else "keep_current")

    metrics = {
        "val": val_metrics,
        "test": test_metrics,
        "exact": {
            "val_top1": round(float((pva.argmax(1) == yva).mean()), 4),
            "test_top1": round(float((pte.argmax(1) == yte).mean()), 4),
        },
        "current_test": cur_metrics,
        "b1": {
            "test": round(_b1(train, test, fz), 4),
            "val": round(_b1(train, val, fz), 4),
        },
    }
    result = {
        "run_id": run_id,
        "snapshot_id": snap.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "hyperparams": {
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
            "l2": args.l2, "hidden": args.hidden, "seed": args.seed,
        },
        "days": {"val": val_days, "test": test_days},
        "val_days": val_days,
        "test_days": test_days,
        "counts": meta["pairs"],
        "data": meta,
        "code_sha256": code_fingerprint(),
        "snapshot_code_sha256": manifest.get("code_sha256"),
        "snapshot_content_sha256": manifest.get("content_sha256"),
        "feature_dim": int(fz.dim),
        "n_labels": int(len(fz.vocabs["label"])),
        "temperature": round(temperature, 4),
        "unknown": {"val": int((yva < 0).sum()), "test": int((yte < 0).sum())},
        "train_seconds": round(seconds, 1),
        "metrics": metrics,
        "gate": cand_gate,
        "current_gate": cur_gate,
        "promotion": {"decision": decision, "checks": checks},
    }
    # backoff table from train pairs (same rule as the old gate)
    backoff = {}
    seen = {}
    for p in train:
        seen.setdefault((p.task, p.page), Counter())[fz.label(p)] += 1
    for key, cnt in seen.items():
        if cnt.most_common(1)[0][1] >= 3:
            backoff[f"{key[0]}|{key[1]}"] = cnt.most_common(1)[0][0]
    meta_save = {
        "temperature": temperature,
        "backoff": backoff,
        "metrics": {"test_top1": test_metrics["top1"],
                    "test_top3": test_metrics["top3"],
                    "test_macro_top1": test_metrics["macro_top1"],
                    "b1_top1": metrics["b1"]["test"]},
        "data": {"snapshot": snap.name, "run_id": run_id,
                 "pairs": meta["pairs"], "days": result["days"],
                 "runtime_variant": True,
                 "trained_at": result["created_at"],
                 "train_seconds": result["train_seconds"]},
    }
    save_candidate(state, fz, run_dir, meta_save)
    (run_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (snap / "split.json").write_text(json.dumps({
        "val_days": val_days, "test_days": test_days,
        "train_outcomes": meta["train_outcomes"],
        "eval_outcomes": meta["eval_outcomes"],
        "episodes": meta["episodes"], "pairs": meta["pairs"],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_report(run_dir, result)
    if ok and args.promote:
        phase(run_id, "promote", "发布模型", decision=decision)
        backup = promote(run_dir, result)
        print(f"PROMOTED -> {MODEL_DIR} (backup {backup})")
    elif ok:
        print("candidate would be promoted (use --promote to apply)")
    else:
        print("KEPT current model; failed checks:")
        for name, passed in checks:
            print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    phase(run_id, "done", "本轮完成", state="done", decision=decision,
          promoted=bool(ok and args.promote),
          seconds=round(time.time() - run_started, 1),
          metrics={
              "top1": test_metrics["top1"],
              "macro_top1": test_metrics["macro_top1"],
              "precision_at_conf": test_metrics["precision_at_conf"],
              "coverage_at_conf": test_metrics["coverage_at_conf"],
          },
          certified=cand_gate["certified"], eligible=cand_gate["eligible"])
    print(f"artifacts: {run_dir}")
    return result


def _b1(train, test, fz):
    from trace.training import majority_baseline
    return majority_baseline(train, test, fz)


def _write_report(run_dir, r):
    lines = [f"# Experiment {r['run_id']}", "",
             f"- snapshot: `{r['snapshot_id']}`",
             f"- model: `{r['model']}` {r['hyperparams']}",
             f"- days: val={r['val_days']} test={r['test_days']}",
             f"- pairs: {r['counts']}",
             f"- features: {r['feature_dim']}, labels: {r['n_labels']}",
             f"- temperature (fit on val): {r['temperature']}",
             f"- unknown labels counted as misses: {r['unknown']}",
             f"- promotion: **{r['promotion']['decision']}**", ""]
    lines += ["| role | n | top-1 | macro top-1 | prec@0.7 | cov@0.7 | ECE |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for role in ("val", "test"):
        m = r["metrics"][role]
        lines.append(f"| {role} candidate | {m['n']} | {m['top1']:.3f} | "
                     f"{m['macro_top1']:.3f} | {m['precision_at_conf']:.3f} | "
                     f"{m['coverage_at_conf']:.3f} | {m['ece']:.3f} |")
    if r["metrics"].get("current_test"):
        m = r["metrics"]["current_test"]
        lines.append(f"| test current | {m['n']} | {m['top1']:.3f} | "
                     f"{m['macro_top1']:.3f} | {m['precision_at_conf']:.3f} | "
                     f"{m['coverage_at_conf']:.3f} | {m['ece']:.3f} |")
    lines += ["", f"B1 (task,page majority) test: {r['metrics']['b1']['test']:.3f}",
              "", "## Promotion checks", ""]
    for name, ok in r["promotion"]["checks"]:
        lines.append(f"- {'PASS' if ok else 'FAIL'} — {name}")
    lines += ["", "## Per-task test (candidate)", "",
              "| 任务 | n | episodes | top-1 | prec | cov | verdict |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for task, t in sorted(r["gate"]["tasks"].items(),
                          key=lambda kv: (kv[1]["n"] == 0, -kv[1]["n"])):
        if t["n"] == 0:
            continue
        label = t.get("name") or task
        lines.append(f"| {label} | {t['n']} | {t['episodes']} | "
                     f"{t['top1']:.3f} | {t['precision']:.3f} | "
                     f"{t['coverage']:.3f} | {t['verdict']} |")
    lines += ["", "Note: training uses successful episodes only; validation/test",
              "also use successful episodes. Failed episodes are reserved for",
              "error analysis, not silently treated as expert demonstrations.", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv):
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs",
                   default=_logs_arg([DEFAULT_OAS / "log",
                                      WORKSPACE / "oas_embedded" / "log"]),
                   help="log dir(s), ';' separated: e.g. "
                        "'C:/.../log;F:/tomoe-ai/oas_embedded/log'")
    p.add_argument("--oas", default=str(DEFAULT_OAS))
    p.add_argument("--snapshot-id")
    p.add_argument("--run-id")
    p.add_argument("--auto", action="store_true",
                   help="val=second-latest log day, test=latest log day")
    p.add_argument("--val-days")
    p.add_argument("--test-days")
    p.add_argument("--model", choices=("softmax", "mlp"), default="softmax")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-outcomes", default="success")
    p.add_argument("--eval-outcomes", default="success")
    p.add_argument("--promote", action="store_true")
    p.add_argument("--allow-existing", action="store_true")
    args = p.parse_args(argv)
    if args.epochs is None:
        args.epochs = 60 if args.model == "mlp" else 120
    if args.batch is None:
        args.batch = 256 if args.model == "mlp" else 512
    if args.lr is None:
        args.lr = 1e-3 if args.model == "mlp" else 0.1
    return args


if __name__ == "__main__":
    run(parse_args(sys.argv[1:]))
