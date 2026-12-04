"""Resume policy-model training from the latest checkpoint.

The autotrain flywheel (tools/autotrain.py) retrains a candidate FROM SCRATCH
on every cycle. This tool is the incremental counterpart: it restores the
serving checkpoint (weights + featurizer + calibration) plus the Adam
optimiser state saved by the previous resume run, then CONTINUES training on
a freshly frozen log snapshot with the same data protocol and the same
hyperparameters, so a resume is a seamless continuation, not a cold restart.

State layout
------------
Serving model (read-only here, written only by --promote):
    models/model_v2.npz    W (n_labels, dim) f32, b (n_labels,)
    models/model_v2.json   featurizer vocabs/alias/drop, temperature, backoff

Resume chain (one directory per run):
    experiments/resume-<ts>/model_v2.npz|json    promote-ready candidate
    experiments/resume-<ts>/optimizer_state.npz  Adam m/v moments + step
    experiments/resume-<ts>/result.json          full run record
    models/resume_latest.json                    pointer to the newest
        resumable state, carrying the exact config + data settings to reuse

First run (no resume_latest.json): warm-starts from models/model_v2 with a
fresh optimiser; hyperparameters are recovered from the newest
experiments/run-*/result.json (or built-in defaults). Optimiser state is
persisted from then on, so every later resume is fully continuous.

Data loading is identical to tools/experiment.py: logs are frozen into
datasets/snap-*/ with a sha256 manifest, the day split keeps train < val <
test, and the featurizer comes FROM THE CHECKPOINT so weight/feature geometry
never shifts under a warm start. Train pairs whose label is outside the
checkpoint vocabulary (new pages/targets appeared) are dropped and counted —
unknown labels can never be learned by a warm-started weight matrix; a cold
autotrain cycle rebuilds the vocabulary instead.

Usage:
    python tools/resume_train.py --status
    python tools/resume_train.py --epochs 30                 # resume, no publish
    python tools/resume_train.py --epochs 30 --promote       # publish if gate passes
    python tools/resume_train.py --from-serving --epochs 60  # ignore resume chain
    python tools/resume_train.py --from resume-20261024-130000 --epochs 20
    python tools/resume_train.py --snapshot snap-... --val-days 2026-10-23 --test-days 2026-10-24
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")

import numpy as np

from trace.features import Featurizer
from trace.gate import build_gate_report
from trace.labels import merge_labels, merge_probs
from trace.model import PolicyModel
from trace.training import (accuracy, apply_temperature, build_dataset,
                            encode_labels, evaluate, fit_temperature,
                            majority_baseline)
import experiment as exp
from train_status import read_status, write_run_status

MODEL_DIR = exp.MODEL_DIR
EXPERIMENT_DIR = exp.EXPERIMENT_DIR
DATASET_DIR = exp.DATASET_DIR
DEFAULT_OAS = exp.DEFAULT_OAS

RESUME_PTR = MODEL_DIR / "resume_latest.json"
LOG = MODEL_DIR / "resume_train.log"
RESUME_PREFIX = "resume-"
KEEP_RESUME_RUNS = 10

# Same defaults as tools/experiment.py parse_args().
DEFAULTS = {"model": "softmax", "batch": 512, "lr": 0.1, "l2": 1e-4,
            "hidden": 256, "seed": 0}


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def phase(run_id: str, name: str, label: str, **extra):
    write_run_status(run_id, {"state": "running", "phase": name,
                              "phase_label": label, **extra})


# --------------------------------------------------------------- pointer I/O
def load_pointer() -> dict | None:
    if RESUME_PTR.exists():
        try:
            return json.loads(RESUME_PTR.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return None


def save_pointer(ptr: dict):
    RESUME_PTR.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESUME_PTR.with_name(RESUME_PTR.name + ".tmp")
    tmp.write_text(json.dumps(ptr, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, RESUME_PTR)


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(WORKSPACE).as_posix()


# ------------------------------------------------------------- config resolve
def newest_experiment_hyperparams() -> dict | None:
    """Hyperparameters of the most recent autotrain experiment result."""
    results = sorted(EXPERIMENT_DIR.glob("run-*/result.json"),
                     key=lambda p: p.stat().st_mtime)
    for p in reversed(results):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        hp = r.get("hyperparams")
        if isinstance(hp, dict):
            return hp
    return None


def resolve_config(args, pointer):
    """CLI > resume chain > last experiment > built-in defaults."""
    cfg = dict(DEFAULTS)
    origin = {k: "default" for k in cfg}
    cfg.update({"epochs_per_run": 30, "rng_seed": DEFAULTS["seed"],
                "total_epochs": 0})
    origin.update({"epochs_per_run": "default", "rng_seed": "default",
                   "total_epochs": "default"})

    hp = newest_experiment_hyperparams()
    if hp:
        for k in DEFAULTS:
            if hp.get(k) is not None:
                cfg[k] = hp[k]
                origin[k] = "last_experiment"

    if pointer:
        pc = pointer.get("config", {})
        for k in ("model", "batch", "lr", "l2", "hidden", "seed",
                  "epochs_per_run", "rng_seed", "total_epochs"):
            if k in pc and pc[k] is not None:
                cfg[k] = pc[k]
                origin[k] = "resume_chain"

    for k in DEFAULTS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
            origin[k] = "cli"
    if args.epochs is not None:
        cfg["epochs_per_run"] = args.epochs
        origin["epochs_per_run"] = "cli"
    return cfg, origin


# ------------------------------------------------------- checkpoint & optimiser
def load_model_checkpoint(npz_path: Path, json_path: Path):
    if not npz_path.exists() or not json_path.exists():
        raise SystemExit(f"checkpoint missing: {npz_path} / {json_path}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    fz = Featurizer.from_dict(payload["featurizer"])
    kind = payload.get("kind", "softmax")
    with np.load(npz_path) as z:
        if kind == "mlp":
            params = {k: z[k].astype(np.float32)
                      for k in ("W1", "b1", "W2", "b2")}
        else:
            params = {"W": z["W"].astype(np.float32),
                      "b": z["b"].astype(np.float32)}
    return kind, params, fz, payload


def validate_shapes(kind: str, params: dict, fz: Featurizer):
    dim, n_labels = fz.dim, len(fz.vocabs["label"])
    if kind == "mlp":
        hidden = params["W1"].shape[1]
        expect = {"W1": (dim, hidden), "b1": (hidden,),
                  "W2": (hidden, n_labels), "b2": (n_labels,)}
    else:
        expect = {"W": (n_labels, dim), "b": (n_labels,)}
    for k, shape in expect.items():
        if params[k].shape != shape:
            raise SystemExit(
                f"checkpoint shape mismatch for {k}: {params[k].shape} != "
                f"{shape} (featurizer dim={dim}, labels={n_labels}). "
                "The checkpoint does not belong to this featurizer.")


def fresh_optimizer(kind: str, params: dict) -> dict:
    return {"m": {k: np.zeros_like(v) for k, v in params.items()},
            "v": {k: np.zeros_like(v) for k, v in params.items()},
            "step": 0}


def save_optimizer_state(path: Path, opt: dict):
    flat = {}
    for k, v in opt["m"].items():
        flat[f"m{k}"] = v.astype(np.float32)
    for k, v in opt["v"].items():
        flat[f"v{k}"] = v.astype(np.float32)
    flat["step"] = np.int64(opt["step"])
    # np.savez appends ".npz" when the name lacks it, so the temp name must
    # already end in .npz for os.replace() to find it.
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **flat)
    os.replace(tmp, path)


def load_optimizer_state(path: Path | None, params: dict):
    """Return the restored optimiser dict, or None when unusable."""
    if path is None or not Path(path).exists():
        return None
    try:
        with np.load(path) as z:
            opt = {"m": {}, "v": {}, "step": int(z["step"])}
            for k in params:
                opt["m"][k] = z[f"m{k}"].astype(np.float32)
                opt["v"][k] = z[f"v{k}"].astype(np.float32)
    except (OSError, ValueError, KeyError) as exc:
        log(f"optimizer state unreadable ({exc}) — starting fresh moments")
        return None
    for k, v in params.items():
        if opt["m"][k].shape != v.shape or opt["v"][k].shape != v.shape:
            log(f"optimizer state shape mismatch on {k} — starting fresh")
            return None
    return opt


# ------------------------------------------------------------- training loops
# NOTE: the update maths below is line-for-line identical to
# trace/training.py train_softmax / train_mlp (same Adam betas, same L2, same
# gradient normalisation); the ONLY difference is that params, moments and
# the step counter are restored from the checkpoint instead of initialised.

def train_softmax_resume(X, y, W, b, opt, epochs, batch, lr, l2, rng,
                         log_every=None):
    mW, mb = opt["m"]["W"], opt["m"]["b"]
    vW, vb = opt["v"]["W"], opt["v"]["b"]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    step = int(opt["step"])
    for epoch in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            sel = perm[s:s + batch]
            xb, yb = X[sel], y[sel]
            logits = xb @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            logits /= logits.sum(axis=1, keepdims=True)
            logits[np.arange(len(yb)), yb] -= 1.0
            gW = (logits.T @ xb) / len(yb) + l2 * W
            gb = logits.mean(axis=0)
            step += 1
            for param, grad, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * (grad * grad)
                mhat = m / (1 - beta1 ** step)
                vhat = v / (1 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:4d}  train top-1 "
                  f"{accuracy(X, y, W, b) * 100:5.1f}%")
    opt["step"] = step
    return W, b


def _mlp_accuracy(X, y, params):
    h = np.maximum(X @ params["W1"] + params["b1"], 0.0)
    pred = (h @ params["W2"] + params["b2"]).argmax(axis=1)
    ok = (pred == y) & (y >= 0)
    return float(ok.mean())


def train_mlp_resume(X, y, params, opt, epochs, batch, lr, l2, rng,
                     log_every=None):
    W1, b1, W2, b2 = (params[k] for k in ("W1", "b1", "W2", "b2"))
    m = opt["m"]; v = opt["v"]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    step = int(opt["step"])
    for epoch in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            sel = perm[s:s + batch]
            xb, yb = X[sel], y[sel]
            h = xb @ W1 + b1
            h = np.maximum(h, 0.0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            logits /= logits.sum(axis=1, keepdims=True)
            logits[np.arange(len(yb)), yb] -= 1.0
            gW2 = h.T @ logits / len(yb) + l2 * W2
            gb2 = logits.mean(axis=0)
            gh = logits @ W2.T
            gh[h <= 0] = 0.0
            gW1 = xb.T @ gh / len(yb) + l2 * W1
            gb1 = gh.mean(axis=0)
            step += 1
            for param, grad, mm, vv in zip(
                    (W1, b1, W2, b2), (gW1, gb1, gW2, gb2),
                    (m["W1"], m["b1"], m["W2"], m["b2"]),
                    (v["W1"], v["b1"], v["W2"], v["b2"])):
                mm *= beta1; mm += (1 - beta1) * grad
                vv *= beta2; vv += (1 - beta2) * (grad * grad)
                mhat = mm / (1 - beta1 ** step)
                vhat = vv / (1 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:4d}  train top-1 "
                  f"{_mlp_accuracy(X, y, params) * 100:5.1f}%")
    opt["step"] = step
    return params


def raw_probs(kind: str, params: dict, X) -> np.ndarray:
    if kind == "mlp":
        h = np.maximum(X @ params["W1"] + params["b1"], 0.0)
        z = h @ params["W2"] + params["b2"]
    else:
        z = X @ params["W"].T + params["b"]
    z = z - z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    return z / z.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ plumbing
def build_backoff(train, fz) -> dict:
    """(task, page) -> majority label, same rule as tools/experiment.py."""
    from collections import Counter
    seen = {}
    for p in train:
        seen.setdefault((p.task, p.page), Counter())[fz.label(p)] += 1
    out = {}
    for key, cnt in seen.items():
        if cnt.most_common(1)[0][1] >= 3:
            out[f"{key[0]}|{key[1]}"] = cnt.most_common(1)[0][0]
    return out


def prune_resume_runs(keep: int, *protect: str):
    dirs = sorted((p for p in EXPERIMENT_DIR.glob(RESUME_PREFIX + "*")
                   if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for old in dirs[:-keep] if len(dirs) > keep else []:
        if old.name in protect:
            continue
        shutil.rmtree(old, ignore_errors=True)


def autotrain_busy() -> bool:
    st = read_status()
    if st.get("state") not in ("running", "starting"):
        return False
    hb = st.get("heartbeat_ts") or 0
    return (time.time() - hb) < 60  # stale heartbeat = dead loop, not busy


# ---------------------------------------------------------------------- main
def run(args) -> dict:
    pointer = load_pointer()
    cfg, origin = resolve_config(args, pointer)
    kind_cfg = cfg["model"]

    # ---- checkpoint source: --from-run / --from-serving / resume chain ----
    opt_path = None
    if args.from_run:
        d = EXPERIMENT_DIR / args.from_run
        npz, js = d / "model_v2.npz", d / "model_v2.json"
        opt_path = d / "optimizer_state.npz"
        source = f"run:{args.from_run}"
    elif args.from_serving or not pointer:
        npz, js = MODEL_DIR / "model_v2.npz", MODEL_DIR / "model_v2.json"
        source = "serving"
    else:
        npz = WORKSPACE / pointer["checkpoint"]["npz"]
        js = WORKSPACE / pointer["checkpoint"]["json"]
        opt_path = WORKSPACE / pointer["optimizer_state"]
        source = "resume_chain"

    kind, params, fz, payload = load_model_checkpoint(npz, js)
    if kind != kind_cfg:
        log(f"note: checkpoint kind={kind} (config said {kind_cfg}); "
            f"keeping the checkpoint's kind")
    validate_shapes(kind, params, fz)
    opt = load_optimizer_state(opt_path, params)
    optimizer_restored = opt is not None
    if opt is None:
        opt = fresh_optimizer(kind, params)

    run_id = f"{RESUME_PREFIX}{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = EXPERIMENT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"=== resume run {run_id} ===")
    log(f"checkpoint: {npz} (source={source}, kind={kind}, "
        f"labels={len(fz.vocabs['label'])}, dim={fz.dim}, "
        f"optimizer={'restored' if optimizer_restored else 'fresh'} "
        f"step={opt['step']})")
    log(f"config: {json.dumps(cfg, ensure_ascii=False)} "
        f"(origins: {json.dumps(origin, ensure_ascii=False)})")

    # ---- data: freeze snapshot, then day roles ----------------------------
    logs_dir = Path(args.logs)
    pdata = (pointer or {}).get("data", {})
    phase(run_id, "prepare", "冻结日志快照", checkpoint_source=source,
          optimizer_restored=optimizer_restored, optimizer_step=opt["step"])
    snap, manifest, created = exp.freeze_snapshot(logs_dir, args.snapshot)
    log(f"snapshot: {snap.name} ({'created' if created else 'reused'})")

    train_outcomes = tuple(
        (args.train_outcomes.split(",") if args.train_outcomes
         else pdata.get("train_outcomes") or ["success"]))
    eval_outcomes = tuple(
        (args.eval_outcomes.split(",") if args.eval_outcomes
         else pdata.get("eval_outcomes") or ["success"]))

    if args.val_days and args.test_days:
        val_days = [d.strip() for d in args.val_days.split(",") if d.strip()]
        test_days = [d.strip() for d in args.test_days.split(",") if d.strip()]
    elif (pdata.get("snapshot") == snap.name and pdata.get("val_days")
          and pdata.get("test_days")):
        # Same frozen snapshot => identical day roles; reusing them keeps the
        # data-loading settings of the resume chain stable.
        val_days, test_days = pdata["val_days"], pdata["test_days"]
        log(f"day roles reused from resume chain: val={val_days} "
            f"test={test_days}")
    else:
        val_days, test_days = exp.resolve_auto_days(
            snap / "logs", train_outcomes=train_outcomes,
            eval_outcomes=eval_outcomes)
    log(f"role days: train=older val={val_days} test={test_days} "
        f"(outcomes train={list(train_outcomes)} eval={list(eval_outcomes)})")

    phase(run_id, "dataset", "构建训练集", val_days=val_days,
          test_days=test_days)
    train, val, test, meta = build_dataset(
        [str(snap / "logs")], val_days=val_days, test_days=test_days,
        train_outcomes=train_outcomes, eval_outcomes=eval_outcomes)
    if not train or not val or not test:
        raise SystemExit(f"empty split: train={len(train)} val={len(val)} "
                         f"test={len(test)}")
    log(f"pairs: train={len(train)} val={len(val)} test={len(test)}")

    # ---- features from the checkpoint's featurizer (geometry is stable) ---
    phase(run_id, "features", "提取特征", pairs=meta["pairs"])
    Xtr, ytr = fz.matrix(train), encode_labels(train, fz)
    Xva, yva = fz.matrix(val), encode_labels(val, fz)
    Xte, yte = fz.matrix(test), encode_labels(test, fz)
    keep_tr = ytr >= 0
    dropped = int((~keep_tr).sum())
    if dropped:
        # Labels outside the checkpoint vocabulary cannot be learned by a
        # warm-started matrix; drop them (a cold autotrain cycle re-vocabs).
        log(f"dropped {dropped}/{len(ytr)} train pairs with labels outside "
            f"the checkpoint vocabulary")
        Xtr, ytr = Xtr[keep_tr], ytr[keep_tr]
    log(f"features={fz.dim} labels={len(fz.vocabs['label'])} "
        f"unknown val/test={(yva < 0).sum()}/{(yte < 0).sum()}")

    # ---- continue training -------------------------------------------------
    phase(run_id, "train", "续训候选模型", features=int(fz.dim),
          labels=int(len(fz.vocabs["label"])), resumed=True,
          optimizer_step=opt["step"])
    epochs = int(cfg["epochs_per_run"])
    rng = np.random.default_rng(int(cfg["rng_seed"]))
    t0 = time.time()
    if kind == "mlp":
        train_mlp_resume(Xtr, ytr, params, opt, epochs=epochs,
                         batch=int(cfg["batch"]), lr=float(cfg["lr"]),
                         l2=float(cfg["l2"]), rng=rng,
                         log_every=args.log_every)
    else:
        train_softmax_resume(Xtr, ytr, params["W"], params["b"], opt,
                             epochs=epochs, batch=int(cfg["batch"]),
                             lr=float(cfg["lr"]), l2=float(cfg["l2"]), rng=rng,
                             log_every=args.log_every)
    seconds = round(time.time() - t0, 1)
    log(f"trained {epochs} epochs in {seconds}s "
        f"(optimizer step {opt['step']})")

    # ---- evaluate + recalibrate -------------------------------------------
    phase(run_id, "evaluate", "评估候选模型", train_seconds=seconds)
    pva, pte = raw_probs(kind, params, Xva), raw_probs(kind, params, Xte)
    yva2, pva2, _ = exp.canonical(val, yva, pva, fz)
    yte2, pte2, _ = exp.canonical(test, yte, pte, fz)
    temperature = fit_temperature(pva2, yva2)
    pva2 = apply_temperature(pva2, temperature)
    pte2 = apply_temperature(pte2, temperature)
    val_metrics = evaluate(val, yva2, pva2, fz)
    test_metrics = evaluate(test, yte2, pte2, fz)
    log(f"temperature (fit on val)={temperature:.3f}")
    log(f"candidate val  top1={val_metrics['top1']:.3f} "
        f"macro={val_metrics['macro_top1']:.3f}")
    log(f"candidate test top1={test_metrics['top1']:.3f} "
        f"macro={test_metrics['macro_top1']:.3f} "
        f"prec@0.7={test_metrics['precision_at_conf']:.3f} "
        f"cov={test_metrics['coverage_at_conf']:.3f}")

    # ---- gate: candidate vs the serving model ------------------------------
    acts = exp.activities(Path(args.oas))
    phase(run_id, "gate", "运行发布门禁")
    cand_gate = build_gate_report(acts, test, yte2, pte2, fz)
    cur_metrics = cur_gate = None
    if (MODEL_DIR / "model_v2.npz").exists():
        cur_model = PolicyModel.load(MODEL_DIR, 2)
        pcur, kept = exp.model_probs(cur_model, test,
                                     fz.vocabs["label"].values)
        ycur2, pcur2, cur_metrics = exp.canonical(test, yte, pcur, fz)
        cur_gate = build_gate_report(acts, test, ycur2, pcur2, fz)
        log(f"current   test top1={cur_metrics['top1']:.3f} "
            f"macro={cur_metrics['macro_top1']:.3f} "
            f"prec@0.7={cur_metrics['precision_at_conf']:.3f} "
            f"label_mass_kept={kept:.3f}")
    else:
        kept = None

    ok, checks = exp.decide_promotion(cand_gate, cur_gate)
    busy = autotrain_busy()
    if args.dry_run:
        decision = "dry_run"
    elif not ok:
        decision = "keep_current"
    elif not args.promote:
        decision = "would_promote"
    elif busy and not args.force:
        decision = "blocked_autotrain_running"
    else:
        decision = "promote"

    # ---- persist candidate + optimiser state -------------------------------
    state = dict(params)
    state["kind"] = kind
    meta_save = {
        "temperature": temperature,
        "backoff": build_backoff(train, fz),
        "metrics": {"test_top1": test_metrics["top1"],
                    "test_top3": test_metrics["top3"],
                    "test_macro_top1": test_metrics["macro_top1"]},
        "data": {"snapshot": snap.name, "run_id": run_id,
                 "pairs": meta["pairs"], "days": {"val": val_days,
                                                  "test": test_days},
                 "runtime_variant": True,
                 "resumed_from": source,
                 "optimizer_restored": optimizer_restored,
                 "trained_at": datetime.now().isoformat(timespec="seconds"),
                 "train_seconds": seconds},
    }
    exp.save_candidate(state, fz, run_dir, meta_save)
    save_optimizer_state(run_dir / "optimizer_state.npz", opt)

    total_epochs = int(cfg.get("total_epochs", 0)) + epochs
    result = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "resumed_from": source,
        "optimizer_restored": optimizer_restored,
        "optimizer_step": opt["step"],
        "model": kind,
        "hyperparams": {"epochs": epochs, "batch": cfg["batch"],
                        "lr": cfg["lr"], "l2": cfg["l2"],
                        "hidden": cfg.get("hidden"), "seed": cfg["seed"],
                        "rng_seed": cfg["rng_seed"]},
        "config_origin": origin,
        "snapshot_id": snap.name,
        "days": {"val": val_days, "test": test_days},
        # top-level copies: tools/experiment.py promote() reads these keys
        "val_days": val_days,
        "test_days": test_days,
        "counts": meta["pairs"],
        "data": meta,
        "feature_dim": int(fz.dim),
        "n_labels": int(len(fz.vocabs["label"])),
        "train_pairs_dropped_unknown": dropped,
        "temperature": round(temperature, 4),
        "unknown": {"val": int((yva < 0).sum()), "test": int((yte < 0).sum())},
        "epochs_this_run": epochs,
        "total_epochs": total_epochs,
        "train_seconds": seconds,
        "metrics": {"val": val_metrics, "test": test_metrics,
                    "current_test": cur_metrics},
        "gate": cand_gate,
        "current_gate": cur_gate,
        "promotion": {"decision": decision, "checks": checks},
        "code_sha256": exp.code_fingerprint(),
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_report(run_dir, result)

    if decision == "promote":
        phase(run_id, "promote", "发布模型", decision=decision)
        backup = exp.promote(run_dir, result)
        log(f"PROMOTED -> {MODEL_DIR} (backup {backup})")
    elif decision == "would_promote":
        log("candidate would be promoted (use --promote to apply)")
    elif decision == "blocked_autotrain_running":
        log("promotion SKIPPED: autotrain is mid-cycle (use --force to "
            "override)")
    else:
        log("KEPT current model; failed checks:")
        for name, passed in checks:
            log(f"  {'PASS' if passed else 'FAIL'}  {name}")

    # ---- update the resume pointer (skip on dry-run) ------------------------
    if not args.dry_run:
        ptr = {
            "run_id": run_id,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": {"npz": rel(run_dir / "model_v2.npz"),
                           "json": rel(run_dir / "model_v2.json")},
            "optimizer_state": rel(run_dir / "optimizer_state.npz"),
            "resumed_from": source,
            "config": {**{k: cfg[k] for k in ("model", "batch", "lr", "l2",
                                              "hidden", "seed")},
                       "epochs_per_run": epochs,
                       "rng_seed": int(cfg["rng_seed"]) + epochs,
                       "total_epochs": total_epochs},
            "data": {"logs": str(logs_dir), "snapshot": snap.name,
                     "val_days": val_days, "test_days": test_days,
                     "train_outcomes": sorted(train_outcomes),
                     "eval_outcomes": sorted(eval_outcomes)},
            "metrics": {"val_top1": val_metrics["top1"],
                        "val_macro_top1": val_metrics["macro_top1"],
                        "test_top1": test_metrics["top1"],
                        "test_macro_top1": test_metrics["macro_top1"],
                        "temperature": round(temperature, 4)},
        }
        save_pointer(ptr)
        log(f"resume pointer updated: {RESUME_PTR} -> {run_id}")
        prune_resume_runs(KEEP_RESUME_RUNS, run_id,
                          (pointer or {}).get("run_id", ""))
    else:
        log("DRY-RUN: pointer not updated, no promotion, serving model "
            "untouched")

    phase(run_id, "done", "本轮完成", state="done", decision=decision,
          promoted=(decision == "promote"),
          seconds=round(time.time() - t0, 1),
          metrics={"top1": test_metrics["top1"],
                   "macro_top1": test_metrics["macro_top1"],
                   "precision_at_conf": test_metrics["precision_at_conf"],
                   "coverage_at_conf": test_metrics["coverage_at_conf"]},
          certified=cand_gate["certified"], eligible=cand_gate["eligible"])
    log(f"artifacts: {run_dir}")
    return result


def _write_report(run_dir: Path, r):
    lines = [f"# Resume run {r['run_id']}", "",
             f"- resumed from: `{r['resumed_from']}` "
             f"(optimizer restored: {r['optimizer_restored']}, "
             f"step {r['optimizer_step']})",
             f"- snapshot: `{r['snapshot_id']}`",
             f"- model: `{r['model']}` {r['hyperparams']}",
             f"- days: val={r['days']['val']} test={r['days']['test']}",
             f"- pairs: {r['counts']} (dropped unknown-label train pairs: "
             f"{r['train_pairs_dropped_unknown']})",
             f"- features: {r['feature_dim']}, labels: {r['n_labels']}",
             f"- epochs this run: {r['epochs_this_run']} "
             f"(total {r['total_epochs']})",
             f"- temperature (fit on val): {r['temperature']}",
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
    lines += ["", "## Promotion checks", ""]
    for name, ok in r["promotion"]["checks"]:
        lines.append(f"- {'PASS' if ok else 'FAIL'} — {name}")
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def status_cmd():
    pointer = load_pointer()
    print("=== resume chain (models/resume_latest.json) ===")
    print(json.dumps(pointer, ensure_ascii=False, indent=1) if pointer
          else "(none — next run warm-starts from models/model_v2)")
    print("\n=== serving model (models/current.json) ===")
    cur = MODEL_DIR / "current.json"
    if cur.exists():
        c = json.loads(cur.read_text(encoding="utf-8"))
        m = c.get("metrics", {})
        print(f"variant={c.get('variant')} experiment={c.get('experiment')} "
              f"promoted_at={c.get('promoted_at')} "
              f"top1={m.get('top1')} macro={m.get('macro_top1')}")
    else:
        print("(no current.json)")
    print("\n=== last experiment hyperparams (fallback config) ===")
    print(json.dumps(newest_experiment_hyperparams(), ensure_ascii=False))
    print("\n=== autotrain ===")
    st = read_status()
    print(f"state={st.get('state')} cycle={st.get('cycle')} "
          f"next_cycle_at={st.get('next_cycle_at')} busy={autotrain_busy()}")


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Resume policy training from the latest checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--status", action="store_true",
                   help="show the resumable state and exit")
    p.add_argument("--logs", default=None,
                   help=f"log directory (default: resume chain value or "
                        f"{DEFAULT_OAS / 'log'})")
    p.add_argument("--oas", default=str(DEFAULT_OAS),
                   help="OAS repo for the task list used by the gate")
    p.add_argument("--snapshot", default=None,
                   help="reuse/create this frozen snapshot id")
    p.add_argument("--val-days", default=None,
                   help="comma-separated validation days (default: auto)")
    p.add_argument("--test-days", default=None,
                   help="comma-separated test days (default: auto)")
    p.add_argument("--epochs", type=int, default=None,
                   help="ADDITIONAL epochs to train this run "
                        "(default: 30, or the resume chain value)")
    p.add_argument("--model", choices=("softmax", "mlp"), default=None,
                   help="override the model kind (default: from checkpoint)")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--l2", type=float, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-every", type=int, default=10,
                   help="epoch logging interval (0 = quiet)")
    p.add_argument("--promote", action="store_true",
                   help="atomically publish if the promotion gate passes")
    p.add_argument("--dry-run", action="store_true",
                   help="train + evaluate + write diagnostics, but never "
                        "update the pointer or publish")
    p.add_argument("--from-serving", action="store_true",
                   help="ignore the resume chain; warm-start from "
                        "models/model_v2 with a fresh optimiser")
    p.add_argument("--from", dest="from_run", default=None,
                   metavar="RUN_ID",
                   help="resume from experiments/<RUN_ID> instead")
    p.add_argument("--force", action="store_true",
                   help="promote even while autotrain is mid-cycle")
    p.add_argument("--train-outcomes", default=None,
                   help="comma-separated episode outcomes for training "
                        "(default: success)")
    p.add_argument("--eval-outcomes", default=None,
                   help="comma-separated episode outcomes for val/test "
                        "(default: success)")
    p.add_argument("--keep", type=int, default=KEEP_RESUME_RUNS,
                   help="how many resume-* run dirs to keep")
    args = p.parse_args(argv)
    if args.logs is None:
        ptr = load_pointer()
        args.logs = (ptr or {}).get("data", {}).get(
            "logs", str(DEFAULT_OAS / "log"))
    return args


def main(argv) -> int:
    args = parse_args(argv)
    if args.status:
        status_cmd()
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
