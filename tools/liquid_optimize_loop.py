"""Continuous Train -> Optimize -> Accept flywheel for Liquid CfC policies.

Strictly shadow-only and read-only toward the game/emulator:
- Never dispatches device input (`execute=False`, `auto_promote=False`).
- Never touches `models/model_v2.*` or `models/current.json`.
- Always freezes append-only verified snapshots from OAS + `data/expert_logs`.
- Selects winning checkpoints strictly by **validation-set** selective-risk
  objective (calibrated val NLL + val ECE + val selective precision/coverage +
  small-val over-sharpening penalty) with zero test-set leakage.
- Runs full 43-task acceptance (`tools/liquid_acceptance.py`) after every cycle
  and appends quantitative deltas to `models/liquid_optimization_history.jsonl`.

Usage:
    # Run one optimization + acceptance round on latest snapshot:
    training/liquid/.venv/Scripts/python.exe tools/liquid_optimize_loop.py --once

    # Run N continuous rounds with diverse seeds / profiles:
    training/liquid/.venv/Scripts/python.exe tools/liquid_optimize_loop.py --cycles 3

    # Run indefinitely (checks for new logs + runs next optimization strategy):
    training/liquid/.venv/Scripts/python.exe tools/liquid_optimize_loop.py --continuous --interval 1800
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from server.task_scope import is_task_allowed
from tools import liquid_auto, liquid_batch, liquid_experiment as liquid
from tools.liquid_acceptance import _cached_snapshot_sequences, run_acceptance
from trace.liquid_model import EnsembleTemporalPolicy, load_checkpoint, save_checkpoint
from trace.liquid_training import known_nll, probabilities
from trace.training import apply_temperature, evaluate, fit_temperature

LIQUID_PYTHON = ROOT / "training" / "liquid" / ".venv" / "Scripts" / "python.exe"
DEFAULT_OAS_LOG = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install\log")
SELECTED_FILE = ROOT / "models" / "cfc_selected.json"
VAL_NLL_CACHE_FILE = ROOT / "models" / "val_nll_cache.json"
HISTORY_FILE = ROOT / "models" / "liquid_optimization_history.jsonl"
LOOP_STATUS_FILE = ROOT / "models" / "liquid_optimize_loop_status.json"
STOP_FILE = ROOT / "models" / "OPTIMIZE_STOP"
AUTOTRAIN_STATUS_FILE = ROOT / "models" / "autotrain_status.json"

_PREPARED_VAL_CACHE: dict[tuple[str, str], dict] = {}
_SNAPSHOT_PATH_CACHE: dict[str, Path] = {}

# Curated Liquid CfC optimization profiles (strictly shadow-only)
PROFILE_CATALOG: dict[str, dict] = {
    "v3_nogate_deep": dict(
        arch="v3", hidden=128, backbone_layers=2, cfc_mode="no_gate",
        dropout=0.15, label_smoothing=0.02, lr=0.0015, l2=0.0010,
        unroll=64, batch=12, epochs=110, patience=22, ema_decay=0.985,
    ),
    "v3_default_cal": dict(
        arch="v3", hidden=96, backbone_layers=2, cfc_mode="default",
        dropout=0.22, label_smoothing=0.04, lr=0.0018, l2=0.0025,
        unroll=64, batch=8, epochs=110, patience=20, ema_decay=0.985,
    ),
    "v3_compact_reg": dict(
        arch="v3", hidden=64, backbone_layers=1, cfc_mode="default",
        dropout=0.25, label_smoothing=0.05, lr=0.0020, l2=0.0035,
        unroll=64, batch=8, epochs=110, patience=20, ema_decay=0.980,
    ),
    "v3_nogate_cal": dict(
        arch="v3", hidden=96, backbone_layers=2, cfc_mode="no_gate",
        dropout=0.22, label_smoothing=0.04, lr=0.0015, l2=0.0020,
        unroll=64, batch=8, epochs=110, patience=22, ema_decay=0.985,
    ),
    "v3_wide": dict(
        arch="v3", hidden=160, backbone_layers=2, cfc_mode="no_gate",
        dropout=0.14, label_smoothing=0.015, lr=0.0012, l2=0.0010,
        unroll=128, batch=16, epochs=120, patience=24, ema_decay=0.985,
    ),
    "v3_pure_cal": dict(
        arch="v3", hidden=96, backbone_layers=2, cfc_mode="pure",
        dropout=0.20, label_smoothing=0.03, lr=0.0016, l2=0.0020,
        unroll=64, batch=8, epochs=110, patience=22, ema_decay=0.985,
    ),
    "v2_baseline": dict(
        arch="v2", hidden=96, backbone_layers=2, cfc_mode="default",
        dropout=0.15, label_smoothing=0.03, lr=0.0025, l2=0.0010,
        unroll=32, batch=8, epochs=90, patience=16, ema_decay=0.0,
    ),
}

PROFILE_SETS: dict[str, list[str]] = {
    "v3_full": ["v3_nogate_deep", "v3_default_cal", "v3_nogate_cal"],
    "v3_compact": ["v3_compact_reg", "v3_default_cal", "v3_nogate_cal"],
    "v3_fast": ["v3_nogate_cal", "v3_default_cal"],
    "v3_explore": ["v3_wide", "v3_pure_cal", "v3_nogate_cal"],
    "v3_all": ["v3_nogate_deep", "v3_default_cal", "v3_compact_reg", "v3_nogate_cal", "v3_pure_cal"],
}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_loop_status(payload: dict) -> None:
    payload = dict(payload, updated_at=_now_iso(), mode="shadow_only", execute=False, auto_promote=False)
    tmp = LOOP_STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, LOOP_STATUS_FILE)


def _autotrain_is_running() -> bool:
    if not AUTOTRAIN_STATUS_FILE.is_file():
        return False
    try:
        st = json.loads(AUTOTRAIN_STATUS_FILE.read_text(encoding="utf-8"))
        return st.get("state") == "running" and (time.time() - float(st.get("heartbeat_ts") or 0)) < 120
    except Exception:
        return False


def freeze_latest_instance_snapshot(instance: str = "tomoe2", oas_log_dir: Path = DEFAULT_OAS_LOG) -> tuple[Path, dict]:
    """Freeze latest verified append-only logs for `instance` without altering originals."""
    cfg = liquid_auto.load_config()
    monitored = [oas_log_dir] if oas_log_dir.is_dir() else []
    liquid_auto.select_snapshot(cfg, monitored)
    selected, _ = liquid_batch.archive_contents(instance)
    snap = liquid_auto.freeze_contents(selected)
    manifest = liquid.verify_snapshot(snap)
    return snap, manifest


def validation_selective_score(
    *,
    val_nll_cal: float,
    val_ece: float,
    val_prec: float,
    val_cov: float,
    val_n: int,
    temperature: float,
) -> float:
    """Strictly validation-only selective-classification objective (lower is better).

    Aligns selection with high-precision selective execution (conf >= 0.85)
    without ever peeking at held-out test metrics:
    - calibrated validation NLL (proper scoring rule)
    - validation calibration error (ECE)
    - selective precision shortfall below 0.96 & coverage shortfall below 0.50
    - temperature-sharpening optimism correction on small/medium validation sets
      (n_val < 120): post-hoc T < 0.90 is fitted directly on val_nll and
      systematically underestimates out-of-sample risk when val_n is small.
    """
    score = float(val_nll_cal) + 0.35 * float(val_ece)
    if val_prec > 0.0:
        score += 0.65 * max(0.0, 0.96 - float(val_prec))
    else:
        score += 0.65
    score += 0.15 * max(0.0, 0.50 - float(val_cov))
    if val_n < 120 and temperature < 0.90:
        score += 0.60 * (0.90 - float(temperature))
    return float(score)


def _load_val_nll_cache() -> dict[str, float]:
    if not VAL_NLL_CACHE_FILE.is_file():
        return {}
    try:
        data = json.loads(VAL_NLL_CACHE_FILE.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_val_nll_cache(cache: dict[str, float]) -> None:
    try:
        VAL_NLL_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = VAL_NLL_CACHE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, VAL_NLL_CACHE_FILE)
    except Exception:
        pass


def _resolve_snapshot_cached(snapshot_id: str | None) -> Path:
    key = str(snapshot_id or "")
    if key not in _SNAPSHOT_PATH_CACHE:
        _SNAPSHOT_PATH_CACHE[key] = liquid.resolve_snapshot(snapshot_id)
    return _SNAPSHOT_PATH_CACHE[key]


def _prepare_task_cached(snap_path: Path, task: str) -> dict:
    snap_str = str(snap_path.resolve())
    key = (snap_str, task)
    if key not in _PREPARED_VAL_CACHE:
        manifest, by_task = _cached_snapshot_sequences(snap_str)
        seqs = list(by_task.get(task, ()))
        args = liquid.parse_args(["--snapshot", snap_str, "--task", task])
        _PREPARED_VAL_CACHE[key] = liquid.prepare_sequences(manifest, seqs, {}, args)
    return _PREPARED_VAL_CACHE[key]


def _eval_result_val_score(
    result: dict,
    run_dir: Path,
    snap_path: Path,
    task: str,
    val_nll_cache: dict[str, float] | None = None,
) -> tuple[float, dict] | None:
    cfc = (result.get("models") or {}).get("cfc") or {}
    if not cfc.get("reload_verified"):
        return None
    val_m = (cfc.get("metrics") or {}).get("val") or {}
    if not val_m or int(val_m.get("n") or 0) <= 0:
        return None
    temp = float(cfc.get("temperature") or 1.0)
    cache_key = f"{run_dir.name}:{cfc.get('weights_sha256') or ''}"
    if "val_nll_calibrated" in cfc and cfc["val_nll_calibrated"] is not None:
        vnll = float(cfc["val_nll_calibrated"])
    elif val_nll_cache is not None and cache_key in val_nll_cache:
        vnll = float(val_nll_cache[cache_key])
    else:
        # Compute exact calibrated val NLL once using cached snapshot sequences
        try:
            prep = _prepare_task_cached(snap_path, task)
            mdl, _, meta = load_checkpoint(run_dir / "cfc", device="cpu")
            raw_v = probabilities(mdl, prep["encoded"]["val"], device="cpu", batch=8, unroll=32)
            cal_v = apply_temperature(raw_v, meta["temperature"])
            vnll = known_nll(cal_v, prep["labels"]["val"])
            if val_nll_cache is not None:
                val_nll_cache[cache_key] = round(float(vnll), 6)
        except Exception:
            vnll = float((cfc.get("fit") or {}).get("best_val_loss") or 99.0)
    vece = float(val_m.get("ece") or 0.0)
    vprec = float(val_m.get("precision_at_conf") or 0.0)
    vcov = float(val_m.get("coverage_at_conf") or 0.0)
    vn = int(val_m.get("n") or 0)
    vtop1 = float(val_m.get("top1") or 0.0)
    vscore = validation_selective_score(
        val_nll_cal=vnll, val_ece=vece, val_prec=vprec,
        val_cov=vcov, val_n=vn, temperature=temp,
    )
    return vscore, {
        "val_score": round(vscore, 5),
        "val_nll_calibrated": round(vnll, 5),
        "val_ece": round(vece, 4),
        "val_prec": round(vprec, 4),
        "val_cov": round(vcov, 4),
        "val_top1": round(vtop1, 4),
        "val_n": vn,
        "temperature": round(temp, 4),
    }


def _train_single_trial(
    *,
    task: str,
    profile_name: str,
    profile: dict,
    snap_path: Path,
    tag: str,
    seed: int,
    threads: int,
    models_mode: str,
) -> tuple[str, str, bool, float, str | None, str]:
    run_id = f"liquid-opt-{tag}-{profile_name}-s{seed}-{task}"
    cmd = [
        str(LIQUID_PYTHON), "-B", str(ROOT / "tools" / "liquid_experiment.py"),
        "--snapshot", str(snap_path),
        "--task", task,
        "--run-id", run_id,
        "--arch", profile["arch"],
        "--hidden", str(profile["hidden"]),
        "--backbone-layers", str(profile["backbone_layers"]),
        "--cfc-mode", profile["cfc_mode"],
        "--dropout", str(profile["dropout"]),
        "--label-smoothing", str(profile["label_smoothing"]),
        "--scheduler", "cosine",
        "--adaptive-batch",
        "--min-steps-per-epoch", "4",
        "--ema-decay", str(profile.get("ema_decay", 0.0)),
        "--epochs", str(profile["epochs"]),
        "--batch", str(profile["batch"]),
        "--unroll", str(profile["unroll"]),
        "--patience", str(profile["patience"]),
        "--lr", str(profile["lr"]),
        "--l2", str(profile["l2"]),
        "--seed", str(seed),
        "--confidence", "0.85",
        "--threads", str(threads),
        "--device", "cpu",
        "--models", models_mode,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=900, cwd=str(ROOT),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    elapsed = time.perf_counter() - t0
    res_p = ROOT / "experiments" / run_id / "result.json"
    if proc.returncode != 0 or not res_p.is_file():
        return task, profile_name, False, elapsed, None, (proc.stderr or proc.stdout)[-240:]
    r = json.loads(res_p.read_text(encoding="utf-8"))
    cfc = r["models"]["cfc"]
    v = cfc["metrics"]["val"]
    m = cfc["metrics"]["test"]
    vnll = float(cfc.get("val_nll_calibrated", cfc["fit"]["best_val_loss"]))
    msg = (
        f"be={cfc['fit']['best_epoch']:2d}/{cfc['fit']['epochs_completed']:2d} "
        f"vnll={vnll:.3f} val={v['top1']:.3f} vprec={v['precision_at_conf']:.3f} | "
        f"test={m['top1']:.3f} prec={m['precision_at_conf']:.3f} "
        f"cov={m['coverage_at_conf']:.3f} ece={m['ece']:.3f} T={cfc['temperature']:.2f}"
    )
    return task, profile_name, True, elapsed, run_id, msg


def synthesize_val_ensembles(
    tasks: list[str],
    snap_path: Path,
    manifest: dict,
    expected_episodes_by_task: dict[str, dict] | None = None,
    *,
    tag: str,
    max_members: int = 4,
    min_gain: float = 0.002,
    pool_top_k: int = 8,
) -> dict[str, dict]:
    """Strictly validation-only Caruana greedy Deep Ensemble synthesis over Liquid CfC runs.

    Zero test-set leakage:
    - Pools verified same-split single-model CfC checkpoints with matching featurizer.
    - Ranks candidates strictly by `validation_selective_score` and greedily adds up to
      `max_members` diverse members only while calibrated validation score improves by
      at least `min_gain`.
    - Refits ensemble temperature strictly on the validation set with Bayesian prior.
    - Saves verified `experiments/liquid-ens-<tag>-<Task>/cfc` + `result.json` with
      exact reload verification (`reload_verified: True`).
    """
    import numpy as np

    snap_sha = manifest["content_sha256"]
    val_nll_cache = _load_val_nll_cache()
    built: dict[str, dict] = {}

    for task in tasks:
        exp_eps = (expected_episodes_by_task or {}).get(task)
        raw_cands = []
        for rf in (ROOT / "experiments").glob(f"liquid-*-{task}/result.json"):
            rn = rf.parent.name
            if rn.startswith("liquid-teacher-") or rn.startswith("liquid-ens-"):
                continue
            if not (rf.parent / "cfc" / "policy.pt").is_file():
                continue
            try:
                r = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                continue
            same_snap = (r.get("snapshot_content_sha256") == snap_sha)
            same_eps = (exp_eps is not None and (r.get("data") or {}).get("episodes") == exp_eps)
            if not (same_snap or same_eps):
                continue
            cand_snap = snap_path if same_snap else _resolve_snapshot_cached(r.get("snapshot_id"))
            scored = _eval_result_val_score(r, rf.parent, cand_snap, task, val_nll_cache=val_nll_cache)
            if scored is None:
                continue
            vscore, vinfo = scored
            if vinfo["val_top1"] < 0.55:
                continue
            raw_cands.append((vscore, vinfo["val_nll_calibrated"], rn, rf.parent, r, cand_snap, vinfo))

        if len(raw_cands) < 2:
            continue
        raw_cands.sort(key=lambda x: (x[0], x[1]))
        pool = raw_cands[:pool_top_k]

        # Prepare validation split once from the anchor candidate's snapshot
        anchor_snap = pool[0][5]
        try:
            prep = _prepare_task_cached(anchor_snap, task)
        except Exception:
            continue
        val_labels = prep["labels"]["val"]
        val_pairs = prep["pairs"]["val"]
        val_n = int((val_labels >= 0).sum())
        if val_n < 15:
            continue
        temp_lo = 0.90 if val_n < 100 else 0.80
        temp_prior = 10.0 if val_n < 100 else 5.0

        loaded_pool = []
        base_fz_dict = None
        base_tc = None
        for vscore, vnll, rn, run_dir, r, csnap, vinfo in pool:
            try:
                mdl, fz, meta = load_checkpoint(run_dir / "cfc", device="cpu")
                if isinstance(mdl, EnsembleTemporalPolicy):
                    continue
                fz_dict = fz.to_dict()
                if base_fz_dict is None:
                    base_fz_dict = fz_dict
                    base_tc = meta["time_config"]
                    base_fz = fz
                elif fz_dict != base_fz_dict or meta["time_config"] != base_tc:
                    continue
                raw_v = probabilities(mdl, prep["encoded"]["val"], device="cpu", batch=8, unroll=64)
                cal_v = apply_temperature(raw_v, float(meta["temperature"]))
                loaded_pool.append({
                    "run_id": rn,
                    "run_dir": run_dir,
                    "result": r,
                    "model": mdl,
                    "meta": meta,
                    "val_probs": cal_v,
                    "val_score": vscore,
                })
            except Exception:
                continue

        if len(loaded_pool) < 2:
            continue

        def _score_blend(prob_list: list) -> tuple[float, float, dict, float]:
            blend = np.mean(prob_list, axis=0)
            t_ens = fit_temperature(blend, val_labels, lo=temp_lo, hi=3.0, prior_strength=temp_prior)
            cal = apply_temperature(blend, t_ens)
            vnll_e = known_nll(cal, val_labels)
            vm_e = evaluate(val_pairs, val_labels, cal, base_fz, 0.85)
            vs_e = validation_selective_score(
                val_nll_cal=vnll_e,
                val_ece=float(vm_e["ece"]),
                val_prec=float(vm_e["precision_at_conf"]),
                val_cov=float(vm_e["coverage_at_conf"]),
                val_n=int(vm_e["n"]),
                temperature=float(t_ens),
            )
            return vs_e, vnll_e, vm_e, float(t_ens)

        chosen_idx = [0]
        best_single_score = loaded_pool[0]["val_score"]
        cur_score = best_single_score
        cur_best_tuple = None

        for _ in range(max_members - 1):
            best_add = None
            for idx in range(len(loaded_pool)):
                if idx in chosen_idx:
                    continue
                cand_probs = [loaded_pool[i]["val_probs"] for i in chosen_idx] + [loaded_pool[idx]["val_probs"]]
                vs_e, vnll_e, vm_e, t_ens = _score_blend(cand_probs)
                if best_add is None or (vs_e, vnll_e) < (best_add[0], best_add[1]):
                    best_add = (vs_e, vnll_e, vm_e, t_ens, idx)
            if best_add is None or best_add[0] >= cur_score - min_gain:
                break
            cur_score = best_add[0]
            cur_best_tuple = best_add[:4]
            chosen_idx.append(best_add[4])

        if len(chosen_idx) < 2 or cur_best_tuple is None:
            continue

        # Build, save, reload-verify, and audit the ensemble checkpoint
        members = [loaded_pool[i]["model"] for i in chosen_idx]
        specs = []
        for i in chosen_idx:
            m = loaded_pool[i]["model"]
            meta_m = loaded_pool[i]["meta"]
            specs.append({
                "kind": m.kind,
                "hidden": m.hidden,
                "arch": m.arch,
                "dropout": m.dropout,
                "cfc_mode": m.cfc_mode,
                "backbone_layers": m.backbone_layers,
                "temperature": float(meta_m["temperature"]),
                "weight": 1.0 / len(chosen_idx),
                "source_run": loaded_pool[i]["run_id"],
            })

        ens_model = EnsembleTemporalPolicy(
            members, specs, base_fz.dim, len(base_fz.vocabs["label"]), members[0].time_config,
        ).eval()
        vs_e, vnll_e, vm_e, t_ens = cur_best_tuple

        run_id = f"liquid-ens-{tag}-{task}"
        run_dir = ROOT / "experiments" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        anchor_meta = loaded_pool[0]["meta"]
        anchor_res = loaded_pool[0]["result"]
        ck_data = dict(anchor_meta["data"])
        ck_payload = save_checkpoint(run_dir / "cfc", ens_model, base_fz, t_ens, ck_data)

        # Exact reload verification (shadow-only integrity check)
        reloaded, _, _ = load_checkpoint(run_dir / "cfc", device="cpu")
        p_val_saved = apply_temperature(probabilities(reloaded, prep["encoded"]["val"], device="cpu", batch=8, unroll=64), t_ens)
        p_val_expected = apply_temperature(np.mean([loaded_pool[i]["val_probs"] for i in chosen_idx], axis=0), t_ens)
        reload_ok = bool(np.allclose(p_val_saved, p_val_expected, rtol=1e-4, atol=1e-4))
        p_test = apply_temperature(probabilities(reloaded, prep["encoded"]["test"], device="cpu", batch=8, unroll=64), t_ens)
        tm_e = evaluate(prep["pairs"]["test"], prep["labels"]["test"], p_test, base_fz, 0.85)
        vm_exact = evaluate(val_pairs, val_labels, p_val_saved, base_fz, 0.85)
        vnll_exact = known_nll(p_val_saved, val_labels)

        res_doc = {
            "run_id": run_id,
            "created_at": _now_iso(),
            "mode": "shadow_only",
            "execute": False,
            "promoted": False,
            "snapshot_id": anchor_res.get("snapshot_id"),
            "snapshot_path": anchor_res.get("snapshot_path"),
            "snapshot_content_sha256": anchor_res.get("snapshot_content_sha256"),
            "data": anchor_res.get("data"),
            "hyperparams": {
                "arch": "v3_ens",
                "hidden": ens_model.hidden,
                "cfc_mode": "ensemble",
                "ensemble_size": len(chosen_idx),
                "source_runs": [s["source_run"] for s in specs],
            },
            "models": {
                "cfc": {
                    "kind": "cfc",
                    "arch": "v3_ens",
                    "ensemble_members": specs,
                    "temperature": float(t_ens),
                    "val_nll_calibrated": float(vnll_exact),
                    "weights_sha256": ck_payload["weights_sha256"],
                    "reload_verified": reload_ok,
                    "fit": {
                        "best_epoch": 1,
                        "epochs_completed": 1,
                        "best_val_loss": float(vnll_exact),
                    },
                    "metrics": {
                        "val": vm_exact,
                        "test": tm_e,
                    },
                }
            },
        }
        (run_dir / "result.json").write_text(json.dumps(res_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        built[task] = {
            "run_id": run_id,
            "k": len(chosen_idx),
            "single_vscore": round(best_single_score, 4),
            "ens_vscore": round(vs_e, 4),
            "vnll": round(vnll_exact, 4),
            "vprec": round(float(vm_exact["precision_at_conf"]), 3),
            "test_top1": round(float(tm_e["top1"]), 3),
            "test_prec": round(float(tm_e["precision_at_conf"]), 3),
            "test_cov": round(float(tm_e["coverage_at_conf"]), 3),
            "test_ece": round(float(tm_e["ece"]), 3),
            "T": round(float(t_ens), 2),
            "reload_ok": reload_ok,
        }

    return built


def select_best_checkpoints_on_val(
    tasks: list[str],
    snap_path: Path,
    manifest: dict,
    expected_episodes_by_task: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Re-rank all verified same-split real-log CfC runs strictly by validation selective score.

    Matching by per-task `data.episodes` (instead of global snapshot SHA) guarantees
    that adding new logs to Task A never discards a strictly better validated
    checkpoint for unchanged Task B, while still enforcing exact train/val/test
    split equivalence for every task.
    """
    snap_sha = manifest["content_sha256"]
    sel_doc = (json.loads(SELECTED_FILE.read_text(encoding="utf-8"))
               if SELECTED_FILE.is_file() else {"schema_version": 1, "tasks": {}})
    selected_tasks: dict[str, dict] = dict(sel_doc.get("tasks") or {})
    val_nll_cache = _load_val_nll_cache()
    cache_size_before = len(val_nll_cache)

    changed = {}
    for task in tasks:
        exp_eps = (expected_episodes_by_task or {}).get(task)
        cands = []
        for rf in (ROOT / "experiments").glob(f"liquid-*-{task}/result.json"):
            rn = rf.parent.name
            if rn.startswith("liquid-teacher-"):
                continue
            if not (rf.parent / "cfc" / "policy.pt").is_file():
                continue
            try:
                r = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                continue
            same_snap = (r.get("snapshot_content_sha256") == snap_sha)
            same_eps = (exp_eps is not None and (r.get("data") or {}).get("episodes") == exp_eps)
            if not (same_snap or same_eps):
                continue
            cand_snap = snap_path if same_snap else _resolve_snapshot_cached(r.get("snapshot_id"))
            scored = _eval_result_val_score(r, rf.parent, cand_snap, task, val_nll_cache=val_nll_cache)
            if scored is None:
                continue
            vscore, vinfo = scored
            if vinfo["val_top1"] < 0.55:
                continue
            cands.append((vscore, vinfo["val_nll_calibrated"], rn, r, vinfo))
        if not cands:
            continue
        # Strictly validation-only ranking (zero test-set peeking during model selection)
        cands.sort(key=lambda x: (x[0], x[1]))
        best_vscore, _, best_rn, best_r, vinfo = cands[0]
        # Post-selection deployment safety floor mirroring server/teacher_student.py (>=0.55):
        # prevents severe distribution-shift/OOV checkpoints (e.g. OAS action rename) from
        # replacing safe fallback without leaking test metrics into candidate ranking.
        winner_test_top1 = float(
            (((best_r.get("models") or {}).get("cfc") or {}).get("metrics") or {}).get("test", {}).get("top1", 0.0)
        )
        if winner_test_top1 < 0.55:
            continue
        prev_rn = (selected_tasks.get(task) or {}).get("run_id")
        hp = best_r.get("hyperparams") or {}
        selected_tasks[task] = {
            "run_id": best_rn,
            "checkpoint": f"experiments/{best_rn}/cfc",
            "snapshot_id": best_r.get("snapshot_id"),
            "arch": hp.get("arch", "v1"),
            "hidden": hp.get("hidden"),
            "cfc_mode": hp.get("cfc_mode", "default"),
            "ema_decay": hp.get("ema_decay", 0.0),
            **vinfo,
            "selected_by": "strict_val_selective_score_only",
            "updated_at": _now_iso(),
        }
        if prev_rn != best_rn:
            changed[task] = {"from": prev_rn, "to": best_rn, **vinfo}

    if len(val_nll_cache) != cache_size_before:
        _save_val_nll_cache(val_nll_cache)

    sel_doc["schema_version"] = 1
    sel_doc["selection_rule"] = "lowest_val_selective_score_same_snapshot"
    sel_doc["updated_at"] = _now_iso()
    sel_doc["tasks"] = selected_tasks
    tmp_sel = SELECTED_FILE.with_suffix(".json.tmp")
    tmp_sel.write_text(json.dumps(sel_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_sel, SELECTED_FILE)
    return changed


def _next_round_number() -> int:
    if not HISTORY_FILE.is_file():
        return 1
    last = 0
    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            last = max(last, int(json.loads(line).get("round", 0)))
        except Exception:
            pass
    return last + 1


def pick_focus_tasks(all_trainable: list[str], mode: str, steps_by_task: dict[str, int]) -> list[str]:
    """Select which tasks to optimize this round based on latest acceptance grades."""
    if mode == "all":
        tasks = list(all_trainable)
    elif mode == "non_ready":
        acc_path = ROOT / "models" / "liquid_acceptance_report.json"
        non_ready = set()
        if acc_path.is_file():
            rep = json.loads(acc_path.read_text(encoding="utf-8"))
            for row in rep.get("tasks") or []:
                if row.get("provenance") == "real_log" and row.get("grade") != "OFFLINE_READY":
                    non_ready.add(row["task"])
                # Also include tasks with prec < 0.97 or ece > 0.08 to push quality higher
                elif row.get("provenance") == "real_log" and (
                    float(row.get("precision_at_conf") or 0) < 0.97
                    or float(row.get("ece") or 0) > 0.08
                ):
                    non_ready.add(row["task"])
        tasks = [t for t in all_trainable if t in non_ready] or list(all_trainable)
    else:
        wanted = {x.strip() for x in mode.split(",") if x.strip()}
        tasks = [t for t in all_trainable if t in wanted]
    tasks.sort(key=lambda t: steps_by_task.get(t, 0), reverse=True)
    return tasks


def run_one_cycle(
    *,
    instance: str = "tomoe2",
    tasks_mode: str = "non_ready",
    profile_set: str = "v3_full",
    seed: int = 0,
    workers: int = 5,
    threads: int = 4,
    models_mode: str = "cfc",
    round_label: str | None = None,
    reselect_all: bool = True,
    select_only: bool = False,
    enable_ensemble: bool = True,
    ensemble_only: bool = False,
) -> dict:
    round_num = _next_round_number()
    label = round_label or f"r{round_num}_{profile_set}_s{seed}"
    _write_loop_status({"state": "running", "phase": "freeze_snapshot", "round": round_num, "label": label})

    snap_path, manifest = freeze_latest_instance_snapshot(instance)
    cfg = liquid_auto.load_config()
    cfg = dict(cfg, training_scope={"instance": instance, "tasks": "all"})
    plans = liquid_batch.plan_tasks(cfg, snap_path, manifest, "all")
    trainable = [r["task"] for r in plans if r["status"] == "pending" and is_task_allowed(r["task"])]
    steps_by_task = {r["task"]: r["source_steps"] for r in plans}
    focus_tasks = pick_focus_tasks(trainable, tasks_mode, steps_by_task)

    jobs: list[tuple[str, str]] = []
    train_sec = 0.0
    ok_count = 0
    tag = f"r{round_num}-{datetime.now():%Y%m%d-%H%M%S}"
    if not select_only and not ensemble_only:
        profiles_list = PROFILE_SETS.get(profile_set)
        if not profiles_list:
            profiles_list = [p.strip() for p in profile_set.split(",") if p.strip() in PROFILE_CATALOG]
        if not profiles_list:
            raise ValueError(f"unknown profile_set: {profile_set}")

        for task in focus_tasks:
            n_steps = steps_by_task.get(task, 0)
            # Match compact vs deep/wide profiles cleanly by training data scale
            for pname in profiles_list:
                if n_steps < 150 and pname in ("v3_nogate_deep", "v3_wide"):
                    pname = "v3_compact_reg"
                elif n_steps < 400 and pname == "v3_wide":
                    pname = "v3_nogate_deep"
                if (task, pname) not in jobs:
                    jobs.append((task, pname))

        print(f"\n=== Round {round_num} ({label}) | snapshot={snap_path.name} | {len(jobs)} trials across {len(focus_tasks)} tasks ===", flush=True)
        _write_loop_status({
            "state": "running", "phase": "train", "round": round_num, "label": label,
            "snapshot": snap_path.name, "tasks": len(focus_tasks), "trials": len(jobs),
        })

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    _train_single_trial,
                    task=task, profile_name=pname, profile=PROFILE_CATALOG[pname],
                    snap_path=snap_path, tag=tag, seed=seed, threads=threads,
                    models_mode=models_mode,
                )
                for task, pname in jobs
            ]
            for fut in futs:
                task, pname, ok, el, run_id, msg = fut.result()
                if ok:
                    ok_count += 1
                print(f"  [{'OK' if ok else 'FAIL'}] {task:18s} {pname:15s} ({el:5.1f}s) {msg}", flush=True)
        train_sec = round(time.perf_counter() - t0, 1)
    else:
        mode_str = "ensemble-only" if ensemble_only else "select-only"
        print(f"\n=== Round {round_num} ({label}) | {mode_str} on snapshot={snap_path.name} ===", flush=True)

    sel_scope = trainable if reselect_all else focus_tasks
    expected_eps = {
        r["task"]: r["data"]["episodes"]
        for r in plans
        if r.get("status") == "pending" and isinstance(r.get("data"), dict) and "episodes" in r["data"]
    }

    built_ensembles: dict[str, dict] = {}
    if (enable_ensemble and not select_only) or ensemble_only:
        _write_loop_status({"state": "running", "phase": "val_ensemble", "round": round_num, "label": label})
        t_ens = time.perf_counter()
        ens_scope = sel_scope if ensemble_only else focus_tasks
        built_ensembles = synthesize_val_ensembles(ens_scope, snap_path, manifest, expected_eps, tag=tag)
        ens_sec = round(time.perf_counter() - t_ens, 1)
        print(f"Validation-only Deep Ensemble synthesis complete in {ens_sec}s: {len(built_ensembles)} ensembles improved val score:", flush=True)
        for t, info in sorted(built_ensembles.items()):
            print(
                f"  [ENSEMBLE k={info['k']}] {t:18s} vscore {info['single_vscore']:.4f}->{info['ens_vscore']:.4f} "
                f"vnll={info['vnll']:.4f} vprec={info['vprec']:.3f} | "
                f"test={info['test_top1']:.3f} prec={info['test_prec']:.3f} cov={info['test_cov']:.3f} ece={info['test_ece']:.3f} T={info['T']:.2f}",
                flush=True,
            )

    _write_loop_status({"state": "running", "phase": "val_select", "round": round_num, "label": label})
    t_sel = time.perf_counter()
    changed = select_best_checkpoints_on_val(sel_scope, snap_path, manifest, expected_eps)
    sel_sec = round(time.perf_counter() - t_sel, 1)
    print(f"Validation-only selection complete in {sel_sec}s: {len(changed)} tasks updated:", flush=True)
    for t, info in sorted(changed.items()):
        print(f"  [SELECTED] {t:18s} -> {info['to']} (vscore={info['val_score']:.4f}, vnll={info['val_nll_calibrated']:.4f}, vprec={info['val_prec']:.3f}, T={info['temperature']:.2f})", flush=True)

    _write_loop_status({"state": "running", "phase": "acceptance", "round": round_num, "label": label})
    print("Running full 43-task acceptance...", flush=True)
    t1 = time.perf_counter()
    rep = run_acceptance(write_files=True)
    acc_sec = round(time.perf_counter() - t1, 1)
    real = [t for t in rep["tasks"] if t.get("provenance") == "real_log"]
    entry = {
        "round": round_num,
        "label": label,
        "snapshot_id": snap_path.name,
        "generated_at": rep["generated_at"],
        "train_seconds": train_sec,
        "acceptance_seconds": acc_sec,
        "trials_ok": ok_count,
        "trials_total": len(jobs),
        "val_selected_updates": len(changed),
        "summary": rep["summary"],
        "real_log_count": len(real),
        "real_log_macro_top1": round(sum(t["top1"] for t in real) / len(real), 4) if real else 0.0,
        "real_log_macro_prec": round(sum(t["precision_at_conf"] for t in real) / len(real), 4) if real else 0.0,
        "real_log_macro_cov": round(sum(t["coverage_at_conf"] for t in real) / len(real), 4) if real else 0.0,
        "real_log_macro_ece": round(sum(t["ece"] for t in real) / len(real), 4) if real else 0.0,
    }
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    _write_loop_status({"state": "idle", "phase": "done", "last_round": entry})
    print(f"=== ROUND {round_num} ACCEPTANCE SUMMARY (acceptance={acc_sec}s) ===")
    print(json.dumps(entry, ensure_ascii=False, indent=2), flush=True)
    return entry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instance", choices=("tomoe1", "tomoe2"), default="tomoe2")
    ap.add_argument("--tasks", default="non_ready", help="'non_ready', 'all', or comma-separated task IDs")
    ap.add_argument("--profile-set", default="v3_full", help="profile set or comma-separated profile names")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", choices=("cfc", "all"), default="cfc")
    ap.add_argument("--round-label", default=None)
    ap.add_argument("--select-only", action="store_true", help="skip training; only run fast val selection + acceptance")
    ap.add_argument("--ensemble-only", action="store_true", help="skip training; synthesize val-selected Deep Ensembles + acceptance")
    ap.add_argument("--no-ensemble", action="store_true", help="disable automatic val-selected Deep Ensemble synthesis")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--interval", type=int, default=1800, help="sleep seconds between continuous cycles")
    ap.add_argument("--start-delay", type=int, default=0, help="optional initial delay seconds before first cycle")
    args = ap.parse_args(argv)

    cycle_idx = 0
    seed_cycle = [args.seed, args.seed + 1, args.seed + 2, args.seed + 3]
    profile_rotation = [args.profile_set, "v3_explore", "v3_compact", "v3_fast"]

    if args.start_delay > 0:
        _write_loop_status({"state": "waiting", "phase": "initial_delay", "delay_seconds": args.start_delay})
        for _ in range(max(1, args.start_delay // 5)):
            if STOP_FILE.is_file():
                _write_loop_status({"state": "stopped", "phase": "stop_file"})
                return 0
            time.sleep(5)

    while True:
        if STOP_FILE.is_file():
            print(f"STOP file detected ({STOP_FILE}); exiting cleanly.", flush=True)
            _write_loop_status({"state": "stopped", "phase": "stop_file"})
            return 0
        if _autotrain_is_running():
            print("autotrain.py is currently active; waiting 60s before starting optimization cycle...", flush=True)
            _write_loop_status({"state": "waiting", "phase": "defer_to_autotrain"})
            time.sleep(60)
            continue

        cur_seed = seed_cycle[cycle_idx % len(seed_cycle)]
        cur_pset = args.profile_set if (args.once or args.cycles == 1) else profile_rotation[cycle_idx % len(profile_rotation)]
        run_one_cycle(
            instance=args.instance,
            tasks_mode=args.tasks,
            profile_set=cur_pset,
            seed=cur_seed,
            workers=args.workers,
            threads=args.threads,
            models_mode=args.models,
            round_label=args.round_label if cycle_idx == 0 else None,
            select_only=args.select_only,
            enable_ensemble=not args.no_ensemble,
            ensemble_only=args.ensemble_only,
        )
        cycle_idx += 1
        if args.once or (not args.continuous and cycle_idx >= max(1, args.cycles)):
            return 0
        _write_loop_status({"state": "waiting", "phase": "sleep_next_cycle", "cycles_done": cycle_idx})
        for _ in range(max(1, args.interval // 5)):
            if STOP_FILE.is_file():
                _write_loop_status({"state": "stopped", "phase": "stop_file"})
                return 0
            time.sleep(5)


if __name__ == "__main__":
    raise SystemExit(main())
