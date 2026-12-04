"""Train a board-aware Chess brain from OAS tactical traces (read-only).

Four-step reinforcement-learning loop, matching the documented design:

  1. READ THE BOARD  - a value head predicting top-4 probability from the traced
     position. Trains from every traced event joined with its game result.
  2. CHOOSE          - a policy head predicting which action family the expert
     takes next (buy / refresh / level_up / deploy / equip_soul / bean).
     Trains from *confirmed* tactical transitions only (see step 3).
  3. CONFIRM RESULTS - every tactical action is paired with the
     ``tactical_result`` event carrying ``took_effect`` (did the board change?).
     Unconfirmed actions are weak labels at best; confirmed ones are the real
     signal. Built by trace.chess_dataset.
  4. TRAIN & PROMOTE - a candidate is trained to a versioned directory, then
     compared head-to-head against the currently serving model on a held-out
     split. It is promoted (atomic replace + pointer update) ONLY when it is not
     worse on value Brier, overall policy recall, and -- critically -- the
     historically broken ``refresh`` class. A degenerate candidate (single
     outcome class) is never promoted. The previous version is retained for
     rollback.

Data comes from F:\\tomoe-ai\\data\\live\\*.jsonl written by
module/tomoe_trace.py inside OAS. This tool never touches OAS or the game.

Usage:
  python tools/chess_brain.py                      # train candidate + gate
  python tools/chess_brain.py --no-save            # report only, never promote
  python tools/chess_brain.py --data-dir <dir>
  python tools/chess_brain.py --rollback           # restore previous version
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trace.chess_features import (ACTIONS, action_of, canonical_lineups,
                                collect_lineups, feature_names, outcome_of,
                                vectorize)
from trace.training import accuracy, train_softmax
from trace.chess_dataset import _load_raw, build_dataset, split_by_game

DATA_DIR = ROOT / "data" / "live"
OUT_DIR = ROOT / "models" / "chess_brain"
CANDIDATE_DIR = OUT_DIR / "candidates"
CURRENT_PTR = OUT_DIR / "current.json"
MIN_ACTION_SAMPLES = 50

# Hard promotion gates (test split only): a candidate must cover at least
# this fraction of the action classes on its held-out test split, and its
# value head must clear this accuracy, or it is never promoted. These stop
# under-trained / degenerate-in-disguise models from climbing into the
# serving slot even when Brier happens to improve.
POLICY_TEST_MIN_COVERAGE = 0.6
VALUE_TEST_MIN_ACCURACY = 0.55


# --- data (value head: all events, rank-weighted) -------------------------

def load_games(data_dir: Path) -> list:
    """Use the same bounded game identities for value and policy labels."""
    return _load_raw(data_dir)


# --- models --------------------------------------------------------------

def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (X - mean) / std, mean, std


def train_logistic(X, y, w, l2=2.0, epochs=400, lr=0.5):
    """L2-regularised logistic regression (numpy GD)."""
    W = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    n = max(len(y), 1)
    for _ in range(epochs):
        z = X @ W + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        err = (p - y) * w
        gW = X.T @ err / (w.sum() or 1.0) + l2 * W / n
        gb = err.sum() / (w.sum() or 1.0)
        W -= lr * gW
        b -= lr * gb
    return W, b


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# --- evaluation ----------------------------------------------------------

def evaluate_value(Xte, yte, vW, vb):
    if not len(yte):
        return {"accuracy": None, "brier": None, "mean_pred_win": None,
                "mean_pred_loss": None}
    p = sigmoid(Xte @ vW + vb)
    pred = (p >= 0.5).astype(int)
    win = yte == 1
    loss = yte == 0
    return {
        "accuracy": float((pred == yte).mean()),
        "brier": float(((p - yte) ** 2).mean()),
        "mean_pred_win": float(p[win].mean()) if win.any() else None,
        "mean_pred_loss": float(p[loss].mean()) if loss.any() else None,
    }


def evaluate_policy(Xte, yte, W, b):
    if not len(yte):
        return {"top1": None, "per_class": {}}
    pred = (Xte @ W.T + b).argmax(axis=1)
    per_class = {}
    for c in range(W.shape[0]):
        sel = yte == c
        if sel.sum():
            per_class[ACTIONS[c]] = round(float((pred[sel] == c).mean()), 4)
    macro = float(np.mean(list(per_class.values()))) if per_class else None
    return {"top1": accuracy(Xte, yte, W, b), "per_class": per_class,
            "macro": macro}


def evaluate_value_head(Xte, yte, vW, vb):
    return evaluate_value(Xte, yte, vW, vb)


# --- policy dataset from confirmed transitions ---------------------------

def policy_rows_from(dataset: dict, min_samples: int = MIN_ACTION_SAMPLES):
    """Pick the policy training set.

    Prefer *confirmed* actions (took_effect True) -- these are the verified
    transitions the RL loop learns from. If there are too few confirmed rows
    yet, fall back to all tactical rows but down-weight the unconfirmed ones.
    Returns (rows_for_training, info_dict).
    """
    rows = dataset["rows"]
    confirmed = [r for r in rows if r["took_effect"] is True]
    if len(confirmed) >= min_samples:
        return confirmed, {
            "source": "confirmed", "n": len(confirmed),
            "confirmed_total": int(sum(1 for r in rows if r["took_effect"] is True)),
            "unconfirmed_total": int(sum(1 for r in rows if r["took_effect"] is not True)),
        }
    # Not enough verified yet: use everything, unconfirmed weighted down.
    return rows, {
        "source": "all_fallback", "n": len(rows),
        "confirmed_total": int(sum(1 for r in rows if r["took_effect"] is True)),
        "unconfirmed_total": int(sum(1 for r in rows if r["took_effect"] is not True)),
    }


def row_weight(row, source: str) -> float:
    base = 1.0 + 0.6 * row["reward"]
    if source == "all_fallback" and row["took_effect"] is not True:
        return 0.3 * base
    return base


# --- promotion gate ------------------------------------------------------

def current_model():
    """Return (version, path, meta) of the serving model, or None."""
    if not CURRENT_PTR.exists():
        return None
    try:
        ptr = json.loads(CURRENT_PTR.read_text(encoding="utf-8"))
        version = ptr.get("version")
        path = OUT_DIR / f"model_v{version}.npz"
        if not path.exists():
            return None
        meta = json.loads((OUT_DIR / f"model_v{version}.json").read_text(encoding="utf-8"))
        return version, path, meta
    except Exception:
        return None


def load_model_arrays(path: Path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def evaluate_incumbent(arr, value_rows, value_labels,
                       policy_rows=None, policy_labels=None):
    """Evaluate raw held-out rows with the serving model's own scaler.

    Missing, non-finite or dimensionally incompatible metadata raises into
    the existing fail-closed promotion path; a candidate scaler is never a
    substitute for the incumbent's preprocessing.
    """
    mean = np.asarray(arr["mean"], dtype=np.float64)
    std = np.asarray(arr["std"], dtype=np.float64)
    value_weights = np.asarray(arr["vW"], dtype=np.float64)
    value_bias = np.asarray(arr["vb"], dtype=np.float64)
    if (value_weights.ndim != 1 or value_bias.size != 1 or
            not np.isfinite(value_weights).all() or not np.isfinite(value_bias).all()):
        raise ValueError("invalid incumbent value weights")
    dim = value_weights.shape[0]
    if (mean.shape != (dim,) or std.shape != (dim,) or
            not np.isfinite(mean).all() or not np.isfinite(std).all() or
            (std <= 0).any()):
        raise ValueError("invalid incumbent scaler")
    Xv = (np.asarray(value_rows, dtype=np.float64) - mean) / std
    if Xv.ndim != 2 or Xv.shape[1] != dim or not np.isfinite(Xv).all():
        raise ValueError("invalid incumbent value inputs")
    value = evaluate_value(Xv, value_labels, value_weights, float(value_bias.reshape(-1)[0]))
    if any(v is not None and not np.isfinite(v) for v in value.values()):
        raise ValueError("non-finite incumbent value metrics")
    policy = None
    if policy_rows is not None and len(policy_rows):
        weights = np.asarray(arr["W"], dtype=np.float64)
        bias = np.asarray(arr["b"], dtype=np.float64)
        if (weights.shape != (len(ACTIONS), dim) or bias.shape != (len(ACTIONS),) or
                not np.isfinite(weights).all() or not np.isfinite(bias).all()):
            raise ValueError("invalid incumbent policy weights")
        Xa = (np.asarray(policy_rows, dtype=np.float64) - mean) / std
        if Xa.ndim != 2 or Xa.shape[1] != dim or not np.isfinite(Xa).all():
            raise ValueError("invalid incumbent policy inputs")
        policy = evaluate_policy(Xa, policy_labels, weights, bias)
        for key in ('top1', 'macro'):
            if policy.get(key) is not None and not np.isfinite(policy[key]):
                raise ValueError("non-finite incumbent policy metrics")
    return value, policy


def should_promote(cand_v, cur_v, cand_p, cur_p, degenerate,
                   no_incumbent=False, unevaluable=False) -> tuple:
    """(promote: bool, reason: str).

    ``no_incumbent`` -- there is genuinely nothing serving (or the incumbent
    comes from a different feature space, making this candidate a new
    baseline). ``unevaluable`` -- an incumbent exists but could not be
    evaluated; that is NEVER proof the candidate is better, so retain.
    """
    if degenerate:
        return False, "degenerate_single_class"
    # Hard gates on the candidate's held-out test split, applied before any
    # head-to-head comparison: a candidate that cannot even cover enough
    # action classes on test, or whose value head fails accuracy on test, is
    # not allowed to keep climbing -- Brier gains alone are not sufficient.
    if cand_v is not None and cand_v.get("accuracy") is not None:
        if cand_v["accuracy"] < VALUE_TEST_MIN_ACCURACY:
            return False, "value_accuracy_too_low"
    if cand_p is not None and cand_p.get("per_class"):
        coverage = len(cand_p["per_class"]) / len(ACTIONS)
        if coverage < POLICY_TEST_MIN_COVERAGE:
            return False, "test_class_coverage_too_low"
    if unevaluable:
        # Fail-safe: never promote merely because the incumbent's evaluation
        # raised (that would bypass the gate on any eval error).
        return False, "incumbent_unevaluable"
    if no_incumbent:
        return True, "no_incumbent"
    if cur_v is None:
        return False, "incumbent_incomplete"
    # Value head must not regress (small tolerance for noise).
    if cand_v["brier"] is None or cur_v["brier"] is None:
        return False, "value_unevaluable"
    if cand_v["brier"] > cur_v["brier"] * 1.05 + 0.01:
        return False, "value_regressed"
    if (cur_p is None or cand_p is None or cand_p["top1"] is None
            or cur_p["top1"] is None):
        # No comparable policy head on both sides: decide on value alone.
        return True, "ok_value_only"
    # Policy overall must not regress.
    if cand_p["top1"] < cur_p["top1"] - 0.03:
        return False, "policy_regressed"
    # refresh -- the historically broken class -- must not regress badly.
    cr = cand_p["per_class"].get("refresh", 0.0)
    ur = cur_p["per_class"].get("refresh", 0.0)
    if cr < ur - 0.08:
        return False, "refresh_regressed"
    return True, "ok"


def save_candidate(version, W, b, vW, vb, mean, std, meta):
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    cand_dir = CANDIDATE_DIR / f"run_{int(time.time())}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cand_dir / f"model_v{version}.npz",
             W=W.astype(np.float32), b=b.astype(np.float32),
             vW=vW.astype(np.float32), vb=np.float64(vb),
             mean=mean.astype(np.float32), std=std.astype(np.float32))
    (cand_dir / f"model_v{version}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return cand_dir


def promote(version, cand_dir, incumbent_version, decision_reason):
    # Atomically move the candidate into the serving slot and update pointer.
    src_npz = cand_dir / f"model_v{version}.npz"
    src_json = cand_dir / f"model_v{version}.json"
    dst_npz = OUT_DIR / f"model_v{version}.npz"
    dst_json = OUT_DIR / f"model_v{version}.json"
    shutil.copyfile(src_npz, dst_npz)
    shutil.copyfile(src_json, dst_json)
    ptr = {
        "version": version,
        "prev_version": incumbent_version,
        "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "decision": decision_reason,
    }
    tmp = OUT_DIR / "current.json.tmp"
    tmp.write_text(json.dumps(ptr, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CURRENT_PTR)
    return ptr


def rollback():
    if not CURRENT_PTR.exists():
        return {"status": "empty", "reason": "no current pointer"}
    ptr = json.loads(CURRENT_PTR.read_text(encoding="utf-8"))
    prev = ptr.get("prev_version")
    if prev is None:
        return {"status": "blocked", "reason": "no previous version to roll back to"}
    prev_npz = OUT_DIR / f"model_v{prev}.npz"
    if not prev_npz.exists():
        return {"status": "blocked", "reason": f"previous model v{prev} missing"}
    new_ptr = {
        "version": prev,
        "prev_version": ptr.get("version"),
        "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "decision": "rollback",
    }
    tmp = OUT_DIR / "current.json.tmp"
    tmp.write_text(json.dumps(new_ptr, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CURRENT_PTR)
    return {"status": "rolled_back", "version": prev}


# --- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--version", type=int, default=None,
                    help="force a version number (default: incumbent+1)")
    ap.add_argument("--no-save", action="store_true",
                    help="report only; never promote")
    ap.add_argument("--rollback", action="store_true",
                    help="restore the previous serving version")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--no-knowledge", dest="with_knowledge", action="store_false",
                    default=True,
                    help="do not blend web-knowledge synthetic samples into "
                         "policy training (ablation)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.rollback:
        res = rollback()
        print(json.dumps(res, ensure_ascii=False))
        return

    games = load_games(Path(args.data_dir))
    n_events = sum(len(g["events"]) for g in games)
    print(f"finished games: {len(games)}  traced events: {n_events}")
    if not games:
        print("no finished games yet - nothing to train")
        return

    train_games, test_games = split_by_game(games, args.test_frac)
    if not train_games or not test_games:
        print("need at least two bounded finished games for held-out evaluation")
        return
    train_game_ids = {g["game_id"] for g in train_games}
    test_game_ids = {g["game_id"] for g in test_games}

    # Canonical (corpus-derived) lineup keys keep the feature dimension stable
    # across retrains; a data-derived list silently grows whenever a new
    # lineup key appears and makes every older model unevaluable.
    lineups = canonical_lineups()
    names = feature_names(lineups)
    print(f"lineups: {lineups}  feature_dim={len(names)}")
    data_lineups = collect_lineups(games)
    unknown = [l for l in data_lineups if l not in lineups]
    if unknown:
        print(f"WARNING: unseen lineup keys in data (no feature column): "
              f"{unknown}")

    # ---- value head: every event joined with game result
    rows_v, y_v, w_v, game_ids_v = [], [], [], []
    for game in games:
        rank = game["rank"]
        outcome = outcome_of(rank)
        if outcome is None:
            continue
        weight = 1.0 + 0.6 * outcome
        win = 1.0 if rank <= 4 else 0.0
        for event in game["events"]:
            row = vectorize(event, lineups)
            rows_v.append(row)
            y_v.append(win)
            w_v.append(weight)
            game_ids_v.append(game["game_id"])
    Xv = np.asarray(rows_v, dtype=np.float64)
    yv = np.asarray(y_v, dtype=np.float64)
    wv = np.asarray(w_v, dtype=np.float64)
    win_rate = float(yv.mean()) if len(yv) else 0.0
    degenerate = not (0.2 <= win_rate <= 0.8)
    print(f"value samples: {len(yv)} "
          f"(win={int(yv.sum())} loss={int((1 - yv).sum())}, "
          f"win_rate={win_rate:.2f}"
          + (" DEGENERATE - single-class games" if degenerate else "") + ")")

    # ---- policy head: confirmed transitions
    # Reuse the same loaded games: live traces may grow during training.
    dataset = build_dataset(Path(args.data_dir), games=games)
    prows, pinfo = policy_rows_from(dataset)
    print(f"policy data source: {pinfo['source']}  n={pinfo['n']} "
          f"(confirmed={pinfo['confirmed_total']}, "
          f"unconfirmed={pinfo['unconfirmed_total']})")
    if prows:
        rows_a = [np.asarray(r["state"], dtype=np.float64) for r in prows]
        ya = np.asarray([r["action"] for r in prows], dtype=np.int64)
        wa = np.asarray([row_weight(r, pinfo["source"]) for r in prows],
                        dtype=np.float64)
        Xa = np.asarray(rows_a, dtype=np.float64)
    else:
        Xa = ya = wa = None
        print("policy: no tactical rows yet")

    # Both heads share one whole-game boundary; no action from a held-out
    # game may contribute policy training or the fitted value scaler.
    train_mask_v = np.asarray([gid in train_game_ids for gid in game_ids_v])
    Xtr_v_s, mean, std = standardize(Xv[train_mask_v])
    Xv_s = (Xv - mean) / std
    Xte_v_s = Xv_s[~train_mask_v]
    Xte_v = Xv[~train_mask_v]
    yte_v = yv[~train_mask_v]

    vW, vb = train_logistic(Xtr_v_s, yv[train_mask_v], wv[train_mask_v])
    v_tr = evaluate_value(Xtr_v_s, yv[train_mask_v], vW, vb)
    v_te = evaluate_value(Xte_v_s, yte_v, vW, vb)
    if degenerate:
        v_te = dict(v_te, degenerate=True)
        v_tr = dict(v_tr, degenerate=True)
        print("value head DEGENERATE: every finished game shares one outcome")
    else:
        print(f"value  train brier={v_tr['brier']:.3f} acc={v_tr['accuracy']:.3f} | "
              f"test brier={v_te['brier'] if v_te['brier'] is not None else 'n/a'} "
              f"acc={v_te['accuracy'] if v_te['accuracy'] is not None else 'n/a'}")

    # Policy uses the exact same held-out games as the value head.
    a_te = None
    synth_n = 0
    tr_rows, te_rows = split_by_game(prows, args.test_frac,
                                     test_game_ids=test_game_ids)
    Xte_a = yte_a = None
    if (Xa is not None and len(ya) >= MIN_ACTION_SAMPLES and
            tr_rows and te_rows):
        Xtr_a = np.asarray([np.asarray(r["state"], float) for r in tr_rows])
        ytr_a = np.asarray([r["action"] for r in tr_rows], np.int64)
        wtr_a = np.asarray([row_weight(r, pinfo["source"]) for r in tr_rows], float)
        # Blend web-knowledge synthetic samples into TRAIN ONLY (low weight).
        # They bootstrap sparse classes (refresh/level_up) the live RL loop
        # rarely confirms, without touching the held-out evaluation.
        if args.with_knowledge:
            try:
                from tools.chess_knowledge import gen_synthetic_policy_samples
                sX, sY, sW = gen_synthetic_policy_samples(lineups)
                if sX is not None and len(sX):
                    Xtr_a = np.concatenate([Xtr_a, sX])
                    ytr_a = np.concatenate([ytr_a, sY])
                    wtr_a = np.concatenate([wtr_a, sW])
                    synth_n = int(len(sX))
            except Exception:
                synth_n = 0
        Xtr_a_s = (Xtr_a - mean) / std
        n_classes = len(ACTIONS)
        W, b = train_softmax(Xtr_a_s, ytr_a, n_classes, epochs=300, lr=0.2,
                             l2=1e-3, seed=0, sample_weight=wtr_a)
        Xa_s = (Xa - mean) / std
        Xte_a = np.asarray([np.asarray(r["state"], float) for r in te_rows])
        Xte_a_s = (Xte_a - mean) / std
        yte_a = np.asarray([r["action"] for r in te_rows], np.int64)
        a_tr = evaluate_policy(Xtr_a_s, ytr_a, W, b)
        a_te = evaluate_policy(Xte_a_s, yte_a, W, b)
        kstr = f" +synth={synth_n}" if synth_n else ""
        print(f"action train top1={a_tr['top1']:.3f} macro={a_tr['macro']} | "
              f"test top1={a_te['top1'] if a_te['top1'] is not None else 'n/a'} "
              f"macro={a_te['macro']}{kstr}")
        if a_te["per_class"]:
            print(f"action test per-class recall: {a_te['per_class']}")
    else:
        print("action head skipped: need enough tactical samples in both game splits")
        W = np.zeros((len(ACTIONS), len(names)))
        b = np.zeros(len(ACTIONS))
        a_tr = None

    # ---- promotion gate
    incumbent = current_model()
    inc_version = incumbent[0] if incumbent else None
    cand_metrics = {
        "value_test": v_te, "value_train": v_tr,
        "policy_test": a_te, "policy_train": a_tr,
        "degenerate": degenerate, "policy_source": pinfo["source"],
        "policy_n": pinfo["n"],
        "lineups": lineups,
        "class_coverage": ((len(a_te["per_class"]) / len(ACTIONS))
                           if a_te and a_te.get("per_class") else None),
        "policy": {"enabled": a_tr is not None},
        "split": {"protocol": "bounded_games_v1",
                  "train_game_ids": sorted(train_game_ids),
                  "test_game_ids": sorted(test_game_ids)},
    }
    if args.no_save:
        print("(--no-save: candidate not promoted)")
        cand_dir = save_candidate((inc_version or 0) + 1, W, b, vW, vb,
                                  mean, std, cand_metrics)
        print(f"candidate saved for inspection: {cand_dir}")
        return

    version = args.version or ((inc_version or 0) + 1)
    cand_dir = save_candidate(version, W, b, vW, vb, mean, std, cand_metrics)

    # compare against incumbent on the same test rows
    cur_v_te = cur_p_te = None
    incumbent_unevaluable = False
    feature_space_changed = False
    if incumbent is not None:
        try:
            arr = load_model_arrays(incumbent[1])
            inc_dim = int(np.asarray(arr["vW"]).shape[0])
            if inc_dim != len(names):
                # The incumbent was trained under a different feature spec
                # (e.g. a data-derived lineup list that has since grown). It
                # is not comparable, so this candidate is a NEW BASELINE --
                # stated explicitly rather than silently bypassing the gate.
                feature_space_changed = True
                print(f"incumbent v{inc_version} trained on a different "
                      f"feature space ({inc_dim} vs {len(names)} dims); "
                      f"candidate becomes the new baseline")
            else:
                cur_v_te, cur_p_te = evaluate_incumbent(
                    arr, Xte_v, yte_v, Xte_a, yte_a)
        except Exception as exc:
            # Fail-safe: an incumbent we cannot evaluate is NOT evidence the
            # candidate is better. Retain (the error is logged above).
            incumbent_unevaluable = True
            cur_v_te = cur_p_te = None
            print(f"incumbent eval failed: {exc}")

    promote_flag, reason = should_promote(
        v_te, cur_v_te, a_te, cur_p_te, degenerate,
        no_incumbent=(incumbent is None or feature_space_changed),
        unevaluable=incumbent_unevaluable)
    if promote_flag:
        ptr = promote(version, cand_dir, inc_version, reason)
        print(f"PROMOTED -> v{version} (prev v{inc_version}); reason={reason}")
        print(f"  serving: {OUT_DIR / f'model_v{version}.npz'}")
    else:
        print(f"RETAINED v{inc_version} (candidate v{version} not promoted: "
              f"{reason})")
        print(f"  candidate kept for inspection: {cand_dir}")
        # keep current pointer unchanged, but backfill lineage metadata
        # (lineups/policy) into the serving model so the advisor can load it
        # even on a model trained before these keys existed.
        if inc_version is not None:
            try:
                inc_json = OUT_DIR / f"model_v{inc_version}.json"
                if inc_json.exists():
                    inc_meta = json.loads(inc_json.read_text(encoding="utf-8"))
                    inc_meta["lineups"] = lineups
                    inc_meta["policy"] = {"enabled": a_tr is not None}
                    inc_json.write_text(
                        json.dumps(inc_meta, ensure_ascii=False, indent=1),
                        encoding="utf-8")
                    print(f"  backfilled metadata into serving v{inc_version}")
            except Exception as exc:
                print(f"  metadata backfill skipped: {exc}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
