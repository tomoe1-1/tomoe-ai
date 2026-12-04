"""Lightweight Neural Policy + Value Small Model for 百鬼棋局 (Zero-Dependency NumPy Inference).

Trained on PyTorch CUDA via `chess_pro/train_policy.py` using:
  1) Winner-Weighted Distillation + Advantage-Weighted Regression (AWR) over 10-lineup
     8-player S4 lobby trajectories (3x weight on 1st-place winners!)
  2) Real tomoe1 live match events from `data/chess_pro/events.jsonl` & `games.jsonl`
     (5x weight on verified real 1st-place games!)

Exports compact float32 weights to `F:\\tomoe-ai\\models\\chess_pro\\chess_policy_v1.npz`
with 3 dedicated neural heads (<0.15ms total inference latency in `.playvenv`):
  - `econ_net`  (22 -> 64 -> 32 -> 3): probabilities for [stop, level_up, refresh]
  - `buy_net`   (18 -> 48 -> 24 -> 1): buy probability / continuous priority score
  - `value_net` (16 -> 48 -> 24 -> 1): predicted P(1st Place) from live board+economy state
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

POLICY_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "chess_pro" / "chess_policy_v1.npz"
ECON_ACTIONS: tuple[str, str, str] = ("stop", "level_up", "refresh")


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + float(np.exp(-x)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - float(np.max(logits))
    e = np.exp(z)
    return e / max(1e-9, float(np.sum(e)))


def extract_econ_features(brain) -> np.ndarray:
    """22-dim normalized feature vector describing full economy, streak, interest & board state."""
    r = float(brain.round_no)
    g = float(brain.gold)
    cap = float(max(10, brain.max_interest_gold)) if not brain.no_interest_realm else 50.0
    lv = float(brain.level)
    target_lv = float(brain.target_level_for_round())
    exp_cost = float(brain.exp_click_cost)
    exp_needed = max(0.0, float(brain.exp_max - brain.exp_cur))
    clicks_to_lv = float((int(exp_needed) + 3) // 4) if exp_needed > 0 else 1.0
    gold_to_lv = clicks_to_lv * exp_cost
    cur_int = float(brain.interest_for_gold(brain.gold))
    drop_exp = 1.0 if brain.interest_for_gold(max(0, brain.gold - int(exp_cost))) < cur_int else 0.0
    drop_roll = 1.0 if brain.interest_for_gold(max(0, brain.gold - 2)) < cur_int else 0.0
    summary = brain.board_strength_summary()
    near = brain.near_upgrade_units()
    has_near2 = 1.0 if any(s == 2 for _, s in near) else 0.0
    has_near3 = 1.0 if any(s == 3 for _, s in near) else 0.0
    is_reroll = 1.0 if brain.playbook.archetype in ("reroll6", "reroll7") else 0.0

    return np.array(
        [
            min(1.2, r / 30.0),
            min(1.5, g / 80.0),
            max(-1.0, min(1.0, (g - cap) / 30.0)),
            cur_int / 8.0,
            drop_exp,
            drop_roll,
            lv / 9.0,
            max(-0.5, min(1.0, (target_lv - lv) / 4.0)),
            min(1.5, gold_to_lv / 40.0),
            float(brain.exp_cur) / max(1.0, float(brain.exp_max)),
            float(brain.hp) / 100.0,
            float(brain.alive_players) / 8.0,
            max(-1.0, min(1.0, float(brain.streak) / 6.0)),
            float(summary["n_units"]) / 9.0,
            float(summary["n_2star"]) / 8.0,
            float(summary["n_3star"]) / 4.0,
            float(summary["primary_bond_count"]) / 8.0,
            has_near2,
            has_near3,
            min(1.0, float(brain.refreshes_this_round) / 12.0),
            1.0 if brain.no_interest_realm else 0.0,
            is_reroll,
        ],
        dtype=np.float32,
    )


def extract_buy_features(brain, card, hand_size: int = 0) -> np.ndarray:
    """18-dim normalized feature vector describing a shop card in current lineup/economy context."""
    from chess_pro.catalog import UNIT_BY_ROMAJI

    rom = card.romaji
    price = float(card.price)
    g = float(brain.gold)
    cur_int = brain.interest_for_gold(brain.gold)
    after_int = brain.interest_for_gold(max(0, brain.gold - int(card.price)))
    int_drop = 1.0 if after_int < cur_int else 0.0
    copies = float(brain.copies_owned(rom)) if rom else 0.0
    plan = brain.playbook.unit_map.get(rom) if rom else None
    u = UNIT_BY_ROMAJI.get(rom) if rom else None
    on_board = 1.0 if (rom and any(bu.romaji == rom for bu in brain.board.values())) else 0.0
    is_primary = 1.0 if (u is not None and brain.playbook.primary_bond in u.bonds) else 0.0
    syn_gain = brain.synergy_breakpoint_gain(u.bonds) if (u is not None and on_board == 0.0) else 0.0
    is_flex = 1.0 if (rom and rom in brain.playbook.flex_cap_units and brain.level >= 8) else 0.0
    is_worker = 1.0 if (rom and rom in brain.playbook.early_workers) else 0.0

    return np.array(
        [
            price / 5.0,
            min(1.5, g / 60.0),
            min(1.5, max(0.0, g - price) / 60.0),
            int_drop,
            min(1.2, copies / 9.0),
            1.0 if copies == 2 else 0.0,
            1.0 if copies == 8 else 0.0,
            1.0 if copies >= 9 else 0.0,
            1.0 if plan is not None else 0.0,
            (float(plan.priority) / 3.0) if plan is not None else 1.0,
            1.0 if (plan is not None and plan.chase_3star) else 0.0,
            on_board,
            is_primary,
            min(1.5, syn_gain / 200.0),
            is_flex,
            is_worker,
            min(1.2, float(brain.round_no) / 30.0),
            min(1.2, float(hand_size) / 10.0),
        ],
        dtype=np.float32,
    )


def extract_value_features(brain) -> np.ndarray:
    """16-dim normalized state vector for P(1st Place) neural value critic."""
    s = brain.board_strength_summary()
    total_souls = sum(len(u.souls) for u in brain.board.values())
    return np.array(
        [
            min(1.2, float(brain.round_no) / 30.0),
            float(brain.level) / 9.0,
            float(brain.hp) / 100.0,
            min(1.5, float(brain.gold) / 60.0),
            float(brain.alive_players) / 8.0,
            max(-1.0, min(1.0, float(brain.streak) / 6.0)),
            float(s["n_units"]) / 9.0,
            float(s["n_2star"]) / 8.0,
            float(s["n_3star"]) / 4.0,
            float(s["n_core"]) / 9.0,
            float(s["primary_bond_count"]) / 8.0,
            min(1.5, float(total_souls) / 10.0),
            1.0 if brain.no_interest_realm else 0.0,
            float(brain.max_interest_gold) / 80.0,
            float(len(brain.near_upgrade_units())) / 5.0,
            1.0 if brain.playbook.archetype in ("reroll6", "reroll7") else 0.0,
        ],
        dtype=np.float32,
    )


class ChessProPolicyValueNet:
    """Zero-dependency NumPy neural inference engine for 百鬼棋局 policy + value heads."""

    def __init__(self, path: Path = POLICY_MODEL_PATH) -> None:
        self.path = Path(path)
        self.loaded = False
        self.meta: dict = {}
        self.w: dict[str, np.ndarray] = {}
        self.reload()

    def reload(self) -> bool:
        self.loaded = False
        if not self.path.is_file():
            return False
        try:
            data = np.load(self.path, allow_pickle=False)
            required = (
                "econ_mean", "econ_std", "econ_W1", "econ_b1", "econ_W2", "econ_b2", "econ_W3", "econ_b3",
                "buy_mean", "buy_std", "buy_W1", "buy_b1", "buy_W2", "buy_b2", "buy_W3", "buy_b3",
                "val_mean", "val_std", "val_W1", "val_b1", "val_W2", "val_b2", "val_W3", "val_b3",
            )
            if not all(k in data for k in required):
                return False
            self.w = {k: data[k].astype(np.float32) for k in required}
            if "version" in data:
                self.meta["version"] = str(data["version"].item())
            self.loaded = True
            return True
        except Exception:
            self.loaded = False
            return False

    def _mlp3(self, x: np.ndarray, prefix: str) -> np.ndarray:
        xn = (x.astype(np.float32) - self.w[f"{prefix}_mean"]) / self.w[f"{prefix}_std"]
        h1 = _relu(xn @ self.w[f"{prefix}_W1"] + self.w[f"{prefix}_b1"])
        h2 = _relu(h1 @ self.w[f"{prefix}_W2"] + self.w[f"{prefix}_b2"])
        return h2 @ self.w[f"{prefix}_W3"] + self.w[f"{prefix}_b3"]

    def predict_economy_probs(self, econ_feat: np.ndarray) -> dict[str, float]:
        """Return {'stop': p0, 'level_up': p1, 'refresh': p2}."""
        if not self.loaded:
            return {"stop": 1.0, "level_up": 0.0, "refresh": 0.0}
        probs = _softmax(self._mlp3(econ_feat, "econ"))
        return {ECON_ACTIONS[i]: float(probs[i]) for i in range(3)}

    def predict_buy_prob(self, buy_feat: np.ndarray) -> float:
        """Return neural probability [0, 1] that buying this shop card increases 1st-place equity."""
        if not self.loaded:
            return 0.5
        logit = float(self._mlp3(buy_feat, "buy").reshape(-1)[0])
        return _sigmoid(logit)

    def predict_win_prob(self, val_feat: np.ndarray) -> float:
        """Return neural P(1st Place) in [0, 1]."""
        if not self.loaded:
            return 0.5
        logit = float(self._mlp3(val_feat, "val").reshape(-1)[0])
        return _sigmoid(logit)
