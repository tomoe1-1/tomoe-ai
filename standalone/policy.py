"""Read a pinned Chess model and select a visible, legal action candidate.

The model chooses an action family. It has no per-card or per-unit head:
purchase target adapters are disclosed separately from the learned family.
This module performs no device I/O, OAS imports, model updates or heuristic
replacement of a model prediction.
"""
from __future__ import annotations

import copy
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from trace.chess_features import ACTIONS, feature_names, vectorize


VISION_CONFIDENCE = 0.90
WIDTH, HEIGHT = 1280, 720


def _number(value, *, minimum=None, maximum=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    if integer and int(value) != value:
        return None
    if minimum is not None and value < minimum:
        return None
    if maximum is not None and value > maximum:
        return None
    return int(value) if integer else float(value)


def _point(value):
    if not isinstance(value, dict):
        return None
    x = _number(value.get("x"), minimum=0, maximum=WIDTH - 1, integer=True)
    y = _number(value.get("y"), minimum=0, maximum=HEIGHT - 1, integer=True)
    return None if x is None or y is None else {"x": x, "y": y}


def _recognized_name(value):
    return isinstance(value, str) and value.strip() not in (
        "", "unknown", "未识别", "空/未识别", "None")


def event_from_observation(observation):
    """Adapt independent perception to the *existing* trained feature schema.

    Optional board/hand identities should be supplied by perception. Absent
    values remain None here; the legacy vectorizer's missing-value encoding is
    retained for model compatibility and disclosed in missing_features.
    """
    obs = observation
    phase = obs.get("phase")
    mode = {"prep": "备", "battle": "战", "hyakki": "鬼"}.get(phase)
    board = copy.deepcopy(obs.get("board")) if isinstance(obs.get("board"), dict) else {}
    hand = copy.deepcopy(obs.get("hand")) if isinstance(obs.get("hand"), dict) else {}
    flags = copy.deepcopy(obs.get("flags")) if isinstance(obs.get("flags"), dict) else {}
    flags["shop_assumed_open"] = obs.get("shop_open")
    if not isinstance(hand, dict):
        hand = {}
    hand.setdefault("shikigami", None)
    hand.setdefault("souls", None)
    hand.setdefault("unknown", None)
    supplied_shop = obs.get("shop")
    if isinstance(supplied_shop, dict):
        shop = copy.deepcopy(supplied_shop)
    else:
        slots = obs.get("shop_slots")
        slots = slots if isinstance(slots, list) else []
        # Prices summarize recognized offered cards. target_hits remains unknown:
        # independent perception has not learned the former rule's lineup filter.
        prices = [p for slot in slots if isinstance(slot, dict)
                  if (p := _number(slot.get("price"), minimum=1, integer=True)) is not None
                  and _recognized_name(slot.get("name"))]
        shop = {"filled": len(prices) if obs.get("shop_open") is True else None,
                "target_hits": None,
                "min_price": min(prices) if prices else None,
                "max_price": max(prices) if prices else None,
                "avg_price": sum(prices) / len(prices) if prices else None}
    event = {
        "observation": {
            "round_no": obs.get("round"), "mode": mode,
            "level": obs.get("level"), "gold": obs.get("gold"),
            "remaining_seconds": obs.get("remaining"),
            "in_game": obs.get("page") == "game",
            "grigri_visible": obs.get("grigri_visible"),
        },
        "phase": {"prep": "await_preparation", "battle": "await_battle",
                  "hyakki": "await_battle_end"}.get(phase, "other"),
        "board": board, "hand": hand, "flags": flags,
        "shop": shop, "lineup": obs.get("lineup"),
    }
    missing = []
    for group, names in (("board", ("lineup", "deployed_positions")),
                         ("hand", ("shikigami", "souls", "unknown")),
                         ("flags", ("economy_pending", "formation_pending")),
                         ("shop", ("filled", "target_hits", "max_price", "min_price", "avg_price"))):
        for name in names:
            if event[group].get(name) is None:
                missing.append(f"{group}.{name}")
    if not event["lineup"]:
        missing.append("lineup")
    return event, missing


class IndependentPolicy:
    """A fixed model version for one independent episode.

    ``first_slot`` is a declared location adapter, not a learned card ranking.
    ``unique`` abstains on multiple targets. ``knowledge`` ranks only verified
    members of the explicitly selected knowledge-based lineup.
    """

    def __init__(self, model_dir, version=None, min_confidence=0.85,
                 target_mode="first_slot"):
        self.model_dir = Path(model_dir)
        if version is None:
            pointer = json.loads((self.model_dir / "current.json").read_text(encoding="utf-8"))
            version = pointer.get("version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("model version must be a positive integer")
        minimum = _number(min_confidence, minimum=0.0, maximum=1.0)
        if minimum is None:
            raise ValueError("min_confidence must be finite and between 0 and 1")
        if target_mode not in ("first_slot", "unique", "knowledge"):
            raise ValueError("unknown target_mode")
        self.model_version = version
        self.min_confidence = minimum
        self.target_mode = target_mode
        model_path = self.model_dir / f"model_v{version}.npz"
        meta_path = self.model_dir / f"model_v{version}.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("policy", {}).get("enabled") is not True:
            raise ValueError("model policy head is disabled")
        self.lineups = self.meta.get("lineups")
        if not isinstance(self.lineups, list) or not all(isinstance(x, str) for x in self.lineups):
            raise ValueError("model metadata has no valid lineup feature schema")
        self.feature_names = feature_names(self.lineups)
        dimension = len(self.feature_names)
        model_bytes = model_path.read_bytes()
        with np.load(BytesIO(model_bytes), allow_pickle=False) as arrays:
            self.W = np.array(arrays["W"], dtype=np.float64, copy=True)
            self.b = np.array(arrays["b"], dtype=np.float64, copy=True)
            self.mean = np.array(arrays["mean"], dtype=np.float64, copy=True)
            self.std = np.array(arrays["std"], dtype=np.float64, copy=True)
        if (self.W.shape != (len(ACTIONS), dimension) or self.b.shape != (len(ACTIONS),)
                or self.mean.shape != (dimension,) or self.std.shape != (dimension,)):
            raise ValueError("model arrays do not match the trained feature schema")
        if any(not np.isfinite(a).all() for a in (self.W, self.b, self.mean, self.std)):
            raise ValueError("model arrays contain non-finite values")
        if (self.std <= 0).any():
            raise ValueError("model normalization scale must be positive")
        self.model_sha256 = hashlib.sha256(model_bytes).hexdigest()

    def _abstain(self, reason, **fields):
        return {"action": "abstain", "confidence": 0.0,
                "model_version": self.model_version, "model_sha256": self.model_sha256,
                "model_source": "trained_policy", "reason": reason, **fields}

    def _buy_candidates(self, obs):
        if obs.get("shop_open") is not True:
            return []
        gold = _number(obs.get("gold"), minimum=0, integer=True)
        if gold is None:
            return []
        result = []
        slots = obs.get("shop_slots")
        for slot in slots if isinstance(slots, list) else []:
            if not isinstance(slot, dict) or not _recognized_name(slot.get("name")):
                continue
            index = _number(slot.get("index"), minimum=1, maximum=5, integer=True)
            price = _number(slot.get("price"), minimum=1, integer=True)
            score = _number(slot.get("score"), minimum=VISION_CONFIDENCE, maximum=1)
            point = _point(slot)
            if index is None or price is None or score is None or point is None or price > gold:
                continue
            if slot.get("legal") is False or slot.get("enabled") is False:
                continue
            result.append({"candidate_id": f"buy:{index}", "index": index,
                           "name": slot["name"], "expected_cost": price,
                           "score": score, **point})
        # Duplicated slot identities are ambiguous perception, never a tie-break.
        indices = [c["index"] for c in result]
        if len(indices) != len(set(indices)):
            return []
        return sorted(result, key=lambda candidate: candidate["index"])

    def _explicit_candidates(self, family, obs):
        candidates = []
        source = obs.get("legal_candidates")
        for candidate in source if isinstance(source, list) else []:
            if not isinstance(candidate, dict) or candidate.get("family", candidate.get("action")) != family:
                continue
            if candidate.get("legal") is not True:
                continue
            if _number(candidate.get("score"), minimum=VISION_CONFIDENCE, maximum=1) is None:
                continue
            clean = copy.deepcopy(candidate)
            if family in ("deploy", "equip_soul"):
                start, end = _point(candidate.get("start")), _point(candidate.get("end"))
                if (start is None or end is None or not candidate.get("source_id")
                        or not candidate.get("target_id") or start == end):
                    continue
                clean.update(start=start, end=end)
            elif _point(candidate) is None:
                continue
            if family in ("level_up", "refresh", "bean"):
                cost = _number(candidate.get("expected_cost", candidate.get("cost")), minimum=0, integer=True)
                gold = _number(obs.get("gold"), minimum=0, integer=True)
                if cost is None or gold is None or cost > gold:
                    continue
                clean["expected_cost"] = cost
            candidates.append(clean)
        if not candidates and family in ("level_up", "refresh", "bean"):
            buttons = obs.get("buttons")
            button = buttons.get(family) if isinstance(buttons, dict) else None
            if isinstance(button, dict) and button.get("legal") is True:
                # A recognized button is insufficient without its recognized cost.
                return self._explicit_candidates(family, {**obs, "buttons": {},
                    "legal_candidates": [{"family": family, **button}]})
        return candidates

    def decide(self, observation):
        if not isinstance(observation, dict):
            return self._abstain("invalid_observation")
        if observation.get("page") != "game":
            return self._abstain("not_in_game")
        if observation.get("phase") != "prep":
            return self._abstain("not_preparation")
        if (observation.get("modal") not in (None, False, "none")
                or observation.get("blocked") not in (None, False, "none")):
            return self._abstain("blocking_modal")
        required = (("round", 1, 99), ("level", 1, 20), ("gold", 0, 9999))
        for field, low, high in required:
            if _number(observation.get(field), minimum=low, maximum=high, integer=True) is None:
                return self._abstain(f"unknown_{field}")
        if _number(observation.get("remaining"), minimum=4, maximum=600) is None:
            return self._abstain("insufficient_or_unknown_time")
        event, missing = event_from_observation(observation)
        try:
            row = np.asarray(vectorize(event, self.lineups), dtype=np.float64)
            if row.shape != self.mean.shape or not np.isfinite(row).all():
                return self._abstain("invalid_feature_vector", missing_features=missing)
            logits = ((row - self.mean) / self.std) @ self.W.T + self.b
            if not np.isfinite(logits).all():
                return self._abstain("invalid_model_logits", missing_features=missing)
            probs = np.exp(logits - logits.max())
            probs = probs / probs.sum()
        except (TypeError, ValueError, OverflowError) as exc:
            return self._abstain("invalid_feature_vector", detail=str(exc), missing_features=missing)
        index = int(np.argmax(probs))
        family, confidence = ACTIONS[index], float(probs[index])
        fields = {"confidence": confidence, "model_action": family,
                  "probabilities": {name: float(probs[i]) for i, name in enumerate(ACTIONS)},
                  "missing_features": missing}
        if confidence < self.min_confidence:
            return self._abstain("low_confidence", **fields)
        candidates = self._buy_candidates(observation) if family == "buy" else self._explicit_candidates(family, observation)
        if not candidates:
            return self._abstain("no_verified_legal_candidate", **fields)
        target_selection = "lowest_slot_index" if family == "buy" else "unique_legal_candidate"
        target_source = "legal_candidate_adapter"
        strategy = observation.get("strategy")
        if family == "buy" and self.target_mode == "knowledge":
            if (not isinstance(strategy, dict) or strategy.get("source") != "knowledge_prior"
                    or strategy.get("lineup_key") != observation.get("lineup")
                    or observation.get("lineup") not in self.lineups):
                return self._abstain("no_verified_lineup_plan", **fields)
            cores, members = strategy.get("core_names"), strategy.get("member_names")
            if (not isinstance(cores, list) or not isinstance(members, list)
                    or not all(isinstance(n, str) and n for n in cores + members)):
                return self._abstain("invalid_lineup_plan", **fields)
            # This ranks only the target of an already selected buy action.
            # The model's top-1 family and its original probability stay intact.
            slots = {s.get("index"): s for s in observation.get("shop_slots", [])
                     if isinstance(s, dict)}
            for candidate in candidates:
                slot = slots[candidate["index"]]
                candidate["canonical_name"] = slot.get("canonical_name")
            candidates = [c for c in candidates if c.get("canonical_name") in set(cores + members)]
            if not candidates:
                return self._abstain("no_lineup_purchase_target", **fields)
            candidates.sort(key=lambda c: (c["canonical_name"] not in cores,
                                           c["expected_cost"], c["index"]))
            target_selection = "knowledge_core_then_member_then_price"
            target_source = "knowledge_prior"
        if self.target_mode == "unique" and len(candidates) != 1:
            return self._abstain("ambiguous_target", **fields)
        if family != "buy" and len(candidates) != 1:
            # No model head ranks multiple drag targets or duplicate buttons.
            return self._abstain("ambiguous_target", **fields)
        target = candidates[0]
        return {"action": family, "model_version": self.model_version,
                "model_sha256": self.model_sha256, "model_source": "trained_policy",
                "target": target, "target_source": target_source,
                "target_selection": target_selection,
                "lineup_plan": copy.deepcopy(strategy) if isinstance(strategy, dict) else None,
                "reason": "model_selected_legal_family", **fields}
