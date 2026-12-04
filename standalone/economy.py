"""Explicit interest estimates and a conservative refresh reserve prior.

This adapter does not change a learned policy or select another action.  The
existing six-action v12 model has no save/hold action.  Protecting its refresh
proposal is therefore reported as an external prior, not a learned decision.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


GUARD_SOURCE = "economy_prior_v1"
MODES = ("protect_refresh", "observe")


def _amount(value):
    """Return an observed whole gold amount, preserving unknown as None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value) or value < 0 or int(value) != value:
            return None
    except (ValueError, OverflowError):
        return None
    return int(value)


@dataclass(frozen=True)
class EconomyPolicy:
    interest_cap_gold: int
    interest_per_10_gold: int
    corpus_sha256: str
    corpus_path: str
    mode: str = "protect_refresh"

    def __post_init__(self):
        # This version deliberately implements only the rule reviewed for the
        # current game. A changed rule must be reviewed, never guessed.
        if type(self.interest_cap_gold) is not int or self.interest_cap_gold != 50:
            raise ValueError("economy_prior_v1 requires interest_cap_gold=50")
        if type(self.interest_per_10_gold) is not int or self.interest_per_10_gold != 1:
            raise ValueError("economy_prior_v1 requires interest_per_10_gold=1")
        if self.mode not in MODES:
            raise ValueError("unknown economy mode")

    @classmethod
    def from_path(cls, corpus_path, mode="protect_refresh"):
        """Freeze the reviewed rule and its original bytes for this session."""
        path = Path(corpus_path)
        source = path.read_bytes()
        corpus = json.loads(source.decode("utf-8"))
        if not isinstance(corpus, dict) or not isinstance(corpus.get("rules"), dict):
            raise ValueError("corpus has no economy rules object")
        rules = corpus["rules"]
        return cls(rules.get("interest_cap_gold"), rules.get("interest_per_10_gold"),
                   hashlib.sha256(source).hexdigest(), str(path.resolve()), mode)

    def _snapshot(self, observation, decision):
        gold = _amount(observation.get("gold"))
        target = decision.get("target")
        cost = _amount(target.get("expected_cost")) if isinstance(target, dict) else None
        affordable = None if gold is None or cost is None else cost <= gold
        gold_after = gold - cost if affordable is True else None

        def interest(amount):
            if amount is None:
                return None
            return min(amount, self.interest_cap_gold) // 10 * self.interest_per_10_gold

        before_interest, after_interest = interest(gold), interest(gold_after)
        missing = []
        if gold is None:
            missing.append("observation.gold")
        if cost is None:
            missing.append("decision.target.expected_cost")
        return {
            "estimate_source": "corpus_interest_rule",
            "income_confirmed": False,
            "mode": self.mode,
            "corpus_sha256": self.corpus_sha256,
            "corpus_path": self.corpus_path,
            "interest_cap_gold": self.interest_cap_gold,
            "interest_per_10_gold": self.interest_per_10_gold,
            "gold": gold,
            "expected_cost": cost,
            "cost_source": "decision.target.expected_cost" if cost is not None else None,
            "affordable": affordable,
            "gold_after": gold_after,
            "interest_estimate": before_interest,
            "interest_after_estimate": after_interest,
            "interest_loss_estimate": (before_interest - after_interest
                                       if before_interest is not None and after_interest is not None else None),
            "surplus_above_cap": max(gold - self.interest_cap_gold, 0) if gold is not None else None,
            "reserve_after_satisfied": (gold_after >= self.interest_cap_gold
                                        if gold_after is not None else None),
            "missing": missing,
            "guard_applied": False,
            "guard_result": "observe" if self.mode == "observe" else "not_refresh",
        }

    def apply(self, observation, decision):
        """Annotate a deep copy, vetoing only a paid refresh below the reserve.

        Buy/level_up retain the model proposal, including its original raw
        confidence and probabilities. There are no inferred HP, final-round,
        emergency, or lineup exceptions. A free refresh is never invented:
        only an already proposed action with an explicit observed zero cost
        can retain that action, and still needs the caller's normal guards.
        """
        if not isinstance(observation, dict) or not isinstance(decision, dict):
            raise TypeError("observation and decision must be dictionaries")
        output = copy.deepcopy(decision)
        snapshot = self._snapshot(observation, output)
        output["economy"] = snapshot
        output["guard_source"] = GUARD_SOURCE
        if self.mode == "observe" or output.get("action") != "refresh":
            return output
        if snapshot["missing"]:
            reason = "economy_unknown_gold_or_cost"
        elif snapshot["affordable"] is not True:
            reason = "economy_unaffordable_refresh"
        elif snapshot["expected_cost"] == 0:
            snapshot["guard_result"] = "explicit_zero_cost_no_veto"
            return output
        elif snapshot["reserve_after_satisfied"] is True:
            snapshot["guard_result"] = "reserve_preserved"
            return output
        else:
            reason = "saving_for_interest_reserve"
        output.setdefault("model_reason", output.get("reason"))
        output["action"] = "abstain"
        output["reason"] = reason
        snapshot.update(guard_applied=True, guard_result=reason)
        return output
