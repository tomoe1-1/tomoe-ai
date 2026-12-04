"""Action-label semantics shared by training, gating and execution.

Some label strings are different names for the same runtime behaviour:
- every ``*_RANDOM_CLICK`` is executed as a random tap;
- ``*SETTLEMENT_CONTINUE``, ``*SETTLEMENT_RESULT_CONTINUE`` and
  ``SECRET_RANK_CONTINUE`` all mean "dismiss the battle-result screen". The
  exact spelling depends on which detector fired (OCR prompt, win marker,
  Secret rank layout), i.e. on screen content the policy model cannot see.
  Runtime delegates the mechanism to a handler, so training and evaluation
  use one canonical label.

For *training* the canonical label is what the model learns and what the
runtime executes. Handler-type actions stay in scope: the model can decide
"dismiss the result" without choosing the detector.
"""
from __future__ import annotations

import numpy as np

RESULT_DISMISS = frozenset({
    "SECRET_RANK_CONTINUE",
    "SETTLEMENT_CONTINUE",
    "SETTLEMENT_RESULT_CONTINUE",
})
RESULT_DISMISS_CANON = "SETTLEMENT_RESULT_CONTINUE"
RANDOM_TAP_CANON = "RANDOM_CLICK"


def canonical_target(label):
    """Map a logged click target onto the behaviour the runtime executes."""
    if label is None:
        return None
    if "RANDOM_CLICK" in label:
        return RANDOM_TAP_CANON
    if label in RESULT_DISMISS:
        return RESULT_DISMISS_CANON
    return label


def exec_equiv(label):
    """Canonical runtime-behaviour group name for a label."""
    if label is None:
        return None
    if "RANDOM_CLICK" in label:
        return "EXEC:RANDOM_TAP"
    if label in RESULT_DISMISS:
        return "EXEC:SETTLEMENT"
    return label


def _bare(label):
    return label.split(":", 1)[-1] if label else label


def build_canon_map(label_values):
    """Map behaviour-equivalent labels onto one representative in the vocab."""
    canon = {}
    groups = [
        [l for l in label_values if "RANDOM_CLICK" in l],
        [l for l in label_values if _bare(l) in RESULT_DISMISS],
    ]
    for group in groups:
        if len(group) > 1:
            rep = group[0]
            for lab in group:
                canon[lab] = rep
    return canon


def canonical_index_map(fz):
    """(label index -> canonical label index) or None when no merges exist."""
    values = fz.vocabs["label"].values
    canon = build_canon_map(values)
    if not canon:
        return None
    index = {lab: i for i, lab in enumerate(values)}
    return {i: index[canon[lab]] for i, lab in enumerate(values) if lab in canon}


def merge_probs(probs, fz):
    """Sum probabilities of behaviour-equivalent labels."""
    cmap = canonical_index_map(fz)
    if cmap is None:
        return probs
    out = probs.copy()
    for src, dst in cmap.items():
        if src != dst:
            out[:, dst] += probs[:, src]
            out[:, src] = 0.0
    return out


def merge_labels(y, fz):
    """Canonicalise integer label indices (-1 stays -1)."""
    cmap = canonical_index_map(fz)
    if cmap is None:
        return y
    return np.array([cmap.get(int(i), int(i)) for i in y], dtype=y.dtype)
