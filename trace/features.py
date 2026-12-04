"""Feature extraction: Pair -> dense vector (one-hot block + numeric block).

Layout: [task | page | context(task,page) | nav_goal | prev_target |
         battle_bucket | numerics]

`context` lets the linear model represent task x page interactions (the B1
baseline keys on exactly this pair); without it, a softmax can only add a
task effect and a page effect. `nav_goal` carries the last announced
navigation destination, which is a plan (PageSwitch line) and is therefore
kept separate from the last confirmed current page.

The Featurizer bundles the vocabs, the costume-alias map and the set of
numeric features to drop, so a trained model is self-contained: the same
object that built the training matrix drives inference.

RUNTIME_DROP lists numeric features the live runner cannot populate
(page/prev_target/steps/last_changed ARE available at runtime; OCR and
chip readings are not without running the task's own probes). Training
the runtime model with these zeroed keeps train/inference conditions
identical.
"""
from __future__ import annotations

import numpy as np

NUMERIC_FEATURES = [
    "steps_in_page", "is_changed_true", "is_changed_false",
    "ocr_value", "has_ocr", "ocr_miss_in_page", "episode_step",
    "chip_round", "has_chip", "battle_count", "area_mask",
]

# battle_count is a STEP function of the area-rotation policy (attack area N
# for ~3 battles, then move on). A linear feature cannot express steps, so
# the count is also encoded as a bucket one-hot.
BATTLE_BUCKET_MAX = 12


def battle_bucket(p) -> str:
    return f"b{min(p.battle_count, BATTLE_BUCKET_MAX)}"

RUNTIME_DROP = ("ocr_value", "has_ocr", "ocr_miss_in_page",
                "chip_round", "has_chip")
# Categorical blocks the live runner cannot populate from its own state.
RUNTIME_DROP_CATS = ("nav_goal",)


class Vocab:
    """String -> index map with reserved specials at the front."""

    def __init__(self, name: str, specials=("__none__",)):
        self.name = name
        self.values = list(specials)
        self.index = {v: i for i, v in enumerate(self.values)}

    def add(self, v: str) -> None:
        if v not in self.index:
            self.index[v] = len(self.values)
            self.values.append(v)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, v) -> int:
        return self.index.get(v, 0)  # unknown -> first special

    def to_list(self) -> list:
        return list(self.values)

    @classmethod
    def from_list(cls, name: str, values: list) -> "Vocab":
        v = cls(name)
        v.values = list(values)
        v.index = {x: i for i, x in enumerate(v.values)}
        return v


def _num(s) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


PROVEN_COSTUME_ALIASES = {
    "MAIN17_PET_HOUSE_17": "PET_HOUSE_NATIVE_ENTRY",
}


def resolve_alias(name, known: set):
    """Merge proven costume aliases only.

    ``MAIN17_X_17`` and ``PAGE_X`` are the same button under different
    costumes — merge proven courtyard navigation aliases unconditionally so
    costume switches between training and test days do not create OOV labels.
    Numbered slots (area_1..area_8, shikigami_1..5, WQ_GOTO_1..4, ...) are
    DISTINCT targets and are never merged.
    """
    if not name:
        return name
    if name in PROVEN_COSTUME_ALIASES:
        return PROVEN_COSTUME_ALIASES[name]
    if name.startswith("MAIN17_MAIN_GOTO_") and name.endswith("_17"):
        return "PAGE_" + name[len("MAIN17_"):-3]
    if name.startswith("MAIN17_") and name.endswith("_17"):
        cand = "PAGE_" + name[len("MAIN17_"):-3]
        if cand in known:
            return cand
    return name


def numeric_block(p) -> np.ndarray:
    return np.array([
        min(p.steps_in_page, 20) / 20.0,
        1.0 if p.last_changed is True else 0.0,
        1.0 if p.last_changed is False else 0.0,
        _num(p.last_ocr) / 100.0,
        1.0 if p.last_ocr else 0.0,
        min(p.ocr_miss_in_page, 10) / 10.0,
        min(p.episode_step, 100) / 100.0,
        min(p.last_chip_round, 20) / 20.0,
        1.0 if p.last_chip_round else 0.0,
        min(p.battle_count, 30) / 30.0,
        min(p.area_mask, 255) / 255.0,
    ], dtype=np.float32)


class Featurizer:
    def __init__(self, vocabs: dict, alias_map: dict = None, drop=()):
        self.vocabs = vocabs
        self.alias_map = dict(alias_map or {})
        self.drop = set(drop)

    # ---- naming ----
    def resolve(self, name):
        return self.alias_map.get(name, name)

    def label(self, p) -> str:
        return f"{p.action_kind}:{self.resolve(p.action_target)}"

    # ---- geometry ----
    @property
    def dim(self) -> int:
        v = self.vocabs
        return (len(v["task"]) + len(v["page"]) + self._cat_len("context")
                + self._cat_len("nav_goal") + len(v["prev_target"])
                + len(v["battle_bucket"]) + len(NUMERIC_FEATURES))

    def _cat_len(self, name: str) -> int:
        v = self.vocabs.get(name)
        return len(v) if v is not None else 0

    def _offsets(self):
        v = self.vocabs
        t, g = len(v["task"]), len(v["page"])
        ctx, nav = self._cat_len("context"), self._cat_len("nav_goal")
        pv, bb = len(v["prev_target"]), len(v["battle_bucket"])
        return (t, g, ctx, nav, pv, bb,
                t + g + ctx + nav + pv + bb)

    @staticmethod
    def context_key(p) -> str:
        return f"{p.task}|{p.page if p.page is not None else '__none__'}"

    def vector(self, p) -> np.ndarray:
        v = self.vocabs
        x = np.zeros(self.dim, dtype=np.float32)
        t, g, ctx, nav, pv, bb, off = self._offsets()
        x[v["task"][p.task]] = 1.0
        x[t + v["page"][p.page if p.page is not None else "__none__"]] = 1.0
        if ctx:
            x[t + g + v["context"][self.context_key(p)]] = 1.0
        if nav and "nav_goal" not in self.drop:
            goal = getattr(p, "nav_goal", None) or "__none__"
            x[t + g + ctx + v["nav_goal"][goal]] = 1.0
        prev = p.prev_target if p.prev_target is not None else "__none__"
        x[t + g + ctx + nav + v["prev_target"][self.resolve(prev)]] = 1.0
        x[t + g + ctx + nav + pv + v["battle_bucket"][battle_bucket(p)]] = 1.0
        nb = numeric_block(p)
        if self.drop:
            for i, f in enumerate(NUMERIC_FEATURES):
                if f in self.drop:
                    nb[i] = 0.0
        x[off:off + len(NUMERIC_FEATURES)] = nb
        return x

    def matrix(self, pairs) -> np.ndarray:
        return np.stack([self.vector(p) for p in pairs])

    # ---- persistence ----
    def to_dict(self) -> dict:
        return {"vocabs": {k: v.to_list() for k, v in self.vocabs.items()},
                "alias_map": self.alias_map,
                "drop": sorted(self.drop)}

    @classmethod
    def from_dict(cls, d: dict) -> "Featurizer":
        vocabs = {k: Vocab.from_list(k, v) for k, v in d["vocabs"].items()}
        return cls(vocabs, d.get("alias_map"), d.get("drop", ()))


def build_featurizer(pairs, drop=()) -> Featurizer:
    """Build vocabs + alias map from TRAINING pairs only."""
    vocabs = {"task": Vocab("task"), "page": Vocab("page"),
              "context": Vocab("context"), "nav_goal": Vocab("nav_goal"),
              "prev_target": Vocab("prev_target"), "label": Vocab("label"),
              "battle_bucket": Vocab("battle_bucket")}
    for b in range(BATTLE_BUCKET_MAX + 1):
        vocabs["battle_bucket"].add(f"b{b}")
    known = {p.action_target for p in pairs if p.action_target}
    alias_map = {}
    for name in known:
        r = resolve_alias(name, known)
        if r != name:
            alias_map[name] = r
        elif name.startswith("PAGE_MAIN_GOTO_"):
            alias_map[f"MAIN17_{name[len('PAGE_'):]}_17"] = name
    for src_alias, dst_alias in PROVEN_COSTUME_ALIASES.items():
        if src_alias in known or dst_alias in known:
            alias_map[src_alias] = dst_alias
    fz = Featurizer(vocabs, alias_map, drop)
    for p in pairs:
        vocabs["task"].add(p.task)
        vocabs["page"].add(p.page if p.page is not None else "__none__")
        vocabs["context"].add(fz.context_key(p))
        vocabs["nav_goal"].add(getattr(p, "nav_goal", None) or "__none__")
        prev = p.prev_target if p.prev_target is not None else "__none__"
        vocabs["prev_target"].add(fz.resolve(prev))
        vocabs["label"].add(fz.label(p))
    return fz
