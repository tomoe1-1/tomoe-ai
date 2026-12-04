"""Causal, timed action sequences for isolated liquid-policy experiments.

This module is numpy-only. It deliberately leaves the existing Pair schema
and production featurizer unchanged. File-qualified episode IDs prevent two
devices starting the same task at the same time from sharing model memory.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import math
import re

import numpy as np

from .episodes import Episode, segment
from .pairs import Pair, extract_pairs
from .parse import parse_file
from .schema import Click, Swipe
from .training import ROLES, encode_labels


@dataclass(frozen=True)
class TimeConfig:
    min_delta_s: float = 0.01
    max_delta_s: float = 60.0
    first_delta_s: float = 1.0
    reset_gap_s: float = 300.0
    scale_s: float = 1.0

    def __post_init__(self):
        values = (self.min_delta_s, self.max_delta_s, self.first_delta_s,
                  self.reset_gap_s, self.scale_s)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("time settings must be finite and positive")
        if not (self.min_delta_s <= self.first_delta_s <= self.max_delta_s
                <= self.reset_gap_s):
            raise ValueError("require min_delta <= first_delta <= max_delta <= reset_gap")

    def interval(self, previous: float | None, current: float):
        """Return (clipped seconds, reset), using no future information."""
        if not math.isfinite(current):
            raise ValueError("timestamp must be finite")
        if previous is None:
            return self.first_delta_s, True
        gap = current - previous
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("timestamps must be nondecreasing")
        if gap > self.reset_gap_s:
            return self.first_delta_s, True
        return min(self.max_delta_s, max(self.min_delta_s, gap)), False


@dataclass
class ActionSequence:
    key: str
    source: str
    task: str
    start: datetime
    end: datetime | None
    outcome: str
    pairs: list[Pair]
    timestamps: list[datetime]

    @property
    def day(self):
        return self.start.date().isoformat()

    @property
    def device(self):
        match = re.search(r"_(tomoe\d+|chess)\.txt$", self.source)
        return match[1] if match else self.source

    @property
    def span_days(self):
        times = [self.start, *self.timestamps]
        if self.end is not None:
            times.append(self.end)
        return {ts.date().isoformat() for ts in times}


@dataclass
class EncodedSequence:
    sequence: ActionSequence
    features: np.ndarray
    labels: np.ndarray
    deltas: np.ndarray
    resets: np.ndarray


def sequence_from_episode(ep: Episode, source: str) -> ActionSequence:
    pairs = extract_pairs(ep)
    timestamps = [ev.ts for ev in ep.events if isinstance(ev, (Click, Swipe))]
    if not pairs or len(pairs) != len(timestamps):
        raise ValueError("episode has no usable timed actions")
    if timestamps[0] < ep.start or any(
            b < a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("episode action timestamps run backwards")
    key = f"{source}|{ep.task}|{ep.start.isoformat()}"
    return ActionSequence(
        key, source, ep.task, ep.start, ep.end, ep.outcome,
        [replace(p, episode=key) for p in pairs], timestamps)


def load_sequences(paths, tasks, outcomes=("success",)):
    """Keep failed/open episodes in the audit, never as implicit experts."""
    tasks, outcomes = set(tasks), set(outcomes)
    sequences, seen_keys, sources = [], set(), set()
    counts, excluded = Counter(), Counter()
    invalid = []
    for path in sorted({Path(p).resolve() for p in paths}):
        if path.name in sources:
            raise ValueError(f"ambiguous duplicate log basename: {path.name}")
        sources.add(path.name)
        for ep in segment(parse_file(path)):
            if ep.task not in tasks:
                continue
            counts[ep.outcome] += 1
            if ep.outcome not in outcomes:
                excluded[ep.outcome] += 1
                continue
            try:
                seq = sequence_from_episode(ep, path.name)
            except ValueError as exc:
                excluded["invalid_or_empty_sequence"] += 1
                if len(invalid) < 20:
                    invalid.append({"source": path.name, "start": ep.start.isoformat(),
                                    "reason": str(exc)})
                continue
            if seq.key in seen_keys:
                raise ValueError(f"duplicate episode identity: {seq.key}")
            seen_keys.add(seq.key)
            sequences.append(seq)
    sequences.sort(key=lambda s: (s.start, s.source, s.task))
    return sequences, {
        "tasks": sorted(tasks), "allowed_outcomes": sorted(outcomes),
        "outcomes": dict(counts), "excluded": dict(excluded),
        "invalid_examples": invalid, "usable_sequences": len(sequences),
        "usable_steps": sum(len(s.pairs) for s in sequences),
    }


def auto_days(sequences, min_test_steps=200, min_test_episodes=5):
    days = sorted({s.day for s in sequences})
    if len(days) < 3:
        raise ValueError(f"need >=3 usable successful task days, got {days}")
    total_steps = sum(len(s.pairs) for s in sequences)
    total_eps = len(sequences)
    # On sparse tasks where min_test_steps would swallow >40% of the history
    # and starve training down to 1 day, cap the test window target to ~25%
    # (floor 35 steps) while preserving strict chronological train < val < test.
    if total_steps < min_test_steps * 2.5:
        eff_test_steps = min(min_test_steps, max(35, int(round(total_steps * 0.25))))
        eff_test_eps = min(min_test_episodes, max(2, int(round(total_eps * 0.25))))
        min_test_start = max(2, int(len(days) * 0.60)) if len(days) >= 5 else 2
    else:
        eff_test_steps = min_test_steps
        eff_test_eps = min_test_episodes
        min_test_start = max(2, int(len(days) * 0.60)) if len(days) >= 6 else 2

    start = len(days) - 1
    while start > min_test_start:
        test = [s for s in sequences if s.day in days[start:]]
        if (len(test) >= eff_test_eps
                and sum(len(s.pairs) for s in test) >= eff_test_steps):
            break
        start -= 1

    # Give multi-week tasks a representative validation window (up to ~18% of
    # days until >=60 val steps and >=3 episodes) so early stopping and
    # temperature calibration do not collapse on a single tiny episode.
    val_start = start - 1
    if len(days) >= 7:
        min_val_start = max(1, int(len(days) * 0.55))
        max_val_days = max(1, int(round(len(days) * 0.18)))
        min_val_start = max(min_val_start, start - max_val_days)
        while val_start > min_val_start:
            val_seqs = [s for s in sequences if s.day in days[val_start:start]]
            if len(val_seqs) >= 3 and sum(len(s.pairs) for s in val_seqs) >= 60:
                break
            val_start -= 1
    return days[val_start:start], days[start:]


def split_sequences(sequences, val_days, test_days):
    """Strict train < val < test; exclude cross-boundary whole episodes."""
    val_days, test_days = set(val_days), set(test_days)
    if not val_days or not test_days or val_days & test_days:
        raise ValueError("validation/test days must be nonempty and disjoint")
    for day in val_days | test_days:
        if datetime.strptime(day, "%Y-%m-%d").date().isoformat() != day:
            raise ValueError(f"invalid ISO day: {day}")
    first_val = min(val_days)
    if max(val_days) >= min(test_days):
        raise ValueError("all validation days must precede all test days")
    roles = {r: [] for r in ROLES}
    excluded, keys = [], set()
    for seq in sequences:
        if seq.key in keys:
            raise ValueError(f"duplicate episode identity: {seq.key}")
        keys.add(seq.key)
        role = ("train" if seq.day < first_val else
                "val" if seq.day in val_days else
                "test" if seq.day in test_days else None)
        allowed = (all(day < first_val for day in seq.span_days) if role == "train"
                   else seq.span_days <= val_days if role == "val"
                   else seq.span_days <= test_days if role == "test" else False)
        if not allowed:
            excluded.append(seq.key)
        else:
            roles[role].append(seq)
    if any(not roles[r] for r in ROLES):
        raise ValueError(f"empty chronological split: "
                         f"{ {r: len(roles[r]) for r in ROLES} }")
    return roles, {
        "days": {r: sorted({s.day for s in roles[r]}) for r in ROLES},
        "episodes": {r: [s.key for s in roles[r]] for r in ROLES},
        "episode_counts": {r: len(roles[r]) for r in ROLES},
        "steps": {r: sum(len(s.pairs) for s in roles[r]) for r in ROLES},
        "excluded_boundary_or_unselected": excluded,
    }


def flatten(sequences):
    return [p for seq in sequences for p in seq.pairs]


def encode_sequences(sequences, featurizer, time_config):
    encoded = []
    for seq in sequences:
        deltas, resets = [], []
        previous = None
        for ts in seq.timestamps:
            current = ts.timestamp()
            delta, reset = time_config.interval(previous, current)
            deltas.append(delta)
            resets.append(reset)
            previous = current
        features = featurizer.matrix(seq.pairs)
        if not np.isfinite(features).all():
            raise ValueError(f"non-finite features: {seq.key}")
        encoded.append(EncodedSequence(
            seq, features, encode_labels(seq.pairs, featurizer),
            np.asarray(deltas, dtype=np.float32),
            np.asarray(resets, dtype=np.bool_)))
    return encoded


def time_statistics(sequences, config):
    gaps = np.array([(b - a).total_seconds() for s in sequences
                     for a, b in zip(s.timestamps, s.timestamps[1:])], dtype=float)
    return {
        "intervals": int(len(gaps)),
        "median_s": float(np.median(gaps)) if len(gaps) else None,
        "p95_s": float(np.percentile(gaps, 95)) if len(gaps) else None,
        "max_s": float(gaps.max()) if len(gaps) else None,
        "clipped_short": int((gaps < config.min_delta_s).sum()),
        "clipped_long": int(((gaps > config.max_delta_s)
                             & (gaps <= config.reset_gap_s)).sum()),
        "memory_resets": int((gaps > config.reset_gap_s).sum()),
    }
