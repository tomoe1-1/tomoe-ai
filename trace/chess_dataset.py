"""Confirmed Chess transitions for the RL training loop.

This is the bridge between the raw trace stream (``F:\\tomoe-ai\\data\\live``)
and the chess brain trainer. It implements the *third and fourth* steps of the
learning loop:

  3. CONFIRM RESULTS - every ``tactical_*`` action is paired with the
     ``tactical_result`` event that ``module/tomoe_trace.py`` emits ~0.4s
     later, carrying ``took_effect`` (did the board actually change?). A
     (state, action) pair without a confirmation is an *unverified* transition.
  4. TRAIN FROM FEEDBACK - each confirmed transition is joined with the game's
     final rank to produce a reward, so good games teach more than bad ones
     (rank 1 -> 1.0 reward, rank 8 -> 0.125) and only *verified* actions
     become strong policy labels.

The module is pure numpy/python and never touches OAS or the device.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import hashlib

import numpy as np

from .chess_features import (ACTIONS, action_of, canonical_lineups,
                            collect_lineups, feature_names, outcome_of,
                            vectorize)

KIND_TO_ACTION = {
    'buy': 'buy', 'buy_ok': 'buy', 'refresh': 'refresh',
    'level_up': 'level_up', 'deploy': 'deploy', 'deploy_one': 'deploy',
    'equip_soul': 'equip_soul', 'equip_emblem': 'equip_soul',
    'bean': 'bean', 'grigri': 'bean',
}


# --- raw loading ---------------------------------------------------------

def _load_raw(data_dir: Path) -> list:
    """Load bounded games without treating a worker's counter as an identity.

    A worker can restart Chess with the same run_id and game number. Each
    game_start therefore opens a new segment. Its source location makes the
    derived ID stable when more trace lines are appended, even if old traces
    contain identical timestamps. Events without a start or an explicit
    game_id are quarantined: their final rank cannot safely label an earlier
    segment merely because the reusable counter matches.
    """
    active = {}
    finished = []
    for path in sorted(Path(data_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    continue
                if not isinstance(event, dict) or event.get("task") != "Chess":
                    continue
                key = (event.get("run_id"), event.get("pid"))
                kind = event.get("event")
                explicit_id = event.get("game_id")
                if not isinstance(explicit_id, str) or not explicit_id:
                    explicit_id = None
                game = active.get(key)
                if kind == "game_start":
                    anchor = [key, event.get("game"), explicit_id,
                              event.get("ts"), path.name, line_number]
                    game = {"events": [], "rank": None,
                            "lineup": event.get("lineup"),
                            "start_ts": event.get("ts"),
                            "counter": event.get("game"),
                            "trace_game_id": explicit_id,
                            "game_id": "chess-" + hashlib.sha256(
                                json.dumps(anchor, ensure_ascii=False).encode("utf-8")
                            ).hexdigest()[:24]}
                    active[key] = game
                elif game is not None and (
                        event.get("game") != game["counter"] or
                        explicit_id != game["trace_game_id"]):
                    # A missing boundary cannot donate the old game's rank.
                    active.pop(key, None)
                    game = None
                if game is None:
                    if explicit_id is None or kind == "game_end":
                        continue
                    anchor = [key, explicit_id, event.get("ts"),
                              path.name, line_number]
                    game = {"events": [], "rank": None,
                            "lineup": event.get("lineup"),
                            "start_ts": event.get("ts"),
                            "counter": event.get("game"),
                            "trace_game_id": explicit_id,
                            "game_id": "chess-id-" + hashlib.sha256(
                                json.dumps(anchor, ensure_ascii=False).encode("utf-8")
                            ).hexdigest()[:24]}
                    active[key] = game
                game["events"].append(event)
                if kind == "game_end":
                    active.pop(key, None)
                    if (type(event.get("rank")) is int and
                            outcome_of(event["rank"]) is not None):
                        game["rank"] = event["rank"]
                        finished.append(game)
    finished.sort(key=lambda g: (g["start_ts"] or "", g["game_id"]))
    return finished


# --- pairing -------------------------------------------------------------

def _shop_changed(before_slots, after_slots) -> bool:
    """True when the shop contents differ between two shop snapshots.

    A refresh replaces the five shop slots. The gold drop of a refresh is
    easily masked (round income lands in the same window), but the shop
    content change is unambiguous -- measured on live data: 43/43 comparable
    refreshes changed the shop, 0 did not.
    """
    if not isinstance(before_slots, dict) or not isinstance(after_slots, dict):
        return False
    if not before_slots or not after_slots:
        return False
    for k in set(before_slots) | set(after_slots):
        if before_slots.get(k) != after_slots.get(k):
            return True
    return False


def _refresh_confirmed_by_shop(events: list, refresh_ev: dict):
    """Confirm a refresh by comparing the shop before and after it.

    Returns True/False when the comparison is possible, None otherwise.
    """
    ts = refresh_ev.get("ts", "")
    rd = refresh_ev.get("round")
    before = None
    after = None
    for ev in events:
        if ev.get("event") != "shop_scan" or ev.get("round") != rd:
            continue
        if ev.get("ts", "") <= ts:
            before = ev.get("slots")
        elif after is None:
            after = ev.get("slots")
    if before is None or after is None:
        return None
    return _shop_changed(before, after)


def _pair_transitions(events: list) -> list:
    """Attach each tactical action its confirmation result.

    Returns a list of (tactical_event, result_event_or_None). A result is the
    first ``tactical_result`` of the same action kind recorded after the
    tactical action within the same game.
    """
    results_by_kind = {}
    for ev in events:
        if ev.get("event") == "tactical_result":
            results_by_kind.setdefault(ev.get("kind"), []).append(ev)
    paired = []
    consumed = {k: 0 for k in results_by_kind}
    for ev in events:
        if not (isinstance(ev.get("event"), str) and ev["event"].startswith("tactical_")
                and ev["event"] != "tactical_result"):
            continue
        kind = KIND_TO_ACTION.get(ev["event"][len("tactical_"):])
        result = None
        queue = results_by_kind.get(kind)
        if queue:
            # first unconsumed result of this kind that occurs after this action
            for idx in range(consumed.get(kind, 0), len(queue)):
                if queue[idx].get("ts", "") >= ev.get("ts", ""):
                    result = queue[idx]
                    consumed[kind] = idx + 1
                    break
        # A refresh is only observable through the shop content: its 2-gold
        # cost is routinely masked by round income in the after-snapshot, so
        # the position-based verdict is false for almost every refresh. The
        # shop_scan pair is the reliable signal -- use it to override.
        if kind == "refresh":
            shop_verdict = _refresh_confirmed_by_shop(events, ev)
            if shop_verdict is not None:
                result = {
                    "event": "tactical_result",
                    "kind": "refresh",
                    "took_effect": bool(shop_verdict),
                    "ts": ev.get("ts", ""),
                    "source": "shop_scan",
                }
        paired.append((ev, result))
    return paired


# --- public API ----------------------------------------------------------

def build_dataset(data_dir, games=None) -> dict:
    """Build confirmed-transition rows from a live trace directory.

    Returns a dict with:
      rows      : list of {state, action, took_effect, reward, rank, game_id}
      lineups  : sorted lineup keys (for feature_names)
      stats    : counters (games, tactical, confirmed, unconfirmed, by action)
      degenerate: bool (all games share one outcome)
    """
    data_dir = Path(data_dir)
    games = _load_raw(data_dir) if games is None else games
    # Canonical lineup keys keep the feature dimension stable across retrains
    # (a data-derived list grows whenever a new lineup key appears, which
    # silently changes the dimension and breaks model comparability).
    lineups = canonical_lineups()
    stats = Counter()
    rows = []
    for g in games:
        rank = g["rank"]
        reward = outcome_of(rank)
        if reward is None:
            continue
        stats["games"] += 1
        for tactical, result in _pair_transitions(g["events"]):
            action = action_of(tactical)
            if action is None:
                continue
            stats["tactical"] += 1
            took_effect = None
            if result is not None:
                verdict = result.get("took_effect")
                took_effect = verdict if isinstance(verdict, bool) else None
                if took_effect is True:
                    stats["confirmed"] += 1
                elif took_effect is False:
                    stats["confirmed_false"] += 1
                else:
                    stats["unconfirmed"] += 1
            else:
                stats["unconfirmed"] += 1
            try:
                state = vectorize(tactical, lineups)
            except Exception:
                continue
            rows.append({
                "state": state,
                "action": ACTIONS.index(action),
                "took_effect": took_effect,
                "reward": float(reward),
                "rank": rank,
                "game_id": g["game_id"],
            })
    # degenerate if every finished game has the same win/lose outcome
    ranks = [r["rank"] for r in rows]
    win_rate = (sum(1 for r in ranks if r <= 4) / len(ranks)) if ranks else 0.0
    degenerate = len(ranks) > 0 and not (0.2 <= win_rate <= 0.8)
    stats["degenerate"] = int(degenerate)
    return {
        "rows": rows,
        "lineups": lineups,
        "feature_names": feature_names(lineups),
        "stats": dict(stats),
        "degenerate": degenerate,
    }


def split_by_game(rows: list, test_frac: float = 0.3, test_game_ids=None) -> tuple:
    """Time-ordered train/test split by game so no game leaks across the boundary."""
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    if any(not isinstance(row.get("game_id"), str) or not row["game_id"]
           for row in rows):
        raise ValueError("game_id required: legacy rows must be rebuilt from bounded games")
    game_ids = list(dict.fromkeys(row["game_id"] for row in rows))
    if test_game_ids is None:
        if len(game_ids) < 2:
            return list(rows), []
        n_test = min(max(1, int(round(len(game_ids) * test_frac))), len(game_ids) - 1)
        test_game_ids = game_ids[-n_test:]
    held_out = set(test_game_ids)
    return ([row for row in rows if row["game_id"] not in held_out],
            [row for row in rows if row["game_id"] in held_out])
