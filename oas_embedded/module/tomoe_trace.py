"""Read-only JSONL trace recorder for Chess / DraftDuel decisions and results.

The recorder is deliberately boring and fail-open:
  * it never clicks, OCRs, or changes task state;
  * every public function catches its own exceptions;
  * if the trace directory is unavailable, the game continues unchanged.

The data lands in ``F:\\tomoe-ai\\data\\live\\YYYY-MM-DD.jsonl`` by default.
Set ``TOMOE_TRACE_DIR`` to override that path, or ``TOMOE_TRACE=0`` to disable.
One JSON object is appended per event, which makes it safe to combine files
from several OAS runs and to replay them incrementally.
"""
from __future__ import annotations

import json
import os
import threading
import urllib.request
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any

SCHEMA_VERSION = 1
_DEFAULT_TRACE_DIR = Path(__file__).resolve().parents[2] / "data" / "live"
TRACE_DIR = Path(os.environ.get("TOMOE_TRACE_DIR", str(_DEFAULT_TRACE_DIR)))
ENABLED = os.environ.get("TOMOE_TRACE", "1").strip().lower() not in (
    "0", "false", "off", "no",
)
RUN_ID = f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
_LOCK = threading.Lock()
_MAX_STRING = 1200

# Shadow-mode advisory: ask the tomoe-ai chess brain what it would do with a
# position. Local-only, 0.3s budget, silent back-off on failure -- telemetry
# must never slow down or break a live game. The answer is recorded next to
# the expert action; it never drives the game.
ADVISE_URL = os.environ.get(
    "TOMOE_ADVISE_URL", "http://127.0.0.1:22271/tomoe-ai/chess/advise")
ADVISE_TIMEOUT = float(os.environ.get("TOMOE_ADVISE_TIMEOUT", "0.3"))
_advise_backoff_until = 0.0

# Live-control path: the *raw* policy head, without the web-knowledge
# fallback. The advise response already carries the raw policy ranking
# (``ranking[0]``), so the control path reuses the same endpoint and reads
# that instead of the possibly knowledge-overridden ``action``.
POLICY_TIMEOUT = float(os.environ.get("TOMOE_POLICY_TIMEOUT", "0.5"))
_policy_backoff_until = 0.0


def consult_chess_brain_raw(payload: dict) -> dict | None:
    """Ask the trained policy head what to do with this position.

    Returns ``{"action", "confidence", "value_top4"}`` or None. Never raises.
    Used by the live-control path, where a heuristic teacher (the web
    knowledge prior) must not be allowed to decide a real button press.
    """
    global _policy_backoff_until
    if not ENABLED:
        return None
    now = monotonic()
    if now < _policy_backoff_until:
        return None
    try:
        body = json.dumps(payload, ensure_ascii=False,
                          default=str).encode("utf-8")
        request = urllib.request.Request(
            ADVISE_URL, data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=POLICY_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        _policy_backoff_until = now + 30.0
        return None
    if not isinstance(data, dict) or not data.get("ok"):
        _policy_backoff_until = now + 30.0
        return None
    # ``ranking`` holds the raw policy head's top-3 before the knowledge
    # fallback may replace ``action``. The control path must not act on the
    # teacher, so it takes the raw top-1.
    ranking = data.get('ranking')
    if not isinstance(ranking, list) or not ranking:
        return None
    top = ranking[0]
    if not isinstance(top, (list, tuple)) or len(top) < 2:
        return None
    return {"action": top[0],
            "confidence": top[1],
            "value_top4": data.get("value_top4")}


def consult_chess_brain(payload: dict) -> dict | None:
    """Ask the tomoe-ai chess brain for its suggestion on this position.

    Returns ``{"action", "confidence", "value_top4"}`` or None. Never raises.
    """
    global _advise_backoff_until
    if not ENABLED:
        return None
    now = monotonic()
    if now < _advise_backoff_until:
        return None
    try:
        body = json.dumps(payload, ensure_ascii=False,
                          default=str).encode("utf-8")
        request = urllib.request.Request(
            ADVISE_URL, data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=ADVISE_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        # Service down or slow: stay quiet for 30s instead of paying the
        # timeout on every decision.
        _advise_backoff_until = now + 30.0
        return None
    if not isinstance(data, dict) or not data.get("ok"):
        _advise_backoff_until = now + 30.0
        return None
    return {"action": data.get("action"),
            "confidence": data.get("confidence"),
            "value_top4": data.get("value_top4")}


def _jsonable(value: Any, depth: int = 0) -> Any:
    """Convert task objects to JSON-safe values without importing OAS types."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:_MAX_STRING]
    if depth >= 6:
        return repr(value)[:_MAX_STRING]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item, depth + 1)
                for key, item in value.items()}
    if hasattr(value, "value") and hasattr(value, "name"):
        # Enum-like objects (ChessAction, DraftMatchMode, ...).
        try:
            return _jsonable(value.value, depth + 1)
        except Exception:
            return repr(value)[:_MAX_STRING]
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist(), depth + 1)
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return {str(key): _jsonable(item, depth + 1)
                for key, item in vars(value).items()
                if not str(key).startswith("_")}
    return repr(value)[:_MAX_STRING]


def trace_enabled() -> bool:
    return bool(ENABLED)


def record_event(task: str, event: str, **fields: Any) -> bool:
    """Append one event. Never raises into the caller's task."""
    if not ENABLED:
        return False
    now = datetime.now()
    payload = {
        "schema": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "pid": os.getpid(),
        "ts": now.isoformat(timespec="milliseconds"),
        "task": task,
        "event": event,
    }
    payload.update({key: _jsonable(value) for key, value in fields.items()})
    try:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{now:%Y-%m-%d}.jsonl"
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"),
                          default=str)
        with _LOCK:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return True
    except Exception:
        # Telemetry must never break a live game or a task.
        return False


def _get(obj: Any, attr: str, default: Any = None) -> Any:
    try:
        return getattr(obj, attr, default)
    except Exception:
        return default


def _config_value(owner: Any, task: str, name: str, default: Any = None) -> Any:
    try:
        task_config = getattr(_get(owner, "config"), task)
        if task == "chess":
            task_config = getattr(task_config, "chess_config", task_config)
        elif task == "draft_duel":
            task_config = getattr(task_config, "draft_duel_config", task_config)
        return getattr(task_config, name, default)
    except Exception:
        return default


def _normalize_chess_mode(mode: Any, progress: Any) -> Any:
    """Keep the OCR value but add a stable label for model features.

    The mode chip is often misread as replacement characters.  The round
    state machine already treats any non-battle text before the battle phase
    as preparation, so mirror that rule here instead of teaching the model
    that noisy glyphs are a separate phase.
    """
    if mode in ('备', '战', '鬼', '待'):
        return mode
    if mode and _get(progress, 'phase', '').startswith('await_preparation'):
        return '备'
    if mode:
        return 'unknown'
    return None


def capture_chess_hand(owner: Any, *, budget_seconds: float = 1.2) -> Any:
    """Read an existing business result; telemetry never initiates recognition.

    Unknown shikigami/total counts stay unknown. A missing cache is not an empty
    hand. The parameter remains for compatibility; this performs no waits/RPC.
    """
    if not ENABLED:
        return None
    try:
        device = _get(owner, 'device')
        image = _get(device, 'image')
        frame = _get(device, 'image_frame_id')
        if (frame is None or _get(image, 'shape') != (720, 1280, 3)
                or _get(device, '_handling_invitation', False)
                or _get(device, '_await_recovery_frame', False)
                or _get(device, '_image_batch_cache_frame_id', frame) != frame):
            return None
        key = (frame, id(image), _get(_get(owner, 'chess_state'), 'game_number', 0),
               _get(device, '_escape_generation', 0),
               _get(device, '_accepted_invitation_generation', 0), id(device))
        cached = _get(owner, '_chess_soul_hand_cache')
        if not cached or cached[0] != key:
            return None
        # This cache contains soul artwork results, not a complete hand scan.
        cards = [{'slot': None, 'type': 'soul', 'name': card['name'],
                  'position': card.get('position'),
                  'score': round(float(card['score']), 4)}
                 for card in cached[1][:10]]
        return {'cards': cards, 'shikigami': None, 'souls': len(cached[1]),
                'unknown': None, 'truncated': True,
                'source': 'business_soul_cache'}
    except Exception:
        return None


def record_chess_game_start(owner: Any) -> bool:
    # A fresh game invalidates any pending confirmation from the previous one
    # (e.g. the previous game ended without a readable game_end snapshot).
    global _PENDING_ACTION
    _PENDING_ACTION = None
    state = _get(owner, "chess_state")
    return record_event(
        "Chess", "game_start",
        game=_get(state, "game_number"),
        lineup=_get(owner, "_active_lineup_key"),
        rank_protection=_config_value(owner, "chess", "rank_protection"),
        run_count=_config_value(owner, "chess", "run_count"),
    )


def record_chess_decision(owner: Any, round_no: int, mode: Any,
                          progress: Any, action: Any) -> bool:
    state = _get(owner, "chess_state")
    observation = _get(state, "observation")
    board = {
        "lineup": sorted(_get(state, "board_lineup_names", set()) or []),
        "positions": _get(state, "board_actual_positions", {}) or {},
        "attributes": _get(state, "board_shikigami_attributes", {}) or {},
        "special_units": _get(state, "board_special_units", {}) or {},
        "deployed_positions": sorted(
            _get(state, "player_deployed_positions", set()) or []),
    }
    flags = {
        "economy_pending": _get(state, "economy_pending"),
        "economy_step_state": _get(state, "economy_step_state"),
        "formation_pending": _get(state, "formation_pending"),
        "shop_assumed_open": _get(state, "shop_assumed_open"),
    }
    return record_event(
        "Chess", "decision",
        game=_get(state, "game_number"),
        round=round_no,
        mode=mode,
        mode_normalized=_normalize_chess_mode(mode, progress),
        phase=_get(progress, "phase"),
        prep_done=bool(_get(progress, "preparation_done", False)),
        action=action,
        observation=_jsonable(observation),
        round_state=_jsonable(progress),
        board=board,
        hand=capture_chess_hand(owner),
        flags=flags,
        lineup=_get(owner, "_active_lineup_key"),
    )


def _stash_shop(owner: Any, names: Any, targets: Any) -> None:
    """Persist the current shop snapshot on the owner so tactical events
    (buy / refresh / level_up) can attach what was actually on sale.

    ``names`` is the list of the five shop slot identities (slot_index order),
    each a display name or None/unknown. ``targets`` carries the lineup units
    found in the shop with their ``known_price``. Prices are only available
    from the buy scan; at refresh time we refresh ``names`` but keep the
    lineage's target/prices from the last scan (refresh usually means "nothing
    wanted", so target_hits resets to 0 there, which is the correct signal).
    """
    try:
        clean = []
        for n in (names or []):
            if n is None or n in ('未识别', '空/未识别', ''):
                clean.append(None)
            else:
                clean.append(n)
        prices = []
        for t in (targets or []):
            if isinstance(t, dict) and t.get('known_price') is not None:
                try:
                    prices.append(float(t['known_price']))
                except (TypeError, ValueError):
                    pass
        snap = {
            'names': (clean + [None] * 5)[:5],
            'target_hits': len(prices),
            'filled': sum(1 for n in clean if n is not None),
            'max_price': max(prices) if prices else 0.0,
            'min_price': min(prices) if prices else 0.0,
            'avg_price': (sum(prices) / len(prices)) if prices else 0.0,
        }
        setattr(owner, '_tomoe_last_shop', snap)
    except Exception:
        pass


def _shop_feature_snapshot(owner: Any) -> dict | None:
    """Return the stashed shop feature dict, or None if never scanned."""
    snap = getattr(owner, '_tomoe_last_shop', None)
    if not isinstance(snap, dict):
        return None
    return {
        'filled': snap.get('filled', 0),
        'target_hits': snap.get('target_hits', 0),
        'max_price': snap.get('max_price', 0.0),
        'min_price': snap.get('min_price', 0.0),
        'avg_price': snap.get('avg_price', 0.0),
    }


# Last shop content seen (slot -> unit name). A refresh replaces the five
# slots; the 2-gold cost is routinely masked by round income in the
# after-snapshot, so the shop content is the reliable refresh signal
# (measured on live data: 43/43 comparable refreshes changed the shop).
_LAST_SHOP_SLOTS: dict | None = None


def _slots_changed(before: Any, after: Any) -> bool:
    """True when two shop snapshots differ in any slot."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    if not before or not after:
        return False
    return any(before.get(k) != after.get(k) for k in set(before) | set(after))


def record_chess_shop_scan(owner: Any, slots: Any, targets: Any) -> bool:
    global _LAST_SHOP_SLOTS
    state = _get(owner, "chess_state")
    observation = _get(state, "observation")
    normalized = []
    for target in targets or []:
        if not isinstance(target, dict):
            continue
        normalized.append({
            "slot": target.get("slot_index"),
            "name": target.get("matched_name"),
            "price": target.get("known_price"),
        })
    # Stash the shop snapshot so every tactical action taken this tick learns
    # from the actual sale board (named slots + wanted-unit prices).
    slot_names = list(slots.values()) if isinstance(slots, dict) else None
    _stash_shop(owner, slot_names, targets)
    slot_map = dict(slots) if isinstance(slots, dict) else None
    # A pending refresh is confirmed by the shop content change: close it out
    # now instead of waiting for the next action (whose after-snapshot would
    # usually show round income and mask the 2-gold cost).
    if slot_map is not None:
        pending = _PENDING_ACTION
        if pending and pending.get("kind") == "refresh":
            pre = pending.get("pre_slots") or {}
            if pre:
                _flush_pending_action(
                    owner, verdict=_slots_changed(pre, slot_map))
        _LAST_SHOP_SLOTS = slot_map
    return record_event(
        "Chess", "shop_scan",
        game=_get(state, "game_number"),
        round=_get(observation, "round_no"),
        mode=_get(observation, "mode"),
        gold=_get(observation, "gold"),
        slots=_jsonable(slots),
        targets=normalized,
    )


def record_chess_shop_purchase(owner: Any, purchased: Any) -> bool:
    state = _get(owner, "chess_state")
    observation = _get(state, "observation")
    return record_event(
        "Chess", "shop_purchase",
        game=_get(state, "game_number"),
        round=_get(observation, "round_no"),
        mode=_get(observation, "mode"),
        gold=_get(observation, "gold"),
        purchased=list(purchased or []),
    )


def record_chess_game_end(owner: Any, rank: Any) -> bool:
    state = _get(owner, "chess_state")
    valid = isinstance(rank, int) and 1 <= rank <= 8
    # Close out the game's last action while the board may still be readable.
    # If the result screen already replaced it, the confirmation is dropped
    # (the action stays unconfirmed) rather than faked with a stale read.
    _flush_pending_action(owner)
    return record_event(
        "Chess", "game_end",
        game=_get(state, "game_number"),
        rank=rank if valid else None,
        top4=(rank <= 4) if valid else None,
        lineup=_get(owner, "_active_lineup_key"),
    )


def _read_position(owner: Any) -> dict:
    """Snap the current Chess board position (read-only) for tracing.

    Returns a dict with the same shape used by every Chess trace event so a
    "before" and an "after" snapshot can be compared for effect verification.
    Never raises; falls back to empty dicts on any failure.
    """
    try:
        state = _get(owner, "chess_state")
        observation = _get(state, "observation")
        progress = _get(state, "round")
        # Live, screen-derived gold/level are far fresher than the cached
        # ``observation`` snapshot (which only refreshes on round transitions).
        # The action's effect (gold spent on buy/refresh/level-up) shows up on
        # the live OCR reader, so overlay it for effect verification.
        live_gold = _live_reader(owner, "_read_shop_gold")
        board = {
            "lineup": sorted(_get(state, "board_lineup_names", set()) or []),
            "positions": _get(state, "board_actual_positions", {}) or {},
            "attributes": _get(state, "board_shikigami_attributes", {}) or {},
            "special_units": _get(state, "board_special_units", {}) or {},
            "deployed_positions": sorted(
                _get(state, "player_deployed_positions", set()) or []),
            "board_count": len(_get(state, "board_lineup_names", set()) or []),
            "deployed_count": len(
                _get(state, "player_deployed_positions", set()) or []),
        }
        flags = {
            "economy_pending": _get(state, "economy_pending"),
            "economy_step_state": _get(state, "economy_step_state"),
            "formation_pending": _get(state, "formation_pending"),
            "shop_assumed_open": _get(state, "shop_assumed_open"),
        }
        obs = _jsonable(observation)
        if live_gold is not None:
            obs["gold"] = live_gold
        return {
            "game": _get(state, "game_number"),
            "round": _get(observation, "round_no"),
            "mode": _get(observation, "mode"),
            "phase": _get(progress, "phase"),
            "observation": obs,
            "live_gold": live_gold,
            "round_state": _jsonable(progress),
            "board": board,
            "hand": capture_chess_hand(owner),
            "flags": flags,
            "lineup": _get(owner, "_active_lineup_key"),
        }
    except Exception:
        return {}


def chess_position_payload(owner: Any) -> dict:
    """Build the position dict the chess brain expects, without recording it.

    Same shape as a traced tactical event (``observation`` / ``board`` /
    ``hand`` / ``flags`` / ``shop`` / ``lineup`` / ``phase``), so the advice
    path and the live control path see exactly the same features. Read-only;
    never raises.
    """
    try:
        position = _read_position(owner)
        payload = {
            "observation": position.get("observation") or {},
            "board": position.get("board") or {},
            "hand": position.get("hand") or {},
            "flags": position.get("flags") or {},
            "shop": _shop_feature_snapshot(owner),
            "lineup": position.get("lineup"),
            "phase": position.get("phase"),
        }
        return payload
    except Exception:
        return {}


def _read_shop_names(owner: Any):
    snap = getattr(owner, "_tomoe_last_shop", None)
    if isinstance(snap, dict):
        return list(snap.get("names", []) or [])
    return []


def _live_reader(owner: Any, name: str):
    """Call an optional live reader on the owner (e.g. ``_read_shop_gold``).

    Returns its value or ``None``. This reaches the same screen-derived value
    OAS uses to confirm its own economy actions, so the "after" snapshot can
    actually observe gold spent by a buy/refresh/level-up. Never raises.
    """
    fn = _get(owner, name)
    if not callable(fn):
        return None
    try:
        v = fn()
        return v if isinstance(v, (int, float)) else None
    except Exception:
        return None


def _effect_of(kind: str, before: dict, after: dict) -> bool:
    """Decide whether a tactical action actually changed the board.

    Pure heuristic over the before/after position snapshots. Returns False
    when evidence is missing (never raises). This is the RL "did it work?"
    signal that turns a blind (state, action) pair into a *confirmed*
    transition.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    bo = before.get("observation") or {}
    ao = after.get("observation") or {}
    bb = before.get("board") or {}
    ab = after.get("board") or {}
    bh = before.get("hand") or {}
    ah = after.get("hand") or {}

    def num(d, k):
        v = d.get(k) if isinstance(d, dict) else None
        return v if isinstance(v, (int, float)) else None

    bg, ag = num(bo, "gold"), num(ao, "gold")
    bl, al = num(bo, "level"), num(ao, "level")
    bbc, abc = num(bb, "board_count"), num(ab, "board_count")
    bdc, adc = num(bb, "deployed_count"), num(ab, "deployed_count")
    bhs, ahs = num(bh, "shikigami"), num(ah, "shikigami")
    bso, aso = num(bh, "souls"), num(ah, "souls")
    kind = (kind or "").lower()
    if kind == "buy":
        if bg is not None and ag is not None and ag < bg:
            return True
        if bhs is not None and ahs is not None and ahs > bhs:
            return True
        if bbc is not None and abc is not None and abc > bbc:
            return True
    elif kind == "level_up":
        if bl is not None and al is not None and al > bl:
            return True
        if bg is not None and ag is not None and ag < bg:
            return True
    elif kind == "refresh":
        if bg is not None and ag is not None and ag < bg:
            return True
        before_names = before.get("shop_names")
        after_names = after.get("shop_names")
        if isinstance(before_names, list) and isinstance(after_names, list) \
                and before_names != after_names:
            return True
    elif kind == "deploy":
        if bdc is not None and adc is not None and adc > bdc:
            return True
        if bbc is not None and abc is not None and abc > bbc:
            return True
    elif kind in ("equip_soul", "equip_emblem"):
        if bso is not None and aso is not None and aso < bso:
            return True
    elif kind in ("bean", "grigri"):
        if bg is not None and ag is not None and ag < bg:
            return True
    return False


def _effect_log(msg: str) -> None:
    """Best-effort diagnostic log; never raises into the caller."""
    try:
        from module.logger import logger
        logger.warning(f"[tomoe_trace] {msg}")
    except Exception:
        pass


# Causal confirmation of tactical actions runs lazily on the GAME'S MAIN
# THREAD: the next action's position read (or the game-end read) closes out
# the previous action. Cross-thread verification is not viable here -- OAS's
# OCR engine is not thread-safe and the game loop saturates it, so reads from
# a worker thread either raise or observe a stale frame (observed live:
# after.live_gold=None in 3 of 4 worker reads). Main-thread reads are the very
# ones the game itself performs, so they always work.
_PENDING_ACTION: dict | None = None


def _flush_pending_action(owner: Any, after: dict | None = None,
                          verdict: bool | None = None) -> None:
    """Emit ``tactical_result`` for the pending action, confirming its effect.

    ``after`` may be a position the caller just read (the common case: the
    next action's before-snapshot doubles as this action's after-snapshot);
    otherwise one is taken here. ``verdict`` overrides the position-based
    judgement (used by the refresh path, where the shop content is the
    reliable signal). Never raises; an unreadable after-snapshot drops the
    confirmation instead of faking it -- the action simply stays
    unconfirmed, which the dataset already down-weights.
    """
    global _PENDING_ACTION
    pending = _PENDING_ACTION
    _PENDING_ACTION = None
    if not pending:
        return
    try:
        if after is None:
            after = _read_position(owner)
        if not after:
            return
        took = (bool(verdict) if verdict is not None
                else _effect_of(pending["kind"], pending["before"], after))
        record_event(
            "Chess", "tactical_result",
            game=pending.get("game"),
            round=pending.get("round"),
            kind=pending["kind"],
            took_effect=bool(took),
            before=_jsonable(pending["before"]),
            after=_jsonable(after),
        )
    except Exception as exc:  # telemetry must never disturb the game
        _effect_log(f"flush crashed kind={pending.get('kind')}: {exc!r}")


def record_chess_tactical(owner: Any, kind: str, shop_names: Any = None,
                          **action: Any) -> bool:
    """Trace one in-game tactical action with the board position around it.

    ``kind`` is the action family (``buy``, ``refresh``, ``level_up``,
    ``deploy``, ``recall``, ``sell``, ``equip_soul``, ``equip_emblem``,
    ``bean``, ``grigri``). The caller passes the action payload
    (slot/name/price/position/result...); the recorder attaches the current
    observation, round progress, board summary and hand snapshot so a model
    learns position -> action, not just action counts.

    After recording the "before" position, the action is parked as pending.
    The NEXT tactical action's position read (or the game-end read) closes it
    out with a ``tactical_result`` event carrying ``took_effect`` -- the causal
    confirmation that the action changed the board. This is the third step of
    the RL loop (confirm the result) and is what lets the training pipeline
    learn from *verified* transitions instead of blind action logs.

    Telemetry only: record_event never raises into the caller, and every
    reader here is defensive. Do not pass run_id/pid/ts/task/event/game/
    round/mode/phase keys in ``action`` -- they are owned by the recorder.
    """
    before = _read_position(owner)
    payload = dict(before)
    payload.update(action)
    # Refresh the shop snapshot from the refresh-time slot identities when
    # supplied (the buy scan already stashed it for buy/level_up events).
    if shop_names is not None:
        _stash_shop(owner, shop_names, None)
    # Attach the shop content snapshot so the brain learns refresh/buy from what
    # was actually on sale, not just the action taken.
    payload["shop"] = _shop_feature_snapshot(owner)
    # Shadow mode: record what the brain would have done with this position.
    payload["advice"] = consult_chess_brain(
        {"task": "Chess", "event": f"tactical_{kind}", **payload})
    ok = record_event("Chess", f"tactical_{kind}", **payload)
    # Lazy causal confirmation on the main thread: this fresh read doubles as
    # the previous action's "after" snapshot, then parks the current action.
    # Best-effort and fully isolated: a failure here only loses verification
    # events, never a game action or a raised exception into the caller.
    try:
        before["shop_names"] = _read_shop_names(owner)
        _flush_pending_action(owner, after=before)
        if before:
            global _PENDING_ACTION
            _PENDING_ACTION = {
                "kind": kind,
                "before": before,
                "game": before.get("game"),
                "round": before.get("round"),
            }
            if kind == "refresh":
                # Remember the shop content so the next shop_scan can confirm
                # the refresh by what changed on the board.
                _PENDING_ACTION["pre_slots"] = dict(_LAST_SHOP_SLOTS or {})
    except Exception:
        pass
    return ok


def record_draft_match_start(owner: Any, match: int, completion_count: int) -> bool:
    settings = _get(_get(_get(owner, "config"), "draft_duel"),
                    "draft_duel_config")
    return record_event(
        "DraftDuel", "match_start",
        match=match,
        completion_count=completion_count,
        match_mode=_jsonable(_get(settings, "match_mode")),
        role=_jsonable(_get(settings, "role")),
    )


def record_draft_offers(match: Any, round_no: Any, offers: Any,
                        team: Any) -> bool:
    return record_event(
        "DraftDuel", "offers",
        match=match,
        round=round_no,
        offers=list(offers or []),
        team=list(team or []),
    )


def record_draft_pick(owner: Any, match: Any, round_no: Any, decision: Any,
                      position: Any, accepted: bool, team: Any,
                      next_round: Any) -> bool:
    return record_event(
        "DraftDuel", "pick",
        match=match,
        round=round_no,
        chosen=_get(decision, "name"),
        score=_get(decision, "score"),
        reasons=_jsonable(_get(decision, "reasons")),
        souls=_jsonable(_get(decision, "suggested_souls")),
        position=position,
        accepted=bool(accepted),
        team=list(team or []),
        next_round=next_round,
    )


def record_draft_lineup(match: Any, team: Any, detail: Any) -> bool:
    names = speeds = defenses = None
    if isinstance(detail, (list, tuple)):
        if len(detail) >= 1:
            names = detail[0]
        if len(detail) >= 2:
            speeds = detail[1]
        if len(detail) >= 3:
            defenses = detail[2]
    if names is None:
        # Lobby detail was unavailable; keep the draft picks as a weaker label
        # but preserve that distinction for the dataset builder.
        names = list(team or [])
        source = "picks"
    else:
        source = "lineup_detail"
    return record_event(
        "DraftDuel", "lineup",
        match=match,
        source=source,
        team=list(team or []),
        lineup=names,
        speed=speeds,
        defense=defenses,
    )


def record_draft_result(owner: Any, match: Any, result: str,
                        team: Any = None) -> bool:
    # The settlement screen can be observed for several frames; only the
    # first observation of a given (match, result) is useful as a label.
    key = f"{match}:{result}"
    if _get(owner, "_tomoe_last_result_key") == key:
        return False
    try:
        setattr(owner, "_tomoe_last_result_key", key)
        setattr(owner, "_tomoe_last_result", result)
    except Exception:
        pass
    if team is None:
        team = _get(owner, "_verified_draft_names", [])
    return record_event(
        "DraftDuel", "battle_result",
        match=match,
        result=result,
        team=list(team or []),
    )


def record_draft_match_end(owner: Any, match: Any,
                           result: Any = None) -> bool:
    if result is None:
        result = _get(owner, "_tomoe_last_result")
    return record_event(
        "DraftDuel", "match_end",
        match=match,
        result=result,
        team=list(_get(owner, "_verified_draft_names", []) or []),
    )


def record_draft_resume(match: Any) -> bool:
    return record_event("DraftDuel", "match_resumed", match=match)
