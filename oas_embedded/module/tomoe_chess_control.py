"""Live takeover control for the Chess policy head (opt-in, fail-safe).

Shadow mode (``consult_chess_brain``) only *records* what the trained policy
head would do. This module lets it actually *drive* the game -- but only
inside a hard safety envelope, because a wrong click costs a whole game:

  * the model may command ``buy`` / ``deploy`` / ``bean`` /
    ``equip_soul`` and, conditionally, ``level_up``. ``refresh`` stays
    forbidden: it is exactly where the model diverges most (in the live
    trace: level_up -> refresh 22x, buy -> refresh 2x). ``level_up`` is
    conditionally released -- allowed only in the ``await_preparation``
    phase and only at >= ``LEVEL_UP_MIN_CONFIDENCE`` confidence -- while
    ``refresh`` remains the automation's alone, in both directions: the
    model may not command it, and may not substitute it for an automation
    step either;
  * a takeover only counts when the commanded action really happened. A
    no-op substitute (nothing affordable, nothing to deploy) falls back to
    the automation, so the model can never silently swallow a step;
  * the command must reach ``min_confidence`` (0.85);
  * at most ``max_takeovers`` (12) takeovers per game;
  * anything unexpected -- model unreachable, timeout, bad payload, failed
    execution -- falls straight back to the automation.

Two switches, both default OFF:

  * ``TOMOE_CHESS_CONTROL=1`` in the OAS process environment;
  * a runtime file ``F:\\tomoe-ai\\models\\chess_control.json``, re-read on
    every consult, e.g. ``{"enabled": true, "dry_run": true}``. The file
    wins over the environment variable, so a live game can be flipped
    between shadow and takeover without restarting OAS.

The module never raises into the game: every public function is fail-open
towards the automation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import monotonic

from module.logger import logger
from module.tomoe_trace import (chess_position_payload, consult_chess_brain_raw,
                                record_event)

# Action families the model is allowed to command. ``refresh`` stays
# forbidden: the live trace shows the heaviest divergence exactly there
# (level_up -> refresh 22x, buy -> refresh 2x), and it is the least
# reversible decision in the mode. It stays the automation's alone -- both
# as something the model may command, and as an automation step the model
# may not substitute. ``level_up`` is conditionally released instead:
# allowed only in the preparation window at high confidence (see
# decide()), so the model can learn to level without touching refresh.
ALLOWED_FAMILIES = ('buy', 'deploy', 'bean', 'equip_soul', 'level_up')
FORBIDDEN_FAMILIES = ('refresh',)

DEFAULT_MIN_CONFIDENCE = 0.85
DEFAULT_MAX_TAKEOVERS = 12

# Conditional release for level_up: the model may command a level-up only
# during the preparation window (await_preparation) and only at confidence
# at least this high. refresh remains unconditionally forbidden.
LEVEL_UP_PHASE = 'await_preparation'
LEVEL_UP_MIN_CONFIDENCE = 0.85

_DEFAULT_CONTROL_FILE = Path(__file__).resolve().parents[2] / "models" / "chess_control.json"
CONTROL_FILE = Path(os.environ.get(
    "TOMOE_CHESS_CONTROL_FILE", str(_DEFAULT_CONTROL_FILE)))

# Per-game takeover accounting, keyed by the OAS game number so a new game
# starts with a fresh budget.
_TAKEOVER_COUNT: dict = {}
_FILE_CACHE: dict = {"mtime": None, "data": None}
# The shadow advice already backs off when the brain is down; keep a small
# own-interval too so a control consult never doubles the service load.
_LAST_CONSULT_AT = 0.0
_CONSULT_INTERVAL = 0.4
# Re-entrancy guard: a takeover executes an in-game action, which may reach
# another decision point. Nested consults must not chain takeovers.
_IN_TAKEOVER = False


def _env_enabled() -> bool:
    return os.environ.get("TOMOE_CHESS_CONTROL", "0").strip().lower() in (
        "1", "true", "on", "yes",
    )


def _read_control_file() -> dict:
    """Read the runtime override file, cached by mtime."""
    try:
        mtime = CONTROL_FILE.stat().st_mtime
    except OSError:
        _FILE_CACHE["mtime"] = None
        _FILE_CACHE["data"] = None
        return {}
    if _FILE_CACHE["mtime"] != mtime:
        try:
            data = json.loads(CONTROL_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except Exception as exc:
            logger.warning(f'Chess control file unreadable ({exc}); ignoring it')
            data = {}
        _FILE_CACHE["mtime"] = mtime
        _FILE_CACHE["data"] = data
    return _FILE_CACHE["data"] or {}


def _config() -> dict:
    """Effective configuration: the runtime file overrides the env variable."""
    data = _read_control_file()
    enabled = data.get("enabled")
    if enabled is None:
        enabled = _env_enabled()
    try:
        min_confidence = float(
            data.get("min_confidence", DEFAULT_MIN_CONFIDENCE))
    except (TypeError, ValueError):
        min_confidence = DEFAULT_MIN_CONFIDENCE
    try:
        max_takeovers = int(
            data.get("max_takeovers", DEFAULT_MAX_TAKEOVERS))
    except (TypeError, ValueError):
        max_takeovers = DEFAULT_MAX_TAKEOVERS
    return {
        "enabled": bool(enabled),
        "dry_run": bool(data.get("dry_run", False)),
        "min_confidence": min_confidence,
        "max_takeovers": max_takeovers,
        # Default ON: the automation's refresh step is never replaced
        # (level_up is conditionally released in decide()). Only set false
        # for a deliberate experiment.
        "protect_planned": bool(data.get("protect_planned", True)),
    }


def enabled() -> bool:
    """True when the policy head may command the game."""
    return _config()["enabled"]


def dry_run() -> bool:
    """True when takeovers are only logged, never executed."""
    return _config()["dry_run"]


def takeover_count(game_number) -> int:
    try:
        return int(_TAKEOVER_COUNT.get(int(game_number), 0))
    except (TypeError, ValueError):
        return 0


def _bump_takeover(game_number) -> int:
    try:
        key = int(game_number)
    except (TypeError, ValueError):
        key = 0
    _TAKEOVER_COUNT[key] = _TAKEOVER_COUNT.get(key, 0) + 1
    return _TAKEOVER_COUNT[key]


def _game_number(owner) -> int:
    state = getattr(owner, 'chess_state', None)
    try:
        return int(getattr(state, 'game_number', 0))
    except (TypeError, ValueError):
        return 0


def _round_number(owner):
    state = getattr(owner, 'chess_state', None)
    observation = getattr(state, 'observation', None)
    return getattr(observation, 'round_no', None)


def _mode(owner):
    state = getattr(owner, 'chess_state', None)
    observation = getattr(state, 'observation', None)
    return getattr(observation, 'mode', None)


def _phase(owner):
    state = getattr(owner, 'chess_state', None)
    progress = getattr(state, 'round', None)
    return getattr(progress, 'phase', None)


def _consult(owner) -> dict | None:
    """Ask the policy head what to do in the current position.

    Uses the raw policy head (no web-knowledge fallback) so the takeover
    decision reflects the trained model only. Returns
    ``{"action", "confidence", "value_top4"}`` or None. Never raises.
    """
    global _LAST_CONSULT_AT
    now = monotonic()
    if now - _LAST_CONSULT_AT < _CONSULT_INTERVAL:
        return None
    if _IN_TAKEOVER:
        # A takeover is already running an action; do not consult again.
        return None
    _LAST_CONSULT_AT = now
    try:
        payload = chess_position_payload(owner)
        payload["task"] = "Chess"
        payload["event"] = "control_consult"
        return consult_chess_brain_raw(payload)
    except Exception as exc:  # telemetry must never break a live game
        logger.warning(f'Chess control consult failed: {exc!r}')
        return None


def decide(owner, planned_action: str) -> dict:
    """Decide whether the policy head takes over the current step.

    ``planned_action`` is the family the automation is about to perform. The
    returned record always carries a ``decision`` of ``takeover`` or
    ``fallback`` plus the reason, and the model action when it spoke.
    """
    game = _game_number(owner)
    config = _config()
    record = {
        "game": game,
        "round": _round_number(owner),
        "mode": _mode(owner),
        "phase": _phase(owner),
        "planned_action": planned_action,
        "model_action": None,
        "confidence": None,
        "value_top4": None,
        "decision": "fallback",
        "reason": "disabled",
        "dry_run": bool(config["dry_run"]),
        "takeover_index": takeover_count(game),
    }
    try:
        if not config["enabled"]:
            return record
        if config["protect_planned"] and planned_action in FORBIDDEN_FAMILIES:
            # refresh stays the automation's alone, in both directions: the
            # model may not command it, and it may not substitute it either.
            # This is where the trace shows the heaviest divergence, so
            # turning the automation's economy cycle into a refresh is
            # exactly the risk the envelope exists to exclude. level_up is
            # NOT protected: the model may substitute it under the gate
            # below (preparation phase + high confidence).
            record["reason"] = "planned_family_protected"
            return record
        if takeover_count(game) >= config["max_takeovers"]:
            record["reason"] = "budget_exhausted"
            return record
        advice = _consult(owner)
        if not advice:
            record["reason"] = "model_unavailable"
            return record
        model_action = advice.get("action")
        record["model_action"] = model_action
        record["confidence"] = advice.get("confidence")
        record["value_top4"] = advice.get("value_top4")
        if not model_action:
            record["reason"] = "no_action"
            return record
        if model_action in FORBIDDEN_FAMILIES:
            # The model may never *cause* a refresh. That is exactly where
            # it diverges most (level_up -> refresh 22x, buy -> refresh 2x
            # in the live trace), so refresh stays the automation's alone.
            record["reason"] = "forbidden_family"
            return record
        if model_action == 'level_up':
            # Conditional release: level_up is only allowed while the board
            # is still in the preparation window, so the model cannot burn
            # gold at the wrong moment. The high-confidence requirement is
            # enforced right below (LEVEL_UP_MIN_CONFIDENCE).
            if _phase(owner) != LEVEL_UP_PHASE:
                record["reason"] = "level_up_wrong_phase"
                return record
        if model_action not in ALLOWED_FAMILIES:
            record["reason"] = "unknown_family"
            return record
        if model_action == planned_action:
            # The model agrees with the automation: nothing to take over.
            record["reason"] = "agrees_with_plan"
            return record
        try:
            confidence = float(record["confidence"])
        except (TypeError, ValueError):
            record["reason"] = "no_confidence"
            return record
        if (confidence < config["min_confidence"]
                or (model_action == 'level_up'
                    and confidence < LEVEL_UP_MIN_CONFIDENCE)):
            record["reason"] = "low_confidence"
            return record
        record["decision"] = "takeover"
        record["reason"] = "ok"
        return record
    except Exception as exc:  # never break the game on a control bug
        record["decision"] = "fallback"
        record["reason"] = f"error: {exc!r}"
        return record


def report(owner, record: dict, executed: bool, effect: str = 'none') -> dict:
    """Write the control decision (and its execution outcome) to the trace.

    The took_effect verdict of the *executed* action arrives later as the
    normal ``tactical_result`` event; the report tool joins the two.
    """
    try:
        record = dict(record)
        record["executed"] = bool(executed)
        record["effect"] = effect
        record["features"] = chess_position_payload(owner)
        record_event("Chess", "chess_control", **record)
        logger.info(
            f'Chess control: {record.get("decision")} '
            f'reason={record.get("reason")} '
            f'planned={record.get("planned_action")} '
            f'model={record.get("model_action")} '
            f'conf={record.get("confidence")} '
            f'dry_run={record.get("dry_run")} '
            f'effect={effect}'
        )
    except Exception:
        pass
    return record


def take_over(task, planned_action: str, executors: dict) -> bool:
    """Let the policy head command the game at this decision point.

    ``planned_action`` is the family the automation is about to perform and
    ``executors`` maps a family name to the callable that performs it. The
    callable must return True only when the action really happened; a
    no-op substitute falls back to the automation.

    Returns True when the model took over -- the caller must then skip its
    own action. Every outcome is written to the trace so the experiment can
    be audited afterwards.

    Disabled control writes nothing at all, so the default (shadow) path
    keeps exactly the trace it had before.
    """
    global _IN_TAKEOVER
    if not enabled():
        return False
    record = decide(task, planned_action)
    if record.get('decision') != 'takeover':
        report(task, record, executed=False)
        return False
    if record.get('dry_run'):
        # Dry run: report the decision, click nothing.
        report(task, record, executed=False, effect='dry_run')
        return False
    executor = executors.get(record.get('model_action'))
    if executor is None:
        record['reason'] = 'no_executor'
        report(task, record, executed=False, effect='refused')
        return False
    _IN_TAKEOVER = True
    try:
        executed = bool(executor())
    except Exception as exc:
        executed = False
        record['reason'] = f'exec_error: {exc!r}'
        logger.warning(f'Chess control executor crashed: {exc!r}')
    finally:
        _IN_TAKEOVER = False
    if executed:
        _bump_takeover(record.get('game'))
    report(task, record, executed=executed,
           effect='executed' if executed else 'no_effect')
    return executed
