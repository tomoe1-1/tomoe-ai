"""Shared board-position features for the Chess specialist brain.

Both the trainer (tools/chess_brain.py) and the runtime advisor
(tools/chess_advisor.py) import this module so the feature spec can never
drift between training and serving. Pure python: the OAS toolkit
interpreter only has numpy available.

A "position" is one traced event (decision or tactical action) from
module/tomoe_trace.py. Each event carries:
  observation: round_no, mode, level, gold, remaining_seconds, in_game,
               grigri_visible
  board:       lineup, deployed_positions (+ positions/attributes/special)
  hand:        shikigami/souls/unknown counts + cards
  flags:       economy_pending, formation_pending, shop_assumed_open
  lineup:      the active lineup strategy key
"""
from __future__ import annotations

# --- label spaces -------------------------------------------------------
MODES = ('备', '战', '鬼', '待', 'unknown', 'none')
PHASES = ('await_preparation', 'await_battle', 'await_battle_end', 'other')
ACTIONS = ('buy', 'refresh', 'level_up', 'deploy', 'equip_soul', 'bean')

KIND_TO_ACTION = {
    'buy': 'buy',
    'buy_ok': 'buy',
    'refresh': 'refresh',
    'level_up': 'level_up',
    'deploy': 'deploy',
    'deploy_one': 'deploy',
    'equip_soul': 'equip_soul',
    'bean': 'bean',
}

NUMERIC = (
    'round_no', 'level', 'gold', 'remaining_seconds',
    'board_count', 'deployed_count', 'hand_shiki', 'hand_soul',
    'hand_unknown', 'economy_pending', 'formation_pending',
    'shop_assumed_open', 'grigri_visible', 'in_game',
    # shop content snapshot -- lets the brain learn refresh/buy from what was
    # actually on sale (fixes the old refresh-divergence: refresh was taken
    # blind because the model never saw the shop).
    'shop_filled', 'shop_target_hits', 'shop_max_price',
    'shop_min_price', 'shop_avg_price',
)


def _num(value, default=-1.0):
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _flag(value):
    return 1.0 if value else 0.0


def action_of(event: dict):
    """Unified action family for a tactical event, else None."""
    name = event.get('event') or ''
    if not name.startswith('tactical_'):
        return None
    return KIND_TO_ACTION.get(name[len('tactical_'):])


def outcome_of(rank):
    """Rank -> [0.125, 1.0]; None when the game result is unknown."""
    if not isinstance(rank, int) or not 1 <= rank <= 8:
        return None
    return (9 - rank) / 8.0


def _norm_mode(value):
    """OCR mode chips often carry leading spaces or mojibake; map anything
    unrecognised to 'unknown' instead of silently losing the feature."""
    text = str(value or "").strip()
    if text in ('备', '战', '鬼', '待'):
        return text
    return 'unknown' if text else 'none'


def event_features(event: dict) -> dict:
    obs = event.get('observation') or {}
    board = event.get('board') or {}
    hand = event.get('hand') or {}
    flags = event.get('flags') or {}
    mode = _norm_mode(obs.get('mode'))
    phase = event.get('phase') or 'other'
    if phase not in PHASES:
        phase = 'other'
    feats = {
        'round_no': _num(obs.get('round_no'), 0.0),
        'level': _num(obs.get('level')),
        'gold': _num(obs.get('gold')),
        'remaining_seconds': _num(obs.get('remaining_seconds')),
        'board_count': float(len(board.get('lineup') or [])),
        'deployed_count': float(len(board.get('deployed_positions') or [])),
        'hand_shiki': _num(hand.get('shikigami'), 0.0),
        'hand_soul': _num(hand.get('souls'), 0.0),
        'hand_unknown': _num(hand.get('unknown'), 0.0),
        'economy_pending': _flag(flags.get('economy_pending')),
        'formation_pending': _flag(flags.get('formation_pending')),
        'shop_assumed_open': _flag(flags.get('shop_assumed_open')),
        'grigri_visible': _flag(obs.get('grigri_visible')),
        'in_game': _flag(obs.get('in_game')),
    }
    shop = event.get('shop') or {}
    if not isinstance(shop, dict):
        shop = {}
    feats['shop_filled'] = _num(shop.get('filled'), 0.0)
    feats['shop_target_hits'] = _num(shop.get('target_hits'), 0.0)
    feats['shop_max_price'] = _num(shop.get('max_price'), 0.0)
    feats['shop_min_price'] = _num(shop.get('min_price'), 0.0)
    feats['shop_avg_price'] = _num(shop.get('avg_price'), 0.0)
    for m in MODES:
        feats[f'mode_{m}'] = 1.0 if mode == m else 0.0
    for p in PHASES:
        feats[f'phase_{p}'] = 1.0 if phase == p else 0.0
    return feats


def feature_names(lineups) -> list:
    return (
        list(NUMERIC)
        + [f'mode_{m}' for m in MODES]
        + [f'phase_{p}' for p in PHASES]
        + [f'lineup_{l}' for l in lineups]
    )


def vectorize(event: dict, lineups) -> list:
    f = event_features(event)
    row = [f[k] for k in NUMERIC]
    row += [f[f'mode_{m}'] for m in MODES]
    row += [f[f'phase_{p}'] for p in PHASES]
    row += [1.0 if (event.get('lineup') or '') == l else 0.0 for l in lineups]
    return row


def collect_lineups(games) -> list:
    seen = set()
    for game in games:
        for event in game.get('events', []):
            lineup = event.get('lineup')
            if lineup:
                seen.add(lineup)
    return sorted(seen)


# Canonical lineup key space. The feature dimension MUST be stable across
# retrains, otherwise every model trained before a new lineup key appeared
# becomes unevaluable (dimension mismatch) and the promotion gate cannot
# compare candidates head-to-head. The corpus lineup_key_map is the single
# source of truth (it already carries the Six-Realms season systems).
_FALLBACK_LINEUPS = (
    'arakawa', 'changshi', 'dajiangshan', 'haiguo', 'hanfrost', 'huixiang',
    'huyao', 'liudao', 'liuhuo', 'mingfu', 'pinganjing', 'qijiaoshan',
    'yinian',
)


def canonical_lineups() -> list:
    try:
        import json
        from pathlib import Path
        corpus = Path(__file__).resolve().parents[1] / \
            'knowledge' / 'bai_gui_qiju_corpus.json'
        keys = json.loads(corpus.read_text(encoding='utf-8')) \
            .get('lineup_key_map', {})
        out = sorted(str(k) for k in keys if k)
        if out:
            return out
    except Exception:
        pass
    return list(_FALLBACK_LINEUPS)
