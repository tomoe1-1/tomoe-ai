"""Frame-derived legal action candidates for the liquid CfC shadow slot.

Legal labels come from the current recognized page, existing RyouToppa
prefer/button identities, and AreaStatus bits already stored on the state.
The logged click, click coordinates, and the model prediction are never
inputs. live.py is not imported or modified. Vision, OCR and page-recognition
assets are not changed.

ShadowPolicy still returns action=None and execute=False even when a
candidate is legal and high-confidence.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional

# Trained RyouToppa CfC vocabulary (policy.json), minus the reserved label.
DEFAULT_VOCAB = (
    "click:PAGE_EXPLORATION_GOTO_REALM_RAID",
    "click:RES_RYOU_TOPPA",
    "click:area_1",
    "click:RES_FIRE",
    "click:SETTLEMENT_RESULT_CONTINUE",
    "click:UI_UI_BACK_RED",
    "click:UI_UI_BACK_YELLOW",
    "click:safe_area",
    "click:area_2",
    "click:area_3",
    "click:PAGE_MAIN_GOTO_EXPLORATION",
    "click:PAGE_TOWN_GOTO_MAIN",
    "click:RECOVERY_EXIT_BACK_ARROW",
    "click:GB_PREPARE_HIGHLIGHT",
    "click:GG_G_ACCEPT",
)


# Alias spellings used by existing prefer/asset names onto the trained
# CfC vocabulary (see experiments/.../cfc/policy.json and labels.py).
# These are identity mappings, not the logged action of the current step.
_ALIAS = {
    "click:I_MAIN_GOTO_EXPLORATION": "click:PAGE_MAIN_GOTO_EXPLORATION",
    "click:I_EXPLORATION_GOTO_REALM_RAID": "click:PAGE_EXPLORATION_GOTO_REALM_RAID",
    "click:I_RYOU_TOPPA": "click:RES_RYOU_TOPPA",
    "click:RYOU_TOPPA_RYOU_TOPPA": "click:RES_RYOU_TOPPA",
    "click:I_FIRE": "click:RES_FIRE",
    "click:GI_FIRE": "click:RES_FIRE",
    "click:I_START_TOPPA_BUTTON": "click:RES_FIRE",
    "click:I_PREPARE_HIGHLIGHT": "click:GB_PREPARE_HIGHLIGHT",
    "click:I_PREPARE_DARK": "click:GB_PREPARE_HIGHLIGHT",
    "click:GI_PREPARE": "click:GB_PREPARE_HIGHLIGHT",
    "click:I_UI_BACK_YELLOW": "click:UI_UI_BACK_YELLOW",
    "click:I_UI_BACK_RED": "click:UI_UI_BACK_RED",
    "click:SETTLEMENT_CONTINUE": "click:SETTLEMENT_RESULT_CONTINUE",
    "click:SECRET_RANK_CONTINUE": "click:SETTLEMENT_RESULT_CONTINUE",
}

# Page allowlists in *prefer/asset spelling*, then aliased into the vocab.
# Source: frozen live.py RyouToppa prefer (read-only, lines 1491-1524) plus
# AreaStatus slots on page_kekkai_toppa (trace.schema.AreaStatus / pairs.area_mask)
# and labels.RESULT_DISMISS_CANON on result/reward pages.
# Back buttons are omitted on page_kekkai_toppa because the same live.py
# prefer/defer path will not leave the fight map with BACK (lines 2234-2237).
_PREFER_BY_PAGE = {
    "page_main": (
        "click:PAGE_MAIN_GOTO_EXPLORATION",
        "click:I_MAIN_GOTO_EXPLORATION",
    ),
    "page_exploration": (
        "click:I_EXPLORATION_GOTO_REALM_RAID",
        "click:PAGE_EXPLORATION_GOTO_REALM_RAID",
    ),
    "page_realm_raid": (
        "click:I_RYOU_TOPPA",
        "click:RYOU_TOPPA_RYOU_TOPPA",
        "click:RES_RYOU_TOPPA",
    ),
    "page_kekkai_toppa": (
        "click:I_START_TOPPA_BUTTON",
        "click:I_SELECT_RYOU_BUTTON",
        "click:I_FIRE",
        "click:GI_FIRE",
        "click:RES_FIRE",
        "click:area_1",
        "click:area_2",
        "click:area_3",
        "click:safe_area",
    ),
    "page_battle_prepare": (
        "click:I_PREPARE_HIGHLIGHT",
        "click:I_PREPARE_DARK",
        "click:GI_PREPARE",
        "click:GB_PREPARE_HIGHLIGHT",
        "click:I_BATTLE_START",
    ),
    "page_battle": (
        "click:I_PREPARE_HIGHLIGHT",
        "click:I_PREPARE_DARK",
        "click:GI_PREPARE",
        "click:GB_PREPARE_HIGHLIGHT",
        "click:I_BATTLE_START",
    ),
    "page_battle_result": (
        "click:SETTLEMENT_RESULT_CONTINUE",
        "click:SETTLEMENT_CONTINUE",
    ),
    "page_reward": (
        "click:SETTLEMENT_RESULT_CONTINUE",
        "click:SETTLEMENT_CONTINUE",
    ),
    "page_town": (
        "click:PAGE_TOWN_GOTO_MAIN",
        "click:UI_UI_BACK_YELLOW",
        "click:I_UI_BACK_YELLOW",
    ),
    "page_guild": (
        "click:UI_UI_BACK_YELLOW",
        "click:I_UI_BACK_YELLOW",
        "click:UI_UI_BACK_RED",
        "click:I_UI_BACK_RED",
        "click:PAGE_MAIN_GOTO_EXPLORATION",
        "click:I_MAIN_GOTO_EXPLORATION",
    ),
}

_AREA_LABELS = {
    1: "click:area_1",
    2: "click:area_2",
    3: "click:area_3",
}


def _field(state, name, default=None):
    if isinstance(state, Mapping):
        return state.get(name, default)
    return getattr(state, name, default)


def _alias(label: str) -> str:
    return _ALIAS.get(label, label)


def legal_labels_for(state, *, vocab: Optional[Iterable[str]] = None,
                     task: Optional[str] = None) -> list[str]:
    """Return unique trained-vocab labels allowed on this frame.

    Ignores action_target, x, y, prev_target and any model prediction.
    Unknown or missing pages yield an empty list (not None), so the shadow
    gate can distinguish 'no verified candidate' from 'candidates not supplied'.
    """
    resolved_task = task if task is not None else _field(state, "task")
    page = _field(state, "page")
    raw_mask = _field(state, "area_mask", 0)
    try:
        area_mask = int(raw_mask or 0)
    except (TypeError, ValueError):
        area_mask = 0
    if area_mask < 0:
        area_mask = 0

    if resolved_task not in (None, "", "RyouToppa"):
        # This CfC line is trained on RyouToppa only; other tasks have no
        # page allowlist here (ShadowPolicy already abstains untrained_task).
        allowed: list[str] = []
    else:
        allowed = [_alias(lab) for lab in _PREFER_BY_PAGE.get(page, ())]

    # Drop area slots already marked broken/futile by the frame scan.
    filtered = []
    seen = set()
    for lab in allowed:
        if lab == "__none__":
            continue
        dropped = False
        for index, area_lab in _AREA_LABELS.items():
            if lab == area_lab and area_mask & (1 << (index - 1)):
                dropped = True
                break
        if dropped or lab in seen:
            continue
        seen.add(lab)
        filtered.append(lab)

    vocab_set = set(vocab) if vocab is not None else set(DEFAULT_VOCAB)
    return [lab for lab in filtered if lab in vocab_set]
