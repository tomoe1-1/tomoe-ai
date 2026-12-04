"""(state, action) pair extraction for policy distillation.

Within an episode, walk the event stream maintaining a symbolic state;
emit one Pair per Click/Swipe action. State features are strictly causal
(only events at or before the action are used).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .episodes import Episode
from .labels import canonical_target
from .schema import (AreaStatus, BattleStart, ChipRead, Click, ClickOutcome,
                     Goto, NavPlan, OcrMiss, OcrRead, PageArrived, PageSwitch,
                     Recovery, Swipe)

# Handler-type actions: anti-ban random taps (*_RANDOM_CLICK), the
# OCR/state-driven settlement continuation, and Secret's rank settlement.
# They stay IN the model's scope, but all spellings canonicalise onto one
# executable behaviour (see labels.canonical_target) because the choice
# between detectors depends on screen content the model cannot see.
HANDLER_TARGETS = {"SECRET_RANK_CONTINUE", "SETTLEMENT_CONTINUE",
                   "SETTLEMENT_RESULT_CONTINUE"}


def is_handler_target(name) -> bool:
    return bool(name) and ("RANDOM_CLICK" in name or name in HANDLER_TARGETS)


def count_delegated(ep: Episode) -> int:
    """Handler-type clicks in this episode (informational, not excluded)."""
    return sum(1 for ev in ep.events
               if isinstance(ev, Click) and is_handler_target(ev.target))


@dataclass
class Pair:
    task: str
    page: Optional[str]           # current page id, None if unknown
    prev_target: Optional[str]    # rule name of the previous action
    steps_in_page: int            # actions taken since the last page change
    last_changed: Optional[bool]  # outcome of the previous action
    action_kind: str              # click / swipe
    action_target: Optional[str]  # rule name (None for untargeted swipes)
    x: int
    y: int
    last_ocr: Optional[str] = None       # most recent OCR reading in-episode
    ocr_miss_in_page: int = 0            # OCR misses since the last page change
    episode_step: int = 0                # action index within the episode
    last_chip_round: int = 0             # most recent Chess chip round, 0 if none
    battle_count: int = 0                # battles fought so far this episode
    area_mask: int = 0                   # bitmask of unavailable areas (RyouToppa)
    nav_goal: Optional[str] = None       # last announced navigation target
    episode: Optional[str] = None        # episode key (task start time)

    @property
    def label(self):
        return (self.action_kind, self.action_target)

    @property
    def context(self):
        return (self.task, self.page)


def extract_pairs(ep: Episode) -> List[Pair]:
    pairs: List[Pair] = []
    ep_id = f"{ep.task}|{ep.start.isoformat()}"
    page: Optional[str] = None
    prev_target: Optional[str] = None
    steps_in_page = 0
    last_changed: Optional[bool] = None
    last_ocr: Optional[str] = None
    ocr_miss_in_page = 0
    episode_step = 0
    last_chip_round = 0
    battle_count = 0
    area_mask = 0
    nav_goal: Optional[str] = None

    def _enter_page(new_page: Optional[str]):
        nonlocal page, steps_in_page, ocr_miss_in_page, nav_goal
        if new_page == page:
            return
        page = new_page
        steps_in_page = 0
        ocr_miss_in_page = 0
        nav_goal = None

    for ev in ep.events:
        if isinstance(ev, PageArrived):
            _enter_page(ev.page)
        elif isinstance(ev, PageSwitch):
            # `Page switch: src -> dst` is logged BEFORE the transition is
            # executed (navigator.py:647 vs 713), so dst is a PLAN, not an
            # observation. Only use src to bootstrap an unknown current page;
            # otherwise keep the last confirmed page until PageArrived.
            if page is None:
                _enter_page(ev.src)
            nav_goal = ev.dst
        elif isinstance(ev, Goto):
            nav_goal = ev.dest
        elif isinstance(ev, NavPlan):
            if page is None and ev.current:
                _enter_page(ev.current)
            if ev.path:
                nav_goal = ev.path[-1]
        elif isinstance(ev, BattleStart):
            battle_count += 1
        elif isinstance(ev, AreaStatus):
            if 1 <= ev.index <= 8:
                area_mask |= 1 << (ev.index - 1)
        elif isinstance(ev, Click):
            target = canonical_target(ev.target)
            pairs.append(Pair(ep.task, page, prev_target, steps_in_page,
                              last_changed, "click", target, ev.x, ev.y,
                              last_ocr, ocr_miss_in_page, episode_step,
                              last_chip_round, battle_count, area_mask,
                              nav_goal, ep_id))
            prev_target = target
            steps_in_page += 1
            episode_step += 1
        elif isinstance(ev, Swipe):
            pairs.append(Pair(ep.task, page, prev_target, steps_in_page,
                              last_changed, "swipe", ev.target, ev.x1, ev.y1,
                              last_ocr, ocr_miss_in_page, episode_step,
                              last_chip_round, battle_count, area_mask,
                              nav_goal, ep_id))
            prev_target = None
            steps_in_page += 1
            episode_step += 1
        elif isinstance(ev, OcrRead):
            last_ocr = ev.value
        elif isinstance(ev, OcrMiss):
            ocr_miss_in_page += 1
        elif isinstance(ev, ChipRead):
            last_chip_round = ev.round
        elif isinstance(ev, ClickOutcome):
            last_changed = ev.changed
        elif isinstance(ev, Recovery):
            last_changed = False  # recovery implies the preceding action failed
    return pairs
