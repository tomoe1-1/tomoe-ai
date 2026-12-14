"""Grandmaster Multi-Lineup Strategy Brain + Learned Value Critic for 百鬼棋局.

Key championship upgrades over OAS's 0%-1st-place baseline:
1. Dynamic Phase / HP / Realm / Archetype Economy Engine:
   - Zero-reserve in 善见城 (no-interest realm)!
   - Clean 50g interest scaling early-mid (R5-R12), NEVER hoarding 80-90g at Lv4!
   - R15 逢魔 & R17 符咒 power spikes (push Lv7/8, stabilize 2* cores)!
   - Survival ALL-IN when HP <= 35 or Top-3 showdown (R22+ / alive <= 3):
     drops reserve to 0g to hit 3* carries and Lv9/10 win conditions!
2. Exact Copy & Star Tracker:
   - Tracks board star copies (1*=1, 2*=3, 3*=9) + hand copies.
   - Huge priority boost for 2* pairs & 3* completions; stops buying at 3* and sells extras!
3. Early-Game Transition Workers (R1-R5):
   - Buys strong 1-2 cost pairs & frontline/fire openers to win-streak & preserve HP,
     smoothly replacing and selling them as real core units arrive.
4. Optimal Soul, Emblem, Discover, Grigri & Hyakki Selection:
   - Matches DPS souls to highest-star carries, fire souls to fire supports,
     tank souls to frontliners, emblems to non-matching units unlocking synergy tiers.
   - Scores Discover 3-choice popups instead of random choice!
5. Optional Learned Value Critic (trained via tools/chess_pro_train.py):
   - Adjusts roll vs level urgency smoothly from real + simulated game outcomes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional

import numpy as np

from chess_pro.catalog import (
    BOND_TIERS,
    LineupPlaybook,
    SOUL_BY_ROMAJI,
    UNIT_BY_ROMAJI,
    extract_bond_from_badge,
    get_playbook,
    preferred_slot_for_unit,
    score_grigri,
    should_refresh_grigri,
)
from chess_pro.policy_model import (
    ChessProPolicyValueNet,
    extract_buy_features,
    extract_econ_features,
    extract_value_features,
)
from chess_pro.vision import (
    DiscoverOption,
    GrigriOption,
    HandCard,
    ShopCard,
)

BOSS_ROUNDS = frozenset({9, 15, 21, 27, 33})
CRITIC_PATH = Path(__file__).resolve().parents[1] / "models" / "chess_pro" / "value_critic.npz"
_SHARED_POLICY_NET: Optional[ChessProPolicyValueNet] = None


def get_shared_policy_net(reload: bool = False) -> ChessProPolicyValueNet:
    global _SHARED_POLICY_NET
    if _SHARED_POLICY_NET is None:
        _SHARED_POLICY_NET = ChessProPolicyValueNet()
    elif reload:
        _SHARED_POLICY_NET.reload()
    return _SHARED_POLICY_NET


@dataclass
class BoardUnit:
    romaji: str
    slot: int
    star: int = 1
    souls: list[str] = field(default_factory=list)  # max 2 (souls or emblems)
    has_protect: bool = False
    is_worker: bool = False


class LearnedValueCritic:
    """Optional lightweight MLP/linear critic predicting expected rank [1..8]."""

    def __init__(self, path: Path = CRITIC_PATH) -> None:
        self.loaded = False
        self.W1 = self.b1 = self.W2 = self.b2 = self.mean = self.std = None
        if path.is_file():
            try:
                z = np.load(path, allow_pickle=False)
                self.W1, self.b1 = z["W1"], z["b1"]
                self.W2, self.b2 = z["W2"], z["b2"]
                self.mean, self.std = z["mean"], z["std"]
                self.loaded = True
            except Exception:
                self.loaded = False

    def predict_top1_prob(self, feat: np.ndarray) -> float:
        if not self.loaded:
            return 0.5
        x = (feat.astype(np.float64) - self.mean) / np.where(self.std < 1e-6, 1.0, self.std)
        h = np.maximum(0.0, x @ self.W1 + self.b1)
        logit = float(np.clip((h @ self.W2 + self.b2).reshape(-1)[0], -20.0, 20.0))
        return 1.0 / (1.0 + float(np.exp(-logit)))


class ChessBrain:
    """Stateful per-game Grandmaster decision engine for a target lineup."""

    def __init__(
        self,
        lineup_key: str = "arakawa",
        use_recommended_badge: bool = False,
        critic: Optional[LearnedValueCritic] = None,
        policy_mode: str = "hybrid",
        policy_net: Optional[ChessProPolicyValueNet] = None,
        realm_vote: str = "auto",
        auto_refresh_grigri: bool = True,
    ) -> None:
        self.playbook: LineupPlaybook = get_playbook(lineup_key)
        self.use_recommended_badge = bool(use_recommended_badge)
        self.critic = critic or LearnedValueCritic()
        self.policy_mode = policy_mode if policy_mode in ("rule", "hybrid", "neural") else "hybrid"
        self.policy_net = policy_net or get_shared_policy_net()
        self.realm_vote = str(realm_vote or "auto").strip() or "auto"
        self.auto_refresh_grigri = bool(auto_refresh_grigri)
        self.reset_game()

    def predict_win_prob(self) -> float:
        """Predict live P(1st Place) via trained ChessPro neural value head."""
        if self.policy_net.loaded:
            return self.policy_net.predict_win_prob(extract_value_features(self))
        return 0.5

    def reset_game(self) -> None:
        self.round_no: int = 1
        self.level: int = 1
        self.gold: int = 0
        self.exp_cur: int = 0
        self.exp_max: int = 4
        self.hp: int = 100
        self._last_hp_round: int = 0
        self._hp_drop_pending: Optional[int] = None
        self.alive_players: int = 8
        self.streak: int = 0  # +N = 连胜, -N = 连败
        self.realm: Optional[str] = None
        self.no_interest_realm: bool = False
        self.max_interest_gold: int = 50  # 50 default; 70 with 修行·小; 80 with 修行·大; 0 in 善见域
        self.exp_click_cost: int = 4  # 3 with 折上加折
        self.grigris_picked: list[str] = []
        # Tracked units on board: slot (1..12) -> BoardUnit
        self.board: dict[int, BoardUnit] = {}
        # Strict 2-equipment-slot ledger across ALL slots (1..12), including untracked carousel/auto-deployed units!
        self.slot_souls: dict[int, list[str]] = {}
        # Persistent per-slot ineligibility for emblems (unit already owns bond) & hakuzosu_protect!
        self.slot_emblem_ineligible: dict[int, set[str]] = {}
        self.slot_protect_ineligible: set[int] = set()
        self.protect_equipped_once: bool = False
        self.observed_board_count: int = 0
        self.observed_stars: dict[int, int] = {}
        self.goldfish_slot: Optional[int] = None
        # Tracked confirmed copies (board + hand + bought-minus-sold ledger) to prevent amnesia on auto-deploys!
        self.star_by_unit: dict[str, int] = {}
        self.hand_counts: Counter[str] = Counter()
        self._shop_bought_this_round: Counter[str] = Counter()
        self.owned_copies_ledger: Counter[str] = Counter()
        self.emblems_equipped: Counter[str] = Counter()
        self.observed_bonds: dict[str, int] = {}
        self.dynamic_roster: set[str] = set()
        self.sold_off_comp: set[str] = set()
        self.refreshes_this_round: int = 0
        self.last_round_reset: int = 0
        self._gold_drop_pending: Optional[int] = None
        self.stats = Counter()

    # --- State updates -------------------------------------------------------

    def set_realm(self, realm: Optional[str]) -> None:
        if realm:
            self.realm = realm
            self.no_interest_realm = realm in ("善见城", "善见域")
            if self.no_interest_realm:
                self.max_interest_gold = 0

    def record_grigri_picked(self, name: str) -> None:
        if not name:
            return
        clean = name.strip()
        self.grigris_picked.append(clean)
        if "修行·小" in clean or "修行小" in clean:
            if not self.no_interest_realm:
                self.max_interest_gold = max(self.max_interest_gold, 70)
        elif "修行·大" in clean or "修行大" in clean:
            if not self.no_interest_realm:
                self.max_interest_gold = max(self.max_interest_gold, 80)
        elif "折上加折" in clean:
            self.exp_click_cost = 3

    def interest_cap(self) -> int:
        return 0 if self.no_interest_realm else max(0, self.max_interest_gold // 10)

    def interest_for_gold(self, g: int) -> int:
        return min(self.interest_cap(), max(0, int(g)) // 10)

    @staticmethod
    def streak_bonus_gold(streak: int) -> int:
        a = abs(int(streak))
        if a >= 6:
            return 3
        if a >= 4:
            return 2
        if a >= 2:
            return 1
        return 0

    def update_hud(
        self,
        round_no: Optional[int] = None,
        gold: Optional[int] = None,
        level: Optional[int] = None,
        exp_cur: Optional[int] = None,
        exp_max: Optional[int] = None,
        hp: Optional[int] = None,
        alive_players: Optional[int] = None,
        streak: Optional[int] = None,
        in_shop: bool = False,
    ) -> None:
        prev_round = self.round_no
        same_round = round_no is None or round_no == prev_round
        if round_no is not None and 1 <= round_no <= 45:
            # Reject single-frame bogus round OCR jumps (e.g. R20 -> R55) while allowing fresh mid-game takeover!
            if self.round_no <= 1 or (round_no >= self.round_no and round_no - self.round_no <= 5) or (round_no < self.round_no and self.round_no - round_no <= 2):
                if round_no != self.last_round_reset:
                    self.refreshes_this_round = 0
                    self.last_round_reset = round_no
                self.round_no = round_no
        if gold is not None and gold >= 0:
            # 1) Inside the shop loop of the same round, you cannot sell cards — reject bogus upward OCR spikes (16->96)!
            # 2) Reject single-digit tens-clip drops (51->5, 65->5, 39->2):
            #    - Outside shop (not in_shop), you CANNOT spend gold (only earn/sell), so ANY 20+ -> <10 drop
            #      (same-round OR cross-round!) is a mid-animation OCR tens-digit clip!
            #    - Inside shop, every tap decrements self.gold immediately, so 30+ -> <10 in one frame is a clip!
            up_spike = (
                (in_shop and same_round and gold > self.gold + 15)
                or (self.round_no <= 3 and not self.no_interest_realm and gold > 35)
            )
            tens_clip = (
                (
                    not in_shop
                    and self.gold >= 20
                    and gold < 10
                    and (self.gold - gold) >= 20
                )
                or (in_shop and self.gold >= 30 and gold < 10 and (self.gold - gold) >= 25)
            )
            if not up_spike and not tens_clip:
                self.gold = gold
                self._gold_drop_pending = None
            elif tens_clip and not up_spike:
                # Two consecutive agreeing low-gold reads confirm real low gold (never trap brain.gold high!)
                if self._gold_drop_pending is not None and abs(gold - self._gold_drop_pending) <= 2:
                    self.gold = gold
                    self._gold_drop_pending = None
                else:
                    self._gold_drop_pending = gold
        if exp_cur is not None and exp_max is not None and exp_max > 0:
            self.exp_cur, self.exp_max = exp_cur, exp_max
            # Ground-truth S4 exp_max -> level bijection ({2:1, 6:2, 10:3, 18:4, 24:5, 36:6, 48:7, 66:8})!
            # Prevents '八阶' OCR-misreading as '九阶' and locking brain.level=9 forever!
            exp_lv = {2: 1, 6: 2, 10: 3, 18: 4, 24: 5, 36: 6, 48: 7, 66: 8}.get(exp_max)
            if exp_lv is not None:
                level = exp_lv
        if level is not None and 1 <= level <= 10:
            first_hud_level = not getattr(self, "_has_hud_level", False)
            plausible_stage = not (level >= 8 and self.round_no <= 14) and not (
                level >= 7 and self.round_no <= 11
            )
            max_step = 1 if self.level >= 6 else 2
            # Level is strictly monotonic during a match — reject transient OCR dips (e.g. 九阶->一阶)
            # AND reject sudden impossible OCR spikes (e.g. 七阶->九阶 in one frame at R19!).
            if plausible_stage and (
                first_hud_level
                or (
                    level >= self.level
                    and (level - self.level <= max_step or self.round_no <= 2)
                )
            ):
                self.level = level
                self._has_hud_level = True
        if hp is not None and 1 <= hp <= 100:
            # Anti-OCR-glitch guard: reject impossible >35 HP single-round drop, 1-digit clip (57->5, 35->1, 29->5),
            # AND impossible >15 HP upward spike (e.g. R17 25 HP -> R19 78 HP reading neighbor's row!),
            # while still allowing instant jumps on fresh takeover/tests!
            recent_tick = self._last_hp_round > 0 and (self.round_no - self._last_hp_round) <= 2
            glitch = (
                (recent_tick and (self.hp - hp > 35 or hp - self.hp > 15))
                or (self.round_no <= 12 and self.hp - hp > 40)
            )
            # v127: 1-digit HP tens-clip guard (fixes 2a2e6b R14 35->R15 1 & 5d29ca R20 29->R21 5!):
            # require 2 consecutive agreeing low-HP reads when dropping from >=20 straight to <10 (>=22 drop) pre-R22!
            hp_tens_clip = (
                recent_tick
                and self.round_no <= 21
                and self.hp >= 20
                and hp < 10
                and (self.hp - hp) >= 22
            )
            if not glitch and not hp_tens_clip:
                self.hp = hp
                self._last_hp_round = self.round_no
                self._hp_drop_pending = None
            elif hp_tens_clip and not glitch:
                if self._hp_drop_pending is not None and abs(hp - self._hp_drop_pending) <= 2:
                    self.hp = hp
                    self._last_hp_round = self.round_no
                    self._hp_drop_pending = None
                else:
                    self._hp_drop_pending = hp
        if alive_players is not None and 1 <= alive_players <= 8:
            # Anti-OCR-glitch guard: alive count cannot drop by >3 in one early/mid tick
            if not (self.round_no <= 16 and self.alive_players - alive_players > 3):
                self.alive_players = alive_players
        if streak is not None:
            self.streak = int(streak)

    def sync_board_stars(self, observed_stars: dict[int, int]) -> None:
        """Merge visually observed 1/2/3 stars into tracked board state."""
        if observed_stars:
            self.observed_stars = dict(observed_stars)
            self.observed_board_count = len(observed_stars)
        upgraded_slots: list[tuple[int, str, int]] = []
        for slot, star in observed_stars.items():
            if slot in self.board:
                unit = self.board[slot]
                if star > unit.star:
                    unit.star = star
                    upgraded_slots.append((slot, unit.romaji, star))
                self.star_by_unit[unit.romaji] = max(self.star_by_unit.get(unit.romaji, 0), unit.star)
                board_copies = sum(3 ** (u.star - 1) for u in self.board.values() if u.romaji == unit.romaji)
                min_copies = board_copies + self.hand_counts.get(unit.romaji, 0)
                if self.owned_copies_ledger[unit.romaji] < min_copies:
                    self.owned_copies_ledger[unit.romaji] = min_copies
        # v130: When a board unit visually merges up (1*->2* or 2*->3*), purge any lower-star duplicate
        # slot of the SAME romaji that vanished from a flat board scan (consumed by the star-up merge,
        # fixes 6c06ba R19-20 ghost s7:gashadokuro1* lingering after s5+s7 merged into s5:gashadokuro2*!).
        if upgraded_slots and len(observed_stars) >= 2:
            for up_slot, up_rom, up_star in upgraded_slots:
                for sl2, bu2 in list(self.board.items()):
                    if sl2 != up_slot and bu2.romaji == up_rom and bu2.star < up_star and sl2 not in observed_stars:
                        merged_souls = list(self.slot_souls.get(up_slot, self.board[up_slot].souls))
                        for s_old in self.slot_souls.get(sl2, bu2.souls):
                            if len(merged_souls) < 2 and s_old not in merged_souls:
                                merged_souls.append(s_old)
                        self.board[up_slot].souls = merged_souls
                        self.slot_souls[up_slot] = list(merged_souls)
                        self.board.pop(sl2, None)
                        self.slot_souls.pop(sl2, None)
                        self.slot_emblem_ineligible.pop(sl2, None)
        # Anti-stale-ledger clamp: if a unit is VISUALLY CONFIRMED 1* on board (in observed_stars),
        # has NO 2*/3* copy on board or in hand, and visible total copies <= 2, it is mathematically
        # impossible to own >=3 copies (3 copies auto-merge instantly into 2*!). Clamp stale ledger
        # so 1* core units are NEVER skipped in shop thinking they are already 2*!
        if observed_stars:
            confirmed_1star_roms: set[str] = set()
            for slot, star in observed_stars.items():
                if star == 1 and slot in self.board and self.board[slot].star == 1:
                    confirmed_1star_roms.add(self.board[slot].romaji)
            for rom in confirmed_1star_roms:
                if any(bu.romaji == rom and bu.star >= 2 for bu in self.board.values()):
                    continue
                hc = self.hand_counts.get(rom, 0)
                if hc >= 3:
                    continue
                bc = sum(3 ** (bu.star - 1) for bu in self.board.values() if bu.romaji == rom)
                vis_total = bc + hc
                if vis_total <= 2:
                    if self.owned_copies_ledger.get(rom, 0) >= 3:
                        self.owned_copies_ledger[rom] = min(2, vis_total)
                    if self.star_by_unit.get(rom, 0) == 2:
                        self.star_by_unit[rom] = 1

    def sync_hand(self, hand_cards: list[HandCard]) -> None:
        counts: Counter[str] = Counter()
        for c in hand_cards:
            if c.kind == "shikigami" and c.name:
                # Exact copy contribution: 1*=1, 2*=3, 3*=9!
                star = max(1, min(3, getattr(c, "star", 1)))
                counts[c.name] += 3 ** (star - 1)
                self.star_by_unit[c.name] = max(self.star_by_unit.get(c.name, 0), star)
                # CRITICAL INVARIANT: if a 3* copy sits in hand, any stale lower-star phantom in brain.board is FALSE!
                if star >= 3:
                    for sl, bu in list(self.board.items()):
                        if bu.romaji == c.name and bu.star < 3:
                            del self.board[sl]
        self.hand_counts = counts
        self._shop_bought_this_round.clear()
        for rom, hc in counts.items():
            bc = sum(3 ** (bu.star - 1) for bu in self.board.values() if bu.romaji == rom)
            if self.owned_copies_ledger[rom] < bc + hc:
                self.owned_copies_ledger[rom] = bc + hc

    def record_buy(self, romaji: Optional[str]) -> None:
        if not romaji:
            return
        self.owned_copies_ledger[romaji] += 1
        # Track in-shop purchases separately so live bench/under-pop checks stay exact until next sync_hand()!
        self._shop_bought_this_round[romaji] += 1
        # NEVER promote star_by_unit to 3 from buy ledger alone — a bounced buy can overcount by 1
        # and cause plan_bench_sells to sell our own 8-copy 3* chase right before merging!
        # 3* is ONLY confirmed visually via sync_board_stars() or sync_hand().
        if self.owned_copies_ledger[romaji] >= 3:
            self.star_by_unit[romaji] = max(self.star_by_unit.get(romaji, 0), 2)

    def record_sell(self, romaji: Optional[str], star: int = 1) -> None:
        if not romaji:
            return
        sold_copies = 3 ** (max(1, min(3, star)) - 1)
        self.owned_copies_ledger[romaji] = max(0, self.owned_copies_ledger[romaji] - sold_copies)
        if self._shop_bought_this_round.get(romaji, 0) > 0:
            rem_s = max(0, self._shop_bought_this_round[romaji] - sold_copies)
            if rem_s > 0:
                self._shop_bought_this_round[romaji] = rem_s
            else:
                self._shop_bought_this_round.pop(romaji, None)
        if romaji not in self.playbook.unit_map:
            self.sold_off_comp.add(romaji)

    def record_deploy(
        self,
        romaji: str,
        slot: int,
        is_worker: bool = False,
        star: Optional[int] = None,
        allow_duplicate: bool = False,
    ) -> None:
        carried_souls: list[str] = []
        carried_protect = False
        prev_here = self.board.get(slot)
        if prev_here is not None and prev_here.romaji == romaji:
            carried_souls = list(prev_here.souls)
            carried_protect = prev_here.has_protect
        eff_star = max(1, star if star is not None else self.star_by_unit.get(romaji, 1))
        # Remove if already tracked at another slot (unless explicitly tracking an auto-deployed duplicate!)
        if not allow_duplicate:
            for old_slot, u in list(self.board.items()):
                if u.romaji == romaji and old_slot != slot:
                    if not carried_souls and u.souls:
                        carried_souls = list(u.souls)
                        carried_protect = carried_protect or u.has_protect
                    self.slot_souls.pop(old_slot, None)
                    del self.board[old_slot]
        else:
            # v132: Even with allow_duplicate=True, enforce mathematical merge invariants so unit slot-shifts
            # NEVER clone impossible ghosts (fixes 4f0169 3x 2* komatsumaru & 6bf1e0 2x 2* ubume!):
            # (a) prune any same-romaji slot absent from a flat board scan,
            # (b) never allow >=3 copies of the same star (auto-merges!),
            # (c) never allow 2x 2*+ copies when ledger < 6 copies!
            has_flat_obs = len(self.observed_stars) >= 2
            other_same = [
                (old_slot, u) for old_slot, u in list(self.board.items())
                if u.romaji == romaji and old_slot != slot
            ]
            for old_slot, u in list(other_same):
                if has_flat_obs and old_slot not in self.observed_stars:
                    if not carried_souls and u.souls:
                        carried_souls = list(u.souls)
                        carried_protect = carried_protect or u.has_protect
                    self.slot_souls.pop(old_slot, None)
                    del self.board[old_slot]
                    other_same.remove((old_slot, u))
            same_star = [(sl_o, u_o) for sl_o, u_o in other_same if u_o.star == eff_star]
            over_cap_2star_clone = bool(
                eff_star >= 2
                and len(same_star) >= 1
                and self.owned_copies_ledger.get(romaji, 0) < 6
                and len(self.board) >= self.level
            )
            need_prune_star = len(same_star) >= 2 or over_cap_2star_clone
            if need_prune_star:
                same_star.sort(key=lambda item: (len(self.slot_souls.get(item[0], item[1].souls)), item[0]))
                drop_n = len(same_star) if over_cap_2star_clone else (len(same_star) - 1)
                for old_slot, u in same_star[:max(1, drop_n)]:
                    if not carried_souls and u.souls:
                        carried_souls = list(u.souls)
                        carried_protect = carried_protect or u.has_protect
                    self.slot_souls.pop(old_slot, None)
                    self.board.pop(old_slot, None)
        if prev_here is None or prev_here.romaji != romaji:
            # New/different unit on this slot starts with fresh 0/2 equipment unless carried above
            self.slot_souls.pop(slot, None)
            self.slot_emblem_ineligible.pop(slot, None)
            self.slot_protect_ineligible.discard(slot)
        self.board[slot] = BoardUnit(
            romaji=romaji,
            slot=slot,
            star=eff_star,
            is_worker=is_worker,
            souls=list(carried_souls[:2]),
            has_protect=carried_protect,
        )
        if carried_souls:
            self.slot_souls[slot] = list(carried_souls[:2])
        self.star_by_unit[romaji] = max(self.star_by_unit.get(romaji, 0), eff_star)
        # Only floor ledger by board_copies here — NEVER add potentially stale self.hand_counts
        # inside record_deploy() (otherwise deploying a 1* card from hand double-counts it as 2 copies,
        # then buying 1 more jumps ledger to 3 and skips the real 3rd copy for 2* forever!).
        board_copies = sum(3 ** (u.star - 1) for u in self.board.values() if u.romaji == romaji)
        if self.owned_copies_ledger[romaji] < board_copies:
            self.owned_copies_ledger[romaji] = board_copies
        # Invalidate pre-deploy sidebar bond snapshot so next decision never oscillates on stale counts!
        self.observed_bonds.clear()

    def record_recall(self, slot: int) -> None:
        removed = self.board.pop(slot, None)
        if removed is not None:
            still_has_byakuzou = any(bu.romaji == "yume_san_byakuzou" for bu in self.board.values())
            if removed.has_protect or (removed.romaji == "yume_san_byakuzou" and not still_has_byakuzou):
                self.protect_equipped_once = False
        # Reconcile emblems_equipped when an emblem-bearing unit leaves the board (sold or recalled)!
        old_items = set(self.slot_souls.pop(slot, [])) | (set(removed.souls) if removed is not None else set())
        for it in old_items:
            if "纹章" in it or "朱印" in it:
                bond = extract_bond_from_badge(it)
                if bond and self.emblems_equipped.get(bond, 0) > 0:
                    self.emblems_equipped[bond] -= 1
        self.slot_emblem_ineligible.pop(slot, None)
        self.slot_protect_ineligible.discard(slot)
        self.observed_bonds.clear()

    def record_soul_equipped(self, slot: int, item_name: str, is_emblem: bool = False) -> None:
        s_list = self.slot_souls.setdefault(slot, [])
        if item_name not in s_list and len(s_list) < 2:
            s_list.append(item_name)
        unit = self.board.get(slot)
        if unit is not None and item_name not in unit.souls and len(unit.souls) < 2:
            unit.souls.append(item_name)
        if is_emblem:
            bond = extract_bond_from_badge(item_name)
            if bond:
                self.emblems_equipped[bond] += 1

    def mark_slot_equips_full(self, slot: int) -> None:
        """Mark a board slot as holding 2/2 equipment (e.g. merged/carousel unit bounced a soul)."""
        s_list = self.slot_souls.setdefault(slot, [])
        idx = 0
        while len(s_list) < 2:
            tag = f"__full_{idx}__"
            if tag not in s_list:
                s_list.append(tag)
            idx += 1
        unit = self.board.get(slot)
        if unit is not None:
            idx = 0
            while len(unit.souls) < 2:
                tag = f"__full_{idx}__"
                if tag not in unit.souls:
                    unit.souls.append(tag)
                idx += 1

    def mark_slot_emblem_ineligible(self, slot: int, emblem_name: str) -> None:
        """Remember that `slot` bounced `emblem_name` (already has that bond or full) until unit changes."""
        bond = extract_bond_from_badge(emblem_name) or emblem_name
        self.slot_emblem_ineligible.setdefault(slot, set()).add(bond)

    def mark_slot_protect_ineligible(self, slot: int) -> None:
        """Remember that `slot` cannot receive 守护之印 (e.g. 白藏主 himself or already protected)."""
        self.slot_protect_ineligible.add(slot)

    # --- Inventory & Synergy queries -----------------------------------------

    def copies_owned(self, romaji: str) -> int:
        board_star = 0
        for u in self.board.values():
            if u.romaji == romaji:
                board_star = max(board_star, u.star)
        board_copies = 3 ** (board_star - 1) if board_star >= 1 else 0
        return max(board_copies + self.hand_counts.get(romaji, 0), self.owned_copies_ledger.get(romaji, 0))

    def is_on_board(self, romaji: str) -> bool:
        if any(bu.romaji == romaji for bu in self.board.values()):
            return True
        return self.owned_copies_ledger.get(romaji, 0) > self.hand_counts.get(romaji, 0)

    def is_lineup_unit(self, romaji: Optional[str]) -> bool:
        if not romaji:
            return False
        if romaji in self.playbook.unit_map or romaji in self.dynamic_roster:
            return True
        # Late-game S4 六道 / 5-cost high-power flex
        if self.level >= 8 and romaji in self.playbook.flex_cap_units:
            return True
        return False

    def update_observed_bonds(self, left_bonds: Optional[dict[str, int]]) -> None:
        if left_bonds:
            self.observed_bonds = dict(left_bonds)

    def active_bond_counts(self) -> Counter[str]:
        counts: Counter[str] = Counter(self.emblems_equipped)
        seen_units: set[str] = set()
        for bu in self.board.values():
            if bu.romaji in seen_units:
                continue
            seen_units.add(bu.romaji)
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            if u:
                for b in u.bonds:
                    counts[b] += 1
        # Merge ground-truth left-sidebar bonds (captures auto-deployed units too!)
        for b, cnt in self.observed_bonds.items():
            if cnt > counts.get(b, 0):
                counts[b] = cnt
        return counts

    def _bond_tier_value(self, bond: str, count: int) -> float:
        """Total combat value of having `count` pieces of `bond` given exact BOND_TIERS."""
        if count <= 0:
            return 0.0
        tiers = BOND_TIERS.get(bond, (2, 4, 6))
        # Highest activated tier <= count
        active = 0
        for t in tiers:
            if count >= t:
                active = t
        if active == 0:
            return 0.0
        is_primary = bond == self.playbook.primary_bond
        is_secondary = bond in self.playbook.secondary_bonds
        if tiers == (1,):
            return 55.0  # Unique 5-cost / 六道 1-piece trait
        if is_primary:
            return {2: 80.0, 3: 95.0, 4: 230.0, 5: 250.0, 6: 490.0, 8: 720.0, 9: 800.0}.get(active, active * 70.0)
        mult = 1.15 if is_secondary else 0.90
        base = {2: 65.0, 3: 75.0, 4: 185.0, 5: 200.0, 6: 350.0, 8: 480.0, 9: 520.0}.get(active, active * 45.0)
        return base * mult

    def synergy_breakpoint_gain(self, add_bonds: tuple[str, ...], base_bonds: Optional[Counter[str]] = None) -> float:
        """Exact marginal synergy value of adding +1 to each bond in `add_bonds` (huge on tier crossings!)."""
        if not add_bonds:
            return 0.0
        cur = base_bonds if base_bonds is not None else self.active_bond_counts()
        gain = 0.0
        for b in set(add_bonds):
            c0 = cur.get(b, 0)
            v0 = self._bond_tier_value(b, c0)
            v1 = self._bond_tier_value(b, c0 + 1)
            gain += max(0.0, v1 - v0)
            # Small stepping-stone credit if primary bond moves 1 step closer to 4/6/8
            if b == self.playbook.primary_bond and v1 == v0:
                tiers = BOND_TIERS.get(b, (2, 4, 6))
                if (c0 + 2) in tiers:
                    gain += 18.0
        return gain

    def synergy_loss_on_remove(self, rem_bonds: tuple[str, ...], base_bonds: Optional[Counter[str]] = None) -> float:
        """Exact synergy value LOST if a unique unit with `rem_bonds` leaves the board."""
        if not rem_bonds:
            return 0.0
        cur = base_bonds if base_bonds is not None else self.active_bond_counts()
        loss = 0.0
        for b in set(rem_bonds):
            c0 = cur.get(b, 0)
            if c0 <= 0:
                continue
            v0 = self._bond_tier_value(b, c0)
            v1 = self._bond_tier_value(b, c0 - 1)
            loss += max(0.0, v0 - v1)
        return loss

    def board_strength_summary(self) -> dict:
        units = list(self.board.values())
        n_units = max(len(units), self.observed_board_count)
        obs_2star = sum(1 for st in self.observed_stars.values() if st >= 2)
        obs_3star = sum(1 for st in self.observed_stars.values() if st >= 3)
        n_2star = max(sum(1 for u in units if u.star >= 2), obs_2star)
        n_3star = max(sum(1 for u in units if u.star >= 3), obs_3star)
        n_core = max(
            sum(1 for u in units if u.romaji in self.playbook.unit_map),
            sum(1 for rom in self.playbook.unit_map if self.is_on_board(rom)),
        )
        bonds = self.active_bond_counts()
        primary_cnt = bonds.get(self.playbook.primary_bond, 0)
        return {
            "n_units": n_units,
            "n_2star": n_2star,
            "n_3star": n_3star,
            "n_core": n_core,
            "primary_bond_count": primary_cnt,
            "bonds": dict(bonds),
        }

    def near_upgrade_units(self) -> list[tuple[str, int]]:
        """Return lineup units that are 1-2 copies away from 2* or 3*."""
        near = []
        for rom, plan in self.playbook.unit_map.items():
            copies = self.copies_owned(rom)
            if copies == 2:
                near.append((rom, 2))  # 1 away from 2*
            elif plan.chase_3star and 6 <= copies <= 8:
                near.append((rom, 3))  # 1-3 away from 3*
        return near

    # --- Dynamic Championship Economy Engine ---------------------------------

    def effective_archetype(self) -> str:
        """Dynamic archetype: 平安京 plays Fast-8 by default and switches to Lv7 reroll ONLY with 以伞为剑!"""
        if self.playbook.key == "pinganjing" and any("以伞" in gr for gr in self.grigris_picked):
            return "reroll7"
        return self.playbook.archetype

    def target_level_for_round(self) -> int:
        """Optimal level curve by lineup archetype (reroll6 / reroll7 / fast8 / fast9)."""
        r = self.round_no
        arch = self.effective_archetype()

        if arch == "reroll6":
            # 七角山 scales exponentially with total 3* count (3/4/5/6x 3*!):
            # Hold Lv6 (peak 40% 2-cost odds!) until 3x 3* hit, hold Lv7 until 4x 3* hit,
            # instead of burning 84g pushing Lv7->Lv8 at 2x 3* to field 1* fillers!
            board_3 = {
                u.romaji
                for u in self.board.values()
                if u.star >= 3 and self.playbook.unit_map.get(u.romaji) and self.playbook.unit_map[u.romaji].chase_3star
            }
            ledger_3 = {
                rom
                for rom, cnt in self.owned_copies_ledger.items()
                if cnt >= 9 and self.playbook.unit_map.get(rom) and self.playbook.unit_map[rom].chase_3star
            }
            n3 = len(board_3 | ledger_3)
            if r <= 4:
                return 3
            if r <= 7:
                return 5
            if r <= 12:
                return 6
            if self.playbook.key == "qijiaoshan":
                # Scale multi-3* at Lv6/Lv7, then transition cleanly once 2x 3* hit at R17+ (fixes 13ee38 Lv6 R19 #7!)
                # so we unlock 5-cost 寻森小鹿男 & 言灵 at Lv8/Lv9 instead of capping out at Lv6!
                if n3 >= 5 or (n3 >= 4 and r >= 22) or r >= 24:
                    return 9
                if n3 >= 4 or (n3 >= 3 and r >= 19) or r >= 21:
                    return 8
                if n3 >= 3 or (n3 >= 2 and r >= 17) or r >= 19 or (r >= 17 and self.hp <= 32 and n3 == 0):
                    return 7
                return 6
            if n3 >= 3 or r >= 21:
                return 9
            if (n3 >= 2 and r >= 17) or r >= 19:
                return 8
            if n3 >= 2 or r >= 17 or (r >= 15 and self.hp <= 42) or (r >= 15 and self.hp <= 46 and n3 == 0):
                return 7
            return 6

        if arch == "reroll7":
            # Push 7 cleanly by R11-12, slow-roll for 3* 2/3-cost cores (e.g. 以伞为剑 姑获鸟/花鸟卷) through R18,
            # then immediately transition Lv8 -> Lv9 instead of getting stuck between Lv7 and Lv8 (fixes b43cc4)!
            n3 = sum(1 for u in self.board.values() if u.star >= 3)
            if r <= 4:
                return 3
            if r <= 6:
                return 4
            if r <= 8:
                return 5
            if r <= 10:
                return 6
            if r <= 14:
                return 7
            if n3 >= 2 or (n3 >= 1 and r >= 21) or r >= 23:
                return 9
            if n3 >= 1 or r >= 19 or (r >= 17 and self.hp <= 36):
                return 8
            return 7

        # fast8 / fast9 (冥府 / 海国 / 寒霜 / 大江山 / 平安京 / 狐妖 / 流火 / 六道)
        # Stabilize Lv8 through R18-R19, THEN push Lv9 once rich (>= 46g) or stabilized or R21+!
        # Never stay trapped at Lv8 with 60-75g while the lobby caps Lv9 legendaries!
        if r <= 3:
            return 3
        if r <= 5:
            return 4
        if r <= 7:
            return 5
        if r <= 9:
            return 6
        if r <= 15:
            return 7
        if r <= 18:
            # High-roll econ spike (e.g. 金运·大吉 104g at R17 Lv8): unlock Lv9 immediately with >=30g left
            # so 5-cost carries (雪御前/言灵/月读) roll at 3x higher odds instead of burning 44 rolls at Lv8!
            if r >= 17 and self.level == 8 and self.gold >= 96 and self.hp >= 42:
                return self.playbook.final_level
            return 8
        s = self.board_strength_summary()
        pb_tiers = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
        target_pb = 6 if 6 in pb_tiers else (5 if 5 in pb_tiers else (pb_tiers[-1] if pb_tiers else 6))
        primary_solid = (target_pb < 4) or (s["primary_bond_count"] >= min(5, target_pb))
        # Do NOT burn 66g rushing Lv9 at R21-24 with an un-upgraded 1* board (e.g. only 3x 2* & 3/6 primary)!
        # Stabilize at Lv8 (roll for 2* 4/5-cost carries & 5/6 primary bond) first, then cap Lv9 cleanly!
        lv8_ready = (
            (primary_solid and s["n_2star"] >= 4)
            or (s["n_2star"] >= 5 and self.hp >= 40)
            or (r >= 21 and self.hp >= 36 and s["n_2star"] >= 4)
            or s["n_3star"] >= 1
            or (
                self.gold >= 52
                and r >= 20
                and (s["n_2star"] >= 4 or (self.gold >= 60 and self.exp_cur >= 36))
            )
            or (r >= 23 and self.hp >= 22 and s["n_2star"] >= 6)
            or (r >= 24 and self.hp >= 36 and self.gold >= 30)
        )
        if lv8_ready:
            return self.playbook.final_level
        return 8

    def gold_reserve(self) -> int:
        """Dynamic gold reserve: STRICT 50g max interest (or 70/80g on 修行) through mid-late game,
        spending ONLY excess interest above 50g to level up (升阶) & slow-roll, and ALL-IN only
        in true survival (hp <= 26) or true R23+ endgame!
        """
        if self.no_interest_realm:
            return 0  # 善见城/善见域 has NO interest — spend every gold!

        r = self.round_no
        hp = self.hp
        alive = self.alive_players
        # Only hoard above 50g for 修行·小(70)/修行·大(80) while healthy (hp >= 62);
        # never bleed out on a 9-loss streak holding 76g!
        cap_gold = self.max_interest_gold if hp >= 62 else min(50, self.max_interest_gold)
        near = self.near_upgrade_units()

        # 1. TRUE SURVIVAL / FINAL SHOWDOWN ALL-IN — never die with 50 gold!
        # Require r >= 22 for alive <= 2 so a mid-game OCR flicker NEVER wipes 50g interest!
        if hp <= 26 or (alive <= 2 and r >= 22):
            return 0
        if hp <= 36 or (alive <= 3 and r >= 23):
            return 10 if (self.level < self.playbook.final_level and not near) else 0

        # 2. True endgame (R23+): spend down to finish 3* carries & Lv9!
        if r >= 24:
            return 0
        if r >= 22:
            return 20 if self.level < self.playbook.final_level else 10

        # 3. Mid-Late game (R15-21): HOLD MAX INTEREST (50g / 70g) when healthy (hp > 38)!
        #    Spend ONLY excess gold ABOVE cap_gold to push Lv7 -> Lv8 -> Lv9 & slow-roll!
        #    Exception A: R19+ with hp <= 46 and still stuck <= Lv7 -> drop reserve to 30g to hit Lv8 immediately!
        #    Exception B: fast8/fast9 ALREADY at Lv8 in R19-21 (or hp <= 48) with unstabilized board ->
        #    roll down to 30g (20g if hp <= 44) to hit 6/6 synergy & 2* 4/5-cost carries instead of dying with 46g!
        if 15 <= r <= 21:
            if hp <= 38 or (r >= 19 and hp <= 46 and self.level < 8):
                return 30
            if (
                self.level >= 8
                and self.effective_archetype() in ("fast8", "fast9")
                and (r >= 17 or hp <= 38 or (r >= 15 and hp <= 46))
            ):
                s = self.board_strength_summary()
                actual_board = max(len(self.board), self.observed_board_count)
                if 0 < actual_board < self.level and hp <= 48:
                    return 10
                prim_tiers = BOND_TIERS.get(self.playbook.primary_bond, (1,))
                prim_target = max(t for t in prim_tiers if t <= 6) if any(t <= 6 for t in prim_tiers) else prim_tiers[-1]
                prim_low = min(4, prim_target)
                # Once Lv8 board is ALREADY stabilized at R19+ with healthy HP (>=42) and 4+ 2* (with >=5/6 primary or 5+ 2*),
                # STOP rolling away gold down to 30g at Lv8 — hold 50g interest so excess immediately fuels Lv9 (7/7 Top-2s hit Lv9)!
                lv8_econ_ready = (
                    r >= 19
                    and hp >= 42
                    and (
                        (s["n_2star"] >= 4 and s["primary_bond_count"] >= min(5, prim_target))
                        or (
                            s["n_2star"] >= 5
                            and (prim_target < 6 or self.playbook.key == "liudao" or s["primary_bond_count"] >= 4)
                        )
                        or s["n_3star"] >= 1
                    )
                )
                if lv8_econ_ready:
                    return cap_gold
                if s["primary_bond_count"] < prim_target or s["n_2star"] < 4:
                    # Never hoard 30g on a 1* paper board at Lv8 (e.g. b86851 liudao R17/R19 1x 2* -> -40 HP!):
                    # roll down to 10g at R19+ (or 20g at R17-18 when <=1x 2*) to stabilize 2* carries immediately!
                    if r >= 19 and actual_board >= 6 and s["n_2star"] <= 2:
                        return 10
                    if r >= 17 and actual_board >= 6 and s["n_2star"] <= 1:
                        return 20
                    if r >= 19 and hp <= 48 and actual_board >= 6 and prim_low >= 2 and 0 < s["primary_bond_count"] < prim_low:
                        return 10
                    return 20 if hp <= 38 else 30
            if self.streak >= 4 and self.level < self.playbook.final_level:
                # Defending 4+ win streak (+3g/turn): allow 10g dip only for exact level-up!
                return max(40, cap_gold - 10)
            return cap_gold

        # 4. Mid game (R10-14): strict 50g max interest!
        if 10 <= r <= 14:
            if hp <= 42:
                return 30
            if self.streak >= 3:
                return max(40, cap_gold - 10)
            return cap_gold

        # 5. Early game (R1-9): sprint cleanly to 50g max interest!
        if r <= 4:
            return 10 if self.streak >= 3 else 20
        if self.streak >= 3:
            return max(40, cap_gold - 10)
        return cap_gold

    def decide_economy_action(self, free_refresh: int = 0) -> str:
        """Economy policy: supports 'rule', 'hybrid' (small-model + safety), and 'neural' (pure small-model)."""
        if self.policy_mode == "rule" or not self.policy_net.loaded:
            return self._decide_economy_rule(free_refresh=free_refresh)

        # Level-up ALWAYS takes priority over free_refresh so free refreshes roll at the higher level's 4/5-cost odds!
        if free_refresh > 0:
            if self._decide_economy_rule(free_refresh=0) == "level_up":
                return "level_up"
            return "free_refresh"

        probs = self.policy_net.predict_economy_probs(extract_econ_features(self))
        can_level = self.level < self.playbook.final_level and self.gold >= self.exp_click_cost
        all_in_now = self.hp <= 26 or self.round_no >= 24 or (self.alive_players <= 2 and self.round_no >= 22)
        can_refresh = self.gold >= 2 and self.refreshes_this_round < (30 if all_in_now else 12) and self.round_no >= 5

        if self.policy_mode == "neural":
            filtered = {
                "stop": probs["stop"],
                "level_up": probs["level_up"] if can_level else -1.0,
                "refresh": probs["refresh"] if can_refresh else -1.0,
            }
            choice = max(filtered.items(), key=lambda kv: kv[1])[0]
            # Survival ALL-IN override: never let pure neural die holding unspent gold.
            if choice == "stop" and (
                self.hp <= 30 or (self.alive_players <= 2 and self.round_no >= 22)
            ):
                if can_refresh and self.gold >= 10 and self.refreshes_this_round < 12:
                    return "refresh"
                if can_level and self.gold >= 14:
                    return "level_up"
                if can_refresh and self.gold >= 6 and self.refreshes_this_round < 10:
                    return "refresh"
            return choice

        # Hybrid mode: combine rule safety invariants with trained neural policy + value critic!
        rule_act = self._decide_economy_rule(free_refresh=0)
        best_nn, best_p = max(probs.items(), key=lambda kv: kv[1])
        if best_nn == rule_act:
            return rule_act

        # Enforce hard 50g-interest safety invariants through R20 while healthy (hp > 42 and reserve >= 50)
        strict_interest_nn = (
            (not self.no_interest_realm)
            and self.round_no <= 20
            and self.hp > 42
            and self.gold_reserve() >= min(50, self.max_interest_gold)
        )
        if best_nn == "refresh":
            # v130: NEVER let hybrid NN refresh hijack Priority-1 level_up (fixes b89028 #2 R26 qijiaoshan
            # stuck at Lv7 for 7 straight rounds R17-R23 with 73g/78g/58g because stale NN weights overrode level_up!).
            if not can_refresh or rule_act == "level_up" or self.gold < self.gold_reserve() + 2:
                return rule_act
            if strict_interest_nn and self.interest_for_gold(self.gold - 2) < self.interest_for_gold(self.gold):
                return rule_act
            if best_p >= 0.72:
                return "refresh"
        elif best_nn == "level_up":
            exp_needed_nn = max(0, self.exp_max - self.exp_cur)
            clicks_nn = (exp_needed_nn + 3) // 4 if exp_needed_nn > 0 else 1
            gold_to_lv_nn = clicks_nn * self.exp_click_cost
            lvl_floor_nn = self.level_up_floor(clicks_nn)
            eff_cap_nn = self.max_interest_gold if self.hp >= 62 else min(50, self.max_interest_gold)
            # NEVER let neural head pump partial gold into an unreachable level-up at critical HP (<=34),
            # force leveling past target_level_for_round(), or dip below the 50g interest line when healthy!
            if (
                not can_level
                or self.level >= self.target_level_for_round()
                or self.gold < max(self.gold_reserve(), lvl_floor_nn) + self.exp_click_cost
                or (self.hp <= 34 and self.gold < gold_to_lv_nn)
                or (self.level >= 8 and self.gold < gold_to_lv_nn and self.gold - self.exp_click_cost < eff_cap_nn)
            ):
                return rule_act
            if (
                strict_interest_nn
                and self.gold - gold_to_lv_nn < lvl_floor_nn
                and self.gold - self.exp_click_cost < eff_cap_nn
            ):
                return rule_act
            if (
                self.playbook.archetype == "reroll6"
                and self.level == 6
                and self.board_strength_summary()["n_3star"] < 2
                and self.round_no <= 16
                and self.hp > 42
            ):
                return rule_act
            if strict_interest_nn and self.interest_for_gold(self.gold - self.exp_click_cost) < self.interest_for_gold(self.gold):
                return rule_act
            if best_p >= 0.72:
                return "level_up"
        elif (
            best_nn == "stop"
            and best_p >= 0.80
            and self.hp > 48
            and self.round_no <= 18
            and self.gold < self.max_interest_gold + 2
            and rule_act != "level_up"
            and not (rule_act == "refresh" and self.level >= 8 and self.gold_reserve() <= 30)
        ):
            # Never override rule_act=='level_up' (preserves anti-Lv3-trap & 1-click exact finish!),
            # excess zero-interest gold (>= 52g), Lv8 transition rolldown (reserve <= 30g), or R19+ Lv8/Lv9!
            return "stop"
        return rule_act

    def level_up_floor(self, clicks_to_level: int) -> int:
        """Exact gold floor permitted when buying EXP so brain and runner ALWAYS stay in sync.
        Strictly preserves the 50g max-interest line while healthy (hp > 42), dipping below 50g
        only for R17+ exact Lv8 spike, low HP, hot 3+ win streak, or R21+ stabilized Lv9 cap!"""
        reserve = self.gold_reserve()
        if self.no_interest_realm:
            return 0
        r = self.round_no
        g = self.gold
        lv = self.level
        cap_gold = self.max_interest_gold if self.hp >= 62 else min(50, self.max_interest_gold)
        exp_cost = self.exp_click_cost
        gold_to_level = max(1, clicks_to_level) * exp_cost
        target_lv = self.target_level_for_round()
        summary = self.board_strength_summary()

        # 1. Fast-8 / Fast-9 S4 spike: keep STRICT 50g through R16 when healthy (hp > 42);
        #    at R17+ allow clean exact Lv8 finish down to 30g (or 20g when low HP <= 38)!
        #    Never suicide Lv7->Lv8 at R16 with <=1x 2* leaving <16g to roll (87b655 R16 0x2* -> 5g!).
        if (self.effective_archetype() in ("fast8", "fast9") or (self.effective_archetype() == "reroll7" and target_lv >= 8)) and lv == 7:
            # v131: Never suicide Lv7->Lv8 at R15-R16 with <=2x 2* leaving <16g to roll (fixes 916cba liudao #7
            # dumping 50g->6g at R16 HP=32 with 2x2* and 87b655 R16 0x2* -> 5g!).
            min_lv8_roll = 16 if (r <= 16 and summary["n_2star"] <= 2) else 0
            if self.hp <= 38 and r >= 16 and g - gold_to_level >= max(16, min_lv8_roll):
                floor_low = 16 if (r >= 17 and g - gold_to_level < 20) else 20
                return max(min_lv8_roll, min(reserve, floor_low))
            if self.playbook.key == "hanshuang" and r >= 17 and g - gold_to_level >= 20:
                return min(reserve, 20)
            if r >= 17 and g - gold_to_level >= 30:
                return min(reserve, 30)
            if r >= 18:
                return min(reserve, 30)
            if min_lv8_roll > 0:
                return max(reserve, min_lv8_roll)
        # 2. Healthy Lv8 -> Lv9 cap push at R20+ once Lv8 board is stabilized!
        #    At R24+ (or R22+ with >=8g left), FINISH Lv9 immediately instead of sitting at 48/66 & rolling to 0!
        prim_tiers_lv9 = BOND_TIERS.get(self.playbook.primary_bond, (1,))
        prim_stab_req = min(
            6,
            max(t for t in prim_tiers_lv9 if t <= 6) if any(t <= 6 for t in prim_tiers_lv9) else prim_tiers_lv9[-1],
        )
        # v131: Require >=4x 2* (or >=1x 3*) before draining Lv8 gold into Lv9 (fixes 7d1e18 R1-雪御前 86 HP
        # dream hanshuang & 09a577 dajiangshan dumping 60g into Lv9 at R21 with only 3x2* and 0 Lv8 rolls!).
        lv8_stabilized = (
            summary["n_2star"] >= 4
            or summary["n_3star"] >= 1
        )
        if lv == 8 and target_lv >= 9 and r >= 20 and lv8_stabilized:
            if r >= 24 and g >= gold_to_level:
                return 0
            if r >= 23 and self.hp >= 22 and summary["n_2star"] >= 6 and clicks_to_level <= 12:
                # v129: Stabilized 6+x2* Lv8 board at R23+ (fixes 7a0aa7 #2 R34 haiguo wasting 156g on 78 Lv8 rolls
                # at 31 HP with 8x2*!): push Lv9 cleanly instead of rolling infinitely at Lv8!
                return 0 if r >= 24 else min(reserve, 8)
            if r >= 22 and self.hp >= 35 and g - gold_to_level >= 8:
                return min(reserve, 8)
            if r >= 21 and self.hp >= 36 and g >= 24:
                return min(reserve, 20)
            if r >= 20 and self.hp >= 42 and g - gold_to_level >= 30:
                return min(reserve, 30)
        # 3. Stuck below Lv8 at R19+ -> drop floor to 30g
        if r >= 19 and lv < 8:
            return min(reserve, 30)
        # 4. Anti-Lv3-trap emergency tempo (R08-R09): ONLY when stuck at Lv3 at R08-R09 AND either
        #    keeping >=40g or bleeding hard (hp<=68, keeping >=30g) — clicks<=3 covers 0/10 EXP on boss R09!
        if 8 <= r <= 9 and lv == 3 and lv < target_lv and clicks_to_level <= 3:
            if g - gold_to_level >= 40:
                return min(reserve, 40)
            if self.hp <= 68 and g - gold_to_level >= 30:
                return min(reserve, 30)
        # 5. Hot win-streak tempo push (3+ streak) or bleeding midgame exact finish (hp <= 48, or R10+ loss streak hp <= 58):
        #    allow 10g dip to 40g ONLY when finishing the level immediately so we stay on lobby tempo & save 20+ HP!
        if (
            (self.streak >= 3 or self.hp <= 48 or (self.hp <= 58 and self.streak <= -4 and r >= 10))
            and r <= 16
            and lv < target_lv
            and lv < self.playbook.final_level
            and g - gold_to_level >= max(40, cap_gold - 10)
        ):
            return min(reserve, max(40, cap_gold - 10))
        # 6. 1-click exact midgame level finish (R10-R16): never stop 1 click (3g) short of Lv6/Lv7 at 50-51g
        #    and lose -12 HP playing 5v6 (fb7f14/8df9d2/784869 R11!); verified +5% Top-4 & +5% Focus Top-2!
        if (
            10 <= r <= 16
            and clicks_to_level == 1
            and lv < target_lv
            and lv < self.playbook.final_level
            and g - exp_cost >= 47
        ):
            return min(reserve, 47)
        return reserve

    def _decide_economy_rule(self, free_refresh: int = 0) -> str:
        """Balance 50g max interest, 升阶 (level-up) priority BEFORE refresh/buy, streaks & disciplined rolling!"""
        r = self.round_no
        g = self.gold
        lv = self.level
        cap_gold = self.max_interest_gold
        reserve = self.gold_reserve()
        target_lv = self.target_level_for_round()
        summary = self.board_strength_summary()
        near = self.near_upgrade_units()

        exp_cost = self.exp_click_cost
        exp_needed = max(0, self.exp_max - self.exp_cur)
        clicks_to_level = (exp_needed + 3) // 4 if exp_needed > 0 else 1
        gold_to_level = clicks_to_level * exp_cost

        # Strict interest-breakpoint preservation whenever hp > 42 and r <= 21
        strict_interest = (not self.no_interest_realm) and r <= 21 and self.hp > 42
        healthy_loss_streak = (not self.no_interest_realm) and self.streak <= -2 and r <= 10 and self.hp >= 55
        hot_win_streak = self.streak >= 3 and r <= 16

        # Disciplined refresh cap per round: allow slow-roll comps to actually spend >50g excess at target level!
        eff_arch = self.effective_archetype()
        eff_roll_lv = 7 if eff_arch == "reroll7" else self.playbook.target_roll_level
        is_at_reroll_lv = (
            (eff_arch == "reroll6" and lv == self.playbook.target_roll_level)
            or (eff_arch == "reroll7" and lv == 7)
        )
        if r <= 5:
            max_rolls = 0
        elif r <= 14:
            max_rolls = 6 if is_at_reroll_lv else 3
        elif r <= 21 and self.hp > 38:
            max_rolls = 8 if (is_at_reroll_lv or lv >= 8) else 5
        elif self.hp <= 26 or r >= 24 or (self.alive_players <= 2 and r >= 22):
            max_rolls = 30  # Survival / final-showdown ALL-IN: NEVER die holding 20g+ due to roll cap!
        else:
            max_rolls = 14

        can_roll = self.refreshes_this_round < max_rolls and g >= reserve + 2
        if healthy_loss_streak:
            can_roll = False
        # At Lv8/Lv9, NEVER spend 2g to refresh from 5-6g down to 3-4g (cannot afford a 5-cost main carry!)
        # unless we are 1 hit from death (HP <= 12 when still needing a 5-cost P1 carry, else HP <= 20)!
        needs_5cost_p1 = any(
            up.priority == 1
            and UNIT_BY_ROMAJI.get(up.romaji) is not None
            and UNIT_BY_ROMAJI[up.romaji].cost >= 5
            and self.star_by_unit.get(up.romaji, 0) < 2
            for up in self.playbook.units
        )
        min_5g_guard_hp = 12 if needs_5cost_p1 else 20
        if lv >= 8 and 5 <= g <= 6 and self.hp > min_5g_guard_hp and not self.no_interest_realm:
            can_roll = False

        # Early R1-R4: NEVER pay to refresh; only level in 善见域 or 3+ win streak with exact level-up!
        if r <= 4:
            if lv < target_lv and g >= gold_to_level:
                if self.no_interest_realm or (hot_win_streak and g - gold_to_level >= 10):
                    return "level_up"
                if g - gold_to_level >= 20 and self.interest_for_gold(g - gold_to_level) == self.interest_for_gold(g):
                    return "level_up"
            return "free_refresh" if free_refresh > 0 else "stop"

        wants_level = lv < target_lv and lv < self.playbook.final_level
        # v119: When reroll6 (七角山) ALREADY hit >=2x 3* & >=5x 2*+ at Lv6, pushing Lv7 (+1 unit + 5g odds)
        # is the #1 power spike — NEVER trap it at Lv6 rolling 0g just because HP <= 34 (fixes 378e7d 4x3* & 8b6849!).
        qjs_lv6_escape = bool(
            (eff_arch == "reroll6" or self.playbook.key == "qijiaoshan")
            and lv == 6
            and target_lv >= 7
            and summary["n_3star"] >= 2
            and summary["n_2star"] >= 5
        )
        # v129: Stabilized 6+x2* Lv8 board at R23+ with HP>=22 (not 1-hit from death) MUST unlock Lv9 instead of
        # burning 156g on 78 fruitless Lv8 rolls (fixes 7a0aa7 #2 R34 haiguo at 31 HP with 8x2*!).
        lv9_stab_escape = bool(
            lv == 8
            and target_lv >= 9
            and r >= 23
            and self.hp >= 22
            and summary["n_2star"] >= 6
            and clicks_to_level <= 12
        )
        # Survival unreachable-level guard: when HP <= 34 (1-2 losses from death) and we CANNOT afford
        # the full level-up this turn, NEVER pump partial gold into an empty exp bar — roll for power instead!
        if self.hp <= 34 and g < gold_to_level and not qjs_lv6_escape and not lv9_stab_escape:
            wants_level = False
        # Emergency roll ONLY when truly critical HP <= 30 with weak board — EXCEPT on fast8/fast9 at Lv7
        # when we can cleanly afford Lv8 + >=12g to roll 4/5-cost carries instead of wasting 50g rolling at Lv7!
        can_spike_lv8 = (
            self.effective_archetype() in ("fast8", "fast9")
            and lv == 7
            and g >= gold_to_level + 12
        )
        can_spike_lv9 = (
            self.effective_archetype() in ("fast8", "fast9")
            and lv == 8
            and target_lv >= 9
            and g >= gold_to_level + 12
        )
        can_spike_now = can_spike_lv8 or can_spike_lv9 or qjs_lv6_escape
        critical_survival = (
            (self.hp <= 22 and not can_spike_now)
            or (
                self.hp <= 30
                and summary["n_2star"] < max(2, lv - 4)
                and lv >= 6
                and not can_spike_now
            )
        )

        # PRIORITY 1: 升阶 (LEVEL-UP) FIRST — BEFORE FREE/PAID REFRESH!
        # Leveling up first unlocks higher-cost 4/5-cost shop odds AND keeps excess gold strictly above 50g!
        if wants_level and not critical_survival:
            lvl_floor = self.level_up_floor(clicks_to_level)
            # Reroll hold guard: keep reroll6 at Lv6 (and 七角山 at Lv6->3x3* & Lv7->4x3*!) / reroll7 (以伞为剑) at Lv7!
            is_qjs = self.playbook.key == "qijiaoshan"
            if is_qjs:
                req_3star = 3 if lv == 6 else (4 if lv == 7 else 5)
                max_hold_r = 19 if lv == 6 else 22
                min_hold_hp = 28
            else:
                req_3star = 2 if self.playbook.archetype == "reroll6" else 1
                max_hold_r = 16 if self.playbook.archetype == "reroll6" else 18
                min_hold_hp = 42 if self.playbook.archetype == "reroll6" else 32
            wants_reroll_hold = eff_arch in ("reroll6", "reroll7")
            at_hold_lv = (lv in (6, 7)) if is_qjs else (lv == eff_roll_lv)
            reroll_hold = (
                wants_reroll_hold
                and at_hold_lv
                and summary["n_3star"] < req_3star
                and r <= max_hold_r
                and self.hp > min_hold_hp
            )
            if not reroll_hold:
                # 1a. Complete FULL level-up while keeping >= lvl_floor (strictly >= 50g when healthy through R16!)
                if g - gold_to_level >= lvl_floor:
                    return "level_up"
                # 1b. Spend excess gold strictly above partial_floor for partial EXP clicks that do NOT finish
                #     a level-up! Through R18 keep eff_cap (50g) when healthy, EXCEPT:
                #     - At R22+ when lv < 8 and reserve already dropped below 50g -> NEVER let refresh outbid level_up
                #       (fixes 2cfb4c R19-R28 74 HP +8 streak 3x3* trapped at Lv7 forever!).
                #     - On reroll7 at Lv7 once R19+ or 1+ 3* hit -> push cleanly down to lvl_floor (30g) into Lv8!
                eff_cap = cap_gold if self.hp >= 62 else min(50, cap_gold)
                if qjs_lv6_escape:
                    partial_floor = min(lvl_floor, reserve)
                elif lv9_stab_escape:
                    partial_floor = 0 if r >= 24 else min(lvl_floor, 8)
                elif lv >= 8 and not self.no_interest_realm:
                    partial_floor = max(20, lvl_floor) if (r >= 21 and lvl_floor < eff_cap) else eff_cap
                elif lv < 8 and not self.no_interest_realm and r >= 22 and reserve < eff_cap:
                    partial_floor = min(lvl_floor, reserve)
                elif lv == 7 and not self.no_interest_realm and eff_arch == "reroll7" and (r >= 19 or summary["n_3star"] >= 1):
                    partial_floor = min(eff_cap, lvl_floor)
                else:
                    # v125: Never dump gold below 50g into unreachable partial EXP clicks (fixes 2d97b0 R17
                    # burning 60g->20g and stopping at 44/48 EXP 1 click short of Lv8 with 0 rolls!).
                    partial_floor = eff_cap
                if g >= partial_floor + exp_cost and (not healthy_loss_streak or g >= eff_cap + 8):
                    return "level_up"

        # PRIORITY 2: Win-streak tempo push (3+ win streak -> finish exact level-up to stay undefeated!)
        if hot_win_streak and lv < min(self.playbook.final_level, target_lv + 1) and g - gold_to_level >= max(40, cap_gold - 10):
            return "level_up"

        # Fast-8/9 R15 Lv7 spike when rich & bleeding (e.g. R15 Lv7 G=68 HP=35 -> push Lv8 BEFORE free rolls!)
        # v131: Require >=2x 2* (or >=32g roll gold left!) so a paper 1x2* board (5c7ff6 R15 -> 19g) stabilizes first!
        if (
            r == 15
            and lv == 7
            and eff_arch in ("fast8", "fast9")
            and self.hp <= 42
            and (summary["n_2star"] >= 2 or g >= gold_to_level + 32)
            and g >= gold_to_level + 16
        ):
            return "level_up"

        # Free refresh runs AFTER priority level-up so free rolls benefit from higher-level 4/5-cost shop odds!
        if free_refresh > 0:
            return "free_refresh"

        # PRIORITY 3: Disciplined rolling (ONLY above reserve / 50g max interest unless critical survival!)
        if can_roll:
            roll_keeps_interest = self.interest_for_gold(g - 2) == self.interest_for_gold(g)
            # Slow-roll at eff_roll_lv (or Lv8/Lv9), keeping 50g interest intact when healthy!
            if lv >= eff_roll_lv:
                # Only push Lv9 (from Lv7/8+) over rolling if board is ACTUALLY stabilized;
                # NEVER prematurely skip Lv6->Lv7->Lv8 on 七角山 while hunting 3rd/4th/5th 3*!
                if self.playbook.key == "qijiaoshan" and eff_arch == "reroll6":
                    lv8_ready_for_9 = (summary["n_3star"] >= 4 if lv == 7 else summary["n_3star"] >= 5) or r >= 23
                else:
                    prim_tiers_lv9 = BOND_TIERS.get(self.playbook.primary_bond, (1,))
                    prim_lv9_req = min(
                        5,
                        max(t for t in prim_tiers_lv9 if t <= 6) if any(t <= 6 for t in prim_tiers_lv9) else prim_tiers_lv9[-1],
                    )
                    lv8_ready_for_9 = (
                        (summary["primary_bond_count"] >= prim_lv9_req and summary["n_2star"] >= 4)
                        or summary["n_2star"] >= 5
                        or summary["n_3star"] >= 1
                    )
                if (
                    lv >= 7
                    and lv < self.playbook.final_level
                    and self.hp > 38
                    and lv8_ready_for_9
                    and not any(s == 3 for _, s in near)
                    and (g - gold_to_level >= cap_gold or (r >= 20 and g >= cap_gold + exp_cost))
                ):
                    return "level_up"
                if not strict_interest or roll_keeps_interest or g >= cap_gold + 2 or (reserve < cap_gold and g >= reserve + 2):
                    return "refresh"
            if critical_survival:
                return "refresh"
            if hot_win_streak and near and g >= max(40, cap_gold - 10) + 2 and self.refreshes_this_round < 2:
                return "refresh"
            if r >= 10 and near and g >= cap_gold + 2 and not wants_level:
                return "refresh"

        # PRIORITY 4: Excess gold above max_interest_gold -> invest cleanly in 升阶!
        # NEVER pump unreachable partial EXP when HP <= 34 or critical_survival!
        if (
            lv < self.playbook.final_level
            and r >= 5
            and g >= max(reserve, cap_gold) + exp_cost
            and not critical_survival
            and not (self.hp <= 34 and g < gold_to_level)
        ):
            allow_r15_pre_lv8 = (
                r == 15
                and lv == 7
                and self.effective_archetype() in ("fast8", "fast9")
                and (self.hp >= 50 or g >= 60)
            )
            if (lv < target_lv and wants_level) or allow_r15_pre_lv8:
                qjs_hold_p4 = eff_arch == "reroll6" and self.playbook.key == "qijiaoshan" and ((lv == 6 and summary["n_3star"] < 3 and r <= 19) or (lv == 7 and summary["n_3star"] < 4 and r <= 22))
                if not qjs_hold_p4 and (self.playbook.archetype != "reroll6" or lv < 6 or summary["n_3star"] >= 2 or r >= 17 or self.hp <= 42):
                    return "level_up"
        if (
            not strict_interest
            and wants_level
            and not critical_survival
            and lv < target_lv
            and lv < self.playbook.final_level
            and r >= 18
            and g >= reserve + exp_cost
        ):
            if g - gold_to_level >= reserve or self.interest_for_gold(g - exp_cost) == self.interest_for_gold(g):
                return "level_up"

        return "stop"

    # --- Shop Purchase Scoring & Selection -----------------------------------

    def score_shop_card(self, card: ShopCard, hand_size: int = 0) -> float:
        """Score a shop card (> 0 means BUY). Uses trained small-model in hybrid/neural modes!"""
        if card.price > self.gold:
            return -1000.0
        if card.romaji and self.star_by_unit.get(card.romaji, 0) >= 3:
            return -1000.0  # Confirmed 3* — never waste gold!

        if self.policy_mode == "rule" or not self.policy_net.loaded:
            return self._score_shop_card_rule(card, hand_size=hand_size)

        nn_p = self.policy_net.predict_buy_prob(extract_buy_features(self, card, hand_size=hand_size))
        if self.policy_mode == "neural":
            if not card.romaji and not any(k in card.name for k in ("言灵", "月读", "孔雀明王", "荒骷髅", "季", "寻香行")):
                return -100.0
            return (nn_p - 0.48) * 200.0

        # Hybrid mode: rule score + neural policy refinement (protects instant 2*/3* merges
        # AND never lets buy_net flip a clearly-rejected -20 non-chase 2* or -50 off-comp card into a buy!)
        rule_sc = self._score_shop_card_rule(card, hand_size=hand_size)
        if rule_sc <= -15.0 or rule_sc >= 145.0:
            return rule_sc
        return rule_sc + (nn_p - 0.50) * 55.0

    def _score_shop_card_rule(self, card: ShopCard, hand_size: int = 0) -> float:
        """Rule teacher scorer (> 0 means BUY). Considers upgrades, synergies, workers & cap."""
        rom = card.romaji
        price = card.price
        if price > self.gold:
            return -1000.0

        # If using in-game recommended mode, track "荐" badge units and apply a floor boost
        # (never lowering P1 core/merge scores computed by the playbook).
        rec_floor: Optional[float] = None
        if self.use_recommended_badge and card.has_rec_badge:
            if rom:
                self.dynamic_roster.add(rom)
                if self.copies_owned(rom) >= 9 or self.star_by_unit.get(rom, 0) >= 3:
                    return -500.0
                rec_floor = 85.0 + (40.0 if self.copies_owned(rom) in (2, 8) else 0.0)
            else:
                return 75.0

        if not rom:
            # Unknown S4 card recognized by raw Chinese OCR: check if name matches S4 high-value units
            if any(k in card.name for k in ("言灵", "月读", "孔雀明王", "荒骷髅", "季", "寻香行")):
                if getattr(card, "is_merge_glow", False):
                    return 185.0
                return 60.0 if self.level >= 7 else 25.0
            return -100.0

        if self.star_by_unit.get(rom, 0) >= 3:
            return -1000.0  # Confirmed 3* — never waste gold!
        copies = min(8, self.copies_owned(rom))

        plan = self.playbook.unit_map.get(rom)
        u = UNIT_BY_ROMAJI.get(rom)
        on_board = self.is_on_board(rom)
        syn_gain = self.synergy_breakpoint_gain(u.bonds) if (u is not None and not on_board) else 0.0
        # Visually verified golden merge glow in shop = GUARANTEED instant 2*/3* power spike!
        # Bypasses stale ledger drift & strictly prioritizes HIGH-COST (5g > 4g > 3g > 1-2g) star-ups!
        # Skip 1-2 cost non-chase fillers ONLY when CONFIRMED 2* on board (or >=3 copies without a 1* copy on board),
        # so a single-frame hand-star flicker can NEVER block a real 1*->2* golden-glow upgrade (e.g. youko R19)!
        confirmed_2star_on_board_now = any(bu.romaji == rom and bu.star >= 2 for bu in self.board.values())
        confirmed_1star_only_on_board = any(bu.romaji == rom and bu.star == 1 for bu in self.board.values()) and not confirmed_2star_on_board_now
        already_2star_low_nonchase = bool(
            plan is not None
            and not plan.chase_3star
            and u is not None
            and (u.cost <= 2 or plan.priority >= 2)
            and (confirmed_2star_on_board_now or (self.star_by_unit.get(rom, 0) >= 2 and not confirmed_1star_only_on_board))
            and copies < 7
        )
        if getattr(card, "is_merge_glow", False) and not already_2star_low_nonchase:
            cost_bonus = (u.cost * 18.0 if u is not None else 0.0) + (20.0 if (u is not None and u.role == "main_dps") else 0.0)
            if (
                plan is not None
                or rom in self.dynamic_roster
                or (copies >= 1 and u is not None and u.cost >= 4 and (self.level >= 7 or self.round_no >= 14 or on_board))
                or (copies >= 1 and self.round_no <= 12 and rom in self.playbook.early_workers)
            ):
                return 185.0 + cost_bonus
            if copies >= 1 and self.round_no <= 12 and u is not None and u.cost <= 3 and (on_board or bool(set(u.bonds) & self.playbook.all_bonds)):
                return 160.0 + cost_bonus
        score = -50.0

        if plan is not None:
            # Core lineup unit — HIGH-COST PIECES + CORE DPS (main_dps) & CORE TANK (front_tank) HOLD #1 PRIORITY!
            late_carry_bonus = 0.0
            is_main_dps = bool(u is not None and u.role == "main_dps")
            is_core_tank = bool(u is not None and u.role == "front_tank" and plan.priority == 1)
            if u is not None:
                if u.cost >= 5:
                    late_carry_bonus = 85.0 if is_main_dps else (78.0 if is_core_tank else 65.0)
                elif u.cost == 4:
                    late_carry_bonus = 58.0 if is_main_dps else (52.0 if is_core_tank else 38.0)
                elif u.cost == 3 and (self.level >= 7 or self.round_no >= 14 or is_main_dps or is_core_tank):
                    late_carry_bonus = 24.0 if is_main_dps else (20.0 if is_core_tank else 10.0)
                elif is_core_tank and u.cost == 2:
                    late_carry_bonus = 8.0
            # Avoid buying non-primary priority >= 2 fillers (e.g. 寻香行 in 平安京, 妖刀姬 in 狐妖) when:
            # (a) low on gold at Lv8/9, OR (b) primary 5/6-bond is NOT yet complete at Lv7+, OR (c) bench is tight (>=6)!
            # Eliminates the classic buy -> overflow sell -> buy again gold-drain loop!
            pb_cnt_now = self.active_bond_counts().get(self.playbook.primary_bond, 0)
            pb_tiers_now = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
            target_pb_now = 6 if 6 in pb_tiers_now else (5 if 5 in pb_tiers_now else (pb_tiers_now[-1] if pb_tiers_now else 6))
            non5_prim_avail = sum(
                1
                for up_k in self.playbook.units
                if UNIT_BY_ROMAJI.get(up_k.romaji) is not None
                and UNIT_BY_ROMAJI[up_k.romaji].cost < 5
                and self.playbook.primary_bond in UNIT_BY_ROMAJI[up_k.romaji].bonds
            )
            eff_prim_gate = min(target_pb_now, max(4, non5_prim_avail)) if target_pb_now >= 4 else target_pb_now
            need_primary_first = target_pb_now >= 4 and pb_cnt_now < eff_prim_gate
            hand_n_now = max(hand_size, sum(self.hand_counts.values()) + sum(self._shop_bought_this_round.values()))
            cur_b_now = self.active_bond_counts()
            crosses_major_syn = bool(
                u is not None
                and (
                    any(
                        cur_b_now.get(b, 0) >= 3 and self.synergy_breakpoint_gain((b,), cur_b_now) >= 100.0
                        for b in u.bonds
                    )
                    or (
                        u.cost >= 4
                        and "鬼火" in u.bonds
                        and cur_b_now.get("鬼火", 0) == 1
                        and self.level >= 8
                        and self.gold >= 14
                        and hand_n_now < 7
                    )
                )
            )
            is_non_prim_p2_filler = bool(
                u is not None
                and self.playbook.primary_bond not in u.bonds
                and not crosses_major_syn
                and (
                    (
                        plan.priority >= 3
                        and self.level < 9
                        and copies < 2
                    )
                    or (
                        u.cost >= 3
                        and plan.priority >= 2
                        and copies == 0
                        and (
                            (self.level >= 8 and self.gold < 22)
                            or (self.level >= 7 and need_primary_first and self.round_no >= 14)
                            or hand_n_now >= 6
                        )
                    )
                )
            )
            # At Lv8+, NEVER buy brand-new 1-3 cost P3 fillers (fixes 33ad04 R28 buying 2* umi_no_Chou at Lv9!),
            # and with a tight bench (>=6 cards), also skip brand-new 1-3 cost P2 fillers (e.g. shiki/miketsu)!
            if (
                not is_non_prim_p2_filler
                and u is not None
                and u.cost <= 3
                and plan.priority >= 2
                and copies == 0
                and not crosses_major_syn
                and self.level >= 8
                and (hand_n_now >= 6 or plan.priority >= 3)
            ):
                is_non_prim_p2_filler = True
            # Huge urgency when this missing primary-bond unit completes the 6-piece (or 5-piece 七角山) breakpoint!
            primary_complete_bonus = 0.0
            if not on_board and u is not None and self.playbook.primary_bond in u.bonds:
                pb_cnt = self.active_bond_counts().get(self.playbook.primary_bond, 0)
                pb_tiers = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
                if (pb_cnt + 1) in pb_tiers and (pb_cnt + 1) >= 5:
                    primary_complete_bonus = 45.0
            # High-cost P1 PRIMARY cores (4/5-cost) ALWAYS qualify to chase 3* at Lv8+/R18+!
            # Require primary bond (or explicit chase_3star / 六道 flex) so non-primary 4-cost supports
            # (e.g. 青行灯 in 寒霜!) never waste 32g chasing 3* over 6/6 primary synergy!
            high_cost_p1_chase = bool(
                u is not None
                and u.cost >= 4
                and plan.priority == 1
                and (
                    self.playbook.primary_bond in u.bonds
                    or self.playbook.primary_bond == "六道"
                    or self.playbook.key == "liudao"
                    or plan.chase_3star
                )
                and (self.level >= 8 or self.round_no >= 18 or copies >= 4)
            )
            wants_3star_chase = plan.chase_3star or high_cost_p1_chase
            if is_non_prim_p2_filler:
                score = -15.0
            elif copies == 8:
                # Instant 3* win condition — 5-cost > 4-cost > 3-cost, core DPS & core tank prioritized!
                role_3star_bonus = 30.0 if is_main_dps else (24.0 if is_core_tank else 0.0)
                score = 220.0 + (u.cost * 22.0 if u else 0.0) + role_3star_bonus
            elif copies == 2:
                # Instant 2* star-up spike: 5-cost > 4-cost > 3-cost, core DPS & core tank prioritized!
                role_2star_bonus = 22.0 if is_main_dps else (18.0 if is_core_tank else 0.0)
                score = 150.0 + late_carry_bonus + role_2star_bonus + primary_complete_bonus * 0.5
            elif not on_board:
                score = 115.0 - plan.priority * 10.0 + syn_gain * 0.45 + late_carry_bonus + primary_complete_bonus
            elif copies < 3:
                # Building a 2* star-up pair: high-cost core DPS & core tanks outscore low-cost fillers!
                pair_core_bonus = 16.0 if ((is_main_dps or is_core_tank) and u and u.cost >= 4) else (8.0 if (is_main_dps or is_core_tank) else 0.0)
                score = 95.0 - plan.priority * 8.0 + late_carry_bonus + pair_core_bonus
            elif wants_3star_chase:
                # Focus 3* chasing on top 2 active chases (or top 3 on 七角山 when bench has room <= 5 cards!)
                # Outside 七角山, HIGH-COST (4/5-cost) 3* chases ALWAYS take priority over 1-3 cost chases!
                is_qjs_chase = self.playbook.key == "qijiaoshan"
                max_chases = 3 if (is_qjs_chase and sum(self.hand_counts.values()) <= 5) else 2
                active_chases = sorted(
                    (
                        (
                            0 if is_qjs_chase else (1 if (r_k in UNIT_BY_ROMAJI and UNIT_BY_ROMAJI[r_k].cost >= 4) else 0),
                            self.copies_owned(r_k),
                            (UNIT_BY_ROMAJI[r_k].cost if r_k in UNIT_BY_ROMAJI else 1),
                            r_k,
                        )
                        for r_k, p_k in self.playbook.unit_map.items()
                        if (
                            p_k.chase_3star
                            or (r_k in UNIT_BY_ROMAJI and UNIT_BY_ROMAJI[r_k].cost >= 4 and p_k.priority == 1)
                        )
                        and self.star_by_unit.get(r_k, 0) < 3
                        and 4 <= self.copies_owned(r_k) <= 8
                    ),
                    reverse=True,
                )
                top_chase_roms = {r_k for _, _, _, r_k in active_chases[:max_chases]}
                # In fast8/fast9 comps (e.g. pinganjing/hanshuang/liudao), NEVER clog an 8-slot bench chasing 3*
                # on already-2* 1-3 cost units while high-cost P1 carries (4/5-cost) are still un-starred (<2*) or bench is tight!
                has_unstarred_high_p1 = any(
                    (
                        UNIT_BY_ROMAJI.get(up_k.romaji) is not None
                        and UNIT_BY_ROMAJI[up_k.romaji].cost >= 4
                        and up_k.priority == 1
                        and self.star_by_unit.get(up_k.romaji, 0) < 2
                        and self.copies_owned(up_k.romaji) < 3
                    )
                    for up_k in self.playbook.units
                )
                if (
                    self.effective_archetype() in ("fast8", "fast9")
                    and not is_qjs_chase
                    and confirmed_2star_on_board_now
                    and u is not None
                    and u.cost <= 3
                    and copies <= 4
                    and (hand_n_now >= 6 or (u.cost <= 2 and self.level >= 8 and has_unstarred_high_p1))
                ):
                    score = -15.0
                # In fast8 comps, avoid clogging gold/bench chasing 3* on 3-cost before Lv7 unless already 5+ copies
                elif self.playbook.archetype in ("fast8", "fast9") and self.level < 7 and copies < 5 and self.gold < 54 and not (u and u.cost >= 4):
                    score = -15.0
                elif (
                    copies == 3
                    and len(active_chases) >= max_chases
                    and rom not in top_chase_roms
                    and not (u and u.cost >= 4 and plan.priority == 1)
                    and not (
                        self.playbook.archetype in ("reroll6", "reroll7")
                        and u is not None
                        and u.cost <= 2
                        and self.gold >= 50
                        and hand_n_now <= 5
                        and sum(1 for v in self.hand_counts.values() if v > 0) <= 4
                    )
                ):
                    # Already chasing max active units toward 3* on bench -> don't start an extra low-cost chase!
                    score = -18.0
                elif copies == 4 and len(active_chases) >= max_chases and rom not in top_chase_roms and not (u and u.cost >= 4 and plan.priority == 1):
                    score = -15.0
                else:
                    # Chasing 3* carry/tank (3..7 copies); HIGH-COST 4/5-cost carries get huge star-up priority!
                    focus_bonus = 24.0 if (rom in top_chase_roms and copies >= 5) else 0.0
                    cost_star_bonus = (u.cost * 14.0 if (u is not None and u.cost >= 4) else (u.cost * 4.0 if u is not None else 0.0))
                    score = 72.0 + copies * 7.0 + focus_bonus + cost_star_bonus - plan.priority * 6.0
                    if self.round_no <= 7 and price >= 3 and copies == 3 and self.gold < 40 and not (u and u.cost >= 4):
                        score -= 35.0
            else:
                # Non-3*-chase low-cost unit already at 2*: only buy in late game if 7+ copies (1-2 away from 3*)
                # so score_shop_card and plan_bench_sells NEVER fight in a buy->sell loop on 1-2 cost fillers!
                if self.round_no >= 18 and copies >= 7:
                    score = 55.0 + copies * 5.0
                else:
                    score = -20.0

        elif rom in self.playbook.flex_cap_units and self.level >= 8:
            # Only buy off-comp S4 六道 5-cost flex (言灵/月读) once primary 5/6-bond is ALREADY online
            # (or at Lv9 with spare gold >= 24g, or instant 2* merge) so we NEVER waste 20g while stuck at 4/6!
            primary_cnt = self.active_bond_counts().get(self.playbook.primary_bond, 0)
            pb_tiers = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
            target_pb = 6 if 6 in pb_tiers else (5 if 5 in pb_tiers else (pb_tiers[-1] if pb_tiers else 6))
            primary_ready = (target_pb < 4) or (primary_cnt >= target_pb)
            if not primary_ready and not (self.level >= 9 and self.gold >= 24) and copies != 2:
                score = -30.0
            elif copies == 2:
                score = 120.0 + syn_gain * 0.3
            elif copies < 3 and (self.gold >= 18 or (primary_ready and self.gold >= 12)):
                score = 62.0 + syn_gain * 0.45
            else:
                score = -30.0

        elif (
            not on_board
            and u is not None
            and syn_gain >= 115.0
            and 7 <= self.round_no <= 16
            and self.round_no not in BOSS_ROUNDS
            and copies == 0
            and rom not in self.sold_off_comp
            and max(len(self.board), self.observed_board_count) < self.level
            and sum(self.hand_counts.values()) < 6
        ):
            # SYNERGY-COMPLETER PICKUP: ONLY buy an off-playbook card if we have an OPEN board slot,
            # haven't already sold it (kills the 35g off-comp buy->sell->buy loop!), and it crosses
            # a MAJOR 4+/6+ breakpoint!
            cur_b = self.active_bond_counts()
            crosses_major_tier = any(
                b in self.playbook.all_bonds
                and cur_b.get(b, 0) >= 3
                and self.synergy_breakpoint_gain((b,), cur_b) >= 100.0
                for b in u.bonds
            )
            if crosses_major_tier:
                score = 60.0 + syn_gain * 0.50

        elif self.round_no <= 13 and u is not None and (u.cost <= 2 or on_board) and (
            rom in self.playbook.early_workers
            or on_board
            or (copies >= 1 and bool(set(u.bonds) & self.playbook.all_bonds))
            or (u.cost == 1 and copies >= 1 and self.round_no <= 11)
        ):
            # Early/mid-game 2* stabilizer (打工卡 & 对子合成): prevent R07-R16 0x2* HP bleed on top-heavy fast8 comps!
            open_slots = max(0, self.level - max(len(self.board), self.observed_board_count))
            hand_n_stab = max(hand_size, sum(self.hand_counts.values()) + sum(self._shop_bought_this_round.values()))
            if copies == 2 and u.cost <= 3:
                score = 135.0 + syn_gain * 0.3  # Instant 2* stabilizer — huge early/mid HP saver!
            elif self.round_no <= 6 and rom in self.playbook.early_workers and open_slots > 0 and self.gold >= price + 2:
                score = 35.0 + u.early_worker_value + syn_gain * 0.45
            elif (
                2 <= self.round_no <= 7
                and u.cost == 1
                and copies == 0
                and rom in self.playbook.early_workers
                and hand_n_stab < 4
                and self.gold >= 2
                and self.board_strength_summary()["n_2star"] < 2
                and self.interest_for_gold(self.gold - 1) == self.interest_for_gold(self.gold)
            ):
                # Free zero-interest 1-cost early-worker pickup (full 1g sell refund!) to fish for 2* frontliners!
                score = 32.0 + u.early_worker_value * 0.4
            elif (
                copies == 1
                and u.cost <= 2
                and self.round_no <= 13
                and hand_n_stab < 6
                and self.gold >= price + 4
                and self.board_strength_summary()["n_2star"] < (3 if self.round_no >= 8 else 2)
            ):
                score = 55.0 + u.early_worker_value * 0.5 + syn_gain * 0.35

        if score <= -40.0 and plan is None:
            # Anti-down-population guard: fill early R1-R6 slots (<4), OR stop true mid-game severe under-pop
            # (down 2+ units like 5/7 on non-Boss rounds R7-R15!), NEVER on Boss tilted camera (R9/R15) or
            # R16-R17 Lv7/Lv8 roll-downs, and NEVER buy 4/5-cost off-comp units!
            board_cnt_pop = max(len(self.board), self.observed_board_count)
            has_board_obs_pop = board_cnt_pop >= 1 or self.round_no <= 5
            board_roms_pop = {bu.romaji for bu in self.board.values()}
            live_hand_map = self.hand_counts + self._shop_bought_this_round
            bench_distinct_new = sum(1 for r_h, cnt in live_hand_map.items() if cnt > 0 and r_h not in board_roms_pop)
            effective_pop = board_cnt_pop + bench_distinct_new
            deficit_pop = self.level - effective_pop
            hand_n_pop = max(hand_size, sum(live_hand_map.values()))
            severe_underpop = (
                (self.round_no <= 6 and effective_pop < min(self.level, 4))
                or (
                    7 <= self.round_no <= 15
                    and self.round_no not in BOSS_ROUNDS
                    and self.effective_archetype() in ("fast8", "fast9")
                    and deficit_pop >= 2
                )
            )
            if (
                has_board_obs_pop
                and severe_underpop
                and u is not None
                and u.cost <= 3
                and not on_board
                and copies == 0
                and rom not in self.sold_off_comp
                and hand_n_pop < 6
                and self.gold >= price + (6 if self.round_no <= 6 else 2)
                and (
                    (u.cost <= 2 and bool(set(u.bonds) & (self.playbook.all_bonds | set(self.active_bond_counts().keys()))))
                    or (deficit_pop >= 2 and (u.cost <= 2 or (u.cost <= 3 and u.role in ("front_tank", "front_bruiser"))))
                )
            ):
                front_bonus = 10.0 if u.role in ("front_tank", "front_bruiser") else 0.0
                score = 45.0 + u.cost * 5.0 + syn_gain * 0.40 + front_bonus

        # Strict 50g / 10g interest-line protection while healthy (R2-R20, hp > 42, reserve >= 50)!
        # Routine 1-3 cost bench/filler purchases MUST NEVER crack the 50g max-interest threshold!
        # On 修行·小(70)/修行·大(80), never let the raised 70-80g cap starve un-upgraded P1 core units when gold-price >= 50!
        if not self.no_interest_realm and 2 <= self.round_no <= 20 and self.hp > 42 and self.gold_reserve() >= 50:
            before_int = self.interest_for_gold(self.gold)
            after_int = self.interest_for_gold(self.gold - price)
            is_p1_above_50 = bool(plan is not None and plan.priority == 1 and copies < 3 and (self.gold - price) >= 50)
            if after_int < before_int and not is_p1_above_50 and not self.is_interest_exempt_buy(card, copies, syn_gain=syn_gain):
                eff_cap = self.max_interest_gold if self.hp >= 62 else min(50, self.max_interest_gold)
                crosses_50_line = self.gold >= eff_cap and (self.gold - price) < eff_cap
                if crosses_50_line or self.round_no >= 10:
                    return -25.0
                # Early R2-R9 below 50g: keep strong interest discipline on non-core fillers,
                # but NEVER starve P1 core units (copies < 3) or early 2-copy pairs when board has < 2x 2*!
                is_early_stabilizer = bool(
                    (plan is not None and plan.priority == 1 and copies < 3)
                    or (copies == 1 and u is not None and u.cost <= 2 and self.board_strength_summary()["n_2star"] < 2)
                )
                if not is_early_stabilizer:
                    penalty = 50.0 if (self.streak <= -2 and self.hp >= 55) else 32.0
                    if score < 100.0:
                        score -= penalty
                    elif self.streak <= -2 and copies < 2 and price <= 2:
                        score -= 35.0

        if rec_floor is not None:
            return max(score, rec_floor)
        return score

    def is_interest_exempt_buy(
        self, card: ShopCard, copies: int, hand_size: int = 0, syn_gain: Optional[float] = None
    ) -> bool:
        """High-impact shop buys permitted to cross a 10g/50g interest line:
        instant 2*/3* merges, rare 4/5-cost P1 carries, 5/6 primary bond completion,
        major 4+ synergy breakpoint (when already < 50g), or under-populated board fill."""
        if getattr(card, "is_merge_glow", False) or copies in (2, 8):
            return True
        rom = card.romaji
        if not rom:
            return any(k in card.name for k in ("言灵", "月读", "孔雀明王", "荒骷髅", "季", "寻香行"))
        plan = self.playbook.unit_map.get(rom)
        u = UNIT_BY_ROMAJI.get(rom)
        if u is None:
            return False
        if plan is not None and plan.priority == 1 and u.cost >= 4 and copies < 3:
            return True
        on_board = self.is_on_board(rom)
        if not on_board and self.playbook.primary_bond in u.bonds:
            pb_cnt = self.active_bond_counts().get(self.playbook.primary_bond, 0)
            pb_tiers = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
            if (pb_cnt + 1) in pb_tiers and (pb_cnt + 1) >= 5:
                return True
        if not on_board and self.gold < 50:
            sg = self.synergy_breakpoint_gain(u.bonds) if syn_gain is None else syn_gain
            if sg >= 115.0:
                return True
        # Early R1-R5 fill OR severe mid-game under-pop (down 2+ units like 5/7!): never bleed 12 HP/round for 1g interest!
        board_cnt_ex = max(len(self.board), self.observed_board_count)
        has_board_obs_ex = board_cnt_ex >= 1 or self.round_no <= 5
        board_roms_ex = {bu.romaji for bu in self.board.values()}
        live_hand_ex = self.hand_counts + self._shop_bought_this_round
        bench_distinct_ex = sum(1 for r_h, cnt in live_hand_ex.items() if cnt > 0 and r_h not in board_roms_ex)
        effective_pop_ex = board_cnt_ex + max(bench_distinct_ex, 0 if live_hand_ex else hand_size)
        if has_board_obs_ex and not on_board and card.price <= 3:
            if self.round_no <= 5 and effective_pop_ex < self.level:
                return True
            if (
                7 <= self.round_no <= 15
                and self.round_no not in BOSS_ROUNDS
                and self.effective_archetype() in ("fast8", "fast9")
                and (self.level - effective_pop_ex) >= 2
            ):
                return True
        return False

    def pick_shop_buys(self, shop_cards: list[ShopCard], hand_size: int = 0) -> list[ShopCard]:
        """Return ordered list of shop cards to buy within current gold, 50g interest line & hand budget."""
        scored = [(self.score_shop_card(c, hand_size=hand_size), c) for c in shop_cards]
        scored = [(sc, c) for sc, c in scored if sc > 0.0]
        scored.sort(key=lambda item: (-item[0], -item[1].price, item[1].slot))

        chosen: list[ShopCard] = []
        avail_gold = self.gold
        est_hand = hand_size
        strict_interest_shop = (
            (not self.no_interest_realm)
            and 2 <= self.round_no <= 20
            and self.hp > 42
            and self.gold_reserve() >= 50
        )
        eff_cap = self.max_interest_gold if self.hp >= 62 else min(50, self.max_interest_gold)
        for sc, card in scored:
            if card.price > avail_gold:
                continue
            # Bench holds 8 cards for normal shop purchases: if est_hand >= 8, ONLY buy cards that merge immediately!
            copies = min(8, self.copies_owned(card.romaji)) if card.romaji else 0
            merges = bool(getattr(card, "is_merge_glow", False)) or (
                card.romaji is not None and self.copies_owned(card.romaji) in (2, 5, 8)
            )
            if est_hand >= 8 and not merges:
                continue
            # Card-by-card 50g interest-line protection: buying 2-3 low-cost cards in one shop
            # MUST stop cleanly at 50g instead of slipping 54 -> 52 -> 50 -> 48!
            plan_c = self.playbook.unit_map.get(card.romaji) if card.romaji else None
            is_p1_above_50 = bool(plan_c is not None and plan_c.priority == 1 and copies < 3 and (avail_gold - card.price) >= 50)
            if (
                strict_interest_shop
                and self.interest_for_gold(avail_gold - card.price) < self.interest_for_gold(avail_gold)
                and not is_p1_above_50
                and not self.is_interest_exempt_buy(card, copies, hand_size=est_hand)
            ):
                if (avail_gold >= eff_cap and avail_gold - card.price < eff_cap) or self.round_no >= 10:
                    continue
            chosen.append(card)
            avail_gold -= card.price
            if not merges:
                est_hand += 1
        return chosen

    def plan_sell_for_shop_carry(
        self, shop_cards: list[ShopCard], hand_cards: list[HandCard]
    ) -> Optional[tuple[ShopCard, list[HandCard]]]:
        """If a high-priority 4/5-cost main_dps carry (or instant 2*/3* merge) is in shop and
        we are short 1..5g, return (target_shop_card, bench_cards_to_sell) so we NEVER miss 葛叶/言灵!"""
        best_target: Optional[tuple[float, ShopCard]] = None
        for card in shop_cards:
            if card.price <= self.gold or card.price - self.gold > 6:
                continue
            rom = card.romaji
            if not rom or self.star_by_unit.get(rom, 0) >= 3:
                continue
            plan = self.playbook.unit_map.get(rom)
            u = UNIT_BY_ROMAJI.get(rom)
            if u is None:
                continue
            copies = self.copies_owned(rom)
            is_high_carry = (
                plan is not None
                and plan.priority == 1
                and u.cost >= 4
                and (u.role in ("main_dps", "front_tank") or u.cost >= 5)
                and (copies < 3 or copies >= 5)
            )
            is_instant_high_merge = (
                (getattr(card, "is_merge_glow", False) or copies in (2, 5, 8))
                and plan is not None
                and (u.cost >= 4 or copies == 8)
            )
            if not (is_high_carry or is_instant_high_merge):
                continue
            role_prio = 30.0 if u.role == "main_dps" else (24.0 if u.role == "front_tank" else 0.0)
            prio = u.cost * 30.0 + (60.0 if copies in (2, 8) else 0.0) + role_prio
            if best_target is None or prio > best_target[0]:
                best_target = (prio, card)
        if best_target is None:
            return None

        target_card = best_target[1]
        deficit = target_card.price - self.gold
        # Pick lowest-value expendable bench shikigami (NEVER sell target_card itself, 3*, or 4/5-cost pairs!)
        sell_cands: list[tuple[int, int, int, HandCard]] = []
        for hc in hand_cards:
            if hc.kind != "shikigami" or not hc.name or hc.name == target_card.romaji:
                continue
            cstar = max(1, getattr(hc, "star", 1))
            if cstar >= 2:
                continue
            hu = UNIT_BY_ROMAJI.get(hc.name)
            hcost = hu.cost if hu else 1
            hplan = self.playbook.unit_map.get(hc.name)
            hcopies = self.copies_owned(hc.name)
            # Protect 4/5-cost pairs, active >=6-copy 3* chases, and P1 primary-bond units not yet 2* on board!
            if hcost >= 4 and hcopies == 2:
                continue
            if hplan is not None and hplan.chase_3star and hcopies >= 6:
                continue
            is_prim_p1 = bool(
                hplan is not None
                and hplan.priority == 1
                and hu is not None
                and self.playbook.primary_bond in hu.bonds
            )
            confirmed_2star_on_board = any(bu.romaji == hc.name and bu.star >= 2 for bu in self.board.values())
            if is_prim_p1 and not confirmed_2star_on_board:
                continue
            if not self.is_lineup_unit(hc.name):
                tier = 0
            elif hplan is not None and (
                (confirmed_2star_on_board and not hplan.chase_3star)
                or (hplan.priority >= 2 and not is_prim_p1 and not hplan.chase_3star and hcopies < 2)
            ):
                tier = 1
            else:
                continue
            sell_cands.append((tier, hcost, hc.xy[0], hc))
        sell_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        chosen_sells: list[HandCard] = []
        gained = 0
        for _, hcost, _, hc in sell_cands:
            chosen_sells.append(hc)
            gained += hcost
            if gained >= deficit:
                return target_card, chosen_sells
            if len(chosen_sells) >= 3:
                break
        return None

    def _needy_soul_slots(self) -> set[int]:
        """Board slots of high-value 3/4/5-cost core or 3* units that still have < 2 real/eligible souls."""
        needy_slots: set[int] = set()
        for sl, bu in self.board.items():
            # For 1*/2* units, count __full_ markers so we NEVER strip a low-cost donor only to bounce
            # off a 2/2 full carry! Only 3* carries still check real_souls < 2 to verify 2 real BiS souls.
            all_souls = self.slot_souls.get(sl, bu.souls)
            real_souls = [s for s in all_souls if not s.startswith("__full_")]
            if (len(real_souls) >= 2) if bu.star >= 3 else (len(all_souls) >= 2):
                continue
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            cost = u.cost if u else 1
            in_plan = bu.romaji in self.playbook.unit_map
            if (
                bu.star >= 3
                or (in_plan and cost >= 4)
                or (in_plan and cost == 3 and (bu.star >= 2 or (u is not None and u.role in ("main_dps", "front_tank"))))
            ):
                needy_slots.add(sl)
        return needy_slots

    def should_strip_soul_from(
        self,
        donor_slot: int,
        soul_romaji: str,
        observed_stars: Optional[dict[int, int]] = None,
    ) -> bool:
        """Return True ONLY if stripping `soul_romaji` off `donor_slot` has a strictly higher-value,
        role-compatible receiver in `_needy_soul_slots()` — mathematically eliminates tank-soul ping-pong
        between 1/2-cost fillers (fixes da37f9 #2 R34, 92e35e #5, 101814 #6!)."""
        if not soul_romaji or "纹章" in soul_romaji or "朱印" in soul_romaji:
            return False
        needy_slots = self._needy_soul_slots()
        if not needy_slots:
            return False
        # Unknown '__full_*' placeholder on a low-cost/worker donor: allow opening specifics to inspect real souls.
        if soul_romaji.startswith("__full_"):
            return True
        sdef = SOUL_BY_ROMAJI.get(soul_romaji)
        if sdef is None:
            return False
        donor_bu = self.board.get(donor_slot)
        donor_u = UNIT_BY_ROMAJI.get(donor_bu.romaji) if donor_bu else None
        donor_plan = self.playbook.unit_map.get(donor_bu.romaji) if donor_bu else None
        donor_pref = donor_plan.preferred_souls if donor_plan else (donor_u.preferred_souls if donor_u else ())
        donor_role = donor_u.role if donor_u else "sub_dps"
        is_mismatched_atk_on_support = bool(
            sdef.category == "attack"
            and donor_role in ("front_tank", "fire_support", "shield_support")
            and soul_romaji not in donor_pref
        )
        # Simulate exact _pick_soul_slot receiver (excluding donor_slot) using current board soul state!
        virtual_souls: dict[int, list[str]] = {
            sl: list(self.slot_souls.get(sl, bu.souls)) for sl, bu in self.board.items()
        }
        dst = self._pick_soul_slot(
            soul_romaji,
            virtual_souls,
            excluded={donor_slot},
            observed_stars=observed_stars,
            bench_tight=False,
        )
        if dst is None or dst == donor_slot:
            return False
        # For a mismatched attack soul on a support/tank, ANY open DPS/bruiser lineup receiver
        # (including an untracked 2*/3* back-row carry in observed_stars!) is a strict win!
        if is_mismatched_atk_on_support:
            dst_bu = self.board.get(dst)
            dst_u = UNIT_BY_ROMAJI.get(dst_bu.romaji) if dst_bu else None
            if dst_u is not None and dst_u.role in ("main_dps", "sub_dps", "front_bruiser"):
                return True
            if dst not in self.board and observed_stars and observed_stars.get(dst, 0) >= 2 and dst % 2 == 0:
                return True
        # Otherwise destination MUST be a genuine needy high-value carry/tank/3* (NEVER another 1/2-cost filler!)
        if dst not in needy_slots:
            return False
        # Guard against stripping a proper tank soul off a 2-cost+ tank just to dump it onto a main_dps carry
        # when the board has multiple units (prevents clogging DPS carry slots with 被服/地藏像!).
        tank_souls = frozenset({"bangjing", "niepanzhihuo", "beifu", "dizangxiang", "jingji", "qingnvfang"})
        dst_bu = self.board.get(dst)
        dst_u = UNIT_BY_ROMAJI.get(dst_bu.romaji) if dst_bu else None
        dst_plan = self.playbook.unit_map.get(dst_bu.romaji) if dst_bu else None
        dst_pref = dst_plan.preferred_souls if dst_plan else (dst_u.preferred_souls if dst_u else ())
        # v130: When stripping a chase_3star unit (e.g. 1-cost 白狼 3* in qijiaoshan holding 破势 while 4-cost
        # 山风 2*/3* or 5-cost 寻森小鹿男 2* sits naked with 0 souls in b89028/48bd09!), ONLY permit transfer
        # directly to a strictly higher-cost 4/5-cost P1 carry (guarantees zero ping-pong!).
        if donor_plan is not None and donor_plan.chase_3star and not is_mismatched_atk_on_support:
            donor_cost = donor_u.cost if donor_u else 1
            if (
                dst_u is None
                or dst_plan is None
                or dst_plan.priority != 1
                or dst_u.cost < 4
                or dst_u.cost < donor_cost + 2
                or (donor_bu is not None and donor_bu.star >= 3 and (dst_bu is None or dst_bu.star < 2))
            ):
                return False
        if (
            soul_romaji in tank_souls
            and dst_u is not None
            and dst_u.role == "main_dps"
            and soul_romaji not in dst_pref
            and len(self.board) >= 3
        ):
            return False
        return True

    def plan_soul_strips(self, observed_stars: Optional[dict[int, int]] = None) -> list[int]:
        """Return board slots of low-cost/worker units hogging non-emblem souls when a high-value
        3/4/5-cost core or 3* unit on board still has < 2 real souls AND is a role-compatible receiver,
        so prep phase clicks '➖' to transfer without strip-equip ping-pong!"""
        if self.round_no < 11 or self.level < 6 or not self.board:
            return []
        needy_slots = self._needy_soul_slots()
        if not needy_slots:
            return []
        obs = observed_stars or {}
        has_needy_high_p1 = any(
            ns in self.board
            and UNIT_BY_ROMAJI.get(self.board[ns].romaji) is not None
            and UNIT_BY_ROMAJI[self.board[ns].romaji].cost >= 4
            and self.board[ns].romaji in self.playbook.unit_map
            and self.playbook.unit_map[self.board[ns].romaji].priority == 1
            for ns in needy_slots
        )
        has_needy_high_dps = any(
            ns in self.board
            and UNIT_BY_ROMAJI.get(self.board[ns].romaji) is not None
            and UNIT_BY_ROMAJI[self.board[ns].romaji].cost >= 4
            and UNIT_BY_ROMAJI[self.board[ns].romaji].role == "main_dps"
            and self.board[ns].romaji in self.playbook.unit_map
            and self.playbook.unit_map[self.board[ns].romaji].priority == 1
            for ns in needy_slots
        )
        has_needy_dps = any(
            ns in self.board
            and UNIT_BY_ROMAJI.get(self.board[ns].romaji) is not None
            and UNIT_BY_ROMAJI[self.board[ns].romaji].role in ("main_dps", "sub_dps", "front_bruiser")
            and self.board[ns].romaji in self.playbook.unit_map
            for ns in needy_slots
        )
        has_zero_soul_high_p1 = any(
            ns in self.board
            and UNIT_BY_ROMAJI.get(self.board[ns].romaji) is not None
            and UNIT_BY_ROMAJI[self.board[ns].romaji].cost >= 4
            and self.board[ns].romaji in self.playbook.unit_map
            and self.playbook.unit_map[self.board[ns].romaji].priority == 1
            and not any(
                not s.startswith("__full_") and "纹章" not in s and "朱印" not in s
                for s in self.slot_souls.get(ns, self.board[ns].souls)
            )
            for ns in needy_slots
        )
        donors: list[tuple[int, int, int]] = []
        for sl, bu in self.board.items():
            if obs and sl not in obs:
                continue
            raw_eq = list(self.slot_souls.get(sl, bu.souls))
            non_emblem_eq = [s for s in raw_eq if "纹章" not in s and "朱印" not in s]
            if not non_emblem_eq:
                continue
            # Zero-ping-pong gate: ONLY flag donor slot `sl` if AT LEAST ONE soul on `sl` has a verified
            # higher-tier role-compatible receiver in `_needy_soul_slots()`!
            if not any(self.should_strip_soul_from(sl, s, observed_stars=observed_stars) for s in non_emblem_eq):
                continue
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            cost = u.cost if u else 1
            plan = self.playbook.unit_map.get(bu.romaji)
            pref_donor = plan.preferred_souls if plan else (u.preferred_souls if u else ())
            has_mismatched_attack = bool(
                u is not None
                and u.role in ("front_tank", "fire_support", "shield_support")
                and (has_needy_high_dps or has_needy_dps)
                and any(
                    SOUL_BY_ROMAJI.get(s) is not None
                    and SOUL_BY_ROMAJI[s].category == "attack"
                    and s not in pref_donor
                    for s in non_emblem_eq
                )
            )
            if sl in needy_slots and not has_mismatched_attack and not (cost <= 1 and has_needy_high_p1):
                continue
            # Eligible low-value soul donors: off-lineup workers, 1-cost fillers, 2-cost P2 fillers at Lv7+,
            # 3-cost P2 non-chase fillers at Lv8+ for 4/5-cost P1 carries, ANY support/tank (even 4-cost 青行灯
            # or chase_3star 薰/一目连!) wearing a mismatched attack soul (e.g. 破势/狂骨/伤魂鸟!),
            # OR 1/2-cost units (including chase_3star in qijiaoshan!) when a 4/5-cost P1 carry needs souls!
            is_low_donor = (
                bu.is_worker
                or plan is None
                or (cost <= 1 and not plan.chase_3star and bu.star <= 2)
                or (cost <= 2 and plan.priority >= 2 and not plan.chase_3star and bu.star <= 2 and self.level >= 7)
                or (cost <= 3 and plan.priority >= 2 and not plan.chase_3star and bu.star <= 2 and self.level >= 8 and has_needy_high_p1)
                or has_mismatched_attack
                or (
                    cost <= 2
                    and self.level >= 7
                    and (has_zero_soul_high_p1 or (cost <= 1 and has_needy_high_p1))
                    and (bu.star <= 2 or cost <= 1)
                )
            )
            if is_low_donor:
                prio = 0 if (bu.is_worker or plan is None) else (1 if (cost <= 1 or has_mismatched_attack) else 2)
                donors.append((prio, cost, sl))
        donors.sort()
        return [sl for _, _, sl in donors]

    # --- Deployment, Swap & Bench Cleanup Planning ---------------------------

    def reconcile_phantom_board_units(
        self,
        hand_cards: list[HandCard],
        touched_slots: Optional[set[int]] = None,
        observed_stars: Optional[dict[int, int]] = None,
    ) -> list[tuple[int, str]]:
        """Evict stale phantom 1* primary-bond entries from brain.board ONLY when mathematically proven:
        (a) ground-truth left_bonds has strictly fewer primary units than unique primary units tracked in board
            (never inflated by emblems_equipped drift!), AND
        (b) the 1* unit sits in hand AND either its board slot is absent from a flat board scan OR
            we only own as many total copies as are currently sitting in hand (impossible to also be on board!).
        Fixes BOTH c96bcb R25 (stuck bench keisei) AND 550d12 R17-R20 (never falsely evict 2-copy pairs!)."""
        if not self.observed_bonds or not self.board:
            return []
        pb = self.playbook.primary_bond
        obs_pb = self.observed_bonds.get(pb, 0)
        if obs_pb <= 0:
            return []
        tracked_prim_roms: set[str] = set()
        for bu in self.board.values():
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            if u and pb in u.bonds:
                tracked_prim_roms.add(bu.romaji)
        excess = len(tracked_prim_roms) - obs_pb
        if excess <= 0:
            return []
        locked = touched_slots or set()
        obs_st = observed_stars or {}
        has_flat_obs = len(obs_st) >= 2
        hand_shiki_1star = Counter(
            c.name for c in hand_cards if c.kind == "shikigami" and c.name and getattr(c, "star", 1) == 1
        )
        suspects: list[tuple[int, int, int, str]] = []
        for sl, bu in self.board.items():
            if sl in locked:
                continue
            if bu.star == 1 and bu.romaji in tracked_prim_roms and hand_shiki_1star.get(bu.romaji, 0) > 0:
                slot_missing = has_flat_obs and sl not in obs_st
                hand_copies_now = max(self.hand_counts.get(bu.romaji, 0), hand_shiki_1star.get(bu.romaji, 0))
                no_extra_copy_for_board = self.owned_copies_ledger.get(bu.romaji, 0) <= hand_copies_now
                if not (slot_missing or no_extra_copy_for_board):
                    continue
                plan = self.playbook.unit_map.get(bu.romaji)
                pref_match = 1 if (plan and plan.position == sl) else 0
                suspects.append((0 if slot_missing else 1, pref_match, sl, bu.romaji))
        suspects.sort()
        evicted: list[tuple[int, str]] = []
        for _, _, sl, rom in suspects[:excess]:
            self.board.pop(sl, None)
            self.slot_souls.pop(sl, None)
            self.slot_emblem_ineligible.pop(sl, None)
            evicted.append((sl, rom))
        return evicted

    def plan_deployments(
        self,
        hand_cards: list[HandCard],
        occupied_slots: set[int],
        blocked_slots: Optional[set[int]] = None,
    ) -> list[tuple[HandCard, int, bool]]:
        """Plan which hand shikigami to deploy to which board slots (1..12).

        Returns [(hand_card, target_slot, is_worker)].
        """
        free_pop = max(0, self.level - len(occupied_slots - ({self.goldfish_slot} if self.goldfish_slot else set())))
        if free_pop <= 0:
            return []

        on_board_star: dict[str, int] = {}
        for u in self.board.values():
            on_board_star[u.romaji] = max(on_board_star.get(u.romaji, 0), u.star)

        candidates: list[tuple[float, HandCard, bool]] = []
        # Pick highest-star card per romaji in hand first!
        best_by_rom: dict[str, HandCard] = {}
        for card in hand_cards:
            if card.kind != "shikigami" or not card.name:
                continue
            prev = best_by_rom.get(card.name)
            if prev is None or getattr(card, "star", 1) > getattr(prev, "star", 1):
                best_by_rom[card.name] = card

        # Check if hand currently holds a primary-bond emblem needing a non-primary unit on board!
        has_primary_emblem = any(
            c.kind == "emblem" and extract_bond_from_badge(c.name) == self.playbook.primary_bond
            for c in hand_cards
        )
        all_board_primary = bool(self.board) and all(
            UNIT_BY_ROMAJI.get(bu.romaji) is not None
            and self.playbook.primary_bond in UNIT_BY_ROMAJI[bu.romaji].bonds
            for bu in self.board.values()
        )

        for rom, card in best_by_rom.items():
            cstar = max(1, getattr(card, "star", 1))
            bstar = on_board_star.get(rom, 0)
            # Never skip a 3* in hand (or a higher-star copy than what we thought was on board)!
            if bstar >= cstar and cstar < 3:
                continue
            plan = self.playbook.unit_map.get(rom)
            u = UNIT_BY_ROMAJI.get(rom)
            syn_gain = self.synergy_breakpoint_gain(u.bonds) if (u is not None and bstar == 0) else 0.0
            emblem_holder_bonus = (
                140.0
                if (
                    has_primary_emblem
                    and all_board_primary
                    and bstar == 0
                    and u is not None
                    and self.playbook.primary_bond not in u.bonds
                )
                else 0.0
            )
            star_bonus = 10000.0 if cstar >= 3 else (500.0 if cstar == 2 else 0.0)
            if plan is not None:
                val = star_bonus + syn_gain + emblem_holder_bonus + 200.0 - plan.priority * 20.0 + (u.cost if u else 1) * 5.0
                candidates.append((val, card, False))
            elif cstar >= 3:
                # ANY 3* unit in hand MUST go on board immediately!
                val = star_bonus + syn_gain + (u.cost if u else 1) * 20.0
                candidates.append((val, card, False))
            elif rom in self.dynamic_roster or syn_gain >= 65.0 or emblem_holder_bonus > 0.0 or (self.level >= 7 and rom in self.playbook.flex_cap_units):
                val = star_bonus + syn_gain + emblem_holder_bonus + 120.0 + (u.cost if u else 4) * 8.0
                candidates.append((val, card, False))
            elif self.round_no <= 10 or cstar >= 2:
                val = star_bonus + syn_gain + 40.0 + (u.early_worker_value if u else 5.0) + (u.cost if u else 1) * 4.0
                candidates.append((val, card, True))
            elif bstar == 0:
                # Never leave an open board slot unused (e.g. 6/8) when any non-duplicate bench unit exists.
                val = 10.0 + syn_gain + (u.cost if u else 1) * 3.0
                candidates.append((val, card, True))

        # Never fight down a full unit (e.g. 7/8 with 2* 封阳君 on bench!) if every hand card matched
        # a tracked board unit — deploy the highest-value bench shikigami onto the open board slot!
        if not candidates and free_pop > 0 and best_by_rom:
            for rom, card in best_by_rom.items():
                cstar = max(1, getattr(card, "star", 1))
                u = UNIT_BY_ROMAJI.get(rom)
                plan = self.playbook.unit_map.get(rom)
                val = cstar * 500.0 + (200.0 if plan is not None else 0.0) + (u.cost * 15.0 if u else 0.0)
                candidates.append((val, card, plan is None))

        candidates.sort(key=lambda x: -x[0])
        actions: list[tuple[HandCard, int, bool]] = []
        used = set(occupied_slots) | set(blocked_slots or ())
        for _, card, is_worker in candidates:
            if len(actions) >= free_pop:
                break
            slot = preferred_slot_for_unit(card.name, self.playbook, used)
            if slot is None:
                break
            used.add(slot)
            actions.append((card, slot, is_worker))
        return actions

    def plan_worker_swap(
        self,
        hand_cards: list[HandCard],
        observed_stars: Optional[dict[int, int]] = None,
        touched_slots: Optional[set[int]] = None,
    ) -> Optional[tuple[int, HandCard, bool]]:
        """Return (old_slot, new_card, should_sell_old) for upgrading board with 3*/2*/core units!

        Priority order:
        1. ANY 3* unit in hand MUST go on board (replaces any <=2* / unknown / worker unit)!
        2. Any 2* core unit in hand replaces any 1* worker or 1* lower-priority unit!
        3. Any 1* P1 core unit replaces off-lineup worker or P2+ non-primary filler!
        NEVER sells a core lineup unit when swapping — only sells confirmed off-lineup workers!
        NEVER swaps a slot already touched this round (eliminates A<->B ping-pong!).
        """
        locked = touched_slots or set()
        on_board_star: dict[str, int] = {}
        for u in self.board.values():
            on_board_star[u.romaji] = max(on_board_star.get(u.romaji, 0), u.star)

        # Pick best waiting hand unit factoring in 3* > 5/6 primary-bond completion > major synergy breakpoint > 2* core > P1 core!
        cur_bonds = self.active_bond_counts()
        prim_cnt_sw = cur_bonds.get(self.playbook.primary_bond, 0)
        pb_tiers_sw = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
        target_pb_sw = 6 if 6 in pb_tiers_sw else (5 if 5 in pb_tiers_sw else (pb_tiers_sw[-1] if pb_tiers_sw else 6))
        best_card: Optional[HandCard] = None
        best_score: float = -1e9
        for card in hand_cards:
            if card.kind != "shikigami" or not card.name:
                continue
            rom = card.name
            cstar = max(1, getattr(card, "star", 1))
            bstar = on_board_star.get(rom, 0)
            if bstar >= cstar and cstar < 3:
                continue
            plan = self.playbook.unit_map.get(rom)
            u = UNIT_BY_ROMAJI.get(rom)
            syn_gain = self.synergy_breakpoint_gain(u.bonds, cur_bonds) if (u is not None and bstar == 0) else 0.0
            completes_prim_sw = bool(
                u is not None
                and bstar == 0
                and self.playbook.primary_bond in u.bonds
                and prim_cnt_sw < target_pb_sw
                and (prim_cnt_sw + 1) in pb_tiers_sw
                and (prim_cnt_sw + 1) >= 5
            )
            if cstar >= 3:
                sc = 10000.0 + syn_gain + (100.0 if plan else 0.0) + (u.cost * 15.0 if u else 0.0)
            elif plan is not None:
                is_primary = 1 if (u and self.playbook.primary_bond in u.bonds) else 0
                cost_w = (u.cost * 15.0 if u else 0.0) + (25.0 if (u and u.role == "main_dps") else 0.0)
                prim_cap_bonus = 600.0 if completes_prim_sw else 0.0
                sc = (400.0 if cstar == 2 else 150.0) + syn_gain + prim_cap_bonus + is_primary * 60.0 + cost_w - plan.priority * 25.0
            elif syn_gain >= 135.0 or rom in self.dynamic_roster:
                sc = 120.0 + syn_gain + (600.0 if completes_prim_sw else 0.0) + (u.cost * 12.0 if u else 0.0)
            else:
                continue
            if sc > best_score:
                best_score = sc
                best_card = card
        if best_card is None:
            return None

        cstar = max(1, getattr(best_card, "star", 1))
        best_plan = self.playbook.unit_map.get(best_card.name)
        best_u = UNIT_BY_ROMAJI.get(best_card.name)
        in_syn_gain = self.synergy_breakpoint_gain(best_u.bonds, cur_bonds) if (best_u is not None and on_board_star.get(best_card.name, 0) == 0) else 0.0

        # Build replaceable board slot candidates: (tier, syn_loss, star, cost, slot, should_sell)
        # Prefer replacing 0-synergy-loss units and NEVER break an active 4/6-tier bond for a weaker gain!
        primary_cnt = cur_bonds.get(self.playbook.primary_bond, 0)
        pb_tiers = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
        target_pb = 6 if 6 in pb_tiers else (5 if 5 in pb_tiers else (pb_tiers[-1] if pb_tiers else 6))
        needs_primary = bool(
            best_u is not None
            and self.playbook.primary_bond in best_u.bonds
            and primary_cnt < target_pb
        )
        completes_primary_tier = bool(needs_primary and (primary_cnt + 1) in pb_tiers and (primary_cnt + 1) >= 5)
        best_is_primary = bool(best_u is not None and self.playbook.primary_bond in best_u.bonds)
        # Never shatter an active 5/6-piece gold primary bond (or risk deleting an untracked primary unit at R14+!)
        # by blind-replacing an untracked slot with a non-primary unit (<3*) or a 1* copy when already at 6/6!
        # Guard target_pb >= 4 so 1-piece bonds (六道=(1,)) never block 1* worker swaps!
        protect_untracked_primary = bool(
            target_pb >= 4
            and cstar < 3
            and (
                (primary_cnt >= target_pb and (not best_is_primary or cstar <= 1))
                or (self.round_no >= 14 and not best_is_primary)
            )
        )
        is_midlate_p1_core = bool(
            best_plan is not None
            and best_plan.priority == 1
            and best_u is not None
            and best_u.cost >= 3
            and self.round_no >= 12
        )
        replaceable: list[tuple[int, float, int, int, int, bool]] = []
        if observed_stars and not protect_untracked_primary:
            for sl, ost in observed_stars.items():
                if sl in locked:
                    continue
                # Untracked slots: demote to Tier 2 (strictly AFTER known duplicates=Tier 0 & known workers=Tier 1!)
                # so we NEVER blindly recall an auto-deployed 5-cost (e.g. bf5d9e R20 雪御前) over a duplicate/worker!
                if sl not in self.board and (
                    cstar >= 3
                    or (ost == 1 and (cstar >= 2 or in_syn_gain >= 110.0 or (needs_primary and self.round_no >= 12) or is_midlate_p1_core))
                    or (ost == 2 and ((cstar >= 2 and best_u is not None and best_u.cost >= 4) or completes_primary_tier))
                ):
                    replaceable.append((2, 0.0, ost, 1, sl, False))

        # Count duplicates on board (removing a duplicate causes ZERO synergy loss!)
        rom_board_cnt = Counter(bu.romaji for bu in self.board.values())
        cur_total_syn = sum(self._bond_tier_value(b, c) for b, c in cur_bonds.items())
        want_front = bool(best_u and best_u.role in ("front_tank", "front_bruiser"))
        # Tuple format: (tier, -net_syn_delta, out_loss, star, row_pen, cost, slot, should_sell)
        # row_pen keeps frontliners on odd slots (1,3,5,7,9,11) and backline DPS on even slots (2,4,6,8,10,12)!
        replaceable_exact: list[tuple[int, float, float, int, int, int, int, bool]] = []
        for tier_u, loss_u, st_u, cost_u, sl_u, sell_u in replaceable:
            row_pen_u = 0 if ((sl_u % 2 == 1) == want_front) else 1
            replaceable_exact.append((tier_u, -in_syn_gain, loss_u, st_u, row_pen_u, cost_u, sl_u, sell_u))

        for bu in self.board.values():
            if bu.slot in locked:
                continue
            bplan = self.playbook.unit_map.get(bu.romaji)
            bu_def = UNIT_BY_ROMAJI.get(bu.romaji)
            bu_cost = bu_def.cost if bu_def else 1
            bu_primary = bool(bu_def and self.playbook.primary_bond in bu_def.bonds)
            is_dup_on_board = rom_board_cnt[bu.romaji] > 1
            out_loss = 0.0 if (is_dup_on_board or bu_def is None) else self.synergy_loss_on_remove(bu_def.bonds, cur_bonds)
            row_pen = 0 if ((bu.slot % 2 == 1) == want_front) else 1

            # Compute EXACT simultaneous swap synergy delta (removing bu AND adding best_card together)!
            # Prevents the classic 5/6 bug where removing a primary-bond unit looked like 0 loss while
            # falsely crediting +260 for 5->6 primary completion (resulting in 5-1+1 = still 5/6)!
            after_bonds = Counter(cur_bonds)
            if bu_def is not None and not is_dup_on_board:
                for b in set(bu_def.bonds):
                    after_bonds[b] = max(0, after_bonds.get(b, 0) - 1)
            if best_u is not None and on_board_star.get(best_card.name, 0) == 0:
                for b in set(best_u.bonds):
                    after_bonds[b] = after_bonds.get(b, 0) + 1
            after_total_syn = sum(self._bond_tier_value(b, c) for b, c in after_bonds.items())
            net_syn_delta = after_total_syn - cur_total_syn
            net_completes_primary = bool(
                completes_primary_tier
                and after_bonds.get(self.playbook.primary_bond, 0) > primary_cnt
            )
            breaks_primary_tier = bool(
                bu_primary
                and not is_dup_on_board
                and not best_is_primary
                and target_pb >= 4
                and primary_cnt >= 4
                and after_bonds.get(self.playbook.primary_bond, 0) < primary_cnt
                and any(after_bonds.get(self.playbook.primary_bond, 0) < t <= primary_cnt for t in pb_tiers)
            )
            if breaks_primary_tier and cstar < 3:
                continue
            # Never swap a unique primary-bond unit off the board for ANOTHER primary-bond unit while still < target_pb
            # (fixes 33ad04 R25 swapping 雪御前 over 鲸汐千姬 -> keeping 寒霜 stuck at 5/6 instead of hitting 6/6!).
            if (
                needs_primary
                and bu_primary
                and best_is_primary
                and not is_dup_on_board
                and bu.romaji != best_card.name
                and cstar < 3
            ):
                continue

            if bu.romaji == best_card.name and bu.star < cstar:
                replaceable_exact.append((0, -net_syn_delta, 0.0, bu.star, row_pen, bu_cost, bu.slot, False))
            elif is_dup_on_board and bu.romaji != best_card.name:
                # Duplicate copy on board contributes ZERO bonds -> Tier-0 swap out ONLY for the weaker/unequipped copy!
                # NEVER recall a 2*+ equipped 4/5-cost carry (fixes 0d707d 2* 雪御前+伤魂鸟 vs 1* phantom!),
                # while STILL swapping out an unequipped/weaker 2nd 2* duplicate (fixes 38e256 2x2* 禅冰雪女 & d6f4d3 2x2* 白藏主!).
                other_same = [o for o in self.board.values() if o.romaji == bu.romaji and o.slot != bu.slot]
                max_other_star = max((o.star for o in other_same), default=0)
                my_items_n = len(self.slot_souls.get(bu.slot, bu.souls))
                has_items_here = my_items_n > 0
                other_best_key = max(
                    ((o.star, len(self.slot_souls.get(o.slot, o.souls))) for o in other_same),
                    default=(0, 0),
                )
                my_key = (bu.star, my_items_n)
                protect_high_dup = bool(
                    bu_cost >= 4
                    and bu_primary
                    and (
                        my_key > other_best_key
                        or (has_items_here and my_key >= other_best_key)
                        or (my_key == other_best_key and bu.slot < min(o.slot for o in other_same))
                    )
                )
                if bu.star <= max_other_star and not protect_high_dup:
                    replaceable_exact.append(
                        (0, -net_syn_delta, 10.0 if has_items_here else 0.0, bu.star, row_pen, bu_cost, bu.slot, False)
                    )
            elif bu.is_worker or bplan is None:
                # Off-lineup worker: swap out even at 2* if we gain primary-bond / 5-cost power without breaking a 4+ tier!
                can_drop_worker = (
                    cstar >= 3
                    or net_syn_delta >= -40.0
                    or (needs_primary and not bu_primary and out_loss < 95.0)
                    or (cstar >= 2 and best_u is not None and best_u.cost >= 4 and out_loss < 95.0)
                )
                if can_drop_worker:
                    # After R11 (or for any 2* unit!), ALWAYS recall to bench first (never blind-sell a 2* early tank
                    # like 566e28 R03 2* 山童 / R07 2* 蟹姬!) so RGB hand scan confirms true unit identity before selling!
                    direct_sell_ok = self.round_no <= 11 and bu.star == 1 and out_loss == 0.0
                    replaceable_exact.append((1, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, direct_sell_ok))
            elif cstar >= 3 and bu.star < 3:
                replaceable_exact.append((2 if not bu_primary else 3, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif net_completes_primary and not bu_primary and bu.star <= 2 and (bu.star == 1 or bu_cost <= 4) and net_syn_delta > 0.0:
                # Completing 5/6 -> 6/6 (or 4/5 -> 5/5) ALWAYS beats holding a 1* non-primary 4-cost support (e.g. aoandon)!
                replaceable_exact.append((1, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif net_syn_delta > 40.0 and bu.star <= cstar:
                # Strictly positive TRUE net synergy upgrade; prefer dropping 1* units over 2* core units!
                t_syn = 2 if bu.star == 1 else 3
                replaceable_exact.append((t_syn, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif (
                needs_primary
                and not bu_primary
                and bu.star <= 2
                and (bu_cost <= 3 or bu.star == 1)
                and out_loss < 95.0
                and self.round_no >= 14
            ):
                # Never stay stuck at 5/6 primary bond because a secondary filler occupies the slot!
                t_prim = 2 if bu.star == 1 else 3
                replaceable_exact.append((t_prim, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif (
                needs_primary
                and not bu_primary
                and best_plan is not None
                and best_plan.priority == 1
                and best_u is not None
                and best_u.cost >= 4
                and bu.star <= 2
                and (bplan is None or bplan.priority >= 2 or bu_cost <= 2)
                and self.round_no >= 16
            ):
                # v125: Never strand 4/5-cost P1 primary carries (e.g. 503cf4 R28-31 shuten_douji & ibaraki_douji)
                # on bench at 4/6 primary bond just because a non-primary P2/<=2-cost filler has out_loss>=95!
                t_prim_carry = 3 if bu.star == 1 else 4
                replaceable_exact.append((t_prim_carry, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif cstar == 2 and bu.star == 1 and net_syn_delta >= -30.0 and (not bu_primary or (bplan and best_plan and bplan.priority > best_plan.priority)):
                replaceable_exact.append((2, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif best_plan and best_plan.priority == 1 and not bu_primary and bplan.priority > 1 and bu.star <= cstar and net_syn_delta >= -30.0:
                t_p1 = 3 if bu.star == 1 else 4
                replaceable_exact.append((t_p1, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))

        if not replaceable_exact:
            return None
        replaceable_exact.sort()
        _, _, _, _, _, _, old_slot, should_sell = replaceable_exact[0]
        return old_slot, best_card, should_sell

    def plan_bench_sells(self, hand_cards: list[HandCard], urgent: bool = False) -> list[HandCard]:
        """Select safe hand shikigami to sell (never sells souls, emblems, discover, protect).

        Respects the real 8-slot bench limit (`len(hand_cards) >= 8` blocks shop purchases!)
        while strictly protecting 4/5-cost pairs (`copies == 2`) from premature cleanup.
        """
        overflow = len(hand_cards) >= 8
        board_roms = {bu.romaji for bu in self.board.values()}
        avail_distinct = set(board_roms) | {
            c.name for c in hand_cards if c.kind == "shikigami" and c.name
        }
        sells_non_lineup: list[HandCard] = []
        sells_lineup: list[tuple[int, int, HandCard]] = []
        for card in hand_cards:
            if card.kind != "shikigami" or not card.name:
                continue
            rom = card.name
            cstar = max(1, getattr(card, "star", 1))
            # NEVER sell a 3* unit!
            if cstar >= 3:
                continue
            # 1. Always sell extra copies of a VISUALLY CONFIRMED 3* unit!
            if self.star_by_unit.get(rom, 0) >= 3:
                sells_non_lineup.append(card)
                continue
            # 2. Sell non-lineup cards (e.g. R25 free 5-cost chest drops!) first for huge gold + space,
            #    BUT NEVER sell low-confidence matches (score < 0.85), NEVER sell a 2* early/midgame
            #    stabilizer (R1-R14) when board still needs 2* strength, AND NEVER leave ourselves under-populated!
            if not self.is_lineup_unit(rom):
                if getattr(card, "score", 1.0) > 0.0 and getattr(card, "score", 1.0) < 0.85:
                    continue
                on_board = rom in board_roms
                if cstar >= 2 and self.round_no <= 14 and not overflow and self.board_strength_summary()["n_2star"] < 4:
                    continue
                # Protect early/mid 2-copy pairs (R1-R14) so they merge into 2* stabilizers instead of getting sold!
                if (
                    self.round_no <= 14
                    and not overflow
                    and not urgent
                    and (self.copies_owned(rom) == 2 or self.hand_counts.get(rom, 0) >= 2)
                    and self.board_strength_summary()["n_2star"] < 3
                ):
                    continue
                # Keep non-duplicate spare units on bench in R1-R13 so leveling Lv3->Lv5->Lv6 fills board immediately!
                min_needed = max(self.level + 1, 5)
                if (
                    not urgent
                    and not overflow
                    and self.round_no <= 13
                    and not on_board
                    and len(avail_distinct) <= min_needed
                ):
                    continue
                if self.round_no >= 6 or urgent or overflow or (not on_board and self.hand_counts.get(rom, 0) == 1 and len(hand_cards) >= 6):
                    sells_non_lineup.append(card)
                    avail_distinct.discard(rom)
                    continue
            # 3. STRICT LINEUP PROTECTION: NEVER sell selected-lineup cards at len(hand) <= 7 (urgent)!
            #    ONLY trim lineup cards on TRUE 8/8 hard bench overflow (or 9+ chest overflow), AND NEVER
            #    sell ANY unit that is not yet visually confirmed 2* on board, NEVER sell a 2-copy pair,
            #    and NEVER sell a P1/4-5-cost unit unless true 9+ chest overflow!
            if overflow and rom in self.playbook.unit_map:
                plan = self.playbook.unit_map[rom]
                u_def = UNIT_BY_ROMAJI.get(rom)
                cost = u_def.cost if u_def else 1
                copies = self.copies_owned(rom)
                is_high_cost_pair = cost >= 4 and copies == 2
                confirmed_2star_on_board = any(bu.romaji == rom and bu.star >= 2 for bu in self.board.values())
                # NEVER sell a lineup unit that hasn't even hit 2* on board yet (prevents breaking 2* merges)!
                if not confirmed_2star_on_board and len(hand_cards) < 9:
                    continue
                if is_high_cost_pair and len(hand_cards) < 9:
                    continue
                if cost >= 4 and plan.priority == 1 and len(hand_cards) < 9:
                    continue
                if cstar == 1:
                    if not plan.chase_3star:
                        if confirmed_2star_on_board and plan.priority >= 2:
                            sells_lineup.append((0, cost, card))
                        elif confirmed_2star_on_board and cost <= 2:
                            sells_lineup.append((1, cost, card))
                        elif confirmed_2star_on_board and cost == 3:
                            # v128: Break 8/8 full-bench deadlocks (fixes 074426 R25 46g@6HP shop_bench_full_no_roll!)
                            # by trimming spare 1* copies of non-3*-chase 3-costs already 2* on board!
                            sells_lineup.append((2, cost, card))
                        elif len(hand_cards) >= 9:
                            # Even on 9-card chest overflow, put 5-cost lineup units, 4-cost P1 carries & 2-copy pairs at
                            # the very last tiers (5/6) so 1-3 cost fillers sell first (protects 33ad04 R26 大岳丸!).
                            ov_tier = 6 if is_high_cost_pair else (5 if (cost >= 5 or (cost >= 4 and plan.priority == 1)) else (4 if plan.priority == 1 else 2))
                            sells_lineup.append((ov_tier, cost, card))
                    else:
                        # Identify the top-2 active 3* chases prioritizing main_dps (e.g. 山风/茨木/封阳君)
                        # then copy count & cost (v122 600-lobby ablated +3.16% Top-4, -0.097 Avg; fixes db5031
                        # buying & selling 山风 3x on 8/8 overflow!).
                        top2_chases = {
                            r_k
                            for _, _, _, _, r_k in sorted(
                                (
                                    (
                                        1 if self.copies_owned(r_k) >= 6 else 0,
                                        1 if (r_k in UNIT_BY_ROMAJI and UNIT_BY_ROMAJI[r_k].role == "main_dps") else 0,
                                        self.copies_owned(r_k),
                                        (UNIT_BY_ROMAJI[r_k].cost if r_k in UNIT_BY_ROMAJI else 1),
                                        r_k,
                                    )
                                    for r_k, p_k in self.playbook.unit_map.items()
                                    if p_k.chase_3star and self.star_by_unit.get(r_k, 0) < 3 and self.copies_owned(r_k) >= 4
                                ),
                                reverse=True,
                            )[:2]
                        }
                        is_protected_dps_chase = bool(
                            u_def is not None and u_def.role == "main_dps" and copies >= 4 and len(hand_cards) <= 8
                        )
                        if (
                            cost <= 3
                            and confirmed_2star_on_board
                            and rom not in top2_chases
                            and not is_protected_dps_chase
                            and copies <= 5
                        ):
                            sells_lineup.append((1, copies * 10 + cost, card))
                        elif len(hand_cards) >= 9 and cost <= 3 and copies <= 4 and confirmed_2star_on_board:
                            sells_lineup.append((2, copies * 10 + cost, card))
                elif cstar == 2 and cost <= 3 and confirmed_2star_on_board:
                    # True 8/8 deadlock: unit is ALREADY confirmed 2* on board and a redundant 2* copy sits on bench!
                    top2_chases = {
                        r_k
                        for _, _, _, _, r_k in sorted(
                            (
                                (
                                    1 if self.copies_owned(r_k) >= 6 else 0,
                                    1 if (r_k in UNIT_BY_ROMAJI and UNIT_BY_ROMAJI[r_k].role == "main_dps") else 0,
                                    self.copies_owned(r_k),
                                    (UNIT_BY_ROMAJI[r_k].cost if r_k in UNIT_BY_ROMAJI else 1),
                                    r_k,
                                )
                                for r_k, p_k in self.playbook.unit_map.items()
                                if p_k.chase_3star and self.star_by_unit.get(r_k, 0) < 3 and self.copies_owned(r_k) >= 4
                            ),
                            reverse=True,
                        )[:2]
                    }
                    is_protected_dps_chase2 = bool(
                        u_def is not None and u_def.role == "main_dps" and copies >= 4 and len(hand_cards) <= 8
                    )
                    if (not plan.chase_3star) or (rom not in top2_chases and not is_protected_dps_chase2 and copies <= 6):
                        sells_lineup.append((3, copies * 10 + cost, card))
        sells_lineup.sort(key=lambda item: (item[0], item[1]))
        return sells_non_lineup + [c for _, _, c in sells_lineup]

    def plan_interest_sells(self, hand_cards: list[HandCard]) -> list[HandCard]:
        """卡利息卖卡: sell 1-2 expendable bench cards right before combat if gold is 1-3 short of 10g interest!"""
        if self.no_interest_realm or not (2 <= self.round_no <= 15):
            return []
        if self.gold >= self.max_interest_gold:
            return []
        rem = self.gold % 10
        if rem == 0:
            return []
        need = 10 - rem
        if need > 3:
            return []

        # NEVER sell a non-duplicate bench unit for +1g interest if it leaves fewer distinct units
        # than current/target level (prevents fighting 4/5 right after leveling up at R10!)
        board_roms = {bu.romaji for bu in self.board.values()}
        has_board_obs = len(self.board) > 0 or self.observed_board_count > 0
        avail_distinct = set(board_roms) | {
            c.name for c in hand_cards if c.kind == "shikigami" and c.name
        }
        min_distinct = max(self.level, self.target_level_for_round())

        # Build prioritized expendable bench candidates (lowest value first; NEVER sell pairs, souls, or core P1!)
        cands: list[tuple[int, int, HandCard]] = []
        for card in hand_cards:
            if card.kind != "shikigami" or not card.name:
                continue
            rom = card.name
            u = UNIT_BY_ROMAJI.get(rom)
            val = u.cost if u else 1
            copies = self.copies_owned(rom)
            # Never break a 2* pair or 3* chase!
            if copies == 2 or (copies >= 6 and rom in self.playbook.unit_map):
                continue
            # Protect non-duplicate bench units needed to fill board population!
            if has_board_obs and rom not in board_roms and len(avail_distinct) <= min_distinct:
                continue
            if not self.is_lineup_unit(rom):
                if getattr(card, "score", 1.0) > 0.0 and getattr(card, "score", 1.0) < 0.85:
                    continue
                cands.append((0, val, card))  # Off-lineup / worker bench card -> sell first; NEVER sell lineup cards for interest!

        if not cands:
            return []
        cands.sort(key=lambda x: (x[0], x[1]))
        # Check if 1 or 2 expendable cards cross the 10g interest threshold cleanly
        total = 0
        chosen: list[HandCard] = []
        rem_distinct = set(avail_distinct)
        for _, val, card in cands:
            if has_board_obs and card.name not in board_roms and len(rem_distinct) <= min_distinct:
                continue
            chosen.append(card)
            if card.name not in board_roms:
                rem_distinct.discard(card.name)
            total += val
            if total >= need:
                return chosen
            if len(chosen) >= 2:
                break
        return []

    # --- Board Row Positioning (Front Odd / Back Even) -----------------------

    def expected_row_for_unit(self, romaji: str) -> Optional[str]:
        """Return 'front' (odd slots 1,3,5,7,9,11) or 'back' (even slots 2,4,6,8,10,12) for a unit."""
        plan = self.playbook.unit_map.get(romaji)
        if plan is not None:
            return "front" if (plan.position % 2 == 1) else "back"
        u = UNIT_BY_ROMAJI.get(romaji)
        if u is None:
            return None
        if u.role in ("front_tank", "front_bruiser", "melee_dps"):
            return "front"
        if u.role in ("main_dps", "sub_dps", "fire_support", "shield_support"):
            return "back"
        return None

    def plan_row_reposition(
        self,
        observed_stars: Optional[dict[int, int]] = None,
        unverified_slots: Optional[set[int]] = None,
        max_moves: int = 2,
    ) -> list[tuple[int, int, bool]]:
        """Plan up to `max_moves` board-to-board drags `(src, dst, is_swap)` to fix front/back row inversions
        caused by atomic worker swaps or game auto-deploys (e.g., 雪御前/封阳君/蝉冰雪女/雪童子 on odd front slots,
        or 梦山白藏主/雪女/花鸟卷 on even back slots). Prefers open-slot relocates (100% visually verifiable) first!
        """
        if not self.board or not observed_stars or len(observed_stars) < 2:
            return []
        unver = unverified_slots or set()
        occ: set[int] = set(observed_stars.keys()) | set(self.board.keys())
        virt_board: dict[int, BoardUnit] = dict(self.board)
        moved_slots: set[int] = set()
        moves: list[tuple[int, int, bool]] = []

        for _ in range(max_moves):
            misplaced: list[tuple[tuple, int, BoardUnit, str]] = []
            for sl, bu in virt_board.items():
                if sl in moved_slots or sl in unver or sl not in observed_stars:
                    continue
                desired = self.expected_row_for_unit(bu.romaji)
                if desired is None:
                    continue
                is_front_now = (sl % 2 == 1)
                if (desired == "front" and is_front_now) or (desired == "back" and not is_front_now):
                    continue
                u = UNIT_BY_ROMAJI.get(bu.romaji)
                role = u.role if u else ""
                cost = u.cost if u else 1
                # Focus on lineup units (and high-value carries/tanks) — never waste prep time moving 1g filler workers
                if bu.is_worker and cost <= 2 and role not in ("main_dps", "front_tank"):
                    continue
                is_carry_front = desired == "back" and role == "main_dps"
                prio = (
                    1 if not bu.is_worker else 0,
                    1 if is_carry_front else 0,
                    cost * 25 + bu.star * 20 + (30 if role == "main_dps" else 0) + len(bu.souls) * 10,
                )
                misplaced.append((prio, sl, bu, desired))

            if not misplaced:
                break
            misplaced.sort(key=lambda x: x[0], reverse=True)

            picked_move: Optional[tuple[int, int, bool]] = None
            for _, src_sl, bu, desired in misplaced:
                want_even = (desired == "back")
                open_row = [s for s in range(1, 13) if s not in occ and ((s % 2 == 0) == want_even)]
                if open_row:
                    pref = preferred_slot_for_unit(bu.romaji, self.playbook, occ)
                    if pref is not None and pref not in occ and ((pref % 2 == 0) == want_even):
                        dst_sl = pref
                    else:
                        u = UNIT_BY_ROMAJI.get(bu.romaji)
                        if want_even:
                            order = (10, 12, 8, 6, 4, 2) if (u and u.role == "main_dps") else (6, 4, 8, 2, 10, 12)
                        else:
                            order = (1, 3, 7, 5, 9, 11)
                        dst_sl = next((s for s in order if s in open_row), open_row[0])
                    picked_move = (src_sl, dst_sl, False)
                    occ.discard(src_sl)
                    occ.add(dst_sl)
                    virt_board.pop(src_sl, None)
                    virt_board[dst_sl] = bu
                    moved_slots.add(src_sl)
                    moved_slots.add(dst_sl)
                    break

                # Target row is 6/6 full -> check for a clean 1-drag mutual swap with a unit on the target row!
                u_src = UNIT_BY_ROMAJI.get(bu.romaji)
                src_cost = u_src.cost if u_src else 1
                src_role = u_src.role if u_src else ""
                best_partner: Optional[tuple[tuple, int]] = None
                for p_sl, p_bu in virt_board.items():
                    if p_sl in moved_slots or p_sl in unver or p_sl not in observed_stars:
                        continue
                    if (p_sl % 2 == 0) != want_even:
                        continue
                    p_desired = self.expected_row_for_unit(p_bu.romaji)
                    p_u = UNIT_BY_ROMAJI.get(p_bu.romaji)
                    p_cost = p_u.cost if p_u else 1
                    p_role = p_u.role if p_u else ""
                    if p_desired is not None and p_desired != desired:
                        # True mutual inversion swap: fixes BOTH units in 1 drag!
                        cand_key = (2, 1 if not p_bu.is_worker else 0, p_cost * 10 + p_bu.star * 10)
                    elif want_even and src_role == "main_dps" and src_cost >= 3 and p_role != "main_dps" and (p_bu.is_worker or p_cost < src_cost):
                        # Protect 3/4/5-cost main DPS carry over cheaper non-DPS unit when back row is 6/6 full
                        cand_key = (1, 1 if p_bu.is_worker else 0, -p_cost * 10 - p_bu.star * 5)
                    else:
                        continue
                    if best_partner is None or cand_key > best_partner[0]:
                        best_partner = (cand_key, p_sl)

                if best_partner is not None:
                    dst_sl = best_partner[1]
                    picked_move = (src_sl, dst_sl, True)
                    virt_board[src_sl], virt_board[dst_sl] = virt_board[dst_sl], virt_board[src_sl]
                    moved_slots.add(src_sl)
                    moved_slots.add(dst_sl)
                    break

            if picked_move is None:
                break
            moves.append(picked_move)

        return moves

    def apply_row_reposition(self, src_slot: int, dst_slot: int, is_swap: bool) -> None:
        """Atomically update brain.board & brain.slot_souls after a verified board-to-board reposition drag."""
        if is_swap:
            bu_a = self.board.get(src_slot)
            bu_b = self.board.get(dst_slot)
            if bu_a is not None:
                bu_a.slot = dst_slot
                self.board[dst_slot] = bu_a
            else:
                self.board.pop(dst_slot, None)
            if bu_b is not None:
                bu_b.slot = src_slot
                self.board[src_slot] = bu_b
            else:
                self.board.pop(src_slot, None)
            souls_a = self.slot_souls.pop(src_slot, None)
            souls_b = self.slot_souls.pop(dst_slot, None)
            if souls_a is not None:
                self.slot_souls[dst_slot] = souls_a
            if souls_b is not None:
                self.slot_souls[src_slot] = souls_b
        else:
            bu = self.board.pop(src_slot, None)
            if bu is not None:
                bu.slot = dst_slot
                self.board[dst_slot] = bu
            souls = self.slot_souls.pop(src_slot, None)
            if souls is not None:
                self.slot_souls[dst_slot] = souls

    # --- Optimal Soul & Emblem Matching --------------------------------------

    def plan_soul_equips(
        self,
        hand_cards: list[HandCard],
        observed_stars: Optional[dict[int, int]] = None,
        excluded_slots: Optional[dict[str, set[int]]] = None,
    ) -> list[tuple[HandCard, int]]:
        """Match every soul & emblem in hand to the mathematically best open-slot board unit."""
        if not self.board and not observed_stars:
            return []
        virtual_souls: dict[int, list[str]] = {slot: list(s_list) for slot, s_list in self.slot_souls.items()}
        for slot, u in self.board.items():
            cur = virtual_souls.setdefault(slot, [])
            for it in u.souls:
                if it not in cur and len(cur) < 2:
                    cur.append(it)
        actions: list[tuple[HandCard, int]] = []
        excl_map = excluded_slots or {}

        # Process emblems FIRST so random souls never fill up the only non-primary emblem holder's 2/2 slots!
        kind_order = {"emblem": 0, "soul": 1, "protect": 2}
        equip_cards = sorted(
            (c for c in hand_cards if c.kind in kind_order),
            key=lambda c: (kind_order[c.kind], 0 if (c.kind == "emblem" and extract_bond_from_badge(c.name) == self.playbook.primary_bond) else 1),
        )
        has_byakuzou_on_board = any(bu.romaji == "yume_san_byakuzou" for bu in self.board.values())
        for card in equip_cards:
            excl = excl_map.get(card.name, set())
            if card.kind == "protect":
                # 守护之印 ONLY equips when 梦山白藏主 is actually deployed on the board!
                # Eliminates the 96.8% off-board bounce loop when 白藏主 sits on bench or was sold!
                if not has_byakuzou_on_board or self.protect_equipped_once:
                    continue
                target_slot = self._pick_protect_slot(
                    observed_stars=observed_stars,
                    excluded=excl | self.slot_protect_ineligible,
                )
                if target_slot is not None:
                    actions.append((card, target_slot))
                continue

            if card.kind == "emblem":
                bond = extract_bond_from_badge(card.name)
                emblem_excl = set(excl)
                for sl, bad_bonds in self.slot_emblem_ineligible.items():
                    if (bond and bond in bad_bonds) or (card.name in bad_bonds):
                        emblem_excl.add(sl)
                slot = self._pick_emblem_slot(
                    card.name, virtual_souls, excluded=emblem_excl, observed_stars=observed_stars
                )
                if slot is None and observed_stars:
                    # Fallback: NEVER let a primary/synergy-crossing emblem sit idle in hand!
                    # Prefer untracked slots NOT assigned to same-bond playbook units so we avoid bouncing off same-bond units!
                    syn = self.synergy_breakpoint_gain((bond,)) if bond else 0.0
                    same_bond_pref_slots = {
                        up.position
                        for up in self.playbook.units
                        if bond and UNIT_BY_ROMAJI.get(up.romaji) and bond in UNIT_BY_ROMAJI[up.romaji].bonds
                    }
                    if bond == self.playbook.primary_bond or syn >= 65.0 or self.round_no >= 14:
                        cands = sorted(
                            (
                                s
                                for s in observed_stars.keys()
                                if s not in emblem_excl
                                and len(virtual_souls.get(s, [])) < 2
                                and not (
                                    s in self.board
                                    and UNIT_BY_ROMAJI.get(self.board[s].romaji)
                                    and bond in UNIT_BY_ROMAJI[self.board[s].romaji].bonds
                                )
                            ),
                            key=lambda s: (
                                1 if s in same_bond_pref_slots else 0,
                                -observed_stars[s],
                                len(virtual_souls.get(s, [])),
                            ),
                        )
                        if cands:
                            slot = cands[0]
                if slot is not None:
                    virtual_souls.setdefault(slot, []).append(card.name)
                    actions.append((card, slot))
                continue

            if card.kind == "soul":
                bench_tight = len(hand_cards) >= 7
                slot = self._pick_soul_slot(
                    card.name,
                    virtual_souls,
                    excluded=excl,
                    observed_stars=observed_stars,
                    bench_tight=bench_tight,
                )
                if slot is None and observed_stars and self.round_no >= 7:
                    # Fallback: equip onto untracked slots, BUT NEVER dump an attack soul (破势/狂骨/网切) onto a
                    # known fire_support/shield_support/front_tank (e.g. 薰/雪女!) — hold until a DPS arrives unless bench is full!
                    sdef = SOUL_BY_ROMAJI.get(card.name)
                    is_atk = bool(sdef and sdef.category == "attack")
                    if (not is_atk) or bench_tight or self.round_no >= 20:
                        cands = sorted(
                            (
                                s
                                for s in observed_stars.keys()
                                if s not in excl
                                and len(virtual_souls.get(s, [])) < 2
                                and not (
                                    is_atk
                                    and s in self.board
                                    and UNIT_BY_ROMAJI.get(self.board[s].romaji) is not None
                                    and UNIT_BY_ROMAJI[self.board[s].romaji].role in ("fire_support", "shield_support", "front_tank")
                                    and not bench_tight
                                )
                            ),
                            key=lambda s: (
                                0 if ((s % 2 == 0) == is_atk) else 1,
                                -observed_stars[s],
                                len(virtual_souls.get(s, [])),
                            ),
                        )
                        if cands:
                            slot = cands[0]
                if slot is not None:
                    virtual_souls.setdefault(slot, []).append(card.name)
                    actions.append((card, slot))

        return actions

    def _pick_protect_slot(
        self,
        observed_stars: Optional[dict[int, int]] = None,
        excluded: Optional[set[int]] = None,
    ) -> Optional[int]:
        excl = excluded or set()
        has_flat_obs = bool(observed_stars and len(observed_stars) >= 2)
        pos = self.playbook.hakuzosu_protect_pos
        # Score EVERY eligible on-board unit by combat power (cost + star + main_dps + equipped souls),
        # with a mild tie-breaker for hakuzosu_protect_pos — so 5-cost 2-soul 雪御前 on slot 8 ALWAYS
        # gets 守护之印 over a 1* 3-cost 鲸汐千姬 that happened to sit on slot 10 (fixes 43107c R22!).
        best_slot, best_sc = None, -1.0
        for slot, bu in self.board.items():
            if slot in excl or bu.has_protect or bu.romaji == "yume_san_byakuzou":
                continue
            if has_flat_obs and slot not in observed_stars:
                continue
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            cost = u.cost if u else 1
            n_souls = len(self.slot_souls.get(slot, bu.souls))
            sc = (
                cost * 22.0
                + bu.star * 24.0
                + (35.0 if u and u.role == "main_dps" else 0.0)
                - (35.0 if u and u.role in ("fire_support", "front_tank") else 0.0)
                + n_souls * 12.0
                + (10.0 if (pos is not None and slot == pos) else 0.0)
            )
            if sc > best_sc:
                best_sc = sc
                best_slot = slot
        if best_slot is not None:
            return best_slot
        # Fallback 2: untracked board units (prefer backline even slots & highest stars; never self-target 白藏主!)
        if observed_stars:
            cands = sorted(
                (
                    s
                    for s in observed_stars.keys()
                    if s not in excl
                    and not (
                        s in self.board
                        and (self.board[s].has_protect or self.board[s].romaji == "yume_san_byakuzou")
                    )
                ),
                key=lambda s: (0 if s % 2 == 0 else 1, -observed_stars[s]),
            )
            if cands:
                return cands[0]
        return None

    def _pick_emblem_slot(
        self,
        emblem_name: str,
        virtual_souls: dict[int, list[str]],
        excluded: set[int] | None = None,
        observed_stars: Optional[dict[int, int]] = None,
    ) -> Optional[int]:
        bond = extract_bond_from_badge(emblem_name)
        best_slot, best_sc = None, -1.0
        has_flat_obs = bool(observed_stars and len(observed_stars) >= 2)
        for slot, bu in self.board.items():
            if excluded and slot in excluded:
                continue
            # Never drag an emblem onto an empty phantom slot absent from a flat board scan!
            if has_flat_obs and slot not in observed_stars:
                continue
            equipped = virtual_souls.get(slot, [])
            if len(equipped) >= 2 or emblem_name in equipped:
                continue
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            # Never waste an emblem on a unit that ALREADY has that bond!
            if bond and u and bond in u.bonds:
                continue
            if bond and any(extract_bond_from_badge(e) == bond for e in equipped):
                continue
            sc = 50.0 + bu.star * 15.0
            if bond == self.playbook.primary_bond:
                sc += 60.0
                # Special synergy: 黑童子 + 海国纹章!
                if bu.romaji == "kuro_douji" and bond == "海国":
                    sc += 40.0
                # Special synergy: 久次良 + 回响纹章!
                if bu.romaji == "kujira" and bond == "回响":
                    sc += 40.0
            elif bond in self.playbook.secondary_bonds:
                sc += 30.0
            else:
                # Off-lineup emblem: still equip on lowest-priority open unit if late game so slot isn't wasted,
                # or skip early if main carry still needs combat souls
                if self.round_no < 14:
                    continue
                sc = 10.0 - (u.cost if u else 1)
            # Prefer units with 2 empty slots so we don't block main carry's 2nd soul
            if len(equipped) == 0:
                sc += 12.0
            if sc > best_sc:
                best_sc = sc
                best_slot = slot
        return best_slot

    def _pick_soul_slot(
        self,
        soul_romaji: str,
        virtual_souls: dict[int, list[str]],
        excluded: set[int] | None = None,
        observed_stars: Optional[dict[int, int]] = None,
        bench_tight: bool = False,
    ) -> Optional[int]:
        sdef = SOUL_BY_ROMAJI.get(soul_romaji)
        if sdef is None:
            return None
        tank_souls = frozenset({"bangjing", "niepanzhihuo", "beifu", "dizangxiang", "jingji", "qingnvfang"})
        is_tank_soul = soul_romaji in tank_souls
        # Combat-power ladder (User Directive: higher-cost & higher-star units hold #1 priority for souls!):
        # 2* 5g (158) > 2* 4g (126) > 1* 5g (120) > 2* 3g (90) > 1* 4g (88) > 2* 2g (60) > 2* 1g (38)!
        cost_power_tbl = {1: 0.0, 2: 22.0, 3: 52.0, 4: 88.0, 5: 120.0}
        star_power_tbl = {1: 0.0, 2: 38.0, 3: 95.0}
        best_slot, best_sc = None, -1e9
        has_flat_obs = bool(observed_stars and len(observed_stars) >= 2)
        for slot, bu in self.board.items():
            if excluded and slot in excluded:
                continue
            # Never drag a soul onto an empty phantom slot absent from a flat board scan!
            if has_flat_obs and slot not in observed_stars:
                continue
            equipped = virtual_souls.get(slot, [])
            if len(equipped) >= 2 or soul_romaji in equipped:
                continue
            u = UNIT_BY_ROMAJI.get(bu.romaji)
            plan = self.playbook.unit_map.get(bu.romaji)
            role = u.role if u else "sub_dps"
            pref = plan.preferred_souls if plan else (u.preferred_souls if u else ())

            # HARD ROLE-MATCH GUARD (User Directive: NEVER put attack souls like 破势/狂骨 onto 薰/座敷/雪女/鲸汐千姬!):
            # Hold attack souls cleanly in hand until a real DPS/bruiser is on board (only allow emergency overflow
            # when bench is >=7 full or R22+ AND heavily penalized so any DPS/bruiser ALWAYS wins!).
            if (
                sdef.category == "attack"
                and role in ("fire_support", "shield_support", "front_tank")
                and soul_romaji not in pref
            ):
                if not bench_tight and self.round_no < 22:
                    continue
                sc = float(sdef.role_weights.get(role, 20.0)) - 200.0
                if sc > best_sc:
                    best_sc = sc
                    best_slot = slot
                continue

            sc = float(sdef.role_weights.get(role, 30.0))

            # Explicit preferred soul bonus
            if soul_romaji in pref:
                rank_bonus = 32.0 - pref.index(soul_romaji) * 5.0
                sc += max(14.0, rank_bonus)

            # High-power unit priority: HIGH COST + HIGH STAR + CORE ROLE!
            if bu.is_worker or bu.romaji not in self.playbook.unit_map:
                sc -= 60.0
            cost = u.cost if u else 1
            sc += cost_power_tbl.get(min(5, max(1, cost)), 120.0)
            sc += star_power_tbl.get(min(3, max(1, bu.star)), 95.0)
            is_p1_core = plan is not None and plan.priority == 1
            if sdef.category == "attack":
                if role == "main_dps":
                    sc += 34.0 + (12.0 if is_p1_core else 0.0)
                elif role == "front_tank" and soul_romaji not in pref:
                    sc -= 35.0
            elif is_tank_soul:
                if role in ("front_tank", "front_bruiser"):
                    sc += 34.0 + (10.0 if is_p1_core else 0.0)
                elif role == "shield_support":
                    sc += 18.0
                elif role == "main_dps" and soul_romaji not in pref:
                    # v129: Strongly keep tank souls off 4/5-cost main_dps (2* 5g cost+star = +158 -> -150 keeps
                    # 蚌精/青女房 on tanks/supports instead of clogging 2* 大岳丸/荒川 in 7a0aa7 #2 R34!).
                    sc -= 150.0
                elif role == "fire_support" and soul_romaji not in pref:
                    sc -= 28.0
            else:
                # Fire / utility souls (招财猫/火灵/狰/钓瓶火/木魅/魍魉之匣)
                if role in ("fire_support", "shield_support"):
                    sc += 24.0
                elif (role == "main_dps" or (role == "front_bruiser" and cost >= 5)) and soul_romaji not in pref:
                    # v129: Never let 2* 5g carries (酒吞童子 in b8113e #2, 荒川之主 in 7a0aa7 #2!) steal 火灵/招财猫
                    # from supports/tanks (2* 5g = +158 -> -150 leaves fire souls on 青行灯/海坊主/座敷!).
                    sc -= 150.0
            if plan is not None and cost <= 1 and not plan.chase_3star and bu.star <= 2 and self.round_no >= 11:
                sc -= 45.0
            if plan and plan.chase_3star:
                sc += 10.0

            if sc > best_sc:
                best_sc = sc
                best_slot = slot

        # Also evaluate UNTRACKED 2*/3* board units (e.g. a 2* 妖刀姬 on slot 10 after an auto-deploy/swap drift)
        # so open high-star carries ALWAYS receive role-matched souls ahead of 1* workers!
        # v131 HARD ROLE-MATCH GUARD (fixes 5c3a0f R10 equipping 伤魂鸟 onto untracked slot 2 = 薰 2* over tracked 山风!):
        # NEVER blind-equip an attack soul onto an UNTRACKED slot whenever a tracked LINEUP DPS/bruiser exists!
        best_bu = self.board.get(best_slot) if best_slot is not None else None
        has_tracked_lineup_dps = bool(
            best_bu is not None
            and not best_bu.is_worker
            and best_bu.romaji in self.playbook.unit_map
            and best_sc >= 0.0
        )
        if observed_stars and self.round_no >= 7 and not (sdef.category == "attack" and has_tracked_lineup_dps):
            want_back = sdef.category == "attack"
            for sl, st in observed_stars.items():
                if sl in self.board or (excluded and sl in excluded):
                    continue
                if st < 2:
                    continue
                if sdef.category == "attack" and not (bench_tight or self.round_no >= 17):
                    continue
                eq_u = virtual_souls.get(sl, [])
                if len(eq_u) >= 2 or soul_romaji in eq_u:
                    continue
                # Score below tracked 4/5-cost carries & 2* 3-cost carries, above 1-cost workers!
                row_match = (sl % 2 == 0) == want_back
                u_sc = 85.0 + st * 22.0 + (20.0 if row_match else 0.0) + (8.0 if len(eq_u) == 0 else 0.0)
                if u_sc > best_sc:
                    best_sc = u_sc
                    best_slot = sl

        # Don't waste T0 BiS soul on a temporary 1* worker before R7 unless defending a win streak!
        if best_slot is not None and best_slot in self.board and self.round_no <= 6 and self.streak < 2:
            bu = self.board[best_slot]
            if (bu.is_worker or bu.romaji not in self.playbook.unit_map) and sdef.tier_score >= 90.0:
                return None
        return best_slot

    # --- Grigri, Discover, Hyakki & Realm Decisions --------------------------

    def choose_grigri_action(self, options: list[GrigriOption]) -> tuple[str, GrigriOption]:
        """Return ('refresh', opt) or ('pick', opt)."""
        scored = [
            (score_grigri(o.name, o.quality, self.playbook, self.round_no, self.realm), o)
            for o in options
        ]
        # Check if any weak option still has its 1 free refresh AND top option isn't already S-tier (88+)
        best_score = max(sc for sc, _ in scored)
        if self.auto_refresh_grigri and best_score < 88.0:
            refreshable = [
                (sc, o)
                for sc, o in scored
                if o.refresh_left > 0 and should_refresh_grigri(sc, o.quality, self.round_no)
            ]
            if refreshable:
                refreshable.sort(key=lambda item: item[0])
                return "refresh", refreshable[0][1]
        scored.sort(key=lambda item: -item[0])
        return "pick", scored[0][1]

    def choose_discover_option(self, options: list[DiscoverOption]) -> DiscoverOption:
        """Pick the highest-value Discover (发现御魂/发现纹章/发现式神) option!"""
        best_opt, best_sc = options[0], -1e9
        for opt in options:
            sc = 0.0
            if opt.kind == "emblem":
                bond = extract_bond_from_badge(opt.name)
                syn = self.synergy_breakpoint_gain((bond,)) if bond else 0.0
                if bond == self.playbook.primary_bond:
                    sc = 200.0 + syn
                elif bond in self.playbook.secondary_bonds:
                    sc = 140.0 + syn
                else:
                    sc = 40.0 + syn * 0.6
            elif opt.kind == "soul":
                sdef = SOUL_BY_ROMAJI.get(opt.name)
                sc = sdef.tier_score if sdef else 50.0
                # Bonus if directly matches an open preferred soul slot on our board!
                virtual_souls = {s: list(u.souls) for s, u in self.board.items()}
                slot = self._pick_soul_slot(opt.name, virtual_souls)
                if slot is not None:
                    bu = self.board[slot]
                    plan = self.playbook.unit_map.get(bu.romaji)
                    if plan and opt.name in plan.preferred_souls:
                        sc += 50.0
            elif opt.kind == "shikigami":
                sc = self.score_shop_card(ShopCard(1, opt.name, opt.display, 1, (0, 0)))
            if sc > best_sc:
                best_sc = sc
                best_opt = opt
        return best_opt

    def choose_hyakki_loot(self, loot: list[dict]) -> Optional[dict]:
        """Pick the highest-value loot card during Hyakki draft ('鬼' round)."""
        if not loot:
            return None
        best, best_sc = loot[0], -1e9
        for item in loot:
            sc = 0.0
            if item["kind"] == "emblem":
                bond = extract_bond_from_badge(item["name"])
                sc = 220.0 if bond == self.playbook.primary_bond else (150.0 if bond in self.playbook.secondary_bonds else 55.0)
            elif item["kind"] == "soul":
                sdef = SOUL_BY_ROMAJI.get(item["name"])
                sc = (sdef.tier_score if sdef else 50.0)
                for plan in self.playbook.units:
                    if item["name"] in plan.preferred_souls:
                        sc += 25.0
                        break
            elif item["kind"] == "shikigami":
                u = UNIT_BY_ROMAJI.get(item["name"])
                sc = (u.cost * 18.0 if u else 20.0) + (60.0 if self.is_lineup_unit(item["name"]) else 0.0)
            # Slight center bias for click reliability
            sc -= abs(item["xy"][0] - 640) / 1000.0
            if sc > best_sc:
                best_sc = sc
                best = item
        return best

    def choose_realm_vote(self, options: dict[str, tuple[int, int]]) -> Optional[tuple[str, tuple[int, int]]]:
        """Vote according to configured realm_vote ('auto' / 'none' / specific S4 realm)."""
        pref = str(getattr(self, "realm_vote", "auto") or "auto").strip()
        if pref in ("none", "不投票"):
            return None
        if pref not in ("auto", "自动", "智能优选"):
            if pref in options:
                return pref, options[pref]
            if pref in ("善见城", "善见域"):
                for alias in ("善见城", "善见域"):
                    if alias in options:
                        return alias, options[alias]
        priority = (
            "孔雀国",     # Free primary-bond emblem at R1 -> easiest 6/9 synergy 1st place!
            "常世之国",   # All 3 grigris are GOLD -> huge skill ceiling!
            "香行域",     # Free 5-cost unit at R1!
            self.playbook.preferred_realm,
            "铃鹿山",
            "月之海",
            "真言塔",
            "净佛刹",
            "错季森",
            "熏香域",
        )
        for r in priority:
            if r in options:
                return r, options[r]
        # Avoid 善见城/善见域 if anything else exists
        for r, xy in options.items():
            if r not in ("善见城", "善见域"):
                return r, xy
        first = next(iter(options.items()), None)
        return first
