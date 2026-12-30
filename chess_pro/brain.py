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

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional

import numpy as np

from chess_pro.catalog import (
    BOND_TIERS,
    ECON_GRIGRI_KEYWORDS,
    LineupPlaybook,
    SOUL_BY_ROMAJI,
    UNIT_BY_ROMAJI,
    extract_bond_from_badge,
    get_playbook,
    preferred_slot_for_unit,
    score_grigri,
    should_refresh_grigri,
    unit_wants_front_row,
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
        self._alive_drop_pending: Optional[int] = None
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
            #    v145a: On 返金符咒 (level-up gold refund!), allow up to +35g upward jumps so refunded gold isn't rejected!
            # 2) Reject single-digit tens-clip drops (51->5, 65->5, 23->3, 20->0):
            #    - Outside shop (not in_shop), you CANNOT spend gold (only earn/sell), so ANY 20+ -> <10 drop
            #      (same-round OR cross-round!) is a mid-animation OCR tens-digit clip!
            #    - Inside shop, every tap ALREADY decrements self.gold immediately in Python, so ANY sudden drop
            #      >= 12g into <10 (or >= 15g single-frame drop) is an OCR clip (fixes 08c119/dbd845/d58012 R17 返金符咒!).
            has_refund_gr = any("返金" in gn for gn in self.grigris_picked)
            max_shop_up = 35 if has_refund_gr else 15
            up_spike = (
                (in_shop and same_round and gold > self.gold + max_shop_up)
                or (self.round_no <= 3 and not self.no_interest_realm and gold > 35)
            )
            tens_clip = (
                (
                    not in_shop
                    and self.gold >= 20
                    and gold < 10
                    and (self.gold - gold) >= 20
                )
                or (
                    in_shop
                    and self.gold >= 15
                    and gold < 10
                    and (self.gold - gold) >= 12
                )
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
            prev_exp_cur = self.exp_cur
            prev_exp_max = self.exp_max
            self.exp_cur, self.exp_max = exp_cur, exp_max
            # Ground-truth S4 exp_max -> level table:
            # Lv1..Lv7 are a strict 1-to-1 bijection ({2:1, 6:2, 10:3, 18:4, 24:5, 36:6, 48:7}).
            # v169a (CRITICAL! Fixes 14f194 #3 R30 burning 72g & 3e5523 #2 R31 burning 68g clicking Lv9->Lv10 EXP!):
            # Live S4 screenshots prove BOTH Lv8 ('八阶') AND Lv9 ('九阶') share exp_max == 66!
            # Never overwrite real '九阶' back to 8; require either 2 consecutive '九阶' reads or an observed
            # 8->9 EXP wrap (prev_exp_cur >= 50 -> exp_cur <= 20) so 1-frame OCR glitches stay 100% rejected!
            exp_lv_exact = {2: 1, 6: 2, 10: 3, 18: 4, 24: 5, 36: 6, 48: 7}.get(exp_max)
            if exp_lv_exact is not None:
                level = exp_lv_exact
                self._lv9_confirm_cnt = 0
            elif exp_max == 66:
                if self.level < 8:
                    level = 8
                    self._lv9_confirm_cnt = 0
                elif self.level >= 9:
                    level = max(self.level, level or self.level)
                    self._lv9_confirm_cnt = 0
                elif level == 9:
                    exp_wrapped_8_to_9 = (prev_exp_max == 66 and prev_exp_cur >= 50 and exp_cur <= 20)
                    self._lv9_confirm_cnt = getattr(self, "_lv9_confirm_cnt", 0) + 1
                    if exp_wrapped_8_to_9 or self._lv9_confirm_cnt >= 2:
                        level = 9
                        self._lv9_confirm_cnt = 0
                    else:
                        level = 8
                else:
                    self._lv9_confirm_cnt = 0
                    if level is None or level < 8:
                        level = 8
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
            # v139 Anti-OCR-glitch guard: 4+ players rarely vanish in a single frame (fixes cd5007 R22 6->R23 2->R25 4!);
            # require 2 consecutive agreeing low reads whenever alive drops by >=4 (or >3 pre-R17)!
            big_drop = (self.alive_players - alive_players >= 4) or (
                self.round_no <= 16 and self.alive_players - alive_players > 3
            )
            if not big_drop:
                self.alive_players = alive_players
                self._alive_drop_pending = None
            else:
                if self._alive_drop_pending is not None and abs(alive_players - self._alive_drop_pending) <= 1:
                    self.alive_players = alive_players
                    self._alive_drop_pending = None
                else:
                    self._alive_drop_pending = alive_players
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
                u_st = UNIT_BY_ROMAJI.get(unit.romaji)
                u_cost = u_st.cost if u_st else 1
                # v158b Regression for e6b3b6 (R21 1* 5-cost 寻森小鹿男 on slot 10 hallucinated as 3* at R22
                # from adjacent 3* 山风 gold-badge bleed -> auto-sold TWO real 5-cost 寻森小鹿男 copies at R23 & R25!):
                # A 1* 4/5-cost unit with < 6 tracked copies CANNOT physically jump 1* -> 3* in a single scan!
                if (
                    star >= 3
                    and unit.star == 1
                    and u_cost >= 4
                    and self.star_by_unit.get(unit.romaji, 0) < 2
                    and self.owned_copies_ledger.get(unit.romaji, 0) < 6
                ):
                    continue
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
            # User Directive (v133): 七角山6级最好先追2个3星，7级继续追3星！
            # Push Lv6 cleanly -> slow-roll Lv6 until 2x 3* hit -> immediately push Lv7 & continue chasing
            # 3rd/4th 3* at Lv7 -> push Lv8/Lv9 for 5-cost 寻森小鹿男 & 言灵!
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
            obs_3 = sum(1 for st in self.observed_stars.values() if st >= 3)
            n3 = max(len(board_3 | ledger_3), obs_3)
            if r <= 4:
                return 3
            if r <= 7:
                return 5
            if self.playbook.key == "qijiaoshan":
                # v134 Cost-Tier Odds Alignment:
                # - Lv5 (1g=28% peak!): if a 1g core (薰/白狼) is already 7-8 copies (1-2 away from 3*) at R10-12
                #   with healthy HP (>42) & >50g bank, slow-roll excess at Lv5 to finish 1st 3* cheaply!
                near_1g_lv5 = (
                    self.level == 5
                    and 10 <= r <= 12
                    and n3 == 0
                    and self.hp > 42
                    and self.gold >= 52
                    and any(
                        p_k.chase_3star
                        and UNIT_BY_ROMAJI.get(r_k) is not None
                        and UNIT_BY_ROMAJI[r_k].cost == 1
                        and 7 <= self.copies_owned(r_k) <= 8
                        for r_k, p_k in self.playbook.unit_map.items()
                    )
                )
                if near_1g_lv5:
                    return 5
                if n3 >= 5 or (n3 >= 4 and r >= 23) or r >= 25:
                    return 9
                # At Lv7 once 3x 3* are already done at R19+, flex Lv8 dynamically if no remaining 2/3g chase is close (>=6 copies)!
                has_close_23g_chase = any(
                    p_k.chase_3star
                    and UNIT_BY_ROMAJI.get(r_k) is not None
                    and UNIT_BY_ROMAJI[r_k].cost in (2, 3)
                    and self.star_by_unit.get(r_k, 0) < 3
                    and 6 <= self.copies_owned(r_k) <= 8
                    for r_k, p_k in self.playbook.unit_map.items()
                )
                s_qjs_lv = self.board_strength_summary()
                if (
                    n3 >= 4
                    or (n3 >= 3 and r >= 19)
                    or r >= 21
                    # v179a (fixes 9b6da4 qijiaoshan R19-R20 dying at 4 HP with 104g at Lv7 & 7x2*!):
                    # Mega-bank / bleeding 6+x2* Lv7 qijiaoshan MUST unlock Lv8 cleanly instead of dying with 104g!
                    or (self.level == 7 and s_qjs_lv["n_2star"] >= 6 and (self.gold >= 72 or (r >= 19 and self.hp <= 28 and self.gold >= 48)))
                ):
                    return 8
                # v138/v155d: Mega-bank OR R17 bleeding Lv7 unlock (fixes b583c0 & 843dc0/91602d trapped at Lv6 on R17
                # with 1x3* or 6x2* while bleeding at 21-38 HP — unlocks 7th unit + 寻森小鹿男 4g odds cleanly!):
                if (
                    n3 >= 2
                    or r >= 18
                    or (r >= 16 and self.hp <= 32 and n3 == 0)
                    or (r >= 16 and self.hp <= 28 and self.gold >= 75)
                    or (r >= 17 and self.hp <= 42 and n3 >= 1)
                    or (r >= 17 and self.hp <= 34 and s_qjs_lv["n_2star"] >= 6)
                ):
                    return 7
                return 6
            if r <= 12:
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
        # v134 Cost-Tier Odds Specialization:
        # - 平安京 has ZERO P1/P2 5-cost units (2-4g core -> Lv8 3-4g=59%): if Lv8 board is NOT yet stabilized
        #   (<5x2* and 妖刀姬<2* before R24 and EXP<36), keep rolling at Lv8 instead of draining 56g into Lv9;
        #   once stabilized (5+x2* or 妖刀姬>=2* + 4+x2* or 3* or R24+ near-finish), push Lv9 cleanly for +1 unit slot!
        if self.playbook.key == "pinganjing" and arch == "fast8":
            paj_lv9_ready = (
                (s["n_2star"] >= 5 and (primary_solid or self.hp >= 40))
                or (self.star_by_unit.get("youtou_hime", 0) >= 2 and s["n_2star"] >= 4 and primary_solid)
                or s["n_3star"] >= 1
                or (r >= 24 and self.hp >= 36 and (self.gold >= 30 or self.exp_cur >= 36))
            )
            return self.playbook.final_level if paj_lv9_ready else 8
        # - Triple-5g comps (海国: 大岳丸/荒川/言灵; 六道: 平将门/月读/言灵) jump 18%->32% 5g odds at Lv9:
        #   unlock Lv9 cleanly at R20+ once stabilized with >=4x2* & healthy HP!
        triple_5g_lv9_ready = (
            self.playbook.key in ("haiguo", "liudao")
            and s["n_2star"] >= 4
            and ((r >= 20 and self.hp >= 38) or (r >= 21 and self.hp >= 30))
        )
        # Do NOT burn 66g rushing Lv9 at R21-24 with an un-upgraded 1* board or broken <5/6 primary synergy
        # (fixes 6fc478 R21-R23 rushing Lv9 with 4/6 大江山 & 0 茨木/酒吞!),
        # AND DO break the R23-R29 Lv8 deadlock when 5/6-6/6 primary & HP>=36 (fixes 75e3db #3 stuck Lv8 R20-R29!)
        prim_or_unknown = primary_solid or self.playbook.key == "liudao" or (s["primary_bond_count"] == 0 and not self.board)
        lv8_ready = (
            triple_5g_lv9_ready
            or (primary_solid and s["n_2star"] >= 4)
            or (primary_solid and r >= 22 and self.hp >= 32 and s["n_2star"] >= 4)
            or (primary_solid and r >= 23 and self.hp >= 34 and s["n_2star"] >= 3)
            or (r >= 22 and self.hp >= 18 and self.streak >= 3 and s["n_2star"] >= 4 and (prim_or_unknown or s["primary_bond_count"] >= 4))
            or (s["n_2star"] >= 5 and self.hp >= 40 and (prim_or_unknown or r >= 22))
            or (prim_or_unknown and r >= 21 and self.hp >= 34 and s["n_2star"] >= 4)
            or s["n_3star"] >= 1
            or (
                self.gold >= 52
                and r >= 20
                and ((prim_or_unknown and s["n_2star"] >= 4) or (self.gold >= 60 and self.exp_cur >= 36))
            )
            or (r >= 22 and s["n_2star"] >= 6 and (self.hp >= 20 or (s["n_2star"] >= 7 and self.hp >= 15)))
            or (r >= 24 and self.hp >= 36 and self.gold >= 30)
        )
        if lv8_ready:
            return self.playbook.final_level
        return 8

    def _board_carry_upgrade_status(self) -> tuple[bool, bool]:
        """v156a: Return (has_2star_high_carry, has_real_3star) from live tracked board/stars.
        - has_2star_high_carry: True if any 4/5-cost P1 carry/tank in playbook is already >= 2*.
        - has_real_3star: True if any cost>=2 unit (NEVER a 1g worker like korouka 3* in bce487!) is >= 3*.
        """
        has_2star_high_carry = False
        for up in self.playbook.units:
            u = UNIT_BY_ROMAJI.get(up.romaji)
            if u is None or up.priority != 1 or u.cost < 4:
                continue
            if u.role not in ("main_dps", "front_tank") and u.cost < 5:
                continue
            st = max(
                self.star_by_unit.get(up.romaji, 0),
                max((bu.star for bu in self.board.values() if bu.romaji == up.romaji), default=0),
            )
            if st >= 2:
                has_2star_high_carry = True
                break
        has_real_3star = any(
            bu.star >= 3 and (UNIT_BY_ROMAJI.get(bu.romaji) is None or UNIT_BY_ROMAJI[bu.romaji].cost >= 2)
            for bu in self.board.values()
        )
        return has_2star_high_carry, has_real_3star

    def gold_reserve(self) -> int:
        """Dynamic gold reserve: STRICT 50g max interest (or 70/80g on 修行) through mid-late game,
        spending ONLY excess interest above 50g to level up (升阶) & slow-roll, and ALL-IN only
        in true survival (hp <= 26), max-level Lv9 carry-upgrade rolldowns, or true R24+ endgame!
        """
        if self.no_interest_realm:
            return 0  # 善见城/善见域 has NO interest — spend every gold!

        r = self.round_no
        hp = self.hp
        alive = self.alive_players
        # Only hoard above 50g for 修行·小(70)/修行·大(80) while genuinely healthy (hp >= 72, or early R<=9 hp >= 62)
        # AND not bleeding on a mid-game -4+ loss streak or stuck on a 1x2* paper board!
        # v149d/v155d: Fixes f9b97b (1x2* hoarding 61/80g) AND 843dc0 (R10-R11 HP=70->62 streak=-4..-5 hoarding 79/80g at Lv5!).
        s_cap = self.board_strength_summary() if (r >= 11 and (self.max_interest_gold > 50 or (13 <= r <= 17 and hp <= 55))) else None
        paper_board_mid = bool(
            s_cap is not None
            and s_cap["n_units"] >= 4
            and s_cap["n_3star"] == 0
            and (s_cap["n_2star"] <= 1 or (s_cap["n_2star"] <= 2 and self.streak <= -3 and hp <= 52))
        )
        xiuxing_safe = (
            (hp >= 72 if r >= 10 else hp >= 62)
            and not (r >= 10 and self.streak <= -4 and hp < 78)
            and not (r >= 11 and paper_board_mid and hp < 75)
        )
        cap_gold = self.max_interest_gold if xiuxing_safe else min(50, self.max_interest_gold)
        near = self.near_upgrade_units()

        # 1. TRUE SURVIVAL / FINAL SHOWDOWN ALL-IN — never die with 50 gold!
        # Require r >= 22 for alive <= 2 so a mid-game OCR flicker NEVER wipes 50g interest!
        if hp <= 26 or (alive <= 2 and r >= 22):
            return 0
        if hp <= 36 or (alive <= 3 and r >= 23):
            # v163c: Keep 10g buffer at 七角山 Lv6 (27..36 HP) once 2x3* already hit so it never burns to 1g
            # and traps itself at Lv6 for 4 rounds (fixes cec636 R16-R19 trapped at Lv6 with 1g!).
            if self.playbook.key == "qijiaoshan" and self.level == 6 and hp > 26:
                s_q36 = self.board_strength_summary()
                if s_q36["n_3star"] >= 2:
                    return 10
            return 10 if (self.level < self.playbook.final_level and not near) else 0

        # 2. True endgame (R24+) & R22-R23 late-game rolldown (v156a):
        if r >= 24:
            return 0
        # v156a: Already at max level (Lv9) -> NO level-up left to hoard 50g for!
        # Fixes 2728fe (liudao R21 Lv9 45g 40HP doing 0 rolls while holding 1* 月读/平将门/阿修罗!).
        if self.level >= self.playbook.final_level and r >= 18:
            has_2star_hc, _ = self._board_carry_upgrade_status()
            if r >= 22 or hp <= 42:
                return 0 if (hp <= 45 or not has_2star_hc) else 10
            if r >= 21 or not has_2star_hc or hp <= 48:
                return 0 if hp <= 42 else 10
            return 20
        if r >= 22:
            if self.level < self.playbook.final_level and len(self.board) >= 6:
                s22 = self.board_strength_summary()
                has_2star_hc22, has_real_3s22 = self._board_carry_upgrade_status()
                # Fixes 8a5718/69b5a0/645fc9 sitting on 17-21g doing 0-1 rolls at R22 with 1* carries!
                if s22["n_2star"] <= 3 or (not has_2star_hc22 and not has_real_3s22 and s22["n_2star"] <= 4 and hp <= 52):
                    return 0 if (hp <= 36 or s22["n_2star"] <= 2) else 10
            return 20 if self.level < self.playbook.final_level else 10

        # 3. Mid-Late game (R15-21): HOLD MAX INTEREST (50g / 70g) when healthy (hp > 38)!
        #    Spend ONLY excess gold ABOVE cap_gold to push Lv7 -> Lv8 -> Lv9 & slow-roll!
        #    Exception A: R19+ with hp <= 46 and still stuck <= Lv7 -> drop reserve to 30g to hit Lv8 immediately!
        #    Exception B: fast8/fast9 ALREADY at Lv8 in R17-21 (or hp <= 48) with unstabilized / 1*-carry board ->
        #    roll down to 10-20g on tracked live boards so we ACTUALLY 2* our 4/5-cost carries (v156a)!
        if 15 <= r <= 21:
            # v163a: Check Lv8 fast8/fast9 carry-stabilization BEFORE the generic `hp <= 38: return 30` cap!
            # Previously line `if hp <= 38: return 30` short-circuited BEFORE Lv8 stabilization (making 9cb756 R19-R20
            # freeze on 29-30g at HP=38 with only 4x2* instead of rolling down to 10g to 2* carries!).
            if (
                self.level >= 8
                and self.effective_archetype() in ("fast8", "fast9")
                and (r >= 17 or hp <= 38 or (r >= 15 and hp <= 46))
            ):
                s = self.board_strength_summary()
                actual_board = max(len(self.board), self.observed_board_count)
                has_tracked_board = len(self.board) >= 6
                has_2star_hc, has_real_3s = self._board_carry_upgrade_status()
                if 0 < actual_board < self.level and (hp <= 48 or (actual_board >= 5 and r == 17 and self.gold >= 14)):
                    return 10
                prim_tiers = BOND_TIERS.get(self.playbook.primary_bond, (1,))
                prim_target = max(t for t in prim_tiers if t <= 6) if any(t <= 6 for t in prim_tiers) else prim_tiers[-1]
                prim_low = min(4, prim_target)
                # Once Lv8 board is ACTUALLY stabilized at R19+ with healthy HP (>=42) AND real upgrades
                # (NOT a 1g korouka 3* + 1* 鬼使黑 like bce487, or 4x2* 0-2*-carry like 645fc9!), hold 50g for Lv9!
                if has_tracked_board:
                    lv8_econ_ready = (
                        r >= 19
                        and hp >= 46
                        and (s["primary_bond_count"] >= min(5, prim_target) or self.playbook.key == "liudao")
                        and (
                            has_real_3s
                            or s["n_2star"] >= 6
                            or (s["n_2star"] >= 5 and (has_2star_hc or self.playbook.key == "liudao"))
                            or (s["n_2star"] >= 4 and has_2star_hc and (s["primary_bond_count"] >= prim_target or self.playbook.key == "liudao"))
                        )
                    )
                else:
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
                needs_carry_stabilize = (
                    s["primary_bond_count"] < prim_target
                    or s["n_2star"] < 4
                    or (has_tracked_board and not has_2star_hc and not has_real_3s and s["n_2star"] < 5)
                )
                if needs_carry_stabilize:
                    if has_tracked_board:
                        # v156a: Real tracked Lv8 board (fixes 645fc9 R17/R20/R21, 8a5718 R19-21, 69b5a0 R20-21,
                        # bce487 R19-20, c4c59f R20-21, 9cb756 R19-20!): roll down to 10g (0g if <=2x2* & hp<=52!)
                        if r >= 19 and s["n_2star"] <= 2:
                            return 0 if (hp <= 42 or r >= 21) else 10
                        if r == 17 and (s["n_2star"] <= 2 or (s["primary_bond_count"] < prim_target and self.gold < 36)):
                            return 10
                        if r >= 19 and (s["n_2star"] <= 3 or s["primary_bond_count"] < prim_target):
                            return 10
                        if not has_2star_hc and not has_real_3s:
                            return 10 if hp <= 45 else 20
                    else:
                        if r >= 19 and actual_board >= 6 and s["n_2star"] <= 2:
                            return 10
                        if r >= 17 and actual_board >= 6 and s["n_2star"] <= 1:
                            return 20
                        if r >= 19 and hp <= 48 and actual_board >= 6 and prim_low >= 2 and 0 < s["primary_bond_count"] < prim_low:
                            return 10
                    return 20 if hp <= 38 else 30
            if hp <= 38 or (r >= 19 and hp <= 46 and self.level < 8):
                return 30
            # v171b/v181b (名家三/四阶 R15-R17 Lv6/Lv7 paper-board anti-bleed — fixes d052ca/aab5a6/1fe61f
            # sitting on 51g with 1-2x2* at R15-R17 while bleeding out before Lv8!): allow stabilizing rolls to 30g (20g if hp<=40)!
            if (
                15 <= r <= 17
                and self.level in (6, 7)
                and hp <= (52 if r <= 16 else 46)
                and self.effective_archetype() in ("fast8", "fast9")
                and len(self.board) >= 5
            ):
                s_15 = s_cap if s_cap is not None else self.board_strength_summary()
                if s_15["n_3star"] == 0 and (
                    s_15["n_2star"] <= 2
                    or (r <= 16 and s_15["n_2star"] <= 3 and self.streak <= -3 and hp <= 48)
                ):
                    return 20 if (hp <= 40 and s_15["n_2star"] <= 2) else 30
            # v163c: 七角山 R15-R17 Lv6 anti-bleed roll (fixes b3b509 holding 51g for 4 rounds at 45 HP with 0-1x3*!):
            # dip to 30g (20g if hp<=40) to hit the 2x3* spike 2-3 rounds earlier before HP collapses to 24!
            if self.playbook.key == "qijiaoshan" and self.level == 6 and 15 <= r <= 17 and hp <= 48:
                s_q15 = s_cap if s_cap is not None else self.board_strength_summary()
                if s_q15["n_3star"] < 2:
                    return 20 if hp <= 40 else 30
            if self.streak >= 4 and self.level < self.playbook.final_level:
                # Defending 4+ win streak (+3g/turn): allow 10g dip only for exact level-up!
                return max(40, cap_gold - 10)
            return cap_gold

        # 4. Mid game (R10-14): strict 50g max interest!
        if 10 <= r <= 14:
            if hp <= 42:
                return 30
            if (
                13 <= r <= 14
                and self.level >= 6
                and hp <= 55
                and paper_board_mid
                and self.effective_archetype() in ("fast8", "fast9")
            ):
                # v149d/v171b: Paper 1-2x2* board at R13-R14 Lv6+ with HP<=55 -> allow stabilizing rolls (30g if -4+ streak)!
                return 30 if (self.streak <= -4 and hp <= 52) else 40
            if self.streak >= 3:
                return max(40, cap_gold - 10)
            return cap_gold

        # 5. Early game (R1-9): sprint cleanly to 50g max interest!
        if r <= 4:
            return 10 if self.streak >= 3 else 20
        if self.streak >= 3:
            return max(40, cap_gold - 10)
        return cap_gold

    def _min_affordable_refresh_gold(self) -> int:
        """Minimum gold required BEFORE paying 2g to refresh so we NEVER roll into unbuyable gold!
        - Universal invariant: g >= 3 (refreshing at g<=2 leaves 0g, which can buy ZERO cards!).
        - At Lv8/Lv9 (outside qijiaoshan/no_interest): enforce g - 2 >= cheapest still-needed carry cost
          AND protect 5g carry purchases in BOTH rule & hybrid modes (fixes 2d8959 R26/R27 & 6c0f99 R28!).
        """
        min_g = 3
        if self.level >= 8 and not self.no_interest_realm and self.playbook.key != "qijiaoshan":
            min_need_cost: Optional[int] = None
            needs_5cost_p1 = False
            for up in self.playbook.units:
                u = UNIT_BY_ROMAJI.get(up.romaji)
                if u is None:
                    continue
                st = self.star_by_unit.get(up.romaji, 0)
                copies = self.copies_owned(up.romaji)
                if up.priority == 1 and u.cost >= 5 and st < 2:
                    needs_5cost_p1 = True
                want_2star = st < 2 and copies < 3 and (up.priority == 1 or u.cost >= 4 or copies >= 1)
                want_3star = st < 3 and 3 <= copies <= 8 and (
                    (u.cost >= 4 and up.priority == 1)
                    or (up.chase_3star and (u.cost >= 3 or copies >= 6))
                )
                if want_2star or want_3star:
                    if min_need_cost is None or u.cost < min_need_cost:
                        min_need_cost = u.cost
            if min_need_cost is None:
                min_need_cost = 4
            if self.hp > 12:
                min_g = max(min_g, 2 + min(5, min_need_cost))
            min_5g_guard_hp = 12 if needs_5cost_p1 else 20
            if self.hp > min_5g_guard_hp:
                min_g = max(min_g, 7)
        return min_g

    def decide_economy_action(self, free_refresh: int = 0) -> str:
        """Economy policy: supports 'rule', 'hybrid' (small-model + safety), and 'neural' (pure small-model)."""
        # v135: Old policy_net weights were trained on pre-v133 Fast-8 qijiaoshan and cut reroll6 1st-place rate
        # in half (4% vs 8%, Avg 4.32 vs 4.03 in 100-seed sim) -> use verified rule engine for reroll6 in hybrid!
        if self.policy_mode == "rule" or not self.policy_net.loaded or (self.policy_mode == "hybrid" and self.effective_archetype() == "reroll6"):
            return self._decide_economy_rule(free_refresh=free_refresh)

        # Level-up ALWAYS takes priority over free_refresh so free refreshes roll at the higher level's 4/5-cost odds!
        if free_refresh > 0:
            if self._decide_economy_rule(free_refresh=0) == "level_up":
                return "level_up"
            return "free_refresh"

        probs = self.policy_net.predict_economy_probs(extract_econ_features(self))
        can_level = self.level < self.playbook.final_level and self.gold >= self.exp_click_cost
        all_in_now = self.hp <= 26 or self.round_no >= 24 or (self.alive_players <= 2 and self.round_no >= 22)
        min_ref_gold = self._min_affordable_refresh_gold()
        can_refresh = self.gold >= min_ref_gold and self.refreshes_this_round < (30 if all_in_now else 12) and self.round_no >= 5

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
            # v130/v133/v172a: NEVER let hybrid NN refresh hijack Priority-1 level_up, healthy Lv8->Lv9 interest
            # banking (f43466/1c8666!), OR waste early rolls before Lv6 on reroll6!
            lv9_bank_guard = bool(
                rule_act == "stop"
                and self.level == 8
                and self.target_level_for_round() >= 9
                and self.round_no >= 22
                and self.hp >= 38
                and not self.no_interest_realm
            )
            if (
                not can_refresh
                or rule_act == "level_up"
                or lv9_bank_guard
                or (self.effective_archetype() == "reroll6" and self.level < 6 and self.hp > 42)
                or self.gold < self.gold_reserve() + 2
            ):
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
            eff_cap_nn = self.max_interest_gold if (self.hp >= (72 if self.round_no >= 10 else 62) and not (self.round_no >= 10 and self.streak <= -4 and self.hp < 78)) else min(50, self.max_interest_gold)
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
                self.effective_archetype() == "reroll6"
                and (
                    (self.level == 6 and self.board_strength_summary()["n_3star"] < 2 and self.round_no <= 17)
                    or (self.playbook.key == "qijiaoshan" and self.level == 7 and self.board_strength_summary()["n_3star"] < 4 and self.round_no <= 21)
                )
                and self.hp > 28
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
        cap_gold = self.max_interest_gold if (self.hp >= (72 if r >= 10 else 62) and not (r >= 10 and self.streak <= -4 and self.hp < 78)) else min(50, self.max_interest_gold)
        exp_cost = self.exp_click_cost
        gold_to_level = max(1, clicks_to_level) * exp_cost
        target_lv = self.target_level_for_round()
        summary = self.board_strength_summary()

        # 1. Fast-8 / Fast-9 S4 spike: hit Lv7 on tempo (R14-R15) & Lv8 cleanly on R17-R19 instead of
        #    stalling at Lv7 through R20-R21 (fixes 108836 R21 Lv8, 3ecfd2 R20 Lv8, a82d9f/d62908 R19 Lv8!).
        #    v143a/v155e: NEVER suicide Lv7->Lv8 at R16-R17 leaving <16g on weak/paper boards (1d131a/dac1d8/0a9a9f),
        #    BUT at R17 with 6/6 primary bond + >=3x2* + >=8g roll left (96a57c!), spike Lv8 cleanly instead of
        #    blowing 54g rolling at Lv7 and trapping ourselves at Lv7 until death!
        if (self.effective_archetype() in ("fast8", "fast9") or (self.effective_archetype() == "reroll7" and target_lv >= 8)) and lv == 7:
            if self.effective_archetype() in ("fast8", "fast9"):
                if r <= 16:
                    min_lv8_roll = 20 if self.hp > 24 else 16
                elif r == 17:
                    if summary["n_2star"] >= 5 or (summary["n_2star"] >= 3 and summary["primary_bond_count"] >= 6 and g - gold_to_level >= 8):
                        min_lv8_roll = 8
                    else:
                        min_lv8_roll = 16
                elif r == 18 and summary["n_2star"] <= 2 and self.hp > 18 and bool(self.board):
                    min_lv8_roll = 12
                else:
                    min_lv8_roll = 0
            else:
                min_lv8_roll = 16 if (r <= 16 and summary["n_2star"] <= 2) else 0
            if self.hp <= 38 and r >= 16 and g - gold_to_level >= max(min_lv8_roll, 16 if r <= 16 else min_lv8_roll):
                floor_low = min_lv8_roll if (r >= 17 and g - gold_to_level < 20) else 20
                return max(min_lv8_roll, min(reserve, floor_low))
            # v135: ALL fast8/fast9 comps spike Lv8 at R17 down to 20g (10 Lv8 rolls!), and R18-R19 down to 16g
            # (or 10g if HP<=42) so we NEVER stall at Lv7 through R19-R20 with 53g while the lobby hits Lv8/Lv9!
            if self.effective_archetype() in ("fast8", "fast9"):
                r18_floor = max(min_lv8_roll, 10 if self.hp <= 42 else 16)
                if r >= 18 and g - gold_to_level >= r18_floor:
                    return max(min_lv8_roll, min(reserve, r18_floor))
                if r >= 17 and g - gold_to_level >= max(min_lv8_roll, 20):
                    return max(min_lv8_roll, min(reserve, 20))
            if r >= 17 and g - gold_to_level >= max(min_lv8_roll, 30):
                return max(min_lv8_roll, min(reserve, 30))
            if r >= 18:
                return max(min_lv8_roll, min(reserve, 30))
            if min_lv8_roll > 0:
                return max(reserve, min_lv8_roll)
        # 1b. Fast-8 Lv6->Lv7 anti-stall (R14+): allow clean exact finish down to 40g at R14-15 (<=3 clicks),
        #     or down to 30g at R16+ (fixes 07ffe8 pinganjing sitting Lv6 at R17 with 52g!).
        if (
            self.effective_archetype() in ("fast8", "fast9")
            and lv == 6
            and r >= 14
        ):
            if r >= 16 and g - gold_to_level >= 30:
                return min(reserve, 30)
            if (
                14 <= r <= 15
                and clicks_to_level <= 3
                and max(40, cap_gold - 10) <= g - gold_to_level < cap_gold
            ):
                return min(reserve, max(40, cap_gold - 10))
        # 1b-lv6 (v148c/v149c/v151a). Fast-8/Fast-9 & 七角山 Lv5->Lv6 anti-stall (R11-R13):
        #     Preserve >=40g compound interest when healthy (fixes 58539d draining 50g->37g->16g & never hitting 50g!),
        #     and dip to 30g at R13+ ONLY when genuinely bleeding (hp <= 52, e.g. 0dcba4 R13 HP=49)!
        if (
            (self.effective_archetype() in ("fast8", "fast9") or self.playbook.key == "qijiaoshan")
            and lv == 5
            and target_lv >= 6
            and r >= 11
        ):
            if r >= 13 and self.hp <= 52 and g - gold_to_level >= 30:
                return min(reserve, 30)
            if (
                (r >= 13 or r == 12 or (r == 11 and (self.hp <= 62 or self.streak >= 2 or self.playbook.key == "qijiaoshan")))
                and clicks_to_level <= 3
                and max(40, cap_gold - 10) <= g - gold_to_level < cap_gold
                and (r >= 13 or self.hp <= 72 or self.streak >= 2 or self.playbook.key == "qijiaoshan")
            ):
                return min(reserve, max(40, cap_gold - 10))
        # 1c. 七角山 Lv6->Lv7 immediate spike once 2+ 3* hit (fixes 2f7426 sitting at Lv6 R17 with 51g & 2x3*
        #     and bleeding 47->27 HP before hitting Lv7 at R19!): allow exact finish down to 30g —
        #     or down to 0g when bleeding at R17+ with 1+3* & >=5x2* (3b5035/843dc0/91602d!) so Lv7 finishes cleanly!
        if (
            self.playbook.key == "qijiaoshan"
            and lv == 6
            and target_lv >= 7
        ):
            # v174a/v175d (fixes 906514 #5 & 62d970 R17 HP=37 G=27 stuck Lv6 with 2x3*!):
            # Once 2x3* already hit, keep >=30g interest when rich; otherwise finish Lv7 cleanly down to 0g at HP<=42 (or 10g at HP<=48)!
            if summary["n_3star"] >= 2 and g - gold_to_level >= 30:
                return min(reserve, 30)
            if summary["n_3star"] >= 2 and self.hp <= 42 and g >= gold_to_level:
                return 0
            if summary["n_3star"] >= 2 and self.hp <= 48 and g - gold_to_level >= 10:
                return min(reserve, 10)
            if (
                r >= 17
                and g >= gold_to_level
                and (
                    (summary["n_3star"] >= 1 and summary["n_2star"] >= 5 and self.hp <= 42)
                    or (summary["n_2star"] >= 6 and self.hp <= 34)
                )
            ):
                return 0
        # 2. Healthy Lv8 -> Lv9 cap push at R20+ once Lv8 board is stabilized!
        #    At R24+ (or R22+ with >=8g left), FINISH Lv9 immediately instead of sitting at 48/66 & rolling to 0!
        prim_tiers_lv9 = BOND_TIERS.get(self.playbook.primary_bond, (1,))
        prim_stab_req = 5 if self.playbook.key in ("hanshuang", "liudao") else min(
            6,
            max(t for t in prim_tiers_lv9 if t <= 6) if any(t <= 6 for t in prim_tiers_lv9) else prim_tiers_lv9[-1],
        )
        # v131/v139/v153a/v156b: Require full primary_bond (6/6) & real carry upgrades before burning <50g into
        # UNREACHABLE partial Lv9 EXP (fixes 69b5a0 R23 28g->3g, 645fc9 R22 4/6 冥府 20g, 8a5718 R23 3x2*!).
        prim_lv9_solid = (prim_stab_req < 4) or (summary["primary_bond_count"] >= prim_stab_req)
        has_tracked_lv9 = len(self.board) >= 6
        has_2star_hc_lv9, has_real_3s_lv9 = self._board_carry_upgrade_status()
        carry_ready_lv9 = (not has_tracked_lv9) or has_2star_hc_lv9 or has_real_3s_lv9 or summary["n_2star"] >= 5
        lv8_stabilized = (
            summary["n_2star"] >= 4
            or summary["n_3star"] >= 1
            or (r >= 23 and self.hp >= 42 and summary["n_2star"] >= 3 and prim_lv9_solid and carry_ready_lv9)
        )
        if lv == 8 and target_lv >= 9 and r >= 20 and lv8_stabilized:
            if r >= 24 and g >= gold_to_level:
                return 0
            if (
                r >= 22
                and clicks_to_level <= 17
                and (
                    (summary["n_2star"] >= 7 and self.hp >= 15)
                    or (summary["n_2star"] >= 6 and (self.hp >= 24 or g >= gold_to_level) and (r >= 24 or prim_lv9_solid))
                    or (self.streak >= 3 and summary["n_2star"] >= 4 and self.hp >= 18 and (prim_lv9_solid or self.playbook.key == "liudao") and carry_ready_lv9)
                    or (r >= 23 and self.hp >= 42 and summary["n_2star"] >= 3 and prim_lv9_solid and carry_ready_lv9)
                )
            ):
                # v129/v137/v139/v140/v141/v149a/v156b: Require solid primary bond & upgraded carries for R22-R23 Lv9 push!
                return 0 if r >= 23 else min(reserve, 4)
            if r >= 22 and self.hp >= 32 and g - gold_to_level >= 8:
                return min(reserve, 8)
            if r >= 21 and self.hp >= 34 and g >= 24 and (g >= gold_to_level or ((not has_tracked_lv9) or (prim_lv9_solid and carry_ready_lv9))):
                return min(reserve, 20)
            if r >= 20 and self.hp >= 38 and self.playbook.key in ("haiguo", "liudao") and g - gold_to_level >= 20:
                return min(reserve, 20)
            if r >= 20 and self.hp >= 42 and g - gold_to_level >= 30:
                return min(reserve, 30)
        # 3. Stuck below Lv8 at R19+ -> drop floor to 30g
        if r >= 19 and lv < 8:
            return min(reserve, 30)
        # 4. Early/Mid-game R05-R12 compound-interest-safe tempo (v145b/v150a/v151a):
        #    (a) Zero-interest-loss exact finish (Lv3->Lv4 / Lv4->Lv5): costs literally 0g interest while adding +1 unit!
        #    (b) Bleeding anti-open-fort guard: NEVER break 30g/40g compound interest at R07-R11 while healthy
        #        (restores Dec-16 36-47% Top-4 curve: R07 33g -> R10 50g -> R13 51g -> R16 Lv7 50g -> R17 Lv8 28g!).
        if 5 <= r <= 12 and lv <= 4 and lv < target_lv and clicks_to_level <= 3 and g >= gold_to_level:
            rem_after_lv = g - gold_to_level
            if rem_after_lv >= 20 and self.interest_for_gold(rem_after_lv) == self.interest_for_gold(g):
                return min(reserve, rem_after_lv)
            if lv == 3:
                if rem_after_lv >= 40:
                    return min(reserve, 40)
                if r >= 7 and rem_after_lv >= 30 and (self.hp <= 88 or self.streak >= 3 or self.streak <= -1 or r >= 8):
                    return min(reserve, 30)
                if r >= 8 and self.hp <= 70 and rem_after_lv >= 20:
                    return min(reserve, 20)
            elif lv == 4 and r >= 8:
                exp_gap_lv4 = max(0, self.exp_max - self.exp_cur) if self.exp_max > 0 else (clicks_to_level * 4)
                if r >= 11:
                    if clicks_to_level == 1 and g - exp_cost >= 47:
                        return min(reserve, 47)
                    if r >= 12 or self.hp <= 66 or self.playbook.key == "qijiaoshan":
                        if rem_after_lv >= 40:
                            return min(reserve, 40)
                        if self.hp <= 55 and rem_after_lv >= 30:
                            return min(reserve, 30)
                elif r == 10 and (exp_gap_lv4 > 2 or self.hp <= 66):
                    if rem_after_lv >= 40:
                        return min(reserve, 40)
                    if self.hp <= 58 and rem_after_lv >= 30:
                        return min(reserve, 30)
                elif r <= 9:
                    if rem_after_lv >= 40 and (self.hp <= 75 or self.streak >= 3):
                        return min(reserve, 40)
                    if self.hp <= 62 and rem_after_lv >= 30:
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

    def level_up_burst_plan(self, clicks_to_level: int, phase_mode: str = "备") -> tuple[int, bool, bool]:
        """v156b Single Source of Truth for BOTH brain._decide_economy_rule() and runner.py Step 1!
        Eliminates escape-flag drift between brain and runner (fixes 3b5035 R17 qjs Lv6 & lv7_capped_escape!).
        Returns (burst_floor, will_finish_burst, allow_partial_low_hp).
        """
        r = self.round_no
        g = self.gold
        lv = self.level
        exp_cost = self.exp_click_cost
        clicks = max(1, clicks_to_level)
        gold_to_level = clicks * exp_cost
        target_lv = self.target_level_for_round()
        summary = self.board_strength_summary()
        near = self.near_upgrade_units()
        eff_arch = self.effective_archetype()
        reserve = self.gold_reserve()
        lvl_floor = self.level_up_floor(clicks)
        eff_cap = self.max_interest_gold if (self.hp >= (72 if r >= 10 else 62) and not (r >= 10 and self.streak <= -4 and self.hp < 78)) else min(50, self.max_interest_gold)
        if phase_mode == "战" and not self.no_interest_realm:
            lvl_floor = max(lvl_floor, eff_cap)
        will_finish = clicks <= 20 and (g - gold_to_level >= lvl_floor)

        qjs_lv6_bleed_escape = bool(
            self.playbook.key == "qijiaoshan"
            and lv == 6
            and target_lv >= 7
            and r >= 17
            and g >= gold_to_level
            and (
                (summary["n_2star"] >= 6 and self.hp <= 34)
                or (summary["n_3star"] >= 1 and summary["n_2star"] >= 5 and self.hp <= 42)
            )
        )
        qjs_lv6_escape = bool(
            (
                (eff_arch == "reroll6" or self.playbook.key == "qijiaoshan")
                and lv == 6
                and target_lv >= 7
                and summary["n_3star"] >= 2
                and summary["n_2star"] >= 4
                and (self.hp > 15 or g >= gold_to_level)
            )
            or qjs_lv6_bleed_escape
        )
        prim_tiers_esc = BOND_TIERS.get(self.playbook.primary_bond, (1,))
        # v173b (fixes a4ce20 hanshuang #3 R28 stuck Lv8 at 5/6 寒霜!): hanshuang (雪御前 5g) & liudao (月读 5g)
        # only have FIVE non-5g primary units, so 5/6 IS already primary-solid — push Lv9 for 3x 5g odds (15% vs 5%)!
        prim_req_esc = 5 if self.playbook.key in ("hanshuang", "liudao") else min(
            6,
            max(t for t in prim_tiers_esc if t <= 6) if any(t <= 6 for t in prim_tiers_esc) else prim_tiers_esc[-1],
        )
        prim_solid_esc = (prim_req_esc < 4) or (summary["primary_bond_count"] >= prim_req_esc)
        has_tracked_esc = len(self.board) >= 6
        has_2star_hc_esc, has_real_3s_esc = self._board_carry_upgrade_status()
        carry_ready_esc = (not has_tracked_esc) or has_2star_hc_esc or has_real_3s_esc or summary["n_2star"] >= 5
        lv9_stab_escape = bool(
            lv == 8
            and target_lv >= 9
            and r >= 22
            and clicks <= 17
            and (
                (summary["n_2star"] >= 7 and self.hp >= 15)
                or (summary["n_2star"] >= 6 and (self.hp >= 24 or g >= gold_to_level) and (r >= 24 or prim_solid_esc))
                or (self.streak >= 3 and summary["n_2star"] >= 4 and self.hp >= 18 and (prim_solid_esc or self.playbook.key == "liudao") and carry_ready_esc)
                or (r >= 23 and self.hp >= 42 and summary["n_2star"] >= 3 and prim_solid_esc and carry_ready_esc)
            )
        )
        lv7_capped_escape = bool(
            eff_arch in ("fast8", "fast9")
            and lv == 7
            and target_lv >= 8
            and (
                (r >= 19 and summary["n_2star"] >= 6)
                or (r >= 20 and summary["n_2star"] >= 5)
            )
            and self.hp >= 10
            and (self.hp >= 15 or g >= gold_to_level)
            and summary["primary_bond_count"] >= 5
            and not any(s == 3 for _, s in near)
        )
        # v176a/v179a/v181a (fixes 1f3227, 9b6da4, AND 4c288d/8f7bdf/70b2a9 dying at Lv7 with 4-5x3*!):
        # Once >=3x3* & >=6x2* hit on 七角山 Lv7, ONLY defer Lv8 if a 3* chase is literally 1 copy away (8/9),
        # NEVER for a 7/9 unit — and unlock Lv8 down to HP>=16 (or any HP when g>=gold_to_level) so we get
        # 8th slot 思金神 (2 鬼火) + 8x higher 寻森小鹿男 odds!
        qjs_lv7_megabank = bool(
            g >= gold_to_level + 16
            and (g >= 72 or (r >= 19 and self.hp <= 28))
        )
        has_8copy_3star_esc = any(s == 3 and self.copies_owned(rm) >= 8 for rm, s in near)
        qjs_lv7_escape = bool(
            self.playbook.key == "qijiaoshan"
            and lv == 7
            and target_lv >= 8
            and summary["n_2star"] >= 6
            and (
                (
                    summary["n_3star"] >= 3
                    and (self.hp >= 16 or g >= gold_to_level)
                    and (summary["n_3star"] >= 4 or not has_8copy_3star_esc)
                )
                or qjs_lv7_megabank
            )
        )

        if will_finish:
            return lvl_floor, True, True
        if phase_mode == "战" and not self.no_interest_realm:
            return eff_cap, False, False
        if qjs_lv6_escape:
            return min(lvl_floor, reserve), False, True
        if lv7_capped_escape or qjs_lv7_escape:
            return 0, False, True
        if lv9_stab_escape:
            # v172a (fixes f43466 huyao #2 R32 & 1c8666 mingfu #2 R29 burning +15-25g interest drip-feeding partial
            # Lv8->Lv9 EXP down to 0-2g for 4 straight rounds while healthy at 46-65 HP!):
            # When healthy (hp >= 38) and Lv9 cannot finish THIS turn (will_finish == False), keep >= eff_cap (50g)
            # intact so we earn +1..+5g/turn interest and hit Lv9 1-2 rounds EARLIER with +15-25g more Lv9 roll gold!
            if not self.no_interest_realm and self.hp >= 38:
                return eff_cap, False, False
            return (0 if r >= 23 else min(lvl_floor, 4)), False, True
        if lv >= 8 and not self.no_interest_realm:
            allow_p8 = (r >= 21 and lvl_floor < eff_cap) and ((not has_tracked_esc) or (prim_solid_esc and carry_ready_esc))
            return (max(20, lvl_floor) if allow_p8 else eff_cap), False, False
        if lv < 8 and not self.no_interest_realm and r >= 22 and reserve < eff_cap:
            return min(lvl_floor, reserve), False, False
        if (
            lv == 7
            and not self.no_interest_realm
            and eff_arch in ("fast8", "fast9")
            and (
                (r >= 18 and self.hp > 34)
                or (r == 17 and self.hp > 38 and summary["n_2star"] >= 2)
            )
        ):
            return max(40, eff_cap - 10), False, False
        if lv == 7 and not self.no_interest_realm and eff_arch == "reroll7" and (r >= 19 or summary["n_3star"] >= 1):
            return min(eff_cap, lvl_floor), False, False
        return eff_cap, False, False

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
        qjs_lv5_1g_roll = (
            self.playbook.key == "qijiaoshan"
            and eff_arch == "reroll6"
            and lv == 5
            and target_lv == 5
            and g >= cap_gold + 2
        )
        eff_roll_lv = 5 if qjs_lv5_1g_roll else (7 if eff_arch == "reroll7" else self.playbook.target_roll_level)
        is_at_reroll_lv = (
            (eff_arch == "reroll6" and (lv in (6, 7) if self.playbook.key == "qijiaoshan" else lv == self.playbook.target_roll_level))
            or qjs_lv5_1g_roll
            or (eff_arch == "reroll7" and lv == 7)
        )
        if r <= 5:
            max_rolls = 0
        elif self.hp <= 26 or r >= 24 or (self.alive_players <= 2 and r >= 22) or (r >= 14 and g >= 75) or (self.hp <= 32 and g >= 40):
            max_rolls = 30  # Survival / final-showdown ALL-IN / mega-bank / v159b bleeding 40g+: NEVER strand 42-61g!
        elif r <= 14:
            max_rolls = 10 if (self.playbook.key == "qijiaoshan" and is_at_reroll_lv) else (6 if is_at_reroll_lv else 3)
        elif r <= 21 and self.hp > 38:
            if lv >= self.playbook.final_level:
                max_rolls = 24  # v156d: Max-level Lv9 roll-down (never cap at 8 rolls with 30g left!)
            elif self.playbook.key == "qijiaoshan" and is_at_reroll_lv:
                max_rolls = 20 if g >= 70 else 14
            elif lv >= 8 and g >= 24:
                max_rolls = 14
            else:
                max_rolls = 8 if (is_at_reroll_lv or lv >= 8) else 5
        else:
            max_rolls = 20 if (self.playbook.key == "qijiaoshan" and is_at_reroll_lv) else 14

        can_roll = (
            self.refreshes_this_round < max_rolls
            and g >= reserve + 2
            and g >= self._min_affordable_refresh_gold()
        )
        if healthy_loss_streak:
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
        # v119/v135/v155d: When reroll6 (七角山) ALREADY hit >=2x 3* & >=5x 2*+ at Lv6, OR is bleeding at R17+ with
        # a full 6x2* board (843dc0/91602d dying at Lv6!), pushing Lv7 (+1 unit + 寻森小鹿男 4g odds) is the #1 spike!
        # NEVER dump unreachable partial EXP at HP<=34 when g < gold_to_level (preserves da102f R19 HP=8 guard!).
        qjs_lv6_bleed_escape = bool(
            self.playbook.key == "qijiaoshan"
            and lv == 6
            and target_lv >= 7
            and r >= 17
            and g >= gold_to_level
            and (
                (summary["n_2star"] >= 6 and self.hp <= 34)
                or (summary["n_3star"] >= 1 and summary["n_2star"] >= 5 and self.hp <= 42)
            )
        )
        qjs_lv6_escape = bool(
            (
                (eff_arch == "reroll6" or self.playbook.key == "qijiaoshan")
                and lv == 6
                and target_lv >= 7
                and summary["n_3star"] >= 2
                and summary["n_2star"] >= 4
                and (self.hp > 15 or g >= gold_to_level)
            )
            or qjs_lv6_bleed_escape
        )
        # v129/v137/v139/v140/v141/v149a: Stabilized 7+x2* (HP>=15), 6x2* with solid primary bond (or R24+),
        # 3+ win-streak Lv8, or healthy 5/6-primary Lv8 board MUST unlock Lv9 — but NEVER dump unreachable partial
        # R22-R23 Lv9 EXP when primary bond is still 4/6 (fixes 183bca haiguo #5 R22-R23 34g->0g at 海国 4/6!).
        prim_tiers_esc = BOND_TIERS.get(self.playbook.primary_bond, (1,))
        # v173b (fixes a4ce20 hanshuang #3 R28 stuck Lv8 at 5/6 寒霜!): hanshuang (雪御前 5g) & liudao (月读 5g)
        # only have FIVE non-5g primary units, so 5/6 IS already primary-solid — push Lv9 for 3x 5g odds (15% vs 5%)!
        prim_req_esc = 5 if self.playbook.key in ("hanshuang", "liudao") else min(
            6,
            max(t for t in prim_tiers_esc if t <= 6) if any(t <= 6 for t in prim_tiers_esc) else prim_tiers_esc[-1],
        )
        prim_solid_esc = (prim_req_esc < 4) or (summary["primary_bond_count"] >= prim_req_esc)
        has_tracked_esc = len(self.board) >= 6
        has_2star_hc_esc, has_real_3s_esc = self._board_carry_upgrade_status()
        carry_ready_esc = (not has_tracked_esc) or has_2star_hc_esc or has_real_3s_esc or summary["n_2star"] >= 5
        lv9_stab_escape = bool(
            lv == 8
            and target_lv >= 9
            and r >= 22
            and clicks_to_level <= 17
            and (
                (summary["n_2star"] >= 7 and self.hp >= 15)
                or (summary["n_2star"] >= 6 and (self.hp >= 24 or g >= gold_to_level) and (r >= 24 or prim_solid_esc))
                or (self.streak >= 3 and summary["n_2star"] >= 4 and self.hp >= 18 and (prim_solid_esc or self.playbook.key == "liudao") and carry_ready_esc)
                or (r >= 23 and self.hp >= 42 and summary["n_2star"] >= 3 and prim_solid_esc and carry_ready_esc)
            )
        )
        # v152d/v155e: Capped Lv7 5-7x2* escape (fixes aaee49 R21-R25 & 96a57c/096e34 R19-R22 stuck at Lv7!):
        # when 6+ of 7 units are 2* at R19+ (or 5+ at R20+) with >=5/6 primary bond and no 3* chase 1-away,
        # pushing Lv8 (+1 unit slot + 5-cost odds) beats burning every gold on futile 2g rolls at Lv7!
        lv7_capped_escape = bool(
            eff_arch in ("fast8", "fast9")
            and lv == 7
            and target_lv >= 8
            and (
                (r >= 19 and summary["n_2star"] >= 6)
                or (r >= 20 and summary["n_2star"] >= 5)
            )
            and self.hp >= 10
            and (self.hp >= 15 or g >= gold_to_level)
            and summary["primary_bond_count"] >= 5
            and not any(s == 3 for _, s in near)
        )
        # v176a/v179a/v181a (fixes 1f3227, 9b6da4, AND 4c288d/8f7bdf/70b2a9 dying at Lv7 with 4-5x3*!):
        qjs_lv7_megabank = bool(
            g >= gold_to_level + 16
            and (g >= 72 or (r >= 19 and self.hp <= 28))
        )
        has_8copy_3star_rule = any(s == 3 and self.copies_owned(rm) >= 8 for rm, s in near)
        qjs_lv7_escape = bool(
            self.playbook.key == "qijiaoshan"
            and lv == 7
            and target_lv >= 8
            and summary["n_2star"] >= 6
            and (
                (
                    summary["n_3star"] >= 3
                    and (self.hp >= 16 or g >= gold_to_level)
                    and (summary["n_3star"] >= 4 or not has_8copy_3star_rule)
                )
                or qjs_lv7_megabank
            )
        )
        # Survival unreachable-level guard: when HP <= 34 (1-2 losses from death) and we CANNOT afford
        # the full level-up this turn, NEVER pump partial gold into an empty exp bar — roll for power instead!
        if self.hp <= 34 and g < gold_to_level and not qjs_lv6_escape and not lv9_stab_escape and not lv7_capped_escape and not qjs_lv7_escape:
            wants_level = False
        # Emergency roll ONLY when truly critical HP <= 30 with weak board — EXCEPT when we can cleanly afford
        # Lv8 (+12g on fast8/fast9, or +8g on 6/6-primary >=3x2* R17 96a57c, or instant Lv7/Lv8 on 七角山!)
        can_spike_qjs_lv7 = (
            self.playbook.key == "qijiaoshan"
            and lv == 6
            and target_lv >= 7
            and g >= gold_to_level + 12
        )
        r17_lv8_buf = 8 if (summary["n_2star"] >= 5 or (summary["n_2star"] >= 3 and summary["primary_bond_count"] >= 6)) else 16
        can_spike_lv8 = (
            (
                self.effective_archetype() in ("fast8", "fast9")
                and lv == 7
                and g >= gold_to_level + (20 if (r <= 16 and self.hp > 24) else (r17_lv8_buf if r <= 17 else 12))
            )
            or (
                self.playbook.key == "qijiaoshan"
                and lv == 7
                and target_lv >= 8
                and g >= gold_to_level
            )
        )
        can_spike_lv9 = (
            self.effective_archetype() in ("fast8", "fast9")
            and lv == 8
            and target_lv >= 9
            and g >= gold_to_level + 12
        )
        can_spike_now = can_spike_qjs_lv7 or can_spike_lv8 or can_spike_lv9 or qjs_lv6_escape or lv9_stab_escape or lv7_capped_escape or qjs_lv7_escape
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
            # Reroll hold guard: keep 七角山 at Lv6 until 2x3* then Lv7 until 4x3*, and reroll7 (以伞为剑) at Lv7!
            is_qjs = self.playbook.key == "qijiaoshan"
            if is_qjs:
                # v162b: Hold Lv6 until 2x3*, hold Lv7 until 3x3* (or 4x3* before R19), then unlock Lv8 cleanly
                # at R19+ with 3x3* so 七角山 rolls 5-cost 寻森小鹿男 & deploys 8th slot (fixes 1028e5 & a79ddf!).
                req_3star = 2 if lv == 6 else (3 if (lv == 7 and r >= 19) else (4 if lv == 7 else 5))
                max_hold_r = 17 if lv == 6 else 20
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
                and not qjs_lv6_bleed_escape
                and not qjs_lv7_escape
            )
            if not reroll_hold:
                # 1a/1b. Unified Single-Source-of-Truth burst floor (matches runner.py Step 1 identically!)
                partial_floor, will_finish_p1, _ = self.level_up_burst_plan(clicks_to_level, phase_mode="备")
                if will_finish_p1:
                    return "level_up"
                eff_cap = cap_gold if (self.hp >= (72 if r >= 10 else 62) and not (r >= 10 and self.streak <= -4 and self.hp < 78)) else min(50, cap_gold)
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

        # v172a Healthy Lv8->Lv9 Interest-Banking Piggy-Bank (fixes f43466 huyao #2 & 1c8666 mingfu #2!):
        # When stabilized Lv8 is saving for Lv9 at healthy HP (>= 38) and cannot finish Lv9 this turn,
        # HOLD gold (stop) to compound +1..+5g/turn interest instead of rolling it away at Lv8 or draining to 0g on partial EXP!
        if (
            wants_level
            and lv == 8
            and lv9_stab_escape
            and not self.no_interest_realm
            and self.hp >= 38
            and g < gold_to_level
        ):
            return "stop"

        # PRIORITY 3: Disciplined rolling (ONLY above reserve / 50g max interest unless critical survival!)
        if can_roll:
            roll_keeps_interest = self.interest_for_gold(g - 2) == self.interest_for_gold(g)
            # Slow-roll at eff_roll_lv (or Lv8/Lv9), keeping 50g interest intact when healthy!
            if lv >= eff_roll_lv:
                # Only push Lv9 (from Lv7/8+) over rolling if board is ACTUALLY stabilized;
                # NEVER prematurely skip Lv6->Lv7->Lv8 on 七角山 while hunting 3rd/4th/5th 3*,
                # and NEVER rush Lv9 on 平安京 (zero 5g P1/P2 carries) before 妖刀姬>=2* & 6x2*!
                if self.playbook.key == "qijiaoshan" and eff_arch == "reroll6":
                    lv8_ready_for_9 = ((summary["n_3star"] >= 4 or (summary["n_3star"] >= 3 and r >= 19)) if lv == 7 else summary["n_3star"] >= 5) or r >= 21
                elif self.playbook.key == "pinganjing" and eff_arch == "fast8":
                    lv8_ready_for_9 = (
                        summary["n_2star"] >= 5
                        or (self.star_by_unit.get("youtou_hime", 0) >= 2 and summary["n_2star"] >= 4)
                        or summary["n_3star"] >= 1
                        or r >= 24
                    )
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
            if critical_survival or (self.hp <= 26 and g < gold_to_level):
                # v142: Never return 'stop' holding 13-20g at HP<=26 (e.g. 6dd81b R17 Lv7 HP=23 -9 streak!)
                # when we cannot afford to level up this turn — roll for survival!
                return "refresh"
            # v143a/v156c/v179c/v181b: Stabilize a paper <=2x 2* board (or bleeding 3x2* missing 6/6 primary like 7f02a3 R17!)
            # at Lv7 (R15-R18 HP<=38; R15-R16 streak<=-2 HP<=52; or R17 <=2x2* HP<=46 — fixes 1fe61f sitting on 51g with 1x2*!)
            if (
                lv == 7
                and eff_arch in ("fast8", "fast9")
                and 15 <= r <= 18
                and bool(self.board)
                and (
                    (self.hp <= 38 and summary["n_2star"] <= 2)
                    or (15 <= r <= 16 and self.hp <= 52 and self.streak <= -2 and summary["n_2star"] <= 2)
                    or (r == 17 and self.hp <= 46 and summary["n_2star"] <= 2)
                    or (
                        r >= 16
                        and self.hp <= 34
                        and summary["n_2star"] <= 3
                        and summary["primary_bond_count"] < 6
                        and g < gold_to_level - 8
                    )
                )
                and g >= max(16 if (self.hp > 26 and summary["n_2star"] >= 3) else (20 if self.hp > 26 else 0), reserve) + 2
            ):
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
                qjs_hold_p4 = eff_arch == "reroll6" and self.playbook.key == "qijiaoshan" and ((lv == 6 and summary["n_3star"] < 2 and r <= 17) or (lv == 7 and summary["n_3star"] < 4 and r <= 21))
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

        if self.policy_mode == "rule" or not self.policy_net.loaded or (self.policy_mode == "hybrid" and self.effective_archetype() == "reroll6"):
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
        # v179b (fixes 589ba8 liudao R20-R21 buying 2* on-board 4g front_tank 云间不见岳 and selling it every round!):
        # If a unit is ALREADY confirmed 2* on our board, its effective copies MUST be >= 3 so ledger drift
        # can NEVER falsely enter `elif copies == 2` (+150) or `elif copies < 3` (+95) and bypass v174b / chase_3star=False!
        if confirmed_2star_on_board_now and copies < 3:
            copies = 3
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
                or (
                    copies >= 1
                    and u is not None
                    and u.cost >= 4
                    and (any(bu.romaji == rom for bu in self.board.values()) or self.round_no <= 17)
                )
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
                    or (
                        self.playbook.key == "qijiaoshan"
                        and u.cost == 3
                        and "鬼火" in u.bonds
                        and cur_b_now.get("鬼火", 0) == 1
                        and self.level >= 8
                        and self.gold >= 8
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
            # v140a/v143d/v153b: On 七角山 at Lv<=6 (ALWAYS — fixes 01a6f0 R17 buying 2x shiki at Lv6 and choking 3* bench!)
            # or Lv7 while still chasing <3x 3* with hand>=5, keep the 8-slot bench clean for 七角山 3* chases!
            if (
                not is_non_prim_p2_filler
                and self.playbook.key == "qijiaoshan"
                and (
                    self.level <= 6
                    or (self.level == 7 and hand_n_now >= 5 and self.board_strength_summary()["n_3star"] < 3)
                )
                and u is not None
                and u.cost <= 4
                and self.playbook.primary_bond not in u.bonds
                and not plan.chase_3star
                and copies == 0
                and not on_board
            ):
                is_non_prim_p2_filler = True
            # v140b: Final-showdown 4/5-cost 3* sniper focus (fixes d80b0c #3 R28 spending 8g on brand-new 1*
            # youtou_hime + aoandon on a 9/9 8x2* board while 茨木童子 sat at 6/9 -> 7/9!):
            # when a 4/5-cost P1 carry is already 6..8/9 copies on a full Lv8/Lv9 board, skip brand-new 0-copy
            # non-primary <=4g units so 100% of gold rolls straight into the 3* championship win!
            if (
                not is_non_prim_p2_filler
                and self.playbook.key != "qijiaoshan"
                and (self.round_no >= 24 or self.alive_players <= 3)
                and self.level >= 8
                and len(self.board) >= self.level
                and copies == 0
                and not on_board
                and not crosses_major_syn
                and u is not None
                and u.cost <= 4
                and self.playbook.primary_bond not in u.bonds
                and any(
                    r_k != rom
                    and r_k in UNIT_BY_ROMAJI
                    and UNIT_BY_ROMAJI[r_k].cost >= 4
                    and p_k.priority == 1
                    and self.star_by_unit.get(r_k, 0) < 3
                    and 6 <= self.copies_owned(r_k) <= 8
                    for r_k, p_k in self.playbook.unit_map.items()
                )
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
            # v174b (fixes fdefd4 pinganjing R25 spending 8g on 4th/5th 4g fire_support 青行灯 while 妖刀姬=1* & HP=22!):
            # Do NOT chase 3* on a chase_3star=False 4-cost support/tank while a 4/5-cost P1 main_dps is still <2*,
            # primary bond is incomplete, or HP <= 34 (unless already >=6 copies — 1-3 away from 3*!).
            is_4g_non_dps_support = bool(
                u is not None
                and u.cost == 4
                and not plan.chase_3star
                and u.role not in ("main_dps", "front_bruiser")
            )
            allow_4g_support_chase = True
            if is_4g_non_dps_support and copies < 6:
                pb_cnt_sup = self.active_bond_counts().get(self.playbook.primary_bond, 0)
                pb_tiers_sup = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
                pb_tgt_sup = 6 if 6 in pb_tiers_sup else (5 if 5 in pb_tiers_sup else (pb_tiers_sup[-1] if pb_tiers_sup else 6))
                has_unstarred_p1_dps = any(
                    UNIT_BY_ROMAJI.get(up_d.romaji) is not None
                    and UNIT_BY_ROMAJI[up_d.romaji].cost >= 4
                    and UNIT_BY_ROMAJI[up_d.romaji].role == "main_dps"
                    and up_d.priority == 1
                    and self.star_by_unit.get(up_d.romaji, 0) < 2
                    and self.copies_owned(up_d.romaji) < 3
                    for up_d in self.playbook.units
                )
                if self.hp <= 34 or pb_cnt_sup < pb_tgt_sup or has_unstarred_p1_dps:
                    allow_4g_support_chase = False
            high_cost_p1_chase = bool(
                u is not None
                and u.cost >= 4
                and plan.priority == 1
                and allow_4g_support_chase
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
                # v134 Cost-Tier-Aware 3* Chasing:
                # - On 七角山 at Lv7+ (1g odds fall to 12% while 2-3g stay 54% & 5g=8%!), stop starting/hoarding
                #   far-away 1-cost extras (薰/白狼 already 2* on board with <=4 copies) to keep bench clean for 2-3g!
                # - On 七角山 at Lv5-Lv6 (and 2-3g at Lv7), allow top 3 chases whenever bench has room (<=6 cards)
                #   and NEVER skip a 2-3g core (山风/小松丸/萤草/一目连) when chasing first 2x3* (fixes ba6fcf skipping 10 cards!).
                # - Outside 七角山 (fast8/fast9), at Lv8+ (2g odds fall to 10-15%!), stop buying already-2* 1-2g units
                #   (e.g. 鬼切/判官) unless already >=6 copies (2*+2*, 1-3 away from 3*)!
                is_qjs_chase = self.playbook.key == "qijiaoshan"
                if (
                    is_qjs_chase
                    and self.level >= 7
                    and confirmed_2star_on_board_now
                    and u is not None
                    and u.cost == 1
                    and copies <= 4
                ):
                    score = -15.0
                else:
                    eff_hand_qjs = hand_size if hand_size > 0 else sum(self.hand_counts.values())
                    # v145d: Align 七角山 active 3* chase cap strictly with its 8-slot bench (fixes 539f59/b2b4fe
                    # clogging all 8 bench slots with 5-6 simultaneous 4-copy chases and selling 小松丸 on overflow!).
                    max_chases = 3 if (is_qjs_chase and eff_hand_qjs <= 5) else 2
                    active_chases = sorted(
                        (
                            (
                                (
                                    (1 if (r_k in UNIT_BY_ROMAJI and (UNIT_BY_ROMAJI[r_k].cost in (2, 3) or self.copies_owned(r_k) >= 7)) else 0)
                                    if (is_qjs_chase and self.level >= 7)
                                    else (
                                        (1 if (r_k in UNIT_BY_ROMAJI and UNIT_BY_ROMAJI[r_k].role == "main_dps") else 0)
                                        if is_qjs_chase
                                        else (1 if (r_k in UNIT_BY_ROMAJI and UNIT_BY_ROMAJI[r_k].cost >= 4) else 0)
                                    )
                                ),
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
                    # In fast8/fast9 comps (e.g. dajiangshan/mingfu/pinganjing/hanshuang/liudao), NEVER clog an 8-slot bench
                    # chasing 3* on already-2* 1-2g units at Lv8+ unless >=6 copies, or 3g while bench is tight!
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
                    # v136 Final-showdown 4/5-cost 3* focus (fixes f11714 #2 R31 buying 2x 4-cost 云间不见岳
                    # at 3->5 copies while 5-cost 月读 sat at 7/9 -> died 8/9 1 copy short of 3* 5-cost win!):
                    # When ANY 4/5-cost P1 carry is already >=6 copies at R25+ (or alive<=3), stop spending 4-5g
                    # on unrelated already-2* units with <=4 copies so every gold funds rolls for the 3* win!
                    has_hot_high_3star_chase = any(
                        r_k != rom
                        and r_k in UNIT_BY_ROMAJI
                        and UNIT_BY_ROMAJI[r_k].cost >= 4
                        and p_k.priority == 1
                        and self.star_by_unit.get(r_k, 0) < 3
                        and 6 <= self.copies_owned(r_k) <= 8
                        for r_k, p_k in self.playbook.unit_map.items()
                    )
                    if (
                        has_hot_high_3star_chase
                        and not is_qjs_chase
                        and confirmed_2star_on_board_now
                        and copies <= 4
                        and (self.round_no >= 25 or self.alive_players <= 3)
                    ):
                        score = -20.0
                    elif (
                        self.effective_archetype() in ("fast8", "fast9")
                        and not is_qjs_chase
                        and confirmed_2star_on_board_now
                        and u is not None
                        and (
                            (u.cost <= 2 and self.level >= 8 and copies <= 5)
                            or (u.cost <= 3 and copies <= 4 and (hand_n_now >= 6 or (u.cost <= 2 and self.level >= 8 and has_unstarred_high_p1)))
                        )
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
                            is_qjs_chase
                            and u is not None
                            and u.role == "main_dps"
                            and len(active_chases) < 3
                            and eff_hand_qjs <= 6
                            and (self.level <= 6 or u.cost in (2, 3))
                        )
                        and not (
                            self.playbook.archetype in ("reroll6", "reroll7")
                            and not is_qjs_chase
                            and u is not None
                            and u.cost <= 2
                            and self.gold >= 50
                            and eff_hand_qjs <= 5
                            and sum(1 for v in self.hand_counts.values() if v > 0) <= 4
                        )
                    ):
                        # Already chasing max active units toward 3* on bench -> don't start an extra low-cost chase!
                        score = -18.0
                    elif (
                        copies == 4
                        and len(active_chases) >= max_chases
                        and rom not in top_chase_roms
                        and not (u and u.cost >= 4 and plan.priority == 1)
                        and not (is_qjs_chase and eff_hand_qjs <= 4 and u is not None and u.role == "main_dps")
                    ):
                        score = -15.0
                    else:
                        # Chasing 3* carry/tank (3..7 copies); HIGH-COST 4/5-cost carries get huge star-up priority!
                        focus_bonus = 24.0 if (rom in top_chase_roms and copies >= 5) else 0.0
                        cost_star_bonus = (u.cost * 14.0 if (u is not None and u.cost >= 4) else (u.cost * 4.0 if u is not None else 0.0))
                        qjs_dps_bonus = 14.0 if (is_qjs_chase and u is not None and u.role == "main_dps") else 0.0
                        score = 72.0 + copies * 7.0 + focus_bonus + cost_star_bonus + qjs_dps_bonus - plan.priority * 6.0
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
            # v175c (fixes f7618f mingfu #2 R29 buying 3x brand-new 言灵 while bench was tight & 阎魔/鬼使黑 chased 3*!):
            # Skip brand-new 0-copy flex 5g when bench is >=6 OR a 4/5-cost P1 carry is already >=5 copies in endgame!
            primary_cnt = self.active_bond_counts().get(self.playbook.primary_bond, 0)
            pb_tiers = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
            target_pb = 6 if 6 in pb_tiers else (5 if 5 in pb_tiers else (pb_tiers[-1] if pb_tiers else 6))
            primary_ready = (target_pb < 4) or (primary_cnt >= target_pb)
            hand_n_flex = hand_size if hand_size > 0 else sum(self.hand_counts.values())
            has_endgame_carry_chase = bool(
                (self.round_no >= 24 or self.alive_players <= 3)
                and any(
                    r_k != rom
                    and r_k in UNIT_BY_ROMAJI
                    and UNIT_BY_ROMAJI[r_k].cost >= 4
                    and p_k.priority == 1
                    and self.star_by_unit.get(r_k, 0) < 3
                    and 5 <= self.copies_owned(r_k) <= 8
                    for r_k, p_k in self.playbook.unit_map.items()
                )
            )
            if copies == 0 and (hand_n_flex >= 6 or has_endgame_carry_chase):
                score = -30.0
            elif not primary_ready and not (self.level >= 9 and self.gold >= 24) and copies != 2:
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
                2 <= self.round_no <= 9
                and u.cost <= 2
                and copies == 0
                and (
                    rom in self.playbook.early_workers
                    or (u.cost == 1 and bool(set(u.bonds) & (self.playbook.all_bonds | set(self.active_bond_counts().keys()))))
                )
                and hand_n_stab < 5
                and self.gold >= price + 1
                and self.board_strength_summary()["n_2star"] < 2
                and self.interest_for_gold(self.gold - price) == self.interest_for_gold(self.gold)
            ):
                # v145b: Zero-interest-loss 1-2g early-worker pickup through R09 (fixes 08c119 sitting 0x2* R01-R09
                # with 16 total buys and 6/12 games entering R10 Lv4/5 with an empty bench!).
                score = 34.0 + u.early_worker_value * 0.45 + syn_gain * 0.25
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
                    and (deficit_pop >= 2 or (deficit_pop == 1 and self.gold - price >= 50))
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
                    or (deficit_pop >= 2 and (u.cost <= 2 or (u.cost <= 3 and unit_wants_front_row(rom, self.playbook))))
                )
            ):
                front_bonus = 10.0 if unit_wants_front_row(rom, self.playbook) else 0.0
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
        # Early R1-R5 fill OR mid-game under-pop (v150b: even 1-unit short like 3/4, 4/5, 5/6, 6/7, 7/8 right after
        # leveling up with empty bench! Fixes 5/7 v149 games fighting man-down for 2-5 rounds to save 1g interest!)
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
                6 <= self.round_no <= 17
                and board_cnt_ex >= 1
                and effective_pop_ex < self.level
                and (card.price <= 2 or plan is not None)
                and (
                    (self.level - effective_pop_ex) >= 2
                    or (self.gold < 50 and card.price <= 2)
                    or (self.gold >= 50 and (self.gold - card.price) >= 48 and (card.price <= 2 or plan is not None))
                )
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
        sim_added: Counter[str] = Counter()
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
            # v153b: Track sim_added per romaji within the same shop so 2 copies of the same card (01a6f0 hotarugusa x2)
            # do not both falsely claim copies==5 merge on an 8/8 full bench!
            raw_copies = (self.copies_owned(card.romaji) + sim_added[card.romaji]) if card.romaji else 0
            copies = min(8, raw_copies)
            merges = bool(getattr(card, "is_merge_glow", False) and sim_added.get(card.romaji or "", 0) == 0) or (
                card.romaji is not None and raw_copies in (2, 5, 8)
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
            if card.romaji:
                sim_added[card.romaji] += 1
            if not merges:
                est_hand += 1
            else:
                est_hand = max(0, est_hand - 1)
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

    def should_strip_emblem_from(
        self,
        donor_slot: int,
        emblem_name: str,
        observed_stars: Optional[dict[int, int]] = None,
    ) -> bool:
        """v161: Return True when an emblem should be unequipped via specifics '➖':
        1) Off-comp temporary worker wearing OUR primary emblem once a permanent in-playbook holder is open on board;
        2) A main_dps carry clogged by an off-lineup junk emblem (reopens her 2nd DPS soul slot, zero ping-pong!)."""
        if not emblem_name or ("纹章" not in emblem_name and "朱印" not in emblem_name):
            return False
        donor_bu = self.board.get(donor_slot)
        if donor_bu is None:
            return False
        bond = extract_bond_from_badge(emblem_name)
        if not bond:
            return False
        donor_u = UNIT_BY_ROMAJI.get(donor_bu.romaji)
        donor_in_plan = (donor_bu.romaji in self.playbook.unit_map) and (not donor_bu.is_worker)
        is_primary = (bond == self.playbook.primary_bond) or (self.playbook.key == "liudao" and bond == "六道")
        is_secondary = (not is_primary) and (bond in self.playbook.secondary_bonds)
        # Case 1: Off-lineup junk emblem clogging a main_dps carry -> always strip (hard-blocked from re-equipping on main_dps)!
        if (not is_primary) and (not is_secondary) and donor_u is not None and donor_u.role == "main_dps":
            return True
        # Case 2: Primary emblem stuck on a temporary off-comp worker -> move onto a permanent in-playbook holder!
        if is_primary and not donor_in_plan:
            virtual_souls: dict[int, list[str]] = {
                sl: list(self.slot_souls.get(sl, bu.souls)) for sl, bu in self.board.items()
            }
            dst = self._pick_emblem_slot(
                emblem_name,
                virtual_souls,
                excluded={donor_slot},
                observed_stars=observed_stars,
                bench_tight=False,
            )
            if dst is not None and dst != donor_slot and dst in self.board:
                dst_bu = self.board[dst]
                if dst_bu.romaji in self.playbook.unit_map and not dst_bu.is_worker:
                    return True
        return False

    def _shika_wants_zhaocaimao(
        self,
        slot: int,
        bu: BoardUnit,
        virtual_souls: dict[int, list[str]],
        *,
        excluded: set[int] | None = None,
        observed_stars: Optional[dict[int, int]] = None,
        allow_when_already_wearing: bool = False,
    ) -> bool:
        """v180c (User Directive: '小鹿男的火不稳定是不是该带打火的御魂？'):
        Allow AT MOST 1x 招财猫 on 寻森小鹿男 as an orb-safety fallback ONLY when ALL hold:
          1) 鬼火 bond is NOT yet active (< 2, so orbs are unstable);
          2) 寻森小鹿男 does NOT already wear 阴摩罗 (preferred attack+orb BiS) or 火灵;
          3) 寻森小鹿男 wears NO other non-attack soul (so ALWAYS pairs 1x attack soul + <=1x 招财猫, NEVER 2 non-attack!);
          4) Every tracked on-board fire_support (薰/思金神/青行灯/座敷童子) ALREADY holds a fire soul (招财猫/火灵)
             or is full (2/2), so supports ALWAYS take first dibs on 招财猫!
        """
        if bu.romaji != "hiromori_shikaotoko":
            return False
        if self.active_bond_counts().get("鬼火", 0) >= 2:
            return False
        eq = list(virtual_souls.get(slot, bu.souls))
        if "yinmoluo" in eq or "huoling" in eq:
            return False
        if not allow_when_already_wearing and "zhaocaimao" in eq:
            return False
        other_non_atk = [
            s for s in eq
            if not (allow_when_already_wearing and s == "zhaocaimao")
            and not ("纹章" in s or "朱印" in s)
            and not s.startswith("__full_")
            and (SOUL_BY_ROMAJI.get(s) is None or SOUL_BY_ROMAJI[s].category != "attack")
        ]
        if other_non_atk:
            return False
        has_flat_obs = bool(observed_stars and len(observed_stars) >= 2)
        for o_sl, o_bu in self.board.items():
            if o_sl == slot or (excluded and o_sl in excluded):
                continue
            if has_flat_obs and o_sl not in observed_stars:
                continue
            o_u = UNIT_BY_ROMAJI.get(o_bu.romaji)
            if o_u is not None and o_u.role == "fire_support":
                o_eq = virtual_souls.get(o_sl, o_bu.souls)
                if len(o_eq) < 2 and "zhaocaimao" not in o_eq and "huoling" not in o_eq:
                    return False
        return True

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
        # Unknown '__full_*' placeholder on a low-cost/worker donor: allow opening specifics to inspect real souls.
        needy_slots = self._needy_soul_slots()
        if soul_romaji.startswith("__full_"):
            return bool(needy_slots)
        sdef = SOUL_BY_ROMAJI.get(soul_romaji)
        if sdef is None:
            return False
        donor_bu = self.board.get(donor_slot)
        donor_u = UNIT_BY_ROMAJI.get(donor_bu.romaji) if donor_bu else None
        donor_plan = self.playbook.unit_map.get(donor_bu.romaji) if donor_bu else None
        donor_pref = donor_plan.preferred_souls if donor_plan else (donor_u.preferred_souls if donor_u else ())
        donor_role = donor_u.role if donor_u else "sub_dps"
        cur_souls_strip: dict[int, list[str]] = {
            sl: list(self.slot_souls.get(sl, bu.souls)) for sl, bu in self.board.items()
        }
        is_shika_keep_zcm = bool(
            soul_romaji == "zhaocaimao"
            and donor_bu is not None
            and self._shika_wants_zhaocaimao(
                donor_slot,
                donor_bu,
                cur_souls_strip,
                observed_stars=observed_stars,
                allow_when_already_wearing=True,
            )
        )
        is_mismatched_atk_on_support = bool(
            sdef.category == "attack"
            and donor_role in ("front_tank", "fire_support", "shield_support")
            and soul_romaji not in donor_pref
        )
        hard_ban_dps_souls = frozenset({
            "bangjing", "niepanzhihuo", "beifu", "dizangxiang",
            "jingji", "qingnvfang", "diaopinghuo", "mumei", "wangliangzhixia", "huoling", "zhaocaimao",
        })
        # v144b/v154c/v180c: Symmetrically detect mismatched defense/tank/fire souls (incl. 招财猫!)
        # mistakenly placed on a main_dps carry — while preserving v180c 1x 招财猫 on orb-starved 寻森小鹿男!
        is_mismatched_def_on_dps = bool(
            soul_romaji in hard_ban_dps_souls
            and donor_role == "main_dps"
            and soul_romaji not in donor_pref
            and not is_shika_keep_zcm
        )
        # v154c/v159a: 狰 (front-row counter-attack) misplaced on a backline ranged main_dps:
        # for 4/5-cost backline apex carries (大岳丸/月读/雪御前/妖刀姬/寻森小鹿男), ALWAYS strip to reopen carry slot
        # (zero ping-pong because _pick_soul_slot hard-blocks 狰 from 4/5g backline main_dps!);
        # for <=3-cost main_dps, strip when a front_bruiser can use it.
        is_mismatched_zheng_on_backline = bool(
            soul_romaji == "zheng"
            and donor_role == "main_dps"
            and "zheng" not in donor_pref
            and (donor_bu is None or not unit_wants_front_row(donor_bu.romaji, self.playbook))
        )
        is_zheng_on_apex_backline = bool(
            is_mismatched_zheng_on_backline
            and donor_u is not None
            and donor_u.cost >= 4
            and donor_plan is not None
        )
        if not needy_slots and not is_mismatched_def_on_dps and not is_mismatched_atk_on_support and not is_mismatched_zheng_on_backline:
            return False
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
        if is_mismatched_def_on_dps:
            # Always strip mismatched defense/fire souls off a lineup main_dps carry to reopen her slots for attack souls
            # (either moving it to an open tank/support slot OR safely holding it in hand — zero ping-pong because
            # _pick_soul_slot hard-blocks non-preferred functional souls from going back onto main_dps!).
            if dst is not None and dst != donor_slot:
                return True
            if donor_plan is not None:
                return True
            return False
        if is_zheng_on_apex_backline:
            return True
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
        if is_mismatched_zheng_on_backline:
            dst_bu_z = self.board.get(dst)
            dst_u_z = UNIT_BY_ROMAJI.get(dst_bu_z.romaji) if dst_bu_z else None
            if dst_u_z is not None and dst_u_z.role == "front_bruiser":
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
        # v154c: Zero-ping-pong cost-gap guard for attack-soul transfers between non-chase lineup DPS units
        # (e.g. 2g 久次良 -> 4g 铃鹿御前/5g 大岳丸, or 3g 本真三尾狐 -> 5g 葛叶!): require strictly +2 cost jump!
        if (
            donor_plan is not None
            and not donor_plan.chase_3star
            and donor_role in ("main_dps", "sub_dps", "front_bruiser")
            and sdef.category == "attack"
            and not is_mismatched_atk_on_support
            and not is_mismatched_zheng_on_backline
        ):
            donor_c_dps = donor_u.cost if donor_u else 1
            if dst_u is None or dst_plan is None or dst_plan.priority != 1 or dst_u.role != "main_dps" or dst_u.cost < donor_c_dps + 2:
                return False
        # v130/v146c: When stripping a chase_3star unit (e.g. 1-cost 白狼 3* or 2-cost 小松丸 3* in qijiaoshan
        # holding 破势/网切 while 5-cost 寻森小鹿男 sits naked with <2 souls!), permit transfer directly to a
        # strictly higher-cost 4/5-cost P1 carry — and ALWAYS prioritize 5-cost 寻森小鹿男 (even 1* from 1g 白狼,
        # or 2* from 3* 2g 小松丸 — zero ping-pong because 寻森小鹿男 outscores them in _pick_soul_slot!).
        if donor_plan is not None and donor_plan.chase_3star and not is_mismatched_atk_on_support:
            donor_cost = donor_u.cost if donor_u else 1
            is_shika_dst = bool(dst_bu is not None and dst_bu.romaji == "hiromori_shikaotoko" and sdef.category == "attack")
            shika_strip_ok = bool(
                is_shika_dst
                and (
                    donor_cost == 1
                    or (donor_cost == 2 and dst_bu is not None and dst_bu.star >= 2 and donor_role != "main_dps")
                )
            )
            if (
                dst_u is None
                or dst_plan is None
                or dst_plan.priority != 1
                or dst_u.cost < 4
                or dst_u.cost < donor_cost + 2
                or (
                    not shika_strip_ok
                    and donor_bu is not None
                    and donor_bu.star >= 3
                    and (dst_bu is None or dst_bu.star < 2)
                )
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
        obs = observed_stars or {}
        # v144b/v146b: Even if needy_slots is empty (e.g. 2* 山风/鬼切 at R13!), ALWAYS detect BOTH:
        # (1) main_dps carries clogged by mismatched defense/tank/pure-fire souls (e.g. 妖刀姬 wearing 蚌精+被服), AND
        # (2) supports/tanks wearing mismatched attack souls (e.g. 薰 wearing 狰/破势!) when a DPS/bruiser can wear it!
        hard_ban_dps_souls = frozenset({
            "bangjing", "niepanzhihuo", "beifu", "dizangxiang",
            "jingji", "qingnvfang", "diaopinghuo", "mumei", "wangliangzhixia", "huoling", "zhaocaimao",
        })
        mismatched_dps_donors: list[tuple[int, int, int]] = []
        cur_souls_ps: dict[int, list[str]] = {
            s_k: list(self.slot_souls.get(s_k, bu_k.souls)) for s_k, bu_k in self.board.items()
        }
        for sl, bu in self.board.items():
            if obs and sl not in obs:
                continue
            u_m = UNIT_BY_ROMAJI.get(bu.romaji)
            if u_m is None:
                continue
            p_m = self.playbook.unit_map.get(bu.romaji)
            pref_m = p_m.preferred_souls if p_m else u_m.preferred_souls
            raw_m = list(self.slot_souls.get(sl, bu.souls))
            if u_m.role == "main_dps":
                shika_keep_zcm_ps = self._shika_wants_zhaocaimao(
                    sl,
                    bu,
                    cur_souls_ps,
                    observed_stars=observed_stars,
                    allow_when_already_wearing=True,
                )
                if any(
                    s in hard_ban_dps_souls
                    and s not in pref_m
                    and not (s == "zhaocaimao" and shika_keep_zcm_ps)
                    for s in raw_m
                ):
                    mismatched_dps_donors.append((0, -u_m.cost, sl))
                elif "zheng" in raw_m and "zheng" not in pref_m and self.should_strip_soul_from(sl, "zheng", observed_stars=observed_stars):
                    mismatched_dps_donors.append((0, -u_m.cost, sl))
                elif any(("纹章" in s or "朱印" in s) and self.should_strip_emblem_from(sl, s, observed_stars=observed_stars) for s in raw_m):
                    mismatched_dps_donors.append((0, -u_m.cost, sl))
            elif u_m.role in ("front_tank", "fire_support", "shield_support"):
                if any(
                    SOUL_BY_ROMAJI.get(s) is not None
                    and SOUL_BY_ROMAJI[s].category == "attack"
                    and s not in pref_m
                    and self.should_strip_soul_from(sl, s, observed_stars=observed_stars)
                    for s in raw_m
                ):
                    mismatched_dps_donors.append((0, u_m.cost, sl))
            # v161: Primary emblem stuck on an off-comp worker when a permanent in-playbook holder is open!
            if (bu.is_worker or bu.romaji not in self.playbook.unit_map) and any(
                ("纹章" in s or "朱印" in s) and self.should_strip_emblem_from(sl, s, observed_stars=observed_stars)
                for s in raw_m
            ):
                mismatched_dps_donors.append((0, -6, sl))
        if not needy_slots and not mismatched_dps_donors:
            return []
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
        has_zero_soul_5g_dps = any(
            ns in self.board
            and UNIT_BY_ROMAJI.get(self.board[ns].romaji) is not None
            and UNIT_BY_ROMAJI[self.board[ns].romaji].cost >= 5
            and UNIT_BY_ROMAJI[self.board[ns].romaji].role == "main_dps"
            and self.board[ns].romaji in self.playbook.unit_map
            and self.playbook.unit_map[self.board[ns].romaji].priority == 1
            and not any(
                not s.startswith("__full_") and "纹章" not in s and "朱印" not in s
                for s in self.slot_souls.get(ns, self.board[ns].souls)
            )
            for ns in needy_slots
        )
        has_needy_shika_2star = any(
            ns in self.board
            and self.board[ns].romaji == "hiromori_shikaotoko"
            and self.board[ns].star >= 2
            for ns in needy_slots
        )
        donors: list[tuple[int, int, int]] = list(mismatched_dps_donors)
        seen_donor_slots = {sl for _, _, sl in mismatched_dps_donors}
        for sl, bu in self.board.items():
            if sl in seen_donor_slots:
                continue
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
            shika_donor_override = bool(
                has_needy_shika_2star
                and cost <= 2
                and u is not None
                and u.role != "main_dps"
                and bu.romaji != "hiromori_shikaotoko"
            )
            has_donor_atk_soul = any(
                (SOUL_BY_ROMAJI.get(s) is not None and SOUL_BY_ROMAJI[s].category == "attack")
                or (s.startswith("__full_") and u is not None and u.role in ("main_dps", "sub_dps", "front_bruiser"))
                for s in non_emblem_eq
            )
            low_dps_for_apex = bool(
                has_donor_atk_soul
                and plan is not None
                and not plan.chase_3star
                and bu.star <= 2
                and (
                    (cost <= 2 and self.level >= 7 and has_needy_high_dps)
                    or (cost == 3 and self.level >= 8 and has_zero_soul_5g_dps)
                )
            )
            if sl in needy_slots and not has_mismatched_attack and not (cost <= 1 and has_needy_high_p1) and not shika_donor_override and not low_dps_for_apex:
                continue
            # Eligible low-value soul donors: off-lineup workers, 1-cost fillers, 2-cost P2 fillers at Lv7+,
            # 3-cost P2 non-chase fillers at Lv8+ for 4/5-cost P1 carries, ANY support/tank (even 4-cost 青行灯
            # or chase_3star 薰/一目连!) wearing a mismatched attack soul (e.g. 破势/狂骨/伤魂鸟!),
            # 2g/3g non-chase early DPS holding attack souls for naked/1-soul 4/5-cost apex carries (v154c!),
            # OR 1/2-cost units (including chase_3star in qijiaoshan!) when a 4/5-cost P1 carry needs souls!
            is_low_donor = (
                bu.is_worker
                or plan is None
                or (cost <= 1 and not plan.chase_3star and bu.star <= 2)
                or (cost <= 2 and plan.priority >= 2 and not plan.chase_3star and bu.star <= 2 and self.level >= 7)
                or (cost <= 3 and plan.priority >= 2 and not plan.chase_3star and bu.star <= 2 and self.level >= 8 and has_needy_high_p1)
                or has_mismatched_attack
                or low_dps_for_apex
                or (
                    cost <= 2
                    and self.level >= 7
                    and (has_zero_soul_high_p1 or (cost <= 1 and has_needy_high_p1) or (has_needy_shika_2star and u is not None and u.role != "main_dps"))
                    and (bu.star <= 2 or cost <= 1 or (has_needy_shika_2star and u is not None and u.role != "main_dps"))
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
        free_pop_override: Optional[int] = None,
    ) -> list[tuple[HandCard, int, bool]]:
        """Plan which hand shikigami to deploy to which board slots (1..12).

        Returns [(hand_card, target_slot, is_worker)].
        """
        free_pop = max(0, self.level - len(occupied_slots - ({self.goldfish_slot} if self.goldfish_slot else set())))
        if free_pop_override is not None:
            free_pop = max(free_pop, max(0, int(free_pop_override)))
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
        # v162b: When hand holds an unequipped primary emblem (e.g. 七角山纹章 in a79ddf!) and EVERY tracked
        # board unit already carries primary_bond, boost non-primary in-playbook units in hand (+180) so one
        # immediately enters board (replacing a duplicate/extra) and activates the emblem!
        has_primary_emblem_waiting = any(
            c.kind == "emblem"
            and extract_bond_from_badge(c.name) in (self.playbook.primary_bond, "六道" if self.playbook.key == "liudao" else "")
            for c in hand_cards
        )
        all_board_have_primary = bool(self.board) and all(
            UNIT_BY_ROMAJI.get(bu.romaji) is not None and self.playbook.primary_bond in UNIT_BY_ROMAJI[bu.romaji].bonds
            for bu in self.board.values()
        )
        need_emblem_holder_sw = has_primary_emblem_waiting and all_board_have_primary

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
            # v170a (fixes 515042 mingfu #2 R34 leaving enma 1* on bench for 6 rounds at 8 冥府!):
            # Activating prismatic 8/9-piece primary bond (8->9 冥府/狐妖, 7->8 七角山/平安京/海国/大江山)
            # is a championship-winning spike — strictly outranks ordinary 2* support/secondary units!
            completes_prismatic_sw = bool(
                u is not None
                and bstar == 0
                and self.playbook.primary_bond in u.bonds
                and (prim_cnt_sw + 1) in pb_tiers_sw
                and (prim_cnt_sw + 1) >= 8
            )
            emblem_holder_bonus = (
                180.0
                if (need_emblem_holder_sw and bstar == 0 and u is not None and self.playbook.primary_bond not in u.bonds)
                else 0.0
            )
            if cstar >= 3:
                sc = 10000.0 + syn_gain + emblem_holder_bonus + (100.0 if plan else 0.0) + (u.cost * 15.0 if u else 0.0)
            elif plan is not None:
                is_primary = 1 if (u and self.playbook.primary_bond in u.bonds) else 0
                cost_w = (u.cost * 15.0 if u else 0.0) + (25.0 if (u and u.role == "main_dps") else 0.0)
                prim_cap_bonus = 1200.0 if completes_prismatic_sw else (600.0 if completes_prim_sw else 0.0)
                # v153d: When still < target_pb (e.g. 4/6 寒霜 in 43fe19 R20!), missing primary-bond units (+130) MUST
                # enter board strictly ahead of non-primary supports getting a minor 2-piece bond (+80 鬼火 aoandon)!
                prim_w = 130.0 if (is_primary and bstar == 0 and prim_cnt_sw < target_pb_sw) else (60.0 if is_primary else 0.0)
                sc = (400.0 if cstar == 2 else 150.0) + syn_gain + prim_cap_bonus + prim_w + cost_w + emblem_holder_bonus - plan.priority * 25.0
            elif rom in self.playbook.flex_cap_units:
                # v175a (fixes f7618f mingfu #2 R29 leaving 2* 月读 on bench while 1-cost worker 古笼火 sat on Slot 1!):
                # Bought 5-cost flex_cap_units (月读/言灵) MUST be eligible to swap onto board over off-lineup workers!
                sc = (400.0 if cstar == 2 else 150.0) + syn_gain + emblem_holder_bonus + (u.cost * 15.0 if u else 0.0)
            elif syn_gain >= 135.0 or rom in self.dynamic_roster or emblem_holder_bonus > 0.0 or completes_prismatic_sw:
                sc = 120.0 + syn_gain + emblem_holder_bonus + (1200.0 if completes_prismatic_sw else (600.0 if completes_prim_sw else 0.0)) + (u.cost * 12.0 if u else 0.0)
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
        completes_prismatic_tier = bool(
            best_u is not None
            and on_board_star.get(best_card.name, 0) == 0
            and self.playbook.primary_bond in best_u.bonds
            and (primary_cnt + 1) in pb_tiers
            and (primary_cnt + 1) >= 8
        )
        completes_primary_tier = bool(
            (needs_primary and (primary_cnt + 1) in pb_tiers and (primary_cnt + 1) >= 5)
            or completes_prismatic_tier
        )
        best_is_primary = bool(best_u is not None and self.playbook.primary_bond in best_u.bonds)
        # Never shatter an active 5/6-piece gold primary bond (or risk deleting an untracked primary unit at R14+!)
        # by blind-replacing an untracked slot with a non-primary unit (<3*) or a 1* copy when already at 6/6!
        # Guard target_pb >= 4 so 1-piece bonds (六道=(1,)) never block 1* worker swaps!
        protect_untracked_primary = bool(
            target_pb >= 4
            and cstar < 3
            and not completes_prismatic_tier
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
        # v177a (fixes 3669a5 mingfu #2 R26 shattering 6->5 冥府 on a +1 OCR flicker of observed_bonds 冥府=7!):
        # Compute exact tracked primary-bond count directly from board + emblems + grigri seals so an OCR +1
        # glitch can NEVER trick breaks_primary_tier into recalling a unique primary unit from a real 6/6 board!
        tracked_prim_units = {
            bu_t.romaji
            for bu_t in self.board.values()
            if UNIT_BY_ROMAJI.get(bu_t.romaji) is not None
            and self.playbook.primary_bond in UNIT_BY_ROMAJI[bu_t.romaji].bonds
        }
        tracked_prim_emblems = sum(
            1
            for sl_t, bu_t in self.board.items()
            if (UNIT_BY_ROMAJI.get(bu_t.romaji) is None or self.playbook.primary_bond not in UNIT_BY_ROMAJI[bu_t.romaji].bonds)
            and any(
                ("纹章" in it or "朱印" in it) and extract_bond_from_badge(it) == self.playbook.primary_bond
                for it in self.slot_souls.get(sl_t, bu_t.souls)
            )
        )
        tracked_prim_seals = sum(
            1
            for gr_t in self.grigris_picked
            if "朱印" in gr_t and extract_bond_from_badge(gr_t) == self.playbook.primary_bond
        )
        tracked_prim_cnt = len(tracked_prim_units) + tracked_prim_emblems + tracked_prim_seals
        full_board_tracked = len(self.board) >= max(1, self.level)
        cur_total_syn = sum(self._bond_tier_value(b, c) for b, c in cur_bonds.items())
        want_front = unit_wants_front_row(best_card.name, self.playbook)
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
            # v152a: Account for emblems/seals worn on bu.slot! A worker wearing primary emblem (e.g. 302434 slot 6
            # hakurou+寒霜纹章, 8f6ba0 slot 1 kaku+海国纹章, eaf000 slot 4 kaoru+狐妖纹章) IS a primary-bond carrier and
            # MUST NOT be treated as a disposable Tier-1 worker or dropped when <6/6 primary bond!
            bu_emblem_bonds = {
                b_em
                for it in self.slot_souls.get(bu.slot, bu.souls)
                if ("纹章" in it or "朱印" in it)
                for b_em in (extract_bond_from_badge(it),)
                if b_em
            }
            bu_has_primary_emblem = (
                self.playbook.primary_bond in bu_emblem_bonds
                or (self.playbook.key == "liudao" and "六道" in bu_emblem_bonds)
            )
            bu_primary = bool((bu_def and self.playbook.primary_bond in bu_def.bonds) or bu_has_primary_emblem)
            is_dup_on_board = rom_board_cnt[bu.romaji] > 1
            bu_eff_bonds = tuple(
                (set(bu_def.bonds) if (bu_def is not None and not is_dup_on_board) else set())
                | bu_emblem_bonds
            )
            out_loss = 0.0 if not bu_eff_bonds else self.synergy_loss_on_remove(bu_eff_bonds, cur_bonds)
            row_pen = 0 if ((bu.slot % 2 == 1) == want_front) else 1

            # Compute EXACT simultaneous swap synergy delta (removing bu AND adding best_card together)!
            # Prevents the classic 5/6 bug where removing a primary-bond unit looked like 0 loss while
            # falsely crediting +260 for 5->6 primary completion (resulting in 5-1+1 = still 5/6)!
            after_bonds = Counter(cur_bonds)
            for b in bu_eff_bonds:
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
            breaks_tracked_primary = bool(
                full_board_tracked
                and bu_primary
                and (not is_dup_on_board or bu_has_primary_emblem)
                and not best_is_primary
                and target_pb >= 4
                and tracked_prim_cnt >= 4
                and any((tracked_prim_cnt - 1) < t <= tracked_prim_cnt for t in pb_tiers)
            )
            breaks_primary_tier = bool(
                (
                    bu_primary
                    and (not is_dup_on_board or bu_has_primary_emblem)
                    and not best_is_primary
                    and target_pb >= 4
                    and primary_cnt >= 4
                    and after_bonds.get(self.playbook.primary_bond, 0) < primary_cnt
                    and any(after_bonds.get(self.playbook.primary_bond, 0) < t <= primary_cnt for t in pb_tiers)
                )
                or breaks_tracked_primary
            )
            if breaks_primary_tier and cstar < 3:
                continue
            # v136: Never drop primary bond from 5/6 -> 4/6 by recalling a unique primary unit for a 1* non-primary
            # filler (fixes d17e13 R20 swapping 1* aoandon over 大江山 when 1 away from 6/6!).
            if (
                bu_primary
                and (not is_dup_on_board or bu_has_primary_emblem)
                and not best_is_primary
                and target_pb >= 6
                and primary_cnt == target_pb - 1
                and cstar <= 1
            ):
                continue
            # Never swap a unique primary-bond unit (or primary-emblem carrier!) off the board for ANOTHER primary-bond
            # unit while still < target_pb (fixes 33ad04 R25 & 302434 R20-23 recalling hakurou+寒霜纹章!).
            if (
                needs_primary
                and bu_primary
                and best_is_primary
                and (not is_dup_on_board or bu_has_primary_emblem)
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
            elif (bu.is_worker or bplan is None) and not bu_has_primary_emblem:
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
            elif net_completes_primary and not bu_primary and bu.star <= 2 and (bu.star == 1 or bu_cost <= (5 if completes_prismatic_tier else 4)) and (net_syn_delta > 0.0 or completes_prismatic_tier):
                # Completing 5/6 -> 6/6 (or prismatic 7->8 / 8->9!) beats holding a non-primary lineup unit, while ranking strictly
                # AFTER off-lineup workers (Tier 1) so 1* bakekujira swaps out before 2* lineup onikiri (fixes f7d0fa)!
                replaceable_exact.append((2 if bu.star == 1 else 3, -net_syn_delta, out_loss, bu.star, row_pen, bu_cost, bu.slot, False))
            elif (
                net_syn_delta > 40.0
                and (
                    bu.star <= cstar
                    or (bu_cost <= 2 and out_loss == 0.0 and primary_cnt > target_pb)
                )
            ):
                # v135 High-Cost Carry Protection (fixes 108836 R26 & bc78ce R26 recalling 1* 茨木童子 to keep 2* 山童/觉
                # when emblem pushed 大江山 to 7/6!): NEVER recall a 4/5-cost P1 main_dps/front_bruiser primary carry
                # for a non-3* support or equal/lower-cost card; prefer dropping 1-2g surplus fillers FIRST!
                is_protected_high_carry = bool(
                    bu_cost >= 4
                    and bplan is not None
                    and bplan.priority == 1
                    and bu_def is not None
                    and bu_def.role in ("main_dps", "front_bruiser")
                    and (bu_primary or self.playbook.key == "liudao")
                )
                in_is_stronger_5g = bool(
                    best_u is not None
                    and best_u.cost >= 5
                    and best_u.role == "main_dps"
                    and (cstar > bu.star or best_u.cost > bu_cost)
                )
                if is_protected_high_carry and cstar < 3 and not in_is_stronger_5g:
                    continue
                if bu_cost <= 2 and out_loss == 0.0 and primary_cnt > target_pb:
                    t_syn = 2
                elif is_protected_high_carry:
                    t_syn = 5
                else:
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
        # v134 Post-Hyakki anti-inflation fix: unequipped souls/emblems/discovers temporarily push len(hand_cards)
        # to 9-10 right after R6/R12/R18/R24 Hyakki — NEVER let them trigger chest-overflow sells of our own
        # un-deployed P1 units (640c36 R19 selling shiki at 6/7 board!) or active 3* chases (ba6fcf R19 yamakaze/kaoru!).
        n_equippable_hand = sum(1 for c in hand_cards if c.kind in ("soul", "emblem", "discover"))
        shiki_hand_n = len(hand_cards) - n_equippable_hand
        hard_chest_overflow = len(hand_cards) >= 9 and shiki_hand_n >= 8
        board_roms = {bu.romaji for bu in self.board.values()}
        avail_distinct = set(board_roms) | {
            c.name for c in hand_cards if c.kind == "shikigami" and c.name
        }
        # v143e: If hand holds a primary-bond emblem (e.g. 海国纹章 in 476089!) and EVERY tracked board unit
        # already has primary_bond, protect 1 best non-primary bench shikigami so it can deploy/swap in to wear it!
        has_prim_emblem_in_hand = any(
            c.kind == "emblem" and extract_bond_from_badge(c.name) == self.playbook.primary_bond
            for c in hand_cards
        )
        all_board_has_prim = bool(self.board) and all(
            UNIT_BY_ROMAJI.get(bu.romaji) is not None
            and self.playbook.primary_bond in UNIT_BY_ROMAJI[bu.romaji].bonds
            for bu in self.board.values()
        )
        protected_emblem_holder_xy: Optional[tuple[int, int]] = None
        if has_prim_emblem_in_hand and all_board_has_prim and not hard_chest_overflow:
            non_prim_bench = [
                c for c in hand_cards
                if c.kind == "shikigami"
                and c.name
                and c.name not in board_roms
                and UNIT_BY_ROMAJI.get(c.name) is not None
                and self.playbook.primary_bond not in UNIT_BY_ROMAJI[c.name].bonds
            ]
            if non_prim_bench:
                best_eh = max(
                    non_prim_bench,
                    key=lambda c: (
                        getattr(c, "star", 1),
                        1 if self.is_lineup_unit(c.name) else 0,
                        self.synergy_breakpoint_gain(UNIT_BY_ROMAJI[c.name].bonds),
                        UNIT_BY_ROMAJI[c.name].cost,
                    ),
                )
                protected_emblem_holder_xy = best_eh.xy
        sells_non_lineup: list[HandCard] = []
        sells_lineup: list[tuple[int, int, HandCard]] = []
        for card in hand_cards:
            if card.kind != "shikigami" or not card.name:
                continue
            if protected_emblem_holder_xy is not None and card.xy == protected_emblem_holder_xy:
                continue
            rom = card.name
            cstar = max(1, getattr(card, "star", 1))
            # NEVER sell a 3* unit!
            if cstar >= 3:
                continue
            # 1. Always sell extra copies of a VISUALLY CONFIRMED 3* unit!
            # v158b: Belt-and-suspenders guard for 4/5-cost lineup carries (e6b3b6 寻森小鹿男):
            # NEVER sell extra copies as "already 3*" if current observed_stars shows its board slot < 3!
            if self.star_by_unit.get(rom, 0) >= 3:
                u_3s = UNIT_BY_ROMAJI.get(rom)
                c_3s = u_3s.cost if u_3s else 1
                contradicted_high_3s = bool(
                    c_3s >= 4
                    and rom in self.playbook.unit_map
                    and cstar < 3
                    and any(
                        bu.romaji == rom and sl in self.observed_stars and self.observed_stars[sl] < 3
                        for sl, bu in self.board.items()
                    )
                )
                if not contradicted_high_3s:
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
                # Keep non-duplicate spare units on bench through R16 so leveling Lv3->Lv7 never fights 6v7!
                # Ignore false urgent inflation from unequipped Hyakki souls (fixes bab800 R13 selling 3 spares -> 6v7!).
                min_needed = max(self.level + (1 if self.level < 7 else 0), 5)
                shiki_urgent = urgent and shiki_hand_n >= 7
                if (
                    not shiki_urgent
                    and not hard_chest_overflow
                    and shiki_hand_n < 8
                    and self.round_no <= 16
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
                # NEVER sell a lineup unit that hasn't even hit 2* on board yet (unless true 9+ SHIKIGAMI overflow)!
                if not confirmed_2star_on_board and not hard_chest_overflow:
                    continue
                if is_high_cost_pair and not hard_chest_overflow:
                    continue
                if cost >= 4 and plan.priority == 1 and not hard_chest_overflow:
                    continue
                # If overflow is ONLY caused by unequipped Hyakki souls/emblems (shiki_hand_n <= 7), do NOT sell
                # active chase_3star lineup units — equipping the souls clears the bench for free!
                if plan.chase_3star and n_equippable_hand >= 1 and shiki_hand_n <= 7:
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
                        elif hard_chest_overflow:
                            # Even on 9-card chest overflow, put 5-cost lineup units, 4-cost P1 carries & 2-copy pairs at
                            # the very last tiers (5/6) so 1-3 cost fillers sell first (protects 33ad04 R26 大岳丸!).
                            ov_tier = 6 if is_high_cost_pair else (5 if (cost >= 5 or (cost >= 4 and plan.priority == 1)) else (4 if plan.priority == 1 else 2))
                            sells_lineup.append((ov_tier, cost, card))
                    else:
                        # v134 Cost-Tier trim: on 七角山 at Lv7+ (1g odds=12%) or fast8 at Lv8+ (2g odds=10-15%),
                        # trim dead far-away 1g/2g extras FIRST on true 8/8 shikigami overflow to protect 2-3g/4-5g carries!
                        if (
                            self.playbook.key == "qijiaoshan"
                            and self.level >= 7
                            and cost == 1
                            and copies <= 4
                            and confirmed_2star_on_board
                        ):
                            sells_lineup.append((0, copies * 10 + cost, card))
                            continue
                        if (
                            self.effective_archetype() in ("fast8", "fast9")
                            and self.playbook.key != "qijiaoshan"
                            and self.level >= 8
                            and cost <= 2
                            and copies <= 5
                            and confirmed_2star_on_board
                        ):
                            sells_lineup.append((0, copies * 10 + cost, card))
                            continue
                        # Identify the top-2/3 active 3* chases prioritizing 6+ copies, main_dps (山风/小松丸/茨木/封阳君)
                        # then copy count & cost (v145d: strictly protect >=5-copy main_dps / P1 chases on 七角山 so we
                        # NEVER sell 小松丸 right after buying 4 copies like 539f59 R17!).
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
                            )[:(3 if self.playbook.key == "qijiaoshan" else 2)]
                        }
                        is_protected_dps_chase = bool(
                            u_def is not None
                            and (
                                u_def.role == "main_dps"
                                or (self.playbook.key == "qijiaoshan" and u_def.cost >= 2 and copies >= 5)
                            )
                            and copies >= 4
                            and not hard_chest_overflow
                        )
                        if (
                            cost <= 3
                            and confirmed_2star_on_board
                            and rom not in top2_chases
                            and not is_protected_dps_chase
                            and copies <= 5
                        ):
                            sells_lineup.append((1, copies * 10 + cost, card))
                        elif hard_chest_overflow and cost <= 3 and copies <= 4 and confirmed_2star_on_board:
                            ov_t = 4 if (u_def is not None and u_def.role == "main_dps") else 2
                            sells_lineup.append((ov_t, copies * 10 + cost, card))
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
                        )[:(3 if self.playbook.key == "qijiaoshan" else 2)]
                    }
                    is_protected_dps_chase2 = bool(
                        u_def is not None
                        and (
                            u_def.role == "main_dps"
                            or (self.playbook.key == "qijiaoshan" and u_def.cost >= 2 and copies >= 5)
                        )
                        and copies >= 4
                        and not hard_chest_overflow
                    )
                    if (not plan.chase_3star) or (rom not in top2_chases and not is_protected_dps_chase2 and copies <= 6):
                        ov_t2 = 4 if (u_def is not None and u_def.role == "main_dps") else 3
                        sells_lineup.append((ov_t2, copies * 10 + cost, card))
        sells_lineup.sort(key=lambda item: (item[0], item[1]))
        out_sells = sells_non_lineup + [c for _, _, c in sells_lineup]
        # v170b/v174c Endgame 8/8 Bench Deadlock Breaker (fixes 515042 mingfu #2 R31-R34 locking 42g unspent at HP=8
        # and 906514 qijiaoshan R15 selling 2x yamakaze when freeing 1 slot already unblocks shop!):
        # - On qijiaoshan Lv<=7, require true 8/8 shikigami bench (never sell 3* chases for unequipped souls!).
        # - Trim ONLY 1 slot (dl_cands[:1]) at len(hand_cards)==8 (2 slots only on 9+ chest overflow) so we NEVER
        #   wipe a 2-copy pair! Protect 6-copy qijiaoshan 3* chases strictly behind <6-copy extras.
        qjs_soul_only_overflow = bool(
            self.playbook.key == "qijiaoshan"
            and self.level <= 7
            and shiki_hand_n < 8
        )
        if (
            overflow
            and not out_sells
            and not qjs_soul_only_overflow
            and shiki_hand_n >= 4
            and (self.gold >= 12 or self.hp <= 26 or self.round_no >= 24)
        ):
            cur_b_dl = self.active_bond_counts()
            prim_cnt_dl = cur_b_dl.get(self.playbook.primary_bond, 0)
            pb_tiers_dl = BOND_TIERS.get(self.playbook.primary_bond, (2, 4, 6))
            dl_cands: list[tuple[tuple[int, int, int, int, int, int], HandCard]] = []
            for card in hand_cards:
                if card.kind != "shikigami" or not card.name:
                    continue
                if protected_emblem_holder_xy is not None and card.xy == protected_emblem_holder_xy:
                    continue
                rom = card.name
                cstar = max(1, getattr(card, "star", 1))
                if cstar >= 3:
                    continue
                u_dl = UNIT_BY_ROMAJI.get(rom)
                p_dl = self.playbook.unit_map.get(rom)
                cost_dl = u_dl.cost if u_dl else 1
                copies_dl = self.copies_owned(rom)
                # Never break a 7-8 copy 3* chase or sell a missing primary unit that completes a primary breakpoint!
                if copies_dl >= 7:
                    continue
                completes_prim_dl = bool(
                    rom not in board_roms
                    and u_dl is not None
                    and self.playbook.primary_bond in u_dl.bonds
                    and (prim_cnt_dl + 1) in pb_tiers_dl
                    and (prim_cnt_dl + 1) >= 5
                )
                if completes_prim_dl:
                    continue
                confirmed_2s_dl = any(bu.romaji == rom and bu.star >= 2 for bu in self.board.values())
                is_dps_dl = 1 if (u_dl is not None and u_dl.role == "main_dps") else 0
                is_prim_dl = 1 if (u_dl is not None and self.playbook.primary_bond in u_dl.bonds) else 0
                is_6copy_qjs = 1 if (self.playbook.key == "qijiaoshan" and copies_dl >= 6) else 0
                is_high_carry_chase_dl = bool(
                    cost_dl >= 4
                    and (is_dps_dl == 1 or (p_dl is not None and p_dl.priority == 1 and p_dl.chase_3star))
                )
                if confirmed_2s_dl:
                    # v175b (fixes f7618f mingfu #2 R29 selling 4g main_dps 鬼使黑 ahead of 3g bench copies!):
                    # Protect >=5-copy 4/5g carry chases completely; rank <=4-copy 4/5g carry chases DEAD LAST (t_dl=4)!
                    if is_high_carry_chase_dl and copies_dl >= 5:
                        continue
                    t_dl = 4 if is_high_carry_chase_dl else (0 if (p_dl is None or not p_dl.chase_3star) else 1)
                    dl_cands.append(((is_6copy_qjs, t_dl, copies_dl, is_dps_dl, cost_dl, cstar), card))
                elif (
                    len(self.board) >= self.level
                    and not (cost_dl >= 4 and copies_dl == 2)
                    # v173a (fixes 284815 R23 selling 5g P1 main_dps 葛叶 & 08ed54 R23 selling 4g P1 不见岳!):
                    # NEVER sell an un-starred 4/5-cost P1 core or 4/5-cost main_dps inside the 8/8 deadlock breaker!
                    and not (cost_dl >= 4 and (is_dps_dl == 1 or (p_dl is not None and p_dl.priority == 1)))
                ):
                    prio_dl = 1 if (p_dl is not None and p_dl.priority == 1) else 0
                    dl_cands.append(((is_6copy_qjs, 2, is_prim_dl, prio_dl, copies_dl, cost_dl), card))
            if dl_cands:
                dl_cands.sort(key=lambda item: item[0])
                trim_n = 2 if len(hand_cards) >= 9 else 1
                out_sells = [c for _, c in dl_cands[:trim_n]]
        return out_sells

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
        if romaji not in self.playbook.unit_map and romaji not in UNIT_BY_ROMAJI:
            return None
        return "front" if unit_wants_front_row(romaji, self.playbook) else "back"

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
        # v154b: Sort soul cards BEST-SOUL-FIRST (apex carry BiS attack souls -> other attack souls -> functional souls,
        # ordered by tier_score!) so 破势/网切/狂骨/阴摩罗 ALWAYS equip onto our 4/5-cost main carry ahead of 狰/贝吹坊!
        _, _, _, apex_top3_eq = self._soul_supply_counts()
        kind_order = {"emblem": 0, "soul": 1, "protect": 2}

        def _equip_sort_key(c: HandCard) -> tuple[int, int, float]:
            ko = kind_order[c.kind]
            if c.kind == "emblem":
                return (ko, 0 if extract_bond_from_badge(c.name) == self.playbook.primary_bond else 1, 0.0)
            if c.kind == "soul":
                sd = SOUL_BY_ROMAJI.get(c.name)
                if sd is None:
                    return (ko, 3, 0.0)
                if sd.category == "attack":
                    sub_p = 0 if c.name in apex_top3_eq else (2 if c.name == "zheng" else 1)
                else:
                    sub_p = 2
                return (ko, sub_p, -sd.tier_score)
            return (ko, 0, 0.0)

        equip_cards = sorted((c for c in hand_cards if c.kind in kind_order), key=_equip_sort_key)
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
                bench_tight_em = len(hand_cards) >= 7
                slot = self._pick_emblem_slot(
                    card.name,
                    virtual_souls,
                    excluded=emblem_excl,
                    observed_stars=observed_stars,
                    bench_tight=bench_tight_em,
                )
                if slot is None and observed_stars:
                    # v161 Fallback: ONLY for primary emblems (or high-value secondary breakpoint emblems) onto untracked
                    # or non-main_dps slots — NEVER let an off-lineup junk emblem bypass _pick_emblem_slot to clog a main_dps!
                    syn = self.synergy_breakpoint_gain((bond,)) if bond else 0.0
                    activates_tier_em = bool(
                        bond and (self.active_bond_counts().get(bond, 0) + 1) in BOND_TIERS.get(bond, ())
                    )
                    is_prim_em = bool(
                        bond and (bond == self.playbook.primary_bond or (self.playbook.key == "liudao" and bond == "六道"))
                    )
                    is_sec_em = bool(bond and not is_prim_em and bond in self.playbook.secondary_bonds)
                    allow_fb = bool(
                        (is_prim_em and (activates_tier_em or self.round_no >= 14 or bench_tight_em))
                        or (is_sec_em and activates_tier_em and syn >= 65.0)
                    )
                    if allow_fb:
                        same_bond_pref_slots = {
                            up.position
                            for up in self.playbook.units
                            if bond and UNIT_BY_ROMAJI.get(up.romaji) and bond in UNIT_BY_ROMAJI[up.romaji].bonds
                        }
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
                                and not (
                                    not is_prim_em
                                    and s in self.board
                                    and UNIT_BY_ROMAJI.get(self.board[s].romaji) is not None
                                    and UNIT_BY_ROMAJI[self.board[s].romaji].role == "main_dps"
                                )
                            ),
                            key=lambda s: (
                                1 if (s in self.board and UNIT_BY_ROMAJI.get(self.board[s].romaji) and UNIT_BY_ROMAJI[self.board[s].romaji].role == "main_dps") else 0,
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
                bench_full = len(hand_cards) >= 8
                slot = self._pick_soul_slot(
                    card.name,
                    virtual_souls,
                    excluded=excl,
                    observed_stars=observed_stars,
                    bench_tight=bench_tight,
                    bench_full=bench_full,
                )
                if slot is None and observed_stars and self.round_no >= 7:
                    # Fallback: equip onto untracked slots, BUT strictly enforce symmetric role-match:
                    # - NEVER dump an attack soul (破势/狂骨/网切) onto a known support/tank!
                    # - v144a: NEVER dump a defense/tank/fire soul (被服/蚌精/地藏像/青女房/火灵/招财猫) onto a
                    #   known main_dps (unless in preferred_souls) OR an untracked back-row even slot!
                    sdef = SOUL_BY_ROMAJI.get(card.name)
                    is_atk = bool(sdef and sdef.category == "attack")
                    is_hard_def = card.name in {
                        "bangjing", "niepanzhihuo", "beifu", "dizangxiang",
                        "jingji", "qingnvfang", "diaopinghuo", "mumei", "wangliangzhixia", "huoling", "zhaocaimao",
                    }
                    if (not is_atk) or bench_tight or self.round_no >= 20:
                        dup_losers_fb = self._duplicate_board_loser_slots(virtual_souls)
                        def _fallback_role_blocked(s_idx: int) -> bool:
                            if s_idx in dup_losers_fb:
                                return True
                            if s_idx in self.board:
                                bu_f = self.board[s_idx]
                                u_f = UNIT_BY_ROMAJI.get(bu_f.romaji)
                                p_f = self.playbook.unit_map.get(bu_f.romaji)
                                pref_f = p_f.preferred_souls if p_f else (u_f.preferred_souls if u_f else ())
                                if u_f is not None:
                                    if is_atk and u_f.role in ("fire_support", "shield_support", "front_tank") and card.name not in pref_f:
                                        return True
                                    shika_zcm_fb = bool(
                                        card.name == "zhaocaimao"
                                        and self._shika_wants_zhaocaimao(
                                            s_idx,
                                            bu_f,
                                            virtual_souls,
                                            excluded=excl,
                                            observed_stars=observed_stars,
                                        )
                                    )
                                    if is_hard_def and u_f.role == "main_dps" and card.name not in pref_f and not shika_zcm_fb:
                                        return True
                                    if is_hard_def and u_f.role == "sub_dps" and p_f is not None and p_f.priority == 1 and card.name not in pref_f:
                                        return True
                                    if (
                                        card.name == "zheng"
                                        and "zheng" not in pref_f
                                        and not unit_wants_front_row(bu_f.romaji, self.playbook)
                                        and (
                                            (u_f.role == "main_dps" and u_f.cost >= 3)
                                            or (u_f.role == "sub_dps" and not bench_full)
                                        )
                                    ):
                                        return True
                                    if (
                                        card.name == "bangjing"
                                        and not bench_full
                                        and any("bangjing" in s_eq for s_eq in virtual_souls.values())
                                    ):
                                        return True
                                    if (
                                        card.name == "huoling"
                                        and not bench_full
                                        and any("huoling" in s_eq for s_eq in virtual_souls.values())
                                    ):
                                        return True
                            else:
                                # Untracked back-row even slot is usually a DPS carry (e.g. 妖刀姬/姑获鸟) —
                                # NEVER blindly dump defense/tank souls or front-row 狰 onto an unverified back-row slot!
                                if (is_hard_def or card.name == "zheng") and (s_idx % 2 == 0):
                                    return True
                                if card.name == "bangjing" and not bench_full and any("bangjing" in s_eq for s_eq in virtual_souls.values()):
                                    return True
                                if card.name == "huoling" and not bench_full and any("huoling" in s_eq for s_eq in virtual_souls.values()):
                                    return True
                            return False
                        cands = sorted(
                            (
                                s
                                for s in observed_stars.keys()
                                if s not in excl
                                and len(virtual_souls.get(s, [])) < 2
                                and card.name not in virtual_souls.get(s, [])
                                and not _fallback_role_blocked(s)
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

    def _duplicate_board_loser_slots(self, virtual_souls: dict[int, list[str]]) -> set[int]:
        """v161b: Return weaker duplicate board slots (same romaji on 2+ slots -> 0 bond gain, queued for recall)
        so we NEVER waste souls or emblems on a duplicate copy (fixes 51af5b dup 雪女 & 7f3f38 dup 荒骷髅!)."""
        by_rom: dict[str, list[int]] = defaultdict(list)
        for sl, bu in self.board.items():
            by_rom[bu.romaji].append(sl)
        losers: set[int] = set()
        for rom, slots in by_rom.items():
            if len(slots) < 2:
                continue
            want_front = unit_wants_front_row(rom, self.playbook)
            keeper = max(
                slots,
                key=lambda sl: (
                    self.board[sl].star,
                    len(virtual_souls.get(sl, [])),
                    1 if ((sl % 2 == 1) == want_front) else 0,
                    -sl,
                ),
            )
            for sl in slots:
                if sl != keeper:
                    losers.add(sl)
        return losers

    def _pick_emblem_slot(
        self,
        emblem_name: str,
        virtual_souls: dict[int, list[str]],
        excluded: set[int] | None = None,
        observed_stars: Optional[dict[int, int]] = None,
        bench_tight: bool = False,
    ) -> Optional[int]:
        """v161: Championship emblem placement —
        1) Primary emblem -> Tier 1: permanent in-playbook non-main_dps cores (青行灯/思金神/梦山白藏主/座敷/云间不见岳/花鸟卷/季/寻香行)
           > Tier 2: permanent in-playbook main_dps > Tier 3: temporary worker (ONLY when activating a breakpoint, R14+, or bench full);
        2) Secondary emblem -> permanent in-playbook role-matched non-main_dps (hard-protects main_dps from defensive emblems);
        3) Off-lineup emblem -> HARD-BLOCKED from main_dps carries; only equips on spare non-DPS slots when useful or bench full!"""
        bond = extract_bond_from_badge(emblem_name)
        is_primary = bool(
            bond and (bond == self.playbook.primary_bond or (self.playbook.key == "liudao" and bond == "六道"))
        )
        is_secondary = bool(bond and not is_primary and bond in self.playbook.secondary_bonds)
        syn = self.synergy_breakpoint_gain((bond,)) if bond else 0.0
        activates_tier = bool(
            bond and (self.active_bond_counts().get(bond, 0) + 1) in BOND_TIERS.get(bond, ())
        )
        off_sec_bonds = frozenset({"追击", "锻刃", "嗜战", "分裂", "回响", "易形"})
        def_sec_bonds = frozenset({"护佑", "强体", "甲胄", "鬼火", "遗念", "常世", "六道"})

        best_slot, best_sc = None, -1.0
        has_flat_obs = bool(observed_stars and len(observed_stars) >= 2)
        dup_losers = self._duplicate_board_loser_slots(virtual_souls)
        for slot, bu in self.board.items():
            if excluded and slot in excluded:
                continue
            if slot in dup_losers:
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

            plan = self.playbook.unit_map.get(bu.romaji)
            in_plan = (plan is not None) and (not bu.is_worker)
            cost = u.cost if u else 1
            role = u.role if u else "sub_dps"

            if is_primary:
                if in_plan:
                    prio_bonus = 20.0 if plan.priority == 1 else (10.0 if plan.priority == 2 else 0.0)
                    if role != "main_dps":
                        # Tier 1: Permanent in-playbook support/tank/bruiser/sub_dps -> keeps carries at 2/2 DPS souls!
                        sc = 200.0 + prio_bonus + cost * 14.0 + bu.star * 12.0 + (15.0 if len(equipped) == 0 else 0.0)
                    else:
                        # Tier 2: Permanent in-playbook main_dps (beats temporary workers; prefers 0-soul carry!)
                        sc = 130.0 + prio_bonus + cost * 10.0 + bu.star * 10.0 + (18.0 if len(equipped) == 0 else -12.0)
                    if bu.romaji == "kuro_douji" and bond == "海国":
                        sc += 35.0
                    if bu.romaji == "kujira" and bond == "回响":
                        sc += 35.0
                else:
                    # Tier 3: Temporary off-comp worker -> HOLD before R14 unless activating a real bond tier or bench tight!
                    if self.round_no < 14 and not activates_tier and not bench_tight:
                        continue
                    sc = 20.0 + cost * 8.0 + bu.star * 8.0 + (10.0 if len(equipped) == 0 else 0.0)
            elif is_secondary:
                # Protect main_dps from defensive/support secondary emblems (护佑/强体/甲胄/鬼火/遗念)!
                if role == "main_dps" and bond in def_sec_bonds and not (activates_tier and syn >= 80.0 and bench_tight):
                    continue
                if in_plan:
                    role_fit = 0.0
                    if bond in off_sec_bonds and role in ("sub_dps", "front_bruiser"):
                        role_fit = 25.0
                    elif bond in def_sec_bonds and role in ("front_tank", "fire_support", "shield_support"):
                        role_fit = 25.0
                    elif role == "main_dps":
                        role_fit = -40.0  # Keep main_dps soul slots open for attack souls whenever non-carry exists!
                    sc = 115.0 + role_fit + cost * 10.0 + bu.star * 10.0 + (12.0 if len(equipped) == 0 else 0.0)
                    if bu.romaji == "kujira" and bond == "回响":
                        sc += 45.0
                else:
                    if not activates_tier and self.round_no < 14 and not bench_tight:
                        continue
                    sc = 25.0 + cost * 6.0 + bu.star * 6.0 + (8.0 if len(equipped) == 0 else 0.0)
            else:
                # Off-lineup junk emblem: NEVER clog ANY main_dps carry (白狼/山风/久次良/妖刀姬/大岳丸/雪御前/言灵)!
                if role == "main_dps":
                    continue
                if not activates_tier and not bench_tight and self.round_no < 18:
                    continue
                sc = (22.0 if not in_plan else 12.0) - cost * 2.0 + (10.0 if len(equipped) == 0 else 0.0)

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
        bench_full: bool = False,
    ) -> Optional[int]:
        sdef = SOUL_BY_ROMAJI.get(soul_romaji)
        if sdef is None:
            return None
        tank_souls = frozenset({"bangjing", "niepanzhihuo", "beifu", "dizangxiang", "jingji", "qingnvfang"})
        defense_souls = tank_souls | frozenset({"diaopinghuo", "mumei", "wangliangzhixia", "huoling", "zhaocaimao"})
        is_tank_soul = soul_romaji in tank_souls
        is_defense_soul = soul_romaji in defense_souls
        # Combat-power ladder (User Directive: higher-cost & higher-star units hold #1 priority for souls!):
        # 2* 5g (158) > 2* 4g (126) > 1* 5g (120) > 2* 3g (90) > 1* 4g (88) > 2* 2g (60) > 2* 1g (38)!
        cost_power_tbl = {1: 0.0, 2: 22.0, 3: 52.0, 4: 88.0, 5: 120.0}
        star_power_tbl = {1: 0.0, 2: 38.0, 3: 95.0}
        best_slot, best_sc = None, -1e9
        has_flat_obs = bool(observed_stars and len(observed_stars) >= 2)
        dup_losers = self._duplicate_board_loser_slots(virtual_souls)
        for slot, bu in self.board.items():
            if excluded and slot in excluded:
                continue
            if slot in dup_losers:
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

            # HARD ROLE-MATCH GUARD #1 (v164a: ALL ROUNDS incl. R24+! Fixes 09dbd6 R25 dumping 破势->薰,
            # 网切+阴摩罗->萤草, 贝吹坊->一目连, and c5d3f8 R28 dumping 应声虫->思金神/荒骷髅!)
            # Non-preferred attack souls NEVER belong on supports/tanks — keep them for DPS/bruisers!
            if (
                sdef.category == "attack"
                and role in ("fire_support", "shield_support", "front_tank")
                and soul_romaji not in pref
            ):
                continue

            # HARD ROLE-MATCH GUARD #2 (v144a/v180c: Defense/tank/pure-fire souls -> NEVER clog main_dps carries like 妖刀姬!)
            # Keep main_dps soul slots cleanly open for attack souls (破势/阴摩罗/网切/应声虫/狂骨/伤魂鸟/蝠翼),
            # with v180c orb-safety exception: allow at most 1x 招财猫 on 寻森小鹿男 ONLY when 鬼火 < 2, no 阴摩罗,
            # and fire_support (薰/思金神) already has a fire soul!
            shika_zcm_ok = bool(
                soul_romaji == "zhaocaimao"
                and self._shika_wants_zhaocaimao(
                    slot,
                    bu,
                    virtual_souls,
                    excluded=excluded,
                    observed_stars=observed_stars,
                )
            )
            if is_defense_soul and soul_romaji not in pref and not shika_zcm_ok:
                if role == "main_dps":
                    continue
                if role == "sub_dps" and plan is not None and plan.priority == 1 and not bench_tight:
                    continue

            # HARD ROLE-MATCH GUARD #2b (v159a/v161b/v165b: faaaa1 大岳丸, e71268 月读, a898cb 阿修罗, b56791 姑获鸟!):
            # 狰 is a FRONT-ROW counter-attack soul -> NEVER clog backline main_dps (cost>=3) or backline sub_dps!
            if (
                soul_romaji == "zheng"
                and "zheng" not in pref
                and not unit_wants_front_row(bu.romaji, self.playbook)
                and (
                    (role == "main_dps" and (u is not None and u.cost >= 3))
                    or (role == "sub_dps" and not bench_full)
                )
            ):
                continue

            # v165b/v169b (NGA verified: 蚌精不叠加 & 火灵边际递减!):
            # - Never waste a tank slot on a redundant 2nd 蚌精 unless bench is truly 8/8 locked!
            # - Never waste a support/tank slot on a redundant 2nd 火灵 unless bench is tight!
            if (
                soul_romaji == "bangjing"
                and not bench_full
                and any("bangjing" in s_eq for s_eq in virtual_souls.values())
            ):
                continue
            if (
                soul_romaji == "huoling"
                and not bench_full
                and any("huoling" in s_eq for s_eq in virtual_souls.values())
            ):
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
                    # v146c: 5-cost P1 apex carries — especially 寻森小鹿男 (森林王者, +45) in 七角山 — hold #1
                    # attack-soul priority even over 3* 1-2 cost cores (白狼/山风/小松丸)!
                    apex_5g_bonus = 45.0 if (bu.romaji == "hiromori_shikaotoko" and is_p1_core) else (
                        25.0 if (cost >= 5 and is_p1_core) else 0.0
                    )
                    # v154a: 狰 (counter-attack when hit) belongs on front-row bruisers (酒吞/黑童子/蟹姬/夜叉/季),
                    # NOT backline ranged main_dps carries (妖刀姬/月读/小鹿男/鬼使黑/铃鹿御前)!
                    if soul_romaji == "zheng" and "zheng" not in pref:
                        sc -= 45.0
                    else:
                        sc += 34.0 + (12.0 if is_p1_core else 0.0) + apex_5g_bonus
                elif role == "front_bruiser" and soul_romaji == "zheng":
                    sc += 42.0 + (12.0 if is_p1_core else 0.0)
                elif role == "front_tank" and soul_romaji not in pref:
                    sc -= 35.0
            elif is_tank_soul:
                if role in ("front_tank", "front_bruiser"):
                    sc += 34.0 + (10.0 if is_p1_core else 0.0)
                    # v160a: 1st 蚌精 scales off wearer's max HP -> prefer highest-HP front_tank!
                    if soul_romaji == "bangjing" and role == "front_tank":
                        sc += 12.0
                elif role == "shield_support":
                    sc += 18.0
                elif role == "main_dps" and soul_romaji not in pref:
                    sc -= 150.0
                elif role == "sub_dps" and soul_romaji not in pref:
                    sc -= 140.0
                elif role == "fire_support" and soul_romaji not in pref:
                    sc -= 28.0
                # v160a (NGA verified: 蚌精不叠加!): If another board slot ALREADY wears 蚌精,
                # heavily discount equipping a redundant 2nd 蚌精 so tanks prefer 地藏像/涅槃/被服!
                if soul_romaji == "bangjing" and any(
                    "bangjing" in s_eq for sl_eq, s_eq in virtual_souls.items() if sl_eq != slot
                ):
                    sc -= 40.0
            else:
                # Fire / utility souls (招财猫/火灵/狰/钓瓶火/木魅/魍魉之匣)
                if role in ("fire_support", "shield_support"):
                    sc += 24.0
                elif shika_zcm_ok:
                    # v180c: Orb-starved 寻森小鹿男 (鬼火<2, no 阴摩罗, 薰/思金神 already armed) takes 1x 招财猫 ahead of tanks!
                    sc += 35.0
                elif (role == "main_dps" or (role == "front_bruiser" and cost >= 5)) and soul_romaji not in pref:
                    # v129: Never let 2* 5g carries (酒吞童子 in b8113e #2, 荒川之主 in 7a0aa7 #2!) steal 火灵/招财猫
                    # from supports/tanks (2* 5g = +158 -> -150 leaves fire souls on 青行灯/海坊主/座敷!).
                    sc -= 150.0
                elif role == "sub_dps" and is_defense_soul and soul_romaji not in pref:
                    sc -= 120.0
                if soul_romaji == "huoling" and any(
                    "huoling" in s_eq for sl_eq, s_eq in virtual_souls.items() if sl_eq != slot
                ):
                    sc -= 30.0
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
                # v144a: NEVER blindly dump a defense/tank/pure-fire soul onto an untracked back-row even slot
                # (e.g. slot 6/8/10/12 where 妖刀姬/姑获鸟 sits!) — only allow untracked front-row odd slots!
                if is_defense_soul and (sl % 2 == 0):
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

    def _team_soul_counts(self) -> Counter[str]:
        """Count already-equipped souls across slot_souls and board (for non-stacking 蚌精/火灵 awareness)."""
        counts: Counter[str] = Counter()
        counted: set[int] = set()
        for sl, s_list in self.slot_souls.items():
            counted.add(sl)
            for s in s_list:
                if s in SOUL_BY_ROMAJI:
                    counts[s] += 1
        for sl, bu in self.board.items():
            if sl in counted:
                continue
            for s in bu.souls:
                if s in SOUL_BY_ROMAJI:
                    counts[s] += 1
        return counts

    def _playbook_has_front_bruiser(self) -> bool:
        return any(
            UNIT_BY_ROMAJI.get(up.romaji) is not None
            and UNIT_BY_ROMAJI[up.romaji].role == "front_bruiser"
            for up in self.playbook.units
        )

    def choose_grigri_action(self, options: list[GrigriOption]) -> tuple[str, GrigriOption]:
        """Return ('refresh', opt) or ('pick', opt)."""
        team_souls = self._team_soul_counts()
        has_bruiser = self._playbook_has_front_bruiser()
        atk_cnt, func_cnt, _, _ = self._soul_supply_counts()
        econ_picks = sum(
            1 for g in self.grigris_picked if any(k in g for k in ECON_GRIGRI_KEYWORDS)
        )
        atk_soul_grigri_kw = ("破势", "网切", "狂骨", "伤魂鸟", "阴摩罗", "贝吹坊", "蝠翼")
        def_soul_grigri_kw = ("被服", "涅槃", "地藏", "镜之御祝", "青女房", "木魅", "钓瓶火")
        scored: list[tuple[float, GrigriOption]] = []
        for o in options:
            sc_g = score_grigri(o.name, o.quality, self.playbook, self.round_no, self.realm)
            # v160a: 蚌精不叠加 -> never pick 蚌之御祝 when team already has 蚌精;
            # 狰之御祝 -> demote on zero-front_bruiser lineups (haiguo/hanshuang/liuhuo/liudao/qijiaoshan)!
            if "蚌之御祝" in o.name and team_souls.get("bangjing", 0) >= 1:
                sc_g = max(10.0, sc_g - 18.0)
            if "狰之御祝" in o.name and not has_bruiser:
                sc_g = max(10.0, sc_g - 20.0)
            # v162c: R16/R17 final grigri anti-double-econ & attack-vs-defense balance
            # (fixes d4d368 9x2* #4 picking 3rd econ 金运·大吉 at 76g, e5d8b0 #4 at 73g, 4bb89e #3 picking 被服御祝!)
            if self.round_no >= 16:
                if any(k in o.name for k in ECON_GRIGRI_KEYWORDS) and (econ_picks >= 1 or self.gold >= 50):
                    sc_g = max(12.0, sc_g - 20.0)
                if atk_cnt < func_cnt:
                    if any(k in o.name for k in atk_soul_grigri_kw):
                        sc_g += 12.0
                    elif any(k in o.name for k in def_soul_grigri_kw):
                        sc_g = max(12.0, sc_g - 14.0)
            scored.append((sc_g, o))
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

    def _soul_supply_counts(self) -> tuple[int, int, set[str], set[str]]:
        """Count owned (attack_souls, functional_souls) & collect P1 main_dps + apex carry top-3 BiS attack souls."""
        atk_cnt = 0
        func_cnt = 0
        counted_slots: set[int] = set()
        for sl, s_list in self.slot_souls.items():
            counted_slots.add(sl)
            for s in s_list:
                sd = SOUL_BY_ROMAJI.get(s)
                if sd is not None:
                    if sd.category == "attack":
                        atk_cnt += 1
                    else:
                        func_cnt += 1
        for sl, bu in self.board.items():
            if sl in counted_slots:
                continue
            for s in bu.souls:
                sd = SOUL_BY_ROMAJI.get(s)
                if sd is not None:
                    if sd.category == "attack":
                        atk_cnt += 1
                    else:
                        func_cnt += 1
        p1_dps_prefs: set[str] = set()
        apex_top3: set[str] = set()
        max_dps_cost = max(
            (
                UNIT_BY_ROMAJI[up.romaji].cost
                for up in self.playbook.units
                if UNIT_BY_ROMAJI.get(up.romaji) is not None
                and UNIT_BY_ROMAJI[up.romaji].role == "main_dps"
                and up.priority == 1
            ),
            default=4,
        )
        for up in self.playbook.units:
            u = UNIT_BY_ROMAJI.get(up.romaji)
            if u is not None and u.role == "main_dps" and (up.priority == 1 or up.chase_3star):
                atk_prefs = [
                    s for s in up.preferred_souls
                    if SOUL_BY_ROMAJI.get(s) is not None and SOUL_BY_ROMAJI[s].category == "attack"
                ]
                p1_dps_prefs.update(atk_prefs)
                if up.priority == 1 and u.cost >= max(4, max_dps_cost - 1):
                    apex_top3.update(atk_prefs[:3])
        return atk_cnt, func_cnt, p1_dps_prefs, apex_top3

    def choose_discover_option(self, options: list[DiscoverOption]) -> DiscoverOption:
        """Pick the highest-value Discover (发现御魂/发现纹章/发现式神) option!"""
        atk_cnt, func_cnt, p1_dps_prefs, apex_top3 = self._soul_supply_counts()
        team_souls = self._team_soul_counts()
        has_bruiser = self._playbook_has_front_bruiser()
        s_tier_frontline = frozenset({
            "bangjing", "dizangxiang", "beifu", "niepanzhihuo",
            "huoling", "qingnvfang", "zhaocaimao", "diaopinghuo",
        })
        need_frontline = (atk_cnt >= 3 and func_cnt < 2) or (atk_cnt >= func_cnt + 3 and func_cnt < 3)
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
                is_dup_bangjing = (opt.name == "bangjing" and team_souls.get("bangjing", 0) >= 1)
                is_dup_huoling = (opt.name == "huoling" and team_souls.get("huoling", 0) >= 1)
                # v144d/v154d/v160a/v168a: Symmetric apex carry BiS attack-soul & frontline tank/fire balance!
                if sdef is not None:
                    if sdef.category == "attack":
                        if opt.name == "zheng" and not has_bruiser:
                            sc -= 30.0
                        elif opt.name in apex_top3:
                            sc += 52.0 if atk_cnt < 2 else (30.0 if atk_cnt < 4 else 14.0)
                            if opt.name == "yinmoluo" and self.playbook.key == "qijiaoshan" and self.round_no >= 12 and team_souls.get("yinmoluo", 0) == 0:
                                sc += 12.0
                        elif opt.name in p1_dps_prefs:
                            sc += 36.0 if atk_cnt < 2 else (22.0 if atk_cnt < 3 else 10.0)
                        elif opt.name == "yingshengchong":
                            sc -= 10.0  # Pure skill-caster comps prefer burst/orb souls over normal-attack 应声虫
                        elif atk_cnt < 2:
                            sc += 18.0
                        if atk_cnt < 4 and func_cnt >= atk_cnt + 2 and not (opt.name == "zheng" and not has_bruiser):
                            sc += 18.0
                    else:
                        if is_dup_bangjing:
                            sc -= 55.0  # NGA verified: multiple 蚌精 shields DO NOT stack!
                        elif is_dup_huoling:
                            sc -= 24.0  # 2nd 火灵 heavily redundant vs 招财猫/地藏像/涅槃/输出魂
                        if atk_cnt < 2 and func_cnt >= 2:
                            sc -= 22.0
                        elif need_frontline and opt.name in s_tier_frontline and not is_dup_bangjing and not is_dup_huoling:
                            sc += 24.0
                # Bonus if directly matches an open preferred soul slot on our board (skip for non-stacking 2nd 蚌精)!
                if not is_dup_bangjing:
                    virtual_souls = {s: list(u.souls) for s, u in self.board.items()}
                    slot = self._pick_soul_slot(opt.name, virtual_souls)
                    if slot is not None and slot in self.board:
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

    @staticmethod
    def predict_hyakki_lead_xy(
        raw_xy: tuple[int, int],
        dt_s: float,
        *,
        speed_px_s: float = 226.0,
        flight_s: float = 0.30,
    ) -> tuple[int, int]:
        """v162a: Calibrated right-to-left lead-aiming for Hyakki Night Parade (n=69 live trajectories:
        100% right-to-left, median 225.7 px/s). Leads target leftward by speed*(ocr_dt + bean_flight)."""
        bx, by = int(raw_xy[0]), int(raw_xy[1])
        lead_px = int(round(speed_px_s * max(0.0, float(dt_s) + flight_s)))
        return (bx - lead_px, by)

    def choose_hyakki_loot(
        self,
        loot: list[dict],
        remaining_s: Optional[int] = None,
    ) -> Optional[dict]:
        """Pick the highest-value catchable loot card during Hyakki draft ('鬼' round).

        v165a Selective Patience Gate (fixes 90197c R31 #2 carrying 10 defense souls & only 2 attack souls!):
        With v162a's 94% first-burst hit accuracy, firing immediately at the very first walking 魍魉/招财/涅槃
        ends our Hyakki turn before 破势/网切/狂骨/伤魂鸟 walks out seconds later! While remaining_s >= 10s,
        HOLD FIRE (return None) on mediocre/redundant defense souls when carries still need attack souls!
        """
        if not loot:
            return None
        atk_cnt, func_cnt, p1_dps_prefs, apex_top3 = self._soul_supply_counts()
        team_souls = self._team_soul_counts()
        has_bruiser = self._playbook_has_front_bruiser()
        s_tier_frontline = frozenset({
            "bangjing", "dizangxiang", "beifu", "niepanzhihuo",
            "huoling", "qingnvfang", "zhaocaimao", "diaopinghuo",
        })
        need_frontline = (atk_cnt >= 3 and func_cnt < 2) or (atk_cnt >= func_cnt + 3 and func_cnt < 3)
        best, best_sc = loot[0], -1e9
        for item in loot:
            sc = 0.0
            if item["kind"] == "emblem":
                bond = extract_bond_from_badge(item["name"])
                sc = 220.0 if bond == self.playbook.primary_bond else (150.0 if bond in self.playbook.secondary_bonds else 55.0)
            elif item["kind"] == "soul":
                sdef = SOUL_BY_ROMAJI.get(item["name"])
                sc = (sdef.tier_score if sdef else 50.0)
                is_dup_bangjing = (item["name"] == "bangjing" and team_souls.get("bangjing", 0) >= 1)
                is_dup_huoling = (item["name"] == "huoling" and team_souls.get("huoling", 0) >= 1)
                if not is_dup_bangjing:
                    for plan in self.playbook.units:
                        if item["name"] in plan.preferred_souls:
                            sc += 25.0
                            break
                # v144d/v154d/v160a/v168a: Symmetric apex carry attack-soul & S-tier frontline tank/fire balance!
                if sdef is not None:
                    if sdef.category == "attack":
                        if item["name"] == "zheng" and not has_bruiser:
                            sc -= 30.0
                        elif item["name"] in apex_top3:
                            sc += 52.0 if atk_cnt < 2 else (30.0 if atk_cnt < 4 else 14.0)
                            if item["name"] == "yinmoluo" and self.playbook.key == "qijiaoshan" and self.round_no >= 12 and team_souls.get("yinmoluo", 0) == 0:
                                sc += 12.0
                        elif item["name"] in p1_dps_prefs:
                            sc += 36.0 if atk_cnt < 2 else (22.0 if atk_cnt < 3 else 10.0)
                        elif item["name"] == "yingshengchong":
                            sc -= 10.0
                        else:
                            sc += 18.0 if atk_cnt < 2 else (10.0 if atk_cnt < 3 else 0.0)
                        if atk_cnt < 4 and func_cnt >= atk_cnt + 2 and not (item["name"] == "zheng" and not has_bruiser):
                            sc += 18.0
                    else:
                        if is_dup_bangjing:
                            sc -= 55.0
                        elif is_dup_huoling:
                            sc -= 24.0
                        if atk_cnt < 2 and func_cnt >= 2:
                            sc -= 22.0
                        elif need_frontline and item["name"] in s_tier_frontline and not is_dup_bangjing and not is_dup_huoling:
                            sc += 24.0
            elif item["kind"] == "shikigami":
                u = UNIT_BY_ROMAJI.get(item["name"])
                sc = (u.cost * 18.0 if u else 20.0) + (60.0 if self.is_lineup_unit(item["name"]) else 0.0)
            # v162a: Targets walk right-to-left at 226 px/s -> any target at x < 235 is already exiting left edge
            # before OCR+flight finishes! Strongly prefer right/center targets (x in 300..980) for reliable catches.
            ix = int(item["xy"][0])
            if ix < 235:
                sc -= 120.0
            else:
                sc -= abs(ix - 680) / 1000.0
            if sc > best_sc:
                best_sc = sc
                best = item

        # v165a/v168a Symmetric Selective Patience Gate:
        # - Never starve carries of attack souls (90197c 2:10) AND never starve frontlines of tank/fire souls
        #   (v167 d2ae62 7:2 & 3e5523 8:1 R31 #2s where min_sc=120 silently blocked EVERY S-tier tank soul!).
        if remaining_s is not None and remaining_s >= 7:
            nm = best.get("name", "")
            kd = best.get("kind", "")
            is_bad_dup = (
                kd == "soul"
                and (
                    (nm == "bangjing" and team_souls.get("bangjing", 0) >= 1)
                    or (nm == "huoling" and team_souls.get("huoling", 0) >= 1)
                    or (nm == "zheng" and not has_bruiser)
                )
            )
            if is_bad_dup:
                return None
            if remaining_s >= 12:
                if kd == "emblem":
                    if best_sc < 140.0:
                        return None
                elif kd == "soul":
                    sdef_b = SOUL_BY_ROMAJI.get(nm)
                    is_good_atk = bool(sdef_b and sdef_b.category == "attack" and best_sc >= 95.0)
                    need_atk = (atk_cnt < 4) or (self.round_no >= 12 and atk_cnt <= func_cnt)
                    is_s_tank_fire = (nm in s_tier_frontline) and not is_bad_dup
                    is_first_s_tank = (
                        (nm == "bangjing" and team_souls.get("bangjing", 0) == 0)
                        or (nm == "huoling" and team_souls.get("huoling", 0) == 0 and "鬼火" in self.playbook.all_bonds)
                        or (nm in ("dizangxiang", "beifu", "niepanzhihuo") and func_cnt < 2 and not (atk_cnt == 0 and func_cnt >= 1))
                        or (need_frontline and is_s_tank_fire)
                    )
                    if is_good_atk:
                        # v168a: If carries ALREADY hold 4+ attack souls while frontline has 0-1 tank/fire souls
                        # (e.g. 3e5523 R24 with 6 atk / 0 def!), wait for a frontline soul / emblem / apex BiS!
                        if need_frontline and atk_cnt >= 4 and nm not in apex_top3:
                            return None
                    elif is_first_s_tank and not (atk_cnt < 2 and func_cnt >= 2):
                        # v168a: ACTUALLY FIRE immediately on needed S-tier frontline/fire souls (bypass min_sc=120!)
                        pass
                    else:
                        # Hold fire on low-tier/redundant defense souls while waiting for Attack Souls / Emblems!
                        if need_atk:
                            return None
                        min_sc = 120.0 if remaining_s >= 16 else 102.0
                        if best_sc < min_sc:
                            return None
                elif kd == "shikigami":
                    if best_sc < 120.0:
                        return None
        return best

    def plan_duplicator_use(
        self,
        hand_cards: list[HandCard],
        observed_stars: Optional[dict[int, int]] = None,
        unverified_slots: Optional[set[int]] = None,
        excluded_slots: Optional[set[int]] = None,
    ) -> Optional[tuple[HandCard, int, str, str]]:
        """v146: Smart usage planner for 黄金复制术 (any cost 1-5) & 白银复制术 (cost<=3).

        Effect: 选择并复制一个任意品质的1星式神 (drag onto a verified board shikigami).
        STRICT DISCIPLINE:
          - Computes GROUND-TRUTH visible copies (board + live hand_cards, NEVER stale ledger!)
            so we ONLY spend it when it triggers a REAL instant star-up merge (2->3 = 2*, 8->9 = 3*,
            or 7->9 with >=2 duplicators in hand!).
          - Priority order:
            1) S++ Instant 3* on 4/5-cost lineup carry (ANY round!)
            2) S+  Instant 3* on 3-cost chase_3star/P1 core, OR 2-cost chase_3star on 七角山 (R13+ / HP<=45)
            3) S   Instant 2* on 5-cost P1 core (ANY round!)
            4) A   Instant 2* on 4-cost P1 main_dps / front_tank (R17+ or Lv>=8 or HP<=45)
            5) B   Survival/Late-game (HP<=26 or R22+ or alive<=3) 2* on 4-cost P2 / 3-cost P1 core,
                   or 1-cost chase_3star 3* on 七角山 (R16+ or HP<=35)
            6) C   Last-breath rescue (HP<=16 or (R26+ and alive<=2)): ANY 2->3 (cost>=2) or 8->9 lineup unit!
        Returns (dup_card, target_slot, target_romaji, reason) or None (HOLD!).
        """
        dups = [c for c in hand_cards if c.kind == "duplicator"]
        if not dups or not self.board:
            return None
        # Prefer spending silver_duplicator before gold_duplicator if both qualify for a <=3-cost target!
        dups_ordered = sorted(dups, key=lambda c: (0 if c.name == "silver_duplicator" else 1, c.xy[0]))
        n_gold = sum(1 for c in dups if c.name != "silver_duplicator")
        n_total_dups = len(dups)
        obs = observed_stars or {}
        unv = unverified_slots or set()
        excl = excluded_slots or set()

        # Ground-truth visible copy counts from live board + live hand_cards (immune to stale ledger drift!)
        vis_board_copies: Counter[str] = Counter()
        for bu in self.board.values():
            vis_board_copies[bu.romaji] += 3 ** (max(1, min(3, bu.star)) - 1)
        vis_hand_copies: Counter[str] = Counter()
        for hc in hand_cards:
            if hc.kind == "shikigami" and hc.name:
                vis_hand_copies[hc.name] += 3 ** (max(1, min(3, getattr(hc, "star", 1))) - 1)

        best_choice: Optional[tuple[float, HandCard, int, str, str]] = None
        for slot, bu in self.board.items():
            if slot in excl or slot in unv:
                continue
            if obs and slot not in obs:
                continue
            rom = bu.romaji
            if bu.star >= 3 or self.star_by_unit.get(rom, 0) >= 3:
                continue
            plan = self.playbook.unit_map.get(rom)
            in_roster = plan is not None or rom in self.dynamic_roster
            if not in_roster:
                continue
            u = UNIT_BY_ROMAJI.get(rom)
            if u is None:
                continue
            cost = u.cost
            role = u.role
            prio = plan.priority if plan is not None else 2
            chase3 = bool(plan.chase_3star) if plan is not None else False
            is_prim = self.playbook.primary_bond in u.bonds
            vis_copies = vis_board_copies[rom] + vis_hand_copies[rom]

            # Pick eligible duplicator card for this unit cost
            eligible_dups = [
                d for d in dups_ordered
                if (d.name != "silver_duplicator") or (cost <= 3)
            ]
            if not eligible_dups:
                continue
            dup_card = eligible_dups[0]
            avail_dups_for_cost = len(eligible_dups)

            makes_3star = (vis_copies == 8) or (vis_copies == 7 and avail_dups_for_cost >= 2)
            makes_2star = (vis_copies == 2) and (bu.star == 1)
            if not (makes_3star or makes_2star):
                continue

            tier_score = -1.0
            reason = ""
            role_bonus = 25.0 if role == "main_dps" else (18.0 if role == "front_tank" else 0.0)
            prim_bonus = 15.0 if is_prim else 0.0

            if makes_3star:
                if cost >= 4:
                    # S++: Instant 3* 4/5-cost carry wins #1 on the spot!
                    tier_score = 1000.0 + cost * 40.0 + role_bonus + prim_bonus
                    reason = f"instant_3star_{cost}g"
                elif cost == 3 and (chase3 or prio == 1):
                    # S+: Instant 3* 3-cost core (e.g. 封阳君/一目连/花鸟卷/姑获鸟/鬼使黑)
                    tier_score = 860.0 + role_bonus + prim_bonus
                    reason = "instant_3star_3g_core"
                elif (
                    self.playbook.key == "qijiaoshan"
                    and cost == 2
                    and chase3
                    and (self.round_no >= 13 or self.hp <= 45)
                ):
                    # S+: 七角山 2-cost chase_3star carry (山风/小松丸/萤草) instant 3*!
                    tier_score = 820.0 + role_bonus + prim_bonus
                    reason = "instant_3star_qjs_2g"
                elif (
                    self.playbook.key == "qijiaoshan"
                    and cost == 1
                    and chase3
                    and (self.round_no >= 16 or self.hp <= 35)
                ):
                    # B: 七角山 1-cost chase_3star (薰/白狼) instant 3* in mid/survival!
                    tier_score = 540.0 + role_bonus
                    reason = "instant_3star_qjs_1g"
                elif self.hp <= 26 or self.round_no >= 22 or self.alive_players <= 3:
                    # B/C: Any lineup 3* in survival or late game
                    tier_score = 500.0 + cost * 25.0 + role_bonus
                    reason = "survival_3star"
            elif makes_2star:
                if cost >= 5 and (prio == 1 or is_prim or self.playbook.key == "liudao"):
                    # S: Instant 2* 5-cost legendary carry (葛叶/雪御前/大岳丸/阎魔/酒吞/平将门/月读/言灵/寻森小鹿男)!
                    tier_score = 780.0 + role_bonus + prim_bonus
                    reason = "instant_2star_5g"
                elif cost >= 5:
                    # S-: Instant 2* 5-cost flex (R18+ or HP<=45)
                    if self.round_no >= 18 or self.hp <= 45 or self.level >= 8:
                        tier_score = 700.0 + role_bonus
                        reason = "instant_2star_5g_flex"
                elif (
                    cost == 4
                    and prio == 1
                    and role in ("main_dps", "front_tank", "front_bruiser")
                    and (self.round_no >= 17 or self.level >= 8 or self.hp <= 45)
                ):
                    # A: Instant 2* 4-cost P1 main_dps/front_tank (妖刀姬/玉藻前/茨木/铃鹿御前/梦山白藏主/蝉冰雪女)!
                    tier_score = 650.0 + role_bonus + prim_bonus
                    reason = "instant_2star_4g_p1"
                elif (
                    (cost == 4 or (cost == 3 and prio == 1 and role in ("main_dps", "front_tank")))
                    and (self.hp <= 26 or self.round_no >= 22 or self.alive_players <= 3)
                ):
                    # B: Survival / late-game 2* spike on 4g P2 or 3g P1 core
                    tier_score = 480.0 + cost * 20.0 + role_bonus + prim_bonus
                    reason = "survival_2star_core"
                elif (
                    cost >= 2
                    and (self.hp <= 16 or (self.round_no >= 26 and self.alive_players <= 2))
                ):
                    # C: Last-breath survival — never die holding an unused duplicator!
                    tier_score = 320.0 + cost * 20.0 + role_bonus
                    reason = "last_breath_2star"

            if tier_score > 0.0:
                # Slight bonus if gold_duplicator is NOT spent when silver_duplicator can do it (handled by eligible_dups[0])
                if best_choice is None or tier_score > best_choice[0]:
                    best_choice = (tier_score, dup_card, slot, rom, reason)

        if best_choice is None:
            return None
        _, dup_card, target_slot, target_rom, reason = best_choice
        return dup_card, target_slot, target_rom, reason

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
            "梦山",       # Free 黄金复制术 at R1 -> instant 2* 5-cost or 3* carry win condition (v146)!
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
