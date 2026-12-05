"""Fast Offline 8-Player 百鬼棋局 Simulator & Unit Test Harness.

Tests ALL 9 lineup playbooks head-to-head against realistic 7-opponent lobbies
(including OAS-style 50g-hoarder bots AND strong human-like fast-8/reroll bots)
across shared card pools, level shop odds, 50g interest & 善见城 no-interest
realms, win/loss streaks, R5/R11/R17 grigri augments, and soul/emblem drops.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import random
from typing import Optional

from chess_pro.brain import ChessBrain
from chess_pro.catalog import (
    BOND_TIERS,
    PLAYBOOKS,
    SOULS,
    UNITS,
    UNIT_BY_ROMAJI,
    extract_bond_from_badge,
    preferred_slot_for_unit,
)
from chess_pro.policy_model import extract_buy_features, extract_econ_features, extract_value_features
from chess_pro.vision import DiscoverOption, GrigriOption, HandCard, ShopCard

# Approximate shared card pool copies per tier (matches corpus rules)
POOL_COPIES = {1: 26, 2: 22, 3: 18, 4: 13, 5: 10}
# Shop cost odds by level 1..9
LEVEL_ODDS: dict[int, tuple[float, float, float, float, float]] = {
    1: (1.00, 0.00, 0.00, 0.00, 0.00),
    2: (0.75, 0.25, 0.00, 0.00, 0.00),
    3: (0.55, 0.35, 0.10, 0.00, 0.00),
    4: (0.40, 0.38, 0.20, 0.02, 0.00),
    5: (0.28, 0.35, 0.28, 0.09, 0.00),
    6: (0.18, 0.30, 0.33, 0.17, 0.02),
    7: (0.12, 0.22, 0.32, 0.26, 0.08),
    8: (0.08, 0.15, 0.27, 0.32, 0.18),
    9: (0.05, 0.10, 0.20, 0.33, 0.32),
}
# Exact S4 六道之门 exp-to-next-level table (verified from live HUD exp_max!)
EXP_TO_NEXT = {1: 2, 2: 6, 3: 10, 4: 18, 5: 24, 6: 36, 7: 48, 8: 66, 9: 999}

CLASSIC_UNITS = list(UNITS)
UNITS_BY_COST: dict[int, list[str]] = {c: [u.romaji for u in CLASSIC_UNITS if u.cost == c] for c in range(1, 6)}


@dataclass
class SimPlayer:
    pid: int
    name: str
    brain: ChessBrain
    policy_mode: str = "chess_pro"  # "chess_pro" | "oas_baseline" | "strong_bot"
    hp: int = 100
    gold: int = 6
    level: int = 2
    exp: int = 0
    streak: int = 0  # positive = win streak, negative = loss streak
    hand: list[str] = field(default_factory=list)
    soul_hand: list[str] = field(default_factory=list)
    emblem_hand: list[str] = field(default_factory=list)
    grigri_power: float = 0.0
    eliminated_round: Optional[int] = None
    final_rank: Optional[int] = None


def _draw_shop(pool: Counter[str], level: int, rng: random.Random) -> list[ShopCard]:
    odds = LEVEL_ODDS[max(1, min(9, level))]
    cards: list[ShopCard] = []
    for slot in (5, 4, 3, 2, 1):
        tier = rng.choices([1, 2, 3, 4, 5], weights=odds, k=1)[0]
        avail = [r for r in UNITS_BY_COST[tier] if pool[r] > 0]
        if not avail:
            avail = [r for r, cnt in pool.items() if cnt > 0]
        if not avail:
            continue
        rom = rng.choice(avail)
        u = UNIT_BY_ROMAJI[rom]
        cards.append(ShopCard(slot=slot, romaji=rom, name=u.name, price=u.cost, click_xy=(0, 0)))
    return cards


def _check_star_merge(p: SimPlayer) -> None:
    """Auto-merge 3x 1* -> 2* and 3x 2* -> 3* across board + hand."""
    # Count total base copies on board and hand
    while True:
        merged = False
        # Board unit copies + hand copies
        for rom in list(set(p.hand) | {u.romaji for u in p.brain.board.values()}):
            board_units = [u for u in p.brain.board.values() if u.romaji == rom]
            cur_star = max((u.star for u in board_units), default=0)
            hand_cnt = p.hand.count(rom)
            if cur_star == 1 and hand_cnt >= 2:
                # 1 on board + 2 in hand -> 2* on board!
                for _ in range(2):
                    p.hand.remove(rom)
                board_units[0].star = 2
                p.brain.star_by_unit[rom] = max(p.brain.star_by_unit.get(rom, 0), 2)
                merged = True
            elif cur_star == 2 and hand_cnt >= 6:
                # 2* (3 copies) + 6 in hand -> 3*!
                for _ in range(6):
                    p.hand.remove(rom)
                board_units[0].star = 3
                p.brain.star_by_unit[rom] = 3
                merged = True
            elif cur_star == 0 and hand_cnt >= 3:
                # Keep 1 upgraded indicator in star_by_unit and consume 2 copies
                for _ in range(2):
                    p.hand.remove(rom)
                p.brain.star_by_unit[rom] = max(p.brain.star_by_unit.get(rom, 0), 2)
                merged = True
        if not merged:
            break


def _combat_power(p: SimPlayer) -> float:
    """Realistic 百鬼棋局 combat power model: star^2 * cost, synergies, souls, positioning, grigri."""
    power = 0.0
    front_cnt = 0
    back_cnt = 0
    has_left_fire = False
    for slot, bu in p.brain.board.items():
        u = UNIT_BY_ROMAJI.get(bu.romaji)
        cost = u.cost if u else 2
        star_mult = {1: 1.0, 2: 2.35, 3: 5.4}.get(bu.star, 1.0)
        unit_pow = (4.5 + cost * 2.8) * star_mult

        # Positioning quality (odd=front, even=back)
        if slot % 2 == 1:
            front_cnt += 1
            if u and u.role in ("front_tank", "front_bruiser", "shield_support"):
                unit_pow *= 1.12
            elif u and u.role == "main_dps":
                unit_pow *= 0.85  # Squishy carry exposed in front row!
        else:
            back_cnt += 1
            if u and u.role in ("main_dps", "sub_dps", "fire_support"):
                unit_pow *= 1.10
        if slot in (1, 2, 3, 4) and u and u.role == "fire_support":
            has_left_fire = True

        # Soul synergy bonus
        for sname in bu.souls:
            if sname in p.brain.playbook.unit_map.get(bu.romaji, type("X", (), {"preferred_souls": ()})()).preferred_souls:
                unit_pow *= 1.22
            elif sname in {s.romaji for s in SOULS}:
                unit_pow *= 1.10

        if bu.has_protect:
            unit_pow *= 1.15
        power += unit_pow

    # Exact S4 BOND_TIERS synergy multipliers (properly rewards 3/5/6/8 七角山, 1 六道, 2 常世, 6/8/9 primary!)
    bonds = p.brain.active_bond_counts()
    for b, cnt in bonds.items():
        tiers = BOND_TIERS.get(b, (2, 4, 6))
        active = 0
        for t in tiers:
            if cnt >= t:
                active = t
        if active <= 0:
            continue
        if tiers == (1,):
            power *= 1.05
        elif active >= 8:
            power *= 1.55
        elif active >= 6:
            power *= 1.40
        elif active == 5:
            power *= 1.28
        elif active >= 4:
            power *= 1.18
        elif active >= 2:
            power *= 1.07

    # S4 七角山 multi-3* scaling bonus: every 3* unit scales 七角山 dramatically!
    qjs_cnt = bonds.get("七角山", 0)
    if qjs_cnt >= 3:
        n_3star_board = sum(1 for bu in p.brain.board.values() if bu.star >= 3)
        if n_3star_board > 0:
            per_3star = 0.20 if qjs_cnt >= 6 else 0.12
            power *= (1.0 + per_3star * n_3star_board)

    # Balanced front/back + fire starter bonus
    if front_cnt >= 2 and back_cnt >= 2:
        power *= 1.08
    if has_left_fire:
        power *= 1.08

    return power + p.grigri_power


def _make_hand_cards(p: SimPlayer) -> list[HandCard]:
    cards: list[HandCard] = []
    x = 200
    for rom in p.hand:
        u = UNIT_BY_ROMAJI.get(rom)
        cards.append(HandCard("shikigami", rom, u.name if u else rom, (x, 620), (x - 30, 560, 60, 110), 0.99))
        x += 65
    for srom in p.soul_hand:
        cards.append(HandCard("soul", srom, srom, (x, 620), (x - 30, 560, 60, 110), 0.99))
        x += 65
    for emb in p.emblem_hand:
        cards.append(HandCard("emblem", emb, emb, (x, 620), (x - 30, 560, 60, 110), 0.99))
        x += 65
    return cards


def _take_turn(
    p: SimPlayer,
    pool: Counter[str],
    round_no: int,
    alive: int,
    rng: random.Random,
    traces: Optional[dict] = None,
) -> None:
    p.brain.update_hud(
        round_no=round_no,
        gold=p.gold,
        level=p.level,
        exp_cur=p.exp,
        exp_max=EXP_TO_NEXT.get(p.level, 999),
        hp=p.hp,
        alive_players=alive,
        streak=p.streak,
    )

    # 1. R5 / R11 / R17 Grigri augment
    if round_no in (5, 11, 17):
        q = rng.choice(["copper", "silver", "gold"])
        cand_names = [
            f"{p.brain.playbook.primary_bond}纹章",
            "折上加折", "轮入之道·叁", "金运·大吉", "经验御守·贰", "破军之势·贰",
            "招财猫御祝", "破势御祝", "鬼神助力·贰", "捷径", "洪福·小", "奉纳符", "厚积薄发",
        ]
        opts = [
            GrigriOption(i, q, rng.choice(cand_names), "", (0, 0), (0, 0), 1)
            for i in (1, 2, 3)
        ]
        act, chosen = p.brain.choose_grigri_action(opts)
        if act == "refresh":
            chosen.name = rng.choice(cand_names)
            chosen.refresh_left = 0
            _, chosen = p.brain.choose_grigri_action(opts)
        bond = extract_bond_from_badge(chosen.name)
        if bond and "纹章" in chosen.name:
            p.emblem_hand.append(chosen.name)
        elif "金运" in chosen.name or "折上加折" in chosen.name:
            p.gold += 14 if q == "gold" else 8
        elif "经验" in chosen.name or "捷径" in chosen.name:
            p.exp += 12 if q == "gold" else 8
        else:
            p.grigri_power += 18.0 if q == "gold" else 10.0

    # 2. PVE rounds drop souls/emblems
    if round_no in (3, 9, 15, 21, 27):
        disc_souls = rng.sample(SOULS, 3)
        disc_opts = [
            DiscoverOption(i + 1, "soul", s.romaji, s.name, (0, 0))
            for i, s in enumerate(disc_souls)
        ]
        if p.policy_mode == "oas_baseline":
            picked = rng.choice(disc_opts)  # OAS literally uses random.choice!
        else:
            picked = p.brain.choose_discover_option(disc_opts)
        p.soul_hand.append(picked.name)
        if round_no in (15, 27) and rng.random() < 0.45:
            p.emblem_hand.append(f"{p.brain.playbook.primary_bond}纹章")

    # 3. Natural shop + economy loop (v69: Level-Up FIRST -> Buy from current shop -> Refresh!)
    shop = _draw_shop(pool, p.level, rng)
    max_actions = 4 if p.policy_mode == "oas_baseline" else 22
    for step in range(max_actions):
        p.brain.sync_hand(_make_hand_cards(p))
        p.brain.update_hud(gold=p.gold, level=p.level, exp_cur=p.exp, exp_max=EXP_TO_NEXT.get(p.level, 999))

        # 3a. Priority Level-Up FIRST (full level-up always first; partial EXP preserves above-50g
        #     budget for wanted core cards already sitting in the current shop!)
        hand_sz = len(p.hand) + len(p.soul_hand) + len(p.emblem_hand)
        if p.policy_mode != "oas_baseline":
            econ_lv_feat = extract_econ_features(p.brain) if traces is not None else None
            lv_action = p.brain.decide_economy_action(free_refresh=0)
            if lv_action == "level_up" and p.level < 9 and p.gold >= 4:
                exp_need_sim = max(0, EXP_TO_NEXT.get(p.level, 999) - p.exp)
                clicks_sim = (exp_need_sim + 3) // 4 if exp_need_sim > 0 else 1
                floor_sim = p.brain.level_up_floor(clicks_sim)
                will_finish_sim = (p.gold - clicks_sim * 4) >= floor_sim
                eff_cap_sim = p.brain.max_interest_gold if p.hp >= 62 else min(50, p.brain.max_interest_gold)
                reserve_for_shop = 0
                if not will_finish_sim and floor_sim >= eff_cap_sim:
                    wb = p.brain.pick_shop_buys(shop, hand_size=hand_sz)
                    if wb:
                        reserve_for_shop = sum(c.price for c in wb)
                if p.gold >= floor_sim + reserve_for_shop + 4:
                    if traces is not None and econ_lv_feat is not None:
                        traces["econ"].append((econ_lv_feat, "level_up"))
                    p.gold -= 4
                    p.exp += 4
                    while p.level < 9 and p.exp >= EXP_TO_NEXT[p.level]:
                        p.exp -= EXP_TO_NEXT[p.level]
                        p.level += 1
                    continue

        # 3b. Buy from shop (honors strict 50g interest line)
        buys = p.brain.pick_shop_buys(shop, hand_size=hand_sz)
        if traces is not None and shop:
            bought_slots = {c.slot for c in buys}
            for sc in shop:
                if sc.price <= p.gold:
                    traces["buy"].append((extract_buy_features(p.brain, sc, hand_size=hand_sz), sc.slot in bought_slots))
        for card in buys:
            if card.price <= p.gold and card.romaji and len(p.hand) < 8:
                p.gold -= card.price
                p.hand.append(card.romaji)
                pool[card.romaji] = max(0, pool[card.romaji] - 1)
                shop = [s for s in shop if s.slot != card.slot]
        _check_star_merge(p)
        p.brain.sync_hand(_make_hand_cards(p))
        p.brain.update_hud(gold=p.gold, level=p.level, exp_cur=p.exp, exp_max=EXP_TO_NEXT.get(p.level, 999))

        # 3c. Economy decision (Refresh or Stop; OAS baseline may level here)
        if p.policy_mode == "oas_baseline":
            # OAS baseline: rigid 50g reserve forever!
            if p.level < p.brain.playbook.final_level and p.gold >= 50 + max(4, EXP_TO_NEXT.get(p.level, 999) - p.exp):
                action = "level_up"
            elif p.gold >= 52 and step < 2:
                action = "refresh"
            else:
                action = "stop"
        else:
            econ_feat = extract_econ_features(p.brain) if traces is not None else None
            action = p.brain.decide_economy_action(free_refresh=0)
            if traces is not None and econ_feat is not None and action in ("stop", "level_up", "refresh"):
                traces["econ"].append((econ_feat, action))

        if action == "level_up" and p.level < 9 and p.gold >= 4:
            p.gold -= 4
            p.exp += 4
            while p.level < 9 and p.exp >= EXP_TO_NEXT[p.level]:
                p.exp -= EXP_TO_NEXT[p.level]
                p.level += 1
        elif action == "refresh" and p.gold >= 2:
            p.gold -= 2
            p.brain.refreshes_this_round += 1
            shop = _draw_shop(pool, p.level, rng)
        else:
            break

    # 4. Deploy & swap workers & sell excess bench
    p.brain.update_hud(level=p.level, gold=p.gold)
    hc = _make_hand_cards(p)
    p.brain.sync_hand(hc)
    for card, slot, is_worker in p.brain.plan_deployments(hc, set(p.brain.board.keys())):
        if card.name in p.hand:
            p.hand.remove(card.name)
            p.brain.sync_hand(_make_hand_cards(p))
            p.brain.record_deploy(card.name, slot, is_worker=is_worker)
    swap = p.brain.plan_worker_swap(_make_hand_cards(p))
    if swap is not None:
        old_slot, new_card, should_sell = swap
        old_u = p.brain.board.get(old_slot)
        if old_u is not None and new_card.name in p.hand:
            p.brain.record_recall(old_slot)
            if should_sell:
                p.brain.record_sell(old_u.romaji, star=old_u.star)
                p.gold += max(1, (UNIT_BY_ROMAJI[old_u.romaji].cost if old_u.romaji in UNIT_BY_ROMAJI else 1) * (3 ** (old_u.star - 1)) - 1)
            else:
                p.hand.append(old_u.romaji)
            p.hand.remove(new_card.name)
            p.brain.sync_hand(_make_hand_cards(p))
            target_slot = preferred_slot_for_unit(new_card.name, p.brain.playbook, set(p.brain.board.keys())) or old_slot
            p.brain.record_deploy(new_card.name, target_slot, is_worker=False)

    # 5. Equip souls & emblems
    if p.policy_mode != "oas_baseline" or rng.random() < 0.25:
        for card, slot in p.brain.plan_soul_equips(_make_hand_cards(p)):
            if card.kind == "soul" and card.name in p.soul_hand:
                p.soul_hand.remove(card.name)
                p.brain.record_soul_equipped(slot, card.name, is_emblem=False)
            elif card.kind == "emblem" and card.name in p.emblem_hand:
                p.emblem_hand.remove(card.name)
                p.brain.record_soul_equipped(slot, card.name, is_emblem=True)

    # 6. Sell bench junk
    hc = _make_hand_cards(p)
    p.brain.sync_hand(hc)
    for card in p.brain.plan_bench_sells(hc, urgent=len(p.hand) >= 8):
        if card.name in p.hand:
            p.hand.remove(card.name)
            p.brain.record_sell(card.name, star=card.star)
            pool[card.name] += 1
            p.gold += UNIT_BY_ROMAJI[card.name].cost if card.name in UNIT_BY_ROMAJI else 1
    p.brain.sync_hand(_make_hand_cards(p))


def simulate_lobby(
    hero_lineup: str,
    seed: int = 0,
    realm: str = "铃鹿山",
    opponent_mode: str = "mixed",
    hero_policy_mode: str = "hybrid",
    collect_traces: bool = False,
) -> dict:
    """Run one complete 8-player 百鬼棋局 match and return hero's rank & telemetry."""
    rng = random.Random(seed)
    pool: Counter[str] = Counter({u.romaji: POOL_COPIES[u.cost] for u in CLASSIC_UNITS})
    all_keys = list(PLAYBOOKS.keys())

    players: list[SimPlayer] = [
        SimPlayer(0, f"HERO_{hero_lineup}", ChessBrain(hero_lineup, policy_mode=hero_policy_mode), policy_mode="chess_pro")
    ]
    for i in range(1, 8):
        opp_key = rng.choice(all_keys)
        # Tougher 卓绝-tier mixed lobby: 2 OAS bots + 5 strong chess_pro opponents (previously 4 OAS + 3 pro)
        mode = "oas_baseline" if (opponent_mode == "oas" or (opponent_mode == "mixed" and i <= 2)) else "chess_pro"
        players.append(SimPlayer(i, f"OPP{i}_{opp_key}", ChessBrain(opp_key, policy_mode="rule"), policy_mode=mode))

    for p in players:
        p.brain.set_realm(realm)

    traces = {"econ": [], "buy": [], "val": []} if collect_traces else None
    next_rank = 8
    for round_no in range(1, 45):
        alive_players = [p for p in players if p.eliminated_round is None]
        if len(alive_players) <= 1:
            break

        # Round income + passive exp
        for p in alive_players:
            interest = 0 if p.brain.no_interest_realm else min(5, p.gold // 10)
            streak_bonus = min(3, abs(p.streak) // 2)
            p.gold += 5 + interest + streak_bonus
            p.exp += 2
            while p.level < 9 and p.exp >= EXP_TO_NEXT[p.level]:
                p.exp -= EXP_TO_NEXT[p.level]
                p.level += 1
            _take_turn(p, pool, round_no, len(alive_players), rng, traces=(traces if p.pid == 0 else None))
            if traces is not None and p.pid == 0 and round_no >= 4:
                traces["val"].append(extract_value_features(p.brain))

        # Pairwise PvP combat (skip PVE rounds 1, 3, 9, 15)
        if round_no not in (1, 3, 9, 15):
            rng.shuffle(alive_players)
            for idx in range(0, len(alive_players) - 1, 2):
                a, b = alive_players[idx], alive_players[idx + 1]
                pa = _combat_power(a) * rng.uniform(0.92, 1.08)
                pb = _combat_power(b) * rng.uniform(0.92, 1.08)
                if pa >= pb:
                    winner, loser, diff = a, b, (pa - pb) / max(1.0, pa)
                else:
                    winner, loser, diff = b, a, (pb - pa) / max(1.0, pb)
                dmg = max(4, min(26, int(round(4 + round_no * 0.55 + diff * 14))))
                loser.hp -= dmg
                winner.gold += 1  # Official tooltip: 每次战斗获得胜利时，可额外获得 1 金币
                winner.streak = max(1, winner.streak + 1)
                loser.streak = min(-1, loser.streak - 1)

            newly_dead = [p for p in alive_players if p.hp <= 0]
            newly_dead.sort(key=lambda x: x.hp)  # Lowest HP dies first (worse rank)
            for dead in newly_dead:
                dead.eliminated_round = round_no
                dead.final_rank = next_rank
                next_rank -= 1
                # Return units to shared pool
                for bu in dead.brain.board.values():
                    pool[bu.romaji] += 3 ** (bu.star - 1)
                for rom in dead.hand:
                    pool[rom] += 1

    survivors = [p for p in players if p.final_rank is None]
    survivors.sort(key=lambda x: -x.hp)
    for idx, s in enumerate(survivors, 1):
        s.final_rank = idx

    hero = players[0]
    summary = hero.brain.board_strength_summary()
    out = {
        "lineup": hero_lineup,
        "realm": realm,
        "rank": hero.final_rank,
        "hp": hero.hp,
        "level": hero.level,
        "gold_end": hero.gold,
        **summary,
    }
    if traces is not None:
        out["traces"] = traces
    return out


def run_benchmark(games_per_lineup: int = 30) -> dict:
    """Benchmark ALL 9 lineup playbooks in simulated 8-player lobbies."""
    report = {}
    for key in PLAYBOOKS:
        ranks = []
        for g in range(games_per_lineup):
            realm = "善见城" if g % 5 == 0 else "铃鹿山"
            res = simulate_lobby(key, seed=1000 + hash(key) % 997 + g * 17, realm=realm, opponent_mode="mixed")
            ranks.append(res["rank"])
        top1 = sum(1 for r in ranks if r == 1)
        top4 = sum(1 for r in ranks if r <= 4)
        report[key] = {
            "games": len(ranks),
            "top1": top1,
            "top1_rate": round(top1 / len(ranks), 3),
            "top4": top4,
            "top4_rate": round(top4 / len(ranks), 3),
            "avg_rank": round(sum(ranks) / len(ranks), 2),
        }
    return report


if __name__ == "__main__":
    rep = run_benchmark(30)
    print("=== CHESS_PRO MULTI-LINEUP 8-PLAYER LOBBY BENCHMARK (vs mixed OAS+Pro opponents) ===")
    for k, v in rep.items():
        print(
            f"  {k:12s} ({PLAYBOOKS[k].display_name:3s}) | "
            f"1st={v['top1']:2d}/{v['games']} ({v['top1_rate']:5.1%}) | "
            f"Top4={v['top4']:2d}/{v['games']} ({v['top4_rate']:5.1%}) | "
            f"avg_rank={v['avg_rank']:.2f}"
        )
