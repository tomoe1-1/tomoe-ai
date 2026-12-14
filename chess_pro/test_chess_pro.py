"""Unit tests for chess_pro safety invariants, vision loading, strategy & economy."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
from chess_pro.brain import ChessBrain
from chess_pro.catalog import (
    PLAYBOOKS,
    SOULS,
    UNIT_BY_ROMAJI,
    UNITS,
    choose_opening_playbook,
    resolve_soul_name,
    resolve_unit_name,
    score_grigri,
)
from chess_pro.device import ALLOWED_INSTANCE, ALLOWED_SERIAL, ActionLimitReached, StopRequested, Tomoe1Device
from chess_pro.simulator import simulate_lobby
from chess_pro.vision import ChessVision, DiscoverOption, GrigriOption, HandCard, ShopCard


class TestDeviceSafety(unittest.TestCase):
    def test_rejects_tomoe2_serial_and_instance(self) -> None:
        with self.assertRaises(PermissionError):
            Tomoe1Device(serial="127.0.0.1:16448", instance=0, read_only=True)
        with self.assertRaises(PermissionError):
            Tomoe1Device(serial=ALLOWED_SERIAL, instance=2, read_only=True)

    def test_nemu_coordinate_transform(self) -> None:
        # Verified against live MuMu15 external_renderer_ipc.dll (DLL applies rotation=90 internally)
        dev = Tomoe1Device.__new__(Tomoe1Device)
        dev.width, dev.height = 1280, 720
        self.assertEqual(dev._nemu_xy(0, 0), (0, 0))
        self.assertEqual(dev._nemu_xy(1205, 656), (1205, 656))
        self.assertEqual(dev._nemu_xy(640, 360), (640, 360))

    def test_one_budget_covers_both_input_types_and_stop_has_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "STOP"
            with patch("chess_pro.device.DEFAULT_STOP_FILE", stop), patch.object(Tomoe1Device, "_init_nemu"):
                dev = Tomoe1Device(stop_file=stop, max_actions=1)
                with patch.object(dev, "_adb_cmd") as send:
                    dev.tap(10, 10, after_s=0)
                    with self.assertRaises(ActionLimitReached):
                        dev.press_and_drag((10, 10), (20, 20), after_s=0)
                    stop.touch()
                    with self.assertRaises(StopRequested):
                        dev.tap(10, 10)
                    self.assertEqual(dev.actions, 1)
                    send.assert_called_once()


class TestCatalogAndVision(unittest.TestCase):
    def test_catalog_completeness(self) -> None:
        self.assertGreaterEqual(len(UNITS), 62)  # 57 classic + S4 六道
        self.assertEqual(len(SOULS), 20)
        self.assertEqual(len(PLAYBOOKS), 10)  # 9 classic + S4 liudao
        self.assertEqual(resolve_unit_name("荒川之主").romaji, "arakawa_no_nushi")
        self.assertEqual(resolve_unit_name("言灵").romaji, "kotodama")
        self.assertEqual(resolve_unit_name("SP千姬").romaji, "keisei_chihime")
        self.assertEqual(resolve_soul_name("破势").romaji, "poshi")
        self.assertEqual(resolve_soul_name("招财猫").romaji, "zhaocaimao")

    def test_vision_templates_load(self) -> None:
        vis = ChessVision()
        self.assertGreaterEqual(len(vis.ui), 40)
        self.assertGreaterEqual(len(vis.hand_shiki), 55)
        self.assertGreaterEqual(len(vis.store_shiki), 55)
        self.assertEqual(len(vis.hand_souls), 20)
        self.assertGreaterEqual(len(vis.grigri_icons), 150)

    def test_opening_selects_from_current_cards(self) -> None:
        self.assertEqual(choose_opening_playbook([], ["shiro_douji", "hangan"]).key, "mingfu")
        self.assertEqual(choose_opening_playbook(["bakekujira", "kanihime"], ["hangan"]).key, "haiguo")
        self.assertEqual(choose_opening_playbook([], []).key, "arakawa")


class TestChampionshipBrain(unittest.TestCase):
    def test_shanjiancheng_zero_reserve(self) -> None:
        brain = ChessBrain("arakawa")
        brain.set_realm("善见城")
        brain.update_hud(round_no=7, gold=26, level=4, exp_cur=2, exp_max=10, hp=92, alive_players=8)
        self.assertTrue(brain.no_interest_realm)
        self.assertEqual(brain.gold_reserve(), 0)
        self.assertNotEqual(brain.decide_economy_action(), "stop")

    def test_survival_all_in_never_dies_with_50_gold(self) -> None:
        brain = ChessBrain("mingfu")
        brain.set_realm("铃鹿山")
        brain.update_hud(round_no=19, gold=52, level=8, exp_cur=4, exp_max=56, hp=24, alive_players=4)
        self.assertEqual(brain.gold_reserve(), 0)
        self.assertEqual(brain.decide_economy_action(), "refresh")

    def test_top3_endgame_all_in(self) -> None:
        brain = ChessBrain("haiguo")
        brain.set_realm("铃鹿山")
        brain.update_hud(round_no=24, gold=56, level=8, exp_cur=10, exp_max=56, hp=60, alive_players=2)
        self.assertEqual(brain.gold_reserve(), 0)
        self.assertIn(brain.decide_economy_action(), ("refresh", "level_up"))

    def test_stops_buying_at_3star_and_sells_extra(self) -> None:
        brain = ChessBrain("arakawa")
        brain.update_hud(round_no=16, gold=40, level=7)
        brain.record_deploy("kingyohime", 6)
        brain.sync_board_stars({6: 3})
        card = ShopCard(5, "kingyohime", "金鱼姬", 3, (430, 150))
        self.assertLess(brain.score_shop_card(card), 0.0)
        extra_hand = [HandCard("shikigami", "kingyohime", "金鱼姬", (300, 620), (270, 560, 60, 110), 0.99)]
        sells = brain.plan_bench_sells(extra_hand)
        self.assertEqual(len(sells), 1)

    def test_discover_prefers_primary_emblem_and_bis_soul(self) -> None:
        brain = ChessBrain("arakawa")
        brain.record_deploy("kujira", 5)
        opts = [
            DiscoverOption(1, "emblem", "寒霜纹章", "寒霜纹章", (425, 343)),
            DiscoverOption(2, "emblem", "荒川纹章", "荒川纹章", (640, 343)),
            DiscoverOption(3, "soul", "qingnvfang", "青女房", (856, 344)),
        ]
        chosen = brain.choose_discover_option(opts)
        self.assertEqual(chosen.index, 2)

    def test_soul_equip_matches_roles(self) -> None:
        brain = ChessBrain("pinganjing")
        brain.update_hud(round_no=12, level=7)
        brain.record_deploy("aoandon", 2)  # fire support
        brain.record_deploy("youtou_hime", 10)  # main dps
        brain.record_deploy("bakedanuki", 5)  # front tank
        hand = [
            HandCard("soul", "poshi", "破势", (300, 620), (270, 560, 60, 110), 0.95),
            HandCard("soul", "zhaocaimao", "招财猫", (370, 620), (340, 560, 60, 110), 0.95),
            HandCard("soul", "dizangxiang", "地藏像", (440, 620), (410, 560, 60, 110), 0.95),
        ]
        plan = dict((c.name, slot) for c, slot in brain.plan_soul_equips(hand))
        self.assertEqual(plan["poshi"], 10)
        self.assertEqual(plan["zhaocaimao"], 2)
        self.assertEqual(plan["dizangxiang"], 5)

    def test_grigri_scores_matching_emblem_top(self) -> None:
        pb = PLAYBOOKS["mingfu"]
        s_match = score_grigri("冥府纹章", "gold", pb, round_no=5)
        s_other = score_grigri("寒霜纹章", "gold", pb, round_no=5)
        self.assertGreater(s_match, s_other + 35.0)

    def test_interest_cap_and_streak_economy(self) -> None:
        # 1. 修行·小 raises interest cap to 70g!
        brain = ChessBrain("arakawa")
        brain.record_grigri_picked("修行·小")
        self.assertEqual(brain.max_interest_gold, 70)
        brain.update_hud(round_no=8, gold=64, level=5, exp_cur=4, exp_max=18, hp=82, streak=-3)
        self.assertEqual(brain.gold_reserve(), 70)
        # Healthy loss streak (-3, HP=82) at 64g < 70g cap -> MUST NOT refresh or waste partial XP!
        self.assertEqual(brain.decide_economy_action(), "stop")

        # 2. Hot win streak (+4) at R8 Lv5 46g with 1 click to Lv6 -> pushes level to protect streak!
        brain2 = ChessBrain("mingfu")
        brain2.update_hud(round_no=8, gold=46, level=5, exp_cur=14, exp_max=18, hp=100, streak=4)
        self.assertEqual(brain2.decide_economy_action(), "level_up")

        # 3. 卡利息卖卡: at G=49 (1g short of 50g interest!), sells 1 expendable worker on bench!
        brain3 = ChessBrain("arakawa")
        brain3.update_hud(round_no=8, gold=49, level=4, hp=80)
        hand = [
            HandCard("shikigami", "hakurou", "白狼", (300, 620), (270, 560, 60, 110), 0.95),
            HandCard("shikigami", "kingyohime", "金鱼姬", (400, 620), (370, 560, 60, 110), 0.95),
        ]
        sells = brain3.plan_interest_sells(hand)
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].name, "hakurou")

        # 4. Mid-late game (R15 Lv6 G=64 HP=44 fast8) MUST preserve 50g interest & prioritize 升阶 (level_up), NOT refresh!
        brain4 = ChessBrain("mingfu")
        brain4.update_hud(round_no=15, gold=64, level=6, exp_cur=8, exp_max=28, hp=44, alive_players=6)
        self.assertEqual(brain4.gold_reserve(), 50)
        self.assertEqual(brain4.decide_economy_action(), "level_up")
        # Once down to 50g at Lv7 R16 HP=44 -> STOP and hold 50g max interest (do NOT burn down to 18g)!
        brain4.update_hud(round_no=16, gold=50, level=7, exp_cur=0, exp_max=40, hp=44, alive_players=6)
        self.assertEqual(brain4.decide_economy_action(), "stop")

    def test_3star_in_hand_always_deploys_and_swaps_out_1star(self) -> None:
        brain = ChessBrain("arakawa")
        brain.update_hud(round_no=18, gold=20, level=4, hp=60)
        # Even if brain.board had a stale phantom 1* kappa entry AND board is full with 1* units:
        brain.record_deploy("kappa", 4, star=1)
        brain.record_deploy("jinkougyou", 1, star=1)
        brain.record_deploy("shouzu", 3, star=1)
        brain.record_deploy("umibouzu", 5, star=1)
        hand = [HandCard("shikigami", "kappa", "河童", (700, 630), (670, 560, 60, 110), 0.95, star=3)]
        brain.sync_hand(hand)
        # Phantom 1* kappa was purged, freeing a slot for 3* kappa!
        deploys = brain.plan_deployments(hand, set(brain.board.keys()))
        self.assertEqual(len(deploys), 1)
        self.assertEqual(deploys[0][0].name, "kappa")
        self.assertEqual(deploys[0][0].star, 3)

        # And if board is genuinely 4/4 full with OTHER 1* units, swap MUST bring in 3* kappa without selling core!
        brain.record_deploy("zashiki_Warashi", 2, star=1)
        swap = brain.plan_worker_swap(hand, observed_stars={1: 1, 2: 1, 3: 1, 5: 1})
        self.assertIsNotNone(swap)
        old_slot, new_card, should_sell = swap
        self.assertEqual(new_card.name, "kappa")
        self.assertEqual(new_card.star, 3)
        self.assertFalse(should_sell)  # Never sell core unit when recalling to hand!

    def test_bond_breakpoint_synergy_optimizer(self) -> None:
        brain = ChessBrain("mingfu")
        brain.update_hud(round_no=16, gold=40, level=8, hp=55)
        # Live left-sidebar reports 3 冥府, 3 鬼火, 2 甲胄!
        brain.update_observed_bonds({"冥府": 3, "鬼火": 3, "甲胄": 2})
        # 1) Non-playbook 鲸汐千姬 (寒霜/强体/鬼火) crosses 3->4 鬼火 (+138 synergy gain!) -> MUST BUY!
        chihime = ShopCard(5, "keisei_chihime", "鲸汐千姬", 3, (430, 150))
        self.assertGreater(brain.score_shop_card(chihime), 50.0)
        # 2) 冥府纹章 in hand MUST equip even if brain.board has no tracked non-mingfu slots when observed_stars has open slots!
        brain.record_deploy("kuro_douji", 3, star=2)
        emb = HandCard("emblem", "冥府纹章", "冥府纹章", (640, 625), (600, 560, 80, 110), 0.99)
        equips = brain.plan_soul_equips([emb], observed_stars={3: 2, 10: 2})
        self.assertEqual(len(equips), 1)
        self.assertEqual(equips[0][1], 10)  # Equips onto non-mingfu slot 10, NOT kuro_douji (already 冥府)!

    def test_anti_ping_pong_touched_slots_and_2star_protection(self) -> None:
        brain = ChessBrain("mingfu")
        brain.update_hud(round_no=18, gold=40, level=7, hp=55)
        brain.record_deploy("kuro_douji", 3, star=1)
        brain.record_deploy("bakekujira", 6, star=1)
        # 1) Slot 3 already touched this round -> MUST NEVER be swapped again in same round!
        hand_2star = [HandCard("shikigami", "shiro_mujou", "鬼使白", (700, 630), (670, 560, 60, 110), 0.95, star=2)]
        swap = brain.plan_worker_swap(hand_2star, observed_stars={3: 1, 5: 2}, touched_slots={3})
        # Slot 3 is locked and unknown slot 5 is 2* (protected against 2* swap!) -> swap picks slot 6 (1* tracked), NEVER slot 3 or 5!
        self.assertIsNotNone(swap)
        self.assertEqual(swap[0], 6)
        # 2) If all tracked slots are locked and only an unknown 2* slot remains, 1* hand card MUST NOT replace it!
        hand_1star = [HandCard("shikigami", "shiro_douji", "白童子", (700, 630), (670, 560, 60, 110), 0.95, star=1)]
        self.assertIsNone(brain.plan_worker_swap(hand_1star, observed_stars={5: 2}, touched_slots={3, 6}))
        # 3) Deploying or recalling clears stale observed_bonds so subsequent checks never oscillate!
        brain.update_observed_bonds({"冥府": 3, "鬼火": 3})
        brain.record_deploy("aoandon", 2, star=1)
        self.assertEqual(brain.observed_bonds, {})

    def test_neural_policy_small_model_inference(self) -> None:
        from chess_pro.policy_model import ChessProPolicyValueNet, extract_buy_features, extract_econ_features, extract_value_features

        net = ChessProPolicyValueNet()
        brain = ChessBrain("arakawa", policy_mode="hybrid", policy_net=net)
        brain.update_hud(round_no=16, gold=56, level=7, exp_cur=16, exp_max=40, hp=65, alive_players=6, streak=3)
        ef = extract_econ_features(brain)
        vf = extract_value_features(brain)
        bf = extract_buy_features(brain, ShopCard(5, "kingyohime", "金鱼姬", 3, (430, 150)), hand_size=4)
        self.assertEqual(ef.shape, (22,))
        self.assertEqual(vf.shape, (16,))
        self.assertEqual(bf.shape, (18,))
        probs = net.predict_economy_probs(ef)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
        wp = brain.predict_win_prob()
        self.assertGreaterEqual(wp, 0.0)
        self.assertLessEqual(wp, 1.0)
        act = brain.decide_economy_action()
        self.assertIn(act, ("stop", "level_up", "refresh"))

    def test_v41_monotonic_level_copy_ledger_and_no_buy_sell_bleed(self) -> None:
        # 1) Level is strictly monotonic (transient OCR dip 9->1 must NOT drop brain.level!)
        brain = ChessBrain("haiguo", policy_mode="hybrid")
        brain.update_hud(round_no=25, gold=20, level=9, hp=60)
        brain.update_hud(round_no=25, level=1)
        self.assertEqual(brain.level, 9)

        # 2) Copy ledger tracks auto-deployed units -> already-2* non-chase unit (umi_no_Chou) MUST NOT be re-bought!
        for _ in range(3):
            brain.record_buy("umi_no_Chou")
        self.assertEqual(brain.copies_owned("umi_no_Chou"), 3)
        self.assertTrue(brain.is_on_board("umi_no_Chou"))
        sc_umi = ShopCard(5, "umi_no_Chou", "灵海蝶", 2, (430, 150))
        self.assertLess(brain.score_shop_card(sc_umi), 0.0)

        # 3) Off-comp filler MUST NOT be bought at R10 Lv5 (kills R10-R12 buy-then-sell gold bleed!)
        brain2 = ChessBrain("dajiangshan", policy_mode="hybrid")
        brain2.update_hud(round_no=10, gold=55, level=5, hp=90)
        sc_junk = ShopCard(4, "yamausagi", "山兔", 1, (600, 150))
        self.assertLess(brain2.score_shop_card(sc_junk), 0.0)

        # 4) reroll7 (pinganjing + 以伞为剑) at Lv7 R17 with 62g and 0x 3* MUST slow-roll (refresh) above 50g!
        brain3 = ChessBrain("pinganjing", policy_mode="rule")
        brain3.record_grigri_picked("以伞为剑")
        brain3.update_hud(round_no=17, gold=62, level=7, exp_cur=4, exp_max=48, hp=72)
        self.assertEqual(brain3.decide_economy_action(), "refresh")

    def test_v42_lv9_unlock_and_6bond_worker_swap(self) -> None:
        # 1) fast8 (dajiangshan) at R21 Lv8 with 58g MUST push Lv9 rather than staying trapped at Lv8!
        brain = ChessBrain("dajiangshan", policy_mode="rule")
        brain.update_hud(round_no=21, gold=62, level=8, exp_cur=48, exp_max=66, hp=45)
        self.assertEqual(brain.target_level_for_round(), 9)
        self.assertEqual(brain.decide_economy_action(), "level_up")

        # 2) In pinganjing at R16 with 4平安京 on board and a 2* off-lineup worker (yuki_onna),
        #    1* primary-bond yasha in hand MUST swap out the worker to advance toward 6平安京!
        brain2 = ChessBrain("pinganjing", policy_mode="hybrid")
        brain2.update_hud(round_no=16, gold=30, level=6, hp=60)
        brain2.record_deploy("ubume", 6, star=2)
        brain2.record_deploy("onikiri", 8, star=2)
        brain2.record_deploy("aoandon", 2, star=1)
        brain2.record_deploy("kachou_fuugetsu", 1, star=2)
        brain2.record_deploy("yuki_onna", 3, is_worker=True, star=2)
        hand = [HandCard("shikigami", "yasha", "夜叉", (700, 630), (670, 560, 60, 110), 0.95, star=1)]
        swap = brain2.plan_worker_swap(hand, observed_stars={1: 2, 2: 1, 3: 2, 6: 2, 8: 2})
        self.assertIsNotNone(swap)
        self.assertEqual(swap[0], 3)

    def test_v43_level_jump_glitch_and_neural_survival(self) -> None:
        from chess_pro.policy_model import ChessProPolicyValueNet

        # 1) Sudden impossible OCR jump (e.g. 三阶->九阶 at R09) MUST be rejected!
        brain = ChessBrain("liuhuo", policy_mode="neural")
        brain.update_hud(round_no=9, gold=34, level=3, hp=86)
        brain.update_hud(round_no=9, level=9)
        self.assertEqual(brain.level, 3)
        # Valid +1 level step at R09 -> accepted
        brain.update_hud(round_no=9, level=4)
        self.assertEqual(brain.level, 4)

        # 2) Pure neural mode MUST NOT stop with unspent gold when HP <= 30 (survival ALL-IN override)!
        net = ChessProPolicyValueNet()
        # Force predict_economy_probs to return "stop" so we verify the survival guard overrides it.
        net.predict_economy_probs = lambda _feat: {"stop": 0.99, "level_up": 0.005, "refresh": 0.005}  # type: ignore[method-assign]
        brain2 = ChessBrain("qijiaoshan", policy_mode="neural", policy_net=net)
        brain2.update_hud(round_no=25, gold=85, level=8, exp_cur=10, exp_max=66, hp=18, alive_players=4)
        act = brain2.decide_economy_action()
        self.assertIn(act, ("refresh", "level_up"))

        # 3) blocked_slots (bounced/touched slots) MUST NOT count as deployed population reducing free_pop!
        brain3 = ChessBrain("dajiangshan", policy_mode="neural")
        brain3.update_hud(round_no=21, gold=10, level=8, hp=50)
        occupied = {1, 2, 3, 4, 5, 6}
        for sl in occupied:
            brain3.record_deploy("bakedanuki", sl, star=2)
        hand = [HandCard("shikigami", "ibaraki_douji", "茨木童子", (300, 630), (270, 560, 60, 110), 0.95, star=1)]
        deploys = brain3.plan_deployments(hand, occupied_slots=occupied, blocked_slots={7, 8, 9, 10})
        self.assertEqual(len(deploys), 1)
        self.assertNotIn(deploys[0][1], {7, 8, 9, 10})

    def test_v44_qijiaoshan_lv6_chases_two_3stars(self) -> None:
        import dataclasses
        from chess_pro.policy_model import ChessProPolicyValueNet

        # Explicit reroll6 mode still holds Lv6 & chases 3x 3* before unlocking Lv7!
        net = ChessProPolicyValueNet()
        net.loaded = True
        net.predict_economy_probs = lambda _feat: {"stop": 0.05, "level_up": 0.90, "refresh": 0.05}  # type: ignore[method-assign]
        brain = ChessBrain("qijiaoshan", policy_mode="hybrid", policy_net=net)
        brain.playbook = dataclasses.replace(brain.playbook, archetype="reroll6", target_roll_level=6)
        brain.update_hud(round_no=15, gold=62, level=6, exp_cur=0, exp_max=28, hp=60)
        brain.record_deploy("kaoru", 2, star=3)
        brain.record_deploy("hotarugusa", 4, star=2)
        self.assertEqual(brain.target_level_for_round(), 6)
        self.assertEqual(brain.decide_economy_action(), "refresh")

        brain.record_deploy("hotarugusa", 4, star=3)
        self.assertEqual(brain.target_level_for_round(), 6)
        self.assertEqual(brain.decide_economy_action(), "refresh")
        brain.record_deploy("yamakaze", 10, star=3)
        self.assertEqual(brain.target_level_for_round(), 7)
        self.assertEqual(brain.decide_economy_action(), "level_up")

    def test_v45_two_equip_slot_limit_on_all_slots(self) -> None:
        brain = ChessBrain("huyao", policy_mode="hybrid")
        brain.update_hud(round_no=19, gold=20, level=8, hp=55)
        brain.record_deploy("kuda_gitsune", 5, star=2)

        # 1) Untracked slot 11 (only in observed_stars) STRICTLY caps at 2 total equips (souls + emblems)!
        obs = {5: 2, 11: 2}
        brain.record_soul_equipped(11, "kuanggu", is_emblem=False)
        brain.record_soul_equipped(11, "狐妖纹章", is_emblem=True)
        extra_emblem = HandCard("emblem", "狐妖纹章", "狐妖纹章", (400, 630), (370, 560, 60, 110), 0.95)
        extra_soul = HandCard("soul", "poshi", "破势", (480, 630), (450, 560, 60, 110), 0.95)
        equips = brain.plan_soul_equips([extra_emblem, extra_soul], observed_stars=obs)
        # Slot 11 MUST NOT receive a 3rd item (emblem goes to tracked/open slot or neither touches 11)!
        self.assertTrue(all(sl != 11 for _, sl in equips))

        # 2) mark_slot_equips_full locks a slot at 2/2 until a DIFFERENT unit deploys there!
        brain.mark_slot_equips_full(5)
        self.assertEqual(brain.plan_soul_equips([extra_soul], observed_stars={5: 2}), [])
        # Re-deploying SAME unit preserves full slots
        brain.record_deploy("kuda_gitsune", 5, star=3)
        self.assertEqual(brain.plan_soul_equips([extra_soul], observed_stars={5: 3}), [])
        # Deploying a DIFFERENT unit onto slot 5 resets to fresh 0/2 slots
        brain.record_deploy("youko", 5, star=1)
        equips2 = brain.plan_soul_equips([extra_soul], observed_stars={5: 1})
        self.assertEqual(len(equips2), 1)
        self.assertEqual(equips2[0][1], 5)

    def test_v46_postmortem_and_championship_fixes(self) -> None:
        import tempfile
        from pathlib import Path
        from chess_pro.policy_model import ChessProPolicyValueNet
        from chess_pro.postmortem import analyze_match_postmortem, record_postmortem

        # 1) _pick_protect_slot MUST honor excluded & skip 白藏主 himself, falling back to another carry!
        b1 = ChessBrain("huyao", policy_mode="rule")
        b1.update_hud(round_no=23, gold=10, level=8, hp=36)
        b1.record_deploy("yume_san_byakuzou", 10, star=2)  # Sitting on hakuzosu_protect_pos=10!
        b1.record_deploy("kuzu_no_ha", 8, star=2)
        prot = HandCard("protect", "hakuzosu_protect", "守护之印", (220, 630), (190, 560, 60, 110), 0.95)
        eq1 = b1.plan_soul_equips([prot], observed_stars={10: 2, 8: 2, 6: 2})
        self.assertEqual(len(eq1), 1)
        self.assertEqual(eq1[0][1], 8)  # Skipped 白藏主 on 10, picked 2* 葛叶 on 8!
        b1.mark_slot_protect_ineligible(8)
        eq2 = b1.plan_soul_equips([prot], observed_stars={10: 2, 8: 2, 6: 2})
        self.assertEqual(len(eq2), 1)
        self.assertEqual(eq2[0][1], 6)  # Fell back to untracked backline slot 6!

        # 2) Persistent emblem ineligibility avoids repeating the same bounced slots across rounds!
        b2 = ChessBrain("huyao", policy_mode="rule")
        b2.update_hud(round_no=19, gold=20, level=8, hp=50)
        b2.record_deploy("aoandon", 2, star=1)
        b2.record_deploy("youtou_hime", 12, star=1)
        emb = HandCard("emblem", "狐妖纹章", "狐妖纹章", (300, 630), (270, 560, 60, 110), 0.95)
        b2.mark_slot_emblem_ineligible(2, "狐妖纹章")
        eq_emb = b2.plan_soul_equips([emb], observed_stars={2: 1, 12: 1})
        self.assertEqual(len(eq_emb), 1)
        self.assertEqual(eq_emb[0][1], 12)
        # Replacing unit on slot 2 resets emblem ineligibility cleanly
        b2.record_deploy("shouzu", 2, star=2)
        eq_emb2 = b2.plan_soul_equips([emb], observed_stars={2: 2})
        self.assertEqual(eq_emb2[0][1], 2)

        # 3) Bench hard cap is 8 slots & plan_bench_sells protects 5-cost pairs (2x 言灵)
        b3 = ChessBrain("mingfu", policy_mode="rule")
        b3.update_hud(round_no=23, gold=30, level=8, hp=25)
        shop_card = ShopCard(1, "kuro_mujou", "鬼使黑", 4, (1150, 150), False, "tmpl")
        self.assertEqual(b3.pick_shop_buys([shop_card], hand_size=8), [])  # Non-merging blocked at 8!
        b3.record_buy("kuro_mujou")
        b3.record_buy("kuro_mujou")
        self.assertEqual(len(b3.pick_shop_buys([shop_card], hand_size=8)), 1)  # Merging 2->3 allowed!
        # Protect 2x 言灵 (5-cost pair) during 8-slot bench cleanup while selling 1* non-chase filler
        b3.record_deploy("kotodama", 10, star=1)
        b3.record_deploy("shiro_mujou", 4, star=2)
        hand8 = [
            HandCard("shikigami", "kotodama", "言灵", (200, 630), (170, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "shiro_mujou", "鬼使白", (280, 630), (250, 560, 60, 110), 0.95, star=1),
            *[HandCard("soul", "poshi", "破势", (360 + i * 70, 630), (330 + i * 70, 560, 60, 110), 0.95) for i in range(6)],
        ]
        b3.sync_hand(hand8)
        sells = b3.plan_bench_sells(hand8, urgent=True)
        self.assertIn("shiro_mujou", [c.name for c in sells])
        self.assertNotIn("kotodama", [c.name for c in sells])

        # 4) Completing 5/6 -> 6/6 primary bond swaps out 1* non-primary 4-cost support (aoandon)!
        b4 = ChessBrain("huyao", policy_mode="rule")
        b4.update_hud(round_no=22, gold=10, level=6, hp=35)
        for sl, rom in [(1, "miketsu"), (3, "yume_san_byakuzou"), (4, "youko"), (5, "kuda_gitsune"), (6, "hon_shin_sanbi_kitsune"), (2, "aoandon")]:
            b4.record_deploy(rom, sl, star=1)
        waiting_6th = [HandCard("shikigami", "kuzu_no_ha", "葛叶", (300, 630), (270, 560, 60, 110), 0.95, star=1)]
        swap = b4.plan_worker_swap(waiting_6th, observed_stars={1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1})
        self.assertIsNotNone(swap)
        self.assertEqual(swap[0], 2)  # Swaps out 1* aoandon to complete 6/6 狐妖!
        self.assertEqual(swap[1].name, "kuzu_no_ha")

        # 5) Late-game R20 hp=43 Lv7 drops reserve to 30g & hybrid never vetoes R21+ stop!
        net = ChessProPolicyValueNet()
        net.predict_economy_probs = lambda _feat: {"stop": 0.95, "level_up": 0.03, "refresh": 0.02}  # type: ignore[method-assign]
        b5 = ChessBrain("mingfu", policy_mode="hybrid", policy_net=net)
        b5.update_hud(round_no=20, gold=57, level=7, exp_cur=32, exp_max=48, hp=43)
        self.assertEqual(b5.gold_reserve(), 30)
        self.assertEqual(b5.decide_economy_action(), "level_up")

        # 6) Automatic post-mortem flags non-#1 issues and skips #1 matches
        fake_rec = {
            "game_id": "test_pm_01",
            "lineup": "huyao",
            "display_name": "狐妖",
            "rank": 3,
            "max_round": 25,
            "final_level": 8,
            "final_gold": 28,
            "final_hp": 14,
            "board_summary": {"n_units": 6, "n_2star": 2, "n_3star": 0, "primary_bond_count": 5, "bonds": {"狐妖": 5}},
            "stats": {},
        }
        fake_evs = [
            {"game_id": "test_pm_01", "event": "equip_bounced", "round": 23, "kind": "protect", "item": "hakuzosu_protect", "slot": 10},
            {"game_id": "test_pm_01", "event": "equip_bounced", "round": 24, "kind": "protect", "item": "hakuzosu_protect", "slot": 10},
            {"game_id": "test_pm_01", "event": "shop_bench_full_break", "round": 25},
        ]
        pm = analyze_match_postmortem(fake_rec, fake_evs)
        codes = {f["code"] for f in pm["findings"]}
        self.assertIn("PRIMARY_SYNERGY_SHORTFALL", codes)
        self.assertIn("PROTECT_BOUNCE_LOOP", codes)
        self.assertIn("BENCH_FULL_BLOCKED_SHOP", codes)
        self.assertIn("DIED_WITH_UNSPENT_GOLD", codes)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            self.assertIsNone(record_postmortem({**fake_rec, "rank": 1}, fake_evs, postmortem_log=tdp / "pm.jsonl", report_md=tdp / "pm.md"))
            out_pm = record_postmortem(fake_rec, fake_evs, postmortem_log=tdp / "pm.jsonl", report_md=tdp / "pm.md")
            self.assertIsNotNone(out_pm)
            self.assertTrue((tdp / "pm.jsonl").is_file())
            self.assertTrue((tdp / "pm.md").is_file())

    def test_v47_ensure_shop_state_waits_without_double_tapping(self) -> None:
        import numpy as np
        from chess_pro.runner import LiveChessRunner

        class _FakeDev:
            def __init__(self) -> None:
                self.taps: list[tuple[int, int]] = []
            def screenshot(self) -> np.ndarray:
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x: int, y: int, after_s: float = 0.0) -> None:
                self.taps.append((x, y))

        class _FakeVis:
            def __init__(self) -> None:
                self.calls = 0
            def is_wanted_invite_open(self, _rgb: np.ndarray) -> bool:
                return False
            def is_specifics_open(self, _rgb: np.ndarray) -> bool:
                return False
            def is_game_over(self, _rgb: np.ndarray) -> bool:
                return False
            def is_grigri_visible(self, _rgb: np.ndarray) -> bool:
                return False
            def is_shop_open(self, _rgb: np.ndarray) -> bool:
                self.calls += 1
                # Call 1: closed before tap; Call 2: still animating after tap; Call 3: finished opening!
                return self.calls >= 3

        dev = _FakeDev()
        vis = _FakeVis()
        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner.device = dev
        runner.vision = vis
        runner._handle_wanted_invite = lambda rgb: (False, rgb)  # type: ignore[method-assign]
        ok = runner.ensure_shop_state(want_open=True, max_tries=3)
        self.assertTrue(ok)
        self.assertEqual(len(dev.taps), 1)

    def test_v48_hyakki_unlock_detects_non_last_place_turn(self) -> None:
        import numpy as np
        from chess_pro.vision import ChessVision

        vis = ChessVision()
        # Synthetic Hyakki frame: player is rank 2 (row index 1 -> y=139), gold sidebar highlight, NO padlock,
        # and the 1.5s "轮到你" popup has already faded -> scan_hyakki MUST still return our_turn=True!
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        y_row1 = 54 + 85 * 1
        rgb[y_row1 - 10 : y_row1 + 10, 1110:1215] = (210, 185, 100)  # Gold highlight on rank 2!
        vis.ocr_boxes = lambda _img, roi, min_score=0.5: (  # type: ignore[method-assign]
            [] if roi == (420, 180, 440, 180) else [("破势", 0.95, (400, 260, 460, 290))]
        )
        our_turn, loot = vis.scan_hyakki(rgb)
        self.assertTrue(our_turn)
        self.assertEqual(len(loot), 1)
        self.assertEqual(loot[0]["name"], "poshi")

    def test_v49_s4_meta_t0_builds_and_auto_opening(self) -> None:
        from chess_pro.catalog import GRIGRI_BASE_VALUE, PLAYBOOKS, choose_opening_playbook

        # 1) Bilibili/Dashen S4 T0 grigri hierarchy: 返金·贰 / 捷径·贰 / 以伞为剑 top-tier!
        self.assertGreaterEqual(GRIGRI_BASE_VALUE["返金符咒·贰"], 80.0)
        self.assertGreaterEqual(GRIGRI_BASE_VALUE["捷径·贰"], 75.0)
        self.assertGreaterEqual(GRIGRI_BASE_VALUE["以伞为剑"], 75.0)
        self.assertGreaterEqual(GRIGRI_BASE_VALUE["捷径"], 60.0)
        self.assertGreaterEqual(GRIGRI_BASE_VALUE["赏金"], 50.0)

        # 2) Auto-opening aligns with real dealt cards (e.g. 白童子+黑童子 -> mingfu) & excludes won lineups!
        pb1 = choose_opening_playbook(["shiro_douji", "kuro_douji"], ["hangan"], exclude_lineups={"arakawa"})
        self.assertEqual(pb1.key, "mingfu")
        pb2 = choose_opening_playbook(["zashiki_Warashi", "kingyohime"], ["kappa"], exclude_lineups={"arakawa"})
        self.assertNotEqual(pb2.key, "arakawa")

        # 3) Fast8 comp at Lv7 R17 with 58g & HP=27 MUST spike Lv8 instead of burning 58g rolling at Lv7!
        brain = ChessBrain("mingfu", policy_mode="rule")
        brain.update_hud(round_no=17, gold=58, level=7, exp_cur=4, exp_max=40, hp=27)
        self.assertEqual(brain.decide_economy_action(), "level_up")

        # 4) S4 liudao (9阶鬼火言灵) & liuhuo (9阶荒平) BiS souls: 言灵/平将门 prefer 狂骨+阴摩罗
        self.assertEqual(PLAYBOOKS["liudao"].unit_map["kotodama"].preferred_souls[:2], ("kuanggu", "yinmoluo"))
        self.assertEqual(PLAYBOOKS["liuhuo"].unit_map["taira_no_masakado"].preferred_souls[:2], ("kuanggu", "yinmoluo"))
        self.assertIn("gashadokuro", PLAYBOOKS["liuhuo"].unit_map)  # 2常世 pair!
        self.assertIn("kujira", PLAYBOOKS["pinganjing"].unit_map)  # 久姑伞剑!
        self.assertIn("kotodama", PLAYBOOKS["pinganjing"].unit_map)

    def test_v50_emblem_ocr_lv8_stabilize_2star_keep_and_hanyi(self) -> None:
        from chess_pro.catalog import (
            PLAYBOOKS,
            UNIT_BY_ROMAJI,
            extract_bond_from_badge,
            score_grigri,
            should_refresh_grigri,
        )
        from chess_pro.policy_model import ChessProPolicyValueNet

        # 1) Canonical emblem bond extraction handles OCR bleed, 甲胃->甲胄, missing dot
        self.assertEqual(extract_bond_from_badge("七角山纹章护佑"), "七角山")
        self.assertEqual(extract_bond_from_badge("甲胃纹章"), "甲胄")
        self.assertEqual(extract_bond_from_badge("回响纹章贰"), "回响")
        self.assertEqual(extract_bond_from_badge("大江山纹章·贰"), "大江山")

        # 2) Bilibili BV18B826ZEoM / BV1Kq4d6zEfy grigri tier list + 参->叁 normalization
        pb_hs = PLAYBOOKS["hanshuang"]
        self.assertGreater(score_grigri("返金符咒·贰", "gold", pb_hs, 11), score_grigri("狂野符咒·叁", "gold", pb_hs, 11) + 40.0)
        self.assertTrue(should_refresh_grigri(score_grigri("狂野符咒·叁", "gold", pb_hs, 11), "gold", 11))
        self.assertTrue(should_refresh_grigri(score_grigri("吾常足矣·贰", "silver", pb_hs, 11), "silver", 11))
        self.assertGreaterEqual(score_grigri("鬼神助力·贰", "silver", pb_hs, 5), 65.0)
        self.assertEqual(
            score_grigri("经验御守·参", "gold", pb_hs, 5),
            score_grigri("经验御守·叁", "gold", pb_hs, 5),
        )
        self.assertGreater(score_grigri("经验御守·参", "gold", pb_hs, 5), 45.0)

        # 3) Live-verified S4 unit fixes & S4 6寒霜+4鬼火 core roster
        self.assertEqual(UNIT_BY_ROMAJI["yamakaze"].cost, 2)
        self.assertIn("追击", UNIT_BY_ROMAJI["hakurou"].bonds)
        self.assertIn("分裂", UNIT_BY_ROMAJI["komatsumaru"].bonds)
        for rom in ("aoandon", "yume_san_byakuzou", "kotodama", "zenhyou_setsunajo", "yuki_gozen"):
            self.assertIn(rom, pb_hs.unit_map)

        # 4) fast8 at Lv8 R20 G=46 HP=46 unstabilized MUST drop reserve to 30 and roll (not die holding 46g!)
        b_lv8 = ChessBrain("dajiangshan", policy_mode="rule")
        b_lv8.update_hud(round_no=20, gold=46, level=8, exp_cur=0, exp_max=56, hp=46, alive_players=6)
        self.assertEqual(b_lv8.gold_reserve(), 30)
        self.assertEqual(b_lv8.decide_economy_action(), "refresh")

        # 5) Hybrid mode NEVER lets neural 'stop' override slow-rolling excess zero-interest gold (60g > 50g)!
        import dataclasses
        net = ChessProPolicyValueNet()
        net.loaded = True
        net.predict_economy_probs = lambda _f: {"stop": 0.95, "level_up": 0.03, "refresh": 0.02}  # type: ignore[method-assign]
        b_rr6 = ChessBrain("qijiaoshan", policy_mode="hybrid", policy_net=net)
        b_rr6.playbook = dataclasses.replace(b_rr6.playbook, archetype="reroll6", target_roll_level=6)
        b_rr6.update_hud(round_no=14, gold=60, level=6, exp_cur=4, exp_max=36, hp=56, alive_players=7)
        self.assertEqual(b_rr6.decide_economy_action(), "refresh")

        # 6) plan_bench_sells NEVER sells 2* early/mid workers (e.g. 2* 古笼火 / 2* 觉) at R07 when bench < 8!
        b_mid = ChessBrain("haiguo", policy_mode="rule")
        b_mid.update_hud(round_no=7, gold=35, level=4, hp=82)
        for sl, rom in ((1, "bakekujira"), (3, "kuro_douji"), (5, "umi_no_Chou"), (7, "kanihime")):
            b_mid.record_deploy(rom, sl, star=1)
        hand_mid = [
            HandCard("shikigami", "korouka", "古笼火", (300, 620), (270, 560, 60, 110), 0.95, star=2),
            HandCard("shikigami", "hangan", "判官", (400, 620), (370, 560, 60, 110), 0.95, star=1),
        ]
        sells = b_mid.plan_bench_sells(hand_mid, urgent=False)
        self.assertEqual([c.name for c in sells], ["hangan"])

        # 7) Holding primary emblem with all-primary board prioritizes deploying a non-primary emblem holder!
        b_emb = ChessBrain("qijiaoshan", policy_mode="rule")
        b_emb.update_hud(round_no=14, gold=40, level=6, hp=60)
        for idx, rom in enumerate(("ichimoku_ren", "hakurou", "kaoru", "hotarugusa", "yamakaze"), start=1):
            b_emb.record_deploy(rom, idx, star=2)
        hand_emb = [
            HandCard("emblem", "七角山纹章", "七角山纹章", (220, 620), (190, 560, 60, 110), 0.95),
            HandCard("shikigami", "kujaku_myoo", "孔雀明王", (320, 620), (290, 560, 60, 110), 0.95, star=1),
        ]
        deploys = b_emb.plan_deployments(hand_emb, set(b_emb.board.keys()))
        self.assertEqual(len(deploys), 1)
        self.assertEqual(deploys[0][0].name, "kujaku_myoo")

    def test_v51_damage_popup_hp_guard_and_grigri_flip_wait(self) -> None:
        import numpy as np
        from chess_pro.vision import ChessVision

        vis = ChessVision()
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Row 7 (y_top=44+62*7=478): name at rel_y=12 -> y=490, damage popup "-15" at rel_y=36 -> y=514!
        vis.ocr_boxes = lambda _img, _roi, min_score=0.45: [  # type: ignore[method-assign]
            ("tomoe小号", 0.99, (1100, 482, 1200, 498)),
            ("-15", 0.99, (1160, 506, 1210, 522)),
            ("对手A", 0.99, (1100, 52, 1200, 68)),
            ("93", 0.99, (1160, 76, 1210, 92)),
        ]
        own_hp, alive, rank = vis.read_sidebar_hp(rgb)
        self.assertIsNone(own_hp)  # MUST NOT misread "-15" loss popup as own_hp=15!
        self.assertEqual(rank, 8)

    def test_v52_no_premature_3star_sell_and_no_downpop_sell(self) -> None:
        # 1) record_buy hitting 9 copies WITHOUT visual 3* confirmation MUST NOT sell our own 3* chase!
        brain = ChessBrain("qijiaoshan", policy_mode="rule")
        brain.update_hud(round_no=19, gold=20, level=7, hp=40)
        brain.record_deploy("kaoru", 2, star=2)
        for _ in range(9):
            brain.record_buy("kaoru")
        self.assertLess(brain.star_by_unit.get("kaoru", 0), 3)
        hand = [HandCard("shikigami", "kaoru", "薰", (300, 620), (270, 560, 60, 110), 0.95, star=1)]
        self.assertEqual(brain.plan_bench_sells(hand, urgent=False), [])
        # Still wants to buy 9th copy until visually confirmed 3*!
        self.assertGreater(brain.score_shop_card(ShopCard(5, "kaoru", "薰", 1, (430, 150))), 0.0)
        # Once 3* IS visually confirmed on board -> immediately stops buying & sells extras!
        brain.sync_board_stars({2: 3})
        self.assertLess(brain.score_shop_card(ShopCard(5, "kaoru", "薰", 1, (430, 150))), 0.0)
        self.assertEqual(len(brain.plan_bench_sells(hand, urgent=False)), 1)

        # 2) At R07 Lv3 with only 3 units on board + 2 bench workers (5 distinct total),
        #    MUST keep bench workers so leveling to Lv5 at R10 never fights 3v5!
        b2 = ChessBrain("qijiaoshan", policy_mode="rule")
        b2.update_hud(round_no=7, gold=35, level=3, hp=85)
        b2.record_deploy("hakurou", 6, star=2)
        b2.record_deploy("kaoru", 2, star=2)
        b2.record_deploy("kappa", 12, star=2)
        bench = [
            HandCard("shikigami", "korouka", "古笼火", (300, 620), (270, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "yamawaro", "山童", (400, 620), (370, 560, 60, 110), 0.95, star=1),
        ]
        self.assertEqual(b2.plan_bench_sells(bench, urgent=False), [])

    def test_v53_reroll_3chase_and_5cost_opening_bond(self) -> None:
        # 1) reroll6 (qijiaoshan) with 2 active chases and 65g MUST still buy 2-cost hotarugusa at 3 copies!
        b = ChessBrain("qijiaoshan", policy_mode="rule")
        b.update_hud(round_no=16, gold=65, level=6, hp=55)
        for rom, cnt in (("hakurou", 6), ("ichimoku_ren", 5), ("hotarugusa", 3)):
            for _ in range(cnt):
                b.record_buy(rom)
        sc_hot = ShopCard(3, "hotarugusa", "萤草", 2, (700, 150))
        self.assertGreater(b.score_shop_card(sc_hot), 0.0)

        # 2) Free 5-cost opening (香行域 大岳丸 -> 海国少主) selects haiguo or hanshuang cleanly!
        pb = choose_opening_playbook(["ootakemaru"], ["ubume", "kuda_gitsune"], exclude_lineups={"arakawa"})
        self.assertIn(pb.key, ("haiguo", "hanshuang"))

    def test_v56_fast8_lv9_spike_and_6bond_untracked_protection(self) -> None:
        # 1) Healthy fast8 (liuhuo) at R17 Lv7 HP=86 G=49 exp=24/40 (gold_to_level=16 -> leaves 33>=20) MUST push Lv8!
        b = ChessBrain("liuhuo", policy_mode="rule")
        b.update_hud(round_no=17, gold=49, level=7, exp_cur=24, exp_max=40, hp=86)
        self.assertEqual(b.decide_economy_action(), "level_up")

        # 2) Stabilized healthy Lv8 at R21 HP=58 G=47 with 6 流火 + 4x2* MUST push Lv9!
        b.update_hud(round_no=21, gold=47, level=8, exp_cur=20, exp_max=66, hp=58)
        b.update_observed_bonds({"流火": 6, "常世": 2})
        b.sync_board_stars({1: 2, 3: 2, 4: 2, 6: 2, 8: 1, 10: 1, 12: 1, 5: 1})
        self.assertEqual(b.decide_economy_action(), "level_up")

        # 3) With active 6/6 gold primary bond, NEVER blind-replace an untracked slot with a non-primary 1* unit!
        hand = [HandCard("shikigami", "jinkougyou", "寻香行", (300, 620), (270, 560, 60, 110), 0.95, star=1)]
        self.assertIsNone(b.plan_worker_swap(hand, observed_stars={1: 1, 3: 2, 4: 2}))

    def test_v57_merge_glow_duplicate_swap_and_byakuzou_bonds(self) -> None:
        # 1) Live-verified yume_san_byakuzou (梦山白藏主) has S4 bonds ("狐妖", "鬼火", "遗念")!
        self.assertIn("遗念", UNIT_BY_ROMAJI["yume_san_byakuzou"].bonds)

        # 2) is_merge_glow=True buys glowing 4-cost instant 2* merge even with stale ledger==3 AND 8/8 full bench!
        b = ChessBrain("liuhuo", policy_mode="rule")
        b.update_hud(round_no=25, gold=31, level=8, hp=55)
        b.owned_copies_ledger["yume_san_byakuzou"] = 3
        glow_card = ShopCard(3, "yume_san_byakuzou", "梦山白藏主", 4, (800, 150), is_merge_glow=True)
        self.assertGreaterEqual(b.score_shop_card(glow_card, hand_size=8), 180.0)
        buys = b.pick_shop_buys([glow_card], hand_size=8)
        self.assertEqual(len(buys), 1)

        # 3) Duplicate auto-deployed board unit tracked with allow_duplicate=True is swapped out at Tier 0!
        b2 = ChessBrain("liuhuo", policy_mode="rule")
        b2.update_hud(round_no=20, gold=30, level=8, hp=60)
        b2.record_deploy("gashadokuro", 5, star=2)
        b2.record_deploy("gashadokuro", 7, star=1, allow_duplicate=True)
        b2.record_deploy("omoikane", 4, star=2)
        hand2 = [HandCard("shikigami", "tenka_mei_suzu_hime", "铃彦姬", (300, 620), (270, 560, 60, 110), 0.95, star=1)]
        swap = b2.plan_worker_swap(hand2)
        self.assertIsNotNone(swap)
        old_slot, new_card, should_sell = swap
        self.assertEqual(old_slot, 7)
        self.assertEqual(new_card.name, "tenka_mei_suzu_hime")
        self.assertFalse(should_sell)

        # 4) Row-match tie-breaker: backline DPS prefers even slot & front tank prefers odd slot!
        b3 = ChessBrain("mingfu", policy_mode="rule")
        b3.update_hud(round_no=12, gold=30, level=6, hp=80)
        b3.record_deploy("kappa", 3, is_worker=True, star=1)  # odd (front row)
        b3.record_deploy("yamawaro", 4, is_worker=True, star=1)  # even (back row)
        dps_hand = [HandCard("shikigami", "kuro_mujou", "鬼使黑", (300, 620), (270, 560, 60, 110), 0.95, star=1)]
        swap_dps = b3.plan_worker_swap(dps_hand)
        self.assertIsNotNone(swap_dps)
        self.assertEqual(swap_dps[0], 4)  # backline DPS picks even slot 4!
        tank_hand = [HandCard("shikigami", "shiro_douji", "白童子", (300, 620), (270, 560, 60, 110), 0.95, star=1)]
        swap_tank = b3.plan_worker_swap(tank_hand)
        self.assertIsNotNone(swap_tank)
        self.assertEqual(swap_tank[0], 3)  # frontline tank picks odd slot 3!

        # 5) 4-cost core lineup unit (kumon_fuken_gaku) not yet 2* is protected on 8-card bench cleanup!
        b4 = ChessBrain("liuhuo", policy_mode="rule")
        b4.update_hud(round_no=20, gold=25, level=8, hp=55)
        bench8 = [HandCard("shikigami", "kumon_fuken_gaku", "云间不见岳", (250, 620), (220, 560, 60, 110), 0.95, star=1)] + [
            HandCard("soul", "zhennv", "针女", (350 + i * 60, 620), (320 + i * 60, 560, 60, 110), 0.95)
            for i in range(7)
        ]
        self.assertEqual(b4.plan_bench_sells(bench8, urgent=True), [])

        # 6) Grigri dot/stem-tolerant lookup & interest-sell down-population guard!
        pb_hs = PLAYBOOKS["hanshuang"]
        self.assertGreaterEqual(score_grigri("金运大吉", "gold", pb_hs, round_no=5), 95.0)
        self.assertGreaterEqual(score_grigri("轮入之道", "gold", pb_hs, round_no=11), 70.0)
        self.assertGreaterEqual(score_grigri("鬼神助力", "silver", pb_hs, round_no=11), 55.0)
        b5 = ChessBrain("hanshuang", policy_mode="rule")
        b5.update_hud(round_no=10, gold=49, level=5, hp=75)
        for idx, rom in enumerate(("yuki_onna", "kaku", "yamawaro", "hakurou"), 1):
            b5.record_deploy(rom, idx, star=1)
        bench_5th = [HandCard("shikigami", "kappa", "河童", (300, 620), (270, 560, 60, 110), 0.95, star=1)]
        self.assertEqual(b5.plan_interest_sells(bench_5th), [])

        # 6b) exp_max -> level bijection prevents '八阶'->'九阶' OCR jump at R19!
        b6 = ChessBrain("hanshuang", policy_mode="rule")
        b6.update_hud(round_no=17, gold=42, level=7, exp_cur=24, exp_max=48, hp=64)
        b6.update_hud(round_no=19, gold=19, level=9, exp_cur=4, exp_max=66, hp=52)
        self.assertEqual(b6.level, 8)
        b6.update_hud(round_no=19, gold=19, level=9, hp=52)  # without exp_max: +1 allowed -> 9 only if real
        b7 = ChessBrain("hanshuang", policy_mode="rule")
        b7.update_hud(round_no=17, gold=42, level=7, hp=64)
        b7.update_hud(round_no=19, gold=19, level=9, hp=52)  # +2 jump from Lv7->Lv9 without exp_max MUST be rejected!
        self.assertEqual(b7.level, 7)

        # 7) Real live-screenshot pixel calibration check for _slot_has_merge_glow (if shots present)!
        shots_dir = Path(__file__).resolve().parents[1] / "data" / "chess_pro" / "shots"
        v = ChessVision()
        cases = [
            ("20261203_080537_auto_86e900_r25.png", {3}),
            ("20261203_014248_auto_508f87_r15.png", {4}),
            ("20261203_084439_auto_dff753_r20.png", set()),
        ]
        for fname, expected_glow in cases:
            p = shots_dir / fname
            if p.is_file():
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                got = {sl for sl in (5, 4, 3, 2, 1) if v._slot_has_merge_glow(rgb, sl)}
                self.assertEqual(got, expected_glow, f"merge glow mismatch on {fname}")

    def test_v58_hero_augment_guard_early_pairs_and_complete_6bonds(self) -> None:
        # 1) Hero augments ONLY score high in their matching lineup; off-comp -> 18.0 (refresh!)
        self.assertLessEqual(score_grigri("以伞为剑", "gold", PLAYBOOKS["hanshuang"], round_no=16), 20.0)
        self.assertGreaterEqual(score_grigri("以伞为剑", "gold", PLAYBOOKS["pinganjing"], round_no=16), 80.0)
        self.assertLessEqual(score_grigri("弹射炸弹", "silver", PLAYBOOKS["hanshuang"], round_no=17), 20.0)
        self.assertGreaterEqual(score_grigri("弹射炸弹", "silver", PLAYBOOKS["qijiaoshan"], round_no=17), 60.0)

        # 2) Complete 6-piece primary bond coverage for liuhuo & 4-鬼火 coverage for hanshuang!
        self.assertIn("yume_san_byakuzou", PLAYBOOKS["hanshuang"].unit_map)
        self.assertIn("kumon_fuken_gaku", PLAYBOOKS["liuhuo"].unit_map)
        self.assertEqual(PLAYBOOKS["haiguo"].archetype, "fast8")

        # 3) Early 2-copy pairs (R1-R12) are protected from bench cleanup & buy 3rd copy for instant 2*!
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=7, gold=35, level=3, hp=85)
        b.record_buy("yamawaro")
        b.record_buy("yamawaro")
        pair_hand = [
            HandCard("shikigami", "yamawaro", "山童", (250, 620), (220, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "yamawaro", "山童", (350, 620), (320, 560, 60, 110), 0.95, star=1),
        ]
        b.sync_hand(pair_hand)
        self.assertEqual(b.plan_bench_sells(pair_hand, urgent=False), [])
        self.assertGreaterEqual(b.score_shop_card(ShopCard(3, "yamawaro", "山童", 1, (700, 150))), 130.0)

    def test_v59_protect_guard_emblem_first_tempo_and_grigri_traps(self) -> None:
        from chess_pro.simulator import EXP_TO_NEXT

        # 1) 守护之印 MUST NOT attempt equipping when 梦山白藏主 is NOT on board (kills 96.8% bounce loop!)
        b = ChessBrain("haiguo", policy_mode="rule")
        b.update_hud(round_no=20, gold=20, level=8, hp=50)
        b.record_deploy("ootakemaru", 6, star=2)
        b.record_deploy("suzuka_gozen", 8, star=2)
        prot = HandCard("protect", "hakuzosu_protect", "守护之印", (220, 630), (190, 560, 60, 110), 0.95)
        self.assertEqual(b.plan_soul_equips([prot], observed_stars={6: 2, 8: 2}), [])
        # Once 梦山白藏主 IS deployed on board -> equips cleanly onto carry, and stops after protect_equipped_once!
        b.record_deploy("yume_san_byakuzou", 3, star=1)
        eq = b.plan_soul_equips([prot], observed_stars={3: 1, 6: 2, 8: 2})
        self.assertEqual(len(eq), 1)
        self.assertIn(eq[0][1], (6, 8))
        b.protect_equipped_once = True
        self.assertEqual(b.plan_soul_equips([prot], observed_stars={3: 1, 6: 2, 8: 2}), [])

        # 2) Emblems MUST be planned BEFORE souls so souls never fill up the only non-primary emblem holder!
        b2 = ChessBrain("huyao", policy_mode="rule")
        b2.update_hud(round_no=17, gold=30, level=8, hp=55)
        b2.record_deploy("yamawaro", 1, star=2)  # ONLY non-狐妖 unit on board, has 1/2 soul
        b2.record_soul_equipped(1, "dizangxiang", is_emblem=False)
        b2.record_deploy("hon_shin_sanbi_kitsune", 6, star=2)
        hand_mix = [
            HandCard("soul", "beifu", "被服", (300, 630), (270, 560, 60, 110), 0.95),
            HandCard("emblem", "狐妖纹章", "狐妖纹章", (400, 630), (370, 560, 60, 110), 0.95),
        ]
        eq2 = b2.plan_soul_equips(hand_mix, observed_stars={1: 2, 6: 2})
        self.assertEqual(eq2[0][0].kind, "emblem")
        self.assertEqual(eq2[0][1], 1)

        # 3) Gold-wiping grigri traps (吞金鬼咒/奉纳符/利金符咒) score <= 10 so we ALWAYS refresh/avoid them!
        for trap in ("吞金鬼咒·贰", "吞金鬼咒", "奉纳符·贰", "利金符咒·贰"):
            self.assertLessEqual(score_grigri(trap, "silver", PLAYBOOKS["qijiaoshan"], round_no=11), 10.0)

        # 4) Strict 50g interest line on healthy R10-R16, exact Lv8 spike at R17+ / low HP, & Lv8 R17 stabilization!
        b3 = ChessBrain("huyao", policy_mode="rule")
        b3.update_hud(round_no=10, gold=50, level=4, exp_cur=16, exp_max=18, hp=75)
        self.assertEqual(b3.level_up_floor(1), 50)
        self.assertEqual(b3.decide_economy_action(), "stop")  # Hold 50g max interest (no 50->46 dip!)
        b3.update_hud(round_no=10, gold=54, level=4, exp_cur=16, exp_max=18, hp=75)
        self.assertEqual(b3.decide_economy_action(), "level_up")  # Excess 54->50g levels cleanly!
        b4 = ChessBrain("huyao", policy_mode="rule")
        b4.update_hud(round_no=16, gold=56, level=7, exp_cur=16, exp_max=48, hp=55)
        self.assertEqual(b4.level_up_floor(8), 50)  # Healthy R16 spends ONLY excess above 50g!
        self.assertEqual(b4.decide_economy_action(), "level_up")
        b4_low = ChessBrain("huyao", policy_mode="rule")
        b4_low.update_hud(round_no=16, gold=56, level=7, exp_cur=16, exp_max=48, hp=38)
        self.assertEqual(b4_low.level_up_floor(8), 20)  # Low HP <=38 R16 still spikes Lv8!
        b5 = ChessBrain("huyao", policy_mode="rule")
        b5.update_hud(round_no=17, gold=42, level=8, exp_cur=0, exp_max=66, hp=50)
        self.assertEqual(b5.gold_reserve(), 30)
        self.assertEqual(b5.decide_economy_action(), "refresh")

        # 5) Shop gold OCR spike guard rejects impossible 16 -> 96 jump inside the same shop round!
        b5.update_hud(round_no=17, gold=16, in_shop=True)
        b5.update_hud(round_no=17, gold=96, in_shop=True)
        self.assertEqual(b5.gold, 16)

        # 6) Simulator EXP_TO_NEXT matches real S4 table!
        self.assertEqual(EXP_TO_NEXT[6], 36)
        self.assertEqual(EXP_TO_NEXT[7], 48)
        self.assertEqual(EXP_TO_NEXT[8], 66)

    def test_v60_bench_deadlock_killer_survival_lv_guard_and_opening(self) -> None:
        from chess_pro.policy_model import ChessProPolicyValueNet

        # 1) 8/8 bench deadlocked by 4 simultaneous 3* chases at R15 MUST trim lagging 3rd/4th chase
        #    while protecting top-2 7-copy chases (薰 & 白狼)!
        b = ChessBrain("qijiaoshan", policy_mode="rule")
        b.update_hud(round_no=15, gold=62, level=6, hp=38)
        b.record_deploy("kaoru", 2, star=2)
        b.record_deploy("hakurou", 6, star=2)
        b.record_deploy("yamakaze", 10, star=2)
        b.record_deploy("hotarugusa", 4, star=2)
        hand8 = [
            HandCard("shikigami", "kaoru", "薰", (200, 630), (170, 560, 60, 110), 0.95, star=2),
            HandCard("shikigami", "kaoru", "薰", (280, 630), (250, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "hakurou", "白狼", (360, 630), (330, 560, 60, 110), 0.95, star=2),
            HandCard("shikigami", "hakurou", "白狼", (440, 630), (410, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "yamakaze", "山风", (520, 630), (490, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "hotarugusa", "萤草", (600, 630), (570, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "komatsumaru", "小松丸", (680, 630), (650, 560, 60, 110), 0.95, star=2),
            HandCard("shikigami", "ichimoku_ren", "一目连", (760, 630), (730, 560, 60, 110), 0.95, star=1),
        ]
        b.sync_hand(hand8)
        sells = b.plan_bench_sells(hand8, urgent=True)
        sell_names = [c.name for c in sells]
        self.assertIn("hotarugusa", sell_names)
        self.assertNotIn("yamakaze", sell_names)
        self.assertNotIn("kaoru", sell_names)
        self.assertNotIn("hakurou", sell_names)

        # 2) Hybrid neural head MUST NOT burn gold into an unreachable level-up at 19 HP (Lv7 0/48 with 31g)!
        net = ChessProPolicyValueNet()
        net.loaded = True
        net.predict_economy_probs = lambda _f: {"stop": 0.02, "level_up": 0.95, "refresh": 0.03}  # type: ignore[method-assign]
        b2 = ChessBrain("qijiaoshan", policy_mode="hybrid", policy_net=net)
        b2.update_hud(round_no=17, gold=31, level=7, exp_cur=0, exp_max=48, hp=19)
        self.assertEqual(b2.decide_economy_action(), "refresh")

        # 3) Single lone kaoru at R1 with kuda_gitsune/yuki_douji MUST NOT force reroll6 qijiaoshan!
        pb = choose_opening_playbook(["kaoru"], ["kuda_gitsune", "kappa", "yuki_douji"], exclude_lineups={"arakawa"})
        self.assertNotEqual(pb.key, "qijiaoshan")
        # Whereas genuine 2+ 七角山 opener (kaoru + hakurou) still picks qijiaoshan!
        pb_q = choose_opening_playbook(["kaoru", "hakurou"], ["yamakaze"], exclude_lineups={"arakawa"})
        self.assertEqual(pb_q.key, "qijiaoshan")

    def test_v61_free_refresh_price_gate_xiuxing_hp_cap_and_survival_exp_guard(self) -> None:
        # 1) read_free_refresh MUST reject boss-arena false-positive '1' when refresh price is '2'
        #    and accept ONLY when refresh price is '0'!
        shots_dir = Path(__file__).resolve().parents[1] / "data" / "chess_pro" / "shots"
        vis = ChessVision()
        p_fake = shots_dir / "20261203_135135_auto_1730ca_r15.png"
        p_real = shots_dir / "20261203_132334_auto_50b379_r15.png"
        if p_fake.is_file():
            rgb_fake = cv2.cvtColor(cv2.imread(str(p_fake), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            self.assertEqual(vis.read_free_refresh(rgb_fake), 0)
        if p_real.is_file():
            rgb_real = cv2.cvtColor(cv2.imread(str(p_real), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            self.assertGreaterEqual(vis.read_free_refresh(rgb_real), 1)

        # 2) 修行·大 (80g cap) MUST drop cap back to 50g (or lower) once HP < 62 so it never bleeds out at 76g!
        b = ChessBrain("qijiaoshan", policy_mode="rule")
        b.record_grigri_picked("修行·大")
        b.update_hud(round_no=13, gold=72, level=5, exp_cur=8, exp_max=24, hp=45)
        self.assertLessEqual(b.gold_reserve(), 50)
        self.assertEqual(b.decide_economy_action(), "level_up")

        # 3) At HP <= 28 with unreachable level-up (Lv7 0/48 with 9g), rule engine MUST NOT dump gold into exp!
        b2 = ChessBrain("qijiaoshan", policy_mode="rule")
        b2.update_hud(round_no=19, gold=9, level=7, exp_cur=0, exp_max=48, hp=8)
        self.assertEqual(b2.decide_economy_action(), "refresh")

    def test_v62_high_cost_carry_priority_sell_to_buy_and_soul_strip(self) -> None:
        # 1) S4 kuda_gitsune (管狐) bonds verified from live specifics screenshot: ("狐妖", "甲胄")!
        self.assertIn("甲胄", UNIT_BY_ROMAJI["kuda_gitsune"].bonds)

        # 2) 5-cost main_dps carry (葛叶) ALWAYS outscores 4-cost (烬天玉藻前) and 2-cost (妖狐),
        #    and Lv9 with 6g MUST NOT blindly refresh down to 4g (leaving 葛叶 unaffordable)!
        b = ChessBrain("huyao", policy_mode="rule")
        b.update_hud(round_no=25, gold=6, level=9, hp=36)
        kuzu = ShopCard(1, "kuzu_no_ha", "葛叶", 5, (1180, 155))
        jinten = ShopCard(2, "jinten_tamamonomae", "烬天玉藻前", 4, (990, 155))
        youko = ShopCard(4, "youko", "妖狐", 2, (620, 155))
        self.assertGreater(b.score_shop_card(kuzu), b.score_shop_card(jinten))
        self.assertGreater(b.score_shop_card(jinten), b.score_shop_card(youko))
        buys = b.pick_shop_buys([youko, jinten, kuzu], hand_size=5)
        self.assertEqual([c.romaji for c in buys], ["kuzu_no_ha"])
        self.assertEqual(b.decide_economy_action(), "stop")  # Don't burn 6g -> 4g at Lv9 HP=36!

        # 3) Sell-to-buy rescue: with 4g and 葛叶(5g) in shop + 妖狐(2g)/御馔津(2g) on bench, sells 妖狐 to buy 葛叶!
        b.update_hud(round_no=25, gold=4, level=9, hp=36)
        b.record_deploy("kuzu_no_ha", 10, star=1)
        b.record_deploy("youko", 4, star=2)
        bench = [
            HandCard("shikigami", "youko", "妖狐", (600, 630), (570, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "kotodama", "言灵", (300, 630), (270, 560, 60, 110), 0.95, star=1),
        ]
        b.sync_hand(bench)
        stb = b.plan_sell_for_shop_carry([kuzu], bench)
        self.assertIsNotNone(stb)
        self.assertEqual(stb[0].romaji, "kuzu_no_ha")
        self.assertEqual([c.name for c in stb[1]], ["youko"])

        # 4) Soul strip planner: flags 1-cost 管狐 hogging souls when 5-cost 葛叶 has <2 souls!
        b2 = ChessBrain("huyao", policy_mode="rule")
        b2.update_hud(round_no=20, gold=20, level=8, hp=55)
        b2.record_deploy("kuda_gitsune", 5, star=2)
        b2.record_soul_equipped(5, "dizangxiang", is_emblem=False)
        b2.record_soul_equipped(5, "wangliangzhixia", is_emblem=False)
        b2.record_deploy("kuzu_no_ha", 10, star=1)
        self.assertEqual(b2.plan_soul_strips(observed_stars={5: 2, 10: 1}), [5])

        # 5) liudao MUST NOT block replacing untracked 1* trash with P1 core (梦山白藏主)!
        b3 = ChessBrain("liudao", policy_mode="rule")
        b3.update_hud(round_no=16, gold=20, level=7, hp=45)
        b3.record_deploy("omoikane", 2, star=2)
        b3.update_observed_bonds({"遗念": 2, "流火": 2})
        hand_ld = [HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (500, 630), (470, 560, 60, 110), 0.95, star=1)]
        sw = b3.plan_worker_swap(hand_ld, observed_stars={2: 2, 8: 1, 10: 1})
        self.assertIsNotNone(sw)
        self.assertIn(sw[0], (8, 10))
        self.assertEqual(sw[1].name, "yume_san_byakuzou")

        # 6) Extracted S4 hand templates (shiki, kujaku_myoo) & silver-tier bond OCR (狐妖=4) on live v61 screenshots!
        shots_dir = Path(__file__).resolve().parents[1] / "data" / "chess_pro" / "shots"
        vis = ChessVision()
        p_r11 = shots_dir / "20261203_151409_auto_9f737a_r11.png"
        if p_r11.is_file():
            rgb11 = cv2.cvtColor(cv2.imread(str(p_r11), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            names11 = [c.name for c in vis.scan_hand(rgb11, scan_badges=False) if c.kind == "shikigami"]
            self.assertIn("shiki", names11)
            self.assertNotIn("zenhyou_setsunajo", names11)
        p_r25 = shots_dir / "20261203_144402_auto_862169_r25.png"
        if p_r25.is_file():
            rgb25 = cv2.cvtColor(cv2.imread(str(p_r25), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            bonds25 = vis.read_left_bonds(rgb25)
            self.assertEqual(bonds25.get("狐妖"), 4)

    def test_v63_soul_strip_broad_trigger_and_6bond_protection(self) -> None:
        # 1) Soul strip MUST still trigger when 3* carry has 1 real soul + '__full_0__' placeholder
        #    and 1-cost worker (河童) wears 2 souls!
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=14, gold=30, level=6, hp=60)
        b.record_deploy("kappa", 3, is_worker=True, star=1)
        b.mark_slot_equips_full(3)
        b.record_deploy("yuki_douji", 11, star=3)
        b.record_soul_equipped(11, "diaopinghuo", is_emblem=False)
        b.mark_slot_equips_full(11)  # adds __full_0__, real_souls is still 1 < 2!
        self.assertEqual(b.plan_soul_strips(observed_stars={3: 1, 11: 3}), [3])

        # 2) At Lv8 with 大江山 4/6 (NOT yet 6/6) and 18g, MUST NOT waste gold buying off-bond 月读 flex!
        b2 = ChessBrain("dajiangshan", policy_mode="rule")
        b2.update_hud(round_no=18, gold=18, level=8, hp=45)
        for sl, rom in ((1, "yamawaro"), (3, "bakedanuki"), (5, "ibaraki_douji"), (7, "shuten_douji")):
            b2.record_deploy(rom, sl, star=1)
        tsuk = ShopCard(1, "tsukuyomi", "月读", 5, (1180, 155))
        self.assertLess(b2.score_shop_card(tsuk), 0.0)

        # 3) Active 6/6 大江山 MUST NEVER allow a non-大江山 2* unit (花鸟卷/月读) to swap out a 大江山 core (狸猫/山童)!
        b2.record_deploy("onikiri", 9, star=1)
        b2.record_deploy("kaku", 11, star=1)
        self.assertEqual(b2.active_bond_counts().get("大江山"), 6)
        hand_flex = [HandCard("shikigami", "kachou_fuugetsu", "花鸟卷", (400, 630), (370, 560, 60, 110), 0.95, star=2)]
        sw = b2.plan_worker_swap(hand_flex, observed_stars={1: 1, 3: 1, 5: 1, 7: 1, 9: 1, 11: 1})
        self.assertIsNone(sw)

        # 4) 4-cost P1 core (茨木童子) NOT confirmed 2* on board MUST NOT be sold on 7/8 bench even if star_by_unit drifted!
        b2.star_by_unit["ibaraki_douji"] = 2
        bench7 = [
            HandCard("shikigami", "ibaraki_douji", "茨木童子", (200 + i * 80, 630), (170 + i * 80, 560, 60, 110), 0.95, star=1)
            if i == 0
            else HandCard("shikigami", "yamawaro", "山童", (200 + i * 80, 630), (170 + i * 80, 560, 60, 110), 0.95, star=1)
            for i in range(7)
        ]
        sells = b2.plan_bench_sells(bench7, urgent=True)
        self.assertNotIn("ibaraki_douji", [c.name for c in sells])

        # 5) Pixel-calibrated prep-phase red '➖' unequip button detection on live specifics screenshot!
        p_sp = Path(__file__).resolve().parents[1] / "data" / "chess_pro" / "shots" / "20261203_173514_auto_1f0c4e_specifics_r23_s5.png"
        if p_sp.is_file():
            vis = ChessVision()
            rgb_sp = cv2.cvtColor(cv2.imread(str(p_sp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            unit_rom, sp_items = vis.read_specifics_souls(rgb_sp)
            self.assertEqual(unit_rom, "yamawaro")
            self.assertEqual(len(sp_items), 2)
            self.assertEqual(sp_items[0]["name"], "mumei")
            self.assertLessEqual(abs(sp_items[0]["minus_xy"][0] - 1064), 3)
            self.assertLessEqual(abs(sp_items[0]["minus_xy"][1] - 436), 3)
            self.assertEqual(sp_items[1]["kind"], "emblem")
            self.assertLessEqual(abs(sp_items[1]["minus_xy"][0] - 1182), 3)
            self.assertLessEqual(abs(sp_items[1]["minus_xy"][1] - 436), 3)

    def test_v64_no_premature_weak_lv9_drain(self) -> None:
        # Weak R21 Lv8 board (only 3x 2* & 3/6 冥府, 34g, 59 HP) MUST stay at Lv8 and roll for 2* 4/5-cost carries
        # instead of draining all gold into Lv9 (which cost our R31 冥府 finals 1st place)!
        b = ChessBrain("mingfu", policy_mode="rule")
        b.update_hud(round_no=21, gold=34, level=8, exp_cur=14, exp_max=66, hp=59)
        b.record_deploy("shiro_mujou", 1, star=2)
        b.record_deploy("kuro_douji", 3, star=2)
        b.record_deploy("hangan", 5, star=1)
        b.record_deploy("yamawaro", 7, is_worker=True, star=2)
        self.assertEqual(b.target_level_for_round(), 8)
        self.assertEqual(b.decide_economy_action(), "refresh")

        # Once stabilized (5+ primary bond AND 4+ 2*), Lv9 cleanly unlocks!
        b.record_deploy("kuro_mujou", 2, star=2)
        b.record_deploy("enma", 6, star=1)
        self.assertEqual(b.target_level_for_round(), 9)

    def test_v65_no_phantom_slot_equip_and_carry_soul_priority(self) -> None:
        # 1) _pick_soul_slot / _pick_emblem_slot MUST skip phantom board slots absent from flat observed_stars!
        b = ChessBrain("mingfu", policy_mode="rule")
        b.update_hud(round_no=16, gold=30, level=7, hp=65)
        b.record_deploy("enma", 6, star=1)        # phantom slot 6 (absent from observed_stars)
        b.record_deploy("kuro_mujou", 2, star=1)  # live slot 2
        b.record_deploy("shiro_mujou", 4, star=2) # live slot 4
        souls = [HandCard("soul", "kuanggu", "狂骨", (400, 630), (370, 560, 60, 110), 0.95)]
        eq = b.plan_soul_equips(souls, observed_stars={2: 1, 4: 2})
        self.assertEqual(len(eq), 1)
        self.assertEqual(eq[0][1], 2)  # Must skip phantom slot 6 AND prefer 4-cost kuro_mujou over 2* 1-cost shiro_mujou!

        # 2) When 5-cost main_dps (葛叶 1*) and 1-cost non-chase filler (管狐 2*) are both live, BiS soul goes to 葛叶!
        b2 = ChessBrain("huyao", policy_mode="rule")
        b2.update_hud(round_no=18, gold=20, level=8, hp=55)
        b2.record_deploy("kuda_gitsune", 1, star=2)
        b2.record_deploy("kuzu_no_ha", 10, star=1)
        eq2 = b2.plan_soul_equips(souls, observed_stars={1: 2, 10: 1})
        self.assertEqual(eq2[0][1], 10)

    def test_v66_no_nonprim_buy_sell_loop_and_full_bench_merge_roll(self) -> None:
        # 1) Non-primary P2 filler (寻香行 in 平安京) MUST NOT be bought at R20 when 平安京 is still 5/6
        #    (even with 31g!), stopping the buy->sell->buy gold-drain loop!
        b = ChessBrain("pinganjing", policy_mode="rule")
        b.update_hud(round_no=20, gold=31, level=8, hp=35)
        for sl, rom in ((1, "yasha"), (2, "ubume"), (4, "yamausagi"), (6, "youtou_hime"), (10, "aoandon")):
            b.record_deploy(rom, sl, star=2)
        jink = ShopCard(1, "jinkougyou", "寻香行", 4, (1180, 155))
        self.assertLess(b.score_shop_card(jink), 0.0)
        # Meanwhile a real 平安京 unit (花鸟卷, 5->6!) STILL scores very high!
        kach = ShopCard(2, "kachou_fuugetsu", "花鸟卷", 3, (990, 155))
        self.assertGreater(b.score_shop_card(kach), 100.0)

        # 2) At 8/8 full bench, pick_shop_buys ONLY buys instant-merge cards (copies in {2, 5, 8})
        #    so survival merge-rolling NEVER triggers shop_bench_full_break!
        b.owned_copies_ledger["ubume"] = 8
        ubume_3star = ShopCard(3, "ubume", "姑获鸟", 2, (800, 155))
        buys = b.pick_shop_buys([kach, ubume_3star], hand_size=8)
        self.assertEqual([c.romaji for c in buys], ["ubume"])

    def test_v67_qijiaoshan_multi_3star_scaling(self) -> None:
        # 1) ALL 6 low-cost 七角山 units (incl. 小松丸) are chase_3star=True so 七角山 scales multi-3*!
        qjs_map = PLAYBOOKS["qijiaoshan"].unit_map
        for rom in ("kaoru", "hotarugusa", "hakurou", "yamakaze", "komatsumaru", "ichimoku_ren"):
            self.assertTrue(qjs_map[rom].chase_3star, f"{rom} should be chase_3star in qijiaoshan")

        # 2) v128 ablated V2_QJS_fast8 (+7% Top-2, +4% Top-4): at R18 Lv7 with 55g, 七角山 pushes Lv8 cleanly
        #    to unlock 5-cost 寻森小鹿男 + 8-unit cap instead of rotting at Lv6/Lv7 against Lv8 lobbies!
        b = ChessBrain("qijiaoshan", policy_mode="rule")
        b.update_hud(round_no=18, gold=55, level=7, exp_cur=16, exp_max=48, hp=45)
        for sl, rom in ((2, "kaoru"), (4, "hotarugusa"), (6, "hakurou")):
            b.record_deploy(rom, sl, star=3)
        for sl, rom in ((8, "komatsumaru"), (10, "yamakaze"), (1, "ichimoku_ren")):
            b.record_deploy(rom, sl, star=2)
        self.assertEqual(b.target_level_for_round(), 8)
        self.assertEqual(b.decide_economy_action(), "level_up")

    def test_v68_top2_remaining_rosters(self) -> None:
        # 1) Remaining un-cleared lineups have clean v118 priorities: core 6-bond units P1, early bridges P2!
        self.assertEqual(PLAYBOOKS["hanshuang"].unit_map["yuki_douji"].priority, 1)
        self.assertEqual(PLAYBOOKS["hanshuang"].unit_map["kachou_fuugetsu"].priority, 2)
        self.assertEqual(PLAYBOOKS["huyao"].unit_map["miketsu"].priority, 1)
        self.assertEqual(PLAYBOOKS["huyao"].unit_map["kuda_gitsune"].priority, 2)
        self.assertEqual(PLAYBOOKS["huyao"].unit_map["tsukuyomi"].priority, 1)
        self.assertEqual(PLAYBOOKS["liudao"].hakuzosu_protect_pos, 10)
        self.assertEqual(PLAYBOOKS["liudao"].unit_map["korouka"].priority, 1)
        self.assertEqual(PLAYBOOKS["liudao"].unit_map["omoikane"].priority, 1)

        # 2) Excluding already-Top2-cleared lineups focuses auto opening cleanly on the 4 remaining lineups!
        cleared = {"arakawa", "mingfu", "haiguo", "dajiangshan", "liuhuo", "qijiaoshan"}
        pb_hs = choose_opening_playbook(["yuki_douji"], ["yuki_onna", "kuda_gitsune"], exclude_lineups=cleared)
        self.assertEqual(pb_hs.key, "hanshuang")
        pb_hy = choose_opening_playbook(["kuda_gitsune"], ["youko"], exclude_lineups=cleared)
        self.assertEqual(pb_hy.key, "huyao")

    def test_v69_level_up_first_strict_50g_and_high_cost_star_priority(self) -> None:
        # 1) Level-up takes priority BEFORE free_refresh so free refreshes roll at higher-level 4/5-cost odds!
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=13, gold=66, level=6, exp_cur=20, exp_max=36, hp=65)
        self.assertEqual(b.decide_economy_action(free_refresh=1), "level_up")

        # 2) Strict 50g interest line: at R13 Lv6 G=52 HP=61, MUST NOT level below 50g (52->48)
        #    and buying multiple low-cost cards MUST stop at >=50g instead of slipping 52->50->48!
        b.update_hud(round_no=13, gold=52, level=6, exp_cur=28, exp_max=36, hp=61)
        self.assertEqual(b.level_up_floor(2), 50)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "stop")
        sc_y1 = ShopCard(1, "yuki_onna", "雪女", 2, (1180, 155))
        sc_y2 = ShopCard(2, "umi_no_Chou", "灵海蝶", 2, (990, 155))
        buys_52 = b.pick_shop_buys([sc_y1, sc_y2], hand_size=3)
        self.assertEqual(len(buys_52), 1)  # Buys 1 card (52->50g) and STOPS right on the 50g line!
        # At exactly 50g, non-merge 2-cost filler MUST NOT crack 50g -> 48g!
        b.update_hud(round_no=13, gold=50, level=6, exp_cur=28, exp_max=36, hp=61)
        self.assertEqual(b.pick_shop_buys([sc_y1, sc_y2], hand_size=3), [])
        # Meanwhile a 5-cost P1 carry (雪御前) IS allowed to buy at 50g -> 45g!
        sc_yg = ShopCard(3, "yuki_gozen", "雪御前", 5, (800, 155))
        self.assertEqual([c.romaji for c in b.pick_shop_buys([sc_y1, sc_yg], hand_size=3)], ["yuki_gozen"])

        # 3) R14 Lv6 G=65 HP=51 MUST NOT drain down to 41g — level_up_floor stays strictly 50g!
        b2 = ChessBrain("hanshuang", policy_mode="rule")
        b2.update_hud(round_no=14, gold=65, level=6, exp_cur=28, exp_max=36, hp=51)
        self.assertEqual(b2.level_up_floor(2), 50)

        # 4) High-cost pieces ALWAYS hold #1 priority for starring up (2* AND 3*) over 1-2 cost units!
        b3 = ChessBrain("hanshuang", policy_mode="rule")
        b3.update_hud(round_no=20, gold=6, level=8, hp=50)
        b3.record_deploy("yuki_gozen", 10, star=1)     # 5-cost main_dps carry (1 copy -> building 2*)
        b3.record_deploy("yuki_onna", 4, star=1)
        b3.record_buy("yuki_onna")                     # 2 copies of 2-cost yuki_onna (instant 2* merge!)
        sc_5cost = ShopCard(1, "yuki_gozen", "雪御前", 5, (1180, 155))
        sc_2cost_merge = ShopCard(2, "yuki_onna", "雪女", 2, (990, 155))
        # With only 6g, building 5-cost 雪御前 star-up beats merging 2-cost 雪女!
        self.assertGreater(b3.score_shop_card(sc_5cost), b3.score_shop_card(sc_2cost_merge))
        self.assertEqual([c.romaji for c in b3.pick_shop_buys([sc_2cost_merge, sc_5cost], hand_size=4)], ["yuki_gozen"])
        # Even after 2* (3 copies), high-cost P1 core (4/5-cost) STILL qualifies to chase 3* at Lv8!
        b3.record_deploy("yuki_gozen", 10, star=2)
        b3.owned_copies_ledger["yuki_gozen"] = 3
        self.assertGreater(b3.score_shop_card(sc_5cost), 100.0)
        # Merge-glow also strictly ranks 5-cost > 4-cost > 1-cost!
        glow5 = ShopCard(1, "yuki_gozen", "雪御前", 5, (1180, 155), is_merge_glow=True)
        glow1 = ShopCard(2, "yuki_douji", "雪童子", 1, (990, 155), is_merge_glow=True)
        self.assertGreater(b3.score_shop_card(glow5), b3.score_shop_card(glow1) + 50.0)

    def test_v70_core_dps_and_tank_equip_and_star_priority(self) -> None:
        # 1) Defense souls ALWAYS go to core front_tank (e.g. 4-cost 梦山白藏主 / 3-cost 一目连) over 5-cost main_dps (葛叶),
        #    while attack souls ALWAYS go to core main_dps (葛叶) over tanks/fillers!
        b = ChessBrain("huyao", policy_mode="rule")
        b.update_hud(round_no=19, gold=20, level=8, hp=55)
        b.record_deploy("kuzu_no_ha", 10, star=2)          # 5-cost P1 main_dps
        b.record_deploy("yume_san_byakuzou", 3, star=1)    # 4-cost P1 front_tank
        b.record_deploy("youko", 4, star=2)                # 2-cost sub_dps filler
        hand_souls = [
            HandCard("soul", "dizangxiang", "地藏像", (300, 620), (270, 560, 60, 110), 0.95),
            HandCard("soul", "kuanggu", "狂骨", (400, 620), (370, 560, 60, 110), 0.95),
        ]
        eq = dict((c.name, sl) for c, sl in b.plan_soul_equips(hand_souls, observed_stars={3: 1, 4: 2, 10: 2}))
        self.assertEqual(eq["dizangxiang"], 3)  # Defense soul -> 4-cost core tank 白藏主, NOT 2* 葛叶!
        self.assertEqual(eq["kuanggu"], 10)     # Attack soul  -> 5-cost core DPS 葛叶!

        # 2) Core tank (4-cost P1 梦山白藏主) ALSO gets high star-up priority & sell-for-carry rescue!
        b.update_hud(round_no=19, gold=2, level=8, hp=55)
        sc_tank = ShopCard(1, "yume_san_byakuzou", "梦山白藏主", 4, (1180, 155))
        bench = [
            HandCard("shikigami", "youko", "妖狐", (500, 620), (470, 560, 60, 110), 0.95, star=1),
        ]
        b.sync_hand(bench)
        stb = b.plan_sell_for_shop_carry([sc_tank], bench)
        self.assertIsNotNone(stb)
        self.assertEqual(stb[0].romaji, "yume_san_byakuzou")

        # 3) 3-cost core tank (一目连) with <2 souls triggers soul strip from 1-cost non-chase worker!
        b2 = ChessBrain("qijiaoshan", policy_mode="rule")
        b2.update_hud(round_no=14, gold=20, level=6, hp=60)
        b2.record_deploy("ichimoku_ren", 1, star=1)  # 3-cost P1 front_tank with 0 souls
        b2.record_deploy("yamawaro", 3, is_worker=True, star=1)
        b2.record_soul_equipped(3, "beifu", is_emblem=False)
        self.assertEqual(b2.plan_soul_strips(observed_stars={1: 1, 3: 1}), [3])

    def test_v71_survival_allin_no_roll_cap_and_balanced_liudao_opener(self) -> None:
        # 1) At HP <= 26 (5 HP with 22g left after 12 refreshes!), MUST keep refreshing instead of dying with 22g!
        b = ChessBrain("liudao", policy_mode="rule")
        b.update_hud(round_no=22, gold=22, level=8, exp_cur=0, exp_max=66, hp=5, alive_players=5)
        b.refreshes_this_round = 12
        self.assertEqual(b.decide_economy_action(), "refresh")

        # 2) Single lone korouka/shiro_mujou MUST NOT hijack a real huyao opener into liudao!
        cleared = {"arakawa", "mingfu", "haiguo", "dajiangshan", "liuhuo", "qijiaoshan"}
        pb = choose_opening_playbook(["shiro_mujou"], ["kuda_gitsune", "yamawaro"], exclude_lineups=cleared)
        self.assertEqual(pb.key, "huyao")

    def test_v72_no_offcomp_synergy_buy_sell_loop(self) -> None:
        # In hanshuang at R17 Lv8 with FULL 8/8 board and secondary 锻刃=3, off-comp kuro_mujou/hangan
        # MUST NOT be bought (nor re-bought after selling!), killing the 35g buy->sell->buy gold-drain loop!
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=17, gold=35, level=8, hp=29)
        b.observed_board_count = 8
        b.update_observed_bonds({"锻刃": 3, "海国": 3, "寒霜": 2})
        sc_hangan = ShopCard(4, "hangan", "判官", 2, (620, 155))
        sc_kuro = ShopCard(1, "kuro_mujou", "鬼使黑", 4, (1180, 155))
        self.assertLess(b.score_shop_card(sc_hangan), 0.0)
        self.assertLess(b.score_shop_card(sc_kuro), 0.0)
        # Even with an open slot, once an off-comp unit was sold it is NEVER re-bought!
        b.observed_board_count = 6
        b.record_sell("hangan", star=1)
        self.assertLess(b.score_shop_card(sc_hangan), 0.0)

    def test_v73_hp_round_ocr_guards_and_primary_carry_sell_protect(self) -> None:
        # 1) Impossible upward HP OCR jump (R17 25 HP -> R19 78 HP from neighbor row!) MUST be rejected
        #    so survival ALL-IN rolling never gets aborted by a bogus 78 HP reading!
        b = ChessBrain("pinganjing", policy_mode="rule")
        b.update_hud(round_no=17, gold=24, level=7, hp=25)
        b.update_hud(round_no=19, gold=36, level=7, hp=78)
        self.assertEqual(b.hp, 25)
        self.assertEqual(b.gold_reserve(), 0)
        # Bogus R20 -> R55 round jump also rejected!
        b.update_hud(round_no=55)
        self.assertEqual(b.round_no, 19)

        # 2) sell_for_carry MUST NOT sell our only P1 primary-bond unit (封阳君 in 寒霜) on bench!
        b2 = ChessBrain("hanshuang", policy_mode="rule")
        b2.update_hud(round_no=20, gold=2, level=8, hp=26)
        sc_yg = ShopCard(1, "yuki_gozen", "雪御前", 5, (1180, 155))
        bench = [
            HandCard("shikigami", "fuu_youkunn", "封阳君", (300, 630), (270, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "kingyohime", "金鱼姬", (400, 630), (370, 560, 60, 110), 0.95, star=1),
        ]
        b2.sync_hand(bench)
        stb = b2.plan_sell_for_shop_carry([sc_yg], bench)
        self.assertIsNotNone(stb)
        self.assertEqual([c.name for c in stb[1]], ["kingyohime"])  # Sells P2 kingyohime, protects P1 寒霜 fuu_youkunn!

        # 3) Official streak bonus table: 2-3 -> +1, 4-5 -> +2, 6+ -> +3
        self.assertEqual(ChessBrain.streak_bonus_gold(5), 2)
        self.assertEqual(ChessBrain.streak_bonus_gold(6), 3)

        # 4) Active 6/6 primary bond MUST NOT blind-swap an untracked slot with a 1* primary copy (risks duplicate -> 5/6)!
        b3 = ChessBrain("huyao", policy_mode="rule")
        b3.update_hud(round_no=20, gold=10, level=8, hp=20)
        b3.update_observed_bonds({"狐妖": 6, "分裂": 3})
        hand_dup = [HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (300, 630), (270, 560, 60, 110), 0.95, star=1)]
        self.assertIsNone(b3.plan_worker_swap(hand_dup, observed_stars={1: 2, 3: 1, 9: 1}))

        # 5) At Lv8 R20 with 41g, HP=43 and unstabilized 4/6 狐妖 (reserve=30), MUST roll through 41->39 down to 30g!
        b4 = ChessBrain("huyao", policy_mode="rule")
        b4.update_hud(round_no=20, gold=41, level=8, exp_cur=0, exp_max=66, hp=43)
        b4.update_observed_bonds({"狐妖": 4, "鬼火": 4})
        self.assertEqual(b4.gold_reserve(), 30)
        self.assertEqual(b4.decide_economy_action(), "refresh")

    def test_v75_never_blind_swap_untracked_with_nonprimary(self) -> None:
        # At R23 in hanshuang (even if observed_bonds was cleared after a deploy!), a non-寒霜 P2 unit (2* 花鸟卷)
        # MUST NOT blind-swap an untracked slot (which would shatter 6 寒霜 -> 4 寒霜!).
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=23, gold=10, level=8, hp=26)
        hand_p2 = [HandCard("shikigami", "kachou_fuugetsu", "花鸟卷", (300, 630), (270, 560, 60, 110), 0.95, star=2)]
        self.assertIsNone(b.plan_worker_swap(hand_p2, observed_stars={1: 2, 11: 1, 12: 2}))
        # Whereas if a CONFIRMED tracked off-comp worker sits on slot 11, 2* 花鸟卷 CAN still swap it out!
        b.record_deploy("kappa", 11, is_worker=True, star=1)
        sw = b.plan_worker_swap(hand_p2, observed_stars={1: 2, 11: 1, 12: 2})
        self.assertIsNotNone(sw)
        self.assertEqual(sw[0], 11)

    def test_v76_no_r15_suicide_lv8_and_no_liudao_worker_hijack(self) -> None:
        # 1) Bleeding at R15 Lv7 HP=29 with 0x2* and 42g MUST NOT burn 32g suicide-rushing Lv8 with 10g left —
        #    target_level is 7 through R15 so it rolls at Lv7 to stabilize first!
        b = ChessBrain("huyao", policy_mode="rule")
        b.update_hud(round_no=15, gold=42, level=7, exp_cur=16, exp_max=48, hp=29)
        self.assertEqual(b.target_level_for_round(), 7)
        self.assertEqual(b.decide_economy_action(), "refresh")
        # Meanwhile a HEALTHY rich player at R15 Lv7 HP=65 G=64 still invests excess above 50g toward Lv8!
        b_rich = ChessBrain("huyao", policy_mode="rule")
        b_rich.update_hud(round_no=15, gold=64, level=7, exp_cur=16, exp_max=48, hp=65)
        self.assertEqual(b_rich.decide_economy_action(), "level_up")

        # 2) Opening with random 1-cost workers (korouka + shiro_mujou) MUST NOT hijack into liudao!
        cleared = {"arakawa", "mingfu", "haiguo", "dajiangshan", "liuhuo", "qijiaoshan"}
        pb = choose_opening_playbook(["korouka"], ["shiro_mujou", "shiro_mujou", "kappa"], exclude_lineups=cleared)
        self.assertNotEqual(pb.key, "liudao")

    def test_v77_midgame_fill_specifics_phantom_and_pinganjing_fast8(self) -> None:
        # 1) Under-populated mid-game board (R14 non-Boss Lv7 5/7 with empty bench, 70g) MUST buy a filler to stop 5/7 bleed!
        b = ChessBrain("liudao", policy_mode="rule")
        b.record_grigri_picked("修行·大")
        b.update_hud(round_no=14, gold=70, level=7, hp=55)
        for sl, rom in ((1, "kanihime"), (2, "zashiki_Warashi"), (3, "korouka"), (5, "yuki_douji"), (11, "kaoru")):
            b.record_deploy(rom, sl, is_worker=(rom != "zashiki_Warashi"), star=2)
        sc_fill = ShopCard(3, "bakedanuki", "狸猫", 2, (800, 155))
        self.assertGreater(b.score_shop_card(sc_fill), 0.0)
        # On 修行·大 (80g cap), buying a P1 core at G=70 (70-3=67 >= 50) MUST NOT be blocked by the 70-80g tier!
        sc_gasha = ShopCard(2, "gashadokuro", "荒骷髅", 3, (990, 155))
        self.assertGreater(b.score_shop_card(sc_gasha), 0.0)
        self.assertIn("gashadokuro", [c.romaji for c in b.pick_shop_buys([sc_gasha], hand_size=0)])

        # 2) Phantom 1* primary-bond eviction (c96bcb R25: left_bonds 寒霜=4 while board claimed 5 & keisei in hand!)
        b_hs = ChessBrain("hanshuang", policy_mode="rule")
        b_hs.update_hud(round_no=25, gold=6, level=8, hp=15)
        b_hs.record_deploy("yuki_douji", 1, star=1)
        b_hs.record_deploy("zenhyou_setsunajo", 5, star=2)
        b_hs.record_deploy("keisei_chihime", 6, star=1)
        b_hs.record_deploy("yuki_onna", 8, star=1)
        b_hs.record_deploy("fuu_youkunn", 4, star=1)
        b_hs.update_observed_bonds({"寒霜": 4, "强体": 3})
        hand_hs = [HandCard("shikigami", "keisei_chihime", "鲸汐千姬", (745, 628), (715, 560, 60, 110), 0.97, star=1)]
        evicted = b_hs.reconcile_phantom_board_units(hand_hs)
        self.assertEqual(evicted, [(6, "keisei_chihime")])
        self.assertNotIn(6, b_hs.board)

        # 3) Non-Umbrella pinganjing plays Fast-8 (pushes Lv8 at R16 instead of rolling at Lv7 forever!)
        b_pa = ChessBrain("pinganjing", policy_mode="rule")
        b_pa.update_hud(round_no=16, gold=62, level=7, exp_cur=28, exp_max=48, hp=60)
        self.assertEqual(b_pa.target_level_for_round(), 8)
        self.assertEqual(b_pa.decide_economy_action(), "level_up")
        b_pa_umb = ChessBrain("pinganjing", policy_mode="rule")
        b_pa_umb.record_grigri_picked("以伞为剑")
        b_pa_umb.update_hud(round_no=14, gold=60, level=7, exp_cur=0, exp_max=48, hp=60)
        self.assertEqual(b_pa_umb.target_level_for_round(), 7)
        self.assertEqual(b_pa_umb.decide_economy_action(), "refresh")

        # 4) Lone kaoru opener NEVER hijacks auto selection into liudao!
        cleared = {"arakawa", "mingfu", "haiguo", "dajiangshan", "liuhuo", "qijiaoshan"}
        pb_k = choose_opening_playbook(["kaoru"], ["kappa", "yamawaro", "shiro_mujou"], exclude_lineups=cleared)
        self.assertNotEqual(pb_k.key, "liudao")

        # 5) Live specifics screenshot with translucent sidebar player name MUST still lock '➖' at (1064, 436)!
        p_sp2 = Path(__file__).resolve().parents[1] / "data" / "chess_pro" / "shots" / "20261205_005306_auto_c96bcb_specifics_r16_s2.png"
        if p_sp2.is_file():
            vis = ChessVision()
            rgb_sp2 = cv2.cvtColor(cv2.imread(str(p_sp2), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            u_rom2, sp_items2 = vis.read_specifics_souls(rgb_sp2)
            self.assertEqual(u_rom2, "kaoru")
            self.assertEqual(len(sp_items2), 1)
            self.assertEqual(sp_items2[0]["name"], "mumei")
            self.assertLessEqual(abs(sp_items2[0]["minus_xy"][0] - 1064), 3)
            self.assertLessEqual(abs(sp_items2[0]["minus_xy"][1] - 436), 3)

    def test_v79_no_full_carry_strip_loop_emblem_recall_and_hp34_guard(self) -> None:
        # 1) When the only carry on board is ALREADY 2/2 full (including __full_ markers!),
        #    plan_soul_strips MUST NOT strip low-cost units only to bounce off the full carry!
        b = ChessBrain("huyao", policy_mode="rule")
        b.update_hud(round_no=17, gold=30, level=8, hp=55)
        b.record_deploy("jinten_tamamonomae", 8, star=2)
        b.record_soul_equipped(8, "fuyi")
        b.mark_slot_equips_full(8)
        b.record_deploy("kuda_gitsune", 5, star=2)
        b.record_soul_equipped(5, "beifu")
        self.assertEqual(b.plan_soul_strips(observed_stars={5: 2, 8: 2}), [])

        # 2) Recalling/selling an emblem-bearing worker MUST decrement emblems_equipped so phantom eviction
        #    never misfires, and touched_slots protects freshly deployed units on the same turn!
        b2 = ChessBrain("huyao", policy_mode="rule")
        b2.update_hud(round_no=25, gold=20, level=8, hp=25)
        b2.record_deploy("kaku", 11, is_worker=True, star=2)
        b2.record_soul_equipped(11, "狐妖纹章", is_emblem=True)
        self.assertEqual(b2.emblems_equipped.get("狐妖"), 1)
        b2.record_recall(11)
        self.assertEqual(b2.emblems_equipped.get("狐妖"), 0)
        b2.record_deploy("kuzu_no_ha", 4, star=1)
        b2.record_deploy("jinten_tamamonomae", 8, star=2)
        b2.update_observed_bonds({"狐妖": 1})
        hand_k = [HandCard("shikigami", "kuzu_no_ha", "葛叶", (647, 626), (617, 560, 60, 110), 0.95, star=1)]
        self.assertEqual(b2.reconcile_phantom_board_units(hand_k, touched_slots={4}), [])

        # 3) At HP=29 (<=34) with 13g and unreachable Lv7->Lv8 (needs 20g+), MUST refresh instead of pumping partial EXP!
        b3 = ChessBrain("liudao", policy_mode="rule")
        b3.update_hud(round_no=16, gold=13, level=7, exp_cur=16, exp_max=48, hp=29)
        self.assertEqual(b3.decide_economy_action(), "refresh")

    def test_v80_pinganjing_fast8_gold_tens_clip_and_safe_phantom_evict(self) -> None:
        # 1) Non-Umbrella pinganjing is Fast-8: at R19 Lv8 with 51g, HP=61, 1x 2* & 4/6 平安京,
        #    MUST drop reserve to 30 and ROLL at Lv8 instead of pushing Lv9 with 1x 2*!
        b = ChessBrain("pinganjing", policy_mode="rule")
        b.update_hud(round_no=20, gold=52, level=8, exp_cur=0, exp_max=66, hp=61)
        b.record_deploy("ubume", 8, star=2)
        b.update_observed_bonds({"平安京": 4, "追击": 4})
        self.assertEqual(b.gold_reserve(), 30)
        self.assertEqual(b.target_level_for_round(), 8)
        self.assertEqual(b.decide_economy_action(), "refresh")

        # 2) Single-digit gold OCR tens-clip across round transition (R13 51g -> R14 5g) MUST be rejected!
        b2 = ChessBrain("pinganjing", policy_mode="rule")
        b2.update_hud(round_no=13, gold=51, level=6, hp=68)
        b2.update_hud(round_no=14, gold=5, level=6, hp=56, in_shop=False)
        self.assertEqual(b2.gold, 51)

        # 3) reconcile_phantom_board_units MUST NOT evict a real on-board 1* copy when we own 2 copies
        #    (1 on board + 1 in hand, 550d12 R17 aoandon bug!), even if emblem drift inflated count!
        b3 = ChessBrain("pinganjing", policy_mode="rule")
        b3.update_hud(round_no=17, gold=10, level=7, hp=27)
        for sl, rom in ((1, "yasha"), (2, "ubume"), (4, "kachou_fuugetsu"), (7, "yamausagi"), (8, "youtou_hime"), (11, "aoandon")):
            b3.record_buy(rom)
            b3.record_deploy(rom, sl, star=1)
        b3.record_buy("aoandon")  # 2nd copy in hand!
        hand_ao = [HandCard("shikigami", "aoandon", "青行灯", (400, 628), (370, 560, 60, 110), 0.95, star=1)]
        b3.sync_hand(hand_ao)
        b3.update_observed_bonds({"平安京": 5})
        self.assertEqual(
            b3.reconcile_phantom_board_units(hand_ao, observed_stars={1: 1, 2: 1, 4: 1, 7: 1, 8: 1, 11: 1}),
            [],
        )

    def test_v81_no_r15_r17_offcomp_buy_sell_loop_live_hand_counts_and_p3_gate(self) -> None:
        # 1) At R17 Lv8 (board=7/8, HP=47) or Boss R15 (tilted camera board=3/6), MUST NEVER buy off-comp
        #    4/5-cost or 1-3 cost fillers (killed 0d5818/f12e4b/59bac9 25g off-comp buy->sell drain!).
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=17, gold=58, level=8, hp=47)
        for sl, rom in ((1, "yuki_douji"), (3, "yuki_onna"), (4, "fuu_youkunn"), (5, "zenhyou_setsunajo"), (6, "keisei_chihime"), (8, "aoandon"), (10, "yuki_gozen")):
            b.record_deploy(rom, sl, star=1)
        self.assertLess(b.score_shop_card(ShopCard(1, "taira_no_masakado", "平将门", 5, (1180, 155))), 0.0)
        self.assertLess(b.score_shop_card(ShopCard(2, "ibaraki_douji", "茨木童子", 4, (990, 155))), 0.0)
        self.assertLess(b.score_shop_card(ShopCard(3, "yasha", "夜叉", 3, (800, 155))), 0.0)
        # Priority=3 non-primary fillers (umi_no_Chou / suzuka_gozen / ootakemaru) blocked at Lv8 (<9) when copies < 2!
        self.assertLess(b.score_shop_card(ShopCard(4, "umi_no_Chou", "海忍", 2, (620, 155))), 0.0)
        self.assertLess(b.score_shop_card(ShopCard(1, "ootakemaru", "大岳丸", 5, (1180, 155))), 0.0)
        # Boss R15 tilted camera (board=2/6) MUST NOT trigger under-pop off-comp buying!
        b_boss = ChessBrain("hanshuang", policy_mode="rule")
        b_boss.update_hud(round_no=15, gold=50, level=6, hp=48)
        b_boss.observed_board_count = 2
        self.assertLess(b_boss.score_shop_card(ShopCard(1, "umibouzu", "海坊主", 4, (1180, 155))), 0.0)
        self.assertLess(b_boss.score_shop_card(ShopCard(2, "ubume", "姑获鸟", 2, (990, 155))), 0.0)

        # 2) record_buy updates hand_counts live during shop loop & in-shop gold tens-clip (65 -> 5) is rejected!
        b2 = ChessBrain("hanshuang", policy_mode="rule")
        b2.update_hud(round_no=11, gold=65, level=5, hp=63)
        b2.update_hud(round_no=11, gold=5, level=5, in_shop=True)
        self.assertEqual(b2.gold, 65)
        b2.record_buy("yuki_onna")
        self.assertEqual(b2._shop_bought_this_round.get("yuki_onna"), 1)
        b2.record_sell("yuki_onna", star=1)
        self.assertEqual(b2._shop_bought_this_round.get("yuki_onna", 0), 0)

    def test_v82_no_deploy_double_count_clamp_rotation_and_gold_clip(self) -> None:
        # 1) Deploying a unit from hand MUST NEVER double-count owned_copies_ledger (fixed 725109/e9987a
        #    bug where deploying a 1* core jumped copies 1->2, then buying #2 jumped to 3 and skipped #3 forever!).
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=22, gold=24, level=8, hp=45)
        b.record_buy("fuu_youkunn")
        b.record_buy("fuu_youkunn")
        hand_two = [
            HandCard("shikigami", "fuu_youkunn", "封阳君", (400, 628), (370, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "fuu_youkunn", "封阳君", (500, 628), (470, 560, 60, 110), 0.95, star=1),
        ]
        b.sync_hand(hand_two)
        # Even if record_deploy is called BEFORE sync_hand(hand_after), ledger MUST stay 2 (NOT 3!)
        b.record_deploy("fuu_youkunn", 4, star=1)
        self.assertEqual(b.owned_copies_ledger["fuu_youkunn"], 2)
        b.sync_hand(hand_two[:1])
        self.assertEqual(b.copies_owned("fuu_youkunn"), 2)
        # Shop offers 3rd fuu_youkunn -> MUST score huge positive (>= 150) for instant 2* merge!
        sc_fuu = b.score_shop_card(ShopCard(1, "fuu_youkunn", "封阳君", 3, (1180, 155)))
        self.assertGreaterEqual(sc_fuu, 150.0)

        # 2) Anti-stale-ledger clamp in sync_board_stars: if a unit is VISUALLY CONFIRMED 1* on board
        #    with <= 1 copy in hand (<= 2 total), a stale ledger=3 MUST be clamped back to <= 2!
        b.owned_copies_ledger["kachou_fuugetsu"] = 3
        b.star_by_unit["kachou_fuugetsu"] = 2
        b.record_deploy("kachou_fuugetsu", 6, star=1)
        b.sync_hand([HandCard("shikigami", "kachou_fuugetsu", "花鸟卷", (400, 628), (370, 560, 60, 110), 0.95, star=1)])
        b.sync_board_stars({4: 1, 6: 1})
        self.assertLessEqual(b.copies_owned("kachou_fuugetsu"), 2)
        self.assertEqual(b.star_by_unit["kachou_fuugetsu"], 1)
        self.assertGreater(b.score_shop_card(ShopCard(2, "kachou_fuugetsu", "花鸟卷", 3, (990, 155))), 100.0)

        # 3) Same-round non-shop tens-clip (R13 52 -> 5 in Step C) MUST be rejected!
        b.update_hud(round_no=13, gold=52, level=6, hp=68, in_shop=False)
        b.update_hud(round_no=13, gold=5, level=6, hp=68, in_shop=False)
        self.assertEqual(b.gold, 52)

        # 4) R21 Boss round off-comp synergy-completer MUST NOT buy hououka/kaku!
        b_boss = ChessBrain("hanshuang", policy_mode="rule")
        b_boss.update_hud(round_no=21, gold=37, level=8, hp=45)
        b_boss.update_observed_bonds({"寒霜": 4, "易形": 3})
        self.assertLess(b_boss.score_shop_card(ShopCard(3, "hououka", "凤凰火", 2, (800, 155))), 0.0)
        self.assertLess(b_boss.score_shop_card(ShopCard(5, "kaku", "觉", 1, (440, 155))), 0.0)

        # 5) Zero-match tie-breaker in choose_opening_playbook rotates across un-cleared lineups by fewest recent games!
        cleared = {"arakawa", "dajiangshan", "haiguo", "huyao", "liuhuo", "mingfu", "qijiaoshan"}
        pb_rot1 = choose_opening_playbook(
            ["yamawaro"], ["kappa", "hakurou"],
            exclude_lineups=cleared,
            recent_counts={"hanshuang": 6, "pinganjing": 2, "liudao": 0},
        )
        self.assertEqual(pb_rot1.key, "liudao")
        pb_rot2 = choose_opening_playbook(
            ["yamawaro"], ["kappa", "hakurou"],
            exclude_lineups=cleared,
            recent_counts={"hanshuang": 6, "pinganjing": 1, "liudao": 2},
        )
        self.assertEqual(pb_rot2.key, "pinganjing")
        # Real opening hit STILL beats recent_counts rotation!
        pb_hit = choose_opening_playbook(
            ["yuki_douji"], ["yuki_onna"],
            exclude_lineups=cleared,
            recent_counts={"hanshuang": 6, "pinganjing": 0, "liudao": 0},
        )
        self.assertEqual(pb_hit.key, "hanshuang")

    def test_v83_swap_protects_5cost_and_2star_hanshuang_p1_and_early_gold_spike(self) -> None:
        # 1) plan_worker_swap MUST prioritize 5-cost main_dps (yuki_gozen) over 3/4-cost bench units,
        #    AND MUST replace known duplicate/worker BEFORE blindly recalling an untracked slot (bf5d9e R20 fix!).
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=20, gold=12, level=8, hp=36)
        b.record_deploy("umi_no_Chou", 1, star=1, allow_duplicate=True)
        b.record_deploy("umi_no_Chou", 12, star=1, allow_duplicate=True)
        b.record_deploy("yuki_douji", 11, star=2)
        b.record_deploy("keisei_chihime", 2, star=2)
        b.record_deploy("yuki_onna", 3, star=1)
        b.update_observed_bonds({"寒霜": 5, "强体": 4, "雪巫女": 1})
        hand = [
            HandCard("shikigami", "fuu_youkunn", "封阳君", (400, 628), (370, 560, 60, 110), 0.95, star=1),
            HandCard("shikigami", "yuki_gozen", "雪御前", (500, 628), (470, 560, 60, 110), 0.95, star=1),
        ]
        # Slot 7 is untracked 1* (e.g. auto-deployed unit); duplicate umi_no_Chou on slot 1/12 MUST swap out first!
        sw = b.plan_worker_swap(hand, observed_stars={1: 1, 2: 2, 3: 1, 7: 1, 11: 2, 12: 1})
        self.assertIsNotNone(sw)
        old_sl, new_c, _ = sw
        self.assertEqual(new_c.name, "yuki_gozen")
        self.assertIn(old_sl, (1, 12))

        # 2) In liudao (fcd11f R22 fix!), swapping in 2* kumon_fuken_gaku MUST prefer dropping 1* miketsu
        #    instead of 2* shiki!
        b2 = ChessBrain("liudao", policy_mode="rule")
        b2.update_hud(round_no=22, gold=12, level=8, hp=13)
        b2.record_deploy("gashadokuro", 5, star=2)
        b2.record_deploy("omoikane", 2, star=2)
        b2.record_deploy("korouka", 1, star=2)
        b2.record_deploy("taira_no_masakado", 6, star=2)
        b2.record_deploy("kappa", 7, is_worker=True, star=1)
        b2.record_deploy("miketsu", 3, star=1)
        b2.record_deploy("tsukuyomi", 8, star=2)
        b2.record_deploy("yume_san_byakuzou", 9, star=1)
        hand2 = [HandCard("shikigami", "kumon_fuken_gaku", "云间不见岳", (400, 628), (370, 560, 60, 110), 0.95, star=2)]
        sw2 = b2.plan_worker_swap(hand2, observed_stars={1: 2, 2: 2, 3: 1, 5: 2, 6: 2, 7: 1, 8: 2, 9: 1})
        self.assertIsNotNone(sw2)
        self.assertNotEqual(sw2[0], 8)  # NEVER drop 2* tsukuyomi when 1* worker sits on board!
        self.assertEqual(sw2[0], 7)

        # 3) Hanshuang at 5/6 寒霜 (all 5 non-5-cost 寒霜 already online!) MUST buy 4g aoandon & 3g kachou_fuugetsu
        #    (fixes 898580 R19 skipping 3x aoandon in one round!)
        b3 = ChessBrain("hanshuang", policy_mode="rule")
        b3.update_hud(round_no=19, gold=38, level=8, hp=46)
        for sl, rom in ((1, "yuki_douji"), (3, "yuki_onna"), (4, "fuu_youkunn"), (5, "zenhyou_setsunajo"), (6, "keisei_chihime")):
            b3.record_deploy(rom, sl, star=1)
        b3.update_observed_bonds({"寒霜": 5, "强体": 3})
        self.assertGreater(b3.score_shop_card(ShopCard(1, "aoandon", "青行灯", 4, (1180, 155))), 50.0)
        self.assertGreater(b3.score_shop_card(ShopCard(2, "kachou_fuugetsu", "花鸟卷", 3, (990, 155))), 50.0)
        # Weak Lv8 board at R19 HP<=48 with full board stuck below 4 primary bond drops reserve to 10g to stabilize!
        b3.observed_board_count = 8
        b3.board.pop(4, None)
        b3.board.pop(5, None)
        b3.update_observed_bonds({"寒霜": 3, "强体": 2})
        self.assertEqual(b3.gold_reserve(), 10)

        # 4) Early R01-R03 bogus gold OCR spike (2 -> 50 in fcd11f R02) MUST be rejected!
        b4 = ChessBrain("liudao", policy_mode="rule")
        b4.update_hud(round_no=1, gold=2, level=1, hp=100)
        b4.update_hud(round_no=2, gold=50, level=2, hp=100, in_shop=False)
        self.assertEqual(b4.gold, 2)

    def test_v84_never_sell_lineup_cards_front_row_and_rgb_snow_star(self) -> None:
        # 1) Selected-lineup cards (e.g. fuu_youkunn / kachou_fuugetsu / kingyohime) MUST NEVER be sold
        #    at urgent (7/8) bench, NEVER sold for +1g interest, and NEVER sold when not yet 2* on board!
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=19, gold=29, level=8, hp=44)
        b.record_deploy("fuu_youkunn", 4, star=1)
        b.record_deploy("kachou_fuugetsu", 7, star=1)
        b.record_deploy("yuki_onna", 3, star=1)
        hand_7 = [
            HandCard("shikigami", "fuu_youkunn", "封阳君", (200, 628), (170, 573, 60, 110), 0.96, star=1),
            HandCard("shikigami", "kachou_fuugetsu", "花鸟卷", (300, 628), (270, 573, 60, 110), 0.96, star=1),
            HandCard("shikigami", "yuki_onna", "雪女", (400, 628), (370, 573, 60, 110), 0.96, star=1),
            HandCard("shikigami", "keisei_chihime", "鲸汐千姬", (500, 628), (470, 573, 60, 110), 0.96, star=1),
            HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (600, 628), (570, 573, 60, 110), 0.96, star=1),
            HandCard("shikigami", "zenhyou_setsunajo", "禅冰雪女", (700, 628), (670, 573, 60, 110), 0.96, star=1),
            HandCard("shikigami", "aoandon", "青行灯", (800, 628), (770, 573, 60, 110), 0.96, star=1),
        ]
        b.sync_hand(hand_7)
        self.assertEqual(b.plan_bench_sells(hand_7, urgent=True), [])
        b.round_no = 11
        self.assertEqual(b.plan_interest_sells(hand_7), [])
        # Low-confidence false-positive off-comp match (score=0.79) MUST NOT be sold!
        low_conf = [HandCard("shikigami", "shiki", "季", (685, 628), (660, 573, 60, 110), 0.79, star=1)]
        b.round_no = 20
        self.assertEqual(b.plan_bench_sells(low_conf, urgent=False), [])

        # 2) Front-row / back-row layout audit: 灵海蝶 (umi_no_Chou in haiguo) & 梦山白藏主 (hanshuang) MUST be front row (odd slot),
        #    雪御前 (yuki_gozen) / 月读 / 言灵 MUST be back row (even slot), 季 (shiki) front row!
        pb_hs = PLAYBOOKS["hanshuang"]
        self.assertEqual(PLAYBOOKS["haiguo"].unit_map["umi_no_Chou"].position % 2, 1)
        self.assertEqual(pb_hs.unit_map["yume_san_byakuzou"].position % 2, 1)
        self.assertEqual(pb_hs.unit_map["yuki_gozen"].position % 2, 0)
        self.assertTrue(pb_hs.unit_map["yuki_gozen"].chase_3star)
        self.assertEqual(PLAYBOOKS["liudao"].unit_map["gashadokuro"].position % 2, 1)
        self.assertEqual(PLAYBOOKS["qijiaoshan"].unit_map["kotodama"].position % 2, 0)

        # 3) Real snowy-floor screenshot check (ef1039_r20.png): 1* 雪女 on snow MUST read star=1 (NOT 2*)
        #    and empty snow at x~1000 MUST NOT produce phantom shiki/kumon hits!
        from pathlib import Path
        snow_shot = Path(r"F:\tomoe-ai\data\chess_pro\shots\20261205_094305_auto_ef1039_r20.png")
        if snow_shot.is_file():
            import cv2
            v = ChessVision()
            rgb = cv2.cvtColor(cv2.imread(str(snow_shot)), cv2.COLOR_BGR2RGB)
            hc = v.scan_hand(rgb, scan_badges=False)
            shiki_found = {c.name: c.star for c in hc if c.kind == "shikigami"}
            self.assertEqual(shiki_found, {"fuu_youkunn": 1, "yuki_onna": 1})

    def test_v85_soul_emblem_sell_guard_hyakki_lock_and_r15_spike(self) -> None:
        from pathlib import Path
        import cv2
        import numpy as np
        from chess_pro.runner import LiveChessRunner

        # 1) Pixel-level soul/emblem vs shikigami guard on REAL live screenshots (50x-300x separation)
        v = ChessVision()
        for fn in (
            "20261205_110050_auto_66c11b_r5.png",
            "20261205_103623_auto_ae596a_r5.png",
            "20261205_101843_auto_4d52ba_r20.png",
            "20261205_110050_auto_66c11b_specifics_r19_s12.png",
        ):
            p = Path(r"F:\tomoe-ai\data\chess_pro\shots") / fn
            if p.is_file():
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                hc = v.scan_hand(rgb, scan_badges=True)
                for c in hc:
                    if c.kind in ("soul", "emblem"):
                        self.assertTrue(
                            v.is_non_shikigami_hand_card(rgb, c.xy[0]),
                            f"Expected soul/emblem {c.name} in {fn} to trigger non-shikigami guard",
                        )
                    elif c.kind == "shikigami":
                        self.assertFalse(
                            v.is_non_shikigami_hand_card(rgb, c.xy[0]),
                            f"Expected shikigami {c.name} in {fn} NOT to trigger non-shikigami guard",
                        )

        # 2) _safe_sell_hand_card MUST refuse souls, emblems, overlapping x-slots & sliding cards,
        #    and MUST call sell_arc_drag (upward lift) on valid settled shikigami!
        class _DummyDev:
            def __init__(self, frame):
                self.frame = frame
                self.arc_calls = []
                self.drag_calls = []

            def screenshot(self):
                return self.frame

            def tap(self, *args, **kwargs):
                pass

            def sell_arc_drag(self, p1, p2, **kwargs):
                self.arc_calls.append((p1, p2))

            def press_and_drag(self, p1, p2, **kwargs):
                self.drag_calls.append((p1, p2))

        class _DummyVision:
            def __init__(self, hand_seq, non_shiki_xs=()):
                self.hand_seq = list(hand_seq)
                self.non_shiki_xs = set(non_shiki_xs)
                self.idx = 0
                self.store_shiki = {}
                self.store_shiki_half = {}
                self.hand_shiki_left_half = {}
                self.hand_shiki_left_rgb = {}

            def is_specifics_open(self, rgb):
                return False

            def scan_hand(self, rgb, scan_badges=True):
                assert scan_badges is True, "Sell path MUST always use scan_badges=True!"
                out = self.hand_seq[min(self.idx, len(self.hand_seq) - 1)]
                self.idx += 1
                return out

            def is_non_shikigami_hand_card(self, rgb, cx):
                return any(abs(cx - nx) <= 20 for nx in self.non_shiki_xs)

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        b_sell = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        # 2a: Reject non-shikigami card directly
        dev0 = _DummyDev(blank)
        r0 = LiveChessRunner(dev0, _DummyVision([[]]), debug_shots=False, device_leased=True)
        soul_card = HandCard("soul", "shanghunniao", "伤魂鸟", (505, 620), (470, 565, 70, 110), 0.99, star=1)
        ok, _, _ = r0._safe_sell_hand_card("test", b_sell, soul_card)
        self.assertFalse(ok)
        self.assertEqual(len(dev0.arc_calls), 0)

        # 2b: Reject if a soul/emblem sits near fresh_xy[0] or pixel guard triggers!
        shiki_at_505 = HandCard("shikigami", "kaku", "觉", (505, 628), (470, 573, 60, 110), 0.98, star=1)
        emblem_at_510 = HandCard("emblem", "平安京纹章", "平安京纹章", (510, 640), (475, 575, 70, 110), 0.99, star=1)
        dev1 = _DummyDev(blank)
        r1 = LiveChessRunner(dev1, _DummyVision([[shiki_at_505, emblem_at_510]]), debug_shots=False, device_leased=True)
        ok1, _, _ = r1._safe_sell_hand_card("test", b_sell, shiki_at_505)
        self.assertFalse(ok1)
        self.assertEqual(len(dev1.arc_calls), 0)

        # 2c: Valid settled shikigami uses sell_arc_drag and verifies removal!
        shiki_at_796 = HandCard("shikigami", "kaku", "觉", (796, 628), (760, 573, 60, 110), 0.98, star=1)
        dev2 = _DummyDev(blank)
        r2 = LiveChessRunner(dev2, _DummyVision([[shiki_at_796], []]), debug_shots=False, device_leased=True)
        ok2, after2, _ = r2._safe_sell_hand_card("test", b_sell, shiki_at_796)
        self.assertTrue(ok2)
        self.assertEqual(len(dev2.arc_calls), 1)
        self.assertEqual(dev2.arc_calls[0][0], (796, 628))

        # 3) Hyakki avatar padlock detection: locked -> False, unlocked -> True, ambiguous gold -> wait!
        if v._hyakki_lock_gray is not None:
            orig_ocr = v.ocr_boxes
            try:
                v.ocr_boxes = lambda *a, **kw: []
                img = np.zeros((720, 1280, 3), dtype=np.uint8)
                # Put unique gold highlight on row 5 (y = 54 + 85*5 = 479)
                y5 = 54 + 85 * 5
                img[y5 - 5 : y5 + 5, 1120:1150] = (230, 200, 100)
                # Place real padlock artwork onto row 5 calibrated lock position (x=1170, y=y5+19)
                lh, lw = v._hyakki_lock_gray.shape[:2]
                lock_rgb = cv2.cvtColor(v._hyakki_lock_gray, cv2.COLOR_GRAY2RGB)
                img[y5 + 19 : y5 + 19 + lh, 1170 : 1170 + lw] = lock_rgb
                our_turn_locked, _ = v.scan_hyakki(img)
                self.assertFalse(our_turn_locked, "MUST NOT throw beans while our avatar's padlock is visible!")
                # Now remove the padlock -> our_turn MUST flip True immediately!
                img[y5 + 19 : y5 + 19 + lh, 1170 : 1170 + lw] = 0
                our_turn_unlocked, _ = v.scan_hyakki(img)
                self.assertTrue(our_turn_unlocked, "MUST throw beans immediately once our avatar's padlock disappears!")
            finally:
                v.ocr_boxes = orig_ocr

        # 4) Untracked 2* backline carry (e.g. 2* 妖刀姬 on slot 10) receives attack souls ahead of 1* worker!
        b_eq = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b_eq.update_hud(round_no=19, level=8, gold=10, hp=24)
        b_eq.record_deploy("kaku", 12, is_worker=True, star=1)
        hand_eq = [HandCard("soul", "shanghunniao", "伤魂鸟", (505, 620), (470, 565, 70, 110), 0.99, star=1)]
        eq_plan = b_eq.plan_soul_equips(hand_eq, observed_stars={10: 2, 12: 1})
        self.assertTrue(eq_plan and eq_plan[0][1] == 10, f"Expected untracked 2* backline slot 10, got {eq_plan}")

        # 5) Fast-8 R15 Lv7 G=68 HP=35 pushes Lv8 BEFORE free_refresh instead of bleeding with 68g!
        b_r15 = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b_r15.update_hud(round_no=15, level=7, gold=68, exp_cur=20, exp_max=48, hp=35)
        self.assertEqual(b_r15.decide_economy_action(free_refresh=1), "level_up")

    def test_v86_no_partial_lv9_drain_liudao_1tier_hp22_survival_and_live_hyakki(self) -> None:
        from pathlib import Path
        import cv2

        # 1) liudao (六道, 1-tier primary bond!) at R20 Lv8 G=50 HP=48 exp=4/66 with 5x 2* + 言灵:
        #    MUST preserve 50g reserve and NEVER pump 40g into partial Lv8->Lv9 bar (4/66 -> 44/66)!
        b_ld = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b_ld.update_hud(round_no=20, level=8, gold=50, exp_cur=4, exp_max=66, hp=48)
        b_ld.record_deploy("kotodama", 10, star=2)
        b_ld.record_deploy("ashura", 8, star=2)
        b_ld.record_deploy("shiki", 7, star=2)
        b_ld.record_deploy("jinkougyou", 11, star=2)
        b_ld.record_deploy("omoikane", 4, star=2)
        b_ld.record_deploy("aoandon", 12, star=1)
        b_ld.record_deploy("zashiki_Warashi", 2, star=1)
        b_ld.record_deploy("gashadokuro", 3, star=1)
        self.assertEqual(b_ld.gold_reserve(), 50)
        self.assertNotEqual(b_ld.decide_economy_action(free_refresh=0), "level_up")

        # 2) hanshuang R17 Lv7 HP=13 G=31 exp=12/48 with 4x 2* (53e7ae exact state):
        #    MUST roll for survival (NOT 'stop' and die holding 31g!)
        b_hs = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_hs.update_hud(round_no=17, level=7, gold=31, exp_cur=12, exp_max=48, hp=13)
        b_hs.record_deploy("yuki_douji", 7, star=2)
        b_hs.record_deploy("kachou_fuugetsu", 6, star=2)
        b_hs.record_deploy("yuki_onna", 11, star=2)
        b_hs.record_deploy("keisei_chihime", 12, star=2)
        b_hs.record_deploy("fuu_youkunn", 2, star=1)
        b_hs.record_deploy("zenhyou_setsunajo", 5, star=1)
        self.assertEqual(b_hs.decide_economy_action(free_refresh=0), "refresh")

        # 3) Live Hyakki frames: unlocked (53e7ae_hyakki_r6) -> True, locked (95c299_hyakki_r6) -> False!
        v = ChessVision()
        p_un = Path(r"F:\tomoe-ai\data\chess_pro\shots\20261205_115019_auto_53e7ae_hyakki_r6.png")
        p_lk = Path(r"F:\tomoe-ai\data\chess_pro\shots\20261205_120843_auto_95c299_hyakki_r6.png")
        if p_un.is_file():
            rgb_un = cv2.cvtColor(cv2.imread(str(p_un)), cv2.COLOR_BGR2RGB)
            self.assertTrue(v.scan_hyakki(rgb_un)[0])
        if p_lk.is_file():
            rgb_lk = cv2.cvtColor(cv2.imread(str(p_lk)), cv2.COLOR_BGR2RGB)
            self.assertFalse(v.scan_hyakki(rgb_lk)[0])

    def test_v87_lv9_finish_r24_and_midgame_antibleed_tempo(self) -> None:
        # 1) 4b9158 exact R25 state: Lv8 G=25 HP=48 exp=48/66 (gold_to_level=20), 6 平安京 + 4x 2*:
        #    MUST finish Lv9 immediately instead of rolling 25g->5g and staying Lv8 through R28!
        b_lv9 = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b_lv9.update_hud(round_no=25, level=8, gold=25, exp_cur=48, exp_max=66, hp=48)
        b_lv9.update_observed_bonds({"平安京": 6, "追击": 3})
        b_lv9.sync_board_stars({1: 2, 2: 2, 4: 2, 6: 2, 8: 1, 10: 1, 11: 1, 12: 1})
        self.assertEqual(b_lv9.level_up_floor(5), 0)
        self.assertEqual(b_lv9.decide_economy_action(free_refresh=0), "level_up")

        # 2) 7ae7bd R11 anti-bleed exact level-up: Lv5 -> Lv6 at R11 HP=57 streak=-6 G=56 exp=12/28 (gold_to_level=16):
        #    Clean exact finish down to 40g (-1g interest for 1 turn) stays on lobby tempo & saves 20+ HP!
        b_ab = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_ab.round_no = 11
        b_ab.level = 5
        b_ab.gold = 56
        b_ab.exp_cur = 12
        b_ab.exp_max = 28
        b_ab.hp = 57
        b_ab.streak = -6
        self.assertEqual(b_ab.level_up_floor(4), 40)
        self.assertEqual(b_ab.decide_economy_action(free_refresh=0), "level_up")

        # 3) R22+ Lv8 stabilized with G=28 exp=48/66 (gold_to_level=20 -> leaves 8>=8) also finishes Lv9!
        b_r22 = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b_r22.update_hud(round_no=22, level=8, gold=28, exp_cur=48, exp_max=66, hp=44)
        b_r22.record_deploy("kotodama", 10, star=2)
        b_r22.record_deploy("ashura", 8, star=2)
        b_r22.record_deploy("shiki", 7, star=2)
        b_r22.record_deploy("jinkougyou", 11, star=2)
        self.assertEqual(b_r22.decide_economy_action(free_refresh=0), "level_up")

    def test_v88_gold_ocr_survival_no_partial_lv9_protect_spell_and_fast8_chase(self) -> None:
        # 1) update_hud MUST reject 0 -> 58 same-round OCR spike in shop AND escape tens_clip trap on 2 agreeing reads!
        b_g = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b_g.update_hud(round_no=22, level=8, gold=0, hp=22, in_shop=True)
        b_g.update_hud(round_no=22, level=8, gold=58, hp=22, in_shop=True)
        self.assertEqual(b_g.gold, 0, "0 -> 58 same-round spike in shop MUST be rejected!")
        # Simulate trapped high gold (e.g. 52) followed by two agreeing real low reads (6, 6) -> escapes trap!
        b_g.gold = 52
        b_g.update_hud(round_no=22, level=8, gold=6, hp=22, in_shop=True)
        self.assertEqual(b_g.gold, 52, "First single low read still guarded against single-frame tens clip")
        b_g.update_hud(round_no=22, level=8, gold=6, hp=22, in_shop=True)
        self.assertEqual(b_g.gold, 6, "Second consecutive agreeing low read MUST sync true gold immediately!")

        # 2) c3034d R23 exact state: HP=8, Lv8, G=58, exp=4/66 (gold_to_level=64 > 58):
        #    NEVER pump unreachable partial Lv8->Lv9 EXP clicks at HP=8! Must refresh for 2* carries instead!
        b_c3 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_c3.round_no = 23
        b_c3.level = 8
        b_c3.gold = 58
        b_c3.exp_cur = 4
        b_c3.exp_max = 66
        b_c3.hp = 8
        b_c3.refreshes_this_round = 30  # Even if roll cap were reached, PRIORITY 4/fallback MUST NOT return level_up!
        self.assertNotEqual(b_c3.decide_economy_action(free_refresh=0), "level_up")
        b_c3.refreshes_this_round = 0
        self.assertEqual(b_c3.decide_economy_action(free_refresh=0), "refresh")

        # 3) _pick_protect_slot MUST skip empty slots missing from observed_stars (e.g. 53782f R22 empty slot 8!),
        #    and record_recall of a duplicate/phantom yume_san_byakuzou MUST preserve protect_equipped_once!
        b_pr = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b_pr.update_hud(round_no=22, level=8, gold=20, hp=27)
        b_pr.record_deploy("yume_san_byakuzou", 7, star=2)
        b_pr.record_deploy("tsukuyomi", 8, star=2)  # phantom on slot 8 (absent from observed_stars!)
        b_pr.record_deploy("kotodama", 10, star=2)
        slot_p = b_pr._pick_protect_slot(observed_stars={7: 2, 10: 2})
        self.assertEqual(slot_p, 10, f"Expected live occupied carry slot 10 (NOT empty slot 8), got {slot_p}")
        b_pr.protect_equipped_once = True
        b_pr.record_deploy("yume_san_byakuzou", 5, star=1, allow_duplicate=True)
        b_pr.record_recall(5)
        self.assertTrue(b_pr.protect_equipped_once, "Recalling duplicate 白藏主 while real 白藏主 stays on board keeps protect!")

        # 4) Fast-8 bench discipline (dbe581 pinganjing R21): already-2* 2-cost ubume on board while 4-cost P1
        #    youtou_hime is still 1* -> do NOT buy 4th copy of ubume and clog the 8-slot bench!
        b_pa = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b_pa.update_hud(round_no=21, level=8, gold=35, hp=22)
        b_pa.record_deploy("ubume", 8, star=2)
        b_pa.record_deploy("youtou_hime", 12, star=1)
        sc_ubume = ShopCard(1, "ubume", "姑获鸟", 2, (400, 200))
        sc_youtou = ShopCard(2, "youtou_hime", "妖刀姬", 4, (550, 200))
        self.assertLess(b_pa.score_shop_card(sc_ubume, hand_size=5), 0.0)
        self.assertGreater(b_pa.score_shop_card(sc_youtou, hand_size=5), 100.0)

    def test_v89_liudao_lv8_paper_board_roll_hanshuang_aoandon_rich_lv9_and_7of8_deploy(self) -> None:
        # 1) b86851 exact R17/R19 liudao state: Lv8 with only 1x 2* paper board -> MUST roll down (reserve <= 20 at R17, <= 10 at R19)
        #    instead of hoarding 30g and losing -40 HP in two rounds!
        b_ld = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b_ld.update_hud(round_no=17, level=8, gold=31, hp=64)
        b_ld.record_deploy("aoandon", 12, star=2)
        for sl, rom in ((1, "gashadokuro"), (3, "jinkougyou"), (4, "omoikane"), (5, "kumon_fuken_gaku"), (6, "kujaku_myoo"), (9, "yume_san_byakuzou"), (2, "zashiki_Warashi")):
            b_ld.record_deploy(rom, sl, star=1)
        self.assertLessEqual(b_ld.gold_reserve(), 20)
        self.assertEqual(b_ld.decide_economy_action(free_refresh=0), "refresh")
        b_ld.update_hud(round_no=19, level=8, gold=30, hp=45)
        self.assertEqual(b_ld.gold_reserve(), 10)
        self.assertEqual(b_ld.decide_economy_action(free_refresh=0), "refresh")

        # 2) 6e1d13 hanshuang: non-寒霜 aoandon is priority=2 (NOT P1) so it NEVER triggers 32g 3* chase at Lv8,
        #    AND 104g at R17 Lv8 HP=51 unlocks Lv9 immediately for 3x higher 5-cost 雪御前 odds!
        b_hs = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        self.assertEqual(b_hs.playbook.unit_map["aoandon"].priority, 2)
        self.assertEqual(b_hs.playbook.unit_map["kachou_fuugetsu"].priority, 2)
        self.assertEqual(PLAYBOOKS["pinganjing"].unit_map["aoandon"].priority, 1)
        b_hs.update_hud(round_no=19, level=8, gold=60, hp=45)
        b_hs.record_deploy("aoandon", 2, star=2)
        b_hs.owned_copies_ledger["aoandon"] = 4
        sc_ao = ShopCard(1, "aoandon", "青行灯", 4, (400, 200))
        self.assertLess(b_hs.score_shop_card(sc_ao, hand_size=4), 0.0)
        b_hs.update_hud(round_no=17, level=8, gold=104, exp_cur=0, exp_max=66, hp=51)
        self.assertEqual(b_hs.target_level_for_round(), 9)

        # 3) 6e1d13 R25 7/8 empty-slot fallback: if free_pop > 0 and every hand card already matches a tracked unit,
        #    plan_deployments MUST deploy the highest-star bench unit instead of fighting 7/8 down a full unit!
        b_dep = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_dep.update_hud(round_no=25, level=8, gold=5, hp=8)
        for sl, rom in ((1, "keisei_chihime"), (2, "aoandon"), (3, "fuu_youkunn"), (5, "zenhyou_setsunajo"), (6, "kingyohime"), (7, "kachou_fuugetsu"), (11, "yuki_douji")):
            b_dep.record_deploy(rom, sl, star=2)
        hand_dup = [HandCard("shikigami", "fuu_youkunn", "封阳君", (680, 628), (650, 573, 60, 110), 0.98, star=2)]
        deps = b_dep.plan_deployments(hand_dup, occupied_slots={1, 2, 3, 5, 6, 7, 11})
        self.assertEqual(len(deps), 1, f"Expected fallback deploy onto open 8th slot, got {deps}")
        self.assertEqual(deps[0][0].name, "fuu_youkunn")

    def test_v90_auto_deploy_no_merge_duplicate_stamp(self) -> None:
        from collections import Counter
        from types import SimpleNamespace
        from chess_pro.runner import LiveChessRunner

        class _StubDev:
            pass

        class _StubVis:
            store_shiki: dict = {}
            store_shiki_half: dict = {}
            store_shiki_rgb: dict = {}
            hand_shiki: dict = {}
            hand_shiki_half: dict = {}
            hand_shiki_rgb: dict = {}

        runner = LiveChessRunner(_StubDev(), _StubVis(), debug_shots=False, device_leased=True)
        b = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b.update_hud(round_no=22, level=8, gold=12, hp=23)
        b.record_deploy("yasha", 3, star=1)
        # Simulate 2 copies of yasha vanishing from hand due to 1*->2* merge onto slot 3 (NOT 2 auto-deploys!)
        runner._last_hand_shiki = Counter({"yasha": 2})
        runner._bought_since_hand = Counter()
        obs = SimpleNamespace(board_stars={3: 2, 2: 2, 7: 2}, left_bonds={})
        runner._reconcile_auto_deploys("test_v90", b, obs, [])
        yasha_slots = [sl for sl, bu in b.board.items() if bu.romaji == "yasha"]
        self.assertEqual(yasha_slots, [3], f"1*->2* merge MUST NOT stamp yasha onto extra slots: {yasha_slots}")

    def test_v91_lv9_cap_unlock_and_early_1cost_stabilizer(self) -> None:
        # 1) d27a13/b7cd03 exact R19-R21 state: Lv8 with 5x 2*, 5/6 平安京, HP=46:
        #    MUST hold 50g at R19-R20 (stop wasting gold rolling Lv8!) and smoothly push Lv9 down to 20g at R21!
        b = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b.update_hud(round_no=19, level=8, gold=38, exp_cur=10, exp_max=66, hp=46)
        b.update_observed_bonds({"平安京": 5, "追击": 2, "大江山": 2})
        b.sync_board_stars({1: 2, 2: 2, 3: 2, 4: 2, 6: 2, 8: 1, 10: 1, 12: 1})
        self.assertEqual(b.target_level_for_round(), 9)
        self.assertEqual(b.gold_reserve(), 50)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "stop")  # Save to 50g -> Lv9 instead of rolling Lv8!
        # At R21 with HP=38 and G=34 -> pushes Lv9 cleanly down to 20g!
        b.update_hud(round_no=21, level=8, gold=34, exp_cur=14, exp_max=66, hp=38)
        self.assertEqual(b.level_up_floor(13), 20)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")

        # 2) Early 1-cost pair/2* stabilizer (stops 3dd49d 0x2* 10-loss streak on liudao!):
        b_ld = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b_ld.update_hud(round_no=5, level=3, gold=24, hp=88)
        b_ld.owned_copies_ledger["kanihime"] = 2  # 1-cost off-comp pair (not in liudao early_workers!)
        sc_kani = ShopCard(1, "kanihime", "蟹姬", 1, (400, 200))
        self.assertGreater(b_ld.score_shop_card(sc_kani, hand_size=2), 100.0)

    def test_v92_anti_lv3_trap_safe_r16_lv8_and_r14_pair_protect(self) -> None:
        # 1) Anti-Lv3-trap (87b655/54f236 R08 stuck at Lv3 bleeding at HP=68): exact Lv3->Lv4 leaving >=30g (or >=40g healthy)!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=8, level=3, gold=42, exp_cur=2, exp_max=10, hp=68)
        self.assertEqual(b.level_up_floor(2), 30)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")

        # 2) Safe R16 Lv8 spike (87b655 R16 HP=29 0x2* G=50 exp=4/48 -> gold_to_level=44 leaves only 6g < 16g!):
        #    MUST NOT suicide to Lv8 with 6g and 0x2* — roll at Lv7 to stabilize first!
        b_s = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_s.round_no = 16
        b_s.level = 7
        b_s.gold = 50
        b_s.exp_cur = 4
        b_s.exp_max = 48
        b_s.hp = 29
        self.assertGreaterEqual(b_s.level_up_floor(11), 16)
        self.assertNotEqual(b_s.decide_economy_action(free_refresh=0), "level_up")

        # 3) R13-R14 2-copy stabilizer pair protection when n_2star < 3 (87b655 sold 2x kappa & 2x kanihime!):
        b_p = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_p.update_hud(round_no=14, level=6, gold=50, hp=52)
        h_pairs = [
            HandCard("shikigami", "kappa", "河童", (400, 628), (370, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "kappa", "河童", (480, 628), (450, 573, 60, 110), 0.98, star=1),
        ]
        b_p.sync_hand(h_pairs)
        self.assertEqual(b_p.plan_bench_sells(h_pairs, urgent=False), [])

    def test_v93_liudao_focused_roster_and_9card_p1_carry_protection(self) -> None:
        # 1) At Lv8 with tight bench (>=6 cards), fast8 skips brand-new P2 2-3 cost fillers (e.g. kujira/jinkougyou in pinganjing)
        #    while keeping them available as midgame bridges in R05-R16!
        b = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b.update_hud(round_no=10, level=5, gold=54, hp=75)
        sc_p2 = ShopCard(1, "jinkougyou", "寻香行", 4, (400, 200))
        self.assertGreater(b.score_shop_card(sc_p2, hand_size=3), 50.0)
        b.update_hud(round_no=21, level=8, gold=30, hp=30)
        self.assertLess(b.score_shop_card(sc_p2, hand_size=6), 0.0)
        # 2) On 9-card chest overflow, off-comp / low-cost units sell BEFORE 4/5-cost P1 carries (kotodama/tsukuyomi/kumon)!
        b2 = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b2.update_hud(round_no=23, level=8, gold=14, hp=14)
        hand9 = [
            HandCard("shikigami", "kumon_fuken_gaku", "云间不见岳", (300, 628), (270, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "kumon_fuken_gaku", "云间不见岳", (370, 628), (340, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "kotodama", "言灵", (440, 628), (410, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "tsukuyomi", "月读", (510, 628), (480, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "zashiki_Warashi", "座敷童子", (580, 628), (550, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "shiki", "季", (650, 628), (620, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "taira_no_masakado", "平将门", (720, 628), (690, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (790, 628), (760, 573, 60, 110), 0.98, star=1),
            HandCard("soul", "wangliangzhixia", "魍魉之匣", (220, 620), (190, 565, 60, 110), 0.98, star=1),
        ]
        b2.sync_hand(hand9)
        sells = b2.plan_bench_sells(hand9, urgent=True)
        self.assertTrue(sells and sells[0].name in ("zashiki_Warashi", "shiki"), f"Expected off-comp first, got {[c.name for c in sells]}")

    def test_v95_one_click_exact_level_finish_and_duplicate_deploy_preserve(self) -> None:
        # 1) R11 1-click exact finish to Lv6 at 50-51g (fb7f14/8df9d2/784869 R11 stopped 1 click short at 51g!):
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=11, level=5, gold=51, exp_cur=14, exp_max=18, hp=68)
        self.assertEqual(b.level_up_floor(1), 47)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")
        #    When 2 clicks (6g) away at 51g healthy, STILL respects strict 50g interest line!
        b.update_hud(round_no=11, level=5, gold=51, exp_cur=10, exp_max=18, hp=68)
        self.assertEqual(b.level_up_floor(2), 50)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "stop")

        # 2) Deploying a duplicate filler with allow_duplicate=True (fb7f14 R20 yuki_douji on slot 11)
        #    NEVER deletes the existing equipped 2* copy on slot 6 from brain.board!
        b.record_deploy("yuki_douji", 6, is_worker=False, star=2)
        b.record_soul_equipped(6, "poshi")
        b.record_deploy("yuki_douji", 11, is_worker=False, star=1, allow_duplicate=True)
        self.assertIn(6, b.board)
        self.assertIn(11, b.board)
        self.assertEqual(b.board[6].star, 2)
        self.assertIn("poshi", b.board[6].souls)

    def test_v96_reroll7_slowroll_lv8_spike_and_r09_9g_lv3_escape(self) -> None:
        # 1) reroll7 (以伞为剑, fixes b43cc4): slow-rolls at Lv7 during R15-R18, then cleanly spikes Lv8 at R19!
        b = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b.record_grigri_picked("以伞为剑")
        b.update_hud(round_no=17, level=7, gold=56, exp_cur=0, exp_max=48, hp=52)
        self.assertEqual(b.effective_archetype(), "reroll7")
        self.assertEqual(b.target_level_for_round(), 7)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "refresh")
        b.update_hud(round_no=19, level=7, gold=62, exp_cur=16, exp_max=48, hp=52)
        self.assertEqual(b.target_level_for_round(), 8)
        self.assertEqual(b.level_up_floor(8), 30)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")

        # 2) R09 Lv3 escape with 0/10 EXP (3 clicks = 9g, fixes b118fb R09 HP=66 G=48 staying stuck at Lv3!):
        b2 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b2.update_hud(round_no=9, level=3, gold=48, exp_cur=0, exp_max=10, hp=66)
        self.assertEqual(b2.level_up_floor(3), 30)
        self.assertEqual(b2.decide_economy_action(free_refresh=0), "level_up")

    def test_v97_merge_roll_reopens_shop_after_8card_recovery(self) -> None:
        # Regression for da81fa R19-21 / 5f1a78 R22 / 5004af R22-23: when hand_size_est>=8 triggers
        # _do_board_management (which closes shop) and hand remains 8/8 with near_upgrade_units(),
        # runner MUST call ensure_shop_state(want_open=True) BEFORE tapping REFRESH_XY!
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        actions: list[tuple[str, object]] = []
        r = LiveChessRunner.__new__(LiveChessRunner)
        r._round_bench_recoveries = 0
        r._round_carry_sell_recoveries = 0
        r._bought_since_hand = Counter()
        r._log_event = lambda *a, **kw: None
        r._maybe_cache_s4_template = lambda *a, **kw: None
        r._handle_wanted_invite = lambda rgb, **kw: (False, rgb)
        shop_open = [False]

        def fake_ensure(want_open: bool, max_tries: int = 3) -> bool:
            shop_open[0] = want_open
            actions.append(("ensure_shop", want_open))
            return True

        def fake_board_mgmt(*a, **kw):
            shop_open[0] = False
            actions.append(("board_mgmt_close", True))
            return [HandCard("shikigami", "fuu_youkunn", "封阳君", (200 + i * 70, 628), (170 + i * 70, 573, 60, 110), 0.99, star=1) for i in range(8)]

        class _StubDev:
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                actions.append(("tap", (x, y, shop_open[0])))

        iters = [0]
        class _StubVis:
            def is_shop_open(self, rgb):
                return shop_open[0]
            def is_game_over(self, rgb):
                return False
            def is_grigri_visible(self, rgb):
                return False
            def read_round_mode_time(self, rgb):
                iters[0] += 1
                # Allow 1st iter (triggers recovery + reopen + refresh) and 2nd iter (proves shop stayed open!)
                return (19, "备", 18 if iters[0] <= 2 else 3)
            def read_gold(self, rgb):
                return 41 if iters[0] <= 1 else 39
            def read_level(self, rgb):
                return 8
            def read_exp(self, rgb):
                return (0, 66)
            def read_free_refresh(self, rgb):
                return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                u = "kaoru" if iters[0] <= 1 else "kappa"
                return [ShopCard(i + 1, u, u, 1, (300 + i * 140, 200)) for i in range(5)]

        r.device = _StubDev()
        r.vision = _StubVis()
        r.ensure_shop_state = fake_ensure
        r._do_board_management = fake_board_mgmt

        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=19, level=8, gold=41, exp_cur=0, exp_max=66, hp=34)
        b.owned_copies_ledger["fuu_youkunn"] = 2
        r._do_shop_and_economy("test_v97", b, phase_mode="备", min_rem_s=4, hand_size_est=8)

        refresh_taps = [a for a in actions if a[0] == "tap" and a[1][:2] == REFRESH_XY]
        self.assertGreaterEqual(len(refresh_taps), 1, f"Expected REFRESH_XY tap, actions={actions}")
        self.assertTrue(refresh_taps[0][1][2], f"Shop MUST be OPEN when tapping REFRESH_XY! actions={actions}")

    def test_v98_grigri_final_pick_never_taps_blank_and_liudao_yinian_masakado(self) -> None:
        # 1) Regression for ebc0eb R10 43s Grigri loop: after 2 refreshes, _handle_grigri MUST pick the highest-scored
        #    valid Chinese card ('蓝调·贰'), NEVER the worst/blank card '_' returned by choose_grigri_action('refresh')!
        import numpy as np
        from chess_pro.runner import LiveChessRunner
        from chess_pro.vision import GrigriOption

        taps: list[tuple[int, int]] = []
        r = LiveChessRunner.__new__(LiveChessRunner)
        r._log_event = lambda *a, **kw: None
        opts = [
            GrigriOption(1, "silver", "蓝调·贰", "蓝调·贰", (330, 360), (330, 560), 1),
            GrigriOption(2, "silver", "_", "_", (640, 360), (640, 560), 1),
            GrigriOption(3, "silver", "神赐符咒", "神赐符咒", (950, 360), (950, 560), 1),
        ]

        class _StubDev:
            def screenshot(self):
                return np.full((720, 1280, 3), 120, dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                taps.append((x, y))

        class _StubVis:
            def is_grigri_visible(self, rgb):
                return True
            def scan_grigri(self, rgb):
                return opts

        r.device = _StubDev()
        r.vision = _StubVis()
        b = ChessBrain(lineup_key="liudao", policy_mode="rule")
        b.update_hud(round_no=10, level=5, gold=50, hp=60)
        r._handle_grigri("test_v98", b, np.full((720, 1280, 3), 120, dtype=np.uint8))
        self.assertNotEqual(b.grigris_picked[-1], "_")
        self.assertIn(b.grigris_picked[-1], ("蓝调·贰", "神赐符咒"))
        self.assertNotEqual(taps[-1], (640, 360))

        # 2) Upgraded liudao playbook: primary_bond='遗念' + 1-cost korouka bridge + 5-cost 平将门 + 六道朱印 high priority!
        pb = PLAYBOOKS["liudao"]
        self.assertEqual(pb.primary_bond, "遗念")
        self.assertIn("korouka", pb.unit_map)
        self.assertIn("taira_no_masakado", pb.unit_map)
        from chess_pro.catalog import score_grigri
        self.assertGreaterEqual(score_grigri("六道朱印", "gold", pb, 4), 90.0)
        self.assertGreaterEqual(score_grigri("遗念纹章", "gold", pb, 10), 98.0)

    def test_v100_p2_3cost_soul_strip_for_5cost_carry_and_hanshuang_lv8_prim_guard(self) -> None:
        # 1) Regression for 08a0a4 R22: 2* kingyohime (3-cost P2) holding 破势+网切 MUST be stripped
        #    at Lv8 so 0-soul 5-cost P1 carry 雪御前 (yuki_gozen) / 4-cost 蝉冰雪女 receives BiS DPS souls!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=20, level=8, gold=10, hp=30)
        b.record_deploy("kingyohime", 8, is_worker=False, star=2)
        b.record_soul_equipped(8, "poshi")
        b.record_soul_equipped(8, "wangqie")
        b.record_deploy("yuki_gozen", 10, is_worker=False, star=1)
        self.assertIn(8, b.plan_soul_strips(observed_stars={8: 2, 10: 1}))

        # 2) Regression for eca713 R19: 5x 2* workers with only 寒霜=2 at R19 Lv8 HP=49 MUST NOT
        #    trigger lv8_econ_ready (hold 50g) — keep reserve <= 30g to roll for 6/6 寒霜!
        b2 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b2.update_hud(round_no=19, level=8, gold=40, hp=49)
        b2.update_observed_bonds({"寒霜": 2, "追击": 2, "强体": 2, "七角山": 2})
        b2.sync_board_stars({1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1})
        self.assertLessEqual(b2.gold_reserve(), 30)

    def test_v101_hanshuang_r17_lv8_20g_spike_and_no_early_2star_direct_sell(self) -> None:
        # 1) Regression for d3aa59/eca713 R17: hanshuang at Lv7 with 52g & 7 clicks (28g -> 24g left >= 20g)
        #    MUST spike Lv8 at R17 instead of sitting at Lv7 until R19 (verified HS40 Top-2 45%->47.5%, 1st 27.5%->32.5%)!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=17, level=7, gold=52, exp_cur=20, exp_max=48, hp=44)
        self.assertEqual(b.level_up_floor(7), 20)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")

        # 2) Regression for 566e28 R03/R07: plan_worker_swap MUST NOT direct-sell a 2* early tank (yamawaro/kanihime)!
        b2 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b2.update_hud(round_no=7, level=3, gold=30, hp=90)
        b2.record_deploy("kanihime", 7, is_worker=True, star=2)
        h = [HandCard("shikigami", "yuki_douji", "雪童子", (500, 628), (470, 573, 60, 110), 0.98, star=1)]
        sw = b2.plan_worker_swap(h, observed_stars={7: 2})
        if sw is not None:
            self.assertFalse(sw[2], "Must recall 2* early tank to bench rather than direct-selling it!")

    def test_v102_33ad04_no_lv9_p3_lowcost_buy_no_prim_over_prim_swap_and_5cost_overflow_protect(self) -> None:
        # 1) Regression for 33ad04 R28 Lv9: NEVER buy brand-new 2-cost P3 umi_no_Chou at Lv8/Lv9 even with hand<6!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=28, level=9, gold=14, hp=32)
        sc_umi = ShopCard(3, "umi_no_Chou", "灵海蝶", 2, (600, 200))
        self.assertLess(b.score_shop_card(sc_umi, hand_size=4), 0.0)

        # 2) Regression for 33ad04 R25: when 寒霜=5 (<6), swapping in 雪御前 MUST NOT recall another unique 寒霜
        #    unit (鲸汐千姬 on slot 5) — must replace non-寒霜 unit (e.g. 花鸟卷 on slot 12) to hit 6/6 寒霜!
        b2 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b2.update_hud(round_no=25, level=9, gold=10, hp=68)
        b2.record_deploy("keisei_chihime", 5, is_worker=False, star=1)
        b2.record_deploy("kachou_fuugetsu", 12, is_worker=False, star=2)
        b2.update_observed_bonds({"寒霜": 5, "易形": 3, "强体": 2, "追击": 2})
        h_yg = [HandCard("shikigami", "yuki_gozen", "雪御前", (500, 628), (470, 573, 60, 110), 0.99, star=1)]
        sw = b2.plan_worker_swap(h_yg, observed_stars={5: 1, 12: 2})
        self.assertIsNotNone(sw)
        self.assertEqual(sw[0], 12)

        # 3) Regression for 33ad04 R26: on 9-card chest overflow, 1-3 cost fillers sell BEFORE 5-cost 言灵/雪御前!
        b3 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b3.update_hud(round_no=26, level=9, gold=12, hp=48)
        hand9 = [
            HandCard("shikigami", "kotodama", "言灵", (200, 628), (170, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "yuki_gozen", "雪御前", (280, 628), (250, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "zenhyou_setsunajo", "蝉冰雪女", (360, 628), (330, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "fuu_youkunn", "封阳君", (440, 628), (410, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "kachou_fuugetsu", "花鸟卷", (520, 628), (490, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (600, 628), (570, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "yuki_onna", "雪女", (680, 628), (650, 573, 60, 110), 0.98, star=1),
            HandCard("shikigami", "keisei_chihime", "鲸汐千姬", (760, 628), (730, 573, 60, 110), 0.98, star=1),
            HandCard("soul", "poshi", "破势", (840, 620), (810, 565, 60, 110), 0.98, star=1),
        ]
        b3.sync_hand(hand9)
        sells = b3.plan_bench_sells(hand9, urgent=True)
        self.assertTrue(sells and sells[0].name in ("kachou_fuugetsu", "yuki_onna"), f"Got {[c.name for c in sells]}")

    def test_v103_step_c_prep_budget_and_carry_soul_strip(self) -> None:
        # 1) Regression for 47ef27 R22-R23: 2* 雪女 (2-cost P1 tank) wearing mismatched 狂骨 (attack soul!)
        #    MUST be returned by plan_soul_strips when 2* 雪御前 (5-cost P1 main_dps) sits on board with 0 souls!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=22, level=8, gold=10, hp=30)
        b.record_deploy("yuki_gozen", 8, is_worker=False, star=2)
        b.record_deploy("yuki_onna", 9, is_worker=False, star=2)
        b.record_soul_equipped(9, "kuanggu")
        b.record_soul_equipped(9, "bangjing")
        b.record_deploy("yuki_douji", 11, is_worker=False, star=1)
        b.record_soul_equipped(11, "zhaocaimao")
        strips = b.plan_soul_strips(observed_stars={8: 2, 9: 2, 11: 1})
        self.assertIn(9, strips, f"Expected 2* yuki_onna with mismatched kuanggu in strips, got {strips}")
        self.assertIn(11, strips, f"Expected 1* yuki_douji in strips, got {strips}")

        #    When 2* 雪御前 ALREADY has 1 soul AND 2* 雪女 only wears a proper tank soul (bangjing), do NOT strip 雪女!
        b2 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b2.update_hud(round_no=22, level=8, gold=10, hp=30)
        b2.record_deploy("yuki_gozen", 8, is_worker=False, star=2)
        b2.record_soul_equipped(8, "poshi")
        b2.record_deploy("yuki_onna", 9, is_worker=False, star=2)
        b2.record_soul_equipped(9, "bangjing")
        self.assertNotIn(9, b2.plan_soul_strips(observed_stars={8: 2, 9: 2}))

        # 2) Regression for 644e0c R17/R19 & 47ef27 R19/R22/R23: Step B MUST stop BOTH refresh AND free_refresh
        #    at rem <= 10 for R12+ so Step C has >= 10s to finish swaps & soul strips before combat starts!
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        taps: list[tuple[int, int]] = []
        r = LiveChessRunner.__new__(LiveChessRunner)
        r._round_bench_recoveries = 0
        r._round_carry_sell_recoveries = 0
        r._bought_since_hand = Counter()
        r._log_event = lambda *a, **kw: None
        r._maybe_cache_s4_template = lambda *a, **kw: None
        r._handle_wanted_invite = lambda rgb, **kw: (False, rgb)
        r.ensure_shop_state = lambda want_open, max_tries=3: True

        class _StubDev103:
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                taps.append((x, y))

        class _StubVis103:
            def is_shop_open(self, rgb):
                return True
            def is_game_over(self, rgb):
                return False
            def is_grigri_visible(self, rgb):
                return False
            def read_round_mode_time(self, rgb):
                return (19, "备", 9)  # rem=9 <= 10 -> MUST NOT refresh or free_refresh!
            def read_gold(self, rgb):
                return 28
            def read_level(self, rgb):
                return 8
            def read_exp(self, rgb):
                return (0, 66)
            def read_free_refresh(self, rgb):
                return 3
            def scan_shop(self, rgb, ocr_unknowns=True):
                return [ShopCard(i + 1, "kaoru", "薰", 1, (300 + i * 140, 200)) for i in range(5)]

        r.device = _StubDev103()
        r.vision = _StubVis103()
        b3 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b3.update_hud(round_no=19, level=8, gold=28, exp_cur=0, exp_max=66, hp=35)
        r._do_shop_and_economy("test_v103", b3, phase_mode="备", min_rem_s=7, hand_size_est=5)
        self.assertNotIn(REFRESH_XY, taps, f"free_refresh/refresh MUST stop at rem<=10 (R12+)! taps={taps}")

    def test_v104_hanshuang_6hs_4guihuo_and_critical_hp_rolldown(self) -> None:
        # 1) 100-seed verified V4 hanshuang (6寒霜 + 4鬼火 + 守护之印护雪御前):
        pb = PLAYBOOKS["hanshuang"]
        self.assertEqual(pb.hakuzosu_protect_pos, 10)
        self.assertIn("yume_san_byakuzou", pb.unit_map)
        self.assertIn("kotodama", pb.unit_map)
        self.assertNotIn("umi_no_Chou", pb.unit_map)
        guihuo_units = [u.romaji for u in pb.units if "鬼火" in UNIT_BY_ROMAJI[u.romaji].bonds]
        self.assertGreaterEqual(len(guihuo_units), 4, f"Expected 4鬼火 cap, got {guihuo_units}")

        # 2) Regression for 8f5e17 R16 (15 HP with 54g): critical-HP big rolldown MUST keep rolling at rem=8 (>6)!
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        taps: list[tuple[int, int]] = []
        r = LiveChessRunner.__new__(LiveChessRunner)
        r._round_bench_recoveries = 0
        r._round_carry_sell_recoveries = 0
        r._bought_since_hand = Counter()
        r._log_event = lambda *a, **kw: None
        r._maybe_cache_s4_template = lambda *a, **kw: None
        r._handle_wanted_invite = lambda rgb, **kw: (False, rgb)
        r.ensure_shop_state = lambda want_open, max_tries=3: True

        iters = [0]
        class _StubDev104:
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                taps.append((x, y))

        class _StubVis104:
            def is_shop_open(self, rgb):
                return True
            def is_game_over(self, rgb):
                return False
            def is_grigri_visible(self, rgb):
                return False
            def read_round_mode_time(self, rgb):
                iters[0] += 1
                return (16, "备", 8 if iters[0] <= 1 else 5)
            def read_gold(self, rgb):
                return 54 if iters[0] <= 1 else 52
            def read_level(self, rgb):
                return 8
            def read_exp(self, rgb):
                return (0, 66)
            def read_free_refresh(self, rgb):
                return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                u = "kaoru" if iters[0] <= 1 else "kappa"
                return [ShopCard(i + 1, u, u, 1, (300 + i * 140, 200)) for i in range(5)]

        r.device = _StubDev104()
        r.vision = _StubVis104()
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=16, level=8, gold=54, exp_cur=0, exp_max=66, hp=15)
        r._do_shop_and_economy("test_v104", b, phase_mode="备", min_rem_s=5, hand_size_est=4)
        self.assertIn(REFRESH_XY, taps, f"Critical HP (15) with 54g MUST roll at rem=8! taps={taps}")

    def test_v105_no_p2_already_2star_merge_glow_buy_sell_loop(self) -> None:
        # Regression for f5437a R25/R28/R29: non-chase P2 4-cost (梦山白藏主) ALREADY 2* on board MUST NOT
        # trigger golden-merge-glow buy->sell->buy gold drain loop!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=28, level=9, gold=14, hp=3)
        b.record_deploy("yume_san_byakuzou", 9, is_worker=False, star=2)
        b.owned_copies_ledger["yume_san_byakuzou"] = 5
        sc_byaku = ShopCard(1, "yume_san_byakuzou", "梦山白藏主", 4, (1180, 155), is_merge_glow=True)
        self.assertLess(b.score_shop_card(sc_byaku, hand_size=6), 0.0)
        # Meanwhile P1 4/5-cost chase carry (蝉冰雪女 / 雪御前) STILL buys merge glow toward 3*!
        b.record_deploy("zenhyou_setsunajo", 5, is_worker=False, star=2)
        b.owned_copies_ledger["zenhyou_setsunajo"] = 5
        sc_zen = ShopCard(2, "zenhyou_setsunajo", "蝉冰雪女", 4, (990, 155), is_merge_glow=True)
        self.assertGreater(b.score_shop_card(sc_zen, hand_size=6), 150.0)

    def test_v106_never_recall_2star_5cost_as_dup_and_hanshuang_true_rows(self) -> None:
        # 1) Regression for 0d707d R23: 2* 雪御前 + 伤魂鸟 on slot 10 MUST NEVER be recalled as a "duplicate"
        #    even if a stale auto_deploy_tracked phantom yuki_gozen sits on slot 12!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=23, level=8, gold=5, hp=35)
        b.record_deploy("yuki_gozen", 10, is_worker=False, star=2, allow_duplicate=True)
        b.record_soul_equipped(10, "shanghunniao")
        b.record_deploy("yuki_gozen", 12, is_worker=False, star=1, allow_duplicate=True)
        b.record_deploy("gashadokuro", 4, is_worker=True, star=1)
        h = [HandCard("shikigami", "zenhyou_setsunajo", "蝉冰雪女", (400, 628), (370, 573, 60, 110), 0.99, star=1)]
        sw = b.plan_worker_swap(h, observed_stars={4: 1, 10: 2, 12: 1})
        self.assertIsNotNone(sw)
        self.assertNotEqual(sw[0], 10, f"MUST NOT recall equipped 2* 雪御前 on slot 10! got {sw}")

        # 2) Hanshuang true front/back positioning: 梦山白藏主/雪女/花鸟卷 FRONT (odd),
        #    青行灯/鲸汐千姬/蝉冰雪女/言灵/雪御前/封阳君/雪童子 BACK (even), 封阳君=main_dps, 雪童子=sub_dps!
        pb = PLAYBOOKS["hanshuang"]
        for front_u in ("yume_san_byakuzou", "yuki_onna", "kachou_fuugetsu"):
            self.assertEqual(pb.unit_map[front_u].position % 2, 1, f"{front_u} must be FRONT (odd)")
        for back_u in ("aoandon", "keisei_chihime", "zenhyou_setsunajo", "kotodama", "yuki_gozen", "fuu_youkunn", "yuki_douji"):
            self.assertEqual(pb.unit_map[back_u].position % 2, 0, f"{back_u} must be BACK (even)")
        self.assertEqual(UNIT_BY_ROMAJI["fuu_youkunn"].role, "main_dps")
        self.assertEqual(UNIT_BY_ROMAJI["yuki_douji"].role, "sub_dps")
        # Fallback when 蝉冰雪女's primary slot 6 is occupied MUST still pick an EVEN back-row slot (not slot 1/7)!
        from chess_pro.catalog import preferred_slot_for_unit
        self.assertEqual(preferred_slot_for_unit("zenhyou_setsunajo", pb, {6}) % 2, 0)

    def test_v107_never_equip_attack_souls_on_kaoru_or_supports(self) -> None:
        # User feedback regression (9a39c0): 破势 (poshi) & 狂骨 (kuanggu) are ATTACK souls — MUST NEVER
        # equip onto 薰 (kaoru, fire_support), 雪女 (yuki_onna, front_tank), or 鲸汐千姬 (fire_support)!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=11, level=5, gold=50, hp=80)
        b.record_deploy("kaoru", 12, is_worker=True, star=2)
        b.record_deploy("yuki_onna", 3, is_worker=False, star=2)
        b.record_deploy("keisei_chihime", 4, is_worker=False, star=1)
        hand_atk = [
            HandCard("soul", "poshi", "破势", (300, 620), (270, 560, 60, 110), 0.96),
            HandCard("soul", "kuanggu", "狂骨", (380, 620), (350, 560, 60, 110), 0.96),
        ]
        # With only supports/tanks on board and bench NOT full, HOLD 破势/狂骨 cleanly in hand (do NOT waste on 薰)!
        self.assertEqual(b.plan_soul_equips(hand_atk, observed_stars={3: 2, 4: 1, 12: 2}), [])
        # Once a real DPS/bruiser (封阳君 or 雪御前) deploys, 破势 & 狂骨 IMMEDIATELY equip onto the carry!
        b.record_deploy("yuki_gozen", 10, is_worker=False, star=1)
        eq = dict((c.name, sl) for c, sl in b.plan_soul_equips(hand_atk, observed_stars={3: 2, 4: 1, 10: 1, 12: 2}))
        self.assertEqual(eq.get("poshi"), 10)
        self.assertEqual(eq.get("kuanggu"), 10)
        # And if a support/tank (e.g. 薰) ever ends up holding 破势, plan_soul_strips flags it immediately at Lv6+!
        b2 = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b2.update_hud(round_no=14, level=6, gold=50, hp=70)
        b2.record_deploy("kaoru", 12, is_worker=True, star=2)
        b2.record_soul_equipped(12, "poshi")
        b2.record_deploy("fuu_youkunn", 5, is_worker=False, star=2)
        self.assertIn(12, b2.plan_soul_strips(observed_stars={5: 2, 12: 2}))

    def test_v109_high_cost_high_power_soul_priority(self) -> None:
        # User directive: souls prioritize HIGH-POWER (higher-cost & higher-star) units!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=19, level=8, gold=20, hp=50)
        b.record_deploy("yuki_douji", 2, is_worker=False, star=2)       # 1-cost 2* sub_dps
        b.record_deploy("yuki_onna", 3, is_worker=False, star=2)        # 2-cost 2* front_tank
        b.record_deploy("yume_san_byakuzou", 1, is_worker=False, star=1)# 4-cost 1* front_tank
        b.record_deploy("zenhyou_setsunajo", 6, is_worker=False, star=1)# 4-cost 1* shield_support
        b.record_deploy("yuki_gozen", 10, is_worker=False, star=1)      # 5-cost 1* main_dps
        obs = {1: 1, 2: 2, 3: 2, 6: 1, 10: 1}
        hand = [
            HandCard("soul", "yinmoluo", "阴摩罗", (250, 620), (220, 560, 60, 110), 0.96),
            HandCard("soul", "bangjing", "蚌精", (350, 620), (320, 560, 60, 110), 0.96),
            HandCard("soul", "zhaocaimao", "招财猫", (450, 620), (420, 560, 60, 110), 0.96),
        ]
        eq = dict((c.name, sl) for c, sl in b.plan_soul_equips(hand, observed_stars=obs))
        # 5-cost 雪御前 beats 2* 1-cost 雪童子 for 阴摩罗; 4-cost 梦山白藏主 beats 2* 2-cost 雪女 for 蚌精;
        # 4-cost 蝉冰雪女 gets 招财猫 ahead of 2-cost 雪女!
        self.assertEqual(eq["yinmoluo"], 10, f"Expected 5-cost 雪御前 (10), got {eq}")
        self.assertEqual(eq["bangjing"], 1, f"Expected 4-cost 梦山白藏主 (1), got {eq}")
        self.assertEqual(eq["zhaocaimao"], 6, f"Expected 4-cost 蝉冰雪女 (6), got {eq}")

    def test_v111_row_reposition_and_protect_power_priority(self) -> None:
        # 1) Open-slot row reposition fixes atomic worker_swap inversions (43107c/84a4ca/bcf50f):
        #    雪御前 on odd slot 1 -> open even slot 10; 梦山白藏主 on even slot 6 -> open odd slot 1 (freed!) or 3!
        b = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b.update_hud(round_no=19, level=8, gold=10, hp=35)
        b.record_deploy("yuki_gozen", 1, is_worker=False, star=1)       # BACK carry stuck in front slot 1!
        b.record_soul_equipped(1, "kuanggu")
        b.record_deploy("yume_san_byakuzou", 6, is_worker=False, star=2)# FRONT tank stuck in back slot 6!
        b.record_deploy("fuu_youkunn", 12, is_worker=False, star=2)     # BACK carry correctly on 12
        b.record_deploy("yuki_onna", 3, is_worker=False, star=2)        # FRONT tank correctly on 3
        obs = {1: 1, 3: 2, 6: 2, 12: 2}
        moves = b.plan_row_reposition(observed_stars=obs, unverified_slots=set(), max_moves=2)
        self.assertEqual(len(moves), 2)
        # Move 1: 5-cost 雪御前 moves off front slot 1 -> preferred even slot 10 (open relocate!)
        self.assertEqual(moves[0], (1, 10, False))
        # Move 2: 梦山白藏主 moves off back slot 6 -> preferred odd slot 1 (just freed by 雪御前!)
        self.assertEqual(moves[1], (6, 1, False))
        b.apply_row_reposition(1, 10, False)
        b.apply_row_reposition(6, 1, False)
        self.assertEqual(b.board[10].romaji, "yuki_gozen")
        self.assertIn("kuanggu", b.slot_souls.get(10, []))
        self.assertEqual(b.board[1].romaji, "yume_san_byakuzou")

        # 2) Unverified auto-deploy slots & phantom off-board slots are skipped cleanly
        b_u = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_u.record_deploy("fuu_youkunn", 1, is_worker=False, star=1)
        b_u.record_deploy("yuki_onna", 2, is_worker=False, star=2)
        self.assertEqual(b_u.plan_row_reposition(observed_stars={1: 1, 2: 2}, unverified_slots={1, 2}), [])
        self.assertEqual(b_u.plan_row_reposition(observed_stars={2: 2, 4: 1}, unverified_slots=set()), [(2, 3, False)])

        # 3) Mutual 1-drag swap when all 6 back-row even slots are full (封阳君 on slot 1 <-> 雪女 on slot 10)
        b_m = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_m.record_deploy("fuu_youkunn", 1, is_worker=False, star=2)    # BACK carry stuck on odd slot 1
        b_m.record_deploy("yuki_douji", 2, is_worker=False, star=2)
        b_m.record_deploy("keisei_chihime", 4, is_worker=False, star=2)
        b_m.record_deploy("zenhyou_setsunajo", 6, is_worker=False, star=1)
        b_m.record_deploy("kotodama", 8, is_worker=False, star=1)
        b_m.record_deploy("yuki_onna", 10, is_worker=False, star=2)     # FRONT tank stuck on even slot 10
        b_m.record_deploy("yuki_gozen", 12, is_worker=False, star=2)
        obs_m = {1: 2, 2: 2, 4: 2, 6: 1, 8: 1, 10: 2, 12: 2}
        moves_m = b_m.plan_row_reposition(observed_stars=obs_m, max_moves=2)
        self.assertEqual(moves_m, [(1, 10, True)])
        b_m.apply_row_reposition(1, 10, True)
        self.assertEqual(b_m.board[10].romaji, "fuu_youkunn")
        self.assertEqual(b_m.board[1].romaji, "yuki_onna")

        # 4) _pick_protect_slot protects 5-cost 2-soul 雪御前 on slot 8 over 1* 0-soul 鲸汐千姬 on slot 10 (43107c R22!)
        b_p = ChessBrain(lineup_key="hanshuang", policy_mode="rule")
        b_p.record_deploy("yume_san_byakuzou", 5, is_worker=False, star=2)
        b_p.record_deploy("yuki_gozen", 8, is_worker=False, star=1)
        b_p.record_soul_equipped(8, "kuanggu")
        b_p.record_soul_equipped(8, "yinmoluo")
        b_p.record_deploy("keisei_chihime", 10, is_worker=False, star=1)
        self.assertEqual(b_p._pick_protect_slot(observed_stars={5: 2, 8: 1, 10: 1}), 8)

    def test_v113_arakawa_s4_6arakawa_4echo_4huyou_and_liudao_masakado_row(self) -> None:
        pb = PLAYBOOKS["arakawa"]
        self.assertEqual(pb.archetype, "fast8")
        for core in ("jinkougyou", "shouzu", "umibouzu", "zashiki_Warashi", "kappa", "kingyohime", "arakawa_no_nushi", "kujira"):
            self.assertIn(core, pb.unit_map)
        # All arakawa DPS carries on EVEN back-row slots, frontliner 寻香行/海坊主 on ODD front-row slots
        for dps in ("kingyohime", "arakawa_no_nushi", "kujira", "kotodama", "kappa"):
            self.assertEqual(pb.unit_map[dps].position % 2, 0)
        for front in ("jinkougyou", "umibouzu"):
            self.assertEqual(pb.unit_map[front].position % 2, 1)
        # liudao 5-cost 平将门 safely on EVEN back-row slot
        self.assertEqual(PLAYBOOKS["liudao"].unit_map["taira_no_masakado"].position % 2, 0)

    def test_v114_reroll7_and_r22_partial_floor_no_lv7_trap(self) -> None:
        # Regression for 2cfb4c (74 HP +8 streak 3x3* reroll7 trapped at Lv7 through R28 because
        # partial_floor stayed at 50g while refresh spent gold down to 20g/0g!):
        b = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b.record_grigri_picked("以伞为剑")  # activates reroll7 archetype!
        b.record_deploy("ubume", 8, is_worker=False, star=3)
        b.record_deploy("kachou_fuugetsu", 4, is_worker=False, star=3)
        b.record_deploy("youtou_hime", 12, is_worker=False, star=2)
        b.record_deploy("yasha", 1, is_worker=False, star=2)
        b.record_deploy("aoandon", 2, is_worker=False, star=2)
        b.record_deploy("yamausagi", 7, is_worker=False, star=2)
        b.record_deploy("onikiri", 6, is_worker=False, star=2)
        # 1) R19 Lv7 healthy (74 HP) with 44g and 0/48 EXP -> MUST pump Lv7->Lv8 down to 30g (NOT refresh!)
        b.update_hud(round_no=19, level=7, gold=44, exp_cur=0, exp_max=48, hp=74)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")
        # 2) R22 Lv7 healthy (74 HP) with 28g and 12/48 EXP -> reserve=20, MUST pump level_up (NOT refresh down to 20!)
        b.update_hud(round_no=22, level=7, gold=28, exp_cur=12, exp_max=48, hp=74)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")
        # 3) R25 Lv7 healthy (61 HP) with 14g -> reserve=0, MUST pump level_up (NOT burn 14g refreshing at Lv7!)
        b.update_hud(round_no=25, level=7, gold=14, exp_cur=24, exp_max=48, hp=61)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")

    def test_v116_2guihuo_kotodama_unlock_and_5cost_roll_guard(self) -> None:
        # 1) In arakawa at Lv8 with 鬼火=1 (座敷童子) & 荒川=5, 5-cost 言灵 (P2 六道/鬼火) completes 2鬼火+2六道!
        #    MUST be bought at gold >= 14 & hand < 7 instead of blocked by is_non_prim_p2_filler (fixes 591c08/9f665d!).
        b = ChessBrain(lineup_key="arakawa", policy_mode="rule")
        b.update_hud(round_no=19, level=8, gold=20, hp=45)
        b.record_deploy("zashiki_Warashi", 2, is_worker=False, star=2)
        b.record_deploy("kappa", 4, is_worker=False, star=2)
        b.record_deploy("shouzu", 3, is_worker=False, star=2)
        b.record_deploy("umibouzu", 5, is_worker=False, star=2)
        b.record_deploy("kingyohime", 6, is_worker=False, star=2)
        b.record_deploy("jinkougyou", 1, is_worker=False, star=2)
        sc_koto = ShopCard(5, "kotodama", "言灵", 5, (990, 155))
        self.assertGreater(b.score_shop_card(sc_koto, hand_size=4), 100.0)

        # 2) At Lv8 with 6g and 14 HP while 5-cost P1 荒川之主 is still <2*, NEVER burn 2g refreshing down to 4g
        #    (which made 343cc1 R21 miss 2* 荒川之主 sitting in shop at 4g!).
        b.update_hud(round_no=21, level=8, gold=6, hp=14)
        self.assertNotEqual(b.decide_economy_action(free_refresh=0), "refresh")

    def test_v117_role_scoped_high_power_souls_and_4cost_support_attack_strip(self) -> None:
        # 1) 火灵/钓瓶火/被服 MUST go to supports/tanks (not clog 2* 5g 荒川之主 / 2* 4g 茨木童子!),
        #    while attack souls STILL go to highest-cost/star main_dps (fixes 343cc1/fbaf95/fc5b78!).
        b = ChessBrain(lineup_key="arakawa", policy_mode="rule")
        b.update_hud(round_no=20, level=8, gold=10, hp=50)
        b.record_deploy("arakawa_no_nushi", 8, is_worker=False, star=2)  # 5g 2* main_dps
        b.record_deploy("zashiki_Warashi", 2, is_worker=False, star=2)   # 2g 2* fire_support
        b.record_deploy("umibouzu", 5, is_worker=False, star=2)          # 4g 2* front_tank
        obs = {2: 2, 5: 2, 8: 2}
        hand = [
            HandCard("soul", "huoling", "火灵", (220, 620), (190, 560, 60, 110), 0.96),
            HandCard("soul", "beifu", "被服", (320, 620), (290, 560, 60, 110), 0.96),
            HandCard("soul", "kuanggu", "狂骨", (420, 620), (390, 560, 60, 110), 0.96),
        ]
        eq = dict((c.name, sl) for c, sl in b.plan_soul_equips(hand, observed_stars=obs))
        self.assertEqual(eq["huoling"], 2, f"火灵 must go to 座敷童子 (2), not 荒川之主! got {eq}")
        self.assertEqual(eq["beifu"], 5, f"被服 must go to 海坊主 (5), not 荒川之主! got {eq}")
        self.assertEqual(eq["kuanggu"], 8, f"狂骨 must go to 2* 5g 荒川之主 (8)! got {eq}")

        # 2) 4-cost P1 青行灯 (fire_support) holding mismatched 伤魂鸟/狂骨 (fc5b78 #3!) MUST be flagged for strip!
        b2 = ChessBrain(lineup_key="dajiangshan", policy_mode="rule")
        b2.update_hud(round_no=24, level=9, gold=5, hp=40)
        b2.record_deploy("aoandon", 2, is_worker=False, star=1)
        b2.record_soul_equipped(2, "kuanggu")
        b2.record_deploy("ibaraki_douji", 8, is_worker=False, star=2)
        self.assertIn(2, b2.plan_soul_strips(observed_stars={2: 1, 8: 2}))

    def test_v118_zero_pingpong_soul_strip_and_s4_playbooks(self) -> None:
        # 1) Regression for da37f9 #2 R34 / 92e35e #5 / 101814 #6:
        #    1-cost yamawaro@1 holding 被服 (tank soul) MUST NOT be stripped when high-cost tanks are 2/2 FULL,
        #    only kaku@3 (1-cost) is open for tank souls, and ibaraki_douji@8 (main_dps) needs attack souls!
        b = ChessBrain(lineup_key="dajiangshan", policy_mode="rule")
        b.update_hud(round_no=29, level=9, gold=5, hp=35)
        b.record_deploy("yamawaro", 3, is_worker=False, star=2)
        b.record_soul_equipped(3, "beifu")
        b.record_deploy("kaku", 5, is_worker=False, star=2)
        b.record_deploy("bakedanuki", 1, is_worker=False, star=2)
        b.record_soul_equipped(1, "dizangxiang")
        b.record_soul_equipped(1, "qingnvfang")
        b.record_deploy("ibaraki_douji", 8, is_worker=False, star=2)  # needy main_dps!
        obs = {1: 2, 3: 2, 5: 2, 8: 2}
        self.assertFalse(b.should_strip_soul_from(3, "beifu", observed_stars=obs))
        self.assertNotIn(3, b.plan_soul_strips(observed_stars=obs))
        # Meanwhile if kaku@5 ALSO wears an attack soul (beichuifang) alongside beifu, ONLY beichuifang strips!
        b.record_soul_equipped(5, "beifu")
        b.record_soul_equipped(5, "beichuifang")
        self.assertTrue(b.should_strip_soul_from(5, "beichuifang", observed_stars=obs))
        self.assertFalse(b.should_strip_soul_from(5, "beifu", observed_stars=obs))
        self.assertIn(5, b.plan_soul_strips(observed_stars=obs))

        # 2) All 10 v118 playbooks have valid unit roles & clean front/back rows (main_dps even, front_tank odd)!
        for key, pb in PLAYBOOKS.items():
            for up in pb.units:
                u = UNIT_BY_ROMAJI[up.romaji]
                if u.role == "main_dps":
                    self.assertEqual(up.position % 2, 0, f"{key}.{up.romaji} main_dps must be back row (even)!")
                elif u.role == "front_tank":
                    self.assertEqual(up.position % 2, 1, f"{key}.{up.romaji} front_tank must be front row (odd)!")
                elif u.role == "fire_support":
                    self.assertEqual(up.position % 2, 0, f"{key}.{up.romaji} fire_support must be back row (even)!")

    def test_v119_lv9_90g_burst_r17_lv8_spike_qjs_escape_and_grigri(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.catalog import score_grigri
        from chess_pro.runner import EXPERIENCE_XY, LiveChessRunner

        # 1) Regression for 6959e9 (mingfu #4 R25 dying with 90g at Lv8 HP=15!):
        #    Lv8->Lv9 takes 66 EXP (17 clicks > old <=12 cap!) — runner MUST burst all 17 clicks cleanly!
        taps: list[tuple[int, int]] = []
        r = LiveChessRunner.__new__(LiveChessRunner)
        r._round_bench_recoveries = 0
        r._round_carry_sell_recoveries = 0
        r._bought_since_hand = Counter()
        r._round_board_pop_full = True
        r._log_event = lambda *a, **kw: None
        r._maybe_cache_s4_template = lambda *a, **kw: None
        r._handle_wanted_invite = lambda rgb, **kw: (False, rgb)
        r.ensure_shop_state = lambda want_open, max_tries=3: True

        iters = [0]

        class _StubDev119:
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                taps.append((x, y))

        class _StubVis119:
            def is_shop_open(self, rgb):
                return True
            def is_game_over(self, rgb):
                return False
            def is_grigri_visible(self, rgb):
                return False
            def read_round_mode_time(self, rgb):
                iters[0] += 1
                return (25, "备", 18 if iters[0] == 1 else 4)
            def read_gold(self, rgb):
                return 90 if iters[0] == 1 else 22
            def read_level(self, rgb):
                return 8 if iters[0] == 1 else 9
            def read_exp(self, rgb):
                return (0, 66)
            def read_free_refresh(self, rgb):
                return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                return [ShopCard(i + 1, "kaoru", "薰", 1, (300 + i * 140, 200)) for i in range(5)]

        r.device = _StubDev119()
        r.vision = _StubVis119()
        b = ChessBrain(lineup_key="mingfu", policy_mode="rule")
        b.update_hud(round_no=25, level=8, gold=90, exp_cur=0, exp_max=66, hp=15)
        for sl, rom in ((1, "shiro_douji"), (3, "kuro_douji"), (5, "gashadokuro"), (6, "hangan"), (8, "kuro_mujou"), (2, "aoandon")):
            b.record_deploy(rom, sl, star=2)
        r._do_shop_and_economy("test_v119", b, phase_mode="备", min_rem_s=5, hand_size_est=2)
        exp_taps = sum(1 for xy in taps if xy == EXPERIENCE_XY)
        self.assertGreaterEqual(exp_taps, 16, f"Expected full 17-click Lv8->Lv9 burst at 90g HP=15, got {exp_taps} taps!")

        # 2) Proven v116/v121 R17 Lv8 30g interest-preserving spike (preserves 38g at R17 -> Lv9 cap!):
        b_pa = ChessBrain(lineup_key="pinganjing", policy_mode="rule")
        b_pa.update_hud(round_no=17, level=7, gold=62, exp_cur=16, exp_max=48, hp=52)
        b_pa.record_deploy("ubume", 8, star=2)
        b_pa.record_deploy("yasha", 1, star=2)
        self.assertEqual(b_pa.decide_economy_action(), "level_up")

        # 3) Regression for 378e7d (qijiaoshan 4x3* trapped at Lv6 HP=23): 2+ 3* & 5+ 2* MUST push Lv7 even at HP=23!
        b_qjs = ChessBrain(lineup_key="qijiaoshan", policy_mode="rule")
        b_qjs.update_hud(round_no=17, level=6, gold=14, exp_cur=8, exp_max=36, hp=23)
        for sl, rom in ((2, "kaoru"), (6, "hakurou"), (8, "komatsumaru")):
            b_qjs.record_deploy(rom, sl, star=3)
        for sl, rom in ((1, "ichimoku_ren"), (7, "hotarugusa"), (10, "yamakaze")):
            b_qjs.record_deploy(rom, sl, star=2)
        self.assertEqual(b_qjs.decide_economy_action(), "level_up")

        # 4) Regression for 585245 R16: T0 gold economy 金运·大吉 MUST beat secondary emblem 嗜战纹章·贰!
        pb_hy = PLAYBOOKS["huyao"]
        self.assertGreater(
            score_grigri("金运·大吉", "gold", pb_hy, round_no=16),
            score_grigri("嗜战纹章·贰", "gold", pb_hy, round_no=16),
        )

        # 5) Regression for 25bd8a: attack soul on front_tank strips onto untracked 2* back-row carry!
        b_mf = ChessBrain(lineup_key="mingfu", policy_mode="rule")
        b_mf.update_hud(round_no=22, level=8, gold=10, hp=20)
        b_mf.record_deploy("shiro_douji", 1, star=2)
        b_mf.record_soul_equipped(1, "shanghunniao")
        b_mf.record_deploy("gashadokuro", 3, star=2)
        self.assertTrue(b_mf.should_strip_soul_from(1, "shanghunniao", observed_stars={1: 2, 3: 2, 10: 2}))

    def test_v120_duplicate_2star_swap_and_fair_unwon_rotation(self) -> None:
        # 1) Regression for d6f4d3 (2x2* 梦山白藏主) & 38e256 (2x2* 禅冰雪女):
        #    Equipped 2* copy on slot 3 stays 100% protected while unequipped 2nd 2* duplicate on slot 9 swaps out!
        b = ChessBrain(lineup_key="huyao", policy_mode="rule")
        b.update_hud(round_no=22, level=8, gold=10, hp=25)
        b.record_deploy("yume_san_byakuzou", 3, is_worker=False, star=2, allow_duplicate=True)
        b.record_soul_equipped(3, "diaopinghuo")
        b.record_soul_equipped(3, "wangliangzhixia")
        b.record_deploy("yume_san_byakuzou", 9, is_worker=False, star=2, allow_duplicate=True)
        hand_kuzu = [HandCard("shikigami", "kuzu_no_ha", "葛叶", (400, 628), (370, 560, 60, 110), 0.98, star=1)]
        sw = b.plan_worker_swap(hand_kuzu, observed_stars={3: 2, 9: 2})
        self.assertIsNotNone(sw)
        self.assertEqual(sw[0], 9, f"Expected unequipped 2nd 2* 白藏主 (slot 9) to swap out, got {sw}")

        # 2) Mild recency rotation breaks 1-card opening spam (dajiangshan 5x) while keeping real pairs intact!
        excl = {"arakawa", "liuhuo"}
        rec_heavy = {"dajiangshan": 5, "hanshuang": 4, "mingfu": 0, "pinganjing": 0}
        pb_rot = choose_opening_playbook(
            ["kaku"], ["yamausagi", "shiro_mujou"], exclude_lineups=excl, recent_counts=rec_heavy
        )
        self.assertIn(pb_rot.key, ("dajiangshan", "mingfu", "pinganjing"))
        # Pure shop tie (1x kaku vs 1x shiro_mujou) rotates cleanly to under-played mingfu over 5x-played dajiangshan!
        pb_tie = choose_opening_playbook(
            [], ["kaku", "shiro_mujou"], exclude_lineups=excl, recent_counts=rec_heavy
        )
        self.assertEqual(pb_tie.key, "mingfu")

    def test_v121_early_lv8_r16_rolldown_and_restored_live_frontlines(self) -> None:
        # 1) Regression for 7f697e (dajiangshan R15 early Lv8, R16 HP=40 G=49 2x2* sitting at 50g reserve!):
        #    When ALREADY Lv8 at R15-R16 with HP <= 46 and weak board, drop reserve to 30g and roll to stabilize!
        b = ChessBrain(lineup_key="dajiangshan", policy_mode="rule")
        b.update_hud(round_no=16, level=8, gold=49, hp=40)
        b.record_deploy("yamawaro", 5, star=2)
        b.record_deploy("kaku", 7, star=2)
        b.observed_board_count = 8
        b.update_observed_bonds({"大江山": 3, "强体": 2})
        self.assertEqual(b.gold_reserve(), 30)
        self.assertEqual(b.decide_economy_action(), "refresh")
        # 2) Restored proven live frontlines: dajiangshan has 雪女+鲸汐千姬 (4强体2寒霜), pinganjing has 久姑伞剑+山兔4B!
        self.assertIn("yuki_onna", PLAYBOOKS["dajiangshan"].unit_map)
        self.assertEqual(PLAYBOOKS["dajiangshan"].unit_map["keisei_chihime"].priority, 1)
        self.assertIn("kujira", PLAYBOOKS["pinganjing"].unit_map)
        self.assertIn("kuro_douji", PLAYBOOKS["pinganjing"].unit_map)
        self.assertEqual(PLAYBOOKS["pinganjing"].unit_map["yamausagi"].position % 2, 0)
        self.assertEqual(PLAYBOOKS["mingfu"].unit_map["omoikane"].position % 2, 0)

    def test_v122_main_dps_chase_protect_liudao_seal_and_battle_phase_discipline(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.catalog import score_grigri
        from chess_pro.runner import LiveChessRunner

        # 1) Regression for db5031 (qijiaoshan 8/8 overflow selling main_dps 山风 3x while chasing 3*):
        #    main_dps (yamakaze, 4 copies) MUST be protected inside top2_chases so support/non-DPS trims first!
        b_qjs = ChessBrain("qijiaoshan", policy_mode="rule")
        b_qjs.update_hud(round_no=16, level=6, gold=52, hp=62)
        for sl, rom in ((1, "ichimoku_ren"), (2, "kaoru"), (6, "hakurou"), (7, "hotarugusa"), (8, "komatsumaru"), (10, "yamakaze")):
            b_qjs.record_deploy(rom, sl, star=2)
        b_qjs.owned_copies_ledger["hakurou"] = 7
        b_qjs.owned_copies_ledger["hotarugusa"] = 6
        b_qjs.owned_copies_ledger["kaoru"] = 5
        b_qjs.owned_copies_ledger["komatsumaru"] = 4
        b_qjs.owned_copies_ledger["yamakaze"] = 4
        hand_8 = [
            HandCard("shikigami", "hakurou", "白狼", (200, 628), (170, 560, 60, 110), 0.96, star=2),
            HandCard("shikigami", "hakurou", "白狼", (280, 628), (250, 560, 60, 110), 0.96, star=1),
            HandCard("shikigami", "hotarugusa", "萤草", (360, 628), (330, 560, 60, 110), 0.96, star=2),
            HandCard("shikigami", "kaoru", "薰", (440, 628), (410, 560, 60, 110), 0.96, star=1),
            HandCard("shikigami", "kaoru", "薰", (520, 628), (490, 560, 60, 110), 0.96, star=1),
            HandCard("shikigami", "komatsumaru", "小松丸", (600, 628), (570, 560, 60, 110), 0.96, star=1),
            HandCard("shikigami", "yamakaze", "山风", (680, 628), (650, 560, 60, 110), 0.96, star=1),
            HandCard("shikigami", "shiki", "季", (760, 628), (730, 560, 60, 110), 0.96, star=1),
        ]
        b_qjs.sync_hand(hand_8)
        sells = b_qjs.plan_bench_sells(hand_8, urgent=True)
        self.assertNotIn("yamakaze", [c.name for c in sells], f"Main DPS yamakaze must be protected on 8/8: {sells}")
        self.assertIn("kaoru", [c.name for c in sells])

        # 2) Non-liudao 六道朱印/六道纹章 demoted below silver economy/soul/combat augments (fixes 48088b R04, 0/8 Top-2!);
        #    liudao playbook STILL scores 六道朱印 >= 90!
        self.assertLess(
            score_grigri("六道朱印", "silver", PLAYBOOKS["haiguo"], round_no=5),
            score_grigri("招财猫御祝", "silver", PLAYBOOKS["haiguo"], round_no=5),
        )
        self.assertLess(
            score_grigri("六道朱印", "silver", PLAYBOOKS["huyao"], round_no=5),
            score_grigri("金运·中吉", "silver", PLAYBOOKS["huyao"], round_no=5),
        )
        self.assertGreaterEqual(score_grigri("六道朱印", "silver", PLAYBOOKS["liudao"], round_no=5), 90.0)

        # 3) Battle-phase ('战') discipline (regression for 48088b R17 50g->1g & 5cbec2 R19 23g->1g):
        #    NEVER click paid refresh or level_up below 50g during battle '战'!
        class _DummyDevBtl:
            def __init__(self):
                self.taps = []

            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _DummyVisBtl:
            def __init__(self, gold_val, level_val, shop_cards):
                self.gold_val = gold_val
                self.level_val = level_val
                self.shop_cards = shop_cards

            def is_game_over(self, rgb):
                return False

            def is_grigri_visible(self, rgb):
                return False

            def is_shop_open(self, rgb):
                return True

            def read_round_mode_time(self, rgb):
                return (17, "战", 18)

            def read_gold(self, rgb):
                return self.gold_val

            def read_level(self, rgb):
                return self.level_val

            def read_exp(self, rgb):
                return (20, 48)

            def read_free_refresh(self, rgb):
                return 0

            def scan_shop(self, rgb, ocr_unknowns=True):
                return self.shop_cards

        dev_b = _DummyDevBtl()
        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner.device = dev_b
        runner.vision = _DummyVisBtl(
            gold_val=50,
            level_val=7,
            shop_cards=[
                ShopCard(5, "kappa", "河童", 1, (440, 155)),
                ShopCard(4, "kaoru", "薰", 1, (620, 155)),
                ShopCard(3, "hakurou", "白狼", 1, (800, 155)),
                ShopCard(2, "kaku", "觉", 1, (990, 155)),
                ShopCard(1, "yamausagi", "山兔", 1, (1180, 155)),
            ],
        )
        runner.debug_shots = False
        runner._match_events = []
        runner._bought_since_hand = Counter()
        runner._round_bench_recoveries = 0
        runner._round_carry_sell_recoveries = 0
        runner._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
        runner.ensure_shop_state = lambda want_open=True: True
        runner._log_event = lambda *a, **kw: None
        runner._maybe_cache_s4_template = lambda *a, **kw: None

        b_btl = ChessBrain("haiguo", policy_mode="rule")
        b_btl.update_hud(round_no=17, level=7, gold=50, exp_cur=20, exp_max=48, hp=30)
        acts = runner._do_shop_and_economy("test_btl", b_btl, phase_mode="战", min_rem_s=6, hand_size_est=3)
        self.assertEqual(acts, 0, f"Battle phase at 50g HP=30 must NOT refresh or level below 50g, got taps={dev_b.taps}")
        self.assertEqual(b_btl.gold, 50)

    def test_v123_last_stand_roll_grigri_demotion_and_liudao_rotation(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.catalog import score_grigri
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        # 1) 经验御守·叁 & 剥金符咒·叁 demoted below 赏金·贰 / 洪福·大 / 网切御祝 (live audit 0/10 Top-2!)
        pb = PLAYBOOKS["hanshuang"]
        self.assertLess(
            score_grigri("经验御守·叁", "gold", pb, round_no=11),
            score_grigri("洪福·大", "silver", pb, round_no=11),
        )
        self.assertLess(
            score_grigri("剥金符咒·叁", "gold", pb, round_no=11),
            score_grigri("网切御祝", "silver", pb, round_no=11),
        )

        # 2) Once liuhuo is cleared, korouka opener activates liudao instead of leaving liudao at 0/22 live games!
        cleared = {"arakawa", "liuhuo"}
        pb_ld = choose_opening_playbook(
            ["korouka"], ["kappa", "yamawaro"],
            exclude_lineups=cleared,
            recent_counts={"hanshuang": 6, "haiguo": 4, "dajiangshan": 3, "liudao": 0},
        )
        self.assertEqual(pb_ld.key, "liudao")

        # 3) Last-stand survival (HP <= 18, gold=14 < 24, rem=8): MUST roll instead of dying holding 10-15g!
        class _DevLS:
            def __init__(self):
                self.taps = []

            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _VisLS:
            def __init__(self):
                self.calls = 0

            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb):
                self.calls += 1
                return (22, "备", 8 if self.calls == 1 else 5)
            def read_gold(self, rgb): return 14
            def read_level(self, rgb): return 8
            def read_exp(self, rgb): return (0, 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                return [
                    ShopCard(5, "kappa", "河童", 1, (440, 155)),
                    ShopCard(4, "kaoru", "薰", 1, (620, 155)),
                    ShopCard(3, "hakurou", "白狼", 1, (800, 155)),
                    ShopCard(2, "kaku", "觉", 1, (990, 155)),
                    ShopCard(1, "yamausagi", "山兔", 1, (1180, 155)),
                ]

        dev_ls = _DevLS()
        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner.device = dev_ls
        runner.vision = _VisLS()
        runner.debug_shots = False
        runner._match_events = []
        runner._bought_since_hand = Counter()
        runner._round_bench_recoveries = 0
        runner._round_carry_sell_recoveries = 0
        runner._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
        runner.ensure_shop_state = lambda want_open=True: True
        runner._log_event = lambda *a, **kw: None
        runner._maybe_cache_s4_template = lambda *a, **kw: None

        b_ls = ChessBrain("haiguo", policy_mode="rule")
        b_ls.update_hud(round_no=22, level=8, gold=14, exp_cur=0, exp_max=66, hp=6)
        runner._do_shop_and_economy("test_ls", b_ls, phase_mode="备", min_rem_s=5, hand_size_est=3)
        self.assertIn(REFRESH_XY, dev_ls.taps, f"HP=6 with 14g at rem=8 MUST roll! taps={dev_ls.taps}")

    def test_v124_primary_6bond_swap_priority_and_hp15_no_early_roll_stop(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        # 1) Regression for eecf87 R28 Lv9 (#3 at 5/6 寒霜): 1* fuu_youkunn completing 5/6->6/6 primary bond
        #    MUST be chosen FIRST by plan_worker_swap strictly ahead of non-primary 2* yume_san_byakuzou!
        b = ChessBrain("hanshuang", policy_mode="rule")
        b.update_hud(round_no=28, level=9, gold=5, hp=4)
        for sl, rom, st, wk in (
            (1, "korouka", 2, True),
            (2, "yuki_douji", 2, False),
            (3, "yuki_onna", 2, False),
            (4, "keisei_chihime", 1, False),
            (5, "zenhyou_setsunajo", 2, False),
            (10, "kujira", 2, True),
            (12, "yuki_gozen", 1, False),
        ):
            b.record_deploy(rom, sl, is_worker=wk, star=st)
        b.update_observed_bonds({"寒霜": 5, "遗念": 1, "鬼火": 1})
        hand = [
            HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (300, 628), (270, 560, 60, 110), 0.96, star=2),
            HandCard("shikigami", "fuu_youkunn", "封阳君", (500, 628), (470, 560, 60, 110), 0.96, star=1),
        ]
        sw = b.plan_worker_swap(hand, observed_stars={1: 2, 2: 2, 3: 2, 4: 1, 5: 2, 10: 2, 12: 1})
        self.assertIsNotNone(sw)
        self.assertEqual(sw[1].name, "fuu_youkunn", f"Expected 6/6 寒霜 completer fuu_youkunn first, got {sw}")

        # 2) Regression for b71505 R23 (HP=4, G=39, buying 3 already-on-board copies must NOT trigger rem<=9 early stop!):
        class _DevM:
            def __init__(self):
                self.taps = []
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _VisM:
            def __init__(self):
                self.step = 0
            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb):
                self.step += 1
                # Step 1: buy 3 on-board hangan copies at rem=10; Step 2: check refresh at rem=8 (MUST roll, not stop!)
                return (23, "备", 10 if self.step == 1 else (8 if self.step == 2 else 5))
            def read_gold(self, rgb): return 30 if self.step <= 1 else 24
            def read_level(self, rgb): return 8
            def read_exp(self, rgb): return (0, 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                if self.step <= 1:
                    return [
                        ShopCard(5, "hangan", "判官", 2, (440, 155)),
                        ShopCard(4, "hangan", "判官", 2, (620, 155)),
                        ShopCard(3, "hangan", "判官", 2, (800, 155)),
                        ShopCard(2, "kappa", "河童", 1, (990, 155)),
                        ShopCard(1, "kaoru", "薰", 1, (1180, 155)),
                    ]
                return [
                    ShopCard(5, "kappa", "河童", 1, (440, 155)),
                    ShopCard(4, "kaoru", "薰", 1, (620, 155)),
                    ShopCard(3, "hakurou", "白狼", 1, (800, 155)),
                    ShopCard(2, "kaku", "觉", 1, (990, 155)),
                    ShopCard(1, "yamausagi", "山兔", 1, (1180, 155)),
                ]

        dev_m = _DevM()
        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner.device = dev_m
        runner.vision = _VisM()
        runner.debug_shots = False
        runner._match_events = []
        runner._bought_since_hand = Counter()
        runner._round_bench_recoveries = 0
        runner._round_carry_sell_recoveries = 0
        runner._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
        runner.ensure_shop_state = lambda want_open=True: True
        runner._log_event = lambda *a, **kw: None
        runner._maybe_cache_s4_template = lambda *a, **kw: None

        b_mf = ChessBrain("mingfu", policy_mode="rule")
        b_mf.update_hud(round_no=23, level=8, gold=30, exp_cur=0, exp_max=66, hp=4)
        b_mf.record_deploy("hangan", 8, star=2)
        runner._do_shop_and_economy("test_b71505", b_mf, phase_mode="备", min_rem_s=5, hand_size_est=2)
        self.assertIn(REFRESH_XY, dev_m.taps, f"HP=4 with 24g after on-board buys MUST still roll at rem=8! taps={dev_m.taps}")

    def test_v125_45cost_primary_swap_r17_no_partial_exp_trap_and_refund_fast_roll(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        # 1) Regression for 503cf4 R28-31 (dajiangshan 4/6 大江山): 1* 5-cost P1 primary carry shuten_douji on bench
        #    MUST swap out 2* non-primary P2 filler yuki_onna even when yuki_onna has out_loss >= 95 (4强体+2寒霜),
        #    and then 1* ibaraki_douji immediately completes 5/6 -> 6/6 大江山!
        b = ChessBrain("dajiangshan", policy_mode="rule")
        b.update_hud(round_no=28, level=8, gold=18, hp=28)
        b.record_deploy("bakedanuki", 1, star=2)
        b.record_deploy("yamawaro", 3, star=2)
        b.record_deploy("kaku", 5, star=2)
        b.record_deploy("onikiri", 8, star=2)
        b.record_deploy("yuki_onna", 7, star=2)
        b.record_deploy("keisei_chihime", 9, star=2)
        b.record_deploy("aoandon", 2, star=2)
        b.record_deploy("youtou_hime", 10, star=2)
        obs_st = {1: 2, 3: 2, 5: 2, 8: 2, 7: 2, 9: 2, 2: 2, 10: 2}
        hand_shuten = [
            HandCard("shikigami", "shuten_douji", "酒吞童子", (300, 628), (270, 573, 60, 110), 0.99, star=1),
            HandCard("shikigami", "ibaraki_douji", "茨木童子", (380, 628), (350, 573, 60, 110), 0.99, star=1),
        ]
        sw = b.plan_worker_swap(hand_shuten, observed_stars=obs_st)
        self.assertIsNotNone(sw, "1* 5-cost P1 shuten_douji MUST swap in at 4/6 大江山 instead of sitting stranded on bench!")
        self.assertEqual(sw[1].name, "shuten_douji")
        self.assertEqual(sw[0], 7, f"Expected 2* P2 yuki_onna (slot 7) swapped out first, got slot {sw[0]}")
        # Step 2: after shuten_douji deploys onto slot 7 (now 5/6 大江山), 1* ibaraki_douji completes 6/6 大江山!
        b.board.pop(7, None)
        b.record_deploy("shuten_douji", 7, star=1)
        sw2 = b.plan_worker_swap([hand_shuten[1]], observed_stars=obs_st, touched_slots={7})
        self.assertIsNotNone(sw2, "1* ibaraki_douji MUST immediately complete 5/6 -> 6/6 大江山!")
        self.assertEqual(sw2[1].name, "ibaraki_douji")
        self.assertIn(sw2[0], (9, 2, 10))

        # 2) Regression for 2d97b0 R17 (haiguo Lv7 HP=37):
        #    (a) G=60 with 4/48 EXP (11 clicks=44g -> 16g left): level_up_floor(11)==16 -> finishes Lv8 cleanly!
        b2 = ChessBrain("haiguo", policy_mode="rule")
        b2.update_hud(round_no=17, level=7, gold=60, exp_cur=4, exp_max=48, hp=37)
        self.assertEqual(b2.level_up_floor(11), 16)
        self.assertEqual(b2.decide_economy_action(free_refresh=0), "level_up")
        #    (b) G=52 with 4/48 EXP (11 clicks=44g -> only 8g left, UNREACHABLE!): MUST NOT burn partial EXP below 50g!
        b2.update_hud(round_no=17, level=7, gold=52, exp_cur=4, exp_max=48, hp=37)
        self.assertEqual(b2.decide_economy_action(free_refresh=0), "stop")

        # 3) Regression for 1f374c/03bbb4 (qijiaoshan R15 Boss round + 返金符咒·贰):
        #    - Rolls at R15 rem=8 (not locked out by stop_roll_rem=10!)
        #    - Never overwrites refunded gold downward to last_spend_gold
        #    - Skips redundant read_level / read_exp OCR calls on pure refresh iterations!
        class _Dev125:
            def __init__(self):
                self.taps = []
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _Vis125:
            def __init__(self):
                self.step = 0
                self.lv_reads = 0
                self.exp_reads = 0
            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb):
                self.step += 1
                # Steps 1 & 2 at R15 Boss rem=8, 7 (MUST roll both!); Step 3 at rem=5 stops cleanly
                return (15, "备", 8 if self.step == 1 else (7 if self.step == 2 else 5))
            def read_gold(self, rgb):
                # 返金符咒·贰 refunds +2g after first refresh so gold stays 66g instead of 64g!
                return 66 if self.step <= 2 else 68
            def read_level(self, rgb):
                self.lv_reads += 1
                return 8
            def read_exp(self, rgb):
                self.exp_reads += 1
                return (0, 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                names = ["kappa", "zashiki_warashi", "kaku"]
                u = names[min(self.step - 1, len(names) - 1)]
                return [ShopCard(i + 1, u, u, 1, (300 + i * 140, 200)) for i in range(5)]

        dev125 = _Dev125()
        vis125 = _Vis125()
        r125 = LiveChessRunner.__new__(LiveChessRunner)
        r125.device = dev125
        r125.vision = vis125
        r125.debug_shots = False
        r125._match_events = []
        r125._bought_since_hand = Counter()
        r125._round_bench_recoveries = 0
        r125._round_carry_sell_recoveries = 0
        r125._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
        r125.ensure_shop_state = lambda want_open=True: True
        r125._log_event = lambda *a, **kw: None
        r125._maybe_cache_s4_template = lambda *a, **kw: None

        b_qjs = ChessBrain("qijiaoshan", policy_mode="rule")
        b_qjs.record_grigri_picked("返金符咒·贰")
        b_qjs.update_hud(round_no=15, level=8, gold=66, exp_cur=0, exp_max=66, hp=31)
        r125._do_shop_and_economy("test_v125", b_qjs, phase_mode="备", min_rem_s=5, hand_size_est=3)
        self.assertGreaterEqual(dev125.taps.count(REFRESH_XY), 2, f"R15 Boss with 66g MUST roll at rem=8,7! taps={dev125.taps}")
        self.assertEqual(b_qjs.gold, 68, f"返金符咒 refunded gold MUST NOT be overwritten downward! gold={b_qjs.gold}")
        self.assertEqual(vis125.lv_reads, 1, f"Expected 1 read_level across refreshes, got {vis125.lv_reads}")
        self.assertEqual(vis125.exp_reads, 1, f"Expected 1 read_exp across refreshes, got {vis125.exp_reads}")

    def test_v126_hp5_deep_rolldown_r17_lv8_rich_roll_and_fast_midshop_recovery(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        # 1) Regression for 7c3d3c R20 (HP=5, G=43, 0 pending bench deploys): MUST keep rolling at rem=5 & rem=4!
        class _Dev126:
            def __init__(self):
                self.taps = []
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _Vis126:
            def __init__(self, rno, rems, gold):
                self.rno = rno
                self.rems = rems
                self.gold = gold
                self.step = 0
            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb):
                idx = min(self.step, len(self.rems) - 1)
                self.step += 1
                return (self.rno, "备", self.rems[idx])
            def read_gold(self, rgb): return max(0, self.gold - 2 * (self.step - 1))
            def read_level(self, rgb): return 8
            def read_exp(self, rgb): return (0, 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                u = ["kappa", "kaoru", "kaku", "yamawaro"][min(self.step - 1, 3)]
                return [ShopCard(i + 1, u, u, 1, (300 + i * 140, 200)) for i in range(5)]

        def _make_r(dev, vis):
            rr = LiveChessRunner.__new__(LiveChessRunner)
            rr.device = dev
            rr.vision = vis
            rr.debug_shots = False
            rr._match_events = []
            rr._bought_since_hand = Counter()
            rr._round_bench_recoveries = 0
            rr._round_carry_sell_recoveries = 0
            rr._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
            rr.ensure_shop_state = lambda want_open=True: True
            rr._log_event = lambda *a, **kw: None
            rr._maybe_cache_s4_template = lambda *a, **kw: None
            return rr

        d1 = _Dev126()
        r1 = _make_r(d1, _Vis126(20, [5, 4, 3], 43))
        b1 = ChessBrain("mingfu", policy_mode="rule")
        b1.update_hud(round_no=20, level=8, gold=43, exp_cur=0, exp_max=66, hp=5)
        r1._do_shop_and_economy("test_v126_hp5", b1, phase_mode="备", min_rem_s=3, hand_size_est=3)
        self.assertGreaterEqual(d1.taps.count(REFRESH_XY), 2, f"HP=5 with 43g MUST roll at rem=5 & rem=4! taps={d1.taps}")

        # 2) Regression for 7c3d3c R17 (Lv8, HP=39, G=68 right before R18 carousel): MUST roll at rem=9 & rem=8!
        d2 = _Dev126()
        r2 = _make_r(d2, _Vis126(17, [9, 8, 6], 68))
        b2 = ChessBrain("mingfu", policy_mode="rule")
        b2.update_hud(round_no=17, level=8, gold=68, exp_cur=0, exp_max=66, hp=39)
        r2._do_shop_and_economy("test_v126_r17", b2, phase_mode="备", min_rem_s=6, hand_size_est=3)
        self.assertGreaterEqual(d2.taps.count(REFRESH_XY), 2, f"R17 Lv8 with 68g MUST roll at rem=9 & rem=8! taps={d2.taps}")

    def test_v127_hp_tens_clip_megabank_roll_and_distinct_pending_deploys(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        # 1) Regression for 2a2e6b (R14 HP=35 -> R15 HP=1) & 5d29ca (R20 HP=29 -> R21 HP=5):
        #    1-frame HP tens-clip MUST be rejected; 2 consecutive agreeing low-HP reads confirm real drop!
        b_hp = ChessBrain("dajiangshan", policy_mode="rule")
        b_hp.update_hud(round_no=14, gold=20, level=7, hp=35)
        b_hp.update_hud(round_no=15, gold=33, level=7, hp=1)
        self.assertEqual(b_hp.hp, 35, "Single-frame 35->1 HP tens-clip at R15 MUST NOT corrupt brain.hp!")
        # Real recovery read (25 HP) clears pending clip cleanly:
        b_hp.update_hud(round_no=15, gold=33, level=7, hp=25)
        self.assertEqual(b_hp.hp, 25)
        # Two consecutive agreeing 3 HP reads confirm a genuine drop:
        b_hp.update_hud(round_no=16, gold=30, level=7, hp=3)
        self.assertEqual(b_hp.hp, 25)
        b_hp.update_hud(round_no=16, gold=30, level=7, hp=3)
        self.assertEqual(b_hp.hp, 3)

        # 2) Regression for 1b70e6 (R14 G=73, R16 G=114) & 5d29ca R23 (HP=4, G=41 after 2 new carries):
        class _Dev127:
            def __init__(self):
                self.taps = []
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _Vis127:
            def __init__(self, rno, lv, rems, gold, shops):
                self.rno = rno
                self.lv = lv
                self.rems = rems
                self.gold = gold
                self.shops = shops
                self.step = 0
            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb):
                idx = min(self.step, len(self.rems) - 1)
                self.step += 1
                return (self.rno, "备", self.rems[idx])
            def read_gold(self, rgb): return max(0, self.gold - 2 * (self.step - 1))
            def read_level(self, rgb): return self.lv
            def read_exp(self, rgb): return (0, 36 if self.lv == 6 else 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                idx = min(self.step - 1, len(self.shops) - 1)
                return self.shops[idx]

        def _mk(dev, vis):
            rr = LiveChessRunner.__new__(LiveChessRunner)
            rr.device = dev
            rr.vision = vis
            rr.debug_shots = False
            rr._match_events = []
            rr._bought_since_hand = Counter()
            rr._round_bench_recoveries = 0
            rr._round_carry_sell_recoveries = 0
            rr._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
            rr.ensure_shop_state = lambda want_open=True: True
            rr._log_event = lambda *a, **kw: None
            rr._maybe_cache_s4_template = lambda *a, **kw: None
            return rr

        # (a) Mega-bank (>=60g, G=73 Lv8 R16 HP=47) MUST roll at rem=9, 8, 7 (NOT stop at rem=10!)
        d_mb = _Dev127()
        junk = [[ShopCard(i + 1, u, u, 1, (300 + i * 140, 200)) for i in range(5)] for u in ("kappa", "kaku", "yamawaro", "shiro_mujou")]
        r_mb = _mk(d_mb, _Vis127(16, 8, [9, 8, 7, 5], 73, junk))
        b_mb = ChessBrain("qijiaoshan", policy_mode="rule")
        b_mb.update_hud(round_no=16, level=8, gold=73, exp_cur=0, exp_max=66, hp=47)
        r_mb._do_shop_and_economy("test_v127_mb", b_mb, phase_mode="备", min_rem_s=5, hand_size_est=3)
        self.assertGreaterEqual(d_mb.taps.count(REFRESH_XY), 3, f"G=73 mega-bank MUST roll at rem=9,8,7! taps={d_mb.taps}")

        # (b) HP=4 (5d29ca R23) after buying 2 new carries MUST stop at rem=6 (stop_roll_rem=8 for n_pend>=2)
        #     so Step C has 6-8s to actually deploy ootakemaru & bakekujira instead of starving worker_swap (sw=0)!
        d_ls = _Dev127()
        shops_ls = [
            [
                ShopCard(1, "ootakemaru", "大岳丸", 5, (300, 200)),
                ShopCard(2, "bakekujira", "化鲸", 3, (440, 200)),
                ShopCard(3, "kappa", "河童", 1, (580, 200)),
                ShopCard(4, "kaoru", "薰", 1, (720, 200)),
                ShopCard(5, "kaku", "觉", 1, (860, 200)),
            ],
            junk[0],
            junk[1],
        ]
        r_ls = _mk(d_ls, _Vis127(23, 8, [9, 6, 4], 48, shops_ls))
        b_ls = ChessBrain("haiguo", policy_mode="rule")
        b_ls.update_hud(round_no=23, level=8, gold=48, exp_cur=0, exp_max=66, hp=4)
        r_ls._do_shop_and_economy("test_v127_ls", b_ls, phase_mode="备", min_rem_s=3, hand_size_est=3)
        self.assertEqual(d_ls.taps.count(REFRESH_XY), 0, f"HP=4 with 2 pending carries MUST save rem=6 for Step C swap! taps={d_ls.taps}")

    def test_v128_step_c_swap_guard_3cost_overflow_sell_and_grigri_cal(self) -> None:
        from chess_pro.catalog import PLAYBOOKS, score_grigri

        # 1) Regression for 074426 R25 (pinganjing G=46 HP=6 shop_bench_full_no_roll):
        #    On 8/8 full bench, a spare 1* copy of a non-3*-chase 3-cost (yasha) ALREADY 2* on board MUST be sellable!
        b = ChessBrain("pinganjing", policy_mode="rule")
        b.update_hud(round_no=25, level=8, gold=46, hp=6)
        b.record_deploy("yasha", 1, star=2)
        b.record_deploy("kachou_fuugetsu", 7, star=2)
        b.record_deploy("ubume", 8, star=2)
        b.record_deploy("yamausagi", 11, star=2)
        hand8 = [
            HandCard("shikigami", "yasha", "夜叉", (200, 628), (170, 573, 60, 110), 0.99, star=1),
            HandCard("shikigami", "youtou_hime", "妖刀姬", (280, 628), (250, 573, 60, 110), 0.99, star=1),
            HandCard("shikigami", "youtou_hime", "妖刀姬", (360, 628), (330, 573, 60, 110), 0.99, star=1),
            HandCard("shikigami", "aoandon", "青行灯", (440, 628), (410, 573, 60, 110), 0.99, star=1),
            HandCard("shikigami", "aoandon", "青行灯", (520, 628), (490, 573, 60, 110), 0.99, star=1),
            HandCard("soul", "poshi", "破势", (600, 620), (570, 565, 60, 110), 0.99, star=1),
            HandCard("soul", "beifu", "被服", (680, 620), (650, 565, 60, 110), 0.99, star=1),
            HandCard("soul", "fuyi", "蝠翼", (760, 620), (730, 565, 60, 110), 0.99, star=1),
        ]
        b.sync_hand(hand8)
        sells = b.plan_bench_sells(hand8, urgent=True)
        self.assertEqual([c.name for c in sells], ["yasha"], f"Expected spare 1* yasha sellable on 8/8 overflow, got {[c.name for c in sells]}")

        # 2) Live 60-game grigri calibration: 气愈灵符·叁, 阴摩罗御祝, 招福达摩·贰, 洪福·小 demoted below top picks
        pb = PLAYBOOKS["dajiangshan"]
        self.assertLess(
            score_grigri("阴摩罗御祝", "silver", pb, round_no=11),
            score_grigri("网切御祝", "silver", pb, round_no=11),
        )
        self.assertLess(
            score_grigri("洪福·小", "copper", pb, round_no=5),
            27.0,
        )
        self.assertLess(
            score_grigri("气愈灵符·叁", "gold", pb, round_no=16),
            score_grigri("金运·大吉", "gold", pb, round_no=16),
        )

    def test_v129_lv9_stabilized_escape_and_5cost_carry_no_tank_fire_steal(self) -> None:
        # 1) Regression for 7a0aa7 (#2 R34 haiguo): stabilized 8x2* Lv8 board at R26 HP=31 G=27 (12 clicks to Lv9)
        #    MUST push Lv9 (level_up) instead of burning 156g on 78 Lv8 refreshes!
        b = ChessBrain("haiguo", policy_mode="rule")
        for sl, rom in (
            (1, "umi_no_Chou"), (2, "zashiki_Warashi"), (3, "bakekujira"), (4, "kujira"),
            (5, "kanihime"), (6, "arakawa_no_nushi"), (7, "umibouzu"), (12, "ootakemaru"),
        ):
            b.record_deploy(rom, sl, star=2)
        b.update_hud(round_no=26, level=8, gold=27, exp_cur=20, exp_max=66, hp=31)
        self.assertEqual(b.target_level_for_round(), 9)
        self.assertEqual(b.decide_economy_action(free_refresh=0), "level_up")

        # 2) Regression for 7a0aa7 (2* 5g 荒川 stealing 蚌精/招财猫) & b8113e (2* 5g 酒吞 stealing 火灵 from 青行灯):
        b_dj = ChessBrain("dajiangshan", policy_mode="rule")
        b_dj.update_hud(round_no=25, level=9, gold=10, hp=60)
        b_dj.record_deploy("shuten_douji", 9, star=2)
        b_dj.record_deploy("aoandon", 2, star=1)
        obs_dj = {9: 2, 2: 1}
        eq_dj = dict((c.name, sl) for c, sl in b_dj.plan_soul_equips(
            [HandCard("soul", "huoling", "火灵", (250, 620), (220, 560, 60, 110), 0.99)], observed_stars=obs_dj
        ))
        self.assertEqual(eq_dj["huoling"], 2, f"火灵 MUST go to 青行灯 (2), NOT 2* 5g 酒吞童子 (9)! got {eq_dj}")

        b_hg = ChessBrain("haiguo", policy_mode="rule")
        b_hg.update_hud(round_no=32, level=8, gold=10, hp=21)
        b_hg.record_deploy("arakawa_no_nushi", 6, star=2)
        b_hg.record_deploy("umi_no_Chou", 1, star=2)
        obs_hg = {6: 2, 1: 2}
        eq_hg = dict((c.name, sl) for c, sl in b_hg.plan_soul_equips(
            [
                HandCard("soul", "bangjing", "蚌精", (250, 620), (220, 560, 60, 110), 0.99),
                HandCard("soul", "zhaocaimao", "招财猫", (350, 620), (320, 560, 60, 110), 0.99),
            ],
            observed_stars=obs_hg,
        ))
        self.assertEqual(eq_hg["bangjing"], 1, f"蚌精 MUST go to 灵海蝶 (1), NOT 2* 5g 荒川 (6)! got {eq_hg}")
        self.assertEqual(eq_hg["zhaocaimao"], 1, f"招财猫 MUST go to 灵海蝶 (1), NOT 2* 5g 荒川 (6)! got {eq_hg}")

    def test_simulator_smoke_all_lineups(self) -> None:
        for key in PLAYBOOKS:
            res = simulate_lobby(key, seed=42, opponent_mode="mixed")
            self.assertIn(res["rank"], range(1, 9))

    def test_chess_config_brain_realm_vote_grigri_and_runtime_loader(self) -> None:
        import json
        import tempfile
        from chess_pro.catalog import get_playbook, resolve_chess_runtime_config
        from chess_pro.vision import GrigriOption

        opts = {
            "铃鹿山": (300, 400),
            "善见域": (640, 400),
            "常世之国": (980, 400),
        }
        # auto: S4 high-ceiling priority picks 常世之国 over 铃鹿山 & 善见域
        b_auto = ChessBrain("arakawa", policy_mode="rule", realm_vote="auto")
        self.assertEqual(b_auto.choose_realm_vote(opts)[0], "常世之国")

        # none: skip voting cleanly
        b_none = ChessBrain("arakawa", policy_mode="rule", realm_vote="none")
        self.assertIsNone(b_none.choose_realm_vote(opts))

        # explicit realm: prefers configured realm (including 善见城 -> 善见域 alias)
        b_suz = ChessBrain("arakawa", policy_mode="rule", realm_vote="铃鹿山")
        self.assertEqual(b_suz.choose_realm_vote(opts)[0], "铃鹿山")
        b_zen = ChessBrain("arakawa", policy_mode="rule", realm_vote="善见城")
        self.assertEqual(b_zen.choose_realm_vote(opts)[0], "善见域")

        # explicit realm not among the 3 offered -> falls back to S4 priority
        b_miss = ChessBrain("arakawa", policy_mode="rule", realm_vote="孔雀国")
        self.assertEqual(b_miss.choose_realm_vote(opts)[0], "常世之国")

        # auto_refresh_grigri toggle: True refreshes weak silver traps; False picks best directly
        weak_opts = [
            GrigriOption(1, "silver", "齐心协力", "齐心协力", (300, 300), (300, 500), refresh_left=1),
            GrigriOption(2, "silver", "奉纳符·贰", "奉纳符·贰", (640, 300), (640, 500), refresh_left=1),
            GrigriOption(3, "silver", "吾常足矣·贰", "吾常足矣·贰", (980, 300), (980, 500), refresh_left=1),
        ]
        b_ref = ChessBrain("arakawa", policy_mode="rule", auto_refresh_grigri=True)
        self.assertEqual(b_ref.choose_grigri_action(weak_opts)[0], "refresh")
        b_noref = ChessBrain("arakawa", policy_mode="rule", auto_refresh_grigri=False)
        act, picked = b_noref.choose_grigri_action(weak_opts)
        self.assertEqual(act, "pick")
        self.assertEqual(picked.name, "齐心协力")

        # Zero-dependency runtime loader reads saved config JSON cleanly
        with tempfile.TemporaryDirectory(prefix="chess-cfg-") as td:
            cfg_dir = Path(td) / "config"
            cfg_dir.mkdir()
            (cfg_dir / "tomoe1.json").write_text(
                json.dumps(
                    {
                        "chess": {
                            "chess_config": {
                                "policy_mode": "neural",
                                "lineup": "hanshuang",
                                "stop_goal": "top2",
                                "realm_vote": "孔雀国",
                                "auto_refresh_grigri": False,
                                "use_recommended_badge": True,
                                "run_count": 2,
                                "matchmaking_timeout_seconds": 75,
                                "limit_time": "01:30:00",
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rt = resolve_chess_runtime_config("tomoe1", oas_repo=td, lineup_override="auto")
            self.assertEqual(rt["policy_mode"], "neural")
            self.assertEqual(rt["lineup"], "hanshuang")
            self.assertEqual(rt["stop_goal"], "top2")
            self.assertEqual(rt["realm_vote"], "孔雀国")
            self.assertFalse(rt["auto_refresh_grigri"])
            self.assertTrue(rt["use_recommended_badge"])
            self.assertEqual(rt["run_count"], 2)
            self.assertEqual(rt["matchmaking_timeout_seconds"], 75)
            self.assertEqual(rt["limit_time_seconds"], 5400)

        # 六角山 typo alias -> qijiaoshan, and use_recommended_badge=True never lowers core P1 score
        self.assertEqual(get_playbook("六角山").key, "qijiaoshan")
        b_qjs_off = ChessBrain("qijiaoshan", policy_mode="hybrid", use_recommended_badge=False)
        b_qjs_on = ChessBrain("qijiaoshan", policy_mode="hybrid", use_recommended_badge=True)
        for br in (b_qjs_off, b_qjs_on):
            br.update_hud(round_no=1, gold=10, level=1, exp_cur=0, exp_max=2, hp=100)
        c_hakurou = ShopCard(1, "hakurou", "白狼", 1, (300, 400), has_rec_badge=True)
        self.assertGreaterEqual(
            b_qjs_on.score_shop_card(c_hakurou, hand_size=0),
            b_qjs_off.score_shop_card(c_hakurou, hand_size=0),
        )

        # Tomoe1Device allow_any_device=True supports LDPlayer/custom serial without touching MuMu IPC
        dev_ld = Tomoe1Device(
            serial="127.0.0.1:5555",
            instance=None,
            use_nemu_input=False,
            read_only=True,
            allow_any_device=True,
            profile_name="ld-0",
        )
        self.assertEqual(dev_ld.serial, "127.0.0.1:5555")
        self.assertFalse(dev_ld.use_nemu_input)
        self.assertIsNone(dev_ld._lib)

    def test_v130_nn_level_up_priority_sync_prune_merge_cleanup_and_qjs_strip(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY
        from chess_pro.vision import ChessObservation

        # 1) Regression for b89028 #2 R26 qijiaoshan (5x3* stuck at Lv7 R17-R23!):
        #    Hybrid NN refresh MUST NEVER hijack Priority-1 level_up!
        b_qjs = ChessBrain("qijiaoshan", policy_mode="hybrid")
        b_qjs.update_hud(round_no=17, level=7, gold=73, exp_cur=0, exp_max=48, hp=56)
        b_qjs.observed_stars = {1: 2, 2: 3, 3: 3, 6: 2, 7: 2, 8: 2, 10: 2}
        b_qjs.observed_board_count = 7
        self.assertEqual(b_qjs._decide_economy_rule(), "level_up")
        self.assertEqual(b_qjs.decide_economy_action(), "level_up")

        # 2) lv9_stab_escape in target_level_for_round(): stabilized 6+x2* Lv8 board at R23+ HP>=22
        #    MUST target Lv9 and choose level_up even if primary_bond < 5!
        b_lv9 = ChessBrain("haiguo", policy_mode="hybrid")
        b_lv9.update_hud(round_no=24, level=8, gold=44, exp_cur=24, exp_max=66, hp=31)
        b_lv9.observed_stars = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2}
        b_lv9.observed_board_count = 8
        self.assertEqual(b_lv9.target_level_for_round(), 9)
        self.assertEqual(b_lv9.decide_economy_action(), "level_up")

        # 3) Regression for 6c06ba R19-20 ghost s7:gashadokuro1*: when s5 upgrades 1*->2*,
        #    missing lower-star duplicate s7 MUST be purged and its souls transferred to s5!
        b_mg = ChessBrain("mingfu", policy_mode="rule")
        b_mg.update_hud(round_no=19, level=8, gold=5, hp=22)
        b_mg.record_deploy("gashadokuro", 5, is_worker=False, star=1, allow_duplicate=True)
        b_mg.record_deploy("gashadokuro", 7, is_worker=False, star=1, allow_duplicate=True)
        b_mg.record_soul_equipped(7, "niepanzhihuo")
        b_mg.sync_board_stars({1: 2, 4: 2, 5: 2, 10: 1})
        self.assertIn(5, b_mg.board)
        self.assertEqual(b_mg.board[5].star, 2)
        self.assertNotIn(7, b_mg.board)
        self.assertIn("niepanzhihuo", b_mg.slot_souls.get(5, []))

        # 4) Regression for b89028 #2 (hakurou 3* holding poshi while 5-cost hiromori_shikaotoko 2* needs souls!):
        #    1-cost 白狼 (chase_3star=True) wearing 破势 MUST strip for 5-cost 寻森小鹿男 2* (zero ping-pong)!
        b_st = ChessBrain("qijiaoshan", policy_mode="rule")
        b_st.update_hud(round_no=25, level=8, gold=20, hp=45)
        b_st.record_deploy("hakurou", 6, is_worker=False, star=3)
        b_st.record_soul_equipped(6, "poshi")
        b_st.record_deploy("hiromori_shikaotoko", 12, is_worker=False, star=2)
        b_st.record_soul_equipped(12, "yingshengchong")
        b_st.record_deploy("ichimoku_ren", 3, is_worker=False, star=3)
        obs_st = {3: 3, 6: 3, 12: 2}
        self.assertIn(6, b_st.plan_soul_strips(observed_stars=obs_st))
        self.assertTrue(b_st.should_strip_soul_from(6, "poshi", observed_stars=obs_st))
        # Once 破势 moves to 寻森小鹿男, plan_soul_strips MUST return empty (zero ping-pong)!
        b_st.slot_souls[6] = []
        b_st.board[6].souls = []
        b_st.record_soul_equipped(12, "poshi")
        self.assertEqual(b_st.plan_soul_strips(observed_stars=obs_st), [])

        # 5) Regression for 01a71e/38862e/1d752b losing 3-4/8 tracked carries:
        #    _sync_board_with_observation MUST NOT prune on Step A (allow_prune=False), Boss rounds,
        #    multiple calls in the same round, or active unique 5-cost bond units (e.g. 九尾妖狐)!
        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner._stale_slot_misses = Counter()
        runner._stale_miss_last_round = {}
        runner._round_board_pop_full = False
        b_hy = ChessBrain("huyao", policy_mode="rule")
        b_hy.update_hud(round_no=21, level=8, gold=10, hp=40)
        for sl, rom in ((1, "jinten_tamamonomae"), (5, "kuzu_no_ha"), (6, "yume_san_byakuzou"), (7, "kuda_gitsune")):
            b_hy.record_deploy(rom, sl, is_worker=False, star=2)
        # Boss R21 tilted frame (only 2 stars visible) repeated 4 times MUST NOT wipe slots 1 or 5!
        obs_boss = ChessObservation(board_stars={6: 2, 7: 2}, left_bonds={"九尾妖狐": 1, "狐妖": 6})
        for _ in range(4):
            runner._sync_board_with_observation(b_hy, obs_boss, allow_prune=False)
        self.assertIn(1, b_hy.board)
        self.assertIn(5, b_hy.board)
        # Same non-boss round called 4 times with allow_prune=True counts at most 1 miss -> no wipe!
        b_hy.update_hud(round_no=22, level=8, gold=10, hp=40)
        for _ in range(4):
            runner._sync_board_with_observation(b_hy, obs_boss, allow_prune=True)
        self.assertIn(1, b_hy.board)
        self.assertIn(5, b_hy.board)
        self.assertEqual(runner._stale_slot_misses[1], 1)

        # 6) Regression for 486a69 R22: Step B MUST seed pending_bench_units from Step A initial_hand
        #    so carries bought in an earlier round reserve Step C swap time (stop_roll_rem=8 at n_pend=1)!
        class _DevPend:
            def __init__(self):
                self.taps = []
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _VisPend:
            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb): return (22, "备", 7)
            def read_gold(self, rgb): return 14
            def read_level(self, rgb): return 8
            def read_exp(self, rgb): return (0, 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                return [
                    ShopCard(5, "kappa", "河童", 1, (440, 155)),
                    ShopCard(4, "kaoru", "薰", 1, (620, 155)),
                    ShopCard(3, "hakurou", "白狼", 1, (800, 155)),
                    ShopCard(2, "kaku", "觉", 1, (990, 155)),
                    ShopCard(1, "yamausagi", "山兔", 1, (1180, 155)),
                ]

        dev_p = _DevPend()
        runner_p = LiveChessRunner.__new__(LiveChessRunner)
        runner_p.device = dev_p
        runner_p.vision = _VisPend()
        runner_p.debug_shots = False
        runner_p._match_events = []
        runner_p._bought_since_hand = Counter()
        runner_p._round_bench_recoveries = 0
        runner_p._round_carry_sell_recoveries = 0
        runner_p._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
        runner_p.ensure_shop_state = lambda want_open=True: True
        runner_p._log_event = lambda *a, **kw: None
        runner_p._maybe_cache_s4_template = lambda *a, **kw: None

        b_dj = ChessBrain("dajiangshan", policy_mode="rule")
        b_dj.update_hud(round_no=22, level=8, gold=14, exp_cur=0, exp_max=66, hp=7)
        init_h = [HandCard("shikigami", "ibaraki_douji", "茨木童子", (300, 628), (270, 560, 60, 110), 0.96, star=1)]
        runner_p._do_shop_and_economy(
            "test_pend", b_dj, phase_mode="备", min_rem_s=3, hand_size_est=len(init_h), initial_hand=init_h
        )
        self.assertNotIn(
            REFRESH_XY, dev_p.taps,
            f"Waiting bench carry ibaraki_douji at rem=7 MUST stop rolling to preserve Step C swap! taps={dev_p.taps}",
        )

    def test_v131_no_weak_lv9_drain_safe_r16_lv8_and_no_untracked_attack_soul(self) -> None:
        # 1) Regression for 7d1e18 (R1-雪御前 86 HP dream hanshuang dying #6 with rf=6!) and 09a577:
        #    Lv8 board with only 3x 2* at R21 MUST roll at Lv8 to hit >=4x 2* instead of dumping 60g into Lv9!
        b_hs = ChessBrain("hanshuang", policy_mode="rule")
        b_hs.update_hud(round_no=21, level=8, gold=36, exp_cur=0, exp_max=66, hp=56)
        b_hs.update_observed_bonds({"寒霜": 6, "锻刃": 2, "强体": 2, "雪巫女": 1})
        b_hs.sync_board_stars({1: 2, 2: 2, 5: 2, 6: 1, 8: 1, 10: 1, 11: 1, 12: 1})
        self.assertEqual(b_hs.target_level_for_round(), 8)
        self.assertEqual(b_hs.decide_economy_action(), "refresh")

        # 2) Regression for 916cba (liudao #7 R16 HP=32 G=50 2x2* dumping 44g->6g into Lv8 with 0 rolls!):
        #    At R16 with <=2x 2* and gold_to_level leaving only 6g (<16g), MUST NOT suicide Lv8!
        b_ld = ChessBrain("liudao", policy_mode="rule")
        b_ld.update_hud(round_no=16, level=7, gold=50, exp_cur=4, exp_max=48, hp=32)
        b_ld.sync_board_stars({1: 2, 3: 2, 4: 1, 5: 1, 6: 1, 8: 1, 10: 1})
        self.assertGreaterEqual(b_ld.level_up_floor(11), 16)
        self.assertNotEqual(b_ld.decide_economy_action(), "level_up")

        # 3) Regression for 5c3a0f (R10 equipping 伤魂鸟 onto untracked slot 2 = 薰 2* over tracked 1* 山风!):
        #    Attack souls MUST ALWAYS prefer a tracked DPS carry over an untracked 2* slot!
        b_qj = ChessBrain("qijiaoshan", policy_mode="rule")
        b_qj.update_hud(round_no=10, level=4, gold=49, hp=66)
        b_qj.record_deploy("ichimoku_ren", 1, is_worker=False, star=1)
        b_qj.record_deploy("yamakaze", 3, is_worker=False, star=1)
        b_qj.record_deploy("kaoru", 11, is_worker=False, star=2)
        hand = [HandCard("soul", "shanghunniao", "伤魂鸟", (900, 628), (870, 560, 60, 110), 0.96)]
        eq = b_qj.plan_soul_equips(hand, observed_stars={1: 1, 2: 2, 3: 1, 11: 2})
        self.assertEqual(len(eq), 1)
        self.assertEqual(eq[0][1], 3, f"Expected 伤魂鸟 on tracked 山风 slot 3 (NOT untracked slot 2 薰!), got {eq}")

    def test_v132_no_impossible_dup_clones_and_smart_pending_seed(self) -> None:
        from collections import Counter
        import numpy as np
        from chess_pro.runner import LiveChessRunner, REFRESH_XY

        # 1) Regression for 4f0169 (3x 2* komatsumaru) & 6bf1e0 (2x 2* ubume):
        #    record_deploy(..., allow_duplicate=True) MUST NEVER allow 2x 2* when ledger<6 or 3x identical stars!
        b = ChessBrain("qijiaoshan", policy_mode="rule")
        b.update_hud(round_no=21, level=8, gold=10, hp=20)
        b.owned_copies_ledger["komatsumaru"] = 3
        b.observed_stars = {1: 2, 2: 2, 3: 2, 4: 2, 6: 2, 7: 2, 8: 2, 10: 2}
        for sl_f, rom_f in ((1, "ichimoku_ren"), (2, "kaoru"), (3, "shiki"), (6, "hakurou"), (7, "hotarugusa"), (10, "yamakaze"), (11, "kotodama")):
            b.record_deploy(rom_f, sl_f, is_worker=False, star=2)
        b.record_deploy("komatsumaru", 4, is_worker=False, star=2, allow_duplicate=True)
        b.record_soul_equipped(4, "fuyi")
        # Slot shift to 8 on full 8/8 board with only 3 owned copies MUST move (not clone) komatsumaru 2* and carry fuyi!
        b.record_deploy("komatsumaru", 8, is_worker=False, star=2, allow_duplicate=True)
        k_slots = [sl for sl, bu in b.board.items() if bu.romaji == "komatsumaru"]
        self.assertEqual(k_slots, [8], f"Expected single shifted komatsumaru at slot 8, got {k_slots}")
        self.assertIn("fuyi", b.slot_souls.get(8, []))
        # Even with >=6 copies (two 2* legal), a 3rd 2* is mathematically impossible (3x2* merges to 3*)!
        b.owned_copies_ledger["komatsumaru"] = 7
        b.observed_stars = {4: 2, 8: 2, 12: 2}
        b.record_deploy("komatsumaru", 4, is_worker=False, star=2, allow_duplicate=True)
        b.record_deploy("komatsumaru", 12, is_worker=False, star=2, allow_duplicate=True)
        k_slots2 = [sl for sl, bu in b.board.items() if bu.romaji == "komatsumaru" and bu.star == 2]
        self.assertLessEqual(len(k_slots2), 2, f"Never >=3 identical 2* copies on board! got {k_slots2}")

        # 2) Regression for 3012b3 R22 (G=58 HP=3): unswappable P2 bench clutter MUST NOT inflate pending_bench_units
        #    and stop rolling at rem=8 with 58g unspent!
        class _Dev58:
            def __init__(self):
                self.taps = []
            def screenshot(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)
            def tap(self, x, y, after_s=0.0):
                self.taps.append((x, y))

        class _Vis58:
            def __init__(self):
                self.calls = 0
            def is_game_over(self, rgb): return False
            def is_grigri_visible(self, rgb): return False
            def is_shop_open(self, rgb): return True
            def read_round_mode_time(self, rgb):
                self.calls += 1
                return (22, "备", 8 if self.calls == 1 else 2)
            def read_gold(self, rgb): return 58
            def read_level(self, rgb): return 8
            def read_exp(self, rgb): return (0, 66)
            def read_free_refresh(self, rgb): return 0
            def scan_shop(self, rgb, ocr_unknowns=True):
                return [
                    ShopCard(5, "kappa", "河童", 1, (440, 155)),
                    ShopCard(4, "kaoru", "薰", 1, (620, 155)),
                    ShopCard(3, "hakurou", "白狼", 1, (800, 155)),
                    ShopCard(2, "kaku", "觉", 1, (990, 155)),
                    ShopCard(1, "yamausagi", "山兔", 1, (1180, 155)),
                ]

        dev58 = _Dev58()
        runner58 = LiveChessRunner.__new__(LiveChessRunner)
        runner58.device = dev58
        runner58.vision = _Vis58()
        runner58.debug_shots = False
        runner58._match_events = []
        runner58._bought_since_hand = Counter()
        runner58._round_bench_recoveries = 0
        runner58._round_carry_sell_recoveries = 0
        runner58._round_touched_slots = set()
        runner58._handle_wanted_invite = lambda rgb, game_id="", round_no=0: (False, rgb)
        runner58.ensure_shop_state = lambda want_open=True: True
        runner58._log_event = lambda *a, **kw: None
        runner58._maybe_cache_s4_template = lambda *a, **kw: None

        b_hs = ChessBrain("hanshuang", policy_mode="rule")
        b_hs.update_hud(round_no=22, level=8, gold=58, exp_cur=0, exp_max=66, hp=3)
        for sl, rom in (
            (1, "yuki_onna"), (2, "yuki_douji"), (4, "keisei_chihime"),
            (6, "fuu_youkunn"), (8, "zenhyou_setsunajo"), (10, "yuki_gozen"),
        ):
            b_hs.record_deploy(rom, sl, is_worker=False, star=2)
        b_hs.update_observed_bonds({"寒霜": 6})
        # Bench has 2 unswappable 1* P2 cards (plan_worker_swap returns None) -> MUST roll at rem=8 with 58g!
        clutter_hand = [
            HandCard("shikigami", "kachou_fuugetsu", "花鸟卷", (250, 628), (220, 560, 60, 110), 0.96, star=1),
            HandCard("shikigami", "aoandon", "青行灯", (350, 628), (320, 560, 60, 110), 0.96, star=1),
        ]
        runner58._do_shop_and_economy(
            "test_58g", b_hs, phase_mode="备", min_rem_s=3, hand_size_est=len(clutter_hand), initial_hand=clutter_hand
        )
        self.assertIn(REFRESH_XY, dev58.taps, f"3 HP with 58g & unswappable P2 bench clutter MUST roll! taps={dev58.taps}")

        # 3) Regression for a9f2a1 (2* hangan chase_3star=True holding 阴摩罗/贝吹坊 while 5-cost 阎魔 has 0 souls):
        #    plan_soul_strips & should_strip_soul_from MUST strip hangan for enma!
        b_mf = ChessBrain("mingfu", policy_mode="rule")
        b_mf.update_hud(round_no=22, level=8, gold=10, hp=30)
        b_mf.record_deploy("hangan", 6, is_worker=False, star=2)
        b_mf.record_soul_equipped(6, "yinmoluo")
        b_mf.record_deploy("enma", 10, is_worker=False, star=1)
        self.assertIn(6, b_mf.plan_soul_strips(observed_stars={6: 2, 10: 1}))
        self.assertTrue(b_mf.should_strip_soul_from(6, "yinmoluo", observed_stars={6: 2, 10: 1}))


if __name__ == "__main__":
    unittest.main()
