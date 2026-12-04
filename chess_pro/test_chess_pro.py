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
        brain.record_deploy("omoikane", 1, star=1)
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
        from chess_pro.policy_model import ChessProPolicyValueNet

        # With only 1x 3* at Lv6 R15 and 62g, qijiaoshan (reroll6) MUST hold Lv6 & refresh for 2nd 3*!
        net = ChessProPolicyValueNet()
        net.predict_economy_probs = lambda _feat: {"stop": 0.05, "level_up": 0.90, "refresh": 0.05}  # type: ignore[method-assign]
        brain = ChessBrain("qijiaoshan", policy_mode="hybrid", policy_net=net)
        brain.update_hud(round_no=15, gold=62, level=6, exp_cur=0, exp_max=28, hp=60)
        brain.record_deploy("kaoru", 2, star=3)
        brain.record_deploy("hotarugusa", 4, star=2)
        self.assertEqual(brain.target_level_for_round(), 6)
        self.assertEqual(brain.decide_economy_action(), "refresh")

        # With 2x chase 3* at Lv6 R16, 七角山 STILL stays at Lv6 and rolls for 3rd 3* (more 3* = huge 七角山 scaling!);
        # once 3x chase 3* hit at Lv6 R16 with 62g, target level unlocks Lv7 and pushes level_up!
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
        self.assertGreaterEqual(score_grigri("经验御守·参", "gold", pb_hs, 5), 65.0)

        # 3) Live-verified S4 unit fixes & Bilibili 寒易 (4寒霜+4易形)
        self.assertEqual(UNIT_BY_ROMAJI["yamakaze"].cost, 2)
        self.assertIn("追击", UNIT_BY_ROMAJI["hakurou"].bonds)
        self.assertIn("分裂", UNIT_BY_ROMAJI["komatsumaru"].bonds)
        for rom in ("kingyohime", "ootakemaru", "suzuka_gozen", "zenhyou_setsunajo", "yuki_gozen"):
            self.assertIn(rom, pb_hs.unit_map)

        # 4) fast8 at Lv8 R20 G=46 HP=46 unstabilized MUST drop reserve to 30 and roll (not die holding 46g!)
        b_lv8 = ChessBrain("dajiangshan", policy_mode="rule")
        b_lv8.update_hud(round_no=20, gold=46, level=8, exp_cur=0, exp_max=56, hp=46, alive_players=6)
        self.assertEqual(b_lv8.gold_reserve(), 30)
        self.assertEqual(b_lv8.decide_economy_action(), "refresh")

        # 5) Hybrid mode NEVER lets neural 'stop' override slow-rolling excess zero-interest gold (60g > 50g)!
        net = ChessProPolicyValueNet()
        net.loaded = True
        net.predict_economy_probs = lambda _f: {"stop": 0.95, "level_up": 0.03, "refresh": 0.02}  # type: ignore[method-assign]
        b_rr6 = ChessBrain("qijiaoshan", policy_mode="hybrid", policy_net=net)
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

        # 5) 4-cost core lineup unit (aoandon) not yet 2* is protected on 8-card bench cleanup!
        b4 = ChessBrain("liuhuo", policy_mode="rule")
        b4.update_hud(round_no=20, gold=25, level=8, hp=55)
        bench8 = [HandCard("shikigami", "aoandon", "青行灯", (250, 620), (220, 560, 60, 110), 0.95, star=1)] + [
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

        # 2) Complete 6-piece primary bond coverage for liuhuo & 4-易形 coverage for hanshuang!
        self.assertIn("umi_no_Chou", PLAYBOOKS["hanshuang"].unit_map)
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
        self.assertIn("yamakaze", sell_names)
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

        # 5) liudao (1-piece bond 六道) MUST NOT block replacing untracked 1* trash (河童/古笼火) with P1 core (梦山白藏主/季)!
        b3 = ChessBrain("liudao", policy_mode="rule")
        b3.update_hud(round_no=16, gold=20, level=7, hp=45)
        b3.record_deploy("kujaku_myoo", 4, star=2)
        b3.update_observed_bonds({"六道": 2, "回响": 2})
        hand_ld = [HandCard("shikigami", "yume_san_byakuzou", "梦山白藏主", (500, 630), (470, 560, 60, 110), 0.95, star=1)]
        sw = b3.plan_worker_swap(hand_ld, observed_stars={4: 2, 8: 1, 10: 1})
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
        # 1) ALL 6 low-cost 七角山 units (incl. 小松丸) are chase_3star=True so 七角山 stacks 3~5+ 3*!
        qjs_map = PLAYBOOKS["qijiaoshan"].unit_map
        for rom in ("kaoru", "hotarugusa", "hakurou", "yamakaze", "komatsumaru", "ichimoku_ren"):
            self.assertTrue(qjs_map[rom].chase_3star, f"{rom} should be chase_3star in qijiaoshan")

        # 2) At R19 Lv7 with 3x 3* and 55g, 七角山 MUST stay at Lv7 and roll for 4th 3* instead of pumping Lv8!
        b = ChessBrain("qijiaoshan", policy_mode="rule")
        b.update_hud(round_no=19, gold=55, level=7, exp_cur=16, exp_max=48, hp=45)
        for sl, rom in ((2, "kaoru"), (4, "hotarugusa"), (6, "hakurou")):
            b.record_deploy(rom, sl, star=3)
        for sl, rom in ((8, "komatsumaru"), (10, "yamakaze"), (1, "ichimoku_ren")):
            b.record_deploy(rom, sl, star=2)
        self.assertEqual(b.target_level_for_round(), 7)
        self.assertEqual(b.decide_economy_action(), "refresh")

        # 3) Once 4th 3* hits, Lv8 unlocks cleanly!
        b.record_deploy("yamakaze", 10, star=3)
        self.assertEqual(b.target_level_for_round(), 8)
        self.assertEqual(b.decide_economy_action(), "level_up")

    def test_v68_top2_remaining_rosters(self) -> None:
        # 1) Remaining un-cleared lineups have clean priorities: primary 6-bond units P1, non-primary fillers P2!
        self.assertEqual(PLAYBOOKS["hanshuang"].unit_map["yuki_douji"].priority, 1)
        self.assertEqual(PLAYBOOKS["hanshuang"].unit_map["kingyohime"].priority, 2)
        self.assertEqual(PLAYBOOKS["huyao"].unit_map["kuda_gitsune"].priority, 1)
        self.assertEqual(PLAYBOOKS["huyao"].unit_map["aoandon"].priority, 2)
        self.assertEqual(PLAYBOOKS["liudao"].hakuzosu_protect_pos, 10)
        self.assertFalse(PLAYBOOKS["liudao"].unit_map["kujaku_myoo"].chase_3star)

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

    def test_simulator_smoke_all_lineups(self) -> None:
        for key in PLAYBOOKS:
            res = simulate_lobby(key, seed=42, opponent_mode="mixed")
            self.assertIn(res["rank"], range(1, 9))


if __name__ == "__main__":
    unittest.main()
