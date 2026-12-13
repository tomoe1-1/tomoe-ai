"""Regression tests for tomoe1 recurring runtime failures (2026-12-12):
1. Chess exit (scoreboard top-left header tap + return_to_courtyard settlement handling)
   and cross-task page_chess_result recovery.
2. Duel passive-skill modal ("部分被动阴阳术已卸下，是否一键装备？" -> click "忽略")
   in Duel, cross-task, and courtyard return.
3. WantedQuests C_SPECIAL_MAIN blind-click guard on page=None / non-special courtyard,
   plus stray 10x summon result panel safe "确定" exit (never clicking "再次召唤").
4. Pets unobstructed doorway CV binding (tolerant to floating mail bubble over right roof)
   and deterministic page_main entry.
5. WeeklyPurchase itachi_coin_shop failure isolation so Recovery-reached-main retries
   mall entry instead of cascade-failing all 6 mall sections.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OAS_DIR = ROOT / "oas_embedded"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OAS_DIR) not in sys.path:
    sys.path.insert(0, str(OAS_DIR))

from server import action_policy, teacher_student


def _fake_ocr_item(text: str, x0: int, y0: int, x1: int, y1: int):
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return SimpleNamespace(ocr_text=text, box=box)


class Tomoe1FixesTests(unittest.TestCase):
    def test_new_click_labels_not_denied_by_action_policy(self):
        for lab in (
            "click:C_DUEL_PASSIVE_IGNORE",
            "click:C_CHESS_RESULT_CONTINUE",
            "click:C_PET_HOUSE_DOOR",
            "click:C_RESULT_PANEL_CONFIRM_EXIT",
        ):
            self.assertNotEqual(action_policy.classify(lab), "deny", f"{lab} unexpectedly denied")

    def test_chess_ensure_lobby_clicks_return_lobby_not_header_and_escapes_duel_modal(self):
        from chess_pro.runner import LiveChessRunner

        taps = []
        frames = iter([
            np.zeros((720, 1280, 3), dtype=np.uint8),  # scoreboard frame
            np.zeros((720, 1280, 3), dtype=np.uint8),  # lobby frame
        ])
        screens = iter(["unknown", "lobby"])

        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner.device = SimpleNamespace(
            screenshot=lambda: next(frames),
            tap=lambda x, y, **kw: taps.append((x, y)),
            check_stop=lambda: None,
        )
        runner._handle_wanted_invite = lambda rgb: (False, rgb)
        runner.vision = SimpleNamespace(
            observe=lambda rgb: SimpleNamespace(screen=next(screens)),
            appear_ui=lambda *a, **kw: None,
            ocr_boxes=lambda rgb, roi, min_score=0.65: [
                ("百鬼棋局 · 第六名", 0.99, (25, 18, 340, 68)),
                ("名次", 0.99, (30, 82, 95, 110)),
                ("返回大厅", 0.99, (30, 640, 230, 696)),
                ("再来一局", 0.99, (1050, 640, 1250, 696)),
            ],
        )
        res = runner.ensure_chess_lobby_or_game(timeout_s=5.0)
        self.assertEqual(res, "lobby")
        self.assertEqual(taps, [(130, 668)])

        # Stray Duel passive modal should click "忽略", never loop blindly
        taps2 = []
        frames2 = iter([
            np.zeros((720, 1280, 3), dtype=np.uint8),
            np.zeros((720, 1280, 3), dtype=np.uint8),
        ])
        screens2 = iter(["unknown", "lobby"])
        runner.device = SimpleNamespace(
            screenshot=lambda: next(frames2),
            tap=lambda x, y, **kw: taps2.append((x, y)),
            check_stop=lambda: None,
        )
        runner.vision = SimpleNamespace(
            observe=lambda rgb: SimpleNamespace(screen=next(screens2)),
            appear_ui=lambda *a, **kw: None,
            ocr_boxes=lambda rgb, roi, min_score=0.65: [
                ("部分被动阴阳术已卸下，是否一键装备？", 0.99, (440, 288, 840, 340)),
                ("忽略", 1.0, (492, 420, 560, 456)),
                ("一键装备", 0.99, (687, 422, 816, 455)),
            ],
        )
        res2 = runner.ensure_chess_lobby_or_game(timeout_s=5.0)
        self.assertEqual(res2, "lobby")
        self.assertEqual(taps2, [(526, 438)])

    def test_chess_return_to_courtyard_finishes_gameover_and_result_rank_first(self):
        from chess_pro.runner import LiveChessRunner

        stage_seq = ["game_over", "result_rank", "lobby", "entertainment", "town", "main", "main"]
        idx = {"i": 0}
        events = []

        def _next_rgb():
            st = stage_seq[min(idx["i"], len(stage_seq) - 1)]
            idx["i"] += 1
            return st  # sentinel string passed through mocked vision

        runner = LiveChessRunner.__new__(LiveChessRunner)
        runner.device = SimpleNamespace(
            screenshot=_next_rgb,
            tap=lambda x, y, **kw: events.append(("tap", x, y)),
            check_stop=lambda: None,
        )
        runner._handle_wanted_invite = lambda rgb: (False, rgb)
        runner._dismiss_game_over = lambda rgb: events.append(("dismiss_game_over", rgb))
        runner._exit_result_rank = lambda rgb: events.append(("exit_result_rank", rgb))

        def _appear_ui(rgb, key, roi, thr):
            if rgb == "lobby" and key == "ui_ui_back_yellow":
                return (40, 40)
            if rgb == "entertainment" and key == "page_check_entertainment":
                return (180, 30)
            if rgb == "entertainment" and key == "ui_ui_back_yellow":
                return (40, 40)
            if rgb == "town" and key == "page_check_town":
                return (800, 120)
            if rgb == "town" and key == "page_town_goto_main":
                return (600, 260)
            if rgb == "main" and key == "page_check_main":
                return (100, 120)
            return None

        runner.vision = SimpleNamespace(
            is_game_over=lambda rgb: rgb == "game_over",
            is_result_rank=lambda rgb: rgb == "result_rank",
            is_lobby=lambda rgb: rgb == "lobby",
            appear_ui=_appear_ui,
            ocr_boxes=lambda *a, **kw: [],
        )
        ok = runner.return_to_courtyard()
        self.assertTrue(ok)
        self.assertEqual(events[0], ("dismiss_game_over", "game_over"))
        self.assertEqual(events[1], ("exit_result_rank", "result_rank"))
        self.assertIn(("tap", 40, 40), events)
        self.assertIn(("tap", 600, 260), events)

    def test_cross_task_page_chess_result_escape_and_courtyard_return(self):
        pol = teacher_student.HybridTeacherPolicy.__new__(teacher_student.HybridTeacherPolicy)
        pol.task = "KekkaiUtilize"
        runner = SimpleNamespace(device=SimpleNamespace(image=None))
        pol.live = SimpleNamespace(runner=runner, stats={}, _click_cooldown={})
        pol._recent_actions = []
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._emit = lambda **kw: None
        pol._cr = teacher_student._CourtyardReturnLifecycle()
        pol._cr.pending = True
        pol._cr.trigger_reason = "time_budget_courtyard_return"

        # Stage 3 scoreboard: I_CHESS_RANK_GOTO_LOBBY visible -> click it
        pol._rule_appears = lambda *names: "I_CHESS_RANK_GOTO_LOBBY" in names
        st = SimpleNamespace(page="page_chess_result", prev_target=None, last_changed=True, steps_in_page=0)
        res = pol._handle_task_oas_lifecycle(st, "page_chess_result")
        self.assertEqual(res, ("click:I_CHESS_RANK_GOTO_LOBBY", 0.96, "oas_modal_action"))

        # Stage 2 banner ("第五名 点击空白处继续"): no button visible -> safe continue click
        pol._rule_appears = lambda *names: False
        res2 = pol._handle_task_oas_lifecycle(st, "page_chess_result")
        self.assertEqual(res2, ("click:C_CHESS_RESULT_CONTINUE", 0.96, "oas_modal_action"))
        self.assertTrue(hasattr(runner, "C_CHESS_RESULT_CONTINUE"))

        # Landed on page_chess -> non-Chess task exits immediately via I_UI_BACK_YELLOW
        pol._rule_appears = lambda *names: "I_UI_BACK_YELLOW" in names
        res3 = pol._handle_task_oas_lifecycle(st, "page_chess")
        self.assertEqual(res3, ("click:I_UI_BACK_YELLOW", 0.96, "oas_modal_action"))

        # Courtyard return on page_chess_result for non-Chess task clicks I_CHESS_RANK_GOTO_LOBBY
        pol._rule_appears = lambda *names: "I_CHESS_RANK_GOTO_LOBBY" in names
        pol._draft_temp_leave_appears = lambda r: False
        pol._duel_passive_prompt_ignore_action = lambda r, pg: None
        pol._confirm_oas_page_progress = lambda *a, **kw: None
        pol._reset_device_stuck_timer = lambda: None
        lab_cr, _, src_cr = pol._drive_generic_courtyard_return("page_chess_result")
        self.assertEqual((lab_cr, src_cr), ("click:I_CHESS_RANK_GOTO_LOBBY", "return_to_courtyard"))

    def test_duel_passive_prompt_modal_dismissed_in_duel_crosstask_and_courtyard_return(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_ocr = SimpleNamespace(
            detect_and_ocr=lambda im, logDisplay=False: [
                _fake_ocr_item("部分被动阴阳术已卸下，是否一键装备？", 29, 18, 431, 75),
                _fake_ocr_item("忽略", 82, 150, 150, 186),
                _fake_ocr_item("一键装备", 277, 152, 406, 185),
            ]
        )

        def _make_pol(task: str):
            pol = teacher_student.HybridTeacherPolicy.__new__(teacher_student.HybridTeacherPolicy)
            pol.task = task
            runner = SimpleNamespace(device=SimpleNamespace(image=img))
            pol.live = SimpleNamespace(runner=runner, stats={}, _click_cooldown={})
            pol._recent_actions = []
            pol._duel_passive_modal_ocr = fake_ocr
            pol._unban_labels = lambda *a, **kw: None
            pol._clear_device_click_history = lambda: None
            pol._any_battle_or_settlement_visible = lambda: False
            pol._rule_appears = lambda *names: "I_D_BATTLE" in names or "I_UI_BACK_YELLOW" in names
            pol._draft_temp_leave_appears = lambda r: False
            pol._confirm_oas_page_progress = lambda *a, **kw: None
            pol._reset_device_stuck_timer = lambda: None
            pol._emit = lambda **kw: None
            pol._duel_combat_seen = False
            pol._cr = teacher_student._CourtyardReturnLifecycle()
            pol._cr.pending = True
            pol._cr.trigger_reason = "time_budget_courtyard_return"
            return pol, runner

        st = SimpleNamespace(page="page_duel", prev_target="I_D_BATTLE", last_changed=False, steps_in_page=1)

        # 1) Inside Duel: clicks C_DUEL_PASSIVE_IGNORE instead of I_D_BATTLE
        pol_d, r_d = _make_pol("Duel")
        res_d = pol_d._handle_task_oas_lifecycle(st, "page_duel")
        self.assertEqual(res_d, ("click:C_DUEL_PASSIVE_IGNORE", 0.96, "oas_modal_action"))
        box = r_d.C_DUEL_PASSIVE_IGNORE.roi_front
        cx = box[0] + box[2] // 2
        cy = box[1] + box[3] // 2
        self.assertTrue(450 <= cx <= 590 and 400 <= cy <= 470, f"unexpected ignore click center {(cx, cy)}")

        # 2) Cross-task (KekkaiUtilize stranded on page_duel): clicks C_DUEL_PASSIVE_IGNORE
        pol_ku, _ = _make_pol("KekkaiUtilize")
        res_ku = pol_ku._handle_task_oas_lifecycle(st, "page_duel")
        self.assertEqual(res_ku, ("click:C_DUEL_PASSIVE_IGNORE", 0.96, "oas_modal_action"))

        # 3) Courtyard return on page_duel: dismisses modal before trying I_UI_BACK_YELLOW
        lab_cr, _, src_cr = pol_ku._drive_generic_courtyard_return("page_duel")
        self.assertEqual((lab_cr, src_cr), ("click:C_DUEL_PASSIVE_IGNORE", "return_to_courtyard"))

    def test_duel_passive_prompt_real_screenshot_a5be20bf(self):
        shot = ROOT / "data" / "model-runs" / "a5be20bf" / "cleanup" / "frame_01.png"
        if not shot.is_file():
            self.skipTest("a5be20bf screenshot not present")
        bgr = cv2.imread(str(shot))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pol = teacher_student.HybridTeacherPolicy.__new__(teacher_student.HybridTeacherPolicy)
        pol.task = "Duel"
        pol._any_battle_or_settlement_visible = lambda: False
        runner = SimpleNamespace(device=SimpleNamespace(image=rgb))
        act = pol._duel_passive_prompt_ignore_action(runner, "page_duel")
        self.assertEqual(act, "click:C_DUEL_PASSIVE_IGNORE")
        box = runner.C_DUEL_PASSIVE_IGNORE.roi_front
        cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
        self.assertTrue(460 <= cx <= 585 and 410 <= cy <= 465, f"ignore center out of button: {(cx, cy)}")

    def test_wanted_special_main_guarded_and_summon_result_clicks_confirm_only(self):
        from trace.live import LiveRunner

        # 1) trace/live.py prefer list must NEVER include C_SPECIAL_MAIN on page=None or when special_main=False
        lr = LiveRunner.__new__(LiveRunner)
        lr.task = "WantedQuests"
        lr.runner = SimpleNamespace(special_main=False)
        lr._prefer_gate_for_test = None
        # Inspect prefer by running _pick_unbanned logic indirectly via source check / small harness:
        # Call _pets_bind_house_template separately; here verify teacher_student.py respects special_main=False
        pol = teacher_student.HybridTeacherPolicy.__new__(teacher_student.HybridTeacherPolicy)
        pol.task = "WantedQuests"
        runner = SimpleNamespace(
            device=SimpleNamespace(image=None),
            special_main=False,
            C_SPECIAL_MAIN=object(),
        )
        pol.live = SimpleNamespace(runner=runner, stats={}, _click_cooldown={})
        pol._recent_actions = []
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._rule_appears = lambda *names: False
        pol._reset_device_stuck_timer = lambda: None
        pol._emit = lambda **kw: None
        pol._generic_battle_saw_settlement = False
        pol._wq_current_route_type = None
        pol._wq_phase = "open_panel"
        pol._wq_special_main_clicks = 0
        pol._wq_seal_miss_polls = 0
        pol._wq_get_invite_config = lambda r: (False, "")
        pol._wq_analyze_invite_modal = lambda r: {"is_open": False}
        pol._wq_has_reward_box = lambda r: False
        pol._wq_get_unwanted_boss_names = lambda r: []
        st = SimpleNamespace(page="page_main", prev_target=None, last_changed=True, steps_in_page=0)
        res = pol._handle_task_oas_lifecycle(st, "page_main")
        # Must wait/probe instead of blindly firing C_SPECIAL_MAIN when special_main is False
        self.assertIsNone(res[0])
        self.assertEqual(pol._wq_special_main_clicks, 0)

        # When special_main=True, C_SPECIAL_MAIN is allowed on page_main
        runner.special_main = True
        res_sp = pol._handle_task_oas_lifecycle(st, "page_main")
        self.assertEqual(res_sp, ("click:C_SPECIAL_MAIN", 0.96, "oas_modal_action"))

        # 2) Stray 10x summon result panel: clicks left "确定" (x < 640), NEVER "再次召唤"
        shot_sum = ROOT / "data" / "model-runs" / "677c8dac" / "cleanup" / "frame_01.png"
        if shot_sum.is_file():
            bgr = cv2.imread(str(shot_sum))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            r_sum = SimpleNamespace(device=SimpleNamespace(image=rgb))
            act_sum = pol._stray_summon_result_confirm_action(r_sum, None)
            self.assertEqual(act_sum, "click:C_RESULT_PANEL_CONFIRM_EXIT")
            box = r_sum.C_RESULT_PANEL_CONFIRM_EXIT.roi_front
            cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
            self.assertTrue(415 <= cx <= 595 and 610 <= cy <= 685, f"confirm center out of button: {(cx, cy)}")

    def test_pets_doorway_binding_on_real_tomoe1_mail_and_deterministic_entry(self):
        from trace.live import LiveRunner

        shot_t1 = ROOT / "data" / "model-runs" / "e3521a8f" / "cleanup" / "frame_01.png"
        shot_t2 = ROOT / "data" / "model-runs" / "2eb0e991" / "cleanup" / "frame_01.png"
        shot_duel = ROOT / "data" / "model-runs" / "a5be20bf" / "cleanup" / "frame_01.png"
        if not (shot_t1.is_file() and shot_t2.is_file() and shot_duel.is_file()):
            self.skipTest("courtyard/duel screenshots not present")

        for tag, shot, is_main, expect_ok in (
            ("tomoe1_mail", shot_t1, True, True),
            ("tomoe2_clean", shot_t2, True, True),
            ("tomoe1_duel_not_main", shot_duel, False, False),
        ):
            rgb = cv2.cvtColor(cv2.imread(str(shot)), cv2.COLOR_BGR2RGB)
            check_main = object()
            house_stub = object()
            fake_runner = SimpleNamespace(
                I_CHECK_MAIN=check_main,
                I_PET_HOUSE=house_stub,
                device=SimpleNamespace(image=rgb),
                screenshot=lambda: None,
                appear=lambda rule: (rule is check_main and is_main),
            )
            lr = LiveRunner.__new__(LiveRunner)
            lr.oas_repo = str(OAS_DIR)
            lr.runner = fake_runner
            lr._emit = lambda **kw: None
            ok = lr._pets_bind_house_template()
            self.assertEqual(ok, expect_ok, f"mismatch on {tag}")
            if expect_ok:
                self.assertTrue(hasattr(fake_runner, "C_PET_HOUSE_DOOR"))
                box = fake_runner.C_PET_HOUSE_DOOR.roi_front
                cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
                # Dead center of pet house doorway, strictly left/below the floating mail envelope (x>=1055, y<=425)
                self.assertTrue(1010 <= cx <= 1052 and 428 <= cy <= 465, f"{tag} doorway center {(cx, cy)}")

        # Verify Pets _handle_task_oas_lifecycle clicks C_PET_HOUSE_DOOR deterministically on page_main
        rgb_t1 = cv2.cvtColor(cv2.imread(str(shot_t1)), cv2.COLOR_BGR2RGB)
        check_main = object()
        fake_runner = SimpleNamespace(
            I_CHECK_MAIN=check_main,
            I_PET_HOUSE=object(),
            device=SimpleNamespace(image=rgb_t1),
            screenshot=lambda: None,
            appear=lambda rule: rule is check_main,
        )
        lr = LiveRunner.__new__(LiveRunner)
        lr.oas_repo = str(OAS_DIR)
        lr.runner = fake_runner
        lr._emit = lambda **kw: None

        pol = teacher_student.HybridTeacherPolicy.__new__(teacher_student.HybridTeacherPolicy)
        pol.task = "Pets"
        pol.live = lr
        pol._recent_actions = []
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._rule_appears = lambda *names: False
        pol._emit = lambda **kw: None
        st = SimpleNamespace(page="page_main", prev_target=None, last_changed=True, steps_in_page=0)
        res = pol._handle_task_oas_lifecycle(st, "page_main")
        self.assertEqual(res, ("click:C_PET_HOUSE_DOOR", 0.96, "oas_modal_action"))

    def test_weekly_purchase_itachi_failure_retries_mall_entry_no_cascade(self):
        from module.exception import TaskRecoveryFailed

        calls = []
        events = []
        state = {"page": "page_main", "mall_attempts": 0}
        vis = {"I_CHECK_MAIN"}

        class FakeRule:
            def __init__(self, nm):
                self.name = nm
            def match(self, img):
                return self.name in vis

        rules = {n: FakeRule(n) for n in ("I_CHECK_MAIN", "I_CHECK_MALL", "I_ITACHI_SHOP_CHECK", "I_ITACHI_SHOP_CLOSE", "I_CHECK_CHESS")}

        wp_cfg = SimpleNamespace(
            thousand_things=SimpleNamespace(enable=False),
            shrine=SimpleNamespace(enable=False),
            guild_store=SimpleNamespace(enable=False),
            itachi_coin_shop=SimpleNamespace(itachi_coin_buy_jade=True),
            consignment=SimpleNamespace(enable=False),
            scales=SimpleNamespace(enable=True, orochi_scales=1),
            bondlings=SimpleNamespace(enable=False),
            special_room=SimpleNamespace(enable=True, totem_pass=True),
            honor_room=SimpleNamespace(enable=True, mystery_amulet=1),
            friendship_points=SimpleNamespace(enable=True, broken_amulet=1),
            medal_room=SimpleNamespace(enable=True, broken_amulet=1),
            charisma=SimpleNamespace(enable=True, mystery_amulet=1),
        )

        class FakeWPRunner:
            def __init__(self):
                self.device = SimpleNamespace(image=None, click_record_clear=lambda: None, stuck_record_clear=lambda: None)
                self.config = SimpleNamespace(weekly_purchase=wp_cfg, model=SimpleNamespace(weekly_purchase=wp_cfg))
                for k, v in rules.items():
                    setattr(self, k, v)

            def screenshot(self):
                return None

            def appear(self, rule):
                return getattr(rule, "name", None) in vis

            def click(self, rule):
                calls.append(f"click:{getattr(rule, 'name', '')}")
                return True

            def appear_then_click(self, rule, interval=0.5):
                return False

            def execute_itachi_coin_shop(self, con):
                calls.append("itachi_coin_shop")
                vis.clear()  # leftover dialog hides page_itachi_shop
                raise TaskRecoveryFailed("Itachi card did not open; purchase state remains unknown")

            def goto_page(self, target, **kw):
                tname = getattr(target, "name", str(target))
                calls.append(f"goto:{tname}")
                if "mall" in tname:
                    state["mall_attempts"] += 1
                    if state["mall_attempts"] == 1:
                        # Simulate OAS ESC recovery returning cleanly to page_main then raising Recovery reached main
                        vis.clear(); vis.add("I_CHECK_MAIN")
                        state["page"] = "page_main"
                        raise TaskRecoveryFailed("Recovery reached main or changed the failed page; restart task from its entry")
                    vis.clear(); vis.add("I_CHECK_MALL")
                    state["page"] = "page_mall"
                elif "main" in tname:
                    vis.clear(); vis.add("I_CHECK_MAIN")
                    state["page"] = "page_main"

            def back_mall(self):
                calls.append("back_mall")

            def execute_scales(self): calls.append("scales")
            def execute_special(self): calls.append("special_room")
            def execute_honor(self): calls.append("honor_room")
            def execute_friendship(self): calls.append("friendship_points")
            def execute_medal(self): calls.append("medal_room")
            def execute_charisma(self): calls.append("charisma")

        runner = FakeWPRunner()
        live = SimpleNamespace(
            runner=runner,
            stats={},
            _click_cooldown={},
            _resolve_rule=lambda nm: getattr(runner, nm, None) or rules.get(nm),
            _label_likely_executable=lambda lab: True,
            _identify_page=lambda settled=False: state["page"],
            _backrow_progress_stop=lambda pg: None,
            _queue_progress_stop=lambda pg: None,
        )
        pol = teacher_student.HybridTeacherPolicy(
            "WeeklyPurchase",
            base_model=SimpleNamespace(
                predict_with_backoff=lambda s, thr: (None, 0.0, "abstain"),
                predict_topk=lambda s, k=5: [],
                predict_one=lambda s: (None, 0.0),
            ),
            llm_callable=lambda msgs: ('{"selected":null}', {}),
            sink=events.append,
            enable_archive=False,
        )
        pol.bind_live_runner(live)
        reason, _ = pol._wp_execute_configured_shops(runner, "page_main")
        self.assertEqual(reason, "weekly_purchase_incomplete")
        # Only itachi_coin_shop failed; ALL 6 mall sections succeeded!
        self.assertEqual([f["section"] for f in pol._wp_failed_sections], ["itachi_coin_shop"])
        self.assertEqual(
            pol._wp_completed_sections,
            ["scales", "special_room", "honor_room", "friendship_points", "medal_room", "charisma"],
        )
    def _cr_pol(self, task, visible, settled=False):
        pol = teacher_student.HybridTeacherPolicy.__new__(teacher_student.HybridTeacherPolicy)
        pol.task = task
        runner = SimpleNamespace(device=SimpleNamespace(image=None))
        cancels = []
        pol.live = SimpleNamespace(
            runner=runner, stats={}, _click_cooldown={},
            _cancel_battle_exit_dialog=lambda reason="": cancels.append(reason) or True,
        )
        pol._recent_actions = []
        pol._unban_labels = lambda *a, **kw: None
        pol._clear_device_click_history = lambda: None
        pol._any_battle_or_settlement_visible = lambda: False
        pol._rule_appears = lambda *names: any(n in visible for n in names)
        pol._draft_temp_leave_appears = lambda r: False
        pol._duel_passive_prompt_ignore_action = lambda r, pg: None
        pol._confirm_oas_page_progress = lambda *a, **kw: None
        pol._reset_device_stuck_timer = lambda: None
        pol._emit = lambda **kw: None
        pol._generic_battle_saw_settlement = settled
        pol._cr = teacher_student._CourtyardReturnLifecycle()
        pol._cr.pending = True
        pol._cr.trigger_reason = "time_budget_courtyard_return"
        return pol, cancels

    def test_demon_encounter_hall_and_hunt_settled_exit_dialog_confirmed_not_cancel_loop(self):
        # cb1388b3: time budget expired while waiting in boss gather hall -> must confirm leave
        pol, cancels = self._cr_pol("DemonEncounter", {"I_EXIT_ENSURE", "I_UI_CANCEL", "I_UI_BACK_CIRCLE"})
        lab, _, src = pol._drive_generic_courtyard_return("page_demon_encounter")
        self.assertEqual((lab, src), ("click:I_EXIT_ENSURE", "return_to_courtyard"))
        self.assertEqual(cancels, [])
        # cc913f72: Hunt settled, leaving room pops exit dialog on page=None -> confirm
        pol_h, cancels_h = self._cr_pol("Hunt", {"I_EXIT_ENSURE", "I_UI_CANCEL"}, settled=True)
        lab_h, _, src_h = pol_h._drive_generic_courtyard_return(None)
        self.assertEqual((lab_h, src_h), ("click:I_EXIT_ENSURE", "return_to_courtyard"))
        # Hunt NOT yet settled (mid battle) -> must still cancel, never confirm
        pol_hb, _ = self._cr_pol("Hunt", {"I_EXIT_ENSURE", "I_UI_CANCEL"}, settled=False)
        lab_hb, _, _ = pol_hb._drive_generic_courtyard_return(None)
        self.assertEqual(lab_hb, "click:I_UI_CANCEL")

    def test_itachi_tooltip_detected_on_real_frame(self):
        shot = ROOT / "data" / "itachi_debug" / "last_card_open_fail.png"
        if not shot.is_file():
            self.skipTest("itachi debug frame not present")
        from tasks.WeeklyPurchase.itachi_shop import ItachiCoinShop
        rgb = cv2.cvtColor(cv2.imread(str(shot)), cv2.COLOR_BGR2RGB)
        shop = ItachiCoinShop.__new__(ItachiCoinShop)
        shop.device = SimpleNamespace(image=rgb)
        self.assertTrue(shop._itachi_detail_tooltip_visible())
        shop.device = SimpleNamespace(image=np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertFalse(shop._itachi_detail_tooltip_visible())


if __name__ == "__main__":
    unittest.main()
