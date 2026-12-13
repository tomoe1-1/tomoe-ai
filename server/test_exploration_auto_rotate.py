from __future__ import annotations

import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OAS_ROOT = ROOT / "oas_embedded"
for p in (str(ROOT), str(OAS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from server.teacher_student import HybridTeacherPolicy
from tasks.Component.ReplaceShikigami.assets import ReplaceShikigamiAssets
from tasks.Component.ReplaceShikigami.replace_shikigami import ReplaceShikigami
from tasks.Exploration.assets import ExplorationAssets
from tasks.Exploration.base import BaseExploration
from tasks.Exploration.config import ChooseRarity
from tasks.Utils.config_enum import ShikigamiClass


class _FakeRule:
    def __init__(self, name: str, roi_front=(0, 0, 40, 40)):
        self.name = name
        self.roi_front = tuple(roi_front)
        self.roi_back = tuple(roi_front)

    def match(self, *_args, **_kwargs):
        return True


class _FakeDevice:
    def __init__(self, image=None):
        self.image = image
        self.image_frame_id = 1
        self.click_record = []
        self.clear_count = 0
        self.performance = types.SimpleNamespace(timeout=lambda s: s)

    def click_record_clear(self):
        self.click_record.clear()
        self.clear_count += 1


class _FakeFillTask(BaseExploration):
    def __init__(self, *, start_cur=0, choose_rarity=ChooseRarity.N, scenario="normal_40"):
        # Bypass BaseTask.__init__ (no real emulator/config IO)
        self.device = _FakeDevice()
        self.config = types.SimpleNamespace(
            model=types.SimpleNamespace(
                exploration=types.SimpleNamespace(
                    exploration_config=types.SimpleNamespace(
                        choose_rarity=choose_rarity,
                        limit_time=types.SimpleNamespace(hour=0, minute=30, second=0),
                    ),
                    general_battle_config=types.SimpleNamespace(lock_team_enable=True),
                )
            ),
            exploration=types.SimpleNamespace(
                exploration_config=types.SimpleNamespace(
                    choose_rarity=choose_rarity,
                    limit_time=types.SimpleNamespace(hour=0, minute=30, second=0),
                ),
                general_battle_config=types.SimpleNamespace(lock_team_enable=True),
            ),
        )
        self.cur = start_cur
        self.scenario = scenario
        self.settings_open = True
        self.badge_xs_state: list[int] = []
        self.viewport_idx = 0
        self.clicks: list[str] = []
        self.swipes: list[str] = []
        self.goto_calls: list[str] = []
        self.switch_calls: list[ShikigamiClass] = []
        # Simulate pre-existing Exploration map scroll count == 3 (the exact old deadlock!)
        self.device._exploration_scroll_count = 3
        self.device._exploration_scroll_name = "swipe_background_right"

        # Fake OCR reading self.cur / 50
        self.O_E_ALTERNATE_NUMBER = types.SimpleNamespace(
            ocr=lambda _img: (self.cur, max(0, 50 - self.cur), 50)
        )
        # Fake match_all returning current badge_xs_state
        self.I_E_RATATE_EXSIT = types.SimpleNamespace(
            name="RES_E_RATATE_EXSIT",
            roi_front=(561, 578, 33, 35),
            match_all=lambda image=None, frame_id=None: [
                (0.95, x, 578, 33, 35) for x in self.badge_xs_state
            ],
        )
        self.I_E_ROTATE_EXIST_RIGHT = types.SimpleNamespace(
            name="RES_E_ROTATE_EXIST_RIGHT",
            roi_front=(829, 580, 33, 35),
        )
        self._update_bar_image()

    def _update_bar_image(self):
        # 720x1280 RGB image whose bottom bar changes with viewport_idx unless at list end
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        if self.scenario == "standby_already_selected":
            # Activate purple standby border along y=158..172, x=550..1050 (RGB)
            img[158:172, 550:1050, 0] = 100
            img[158:172, 550:1050, 1] = 40
            img[158:172, 550:1050, 2] = 230
        if self.scenario == "empty_all_max":
            # Simulate reaching list end after 2 swipes (bar stops changing)
            val = min(self.viewport_idx, 2) * 40
        else:
            val = (self.viewport_idx * 53) % 240
        img[480:670, 150:1100, :] = val
        self.device.image = img
        self.device.image_frame_id += 1

    def screenshot(self):
        self.device.image_frame_id += 1
        return self.device.image

    def appear(self, target, *_args, **_kwargs):
        if target is self.I_E_OPEN_SETTINGS:
            return self.settings_open
        if target is self.I_E_ROTATE_EXIST_RIGHT:
            return any(x >= 700 for x in self.badge_xs_state)
        if target is self.I_E_RATATE_EXSIT:
            return bool(self.badge_xs_state)
        return False

    def switch_shikigami_class(self, rarity, **_kwargs):
        self.switch_calls.append(rarity)
        return True

    def click(self, target, *_args, **_kwargs):
        name = getattr(target, "name", str(target))
        self.clicks.append(name)
        if name == self.C_CLICK_STANDBY_TEAM.name:
            # Activate purple border after clicking standby team
            self.device.image[158:172, 550:1050, 0] = 100
            self.device.image[158:172, 550:1050, 1] = 40
            self.device.image[158:172, 550:1050, 2] = 230
            return True
        if name in ("rotate_1", "rotate_2", "rotate_3", "rotate_4"):
            if self.scenario == "normal_40":
                # Each long-click adds 10 identical N cards and marks slots up to right edge as 补
                self.cur += 10
                self.badge_xs_state = [432, 567, 702, 837, 972]
            elif self.scenario == "skip_max_then_fill":
                # First 2 viewports are all 满级 (no progress); viewport >= 2 has Lv1 fodder
                if self.viewport_idx >= 2:
                    self.cur += 10
                    self.badge_xs_state = [432, 567, 702, 837, 972]
            elif self.scenario == "empty_all_max":
                # Never adds anything
                pass
            elif self.scenario == "standby_already_selected":
                self.cur += 40
        return True

    def swipe(self, target, *_args, **_kwargs):
        name = getattr(target, "name", str(target))
        self.swipes.append(name)
        self.viewport_idx += 1
        self._update_bar_image()
        if self.scenario in ("normal_40", "skip_max_then_fill"):
            # Replicate step_0176 -> step_0177: 1 big swipe leaves 5 补 badges on left (max x=696),
            # exposing fresh Card 6 (L_ROTATE_4 at cx=931) immediately!
            if self.badge_xs_state and max(self.badge_xs_state) > 700:
                self.badge_xs_state = [167, 291, 426, 561, 696]
            else:
                self.badge_xs_state = []
        return True

    def goto_page(self, page):
        self.goto_calls.append(str(getattr(page, "name", page)))
        self.settings_open = False


class _FakeSwitchTask(ReplaceShikigami):
    def __init__(self, initial_selected="MATERIAL", wheel_misses=0, close_after=None):
        self.device = _FakeDevice()
        self.current_selected = initial_selected
        self.wheel_open = False
        self.wheel_misses = wheel_misses
        self.close_after = close_after
        self.host_alive = True
        self.shots = 0
        self.clicked_boxes: list[tuple[str, tuple[int, int, int, int]]] = []

    def screenshot(self):
        self.shots += 1
        if self.close_after is not None and self.shots >= self.close_after:
            self.host_alive = False
        return None

    def appear(self, target, *_args, **_kwargs):
        if target is self.I_RS_ALL_SELECTED:
            return self.current_selected == "ALL"
        if target is self.I_RS_MATERIAL_SELECTED:
            return self.current_selected == "MATERIAL"
        if target is self.I_RS_N_SELECTED:
            return self.current_selected == "N"
        if target is self.I_RS_SSR_SELECTED:
            return self.current_selected == "SSR"
        if target is self.I_RS_N:
            return self.wheel_open
        if target is self.I_RS_MATERIAL:
            return self.wheel_open
        return False

    def wait_until_pos_stable(self, _target, **_kwargs):
        return self.wheel_open

    def click(self, target, *_args, **_kwargs):
        name = getattr(target, "name", str(target))
        rf = tuple(getattr(target, "roi_front", (0, 0, 0, 0)))
        self.clicked_boxes.append((name, rf))
        if name in (
            self.I_RS_ALL_SELECTED.name,
            self.I_RS_MATERIAL_SELECTED.name,
            self.I_RS_SSR_SELECTED.name,
            self.I_RS_N_SELECTED.name,
        ):
            self.wheel_open = True
        elif name == self.I_RS_N.name:
            self.wheel_open = False
            if self.wheel_misses > 0:
                self.wheel_misses -= 1
            else:
                self.current_selected = "N"
        elif name == self.I_RS_MATERIAL.name:
            self.wheel_open = False
            self.current_selected = "MATERIAL"
        return True


class ExplorationAutoRotateTests(unittest.TestCase):
    @patch("tasks.Exploration.base.time.sleep", return_value=None)
    def test_fill_shikigami_reaches_40_even_with_stale_map_scroll_count(self, _sleep):
        task = _FakeFillTask(start_cur=0, choose_rarity=ChooseRarity.N, scenario="normal_40")
        res = task.fill_shikigami(raise_on_empty=False)
        self.assertEqual(res["before"], 0)
        self.assertEqual(res["after"], 40)
        self.assertEqual(res["added"], 40)
        self.assertTrue(res["enough"])
        self.assertFalse(res["aborted"])
        self.assertEqual(task.switch_calls, [ShikigamiClass.N])
        # Directly uses L_ROTATE_4 on step_0177-like viewport (max_bu_x=696) instead of tiny swipes!
        self.assertIn("rotate_1", task.clicks)
        self.assertIn("rotate_4", task.clicks)
        self.assertEqual(len(task.swipes), 3)  # 1 big swipe per 10-card batch after batch 1 -> 40/50
        self.assertEqual(len(task.goto_calls), 1)
        # Never corrupts map scroll counter
        self.assertEqual(task.device._exploration_scroll_count, 3)

    @patch("tasks.Exploration.base.time.sleep", return_value=None)
    def test_fill_shikigami_skips_max_level_cards_and_fills_material(self, _sleep):
        task = _FakeFillTask(start_cur=0, choose_rarity=ChooseRarity.S, scenario="skip_max_then_fill")
        res = task.fill_shikigami(raise_on_empty=False)
        self.assertEqual(task.switch_calls, [ShikigamiClass.MATERIAL])
        self.assertEqual(res["after"], 40)
        self.assertTrue(res["enough"])
        self.assertGreaterEqual(len(task.swipes), 5)

    @patch("tasks.Exploration.base.time.sleep", return_value=None)
    def test_fill_shikigami_detects_end_of_list_without_hanging(self, _sleep):
        task = _FakeFillTask(start_cur=0, choose_rarity=ChooseRarity.N, scenario="empty_all_max")
        res = task.fill_shikigami(raise_on_empty=False)
        self.assertEqual(res["after"], 0)
        self.assertFalse(res["enough"])
        # Stops promptly once bottom bar stops changing twice in a row (much earlier than max 24 swipes)
        self.assertLessEqual(len(task.swipes), 6)
        self.assertEqual(len(task.goto_calls), 1)

    @patch("tasks.Exploration.base.time.sleep", return_value=None)
    def test_fill_shikigami_does_not_reclick_active_standby_team(self, _sleep):
        task = _FakeFillTask(start_cur=4, choose_rarity=ChooseRarity.N, scenario="standby_already_selected")
        res = task.fill_shikigami(raise_on_empty=False)
        self.assertEqual(res["after"], 44)
        self.assertNotIn(task.C_CLICK_STANDBY_TEAM.name, task.clicks)

    @patch("tasks.Component.ReplaceShikigami.replace_shikigami.time.sleep", return_value=None)
    def test_switch_shikigami_class_from_non_all_rarity_and_retry_without_too_many_clicks(self, _sleep):
        # Starts on MATERIAL (not ALL!) and misses first N tap -> must still succeed and clear click_record
        task = _FakeSwitchTask(initial_selected="MATERIAL", wheel_misses=1)
        ok = task.switch_shikigami_class(ShikigamiClass.N)
        self.assertTrue(ok)
        self.assertEqual(task.current_selected, "N")
        self.assertGreaterEqual(task.device.clear_count, 3)
        # Centered click on I_RS_N [129,298,47,49] stays strictly inside the center (not edge y=339)
        n_boxes = [box for name, box in task.clicked_boxes if name == task.I_RS_N.name]
        self.assertEqual(len(n_boxes), 2)
        for bx, by, bw, bh in n_boxes:
            self.assertGreaterEqual(bx, 138)
            self.assertLessEqual(bx + bw, 168)
            self.assertGreaterEqual(by, 308)
            self.assertLessEqual(by + bh, 338)

    @patch("tasks.Component.ReplaceShikigami.replace_shikigami.time.sleep", return_value=None)
    def test_switch_shikigami_class_aborts_when_host_modal_closes(self, _sleep):
        task = _FakeSwitchTask(initial_selected="ALL", wheel_misses=99, close_after=2)
        ok = task.switch_shikigami_class(ShikigamiClass.N, keep_alive=lambda: task.host_alive)
        self.assertFalse(ok)

    def _make_exp_policy(self, active: set[str], *, auto_rotate="是", fill_result=None, after_fill_active=None):
        events = []

        class _Runner:
            C_CLICK_SETTINGS = ExplorationAssets.C_CLICK_SETTINGS
            C_AUTO_ROTATE_TOGGLE = ExplorationAssets.C_AUTO_ROTATE_TOGGLE

            def __init__(self):
                self.device = _FakeDevice()
                self.fill_calls = 0
                self._last_fill_result = None
                self.config = types.SimpleNamespace(
                    exploration=types.SimpleNamespace(
                        exploration_config=types.SimpleNamespace(
                            minions_cnt=60,
                            limit_time="00:30:00",
                            exploration_level="第二十八章",
                            user_status="alone",
                            auto_rotate=auto_rotate,
                            choose_rarity="N卡",
                            up_type="up_all",
                            collect_paper_reward=True,
                        ),
                        scrolls=types.SimpleNamespace(scrolls_enable=False),
                        invite_config=types.SimpleNamespace(default_invite=True),
                    )
                )

            def appear(self, rule):
                return getattr(rule, "name", "") in active

            def fill_shikigami(self, raise_on_empty=True):
                self.fill_calls += 1
                self._last_fill_result = dict(fill_result or {"before": 0, "after": 40, "added": 40, "enough": True, "aborted": False})
                if after_fill_active is not None:
                    active.clear()
                    active.update(after_fill_active)
                return self._last_fill_result

            def screenshot(self):
                return None

        runner = _Runner()

        class _Live:
            def __init__(self, r):
                self.runner = r
                self.events = events
                self.stats = {}

            def _resolve_rule(self, name):
                if hasattr(self.runner, name):
                    return getattr(self.runner, name)
                return _FakeRule(name)

            def _emit(self, **kw):
                self.events.append(kw)

        policy = HybridTeacherPolicy.__new__(HybridTeacherPolicy)
        policy.task = "Exploration"
        policy.live = _Live(runner)
        policy._started_monotonic = time.monotonic()
        policy._run_max_actions = 200
        policy._predict_calls = 5
        policy._pre_task_buffs_handled = True
        policy._generic_battle_entered = False
        policy._generic_battle_saw_settlement = False
        policy._post_settlement_overlay_clicks = 0
        policy._exp_battles_fought = 0
        policy._exp_battles_settled = 0
        policy._exp_swipes = 0
        policy._exp_last_monster_type = ""
        policy._exp_boss_settled = False
        policy._exp_post_boss_polls = 0
        policy._exp_need_exit_chapter = False
        policy._exp_invited_once = False
        policy._exp_entrance_mismatch_retries = 0
        policy._exp_wait_start_mono = time.monotonic()
        policy._exp_chapter_unavailable = False
        policy._exp_scrolls_yield = None
        policy._exp_hit_configured_time_limit = False
        policy._exp_fill_exhausted_until = 0.0
        policy._exp_last_fill_mono = 0.0
        policy._exp_last_fill_count = 0
        policy._exp_toggle_retry_after_fill = 0
        policy._recent_actions = []
        policy._cr = types.SimpleNamespace(pending=False)
        policy._emit = lambda **kw: events.append(kw)
        policy._any_battle_or_settlement_visible = lambda: False
        policy._clear_device_click_history = lambda: None
        policy._reset_device_stuck_timer = lambda: None
        policy._effective_time_budget_s = lambda: 1800.0
        return policy, runner, events

    @patch("server.teacher_student.time.sleep", return_value=None)
    def test_teacher_clicks_circle_toggle_after_fill_when_rotate_off(self, _sleep):
        active = {"I_E_OPEN_SETTINGS", "I_E_SURE_BUTTON"}
        policy, runner, events = self._make_exp_policy(
            active,
            auto_rotate="是",
            fill_result={"before": 0, "after": 40, "added": 40, "enough": True, "aborted": False},
            after_fill_active={"I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_OFF", "I_UI_BACK_YELLOW"},
        )
        st = types.SimpleNamespace(last_changed=True)
        res = policy._handle_task_oas_lifecycle(st, "page_exp_settings")
        self.assertEqual(runner.fill_calls, 1)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "click:C_AUTO_ROTATE_TOGGLE")
        fill_evs = [e for e in events if e.get("type") == "exploration_auto_rotate_fill"]
        self.assertEqual(len(fill_evs), 1)
        self.assertTrue(fill_evs[0]["ok"])
        self.assertEqual(fill_evs[0]["after"], 40)

        # If next frame on page_exp_main STILL shows OFF right after fill, retry toggle (NOT re-open settings!)
        res2 = policy._handle_task_oas_lifecycle(st, "page_exp_main")
        self.assertIsNotNone(res2)
        self.assertEqual(res2[0], "click:C_AUTO_ROTATE_TOGGLE")

    @patch("server.teacher_student.time.sleep", return_value=None)
    def test_teacher_does_not_click_back_yellow_when_rotate_already_on(self, _sleep):
        active = {"I_E_OPEN_SETTINGS", "I_E_SURE_BUTTON"}
        policy, runner, _events = self._make_exp_policy(
            active,
            auto_rotate="是",
            fill_result={"before": 4, "after": 44, "added": 40, "enough": True, "aborted": False},
            after_fill_active={"I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_UI_BACK_YELLOW"},
        )
        st = types.SimpleNamespace(last_changed=True)
        res = policy._handle_task_oas_lifecycle(st, "page_exp_settings")
        self.assertEqual(runner.fill_calls, 1)
        self.assertIsNotNone(res)
        # Must NOT click I_UI_BACK_YELLOW to exit the chapter!
        self.assertIsNone(res[0])
        self.assertEqual(res[2], "cooldown_exhausted")
        wait_evs = [e for e in _events if e.get("type") == "lifecycle_wait"]
        self.assertTrue(any(e.get("reason") == "exp_fill_shikigami_done" for e in wait_evs))

    @patch("server.teacher_student.time.sleep", return_value=None)
    def test_teacher_sets_cooldown_when_truly_out_of_fodder(self, _sleep):
        active = {"I_E_OPEN_SETTINGS", "I_E_SURE_BUTTON"}
        policy, runner, events = self._make_exp_policy(
            active,
            auto_rotate="是",
            fill_result={"before": 0, "after": 0, "added": 0, "enough": False, "aborted": False},
            after_fill_active={"I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_OFF", "I_NORMAL_BATTLE_BUTTON"},
        )
        st = types.SimpleNamespace(last_changed=True)
        res = policy._handle_task_oas_lifecycle(st, "page_exp_settings")
        self.assertIsNotNone(res)
        self.assertIsNone(res[0])  # does not try to enable rotate with 0 fodder
        self.assertGreater(policy._exp_fill_exhausted_until, time.monotonic())
        # Next frame on page_exp_main should attack monster instead of infinitely reopening settings!
        res2 = policy._handle_task_oas_lifecycle(st, "page_exp_main")
        self.assertEqual(res2[0], "click:I_NORMAL_BATTLE_BUTTON")
        fill_evs = [e for e in events if e.get("type") == "exploration_auto_rotate_fill"]
        self.assertFalse(fill_evs[0]["ok"])

    @patch("server.teacher_student.time.sleep", return_value=None)
    def test_teacher_uses_circle_toggle_when_auto_rotate_no(self, _sleep):
        active = {"I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_NORMAL_BATTLE_BUTTON"}
        policy, _runner, _events = self._make_exp_policy(active, auto_rotate="不")
        st = types.SimpleNamespace(last_changed=True)
        res = policy._handle_task_oas_lifecycle(st, "page_exp_main")
        self.assertEqual(res[0], "click:C_AUTO_ROTATE_TOGGLE")

    def test_real_frames_purple_border_and_slot_selection(self):
        import cv2

        f173 = ROOT / "data/e2e_trajectories/Exploration/20261210-064209-89d279be/frames/step_0173.jpg"
        f174 = ROOT / "data/e2e_trajectories/Exploration/20261210-064209-89d279be/frames/step_0174.jpg"
        if not (f173.exists() and f174.exists()):
            self.skipTest("Captured Exploration frames not present")

        task = _FakeFillTask()
        for p, expected in ((f173, False), (f174, True)):
            bgr = cv2.resize(cv2.imread(str(p)), (1280, 720))
            task.device.image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.assertEqual(task._is_standby_team_selected(), expected)

        # Verify slot picking against real badge coordinates measured on step_0176..0178
        self.assertIsNone(task._pick_clean_rotate_slot([432, 567, 702, 837, 972], set()))
        self.assertEqual(task._pick_clean_rotate_slot([167, 291, 426, 561, 696], set()).name, "rotate_4")
        self.assertEqual(task._pick_clean_rotate_slot([167, 278, 413], set()).name, "rotate_2")
        self.assertEqual(task._pick_clean_rotate_slot([], set()).name, "rotate_1")

        # Verify C_AUTO_ROTATE_TOGGLE strictly inside circle icon (x=112..148, y=654..690)
        tx, ty, tw, th = ExplorationAssets.C_AUTO_ROTATE_TOGGLE.roi_front
        self.assertGreaterEqual(tx, 112)
        self.assertLessEqual(tx + tw, 148)
        self.assertGreaterEqual(ty, 654)
        self.assertLessEqual(ty + th, 690)


if __name__ == "__main__":
    unittest.main()
