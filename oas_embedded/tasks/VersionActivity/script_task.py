# This Python file uses the following encoding: utf-8
"""版本活动（倚梦飞行：绮想之夜探索 / 安可合战战斗）脚本任务。

导航路径：
1. 庭院 -> 点击右侧「活动」总览入口 -> 活动总览
2. 活动总览 -> 选择左侧「版本活动」 -> 点击右下「前往活动」 -> 倚梦飞行活动主页
3. 倚梦飞行主页 -> 进入「绮想之夜」（探索，点击右下「战斗」）或「安可合战」（战斗，点击右下「挑战」）
4. 单玩法完成后返回活动主页切换另一玩法；达到设定次数 / 剩余次数耗尽 / 超时后安全逐级返回庭院。
"""
from __future__ import annotations

import time
from cached_property import cached_property

from module.atom.click import RuleClick
from module.exception import TaskEnd
from module.logger import logger
from tasks.Component.GeneralBattle.general_battle import GeneralBattle
from tasks.Component.RightActivity.assets import RightActivityAssets
from tasks.Component.SwitchSoul.switch_soul import SwitchSoul
from tasks.GameUi.default_pages import page_act_list, page_main
from tasks.GameUi.navigator import GameUi
from tasks.VersionActivity.assets import VersionActivityAssets
from tasks.VersionActivity.config import VersionActivity
from tasks.VersionActivity.page import (
    analyze_version_activity_frame,
    page_version_activity_event,
    page_version_activity_explore,
    page_version_activity_hub,
    page_version_activity_map,
    page_version_activity_trial,
)


class ScriptTask(GameUi, GeneralBattle, SwitchSoul, VersionActivityAssets, RightActivityAssets):
    @cached_property
    def conf(self) -> VersionActivity:
        return self.config.model.version_activity

    def _run_mode_battle(self, mode: str, battle_conf) -> bool:
        """执行单场绮想之夜（探索）或安可合战（战斗）挑战。"""
        target_page = (
            page_version_activity_explore
            if mode == "card_realm"
            else page_version_activity_trial
        )
        self.goto_page(target_page)
        self.screenshot()
        info = analyze_version_activity_frame(self.device.image)
        if info.get("purchase_or_insufficient"):
            cancel_box = info.get("cancel_box")
            if cancel_box is not None:
                x, y, w, h = cancel_box
                self.click(RuleClick((x, y, w, h), (x, y, w, h), name="VA_CANCEL_PURCHASE"))
            return False
        rem_key = "card_remaining" if mode == "card_realm" else "trial_remaining"
        if info.get(rem_key) == 0:
            logger.info(f"VersionActivity {mode}: remaining attempts is 0, stopping mode")
            return False
        box = info.get("challenge_box")
        if box is not None:
            x, y, w, h = box
            self.click(RuleClick((x, y, w, h), (x, y, w, h), name="VA_CHALLENGE_OCR"))
        else:
            fallback = (
                self.C_VA_EXPLORE_BATTLE
                if mode == "card_realm"
                else self.C_VA_TRIAL_CHALLENGE
            )
            self.click(fallback)
        cfg_copy = battle_conf.model_copy(deep=True)
        cfg_copy.continuous_battle = False
        self.run_general_battle(cfg_copy)
        return True

    def run(self):
        cfg = self.conf.version_activity_config
        modes = cfg.ordered_modes
        if not modes:
            logger.info("VersionActivity: no mode enabled or all limits are 0")
            self.set_next_run(task="VersionActivity", success=True)
            raise TaskEnd

        if self.conf.switch_soul.enable:
            self.run_switch_soul(self.conf.switch_soul.switch_group_team)
        if self.conf.switch_soul.enable_switch_by_name:
            self.run_switch_soul_by_name(
                self.conf.switch_soul.group_name,
                self.conf.switch_soul.team_name,
            )

        started = time.monotonic()
        max_sec = cfg.limit_time_seconds
        self.goto_page(page_version_activity_hub)

        for mode in modes:
            limit = int(cfg.card_realm_limit if mode == "card_realm" else cfg.prison_trial_limit)
            battle_conf = (
                self.conf.card_realm_battle_conf
                if mode == "card_realm"
                else self.conf.prison_trial_battle_conf
            )
            for idx in range(limit):
                if (time.monotonic() - started) >= max_sec:
                    logger.info("VersionActivity: limit_time reached")
                    break
                if not self._run_mode_battle(mode, battle_conf):
                    break
                logger.info(f"VersionActivity {mode}: settled {idx + 1}/{limit}")

        self.goto_page(page_main)
        self.set_next_run(task="VersionActivity", success=True)
        raise TaskEnd
