"""式神活动赛车对决（飞羽凌云·围场赛事）：主线入口、挑战战斗与结算循环。"""

import time

from module.atom.click import RuleClick
from module.exception import GameStuckError
from module.logger import logger
from tasks.Component.GeneralBattle.general_battle import BattleAction
from tasks.GameUi.default_pages import settlement_random_click
import tasks.ActivityShikigami.page as pages


class RacingAct:
    """飞羽凌云·围场赛事（赛车对决）活动玩法。

    流程：活动总览 -> 点击前往活动 -> 点击围场赛事探索牌子 -> 探索地图
          -> 点击主线（东部分站赛）入口 -> 点击挑战按钮开始战斗
          -> 战斗结算后返回探索地图继续循环。
    复用探索玩法的等待、奖励清理与战斗结算骨架，替换为新活动专属图片资源。
    """

    def _wait_racing(self, predicate, timeout=10, click=None):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.screenshot()
            if predicate():
                return True
            if click is not None:
                self.appear_then_click(click, interval=1)
            time.sleep(0.2)
        return False

    def _battle_settlement_click(self):
        if self.current_action_type == 'racing':
            return settlement_random_click(self.C_SAFE_RANDOM_CLICK_AREA_ACT)
        return super()._battle_settlement_click()

    def _handle_missing_battle_page(self, context, config, exit_matcher):
        if self.current_action_type == 'racing' and self._clear_racing_rewards():
            return BattleAction.CONTINUE
        return super()._handle_missing_battle_page(context, config, exit_matcher)

    def _clear_racing_rewards(self):
        """清理赛车玩法可能出现的奖励页，避免阻塞返回探索地图。"""
        if self.appear(self.I_UI_REWARD):
            click = settlement_random_click(self.C_SAFE_RANDOM_CLICK_AREA_ACT)
            click.burst_count = 1
            self.click(click, interval=0.8)
            if not self._wait_racing(lambda: not self.appear(self.I_UI_REWARD), timeout=5):
                raise GameStuckError('Racing reward did not close')
            return True
        return False

    def _racing_main_ready(self):
        """探索地图空闲状态：地图标志可见且无挑战页、奖励页遮挡。"""
        if self._clear_racing_rewards():
            return False
        return (self.appear(self.I_RAC_CHECK_RACING)
                and not self.appear(self.I_RAC_CHALLENGE)
                and not self.appear(self.I_UI_REWARD))

    def _enter_racing_main(self):
        """点击主线（东部分站赛）入口并等待挑战页出现。"""
        entry = RuleClick(tuple(self.I_RAC_MAIN_ENTRY.roi_front),
                          tuple(self.I_RAC_MAIN_ENTRY.roi_back),
                          name='rac_main_entry')
        entry.burst_count = 1
        self.click(entry, interval=0)
        if self._wait_racing(lambda: self.appear(self.I_RAC_CHALLENGE), timeout=5):
            return True
        logger.info('Racing main: no challenge page after one click, mode complete')
        return False

    def run_racing(self):
        """围场赛事主线挑战主循环。"""
        self.goto_page(pages.page_act)
        self.goto_page(pages.page_racing_home)
        self.goto_page(pages.page_racing_map)

        count = 0
        while True:
            if self.time_limit_reached():
                return
            self.screenshot()
            self._clear_racing_rewards()
            if not self._wait_racing(lambda: self.appear(self.I_RAC_CHECK_RACING)):
                raise GameStuckError('Expected racing map page before selecting entry')
            if not self._enter_racing_main():
                break
            self.current_action_type = 'racing'
            if not self._wait_racing(lambda: self.is_in_battle(False),
                                     click=self.I_RAC_CHALLENGE):
                raise GameStuckError('Racing challenge did not start battle')
            cfg = self.conf.racing_battle_conf.model_copy(deep=True)
            cfg.continuous_battle = False
            self.run_general_battle(
                cfg, battle_key='activity_racing',
                exit_matcher=lambda: (self.appear(self.I_RAC_CHECK_RACING)
                                      and not self.appear(self.I_RAC_CHALLENGE)
                                      and not self.appear(self.I_UI_REWARD)),
            )
            if not self._wait_racing(lambda: self._racing_main_ready()):
                raise GameStuckError('Racing battle did not return to map page')
            count += 1
            logger.info(f'Racing main: completed {count} challenges')
