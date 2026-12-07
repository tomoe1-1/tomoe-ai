# This Python file uses the following encoding: utf-8
# @author runhey
# github https://github.com/runhey
import time
import numpy as np
from module.atom.ocr import RuleOcr
from module.exception import TaskRecoveryFailed

from module.logger import logger

from tasks.GameUi.page import page_main, page_guild
from tasks.GameUi.game_ui import GameUi
from tasks.Component.Buy.buy import Buy
from tasks.WeeklyPurchase.mall.navbar import MallNavbar
from tasks.WeeklyPurchase.mall.special import Special
from tasks.WeeklyPurchase.config import HonorRoom


class Honor(Special):

    def execute_honor(self, con: HonorRoom = None):
        if not con:
            con = self.config.weekly_purchase.honor_room
        if not con.enable:
            logger.info('Honor is not enable')
            return
        if not con.mystery_amulet and not con.black_daruma_scrap:
            logger.info('No honor mall items configured')
            return
        if not self._enter_honor():
            raise TaskRecoveryFailed('Enter honor mall failed')

        # 向下滑找到购买的物品
        mystery_bought = not con.mystery_amulet
        black_bought = not con.black_daruma_scrap
        max_swipes = 20
        swipe_count = 0
        no_progress_swipes = 0
        timeout_fn = getattr(getattr(self.device, 'performance', None), 'timeout', None)
        deadline = time.monotonic() + (timeout_fn(90) if callable(timeout_fn) else 90)

        while time.monotonic() < deadline:
            self.screenshot()
            self._require_honor_page()
            if not mystery_bought and self._honor_sold_out(self.I_HONOR_BLUE):
                logger.info('Honor mystery amulet is sold out; skip')
                mystery_bought = True
            if not black_bought and self._honor_sold_out(self.I_HONOR_BLACK):
                logger.info('Honor black daruma scrap is sold out; skip')
                black_bought = True
            if not mystery_bought and self.appear(self.I_HONOR_BLUE):
                if self._honor_mystery_amulet(con.mystery_amulet):
                    mystery_bought = True
                    no_progress_swipes = 0
                    if mystery_bought and black_bought:
                        logger.info('All honor items processed')
                        break
                    continue
            if not black_bought and self.appear(self.I_HONOR_BLACK):
                if self._honor_black_daruma_scrap(con.black_daruma_scrap):
                    black_bought = True
                    no_progress_swipes = 0
                    if mystery_bought and black_bought:
                        logger.info('All honor items processed')
                        break
                    continue

            # 如果所有需要购买的物品都已购买完成
            if mystery_bought and black_bought:
                logger.info('All honor items processed')
                break
            # 如果滑动次数过多，避免无限循环
            if swipe_count >= max_swipes:
                logger.warning(f'Honor product search reached max swipes ({max_swipes}); '
                               f'mystery_done={mystery_bought}, black_done={black_bought}')
                break

            # 向下单行步进滑动并验证列表实际位移，释放重复操作保护并检测触底
            swipe_count += 1
            if self._honor_swipe_once():
                no_progress_swipes = 0
            else:
                no_progress_swipes += 1
                if no_progress_swipes >= 2:
                    logger.warning('Honor product list reached bottom without finding all items; '
                                   f'mystery_done={mystery_bought}, black_done={black_bought}')
                    break
        else:
            logger.warning('Honor product search timed out; stop searching')

    def _require_honor_page(self):
        if (getattr(self, '_mall_sidebar_control', None) != 'RM_NAVBAR_HONOR'
                or not self._mall_sidebar_selected(getattr(self, '_mall_sidebar_position', None),
                                                   self.I_SIDE_CHECK_HONOR, 'RM_NAVBAR_HONOR')):
            raise TaskRecoveryFailed('Honor mall page changed; stop product search')

    def _honor_swipe_once(self) -> bool:
        self.screenshot()
        self._require_honor_page()
        before = self._special_list_signature(self.device.image)
        if not self.swipe(self.S_HONOR_DOWN):
            raise TaskRecoveryFailed('Honor mall swipe was not dispatched')
        time.sleep(1.5)

        def progressed():
            self._require_honor_page()
            current = self._special_list_signature(self.device.image)
            delta = np.abs(before.astype(np.int16) - current.astype(np.int16))
            return float(np.mean(delta > 30)) > .08

        # Release the repeated-control guard only after actual list movement
        # has been observed in two fresh frames on the honor shopping page.
        moved = self._ui_verify(progressed, [self.S_HONOR_DOWN.name], timeout=4, fail=False)
        if not moved:
            self._require_honor_page()
        return moved

    def _honor_sold_out(self, target):
        # 使用带“售罄”标记的变暗商品模板，不能依赖原彩色商品匹配。
        sold_rule = (self.I_HONOR_BLUE_SOLD if target is self.I_HONOR_BLUE
                     else self.I_HONOR_BLACK_SOLD)
        if not self.appear(sold_rule):
            return False
        x, y, width, height = sold_rule.roi_front
        roi = (x, y, width, int(height * 0.28))
        label = RuleOcr(roi=roi, area=roi, mode='Single', method='Default',
                        keyword='', name='honor_sold_out')
        text = str(label.ocr(self.device.image) or '').replace(' ', '')
        return '售罄' in text or '售空' in text

    def _honor_header_sold_out(self, target) -> bool:
        upper_midpoint = target.roi_front[0] + target.roi_front[2] // 2, target.roi_front[1]
        roi = self.O_SP_RES_NUMBER.roi
        rx = max(0, upper_midpoint[0] - roi[2] // 2)
        ry = max(0, upper_midpoint[1] - roi[3])
        label = RuleOcr(roi=(rx, ry, roi[2], roi[3]), area=(rx, ry, roi[2], roi[3]),
                        mode='Single', method='Default', keyword='', name='honor_item_header')
        text = str(label.ocr(self.device.image) or '').replace(' ', '')
        return '售罄' in text or '售空' in text

    def _honor_mystery_amulet(self, enable: bool = False) -> bool:
        logger.hr('Buy mystery amulet', 3)
        if not enable:
            logger.info('Buy mystery amulet is disabled')
            return True

        self.screenshot()
        if self._honor_sold_out(self.I_HONOR_BLUE):
            logger.info('Honor mystery amulet is sold out; skip')
            return True
        if not self.appear(self.I_HONOR_BLUE):
            logger.warning('Honor mystery amulet disappeared before purchase')
            return False

        # 检查剩余数量
        remain_number = self._special_check_remain(self.I_HONOR_BLUE)
        if not isinstance(remain_number, int):
            logger.warning('Can not get remain number')
            return False
        if remain_number == 0:
            if self._honor_header_sold_out(self.I_HONOR_BLUE):
                logger.info('Honor mystery amulet is sold out; skip')
            else:
                logger.warning(f'No blue honor {remain_number}')
            return True
        if not self.mall_check_money(4, 1500):
            logger.warning('No enough money')
            return True
        self.buy_more(self.I_HONOR_BLUE)
        return True

    def _honor_black_daruma_scrap(self, enable: bool = False) -> bool:
        logger.hr('Buy black daruma scrap', 3)
        if not enable:
            logger.info('Buy black daruma scrap is disabled')
            return True

        self.screenshot()
        if self._honor_sold_out(self.I_HONOR_BLACK):
            logger.info('Honor black daruma scrap is sold out; skip')
            return True
        if not self.appear(self.I_HONOR_BLACK):
            logger.warning('Honor black daruma scrap disappeared before purchase')
            return False

        # 检查剩余数量
        remain_number = self._special_check_remain(self.I_HONOR_BLACK)
        if not isinstance(remain_number, int):
            logger.warning('Can not get remain number')
            return False
        if remain_number == 0:
            if self._honor_header_sold_out(self.I_HONOR_BLACK):
                logger.info('Honor black daruma scrap is sold out; skip')
            else:
                logger.warning(f'No black daruma scrap {remain_number}')
            return True
        if not self.mall_check_money(4, 540):
            logger.warning('No enough money')
            return True
        # 使用动态位置点击购买
        self.buy_more(self.I_HONOR_BLACK)
        return True


if __name__ == '__main__':
    from module.config.config import Config
    from module.device.device import Device

    c = Config('oas1')
    d = Device(c)
    t = Honor(c, d)

    t.execute_honor()
