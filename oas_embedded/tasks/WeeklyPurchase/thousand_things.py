# This Python file uses the following encoding: utf-8
# @author runhey
# github https://github.com/runhey
import re
import time

from module.atom.click import RuleClick
from module.atom.ocr import RuleOcr
from module.logger import logger

from tasks.GameUi.page import page_main, page_travel
from tasks.GameUi.game_ui import GameUi
from tasks.WeeklyPurchase.assets import WeeklyPurchaseAssets
from tasks.WeeklyPurchase.config import ThousandThings as ConfigThousandThings

class ThousandThings(GameUi, WeeklyPurchaseAssets):

    def _tt_panel_open(self) -> bool:
        """Detect Thousand Things modal via template OR OCR (handles updated warm-gold header)."""
        if self.appear(self.I_TT_CHECK):
            return True
        if self.appear(self.I_TT_ENTER):
            return False
        img = getattr(getattr(self, 'device', None), 'image', None)
        if img is None:
            return False
        try:
            title_ocr = getattr(self, '_tt_title_ocr', None)
            if title_ocr is None:
                title_ocr = RuleOcr(
                    roi=(110, 25, 320, 110),
                    area=(110, 25, 320, 110),
                    mode='Single',
                    method='Default',
                    keyword='',
                    name='tt_panel_title',
                )
                self._tt_title_ocr = title_ocr
            title_txt = re.sub(r'\s+', '', str(title_ocr.ocr(img) or ''))
            if any(k in title_txt for k in ('千物宝库', '千物', '宝库')):
                return True
        except Exception:
            pass
        if self.appear(self.I_UI_BACK_RED):
            try:
                shelf_ocr = getattr(self, '_tt_shelf_ocr', None)
                if shelf_ocr is None:
                    shelf_ocr = RuleOcr(
                        roi=(160, 150, 940, 440),
                        area=(160, 150, 940, 440),
                        mode='Full',
                        method='Default',
                        keyword='',
                        name='tt_shelf_status',
                    )
                    self._tt_shelf_ocr = shelf_ocr
                items = shelf_ocr.detect_and_ocr(img, logDisplay=False) or []
                joined = ''.join(str(getattr(it, 'ocr_text', '') or '') for it in items)
                if any(k in joined for k in ('每周限购', '本周已售罄', '千物宝库')):
                    return True
            except Exception:
                pass
        return False

    def _tt_card_sold_out(self, icon_rule) -> bool:
        """Verify the status banner below a matched product icon does not say sold out."""
        img = getattr(getattr(self, 'device', None), 'image', None)
        roi = getattr(icon_rule, 'roi_front', None)
        if img is None or not roi or len(roi) < 4:
            return False
        try:
            ih, iw = img.shape[:2]
            x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
            sx = max(0, x - 45)
            sy = max(0, y + h - 4)
            sw = min(iw - sx, w + 90)
            sh = min(ih - sy, 58)
            if sw <= 10 or sh <= 10:
                return False
            rule = RuleOcr(
                roi=(sx, sy, sw, sh),
                area=(sx, sy, sw, sh),
                mode='Single',
                method='Default',
                keyword='',
                name='tt_card_status',
            )
            txt = re.sub(r'\s+', '', str(rule.ocr(img) or ''))
            return any(k in txt for k in ('已售罄', '售罄', '已售完', '已购买'))
        except Exception:
            return False

    def _exit_tt_panel(self, timeout: float = 12.0) -> bool:
        """Close the 千物宝库 modal cleanly back to 珍旅居 (page_travel)."""
        deadline = time.monotonic() + timeout
        fallback_close = RuleClick(
            roi_front=(1132, 82, 36, 36),
            roi_back=(1132, 82, 36, 36),
            name='tt_modal_close_fallback',
        )
        while time.monotonic() < deadline:
            self.screenshot()
            if self.appear(self.I_TT_ENTER):
                return True
            if self.appear_then_click(self.I_UI_BACK_RED, interval=1):
                continue
            cm_close = getattr(self, 'I_CM_CLOSE', None)
            if cm_close is not None and self.appear_then_click(cm_close, interval=1):
                continue
            if not self._tt_panel_open():
                return True
            self.click(fallback_close, interval=1.5)
        logger.warning('Exit Thousand Things panel timed out')
        return self.appear(self.I_TT_ENTER)

    def execute_tt(self, con: ConfigThousandThings) -> None:
        """

        :param con:
        :return:
        """
        logger.hr('Start Thousand Things')
        if not con.enable:
            logger.info('Thousand Things is disabled')
            return
        want_shop = bool(con.mystery_amulet or con.black_daruma_fragment or con.ap)
        if not con.earn_money and not want_shop:
            logger.info('Thousand Things has no enabled sub-options; skip')
            return
        self.goto_page(page_travel)

        if con.earn_money:
            logger.info('Start Earn Money')
            self.tt_earn_money()

        if not want_shop:
            logger.info('Thousand Things shop items disabled; skip 千物宝库')
            return

        enter_deadline = time.monotonic() + 15.0
        entered = False
        while time.monotonic() < enter_deadline:
            self.screenshot()
            if self._tt_panel_open():
                entered = True
                break
            if self.appear_then_click(self.I_TT_ENTER, interval=1):
                continue
            time.sleep(0.3)
        if not entered:
            logger.warning('Enter Thousand Things timed out; aborting TT shop')
            return
        logger.info('Enter Thousand Things')
        self.screenshot()
        if not self.appear(self.I_TT_TICKET_BULE) and not self.appear(self.I_TT_BLACK) and not self.appear(self.I_TT_AP):
            time.sleep(1)
        if con.mystery_amulet:
            self.tt_buy_mystery_amulet()
        self.device.click_record_clear()
        if con.black_daruma_fragment:
            self.tt_buy_black_daruma_scrap()
        self.device.click_record_clear()
        if con.ap:
            self.tt_buy_ap()
        self.device.click_record_clear()
        self._exit_tt_panel(timeout=12.0)
        logger.info('Exit Thousand Things')

    def tt_buy_mystery_amulet(self) -> bool:
        """

        :return: 成功购买返回True，找不到或者是钱不够返回False
        """
        self.screenshot()
        if not self.appear(self.I_TT_TICKET_BULE) or self._tt_card_sold_out(self.I_TT_TICKET_BULE):
            logger.info('No mystery amulet')
            return False
        if not self.tt_check_money(2000):
            return False
        deadline = time.monotonic() + 12.0
        opened = False
        while time.monotonic() < deadline:
            self.screenshot()
            if self.appear(self.I_TT_BUY_UP):
                opened = True
                break
            if not self.appear(self.I_TT_TICKET_BULE) or self._tt_card_sold_out(self.I_TT_TICKET_BULE):
                logger.info('Mystery amulet became unavailable')
                return False
            if self.ocr_appear_click(self.O_TT_BLUE_TICKET, interval=1):
                continue
            time.sleep(0.3)
        if not opened:
            logger.warning('Mystery amulet purchase dialog did not open')
            return False
        logger.info('Buy mystery amulet')
        self.tt_get_reward(self.I_TT_BUY_CONFIRM)
        logger.info('Buy mystery amulet success')
        time.sleep(0.5)
        return True

    def tt_buy_black_daruma_scrap(self):
        self.screenshot()
        if not self.appear(self.I_TT_BLACK) or self._tt_card_sold_out(self.I_TT_BLACK):
            logger.info('No black daruma scrap')
            return False
        if not self.tt_check_money(350):
            return False
        deadline = time.monotonic() + 12.0
        opened = False
        while time.monotonic() < deadline:
            self.screenshot()
            if self.appear(self.I_TT_BUY_UP):
                opened = True
                break
            if not self.appear(self.I_TT_BLACK) or self._tt_card_sold_out(self.I_TT_BLACK):
                logger.info('Black daruma scrap became unavailable')
                return False
            if self.ocr_appear_click(self.O_TT_BLACK, interval=1):
                continue
            time.sleep(0.3)
        if not opened:
            logger.warning('Black daruma scrap purchase dialog did not open')
            return False
        logger.info('Buy black daruma scrap')
        self.tt_get_reward(self.I_TT_BUY_CONFIRM)
        logger.info('Buy black daruma scrap success')
        time.sleep(0.5)
        return True

    def tt_buy_ap(self):
        self.screenshot()
        if not self.appear(self.I_TT_AP) or self._tt_card_sold_out(self.I_TT_AP):
            logger.info('No ap')
            return False
        if not self.tt_check_money(600):
            return False
        self.O_TT_NUMBER.keyword = '2'
        click_count = 0
        deadline = time.monotonic() + 15.0
        ready_to_confirm = False
        while time.monotonic() < deadline:
            self.screenshot()
            if self.ocr_appear(self.O_TT_NUMBER):
                ready_to_confirm = True
                break
            appear_max = self.appear(self.I_TT_BUY_UP)
            if click_count >= 4:
                logger.warning('Buy ap failed')
                break
            if self.appear_then_click(self.I_TT_BUY_UP, interval=0.5):
                click_count += 1
                continue
            if not appear_max:
                if not self.appear(self.I_TT_AP) or self._tt_card_sold_out(self.I_TT_AP):
                    logger.info('AP became unavailable')
                    return False
                if self.ocr_appear_click(self.O_TT_AP, interval=2.3):
                    continue
            time.sleep(0.3)
        if not ready_to_confirm and not self.appear(self.I_TT_BUY_UP):
            logger.warning('AP purchase dialog did not open')
            return False
        logger.info('Buy ap')
        self.tt_get_reward(self.I_TT_BUY_CONFIRM)
        logger.info('Buy ap success')
        time.sleep(0.5)
        return True

    def tt_check_money(self, mix: int) -> bool:
        self.screenshot()
        current = self.O_TT_TOTOL.ocr(self.device.image)
        if not isinstance(current, int):
            current = self.O_S_TOTAL.ocr(self.device.image)
        if not isinstance(current, int):
            logger.warning('OCR current money failed')
            return False
        if current >= mix:
            logger.info('Money is enough')
            return True
        logger.info('Money is not enough')
        return False

    def tt_get_reward(self, image_button):
        from time import sleep
        click_count = 0
        while 1:
            self.screenshot()

            if click_count >= 6:
                logger.warning('Get reward failed')
                while 1:
                    self.screenshot()
                    if not self.appear(self.I_TT_BUY_UP):
                        break
                    if self.appear_then_click(self.I_UI_BACK_RED, interval=3):
                        continue
                break

            if self.ui_reward_appear_click():
                sleep(0.5)
                while 1:
                    self.screenshot()
                    # 等待动画结束
                    if not self.appear(self.I_UI_REWARD, threshold=0.6):
                        logger.info('Get reward success')
                        break

                    # 一直点击
                    if self.ui_reward_appear_click():
                        continue
                break

            if self.appear_then_click(image_button, interval=2):
                click_count += 1
                continue
        return True

    def tt_earn_money(self):

        # 进入界面
        self.ui_click(self.I_TT_BORROW, self.I_TT_CONFIGURE)
        self.ui_click(self.I_TT_CONFIGURE, self.I_TT_CONFIRM)
        #替换式神
        self.ui_click(self.I_TT_SHIKIGAMI, self.I_TT_SHIKIGAMI_REPLACE)
        while 1:
            self.screenshot()
            if not self.appear(self.I_TT_SHIKIGAMI_REPLACE):
                break
            if self.appear_then_click(self.I_UI_CONFIRM):
                continue
            if self.appear_then_click(self.I_TT_SHIKIGAMI_REPLACE):
                continue
        self.ui_click(self.I_TT_CONFIRM, self.I_TT_BORROW_CONFIRM)

        # 获取奖励
        self.ui_get_reward(self.I_TT_BORROW_CONFIRM)

        # 退出界面
        self.ui_click(self.I_UI_BACK_RED, self.I_TT_ENTER)


if __name__ == '__main__':
    from module.config.config import Config
    from module.device.device import Device
    c = Config('oas1')
    d = Device(c)
    t = ThousandThings(c, d)

    t.execute_tt(t.config.weekly_purchase.thousand_things)





