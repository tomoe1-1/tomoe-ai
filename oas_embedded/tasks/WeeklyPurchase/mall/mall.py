# This Python file uses the following encoding: utf-8
# @author runhey
# github https://github.com/runhey
from module.logger import logger

from tasks.WeeklyPurchase.mall.medal import Medal
from tasks.WeeklyPurchase.mall.charisma import Charisma
from tasks.WeeklyPurchase.mall.consignment import Consignment
from tasks.WeeklyPurchase.mall.scales import Scales
from tasks.WeeklyPurchase.mall.honor import Honor
from tasks.WeeklyPurchase.mall.bondlings import Bondlings
from tasks.GameUi.page import page_main, page_mall, page_mall_recommend


class Mall(Medal, Charisma, Honor, Consignment, Scales, Bondlings):

    def _has_enabled_mall_section(self) -> bool:
        con = getattr(getattr(self, 'config', None), 'weekly_purchase', None)
        if con is None:
            return True
        cons = getattr(con, 'consignment', None)
        if cons and getattr(cons, 'enable', False) and getattr(cons, 'buy_sale_ticket', False):
            return True
        sc = getattr(con, 'scales', None)
        if sc and getattr(sc, 'enable', False) and (
            int(getattr(sc, 'orochi_scales', 0) or 0) > 0
            or int(getattr(sc, 'demon_souls', 0) or 0) > 0
            or int(getattr(sc, 'picture_book_scrap', 0) or 0) > 0
        ):
            return True
        bl = getattr(con, 'bondlings', None)
        if bl and getattr(bl, 'enable', False) and (
            int(getattr(bl, 'random_soul', 0) or 0) > 0
            or int(getattr(bl, 'bondling_stone', 0) or 0) > 0
            or int(getattr(bl, 'high_bondling_discs', 0) or 0) > 0
            or int(getattr(bl, 'medium_bondling_discs', 0) or 0) > 0
        ):
            return True
        sp = getattr(con, 'special_room', None)
        if sp and getattr(sp, 'enable', False) and (
            getattr(sp, 'totem_pass', False)
            or int(getattr(sp, 'medium_bondling_discs', 0) or 0) > 0
            or int(getattr(sp, 'low_bondling_discs', 0) or 0) > 0
        ):
            return True
        hr = getattr(con, 'honor_room', None)
        if hr and getattr(hr, 'enable', False) and (
            getattr(hr, 'mystery_amulet', False) or getattr(hr, 'black_daruma_scrap', False)
        ):
            return True
        fp = getattr(con, 'friendship_points', None)
        if fp and getattr(fp, 'enable', False) and (
            getattr(fp, 'white_daruma', False)
            or int(getattr(fp, 'red_daruma', 0) or 0) > 0
            or int(getattr(fp, 'broken_amulet', 0) or 0) > 0
        ):
            return True
        md = getattr(con, 'medal_room', None)
        if md and getattr(md, 'enable', False) and (
            getattr(md, 'black_daruma', False)
            or getattr(md, 'mystery_amulet', False)
            or getattr(md, 'ap_100', False)
            or getattr(md, 'random_soul', False)
            or getattr(md, 'white_daruma', False)
            or int(getattr(md, 'challenge_pass', 0) or 0) > 0
            or int(getattr(md, 'red_daruma', 0) or 0) > 0
            or int(getattr(md, 'broken_amulet', 0) or 0) > 0
        ):
            return True
        ch = getattr(con, 'charisma', None)
        if ch and getattr(ch, 'enable', False) and (
            getattr(ch, 'black_daruma_scrap', False) or getattr(ch, 'mystery_amulet', False)
        ):
            return True
        return False

    def execute_mall(self):
        logger.hr('Mall', 1)
        if not self._has_enabled_mall_section():
            logger.info('No mall weekly purchase sections enabled; skip mall')
            return
        self.goto_page(page_mall_recommend, confirm_wait=2.5, accepted_pages=(page_mall,))

        # 寄售屋
        self.execute_consignment()
        self.device.click_record_clear()
        # 蛇皮
        self.execute_scales()
        self.device.click_record_clear()
        # 契灵
        self.execute_bondlings()
        self.device.click_record_clear()

        # 杂货铺
        self.execute_special()
        self.device.click_record_clear()
        self.execute_honor()
        self.device.click_record_clear()
        self.execute_friendship()
        self.device.click_record_clear()
        self.execute_medal()
        self.device.click_record_clear()
        self.execute_charisma()
        self.device.click_record_clear()

        # 退出
        self.back_mall()
