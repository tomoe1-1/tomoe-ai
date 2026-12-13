# This Python file uses the following encoding: utf-8
# @author runhey
# github https://github.com/runhey
from module.atom.click import RuleClick
from module.atom.ocr import RuleOcr
from module.atom.image import RuleImage
from module.base.timer import Timer
from module.logger import logger

from tasks.base_task import BaseTask
from tasks.Utils.config_enum import ShikigamiClass
from tasks.Component.ReplaceShikigami.assets import ReplaceShikigamiAssets
import time
from module.exception import GameStuckError


class ReplaceShikigami(BaseTask, ReplaceShikigamiAssets):

    def in_shikigami_growth(self, screenshot=False) -> bool:
        # 判定是否在式神育成界面
        # 判定的依据是是否出现了 式神录 这个图片
        if screenshot:
            self.screenshot()
        return self.appear(self.I_RS_RECORDS_SHIKI, interval=0.5)

    def _click_centered_rule(self, target) -> bool:
        """Click the inner center 50% of a matched RuleImage/RuleClick to avoid edge misses."""
        rf = getattr(target, 'roi_front', None)
        if rf is not None and len(rf) >= 4:
            x, y, w, h = int(rf[0]), int(rf[1]), int(rf[2]), int(rf[3])
            inset_x = min(max(0, w // 4), max(0, (w - 8) // 2))
            inset_y = min(max(0, h // 4), max(0, (h - 8) // 2))
            box = (x + inset_x, y + inset_y, max(1, w - 2 * inset_x), max(1, h - 2 * inset_y))
            centered = RuleClick(roi_front=box, roi_back=box, name=getattr(target, 'name', 'rs_centered_click'))
            return bool(self.click(centered))
        return bool(self.click(target))

    def _find_current_shikigami_class_button(self, match_selected: dict):
        """Find whichever rarity filter icon is currently shown in the bottom-left corner."""
        if self.appear(self.I_RS_ALL_SELECTED):
            return self.I_RS_ALL_SELECTED
        for rule in match_selected.values():
            if self.appear(rule):
                return rule
        return None

    def switch_shikigami_class(
        self,
        shikigami_class: ShikigamiClass = ShikigamiClass.N,
        timeout: float = 25.0,
        keep_alive=None,
    ) -> bool:
        """
        要求在式神育成 / 探索自动轮换阵容界面
        切换分类（支持从任意当前分类切换到目标分类，带超时与防连点清理）
        :param shikigami_class: 目标式神稀有度/素材分类
        :param timeout: 最长等待秒数
        :param keep_alive: 可选回调，返回 False 时说明宿主弹窗已关闭，提前中止
        :return: 是否切换成功
        """
        match_selected = {ShikigamiClass.MATERIAL: self.I_RS_MATERIAL_SELECTED,
                          ShikigamiClass.N: self.I_RS_N_SELECTED,
                          ShikigamiClass.R: self.I_RS_R_SELECTED,
                          ShikigamiClass.SR: self.I_RS_SR_SELECTED,
                          ShikigamiClass.SSR: self.I_RS_SSR_SELECTED,
                          ShikigamiClass.SP: self.I_RS_SP_SELECTED,
                          ShikigamiClass.UR: self.I_RS_UR_SELECTED}
        match_click = {ShikigamiClass.MATERIAL: self.I_RS_MATERIAL,
                       ShikigamiClass.N: self.I_RS_N,
                       ShikigamiClass.R: self.I_RS_R,
                       ShikigamiClass.SR: self.I_RS_SR,
                       ShikigamiClass.SSR: self.I_RS_SSR,
                       ShikigamiClass.SP: self.I_RS_SP,
                       ShikigamiClass.UR: self.I_RS_UR}
        check_selected = match_selected[shikigami_class]
        check_click = match_click[shikigami_class]
        perf = getattr(self.device, 'performance', None)
        budget = perf.timeout(timeout) if perf is not None and callable(getattr(perf, 'timeout', None)) else timeout
        timeout_timer = Timer(budget).start()
        open_wheel_timer = Timer(1.8)  # 首次直接达到，避免空等
        # 选择式神的种类
        while True:
            self.screenshot()
            if self.appear(check_selected):
                logger.info('Select shikigami class: %s' % shikigami_class)
                return True
            if keep_alive is not None and not keep_alive():
                logger.warning('Switch shikigami class aborted: host screen disappeared')
                return False
            if timeout_timer.reached():
                raise GameStuckError(f'Switch shikigami class {shikigami_class} timeout')
            # 轮盘已展开时，直接稳定后点击目标分类中心（不设长 interval，避免落回重点左下角把轮盘关掉）
            if self.appear(check_click):
                if self.wait_until_pos_stable(check_click, stable_time=0.4, timeout=2.0):
                    if hasattr(self.device, 'click_record_clear'):
                        self.device.click_record_clear()
                    self._click_centered_rule(check_click)
                    open_wheel_timer.reset()
                    time.sleep(0.35)
                continue
            # 轮盘未展开时，点击左下角当前任意分类图标展开轮盘（不限于“全部”）
            if open_wheel_timer.reached():
                cur_btn = self._find_current_shikigami_class_button(match_selected)
                if cur_btn is not None:
                    if hasattr(self.device, 'click_record_clear'):
                        self.device.click_record_clear()
                    self._click_centered_rule(cur_btn)
                    open_wheel_timer.reset()
                    time.sleep(0.4)
                    continue
            time.sleep(0.2)

    def unset_shikigami_max_lv(self):
        """
        要求在式神育成的界面
        拉下满级的式神，留空位置
        :return:
        """
        while 1:
            self.screenshot()
            if not self.appear(self.I_RS_LEVEL_MAX):
                break
            else:
                self.appear_then_click(self.I_RS_LEVEL_MAX, interval=0.5)
        logger.info('Unset all shikigami max lv')

    def set_shikigami(self, shikigami_order: int = 7, stop_image: RuleImage = None):
        """
        要求在式神育成的界面
        选择式神 1-7
        :param stop_image:  结束的图片，如果不出现就结束
        :param shikigami_order:
        :return:
        """
        # 选择式神
        _click_match = {1: self.C_SHIKIGAMI_LEFT_1,
                        2: self.C_SHIKIGAMI_LEFT_2,
                        3: self.C_SHIKIGAMI_LEFT_3,
                        4: self.C_SHIKIGAMI_LEFT_4,
                        5: self.C_SHIKIGAMI_LEFT_5,
                        6: self.C_SHIKIGAMI_LEFT_6,
                        7: self.C_SHIKIGAMI_LEFT_7}
        click_match = _click_match[shikigami_order]
        TIMEOUT_SEC = 120          # 超时时长（秒）
        start_time = time.time()   # 记录起始时间
        click_interval_timer = Timer(1.5).start()  # 点击选择式神间隔
        clicked = False
        while 1:
            # ——1. 先做超时检查——
            if time.time() - start_time > TIMEOUT_SEC:
                logger.error('寄养等待超过 2 分钟，自动退出')
                raise GameStuckError('寄养超时（>120 s）')
            # 恢复点击操作
            if click_interval_timer.reached_and_reset():
                clicked = False
            self.screenshot()
            if self.appear_then_click(self.I_U_CONFIRM_SMALL, interval=0.5):
                clicked = False  # 点击了确认, 恢复选式神的操作
                continue
            if not self.appear(stop_image):
                break
            # 与下方点击第7个式神操作互斥, 防止确认按钮还没有出现被下方取消掉
            if not clicked and self.click(click_match, interval=1.5):
                clicked = True
                continue
            if not clicked and self.click(_click_match[6], interval=4.5):
                # 有的时候第七个格子被占用到寄养上去了
                # 导致一直无法选上
                clicked = True
                continue
            if self.appear_then_click(self.I_U_CIRCLE_ALTERNATE, interval=2.5):
                self.appear_then_click(self.I_U_CONFIRM_ALTERNATE, interval=1.5)
                continue
        logger.info('Set shikigami: %d' % shikigami_order)

    def detect_no_shikigami(self) -> bool:
        self.screenshot()
        if self.appear(self.I_DETECT_EMPTY_1)\
            or self.appear(self.I_DETECT_EMPTY_2) \
                or self.appear(self.I_DETECT_EMPTY_3) \
                or self.appear(self.I_DETECT_EMPTY_4) \
                or self.appear(self.I_DETECT_EMPTY_5) \
                or self.appear(self.I_DETECT_EMPTY_6):
            return True
        return False


if __name__ == '__main__':
    from module.config.config import Config
    from module.device.device import Device

    c = Config('日常2')
    d = Device(c)
    t = ReplaceShikigami(c, d)
    t.switch_shikigami_class(ShikigamiClass.N)
