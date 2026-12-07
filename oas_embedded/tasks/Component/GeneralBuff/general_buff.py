# This Python file uses the following encoding: utf-8
# @author runhey
# github https://github.com/runhey
import time

from tasks.Component.GeneralBuff.assets import GeneralBuffAssets
from module.atom.ocr import RuleOcr
from module.atom.image import RuleImage
from tasks.base_task import BaseTask
from module.logger import logger
from module.exception import TaskRecoveryFailed
from typing import Optional


class GeneralBuff(BaseTask, GeneralBuffAssets):

    @staticmethod
    def _normalize_buff_text(text: str) -> str:
        if not text:
            return ''
        return (
            str(text)
            .replace('％', '%')
            .replace(' ', '')
            .replace('\u3000', '')
            .replace('\t', '')
            .strip()
        )

    @classmethod
    def _buff_ocr_matches(cls, ocr_text: str, keyword: str) -> bool:
        norm_text = cls._normalize_buff_text(ocr_text)
        norm_kw = cls._normalize_buff_text(keyword)
        if not norm_text or not norm_kw:
            return False
        if norm_text == norm_kw or norm_kw in norm_text:
            return True
        if '100%' in norm_kw:
            if '金币' in norm_kw:
                return '金币' in norm_text and '100%' in norm_text
            if '经验' in norm_kw:
                return '经验' in norm_text and '100%' in norm_text
        elif '50%' in norm_kw:
            if '金币' in norm_kw:
                return '金币' in norm_text and '50%' in norm_text and '100%' not in norm_text
            if '经验' in norm_kw:
                return '经验' in norm_text and '50%' in norm_text and '100%' not in norm_text
        return False

    def _toggle_buff_switch(self, area: tuple[int, int, int, int], is_open: bool, label: str) -> bool:
        self.set_switch_area(area)
        if is_open:
            if self.appear(self.I_OPEN_YELLOW):
                logger.info(f'{label} buff already open')
                return True
            if not self.appear(self.I_CLOSE_RED):
                logger.warning(f'{label} buff switch not detected in area {area}')
                return False
            logger.info(f'Start open {label} buff')
            self.ui_click(self.I_CLOSE_RED, self.I_OPEN_YELLOW, interval=1)
            return True
        if self.appear(self.I_CLOSE_RED):
            logger.info(f'{label} buff already closed')
            return True
        if not self.appear(self.I_OPEN_YELLOW):
            logger.warning(f'{label} buff switch not detected in area {area}')
            return False
        logger.info(f'Start close {label} buff')
        self.ui_click(self.I_OPEN_YELLOW, self.I_CLOSE_RED, interval=1)
        return True

    def open_buff(self):
        """
        打开buff的总界面
        :return:
        """
        logger.info('Open buff')
        open_deadline = time.monotonic() + self.device.performance.timeout(20)
        while time.monotonic() < open_deadline:
            self.screenshot()
            if self.appear(self.I_CLOUD):
                break
            if self.appear_then_click(self.I_BUFF_1, interval=2):
                continue
            if self.ocr_appear_click(self.O_GB_BUFF_2, interval=2):
                continue
            time.sleep(0.3)
        else:
            raise TaskRecoveryFailed('Buff panel did not open')
        deadline = time.monotonic() + self.device.performance.timeout(30)
        swipes = 0
        while time.monotonic() < deadline:
            self.screenshot()
            if self.appear(self.I_AWAKE):
                return self._ui_verify(lambda: self.appear(self.I_CLOUD) and self.appear(self.I_AWAKE),
                                       [self.S_BUFF_UP] if swipes else [])
            if not self.appear(self.I_CLOUD):
                raise TaskRecoveryFailed('Buff panel lost while scrolling to top')
            if swipes >= 3:
                # 账号可能没有觉醒加成（0分钟时不显示 I_AWAKE），已确认顶栏 I_CLOUD 存在则直接放行。
                logger.info('Buff panel open at top without I_AWAKE; continuing')
                return True
            if self.swipe(self.S_BUFF_UP, interval=2):
                swipes += 1
                self.screenshot()
                if not self.appear(self.I_CLOUD):
                    raise TaskRecoveryFailed('Buff panel lost after scrolling')
        raise TaskRecoveryFailed('Buff list did not reach its top after three verified swipes')

    def close_buff(self):
        """
        关闭buff的总界面, 但是要确保buff界面已经打开了
        :return:
        """
        logger.info('Close buff')
        close_deadline = time.monotonic() + self.device.performance.timeout(15)
        while time.monotonic() < close_deadline:
            self.screenshot()
            if not self.appear(self.I_CLOUD):
                return
            if self.appear_then_click(self.I_BUFF_1, interval=1.5):
                continue
            if self.ocr_appear_click(self.O_GB_BUFF_2, interval=1.5):
                continue
            # 点击面板外安全区域收起加成弹窗
            self.device.click(x=200, y=360, control_name='close_buff_outside')
            time.sleep(0.8)

    def get_area(self, buff: RuleOcr) -> Optional[tuple[int, int, int, int]]:
        """
        获取要点击的开关buff的区域
        :param cls:
        :param image:
        :param buff:
        :return:  如果没有就返回None
        """
        # 防止邀请框挡住BUFF框架
        self.reject_invite()
        self.screenshot()
        result_list = buff.detect_and_ocr(self.device.image)
        area = None
        for result in result_list:
            if self._buff_ocr_matches(getattr(result, 'ocr_text', ''), getattr(buff, 'keyword', '')):
                box = result.box
                left = float(min(pt[0] for pt in box))
                top = float(min(pt[1] for pt in box))
                right = float(max(pt[0] for pt in box))
                bottom = float(max(pt[1] for pt in box))
                area = (buff.roi[0] + left, buff.roi[1] + top, right - left, bottom - top)
                break
        if area is None:
            return None
        # 开始的x坐标在文字右边，同时确保覆盖右侧实际开关列 (x=760..845)
        raw_x = int(area[0] + area[2] + 10)
        start_x = min(755, raw_x) if raw_x < 770 else raw_x
        end_x = max(raw_x + 80, 845)
        start_y = max(110, int(area[1] - 12))
        width = max(80, min(1279 - start_x, end_x - start_x))
        height = max(48, int(area[3] + 24))
        return int(start_x), int(start_y), int(width), int(height)

    def set_switch_area(self, area):
        """
        设置开关的区域
        :param area:
        :return:
        """
        self.I_OPEN_YELLOW.roi_back = list(area)  # 动态设置roi
        self.I_CLOSE_RED.roi_back = list(area)

    def gold_50(self, is_open: bool = True) -> bool:
        """
        金币50buff
        :param is_open: 是否打开
        :return: 识别到且操作成功True
        """
        logger.info('Gold 50 buff')
        self.screenshot()
        area = self.get_area(self.O_GOLD_50) or self.get_area_image(self.I_GOLD_50)
        if not area:
            logger.warning('No gold 50 buff')
            return False
        return self._toggle_buff_switch(area, is_open, 'gold50')

    def gold_100(self, is_open: bool = True) -> bool:
        """
        金币100buff
        :param is_open: 是否打开
        :return:
        """
        logger.info('Gold 100 buff')
        self.screenshot()
        area = self.get_area(self.O_GOLD_100) or self.get_area_image(self.I_GOLD_100)
        if not area:
            logger.warning('No gold 100 buff')
            return False
        return self._toggle_buff_switch(area, is_open, 'gold100')

    def exp_50(self, is_open: bool = True) -> bool:
        """
        经验50buff
        :param is_open: 是否打开
        :return:
        """
        logger.info('Exp 50 buff')
        max_swipe = 3
        while True:
            self.screenshot()
            area = self.get_area(self.O_EXP_50) or self.get_area_image(self.I_EXP_50)
            if area:
                self.set_switch_area(area)
                if self.appear(self.I_CLOSE_RED) or self.appear(self.I_OPEN_YELLOW):
                    break
            if max_swipe <= 0:
                logger.warning('No exp 50 buff')
                return False
            self.device.swipe(p2=(530, 240), p1=(580, 320))
            max_swipe -= 1
            time.sleep(1)
        return self._toggle_buff_switch(area, is_open, 'exp50')

    def exp_100(self, is_open: bool = True) -> bool:
        """
        经验100buff
        :param is_open: 是否打开
        :return:
        """
        logger.info('Exp 100 buff')
        max_swipe = 3
        while True:
            self.screenshot()
            area = self.get_area(self.O_EXP_100) or self.get_area_image(self.I_EXP_100)
            if area:
                self.set_switch_area(area)
                if self.appear(self.I_CLOSE_RED) or self.appear(self.I_OPEN_YELLOW):
                    break
            if max_swipe <= 0:
                logger.warning('No exp 100 buff')
                return False
            self.device.swipe(p2=(530, 240), p1=(580, 320))
            max_swipe -= 1
            time.sleep(1)
        return self._toggle_buff_switch(area, is_open, 'exp100')

    def get_area_image(self, target: RuleImage) -> Optional[tuple[int, int, int, int]]:
        """
        获取觉醒加成或者是御魂加成所要点击的区域
        因为实在的图片比ocr快
        :param image:
        :param target:
        :return:
        """
        self.reject_invite()
        self.screenshot()

        if not self.appear(target):
            logger.warning(f'No {target.name} buff')
            return None
        start_x = int(target.roi_front[0] + 390)
        start_y = int(target.roi_front[1])
        width = 80
        height = int(target.roi_front[3])
        return start_x, start_y, width, height

    def awake(self, is_open: bool = True):
        """
        觉醒buff
        :param is_open: 是否打开
        :return:
        """
        logger.info('Awake buff')
        self.screenshot()
        area = self.get_area_image(self.I_AWAKE)
        if not area:
            logger.warning('No awake buff')
            return None
        self.set_switch_area(area)
        if is_open:
            logger.info('Start open awake buff')
            self.ui_click(self.I_CLOSE_RED, self.I_OPEN_YELLOW, interval=1)
            return True
        logger.info('Start close awake buff')
        self.ui_click(self.I_OPEN_YELLOW, self.I_CLOSE_RED, interval=1)
        return True

    def soul(self, is_open: bool = True):
        """
        御魂buff
        :param is_open: 是否打开
        :return:
        """
        logger.info('Soul buff')
        self.screenshot()
        area = self.get_area_image(self.I_SOUL)
        if not area:
            logger.warning('No soul buff')
            return None
        self.set_switch_area(area)
        if is_open:
            logger.info('Start open soul buff')
            self.ui_click(self.I_CLOSE_RED, self.I_OPEN_YELLOW, interval=1)
            return True
        logger.info('Start close soul buff')
        self.ui_click(self.I_OPEN_YELLOW, self.I_CLOSE_RED, interval=1)
        return True

    def reject_invite(self):
        from tasks.Component.GeneralInvite.assets import GeneralInviteAssets as gia
        controls = (gia.I_I_REJECT_3, gia.I_I_REJECT_2, gia.I_I_REJECT_1)
        sent = set()
        deadline = time.monotonic() + self.device.performance.timeout(30)
        while time.monotonic() < deadline:
            self.screenshot()
            current = next((control for control in controls if self.appear(control)), None)
            if current is None:
                return self._ui_verify(lambda: not any(self.appear(control) for control in controls), [])
            if current.name in sent:
                raise TaskRecoveryFailed('Repeated invitation after verified rejection')
            if not self.appear_then_click(current):
                raise TaskRecoveryFailed('Invitation rejection input was blocked')
            sent.add(current.name)
            self._ui_verify(lambda: not self.appear(current), [current])
        raise TaskRecoveryFailed('Invitation rejection did not complete')


if __name__ == '__main__':
    from module.config.config import Config
    from module.device.device import Device

    c = Config('日常2')
    d = Device(c)
    t = GeneralBuff(c, d)

    t.awake(is_open=True)
