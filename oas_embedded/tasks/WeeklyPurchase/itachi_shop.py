# This Python file uses the following encoding: utf-8
import time
import re
import cv2
import numpy as np
from module.atom.ocr import RuleOcr
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed

from module.logger import logger
from tasks.Chess.assets import ChessAssets
from tasks.Component.Buy.buy import Buy
from tasks.GameUi.game_ui import GameUi
from tasks.GameUi.page import page_chess
from tasks.WeeklyPurchase.assets import WeeklyPurchaseAssets
from tasks.WeeklyPurchase.config import ItachiCoinShop as ItachiCoinShopConfig
from tasks.WeeklyPurchase.page import page_itachi_shop


class ItachiCoinShop(Buy, GameUi, WeeklyPurchaseAssets):
    """仅购买棋局商店的小、中、大鼬乐礼盒，不选择纹章。"""

    ENTERTAINMENT_OVERLAY_TIMEOUT = 8.0
    ENTERTAINMENT_STABLE_TIME = 1.0
    GIFT_DIALOG_TIMEOUT = 3.0
    PURCHASE_RESULT_TIMEOUT = 8.0
    PURCHASE_RETURN_GRACE = 3.0
    REWARD_DISMISS_TIMEOUT = 5.0
    MAX_GIFT_PURCHASES = 3

    def execute_itachi_coin_shop(self, con: ItachiCoinShopConfig) -> None:
        if not con.itachi_coin_buy_jade:
            logger.info('Itachi coin purchase is disabled')
            return

        logger.hr('Start Itachi coin shop', 1)
        self.goto_page(page_chess)
        if not self._wait_entertainment_overlay_closed():
            logger.warning('Itachi Park overlay did not close; skip coin purchase')
            return

        self.goto_page(page_itachi_shop)
        purchased = 0
        offers = (('小型鼬乐礼盒', 100, (744,143,135,35), (780,190,55,50)),
                  ('中型鼬乐礼盒', 200, (958,143,145,35), (995,190,55,50)),
                  ('大型鼬乐礼盒', 300, (744,372,140,35), (780,420,55,50)))
        for offer in offers:
            self._itachi_expected_offer = offer[:2]
            if not self._open_front_gift_once(offer):
                continue  # Explicit sold-out text, never an unresponsive click.
            if not self._buy_opened_gift():
                break
            purchased += 1

        logger.info(f'Itachi coin gifts purchased: {purchased}')
        self.goto_page(page_chess)

    def _wait_entertainment_overlay_closed(self) -> bool:
        """处理鼬乐园附属页，跳过消失并稳定后才允许识别商店。"""

        deadline = time.monotonic() + self.ENTERTAINMENT_OVERLAY_TIMEOUT
        stable_since = None
        while time.monotonic() < deadline:
            self.screenshot()
            if self.appear(ChessAssets.I_SKIP):
                self.appear_then_click(ChessAssets.I_SKIP, interval=0.5)
                stable_since = None
                continue

            if stable_since is None:
                stable_since = time.monotonic()
                continue
            if time.monotonic() - stable_since >= self.ENTERTAINMENT_STABLE_TIME:
                return True

        return False

    def _open_front_gift_once(self, offer=None) -> bool:
        """Read the named card in two frames, then open it exactly once."""
        if getattr(self.device, '_itachi_gift_payment_pending', False):
            raise TaskRecoveryFailed('Itachi payment remains uncertain; refusing another gift')
        if offer is None:
            raise TaskRecoveryFailed('Itachi gift requires an explicit named slot')
        title, cost, title_roi, click_roi = offer
        d = self.device
        context = self._itachi_context()
        seen = {d.image_frame_id}
        sold = []
        for _ in range(2):
            self.screenshot()
            stamp = time.monotonic()
            frame = d.image_frame_id
            if (self.device is not d or self._itachi_context() != context
                    or frame is None or frame in seen or d.image.shape != (720,1280,3)
                    or not self.appear(self.I_ITACHI_SHOP_CHECK)
                    or not self.appear(self.I_ITACHI_SHOP_CLOSE)
                    or self.appear(self.I_BUY_PLUS) or self.appear(self.I_UI_REWARD, threshold=.6)):
                raise TaskRecoveryFailed('Itachi card requires fresh unobstructed shop frames')
            seen.add(frame)
            rule = RuleOcr(roi=title_roi, area=title_roi, mode='Single', method='Default',
                           keyword='', name='itachi_card_title')
            actual = re.sub(r'\s+', '', str(rule.ocr(d.image) or ''))
            if actual != title:
                raise TaskRecoveryFailed('Itachi named card is missing; no blind slot click')
            x, y, _, _ = title_roi
            status_roi = (x, y+108, 140, 65)
            rule = RuleOcr(roi=status_roi, area=status_roi, mode='Single', method='Default',
                           keyword='', name='itachi_card_status')
            status = re.sub(r'\s+', '', str(rule.ocr(d.image) or ''))
            sold.append(status in ('已售罄', '已购买', '本周已购买', '售罄'))
            if self.device is not d or d.image_frame_id != frame or self._itachi_context() != context:
                raise TaskRecoveryFailed('Itachi card observation ownership changed')
        if sold == [True, True]:
            logger.info(f'Itachi explicitly sold out: {title}')
            return False
        if sold != [False, False]:
            raise TaskRecoveryFailed('Itachi sold-out status changed')
        source = d.image.copy()
        x,y,w,h = click_roi
        def owned(point):
            return (self.device is d and self._itachi_context() == context
                    and d.image_frame_id == frame and 0 <= time.monotonic()-stamp <= 2
                    and x <= point[0] < x+w and y <= point[1] < y+h
                    and np.array_equal(d.image, source))
        click = RuleClick(click_roi, click_roi, name='itachi_gift')
        receipt = self.click_result(click, before_dispatch=owned, prepare_confirmation=False)
        if receipt.status != ActionStatus.DISPATCHED:
            raise TaskRecoveryFailed('Itachi card opening was not safely dispatched')
        deadline = time.monotonic() + self.GIFT_DIALOG_TIMEOUT
        seen = {frame}
        while time.monotonic() < deadline:
            self.screenshot()
            if self.device is not d or self._itachi_context() != context:
                raise TaskRecoveryFailed('Itachi card opening ownership changed')
            if d.image_frame_id is None or d.image_frame_id in seen:
                continue
            seen.add(d.image_frame_id)
            if self.appear(self.I_BUY_PLUS):
                return True
        # Diagnostic only (no extra clicks): capture why the opened Itachi card did not match I_BUY_PLUS
        try:
            from pathlib import Path as _P
            diag_img = getattr(d, 'image', None)
            if isinstance(diag_img, np.ndarray) and diag_img.shape == (720, 1280, 3):
                diag_ocr = RuleOcr(roi=(420, 130, 440, 470), area=(420, 130, 440, 470),
                                   mode='Full', method='Default', keyword='', name='itachi_diag')
                diag_items = diag_ocr.detect_and_ocr(diag_img, logDisplay=False) or []
                diag_txt = ' | '.join(
                    str(getattr(it, 'ocr_text', '') or '').strip()
                    for it in diag_items if str(getattr(it, 'ocr_text', '') or '').strip()
                )
                logger.warning(
                    f'Itachi card open miss ({title}): shop_check={self.appear(self.I_ITACHI_SHOP_CHECK)} '
                    f'buy_add={self.appear(self.I_BUY_ADD)} buy_sub={self.appear(self.I_BUY_SUB)} '
                    f'reward={self.appear(self.I_UI_REWARD, threshold=0.6)} ocr=[{diag_txt[:200]}]'
                )
                diag_dir = _P(__file__).resolve().parents[3] / 'data' / 'itachi_debug'
                diag_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(diag_dir / 'last_card_open_fail.png'), cv2.cvtColor(diag_img, cv2.COLOR_RGB2BGR))
        except Exception:
            pass
        # New shop UI: tapping the gift opens a read-only detail tooltip ("可获得勾玉×50…")
        # instead of the buy dialog. No payment was dispatched; close the tooltip on a
        # blank panel spot so it cannot block later navigation, then report unsupported.
        if self._itachi_detail_tooltip_visible():
            for blank in ((230, 610), (700, 330)):
                try:
                    d.click(x=blank[0], y=blank[1], control_name='ITACHI_TOOLTIP_DISMISS')
                except TypeError:
                    d.click(blank[0], blank[1])
                except Exception:
                    break
                time.sleep(0.6)
                self.screenshot()
                if not self._itachi_detail_tooltip_visible():
                    break
            raise TaskRecoveryFailed('Itachi gift opened detail tooltip only; purchase UI unsupported, skipped without payment')
        raise TaskRecoveryFailed('Itachi card did not open; purchase state remains unknown')

    def _itachi_detail_tooltip_visible(self) -> bool:
        img = getattr(self.device, 'image', None)
        if not isinstance(img, np.ndarray) or img.shape != (720, 1280, 3):
            return False
        try:
            rule = RuleOcr(roi=(540, 220, 330, 90), area=(540, 220, 330, 90), mode='Full',
                           method='Default', keyword='', name='itachi_detail_tooltip')
            items = rule.detect_and_ocr(img, logDisplay=False) or []
            txt = ''.join(str(getattr(it, 'ocr_text', '') or '') for it in items)
            return '可获得' in txt
        except Exception:
            return False

    def _read_itachi_coin(self) -> tuple[int, int] | None:
        result = self.O_ITACHI_COIN.ocr(self.device.image)
        if isinstance(result, tuple) and len(result) >= 3:
            current, _, total = result[:3]
            if type(current) is int and current >= 0 and type(total) is int and total > 0:
                logger.info(f'Itachi coin: {current}/{total}')
                return int(current), int(total)
        logger.warning(f'Itachi coin OCR failed: {result}')
        return None

    def _read_buy_cost(self) -> int | None:
        result = self.O_ITACHI_BUY_COST.ocr(self.device.image)
        if type(result) is int and result > 0:
            logger.info(f'Itachi gift cost: {result}')
            return result
        logger.warning(f'Itachi gift cost OCR failed: {result}')
        return None

    def _buy_opened_gift(self) -> bool:
        """确认一次购买，并区分奖励成功与直接退回商店的失败状态。"""

        context = self._itachi_context()
        seen = {self.device.image_frame_id}
        values = []
        for _ in range(2):
            self.screenshot()
            frame = self.device.image_frame_id
            captured_at = time.monotonic()
            if frame is None or frame in seen or self._itachi_context() != context:
                raise TaskRecoveryFailed('Itachi offer ownership or frame changed')
            seen.add(frame)
            if getattr(self.device.image, 'shape', ()) != (720,1280,3) or not self.appear(self.I_BUY_PLUS):
                raise TaskRecoveryFailed('Itachi exact gift dialog is missing')
            roi = (480, 155, 320, 65)
            rule = RuleOcr(roi=roi, area=roi, mode='Single', method='Default',
                           keyword='', name='itachi_exact_gift_title')
            title = re.sub(r'\s+', '', str(rule.ocr(self.device.image) or ''))
            coin = self._read_itachi_coin()
            cost = self._read_buy_cost()
            if not re.fullmatch(r'[小中大]型鼬乐礼盒', title) or coin is None or cost is None:
                raise TaskRecoveryFailed('Itachi title, balance or price is unknown; no payment')
            expected = getattr(self, '_itachi_expected_offer', None)
            if expected is not None and (title, cost) != expected:
                raise TaskRecoveryFailed('Itachi selected gift title or fixed price changed; no payment')
            values.append((title, coin[0], cost))
        if (values[0] != values[1] or self.device.image_frame_id != frame
                or self._itachi_context() != context):
            raise TaskRecoveryFailed('Itachi offer values changed; no payment')
        before_coin = coin
        if coin[0] < cost:
            self._close_insufficient_itachi_offer(context, source_time=captured_at)
            return False
        d = self.device
        if getattr(d, '_itachi_gift_payment_pending', False):
            raise TaskRecoveryFailed('Itachi payment remains uncertain; refusing replay')
        source = d.image_frame_id
        panel = d.image[110:620,420:860].copy()
        def owns_payment(point):
            return (self.device is d and self._itachi_context() == context
                    and d.image_frame_id == source and 0 <= time.monotonic()-captured_at <= 2
                    and 551 <= point[0] < 725 and 563 <= point[1] < 580
                    and np.array_equal(d.image[110:620,420:860], panel))
        d._itachi_gift_payment_pending = True
        receipt = self.click_result(self.C_BUY_MORE, before_dispatch=owns_payment,
                                    prepare_confirmation=False)
        if (receipt.status != ActionStatus.DISPATCHED or self.device is not d
                or self._itachi_context() != context):
            raise TaskRecoveryFailed('Itachi payment was not safely dispatched')

        deadline = time.monotonic() + self.PURCHASE_RESULT_TIMEOUT
        dialog_absent_since = None
        while time.monotonic() < deadline:
            self.screenshot()
            if self.device is not d or self._itachi_context() != context:
                raise TaskRecoveryFailed('Itachi result ownership changed')
            if self.appear(self.I_UI_REWARD, threshold=0.6):
                reward_closed = self._dismiss_purchase_reward(context)
                if reward_closed:
                    after_reward = self._itachi_context()
                    if (self.device is not d or after_reward[:-1] != context[:-1]
                            or after_reward[-1] < context[-1]
                            or not self._verify_coin_cost(before_coin, cost, after_reward)):
                        raise TaskRecoveryFailed('Itachi reward closed but exact cost is unverified')
                    d._itachi_gift_payment_pending = False
                    return True
                raise TaskRecoveryFailed('Itachi gift reward did not close')

            if self.appear(self.I_BUY_PLUS):
                dialog_absent_since = None
                continue

            if dialog_absent_since is None:
                dialog_absent_since = time.monotonic()
                continue
            if time.monotonic() - dialog_absent_since >= self.PURCHASE_RETURN_GRACE:
                logger.warning('Itachi gift purchase failed or coin is insufficient')
                raise TaskRecoveryFailed('Itachi dispatched purchase result is unverified')

        raise TaskRecoveryFailed('Itachi gift purchase result timeout; refusing replay')

    def _dismiss_purchase_reward(self, context=None) -> bool:
        d = self.device
        context = self._itachi_context() if context is None else context
        def owned():
            return self.device is d and self._itachi_context() == context
        if getattr(d, '_itachi_reward_close_pending', False):
            raise TaskRecoveryFailed('Itachi reward close remains uncertain; refusing replay')
        seen = {d.image_frame_id}
        reward = []
        for _ in range(2):
            if not owned():
                raise TaskRecoveryFailed('Itachi reward ownership changed')
            self.screenshot()
            captured = time.monotonic()
            frame = d.image_frame_id
            if not owned() or frame is None or frame in seen:
                raise TaskRecoveryFailed('Itachi reward requires fresh owned frames')
            seen.add(frame)
            reward.append(bool(self.appear(self.I_UI_REWARD, threshold=0.6)))
            if not reward[-1] and (self.appear(self.I_BUY_PLUS) or not self.appear(self.I_ITACHI_SHOP_CHECK)):
                raise TaskRecoveryFailed('Itachi reward changed to an unknown surface')
        if reward == [False, False]:
            return True  # Reward already disappeared; the caller still verifies exact coin cost.
        if reward != [True, True]:
            raise TaskRecoveryFailed('Itachi reward identity changed between frames')
        source = d.image_frame_id
        image = d.image.copy()
        def before_dispatch(point):
            return (owned() and d.image_frame_id == source and 0 <= time.monotonic()-captured <= 2
                    and np.array_equal(d.image, image))
        d._itachi_reward_close_pending = True
        receipt = self.click_result(self.C_UI_REWARD, before_dispatch=before_dispatch,
                                    prepare_confirmation=False)
        if receipt.status != ActionStatus.DISPATCHED:
            raise TaskRecoveryFailed('Itachi reward close was not safely dispatched')
        def shop():
            return (owned() and not self.appear(self.I_UI_REWARD, threshold=0.6)
                    and not self.appear(self.I_BUY_PLUS) and self.appear(self.I_ITACHI_SHOP_CHECK))
        self.verify_action_result(receipt, shop, (self.C_UI_REWARD,),
                                  evidence='Itachi reward closed to exact shop', timeout=5)
        expected = (*context[:-1], context[-1]+1)
        if self.device is not d or self._itachi_context() != expected:
            raise TaskRecoveryFailed('Itachi reward ownership changed after verification')
        d._itachi_reward_close_pending = False
        return True

    def _itachi_context(self):
        d = self.device
        g = getattr(d, '_task_flow_guard', None)
        if (g is None or getattr(g, 'task', None) is not self
                or getattr(g, 'device', None) is not d
                or getattr(g, '_entered', False) is not True
                or getattr(g, 'command', None) != 'WeeklyPurchase'
                or getattr(d, '_handling_invitation', False)):
            raise TaskRecoveryFailed('Itachi action requires active WeeklyPurchase ownership')
        return (id(d), id(g), getattr(d, '_escape_generation', 0),
                getattr(d, '_accepted_invitation_generation', 0),
                getattr(d, '_task_flow_progress_generation', 0))

    def _close_insufficient_itachi_offer(self, context, *, source_time=None):
        d = self.device
        if getattr(d, '_itachi_insufficient_close_pending', False):
            raise TaskRecoveryFailed('Itachi insufficient close is uncertain; refusing replay')
        source = d.image_frame_id
        stamp = time.monotonic() if source_time is None else source_time
        image = d.image.copy()
        regions = ((426, 110, 428, 30), (424, 300, 14, 100))
        anchors = [image[y:y+h, x:x+w].copy() for x, y, w, h in regions]
        def owned():
            return self.device is d and self._itachi_context() == context
        def before_dispatch(point):
            return (owned() and point == (1000, 660) and d.image_frame_id == source
                    and 0 <= time.monotonic()-stamp <= 2
                    and np.array_equal(d.image[110:620, 420:860], image[110:620, 420:860]))
        close = RuleClick((1000,660,1,1), (1000,660,1,1), name='ITACHI_INSUFFICIENT_CLOSE_ONCE')
        d._itachi_insufficient_close_pending = True
        receipt = self.click_result(close, before_dispatch=before_dispatch, prepare_confirmation=False)
        if receipt.status != ActionStatus.DISPATCHED:
            raise TaskRecoveryFailed('Itachi close was not safely dispatched')
        def shop():
            if not owned() or d.image.shape != image.shape:
                return False
            for (x,y,w,h), anchor in zip(regions, anchors):
                patch = d.image[y:y+h,x:x+w]
                score = float(cv2.matchTemplate(patch, anchor, cv2.TM_CCOEFF_NORMED)[0,0])
                mae = float(np.abs(patch.astype(np.int16)-anchor.astype(np.int16)).mean())
                if np.isfinite(score) and score >= .96 and mae <= 15:
                    return False
            return not self.appear(self.I_BUY_PLUS) and self.appear(self.I_ITACHI_SHOP_CHECK)
        self.verify_action_result(receipt, shop, (close,),
                                  evidence='insufficient Itachi gift closed to shop', timeout=8)
        expected = (*context[:-1], context[-1]+1)
        if self._itachi_context() != expected:
            raise TaskRecoveryFailed('Itachi close ownership changed after verification')
        d._itachi_insufficient_close_pending = False
        logger.info('Itachi coin insufficient; offer safely closed without payment')

    def _verify_coin_cost(self, before_coin, cost, context=None) -> bool:
        if before_coin is None or type(cost) is not int or cost <= 0:
            return False
        context = self._itachi_context() if context is None else context
        seen = {self.device.image_frame_id}
        for _ in range(2):
            self.screenshot()
            frame = self.device.image_frame_id
            if frame is None or frame in seen or self._itachi_context() != context:
                return False
            seen.add(frame)
            after_coin = self._read_itachi_coin()
            if (after_coin is None or before_coin[0]-after_coin[0] != cost
                    or self.device.image_frame_id != frame or self._itachi_context() != context):
                return False
        self.device.confirm_control_progress((self.C_ITACHI_GIFT, self.C_BUY_MORE))
        logger.info(f'Itachi gift purchase confirmed in two fresh frames: consumed={cost}')
        return True
