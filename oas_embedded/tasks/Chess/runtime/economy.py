"""Chess runtime: shop access, purchasing, and atomic economy operations."""

# This Python file uses the following encoding: utf-8

import re
import time

from tasks.Chess.runtime.shop_batch import begin_shop_batch, buy_shop_batch, settle_shop_batch

import cv2
import numpy as np

from module.atom.click import RuleClick
from module.atom.image import RuleImage
from module.atom.ocr import RuleOcr
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from module.logger import logger
from module.device.click_verification import ClickResponseUnchanged, before_click, after_click, signature
from module.tomoe_trace import (record_chess_shop_purchase, record_chess_shop_scan,
                                record_chess_tactical)
from tasks.Chess.strategy.shikigami_catalog import (
    KNOWN_BONDS,
    NON_SHOP_SHIKIGAMI,
    SHIKIGAMI_ENTRIES,
    SHIKIGAMI_BY_ROMAJI,
    STORE_SHIKIGAMI_BY_SIGNATURE,
    bond_key,
    normalize_bond_ocr_text,
)


class ChessEconomyMixin:
    """Internal mixin; use through ``ScriptTask`` only."""

    # I_MARKET remains the cloth-edge recognition asset, never the tap point.
    # Round-4 real click evidence puts this compact region inside the circle.
    C_MARKET_TOGGLE = RuleClick(
        roi_front=(1190, 642, 30, 28), roi_back=(1190, 642, 30, 28),
        name='CHESS_MARKET_TOGGLE', profile='High')
    C_EXPERIENCE_CENTER = RuleClick(
        roi_front=(75, 625, 20, 20), roi_back=(75, 625, 20, 20),
        name='CHESS_EXPERIENCE_CENTER', profile='High')

    def _market_toggle_context(self, opened):
        return (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                self._read_round_number(), self._read_chess_mode(), opened,
                getattr(self.device, '_escape_generation', 0),
                getattr(self.device, '_accepted_invitation_generation', 0))

    def _click_market_toggle_guarded(self, key, opened, deadline):
        device = self.device
        rule = self.C_MARKET_TOGGLE
        name = str(rule)
        if (getattr(getattr(self.device, 'image', None), 'shape', ()) != (720, 1280, 3)
                or getattr(self.device, '_handling_invitation', False)
                or time.monotonic() >= deadline
                or self.device.handle_control_check(name) is False):
            return False
        if (self.device is not device
                or getattr(getattr(self.device, 'image', None), 'shape', ()) != (720, 1280, 3)):
            return False
        point = rule.coord()
        before_click(self.device, *point, name)
        previous = getattr(self.device, 'image_frame_id', None)
        self.screenshot()
        frame = getattr(self.device, 'image_frame_id', None)
        if (self.device is not device
                or getattr(getattr(self.device, 'image', None), 'shape', ()) != (720, 1280, 3)
                or frame is None or frame == previous or self._market_toggle_context(opened) != key
                or getattr(self.device, '_handling_invitation', False)
                or self.appear(self.I_SELECT_GRIGRI)
                or (key[2] == '备' and not self._is_preparation_mode())
                or self._observe_shop_visibility() is not (not opened)
                or self._market_toggle_context(opened) != key
                or getattr(self.device, 'image_frame_id', None) != frame
                or time.monotonic() >= deadline):
            return False
        # Device recovery and repeat checks have run; this is their final
        # same-context semantic frame, with coordinates in the circle.
        point = rule.coord()
        response_before = signature(self.device.image, *point)

        def owns_dispatch(position):
            # Control may hover/wait after this method's source checks. Re-read
            # the actual source immediately before its physical down/up.
            if self.device is not device or time.monotonic() >= deadline:
                return False
            previous = getattr(device, 'image_frame_id', None)
            self.screenshot()
            frame = getattr(device, 'image_frame_id', None)
            remaining = self._read_remaining_time()
            return (self.device is device and position == point
                    and remaining is not None and remaining >= 3
                    and getattr(getattr(device, 'image', None), 'shape', ()) == (720, 1280, 3)
                    and frame is not None and frame != previous
                    and self._market_toggle_context(opened) == key
                    and not getattr(device, '_handling_invitation', False)
                    and not self.appear(self.I_SELECT_GRIGRI)
                    and not self._discover_choices() and not self.appear(self.I_USE_SOUL)
                    and (key[2] != '备' or self._is_preparation_mode())
                    and self._observe_shop_visibility() is (not opened)
                    and self.device is device and self._market_toggle_context(opened) == key
                    and getattr(device, 'image_frame_id', None) == frame
                    and time.monotonic() < deadline)

        guard_rejected = False

        def final_guard(position):
            nonlocal guard_rejected
            allowed = owns_dispatch(position)
            guard_rejected = allowed is not True
            return allowed

        try:
            result = self.device.click(*point, control_check=False, control_name=name,
                                       before_dispatch=final_guard)
        except TaskRecoveryFailed:
            if guard_rejected:
                return False  # Control rejected before its physical input.
            raise
        if result is False:
            return False
        after_click(self.device, *point, name, response_before)
        return True  # Dispatch only; caller still requires two destination frames.

    def _shop_slots(self) -> list[tuple[int, RuleClick]]:
        """返回商店五个卡面点击区；编号按原资源定义从右向左。"""
        return [
            (
                index,
                getattr(self, f'C_SHIKIGAMI_{index}'),
            )
            for index in range(1, 6)
        ]

    def _is_shop_open(self) -> bool:
        """使用刷新按钮判断商店是否展开；禁止在此读取价格 OCR。

        ``check_market`` 是开店确认的辅助标志，不能用于“商店仍展开”
        的通用判断，否则商店关闭后仍可能命中该图标，导致上卡阶段被
        误判为商店未关闭。
        """
        visible = self._shop_refresh_marker_visible()
        if visible:
            self._shop_assumed_open = True
            return True
        # 战斗技能会遮住右侧刷新按钮。经济续跑期间以脚本自己记录的
        # 商店状态为准，避免因“看不见刷新”而反复开关商店。
        return bool(
            getattr(self, '_economy_battle_mode', False)
            and getattr(self, '_shop_assumed_open', False)
        )

    def _shop_refresh_marker_visible(self) -> bool:
        """刷新/金币不足刷新任一出现，表示商店明确展开。"""
        return self.appear(self.I_REFRESH) or self.appear(self.I_REFRESH_NOT_GOLD)

    def _shop_open_confirm_marker_visible(self) -> bool:
        """开店确认：非战阶段只看 refresh；战阶段追加 check_market。"""
        if self._shop_refresh_marker_visible():
            return True
        return self._read_chess_mode() == '战' and self.appear(
            self.I_CHECK_MARKET
        )

    def _shop_visible_for_purchase(self) -> bool:
        """购买派发前的开店证据；战阶段技能遮住 refresh 时以价格图标兜底。

        战斗技能特效常盖住右侧刷新按钮，但卡牌与价格图标仍在原位可读。
        若购买路径只认 refresh 模板，阵容卡已识别却永远派发不出点击
        （表现为识别后约 2 秒直接 outcome unknown、无任何 Buy 记录）。
        """
        if self._shop_refresh_marker_visible():
            return True
        if self._read_chess_mode() != '战':
            return False
        if self.appear(self.I_CHECK_MARKET):
            return True
        # 刷新按钮会被战斗技能遮住，卡牌价格图标仍能证明商店展开。
        for index in range(1, 6):
            roi = getattr(self, f'O_SHIKIGAMI_GOLD_{index}').roi
            if self.store_gold_rule.match_all_any(
                self.device.image, roi=list(roi),
                threshold=self.SHOP_GOLD_ICON_THRESHOLD,
                nms_threshold=0.3, frame_id=self.device.image_frame_id,
            ):
                return True
        return False

    def _is_preparation_mode(self) -> bool:
        """备阶段宽容判定：“战/鬼/待”显式否定；其余文字与 OCR 空帧
        都按备窗口处理（阶段字形 OCR 不稳，但非战斗几乎是备）。
        只有符咒弹窗与过期窗口给出硬否定。"""
        mode = self._read_chess_mode()
        if mode == '战' or mode == '鬼' or (
                mode is not None and '待' in mode):
            return False
        deadline = getattr(self, '_preparation_work_deadline', None)
        if deadline is not None and (
                time.monotonic() >= deadline
                or self._read_round_number() != self._preparation_work_round):
            return False
        if self.appear(self.I_SELECT_GRIGRI):
            logger.debug(
                'Interrupt Chess preparation immediately: grigri selection '
                'panel detected'
            )
            return False
        return True

    def _battle_economy_context_valid(self) -> bool:
        """战经济只允许在同回目的战阶段继续；新回目的备阶段必须抢占。

        战阶段的单个原子动作（开关商店、确认刷新、购买确认）可能耗时
        数十秒，长于下一回目的整个备窗口。若不主动让出状态机，经济
        循环会吞掉备阶段，导致每回合都跳过买卡/升级/装御魂/装符咒。
        因此以“回目未变且仍处于战阶段”作为继续战经济的硬条件。
        """
        round_no = getattr(self, '_battle_economy_round', None)
        if round_no is None:
            return True
        mode = self._read_chess_mode()
        round_now = self._read_round_number()
        if mode is None or round_now is None:
            # 商店点击后的“等待其他阴阳师战斗结束”横幅与提示气泡
            # 会短暂遮住回目与模式文字；此时读空不是阶段结束。沿用
            # 最近一次可读的 (回目, 战) 判断，避免战经济被误判结束。
            return getattr(
                self, '_battle_economy_readable_cache', None,
            ) == (round_no, '战')
        self._battle_economy_readable_cache = (round_now, mode)
        if mode != '战':
            return False
        return round_now == round_no

    def _is_purchase_allowed(self) -> bool:
        """商店动作遇到“鬼”必停；其余阶段由外层状态机调度。"""
        if not self._battle_economy_context_valid():
            logger.debug(
                'Stop Chess shop purchase: battle economy context ended'
            )
            return False
        mode = self._read_chess_mode()
        if mode == '备':
            budget = getattr(self, '_preparation_economy_deadline', None)
            return self._is_preparation_mode() and (
                budget is None or time.monotonic() + 8 < budget
            )
        return mode == '战'

    def _read_shop_gold(self) -> int | None:
        """读取当前金币；OCR 异常时返回 None，避免误停购买流程。"""
        value = self._chess_frame_ocr(self.O_GOLD)
        if not isinstance(value, int) or value < 0:
            logger.warning(f'Chess gold OCR invalid: [{value}]')
            return None
        return value

    @staticmethod
    def _parse_coin_text(raw_text: str) -> dict | None:
        """解析鼬乐币 m/600，并恢复斜杠丢失或误识别为 1/I 的结果。"""
        raw = ''.join(str(raw_text or '').split())
        if not raw:
            return None

        # 标准斜杠以及被识别为 I/l/竖线的分隔符。
        explicit = re.search(r'(\d{1,3})[/／Iil|](600)$', raw)
        recovered = False
        if explicit is not None:
            current = int(explicit.group(1))
            recovered = '/' not in raw and '／' not in raw
        else:
            digits = ''.join(re.findall(r'\d', raw))
            if not digits.endswith('600'):
                return None
            prefix = digits[:-3]
            # 3441600 表示 344/600，其中额外的 1 是斜杠误识别。
            if len(prefix) == 4 and prefix.endswith('1'):
                prefix = prefix[:-1]
                recovered = True
            elif prefix:
                recovered = True
            if not prefix:
                return None
            current = int(prefix)

        if not 0 <= current <= 600:
            return None
        return {
            'current': current,
            'remaining': 600 - current,
            'total': 600,
            'raw': raw,
            'recovered': recovered,
        }

    def _read_coin(self) -> dict | None:
        """读取棋局大厅鼬乐币，优先消费 DigitCounter 三元组。"""
        result = self.O_COIN.ocr(self.device.image)
        coin = None
        if isinstance(result, (tuple, list)) and len(result) == 3:
            current, remaining, total = result
            if (
                all(isinstance(value, int) for value in result)
                and current >= 0
                and remaining >= 0
                and total == 600
                and current + remaining == total
            ):
                coin = {
                    'current': current,
                    'remaining': remaining,
                    'total': total,
                    'raw': f'{current}/{total}',
                    'recovered': False,
                }
        else:
            # 兼容尚未重新生成资源、仍返回文本的旧版 OCR 配置。
            raw = self._normalize_ocr_text(result)
            coin = self._parse_coin_text(raw)

        if coin is None:
            logger.warning(f'Chess coin OCR invalid: [{result}]')
            return None
        if coin['recovered']:
            logger.debug(
                f'Chess coin OCR recovered: [{coin["raw"]}] -> '
                f'{coin["current"]}/{coin["total"]}'
            )
        else:
            logger.debug(
                f'Chess coin: {coin["current"]}/{coin["total"]}'
            )
        return coin

    def _coin_is_full(self) -> bool:
        """最多复查三帧，仅 600/600 才视为鼬乐币已满。"""
        for attempt in range(1, 4):
            coin = self._read_coin()
            if coin is not None:
                full = coin['current'] == coin['total'] == 600
                if full:
                    logger.info('Chess coin is full: 600/600')
                return full
            if attempt < 3:
                time.sleep(self.SCREENSHOT_INTERVAL)
                self.screenshot()
        return False

    def _can_afford_shop_shikigami(
        self,
        slot_index: int,
        known_price: int | None = None,
    ) -> bool:
        """判断购买能力；身份已确定时优先使用目录费用。"""
        if slot_index not in range(1, 6):
            logger.warning(f'Invalid Chess shop slot index: {slot_index}')
            return False

        gold = self._read_shop_gold()
        raw_price = ''
        price = known_price
        if price is None:
            price, raw_price = self._read_shop_slot_price(slot_index)
        if gold is None or price is None:
            logger.warning(
                'Skip Chess shop purchase because affordability OCR is '
                f'unavailable: slot={slot_index}, gold={gold}, '
                f'price_raw=[{raw_price}]'
            )
            return False

        affordable = gold >= price
        logger.debug(
            'Chess shop affordability: '
            f'slot={slot_index}, gold={gold}, price={price}, '
            f'affordable={affordable}'
        )
        return affordable

    def _read_shop_slot_price(self, slot_index: int) -> tuple[int | None, str]:
        """定位金币图标并读取其右侧费用数字。"""
        if slot_index not in range(1, 6):
            return None, ''
        price_rule = getattr(self, f'O_SHIKIGAMI_GOLD_{slot_index}')
        price_roi = tuple(price_rule.roi)
        matches = self.store_gold_rule.match_all_any(
            self.device.image,
            roi=list(price_roi),
            threshold=self.SHOP_GOLD_ICON_THRESHOLD,
            nms_threshold=0.3,
            frame_id=self.device.image_frame_id,
        )
        if not matches:
            logger.debug(
                'Chess shop price icon unavailable: '
                f'slot={slot_index}, roi={price_roi}'
            )
            return None, ''

        _, icon_x, _, icon_width, _ = max(
            matches,
            key=lambda item: item[0],
        )
        roi_x, roi_y, roi_width, roi_height = price_roi
        price_x = icon_x + icon_width
        price_right = roi_x + roi_width
        price_width = price_right - price_x
        if price_width <= 0:
            return None, ''

        digit_rule = RuleOcr(
            roi=(price_x, roi_y, price_width, roi_height),
            area=(price_x, roi_y, price_width, roi_height),
            mode='Digit',
            method='Default',
            keyword='',
            name=f'shikigami_gold_value_{slot_index}',
        )
        price = digit_rule.ocr(self.device.image)
        raw = str(price)
        if not isinstance(price, int):
            return None, raw
        if price not in range(1, 6):
            return None, raw
        return price, raw

    def _observe_shop_visibility(self) -> bool | None:
        """组合商店内容与按钮证据；单个刷新标志消失不等于已关闭。"""
        refresh_visible = self._shop_refresh_marker_visible()
        check_market = (
            self._read_chess_mode() == '战' and self.appear(self.I_CHECK_MARKET)
        )
        icon_visible = False
        # 刷新按钮会被战斗技能遮住，卡牌价格图标仍能证明商店展开。
        for index in range(1, 6):
            roi = getattr(self, f'O_SHIKIGAMI_GOLD_{index}').roi
            if self.store_gold_rule.match_all_any(
                self.device.image, roi=list(roi),
                threshold=self.SHOP_GOLD_ICON_THRESHOLD,
                nms_threshold=0.3, frame_id=self.device.image_frame_id,
            ):
                icon_visible = True
                break
        # I_MARKET（钱袋布纹）在展开/收起两态都常驻命中，只做末位
        # 证据；组件值缓存到 _last_shop_evidence 供暂停日志定位。
        pill_visible = self.appear(self.I_MARKET)
        self._last_shop_evidence = (
            refresh_visible, check_market, icon_visible, pill_visible,
        )
        if refresh_visible:
            return True
        if check_market:
            return True
        if icon_visible:
            return True
        if pill_visible:
            return False
        return None

    def _ensure_shop_visibility(
        self, opened: bool, allowed_modes: tuple[str, ...],
    ) -> bool:
        """同回目阶段两新帧确认；未确认的切换只派发一次。"""
        device = self.device
        self.screenshot()
        round_no = self._read_round_number()
        mode = self._read_chess_mode()
        for _ in range(3):
            if (round_no is not None
                    and mode in allowed_modes
                    and self.device is device):
                break
            # 回目/模式的 OCR 在回目切换或横幅遮挡时经常读空；入口
            # 瞬间失败会让部署/装备/清扫全部被一帧噪声否决，这里
            # 短路重读而不是弃权。
            time.sleep(0.8)
            self.screenshot()
            round_no = self._read_round_number()
            mode = self._read_chess_mode()
        generation = getattr(self.device, '_escape_generation', 0)
        if self.device is not device or round_no is None or mode not in allowed_modes:
            return False
        invitation_generation = getattr(self.device, '_accepted_invitation_generation', 0)
        key = (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
               round_no, mode, opened, generation, invitation_generation)
        timeout = self.SHOP_OPEN_TIMEOUT if opened else self.SHOP_CLOSE_TIMEOUT
        deadline = time.monotonic() + timeout
        observed_at = time.monotonic()
        remaining = self._read_remaining_time()
        input_deadline = (
            min(deadline, observed_at + max(0, remaining - 2))
            if remaining is not None else observed_at
        )
        work = (getattr(self, '_preparation_work_deadline', None)
                if mode == '备' else None)
        if (mode == '战'
                and getattr(self, '_battle_soul_equip_round', None) == round_no):
            work = getattr(self, '_battle_soul_equip_deadline', None)
        if work is not None:
            input_deadline = min(input_deadline, work)
        candidate = None
        consecutive = 0
        unknown = 0
        last_frame = None
        pending = getattr(self, '_shop_toggle_pending', None)
        if pending and pending['key'] != key:
            # 回目或状态已变化：旧 pending 作废，本轮由观察重新裁决。
            receipt = getattr(self.device, '_verified_click', None)
            if (receipt and receipt.get('name') == str(self.C_MARKET_TOGGLE)
                    and not receipt.get('changed')):
                self.device._verified_click = dict(receipt, changed=True)
            self._shop_toggle_pending = None
            pending = None
        attempted = bool(pending and pending['key'] == key)
        if attempted and pending.get('device', device) is not device:
            return False
        # An unknown toggle is never replayed. Its original confirmation
        # deadline may be observed; later calls get at most four fresh reads.
        observation_only = attempted
        if observation_only:
            stored_deadline = pending.get('confirmation_deadline')
            if stored_deadline and stored_deadline > time.monotonic():
                deadline = min(deadline, stored_deadline)
        observations = 0
        while time.monotonic() < deadline:
            if (self.device is not device or self._read_round_number() != round_no
                    or self._read_chess_mode() != mode
                    or getattr(getattr(self, 'chess_state', None), 'game_number', 0) != key[0]
                    or self.appear(self.I_SELECT_GRIGRI)
                    or getattr(self.device, '_escape_generation', 0) != generation
                    or getattr(self.device, '_accepted_invitation_generation', 0) != invitation_generation
                    or getattr(self.device, '_handling_invitation', False)):
                logger.debug('Pause Chess shop toggle: round, mode or recovery changed')
                return False
            if (mode == '备' and not observation_only
                    and not self._is_preparation_mode()):
                return False
            frame = self.device.image_frame_id
            visible = self._observe_shop_visibility()
            if frame != last_frame:
                observations += 1
                consecutive = consecutive + 1 if visible is candidate and visible is not None else 1
                unknown = unknown + 1 if visible is None else 0
                candidate = visible
                last_frame = frame
            if visible is not None and consecutive >= 2:
                if visible is opened:
                    if (self.device is not device
                            or getattr(getattr(self.device, 'image', None), 'shape', ()) != (720, 1280, 3)
                            or self._market_toggle_context(opened) != key
                            or getattr(self.device, 'image_frame_id', None) != frame
                            or getattr(self.device, '_handling_invitation', False)
                            or time.monotonic() >= deadline):
                        return False
                    self._shop_assumed_open = opened
                    # 目的状态有独立语义回执，按钮附近没有变化不再代表失败。
                    # 只释放商店按钮这一条回执，其他输入的保护保持原样。
                    receipt = getattr(self.device, '_verified_click', None)
                    if (pending and pending['key'] == key
                            and pending['receipt'] is receipt and receipt
                            and receipt['name'] == str(self.C_MARKET_TOGGLE)):
                        self.device._verified_click = dict(receipt, changed=True)
                        self.device.confirm_control_progress((self.C_MARKET_TOGGLE,))
                    self._shop_toggle_pending = None
                    # Settling a late receipt does not grant callers new work.
                    # Some cleanup callers act directly after this bool result.
                    remaining = self._read_remaining_time()
                    if ((work is not None and time.monotonic() >= work)
                            or remaining is None or remaining < 3):
                        logger.debug('Chess shop state confirmed; defer actions '
                                     'because the work window has ended')
                        return False
                    return True
                # A dispatched toggle that never reached the destination used to
                # poison the whole round: every later deploy / equip /
                # slot-free / hand-cleanup call saw "already attempted" and was
                # limited to observation, so the shop state stayed unconfirmed
                # and all of them aborted (measured: 142 skipped deployments
                # and 0 successful equips in one session).
                # Re-dispatch while two fresh frames still prove the SOURCE
                # state, bounded by SHOP_TOGGLE_DISPATCH_LIMIT and the input
                # deadline; the click fencing below still guards the input.
                if time.monotonic() < getattr(self, '_market_unchanged_cooldown', 0.0):
                    # 最近一次钱袋点击已确认局部两帧无变化（changed=False）。
                    # 冷却期内不再派发（用户诉求：商店已开就别再去点），
                    # 只 OBSERVE；到期后由观察自然恢复。只报一次，避免日志风暴。
                    if not getattr(self, '_market_unchanged_cooldown_logged', False):
                        self._market_unchanged_cooldown_logged = True
                        logger.info(
                            'Chess market toggle waived during unchanged-receipt '
                            f'cooldown: opened={opened}, r={round_no}, mode={mode}, '
                            f'evidence={self._last_shop_evidence}'
                        )
                    return False
                if (not attempted
                        or (pending is not None
                            and not pending.get('unknown_dispatch', False)
                            and time.monotonic() < pending.get('confirmation_deadline', input_deadline)
                            and pending.get('dispatches', 0)
                            < self.SHOP_TOGGLE_DISPATCH_LIMIT
                            and time.monotonic() < input_deadline)):
                    if time.monotonic() >= input_deadline:
                        return False
                    if opened and not self._is_purchase_allowed():
                        return False
                    attempted = True
                    totals = getattr(self, '_shop_toggle_attempt_totals', None)
                    if totals is None:
                        totals = self._shop_toggle_attempt_totals = {}
                    prior_pending = pending
                    pending = {
                        **(pending or {}),
                        'confirmation_deadline': (pending or {}).get('confirmation_deadline', deadline),
                        'key': key, 'receipt': (pending or {}).get('receipt'), 'device': device,
                        'dispatches': totals.get(key, 0) + 1}
                    totals[key] = pending['dispatches']
                    self._shop_toggle_pending = pending
                    self.device.click_record_remove(self.C_MARKET_TOGGLE)
                    prior_receipt = getattr(self.device, '_verified_click', None)
                    try:
                        dispatched = self._click_market_toggle_guarded(key, opened, input_deadline)
                    except ClickResponseUnchanged:
                        pending['unknown_dispatch'] = True
                        logger.warning('Pause Chess shop toggle: repeated market input fenced')
                        return False
                    except BaseException:
                        pending['unknown_dispatch'] = True
                        raise
                    receipt = getattr(self.device, '_verified_click', None)
                    if dispatched is False and receipt is prior_receipt:
                        # No input was sent. Do not fence later equipment calls
                        # as though an unknown toggle had actually happened.
                        self._shop_toggle_pending = prior_pending
                        return False
                    if receipt is not prior_receipt:
                        pending['receipt'] = receipt
                        if isinstance(receipt, dict) and receipt.get('changed') is False:
                            # 局部门窗无变化 = 这次点击没有生效。冷却期内
                            # （SHOP_TOGGLE_UNCHANGED_COOLDOWN）不再派发，
                            # 停止“已开还点”的可见无效连击。
                            self._market_unchanged_cooldown = (
                                time.monotonic() + self.SHOP_TOGGLE_UNCHANGED_COOLDOWN
                            )
                            self._market_unchanged_cooldown_logged = False
                            logger.info(
                                'Chess market toggle had no visual effect; '
                                f'cool down toggles for '
                                f'{self.SHOP_TOGGLE_UNCHANGED_COOLDOWN:.0f}s '
                                f'(opened={opened}, r={round_no}, mode={mode})'
                            )
                    # Only destination observation gets an independent window.
                    # It cannot extend input/work permission or send a retry.
                    observation_only = True
                    observations = 0
                    if (dispatched is True and pending['receipt'] is not None):
                        deadline = time.monotonic() + timeout
                        pending['confirmation_deadline'] = deadline
                    # click 内部截图不能代替本方法的两新帧目的状态确认。
                    candidate = None
                    consecutive = 0
                    last_frame = None
            if observation_only and observations >= 4:
                break
            time.sleep(self.SCREENSHOT_INTERVAL)
            self.screenshot()
        logger.warning(f'Pause Chess shop toggle: destination could not be confirmed; '
                       f'opened={opened}, observed={candidate}, frames={consecutive}, '
                       f'unknown={unknown}, '
                       f'input_sent={bool(pending and pending.get("receipt"))}, '
                       f'evidence={getattr(self, "_last_shop_evidence", None)}')
        return False

    def _ensure_shop_open(self) -> bool:
        return self._ensure_shop_visibility(True, ('备', '战'))

    def _ensure_battle_economy_shop_open(self) -> bool:
        return self._ensure_shop_visibility(True, ('战',))

    def _ensure_shop_closed(
        self,
        allowed_modes: tuple[str, ...] = ('备',),
    ) -> bool:
        return self._ensure_shop_visibility(False, allowed_modes)

    def _clear_economy_click_history(self) -> None:
        """豁免合法的经验/刷新循环，保留其他按钮的全局防重复点击保护。"""
        removed_experience = self.device.click_record_remove(self.I_EXPERIENCE)
        removed_refresh = self.device.click_record_remove(self.I_REFRESH)
        if removed_experience or removed_refresh:
            logger.debug(
                'Clear Chess economy click history before legal loop: '
                f'experience={removed_experience}, refresh={removed_refresh}'
            )

    def _match_shop_shikigami_avatar(
        self,
        click_rule: RuleClick,
        expected_name: str | None = None,
        rules: list[tuple[str, RuleImage]] | None = None,
    ) -> dict | None:
        """只在一个商店点击框内匹配 ``*_m`` 式神头像。"""
        best = None
        rules = self.shikigami_shop_rules if rules is None else rules
        for name, rule in rules:
            if expected_name is not None and name != expected_name:
                continue
            matches = rule.match_all_any(
                self.device.image,
                roi=list(click_rule.roi_back),
                threshold=rule.threshold,
                nms_threshold=0.3,
                frame_id=self.device.image_frame_id,
            )
            if not matches:
                continue
            score, x, y, width, height = max(matches, key=lambda item: item[0])
            if best is None or score > best['score']:
                best = {
                    'name': name,
                    'score': float(score),
                    'position': (x + width // 2, y + height // 2),
                }
        if best is not None:
            return best

        fallback = self._match_shop_shikigami_avatar_glow_fallback(
            click_rule,
            expected_name=expected_name,
            rules=rules,
        )
        if fallback is not None:
            logger.debug(
                'Chess shop avatar matched by glow fallback: '
                f'name={fallback["name"]}, score={fallback["score"]:.3f}, '
                f'threshold={self.SHOP_GLOW_TEMPLATE_THRESHOLD}'
            )
        return fallback

    def _recognize_shop_shikigami_by_name(
        self,
        slot_index: int,
        click_rule: RuleClick,
    ) -> dict | None:
        """以式神名字 OCR 作为商店身份识别的最高优先级。"""
        if slot_index not in range(1, 6):
            return None
        name_rule = getattr(self, f'O_SHIKIGAMI_NAME_{slot_index}')
        raw = self._normalize_ocr_text(name_rule.ocr(self.device.image))
        if not raw:
            return None

        entries = tuple(
            entry
            for entry in SHIKIGAMI_ENTRIES
            if entry.romaji not in NON_SHOP_SHIKIGAMI
        )
        exact = [
            entry
            for entry in entries
            if entry.chinese_name in raw
        ]
        if exact:
            entry = max(exact, key=lambda item: len(item.chinese_name))
            score = 1.0
        else:
            candidates = []
            for entry in entries:
                matched, similarity, _ = self._fuzzy_text_match(
                    entry.chinese_name,
                    raw,
                )
                if matched:
                    candidates.append((similarity, entry))
            if not candidates:
                logger.debug(
                    'Chess shop name OCR unavailable: '
                    f'slot={slot_index}, raw=[{raw}]'
                )
                return None
            score, entry = max(candidates, key=lambda item: item[0])

        x, y, width, height = click_rule.roi_back
        logger.debug(
            'Chess shop name identity: '
            f'slot={slot_index}, raw=[{raw}], score={score:.3f} '
            f'-> {entry.romaji}'
        )
        return {
            'name': entry.romaji,
            'score': float(score),
            'position': (x + width // 2, y + height // 2),
            'source': 'ocr_name',
            'price': entry.cost,
            'bonds': entry.bonds,
            'raw_name': raw,
        }

    def _recognize_shop_shikigami_by_ocr(
        self,
        slot_index: int,
        click_rule: RuleClick,
    ) -> dict | None:
        """羁绊优先；有歧义时读取费用，仍失败则由外层图片兜底。"""
        if slot_index not in range(1, 6):
            return None

        skill_rule = getattr(self, f'O_SHIKIGAMI_SKILL_{slot_index}')
        raw_skill = self._normalize_ocr_text(
            skill_rule.ocr(self.device.image)
        )
        skill_text = normalize_bond_ocr_text(raw_skill)
        if not skill_text:
            logger.debug(
                'Chess shop OCR identity unavailable: '
                f'slot={slot_index}, bonds=[{raw_skill}]'
            )
            return None

        observed_bonds = tuple(
            bond
            for bond in KNOWN_BONDS
            if bond in skill_text
        )
        observed_key = bond_key(observed_bonds)
        if not observed_key:
            logger.debug(
                'Chess shop bonds are unavailable; use image fallback: '
                f'slot={slot_index}, raw=[{raw_skill}]'
            )
            return None

        all_names = tuple(STORE_SHIKIGAMI_BY_SIGNATURE.values())
        candidates = [
            name
            for name in all_names
            if observed_key.issubset(
                bond_key(SHIKIGAMI_BY_ROMAJI[name].bonds)
            )
        ]

        price = None
        raw_price = ''
        source = 'ocr_bonds'
        if len(candidates) != 1:
            price, raw_price = self._read_shop_slot_price(slot_index)
            if price is None:
                logger.debug(
                    'Chess shop bond candidates need price but price OCR '
                    f'failed: slot={slot_index}, bonds={observed_bonds}, '
                    f'candidates={candidates}, price_raw=[{raw_price}]'
                )
                return None
            candidates = [
                name
                for name in candidates
                if SHIKIGAMI_BY_ROMAJI[name].cost == price
            ]
            source = 'ocr_bonds_price'

        if len(candidates) != 1:
            logger.debug(
                'Chess shop identity remains ambiguous; use image fallback: '
                f'slot={slot_index}, bonds={observed_bonds}, price={price}, '
                f'candidates={candidates}'
            )
            return None

        name = candidates[0]
        entry = SHIKIGAMI_BY_ROMAJI[name]
        x, y, width, height = click_rule.roi_back
        logger.debug(
            'Chess shop bond identity: '
            f'slot={slot_index}, bonds={observed_bonds}, '
            f'price={price}, source={source} -> {name}'
        )
        return {
            'name': name,
            'score': 1.0,
            'position': (x + width // 2, y + height // 2),
            'source': source,
            # 羁绊已唯一时直接采用目录费用，购买能力判断无需再次 OCR。
            'price': entry.cost,
            'bonds': entry.bonds,
            'raw_bonds': raw_skill,
        }

    def _recognize_shop_slot(
        self,
        slot_index: int,
        click_rule: RuleClick,
        expected_name: str | None = None,
        fallback_rules: list[tuple[str, RuleImage]] | None = None,
    ) -> dict | None:
        """商店统一识别入口：名字→羁绊及费用→图片兜底。"""
        if self._using_game_recommendations() and fallback_rules is None:
            fallback_rules = self.all_shikigami_shop_rules
        recognized = self._recognize_shop_shikigami_by_name(
            slot_index,
            click_rule,
        )
        if recognized is None:
            recognized = self._recognize_shop_shikigami_by_ocr(
                slot_index,
                click_rule,
            )
            if (self._using_game_recommendations() and recognized is not None
                    and recognized.get('source') == 'ocr_bonds_price'):
                # A live discount can share another unit's catalog cost.
                # Require independent name/avatar identity in this case.
                recognized = None
        if recognized is not None:
            if expected_name is None or recognized['name'] == expected_name:
                return recognized
            # 购买复检时若 OCR 突然识别成另一张卡，再用原目标头像复核
            # 一次，避免单帧 OCR 误识别造成“已经购买成功”的假结论。
            fallback = self._match_shop_shikigami_avatar(
                click_rule,
                expected_name=expected_name,
                rules=fallback_rules,
            )
            if fallback is not None:
                fallback['source'] = 'avatar_after_ocr_mismatch'
            return fallback

        fallback = self._match_shop_shikigami_avatar(
            click_rule,
            expected_name=expected_name,
            rules=fallback_rules,
        )
        if fallback is not None:
            fallback['source'] = 'avatar'
        return fallback

    @staticmethod
    def _template_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def _match_shop_shikigami_avatar_glow_fallback(
        self,
        click_rule: RuleClick,
        expected_name: str | None = None,
        rules: list[tuple[str, RuleImage]] | None = None,
    ) -> dict | None:
        """发光商店卡兜底：用灰度归一化匹配降低光效影响。"""
        x, y, width, height = click_rule.roi_back
        source = self.device.image[y:y + height, x:x + width]
        if source.size == 0:
            return None
        source_gray = self._template_gray(source)
        best = None
        rules = self.shikigami_shop_rules if rules is None else rules
        for name, rule in rules:
            if expected_name is not None and name != expected_name:
                continue
            template = rule.image
            if template is None or template.size == 0:
                continue
            if (
                template.shape[0] > source.shape[0]
                or template.shape[1] > source.shape[1]
            ):
                continue
            template_gray = self._template_gray(template)
            result = cv2.matchTemplate(
                source_gray,
                template_gray,
                cv2.TM_CCOEFF_NORMED,
            )
            _, score, _, location = cv2.minMaxLoc(result)
            if best is None or score > best['score']:
                best = {
                    'name': name,
                    'score': float(score),
                    'position': (
                        x + location[0] + template.shape[1] // 2,
                        y + location[1] + template.shape[0] // 2,
                    ),
                }
        if best is None:
            return None
        if best['score'] < self.SHOP_GLOW_TEMPLATE_THRESHOLD:
            logger.debug(
                'Chess shop glow fallback best candidate below threshold: '
                f'name={best["name"]}, score={best["score"]:.3f}, '
                f'threshold={self.SHOP_GLOW_TEMPLATE_THRESHOLD}'
            )
            return None
        return best

    def _shop_purchase_context(self) -> tuple:
        return (
            getattr(getattr(self, 'chess_state', None), 'game_number', 0),
            self._read_round_number(), self._read_chess_mode(),
            getattr(self.device, '_escape_generation', 0),
            getattr(self.device, '_accepted_invitation_generation', 0),
        )

    def _purchase_input_interrupt(self, origin_round: int | None) -> str | None:
        """点击后是否发生真实中断；None 表示可继续依据证据确认。

        商店购卡点击会让“等待其他阴阳师战斗结束”横幅与提示气泡
        短暂盖住回目与模式文字，此时回目/模式 OCR 读空属于遮蔽
        读空，不是上下文突变。若按突变处理，每次购买都在确认
        第一帧退出 outcome unknown，再被 pending 阻塞后续购买。
        只有“符咒面板可见”“明确读到鬼阶段”“有效的不同回目”
        “商店明示收起”才算真实中断，其余交给金币与卡牌证据兜底。
        """
        if self._experience_burst_unresolved():
            return 'experience batch unresolved'
        if self.appear(self.I_SELECT_GRIGRI):
            return 'grigri panel visible'
        mode = self._read_chess_mode()
        if mode == '鬼':
            return 'hyakki mode readable'
        round_no = self._read_round_number()
        if (
            origin_round is not None
            and round_no is not None
            and round_no != origin_round
        ):
            return f'round moved {origin_round} -> {round_no}'
        # 注意：不能用 appear(self.I_MARKET) 判断“商店明示收起”。
        # 实测 c_market.png 在商店展开时同样以 0.999 命中右下角钱袋
        # 位置（两态常驻），它不是收起态专属证据。
        return None

    def _shop_purchase_budget_key(self, slot_index: int, name: str) -> tuple:
        # A phase change or recovery must not replenish a failed source card's
        # budget. A new round gets a new bounded opportunity.
        return (
            getattr(getattr(self, 'chess_state', None), 'game_number', 0),
            self._read_round_number(), slot_index, name,
        )

    def _resolve_shop_purchase_pending(self) -> bool:
        """Only observe an earlier uncertain purchase; never send another input."""
        pending = getattr(self, '_shop_purchase_pending', None)
        if not pending:
            return True
        if pending.get('kind') == 'shop_batch':
            return settle_shop_batch(self, pending) is not None
        context = self._shop_purchase_context()
        if context[0] != pending['context'][0]:
            self._shop_purchase_pending = None
            return True
        if self.device is not pending['device']:
            return False
        device = self.device
        deadline = time.monotonic() + 8
        frames = {pending['frame']}
        previous = None
        consecutive = 0
        for _ in range(3):
            if time.monotonic() >= deadline:
                break
            self.screenshot()
            if (self.device is not device
                    or getattr(device, '_handling_invitation', False)):
                return False
            current_context = self._shop_purchase_context()
            if (
                current_context[0] != context[0]
                or current_context[3] != context[3]
                or current_context[4] != context[4]
            ):
                # 新对局/弹逃局/新邀请等硬变化：旧购买不再等待回执。
                self._shop_purchase_pending = None
                logger.info(
                    f'Chess pending purchase dropped by hard context '
                    f'change: {context} -> {current_context}'
                )
                return True
            reason = self._purchase_input_interrupt(pending['context'][1])
            if reason:
                logger.info(f'Chess pending purchase interrupted: {reason}')
                if reason.startswith('round moved'):
                    self._shop_purchase_pending = None
                    return True
                return False
            current_mode = self._read_chess_mode()
            if (
                current_mode is not None
                and context[2] is not None
                and current_mode != context[2]
            ):
                # 双方可读的阶段变化才算真实突变；遮蔽读空继续观察。
                self._shop_purchase_pending = None
                logger.info(
                    f'Chess pending purchase dropped by phase change '
                    f'{context[2]} -> {current_mode}'
                )
                return True
            frame = self.device.image_frame_id
            if frame in frames:
                continue
            frames.add(frame)
            target = self._recognize_shop_slot(
                pending['slot'], pending['rule'], expected_name=pending['name'],
            )
            gold = self._read_shop_gold()
            evidence = None
            if context == pending['context'] and gold is not None:
                if target is not None and gold == pending['gold']:
                    evidence = 'not_bought'
                elif target is None and gold <= pending['gold'] - pending['cost']:
                    evidence = 'bought'
            if target is None and evidence is None:
                current = self._recognize_shop_slot(pending['slot'], pending['rule'])
                if current is not None and current['name'] != pending['name']:
                    # A known replacement is no longer the source card. Do not
                    # claim purchase success when the round may have changed.
                    evidence = ('replaced', current['name'])
            if (self.device is not device
                    or getattr(device, 'image_frame_id', None) != frame
                    or time.monotonic() >= deadline):
                return False
            consecutive = consecutive + 1 if evidence is not None and evidence == previous else 1
            previous = evidence
            if evidence is not None and consecutive >= 2:
                if evidence == 'bought':
                    self._register_recommended_purchase(pending['name'])
                    record_purchases = getattr(self, '_chess_record_purchases', None)
                    if callable(record_purchases):
                        record_purchases([pending['name']])
                self._shop_purchase_pending = None
                if evidence != 'not_bought':
                    getattr(self, '_shop_purchase_attempts', {}).pop(pending['budget_key'], None)
                logger.info(f'Chess pending purchase resolved by two fresh frames: {evidence}')
                return True
            time.sleep(self.SCREENSHOT_INTERVAL)
        logger.warning('Pause Chess shop: prior purchase remains unconfirmed; do not buy or refresh')
        return False

    def _buy_shop_slot(
        self,
        slot_index: int,
        click_rule: RuleClick,
        matched_name: str,
    ) -> bool | None:
        """True 为购买回执；False 为未购买；None 为已派发但结果未知。"""
        if not self._resolve_shop_purchase_pending():
            return None
        should_buy = getattr(self, '_chess_should_buy_name', None)
        purchase_limit = getattr(self, '_chess_purchase_limit', None)
        limit = purchase_limit(matched_name) if callable(purchase_limit) else None
        if ((callable(should_buy) and not should_buy(matched_name))
                or (limit is not None and limit <= 0)):
            return False
        known_price = SHIKIGAMI_BY_ROMAJI[matched_name].cost
        deadline = time.monotonic() + self.SHOP_BUY_TIMEOUT
        origin_round = (
            self._read_round_number()
            or getattr(self, '_current_round_no', None)
        )
        if origin_round is None:
            logger.info('Chess purchase entry aborted: round unreadable')
            return None
        attempts = 0
        emergency_cleanup_done = False
        lineup_sale_done = False
        guard_rejections = 0

        while time.monotonic() < deadline:
            # 扫描与动作之间可能经过换店或动画；只使用当前新帧派发。
            self.screenshot()
            reason = self._purchase_input_interrupt(origin_round)
            if (
                reason
                or not self._is_purchase_allowed()
                or self.appear(self.I_SELECT_GRIGRI)
                or not self._shop_visible_for_purchase()
            ):
                if reason:
                    logger.info(
                        f'Chess purchase dispatch aborted: {reason}; '
                        f'attempts={attempts}'
                    )
                elif attempts == 0:
                    logger.debug(
                        'Chess purchase dispatch aborted: purchase not '
                        'allowed or shop not visible before first input'
                    )
                return None if attempts else False
            current_match = self._recognize_shop_slot(
                slot_index, click_rule, expected_name=matched_name,
            )
            if current_match is None:
                # 扫描目标过期不构成购买；上层重新观察，禁止记成功。
                return None if attempts else False
            if (self._using_game_recommendations()
                    and not self._recommended_badge_visible(slot_index)):
                return None if attempts else False
            if self._using_game_recommendations():
                observed_price, _ = self._read_shop_slot_price(slot_index)
                if (not isinstance(observed_price, int) or isinstance(observed_price, bool)
                        or not 1 <= observed_price <= 5):
                    return None if attempts else False
                known_price = observed_price
            gold_before = self._read_shop_gold()
            if gold_before is None:
                logger.info(
                    'Chess purchase dispatch aborted: gold unreadable; '
                    f'attempts={attempts}'
                )
                return None if attempts else False
            if gold_before < known_price:
                return False
            before_frame = self.device.image_frame_id
            budget_key = self._shop_purchase_budget_key(slot_index, matched_name)
            budget = getattr(self, '_shop_purchase_attempts', None)
            if budget is None:
                budget = self._shop_purchase_attempts = {}
            if budget.get(budget_key, 0) >= 2:
                logger.warning('Pause Chess purchase: source card exhausted two input attempts this round')
                return False
            attempts += 1
            logger.info(
                f'Buy Chess card: {self._shikigami_display_name(matched_name)} '
                f'(slot={slot_index}, attempt={attempts})'
            )
            record_chess_tactical(
                self, 'buy', slot=slot_index, name=matched_name,
                price=known_price, gold=gold_before, attempt=attempts,
            )
            # BaseTask.click 的 bool 不是派发结果，不以它判购买。
            self._shop_purchase_pending = {
                'context': self._shop_purchase_context(),
                'device': self.device,
                'slot': slot_index, 'rule': click_rule, 'name': matched_name,
                'gold': gold_before, 'cost': known_price, 'frame': before_frame,
                'budget_key': budget_key,
            }
            prior_budget_count = budget.get(budget_key, 0)
            budget[budget_key] = prior_budget_count + 1
            pending = self._shop_purchase_pending
            prior_action = getattr(self, 'last_action_result', None)
            owner = None
            if self._using_game_recommendations():
                owner = self._feature_owner()
                context = self._shop_purchase_context()
                rejected = False
                def guard(point):
                    nonlocal rejected
                    allowed = self._recommended_purchase_authorized(slot_index, click_rule,
                        matched_name, owner, context, gold_before, known_price)
                    rejected = allowed is not True
                    return allowed
                try:
                    self.click_result(click_rule, before_dispatch=guard)
                except TaskRecoveryFailed:
                    if not rejected:
                        raise  # A backend/recovery outcome is still unknown.
                    owned = (self._shop_purchase_pending is pending
                             and getattr(self, '_shop_purchase_attempts', None) is budget
                             and budget.get(budget_key) == prior_budget_count + 1)
                    if self._shop_purchase_pending is pending:
                        self._shop_purchase_pending = None
                    if (getattr(self, '_shop_purchase_attempts', None) is budget
                            and budget.get(budget_key) == prior_budget_count + 1):
                        if prior_budget_count:
                            budget[budget_key] = prior_budget_count
                        else:
                            budget.pop(budget_key, None)
                    logger.info('Chess recommended purchase rejected before input; '
                                f'slot={slot_index}, name={matched_name}; rescan on a new frame')
                    guard_rejections += 1
                    if (owned and self._feature_owner_valid(owner)
                            and guard_rejections < 3 and time.monotonic() < deadline):
                        attempts -= 1
                        continue
                    return False
            else:
                self.click(click_rule)
            action = getattr(self, 'last_action_result', None)
            if (action is not prior_action
                    and getattr(action, 'status', None) == ActionStatus.BLOCKED):
                owned = (self._shop_purchase_pending is pending
                         and getattr(self, '_shop_purchase_attempts', None) is budget
                         and budget.get(budget_key) == prior_budget_count + 1)
                if (getattr(self, '_shop_purchase_attempts', None) is budget
                        and budget.get(budget_key) == prior_budget_count + 1):
                    if prior_budget_count:
                        budget[budget_key] = prior_budget_count
                    else:
                        budget.pop(budget_key, None)
                if self._shop_purchase_pending is pending:
                    self._shop_purchase_pending = None
                guard_rejections += 1
                if (owner is not None and owned and self._feature_owner_valid(owner)
                        and guard_rejections < 3 and time.monotonic() < deadline):
                    attempts -= 1
                    continue
                return False
            confirmed_frames = set()
            missing_frames = 0
            present_frames = 0
            gold_changed_seen = False
            gold_after = None
            current_match = None
            for _ in range(3):
                time.sleep(self.SCREENSHOT_INTERVAL)
                self.screenshot()
                reason = self._purchase_input_interrupt(origin_round)
                if reason:
                    logger.info(
                        f'Chess purchase confirm interrupted: {reason}'
                    )
                    return None
                frame = self.device.image_frame_id
                if frame == before_frame or frame in confirmed_frames:
                    continue
                confirmed_frames.add(frame)
                gold_after = self._read_shop_gold()
                if gold_after is None:
                    logger.info(
                        'Chess purchase confirm unknown: gold unreadable'
                    )
                    return None
                gold_changed_seen = gold_changed_seen or gold_after != gold_before
                current_match = self._recognize_shop_slot(
                    slot_index, click_rule, expected_name=matched_name,
                )
                if current_match is None:
                    present_frames = 0
                    missing_frames += 1
                    if missing_frames >= 2:
                        if gold_after <= gold_before - known_price:
                            logger.debug(
                                'Chess purchase confirmed by two fresh frames '
                                f'and gold: {gold_before} -> {gold_after}'
                            )
                            record_chess_tactical(
                                self, 'buy_ok', slot=slot_index,
                                name=matched_name, price=known_price,
                                gold=gold_after,
                            )
                            self._shop_purchase_pending = None
                            budget.pop(budget_key, None)
                            record_purchases = getattr(self, '_chess_record_purchases', None)
                            if callable(record_purchases):
                                record_purchases([matched_name])
                            return True
                        # 收入可能抵消扣款；不确定时不卖牌或刷新。
                        logger.info(
                            'Chess purchase confirm unknown: card left slot '
                            f'but gold {gold_before} -> {gold_after} vs cost '
                            f'{known_price}'
                        )
                        return None
                else:
                    missing_frames = 0
                    present_frames += 1
                    if gold_changed_seen:
                        if gold_after <= gold_before - known_price:
                            # 金币扣款达卡价即可证明本槽已购买；roll 阶段
                            # 新换入的卡常有显示延迟，头像暂存不构成失败
                            # 证据，不应因此作废整轮购买/刷新。
                            logger.info(
                                'Chess purchase confirmed by gold payment; '
                                f'slot={slot_index}, '
                                f'gold {gold_before} -> {gold_after}'
                            )
                            self._shop_purchase_pending = None
                            budget.pop(budget_key, None)
                            record_purchases = getattr(self, '_chess_record_purchases', None)
                            if callable(record_purchases):
                                record_purchases([matched_name])
                            return True
                        logger.info(
                            'Chess purchase confirm unknown: target remains '
                            f'while gold {gold_before} -> {gold_after}'
                        )
                        return None
            if present_frames < 2 or current_match is None:
                logger.info(
                    'Chess purchase confirm unknown: inconclusive frames; '
                    f'present={present_frames}, match={bool(current_match)}'
                )
                return None
            # 两新帧目标仍在、金币未动，保留原有有界手牌腾位路径。
            self._shop_purchase_pending = None
            if emergency_cleanup_done and lineup_sale_done:
                return False
            sell_lineup = emergency_cleanup_done
            recovery = self._free_one_hand_slot_for_purchase(
                sell_lineup=sell_lineup,
            )
            if recovery is None:
                return False
            if sell_lineup:
                lineup_sale_done = True
            else:
                emergency_cleanup_done = True
        logger.warning(f'Chess purchase confirmation timed out: {matched_name}')
        return None if attempts else False

    def buy_lineup_shikigami_from_shop(self) -> list[str] | None:
        """先以费用＋羁绊记录商店目标，再按记录购买所有阵容式神。"""
        if not self._is_purchase_allowed():
            logger.debug('Stop Chess shop purchase: Hyakki mode detected')
            return None
        if not self._ensure_shop_open():
            return None
        if not self._resolve_shop_purchase_pending():
            return None

        source = begin_shop_batch(self)
        if source is None:
            return None
        logger.debug('Scan all Chess shop slots before purchasing')
        targets = []
        recognized_slots = {}

        for slot_index, click_rule in self._shop_slots():
            if not self._is_purchase_allowed():
                logger.debug('Stop Chess shop purchase: Hyakki mode detected')
                return None
            if self._using_game_recommendations() and (
                    getattr(self, '_recommended_applied_game', None)
                        != getattr(self.chess_state, 'game_number', 0)
                    or not self._recommended_badge_visible(slot_index)):
                recognized_slots[slot_index] = '无荐标志'
                continue
            matched = self._recognize_shop_slot(
                slot_index,
                click_rule,
            )
            if matched is None:
                recognized_slots[slot_index] = '未识别'
                logger.debug(
                    f'Chess shop slot {slot_index}: identity not recognized'
                )
                continue

            recognized_slots[slot_index] = self._shikigami_display_name(
                matched['name']
            )
            should_buy = getattr(self, '_chess_should_buy_name', None)
            if callable(should_buy) and not should_buy(matched['name']):
                continue

            if self._using_game_recommendations():
                if (getattr(self, '_recommended_applied_game', None)
                        != getattr(self.chess_state, 'game_number', 0)
                        or not self._recommended_badge_visible(slot_index)):
                    continue
            elif matched['name'] not in self.shikigami_deploy_positions:
                logger.debug(
                    f'Chess shop slot {slot_index}: recognized non-lineup '
                    f'card {matched["name"]}'
                )
                continue

            logger.debug(
                f'Chess shop slot {slot_index}: {matched["source"]} -> '
                f'{matched["name"]}, score={matched["score"]:.3f}'
            )
            observed_price = SHIKIGAMI_BY_ROMAJI[matched['name']].cost
            if self._using_game_recommendations():
                observed_price, _ = self._read_shop_slot_price(slot_index)
                if (not isinstance(observed_price, int) or isinstance(observed_price, bool)
                        or not 1 <= observed_price <= 5):
                    continue
            targets.append({
                'slot_index': slot_index,
                'click_rule': click_rule,
                'matched_name': matched['name'],
                'known_price': observed_price,
            })

        # 资源编号从右向左为 1→5；日志按玩家看到的左→右输出 5→1。
        logger.info(
            'Chess shop recognized (left->right): '
            + ' | '.join(
                recognized_slots.get(slot_index, '未识别')
                for slot_index in range(5, 0, -1)
            )
        )
        logger.debug(
            'Chess shop target scan complete: '
            f'{[(item["slot_index"], item["matched_name"]) for item in targets]}'
        )
        record_chess_shop_scan(self, recognized_slots, targets)
        # 羁绊深度优先：买卡顺序从商店槽位序改为阵容权重升序（权重
        # 越小越先买），让七角山凑套成员早于补位成员成交；同权重保持
        # 原槽位次序。此排序对所有阵容通用，读取各自权重表。
        strategy_shikigami = self.get_lineup_strategy()['shikigami']

        def _target_weight(target: dict) -> int:
            return int(
                strategy_shikigami.get(target['matched_name'], {}).get(
                    'deploy_weight', 99
                )
            )

        targets.sort(key=lambda t: (_target_weight(t), t['slot_index']))
        if len(targets) > 1:
            logger.info(
                'Chess shop buy order: ' + ' -> '.join(
                    f'{self._shikigami_display_name(t["matched_name"])}'
                    f'(w{_target_weight(t)})'
                    for t in targets
                )
            )
        return buy_shop_batch(self, source, targets)

    def purchase_lineup_cards_once(self) -> list[str] | None:
        """确保商店打开后扫描并购买，不负责关闭商店。"""
        if self._experience_burst_unresolved():
            return None
        return self.buy_lineup_shikigami_from_shop()

    def _reset_economy_state(self) -> None:
        self._experience_pending = None
        self._experience_burst_pending = None
        self._refresh_pending = None
        self._shop_purchase_pending = None
        self._shop_purchase_attempts = {}
        self._preparation_work_round = None
        self._preparation_work_deadline = None
        self._preparation_economy_deadline = None
        """重置单局可暂停的回目结束任务和商店状态。"""
        self._economy_pending = False
        self._economy_step_state = 'idle'
        self._economy_sequence_level = None
        self._economy_sequence_index = 0
        self._formation_pending = False
        # 备窗日志去重集合必须按局清空：第二局复用相同回目号时，若不
        # 清空，所有 prep entry 日志会被上一局的 (round,key) 戳吞掉
        # （18:37 局与 18:55 局实际发生过该遮挡）。
        self._prep_event_logged = set()
        self._economy_battle_mode = False
        self._battle_economy_round = None
        self._shop_assumed_open = False

    def _schedule_economy_cycle(self) -> None:
        """登记一次经济任务；已有未完成原子动作时保持其精确进度。"""
        if getattr(self, '_economy_pending', False):
            logger.debug(
                'Chess economy is already pending: '
                f'state={self._economy_step_state}'
            )
            return
        self._economy_pending = True
        self._economy_step_state = 'ready'
        logger.debug('Schedule Chess economy upgrade/refresh cycle')

    def _schedule_round_end_actions(self, round_no: int) -> None:
        """登记回目结束任务；第四回目起额外登记系统站位整理。"""
        if round_no > 3:
            if not getattr(self, '_formation_pending', False):
                logger.debug(
                    f'Schedule Chess formation recovery after round {round_no}'
                )
            self._formation_pending = True
        else:
            logger.debug(
                f'Chess round {round_no} uses alternate early layout; '
                'skip formation recovery scheduling'
            )
        self._schedule_economy_cycle()

    def _finish_economy_cycle(self, reason: str) -> None:
        self._economy_pending = False
        self._economy_step_state = 'idle'
        logger.debug(f'Chess economy cycle complete: {reason}')

    def _read_experience_counter(self) -> tuple[int, int] | None:
        rule = getattr(self, '_experience_counter_rule', None)
        if rule is None:
            rule = RuleOcr(roi=(55, 544, 80, 42), area=(55, 544, 80, 42),
                           mode='Single', method='Default', keyword='',
                           name='chess_experience_counter')
            self._experience_counter_rule = rule
        raw = str(self._chess_frame_ocr(rule))
        match = re.search(r'(\d{1,3})\s*[/／]\s*(\d{1,3})', raw)
        if match is None:
            return None
        current, total = map(int, match.groups())
        return (current, total) if 0 <= current <= total and total > 0 else None

    def _experience_input_deadline(self, observed_at):
        """A bounded input window, anchored to the actual timer source frame."""
        remaining = self._read_remaining_time()
        mode = self._read_chess_mode()
        if remaining is None or mode not in ('备', '战'):
            return observed_at
        deadline = min(time.monotonic() + 16, observed_at + max(0, remaining - 8))
        if mode == '备':
            for field in ('_preparation_work_deadline', '_preparation_economy_deadline'):
                work = getattr(self, field, None)
                if work is not None:
                    deadline = min(deadline, work)
        return deadline

    def _experience_context(self):
        return (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                self._read_round_number(), self._read_chess_mode(),
                getattr(self.device, '_escape_generation', 0),
                getattr(self.device, '_accepted_invitation_generation', 0))

    def _experience_no_payment_frames(self, pending) -> bool:
        """两次新帧证明阶数、金币未变且计数器读数一致（或同样读不出）。"""
        device = self.device
        if pending.get('device') is not device:
            return False
        matched = 0
        last_frame = getattr(device, 'image_frame_id', None)
        used = {last_frame}
        for _ in range(6):
            if time.monotonic() > pending.get('deadline', 0) + 8:
                return False
            self.screenshot()
            frame = self.device.image_frame_id
            if frame is None or frame in used or frame == last_frame:
                time.sleep(self.SCREENSHOT_INTERVAL)
                continue
            used.add(frame)
            last_frame = frame
            if (self.device is not device
                    or self._experience_context() != pending['key']
                    or self.appear(self.I_SELECT_GRIGRI)
                    or getattr(self.device, '_handling_invitation', False)):
                return False
            level = self._read_level()
            gold = self._read_shop_gold()
            counter = self._read_experience_counter()
            if ((level, gold) == (pending['level'], pending['gold'])
                    and (counter == pending['experience']
                         or (counter is None and pending['experience'] is None))):
                matched += 1
                if matched >= 2:
                    return True
            time.sleep(self.SCREENSHOT_INTERVAL)
        return False

    def _experience_other_payment_pending(self):
        """Do not mix experience charges with an unresolved shop payment."""
        if self._experience_burst_unresolved():
            return True
        purchase = getattr(self, '_shop_purchase_pending', None)
        if purchase:
            return True
        refresh = getattr(self, '_refresh_pending', None)
        if refresh:
            key = refresh.get('key')
            current = (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                       self._read_round_number())
            return not key or key[:2] == current
        return False

    def _dispatch_experience_guarded(self, pending, button):
        """Recovery/session checks first, then a fresh semantic hardware guard."""
        device = self.device
        rule = self.C_EXPERIENCE_CENTER
        name = str(rule)
        if (self._experience_other_payment_pending()
                or pending.get('device') is not device
                or time.monotonic() >= pending['deadline']
                or self.device.handle_control_check(name) is False):
            return False
        point = rule.coord()
        before_click(self.device, *point, name)
        previous = getattr(self.device, 'image_frame_id', None)
        self.screenshot()
        observed_at = time.monotonic()
        frame = getattr(self.device, 'image_frame_id', None)
        if (self.device is not device or frame is None or frame == previous
                or getattr(self.device.image, 'shape', ()) != (720, 1280, 3)
                or self._experience_context() != pending['key']
                or getattr(self.device, '_handling_invitation', False)
                or self.appear(self.I_SELECT_GRIGRI)
                or self._discover_choices() or self.appear(self.I_USE_SOUL)
                or not self.appear(button)
                or (pending['key'][2] == '备' and not self._is_preparation_mode())):
            return False
        remaining = self._read_remaining_time()
        if remaining is None or remaining < 8:
            return False
        state = (self._read_level(), self._read_shop_gold(), self._read_experience_counter())
        if (state != (pending['level'], pending['gold'], pending['experience'])
                or self._experience_context() != pending['key']
                or getattr(self.device, 'image_frame_id', None) != frame
                or time.monotonic() >= pending['deadline']
                or time.monotonic() > observed_at + remaining - 8):
            return False
        point = rule.coord()
        response_before = signature(self.device.image, *point)

        def owns_dispatch(position):
            if (self.device is not device or self._experience_other_payment_pending()
                    or time.monotonic() >= pending['deadline']):
                return False
            previous = getattr(device, 'image_frame_id', None)
            self.screenshot()
            observed_at = time.monotonic()
            frame = getattr(device, 'image_frame_id', None)
            if (self.device is not device or position != point
                    or frame is None or frame == previous
                    or getattr(getattr(device, 'image', None), 'shape', ()) != (720, 1280, 3)
                    or self._experience_context() != pending['key']
                    or getattr(device, '_handling_invitation', False)
                    or self.appear(self.I_SELECT_GRIGRI)
                    or self._discover_choices() or self.appear(self.I_USE_SOUL)
                    or not self.appear(button)
                    or (pending['key'][2] == '备' and not self._is_preparation_mode())):
                return False
            remaining = self._read_remaining_time()
            state = (self._read_level(), self._read_shop_gold(), self._read_experience_counter())
            return (remaining is not None and remaining >= 8
                    and state == (pending['level'], pending['gold'], pending['experience'])
                    and self._can_execute_economy_operation(state[0], state[1], 'experience')
                    and not self._experience_other_payment_pending()
                    and self.device is device and self._experience_context() == pending['key']
                    and getattr(device, 'image_frame_id', None) == frame
                    and time.monotonic() < pending['deadline']
                    and time.monotonic() <= observed_at + remaining - 8)

        guard_rejected = False

        def final_guard(position):
            nonlocal guard_rejected
            allowed = owns_dispatch(position)
            guard_rejected = allowed is not True
            return allowed

        pending['sent'] = True  # Unknown hardware exceptions cannot authorize replay.
        try:
            result = self.device.click(*point, control_check=False, control_name=name,
                                       before_dispatch=final_guard)
        except TaskRecoveryFailed:
            if guard_rejected:
                pending['sent'] = False
                return False  # A proven pre-input rejection may be retried later.
            raise
        if result is False:
            pending['sent'] = False
            return False
        after_click(self.device, *point, name, response_before)
        record_chess_tactical(
            self, 'level_up', button=str(button),
            level=pending.get('level'), gold=pending.get('gold'),
        )
        pending['receipt'] = getattr(self.device, '_verified_click', None)
        # This is a one-time destination budget, not permission to send again.
        # Keep it on pending so repeated observation calls cannot renew it.
        if pending['receipt'] is not None:
            pending['deadline'] = time.monotonic() + 8
            work = getattr(self, '_preparation_work_deadline', None)
            if pending['key'][2] == '备' and work is not None:
                pending['deadline'] = min(pending['deadline'], work)
        return True

    def _click_economy_button_and_confirm_gold(
        self, button: RuleImage, expected_cost: int, label: str,
        allow_hidden: bool,
    ) -> str:
        """新升级使用完整阶批次；旧单次支付只观察原回执。"""
        if not getattr(self, '_experience_pending', None):
            from tasks.Chess.runtime.experience_burst import run_experience_burst
            return run_experience_burst(self, button, expected_cost)
        if self._experience_other_payment_pending():
            return 'unknown'
        device = self.device
        self.screenshot()
        observed_at = time.monotonic()
        round_no = self._read_round_number()
        mode = self._read_chess_mode()
        generation = getattr(self.device, '_escape_generation', 0)
        gold_before = self._read_shop_gold()
        level_before = self._read_level()
        experience_before = self._read_experience_counter()
        key = self._experience_context()
        pending = getattr(self, '_experience_pending', None)
        continuing = bool(pending and pending.get('key') == key)
        if continuing and pending.get('device') is not device:
            return 'unknown'
        if (self.device is not device or round_no is None or mode not in ('备', '战')
                or (getattr(self, '_economy_battle_mode', False)
                    and mode != '战')
                or self.appear(self.I_SELECT_GRIGRI)
                or (mode == '备' and not self._is_preparation_mode())
                or not self.appear(button)):
            return 'no_progress'
        # Legacy single-click payments are observation-only after migration.
        # An unresolved old payment must not authorize inputs below the reserve.
        if not continuing:
            return 'unknown'
        if not pending.get('sent'):
            if self._experience_pending is pending:
                self._experience_pending = None
            return 'no_progress'
        gold_before = pending['gold']
        level_before = pending['level']
        experience_before = pending['experience']
        receipt = pending['receipt']
        if receipt is None or receipt['name'] != str(self.C_EXPERIENCE_CENTER):
            return 'unknown'
        last_frame = None
        confirmations = 0
        deadline = pending['deadline']
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            time.sleep(self.ACTION_SETTLE_INTERVAL)
            self.screenshot()
            if (self.device is not device or self._experience_context() != key
                    or self.appear(self.I_SELECT_GRIGRI)
                    or getattr(self.device, '_handling_invitation', False)
                    or (mode == '备' and not self._is_preparation_mode())):
                return 'unknown'
            frame = self.device.image_frame_id
            level_after = self._read_level()
            experience_after = self._read_experience_counter()
            gold_after = self._read_shop_gold()
            progressed = (
                level_after == level_before + 1
            ) or (
                level_after == level_before and experience_before is not None
                and experience_after is not None
                and experience_after[1] == experience_before[1]
                and experience_after[0] > experience_before[0]
            ) or (
                (experience_before is None or experience_after is None)
                and level_after == level_before
                and gold_after is not None and gold_after <= gold_before - expected_cost
            )
            if frame != last_frame:
                confirmations = confirmations + 1 if progressed else 0
                unchanged = (experience_before is not None
                             and experience_after == experience_before
                             and level_after == level_before and gold_after == gold_before)
                pending['unchanged_frames'] = pending['unchanged_frames'] + 1 if unchanged else 0
                last_frame = frame
            if confirmations >= 2:
                if (receipt is getattr(self.device, '_verified_click', None)
                        and receipt['name'] == str(self.C_EXPERIENCE_CENTER)):
                    self.device._verified_click = dict(receipt, changed=True)
                self.device.confirm_control_progress((self.C_EXPERIENCE_CENTER,))
                self._experience_pending = None
                logger.info(f'Chess upgrade confirmed: level={level_before}->{level_after}, '
                            f'experience={experience_before}->{experience_after}, '
                            f'gold={gold_before}->{gold_after}')
                return 'success'
        logger.warning(f'Pause Chess upgrade: single input outcome unconfirmed; '
                       f'confirmations={confirmations}, unchanged_frames={pending["unchanged_frames"]}, '
                       f'before={(level_before, experience_before, gold_before)}')
        return 'unknown'

    def _shop_slot_refresh_snapshot(self) -> dict[int, dict]:
        """保存五个商店槽位的身份和低分辨率图像，用于确认刷新。"""
        snapshot = {}
        image_height, image_width = self.device.image.shape[:2]
        for slot_index, click_rule in self._shop_slots():
            matched = self._recognize_shop_slot(
                slot_index,
                click_rule,
                fallback_rules=self.all_shikigami_shop_rules,
            )
            x, y, width, height = click_rule.roi_back
            x = max(0, int(x))
            y = max(0, int(y))
            width = min(int(width), image_width - x)
            height = min(int(height), image_height - y)
            crop = self.device.image[y:y + height, x:x + width]
            if crop.size:
                gray = self._template_gray(crop)
                signature = cv2.resize(
                    gray,
                    (32, 32),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                signature = None
            snapshot[slot_index] = {
                'name': None if matched is None else matched['name'],
                'image': signature,
            }
        return snapshot

    def _shop_refresh_changed_slots(
        self,
        before: dict[int, dict],
        after: dict[int, dict],
    ) -> tuple[list[int], dict[int, float]]:
        """比较对应槽位；身份可用时比较身份，否则以卡面图像差异兜底。"""
        changed = []
        image_differences = {}
        for slot_index in range(1, 6):
            previous = before[slot_index]
            current = after[slot_index]
            previous_name = previous['name']
            current_name = current['name']
            previous_image = previous['image']
            current_image = current['image']
            difference = 0.0
            if previous_image is not None and current_image is not None:
                difference = float(np.mean(cv2.absdiff(
                    previous_image,
                    current_image,
                )))
            image_differences[slot_index] = difference
            if previous_name is not None and current_name is not None:
                slot_changed = previous_name != current_name
            else:
                slot_changed = (
                    difference
                    >= self.SHOP_REFRESH_SLOT_IMAGE_DIFF_THRESHOLD
                )
            if slot_changed:
                changed.append(slot_index)
        return changed, image_differences

    def _click_shop_refresh_and_confirm_slots(self, allow_hidden: bool,
                                              existing_pending=None) -> str:
        """单次刷新，未知结果在同阶段仅观察，禁止连续花费。"""
        if self._experience_burst_unresolved():
            return 'no_progress'
        if getattr(self, '_shop_purchase_pending', None):
            return 'no_progress'
        device = self.device
        invitation = getattr(device, '_accepted_invitation_generation', 0)

        def observation_owned():
            return (self.device is device
                    and getattr(device, '_accepted_invitation_generation', 0) == invitation
                    and not getattr(device, '_handling_invitation', False)
                    and not getattr(device, '_await_recovery_frame', False)
                    and getattr(self, '_refresh_pending', None) is existing_pending)

        if existing_pending is not None and not observation_owned():
            return 'no_progress'
        self.screenshot()
        if existing_pending is not None and not observation_owned():
            return 'no_progress'
        round_no = self._read_round_number()
        mode = self._read_chess_mode()
        generation = getattr(self.device, '_escape_generation', 0)
        game = getattr(getattr(self, 'chess_state', None), 'game_number', 0)
        key = (game, round_no, mode, generation)
        if (round_no is None or not self._is_purchase_allowed()
                or self.appear(self.I_SELECT_GRIGRI) or not self.appear(self.I_REFRESH)):
            return 'no_progress'
        pending = getattr(self, '_refresh_pending', None)
        if existing_pending is not None and (
                not observation_owned() or pending is not existing_pending
                or pending.get('key') != key or pending.get('receipt') is None):
            return 'no_progress'  # Never fall through to a new refresh input.
        if (pending and pending['key'][:2] == key[:2]
                and pending['key'] != key):
            return 'no_progress'
        if pending and pending['key'] == key:
            before = pending['snapshot']
            receipt = pending['receipt']
        else:
            before = self._shop_slot_refresh_snapshot()
            # 槽位OCR期间可能经过阶段边界；花费前重新取新帧和余额。
            self.screenshot()
            gold = self._read_shop_gold()
            if (self._read_round_number() != round_no or self._read_chess_mode() != mode
                    or getattr(self.device, '_escape_generation', 0) != generation
                    or not self._is_purchase_allowed() or gold is None
                    or gold - self.SHOP_REFRESH_COST < (0 if
                        self._economy_reserve_for_level(self._read_level() or 0) == 0 else 50)
                    or self.appear(self.I_SELECT_GRIGRI) or not self.appear(self.I_REFRESH)):
                return 'no_progress'
            prior = getattr(self.device, '_verified_click', None)
            pending = {'key': key, 'snapshot': before, 'receipt': None}
            self._refresh_pending = pending
            self._clear_economy_click_history()
            record_chess_tactical(
                self, 'refresh', cost=self.SHOP_REFRESH_COST, gold=gold,
                slots=len(before) if isinstance(before, (list, dict)) else None,
                shop_names=[before[i]['name'] if isinstance(before.get(i), dict)
                            else None for i in range(1, 6)],
            )
            try:
                self.click(self.I_REFRESH)
            except ClickResponseUnchanged:
                return 'no_progress'
            receipt = getattr(self.device, '_verified_click', None)
            if receipt is None or receipt is prior or receipt['name'] != str(self.I_REFRESH):
                return 'no_progress'
            pending['receipt'] = receipt
        if receipt is None:
            return 'no_progress'
        frames = set()
        confirmations = 0
        deadline = time.monotonic() + 8
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            time.sleep(self.ACTION_SETTLE_INTERVAL)
            self.screenshot()
            if (existing_pending is not None and not observation_owned()):
                return 'no_progress'
            if (self._read_round_number() != round_no or self._read_chess_mode() != mode
                    or getattr(self.device, '_escape_generation', 0) != generation
                    or getattr(getattr(self, 'chess_state', None), 'game_number', 0) != game
                    or self.appear(self.I_SELECT_GRIGRI)
                    or (mode == '备' and not self._is_preparation_mode())):
                return 'no_progress'
            frame = self.device.image_frame_id
            if frame in frames:
                continue
            frames.add(frame)
            after = self._shop_slot_refresh_snapshot()
            changed, _ = self._shop_refresh_changed_slots(before, after)
            confirmations = confirmations + 1 if len(changed) >= self.SHOP_REFRESH_CHANGED_SLOT_MINIMUM else 0
            if confirmations >= 2:
                if existing_pending is not None and (not observation_owned()
                        or self._read_round_number() != round_no
                        or self._read_chess_mode() != mode
                        or getattr(device, '_escape_generation', 0) != generation
                        or getattr(getattr(self, 'chess_state', None), 'game_number', 0) != game):
                    return 'no_progress'
                if receipt is getattr(self.device, '_verified_click', None):
                    self.device._verified_click = dict(receipt, changed=True)
                self._refresh_pending = None
                # A confirmed refresh supplies a new inventory, including a
                # card of the same name returning to the same slot.
                budgets = getattr(self, '_shop_purchase_attempts', {})
                self._shop_purchase_attempts = {
                    key: attempts for key, attempts in budgets.items()
                    if key[:2] != (game, round_no)
                }
                return 'success'
        logger.warning('Pause Chess refresh: single input outcome unconfirmed')
        return 'no_progress'

    def _economy_sequence_for_level(self, level: int) -> tuple[str, ...]:
        # 升级期也可刷店：否则阵容卡只能依赖每回合的免费刷牌，
        # 商店长期是无阵容卡也无人刷新，金币大量空囤。
        return ('experience', 'refresh') if level < self._lineup_final_level() else ('refresh',)

    def _economy_reserve_for_level(self, level: int) -> int:
        # 用户要求保留 50 金本金；升级和刷新均不得使用本金。
        # 阵容卡购买另按实际卡价判断，不经过此储备限制。
        return 50

    def _reset_economy_sequence_if_level_changed(self, level: int) -> None:
        if self._economy_sequence_level == level:
            return
        logger.debug(
            'Reset Chess economy operation counter: '
            f'{self._economy_sequence_level} -> {level}'
        )
        self._economy_sequence_level = level
        self._economy_sequence_index = 0

    def _next_economy_operation(self, level: int) -> str:
        self._reset_economy_sequence_if_level_changed(level)
        sequence = self._economy_sequence_for_level(level)
        index = self._economy_sequence_index % len(sequence)
        operation = sequence[index]
        logger.debug(
            'Chess economy next operation: '
            f'level={level}, sequence={sequence}, index={index}, '
            f'operation={operation}'
        )
        return operation

    def _advance_economy_operation_counter(self, level: int) -> None:
        self._reset_economy_sequence_if_level_changed(level)
        sequence = self._economy_sequence_for_level(level)
        self._economy_sequence_index = (
            self._economy_sequence_index + 1
        ) % len(sequence)
        logger.debug(
            'Advance Chess economy operation counter: '
            f'level={level}, next_index={self._economy_sequence_index}'
        )

    def _can_execute_economy_operation(
        self,
        level: int,
        gold: int,
        operation: str,
    ) -> bool:
        reserve = self._economy_reserve_for_level(level)
        cost = (
            self.EXPERIENCE_COST
            if operation == 'experience'
            else self.SHOP_REFRESH_COST
        )
        if operation == 'experience':
            return (level < self._lineup_final_level()
                    and self._experience_level_up_affordable(gold))
        if level < self._lineup_final_level() and gold <= reserve:
            return False
        return gold >= reserve + cost

    def _experience_level_up_affordable(self, gold: int) -> bool:
        """仅用超过储备的金币，能否买完当前阶全部剩余经验。"""
        cost = self.EXPERIENCE_COST
        reserve = self._economy_reserve_for_level(0)
        if gold < reserve + cost or cost <= 0:
            return False
        counter = self._read_experience_counter()
        if counter is None:
            return False
        current, needed = counter
        remaining = needed - current
        if remaining <= 0:
            return False
        gain = getattr(self, 'EXPERIENCE_GAIN', self.EXPERIENCE_COST)
        if gain <= 0:
            return False
        clicks = (remaining + gain - 1) // gain
        affordable = clicks <= 32 and clicks * cost <= gold - reserve
        logger.debug(
            'Chess experience finish-the-level check: '
            f'remaining_exp={remaining}, clicks_needed={clicks}, '
            f'gold={gold}, reserve={reserve}, affordable={affordable}'
        )
        return affordable

    def _buy_lineup_on_budget_stop(self, battle_mode: bool) -> None:
        """预算不足退出经济循环前，补买一次商店里的阵容卡。

        升级/刷新受 50 金币储备线限制，但商店里出现的阵容式神不受
        储备线限制：金币只要够卡价就必须买，所以在循环因预算停止时
        仍做一次完整的开商店购买扫描。
        """
        pending_refresh = getattr(self, '_refresh_pending', None)
        refresh_key = (
            getattr(getattr(self, 'chess_state', None), 'game_number', 0),
            self._read_round_number(), self._read_chess_mode(),
            getattr(self.device, '_escape_generation', 0),
        )
        if pending_refresh and pending_refresh['key'][:2] == refresh_key[:2]:
            return  # 未确认的刷新只观察，不追加购买输入。
        shop_open = (
            self._ensure_battle_economy_shop_open()
            if battle_mode else self._ensure_shop_open()
        )
        if not shop_open:
            return
        # 先登记再购买：与刷新分支一致，未确认的购牌交给外层收尾处理。
        control = getattr(self, '_chess_control_takeover', None)
        if callable(control) and control('buy'):
            return  # 策略头在本步接管了动作（默认关闭）
        self._economy_purchase_attempted = True
        if self.purchase_lineup_cards_once() is None:
            logger.warning(
                'Pause Chess economy: lineup purchase after budget stop '
                'was not confirmed'
            )

    def _chess_control_takeover(self, planned_action: str) -> bool:
        """Let the trained policy head command this step (opt-in, fail-safe).

        The policy head predicts an action *family* from the board position
        (it has no card identity), so it can only substitute one family for
        another. ``planned_action`` is the family the automation is about to
        perform; the model may replace it with buy / deploy / equip_soul /
        bean at >=0.85 confidence, and with level_up only during the
        preparation window at >=0.85 confidence (enforced in
        tomoe_chess_control.decide). It may never command refresh.

        Returns True when the model took over and the caller must skip its
        own action. Any failure falls back to the automation. The whole
        decision -- features, model action, confidence, what the automation
        would have done -- is written to the trace for the experiment.
        """
        try:
            from module.tomoe_chess_control import take_over

            def do_buy():
                self._economy_purchase_attempted = True
                purchased = self.purchase_lineup_cards_once()
                if not purchased:
                    return False
                logger.info(
                    f'Chess control: model bought {purchased} instead of '
                    f'{planned_action}'
                )
                return True

            def do_deploy():
                deployed = self.deploy_shikigami_from_hand()
                if not deployed:
                    return False
                logger.info(
                    f'Chess control: model deployed {deployed} instead of '
                    f'{planned_action}'
                )
                return True

            def do_equip_soul():
                equipped = self.equip_souls_from_hand()
                if not equipped:
                    return False
                logger.info(
                    f'Chess control: model equipped souls {equipped} '
                    f'instead of {planned_action}'
                )
                return True

            def do_bean():
                # bean is the Hyakki-draft throw; _handle_hyakki_draft polls
                # once and returns True only when a bean input was dispatched.
                if not self._handle_hyakki_draft():
                    return False
                logger.info(
                    f'Chess control: model threw bean instead of '
                    f'{planned_action}'
                )
                return True

            def do_level_up():
                if not self._is_purchase_allowed():
                    return False
                level = self._read_level()
                gold = self._read_shop_gold()
                if level is None or gold is None:
                    return False
                if not self._can_execute_economy_operation(level, gold, 'experience'):
                    return False
                result = self._click_economy_button_and_confirm_gold(
                    self.I_EXPERIENCE, self.EXPERIENCE_COST,
                    'buy experience', allow_hidden=False)
                if result is not True and result != 'success':
                    return False
                logger.info(
                    f'Chess control: model levelled up instead of '
                    f'{planned_action}'
                )
                return True

            return take_over(self, planned_action, {
                'buy': do_buy,
                'deploy': do_deploy,
                'equip_soul': do_equip_soul,
                'bean': do_bean,
                'level_up': do_level_up,
            })
        except Exception as exc:  # a control bug must never break the game
            logger.warning(f'Chess control hook failed: {exc!r}')
            return False

    def _run_economy_atomic_batch(self, battle_mode: bool = False,
                                  priority_only: bool = False) -> str:
        self._economy_purchase_attempted = False
        """执行一个由计数器决定的升级/刷新原子动作。"""
        if not getattr(self, '_economy_pending', False):
            return 'complete'
        if not self._is_purchase_allowed():
            logger.debug('Pause Chess economy: Hyakki mode detected')
            return 'blocked'

        previous_battle_mode = getattr(self, '_economy_battle_mode', False)
        self._economy_battle_mode = battle_mode
        previous_batch_mode = getattr(self, '_experience_batch_mode', False)
        self._experience_batch_mode = priority_only
        try:
            # Old receipts precede affordability checks and can only observe.
            if (self._experience_burst_unresolved()
                    or getattr(self, '_experience_pending', None)):
                result = self._click_economy_button_and_confirm_gold(
                    self.I_EXPERIENCE, self.EXPERIENCE_COST,
                    'settle experience', allow_hidden=battle_mode)
                return 'pending' if result in ('success', 'reconciled_progress') else 'blocked'
            level = self._read_level()
            gold = self._read_shop_gold()
            if level is None or gold is None:
                logger.warning(
                    'Pause Chess economy: level or gold OCR unavailable'
                )
                return 'blocked'

            if priority_only:
                # Settle existing payments by observation before reading a new
                # upgrade state. Never create a refresh as part of this pass.
                if getattr(self, '_shop_purchase_pending', None):
                    if not self._resolve_shop_purchase_pending():
                        return 'blocked'
                    return 'pending'  # Re-read level/gold on a fresh outer frame.
                refresh = getattr(self, '_refresh_pending', None)
                if self._experience_other_payment_pending():
                    key = (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                           self._read_round_number(), self._read_chess_mode(),
                           getattr(self.device, '_escape_generation', 0))
                    if not refresh or refresh.get('key') != key or refresh.get('receipt') is None:
                        return 'blocked'
                    if self._click_shop_refresh_and_confirm_slots(
                            allow_hidden=battle_mode, existing_pending=refresh) != 'success':
                        return 'blocked'
                    return 'pending'
                # No refresh, purchase fallback or model substitution may run
                # until the caller has finished the high-priority work.
                if level >= self._lineup_final_level():
                    return 'complete'
                operation = 'experience'
                if not self._can_execute_economy_operation(level, gold, operation):
                    return 'complete'
            else:
                operation = self._next_economy_operation(level)
            if (operation != 'experience'
                    and level < self._lineup_final_level()
                    and gold >= self.EXPERIENCE_COST
                    and self._experience_level_up_affordable(gold)):
                # 储备以上的金币足以买完当前阶：轮换给刷新会打断升阶
                # 节奏，阶数=上阵名额是最直接的战力杠杆，先连点买满
                # 当前阶再回头刷新。
                operation = 'experience'
            if not self._can_execute_economy_operation(level, gold, operation):
                if priority_only:
                    return 'complete'
                # 预算不足不代表没有可买的阵容卡；退出前补一次购买扫描。
                self._buy_lineup_on_budget_stop(battle_mode)
                self._finish_economy_cycle(
                    f'budget limit reached, level={level}, gold={gold}, '
                    f'operation={operation}, '
                    f'reserve={self._economy_reserve_for_level(level)}, '
                    f'final_level={self._lineup_final_level()}'
                )
                return 'complete'

            # 策略头接管点（默认关闭）：模型可把这一步升人口/刷新改成买卡
            # 或上阵；它自己永远不下令升人口或刷新。接管成功则跳过本步。
            control = getattr(self, '_chess_control_takeover', None)
            if not priority_only and callable(control) and control(
                    'level_up' if operation == 'experience' else 'refresh'):
                return 'complete'

            if operation == 'experience':
                result = self._click_economy_button_and_confirm_gold(
                    self.I_EXPERIENCE,
                    self.EXPERIENCE_COST,
                    'buy experience',
                    allow_hidden=battle_mode,
                )
                if result == 'reconciled_progress':
                    return 'pending'  # Reobserve; this is not a paid receipt.
                if result != 'success':
                    return 'blocked'
                self._advance_economy_operation_counter(level)
            else:
                # 只有刷新动作要求商店打开；购买经验不改变商店状态。
                # 战经济续跑只允许在战阶段开关商店，进入下一回目备窗口
                # 时立即失败并让出状态机。
                pending_refresh = getattr(self, '_refresh_pending', None)
                refresh_key = (
                    getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                    self._read_round_number(), self._read_chess_mode(),
                    getattr(self.device, '_escape_generation', 0),
                )
                if (pending_refresh and pending_refresh['key'][:2] == refresh_key[:2]
                        and pending_refresh['key'] != refresh_key):
                    return 'blocked'
                shop_open = (
                    self._ensure_battle_economy_shop_open()
                    if battle_mode else self._ensure_shop_open()
                )
                if not shop_open:
                    return 'blocked'
                pending_refresh = getattr(self, '_refresh_pending', None)
                refresh_key = (
                    getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                    self._read_round_number(), self._read_chess_mode(),
                    getattr(self.device, '_escape_generation', 0),
                )
                if (pending_refresh and pending_refresh['key'][:2] == refresh_key[:2]
                        and pending_refresh['key'] != refresh_key):
                    return 'blocked'
                if not (pending_refresh and pending_refresh['key'] == refresh_key):
                    # Buy targets in the existing shop before paying to replace
                    # it. An uncertain earlier refresh is observation-only.
                    control = getattr(self, '_chess_control_takeover', None)
                    if not (callable(control) and control('buy')):
                        self._economy_purchase_attempted = True
                        if self.purchase_lineup_cards_once() is None:
                            return 'blocked'
                result = self._click_shop_refresh_and_confirm_slots(
                    allow_hidden=battle_mode,
                )
                if result == 'no_progress':
                    return 'blocked'
                logger.info('Refresh Chess shop completed')
                self._advance_economy_operation_counter(level)
                # 槽位变化确认时商店已完成换牌；仍额外等待稳定帧，
                # 再读取费用和羁绊，避免残余动画影响购买识别。
                time.sleep(self.ACTION_SETTLE_INTERVAL)
                self.screenshot()
                self._economy_purchase_attempted = True
                purchased = self.purchase_lineup_cards_once()
                if purchased is None:
                    logger.warning(
                        'Pause Chess economy after refresh: purchase not '
                        'confirmed'
                    )
                    return 'blocked'
            self._economy_step_state = 'ready'

            logger.debug(
                'Chess economy atomic batch finished: '
                f'operation={operation}, battle_mode={battle_mode}'
            )

            # 只判断是否还有下一批；真正执行留到外层重新截图、检查回目
            # 后，确保新回目的备阶段能够抢占长时间经济循环。
            level = self._read_level()
            gold = self._read_shop_gold()
            if level is None or gold is None:
                return 'pending'
            if priority_only:
                if (level < self._lineup_final_level()
                        and self._can_execute_economy_operation(level, gold, 'experience')):
                    return 'pending'
                return 'complete'
            next_operation = self._next_economy_operation(level)
            if (next_operation != 'experience'
                    and level < self._lineup_final_level()
                    and gold >= self.EXPERIENCE_COST
                    and self._experience_level_up_affordable(gold)):
                next_operation = 'experience'
            if self._can_execute_economy_operation(
                level,
                gold,
                next_operation,
            ):
                return 'pending'
            # 金币刚跌破储备线；先补买阵容卡再结束本周期。
            self._buy_lineup_on_budget_stop(battle_mode)
            self._finish_economy_cycle(
                f'budget limit reached after batch, level={level}, '
                f'gold={gold}, next_operation={next_operation}, '
                f'reserve={self._economy_reserve_for_level(level)}, '
                f'final_level={self._lineup_final_level()}'
            )
            return 'complete'
        finally:
            self._economy_battle_mode = previous_battle_mode
            self._experience_batch_mode = previous_batch_mode

    def _experience_burst_unresolved(self):
        pending = getattr(self, '_experience_burst_pending', None)
        return bool(pending and pending['key'][0] ==
                    getattr(getattr(self, 'chess_state', None), 'game_number', 0))
