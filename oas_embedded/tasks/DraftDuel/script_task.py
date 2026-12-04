"""协同对弈：每人初选五人，再从己方卡牌中安排三人上场。"""

import difflib
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import importlib

from module.exception import GamePageUnknownError, GameStuckError, TaskEnd, TaskRecoveryFailed
from module.atom.click import RuleClick
from module.device.escape_popup import battle_exit_confirm_point
from module.logger import logger
from module.ocr.common import BoxedResult
from module.tomoe_trace import (
    record_draft_lineup, record_draft_match_end, record_draft_match_start,
    record_draft_offers, record_draft_pick, record_draft_result,
    record_draft_resume,
)
from tasks.DraftDuel.assets import DraftDuelAssets
from tasks.DraftDuel.config import DraftMatchMode, DraftRole
from tasks.DraftDuel.field_drag import drag_to_field

# 常驻调度进程会缓存 strategy 模块；脚本文件被外部修改时全程重载，
# 否则策略迭代/OASX 覆盖文件后旧进程仍按旧行为选人。
_strategy_module = importlib.import_module('tasks.DraftDuel.strategy')
_strategy_mtime = os.path.getmtime(_strategy_module.__file__)
if _strategy_mtime != getattr(_strategy_module, '_STRATEGY_MTIME', 0):
    _strategy_module._STRATEGY_MTIME = _strategy_mtime
    importlib.reload(_strategy_module)
from tasks.DraftDuel.strategy import (CATALOG, choose_pick, is_fire_supplier, normalize_name,
                                       plan_lineup, plan_duel_lineup)
from tasks.DraftDuel.visual_cards import (locate_card, portrait_above_name, full_portrait_above_name,
                                         confirmed_draft_portrait, card_drag_start, face_above_name)
from tasks.GameUi.courtyard import courtyard_visible
from tasks.GameUi.game_ui import GameUi
from tasks.GameUi.page import page_town
from tasks.Component.GeneralBattle.assets import GeneralBattleAssets
from tasks.Duel.assets import DuelAssets


DUEL_SHARE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'duel_share')


class ScriptTask(GameUi, DraftDuelAssets):
    TEAM_SIZE = 5
    # 含这些字样的界面不属于协同对弈：金色横幅装饰会被 _victory_screen 误判。
    SHOP_PAGE_MARKS = ('周边屋', '寄售屋', '插画屋', '秘卷屋', '秘魂屋', '皮肤屋',
                       '斗货铺', '魂玉屋', '礼包屋', '自动刷新')
    _CROSS_SOURCE = cv2.imdecode(
        np.fromfile(str(Path(__file__).with_name('selected_cross.png')), np.uint8),
        cv2.IMREAD_COLOR)
    CROSS_TEMPLATE = ((_CROSS_SOURCE.min(axis=2) > 190) &
                      (_CROSS_SOURCE.max(axis=2) - _CROSS_SOURCE.min(axis=2) < 65)
                      ).astype(np.uint8) * 255
    CROSS_TEMPLATES = (CROSS_TEMPLATE, cv2.resize(CROSS_TEMPLATE, None, fx=0.9, fy=0.9,
                                                interpolation=cv2.INTER_NEAREST))
    @staticmethod
    def _duel_share_reset():
        """每局开始清空两个号的共享名单，避免读到上一局残留。"""
        try:
            for role in ('captain', 'member'):
                path = os.path.join(DUEL_SHARE_DIR, f'draft_share_{role}.json')
                if os.path.exists(path):
                    os.remove(path)
        except Exception as exc:
            logger.warning(f'DraftDuel share reset failed: {exc}')

    def _duel_share_write(self, names):
        """选完人、大厅查看阵容后，把本方 5 人名单写入共享文件。"""
        role = getattr(self, '_lobby_role', None)
        if role not in ('captain', 'member') or not names:
            return
        try:
            os.makedirs(DUEL_SHARE_DIR, exist_ok=True)
            payload = {'role': role, 'names': list(names), 'ts': time.time(), 'state': 'ready'}
            with open(os.path.join(DUEL_SHARE_DIR, f'draft_share_{role}.json'),
                      'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False)
            logger.info(f'DraftDuel share written ({role}): {list(names)}')
        except Exception as exc:
            logger.warning(f'DraftDuel share write failed: {exc}')

    def _duel_share_read_mate(self, timeout=6.0):
        """读取队友 5 人名单；队友尚未写入时轮询等待，超时返回 None。"""
        role = getattr(self, '_lobby_role', None)
        if role not in ('captain', 'member'):
            return None
        mate = 'member' if role == 'captain' else 'captain'
        path = os.path.join(DUEL_SHARE_DIR, f'draft_share_{mate}.json')
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if (data.get('state') == 'ready'
                        and isinstance(data.get('names'), list)
                        and len(data['names']) >= 3):
                    names = [normalize_name(raw) for raw in data['names']]
                    names = [name for name in names if name]
                    if len(names) >= 3:
                        logger.info(f'DraftDuel mate share read ({mate}): {names}')
                        return names
            except Exception:
                pass
            time.sleep(0.5)
        return None

    @staticmethod
    def _cross_mask(image):
        return ((image.min(axis=2) > 190) &
                (image.max(axis=2) - image.min(axis=2) < 65)).astype(np.uint8) * 255

    @staticmethod
    def _activity_open(now):
        return 10 <= now.hour < 23

    def _require_open_for_match(self):
        now = datetime.now()
        if self._activity_open(now):
            return
        target = now.replace(hour=10, minute=0, second=0, microsecond=0)
        if now >= target:
            target += timedelta(days=1)
        logger.info(f'DraftDuel closed; next attempt after {target}')
        self.set_next_run(task='DraftDuel', success=None, finish=False,
                          server=False, target=target)
        raise TaskEnd('协同对弈当前未开放')

    @classmethod
    def _selected_cross(cls, image):
        """返回整排卡牌中叉号的屏幕横坐标与匹配分数。"""
        roi = cls._cross_mask(image[500:550, 240:850])
        best = (0, 0.0)
        for template in cls.CROSS_TEMPLATES:
            _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(
                roi, template, cv2.TM_CCOEFF_NORMED))
            if score > best[1]:
                best = (240 + point[0] + template.shape[1] // 2, float(score))
        return best

    @classmethod
    def _selected_cards(cls, image):
        """检测卡面上的白色交叉标记；已灰化卡没有此标记。"""
        result = set()
        for index, x in enumerate((320, 435, 550, 665, 780)):
            roi = cls._cross_mask(image[502:547, x-26:x+26])
            score = max(float(cv2.matchTemplate(
                roi, template, cv2.TM_CCOEFF_NORMED).max())
                        for template in cls.CROSS_TEMPLATES)
            if score >= 0.6:
                result.add(index)
        return result

    def _draft_invite_panel_open(self):
        """邀请面板已弹出：任一好友分类标签 OCR 到文字即视为面板存在。"""
        for rule in (self.O_F_LIST_1, self.O_F_LIST_2, self.O_F_LIST_3, self.O_F_LIST_4):
            if str(rule.ocr(self.device.image) or '').strip():
                return True
        return False

    def _open_draft_invite_panel(self, timeout=8):
        """点击大厅右侧空队友位加号打开邀请面板。"""
        started = time.monotonic()
        clicked = False
        while time.monotonic() - started < timeout:
            self.device.stuck_record_clear()
            self.screenshot()
            if clicked:
                if self._draft_invite_panel_open():
                    return True
            elif self.appear(self.I_EMPTY_TEAMMATE):
                self.click(self.I_EMPTY_TEAMMATE, interval=0.5)
                clicked = True
        logger.warning('DraftDuel invite panel did not open')
        return False

    def _click_draft_friend_class(self, target):
        """在邀请面板上识别好友分类标签（好友/最近/寮友/跨区）并点击目标分类。"""
        for rule in (self.O_F_LIST_1, self.O_F_LIST_2, self.O_F_LIST_3, self.O_F_LIST_4):
            results = rule.detect_and_ocr(self.device.image)
            for item in results:
                text = str(item.ocr_text or '').replace(' ', '').replace('、', '').strip()
                if text == target:
                    x, y = item.box.mean(axis=0)
                    x += rule.roi[0]
                    y += rule.roi[1]
                    self.device.click(x=int(x), y=int(y), control_name=rule.name)
                    logger.info(f'DraftDuel switched friend class {target} at ({x:.0f},{y:.0f})')
                    return True
        return False

    def _select_draft_friend(self, name):
        """在好友列表左/右两列中精确识别指定好友并点击。"""
        for rule in (self.O_FRIEND_NAME_1, self.O_FRIEND_NAME_2):
            results = rule.detect_and_ocr(self.device.image)
            for item in results:
                text = str(item.ocr_text or '').replace(' ', '').replace('　', '').strip()
                # 宽松匹配：OCR 可能把列表项的服务器名/尾号合入同一行。
                if text == name or (name in text and len(name) >= 2):
                    x, y = item.box.mean(axis=0)
                    x += rule.roi[0]
                    y += rule.roi[1]
                    self.device.click(x=int(x), y=int(y), control_name=rule.name)
                    logger.info(f'DraftDuel selected friend {name} at ({x:.0f},{y:.0f})')
                    return True
        return False

    def _draft_invite_click(self, rule):
        """RuleClick 没有 match/appear，直接按坐标点击邀请面板底部的按钮。"""
        x, y = rule.coord()
        self.device.click(x=int(x), y=int(y), control_name=rule.name)
        logger.info(f'DraftDuel clicked {rule.name} at ({x:.0f},{y:.0f})')

    def _invite_cross_server_friends(self, friend_list):
        """组队大厅：点加号→按昵称选人→点邀请发送（借鉴 GeneralInvite 流程）。
        依次尝试 跨区/好友/最近/寮友 分类，找到任意一个包含目标好友的分类即发送。"""
        logger.hr('DraftDuel invite cross-server friends', 2)
        if not self._open_draft_invite_panel():
            return False
        time.sleep(0.5)
        for tab in ('好友', '跨区', '最近', '寮友'):
            self.screenshot()
            if not self._click_draft_friend_class(tab):
                continue
            time.sleep(1.0)
            for name in friend_list:
                found = False
                for attempt in range(3):
                    self.screenshot()
                    if self._select_draft_friend(name):
                        found = True
                        break
                if not found:
                    logger.warning(f'DraftDuel {name} not found in tab {tab}')
                    continue
                time.sleep(0.5)
                # 点“邀请”发送邀请（好友列表下方邀请按钮中心 ≈ (758,572)）
                self._draft_invite_click(self.I_INVITE_ENSURE)
                # 等邀请面板关闭回到大厅
                deadline = time.monotonic() + 6
                while time.monotonic() < deadline:
                    self.screenshot()
                    if not self._draft_invite_panel_open():
                        logger.info(f'DraftDuel invited {name} via tab {tab} successfully')
                        return True
                    time.sleep(0.3)
                return True
        logger.warning(f'DraftDuel none of {friend_list} found in any friend tab, cancel invite')
        self._draft_invite_click(self.I_INVITE_CANCEL)
        return False

    def _wait_draft_invite_and_accept(self, timeout):
        """队员端：等待队长发来的协同对弈邀请弹窗，点绿色√接受（≈132,255）。

        用 I_POPUP_ACCEPT_TICK 本地模板匹配（无 OCR 子进程依赖）：
        OCR worker 死亡时 ocr() 调用会永久挂起并触发卡死恢复退出房间。
        """
        deadline = time.monotonic() + timeout
        attempts = 0
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            if self.appear(self.I_POPUP_ACCEPT_TICK):
                attempts += 1
                self.device.click(x=132, y=255, control_name='draft_invite_accept')
                logger.info(f'DraftDuel member clicked green √ accept (attempt {attempts})')
                # 验证弹窗关闭（√ 模板消失）
                close_deadline = time.monotonic() + 6
                closed = False
                while time.monotonic() < close_deadline:
                    self.device.stuck_record_clear()
                    self.screenshot()
                    if not self.appear(self.I_POPUP_ACCEPT_TICK):
                        closed = True
                        break
                    time.sleep(0.5)
                if closed:
                    logger.info('DraftDuel member accepted invite, panel closed')
                    return True
                logger.warning('DraftDuel √ click did not close panel, retry')
            time.sleep(0.8)
        logger.warning('DraftDuel member invite accept timeout')
        return False

    def _courtyard_town_entries(self):
        entries = []
        costume_assets = getattr(self, '_costume_main_assets', None)
        for name in ('I_MAIN_GOTO_TOWN', 'I_MAIN_GOTO_TOWN_17',
                     'I_MAIN_GOTO_TOWN_18_A', 'I_MAIN_GOTO_TOWN_18_B',
                     'I_MAIN_GOTO_TOWN_18_C'):
            rule = getattr(self, name, None)
            if rule is None and costume_assets is not None:
                rule = getattr(costume_assets, name, None)
            if rule is not None and rule not in entries:
                entries.append(rule)
        return entries

    def _wait_town_draft_entry(self, timeout=4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            if self.appear(self.I_TOWN_GOTO_DRAFT_DUEL):
                return True
            time.sleep(0.4)
        return False

    def _goto_town_for_draft(self):
        """确保从任意页面安全回到町中，同时兼容主界面随机皮肤。

        旧实现假设起点必在庭院，停留在斗技等非庭院页面时会盲点 (1017,360)
        触发同按钮连点卡死。现在：
        - 已在町中（协同对弈入口可见）：直接返回；
        - 身处庭院：优先匹配默认/main17/main18 町中入口，避免随机皮肤错配；
        - 身处非庭院页面（如斗技、探索、商店等）或被弹窗遮挡：先走 GameUi 有界
          `goto_page(page_town)` 沿页面图退回町中；仅在确认身处庭院但模板仍
          失配时才退回固定坐标 (1017,360) 兜底。
        """
        self._require_open_for_match()
        self.screenshot()
        if self.appear(self.I_TOWN_GOTO_DRAFT_DUEL):
            return

        entries = self._courtyard_town_entries()

        def try_courtyard_entries():
            for rule in entries:
                if self.appear(rule):
                    rname = getattr(rule, 'name', None)
                    logger.info(f'DraftDuel main town entry matched: {rname if rname else "entrance"}')
                    self.click(rule, interval=0.6)
                    if self._wait_town_draft_entry(timeout=4.0):
                        return True
                    break
            return False

        if courtyard_visible(self) and try_courtyard_entries():
            return

        if hasattr(self.device, 'click_record_clear'):
            self.device.click_record_clear()
        try:
            self.goto_page(
                page_town,
                skip_first_screenshot=True,
                max_steps=24,
                total_timeout=75,
            )
        except (TaskRecoveryFailed, GamePageUnknownError) as exc:
            logger.warning(f'DraftDuel goto_page(page_town) failed, checking fallback: {exc}')

        self.screenshot()
        if self.appear(self.I_TOWN_GOTO_DRAFT_DUEL):
            return

        if not courtyard_visible(self) and '点击屏幕继续' in self._screen_text():
            logger.info('DraftDuel dismissing residual settlement screen before entering town')
            if hasattr(self.device, 'click_record_clear'):
                self.device.click_record_clear()
            self.click(self.C_RESULT_CONTINUE, interval=0.4)
            time.sleep(1.5)
            try:
                self.goto_page(
                    page_town,
                    skip_first_screenshot=False,
                    max_steps=16,
                    total_timeout=45,
                )
            except (TaskRecoveryFailed, GamePageUnknownError) as exc:
                logger.warning(f'DraftDuel goto_page(page_town) retry failed: {exc}')
            self.screenshot()
            if self.appear(self.I_TOWN_GOTO_DRAFT_DUEL):
                return

        if courtyard_visible(self):
            for attempt in range(2):
                self.screenshot()
                if self.appear(self.I_TOWN_GOTO_DRAFT_DUEL):
                    return
                if try_courtyard_entries():
                    return
                if not courtyard_visible(self):
                    break
                logger.warning('DraftDuel courtyard matched without town template, raw click (1017,360)')
                self.device.click(x=1017, y=360, control_name='draft_town_entry_raw')
                if self._wait_town_draft_entry(timeout=4.0):
                    return
                if attempt == 0:
                    time.sleep(0.5)

        raise GameStuckError('协同对弈无法进入庭院')

    def _wait_lobby_ready(self, timeout=12):
        """等待町中点击协同对弈后的切屏过渡完成，避免在淡入动画帧盲点开战。"""
        deadline = time.monotonic() + timeout
        started = time.monotonic()
        retried_town_click = False
        stable_lobby_frames = 0
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            if self._round_number() is not None:
                return 'round'
            if self.appear(self.I_POST_DRAFT_ROSTER):
                return 'post_draft'
            in_lobby = (
                self.appear(self.I_EMPTY_TEAMMATE)
                or self.appear(self.I_LOBBY_BATTLE)
                or self.appear(self.I_DRAFT_NOT_OPEN)
                or self.appear(self.I_CHECK_DRAFT_DUEL)
            )
            if in_lobby:
                stable_lobby_frames += 1
                if stable_lobby_frames >= 2:
                    return 'lobby'
                time.sleep(0.3)
                continue
            stable_lobby_frames = 0
            if (not retried_town_click
                    and time.monotonic() - started >= 3.5
                    and self.appear(self.I_TOWN_GOTO_DRAFT_DUEL)):
                retried_town_click = True
                logger.warning('DraftDuel still in town after entry click; retry town icon')
                self.click(self.I_TOWN_GOTO_DRAFT_DUEL, interval=0.6)
            time.sleep(0.35)
        return None

    def _enter_first_round(self, settings):
        self.screenshot()
        if (self.appear(self.I_EMPTY_TEAMMATE)
                or (self.appear(self.I_DRAFT_NOT_OPEN) and self.appear(self.I_LOBBY_BATTLE))):
            # 已经在自己的对弈房间（空位或未开战大厅可见）：直接走组队/开战分支，
            # 避免规规矩矩回庭院再进来（房间此时仍在，不需要重进）。
            logger.info('DraftDuel already in own lobby with empty teammate slot, skip navigation')
        else:
            self._goto_town_for_draft()
            self.screenshot()
            self.click(self.I_TOWN_GOTO_DRAFT_DUEL, interval=0.6)
            lobby_state = self._wait_lobby_ready()
            if lobby_state == 'round':
                return self._wait_round(1, settings.start_timeout_seconds)
            if lobby_state == 'post_draft':
                return None
            if lobby_state is None:
                raise GameStuckError('协同对弈未进入大厅')
        if settings.match_mode == DraftMatchMode.TEAM:
            if settings.role == DraftRole.CAPTAIN:
                names = [line.strip() for line in settings.invite_friend_list.split('\n') if line.strip()]
                if names:
                    self._invite_cross_server_friends(names)
                deadline = time.monotonic() + settings.teammate_timeout_seconds
                teammate_seen = 0
                while time.monotonic() < deadline:
                    self.device.stuck_record_clear()
                    self.screenshot()
                    if not self.appear(self.I_EMPTY_TEAMMATE):
                        teammate_seen += 1
                        if teammate_seen >= 3:
                            break
                    else:
                        teammate_seen = 0
                    time.sleep(0.8)
                else:
                    raise GameStuckError('协同对弈组队模式等待队友超时')
            else:
                # 队员：等待队长的邀请弹窗并点“邀”接受；不点“战”，由队长开战
                if not self._wait_draft_invite_and_accept(settings.teammate_timeout_seconds):
                    raise GameStuckError('协同对弈组队模式等待邀请超时')
                return self._wait_round(1, settings.start_timeout_seconds)
        self._require_open_for_match()
        logger.info(f'DraftDuel matchmaking mode: {settings.match_mode.value}')
        self.click(self.C_START, interval=0.5)
        lobby_idle_since = None
        start_retries = 0
        max_start_retries = 2

        def retry_start_if_lobby_idle():
            nonlocal lobby_idle_since, start_retries
            still_in_lobby = (
                self.appear(self.I_DRAFT_NOT_OPEN)
                and self.appear(self.I_LOBBY_BATTLE)
                and (settings.match_mode != DraftMatchMode.TEAM
                     or not self.appear(self.I_EMPTY_TEAMMATE))
            )
            if not still_in_lobby:
                lobby_idle_since = None
                return
            now = time.monotonic()
            if lobby_idle_since is None:
                lobby_idle_since = now
                return
            if now - lobby_idle_since < 10.0 or start_retries >= max_start_retries:
                return
            button = str(self.O_LOBBY_BUTTON.ocr(self.device.image) or '').strip()
            if button and '战' not in button:
                lobby_idle_since = now
                return
            self._require_open_for_match()
            start_retries += 1
            lobby_idle_since = now
            logger.warning(
                f'DraftDuel still in unstarted lobby; retry start click {start_retries}/{max_start_retries}'
            )
            self.click(self.C_START, interval=0.5)

        return self._wait_round(1, settings.start_timeout_seconds, on_idle=retry_start_if_lobby_idle)

    def _round_number(self):
        text = str(self.O_ROUND.ocr(self.device.image) or '')
        match = re.search(r'第\s*([1-5])\s*名\s*式神', text)
        return int(match.group(1)) if match else None

    def _wait_round(self, expected, timeout, on_idle=None):
        # 选人横幅只在我方回合出现。匹配动画与对方回合可能超过设置的
        # 30 秒，所以持续读取横幅；宽限期内不重启正在进行的对局。
        start = time.monotonic()
        expected = max(expected, getattr(self, '_verified_pick_round', 0))
        deadline = start + max(timeout + 60, 90)
        warned = False
        previous = None
        stable_frames = 0
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            number = self._round_number()
            if number is not None and number >= expected:
                stable_frames = stable_frames + 1 if number == previous else 1
                if stable_frames >= 2:
                    if number > expected:
                        logger.warning(f'DraftDuel missed pick {expected}; resume at pick {number}')
                    self._accept_pick_round(number)
                    return number
            else:
                stable_frames = 0
                if on_idle is not None:
                    on_idle()
            previous = number
            if not warned and time.monotonic() - start >= timeout:
                logger.warning(f'DraftDuel pick {expected} still pending after {timeout}s; keep OCR polling')
                warned = True
            time.sleep(0.25)
        raise GameStuckError(f'协同对弈等待第{expected}轮超时')

    def _accept_pick_round(self, number):
        """Only a verified new round clears that phase's button history."""
        previous = getattr(self, '_verified_pick_round', 0)
        if number <= previous:
            return
        self._verified_pick_round = number
        self.device.confirm_control_progress(self.C_SELECT)

    def _pick_and_wait(self, position, round_number, timeout):
        """A rejected action never becomes a selected member."""
        emitted = self.click(self.C_SELECT[position], interval=0.5)
        if emitted is False:
            logger.warning(f'DraftDuel pick {round_number} was blocked; keep team unconfirmed')
        if round_number == self.TEAM_SIZE:
            self._wait_final_pick_accepted(timeout)
            return emitted is not False, self.TEAM_SIZE + 1
        observed = self._wait_round(round_number + 1, timeout)
        return emitted is not False and observed == round_number + 1, observed

    def _offers(self):
        for attempt in range(4):
            raw = [str(rule.ocr(self.device.image) or '') for rule in self.O_NAMES]
            names = [normalize_name(value) for value in raw]
            logger.info(f'DraftDuel offers: raw={raw}, names={names}')
            if len([name for name in names if name]) >= 2:
                return names
            if attempt < 3:
                # OCR 抖动常见于描边/动效帧，换新帧重试，避免单轮抖动直接退出。
                self.screenshot()
                time.sleep(0.3)
        raise GameStuckError('协同对弈至少两张候选卡名称未能识别')

    def _wait_final_pick_accepted(self, timeout):
        deadline = time.monotonic() + timeout
        absent_since = None
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            if self._round_number() != self.TEAM_SIZE:
                absent_since = absent_since or time.monotonic()
                if time.monotonic() - absent_since >= 1.2:
                    return
            else:
                absent_since = None
            time.sleep(0.5)
        raise GameStuckError('协同对弈第五次选择后未离开选人界面')

    def _screen_results(self):
        image = self.device.image
        cached = getattr(self, '_screen_ocr_cache', None)
        if cached is not None and cached[0] is image:
            return cached[1]
        height, width = image.shape[:2]
        self.O_SCREEN.roi = [0, 0, width, height]
        results = self.O_SCREEN.detect_and_ocr(image, logDisplay=False)
        self._screen_ocr_cache = (image, results)
        return results

    def _screen_text(self):
        return ' '.join(item.ocr_text for item in self._screen_results())

    def _battle_ready(self):
        height, width = self.device.image.shape[:2]
        for item in self._screen_results():
            if item.ocr_text.strip() not in ('确定', '確定'):
                continue
            x, y = item.box.min(axis=0)
            right, bottom = item.box.max(axis=0)
            if x < width * 0.7 or y < height * 0.6:
                continue
            # 点击 OCR 检测文字中心偏左 35px：鼓形"确定"按钮上文字靠右,
            # 点文字中心会落在按钮右缘导致偶发点击失效(confirmation not observed)。
            cx = int(x + (right - x) / 2) - 35
            cy = int(y + (bottom - y) / 2)
            area = (cx - 25, cy - 25, 50, 50)
            self.C_BATTLE_CONFIRM = RuleClick(roi_front=area, roi_back=area, name='battle_confirm')
            return True
        return False

    def _click_auto_form(self):
        """OCR 定位「自动上阵」按钮（右下角、文字竖排两行），返回是否找到。"""
        for item in self._screen_results():
            ocr_text = item.ocr_text or ''
            if '自动' in ocr_text and '上阵' in ocr_text:
                x, y = item.box.min(axis=0)
                right, bottom = item.box.max(axis=0)
                cx = int((x + right) / 2)
                cy = int((y + bottom) / 2)
                self.C_AUTO_FORM = RuleClick(
                    roi_front=(cx - 25, cy - 25, 50, 50),
                    roi_back=(cx - 25, cy - 25, 50, 50),
                    name='auto_form')
                return True
        return False

    def _card_locations(self, names):
        bank = getattr(self, '_portrait_bank', {})
        locations = {name: locate_card(self.device.image, bank.get(name, [])) for name in names}
        found = {name: value for name, value in locations.items() if value is not None}
        # 不允许两个人名被匹配到同一张卡。
        for name, value in list(found.items()):
            if any(other != name and abs(value['point'][0] - match['point'][0]) < 45
                   for other, match in found.items()):
                locations[name] = None
        return locations

    def _detail_name_ocr_results(self, image, width, height):
        # 保留对测试直接在实例上打桩 `_screen_results` 的兼容。
        if '_screen_results' in self.__dict__:
            return self._screen_results()
        rule = getattr(self, 'O_DETAIL_NAMES', None)
        if rule is None:
            return self._screen_results()
        roi_x = int(width * 0.15)
        roi_y = int(height * 0.21)
        roi_w = max(1, int(width * 0.96) - roi_x)
        roi_h = max(1, int(height * 0.325) - roi_y)
        rule.roi = [roi_x, roi_y, roi_w, roi_h]
        offset = np.array([roi_x, roi_y], dtype=np.float32)
        shifted = []
        for item in rule.detect_and_ocr(image, logDisplay=False):
            box = np.asarray(item.box, dtype=np.float32) + offset
            shifted.append(BoxedResult(
                box, getattr(item, 'text_img', None), item.ocr_text, item.score))
        return shifted

    def _detail_name_boxes(self, drafted=()):
        height, width = self.device.image.shape[:2]
        found = []
        taken = set()
        for item in self._detail_name_ocr_results(self.device.image, width, height):
            name = normalize_name(item.ocr_text)
            x, y = item.box.mean(axis=0)
            if not name and drafted:
                # 描边字体常把名字读断，只出前三个字（“禅心云外镜”→“禅心云”）；
                # 前缀唯一命中本局已选名单即视为识别完成。
                core = re.sub(r'\d+$', '', str(item.ocr_text).strip())
                matches = [pick for pick in drafted
                           if len(core) >= 3 and pick.startswith(core)
                           and pick not in taken]
                if len(matches) == 1:
                    name = matches[0]
            # x 上限 0.95：第 5 张卡的名单文字最右到约 0.93，旧上限 0.92 会漏读。
            if name and width * 0.16 < x < width * 0.95 and height * 0.22 < y < height * 0.32:
                found.append((name, item))
                taken.add(name)
        found.sort(key=lambda value: value[1].box[:, 0].mean())
        return found

    def _post_draft_lobby_role(self):
        """用选秀完成的阵容标记定位大厅，胜场 OCR 不作为开战前提。"""
        if self.appear(self.I_DRAFT_NOT_OPEN):
            # “未开启”横幅：梯次不存在（队友退出已解散，或本就无局）。
            # 必须先于队长/finished 判定，否则解散后的 战 按钮会被当成
            # 现役局继续点，且左栏“六番胜…”规则文字可能被 OCR 成数字。
            return 'unopened'
        if not self.appear(self.I_POST_DRAFT_ROSTER):
            return None
        # NCC 模板在整体变暗时仍可命中；结算弹层下的大厅不能开战。
        x, y, width, height = self.I_POST_DRAFT_ROSTER.roi_front
        visible = self.device.image[y:y + height, x:x + width, :3]
        if visible.size == 0:
            return None
        brightness = np.percentile(visible.mean(axis=2), 90)
        reference = np.percentile(self.I_POST_DRAFT_ROSTER.image.mean(axis=2), 90)
        if brightness < reference * 0.8:
            return None
        score = str(self.O_LOBBY_SCORE.ocr(self.device.image) or '')
        wins = re.search(r'([0-6])\s*番\s*胜', score)
        if wins and int(wins.group(1)) >= 6:
            logger.info(f'DraftDuel ladder terminal score OCR: {score!r}')
            return 'finished'
        if self.appear(self.I_LOBBY_BATTLE):
            return 'captain'
        button = str(self.O_LOBBY_BUTTON.ocr(self.device.image) or '')
        return 'member' if '等待' in button else 'waiting'

    def _advance_post_draft_lobby(self, role):
        """队长稳定看到“战”才点击；队员等待，并允许队长身份变化。"""
        previous = getattr(self, '_lobby_role', None)
        if role != previous:
            self._lobby_role = role
            self._lobby_stable_frames = 1
            logger.info(f'DraftDuel post-draft lobby role: {role}')
        else:
            self._lobby_stable_frames += 1
        if role != 'captain' or self._lobby_stable_frames < 2:
            return
        now = time.monotonic()
        if now < getattr(self, '_lobby_start_retry_at', 0):
            return
        attempts = getattr(self, '_lobby_start_attempts', 0)
        if attempts >= 3:
            raise GameStuckError('协同对弈队长点击战后仍未进入战斗')
        self._require_open_for_match()
        self._lobby_start_retry_at = now + 5
        previous_timing = getattr(self.device, '_time_critical_clicks', False)
        self.device._time_critical_clicks = True
        try:
            clicked = self.click(self.I_LOBBY_BATTLE, interval=1.0)
        finally:
            self.device._time_critical_clicks = previous_timing
        if clicked is not False:
            self._lobby_start_attempts = attempts + 1
            self._lobby_start_pending = True
            logger.info('DraftDuel captain clicked 战; await battle preparation')

    def _resume_post_draft_match(self, settings):
        # 任务重启落在大厅/战斗/结算任意一张协同对弈画面时直接续跑本局，
        # 中途打架(动画进行中)也可能没有任何结算标记，多帧重试。
        # 金色结算/失败/番胜信号必须叠加活动字样校验：商城金色横幅会误判。
        for attempt in range(3):
            if (self._post_draft_lobby_role() is not None or self._battle_ready() or
                    self.appear(GeneralBattleAssets.I_BATTLE_INFO)):
                break
            self.screenshot()
            self.device.stuck_record_clear()
            text = self._screen_text()
            if ('协同对弈' in text or re.search(r'[0-6]\s*番\s*胜', text)) and (
                    self._victory_screen(self.device.image) or '失败' in text):
                break
            if attempt < 2:
                time.sleep(1.2)
        else:
            return False
        logger.info('DraftDuel resume existing post-draft match without starting a new draft')
        self._wait_battle_return(settings.battle_timeout_seconds, [])
        return True

    @staticmethod
    def _resolve_lineup_names(raw_names, drafted):
        clean_names = [re.sub(r'\d+$', '', raw) for raw in raw_names]
        names = [normalize_name(raw) for raw in clean_names]
        # 只依据本局已选名单补全 OCR，避免把近形字认成其他候选。
        for index, name in enumerate(names):
            if name and name not in drafted:
                matches = [candidate for candidate in drafted
                           if name in candidate and candidate not in names]
                if len(matches) == 1:
                    names[index] = matches[0]
            if names[index] is None and len(clean_names[index]) >= 3:
                choices = [candidate for candidate in drafted if candidate not in names]
                ranked = sorted(((difflib.SequenceMatcher(
                    None, clean_names[index], candidate).ratio(), candidate)
                    for candidate in choices), reverse=True)
                if (ranked and ranked[0][0] >= 0.7 and
                        (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.15)):
                    names[index] = ranked[0][1]
        missing = set(drafted) - set(name for name in names if name)
        if len(missing) == 1 and names.count(None) == 1:
            names[names.index(None)] = missing.pop()
        return names

    @staticmethod
    def _complete_missing_lineup_slot(names, drafted, name_boxes):
        """某张卡的名字完全没被 OCR 读出时，按固定列位把缺的入选补回去。

        阵容详情“我的”页五张卡列中心固定在 (325, 515, 710, 900, 1090)
        （与 O_LINEUP_NAMES 的 ROI 几何一致）。仅在“已选五人、恰好读出
        四人且都在选中名单、唯一空闲列位”这一单一缺槽场景插入，其余
        情况一律原样返回，交给外层重试或战斗准备阶段兜底。
        """
        if (not drafted or len(drafted) != 5
                or len(names) != 4 or len(name_boxes) != len(names)
                or any(name is None for name in names)
                or len(set(names)) != len(names)
                or set(names) - set(drafted)):
            return names
        missing = [pick for pick in drafted if pick not in names]
        if len(missing) != 1:
            return names
        columns = (325, 515, 710, 900, 1090)
        occupied = set()
        for _, item in name_boxes:
            x = float(item.box[:, 0].mean())
            column = min(range(len(columns)), key=lambda i: abs(columns[i] - x))
            if column in occupied or abs(columns[column] - x) > 80:
                return names
            occupied.add(column)
        if len(occupied) != len(names):
            return names
        index = next(i for i in range(len(drafted)) if i not in occupied)
        logger.info(f'DraftDuel lineup column {index + 1} missing from OCR; '
                    f'fill {missing[0]} by position')
        return names[:index] + [missing[0]] + names[index:]

    @staticmethod
    def _victory_screen(image):
        """“获得大胜”字样经过特效处理，OCR 不稳定，改看右上金色大字。"""
        area = cv2.cvtColor(image[20:255, 950:1240], cv2.COLOR_RGB2HSV)
        gold = ((area[:, :, 0] >= 8) & (area[:, :, 0] <= 38) &
                (area[:, :, 1] > 80) & (area[:, :, 2] > 120))
        return int(gold.sum()) >= 15000

    def _read_battle_lineup(self, drafted):
        """阵容详情依当前卡牌顺序列出五人；用初选名单核对 OCR。"""
        cached = getattr(self, '_match_lineup_detail', None)
        if cached is not None:
            return cached
        now = time.monotonic()
        if now < getattr(self, '_lineup_detail_retry_at', 0):
            return None
        attempts = getattr(self, '_lineup_detail_attempts', 0)
        if attempts >= 3:
            return None
        self._lineup_detail_attempts = attempts + 1
        self._lineup_detail_retry_at = now + 10
        # 详情核对每轮要连点 battle_detail_N / detail_mine / detail_close，
        # 而 click_record 是按点击次数计的固定窗口，不清掉上一轮残留，
        # 第 3 轮重试就会触发 "Too many click between 2 buttons"。
        # 这里按控件名把详情流程的点击从窗口里剔除；仍保留外层 3 次上限，
        # 失败后留给战斗准备阶段的兜底（见 _advance_post_draft_lobby 一带）。
        remove_click = getattr(self.device, 'click_record_remove', None)
        if callable(remove_click):
            for control in ('detail_mine', 'detail_close',
                            *('battle_detail_%d' % index for index in range(6))):
                remove_click(control)
        candidates = []
        for index, x in enumerate((115, 190, 265, 335, 405, 480)):
            roi = self.device.image[40:90, x-24:x+24]
            saturation = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)[:, :, 1].mean()
            candidates.append((saturation >= 120, -float(roi.std()), index))
        opened = False
        for _, _, index in sorted(candidates)[:2]:
            if self.click(self.C_DETAIL_CARDS[index], interval=0.15) is False:
                return None
            time.sleep(0.3)
            self.screenshot()
            if '阵容详情' in str(self.O_DETAIL_TITLE.ocr(self.device.image) or ''):
                opened = True
                break
        if not opened:
            logger.warning('DraftDuel lineup detail did not open')
            return None
        try:
            if self.click(self.C_MINE_TAB, interval=0.3) is False:
                return None
            time.sleep(0.4)
            previous_names = None
            stable = False
            for reading in range(3):
                self.screenshot()
                name_boxes = self._detail_name_boxes(drafted)
                raw_names = [item.ocr_text for _, item in name_boxes]
                # 以本局实际选中的名单为参照补全 OCR（子串改写/近音/唯一缺字）；
                # 整张卡漏读时再按列位由 _complete_missing_lineup_slot 补入。
                names = self._resolve_lineup_names(raw_names, tuple(drafted))
                names = self._complete_missing_lineup_slot(names, drafted, name_boxes)
                valid = len(names) == 5 and not any(name is None for name in names) and len(set(names)) == 5
                if valid and names == previous_names:
                    stable = True
                    break
                previous_names = names if valid else None
                if reading < 2:
                    time.sleep(0.25)
            if not stable:
                logger.warning(f'DraftDuel battle lineup OCR unstable: raw={raw_names}, names={names}; '
                               f'detail attempt {attempts + 1}/3')
                return None
            self._actual_drafted = list(names)
            bank = getattr(self, '_portrait_bank', {})
            for name, (_, item) in zip(names, name_boxes):
                portrait = portrait_above_name(self.device.image, item.box)
                if portrait.size:
                    # 详情是已核对的本局名单；替换之前选秀阶段的临时参照。
                    bank[name] = [portrait, full_portrait_above_name(self.device.image, item.box),
                                  face_above_name(self.device.image, item.box)]
            self._portrait_bank = bank
            if drafted and set(drafted) != set(names):
                logger.warning(f'DraftDuel actual lineup differs from pick preferences: {names}')
            speed_by_name = {}
            for index, name in enumerate(names):
                label = CATALOG[name].tier
                if '速' in label or '220' in label or '170' in label:
                    raw = str(self.O_LINEUP_SPEEDS[index].ocr(self.device.image) or '')
                    match = re.search(r'\d{2,3}', raw)
                    if match:
                        speed_by_name[name] = int(match.group())
            defense_by_name = {}
            for index, name in enumerate(names):
                if name == '云外镜':
                    raw = str(self.O_LINEUP_DEFENSES[index].ocr(self.device.image) or '')
                    match = re.search(r'\d{3,4}', raw)
                    if match:
                        defense_by_name[name] = int(match.group())
            logger.info(f'DraftDuel battle lineup: {names}, '
                        f'speed={speed_by_name}, defense={defense_by_name}')
            self._match_lineup_detail = (names, speed_by_name, defense_by_name)
            return self._match_lineup_detail
        finally:
            self.click(self.C_DETAIL_CLOSE, interval=0.2)

    @staticmethod
    def _card_saturation(image, index):
        x = (320, 435, 550, 665, 780)[index]
        hsv = cv2.cvtColor(image[548:620, x-35:x+35], cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 1].mean())

    @staticmethod
    def _spotlight_x(image, role='captain'):
        """寻找当前候选式神上方的蓝色聚光灯；灯位随上场轮次移动。
        返回灯位中心 (x, y)。队员(role=member)的战场格子在右上方,
        扩展搜索到右半(80-700, 避开敌方半场), 无蓝光时 fallback 到右上。"""
        if role == 'member':
            # 队员格子偏右上方: 搜索区 y 100-340, x 80-700(我方半场右缘, 敌方半场更靠右以 700 为界)
            area = image[100:340, 80:700].astype(np.float32)
            y0, x0 = 100, 80
            fallback = (600, 280)
        else:
            # 敌方半场也有蓝色特效；队长只在我方半场(左侧)寻找上场聚光灯。
            area = image[130:300, 80:590].astype(np.float32)
            y0, x0 = 130, 80
            fallback = (110, 320)
        blue = (area[:, :, 2] > 130) & (area[:, :, 2] > area[:, :, 0] * 1.15)
        columns = blue.sum(axis=0).astype(np.float32)
        if columns.max() <= 0:
            # 没有搜到蓝光聚光灯(队员半场可能无灯): 用右上方/原 fallback, 不要拖到左下角
            return fallback
        window = np.convolve(columns, np.ones(60, dtype=np.float32), mode='valid')
        x = int(x0 + np.argmax(window) + 30)
        rows = blue.sum(axis=1).astype(np.float32)
        y = int(y0 + int(np.argmax(rows)))
        return x, y

    def _select_battle_lineup(self, drafted):
        previous = getattr(self.device, '_time_critical_clicks', False)
        self.device._time_critical_clicks = True
        try:
            return self._select_battle_lineup_timed(drafted)
        finally:
            self.device._time_critical_clicks = previous

    def _wait_drag_selection(self, target, timeout=4):
        """松手后卡牌会重排；连续两帧确认同一画像和叉号才算成功。"""
        deadline = time.monotonic() + timeout
        stable = 0
        previous_x = None
        time.sleep(0.3)
        while time.monotonic() < deadline:
            self.screenshot()
            cross_x, cross_score = self._selected_cross(self.device.image)
            location = self._card_locations([target]).get(target)
            selected = (cross_score >= 0.6 and location is not None and
                        abs(cross_x - location['point'][0]) <= 45)
            if selected:
                x = location['point'][0]
                stable = stable + 1 if previous_x is not None and abs(x-previous_x) <= 15 else 1
                previous_x = x
                if stable >= 2:
                    return True
            else:
                stable, previous_x = 0, None
            time.sleep(0.2)
        return False

    def _wait_left_hand(self, target, timeout=2.5):
        """叉号证据缺失时的二次判定。

        共享手牌池里队友的选人动作会把手牌的叉号挪走，拖拽实际已成功时
        `_wait_drag_selection` 仍会返回 False。改为持续观察：连续两帧
        目标卡不在手牌区（离手上阵）→ 视为已放置。
        """
        deadline = time.monotonic() + timeout
        hits = 0
        time.sleep(0.4)
        while time.monotonic() < deadline:
            self.screenshot()
            location = self._card_locations([target]).get(target)
            if location is None or location.get('grey'):
                # 离手或变灰都代表该卡已被游戏应用到位。
                hits += 1
                if hits >= 2:
                    return True
            else:
                hits = 0
            time.sleep(0.25)
        return False

    def _select_battle_lineup_timed(self, drafted):
        # 自动上阵优先：检测到「自动上阵」按钮则直接点击（系统自动配置），
        # 等「确定」可点后确认，免手动拖动。第一场战斗结束后回到准备界面即有此按钮。
        # 同一上阵阶段只点一次，避免反复切换开关状态。
        if self._click_auto_form() and not getattr(self, '_auto_form_done', False):
            self._auto_form_done = True
            logger.info('DraftDuel auto-form detected; clicking 自动上阵')
            if self.click(self.C_AUTO_FORM, interval=0.3) is False:
                return
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                self.screenshot()
                if self._battle_ready():
                    if self.click(self.C_BATTLE_CONFIRM, interval=0.3) is False:
                        return
                    return
                time.sleep(0.5)
            logger.warning('DraftDuel auto-form clicked but confirm not ready')
            return
        detail = getattr(self, '_battle_detail', None) or getattr(self, '_match_lineup_detail', None)
        verified = getattr(self, '_verified_draft_names', [])
        if detail is None and len(verified) == 5:
            locations = self._card_locations(verified)
            if all(locations.values()):
                detail = (list(verified), {}, {})
                self._match_lineup_detail = detail
                logger.info(f'DraftDuel lineup verified by draft portraits: {verified}')
        # 对局内不再打开阵容详情面板（准备阶段倒计时短，且反复打开会触发
        # 点击防抖暂停 60s）；阵容信息只来自大厅阶段的缓存或本局选人名单。
        if detail is None:
            return
        names, speeds, defenses = detail
        locked = getattr(self, '_battle_locked', [])
        for turn in range(3):
            self.screenshot()
            if not self._battle_ready():
                return
            locations = self._card_locations(names)
            for name, match in locations.items():
                if match and match.get('grey') and name not in locked:
                    locked.append(name)
                    self._battle_locked = locked
                    logger.info(f'DraftDuel already fielded card recognized: {name}')
            available = [name for name in names if name in locked or
                         (locations.get(name) and not locations[name].get('grey'))]
            if not available:
                logger.warning(f'DraftDuel not enough active cards: {available}')
                return
            fire_locked = [name for name in locked if is_fire_supplier(name)]
            # 总共 2 火机即可（两个号合计）；本方允许上 2 只，超过 2 只才过滤。
            if len(fire_locked) >= 2:
                available = [name for name in available
                             if name in locked or not is_fire_supplier(name)]
            preferred = getattr(self, '_battle_plan', None)
            if preferred is not None and sum(is_fire_supplier(name)
                    for name in set(locked) | set(preferred)) > 2:
                logger.info('DraftDuel discard lineup with too many fire suppliers')
                preferred = None
                self._battle_plan = None
            if preferred is None:
                try:
                    mate_names = getattr(self, '_battle_mate_names', None)
                    if mate_names and len(mate_names) >= 3:
                        try:
                            own_pick, mate_pick = plan_duel_lineup(
                                available, mate_names, locked=locked,
                                team_size=min(3, len(available)))
                            preferred = own_pick
                            logger.info('DraftDuel joint lineup (2火+2输出+1保护+1控制/增伤): '
                                        f'own={own_pick} mate={mate_pick}')
                        except ValueError as exc:
                            logger.warning(f'DraftDuel joint planning failed, fallback single: {exc}')
                            preferred = plan_lineup(available, team_size=min(3, len(available)), locked=locked,
                                                    speeds=speeds, defenses=defenses, max_fire=1)
                    else:
                        preferred = plan_lineup(available, team_size=min(3, len(available)), locked=locked,
                                                speeds=speeds, defenses=defenses, max_fire=1)
                except ValueError as exc:
                    logger.warning(f'DraftDuel lineup planning failed: {exc}')
                    return
                self._battle_plan = preferred
            if len(locked) >= len(preferred):
                return
            targets = [name for name in preferred if name not in locked]
            target = targets[0]
            location = locations.get(target)
            if location is None:
                logger.warning(f'DraftDuel target portrait not confidently found: {target}')
                return
            if getattr(self, '_battle_drag_failures', {}).get(target, 0) >= 2:
                return
            source = card_drag_start(self.device.image, location)
            if len(fire_locked) >= 1 and is_fire_supplier(target) and target not in locked:
                logger.info(f'DraftDuel skip extra fire supplier: {target}; already={fire_locked}')
                self._battle_plan = None
                return
            # 默认高亮只代表候选被选中，不能替代上阵拖动。
            before = self.device.image.copy()
            before_x, _ = self._selected_cross(before)
            spotlight = self._spotlight_x(before,
                role=getattr(self, '_lobby_role', None) or 'captain')
            spotlight_x, spotlight_y = spotlight
            logger.info(f'DraftDuel drag target {target}: start={source}, '
                        f'portrait={location["point"]}, score={location["score"]:.3f}, '
                        f'spotlight={spotlight}')
            if drag_to_field(self.device,
                p1=source,
                p2=(spotlight_x, spotlight_y)) is False:
                return
            cross_confirmed = self._wait_drag_selection(target)
            cross_x, cross_score = self._selected_cross(self.device.image)
            portrait_change = float(np.abs(
                before[35:95, 85:510].astype(np.int16) -
                self.device.image[35:95, 85:510].astype(np.int16)).mean())
            if not cross_confirmed:
                # 叉号会因队友同时操作而跳走（共享手牌池），离手即上阵成功；
                # 连续两帧目标卡不在手牌区就按成功处理，继续确认流程。
                if self._wait_left_hand(target):
                    logger.info(f'DraftDuel drag confirmed via card-left-hand: {target}')
                    cross_confirmed = True
            if not cross_confirmed:
                failures = getattr(self, '_battle_drag_failures', {})
                failures[target] = failures.get(target, 0) + 1
                self._battle_drag_failures = failures
                logger.warning(
                    f'DraftDuel drag not confirmed; do not click confirm: {target}; '
                    f'spotlight={spotlight_x}, cross={before_x}->{cross_x} '
                    f'({cross_score:.2f}), portrait_change={portrait_change:.1f}')
                return
            logger.info(f'DraftDuel field {len(locked) + 1}/3: {target}, '
                        f'planned={preferred}')
            if len(fire_locked) >= 1 and is_fire_supplier(target) and target not in locked:
                logger.info(f'DraftDuel do not confirm extra fire supplier: {target}')
                self._battle_plan = None
                return
            if not self._battle_ready():
                return
            if self.click(self.C_BATTLE_CONFIRM, interval=0.3) is False:
                return
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                self.screenshot()
                advanced = not self._battle_ready()
                if not advanced:
                    current_location = self._card_locations([target]).get(target)
                    current_x, current_score = self._selected_cross(self.device.image)
                    advanced = (current_location is not None and current_score >= 0.6
                                and abs(current_x-current_location['point'][0]) > 45)
                    if not advanced and current_location is not None and \
                            current_location.get('grey'):
                        # 上阵已被游戏应用：手牌卡变灰（引擎处理有延迟，确认
                        # 按钮可能被吞一次）。灰卡即成功，别空等 8 秒再重拖。
                        logger.info(f'DraftDuel confirm evidenced by greyed card: {target}')
                        advanced = True
                if advanced:
                    locked.append(target)
                    self._battle_locked = locked
                    self.device.confirm_control_progress(
                        [self.C_BATTLE_CONFIRM, 'draft_battle_field'])
                    break
                time.sleep(0.3)
            else:
                logger.warning(f'DraftDuel confirmation not observed: {target}')
                return

    def _confirm_battle_exit_dialog(self):
        """局内按 BACK 可能弹出“确认退出战斗吗？”；出现时点“确定”。

        弹窗未出现则返回 False，调用方按原流程继续。
        """
        point = battle_exit_confirm_point(self.device.image)
        if point is None:
            return False
        logger.info('DraftDuel exit-battle confirm dialog detected; click confirm')
        self.device.click(*point, control_name='DRAFT_DUEL_EXIT_BATTLE_CONFIRM')
        time.sleep(0.5)
        return True

    def _wait_battle_return(self, timeout, drafted):
        previous = getattr(self.device, '_time_critical_clicks', False)
        self.device._time_critical_clicks = False
        try:
            return self._wait_battle_return_impl(timeout, drafted)
        finally:
            self.device._time_critical_clicks = previous

    def _wait_battle_return_impl(self, timeout, drafted):
        deadline = time.monotonic() + timeout
        preparation_missing_since = None
        last_preparation_attempt = 0
        terminal_seen = 0
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            # 上一步可能按 BACK 关结算；若弹出“确认退出战斗吗？”先点确定，
            # 未出现则继续原有识别流程。
            if self._confirm_battle_exit_dialog():
                continue
            role = self._post_draft_lobby_role()
            if role is not None:
                self._settle_repeats = 0
                if role in ('finished', 'unopened'):
                    terminal_seen += 1
                    if terminal_seen == 1:
                        reason = 'ladder条件OCR' if role == 'finished' else \
                            '房间未开启(队友退出或本期已无进行中的对局)'
                        logger.info(f'DraftDuel post-draft lobby terminal reason: {reason}; '
                                    f'seen {terminal_seen}/2')
                    if terminal_seen >= 2:
                        return
                else:
                    terminal_seen = 0
                    self._advance_post_draft_lobby(role)
                time.sleep(0.5)
                continue
            # 跨页面后重新累计稳定帧，防止前一页的队长判断被复用。
            self._lobby_role = None
            self._lobby_stable_frames = 0
            text = self._screen_text()
            if '登录游戏中心' in text or '签到赚积分' in text:
                # 登录游戏中心推广弹窗：模态弹窗按返回键即关闭；
                # 不点“退出游戏/查看更多”，避免退游或开外部页面。
                logger.info('DraftDuel closing login-game-center popup via BACK')
                self.device.press_escape()
                time.sleep(1.0)
                continue
            if '队友已离开战斗' in text and '放弃本场战斗' in text:
                logger.info('DraftDuel teammate left; confirming this battle ends')
                self.click(self.C_TEAMMATE_LEAVE_CONFIRM, interval=0.5)
                continue
            if self.appear(DuelAssets.I_D_WIN_SHARE):
                # 含「分享」的连胜 MVP 结算页需点击非分享空白处关闭，BACK 无效（即使艺术字未被 OCR 读出）。
                logger.info('DraftDuel MVP share settlement detected; clicking bottom dismiss')
                self.device.click_record_clear()
                self.click(self.C_SETTLEMENT_DISMISS, interval=0.5)
                continue
            if '拔得头筹' in text and '点击屏幕继续' not in text:
                if '分享' in text:
                    # 含「分享」的连胜 MVP 结算页需点击非分享空白处关闭，BACK 无效。
                    logger.info('DraftDuel MVP share settlement detected; clicking bottom dismiss')
                    self.device.click_record_clear()
                    self.click(self.C_SETTLEMENT_DISMISS, interval=0.5)
                    continue
                # MVP 结算：右上金色大字被 _victory_screen 误判为普通胜利结算，
                # 但画面无「确定/继续」按钮，点 settlement_dismiss 无效会卡 60s；
                # 按 BACK 直接关闭（已验证 ESC 后回到上阵界面）。
                logger.info('DraftDuel MVP settlement detected; closing via BACK')
                # 结算层级连点会与早前阶段的按钮在防抖历史里交替，
                # 先清空历史避免触发 60s 重复点击暂停。
                self.device.click_record_clear()
                self.device.press_escape()
                time.sleep(1.0)
                continue
            if (not any(word in text for word in ('选择中', '确定', '协同对弈', '阵容详情'))
                    and not any(mark in text for mark in self.SHOP_PAGE_MARKS)
                    and not self.appear(GeneralBattleAssets.I_BATTLE_INFO)
                    and self._victory_screen(self.device.image)):
                logger.info('DraftDuel victory settlement detected')
                record_draft_result(
                    self, getattr(self, '_duel_match_number', None), 'win')
                if getattr(self, '_settle_repeats', 0) >= 1:
                    # 同一层结算连续重识：改用 BACK 关闭，避免重复点击被拦截报错。
                    self._settle_repeats = 0
                    logger.info('DraftDuel settle unchanged; fallback to BACK')
                    self.device.press_escape()
                    time.sleep(1.0)
                    continue
                self._settle_repeats = getattr(self, '_settle_repeats', 0) + 1
                self.click(self.C_SETTLEMENT_DISMISS, interval=0.5)
                continue
            if (not self.appear(GeneralBattleAssets.I_BATTLE_INFO)
                    and any(item.ocr_text.strip() == '失败' for item in self._screen_results())):
                logger.info('DraftDuel defeat settlement detected')
                record_draft_result(
                    self, getattr(self, '_duel_match_number', None), 'loss')
                if getattr(self, '_settle_repeats', 0) >= 1:
                    # 队友离开等场景会出现两层“失败”结算，同义按钮连点会被拦截。
                    self._settle_repeats = 0
                    logger.info('DraftDuel settle unchanged; fallback to BACK')
                    self.device.press_escape()
                    time.sleep(1.0)
                    continue
                self._settle_repeats = getattr(self, '_settle_repeats', 0) + 1
                self.click(self.C_SETTLEMENT_DISMISS, interval=0.5)
                continue
            if self._battle_ready():
                if getattr(self, '_lobby_start_pending', False):
                    self.screenshot()
                    if not self._battle_ready():
                        continue
                    self.device.confirm_control_progress([self.I_LOBBY_BATTLE])
                    self._lobby_start_pending = False
                    self._lobby_start_attempts = 0
                    self._lobby_start_retry_at = 0
                self._settle_repeats = 0
                preparation_missing_since = None
                if not getattr(self, '_battle_locked', []):
                    # 新一局上阵阶段：清空结算/详情阶段的点击历史，避免交替重复暂停；
                    # 同一并重置自动上阵开关的点击标记。
                    self.device.click_record_clear()
                    if not getattr(self, '_prep_session_active', False):
                        self._prep_session_active = True
                        self._auto_form_done = False
                if time.monotonic() - last_preparation_attempt >= 1.5:
                    last_preparation_attempt = time.monotonic()
                    self._select_battle_lineup(drafted)
                time.sleep(0.5)
                continue
            preparation_missing_since = preparation_missing_since or time.monotonic()
            plan = getattr(self, '_battle_plan', None)
            if ((plan and len(getattr(self, '_battle_locked', [])) >= len(plan)) or
                    time.monotonic() - preparation_missing_since >= 25):
                for attribute in ('_battle_locked', '_battle_plan', '_battle_detail',
                                  '_battle_drag_failures'):
                    if hasattr(self, attribute):
                        delattr(self, attribute)
                self._prep_session_active = False
            if any(item.ocr_text.strip() == '拒绝' for item in self._screen_results()):
                self.click(self.C_BOUNTY_REJECT, interval=0.3)
                continue
            if ('匹配' not in text and ('好友' in text or '邀请' in text) and
                    any(item.ocr_text.strip() == '取消' for item in self._screen_results())):
                self.click(self.C_FRIEND_CANCEL, interval=0.3)
                continue
            if '番胜' in text and '终' in text:
                self.device.click_record_clear()
                self.click(self.C_SETTLEMENT_DISMISS, interval=0.4)
                continue
            if re.search(r'(?:[0-6]|六)\s*番\s*胜', text) and '协同对弈' not in text:
                logger.info(f'DraftDuel final banner: {text}')
                self.device.click_record_clear()
                self.click(self.C_SETTLEMENT_DISMISS, interval=0.4)
                continue
            if '点击屏幕继续' in text:
                self.device.click_record_clear()
                self.click(self.C_RESULT_CONTINUE, interval=0.4)
                continue
            if self.appear(self.I_CHECK_TOWN) or self.appear(self.I_CHECK_MAIN):
                return
            score = text
            match = re.search(r'([0-6]|六)\s*番\s*胜', score)
            if '未开启' in score or match:
                if '未开启' in score:
                    terminal_seen += 1
                    if terminal_seen >= 2:
                        return
                    continue
                if match:
                    value = int(match.group(1)) if match.group(1).isdigit() else 6
                    if value >= 6:
                        terminal_seen += 1
                        if terminal_seen >= 2:
                            return
                        continue
                terminal_seen = 0
                if match:
                    # 大厅开战已由上方阵容标记和“战”模板处理。
                    # 胜场文字本身不能证明这里存在可点击的开战按钮。
                    logger.debug(f'DraftDuel score visible outside post-draft lobby: {score}')
            else:
                terminal_seen = 0
            time.sleep(2)
        raise GameStuckError('协同对弈对局结束后未返回可识别页面')

    def run(self):
        previous = getattr(self.device, '_time_critical_clicks', False)
        self.device._time_critical_clicks = True
        try:
            return self._run_matches()
        finally:
            self.device._time_critical_clicks = previous

    def _run_matches(self):
        settings = self.config.draft_duel.draft_duel_config
        timeout = settings.pick_timeout_seconds
        for match_number in range(1, settings.completion_count + 1):
            self._duel_share_reset()
            self._duel_match_number = match_number
            self._tomoe_last_result = None
            self._tomoe_last_result_key = None
            record_draft_match_start(
                self, match_number, settings.completion_count)
            for attribute in ('_battle_detail', '_battle_locked', '_battle_plan',
                              '_card_color_baseline', '_battle_drag_failures',
                              '_verified_pick_round', '_actual_drafted',
                              '_lobby_role', '_lobby_stable_frames',
                              '_lobby_start_attempts', '_lobby_start_retry_at',
                              '_lobby_start_pending', '_match_lineup_detail',
                              '_lineup_detail_retry_at', '_lineup_detail_attempts',
                              '_portrait_bank', '_verified_draft_names', '_screen_ocr_cache',
                              '_battle_mate_names'):
                if hasattr(self, attribute):
                    delattr(self, attribute)
            self.screenshot()
            round_number = self._round_number()
            if round_number is None:
                if self._resume_post_draft_match(settings):
                    record_draft_resume(match_number)
                    record_draft_match_end(self, match_number)
                    logger.info(f'DraftDuel completed resumed match {match_number}/{settings.completion_count}')
                    continue
                round_number = self._enter_first_round(settings)
                if round_number is None and self._resume_post_draft_match(settings):
                    record_draft_resume(match_number)
                    record_draft_match_end(self, match_number)
                    logger.info(f'DraftDuel completed resumed match {match_number}/{settings.completion_count}')
                    continue
                if round_number is None:
                    raise GameStuckError('协同对弈未进入选人或对局大厅')
            elif round_number > 1:
                logger.warning(f'DraftDuel resumed during pick {round_number}; preserve current match')
            round_number = self._wait_round(round_number, timeout)
            # Preferences help choose subsequent offers; only lineup detail
            # establishes actual team membership before fielding cards.
            team = []
            while round_number <= self.TEAM_SIZE:
                # 对游戏内的十几秒倒计时只重试一次 OCR，避免耗尽选人时间。
                names = self._offers()
                record_draft_offers(match_number, round_number, names, team)
                decision = choose_pick(
                    [name for name in names if name], team, team_size=self.TEAM_SIZE)
                position = names.index(decision.name)
                logger.info(
                    f'DraftDuel match {match_number}/{settings.completion_count}, '
                    f'pick {round_number}/{self.TEAM_SIZE}: '
                    f'{decision.name}, score={decision.score}, '
                    f'reasons={decision.reasons}, souls={decision.suggested_souls}'
                )
                accepted, next_round = self._pick_and_wait(position, round_number, timeout)
                if accepted:
                    team.append(decision.name)
                    portrait = confirmed_draft_portrait(self.device.image, self._screen_results(), round_number)
                    if portrait is not None:
                        bank = getattr(self, '_portrait_bank', {})
                        bank.setdefault(decision.name, []).append(portrait)
                        self._portrait_bank = bank
                        self._verified_draft_names = list(team)
                record_draft_pick(
                    self, match_number, round_number, decision, position,
                    accepted, team, next_round,
                )
                round_number = next_round
            logger.info(f'DraftDuel pick preferences awaiting actual lineup: {team}')
            # 选完式神后、点“战”之前先在大厅查看阵容详情（式神配置），
            # 战斗准备阶段倒计时短，来不及查看。
            for _lobby_attempt in range(3):
                detail = self._read_battle_lineup(team)
                if detail is not None:
                    logger.info('DraftDuel lineup detail captured in post-draft lobby')
                    self._duel_share_write(team)
                    mate_names = self._duel_share_read_mate()
                    self._battle_mate_names = mate_names
                    break
                # 大厅阶段立即重试（清掉方法内的冷却/次数限制），
                # 若大厅界面不支持则重置计数，留给战斗准备阶段兜底。
                for attr in ('_lineup_detail_retry_at', '_lineup_detail_attempts'):
                    if hasattr(self, attr):
                        delattr(self, attr)
                time.sleep(2.0)
            self._wait_battle_return(settings.battle_timeout_seconds, team)
            record_draft_lineup(
                match_number, team, getattr(self, '_match_lineup_detail', None))
            record_draft_match_end(self, match_number)
            logger.info(f'DraftDuel completed match {match_number}/{settings.completion_count}')
        self.set_next_run(task='DraftDuel', success=True, finish=True)
        raise TaskEnd('DraftDuel')
