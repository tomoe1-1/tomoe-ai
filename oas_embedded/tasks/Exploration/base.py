# This Python file uses the following encoding: utf-8
# @author AzurTian
import time
import cv2
import numpy as np
from cached_property import cached_property
from datetime import timedelta, datetime
from module.atom.gif import RuleGif
from module.atom.image import RuleImage
from module.base.timer import Timer
from module.device.repeat_policy import exploration_retry_guard
from module.device.confirm_retry import click_confirm_once
from module.atom.click import RuleClick
from module.atom.ocr import RuleOcr

from tasks.Component.SwitchSoul.switch_soul import SwitchSoul
from tasks.Component.GeneralRoom.general_room import GeneralRoom
from tasks.Component.GeneralInvite.general_invite import GeneralInvite
from tasks.Component.ReplaceShikigami.replace_shikigami import ReplaceShikigami
from tasks.Exploration.assets import ExplorationAssets
from tasks.Exploration.config import ChooseRarity, UpType, ExplorationLevel, AutoRotate, UserStatus, Exploration
from tasks.Component.GeneralBattle.general_battle import GeneralBattle, ExitMatcher, BattleContext, BattleAction
from tasks.GameUi.game_ui import GameUi
from tasks.GameUi.default_pages import settlement_random_click
from tasks.Utils.config_enum import ShikigamiClass
import tasks.Exploration.page as pages

from module.logger import logger
from module.exception import TaskEnd, GameStuckError, TaskRecoveryFailed
from module.atom.animate import RuleAnimate
from typing import Optional


# 刷新怪时允许的最大滑动次数。必须**小于** performance.click_limit(=4)，
# 否则第 4 次滑动就先被防连点拦死，"滑够了就退出" 的分支永远执行不到。
EXPLORATION_SCROLL_LIMIT = 3

# 自动填充候补式神的独立参数（与探索地图刷怪滑动计数完全解耦）
SHIKIGAMI_FILL_TARGET = 40
SHIKIGAMI_FILL_MAX_SWIPES = 24
SHIKIGAMI_FILL_MAX_NO_PROGRESS_SWIPES = 12
SHIKIGAMI_FILL_TIMEOUT_S = 45.0


class BaseExploration(GameUi, GeneralBattle, GeneralRoom, GeneralInvite, ReplaceShikigami, SwitchSoul, ExplorationAssets):
    fire_monster_type: str = ''
    need_exit: bool = False
    user_status: UserStatus = UserStatus.ALONE
    wait_start_time: datetime = datetime.now()
    pre_page: pages.Page = None

    def _battle_settlement_click(self):
        return settlement_random_click(self.C_SAFE_RANDOM_CLICK_AREA_EXP)

    def _exit_matcher(self) -> ExitMatcher:
        return pages.any_of(self.I_E_SETTINGS_BUTTON, self.I_E_AUTO_ROTATE_ON, self.I_E_AUTO_ROTATE_OFF)

    @cached_property
    def _config(self) -> Exploration:
        self.config.exploration.general_battle_config.lock_team_enable = True
        limit_time = self.config.exploration.exploration_config.limit_time
        self.limit_time: timedelta = timedelta(
            hours=limit_time.hour,
            minutes=limit_time.minute,
            seconds=limit_time.second
        )
        return self.config.model.exploration

    @cached_property
    def _match_end(self):
        return RuleAnimate(self.I_SWIPE_END)

    def pre_process(self):
        self.C_SAFE_RANDOM_CLICK_AREA_EXP.reset_click_focuses()
        self._exp_scroll_reset()
        self._exp_scroll_name_reset()
        if self._config.switch_soul_config.enable:
            self.goto_page(pages.page_shikigami_records)
            self.run_switch_soul(self._config.switch_soul_config.switch_group_team)

        if self._config.switch_soul_config.enable_switch_by_name:
            self.goto_page(pages.page_shikigami_records)
            self.run_switch_soul_by_name(self._config.switch_soul_config.group_name,
                                         self._config.switch_soul_config.team_name)
        # 开启加成
        con = self.config.exploration.exploration_config
        if con.buff_gold_50_click or con.buff_gold_100_click or con.buff_exp_50_click or con.buff_exp_100_click:
            self.goto_page(pages.page_main)
            self.open_buff()
            if con.buff_gold_50_click:
                self.gold_50()
            if con.buff_gold_100_click:
                self.gold_100()
            if con.buff_exp_50_click:
                self.exp_50()
            if con.buff_exp_100_click:
                self.exp_100()
            self.close_buff()
        self.user_status = self._config.exploration_config.user_status
        self.wait_start_time = datetime.now()  # 重置等待时间

    def post_process(self):
        self.goto_page(pages.page_exploration)
        con = self._config.exploration_config
        if con.buff_gold_50_click or con.buff_gold_100_click or con.buff_exp_50_click or con.buff_exp_100_click:
            self.goto_page(pages.page_main)
            self.open_buff()
            self.gold_50(is_open=False)
            self.gold_100(is_open=False)
            self.exp_50(is_open=False)
            self.exp_100(is_open=False)
            self.close_buff()
        self.set_next_run(task='Exploration', success=True, finish=False)
        raise TaskEnd

    # 打开指定的章节：
    def open_expect_level(self):
        swipeCount = 0
        config_exploration_level = self.config.exploration.exploration_config.exploration_level
        while True:
            # 判断有无目标章节
            self.screenshot()
            # 获取当前章节名
            results = self.O_E_EXPLORATION_LEVEL_NUMBER.detect_and_ocr(self.device.image)
            text1 = [result.ocr_text for result in results]
            exp_level_enum_list = []
            matched_raw_keyword = None
            for txt in text1:
                clean_txt = str(txt or '').replace(' ', '').replace('\u3000', '').strip()
                parsed_lvl = None
                try:
                    parsed_lvl = ExplorationLevel(clean_txt)
                except ValueError:
                    for cand in ExplorationLevel:
                        if cand.value in clean_txt:
                            parsed_lvl = cand
                            break
                if parsed_lvl is not None:
                    exp_level_enum_list.append(parsed_lvl)
                    if parsed_lvl == config_exploration_level and matched_raw_keyword is None:
                        matched_raw_keyword = txt
                else:
                    logger.warning(f'convert {txt} failed')
            exp_level_enum_list.sort(key=lambda x: x.get_index())
            # 判断当前章节有无目标章节
            if self.appear(self.I_E_EXPLORATION_CLICK) or matched_raw_keyword is not None:
                break
            if self.appear_then_click(self.I_UI_CONFIRM, interval=1):
                continue
            if self.appear_then_click(self.I_UI_CONFIRM_SAMLL, interval=1):
                continue
            self.device.click_record_clear()
            if len(exp_level_enum_list) > 0:
                min_level = exp_level_enum_list[0]
                max_level = exp_level_enum_list[-1]
                if config_exploration_level.get_index() < min_level.get_index():
                    self.swipe(self.S_SWIPE_LEVEL_UP)
                elif config_exploration_level.get_index() > max_level.get_index():
                    self.swipe(self.S_SWIPE_LEVEL_DOWN)
            swipeCount += 1
            debug_info = f"Swiped {swipeCount} times, current exploration level: {text1}"
            logger.info(debug_info)
            if swipeCount >= 25:
                raise GameStuckError(
                    f"Swiped too many times ({swipeCount}), seems stuck in exploration level selection"
                )
            time.sleep(1)

        # 选中对应章节
        while 1:
            self.screenshot()
            if self.appear_then_click(self.I_UI_CONFIRM, interval=1):
                continue
            if self.appear_then_click(self.I_UI_CONFIRM_SAMLL, interval=1):
                continue
            self.O_E_EXPLORATION_LEVEL_NUMBER.keyword = config_exploration_level
            if self.ocr_appear_click(self.O_E_EXPLORATION_LEVEL_NUMBER):
                self.wait_until_appear(self.I_E_EXPLORATION_CLICK, wait_time=3)
            if self.appear(self.I_E_EXPLORATION_CLICK):
                break
            if self.is_in_room():
                break

        return True

    def _is_standby_team_selected(self) -> bool:
        """检查「候补出战」区域上方紫色选中边框是否已激活（避免重复点击误下已有狗粮）。"""
        image = getattr(self.device, 'image', None)
        if image is None or getattr(image, 'shape', None) != (720, 1280, 3):
            return False
        # device.image 为 RGB 通道顺序；激活态紫色高亮边条特征：高 B、低 G、中高 R
        strip = image[158:172, 550:1050]
        r = strip[:, :, 0].astype(np.int16)
        g = strip[:, :, 1].astype(np.int16)
        b = strip[:, :, 2].astype(np.int16)
        purple_ratio = float(((b > 150) & ((b - g) > 50) & ((r - g) > 20)).mean())
        return purple_ratio >= 0.15

    def _read_alternate_count(self) -> tuple[int, int]:
        """读取候补出战数量 (cur, total)，遇到瞬时 OCR 漏读（total==0）自动补截重读一次。"""
        cu, _, total = self.O_E_ALTERNATE_NUMBER.ocr(self.device.image)
        if int(total or 0) <= 0:
            time.sleep(0.25)
            self.screenshot()
            if self.appear(self.I_E_OPEN_SETTINGS):
                cu, _, total = self.O_E_ALTERNATE_NUMBER.ocr(self.device.image)
        return int(cu or 0), int(total or 0)

    def _find_standby_badge_xs(self) -> list[int]:
        """返回底部式神栏中所有「补」角标的左边缘 x 坐标列表。"""
        image = getattr(self.device, 'image', None)
        frame_id = getattr(self.device, 'image_frame_id', None)
        if image is not None and callable(getattr(self.I_E_RATATE_EXSIT, 'match_all', None)):
            try:
                matches = self.I_E_RATATE_EXSIT.match_all(image=image, frame_id=frame_id)
                if matches:
                    return sorted(int(m[1]) for m in matches if len(m) >= 3)
            except Exception:
                pass
        xs: list[int] = []
        if self.appear(self.I_E_ROTATE_EXIST_RIGHT):
            xs.append(int(self.I_E_ROTATE_EXIST_RIGHT.roi_front[0]))
        elif self.appear(self.I_E_RATATE_EXSIT):
            xs.append(int(self.I_E_RATATE_EXSIT.roi_front[0]))
        return xs

    def _pick_clean_rotate_slot(self, badge_xs: list[int], tried_slots: set[str]):
        """挑选当前视野内未被标记「补」且本屏尚未试过的长按槽位；若全被占用则返回 None 触发左滑。"""
        slots = [self.L_ROTATE_1, self.L_ROTATE_2, self.L_ROTATE_3, self.L_ROTATE_4]
        if badge_xs:
            max_bu_x = max(badge_xs)
            # 单张卡宽约 125px、间距 ~10px；「补」在卡左缘，L_ROTATE 中心在卡右半区（+95px），
            # 下一张干净卡的 L_ROTATE 中心在 max_bu_x + 228px 左右，+160px 为严格安全界。
            for slot in slots:
                rf = slot.roi_front
                cx = float(rf[0]) + float(rf[2]) / 2.0
                if cx >= max_bu_x + 160.0 and slot.name not in tried_slots:
                    return slot
            return None
        # 视野内无「补」标记：先试 L_ROTATE_1（第 3 张），若遇到满级/不可上阵则再试右侧 L_ROTATE_4（第 6 张，等级更低）
        for slot in (self.L_ROTATE_1, self.L_ROTATE_4):
            if slot.name not in tried_slots:
                return slot
        return None

    def _bottom_shiki_bar_crop(self):
        image = getattr(self.device, 'image', None)
        if image is None or getattr(image, 'shape', None) != (720, 1280, 3):
            return None
        return image[480:670, 150:1100].copy()

    @staticmethod
    def _bottom_shiki_bar_unchanged(prev_crop, cur_crop) -> bool:
        if prev_crop is None or cur_crop is None or prev_crop.shape != cur_crop.shape:
            return False
        diff = np.abs(cur_crop.astype(np.int16) - prev_crop.astype(np.int16)).mean()
        return bool(float(diff) < 3.0)

    def fill_shikigami(self, raise_on_empty: bool = True):
        """填充候补式神（最后回到探索主界面）。

        修复要点：
        1. 使用局部滑动计数器，彻底脱离探索地图刷怪的 `_exp_scroll_count` / `EXPLORATION_SCROLL_LIMIT(=3)`；
        2. 识别全部「补」角标并直接长按右侧首个干净槽位，避免无意义小滑导致 10/50 提前中止；
        3. 遇到满级/不可上阵式神时自动大滑跳过，并结合底栏像素差分判断是否到达列表末尾；
        4. 每次滑动/长按前清理 `click_record`，避免长列表翻页触发防连点 60s 暂停与 ESC。
        """
        start_cur, _ = self._read_alternate_count()
        self._last_fill_result = {
            'before': start_cur,
            'after': start_cur,
            'added': 0,
            'enough': start_cur >= SHIKIGAMI_FILL_TARGET,
            'aborted': False,
        }
        if start_cur >= SHIKIGAMI_FILL_TARGET:
            logger.info(f"Alternate number is enough: {start_cur}")
            self.goto_page(pages.page_exp_main)
            return self._last_fill_result

        choose_rarity = self._config.exploration_config.choose_rarity
        rarity = ShikigamiClass.N if choose_rarity == ChooseRarity.N else ShikigamiClass.MATERIAL

        # 仅在候补区未激活时点击候补区，避免重复点击误把已有候补式神点下来
        for attempt in range(2):
            if self._is_standby_team_selected():
                break
            if hasattr(self.device, 'click_record_clear'):
                self.device.click_record_clear()
            self.click(self.C_CLICK_STANDBY_TEAM)
            time.sleep(0.25)
            self.screenshot()
            if not self.appear(self.I_E_OPEN_SETTINGS):
                logger.warning('Opening settings failed after selecting standby team')
                self._last_fill_result['aborted'] = True
                return self._last_fill_result
            img_cur = getattr(self.device, 'image', None)
            if attempt == 0 and (img_cur is None or getattr(img_cur, 'shape', None) != (720, 1280, 3)):
                break

        switched = self.switch_shikigami_class(
            rarity,
            keep_alive=lambda: self.appear(self.I_E_OPEN_SETTINGS),
        )
        if switched is False:
            logger.warning('Switch shikigami class aborted in fill_shikigami')
            self._last_fill_result['aborted'] = True
            return self._last_fill_result

        cur = start_cur
        total_swipes = 0
        no_progress_swipes = 0
        unchanged_swipes = 0
        tried_slots: set[str] = set()
        deadline = time.monotonic() + SHIKIGAMI_FILL_TIMEOUT_S
        need_refresh = True

        while True:
            if need_refresh:
                time.sleep(0.35)
                self.screenshot()
            need_refresh = False
            if not self.appear(self.I_E_OPEN_SETTINGS):
                logger.warning('Opening settings failed')
                self._last_fill_result['after'] = cur
                self._last_fill_result['added'] = max(0, cur - start_cur)
                self._last_fill_result['enough'] = cur >= SHIKIGAMI_FILL_TARGET
                self._last_fill_result['aborted'] = True
                return self._last_fill_result

            cur, _ = self._read_alternate_count()
            if cur >= SHIKIGAMI_FILL_TARGET:
                logger.info(f'Alternate number is enough ({cur}), exit')
                break

            if time.monotonic() >= deadline:
                logger.warning(f'fill_shikigami timeout, current: {cur}')
                break

            badge_xs = self._find_standby_badge_xs()
            target_slot = self._pick_clean_rotate_slot(badge_xs, tried_slots)

            if target_slot is not None:
                before_click_cur = cur
                if hasattr(self.device, 'click_record_clear'):
                    self.device.click_record_clear()
                self.click(target_slot)
                time.sleep(0.45)
                self.screenshot()
                if not self.appear(self.I_E_OPEN_SETTINGS):
                    logger.warning('Settings modal closed during long-click')
                    self._last_fill_result['aborted'] = True
                    return self._last_fill_result
                new_cur, _ = self._read_alternate_count()
                if new_cur > before_click_cur:
                    cur = new_cur
                    no_progress_swipes = 0
                    unchanged_swipes = 0
                    tried_slots.clear()
                    if cur >= SHIKIGAMI_FILL_TARGET:
                        logger.info(f'Alternate number is enough ({cur}), exit')
                        break
                    continue
                # 长按未增加数量（例如命中满级式神/空位/锁卡），记录该槽位，后续尝试右侧槽位或大滑跳过
                tried_slots.add(target_slot.name)
                continue

            # 当前视野无可点干净槽位 -> 向左大幅滑动展示下一批式神
            if (
                total_swipes >= SHIKIGAMI_FILL_MAX_SWIPES
                or no_progress_swipes >= SHIKIGAMI_FILL_MAX_NO_PROGRESS_SWIPES
                or unchanged_swipes >= 2
            ):
                logger.warning(
                    f'Alternate number is not enough, current: {cur} '
                    f'(swipes={total_swipes}, no_progress={no_progress_swipes}, unchanged={unchanged_swipes})'
                )
                break

            prev_bar = self._bottom_shiki_bar_crop()
            if hasattr(self.device, 'click_record_clear'):
                self.device.click_record_clear()
            self.swipe(self.S_SWIPE_SHIKI_TO_LEFT)
            total_swipes += 1
            no_progress_swipes += 1
            tried_slots.clear()
            time.sleep(0.45)
            self.screenshot()
            if not self.appear(self.I_E_OPEN_SETTINGS):
                logger.warning('Settings modal closed during swipe')
                self._last_fill_result['aborted'] = True
                return self._last_fill_result
            cur_bar = self._bottom_shiki_bar_crop()
            if self._bottom_shiki_bar_unchanged(prev_bar, cur_bar):
                unchanged_swipes += 1
            else:
                unchanged_swipes = 0

        self._last_fill_result = {
            'before': start_cur,
            'after': cur,
            'added': max(0, cur - start_cur),
            'enough': cur >= SHIKIGAMI_FILL_TARGET,
            'aborted': False,
        }
        if cur <= 0 and raise_on_empty:
            raise GameStuckError("Alternate number is not enough")
        self.goto_page(pages.page_exp_main)
        return self._last_fill_result

    # 找up按钮
    def search_up_fight(self, up_type: UpType = None) -> Optional[RuleImage | RuleGif]:
        up_type = self._config.exploration_config.up_type if up_type is None else up_type
        if up_type == UpType.ALL and self.appear(self.I_NORMAL_BATTLE_BUTTON):
            return self.I_NORMAL_BATTLE_BUTTON
        match up_type:
            case UpType.EXP:
                find_flag = self.I_UP_EXP
            case UpType.COIN:
                find_flag = self.I_UP_COIN
            case UpType.DARUMAA:
                find_flag = self.I_UP_DARUMA
            case _:
                find_flag = self.I_UP_EXP
        appear = self.appear(find_flag)
        if not appear:
            return None
        # logger.info(f'Found up type: {up_type} at  {find_flag.roi_front}')
        x, y, _, _ = find_flag.roi_front
        x_center, y_center = find_flag.front_center()
        roi_back_y = max(0, y - 300)
        roi_back_h = y - 20 - roi_back_y
        roi_back_x = max(0, x - 160)
        roi_back_w = min(1280, x + 200) - roi_back_x
        # self.I_NORMAL_BATTLE_BUTTON.roi_back = [roi_back_x, roi_back_y, roi_back_w, roi_back_h]
        # logger.info(f'It will search normal battle button at {roi_back_x, roi_back_y, roi_back_w, roi_back_h}')
        matches = self.I_NORMAL_BATTLE_BUTTON.match_all(
            image=self.device.image,
            threshold=0.9,
            roi=[roi_back_x, roi_back_y, roi_back_w, roi_back_h],
            frame_id=self.device.image_frame_id,
        )
        if not matches:
            return None
        distances = []
        for match in matches:
            x_match, y_match = match[1], match[2]
            distance = np.linalg.norm(
                np.array([x_center, y_center]) - np.array([x_match, y_match])
            )
            distances.append((distance, match))
        distances.sort(key=lambda x: x[0], reverse=False)
        match = distances[0][1]
        roi_front = list(match[1:])  # x,y,w,h
        self.I_NORMAL_BATTLE_BUTTON.roi_front = roi_front
        # logger.info(f"Found normal battle button at {roi_front}")
        self.fire_monster_type = 'normal'
        return self.I_NORMAL_BATTLE_BUTTON

    def _read_realm_raid_scrolls(self, current_page: pages.Page):
        """读突破票余量。入口页与章节列表页顶栏布局不同, 各用各的框。"""
        rule = self.O_REALM_RAID_NUMBER1 if current_page == pages.page_exp_entrance \
            else self.O_REALM_RAID_NUMBER
        return rule.ocr(self.device.image)

    def activate_realm_raid(self, con_scrolls, con, current_page: pages.Page | None) -> None:
        # 判断是否开启突破票检测
        if not con_scrolls.scrolls_enable or current_page is None or \
                current_page not in (pages.page_exploration, pages.page_exp_entrance):
            return
        cu, res, total = self._read_realm_raid_scrolls(current_page)
        # 顶栏改版后框可能整体漂移, 读数不可信时不得让路: 让路会让整轮探索
        # 一张怪都不打就结束, 代价远大于多打几只。
        if total <= 0 or cu > total:
            logger.warning(f'RealmRaid scroll read unreliable on {current_page.key}: {cu}/{total}, keep exploring')
            return
        logger.info(f'RealmRaid scroll read on {current_page.key}: {cu}/{total}')
        # 判断突破票数量
        if cu < con_scrolls.scrolls_threshold:
            return
        # 关闭加成
        if con.buff_gold_50_click or con.buff_gold_100_click or con.buff_exp_50_click or con.buff_exp_100_click:
            self.goto_page(pages.page_main)
            self.open_buff()
            self.gold_50(is_open=False)
            self.gold_100(is_open=False)
            self.exp_50(is_open=False)
            self.exp_100(is_open=False)
            self.close_buff()
        # 设置下次执行行时间
        logger.info("RealmRaid and Exploration  set_next_run !")
        next_run = datetime.now() + con_scrolls.scrolls_cd
        self.goto_page(pages.page_exploration)
        self.set_next_run(task='Exploration', success=None, finish=False, target=next_run, server=False)
        self.set_next_run(task='RealmRaid', success=None, finish=False, server=False, target=datetime.now())
        self.set_next_run(task='MemoryScrolls', success=None, finish=False, target=datetime.now(), server=False)
        raise TaskEnd

    def check_exit(self, current_page: pages.Page | None) -> bool:
        # True 表示要退出这个任务
        if self.user_status == UserStatus.MEMBER and current_page in (
            pages.page_battle_prepare, pages.page_battle, pages.page_battle_result, pages.page_reward
        ):
            return False  # 队员先收尾本轮，再判断次数或等待超时。
        if self.current_count >= self._config.exploration_config.minions_cnt:
            logger.info('Minions count is enough, exit')
            return True
        if datetime.now() - self.start_time >= self.limit_time:
            logger.info('Exploration time limit out, exit')
            return True
        if self.user_status == UserStatus.MEMBER and \
                datetime.now() - self.wait_start_time >= self._config.invite_config.wait_time_v:
            logger.info('Member wait time out, exit')
            return True
        self.activate_realm_raid(self._config.scrolls, self._config.exploration_config, current_page)
        return False

    def fire(self, button) -> bool:
        """Verify entry into the battle lifecycle, including a fast settlement."""
        generation = self.device._escape_generation
        invitation = getattr(self.device, '_accepted_invitation_generation', 0)
        retry_guard = exploration_retry_guard(self.device)
        frame = self.device.image_frame_id
        if not self.appear_then_click(button, interval=0.8):
            return False
        source_roi = tuple(button.roi_front) if hasattr(button, 'roi_front') else None
        receipt = getattr(self.device, '_verified_click', None)
        for attempt in range(3):
            # Only this verified caller can opt a monster receipt into semantic
            # retry checks. Background animation is not a different target.
            if receipt and source_roi is not None:
                receipt['exploration_monster_target'] = (button, source_roi)
            # Budget must include two captures and their page recognition work.
            timeout_timer = Timer(self.device.performance.timeout(30)).start()
            stable = 0
            main_stable = 0
            while not timeout_timer.reached():
                self.screenshot()
                if (self.device._escape_generation != generation
                        or getattr(self.device, '_accepted_invitation_generation', 0) != invitation):
                    raise TaskRecoveryFailed('Exploration battle entry interrupted by recovery or invitation')
                fresh = self.device.image_frame_id
                if fresh is None or fresh == frame:
                    stable = 0
                    main_stable = 0
                    time.sleep(0.2)
                    continue
                frame = fresh
                cur_page = self.get_current_page()
                main_stable = main_stable + 1 if cur_page == pages.page_exp_main else 0
                # 退出动画期间可能再次识别到怪物开始攻击, 因此取消退出
                if cur_page == pages.page_exp_exit:
                    self.need_exit = False
                    return True
                # A short fight may finish between two observations. Settlement is
                # evidence of battle entry, not a declaration of task completion.
                if cur_page in (pages.page_battle_prepare, pages.page_battle,
                                pages.page_battle_result, pages.page_reward):
                    stable += 1
                    if stable >= 2:
                        self.device.confirm_control_progress([button])
                        # Hand off now: the next dispatcher frame may already be
                        # reward-only, whose solo handler does not count a battle.
                        self.run_general_battle(self._config.general_battle_config,
                                                exit_matcher=pages.page_exp_main)
                        self._match_end.refresh()
                        self.wait_start_time = datetime.now()
                        return True
                else:
                    stable = 0
                time.sleep(0.2)
            # Only a verified no-response source may request the existing
            # scoped retry permit. Never return False here: the caller swipes.
            if (attempt >= 2 or main_stable < 2 or retry_guard is None
                    or exploration_retry_guard(self.device) is not retry_guard
                    or getattr(retry_guard, 'task', None) is not self
                    or not receipt or self.device._verified_click is not receipt
                    or receipt.get('name') != getattr(button, 'name', None)
                    or receipt.get('changed') is not False
                    or receipt.get('exploration_guard') is not retry_guard
                    or receipt.get('generation') != generation
                    or receipt.get('invitation') != invitation
                    or receipt.get('progress') != getattr(self.device, '_task_flow_progress_generation', 0)
                    or receipt.get('exploration_retry_count', 0) >= 2
                    or receipt.get('exploration_retry_pending')
                    or receipt.get('confirm_retry_used')
                    or source_roi is None):
                break
            # Matching must still resolve to the original monster, not another
            # button of the same family. Dispatch the original observed point.
            if not self.appear(button) or tuple(button.roi_front) != source_roi:
                raise TaskRecoveryFailed('Exploration monster retry target changed')
            x, y, width, height = source_roi
            if not (x <= receipt['x'] < x + width and y <= receipt['y'] < y + height):
                raise TaskRecoveryFailed('Exploration monster retry point left its target')
            logger.info(f'Exploration entry unchanged; request input {attempt + 2}/3')
            if self.device.click(receipt['x'], receipt['y'], control_name=button.name) is False:
                raise TaskRecoveryFailed('Exploration monster retry input was blocked')
            receipt = getattr(self.device, '_verified_click', None)
        raise TaskRecoveryFailed('Exploration monster click did not enter a verified battle screen')

    def switch_rotate(self) -> bool:
        """切换轮换类型并添加式神 True(执行了切换)/False"""
        match self._config.exploration_config.auto_rotate:
            case AutoRotate.yes:
                if self.appear(self.I_E_AUTO_ROTATE_OFF):  # 轮换关闭/式神不够了则需要打开并添加式神
                    self.click(self.C_CLICK_SETTINGS, interval=2)
                    return True
            case AutoRotate.no:  # 不是自动添加候补式神则关闭轮换
                if self.appear_then_click(self.I_E_AUTO_ROTATE_ON, action=self.C_AUTO_ROTATE_TOGGLE, interval=0.8):
                    return True
        return False

    def arrive_end(self) -> bool:
        """是否到达探索的最后方, 需要先调用截图(滑动次数用尽直接判定已经到达底部)

        这里刻意**不**用 ``click_record.count(...)``：那个 deque 只有 15 格、
        maxlen=4 的防连点上限又会在第 4 次滑动时就抛 ``GameTooManyClickError``，
        任何 >=6 的判据都永远到不了（09-26 上限 10→4 收紧时留下的死锁，
        10-08 起每天都在把整轮探索作废）。改用不受全局上限影响的独立计数。
        """
        if self._exp_scroll_count() >= EXPLORATION_SCROLL_LIMIT:
            self._exp_scroll_reset()
            self._exp_scroll_name_reset()
            return True
        return self._match_end.stable(self.device.image, refresh_after_stable=True, frame_id=self.device.image_frame_id)

    def _exp_scroll_count(self) -> int:
        """本轮为刷新怪/狗粮而滑动的次数, 与防连点台账彼此独立。"""
        return getattr(self.device, '_exploration_scroll_count', 0)

    def _exp_scroll_reset(self) -> None:
        self.device._exploration_scroll_count = 0

    def _exp_scroll_name_reset(self) -> None:
        self.device._exploration_scroll_name = None

    def _exp_scroll_add(self, name: str) -> None:
        count = getattr(self.device, '_exploration_scroll_count', 0)
        if getattr(self.device, '_exploration_scroll_name', None) != name:
            count, name = 0, name
        self.device._exploration_scroll_count = count + 1
        self.device._exploration_scroll_name = name

    def get_fire_button(self) -> Optional[RuleImage | RuleGif]:
        """获取需要攻击的按钮"""
        if self.appear(self.I_BOSS_BATTLE_BUTTON):
            self.fire_monster_type = 'boss'
            return self.I_BOSS_BATTLE_BUTTON
        return self.search_up_fight()

    def collect_treasure_box(self) -> bool:
        """收集宝箱奖励"""
        if self.appear(self.I_E_REWARD_BOX_SMALL):  # 小宝箱
            logger.info('Treasure box small appear, get it.')
            self.ui_click(self.I_E_REWARD_BOX_SMALL, self.I_REWARD, interval=0.8)
            self._dismiss_treasure_reward()
            return True
        if self.appear(self.I_E_REWARD_BOX_BIG):  # 大宝箱
            logger.info('Treasure box big appear, get it.')
            self.ui_click(self.I_E_REWARD_BOX_BIG, self.I_REWARD, interval=0.8)
            self._dismiss_treasure_reward()
            return True
        return False

    def _treasure_continue_click(self):
        """Read only the treasure caption, excluding background menu labels."""
        image = self.device.image
        if image is None or image.shape[:2] != (720, 1280):
            return None
        roi = (552, 679, 176, 30)
        rule = RuleOcr(roi=roi, area=roi, mode='Full', method='Default',
                       keyword='', name='treasure_continue_prompt')
        rule.score = 0.8
        matches = []
        for result in rule.detect_and_ocr(image):
            if ''.join(result.ocr_text.split()) != '点击屏幕继续':
                continue
            box = np.asarray(result.box)
            if box.shape != (4, 2) or not np.isfinite(box).all():
                continue
            left, top = box.min(axis=0)
            right, bottom = box.max(axis=0)
            if not (0 <= left < right <= roi[2] and 0 <= top < bottom <= roi[3]):
                continue
            matches.append((roi[0] + int((left + right) / 2),
                            roi[1] + int((top + bottom) / 2)))
        if len(matches) != 1:
            return None
        x, y = matches[0]
        target = RuleClick(roi_front=(x, y, 1, 1), roi_back=(x, y, 1, 1),
                           name='TREASURE_REWARD_CONTINUE')
        target.burst_count = 1
        return target

    def _dismiss_treasure_reward(self):
        """Dismiss an observed treasure bag through its continuation caption."""
        def match():
            if not self.appear(self.I_REWARD):
                return None
            target = self._treasure_continue_click()
            if target is None:
                raise TaskRecoveryFailed('Treasure reward continuation was not observed')
            return target

        # Wait for the caption animation before asking the bounded dismiss
        # helper to re-identify it on a new frame. Never repeat the claim.
        def ready():
            if not self.appear(self.I_REWARD):
                return True
            return self._treasure_continue_click() is not None

        self._ui_verify(ready, [], timeout=12)
        target = match()
        controls = [self.I_REWARD] + ([target] if target is not None else [])
        if not click_confirm_once(self, match, controls, dismiss_anywhere=True):
            raise TaskRecoveryFailed('Treasure reward dismiss input was blocked')
        self._ui_verify(lambda: not self.appear(self.I_REWARD), [self.I_REWARD])

    def _claim_paper_reward_once(self) -> None:
        """Release only this claimed paper-man control after its map icon is gone."""
        device = self.device
        guard = getattr(device, '_task_flow_guard', None)
        generation = getattr(device, '_escape_generation', 0)
        invitation = getattr(device, '_accepted_invitation_generation', 0)
        before_progress = getattr(device, '_task_flow_progress_generation', 0)

        def owned(progress=None):
            return (self.device is device and guard is not None
                    and getattr(device, '_task_flow_guard', None) is guard
                    and getattr(guard, 'task', None) is self
                    and getattr(guard, 'device', None) is device
                    and getattr(guard, '_entered', False) is True
                    and getattr(guard, 'command', None) == 'Exploration'
                    and not getattr(device, '_handling_invitation', False)
                    and getattr(device, '_escape_generation', 0) == generation
                    and getattr(device, '_accepted_invitation_generation', 0) == invitation
                    and (progress is None or getattr(device, '_task_flow_progress_generation', 0) == progress))

        def unobstructed_map():
            return (pages.page_exp_main.recognizer.evaluate(self)
                    and not pages.page_exp_exit.recognizer.evaluate(self)
                    and not pages.page_exp_settings.recognizer.evaluate(self)
                    and not self.appear(self.I_UI_REWARD, threshold=0.6)
                    and not any(self.appear(rule) for rule in (
                        self.I_UI_CONFIRM, self.I_UI_CANCEL,
                        self.I_UI_CONFIRM_SAMLL, self.I_UI_CANCEL_SAMLL)))

        image = getattr(device, 'image', None)
        source_frame = getattr(device, 'image_frame_id', None)
        if not owned() or source_frame is None or getattr(image, 'shape', ()) != (720,1280,3):
            raise TaskRecoveryFailed('Paper reward requires an owned native source frame')
        if (not unobstructed_map()
                or not owned() or device.image_frame_id != source_frame or device.image is not image):
            raise TaskRecoveryFailed('Paper reward source is not an unobstructed owned map')
        if self.ui_get_reward(self.I_BATTLE_REWARD) is not True:
            raise TaskRecoveryFailed('Paper reward popup was not confirmed')
        # ui_get_reward re-matches the full-map source immediately before its
        # one input. It never matches that source again after dispatch. Bind
        # the final matched ROI, rather than the caller's earlier match.
        x, y, width, height = map(int, self.I_BATTLE_REWARD.roi_front)
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x+width > 1280 or y+height > 720:
            raise TaskRecoveryFailed('Paper reward source bounds are invalid')
        template = self.I_BATTLE_REWARD.image.copy()
        if template.shape != (height, width, 3):
            raise TaskRecoveryFailed('Paper reward template bounds are inconsistent')
        left, top = max(0,x-32), max(0,y-32)
        right, bottom = min(1280,x+width+32), min(720,y+height+32)
        threshold = self.I_BATTLE_REWARD.threshold
        progress = getattr(device, '_task_flow_progress_generation', 0)
        if not owned(progress) or progress < before_progress:
            raise TaskRecoveryFailed('Paper reward ownership changed after popup')
        seen = {source_frame, getattr(device, 'image_frame_id', None)}
        deadline = time.monotonic() + device.performance.timeout(12)
        stable = 0
        while time.monotonic() < deadline:
            self.screenshot()
            frame = getattr(device, 'image_frame_id', None)
            image = getattr(device, 'image', None)
            if (not owned(progress) or frame is None or frame in seen
                    or getattr(image, 'shape', ()) != (720,1280,3)):
                raise TaskRecoveryFailed('Paper reward destination requires fresh owned frames')
            seen.add(frame)
            native_map = unobstructed_map()
            score = float(cv2.matchTemplate(image[top:bottom,left:right],template,
                                            cv2.TM_CCOEFF_NORMED).max())
            gone = np.isfinite(score) and score < threshold
            if (not owned(progress) or device.image_frame_id != frame
                    or device.image is not image or time.monotonic() >= deadline):
                raise TaskRecoveryFailed('Paper reward destination changed during recognition')
            stable = stable+1 if native_map and gone else 0
            if stable >= 2:
                device.confirm_control_progress([self.I_BATTLE_REWARD])
                logger.info('Paper reward source disappeared in two fresh map frames')
                return
        raise TaskRecoveryFailed('Paper reward source disappearance was not verified')

    def collect_paper_man_reward(self) -> bool:
        """收集小纸人奖励, 若未开启则自动退出"""
        # 已经打过boss了且设置了不收集小纸人奖励则直接返回
        if self.fire_monster_type == 'boss' and not self._config.exploration_config.collect_paper_reward:
            logger.info("Not collect paper doll reward")
            self.quit_exp_main()
            return True
        # 没打boss或者收集纸人奖励, 且出现了纸人则处理掉落奖励
        if self.appear(self.I_BATTLE_REWARD) and self._config.exploration_config.collect_paper_reward:
            self._claim_paper_reward_once()
            self.wait_start_time = datetime.now()  # 队友等待时间重置
            return True
        return False

    def quit_exp_main(self):
        """退出探索主界面(要求当前必须处于探索主界面, 不保证任何后续结果)"""
        self.need_exit = True
        self.appear_then_click(self.I_UI_BACK_YELLOW, interval=0.8)
        self.wait_start_time = datetime.now()  # 队友等待时间重置

    def collect_reward(self) -> bool:
        """处理掉落奖励(True表示进行了操作, False表示没有操作)"""
        return self.collect_treasure_box() or self.collect_paper_man_reward()

    def enter_team(self) -> bool:
        """进入战斗组队页面"""
        ensure_rules = [self.I_EXP_CREATE_ENSURE, self.I_CREATE_ENSURE, self.I_CREATE_ENSURE_2]
        return (
            self.create_room(self.I_EXP_CREATE_TEAM, ensure_rules=ensure_rules)
            and self.ensure_private(room_mark=self.I_GI_EMOJI_1)
            and self.create_ensure(ensure_rules=ensure_rules)
        )

if __name__ == "__main__":
    from module.config.config import Config
    from module.device.device import Device

    config = Config('绘卷oas2')
    device = Device(config)
    t = BaseExploration(config, device)
    t.screenshot()
    t.fill_shikigami()
