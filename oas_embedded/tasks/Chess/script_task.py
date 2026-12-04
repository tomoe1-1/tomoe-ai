# This Python file uses the following encoding: utf-8

import time
from datetime import datetime, timedelta

from module.exception import GameStuckError, TaskEnd
from module.logger import logger
from module.tomoe_trace import record_chess_game_end
from tasks.Chess.assets import ChessAssets
from tasks.Chess.config import Chess
from tasks.Chess.runtime.economy import ChessEconomyMixin
from tasks.Chess.runtime.equipment_batch import ChessEquipmentBatchMixin
from tasks.Chess.runtime.hand_operations import ChessHandOperationsMixin
from tasks.Chess.runtime.recognition import ChessRecognitionMixin
from tasks.Chess.runtime.recommended import ChessRecommendedMixin
from tasks.Chess.runtime.round_state import ChessRoundStateMixin
from tasks.Chess.runtime.settings import ChessRuntimeSettings
from tasks.Chess.runtime.state_loop import ChessStateLoopMixin
from tasks.Component.GeneralBattle.general_battle import GeneralBattle
from tasks.GameUi.game_ui import GameUi
from tasks.GameUi.page import page_chess


class ChessLegacyScriptTask(
    ChessRecommendedMixin,
    ChessRecognitionMixin,
    ChessEquipmentBatchMixin,
    ChessHandOperationsMixin,
    ChessRoundStateMixin,
    ChessEconomyMixin,
    ChessRuntimeSettings,
    GameUi,
    GeneralBattle,
    ChessAssets,
):
    """百鬼棋局任务入口：仅负责任务、整局与回目编排。"""

    conf: Chess = None

    def _wait_chess_action_state(self, condition) -> bool:
        """在单次动作后限时轮询目标图标状态。"""
        deadline = time.monotonic() + self.ACTION_ICON_WAIT_TIMEOUT
        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()
            if condition():
                return True
            time.sleep(self.FAST_OPERATION_INTERVAL)
        self.device.stuck_record_clear()
        self.screenshot()
        return bool(condition())

    def run(self):
        """Run Chess without humanized gaps, hover or session rests."""
        device = self.device
        missing = object()
        fields = ('_skip_human_click_gap', '_no_human_click_wait')
        previous = {name: getattr(device, name, missing) for name in fields}
        for name in fields:
            setattr(device, name, True)
        try:
            return self._run_chess_task()
        finally:
            for name, value in previous.items():
                if value is missing:
                    if hasattr(device, name):
                        delattr(device, name)
                else:
                    setattr(device, name, value)

    def _run_chess_task(self):
        """按执行次数循环百鬼棋局，并可在鼬乐币刷满时提前结束。"""
        chess_task_config = getattr(self.config, 'chess', None)
        chess_config = getattr(chess_task_config, 'chess_config', None)
        selected_lineup = getattr(
            chess_config,
            'lineup_bond',
            self.DEFAULT_LINEUP_KEY,
        )
        strategy = self.select_lineup_strategy(selected_lineup)
        self._configure_game_recommendations(chess_config)

        # 启动恢复会主动退出遗留对局；正常循环只保留保段位退两局。
        self._recover_interrupted_chess_game()
        self.goto_page(page_chess)

        # Config 持有完整 ConfigModel，Chess 专属配置位于
        # self.config.chess.chess_config。旧配置未包含新字段时使用默认值，
        # 避免升级后任务在进入棋局大厅时直接崩溃。
        target_count = int(getattr(chess_config, 'run_count', 1))
        configured_limit_time = getattr(chess_config, 'limit_time', None)
        if configured_limit_time is None:
            self.limit_time = timedelta(minutes=30)
        else:
            self.limit_time = timedelta(
                hours=configured_limit_time.hour,
                minutes=configured_limit_time.minute,
                seconds=configured_limit_time.second,
            )
        coin_full_exit = bool(
            getattr(chess_config, 'coin_full_exit', False)
        )
        rank_protection = bool(
            getattr(chess_config, 'rank_protection', False)
        )
        self._matchmaking_timeout_seconds = max(
            10,
            int(getattr(chess_config, 'matchmaking_timeout_seconds', 60)),
        )
        self._consecutive_matchmaking_timeouts = 0
        completed = 0
        coin_limit_reached = False
        rank_protection_exits_remaining = 0
        next_game_already_started = False
        logger.info(
            'Chess task constraints: '
            f'lineup={strategy["key"]} ({strategy["display_name"]}), '
            f'run_count={target_count}, limit_time={self.limit_time}, '
            f'coin_full_exit={coin_full_exit}, '
            f'rank_protection={rank_protection}, '
            f'matchmaking_timeout={self._matchmaking_timeout_seconds}s'
        )

        while (
            target_count == -1
            or completed < target_count
            or rank_protection_exits_remaining > 0
        ):
            # 排名页“再来一局”已经发起匹配时，本轮必须直接接管该局；
            # 时间和满币条件已在点击按钮前检查，不能再次检查后把新局遗留。
            game_already_started = next_game_already_started
            next_game_already_started = False
            if not game_already_started:
                if datetime.now() - self.start_time >= self.limit_time:
                    logger.info(
                        'Chess task time reached; '
                        'stop before starting next game'
                    )
                    break
                self.screenshot()
                if coin_full_exit and self._coin_is_full():
                    logger.info(
                        'Stop Chess task before next game: '
                        'coin reached 600/600'
                    )
                    coin_limit_reached = True
                    break

            logger.debug(
                'Chess game loop '
                f'{completed + 1}/'
                f'{"infinite" if target_count == -1 else target_count}'
            )
            self._rank_protection_exit_requested = bool(
                rank_protection and rank_protection_exits_remaining > 0
            )
            self._rank_protection_exit_succeeded = False
            game_rank = self.run_one_game()

            if (
                self._rank_protection_exit_requested
                and self._rank_protection_exit_succeeded
            ):
                rank_protection_exits_remaining -= 1
                logger.info(
                    'Chess rank-protection exit completed: '
                    f'remaining={rank_protection_exits_remaining}/'
                    f'{self.RANK_PROTECTION_EXIT_COUNT}, '
                    f'completed_games={completed}'
                )
                if rank_protection_exits_remaining > 0:
                    next_game_already_started = (
                        self._restart_chess_game_from_result()
                    )
                else:
                    self.return_to_chess_lobby()
                continue

            completed += 1
            if rank_protection and game_rank is not None and game_rank <= 4:
                rank_protection_exits_remaining = (
                    self.RANK_PROTECTION_EXIT_COUNT
                )
                logger.info(
                    'Chess rank protection activated: '
                    f'last_rank=第{game_rank}名, schedule '
                    f'{self.RANK_PROTECTION_EXIT_COUNT} active exits'
                )
            else:
                rank_protection_exits_remaining = 0
                if rank_protection:
                    logger.info(
                        'Chess rank protection not activated: '
                        f'last_rank='
                        f'{"未知" if game_rank is None else f"第{game_rank}名"}, '
                        'requires 第1至第4名'
                    )
            logger.info(
                f'Chess completed games: {completed}/'
                f'{"infinite" if target_count == -1 else target_count}, '
                f'rank_protection_exits_pending='
                f'{rank_protection_exits_remaining}'
            )

            # “再来一局”只用于保段位的两次快速退出。正常对局即使还
            # 有运行次数，也仍返回大厅，再由原大厅开局流程开始下一场。
            if rank_protection_exits_remaining > 0:
                if datetime.now() - self.start_time >= self.limit_time:
                    logger.info(
                        'Chess task time reached; '
                        'skip rank-protection restart and return to lobby'
                    )
                    self.return_to_chess_lobby()
                    break
                next_game_already_started = (
                    self._restart_chess_game_from_result()
                )
                continue

            self.return_to_chess_lobby()

            # 鼬乐币总数只在大厅可读；普通对局回到大厅后先核对，再
            # 决定是否继续下一场。保段位两局一旦开始则连续执行完毕。
            if coin_full_exit:
                self.screenshot()
                if self._coin_is_full():
                    logger.info(
                        'Stop Chess task after game: coin reached 600/600'
                    )
                    coin_limit_reached = True
                    break

        logger.info(
            f'Chess task loop finished: completed={completed}, '
            f'target={target_count}, coin_full_exit={coin_full_exit}, '
            f'rank_protection={rank_protection}'
        )
        if coin_limit_reached:
            self.set_next_run_next_monday(
                task='Chess', scheduler=self.config.chess.scheduler,
            )
        else:
            self.set_next_run(task='Chess', success=True, finish=True)
        raise TaskEnd('Chess')

    def run_one_game(self) -> int | None:
        """运行一局，停在结算流程并返回 OCR 得到的实际名次。"""
        self._start_chess_game()
        self._run_round_loop()
        rank = getattr(self, '_last_game_rank', None)
        record_chess_game_end(self, rank)
        if isinstance(rank, int) and 1 <= rank <= 8:
            logger.info(f'Chess game ended: 第{rank}名')
            return rank
        logger.warning(
            f'Chess game ended: result-page rank OCR unavailable [{rank}]'
        )
        return None

    def run_one_round(self, round_no: int) -> int | None:
        """执行一个回目：回合开始 -> 备 -> 战/鬼/待 -> 等待新回合。"""
        self._current_round_no = int(round_no)
        logger.debug(f'Chess round {round_no}')
        phase = 'await_preparation'
        preparation_done = False
        next_round_candidate = None
        next_round_confirmed = 0
        unknown_since = None
        battle_economy_done = False
        battle_hand_cleanup_done = False
        battle_soul_equip_done = False
        hyakki_round_seen = False
        hyakki_lineup_checked = False

        while True:
            self.device.stuck_record_clear()
            if self._refresh_round_state_screenshot():
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue
            if self._finish_chess_game_after_markers_missing(
                f'round_{round_no}'
            ):
                return None
            if getattr(self, '_rank_protection_exit_requested', False):
                logger.info(
                    'Chess rank protection: actively exit this game; '
                    'the game will not count toward completed runs'
                )
                if self.exit_chess_battle(return_to_lobby=False):
                    self._rank_protection_exit_succeeded = True
                    return None
                logger.warning(
                    'Chess rank-protection exit was unavailable; '
                    'retry on the next state refresh'
                )
            observed_round = self._read_round_number()
            mode = self._read_chess_mode()

            round_transition_pending = False
            if observed_round is not None and observed_round != round_no:
                if observed_round == next_round_candidate:
                    next_round_confirmed += 1
                else:
                    next_round_candidate = observed_round
                    next_round_confirmed = 1
                round_transition_pending = True
                if next_round_confirmed >= self.ROUND_CONFIRM_FRAMES:
                    if hyakki_round_seen and not hyakki_lineup_checked:
                        self._reconcile_lineup_after_hyakki_round(
                            next_round_no=observed_round,
                        )
                        hyakki_lineup_checked = True
                    logger.debug(
                        f'Chess round boundary confirmed: {round_no} -> '
                        f'{observed_round}, phase={phase}, '
                        f'preparation_done={preparation_done}'
                    )
                    return observed_round
            else:
                next_round_candidate = None
                next_round_confirmed = 0

            # 回目数字第一次变化时暂停所有旧回目动作，等待第二帧确认。
            if round_transition_pending:
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue

            in_game = mode is not None or self._is_in_chess_game()
            if in_game:
                unknown_since = None
            elif unknown_since is None:
                unknown_since = time.monotonic()
            elif time.monotonic() - unknown_since >= self.UNKNOWN_STATE_TIMEOUT:
                raise GameStuckError(
                    f'Chess: lost all markers during round {round_no}'
                )

            if mode in ('战', '鬼', '待'):
                if mode == '鬼':
                    hyakki_round_seen = True
                if mode == '战':
                    if not battle_hand_cleanup_done:
                        battle_hand_cleanup_done = (
                            self._handle_battle_sell_stage()
                        )
                    # 战阶段必须先完成非体系卡清理，再进入刷新升级。
                    # 若卖卡过程中阶段发生变化，本回目不再启动经济循环。
                    if (
                        battle_hand_cleanup_done
                        and not battle_economy_done
                        and self._read_chess_mode() == '战'
                    ):
                        self._run_battle_economy_until_budget_limit()
                        battle_economy_done = True
                    if (
                        not battle_soul_equip_done
                        and self._read_chess_mode() == '战'
                    ):
                        battle_soul_equip_done = self._equip_battle_souls()
                    self._handle_passive_stage('战')
                else:
                    self._handle_passive_stage(mode)
                if phase == 'await_preparation':
                    preparation_done = True
                    phase = 'await_battle_end'
                    logger.warning(
                        f'Chess round {round_no}: resumed in passive mode '
                        f'{mode}; treat preparation as already passed'
                    )

            elif mode == '备':
                # 符咒面板是当前备阶段的高优先级中断事件。选完后不推进
                # phase/preparation_count；下一轮循环会把它当作新的同阶段备，
                # 从上式神、上御魂的起点重新执行。
                if self.appear(self.I_SELECT_GRIGRI):
                    logger.debug('Chess preparation interrupted by grigri selection')
                    self.select_grigri()
                    continue

                if phase == 'await_preparation':
                    # 回合开始先独立购买一次：开商店、扫商店、买目标。
                    # 15 秒保护只约束后面的升级/刷新循环，不影响这次买卡。
                    if self._run_preparation_turn():
                        preparation_done = True
                        phase = 'await_battle'
                        logger.debug(
                            f'Chess round {round_no}: preparation '
                            'complete; wait for 战/鬼/待'
                        )

            interval = (
                3 * self.SLOW_POLL_INTERVAL
                if mode == '鬼'
                else self.SLOW_POLL_INTERVAL
            )
            time.sleep(interval)

    def _run_round_loop(self) -> None:
        """运行单局回目循环；Chess 自行持续刷新通用卡死计时。"""
        device = self.device
        device.stuck_record_clear()
        missing = object()
        previous = getattr(device, '_time_critical_clicks', missing)
        device._time_critical_clicks = True
        try:
            self._run_game_by_rounds_without_device_stuck_timeout()
        finally:
            if previous is missing:
                del device._time_critical_clicks
            else:
                device._time_critical_clicks = previous
            device.stuck_record_clear()

    def _equip_known_preparation_souls(self, max_actions: int = 2) -> bool:
        """Give both gear families a first opportunity before shop purchases."""
        if not self._is_preparation_mode():
            return False
        remaining = self._read_remaining_time()
        work = getattr(self, '_preparation_work_deadline', None)
        if (remaining is None or remaining < 8
                or (work is not None and time.monotonic() + 6 >= work)):
            return False
        device = self.device
        context = self._experience_context()
        if (context[2] != '备' or getattr(device, '_handling_invitation', False)
                or getattr(device, '_await_recovery_frame', False)):
            return False
        # Discovery creates the concrete equipment cards. Give it the same
        # priority, one persistent single-input event at a time.
        if self._discover_cards_guarded(max_actions=1):
            return True
        if self.device is not device or self._experience_context() != context:
            return False
        names = set(getattr(self, '_board_lineup_names', set())) & set(self.shikigami_deploy_positions)
        equipped = self._equip_preparation_batch(names)
        if equipped is not None:
            return bool(equipped)
        # Alternate even when the first scan is empty or too slow. Otherwise a
        # successful/slow soul pass can starve emblems in every preparation.
        state = getattr(self, '_preparation_gear_priority', None)
        first = state[1] if state and state[0] == context[0] else 'emblem'
        self._preparation_gear_priority = (context[0], 'soul' if first == 'emblem' else 'emblem')
        order = ('emblem', 'soul') if first == 'emblem' else ('soul', 'emblem')
        progress = False
        for family in order:
            if (self.device is not device or self._experience_context() != context
                    or getattr(device, '_handling_invitation', False)
                    or not self._is_preparation_mode()):
                return False
            remaining = self._read_remaining_time()
            if (remaining is None or remaining < 8
                    or (work is not None and time.monotonic() + 6 >= work)):
                return False
            if family == 'emblem':
                if not names:
                    continue
                equipped = self.equip_emblems_from_hand(names, max_actions=1)
            else:
                equipped = self.equip_souls_from_hand(names, max_actions=max_actions)
            progress = progress or bool(equipped)
            if max_actions == 1 and equipped:
                return True
        return progress

    def _run_priority_equipment(self) -> bool:
        """Drain confirmed gear progress before buying, with bounded retries."""
        device = self.device
        context = self._experience_context()
        for _ in range(8):
            remaining = self._read_remaining_time()
            work = getattr(self, '_preparation_work_deadline', None)
            if (self.device is not device or self._experience_context() != context
                    or context[2] != '备' or not self._is_preparation_mode()
                    or getattr(device, '_handling_invitation', False)
                    or self.appear(self.I_SELECT_GRIGRI)
                    or self._discover_choices() or self.appear(self.I_USE_SOUL)
                    or remaining is None or remaining < 8
                    or (work is not None and time.monotonic() + 6 >= work)):
                return False
            progressed = self._equip_known_preparation_souls(max_actions=1)
            if (self.device is not device or self._experience_context() != context
                    or not self._is_preparation_mode()
                    or getattr(device, '_handling_invitation', False)
                    or self.appear(self.I_SELECT_GRIGRI)
                    or self._discover_choices() or self.appear(self.I_USE_SOUL)):
                return False
            remaining = self._read_remaining_time()
            if (remaining is None or remaining < 8
                    or (work is not None and time.monotonic() + 6 >= work)):
                return False
            if not progressed:
                return True  # No currently actionable progress; unknown locks stay.
            self.screenshot()
        logger.info('Chess priority equipment capped at 8 passes; defer purchases')
        return False

    def _run_later_equipment_opportunity(self, round_no: int) -> None:
        """A later preparation window may equip without replaying the turn."""
        device = self.device
        context = self._experience_context()
        if context[1:3] != (round_no, '备') or context[0] <= 0:
            return
        previous = getattr(device, 'image_frame_id', None)
        remaining = None
        for _ in range(2):
            self.screenshot()
            frame = getattr(device, 'image_frame_id', None)
            if (self.device is not device or frame is None or frame == previous
                    or self._experience_context() != context
                    or getattr(device.image, 'shape', ()) != (720, 1280, 3)
                    or getattr(device, '_handling_invitation', False)
                    or self.appear(self.I_SELECT_GRIGRI)
                    or self._discover_choices() or self.appear(self.I_USE_SOUL)):
                return
            remaining = self._read_remaining_time()
            if (remaining is None or remaining < 6
                    or self.device is not device
                    or getattr(device, 'image_frame_id', None) != frame
                    or self._experience_context() != context):
                return
            previous = frame
        # Only equipment gets a short current-window budget. Preserve the
        # original preparation/economy deadline, including missing attributes.
        names = ('_preparation_work_round', '_preparation_work_deadline')
        prior = {name: (name in self.__dict__, self.__dict__.get(name)) for name in names}
        try:
            self._preparation_work_round = round_no
            self._preparation_work_deadline = time.monotonic() + min(24, remaining - 2)
            self._equip_known_preparation_souls()
        finally:
            for name, (existed, value) in prior.items():
                if existed:
                    setattr(self, name, value)
                else:
                    self.__dict__.pop(name, None)

    def _buy_visible_lineup_before_economy(self) -> bool:
        """经济开销前先买一轮阵容卡；商店收起时先点开再买。

        买卡需求不因商店收起而跳过：``purchase_lineup_cards_once`` 内部
        会先确保商店展开（点击钱袋）再扫描购买。
        """
        context = self._experience_context()
        pending = getattr(self, '_refresh_pending', None)
        if (pending and pending['key'][:2] == context[:2]):
            return False  # Never interfere with an unresolved refresh receipt.
        if not self._is_purchase_allowed():
            return False
        # 策略头接管点（默认关闭）：模型高置信要求别的动作族时改做那件，
        # 否则照常购买。接管失败一律回落到这行购买。
        if self._chess_control_takeover('buy'):
            return True
        self.purchase_lineup_cards_once()
        return True  # Attempted only; the purchase method owns its real receipt.

    def _log_prep_event(self, key: str, message: str) -> None:
        """备窗诊断日志：同一 (回合, 事件键) 只记一次，避免刷屏。"""
        round_no = getattr(self, '_preparation_work_round', None)
        stamp = (round_no, key)
        seen = getattr(self, '_prep_event_logged', None)
        if seen is None:
            seen = set()
            self._prep_event_logged = seen
        if stamp in seen and len(seen) < 120:
            return
        seen.add(stamp)
        logger.info(f'Chess prep[{round_no}] {message}')

    def _run_preparation_turn(self) -> bool:
        """Give owned gear first access to preparation, then buy and deploy."""
        self._preparation_work_deadline = None
        self._economy_purchase_attempted = False
        self.screenshot()
        mode = self._read_chess_mode()
        if mode != '备' or not self._is_preparation_mode():
            self._log_prep_event(
                'entry-off',
                f'turn rejected: preparation mode off (mode={mode!r})',
            )
            return False
        self._preparation_work_round = self._read_round_number()
        if self._preparation_work_round is None:
            self._log_prep_event(
                'round-none', 'turn abort: round number unreadable'
            )
            return False
        remaining = self._read_remaining_time()
        if remaining is None or remaining < 8:
            self._log_prep_event('short-window',
                                 f'turn deferred: remaining={remaining}')
            return False
        self._preparation_work_deadline = time.monotonic() + (remaining - 2)
        self._preparation_economy_deadline = self._preparation_work_deadline
        self._log_prep_event(
            'entry',
            f'turn start: mode={mode!r}, remaining={remaining}, '
            f'hand_queued={getattr(self, "_economy_pending", None)!s}',
        )
        # Existing gear must get a real preparation target before buying and
        # economy can consume the window. Recheck the fresh context afterwards.
        entry_device = self.device
        entry_context = self._experience_context()
        entry_invitation = getattr(entry_device, '_accepted_invitation_generation', 0)
        self._equip_known_preparation_souls(max_actions=1)
        self.screenshot()
        if (self.device is not entry_device
                or self._experience_context() != entry_context
                or getattr(entry_device, '_accepted_invitation_generation', 0) != entry_invitation
                or getattr(entry_device, '_handling_invitation', False)
                or not self._is_preparation_mode()):
            return False
        upgrade_ready = self._run_priority_upgrade(battle_mode=False)
        if not self._is_preparation_mode():
            return False
        # Owned units and equipment get the closed board before buying cards.
        self.deploy_shikigami_from_hand()
        gear_ready = self._run_priority_equipment()
        if not self._is_preparation_mode():
            return False
        if upgrade_ready and gear_ready:
            self._buy_visible_lineup_before_economy()
            if not self._is_preparation_mode():
                return False
            self._run_preparation_economy_until_time_limit()
        if not self._is_preparation_mode():
            return False
        # 经济循环吃掉大半备窗且商店处于打开状态；在备窗末段再给
        # 一次上阵机会，避免开局那次关店确认被打断后整回合零部署。
        if self._is_preparation_mode():
            self.deploy_shikigami_from_hand()
        # 经济循环期间买进/系统发放的御魂与纹章，全部晚于回合开头的
        # 两次装备 pass；若不在备窗末段补扫一遍，它们会滞留手牌直到
        # 购买腾位触发紧急清扫。实时语义：只要备阶段未结束就逐张装。
        if self._is_preparation_mode():
            self._equip_known_preparation_souls()
        # 未确认的购牌不阻断已有棋子的装配机会。
        self.screenshot()
        remaining = self._read_remaining_time()
        pending_refresh = getattr(self, '_refresh_pending', None)
        current_key = (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                       self._read_round_number(), self._read_chess_mode(),
                       getattr(self.device, '_escape_generation', 0))
        if (upgrade_ready and gear_ready and self._is_preparation_mode() and remaining is not None and remaining >= 20
                and not self._economy_purchase_attempted
                and not (pending_refresh and pending_refresh['key'] == current_key)
                and time.monotonic() + 8 < self._preparation_economy_deadline):
            self.purchase_lineup_cards_once()
        if not self._is_preparation_mode():
            return False
        return self._handle_preparation_stage(1)

    def _handle_preparation(self) -> bool:
        if self.appear(self.I_SELECT_GRIGRI):
            self.select_grigri()
            return False
        if not self._is_preparation_mode():
            return False
        self._equip_known_preparation_souls()
        self.deploy_shikigami_from_hand()
        if not self._is_preparation_mode():
            return False
        names = set(getattr(self, '_board_lineup_names', set())) & set(self.shikigami_deploy_positions)
        self.equip_souls_from_hand(names)
        return self._is_preparation_mode()

    def _economy_cleanup_ready(self, mode: str) -> bool:
        self.screenshot()
        if self._read_chess_mode() != mode:
            return False
        remaining = self._read_remaining_time()
        if remaining is None or remaining < 16:
            return False
        if mode == '备':
            work = getattr(self, '_preparation_economy_deadline', None)
            if (not self._is_preparation_mode()
                    or (work is not None and time.monotonic() + 16 >= work)):
                return False
        return True

    def _run_preparation_economy_until_time_limit(self) -> None:
        """备阶段升级/刷新循环：仅这部分受剩余时间限制。"""
        if not self._is_preparation_mode():
            return

        self._schedule_economy_cycle()
        _prep_econ_attempts = 0
        while getattr(self, '_economy_pending', False):
            _prep_econ_attempts += 1
            if _prep_econ_attempts > 40:
                logger.info('Chess preparation economy loop capped at 40 attempts')
                return
            if not self._is_preparation_mode():
                return
            if self.appear(self.I_SELECT_GRIGRI):
                return
            # 只有升级/刷新循环受剩余时间限制；第二套布局从第一套阶段
            # 框读取倒计时，第一套布局使用独立 now_time 区域。
            remaining = self._read_remaining_time()
            if remaining is None:
                # 倒计时 OCR 偶发读空；沿用备窗「保底运行时间」思路，在已知
                # 截止前继续推进升级/刷新，避免一帧读空就整段跳过（不升级）。
                budget = getattr(self, '_preparation_economy_deadline', None)
                if budget is not None and time.monotonic() >= budget:
                    logger.info(
                        'Stop Chess preparation upgrade/refresh loop: '
                        'remaining_time=None past deadline; give up'
                    )
                    return
                # 读空但未超截止：本批继续，下一轮再校验
            elif remaining < 8:
                logger.info(
                    'Stop Chess preparation upgrade/refresh loop: '
                    f'remaining_time={remaining}; require 8s for confirmation'
                )
                return
            budget = getattr(self, '_preparation_economy_deadline', None)
            if budget is not None and time.monotonic() + 8 >= budget:
                return
            result = self._run_economy_atomic_batch(battle_mode=False)
            if result in ('complete', 'blocked'):
                # 备阶经济结束时也清一次非体系卡，为跨回合的 roll 与
                # 升阶腾手位；剩余时间不足 16 秒则让位给收尾动作。
                if self._economy_cleanup_ready('备'):
                    sold = self.cleanup_non_lineup_hand_cards(
                        allowed_modes=('备',),
                    )
                    if sold:
                        logger.info(
                            'Chess preparation cleanup sold non-lineup '
                            f'cards: {sold}'
                        )
                return
            self.screenshot()

    def _run_priority_upgrade(self, battle_mode: bool = False) -> bool:
        """Finish affordable experience before any ordinary shop purchase."""
        device = self.device
        context = self._experience_context()
        mode = '战' if battle_mode else '备'

        def valid():
            return (self.device is device and context[2] == mode
                    and self._experience_context() == context
                    and not getattr(device, '_handling_invitation', False)
                    and not getattr(device, '_await_recovery_frame', False)
                    and not self.appear(self.I_SELECT_GRIGRI)
                    and not self._discover_choices() and not self.appear(self.I_USE_SOUL))

        if not valid():
            return False
        self._schedule_economy_cycle()
        for _ in range(32):
            remaining = self._read_remaining_time()
            budgets = [getattr(self, name, None) for name in
                       ('_preparation_work_deadline', '_preparation_economy_deadline')] if not battle_mode else []
            if (not valid() or remaining is None or remaining < 8
                    or any(value is not None and time.monotonic() + 8 >= value for value in budgets)):
                return False
            result = self._run_economy_atomic_batch(
                battle_mode=battle_mode, priority_only=True)
            if not valid() or result == 'blocked':
                return False
            if result == 'complete':
                return True
            self.screenshot()
        logger.info('Chess priority upgrade capped at 32 confirmed batches; defer purchases')
        return False

    def _run_battle_economy_until_budget_limit(self) -> None:
        """战阶段先尝试升级，再买当前体系卡并续跑经济，并受 15 秒保护。"""
        if self._read_chess_mode() != '战':
            return
        if self._read_chess_mode() != '战':
            return
        self._schedule_economy_cycle()
        current_shop_purchased = False
        batches = 0
        starting_level = self._read_level()
        context = self._experience_context()
        device = self.device
        # 战经济的每个原子动作都可能耗时数十秒；登记回目上下文，让
        # 商店开关/购买/升级在新回目或备阶段出现时立即中止，把状态机
        # 还给下一回目的备窗口。
        self._battle_economy_round = (
            self._read_round_number()
            or getattr(self, '_current_round_no', None)
        )
        try:
            if not self._run_priority_upgrade(battle_mode=True):
                return
            current_shop_purchased = self._buy_visible_lineup_before_economy()
            if self.device is not device or self._experience_context() != context:
                return
            while (
                self._read_chess_mode() == '战'
                and getattr(self, '_economy_pending', False)
            ):
                if batches > 60:
                    logger.info('Chess battle economy loop capped at 60 batches')
                    return
                if self.device is not device or self._experience_context() != context:
                    return
                remaining = self._read_remaining_time()
                if remaining is None:
                    # 同备窗：读空时给有限次重试继续升级，而非立即放弃。
                    if batches >= 16:
                        logger.info(
                            'Stop Chess battle upgrade/refresh loop: '
                            'remaining_time=None after retries; give up'
                        )
                        return
                elif remaining < 8:
                    logger.info(
                        'Stop Chess battle upgrade/refresh loop: '
                        f'remaining_time={remaining}; require 8s for confirmation'
                    )
                    return
                result = self._run_economy_atomic_batch(battle_mode=True)
                batches += 1
                # An experience batch confirms one purchase, not a whole level.
                # Keep this level's purchases together before scanning/buying cards.
                level = self._read_level()
                if (result == 'blocked' or self.device is not device
                        or self._experience_context() != context):
                    return
                upgrading = (starting_level is not None and level is not None
                             and level == starting_level
                             and level < self._lineup_final_level()
                             and result == 'pending')
                if upgrading:
                    if batches >= 32:
                        return  # Bounded even if a dependency reports false progress.
                    self.screenshot()
                    continue
                if getattr(self, '_economy_purchase_attempted', False):
                    current_shop_purchased = True
                if not current_shop_purchased:
                    current_shop_purchased = True
                    self.screenshot()
                    remaining = self._read_remaining_time()
                    pending_refresh = getattr(self, '_refresh_pending', None)
                    current_key = (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                                   self._read_round_number(), self._read_chess_mode(),
                                   getattr(self.device, '_escape_generation', 0))
                    if pending_refresh and pending_refresh['key'] == current_key:
                        return
                    if self._read_chess_mode() == '战' and remaining is not None and remaining >= 25:
                        if self.purchase_lineup_cards_once() is None:
                            return
                if result in ('complete', 'blocked'):
                    if self._economy_cleanup_ready('战'):
                        # roll/购买循环结束时即清一次手牌：非体系卡
                        # 长期压位是“搜出同名三星却买不进”的直接瓶颈。
                        sold = self.cleanup_non_lineup_hand_cards(
                            allowed_modes=('战',),
                        )
                        if sold:
                            logger.info(
                                'Chess battle cleanup sold non-lineup '
                                f'cards: {sold}'
                            )
                    return
                if batches >= 2:
                    # 兜底清卡：与批次收尾一起把手位还给下一轮 roll。
                    if self._economy_cleanup_ready('战'):
                        sold = self.cleanup_non_lineup_hand_cards(
                            allowed_modes=('战',),
                        )
                        if sold:
                            logger.info(
                                'Chess battle cleanup sold non-lineup '
                                f'cards: {sold}'
                            )
                    return  # Yield to cleanup and the round-state observer.
                self.screenshot()
        finally:
            self._battle_economy_round = None

    def _handle_preparation_stage(self, stage_index: int) -> bool:
        """执行一次完整备阶段；卖卡已移至独立的战阶段环节。"""
        logger.debug(f'Chess preparation stage {stage_index}/2')
        return self._handle_preparation() and self._is_preparation_mode()

    def _handle_battle_sell_stage(self) -> bool:
        """战阶段独立卖卡：持续清理杂卡和纹章，直到确认手牌干净。"""
        if self._read_chess_mode() != '战':
            return False
        logger.debug('Chess battle hand-card cleanup')
        sold = self.cleanup_non_lineup_hand_cards(allowed_modes=('战',))
        logger.debug(f'Chess battle hand-card cleanup complete: sold={sold}')
        return self._read_chess_mode() == '战'

    def _equip_battle_souls(self) -> bool:
        """战阶段补装手牌御魂与纹章；手牌干净或反复无进展才算 done。

        备阶段经常被上一回目的收尾动作吞掉，手里的御魂/纹章会一直装
        不上。战阶段商店与手牌仍可操作，因此补一次装配窗口；式神阵亡、
        技能特效遮挡等导致的失败由装配链路的次数上限兜底。
        返回 True 表示手牌中已无待装御魂/纹章（或已连续多轮无进展，
        避免占用战回合状态机）；返回 False 时状态机会在下一轮继续调
        用本 pass，实现"手牌里有御魂/纹章就装到没有为止"。
        """
        self.screenshot()
        if self._read_chess_mode() != '战':
            return False
        round_no = self._read_round_number()
        if round_no is None:
            return False
        remaining = self._read_remaining_time()
        if remaining is None or remaining < 10:
            logger.debug(
                f'Skip Chess battle soul equip: remaining_time={remaining}'
            )
            return False
        fields = ('_battle_soul_equip_round', '_battle_soul_equip_context',
                  '_battle_soul_equip_device', '_battle_soul_equip_deadline')
        prior = {name: (name in self.__dict__, self.__dict__.get(name)) for name in fields}
        self._battle_soul_equip_round = round_no
        self._battle_soul_equip_context = self._experience_context()
        self._battle_soul_equip_device = self.device
        self._battle_soul_equip_deadline = time.monotonic() + min(24, remaining - 2)
        try:
            if not self._ensure_shop_closed(allowed_modes=('战',)):
                return False
            target_context = self._soul_slot_context()
            ready = self._battle_soul_targets_ready(target_context)
            if ready is not True:
                if ready is False:
                    # 战局棋盘动画期间首帧常无稳定落子目标；多探几帧再放弃，
                    # 避免手里御魂/纹章永远装不上的「不安装御魂」问题。
                    for _probe in range(3):
                        self.screenshot()
                        target_context = self._soul_slot_context()
                        ready = self._battle_soul_targets_ready(target_context)
                        if ready is True:
                            break
                        if ready is None:
                            break  # 上下文漂移，交给状态机重观察
                    if ready is not True:
                        logger.info('Chess battle equipment deferred to preparation: '
                                    'no trusted stationary target; gear retained')
                        return True  # Deferred this battle, never equipped/sold.
                else:
                    return False  # Context drift must be observed by the state loop.
            names = (
                set(getattr(self, '_board_lineup_names', set()))
                & set(self.shikigami_deploy_positions)
            )
            equipped = self.equip_souls_from_hand(names, max_actions=3)
            emblems = self.equip_emblems_from_hand(names, max_actions=3)
            logger.info(
                f'Chess battle equip pass complete: '
                f'souls={equipped}, emblems={emblems}'
            )
        finally:
            for name, (existed, value) in prior.items():
                if existed:
                    setattr(self, name, value)
                else:
                    self.__dict__.pop(name, None)
        # 实时语义：pass 结束后重新观察手牌。仍有御魂/纹章说明刚才
        # 的装配没能运走它们（目标棋子受限、确认不满等），返回 False
        # 让战回合状态机在下一轮继续调本 pass，直到手牌装干净为止。
        self.screenshot()
        souls_left = self._soul_hand_cards()
        emblems_left = self._recognized_emblem_hand_cards()
        if not souls_left and not emblems_left:
            return True
        key = (
            getattr(getattr(self, 'chess_state', None), 'game_number', 0),
            round_no,
        )
        state = getattr(self, '_battle_equip_pass_state', None)
        if not state or state['key'] != key:
            state = self._battle_equip_pass_state = {'key': key, 'count': 0}
        state['count'] += 1
        if state['count'] >= 5:
            logger.warning(
                'Chess battle equip passes exhausted this round; accept '
                f'hand leftovers (souls={len(souls_left)}, '
                f'emblems={len(emblems_left)})'
            )
            return True
        logger.info(
            'Chess battle equip pass leaves cards in hand: '
            f'souls={len(souls_left)}, emblems={len(emblems_left)}; '
            f'pass={state["count"]}/5'
        )
        return False  # This bounded pass ran; individual items own their receipts.

    def _handle_passive_stage(self, mode: str) -> bool:
        """战、鬼、待阶段只等待，不主动改变商店状态。"""
        return mode in ('战', '鬼', '待')

    def _handle_battle_economy(self) -> str:
        """卖卡完成后，在战阶段续跑一个尚未完成的经济原子动作。"""
        if self._read_chess_mode() != '战':
            return 'blocked'
        if not getattr(self, '_economy_pending', False):
            return 'complete'
        logger.debug(
            'Chess battle economy continuation: '
            f'state={self._economy_step_state}'
        )
        self._battle_economy_round = (
            self._read_round_number()
            or getattr(self, '_current_round_no', None)
        )
        try:
            return self._run_economy_atomic_batch(battle_mode=True)
        finally:
            self._battle_economy_round = None

    def _handle_round_end(self) -> bool:
        """在下一次可用的备阶段补做系统卡回收、上阵和御魂。"""
        if not getattr(self, '_formation_pending', False):
            return True
        if not self._is_preparation_mode():
            return False

        logger.debug('Chess pending system-card recall')
        if not self._ensure_shop_closed():
            return False
        if not self.recall_all_board_cards():
            return False
        time.sleep(self.ACTION_SETTLE_INTERVAL)
        self.screenshot()
        if not self._is_preparation_mode():
            return False
        # 回收之后先恢复阵容，再允许经济操作。
        logger.debug('Chess immediate redeploy after pending recall')
        if not self._handle_preparation():
            return False

        self._formation_pending = False
        logger.debug('Chess pending formation recovery completed')
        return True

    def _refresh_round_state_screenshot(self) -> bool:
        """刷新回目状态截图；选符咒出现时必须优先处理完毕。"""
        self.screenshot()
        if not self.appear(self.I_SELECT_GRIGRI):
            return False
        logger.info(
            'Chess round-state refresh interrupted by grigri selection; '
            'resolve grigri before reading round and mode'
        )
        self.select_grigri()
        self.screenshot()
        return True

    def _finish_chess_game_after_markers_missing(
        self,
        context: str,
    ) -> bool:
        """两个局内标志连续三帧消失后，等待结算页并读取实际名次。"""
        if self._is_in_chess_game():
            return False

        for frame in range(2, self.GAME_END_CONFIRM_FRAMES + 1):
            time.sleep(2 * self.SLOW_POLL_INTERVAL)
            self.device.stuck_record_clear()
            self.screenshot()
            if self._is_in_chess_game():
                logger.debug(
                    'Chess game-end confirmation cancelled: '
                    f'in-game marker recovered at frame={frame}, '
                    f'context={context}'
                )
                return False

        logger.info(
            'Chess game end detected: all in-game markers absent for '
            f'{self.GAME_END_CONFIRM_FRAMES} frames, context={context}'
        )
        deadline = time.monotonic() + self.GAME_OVER_WAIT_TIMEOUT
        # Full-screen art (loading, victory cinematics) hides both the in-game
        # markers and the game-over page; give it one bounded grace period.
        grace_left = 2
        while True:
            while time.monotonic() < deadline:
                self.device.stuck_record_clear()
                if self._is_in_chess_game():
                    logger.info(
                        'Chess game-end wait cancelled: in-game marker recovered; '
                        f'reset missing-frame count, context={context}'
                    )
                    return False
                if self.appear(self.I_GAME_OVER_1) or self.appear(self.I_GAME_OVER_2):
                    rank, raw = self._read_game_rank()
                    self._last_game_rank = rank
                    if rank is None:
                        logger.warning(
                            f'Chess game-over rank OCR invalid: [{raw}]'
                        )
                    else:
                        logger.info(
                            f'Chess game-over rank OCR: [{raw}] -> 第{rank}名'
                        )
                    return True
                time.sleep(2 * self.SLOW_POLL_INTERVAL)
                self.screenshot()
            if grace_left <= 0:
                break
            from tasks.GameUi.screen_transition import identify_screen_transition
            identity = identify_screen_transition(self)
            if identity is None:
                break
            grace_left -= 1
            deadline = time.monotonic() + 30.0
            logger.warning(
                f'Chess game-over wait extended by full-screen {identity} artwork; '
                f'{grace_left} grace left, context={context}'
            )

        raise GameStuckError(
            'Chess: all in-game markers disappeared, but I_GAME_OVER did not '
            f'appear within {self.GAME_OVER_WAIT_TIMEOUT:.0f}s'
        )

    def _restart_chess_game_from_result(self) -> bool:
        """推进到排名页并点击“再来一局”；回到大厅时返回 False。"""
        logger.debug('Chess result flow: restart from rank page')
        self._chess_share_advancing = False
        deadline = time.monotonic() + self.CHESS_EXIT_TIMEOUT
        exit_clicked = False
        share_seen = False
        safe_clicks = 0
        next_safe_click_at = 0.0
        fallback_exit_at = time.monotonic() + 1.5

        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()

            if self._advance_chess_result_stage():
                exit_clicked = True
                share_seen = True
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            if self.appear(self.I_RESTART_AGAIN):
                for attempt in range(
                    1,
                    self.ACTION_ICON_MAX_ATTEMPTS + 1,
                ):
                    self.device.click_record_remove(self.I_RESTART_AGAIN)
                    self.click(self.I_RESTART_AGAIN)
                    if self._wait_chess_action_state(
                        lambda: not self.appear(self.I_RESTART_AGAIN)
                    ):
                        logger.info(
                            'Chess restart-again clicked from rank page: '
                            f'attempt={attempt}/'
                            f'{self.ACTION_ICON_MAX_ATTEMPTS}'
                        )
                        return True
                    logger.warning(
                        'Chess restart-again remained visible after click: '
                        f'attempt={attempt}/'
                        f'{self.ACTION_ICON_MAX_ATTEMPTS}'
                    )
                raise GameStuckError(
                    'Chess: failed to start next game from rank page '
                    'after 3 attempts'
                )

            if self.appear(self.I_CHECK_CHESS):
                logger.warning(
                    'Chess result flow reached lobby before restart-again; '
                    'start the next game from lobby instead'
                )
                return False

            # 已到排名页但按钮仍在动画中时只等待，不执行安全区点击，
            # 避免误触左侧“返回大厅”。
            if self.appear(self.I_CHECK_CHESS_RANK):
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            if not exit_clicked:
                if self.appear(self.I_CHESS_EXIT_TO_LOBBY):
                    self.appear_then_click(
                        self.I_CHESS_EXIT_TO_LOBBY,
                        interval=1.5,
                    )
                    exit_clicked = True
                    time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                    continue
                if self.appear(self.I_CHESS_EXIT_TO_LOBBY_2):
                    self.appear_then_click(
                        self.I_CHESS_EXIT_TO_LOBBY_2,
                        interval=1.5,
                    )
                    exit_clicked = True
                    time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                    continue
                if self.appear(ChessAssets.I_SHARE):
                    exit_clicked = True
                    share_seen = True
                    continue
                if time.monotonic() >= fallback_exit_at:
                    logger.warning(
                        'Chess result flow missed return image before '
                        'restart; click fixed return area'
                    )
                    self.click(self.I_CHESS_EXIT_TO_LOBBY)
                    exit_clicked = True
                    time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                    continue
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            if not share_seen and self.appear(ChessAssets.I_SHARE):
                share_seen = True

            now = time.monotonic()
            if share_seen and now >= next_safe_click_at:
                from tasks.GameUi.default_pages import random_click
                self.click(random_click(), interval=1.5)
                safe_clicks += 1
                next_safe_click_at = now + 1.5
            time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)

        raise GameStuckError(
            'Chess: restart-again did not appear within '
            f'{self.CHESS_EXIT_TIMEOUT:.0f}s, safe_clicks={safe_clicks}'
        )

    def _wait_for_round_start(self) -> int | None:
        """等待稳定回目数字；返回 None 表示本局已经结算。"""
        candidate = None
        confirmed = 0
        while True:
            self.device.stuck_record_clear()
            if self._refresh_round_state_screenshot():
                candidate = None
                confirmed = 0
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue
            if self._finish_chess_game_after_markers_missing(
                'wait_for_round_start'
            ):
                return None

            round_no = self._read_round_number()
            if round_no is not None:
                if round_no == candidate:
                    confirmed += 1
                else:
                    candidate = round_no
                    confirmed = 1
                if confirmed >= self.ROUND_CONFIRM_FRAMES:
                    return round_no
            else:
                candidate = None
                confirmed = 0
            time.sleep(self.SLOW_POLL_INTERVAL)

    def _is_in_chess_game(self) -> bool:
        """Keep established Hyakki scenes from being mistaken for settlement."""
        return (
            self.appear(self.I_OPEN_LINEUP)
            or self.appear(self.I_QUESTION_CHECK)
            or getattr(self, '_hyakki_scene_positive', lambda: False)()
        )

    def _close_chess_lobby_abnormal_page(self) -> bool:
        """关闭棋局大厅开战时偶发出现的红色返回键异常页面。"""
        if not self.appear(self.I_BACK_RED):
            return False
        logger.warning(
            'Chess start blocked by abnormal lobby page; '
            'close it with back red'
        )
        for attempt in range(1, self.ACTION_ICON_MAX_ATTEMPTS + 1):
            self.device.click_record_remove(self.I_BACK_RED)
            self.click(self.I_BACK_RED)
            if self._wait_chess_action_state(
                lambda: not self.appear(self.I_BACK_RED)
            ):
                logger.info(
                    'Chess abnormal lobby page closed; '
                    f'attempt={attempt}/{self.ACTION_ICON_MAX_ATTEMPTS}'
                )
                return True
            logger.warning(
                'Chess abnormal lobby page still visible after click: '
                f'attempt={attempt}/{self.ACTION_ICON_MAX_ATTEMPTS}, '
                f'timeout={self.ACTION_ICON_WAIT_TIMEOUT:.0f}s'
            )
        raise GameStuckError(
            'Chess: failed to close abnormal lobby page after 3 attempts'
        )

    def _wait_until_in_chess_game(
        self,
        timeout: float,
        retry_start: bool = False,
    ) -> None:
        """点击开始后依次等待匹配、加载和局内标志。"""
        deadline = time.monotonic() + timeout
        waiting_logged = False
        waiting_started_at = None
        waiting_seen = False
        matched_loading_started_at = None
        matched_loading_logged = False
        matchmaking_timeout = float(
            getattr(self, '_matchmaking_timeout_seconds', 60)
        )
        while True:
            # 匹配可能持续很久。截图本身会先检查设备卡死计时，因此必须
            # 在每次截图之前清除，不能等识别到“取消等待”后才清除。
            self.device.stuck_record_clear()
            self.screenshot()

            # Only this newly started game's local vote header may bypass
            # normal markers; global startup recovery stays unchanged.
            if (retry_start and getattr(self, '_opening_vote_expected', False)
                    and self._realm_vote_candidate_visible()
                    and self._realm_vote_options() is not None):
                if not self._handle_opening_realm_vote():
                    raise GameStuckError('Chess opening vote did not finish safely')
                self._opening_vote_handled = True
                return
            # 以阵容入口或问号图标确认真正进入棋局；商店按钮不再作为
            # 开局成功标志，避免大厅或匹配动画中的相似区域造成误判。
            if self._is_in_chess_game():
                logger.info('Chess matchmaking complete: entered battle')
                self._consecutive_matchmaking_timeouts = 0
                return

            # 极慢加载可能越过原有进入超时，并直接落到名次结算页。
            # 先完整返回大厅，再由本方法重新点击开始，避免下一次任务导航
            # 将该页当作未知页面。
            if self.chess_result_page_visible():
                logger.warning(
                    'Chess matched loading ended on result page before '
                    'in-game markers appeared; recover to lobby and retry'
                )
                self.return_to_chess_lobby()
                deadline = time.monotonic() + timeout
                waiting_logged = False
                waiting_started_at = None
                waiting_seen = False
                matched_loading_started_at = None
                matched_loading_logged = False
                continue

            if self.appear(self.I_CANCEL_WAITING):
                now = time.monotonic()
                waiting_seen = True
                matched_loading_started_at = None
                matched_loading_logged = False
                if waiting_started_at is None:
                    waiting_started_at = now
                if not waiting_logged:
                    logger.info(
                        'Chess matchmaking: waiting for other players; '
                        f'limit={matchmaking_timeout:.0f}s'
                    )
                    waiting_logged = True
                self.device.stuck_record_clear()
                if now - waiting_started_at >= matchmaking_timeout:
                    # 超时点必须使用新截图复核；标志自然消失说明已经匹配，
                    # 此时中断取消流程，转入加载等待。
                    self.device.stuck_record_clear()
                    self.screenshot()
                    if not self.appear(self.I_CANCEL_WAITING):
                        logger.info(
                            'Chess matchmaking completed while timeout exit '
                            'was being verified; abort cancellation'
                        )
                        waiting_started_at = None
                        waiting_logged = False
                        matched_loading_started_at = time.monotonic()
                        matched_loading_logged = False
                        time.sleep(self.SLOW_POLL_INTERVAL)
                        continue
                    if not self.appear_then_click(
                        self.I_CANCEL_WAITING,
                        interval=0,
                    ):
                        self.device.stuck_record_clear()
                        self.screenshot()
                        if self._is_in_chess_game():
                            logger.info(
                                'Chess entered battle while matchmaking exit '
                                'failed; abort cancellation'
                            )
                            self._consecutive_matchmaking_timeouts = 0
                            return
                        if (
                            not self.appear(self.I_CANCEL_WAITING)
                            and not self.appear(self.I_CHESS_START)
                        ):
                            logger.info(
                                'Chess matchmaking completed while exit '
                                'click failed; wait for battle loading'
                            )
                            waiting_started_at = None
                            waiting_logged = False
                            matched_loading_started_at = time.monotonic()
                            matched_loading_logged = False
                            time.sleep(self.SLOW_POLL_INTERVAL)
                            continue
                        if self.appear(self.I_CANCEL_WAITING):
                            time.sleep(self.SLOW_POLL_INTERVAL)
                            continue
                        logger.info(
                            'Chess matchmaking exit completed before click; '
                            'retry from lobby'
                        )

                    # 点击取消后再次确认实际结果。仍显示取消按钮表示退出失败；
                    # 未回大厅则是匹配成功与退出动作发生竞态。
                    time.sleep(self.ACTION_SETTLE_INTERVAL)
                    self.device.stuck_record_clear()
                    self.screenshot()
                    if self._is_in_chess_game():
                        logger.info(
                            'Chess entered battle during matchmaking exit; '
                            'abort cancellation'
                        )
                        self._consecutive_matchmaking_timeouts = 0
                        return
                    if self.appear(self.I_CANCEL_WAITING):
                        logger.warning(
                            'Chess matchmaking exit was not completed; retry'
                        )
                        continue
                    if not self.appear(self.I_CHESS_START):
                        logger.info(
                            'Chess matchmaking marker disappeared without '
                            'returning to lobby; treat as matched and wait '
                            'for battle loading'
                        )
                        waiting_started_at = None
                        waiting_logged = False
                        matched_loading_started_at = time.monotonic()
                        matched_loading_logged = False
                        time.sleep(self.SLOW_POLL_INTERVAL)
                        continue
                    self._consecutive_matchmaking_timeouts += 1
                    logger.warning(
                        'Chess matchmaking timeout: '
                        f'{self._consecutive_matchmaking_timeouts}/3, '
                        f'limit={matchmaking_timeout:.0f}s'
                    )
                    if self._consecutive_matchmaking_timeouts >= 3:
                        logger.warning('Chess matchmaking: 等待过多，结束任务')
                        self.set_next_run(
                            task='Chess',
                            success=False,
                            finish=True,
                        )
                        raise TaskEnd('Chess: 等待过多')
                    waiting_started_at = None
                    waiting_logged = False
                    waiting_seen = False
                    deadline = now + timeout
                    time.sleep(self.ACTION_SETTLE_INTERVAL)
                    continue
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue

            waiting_started_at = None
            waiting_logged = False

            if (
                retry_start
                and self.appear(self.I_BACK_RED)
                and self._close_chess_lobby_abnormal_page()
            ):
                self.device.stuck_record_clear()
                deadline = time.monotonic() + timeout
                waiting_seen = False
                matched_loading_started_at = None
                matched_loading_logged = False
                continue

            if retry_start and self.appear(self.I_CHESS_START):
                waiting_seen = False
                matched_loading_started_at = None
                matched_loading_logged = False
                if self.appear_then_click(
                    self.I_CHESS_START,
                    interval=2 * self.SLOW_POLL_INTERVAL,
                ):
                    self.device.stuck_record_clear()
                    deadline = time.monotonic() + timeout

            # 只有确实见过取消匹配按钮、且它未经脚本取消便自然消失，
            # 才进入“已匹配加载”状态。此时不再使用 GAME_ENTER_TIMEOUT，
            # 防止加载中 100% 尚未切入棋局就被当作报错。
            if waiting_seen:
                now = time.monotonic()
                if matched_loading_started_at is None:
                    matched_loading_started_at = now
                    # 已自然离开等待队列，说明本轮匹配成功；此前的排队
                    # 超时不再属于连续超时。
                    self._consecutive_matchmaking_timeouts = 0
                if not matched_loading_logged:
                    logger.info(
                        'Chess matchmaking complete: waiting for battle '
                        'loading; '
                        f'limit={self.MATCHED_LOADING_TIMEOUT:.0f}s'
                    )
                    matched_loading_logged = True
                if (
                    now - matched_loading_started_at
                    >= self.MATCHED_LOADING_TIMEOUT
                ):
                    raise GameStuckError(
                        'Chess: matched successfully, but loading did not '
                        'reach battle or result page within '
                        f'{self.MATCHED_LOADING_TIMEOUT:.0f}s'
                    )
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue

            if time.monotonic() >= deadline:
                raise GameStuckError(
                    'Chess: timeout waiting for in-game markers'
                )
            time.sleep(self.SLOW_POLL_INTERVAL)

    def _start_chess_game(self) -> None:
        """从棋局大厅开战，确认进入局内后直接开始回合流程。"""
        logger.debug('Chess game start')
        # 式神本局属性：(守护之印, 御魂1, 御魂2)。
        # 守护之印不占普通御魂槽，三个属性均允许为空。
        self._board_shikigami_attributes = {}
        self._board_lineup_names = set()
        self._board_actual_positions = {}
        self._player_deployed_positions = set()
        self._arakawa_goldfish_current_position = None
        self._board_special_units = {}
        self._last_game_rank = None
        self._reset_economy_state()
        self._reset_game_recommendations()
        strategy = self.get_lineup_strategy()
        logger.debug(
            'Reset Chess per-game state: '
            f'lineup={strategy["key"]} ({strategy["display_name"]})'
        )
        self._opening_vote_expected = True
        self._opening_vote_handled = False
        try:
            self._wait_until_in_chess_game(
                timeout=self.GAME_ENTER_TIMEOUT,
                retry_start=True,
            )
        finally:
            self._opening_vote_expected = False
        if not self._opening_vote_handled and not self._handle_opening_realm_vote():
            raise GameStuckError('Chess opening realm vote did not reach a confirmed board')
        if not self._apply_game_recommended_lineup():
            raise GameStuckError('Chess game recommendation was not applied and closed safely')
        logger.debug('Chess opening configuration confirmed; start round loop')

    def _recover_interrupted_chess_game(self) -> bool:
        """仅在任务启动时清理上次脚本中断后遗留的棋局。"""
        self.screenshot()

        # 已在大厅时无需恢复。
        if self.appear(self.I_CHECK_CHESS):
            return False

        # 上次可能已经进入结算、分享或排名阶段，直接继续既有返回流程。
        if self.chess_result_flow_visible():
            logger.debug('Chess startup recovery: unfinished result flow detected')
            self.return_to_chess_lobby()
            return True

        # 启动恢复属于全局页面判断，只允许使用 c_open_lineup.png 或
        # c_question_check.png。
        # chess_mode OCR 仅供已确认在局内后的回目状态机使用，不能拿来
        # 判断全局页面，否则庭院等页面中的任意非空误识别都会触发退出。
        if not self._is_in_chess_game():
            return False

        logger.warning(
            'Chess startup recovery: interrupted in-game state detected '
            'by I_OPEN_LINEUP or I_QUESTION_CHECK'
        )
        if not self.exit_chess_battle():
            raise GameStuckError(
                'Chess: interrupted game detected but active exit was unavailable'
            )
        return True

    def _run_game_by_rounds_without_device_stuck_timeout(self) -> None:
        """单局协调器：逐个调用单回目函数，直至完成结算返回。"""
        round_no = self._wait_for_round_start()
        while round_no is not None:
            round_no = self.run_one_round(round_no)


class ScriptTask(ChessStateLoopMixin, ChessLegacyScriptTask):
    """正式 Chess 入口：状态驱动回合循环复用原有执行动作。"""
