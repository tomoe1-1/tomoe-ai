"""Chess 状态驱动回合循环：沿用原动作，集中观察与单局状态。"""

import time

from module.exception import GameStuckError
from module.logger import logger
from module.tomoe_trace import (record_chess_decision, record_chess_game_start,
                                record_chess_tactical, trace_enabled)
from tasks.Chess.runtime.decision import ChessAction, decide_round
from tasks.Chess.runtime.events import ChessEventKind, ChessEventMonitor
from tasks.Chess.runtime.state import ChessGameState
from tasks.Chess.runtime.hyakki_draft import ChessHyakkiDraftMixin


class ChessStateLoopMixin(ChessHyakkiDraftMixin):
    def __init__(self, config, device) -> None:
        self.chess_state = ChessGameState()
        self.chess_events = ChessEventMonitor()
        super().__init__(config=config, device=device)

    def _refresh_economy_observation(self, budget_seconds: float = 1.0) -> None:
        """Telemetry uses observations made by business readers; no extra OCR."""
        return

    def _record_observation(self, **values) -> None:
        image = getattr(self.device, 'image', None)
        if image is not None:
            frame_id = getattr(self.device, 'image_frame_id', None)
            self.chess_state.observe(frame_id or id(image), **values)

    def _read_round_number(self) -> int | None:
        value = super()._read_round_number()
        self._record_observation(round_no=value)
        return value

    def _read_chess_mode(self) -> str | None:
        value = super()._read_chess_mode()
        self._record_observation(mode=value)
        return value

    def _read_level(self) -> int | None:
        value = super()._read_level()
        self._record_observation(level=value)
        return value

    def _read_shop_gold(self) -> int | None:
        value = super()._read_shop_gold()
        self._record_observation(gold=value)
        return value

    def _read_remaining_time(self) -> int | None:
        value = super()._read_remaining_time()
        self._record_observation(remaining_seconds=value)
        return value

    def _is_in_chess_game(self) -> bool:
        # Capture the short-lived own-turn prompt before any scene loot OCR.
        self._hyakki_note_turn_prompt()
        value = super()._is_in_chess_game()
        if not value:
            value = self._hyakki_turn_image(self.device.image, require_unlocked=False) is not None
        self._record_observation(in_game=value)
        return value

    def _shop_refresh_marker_visible(self) -> bool:
        value = super()._shop_refresh_marker_visible()
        self._record_observation(shop_refresh_visible=value)
        return value

    def _read_game_rank(self) -> tuple[int | None, str]:
        value, raw = super()._read_game_rank()
        self._record_observation(game_rank=value)
        return value, raw

    def _start_chess_game(self) -> None:
        self.chess_state.begin_game()
        self.chess_events.reset()
        logger.info(f'Chess state: begin game {self.chess_state.game_number}')
        record_chess_game_start(self)
        super()._start_chess_game()

    def _publish_chess_events(self, *, decision=None,
                              grigri_visible=False, game_ended=False):
        events = self.chess_events.collect(
            self.chess_state.observation,
            decision=decision,
            grigri_visible=grigri_visible,
            game_ended=game_ended,
        )
        for event in events:
            logger.debug(
                f'Chess event: {event.kind.value}, '
                f'round={event.round_no}, mode={event.mode}, '
                f'frame={event.frame_id}'
            )
        return events

    def _select_grigri_and_check_lineup(self) -> bool:
        """选符咒确认关闭后，按当前棋盘画面核对上阵名单。"""
        if not self.select_grigri():
            return False
        deadline = time.monotonic() + 5
        current_round = None
        while time.monotonic() < deadline:
            self.screenshot()
            current_round = self._read_round_number()
            if current_round is not None and self._read_chess_mode() == '备':
                break
            time.sleep(self.SLOW_POLL_INTERVAL)
        else:
            logger.warning(
                'Skip post-grigri lineup check: preparation board not '
                'confirmed within 5 seconds'
            )
            return True
        if current_round in self.BOSS_CHALLENGE_ROUNDS:
            logger.info(
                'Skip post-grigri lineup check during boss round: '
                f'round={current_round}'
            )
            return True
        logger.info(f'Chess post-grigri lineup check: round={current_round}')
        self._chess_hyakki_pending = dict(
            game=self.chess_state.game_number, round=current_round - 1)
        self._reconcile_hyakki_board_guarded()
        return True

    def _prepare_board_observation(self, round_no: int) -> bool:
        """Defer optional reconciliation without spending the gear window."""
        started = time.monotonic()
        device = self.device
        context = self._experience_context()

        def valid():
            return (self.device is device and context[0] > 0
                    and context[1:3] == (round_no, '备')
                    and self._experience_context() == context
                    and getattr(device.image, 'shape', ()) == (720, 1280, 3)
                    and not getattr(device, '_handling_invitation', False)
                    and not getattr(device, '_await_recovery_frame', False)
                    and not self.appear(self.I_SELECT_GRIGRI)
                    and not self._discover_choices() and not self.appear(self.I_USE_SOUL))

        if not valid():
            return False
        pending = getattr(self, '_chess_hyakki_pending', None)
        if not pending:
            return True
        if pending['game'] != context[0] or round_no in self.BOSS_CHALLENGE_ROUNDS:
            return self._reconcile_hyakki_board_guarded(scope_guard=valid) and valid()
        if round_no <= pending['round']:
            return False
        # No tracked names means no named lineup can need removal. Equipment
        # on system units still requires its own fresh occupied-slot checks.
        if not getattr(self, '_board_lineup_names', set()):
            self._chess_hyakki_pending = None
            return valid()
        remaining = self._read_remaining_time()
        if not valid():
            return False
        if pending.get('checked_round') != round_no:
            pending['checked_round'] = round_no
            pending['deadline'] = started + min(4, max(0, (remaining or 0) - 20))
        # Opening/closing the shop belongs to the actual action. An optional
        # read-only check must not repeatedly toggle it before every PREPARE.
        closed = self._reconcile_shop_closed_visual()
        if not valid():
            return False
        if (remaining is None or remaining < 20 or closed is not True
                or time.monotonic() >= pending['deadline']):
            return True  # Keep unresolved observation; never claim completion.
        return self._reconcile_hyakki_board_guarded(scope_guard=valid) and valid()

    def run_one_round(self, round_no: int) -> int | None:
        """观察→决策→同步执行；原动作及优先级不变。"""
        progress = self.chess_state.begin_round(round_no)
        self._current_round_no = int(round_no)
        logger.debug(f'Chess round {round_no}')

        while True:
            self.device.stuck_record_clear()
            self.screenshot()
            if self.appear(self.I_SELECT_GRIGRI):
                self._record_observation(grigri_visible=True)
                self._publish_chess_events(grigri_visible=True)
                logger.info(
                    'Chess round-state refresh interrupted by grigri selection; '
                    'resolve grigri before reading round and mode'
                )
                self._select_grigri_and_check_lineup()
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue
            self._record_observation(grigri_visible=False)
            if not self._discover_choices() and self._finish_chess_game_after_markers_missing(
                f'round_{round_no}'
            ):
                self._publish_chess_events(game_ended=True)
                return None
            if self._resume_discover_event_if_needed():
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue
            if getattr(self, '_rank_protection_exit_requested', False):
                logger.info(
                    'Chess rank protection: actively exit this game; '
                    'the game will not count toward completed runs'
                )
                if self.exit_chess_battle(return_to_lobby=False):
                    self._rank_protection_exit_succeeded = True
                    self._publish_chess_events(game_ended=True)
                    return None
                logger.warning(
                    'Chess rank-protection exit was unavailable; '
                    'retry on the next state refresh'
                )
            observed_round = self._read_round_number()
            mode = self._read_chess_mode()
            round_transition_pending = (
                observed_round is not None and observed_round != round_no
            )
            # 首帧回目变化时立即冻结旧回目的后续检测和动作。
            in_game = True if round_transition_pending else (
                mode is not None or self._is_in_chess_game()
            )
            grigri_visible = (
                self.appear(self.I_SELECT_GRIGRI)
                if not round_transition_pending and mode == '备'
                else False
            )
            # A late realm result may be read only while the opening is idle;
            # never spend an actionable preparation/battle window on full OCR.
            observer = getattr(self, '_observe_chess_realm_result', None)
            now = time.monotonic()
            if (callable(observer) and round_no <= 1 and mode in (None, '待')
                    and getattr(self, '_chess_realm_confirmed', None) is None
                    and now >= getattr(self, '_realm_result_observe_after', 0)):
                self._realm_result_observe_after = now + 5
                observer()
            # Telemetry: enrich the observation with the real economy numbers
            # (level/gold/remaining/board) before the decision is traced, so a
            # specialist model can learn from the actual board position.
            self._refresh_economy_observation()
            self._record_observation(
                in_game=in_game, grigri_visible=grigri_visible,
            )
            decision = decide_round(
                self.chess_state.observation,
                progress,
                now=time.monotonic(),
                confirm_frames=self.ROUND_CONFIRM_FRAMES,
                unknown_timeout=self.UNKNOWN_STATE_TIMEOUT,
                in_game=in_game,
                grigri_visible=grigri_visible,
            )
            progress = decision.progress
            self.chess_state.round = progress
            _trace_key = (
                round_no, progress.phase, progress.preparation_done,
                decision.action.name,
            )
            if getattr(self, '_decision_trace_last', None) != _trace_key:
                self._decision_trace_last = _trace_key
                logger.info(
                    f'Chess decision: round={round_no}, mode={mode!r}, '
                    f'phase={progress.phase}, '
                    f'prep_done={progress.preparation_done}, '
                    f'action={decision.action.name}'
                )
                record_chess_decision(
                    self, round_no, mode, progress, decision.action.name,
                )
            self.chess_state.round = progress
            events = self._publish_chess_events(
                decision=decision, grigri_visible=grigri_visible,
            )

            if any(event.kind is ChessEventKind.ROUND_CONFIRMED for event in events):
                logger.debug(
                    f'Chess round boundary confirmed: {round_no} -> '
                    f'{observed_round}, phase={progress.phase}, '
                    f'preparation_done={progress.preparation_done}'
                )
                return observed_round

            if decision.action is ChessAction.ROUND_PENDING:
                time.sleep(self.SLOW_POLL_INTERVAL)
                continue
            if decision.action is ChessAction.LOST_MARKERS:
                raise GameStuckError(
                    f'Chess: lost all markers during round {round_no}'
                )

            if decision.action is ChessAction.RESOLVE_GRIGRI:
                logger.debug('Chess preparation interrupted by grigri selection')
                self._select_grigri_and_check_lineup()
                continue

            if decision.action in (ChessAction.BATTLE, ChessAction.PASSIVE):
                if mode == '鬼':
                    self._chess_hyakki_pending = dict(
                        game=self.chess_state.game_number, round=round_no)
                if mode == '鬼' and not progress.hyakki_round_seen:
                    progress.hyakki_round_seen = True
                    logger.info(
                        f'Chess Hyakki mode observed: round={round_no}'
                    )
                if decision.action is ChessAction.BATTLE:
                    # Give living units an equipment window before economy or
                    # cleanup can use up the battle. Unknown purchases do not
                    # prevent equipping an already owned soul.
                    if not progress.battle_soul_equip_done:
                        progress.battle_soul_equip_done = self._equip_battle_souls()
                    if (self._read_chess_mode() != '战'
                            or self._read_round_number() != round_no):
                        continue
                    # One equipment opportunity precedes potentially several
                    # level batches, so upgrading cannot starve owned gear.
                    upgrade_ready = self._run_priority_upgrade(battle_mode=True)
                    if (self._read_chess_mode() != '战'
                            or self._read_round_number() != round_no):
                        continue
                    # Upgrade before long hand cleanup; blocked input is not
                    # completion and can be revisited on the next fresh frame.
                    if (upgrade_ready and progress.battle_soul_equip_done
                            and not progress.battle_economy_done):
                        self._run_battle_economy_until_budget_limit()
                        progress.battle_economy_done = not getattr(self, '_economy_pending', False)
                    if not progress.battle_hand_cleanup_done:
                        progress.battle_hand_cleanup_done = (
                            self._handle_battle_sell_stage()
                        )
                    self._handle_passive_stage('战')
                elif mode == '鬼':
                    self._handle_hyakki_draft()
                else:
                    self._handle_passive_stage(mode)
                if progress.phase == 'await_preparation':
                    if mode == '待':
                        # 待只是回目切换的过渡帧，下一回目的备阶段可能
                        # 紧随其后；不能在此提前消耗掉本回目唯一的备。
                        logger.debug(
                            f'Chess round {round_no}: transitional 待; keep '
                            'preparation pending for the following 备'
                        )
                    elif self._confirm_preparation_burn(mode):
                        # 备窗里的一两帧“战/鬼”图标误读会直接烧掉本回
                        # 唯一的备阶段；只有连续多帧稳定读到战/鬼，才
                        # 认定备阶段真的结束。
                        progress.preparation_done = True
                        progress.phase = 'await_battle_end'
                        logger.warning(
                            f'Chess round {round_no}: resumed in passive mode '
                            f'{mode}; preparation cancelled after repeated '
                            'battle reads'
                        )
                    else:
                        logger.info(
                            f'Chess round {round_no}: battle-read while '
                            f'awaiting preparation (mode={mode}); keeping '
                            'preparation pending'
                        )

            elif decision.action is ChessAction.PREPARE:
                if not self._prepare_board_observation(round_no):
                    time.sleep(self.SLOW_POLL_INTERVAL)
                    continue
                if progress.phase == 'await_preparation':
                    if self._run_preparation_turn():
                        progress.preparation_done = True
                        progress.phase = 'await_battle'
                        logger.debug(
                            f'Chess round {round_no}: preparation '
                            'complete; wait for 战/鬼/待'
                        )

            elif (decision.action is ChessAction.WAIT and mode == '备'
                  and progress.preparation_done
                  and observed_round == round_no):
                # Preparation completion does not mean the hand stays empty.
                # Revisit later rewards without replaying deployment/economy.
                self._run_later_equipment_opportunity(round_no)

            interval = (
                0.35
                if mode == '鬼'
                else self.SLOW_POLL_INTERVAL
            )
            # 心跳：15 秒一条。若冻结发生在动作内部的截屏/点击等待，
            # 心跳停止位置即问题所在帧（配合 image_frame_id 可分辨
            # “画面停止刷新”与“逻辑原地打转”）。
            _hb_now = time.time()
            if _hb_now - getattr(self, '_chess_hb_t', 0) >= 15:
                self._chess_hb_t = _hb_now
                logger.info(
                    'Chess heartbeat: r=%s, mode=%r, phase=%s, '
                    'frame=%s, action=%s',
                    round_no, mode, progress.phase,
                    getattr(self.device, 'image_frame_id', None),
                    decision.action.name,
                )
            time.sleep(interval)


def _game_state_property(name):
    """让旧执行方法读写同一份状态，避免维护两套可变副本。"""
    return property(
        lambda self: getattr(self.chess_state, name),
        lambda self, value: setattr(self.chess_state, name, value),
    )


_GAME_STATE_FIELDS = {
    '_economy_pending': 'economy_pending',
    '_economy_step_state': 'economy_step_state',
    '_economy_sequence_level': 'economy_sequence_level',
    '_economy_sequence_index': 'economy_sequence_index',
    '_economy_battle_mode': 'economy_battle_mode',
    '_formation_pending': 'formation_pending',
    '_shop_assumed_open': 'shop_assumed_open',
    '_board_lineup_names': 'board_lineup_names',
    '_board_actual_positions': 'board_actual_positions',
    '_player_deployed_positions': 'player_deployed_positions',
    '_board_shikigami_attributes': 'board_shikigami_attributes',
    '_board_special_units': 'board_special_units',
    '_arakawa_goldfish_current_position': 'arakawa_goldfish_current_position',
    '_last_game_rank': 'last_game_rank',
}
for _legacy_name, _state_name in _GAME_STATE_FIELDS.items():
    setattr(ChessStateLoopMixin, _legacy_name, _game_state_property(_state_name))
