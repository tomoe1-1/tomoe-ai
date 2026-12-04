"""Run one ChessPro match in the confirmed, isolated model worker."""
import os
import time

from chess_pro import AUTO_LINEUP, BOT_MATCH_ACTION_LIMIT, BOT_PROFILE, MATCH_TIME_LIMIT_S
from chess_pro.catalog import PLAYBOOKS
from chess_pro.device import ALLOWED_INSTANCE, ALLOWED_SERIAL, ActionLimitReached, StopRequested, Tomoe1Device
from chess_pro.runner import LiveChessRunner
from chess_pro.vision import ChessVision
from standalone.profiles import all_profiles
from worker_terminal import execute_worker


class ChessMatch:
    def __init__(self, args, sink):
        self.args = args
        self.sink = sink
        self.vision = None

    def prepare(self):
        args = self.args
        if args.task != 'Chess' or args.config != BOT_PROFILE:
            raise ValueError(f'阵容选择仅适用于 {BOT_PROFILE} 的百鬼棋局')
        if args.chess_lineup != AUTO_LINEUP and args.chess_lineup not in PLAYBOOKS:
            raise ValueError('未知的百鬼棋局阵容')
        if not 1 <= args.max_actions <= BOT_MATCH_ACTION_LIMIT:
            raise ValueError('无效的百鬼棋局动作上限')
        profile = all_profiles(include_mumu_discovery=False)[BOT_PROFILE]
        if (profile['serial'] != ALLOWED_SERIAL
                or int(profile.get('mumu_instance', ALLOWED_INSTANCE)) != ALLOWED_INSTANCE):
            raise ValueError('百鬼棋局执行器与 tomoe1 模拟器的配置不一致')
        if not getattr(args, 'preflight_only', False) and os.environ.get('TOMOE_AUTO_LAUNCH_GAME', '1').strip().lower() not in ('0', 'false', 'no'):
            from server.emulator_manager import ensure_ready as ensure_emulator_and_game
            ens = ensure_emulator_and_game(
                args.config,
                launch_emulator=True,
                launch_game=True,
            )
            first_res = (ens.get('results') or [{}])[0] if isinstance(ens, dict) else {}
            self.sink({
                'type': 'emulator_game_ready',
                'config': args.config,
                'ok': bool(ens.get('ok')),
                'serial': first_res.get('serial'),
                'vm_index': first_res.get('vm_index'),
                'emulator_launched': bool(first_res.get('emulator_launched')),
                'game_launched': bool(first_res.get('game_launched')),
                'game_package': first_res.get('game_package'),
                'game_state': first_res.get('game_state'),
                'error': ens.get('error'),
                'ts': time.time(),
            })
            if not ens.get('ok'):
                raise RuntimeError(f"模拟器或阴阳师游戏未就绪（{args.config}）：{ens.get('error') or '未知错误'}")
        self.vision = ChessVision()

    def run(self, *, max_actions):
        self.sink({'type': 'start', 'engine': 'chess_pro',
                   'requested_lineup': self.args.chess_lineup, 'ts': time.time()})
        stats = {'engine': 'chess_pro', 'task_completed': False}

        def selected(key):
            lineup = {'chess_lineup': key, 'chess_lineup_name': PLAYBOOKS[key].display_name}
            stats.update(lineup)
            self.sink({'type': 'chess_lineup_selected', **lineup, 'ts': time.time()})

        with Tomoe1Device(stop_file=self.args.stop, max_actions=max_actions) as device:
            try:
                device.check_stop()
                device.calibrate_color_order()
                runner = LiveChessRunner(device, self.vision, debug_shots=False, device_leased=True)
                game = runner.play_single_game(self.args.chess_lineup, on_lineup_selected=selected)
                rank = game['rank']
                stats.update(chess_rank=rank, chess_rounds=game['max_round'],
                             chess_game_id=game['game_id'], rank_screenshot=game['rank_screenshot'])
                if game['rank_screenshot']:
                    courtyard = runner.return_to_courtyard()
                    stats['courtyard_verified'] = courtyard
                    if courtyard:
                        stats['page'] = 'page_main'
                    if 'chess_lineup' not in stats:
                        stats['reason'] = 'chess_lineup_unconfirmed'
                    elif type(rank) is int and 1 <= rank <= 8:
                        stats['task_completed'] = courtyard
                        stats['reason'] = 'chess_completed' if courtyard else 'chess_courtyard_unconfirmed'
                    else:
                        stats['reason'] = 'chess_rank_unconfirmed'
                else:
                    stats['reason'] = (
                        'chess_match_timeout' if game['duration_s'] >= MATCH_TIME_LIMIT_S
                        else 'chess_rank_unconfirmed'
                    )
            except StopRequested:
                stats['reason'] = 'user_stop'
            except ActionLimitReached:
                stats['reason'] = 'budget_exhausted'
            stats['actions'] = device.actions
        return stats


def run_chess_worker(args, stop_event, sink):
    match = ChessMatch(args, sink)
    return execute_worker(
        args, stop_event, sink, startup=match.prepare,
        runner_factory=lambda *_args, **_kwargs: match, dependency_service='chess_pro',
    )
