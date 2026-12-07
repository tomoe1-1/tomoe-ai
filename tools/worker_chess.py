"""Run ChessPro match(es) in the confirmed, isolated model worker using saved ChessConfig."""
import json
import os
from pathlib import Path
import re
import time

from chess_pro import AUTO_LINEUP, BOT_MATCH_ACTION_LIMIT, MATCH_TIME_LIMIT_S
from chess_pro.catalog import PLAYBOOKS, resolve_chess_runtime_config
from chess_pro.device import ActionLimitReached, StopRequested, Tomoe1Device
from chess_pro.runner import LiveChessRunner
from chess_pro.vision import ChessVision
from standalone.profiles import all_profiles
from worker_terminal import execute_worker


def _infer_mumu_instance(serial: str, prof: dict) -> int | None:
    for key in ('mumu_instance', 'vm_index'):
        raw = prof.get(key)
        if raw is not None and str(raw).strip() != '':
            try:
                val = int(str(raw).strip())
                if val >= 0:
                    return val
            except ValueError:
                pass
    # Standard MuMu 12/15 ADB ports: 16384 + 32 * vm_index (0 -> 16384, 1 -> 16416, 2 -> 16448, ...)
    m = re.fullmatch(r'127\.0\.0\.1:(\d+)', str(serial or '').strip())
    if m:
        port = int(m.group(1))
        if port >= 16384 and (port - 16384) % 32 == 0:
            idx = (port - 16384) // 32
            if 0 <= idx <= 64:
                return idx
    return None


def _resolve_profile_device_spec(profile_name: str, oas_repo) -> dict:
    clean = str(profile_name or 'tomoe1').strip() or 'tomoe1'
    profs = all_profiles(include_mumu_discovery=False, include_ld_discovery=False)
    prof = dict(profs.get(clean) or {})
    if not prof:
        profs_full = all_profiles()
        prof = dict(profs_full.get(clean) or {})

    # Fallback / supplement from oas_embedded/config/{profile}.json
    oas_dev = {}
    try:
        if oas_repo:
            cfg_file = Path(oas_repo) / 'config' / f'{clean}.json'
            if cfg_file.is_file():
                raw = json.loads(cfg_file.read_text(encoding='utf-8-sig'))
                oas_dev = ((raw or {}).get('script') or {}).get('device') or {}
    except Exception:
        oas_dev = {}

    serial = str(prof.get('serial') or oas_dev.get('serial') or '').strip()
    if not serial or serial.lower() == 'auto':
        raise ValueError(f'实例 {clean} 未配置有效的模拟器 ADB 地址，请先在模拟器管理中配置后重试')

    provider = str(prof.get('provider') or '').strip().lower()
    label_hint = f"{prof.get('label', '')} {oas_dev.get('emulatorinfo_name', '')} {oas_dev.get('emulatorinfo_path', '')}".lower()
    if not provider:
        if 'ldplayer' in label_hint or 'leidian' in label_hint or serial.startswith('emulator-'):
            provider = 'ldplayer'
        elif 'mumu' in label_hint or _infer_mumu_instance(serial, prof) is not None:
            provider = 'mumu'
        else:
            provider = 'adb'

    mumu_instance = _infer_mumu_instance(serial, prof) if provider == 'mumu' else None
    mumu_root = str(prof.get('mumu_root') or '').strip() or None
    if not mumu_root and provider == 'mumu':
        emu_path = str(oas_dev.get('emulatorinfo_path') or '').strip()
        if emu_path:
            p = Path(emu_path)
            cand = p.parent.parent if p.is_file() else p
            if cand.is_dir():
                mumu_root = str(cand)

    adb_path = str(prof.get('adb') or '').strip() or None
    if adb_path and adb_path.lower() in ('auto', 'bundled'):
        adb_path = None

    return {
        'profile': clean,
        'serial': serial,
        'provider': provider,
        'instance': mumu_instance,
        'mumu_root': Path(mumu_root) if mumu_root else None,
        'use_nemu_input': bool(provider == 'mumu' and mumu_instance is not None),
        'adb_path': adb_path,
    }


class ChessMatch:
    def __init__(self, args, sink):
        self.args = args
        self.sink = sink
        self.vision = None
        self.runtime_cfg = None
        self.device_spec = None

    def prepare(self):
        args = self.args
        if args.task != 'Chess':
            raise ValueError('百鬼棋局执行器仅适用于 Chess 任务')
        if args.chess_lineup != AUTO_LINEUP and args.chess_lineup not in PLAYBOOKS:
            raise ValueError('未知的百鬼棋局阵容')
        if not 1 <= args.max_actions <= BOT_MATCH_ACTION_LIMIT:
            raise ValueError('无效的百鬼棋局动作上限')
        self.device_spec = _resolve_profile_device_spec(args.config, getattr(args, 'oas', None))
        self.runtime_cfg = resolve_chess_runtime_config(
            profile=args.config,
            oas_repo=getattr(args, 'oas', None),
            lineup_override=args.chess_lineup,
        )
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
        cfg = self.runtime_cfg or resolve_chess_runtime_config(
            profile=self.args.config,
            oas_repo=getattr(self.args, 'oas', None),
            lineup_override=self.args.chess_lineup,
        )
        dev_spec = self.device_spec or _resolve_profile_device_spec(self.args.config, getattr(self.args, 'oas', None))
        requested_lineup = str(cfg.get('lineup') or self.args.chess_lineup or AUTO_LINEUP)
        policy_mode = str(cfg.get('policy_mode') or 'hybrid')
        stop_goal = str(cfg.get('stop_goal') or 'none')
        realm_vote = str(cfg.get('realm_vote') or 'auto')
        auto_refresh_grigri = bool(cfg.get('auto_refresh_grigri', True))
        use_recommended_badge = bool(cfg.get('use_recommended_badge', False))
        run_count = int(cfg.get('run_count', 1))
        limit_time_s = float(max(60, int(cfg.get('limit_time_seconds', MATCH_TIME_LIMIT_S))))
        matchmaking_timeout_s = float(max(15, int(cfg.get('matchmaking_timeout_seconds', 90))))

        # Non-tomoe1 callers in older UI builds cap max_actions at 100, which would starve a full match;
        # scale real match budgets (>=15) to full match capacity while honoring small bounded test budgets.
        eff_max_actions = int(max_actions)
        if eff_max_actions >= 15:
            games_mult = 10 if run_count < 0 else max(1, min(run_count, 10))
            eff_max_actions = max(eff_max_actions, BOT_MATCH_ACTION_LIMIT * games_mult)

        self.sink({
            'type': 'start',
            'engine': 'chess_pro',
            'serial': dev_spec['serial'],
            'provider': dev_spec['provider'],
            'requested_lineup': requested_lineup,
            'policy_mode': policy_mode,
            'stop_goal': stop_goal,
            'realm_vote': realm_vote,
            'auto_refresh_grigri': auto_refresh_grigri,
            'use_recommended_badge': use_recommended_badge,
            'run_count': run_count,
            'limit_time_seconds': int(limit_time_s),
            'matchmaking_timeout_seconds': int(matchmaking_timeout_s),
            'ts': time.time(),
        })
        stats = {
            'engine': 'chess_pro',
            'task_completed': False,
            'serial': dev_spec['serial'],
            'policy_mode': policy_mode,
            'stop_goal': stop_goal,
            'realm_vote': realm_vote,
            'games_target': run_count,
            'games_played': 0,
            'ranks': [],
        }

        def selected(key):
            lineup = {'chess_lineup': key, 'chess_lineup_name': PLAYBOOKS[key].display_name}
            stats.update(lineup)
            self.sink({'type': 'chess_lineup_selected', **lineup, 'ts': time.time()})

        t0 = time.monotonic()
        with Tomoe1Device(
            serial=dev_spec['serial'],
            instance=dev_spec['instance'],
            mumu_root=dev_spec['mumu_root'],
            stop_file=self.args.stop,
            use_nemu_input=dev_spec['use_nemu_input'],
            max_actions=eff_max_actions,
            allow_any_device=True,
            profile_name=dev_spec['profile'],
            adb_path=dev_spec['adb_path'],
        ) as device:
            try:
                device.check_stop()
                device.calibrate_color_order()
                runner = LiveChessRunner(
                    device,
                    self.vision,
                    debug_shots=False,
                    device_leased=True,
                    target_top2=(stop_goal == 'top2'),
                )
                last_game = None
                goal_reached = False
                game_idx = 0
                while True:
                    if run_count > 0 and game_idx >= run_count:
                        break
                    elapsed = time.monotonic() - t0
                    remaining_s = limit_time_s - elapsed
                    if game_idx > 0 and remaining_s < 90.0:
                        break
                    device.check_stop()
                    game = runner.play_single_game(
                        requested_lineup,
                        use_recommended_badge=use_recommended_badge,
                        policy_mode=policy_mode,
                        max_duration_s=max(60.0, remaining_s),
                        on_lineup_selected=selected,
                        realm_vote=realm_vote,
                        auto_refresh_grigri=auto_refresh_grigri,
                        matchmaking_timeout_s=matchmaking_timeout_s,
                    )
                    last_game = game
                    game_idx += 1
                    stats['games_played'] = game_idx
                    rank = game.get('rank')
                    if type(rank) is int and 1 <= rank <= 8:
                        stats['ranks'].append(rank)
                        stats['best_rank'] = min(stats['ranks'])
                    stats.update(
                        chess_rank=rank,
                        chess_rounds=game.get('max_round'),
                        chess_game_id=game.get('game_id'),
                        rank_screenshot=game.get('rank_screenshot'),
                    )
                    if not game.get('rank_screenshot'):
                        break
                    if stop_goal == 'first' and rank == 1:
                        goal_reached = True
                        break
                    if stop_goal == 'top2' and rank in (1, 2):
                        goal_reached = True
                        break
                    if run_count > 0 and game_idx >= run_count:
                        break
                    time.sleep(1.5)

                if last_game is not None and last_game.get('rank_screenshot'):
                    courtyard = runner.return_to_courtyard()
                    stats['courtyard_verified'] = courtyard
                    if courtyard:
                        stats['page'] = 'page_main'
                    rank = last_game.get('rank')
                    if 'chess_lineup' not in stats:
                        stats['reason'] = 'chess_lineup_unconfirmed'
                    elif type(rank) is int and 1 <= rank <= 8:
                        stats['task_completed'] = courtyard
                        if goal_reached:
                            stats['goal_reached'] = True
                        stats['reason'] = 'chess_completed' if courtyard else 'chess_courtyard_unconfirmed'
                    else:
                        stats['reason'] = 'chess_rank_unconfirmed'
                else:
                    dur = float((last_game or {}).get('duration_s') or 0.0)
                    stats['reason'] = (
                        'chess_match_timeout' if dur >= limit_time_s or (time.monotonic() - t0) >= limit_time_s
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
