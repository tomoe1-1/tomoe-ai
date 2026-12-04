"""Worker terminal bookkeeping. No game/navigation imports or device inputs.

The original LiveRunner stays frozen. Its real OAS object can be passed to a
bounded registered-edge cleanup adapter by the authorized parent-worker path.
Legacy callers without that binding retain an explicit not_bound diagnostic.
"""
from copy import deepcopy
import math
import time


def _timestamp(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def execute_worker(args, stop_event, sink, *, startup, runner_factory, clock=time.time,
                   cleanup_factory=None, dependency_service='oas_image'):
    """Run the existing task once and write one worker-terminal done.

    Inner runner done events are retained verbatim except for terminal=False;
    they remain evidence, but are not the worker's post-run terminal receipt.
    This never creates game completion/skip certificates. When supplied, the
    guarded cleanup callback runs before the one worker-terminal receipt.
    Factories are explicit test seams; main supplies the original real imports.
    """
    started = clock()
    run_id = args.events.parent.name
    phase = 'before_start'
    page = {}
    stats = {}
    runner = None

    def stopped():
        # Check synchronously as well as the original 200ms monitor: an existing
        # STOP must prevent device construction, even before its thread wakes.
        try:
            value = stop_event.is_set() or args.stop.exists()
        except OSError:
            stop_event.set()
            return True
        if value:
            stop_event.set()
        return bool(value)

    def runner_sink(event):
        event = deepcopy(event)
        if event.get('type') == 'action':
            page.update(page=event.get('page'), last_confidence=event.get('conf'),
                        page_observed_at=_timestamp(event.get('ts')),
                        page_provenance='last_action_not_terminal_observation')
        if event.get('type') == 'done':
            event['terminal'] = False
        sink(event)

    try:
        if stopped():
            stats = {'actions': 0, 'reason': 'user_stop_before_start'}
        else:
            phase = 'dependency'
            startup()
            sink({'type': 'dependency_ready', 'service': dependency_service, 'ts': clock()})
            if stopped():
                stats = {'actions': 0, 'reason': 'user_stop_before_runner'}
            elif args.preflight_only:
                stats = {'actions': 0, 'reason': 'preflight_only'}
            else:
                phase = 'runner'
                runner = runner_factory(args.task, args.oas, args.config,
                                        sink=runner_sink, stop_event=stop_event)
                if stopped():
                    stats = {'actions': 0, 'reason': 'user_stop_before_run'}
                else:
                    result = runner.run(max_actions=args.max_actions)
                    if not isinstance(result, dict):
                        raise TypeError('LiveRunner.run did not return stats')
                    stats = deepcopy(result)
    except (KeyboardInterrupt, SystemExit) as exc:
        stop_event.set()
        if isinstance(exc, SystemExit):
            code = getattr(exc, 'code', None)
            detail = f'SystemExit({code})' if code not in (None, '') else 'SystemExit'
        else:
            detail = type(exc).__name__
        stats = {'reason': 'interrupted', 'error': detail}
        raise
    except Exception as exc:
        # Do not manufacture actions=0 after runner construction/run failed:
        # input may already have happened. Preserve any inner done evidence.
        stats = {'reason': 'dependency_unavailable' if phase == 'dependency' else 'worker_exception',
                 'error': f'{type(exc).__name__}: {exc}'}
        if phase in ('before_start', 'dependency'):
            stats['actions'] = 0
    finally:
        if stats.get('reason') in ('stopped','interrupted','user_stop'):
            stop_event.set()
        was_stopped = stopped()
        finished = clock()
        stats.update(page)
        if stats.get('reason') == 'abstain' and stats.get('page') == 'page_login':
            stats['blocking_reason'] = '当前停在登录页，现有模型没有登录动作；请进入游戏后重试。未执行游戏输入。'
        stats['worker_context'] = {'run_id': run_id, 'task': args.task, 'config': args.config,
                                   'started': started, 'finished': finished,
                                   'user_stop_observed': was_stopped,
                                   'certificate_issued': False}
        no_runner = phase != 'runner' or stats.get('reason') == 'preflight_only'
        stats['cleanup'] = {
            'state': 'user_stop' if was_stopped else ('not_applicable' if no_runner else 'not_bound'),
            'reason': ('停止优先，不为退出继续输入' if was_stopped else
                       ('未构造任务执行器；不声称已经返回庭院' if no_runner else
                        '尚缺现有LiveRunner到合法导航注册层的真实对接')),
            'attempted': False, 'actions': 0, 'at_courtyard': None,
            'certificate_issued': False,
        }
        if runner is not None and cleanup_factory is not None and not was_stopped:
            try:
                stats['cleanup'] = cleanup_factory(runner, finished, stopped)
            except Exception as exc:
                stats['cleanup'] = {'state':'cleanup_error','error':str(exc),
                                    'certificate_issued':False,'at_courtyard':None}
        finished = clock() # terminal is AFTER the same worker's bounded cleanup
        stats['worker_context']['finished'] = finished
        stats['worker_context']['user_stop_observed'] = stopped()
        sink({'type': 'done', 'terminal': True, 'stats': stats, 'ts': finished})
    return stats
