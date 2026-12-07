"""Goal/checkpoint controller over the EXISTING RunManager. No decision model.
Prepare is inert; every execution/retry/checkpoint requires fresh confirmation.
Unknown receipts and restarts never replay actions.

Task admission policy (server.task_scope):
- Excluded: Activity Task (限时活动), SixRealms (六道之门), GuildActivityMonitor (寮活动监控),
  and non-game system entries (GlobalGame / Script / Restart / AutoCheckinBigGod).
- Allowed: All other 43 regular tasks — certified tasks run small model directly;
  tasks lacking data run with OAS-guided LLM teacher distillation into CfC/model.
"""
import copy
import json
import threading
import time
import uuid
from pathlib import Path
from chess_pro import AUTO_LINEUP, BOT_MATCH_ACTION_LIMIT, BOT_PROFILE, MATCH_TIME_LIMIT_S
from chess_pro.catalog import PLAYBOOKS
from .completion import verify_record, capability, read_archive, BATTLE_TASKS
from .task_scope import execution_strategy, SYSTEM_NON_TASKS, EXPLICIT_EXCLUDED_TASKS, STATIC_ACTIVITY_TASKS

ACTIVE = ('running', 'stopping')
FORBIDDEN = frozenset(SYSTEM_NON_TASKS | EXPLICIT_EXCLUDED_TASKS | STATIC_ACTIVITY_TASKS)
MAX_GOAL_STEPS = 64


def classify(rec, verification=None):
    verification = verification or verify_record(rec, expected_id=rec.get('id'), expected_task=rec.get('task'))
    issues = verification.get('issues', [])
    if rec.get('status') in ACTIVE and issues == ['execution_active']:
        return ('pausing' if rec['status'] == 'stopping' else 'running', '等待执行器真实终态回执')
    if verification.get('can_advance') is True:
        return 'completed', verification['reason']
    if verification['state'] == 'failed':
        return 'failed', verification['reason']
    if issues == ['bounded_attempt_ended']:
        return 'paused', verification['reason']
    return 'needs_verification', verification['reason']


class Missions:
    def __init__(self, manager, rows, oas, path, archive_root=None):
        self.manager, self.rows, self.oas, self.path = manager, rows, oas, Path(path)
        self.archive_root = Path(archive_root) if archive_root is not None else Path(__file__).resolve().parents[1] / 'data' / 'model-runs'
        self.lock = threading.RLock()
        self.closed = threading.Event()
        raw = json.loads(self.path.read_text(encoding='utf-8-sig')) if self.path.exists() else {}
        if not isinstance(raw, dict):
            raw = {}
        goals: dict[str, dict] = {}
        raw_goals = raw.get('goals')
        if isinstance(raw_goals, dict):
            for k, v in raw_goals.items():
                if isinstance(v, dict):
                    cfg = str(v.get('config') or k or 'tomoe1').strip() or 'tomoe1'
                    v['config'] = cfg
                    goals[cfg] = v
        legacy_g = raw.get('goal')
        if isinstance(legacy_g, dict):
            cfg = str(legacy_g.get('config') or 'tomoe1').strip() or 'tomoe1'
            legacy_g['config'] = cfg
            goals.setdefault(cfg, legacy_g)
        default_profile = str(raw.get('default_profile') or '').strip()
        if not default_profile:
            if isinstance(legacy_g, dict) and legacy_g.get('config'):
                default_profile = str(legacy_g['config'])
            elif 'tomoe1' in goals or not goals:
                default_profile = 'tomoe1'
            else:
                default_profile = next(iter(goals.keys()))
        self.data = {
            'version': 2,
            'default_profile': default_profile,
            'goals': goals,
            'goal': goals.get(default_profile),
        }
        changed = False
        for g in self.data['goals'].values():
            if g.get('state') in ('running', 'dispatching', 'pausing'):
                g.update(state='needs_verification', desired='paused', auto_continue=False,
                         reason='控制服务重启，旧运行记录需核实；没有自动重放')
                changed = True
        if changed:
            self.save()

    def _sync_legacy_goal(self):
        goals = self.data.setdefault('goals', {})
        default_prof = str(self.data.get('default_profile') or 'tomoe1').strip() or 'tomoe1'
        self.data['default_profile'] = default_prof
        self.data['goal'] = goals.get(default_prof)

    def save(self):
        self._sync_legacy_goal()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(self.path)

    def catalog(self):
        out = []
        for r in self.rows():
            strat = execution_strategy(r['task'], r.get('verdict'), self.oas)
            row = {
                **r,
                'completion_evidence': capability(r['task']),
                'supported': strat['supported'],
                'excluded': strat['excluded'],
                'execution_mode': strat['execution_mode'],
                'support_note': strat['support_note'],
            }
            if r['task'] == 'Chess' and strat['supported']:
                row['chess_options'] = {
                    'profile': BOT_PROFILE, 'max_actions': BOT_MATCH_ACTION_LIMIT,
                    'max_duration_s': MATCH_TIME_LIMIT_S,
                    'lineups': [{'id': AUTO_LINEUP, 'name': 'AI 自动选择'}] + [
                        {'id': key, 'name': playbook.display_name}
                        for key, playbook in PLAYBOOKS.items()
                    ],
                }
            out.append(row)
        return out

    def prepare(self, steps, budget=20, text='', auto_continue=False, config='tomoe1',
                *, chess_lineup=None):
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_GOAL_STEPS or any(not isinstance(s,str) for s in steps):
            raise ValueError(f'请选择1至{MAX_GOAL_STEPS}个明确任务；任意自然语言规划尚未支持')
        cfg = str(config or 'tomoe1').strip() or 'tomoe1'
        chess_available = 'Chess' in steps and cfg == BOT_PROFILE
        if chess_lineup is not None and not chess_available:
            raise ValueError(f'阵容选择仅适用于 {BOT_PROFILE} 的百鬼棋局')
        if chess_available:
            if chess_lineup is None:
                chess_lineup = AUTO_LINEUP
            if not isinstance(chess_lineup, str) or (chess_lineup != AUTO_LINEUP and chess_lineup not in PLAYBOOKS):
                raise ValueError('未知的百鬼棋局阵容，请刷新任务目录后重新选择')
        budget_limit = BOT_MATCH_ACTION_LIMIT if chess_available and steps == ['Chess'] else 100
        if type(budget) is not int or not 1 <= budget <= budget_limit:
            raise ValueError(f'动作上限1至{budget_limit}')
        with self.lock:
            goals = self.data.setdefault('goals', {})
            old = goals.get(cfg)
            if old and old['state'] in ('running','pausing','dispatching','needs_verification'):
                raise ValueError(f'窗口 {cfg} 的旧目标正在执行或回执未知，不能覆盖；请先核实旧回执')
            rows = {r['task']: r for r in self.catalog()}
            if any(s not in rows for s in steps):
                raise ValueError('未知任务，不会猜测执行')
            unsupported = [s for s in steps if not rows[s]['supported']]
            g = {'id': uuid.uuid4().hex[:12], 'name': text[:120] or ' → '.join(rows[s].get('name',s) for s in steps),
                 'config': cfg,
                 'steps': steps, 'index': 0, 'budget': budget, 'state': 'blocked' if unsupported else 'paused',
                 'desired': 'paused', 'auto_continue': bool(auto_continue),
                 'reason': '未支持：'+','.join(unsupported) if unsupported else '目标已保存；尚未派发，等待明确确认',
                  'run_id': None, 'history': [], 'step_results': [], 'consumed_tokens': [], 'created': time.time(),
                  'unsupported': unsupported, 'executor': f'existing RunManager/model/{cfg} (HybridTeacherPolicy)'}
            if chess_available:
                g['chess_lineup'] = chess_lineup
                g['chess_lineup_name'] = (
                    'AI 自动选择' if chess_lineup == AUTO_LINEUP else PLAYBOOKS[chess_lineup].display_name
                )
                if steps == ['Chess']:
                    g['executor'] = f'existing RunManager/model/{cfg} (ChessPro)'
            goals[cfg] = g
            self.data['default_profile'] = cfg
            self.save()
            return copy.deepcopy(g)

    def _start_step(self, g):
        task = g['steps'][g['index']]
        config = str(g.get('config') or 'tomoe1').strip() or 'tomoe1'
        lineup = g.get('chess_lineup') if task == 'Chess' else None
        options = {'chess_lineup': lineup} if lineup is not None else {}
        return self.manager.start(task, 'model', config, self.oas,
                                  allow_experimental=True, max_actions=g['budget'],
                                  confirmed=True, **options)

    def set_mode(self, goal_id, auto_continue):
        """Toggle manual-confirm vs auto-continue mode without dispatching input."""
        if not isinstance(auto_continue, bool):
            raise ValueError('auto_continue 必须为布尔值')
        with self.lock:
            g = self._goal(goal_id)
            if g['state'] in ('completed', 'abandoned'):
                raise ValueError('已结束目标不能切换执行模式')
            g['auto_continue'] = auto_continue
            if not auto_continue and g['state'] == 'running':
                g['reason'] = '已切回人工确认模式；当前步骤结束后将暂停，不自动推进下一步'
            self.save()
            return copy.deepcopy(g)

    def snapshot(self, profile: str | None = None):
        self.tick()
        with self.lock:
            goals = self.data.setdefault('goals', {})
            if profile is not None and str(profile).strip():
                return copy.deepcopy(goals.get(str(profile).strip()))
            default_prof = str(self.data.get('default_profile') or 'tomoe1').strip() or 'tomoe1'
            g = goals.get(default_prof)
            if g is None:
                g = self.data.get('goal')
            return copy.deepcopy(g)

    def snapshots(self) -> dict[str, dict]:
        self.tick()
        with self.lock:
            goals = self.data.setdefault('goals', {})
            return {k: copy.deepcopy(v) for k, v in goals.items() if isinstance(v, dict)}

    def _goal(self, goal_id):
        goals = self.data.setdefault('goals', {})
        for g in goals.values():
            if isinstance(g, dict) and g.get('id') == goal_id:
                return g
        legacy = self.data.get('goal')
        if isinstance(legacy, dict) and legacy.get('id') == goal_id:
            return legacy
        raise ValueError('目标已变更，请刷新；不执行旧请求')

    def resume(self, goal_id, confirmed, token, auto_continue=None):
        if confirmed is not True or not isinstance(token,str) or not 8 <= len(token) <= 120:
            raise ValueError('必须明确确认本次实机派发并携带唯一请求号')
        with self.lock:
            self.tick(); g = self._goal(goal_id)
            if token in g['consumed_tokens']:
                return copy.deepcopy(g) # Idempotent even if receipt was lost to the browser.
            if g['state'] == 'abandoned':
                raise ValueError('目标已未完成搁置，不能续跑；请准备新目标')
            if g['state'] != 'paused':
                raise ValueError('仅可续接已暂停且回执明确的目标；失败/未知结果不能盲目重试')
            task = g['steps'][g['index']]
            if not next((r['supported'] for r in self.catalog() if r['task']==task),False):
                raise ValueError('任务支持情况已变化，请核实')
            if auto_continue is not None:
                g['auto_continue'] = bool(auto_continue)
            else:
                g.setdefault('auto_continue', False)
            g['consumed_tokens'].append(token)
            g.update(state='dispatching', desired='running', reason='等待现有执行器接收')
            self.save() # crash here becomes needs_verification, not an automatic replay
            try:
                rec = self._start_step(g)
                mode_note = '（自动跑队列模式：遇错/超时/点暂停即停）' if g.get('auto_continue') else '；未宣称任务完成'
                g.update(state='running', run_id=rec['id'], reason='现有执行器已受理' + mode_note)
                g['history'].append({'run_id':rec['id'],'task':task,'at':time.time(),'started':rec.get('started')})
            except Exception as exc:
                g.update(state='paused',desired='paused',auto_continue=False,reason=f'派发未发生：{type(exc).__name__}: {exc}')
            self.save()
            return copy.deepcopy(g)

    def pause(self, goal_id):
        with self.lock:
            g = self._goal(goal_id)
            g['auto_continue'] = False
            if g['state'] in ('running','dispatching','pausing') and g.get('run_id'):
                rec = self.manager.get(g['run_id'])
                if rec and rec['status'] in ACTIVE:
                    self.manager.stop(g['run_id'])
                    g.update(state='pausing',desired='paused',reason='已请求停止并关闭自动跑；在途动作未确认退出')
                else:
                    self.tick()
            elif g['state'] not in ('completed','failed','needs_verification','blocked','abandoned'):
                g.update(state='paused',desired='paused',reason='尚未派发；目标已暂停')
            self.save()
            return copy.deepcopy(g)

    def abandon(self, goal_id):
        """Incomplete close. Never a completion certificate; never sets can_advance."""
        with self.lock:
            g = self._goal(goal_id)
            if g['state'] == 'abandoned':
                return copy.deepcopy(g)
            if g['state'] == 'completed':
                raise ValueError('已完成目标不能改为未完成搁置，也不能借此改写完成证明')
            if g['state'] in ('running', 'dispatching', 'pausing'):
                raise ValueError('目标仍在执行或停止中，不能搁置；请先暂停并等待回执')
            if g['state'] not in ('needs_verification', 'paused', 'blocked', 'failed'):
                raise ValueError('当前状态不允许未完成搁置')
            previous = g['state']
            g.update(state='abandoned', desired='abandoned',
                     reason='未完成搁置，不是完成',
                     abandoned_from=previous, abandoned_at=time.time())
            lv = g.get('last_verification')
            if isinstance(lv, dict):
                lv = dict(lv)
                lv['can_advance'] = False
                lv['abandon_does_not_certify'] = True
                if lv.get('state') == 'completed':
                    lv['state'] = 'needs_verification'
                    lv.setdefault('issues', [])
                    if 'abandoned_not_completion' not in lv['issues']:
                        lv['issues'] = list(lv['issues']) + ['abandoned_not_completion']
                g['last_verification'] = lv
            self.save()
            return copy.deepcopy(g)

    def clear(self, goal_id=None, profile=None):
        """Remove a non-active goal from the current goal panel.

        Never dispatches device input, never deletes run archives, and never
        fabricates a completion certificate.
        """
        with self.lock:
            self.tick()
            goals = self.data.setdefault('goals', {})
            target_cfg = None
            target_goal = None
            if goal_id is not None and str(goal_id).strip():
                gid = str(goal_id).strip()
                target_goal = self._goal(gid)
                for cfg, item in list(goals.items()):
                    if isinstance(item, dict) and item.get('id') == gid:
                        target_cfg = cfg
                        break
                if target_cfg is None:
                    target_cfg = str(
                        target_goal.get('config') or self.data.get('default_profile') or 'tomoe1'
                    ).strip() or 'tomoe1'
            else:
                cfg = str(profile or self.data.get('default_profile') or 'tomoe1').strip() or 'tomoe1'
                target_cfg = cfg
                item = goals.get(cfg)
                if isinstance(item, dict):
                    target_goal = item
                else:
                    legacy = self.data.get('goal')
                    if isinstance(legacy, dict) and str(legacy.get('config') or 'tomoe1').strip() == cfg:
                        target_goal = legacy
            if target_goal is None:
                return {
                    'cleared_goal_id': None,
                    'profile': target_cfg,
                    'previous_state': None,
                }
            if target_goal.get('state') in ('running', 'dispatching', 'pausing'):
                raise ValueError('目标仍在执行或停止中，不能清空；请先暂停并等待回执')
            removed_id = target_goal.get('id')
            previous_state = target_goal.get('state')
            goals.pop(target_cfg, None)
            for cfg, item in list(goals.items()):
                if isinstance(item, dict) and item.get('id') == removed_id:
                    goals.pop(cfg, None)
            legacy = self.data.get('goal')
            if isinstance(legacy, dict) and legacy.get('id') == removed_id:
                self.data['goal'] = None
            self.save()
            return {
                'cleared_goal_id': removed_id,
                'profile': target_cfg,
                'previous_state': previous_state,
            }

    def resolve(self, goal_id, action, confirmed):
        """Human-confirmed resolution for needs_verification / failed / blocked goals.

        Never dispatches device input and never fabricates a completion certificate.
        Transitions the goal back to `paused` (either retrying the current step or
        manually advancing to the next step) so the user can explicitly confirm the
        next bounded attempt without abandoning the entire multi-step queue.
        """
        if confirmed is not True:
            raise ValueError('必须由人工核实画面后明确确认，不能自动重放或自动推进')
        if action not in ('retry_step', 'next_step'):
            raise ValueError('不支持的核实操作；仅支持 retry_step 或 next_step')
        with self.lock:
            self.tick()
            g = self._goal(goal_id)
            if g['state'] in ('running', 'dispatching', 'pausing'):
                raise ValueError('目标仍在执行或停止中，请先暂停并等待回执')
            if g['state'] not in ('needs_verification', 'failed', 'blocked', 'paused'):
                raise ValueError('仅可对「待核实 / 失败 / 受阻 / 已暂停」状态的目标进行人工核实解锁或切换')
            prev_state = g['state']
            prev_index = int(g['index'])
            prev_task = g['steps'][prev_index] if 0 <= prev_index < len(g['steps']) else None
            if action == 'next_step':
                if prev_index + 1 >= len(g['steps']):
                    raise ValueError('已是最后一步，没有下一步可推进；如需结束请点击「未完成搁置」')
                g['index'] = prev_index + 1
                next_task = g['steps'][g['index']]
                g.update(
                    state='paused',
                    desired='paused',
                    run_id=None,
                    reason=f'人工已核实上一步（{prev_task}），手动切至下一步 {g["index"] + 1}/{len(g["steps"])}（{next_task}）；非系统自动完成证明，请确认后执行',
                )
            else:
                g.update(
                    state='paused',
                    desired='paused',
                    run_id=None,
                    reason=f'人工已核实画面，解锁重试当前步骤 {prev_index + 1}/{len(g["steps"])}（{prev_task}）；尚未派发，请点击「确认执行 / 续接」',
                )
            lv = g.get('last_verification')
            if isinstance(lv, dict):
                lv = dict(lv)
                lv['can_advance'] = False
                lv['human_reviewed'] = True
                lv['human_review_action'] = action
                g['last_verification'] = lv
            g.setdefault('human_reviews', []).append({
                'action': action,
                'from_state': prev_state,
                'from_index': prev_index,
                'to_index': g['index'],
                'at': time.time(),
            })
            self.save()
            return copy.deepcopy(g)

    @staticmethod
    def verify(g, rec, historical=False):
        attempt = next((h for h in reversed(g.get('history', [])) if h.get('run_id') == g.get('run_id')), {})
        cfg = str(g.get('config') or 'tomoe1').strip() or 'tomoe1'
        return verify_record(rec, expected_id=g.get('run_id'), expected_task=g['steps'][g['index']],
                             expected_config=cfg,
                             expected_started=attempt.get('started'), not_before=attempt.get('at'),
                             historical=historical)

    def reconcile(self, goal_id):
        with self.lock:
            g = copy.deepcopy(self._goal(goal_id))
        rid = g.get('run_id')
        cfg = str(g.get('config') or 'tomoe1').strip() or 'tomoe1'
        source, historical = 'memory_receipt', False
        rec = self.manager.get(rid) if rid else None
        archive_error = None
        if rec is None and rid:
            source, historical = 'existing_jsonl_archive', True
            try:
                rec = read_archive(self.archive_root, rid, expected_config=cfg)
            except (ValueError, OSError, UnicodeError) as exc:
                archive_error = str(exc)
        verification = self.verify(g, rec, historical=historical)
        from .cleanup_evidence import verify_cleanup
        verification['cleanup_verification'] = verify_cleanup(
            rec, self.archive_root, expected_id=rid,
            expected_task=g['steps'][g['index']], expected_config=cfg,
            historical=historical or verification.get('stale',False))
        if archive_error:
            verification.update(state='needs_verification', can_advance=False,
                                reason='历史回执不完整/不可安全读取：' + archive_error)
            verification['issues'].append('archive_unreadable')
        return {'goal_id': goal_id, 'goal_state': g['state'], 'goal_index': g['index'],
                'verification': verification, 'source': source, 'executed': False,
                'read_only': True, 'state_unchanged': True, 'history_replay': False,
                'archive_identity_basis': rec.get('archive_identity_basis') if rec else None}

    @staticmethod
    def _courtyard_reached(rec):
        """Return True only when the run confirmed returning to game courtyard (page_main)."""
        if not isinstance(rec, dict):
            return False
        stats = rec.get('stats') if isinstance(rec.get('stats'), dict) else {}
        cleanup = stats.get('cleanup') if isinstance(stats.get('cleanup'), dict) else {}
        cleanup_ok = (
            cleanup.get('state') == 'courtyard_observed'
            and cleanup.get('at_courtyard') is True
        )
        direct_ok = (
            stats.get('courtyard_verified') is True
            or stats.get('ab_courtyard_verified') is True
        )
        if not (cleanup_ok or direct_ok):
            return False
        if cleanup and cleanup.get('attempted') is True and not cleanup_ok:
            return False
        if not cleanup_ok and stats.get('page') not in (None, '', 'page_main'):
            return False
        return True

    @classmethod
    def _clean_auto_advance_ok(cls, rec, state):
        """Return True only when a step exited cleanly AND confirmed returning to courtyard (page_main)."""
        if not isinstance(rec, dict) or state == 'failed':
            return False
        if rec.get('worker_alive') is not False:
            return False
        if rec.get('status') not in ('finished', 'done'):
            return False
        stats = rec.get('stats') or {}
        if stats.get('error') or stats.get('worker_exit_code', 0) != 0:
            return False
        wc = stats.get('worker_context') if isinstance(stats.get('worker_context'), dict) else {}
        if wc.get('user_stop_observed') is True:
            return False
        step_reason = str(stats.get('reason') or '').lower()
        stop_reasons = (
            'timeout', 'abstain', 'circuit_breaker', 'too_many_unsupported',
            'fatal', 'user_stop', 'worker_exception', 'dependency_unavailable',
            'interrupted', 'without_result', 'budget_exhausted',
            'activation_unconfirmed', 'utilize_failed', 'no_card_available',
            'no_cards', 'enter_not_landed',
        )
        if any(k in step_reason for k in stop_reasons):
            return False
        task_name = rec.get('task')
        if task_name == 'KekkaiActivation' and step_reason == 'activated' and stats.get('task_completed') is not True:
            return False
        if (
            task_name == 'KekkaiUtilize'
            and int(stats.get('ku_enter_not_landed') or 0) > 0
            and stats.get('ku_placed_verified') is not True
        ):
            return False
        if task_name == 'WeeklyPurchase':
            if step_reason in ('target_checked_returned', 'weekly_purchase_incomplete'):
                return False
            if stats.get('task_completed') is not True:
                return False
        if task_name in BATTLE_TASKS:
            if step_reason == 'target_checked_returned':
                return False
            if step_reason == 'battle_settled' and stats.get('battle_settlement_verified') is False:
                return False
        if state != 'completed' and not cls._courtyard_reached(rec):
            return False
        return True

    def _tick_goal(self, g):
        if not isinstance(g, dict) or g.get('state') not in ('running', 'pausing'):
            return False
        prev_goal_state = g['state']
        rec = self.manager.get(g.get('run_id'))
        if not rec:
            g.update(state='needs_verification', desired='paused', auto_continue=False,
                     reason='运行记录缺失，结果未知；禁止自动重放')
            return True
        if rec.get('status') not in ACTIVE and rec.get('finished') is None:
            since = g.setdefault('terminal_receipt_wait', time.time())
            if time.time() - since < 2:
                g['reason'] = '执行器正在收尾，等待退出时间；尚未确认完成'
                return True
        g.pop('terminal_receipt_wait', None)
        verification = self.verify(g, rec)
        g['last_verification'] = verification
        state, reason = classify(rec, verification)
        g['last_result'] = rec
        if state in ('running', 'pausing'):
            g['reason'] = reason
            return False
        stats = rec.get('stats') or {}
        step_results = g.setdefault('step_results', [])
        if not any(r.get('run_id') == rec.get('id') for r in step_results):
            step_results.append({
                'index': g['index'],
                'task': g['steps'][g['index']],
                'run_id': rec.get('id'),
                'status': rec.get('status'),
                'reason': stats.get('reason'),
                'verified_completed': state == 'completed',
                'at': time.time(),
            })
        auto_mode = (
            g.get('auto_continue') is True
            and g.get('desired') == 'running'
            and prev_goal_state == 'running'
        )
        if auto_mode:
            if not self._clean_auto_advance_ok(rec, state):
                from .bot_permissions import get_permissions as _get_bot_perms
                perms = _get_bot_perms()
                heal_counts = g.setdefault('self_heal_counts', {})
                step_key = str(g['index'])
                cur_heals = int(heal_counts.get(step_key) or 0)
                cur_task = g['steps'][g['index']]
                err_text = str(stats.get('error') or stats.get('reason') or '').lower()
                uncertain_outcome = any(
                    k in err_text
                    for k in ('timeout', 'receipt_unknown', 'without_result', 'unresolved', 'termination_unconfirmed')
                )
                not_at_yard = (
                    rec.get('status') in ('finished', 'done')
                    and not stats.get('error')
                    and not self._courtyard_reached(rec)
                )
                if (perms.get('auto_self_heal') and perms.get('direct_game_op')
                        and not (cur_task == 'Chess' and g.get('chess_lineup'))
                        and cur_heals < 1 and state != 'blocked' and not uncertain_outcome):
                    heal_counts[step_key] = cur_heals + 1
                    auto_token = f"selfheal-{g['id']}-{g['index']}-{uuid.uuid4().hex[:8]}"
                    g['consumed_tokens'].append(auto_token)
                    g.update(
                        state='dispatching',
                        desired='running',
                        run_id=None,
                        reason=(
                            f'第 {g["index"] + 1} 步（{cur_task}）尚未回到游戏庭院（page_main），已启用安全自愈重试（1/1）…'
                            if not_at_yard else
                            f'第 {g["index"] + 1} 步（{cur_task}）遇到异常（{reason}），已启用遇卡自愈自动重试（1/1）…'
                        ),
                    )
                    self.save()
                    try:
                        rec_heal = self._start_step(g)
                        g.update(
                            state='running',
                            desired='running',
                            run_id=rec_heal['id'],
                            reason=f'自愈重试进行中：第 {g["index"] + 1}/{len(g["steps"])} 步（{cur_task}）',
                        )
                        g['history'].append({
                            'run_id': rec_heal['id'], 'task': cur_task,
                            'at': time.time(), 'started': rec_heal.get('started'),
                            'self_heal': True,
                        })
                    except Exception as exc:
                        g.update(
                            state=state,
                            desired='paused',
                            auto_continue=False,
                            reason=f'自动跑自愈重试派发失败并已停止：{type(exc).__name__}: {exc}',
                        )
                else:
                    g.update(
                        state=state,
                        desired='paused',
                        auto_continue=False,
                        reason=(
                            f'自动跑已停止：第 {g["index"] + 1} 步（{cur_task}）尚未回到游戏庭院（page_main），未视为完成'
                            if not_at_yard else
                            f'自动跑已因报错/超时/受阻/暂停立即停止：{reason}'
                        ),
                    )
            elif g['index'] + 1 < len(g['steps']):
                g['index'] += 1
                next_task = g['steps'][g['index']]
                if not next((r['supported'] for r in self.catalog() if r['task'] == next_task), False):
                    g.update(
                        state='blocked',
                        desired='paused',
                        auto_continue=False,
                        run_id=None,
                        reason=f'自动跑已停止：下一步 {next_task} 当前不支持',
                    )
                else:
                    auto_token = f"auto-{g['id']}-{g['index']}-{uuid.uuid4().hex[:8]}"
                    g['consumed_tokens'].append(auto_token)
                    g.update(
                        state='dispatching',
                        desired='running',
                        run_id=None,
                        reason=f'自动跑推进至第 {g["index"] + 1}/{len(g["steps"])} 步（{next_task}）…',
                    )
                    self.save()
                    try:
                        rec2 = self._start_step(g)
                        g.update(
                            state='running',
                            desired='running',
                            run_id=rec2['id'],
                            reason=f'自动跑进行中：第 {g["index"] + 1}/{len(g["steps"])} 步（{next_task}），遇错/超时/点暂停即停',
                        )
                        g['history'].append({
                            'run_id': rec2['id'], 'task': next_task,
                            'at': time.time(), 'started': rec2.get('started'),
                        })
                    except Exception as exc:
                        g.update(
                            state='paused',
                            desired='paused',
                            auto_continue=False,
                            run_id=None,
                            reason=f'自动跑第 {g["index"] + 1} 步派发失败并已停止：{type(exc).__name__}: {exc}',
                        )
            else:
                g.update(
                    state='completed' if state == 'completed' else 'needs_verification',
                    desired='paused',
                    auto_continue=False,
                    reason=(
                        f'自动跑队列（{len(g["steps"])}/{len(g["steps"])}）全部确认完成'
                        if state == 'completed' else
                        f'自动跑队列（{len(g["steps"])}/{len(g["steps"])}）已停止，但包含未通过真实完成验收的步骤（状态：待核验），请勿视为已完成'
                    ),
                )
        else:
            g.update(state=state, reason=reason, desired='paused', auto_continue=False)
            if state == 'completed' and g['index'] + 1 < len(g['steps']):
                g['index'] += 1
                g.update(state='paused', run_id=None, reason='上一步已确认完成；下一步待明确确认，不自动派发')
        return True

    def tick(self):
        with self.lock:
            goals = self.data.setdefault('goals', {})
            any_changed = False
            for cfg, g in list(goals.items()):
                try:
                    if self._tick_goal(g):
                        any_changed = True
                except Exception as exc:
                    if isinstance(g, dict) and g.get('state') not in ('abandoned', 'completed'):
                        g.update(
                            state='needs_verification',
                            desired='paused',
                            auto_continue=False,
                            reason=f'窗口 {cfg} 回执监视错误：{exc}',
                        )
                        any_changed = True
            if any_changed:
                self.save()

    def batch_prepare(self, profiles, steps, budget=20, text='', auto_continue=False):
        if not isinstance(profiles, list) or not profiles:
            raise ValueError('请至少选择一个目标模拟器窗口')
        cleaned: list[str] = []
        for p in profiles:
            c = str(p or '').strip()
            if c and c not in cleaned:
                cleaned.append(c)
        if not cleaned:
            raise ValueError('请至少选择一个有效的模拟器窗口')
        results: dict[str, dict] = {}
        ok_count = 0
        for cfg in cleaned:
            try:
                g = self.prepare(steps, budget, text=text, auto_continue=auto_continue, config=cfg)
                results[cfg] = {'ok': True, 'goal': g}
                ok_count += 1
            except Exception as exc:
                results[cfg] = {'ok': False, 'error': str(exc)}
        return {
            'ok': ok_count == len(cleaned),
            'prepared_count': ok_count,
            'total_count': len(cleaned),
            'results': results,
            'goals': self.snapshots(),
            'executed': False,
        }

    def batch_resume(self, confirmed, token, *, profiles=None, goal_ids=None, auto_continue=None):
        if confirmed is not True or not isinstance(token, str) or not 8 <= len(token) <= 96:
            raise ValueError('批量启动必须明确确认并携带唯一请求号')
        with self.lock:
            self.tick()
            goals = self.data.setdefault('goals', {})
            targets: list[dict] = []
            if isinstance(goal_ids, list) and goal_ids:
                want_ids = {str(x).strip() for x in goal_ids if str(x).strip()}
                targets = [g for g in goals.values() if isinstance(g, dict) and g.get('id') in want_ids]
            elif isinstance(profiles, list) and profiles:
                want_profs = [str(x).strip() for x in profiles if str(x).strip()]
                targets = [goals[p] for p in want_profs if p in goals and isinstance(goals[p], dict)]
            else:
                targets = [g for g in goals.values() if isinstance(g, dict) and g.get('state') == 'paused']
            target_pairs = [(str(g.get('config') or 'tomoe1'), str(g['id'])) for g in targets]

        started: list[dict] = []
        skipped: list[dict] = []
        errors: dict[str, str] = {}
        for cfg, gid in target_pairs:
            win_token = f'{token}:{cfg}'[:120]
            try:
                g = self.resume(gid, True, win_token, auto_continue=auto_continue)
                if g.get('state') in ('running', 'dispatching'):
                    started.append({'profile': cfg, 'goal_id': gid, 'run_id': g.get('run_id'), 'state': g.get('state')})
                else:
                    errors[cfg] = str(g.get('reason') or f'状态为 {g.get("state")}')
            except Exception as exc:
                msg = str(exc)
                if '仅可续接已暂停' in msg:
                    skipped.append({'profile': cfg, 'goal_id': gid, 'reason': msg})
                else:
                    errors[cfg] = msg
        return {
            'ok': bool(started) and not errors,
            'started_count': len(started),
            'started': started,
            'skipped': skipped,
            'errors': errors,
            'goals': self.snapshots(),
        }

    def batch_pause(self, *, profiles=None, goal_ids=None):
        with self.lock:
            goals = self.data.setdefault('goals', {})
            targets: list[tuple[str, str]] = []
            if isinstance(goal_ids, list) and goal_ids:
                want_ids = {str(x).strip() for x in goal_ids if str(x).strip()}
                targets = [
                    (str(g.get('config') or cfg), str(g['id']))
                    for cfg, g in goals.items()
                    if isinstance(g, dict) and g.get('id') in want_ids
                ]
            elif isinstance(profiles, list) and profiles:
                want_profs = {str(x).strip() for x in profiles if str(x).strip()}
                targets = [
                    (cfg, str(g['id']))
                    for cfg, g in goals.items()
                    if cfg in want_profs and isinstance(g, dict)
                ]
            else:
                targets = [
                    (cfg, str(g['id']))
                    for cfg, g in goals.items()
                    if isinstance(g, dict) and g.get('state') in ('running', 'dispatching', 'pausing')
                ]

        paused: list[dict] = []
        errors: dict[str, str] = {}
        for cfg, gid in targets:
            try:
                g = self.pause(gid)
                paused.append({'profile': cfg, 'goal_id': gid, 'state': g.get('state')})
            except Exception as exc:
                errors[cfg] = str(exc)

        # Also stop any unmanaged active RunManager workers on targeted profiles (emergency stop all).
        stopped_runs: list[str] = []
        want_prof_set = {str(x).strip() for x in (profiles or []) if str(x).strip()}
        for rec in self.manager.list():
            if rec.get('status') in ACTIVE:
                if not profiles and not goal_ids:
                    if self.manager.stop(rec['id']):
                        stopped_runs.append(rec['id'])
                elif want_prof_set and rec.get('config') in want_prof_set:
                    if self.manager.stop(rec['id']):
                        stopped_runs.append(rec['id'])

        return {
            'ok': not errors,
            'paused_count': len(paused),
            'paused': paused,
            'stopped_run_ids': stopped_runs,
            'errors': errors,
            'goals': self.snapshots(),
        }


def _goal_summary(goals: dict[str, dict]) -> dict:
    counts = {'total': len(goals), 'running': 0, 'paused': 0, 'needs_verification': 0, 'completed': 0, 'failed': 0, 'other': 0}
    for g in goals.values():
        st = str((g or {}).get('state') or '')
        if st in ('running', 'dispatching', 'pausing'):
            counts['running'] += 1
        elif st == 'paused':
            counts['paused'] += 1
        elif st == 'needs_verification':
            counts['needs_verification'] += 1
        elif st == 'completed':
            counts['completed'] += 1
        elif st in ('failed', 'blocked'):
            counts['failed'] += 1
        else:
            counts['other'] += 1
    return counts


def attach_routes(app, manager, rows, oas, path):
    from fastapi import Body, HTTPException, Query
    from .runs import max_concurrent_runs

    service = Missions(manager, rows, oas, path)

    @app.get('/tomoe-ai/goals')
    def all_goals():
        from .loop_control import all_device_statuses
        goals = service.snapshots()
        profs = sorted(goals.keys())
        devices = all_device_statuses(profs) if profs else {}
        return {
            'ok': True,
            'goals': goals,
            'default_profile': service.data.get('default_profile') or (profs[0] if profs else ''),
            'devices': devices,
            'active_runs': manager.active_runs() if hasattr(manager, 'active_runs') else [],
            'summary': _goal_summary(goals),
            'max_concurrent_runs': max_concurrent_runs(),
            'autostart': False,
            'history_replay': False,
        }

    @app.get('/tomoe-ai/goals/current')
    def current(profile: str | None = Query(default=None)):
        from .loop_control import all_device_statuses, device_status
        goals = service.snapshots()
        eff_prof = str(profile or service.data.get('default_profile') or 'tomoe1').strip() or 'tomoe1'
        goal = goals.get(eff_prof) if profile else service.snapshot()
        profs = sorted(set(goals.keys()) | {eff_prof})
        devices = all_device_statuses(profs)
        return {
            'goal': goal,
            'profile': eff_prof,
            'goals': goals,
            'device': devices.get(eff_prof) or device_status(eff_prof),
            'devices': devices,
            'summary': _goal_summary(goals),
            'max_concurrent_runs': max_concurrent_runs(),
            'autostart': False,
            'history_replay': False,
        }

    @app.get('/tomoe-ai/goals/catalog')
    def catalog():
        return {
            'tasks': service.catalog(),
            'limits': '除限时活动、六道之门、寮活动监控外，其余43项常规任务均可多窗口并行保存并确认执行；缺数据任务自动采用OAS知识+大模型带教蒸馏。',
        }

    @app.get('/tomoe-ai/goals/{goal_id}/reconcile')
    def reconcile(goal_id: str):
        try:
            return service.reconcile(goal_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/prepare')
    def prepare(body: dict):
        try:
            goal = service.prepare(
                body.get('steps'), body.get('max_actions', 20), str(body.get('text') or ''),
                auto_continue=bool(body.get('auto_continue', False)),
                config=body.get('config') or body.get('profile') or 'tomoe1',
                chess_lineup=body.get('chess_lineup'),
            )
            return {'goal': goal, 'goals': service.snapshots(), 'executed': False}
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/batch/prepare')
    def batch_prepare(body: dict = Body(default={})):
        body = body or {}
        try:
            return service.batch_prepare(
                body.get('profiles') or body.get('configs') or [],
                body.get('steps'),
                body.get('max_actions', 20),
                text=str(body.get('text') or ''),
                auto_continue=bool(body.get('auto_continue', False)),
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/batch/resume')
    def batch_resume(body: dict = Body(default={})):
        body = body or {}
        try:
            return service.batch_resume(
                body.get('confirm_execution'),
                body.get('request_id'),
                profiles=body.get('profiles') or body.get('configs'),
                goal_ids=body.get('goal_ids'),
                auto_continue=body.get('auto_continue'),
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/batch/pause')
    def batch_pause(body: dict = Body(default={})):
        body = body or {}
        try:
            return service.batch_pause(
                profiles=body.get('profiles') or body.get('configs'),
                goal_ids=body.get('goal_ids'),
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/{goal_id}/pause')
    def pause(goal_id: str):
        try:
            return {'goal': service.pause(goal_id), 'goals': service.snapshots()}
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/{goal_id}/resume')
    def resume(goal_id: str, body: dict):
        try:
            return {
                'goal': service.resume(
                    goal_id,
                    body.get('confirm_execution'),
                    body.get('request_id'),
                    auto_continue=body.get('auto_continue'),
                ),
                'goals': service.snapshots(),
            }
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/{goal_id}/mode')
    def mode(goal_id: str, body: dict):
        try:
            return {'goal': service.set_mode(goal_id, body.get('auto_continue')), 'goals': service.snapshots(), 'executed': False}
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/clear')
    def clear_current(body: dict = Body(default={})):
        body = body or {}
        try:
            info = service.clear(
                goal_id=body.get('goal_id'),
                profile=body.get('profile') or body.get('config'),
            )
            return {
                'ok': True,
                'goal': None,
                'goals': service.snapshots(),
                'cleared_goal_id': info['cleared_goal_id'],
                'profile': info['profile'],
                'previous_state': info['previous_state'],
                'executed': False,
                'completed': False,
            }
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/{goal_id}/abandon')
    def abandon(goal_id: str):
        try:
            return {'goal': service.abandon(goal_id), 'goals': service.snapshots(), 'executed': False, 'completed': False}
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/{goal_id}/clear')
    def clear_goal(goal_id: str):
        try:
            info = service.clear(goal_id=goal_id)
            return {
                'ok': True,
                'goal': None,
                'goals': service.snapshots(),
                'cleared_goal_id': info['cleared_goal_id'],
                'profile': info['profile'],
                'previous_state': info['previous_state'],
                'executed': False,
                'completed': False,
            }
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.post('/tomoe-ai/goals/{goal_id}/resolve')
    def resolve(goal_id: str, body: dict):
        try:
            return {
                'goal': service.resolve(goal_id, body.get('action'), body.get('confirm_human_review')),
                'goals': service.snapshots(),
                'executed': False,
                'completed': False,
            }
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.on_event('startup')
    def start():
        def monitor():
            while not service.closed.wait(.5):
                try:
                    service.tick()
                except Exception:
                    pass
        threading.Thread(target=monitor, daemon=True).start()

    @app.on_event('shutdown')
    def close():
        service.closed.set()
    return service
