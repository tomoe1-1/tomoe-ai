"""Read-only receipt adapters. No workers, device imports, replay, or fake receipts.
Domain counters/stopping labels are observations, NOT completion certificates.
Only a consistent explicit completion receipt can satisfy the existing protocol.
"""
import math
import re
import time
from pathlib import Path
import json
from .daily_outcome import assess_kekkai, FIELDS as KU_FIELDS

VERSION = 5
MAX_AGE_SECONDS = 24 * 60 * 60
UNCERTAIN_ERRORS = ('receipt_unknown', 'timeout', 'without_result', 'unresolved', 'termination_unconfirmed')
ADAPTERS = {
    'AreaBoss': ('area_boss_battle_courtyard', (
        'ab_prepare_clicked', 'ab_combat_observed', 'ab_settlement_observed',
        'ab_settlement_verified', 'ab_already_ranked', 'ab_courtyard_verified',
        'queue_stop',
    )),
    'DailyTrifles': ('daily_mail_courtyard', ('dt_mail_open', 'dt_mail_claimed', 'dt_mail_pass_done',
        'dt_mail_absent_latch', 'dt_done', 'dt_courtyard_done', 'dt_stop',
        'dt_enabled_count', 'dt_completed_count', 'dt_failed_count')),
    'KekkaiActivation': ('kekkai_activation', ('ka_harvested', 'ku_stop')),
    'KekkaiUtilize': ('kekkai_utilize', KU_FIELDS),
    'WantedQuests': ('wanted_quests', ('wq_seal_click', 'backrow_stop')),
    'WeeklyPurchase': ('weekly_purchase', (
        'wp_enabled_count', 'wp_completed_count', 'wp_failed_count',
        'wp_exchanged', 'wp_shrine_seen',
    )),
}

# 战斗类任务（除单独处理的 AreaBoss 外）：正常完成必须观测到胜利/失败/结算弹窗证据，
# 绝不允许仅凭进出界面或无结算的退出回执判定 task_completed。
BATTLE_TASKS = frozenset({
    'Orochi', 'Sougenbi', 'FallenSun', 'EternitySea', 'OtherWorldTwilight',
    'TrueOrochi', 'EvoZone', 'GoryouRealm', 'BondlingFairyland', 'Exploration',
    'Secret', 'HeroTest', 'RealmRaid', 'RyouToppa',
    'Hunt', 'DemonEncounter', 'Tako', 'ExperienceYoukai', 'GoldYoukai',
    'Nian', 'Duel', 'DraftDuel', 'Dokan', 'AbyssShadows', 'DemonRetreat',
    'VersionActivity',
})


def capability(task):
    adapter = ADAPTERS.get(task)
    return {'adapter': adapter[0] if adapter else None, 'version': VERSION,
            'evidence_read_supported': adapter is not None,
            'real_machine_verified': False,
            'new_hang_certificate_supported': False if task == 'KekkaiUtilize' else None,
            'skip_certificate_supported': False if task == 'KekkaiUtilize' else None,
            'automatic_courtyard_return_verified': False,
            'note': ('已有历史字段适配；计数/停止标签不是完成证明，尚待受控实机验收' if adapter else
                     '尚无任务专用证据适配器；仍保留原明确确认执行入口')}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _has_courtyard_proof(stats, events):
    """Return True only when the run holds explicit, consistent courtyard (page_main) proof."""
    if not isinstance(stats, dict):
        return False
    cleanup = stats.get('cleanup') if isinstance(stats.get('cleanup'), dict) else {}
    cleanup_courtyard = (
        cleanup.get('state') == 'courtyard_observed'
        and cleanup.get('at_courtyard') is True
    )
    direct_courtyard = (
        stats.get('courtyard_verified') is True
        or stats.get('ab_courtyard_verified') is True
    )
    if not (cleanup_courtyard or direct_courtyard):
        return False
    # If post-run cleanup ran after LiveRunner and explicitly observed a non-courtyard state,
    # it cannot be overruled by an earlier flag.
    if cleanup and cleanup.get('attempted') is True and not cleanup_courtyard:
        return False
    # Without post-run cleanup returning to courtyard, any recorded final page must be page_main.
    if not cleanup_courtyard:
        if stats.get('page') not in (None, '', 'page_main'):
            return False
        action_events = [e for e in (events or []) if isinstance(e, dict) and e.get('type') == 'action']
        if action_events and action_events[-1].get('page') not in (None, '', 'page_main'):
            return False
    return True


def verify_record(rec, *, expected_id, expected_task, expected_config='tomoe1',
                  expected_started=None, not_before=None, historical=False, now=None):
    """Pure evaluator. Expected identity must come from the confirmed goal, not the receipt.

    `task_completed` already exists in the mission protocol; no historical sample
    inspected in this phase emitted it. Never infer that flag from click counts,
    process status, a page, a timer, or an 'already_*' stop reason.
    """
    now = time.time() if now is None else now
    out = {'state': 'needs_verification', 'run_id': expected_id, 'task': expected_task,
           'config': expected_config, 'historical': bool(historical), 'stale': False,
           'scope': 'historical' if historical else 'current_run', 'can_advance': False,
           'partial': False, 'signals': {}, 'issues': [], 'timezone': 'Asia/Shanghai',
           'capability': capability(expected_task)}

    known_stats, done_stats, binding_valid = None, [], False

    def result(state, reason, *issues):
        if state == 'completed' and out['historical']:
            state, reason = 'needs_verification', '历史完成标记仅供当时记录对账，不能推进当前目标'
            issues = (*issues, 'historical_only')
        if expected_task == 'KekkaiUtilize':
            assessment = assess_kekkai(known_stats, done_stats, historical=out['historical'])
            out['domain_assessment'] = assessment
            failed_proof = bool(state == 'failed' and binding_valid and isinstance(rec, dict) and rec.get('worker_alive') is False)
            out['certificate'] = {
                'version': VERSION, 'issued': failed_proof,
                'kind': 'execution_failure' if state == 'failed' else 'skip' if assessment['existing_foster_observed'] else 'completion',
                'outcome': state, 'run_id': expected_id, 'task': expected_task, 'config': expected_config,
                'started': rec.get('started') if isinstance(rec, dict) else None,
                'finished': rec.get('finished') if isinstance(rec, dict) else None,
                'historical': out['historical'], 'new_hang_proven': False, 'cleanup_proven': False,
                'claim': '执行器失败记录，不是游戏后置条件认证' if failed_proof else '未签发：缺真实生产者、新帧或自动安全退出证据',
                'can_advance': False}
        out.update(state=state, reason=reason)
        out['issues'].extend(issues)
        out['can_advance'] = state == 'completed' and not out['historical'] and not out['stale']
        return out

    if not isinstance(rec, dict):
        return result('unknown', '没有可核验回执；不派发、不重试', 'receipt_missing')
    if rec.get('status') == 'archived':
        out.update(historical=True, scope='historical')
        historical = True
    for key, expected in (('id', expected_id), ('task', expected_task), ('config', expected_config)):
        if not isinstance(expected, str) or not expected or rec.get(key) != expected:
            return result('needs_verification', '运行编号/目标/设备不匹配或缺失', 'identity_' + key)
    stats = rec.get('stats')
    events = rec.get('events', [])
    if not isinstance(stats, dict) or not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
        return result('needs_verification', '回执结构损坏；没有忽略或补造记录', 'malformed_receipt')
    known_stats = stats
    done_stats = [e['stats'] for e in events if e.get('type') == 'done' and isinstance(e.get('stats'), dict)]
    fields = ADAPTERS.get(expected_task, ('explicit_receipt', ()))[1]
    out['signals'] = {k: stats[k] for k in fields if k in stats and (isinstance(stats[k], (str, bool)) or _number(stats[k]))}
    # A counter is only a partial-action observation, never proof of reward receipt.
    out['partial'] = any(_number(v) and v > 0 for k, v in out['signals'].items()
                         if k not in ('dt_mail_absent_latch', 'ku_enter_not_landed'))
    out['reported_reason'] = str(stats.get('reason') or '')[:300]
    if not isinstance(expected_config, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,47}', expected_config) or rec.get('mode') != 'model':
        return result('needs_verification', '执行器模式缺失/不符；不会从目录名推断为成功回执', 'executor_mismatch')
    started, finished = rec.get('started'), rec.get('finished')
    if not _number(now) or not _number(started) or started <= 0 or started > now + 5:
        return result('needs_verification', '缺少有效开始时间或时间位于未来', 'invalid_started')
    if expected_started is not None and (not _number(expected_started) or abs(started - expected_started) > .001):
        return result('needs_verification', '回执开始时间与已确认运行不一致', 'started_mismatch')
    if not_before is not None and (not _number(not_before) or started < not_before - 5):
        return result('needs_verification', '回执早于本次确认，不可挪用旧证据', 'predates_confirmation')
    state = rec.get('status')
    out['reported_status'] = str(state or '')[:80]
    out['reported_error'] = str(stats.get('error') or '')[:300]
    if state in ('running', 'stopping'):
        return result('unknown', '运行尚未退出，等待真实终态回执', 'execution_active')
    if not _number(finished) or not started <= finished <= now + 5:
        return result('needs_verification', '缺少退出时间或时间范围冲突', 'invalid_finished')
    out['age_seconds'] = max(0, now - finished)
    out['stale'] = out['age_seconds'] > MAX_AGE_SECONDS
    if out['stale']:
        out['scope'] = 'historical'
        out['historical'] = True
        out['issues'].append('stale_receipt')
        out['staleness_note'] = '陈旧历史回执，仅供对账，不证明本次/当前游戏状态'
    binding_valid = True
    if rec.get('worker_alive') is True:
        return result('needs_verification', '工作进程仍存活，终态尚未确认', 'worker_still_alive')
    error = str(stats.get('error') or '')
    if any(x in error.lower() for x in UNCERTAIN_ERRORS):
        return result('needs_verification', error, 'execution_outcome_unknown')
    if state in ('error', 'blocked') or error or stats.get('worker_exit_code', 0) != 0:
        return result('failed', error or str(stats.get('reason') or '执行器失败/非零退出码'), 'execution_failed')
    # An error anywhere in the retained receipt wins over the final success flag.
    if any(e.get('type') in ('error', 'fatal') or e.get('error') or
           (isinstance(e.get('stats'), dict) and e['stats'].get('error')) for e in events):
        return result('needs_verification', '事件流含错误，不能被后一个 done 覆盖', 'event_error')
    if state in ('stopped', 'budget_exhausted'):
        if rec.get('worker_alive') is not False:
            return result('needs_verification', '退出状态未附进程已结束证据', 'termination_unconfirmed')
        return result('needs_verification', '已停止/达到上限；未完成，可在原确认路径手动开始新的有界尝试', 'bounded_attempt_ended')
    if state not in ('finished', 'done', 'archived'):
        return result('unknown', '没有受支持的终态回执类型', 'unknown_terminal_status')
    if state == 'archived':
        out.update(historical=True, scope='historical')
        historical = True
    starts = [e for e in events if e.get('type') == 'start']
    dones = [e for e in events if e.get('type') == 'done']
    # New workers mark inner runner observations terminal=False and emit one
    # terminal=True only after worker bookkeeping. Never treat an interrupted
    # inner result as that receipt. Unmarked historical workers stay compatible.
    if any('terminal' in e and type(e['terminal']) is not bool for e in dones):
        return result('needs_verification', 'done 的终态标记类型不合法', 'invalid_terminal_marker')
    if any('terminal' in e for e in dones) and dones[-1].get('terminal') is not True:
        return result('needs_verification', '仅有执行器中间回执，缺少本次 worker 终态', 'worker_terminal_missing')
    if len(starts) != 1 or not dones:
        return result('needs_verification', '缺少完整且唯一的 start/done 证据链（也可能事件环已截断）', 'incomplete_event_chain')
    start = starts[0]
    if start.get('task') != expected_task or start.get('config') != expected_config:
        return result('needs_verification', 'start 事件目标/设备与确认不符', 'event_identity_mismatch')
    start_ts = start.get('ts')
    if not _number(start_ts) or not started <= start_ts <= finished:
        return result('needs_verification', 'start 时间不在本次运行内', 'event_time_mismatch')
    for event in events:
        if event.get('run_id', expected_id) != expected_id or event.get('task', expected_task) != expected_task or event.get('config', expected_config) != expected_config:
            return result('needs_verification', '事件携带其他运行/任务/设备身份', 'event_identity_mismatch')
        ts = event.get('ts')
        if ts is not None and (not _number(ts) or not started <= ts <= finished):
            return result('needs_verification', '事件时间跨越本次运行窗口', 'event_time_mismatch')
    for event in dones:
        if not _number(event.get('ts')) or event['ts'] < start_ts or not isinstance(event.get('stats'), dict):
            return result('needs_verification', 'done 缺少有效时间或统计', 'invalid_done')
        if event['stats'].get('error'):
            return result('needs_verification', 'done 事件包含错误', 'event_error')
    for event in dones:
        top_reason, stats_reason = event.get('reason'), event['stats'].get('reason')
        if top_reason and stats_reason and top_reason != stats_reason:
            return result('needs_verification', '同一 done 的原因与统计相互冲突', 'terminal_conflict')
    terminal_reasons = [str(stats.get('reason') or '')]
    terminal_reasons += [str(e.get('reason') or '') for e in dones]
    terminal_reasons += [str(e['stats'].get('reason') or '') for e in dones]
    incomplete_reasons = {'budget_exhausted', 'abstain', 'too_many_unsupported',
                          'circuit_breaker', 'network_connecting_timeout', 'user_stop', 'fatal',
                          'hero_test_fire_blocked'}
    if any(r.lower() in incomplete_reasons or any(x in r.lower() for x in UNCERTAIN_ERRORS)
           for r in terminal_reasons):
        return result('needs_verification', '终态原因表示中断/失败/未知，不能被完成标记覆盖', 'terminal_conflict')
    out['terminal_reason'] = str(dones[-1]['stats'].get('reason') or dones[-1].get('reason') or '')[:300]
    if expected_task == 'KekkaiUtilize':
        assessment = assess_kekkai(stats, done_stats, historical=out['historical'])
        return result('needs_verification', assessment['reason'], assessment['issue'],
                      'no_completion_certificate', 'cleanup_unverified')
    if expected_task == 'AreaBoss':
        prep_n = int(stats.get('ab_prepare_clicked') or 0) if _number(stats.get('ab_prepare_clicked')) else 0
        combat_n = int(stats.get('ab_combat_observed') or 0) if _number(stats.get('ab_combat_observed')) else 0
        settled_n = int(stats.get('ab_settlement_verified') or 0) if _number(stats.get('ab_settlement_verified')) else 0
        yard_ok = stats.get('ab_courtyard_verified') is True
        if stats.get('task_completed') is not True:
            if out['reported_reason'] == 'entered_battle' or (prep_n <= 0 and combat_n <= 0):
                ab_reason = '地域鬼王尚未完成：未点击准备/未完成战斗、结算验收与返回庭院'
            elif settled_n <= 0:
                if stats.get('ab_already_done_today') is True and yard_ok:
                    ab_reason = '地域鬼王今日此前均已挑战并已返回庭院；本次未新打战斗，请人工确认后推进'
                else:
                    ab_reason = '地域鬼王尚未完成：未通过战后结算验收；需打完结算并回到庭院后才算完成'
            elif not yard_ok:
                ab_reason = '地域鬼王尚未完成：战斗已结算但尚未确认返回庭院；回到庭院后才算完成'
            else:
                ab_reason = '现有地域鬼王计数仅是局部观察；没有明确任务完成证明，待验证'
            return result('needs_verification', ab_reason, 'no_completion_certificate')
        if (prep_n <= 0 and combat_n <= 0) or settled_n <= 0 or not yard_ok:
            return result(
                'needs_verification',
                '地域鬼王缺少准备/战斗、战后结算验收或返回庭院证据；回到庭院后才算完成',
                'area_boss_postcondition_missing',
            )
        if any(
            (int(e['stats'].get('ab_settlement_verified') or 0) <= 0
             or e['stats'].get('ab_courtyard_verified') is not True)
            for e in dones
        ):
            return result(
                'needs_verification',
                '地域鬼王 done 事件缺少一致的结算验收或返回庭院证明',
                'area_boss_done_evidence_conflict',
            )
        action_events = [e for e in events if e.get('type') == 'action']
        if not action_events or action_events[-1].get('page') != 'page_main':
            return result(
                'needs_verification',
                '地域鬼王最终动作观测不在庭院（page_main）；回到庭院后才算完成',
                'area_boss_not_at_courtyard',
            )
    if expected_task == 'WeeklyPurchase':
        failed_n = (
            int(stats.get('wp_failed_count') or 0)
            if _number(stats.get('wp_failed_count'))
            else len(stats.get('wp_failed_sections') or ())
        )
        if stats.get('task_completed') is not True:
            if out['terminal_reason'] == 'target_checked_returned':
                wp_reason = '每周购买仅巡检未执行用户配置商店，不能判定为完成'
            elif failed_n > 0 or out['terminal_reason'] == 'weekly_purchase_incomplete':
                wp_reason = f'每周购买未全部完成（{failed_n} 个已启用商店执行失败或中断）'
            else:
                wp_reason = '每周购买缺少明确完成证明；程序退出不等于完成'
            return result('needs_verification', wp_reason, 'no_completion_certificate')
        if failed_n > 0 or out['terminal_reason'] in ('target_checked_returned', 'weekly_purchase_incomplete'):
            return result(
                'needs_verification',
                '每周购买存在失败商店或仅巡检退出，与完成标记冲突',
                'weekly_purchase_postcondition_missing',
            )
    if expected_task == 'DailyTrifles':
        failed_n = (
            int(stats.get('dt_failed_count') or 0)
            if _number(stats.get('dt_failed_count'))
            else len(stats.get('dt_failed_sections') or ())
        )
        if stats.get('task_completed') is not True:
            if out['terminal_reason'] == 'progress':
                return result(
                    'needs_verification',
                    '每日琐事仅局部进展，未完成全部已启用日常子项',
                    'no_completion_certificate',
                )
            if failed_n > 0 or out['terminal_reason'] == 'daily_trifles_incomplete':
                return result(
                    'needs_verification',
                    f'每日琐事未全部完成（{failed_n} 个已启用子项执行失败或中断）',
                    'no_completion_certificate',
                )
        elif failed_n > 0 or out['terminal_reason'] in ('progress', 'daily_trifles_incomplete', 'target_checked_returned'):
            return result(
                'needs_verification',
                '每日琐事存在失败子项或仅局部进展退出，与完成标记冲突',
                'daily_trifles_postcondition_missing',
            )
    if expected_task == 'Exploration':
        exp_incomplete_reasons = {
            'exploration_scrolls_threshold',
            'exploration_budget_done',
            'exploration_budget_exhausted',
            'exploration_chapter_not_found',
            'exploration_chapter_mismatch',
            'exploration_invite_failed',
            'exploration_member_wait_timeout',
            'exploration_exit_chapter_failed',
            'time_budget_courtyard_return',
            'no_actionable_target_left',
            'battle_settled',
        }
        exp_settled = int(stats.get('exp_battles_settled') or 0) if _number(stats.get('exp_battles_settled')) else 0
        exp_target = int(stats.get('exp_minions_target') or 0) if _number(stats.get('exp_minions_target')) else 0
        for ev in events:
            if ev.get('type') == 'exploration_battle_done':
                if _number(ev.get('battles_settled')):
                    exp_settled = max(exp_settled, int(ev.get('battles_settled')))
                if exp_target <= 0 and _number(ev.get('minions_cnt')):
                    exp_target = int(ev.get('minions_cnt'))
        term_low = str(out.get('terminal_reason') or '').strip().lower()
        if term_low in exp_incomplete_reasons:
            prog = f'（已打 {exp_settled}/{exp_target} 只）' if exp_target > 0 else (f'（已打 {exp_settled} 只）' if exp_settled > 0 else '')
            return result(
                'needs_verification',
                f'探索未完成{prog}：终态原因 {term_low} 表示提前让路、步数耗尽或异常退出，不能判定为完成',
                'exploration_incomplete',
            )
        if exp_target > 0 and exp_settled < exp_target and term_low != 'exploration_time_limit':
            return result(
                'needs_verification',
                f'探索尚未打满目标次数（{exp_settled}/{exp_target}），不能判定为完成',
                'exploration_target_not_reached',
            )
    if expected_task in BATTLE_TASKS:
        has_battle_settlement = (
            stats.get('battle_settlement_verified') is True
            or stats.get('battle_settlement_observed') is True
            or stats.get('battle_victory_or_defeat_seen') is True
            or (_number(stats.get('settlement')) and stats.get('settlement') > 0)
            or any(
                e.get('type') == 'battle_settlement'
                and e.get('outcome') in ('win', 'lose', 'reward', 'result')
                for e in events
            )
        )
        if stats.get('task_completed') is True and not has_battle_settlement:
            if expected_task == 'VersionActivity' and out.get('terminal_reason') in (
                'version_activity_no_attempts',
                'version_activity_nothing_enabled',
            ):
                pass
            else:
                return result(
                    'needs_verification',
                    '战斗任务缺少胜利/失败战斗结算弹窗证据；不能仅凭进出界面判定完成',
                    'battle_settlement_missing',
                )
        if stats.get('task_completed') is not True:
            if not has_battle_settlement:
                bt_reason = (
                    '战斗任务未开启或未进入战斗，未观测到胜利/失败战斗结算弹窗'
                    if out['terminal_reason'] in ('not_open', 'cooldown', 'ticket_insufficient', 'no_teammate')
                    else '战斗任务未观测到胜利/失败战斗结算弹窗，未完成'
                )
                return result('needs_verification', bt_reason, 'battle_settlement_missing')
    if stats.get('task_completed') is not True:
        if expected_task in ADAPTERS:
            reason = '现有计数/已处理标签仅是局部观察；没有明确任务完成证明，待验证'
        else:
            reason = '尚无专用适配器且没有明确完成证明；程序退出不等于完成'
        return result('needs_verification' if out['signals'] else 'unknown', reason, 'no_completion_certificate')
    if rec.get('worker_alive') is not False:
        return result('needs_verification', '完成标记未附工作进程已结束证据', 'termination_unconfirmed')
    if any(e['stats'].get('task_completed') is not True for e in dones):
        return result('needs_verification', '汇总完成标记与 done 证据不一致', 'completion_conflict')
    reasons = {str(e['stats'].get('reason') or e.get('reason') or '') for e in dones}
    if len(reasons) != 1 or (stats.get('reason') and stats['reason'] not in reasons):
        return result('needs_verification', '多个终态原因相互冲突', 'terminal_conflict')
    courtyard_ok = _has_courtyard_proof(stats, events)
    out['courtyard_verified'] = courtyard_ok
    if not courtyard_ok:
        return result(
            'needs_verification',
            '任务尚未确认回到游戏庭院（page_main）；回到庭院后才算完成',
            'not_at_courtyard',
        )
    if historical:
        return result('needs_verification', '历史完成标记仅供当时记录对账，不能推进当前目标', 'historical_only')
    return result('completed', '本次运行身份/时间/无错误/显式完成标记与回到庭院（page_main）终态一致；未证明其他任务完成')


def read_archive(root, run_id, *, expected_config='tomoe1'):
    """Read one existing run directory. Never discover arbitrary files or execute.

    Older JSONL has no embedded run id. Directory binding is retained as source
    metadata, but archive results are always historical and never advance goals.
    """
    exp_cfg = str(expected_config or 'tomoe1').strip() or 'tomoe1'
    if (
        not isinstance(run_id, str)
        or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', run_id)
        or (exp_cfg == 'tomoe1' and 'tomoe2' in run_id.lower())
    ):
        raise ValueError('invalid_archive_run_id')
    root = Path(root).resolve()
    unresolved = root / run_id
    if unresolved.is_symlink():
        raise ValueError('unsafe_archive_path')
    directory = unresolved.resolve()
    path = directory / 'events.jsonl'
    if directory.parent != root or directory.is_symlink() or path.is_symlink() or path.resolve().parent != directory:
        raise ValueError('unsafe_archive_path')
    if not path.is_file():
        return None
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('archive_too_large')
    text = path.read_text(encoding='utf-8-sig')
    if not text.endswith('\n'):
        raise ValueError('archive_truncated')
    lines = text.splitlines()
    if len(lines) > 5000:
        raise ValueError('archive_too_many_events')
    events = [json.loads(line) for line in lines]
    if any(not isinstance(e, dict) for e in events):
        raise ValueError('archive_malformed_event')
    starts = [e for e in events if e.get('type') == 'start']
    dones = [e for e in events if e.get('type') == 'done']
    first = starts[0] if len(starts) == 1 else {}
    if first.get('config') != exp_cfg:
        raise ValueError(f'archive_config_mismatch: expected {exp_cfg}, got {first.get("config")}')
    final = dones[-1] if dones else {}
    if any('terminal' in e for e in dones) and final.get('terminal') is not True:
        final = {} # No exit timestamp may be inferred from an inner observation.
    return {'id': run_id, 'task': first.get('task'), 'config': first.get('config'), 'mode': first.get('mode'),
            'status': 'archived', 'started': first.get('ts'), 'finished': final.get('ts'),
            'stats': final.get('stats', {}), 'events': events,
            'archive_identity_basis': 'directory_name_not_embedded_run_id',
            'archive_time_basis': 'start_and_done_event_timestamps_not_process_exit_proof',
            'archive_mode_unrecorded': 'mode' not in first,
            'archive_status_note': 'archived 是资料类型，不是实际进程成功/退出结论'}
