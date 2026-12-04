"""Pure KU receipt semantics from observed fields, not a device or worker adapter.
No invented success marker/frame is accepted. Missing producer/navigation source
means new-hang and verified-skip certification are explicitly not implemented.
"""
import math
import re

FIELDS = ('ku_res_time', 'ku_stop', 'ku_hung_via', 'ku_foster_timer', 'ku_enter_not_landed')


def _count(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def timer_seconds(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{1,3}:[0-5]\d:[0-5]\d', value):
        return None
    hours, minutes, seconds = map(int, value.split(':'))
    return hours*3600+minutes*60+seconds


def assess_kekkai(stats, done_stats=(), *, historical=False):
    samples = [s for s in (stats, *done_stats) if isinstance(s, dict)]
    preexisting = any(s.get('ku_hung_via') == 'foster_timer_preexist' for s in samples)
    positive_timer = any(s.get('ku_hung_via') == 'foster_timer_preexist' and
                         timer_seconds(s.get('ku_foster_timer')) not in (None, 0) for s in samples)
    not_landed = any(_count(s.get('ku_enter_not_landed')) or s.get('ku_enter_not_landed') is True for s in samples)
    hung = any(s.get('ku_stop') == 'hung' or s.get('reason') == 'hung' for s in samples)
    if preexisting and positive_timer:
        outcome, issue = 'existing_foster_observed', 'preexisting_foster_not_new_hang'
        reason = '回执报告原有寄养进行中，无需重复蹭卡；不是本次新挂成功。缺当次新帧、跳过证书及自动回庭院证明'
    elif preexisting:
        outcome, issue = 'preexisting_foster_unverified', 'preexisting_foster_timer_invalid_or_missing'
        reason = '原有寄养标签没有有效进行中倒计时；不能证明无需再蹭，也不能算本次新挂成功'
    elif not_landed:
        outcome, issue = 'entry_not_landed', 'ku_entry_not_landed'
        reason = '回执报告进入未落地；没有随后可核实的新挂成功后置条件'
    elif hung:
        outcome, issue = 'hung_unverified', 'ku_hung_is_not_completion'
        reason = 'hung/挂卡停止标签本身不是本次挂上证明，需真实后置条件及自动回庭院回执'
    else:
        outcome, issue = 'new_hang_unverified', 'ku_new_hang_postcondition_missing'
        reason = '尚缺可核实的新挂/无需再蹭生产者与新帧证明；不以 task_completed 标记代替真实后置条件'
    return {'outcome': outcome, 'issue': issue, 'reason': reason,
            'historical': bool(historical), 'existing_foster_observed': bool(preexisting and positive_timer),
            'entry_not_landed_observed': not_landed, 'new_hang_proven': False,
            'skip_certificate_supported': False, 'new_hang_certificate_supported': False,
            'cleanup_proven': False, 'observation_is_current_page': False,
            'current_skip_authorized': False, 'producer_adapter_missing': True}
