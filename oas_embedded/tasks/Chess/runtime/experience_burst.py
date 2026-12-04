"""Bounded experience purchases with one cumulative receipt per batch."""
import time

from module.exception import TaskRecoveryFailed
from module.logger import logger
from module.tomoe_trace import record_chess_tactical


def run_experience_burst(task, button, cost):
    device = task.device
    previous = getattr(task, '_experience_burst_pending', None)
    game = getattr(getattr(task, 'chess_state', None), 'game_number', 0)
    if previous and previous['key'][0] == game:
        return _settle(task, previous)  # Observation only; never resume inputs.
    if getattr(task, '_experience_pending', None) or _other_payment(task):
        return 'unknown'
    if device.handle_control_check('CHESS_EXPERIENCE_BATCH') is False or task.device is not device:
        return 'no_progress'
    source = None
    for _ in range(2):
        before = getattr(device, 'image_frame_id', None)
        task.screenshot()
        observed = time.monotonic()
        frame = getattr(device, 'image_frame_id', None)
        key = task._experience_context()
        remaining = task._read_remaining_time()
        state = (task._read_level(), task._read_shop_gold(), task._read_experience_counter())
        if (task.device is not device or frame is None or frame == before
                or getattr(device, 'image_frame_id', None) != frame
                or key[0] <= 0 or key[1] is None or key[2] not in ('备', '战')
                or remaining is None or remaining < 5
                or getattr(device, '_handling_invitation', False)
                or getattr(device, '_await_recovery_frame', False)
                or _other_payment(task)
                or not _targets(task, button)
                or task._experience_context() != key):
            return 'no_progress'
        if source is not None and source[:2] != (key, state):
            return 'no_progress'
        source = (key, state, observed, remaining)
    key, (level, gold, counter), observed, remaining = source
    if level is None or gold is None or counter is None or level >= task._lineup_final_level():
        return 'no_progress'
    current, total = counter
    gain = task.EXPERIENCE_GAIN
    if cost <= 0 or gain <= 0 or current >= total:
        return 'no_progress'
    needed = (total - current + gain - 1) // gain
    reserve = task._economy_reserve_for_level(level)
    # Start only when the entire remaining level fits above the reserve.
    # Never turn an unaffordable/capped level into partial experience buys.
    if needed <= 0 or needed > 32 or gold - needed * cost < reserve:
        return 'no_progress'
    count = needed
    deadline = min(time.monotonic() + 16, observed + remaining - 2)
    if key[2] == '备':
        for field in ('_preparation_work_deadline', '_preparation_economy_deadline'):
            value = getattr(task, field, None)
            if value is not None:
                deadline = min(deadline, value)
    pending = dict(device=device, key=key, level=level, gold=gold,
                   experience=counter, cost=cost, gain=gain, planned=count,
                   sent=0, attempted=0, deadline=deadline, receipt_deadline=None)
    task._experience_burst_pending = pending
    logger.info(f'Chess experience batch: level={level}, counter={counter}, planned={count}, interval>=0.4s')
    fields = ('_skip_human_click_gap', '_time_critical_clicks')
    prior = {name: (hasattr(device, name), getattr(device, name, None)) for name in fields}
    device._skip_human_click_gap = True
    device._time_critical_clicks = True
    last_dispatch = None
    try:
        for _ in range(count):
            if last_dispatch is not None:
                time.sleep(max(0, .4 - (time.monotonic() - last_dispatch)))
            if time.monotonic() >= deadline:
                break
            point = task.C_EXPERIENCE_CENTER.coord()

            def guard(position):
                nonlocal last_dispatch
                before = getattr(device, 'image_frame_id', None)
                task.screenshot()
                at = time.monotonic()
                frame = getattr(device, 'image_frame_id', None)
                left = task._read_remaining_time()
                allowed = (task.device is device and position == point
                    and frame is not None and frame != before
                    and getattr(device.image, 'shape', ()) == (720, 1280, 3)
                    and not getattr(device, '_handling_invitation', False)
                    and not getattr(device, '_await_recovery_frame', False)
                    and task._experience_context() == key
                    and not _other_payment(task)
                    and left is not None and left >= 3
                    and _targets(task, button)
                    and task.device is device and task._experience_context() == key
                    and getattr(device, 'image_frame_id', None) == frame
                    and time.monotonic() < min(deadline, at + left - 2))
                if allowed:
                    # Reserve before the physical backend: an exception may
                    # follow actual payment and must never permit replay.
                    pending['sent'] += 1
                    last_dispatch = time.monotonic()
                return allowed

            prior_sent = pending['sent']
            pending['attempted'] += 1
            try:
                result = device.click(*point, control_check=False,
                    control_name='CHESS_EXPERIENCE_BATCH',
                    before_dispatch=guard)
            except TaskRecoveryFailed:
                if pending['sent'] == prior_sent:
                    break  # Proven rejection before the backend.
                raise
            if result is False:
                break
    finally:
        for name, (existed, value) in prior.items():
            if existed:
                setattr(device, name, value)
            else:
                delattr(device, name)
        if pending['sent']:
            pending['receipt_deadline'] = time.monotonic() + 8
        else:
            task._experience_burst_pending = None
    if not pending['sent']:
        return 'no_progress'
    return _settle(task, pending)


def _other_payment(task):
    if getattr(task, '_experience_pending', None) or getattr(task, '_shop_purchase_pending', None):
        return True
    refresh = getattr(task, '_refresh_pending', None)
    if refresh:
        key = refresh.get('key')
        current = (getattr(getattr(task, 'chess_state', None), 'game_number', 0), task._read_round_number())
        return not key or key[:2] == current
    return False


def _targets(task, button):
    rules = [button, task.I_SELECT_GRIGRI, task.I_USE_SOUL,
             task.I_SELECT_SOUL_1, task.I_SELECT_SOUL_2, task.I_SELECT_SOUL_3]
    task.prepare_appear_cache(rules)
    return (task.appear(button) and not task.appear(task.I_SELECT_GRIGRI)
            and not task.appear(task.I_USE_SOUL) and not task._discover_choices())


def _settle(task, pending):
    if getattr(task, '_experience_burst_pending', None) is not pending:
        return 'unknown'
    device = pending['device']
    deadline = pending.get('receipt_deadline')
    if not pending['sent'] or deadline is None:
        return 'unknown'
    if time.monotonic() >= deadline:
        _unknown(task, pending, 'exact_receipt_expired')
        return _reconcile_progress(task, pending)
    frames = set()
    confirmations = 0
    expected = pending['experience'][0] + pending['gain'] * pending['sent']
    for _ in range(4):
        if time.monotonic() >= deadline:
            break
        task.screenshot()
        frame = getattr(device, 'image_frame_id', None)
        context = task._experience_context()
        allowed_modes = ('备', '战', '待') if pending['key'][2] == '备' else ('战', '待')
        same_context = (context[:2] == pending['key'][:2]
                        and context[3:] == pending['key'][3:] and context[2] in allowed_modes)
        if (task.device is not device or not same_context
                or getattr(task, '_experience_burst_pending', None) is not pending
                or getattr(device, '_handling_invitation', False)
                or getattr(device, '_await_recovery_frame', False)
                or task.appear(task.I_SELECT_GRIGRI) or task._discover_choices()
                or task.appear(task.I_USE_SOUL)):
            _unknown(task, pending, 'exact_context_or_modal_changed', observed_context=context)
            return 'unknown'
        level, gold, counter = task._read_level(), task._read_shop_gold(), task._read_experience_counter()
        total = pending['experience'][1]
        progressed = (counter is not None and (
            (expected < total and level == pending['level'] and counter == (expected, total))
            or (expected >= total and level == pending['level'] + 1
                and counter[0] == expected - total and counter[1] > counter[0])))
        valid = (progressed and gold == pending['gold'] - pending['cost'] * pending['sent']
                 and getattr(task, '_experience_burst_pending', None) is pending
                 and task.device is device and task._experience_context() == context
                 and getattr(device, 'image_frame_id', None) == frame
                 and time.monotonic() < deadline)
        if frame is not None and frame not in frames:
            frames.add(frame)
            confirmations = confirmations + 1 if valid else 0
        if confirmations >= 2:
            task._experience_burst_pending = None
            device.confirm_control_progress((task.C_EXPERIENCE_CENTER,))
            record_chess_tactical(task, 'level_up', level=pending['level'],
                gold=pending['gold'], planned=pending['planned'],
                sent=pending['sent'], confirmed=True)
            logger.info(f'Chess experience batch confirmed: sent={pending["sent"]}/{pending["planned"]}, level={pending["level"]}->{level}, counter={counter}, gold={gold}')
            return 'success'
    _unknown(task, pending, 'exact_goal_or_gold_unconfirmed',
             observed=(level, gold, counter) if frames else None,
             expected_experience=expected)
    if time.monotonic() >= deadline:
        return _reconcile_progress(task, pending)
    return 'unknown'


def _unknown(task, pending, reason, **details):
    """One diagnostic per failure category; never flood every state heartbeat."""
    if getattr(task, '_experience_burst_pending', None) is not pending:
        return
    logged = pending.setdefault('diagnostic_reasons', [])
    if reason in logged:
        return
    logged.append(reason)
    logger.warning(
        f'Chess experience batch unknown: reason={reason}, '
        f'sent={pending["sent"]}/{pending["planned"]}, '
        f'source={(pending["key"], pending["level"], pending["experience"], pending["gold"])}, '
        f'exact_deadline={pending.get("receipt_deadline")}, details={details}; no replay')


def _valid_counter(counter):
    return (isinstance(counter, (tuple, list)) and len(counter) == 2
            and all(isinstance(value, int) and not isinstance(value, bool) for value in counter)
            and 0 <= counter[0] < counter[1])


def _goal_reached(pending, level, counter):
    """Observe the old goal, without inferring who paid for its progress."""
    if (not isinstance(level, int) or isinstance(level, bool) or not 1 <= level <= 9
            or not _valid_counter(counter) or not _valid_counter(pending['experience'])):
        return False
    expected = pending['experience'][0] + pending['gain'] * pending['sent']
    old_total = pending['experience'][1]
    if expected < old_total:
        return (level > pending['level'] or (
            level == pending['level'] and counter[1] == old_total and counter[0] >= expected))
    target_level = pending['level'] + 1
    return (level > target_level or (
        level == target_level and counter[0] >= expected - old_total))


def _reconcile_progress(task, pending):
    """Two fresh stable observations may release an achieved goal only.

    This is not a payment receipt. The original input ledger is archived with
    payment_confirmed=False and must never authorize replay or paid training.
    The original eight-second exact receipt deadline is never extended.
    """
    now = time.monotonic()
    if (getattr(task, '_experience_burst_pending', None) is not pending
            or now < pending.get('progress_observe_after', 0)):
        return 'unknown'
    device = pending['device']
    origin = pending['key']
    if (task.device is not device
            or getattr(getattr(task, 'chess_state', None), 'game_number', 0) != origin[0]
            or getattr(device, '_escape_generation', 0) != origin[3]
            or getattr(device, '_accepted_invitation_generation', 0) != origin[4]
            or getattr(device, '_handling_invitation', False)
            or getattr(device, '_await_recovery_frame', False)):
        _unknown(task, pending, 'progress_owner_changed')
        return 'unknown'
    pending['progress_observe_after'] = now + 3
    deadline = now + 8
    used = {getattr(device, 'image_frame_id', None)}
    observations = []
    for _ in range(2):
        if time.monotonic() >= deadline:
            _unknown(task, pending, 'progress_observation_timeout')
            return 'unknown'
        task.screenshot()
        frame = getattr(device, 'image_frame_id', None)
        image = getattr(device, 'image', None)
        if (task.device is not device or frame is None or frame in used
                or getattr(task, '_experience_burst_pending', None) is not pending):
            _unknown(task, pending, 'progress_frame_not_fresh')
            return 'unknown'
        used.add(frame)
        context = task._experience_context()
        level, gold, counter = task._read_level(), task._read_shop_gold(), task._read_experience_counter()
        modal = (task.appear(task.I_SELECT_GRIGRI) or task.appear(task.I_USE_SOUL)
                 or task._discover_choices())
        final_context = task._experience_context()
        if (context[0] != origin[0] or context[1] is None or context[1] < origin[1]
                or context[2] not in ('备', '战', '待') or context[3:] != origin[3:]
                or final_context != context or modal
                or getattr(device, '_handling_invitation', False)
                or getattr(device, '_await_recovery_frame', False)
                or getattr(image, 'shape', ()) != (720, 1280, 3)
                or task.device is not device or getattr(device, 'image', None) is not image
                or getattr(device, 'image_frame_id', None) != frame
                or getattr(getattr(task, 'chess_state', None), 'game_number', 0) != context[0]
                or getattr(device, '_escape_generation', 0) != context[3]
                or getattr(device, '_accepted_invitation_generation', 0) != context[4]
                or getattr(task, '_experience_burst_pending', None) is not pending
                or time.monotonic() >= deadline):
            _unknown(task, pending, 'progress_context_or_modal_changed', observed_context=context)
            return 'unknown'
        state = (level, gold, counter)
        if (not isinstance(gold, int) or isinstance(gold, bool) or gold < 0
                or not _goal_reached(pending, level, counter)):
            _unknown(task, pending, 'progress_goal_not_observed', observed=state)
            return 'unknown'
        if observations and (context, state) != observations[0][:2]:
            _unknown(task, pending, 'progress_observation_not_stable', observed=(context, state))
            return 'unknown'
        observations.append((context, state, frame))
    if (getattr(task, '_experience_burst_pending', None) is not pending
            or task.device is not device or getattr(device, 'image', None) is not image
            or getattr(device, 'image_frame_id', None) != frame
            or getattr(getattr(task, 'chess_state', None), 'game_number', 0) != context[0]
            or getattr(device, '_escape_generation', 0) != context[3]
            or getattr(device, '_accepted_invitation_generation', 0) != context[4]
            or getattr(device, '_handling_invitation', False)
            or getattr(device, '_await_recovery_frame', False)
            or time.monotonic() >= deadline):
        return 'unknown'
    audit = dict(pending)
    audit.update(status='reconciled_progress', payment_confirmed=False,
                 reconciled_at=time.monotonic(), reconciliation=tuple(observations))
    history = list(getattr(task, '_experience_burst_audit', ()))
    history.append(audit)
    task._experience_burst_audit = history[-32:]
    task._experience_burst_pending = None
    logger.info(
        f'Chess experience goal reconciled from two fresh frames: '
        f'sent={pending["sent"]}/{pending["planned"]}, '
        f'source={(pending["level"], pending["experience"])}, '
        f'observed={observations[-1][1]}; payment remains unconfirmed, no replay')
    return 'reconciled_progress'
