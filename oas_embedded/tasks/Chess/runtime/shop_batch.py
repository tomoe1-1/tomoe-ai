"""One source-frame shop plan, bounded dispatch, one cumulative receipt.

Shop slots do not reflow when cards are bought.  Reserve the full plan's gold
and input budget before dispatch; receipt failures never resume that plan.
"""
import time

from module.exception import TaskRecoveryFailed
from module.logger import logger
from module.tomoe_trace import record_chess_shop_purchase


def _owner(task):
    device = task.device
    return (device, getattr(getattr(task, 'chess_state', None), 'game_number', 0),
            getattr(device, '_task_flow_guard', None),
            getattr(device, '_escape_generation', 0),
            getattr(device, '_accepted_invitation_generation', 0))


def _owns(task, source):
    current, old = _owner(task), source['owner']
    device = old[0]
    return (current[0] is device and current[1] == old[1]
            and current[2] is old[2] and current[3:] == old[3:]
            and not getattr(device, '_handling_invitation', False)
            and not getattr(device, '_await_recovery_frame', False)
            and getattr(device.image, 'shape', ()) == (720, 1280, 3))


def _other_payment(task):
    return (task._experience_burst_unresolved()
            or bool(getattr(task, '_experience_pending', None))
            or bool(getattr(task, '_refresh_pending', None)))


def begin_shop_batch(task):
    """Capture once before scanning; scanning and dispatch share this token."""
    device = task.device
    if (_other_payment(task) or getattr(task, '_shop_purchase_pending', None)
            or device.handle_control_check('CHESS_SHOP_BATCH') is False
            or task.device is not device):
        return None
    previous = getattr(device, 'image_frame_id', None)
    task.screenshot()
    observed = time.monotonic()
    source = dict(owner=_owner(task), frame=getattr(device, 'image_frame_id', None),
                  image=device.image, observed=observed)
    context = task._shop_purchase_context()
    remaining = task._read_remaining_time()
    gold = task._read_shop_gold()
    if (source['frame'] is None or source['frame'] == previous
            or context[0] <= 0 or context[1] is None or context[2] not in ('备', '战')
            or not isinstance(remaining, (int, float)) or remaining < 4
            or not isinstance(gold, int) or isinstance(gold, bool) or gold < 0
            or not task._is_purchase_allowed() or not task._shop_visible_for_purchase()
            or task.appear(task.I_SELECT_GRIGRI) or task.appear(task.I_USE_SOUL)
            or task._discover_choices()):
        return None
    # Includes source recognition time.  A slow scan expires instead of
    # purchasing from an arbitrarily old round/phase picture.
    deadline = min(observed + 12, observed + remaining - 2)
    if context[2] == '备':
        for field in ('_preparation_work_deadline', '_preparation_economy_deadline'):
            value = getattr(task, field, None)
            if value is not None:
                deadline = min(deadline, value)
    source.update(context=context, gold=gold, deadline=deadline)
    return source if _source_valid(task, source) else None


def _source_valid(task, source):
    device = source['owner'][0]
    return (_owns(task, source) and device.image is source['image']
            and getattr(device, 'image_frame_id', None) == source['frame']
            and time.monotonic() < source['deadline'] and not _other_payment(task))


def buy_shop_batch(task, source, targets):
    """Do not capture/OCR between inputs; at most one input per planned slot."""
    if not _source_valid(task, source) or getattr(task, '_shop_purchase_pending', None):
        logger.info('Chess shop batch source expired or changed before dispatch: '
                    f'age={time.monotonic() - source["observed"]:.3f}s, targets={len(targets)}')
        return None
    budget = getattr(task, '_shop_purchase_attempts', None)
    if budget is None:
        budget = task._shop_purchase_attempts = {}
    available, planned, used, counts = source['gold'], [], set(), {}
    purchase_limit = getattr(task, '_chess_purchase_limit', None)
    for target in targets:
        slot, name, cost = target['slot_index'], target['matched_name'], target['known_price']
        key = (source['context'][0], source['context'][1], slot, name)
        limit = purchase_limit(name) if callable(purchase_limit) else None
        if (slot in used or not isinstance(slot, int) or not 1 <= slot <= 5
                or not isinstance(cost, int) or isinstance(cost, bool) or not 1 <= cost <= 5
                or cost > available or budget.get(key, 0) >= 2
                or (limit is not None and counts.get(name, 0) >= limit)):
            continue
        planned.append(dict(target, budget_key=key))
        used.add(slot)
        counts[name] = counts.get(name, 0) + 1
        available -= cost
    if not planned:
        return []
    pending = dict(kind='shop_batch', source=source, sent=[], planned=planned)
    task._shop_purchase_pending = pending
    device = source['owner'][0]
    logger.info(f'Chess shop batch planned from one frame in '
                f'{time.monotonic() - source["observed"]:.3f}s: '
                + ', '.join(f'{t["matched_name"]}@{t["slot_index"]}' for t in planned))
    flags = ('_skip_human_click_gap', '_time_critical_clicks')
    prior = {name: (hasattr(device, name), getattr(device, name, None)) for name in flags}
    device._skip_human_click_gap = device._time_critical_clicks = True
    try:
        for target in planned:
            # Device's cooperative stop/invitation/recovery gate still runs.
            # If it captures or changes ownership, the source token expires.
            if (not _source_valid(task, source)
                    or device.handle_control_check('CHESS_SHOP_BATCH') is False):
                break
            point = target['click_rule'].coord()
            rejected = False

            def guard(position):
                nonlocal rejected
                allowed = (position == point and _source_valid(task, source)
                           and getattr(task, '_shop_purchase_pending', None) is pending
                           and getattr(task, '_shop_purchase_attempts', None) is budget
                           and budget.get(target['budget_key'], 0) < 2)
                rejected = not allowed
                if allowed:
                    # Reserve before the physical backend, including unknown
                    # exceptions after a successful hardware submission.
                    budget[target['budget_key']] = budget.get(target['budget_key'], 0) + 1
                    pending['sent'].append(target)
                return allowed

            try:
                result = device.click(*point, control_check=False,
                    control_name='CHESS_SHOP_BATCH', before_dispatch=guard)
            except TaskRecoveryFailed:
                if rejected:
                    break  # Explicit pre-input rejection only.
                raise
            if result is False:
                break
    finally:
        for name, (existed, value) in prior.items():
            if existed:
                setattr(device, name, value)
            else:
                delattr(device, name)
        if not pending['sent'] and getattr(task, '_shop_purchase_pending', None) is pending:
            task._shop_purchase_pending = None
    if not pending['sent']:
        return []
    result = settle_shop_batch(task, pending)
    if result is not None and pending.get('not_bought'):
        # Only after a complete receipt proves zero payment for these slots,
        # recover hand space once. Do not interrupt the other planned cards.
        task._free_one_hand_slot_for_purchase(sell_lineup=False)
        return None  # Give the next source scan a bounded retry before refresh.
    return result


def settle_shop_batch(task, pending):
    """Observe a batch only; never dispatch or re-enter its unsent tail."""
    if getattr(task, '_shop_purchase_pending', None) is not pending:
        return None
    source = pending['source']
    if _owner(task)[1] != source['owner'][1]:
        task._shop_purchase_pending = None  # The previous game cannot replay.
        return []
    if not _owns(task, source):
        return None
    deadline, frames, previous, consecutive = time.monotonic() + 8, {source['frame']}, None, 0
    device = source['owner'][0]
    for _ in range(3):
        if time.monotonic() >= deadline:
            break
        task.screenshot()
        frame, image = getattr(device, 'image_frame_id', None), device.image
        if not _owns(task, source) or getattr(task, '_shop_purchase_pending', None) is not pending:
            return None
        context = task._shop_purchase_context()
        if context[1] is not None and context[1] != source['context'][1]:
            # A new round invalidates the old shop. Archive as unconfirmed;
            # never register purchases or resume old source coordinates.
            pending['payment_confirmed'] = False
            task._shop_purchase_last_batch = pending
            task._shop_purchase_pending = None
            logger.info('Chess shop batch source round ended; old inputs will not replay')
            return []
        if (frame is None or frame in frames or context != source['context']
                or not task._shop_visible_for_purchase()
                or task.appear(task.I_SELECT_GRIGRI) or task.appear(task.I_USE_SOUL)
                or task._discover_choices()):
            continue
        frames.add(frame)
        gold = task._read_shop_gold()
        missing = tuple(task._recognize_shop_slot(t['slot_index'], t['click_rule'],
                         expected_name=t['matched_name']) is None for t in pending['sent'])
        spent = sum(t['known_price'] for t, absent in zip(pending['sent'], missing) if absent)
        valid = (gold is not None and gold == source['gold'] - spent
                 and _owns(task, source) and task._shop_purchase_context() == context
                 and getattr(task, '_shop_purchase_pending', None) is pending
                 and device.image is image and getattr(device, 'image_frame_id', None) == frame
                 and time.monotonic() < deadline)
        evidence = (gold, missing) if valid else None
        consecutive = consecutive + 1 if evidence is not None and evidence == previous else 1
        previous = evidence
        if evidence is not None and consecutive >= 2:
            bought = [t['matched_name'] for t, absent in zip(pending['sent'], missing) if absent]
            for name in bought:
                task._register_recommended_purchase(name)
            record_purchases = getattr(task, '_chess_record_purchases', None)
            if callable(record_purchases):
                record_purchases(bought)
            pending['payment_confirmed'] = True
            pending['purchased'] = bought
            pending['not_bought'] = [t for t, absent in zip(pending['sent'], missing) if not absent]
            task._shop_purchase_last_batch = pending
            task._shop_purchase_pending = None
            # A proven consumed slot may hold a new card after a later refresh.
            # Only failed/unknown source cards retain their two-input budget.
            budget = getattr(task, '_shop_purchase_attempts', {})
            for target, absent in zip(pending['sent'], missing):
                if absent:
                    budget.pop(target['budget_key'], None)
            if bought:
                device.confirm_control_progress(tuple(t['click_rule'] for t in pending['sent']))
            record_chess_shop_purchase(task, bought)
            logger.info(f'Chess shop batch confirmed: sent={len(pending["sent"])}, bought={bought}')
            return bought
    logger.warning('Chess shop batch remains unconfirmed; retain payment lock without replay')
    return None
