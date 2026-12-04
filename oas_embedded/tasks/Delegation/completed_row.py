"""Open only the completed delegation row identified in fresh list frames."""
from math import isfinite
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from tasks.Delegation.dialogue import dialogue_visible


def click_completed_row(task):
    if not task.ocr_appear(task.O_D_DONE, interval=1):
        return False
    device = task.device
    guard = getattr(device, '_task_flow_guard', None)
    context = (getattr(device, '_escape_generation', 0),
               getattr(device, '_accepted_invitation_generation', 0))
    frame = device.image_frame_id
    rect = tuple(task.O_D_DONE.area)

    def valid(area):
        if len(area) != 4 or not all(isfinite(v) for v in area):
            return False
        x, y, w, h = area
        # One completion label, not a merged polygon spanning several rows.
        return 804 <= x < x+w <= 1115 and 129 <= y < y+h <= 568 and 10 <= w <= 140 and 10 <= h <= 65

    if not valid(rect):
        raise TaskRecoveryFailed('Delegation completion OCR is outside one list row')

    def stable_row():
        nonlocal frame
        fresh = device.image_frame_id
        if (frame is None or fresh is None or fresh == frame
                or task.device is not device or getattr(device, '_task_flow_guard', None) is not guard
                or (getattr(device, '_escape_generation', 0), getattr(device, '_accepted_invitation_generation', 0)) != context):
            raise TaskRecoveryFailed('Delegation completion observation interrupted')
        frame = fresh
        if (not task.appear(task.I_REWARDS_MIN) or task.appear(task.I_D_CONFIRM)
                or task.appear(task.I_D_CANCEL)):
            return False
        if not task.ocr_appear(task.O_D_DONE):
            return False
        area = tuple(task.O_D_DONE.area)
        return valid(area) and all(abs(a-b) <= 4 for a, b in zip(area, rect))

    task._ui_verify(stable_row, [], timeout=8)
    x, y, w, h = rect
    # Ribbon taps are ignored; the reward icon opens an item tooltip. Use the
    # blank bottom strip of this completed card, below its icon/cost controls.
    hotspot = (int(x+w+80), int(y+h+52), 90, 12)
    if (hotspot[0] < 974 or hotspot[1] < 129
            or hotspot[0] + hotspot[2] > 1255 or hotspot[1] + hotspot[3] > 652):
        raise TaskRecoveryFailed('Delegation completed-row card body outside list')
    target = RuleClick(roi_front=hotspot,
                       roi_back=hotspot,
                       name='DELEGATION_COMPLETED_ROW', profile='High')
    receipt = task.click_result(target, interval=1)
    if receipt.status in (ActionStatus.BLOCKED, ActionStatus.UNCERTAIN):
        raise TaskRecoveryFailed('Delegation completed-row input not safely dispatched')

    def reward_open():
        # A dispatch offer is a wrong destination, even if its background arrow matches.
        if task.appear(task.I_D_CONFIRM) or task.appear(task.I_D_CANCEL):
            raise TaskRecoveryFailed('Delegation dispatch offer opened instead of completed reward')
        return dialogue_visible(task) or (not task.appear(task.I_REWARDS_MIN) and any(task.appear(marker) for marker in (
            task.I_REWARDS_GET, task.I_REWARDS_DONE, task.I_REWARDS_FALSE, task.I_REWARDS_CHAT)))

    task.verify_action_result(receipt, reward_open, [target], evidence='completed delegation reward opened', timeout=12)
    return True
