"""One verified material-slider gesture followed by one bounded submission."""
import re
import time
from datetime import date

import cv2
import numpy as np

from module.atom.click import RuleClick
from module.atom.ocr import RuleOcr
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from module.logger import logger


ROWS = (166, 289, 412, 535)


def _scope(task, device):
    guard = getattr(device, '_task_flow_guard', None)
    if (task.device is not device or guard is None
            or getattr(guard, 'task', None) is not task
            or getattr(guard, 'device', None) is not device
            or getattr(guard, '_entered', False) is not True
            or getattr(guard, 'command', None) != 'CollectiveMissions'
            or getattr(device, '_handling_invitation', False)):
        raise TaskRecoveryFailed('Collective material ownership is unavailable')
    return (id(guard), getattr(device, '_escape_generation', 0),
            getattr(device, '_accepted_invitation_generation', 0),
            getattr(device, '_task_flow_progress_generation', 0), date.today(),
            task.current_mission)


def _counter(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 3
            or any(type(v) is not int for v in value)):
        raise TaskRecoveryFailed('Collective material quantity is unreadable')
    current, remaining, total = value
    if current < 0 or remaining < 0 or total < 0 or current + remaining != total:
        raise TaskRecoveryFailed('Collective material quantity is inconsistent')
    return current, remaining, total


def _daily_counts(task, device):
    scope = _scope(task, device)
    seen = {getattr(device, 'image_frame_id', None)}
    values = []
    rule = RuleOcr(roi=(150,405,320,60), area=(150,405,320,60),
                   mode='Full', method='Default', keyword='', name='cm_slider_daily_count')
    for _ in range(2):
        task.screenshot()
        frame = device.image_frame_id
        if frame is None or frame in seen or _scope(task, device) != scope:
            raise TaskRecoveryFailed('Collective daily limit needs two fresh owned frames')
        seen.add(frame)
        if not task._collective_panel_visible():
            raise TaskRecoveryFailed('Collective daily limit is not on the mission panel')
        overall = _counter(task.O_CM_NUMBER.ocr(device.image))
        text = ''.join(re.sub(r'\s+', '', item.ocr_text) for item in
                       rule.detect_and_ocr(device.image, logDisplay=False))
        match = re.fullmatch(r'今日已完成(\d+)次', text)
        if (not match or overall[2] != 30 or int(match[1]) not in (*range(11), 30)):
            raise TaskRecoveryFailed('Collective daily submission cap is unknown')
        values.append((int(match[1]), overall[0]))
        if device.image_frame_id != frame or _scope(task, device) != scope:
            raise TaskRecoveryFailed('Collective daily limit changed while reading')
    if values[0] != values[1]:
        raise TaskRecoveryFailed('Collective daily limit is unstable')
    return values[-1]


def _state(task, device, scope):
    frame, image = device.image_frame_id, device.image
    observed = time.monotonic()
    if (frame is None or getattr(image, 'shape', ()) != (720,1280,3)
            or _scope(task, device) != scope or not task.appear(task.I_CM_PRESENT)
            or task.appear(task.I_UI_REWARD, threshold=.6)):
        raise TaskRecoveryFailed('Collective material slider panel is not verified')
    rule = RuleOcr(roi=(510,51,270,45), area=(510,51,270,45), mode='Single',
                   method='Default', keyword='', name='cm_slider_submit_count')
    text = re.sub(r'\s+', '', str(rule.ocr(image) or ''))
    match = re.fullmatch(r'将提交(\d+)次任务', text)
    if match is None:
        raise TaskRecoveryFailed('Collective planned submission count is unknown')
    quantities = tuple(_counter(rule.ocr(image)) for rule in (
        task.O_CM_1_MATTER, task.O_CM_2_MATTER, task.O_CM_3_MATTER, task.O_CM_4_MATTER))
    if (device.image_frame_id != frame or device.image is not image
            or _scope(task, device) != scope
            or time.monotonic()-observed >= device.performance.timeout(12)):
        raise TaskRecoveryFailed('Collective slider read became stale')
    return int(match[1]), quantities, frame, image, observed


def _thumb(task, image, row):
    y = ROWS[row]
    template = task.I_CM_MATTER.image
    result = cv2.matchTemplate(image[y-36:y+37,680:902], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, point = cv2.minMaxLoc(result)
    if not np.isfinite(score) or score < task.I_CM_MATTER.threshold:
        raise TaskRecoveryFailed('Collective selected-row slider thumb is not recognized')
    return (680+point[0]+template.shape[1]//2,
            y-36+point[1]+template.shape[0]//2)


def _swipe_once(task, device, scope, source, target, state, token):
    name = 'CM_MATERIAL_SLIDER_FULL_ONCE'
    frozen = state[3].copy()
    if device.handle_control_check(name) is False:
        raise TaskRecoveryFailed('Collective material slider input was blocked')
    # Recheck after the real Device gate (which may sleep or trigger recovery).
    _, _, frame, image, observed = state
    if (task.device is not device or _scope(task, device) != scope
            or device.image_frame_id != frame or device.image is not image
            or not np.array_equal(device.image, frozen)
            or time.monotonic()-observed >= device.performance.timeout(12)):
        raise TaskRecoveryFailed('Collective material slider source became stale before input')
    device._invalidate_image_batch_cache()
    if (_scope(task, device) != scope or device.image_frame_id != frame
            or device.image is not image or not np.array_equal(device.image, frozen)
            or time.monotonic()-observed >= device.performance.timeout(12)):
        raise TaskRecoveryFailed('Collective material slider ownership changed before input')
    method = device.config.script.device.control_method
    # A returned/raised backend call may already have moved the thumb. Never
    # reopen and replay this input until the complete transaction is verified.
    device._collective_material_submit_pending = token
    if method == 'window_message':
        result = device.swipe_window_message(source, target)
    elif method == 'minitouch':
        result = device.swipe_minitouch(source, target)
    elif method == 'uiautomator2':
        result = device.swipe_uiautomator2(source, target, duration=.8)
    elif method == 'scrcpy':
        result = device.swipe_scrcpy(source, target)
    else:
        result = device.swipe_adb(source, target, duration=.8)
    if result is False:
        raise TaskRecoveryFailed('Collective material slider backend result is uncertain')
    logger.info(f'Collective material slider full gesture: {source} -> {target}')


def donate_full_material(task):
    """Keep the largest-stock row; never use random plus clicks or replay input."""
    device = task.device
    original_scope = _scope(task, device)

    def owner():
        current = _scope(task, device)
        if current[:3]+current[4:] != original_scope[:3]+original_scope[4:]:
            raise TaskRecoveryFailed('Collective material submission owner changed')
        return True

    if getattr(device, '_collective_material_submit_pending', None) is not None:
        raise TaskRecoveryFailed('Collective previous material submission is uncertain')
    initial_card, initial_overall = _daily_counts(task, device)
    owner()
    remaining = max(0, min(10-initial_card, 30-initial_overall))
    if remaining == 0:
        return False
    task.ui_click(task.C_CM_1, task.I_CM_PRESENT, interval=1.5)
    owner()
    scope = _scope(task, device)
    task.screenshot()
    first = _state(task, device, scope)
    task.screenshot()
    second = _state(task, device, scope)
    if first[:2] != second[:2] or first[2] == second[2]:
        raise TaskRecoveryFailed('Collective material source needs two stable fresh frames')
    # Do not adopt selections made by another controller or a prior uncertain attempt.
    if first[0] != 0 or any(q[0] != 0 for q in first[1]):
        raise TaskRecoveryFailed('Collective material panel contains an unexpected selection')
    row = max(range(4), key=lambda index:first[1][index][2])
    if first[1][row][2] <= 30:
        raise TaskRecoveryFailed('Collective selected material stock is too small')
    source = _thumb(task, second[3], row)
    if not 690 <= source[0] <= 718:
        raise TaskRecoveryFailed('Collective material slider is not at its left endpoint')
    token = object()
    _swipe_once(task, device, scope, source, (878,source[1]), second, token)
    seen = {first[2],second[2]}
    deadline = time.monotonic()+device.performance.timeout(12)
    previous = None
    while time.monotonic() < deadline:
        task.screenshot()
        state = _state(task, device, scope)
        count, quantities, frame, image, observed = state
        if frame in seen:
            raise TaskRecoveryFailed('Collective full slider requires new frames')
        seen.add(frame)
        thumb = _thumb(task,image,row)
        valid = (count == remaining and 863 <= thumb[0] <= 890
                 and quantities[row][0] > first[1][row][0]
                 and quantities[row][0] % count == 0
                 and all(q[2] == initial[2] for q,initial in zip(quantities,first[1]))
                 and all(quantities[i] == first[1][i] for i in range(4) if i != row))
        if count > remaining:
            raise TaskRecoveryFailed('Collective full slider exceeds the verified daily cap; no submission')
        if time.monotonic() >= deadline or _scope(task,device) != scope or device.image_frame_id != frame:
            raise TaskRecoveryFailed('Collective full slider evidence became stale')
        if valid and previous == state[:2]:
            break
        previous = state[:2] if valid else None
    else:
        raise TaskRecoveryFailed('Collective full slider did not produce a verified nonzero selection')
    source_image = image.copy()
    def submit_guard(point):
        if (task.device is device and _scope(task,device) == scope
                and getattr(device, '_collective_material_submit_pending', None) is token
                and device.image_frame_id == frame and np.array_equal(device.image,source_image)
                and time.monotonic()-observed < device.performance.timeout(12)
                and 620 <= point[0] < 658 and 615 <= point[1] < 641):
            return True
        return False
    control = RuleClick((620,615,38,26),(620,615,38,26),name='CM_MATERIAL_SUBMIT_ONCE')
    receipt = task.click_result(control,before_dispatch=submit_guard,prepare_confirmation=False)
    if receipt.status != ActionStatus.DISPATCHED:
        if (receipt.status == ActionStatus.BLOCKED and _scope(task,device) == scope
                and getattr(device, '_collective_material_submit_pending', None) is token):
            device._collective_material_submit_pending = None
        raise TaskRecoveryFailed('Collective material submission was not safely dispatched')

    task.verify_action_result(receipt,lambda:owner() and task.appear(task.I_UI_REWARD),[control],
                              evidence='Collective material submission reward appeared',timeout=12)
    for _ in range(2):
        owner()
        closed = task._dismiss_collective_reward()
        owner()
        if not closed:
            break
    else:
        task.screenshot()
        if task.appear(task.I_UI_REWARD):
            raise TaskRecoveryFailed('Collective material submission has extra reward panels')
    owner()
    final_card, final_overall = _daily_counts(task, device)
    owner()
    if (final_card != initial_card+count or final_overall != initial_overall+count):
        raise TaskRecoveryFailed('Collective material submission has no exact verified mission progress')
    if getattr(device,'_collective_material_submit_pending',None) is not token:
        raise TaskRecoveryFailed('Collective material submission ownership changed')
    device._collective_material_submit_pending = None
    return True
