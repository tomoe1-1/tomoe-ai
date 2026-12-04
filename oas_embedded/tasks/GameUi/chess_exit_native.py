"""Recognize the supplied Chess leave modal; dispatch once, verify a result page."""
from functools import lru_cache
from pathlib import Path
import time

import cv2
import numpy as np

from module.atom.click import RuleClick
from module.base.action_result import ActionStatus, Observation
from module.exception import TaskRecoveryFailed

ANCHORS = (
    ('question', (553, 295, 218, 40)),
    ('cancel', (437, 408, 180, 64)),
    ('confirm', (665, 408, 178, 64)),
)
CONFIRM = RuleClick(roi_front=(709, 424, 90, 25), roi_back=(709, 424, 90, 25),
                    name='CHESS_NATIVE_EXIT_CONFIRM')


@lru_cache(maxsize=3)
def _template(name):
    path = Path(__file__).parent / 'page' / f'chess_native_exit_{name}.png'
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError('Missing Chess leave-dialog anchor: ' + name)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def native_exit_anchor_count(frame):
    if not isinstance(frame, np.ndarray) or frame.shape != (720, 1280, 3):
        return 0
    count = 0
    for name, (x, y, w, h) in ANCHORS:
        crop = frame[y:y+h, x:x+w]
        template = _template(name)
        score = float(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0])
        difference = float(np.mean(np.abs(crop.astype(np.int16)-template.astype(np.int16))))
        if np.isfinite(score) and score >= .96 and difference <= 12:
            count += 1
    return count


def native_exit_visible(frame):
    return native_exit_anchor_count(frame) == 3


def confirm_native_exit(task, *, deadline, return_to_lobby):
    device = task.device
    source = Observation.capture(device)
    owner = getattr(device, '_task_flow_guard', None)
    progress = getattr(device, '_task_flow_progress_generation', 0)
    if getattr(device, '_chess_native_exit_pending', False):
        raise TaskRecoveryFailed('Chess leave input remains uncertain; refusing replay')

    def owned(expected_progress=0):
        return (task.device is device
                and owner is not None and getattr(owner, '_entered', False) is True
                and getattr(owner, 'task', None) is task
                and getattr(owner, 'device', None) is device
                and getattr(device, '_task_flow_guard', None) is owner
                and source.same_context(Observation.capture(device))
                and getattr(device, '_task_flow_progress_generation', 0) == progress+expected_progress
                and not getattr(device, '_handling_invitation', False)
                and time.monotonic() < deadline)

    seen = {source.frame_id}
    for _ in range(2):
        if not owned():
            raise TaskRecoveryFailed('Chess leave ownership changed')
        task.screenshot()
        frame = getattr(device, 'image_frame_id', None)
        if (frame is None or frame in seen or not owned()
                or not native_exit_visible(device.image)):
            raise TaskRecoveryFailed('Chess leave needs two distinct source frames')
        seen.add(frame)
    source_confirmed_at = time.monotonic()
    source_frame = getattr(device, 'image_frame_id', None)

    def before_dispatch(point):
        if (not owned() or time.monotonic()-source_confirmed_at > 2.0
                or not (709 <= point[0] < 799 and 424 <= point[1] < 449)):
            return False
        current = getattr(device, 'image_frame_id', None)
        return (owned() and current is not None and current == source_frame
                and native_exit_visible(device.image))

    # Persist before dispatch: an exception or blocked/uncertain receipt cannot authorize replay.
    device._chess_native_exit_pending = True
    receipt = task.click_result(CONFIRM, before_dispatch=before_dispatch,
                                prepare_confirmation=False)
    if receipt.status != ActionStatus.DISPATCHED or not owned():
        raise TaskRecoveryFailed('Chess leave input was not confirmed dispatched')
    remaining = min(12.0, deadline-time.monotonic())
    if remaining <= 0:
        raise TaskRecoveryFailed('Chess leave verification deadline expired')

    def result_page():
        return (owned() and native_exit_anchor_count(device.image) == 0
                and task.chess_result_flow_visible())

    task.verify_action_result(receipt, result_page, (CONFIRM,),
                              evidence='Chess result or lobby after leave',
                              timeout=remaining, max_frames=48)
    if not owned(expected_progress=1):
        raise TaskRecoveryFailed('Chess leave ownership changed after verification')
    device._chess_native_exit_pending = False
    if return_to_lobby:
        return task.return_to_chess_lobby()
    return True
