"""One task-local random side input for the identified collective reward."""
from functools import lru_cache
from pathlib import Path
import random
from time import monotonic
import cv2
import numpy as np
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed

REGIONS = {'title': (523, 215, 234, 61), 'border': (430, 451, 350, 13)}


@lru_cache(maxsize=2)
def _template(name):
    path = Path(__file__).resolve().parent / 'reward' / (name + '.png')
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1), cv2.COLOR_BGR2RGB)


def reward_identity(image):
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return 0
    hits = 0
    for name, (x, y, w, h) in REGIONS.items():
        patch, template = image[y:y+h, x:x+w], _template(name)
        if (cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0] >= .96
                and np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean() <= 15):
            hits += 1
    return hits


def _context(task):
    device = task.device
    guard = getattr(device, '_task_flow_guard', None)
    if (guard is None or getattr(guard, 'task', None) is not task
            or getattr(guard, 'device', None) is not device
            or getattr(guard, '_entered', False) is not True
            or getattr(guard, 'command', None) != 'CollectiveMissions'
            or getattr(device, '_handling_invitation', False)):
        raise TaskRecoveryFailed('Collective reward requires active task scope')
    return (guard, getattr(device, '_escape_generation', 0),
            getattr(device, '_accepted_invitation_generation', 0),
            getattr(device, '_task_flow_progress_generation', 0))


def dismiss_collective_reward(task):
    device, context = task.device, _context(task)
    seen = {device.image_frame_id}

    def check():
        if task.device is not device:
            raise TaskRecoveryFailed('Collective reward device changed')
        current = _context(task)
        if current[0] is not context[0] or current[1:] != context[1:]:
            raise TaskRecoveryFailed('Collective reward context changed')

    def fresh():
        task.screenshot()
        check()
        frame = device.image_frame_id
        if frame is None or frame in seen:
            raise TaskRecoveryFailed('Collective reward needs distinct fresh frame identities')
        seen.add(frame)

    fresh()
    identity = reward_identity(device.image)
    if identity == 0 and not task.appear(task.I_UI_REWARD):
        return False
    if identity != 2:
        raise TaskRecoveryFailed('Collective reward identity incomplete')
    fresh()
    if reward_identity(device.image) != 2:
        raise TaskRecoveryFailed('Collective reward changed before dismissal')
    source_frame = device.image_frame_id
    source_time = monotonic()
    pending = getattr(device, '_collective_reward_pending', None)
    if pending is context[0]:
        raise TaskRecoveryFailed('Collective reward already received an unverified input')
    # Side strips are outside both reward (x 348..929) and task panel (x 100..1200).
    # RuleClick keeps the existing human random sampling instead of the failed
    # fixed bottom-center point. No repeated input is granted on no change.
    x = random.choice((20, 1210))
    rule = RuleClick(roi_front=(x, 285, 50, 120), roi_back=(x, 285, 50, 120),
                     name='CM_REWARD_DISMISS')
    device._collective_reward_pending = context[0]

    def boundary(_point):
        check()
        if (device.image_frame_id != source_frame or not 0 <= monotonic()-source_time <= 2
                or reward_identity(device.image) != 2):
            raise TaskRecoveryFailed('Collective reward lost before input')
        return True

    result = task.click_result(rule, before_dispatch=boundary, prepare_confirmation=False)
    if result.status != ActionStatus.DISPATCHED:
        raise TaskRecoveryFailed('Collective reward dismiss input not dispatched')

    def destination():
        check()
        return (reward_identity(device.image) == 0
                and not task.appear(task.I_UI_REWARD)
                and task._collective_panel_visible()
                and all(task.appear(marker) for marker in
                        (task.I_CM_CLOSE, task.I_CM_SWITCH, task.I_CM_RECORDS)))

    verified = task.verify_action_result(result, destination, [rule],
                    evidence='collective reward closed to identified collective panel', timeout=12)
    current = _context(task)
    if (verified.status != ActionStatus.VERIFIED or current[0] is not context[0]
            or current[1:-1] != context[1:-1] or current[-1] != context[-1]+1):
        raise TaskRecoveryFailed('Unexpected collective reward verification progress')
    device._collective_reward_pending = None
    return True
