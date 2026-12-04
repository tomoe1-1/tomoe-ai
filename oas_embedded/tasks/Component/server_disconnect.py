"""Reject disconnected-server foregrounds before using the visible background.

This detector performs no input or scheduling. The disabled Restart task must
not be silently enabled, and a modal disappearing is not business completion.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from module.exception import TaskRecoveryFailed

REGIONS = {'question': (438, 310, 402, 40), 'confirm': (578, 376, 131, 58)}


@lru_cache(maxsize=2)
def _template(name):
    path = Path(__file__).resolve().parent / 'disconnect' / (name + '.png')
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1), cv2.COLOR_BGR2RGB)


def matches(image, name):
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return False
    x, y, w, h = REGIONS[name]
    patch = image[y:y+h, x:x+w]
    template = _template(name)
    return (cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0] >= .96
            and np.abs(patch.astype(np.int16) - template.astype(np.int16)).mean() <= 15)


def _context(task):
    device = task.device
    return (getattr(device, '_task_flow_guard', None),
            getattr(device, '_escape_generation', 0),
            getattr(device, '_accepted_invitation_generation', 0),
            getattr(device, '_task_flow_progress_generation', 0),
            getattr(device, '_handling_invitation', False))


def reject_server_disconnect(task):
    device = task.device
    # The generic orange confirmation button alone cannot identify this modal.
    if not matches(device.image, 'question'):
        return False
    if not matches(device.image, 'confirm'):
        raise TaskRecoveryFailed('Server disconnect question visible; modal identity incomplete')
    context = _context(task)
    frame = getattr(device, 'image_frame_id', None)
    device.screenshot()  # Direct device capture avoids recursing into BaseTask.
    current = _context(task)
    if (task.device is not device or current[0] is not context[0]
            or current[1:] != context[1:] or current[-1]):
        raise TaskRecoveryFailed('Server disconnect observation context changed')
    fresh = getattr(device, 'image_frame_id', None)
    if frame is None or fresh is None or frame == fresh:
        raise TaskRecoveryFailed('Server disconnect requires distinct fresh frame identities')
    if not all(matches(device.image, name) for name in REGIONS):
        raise TaskRecoveryFailed('Server disconnect foreground changed; background input refused')
    raise TaskRecoveryFailed('Server disconnected: reconnect required; task incomplete, no background input')
