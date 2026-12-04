"""Advance identified Delegation NPC dialogue without replaying business inputs."""
from pathlib import Path
from time import monotonic
import cv2
import numpy as np
from module.atom.image import RuleImage
from module.atom.ocr import RuleOcr
from module.exception import TaskRecoveryFailed

ASSETS = Path(__file__).resolve().parent / 'd'
SKIP = RuleImage(roi_front=(654,514,89,41), roi_back=(654,514,89,41), threshold=.94,
                 method='Template matching', file=str(ASSETS / 'dialogue_skip.png'))
PANEL = RuleImage(roi_front=(300,573,140,26), roi_back=(300,573,140,26), threshold=.94,
                  method='Template matching', file=str(ASSETS / 'dialogue_panel.png'))

PANEL_NATIVE = RuleImage(roi_front=(300,573,140,26), roi_back=(300,573,140,26), threshold=.96,
                         method='Template matching', file=str(ASSETS / 'dialogue_panel_native.png'))
STORY_PANEL = RuleImage(roi_front=(320,590,200,20), roi_back=(320,590,200,20), threshold=.96,
                       method='Template matching', file=str(ASSETS / 'dialogue_story_panel.png'))
STORY_NAMEPLATE = RuleImage(roi_front=(807,536,42,39), roi_back=(807,536,42,39), threshold=.96,
                           method='Template matching', file=str(ASSETS / 'dialogue_story_nameplate.png'))

def _story_panel_layout(image):
    if not isinstance(image, np.ndarray) or image.shape != (720,1280,3):
        return False
    # The translucent low-texture wave strip changes correlation with the map
    # behind it. Keep a tight absolute color budget, then require text identity.
    panel = image[590:610,320:520].astype(np.int16)
    return np.abs(panel - STORY_PANEL.image.astype(np.int16)).mean() <= 8


def _semantic_story(task):
    image = task.device.image
    if not _story_panel_layout(image):
        return False
    header = image[535:577,807:979].astype(np.int16)
    red = (header[:,:,0] > 70) & (header[:,:,0] > header[:,:,1]+18) & (header[:,:,0] > header[:,:,2]+18)
    text = image[610:695,280:890].astype(np.int16)
    strokes = (text.min(axis=2) > 175) & (text.max(axis=2)-text.min(axis=2) < 70)
    if not .2 <= red.mean() <= .8 or strokes.sum() < 20:
        return False
    name = RuleOcr(roi=(800,527,210,54), area=(800,527,210,54), mode='Single',
                   method='Default', keyword='', name='delegation_story_narrator')
    name.score = .8
    return ''.join(str(name.ocr(image) or '').split()) in ('神乐', '八百比丘尼')


def _semantic_left_story(task):
    image = task.device.image
    if not _story_panel_layout(image):
        return False
    # Yasuke speaks from the left; retain the same panel and caption checks.
    header = image[535:577,288:460].astype(np.int16)
    red = (header[:,:,0] > 70) & (header[:,:,0] > header[:,:,1]+18) & (header[:,:,0] > header[:,:,2]+18)
    text = image[610:695,280:890].astype(np.int16)
    strokes = (text.min(axis=2) > 175) & (text.max(axis=2)-text.min(axis=2) < 70)
    if not .2 <= red.mean() <= .8 or strokes.sum() < 20:
        return False
    name = RuleOcr(roi=(280,527,210,54), area=(280,527,210,54), mode='Single',
                   method='Default', keyword='', name='delegation_left_narrator')
    name.score = .8
    return ''.join(str(name.ocr(image) or '').split()) == '弥助'


def _panel_visible(task):
    return (task.appear(PANEL) or task.appear(PANEL_NATIVE) or task.appear(STORY_PANEL)
            or _story_panel_layout(task.device.image))

def dialogue_visible(task):
    if task.appear(task.I_REWARDS_DONE):
        return False
    image = task.device.image
    return (isinstance(image, np.ndarray) and image.shape == (720,1280,3)
            and ((task.appear(SKIP) and (task.appear(PANEL) or task.appear(PANEL_NATIVE)))
                 or (((task.appear(STORY_PANEL) and task.appear(STORY_NAMEPLATE)) or _semantic_story(task) or _semantic_left_story(task))
                     and not task.appear(task.I_D_CONFIRM) and not task.appear(task.I_D_CANCEL))))

def _text(image):
    return cv2.cvtColor(image[610:695,280:890], cv2.COLOR_RGB2GRAY).copy()

def _changed(a,b):
    return np.mean(np.abs(a.astype(np.int16)-b.astype(np.int16)) > 20) > .002

def advance_delegation_dialogue(task):
    """Two stable fresh observations per caption, one bottom input per transition."""
    # A dispatch choice is handled by delegate_one, never by caption advancing.
    # check_reward separately rejects that foreground before any reward input.
    if task.appear(task.I_REWARDS_DONE) or task.appear(task.I_D_CONFIRM) or task.appear(task.I_D_CANCEL):
        return False
    if not dialogue_visible(task):
        if task.appear(SKIP) or _panel_visible(task) or task.appear(STORY_NAMEPLATE):
            raise TaskRecoveryFailed('Delegation dialogue identity is incomplete')
        return False
    device = task.device
    generation = device._escape_generation
    invitation = getattr(device, '_accepted_invitation_generation', 0)
    guard = getattr(device, '_task_flow_guard', None)
    frame = device.image_frame_id
    deadline = monotonic() + device.performance.timeout(360)
    captures = 0
    def finished():
        if task.appear(task.I_REWARDS_DONE):
            return True
        if task.appear(task.I_D_CONFIRM) and task.appear(task.I_D_CANCEL):
            return True
        if task.appear(SKIP) or _panel_visible(task) or task.appear(STORY_NAMEPLATE):
            return False
        return any(task.appear(marker) for marker in (
            task.I_REWARDS_MIN, task.I_D_START, task.I_D_BACK,
            task.I_REWARDS_GET, task.I_REWARDS_DONE, task.I_REWARDS_FALSE,
            task.I_D_CONFIRM))
    def observe(predicate):
        def check():
            nonlocal frame,captures
            captures += 1
            if (captures > 128 or monotonic() >= deadline
                    or device.image_frame_id is None or device.image_frame_id == frame
                    or device._escape_generation != generation
                    or getattr(device,'_accepted_invitation_generation',0) != invitation
                    or task.device is not device
                    or getattr(device,'_task_flow_guard',None) is not guard):
                raise TaskRecoveryFailed('Delegation dialogue observation interrupted or exhausted')
            frame = device.image_frame_id
            return predicate()
        return check
    for _ in range(16):
        previous = None
        def stable_caption():
            nonlocal previous
            if not dialogue_visible(task):
                return finished()
            current = _text(device.image)
            stable = previous is not None and not _changed(previous,current)
            previous = current
            return stable
        task._ui_verify(observe(stable_caption), [], timeout=12)
        if not dialogue_visible(task):
            return True
        before = _text(device.image)
        choice = next((rule for rule in (task.I_CHAT_1,task.I_CHAT_2)
                       if task.appear(rule)), None)
        if choice is not None:
            roi = tuple(choice.roi_front)
            task._ui_verify(observe(lambda: dialogue_visible(task)
                and task.appear(choice) and tuple(choice.roi_front)==roi), [], timeout=12)
            before = _text(device.image)
            x,y,w,h=roi
            point=(x+w//2,y+h//2)
            name='DELEGATION_DIALOGUE_CHOICE:'+choice.name
        else:
            point=(450,643)
            name='DELEGATION_DIALOGUE_ADVANCE'
        pending = getattr(device, '_delegation_dialogue_pending', None)
        if pending is not None and not _changed(pending, before):
            raise TaskRecoveryFailed('Delegation dialogue caption already received an unverified input')
        source_frame = device.image_frame_id
        source_time = monotonic()
        source_progress = getattr(device, '_task_flow_progress_generation', 0)
        source_identity = device.image[527:610,300:1010].copy()
        def owns(actual):
            return (task.device is device and actual == point
                    and device.image_frame_id == source_frame
                    and 0 <= monotonic()-source_time <= 2
                    and device._escape_generation == generation
                    and getattr(device, '_accepted_invitation_generation', 0) == invitation
                    and getattr(device, '_task_flow_guard', None) is guard
                    and getattr(device, '_task_flow_progress_generation', 0) == source_progress
                    and not getattr(device, '_handling_invitation', False)
                    and np.array_equal(source_identity, device.image[527:610,300:1010])
                    and not _changed(before, _text(device.image))
                    and (choice is None or task.appear(choice)))
        device._delegation_dialogue_pending = before.copy()
        if device.click(*point,control_name=name,before_dispatch=owns) is False:
            raise TaskRecoveryFailed('Delegation dialogue input was blocked')
        frame = device.image_frame_id
        # An unchanged caption never receives a second input. Shared receipt
        # protection remains intact; only verified text/foreground progress counts.
        task._ui_verify(observe(lambda: finished() or (dialogue_visible(task)
                               and (_changed(before,_text(device.image))
                                    or (choice is not None and not task.appear(choice))))),
                        [name], timeout=12)
        device._delegation_dialogue_pending = None
        if finished():
            task._ui_verify(observe(finished), [], timeout=12)
            return True
    raise TaskRecoveryFailed('Delegation dialogue exceeded sixteen transitions')
