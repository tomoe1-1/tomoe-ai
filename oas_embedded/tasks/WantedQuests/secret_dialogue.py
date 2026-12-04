"""Bounded foreground story advancement, restricted to wanted secret routes."""
from pathlib import Path
from functools import lru_cache
from time import monotonic
import cv2
import numpy as np
from module.exception import TaskRecoveryFailed
from tasks.WantedQuests.assets import WantedQuestsAssets

ASSETS=Path(__file__).resolve().parent/'wq'
@lru_cache(maxsize=4)
def _template(layout,side):
    data=(ASSETS/('secret_dialogue_'+layout+'_'+side+'.png')).read_bytes()
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data,np.uint8),1),cv2.COLOR_BGR2RGB)

def _identity(image):
    if not isinstance(image,np.ndarray) or image.shape!=(720,1280,3):
        return 0
    # The opaque lower narration band and text supplement both wave ornaments.
    if (image[690:715,320:900].mean(axis=2)<45).mean()<.85:
        return 0
    if (image[610:680,310:935].min(axis=2)>150).mean()<.003:
        return 0
    best=0
    for layout in ('battle','menu'):
        matched=0
        for side,x in (('left',430),('right',690)):
            a=image[570:602,x:x+125];b=_template(layout,side)
            if cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0]<.94 or np.abs(a.astype(np.int16)-b.astype(np.int16)).mean()>18:
                continue
            matched+=1
        best=max(best,matched)
    return best

def dialogue_visible(image):
    return _identity(image)==2

def _text(image):
    return cv2.cvtColor(image[610:685,310:935],cv2.COLOR_RGB2GRAY).copy()
def _changed(a,b):
    return np.mean(np.abs(a.astype(np.int16)-b.astype(np.int16))>20)>.002

def verify_secret_state(task,predicate,controls=(),timeout=15):
    device=task.device
    generation=device._escape_generation
    invitation=getattr(device,'_accepted_invitation_generation',0)
    guard=getattr(device,'_task_flow_guard',None)
    frame=device.image_frame_id
    def fresh():
        nonlocal frame
        current=device.image_frame_id
        if (current is None or current==frame or device._escape_generation!=generation
                or getattr(device,'_accepted_invitation_generation',0)!=invitation
                or getattr(device,'_handling_invitation',False)
                or getattr(device,'_task_flow_guard',None) is not guard):
            raise TaskRecoveryFailed('Wanted secret state requires uninterrupted fresh frames')
        frame=current
        return predicate()
    return task._ui_verify(fresh,list(controls),timeout=timeout)

def recovery_dialogue_visible(task):
    guard=getattr(task.device,'_task_flow_guard',None)
    return (guard is not None and getattr(guard,'_entered',False) is True
            and getattr(guard,'device',None) is task.device
            and getattr(guard,'command',None) in ('WantedQuests','GotoMain')
            and not getattr(task.device,'_handling_invitation',False)
            and dialogue_visible(task.device.image))

def advance_recovery_dialogue(task):
    if not recovery_dialogue_visible(task):
        raise TaskRecoveryFailed('Wanted story recovery scope or identity not verified')
    previous=getattr(task,'_wanted_secret_active',False)
    task._wanted_secret_active=True
    try:
        advance_secret_dialogue(task)
        from tasks.GameUi.default_pages import page_secret_chapter
        if not task.match_page_once(page_secret_chapter):
            # Story may return to battle: let navigation reidentify that state.
            return False
        verify_secret_state(task,lambda:task.match_page_once(page_secret_chapter),timeout=5)
        return True
    finally:
        task._wanted_secret_active=previous

def advance_secret_dialogue(task):
    if (not getattr(task,'_wanted_secret_active',False)
            or getattr(task,'_wanted_secret_dialogue_busy',False)):
        return False
    if getattr(task.device,'_handling_invitation',False):
        raise TaskRecoveryFailed('Wanted secret dialogue interrupted by invitation')
    identity=_identity(task.device.image)
    if identity==1:
        raise TaskRecoveryFailed('Wanted secret story identity is incomplete')
    if identity==0:return False
    task._wanted_secret_dialogue_busy=True
    try:
        return _advance(task)
    finally:
        task._wanted_secret_dialogue_busy=False

def _advance(task):
    device=task.device
    generation=device._escape_generation
    invitation=getattr(device,'_accepted_invitation_generation',0)
    guard=getattr(device,'_task_flow_guard',None)
    frame=device.image_frame_id
    deadline=monotonic()+device.performance.timeout(360)
    captures=0
    def observe(predicate):
        def checked():
            nonlocal frame,captures
            captures+=1
            if (captures>128 or monotonic()>=deadline or device.image_frame_id is None
                    or device.image_frame_id==frame or device._escape_generation!=generation
                    or getattr(device,'_accepted_invitation_generation',0)!=invitation
                    or getattr(device,'_handling_invitation',False)
                    or getattr(device,'_task_flow_guard',None) is not guard):
                raise TaskRecoveryFailed('Wanted secret story observation interrupted or exhausted')
            frame=device.image_frame_id
            return predicate()
        return checked
    def finished():
        if _identity(device.image):return False
        from tasks.GameUi.navigator import GameUi
        from tasks.GameUi.default_pages import page_battle_prepare,page_battle,page_battle_result,page_reward
        return (task.appear(WantedQuestsAssets.I_WQSE_FIRE) or task.appear(WantedQuestsAssets.I_WQSE_SPECIAL_FIRE)
                or GameUi.detect_page_in(task,page_battle_prepare,page_battle,page_battle_result,page_reward,include_global=False) is not None)
    for _ in range(16):
        previous=None
        def stable():
            nonlocal previous
            if finished():return True
            if not dialogue_visible(device.image):return False
            current=_text(device.image)
            result=previous is not None and not _changed(previous,current)
            previous=current
            return result
        task._ui_verify(observe(stable),[],timeout=12)
        if finished():
            device._wanted_secret_dialogue_pending=None
            return True
        before=_text(device.image)
        pending=getattr(device,'_wanted_secret_dialogue_pending',None)
        if pending is not None and not _changed(pending,before):
            raise TaskRecoveryFailed('Wanted secret caption already received an unverified input')
        device._wanted_secret_dialogue_pending=before.copy()
        point=WantedQuestsAssets.C_SECRET_CHAT.coord()
        if device.click(*point,control_name='WANTED_SECRET_DIALOGUE_ADVANCE') is False:
            raise TaskRecoveryFailed('Wanted secret dialogue input blocked')
        frame=device.image_frame_id
        task._ui_verify(observe(lambda:finished() or (dialogue_visible(device.image)
            and _changed(before,_text(device.image)))),['WANTED_SECRET_DIALOGUE_ADVANCE'],timeout=12)
        device._wanted_secret_dialogue_pending=None
        if finished():return True
    raise TaskRecoveryFailed('Wanted secret dialogue exceeded sixteen transitions')
