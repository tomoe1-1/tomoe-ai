"""Exact feeding foreground; only a current request may consume discarded souls."""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from module.base.action_result import ActionStatus
from tasks.GameUi.scene import observe_scene, stable_scene, dispatch_scene_target
from tasks.SoulsTidy.feeding_ui import recognize_feeding_ui
from tasks.SoulsTidy import assets as legacy_assets
from module.exception import TaskRecoveryFailed

REGIONS={'question':(449,268,382,69),'cancel':(439,410,174,59),'confirm':(667,410,173,59)}
@lru_cache(maxsize=3)
def _template(name):
    p=Path(legacy_assets.__file__).resolve().parent/'modal'/('feed_'+name+'.png')
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),1),cv2.COLOR_BGR2RGB)

def feed_identity(image):
    if not isinstance(image,np.ndarray) or image.shape!=(720,1280,3):return 0
    hits=0
    for name,(x,y,w,h) in REGIONS.items():
        sample=image[y:y+h,x:x+w];template=_template(name)
        if (cv2.matchTemplate(sample,template,cv2.TM_CCOEFF_NORMED)[0,0]>=.94
                and np.abs(sample.astype(np.int16)-template.astype(np.int16)).mean()<=18):
            hits+=1
    return hits

def _scope(task):
    d=task.device;guard=getattr(d,'_task_flow_guard',None)
    return (guard is not None and getattr(guard,'_entered',False) is True
            and getattr(guard,'device',None) is d
            and getattr(guard,'command',None) in ('SoulsTidy','GotoMain')
            and not getattr(d,'_handling_invitation',False))

def _context(task):
    d=task.device
    return (d._escape_generation,getattr(d,'_accepted_invitation_generation',0),
            getattr(d,'_task_flow_guard',None))

def verify_feed_state(task,predicate,controls=(),timeout=12):
    d=task.device;context=_context(task);seen={d.image_frame_id}
    def checked():
        if (not _scope(task) or _context(task)!=context
                or d.image_frame_id is None or d.image_frame_id in seen):
            raise TaskRecoveryFailed('Souls feeding observation requires uninterrupted fresh frames')
        seen.add(d.image_frame_id)
        scene=observe_scene(task,recognize_feeding_ui)
        matched=predicate()
        if (not _scope(task) or _context(task)!=context
                or d.image_frame_id!=scene.observation.frame_id):
            raise TaskRecoveryFailed('Souls feeding evidence changed during verification')
        task.last_ui_scene=scene
        return matched
    return task._ui_verify(checked,list(controls),timeout=timeout)


def authorize_feed_request(task):
    if not _scope(task) or task.device._task_flow_guard.command!='SoulsTidy':
        raise TaskRecoveryFailed('Souls feed request has no active task scope')
    task._souls_feed_request=_context(task)

def _may_confirm(task):
    return (getattr(task.device._task_flow_guard,'command',None)=='SoulsTidy'
            and task.config.souls_tidy.simple_tidy.enable_greed is True
            and getattr(task,'_souls_feed_request',None)==_context(task))

def handle_feed_modal(task,confirm=False):
    d=task.device
    if not _scope(task) or feed_identity(d.image)!=3:
        raise TaskRecoveryFailed('Souls feed foreground identity or task scope not verified')
    if confirm and not _may_confirm(task):
        raise TaskRecoveryFailed('Souls feed confirmation requires this task feed request')
    context=_context(task)
    def resolve(image):
        if not _scope(task) or _context(task)!=context:
            raise TaskRecoveryFailed('Souls feeding scene lost its task scope')
        if confirm and not _may_confirm(task):
            raise TaskRecoveryFailed('Souls feed authorization changed during observation')
        scene=recognize_feeding_ui(image)
        if not _scope(task) or _context(task)!=context or (confirm and not _may_confirm(task)):
            raise TaskRecoveryFailed('Souls feeding scope changed during recognition')
        return scene
    scene=stable_scene(task,resolve,lambda s:s.recognition.phase=='feed_confirmation',timeout=5,max_frames=24)
    action='SOULS_FEED_CONFIRM' if confirm else 'SOULS_FEED_CANCEL'
    pending=getattr(d,'_souls_feed_modal_pending',None)
    if pending==action or (confirm and pending is not None):
        raise TaskRecoveryFailed('Souls feed modal input already awaiting verification')
    # Keep the existing pending receipt across uncertain input or observation.
    d._souls_feed_modal_pending=action
    def eligible(image):
        if getattr(d,'_souls_feed_modal_pending',None)!=action:
            raise TaskRecoveryFailed('Souls feed pending input identity changed')
        return resolve(image)
    result=dispatch_scene_target(task,scene,'confirm_feed' if confirm else 'cancel_feed',
                                 resolver=eligible,prepare_confirmation=False)
    # This exact handler historically leaves the optional reminder untouched.
    # Only disappearance is proved here; lower pages still need re-localization.
    try:
        verify_feed_state(task,lambda:feed_identity(d.image)==0,[result.name],timeout=12)
        if task.last_action_result is not result or not _scope(task) or _context(task)!=context:
            raise TaskRecoveryFailed('Souls feed receipt or context changed during verification')
        task._record_action_result(result.finish(d,ActionStatus.VERIFIED,
                                  evidence='souls_feed_foreground_absent'))
    except Exception as exc:
        task._record_action_result(result.finish(d,ActionStatus.UNCERTAIN,reason=type(exc).__name__))
        raise
    d._souls_feed_modal_pending=None
    if confirm:task._souls_feed_request=None
    return True

def recovery_feed_visible(task):
    return _scope(task) and feed_identity(task.device.image)>0

def cancel_recovery_feed(task):
    handle_feed_modal(task,confirm=False)
    # The underlying preferences/house needs independent navigation identity.
    return False
