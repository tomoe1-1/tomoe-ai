"""Verified non-consuming return: formation share -> detail -> area map."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from tasks.GameUi.assets import GameUiAssets
from tasks.GameUi.area_boss_share_page import area_share_visible

ASSETS=Path(__file__).resolve().parent/'page'
ANCHORS=(('difficulty',(141,122,117,34)),('share',(1172,307,74,26)),
         ('close',(1194,27,31,28)))

@lru_cache(maxsize=3)
def _template(name):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer((ASSETS/('area_detail_'+name+'.png')).read_bytes(),
                                                  np.uint8),1),cv2.COLOR_BGR2RGB)

def area_detail_visible(image):
    if not isinstance(image,np.ndarray) or image.shape!=(720,1280,3):return False
    for name,(x,y,w,h) in ANCHORS:
        patch=image[y:y+h,x:x+w];template=_template(name)
        if cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0]<.95:return False
        if np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean()>18:return False
    return True

def is_area_boss_detail(task):return area_detail_visible(task.device.image)

def _context(device):
    guard=getattr(device,'_task_flow_guard',None)
    return (getattr(device,'_escape_generation',0),getattr(device,'_accepted_invitation_generation',0),
            getattr(device,'_handling_invitation',False),id(guard),
            getattr(guard,'_entered',None),getattr(guard,'command',None),
            getattr(device,'_task_flow_progress_generation',0))

def _return_once(task,source,target,control,evidence):
    context=_context(task.device)
    if context[2] or not source():return False
    frame=task.device.image_frame_id
    task.screenshot()
    if (_context(task.device)!=context or (frame is None or task.device.image_frame_id is None or task.device.image_frame_id==frame)
            or not source() or _context(task.device)!=context):return False
    result=task.click_result(control,interval=.8)
    if result.status==ActionStatus.UNCERTAIN or _context(task.device)!=context:
        raise TaskRecoveryFailed('Area return context changed after input')
    if result.status==ActionStatus.BLOCKED:return False
    def arrived():
        if _context(task.device)!=context:
            raise TaskRecoveryFailed('Area return observation interrupted')
        return target()
    verified=task.verify_action_result(result,arrived,[control],evidence=evidence,timeout=10)
    return verified.status==ActionStatus.VERIFIED

def leave_area_share(task):
    # Original blue return, strictly inside its clickable center. Never share.
    control=RuleClick((43,43,24,24),(43,43,24,24),name='AREA_SHARE_RETURN_ONCE')
    return _return_once(task,lambda:area_share_visible(task.device.image),
                        lambda:area_detail_visible(task.device.image),control,'area boss detail page')

def leave_area_detail(task):
    # This X closes the detail; it is separated from the bottom challenge button.
    control=RuleClick((1200,33,18,16),(1200,33,18,16),name='AREA_DETAIL_CLOSE_ONCE')
    return _return_once(task,lambda:area_detail_visible(task.device.image),
                        lambda:task.appear(GameUiAssets.I_CHECK_AREA_BOSS),control,'area boss map page')
