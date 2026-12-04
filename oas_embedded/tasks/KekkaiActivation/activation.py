"""One selected-card activation; exact public-hosting dialog needs its receipt."""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from module.logger import logger
from tasks.KekkaiActivation.assets import KekkaiActivationAssets as A
from tasks.KekkaiUtilize.assets import KekkaiUtilizeAssets as U

REGIONS={'question':(434,281,414,67),'cancel':(439,411,174,58),'confirm':(669,411,171,58)}
@lru_cache(maxsize=3)
def _template(name):
    p=Path(__file__).resolve().parent/'modal'/('public_'+name+'.png')
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),1),cv2.COLOR_BGR2RGB)

def public_identity(image):
    if not isinstance(image,np.ndarray) or image.shape!=(720,1280,3):return 0
    hits=0
    for name,(x,y,w,h) in REGIONS.items():
        patch=image[y:y+h,x:x+w];template=_template(name)
        if (cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0]>=.96
                and np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean()<=15):hits+=1
    return hits

def public_dialog(image):return public_identity(image)==3

def _context(task):
    d=task.device;g=getattr(d,'_task_flow_guard',None)
    if (g is None or getattr(g,'device',None) is not d or getattr(g,'task',None) is not task or getattr(g,'_entered',False) is not True
            or getattr(g,'command',None)!='KekkaiActivation' or getattr(d,'_handling_invitation',False)):
        raise TaskRecoveryFailed('Card activation requires active KekkaiActivation scope')
    return (g,getattr(d,'_escape_generation',0),getattr(d,'_accepted_invitation_generation',0),
            getattr(d,'_task_flow_progress_generation',0))

def activate_selected_card(task):
    d=task.device;context=_context(task)
    def check():
        current=_context(task)
        if current[0] is not context[0] or current[1:]!=context[1:]:
            raise TaskRecoveryFailed('Card activation context changed')
    def fresh():
        old=d.image_frame_id
        task.screenshot();check()
        if old is None or d.image_frame_id is None or d.image_frame_id==old:
            raise TaskRecoveryFailed('Card activation needs distinct fresh frame identities')
    def active():
        check()
        return (public_identity(d.image)==0 and task.appear(U.I_CHECK_GUILD_CARD)
                and task.appear(A.I_A_INVITE,threshold=.8))
    if public_identity(d.image)>0:
        raise TaskRecoveryFailed('Stale public hosting dialog has no current activation receipt')
    pending=getattr(d,'_kekkai_activation_pending',None)
    if pending is not None and pending[0] is context[0]:
        raise TaskRecoveryFailed('Card activation already dispatched in this task context')
    def selected():
        check()
        return (public_identity(d.image)==0 and task.appear(U.I_CHECK_GUILD_CARD)
                and not task.appear(A.I_A_EMPTY) and not task.appear(A.I_A_INVITE,threshold=.8)
                and task.appear(A.I_A_ACTIVATE_YELLOW))
    if not selected():raise TaskRecoveryFailed('Selected inactive card page not verified')
    fresh()
    if not selected():raise TaskRecoveryFailed('Selected card changed before activation')
    check();d._kekkai_activation_pending=context
    activate=A.I_A_ACTIVATE_YELLOW
    result=task.click_result(activate,interval=1)
    if result.status in (ActionStatus.BLOCKED,ActionStatus.UNCERTAIN):
        raise TaskRecoveryFailed('Card activation input not safely dispatched')
    check()
    def response():
        check()
        return public_dialog(d.image) or active()
    result=task.verify_action_result(result,response,[activate],evidence='card activation response',timeout=12)
    def accept_own_progress(receipt):
        nonlocal context
        current=_context(task)
        if (receipt.status!=ActionStatus.VERIFIED or current[0] is not context[0] or current[1:-1]!=context[1:-1]
                or current[-1]!=context[-1]+1):
            raise TaskRecoveryFailed('Unexpected activation verification progress or context')
        context=current;d._kekkai_activation_pending=context
    accept_own_progress(result)
    if public_dialog(d.image):
        # This local branch is reachable only with this invocation's activation receipt.
        fresh()
        if not public_dialog(d.image):
            if not active():raise TaskRecoveryFailed('Public hosting confirmation changed')
        else:
            check()
            confirm=RuleClick((689,423,130,32),(669,411,171,58),name='KEKKAI_PUBLIC_HOSTING_CONFIRM_ONCE')
            receipt=task.click_result(confirm,interval=1)
            if receipt.status in (ActionStatus.BLOCKED,ActionStatus.UNCERTAIN):
                raise TaskRecoveryFailed('Public hosting confirmation input not safely dispatched')
            check()
            verified=task.verify_action_result(receipt,active,[confirm],evidence='active guild card invitation',timeout=12)
            accept_own_progress(verified)
    # A disappearing modal alone is not successful activation.
    for _ in range(2):
        fresh()
        if not active():raise TaskRecoveryFailed('Active card invitation was not observed in two fresh frames')
    d._kekkai_activation_pending=None
    logger.info('Card is activated; guild card invitation verified in fresh frames')
    return True
