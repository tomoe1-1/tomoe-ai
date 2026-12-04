"""Bounded left guild-list search; entering is not saving rewards."""
from pathlib import Path
from time import monotonic, sleep
import numpy as np
from module.atom.image import RuleImage
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from tasks.GameUi.assets import GameUiAssets
from tasks.WeeklyTrifles.assets import WeeklyTriflesAssets as A

ASSETS=Path(__file__).resolve().parent/'touch_fish'
TITLE=RuleImage(roi_front=(30,399,89,25),roi_back=(8,140,225,329),
                threshold=.96,method='Template matching',file=str(ASSETS/'entry_title.png'))
EXPANDED=RuleImage(roi_front=(260,151,26,27),roi_back=(257,148,32,33),
                   threshold=.96,method='Template matching',file=str(ASSETS/'expanded_list.png'))
GUILD=RuleImage(roi_front=(1072,630,49,46),roi_back=(1068,626,57,54),
               threshold=.96,method='Template matching',file=str(ASSETS/'guild_native.png'))
EXPANDED_NATIVE=RuleImage(roi_front=(260,151,26,27),roi_back=(257,148,32,33),
                   threshold=.96,method='Template matching',file=str(ASSETS/'expanded_native.png'))

def _context(device):
    guard=getattr(device,'_task_flow_guard',None)
    return (getattr(device,'_escape_generation',0),getattr(device,'_accepted_invitation_generation',0),
            getattr(device,'_handling_invitation',False),id(guard),getattr(guard,'_entered',None),
            getattr(guard,'command',None),getattr(device,'_task_flow_progress_generation',0))

def _source(task):
    image=task.device.image
    if not isinstance(image,np.ndarray) or image.shape!=(720,1280,3):return False
    expanded=False
    for rule in (EXPANDED_NATIVE,EXPANDED):
        if not task.appear(rule):continue
        x,y,w,h=rule.roi_front
        if np.abs(image[y:y+h,x:x+w].astype(np.int16)-rule.image.astype(np.int16)).mean()<=15:
            expanded=True;break
    if not expanded:return False
    if not task.appear(GameUiAssets.I_CHECK_GUILD):
        if not task.appear(GUILD):return False
        x,y,w,h=GUILD.roi_front
        if np.abs(image[y:y+h,x:x+w].astype(np.int16)-GUILD.image.astype(np.int16)).mean()>15:return False
    return True

def _locate(task):
    if not task.appear(TITLE):return None
    x,y,w,h=map(int,TITLE.roi_front)
    if not (8<=x and 140<=y and x+w<=233 and y+h<=469):return None
    patch=task.device.image[y:y+h,x:x+w]
    if np.abs(patch.astype(np.int16)-TITLE.image.astype(np.int16)).mean()>15:return None
    return x,y,w,h

def enter_touch_fish(task):
    context=_context(task.device)
    if context[2] or not _source(task):return False
    deadline=monotonic()+30
    # Up reveals lower entries; reverse also supports an initially scrolled list.
    directions=(1,1,1,-1,-1,-1,-1,-1,-1)
    def check():
        task._check_navigation_budget()
        if monotonic()>=deadline or _context(task.device)!=context:
            raise TaskRecoveryFailed('Touch fish search budget or context changed')
    def fresh():
        frame=task.device.image_frame_id
        task.screenshot();check()
        if (frame is None or task.device.image_frame_id is None or task.device.image_frame_id==frame) or not _source(task):
            raise TaskRecoveryFailed('Touch fish search lost fresh expanded guild list')
    for attempt in range(len(directions)+1):
        check()
        for settle in range(4):
            first=_locate(task)
            before=task.device.image[140:469,8:233].copy()
            fresh();second=_locate(task)
            stable=np.abs(before.astype(np.int16)-task.device.image[140:469,8:233].astype(np.int16)).mean()<=3
            same=(first is None and second is None) or (first is not None and second is not None
                and first[2:]==second[2:] and all(abs(a-b)<=2 for a,b in zip(first[:2],second[:2])))
            if stable and same:break
            if settle==3:raise TaskRecoveryFailed('Touch fish list did not settle in fresh frames')
            sleep(.3)
        if first is not None and second is not None:
            if first[2:]!=second[2:] or any(abs(a-b)>2 for a,b in zip(first[:2],second[:2])):
                raise TaskRecoveryFailed('Touch fish list still moving')
            control=RuleClick(second,second,name='GUILD_TOUCH_FISH_ENTRY_ONCE')
            check()
            result=task.click_result(control,interval=.8)
            if result.status==ActionStatus.UNCERTAIN or _context(task.device)!=context:
                raise TaskRecoveryFailed('Touch fish entry input uncertain')
            if result.status==ActionStatus.BLOCKED:
                raise TaskRecoveryFailed('Touch fish entry input blocked')
            def arrived():
                check()
                return task.appear(A.I_CHECK_TOUCH_FISH)
            return task.verify_action_result(result,arrived,[control],
                       evidence='touch fish activity page',timeout=10).status==ActionStatus.VERIFIED
        if first is not None or second is not None:
            raise TaskRecoveryFailed('Touch fish entry not stable across fresh frames')
        if attempt==len(directions):break
        check()
        p1,p2=([160,430],[160,205]) if directions[attempt]>0 else ([160,205],[160,430])
        result=task.device.swipe(p1,p2,duration=.35,control_name='GUILD_TOUCH_FISH_LIST_SEARCH')
        if result is False:raise TaskRecoveryFailed('Touch fish list swipe blocked')
        sleep(.45)
        fresh()
    raise TaskRecoveryFailed('Touch fish not found after bounded bidirectional list search')
