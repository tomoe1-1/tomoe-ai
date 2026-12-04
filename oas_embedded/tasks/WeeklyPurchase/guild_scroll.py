"""One shop scroll, followed by bounded evidence of actual list movement."""
from time import monotonic
import cv2
import numpy as np
from module.exception import TaskRecoveryFailed
from tasks.WeeklyPurchase.guild_store_identity import guild_store_visible
from tasks.Component.Buy.assets import BuyAssets
from tasks.GlobalGame.assets import GlobalGameAssets as UI


def upward_offset(before, after):
    """Require matching product texture in at least two grid columns.

    Only the scrollable product interior participates, never the title, balance,
    frame or animated background. A stationary list is not progress or an end.

    The sampled rows cover the whole product interior. A fling scrolls the list
    by more than the finger travelled: on 10-22 the shop list moved 215px, so
    the upper rows left the visible band and a sparse row grid could not reach
    the four agreeing votes that confirm a movement. The longer gesture of the
    same day moves the list even further, so the accepted displacement reaches
    the point where the lowest sampled rows are the only ones still on screen.
    """
    if any(not isinstance(im,np.ndarray) or im.shape!=(720,1280,3) or im.dtype!=np.uint8
           for im in (before,after)):
        return None
    votes=[]
    for column,x in enumerate((330,560,785)):
        for y in range(140,581,40):
            patch=before[y:y+80,x:x+100]
            if patch.std()<12:
                continue
            search=after[135:603,x-4:x+104]
            score=cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
            _,peak,_,loc=cv2.minMaxLoc(score)
            dy=135+loc[1]-y
            if peak<.96 or not -440<=dy<=-12:
                continue
            match=search[loc[1]:loc[1]+80,loc[0]:loc[0]+100]
            if np.abs(match.astype(np.int16)-patch.astype(np.int16)).mean()<=8:
                votes.append((column,y,dy))
    for _,_,offset in votes:
        agreeing=[v for v in votes if abs(v[2]-offset)<=3]
        if (len(agreeing)>=4 and len({v[0] for v in agreeing})>=2
                and len({v[1] for v in agreeing})>=2):
            return int(np.median([v[2] for v in agreeing]))
    return None


def scroll_guild_store(task):
    device=task.device
    guard=getattr(device,'_task_flow_guard',None)
    def context():
        active=getattr(device,'_task_flow_guard',None)
        if (task.device is not device or active is not guard or guard is None
                or getattr(guard,'task',None) is not task or getattr(guard,'device',None) is not device
                or getattr(guard,'_entered',False) is not True
                or getattr(guard,'command',None)!='WeeklyPurchase'
                or getattr(device,'_handling_invitation',False)):
            raise TaskRecoveryFailed('Guild scroll task ownership changed')
        return (getattr(device,'_escape_generation',0),
                getattr(device,'_accepted_invitation_generation',0),
                getattr(device,'_task_flow_progress_generation',0))
    scope=context()
    seen={getattr(device,'image_frame_id',None)}
    def fresh():
        task.screenshot()
        if context()!=scope:
            raise TaskRecoveryFailed('Guild scroll interrupted by recovery, invitation or progress')
        frame=device.image_frame_id
        if frame is None or frame in seen:
            raise TaskRecoveryFailed('Guild scroll requires distinct fresh frames')
        seen.add(frame)
        if not guild_store_visible(task) or any(task.appear(rule) for rule in (
                BuyAssets.I_BUY_PLUS,BuyAssets.I_BUY_SUCCESS,BuyAssets.I_BUY_RMB,
                UI.I_UI_REWARD,UI.I_UI_REWARD_NEW,UI.I_UI_CONFIRM,UI.I_UI_CANCEL,
                UI.I_UI_CONFIRM_SAMLL,UI.I_UI_CANCEL_SAMLL)):
            raise TaskRecoveryFailed('Guild scroll lost the unobstructed shop')
        if context()!=scope or device.image_frame_id!=frame:
            raise TaskRecoveryFailed('Guild scroll source changed during recognition')
        return frame
    # The budget bounds how long the scroll waits for the list to settle, not
    # how long one verification cycle may take. A cycle (screenshot plus shop
    # recognition) can outlast the nominal budget on a slow device, and that
    # must not fail a healthy list. The deadline is renewed after every cycle
    # and the total wait is capped separately.
    budget=device.performance.timeout(8)
    total_deadline=monotonic()+budget*4
    # One gesture is not enough on its own. The product grid moves with every
    # scroll, so the fixed start point sometimes rubs over the gap between two
    # tiles and the list answers with an elastic nudge that springs back to the
    # same row instead of turning the page. A second gesture from another point
    # of the same rule recovers that case and shares the total budget.
    for attempt in range(2):
        attempt_deadline=min(total_deadline,monotonic()+budget*2)
        fresh()
        before=device.image.copy()
        # Keep the existing Device/Control input protection. False never grants a
        # retry or a navigation action; a dispatched-but-unknown scroll is not replayed.
        if task.swipe(task.S_GUILD_STORE,interval=1.5) is not True:
            raise TaskRecoveryFailed('Guild scroll input blocked; stop this scan')
        if context()!=scope:
            raise TaskRecoveryFailed('Guild scroll context changed during input')
        deadline=attempt_deadline
        previous=None
        cycles=0
        # A confirmation needs two frames that agree, so an attempt always
        # runs at least two cycles even when its window is already spent.
        while monotonic()<deadline or cycles<2:
            frame=fresh()
            offset=upward_offset(before,device.image)
            if (context()!=scope or device.image_frame_id!=frame):
                raise TaskRecoveryFailed('Guild scroll confirmation became stale or expired')
            if offset is not None and previous is not None and abs(offset-previous)<=3:
                device.confirm_control_progress([task.S_GUILD_STORE.name])
                return True
            previous=offset
            cycles+=1
            if monotonic()>=total_deadline:
                break
            deadline=min(monotonic()+budget,attempt_deadline)
        # The gesture did not turn the page. Drop the swipe from the click
        # history, otherwise the repeated-input guard counts every failed
        # attempt and pauses the whole worker, and try one more gesture.
        forget=getattr(device,'click_record_remove',None)
        if forget is not None:
            forget(task.S_GUILD_STORE.name)
    raise TaskRecoveryFailed('Guild scroll has no confirmed list progress; stop without replay')
