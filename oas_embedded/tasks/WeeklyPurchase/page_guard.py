"""Shrine exchange identity; selected return-soul foreground is cancel-only."""
from functools import lru_cache
from pathlib import Path
from time import monotonic
import cv2
import numpy as np
from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed

REGIONS = {
    'grid': {'exchange': (1098,382,78,83), 'period': (1091,576,88,82)},
    'selected': {'cancel': (414,414,130,59), 'return': (716,414,132,59),
                 'selected': (1029,112,95,29)},
    'offer': {'header': (426,86,428,25), 'border': (424,300,14,115)},
    'offer_current': {'header': (426,116,428,25), 'border': (424,300,14,115)},
    'offer_current_five': {'header': (426,116,428,25), 'border': (424,300,14,115)},
    'sold_black': {'stamp': (582,176,88,49), 'price': (578,310,98,37)},
    'sold_five': {'stamp': (764,176,88,49), 'price': (758,310,98,37)},
    'sold_four': {'stamp': (944,176,88,49), 'price': (938,310,98,37)},
}

@lru_cache(maxsize=17)
def _template(kind, name):
    if kind.startswith('offer_current') and name == 'border':
        kind = 'offer'  # The static left border is unchanged.
    p=Path(__file__).resolve().parent/'shrine_guard'/f'{kind}_{name}.png'
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),1),cv2.COLOR_BGR2RGB)

def anchor(image,kind,name):
    if not isinstance(image,np.ndarray) or image.shape!=(720,1280,3): return False
    x,y,w,h=REGIONS[kind][name];patch=image[y:y+h,x:x+w];template=_template(kind,name)
    return bool(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0]>=.96
                and np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean()<=15)

def identity(image, kind):
    return sum(anchor(image,kind,name) for name in REGIONS[kind])

def exchange_grid(image):
    return identity(image,'selected')==0 and identity(image,'grid')==2

def current_offer_panel(image):
    return (identity(image,'selected')==0
            and (identity(image,'offer_current')==2 or identity(image,'offer_current_five')==2))

def offer_panel(image):
    return (identity(image,'selected')==0
            and (identity(image,'offer')==2 or current_offer_panel(image)))

def _context(task):
    d=task.device;g=getattr(d,'_task_flow_guard',None)
    if (g is None or getattr(g,'task',None) is not task or getattr(g,'device',None) is not d
            or getattr(g,'_entered',False) is not True or getattr(g,'command',None)!='WeeklyPurchase'
            or getattr(d,'_handling_invitation',False)):
        raise TaskRecoveryFailed('Shrine page action requires active WeeklyPurchase scope')
    return (g,getattr(d,'_escape_generation',0),getattr(d,'_accepted_invitation_generation',0),
            getattr(d,'_task_flow_progress_generation',0))

def ensure_purchase_surface(task, title=None):
    """Two source frames; no item search on return-soul or unknown foreground."""
    d=task.device;context=_context(task)
    seen={getattr(d,'image_frame_id',None)}
    def check():
        if task.device is not d:
            raise TaskRecoveryFailed('Shrine page device changed')
        now=_context(task)
        if now[0] is not context[0] or now[1:]!=context[1:]:
            raise TaskRecoveryFailed('Shrine page context changed')
    def fresh():
        old=getattr(d,'image_frame_id',None)
        task.screenshot();check()
        new=getattr(d,'image_frame_id',None)
        if old is None or new is None or new in seen:
            raise TaskRecoveryFailed('Shrine page needs distinct fresh frames')
        seen.add(new)
    def surface():
        if identity(d.image,'selected'):
            return 'selected' if identity(d.image,'selected')==3 else 'partial'
        if exchange_grid(d.image): return 'grid'
        if title is not None and offer_panel(d.image) and task._read_shrine_offer(title) is not None: return 'offer'
        return None
    fresh();source=surface();fresh()
    if source is None or source=='partial' or surface()!=source:
        raise TaskRecoveryFailed('Shrine exchange or exact offer identity not verified')
    if source!='selected': return source
    source_frame=d.image_frame_id
    source_time=monotonic()
    pending=getattr(d,'_shrine_return_cancel_pending',None)
    if pending is not None and pending[0] is context[0]:
        raise TaskRecoveryFailed('Selected return-soul cancel already attempted in this task')
    d._shrine_return_cancel_pending=context
    cancel=RuleClick((435,430,87,27),(435,430,87,27),name='SHRINE_RETURN_SELECTION_CANCEL_ONCE')
    def owns(point):
        check()
        return (d.image_frame_id==source_frame and 0<=monotonic()-source_time<=2
                and identity(d.image,'selected')==3
                and 435<=point[0]<522 and 430<=point[1]<457)
    receipt=task.click_result(cancel,before_dispatch=owns,prepare_confirmation=False)
    if receipt.status!=ActionStatus.DISPATCHED:
        raise TaskRecoveryFailed('Selected return-soul cancel was not safely dispatched')
    check()
    # No fixture proves the unselected return page or its exchange switch.
    # Verify an actual grid if it appears; otherwise fail without more input.
    task.verify_action_result(receipt,lambda: (check() is None and exchange_grid(d.image)),
                              [cancel],evidence='shrine exchange grid after selection cancel',timeout=5)
    # Verification increments progress itself; no further input in this call.
    raise TaskRecoveryFailed('Return-soul selection cancelled; restart from verified exchange entry')

def already_exchanged(task,title):
    """Only the exact configured product stamp and price in a fresh grid pair."""
    kind={'御行达摩':'sold_black','五星奉为达摩':'sold_five','四星奉为达摩':'sold_four'}[title]
    d=task.device;context=_context(task);seen={getattr(d,'image_frame_id',None)};states=[]
    for _ in range(2):
        task.screenshot()
        now=_context(task);frame=getattr(d,'image_frame_id',None)
        if (task.device is not d or now[0] is not context[0] or now[1:]!=context[1:]
                or frame is None or frame in seen or not exchange_grid(d.image)):
            raise TaskRecoveryFailed('Shrine exchanged-item observation changed')
        seen.add(frame)
        stamp,price=anchor(d.image,kind,'stamp'),anchor(d.image,kind,'price')
        if stamp and not price:
            raise TaskRecoveryFailed('Shrine exchanged stamp has no matching product price')
        states.append(stamp and price)
    if states[0]!=states[1]:
        raise TaskRecoveryFailed('Shrine exchanged stamp changed between fresh frames')
    return states[0]
