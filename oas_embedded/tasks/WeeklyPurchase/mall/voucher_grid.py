"""Known consignment voucher shelf has no authorized 80-jade amulet."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from module.exception import TaskRecoveryFailed
from module.logger import logger

REGIONS = {'coupon50': (260,286,110,34), 'coupon100': (470,287,114,33),
           'jade1': (709,287,83,34), 'coins100': (910,287,95,34),
           'jade10': (260,519,105,33), 'coupon100_jade': (471,520,114,33),
           'exchange': (1178,309,57,69)}

@lru_cache(maxsize=7)
def _template(name):
    path = Path(__file__).resolve().parent/'voucher_grid_assets'/(name+'.png')
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1), cv2.COLOR_BGR2RGB)

def voucher_only_grid(image):
    if not isinstance(image, np.ndarray) or image.shape != (720,1280,3):
        return False
    # The shelf's opening animation settles two pixels upward. Locate the
    # first complete SKU within three pixels, then require all six SKU labels
    # to share that one displacement. The selected sidebar remains fixed.
    x,y,w,h=REGIONS['coupon50']
    scores=cv2.matchTemplate(image[y-3:y+h+3,x-3:x+w+3],_template('coupon50'),cv2.TM_CCOEFF_NORMED)
    _,peak,_,point=cv2.minMaxLoc(scores)
    if peak < .96:
        return False
    dx,dy=point[0]-3,point[1]-3
    for name,(x,y,w,h) in REGIONS.items():
        if name!='exchange':
            x,y=x+dx,y+dy
        part=image[y:y+h,x:x+w]; reference=_template(name)
        if (cv2.matchTemplate(part,reference,cv2.TM_CCOEFF_NORMED)[0,0] < .96
                or np.abs(part.astype(np.int16)-reference.astype(np.int16)).mean() > 12):
            return False
    return True

def _context(task):
    device=task.device; guard=getattr(device,'_task_flow_guard',None)
    if (guard is None or getattr(guard,'task',None) is not task
            or getattr(guard,'device',None) is not device or not getattr(guard,'_entered',False)
            or getattr(guard,'command',None)!='WeeklyPurchase'
            or getattr(device,'_handling_invitation',False)):
        raise TaskRecoveryFailed('Consignment availability requires the active WeeklyPurchase owner')
    return (device,guard,getattr(device,'_escape_generation',0),
            getattr(device,'_accepted_invitation_generation',0),
            getattr(device,'_task_flow_progress_generation',0))

def skip_unavailable_amulet(task):
    """Only skip this exact, fully recognized non-amulet shelf; never pay."""
    if not voucher_only_grid(task.device.image):
        return False
    context=_context(task); frame=task.device.image_frame_id
    if frame is None:
        raise TaskRecoveryFailed('Consignment availability has no source frame identity')
    task.screenshot()
    if (_context(task)!=context or task.device.image_frame_id is None
            or task.device.image_frame_id==frame or not voucher_only_grid(task.device.image)):
        raise TaskRecoveryFailed('Consignment availability changed before confirmation')
    logger.warning('Current consignment exchange shelf has no 80-jade Mystery Amulet; skip without buying vouchers')
    return True
