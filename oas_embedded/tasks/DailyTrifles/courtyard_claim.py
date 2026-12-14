"""Dismiss the daily fortune card before the courtyard collection receipt."""
from copy import copy
from pathlib import Path
from functools import lru_cache
from time import monotonic, sleep
import cv2
import numpy as np
from module.exception import TaskRecoveryFailed

_ASSETS=Path(__file__).resolve().parent/'dt'
_WANHUA_TITLE_OCR = None
_WANHUA_SKIP_OCR = None
_WANHUA_CLOSE_RULE = None


def _wanhua_popup(image):
    """Detect the 2026 万华牌 pack-opening overlay (开启万华牌 / 获得万华牌).

    Gated on the dark starry top-left sky (mean < 55, <0.05ms) so normal
    courtyard / receipt frames incur zero OCR cost.
    """
    global _WANHUA_TITLE_OCR, _WANHUA_SKIP_OCR, _WANHUA_CLOSE_RULE
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or abs(image.shape[1] - 1280) > 3 or abs(image.shape[0] - 720) > 3):
        return None
    if float(image[10:110, 10:420].mean()) >= 55.0:
        return None
    if _WANHUA_TITLE_OCR is None or _WANHUA_SKIP_OCR is None:
        from module.ocr.base_ocr import BaseCor
        _WANHUA_TITLE_OCR = BaseCor(
            roi=(460, 15, 360, 95),
            area=(460, 15, 360, 95),
            mode='Full',
            method='Default',
            keyword='',
            name='courtyard_wanhua_title',
        )
        _WANHUA_SKIP_OCR = BaseCor(
            roi=(1135, 15, 120, 70),
            area=(1135, 15, 120, 70),
            mode='Full',
            method='Default',
            keyword='',
            name='courtyard_wanhua_skip',
        )
    try:
        title_hits = _WANHUA_TITLE_OCR.detect_and_ocr(image)
    except Exception:
        return None
    titles = [(r.ocr_text or '') for r in title_hits]
    if any('开启万华牌' in t for t in titles):
        try:
            skip_hits = _WANHUA_SKIP_OCR.detect_and_ocr(image)
        except Exception:
            skip_hits = []
        for r in skip_hits:
            if '跳过' in (r.ocr_text or ''):
                xs = [p[0] + 1135 for p in r.box]
                ys = [p[1] + 15 for p in r.box]
                cx = int((min(xs) + max(xs)) / 2)
                cy = int((min(ys) + max(ys)) / 2)
                return 'wanhua_open', (cx, cy)
        return 'wanhua_open', (1196, 49)
    if any('获得万华牌' in t for t in titles):
        if _WANHUA_CLOSE_RULE is None:
            from tasks.GlobalGame.assets import GlobalGameAssets
            rule = copy(GlobalGameAssets.I_UI_BACK_RED)
            rule.roi_back = (1120, 15, 140, 110)
            _WANHUA_CLOSE_RULE = rule
        close_rule = copy(_WANHUA_CLOSE_RULE)
        if close_rule.match(image):
            rx, ry, rw, rh = [int(v) for v in close_rule.roi_front]
            return 'wanhua_result', (rx + rw // 2, ry + rh // 2)
        try:
            from tasks.GameUi.recovery_exit import modal_close_point
            cross = modal_close_point(image)
        except Exception:
            cross = None
        if cross is not None and cross[0] >= 1100 and cross[1] <= 140:
            return 'wanhua_result', (int(cross[0]), int(cross[1]))
        # Reveal animation plays ~1.5-2.5s after 跳过 before the top-right close
        # X becomes visible/clickable (observed live on tomoe1/tomoe2 2026-12-10).
        return 'wanhua_result_wait', None
    return None

@lru_cache(maxsize=8)
def _template(name):
    bgr=cv2.imdecode(np.frombuffer((_ASSETS/name).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

def courtyard_claim_popup(image):
    if not isinstance(image,np.ndarray) or image.ndim!=3 or abs(image.shape[1]-1280)>3 or abs(image.shape[0]-720)>3:
        return None
    def matches(name,roi):
        x,y,w,h=roi
        return cv2.minMaxLoc(cv2.matchTemplate(image[y:y+h,x:x+w],_template(name),
                                              cv2.TM_CCOEFF_NORMED))[1]>=.92
    # Only the dedicated daily six-star reward selector may use this default.
    # Require its full title and all three buttons; re-locate the left button.
    if matches('courtyard_soul_choice_title.png',(415,100,440,80)):
        positions = []
        button = _template('courtyard_soul_choice_button.png')
        for x in (180,550,920):
            scores = cv2.matchTemplate(image[420:500,x:x+200],button,cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(scores)
            if score < .92:
                break
            positions.append((x+location[0]+button.shape[1]//2,
                              420+location[1]+button.shape[0]//2))
        if len(positions) == 3:
            return 'soul_choice', positions[0]
    # Expanded 2026 courtyard selector: retain strict title and all buttons.
    if matches('courtyard_soul_choice_large_title.png',(425,110,440,80)):
        positions = []
        button = _template('courtyard_soul_choice_large_button.png')
        for x in (180,550,920):
            scores = cv2.matchTemplate(image[550:640,x:x+200],button,cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(scores)
            if score < .92:
                break
            positions.append((x+location[0]+button.shape[1]//2,
                              550+location[1]+button.shape[0]//2))
        if len(positions) == 3:
            return 'soul_choice', positions[0]
    # Check the foreground card first: the collection receipt is behind it.
    # The close X (0.97 live) is the decisive anchor; the cumulative-reward row
    # varies with the sign count (measured 0.89 on 第2062签), so accept the card
    # when the close X matches together with either the explain or total row.
    # Both secondary anchors score <0.4 on the bare receipt, so no false positive.
    if matches('courtyard_sign_close.png',(825,65,100,90)) and (
            matches('courtyard_sign_explain.png',(835,425,130,105))
            or matches('courtyard_sign_total.png',(450,475,150,70))):
        # Every 5-day milestone sign-in (e.g. 第2070签, 2026-12-14 08:43) overlays a
        # cumulative-reward bowl with bright white "点击屏幕继续" at the bottom while
        # dimming the underlying fortune card's purple close X at (871, 108).
        # Tap bottom-continue first with a dedicated control name so the underlying
        # close X is not clicked while dimmed/blocked (which tripped ClickResponseUnchanged).
        bottom_p99 = float(np.percentile(image[670:715, 520:760], 99))
        close_p99 = float(np.percentile(image[65:155, 825:925], 99))
        if bottom_p99 >= 130.0 and close_p99 < 165.0:
            return 'sign_bonus', (640, 695)
        return 'sign', (871,108)
    # The title identifies the receipt regardless of reward rows or scrolling.
    if matches('courtyard_claim_success.png',(275,10,235,85)):
        return 'receipt', (640,695)
    # Full-screen 万华牌 pack-opening overlay (开启万华牌 -> 获得万华牌) can pop
    # after 领取万华牌 in courtyard_affairs (observed live 2026-12-09 09:41).
    wanhua = _wanhua_popup(image)
    if wanhua is not None:
        return wanhua
    return None

def _courtyard_affairs_settled(task):
    """True when page_courtyard_affairs is visibly restored (or on stub unit-test devices)."""
    image = getattr(task.device, 'image', None)
    if not isinstance(image, np.ndarray):
        return True
    rule = getattr(task, 'I_CHECK_COURTYARD_AFFAIRS', None)
    appear = getattr(task, 'appear', None)
    if rule is None or not callable(appear):
        return True
    return bool(appear(rule))


def _sign_card_crop(image):
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[0] < 600 or image.shape[1] < 880:
        return None
    return image[120:600, 380:880].copy()


def _sign_card_changed(previous_crop, current_image) -> bool:
    if previous_crop is None:
        return False
    current_crop = _sign_card_crop(current_image)
    if current_crop is None or current_crop.shape != previous_crop.shape:
        return False
    diff = float(np.abs(current_crop.astype(np.int16) - previous_crop.astype(np.int16)).mean())
    return diff >= 12.0


def close_courtyard_claim_popups(task, on_success=None):
    """One input per identified layer, two fresh observations for each state."""
    generation=task.device._escape_generation
    deadline=monotonic()+task.device.performance.timeout(12)
    hard_deadline=monotonic()+task.device.performance.timeout(360)
    previous=None;stable=0;clicked=set();handled=False
    receipt_replays=0
    receipt_rearm_ready=False
    sign_replays=0
    last_sign_card=None
    wanhua_wait_frames=0
    invitation=getattr(task.device, '_accepted_invitation_generation', 0)
    frame=getattr(task.device, 'image_frame_id', None)
    layer_captures=0
    for _ in range(192):
        if layer_captures>=32 or monotonic()>=min(deadline,hard_deadline):
            break
        layer_captures+=1
        task.screenshot()
        fresh=getattr(task.device, 'image_frame_id', None)
        if frame is not None and (fresh is None or fresh == frame):
            raise TaskRecoveryFailed('Courtyard claim requires fresh screenshots')
        frame=fresh
        if (task.device._escape_generation!=generation
                or getattr(task.device, '_accepted_invitation_generation', 0)!=invitation):
            raise TaskRecoveryFailed('Courtyard claim popup interrupted by recovery')
        current=courtyard_claim_popup(task.device.image)
        kind=current[0] if current else None
        state=current if kind=='soul_choice' else kind
        stable=stable+1 if state==previous else 1
        previous=state
        if stable<2:
            if isinstance(getattr(task.device, 'image', None), np.ndarray):
                sleep(0.25)
            continue
        if current is None:
            # A claim caller is awaiting the receipt, not just absent popups.
            # Reward animations (including after the fortune card) may span
            # several fresh frames before the success title becomes visible.
            if on_success is not None and 'receipt' not in clicked:
                if isinstance(getattr(task.device, 'image', None), np.ndarray):
                    sleep(0.25)
                continue
            # After clicking the receipt before any fortune card appeared, the
            # fortune-stick animation can keep the screen dimmed (popup=None,
            # page_courtyard_affairs=False) for ~2-3s before 第XXXX签 fades in
            # (observed live 2026-12-09 09:06). Wait for courtyard_affairs to
            # return (or bounded 16 frames ~4s) instead of exiting prematurely.
            if (on_success is not None
                    and 'receipt' in clicked
                    and 'sign' not in clicked
                    and isinstance(getattr(task.device, 'image', None), np.ndarray)):
                settled = _courtyard_affairs_settled(task)
                if (not settled and stable < 16) or (settled and stable < 3):
                    sleep(0.25)
                    continue
            if handled:
                task.device.confirm_control_progress([
                    'COURTYARD_SIGN_BONUS_CLOSE',
                    'COURTYARD_SIGN_CLOSE',
                    'COURTYARD_SIGN_REPLAY_CLOSE',
                    'COURTYARD_RECEIPT_CLOSE',
                    'COURTYARD_SOUL_SELECT',
                    'COURTYARD_WANHUA_OPEN_CLOSE',
                    'COURTYARD_WANHUA_RESULT_CLOSE',
                ])
            return handled
        if kind == 'wanhua_result_wait':
            wanhua_wait_frames += 1
            if wanhua_wait_frames < 16:
                if isinstance(getattr(task.device, 'image', None), np.ndarray):
                    sleep(0.25)
                continue
            # Bounded fallback (~4s) if theme changed the close cross template.
            kind = 'wanhua_result'
            current = ('wanhua_result', (1185, 64))
        else:
            wanhua_wait_frames = 0
        if kind in clicked:
            # The fortune card or 万华牌 pack-opening overlay can pop above an
            # already-closed receipt, which then re-appears once those layers
            # are closed (observed live 2026-12-06 08:00 & 2026-12-09 09:41).
            # Allow receipt replay only after a new blocking layer closed (max 2).
            if kind == 'receipt' and receipt_rearm_ready and receipt_replays < 2:
                receipt_replays += 1
                receipt_rearm_ready = False
                clicked.discard('receipt')
            # Every 5-day milestone sign (e.g. 第2065签, 2026-12-09 09:06) shows an
            # extra cumulative-reward layer on top of the base fortune card. Allow
            # exactly one sign replay when the card center visibly changed after
            # the first sign close; never replay on an unchanged stuck frame.
            elif kind == 'sign' and sign_replays == 0 and _sign_card_changed(last_sign_card, task.device.image):
                sign_replays = 1
                clicked.discard('sign')
                if hasattr(task.device, 'confirm_control_progress'):
                    try:
                        task.device.confirm_control_progress(['COURTYARD_SIGN_CLOSE'])
                    except Exception:
                        pass
            else:
                # Allow the animation to settle, but never replay a close input.
                if isinstance(getattr(task.device, 'image', None), np.ndarray):
                    sleep(0.25)
                continue
        if kind == 'soul_choice' and on_success is None:
            raise TaskRecoveryFailed('Courtyard soul choice requires an active claim')
        if kind == 'receipt' and on_success is not None and receipt_replays == 0:
            on_success()
        if kind == 'soul_choice':
            control = 'COURTYARD_SOUL_SELECT'
        elif kind == 'sign' and sign_replays > 0:
            control = 'COURTYARD_SIGN_REPLAY_CLOSE'
        else:
            control = 'COURTYARD_' + kind.upper() + '_CLOSE'
        if kind == 'sign':
            last_sign_card = _sign_card_crop(task.device.image)
        if task.device.click(*current[1],control_name=control) is False:
            raise TaskRecoveryFailed('Courtyard claim popup close was not dispatched')
        if kind in ('sign_bonus', 'sign', 'wanhua_open', 'wanhua_result'):
            receipt_rearm_ready = True
        elif kind == 'receipt':
            receipt_rearm_ready = False
        clicked.add(kind);handled=True;previous=None;stable=0;layer_captures=0
        # Control may rest after dispatch; give the next layer its observation budget.
        # Bounded by 32 captures/layer (160 total) and the hard deadline.
        deadline=monotonic()+task.device.performance.timeout(12)
    raise TaskRecoveryFailed('Courtyard claim popup did not close after one input per layer')


def courtyard_claim_succeeded(image):
    """The user's 领取成功 title alone confirms this courtyard claim."""
    if not isinstance(image,np.ndarray) or image.ndim!=3 or abs(image.shape[1]-1280)>3 or abs(image.shape[0]-720)>3:
        return False
    crop=image[10:95,275:510]
    return cv2.minMaxLoc(cv2.matchTemplate(crop,_template('courtyard_claim_success.png'),
                                          cv2.TM_CCOEFF_NORMED))[1]>=.92
