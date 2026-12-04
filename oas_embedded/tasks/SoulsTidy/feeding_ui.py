"""Image-only classification of souls background and nested feeding modals.

No OCR, input, mutable RuleImage ROI, or task-completion decisions live here.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from tasks.GameUi.scene import SceneRecognition, SceneTarget
from tasks.SoulsTidy import assets as legacy_assets

ASSETS = Path(__file__).resolve().parent


class _AmbiguousAnchor(Exception):
    pass


@lru_cache(maxsize=24)
def _template(name):
    path = (Path(legacy_assets.__file__).resolve().parent if name.startswith('simple/') else ASSETS) / name
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def _find(image, name, area, *, score=.94, mae=22):
    """Require geometry and absolute pixels; correlation alone accepts dim UI."""
    x, y, w, h = area
    template = _template(name)
    th, tw = template.shape[:2]
    if x < 0 or y < 0 or x+w > image.shape[1] or y+h > image.shape[0] or w < tw or h < th:
        return None
    crop = image[y:y+h, x:x+w]
    scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    found = []
    for _ in range(4):
        _, value, _, loc = cv2.minMaxLoc(scores)
        if not np.isfinite(value) or value < score:
            break
        xx, yy = loc
        difference = float(np.mean(np.abs(crop[yy:yy+th, xx:xx+tw].astype(np.float32)-template)))
        if mae is None or difference <= mae:
            found.append((x+xx, y+yy, tw, th))
        scores[max(0, yy-th):yy+th, max(0, xx-tw):xx+tw] = -1
    if len(found) > 1:
        raise _AmbiguousAnchor(name)
    return found[0] if found else None


def _target(key, owner, box, name):
    return SceneTarget(key=key, owner=owner, bounds=box, name=name)


def _recognize(image):
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        return SceneRecognition(background=None, layers=(), phase='unknown', targets=(), evidence=('unsupported_image',))
    title = _find(image, 'ui/house_title.png', (490, 140, 310, 80), score=.92, mae=None)
    if title is None:
        title = _find(image, 'ui/habits_title.png', (490, 140, 310, 80), score=.92, mae=None)
    text = _find(image, 'ui/confirm_text.png', (400, 235, 480, 135))
    cancel = _find(image, 'ui/confirm_cancel.png', (365, 370, 300, 130))
    accept = _find(image, 'ui/confirm_accept.png', (630, 370, 300, 130))
    corner = _find(image, 'ui/confirm_corner.png', (380, 205, 100, 75))
    if text or cancel or accept or corner:
        boxes = (text, cancel, accept, corner)
        # Identity is this exact feeding question, both buttons, paper corner,
        # and its feeding-house parent. Half-matches must never expose the UI below.
        aligned = all(boxes) and (abs(cancel[1]-accept[1]) <= 3
            and abs(text[0]-corner[0]-51) <= 4 and abs(text[1]-corner[1]-43) <= 4
            and abs(cancel[0]-corner[0]-38) <= 4 and abs(cancel[1]-corner[1]-185) <= 4
            and abs(accept[0]-cancel[0]-228) <= 4)
        if title and aligned:
            return SceneRecognition(background='souls',
                layers=('feeding_house', 'feeding_habits', 'feeding_confirmation'),
                phase='feed_confirmation', targets=(
                    _target('confirm_feed', 'feeding_confirmation', accept, 'SOULS_FEED_CONFIRM'),
                    _target('cancel_feed', 'feeding_confirmation', cancel, 'SOULS_FEED_CANCEL')),
                evidence=('feeding_question', 'cancel_button', 'accept_button', 'paper_corner', 'house_title'))
        return SceneRecognition(background='souls' if title else None,
            layers=('unknown_modal',), phase='unknown_modal', targets=(),
            evidence=('incomplete_or_different_confirmation',))
    if title:
        left = _find(image, 'ui/habits_left.png', (300, 210, 330, 80), mae=None)
        right = _find(image, 'ui/habits_right.png', (655, 210, 330, 80), mae=None)
        if left or right:
            left_clear = _find(image, 'ui/habits_left.png', (300, 210, 330, 80))
            right_clear = _find(image, 'ui/habits_right.png', (655, 210, 330, 80))
            feed = _find(image, 'simple/simple_st_feed_now.png', (910, 570, 125, 120), score=.90)
            done = _find(image, 'ui/habits_accept.png', (715, 540, 200, 100))
            if left_clear and right_clear and feed and done:
                return SceneRecognition(background='souls', layers=('feeding_house', 'feeding_habits'),
                    phase='feeding_habits', targets=(
                        _target('feed', 'feeding_habits', feed, 'SIMPLE_ST_FEED_NOW'),
                        _target('close_habits', 'feeding_habits', done, 'SOULS_TIDY_HABITS_CLOSE')),
                    evidence=('house_title', 'habits_headers', 'feed_control', 'settings_accept'))
            return SceneRecognition(background='souls', layers=('feeding_house', 'unknown_modal'),
                phase='unknown_modal', targets=(), evidence=('occluded_or_incomplete_habits',))
        habit_button = _find(image, 'simple/simple_st_greed_habit.png', (790, 510, 220, 100), score=.90)
        close = _find(image, 'simple/simple_st_greed_close.png', (910, 195, 95, 95), score=.90)
        if habit_button and close:
            return SceneRecognition(background='souls', layers=('feeding_house',), phase='feeding_house',
                targets=(_target('close_house', 'feeding_house', close, 'SIMPLE_ST_GREED_CLOSE'),),
                evidence=('house_title', 'habit_button', 'house_close'))
        return SceneRecognition(background='souls', layers=('unknown_modal',), phase='unknown_modal',
                                targets=(), evidence=('incomplete_house',))
    cat = _find(image, 'simple/simple_st_cat.png', (780, 250, 185, 170), score=.85)
    if cat:
        return SceneRecognition(background='donation', layers=(), phase='donation', targets=(),
                                evidence=('donation_cat',))
    bongna = _find(image, 'simple/simple_st_bongna.png', (1130, 180, 130, 145), score=.90)
    greed = _find(image, 'simple/simple_st_greed.png', (1130, 580, 130, 115), score=.90)
    tidy = _find(image, 'simple/simple_st_tidy.png', (1130, 300, 130, 150), score=.90)
    if bongna and greed and tidy:
        return SceneRecognition(background='souls', layers=(), phase='souls',
            targets=(_target('open_donation', 'souls', bongna, 'SIMPLE_ST_BONGNA'),),
            evidence=('souls_bongna', 'souls_greed', 'souls_tidy'))
    return SceneRecognition(background=None, layers=(), phase='unknown', targets=(), evidence=('unrecognized_ui',))


def recognize_feeding_ui(image):
    try:
        return _recognize(image)
    except _AmbiguousAnchor:
        return SceneRecognition(background=None, layers=(), phase='ambiguous', targets=(),
                                evidence=('duplicate_anchor',), ambiguous=True)
