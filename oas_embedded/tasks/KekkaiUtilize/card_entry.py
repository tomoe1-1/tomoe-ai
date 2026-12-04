"""Locate the guild card sign without changing activation or card selection."""
from pathlib import Path

import numpy as np

from module.atom.click import RuleClick
from module.atom.image import RuleImage
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from module.logger import logger
from tasks.KekkaiUtilize.assets import KekkaiUtilizeAssets


I_CARD_ENTRY = RuleImage(
    roi_front=(889, 300, 33, 90), roi_back=(802, 158, 291, 442),
    threshold=.96, method='Template matching',
    file=str(Path(__file__).resolve().parent / 'realm/card_entry_label.png'),
)


I_CARD_ENTRY_NATIVE = RuleImage(
    roi_front=(891, 301, 33, 90), roi_back=(802, 158, 291, 442),
    threshold=.96, method='Template matching',
    file=str(Path(__file__).resolve().parent / 'realm/card_entry_label_native.png'),
)


# The three characters of the label, cropped away from the right side where an
# active card and its ornaments overlap the sign. A crop covering the whole sign
# scores well on an empty sign but drops below the threshold once a card hangs
# on it, so this narrow crop is the only one that works in both states.
I_CARD_ENTRY_TEXT = RuleImage(
    roi_front=(892, 266, 15, 108), roi_back=(802, 158, 291, 442),
    threshold=.90, method='Template matching',
    file=str(Path(__file__).resolve().parent / 'realm/card_entry_label_text.png'),
)


# Each emulator instance renders the same card sign with slightly different
# scaling and compression, so one instance's crop cannot reach the 0.96
# template threshold on another. Every instance therefore needs its own crop.
I_CARD_ENTRY_TOMOE1 = RuleImage(
    roi_front=(891, 301, 33, 90), roi_back=(802, 158, 291, 442),
    threshold=.96, method='Template matching',
    file=str(Path(__file__).resolve().parent / 'realm/card_entry_label_tomoe1.png'),
)


# Lianxin Mengxiang moves and redraws the card sign. Keep the existing
# search region, source-page gate, pixel check and two-frame input receipt.
I_CARD_ENTRY_LIANXIN = RuleImage(
    roi_front=(930, 360, 25, 78), roi_back=(802, 158, 291, 442),
    threshold=.96, method='Template matching',
    file=str(Path(__file__).resolve().parent / 'realm/card_entry_label_lianxin.png'),
)


# Huahai places the three-character sign farther right than the original skin.
# Match its actual label while retaining the source-page and pixel gates.
I_CARD_ENTRY_HUAHAI = RuleImage(
    roi_front=(936, 327, 24, 68), roi_back=(802, 158, 291, 442),
    threshold=.96, method='Template matching',
    file=str(Path(__file__).resolve().parent / 'realm/card_entry_label_huahai.png'),
)


CARD_ENTRY_RULES = (I_CARD_ENTRY_TEXT, I_CARD_ENTRY_TOMOE1, I_CARD_ENTRY_NATIVE, I_CARD_ENTRY,
                    I_CARD_ENTRY_LIANXIN, I_CARD_ENTRY_HUAHAI)


def _within_sign_region(roi):
    x, y, w, h = roi
    sx, sy, sw, sh = KekkaiUtilizeAssets.O_R_REALM.roi
    return w > 0 and h > 0 and sx <= x and sy <= y and x+w <= sx+sw and y+h <= sy+sh


def _locate(task):
    if not isinstance(task.device.image, np.ndarray) or task.device.image.shape != (720, 1280, 3):
        logger.info('Guild card entry: unexpected screenshot shape')
        return None
    if not task.appear(KekkaiUtilizeAssets.I_REALM_SHIN):
        # The realm skin marker is the cheapest way to tell "the realm page is
        # not on screen" apart from "the card sign did not match". Without this
        # line every failure looks identical in the log.
        logger.info('Guild card entry: not on the realm page, realm skin marker absent')
        return None
    # Stable image identities precede intermittent OCR. Every emulator instance
    # contributes its own crop; all of them describe the same card sign and
    # retain the same click receipt name.
    for rule in CARD_ENTRY_RULES:
        if not task.appear(rule):
            continue
        roi = tuple(rule.roi_front)
        if not _within_sign_region(roi):
            continue
        x, y, w, h = roi
        patch = task.device.image[y:y+h, x:x+w]
        template = rule.image
        # The crops of different instances differ from each other by about the
        # same amount as a live frame differs from its own crop, so this check
        # must stay loose enough to admit animation frames without becoming
        # the reason a located sign is rejected.
        if (patch.shape == template.shape
                and np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean() <= 30):
            # The Huahai stamina-box hit area overlaps the sign's bottom.
            # Keep full text identity but click only its unobstructed top.
            click_roi = (x, y, w, 28) if rule is I_CARD_ENTRY_HUAHAI else roi
            return 'GUILD_CARD_ENTRY_LABEL', click_roi
        logger.info(f'Guild card entry: {rule.name} matched but pixel check rejected the crop')
    # Other realm skins keep their original, restricted OCR fallback.
    if task.ocr_appear(KekkaiUtilizeAssets.O_R_REALM):
        roi = tuple(int(round(v)) for v in KekkaiUtilizeAssets.O_R_REALM.area)
        if _within_sign_region(roi):
            return 'R_REALM', roi
    logger.info('Guild card entry: card sign not found on the realm page')
    return None


def _context(device):
    guard = getattr(device, '_task_flow_guard', None)
    return (getattr(device, '_escape_generation', 0),
            getattr(device, '_accepted_invitation_generation', 0),
            getattr(device, '_handling_invitation', False), id(guard),
            getattr(guard, '_entered', None), getattr(guard, 'command', None),
            getattr(device, '_task_flow_progress_generation', 0))


def guild_card_entry(task):
    """One input and two new target frames; False means no input dispatched."""
    context = _context(task.device)
    if context[2]:
        return False
    first = _locate(task)
    if first is None:
        return False
    frame = task.device.image_frame_id
    task.screenshot()
    if _context(task.device) != context or (frame is None or task.device.image_frame_id is None or task.device.image_frame_id == frame):
        return False
    second = _locate(task)
    if second is None or second[0] != first[0] or second[1][2:] != first[1][2:]:
        return False
    if any(abs(a-b) > 2 for a, b in zip(first[1][:2], second[1][:2])):
        return False
    if _context(task.device) != context:
        return False
    # Dispatch here: returning coordinates would make Navigator capture another,
    # unvalidated source frame before using them.
    name, roi = second
    target = RuleClick(roi_front=roi, roi_back=roi, name=name, profile='High')
    result = task.click_result(target, interval=.8)
    if result.status == ActionStatus.UNCERTAIN or _context(task.device) != context:
        raise TaskRecoveryFailed('Guild card entry context changed after input')
    if result.status == ActionStatus.BLOCKED:
        return False
    def arrived():
        if _context(task.device) != context:
            raise TaskRecoveryFailed('Guild card arrival interrupted by task context change')
        return task.appear(KekkaiUtilizeAssets.I_CHECK_GUILD_CARD)
    verified = task.verify_action_result(
        result, arrived, [target], evidence='guild card placement page', timeout=10)
    return verified.status == ActionStatus.VERIFIED
