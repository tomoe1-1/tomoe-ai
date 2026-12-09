"""Dismiss monthly 新花合战 popups (season splash + pass purchase overlay).

First login each month when opening 花合战 / page_daily, Onmyoji shows:
1) Full-screen season splash (霜月开启 etc.) — UI text 「点击空白处关闭此界面」
2) Pass purchase overlay — UI text 「点击空白处关闭弹窗」

Neither has an X. User confirmed: click the blank band below. Evidence:
- season splash: templates tn_title + tn_badge/tn_hint; dismiss at (640,710)
  (y≈683 via minitouch was too high; adb tap 640,710 cleared title)
- buy overlay: templates tn_buy_hint + tn_buy_price; same blank band y≈705

Hooked from BaseTask.screenshot alongside claim_gift_popup so live runs and
rule scripts both clear them. Uses device.click(..., control_check=False)
because blank-dismiss frames barely change until the right y lands, and the
click-verification latch would otherwise block retries.
"""
from module.atom.image import RuleImage
from module.exception import GameStuckError
from module.logger import logger


# --- season splash (霜月开启) ---
I_TN_TITLE = RuleImage(
    roi_front=(780, 30, 420, 140), roi_back=(700, 0, 560, 240),
    threshold=0.80, method='Template matching',
    file='./tasks/Component/talisman_new_popup/tn_title.png',
)
I_TN_HINT = RuleImage(
    roi_front=(470, 650, 340, 50), roi_back=(380, 600, 520, 120),
    threshold=0.68, method='Template matching',
    file='./tasks/Component/talisman_new_popup/tn_hint.png',
)
I_TN_BADGE = RuleImage(
    roi_front=(1080, 40, 160, 220), roi_back=(1000, 0, 280, 320),
    threshold=0.72, method='Template matching',
    file='./tasks/Component/talisman_new_popup/tn_badge.png',
)

# --- purchase overlay after splash ---
I_TN_BUY_HINT = RuleImage(
    roi_front=(480, 690, 320, 30), roi_back=(400, 660, 480, 60),
    threshold=0.70, method='Template matching',
    file='./tasks/Component/talisman_new_popup/tn_buy_hint.png',
)
I_TN_BUY_PRICE = RuleImage(
    roi_front=(520, 560, 180, 60), roi_back=(450, 520, 320, 120),
    threshold=0.70, method='Template matching',
    file='./tasks/Component/talisman_new_popup/tn_buy_price.png',
)

# Blank band under the art / under the buy bar (proven: 640,710 season; 640,705 buy).
_DISMISS_POINTS = ((640, 710), (640, 705), (640, 715), (560, 710), (720, 710))


def _img(task):
    return getattr(task.device, 'image', None)


def _frame_id(task):
    dev = getattr(task, 'device', None)
    return getattr(dev, 'image_frame_id', None) if dev is not None else None


def _match_cached(task, rule, img) -> bool:
    fid = _frame_id(task)
    if fid is not None and hasattr(task, 'appear'):
        try:
            return bool(task.appear(rule))
        except Exception:
            pass
    try:
        return bool(rule.match(img, frame_id=fid))
    except TypeError:
        return bool(rule.match(img))


def _season_visible(task) -> bool:
    img = _img(task)
    if img is None or not _match_cached(task, I_TN_TITLE, img):
        return False
    # Second marker: badge preferred (stable); hint soft-misses on anim frames.
    return bool(_match_cached(task, I_TN_BADGE, img) or _match_cached(task, I_TN_HINT, img))


def _buy_visible(task) -> bool:
    img = _img(task)
    if img is None:
        return False
    # Dual marker: hint text + price card (avoids FP on other bottom captions).
    return bool(_match_cached(task, I_TN_BUY_HINT, img) and _match_cached(task, I_TN_BUY_PRICE, img))


def _click_blank(task, tag: str) -> None:
    # Prefer OAS device.click with verification off — blank taps are soft until
    # the correct y. Fall back through a few points in the bottom band.
    for i, (x, y) in enumerate(_DISMISS_POINTS):
        name = f'{tag}_{i}_{y}'
        try:
            task.device.click(x, y, control_check=False, control_name=name)
            return
        except Exception as e:
            logger.warning(f'{tag} click ({x},{y}) failed: {e}')
    # Last resort: adb tap at proven season dismiss point.
    try:
        task.device.adb_shell('input tap 640 710')
    except Exception as e:
        logger.warning(f'{tag} adb tap failed: {e}')


def dismiss_talisman_new_popup(task) -> bool:
    """Dismiss season splash and/or purchase overlay; raw device screenshots."""
    if _frame_id(task) is not None and hasattr(task, 'prepare_appear_cache'):
        try:
            task.prepare_appear_cache([I_TN_TITLE, I_TN_BUY_HINT])
        except Exception:
            pass
    handled = False
    # Season splash first (blocks everything).
    for _ in range(4):
        if not _season_visible(task):
            break
        logger.info('新花合战 season splash: click blank below to dismiss')
        _click_blank(task, 'tn_season')
        handled = True
        task.device.sleep(0.9)
        task.device.screenshot()
    else:
        if _season_visible(task):
            raise GameStuckError('新花合战 season splash remained after 4 dismiss attempts')

    # Purchase overlay (often follows the splash on monthly first entry).
    for _ in range(4):
        if not _buy_visible(task):
            break
        logger.info('花合战 purchase overlay: click blank below to dismiss')
        _click_blank(task, 'tn_buy')
        handled = True
        task.device.sleep(0.9)
        task.device.screenshot()
    else:
        if _buy_visible(task):
            raise GameStuckError('花合战 purchase overlay remained after 4 dismiss attempts')

    return handled
