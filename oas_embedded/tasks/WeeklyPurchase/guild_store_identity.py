"""Recognize an already open guild shop under the SDK welcome banner.

This is an observation-only fallback. It never clicks the banner or a product.
"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from tasks.WeeklyPurchase.assets import WeeklyPurchaseAssets as Assets
from tasks.Component.Buy.assets import BuyAssets
from tasks.GlobalGame.assets import GlobalGameAssets as UI

REGIONS = {'sdk_logo': (454, 57, 41, 41), 'left_frame': (177, 122, 40, 65),
           'bottom_frame': (185, 605, 850, 22), 'close': (1030, 126, 53, 48)}


@lru_cache(maxsize=4)
def _template(name):
    path = Path(__file__).resolve().parent / 'guild_store_identity' / (name + '.png')
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1), cv2.COLOR_BGR2RGB)


def _anchors(image):
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return False
    for name, (x, y, w, h) in REGIONS.items():
        patch, template = image[y:y+h, x:x+w], _template(name)
        # Correlation alone also matches a shop dimmed behind a foreground modal.
        if (cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0] < .96
                or np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean() > 10):
            return False
    return True


def guild_store_visible(task):
    if task.appear(Assets.I_RM_CHECK_GUILD_STORE):
        return True
    if not _anchors(task.device.image):
        return False
    # Do not promote a visible background shop through a purchase/reward/modal.
    if any(task.appear(rule) for rule in (
            BuyAssets.I_BUY_PLUS, BuyAssets.I_BUY_SUCCESS, BuyAssets.I_BUY_RMB,
            UI.I_UI_REWARD, UI.I_UI_REWARD_NEW, UI.I_UI_CONFIRM,
            UI.I_UI_CANCEL, UI.I_UI_CONFIRM_SAMLL, UI.I_UI_CANCEL_SAMLL)):
        return False
    return any(task.appear(rule, threshold=.9) for rule in (
        Assets.I_GUILD_HONOR_GIFT, Assets.I_GUILD_BLUE,
        Assets.I_GUILD_SCRAP, Assets.I_GUILD_SKIN))
