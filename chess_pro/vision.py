"""Ultra-fast in-process OpenCV + RapidOCR perception engine for 百鬼棋局.

Zero external HTTP RPC calls. Loads all OAS Chess templates once into memory
(from f:\\tomoe-ai\\oas_embedded\\tasks\\Chess or OAS\\tasks\\Chess) and uses
in-process RapidOCR (PP-OCRv4 ONNX) for ~15-30ms per ROI.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import os
from pathlib import Path
import re
from typing import Optional

import cv2
import numpy as np

from chess_pro.catalog import (
    BOND_OCR_FIX,
    BOND_TIERS,
    GRIGRI_BASE_VALUE,
    KNOWN_BONDS,
    SOUL_BY_NAME,
    SOUL_BY_ROMAJI,
    UNIT_BY_NAME,
    UNIT_BY_ROMAJI,
    extract_bond_from_badge,
    resolve_soul_name,
    resolve_unit_name,
)

# Board 1..12 drop positions & overhead jade star ROIs (verified 1280x720)
SET_POSITIONS: dict[int, tuple[int, int]] = {
    1: (377, 398),
    2: (349, 505),
    3: (473, 398),
    4: (461, 505),
    5: (575, 398),
    6: (569, 505),
    7: (676, 398),
    8: (678, 505),
    9: (778, 398),
    10: (795, 505),
    11: (877, 398),
    12: (902, 505),
}

SET_JADE_AREAS: dict[int, tuple[int, int, int, int]] = {
    1: (313, 311, 29, 28),
    2: (283, 416, 29, 28),
    3: (416, 310, 29, 28),
    4: (398, 415, 29, 28),
    5: (518, 311, 29, 28),
    6: (512, 415, 29, 28),
    7: (621, 310, 29, 28),
    8: (626, 416, 29, 28),
    9: (725, 310, 29, 28),
    10: (739, 415, 29, 28),
    11: (828, 310, 29, 28),
    12: (853, 415, 29, 28),
}

# Verified 1280x720 UI coordinates (from OAS ChessAssets)
HAND_AREA = (179, 540, 957, 158)
BADGE_AREA = (181, 650, 945, 46)
MARKET_TOGGLE_XY = (1205, 656)
EXPERIENCE_XY = (85, 635)
REFRESH_XY = (1201, 451)
SELL_DROP_XY = (85, 650)
CLOSE_SPECIFICS_XY = (238, 310)
OPEN_LINEUP_XY = (287, 34)
CHESS_START_XY = (1191, 628)
WANTED_ACCEPT_XY = (871, 496)
WANTED_REJECT_XY = (871, 587)
WANTED_IGNORE_XY = (812, 92)

SHOP_SLOTS: dict[int, tuple[int, int, int, int]] = {
    5: (350, 61, 167, 140),
    4: (537, 61, 167, 140),
    3: (724, 61, 167, 140),
    2: (911, 61, 167, 140),
    1: (1098, 61, 167, 140),
}
SHOP_GOLD_ROIS: dict[int, tuple[int, int, int, int]] = {
    5: (481, 266, 38, 24),
    4: (668, 266, 38, 24),
    3: (855, 266, 38, 24),
    2: (1042, 266, 38, 24),
    1: (1229, 266, 38, 24),
}
SHOP_NAME_ROIS: dict[int, tuple[int, int, int, int]] = {
    5: (349, 261, 117, 33),
    4: (536, 261, 117, 33),
    3: (723, 261, 117, 33),
    2: (910, 261, 117, 33),
    1: (1097, 261, 117, 33),
}
SHOP_SKILL_ROIS: dict[int, tuple[int, int, int, int]] = {
    5: (372, 165, 94, 94),
    4: (559, 165, 94, 94),
    3: (746, 165, 94, 94),
    2: (933, 165, 94, 94),
    1: (1120, 165, 94, 94),
}

GRIGRI_OPTION_XYS = {1: (365, 270), 2: (643, 270), 3: (920, 270)}
GRIGRI_REFRESH_XYS = {1: (361, 620), 2: (648, 616), 3: (923, 619)}
GRIGRI_NAME_ROIS = {1: (269, 370, 191, 45), 2: (548, 370, 191, 45), 3: (825, 370, 191, 45)}
GRIGRI_ICON_ROIS = {1: (296, 197, 138, 138), 2: (574, 197, 138, 138), 3: (851, 197, 138, 138)}
GRIGRI_REFRESH_COUNT_ROIS = {1: (361, 600, 61, 40), 2: (648, 596, 61, 40), 3: (923, 599, 61, 40)}

DISCOVER_SELECT_ROIS = {
    1: (385, 321, 80, 45),
    2: (600, 321, 80, 45),
    3: (816, 322, 80, 45),
}
DISCOVER_SELECT_XYS = {1: (425, 343), 2: (640, 343), 3: (856, 344)}
DISCOVER_CONTENT_ROIS = {
    1: (340, 148, 170, 172),
    2: (555, 148, 170, 172),
    3: (771, 149, 170, 172),
}

# Embedded verified "荐" recommendation badge template (from OAS recommended.py)
_REC_BADGE_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAABsAAAAbCAAAAACov6uJAAACxklEQVQoFQXBbU9TZxgA4Pt+"
    "zjk9fQ44WqBQDlgQAmXDSAaYiBpxZlkWpyRGJr6ONyXrwvZp2Zd90D/ifyBa3xB72sr0A0Pn"
    "DCglUYHMykswLbQ9Pc85z73rwtPNfU+iGkhXKkwtEwkPFI2ExmgdB5t64+McEADc7d2I7mx"
    "taq2GrTNK4/mW7vtjHABRbqdWz0XUv9PUHzY5SguP9/Tduc4BUeYWp7fOnah49DjH9482Kp"
    "TAgUM9d28YAGz72cxn2TeUn10U/o6JaqAEnm07dHfSAGClxdnV3T+qE05LsKo6qAAl8JLZF"
    "Z80AJCK6y8+mNl1CHSeMlUAaeFEoCs+aQBgKbv88pNXcEDpGmpVAaSFU/6v7t3gCLizkM6W"
    "vmgLckf/ul0DkEmc0g8+/okDsMJSYpH1mFIt52q/qWFAFv5idL/6TgcgL5ua6+hdyVaWtw+"
    "cb1CALBxt6v7npE5Uzq/8VfyRz/0XlO7hXgOALJxsa50d8ku3tPz048C3eiE+X3s0qtI+jk"
    "n8LdL46Ar3RNaaM84MsI1Xz3cb+Gb+hyNVKfw11Dpz1fDEs5m18EXfvY1yyVPQpWODZgrHw"
    "50Pxgzv/cMtbW/Yd/tTPeSCfTWVZoPPwlGzc/oah0QmDG+G978rVSzNBwZbuE8BC38OdUxf"
    "ZrnUvgMrb0ebhXRnEubliIIupjEWisYvsMx6c3A+M9Ek8mvJ11+OhBgIlsZYfceT7yv/ZdX"
    "yZWakrry88Bb6zxgKEiQxVh9N9Ic+alohs3ma7NdLu+1Hm32oEqYwVh+12iMoyNsDc8uWm2"
    "o4oBsaSW0OY3XRZLAxUOFJ8PyFkieYykiptd2qBfzdx9/ZoJDtAAP0iBCQUPNAKeKfwAUEg"
    "opdKApVD7iu83lHANSE/AxvCgYO6FTccxBUH5Es2xKJcwXxlpDCyzvCLntMIgIgABIgIf4P"
    "5CVCURd1EnsAAAAASUVORK5CYII="
)

# Embedded verified lock icon for Hyakki draft (from OAS hyakki_draft.py)
_HYAKKI_LOCK_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAABcAAAAeCAAAAADiTtq0AAACXElEQVQoFR3By29MYRgH4Pf3"
    "feecmemYQS8zEzSqNB2tEBF1F9EliZWNhT/Bn2FlaSEEC6tG3BIRiSAijdBoiVsZt7YGoUz"
    "KzPSc833v+7o8DwaGO91i6mYXNCRvTBhIu50awo5Vubil2fnYss3NtArwrbZkCAfz2qRCpZ"
    "LX2GP8TVPExZQnHDLiOkvllbnEsZl4Wf+daCpZwgE1mf5y0XJLo/yn2ZkPDaQMYL8t9AwWF"
    "u/Pcliq9oQLd6e9sCOMZMt9/fbrnY+GCr3bemXskbNgwYbi6g097empbzZF5tDG8Py4CwM4"
    "DHev3+bf3vvREkt8eJNemRIn1mNvZd0Qf5qKnTHq9/a58Xdcb6jgaLlcClpfUkQkvLqYfvj"
    "uJ957xYlcJmM4SU0UqA8gnuXqY/U4FUEySOdbsiSfDeAsdOwhPE5HknSY5EW93V3pXWISS3"
    "xxwnicCTixhi6/0qUDO/OBWOLLj4lxFsJi7IXn6BraZw2F5K9OiuCcKBjm0nPXN7RVGSH42"
    "qQXnGXmSNNntdnt1ZJ6jgxfn0wUJ436UOK5ty9GB/MkPrLpjamYcDxvGezrtaej1Q5SiSi9"
    "+WTR4NiKoo0lnH79ele1m5mstm89TS2ODHSZGJnam+k91eUJW/jm7WcuxOjmivEm82WmNrK"
    "mY1GCtNV4UOMQA7vXLlMYlyS5iFh0bu7jfJMIpS39JQIRqYpK2qzXPydiBcU1K7oJICVR1f"
    "hno/FLYAm5pVkL0F/6X5I6MkbREViAQARVUkD/AaHIsCDQX0pEMCARATo9GSIC/adqQCJi/"
    "gBl0VUBF8RtpwAAAABJRU5ErkJggg=="
)


@dataclass
class ShopCard:
    slot: int  # 1..5 (5=leftmost, 1=rightmost)
    romaji: Optional[str]
    name: str
    price: int
    click_xy: tuple[int, int]
    has_rec_badge: bool = False
    score: float = 0.0
    source: str = "template"
    is_merge_glow: bool = False


@dataclass
class HandCard:
    kind: str  # "shikigami" | "soul" | "emblem" | "discover" | "protect" | "unknown"
    name: str  # romaji for shikigami/soul, Chinese name for emblem/discover
    display: str
    xy: tuple[int, int]
    roi: tuple[int, int, int, int]
    score: float = 0.0
    star: int = 1  # 1 | 2 | 3 for shikigami cards in hand


@dataclass
class GrigriOption:
    index: int  # 1..3
    quality: Optional[str]
    name: str
    raw_ocr: str
    click_xy: tuple[int, int]
    refresh_xy: tuple[int, int]
    refresh_left: int = 1


@dataclass
class DiscoverOption:
    index: int  # 1..3
    kind: str  # "soul" | "emblem" | "shikigami" | "unknown"
    name: str  # romaji for soul/shikigami, Chinese name for emblem
    display: str
    click_xy: tuple[int, int]


@dataclass
class ChessObservation:
    screen: str = "unknown"  # lobby | matchmaking | realm_vote | in_game | grigri | discover | hyakki | game_over | result_rank | courtyard | unknown
    round_no: Optional[int] = None
    mode: Optional[str] = None  # 备 | 战 | 鬼 | 待
    remaining_s: Optional[int] = None
    gold: Optional[int] = None
    level: Optional[int] = None
    exp_cur: Optional[int] = None
    exp_max: Optional[int] = None
    free_refresh: int = 0
    shop_open: bool = False
    board_stars: dict[int, int] = field(default_factory=dict)  # slot 1..12 -> star 1..3
    left_bonds: dict[str, int] = field(default_factory=dict)  # live ground-truth bond counts from left HUD
    own_hp: Optional[int] = None
    alive_players: Optional[int] = None
    own_rank_live: Optional[int] = None
    streak: Optional[int] = None  # positive = win streak (连胜), negative = loss streak (连败)
    game_over_rank: Optional[int] = None
    specifics_open: bool = False
    use_soul_visible: bool = False
    discover_visible: bool = False
    grigri_visible: bool = False


def _locate_asset_root() -> Path:
    ws = Path(__file__).resolve().parents[1]
    env_oas = os.environ.get("TOMOE_OAS_DIR", "").strip()
    cands = [ws / "oas_embedded" / "tasks" / "Chess"]
    if env_oas:
        cands.insert(0, Path(env_oas) / "tasks" / "Chess")
    cands.append(Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install\tasks\Chess"))
    for p in cands:
        if (p / "c").is_dir() and (p / "shikigami").is_dir():
            return p
    raise FileNotFoundError("Chess assets directory not found")


def _locate_gameui_root() -> Optional[Path]:
    ws = Path(__file__).resolve().parents[1]
    env_oas = os.environ.get("TOMOE_OAS_DIR", "").strip()
    cands = [ws / "oas_embedded" / "tasks" / "GameUi"]
    if env_oas:
        cands.insert(0, Path(env_oas) / "tasks" / "GameUi")
    cands.append(Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install\tasks\GameUi"))
    for p in cands:
        if p.is_dir():
            return p
    return None


def _load_rgb(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _match_in_roi(
    img: np.ndarray,
    tmpl: np.ndarray,
    roi: tuple[int, int, int, int],
    threshold: float = 0.78,
) -> Optional[tuple[float, int, int, int, int]]:
    x, y, w, h = roi
    ih, iw = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + w), min(ih, y + h)
    crop = img[y0:y1, x0:x1]
    th, tw = tmpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    res = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(res)
    if not np.isfinite(score) or score < threshold:
        return None
    return float(score), x0 + px, y0 + py, tw, th


def _match_all_in_roi(
    img: np.ndarray,
    tmpl: np.ndarray,
    roi: tuple[int, int, int, int],
    threshold: float = 0.75,
    dx_nms: int = 28,
    dy_nms: int = 38,
    max_hits: int = 12,
) -> list[tuple[float, int, int, int, int]]:
    x, y, w, h = roi
    ih, iw = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + w), min(ih, y + h)
    crop = img[y0:y1, x0:x1]
    th, tw = tmpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return []
    res = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
    hits: list[tuple[float, int, int, int, int]] = []
    while len(hits) < max_hits:
        _, score, _, (px, py) = cv2.minMaxLoc(res)
        if not np.isfinite(score) or score < threshold:
            break
        hits.append((float(score), x0 + px, y0 + py, tw, th))
        res[max(0, py - dy_nms) : py + dy_nms + 1, max(0, px - dx_nms) : px + dx_nms + 1] = -1.0
    return hits


class ChessVision:
    """In-process OpenCV + RapidOCR perception engine."""

    def __init__(self, asset_root: Optional[Path] = None, ocr_threads: int = 2) -> None:
        self.asset_root = Path(asset_root) if asset_root else _locate_asset_root()
        self.gameui_root = _locate_gameui_root()

        # Load UI templates (RGB)
        self.ui: dict[str, np.ndarray] = {}
        c_dir = self.asset_root / "c"
        for f in sorted(c_dir.glob("*.png")):
            img = _load_rgb(f)
            if img is not None:
                self.ui[f.stem] = img

        # Load shikigami hand & store templates (RGB + 0.5x grayscale + left-65% occlusion-proof)
        self.hand_shiki: dict[str, np.ndarray] = {}
        self.hand_shiki_half: dict[str, np.ndarray] = {}
        self.hand_shiki_left_half: dict[str, np.ndarray] = {}
        self.hand_shiki_left_rgb: dict[str, np.ndarray] = {}
        for f in sorted((self.asset_root / "shikigami" / "card").glob("card_*.png")):
            img = _load_rgb(f)
            if img is not None:
                rom = f.stem[len("card_") :]
                self.hand_shiki[rom] = img
                g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                h_half = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))
                self.hand_shiki_half[rom] = h_half
                # Left 65% stays 100% unoccluded even when hand overflows to 10-12 cards!
                lw = max(8, int(h_half.shape[1] * 0.65))
                self.hand_shiki_left_half[rom] = np.ascontiguousarray(h_half[:, :lw])
                lw_rgb = max(12, int(img.shape[1] * 0.65))
                self.hand_shiki_left_rgb[rom] = np.ascontiguousarray(img[:, :lw_rgb])

        self.store_shiki: dict[str, np.ndarray] = {}
        self.store_shiki_half: dict[str, np.ndarray] = {}
        for f in sorted((self.asset_root / "shikigami" / "store").glob("store_*.png")):
            img = _load_rgb(f)
            if img is not None:
                rom = f.stem[len("store_") :]
                self.store_shiki[rom] = img
                g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                self.store_shiki_half[rom] = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))

        # Also load auto-cached S4 templates (exact card_*.png first, then store_*.png fallback!)
        s4_dir = Path(__file__).resolve().parents[1] / "data" / "chess_pro" / "s4_templates"
        if s4_dir.is_dir():
            for f in sorted(s4_dir.glob("card_*.png")):
                rom = f.stem[len("card_") :]
                img = _load_rgb(f)
                if img is None:
                    continue
                self.hand_shiki[rom] = img
                g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                h_half = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))
                self.hand_shiki_half[rom] = h_half
                lw = max(8, int(h_half.shape[1] * 0.65))
                self.hand_shiki_left_half[rom] = np.ascontiguousarray(h_half[:, :lw])
                lw_rgb = max(12, int(img.shape[1] * 0.65))
                self.hand_shiki_left_rgb[rom] = np.ascontiguousarray(img[:, :lw_rgb])
            for f in sorted(s4_dir.glob("store_*.png")):
                rom = f.stem[len("store_") :]
                img = _load_rgb(f)
                if img is None:
                    continue
                g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                if rom not in self.store_shiki:
                    self.store_shiki[rom] = img
                    self.store_shiki_half[rom] = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))
                if rom not in self.hand_shiki_left_half:
                    sub = g[: max(8, int(g.shape[0] * 0.82)), :]
                    resized = cv2.resize(sub, (40, max(8, int(sub.shape[0] * 40 / max(1, sub.shape[1])))))
                    lw = max(8, int(40 * 0.65))
                    self.hand_shiki_left_half[rom] = np.ascontiguousarray(resized[:, :lw])

        # Load soul templates (RGB + 0.5x grayscale)
        self.hand_souls: dict[str, np.ndarray] = {}
        self.hand_souls_half: dict[str, np.ndarray] = {}
        for f in sorted((self.asset_root / "soul").glob("sou_*.png")):
            rom = f.stem[len("sou_") :]
            if rom in SOUL_BY_ROMAJI:
                img = _load_rgb(f)
                if img is not None:
                    self.hand_souls[rom] = img
                    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    self.hand_souls_half[rom] = cv2.resize(g, (max(4, g.shape[1] // 2), max(4, g.shape[0] // 2)))

        # Load badge/grigri icons indexed by Chinese name via badge_hand_icons if available
        self.grigri_icons: dict[str, tuple[str, np.ndarray]] = {}
        self._load_grigri_icons()

        # Pre-scaled 21x21 star magatama templates for instant 1*/2*/3* hand card star detection
        self._hand_star_tmpls: dict[int, np.ndarray] = {}
        for s in (1, 2, 3):
            t = self.ui.get(f"c_card_{s}")
            if t is not None:
                self._hand_star_tmpls[s] = cv2.resize(t, (21, 21))

        # v144.1: Precomputed directional 45-degree diamond border templates for instant 0/1/2 board item detection
        _d_sz = 27
        _d_c = _d_sz // 2
        _d_yy, _d_xx = np.mgrid[-_d_c : _d_c + 1, -_d_c : _d_c + 1]
        _d_dist = np.abs(_d_xx) + np.abs(_d_yy)
        self._diamond_tmpls: list[tuple[np.ndarray, np.ndarray]] = []
        for _rad in (11, 12):
            _on = (_d_dist == _rad) | (_d_dist == _rad - 1)
            _off = (_d_dist == _rad + 2) | (_d_dist == _rad - 3)
            _t1 = np.zeros((_d_sz, _d_sz), dtype=np.float32)
            _t2 = np.zeros((_d_sz, _d_sz), dtype=np.float32)
            _t1[_on & (_d_xx * _d_yy > 0)] = 1.0
            _t1[_off & (_d_xx * _d_yy > 0)] = -0.5
            _t2[_on & (_d_xx * _d_yy < 0)] = 1.0
            _t2[_off & (_d_xx * _d_yy < 0)] = -0.5
            self._diamond_tmpls.append((_t1, _t2))

        # Embedded grayscale templates
        self._rec_badge_gray = cv2.imdecode(
            np.frombuffer(base64.b64decode(_REC_BADGE_B64), np.uint8), cv2.IMREAD_GRAYSCALE
        )
        self._hyakki_lock_gray = cv2.imdecode(
            np.frombuffer(base64.b64decode(_HYAKKI_LOCK_B64), np.uint8), cv2.IMREAD_GRAYSCALE
        )

        # Navigation templates from GameUi (exact page_*.png stems)
        self.nav_ui: dict[str, np.ndarray] = {}
        if self.gameui_root is not None:
            want_nav = {
                "page_main_goto_town",
                "page_town_goto_entertainment",
                "page_entertainment_goto_chess",
                "page_check_chess",
                "page_check_main",
                "page_check_town",
                "page_check_entertainment",
                "page_chess_exit_to_lobby",
                "page_chess_exit_to_lobby_2",
                "page_chess_rank_goto_lobby",
                "page_check_chess_rank",
                "page_back_yollow",
                "page_back_y",
                "page_town_goto_main",
                "page_main_goto_shikigami_records",
                "page_main_goto_team",
                "page_main_scroll_close",
            }
            for png in self.gameui_root.rglob("*.png"):
                if png.stem in want_nav:
                    im = _load_rgb(png)
                    if im is not None:
                        self.nav_ui[png.stem] = im
            back = _load_rgb(self.gameui_root.parent / "GlobalGame" / "ui" / "ui_ui_back_yellow.png")
            if back is not None:
                self.nav_ui["ui_ui_back_yellow"] = back

        # Lazy-loaded RapidOCR
        self._ocr = None
        self._ocr_threads = max(1, min(4, int(ocr_threads)))

    def _load_grigri_icons(self) -> None:
        badge_dir = self.asset_root / "badge"
        icons_py = badge_dir / "badge_hand_icons.py"
        icons_pyc = badge_dir / "badge_hand_icons.pyc"
        ns: dict = {}
        if icons_py.is_file():
            try:
                exec(icons_py.read_text(encoding="utf-8"), ns)
            except Exception:
                return
        elif icons_pyc.is_file():
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("_tomoe_badge_hand_icons", icons_pyc)
                if spec is None or spec.loader is None:
                    return
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                ns = vars(mod)
            except Exception:
                return
        else:
            return
        file_idx: dict[str, str] = ns.get("BADGE_FILE_INDEX") or {}
        qual_idx: dict[str, str] = ns.get("BADGE_QUALITY_INDEX") or {}
        for name, rel in file_idx.items():
            im = _load_rgb(badge_dir / rel)
            if im is not None:
                self.grigri_icons[name] = (qual_idx.get(name, ""), im)

    def _ensure_ocr(self):
        if self._ocr is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ModuleNotFoundError as exc:
                if exc.name != "rapidocr_onnxruntime":
                    raise
                from vision.ocr_bridge import TomoeOcrModelProxy

                proxy = TomoeOcrModelProxy(prefer_http=False, input_color="bgr")

                def local_ocr(image, *, use_det, **kwargs):
                    if use_det:
                        boxes = proxy.detect_and_ocr(image, drop_score=0.35)
                        return [(box.box, box.ocr_text, box.score) for box in boxes], None
                    return [proxy.ocr_single_line(image)], None

                self._ocr = local_ocr
            else:
                self._ocr = RapidOCR(
                    intra_op_num_threads=self._ocr_threads,
                    inter_op_num_threads=1,
                    print_verbose=False,
                )
        return self._ocr

    def ocr_rec_only(self, rgb: np.ndarray, roi: tuple[int, int, int, int], min_score: float = 0.45) -> str:
        """Ultra-fast rec-only OCR (~30-90ms, 30x faster than det+rec!) for tight HUD ROIs."""
        x, y, w, h = roi
        ih, iw = rgb.shape[:2]
        crop = rgb[max(0, y) : min(ih, y + h), max(0, x) : min(iw, x + w)]
        if crop.size == 0:
            return ""
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        ocr = self._ensure_ocr()
        res, _ = ocr(bgr, use_det=False, use_cls=False, use_rec=True)
        if res and len(res) >= 1 and float(res[0][1]) >= min_score:
            return "".join(str(res[0][0]).split())
        return ""

    def ocr_single(self, rgb: np.ndarray, roi: tuple[int, int, int, int], allow_det: bool = False) -> str:
        """Fast single-line OCR on a small ROI (~40-90ms rec-only; optional det fallback)."""
        text = self.ocr_rec_only(rgb, roi, min_score=0.55)
        if text or not allow_det:
            if text:
                return text
            return self.ocr_rec_only(rgb, roi, min_score=0.35)
        x, y, w, h = roi
        ih, iw = rgb.shape[:2]
        crop = rgb[max(0, y) : min(ih, y + h), max(0, x) : min(iw, x + w)]
        if crop.size == 0:
            return ""
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        ocr = self._ensure_ocr()
        res2, _ = ocr(bgr, use_det=True, use_cls=False, use_rec=True)
        if not res2:
            return ""
        parts = [str(row[1]) for row in res2 if float(row[2]) >= 0.50]
        return "".join("".join(parts).split())

    def ocr_boxes(
        self, rgb: np.ndarray, roi: tuple[int, int, int, int], min_score: float = 0.60
    ) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Multi-box OCR in ROI; returns [(text, score, (x0, y0, x1, y1))]."""
        x, y, w, h = roi
        ih, iw = rgb.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        crop = rgb[y0 : min(ih, y + h), x0 : min(iw, x + w)]
        if crop.size == 0:
            return []
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        ocr = self._ensure_ocr()
        res, _ = ocr(bgr, use_det=True, use_cls=False, use_rec=True)
        out: list[tuple[str, float, tuple[int, int, int, int]]] = []
        if not res:
            return out
        for row in res:
            box, text, score = row[0], str(row[1]), float(row[2])
            if score < min_score:
                continue
            clean = "".join(text.split())
            if not clean:
                continue
            xs = [int(p[0]) + x0 for p in box]
            ys = [int(p[1]) + y0 for p in box]
            out.append((clean, score, (min(xs), min(ys), max(xs), max(ys))))
        return out

    # --- UI presence helpers -------------------------------------------------

    def appear_ui(
        self, rgb: np.ndarray, name: str, roi: tuple[int, int, int, int], threshold: float = 0.78
    ) -> Optional[tuple[int, int]]:
        tmpl = self.ui.get(name)
        if tmpl is None:
            tmpl = self.nav_ui.get(name)
        if tmpl is None:
            return None
        hit = _match_in_roi(rgb, tmpl, roi, threshold)
        if hit is None:
            return None
        _, x, y, w, h = hit
        return x + w // 2, y + h // 2

    def is_in_game(self, rgb: np.ndarray) -> bool:
        return (
            self.appear_ui(rgb, "c_open_lineup", (250, 5, 70, 60), 0.75) is not None
            or self.appear_ui(rgb, "c_question_check", (195, 5, 65, 55), 0.75) is not None
        )

    def is_shop_open(self, rgb: np.ndarray, allow_ocr_fallback: bool = False) -> bool:
        if self.appear_ui(rgb, "c_refresh", (1155, 405, 90, 90), 0.72) is not None:
            return True
        if self.appear_ui(rgb, "c_refresh_not_gold", (1155, 405, 90, 90), 0.72) is not None:
            return True
        if self.appear_ui(rgb, "c_check_market", (1195, 310, 55, 50), 0.75) is not None:
            return True
        # v142: Particle / fox-fire / free-refresh glow can dip template score below 0.72 (fixes f2d36b R22-R23
        # 38g & c4231c R22-R23 18g double-tapping shop closed on itself!). Confirm via '刷新' label OCR!
        weak_hit = (
            allow_ocr_fallback
            or self.appear_ui(rgb, "c_refresh", (1155, 405, 90, 90), 0.56) is not None
            or self.appear_ui(rgb, "c_refresh_not_gold", (1155, 405, 90, 90), 0.56) is not None
            or self.appear_ui(rgb, "c_check_market", (1195, 310, 55, 50), 0.60) is not None
        )
        if weak_hit:
            lbl = self.ocr_single(rgb, (1158, 468, 90, 42))
            if "刷新" in lbl:
                return True
        return False

    def is_grigri_visible(self, rgb: np.ndarray) -> bool:
        return self.appear_ui(rgb, "c_select_grigri", (520, 65, 245, 60), 0.75) is not None

    def discover_choices_visible(self, rgb: np.ndarray) -> list[int]:
        hits = []
        for idx, roi in DISCOVER_SELECT_ROIS.items():
            if self.appear_ui(rgb, f"c_select_soul_{idx}", roi, 0.75) is not None:
                hits.append(idx)
        return hits

    def is_game_over(self, rgb: np.ndarray) -> bool:
        return (
            self.appear_ui(rgb, "c_game_over_1", (535, 390, 225, 55), 0.75) is not None
            or self.appear_ui(rgb, "c_game_over_2", (535, 390, 225, 55), 0.75) is not None
        )

    def is_lobby(self, rgb: np.ndarray) -> bool:
        return self.appear_ui(rgb, "c_chess_start", (1140, 575, 105, 105), 0.75) is not None

    def is_matchmaking(self, rgb: np.ndarray) -> bool:
        return self.appear_ui(rgb, "c_cancel_waiting", (570, 585, 140, 70), 0.75) is not None

    def is_result_rank(self, rgb: np.ndarray) -> bool:
        return (
            self.appear_ui(rgb, "c_restart_again", (1045, 630, 210, 70), 0.75) is not None
            or self.appear_ui(rgb, "c_share", (1140, 560, 100, 100), 0.75) is not None
            or self.appear_ui(rgb, "page_check_chess_rank", (0, 0, 1280, 720), 0.75) is not None
            or self.appear_ui(rgb, "page_chess_rank_goto_lobby", (0, 0, 1280, 720), 0.75) is not None
            or self.appear_ui(rgb, "page_chess_exit_to_lobby", (0, 0, 1280, 720), 0.75) is not None
            or self.appear_ui(rgb, "page_chess_exit_to_lobby_2", (0, 0, 1280, 720), 0.75) is not None
        )

    def is_specifics_open(self, rgb: np.ndarray) -> bool:
        return self.appear_ui(rgb, "c_shikigami_specifics", (920, 210, 345, 85), 0.75) is not None

    def read_specifics_souls(self, rgb: np.ndarray) -> tuple[Optional[str], list[dict]]:
        """Read unit romaji & equipped soul slots (with clickable '➖' unequip XY) from open prep specifics panel."""
        self.last_specifics_readonly = False
        if not self.is_specifics_open(rgb):
            return None, []
        unit_rom: Optional[str] = None
        for nm_txt, _sc, _bx in sorted(self.ocr_boxes(rgb, (990, 92, 185, 50), min_score=0.45), key=lambda b: b[2][0]):
            u = resolve_unit_name(nm_txt)
            if u is not None:
                unit_rom = u.romaji
                break
        # Check if panel says "仅可查看" (combat mode -> cannot unequip; widen ROI across 1-line..5-line skill heights!)
        bot_txt = self.ocr_single(rgb, (990, 500, 210, 110), allow_det=True)
        if "仅可查看" in bot_txt:
            self.last_specifics_readonly = True
            return unit_rom, []
        # v155a: Specifics soul diamonds + labels shift vertically by ~23px per skill description line!
        # Live pixel calibration: 1-line (妖狐 y=462..486, minus y=414), 2-line (山童 y=485..510, minus y=436),
        # 3-line (蟹姬 y=508..532, minus y=451), 4-line (古笼火 y=531..555, minus y=474).
        # Scan wide y=445..590 starting at x=975 (Slot 0 labels start x>=985; skill prose starts x=935..945),
        # and locate each red '➖' button dynamically relative to its detected label's y0!
        boxes = self.ocr_boxes(rgb, (975, 445, 245, 145), min_score=0.45)
        items_by_slot: dict[int, dict] = {}
        for text, _sc, (x0, y0, x1, y1) in sorted(boxes, key=lambda b: (b[2][1], b[2][0])):
            clean = text.strip("()（）[]【】")
            if not clean or "出售" in clean or "仅可查看" in clean:
                continue
            if len(clean) > 8 and "纹章" not in clean and "朱印" not in clean:
                continue
            slot_idx = 0 if x0 < 1090 else 1
            if slot_idx in items_by_slot:
                continue
            matched_kind: Optional[str] = None
            matched_name: Optional[str] = None
            matched_disp: Optional[str] = None
            if "纹章" in clean or "朱印" in clean:
                matched_kind, matched_name, matched_disp = "emblem", clean, clean
            else:
                soul = resolve_soul_name(clean)
                if soul is None and len(clean) > 2:
                    for pref_len in (4, 3, 2):
                        if len(clean) >= pref_len:
                            soul = resolve_soul_name(clean[:pref_len])
                            if soul is not None:
                                break
                if soul is not None:
                    matched_kind, matched_name, matched_disp = "soul", soul.romaji, soul.name
            if matched_kind is None:
                continue
            bx0 = 1048 if slot_idx == 0 else 1166
            bx1 = min(1275, bx0 + 34)
            by0 = max(385, int(y0) - 66)
            by1 = min(715, max(by0 + 28, int(y0) - 34))
            default_minus = (1064 if slot_idx == 0 else 1182, max(395, int(y0) - 50))
            default_label = (1030 if slot_idx == 0 else 1148, int((y0 + y1) // 2))
            minus_xy = default_minus
            patch = rgb[by0:by1, bx0:bx1].astype(np.int16)
            if patch.size:
                r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
                red_mask = (r > 150) & (r - g > 55) & (r - b > 55)
                ys, xs = np.where(red_mask)
                if len(xs) >= 20:
                    minus_xy = (bx0 + int(np.median(xs)), by0 + int(np.median(ys)))
            items_by_slot[slot_idx] = {
                "kind": matched_kind,
                "name": matched_name,
                "display": matched_disp,
                "label_xy": default_label,
                "minus_xy": minus_xy,
            }
        items = [items_by_slot[k] for k in sorted(items_by_slot.keys())]
        return unit_rom, items

    def detect_wanted_invite(
        self,
        rgb: np.ndarray,
        *,
        profile: str = "tomoe1",
        policy: Optional[str] = None,
    ) -> dict:
        """Detect Onmyoji '协助悬赏封印' co-op wanted invite modal (<0.2ms pre-filter + template/OCR verify)."""
        try:
            from standalone.wanted_invite import detect_wanted_invite as _detect_wi
            return _detect_wi(
                rgb,
                input_color="rgb",
                profile=profile,
                policy=policy,
                allow_ocr=True,
                ocr_fn=lambda _bgr, roi: self.ocr_rec_only(rgb, roi, min_score=0.40),
            )
        except Exception:
            pass
        # Fallback: color pre-filter + title OCR (default action: accept!)
        g_patch = rgb[470:520, 845:905].astype(np.int16)
        r_patch = rgb[562:612, 845:905].astype(np.int16)
        green_ok = int(((g_patch[:, :, 1] > 150) & (g_patch[:, :, 1] - g_patch[:, :, 0] > 35)).sum()) >= 50
        red_ok = int(((r_patch[:, :, 0] > 150) & (r_patch[:, :, 0] - r_patch[:, :, 2] > 50)).sum()) >= 50
        if not (green_ok and red_ok):
            return {"present": False, "fast_rejected": True}
        txt = self.ocr_rec_only(rgb, (515, 38, 275, 58), min_score=0.40)
        if not any(k in txt for k in ("悬赏", "协助", "封印")):
            return {"present": False, "fast_rejected": False}
        return {
            "present": True,
            "policy": policy or "accept",
            "action": "accept",
            "reward_kind": "other",
            "click_xy": WANTED_ACCEPT_XY,
            "accept_xy": WANTED_ACCEPT_XY,
            "reject_xy": WANTED_REJECT_XY,
            "ignore_xy": WANTED_IGNORE_XY,
            "confirm_via": "fallback_color+ocr",
        }

    def is_wanted_invite_open(self, rgb: np.ndarray) -> bool:
        """Detect Onmyoji '协助悬赏封印' co-op wanted invite modal (<0.2ms pre-filter + template/OCR)."""
        return bool(self.detect_wanted_invite(rgb).get("present"))

    # --- HUD readers ---------------------------------------------------------

    def read_round_mode_time(self, rgb: np.ndarray, fast: bool = True) -> tuple[Optional[int], Optional[str], Optional[int]]:
        """Read (round_no, mode, remaining_seconds) from top bar (~90ms in fast rec-only mode)."""
        round_no: Optional[int] = None
        mode: Optional[str] = None
        rem: Optional[int] = None

        if fast:
            r_raw = self.ocr_rec_only(rgb, (475, 2, 100, 30), min_score=0.35)
            m = re.search(r"(\d{1,2})\s*回", r_raw) or re.search(r"(\d{1,2})", r_raw)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 60:
                    round_no = val
            m_raw = self.ocr_rec_only(rgb, (695, 2, 125, 30), min_score=0.35)
            for ch in ("战", "鬼", "待", "备"):
                if ch in m_raw:
                    mode = ch
                    tm = re.search(rf"{ch}\s*(\d{{1,2}})", m_raw)
                    if tm:
                        rem = int(tm.group(1))
                    break
            if rem is None:
                # Tight numeric fallback right of mode glyph
                m2 = re.search(r"(\d{1,2})\s*$", m_raw)
                if m2:
                    rem = int(m2.group(1))
                    if mode is None and round_no is not None and round_no <= 3:
                        mode = "备"

        if mode is None:
            if (
                self.appear_ui(rgb, "c_chess_mode_prepare", (600, 0, 400, 44), 0.76) is not None
                or self.appear_ui(rgb, "c_chess_mode_prepare_2", (600, 0, 400, 44), 0.72) is not None
            ):
                mode = "备"

        if (round_no is None or mode is None) and not fast:
            boxes = self.ocr_boxes(rgb, (430, 0, 480, 42), min_score=0.40)
            joined = " ".join(t for t, _, _ in boxes)
            if round_no is None:
                m = re.search(r"(\d{1,2})\s*回", joined)
                if m:
                    val = int(m.group(1))
                    if 1 <= val <= 60:
                        round_no = val
            if mode is None:
                for t, _, _ in boxes:
                    for ch in ("战", "鬼", "待", "备"):
                        if ch in t:
                            mode = ch
                            tm = re.search(rf"{ch}\s*(\d{{1,2}})", t)
                            if tm:
                                rem = int(tm.group(1))
                            break
                    if mode is not None:
                        break
            if rem is None:
                for t, _, (x0, _, _, _) in boxes:
                    if x0 >= 660 and re.fullmatch(r"\d{1,2}", t):
                        rem = int(t)
                        if mode is None and round_no is not None and round_no <= 3:
                            mode = "备"
                        break

        return round_no, mode, rem

    def read_gold(self, rgb: np.ndarray) -> Optional[int]:
        # Use DET+REC ocr_boxes FIRST so the curved golden coin icon at x=1170..1201 (which shifts
        # right on 1-digit numbers!) is separated into its own box instead of merging with '8' -> '58'!
        boxes = self.ocr_boxes(rgb, (1160, 630, 96, 48))
        digit_cands: list[tuple[int, float, int]] = []
        for text, score, (x1, y1, x2, y2) in boxes:
            clean = text.strip()
            if score < 0.65 or not re.fullmatch(r"\d{1,3}", clean):
                continue
            # Strictly inside the gold-bag digit row (excludes coin icon x1<1186, hyakki HP y2>674, realm text)
            if x1 < 1186 or y1 < 634 or y2 > 674:
                continue
            val = int(clean)
            if 0 <= val <= 500:
                digit_cands.append((x1, score, val))
        if digit_cands:
            # Pick rightmost pure-digit box (most immune to any left-edge coin artifact)
            digit_cands.sort(key=lambda item: (item[0], item[1]))
            return digit_cands[-1][2]
        # Fallback ONLY if bright cream gold-bag background is visible (prevents false reads on result/realm screens!)
        bag_patch = rgb[636:670, 1200:1244]
        if bag_patch.size > 0 and float(bag_patch.mean()) >= 115.0:
            raw = self.ocr_rec_only(rgb, (1196, 634, 58, 42), min_score=0.65).strip()
            if re.fullmatch(r"\d{1,3}", raw):
                val = int(raw)
                return val if 0 <= val <= 500 else None
        return None

    def read_streak(self, rgb: np.ndarray) -> Optional[int]:
        """Read current win/loss streak above gold bag: +N = 连胜 (orange), -N = 连败 (blue)."""
        icon = rgb[574:602, 1170:1202].astype(np.int16)
        warm = int(((icon[:, :, 0] - icon[:, :, 2] > 35) & (icon[:, :, 0] > 140)).sum())
        cool = int(((icon[:, :, 2] - icon[:, :, 0] > 20) & (icon[:, :, 2] > 120)).sum())
        raw = self.ocr_rec_only(rgb, (1202, 578, 36, 26), min_score=0.35)
        m = re.search(r"(\d{1,2})", raw)
        if not m:
            return None
        cnt = int(m.group(1))
        if cnt == 0:
            return 0
        if cnt > 30:
            return None
        if warm > cool + 30:
            return cnt
        if cool > warm + 25:
            return -cnt
        return 0

    def read_level(self, rgb: np.ndarray) -> Optional[int]:
        raw = self.ocr_single(rgb, (124, 676, 60, 36))
        m = re.search(r"(10|[1-9])", raw)
        if m:
            return int(m.group(1))
        cn = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        for k, v in cn.items():
            if k in raw:
                return v
        return None

    def read_exp(self, rgb: np.ndarray) -> tuple[Optional[int], Optional[int]]:
        raw = self.ocr_single(rgb, (50, 540, 90, 48))
        m = re.search(r"(\d{1,3})\s*[/／]\s*(\d{1,3})", raw)
        if not m:
            return None, None
        cur, mx = int(m.group(1)), int(m.group(2))
        if 0 <= cur <= mx and mx > 0:
            return cur, mx
        return None, None

    def read_free_refresh(self, rgb: np.ndarray) -> int:
        if not self.is_shop_open(rgb):
            return 0
        # Ground-truth gate: refresh cost label below "刷新" (1195, 505, 40, 32) MUST read '0'!
        # Prevents boss-arena background edges at (1178, 388) from false-positing as '1' and draining 34-38g!
        price_raw = self.ocr_single(rgb, (1195, 505, 40, 32))
        if "0" not in price_raw or "2" in price_raw:
            return 0
        raw = self.ocr_single(rgb, (1178, 388, 48, 30))
        m = re.search(r"(\d{1,2})", raw)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 20:
                return val
        return 1

    def read_sidebar_hp(self, rgb: np.ndarray) -> tuple[Optional[int], Optional[int], Optional[int]]:
        """Read (own_hp, alive_players, own_rank_live) from right-edge 8-player sidebar.

        Calibrated on live 1280x720 S4 frames:
        8 player rows sit at y_top = 48 + 62*i (i=0..7):
          - Name box: y ~ [52+62*i, 76+62*i], x ~ [1085, 1215]
          - HP value: y ~ [77+62*i, 100+62*i], x ~ [1155, 1218]
        Strictly stops at y <= 545 so it NEVER overlaps the gold coin bag at y=636!
        """
        boxes = self.ocr_boxes(rgb, (1080, 44, 142, 500), min_score=0.45)
        row_names: dict[int, str] = {}
        row_hps: dict[int, int] = {}

        for text, _sc, (x0, y0, x1, y1) in boxes:
            yc = (y0 + y1) / 2.0
            row_idx = int((yc - 44.0) // 62.0)
            if not (0 <= row_idx <= 7):
                continue
            rel_y = yc - (44.0 + row_idx * 62.0)
            # Lower half of row (rel_y >= 28) holds HP integer; upper half holds player name
            if rel_y >= 28.0:
                # CRITICAL: Reject combat damage/heal popups (e.g. "-15", "-8", "+3") overlaid on HP!
                # Otherwise "-15" gets misread as own_hp=15 and triggers false R15 survival ALL-IN!
                if "-" in text or "+" in text or "−" in text:
                    continue
                m = re.search(r"(\d{1,3})", text)
                if m:
                    val = int(m.group(1))
                    if 0 <= val <= 100:
                        row_hps[row_idx] = val
            else:
                row_names[row_idx] = row_names.get(row_idx, "") + text

        own_idx: Optional[int] = None
        for idx, nm in row_names.items():
            low = nm.lower()
            if "tomoe" in low or "小号" in nm:
                own_idx = idx
                break

        # Fallback: gold text highlight inside name sub-band (y=[50+62*i, 76+62*i])
        if own_idx is None:
            rgb16 = rgb.astype(np.int16)
            r, g, b = rgb16[:, :, 0], rgb16[:, :, 1], rgb16[:, :, 2]
            gold = (r > 180) & (g > 150) & (b < 140) & (r - b > 65) & (r - g < 50)
            scores = [int(gold[50 + 62 * i : 76 + 62 * i, 1110:1215].sum()) for i in range(8)]
            if max(scores) >= 16:
                best_i = int(np.argmax(scores))
                second = sorted(scores, reverse=True)[1]
                if scores[best_i] > second * 1.35:
                    own_idx = best_i

        alive = sum(1 for hp in row_hps.values() if hp > 0)
        if alive == 0:
            # Fallback to avatar color saturation across the 8 exact rows
            for i in range(8):
                cy = 74 + 62 * i
                patch = rgb[max(0, cy - 20) : min(545, cy + 20), 1218:1272]
                if patch.size and float(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[:, :, 1].mean()) >= 24.0:
                    alive += 1

        own_hp = row_hps.get(own_idx) if own_idx is not None else None
        if own_hp == 0:
            own_hp = None
        own_rank = (own_idx + 1) if own_idx is not None else None
        return own_hp, (alive if 1 <= alive <= 8 else None), own_rank

    def read_game_over_rank(self, rgb: np.ndarray) -> Optional[int]:
        """Read exact rank (1..8) from game-over banner, result leaderboard, OR share popup.

        v137: Reject frames occluded by '正在连接' spinner AND enforce Top-4 gold-banner / '恭喜'
        vs Bottom-4 silver-banner / '对局结束' invariant (fixes 5adebe 第六名+正在连接 -> fake rank=1!).
        """
        cn = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8}
        for roi_idx, roi in enumerate((
            (180, 0, 280, 80),      # Result leaderboard header: "百鬼棋局 · 第X名"
            (190, 140, 440, 185),   # Share card: "第X名" + "大人本场百鬼棋局...获得第X名"
            (430, 185, 440, 215),   # Game-over modal center
        )):
            boxes = self.ocr_boxes(rgb, roi, min_score=0.45)
            joined = "".join(t for t, _, _ in boxes)
            if not joined:
                continue
            if "正在连接" in joined or "重连" in joined:
                return None
            m = re.search(r"第\s*([1-8一二三四五六七八])\s*名?", joined)
            if m:
                ch = m.group(1)
                rank_val = int(ch) if ch.isdigit() else cn[ch]
                if roi_idx == 2 and rank_val <= 4:
                    # Verify golden Top-4 banner vs silver Bottom-4 '对局结束' banner!
                    sub_boxes = self.ocr_boxes(rgb, (430, 345, 440, 95), min_score=0.45)
                    sub_joined = "".join(t for t, _, _ in sub_boxes)
                    if "正在连接" in sub_joined or "对局结束" in sub_joined:
                        return None
                    patch = rgb[215:360, 430:870].astype(np.int16)
                    gold_px = int(((patch[:, :, 0] > 195) & (patch[:, :, 1] > 130) & (patch[:, :, 0] - patch[:, :, 2] > 65)).sum())
                    if gold_px < 500 and "恭喜" not in sub_joined and "恭喜" not in joined:
                        return None
                return rank_val
        return None

    # --- Board star detection ------------------------------------------------

    def read_left_bonds(self, rgb: np.ndarray) -> dict[str, int]:
        """Read live ground-truth bond counts from left synergy sidebar (x=40..160, y=90..535)."""
        boxes = self.ocr_boxes(rgb, (60, 90, 100, 445), min_score=0.45)
        if not boxes:
            return {}
        ocr = self._ensure_ocr()
        unique_1tier = {"六道", "荒川之主", "冥府之主", "海国少主", "雪巫女", "鬼王", "九尾妖狐", "狩日将军", "森林王者"}
        found: dict[str, int] = {}
        for text, _sc, (x0, y0, x1, y1) in boxes:
            norm = text.replace("甲胃", "甲胄")
            clean = BOND_OCR_FIX.get(norm, norm)
            if clean not in KNOWN_BONDS:
                continue
            crop = rgb[max(0, y0 + 20) : min(720, y0 + 44), 40:63]
            if crop.size == 0:
                found[clean] = 1
                continue
            # Fast single-pass inv_wh OCR first; only fallback to raw BGR if inv_wh returns no digit (3x speedup!)
            best_digit = 0
            wh = np.minimum(np.minimum(crop[:, :, 0], crop[:, :, 1]), crop[:, :, 2])
            up_wh = cv2.resize(wh, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            _, th_wh = cv2.threshold(up_wh, 145, 255, cv2.THRESH_BINARY)
            inv_wh = cv2.cvtColor(255 - th_wh, cv2.COLOR_GRAY2BGR)
            res, _ = ocr(inv_wh, use_det=False, use_cls=False, use_rec=True)
            txt = str(res[0][0]) if res else ""
            m = re.search(r"([1-9])", txt)
            if m:
                best_digit = int(m.group(1))
            else:
                # Wider BGR fallback (handles silver-tier glowing diamond rims like 狐妖 4 / 分裂 2!)
                crop2 = rgb[max(0, y0 + 14) : min(720, y0 + 44), 38:68]
                if crop2.size > 0:
                    up_bgr = cv2.resize(
                        cv2.cvtColor(crop2, cv2.COLOR_RGB2BGR),
                        None,
                        fx=3.0,
                        fy=3.0,
                        interpolation=cv2.INTER_CUBIC,
                    )
                    res2, _ = ocr(up_bgr, use_det=False, use_cls=False, use_rec=True)
                    txt2 = str(res2[0][0]) if res2 else ""
                    m2 = re.search(r"([1-9])", txt2)
                    if m2:
                        best_digit = int(m2.group(1))
            if best_digit == 0:
                best_digit = 1
            # Golden tier diamond guard: only lift to the bond's REAL gold tier!
            # (Prevents 2-piece gold bonds like 常世/源氏兵器 from misreading as 常世=6!)
            tiers = BOND_TIERS.get(clean, (1,))
            gold_tier = max(t for t in tiers if t <= 6) if any(t <= 6 for t in tiers) else tiers[-1]
            if clean not in unique_1tier and gold_tier >= 2 and best_digit < gold_tier and (best_digit >= 2 or gold_tier == 2):
                diam = rgb[max(0, y0 - 4) : min(720, y0 + 40), 14:58].astype(np.int16)
                if diam.size:
                    gold_px = int(
                        ((diam[:, :, 0] > 180) & (diam[:, :, 1] > 140) & (diam[:, :, 2] < 110) & (diam[:, :, 0] - diam[:, :, 2] > 75)).sum()
                    )
                    if gold_px >= 85:
                        best_digit = max(best_digit, gold_tier)
            found[clean] = best_digit
        return found

    def read_board_stars(self, rgb: np.ndarray) -> dict[int, int]:
        """Read exact star level (1/2/3) on all 12 board slots using jade templates."""
        jade_tmpls = [self.ui.get(f"c_card_{s}") for s in (1, 2, 3)]
        if not all(t is not None for t in jade_tmpls):
            return {}
        out: dict[int, int] = {}
        ih, iw = rgb.shape[:2]
        for pos, (x, y, w, h) in SET_JADE_AREAS.items():
            x0, y0 = max(0, x - 14), max(0, y - 14)
            x1, y1 = min(iw, x + w + 14), min(ih, y + h + 14)
            crop = rgb[y0:y1, x0:x1]
            best_star = 0
            best_score = 0.0
            for star, tmpl in enumerate(jade_tmpls, 1):
                th, tw = tmpl.shape[:2]
                if crop.shape[0] < th or crop.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, (px, py) = cv2.minMaxLoc(res)
                if score > best_score:
                    actual = crop[py : py + th, px : px + tw]
                    mae = float(np.abs(actual.astype(np.int16) - tmpl.astype(np.int16)).mean())
                    if score >= 0.72 and mae <= 36.0:
                        best_score = float(score)
                        best_star = star
            if best_star > 0:
                out[pos] = best_star
        return out

    def read_board_equip_counts(
        self, rgb: np.ndarray, board_stars: Optional[dict[int, int]] = None
    ) -> dict[int, int]:
        """Visually count equipped soul/emblem diamonds (0, 1, or 2) above each board unit's HP bar (<1.5ms).
        v144.1: Eliminates dragging leftover souls onto 2/2 full shikigami (calibrated 100% precision on live shots!)."""
        if self.is_shop_open(rgb):
            return {}
        slots = sorted(board_stars.keys()) if board_stars is not None else sorted(SET_JADE_AREAS.keys())
        if not slots:
            return {}
        ih, iw = rgb.shape[:2]
        sz = 27
        out: dict[int, int] = {}
        for sl in slots:
            area = SET_JADE_AREAS.get(sl)
            if area is None:
                continue
            jx, jy, _, _ = area
            x0, x1 = max(0, jx + 24), min(iw, jx + 86)
            y0, y1 = max(0, jy - 27), min(ih, jy + 5)
            sub = rgb[y0:y1, x0:x1]
            if sub.shape[0] < sz or sub.shape[1] < sz:
                out[sl] = 0
                continue
            gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            g_nwse = np.clip(np.abs(gx + gy) / 1.4142135, 0.0, 260.0) / 260.0
            g_nesw = np.clip(np.abs(gx - gy) / 1.4142135, 0.0, 260.0) / 260.0
            smap: Optional[np.ndarray] = None
            for t1, t2 in self._diamond_tmpls:
                m1 = cv2.matchTemplate(g_nwse, t1, cv2.TM_CCOEFF_NORMED)
                m2 = cv2.matchTemplate(g_nesw, t2, cv2.TM_CCOEFF_NORMED)
                m = 0.5 * (m1 + m2) * (np.minimum(m1, m2) > 0.12).astype(np.float32)
                smap = m if smap is None else np.maximum(smap, m)
            if smap is None or smap.shape[1] < 10:
                out[sl] = 0
                continue
            s1 = float(smap[:, 1:10].max())
            s2 = float(smap[:, 26:min(36, smap.shape[1])].max()) if smap.shape[1] > 26 else 0.0
            if s1 >= 0.16 and s2 >= 0.17:
                out[sl] = 2
            elif s1 >= 0.16:
                out[sl] = 1
            else:
                out[sl] = 0
        return out

    def read_board_population(
        self, rgb: np.ndarray, expected_level: Optional[int] = None
    ) -> tuple[Optional[int], Optional[int]]:
        """Read ground-truth centered `deployed/max_pop` floor counter (e.g. '7/7', '9/9') when shop is closed."""
        if self.is_shop_open(rgb):
            return None, None
        txt = self.ocr_single(rgb, (560, 235, 195, 95), allow_det=True)
        if not txt:
            return None, None
        m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", txt)
        if m:
            cur, cap = int(m.group(1)), int(m.group(2))
            if 0 <= cur <= 12 and 1 <= cap <= 12 and cur <= cap + 1:
                return cur, cap
        # Brush-font '/' is occasionally read as 1/7/I between two digits (e.g. '919' -> 9/9, '777' -> 7/7)
        clean = re.sub(r"\s+", "", txt)
        if expected_level is not None and 1 <= expected_level <= 10:
            m2 = re.fullmatch(rf"(\d{{1,2}})[/|17Il\\]({expected_level})", clean)
            if m2:
                cur = int(m2.group(1))
                if 0 <= cur <= expected_level + 1:
                    return cur, expected_level
        return None, None

    # --- Shop scanning (5 slots: templates + OCR fallback for S4 units!) -----

    def _slot_has_rec_badge(self, rgb: np.ndarray, slot: int) -> bool:
        if self._rec_badge_gray is None:
            return False
        x, y, w, _ = SHOP_SLOTS[slot]
        crop = rgb[max(0, y - 5) : min(720, y + 50), max(0, x + w - 58) : min(1280, x + w + 2)]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        t = self._rec_badge_gray
        if gray.shape[0] < t.shape[0] or gray.shape[1] < t.shape[1]:
            return False
        _, score, _, _ = cv2.minMaxLoc(cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED))
        return float(score) >= 0.88

    def _slot_has_merge_glow(self, rgb: np.ndarray, slot: int) -> bool:
        """Detect the golden animated merge-upgrade glow (instant 2*/3*) around a shop card (<0.1ms).

        Calibrated across 15 live shop slots: true instant-merge cards score bright_gold>=646, top_glow>=344,
        while all non-merge cards (including 4/5-cost gold borders & 1-copy owned cards) score bright_gold<=57!
        """
        sx, sy, sw, _ = SHOP_SLOTS[slot]
        ih, iw = rgb.shape[:2]
        tl = rgb[max(0, sy - 6) : min(ih, sy + 44), max(0, sx - 6) : min(iw, sx + 44)].astype(np.int16)
        top_b = rgb[max(0, sy - 8) : min(ih, sy + 2), max(0, sx) : min(iw, sx + sw)].astype(np.int16)
        if tl.size == 0 or top_b.size == 0:
            return False
        r1, g1, b1 = tl[:, :, 0], tl[:, :, 1], tl[:, :, 2]
        bright_gold = int(((r1 > 220) & (g1 > 195) & (r1 - b1 > 35)).sum())
        r2, g2, b2 = top_b[:, :, 0], top_b[:, :, 1], top_b[:, :, 2]
        top_glow = int(((r2 > 215) & (g2 > 185) & (r2 - b2 > 45)).sum())
        return bright_gold >= 260 and top_glow >= 200

    def _slot_is_empty(self, rgb: np.ndarray, slot: int) -> bool:
        """Check whether shop slot still has a gold price icon or card art."""
        gold_tmpl = self.ui.get("store_gold")
        if gold_tmpl is not None:
            gx, gy, gw, gh = SHOP_GOLD_ROIS[slot]
            # Search slightly wider around gold icon
            hit = _match_in_roi(rgb, gold_tmpl, (gx - 28, gy - 6, gw + 36, gh + 12), 0.72)
            if hit is not None:
                return False
        # Secondary check: card crop variance (purchased slots turn dark/flat)
        x, y, w, h = SHOP_SLOTS[slot]
        crop = rgb[y + 15 : y + h - 15, x + 15 : x + w - 15]
        return float(np.std(crop)) < 18.0

    def scan_shop(self, rgb: np.ndarray, ocr_unknowns: bool = True) -> list[ShopCard]:
        """Ultra-fast scan of all 5 shop slots (~35ms via 0.5x grayscale + rec-only OCR fallback)."""
        if not self.is_shop_open(rgb):
            return []
        cards: list[ShopCard] = []
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for slot in (5, 4, 3, 2, 1):
            if self._slot_is_empty(rgb, slot):
                continue
            sx, sy, sw, sh = SHOP_SLOTS[slot]
            crop_gray = gray_full[sy : sy + sh, sx : sx + sw]
            crop_half = cv2.resize(crop_gray, (max(8, sw // 2), max(8, sh // 2)))
            click_xy = (sx + sw // 2, sy + sh // 2 + 25)
            has_rec = self._slot_has_rec_badge(rgb, slot)
            has_merge_glow = self._slot_has_merge_glow(rgb, slot)

            # 1. Ultra-fast 0.5x grayscale template match against all store templates (~7ms/slot)
            best_rom: Optional[str] = None
            best_score = 0.0
            for rom, tmpl in self.store_shiki_half.items():
                th, tw = tmpl.shape[:2]
                if crop_half.shape[0] < th or crop_half.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(crop_half, tmpl, cv2.TM_CCOEFF_NORMED)
                _, sc, _, _ = cv2.minMaxLoc(res)
                if sc > best_score:
                    best_score = float(sc)
                    best_rom = rom

            # 1b. If borderline (0.58..0.72), verify on full-res RGB before falling back to OCR
            if best_score < 0.72:
                crop_rgb = rgb[sy : sy + sh, sx : sx + sw]
                for rom, tmpl in self.store_shiki.items():
                    th, tw = tmpl.shape[:2]
                    if crop_rgb.shape[0] < th or crop_rgb.shape[1] < tw:
                        continue
                    res = cv2.matchTemplate(crop_rgb, tmpl, cv2.TM_CCOEFF_NORMED)
                    _, sc, _, _ = cv2.minMaxLoc(res)
                    if sc > best_score:
                        best_score = float(sc)
                        best_rom = rom

            if best_rom is not None and best_score >= 0.70:
                u = UNIT_BY_ROMAJI.get(best_rom)
                price = u.cost if u else self._read_slot_price(rgb, slot)
                cards.append(
                    ShopCard(
                        slot=slot,
                        romaji=best_rom,
                        name=u.name if u else best_rom,
                        price=price,
                        click_xy=click_xy,
                        has_rec_badge=has_rec,
                        is_merge_glow=has_merge_glow,
                        score=best_score,
                        source="template",
                    )
                )
                continue

            # 2. OCR fallback (rec-only first, then det+rec if empty!) for S4 / glowing / animated cards!
            if ocr_unknowns:
                name_raw = self.ocr_single(rgb, SHOP_NAME_ROIS[slot], allow_det=True)
                u = resolve_unit_name(name_raw)
                if u is not None:
                    cards.append(
                        ShopCard(
                            slot=slot,
                            romaji=u.romaji,
                            name=u.name,
                            price=u.cost,
                            click_xy=click_xy,
                            has_rec_badge=has_rec,
                            is_merge_glow=has_merge_glow,
                            score=0.80,
                            source="ocr_name",
                        )
                    )
                elif name_raw and len(name_raw) >= 2:
                    price = self._read_slot_price(rgb, slot)
                    cards.append(
                        ShopCard(
                            slot=slot,
                            romaji=None,
                            name=name_raw,
                            price=price if 1 <= price <= 5 else 3,
                            click_xy=click_xy,
                            has_rec_badge=has_rec,
                            is_merge_glow=has_merge_glow,
                            score=0.50,
                            source="ocr_raw",
                        )
                    )
        return cards

    def _read_slot_price(self, rgb: np.ndarray, slot: int) -> int:
        raw = self.ocr_rec_only(rgb, SHOP_GOLD_ROIS[slot], min_score=0.35)
        m = re.search(r"([1-5])", raw)
        return int(m.group(1)) if m else 3

    # --- Hand scanning (shikigami, souls, emblems, discover, protect) --------

    def _detect_hand_card_star(self, rgb: np.ndarray, card_x0: int) -> int:
        """Detect exact star level (1/2/3) of a shikigami card in hand (<0.3ms, 100% calibrated)."""
        patch = rgb[552:574, max(0, card_x0 - 6) : min(1280, card_x0 + 18)].astype(np.int16)
        if patch.size == 0:
            return 1
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        silver = int(((r > 180) & (g > 180) & (b > 180) & (np.abs(r - b) < 28)).sum())
        gold = int(((r > 205) & (g > 175) & (b < 115) & (r - b > 95)).sum())

        tsc = {1: 0.0, 2: 0.0, 3: 0.0}
        crop = rgb[546:584, max(0, card_x0 - 14) : min(1280, card_x0 + 28)]
        if crop.shape[0] >= 21 and crop.shape[1] >= 21:
            for s, t in self._hand_star_tmpls.items():
                _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED))
                tsc[s] = float(sc)

        # Require template agreement so white snowy arena backgrounds (silver>=80 behind 1* cards!)
        # NEVER falsely flip a 1* bronze card (tsc[1]~0.48 vs tsc[2]~0.24) into 2* silver!
        if (tsc[3] >= 0.44 and tsc[3] > tsc[2] + 0.04 and tsc[3] > tsc[1] + 0.04) or (
            gold >= 38 and tsc[3] >= tsc[1]
        ):
            return 3
        if (tsc[2] >= 0.44 and tsc[2] > tsc[1] + 0.05) or (
            silver >= 50 and tsc[2] > tsc[1]
        ):
            return 2
        return 1

    @staticmethod
    def is_non_shikigami_hand_card(rgb: np.ndarray, cx: int) -> bool:
        """Hard pixel-level separator between soul/emblem/discover cards and shikigami cards.

        Calibrated across 27 live hand cards (50x-300x separation):
          - Souls & Emblems have a solid white bottom name strip (white_bot=1045..1400, dark_bot=200..376).
          - Shikigami cards have a solid dark bottom bond strip (white_bot=4..21, dark_bot=1267..2459).
        Returns True if the card at x=cx looks like a soul/emblem/discover (NEVER sell!).
        """
        ih, iw = rgb.shape[:2]
        if ih < 700 or iw < 1200:
            return False
        x0 = max(0, int(cx) - 42)
        x1 = min(iw, int(cx) + 42)
        if x1 - x0 < 30:
            return False
        patch = rgb[660:698, x0:x1]
        white_bot = int(((patch[:, :, 0] > 200) & (patch[:, :, 1] > 200) & (patch[:, :, 2] > 200)).sum())
        dark_bot = int(((patch[:, :, 0] < 60) & (patch[:, :, 1] < 60) & (patch[:, :, 2] < 60)).sum())
        return white_bot >= 250 or (white_bot >= 120 and dark_bot < 550)

    def scan_hand(self, rgb: np.ndarray, scan_badges: bool = True) -> list[HandCard]:
        """Ultra-fast scan of HAND_AREA (~120ms via 0.5x grayscale + optional badge OCR)."""
        hx, hy, hw, hh = HAND_AREA
        hand_rgb = rgb[hy : hy + hh, hx : hx + hw]
        if float(np.std(hand_rgb)) < 12.0:
            return []

        raw_hits: list[HandCard] = []
        claimed_xs: list[int] = []

        # 1. Protect card (守护之印): template matches bottom label text (~y=678), so lift drag center -35px into card body!
        protect_tmpl = self.ui.get("c_hakuzosu_protect")
        if protect_tmpl is not None:
            for sc, x, y, w, h in _match_all_in_roi(rgb, protect_tmpl, HAND_AREA, 0.78):
                cx = x + w // 2
                cy = max(595, min(650, (y + h // 2) - 35))
                raw_hits.append(HandCard("protect", "hakuzosu_protect", "守护之印", (cx, cy), (x, y, w, h), sc))
                claimed_xs.append(cx)

        # 2. Fast 0.5x grayscale match for ALL 20 souls (~25ms)
        hand_gray = cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2GRAY)
        hand_half = cv2.resize(hand_gray, (max(8, hw // 2), max(8, hh // 2)))

        soul_cands: list[HandCard] = []
        for rom, tmpl in self.hand_souls_half.items():
            th, tw = tmpl.shape[:2]
            if hand_half.shape[0] < th or hand_half.shape[1] < tw:
                continue
            res = cv2.matchTemplate(hand_half, tmpl, cv2.TM_CCOEFF_NORMED)
            while True:
                _, sc, _, (px, py) = cv2.minMaxLoc(res)
                if not np.isfinite(sc) or sc < 0.70:
                    break
                cx = hx + (px + tw // 2) * 2
                cy = max(618, min(655, hy + (py + th // 2) * 2))
                sdef = SOUL_BY_ROMAJI[rom]
                soul_cands.append(HandCard("soul", rom, sdef.name, (cx, cy), (hx + px * 2, hy + py * 2, tw * 2, th * 2), float(sc)))
                res[max(0, py - 18) : py + 19, max(0, px - 14) : px + 15] = -1.0

        for cand in sorted(soul_cands, key=lambda c: c.score, reverse=True):
            if any(abs(cand.xy[0] - ox) <= 28 for ox in claimed_xs):
                continue
            raw_hits.append(cand)
            claimed_xs.append(cand.xy[0])

        # 3. Fast 0.5x grayscale left-65% occlusion-proof match + FULL-RES RGB verification!
        #    Real hand cards score rgb>=0.92 & mae<=17 at y in [570, 578]; grayscale false positives
        #    (e.g. zenhyou->hon_shin_sanbi or empty snow->shiki) score rgb<=0.73 & mae>=34 -> 100% rejected!
        shiki_cands: list[HandCard] = []
        for rom, tmpl in self.hand_shiki_left_half.items():
            th, tw = tmpl.shape[:2]
            if hand_half.shape[0] < th or hand_half.shape[1] < tw:
                continue
            res = cv2.matchTemplate(hand_half, tmpl, cv2.TM_CCOEFF_NORMED)
            while True:
                _, sc, _, (px, py) = cv2.minMaxLoc(res)
                if not np.isfinite(sc) or sc < 0.78:
                    break
                res[max(0, py - 16) : py + 17, max(0, px - 12) : px + 13] = -1.0
                x0_est = hx + px * 2
                y0_est = hy + py * 2
                # Real hand cards sit strictly on the fixed bottom hand row (y0 ~ 571..576)
                if not (562 <= y0_est <= 586):
                    continue
                eff_score = float(sc)
                t_rgb = self.hand_shiki_left_rgb.get(rom)
                if t_rgb is not None:
                    trh, trw = t_rgb.shape[:2]
                    px0 = max(0, x0_est - 4)
                    py0 = max(0, y0_est - 4)
                    patch = rgb[py0 : min(720, py0 + trh + 8), px0 : min(1280, px0 + trw + 8)]
                    if patch.shape[0] < trh or patch.shape[1] < trw:
                        continue
                    r_rgb = cv2.matchTemplate(patch, t_rgb, cv2.TM_CCOEFF_NORMED)
                    _, sc_rgb, _, (rx, ry) = cv2.minMaxLoc(r_rgb)
                    matched = patch[ry : ry + trh, rx : rx + trw]
                    mae = float(np.abs(matched.astype(np.int16) - t_rgb.astype(np.int16)).mean())
                    if sc_rgb < 0.80 or mae > 28.0:
                        continue
                    eff_score = float(sc_rgb)
                    x0_est = px0 + rx
                    y0_est = py0 + ry
                cx = min(1250, x0_est + tw + 8)
                cy = max(612, min(645, y0_est + th - 4))
                if any(abs(cx - ox) <= 22 for ox in claimed_xs):
                    continue
                if self.is_non_shikigami_hand_card(rgb, cx):
                    continue
                u = UNIT_BY_ROMAJI.get(rom)
                shiki_cands.append(
                    HandCard("shikigami", rom, u.name if u else rom, (cx, cy), (x0_est, y0_est, tw * 2, th * 2), eff_score)
                )

        kept_shiki: list[HandCard] = []
        for cand in sorted(shiki_cands, key=lambda c: c.score, reverse=True):
            if any(abs(cand.xy[0] - k.xy[0]) <= 24 for k in kept_shiki):
                continue
            cand.star = self._detect_hand_card_star(rgb, cand.roi[0])
            kept_shiki.append(cand)
            claimed_xs.append(cand.xy[0])

        # 4. Badge-area OCR ONLY when requested (finds 发现御魂 / 发现纹章 / XX纹章 / souls on left edge!)
        if scan_badges:
            badge_boxes = self.ocr_boxes(rgb, BADGE_AREA, min_score=0.55)
            for text, score, (x0, y0, x1, y1) in badge_boxes:
                clean = text.strip("()（）[]【】")
                cx = (x0 + x1) // 2
                cy = (y0 + y1) // 2
                card_xy = (cx, min(675, max(595, cy - 35)))
                if clean in ("发现御魂", "发现纹章", "发现式神"):
                    if not any(abs(cx - ox) <= 22 for ox in claimed_xs):
                        raw_hits.append(HandCard("discover", clean, clean, card_xy, (x0, y0, x1 - x0, y1 - y0), score))
                        claimed_xs.append(cx)
                elif "复制" in clean:
                    # v146: Champion duplicator card (e.g. 梦山 realm 黄金复制术, often OCR'd as 黄金复制求!)
                    if not any(abs(cx - ox) <= 22 for ox in claimed_xs):
                        is_silver = any(k in clean for k in ("白银", "次级", "初级", "青铜"))
                        dup_name = "silver_duplicator" if is_silver else "gold_duplicator"
                        dup_disp = "白银复制术" if is_silver else "黄金复制术"
                        raw_hits.append(HandCard("duplicator", dup_name, dup_disp, card_xy, (x0, y0, x1 - x0, y1 - y0), score))
                        claimed_xs.append(cx)
                elif "纹章" in clean and clean != "发现纹章":
                    if not any(abs(cx - ox) <= 22 for ox in claimed_xs):
                        bond = extract_bond_from_badge(clean)
                        canon_name = f"{bond}纹章" if bond else clean
                        raw_hits.append(HandCard("emblem", canon_name, canon_name, card_xy, (x0, y0, x1 - x0, y1 - y0), score))
                        claimed_xs.append(cx)
                else:
                    soul = resolve_soul_name(clean)
                    if soul is not None and not any(abs(cx - ox) <= 22 for ox in claimed_xs):
                        raw_hits.append(
                            HandCard("soul", soul.romaji, soul.name, card_xy, (x0, y0, x1 - x0, y1 - y0), score)
                        )
                        claimed_xs.append(cx)

        all_cards = raw_hits + kept_shiki
        all_cards.sort(key=lambda c: c.xy[0])
        return all_cards

    # --- Grigri (符咒) scanning ----------------------------------------------

    def scan_grigri(self, rgb: np.ndarray) -> list[GrigriOption]:
        quality: Optional[str] = None
        for q, key in (("gold", "c_grigri_gold"), ("silver", "c_grigri_silver"), ("copper", "c_grigri_copper")):
            if self.appear_ui(rgb, key, (570, 130, 150, 65), 0.75) is not None:
                quality = q
                break

        options: list[GrigriOption] = []
        for idx in (1, 2, 3):
            raw = self.ocr_single(rgb, GRIGRI_NAME_ROIS[idx])
            name = self._resolve_grigri_text(raw, quality)
            if not name:
                name = self._match_grigri_icon(rgb, idx, quality) or raw
            # Read refresh counter ("1" or "0")
            ref_raw = self.ocr_single(rgb, GRIGRI_REFRESH_COUNT_ROIS[idx])
            ref_left = 0 if "0" in ref_raw and "1" not in ref_raw else 1
            options.append(
                GrigriOption(
                    index=idx,
                    quality=quality,
                    name=name,
                    raw_ocr=raw,
                    click_xy=GRIGRI_OPTION_XYS[idx],
                    refresh_xy=GRIGRI_REFRESH_XYS[idx],
                    refresh_left=ref_left,
                )
            )
        return options

    def _resolve_grigri_text(self, raw: str, quality: Optional[str]) -> str:
        norm_raw = (
            str(raw or "")
            .replace("未印", "朱印")
            .replace("纹草", "纹章")
            .replace("纹章试", "纹章·贰")
            .replace("朱印试", "朱印·贰")
        )
        clean = re.sub(r"[\s·•・．.。:：,，_\-]+", "", norm_raw)
        if not clean:
            return ""
        # Check exact/fuzzy against known grigris + icon names
        pool = set(GRIGRI_BASE_VALUE.keys()) | set(self.grigri_icons.keys())
        best_name, best_sc = "", 0.0
        for cand in pool:
            if quality and cand in self.grigri_icons and self.grigri_icons[cand][0] not in ("", quality):
                continue
            cnorm = re.sub(r"[\s·•・．.。:：,，_\-]+", "", cand)
            if clean == cnorm:
                return cand
            sc = SequenceMatcher(None, clean, cnorm).ratio()
            if sc > best_sc:
                best_sc = sc
                best_name = cand
        if best_sc >= 0.72:
            return best_name
        # Preserve S4 / new bond emblem text directly
        if "纹章" in clean or "朱印" in clean or "御祝" in clean or len(clean) >= 3:
            return norm_raw.strip()
        return ""

    def _match_grigri_icon(self, rgb: np.ndarray, idx: int, quality: Optional[str]) -> str:
        roi = GRIGRI_ICON_ROIS[idx]
        best_name, best_sc = "", 0.0
        for name, (q, tmpl) in self.grigri_icons.items():
            if quality and q and q != quality:
                continue
            hit = _match_in_roi(rgb, tmpl, roi, 0.72)
            if hit is not None and hit[0] > best_sc:
                best_sc = hit[0]
                best_name = name
        return best_name

    # --- Discover 3-choice popup scanning (NO MORE RANDOM CHOICE!) -----------

    def scan_discover_options(self, rgb: np.ndarray) -> list[DiscoverOption]:
        """OCR & template-match the 3 discover options above I_SELECT_SOUL_1/2/3."""
        opts: list[DiscoverOption] = []
        for idx in (1, 2, 3):
            roi = DISCOVER_CONTENT_ROIS[idx]
            boxes = self.ocr_boxes(rgb, roi, min_score=0.55)
            joined = "".join(t for t, _, _ in boxes)
            kind, name, disp = "unknown", "", joined

            # 1. Check emblem text
            if "纹章" in joined or "朱印" in joined:
                for t, _, _ in boxes:
                    if "纹章" in t or "朱印" in t:
                        kind, name, disp = "emblem", t, t
                        break
            # 2. Check soul text
            if kind == "unknown":
                soul = resolve_soul_name(joined)
                if soul is not None:
                    kind, name, disp = "soul", soul.romaji, soul.name
            # 3. Check soul template in content box
            if kind == "unknown":
                best_s, best_sc = None, 0.0
                for rom, tmpl in self.hand_souls.items():
                    hit = _match_in_roi(rgb, tmpl, roi, 0.65)
                    if hit is not None and hit[0] > best_sc:
                        best_sc = hit[0]
                        best_s = rom
                if best_s is not None:
                    kind, name, disp = "soul", best_s, SOUL_BY_ROMAJI[best_s].name
            # 4. Check shikigami OCR
            if kind == "unknown" and joined:
                u = resolve_unit_name(joined)
                if u is not None:
                    kind, name, disp = "shikigami", u.romaji, u.name

            opts.append(
                DiscoverOption(
                    index=idx,
                    kind=kind,
                    name=name,
                    display=disp or f"option_{idx}",
                    click_xy=DISCOVER_SELECT_XYS[idx],
                )
            )
        return opts

    # --- Hyakki Draft ('鬼' round) -------------------------------------------

    def scan_hyakki(self, rgb: np.ndarray) -> tuple[bool, list[dict]]:
        """Return (is_our_turn, loot_cards) during Hyakki draft round.

        Strictly detects OUR OWN avatar row (unique gold name highlight, with sidebar OCR
        fallback for player name) and checks the padlock icon directly on our own avatar row:
          - While our avatar's padlock is visible -> our_turn = False (WAIT, never spam beans!).
          - The exact moment our avatar's padlock disappears -> our_turn = True immediately!
        """
        turn_boxes = self.ocr_boxes(rgb, (420, 180, 440, 180), min_score=0.70)
        prompt = any(k in t for t, _, _ in turn_boxes for k in ("轮到你", "撒豆", "选择奖励"))

        rows = [54 + 85 * i for i in range(8)]
        # 1. Identify OUR OWN row: OCR player name ('tomoe'/'小号') first (100% immune to pink/gold background
        #    effects), then unique gold-name pixel highlight as fast fallback!
        own_i: Optional[int] = None
        for text, _sc, (_x0, y0, _x1, y1) in self.ocr_boxes(rgb, (1080, 20, 150, 695), min_score=0.55):
            low = text.lower()
            if "tomoe" in low or "小号" in text:
                cy_name = (y0 + y1) // 2
                own_i = min(range(8), key=lambda idx: abs(rows[idx] - cy_name))
                break
        if own_i is None:
            rgb16 = rgb.astype(np.int16)
            r, g, b = rgb16[:, :, 0], rgb16[:, :, 1], rgb16[:, :, 2]
            gold = (r > 170) & (g > 150) & (65 < b) & (b < 155) & (r - b > 65) & (r - g < 45)
            scores = [int(gold[max(0, y - 12) : min(720, y + 12), 1108:1220].sum()) for y in rows]
            ranked_rows = sorted(range(8), key=lambda idx: scores[idx], reverse=True)
            best_i, second_i = ranked_rows[0], ranked_rows[1]
            if scores[best_i] >= 20 and (scores[second_i] < 12 or scores[best_i] >= scores[second_i] * 2 + 12):
                own_i = best_i

        # Calibrated across live Hyakki frames (53e7ae_hyakki_r6 & 95c299_hyakki_r6):
        #   Locked rows score 0.844..0.932 at x=1163..1171; unlocked rows score 0.369..0.620 -> threshold 0.72!
        own_locked = False
        if own_i is not None and self._hyakki_lock_gray is not None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            y = rows[own_i]
            crop = gray[max(0, y + 6) : min(720, y + 66), 1152:1218]
            if crop.shape[0] >= self._hyakki_lock_gray.shape[0] and crop.shape[1] >= self._hyakki_lock_gray.shape[1]:
                _, lsc, _, _ = cv2.minMaxLoc(
                    cv2.matchTemplate(crop, self._hyakki_lock_gray, cv2.TM_CCOEFF_NORMED)
                )
                own_locked = float(lsc) >= 0.72

        # When our avatar row is identified:
        #   - Padlock visible  -> NEVER throw (strictly wait for unlock!).
        #   - Padlock GONE     -> Throw IMMEDIATELY (even after the 1.5s "轮到你" banner fades!).
        # When our row cannot be located -> fall back ONLY to explicit center prompt.
        if own_i is not None:
            our_turn = not own_locked
        else:
            our_turn = prompt
        loot: list[dict] = []
        if our_turn:
            for text, score, (x0, y0, x1, y1) in self.ocr_boxes(rgb, (15, 105, 1055, 310), 0.70):
                clean = text.strip("()（）[]【】")
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                if not (45 <= cx <= 1020 and 130 <= cy <= 400):
                    continue
                if "纹章" in clean:
                    loot.append({"kind": "emblem", "name": clean, "display": clean, "xy": (cx, min(600, cy + 125))})
                else:
                    soul = resolve_soul_name(clean)
                    if soul is not None:
                        loot.append({"kind": "soul", "name": soul.romaji, "display": soul.name, "xy": (cx, min(600, cy + 125))})
                    else:
                        u = resolve_unit_name(clean)
                        if u is not None:
                            loot.append({"kind": "shikigami", "name": u.romaji, "display": u.name, "xy": (cx, min(600, cy + 125))})
        return our_turn, loot

    # --- Realm Vote (开局幻境) -----------------------------------------------

    KNOWN_REALMS = (
        "孔雀国",
        "常世之国",
        "梦山",
        "香行域",
        "铃鹿山",
        "善见域",
        "善见城",
        "永生之海",
        "月之海",
        "真言塔",
        "净佛刹",
        "错季森",
        "熏香域",
        "稻荷狐乡",
        "冥界",
        "平安京",
    )

    def scan_realm_vote(self, rgb: np.ndarray) -> Optional[dict[str, tuple[int, int]]]:
        boxes = self.ocr_boxes(rgb, (80, 10, 1120, 620), min_score=0.65)
        joined = "".join(t for t, _, _ in boxes)
        if "幻境" not in joined and "投票" not in joined:
            return None
        opts: dict[str, tuple[int, int]] = {}
        for t, _, (x0, y0, x1, y1) in boxes:
            for realm in self.KNOWN_REALMS:
                if realm in t:
                    opts[realm] = ((x0 + x1) // 2, (y0 + y1) // 2 + 60)
        return opts if opts else None

    def detect_confirmed_realm(self, rgb: np.ndarray) -> Optional[str]:
        boxes = self.ocr_boxes(rgb, (100, 0, 1080, 110), min_score=0.70)
        for t, _, _ in boxes:
            for realm in self.KNOWN_REALMS:
                if realm in t:
                    return realm
        return None

    def is_leave_confirm_open(self, rgb: np.ndarray) -> bool:
        """Detect accidental '是否确定离开游戏?' dialog in <1ms (tan scroll + red/yellow buttons check first)."""
        # Fast 0.2ms color pre-filter: tan scroll center (500..780, 260..310) is bright parchment (>200, >190, >155)
        patch = rgb[260:305, 500:780]
        if float(patch[:, :, 0].mean()) < 185.0 or float(patch[:, :, 1].mean()) < 175.0:
            return False
        boxes = self.ocr_boxes(rgb, (410, 260, 460, 110), min_score=0.65)
        return any("离开游戏" in t or "退出对局" in t for t, _, _ in boxes)

    def is_reconnect_confirm_open(self, rgb: np.ndarray) -> bool:
        """Detect lobby reconnect modal '是否回到百鬼棋局中?' in <1ms (tan scroll color pre-filter first)."""
        patch = rgb[260:320, 460:820]
        if float(patch[:, :, 0].mean()) < 185.0 or float(patch[:, :, 1].mean()) < 175.0:
            return False
        boxes = self.ocr_boxes(rgb, (410, 240, 460, 140), min_score=0.60)
        joined = "".join(t for t, _, _ in boxes)
        return ("回到百鬼" in joined) or ("回到" in joined and "棋局" in joined)

    # --- Master observation snapshot -----------------------------------------

    def observe(
        self,
        rgb: np.ndarray,
        *,
        read_hp: bool = False,
        read_board: bool = False,
        read_bonds: bool = True,
        read_econ: bool = True,
    ) -> ChessObservation:
        obs = ChessObservation()
        obs.specifics_open = self.is_specifics_open(rgb)
        obs.use_soul_visible = self.appear_ui(rgb, "c_use_soul", (995, 135, 195, 65), 0.75) is not None
        obs.discover_visible = len(self.discover_choices_visible(rgb)) >= 2
        obs.grigri_visible = self.is_grigri_visible(rgb)

        if self.is_game_over(rgb):
            obs.screen = "game_over"
            obs.game_over_rank = self.read_game_over_rank(rgb)
            return obs
        if self.is_result_rank(rgb):
            obs.screen = "result_rank"
            obs.game_over_rank = self.read_game_over_rank(rgb)
            return obs
        if self.is_lobby(rgb):
            obs.screen = "lobby"
            return obs
        if self.is_matchmaking(rgb):
            obs.screen = "matchmaking"
            return obs

        if obs.grigri_visible:
            obs.screen = "grigri"
            obs.round_no, obs.mode, obs.remaining_s = self.read_round_mode_time(rgb)
            return obs
        if obs.discover_visible:
            obs.screen = "discover"
            obs.round_no, obs.mode, obs.remaining_s = self.read_round_mode_time(rgb)
            return obs

        in_game = self.is_in_game(rgb)
        if not in_game:
            # Check realm vote BEFORE courtyard templates so Realm Vote never false-positives!
            if self.scan_realm_vote(rgb) is not None:
                obs.screen = "realm_vote"
                return obs
            rno, mode, rem = self.read_round_mode_time(rgb)
            if mode == "鬼" and rno is not None:
                obs.screen = "hyakki"
                obs.round_no, obs.mode, obs.remaining_s = rno, mode, rem
                return obs
            if (
                self.appear_ui(rgb, "page_check_town", (940, 80, 260, 260), 0.80) is not None
                or self.appear_ui(rgb, "page_check_entertainment", (0, 0, 1280, 720), 0.80) is not None
                or self.appear_ui(rgb, "page_check_main", (1120, 560, 160, 160), 0.80) is not None
            ):
                obs.screen = "courtyard"
                return obs
            return obs

        obs.round_no, obs.mode, obs.remaining_s = self.read_round_mode_time(rgb)
        if obs.mode == "鬼":
            # Fast-path Hyakki ('鬼') frames: skip slow gold/level/HP/bond OCR so we catch R6/12/18/24/30 turns instantly!
            obs.screen = "hyakki"
            return obs
        obs.screen = "in_game"
        obs.shop_open = self.is_shop_open(rgb)
        if read_econ:
            obs.gold = self.read_gold(rgb)
            obs.level = self.read_level(rgb)
            obs.exp_cur, obs.exp_max = self.read_exp(rgb)
            if obs.shop_open:
                obs.free_refresh = self.read_free_refresh(rgb)
        if read_hp and not obs.shop_open:
            obs.own_hp, obs.alive_players, obs.own_rank_live = self.read_sidebar_hp(rgb)
            obs.streak = self.read_streak(rgb)
        if read_board and not obs.shop_open and obs.mode == "备":
            obs.board_stars = self.read_board_stars(rgb)
            if read_bonds:
                obs.left_bonds = self.read_left_bonds(rgb)
        return obs
