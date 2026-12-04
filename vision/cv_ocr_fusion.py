"""OpenCV + Integrated OCR Joint Recognition Engine for Tomoe AI.

Combines fast OpenCV visual analysis (template matching with in-memory cache,
brightness/occlusion ratio checks, HSV saturation disabled-button detection,
modal-overlay & red-dot heuristics, frame-diff motion checks) WITH Tomoe AI's
local ONNX OCR engine (``vision.ocr_engine``) to deliver cross-verified page,
dialog, and clickable element recognition — completely independent of OAS 22268.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .ocr_engine import TomoeOcrEngine, get_ocr_engine

WORKSPACE = Path(__file__).resolve().parents[1]
PLAY_ASSETS_DIR = WORKSPACE / "standalone" / "assets" / "play"
PLAY_MANIFEST_PATH = PLAY_ASSETS_DIR / "manifest.json"


# Default OpenCV page anchors (aligned with server.bot_permissions + play manifest)
DEFAULT_CV_ANCHORS: tuple[tuple[str, str], ...] = (
    ("I_CHECK_MAIN", "page_main"),
    ("I_MAIN_GOTO_EXPLORATION", "page_main"),
    ("I_CHECK_EXPLORATION", "page_exploration"),
    ("I_EXPLORATION_GOTO_SOUL_ZONE", "page_exploration"),
    ("I_EXPLORATION_GOTO_AWAKE_ZONE", "page_exploration"),
    ("I_FALLEN_SUN_FIRE", "page_soul_zones"),
    ("I_EVOZONE_FIRE", "page_awake_zones"),
    ("I_OROCHI_FIRE", "page_orochi"),
    ("I_PREPARE_HIGHLIGHT", "page_battle_prepare"),
    ("I_PREPARE_DARK", "page_battle_prepare"),
    ("I_BATTLE_INFO", "page_battle"),
    ("I_WIN", "page_battle_result"),
    ("I_FALSE", "page_battle_result"),
    ("I_REWARD", "page_reward"),
    ("I_CHECK_GUILD", "page_guild"),
    ("I_CHECK_DAILY", "page_daily"),
    ("I_ENTER_COURTYARD_AFFAIRS", "page_main"),
    ("I_ONE_COMPLETE", "page_courtyard_affairs"),
)

DEFAULT_SAFE_BUTTONS: tuple[str, ...] = (
    "I_G_ACCEPT",
    "I_UI_BACK_YELLOW",
    "I_UI_BACK_BLUE",
    "I_UI_BACK_RED",
    "I_UI_BACK_CIRCLE",
    "I_BACK_BROWN",
    "I_BACK_DAILY",
    "I_UI_CONFIRM",
    "I_UI_CANCEL",
    "I_WIN",
    "I_REWARD",
    "I_PREPARE_HIGHLIGHT",
)

# OCR text cues mapped to page/dialog identities for OpenCV + OCR cross-verification
_OCR_MODAL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dialog_wanted_invite", ("协助悬赏封印", "协助悬赏")),
    ("dialog_exit_battle", ("确认退出战斗吗", "退出战斗")),
    ("dialog_exit_team", ("确认退出组队面板吗", "退出组队")),
    ("dialog_foster_confirm", ("确认寄养", "所选式神")),
    ("dialog_public_hosting", ("公开寄养", "是否公开")),
    ("dialog_network_error", ("网络异常", "重新连接", "连接失败")),
)

_OCR_PAGE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("page_battle_result", ("点击屏幕继续", "点击屏暮继续", "点击继续", "屏幕继续")),
    ("page_battle_prepare", ("点击式神区域进行配置", "自动开始")),
    ("page_wanted_quests", ("悬赏封印",)),
    ("page_growth", ("式神育成",)),
    ("page_kekkai", ("结界卡", "结界防守", "我的寄养", "好友寄养", "的结界", "体力食盒", "经验酒壶")),
    ("page_courtyard_affairs", ("庭院事务", "一键完成", "帮大人把这些任务都")),
    ("page_guild", ("阴阳寮", "寮资金", "集体任务", "摸鱼行动")),
    ("page_area_boss", ("地域鬼王",)),
    ("page_realm_raid", ("结界突破", "个人突破", "阴阳寮突破")),
    ("page_exploration", ("探索", "第二十八章", "第二十七章", "困难", "普通")),
)

_CLICKABLE_OCR_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("接受", "ocr_accept"),
    ("取消", "ocr_cancel"),
    ("确定", "ocr_confirm"),
    ("准备", "ocr_prepare"),
    ("挑战", "ocr_fire"),
    ("领取", "ocr_claim"),
    ("前往", "ocr_goto"),
    ("一键完成", "ocr_one_complete"),
    ("进入结界", "ocr_enter_realm"),
    ("式神育成", "ocr_shiki_growth"),
    ("点击屏幕继续", "ocr_continue"),
    ("探索", "ocr_explore"),
)

_CHAPTER_RE = re.compile(r"第[一二三四五六七八九十百零两0-9]+[章常喜音]?")


class TemplateBank:
    """In-memory OpenCV template cache with mtime invalidation."""

    def __init__(self, manifest_path: Path = PLAY_MANIFEST_PATH) -> None:
        self.manifest_path = manifest_path
        self._lock = threading.Lock()
        self._manifest_mtime: Optional[float] = None
        self._manifest: dict[str, Any] = {"assets": {}}
        self._templates: dict[str, tuple[float, np.ndarray, float]] = {}

    def get_manifest(self) -> dict[str, Any]:
        with self._lock:
            if not self.manifest_path.is_file():
                return {"assets": {}}
            mtime = self.manifest_path.stat().st_mtime
            if self._manifest_mtime != mtime:
                self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self._manifest_mtime = mtime
            return self._manifest

    def load_template(self, path: Path) -> tuple[np.ndarray, float]:
        key = str(path.resolve())
        mtime = path.stat().st_mtime
        with self._lock:
            cached = self._templates.get(key)
            if cached is not None and cached[0] == mtime:
                return cached[1], cached[2]
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        tpl = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if tpl is None:
            raise RuntimeError(f"failed to decode OpenCV template: {path}")
        mean_luma = float(tpl.mean())
        with self._lock:
            self._templates[key] = (mtime, tpl, mean_luma)
        return tpl, mean_luma

    def resolve_spec(self, asset_id: str) -> tuple[Optional[Path], Optional[dict[str, Any]]]:
        man = self.get_manifest()
        spec = (man.get("assets") or {}).get(asset_id)
        if isinstance(spec, dict) and spec.get("file"):
            p = PLAY_ASSETS_DIR / spec["file"]
            if p.is_file():
                return p, spec
        for base in (PLAY_ASSETS_DIR, PLAY_ASSETS_DIR.parent):
            for name in (asset_id, f"{asset_id}.png"):
                cand = base / name
                if cand.is_file():
                    return cand, None
        return None, None


_GLOBAL_BANK = TemplateBank()


def match_template_cv(
    image_bgr: np.ndarray,
    template_path: Path,
    *,
    threshold: float = 0.72,
    roi_back: Optional[list[int] | tuple[int, int, int, int]] = None,
    verify_edges: bool = False,
    bank: TemplateBank = _GLOBAL_BANK,
) -> dict[str, Any]:
    """Enhanced OpenCV template matching with brightness/occlusion & HSV saturation checks."""
    tpl, tpl_luma = bank.load_template(template_path)
    th, tw = tpl.shape[:2]
    src = image_bgr
    ox = oy = 0
    if roi_back and len(roi_back) == 4:
        x, y, w, h = [int(v) for v in roi_back]
        ih, iw = image_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + w), min(ih, y + h)
        src = image_bgr[y1:y2, x1:x2]
        ox, oy = x1, y1

    sh, sw = src.shape[:2]
    if th > sh or tw > sw or sh < 1 or sw < 1:
        return {
            "ok": False,
            "score": 0.0,
            "xy": None,
            "center": None,
            "threshold": float(threshold),
            "template": str(template_path),
        }

    res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    score = float(max_val) if math.isfinite(float(max_val)) else 0.0
    ax = int(max_loc[0] + ox)
    ay = int(max_loc[1] + oy)
    center = [ax + tw // 2, ay + th // 2]

    patch = image_bgr[ay : ay + th, ax : ax + tw]
    patch_luma = float(patch.mean()) if patch.size else 0.0
    brightness_ratio = patch_luma / max(1.0, tpl_luma)
    dimmed = not (0.65 <= brightness_ratio <= 1.45)

    hsv_sat = 0.0
    if patch.size:
        try:
            hsv_sat = float(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        except Exception:
            hsv_sat = 0.0
    greyed_out = hsv_sat < 55.0

    edge_score = None
    if verify_edges and patch.size and patch.shape == tpl.shape:
        g_p = cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 50, 150)
        g_t = cv2.Canny(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), 50, 150)
        if g_t.std() > 1.0 and g_p.std() > 1.0:
            edge_score = float(cv2.matchTemplate(g_p, g_t, cv2.TM_CCOEFF_NORMED)[0, 0])

    ok = bool(score >= float(threshold))
    return {
        "ok": ok,
        "score": round(score, 5),
        "xy": [ax, ay],
        "center": center,
        "size": [int(tw), int(th)],
        "threshold": float(threshold),
        "brightness_ratio": round(brightness_ratio, 4),
        "dimmed": dimmed,
        "hsv_saturation": round(hsv_sat, 2),
        "greyed_out": greyed_out,
        "edge_score": round(edge_score, 4) if edge_score is not None else None,
        "template": str(template_path),
    }


def match_asset_cv(
    image_bgr: np.ndarray,
    asset_id: str,
    *,
    threshold: Optional[float] = None,
    verify_edges: bool = False,
    allow_full_fallback: bool = True,
    bank: TemplateBank = _GLOBAL_BANK,
) -> dict[str, Any]:
    """Match a named asset from standalone/assets/play using cached OpenCV matching."""
    # Reuse standalone/match.py special guards for multi-variant / soul-stack assets
    if asset_id in ("I_WQ_SEAL", "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON"):
        try:
            from standalone.match import match_asset as _legacy_match
            return _legacy_match(image_bgr, asset_id, threshold=threshold)
        except Exception:
            pass

    tpl_path, spec = bank.resolve_spec(asset_id)
    if tpl_path is None:
        return {"ok": False, "score": 0.0, "xy": None, "center": None, "error": f"template_not_found:{asset_id}"}

    thr = float(threshold if threshold is not None else ((spec or {}).get("threshold") or 0.70))
    if asset_id.startswith("I_CHECK_") and threshold is None:
        thr = min(thr, 0.70)
    if asset_id == "I_CHECK_MAIN" and threshold is None:
        thr = max(thr, 0.80)

    roi_back = (spec or {}).get("roi_back")
    hit = match_template_cv(
        image_bgr, tpl_path, threshold=thr, roi_back=roi_back, verify_edges=verify_edges, bank=bank
    )
    if hit.get("ok"):
        return hit

    # Keep safety ROI-only constraints from standalone/match.py
    roi_only = (
        not allow_full_fallback
        or asset_id.startswith("I_CHECK_")
        or asset_id == "I_RS_RECORDS_SHIKI"
        or asset_id in ("I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2")
        or (asset_id.startswith("I_AREA_") and ("FINISHED" in asset_id or "FAILURE" in asset_id))
    )
    if roi_only or not roi_back:
        hit["roi_fallback"] = False
        return hit

    full = match_template_cv(
        image_bgr, tpl_path, threshold=thr, roi_back=None, verify_edges=verify_edges, bank=bank
    )
    full["roi_fallback"] = True
    if float(full.get("score") or 0.0) >= float(hit.get("score") or 0.0):
        return full
    hit["roi_fallback"] = False
    return hit


def analyze_frame_cv(image_bgr: np.ndarray, *, detect_red_dots: bool = True) -> dict[str, Any]:
    """Fast OpenCV visual diagnostics: brightness, blur, edges, modal overlay, red dots."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    luma_mean = float(gray.mean())
    luma_std = float(gray.std())
    sat_mean = float(hsv[:, :, 1].mean())
    lap_var = float(cv2.Laplacian(gray[::2, ::2], cv2.CV_64F).var())
    edges = cv2.Canny(gray[::2, ::2], 60, 160)
    edge_density = float((edges > 0).mean())

    # Modal dialog heuristic: dimmed screen border + significantly brighter central panel
    margin_y, margin_x = max(1, h // 6), max(1, w // 6)
    center_box = gray[margin_y : h - margin_y, margin_x : w - margin_x]
    border_mask = np.ones_like(gray, dtype=bool)
    border_mask[margin_y : h - margin_y, margin_x : w - margin_x] = False
    border_luma = float(gray[border_mask].mean()) if border_mask.any() else luma_mean
    center_luma = float(center_box.mean()) if center_box.size else luma_mean
    modal_overlay_hint = bool(border_luma < 65.0 and (center_luma - border_luma) >= 22.0)

    is_dark_or_loading = bool(luma_mean < 15.0 or (luma_std < 3.5 and sat_mean < 10.0))

    red_dots: list[dict[str, Any]] = []
    if detect_red_dots and not is_dark_or_loading:
        m1 = cv2.inRange(hsv, np.array([0, 150, 130]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 150, 130]), np.array([180, 255, 255]))
        rmask = cv2.bitwise_or(m1, m2)
        rmask = cv2.morphologyEx(rmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(rmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = float(cv2.contourArea(c))
            if not (45.0 <= area <= 2600.0):
                continue
            peri = float(cv2.arcLength(c, True))
            if peri <= 1e-6:
                continue
            circ = 4.0 * math.pi * area / (peri * peri)
            if circ < 0.45:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            red_dots.append({
                "center": [int(x + bw // 2), int(y + bh // 2)],
                "rect": [int(x), int(y), int(bw), int(bh)],
                "area": round(area, 1),
                "circularity": round(circ, 3),
            })
        red_dots.sort(key=lambda d: d["area"], reverse=True)
        red_dots = red_dots[:12]

    return {
        "shape": [int(h), int(w), int(image_bgr.shape[2]) if image_bgr.ndim == 3 else 1],
        "luma_mean": round(luma_mean, 2),
        "luma_std": round(luma_std, 2),
        "sat_mean": round(sat_mean, 2),
        "sharpness_laplacian": round(lap_var, 2),
        "edge_density": round(edge_density, 4),
        "border_luma": round(border_luma, 2),
        "center_luma": round(center_luma, 2),
        "modal_overlay_hint": modal_overlay_hint,
        "is_dark_or_loading": is_dark_or_loading,
        "red_dots": red_dots,
    }


def compute_frame_diff_cv(img_before: np.ndarray, img_after: np.ndarray, *, pixel_thresh: int = 20) -> dict[str, Any]:
    """Fast OpenCV frame diff to verify whether a tap/action took effect."""
    if img_before is None or img_after is None or img_before.shape != img_after.shape:
        return {"ok": False, "changed": None, "changed_ratio": None, "mean_abs_diff": None}
    diff = cv2.absdiff(img_before, img_after)
    max_ch = diff.max(axis=2) if diff.ndim == 3 else diff
    changed_ratio = float((max_ch > pixel_thresh).mean())
    mean_diff = float(diff.mean())
    return {
        "ok": True,
        "changed": bool(changed_ratio >= 0.002),
        "changed_ratio": round(changed_ratio, 5),
        "mean_abs_diff": round(mean_diff, 3),
    }


def _classify_ocr_items(ocr_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive modal, page, completion, and clickable cues from OCR boxes."""
    joined = " | ".join(str(it.get("ocr_text") or "") for it in ocr_items if it.get("ocr_text"))
    modal_hit = None
    modal_keyword = None
    for modal_name, needles in _OCR_MODAL_RULES:
        for kw in needles:
            if kw in joined:
                modal_hit = modal_name
                modal_keyword = kw
                break
        if modal_hit:
            break

    page_hit = None
    page_keyword = None
    for pg_name, needles in _OCR_PAGE_RULES:
        for kw in needles:
            if kw in joined:
                page_hit = pg_name
                page_keyword = kw
                break
        if page_hit:
            break

    if page_hit is None and _CHAPTER_RE.search(joined):
        page_hit = "page_chapter_select"
        page_keyword = _CHAPTER_RE.search(joined).group(0)

    completion_signals: list[dict[str, Any]] = []
    try:
        from standalone.local_ocr import (
            classify_completion_text,
            classify_daily_chain_text,
            classify_ku_foster_text,
            classify_wq_panel_text,
        )
        for it in ocr_items:
            txt = str(it.get("ocr_text") or "").strip()
            if not txt:
                continue
            c1 = classify_completion_text(txt)
            if c1.get("reason"):
                completion_signals.append({"kind": "completion", "reason": c1["reason"], "text": txt})
            c2 = classify_daily_chain_text(txt)
            if c2.get("reason"):
                completion_signals.append({"kind": "daily", "reason": c2["reason"], "text": txt})
            c3 = classify_ku_foster_text(txt)
            if c3.get("reason"):
                completion_signals.append({"kind": "kekkai", "reason": c3["reason"], "text": txt, "timer": c3.get("timer")})
            c4 = classify_wq_panel_text(txt)
            if c4.get("reason"):
                completion_signals.append({"kind": "wanted", "reason": c4["reason"], "text": txt})
    except Exception:
        pass

    clickable_ocr: list[dict[str, Any]] = []
    for it in ocr_items:
        txt = str(it.get("ocr_text") or "").strip()
        if not txt:
            continue
        matched_tag = None
        for kw, tag in _CLICKABLE_OCR_KEYWORDS:
            if kw in txt:
                matched_tag = tag
                break
        if matched_tag is None and _CHAPTER_RE.search(txt):
            matched_tag = "ocr_chapter"
        if matched_tag is not None:
            clickable_ocr.append({
                "tag": matched_tag,
                "text": txt,
                "center": it.get("center"),
                "rect": it.get("rect"),
                "score": round(float(it.get("score") or 0.0), 4),
                "source": "ocr",
            })

    return {
        "modal": modal_hit,
        "modal_keyword": modal_keyword,
        "page": page_hit,
        "page_keyword": page_keyword,
        "completion_signals": completion_signals[:12],
        "clickable_elements": clickable_ocr[:16],
        "joined_text": joined[:600],
    }


def recognize_screen(
    image_bgr: np.ndarray,
    *,
    anchors: tuple[tuple[str, str], ...] = DEFAULT_CV_ANCHORS,
    safe_buttons: tuple[str, ...] = DEFAULT_SAFE_BUTTONS,
    run_ocr: bool = True,
    ocr_roi: Optional[list[int] | tuple[int, int, int, int]] = None,
    ocr_drop_score: float = 0.5,
    matcher: Optional[Callable[[np.ndarray, str], dict[str, Any]]] = None,
    ocr_engine: Optional[TomoeOcrEngine] = None,
) -> dict[str, Any]:
    """Unified OpenCV + OCR joint recognition on a single BGR screenshot."""
    t0 = time.perf_counter()
    match_fn = matcher or (lambda im, aid: match_asset_cv(im, aid, allow_full_fallback=False))

    # 1. Fast OpenCV scene diagnostics
    cv_diag = analyze_frame_cv(image_bgr)

    # 2. OpenCV template anchors
    matched_anchors: list[dict[str, Any]] = []
    cv_page = "unknown"
    cv_conf = 0.0
    for asset_id, pg in anchors:
        try:
            hit = match_fn(image_bgr, asset_id)
        except Exception:
            continue
        if hit and hit.get("ok"):
            sc = round(float(hit.get("score") or 0.0), 4)
            entry = {
                "asset": asset_id,
                "page": pg,
                "score": sc,
                "center": hit.get("center"),
                "dimmed": bool(hit.get("dimmed", False)),
                "greyed_out": bool(hit.get("greyed_out", False)),
            }
            matched_anchors.append(entry)
            # Prefer non-dimmed primary anchor
            if cv_page == "unknown" or (cv_conf < sc and not entry["dimmed"]):
                if cv_page == "unknown":
                    cv_page = pg
                    cv_conf = sc

    # 3. OpenCV safe recovery buttons (filtered by action_policy)
    try:
        from server import action_policy
        from server.oas_knowledge import EXCLUDED_PORTAL_ASSETS
    except Exception:
        action_policy = None
        EXCLUDED_PORTAL_ASSETS = frozenset()

    visible_safe: list[dict[str, Any]] = []
    for asset_id in safe_buttons:
        if asset_id in EXCLUDED_PORTAL_ASSETS:
            continue
        if action_policy is not None and action_policy.classify(asset_id) == "deny":
            continue
        try:
            hit = match_fn(image_bgr, asset_id)
        except Exception:
            continue
        if hit and hit.get("ok") and hit.get("center"):
            visible_safe.append({
                "label": f"click:{asset_id}",
                "center": [int(hit["center"][0]), int(hit["center"][1])],
                "score": round(float(hit.get("score") or 0.0), 4),
                "dimmed": bool(hit.get("dimmed", False)),
                "greyed_out": bool(hit.get("greyed_out", False)),
                "source": "cv",
            })

    # 4. Integrated local OCR path
    ocr_items: list[dict[str, Any]] = []
    ocr_error: Optional[str] = None
    if run_ocr and not cv_diag["is_dark_or_loading"]:
        try:
            engine = ocr_engine or get_ocr_engine()
            target_img = image_bgr
            ox = oy = 0
            if ocr_roi and len(ocr_roi) == 4:
                x, y, w, h = [int(v) for v in ocr_roi]
                ih, iw = image_bgr.shape[:2]
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(iw, x + w), min(ih, y + h)
                if x2 > x1 and y2 > y1:
                    target_img = image_bgr[y1:y2, x1:x2]
                    ox, oy = x1, y1
            raw_items = engine.detect_and_ocr(
                target_img,
                drop_score=ocr_drop_score,
                input_color="bgr",
                enhance=True,
            )
            for it in raw_items:
                item = dict(it)
                if ox or oy:
                    item["box"] = [[p[0] + ox, p[1] + oy] for p in item["box"]]
                    item["center"] = [item["center"][0] + ox, item["center"][1] + oy]
                    r = item["rect"]
                    item["rect"] = [r[0] + ox, r[1] + oy, r[2], r[3]]
                ocr_items.append(item)
        except Exception as exc:
            ocr_error = f"{type(exc).__name__}: {exc}"

    ocr_signals = _classify_ocr_items(ocr_items)

    # 5. Cross-verify & fuse OpenCV + OCR
    page_guess = cv_page
    confidence = cv_conf
    fusion_mode = "cv_only" if not run_ocr else "cv_primary"

    wanted_invite: dict[str, Any] = {"present": False}
    try:
        from standalone.wanted_invite import detect_wanted_invite
        wanted_invite = detect_wanted_invite(image_bgr, input_color="bgr")
    except Exception:
        wanted_invite = {"present": False}

    if wanted_invite.get("present"):
        page_guess = "dialog_wanted_invite"
        confidence = 0.98
        fusion_mode = "cv+ocr_modal" if ocr_signals["modal"] == "dialog_wanted_invite" else "wanted_invite_cv"
        if not any(b.get("label") == "click:I_G_ACCEPT" for b in visible_safe) and wanted_invite.get("accept_xy"):
            visible_safe.insert(0, {
                "label": "click:I_G_ACCEPT",
                "center": [int(wanted_invite["accept_xy"][0]), int(wanted_invite["accept_xy"][1])],
                "score": round(float((wanted_invite.get("scores") or {}).get("accept") or 0.95), 4),
                "dimmed": False,
                "greyed_out": False,
                "source": "wanted_invite_cv",
            })
    elif ocr_signals["modal"]:
        # Foreground modal dialog preempts dimmed background OpenCV anchors
        page_guess = ocr_signals["modal"]
        confidence = 0.96 if cv_diag["modal_overlay_hint"] else 0.92
        fusion_mode = "cv+ocr_modal" if cv_diag["modal_overlay_hint"] else "ocr_modal_override"
    elif cv_page != "unknown" and ocr_signals["page"] == cv_page:
        page_guess = cv_page
        confidence = min(0.99, round(max(cv_conf, 0.85) + 0.08, 4))
        fusion_mode = "cv+ocr_agree"
    elif cv_page != "unknown":
        page_guess = cv_page
        confidence = round(cv_conf, 4)
        fusion_mode = "cv_primary_ocr_enriched" if ocr_items else "cv_primary"
    elif ocr_signals["page"]:
        page_guess = ocr_signals["page"]
        confidence = 0.86
        fusion_mode = "ocr_rescue"
    elif cv_diag["is_dark_or_loading"]:
        page_guess = "page_loading_or_transition"
        confidence = 0.80
        fusion_mode = "cv_loading"
    else:
        fusion_mode = "unknown"

    active_engine = ocr_engine or get_ocr_engine()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "page_guess": page_guess,
        "confidence": round(float(confidence), 4),
        "fusion_mode": fusion_mode,
        "ocr_backend": getattr(active_engine, "engine_name", "tomoe-local-ppocrv6-onnx-cv"),
        "ocr_version": getattr(active_engine, "ocr_version", "PP-OCRv6_medium"),
        "opencv_version": cv2.__version__,
        "uses_oas_22268": False,
        "matched_anchors": matched_anchors,
        "visible_safe_buttons": visible_safe,
        "ocr_items": ocr_items,
        "ocr_text_summary": ocr_signals["joined_text"],
        "ocr_signals": {
            "modal": ocr_signals["modal"],
            "modal_keyword": ocr_signals["modal_keyword"],
            "page": ocr_signals["page"],
            "page_keyword": ocr_signals["page_keyword"],
            "completion_signals": ocr_signals["completion_signals"],
        },
        "ocr_clickable_elements": ocr_signals["clickable_elements"],
        "cv_diagnostics": cv_diag,
        "wanted_invite": wanted_invite,
        "ocr_error": ocr_error,
        "elapsed_ms": elapsed_ms,
    }
