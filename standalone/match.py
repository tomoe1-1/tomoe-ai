"""Local template match against standalone/assets (no OAS RuleImage)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PLAY_DIR = ROOT / "assets" / "play"
LEGACY_DIR = ROOT / "assets"


def load_play_manifest() -> dict:
    p = PLAY_DIR / "manifest.json"
    if not p.is_file():
        return {"assets": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_template(name_or_file: str) -> Path:
    """Resolve I_CHECK_MAIN / GameUi_page_check_main.png / bare filename."""
    man = load_play_manifest()
    assets = man.get("assets") or {}
    if name_or_file in assets:
        return PLAY_DIR / assets[name_or_file]["file"]
    for base in (PLAY_DIR, LEGACY_DIR):
        cand = base / name_or_file
        if cand.is_file():
            return cand
        cand2 = base / f"{name_or_file}.png"
        if cand2.is_file():
            return cand2
    raise FileNotFoundError(f"template not found: {name_or_file}")


def match_template(
    image_bgr: np.ndarray,
    tpl_path: Path,
    *,
    threshold: float = 0.72,
    roi_back: Optional[list] = None,
) -> dict:
    tpl = cv2.imdecode(np.frombuffer(Path(tpl_path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if tpl is None:
        raise RuntimeError(f"bad template {tpl_path}")
    th, tw = tpl.shape[:2]
    img = image_bgr
    ox = oy = 0
    if roi_back and len(roi_back) == 4:
        x, y, w, h = [int(v) for v in roi_back]
        H, W = img.shape[:2]
        x2, y2 = min(W, x + w), min(H, y + h)
        x, y = max(0, x), max(0, y)
        img = image_bgr[y:y2, x:x2]
        ox, oy = x, y
    h, w = img.shape[:2]
    if th > h or tw > w or h < 1 or w < 1:
        return {"ok": False, "score": 0.0, "xy": None, "center": None, "threshold": threshold}
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    abs_xy = [int(max_loc[0] + ox), int(max_loc[1] + oy)]
    center = [abs_xy[0] + tw // 2, abs_xy[1] + th // 2]
    return {
        "ok": bool(max_val >= threshold),
        "score": float(max_val),
        "xy": abs_xy,
        "center": center,
        "size": [int(tw), int(th)],
        "threshold": threshold,
        "template": str(tpl_path),
    }




def _nms_peaks(res, threshold: float, ox: int, oy: int, tw: int, th: int, limit: int = 12):
    """Collect local peaks above threshold with simple NMS."""
    import numpy as np
    locs = np.where(res >= threshold)
    hits = []
    for y, x in zip(*locs):
        hits.append((float(res[y, x]), int(x + ox), int(y + oy), int(x + ox + tw // 2), int(y + oy + th // 2)))
    hits.sort(reverse=True)
    kept = []
    for h in hits:
        if all(abs(h[3] - k[3]) + abs(h[4] - k[4]) > 28 for k in kept):
            kept.append(h)
        if len(kept) >= limit:
            break
    return kept


def _pick_fight_button(image_bgr, tpl_path: Path, thr: float, roi_back):
    """NIGHT12_SOUL_STACK_REJECT -- 御魂 icons stack above shikigami and false-match NORMAL/BOSS.

    Prefer isolated peaks; reject vertically-paired soul stacks. Fall back to best
    non-stacked peak outside the mid character band when possible.
    """
    import numpy as np
    tpl = cv2.imdecode(np.frombuffer(Path(tpl_path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if tpl is None:
        return {"ok": False, "score": 0.0, "xy": None, "center": None, "threshold": thr}
    th, tw = tpl.shape[:2]
    img = image_bgr
    ox = oy = 0
    if roi_back and len(roi_back) == 4:
        x, y, w, h = [int(v) for v in roi_back]
        H, W = img.shape[:2]
        x2, y2 = min(W, x + w), min(H, y + h)
        x, y = max(0, x), max(0, y)
        img = image_bgr[y:y2, x:x2]
        ox, oy = x, y
    h, w = img.shape[:2]
    if th > h or tw > w or h < 1 or w < 1:
        return {"ok": False, "score": 0.0, "xy": None, "center": None, "threshold": thr}
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    peaks = _nms_peaks(res, max(thr, 0.88), ox, oy, tw, th)
    if not peaks:
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        abs_xy = [int(max_loc[0] + ox), int(max_loc[1] + oy)]
        return {
            "ok": bool(max_val >= thr),
            "score": float(max_val),
            "xy": abs_xy,
            "center": [abs_xy[0] + tw // 2, abs_xy[1] + th // 2],
            "size": [int(tw), int(th)],
            "threshold": thr,
            "template": str(tpl_path),
            "night12_soul_reject": False,
        }

    def stacked(p, others):
        return any(abs(p[3] - o[3]) < 55 and 35 < abs(p[4] - o[4]) < 160 for o in others)

    isolated = [p for p in peaks if not stacked(p, [q for q in peaks if q is not p])]
    # Character soul band: mid courtyard + rightmost shikigami head icons (御魂).
    def in_soul_band(p):
        return 220 <= p[4] <= 520 and (380 <= p[3] <= 860 or p[3] >= 1050)
    soul_band = [p for p in isolated if in_soul_band(p)]
    outside = [p for p in isolated if p not in soul_band]
    # Field of 御魂: many peaks / stacked pairs and nothing cleanly outside → no fight button.
    if len(peaks) >= 3 and not outside:
        best = peaks[0]
        return {
            "ok": False,
            "score": float(best[0]),
            "xy": [best[1], best[2]],
            "center": [best[3], best[4]],
            "size": [int(tw), int(th)],
            "threshold": thr,
            "template": str(tpl_path),
            "night12_soul_reject": True,
            "peaks": len(peaks),
            "isolated": len(isolated),
        }
    if not isolated and len(peaks) >= 2:
        best = peaks[0]
        return {
            "ok": False,
            "score": float(best[0]),
            "xy": [best[1], best[2]],
            "center": [best[3], best[4]],
            "size": [int(tw), int(th)],
            "threshold": thr,
            "template": str(tpl_path),
            "night12_soul_reject": True,
            "peaks": len(peaks),
        }
    chosen = (outside or isolated or peaks)[0]
    return {
        "ok": bool(chosen[0] >= thr),
        "score": float(chosen[0]),
        "xy": [chosen[1], chosen[2]],
        "center": [chosen[3], chosen[4]],
        "size": [int(tw), int(th)],
        "threshold": thr,
        "template": str(tpl_path),
        "night12_soul_reject": bool(len(peaks) >= 2 and not outside),
        "peaks": len(peaks),
        "isolated": len(isolated),
    }



# NIGHT22_WQ_SEAL_MULTI -- courtyard seal skins (default tomoe1 plaque + night-cherry)
_WQ_SEAL_VARIANTS = ("I_WQ_SEAL", "I_WQ_SEAL_CHERRY")


def _match_wq_seal_multi(image_bgr: np.ndarray, threshold: Optional[float] = None) -> dict:
    """Try primary + skin variants; return best hit (prefer ok, then score)."""
    man = load_play_manifest()
    assets = man.get("assets") or {}
    best = None
    for aid in _WQ_SEAL_VARIANTS:
        spec = assets.get(aid)
        if spec is None:
            path = PLAY_DIR / f"{aid}.png"
            if not path.is_file():
                continue
            thr = float(threshold if threshold is not None else 0.70)
            roi = [80, 100, 550, 450]
        else:
            path = PLAY_DIR / spec["file"]
            if not path.is_file():
                continue
            thr = float(threshold if threshold is not None else (spec.get("threshold") or 0.70))
            roi = spec.get("roi_back") or [80, 100, 550, 450]
        hit = match_template(image_bgr, path, threshold=thr, roi_back=roi)
        hit["asset_variant"] = aid
        if not hit.get("ok"):
            full = match_template(image_bgr, path, threshold=thr, roi_back=None)
            full["asset_variant"] = aid
            full["roi_fallback"] = True
            if float(full.get("score") or 0) >= float(hit.get("score") or 0):
                hit = full
        if best is None or float(hit.get("score") or 0) > float(best.get("score") or 0):
            best = hit
        if hit.get("ok"):
            # keep searching for higher score among ok? take first ok with best score
            pass
    if best is None:
        return {"ok": False, "score": 0.0, "xy": None, "center": None, "threshold": threshold or 0.70}
    # re-evaluate ok against best's own threshold already applied
    return best


def match_asset(image_bgr: np.ndarray, asset_id: str, threshold: Optional[float] = None) -> dict:
    # NIGHT22_WQ_SEAL_MULTI
    if asset_id == "I_WQ_SEAL":
        return _match_wq_seal_multi(image_bgr, threshold)
    man = load_play_manifest()
    spec = (man.get("assets") or {}).get(asset_id)
    if spec is None:
        path = resolve_template(asset_id)
        return match_template(image_bgr, path, threshold=threshold or 0.70)
    path = PLAY_DIR / spec["file"]
    thr = float(threshold if threshold is not None else (spec.get("threshold") or 0.70))
    # page checks: OAS thresholds (e.g. 0.95) are too strict after skin/UI drift
    if asset_id.startswith("I_CHECK_") and threshold is None:
        thr = min(thr, 0.70)
    # NIGHT12_CHECK_MAIN_FLOOR -- loading splash art false-fires I_CHECK_MAIN@~0.70
    if asset_id == "I_CHECK_MAIN" and threshold is None:
        thr = max(thr, 0.80)
    # NIGHT12_SOUL_STACK_REJECT -- exploration fight buttons vs 御魂 stacks
    if asset_id in ("I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON") and threshold is None:
        picked = _pick_fight_button(image_bgr, path, thr, spec.get("roi_back"))
        return picked
    hit = match_template(image_bgr, path, threshold=thr, roi_back=spec.get("roi_back"))
    if hit.get("ok"):
        return hit
    # NIGHT6_NO_CHECK_FALLBACK -- tiny I_CHECK_* false-match on lanterns
    # (shikigami growth misread as page_exploration). ROI-only for page checks.
    if asset_id.startswith("I_CHECK_"):
        hit["roi_fallback"] = False
        hit["night6_check_no_fallback"] = True
        return hit
    # NIGHT9_NO_RS_FALLBACK -- I_RS_RECORDS_SHIKI full-frame false-fires on
    # exploration map chrome (center ~812,663) -> page_growth misclassify.
    if asset_id == "I_RS_RECORDS_SHIKI":
        hit["roi_fallback"] = False
        hit["night9_rs_no_fallback"] = True
        return hit
    # NIGHT_NOV8K_MAIL_ROI_ONLY -- OAS top-right envelope; never full-frame 式神录 FP
    # I_HARVEST_MAIL / COPY2: roi_back=(1127,0,61,56); COPY mid-band optional also no fullframe
    if asset_id in ("I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"):
        hit["roi_fallback"] = False
        hit["nov8k_mail_roi_only"] = True
        return hit
    # t96u_RYOU: area finished/failure marks are ROI-local; full-frame would stamp every slot.
    if asset_id.startswith("I_AREA_") and ("FINISHED" in asset_id or "FAILURE" in asset_id):
        hit["roi_fallback"] = False
        hit["t96u_area_roi_only"] = True
        return hit
    # full-frame fallback when ROI miss (same template) for non-check assets
    full = match_template(image_bgr, path, threshold=thr, roi_back=None)
    full["roi_fallback"] = True
    if full.get("score", 0) >= hit.get("score", 0):
        return full
    hit["roi_fallback"] = False
    return hit
