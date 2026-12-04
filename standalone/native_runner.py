"""Parallel native play path: screenshot -> match -> tap without OAS Script/ScriptTask.

LiveRunner default path stays OAS-backed (Demon/Hunt fixes intact). This module is
the De-OAS wedge for device ops + local recognition + prefer/stop until full
task migration.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from standalone.device import StandaloneDevice
from standalone.match import match_asset
from standalone import native_prefer as prefer


Sink = Callable[[dict], None]


@dataclass
class NativePlayLoop:
    profile_name: str = "tomoe1"
    device: Optional[StandaloneDevice] = None
    sink: Sink = field(default_factory=lambda: (lambda ev: None))
    read_only: bool = False
    task: str = "Exploration"
    prepare_clicked: bool = False
    # NIGHT14_MAIL_ONCE -- enter mail at most once per Daily short_run
    mail_entered: bool = False
    mail_claimed: bool = False
    mail_done: bool = False
    # NIGHT15_AFFAIRS_BACK_CAP -- stop yellow/red BACK spam after affairs
    affairs_entered: bool = False
    affairs_one_complete: bool = False
    affairs_done: bool = False
    back_streak: int = 0
    one_complete_streak: int = 0  # NIGHT15b
    # NIGHT16_KU_FLAGS
    ku_enter_click: int = 0
    ku_place_add: int = 0
    ku_confirm_click: int = 0
    ku_auto_fill_click: int = 0
    ku_same_aid_streak: int = 0
    ku_last_aid: str = ""
    ku_done_reason: str = ""
    # NIGHT17_KU_FRIEND_FLAGS
    ku_friend_plus_click: int = 0
    ku_friend_enter_click: int = 0
    ku_bottom_shiki_click: int = 0
    ku_friend_path_used: bool = False
    daily_chain_entered: bool = False
    _ocr: object = field(default=None, repr=False)
    _ocr_det: object = field(default=None, repr=False)

    def _dev(self) -> StandaloneDevice:
        if self.device is None:
            self.device = StandaloneDevice.from_profile(self.profile_name, read_only=self.read_only)
        return self.device

    def _emit(self, **ev):
        ev.setdefault("ts", time.time())
        try:
            self.sink(ev)
        except Exception:
            pass

    def screenshot(self):
        img = self._dev().screenshot()
        self._emit(kind="screenshot", shape=list(img.shape), profile=self.profile_name)
        return img

    def match(self, asset_id: str, image=None, threshold=None) -> dict:
        img = image if image is not None else self._dev().image
        if img is None:
            img = self.screenshot()
        m = match_asset(img, asset_id, threshold=threshold)
        # NIGHT_NOV8B4_AVATAR_PAGE -- on courtyard/main hard-ban avatar ROI (no BACK).
        # Off-main, allow real BACK/close in that corner (guild/explore leave).
        c = m.get("center")
        _back_close = (
            "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_UI_BACK_RED", "I_UI_BACK_CIRCLE",
            "I_DT_COURTYARD_BACK", "I_OVERLAY_CLOSE_PINK", "I_LOVE_CLOSE_LUCK_RED",
            "I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE", "I_RED_CLOSE", "I_AB_CLOSE_RED",
        )
        if m.get("ok") and c and len(c) >= 2:
            page_now = str(getattr(self, "_last_page", "") or getattr(self, "page", "") or "")
            on_courtyard = page_now in ("", "page_main", "unknown") and asset_id not in _back_close
            # Always ban non-back assets in avatar ROI
            if self._in_rect((c[0], c[1]), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))):
                if asset_id not in _back_close or page_now in ("page_main",):
                    # courtyard: never BACK-as-avatar; off-main BACK allowed
                    if page_now == "page_main" or asset_id not in _back_close:
                        m = dict(m)
                        m["ok"] = False
                        m["reject"] = "avatar_ban"
            if m.get("ok") and self._in_rect((c[0], c[1]), self.TOP_BAR_SUSHI_AVOID) and asset_id not in _back_close:
                m = dict(m)
                m["ok"] = False
                m["reject"] = "topbar_ban"
        self._emit(kind="match", asset=asset_id, **{k: m[k] for k in ("ok", "score", "xy", "center") if k in m})
        return m

    def tap_xy(self, x: int, y: int) -> None:
        self._dev().tap(x, y)
        self._emit(kind="tap", x=int(x), y=int(y))

    def guess_page(self, image=None) -> dict:
        img = image if image is not None else self.screenshot()
        checks = [
            ("page_main", "I_CHECK_MAIN"),
            ("page_area_boss", "I_CHECK_AREA_BOSS"),
            ("page_town", "I_CHECK_TOWN"),
            ("page_exploration", "I_CHECK_EXPLORATION"),
            ("page_guild", "I_CHECK_GUILD"),
            ("page_guild_realm", "I_REALM_SHIN"),
            ("page_daily", "I_CHECK_DAILY"),
            ("page_demon", "I_CHECK_DEMON_ENCOUNTER"),
            ("page_hunt", "I_CHECK_HUNT"),
            # NIGHT14_GUESS_COURTYARD -- affairs page so I_ONE_COMPLETE prefer can fire
            ("page_courtyard_affairs", "I_CHECK_COURTYARD_AFFAIRS"),
            # t96u_RYOU: OAS 攻破记录 / 寮突页签 / 结界突破入口
            ("page_kekkai_toppa", "I_TOPPA_RECORD"),
            ("page_kekkai_toppa", "I_RYOU_TOPPA"),
            ("page_realm_raid", "I_REALM_RAID"),
        ]
        best = {"page": "unknown", "score": 0.0, "matches": {}}
        for page, aid in checks:
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            best["matches"][page] = {"ok": m["ok"], "score": m["score"]}
            if m["ok"] and m["score"] > best["score"]:
                best["page"] = page
                best["score"] = m["score"]
        # NIGHT_NOV8B4_GUILD_OCR -- member/会长 lobby when I_CHECK_GUILD misses
        if best.get("page") in ("unknown", "page_main") and best.get("score", 0) < 0.85:
            try:
                hits = [str(h.get("text") or "") for h in (self.ocr_locate_keyword(img, "", None).get("hits") or [])]
                blob = " ".join(hits)
                if ("会长" in blob or "成员" in blob) and ("阴阳师" in blob or "寮勋" in blob or "祈愿" in blob):
                    best["page"] = "page_guild"
                    best["score"] = max(float(best.get("score") or 0), 0.86)
                    best["guild_ocr"] = True
            except Exception:
                pass
        battle = self.detect_battle(img)
        if battle.get("page") in ("page_battle", "page_battle_prepare", "page_battle_result"):
            # battle pages outrank lobby checks when confident
            if battle.get("score", 0) >= 0.70 or battle.get("page") != "unknown":
                best["page"] = battle["page"]
                best["score"] = max(best["score"], float(battle.get("score") or 0))
                best["battle"] = battle
        # NIGHT6_GROWTH_OCR -- disambiguate growth vs false exploration CHECK
        growth = self._detect_growth(img)
        best["growth"] = growth
        # NIGHT9_CHAPTER_FIRST -- detect chapter list before growth override
        chapters = self.detect_chapters(img)
        best["chapters"] = {
            "ok": chapters.get("ok"),
            "count": len(chapters.get("chapters") or []),
            "min_index": chapters.get("min_index"),
            "max_index": chapters.get("max_index"),
            "labels": [c.get("label") for c in (chapters.get("chapters") or [])[:8]],
            "page_chapter_select": chapters.get("page_chapter_select"),
        }
        if chapters.get("page_chapter_select") and battle.get("page") == "unknown" and best.get("page") not in ("page_kekkai_toppa", "page_realm_raid"):
            best["page"] = "page_chapter_select"
            best["score"] = max(float(best.get("score") or 0), 0.92)
        elif growth.get("ok") and battle.get("page") == "unknown":
            # only mark growth when not looking at chapter list
            if not chapters.get("ok"):
                best["page"] = "page_growth"
                best["score"] = float(growth.get("score") or 0.99)
        # NIGHT8_KEKKAI_OCR -- realm hub (结界) via title / banner OCR
        kekkai = self._detect_kekkai(img)
        best["kekkai"] = kekkai
        if kekkai.get("ok") and battle.get("page") == "unknown" and best.get("page") in ("unknown", "page_exploration"):
            # Prefer kekkai over false exploration when 结界 title/banners fire.
            if best.get("page") != "page_growth":
                best["page"] = "page_kekkai"
                best["score"] = float(kekkai.get("score") or 0.95)
        # NIGHT16_GUESS_REALM -- shin / ADD / AUTO_FILL mark realm or growth
        if battle.get("page") == "unknown":
            try:
                for aid, pg in (("I_AUTO_FILL", "page_growth"), ("I_RS_RECORDS_SHIKI", "page_growth"),
                                 ("I_UTILIZE_ADD", "page_kekkai"), ("I_REALM_SHIN", "page_kekkai"),
                                 ("I_KU_GUILD_REALM", "page_guild")):
                    mm = match_asset(img, aid)
                    if mm.get("ok") and float(mm.get("score") or 0) >= 0.80:
                        if best.get("page") in ("unknown", "page_exploration", "page_main") or (
                            pg == "page_growth" and best.get("page") == "page_kekkai"):
                            best["page"] = pg
                            best["score"] = max(float(best.get("score") or 0), float(mm.get("score") or 0))
                            best["night16_mark"] = aid
                            break
            except Exception:
                pass
        # NIGHT7_PAGE_EXP_MAIN -- settings button marks exploration chapter/map chrome
        exp_main = self.detect_exp_main(img)
        best["page_exp_main"] = bool(exp_main.get("page_exp_main"))
        best["exp_main"] = exp_main
        if exp_main.get("ok") and best.get("page") in ("page_exploration", "unknown"):
            if best.get("page") == "unknown":
                best["page"] = "page_exploration"
            best["score"] = max(float(best.get("score") or 0), float(exp_main.get("score") or 0))
        self._emit(kind="page_guess", **best)
        return best

    def _detect_growth(self, image=None) -> dict:
        """True when shikigami growth page -- OCR 式神育成; RS template ROI-only.

        NIGHT9: bare 育成 / full-frame I_RS_RECORDS_SHIKI false-fired on exploration
        map (page_growth). Require title 式神育成, or RS in ROI plus 育成/式神 hint.
        """
        img = image if image is not None else self.screenshot()
        out = {"ok": False, "via": None, "score": 0.0, "title": None, "rs": None}
        rs_ok = False
        try:
            m = match_asset(img, "I_RS_RECORDS_SHIKI")
            out["rs"] = {"ok": bool(m.get("ok")), "score": m.get("score"),
                         "center": m.get("center"),
                         "roi_fallback": m.get("roi_fallback"),
                         "night9_rs_no_fallback": m.get("night9_rs_no_fallback")}
            rs_ok = bool(m.get("ok")) and not m.get("roi_fallback")
        except FileNotFoundError:
            pass
        title = self.ocr_roi(img, (60, 8, 280, 56))
        out["title"] = title
        text = (title.get("text") or "") if isinstance(title, dict) else ""
        conf = float(title.get("confidence") or 0.0) if isinstance(title, dict) else 0.0
        if "式神育成" in text:
            out.update({"ok": True, "via": "ocr_title", "score": max(conf, 0.9)})
        elif rs_ok and ("育成" in text or "式神" in text):
            out.update({"ok": True, "via": "rs_roi+ocr_hint", "score": float((out.get("rs") or {}).get("score") or 0.85),
                        "center": (out.get("rs") or {}).get("center")})
        elif rs_ok and conf < 0.35 and not text:
            # empty title + strong ROI RS — still weak; do not alone mark growth (NIGHT9)
            out.update({"ok": False, "via": "rs_roi_weak_no_title", "score": float((out.get("rs") or {}).get("score") or 0)})
        blue = None
        try:
            blue = match_asset(img, "I_UI_BACK_BLUE")
        except FileNotFoundError:
            pass
        out["blue_back"] = {"ok": bool((blue or {}).get("ok")), "score": (blue or {}).get("score"),
                            "center": (blue or {}).get("center")}
        return out


    
    def is_ku_growth_panel(self, image=None) -> dict:
        """t79u: true growth panel for KU ? not realm hub button OCR ???? alone.

        Require _detect_growth title/RS, or panel aids (AUTO_FILL/ADD/RS), or OCR ????.
        Full-frame ???? alone stays False (that label exists on page_guild_realm).
        """
        from standalone.match import match_asset
        img = image if image is not None else self.screenshot()
        out = {"ok": False, "via": "", "page": (self.guess_page(img) or {}).get("page")}
        g = self._detect_growth(img)
        if g.get("ok") and g.get("via") in ("ocr_title", "rs_roi+ocr_hint"):
            out.update({"ok": True, "via": f"detect_growth:{g.get('via')}", "growth": g})
            return out
        for aid in ("I_AUTO_FILL", "I_UTILIZE_ADD", "I_RS_RECORDS_SHIKI", "I_U_ADD_1", "I_U_ADD_2"):
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            if m.get("ok") and float(m.get("score") or 0) >= 0.72:
                # ADD on realm hub is still realm ? only treat as growth if growth title also weak-ok or AUTO_FILL/RS
                if aid == "I_UTILIZE_ADD" and not g.get("ok") and out.get("page") in ("page_kekkai", "page_guild_realm"):
                    continue
                out.update({"ok": True, "via": f"aid:{aid}", "score": m.get("score"), "center": m.get("center")})
                return out
        hits = [str(h.get("text") or "") for h in (self.ocr_locate_keyword(img, "", None).get("hits") or []) if h.get("text")]
        blob = " ".join(hits)
        if "我的寄养" in blob or ("好友寄养" in blob and "可寄养" in blob):
            out.update({"ok": True, "via": "ocr_foster_labels", "hits": hits[:12]})
            return out
        # explicit reject: realm hub with ???? button only
        if out.get("page") in ("page_kekkai", "page_guild_realm") and "式神育成" in blob:
            out.update({"ok": False, "via": "realm_button_only"})
            return out
        out["via"] = "not_growth_panel"
        return out

    def _detect_kekkai(self, image=None) -> dict:
        """True when realm hub shows 结界 title/banners (not KU place deepen)."""
        img = image if image is not None else self.screenshot()
        out = {"ok": False, "via": None, "score": 0.0, "title": None, "banners": []}
        # Title plaque near top-center
        title = self.ocr_roi(img, (420, 4, 440, 56))
        out["title"] = title
        t = (title.get("text") or "") if isinstance(title, dict) else ""
        from standalone.local_ocr import classify_completion_text
        cls = classify_completion_text(t)
        if cls.get("reason") == "page_kekkai" or ("结界" in t):
            out.update({"ok": True, "via": "ocr_title", "score": float(title.get("confidence") or 0.9)})
        # Banner band mid-screen (three poles)
        for name, roi in (
            ("left", (250, 250, 200, 120)),
            ("mid", (540, 230, 200, 120)),
            ("right", (830, 250, 200, 120)),
        ):
            hit = self.ocr_roi(img, roi)
            out["banners"].append({"name": name, **(hit if isinstance(hit, dict) else {"ok": False})})
            bt = (hit.get("text") or "") if isinstance(hit, dict) else ""
            bcls = classify_completion_text(bt)
            if bcls.get("reason") in ("page_kekkai", "page_growth") or any(
                k in bt for k in ("结界", "育成", "结界卡", "结界防守")
            ):
                if not out["ok"] or bcls.get("reason") == "page_kekkai":
                    out.update({"ok": True, "via": f"ocr_banner_{name}",
                                "score": max(float(out.get("score") or 0), float(hit.get("confidence") or 0.85))})
        yellow = None
        try:
            yellow = match_asset(img, "I_UI_BACK_YELLOW")
        except FileNotFoundError:
            pass
        out["yellow_back"] = {
            "ok": bool((yellow or {}).get("ok")),
            "score": (yellow or {}).get("score"),
            "center": (yellow or {}).get("center"),
        }
        return out

    # NIGHT8_COMPLETION_DETECT -- ROI scan + classify for native stop reasons
    COMPLETION_ROIS = (
        ("result_continue", (480, 660, 320, 50)),   # 点击屏幕继续
        ("prepare", (1122, 546, 92, 51)),
        ("auto", (37, 642, 51, 36)),
        ("title", (60, 8, 280, 56)),
        ("title_mid", (420, 4, 440, 56)),
        ("quota_header", (900, 8, 350, 50)),
        ("center_banner", (400, 300, 480, 80)),
        # NIGHT15_AFFAIRS_OCR_ROI
        ("affairs_banner", (360, 250, 560, 140)),
        ("affairs_bottom", (900, 580, 340, 100)),
        ("toast_mid", (420, 200, 440, 100)),
    )

    def ocr_completion_hooks(self, image=None) -> dict:
        """Scan known ROIs with LocalOcrReader; classify texts into stop/page reasons.

        Working texts/reasons (see standalone.local_ocr.COMPLETION_REASON_TEXTS):
          点击屏幕继续 -> battle_result_continue
          准备 / 自动 -> prepare_hint / battle_auto
          式神育成 -> page_growth; 结界* -> page_kekkai
          已完成/已领取 -> already_done/completed
          未开放* -> not_open; 次数不足 / 今日挑战次数 0/N -> quota_exhausted
          第N章 -> chapter_title
        """
        img = image if image is not None else self.screenshot()
        from standalone.local_ocr import classify_completion_text, ocr_rgb_tiled
        hooks = []
        best = {"reason": "", "text": None, "roi": None, "confidence": None}
        priority = {
            "quota_exhausted": 100,
            "already_done": 90,
            "completed": 88,
            "not_open": 85,
            # NIGHT14_OCR_PRIORITY_DT
            "courtyard_drained": 92,
            "battle_result_continue": 80,
            "mail_pass": 55,
            "page_kekkai": 50,
            "page_growth": 50,
            "chapter_title": 40,
            "prepare_hint": 30,
            "battle_auto": 20,
        }
        for name, roi in self.COMPLETION_ROIS:
            x, y, w, h = [int(v) for v in roi]
            rgb = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
            if self._ocr is None:
                from standalone.local_ocr import LocalOcrReader
                self._ocr = LocalOcrReader(threads=2)
            tiled = ocr_rgb_tiled(self._ocr, rgb)
            text = tiled.get("text")
            cls = tiled.get("classified") or classify_completion_text(text)
            row = {"name": name, "roi": list(roi), "ocr": {
                "ok": tiled.get("ok"), "text": text, "confidence": tiled.get("confidence"),
            }, "classified": cls}
            hooks.append(row)
            reason = (cls or {}).get("reason") or ""
            if reason and priority.get(reason, 0) >= priority.get(best["reason"], 0):
                best = {
                    "reason": reason,
                    "text": text,
                    "roi": name,
                    "confidence": tiled.get("confidence"),
                    "detail": (cls or {}).get("detail"),
                }
        out = {"hooks": hooks, "best": best, "oas_imported": False}
        self._emit(kind="ocr_completion", reason=best.get("reason"), text=best.get("text"),
                   roi=best.get("roi"))
        return out

    def detect_completion(self, image=None) -> dict:
        """Return stop-worthy completion reason if OCR hooks fire."""
        scan = self.ocr_completion_hooks(image)
        best = scan.get("best") or {}
        reason = best.get("reason") or ""
        # NIGHT13_COMPLETION_STOP -- DailyTrifles / KU PLACE OCR reasons
        # NIGHT14_MAIL_PASS_SOFT -- mail_pass is intermediate (mail→affairs→one-complete);
        # only courtyard_drained / quota / already_done hard-stop DT short_run.
        stop_reasons = {
            "quota_exhausted", "already_done", "completed", "not_open",
            "battle_result_continue",
            "courtyard_drained", "hung",
            # NIGHT15
            "affairs_done", "affairs_home",
        }
        soft_reasons = {"mail_pass"}
        stop = reason in stop_reasons
        mapped = reason
        if reason == "battle_result_continue":
            mapped = "entered_battle"  # aligns with STOP_ON_BATTLE first-frame
        return {
            "stop": stop,
            "reason": mapped if stop else (reason if reason in soft_reasons else ""),
            "ocr_reason": reason,
            "soft": reason in soft_reasons,
            "text": best.get("text"),
            "roi": best.get("roi"),
            "scan": scan,
            "oas_imported": False,
        }




    # NIGHT16_OCR_LOCATE -- RapidOCR det boxes (not dead coords); tile fallback
    def ocr_locate_keyword(self, image, keyword: str, roi=None, *, grid=(3, 4)) -> dict:
        """Locate keyword via RapidOCR detection boxes; optional ROI; never fixed dead point."""
        import cv2
        img = image if image is not None else self.screenshot()
        ox = oy = 0
        work = img
        if roi is not None:
            x, y, w, h = [int(v) for v in roi]
            H, W = img.shape[:2]
            x2, y2 = min(W, x + w), min(H, y + h)
            x, y = max(0, x), max(0, y)
            work = img[y:y2, x:x2]
            ox, oy = x, y
            if work.size == 0:
                return {"ok": False, "error": "empty_roi", "keyword": keyword}
        hits = []
        best = None
        try:
            from rapidocr_onnxruntime import RapidOCR
            if not hasattr(self, "_ocr_det") or self._ocr_det is None:
                self._ocr_det = RapidOCR(print_verbose=False)
            rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
            result, _ = self._ocr_det(rgb)
            for item in result or []:
                box, text, conf = item[0], item[1], float(item[2])
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                cx = int((min(xs) + max(xs)) / 2) + ox
                cy = int((min(ys) + max(ys)) / 2) + oy
                row = {"text": text, "conf": conf, "center": [cx, cy]}
                hits.append(row)
                if keyword and keyword in (text or ""):
                    if best is None or conf > float(best.get("conf") or 0):
                        best = row
        except Exception as exc:
            hits.append({"error": f"det:{type(exc).__name__}: {exc}"})
        # tile fallback if det miss
        if best is None and roi is not None:
            try:
                if self._ocr is None:
                    from standalone.local_ocr import LocalOcrReader
                    self._ocr = LocalOcrReader(threads=2)
                from standalone.local_ocr import ocr_rgb_tiled
                x, y, w, h = [int(v) for v in roi]
                H, W = img.shape[:2]
                x2, y2 = min(W, x + w), min(H, y + h)
                gh, gw = grid
                ch, cw = max(1, (y2 - y) // gh), max(1, (x2 - x) // gw)
                for iy in range(gh):
                    for ix in range(gw):
                        y0, x0 = y + iy * ch, x + ix * cw
                        y1, x1 = min(y2, y0 + ch + 8), min(x2, x0 + cw + 8)
                        tile = img[y0:y1, x0:x1]
                        if tile.size == 0:
                            continue
                        rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                        tiled = ocr_rgb_tiled(self._ocr, rgb)
                        text = (tiled.get("text") or "") if isinstance(tiled, dict) else ""
                        if keyword and keyword in text:
                            best = {
                                "text": text,
                                "conf": tiled.get("confidence"),
                                "center": [int((x0 + x1) / 2), int((y0 + y1) / 2)],
                                "via": "tile_fallback",
                            }
                            hits.append(best)
                            break
                    if best is not None:
                        break
            except Exception as exc:
                hits.append({"error": f"tile:{type(exc).__name__}"})
        out = {"ok": bool(best), "keyword": keyword, "hits": hits, "night16c_det": True}
        if best:
            out.update({"center": best["center"], "text": best.get("text"), "confidence": best.get("conf")})
        return out

    def ku_page_ok(self, image=None, page: str | None = None) -> dict:
        """True only on kekkai/growth/utilize-ish pages — gates EMPTY/寄/PLACE matches."""
        img = image if image is not None else self.screenshot()
        guess = self.guess_page(img) if page is None else {"page": page}
        p = page or guess.get("page") or "unknown"
        battle = self.detect_battle(img)
        if battle.get("page") in ("page_battle", "page_battle_prepare", "page_battle_result"):
            return {"ok": False, "page": battle.get("page"), "why": "battle"}
        marks = {}
        for aid in ("I_REALM_SHIN", "I_U_ENTER_REALM", "I_KU_GUILD_REALM", "I_UTILIZE_ADD",
                    "I_U_ADD_1", "I_U_ADD_2", "I_AUTO_FILL", "I_RS_RECORDS_SHIKI",
                    "I_UTILIZE_FRIEND_GROUP", "I_CHECK_GUILD", "I_OCR_SHIKI_GROWTH"):
            try:
                m = match_asset(img, aid)
                marks[aid] = {"ok": bool(m.get("ok")), "score": m.get("score"), "center": m.get("center")}
            except FileNotFoundError:
                marks[aid] = {"ok": False, "error": "missing"}
        ocr_hit = {"reason": "", "text": ""}
        try:
            title = self.ocr_roi(img, (60, 8, 400, 60))
            mid = self.ocr_roi(img, (500, 150, 300, 200))
            from standalone.local_ocr import classify_completion_text, classify_ku_foster_text
            blob = f"{(title or {}).get('text') or ''}{(mid or {}).get('text') or ''}"
            cls = classify_completion_text(blob)
            kcls = classify_ku_foster_text(blob)
            ocr_hit = {"reason": cls.get("reason") or kcls.get("reason") or "", "text": blob,
                       "ku": kcls, "cls": cls}
        except Exception as exc:
            ocr_hit = {"error": f"{type(exc).__name__}: {exc}"}
        realmish = p in (
            "page_kekkai", "page_growth", "page_guild", "page_guild_realm",
            "page_guild_realm_growth", "page_guild_realm_utilize", "page_kekkai_utilize",
        ) or bool((guess.get("kekkai") or {}).get("ok"))
        asset_hit = any(
            (marks.get(a) or {}).get("ok") for a in (
                "I_REALM_SHIN", "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2", "I_AUTO_FILL",
                "I_RS_RECORDS_SHIKI", "I_UTILIZE_FRIEND_GROUP", "I_KU_GUILD_REALM",
                "I_OCR_SHIKI_GROWTH",
            )
        )
        ocr_ok = (ocr_hit.get("reason") in (
            "page_kekkai", "page_growth", "ku_placeable", "ku_friend_foster",
            "ku_own_foster", "ku_smart_fill", "ku_growth_entry", "ku_already_carded", "hung",
        ) or any(k in (ocr_hit.get("text") or "") for k in ("结界", "育成", "寄养", "智能放入", "式神")))
        ok = bool(realmish or asset_hit or ocr_ok)
        if p == "page_main" and not asset_hit:
            ok = False
        return {"ok": ok, "page": p, "marks": marks, "ocr": ocr_hit, "guess": guess.get("page")}

    # NIGHT13_DETECT_KU -- native KU PLACE/hung sketch (OCR + empty-card match)



    def ab_leave_depth_step(self, image=None, *, do_tap: bool = True) -> dict:
        """t87u_AB_LEAVE -- OAS I_AB_CLOSE_RED panel leave / post-fight ExitMatcher.

        Never confirm mid-battle 「确认退出战斗吗」(cancel only). Never tap
        CONFIRM_LEAVE / right 确定 as a stand-in for red close.
        """
        img = image if image is not None else self.screenshot()
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        battle = self.detect_battle(img) if hasattr(self, "detect_battle") else {}
        bpage = (battle or {}).get("page") or "unknown"
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "page": page,
               "battle_page": bpage, "t87u_ab": True}
        if self.task != "AreaBoss":
            return out

        blob = ""
        try:
            full = self.ocr_locate_keyword(img, "", None)
            blob = " ".join(str(h.get("text") or "") for h in (full.get("hits") or []) if h.get("text"))
            out["ocr_snip"] = blob[:220]
        except Exception as exc:
            out["ocr_err"] = f"{type(exc).__name__}: {exc}"

        # Mid-battle / prepare exit dialog → cancel only.
        # Require OCR 「确认退出战斗吗」 OR real battle page — never coord-cancel on
        # chapter_select / explore FP exit_dialog (color heuristic alone).
        ocr_exit = prefer.ocr_exit_cancel_hint(blob) == "cancel_required"
        battle_page = bpage in ("page_battle", "page_battle_prepare", "page_battle_team")
        if ocr_exit or (battle_page and prefer.must_cancel_exit_dialog(bpage, blob)):
            cancel = self.cancel_exit_dialog(img, do_tap=do_tap)
            out["acted"] = bool(cancel.get("ok") and cancel.get("tapped"))
            out["reason"] = "exit_cancel"
            out["cancel"] = cancel
            out["never_confirm_leave"] = True
            out["ocr_exit"] = ocr_exit
            return out
        if (battle or {}).get("exit_dialog") and not ocr_exit and not battle_page:
            out["reason"] = "exit_dialog_fp_ignored"
            out["fp_page"] = page
            # fall through to AB_CLOSE / no-op — do not coord-cancel

        # Real battle frames: do not close-panel; STOP_ON_BATTLE / prepare owns path
        if bpage in ("page_battle", "page_battle_prepare"):
            out["reason"] = "battle_no_ab_close"
            return out

        if not prefer.ab_allow_close_red(page, blob):
            out["reason"] = "ab_close_forbidden"
            return out

        # OAS ExitMatcher / panel leave: I_AB_CLOSE_RED in top-right ROI only
        try:
            m = match_asset(img, "I_AB_CLOSE_RED")
        except FileNotFoundError:
            m = {"ok": False}
        if m.get("ok") and m.get("center"):
            cx, cy = int(m["center"][0]), int(m["center"][1])
            if prefer.ab_close_center_ok(cx, cy):
                if do_tap and not self.read_only:
                    self.tap_xy(cx, cy)
                out["acted"] = True
                out["reason"] = "ab_close_red"
                out["center"] = [cx, cy]
                out["score"] = float(m.get("score") or 0)
                return out
            out.setdefault("actions", []).append({"reject_ab_close_xy": [cx, cy]})

        return out


    def _wq_fight_after_goto_step(self, img, *, do_tap: bool = True, _tap=None) -> dict:
        """t87u_wq3/wq4: after 前往探索 — challenge (I_WQC_*) or explore map → prepare path.
        Does not thrash mail/scroll/avatar. Honest stop on stamina/no quest/wrong page.
        """
        from standalone.match import match_asset
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "via": "fight_after_goto"}
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        out["page"] = page
        battle = {}
        try:
            battle = self.detect_battle(img) or {}
            if battle.get("page") and battle["page"] != "unknown":
                page = battle["page"]
                out["page"] = page
        except Exception:
            pass

        def tap(cx, cy, tag):
            ok = False
            if _tap:
                ok = bool(_tap(cx, cy, tag))
            elif do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
                ok = True
            else:
                # dry / read-only still records intent
                ok = True
            if ok:
                out["acted"] = True
                out.setdefault("actions", []).append({"tap": tag, "center": [int(cx), int(cy)]})
            return ok

        # Real battle / prepare only with evidence (map chrome false-fires page_battle)
        real_prep = False
        real_battle = False
        try:
            from standalone.match import match_asset as _ma0
            ph = _ma0(img, "I_PREPARE_HIGHLIGHT")
            pd = _ma0(img, "I_PREPARE_DARK")
            bi = _ma0(img, "I_BATTLE_INFO")
            real_prep = (
                (ph.get("ok") and float(ph.get("score") or 0) >= 0.72)
                or (pd.get("ok") and float(pd.get("score") or 0) >= 0.72)
            )
            real_battle = bool(bi.get("ok") and float(bi.get("score") or 0) >= 0.80)
        except Exception:
            pass
        if page == "page_battle_prepare" and real_prep:
            out["reason"] = "at_page_battle_prepare"
            out["via"] = "fight_ready"
            return out
        if page == "page_battle_team" and real_prep:
            out["reason"] = "at_page_battle_team"
            out["via"] = "fight_ready"
            return out
        if page == "page_battle" and (real_battle or getattr(self, "prepare_clicked", False)):
            out["reason"] = "at_page_battle"
            out["via"] = "fight_ready"
            return out
        if page in ("page_battle", "page_battle_prepare", "page_battle_team") and not (real_prep or real_battle):
            out["chrome_fp_battle"] = page
            page = (self.guess_page(img) or {}).get("page") or "page_exploration"
            out["page"] = page

        if page == "page_battle_result":
            out["stop"] = True
            out["reason"] = "entered_battle"
            out["via"] = "battle_result"
            return out

        # OCR honest blockers
        blob = ""
        try:
            full = self.ocr_locate_keyword(img, "", None)
            hits = [h for h in (full.get("hits") or []) if h.get("text")]
            blob = " ".join(str(h.get("text") or "") for h in hits)
            out["ocr_snip"] = blob[:180]
        except Exception as exc:
            out["ocr_err"] = f"{type(exc).__name__}: {exc}"
            hits = []

        for bad in ("体力不足", "挑战次数不足", "券不足", "无法挑战"):
            if bad in blob:
                out["stop"] = True
                out["reason"] = "stamina_or_ticket_block"
                out["via"] = "ocr_block"
                out["block"] = bad
                return out

        # Still on 悬赏 panel after goto — wait / don't leave-fight; don't re-goto
        on_wq_panel = ("悬赏封印" in blob) or ("前往探索" in blob and "追踪" in blob)
        if on_wq_panel and "前往探索" in blob:
            # goto already spent; allow one more 前往 if panel stuck (goto_n may be 1)
            goto_n = int(getattr(self, "_wq_goto_taps", 0) or 0)
            if goto_n < 2:
                for kw in ("前往探索", "前往"):
                    try:
                        loc = self.ocr_locate_keyword(img, kw, None)
                    except Exception:
                        continue
                    if loc.get("ok") and loc.get("center"):
                        cx, cy = int(loc["center"][0]), int(loc["center"][1])
                        if cx > 900 and cy > 550:
                            if tap(cx, cy, f"OCR:{kw}"):
                                self._wq_goto_taps = goto_n + 1
                                out["reason"] = f"ocr_{kw}_retry"
                                return out
            out["reason"] = "panel_after_goto_wait"
            return out

        # ---- OAS challenge path: unlock → fire ----
        try:
            m_fire = match_asset(img, "I_WQC_FIRE")
        except Exception:
            m_fire = {}
        try:
            m_un = match_asset(img, "I_WQC_UNLOCK")
        except Exception:
            m_un = {}
        try:
            m_lock = match_asset(img, "I_WQC_LOCK")
        except Exception:
            m_lock = {}

        if m_un.get("ok") and float(m_un.get("score") or 0) >= 0.78 and m_un.get("center"):
            if not (m_lock.get("ok") and float(m_lock.get("score") or 0) >= 0.85):
                if tap(*m_un["center"], "I_WQC_UNLOCK"):
                    out["reason"] = "wqc_unlock"
                    return out

        if m_fire.get("ok") and float(m_fire.get("score") or 0) >= 0.68 and m_fire.get("center"):
            cx, cy = m_fire["center"]
            if cx > 1000 and cy > 520:
                if tap(cx, cy, "I_WQC_FIRE"):
                    out["reason"] = "wqc_fire"
                    self.daily_chain_entered = True
                    return out

        # t87u_wq4: NEVER OCR-tap bare 挑战 on explore map — that hits 自动挑战 and skips 准备.
        # Challenge-lobby fire is I_WQC_FIRE only (above). Map fights use NORMAL/BOSS/lights.

        # ---- Explore / chapter path ----
        # t87u_wq4 map fights: BOSS → NORMAL → OAS highlight lights (TEMPLATE_GIF stand-in)
        # Do NOT tap 自动挑战 / bare OCR 挑战 (skips prepare drum).
        on_map = False
        try:
            settings = match_asset(img, "I_E_SETTINGS_BUTTON")
            on_map = bool(settings.get("ok") and float(settings.get("score") or 0) >= 0.85)
        except Exception:
            settings = {}
        out["on_map"] = on_map

        # t87u_wq5b: if 自动挑战 dock label present, tap once to toggle OFF (never treat as fight CTA).
        # Dock label sits ~[1140,667] — prior cx<=1100 rejected it; allow right dock to 1240.
        # Also fire when OCR blob shows 自动挑战 even if settings score briefly dips (map chrome flicker).
        blob_has_auto = "自动挑战" in blob
        if (on_map or blob_has_auto) and int(getattr(self, "_wq_auto_chall_off_taps", 0) or 0) < 1:
            auto_hits = []
            try:
                full_a = self.ocr_locate_keyword(img, "", None)
                for h in (full_a.get("hits") or []):
                    tx = str(h.get("text") or "")
                    if "自动挑战" in tx:
                        auto_hits.append(h)
            except Exception:
                pass
            try:
                loc = self.ocr_locate_keyword(img, "自动挑战", None)
                if loc.get("ok") and loc.get("center"):
                    auto_hits.append({"center": loc["center"], "text": "自动挑战"})
            except Exception:
                pass
            for h in auto_hits:
                c = h.get("center")
                if not c or len(c) < 2:
                    continue
                cx, cy = int(c[0]), int(c[1])
                # bottom dock band; right-side 自动挑战 (not left 自动轮换 ~x=200)
                if cy < 600 or cy > 720 or cx < 900 or cx > 1240:
                    continue
                if tap(cx, cy, "OCR:自动挑战_OFF"):
                    self._wq_auto_chall_off_taps = 1
                    out["reason"] = "auto_challenge_toggle_off"
                    out["note"] = "t87u-wq5c disable 自动挑战 once; OCR label persists when OFF — never re-tap"
                    out["auto_off_center"] = [cx, cy]
                    return out

        for aid, thr in (
            ("I_BOSS_BATTLE_BUTTON", 0.72),
            ("I_NORMAL_BATTLE_BUTTON", 0.72),
            ("I_WQ_LIGHT_TEST", 0.58),
            ("I_WQ_LIGHT_1", 0.58),
            ("I_WQ_LIGHT_2", 0.58),
            ("I_WQ_WANTED_BLADES", 0.68),
            ("I_E_EXPLORATION_CLICK", 0.78),
            ("I_E_EXPLORATION_OPEN", 0.78),
        ):
            try:
                m = match_asset(img, aid, threshold=thr)
            except TypeError:
                try:
                    m = match_asset(img, aid)
                except Exception:
                    continue
            except Exception:
                continue
            if float(m.get("score") or 0) >= thr and m.get("center"):
                cx, cy = int(m["center"][0]), int(m["center"][1])
                # reject top-bar / bottom dock false peaks
                if cy < 90 or cy > 680:
                    continue
                if tap(cx, cy, aid):
                    out["reason"] = f"explore_{aid}"
                    self.daily_chain_entered = True
                    self._wq_fight_idle = 0
                    return out

        # OAS exec_exp_page: swipe map when no monster (S_SWIPE_BACKGROUND_RIGHT)
        if on_map or page in ("page_exploration", "page_exp_main"):
            swipes = int(getattr(self, "_wq_map_swipes", 0) or 0)
            if swipes < 6:
                try:
                    sw = self.swipe_named("S_SWIPE_BACKGROUND_RIGHT")
                    self._wq_map_swipes = swipes + 1
                    out["acted"] = bool(sw.get("swiped") or sw.get("ok"))
                    out["reason"] = "swipe_map_right"
                    out["swipe"] = sw
                    out.setdefault("actions", []).append({"swipe": "S_SWIPE_BACKGROUND_RIGHT", **{k: sw.get(k) for k in ("from", "to", "ok")}})
                    return out
                except Exception as exc:
                    out["swipe_err"] = f"{type(exc).__name__}: {exc}"
            else:
                # honest: swiped enough, no monster
                try:
                    end = match_asset(img, "I_E_SWIPE_END")
                    if end.get("ok") and float(end.get("score") or 0) >= 0.75:
                        out["stop"] = True
                        out["reason"] = "no_monster_swipe_end"
                        out["via"] = "map_end"
                        return out
                except Exception:
                    pass
                if swipes >= 6:
                    out["stop"] = True
                    out["reason"] = "no_monster_after_swipes"
                    out["via"] = "map_search"
                    return out

        # Chapter list: pick a chapter then open explore (OAS explore lands here after 前往探索)
        if page in ("page_chapter_select", "page_exploration") or "章" in blob:
            opens = int(getattr(self, "_wq_chapter_opens", 0) or 0)
            picks = int(getattr(self, "_wq_chapter_picks", 0) or 0)
            if page == "page_chapter_select" and picks < 3:
                # Prefer detect_chapters taps (OAS-style right-rail list ~x=1127)
                try:
                    det = self.detect_chapters(img) or {}
                    chapters = det.get("chapters") or []
                    out["chapters_n"] = len(chapters)
                    for ch in chapters:
                        tap_xy = ch.get("tap")
                        if not tap_xy or len(tap_xy) < 2:
                            continue
                        cx, cy = int(tap_xy[0]), int(tap_xy[1])
                        if cy < 80:
                            continue
                        if tap(cx, cy, f"chapter:{ch.get('label')}"):
                            self._wq_chapter_picks = picks + 1
                            out["reason"] = "pick_chapter_detect"
                            return out
                except Exception as exc:
                    out["chapter_detect_err"] = f"{type(exc).__name__}: {exc}"
                # OCR fallback — right-rail chapters allowed (cx up to 1240)
                for h in hits:
                    tx = str(h.get("text") or "")
                    if "章" not in tx:
                        continue
                    c = h.get("center")
                    if not c or len(c) < 2:
                        continue
                    cx, cy = int(c[0]), int(c[1])
                    if not (180 <= cx <= 1240 and 100 <= cy <= 620):
                        continue
                    if tap(cx, cy, f"OCR:chapter:{tx}"):
                        self._wq_chapter_picks = picks + 1
                        out["reason"] = "pick_chapter_ocr"
                        return out
            if opens < 3 and picks >= 1:
                try:
                    op = self.open_chapter_explore(max_wait=7.0, do_tap=do_tap)
                    self._wq_chapter_opens = opens + 1
                    out["acted"] = bool(op.get("opened") or op.get("ok") or op.get("arrived"))
                    out["reason"] = "open_chapter_explore"
                    out["chapter"] = {k: op.get(k) for k in ("arrived", "opened", "ok", "page")}
                    if op.get("arrived") in ("battle", "battle_after_map_tap", "map"):
                        self.daily_chain_entered = True
                        return out
                    if out["acted"]:
                        return out
                except Exception as exc:
                    out["chapter_err"] = f"{type(exc).__name__}: {exc}"

        # Wrong page after goto budget: honest stop (don't thrash)
        wrong_n = int(getattr(self, "_wq_fight_idle", 0) or 0) + 1
        self._wq_fight_idle = wrong_n
        if page == "page_main" and wrong_n >= 3:
            out["stop"] = True
            out["reason"] = "no_incomplete_or_left_main"
            out["via"] = "fight_idle_main"
            return out
        if wrong_n >= 8:
            out["stop"] = True
            out["reason"] = "fight_path_timeout"
            out["via"] = "fight_idle"
            return out
        out["reason"] = "fight_wait"
        return out


    def wq_seal_depth_step(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT21f_PANEL_STOP -- courtyard 封 → panel; stop entered_panel / no_target / already_done.
        OCR 前往 once; never re-tap seal while panel open; fire detect-only.
        """
        img = image if image is not None else self.screenshot()
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "page": page, "night21f": True}
        if self.task != "WantedQuests":
            return out
        from standalone.match import match_asset

        def _tap(cx, cy, tag):
            in_pink = hasattr(self, "PINK_OVERLAY_CLOSE_ROI") and self._in_rect((cx, cy), self.PINK_OVERLAY_CLOSE_ROI)
            in_tr = hasattr(self, "TOP_RIGHT_CLOSE_ROI") and self._in_rect((cx, cy), self.TOP_RIGHT_CLOSE_ROI)
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and not (in_pink or in_tr) and tag not in ("seal", "I_WQ_SEAL", "I_WQ_DONE"):
                out.setdefault("actions", []).append({"skip_sushi": True, "tag": tag})
                return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["acted"] = True
            out.setdefault("actions", []).append({"tap": tag, "center": [int(cx), int(cy)]})
            self.daily_chain_entered = True
            return True

        try:
            m = match_asset(img, "I_WQSE_FIRE")
            if m.get("ok") and float(m.get("score") or 0) >= 0.85 and m.get("center"):
                out["stop"] = True
                out["reason"] = "entered_battle"
                out["via"] = "I_WQSE_FIRE"
                return out
        except Exception:
            pass

        # t87u_wq3: once 前往 fired — or already on chapter/explore map mid-WQ — prefer fight path
        _pg0 = page
        _mid_explore = _pg0 in ("page_chapter_select", "page_exploration", "page_exp_main")
        if int(getattr(self, "_wq_goto_taps", 0) or 0) >= 1 or getattr(self, "_wq_fight_after_goto", False) or _mid_explore:
            if _mid_explore:
                self._wq_fight_after_goto = True
            self._wq_fight_after_goto = True
            fight = self._wq_fight_after_goto_step(img, do_tap=do_tap, _tap=_tap)
            out.update({k: fight.get(k) for k in ("reason", "via", "page", "ocr_snip", "block", "chapter") if k in fight})
            if fight.get("actions"):
                out.setdefault("actions", []).extend(fight["actions"])
            if fight.get("stop"):
                out["stop"] = True
                out["acted"] = bool(fight.get("acted"))
                out["reason"] = fight.get("reason") or out.get("reason")
                return out
            if fight.get("acted") or fight.get("actions"):
                out["acted"] = True
                out["reason"] = fight.get("reason") or "fight_acted"
                out["via"] = fight.get("via") or "fight_after_goto"
                return out
            # no act: still stay in fight path (do not fall into panel/leave)
            if fight.get("reason"):
                out["reason"] = fight.get("reason")
                out["via"] = fight.get("via") or "fight_after_goto"
                return out

        panel = False
        for aid in ("I_WQ_TRACE_ENABLE", "I_WQ_TRACE_DISABLE", "I_WQ_GOTO_1", "I_WQ_GOTO_2", "I_WQ_GOTO_3", "I_WQ_GOTO_4"):
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            if m.get("ok") and float(m.get("score") or 0) >= 0.78 and m.get("center"):
                panel = True
                out.setdefault("panel_hits", []).append({"aid": aid, "score": float(m.get("score") or 0)})
                break

        blob = ""
        hits = []
        wcls = {}
        try:
            full = self.ocr_locate_keyword(img, "", None)
            hits = [h for h in (full.get("hits") or []) if h.get("text")]
            blob = " ".join(str(h.get("text") or "") for h in hits)
            out["ocr_snip"] = blob[:220]
            # t87u_wq3: exploration chapter list shows 悬赏封印 sidebar stamps — not the board panel.
            # Require GOTO/TRACE assets (already set panel) OR 前往探索/领取 CTA / 追踪+悬赏 together.
            if ("前往探索" in blob) or ("领取" in blob and "悬赏" in blob) or ("悬赏" in blob and "追踪" in blob and "前往" in blob):
                panel = True
                self.daily_chain_entered = True
            elif ("悬赏封印" in blob) and page in ("page_main", "unknown"):
                # courtyard seal / board likely; assets may still miss
                panel = True
                self.daily_chain_entered = True
            from standalone.local_ocr import classify_wq_panel_text, classify_daily_chain_text, scrub_false_already_done
            wcls = classify_wq_panel_text(blob)
            dcls = classify_daily_chain_text(blob)
            reason = wcls.get("reason") or ""
            # never take WP already_bought from WQ refresh timer
            if dcls.get("reason") in ("already_done", "no_target", "completed") and not reason:
                reason = dcls["reason"]
            reason = scrub_false_already_done(reason, blob) if reason == "already_done" else reason
            out["wcls"] = {k: wcls.get(k) for k in ("reason", "has_claim", "has_goto", "incomplete", "panel")}
            # t87u_wq2: hard-stop only — do NOT stop on entered_panel before claim/goto
            if reason in ("already_done", "no_target", "completed") and panel:
                out["stop"] = True
                out["reason"] = reason
                out["via"] = "ocr_panel"
                return out
        except Exception as exc:
            out["ocr_err"] = f"{type(exc).__name__}: {exc}"

        if panel:
            # ---- OAS order: I_WQ_BOX / 领取 → GOTO / 前往 → 追踪 → honest stop ----
            claim_n = int(getattr(self, "_wq_claim_taps", 0) or 0)
            goto_n = int(getattr(self, "_wq_goto_taps", 0) or 0)
            trace_n = int(getattr(self, "_wq_trace_taps", 0) or 0)

            # 1) treasure box
            if claim_n < 3:
                try:
                    m = match_asset(img, "I_WQ_BOX")
                    if m.get("ok") and float(m.get("score") or 0) >= 0.70 and m.get("center"):
                        if _tap(*m["center"], "I_WQ_BOX"):
                            self._wq_claim_taps = claim_n + 1
                            out["reason"] = "claim_box"
                            return out
                except Exception:
                    pass
                # OCR 领取 (card claim stamp; mid panel, not top-bar / cancel)
                for h in hits:
                    t = str(h.get("text") or "")
                    if "领取" not in t:
                        continue
                    c = h.get("center")
                    if not c or len(c) < 2:
                        continue
                    cx, cy = int(c[0]), int(c[1])
                    if not (80 <= cx <= 1100 and 280 <= cy <= 560):
                        out.setdefault("actions", []).append({"reject_claim_xy": [cx, cy]})
                        continue
                    if _tap(cx, cy, "OCR:领取"):
                        self._wq_claim_taps = claim_n + 1
                        out["reason"] = "ocr_claim"
                        return out

            # 2) goto routes (templates then OCR)
            if goto_n < 1 and (wcls.get("incomplete") or wcls.get("has_goto")):
                for aid in ("I_WQ_GOTO_1", "I_WQ_GOTO_2", "I_WQ_GOTO_3", "I_WQ_GOTO_4"):
                    try:
                        m = match_asset(img, aid)
                    except Exception:
                        continue
                    if m.get("ok") and float(m.get("score") or 0) >= 0.78 and m.get("center"):
                        if _tap(*m["center"], aid):
                            self._wq_goto_taps = goto_n + 1
                            self._wq_fight_after_goto = True
                            self._wq_fight_idle = 0
                            out["reason"] = f"goto_{aid}"
                            out["via"] = "goto_continue_fight"  # t87u_wq3: do not stop; enter fight path
                            return out
                for kw in ("前往探索", "前往"):
                    try:
                        loc = self.ocr_locate_keyword(img, kw, None)
                    except Exception:
                        continue
                    if loc.get("ok") and loc.get("center"):
                        cx, cy = int(loc["center"][0]), int(loc["center"][1])
                        # right/bottom CTA; never 取消 (leftish mid)
                        if cx > 900 and cy > 550:
                            if _tap(cx, cy, f"OCR:{kw}"):
                                self._wq_goto_taps = goto_n + 1
                                self._wq_fight_after_goto = True
                                self._wq_fight_idle = 0
                                out["reason"] = f"ocr_{kw}"
                                out["via"] = "goto_continue_fight"  # t87u_wq3
                                return out

            # 3) enable 追踪 once if incomplete remain
            if trace_n < 1 and wcls.get("incomplete"):
                for aid, thr in (("I_WQ_TRACE_ENABLE", 0.72), ("I_WQ_TRACE_DISABLE", 0.85)):
                    # only tap ENABLE; DISABLE means already tracing
                    if aid != "I_WQ_TRACE_ENABLE":
                        continue
                    try:
                        m = match_asset(img, aid)
                    except Exception:
                        continue
                    if m.get("ok") and float(m.get("score") or 0) >= thr and m.get("center"):
                        cx, cy = m["center"]
                        if cx > 1000 and cy > 550:
                            if _tap(cx, cy, aid):
                                self._wq_trace_taps = trace_n + 1
                                out["reason"] = "trace_enable"
                                return out
                try:
                    loc = self.ocr_locate_keyword(img, "追踪", None)
                    if loc.get("ok") and loc.get("center"):
                        cx, cy = int(loc["center"][0]), int(loc["center"][1])
                        if cx > 1000 and cy > 580:
                            if _tap(cx, cy, "OCR:追踪"):
                                self._wq_trace_taps = trace_n + 1
                                out["reason"] = "ocr_trace"
                                return out
                except Exception:
                    pass

            # 4) honest stop after acting budget / nothing left to tap
            if not wcls.get("has_claim") and not wcls.get("incomplete") and not wcls.get("has_goto"):
                out["stop"] = True
                out["reason"] = "already_done"
                out["via"] = "panel_depth_done"
                out["claim_n"] = claim_n
                out["goto_n"] = goto_n
                return out
            if claim_n >= 3 and goto_n < 1 and not wcls.get("has_goto"):
                out["stop"] = True
                out["reason"] = "entered_panel"
                out["via"] = "panel_depth_done"
                out["claim_n"] = claim_n
                out["goto_n"] = goto_n
                return out
            # t87u_wq3: after goto, do not hard-stop here — fight path continues next tick
            if goto_n >= 1:
                self._wq_fight_after_goto = True
                out["reason"] = "goto_done_continue_fight"
                out["via"] = "panel_to_fight"
                out["goto_n"] = goto_n
                return out
            if getattr(self, "daily_chain_entered", False) and page not in ("page_chapter_select", "page_exploration", "page_exp_main"):
                out["stop"] = True
                out["reason"] = "entered_panel"
                out["via"] = "panel_no_action"
                return out

        # open seal on courtyard
        if page in ("page_main", "unknown") or (not panel):
            # t87u_OAS: courtyard entry = I_WQ_DONE when checked after completion,
            # else I_WQ_SEAL / CHERRY. Exploration still prefers DONE stamp first.
            # XY gate below keeps exploration-only FP stamps out of courtyard ROI.
            if page in ("page_exploration",):
                _seal_try = (("I_WQ_DONE", 0.88), ("I_WQ_SEAL", 0.70), ("I_WQ_SEAL_CHERRY", 0.70))
            else:
                _seal_try = (("I_WQ_DONE", 0.88), ("I_WQ_SEAL", 0.70), ("I_WQ_SEAL_CHERRY", 0.70))
            for aid, thr in _seal_try:
                try:
                    m = match_asset(img, aid)
                except Exception:
                    continue
                if m.get("ok") and float(m.get("score") or 0) >= thr and m.get("center"):
                    cx, cy = m["center"]
                    if not (160 <= cx <= 420 and 140 <= cy <= 360):
                        out.setdefault("actions", []).append({"reject_xy": [cx, cy], "aid": aid})
                        continue
                    if _tap(cx, cy, "seal" if aid == "I_WQ_SEAL" else aid):
                        out["reason"] = f"open_{aid}"
                        return out
            for kw in ("封印", "悬赏"):
                try:
                    loc = self.ocr_locate_keyword(img, kw, None)
                except Exception:
                    continue
                if loc.get("ok") and loc.get("center"):
                    cx, cy = loc["center"]
                    if 140 <= cy <= 400 and 120 <= cx <= 500:
                        if _tap(cx, cy, f"OCR:{kw}"):
                            out["reason"] = f"ocr_{kw}"
                            return out

        # if stuck on exploration, leave back to courtyard seal
        # t87u_wq3: never leave while post-goto fight path is active
        if page in ("page_exploration", "page_chapter_select") and not panel and not getattr(self, "_wq_fight_after_goto", False):
            for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_RED"):
                try:
                    m = match_asset(img, aid)
                except Exception:
                    continue
                if m.get("ok") and m.get("center") and m["center"][0] < 220:
                    if _tap(*m["center"], f"leave_exp:{aid}"):
                        out["reason"] = "leave_exploration"
                        return out
        return out


    def wp_shrine_depth_step(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT20_WP_DEPTH -- shrine buy-or-done. Never tap I_S_NEXT_PERIOD (黑蛋误跳)."""
        img = image if image is not None else self.screenshot()
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "page": page, "night20": True}
        if self.task != "WeeklyPurchase":
            return out
        from standalone.match import match_asset

        def _tap(cx, cy, tag):
            in_pink = hasattr(self, "PINK_OVERLAY_CLOSE_ROI") and self._in_rect((cx, cy), self.PINK_OVERLAY_CLOSE_ROI)
            in_tr = hasattr(self, "TOP_RIGHT_CLOSE_ROI") and self._in_rect((cx, cy), self.TOP_RIGHT_CLOSE_ROI)
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and not (in_pink or in_tr):
                out.setdefault("actions", []).append({"skip_sushi": True, "tag": tag})
                return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["acted"] = True
            out.setdefault("actions", []).append({"tap": tag, "center": [int(cx), int(cy)]})
            self.daily_chain_entered = True
            return True

        for aid, reason in (
            ("I_S_SOLD_BLACK_STAMP", "already_bought"),
            ("I_S_SOLD_BLACK_PRICE", "already_bought"),
        ):
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            if m.get("ok") and float(m.get("score") or 0) >= 0.80 and m.get("center"):
                out["stop"] = True
                out["reason"] = reason
                out["via"] = aid
                return out

        try:
            full = self.ocr_locate_keyword(img, "", None)
            blob = " ".join(str(h.get("text") or "") for h in (full.get("hits") or []) if h.get("text"))
            from standalone.local_ocr import classify_daily_chain_text
            dcls = classify_daily_chain_text(blob)
            if dcls.get("reason") in ("already_bought", "no_currency"):
                out["stop"] = True
                out["reason"] = dcls["reason"]
                out["ocr"] = blob[:180]
                return out
            if ("下期" in blob or "下次刷新" in blob or "已售" in blob) and (
                "黑蛋" in blob or "神龛" in blob or "商店" in blob
            ):
                out["stop"] = True
                out["reason"] = "already_bought"
                out["ocr"] = blob[:180]
                return out
        except Exception as exc:
            out["ocr_err"] = f"{type(exc).__name__}: {exc}"

        try:
            m = match_asset(img, "I_S_NEXT_PERIOD")
            if m.get("ok") and float(m.get("score") or 0) >= 0.85:
                out.setdefault("actions", []).append(
                    {"skip_next_period": True, "center": list(m.get("center") or [])}
                )
        except Exception:
            pass

        for aid in (
            "I_S_SUMMON_TO_SHRINE",
            "I_S_BLACK",
            "I_S_BUY_BLACK",
            "I_S_BUY_UP",
            "I_S_CONFIRM_BLACK",
            "I_S_TOKEN_PAY",
            "I_UI_CONFIRM_YES",
            "I_U_CONFIRM_SMALL",
        ):
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            thr = 0.78 if aid.startswith("I_S_") else 0.85
            if m.get("ok") and float(m.get("score") or 0) >= thr and m.get("center"):
                cx, cy = m["center"]
                if _tap(int(cx), int(cy), aid):
                    out["reason"] = f"tap_{aid}"
                    return out
        return out

    def daily_chain_ocr_step(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT19: OCR nav for CM/WT/WP/WQ when templates thin — no dead 寄 coords."""
        img = image if image is not None else self.screenshot()
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        task = self.task or ""
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "page": page, "task": task, "night19": True}
        if task not in ("CollectiveMissions", "WeeklyTrifles", "WeeklyPurchase", "WantedQuests"):
            return out

        def _tap(cx, cy, tag):
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and tag not in ("seal",):
                out.setdefault("actions", []).append({"skip_sushi": True, "tag": tag})
                return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["acted"] = True
            out.setdefault("actions", []).append({"tap": tag, "center": [int(cx), int(cy)]})
            return True

        # completion OCR blob
        full = self.ocr_locate_keyword(img, "", None)
        hits = [h for h in (full.get("hits") or []) if h.get("text")]
        blob = " ".join(str(h.get("text") or "") for h in hits)
        try:
            from standalone.local_ocr import classify_daily_chain_text, classify_completion_text
            dcls = classify_daily_chain_text(blob)
            ccls = classify_completion_text(blob)
        except Exception:
            dcls, ccls = {"reason": ""}, {"reason": ""}
        reason = dcls.get("reason") or ""
        # NIGHT19b_ZERO_DONE_FILTER
        cres = ccls.get("reason") or ""
        try:
            from standalone.local_ocr import scrub_false_already_done
            cres = scrub_false_already_done(cres, blob)
        except Exception:
            if cres == "already_done" and __import__('re').search(r"今日已完成[（(]\\s*0\\s*/", blob):
                cres = ""
        reason = reason or cres
        # NIGHT19c_FORCE_CM_ENTRY -- never stop already_done on 0/N; continue to taps
        if reason == "already_done":
            zero = bool(__import__("re").search(r"今日已完成[（(]\s*0\s*/", blob))
            if zero or (task in ("CollectiveMissions", "WeeklyTrifles") and "0/" in blob):
                reason = ""
        if task == "WeeklyPurchase" and reason in ("already_bought", "no_currency"):
            # NIGHT20_WP_NO_CURRENCY_STOP
            out["stop"] = True
            out["reason"] = reason
            return out
        if reason in ("already_done", "completed", "courtyard_drained") and task in (
            "CollectiveMissions", "WeeklyTrifles", "WantedQuests",
        ):
            # t87u-cmfix: guild banner 今日已完成(N/30) is 狩猎战, not CM panel done.
            # Only stop CM after real panel chrome / CM-specific finish keys.
            if task == "CollectiveMissions":
                cm_finish = any(k in blob for k in ("今日已提交", "已完成集体", "寮三十已满", "任务已完成"))
                guild_hunt_fp = ("狩猎战" in blob or "结界突破" in blob) and ("今日已完成" in blob)
                from standalone.match import match_asset as _ma
                chrome = False
                for _aid in ("I_CM_PRESENT", "I_CM_GET_REWARD", "I_CM_RECORDS", "I_CM_CLOSE", "I_CM_SWITCH"):
                    try:
                        _m = _ma(img, _aid)
                        if float(_m.get("score") or 0) >= 0.70 and _m.get("center"):
                            chrome = True
                            break
                    except Exception:
                        pass
                if guild_hunt_fp and not chrome and not cm_finish:
                    reason = ""  # scrub; continue entry
                elif chrome or cm_finish:
                    out["stop"] = True
                    out["reason"] = reason
                    return out
                else:
                    reason = ""  # not on panel yet
            elif getattr(self, "daily_chain_entered", False):
                out["stop"] = True
                out["reason"] = reason
                return out

        kw_map = {
            "CollectiveMissions": ("集体任务", "神社", "阴阳寮", "提交", "领取"),
            "WeeklyTrifles": ("摸鱼行动", "摸鱼", "阴阳寮", "领取"),
            "WeeklyPurchase": ("神龛", "商店", "黑蛋", "已购买", "售罄", "召唤"),
            "WantedQuests": ("封印", "悬赏", "前往探索", "已完成"),  # t87u-wq5: no bare 挑战 (自动挑战)
        }
        # NIGHT19c_WP_LEAVE_GUILD
        if task == "WeeklyPurchase" and page == "page_guild":
            for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK"):
                try:
                    from standalone.match import match_asset
                    m = match_asset(img, aid)
                except Exception:
                    continue
                if m.get("ok") and m.get("center") and m["center"][0] < 220:
                    if _tap(*m["center"], f"leave_guild:{aid}"):
                        out["reason"] = "leave_guild"
                        return out
            loc = self.ocr_locate_keyword(img, "庭院", None)
            if loc.get("ok") and loc.get("center"):
                if _tap(*loc["center"], "OCR:庭院"):
                    out["reason"] = "leave_guild_ocr"
                    return out
        # ocr_商店_summon -- summon chrome often misclassified page_battle
        if task == "WeeklyPurchase" and page in ("page_battle", "page_main", "unknown", "page_summon", "page_mall"):
            for kw in ("商店", "神龛"):
                loc = self.ocr_locate_keyword(img, kw, None)
                if loc.get("ok") and loc.get("center") and loc["center"][1] > 500:
                    if _tap(*loc["center"], f"OCR:{kw}"):
                        self.daily_chain_entered = True
                        out["reason"] = f"ocr_{kw}"
                        return out
        # prefer task-specific entry keywords first
        for kw in kw_map.get(task, ()):
            loc = self.ocr_locate_keyword(img, kw, None)
            if not loc.get("ok") or not loc.get("center"):
                continue
            cx, cy = loc["center"]
            # skip pure status OCR like 今日已完成 unless it's the stop path
            text = str(loc.get("text") or "")
            if kw in ("领取", "提交") and "今日已完成" in blob and "集体任务" in blob:
                continue
            if kw == "已购买" or kw == "售罄":
                out["stop"] = True
                out["reason"] = "already_bought"
                return out
            # NIGHT21_WQ_NO_PREMATURE_DONE -- require seal/panel entry first
            if kw == "已完成" and task == "WantedQuests":
                if getattr(self, "daily_chain_entered", False):
                    out["stop"] = True
                    out["reason"] = "already_done"
                    return out
                continue
            if _tap(cx, cy, f"OCR:{kw}"):
                self.daily_chain_entered = True
                out["reason"] = f"ocr_{kw}"
                return out

        # guild bottom 神社 for CM
        if task == "CollectiveMissions" and page == "page_guild":
            for aid in ("I_CM_CM", "I_CM_ENTRY_BANNER", "I_CM_SHRINE", "I_GUILD_TO_SHRIN"):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center"):
                    if _tap(*m["center"], aid):
                        self.daily_chain_entered = True
                        out["reason"] = aid
                        return out
        if task == "WeeklyTrifles" and page == "page_guild":
            try:
                m = match_asset(img, "I_WT_TOUCH_FISH")
                if m.get("ok") and m.get("center"):
                    if _tap(*m["center"], "I_WT_TOUCH_FISH"):
                        self.daily_chain_entered = True
                        out["reason"] = "I_WT_TOUCH_FISH"
                        return out
            except FileNotFoundError:
                pass
        if task == "WeeklyPurchase" and page == "page_main":
            try:
                m = match_asset(img, "I_MAIN_GOTO_SUMMON")
                if m.get("ok") and m.get("center"):
                    if _tap(*m["center"], "I_MAIN_GOTO_SUMMON"):
                        self.daily_chain_entered = True
                        out["reason"] = "I_MAIN_GOTO_SUMMON"
                        return out
            except FileNotFoundError:
                pass
        return out


    
    def ku_realm_harvest_step(self, image=None, *, do_tap: bool = True) -> dict:
        """t80u/t81u: on guild_realm collect ??????? (I_UTILIZE_EXP/I_KU_CARD_EXP) before foster."""
        from standalone.match import match_asset
        img = image if image is not None else self.screenshot()
        out = {"ok": True, "acted": False, "harvested": False, "reason": "", "t81u": True}
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        # only act on realm hub (or unknown with realm shin)
        on_realm = page in ("page_kekkai", "page_guild_realm")
        if not on_realm:
            try:
                if match_asset(img, "I_REALM_SHIN").get("ok"):
                    on_realm = True
            except Exception:
                pass
        if not on_realm:
            # still allow if card-top bubble templates match (page classifier lag)
            for _aid in ("I_UTILIZE_EXP", "I_KU_CARD_EXP"):
                try:
                    if match_asset(img, _aid).get("ok"):
                        on_realm = True
                        break
                except Exception:
                    pass
        if not on_realm:
            out["reason"] = "not_realm"
            return out
        for aid in ("I_UTILIZE_EXP", "I_KU_CARD_EXP"):  # t81u: card-top bubble ONLY ? not box_exp/ap jug
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            if not (m.get("ok") and m.get("center")):
                continue
            cx, cy = m["center"]
            if self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))):
                continue
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out.update({"acted": True, "harvested": True, "reason": f"tap_{aid}", "center": [int(cx), int(cy)], "aid": aid})
            self._ku_harvest_done = True
            self._ku_skip_prefer_once = True
            return out
        out["reason"] = "no_harvest_icon"
        self._ku_harvest_done = True  # honest: nothing to collect
        return out

    def detect_ku_already(self, image=None) -> dict:
        """NIGHT17: OCR 我的寄养 + timer => already_carded; 好友寄养+timer/name => hung."""
        img = image if image is not None else self.screenshot()
        loc_all = self.ocr_locate_keyword(img, "", None)
        hits = [h for h in (loc_all.get("hits") or []) if h.get("text")]
        blob = " ".join(str(h.get("text") or "") for h in hits)
        from standalone.local_ocr import classify_ku_foster_text, FOSTER_TIMER_RE
        cls = classify_ku_foster_text(blob)
        timers = []
        for h in hits:
            t = str(h.get("text") or "")
            m = FOSTER_TIMER_RE.search(t)
            if m:
                timers.append({"center": h.get("center"), "timer": m.group(1), "text": t})
        has_plus = any("可寄养式神" in str(h.get("text") or "") for h in hits)
        has_own = any("我的寄养" in str(h.get("text") or "") for h in hits)
        has_friend_lab = any("好友寄养" in str(h.get("text") or "") for h in hits)
        has_placeable = any("可放置" in str(h.get("text") or "") for h in hits)
        reason = ""
        if timers and has_own and not has_plus and not has_placeable:
            reason = "already_carded"
        elif timers and (has_friend_lab or has_own) and not has_plus and not has_placeable:
            # hung card showing under friend foster (name+timer) or own
            reason = "hung" if has_friend_lab and not has_own else ("already_carded" if has_own else "hung")
            if has_friend_lab and any(
                "tomoe" in str(h.get("text") or "").lower()
                or (h.get("center") and h["center"][1] < 160 and h["center"][0] > 850
                    and not any(x in str(h.get("text") or "") for x in ("寄养", "式神", "好友", "记录", "可")))
                for h in hits
            ):
                reason = "hung"
        elif cls.get("reason") in ("already_carded", "hung"):
            reason = cls["reason"]
        return {
            "ok": True,
            "reason": reason,
            "timers": timers,
            "has_plus": has_plus,
            "has_own": has_own,
            "has_placeable": has_placeable,
            "hits": [{"text": h.get("text"), "center": h.get("center")} for h in hits[:40]],
            "cls": cls,
            "night17": True,
        }

    def ku_friend_foster_step(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT17 reusable: 可寄养式神→friend→进入结界→底栏式神→金色确定 (OCR locate, no dead 寄)."""
        img = image if image is not None else self.screenshot()
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "page": page, "actions": [], "night17": True}

        already = self.detect_ku_already(img)
        if already.get("reason") in ("already_carded", "hung") and not already.get("has_plus") and not already.get("has_placeable"):
            out["stop"] = True
            out["reason"] = already["reason"]
            out["already"] = already
            self.ku_done_reason = already["reason"]
            return out

        def _tap(cx, cy, tag):
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and tag not in ("friend_plus", "gold_confirm"):
                # allow friend_plus near top-right label; sushi avoid is top-leftish
                if not (tag == "friend_plus" and cx > 1000):
                    out["actions"].append({"skip_sushi": True, "tag": tag, "center": [cx, cy]})
                    return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["acted"] = True
            out["actions"].append({"tap": tag, "center": [int(cx), int(cy)]})
            return True

        # confirm dialog first
        for aid in ("I_KU_GOLD_CONFIRM", "I_U_CONFIRM_SMALL", "I_UI_CONFIRM_YES", "I_U_CONFIRM_ALTERNATE"):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center") and m["center"][1] > 300:
                if _tap(*m["center"], f"confirm:{aid}"):
                    self.ku_confirm_click = int(self.ku_confirm_click or 0) + 1
                    self.ku_friend_path_used = True
                    out["reason"] = "ku_confirm_tap"
                    return out
        loc = self.ocr_locate_keyword(img, "确定", None)
        if loc.get("ok") and loc.get("center") and loc["center"][1] > 300:
            # prefer lower-right 确定 over title 确认
            if _tap(*loc["center"], "OCR:确定"):
                self.ku_confirm_click = int(self.ku_confirm_click or 0) + 1
                self.ku_friend_path_used = True
                out["reason"] = "ku_confirm_ocr"
                return out

        # friend realm empty: 可放置式神寄养 → bottom bar shikigami
        loc_place = self.ocr_locate_keyword(img, "可放置", None)
        loc_enter_done = self.ocr_locate_keyword(img, "的结界", None)
        if loc_place.get("ok") or (loc_enter_done.get("ok") and page in ("page_growth", "page_guild_realm_growth", "unknown")):
            # bottom foster list strip — not the 寄 glyph; first card ~y=620
            if int(self.ku_bottom_shiki_click or 0) < 3:
                bx, by = 215, 620
                if _tap(bx, by, "bottom_shiki"):
                    self.ku_bottom_shiki_click = int(self.ku_bottom_shiki_click or 0) + 1
                    self.ku_place_add = int(self.ku_place_add or 0) + 1
                    self.ku_friend_path_used = True
                    out["reason"] = "ku_bottom_shiki"
                    return out

        # friend picker: tap friend then 进入结界
        loc_enter = self.ocr_locate_keyword(img, "进入结界", None)
        loc_hint = self.ocr_locate_keyword(img, "进入好友结界", None)
        if loc_enter.get("ok") or loc_hint.get("ok"):
            if int(self.ku_friend_enter_click or 0) == 0 or not loc_enter.get("ok"):
                # select a friend on left list via OCR (exclude tabs)
                full = self.ocr_locate_keyword(img, "", None)
                friends = []
                for h in (full.get("hits") or []):
                    t = str(h.get("text") or "")
                    c = h.get("center") or [0, 0]
                    if not (100 < c[1] < 520 and c[0] < 520):
                        continue
                    if t in ("好友", "跨区", "全部", "结界卡", "寄养") or "寄养" in t or "式神" in t or t.startswith("进入"):
                        continue
                    if len(t) >= 1:
                        friends.append(h)
                if friends and int(self.ku_friend_enter_click or 0) == 0:
                    h0 = friends[0]
                    if _tap(*h0["center"], f"friend:{h0.get('text')}"):
                        self.ku_friend_path_used = True
                        out["reason"] = "ku_friend_select"
                        # fall through same tick only if enter also visible after — else return
                        return out
            if loc_enter.get("ok") and loc_enter.get("center"):
                if _tap(*loc_enter["center"], "OCR:进入结界"):
                    self.ku_friend_enter_click = int(self.ku_friend_enter_click or 0) + 1
                    self.ku_enter_click = int(self.ku_enter_click or 0) + 1
                    self.ku_friend_path_used = True
                    out["reason"] = "ku_enter_friend_realm"
                    return out

        # growth hub: tap 可寄养式神 / UTILIZE_ADD top-right +
        loc_plus = self.ocr_locate_keyword(img, "可寄养式神", None)
        if loc_plus.get("ok") and loc_plus.get("center"):
            cx, cy = loc_plus["center"]
            # label sits above + lantern — nudge down toward +
            tap_c = (cx + 40, cy + 55)
            try:
                m = match_asset(img, "I_UTILIZE_ADD")
                if m.get("ok") and m.get("center") and m["center"][1] < 160:
                    tap_c = tuple(m["center"])
            except FileNotFoundError:
                pass
            if int(self.ku_friend_plus_click or 0) < 2:
                if _tap(*tap_c, "friend_plus"):
                    self.ku_friend_plus_click = int(self.ku_friend_plus_click or 0) + 1
                    self.ku_place_add = int(self.ku_place_add or 0) + 1
                    self.ku_friend_path_used = True
                    self.ku_last_aid = "I_UTILIZE_ADD"
                    self.ku_same_aid_streak = int(self.ku_same_aid_streak or 0) + 1
                    out["reason"] = "ku_friend_plus"
                    return out

        # realm hub: OCR 式神育成
        if page in ("page_kekkai", "page_guild_realm", "unknown"):
            for kw in ("式神育成", "育成"):
                loc = self.ocr_locate_keyword(img, kw, None)
                if loc.get("ok") and loc.get("center"):
                    if _tap(*loc["center"], f"OCR:{kw}"):
                        self.ku_enter_click = int(self.ku_enter_click or 0) + 1
                        out["reason"] = "ku_growth_entry"
                        return out
            try:
                m = match_asset(img, "I_OCR_SHIKI_GROWTH")
                if m.get("ok") and m.get("center"):
                    if _tap(*m["center"], "I_OCR_SHIKI_GROWTH"):
                        self.ku_enter_click = int(self.ku_enter_click or 0) + 1
                        out["reason"] = "ku_growth_tpl"
                        return out
            except FileNotFoundError:
                pass

        # guild: OCR 结界 bottom tab
        if page == "page_guild":
            full = self.ocr_locate_keyword(img, "结界", None)
            if full.get("ok") and full.get("center") and full["center"][1] > 500:
                if _tap(*full["center"], "OCR:结界"):
                    self.ku_enter_click = int(self.ku_enter_click or 0) + 1
                    out["reason"] = "ku_guild_realm_ocr"
                    return out

        out["reason"] = "ku_friend_idle"
        return out


    def detect_ku_place(self, image=None) -> dict:
        """NIGHT16_DETECT_KU_PLACE -- page-gated empty/寄/智能放入/hung/already_carded."""
        img = image if image is not None else self.screenshot()
        from standalone.local_ocr import classify_ku_foster_text, ocr_rgb_tiled
        import cv2
        gate = self.ku_page_ok(img)
        page = gate.get("page")
        texts = []
        best = {"reason": "", "placeable": False, "timer": None}
        if self._ocr is None:
            from standalone.local_ocr import LocalOcrReader
            self._ocr = LocalOcrReader(threads=2)
        rois = (
            ("foster_top", (700, 0, 500, 120)),
            ("foster_mid", (400, 80, 480, 100)),
            ("title", (60, 8, 400, 56)),
            ("smart_right", (1080, 450, 180, 160)),
            ("center_dlg", (300, 120, 680, 420)),
        )
        for name, roi in rois:
            try:
                x, y, w, h = [int(v) for v in roi]
                rgb = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
                tiled = ocr_rgb_tiled(self._ocr, rgb)
            except Exception as exc:
                texts.append({"roi": name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            text = (tiled.get("text") or "") if isinstance(tiled, dict) else ""
            cls = classify_ku_foster_text(text)
            # also map smart fill / growth
            if "智能放入" in text:
                cls = dict(cls)
                cls["reason"] = cls.get("reason") or "ku_smart_fill"
            if "确认寄养" in text or "所选式神" in text:
                cls = dict(cls)
                cls["reason"] = "ku_friend_foster"
                cls["dialog"] = True
            texts.append({"roi": name, "text": text, "cls": cls})
            if cls.get("placeable") or cls.get("reason") == "ku_smart_fill":
                best = cls
            elif cls.get("reason") == "hung" and not best.get("reason"):
                best = cls
            elif cls.get("reason") and not best.get("reason"):
                best = cls
        matches = {}
        for aid in (
            "I_U_EMPTY_CARD", "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
            "I_U_ADD_1", "I_U_ADD_2", "I_UTILIZE_ADD", "I_AUTO_FILL",
            "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3",
            "I_RS_NO_ADD", "I_RS_N", "I_U_ENTER_REALM", "I_RS_RECORDS_SHIKI",
            "I_REALM_SHIN", "I_KU_GUILD_REALM",
        ):
            try:
                matches[aid] = match_asset(img, aid)
            except FileNotFoundError:
                matches[aid] = {"ok": False, "error": "missing"}
            except Exception as exc:
                matches[aid] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        # page-gate EMPTY and DETECT_EMPTY
        if not gate.get("ok"):
            for aid in ("I_U_EMPTY_CARD", "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3",
                        "I_U_ADD_1", "I_U_ADD_2", "I_UTILIZE_ADD", "I_AUTO_FILL"):
                if (matches.get(aid) or {}).get("ok"):
                    matches[aid] = dict(matches[aid])
                    matches[aid]["ok"] = False
                    matches[aid]["night16_page_gate"] = True
                    matches[aid]["page"] = page
        # NIGHT16b: EMPTY_CARD invalid on own realm hub / growth (utilize-list only)
        if page not in ("page_guild_realm_utilize", "page_kekkai_utilize"):
            if (matches.get("I_U_EMPTY_CARD") or {}).get("ok"):
                matches["I_U_EMPTY_CARD"] = dict(matches["I_U_EMPTY_CARD"])
                matches["I_U_EMPTY_CARD"]["ok"] = False
                matches["I_U_EMPTY_CARD"]["night16b_realm_hub_gate"] = True
        empty_card = bool((matches.get("I_U_EMPTY_CARD") or {}).get("ok")) and gate.get("ok")
        has_slot = any((matches.get(a) or {}).get("ok") for a in (
            "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2",
            "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3", "I_RS_NO_ADD",
        )) and gate.get("ok")
        auto = bool((matches.get("I_AUTO_FILL") or {}).get("ok")) and gate.get("ok")
        confirm = any((matches.get(a) or {}).get("ok") for a in (
            "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
        ))
        reason = best.get("reason") or ""
        if reason == "hung" or best.get("timer"):
            stop_reason = "hung"
        elif reason == "ku_already_carded" and not has_slot:
            stop_reason = "already_carded"
        elif auto and has_slot:
            stop_reason = "ku_smart_ready"
        elif has_slot:
            stop_reason = "ku_has_slot"
        elif confirm and (self.ku_place_add > 0 or self.ku_auto_fill_click > 0):
            stop_reason = "ku_confirm_ready"
        elif empty_card and gate.get("ok") and not has_slot and page in (
            "page_guild_realm_utilize", "page_kekkai_utilize",
        ):
            # NIGHT16b: EMPTY_CARD => no_cards ONLY on utilize friend list (live.py contract)
            stop_reason = "no_cards"
        elif gate.get("ok") and (self.ku_confirm_click > 0 or self.ku_auto_fill_click > 0) and not has_slot:
            # after place, ADD gone => hung/already
            stop_reason = "hung" if self.ku_auto_fill_click or self.ku_confirm_click else "already_carded"
        elif gate.get("ok") and not has_slot and not auto and page in (
            "page_growth", "page_guild_realm_growth",
        ) and (self.ku_enter_click > 0 or self.ku_place_add > 0 or self.ku_auto_fill_click > 0):
            # NIGHT16b: already/hung only after growth entry attempts
            if best.get("timer"):
                stop_reason = "hung"
            else:
                stop_reason = "already_carded"
        else:
            stop_reason = reason or ""
        # NIGHT17_DETECT_ALREADY -- det OCR 我的寄养+timer / hung card overrides thrash
        try:
            already = self.detect_ku_already(img)
            if already.get("reason") in ("already_carded", "hung") and not already.get("has_plus") and not already.get("has_placeable"):
                stop_reason = already["reason"]
                has_slot = False if not already.get("has_plus") else has_slot
                best = dict(best)
                best["night17_already"] = already.get("reason")
                best["timers"] = already.get("timers")
        except Exception as exc:
            texts.append({"roi": "night17_already", "error": f"{type(exc).__name__}: {exc}"})
        # friend plus counts as has_slot
        try:
            if self.ocr_locate_keyword(img, "可寄养式神", None).get("ok"):
                has_slot = True
                if stop_reason in ("already_carded", "hung", "no_cards"):
                    stop_reason = "ku_has_slot"
        except Exception:
            pass
        return {
            "ok": True,
            "reason": stop_reason,
            "ocr": best,
            "texts": texts,
            "matches": {k: {"ok": v.get("ok"), "score": v.get("score"), "center": v.get("center"),
                            "gated": v.get("night16_page_gate")} for k, v in matches.items()},
            "gate": {"ok": gate.get("ok"), "page": page, "why": gate.get("why")},
            "has_slot": has_slot,
            "auto_fill": auto,
            "confirm": confirm,
            "oas_imported": False,
            "night16": True,
            "night17": True,
        }

    PAGE_ASSETS = {
        "page_main": "I_CHECK_MAIN",
        "page_town": "I_CHECK_TOWN",
        "page_exploration": "I_CHECK_EXPLORATION",
        "page_guild": "I_CHECK_GUILD",
        "page_daily": "I_CHECK_DAILY",
        "page_demon": "I_CHECK_DEMON_ENCOUNTER",
        "page_hunt": "I_CHECK_HUNT",
        # NIGHT13_PAGE_COURTYARD
        "page_courtyard_affairs": "I_CHECK_COURTYARD_AFFAIRS",
        "page_kekkai_toppa": "I_TOPPA_RECORD",
        "page_realm_raid": "I_REALM_RAID",
    }

    def detect_battle(self, image=None) -> dict:
        """Match local GeneralBattle templates; no OAS RuleImage."""
        img = image if image is not None else self.screenshot()
        ids = list(prefer.PREPARE_ASSETS) + list(prefer.BATTLE_ASSETS) + [
            "I_WIN", "I_REWARD", "I_EXIT_DIALOG_NEW", "I_EXIT_ENSURE_NEW",
            "I_FALSE", "I_UI_CANCEL",
        ]
        matches = {}
        best_score = 0.0
        for aid in ids:
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            matches[aid] = {"ok": m.get("ok"), "score": m.get("score"), "center": m.get("center")}
            if m.get("ok") and float(m.get("score") or 0) > best_score:
                best_score = float(m["score"])
        page = prefer.classify_battle_page(matches)
        # t86u_HUNT_NETHER: classify start-round dialog BEFORE exit_dialog heuristic
        nw_start = False
        for aid in prefer.NETHERWORLD_START_Q_ASSETS:
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            matches[aid] = {"ok": m.get("ok"), "score": m.get("score"), "center": m.get("center")}
            if m.get("ok"):
                nw_start = True
        if not nw_start:
            for aid in prefer.NETHERWORLD_START_CONFIRM_ASSETS:
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                matches[aid] = {"ok": m.get("ok"), "score": m.get("score"), "center": m.get("center")}
                # confirm alone is weak; still prefer OCR in confirm_netherworld_start
        exit_vis = False
        for aid in prefer.EXIT_DIALOG_ASSETS:
            if (matches.get(aid) or {}).get("ok"):
                exit_vis = True
                break
        if not exit_vis and not nw_start:
            exit_vis = prefer.exit_dialog_color_heuristic(img)
        # Standing rule: NETHERWORLD_START_QUESTION ≠ mid-battle exit
        if nw_start:
            exit_vis = False
        out = {
            "page": page,
            "score": best_score,
            "matches": matches,
            "exit_dialog": bool(exit_vis),
            "netherworld_start_question": bool(nw_start),
            "oas_imported": False,
        }
        self._emit(kind="battle_detect", **{k: out[k] for k in ("page", "score", "exit_dialog", "netherworld_start_question")})
        return out

    def ocr_roi(self, image, roi) -> dict:
        """Wire standalone.local_ocr for completion / prepare text (no RuleOcr)."""
        x, y, w, h = [int(v) for v in roi]
        rgb = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        if self._ocr is None:
            from standalone.local_ocr import LocalOcrReader
            self._ocr = LocalOcrReader(threads=2)
        try:
            hit = self._ocr(rgb)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if hit is None:
            return {"ok": False, "text": None, "confidence": None}
        text, conf = hit
        return {"ok": True, "text": text, "confidence": conf}

    def ocr_prepare_hint(self, image=None) -> dict:
        img = image if image is not None else self.screenshot()
        # O_BATTLE_PREPARE ROI from GeneralBattle assets
        return self.ocr_roi(img, (1122, 546, 92, 51))

    def ocr_battle_auto_hint(self, image=None) -> dict:
        img = image if image is not None else self.screenshot()
        return self.ocr_roi(img, (37, 642, 51, 36))

    def prefer_list(self, page: Optional[str] = None) -> list[str]:
        return prefer.prefer_for(self.task, page)

    def should_stop(self, page: Optional[str]) -> tuple[bool, str]:
        return prefer.stop_on_battle(
            self.task,
            page,
            prepare_clicked=self.prepare_clicked,
            env_stop=os.environ.get("TOMOE_STOP_ON_BATTLE", "1"),
        )

    def confirm_netherworld_start(self, image=None, *, do_tap: bool = True) -> dict:
        """t86u_HUNT_NETHER: 「是否要从N轮开始挑战」→ RIGHT golden 确定 (OAS I_NW_START_CONFIRM).

        Never tap left 取消 / CANCEL_COORDS / exit-cancel path.
        """
        img = image if image is not None else self.screenshot()
        blob = ""
        try:
            full = self.ocr_locate_keyword(img, "", None)
            blob = " ".join(str(h.get("text") or "") for h in (full.get("hits") or []) if h.get("text"))
        except Exception:
            blob = ""
        tapped = None
        source = None
        # Template confirm (right golden 确定)
        for aid in prefer.NETHERWORLD_START_CONFIRM_ASSETS:
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center"):
                cx, cy = m["center"]
                # Safety: must be right-side confirm, never left cancel zone
                if int(cx) < 600:
                    continue
                source = aid
                if do_tap and not self.read_only:
                    self.tap_xy(int(cx), int(cy))
                    tapped = [int(cx), int(cy)]
                break
        # OCR 确定 on the right
        if tapped is None and prefer.ocr_netherworld_start_hint(blob) == "confirm_required":
            try:
                loc = self.ocr_locate_keyword(img, "确定", None)
                if loc.get("ok") and loc.get("center"):
                    cx, cy = loc["center"]
                    if int(cx) >= 600:
                        source = "OCR:确定"
                        if do_tap and not self.read_only:
                            self.tap_xy(int(cx), int(cy))
                            tapped = [int(cx), int(cy)]
            except Exception:
                pass
        # OAS C_NW_START_CONFIRM coord fallback (right only)
        if tapped is None and (
            prefer.ocr_netherworld_start_hint(blob) == "confirm_required"
            or prefer.must_confirm_netherworld_start(blob)
        ):
            for x, y in prefer.NW_START_CONFIRM_COORDS:
                if int(x) < 600:
                    continue
                source = f"coord_{x}_{y}"
                if do_tap and not self.read_only:
                    self.tap_xy(int(x), int(y))
                    tapped = [int(x), int(y)]
                break
        return {
            "ok": tapped is not None,
            "tapped": tapped,
            "source": source,
            "blob_hint": prefer.ocr_netherworld_start_hint(blob),
            "kind": "netherworld_start_confirm",
        }

    def tap_hunt_nether_challenge(self, image=None, *, do_tap: bool = True) -> dict:
        """t86u_HUNT_NETHER: detail page bottom-LEFT golden 「挑战」 (OAS I_NW_CHALLAGE).

        Never empty/generic confirm coords (e.g. xy_exit_confirm 775,404).
        """
        img = image if image is not None else self.screenshot()
        tapped = None
        source = None
        try:
            m = match_asset(img, "I_NW_CHALLAGE")
        except FileNotFoundError:
            m = {}
        if m.get("ok") and m.get("center"):
            cx, cy = m["center"]
            # bottom-leftish challenge (OAS roi ~306,590)
            if int(cx) <= 700 and int(cy) >= 500:
                source = "I_NW_CHALLAGE"
                if do_tap and not self.read_only:
                    self.tap_xy(int(cx), int(cy))
                    tapped = [int(cx), int(cy)]
        if tapped is None:
            # OCR exact 挑战 in bottom-left band
            try:
                full = self.ocr_locate_keyword(img, "挑战", None)
                for h in (full.get("hits") or []):
                    if str(h.get("text") or "").strip() != "挑战":
                        continue
                    c = h.get("center")
                    if not c:
                        continue
                    cx, cy = int(c[0]), int(c[1])
                    if cx <= 700 and cy >= 520:
                        source = "OCR:挑战"
                        if do_tap and not self.read_only:
                            self.tap_xy(cx, cy)
                            tapped = [cx, cy]
                        break
            except Exception:
                pass
        if tapped is None:
            for x, y in prefer.NW_CHALLAGE_COORDS:
                if int(x) > 700 or int(y) < 500:
                    continue
                source = f"coord_{x}_{y}"
                if do_tap and not self.read_only:
                    self.tap_xy(int(x), int(y))
                    tapped = [int(x), int(y)]
                break
        return {
            "ok": tapped is not None,
            "tapped": tapped,
            "source": source,
            "kind": "hunt_nether_challenge",
        }

    def cancel_exit_dialog(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT_NOV8J: always 取消 on 「确认退出战斗吗」; never 确定 / CONFIRM_LEAVE.

        Mid-battle AND prepare exit dialogs share the same copy. Runner policy is
        cancel-only. Leave-after-prepare-stop via 确定 is ad-hoc/script-only and
        must not live here.
        t86u: 「是否要从N轮开始挑战」 is NOT this dialog — refuse and let
        confirm_netherworld_start handle right 确定.
        """
        img = image if image is not None else self.screenshot()
        tapped = None
        source = None
        blob = ""
        try:
            full = self.ocr_locate_keyword(img, "", None)
            blob = " ".join(str(h.get("text") or "") for h in (full.get("hits") or []) if h.get("text"))
        except Exception:
            blob = ""
        # Standing rule: never cancel the netherworld start-round question.
        if prefer.ocr_netherworld_start_hint(blob) == "confirm_required":
            return {
                "ok": False,
                "tapped": None,
                "source": None,
                "refused": "netherworld_start_question",
                "blob_hint": "confirm_required",
            }
        try:
            mq = match_asset(img, "I_NW_START_Q")
            if mq.get("ok"):
                return {
                    "ok": False,
                    "tapped": None,
                    "source": None,
                    "refused": "I_NW_START_Q",
                    "blob_hint": prefer.ocr_netherworld_start_hint(blob),
                }
        except FileNotFoundError:
            pass
        # Never tap 确定 / confirm-leave assets even if matched.
        for aid in prefer.CANCEL_ASSETS:
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center"):
                source = aid
                if do_tap and not self.read_only:
                    cx, cy = m["center"]
                    self.tap_xy(cx, cy)
                    tapped = [cx, cy]
                break
        # OCR 取消 (left); explicitly skip 确定
        if tapped is None and prefer.ocr_exit_cancel_hint(blob) == "cancel_required":
            try:
                loc = self.ocr_locate_keyword(img, "取消", None)
                if loc.get("ok") and loc.get("center"):
                    cx, cy = loc["center"]
                    # 取消 is leftish; reject if near prepare drum / right confirm
                    if cx < 700 and not (cx > 1000 and cy > 500):
                        source = "OCR:取消"
                        if do_tap and not self.read_only:
                            self.tap_xy(int(cx), int(cy))
                            tapped = [int(cx), int(cy)]
            except Exception:
                pass
        # NIGHT8_CANCEL_NO_BLIND / t87u_AB: coord fallback only when OCR says
        # 确认退出战斗吗 OR an EXIT_DIALOG asset matched — never color-only
        # (chapter_select / explore FP exit_dialog was tapping 取消 at 479,431).
        dialog_asset = False
        if tapped is None:
            for aid in prefer.EXIT_DIALOG_ASSETS:
                try:
                    md = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if md.get("ok"):
                    dialog_asset = True
                    break
        if tapped is None and (
            prefer.ocr_exit_cancel_hint(blob) == "cancel_required" or dialog_asset
        ) and prefer.exit_dialog_color_heuristic(img):
            for x, y in prefer.CANCEL_COORDS:
                source = f"coord_{x}_{y}"
                if do_tap and not self.read_only:
                    self.tap_xy(x, y)
                    tapped = [x, y]
                break
        out = {"ok": tapped is not None or source is not None, "tapped": tapped, "source": source,
               "never_confirm_leave": True, "dialog_hint": prefer.ocr_exit_cancel_hint(blob) or "",
               "nov8j": True}
        self._emit(kind="exit_cancel", **out)
        return out

    def tap_prepare(self, image=None, *, do_tap: bool = True) -> dict:
        # t87u_wq5d: asset hit records intent (tapped+prepare_clicked) even in read_only;
        # do not fall through to PREPARE_COORDS after a real drum match.
        img = image if image is not None else self.screenshot()
        tapped = None
        source = None
        for aid in ("I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK"):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center"):
                source = aid
                cx, cy = int(m["center"][0]), int(m["center"][1])
                if do_tap and not self.read_only:
                    self.tap_xy(cx, cy)
                if do_tap:
                    tapped = [cx, cy]
                    self.prepare_clicked = True
                break
        if tapped is None and source is None:
            for x, y in prefer.PREPARE_COORDS:
                source = f"coord_{x}_{y}"
                if do_tap and not self.read_only:
                    self.tap_xy(x, y)
                if do_tap:
                    tapped = [x, y]
                    self.prepare_clicked = True
                break
        out = {"ok": tapped is not None, "tapped": tapped, "source": source,
               "prepare_clicked": self.prepare_clicked}
        self._emit(kind="prepare_tap", **out)
        return out

    def step_match_tap(
        self,
        match_asset_id: str = "auto",
        *,
        do_tap: bool = True,
        threshold: float = None,
    ) -> dict:
        """One smoke step: capture -> match asset -> optional tap at match center -> recapture."""
        before = self.screenshot()
        page_before = self.guess_page(before)
        if match_asset_id in (None, "", "auto"):
            match_asset_id = self.PAGE_ASSETS.get(page_before.get("page"), "I_CHECK_MAIN")
        m = self.match(match_asset_id, before, threshold=threshold)
        tapped = None
        if do_tap and m.get("ok") and m.get("center"):
            cx, cy = m["center"]
            self.tap_xy(cx, cy)
            tapped = [cx, cy]
            time.sleep(0.45)
        after = self.screenshot()
        m2 = self.match(match_asset_id, after, threshold=threshold)
        page = self.guess_page(after)
        return {
            "profile": self.profile_name,
            "serial": self._dev().serial,
            "match_asset": match_asset_id,
            "page_before": page_before,
            "before": {"ok": m.get("ok"), "score": m.get("score"), "xy": m.get("xy"), "center": m.get("center")},
            "tapped": tapped,
            "after": {"ok": m2.get("ok"), "score": m2.get("score"), "xy": m2.get("xy"), "center": m2.get("center")},
            "page_after": page,
            "oas_imported": False,
            "backend": "standalone",
        }


    def swipe_named(self, swipe_id: str) -> dict:
        """Execute coordinate swipe from play manifest swipes (chapter/map)."""
        man_path = Path(__file__).resolve().parent / "assets" / "play" / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        spec = (man.get("swipes") or {}).get(swipe_id)
        if not spec:
            return {"ok": False, "error": f"unknown_swipe:{swipe_id}"}
        x1, y1 = spec["from"]
        x2, y2 = spec["to"]
        dur = int(spec.get("duration_ms") or 450)
        if self.read_only:
            out = {"ok": True, "swiped": False, "read_only": True, "swipe_id": swipe_id,
                   "from": [x1, y1], "to": [x2, y2], "duration_ms": dur}
        else:
            self._dev().swipe(x1, y1, x2, y2, dur)
            out = {"ok": True, "swiped": True, "swipe_id": swipe_id,
                   "from": [x1, y1], "to": [x2, y2], "duration_ms": dur}
        self._emit(kind="swipe", **out)
        return out


    # NIGHT9_CHAPTER -- OAS O_E_EXPLORATION_LEVEL_NUMBER ROI + S_SWIPE_LEVEL_*
    CHAPTER_LIST_ROI = (1065, 203, 124, 352)

    def detect_chapters(self, image=None) -> dict:
        """OCR exploration chapter list; return indices/labels + page hint."""
        from standalone.local_ocr import (
            LocalOcrReader, ocr_rgb_tiled, parse_chapter_title, classify_completion_text,
        )
        img = image if image is not None else self.screenshot()
        if self._ocr is None:
            self._ocr = LocalOcrReader(threads=2)
        x, y, w, h = [int(v) for v in self.CHAPTER_LIST_ROI]
        H, W = img.shape[:2]
        x2, y2 = min(W, x + w), min(H, y + h)
        crop = img[y:y2, x:x2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tiled = ocr_rgb_tiled(self._ocr, rgb, tile_h=80)
        chapters = []
        seen = set()
        for tile in (tiled.get("tiles") or []):
            t = tile.get("text") or ""
            ch = parse_chapter_title(t)
            if not ch.get("ok"):
                continue
            idx = ch["index"]
            if idx in seen:
                continue
            seen.add(idx)
            # map tile y0 inside ROI -> absolute tap
            ty = int(tile.get("y0") or 0)
            tap_y = y + ty + 28
            tap_x = x + max(40, w // 2)
            chapters.append({
                "index": idx,
                "label": ch.get("label"),
                "raw": ch.get("raw") or t,
                "tap": [tap_x, tap_y],
                "confidence": tile.get("confidence"),
                "y0": ty,
            })
        # strip rescans for missed tiles (stabilize)
        if len(chapters) < 2:
            for yy in range(160, 560, 40):
                strip = img[yy:yy + 48, 1040:min(W, 1260)]
                if strip.size == 0:
                    continue
                hit = ocr_rgb_tiled(self._ocr, cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
                t = hit.get("text") or ""
                ch = parse_chapter_title(t)
                if not ch.get("ok"):
                    continue
                idx = ch["index"]
                if idx in seen:
                    continue
                seen.add(idx)
                chapters.append({
                    "index": idx,
                    "label": ch.get("label"),
                    "raw": ch.get("raw") or t,
                    "tap": [1120, yy + 24],
                    "confidence": hit.get("confidence"),
                    "y0": yy - y,
                    "via": "strip",
                })
        chapters.sort(key=lambda c: c["index"])
        click = None
        try:
            click = match_asset(img, "I_E_EXPLORATION_CLICK")
        except FileNotFoundError:
            click = {"ok": False}
        open_m = None
        try:
            open_m = match_asset(img, "I_E_EXPLORATION_OPEN")
        except FileNotFoundError:
            open_m = {"ok": False}
        page_chapter = bool(chapters) and (
            bool((click or {}).get("ok")) or bool((open_m or {}).get("ok"))
            or len(chapters) >= 2
        )
        out = {
            "ok": bool(chapters),
            "chapters": chapters,
            "min_index": chapters[0]["index"] if chapters else None,
            "max_index": chapters[-1]["index"] if chapters else None,
            "roi": list(self.CHAPTER_LIST_ROI),
            "roi_text": tiled.get("text"),
            "click": {"ok": bool((click or {}).get("ok")), "score": (click or {}).get("score"),
                      "center": (click or {}).get("center")},
            "open": {"ok": bool((open_m or {}).get("ok")), "score": (open_m or {}).get("score"),
                     "center": (open_m or {}).get("center")},
            "page_chapter_select": page_chapter,
            "oas_imported": False,
        }
        self._emit(kind="chapters", count=len(chapters),
                   min_index=out["min_index"], max_index=out["max_index"],
                   page_chapter_select=page_chapter)
        return out



    def open_chapter_explore(self, *, max_wait: float = 8.0, do_tap: bool = True) -> dict:
        """NIGHT12: tap CLICK/OPEN then wait through loading splash until map/battle.

        Loading splash false-fires page_main; do not treat as abort. On map, prefer
        BOSS/NORMAL (soul-stack-safe) or I_E_CHALLENGE_START before returning.
        """
        log = []
        img = self.screenshot()
        t0 = time.time()
        opened = False
        for aid in ("I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN"):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center") and do_tap and not self.read_only:
                self.tap_xy(*m["center"])
                opened = True
                log.append({"tap": aid, "center": m["center"], "score": m.get("score")})
                time.sleep(1.2)
                break
            if m.get("ok"):
                log.append({"match": aid, "score": m.get("score"), "center": m.get("center")})
        # wait through loading / until map chrome or battle
        while time.time() - t0 < max_wait:
            img = self.screenshot()
            battle = self.detect_battle(img)
            page = battle.get("page")
            if page in ("page_battle", "page_battle_prepare", "page_battle_result"):
                return {"ok": True, "opened": opened, "arrived": "battle", "page": page, "log": log}
            try:
                settings = match_asset(img, "I_E_SETTINGS_BUTTON")
            except FileNotFoundError:
                settings = {"ok": False}
            try:
                challenge = match_asset(img, "I_E_CHALLENGE_START")
            except FileNotFoundError:
                challenge = {"ok": False}
            try:
                normal = match_asset(img, "I_NORMAL_BATTLE_BUTTON")
            except FileNotFoundError:
                normal = {"ok": False}
            try:
                boss = match_asset(img, "I_BOSS_BATTLE_BUTTON")
            except FileNotFoundError:
                boss = {"ok": False}
            on_map = bool(settings.get("ok") or challenge.get("ok"))
            row = {
                "t": round(time.time() - t0, 2),
                "battle": page,
                "settings": bool(settings.get("ok")),
                "challenge": bool(challenge.get("ok")),
                "normal": bool(normal.get("ok")),
                "boss": bool(boss.get("ok")),
            }
            log.append(row)
            if on_map:
                # one fight/challenge tap if available
                for aid, m in (
                    ("I_BOSS_BATTLE_BUTTON", boss),
                    ("I_NORMAL_BATTLE_BUTTON", normal),
                    ("I_E_CHALLENGE_START", challenge),
                ):
                    if m.get("ok") and m.get("center") and do_tap and not self.read_only:
                        self.tap_xy(*m["center"])
                        log.append({"map_tap": aid, "center": m["center"], "score": m.get("score")})
                        time.sleep(1.2)
                        img2 = self.screenshot()
                        battle2 = self.detect_battle(img2)
                        if battle2.get("page") in ("page_battle", "page_battle_prepare", "page_battle_result"):
                            return {
                                "ok": True,
                                "opened": opened,
                                "arrived": "battle_after_map_tap",
                                "page": battle2.get("page"),
                                "log": log,
                            }
                        break
                return {"ok": True, "opened": opened, "arrived": "map", "page": "page_exploration", "log": log}
            # loading / transition: wait (do not classify as fatal page_main)
            time.sleep(0.55)
        return {"ok": opened, "opened": opened, "arrived": "timeout", "log": log}

    def leave_chapter_map(self, *, max_taps: int = 4, do_tap: bool = True) -> dict:
        """Yellow-back from chapter MAP to chapter LIST. Never mid-battle / result.

        NIGHT11: when NORMAL/BOSS/CLICK/OPEN/SETTINGS visible but chapter list OCR empty,
        tap I_UI_BACK_YELLOW (or I_DT_COURTYARD_BACK) carefully until page_chapter_select
        or chapters OCR appears. Refuses if page_battle / prepare / result.
        """
        log = []
        for i in range(max(1, int(max_taps))):
            img = self.screenshot()
            battle = self.detect_battle(img)
            page = battle.get("page")
            if page in ("page_battle", "page_battle_prepare", "page_battle_result"):
                # NIGHT11c: transition frames after exit-confirm can false-trigger; recheck once.
                time.sleep(0.55)
                img = self.screenshot()
                battle = self.detect_battle(img)
                page = battle.get("page")
                if page in ("page_battle", "page_battle_prepare", "page_battle_result"):
                    return {
                        "ok": False,
                        "error": "unsafe_mid_battle",
                        "battle": page,
                        "log": log,
                        "read_only_forced": True,
                    }
            det = self.detect_chapters(img)
            chapters = det.get("chapters") or []
            on_list = bool(det.get("page_chapter_select") or chapters)
            map_hits = {}
            for aid in (
                "I_NORMAL_BATTLE_BUTTON",
                "I_BOSS_BATTLE_BUTTON",
                "I_E_EXPLORATION_CLICK",
                "I_E_EXPLORATION_OPEN",
                "I_E_SETTINGS_BUTTON",
                "I_E_CHALLENGE_START",
            ):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok"):
                    map_hits[aid] = {
                        "ok": True,
                        "score": m.get("score"),
                        "center": m.get("center"),
                    }
            row = {
                "i": i,
                "battle": page,
                "page_chapter_select": bool(det.get("page_chapter_select")),
                "chapter_labels": [c.get("label") for c in chapters],
                "map_hits": list(map_hits.keys()),
            }
            if on_list:
                row["arrived_chapter_list"] = True
                log.append(row)
                return {
                    "ok": True,
                    "arrived": True,
                    "via": "already_on_list" if i == 0 else "yellow_back",
                    "chapters": chapters,
                    "detect": det,
                    "log": log,
                    "oas_imported": False,
                }
            # NIGHT12b: transition after exit-confirm may briefly show neither map nor list.
            if not map_hits:
                time.sleep(0.85)
                img = self.screenshot()
                det = self.detect_chapters(img)
                chapters = det.get("chapters") or []
                on_list = bool(det.get("page_chapter_select") or chapters)
                map_hits = {}
                for aid in (
                    "I_NORMAL_BATTLE_BUTTON",
                    "I_BOSS_BATTLE_BUTTON",
                    "I_E_EXPLORATION_CLICK",
                    "I_E_EXPLORATION_OPEN",
                    "I_E_SETTINGS_BUTTON",
                    "I_E_CHALLENGE_START",
                ):
                    try:
                        m = match_asset(img, aid)
                    except FileNotFoundError:
                        continue
                    if m.get("ok"):
                        map_hits[aid] = {
                            "ok": True,
                            "score": m.get("score"),
                            "center": m.get("center"),
                        }
                row["recheck_after_empty"] = {
                    "on_list": on_list,
                    "map_hits": list(map_hits.keys()),
                }
                if on_list:
                    row["arrived_chapter_list"] = True
                    log.append(row)
                    return {
                        "ok": True,
                        "arrived": True,
                        "via": "yellow_back_settle",
                        "chapters": chapters,
                        "detect": det,
                        "log": log,
                        "oas_imported": False,
                    }
                if not map_hits:
                    row["stuck"] = "not_map_not_list"
                    log.append(row)
                    return {
                        "ok": False,
                        "error": "not_on_chapter_map",
                        "detect": det,
                        "log": log,
                        "oas_imported": False,
                    }
            # NIGHT11b: if exit confirm dialog already up, confirm (never cancel).
            confirm = None
            for aid in ("I_E_EXIT_CONFIRM", "I_UI_CONFIRM", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW"):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center"):
                    confirm = {"asset": aid, "center": m.get("center"), "score": m.get("score")}
                    break
            check_exit = None
            try:
                ce = match_asset(img, "I_E_CHECK_EXIT")
                if ce.get("ok"):
                    check_exit = {"ok": True, "score": ce.get("score"), "center": ce.get("center")}
            except FileNotFoundError:
                pass
            row["check_exit"] = check_exit
            if confirm or check_exit:
                if not confirm:
                    # dialog title visible but confirm template miss → tap OAS confirm ROI center
                    confirm = {"asset": "xy_exit_confirm", "center": (775, 404), "score": None}
                row["confirm"] = confirm
                if not do_tap or self.read_only:
                    row["tapped"] = False
                    row["read_only"] = True
                    log.append(row)
                    return {
                        "ok": False,
                        "error": "read_only_or_no_tap",
                        "would_tap": confirm,
                        "map_hits": map_hits,
                        "log": log,
                        "oas_imported": False,
                    }
                self.tap_xy(*confirm["center"])
                row["tapped"] = True
                row["via"] = "exit_confirm"
                log.append(row)
                time.sleep(1.1)
                continue

            yellow = None
            for aid in ("I_UI_BACK_YELLOW", "I_DT_COURTYARD_BACK"):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center"):
                    yellow = {"asset": aid, "center": m.get("center"), "score": m.get("score")}
                    break
            if not yellow:
                row["stuck"] = "no_yellow_back"
                log.append(row)
                return {
                    "ok": False,
                    "error": "no_yellow_back",
                    "map_hits": map_hits,
                    "log": log,
                    "oas_imported": False,
                }
            row["yellow"] = yellow
            if not do_tap or self.read_only:
                row["tapped"] = False
                row["read_only"] = True
                log.append(row)
                return {
                    "ok": False,
                    "error": "read_only_or_no_tap",
                    "would_tap": yellow,
                    "map_hits": map_hits,
                    "log": log,
                    "oas_imported": False,
                }
            self.tap_xy(*yellow["center"])
            row["tapped"] = True
            row["via"] = "yellow_back"
            log.append(row)
            time.sleep(0.9)
            # immediately try confirm if dialog appears
            img2 = self.screenshot()
            battle2 = self.detect_battle(img2)
            if battle2.get("page") in ("page_battle", "page_battle_prepare", "page_battle_result"):
                return {
                    "ok": False,
                    "error": "unsafe_mid_battle",
                    "battle": battle2.get("page"),
                    "log": log,
                    "read_only_forced": True,
                }
            conf2 = None
            for aid in ("I_E_EXIT_CONFIRM", "I_UI_CONFIRM", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW"):
                try:
                    m = match_asset(img2, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center"):
                    conf2 = {"asset": aid, "center": m.get("center"), "score": m.get("score")}
                    break
            try:
                ce2 = match_asset(img2, "I_E_CHECK_EXIT")
            except FileNotFoundError:
                ce2 = {"ok": False}
            if conf2 or (ce2 or {}).get("ok"):
                if not conf2:
                    conf2 = {"asset": "xy_exit_confirm", "center": (775, 404), "score": None}
                if do_tap and not self.read_only:
                    self.tap_xy(*conf2["center"])
                    log.append({"i": i, "post_yellow_confirm": conf2, "tapped": True})
                    time.sleep(1.1)
        # final check
        img = self.screenshot()
        det = self.detect_chapters(img)
        chapters = det.get("chapters") or []
        on_list = bool(det.get("page_chapter_select") or chapters)
        return {
            "ok": bool(on_list),
            "arrived": bool(on_list),
            "error": None if on_list else "still_not_on_list",
            "chapters": chapters,
            "detect": det,
            "log": log,
            "oas_imported": False,
        }

    def select_chapter(self, target: str | int = 28, *, max_swipes: int = 28,
                       do_swipe: bool = True, do_tap: bool = True) -> dict:
        """Swipe S_SWIPE_LEVEL_* until target chapter OCR visible, then tap it.

        target: int index 1..28 or label like 第二十八章.
        Mid battle/result callers should pass do_swipe=False (read-only).
        """
        from standalone.local_ocr import parse_chapter_title
        if isinstance(target, str):
            parsed = parse_chapter_title(target)
            target_idx = parsed.get("index") if parsed.get("ok") else None
            if target_idx is None and target.isdigit():
                target_idx = int(target)
        else:
            target_idx = int(target)
        if not target_idx or target_idx < 1 or target_idx > 28:
            return {"ok": False, "error": f"bad_target:{target}"}
        log = []
        found = None
        for i in range(max_swipes + 1):
            img = self.screenshot()
            # never swipe/tap away from settlement / battle
            battle = self.detect_battle(img)
            if battle.get("page") in ("page_battle", "page_battle_prepare", "page_battle_result"):
                return {
                    "ok": False,
                    "error": "unsafe_mid_battle",
                    "battle": battle.get("page"),
                    "log": log,
                    "read_only_forced": True,
                }
            det = self.detect_chapters(img)
            # NIGHT10: never thrash S_SWIPE_LEVEL_* when not on chapter list (e.g. already in map).
            if i == 0 and not (det.get("chapters") or []) and not det.get("page_chapter_select"):
                already = {}
                for aid in ("I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON", "I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN"):
                    try:
                        m = match_asset(img, aid)
                    except FileNotFoundError:
                        continue
                    if m.get("ok"):
                        already[aid] = {"ok": True, "score": m.get("score"), "center": m.get("center")}
                return {
                    "ok": False,
                    "error": "already_in_map" if already else "not_on_chapter_list",
                    "target_index": target_idx,
                    "already_in_map": bool(already),
                    "map_hits": already,
                    "detect": det,
                    "log": [{"i": 0, "chapters": [], "page_chapter_select": False, "early_abort": True}],
                    "oas_imported": False,
                }
            row = {
                "i": i,
                "chapters": [c["label"] for c in det.get("chapters") or []],
                "min": det.get("min_index"),
                "max": det.get("max_index"),
                "page_chapter_select": det.get("page_chapter_select"),
            }
            for c in det.get("chapters") or []:
                if c["index"] == target_idx:
                    found = c
                    row["found"] = c
                    break
            if found:
                log.append(row)
                break
            # decide swipe direction (list: smaller index toward top / UP swipe)
            mn, mx = det.get("min_index"), det.get("max_index")
            if mn is None or mx is None:
                # unknown list — try DOWN then UP alternate
                swipe_id = "S_SWIPE_LEVEL_DOWN" if i % 2 == 0 else "S_SWIPE_LEVEL_UP"
            elif target_idx < mn:
                swipe_id = "S_SWIPE_LEVEL_UP"
            elif target_idx > mx:
                swipe_id = "S_SWIPE_LEVEL_DOWN"
            else:
                # in range but OCR miss — nudge down
                swipe_id = "S_SWIPE_LEVEL_DOWN"
            row["swipe"] = swipe_id
            if not do_swipe or self.read_only:
                row["swiped"] = False
                row["read_only"] = True
                log.append(row)
                return {
                    "ok": False,
                    "error": "read_only_or_no_swipe",
                    "target_index": target_idx,
                    "log": log,
                    "detect": det,
                }
            sw = self.swipe_named(swipe_id)
            row["swipe_result"] = {"ok": sw.get("ok"), "swiped": sw.get("swiped")}
            log.append(row)
            time.sleep(0.7)
        if not found:
            return {"ok": False, "error": "not_found", "target_index": target_idx, "log": log}
        tapped = False
        if do_tap and not self.read_only:
            self.tap_xy(*found["tap"])
            tapped = True
            time.sleep(0.6)
        return {
            "ok": True,
            "target_index": target_idx,
            "chapter": found,
            "tapped": tapped,
            "log": log,
            "oas_imported": False,
        }

    def detect_exp_main(self, image=None) -> dict:
        """page_exp_main marker via I_E_SETTINGS_BUTTON (exploration chrome)."""
        img = image if image is not None else self.screenshot()
        out = {"ok": False, "page_exp_main": False, "score": 0.0}
        try:
            m = match_asset(img, "I_E_SETTINGS_BUTTON")
        except FileNotFoundError:
            return out
        out.update({"ok": bool(m.get("ok")), "score": float(m.get("score") or 0),
                    "center": m.get("center"), "page_exp_main": bool(m.get("ok"))})
        return out

    # NIGHT14_ENSURE_CHAT / NIGHT19_CHAT_TR -- 粉X/右上关闭 first; right-edge ◀ second.
    # NEVER tap top-bar sushi/stamina/chat ROI (opens chat).
    CHAT_COLLAPSE_GATE = (520, 280, 750, 520)  # right-edge ◀ tab
    TOP_RIGHT_CLOSE_ROI = (1080, 0, 1280, 140)  # 右上关闭 X
    PINK_OVERLAY_CLOSE_ROI = (880, 70, 1100, 180)  # 欧皇降临粉X ~1006,112
    TOP_BAR_SUSHI_AVOID = (320, 0, 1080, 110)
    # NIGHT_NOV8_AVATAR_BAN -- never thrash top-left profile/avatar (user t63u)
    AVATAR_PROFILE_BAN = (0, 0, 220, 140)  # x,y,w,h
    SCROLL_BODY_CENTER = (1193, 652)  # OAS collapsed scroll body  # broadened — stamina/sushi/chat openers

    def _in_rect(self, xy, rect) -> bool:
        if not xy or len(xy) < 2:
            return False
        x, y = float(xy[0]), float(xy[1])
        x0, y0, x1, y1 = rect
        return x0 <= x <= x1 and y0 <= y <= y1

    def ensure_chat_sidebar_closed(self, image=None, *, do_tap: bool = True, reason: str = "native") -> dict:
        """NIGHT19_CHAT_TR_CLOSE -- overlay 粉X / 右上关闭 first; else right-edge ◀. Never top-bar sushi/chat."""
        img = image if image is not None else self.screenshot()
        out = {"closed": False, "via": None, "center": None, "reason": reason, "night19_chat_tr": True}

        def _try_tap(cx, cy, via):
            # allow pink overlay ROI + top-right close ROI; block rest of top-bar
            in_pink = hasattr(self, "PINK_OVERLAY_CLOSE_ROI") and self._in_rect((cx, cy), self.PINK_OVERLAY_CLOSE_ROI)
            in_tr = hasattr(self, "TOP_RIGHT_CLOSE_ROI") and self._in_rect((cx, cy), self.TOP_RIGHT_CLOSE_ROI)
            in_edge = self._in_rect((cx, cy), self.CHAT_COLLAPSE_GATE)
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and not (in_pink or in_tr):
                return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["closed"] = True
            out["via"] = via
            out["center"] = [int(cx), int(cy)]
            self._emit(type="chat_sidebar", event="closed", via=via, reason=reason, center=out["center"])
            return True

        # 0) pink overlay close assets (欧皇降临 etc.)
        for aid in ("I_OVERLAY_CLOSE_PINK", "I_LOVE_CLOSE_LUCK_RED"):
            try:
                from standalone.match import match_asset
                m = match_asset(img, aid)
            except Exception:
                continue
            c = m.get("center")
            score = float(m.get("score") or 0)
            if m.get("ok") and c and score >= 0.85:
                cx, cy = int(c[0]), int(c[1])
                # NIGHT19_CHAT_PINK_ROI_TIGHT -- only accept pink X inside overlay ROI (not HUD 1168,123 FP)
                if self._in_rect((cx, cy), getattr(self, "PINK_OVERLAY_CLOSE_ROI", (880, 70, 1100, 180))):
                    if _try_tap(cx, cy, f"pink:{aid}"):
                        return out

        # 0b) color pink X fallback ~ proven 1006,112
        try:
            import numpy as np
            import cv2 as _cv
            hsv = _cv.cvtColor(img, _cv.COLOR_BGR2HSV)
            mask = _cv.inRange(hsv, (140, 80, 120), (179, 255, 255))
            x0, y0, x1, y1 = getattr(self, "PINK_OVERLAY_CLOSE_ROI", (880, 70, 1100, 180))
            roi = np.zeros_like(mask)
            roi[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
            cnts, _ = _cv.findContours(roi, _cv.RETR_EXTERNAL, _cv.CHAIN_APPROX_SIMPLE)
            best = None
            for c in cnts:
                area = _cv.contourArea(c)
                if 80 <= area <= 4000:
                    x, y, bw, bh = _cv.boundingRect(c)
                    if bw >= 10 and bh >= 10:
                        cx, cy = x + bw // 2, y + bh // 2
                        if best is None or area > best[2]:
                            best = (cx, cy, area)
            if best and _try_tap(best[0], best[1], "pink_color"):
                return out
        except Exception:
            pass

        # 1) top-right / chat close assets
        for aid in ("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE"):
            try:
                from standalone.match import match_asset
                m = match_asset(img, aid)
            except Exception:
                continue
            c = m.get("center")
            score = float(m.get("score") or 0)
            if not (m.get("ok") and c and score >= 0.55):
                continue
            cx, cy = int(c[0]), int(c[1])
            if self._in_rect((cx, cy), getattr(self, "TOP_RIGHT_CLOSE_ROI", (1080, 0, 1280, 140))) or (cx >= 1100 and cy <= 140):
                if _try_tap(cx, cy, f"top_right:{aid}"):
                    return out
            if self._in_rect((cx, cy), self.CHAT_COLLAPSE_GATE):
                if _try_tap(cx, cy, f"edge:{aid}"):
                    return out

        # 2) OCR detect chat chrome -> collapse edge (never top-bar)
        chatty = False
        try:
            full = self.ocr_locate_keyword(img, "", None)
            for h in (full.get("hits") or []):
                t = str(h.get("text") or "")
                c = h.get("center") or [0, 0]
                # t87u-cmfix: bare 阴阳寮 is guild title FP — require real chat chrome
                if t and c[0] < 520 and any(k in t for k in ("该频道", "无法发言", "世界", "系统", "频道", "好友", "跨区")):
                    chatty = True
                    break
                if t and ("欧皇降临" in t or "十连召唤" in t):
                    # overlay still up — try proven pink coord
                    if _try_tap(1006, 112, "coord_pink_1006_112"):
                        return out
        except Exception:
            pass
        if chatty:
            if _try_tap(656, 394, "coord_656_394"):
                return out

        self._emit(type="chat_sidebar", event="absent", reason=reason)
        return out



    def guild_wish_depth_step(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT23_GUILD_WISH_DEPTH -- enter wish; stop on full/insufficient/thanked/already; one donate path; leave."""
        from standalone.match import match_asset
        img = image if image is not None else self.screenshot()
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "night23_guild_wish": True}
        blob = " ".join(str(h.get("text") or "") for h in (self.ocr_locate_keyword(img, "", None).get("hits") or []) if h.get("text"))
        # honest stops
        for aid, reason in (
            ("I_DT_GW_FULL", "already_full"),
            ("I_DT_GW_INSUFFICIENT", "insufficient"),
            ("I_DT_GW_THANKED", "already_thanked"),
        ):
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            if m.get("ok"):
                out.update({"stop": True, "reason": reason, "via": aid, "score": m.get("score")})
                self._guild_wish_attempted = True
                return out
        if any(k in blob for k in ("今日已捐赠", "已满", "材料不足", "碎片不足")) and (
            '祈愿' in blob or '捐赠' in blob
        ):
            reason = "already_full" if ("已满" in blob or "已捐赠" in blob) else "insufficient"
            out.update({"stop": True, "reason": reason, "via": "ocr"})
            self._guild_wish_attempted = True
            return out
        # on wish page: try one donate/give/confirm
        page_hit = False
        try:
            m = match_asset(img, "I_DT_CHECK_GUILD_WISH")
            page_hit = bool(m.get("ok"))
        except Exception:
            page_hit = "祈愿" in blob or "捐赠" in blob
        if page_hit or "祈愿" in blob:
            for aid in ("I_DT_GW_DONATE_RED", "I_DT_GW_DONATE", "I_DT_GW_GIVE", "I_DT_GW_CONFIRM", "I_DT_GW_ONE_COLLECT", "I_DT_GW_THANKS"):
                try:
                    m = match_asset(img, aid)
                except Exception:
                    continue
                if not (m.get("ok") and m.get("center")):
                    continue
                cx, cy = m["center"]
                if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))):
                    continue
                if do_tap and not self.read_only:
                    self.tap_xy(cx, cy)
                out.update({"acted": True, "reason": f"tap_{aid}", "center": [cx, cy]})
                self._ku_skip_prefer_once = True
                self._guild_wish_attempted = True
                return out
            # entered wish but nothing to do
            out.update({"stop": True, "reason": "wish_no_target", "via": "page"})
            self._guild_wish_attempted = True
            return out
        # try enter guild → wish
        for aid in ("I_GUILD_TO_WISH", "I_MAIN_GOTO_GUILD"):
            try:
                m = match_asset(img, aid)
            except Exception:
                continue
            if m.get("ok") and m.get("center"):
                cx, cy = m["center"]
                if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and aid != "I_GUILD_TO_WISH":
                    # guild icon may be bottom dock — allow y>600
                    if cy < 110:
                        continue
                if do_tap and not self.read_only:
                    self.tap_xy(cx, cy)
                out.update({"acted": True, "reason": f"enter_{aid}", "center": [cx, cy]})
                self._ku_skip_prefer_once = True
                return out
        return out




    def demon_boss_search_step(self, image=None, *, do_tap: bool = True) -> dict:
        """t87u-de-search: OAS find_boss — tap I_DE_BOSS once, wait for search, then map-center.
        Never re-tap 首领 while 正在替您搜索 / cooldown. No random taps.
        """
        import time as _t
        from standalone.match import match_asset
        img = image if image is not None else self.screenshot()
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "t87u_de_search": True}
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        battle = (self.detect_battle(img) or {}).get("page")
        out["page"] = page
        out["battle"] = battle
        blob = ""
        try:
            full = self.ocr_locate_keyword(img, "", None)
            hits = [h for h in (full.get("hits") or []) if h.get("text")]
            blob = " ".join(str(h.get("text") or "") for h in hits)
            out["ocr_snip"] = blob[:160]
        except Exception as exc:
            out["ocr_err"] = f"{type(exc).__name__}: {exc}"

        searching = ("正在替您搜索" in blob) or ("请稍候" in blob and "搜索" in blob)
        now = _t.time()
        cool_until = float(getattr(self, "_de_boss_cool_until", 0) or 0)
        tapped = bool(getattr(self, "_de_boss_tapped", False))

        def _safe_tap(cx, cy, tag):
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID):
                return False
            if self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and cy < 140:
                return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["acted"] = True
            out.setdefault("actions", []).append({"tap": tag, "center": [int(cx), int(cy)]})
            self._ku_skip_prefer_once = True
            return True

        def _match(aid, thr=0.72):
            try:
                m = match_asset(img, aid)
            except Exception:
                return {}
            sc = float(m.get("score") or 0)
            if sc >= thr and m.get("center"):
                m = dict(m)
                m["score"] = sc
                return m
            return {}

        # Already in battle / prepare — let prepare/STOP path handle
        if battle in ("page_battle", "page_battle_prepare") or page in ("page_battle", "page_battle_prepare"):
            self._de_boss_searching = False
            out["reason"] = "in_battle_or_prepare"
            return out

        # Exit dialog: cancel only
        if "确认退出" in blob or (("取消" in blob) and ("确认" in blob) and ("退出" in blob)):
            for aid in ("I_FALSE", "I_UI_CANCEL", "I_E_EXIT_CANCEL"):
                m = _match(aid, 0.70)
                if m:
                    if _safe_tap(*m["center"], aid):
                        out["reason"] = "cancel_exit"
                        return out
            out["reason"] = "exit_dialog_seen"
            return out

        # Fire / gather / confirm take priority (OAS enter_boss)
        for aid, thr in (
            ("I_PREPARE_HIGHLIGHT", 0.80),
            ("I_PREPARE_DARK", 0.80),
            ("I_BOSS_FIRE", 0.70),
            ("I_BEST_BOSS_FIRE", 0.70),
            ("I_DE_SMALL_FIRE", 0.70),
            ("I_BOSS_CONFIRM", 0.75),
            ("I_BOSS_GATHER", 0.70),
        ):
            m = _match(aid, thr)
            if m:
                self._de_boss_searching = False
                if _safe_tap(*m["center"], aid):
                    if aid.startswith("I_PREPARE"):
                        self.prepare_clicked = True
                    out["reason"] = f"de_{aid}"
                    return out

        # Searching overlay: wait, never re-tap 首领
        if searching:
            self._de_boss_searching = True
            self._de_boss_cool_until = max(cool_until, now + 2.5)
            out["reason"] = "searching_wait"
            out["acted"] = False
            self._ku_skip_prefer_once = True  # skip prefer so I_DE_BOSS not re-tapped
            return out

        # Cooldown after 首领 tap: try OAS map-center (C_DM_BOSS_CLICK ~644,358) once every ~2s
        if tapped and now < cool_until and not searching:
            n = int(getattr(self, "_de_center_taps", 0) or 0)
            # only when fire not already up; center ROI away from top/avatar
            if n < 6 and page not in ("page_main", "page_town"):
                cx, cy = 644, 358  # OAS dm_boss_click front center
                last = float(getattr(self, "_de_center_last", 0) or 0)
                if now - last >= 2.0:
                    if _safe_tap(cx, cy, "OAS:C_DM_BOSS_CLICK"):
                        self._de_center_taps = n + 1
                        self._de_center_last = now
                        out["reason"] = "map_center_after_search"
                        return out
            out["reason"] = "boss_cool_wait"
            self._ku_skip_prefer_once = True
            return out

        # First 首领 tap (or re-search only after cool expired and no fire)
        if now >= cool_until:
            for aid, thr in (("I_DE_BOSS", 0.75), ("I_DE_BOSS_BEST", 0.75)):
                m = _match(aid, thr)
                if not m:
                    continue
                # bottom-right dock only (OAS roi ~1001,645)
                cx, cy = int(m["center"][0]), int(m["center"][1])
                if cy < 560 or cx < 850:
                    continue
                if _safe_tap(cx, cy, aid):
                    self._de_boss_tapped = True
                    self._de_boss_searching = True
                    self._de_boss_cool_until = now + 8.0  # wait search result
                    self._de_center_taps = 0
                    out["reason"] = f"boss_search_{aid}"
                    return out

        out["reason"] = "de_search_idle"
        return out


    def collective_missions_depth_step(self, image=None, *, do_tap: bool = True) -> dict:
        """t87u-gap: OAS CollectiveMissions depth beyond guild entry / panel_idle.
        Order: dismiss reward claim → honest finish → PRESENT submit → enter shrine/CM.
        No random taps; avatar/sushi bans respected.
        """
        from standalone.match import match_asset
        img = image if image is not None else self.screenshot()
        out = {"ok": True, "acted": False, "stop": False, "reason": "", "t87u_gap_cm": True}
        page = (self.guess_page(img) or {}).get("page") or "unknown"
        out["page"] = page
        blob = ""
        try:
            full = self.ocr_locate_keyword(img, "", None)
            hits = [h for h in (full.get("hits") or []) if h.get("text")]
            blob = " ".join(str(h.get("text") or "") for h in hits)
            out["ocr_snip"] = blob[:160]
        except Exception as exc:
            out["ocr_err"] = f"{type(exc).__name__}: {exc}"
            hits = []

        def _safe_tap(cx, cy, tag):
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID):
                return False
            if self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))) and cy < 140:
                return False
            if do_tap and not self.read_only:
                self.tap_xy(int(cx), int(cy))
            out["acted"] = True
            out.setdefault("actions", []).append({"tap": tag, "center": [int(cx), int(cy)]})
            self._ku_skip_prefer_once = True
            self.daily_chain_entered = True
            return True

        def _match(aid, thr=0.72):
            try:
                m = match_asset(img, aid)
            except Exception:
                return {}
            sc = float(m.get("score") or 0)
            if sc >= thr and m.get("center"):
                return m
            return {}

        # Panel chrome — require assets (guild banner OCR "集体任务05:57" is NOT the panel)
        records = _match("I_CM_RECORDS", 0.70)
        close = _match("I_CM_CLOSE", 0.70)
        present = _match("I_CM_PRESENT", 0.70)
        switch = _match("I_CM_SWITCH", 0.70)
        get_rw = _match("I_CM_GET_REWARD", 0.70)
        panel_ocr = (("献上" in blob) or ("领取奖励" in blob) or ("今日已提交" in blob)
                     or ("任务记录" in blob) or ("物料" in blob and "集体" in blob)
                     or ("提交" in blob and "集体任务" in blob)
                     or ("远远不够" in blob) or ("我爱我寮" in blob) or ("结伴同行" in blob))
        # OAS page_collective_missions = RECORDS + SWITCH + CLOSE; CLOSE alone FPs shop X
        on_panel = bool((records and switch) or present or get_rw or panel_ocr
                        or (records and present) or (close and records and switch))
        out["on_panel"] = on_panel
        out["chrome"] = {
            "records": bool(records), "close": bool(close), "present": bool(present),
            "switch": bool(switch), "get_rw": bool(get_rw), "panel_ocr": bool(panel_ocr),
        }

        # Guild dock: OAS page_guild→I_CM_SHRINE→page_shirin→I_CM_CM (never ENTRY_BANNER FP)
        if (not on_panel) and page in ("page_guild", "page_demon"):
            for aid, thr in (
                ("I_CM_SHRINE", 0.72),
                ("I_GUILD_TO_SHRIN", 0.72),
            ):
                m = _match(aid, thr)
                if not m:
                    continue
                cx, cy = int(m["center"][0]), int(m["center"][1])
                if cy < 540 or cx < 680:  # OAS shrine ~875,628
                    continue
                if _safe_tap(cx, cy, aid):
                    out["reason"] = f"enter_{aid}"
                    return out
            try:
                loc = self.ocr_locate_keyword(img, "神社", None)
            except Exception:
                loc = {}
            if loc.get("ok") and loc.get("center") and int(loc["center"][1]) > 560 and int(loc["center"][0]) > 700:
                if _safe_tap(int(loc["center"][0]), int(loc["center"][1]), "OCR:神社"):
                    out["reason"] = "ocr_神社"
                    return out

        # Shirin / unknown: OAS I_CM_CM card (not guild banner)
        if (not on_panel) and page in ("page_shirin", "unknown", "page_collective_missions"):
            m = _match("I_CM_CM", 0.72)
            if m:
                cx, cy = int(m["center"][0]), int(m["center"][1])
                # OAS cm card roi ~157,169,210,161 → center ~262,249
                if 100 <= cx <= 450 and 100 <= cy <= 420:
                    if _safe_tap(cx, cy, "I_CM_CM"):
                        out["reason"] = "enter_I_CM_CM"
                        return out
            try:
                loc = self.ocr_locate_keyword(img, "集体任务", None)
            except Exception:
                loc = {}
            if loc.get("ok") and loc.get("center"):
                cx, cy = int(loc["center"][0]), int(loc["center"][1])
                if 100 <= cx <= 500 and 120 <= cy <= 420:
                    if _safe_tap(cx, cy, "OCR:集体任务"):
                        out["reason"] = "ocr_集体任务"
                        return out

        # Honest finish (OAS is_finish style) — only on real panel
        finish_keys = ("今日已提交", "已完成集体", "任务已完成", "寮三十已满", "已达上限")
        if on_panel and any(k in blob for k in finish_keys):
            out.update({"stop": True, "reason": "already_done", "via": "ocr_finish"})
            return out
        # 3/3 or 30/30 style with 集体 — ignore guild 狩猎战 今日已完成(N/30)
        if on_panel and ("集体" in blob or "献上" in blob):
            import re as _re
            if _re.search(r"(?:提交|进度).{0,6}(?:3\s*/\s*3|30\s*/\s*30)", blob) or "3/3" in blob.replace(" ", ""):
                if "领取" not in blob and not get_rw:
                    out.update({"stop": True, "reason": "already_done", "via": "ocr_quota"})
                    return out

        # OAS get_task_reward first
        if get_rw:
            if _safe_tap(*get_rw["center"], "I_CM_GET_REWARD"):
                out["reason"] = "claim_reward"
                return out

        # Reward overlay dismiss (点击屏幕 / pink)
        if on_panel or "奖励" in blob:
            if "点击屏幕" in blob:
                if _safe_tap(640, 520, "OCR:点击屏幕继续"):
                    out["reason"] = "dismiss_reward"
                    return out
            # OAS pink overlay ROI ~(880,70)-(1100,180); 1168,123 on CM panel is HUD FP
            pink = _match("I_OVERLAY_CLOSE_PINK", 0.85)
            if pink:
                px, py = int(pink["center"][0]), int(pink["center"][1])
                if 880 <= px <= 1100 and 70 <= py <= 180:
                    n = int(getattr(self, "_cm_pink_taps", 0) or 0)
                    if n < 1 and ("欧皇" in blob or "点击屏幕" in blob or "十连" in blob):
                        if _safe_tap(px, py, "I_OVERLAY_CLOSE_PINK"):
                            self._cm_pink_taps = n + 1
                            out["reason"] = "dismiss_pink"
                            return out

        # Submit CTA (opens donate/feed) — asset then OCR 提交/献上 (OAS present)
        if present:
            n = int(getattr(self, "_cm_present_taps", 0) or 0)
            if n < 2:
                cx, cy = int(present["center"][0]), int(present["center"][1])
                # OAS present ~559,594,160,66 → center ~639,627
                if cy >= 520:
                    if _safe_tap(cx, cy, "I_CM_PRESENT"):
                        self._cm_present_taps = n + 1
                        out["reason"] = "present_submit"
                        return out
        n = int(getattr(self, "_cm_present_taps", 0) or 0)
        if on_panel and n < 2:
            for kw in ("献上", "提交"):
                try:
                    loc = self.ocr_locate_keyword(img, kw, None)
                except Exception:
                    continue
                if not (loc.get("ok") and loc.get("center")):
                    continue
                cx, cy = int(loc["center"][0]), int(loc["center"][1])
                # bottom CTA or card submit; avoid top
                if cy < 450:
                    continue
                if kw == "提交" and cy < 520:
                    # card-row 提交 may open feed; allow mid-lower
                    pass
                if _safe_tap(cx, cy, f"OCR:{kw}"):
                    self._cm_present_taps = n + 1
                    out["reason"] = "present_submit"
                    return out

        # If matter/full-slider affordance visible after present, tap once (partial donate)
        matter = _match("I_CM_MATTER", 0.75)
        if matter:
            n = int(getattr(self, "_cm_matter_taps", 0) or 0)
            if n < 1:
                if _safe_tap(*matter["center"], "I_CM_MATTER"):
                    self._cm_matter_taps = 1
                    out["reason"] = "matter_fill"
                    return out

        # Feed submit if that sub-panel open
        feed = _match("I_CM_FEED_SUBMIT", 0.72)
        if feed:
            if _safe_tap(*feed["center"], "I_CM_FEED_SUBMIT"):
                out["reason"] = "feed_submit"
                return out

        # Leave exploration map if stuck there during CM (confirm exit dialog)
        if (not on_panel) and (page in ("page_exploration", "page_exp_main") or "自动挑战" in blob or "确认退出探索" in blob):
            if "确认退出探索" in blob or ("取消" in blob and "确认" in blob and "探索" in blob):
                try:
                    loc = self.ocr_locate_keyword(img, "确认", None)
                except Exception:
                    loc = {}
                if loc.get("ok") and loc.get("center"):
                    cx, cy = int(loc["center"][0]), int(loc["center"][1])
                    # prefer right-side confirm (取消 is left)
                    if cx >= 640 and cy > 300:
                        if _safe_tap(cx, cy, "OCR:确认退出探索"):
                            out["reason"] = "leave_explore_confirm"
                            return out
                # fallback known confirm button ~ (780,420) on 1280x720 dialogs
                if _safe_tap(780, 420, "coord:explore_exit_confirm"):
                    out["reason"] = "leave_explore_confirm_coord"
                    return out
            # open exit via top-left back / settings leave — prefer OCR 退出 if present
            try:
                settings = match_asset(img, "I_E_SETTINGS_BUTTON")
            except Exception:
                settings = {}
            if settings.get("ok") and float(settings.get("score") or 0) >= 0.9:
                # tap top-left courtyard/back glyph if available
                try:
                    back = match_asset(img, "I_UI_BACK_YELLOW")
                except Exception:
                    back = {}
                if back.get("ok") and back.get("center") and float(back.get("score") or 0) >= 0.8:
                    if _safe_tap(*back["center"], "I_UI_BACK_YELLOW"):
                        out["reason"] = "leave_explore_back"
                        return out

        # Enter path when not on panel
        if not on_panel:

            for aid, thr in (
                ("I_CM_SHRINE", 0.72),
                ("I_GUILD_TO_SHRIN", 0.72),
                ("I_CM_CM", 0.72),
                ("I_MAIN_GOTO_GUILD", 0.72),
            ):
                m = _match(aid, thr)
                if not m:
                    continue
                # guild dock / shrine ok at bottom
                if _safe_tap(*m["center"], aid):
                    out["reason"] = f"enter_{aid}"
                    return out
            # OCR enter
            for kw in ("集体任务", "神社"):
                try:
                    loc = self.ocr_locate_keyword(img, kw, None)
                except Exception:
                    continue
                if loc.get("ok") and loc.get("center"):
                    cx, cy = int(loc["center"][0]), int(loc["center"][1])
                    if kw == "集体任务" and cy > 100:
                        if _safe_tap(cx, cy, f"OCR:{kw}"):
                            out["reason"] = f"ocr_{kw}"
                            return out
                    if kw == "神社" and cy > 550:
                        if _safe_tap(cx, cy, f"OCR:{kw}"):
                            out["reason"] = f"ocr_{kw}"
                            return out

        # On real panel, nothing left to claim/submit → honest stop
        if on_panel:
            idle_n = int(getattr(self, "_cm_panel_idle", 0) or 0) + 1
            self._cm_panel_idle = idle_n
            if idle_n >= 3:
                out.update({"stop": True, "reason": "panel_done_or_blocked", "via": "idle3"})
                return out
            out["reason"] = "panel_wait"
            return out
        # false panel (shop/close FP): do not idle-stop

        out["reason"] = "cm_wait"
        return out


    def ensure_courtyard_scroll_expanded(self, image=None, *, do_tap: bool = True) -> dict:
        """NIGHT_NOV8_SCROLL -- courtyard bottom dock must stay expanded; never tap avatar."""
        from standalone.match import match_asset
        img = image if image is not None else self.screenshot()
        out = {"ok": True, "acted": False, "expanded": False, "reason": "", "night_nov8_scroll": True}
        # t87u_wq3: never scroll-thrash during post-goto explore/fight
        if getattr(self, "_wq_fight_after_goto", False) or self.task == "WantedQuests":
            try:
                page = (self.guess_page(img) or {}).get("page")
            except Exception:
                page = None
            if page in ("page_chapter_select", "page_exploration", "page_exp_main", "page_battle", "page_battle_prepare"):
                out.update({"expanded": True, "reason": "wq_explore_skip_scroll", "ok": True, "skip_scroll": True})
                return out
            try:
                st = match_asset(img, "I_E_SETTINGS_BUTTON")
                if st.get("ok") and float(st.get("score") or 0) >= 0.85:
                    out.update({"expanded": True, "reason": "wq_map_skip_scroll", "ok": True, "skip_scroll": True})
                    return out
            except Exception:
                pass
        # OCR dock visibility
        hits = [str(h.get("text") or "") for h in (self.ocr_locate_keyword(img, "", None).get("hits") or [])]
        # NIGHT_NOV8B2_SCROLL_PAGE_GUARD -- never scroll-tap on 祈愿/guild panels
        # t87u_wq2: never SCROLL_BODY on 悬赏封印 panel (1193,652 hits 追踪/取消)
        _blob = " ".join(hits)
        if any(k in _blob for k in ("碎片不足", "发布心愿", "捐赠记录", "道具祈愿", "按昵称搜索")) or (
            "祈愿" in _blob and "探索" not in hits
        ):
            out.update({"expanded": False, "reason": "not_courtyard_guild_wish", "ok": False})
            return out
        if ("悬赏封印" in _blob) or ("悬赏" in _blob and "追踪" in _blob) or ("前往探索" in _blob and "领取" in _blob):
            out.update({"expanded": True, "reason": "wq_panel_skip_scroll", "ok": True, "skip_scroll": True})
            return out
        if any(k in _blob for k in ("地域鬼王", "今日挑战", "地域最强")):
            out.update({"expanded": True, "reason": "area_boss_skip_scroll", "ok": True, "skip_scroll": True})
            return out
        dock_keys = ("图鉴", "组队", "阴阳寮", "商店", "式神录", "好友", "阴阳术")
        dock_ok = sum(1 for k in dock_keys if k in hits) >= 2
        try:
            close_m = match_asset(img, "I_MAIN_SCROLL_CLOSE")
        except Exception:
            close_m = {"ok": False}
        if dock_ok and not close_m.get("ok"):
            out.update({"expanded": True, "reason": "already_expanded"})
            return out
        if not do_tap or self.read_only:
            out.update({"expanded": bool(dock_ok), "reason": "read_only_or_no_tap"})
            return out
        # expand taps — bottom-right scroll only
        targets = []
        try:
            exp_m = match_asset(img, "I_MAIN_SCROLL_EXPAND")
            if exp_m.get("ok") and exp_m.get("center"):
                targets.append(("I_MAIN_SCROLL_EXPAND", list(exp_m["center"])))
        except Exception:
            pass
        if close_m.get("ok") and close_m.get("center"):
            cx, cy = close_m["center"]
            targets.append(("near_close", [cx - 20, min(700, cy + 10)]))
        targets.append(("SCROLL_BODY", list(getattr(self, "SCROLL_BODY_CENTER", (1193, 652)))))
        for tag, (cx, cy) in targets:
            if self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))):
                continue
            if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) or self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))):
                continue
            if cy < 500:  # scroll is bottom-right only
                continue
            self.tap_xy(int(cx), int(cy))
            out.update({"acted": True, "reason": f"tap_{tag}", "center": [int(cx), int(cy)]})
            import time as _t
            _t.sleep(0.9)
            img2 = self.screenshot()
            hits2 = [str(h.get("text") or "") for h in (self.ocr_locate_keyword(img2, "", None).get("hits") or [])]
            dock2 = sum(1 for k in dock_keys if k in hits2) >= 2
            try:
                close2 = match_asset(img2, "I_MAIN_SCROLL_CLOSE")
            except Exception:
                close2 = {"ok": False}
            if dock2 and not close2.get("ok"):
                out["expanded"] = True
                return out
        # final check
        img3 = self.screenshot()
        hits3 = [str(h.get("text") or "") for h in (self.ocr_locate_keyword(img3, "", None).get("hits") or [])]
        out["expanded"] = sum(1 for k in dock_keys if k in hits3) >= 2
        if not out["expanded"]:
            out["ok"] = False
            out["reason"] = out.get("reason") or "scroll_still_collapsed"
        return out

    def short_run_step(self, image=None, *, do_tap: bool = True) -> dict:

        """One native prefer/stop tick. Thin short-run without OAS ScriptTask."""
        self._ku_skip_prefer_once = False
        img = image if image is not None else self.screenshot()
        actions = []
        reason = None
        stopped = False
        # Global co-op wanted invite ('协助悬赏封印') popup interception (OAS _burst semantics)
        try:
            from standalone.wanted_invite import detect_wanted_invite, handle_wanted_invite
            wi = detect_wanted_invite(img, input_color="bgr", profile=self.profile_name)
            if wi.get("present"):
                if do_tap and not self.read_only:
                    def _wi_ev(row: dict) -> None:
                        self._emit(
                            type="action",
                            page="dialog_wanted_invite",
                            label="I_G_ACCEPT" if row.get("action") == "accept" else f"wanted_{row.get('action')}",
                            conf=1.0,
                            source="wanted_invite",
                            tag="WANTED_INVITE_ACCEPT" if row.get("action") == "accept" else "WANTED_INVITE_HANDLE",
                            **row,
                        )
                    _raw_shot = (
                        getattr(self.device, "_raw_screenshot", None)
                        if getattr(self, "device", None) is not None
                        else None
                    )
                    wi_res = handle_wanted_invite(
                        screenshot_fn=_raw_shot or self.screenshot,
                        tap_fn=self.tap_xy,
                        initial_image=img,
                        input_color="bgr",
                        profile=self.profile_name,
                        on_event=_wi_ev,
                    )
                    actions.append({"kind": "wanted_invite", **{k: wi_res.get(k) for k in ("handled", "count", "accepted", "actions")}})
                    if wi_res.get("handled"):
                        return {
                            "profile": self.profile_name, "task": self.task,
                            "page": "dialog_wanted_invite",
                            "actions": actions, "stopped": False,
                            "reason": "wanted_invite_handled",
                            "prepare_clicked": self.prepare_clicked,
                            "backend": "standalone", "oas_imported": False,
                        }
                else:
                    actions.append({"kind": "wanted_invite_detected", "action": wi.get("action"), "reward_kind": wi.get("reward_kind"), "xy": list(wi["click_xy"])})
        except Exception as _wi_exc:
            actions.append({"kind": "wanted_invite_err", "error": f"{type(_wi_exc).__name__}: {_wi_exc}"[:120]})
        # t87u_wq5: early WQ — ALWAYS tap 准备 drum when visible before STOP; never BI-stop while drum up
        if self.task == "WantedQuests":
            try:
                from standalone.match import match_asset as _ma_early
                _bi = _ma_early(img, "I_BATTLE_INFO")
                _ph = _ma_early(img, "I_PREPARE_HIGHLIGHT")
                _pd = _ma_early(img, "I_PREPARE_DARK")
                real_bi = bool(_bi.get("ok") and float(_bi.get("score") or 0) >= 0.80)
                real_prep = (
                    (_ph.get("ok") and float(_ph.get("score") or 0) >= 0.72)
                    or (_pd.get("ok") and float(_pd.get("score") or 0) >= 0.72)
                )
                if real_prep and not self.prepare_clicked:
                    prep = self.tap_prepare(img, do_tap=do_tap)
                    actions.append({"kind": "prepare_early", **prep})
                    if do_tap:
                        import time as _t
                        _t.sleep(0.55)
                        img = self.screenshot()
                        _bi = _ma_early(img, "I_BATTLE_INFO")
                        _ph = _ma_early(img, "I_PREPARE_HIGHLIGHT")
                        _pd = _ma_early(img, "I_PREPARE_DARK")
                        real_bi = bool(_bi.get("ok") and float(_bi.get("score") or 0) >= 0.80)
                        real_prep = (
                            (_ph.get("ok") and float(_ph.get("score") or 0) >= 0.72)
                            or (_pd.get("ok") and float(_pd.get("score") or 0) >= 0.72)
                        )
                    if self.prepare_clicked and real_bi:
                        self._emit(type="action", page="page_battle", label=None,
                                   conf=float(_bi.get("score") or 0), source="stop",
                                   tag="STOP_ON_BATTLE", reason="entered_battle", via="prepare_then_battle")
                        return {
                            "profile": self.profile_name, "task": self.task, "page": "page_battle",
                            "actions": actions, "stopped": True, "reason": "entered_battle",
                            "prepare_clicked": True, "backend": "standalone", "oas_imported": False,
                        }
                    return {
                        "profile": self.profile_name, "task": self.task,
                        "page": "page_battle_prepare",
                        "actions": actions, "stopped": False,
                        "reason": "need_prepare" if not self.prepare_clicked else "prepare_clicked_wait_battle",
                        "prepare_clicked": self.prepare_clicked, "backend": "standalone", "oas_imported": False,
                    }
                if real_bi and not real_prep:
                    self._emit(type="action", page="page_battle", label=None,
                               conf=float(_bi.get("score") or 0), source="stop",
                               tag="STOP_ON_BATTLE", reason="entered_battle",
                               via="I_BATTLE_INFO_no_drum", prepare_clicked=False,
                               note="auto_or_midfight_no_prepare_drum")
                    return {
                        "profile": self.profile_name, "task": self.task, "page": "page_battle",
                        "battle": {"page": "page_battle", "score": float(_bi.get("score") or 0)},
                        "actions": actions, "stopped": True, "reason": "entered_battle",
                        "prepare_clicked": self.prepare_clicked, "backend": "standalone", "oas_imported": False,
                        "honest_no_drum": True,
                    }
            except Exception as _early_exc:
                actions.append({"kind": "wq_early_err", "error": f"{type(_early_exc).__name__}: {_early_exc}"[:120]})
        # NIGHT_NOV8_SCROLL_STEP (after WQ early stop — never scroll mid-battle)
        try:
            if not (self.task == "WantedQuests" and getattr(self, "_wq_fight_after_goto", False)):
                img0 = img
                _sc = self.ensure_courtyard_scroll_expanded(img0, do_tap=do_tap)
                if _sc.get("acted"):
                    img = self.screenshot()
        except Exception:
            pass
        # NIGHT14_CHAT_BEFORE_DT -- collapse chat before Daily/courtyard taps
        # t87u-cmfix: skip on CollectiveMissions (guild title 阴阳寮 was FP → coord_656_394 thrash)
        chat_act = None
        if self.task != "CollectiveMissions":
            try:
                chat_act = self.ensure_chat_sidebar_closed(img, do_tap=do_tap, reason="short_run_step")
                if chat_act.get("closed") and do_tap and not self.read_only:
                    actions.append({"kind": "chat_collapse", **chat_act})
                    time.sleep(0.25)
                    img = self.screenshot()
            except Exception as exc:
                chat_act = {"closed": False, "error": f"{type(exc).__name__}: {exc}"}
        battle = self.detect_battle(img)
        lobby = self.guess_page(img)
        page = battle.get("page") if battle.get("page") != "unknown" else lobby.get("page")

        # t94u_CFC_EXECUTE: legal+confident CfC tap before native prefer (RyouToppa only).
        # Hard dialogs (exit cancel / Hunt start-Q) still run first below when present.
        # Illegal / low-conf / missing candidate / unsafe page -> fall through native/OAS.
        if (
            do_tap
            and not self.read_only
            and self.task == "RyouToppa"
            and not battle.get("exit_dialog")
            and not battle.get("netherworld_start_question")
        ):
            try:
                from tools.liquid_play import maybe_cfc_execute
                _ep = int(getattr(self, "_cfc_episode_step", 0) or 0)
                _cfc = maybe_cfc_execute(
                    self, img, page=page, battle=battle,
                    episode_step=_ep, area_mask=int(getattr(self, "_cfc_area_mask", 0) or 0),
                    do_tap=do_tap,
                )
                self._cfc_episode_step = _ep + 1
                actions.append({"kind": "cfc_decide", **{k: _cfc.get(k) for k in (
                    "executed", "reason", "prediction", "confidence", "would_accept",
                    "abstain_reason", "page", "tap", "execute_flag", "legal_labels",
                ) if k in _cfc}})
                if _cfc.get("executed"):
                    self._emit(type="action", page=page, label=_cfc.get("prediction"),
                               conf=float(_cfc.get("confidence") or 0), source="cfc",
                               tag="CFC_EXECUTE", reason=_cfc.get("reason"),
                               tap=_cfc.get("tap"))
                    return {
                        "profile": self.profile_name, "task": self.task, "page": page,
                        "actions": actions, "stopped": False, "reason": "cfc_tapped",
                        "cfc": _cfc, "prepare_clicked": self.prepare_clicked,
                        "backend": "standalone", "oas_imported": False,
                    }
            except Exception as _cfc_exc:
                actions.append({
                    "kind": "cfc_err",
                    "error": ("%s: %s" % (type(_cfc_exc).__name__, _cfc_exc))[:200],
                })

        # t86u_HUNT_NETHER: start-round question BEFORE exit-cancel (same gold/red chrome)
        if battle.get("netherworld_start_question") or (
            self.task == "Hunt" and prefer.must_confirm_netherworld_start(
                None, battle.get("matches") or {}
            )
        ):
            conf = self.confirm_netherworld_start(img, do_tap=do_tap)
            actions.append({"kind": "netherworld_start_confirm", **conf})
            if do_tap and conf.get("ok"):
                time.sleep(0.45)
                img = self.screenshot()
                battle = self.detect_battle(img)
                page = battle.get("page") if battle.get("page") != "unknown" else page
        elif battle.get("exit_dialog"):
            # Always cancel leave; never confirm. (Not netherworld start.)
            cancel = self.cancel_exit_dialog(img, do_tap=do_tap)
            actions.append({"kind": "exit_cancel", **cancel})
            if do_tap:
                time.sleep(0.35)
                img = self.screenshot()
                battle = self.detect_battle(img)
                page = battle.get("page") if battle.get("page") != "unknown" else page

        # Hunt 阴界 detail: bottom-left 挑战 (OAS I_NW_CHALLAGE) before generic prefer
        if (not battle.get("netherworld_start_question")
                and self.task == "Hunt"
                and page not in ("page_battle", "page_battle_prepare", "page_battle_team", "page_main")
                and not self.prepare_clicked):
            try:
                ch = match_asset(img, "I_NW_CHALLAGE")
            except FileNotFoundError:
                ch = {}
            if ch.get("ok") and ch.get("center") and float(ch.get("score") or 0) >= 0.75:
                hunt_ch = self.tap_hunt_nether_challenge(img, do_tap=do_tap)
                actions.append({"kind": "hunt_nether_challenge", **hunt_ch})
                if do_tap and hunt_ch.get("ok"):
                    time.sleep(0.45)
                    img = self.screenshot()
                    battle = self.detect_battle(img)
                    page = battle.get("page") if battle.get("page") != "unknown" else page

        # Hunt + DemonEncounter + WantedQuests: prepare (准备 drum) before STOP
        # t87u_wq3: WQ after 前往 must tap 准备 then STOP on real page_battle
        if (self.task in ("Hunt", "DemonEncounter", "WantedQuests")
                and page in ("page_battle_prepare", "page_battle_team")
                and not self.prepare_clicked):
            prep = self.tap_prepare(img, do_tap=do_tap)
            actions.append({"kind": "prepare", **prep})
            if do_tap:
                time.sleep(0.55)
                img = self.screenshot()
                battle = self.detect_battle(img)
                page = battle.get("page") if battle.get("page") != "unknown" else page
            # t87u_wq4: second drum poke if still prepare
            if (not self.prepare_clicked) or page == "page_battle_prepare":
                prep2 = self.tap_prepare(img, do_tap=do_tap)
                actions.append({"kind": "prepare_retry", **prep2})
                if do_tap:
                    time.sleep(0.55)
                    img = self.screenshot()
                    battle = self.detect_battle(img)
                    page = battle.get("page") if battle.get("page") != "unknown" else page

        stop, why = self.should_stop(page)
        # NIGHT21c_WQ_BATTLE_DEFER -- WantedQuests: ignore lobby/exploration chrome false page_battle
        # until seal/panel entered or I_WQSE_FIRE / prepare proves real combat.
        if stop and why == "entered_battle" and self.task == "WantedQuests":
            # t87u_wq5: if 准备 drum visible → need_prepare (never STOP yet)
            fire = False
            battle_info = False
            drum = False
            try:
                from standalone.match import match_asset as _ma
                fm = _ma(img, "I_WQSE_FIRE")
                fire = bool(fm.get("ok") and float(fm.get("score") or 0) >= 0.85)
                bi = _ma(img, "I_BATTLE_INFO")
                battle_info = bool(bi.get("ok") and float(bi.get("score") or 0) >= 0.80)
                ph = _ma(img, "I_PREPARE_HIGHLIGHT")
                pd = _ma(img, "I_PREPARE_DARK")
                drum = (
                    (ph.get("ok") and float(ph.get("score") or 0) >= 0.72)
                    or (pd.get("ok") and float(pd.get("score") or 0) >= 0.72)
                )
            except Exception:
                pass
            if drum and not getattr(self, "prepare_clicked", False):
                stop, why = False, "need_prepare"
            else:
                real = bool(getattr(self, "prepare_clicked", False) or fire or battle_info)
                if not real:
                    stop, why = False, ""

        completion = None
        if stop:
            stopped = True
            reason = why
            self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                       tag="STOP_ON_BATTLE", reason=reason)
        # NIGHT15_AFFAIRS_HOME_STOP -- after ONE_COMPLETE, page_main ends Daily cleanly
        # NIGHT15b_ONE_COMPLETE_DRAINED -- 2x ONE_COMPLETE FP => drained
        if (not stopped) and self.task == "DailyTrifles":
            if (not self.affairs_done) and int(self.one_complete_streak or 0) >= 2 and page != "page_courtyard_affairs":
                self.affairs_done = True
            if (not self.affairs_done) and int(self.one_complete_streak or 0) >= 3:
                self.affairs_done = True
            if self.affairs_done or (self.affairs_one_complete and page == "page_main"):
                # Nov-8e: defer drain until wish attempted when guild_wish_priority
                if bool(getattr(self, "guild_wish_priority", False)) and not bool(getattr(self, "_guild_wish_attempted", False)):
                    stopped = False
                    reason = "defer_drain_for_wish"
                else:
                    stopped = True
                    reason = "courtyard_drained" if self.affairs_one_complete else "affairs_done"
                if stopped and self.affairs_one_complete and page == "page_main":
                    self.affairs_done = True
                    reason = "courtyard_drained"
                if stopped and int(self.one_complete_streak or 0) >= 3:
                    reason = "courtyard_drained"
                self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                           tag="NIGHT15_AFFAIRS_HOME_STOP", reason=reason,
                           back_streak=self.back_streak,
                           one_complete_streak=self.one_complete_streak)
        # NIGHT16_KU_OCR_STOP -- hung/already_carded/no_cards via detect_ku_place
        if (not stopped) and self.task == "KekkaiUtilize":
            try:
                ku = self.detect_ku_place(img)
            except Exception as exc:
                ku = {"reason": "", "error": f"{type(exc).__name__}: {exc}"}
            kr = ku.get("reason") or ""
            if kr in ("hung", "already_carded", "no_cards"):
                # NIGHT16b: require growth/utilize context; never stop on realm hub EMPTY FP
                growthish = page in ("page_growth", "page_guild_realm_growth",
                                     "page_guild_realm_utilize", "page_kekkai_utilize")
                tried = bool(self.ku_auto_fill_click or self.ku_confirm_click or self.ku_place_add
                             or self.ku_friend_plus_click or self.ku_friend_path_used)
                if kr == "no_cards" and page in ("page_guild_realm_utilize", "page_kekkai_utilize"):
                    stopped = True
                elif kr in ("hung", "already_carded") and (tried or growthish) and not ku.get("has_slot"):
                    stopped = True
                elif tried and kr in ("hung", "already_carded", "no_cards"):
                    stopped = True
                if stopped:
                    reason = kr
                    self.ku_done_reason = kr
                    self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                               tag="NIGHT16_KU_STOP", reason=kr, ku=ku.get("reason"))
                    completion = {"stop": True, "reason": kr, "ku": ku}
            # t81u_HARVEST_HOOK -- realm harvest bubble before foster
            if self.task == "KekkaiUtilize" and (not stopped) and do_tap and not self.read_only and not getattr(self, "_ku_harvest_done", False):
                try:
                    hv = self.ku_realm_harvest_step(img, do_tap=True)
                    if hv.get("acted"):
                        actions.append({"kind": "ku_harvest", **hv})
                        self._ku_skip_prefer_once = True
                        img = self.screenshot()
                except Exception as _hv_exc:
                    actions.append({"kind": "ku_harvest_err", "error": str(_hv_exc)[:160]})
            # NIGHT17_KU_FRIEND_HOOK -- reusable friend-foster before prefer thrash
            if (not stopped) and do_tap and not self.read_only:
                try:
                    ff = self.ku_friend_foster_step(img, do_tap=True)
                except Exception as exc:
                    ff = {"acted": False, "stop": False, "error": f"{type(exc).__name__}: {exc}"}
                if ff.get("stop") and ff.get("reason") in ("hung", "already_carded"):
                    stopped = True
                    reason = ff["reason"]
                    self.ku_done_reason = reason
                    self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                               tag="NIGHT17_KU_ALREADY", reason=reason, ff=ff)
                    completion = {"stop": True, "reason": reason, "ff": ff}
                elif ff.get("acted"):
                    actions = list(ff.get("actions") or [])
                    self._emit(type="action", page=page, label=ff.get("reason"), conf=1.0,
                               source="night17_friend_foster", tag="NIGHT17_KU_FRIEND", ff=ff)
                    # skip prefer this tick — friend path owns the tap
                    stopped = False
                    reason = ff.get("reason") or reason
                    completion = {"friend_foster": ff}
                    # jump past prefer by marking a soft skip
                    self._ku_skip_prefer_once = True
        # t87u_AB_LEAVE_HOOK -- panel close vs exit-cancel before prefer
        if (not stopped) and self.task == "AreaBoss":
            try:
                abd = self.ab_leave_depth_step(img, do_tap=do_tap)
            except Exception as exc:
                abd = {"acted": False, "stop": False, "error": f"{type(exc).__name__}: {exc}"}
            if abd.get("reason") == "exit_cancel" and abd.get("acted"):
                actions.append({"kind": "ab_exit_cancel", **abd})
                self._ku_skip_prefer_once = True
                self._emit(type="action", page=page, label="exit_cancel", conf=1.0,
                           source="t87u_ab", tag="AB_EXIT_CANCEL", abd=abd)
            elif abd.get("acted") and abd.get("reason") == "ab_close_red":
                actions.append({"kind": "ab_close_red", **abd})
                self._ku_skip_prefer_once = True
                self._emit(type="action", page=page, label="I_AB_CLOSE_RED", conf=1.0,
                           source="t87u_ab", tag="AB_CLOSE_RED", abd=abd)
                if do_tap and not self.read_only:
                    import time as _t
                    _t.sleep(0.45)
                    img = self.screenshot()
                    page = (self.guess_page(img) or {}).get("page") or page
            elif abd.get("reason") == "exit_cancel":
                actions.append({"kind": "ab_exit_cancel_miss", **abd})

        # NIGHT19_DAILY_CHAIN_HOOK -- OCR nav for CM/WT/WP/WQ before prefer
        if (not stopped) and do_tap and not self.read_only and self.task in (
            "CollectiveMissions", "WeeklyTrifles", "WeeklyPurchase", "WantedQuests",
        ):
            try:
                # NIGHT20_WP_DEPTH_HOOK
                if self.task == "WeeklyPurchase":
                    wd = self.wp_shrine_depth_step(img, do_tap=True)
                    if wd.get("stop"):
                        stopped = True
                        reason = wd.get("reason") or "already_bought"
                        actions.append({"kind": "wp_shrine_stop", **wd})
                        self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                                   tag="WP_SHRINE", reason=reason)
                    elif wd.get("acted"):
                        actions.append({"kind": "wp_shrine", **wd})
                        if do_tap and not self.read_only:
                            import time as _t
                            _t.sleep(0.55)
                            img = self.screenshot()
                            page = (self.guess_page(img) or {}).get("page") or page
                # t87u-de-search: DemonEncounter 首领 once then wait (OAS find_boss)
                if self.task == "DemonEncounter" and not stopped:
                    ds = self.demon_boss_search_step(img, do_tap=True)
                    if ds.get("stop"):
                        stopped = True
                        reason = ds.get("reason") or "de_stop"
                        actions.append({"kind": "de_search_stop", **ds})
                        self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                                   tag="DE_SEARCH", reason=reason)
                    elif ds.get("acted") or ds.get("reason") in ("searching_wait", "boss_cool_wait", "de_search_idle"):
                        actions.append({"kind": "de_search", **ds})
                        if ds.get("acted"):
                            self._ku_skip_prefer_once = True
                            if do_tap and not self.read_only:
                                import time as _t
                                _t.sleep(0.55)
                                img = self.screenshot()
                                page = (self.guess_page(img) or {}).get("page") or page
                        elif ds.get("reason") in ("searching_wait", "boss_cool_wait"):
                            self._ku_skip_prefer_once = True

                # t87u-gap CM depth beyond panel_idle
                if self.task == "CollectiveMissions" and not stopped:
                    cd = self.collective_missions_depth_step(img, do_tap=True)
                    if cd.get("stop"):
                        stopped = True
                        reason = cd.get("reason") or "cm_stop"
                        actions.append({"kind": "cm_depth_stop", **cd})
                        self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                                   tag="CM_DEPTH", reason=reason)
                    elif cd.get("acted"):
                        actions.append({"kind": "cm_depth", **cd})
                        self._ku_skip_prefer_once = True
                        if do_tap and not self.read_only:
                            import time as _t
                            _t.sleep(0.55)
                            img = self.screenshot()
                            page = (self.guess_page(img) or {}).get("page") or page

                # NIGHT21_WQ_DEPTH_HOOK
                if self.task == "WantedQuests" and not stopped:
                    wd = self.wq_seal_depth_step(img, do_tap=True)
                    if wd.get("stop"):
                        stopped = True
                        reason = wd.get("reason") or "already_done"
                        actions.append({"kind": "wq_seal_stop", **wd})
                        self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                                   tag="WQ_SEAL", reason=reason)
                    elif wd.get("acted"):
                        actions.append({"kind": "wq_seal", **wd})
                        self._ku_skip_prefer_once = True
                        if do_tap and not self.read_only:
                            import time as _t
                            _t.sleep(0.55)
                            img = self.screenshot()
                            page = (self.guess_page(img) or {}).get("page") or page
                # skip daily OCR same tick if WQ/CM depth already acted/stopped
                if self.task in ("WantedQuests", "CollectiveMissions") and (stopped or getattr(self, "_ku_skip_prefer_once", False)):
                    dc = {"acted": False, "stop": False, "skipped": "depth"}
                else:
                    dc = self.daily_chain_ocr_step(img, do_tap=True)
            except Exception as exc:
                dc = {"acted": False, "stop": False, "error": f"{type(exc).__name__}: {exc}"}
            if dc.get("stop") and dc.get("reason"):
                stopped = True
                reason = dc["reason"]
                self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                           tag="NIGHT19_DAILY_STOP", reason=reason, dc=dc)
                completion = {"stop": True, "reason": reason, "dc": dc}
            elif dc.get("acted"):
                self._emit(type="action", page=page, label=dc.get("reason"), conf=1.0,
                           source="night19_daily_ocr", tag="NIGHT19_DAILY_OCR", dc=dc)
                self._ku_skip_prefer_once = True
                completion = {"daily_ocr": dc}
        if not stopped and not getattr(self, "_ku_skip_prefer_once", False):
            # NIGHT8_COMPLETION_DETECT -- OCR may stop on quota/already_done/result continue
            try:
                completion = self.detect_completion(img)
            except Exception as exc:
                completion = {"stop": False, "error": f"{type(exc).__name__}: {exc}"}
            if completion.get("stop"):
                # NIGHT19b_OCR_COMPLETION_SCRUB + NIGHT19c_DAILY_ALREADY_GATE
                reason = completion.get("reason") or completion.get("ocr_reason") or "ocr_complete"
                try:
                    from standalone.local_ocr import (
                        scrub_false_already_done,
                        classify_daily_chain_text,
                    )
                    blob = completion.get("text") or ""
                    if reason == "already_done" and self.task in (
                        "CollectiveMissions", "WeeklyTrifles", "WeeklyPurchase", "WantedQuests",
                    ):
                        try:
                            full = self.ocr_locate_keyword(img, "", None)
                            hits = [h for h in (full.get("hits") or []) if h.get("text")]
                            blob = " ".join(str(h.get("text") or "") for h in hits) or blob
                        except Exception:
                            pass
                        dcls = classify_daily_chain_text(blob)
                        scrubbed = scrub_false_already_done(reason, blob)
                        if dcls.get("reason") != "already_done":
                            completion = dict(completion)
                            completion["stop"] = False
                            reason = ""
                        else:
                            reason = scrubbed or reason
                            if reason == "":
                                completion = dict(completion)
                                completion["stop"] = False
                    else:
                        scrubbed = scrub_false_already_done(reason, blob)
                        if reason == "already_done" and scrubbed == "":
                            completion = dict(completion)
                            completion["stop"] = False
                            reason = ""
                        else:
                            reason = scrubbed or reason
                except Exception:
                    pass
            if completion.get("stop"):
                stopped = True
                reason = completion.get("reason") or completion.get("ocr_reason") or "ocr_complete"
                self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                           tag="OCR_COMPLETION", reason=reason,
                           ocr_reason=completion.get("ocr_reason"), text=completion.get("text"))
        
        # NIGHT23_GUILD_WISH_DEPTH hook
        if self.task == "DailyTrifles" and not stopped:
            try:
                gw = self.guild_wish_depth_step(img, do_tap=True)
                if gw.get("stop"):
                    stopped = True
                    reason = gw.get("reason") or "guild_wish_stop"
                    actions.append({"kind": "guild_wish_stop", **gw})
                    self._emit(type="action", page=page, label=None, conf=0.0, source="stop",
                               tag="GUILD_WISH", reason=reason)
                elif gw.get("acted"):
                    actions.append({"kind": "guild_wish", **gw})
                    self._ku_skip_prefer_once = True
            except Exception as _gw_exc:
                actions.append({"kind": "guild_wish_err", "error": str(_gw_exc)[:160]})

# NIGHT21e_HONOR_SKIP_PREFER -- depth/OCR acted this tick: do not pink-close over seal
        if not stopped and not getattr(self, "_ku_skip_prefer_once", False):
            # follow prefer: first undeferred clickable asset
            for label in self.prefer_list(page):
                if prefer.should_defer_label(self.task, page, label):
                    continue
                aid = label.split(":", 1)[-1]
                # NIGHT16_KU_TAP_GUARD -- page-gate EMPTY/寄; cap same-aid thrash
                if self.task == "KekkaiUtilize":
                    # NIGHT16c: never BACK thrash on realm hub before 育成/place
                    _back = {"I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK",
                             "I_UI_BACK_RED"}
                    if aid in _back and page in ("page_kekkai", "page_guild_realm",
                                                  "page_growth", "page_guild_realm_growth"):
                        if int(self.ku_auto_fill_click or 0) == 0 and int(self.ku_place_add or 0) == 0:
                            actions.append({"kind": "prefer_skip_ku_back_hub",
                                            "label": label, "page": page})
                            continue
                    _ku_place = {"I_U_EMPTY_CARD", "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2",
                                 "I_DETECT_EMPTY_3", "I_U_ADD_1", "I_U_ADD_2",
                                 "I_UTILIZE_ADD", "I_AUTO_FILL", "I_RS_NO_ADD"}
                    if aid in _ku_place:
                        gate = self.ku_page_ok(img, page=page)
                        if not gate.get("ok"):
                            actions.append({"kind": "prefer_skip_ku_page_gate",
                                            "label": label, "page": page,
                                            "gate": gate.get("page")})
                            continue
                    if aid == "I_U_EMPTY_CARD":
                        # EMPTY only as no_cards signal — never thrash-tap
                        actions.append({"kind": "prefer_skip_ku_empty_card_tap",
                                        "label": label})
                        continue
                    # NIGHT17_UTILIZE_ADD_CAP -- UTILIZE_ADD/AUTO_FILL/ADD: 1 tap then skip
                    _cap1 = {"I_UTILIZE_ADD", "I_AUTO_FILL", "I_U_ADD_1", "I_U_ADD_2",
                             "I_RS_SMART_EXCHANGE"}
                    _lim = 1 if aid in _cap1 else 2
                    if self.ku_last_aid == aid and int(self.ku_same_aid_streak or 0) >= _lim:
                        actions.append({"kind": "prefer_skip_ku_same_aid",
                                        "label": label, "streak": self.ku_same_aid_streak,
                                        "cap": _lim, "night17": True})
                        continue
                # NIGHT14_MAIL_ONCE -- enter once, claim, leave; never re-enter
                if self.task == "DailyTrifles":
                    _open = {"I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"}
                    _claim = {"I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL", "I_HARVEST_MAIL_CONFIRM"}
                    if self.mail_done and aid in (_open | _claim):
                        actions.append({"kind": "prefer_skip_mail_done", "label": label})
                        continue
                    if self.mail_entered and (not self.mail_claimed) and aid in _open:
                        actions.append({"kind": "prefer_skip_mail_reenter", "label": label})
                        continue
                    if self.mail_claimed and (not self.mail_done) and aid in (_open | {"I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL"}):
                        actions.append({"kind": "prefer_skip_mail_after_claim", "label": label})
                        continue
                    # NIGHT15b_ONE_COMPLETE_CAP -- template FP after drained
                    if aid == "I_ONE_COMPLETE" and int(self.one_complete_streak or 0) >= 2:
                        actions.append({"kind": "prefer_skip_one_complete_cap",
                                        "label": label, "streak": self.one_complete_streak})
                        self.affairs_one_complete = True
                        # allow one BACK path next; mark done if already backed
                        if self.back_streak >= 1:
                            self.affairs_done = True
                        continue
                    # NIGHT15_BACK_CAP -- never BACK spam on home / after affairs done
                    _back = {"I_DT_COURTYARD_BACK", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE",
                             "I_UI_BACK_RED", "I_UI_BACK_CIRCLE"}
                    if aid in _back:
                        if page == "page_main" or self.affairs_done:
                            actions.append({"kind": "prefer_skip_back_home",
                                            "label": label, "page": page,
                                            "affairs_done": self.affairs_done})
                            continue
                        if self.affairs_one_complete and self.back_streak >= 2:
                            actions.append({"kind": "prefer_skip_back_cap",
                                            "label": label, "streak": self.back_streak})
                            self.affairs_done = True
                            continue
                        if self.back_streak >= 3:
                            actions.append({"kind": "prefer_skip_back_streak",
                                            "label": label, "streak": self.back_streak})
                            continue
                try:
                    m = self.match(aid, img)  # NIGHT_NOV8B: avatar/topbar rejected inside match()
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center") and do_tap and not self.read_only:
                    cx, cy = m["center"]
                    # NIGHT_NOV8K_MAIL_ROI -- OAS top-right ROI; 式神录 FP impossible in ROI.
                    # Threshold 0.72 (was COPY2 0.85 fullframe); mid-band COPY still gated below.
                    if self.task == "DailyTrifles" and aid in ("I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"):
                        _sc = float(m.get("score") or 0)
                        _cx, _cy = int(cx), int(cy)
                        _tr = (1127, 0, 1127+61, 0+56)  # OAS roi_back absolute box
                        _in_tr = (_tr[0] <= _cx <= _tr[2] and _tr[1] <= _cy <= _tr[3])
                        if aid == "I_HARVEST_MAIL_COPY" and not _in_tr:
                            # mid-band optional only; reject bottom-right 式神录-ish
                            if _cy >= 560 or _cx >= 1100:
                                actions.append({"kind": "prefer_skip_mail_fp_band", "label": label,
                                                "aid": aid, "score": _sc, "xy": [_cx, _cy], "nov8k": True})
                                continue
                            _thr = 0.80
                        else:
                            # top-right openers
                            if not _in_tr and aid in ("I_HARVEST_MAIL", "I_DT_HARVEST_MAIL_COPY2"):
                                actions.append({"kind": "prefer_skip_mail_outside_tr", "label": label,
                                                "aid": aid, "score": _sc, "xy": [_cx, _cy], "nov8k": True})
                                continue
                            _thr = 0.72
                        if _sc < _thr:
                            actions.append({"kind": "prefer_skip_mail_weak", "label": label,
                                            "aid": aid, "score": _sc, "thr": _thr, "nov8k": True})
                            continue
                    # NIGHT20_BAN_NEXT_PERIOD -- 黑蛋误跳
                    if aid == "I_S_NEXT_PERIOD":
                        actions.append({"kind": "prefer_skip_next_period", "label": label})
                        continue
                    # t87u_AB_LEAVE -- never confirm battle-exit; AB_CLOSE only top-right ROI
                    if self.task == "AreaBoss":
                        if aid in prefer.CONFIRM_LEAVE_ASSETS or aid in (
                            "I_E_EXIT_CONFIRM", "I_UI_CONFIRM_SAMLL", "I_UI_CONFIRM",
                        ):
                            actions.append({"kind": "prefer_skip_ab_confirm_leave", "label": label})
                            continue
                        if aid == "I_AB_CLOSE_RED":
                            if page in ("page_battle", "page_battle_prepare", "page_battle_team"):
                                actions.append({"kind": "prefer_skip_ab_close_in_battle", "label": label})
                                continue
                            if not prefer.ab_close_center_ok(int(cx), int(cy)):
                                actions.append({"kind": "prefer_skip_ab_close_roi", "label": label,
                                                "center": [int(cx), int(cy)]})
                                continue
                    # NIGHT_NOV8B4 -- avatar hard on page_main; BACK/close ok off-main
                    _wl = ("I_OVERLAY_CLOSE_PINK", "I_LOVE_CLOSE_LUCK_RED",
                           "I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE",
                           "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_UI_BACK_RED",
                           "I_UI_BACK_CIRCLE", "I_DT_COURTYARD_BACK", "I_RED_CLOSE",
                           "I_AB_CLOSE_RED")
                    _page = str(page or getattr(self, "_last_page", "") or "")
                    if self._in_rect((cx, cy), getattr(self, "AVATAR_PROFILE_BAN", (0, 0, 220, 140))):
                        if _page == "page_main" or aid not in _wl:
                            continue
                    if self._in_rect((cx, cy), self.TOP_BAR_SUSHI_AVOID) and aid not in _wl:
                        continue
                    # chat close only if inside collapse gate
                    if aid in ("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE"):
                        if not self._in_rect((cx, cy), self.CHAT_COLLAPSE_GATE):
                            actions.append({"kind": "prefer_skip_chat_gate", "label": label,
                                            "center": [cx, cy], "score": m.get("score")})
                            continue
                    # t87u-de-search: never re-tap 首领 while searching / cool
                    if self.task == "DemonEncounter" and aid in ("I_DE_BOSS", "I_DE_BOSS_BEST", "I_DE_FIND"):
                        import time as _t
                        _cool = float(getattr(self, "_de_boss_cool_until", 0) or 0)
                        _searching = bool(getattr(self, "_de_boss_searching", False))
                        if _searching or _t.time() < _cool:
                            actions.append({"kind": "prefer_skip_de_boss_search", "label": label,
                                            "cool_left": max(0.0, _cool - _t.time()),
                                            "searching": _searching})
                            continue
                    self.tap_xy(cx, cy)
                    actions.append({"kind": "prefer_tap", "label": label, "center": [cx, cy],
                                    "score": m.get("score")})
                    if aid in ("I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK"):
                        self.prepare_clicked = True
                    # t87u-de-search: prefer tapped 首领 → start cool/search window
                    if self.task == "DemonEncounter" and aid in ("I_DE_BOSS", "I_DE_BOSS_BEST"):
                        import time as _t
                        self._de_boss_tapped = True
                        self._de_boss_searching = True
                        self._de_boss_cool_until = _t.time() + 8.0
                        self._de_center_taps = 0
                    # NIGHT16_KU_STATE_ON_TAP
                    if self.task == "KekkaiUtilize":
                        if self.ku_last_aid == aid:
                            self.ku_same_aid_streak = int(self.ku_same_aid_streak or 0) + 1
                        else:
                            self.ku_same_aid_streak = 1
                            self.ku_last_aid = aid
                        if aid in ("I_U_ENTER_REALM", "I_KU_GUILD_REALM"):
                            self.ku_enter_click = int(self.ku_enter_click or 0) + 1
                        if aid in ("I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2",
                                   "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3",
                                   "I_RS_NO_ADD"):
                            self.ku_place_add = int(self.ku_place_add or 0) + 1
                        if aid in ("I_AUTO_FILL", "I_RS_SMART_EXCHANGE"):
                            self.ku_auto_fill_click = int(self.ku_auto_fill_click or 0) + 1
                            self.ku_place_add = int(self.ku_place_add or 0) + 1
                        if aid in ("I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE", "I_UI_CONFIRM_YES"):
                            self.ku_confirm_click = int(self.ku_confirm_click or 0) + 1
                    # NIGHT14_MAIL_ONCE state / NIGHT_NOV8J records FP revert
                    if self.task == "DailyTrifles":
                        if aid in ("I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"):
                            self.mail_entered = True
                            # brief verify: 式神录/阵容 => not mail
                            try:
                                import time as _t
                                _t.sleep(0.35)
                                _img2 = self.screenshot()
                                _blob = " ".join(
                                    str(h.get("text") or "")
                                    for h in (self.ocr_locate_keyword(_img2, "", None).get("hits") or [])
                                    if h.get("text")
                                )
                                _pg = (self.guess_page(_img2) or {}).get("page") or ""
                                if (
                                    any(k in _blob for k in ("式神录", "阵容", "助手", "摄影档案"))
                                    and "邮件" not in _blob and "邮箱" not in _blob
                                ) or _pg in ("page_growth", "page_guild_realm_growth", "page_shikigami_records"):
                                    self.mail_entered = False
                                    actions.append({"kind": "mail_open_fp_records", "aid": aid,
                                                    "page": _pg, "nov8j": True})
                                    for _ba in ("I_UI_BACK_BLUE", "I_UI_BACK_YELLOW"):
                                        try:
                                            _bm = match_asset(_img2, _ba)
                                        except Exception:
                                            continue
                                        if _bm.get("ok") and _bm.get("center"):
                                            self.tap_xy(*_bm["center"])
                                            actions.append({"kind": "mail_fp_leave", "aid": _ba})
                                            break
                            except Exception as _exc:
                                actions.append({"kind": "mail_fp_check_err",
                                                "error": f"{type(_exc).__name__}: {_exc}"[:120]})
                        if aid in ("I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL", "I_HARVEST_MAIL_CONFIRM", "I_UI_CONFIRM_YES"):
                            self.mail_entered = True
                            self.mail_claimed = True
                        if self.mail_claimed and aid in ("I_RED_CLOSE", "I_DT_COURTYARD_BACK", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                            self.mail_done = True
                        if aid in ("I_ENTER_COURTYARD_AFFAIRS", "I_ONE_COMPLETE"):
                            self.mail_done = True
                        # NIGHT15_AFFAIRS_STATE
                        _back = {"I_DT_COURTYARD_BACK", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE",
                                 "I_UI_BACK_RED", "I_UI_BACK_CIRCLE"}
                        if aid == "I_ENTER_COURTYARD_AFFAIRS":
                            self.affairs_entered = True
                            self.back_streak = 0
                        if aid == "I_ONE_COMPLETE":
                            self.affairs_one_complete = True
                            self.affairs_entered = True
                            self.back_streak = 0
                            self.one_complete_streak = int(self.one_complete_streak or 0) + 1
                            if self.one_complete_streak >= 2:
                                # drained FP: treat as done after next back or immediately if home
                                pass
                        elif aid in _back:
                            self.back_streak = int(self.back_streak or 0) + 1
                            if self.affairs_one_complete and self.back_streak >= 1 and self.one_complete_streak >= 2:
                                self.affairs_done = True
                            elif self.affairs_one_complete and self.back_streak >= 2:
                                self.affairs_done = True
                        else:
                            self.back_streak = 0
                            if aid not in ("I_REWARD", "I_UI_CONFIRM_YES", "I_L_COLLECT"):
                                self.one_complete_streak = 0
                    break
                if m.get("ok"):
                    actions.append({"kind": "prefer_match", "label": label, "score": m.get("score"),
                                    "center": m.get("center")})
                    break

        ocr_prep = None
        ocr_auto = None
        try:
            if page in ("page_battle_prepare", "page_battle", "unknown"):
                ocr_prep = self.ocr_prepare_hint(img)
                ocr_auto = self.ocr_battle_auto_hint(img)
        except Exception as exc:
            ocr_prep = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        return {
            "profile": self.profile_name,
            "task": self.task,
            "page": page,
            "battle": battle,
            "lobby": {"page": lobby.get("page"), "score": lobby.get("score")},
            "prefer": self.prefer_list(page),
            "actions": actions,
            "stopped": stopped,
            "reason": reason,
            "prepare_clicked": self.prepare_clicked,
            "ocr_prepare": ocr_prep,
            "ocr_auto": ocr_auto,
            "completion": completion,
            "oas_imported": False,
            "backend": "standalone",
            # NIGHT15 flags
            "mail_done": self.mail_done,
            "affairs_one_complete": self.affairs_one_complete,
            "affairs_done": self.affairs_done,
            "back_streak": self.back_streak,
        }

    def short_run(self, *, max_steps: int = 8, do_tap: bool = True, stop_event=None) -> dict:
        # NIGHT_NOV8_SCROLL_HOOK -- expand courtyard scroll before any task taps; never avatar
        # NIGHT_NOV8B_MAIN_GATE -- require scroll expanded (+ try page_main) before short_run steps
        try:
            for _gate_i in range(3):
                _sc = self.ensure_courtyard_scroll_expanded(do_tap=do_tap)
                _img_g = self.screenshot()
                try:
                    _pg = (self.guess_page(_img_g) or {}).get("page")
                except Exception:
                    _pg = None
                _hits = [str(h.get("text") or "") for h in (self.ocr_locate_keyword(_img_g, "", None).get("hits") or [])]
                _dock = sum(1 for k in ("图鉴", "组队", "阴阳寮", "式神录", "商店") if k in _hits) >= 2
                if _sc.get("expanded") and (_pg == "page_main" or _dock or ("探索" in _hits)):
                    break
        except Exception:
            pass
        # NIGHT7_FIRST_FRAME -- freeze on first battle/prepare/result frame.
        freeze_pages = ("page_battle", "page_battle_prepare", "page_battle_result")
        steps = []
        reason = "budget_exhausted"
        for i in range(max_steps):
            if stop_event is not None and stop_event.is_set():
                reason = "user_stop"
                break
            row = self.short_run_step(do_tap=do_tap)
            row["i"] = i
            page = row.get("page")
            # Belt-and-suspenders: freeze on first REAL battle frame.
            # t87u_wq3: Hunt/Demon/WQ must tap 准备 before STOP — never freeze on prepare alone.
            if page in freeze_pages and not row.get("stopped"):
                prep_first = (
                    page == "page_battle_prepare"
                    and self.task in ("Hunt", "DemonEncounter", "WantedQuests")
                )
                # t87u_wq4: defer WQ page_battle FP only when I_BATTLE_INFO is weak
                wq_battle_fp = False
                if page == "page_battle" and self.task == "WantedQuests" and not self.prepare_clicked:
                    try:
                        from standalone.match import match_asset as _ma_n7
                        _bi = _ma_n7(row.get("_img") or self._last_image, "I_BATTLE_INFO") if False else None
                    except Exception:
                        _bi = None
                    # use fresh screenshot score via should_stop path; here re-check
                    try:
                        from standalone.match import match_asset as _ma_n7b
                        _img2 = self.screenshot()
                        _bi = _ma_n7b(_img2, "I_BATTLE_INFO")
                        real_bi = bool(_bi.get("ok") and float(_bi.get("score") or 0) >= 0.80)
                    except Exception:
                        real_bi = False
                    wq_battle_fp = not real_bi
                    if real_bi:
                        row["stopped"] = True
                        row["reason"] = "entered_battle"
                        row["night7_real_battle_info"] = True
                if row.get("stopped"):
                    pass
                elif prep_first and not self.prepare_clicked:
                    row["night7_defer_prepare"] = True
                elif prep_first and self.prepare_clicked and page != "page_battle":
                    row["night7_defer_after_prepare"] = True
                elif wq_battle_fp:
                    row["night7_defer_wq_battle_fp"] = True
                else:
                    row["stopped"] = True
                    row["reason"] = row.get("reason") or "entered_battle"
                    row["night7_first_frame_freeze"] = True
            steps.append(row)
            self._emit(type="action", i=i, page=page, source="native",
                       tag="NATIVE_SHORT_STEP", stopped=row.get("stopped"),
                       reason=row.get("reason"))
            if row.get("stopped"):
                reason = row.get("reason") or "entered_battle"
                break
            # NIGHT12_EXPLORATION_SETTLE -- map→battle / challenge-start needs >0.35s
            settle = 0.35
            acts = row.get("actions") or []
            if self.task in ("Exploration", "WantedQuests"):
                for a in acts:
                    blob = str(a)
                    if any(x in blob for x in (
                        "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                        "I_E_CHALLENGE_START", "I_E_EXPLORATION_CLICK",
                        "I_E_EXPLORATION_OPEN", "I_BATTLE_START",
                        "I_WQC_FIRE", "wqc_fire", "explore_", "goto_", "前往",
                        "prepare",
                    )):
                        settle = 1.05
                        break
            time.sleep(settle)
        # Rewrite budget_exhausted if any step already proved battle entry.
        if reason == "budget_exhausted":
            for s in steps:
                if s.get("page") in freeze_pages or s.get("stopped"):
                    reason = s.get("reason") or "entered_battle"
                    break
        stats = {
            "actions": len(steps),
            "reason": reason,
            "prepare_clicked": self.prepare_clicked,
            "backend": "standalone",
            "oas_imported": False,
            "task": self.task,
            "profile": self.profile_name,
            "last_page": steps[-1].get("page") if steps else None,
            "first_frame_stop": reason == "entered_battle",
        }
        self._emit(type="done", stats=stats)
        return {"stats": stats, "steps": steps}

    def analyze_image(self, image_bgr: np.ndarray) -> dict:
        """Offline prefer/stop evaluation on a still (no device)."""
        wanted_invite = {"present": False}
        try:
            from standalone.wanted_invite import detect_wanted_invite
            wanted_invite = detect_wanted_invite(image_bgr, input_color="bgr", profile=self.profile_name)
        except Exception:
            pass
        battle = self.detect_battle(image_bgr)
        # lobby checks without screenshot()
        checks = [
            ("page_main", "I_CHECK_MAIN"),
            ("page_town", "I_CHECK_TOWN"),
            ("page_exploration", "I_CHECK_EXPLORATION"),
            ("page_guild", "I_CHECK_GUILD"),
            ("page_daily", "I_CHECK_DAILY"),
            ("page_demon", "I_CHECK_DEMON_ENCOUNTER"),
            ("page_hunt", "I_CHECK_HUNT"),
            ("page_kekkai_toppa", "I_TOPPA_RECORD"),
            ("page_kekkai_toppa", "I_RYOU_TOPPA"),
            ("page_realm_raid", "I_REALM_RAID"),
        ]
        lobby = {"page": "unknown", "score": 0.0, "matches": {}}
        for page, aid in checks:
            try:
                m = match_asset(image_bgr, aid)
            except FileNotFoundError:
                continue
            lobby["matches"][page] = {"ok": m["ok"], "score": m["score"]}
            if m["ok"] and m["score"] > lobby["score"]:
                lobby["page"] = page
                lobby["score"] = m["score"]
        page = battle.get("page") if battle.get("page") != "unknown" else lobby.get("page")
        # Hunt prepare gate simulation
        prep_clicked = self.prepare_clicked
        if self.task == "Hunt" and page == "page_battle" and not prep_clicked:
            prep_clicked = True
        stop, why = prefer.stop_on_battle(
            self.task, page, prepare_clicked=prep_clicked,
            env_stop=os.environ.get("TOMOE_STOP_ON_BATTLE", "1"),
        )
        ocr_prep = None
        try:
            ocr_prep = self.ocr_prepare_hint(image_bgr)
        except Exception as exc:
            ocr_prep = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {
            "page": "dialog_wanted_invite" if wanted_invite.get("present") else page,
            "battle": battle,
            "lobby": lobby,
            "prefer": prefer.prefer_for(self.task, page),
            "would_stop": stop,
            "reason": why if stop else None,
            "exit_dialog": battle.get("exit_dialog"),
            "wanted_invite": wanted_invite,
            "ocr_prepare": ocr_prep,
            "oas_imported": False,
            "backend": "standalone",
        }

    def save_png(self, path: Path, image=None) -> Path:
        img = image if image is not None else self._dev().image
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("imencode failed")
        path.write_bytes(buf.tobytes())
        return path


def live_runner_standalone_bridge(live_runner, profile_name: str | None = None, *, read_only: bool = False):
    """Optional LiveRunner hook: attach StandaloneDevice without replacing OAS ScriptTask.

    Sets live_runner.standalone_device; default _setup / Demon/Hunt paths stay untouched.
    Call explicitly from tools when De-OAS overlay is wanted.
    """
    name = profile_name or getattr(live_runner, "config_name", "tomoe1")
    dev = StandaloneDevice.from_profile(name, read_only=read_only)
    live_runner.standalone_device = dev
    live_runner.device_backend = "standalone"
    return dev
