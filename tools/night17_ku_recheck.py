# -*- coding: utf-8 -*-
"""De-OAS night-17 dual KU recheck via production ku_friend_foster_step (no live.py)."""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"F:\tomoe-ai")
sys.path.insert(0, str(ROOT))
from standalone.native_runner import NativePlayLoop
from standalone.match import match_asset

OUT = ROOT / "data" / "deoas_night17"
BOT = Path(r"F:\tomoe-bot") / "deoas_night17"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_one(name: str, steps: int = 14) -> dict:
    loop = NativePlayLoop(name)
    loop.task = "KekkaiUtilize"
    loop.read_only = False
    out = {
        "device": name,
        "ts": ts(),
        "taps": [],
        "steps": [],
        "pre": None,
        "post": None,
        "reason": "",
        "status": "",
    }
    img = loop.screenshot()
    import cv2
    cv2.imwrite(str(OUT / f"{name}_pre.png"), img)
    already = loop.detect_ku_already(img)
    ku = loop.detect_ku_place(img)
    page = (loop.guess_page(img) or {}).get("page")
    out["pre"] = {"page": page, "already": {k: already.get(k) for k in ("reason", "timers", "has_plus", "has_own", "has_placeable")},
                  "ku": {k: ku.get(k) for k in ("reason", "has_slot", "auto_fill", "confirm")}}
    log(name, "pre", out["pre"])
    # honest early stop if already carded/hung on growth with no plus
    if already.get("reason") in ("already_carded", "hung") and not already.get("has_plus") and not already.get("has_placeable"):
        if page in ("page_growth", "page_guild_realm_growth", "page_kekkai", "page_guild_realm", "unknown"):
            # still enter growth from hub to verify timer if needed
            pass
    for i in range(steps):
        img = loop.screenshot()
        page = (loop.guess_page(img) or {}).get("page")
        already = loop.detect_ku_already(img)
        ku = loop.detect_ku_place(img)
        row = {"i": i, "page": page, "already": already.get("reason"), "ku": ku.get("reason"),
               "has_plus": already.get("has_plus"), "timers": already.get("timers")}
        # stop if honest terminal on growth
        if already.get("reason") in ("already_carded", "hung") and not already.get("has_plus") and not already.get("has_placeable"):
            if page in ("page_growth", "page_guild_realm_growth") or already.get("timers"):
                out["reason"] = already["reason"]
                out["status"] = already["reason"].upper()
                row["stop"] = True
                out["steps"].append(row)
                log(name, "STOP", already["reason"], already.get("timers"))
                break
        if ku.get("reason") in ("hung", "already_carded") and not ku.get("has_slot"):
            if page in ("page_growth", "page_guild_realm_growth") or loop.ku_confirm_click or loop.ku_friend_path_used:
                out["reason"] = ku["reason"]
                out["status"] = ku["reason"].upper()
                row["stop"] = True
                out["steps"].append(row)
                log(name, "STOP_KU", ku["reason"])
                break
        # production path
        ff = loop.ku_friend_foster_step(img, do_tap=True)
        row["ff"] = {k: ff.get(k) for k in ("acted", "reason", "stop", "actions")}
        out["steps"].append(row)
        log(name, "i", i, "page", page, "ff", ff.get("reason"), "acted", ff.get("acted"), "stop", ff.get("stop"))
        if ff.get("stop") and ff.get("reason") in ("hung", "already_carded"):
            out["reason"] = ff["reason"]
            out["status"] = ff["reason"].upper()
            break
        if ff.get("acted"):
            out["taps"].append(ff)
            time.sleep(0.95)
            continue
        # fallback: short_run_step (prefer + guards)
        srs = loop.short_run_step(do_tap=True)
        row["srs_stop"] = srs.get("stopped") or srs.get("stop")
        row["srs_reason"] = srs.get("reason")
        if srs.get("stopped") or srs.get("stop"):
            out["reason"] = srs.get("reason") or loop.ku_done_reason or "srs_stop"
            out["status"] = str(out["reason"]).upper()
            log(name, "SRS_STOP", out["reason"])
            break
        time.sleep(0.55)
    else:
        out["reason"] = out["reason"] or loop.ku_done_reason or "step_cap"
        out["status"] = out["status"] or "PARTIAL"

    img2 = loop.screenshot()
    import cv2
    cv2.imwrite(str(OUT / f"{name}_post.png"), img2)
    already2 = loop.detect_ku_already(img2)
    out["post"] = {
        "page": (loop.guess_page(img2) or {}).get("page"),
        "already": {k: already2.get(k) for k in ("reason", "timers", "has_plus", "has_own")},
        "counts": {
            "enter": loop.ku_enter_click,
            "place_add": loop.ku_place_add,
            "confirm": loop.ku_confirm_click,
            "friend_plus": loop.ku_friend_plus_click,
            "friend_enter": loop.ku_friend_enter_click,
            "bottom": loop.ku_bottom_shiki_click,
            "friend_path": loop.ku_friend_path_used,
        },
    }
    # final reason prefer post already
    if already2.get("reason") in ("already_carded", "hung") and not already2.get("has_plus"):
        out["reason"] = already2["reason"]
        out["status"] = already2["reason"].upper()
    log(name, "FINAL", out["status"], out["reason"], out["post"])
    return out


def main():
    from datetime import datetime as dt
    live = ROOT / "trace" / "live.py"
    live_mtime = dt.fromtimestamp(live.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    unit = {
        "friend_step": hasattr(NativePlayLoop, "ku_friend_foster_step"),
        "detect_already": hasattr(NativePlayLoop, "detect_ku_already"),
        "gold_confirm": (ROOT / "standalone" / "assets" / "play" / "I_KU_GOLD_CONFIRM.png").exists(),
        "live_frozen": live_mtime == LIVE_MTIME,
    }
    log("unit", unit)
    devices = {}
    for name in ("tomoe1", "tomoe2"):
        log("=== KU", name, "===")
        try:
            devices[name] = run_one(name)
        except Exception as exc:
            devices[name] = {"device": name, "status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
            log(name, "ERROR", exc)
    dual = all(
        (devices.get(n) or {}).get("reason") in ("hung", "already_carded")
        or str((devices.get(n) or {}).get("status") or "").lower() in ("hung", "already_carded")
        for n in ("tomoe1", "tomoe2")
    )
    summary = {
        "night": 17,
        "ts": ts(),
        "tz": "Asia/Shanghai",
        "unit": unit,
        "live_py_mtime": live_mtime,
        "live_py_unchanged": live_mtime == LIVE_MTIME,
        "schedules_enabled": False,
        "dual_ok": dual,
        "devices": devices,
        "note": "NIGHT17 production friend-foster wire + already_carded OCR stop + UTILIZE_ADD cap",
    }
    (OUT / "night17_ku_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in OUT.glob("*"):
        if p.is_file():
            shutil.copy2(p, BOT / p.name)
    log("SUMMARY dual_ok", dual, "live", live_mtime)
    return summary


if __name__ == "__main__":
    main()
