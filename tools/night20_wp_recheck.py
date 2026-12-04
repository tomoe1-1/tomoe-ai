# -*- coding: utf-8 -*-
"""Night-20 dual WeeklyPurchase shrine depth proofs (buy-or-honest-stop)."""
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
from standalone.native_prefer import prefer_for
from standalone.local_ocr import classify_daily_chain_text

OUT = ROOT / "data" / "deoas_night20"
BOT = Path(r"F:\tomoe-bot") / "deoas_night20"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"
TOP_BAR = (320, 0, 1080, 110)


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def in_top_bar(x, y):
    return TOP_BAR[0] <= x <= TOP_BAR[2] and TOP_BAR[1] <= y <= TOP_BAR[3]


def leave_to_main(loop, steps=12):
    for _ in range(steps):
        img = loop.screenshot()
        page = (loop.guess_page(img) or {}).get("page")
        if page == "page_main":
            return page
        # chat/overlay first
        try:
            chat = loop.ensure_chat_sidebar_closed(img, do_tap=True, reason="leave_main")
            if chat.get("closed"):
                time.sleep(0.6)
                continue
        except Exception:
            pass
        for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK"):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center") and m["center"][0] < 220:
                loop.tap_xy(*m["center"])
                time.sleep(0.85)
                break
        else:
            if page == "page_guild":
                loop.tap_xy(38, 47)
                time.sleep(0.85)
            else:
                loop.tap_xy(38, 47)
                time.sleep(0.85)
    return (loop.guess_page(loop.screenshot()) or {}).get("page")


def flag_topbar(acts):
    bad = []
    for a in acts or []:
        for key in ("center", "tapped"):
            xy = a.get(key) if isinstance(a, dict) else None
            if not xy and isinstance(a, dict) and isinstance(a.get("actions"), list):
                continue
            if xy and len(xy) >= 2:
                x, y = int(xy[0]), int(xy[1])
                if in_top_bar(x, y):
                    via = str(a.get("via") or a.get("kind") or a.get("label") or a.get("tap") or "")
                    if "pink" in via.lower() or "close" in via.lower() or "OVERLAY" in via:
                        continue
                    if 880 <= x <= 1100 and 70 <= y <= 180:
                        continue  # pink ROI
                    if x >= 1080:
                        continue  # top-right close strip
                    bad.append({"xy": [x, y], "a": {k: a.get(k) for k in list(a)[:8]}})
    return bad


def run_wp(name: str, steps: int = 16) -> dict:
    import cv2

    loop = NativePlayLoop(name)
    loop.task = "WeeklyPurchase"
    loop.read_only = False
    leave_to_main(loop)
    img = loop.screenshot()
    cv2.imwrite(str(OUT / f"{name}_WP_pre.png"), img)
    out = {
        "device": name,
        "task": "WeeklyPurchase",
        "ts": ts(),
        "steps": [],
        "reason": "",
        "status": "",
        "night": 20,
    }
    out["pre_page"] = (loop.guess_page(img) or {}).get("page")
    for i in range(steps):
        row = loop.short_run_step(do_tap=True)
        page = row.get("page") or (loop.guess_page() or {}).get("page")
        reason = row.get("reason") or ""
        stopped = bool(row.get("stopped") or row.get("stop"))
        acts = row.get("actions") or row.get("taps") or []
        bad = flag_topbar(acts)
        # also scan nested
        for a in acts:
            if isinstance(a, dict) and a.get("actions"):
                bad.extend(flag_topbar(a["actions"]))
        out["steps"].append(
            {
                "i": i,
                "page": page,
                "stopped": stopped,
                "reason": reason,
                "actions": acts,
                "topbar_bad": bad,
            }
        )
        log(name, "WP", i, "page", page, "stop", stopped, "reason", reason, "bad", bad)
        if bad:
            out["topbar_violation"] = True
        if stopped and reason:
            out["reason"] = reason
            out["status"] = str(reason).upper()
            break
        time.sleep(0.5)
    else:
        out["reason"] = out["reason"] or "step_cap"
        out["status"] = "PARTIAL"
    img2 = loop.screenshot()
    cv2.imwrite(str(OUT / f"{name}_WP_post.png"), img2)
    out["post_page"] = (loop.guess_page(img2) or {}).get("page")
    try:
        hits = [
            (h.get("center"), h.get("text"))
            for h in (loop.ocr_locate_keyword(img2, "", None).get("hits") or [])
            if h.get("text")
        ]
        out["post_ocr"] = hits[:24]
        blob = " ".join(str(t) for _, t in hits)
        out["post_classify"] = classify_daily_chain_text(blob)
    except Exception as exc:
        out["post_ocr_error"] = f"{type(exc).__name__}: {exc}"
    # final chat dismiss
    try:
        chat = loop.ensure_chat_sidebar_closed(img2, do_tap=True, reason="wp_end")
        out["chat_end"] = chat
        time.sleep(0.45)
        img3 = loop.screenshot()
        cv2.imwrite(str(OUT / f"{name}_WP_final.png"), img3)
    except Exception as exc:
        out["chat_end_err"] = f"{type(exc).__name__}: {exc}"
    log(name, "WP FINAL", out["status"], out["reason"], out["post_page"])
    (OUT / f"{name}_WP_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def main():
    from server import schedules

    sched = schedules.list_schedules()
    assert sched.get("enabled") is False
    live = ROOT / "trace" / "live.py"
    live_mtime = datetime.fromtimestamp(live.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    assert live_mtime == LIVE_MTIME

    # unit checks
    pl_summon = prefer_for("WeeklyPurchase", "page_summon")
    pl_battle = prefer_for("WeeklyPurchase", "page_battle")
    unit = {
        "prefer_has_shrine": "click:I_S_SUMMON_TO_SHRINE" in pl_summon,
        "prefer_has_buy": "click:I_S_BUY_BLACK" in pl_summon,
        "prefer_no_next_period": "click:I_S_NEXT_PERIOD" not in pl_summon
        and "click:I_S_NEXT_PERIOD" not in pl_battle,
        "depth_step": hasattr(NativePlayLoop, "wp_shrine_depth_step"),
        "sold_classify": classify_daily_chain_text("黑蛋 已购买 售罄").get("reason")
        == "already_bought",
        "next_period_ocr": classify_daily_chain_text("神龛 下期 刷新").get("reason")
        == "already_bought",
        "no_currency": classify_daily_chain_text("购买 勾玉不足 黑蛋").get("reason")
        == "no_currency",
        "chat_top_bar": "TOP_BAR_SUSHI_AVOID = (320, 0, 1080, 110)"
        in Path("standalone/native_runner.py").read_text(encoding="utf-8"),
        "pink": "I_OVERLAY_CLOSE_PINK"
        in Path("standalone/native_prefer.py").read_text(encoding="utf-8"),
        "live_frozen": live_mtime == LIVE_MTIME,
        "schedules_enabled": bool(sched.get("enabled")),
    }
    log("unit", unit)
    assert unit["prefer_has_shrine"] and unit["prefer_has_buy"] and unit["prefer_no_next_period"]
    assert unit["depth_step"] and unit["sold_classify"] and unit["no_currency"]
    assert unit["chat_top_bar"] and not unit["schedules_enabled"] and unit["live_frozen"]

    results = {}
    for name in ("tomoe1", "tomoe2"):
        log("===", name, "WeeklyPurchase ===")
        try:
            results[name] = run_wp(name)
        except Exception as exc:
            results[name] = {
                "device": name,
                "status": "ERROR",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            log(name, "ERROR", exc)

    summary = {
        "night": 20,
        "ts": ts(),
        "tz": "Asia/Shanghai",
        "unit": unit,
        "live_py_mtime": live_mtime,
        "schedules_enabled": False,
        "chat_safety": {
            "TOP_BAR": "(320,0)-(1080,110)",
            "pink_x": "I_OVERLAY_CLOSE_PINK",
            "edge": [656, 394],
            "kept": True,
        },
        "results": results,
        "closed": [
            "Copied OAS shrine assets I_S_* (buy/confirm/sold); I_S_NEXT_PERIOD detect-only never prefer",
            "prefer_for WP shrine depth on summon/mall/battle-misclass",
            "wp_shrine_depth_step buy-or-already_bought/no_currency",
        ],
        "next_knife": "WantedQuests seal asset; or WP white-egg variants if black-only incomplete",
        "safe_timers_later": [
            "DT+KU first",
            "CM/WT watched",
            "WP after dual green tonight",
            "never enable master overnight",
        ],
    }
    (OUT / "night20_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for p in OUT.glob("*"):
        if p.is_file() and p.stat().st_size < 25_000_000:
            try:
                shutil.copy2(p, BOT / p.name)
            except Exception as exc:
                log("mirror_fail", p.name, exc)
    log("SUMMARY", "schedules", False, "live", live_mtime)
    for k, v in results.items():
        log("RESULT", k, v.get("status"), v.get("reason"), "topbar", v.get("topbar_violation"))
    return summary


if __name__ == "__main__":
    main()
