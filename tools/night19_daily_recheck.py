# -*- coding: utf-8 -*-
"""Night-19 dual short proofs for daily-chain tasks (CM/WT/WP); schedules master untouched."""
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

OUT = ROOT / "data" / "deoas_night19"
BOT = Path(r"F:\tomoe-bot") / "deoas_night19"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def leave_growth(loop, name, steps=8):
    for i in range(steps):
        img = loop.screenshot()
        page = (loop.guess_page(img) or {}).get("page")
        if page in ("page_main", "page_guild"):
            return page
        for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK", "I_CHAT_CLOSE_BUTTON"):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center") and m["center"][0] < 200:
                loop.tap_xy(*m["center"])
                time.sleep(0.85)
                break
        else:
            loop.tap_xy(38, 47)
            time.sleep(0.85)
    return (loop.guess_page(loop.screenshot()) or {}).get("page")


def run_task(name: str, task: str, steps: int = 12) -> dict:
    import cv2
    loop = NativePlayLoop(name)
    loop.task = task
    loop.read_only = False
    leave_growth(loop, name)
    img = loop.screenshot()
    cv2.imwrite(str(OUT / f"{name}_{task}_pre.png"), img)
    out = {"device": name, "task": task, "ts": ts(), "steps": [], "reason": "", "status": ""}
    out["pre_page"] = (loop.guess_page(img) or {}).get("page")
    for i in range(steps):
        row = loop.short_run_step(do_tap=True)
        page = row.get("page") or (loop.guess_page() or {}).get("page")
        reason = row.get("reason") or ""
        stopped = bool(row.get("stopped") or row.get("stop"))
        out["steps"].append({
            "i": i, "page": page, "stopped": stopped, "reason": reason,
            "actions": row.get("actions") or row.get("taps"),
        })
        log(name, task, "i", i, "page", page, "stop", stopped, "reason", reason)
        if stopped and reason:
            out["reason"] = reason
            out["status"] = str(reason).upper()
            break
        # also check daily ocr stop via detect
        time.sleep(0.55)
    else:
        out["reason"] = out["reason"] or "step_cap"
        out["status"] = "PARTIAL"
    img2 = loop.screenshot()
    cv2.imwrite(str(OUT / f"{name}_{task}_post.png"), img2)
    out["post_page"] = (loop.guess_page(img2) or {}).get("page")
    # OCR blob for honesty
    try:
        hits = [(h.get("center"), h.get("text")) for h in (loop.ocr_locate_keyword(img2, "", None).get("hits") or []) if h.get("text")]
        out["post_ocr"] = hits[:20]
    except Exception as exc:
        out["post_ocr_error"] = f"{type(exc).__name__}: {exc}"
    log(name, task, "FINAL", out["status"], out["reason"], out["post_page"])
    return out


def main():
    from server import schedules
    sched = schedules.list_schedules()
    assert sched.get("enabled") is False, "master must stay false"
    live = ROOT / "trace" / "live.py"
    live_mtime = datetime.fromtimestamp(live.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    unit = {
        "prefer_cm": "CollectiveMissions" in Path("standalone/native_prefer.py").read_text(encoding="utf-8"),
        "daily_ocr_step": hasattr(NativePlayLoop, "daily_chain_ocr_step"),
        "live_frozen": live_mtime == LIVE_MTIME,
        "schedules_enabled": bool(sched.get("enabled")),
    }
    log("unit", unit)
    # Highest impact late-night: CM + WT on guild; WP from courtyard
    plan = [
        ("tomoe2", "CollectiveMissions"),
        ("tomoe2", "WeeklyTrifles"),
        ("tomoe1", "WeeklyPurchase"),
        ("tomoe1", "CollectiveMissions"),
    ]
    devices = {}
    for name, task in plan:
        key = f"{name}:{task}"
        log("===", key, "===")
        try:
            devices[key] = run_task(name, task)
        except Exception as exc:
            devices[key] = {"device": name, "task": task, "status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
            log(key, "ERROR", exc)

    gap = {
        "DailyTrifles": {"native": "ready", "depth": "courtyard_drained", "prefer": "yes", "note": "mail-once+drained"},
        "KekkaiUtilize": {"native": "ready", "depth": "hung/already_carded", "prefer": "yes", "note": "friend-foster night17"},
        "CollectiveMissions": {"native": "wired_n19", "depth": "already_done/claimed", "prefer": "yes", "note": "OCR 集体任务+神社"},
        "WeeklyTrifles": {"native": "wired_n19", "depth": "already_done/claimed", "prefer": "yes", "note": "OCR 摸鱼行动"},
        "WeeklyPurchase": {"native": "wired_n19", "depth": "already_bought", "prefer": "yes", "note": "OCR 召唤/神龛; thin buy assets"},
        "WantedQuests": {"native": "partial", "depth": "already_done|entered_battle", "prefer": "thin", "note": "STOP_ON_BATTLE; seal asset missing"},
        "DemonEncounter": {"native": "STOP_ON_BATTLE", "depth": "entered_battle", "prefer": "generic", "note": "evening timer"},
        "Hunt": {"native": "STOP_ON_BATTLE", "depth": "entered_battle", "prefer": "yes", "note": "evening timer"},
        "Exploration": {"native": "ready", "depth": "entered_battle", "prefer": "yes", "note": "short_stop flow"},
    }
    summary = {
        "night": 19,
        "ts": ts(),
        "tz": "Asia/Shanghai",
        "unit": unit,
        "live_py_mtime": live_mtime,
        "schedules_enabled": False,
        "gap_matrix": gap,
        "results": devices,
        "safe_timers_later": [
            "t_morning → daily_chain after DT/CM/WT/WP native depths green",
            "t_1730 → evening_events Demon (STOP_ON_BATTLE) when awake",
            "t_1905 → Hunt STOP_ON_BATTLE when awake",
            "NEVER enable master overnight without watching first tick",
        ],
        "note": "NIGHT19 daily-chain prefer/OCR; master schedules remain false",
    }
    (OUT / "night19_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "gap_matrix.json").write_text(json.dumps(gap, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in OUT.glob("*"):
        if p.is_file():
            shutil.copy2(p, BOT / p.name)
    log("SUMMARY schedules_enabled", False, "live", live_mtime)
    return summary


if __name__ == "__main__":
    main()
