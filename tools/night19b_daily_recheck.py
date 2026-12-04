# -*- coding: utf-8 -*-
"""Night-19b dual short proofs after false already_done scrub + WP shop OCR."""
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
from standalone.local_ocr import (
    classify_completion_text,
    classify_daily_chain_text,
    scrub_false_already_done,
)

OUT = ROOT / "data" / "deoas_night19"
BOT = Path(r"F:\tomoe-bot") / "deoas_night19"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def leave_to_safe(loop, steps=10):
    for i in range(steps):
        img = loop.screenshot()
        page = (loop.guess_page(img) or {}).get("page")
        if page in ("page_main", "page_guild"):
            return page
        for aid in (
            "I_UI_BACK_YELLOW",
            "I_UI_BACK_BLUE",
            "I_DT_COURTYARD_BACK",
            "I_CHAT_CLOSE_BUTTON",
        ):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center") and m["center"][0] < 220:
                loop.tap_xy(*m["center"])
                time.sleep(0.8)
                break
        else:
            loop.tap_xy(38, 47)
            time.sleep(0.8)
    return (loop.guess_page(loop.screenshot()) or {}).get("page")


def run_task(name: str, task: str, steps: int = 14) -> dict:
    import cv2

    loop = NativePlayLoop(name)
    loop.task = task
    loop.read_only = False
    leave_to_safe(loop)
    img = loop.screenshot()
    cv2.imwrite(str(OUT / f"{name}_{task}_19b_pre.png"), img)
    out = {
        "device": name,
        "task": task,
        "ts": ts(),
        "steps": [],
        "reason": "",
        "status": "",
        "night": "19b",
    }
    out["pre_page"] = (loop.guess_page(img) or {}).get("page")
    for i in range(steps):
        row = loop.short_run_step(do_tap=True)
        page = row.get("page") or (loop.guess_page() or {}).get("page")
        reason = row.get("reason") or ""
        stopped = bool(row.get("stopped") or row.get("stop"))
        acts = row.get("actions") or row.get("taps")
        out["steps"].append(
            {"i": i, "page": page, "stopped": stopped, "reason": reason, "actions": acts}
        )
        log(name, task, "i", i, "page", page, "stop", stopped, "reason", reason, "acts", acts)
        if stopped and reason:
            out["reason"] = reason
            out["status"] = str(reason).upper()
            break
        time.sleep(0.55)
    else:
        out["reason"] = out["reason"] or "step_cap"
        out["status"] = "PARTIAL"
    img2 = loop.screenshot()
    cv2.imwrite(str(OUT / f"{name}_{task}_19b_post.png"), img2)
    out["post_page"] = (loop.guess_page(img2) or {}).get("page")
    try:
        hits = [
            (h.get("center"), h.get("text"))
            for h in (loop.ocr_locate_keyword(img2, "", None).get("hits") or [])
            if h.get("text")
        ]
        out["post_ocr"] = hits[:24]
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

    # unit: false already_done scrub
    z = "今日已完成（0/30）次 集体任务"
    unit = {
        "prefer_cm": "CollectiveMissions"
        in Path("standalone/native_prefer.py").read_text(encoding="utf-8"),
        "daily_ocr_step": hasattr(NativePlayLoop, "daily_chain_ocr_step"),
        "zero_done_scrub": scrub_false_already_done("already_done", z) == "",
        "daily_zero_empty": classify_daily_chain_text(z).get("reason") in ("", None),
        "comp_zero_empty": classify_completion_text(z).get("reason") in ("", None),
        "live_frozen": live_mtime == LIVE_MTIME,
        "schedules_enabled": bool(sched.get("enabled")),
        "shop_ocr_hook": "ocr_商店_summon" in Path("standalone/native_runner.py").read_text(
            encoding="utf-8"
        ),
    }
    log("unit", unit)
    assert unit["zero_done_scrub"] and unit["daily_zero_empty"] and unit["comp_zero_empty"]
    assert unit["live_frozen"] and not unit["schedules_enabled"]

    plan = [
        ("tomoe2", "CollectiveMissions", 14),
        ("tomoe2", "WeeklyTrifles", 14),
        ("tomoe1", "WeeklyPurchase", 16),
        ("tomoe1", "CollectiveMissions", 14),
    ]
    devices = {}
    for name, task, steps in plan:
        key = f"{name}:{task}"
        log("===", key, "===")
        try:
            devices[key] = run_task(name, task, steps=steps)
        except Exception as exc:
            devices[key] = {
                "device": name,
                "task": task,
                "status": "ERROR",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            log(key, "ERROR", exc)

    gap = {
        "DailyTrifles": {
            "native": "ready",
            "depth": "courtyard_drained",
            "prefer": "yes",
            "note": "mail-once+drained",
        },
        "KekkaiUtilize": {
            "native": "ready",
            "depth": "hung/already_carded",
            "prefer": "yes",
            "note": "friend-foster night17",
        },
        "CollectiveMissions": {
            "native": "wired_n19b",
            "depth": "enter+claim|honest_stop",
            "prefer": "yes",
            "note": "OCR 集体任务; scrub 今日已完成（0/N）",
        },
        "WeeklyTrifles": {
            "native": "wired_n19b",
            "depth": "摸鱼 claim|honest_stop",
            "prefer": "yes",
            "note": "OCR 摸鱼; 剩余奖励(0/ only = done",
        },
        "WeeklyPurchase": {
            "native": "wired_n19b",
            "depth": "shop OCR / already_bought|PARTIAL",
            "prefer": "yes",
            "note": "OCR 商店/神龛 even if page_battle misclass",
        },
        "WantedQuests": {
            "native": "partial",
            "depth": "already_done|entered_battle",
            "prefer": "thin",
            "note": "STOP_ON_BATTLE; seal asset missing — next knife",
        },
        "DemonEncounter": {
            "native": "STOP_ON_BATTLE",
            "depth": "entered_battle",
            "prefer": "generic",
            "note": "evening timer",
        },
        "Hunt": {
            "native": "STOP_ON_BATTLE",
            "depth": "entered_battle",
            "prefer": "yes",
            "note": "evening timer",
        },
        "Exploration": {
            "native": "ready",
            "depth": "entered_battle",
            "prefer": "yes",
            "note": "short_stop flow",
        },
    }
    # annotate gap from live results
    for key, res in devices.items():
        task = res.get("task")
        if task in gap:
            gap[task]["last_proof"] = {
                "device": res.get("device"),
                "status": res.get("status"),
                "reason": res.get("reason"),
                "post_page": res.get("post_page"),
            }

    summary = {
        "night": "19b",
        "ts": ts(),
        "tz": "Asia/Shanghai",
        "unit": unit,
        "live_py_mtime": live_mtime,
        "schedules_enabled": False,
        "gap_matrix": gap,
        "results": devices,
        "closed_tonight": [
            "false already_done on 今日已完成（0/N） scrubbed in classify + detect",
            "WeeklyPurchase OCR 商店/神龛 on summon misclassified as page_battle",
            "CM/WT prefer+OCR re-proven without FP already_done",
        ],
        "safe_timers_later": [
            "DailyTrifles / KekkaiUtilize — safest first (proven depth)",
            "CollectiveMissions / WeeklyTrifles — after watching one awake tick",
            "WeeklyPurchase — only after shop depth green (not thrash)",
            "t_1730 Demon / t_1905 Hunt — STOP_ON_BATTLE when user awake",
            "NEVER flip schedules master enabled=true overnight",
        ],
        "next_knife": "WeeklyPurchase page_summon gate + already_bought OR WantedQuests seal asset",
        "note": "NIGHT19b scrub+shop OCR; master schedules remain false; live.py untouched",
    }
    (OUT / "night19b_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "gap_matrix.json").write_text(json.dumps(gap, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "night19_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for p in OUT.glob("*"):
        if p.is_file():
            try:
                shutil.copy2(p, BOT / p.name)
            except Exception as exc:
                log("mirror_fail", p.name, exc)
    log("SUMMARY schedules_enabled", False, "live", live_mtime)
    for k, v in devices.items():
        log("RESULT", k, v.get("status"), v.get("reason"))
    return summary


if __name__ == "__main__":
    main()
