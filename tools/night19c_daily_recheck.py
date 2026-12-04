# -*- coding: utf-8 -*-
"""Night-19c dual short proofs: CM/WT depth + WP leave-guild→shop."""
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


def leave_to(loop, targets=("page_main", "page_guild"), steps=12, prefer_main=False):
    want = ("page_main",) if prefer_main else targets
    for _ in range(steps):
        img = loop.screenshot()
        page = (loop.guess_page(img) or {}).get("page")
        if page in want:
            return page
        if prefer_main and page == "page_guild":
            for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center") and m["center"][0] < 220:
                    loop.tap_xy(*m["center"])
                    time.sleep(0.9)
                    break
            else:
                loop.tap_xy(38, 47)
                time.sleep(0.9)
            continue
        for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK", "I_CHAT_CLOSE_BUTTON"):
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if m.get("ok") and m.get("center") and m["center"][0] < 220:
                loop.tap_xy(*m["center"])
                time.sleep(0.85)
                break
        else:
            loop.tap_xy(38, 47)
            time.sleep(0.85)
    return (loop.guess_page(loop.screenshot()) or {}).get("page")


def run_task(name: str, task: str, steps: int = 10) -> dict:
    import cv2

    loop = NativePlayLoop(name)
    loop.task = task
    loop.read_only = False
    prefer_main = task == "WeeklyPurchase"
    leave_to(loop, prefer_main=prefer_main)
    img = loop.screenshot()
    tag = f"{name}_{task}_19c"
    cv2.imwrite(str(OUT / f"{tag}_pre.png"), img)
    out = {
        "device": name,
        "task": task,
        "ts": ts(),
        "steps": [],
        "reason": "",
        "status": "",
        "night": "19c",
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
        log(name, task, "i", i, "page", page, "stop", stopped, "reason", reason)
        if stopped and reason:
            out["reason"] = reason
            out["status"] = str(reason).upper()
            break
        time.sleep(0.45)
    else:
        out["reason"] = out["reason"] or "step_cap"
        out["status"] = "PARTIAL"
    img2 = loop.screenshot()
    cv2.imwrite(str(OUT / f"{tag}_post.png"), img2)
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
    # honesty: if status already_done but OCR shows 0/30, mark FALSE_POSITIVE
    blob = " ".join(str(t) for _, t in (out.get("post_ocr") or []))
    if out["reason"] == "already_done" and (
        scrub_false_already_done("already_done", blob) == ""
        or classify_daily_chain_text(blob).get("reason") in ("", None)
    ):
        out["status"] = "FALSE_POSITIVE_ALREADY_DONE"
        out["honesty"] = "post_ocr contradicts already_done"
    log(name, task, "FINAL", out["status"], out["reason"], out["post_page"])
    # incremental save
    (OUT / f"{tag}_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def main():
    from server import schedules

    sched = schedules.list_schedules()
    assert sched.get("enabled") is False
    live = ROOT / "trace" / "live.py"
    live_mtime = datetime.fromtimestamp(live.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    z = "今日已完成（0/30）次 集体任务"
    unit = {
        "zero_scrub": scrub_false_already_done("already_done", z) == "",
        "daily_zero": classify_daily_chain_text(z).get("reason") in ("", None),
        "gate": "NIGHT19c_DAILY_ALREADY_GATE"
        in Path("standalone/native_runner.py").read_text(encoding="utf-8"),
        "wp_leave": "NIGHT19c_WP_LEAVE_GUILD"
        in Path("standalone/native_runner.py").read_text(encoding="utf-8"),
        "live_frozen": live_mtime == LIVE_MTIME,
        "schedules_enabled": bool(sched.get("enabled")),
    }
    log("unit", unit)
    assert unit["zero_scrub"] and unit["daily_zero"] and unit["gate"] and unit["wp_leave"]
    assert unit["live_frozen"] and not unit["schedules_enabled"]

    plan = [
        ("tomoe2", "CollectiveMissions", 10),
        ("tomoe2", "WeeklyTrifles", 10),
        ("tomoe1", "WeeklyPurchase", 12),
        ("tomoe1", "CollectiveMissions", 10),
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
        "DailyTrifles": {"native": "ready", "depth": "courtyard_drained", "prefer": "yes", "note": "mail-once+drained"},
        "KekkaiUtilize": {"native": "ready", "depth": "hung/already_carded", "prefer": "yes", "note": "friend-foster night17"},
        "CollectiveMissions": {"native": "wired_n19c", "depth": "enter+claim|honest_stop", "prefer": "yes", "note": "full-frame already_done gate"},
        "WeeklyTrifles": {"native": "wired_n19c", "depth": "摸鱼 claim|honest_stop", "prefer": "yes", "note": "剩余奖励(0/ only"},
        "WeeklyPurchase": {"native": "wired_n19c", "depth": "leave_guild→商店 OCR", "prefer": "yes", "note": "page_battle misclass still risk"},
        "WantedQuests": {"native": "partial", "depth": "seal missing", "prefer": "thin", "note": "next knife"},
        "DemonEncounter": {"native": "STOP_ON_BATTLE", "depth": "entered_battle", "prefer": "generic", "note": "evening"},
        "Hunt": {"native": "STOP_ON_BATTLE", "depth": "entered_battle", "prefer": "yes", "note": "evening"},
        "Exploration": {"native": "ready", "depth": "entered_battle", "prefer": "yes", "note": "short_stop"},
    }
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
        "night": "19c",
        "ts": ts(),
        "tz": "Asia/Shanghai",
        "unit": unit,
        "live_py_mtime": live_mtime,
        "schedules_enabled": False,
        "gap_matrix": gap,
        "results": devices,
        "closed_tonight": [
            "scrub false already_done on 今日已完成（0/N） (classify + detect + daily gate)",
            "WeeklyPurchase leave guild + OCR 商店/神龛 on summon misclass",
            "CM/WT prefer/OCR wired; dual proofs under 19c",
        ],
        "safe_timers_later": [
            "1st: DailyTrifles + KekkaiUtilize (proven)",
            "2nd: CollectiveMissions / WeeklyTrifles after one awake watch",
            "3rd: WeeklyPurchase only if shop depth not thrashing",
            "evening: Demon/Hunt STOP_ON_BATTLE when user awake",
            "DO NOT enable schedules master overnight",
        ],
        "next_knife": "WantedQuests seal asset OR WeeklyPurchase already_bought depth on 神龛",
        "note": "master schedules false; live.py untouched",
    }
    (OUT / "night19c_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "gap_matrix.json").write_text(json.dumps(gap, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "night19_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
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
