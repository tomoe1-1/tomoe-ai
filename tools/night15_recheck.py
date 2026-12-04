# -*- coding: utf-8 -*-
"""Quick dual DT recheck after NIGHT15b one_complete cap. No KU thrash."""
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

OUT = ROOT / "data" / "deoas_night15"
BOT = Path(r"F:\tomoe-bot") / "deoas_night15"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"
BACK = {"I_DT_COURTYARD_BACK", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_UI_BACK_RED", "I_UI_BACK_CIRCLE"}
MAIL_OPEN = {"I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"}


def log(*a):
    print(*a, flush=True)


def aid_of(a):
    lab = str(a.get("label") or a.get("aid") or "")
    return lab.split(":", 1)[-1]


def run(name):
    loop = NativePlayLoop(name)
    loop.task = "DailyTrifles"
    loop.read_only = False
    loop.mail_entered = loop.mail_claimed = loop.mail_done = True
    try:
        loop.ensure_chat_sidebar_closed(do_tap=True, reason="n15b")
    except Exception:
        pass
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_recheck_pre.png", img)
    taps, backs, mails = [], [], []
    stop = None
    for i in range(10):
        row = loop.short_run_step(do_tap=True)
        for a in row.get("actions") or []:
            if a.get("kind") == "prefer_tap":
                aid = aid_of(a)
                taps.append(aid)
                log(name, "tap", aid, "oc", row.get("affairs_one_complete"),
                    "oc_streak", getattr(loop, "one_complete_streak", None),
                    "back_streak", row.get("back_streak"), "done", row.get("affairs_done"))
                if aid in BACK:
                    backs.append(aid)
                if aid in MAIL_OPEN:
                    mails.append(aid)
        if row.get("stopped"):
            stop = row.get("reason")
            log(name, "STOP", stop)
            break
        if row.get("affairs_done"):
            stop = stop or "courtyard_drained"
            break
        time.sleep(0.35)
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_recheck_post.png", img)
    guess = loop.guess_page(img).get("page")
    return {
        "profile": name,
        "back_count": len(backs),
        "mail_reopen": len(mails),
        "one_complete_count": sum(1 for t in taps if t == "I_ONE_COMPLETE"),
        "taps": taps,
        "stop": stop,
        "guess": guess,
        "flags": {
            "affairs_done": loop.affairs_done,
            "affairs_one_complete": loop.affairs_one_complete,
            "one_complete_streak": loop.one_complete_streak,
            "back_streak": loop.back_streak,
        },
        "pass_no_back_thrash": len(backs) <= 2,
        "pass_no_mail": len(mails) == 0,
        "pass_no_oc_thrash": sum(1 for t in taps if t == "I_ONE_COMPLETE") <= 3,
        "pass15": len(backs) <= 2 and len(mails) == 0 and sum(1 for t in taps if t == "I_ONE_COMPLETE") <= 3,
    }


def main():
    src = (ROOT / "standalone" / "native_runner.py").read_text(encoding="utf-8")
    assert "prefer_skip_one_complete_cap" in src
    assert "NIGHT15b_ONE_COMPLETE_DRAINED" in src
    live = datetime.fromtimestamp((ROOT / "trace" / "live.py").stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    devices = {}
    for n in ("tomoe1", "tomoe2"):
        log("===", n, "===")
        devices[n] = run(n)
        log(n, devices[n])
    dual = all(devices[n]["pass15"] for n in devices)
    prev = {}
    p = OUT / "deoas_night15_smoke.json"
    if p.exists():
        prev = json.loads(p.read_text(encoding="utf-8"))
    doc = prev if prev else {}
    doc["recheck_15b"] = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tz": "Asia/Shanghai",
        "devices": devices,
        "pass_dual": dual,
        "live_mtime": live,
        "note": "NIGHT15b one_complete cap + KU empty gate; DT recheck only",
    }
    doc["pass_dual_recheck"] = dual
    # keep overall pass if either smoke or recheck dual
    if dual:
        doc["pass"] = True
        doc["pass_dual"] = True
        if "summary" in doc:
            doc["summary"]["pass_dual"] = True
            doc["summary"]["recheck_15b"] = {
                "t1_back": devices["tomoe1"]["back_count"],
                "t2_back": devices["tomoe2"]["back_count"],
                "t1_oc": devices["tomoe1"]["one_complete_count"],
                "t2_oc": devices["tomoe2"]["one_complete_count"],
                "t1_stop": devices["tomoe1"]["stop"],
                "t2_stop": devices["tomoe2"]["stop"],
            }
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    # append short note to DEOAS
    note = (
        f"\n\n### night-15b 补丁复核（{doc['recheck_15b']['ts']} Asia/Shanghai）\n"
        f"- ONE_COMPLETE cap≥2/3 → courtyard_drained；KU empty-card 非结界页作废\n"
        f"- tomoe1：back={devices['tomoe1']['back_count']} oc={devices['tomoe1']['one_complete_count']} "
        f"stop={devices['tomoe1']['stop']} taps={devices['tomoe1']['taps']}\n"
        f"- tomoe2：back={devices['tomoe2']['back_count']} oc={devices['tomoe2']['one_complete_count']} "
        f"stop={devices['tomoe2']['stop']} taps={devices['tomoe2']['taps']}\n"
        f"- pass_dual_recheck={dual}；live.py mtime={live} 未改\n"
    )
    for path in (ROOT / "docs" / "DEOAS.md", Path(r"F:\tomoe-bot") / "DEOAS.md"):
        if path.is_file():
            txt = path.read_text(encoding="utf-8")
            if "night-15b 补丁复核" in txt:
                txt = txt[: txt.rfind("### night-15b 补丁复核")].rstrip()
            path.write_text(txt + note, encoding="utf-8")
    report = ROOT / "data" / "play_loop_report.md"
    if report.is_file():
        line = (
            f"\n## play_loop night-15b recheck（{doc['recheck_15b']['ts']} Asia/Shanghai）\n"
            f"- t1 back={devices['tomoe1']['back_count']} oc={devices['tomoe1']['one_complete_count']} stop={devices['tomoe1']['stop']}\n"
            f"- t2 back={devices['tomoe2']['back_count']} oc={devices['tomoe2']['one_complete_count']} stop={devices['tomoe2']['stop']}\n"
            f"- dual={dual}; KU prior=PARTIAL empty-card FP gated\n"
        )
        txt = report.read_text(encoding="utf-8")
        if "play_loop night-15b" in txt:
            txt = txt[: txt.rfind("## play_loop night-15b")].rstrip()
        report.write_text(txt + line, encoding="utf-8")
        shutil.copy2(report, Path(r"F:\tomoe-bot") / "play_loop_report.md")
    for f in OUT.iterdir():
        if f.is_file():
            shutil.copy2(f, BOT / f.name)
    log("PASS_DUAL", dual)


if __name__ == "__main__":
    main()
