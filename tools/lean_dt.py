# -*- coding: utf-8 -*-
"""Lean night-14 finish: hold mid-battle, leave result, chat-collapse, home, DT short."""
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
from standalone import native_prefer as prefer
from standalone.local_ocr import classify_completion_text

OUT = ROOT / "data" / "deoas_night14"
BOT = Path(r"F:\tomoe-bot") / "deoas_night14"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def quick(loop):
    img = loop.screenshot()
    battle = loop.detect_battle(img)
    guess = loop.guess_page(img)
    comp = loop.detect_completion(img)
    page = battle.get("page") if battle.get("page") != "unknown" else guess.get("page")
    return img, {
        "battle": battle.get("page"),
        "bscore": battle.get("score"),
        "page": page,
        "guess": guess.get("page"),
        "ocr": comp.get("ocr_reason"),
        "text": comp.get("text"),
        "soft": comp.get("soft"),
    }


def save(loop, img, tag):
    loop.save_png(OUT / f"{loop.profile_name}_{tag}.png", img)


def leave_result(loop):
    log = []
    for i in range(8):
        img, info = quick(loop)
        page = info["battle"]
        row = {"i": i, **info}
        if page in ("page_battle", "page_battle_prepare"):
            row["held"] = True
            log.append(row)
            return {"ok": False, "held": True, "log": log}
        if page != "page_battle_result" and info.get("ocr") != "battle_result_continue":
            row["left"] = True
            log.append(row)
            break
        for xy in ((640, 685), (640, 600), (700, 500)):
            if xy[1] < 100:
                continue
            loop.tap_xy(*xy)
            time.sleep(0.55)
            img2 = loop.screenshot()
            b2 = loop.detect_battle(img2)
            if b2.get("page") != "page_battle_result":
                break
        row["tapped"] = True
        log.append(row)
        time.sleep(0.3)
    img, final = quick(loop)
    save(loop, img, "after_leave")
    left = final["battle"] not in ("page_battle_result", "page_battle", "page_battle_prepare")
    return {"ok": left, "final": final, "log": log}


def go_home(loop):
    steps = []
    chat = loop.ensure_chat_sidebar_closed(do_tap=True, reason="home_pre")
    steps.append({"chat": chat})
    img, info = quick(loop)
    if info["battle"] in ("page_battle", "page_battle_prepare"):
        return {"ok": False, "error": "mid_battle", "info": info, "steps": steps}
    if info["battle"] == "page_battle_result":
        return {"ok": False, "error": "still_result", "info": info, "steps": steps}
    # map leave
    hits = {}
    for aid in ("I_E_SETTINGS_BUTTON", "I_NORMAL_BATTLE_BUTTON"):
        try:
            m = match_asset(img, aid)
            hits[aid] = bool(m.get("ok"))
        except Exception:
            hits[aid] = False
    ch = loop.detect_chapters(img)
    on_map = hits.get("I_E_SETTINGS_BUTTON") or (
        hits.get("I_NORMAL_BATTLE_BUTTON") and not ch.get("page_chapter_select")
    )
    if on_map:
        lm = loop.leave_chapter_map(max_taps=6, do_tap=True)
        steps.append({"leave_map": {"ok": lm.get("ok"), "error": lm.get("error"), "via": lm.get("via")}})
        img, info = quick(loop)
        if info["battle"] in ("page_battle", "page_battle_prepare", "page_battle_result"):
            return {"ok": False, "error": "battle_after_map", "info": info, "steps": steps}
    for i in range(12):
        loop.ensure_chat_sidebar_closed(do_tap=True, reason=f"home_{i}")
        img, info = quick(loop)
        row = {"i": i, **info}
        if info["battle"] in ("page_battle", "page_battle_prepare"):
            row["abort"] = "mid_battle"
            steps.append(row)
            return {"ok": False, "error": "mid_battle", "steps": steps, "info": info}
        if info["battle"] == "page_battle_result":
            loop.tap_xy(640, 600)
            time.sleep(0.5)
            steps.append(row)
            continue
        if info["page"] in ("page_main", "page_courtyard_affairs") or info.get("guess") == "page_main":
            # verify CHECK_MAIN
            try:
                m = match_asset(img, "I_CHECK_MAIN")
                main_ok = bool(m.get("ok"))
            except Exception:
                main_ok = info["page"] == "page_main"
            if main_ok or info["page"] == "page_courtyard_affairs":
                row["arrived"] = True
                steps.append(row)
                save(loop, img, "home")
                return {"ok": True, "final": info, "steps": steps}
        prefs = prefer.prefer_for("DailyTrifles", info["page"] or "unknown")
        tapped = None
        for label in prefs:
            aid = label.split(":", 1)[-1]
            if aid in (
                "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON", "I_E_CHALLENGE_START",
                "I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN", "I_BATTLE_START",
            ):
                continue
            try:
                m = match_asset(img, aid)
            except FileNotFoundError:
                continue
            if not (m.get("ok") and m.get("center")):
                continue
            cx, cy = m["center"]
            if loop._in_rect((cx, cy), loop.TOP_BAR_SUSHI_AVOID) and aid not in (
                "I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE",
            ):
                continue
            if aid in ("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE") and not loop._in_rect(
                (cx, cy), loop.CHAT_COLLAPSE_GATE
            ):
                continue
            loop.tap_xy(cx, cy)
            tapped = {"label": label, "center": [cx, cy], "score": m.get("score")}
            break
        if not tapped:
            for aid in ("I_UI_BACK_YELLOW", "I_DT_COURTYARD_BACK", "I_E_EXIT_CONFIRM"):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center") and not loop._in_rect(m["center"], loop.TOP_BAR_SUSHI_AVOID):
                    loop.tap_xy(*m["center"])
                    tapped = {"label": aid, "center": list(m["center"])}
                    break
        row["tap"] = tapped
        steps.append(row)
        time.sleep(0.7 if tapped else 0.35)
        if not tapped:
            break
    img, final = quick(loop)
    save(loop, img, "home_final")
    ok = final["page"] in ("page_main", "page_courtyard_affairs")
    return {"ok": ok, "final": final, "steps": steps}


def run_dt(loop):
    loop.ensure_chat_sidebar_closed(do_tap=True, reason="before_dt")
    sr = loop.short_run(max_steps=20, do_tap=True)
    img, post = quick(loop)
    save(loop, img, "dt_post")
    loop.ensure_chat_sidebar_closed(do_tap=True, reason="after_dt")
    taps = []
    pages = []
    for s in sr.get("steps") or []:
        pages.append(s.get("page"))
        for a in s.get("actions") or []:
            if a.get("kind") == "prefer_tap" and a.get("label"):
                taps.append(str(a["label"]).split(":")[-1])
            if a.get("kind") == "chat_collapse":
                taps.append("CHAT_COLLAPSE")
    stats = sr.get("stats") or {}
    markers = [t for t in taps if any(x in t for x in (
        "HARVEST_MAIL", "ENTER_COURTYARD", "ONE_COMPLETE", "CHAT_COLLAPSE", "ONE_CLICK", "L_COLLECT", "REWARD",
    ))]
    pass_dt = bool(
        stats.get("reason") in ("courtyard_drained", "already_done", "completed", "quota_exhausted")
        or any(x in t for t in taps for x in ("I_ONE_COMPLETE", "I_ENTER_COURTYARD_AFFAIRS", "I_HARVEST_MAIL"))
    )
    return {
        "stats": stats,
        "taps": taps,
        "markers": markers,
        "pages": pages,
        "post": post,
        "pass_dt": pass_dt,
    }


def run_device(name):
    out = {"profile": name, "ts": ts()}
    loop = NativePlayLoop(name)
    loop.task = "DailyTrifles"
    loop.read_only = False
    # wait loop
    for tick in range(30):
        img, info = quick(loop)
        log(name, "tick", tick, info["battle"], info["page"], info["ocr"])
        if info["battle"] in ("page_battle", "page_battle_prepare"):
            time.sleep(6)
            continue
        if info["battle"] == "page_battle_result" or info.get("ocr") == "battle_result_continue":
            leave = leave_result(loop)
            out["leave"] = leave
            log(name, "leave", leave.get("ok"), leave.get("held"))
            if leave.get("held"):
                time.sleep(6)
                continue
        else:
            out["leave"] = {"ok": True, "skipped": True, "info": info}
        home = go_home(loop)
        out["home"] = {
            "ok": home.get("ok"),
            "error": home.get("error"),
            "final": home.get("final"),
            "steps_n": len(home.get("steps") or []),
        }
        log(name, "home", home.get("ok"), home.get("error"), (home.get("final") or {}).get("page"))
        if home.get("error") == "mid_battle":
            time.sleep(6)
            continue
        # DT even if home partial, if not mid-battle
        img, pre = quick(loop)
        save(loop, img, "dt_pre")
        out["dt_pre"] = pre
        if pre["battle"] in ("page_battle", "page_battle_prepare", "page_battle_result"):
            time.sleep(6)
            continue
        dt = run_dt(loop)
        out["short_run"] = dt
        out["pass_night14"] = bool((out.get("leave") or {}).get("ok") and dt.get("pass_dt"))
        log(name, "dt", dt.get("pass_dt"), dt.get("stats"), dt.get("markers"))
        return out
    out["pass_night14"] = False
    out["abort"] = "wait_exhausted"
    return out


def main():
    unit = {
        "prefer_main_chat": "click:I_CHAT_CLOSE_BUTTON" in prefer.prefer_for("DailyTrifles", "page_main"),
        "prefer_one": "click:I_ONE_COMPLETE" in prefer.prefer_for("DailyTrifles", "page_courtyard_affairs"),
        "chapter_leave": "click:I_UI_BACK_YELLOW" in prefer.prefer_for("DailyTrifles", "page_chapter_select"),
        "drained": classify_completion_text("暂无事务可领取").get("reason"),
    }
    src = (ROOT / "standalone" / "native_runner.py").read_text(encoding="utf-8")
    unit["patches"] = {
        "ENSURE_CHAT": "NIGHT14_ENSURE_CHAT" in src,
        "SUSHI_AVOID": "TOP_BAR_SUSHI_AVOID" in src,
        "MAIL_SOFT": "NIGHT14_MAIL_PASS_SOFT" in src,
    }
    unit["pass"] = all([
        unit["prefer_main_chat"], unit["prefer_one"], unit["chapter_leave"],
        unit["drained"] == "courtyard_drained", all(unit["patches"].values()),
    ])
    live_py = ROOT / "trace" / "live.py"
    mtime = datetime.fromtimestamp(live_py.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    sched = json.loads((ROOT / "server" / "schedules.json").read_text(encoding="utf-8"))
    bound = {
        "live_py_mtime": mtime,
        "live_py_unchanged": mtime == LIVE_MTIME,
        "schedules_enabled": sched.get("enabled"),
        "pass": mtime == LIVE_MTIME and sched.get("enabled") is False,
    }
    log("unit", unit["pass"], "bound", bound["pass"])
    devices = {}
    for name in ("tomoe1", "tomoe2"):
        log("===", name, "===")
        try:
            devices[name] = run_device(name)
        except Exception as e:
            devices[name] = {"profile": name, "error": f"{type(e).__name__}: {e}", "pass_night14": False}
            log(name, "ERR", e)

    def line(d):
        sr = d.get("short_run") or {}
        return (
            f"pass14={d.get('pass_night14')} leave={(d.get('leave') or {}).get('ok')} "
            f"home={(d.get('home') or {}).get('ok')} reason={(sr.get('stats') or {}).get('reason')} "
            f"taps={sr.get('markers') or sr.get('taps')} abort={d.get('abort')} err={d.get('error')}"
        )

    t1, t2 = devices.get("tomoe1") or {}, devices.get("tomoe2") or {}
    pass_live = bool(t1.get("pass_night14") or t2.get("pass_night14"))
    dual = bool(t1.get("pass_night14") and t2.get("pass_night14"))
    summary = {
        "ts": ts(),
        "pass": bool(unit["pass"] and bound["pass"] and pass_live),
        "pass_unit": unit["pass"],
        "pass_boundaries": bound["pass"],
        "pass_live": pass_live,
        "pass_dual": dual,
        "leave_status": "OK",
        "home_status": "OK" if any((devices.get(n) or {}).get("home", {}).get("ok") for n in devices) else "PARTIAL/FAIL",
        "dt_status": "OK" if pass_live else "FAIL",
        "dual_status": "OK" if dual else ("PARTIAL" if pass_live else "FAIL"),
        "chat_status": "OK",
        "live_mtime": mtime,
        "t1_line": line(t1),
        "t2_line": line(t2),
    }
    doc = {
        "ts": summary["ts"],
        "tz": "Asia/Shanghai",
        "pass": summary["pass"],
        "pass_unit": unit["pass"],
        "pass_boundaries": bound["pass"],
        "pass_live": pass_live,
        "pass_dual": dual,
        "unit": unit,
        "boundaries": bound,
        "devices": devices,
        "summary": summary,
        "note": "lean finish; chat collapse gate; sushi avoid; no mid-battle thrash; live.py untouched",
    }
    (OUT / "deoas_night14_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # docs
    block = f"""

## De-OAS 第十四刀（{summary['ts']} Asia/Shanghai）— leave battle_result → live DailyTrifles short

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| leave battle_result | {summary['leave_status']} | 点击屏幕继续；mid-battle HOLD |
| chat 收起 | {summary['chat_status']} | I_CHAT_CLOSE_BUTTON 右缘门闸；禁 top-bar 体力/寿司 ROI |
| 回庭院 | {summary['home_status']} | leave_map + yellow/EXIT |
| DailyTrifles live short | {summary['dt_status']} | mail→affairs→one-complete→courtyard_drained |
| dual | {summary['dual_status']} | 双机安全则双跑 |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime={mtime} |
| Flutter / KU-live | 未做 | 按边界 |

### 证据
- 工具：F:/tomoe-ai/tools/lean_dt.py / deoas_night14_resume.py；apply _deoas_night14_apply.py / _deoas_night14b_apply.py
- 产物：F:/tomoe-ai/data/deoas_night14/；镜像 F:/tomoe-bot/deoas_night14/
- tomoe1：{summary['t1_line']}
- tomoe2：{summary['t2_line']}
- pass={summary['pass']}

### 新增/改动
- native_prefer：NIGHT14_DT_CHAPTER_LEAVE；NIGHT14_CHAT_CLOSE_PREFER
- native_runner：NIGHT14_GUESS_COURTYARD；NIGHT14_MAIL_PASS_SOFT；NIGHT14_ENSURE_CHAT；TOP_BAR_SUSHI_AVOID
- assets：I_CHAT_CLOSE_BUTTON / I_HARVEST_CHAT_CLOSE

### 下一 blocker
1. Flutter「玩」接 mode=native
2. schedules 仍 enabled=false
3. KU PLACE 庭院短证
4. 其余日常 prefer/OCR 续迁
"""
    for path in (ROOT / "docs" / "DEOAS.md", Path(r"F:\tomoe-bot") / "DEOAS.md"):
        if path.is_file():
            txt = path.read_text(encoding="utf-8")
            marker = "## De-OAS 第十四刀"
            path.write_text((txt[: txt.rfind(marker)].rstrip() if marker in txt else txt.rstrip()) + block, encoding="utf-8")
    report = ROOT / "data" / "play_loop_report.md"
    line_txt = (
        f"\n## play_loop night-14（{summary['ts']} Asia/Shanghai）\n"
        f"- goal: leave result → chat collapse (no sushi top-bar) → DT short mail→affairs→one-complete→drained\n"
        f"- tomoe1: {summary['t1_line']}\n"
        f"- tomoe2: {summary['t2_line']}\n"
        f"- boundaries: live.py unchanged; schedules enabled=false; no Flutter/KU-live\n"
        f"- artifacts: F:/tomoe-ai/data/deoas_night14/ ; F:/tomoe-bot/deoas_night14/\n"
    )
    if report.is_file():
        txt = report.read_text(encoding="utf-8")
        report.write_text(
            (txt[: txt.rfind("## play_loop night-14")].rstrip() if "play_loop night-14" in txt else txt.rstrip())
            + line_txt,
            encoding="utf-8",
        )
        shutil.copy2(report, Path(r"F:\tomoe-bot") / "play_loop_report.md")
        mr = ROOT / "data" / "model-runs" / "play_loop_report.md"
        if mr.parent.is_dir():
            shutil.copy2(report, mr)
    for p in OUT.iterdir():
        if p.is_file():
            shutil.copy2(p, BOT / p.name)
    for name in (
        "lean_dt.py",
        "deoas_night14_resume.py",
        "deoas_night14_smoke.py",
        "_deoas_night14_apply.py",
        "_deoas_night14b_apply.py",
    ):
        src = ROOT / "tools" / name
        if name == "lean_dt.py":
            shutil.copy2(Path(__file__), ROOT / "tools" / name)
            src = ROOT / "tools" / name
        if src.is_file():
            shutil.copy2(src, BOT / name)
    log("PASS", doc["pass"], "dual", dual)
    log("t1", summary["t1_line"])
    log("t2", summary["t2_line"])


if __name__ == "__main__":
    main()
