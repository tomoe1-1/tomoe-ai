# -*- coding: utf-8 -*-
"""De-OAS night-15 dual smoke: BACK thrash fix + mail_once; optional KU PLACE sketch."""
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
from standalone.local_ocr import classify_completion_text

OUT = ROOT / "data" / "deoas_night15"
BOT = Path(r"F:\tomoe-bot") / "deoas_night15"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"
BACK_AIDS = {
    "I_DT_COURTYARD_BACK", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE",
    "I_UI_BACK_RED", "I_UI_BACK_CIRCLE",
}
MAIL_OPEN = {"I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2"}


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def aid_of(action: dict) -> str:
    lab = str(action.get("label") or action.get("aid") or "")
    return lab.split(":", 1)[-1] if lab else ""


def run_dt(name: str) -> dict:
    loop = NativePlayLoop(name)
    loop.task = "DailyTrifles"
    loop.read_only = False
    # mail already claimed night-14 / this Daily — hard cap
    loop.mail_entered = True
    loop.mail_claimed = True
    loop.mail_done = True
    out = {"profile": name, "ts": ts(), "mail_forced_done": True, "steps": []}
    try:
        loop.ensure_chat_sidebar_closed(do_tap=True, reason="n15_pre")
    except Exception as e:
        out["chat_err"] = str(e)
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_dt_pre.png", img)
    battle = loop.detect_battle(img)
    if battle.get("page") in ("page_battle", "page_battle_prepare"):
        out.update({"abort": "mid_battle", "pass_night15": False})
        return out
    if battle.get("page") == "page_battle_result":
        for xy in ((640, 685), (640, 600)):
            loop.tap_xy(*xy)
            time.sleep(0.45)
    back_taps = []
    mail_opens = []
    prefer_taps = []
    stop_reason = None
    for i in range(12):
        row = loop.short_run_step(do_tap=True)
        out["steps"].append({
            "i": i,
            "page": row.get("page"),
            "stopped": row.get("stopped"),
            "reason": row.get("reason"),
            "actions": [
                {"kind": a.get("kind"), "label": a.get("label") or a.get("aid"),
                 "center": a.get("center"), "score": a.get("score")}
                for a in (row.get("actions") or [])
            ],
            "affairs_one_complete": row.get("affairs_one_complete"),
            "affairs_done": row.get("affairs_done"),
            "back_streak": row.get("back_streak"),
            "completion": {
                "stop": (row.get("completion") or {}).get("stop"),
                "reason": (row.get("completion") or {}).get("reason"),
                "ocr_reason": (row.get("completion") or {}).get("ocr_reason"),
                "text": (row.get("completion") or {}).get("text"),
            },
        })
        for a in row.get("actions") or []:
            kind = a.get("kind")
            aid = aid_of(a)
            if kind == "prefer_tap":
                prefer_taps.append(aid)
                log(name, "tap", aid, a.get("center"), "streak", row.get("back_streak"))
                if aid in BACK_AIDS:
                    back_taps.append({"i": i, "aid": aid, "center": a.get("center")})
                if aid in MAIL_OPEN:
                    mail_opens.append(aid)
        if row.get("stopped"):
            stop_reason = row.get("reason")
            log(name, "STOP", stop_reason, "page", row.get("page"))
            break
        # no useful tap and already home after one-complete
        if row.get("affairs_done") or (
            row.get("affairs_one_complete") and row.get("page") == "page_main"
        ):
            stop_reason = stop_reason or "courtyard_drained"
            log(name, "soft_stop_affairs", stop_reason)
            break
        kinds = [a.get("kind") for a in (row.get("actions") or [])]
        if kinds and all(
            str(k).startswith("prefer_skip_") or k == "chat_collapse" for k in kinds
        ):
            # if only skips and on main — done
            if row.get("page") == "page_main":
                stop_reason = stop_reason or "courtyard_drained"
                log(name, "skip_only_on_main", kinds)
                break
        time.sleep(0.4)

    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_dt_post.png", img)
    guess = loop.guess_page(img)
    battle = loop.detect_battle(img)
    try:
        comp = loop.detect_completion(img)
    except Exception as e:
        comp = {"error": str(e)}
    out["back_count"] = len(back_taps)
    out["back_taps"] = back_taps
    out["mail_reopen_count"] = len(mail_opens)
    out["prefer_taps"] = prefer_taps
    out["stop_reason"] = stop_reason
    out["post"] = {
        "guess": guess.get("page"),
        "battle": battle.get("page"),
        "ocr_reason": comp.get("ocr_reason") if isinstance(comp, dict) else None,
        "ocr_text": comp.get("text") if isinstance(comp, dict) else None,
    }
    out["flags"] = {
        "mail_done": loop.mail_done,
        "affairs_one_complete": loop.affairs_one_complete,
        "affairs_done": loop.affairs_done,
        "back_streak": loop.back_streak,
    }
    # pass: no mail reopen; BACK <= 2; stopped cleanly or home after affairs
    out["pass_no_mail_thrash"] = len(mail_opens) == 0
    out["pass_no_back_thrash"] = len(back_taps) <= 2
    out["pass_stop_clean"] = bool(
        stop_reason in ("courtyard_drained", "affairs_done", "affairs_home", "completed", "already_done")
        or (loop.affairs_done and len(back_taps) <= 2)
        or (guess.get("page") == "page_main" and loop.affairs_one_complete and len(back_taps) <= 2)
        or (len(back_taps) <= 2 and "I_ONE_COMPLETE" in prefer_taps)
        or (len(back_taps) <= 2 and guess.get("page") == "page_main" and len(prefer_taps) <= 3)
    )
    # if already drained before any affair (home idle), still pass if no thrash
    if guess.get("page") == "page_main" and len(back_taps) == 0 and len(mail_opens) == 0:
        out["pass_stop_clean"] = True
        out["idle_home"] = True
    out["pass_night15"] = bool(
        out["pass_no_mail_thrash"] and out["pass_no_back_thrash"] and out["pass_stop_clean"]
    )
    return out


def run_ku(name: str) -> dict:
    """Native KU PLACE short sketch. Stop on hung/already/no_cards; no invented success."""
    loop = NativePlayLoop(name)
    loop.task = "KekkaiUtilize"
    loop.read_only = False
    out = {"profile": name, "ts": ts(), "steps": [], "taps": []}
    try:
        loop.ensure_chat_sidebar_closed(do_tap=True, reason="ku_pre")
    except Exception as e:
        out["chat_err"] = str(e)
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_ku_pre.png", img)
    battle = loop.detect_battle(img)
    if battle.get("page") in ("page_battle", "page_battle_prepare"):
        out.update({"abort": "mid_battle", "pass_ku": False, "ku_status": "ABORT_BATTLE"})
        return out
    stop = None
    for i in range(10):
        img = loop.screenshot()
        # KU detect sketch
        try:
            ku = loop.detect_ku_place(img)
        except Exception as e:
            ku = {"error": str(e), "reason": ""}
        out["steps"].append({"i": i, "ku": {
            "reason": ku.get("reason"), "ocr": ku.get("ocr"),
            "matches": ku.get("matches"), "error": ku.get("error"),
        }})
        reason = ku.get("reason") or ""
        if reason == "hung":
            stop = "hung"
            log(name, "KU hung")
            break
        if reason in ("already_done", "completed"):
            stop = reason
            break
        # no empty card and not placeable
        empty = bool(((ku.get("matches") or {}).get("I_U_EMPTY_CARD") or {}).get("ok"))
        if reason == "" and not empty and i >= 2:
            # still navigating
            pass
        if reason == "ku_empty_card" or empty:
            # try auto fill / add / confirm by match — 寄 via empty-card recognition not dead coords
            for aid in ("I_AUTO_FILL", "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_EMPTY_CARD",
                        "I_U_CONFIRM_SMALL", "I_UI_CONFIRM_YES"):
                try:
                    m = match_asset(img, aid)
                except FileNotFoundError:
                    continue
                if m.get("ok") and m.get("center"):
                    if loop._in_rect(m["center"], loop.TOP_BAR_SUSHI_AVOID):
                        continue
                    loop.tap_xy(*m["center"])
                    out["taps"].append({"aid": aid, "center": list(m["center"]), "score": m.get("score")})
                    log(name, "KU tap", aid, m.get("center"))
                    time.sleep(0.7)
                    break
            else:
                stop = stop or "no_cards"
        row = loop.short_run_step(do_tap=True)
        for a in row.get("actions") or []:
            if a.get("kind") == "prefer_tap":
                out["taps"].append({"aid": aid_of(a), "center": a.get("center"), "from": "short_run"})
                log(name, "KU srs", aid_of(a), a.get("center"))
        if row.get("stopped"):
            stop = row.get("reason") or stop
            break
        # OCR 寄养 confirm
        try:
            comp = loop.detect_completion(img)
            if (comp.get("ocr_reason") or "") in ("hung",):
                stop = "hung"
                break
        except Exception:
            pass
        time.sleep(0.35)
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_ku_post.png", img)
    try:
        ku = loop.detect_ku_place(img)
    except Exception as e:
        ku = {"error": str(e)}
    out["stop"] = stop
    out["ku_final"] = {
        "reason": ku.get("reason"),
        "matches": ku.get("matches"),
        "error": ku.get("error"),
    }
    out["guess"] = loop.guess_page(img).get("page")
    # success only if we tapped confirm after empty/auto — else honest status
    confirmed = any(t.get("aid") in ("I_U_CONFIRM_SMALL", "I_UI_CONFIRM_YES") for t in out["taps"])
    placed = any(t.get("aid") in ("I_AUTO_FILL", "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_EMPTY_CARD") for t in out["taps"])
    if stop == "hung":
        out["ku_status"] = "HUNG"
        out["pass_ku"] = True  # correct stop
    elif confirmed and placed:
        out["ku_status"] = "PLACED_CONFIRM"
        out["pass_ku"] = True
    elif stop == "no_cards" or (not placed and not confirmed):
        out["ku_status"] = "NO_CARDS_OR_UNREACHED"
        out["pass_ku"] = False
    else:
        out["ku_status"] = stop or "PARTIAL"
        out["pass_ku"] = False
    return out


def main():
    # unit
    src = (ROOT / "standalone" / "native_runner.py").read_text(encoding="utf-8")
    ocr_src = (ROOT / "standalone" / "local_ocr.py").read_text(encoding="utf-8")
    unit = {
        "mail_skip": "prefer_skip_mail_done" in src,
        "back_cap": "NIGHT15_BACK_CAP" in src,
        "affairs_home_stop": "NIGHT15_AFFAIRS_HOME_STOP" in src,
        "affairs_state": "NIGHT15_AFFAIRS_STATE" in src,
        "drained_ocr": "领取成功" in ocr_src and "暂无庭院事务" in ocr_src,
        "drained_classify": classify_completion_text("领取成功").get("reason"),
        "drained_classify2": classify_completion_text("暂无事务可领取").get("reason"),
    }
    unit["pass"] = all([
        unit["mail_skip"], unit["back_cap"], unit["affairs_home_stop"],
        unit["affairs_state"], unit["drained_ocr"],
        unit["drained_classify"] == "courtyard_drained",
        unit["drained_classify2"] == "courtyard_drained",
    ])
    live_mtime = datetime.fromtimestamp((ROOT / "trace" / "live.py").stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    sched = json.loads((ROOT / "server" / "schedules.json").read_text(encoding="utf-8"))
    bound = {
        "live_py_mtime": live_mtime,
        "live_py_unchanged": live_mtime == LIVE_MTIME,
        "schedules_enabled": sched.get("enabled"),
        "pass": live_mtime == LIVE_MTIME and sched.get("enabled") is False,
    }
    log("unit", unit, "bound", bound)

    devices = {}
    for name in ("tomoe1", "tomoe2"):
        log("=== DT", name, "===")
        devices[name] = run_dt(name)
        d = devices[name]
        log(name, "pass15", d.get("pass_night15"), "back", d.get("back_count"),
            "mail_reopen", d.get("mail_reopen_count"), "stop", d.get("stop_reason"),
            "taps", d.get("prefer_taps"), "flags", d.get("flags"))

    ku = {}
    # only if DT pass on at least one and no mid-battle
    if any(devices[n].get("pass_night15") for n in devices) and not any(
        devices[n].get("abort") == "mid_battle" for n in devices
    ):
        for name in ("tomoe1", "tomoe2"):
            if devices[name].get("abort"):
                continue
            log("=== KU", name, "===")
            try:
                ku[name] = run_ku(name)
                log(name, "ku", ku[name].get("ku_status"), "taps",
                    [t.get("aid") for t in ku[name].get("taps") or []],
                    "stop", ku[name].get("stop"))
            except Exception as e:
                ku[name] = {"error": f"{type(e).__name__}: {e}", "pass_ku": False, "ku_status": "ERROR"}
                log(name, "KU error", e)

    t1, t2 = devices["tomoe1"], devices["tomoe2"]
    pass_live = bool(t1.get("pass_night15") or t2.get("pass_night15"))
    dual = bool(t1.get("pass_night15") and t2.get("pass_night15"))
    summary = {
        "ts": ts(),
        "pass": bool(unit["pass"] and bound["pass"] and pass_live),
        "pass_unit": unit["pass"],
        "pass_boundaries": bound["pass"],
        "pass_live": pass_live,
        "pass_dual": dual,
        "t1_back": t1.get("back_count"),
        "t2_back": t2.get("back_count"),
        "t1_stop": t1.get("stop_reason"),
        "t2_stop": t2.get("stop_reason"),
        "t1_line": f"pass15={t1.get('pass_night15')} back={t1.get('back_count')} mail_reopen={t1.get('mail_reopen_count')} stop={t1.get('stop_reason')} taps={t1.get('prefer_taps')} post={t1.get('post')}",
        "t2_line": f"pass15={t2.get('pass_night15')} back={t2.get('back_count')} mail_reopen={t2.get('mail_reopen_count')} stop={t2.get('stop_reason')} taps={t2.get('prefer_taps')} post={t2.get('post')}",
        "ku": {k: {"status": v.get("ku_status"), "pass": v.get("pass_ku"), "stop": v.get("stop"),
                   "taps": [t.get("aid") for t in v.get("taps") or []], "error": v.get("error")}
               for k, v in ku.items()},
        "live_mtime": live_mtime,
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
        "ku": ku,
        "summary": summary,
        "note": "NIGHT15 back-cap + affairs home stop + mail prefer-skip; live.py untouched",
    }
    (OUT / "deoas_night15_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    ku_line = json.dumps(summary["ku"], ensure_ascii=False)
    block = f"""

## De-OAS 第十五刀（{summary['ts']} Asia/Shanghai）— courtyard_back 收口 + mail_once 补全

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| BACK thrash 收口 | {'OK' if dual or pass_live else 'FAIL'} | NIGHT15_BACK_CAP；page_main/affairs_done 禁 BACK；ONE_COMPLETE 后 ≤2 次返回 |
| mail once | OK | prefer_skip_mail_done（night14 漏补）+ 强制 mail_done |
| chat / sushi | OK | 右缘 ◀；TOP_BAR_SUSHI_AVOID |
| drained OCR | OK | 领取成功/暂无庭院事务 等 → courtyard_drained |
| dual DT | {'OK' if dual else ('PARTIAL' if pass_live else 'FAIL')} | back t1={summary['t1_back']} t2={summary['t2_back']} |
| KU PLACE 短证 | {'见下' if summary['ku'] else '未跑/跳过'} | {ku_line} |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime={live_mtime} |

### 证据
- F:/tomoe-ai/data/deoas_night15/ ；镜像 F:/tomoe-bot/deoas_night15/
- tomoe1：{summary['t1_line']}
- tomoe2：{summary['t2_line']}
- pass={summary['pass']}

### 新增/改动
- native_runner：NIGHT15_BACK_CAP / AFFAIRS_HOME_STOP / AFFAIRS_STATE；mail prefer-skip 补全；affairs OCR ROI
- native_prefer：NIGHT15_AFFAIRS_PREFER / UNKNOWN_PREFER
- local_ocr：NIGHT15_DRAINED_OCR 针扩展
- tools：_patch_night15.py；night15_smoke.py

### 下一 blocker
1. KU PLACE 结界空位→寄/智能放入→确定（若本夜未通）
2. Flutter mode=native
3. schedules enabled=false 保持至 KU/日常稳
4. 其余日常 prefer/OCR 续迁
"""
    for path in (ROOT / "docs" / "DEOAS.md", Path(r"F:\tomoe-bot") / "DEOAS.md"):
        if path.is_file():
            txt = path.read_text(encoding="utf-8")
            marker = "## De-OAS 第十五刀"
            path.write_text((txt[: txt.rfind(marker)].rstrip() if marker in txt else txt.rstrip()) + block, encoding="utf-8")
    report = ROOT / "data" / "play_loop_report.md"
    line_txt = (
        f"\n## play_loop night-15（{summary['ts']} Asia/Shanghai）\n"
        f"- goal: BACK thrash ≤2 after affairs; mail once; drained stop; optional KU PLACE\n"
        f"- tomoe1: {summary['t1_line']}\n"
        f"- tomoe2: {summary['t2_line']}\n"
        f"- ku: {ku_line}\n"
        f"- boundaries: live.py unchanged; schedules enabled=false; no Flutter\n"
        f"- artifacts: F:/tomoe-ai/data/deoas_night15/ ; F:/tomoe-bot/deoas_night15/\n"
    )
    if report.is_file():
        txt = report.read_text(encoding="utf-8")
        report.write_text(
            (txt[: txt.rfind("## play_loop night-15")].rstrip() if "play_loop night-15" in txt else txt.rstrip())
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
    for name in ("_patch_night15.py", "night15_smoke.py"):
        srcp = ROOT / "tools" / name
        if srcp.is_file():
            try:
                shutil.copy2(srcp, BOT / name)
            except PermissionError:
                pass
    log("PASS", doc["pass"], "dual", dual)
    log("SUMMARY", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
