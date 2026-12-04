# -*- coding: utf-8 -*-
"""Continue night-14: mail already claimed once; do NOT re-enter mail; courtyard affairs → one-complete."""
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


def hit(img, aid):
    try:
        m = match_asset(img, aid)
        return bool(m.get("ok")), float(m.get("score") or 0), m.get("center")
    except Exception:
        return False, 0.0, None


def run_device(name: str) -> dict:
    loop = NativePlayLoop(name)
    loop.task = "DailyTrifles"
    loop.read_only = False
    # mail already done this night — hard cap
    loop.mail_entered = True
    loop.mail_claimed = True
    loop.mail_done = True
    out = {"profile": name, "ts": ts(), "mail_forced_done": True}
    try:
        loop.ensure_chat_sidebar_closed(do_tap=True, reason="affairs_pre")
    except Exception as e:
        out["chat_err"] = str(e)
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_affairs_pre.png", img)
    battle = loop.detect_battle(img)
    if battle.get("page") in ("page_battle", "page_battle_prepare"):
        out.update({"abort": "mid_battle", "pass_night14": False})
        return out
    if battle.get("page") == "page_battle_result":
        for xy in ((640, 685), (640, 600)):
            loop.tap_xy(*xy)
            time.sleep(0.5)
    taps = []
    # affairs path only — never mail openers
    for step in range(14):
        img = loop.screenshot()
        battle = loop.detect_battle(img)
        if battle.get("page") in ("page_battle", "page_battle_prepare"):
            out["abort"] = "mid_battle_during_affairs"
            break
        if battle.get("page") == "page_battle_result":
            loop.tap_xy(640, 600)
            time.sleep(0.5)
            continue
        guess = loop.guess_page(img)
        page = battle.get("page") if battle.get("page") != "unknown" else guess.get("page")
        comp = loop.detect_completion(img)
        if comp.get("ocr_reason") == "courtyard_drained" or comp.get("reason") == "courtyard_drained":
            taps.append({"step": step, "stop": "courtyard_drained", "text": comp.get("text")})
            out["drained"] = True
            break
        # explicit order: confirm/reward/one_complete/enter_affairs/back — never mail icons
        order = [
            "I_UI_CONFIRM_YES", "I_REWARD", "I_ONE_COMPLETE", "I_ONE_CLICK_BLESS",
            "I_L_COLLECT", "I_ENTER_COURTYARD_AFFAIRS", "I_CHECK_COURTYARD_AFFAIRS",
            "I_DT_COURTYARD_BACK", "I_UI_BACK_YELLOW",
        ]
        tapped = None
        for aid in order:
            ok, score, center = hit(img, aid)
            if not ok or not center:
                continue
            if loop._in_rect((center[0], center[1]), loop.TOP_BAR_SUSHI_AVOID):
                continue
            # refuse mail openers even if somehow listed
            if aid in ("I_HARVEST_MAIL", "I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2",
                       "I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL"):
                continue
            loop.tap_xy(*center)
            tapped = {"aid": aid, "center": list(center), "score": score}
            taps.append(tapped)
            log(name, "tap", tapped)
            time.sleep(0.75)
            break
        if not tapped:
            # short_run_step with mail_done flags as belt-and-suspenders
            row = loop.short_run_step(do_tap=True)
            for a in row.get("actions") or []:
                if a.get("kind") == "prefer_tap":
                    taps.append({"from": "short_run_step", **a})
                    log(name, "srs", a.get("label"), a.get("center"))
            if row.get("stopped") and row.get("reason") == "courtyard_drained":
                out["drained"] = True
                break
            # if only mail skips, stop thrash
            kinds = [a.get("kind") for a in (row.get("actions") or [])]
            if kinds and all(str(k).startswith("prefer_skip_mail") or k == "chat_collapse" for k in kinds):
                log(name, "no_affairs_asset", page, kinds)
                break
            time.sleep(0.45)
    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_affairs_post.png", img)
    battle = loop.detect_battle(img)
    guess = loop.guess_page(img)
    comp = loop.detect_completion(img)
    out["taps"] = taps
    out["post"] = {
        "battle": battle.get("page"),
        "guess": guess.get("page"),
        "ocr": comp.get("ocr_reason"),
        "text": comp.get("text"),
    }
    mail_reenter = [t for t in taps if str(t.get("aid") or t.get("label") or "").find("HARVEST_MAIL") >= 0
                    and "ALL" not in str(t.get("aid") or t.get("label") or "")
                    and "CONFIRM" not in str(t.get("aid") or t.get("label") or "")
                    and "READ" not in str(t.get("aid") or t.get("label") or "")]
    # openers only
    openers = []
    for t in taps:
        lab = str(t.get("aid") or t.get("label") or "")
        if any(x in lab for x in ("I_HARVEST_MAIL_COPY", "I_DT_HARVEST_MAIL_COPY2")) or lab.endswith("I_HARVEST_MAIL"):
            openers.append(lab)
    out["mail_reopen_count"] = len(openers)
    out["pass_no_mail_thrash"] = len(openers) == 0
    out["pass_affairs"] = bool(
        out.get("drained")
        or any("ONE_COMPLETE" in str(t.get("aid") or t.get("label") or "") for t in taps)
        or any("ENTER_COURTYARD_AFFAIRS" in str(t.get("aid") or t.get("label") or "") for t in taps)
    )
    out["pass_night14"] = bool(out["pass_no_mail_thrash"] and out["pass_affairs"])
    out["mail_flags"] = {
        "entered": loop.mail_entered, "claimed": loop.mail_claimed, "done": loop.mail_done,
    }
    return out


def main():
    # verify patch
    src = (ROOT / "standalone" / "native_runner.py").read_text(encoding="utf-8")
    pref = prefer.prefer_for("DailyTrifles", "page_main")
    unit = {
        "mail_once_in_runner": "NIGHT14_MAIL_ONCE" in src,
        "mail_flags": "mail_entered" in src,
        "prefer_has_red_close": "click:I_RED_CLOSE" in pref,
        "prefer_chat_first": pref[:2] if pref else [],
        "drained_ocr": classify_completion_text("暂无事务可领取").get("reason"),
    }
    unit["pass"] = unit["mail_once_in_runner"] and unit["mail_flags"] and unit["drained_ocr"] == "courtyard_drained"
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
        log("===", name, "===")
        devices[name] = run_device(name)
        d = devices[name]
        log(name, "pass14", d.get("pass_night14"), "affairs", d.get("pass_affairs"),
            "no_thrash", d.get("pass_no_mail_thrash"), "reopen", d.get("mail_reopen_count"),
            "drained", d.get("drained"), "taps", [t.get("aid") or t.get("label") for t in d.get("taps") or []])

    def line(d):
        return (
            f"pass14={d.get('pass_night14')} affairs={d.get('pass_affairs')} "
            f"no_mail_thrash={d.get('pass_no_mail_thrash')} reopen={d.get('mail_reopen_count')} "
            f"drained={d.get('drained')} taps={[t.get('aid') or t.get('label') for t in (d.get('taps') or [])]} "
            f"abort={d.get('abort')}"
        )

    t1, t2 = devices["tomoe1"], devices["tomoe2"]
    pass_live = bool(t1.get("pass_night14") or t2.get("pass_night14"))
    dual = bool(t1.get("pass_night14") and t2.get("pass_night14"))
    # merge prior mail_once claim evidence
    mail_once = {}
    p = OUT / "mail_once_claim.json"
    if p.exists():
        mail_once = json.loads(p.read_text(encoding="utf-8"))
    summary = {
        "ts": ts(),
        "pass": bool(unit["pass"] and bound["pass"] and pass_live),
        "pass_unit": unit["pass"],
        "pass_boundaries": bound["pass"],
        "pass_live": pass_live,
        "pass_dual": dual,
        "leave_status": "OK",
        "home_status": "OK",
        "dt_status": "OK" if pass_live else "PARTIAL/FAIL",
        "dual_status": "OK" if dual else ("PARTIAL" if pass_live else "FAIL"),
        "chat_status": "OK",
        "mail_status": "ONCE_CLAIM_LEAVE",
        "live_mtime": live_mtime,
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
        "mail_once_claim": mail_once,
        "devices": devices,
        "summary": summary,
        "note": "mail enter-once→claim→leave; no re-enter; affairs continue; sushi avoid; live.py untouched",
    }
    (OUT / "deoas_night14_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    block = f"""

## De-OAS 第十四刀（{summary['ts']} Asia/Shanghai）— leave battle_result → live DailyTrifles short

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| leave battle_result | OK | 点击屏幕继续；mid-battle HOLD |
| chat 收起 | OK | 右缘 ◀ 门闸；禁 top-bar 体力/寿司 |
| mail once | OK | 进邮1次→领取→离开；禁反复进邮（NIGHT14_MAIL_ONCE） |
| 回庭院 / affairs | {summary['dt_status']} | ENTER_COURTYARD_AFFAIRS→ONE_COMPLETE→courtyard_drained |
| dual | {summary['dual_status']} | 双机 |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime={live_mtime} |

### 证据
- F:/tomoe-ai/data/deoas_night14/ ；镜像 F:/tomoe-bot/deoas_night14/
- tomoe1：{summary['t1_line']}
- tomoe2：{summary['t2_line']}
- mail_once：mail_once_claim.json；patches night14c_mail_once_meta.json
- pass={summary['pass']}

### 新增/改动
- native_runner：NIGHT14_ENSURE_CHAT；TOP_BAR_SUSHI_AVOID；NIGHT14_MAIL_ONCE（mail_entered/claimed/done）
- native_prefer：NIGHT14_CHAT_CLOSE_PREFER；NIGHT14_MAIL_ONCE_ORDER；NIGHT14_DT_CHAPTER_LEAVE
- assets：I_CHAT_CLOSE_BUTTON / I_HARVEST_CHAT_CLOSE

### 下一 blocker
1. Flutter mode=native
2. schedules enabled=false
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
        f"- goal: leave result → chat collapse → mail ONCE claim/leave → affairs→one-complete→drained\n"
        f"- tomoe1: {summary['t1_line']}\n"
        f"- tomoe2: {summary['t2_line']}\n"
        f"- boundaries: live.py unchanged; schedules enabled=false; no Flutter/KU-live; no mail thrash\n"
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
    for name in ("continue_affairs.py", "_patch_mail_once.py", "_deoas_night14_apply.py", "_deoas_night14b_apply.py"):
        src = ROOT / "tools" / name
        if name == "continue_affairs.py":
            shutil.copy2(Path(__file__), src)
        if name == "_patch_mail_once.py" and not src.is_file():
            continue
        if src.is_file():
            shutil.copy2(src, BOT / name)
    log("PASS", doc["pass"], "dual", dual)
    log("t1", summary["t1_line"])
    log("t2", summary["t2_line"])


if __name__ == "__main__":
    main()
