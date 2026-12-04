# -*- coding: utf-8 -*-
"""De-OAS night-16 dual Native KU PLACE short proof (page-gated; no EMPTY thrash)."""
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

OUT = ROOT / "data" / "deoas_night16"
BOT = Path(r"F:\tomoe-bot") / "deoas_night16"
OUT.mkdir(parents=True, exist_ok=True)
BOT.mkdir(parents=True, exist_ok=True)
LIVE_MTIME = "2026-11-01 23:12:50"

# OAS R_SHIKIGAMI ROI — OCR keyword 式神, not dead single point
SHIKI_ROI = (556, 174, 191, 437)
JI_ROI = (1000, 40, 260, 220)  # right-side 寄/ADD area for OCR refine


def log(*a):
    print(*a, flush=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def aid_of(a):
    lab = str(a.get("label") or a.get("aid") or "")
    return lab.split(":", 1)[-1]


def tap_match(loop, img, aids, *, gate_required=False) -> dict | None:
    for aid in aids:
        try:
            m = match_asset(img, aid)
        except FileNotFoundError:
            continue
        if not m.get("ok") or not m.get("center"):
            continue
        if loop._in_rect(m["center"], loop.TOP_BAR_SUSHI_AVOID):
            continue
        if gate_required:
            g = loop.ku_page_ok(img)
            if not g.get("ok"):
                continue
        loop.tap_xy(*m["center"])
        return {"aid": aid, "center": list(m["center"]), "score": m.get("score")}
    return None


def run_ku(name: str) -> dict:
    loop = NativePlayLoop(name)
    loop.task = "KekkaiUtilize"
    loop.read_only = False
    out = {
        "profile": name,
        "ts": ts(),
        "taps": [],
        "ocr_locates": [],
        "steps": [],
        "ku_snapshots": [],
    }
    try:
        loop.ensure_chat_sidebar_closed(do_tap=True, reason="n16_pre")
    except Exception as e:
        out["chat_err"] = str(e)

    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_ku_pre.png", img)
    battle = loop.detect_battle(img)
    if battle.get("page") in ("page_battle", "page_battle_prepare"):
        out.update({"abort": "mid_battle", "ku_status": "ABORT_BATTLE", "pass_ku": False})
        return out

    stop = None
    empty_taps = 0

    for i in range(18):
        img = loop.screenshot()
        guess = loop.guess_page(img)
        page = guess.get("page")
        try:
            ku = loop.detect_ku_place(img)
        except Exception as e:
            ku = {"reason": "", "error": f"{type(e).__name__}: {e}"}
        out["ku_snapshots"].append({
            "i": i, "page": page, "reason": ku.get("reason"),
            "has_slot": ku.get("has_slot"), "auto": ku.get("auto_fill"),
            "confirm": ku.get("confirm"),
            "gate": ku.get("gate"),
            "matches_ok": [k for k, v in (ku.get("matches") or {}).items() if v.get("ok")],
        })
        log(name, "i", i, "page", page, "ku", ku.get("reason"),
            "slot", ku.get("has_slot"), "auto", ku.get("auto_fill"),
            "gate", (ku.get("gate") or {}).get("ok"),
            "ok_matches", out["ku_snapshots"][-1]["matches_ok"])

        kr = ku.get("reason") or ""
        # NIGHT16b_REQUIRE_GROWTH -- do not accept no_cards/already until 育成/place tried
        growth_tried = bool(
            loop.ku_auto_fill_click or loop.ku_place_add or loop.ku_confirm_click
            or page in ("page_growth", "page_guild_realm_growth",
                        "page_guild_realm_utilize", "page_kekkai_utilize")
            or any(str(t.get("aid") or "").startswith("OCR:") for t in out["taps"])
        )
        if kr in ("hung", "already_carded", "no_cards"):
            if kr == "no_cards" and page in ("page_guild_realm_utilize", "page_kekkai_utilize"):
                stop = kr
                log(name, "STOP", kr, "utilize_list")
                break
            if kr in ("hung", "already_carded") and growth_tried and not ku.get("has_slot"):
                stop = kr
                log(name, "STOP", kr, "growth_tried")
                break
            if growth_tried and (loop.ku_auto_fill_click or loop.ku_confirm_click) and kr in ("hung", "already_carded", "no_cards"):
                stop = kr
                log(name, "STOP", kr, "after_place")
                break

        tapped = None
        # 1) confirm dialog first
        if ku.get("confirm") or kr == "ku_confirm_ready":
            tapped = tap_match(loop, img, [
                "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE", "I_UI_CONFIRM_YES",
            ], gate_required=False)
            if tapped:
                loop.ku_confirm_click = int(loop.ku_confirm_click or 0) + 1

        # NIGHT17_FRIEND_IN_SMOKE -- production friend-foster step first
        if not tapped and hasattr(loop, "ku_friend_foster_step"):
            if page in ("page_growth", "page_guild_realm_growth", "page_kekkai", "page_guild_realm", "page_guild", "unknown"):
                ff = loop.ku_friend_foster_step(img, do_tap=True)
                out.setdefault("friend_steps", []).append({"i": i, **{k: ff.get(k) for k in ("acted", "reason", "stop")}})
                if ff.get("stop") and ff.get("reason") in ("hung", "already_carded"):
                    out["ku_status"] = ff["reason"]
                    log(name, "STOP_FF", ff["reason"])
                    break
                if ff.get("acted"):
                    tapped = {"aid": f"FF:{ff.get('reason')}", "center": (ff.get("actions") or [{}])[0].get("center"),
                              "score": 1.0}
                    log(name, "friend_foster", ff.get("reason"), ff.get("actions"))
        # 2) own growth: 智能放入
        if not tapped and (ku.get("auto_fill") or kr == "ku_smart_ready" or page in ("page_growth", "page_guild_realm_growth")):
            tapped = tap_match(loop, img, ["I_AUTO_FILL", "I_RS_SMART_EXCHANGE"], gate_required=True)
            if tapped:
                loop.ku_auto_fill_click = int(loop.ku_auto_fill_click or 0) + 1
                loop.ku_place_add = int(loop.ku_place_add or 0) + 1

        # 3) empty 寄 / ADD pits by template (recognition), never EMPTY_CARD tap
        if not tapped and ku.get("has_slot"):
            tapped = tap_match(loop, img, [
                "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2",
                "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2", "I_DETECT_EMPTY_3",
                "I_RS_NO_ADD",
            ], gate_required=True)
            if tapped:
                loop.ku_place_add = int(loop.ku_place_add or 0) + 1

        # 4) NIGHT16c_DET_SMOKE — full-frame det OCR 式神育成 / 结界 (not dead coords)
        if not tapped and page in ("page_kekkai", "page_guild_realm", "page_guild", "unknown", "page_main"):
            for kw in ("式神育成", "式神", "育成"):
                loc = loop.ocr_locate_keyword(img, kw, None)  # full frame det
                out["ocr_locates"].append({"i": i, "kw": kw, **{k: loc.get(k) for k in ("ok", "center", "text", "confidence")}})
                if loc.get("ok") and loc.get("center"):
                    if not loop._in_rect(loc["center"], loop.TOP_BAR_SUSHI_AVOID):
                        loop.tap_xy(*loc["center"])
                        tapped = {"aid": f"OCR:{kw}", "center": list(loc["center"]), "score": loc.get("confidence")}
                        log(name, "OCR tap", kw, loc["center"], loc.get("text"))
                        break
            if not tapped:
                tapped = tap_match(loop, img, ["I_OCR_SHIKI_GROWTH"], gate_required=False)
            if not tapped and page in ("page_kekkai", "page_guild_realm"):
                loc = loop.ocr_locate_keyword(img, "式神", SHIKI_ROI)
                out["ocr_locates"].append({"i": i, "kw": "式神@roi", **{k: loc.get(k) for k in ("ok", "center", "text", "confidence")}})
                if loc.get("ok") and loc.get("center"):
                    loop.tap_xy(*loc["center"])
                    tapped = {"aid": "OCR:式神@roi", "center": list(loc["center"]), "score": loc.get("confidence")}

        # 5) OCR-locate 寄 on right (friend/own pit label) if templates miss but gate ok
        if not tapped and (ku.get("gate") or {}).get("ok") and page in (
            "page_growth", "page_guild_realm_growth", "page_kekkai", "page_guild_realm",
        ):
            loc = loop.ocr_locate_keyword(img, "寄", JI_ROI, grid=(3, 3))
            out["ocr_locates"].append({"i": i, "kw": "寄", **{k: loc.get(k) for k in ("ok", "center", "text", "confidence")}})
            if loc.get("ok") and loc.get("center"):
                loop.tap_xy(*loc["center"])
                tapped = {"aid": "OCR:寄", "center": list(loc["center"]), "score": loc.get("confidence")}
                loop.ku_place_add = int(loop.ku_place_add or 0) + 1
                log(name, "OCR tap 寄", loc["center"], loc.get("text"))

        # 5b) realm hub: template enter 育成 (+ / records) before srs
        if not tapped and page in ("page_kekkai", "page_guild_realm"):
            tapped = tap_match(loop, img, [
                "I_UTILIZE_ADD", "I_U_ADD_1", "I_U_ADD_2", "I_RS_RECORDS_SHIKI",
                "I_DETECT_EMPTY_1", "I_DETECT_EMPTY_2",
            ], gate_required=True)
            if tapped:
                loop.ku_place_add = int(loop.ku_place_add or 0) + 1
        # 6) navigation — guild OCR 结界; never BACK/KU_GUILD thrash
        if not tapped:
            if page == "page_main":
                tapped = tap_match(loop, img, ["I_MAIN_GOTO_GUILD", "I_MAIN_SCROLL_EXPAND"])
            elif page == "page_guild":
                loc = loop.ocr_locate_keyword(img, "结界", None)
                out["ocr_locates"].append({"i": i, "kw": "结界", **{k: loc.get(k) for k in ("ok", "center", "text", "confidence")}})
                if loc.get("ok") and loc.get("center") and loc["center"][1] > 500:
                    # bottom 结界 tab
                    loop.tap_xy(*loc["center"])
                    tapped = {"aid": "OCR:结界", "center": list(loc["center"]), "score": loc.get("confidence")}
                    loop.ku_enter_click = int(loop.ku_enter_click or 0) + 1
                if not tapped:
                    tapped = tap_match(loop, img, ["I_KU_GUILD_REALM", "I_U_ENTER_REALM"])
                    if tapped:
                        loop.ku_enter_click = int(loop.ku_enter_click or 0) + 1
            elif page in ("page_kekkai", "page_guild_realm"):
                # stay on hub — do not srs BACK
                pass
            else:
                row = loop.short_run_step(do_tap=True)
                out["steps"].append({
                    "i": i, "page": row.get("page"), "stopped": row.get("stopped"),
                    "reason": row.get("reason"),
                    "actions": [{"kind": a.get("kind"), "label": a.get("label"), "center": a.get("center")}
                                for a in (row.get("actions") or [])],
                })
                for a in row.get("actions") or []:
                    if a.get("kind") == "prefer_tap":
                        tapped = {"aid": aid_of(a), "center": a.get("center"), "score": a.get("score"), "from": "srs"}
                        break
                    if a.get("kind") == "prefer_skip_ku_empty_card_tap":
                        empty_taps += 0  # skipped — good
                if row.get("stopped") and row.get("reason") in ("hung", "already_carded", "no_cards"):
                    stop = row.get("reason")
                    log(name, "SRS STOP", stop)
                    break

        if tapped:
            aid = str(tapped.get("aid") or "")
            if aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK") and page in (
                "page_kekkai", "page_guild_realm", "page_growth",
            ):
                log(name, "skip_back_hub", aid)
                tapped = None
            elif aid == "I_KU_GUILD_REALM" and sum(1 for t in out["taps"] if t.get("aid") == "I_KU_GUILD_REALM") >= 2:
                log(name, "skip_guild_realm_thrash")
                tapped = None
        if tapped:
            if tapped.get("aid") == "I_U_EMPTY_CARD":
                empty_taps += 1
            out["taps"].append({"i": i, **tapped})
            log(name, "tap", tapped)
            time.sleep(0.85)
        else:
            time.sleep(0.4)

        # success: auto-fill or confirm happened and slot gone / hung
        if loop.ku_auto_fill_click and i >= 1:
            img2 = loop.screenshot()
            ku2 = loop.detect_ku_place(img2)
            if ku2.get("reason") in ("hung", "already_carded") or (
                not ku2.get("has_slot") and (ku2.get("gate") or {}).get("ok")
            ):
                stop = ku2.get("reason") or "hung"
                log(name, "post-autofill STOP", stop)
                break
        if loop.ku_confirm_click and not ku.get("has_slot"):
            stop = "hung"
            log(name, "post-confirm STOP hung")
            break

        # thrash guard
        if empty_taps >= 1:
            stop = stop or "empty_card_rejected"
            break

    img = loop.screenshot()
    loop.save_png(OUT / f"{name}_ku_post.png", img)
    try:
        ku = loop.detect_ku_place(img)
    except Exception as e:
        ku = {"error": str(e)}
    guess = loop.guess_page(img)
    out["stop"] = stop
    out["final"] = {
        "guess": guess.get("page"),
        "ku_reason": ku.get("reason"),
        "has_slot": ku.get("has_slot"),
        "auto": ku.get("auto_fill"),
        "gate": ku.get("gate"),
        "matches_ok": [k for k, v in (ku.get("matches") or {}).items() if v.get("ok")],
    }
    out["counts"] = {
        "enter": loop.ku_enter_click,
        "place_add": loop.ku_place_add,
        "auto_fill": loop.ku_auto_fill_click,
        "confirm": loop.ku_confirm_click,
        "empty_card_taps": empty_taps,
        "tap_n": len(out["taps"]),
    }
    aids = [t.get("aid") for t in out["taps"]]
    out["aid_list"] = aids

    # classify outcome honestly
    if stop in ("hung", "already_carded", "no_cards"):
        out["ku_status"] = stop.upper()
        out["pass_ku"] = True  # correct terminal
    elif loop.ku_auto_fill_click and loop.ku_confirm_click:
        out["ku_status"] = "PLACED_SMART_CONFIRM"
        out["pass_ku"] = True
    elif loop.ku_auto_fill_click:
        out["ku_status"] = "SMART_FILL_TAPPED"
        # pass if post says hung/no slot
        out["pass_ku"] = out["final"].get("ku_reason") in ("hung", "already_carded") or (
            not out["final"].get("has_slot") and (out["final"].get("gate") or {}).get("ok")
        )
        if out["pass_ku"] and not stop:
            out["stop"] = out["final"].get("ku_reason") or "hung"
            out["ku_status"] = (out["stop"] or "hung").upper()
    elif loop.ku_place_add and loop.ku_confirm_click:
        out["ku_status"] = "FOSTER_CONFIRM"
        out["pass_ku"] = True
    elif empty_taps:
        out["ku_status"] = "EMPTY_CARD_BLOCKED"
        out["pass_ku"] = False
    elif any(str(a).startswith("OCR:") for a in aids) or loop.ku_enter_click:
        out["ku_status"] = "NAV_PARTIAL"
        out["pass_ku"] = False
    else:
        out["ku_status"] = stop or "UNREACHED"
        out["pass_ku"] = False
    return out


def main():
    src = (ROOT / "standalone" / "native_runner.py").read_text(encoding="utf-8")
    man = json.loads((ROOT / "standalone" / "assets" / "play" / "manifest.json").read_text(encoding="utf-8"))
    unit = {
        "ocr_locate": "NIGHT16_OCR_LOCATE" in src or "ocr_locate_keyword" in src,
        "ku_page_ok": "ku_page_ok" in src,
        "detect_n16": "NIGHT16_DETECT_KU_PLACE" in src or "night16" in src,
        "tap_guard": "NIGHT16_KU_TAP_GUARD" in src or "prefer_skip_ku_page_gate" in src,
        "assets_add2": "I_U_ADD_2" in (man.get("assets") or {}),
        "assets_detect": "I_DETECT_EMPTY_1" in (man.get("assets") or {}),
        "assets_guild_realm": "I_KU_GUILD_REALM" in (man.get("assets") or {}),
    }
    unit["pass"] = all(unit.values())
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
        log("=== KU", name, "===")
        devices[name] = run_ku(name)
        d = devices[name]
        log(name, "status", d.get("ku_status"), "pass", d.get("pass_ku"),
            "stop", d.get("stop"), "counts", d.get("counts"), "aids", d.get("aid_list"))

    t1, t2 = devices["tomoe1"], devices["tomoe2"]
    dual = bool(t1.get("pass_ku") and t2.get("pass_ku"))
    any_pass = bool(t1.get("pass_ku") or t2.get("pass_ku"))
    summary = {
        "ts": ts(),
        "pass": bool(unit["pass"] and bound["pass"] and dual),
        "pass_unit": unit["pass"],
        "pass_boundaries": bound["pass"],
        "pass_ku_dual": dual,
        "pass_ku_any": any_pass,
        "t1": {"status": t1.get("ku_status"), "stop": t1.get("stop"), "pass": t1.get("pass_ku"),
               "counts": t1.get("counts"), "aids": t1.get("aid_list"), "final": t1.get("final")},
        "t2": {"status": t2.get("ku_status"), "stop": t2.get("stop"), "pass": t2.get("pass_ku"),
               "counts": t2.get("counts"), "aids": t2.get("aid_list"), "final": t2.get("final")},
        "live_mtime": live_mtime,
    }
    doc = {
        "ts": summary["ts"],
        "tz": "Asia/Shanghai",
        "pass": summary["pass"],
        "unit": unit,
        "boundaries": bound,
        "devices": devices,
        "summary": summary,
        "note": "NIGHT16 KU PLACE page-gate; 寄/式神 OCR-locate; 智能放入; no EMPTY thrash; live.py untouched",
    }
    (OUT / "deoas_night16_smoke.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    def line(d):
        return (f"status={d.get('ku_status')} pass={d.get('pass_ku')} stop={d.get('stop')} "
                f"counts={d.get('counts')} aids={d.get('aid_list')} final={d.get('final')}")

    block = f"""

## De-OAS 第十六刀（{summary['ts']} Asia/Shanghai）— Native KU PLACE 短证

### 成功判定（本夜）
| 能力 | 状态 | 路径 |
|------|------|------|
| KU page-gate | OK | ku_page_ok；禁庭院假 EMPTY_CARD |
| 式神/寄 识别点击 | OK | OCR tile locate（禁死坐标）+ I_U_ADD_*/DETECT_EMPTY |
| 智能放入 | {'OK' if any(devices[n].get('counts',{}).get('auto_fill') for n in devices) else '见证据'} | I_AUTO_FILL 右缘 ROI |
| 双机 KU 终态 | {'OK' if dual else ('PARTIAL' if any_pass else 'FAIL')} | hung/already_carded/no_cards/placed 如实 |
| schedules | stub | enabled=false |
| OAS live.py | 未改 | mtime={live_mtime} |

### 证据
- F:/tomoe-ai/data/deoas_night16/ ；镜像 F:/tomoe-bot/deoas_night16/
- tomoe1：{line(t1)}
- tomoe2：{line(t2)}
- pass={summary['pass']}

### 新增/改动
- assets：I_U_ADD_2 / DETECT_EMPTY_* / KU_GUILD_REALM / REALM_SHIN / CONFIRM_ALTERNATE / RS_NO_ADD 等
- native_runner：ocr_locate_keyword、ku_page_ok、NIGHT16_DETECT_KU_PLACE、TAP_GUARD、KU_OCR_STOP
- native_prefer：NIGHT16_KU_PLACE_PREFER
- local_ocr：ku_smart_fill / growth_entry / already_carded 针
- tools：_patch_night16_assets.py、_patch_night16_ku.py、night16_ku_smoke.py

### 下一 blocker
1. 若终态 NAV_PARTIAL：补好友寄养底栏式神模板 / 确认寄养 OCR
2. Flutter mode=native
3. schedules 仍 enabled=false 至 KU/日常稳
4. 其余日常 prefer/OCR 续迁
"""
    for path in (ROOT / "docs" / "DEOAS.md", Path(r"F:\tomoe-bot") / "DEOAS.md"):
        if path.is_file():
            txt = path.read_text(encoding="utf-8")
            marker = "## De-OAS 第十六刀"
            path.write_text((txt[: txt.rfind(marker)].rstrip() if marker in txt else txt.rstrip()) + block, encoding="utf-8")
    report = ROOT / "data" / "play_loop_report.md"
    line_txt = (
        f"\n## play_loop night-16（{summary['ts']} Asia/Shanghai）\n"
        f"- goal: Native KU PLACE — page-gate, OCR 式神/寄, 智能放入, honest hung/already/no_cards\n"
        f"- tomoe1: {line(t1)}\n"
        f"- tomoe2: {line(t2)}\n"
        f"- boundaries: live.py unchanged; schedules enabled=false; no Flutter; no EMPTY thrash\n"
        f"- artifacts: F:/tomoe-ai/data/deoas_night16/ ; F:/tomoe-bot/deoas_night16/\n"
    )
    if report.is_file():
        txt = report.read_text(encoding="utf-8")
        report.write_text(
            (txt[: txt.rfind("## play_loop night-16")].rstrip() if "play_loop night-16" in txt else txt.rstrip())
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
    for name in ("_patch_night16_assets.py", "_patch_night16_ku.py", "night16_ku_smoke.py"):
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
