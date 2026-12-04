# -*- coding: utf-8 -*-
"""Durable silent tomoe1 CfC+native daily/weekly trainer (t113u).

Leaves the 结界突破 map when tickets are already 0/30, then plays remaining
dailies through settlement. Single-instance, tomoe1-only (127.0.0.1:16384).
Does not start tools/cfc_play_tomoe1.py. live.py is never imported.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

def _safe_reconfigure():
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_safe_reconfigure()

ROOT = Path(r"F:\tomoe-ai")
sys.path.insert(0, str(ROOT))
for k in list(sys.modules):
    if k.startswith("standalone") or k.startswith("tools.liquid_play"):
        del sys.modules[k]

import cv2
from standalone.native_runner import NativePlayLoop
from standalone.match import match_asset

EV = Path(r"F:\tomoe-ai\data\cfc_dailies_nov14")
EV.mkdir(parents=True, exist_ok=True)
LOG = EV / "loop.log"
HEART = EV / "heartbeat.json"
RESULT = EV / "result.json"
LOCK = ROOT / "models" / "cfc_dailies.lock"
MAIL_FLAG = EV / ("mail_claimed_%s.flag" % datetime.now().strftime("%Y-%m-%d"))

DEVICE = "127.0.0.1:16384"
PROFILE = "tomoe1"
MAX_MINUTES = 90
SETTLEMENT_CONTINUE_XY = (641, 694)
AVATAR_BAN = (0, 0, 220, 140)
SUSHI_BAN = (400, 0, 480, 90)  # top-bar stamina / 寿司 / chat

# Play through combat; never freeze at prepare or first battle frame.
os.environ["TOMOE_STOP_ON_BATTLE"] = "0"

# Saturday daytime plan. 逢魔 is only after the event opens (~17:00+).
# 结界突破 is already 0/30 — never start a new breakthrough fight.
TASKS = [
    "DailyTrifles",
    "KekkaiUtilize",
    "CollectiveMissions",
    "WeeklyTrifles",
    "WeeklyPurchase",
    "WantedQuests",
    "AreaBoss",
    "Hunt",
]
COMBAT_TASKS = {"WantedQuests", "AreaBoss", "Hunt", "DemonEncounter"}
HARD_STOP = {
    "DailyTrifles": {
        "courtyard_drained", "already_done", "completed", "mail_and_affairs_done",
    },
    "KekkaiUtilize": {"hung", "already_carded"},
    "CollectiveMissions": {"already_done", "completed", "quota_exhausted"},
    "WeeklyTrifles": {"already_done", "completed", "quota_exhausted"},
    "WeeklyPurchase": {"already_bought", "no_currency", "already_done"},
    "WantedQuests": {"already_done", "completed", "no_target", "quota_exhausted"},
    "AreaBoss": {"already_done", "completed", "quota_exhausted"},
    "Hunt": {
        "already_done", "completed", "quota_exhausted", "already_challenged",
        "hunt_success", "nether_done",
    },
    "DemonEncounter": {"quota_exhausted", "already_done", "not_open"},
}
# Reasons that mean "in combat / mid-flow" — keep going, do not end the task.
CONTINUE_REASONS = {
    "entered_battle", "need_prepare", "in_battle", "settlement",
    "", None,
}

CFC_BAN = {"click:safe_area", "click:C_SAFE_AREA", "safe_area", "click:area_1",
           "click:area_2", "click:area_3"}

state = {
    "tz": "Asia/Shanghai",
    "started": None,
    "t0": None,
    "phase": "init",
    "task": None,
    "tasks": {},
    "taps": [],
    "cfc_attempts": [],
    "stop_reason": None,
    "final_page": None,
    "account": None,
}


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def log(msg):
    line = f"{now_iso()} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def heartbeat(**extra):
    payload = {
        "ts": now_iso(),
        "phase": state.get("phase"),
        "task": state.get("task"),
        "taps": len(state["taps"]),
        "cfc": len(state["cfc_attempts"]),
        "stop_reason": state.get("stop_reason"),
        "elapsed_min": elapsed_min(),
        "tasks": {k: v.get("status") for k, v in state["tasks"].items()},
    }
    payload.update(extra)
    HEART.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_result(**extra):
    payload = dict(state)
    payload["finished"] = now_iso()
    payload.update(extra)
    # drop non-serializable
    payload.pop("t0", None)
    RESULT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def elapsed_min():
    if not state.get("t0"):
        return 0.0
    return (time.time() - state["t0"]) / 60.0


def time_up():
    return elapsed_min() >= MAX_MINUTES


def match_one(img, aid, threshold=None):
    try:
        kw = {}
        if threshold is not None:
            kw["threshold"] = threshold
        m = match_asset(img, aid, **kw) if kw else match_asset(img, aid)
        return {
            "ok": bool(m.get("ok")),
            "score": round(float(m.get("score") or 0), 3),
            "center": m.get("center"),
        }
    except Exception as exc:
        return {"ok": False, "err": f"{type(exc).__name__}", "score": 0.0, "center": None}


def center_ok(c):
    return isinstance(c, (list, tuple)) and len(c) >= 2 and c[0] is not None and c[1] is not None


def in_rect(xy, rect):
    if not center_ok(xy):
        return False
    x, y, w, h = rect
    return x <= int(xy[0]) <= x + w and y <= int(xy[1]) <= y + h


def banned_xy(xy):
    return in_rect(xy, AVATAR_BAN) or in_rect(xy, SUSHI_BAN)


def save_shot(img, tag):
    path = EV / f"{tag}.png"
    try:
        cv2.imwrite(str(path), img)
    except Exception as exc:
        log(f"SHOT_FAIL {tag} {exc}")
        return None
    return path.name


def guess_page(loop, img=None):
    try:
        rec = loop.guess_page(img) if img is not None else loop.guess_page()
        if isinstance(rec, dict):
            return rec.get("page") or rec.get("page_guess") or "unknown"
        return str(rec or "unknown")
    except Exception:
        return "unknown"


def ocr_blob(loop, img=None):
    try:
        img = img if img is not None else loop.screenshot()
        hits = (loop.ocr_locate_keyword(img, "", None).get("hits") or [])
        texts = [str(h.get("text") or "") for h in hits if h.get("text")]
        return " ".join(texts)
    except Exception:
        return ""


def visible_continue(blob, img=None):
    t = "".join((blob or "").split())
    if "点击屏幕继续" in t:
        return True
    if img is None:
        return False
    # fallback template
    m = match_one(img, "I_SETTLEMENT_CONTINUE")
    return bool(m.get("ok") and m.get("score", 0) >= 0.75)


def looks_exit_dialog(blob, img=None, loop=None):
    t = "".join((blob or "").split())
    if "确认退出战斗吗" in t or "退出战斗吗" in t:
        return True
    try:
        from standalone.native_prefer import exit_dialog_color_heuristic
        if img is not None and exit_dialog_color_heuristic(img):
            return True
    except Exception:
        pass
    return False


def do_tap(loop, xy, *, source, template, score=None, why=""):
    if not center_ok(xy):
        log(f"TAP_SKIP no_center template={template} why={why}")
        return False
    cx, cy = int(xy[0]), int(xy[1])
    if banned_xy((cx, cy)) and template not in (
        "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK",
        "I_HARVEST_CHAT_CLOSE",
    ):
        # official back may sit near the left edge but below the avatar ban,
        # or a yellow back with allow_back. Still never tap the avatar box
        # unless the template is an official back whose center is clearly
        # a back arrow (y usually ~40-80, but avatar is the face at left).
        if in_rect((cx, cy), AVATAR_BAN) and template not in (
            "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK",
        ):
            log(f"TAP_BAN avatar/sushi ({cx},{cy}) template={template} why={why}")
            return False
        if in_rect((cx, cy), SUSHI_BAN):
            log(f"TAP_BAN sushi ({cx},{cy}) template={template} why={why}")
            return False
    try:
        loop.tap_xy(cx, cy)
    except Exception as exc:
        log(f"TAP_ERR {exc}")
        return False
    rec = {
        "source": source,
        "template": template,
        "coords": [cx, cy],
        "score": score,
        "why": why,
        "time": now_iso(),
        "task": state.get("task"),
    }
    state["taps"].append(rec)
    log(f"TAP {json.dumps(rec, ensure_ascii=False)}")
    return True


def try_cfc(loop, img, *, page, episode_step=0):
    info = {
        "source": "cfc",
        "executed": False,
        "would_accept": False,
        "confidence": 0.0,
        "prediction": None,
        "reason": "not_attempted",
        "ts": now_iso(),
        "page": page,
        "task": state.get("task"),
    }
    try:
        from tools.liquid_play import maybe_cfc_execute
        out = maybe_cfc_execute(
            loop, img, page=page, battle=None,
            episode_step=episode_step, do_tap=False,
        )
        info.update({
            "would_accept": bool(out.get("would_accept")),
            "confidence": float(out.get("confidence") or 0),
            "prediction": out.get("prediction"),
            "reason": out.get("reason"),
            "abstain_reason": out.get("abstain_reason"),
            "match": out.get("match") or out.get("tap"),
        })
    except Exception as exc:
        info["reason"] = f"cfc_error:{type(exc).__name__}:{exc}"
        state["cfc_attempts"].append(info)
        return info
    state["cfc_attempts"].append(info)
    conf = float(info.get("confidence") or 0)
    pred = info.get("prediction")
    match = info.get("match") or {}
    if not info.get("would_accept"):
        return info
    if conf < 0.85:
        info["reason"] = f"conf_below_0.85:{conf}"
        return info
    if pred in CFC_BAN or (pred and "safe_area" in str(pred)):
        info["reason"] = f"banned_pred:{pred}"
        return info
    xy = None
    if center_ok(match.get("center")):
        xy = match.get("center")
    elif match.get("x") is not None and match.get("y") is not None:
        xy = [match["x"], match["y"]]
    if not center_ok(xy):
        info["reason"] = "no_visible_match"
        return info
    if banned_xy(xy):
        info["reason"] = "topbar_or_avatar_ban"
        return info
    info["ok_to_tap"] = True
    info["tap_xy"] = [int(xy[0]), int(xy[1])]
    info["match_score"] = match.get("score")
    info["match_asset"] = match.get("asset") or match.get("template")
    info["reason"] = "cfc_ready"
    return info


def unstick(loop, img, blob, page):
    """Judge the current page and clear overlays / settlement / chat / exit dialog."""
    if looks_exit_dialog(blob, img, loop):
        # LEFT 取消, never 确定
        for aid in ("I_E_EXIT_CANCEL", "I_UI_CANCEL"):
            m = match_one(img, aid)
            if m.get("ok") and center_ok(m.get("center")) and m["center"][0] < 700:
                do_tap(loop, m["center"], source="native/OAS", template=aid,
                       score=m["score"], why="exit_dialog_cancel_left")
                time.sleep(0.8)
                return "exit_cancel"
        # official left-side cancel fallback (not the right 确定)
        do_tap(loop, (500, 430), source="native/OAS", template="EXIT_CANCEL_LEFT",
               why="exit_dialog_left_fallback")
        time.sleep(0.8)
        return "exit_cancel"

    if visible_continue(blob, img):
        do_tap(loop, SETTLEMENT_CONTINUE_XY, source="native/OAS",
               template="SETTLEMENT_CONTINUE", why="official_bottom_center_continue")
        time.sleep(1.0)
        return "settlement_continue"

    # chat open: top-right X or the ◀ on the chat panel's right edge
    for aid, thr in (("I_OVERLAY_CLOSE_PINK", 0.7), ("I_CHAT_CLOSE_BUTTON", 0.7),
                     ("I_HARVEST_CHAT_CLOSE", 0.7), ("I_LOVE_CLOSE_LUCK_RED", 0.7)):
        m = match_one(img, aid)
        if m.get("ok") and m.get("score", 0) >= thr and center_ok(m.get("center")):
            cx, cy = m["center"]
            # pink/red X is typically right side; harvest chat close may be mid/right
            if aid == "I_HARVEST_CHAT_CLOSE" or cx >= 700 or cy >= 200:
                do_tap(loop, m["center"], source="native/OAS", template=aid,
                       score=m["score"], why="close_chat_or_overlay")
                time.sleep(0.7)
                return "close_chat"

    # reward / confirm popups that block progress
    t = "".join((blob or "").split())
    if "一键领取" in t or "领取" in t:
        for aid in ("I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL", "I_HARVEST_MAIL_CONFIRM",
                    "I_UI_CONFIRM_YES", "I_REWARD"):
            m = match_one(img, aid)
            if m.get("ok") and m.get("score", 0) >= 0.75 and center_ok(m.get("center")):
                if state.get("task") == "DailyTrifles" or "邮件" in t or "邮箱" in t or "领取" in t:
                    do_tap(loop, m["center"], source="native/OAS", template=aid,
                           score=m["score"], why="claim_or_confirm")
                    if "邮件" in t or aid in ("I_HARVEST_MAIL_ALL", "I_READ_ALL_MAIL"):
                        MAIL_FLAG.write_text(now_iso(), encoding="utf-8")
                    time.sleep(0.8)
                    return "claim"

    return None


def leave_realm_raid(loop):
    """Officially leave 结界突破 / 探索 mid-pages back toward courtyard. No new fight."""
    for i in range(14):
        img = loop.screenshot()
        page = guess_page(loop, img)
        blob = ocr_blob(loop, img)
        tag = f"leave_{i:02d}_{page}"
        save_shot(img, tag)
        log(f"LEAVE i={i} page={page} ocr={blob[:160]}")
        heartbeat(leave_i=i, page=page)
        u = unstick(loop, img, blob, page)
        if u:
            time.sleep(0.6)
            continue
        t = "".join((blob or "").split())
        if page in ("page_main",):
            log("LEAVE arrived courtyard")
            save_shot(img, "leave_courtyard")
            return page
        # still on breakthrough map / realm raid panel — close via top-right red X
        # Do NOT use OCR '结界突破' / '0/30' here: the exploration lobby also
        # labels the 结界突破 icon and may still OCR leftover 0/30.
        if page in ("page_kekkai_toppa", "page_realm_raid"):
            m = match_one(img, "I_UI_BACK_RED")
            if m.get("ok") and center_ok(m.get("center")) and m["center"][0] >= 900:
                do_tap(loop, m["center"], source="native/OAS", template="I_UI_BACK_RED",
                       score=m["score"], why="leave_realm_raid_redx")
                time.sleep(1.1)
                continue
            # some builds use a close at the wooden-frame top-right
            for aid in ("I_RED_CLOSE", "I_UI_BACK_CIRCLE"):
                mm = match_one(img, aid)
                if mm.get("ok") and center_ok(mm.get("center")) and mm["center"][0] >= 900:
                    do_tap(loop, mm["center"], source="native/OAS", template=aid,
                           score=mm["score"], why="leave_realm_raid_close")
                    time.sleep(1.1)
                    break
            else:
                log("LEAVE no right-side close matched; wait and retry")
                time.sleep(0.8)
            continue
        # exploration lobby: yellow/blue back toward courtyard (not avatar)
        if page in ("page_exploration", "page_chapter_select") or "探索" in t:
            # Exploration official back is the top-left arrow; courtyard
            # avatar ban does not apply on this page.
            for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK"):
                m = match_one(img, aid)
                if not (m.get("ok") and center_ok(m.get("center"))):
                    continue
                do_tap(loop, m["center"], source="native/OAS", template=aid,
                       score=m["score"], why=f"leave_{page}_{aid}")
                time.sleep(1.0)
                break
            else:
                time.sleep(0.7)
            continue
        # other subpages: official left/right back, never avatar face
        left_ok = False
        for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK",
                    "I_RED_CLOSE", "I_UI_BACK_RED", "I_UI_BACK_CIRCLE"):
            m = match_one(img, aid)
            if not (m.get("ok") and center_ok(m.get("center"))):
                continue
            cx, cy = m["center"]
            if in_rect((cx, cy), AVATAR_BAN) and cy <= 50 and cx <= 80:
                continue
            if in_rect((cx, cy), SUSHI_BAN):
                continue
            do_tap(loop, m["center"], source="native/OAS", template=aid,
                   score=m["score"], why=f"leave_other_{aid}")
            left_ok = True
            time.sleep(1.0)
            break
        if not left_ok:
            time.sleep(0.7)
    img = loop.screenshot()
    page = guess_page(loop, img)
    save_shot(img, f"leave_final_{page}")
    log(f"LEAVE done page={page}")
    return page


def hunt_special(loop, img, blob, page):
    """Saturday 阴界之门: 挑战, start-round 确定 (right), leave if already done."""
    t = "".join((blob or "").split())
    if any(k in t for k in ("猎猎成功", "已挑战")) and ("0" in t or "剩余" in t or "生命" in t or "HP" in t.upper()):
        # detail already done — leave, do not poke prepare
        for aid in ("I_RED_CLOSE", "I_UI_BACK_RED", "I_UI_BACK_YELLOW"):
            m = match_one(img, aid)
            if m.get("ok") and center_ok(m.get("center")):
                if in_rect(m["center"], AVATAR_BAN) and m["center"][1] <= 50:
                    continue
                do_tap(loop, m["center"], source="native/OAS", template=aid,
                       score=m["score"], why="hunt_already_done_leave")
                return "already_challenged"
        return "already_challenged"
    if "是否要从" in t and "开始挑战" in t:
        # RIGHT gold 确定, never left 取消
        for aid in ("I_NW_START_CONFIRM", "I_UI_CONFIRM_YES", "I_HARVEST_MAIL_CONFIRM"):
            m = match_one(img, aid)
            if m.get("ok") and center_ok(m.get("center")) and m["center"][0] >= 640:
                do_tap(loop, m["center"], source="native/OAS", template=aid,
                       score=m["score"], why="hunt_start_round_confirm_right")
                time.sleep(0.9)
                return "start_confirm"
        # official right confirm fallback
        do_tap(loop, (780, 430), source="native/OAS", template="NW_CONFIRM_RIGHT",
               why="hunt_start_round_right_fallback")
        time.sleep(0.9)
        return "start_confirm"
    # detail page: bottom-left gold 挑战
    if page in ("page_hunt", "page_netherworld", "unknown", "page_town") or "阴界" in t or "麒麟" in t:
        m = match_one(img, "I_NW_CHALLAGE")
        if m.get("ok") and center_ok(m.get("center")):
            do_tap(loop, m["center"], source="native/OAS", template="I_NW_CHALLAGE",
                   score=m["score"], why="hunt_challenge")
            time.sleep(0.9)
            return "challenge"
    return None


def prepare_drum_if_needed(loop, img, blob, page):
    t = "".join((blob or "").split())
    if page in ("page_battle_prepare", "page_battle_team") or ("准备" in t and "预设" in t):
        for aid in ("I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK"):
            m = match_one(img, aid)
            if m.get("ok") and center_ok(m.get("center")) and m["center"][0] >= 900 and m["center"][1] >= 450:
                do_tap(loop, m["center"], source="native/OAS", template=aid,
                       score=m["score"], why="prepare_drum")
                try:
                    loop.prepare_clicked = True
                except Exception:
                    pass
                time.sleep(0.8)
                return True
    return False


def run_task(loop, task, max_steps=48, max_minutes=18):
    state["task"] = task
    state["phase"] = f"task:{task}"
    rec = {
        "task": task,
        "started": now_iso(),
        "status": "running",
        "reason": "",
        "steps": [],
        "pre_page": None,
        "post_page": None,
        "quota": None,
    }
    state["tasks"][task] = rec
    loop.task = task
    loop.read_only = False
    loop.prepare_clicked = False
    if task == "DailyTrifles" and MAIL_FLAG.exists():
        loop.mail_entered = True
        loop.mail_claimed = True
        loop.mail_done = True
        log(f"{task} mail already claimed today, flag={MAIL_FLAG.name}")
    t0 = time.time()
    img = loop.screenshot()
    rec["pre_page"] = guess_page(loop, img)
    save_shot(img, f"{task}_pre")
    log(f"TASK_START {task} pre={rec['pre_page']}")
    heartbeat()

    stuck = 0
    last_sig = ""
    for i in range(max_steps):
        if time_up() or (time.time() - t0) / 60.0 >= max_minutes:
            rec["status"] = "time_cap"
            rec["reason"] = "task_time_cap" if (time.time() - t0) / 60.0 >= max_minutes else "global_time_cap"
            log(f"TASK_STOP {task} {rec['reason']}")
            break
        img = loop.screenshot()
        page = guess_page(loop, img)
        blob = ocr_blob(loop, img)
        sig = page or "unknown"
        if sig == last_sig:
            stuck += 1
        else:
            stuck = 0
            last_sig = sig
        log(f"{task} i={i} page={page} stuck={stuck} ocr={blob[:140]}")
        heartbeat(step=i, page=page)

        # DailyTrifles (mail/祈愿/庭院) must not linger on the 结界 map.
        # Official yellow back only; KU is the next task.
        if task == "DailyTrifles" and page in ("page_guild_realm", "page_kekkai_utilize", "page_realm"):
            backed = False
            for aid in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK"):
                m = match_one(img, aid)
                if m.get("ok") and center_ok(m.get("center")):
                    do_tap(loop, m["center"], source="native/OAS", template=aid,
                           score=m["score"], why="dt_leave_kekkai_map")
                    backed = True
                    rec["steps"].append({"i": i, "page": page, "via": "dt_leave_kekkai", "aid": aid})
                    time.sleep(1.0)
                    break
            if backed:
                continue

        # global unstick first
        u = unstick(loop, img, blob, page)
        if u:
            rec["steps"].append({"i": i, "page": page, "via": "unstick", "what": u})
            if u == "claim" and task == "DailyTrifles":
                loop.mail_claimed = True
                loop.mail_done = True
                MAIL_FLAG.write_text(now_iso(), encoding="utf-8")
            time.sleep(0.5)
            continue

        # never exit mid-battle
        if page == "page_battle":
            rec["steps"].append({"i": i, "page": page, "via": "wait_battle"})
            time.sleep(2.0)
            continue

        if prepare_drum_if_needed(loop, img, blob, page):
            rec["steps"].append({"i": i, "page": page, "via": "prepare_drum"})
            continue

        if task == "Hunt":
            h = hunt_special(loop, img, blob, page)
            if h == "already_challenged":
                rec["status"] = "done"
                rec["reason"] = "already_challenged"
                log(f"TASK_DONE {task} already_challenged")
                break
            if h:
                rec["steps"].append({"i": i, "page": page, "via": "hunt_special", "what": h})
                continue

        # CfC first (legal + confident); else official native fallback
        cfc = try_cfc(loop, img, page=page, episode_step=i)
        if cfc.get("ok_to_tap"):
            ok = do_tap(
                loop, cfc["tap_xy"], source="cfc",
                template=cfc.get("match_asset") or cfc.get("prediction") or "cfc",
                score=cfc.get("match_score") or cfc.get("confidence"),
                why=f"cfc:{cfc.get('prediction')}",
            )
            rec["steps"].append({"i": i, "page": page, "via": "cfc", "pred": cfc.get("prediction"),
                                 "conf": cfc.get("confidence"), "ok": ok})
            if ok:
                time.sleep(0.8)
                continue

        # native / OAS prefer path
        try:
            row = loop.short_run_step(do_tap=True)
        except Exception as exc:
            log(f"{task} short_run_step ERR {type(exc).__name__}:{exc}")
            rec["steps"].append({"i": i, "page": page, "via": "native_error", "err": str(exc)})
            stuck += 1
            time.sleep(0.6)
            continue
        reason = str(row.get("reason") or "")
        stopped = bool(row.get("stopped") or row.get("stop"))
        rec["steps"].append({
            "i": i, "page": row.get("page") or page, "via": "native",
            "stopped": stopped, "reason": reason,
            "actions": row.get("actions") or row.get("taps"),
        })
        log(f"{task} native stop={stopped} reason={reason} page={row.get('page')}")

        # detect mail claim side effects
        if task == "DailyTrifles" and (getattr(loop, "mail_claimed", False) or getattr(loop, "mail_done", False)):
            if not MAIL_FLAG.exists():
                MAIL_FLAG.write_text(now_iso(), encoding="utf-8")

        hard = HARD_STOP.get(task, set())
        if stopped and reason in hard:
            rec["status"] = "done"
            rec["reason"] = reason
            log(f"TASK_DONE {task} {reason}")
            break
        if stopped and reason in CONTINUE_REASONS or reason in CONTINUE_REASONS:
            time.sleep(0.45)
            continue
        if stopped and reason in {"not_open"}:
            rec["status"] = "skipped"
            rec["reason"] = reason
            log(f"TASK_SKIP {task} {reason}")
            break
        if stopped and reason and reason not in CONTINUE_REASONS:
            # honest unknown stop — record and try a couple more unsticks, then accept
            if stuck >= 2:
                rec["status"] = "blocked"
                rec["reason"] = reason
                log(f"TASK_BLOCK {task} {reason}")
                break

        if stuck >= 5:
            # try one more official back / unstick then give up this task if still stuck
            img2 = loop.screenshot()
            page2 = guess_page(loop, img2)
            blob2 = ocr_blob(loop, img2)
            u2 = unstick(loop, img2, blob2, page2)
            if u2:
                stuck = 0
                continue
            rec["status"] = "blocked"
            rec["reason"] = f"stuck_on_{page}"
            save_shot(img2, f"{task}_stuck")
            log(f"TASK_BLOCK {task} stuck_on_{page} ocr={blob2[:120]}")
            break
        time.sleep(0.45)
    else:
        rec["status"] = rec["status"] if rec["status"] not in ("running",) else "step_cap"
        rec["reason"] = rec["reason"] or "step_cap"
        log(f"TASK_STOP {task} step_cap")

    img = loop.screenshot()
    rec["post_page"] = guess_page(loop, img)
    rec["post_ocr"] = ocr_blob(loop, img)[:400]
    rec["finished"] = now_iso()
    save_shot(img, f"{task}_post")
    if rec["status"] == "running":
        rec["status"] = "partial"
        rec["reason"] = rec["reason"] or "ended_running"
    heartbeat()
    write_result()
    return rec


def live_hash():
    import hashlib
    p = ROOT / "trace" / "live.py"
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def schedules_enabled():
    try:
        d = json.loads((ROOT / "server" / "schedules.json").read_text(encoding="utf-8"))
        return bool(d.get("enabled"))
    except Exception:
        return None


def write_lock(pid):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": int(pid), "source": "tools/cfc_dailies_tomoe1.py",
               "ts": now_iso(), "serial": DEVICE}
    LOCK.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_lock():
    try:
        if LOCK.exists():
            cur = json.loads(LOCK.read_text(encoding="utf-8"))
            if int(cur.get("pid") or 0) == os.getpid():
                LOCK.unlink()
    except Exception:
        pass


def main():
    from tools.cfc_tomoe1_login import another_play_loop, ensure_tomoe1_ready

    existing = another_play_loop(exclude=[os.getpid()])
    if existing:
        # another_play_loop also matches this script once PLAY_CMD_MARKERS includes it;
        # if the only hits are ourselves we already excluded pid. If cfc_play is
        # mid-run, do not fight it.
        log("EXIT another play loop alive pids=%s" % existing)
        write_result(stop_reason="another_play_loop")
        return

    write_lock(os.getpid())
    state["started"] = now_iso()
    state["t0"] = time.time()
    state["phase"] = "boot"
    state["live_py_sha256"] = live_hash()
    state["schedules_enabled"] = schedules_enabled()
    log(f"START tomoe1 {DEVICE} live={state['live_py_sha256']} sched={state['schedules_enabled']}")
    if state["live_py_sha256"] != "569AAECBD9C643F894D9283E0E1C9DCC824F67A73F96B0B121036BA25CF9416A":
        log("WARN live.py hash unexpected (not editing it)")
    if state["schedules_enabled"]:
        log("WARN schedules.enabled is true — leaving it untouched")

    boot = ensure_tomoe1_ready(EV / "boot", log=lambda m: log("BOOT " + m))
    if not boot.get("ok"):
        state["stop_reason"] = "boot_or_login_failed:%s" % boot.get("reason")
        write_result()
        log("STOP boot_or_login_failed %s" % boot)
        return
    log("BOOT_OK %s" % boot)

    loop = NativePlayLoop(profile_name=PROFILE, task="DailyTrifles", read_only=False)
    img = loop.screenshot()
    page = guess_page(loop, img)
    blob = ocr_blob(loop, img)
    save_shot(img, "s00_start")
    state["start_page"] = page
    state["start_ocr"] = blob[:400]
    # try to capture account name if visible
    state["account"] = None
    log(f"START_PAGE page={page} ocr={blob[:200]}")
    heartbeat(page=page)

    # Always leave 结界突破 if we are on that map (tickets already 0/30).
    t = "".join((blob or "").split())
    if page in ("page_kekkai_toppa", "page_realm_raid") or "结界突破" in t:
        state["phase"] = "leave_realm_raid"
        page = leave_realm_raid(loop)
        log(f"AFTER_LEAVE page={page}")

    # Skip DemonEncounter before 17:00 Asia/Shanghai (event not open).
    hour = datetime.now().hour
    plan = list(TASKS)
    if hour < 17 and "DemonEncounter" in plan:
        plan.remove("DemonEncounter")
        state["tasks"]["DemonEncounter"] = {
            "status": "skipped", "reason": "event_not_open_before_17",
            "started": now_iso(),
        }
        log("SKIP DemonEncounter event_not_open_before_17")

    for task in plan:
        if time_up():
            state["stop_reason"] = "time_limit"
            break
        # After a combat task, drain settlement before the next one
        img = loop.screenshot()
        blob = ocr_blob(loop, img)
        unstick(loop, img, blob, guess_page(loop, img))
        try:
            run_task(loop, task)
        except Exception as exc:
            log(f"TASK_EXC {task} {type(exc).__name__}:{exc}\n{traceback.format_exc()}")
            state["tasks"][task] = {
                "task": task, "status": "error",
                "reason": f"{type(exc).__name__}:{exc}", "finished": now_iso(),
            }
            write_result()
            # try to unstick and continue the chain
            try:
                img = loop.screenshot()
                unstick(loop, img, ocr_blob(loop, img), guess_page(loop, img))
            except Exception:
                pass

    img = loop.screenshot()
    page = guess_page(loop, img)
    blob = ocr_blob(loop, img)
    save_shot(img, "s99_final")
    state["final_page"] = page
    state["final_ocr"] = blob[:400]
    state["phase"] = "done"
    if not state.get("stop_reason"):
        # summarize
        statuses = {k: v.get("status") for k, v in state["tasks"].items()}
        if all(s in ("done", "skipped") for s in statuses.values() if s):
            state["stop_reason"] = "dailies_complete"
        elif any(s == "blocked" for s in statuses.values()):
            state["stop_reason"] = "some_blocked"
        else:
            state["stop_reason"] = "chain_finished"
    write_result()
    heartbeat()
    log(f"STOP {state['stop_reason']} final_page={page} tasks={ {k:v.get('status') for k,v in state['tasks'].items()} }")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL " + traceback.format_exc())
        state["stop_reason"] = "fatal"
        write_result()
        raise
    finally:
        clear_lock()
