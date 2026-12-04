# -*- coding: utf-8 -*-
"""tomoe1: silently walk remaining dailies before 16:58, judging the page every step."""
from __future__ import annotations

import os
import sys
import time
import json
import traceback
from pathlib import Path

ROOT = Path(r"F:\tomoe-ai")
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import cv2
from standalone.native_runner import NativePlayLoop
from standalone.match import match_asset
from standalone import native_prefer as prefer

DEADLINE = time.mktime(time.strptime("2026-11-14 16:58:00", "%Y-%m-%d %H:%M:%S"))
EVID = ROOT / "data" / "cfc_dailies_nov14"
LOCK = ROOT / "models" / "cfc_until17.lock"
LOG = EVID / "until17.log"
STOP = EVID / "STOP"
SETTLEMENT_CONTINUE_XY = (641, 694)
AVATAR_BAN = (0, 0, 220, 140)
EVID.mkdir(parents=True, exist_ok=True)

TASK_ORDER = ["wish", "ku", "mail", "weekly", "wq", "ab", "hunt"]


def ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    line = f"{ts()} {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import ctypes
        SYNCHRONIZE = 0x00100000
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if h:
            ctypes.windll.kernel32.CloseHandle(h)
            return True
    except Exception:
        pass
    return False


def acquire_lock() -> None:
    if LOCK.exists():
        try:
            old = int(LOCK.read_text(encoding="utf-8").strip().splitlines()[0])
        except Exception:
            old = 0
        if old and old != os.getpid() and pid_alive(old):
            log(f"EXIT already_running pid={old}")
            sys.exit(0)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")


def release_lock() -> None:
    try:
        if LOCK.exists() and LOCK.read_text(encoding="utf-8").strip().splitlines()[0] == str(os.getpid()):
            LOCK.unlink()
    except Exception:
        pass


def in_rect(pt, rect) -> bool:
    x, y = pt
    x0, y0, x1, y1 = rect
    return x0 <= x <= x1 and y0 <= y <= y1


def ocr_blob(loop, img) -> str:
    try:
        hits = (loop.ocr_locate_keyword(img, "", None).get("hits") or [])
        return " ".join(str(h.get("text") or "") for h in hits if h.get("text"))
    except Exception as exc:
        return f"<ocr_fail {exc}>"


def save_shot(img, name: str) -> None:
    try:
        cv2.imwrite(str(EVID / name), img)
    except Exception:
        pass


def tap_xy(loop, x, y, why: str) -> None:
    if in_rect((x, y), AVATAR_BAN) and "back" not in why.lower() and "I_UI_BACK" not in why:
        log(f"SKIP_AVATAR_BAN [{x},{y}] {why}")
        return
    loop.tap_xy(int(x), int(y))
    log(f"TAP [{int(x)},{int(y)}] {why}")
    time.sleep(1.2)


def tap_asset(loop, img, aid: str, why: str, allow_back: bool = False) -> bool:
    try:
        m = match_asset(img, aid)
    except Exception as exc:
        log(f"MATCH_FAIL {aid} {exc}")
        return False
    if not (m.get("ok") and m.get("center")):
        return False
    cx, cy = m["center"]
    if in_rect((cx, cy), AVATAR_BAN) and not allow_back and aid not in ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_DT_COURTYARD_BACK", "I_GUILD_TO_WISH"):
        log(f"SKIP_BAN {aid} [{cx},{cy}]")
        return False
    tap_xy(loop, cx, cy, f"{why}:{aid}")
    return True


def call_step(loop, name: str, img):
    fn = getattr(loop, name, None)
    if not callable(fn):
        return None
    try:
        return fn(image=img, do_tap=True)
    except TypeError:
        try:
            return fn(image=img)
        except Exception as exc:
            log(f"STEP_ERR {name} {exc}")
            return None
    except Exception as exc:
        log(f"STEP_ERR {name} {exc}")
        return None


def main() -> int:
    acquire_lock()
    log("START until17 tomoe1 only, skip toppa/CM (already done), deadline 16:58")
    loop = NativePlayLoop(profile_name="tomoe1", read_only=False, task="DailyTrifles")
    done = {k: False for k in TASK_ORDER}
    done["wish"] = True  # already insufficient today 16:05
    last_page = ""
    stuck = 0
    n = 0
    try:
        while time.time() < DEADLINE:
            if STOP.exists():
                log("STOP file")
                break
            if all(done.values()):
                log("ALL_DONE")
                break
            n += 1
            img = loop.screenshot()
            page = (loop.guess_page(img) or {}).get("page") or "unknown"
            blob = ocr_blob(loop, img)
            log(f"TICK n={n} page={page} done={json.dumps(done, ensure_ascii=False)} ocr={blob[:180]}")

            if "点击屏幕继续" in blob:
                tap_xy(loop, *SETTLEMENT_CONTINUE_XY, "official_bottom_center_continue")
                stuck = 0
                continue
            if "确认退出战斗吗" in blob:
                if tap_asset(loop, img, "I_UI_CANCEL", "battle_exit_cancel") or tap_asset(loop, img, "I_FALSE", "battle_exit_cancel"):
                    stuck = 0
                    continue
            if "是否要从" in blob and "开始挑战" in blob:
                if tap_asset(loop, img, "I_UI_CONFIRM_YES", "netherworld_start_confirm"):
                    stuck = 0
                    continue

            # pink X / chat close first
            if tap_asset(loop, img, "I_OVERLAY_CLOSE_PINK", "close_overlay"):
                stuck = 0
                continue

            acted = False
            current = next((t for t in TASK_ORDER if not done[t]), None)

            if current == "wish" and not done["wish"]:
                out = call_step(loop, "guild_wish_depth_step", img)
                log(f"WISH {out}")
                if out:
                    reason = str(out.get("reason") or "")
                    if out.get("stop") or reason in ("already_full", "insufficient", "already_thanked", "wish_no_target"):
                        done["wish"] = True
                        log(f"WISH_DONE {reason}")
                        save_shot(img, "wish_done.png")
                    elif out.get("acted"):
                        acted = True

            elif current == "ku" and not done["ku"]:
                # enter realm from guild hall if needed
                if page in ("page_guild", "page_main", "unknown"):
                    for aid in ("I_KU_GUILD_REALM", "I_U_ENTER_REALM", "I_REALM_SHIN"):
                        if tap_asset(loop, img, aid, "enter_ku"):
                            acted = True
                            break
                out = call_step(loop, "ku_realm_harvest_step", img)
                log(f"KU_HARVEST {out}")
                if out and (out.get("acted") or out.get("harvested")):
                    acted = True
                for meth in ("ku_foster_step", "ku_friend_foster_step", "kekkai_utilize_step", "ku_depth_step"):
                    out2 = call_step(loop, meth, img if not acted else loop.screenshot())
                    if out2:
                        log(f"KU {meth} {out2}")
                        if out2.get("acted"):
                            acted = True
                        if out2.get("stop") or str(out2.get("reason") or "").endswith("_done"):
                            done["ku"] = True
                # fallback prefer
                if not acted:
                    for item in prefer.prefer_for("KekkaiUtilize", page) or []:
                        if item.startswith("click:") and tap_asset(loop, img, item.split(":", 1)[1], "ku_prefer"):
                            acted = True
                            break
                # if we have been on realm and nothing left, mark done after 8 idle ticks handled below
                if page in ("page_guild_realm", "page_kekkai") and stuck >= 6:
                    done["ku"] = True
                    log("KU_DONE stuck_on_realm")
                    save_shot(img, "ku_done.png")

            elif current == "mail" and not done["mail"]:
                loop.task = "DailyTrifles"
                if getattr(loop, "mail_done", False) or getattr(loop, "mail_claimed", False):
                    done["mail"] = True
                    log("MAIL_DONE already")
                else:
                    for meth in ("mail_step", "daily_mail_step", "harvest_mail_step"):
                        out = call_step(loop, meth, img)
                        if out:
                            log(f"MAIL {meth} {out}")
                            if out.get("acted"):
                                acted = True
                            if out.get("stop") or out.get("done"):
                                done["mail"] = True
                    if not acted:
                        for item in prefer.prefer_for("DailyTrifles", page) or []:
                            aid = item.split(":", 1)[1] if item.startswith("click:") else ""
                            if not aid:
                                continue
                            # do not re-open mail if we already left; skip random daily openers if on guild
                            if tap_asset(loop, img, aid, "mail_prefer", allow_back=aid.startswith("I_UI_BACK")):
                                acted = True
                                break
                    if stuck >= 8:
                        done["mail"] = True
                        log("MAIL_SKIP stuck")

            elif current == "weekly" and not done["weekly"]:
                loop.task = "WeeklyTrifles"
                out = None
                for meth in ("weekly_trifles_step", "weekly_purchase_step"):
                    out = call_step(loop, meth, img)
                    if out:
                        log(f"WEEKLY {meth} {out}")
                        if out.get("acted"):
                            acted = True
                        if out.get("stop") or out.get("done"):
                            done["weekly"] = True
                if not acted:
                    for item in prefer.prefer_for("WeeklyTrifles", page) or []:
                        if item.startswith("click:") and tap_asset(loop, img, item.split(":", 1)[1], "weekly_prefer"):
                            acted = True
                            break
                if stuck >= 8:
                    done["weekly"] = True
                    log("WEEKLY_SKIP stuck")

            elif current == "wq" and not done["wq"]:
                loop.task = "WantedQuests"
                for meth in ("wanted_quest_step", "wq_depth_step", "wq_step"):
                    out = call_step(loop, meth, img)
                    if out:
                        log(f"WQ {meth} {out}")
                        if out.get("acted"):
                            acted = True
                        if out.get("stop") or out.get("done"):
                            done["wq"] = True
                if not acted:
                    for item in prefer.prefer_for("WantedQuests", page) or []:
                        if item.startswith("click:") and tap_asset(loop, img, item.split(":", 1)[1], "wq_prefer"):
                            acted = True
                            break
                if stuck >= 10:
                    done["wq"] = True
                    log("WQ_SKIP stuck")

            elif current == "ab" and not done["ab"]:
                loop.task = "AreaBoss"
                for meth in ("area_boss_step", "ab_depth_step"):
                    out = call_step(loop, meth, img)
                    if out:
                        log(f"AB {meth} {out}")
                        if out.get("acted"):
                            acted = True
                        if out.get("stop") or out.get("done"):
                            done["ab"] = True
                if not acted:
                    for item in prefer.prefer_for("AreaBoss", page) or []:
                        if item.startswith("click:") and tap_asset(loop, img, item.split(":", 1)[1], "ab_prefer"):
                            acted = True
                            break
                if stuck >= 10:
                    done["ab"] = True
                    log("AB_SKIP stuck")

            elif current == "hunt" and not done["hunt"]:
                loop.task = "Hunt"
                # leave finished detail
                if "狩猎成功" in blob or "已挑战" in blob:
                    done["hunt"] = True
                    log("HUNT_DONE already_challenged")
                    tap_asset(loop, img, "I_UI_BACK_YELLOW", "leave_hunt_done", allow_back=True)
                    continue
                for meth in ("hunt_step", "netherworld_step", "hunt_depth_step"):
                    out = call_step(loop, meth, img)
                    if out:
                        log(f"HUNT {meth} {out}")
                        if out.get("acted"):
                            acted = True
                        if out.get("stop") or out.get("done"):
                            done["hunt"] = True
                if not acted:
                    # official: detail 挑战 first
                    for aid in ("I_NW_CHALLAGE", "I_NW_CHALLENGE", "I_HUNT_CHALLENGE"):
                        if tap_asset(loop, img, aid, "hunt_challenge"):
                            acted = True
                            break
                    if not acted:
                        for item in prefer.prefer_for("Hunt", page) or []:
                            if item.startswith("click:") and tap_asset(loop, img, item.split(":", 1)[1], "hunt_prefer"):
                                acted = True
                                break
                if stuck >= 12:
                    done["hunt"] = True
                    log("HUNT_SKIP stuck")

            if not acted:
                # page-judge unstick: official yellow back out of leftover maps, never idle
                if page in ("page_chapter_select", "page_exploration", "page_guild", "page_main") and stuck >= 3:
                    if tap_asset(loop, img, "I_UI_BACK_YELLOW", "unstick_back", allow_back=True):
                        acted = True
                if not acted:
                    log(f"IDLE page={page} task={current} stuck={stuck}")
                    time.sleep(1.0)

            if page == last_page and not acted:
                stuck += 1
            else:
                stuck = 0
            last_page = page

            if n % 8 == 1:
                save_shot(img, f"until17_n{n}_{page}.png")
            time.sleep(0.4)

        log(f"END done={json.dumps(done, ensure_ascii=False)} ticks={n} time_left={int(DEADLINE-time.time())}s")
        try:
            img = loop.screenshot()
            save_shot(img, "until17_end.png")
        except Exception:
            pass
        return 0
    except Exception:
        log("FATAL " + traceback.format_exc())
        return 1
    finally:
        release_lock()


if __name__ == "__main__":
    sys.exit(main())
