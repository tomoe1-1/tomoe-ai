# -*- coding: utf-8 -*-
"""tomoe1 WantedQuests: one OAS pass, never enter/exit bounce. tomoe1 only."""
from __future__ import annotations
import os, sys, time, json, traceback
from pathlib import Path

ROOT = Path(r"F:\tomoe-ai")
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import cv2
from standalone.native_runner import NativePlayLoop
from standalone.match import match_asset

DEADLINE = time.mktime(time.strptime("2026-11-14 16:58:00", "%Y-%m-%d %H:%M:%S"))
EVID = ROOT / "data" / "cfc_wq_nov14"
LOCK = ROOT / "models" / "cfc_wq_once.lock"
LOG = EVID / "wq.log"
STOP = EVID / "STOP"
SETTLEMENT_CONTINUE_XY = (641, 694)
AVATAR_BAN = (0, 0, 220, 140)
EVID.mkdir(parents=True, exist_ok=True)

BACK_AIDS = ("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_UI_BACK_RED", "I_DT_COURTYARD_BACK")
AUTO_AIDS = ("I_WQ_AUTO", "I_WQ_AUTO_CHALLENGE", "I_AUTO_CHALLENGE")
GOTO_AIDS = ("I_WQ_GOTO_1", "I_WQ_GOTO_2", "I_WQ_GOTO_3", "I_WQ_GOTO_4")
CLAIM_AIDS = ("I_WQ_BOX", "I_WQ_DONE", "I_REWARD", "I_UI_CONFIRM_YES")
SEAL_AIDS = ("I_WQ_SEAL", "I_WQ_SEAL_CHERRY")
PREPARE_AIDS = ("I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK")
CANCEL_AIDS = ("I_FALSE", "I_UI_CANCEL")
FIND_AIDS = ("I_WQ_BOSS", "I_WQ_NORMAL", "I_WQ_MONSTER", "I_WQ_GOTO_FIGHT")


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{ts()} {msg}\n")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)
        if h:
            ctypes.windll.kernel32.CloseHandle(h)
            return True
    except Exception:
        return False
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


def in_ban(x, y) -> bool:
    return AVATAR_BAN[0] <= x <= AVATAR_BAN[2] and AVATAR_BAN[1] <= y <= AVATAR_BAN[3]


def ocr_blob(loop, img) -> str:
    try:
        hits = (loop.ocr_locate_keyword(img, "", None).get("hits") or [])
        return " ".join(str(h.get("text") or "") for h in hits if h.get("text"))
    except Exception as exc:
        return f"<ocr_fail {exc}>"


def tap(loop, x, y, why: str) -> None:
    if in_ban(x, y) and "back" not in why.lower():
        log(f"SKIP_BAN [{x},{y}] {why}")
        return
    loop.tap_xy(int(x), int(y))
    log(f"TAP [{int(x)},{int(y)}] {why}")
    time.sleep(1.3)


def tap_aid(loop, img, aid: str, why: str, allow_ban: bool = False) -> bool:
    if aid in AUTO_AIDS:
        return False
    try:
        m = match_asset(img, aid)
    except Exception as exc:
        log(f"MATCH_FAIL {aid} {exc}")
        return False
    if not (m.get("ok") and m.get("center")):
        return False
    cx, cy = m["center"]
    if in_ban(cx, cy) and not allow_ban:
        log(f"SKIP_BAN {aid} [{cx},{cy}]")
        return False
    tap(loop, cx, cy, f"{why}:{aid}")
    return True


def any_aid(loop, img, aids, why, allow_ban=False) -> bool:
    for aid in aids:
        if tap_aid(loop, img, aid, why, allow_ban=allow_ban):
            return True
    return False


def aid_visible(img, aid) -> bool:
    try:
        m = match_asset(img, aid)
        return bool(m.get("ok") and m.get("center"))
    except Exception:
        return False


def main() -> int:
    acquire_lock()
    log("START wq_once OAS pass, no enter-exit bounce, tomoe1 only")
    loop = NativePlayLoop(profile_name="tomoe1", read_only=False, task="WantedQuests")
    wq_done = False
    just_goto = False
    in_fight_flow = False
    stuck = 0
    last_page = ""
    n = 0
    try:
        while time.time() < DEADLINE:
            if STOP.exists():
                log("STOP file")
                break
            n += 1
            img = loop.screenshot()
            page = (loop.guess_page(img) or {}).get("page") or "unknown"
            blob = ocr_blob(loop, img)
            log(f"TICK n={n} page={page} done={wq_done} goto={just_goto} fight={in_fight_flow} ocr={blob[:180]}")
            if n % 6 == 1:
                try:
                    cv2.imwrite(str(EVID / f"wq_n{n}_{page}.png"), img)
                except Exception:
                    pass

            # overlays / settlement / exit confirm first
            if "点击屏幕继续" in blob:
                tap(loop, *SETTLEMENT_CONTINUE_XY, "official_bottom_center_continue")
                stuck = 0
                continue
            if "确认退出战斗吗" in blob:
                any_aid(loop, img, CANCEL_AIDS, "battle_exit_cancel")
                stuck = 0
                continue
            # 悬赏封印 panel X sits near the same corner as chat close; never close it
            if "悬赏封印" not in blob and "下次刷新" not in blob and "现世妖怪" not in blob:
                if tap_aid(loop, img, "I_OVERLAY_CLOSE_PINK", "close_overlay"):
                    stuck = 0
                    continue

            # real battle / prepare: only drum, never back, never seal, never leave
            if page in ("page_battle", "page_battle_prepare") or "准备" in blob and "悬赏" not in blob[:20]:
                if any_aid(loop, img, PREPARE_AIDS, "prepare_drum"):
                    in_fight_flow = True
                    stuck = 0
                    continue
                log("WAIT_BATTLE")
                in_fight_flow = True
                time.sleep(2.0)
                stuck = 0
                continue

            # wanted panel: claim, then one 前往; BACK only if no 前往 left
            # only the seal PANEL (下次刷新/现世妖怪), never the chapter map that also prints 悬赏封印
            on_panel = (
                page in ("page_wanted", "page_wanted_quests")
                or "下次刷新" in blob
                or ("现世妖怪" in blob and "邀请好友" in blob)
            )
            if page in ("page_chapter_select", "page_exploration", "page_battle", "page_battle_prepare", "page_main"):
                on_panel = "下次刷新" in blob
            if on_panel and not wq_done:
                if any_aid(loop, img, CLAIM_AIDS, "wq_claim"):
                    just_goto = False
                    stuck = 0
                    time.sleep(0.6)
                    continue
                if any_aid(loop, img, GOTO_AIDS, "wq_goto"):
                    just_goto = True
                    in_fight_flow = True
                    stuck = 0
                    continue
                # OAS: 前往 / 追踪 on the seal panel (classifier may miss I_WQ_GOTO_*)
                try:
                    loc = loop.ocr_locate_keyword(img, "前往", None)
                    hits = loc.get("hits") or []
                    for h in hits:
                        if "前往" in str(h.get("text") or "") and h.get("center"):
                            cx, cy = h["center"]
                            if cy > 140:
                                tap(loop, cx, cy, "wq_goto_ocr")
                                just_goto = True
                                in_fight_flow = True
                                stuck = 0
                                raise SystemExit("tapped_goto")
                    loc = loop.ocr_locate_keyword(img, "追踪", None)
                    hits = loc.get("hits") or []
                    for h in hits:
                        if "追踪" in str(h.get("text") or "") and h.get("center"):
                            cx, cy = h["center"]
                            if cy > 140:
                                tap(loop, cx, cy, "wq_trace_ocr")
                                just_goto = True
                                in_fight_flow = True
                                stuck = 0
                                raise SystemExit("tapped_trace")
                except SystemExit:
                    continue
                except Exception as exc:
                    log(f"OCR_GOTO_FAIL {exc}")
                # no 前往 left -> done, one official back
                goto_left = any(aid_visible(img, a) for a in GOTO_AIDS)
                if not goto_left:
                    wq_done = True
                    log("WQ_DONE no_goto_left")
                    any_aid(loop, img, BACK_AIDS, "wq_leave_done", allow_ban=True)
                    break
                log("WQ_PANEL idle, keep panel")
                time.sleep(1.0)
                continue

            # exploration / chapter / map after 前往: find monster, never back until done
            if page in ("page_exploration", "page_chapter_select", "page_wanted_quests") or just_goto or in_fight_flow:
                if page == "page_chapter_select":
                    tapped_ch = False
                    for name in ("第二十六章", "第二十七章", "第二十八章"):
                        try:
                            loc = loop.ocr_locate_keyword(img, name, None)
                        except Exception as exc:
                            log(f"OCR_CHAPTER_FAIL {name} {exc}")
                            continue
                        for h in (loc.get("hits") or []):
                            if name in str(h.get("text") or "") and h.get("center"):
                                cx, cy = h["center"]
                                if cy > 80:
                                    tap(loop, cx, cy, f"wq_chapter_ocr:{name}")
                                    stuck = 0
                                    just_goto = True
                                    tapped_ch = True
                                    break
                        if tapped_ch:
                            break
                    if tapped_ch:
                        continue
                if any_aid(loop, img, FIND_AIDS, "wq_find"):
                    stuck = 0
                    continue
                if any_aid(loop, img, PREPARE_AIDS, "prepare_drum"):
                    in_fight_flow = True
                    stuck = 0
                    continue
                # open panel only if we are not mid-fight and not just after 前往
                if (not just_goto) and (not in_fight_flow) and any_aid(loop, img, SEAL_AIDS, "open_seal"):
                    stuck = 0
                    continue
                # FORBIDDEN: back while quest is in progress
                log("HOLD_MAP no back")
                just_goto = False
                time.sleep(1.2)
                stuck += 1
                if stuck >= 15:
                    log("MAP_STUCK give_one_open_seal_retry")
                    any_aid(loop, img, SEAL_AIDS, "retry_seal")
                    stuck = 0
                last_page = page
                continue

            # courtyard: enter seal / exploration once
            if page == "page_main" and not wq_done:
                if any_aid(loop, img, SEAL_AIDS, "courtyard_seal"):
                    stuck = 0
                    continue
                if tap_aid(loop, img, "I_MAIN_GOTO_EXPLORATION", "to_exploration"):
                    stuck = 0
                    continue

            # wrong place (guild/growth/foster): leave once, then resume WQ
            if page in ("page_guild", "page_guild_realm", "page_growth", "page_kekkai"):
                any_aid(loop, img, BACK_AIDS, "leave_wrong_page", allow_ban=True)
                stuck = 0
                continue

            log(f"IDLE page={page}")
            if page == last_page:
                stuck += 1
            else:
                stuck = 0
            last_page = page
            time.sleep(1.0)

        log(f"END wq_done={wq_done} ticks={n}")
        try:
            cv2.imwrite(str(EVID / "wq_end.png"), loop.screenshot())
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
