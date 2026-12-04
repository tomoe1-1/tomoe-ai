# -*- coding: utf-8 -*-
"""Official tomoe1 boot + login for the durable CfC start path.

Only 127.0.0.1:16384 / MuMu vmindex 0. Never touches vmindex 1 or tomoe2 (16448).
Login uses OAS Restart / SwitchAccount rois and assets, not random taps.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"F:\tomoe-ai")
ADB = Path(r"D:\MuMuPlayer\nx_main\adb.exe")
CLI = Path(r"D:\MuMuPlayer\nx_main\mumu-cli.exe")
SERIAL = "127.0.0.1:16384"
VMINDEX = "0"
GAME_PKG = "com.netease.onmyoji.wyzymnqsd_cps"
GAME_COMPONENT = "com.netease.onmyoji.wyzymnqsd_cps/com.netease.onmyoji.tag0"
LOCK = ROOT / "models" / "cfc_play.lock"

ENTER_ROI = (592, 558, 96, 89)
ENTER_ROI_OLD = (550, 567, 176, 56)
ENTER_BTN = (594, 549, 94, 96)
SKIP_ROI = (1046, 35, 130, 37)
SKIP2_ROI = (1110, 35, 100, 45)
CLICK_ENTER_PROMPT = "点击屏幕进入游戏"

CLOSE_ASSETS = (
    "I_WATCH_VIDEO_CANCEL",
    "I_LOGIN_RED_CLOSE",
    "I_LOGIN_YELLOW_CLOSE",
    "I_LOGIN_LOAD_DOWN",
    "I_EARLY_SERVER_CANCEL",
    "I_LOGIN_LOGIN_CANCEL_BIND_PHONE",
    "I_CANCEL_BATTLE",
    "I_HARVEST_CHAT_CLOSE",
    "I_CHAT_CLOSE_BUTTON",
    "I_UI_CONFIRM_SAMLL",
)
READY_ASSETS = (
    "I_MAIN_GOTO_EXPLORATION",
    "I_MAIN_GOTO_TOWN",
    "I_CHECK_MAIN",
    "I_CHECK_EXPLORATION",
    "I_EXPLORATION_TITLE",
    "I_REALM_RAID",
    "I_FRESH",
    "I_RR_PERSON",
    "I_PREPARE_HIGHLIGHT",
    "I_FIRE",
    "I_SOUL_RAID",
    "I_WIN",
    "I_REWARD",
    "I_BATTLE_INFO",
)
BAN_ASSETS = (
    "I_LOGIN_LOGIN_GOTO_BIND_PHONE",
    "I_LOGIN_LOGIN_ENSURE_BIND_PHONE",
    "I_EARLY_SERVER",
)
PLAY_CMD_MARKERS = ("cfc_play_tomoe1.py", r"cfc_exp_nov14\\_run_loop.py", "cfc_exp_nov14/_run_loop.py", "cfc_dailies_tomoe1.py")


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _run(args, timeout=30, text=True):
    return subprocess.run(
        args, capture_output=True, timeout=timeout,
        text=text, encoding="utf-8" if text else None, errors="replace",
    )


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    try:
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
    except Exception:
        pass
    try:
        r = _run(["tasklist", "/FI", f"PID eq {int(pid)}"], timeout=10)
        return str(pid) in (r.stdout or "") and "No tasks" not in (r.stdout or "") and "没有运行的任务" not in (r.stdout or "")
    except Exception:
        return False


def iter_python_commands():
    try:
        r = _run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Depth 2"],
            timeout=45,
        )
        data = json.loads(r.stdout) if (r.stdout or "").strip() else []
        if isinstance(data, dict):
            data = [data]
        for row in data:
            yield int(row.get("ProcessId") or 0), (row.get("CommandLine") or "")
    except Exception:
        return


def find_play_pids(exclude=None):
    exclude = set(int(x) for x in (exclude or []) if x)
    exclude.add(os.getpid())
    try:
        exclude.add(os.getppid())
    except Exception:
        pass
    found = []
    for pid, cmd in iter_python_commands():
        if not pid or pid in exclude:
            continue
        low = cmd.replace("/", "\\")
        if any(m.replace("/", "\\") in low for m in PLAY_CMD_MARKERS):
            found.append(pid)
    return found


def read_lock():
    if not LOCK.exists():
        return None
    try:
        return json.loads(LOCK.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_lock(pid, source):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": int(pid), "source": source, "ts": _now(), "serial": SERIAL}
    LOCK.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def another_play_loop(exclude=None):
    pids = find_play_pids(exclude=exclude)
    if pids:
        return pids
    lock = read_lock()
    if lock and pid_alive(int(lock.get("pid") or 0)) and int(lock.get("pid")) not in set(int(x) for x in (exclude or []) if x) and int(lock.get("pid")) != os.getpid():
        return [int(lock["pid"])]
    return []


def roi_center(roi):
    x, y, w, h = roi
    return int(x + w / 2), int(y + h / 2)


def crop(img, roi):
    x, y, w, h = roi
    H, W = img.shape[:2]
    x2, y2 = min(W, x + w), min(H, y + h)
    x, y = max(0, x), max(0, y)
    if x2 <= x or y2 <= y:
        return None
    return img[y:y2, x:x2]


def keyword_in(blob, *keys):
    t = "".join((blob or "").split())
    return any(k in t for k in keys)


def mumu_info0():
    r = _run([str(CLI), "info", "--vmindex", VMINDEX], timeout=20)
    try:
        return json.loads(r.stdout or "{}")
    except Exception:
        return {"raw": r.stdout, "stderr": r.stderr, "rc": r.returncode}


def ensure_mumu_tomoe1(log):
    info = mumu_info0()
    name = str(info.get("name") or "")
    if name and name != "tomoe1":
        raise RuntimeError("vmindex 0 is not tomoe1: %s" % name)
    if info.get("is_android_started") or info.get("player_state") == "start_finished":
        log("mumu tomoe1 already started adb=%s" % info.get("adb_port"))
        return info
    log("launch mumu vmindex 0 (tomoe1) only")
    r = _run([str(CLI), "control", "--vmindex", VMINDEX, "launch"], timeout=30)
    log("mumu launch rc=%s out=%s err=%s" % (r.returncode, (r.stdout or "").strip()[:300], (r.stderr or "").strip()[:200]))
    t0 = time.time()
    while time.time() - t0 < 180:
        info = mumu_info0()
        if info.get("is_android_started") or info.get("player_state") == "start_finished":
            return info
        time.sleep(5)
    raise RuntimeError("tomoe1 android did not start: %s" % info)


def ensure_adb(log):
    _run([str(ADB), "connect", SERIAL], timeout=20)
    t0 = time.time()
    while time.time() - t0 < 60:
        r = _run([str(ADB), "devices"], timeout=15)
        if SERIAL in (r.stdout or "") and "offline" not in (r.stdout or "").split(SERIAL, 1)[-1].splitlines()[0]:
            log("adb online %s" % SERIAL)
            return True
        _run([str(ADB), "connect", SERIAL], timeout=15)
        time.sleep(3)
    raise RuntimeError("adb %s not online" % SERIAL)


def game_resumed(log):
    r = _run([str(ADB), "-s", SERIAL, "shell", "dumpsys", "activity", "activities"], timeout=30)
    text = r.stdout or ""
    resumed = [ln.strip() for ln in text.splitlines() if "topResumedActivity" in ln or "mResumedActivity" in ln]
    for ln in resumed:
        log("focus %s" % ln[:240])
        if GAME_PKG in ln:
            return True
    return False


def ensure_game(log):
    if game_resumed(log):
        log("game already resumed")
        return
    log("am start %s" % GAME_COMPONENT)
    r = _run([str(ADB), "-s", SERIAL, "shell", "am", "start", "-n", GAME_COMPONENT], timeout=20)
    log("am start out=%s" % ((r.stdout or "") + (r.stderr or "")).strip()[:300])
    t0 = time.time()
    while time.time() - t0 < 60:
        if game_resumed(log):
            return
        time.sleep(3)
    # still continue; login OCR may work even if dumpsys is late


def match_one(img, aid):
    from standalone.match import match_asset
    try:
        m = match_asset(img, aid)
        return {"ok": bool(m.get("ok")), "score": float(m.get("score") or 0), "center": m.get("center")}
    except Exception as exc:
        return {"ok": False, "score": 0.0, "center": None, "err": type(exc).__name__}


def ocr_blob(loop, img, roi=None):
    target = img if roi is None else crop(img, roi)
    if target is None:
        return "", []
    try:
        full = loop.ocr_locate_keyword(target, "", None)
        hits = [h for h in (full.get("hits") or []) if h.get("text")]
        blob = " ".join(str(h.get("text") or "") for h in hits)
        return blob, hits
    except Exception as exc:
        return "OCR_ERR:%s" % type(exc).__name__, []


def page_ready(img, blob=""):
    ready = {a: match_one(img, a) for a in READY_ASSETS}
    strong = [a for a, m in ready.items() if m.get("ok") and m["score"] >= 0.7]
    if any(a in strong for a in ("I_MAIN_GOTO_EXPLORATION", "I_CHECK_MAIN", "I_MAIN_GOTO_TOWN")):
        return "courtyard", ready
    if any(a in strong for a in ("I_CHECK_EXPLORATION", "I_EXPLORATION_TITLE", "I_REALM_RAID")) or keyword_in(blob, "结界突破"):
        return "exploration_or_toppa", ready
    if any(a in strong for a in ("I_FRESH", "I_RR_PERSON")):
        return "toppa_map", ready
    if any(a in strong for a in ("I_PREPARE_HIGHLIGHT", "I_FIRE", "I_BATTLE_INFO", "I_SOUL_RAID", "I_WIN", "I_REWARD")):
        return "battle_or_settle", ready
    # t113u: already inside the game on 结界 / 寮 / 祈愿 etc. (not a login page)
    if keyword_in(blob, "结界卡", "式神育成", "结界防守", "结界移守", "结界际守", "阴阳寮", "祈愿", "町中", "一键领取"):
        return "already_in_game", ready
    return None, ready


def official_login(loop, out_dir: Path, log, max_seconds=180):
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(img, name):
        path = out_dir / f"{name}.png"
        try:
            cv2.imwrite(str(path), img)
        except Exception:
            pass
        return path

    t0 = time.time()
    step = 0
    while time.time() - t0 < max_seconds:
        step += 1
        img = loop.screenshot()
        save(img, f"boot_{step:02d}")
        blob, hits = ocr_blob(loop, img)
        kind, ready = page_ready(img, blob)
        log("login step=%s kind=%s ocr=%s" % (step, kind, (blob or "")[:160]))
        if kind:
            save(img, "boot_ready")
            return {"ok": True, "reason": kind, "steps": step, "ocr": blob[:400]}

        cancel = match_one(img, "I_LOGIN_LOGIN_CANCEL_BIND_PHONE")
        bind = match_one(img, "I_LOGIN_LOGIN_GOTO_BIND_PHONE")
        if bind.get("ok") and cancel.get("ok") and cancel["score"] >= 0.7 and cancel.get("center"):
            cx, cy = cancel["center"]
            log("tap cancel_bind %s,%s" % (cx, cy))
            loop.tap_xy(int(cx), int(cy))
            time.sleep(1.0)
            continue
        early = match_one(img, "I_EARLY_SERVER")
        early_c = match_one(img, "I_EARLY_SERVER_CANCEL")
        if early.get("ok") and early_c.get("ok") and early_c["score"] >= 0.7 and early_c.get("center"):
            cx, cy = early_c["center"]
            log("tap early_server_cancel %s,%s" % (cx, cy))
            loop.tap_xy(int(cx), int(cy))
            time.sleep(1.0)
            continue

        acted = False
        for aid in CLOSE_ASSETS:
            m = match_one(img, aid)
            if m.get("ok") and m["score"] >= 0.75 and m.get("center"):
                cx, cy = m["center"]
                if cx < 120 and cy < 120:
                    continue
                log("tap %s %s,%s score=%.3f" % (aid, cx, cy, m["score"]))
                loop.tap_xy(int(cx), int(cy))
                acted = True
                time.sleep(0.9)
                break
        if acted:
            continue

        skip_blob, _ = ocr_blob(loop, img, SKIP_ROI)
        skip2, _ = ocr_blob(loop, img, SKIP2_ROI)
        if keyword_in(skip_blob, "点击屏幕跳过") or keyword_in(skip2, "跳过"):
            xy = roi_center(SKIP_ROI if keyword_in(skip_blob, "点击屏幕跳过") else SKIP2_ROI)
            log("tap skip %s" % (xy,))
            loop.tap_xy(*xy)
            time.sleep(0.8)
            continue

        if keyword_in(blob, CLICK_ENTER_PROMPT):
            prompt_hits = [h for h in hits if CLICK_ENTER_PROMPT in "".join(str(h.get("text") or "").split())]
            if prompt_hits and prompt_hits[0].get("center"):
                xy = tuple(int(v) for v in prompt_hits[0]["center"][:2])
            else:
                xy = (640, 400)
            log("tap click_screen_enter %s" % (xy,))
            loop.tap_xy(*xy)
            time.sleep(1.2)
            continue

        enter_blob, _ = ocr_blob(loop, img, ENTER_ROI)
        enter_old, _ = ocr_blob(loop, img, ENTER_ROI_OLD)
        if keyword_in(enter_blob, "进入游戏") or keyword_in(enter_old, "进入游戏") or keyword_in(blob, "进入游戏"):
            roi = ENTER_ROI if keyword_in(enter_blob, "进入游戏") else (ENTER_ROI_OLD if keyword_in(enter_old, "进入游戏") else ENTER_BTN)
            xy = roi_center(roi)
            log("tap enter_game %s roi=%s" % (xy, roi))
            loop.tap_xy(*xy)
            time.sleep(2.0)
            continue

        time.sleep(1.5)

    return {"ok": False, "reason": "login_timeout", "steps": step}


def ensure_tomoe1_ready(out_dir, max_seconds=180, log=None):
    """Boot MuMu tomoe1, launch the game, official-login until a playable page."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def log_fn(msg):
        line = "%s %s" % (_now(), msg)
        lines.append(line)
        print(line, flush=True)
        if log:
            log(msg)
        with (out_dir / "boot.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    ensure_mumu_tomoe1(log_fn)
    ensure_adb(log_fn)
    ensure_game(log_fn)

    sys_path_ok = str(ROOT)
    import sys
    if sys_path_ok not in sys.path:
        sys.path.insert(0, sys_path_ok)
    from standalone.native_runner import NativePlayLoop
    loop = NativePlayLoop(profile_name="tomoe1", task="RyouToppa", read_only=False)
    if getattr(loop, "profile_name", None) != "tomoe1":
        raise RuntimeError("unexpected profile %s" % getattr(loop, "profile_name", None))
    img = loop.screenshot()
    serial = getattr(getattr(loop, "device", None), "serial", None)
    if str(serial) != SERIAL:
        raise RuntimeError("refusing non-tomoe1 serial %s" % serial)
    log_fn("device serial=%s" % serial)
    result = official_login(loop, out_dir, log_fn, max_seconds=max_seconds)
    result["serial"] = serial
    result["ts"] = _now()
    (out_dir / "boot_status.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
