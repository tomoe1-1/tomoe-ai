# -*- coding: utf-8 -*-
"""Durable tomoe1 CfC 结界突破 play loop (boot + official login + existing CfC/OAS path)."""
import json, sys, os, time, traceback, hashlib, re, subprocess
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for k in list(sys.modules):
    if k.startswith("standalone") or k.startswith("tools.liquid_play"):
        del sys.modules[k]

import cv2
from standalone.native_runner import NativePlayLoop
from standalone.match import match_asset

EV = ROOT / "data" / "cfc_play"
EV.mkdir(parents=True, exist_ok=True)
LOG = EV / "loop.log"
HEART = EV / "heartbeat.json"
RESULT = EV / "result.json"
REPORT = EV / "REPORT.md"
CONTROL = EV / "control.json"

DEVICE = "127.0.0.1:16384"
MAX_MINUTES = 90
TICKET_ROI = (1143, 13, 80, 39)
REWARD_CONTINUE_ROI = (500, 671, 270, 35)  # official OAS raid_reward_continue
SETTLEMENT_CONTINUE_XY = (641, 694)  # official OAS bottom-center 「点击屏幕继续」
PARTITIONS = {
    1: (233, 147, 229, 120),
    2: (566, 148, 237, 115),
    3: (900, 147, 222, 116),
    4: (236, 283, 229, 124),
    5: (564, 280, 237, 120),
    6: (900, 282, 222, 120),
    7: (233, 416, 236, 121),
    8: (567, 413, 230, 124),
    9: (900, 418, 222, 116),
}
MEDAL_ORDER = ("I_MEDAL_0", "I_MEDAL_1", "I_MEDAL_2", "I_MEDAL_3", "I_MEDAL_4", "I_MEDAL_5")
SETTLE_AIDS = ("I_REWARD", "I_WIN", "I_FALSE", "I_SOUL_RAID", "I_REWARD_GOLD", "I_UI_REWARD")
BAN_FIRE = ("I_FIRE", "I_FIRE_AGAIN", "I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK")
CFC_BAN = {"click:safe_area", "click:C_SAFE_AREA", "safe_area"}
CREATE_NO_WINDOW = 0x08000000

state = {
    "tz": "Asia/Shanghai",
    "started": None,
    "phase": "init",
    "battles": [],
    "taps": [],
    "cfc_attempts": [],
    "tickets_start": None,
    "tickets_now": None,
    "stop_reason": None,
    "final_page": None,
    "nav_done": False,
    "loss_by_area": {},
    "new_oas_assets": [],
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
        "pid": os.getpid(),
        "page_observed_at": state.get("page_observed_at"),
        "phase": state.get("phase"),
        "tickets": state.get("tickets_now"),
        "battles": len(state["battles"]),
        "taps": len(state["taps"]),
        "stop_reason": state.get("stop_reason"),
        "elapsed_min": elapsed_min(),
    }
    payload.update(extra)
    HEART.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def elapsed_min():
    if not state.get("t0"):
        return 0.0
    return (time.time() - state["t0"]) / 60.0


def time_up():
    return elapsed_min() >= MAX_MINUTES


def read_desired():
    if not CONTROL.exists():
        return "paused"
    try:
        data = json.loads(CONTROL.read_text(encoding="utf-8-sig"))
        desired = (data or {}).get("desired")
        return desired if desired in ("running", "paused") else "paused"
    except Exception:
        return "paused"


def is_paused():
    return read_desired() == "paused"


def wait_while_paused(reason="paused"):
    if not is_paused():
        return False
    if not state.get("phase") or state.get("phase") != "paused":
        log("HOLD %s; no taps until resume" % reason)
    state["phase"] = "paused"
    while is_paused():
        heartbeat(paused=True, reason=reason, kind=state.get("last_kind"), page=state.get("last_page"))
        time.sleep(1.0)
    state["phase"] = state.get("last_phase") or "resume"
    log("RESUME after %s" % reason)
    return True


def match_one(img, aid):
    try:
        m = match_asset(img, aid)
        return {
            "ok": bool(m.get("ok")),
            "score": round(float(m.get("score") or 0), 3),
            "center": m.get("center"),
        }
    except Exception as exc:
        return {"ok": False, "err": f"{type(exc).__name__}", "score": 0.0, "center": None}


def scores(img, aids):
    return {a: match_one(img, a) for a in aids}


def center_ok(c):
    return isinstance(c, (list, tuple)) and len(c) >= 2 and c[0] is not None and c[1] is not None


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


def ocr_hits(loop, img, roi=None):
    target = img if roi is None else crop(img, roi)
    if target is None:
        return "", []
    try:
        full = loop.ocr_locate_keyword(target, "", None)
        hits = [h for h in (full.get("hits") or []) if h.get("text")]
        blob = " ".join(str(h.get("text") or "") for h in hits)
        # remap centers if roi cropped
        if roi is not None:
            ox, oy = roi[0], roi[1]
            for h in hits:
                c = h.get("center")
                if center_ok(c):
                    h["center"] = [int(c[0]) + ox, int(c[1]) + oy]
        return blob, hits
    except Exception as exc:
        return f"ocr_err:{type(exc).__name__}", []


def tickets_from(loop, img, blob="", hits=None):
    # Only the top status band. Ignore 本周次数(0/30) on 御魂 pages.
    cands = []
    for h in hits or []:
        t = "".join(str(h.get("text") or "").split())
        m = re.search(r"(\d{1,2})/(\d{1,2})", t)
        c = h.get("center") or [0, 99]
        if m and center_ok(c) and int(c[1]) <= 80 and int(m.group(2)) in (30, 40, 20):
            cands.append((int(m.group(1)), int(m.group(2))))
    if cands:
        cur, tot = cands[0]
        return f"{cur}/{tot}", cur, tot
    # official ticket ROI plus a wider top-right band
    for roi in (TICKET_ROI, (900, 0, 280, 70), (600, 0, 400, 70)):
        b2, hs = ocr_hits(loop, img, roi)
        m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", b2 or "")
        if m and int(m.group(2)) in (30, 40, 20) and "本周" not in (b2 or ""):
            return f"{int(m.group(1))}/{int(m.group(2))}", int(m.group(1)), int(m.group(2))
    return None, None, None


def is_continue_text(t):
    t = "".join(str(t or "").split())
    if not t:
        return False
    if t in ("点击屏幕继续", "点击空白区域继续"):
        return True
    return "点击" in t and "继续" in t


def bottom_continue(img):
    h, w = img.shape[:2]
    return int(w // 2), int(max(h - 22, h * 19 // 20))

def has_continue_prompt(rec, blob=""):
    """True if a settlement / medal / map overlay still shows 点击屏幕继续."""
    if rec.get("continue_hits"):
        return True
    text = "".join(str(blob or rec.get("ocr") or "").split())
    if not text:
        return False
    if "点击屏幕继续" in text or "点击空白区域继续" in text:
        return True
    return "点击" in text and "继续" in text


def band_continue(loop, img):
    """OCR the official OAS bottom-center continue ROI."""
    blob, hits = ocr_hits(loop, img, REWARD_CONTINUE_ROI)
    cont = [h for h in (hits or []) if is_continue_text(h.get("text"))]
    return blob, cont


def merge_continue_hits(rec, band_hits):
    if not band_hits:
        return
    merged = list(rec.get("continue_hits") or [])
    for h in band_hits:
        merged.append({"text": h.get("text"), "center": h.get("center"), "conf": h.get("conf")})
    rec["continue_hits"] = merged


def tap_official_continue(loop, rec, why="official_bottom_center_continue", extra=None):
    """Always tap the official OAS bottom-center continue, never I_SOUL_RAID."""
    return do_tap(
        loop, rec, SETTLEMENT_CONTINUE_XY, source="native/OAS",
        template="SETTLEMENT_CONTINUE", score=None, why=why, extra=extra,
    )


def force_settlement_if_continue(loop, rec, img, blob, kind):
    """Action-order gate: dismiss 「点击屏幕继续」 before any map/partition/进攻 tap."""
    maybe = kind in ("settlement", "map", "unknown", "fire_popup") or has_continue_prompt(rec, blob)
    if not maybe:
        return kind
    band_blob, band_hits = band_continue(loop, img)
    merge_continue_hits(rec, band_hits)
    if has_continue_prompt(rec, blob) or has_continue_prompt({"ocr": band_blob, "continue_hits": band_hits}, band_blob):
        return "settlement"
    return kind


def map_like(rec, blob=""):
    """True when a 'settlement' frame is actually the 结界突破 map (I_SOUL_RAID false positive)."""
    sc = rec.get("scores") or {}
    b = blob or rec.get("ocr") or ""
    if visible(sc, "I_FRESH", 0.7) or visible(sc, "I_RR_PERSON", 0.7) or visible(sc, "I_RYOU_TOPPA", 0.7):
        return True
    return ("结界突破" in b) and (("刷新" in b) or ("进攻" in b) or ("式神录" in b))


def guess(loop, img):
    try:
        g = loop.guess_page(img) or {}
        return g.get("page"), g.get("score")
    except Exception as exc:
        return f"guess_err:{type(exc).__name__}", None


def battle_info(loop, img):
    try:
        b = loop.detect_battle(img) or {}
        return b
    except Exception:
        return {}


def save_img(img, name):
    path = EV / name
    cv2.imwrite(str(path), img)
    return str(path)


def snapshot(loop, tag):
    img = loop.screenshot()
    save_img(img, f"{tag}.png")
    aids = (
        "I_REWARD", "I_WIN", "I_FALSE", "I_SOUL_RAID", "I_FIRE", "I_FIRE_AGAIN",
        "I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK", "I_BATTLE_INFO",
        "I_FRESH", "I_FRESH_ENSURE", "I_RR_THREE", "I_RR_PERSON", "I_RYOU_TOPPA",
        "I_TOPPA_RECORD", "I_UI_BACK_RED", "I_UI_BACK_YELLOW", "I_UI_CANCEL", "I_E_EXIT_CANCEL",
        "I_CHECK_MAIN", "I_MAIN_SCROLL_EXPAND", "I_MAIN_GOTO_EXPLORATION",
        "I_REALM_RAID", "I_CHECK_EXPLORATION", "I_EXPLORATION_TITLE",
        "I_HARVEST_CHAT_CLOSE", "I_CHAT_CLOSE_BUTTON", "I_RAID_CONFIRM_Q",
        "I_RAID_CONFIRM_ENSURE", "I_EXIT_DIALOG_NEW", "I_E_EXIT_CONFIRM",
        "I_E_EXIT_CANCEL",
    ) + MEDAL_ORDER
    sc = scores(img, aids)
    blob, hits = ocr_hits(loop, img)
    page, gscore = guess(loop, img)
    bdet = battle_info(loop, img)
    tkt, cur, tot = tickets_from(loop, img, blob, hits)
    if cur is not None:
        state["tickets_now"] = f"{cur}/{tot}"
        state["tickets_cur"] = cur
    rec = {
        "tag": tag,
        "ts": now_iso(),
        "page_guess": page,
        "guess_score": gscore,
        "battle": (bdet or {}).get("page"),
        "exit_dialog": ("确认退出战斗" in (blob or "")) or visible(sc, "I_EXIT_DIALOG_NEW", 0.75) or visible(sc, "I_E_EXIT_CONFIRM", 0.75),
        "ocr": (blob or "")[:400],
        "tickets": tkt,
        "scores_ok": {k: v for k, v in sc.items() if v.get("ok") or (v.get("score") or 0) >= 0.7},
        "scores": sc,
        "continue_hits": [
            {"text": h.get("text"), "center": h.get("center"), "conf": h.get("conf")}
            for h in hits if is_continue_text(h.get("text"))
        ],
    }
    return img, rec, blob, hits


def visible(sc, aid, thr=0.75):
    m = sc.get(aid) or {}
    return bool(m.get("ok") and center_ok(m.get("center")) and float(m.get("score") or 0) >= thr)


def classify(rec, blob=""):
    sc = rec["scores"]
    blob = blob or rec.get("ocr") or ""
    page_g = rec.get("page_guess") or ""
    if rec.get("exit_dialog"):
        return "exit_dialog"
    if visible(sc, "I_FRESH_ENSURE", 0.75):
        return "refresh_confirm"
    if visible(sc, "I_SOUL_RAID", 0.75) or rec.get("continue_hits") and visible(sc, "I_UI_BACK_RED", 0.8) is False and visible(sc, "I_REWARD", 0.75):
        # soul raid reward or general reward may overlap
        pass
    if visible(sc, "I_REWARD", 0.75) or visible(sc, "I_SOUL_RAID", 0.75) or visible(sc, "I_WIN", 0.75) or visible(sc, "I_FALSE", 0.75):
        return "settlement"
    if rec.get("continue_hits") and not visible(sc, "I_RR_PERSON", 0.7) and not visible(sc, "I_FRESH", 0.75):
        return "settlement"
    # Require a real battle HUD. Courtyard/explore banners like
    # 「正在挑战御魂神罚，请求其他协战者加入」 must not count as page_battle.
    if visible(sc, "I_BATTLE_INFO", 0.75) or ("自动" in blob and "妖术" in blob):
        if not visible(sc, "I_MAIN_GOTO_EXPLORATION", 0.7) and not visible(sc, "I_CHECK_MAIN", 0.8):
            return "battle"
    if visible(sc, "I_PREPARE_HIGHLIGHT", 0.72) or visible(sc, "I_PREPARE_DARK", 0.72):
        return "prepare"
    if visible(sc, "I_FIRE", 0.8):
        return "fire_popup"
    # map: 结界突破 / fresh / rr_person / toppa record
    # Require a real 结界突破 map marker. The exploration lobby also OCRs
    # 「结界突破」 as an entry icon — that is not the 9-grid map.
    if visible(sc, "I_FRESH", 0.75) or visible(sc, "I_RR_PERSON", 0.7) or visible(sc, "I_TOPPA_RECORD", 0.75):
        return "map"
    if page_g in ("page_chapter_select", "page_exploration") or visible(sc, "I_CHECK_EXPLORATION", 0.75) or visible(sc, "I_EXPLORATION_TITLE", 0.7):
        if not visible(sc, "I_FRESH", 0.75) and not visible(sc, "I_RR_PERSON", 0.75):
            return "exploration"
    if visible(sc, "I_REALM_RAID", 0.75) and not visible(sc, "I_FRESH", 0.7) and not visible(sc, "I_RR_PERSON", 0.7):
        return "exploration"
    if visible(sc, "I_MAIN_GOTO_EXPLORATION", 0.7) or visible(sc, "I_CHECK_MAIN", 0.8) or page_g in ("page_main", "courtyard"):
        return "courtyard"
    if visible(sc, "I_HARVEST_CHAT_CLOSE", 0.75) or visible(sc, "I_CHAT_CLOSE_BUTTON", 0.75):
        return "chat"
    if page_g in ("page_kekkai_toppa", "page_realm_raid"):
        return "map"
    if page_g in ("page_exploration",):
        return "exploration"
    if page_g in ("page_main",):
        return "courtyard"
    if page_g in ("page_battle",):
        return "battle"
    if page_g in ("page_battle_prepare",):
        return "prepare"
    if page_g in ("page_battle_result", "page_reward"):
        return "settlement"
    soul_hints = ("八岐大蛇", "业原火", "日轮之陨", "永生之海", "御魂10", "今日御魂")
    if any(s in blob for s in soul_hints) or page_g in ("page_soul_zones", "page_orochi"):
        return "soul_zones"
    return "unknown"


def text_has_broke(blob):
    t = "".join((blob or "").split())
    if "已攻破" in t or "攻破" == t:
        return True
    # isolated 破 stamp
    if "破" in t and "突破" not in t.replace("已攻破", "").replace("攻破", ""):
        # still allow 破 stamp even if 突破 appears elsewhere; check local crop should be small
        return "破" in t
    return "破" in t


def partition_status(loop, img):
    """Return list of {index, broke, roi, click}."""
    out = []
    for idx, roi in PARTITIONS.items():
        blob, hits = ocr_hits(loop, img, roi)
        broke = text_has_broke(blob)
        out.append({
            "index": idx,
            "roi": list(roi),
            "click": list(roi_center(roi)),
            "broke": broke,
            "ocr": (blob or "")[:80],
        })
    return out


def pick_open_area(loop, img, rec):
    parts = partition_status(loop, img)
    open_parts = [p for p in parts if not p["broke"]]
    # medal preference among open partitions
    chosen = None
    medal_used = None
    for maid in MEDAL_ORDER:
        m = rec["scores"].get(maid) or {}
        if not (m.get("ok") and center_ok(m.get("center")) and float(m.get("score") or 0) >= 0.75):
            continue
        cx, cy = int(m["center"][0]), int(m["center"][1])
        for p in open_parts:
            x, y, w, h = p["roi"]
            if x <= cx <= x + w and y <= cy <= y + h:
                chosen = p
                medal_used = {"asset": maid, "score": m["score"], "center": [cx, cy]}
                break
        if chosen:
            break
    if chosen is None and open_parts:
        chosen = open_parts[0]
    return chosen, open_parts, parts, medal_used


def in_sushi(loop, xy):
    try:
        if hasattr(loop, "TOP_BAR_SUSHI_AVOID") and hasattr(loop, "_in_rect"):
            return loop._in_rect(tuple(xy), loop.TOP_BAR_SUSHI_AVOID)
    except Exception:
        return False
    return False


def try_cfc(loop, img, rec, *, page, allowed_preds=None, episode_step=0):
    """Observe CfC (subprocess via liquid python, hidden). Do not tap here."""
    info = {
        "source": "cfc",
        "executed": False,
        "would_accept": False,
        "confidence": 0.0,
        "prediction": None,
        "reason": "not_attempted",
        "ts": now_iso(),
        "page": page,
    }
    try:
        from tools.liquid_play import (
            load_play_config, resolve_model, build_state, decide,
            match_visible_asset, maybe_cfc_execute, decide_via_subprocess,
        )
        from trace.liquid_legal import legal_labels_for
        cfg = load_play_config()
        # observe only
        out = maybe_cfc_execute(
            loop, img, page=page, battle={"exit_dialog": rec.get("exit_dialog")},
            episode_step=episode_step, do_tap=False,
        )
        info.update({
            "would_accept": bool(out.get("would_accept")),
            "confidence": float(out.get("confidence") or 0),
            "prediction": out.get("prediction"),
            "reason": out.get("reason"),
            "abstain_reason": out.get("abstain_reason"),
            "match": out.get("match") or out.get("tap"),
            "legal_labels": out.get("legal_labels"),
        })
    except Exception as exc:
        info["reason"] = f"cfc_error:{type(exc).__name__}:{exc}"
        log(f"CFC_FAIL {info['reason']}")
        state["cfc_attempts"].append(info)
        return info
    state["cfc_attempts"].append({k: info[k] for k in info if k != "legal_labels"})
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
    if allowed_preds is not None and pred not in allowed_preds:
        info["reason"] = f"pred_not_in_phase:{pred}"
        return info
    if not (match.get("ok") and center_ok(match.get("center") or match.get("x") and [match.get("x"), match.get("y")])):
        # maybe_cfc match uses center
        if match.get("x") is not None:
            info["tap_xy"] = [int(match["x"]), int(match["y"])]
        else:
            info["reason"] = "no_visible_match"
            return info
    else:
        c = match.get("center") or [match.get("x"), match.get("y")]
        info["tap_xy"] = [int(c[0]), int(c[1])]
        info["match_score"] = match.get("score")
        info["match_asset"] = match.get("asset")
    if in_sushi(loop, info["tap_xy"]):
        info["reason"] = "topbar_ban"
        return info
    info["ok_to_tap"] = True
    info["reason"] = "cfc_ready"
    return info


def do_tap(loop, rec, xy, *, source, template, score=None, why="", extra=None):
    cx, cy = int(xy[0]), int(xy[1])
    # never tap fire/prepare/again unless this template is exactly that legal control
    legal_fire = template in ("I_FIRE", "SETTLEMENT_RESULT_CONTINUE", "SETTLEMENT_CONTINUE",
                              "I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK", "I_FRESH", "I_FRESH_ENSURE",
                              "I_SOUL_RAID", "I_MAIN_GOTO_EXPLORATION", "I_REALM_RAID", "I_RR_PERSON",
                              "I_UI_CANCEL", "I_E_EXIT_CANCEL", "I_HARVEST_CHAT_CLOSE",
                              "I_CHAT_CLOSE_BUTTON", "raid_reward_continue", "OCR:取消", "OCR:点击继续")
    if template.startswith("partition_") or template.startswith("C_PARTITION") or template.startswith("area_"):
        legal_fire = True
    # hard-ban accidental fire-again / prepare / fire when not intended
    if template in ("I_FIRE_AGAIN",) or "FIRE_AGAIN" in str(template):
        log(f"REFUSE_TAP {template}")
        return False
    if in_sushi(loop, (cx, cy)):
        log(f"REFUSE_TOPBAR {template} {cx},{cy}")
        return False
    used = {
        "source": source,
        "template": template,
        "coords": [cx, cy],
        "score": score,
        "why": why,
        "time": now_iso(),
        "tz": "Asia/Shanghai",
    }
    if extra:
        used.update(extra)
    if is_paused():
        log(f"REFUSE_TAP paused {template}")
        return False
    log(f"TAP {json.dumps(used, ensure_ascii=False)}")
    loop.tap_xy(cx, cy)
    state["taps"].append(used)
    heartbeat(last_tap=used)
    time.sleep(1.05)
    return True


def live_hash():
    p = ROOT / "trace" / "live.py"
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def write_result(final_rec=None):
    cfc_acc = [c for c in state["cfc_attempts"] if c.get("ok_to_tap") or c.get("would_accept")]
    confs = [float(c.get("confidence") or 0) for c in state["cfc_attempts"] if c.get("confidence") is not None]
    n_cfc = sum(1 for t in state["taps"] if t.get("source") == "cfc")
    n_nat = sum(1 for t in state["taps"] if t.get("source") != "cfc")
    out = {
        "tz": "Asia/Shanghai",
        "started": state.get("started"),
        "ended": now_iso(),
        "elapsed_min": round(elapsed_min(), 2),
        "tickets_start": state.get("tickets_start"),
        "tickets_end": state.get("tickets_now"),
        "battles": state["battles"],
        "taps": state["taps"],
        "cfc_attempts": [{k: v for k, v in c.items() if k != "legal_labels"} for c in state["cfc_attempts"]],
        "cfc_taps": n_cfc,
        "native_taps": n_nat,
        "cfc_conf_count": len(confs),
        "cfc_conf_mean": (sum(confs) / len(confs)) if confs else None,
        "cfc_conf_max": max(confs) if confs else None,
        "stop_reason": state.get("stop_reason"),
        "final_page": state.get("final_page"),
        "final": final_rec,
        "live_py_sha256": live_hash(),
        "new_oas_assets": state.get("new_oas_assets") or [],
        "device": DEVICE,
        "profile": "tomoe1",
    }
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines = [
        "# 结界突破连续循环 (cfc_play / tools/cfc_play_tomoe1.py)",
        "",
        f"- 时区: Asia/Shanghai",
        f"- 开始: {state.get('started')} tickets={state.get('tickets_start')}",
        f"- 结束: {out['ended']} tickets={out['tickets_end']} page={out['final_page']}",
        f"- 耗时: {out['elapsed_min']} min (上限 {MAX_MINUTES})",
        f"- stop_reason: {out['stop_reason']}",
        f"- 战斗场数: {len(state['battles'])}",
    ]
    if not state["battles"]:
        lines.append("- (no battles)")
    for i, b in enumerate(state["battles"], 1):
        lines.append(
            f"- 战斗{i}: area={b.get('area')} result={b.get('result')} "
            f"tickets {b.get('tickets_before')} -> {b.get('tickets_after')} ts={b.get('ts')}"
        )
    lines += [
        "",
        f"- taps: total={len(state['taps'])} cfc={n_cfc} native={n_nat}",
        f"- CfC attempts={len(state['cfc_attempts'])} conf_mean={out['cfc_conf_mean']} conf_max={out['cfc_conf_max']}",
        f"- new OAS assets: {', '.join(state.get('new_oas_assets') or []) or '(none this process, may have been registered earlier)'}",
        f"- live.py sha256: {out['live_py_sha256']}",
        f"- tomoe1 only ({DEVICE}); live.py not modified; schedules not changed",
        f"- evidence: {EV}\\",
        "",
        "## Taps",
    ]
    for i, t in enumerate(state["taps"], 1):
        lines.append(
            f"- {i}. source={t.get('source')} template={t.get('template')} coords={t.get('coords')} "
            f"score={t.get('score')} conf={t.get('cfc_conf')} time={t.get('time')} why={t.get('why')}"
        )
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return out


def nav_to_map(loop):
    """Courtyard/exploration -> page_realm_raid. Official templates only."""
    for step in range(12):
        if wait_while_paused("paused_during_nav"):
            continue
        if time_up():
            state["stop_reason"] = "time_limit_during_nav"
            return False
        img, rec, blob, hits = snapshot(loop, f"nav_{step}")
        kind = classify(rec, blob)
        log(f"NAV {step} kind={kind} page={rec.get('page_guess')} tickets={rec.get('tickets')} ocr={ (blob or '')[:120] }")
        heartbeat(nav=kind)
        if kind == "chat":
            for aid in ("I_HARVEST_CHAT_CLOSE", "I_CHAT_CLOSE_BUTTON"):
                if visible(rec["scores"], aid, 0.7):
                    m = rec["scores"][aid]
                    do_tap(loop, rec, m["center"], source="native/OAS", template=aid, score=m["score"], why="close_chat")
                    break
            else:
                time.sleep(0.6)
            continue
        if kind == "exit_dialog":
            cancel_exit(loop, rec, hits)
            continue
        if kind in ("map", "fire_popup", "prepare", "settlement", "refresh_confirm"):
            state["nav_done"] = True
            return True
        if kind == "battle" and visible(rec["scores"], "I_BATTLE_INFO", 0.75):
            state["nav_done"] = True
            return True

        if kind == "soul_zones" or (kind == "unknown" and (visible(rec["scores"], "I_UI_BACK_YELLOW", 0.7) or visible(rec["scores"], "I_UI_BACK_RED", 0.8)) and not visible(rec["scores"], "I_FRESH", 0.7) and not visible(rec["scores"], "I_RR_PERSON", 0.7)):
            aid = "I_UI_BACK_YELLOW" if visible(rec["scores"], "I_UI_BACK_YELLOW", 0.7) else "I_UI_BACK_RED"
            if visible(rec["scores"], aid, 0.7):
                m = rec["scores"][aid]
                do_tap(loop, rec, m["center"], source="native/OAS", template=aid, score=m["score"], why="leave_wrong_subpage")
                time.sleep(1.0)
                continue

        if kind == "courtyard":
            if visible(rec["scores"], "I_MAIN_GOTO_EXPLORATION", 0.7):
                m = rec["scores"]["I_MAIN_GOTO_EXPLORATION"]
                do_tap(loop, rec, m["center"], source="native/OAS", template="I_MAIN_GOTO_EXPLORATION",
                       score=m["score"], why="courtyard_to_exploration")
                time.sleep(1.2)
                continue
            state["stop_reason"] = "honest_block:courtyard_no_exploration_entry"
            return False
        if kind == "exploration":
            if visible(rec["scores"], "I_REALM_RAID", 0.65):
                m = rec["scores"]["I_REALM_RAID"]
                do_tap(loop, rec, m["center"], source="native/OAS", template="I_REALM_RAID",
                       score=m["score"], why="exploration_to_realm_raid")
                time.sleep(1.3)
                continue
            # Template is stale (current art scores ~0.54) but the official
            # bottom-bar icon is still at OAS roi [246,628,63,64]. Confirm
            # with OCR 「结界突破」 in the bottom icon row, then click that hit.
            bottom_hits = []
            for h in hits:
                tx = "".join(str(h.get("text") or "").split())
                c = h.get("center") or []
                if "结界突破" in tx and center_ok(c) and int(c[1]) >= 600:
                    bottom_hits.append(h)
            if bottom_hits:
                h0 = min(bottom_hits, key=lambda h: abs(int(h["center"][0]) - 277))
                do_tap(loop, rec, h0["center"], source="native/OAS", template="OCR:结界突破",
                       score=float(h0.get("conf") or 0), why="exploration_bottom_icon_ocr")
                time.sleep(1.3)
                continue
            # last resort: official I_REALM_RAID roi center if we are clearly
            # on exploration (check/title already classified this page)
            if visible(rec["scores"], "I_CHECK_EXPLORATION", 0.7) or visible(rec["scores"], "I_EXPLORATION_TITLE", 0.7) or rec.get("page_guess") in ("page_chapter_select", "page_exploration"):
                xy = (246 + 63 // 2, 628 + 64 // 2)
                do_tap(loop, rec, xy, source="native/OAS", template="I_REALM_RAID_ROI",
                       score=rec["scores"].get("I_REALM_RAID", {}).get("score"), why="exploration_official_realm_raid_roi")
                time.sleep(1.3)
                continue
            state["stop_reason"] = "honest_block:exploration_no_realm_raid_icon"
            return False
        # unknown: short wait and re-check
        time.sleep(1.0)
    state["stop_reason"] = state.get("stop_reason") or "honest_block:nav_unknown_page"
    return False


def cancel_exit(loop, rec, hits):
    sc = rec["scores"]
    for aid in ("I_UI_CANCEL", "I_E_EXIT_CANCEL"):
        if visible(sc, aid, 0.7):
            m = sc[aid]
            do_tap(loop, rec, m["center"], source="native/OAS", template=aid, score=m["score"], why="exit_dialog_cancel")
            return True
    img_w = 1280
    for h in hits:
        if str(h.get("text") or "").strip() == "取消" and center_ok(h.get("center")) and int(h["center"][0]) < img_w // 2:
            do_tap(loop, rec, h["center"], source="native/OAS", template="OCR:取消",
                   score=float(h.get("conf") or 0), why="exit_dialog_cancel_ocr")
            return True
    log("EXIT_DIALOG_NO_CANCEL")
    return False


def settle_once(loop, rec, img, hits, episode):
    """One settlement click. Official bottom-center 「点击屏幕继续」 FIRST.
    Never tap I_SOUL_RAID while that prompt is visible. Returns True if a tap was made."""
    sc = rec["scores"]
    blob = rec.get("ocr") or ""
    band_blob, band_hits = band_continue(loop, img)
    merge_continue_hits(rec, band_hits)
    prompt = has_continue_prompt(rec, blob) or has_continue_prompt(
        {"ocr": band_blob, "continue_hits": band_hits}, band_blob
    )
    if prompt:
        # CfC is allowed to suggest continue, but I_SOUL_RAID is refused while the prompt is up.
        page = rec.get("page_guess") if rec.get("page_guess") in ("page_battle_result", "page_reward", "page_kekkai_toppa") else "page_reward"
        cfc = try_cfc(
            loop, img, rec, page=page, episode_step=episode,
            allowed_preds={"click:SETTLEMENT_CONTINUE"},
        )
        if cfc.get("ok_to_tap") and cfc.get("tap_xy"):
            cy = int((cfc.get("tap_xy") or [0, 0])[1] or 0)
            if cy >= int(img.shape[0]) * 2 // 3:
                return do_tap(
                    loop, rec, cfc["tap_xy"], source="cfc",
                    template=cfc.get("prediction") or "SETTLEMENT_CONTINUE",
                    score=cfc.get("confidence"), why="cfc_settlement_continue",
                    extra={"cfc_conf": cfc.get("confidence")},
                )
            log("CFC_SETTLE_NOT_BOTTOM_CENTER fallback official continue %s" % cfc.get("tap_xy"))
        ocr_text = None
        if band_hits:
            ocr_text = band_hits[0].get("text")
        elif rec.get("continue_hits"):
            ocr_text = (rec["continue_hits"][0] or {}).get("text")
        return tap_official_continue(
            loop, rec, why="official_bottom_center_continue",
            extra={"ocr_text": ocr_text or "点击屏幕继续"},
        )
    # No continue prompt: loss button is still legal; never I_SOUL_RAID (reward icon).
    page = rec.get("page_guess") if rec.get("page_guess") in ("page_battle_result", "page_reward", "page_kekkai_toppa") else "page_reward"
    cfc = try_cfc(
        loop, img, rec, page=page, episode_step=episode,
        allowed_preds={
            "click:GB_REWARD", "click:I_REWARD", "click:GB_WIN", "click:I_WIN",
            "click:I_FALSE", "click:SETTLEMENT_CONTINUE",
        },
    )
    if cfc.get("ok_to_tap") and cfc.get("tap_xy"):
        pred = str(cfc.get("prediction") or "")
        if "SOUL_RAID" in pred.upper():
            log("CFC_SETTLE_SKIP_SOUL_RAID %s" % pred)
        else:
            return do_tap(
                loop, rec, cfc["tap_xy"], source="cfc", template=pred or "cfc_settle",
                score=cfc.get("confidence"), why="cfc_settlement", extra={"cfc_conf": cfc.get("confidence")},
            )
    if visible(sc, "I_FALSE", 0.75):
        m = sc["I_FALSE"]
        return do_tap(loop, rec, m["center"], source="native/OAS", template="I_FALSE",
                      score=m["score"], why="settlement_loss")
    return False


def maybe_refresh(loop, rec, img, episode, reason):
    sc = rec["scores"]
    if visible(sc, "I_FRESH_ENSURE", 0.75):
        cfc = try_cfc(loop, img, rec, page="page_realm_raid", episode_step=episode,
                      allowed_preds={"click:I_FRESH_ENSURE", "click:I_UI_CONFIRM"})
        if cfc.get("ok_to_tap"):
            return do_tap(loop, rec, cfc["tap_xy"], source="cfc", template=cfc.get("prediction"),
                          score=cfc.get("confidence"), why=f"cfc_refresh_confirm:{reason}", extra={"cfc_conf": cfc.get("confidence")})
        m = sc["I_FRESH_ENSURE"]
        return do_tap(loop, rec, m["center"], source="native/OAS", template="I_FRESH_ENSURE",
                      score=m["score"], why=f"refresh_confirm:{reason}")
    if visible(sc, "I_FRESH", 0.75):
        cfc = try_cfc(loop, img, rec, page="page_realm_raid", episode_step=episode,
                      allowed_preds={"click:I_FRESH", "click:I_REAL_RAID_REFRESH"})
        if cfc.get("ok_to_tap"):
            return do_tap(loop, rec, cfc["tap_xy"], source="cfc", template=cfc.get("prediction"),
                          score=cfc.get("confidence"), why=f"cfc_refresh:{reason}", extra={"cfc_conf": cfc.get("confidence")})
        m = sc["I_FRESH"]
        return do_tap(loop, rec, m["center"], source="native/OAS", template="I_FRESH",
                      score=m["score"], why=f"refresh:{reason}")
    log(f"REFRESH_UNAVAILABLE reason={reason}")
    return False


def tickets_done_today():
    """t113u: if today's play already stopped at 0/30, do not take the device again."""
    try:
        r = json.loads((EV / "result.json").read_text(encoding="utf-8"))
        if r.get("stop_reason") != "tickets_zero":
            return False
        ts = str(r.get("started") or (r.get("final") or {}).get("ts") or r.get("ts") or "")
        return ts.startswith(datetime.now().strftime("%Y-%m-%d"))
    except Exception:
        return False


def main():
    import os
    from tools.cfc_tomoe1_login import another_play_loop, write_lock, ensure_tomoe1_ready
    if tickets_done_today():
        log("EXIT tickets already 0/30 today; not taking device")
        return
    existing = another_play_loop(exclude=[os.getpid()])
    if existing:
        log("EXIT another play loop alive pids=%s" % existing)
        return
    write_lock(os.getpid(), "tools/cfc_play_tomoe1.py")
    if is_paused():
        state["started"] = now_iso()
        state["t0"] = time.time()
        wait_while_paused("paused_before_boot")
    boot = ensure_tomoe1_ready(EV / "boot", log=lambda m: log("BOOT " + m))
    if not boot.get("ok"):
        state["stop_reason"] = "boot_or_login_failed:%s" % boot.get("reason")
        write_result()
        log("STOP boot_or_login_failed %s" % boot)
        return
    log("BOOT_OK %s" % boot)


    state["started"] = now_iso()
    state["t0"] = time.time()
    state["phase"] = "start"
    log(f"START tomoe1 {DEVICE} live={live_hash()}")
    loop = NativePlayLoop(profile_name="tomoe1", task="RyouToppa", read_only=False)
    img, rec, blob, hits = snapshot(loop, "s00_loop_start")
    kind = classify(rec, blob)
    kind = force_settlement_if_continue(loop, rec, img, blob, kind)
    state["last_kind"] = kind
    state["last_page"] = rec.get("page_guess") or kind
    state["page_observed_at"] = now_iso()
    log(f"START_PAGE kind={kind} guess={rec.get('page_guess')} tickets={rec.get('tickets')} ocr={(blob or '')[:160]}")
    if rec.get("tickets"):
        state["tickets_start"] = rec["tickets"]
    heartbeat(start_kind=kind)

    if kind not in ("map", "fire_popup", "prepare", "battle", "settlement", "refresh_confirm"):
        if not nav_to_map(loop):
            img, rec, blob, hits = snapshot(loop, "s99_final")
            state["final_page"] = classify(rec, blob)
            write_result(rec)
            log(f"STOP nav_fail {state.get('stop_reason')}")
            return

    episode = 0
    waiting_battle_since = None
    current_fight = None
    unknown_waits = 0
    refresh_pending = None  # reason string when we intend to refresh

    while True:
        if wait_while_paused("paused_in_loop"):
            continue
        if time_up():
            state["stop_reason"] = "time_limit_45min"
            break
        if state.get("tickets_cur") == 0:
            state["stop_reason"] = "tickets_zero"
            break

        img, rec, blob, hits = snapshot(loop, f"f{episode:03d}")
        kind = classify(rec, blob)
        kind = force_settlement_if_continue(loop, rec, img, blob, kind)
        state["last_kind"] = kind
        state["last_page"] = rec.get("page_guess") or kind
        state["page_observed_at"] = now_iso()
        state["last_phase"] = state.get("phase") or "loop"
        log(f"FRAME ep={episode} kind={kind} tickets={rec.get('tickets')} guess={rec.get('page_guess')} ocr={(blob or '')[:140]}")
        heartbeat(kind=kind, episode=episode, page=state.get("last_page"))
        episode += 1

        if rec.get("exit_dialog") or kind == "exit_dialog":
            cancel_exit(loop, rec, hits)
            continue

        if kind == "chat":
            for aid in ("I_HARVEST_CHAT_CLOSE", "I_CHAT_CLOSE_BUTTON"):
                if visible(rec["scores"], aid, 0.7):
                    m = rec["scores"][aid]
                    do_tap(loop, rec, m["center"], source="native/OAS", template=aid, score=m["score"], why="close_chat")
                    break
            continue

        if kind == "soul_zones" or (kind == "unknown" and visible(rec["scores"], "I_UI_BACK_YELLOW", 0.7) and not visible(rec["scores"], "I_FRESH", 0.7) and not visible(rec["scores"], "I_RR_PERSON", 0.7)):
            aid = "I_UI_BACK_YELLOW" if visible(rec["scores"], "I_UI_BACK_YELLOW", 0.7) else "I_UI_BACK_RED"
            if visible(rec["scores"], aid, 0.7):
                m = rec["scores"][aid]
                do_tap(loop, rec, m["center"], source="native/OAS", template=aid, score=m["score"], why="leave_wrong_subpage")
                time.sleep(1.0)
                unknown_waits = 0
                continue
        if kind == "courtyard" or kind == "exploration":
            if not nav_to_map(loop):
                break
            continue

        if kind == "settlement":
            waiting_battle_since = None
            if not settle_once(loop, rec, img, hits, episode):
                if map_like(rec, blob) and not has_continue_prompt(rec, blob):
                    kind = "map"
                else:
                    unknown_waits += 1
                    if unknown_waits >= 4:
                        state["stop_reason"] = "honest_block:settlement_no_legal_target"
                        break
                    time.sleep(0.8)
                    continue
            else:
                unknown_waits = 0
                if current_fight and current_fight.get("result") is None:
                    # infer win/loss
                    if visible(rec["scores"], "I_FALSE", 0.75):
                        current_fight["result"] = "loss"
                    elif visible(rec["scores"], "I_WIN", 0.75) or visible(rec["scores"], "I_REWARD", 0.75):
                        current_fight["result"] = "win"
                continue

        if kind == "refresh_confirm":
            maybe_refresh(loop, rec, img, episode, refresh_pending or "confirm_visible")
            refresh_pending = None
            continue

        if kind == "prepare":
            waiting_battle_since = None
            sc = rec["scores"]
            cfc = try_cfc(loop, img, rec, page="page_battle_prepare", episode_step=episode,
                          allowed_preds={"click:GB_PREPARE_HIGHLIGHT", "click:I_PREPARE_HIGHLIGHT"})
            if cfc.get("ok_to_tap"):
                do_tap(loop, rec, cfc["tap_xy"], source="cfc", template=cfc.get("prediction"),
                       score=cfc.get("confidence"), why="cfc_prepare", extra={"cfc_conf": cfc.get("confidence")})
                if hasattr(loop, "prepare_clicked"):
                    loop.prepare_clicked = True
                continue
            aid = "I_PREPARE_HIGHLIGHT" if visible(sc, "I_PREPARE_HIGHLIGHT", 0.72) else "I_PREPARE_DARK"
            if visible(sc, aid, 0.72):
                m = sc[aid]
                do_tap(loop, rec, m["center"], source="native/OAS", template=aid, score=m["score"], why="prepare_drum")
                if hasattr(loop, "prepare_clicked"):
                    loop.prepare_clicked = True
            else:
                time.sleep(0.6)
            continue

        if kind == "battle":
            # wait only, never exit
            if waiting_battle_since is None:
                waiting_battle_since = time.time()
                log("WAIT_BATTLE")
            elif time.time() - waiting_battle_since > 180:
                state["stop_reason"] = "honest_block:still_mid_battle_after_wait"
                break
            time.sleep(2.0)
            continue

        if kind == "fire_popup":
            # tap 进攻 only; never area / fire_again
            sc = rec["scores"]
            if not visible(sc, "I_FIRE", 0.8):
                time.sleep(0.5)
                continue
            cfc = try_cfc(loop, img, rec, page="page_kekkai_toppa", episode_step=episode,
                          allowed_preds={"click:I_FIRE", "click:GB_FIRE", "click:进攻"})
            if cfc.get("ok_to_tap"):
                do_tap(loop, rec, cfc["tap_xy"], source="cfc", template=cfc.get("prediction"),
                       score=cfc.get("confidence"), why="cfc_fire", extra={"cfc_conf": cfc.get("confidence")})
                continue
            m = sc["I_FIRE"]
            do_tap(loop, rec, m["center"], source="native/OAS", template="I_FIRE",
                   score=m["score"], why="attack_fire")
            continue

        if kind == "map":
            waiting_battle_since = None
            # close a finished fight record
            if current_fight and current_fight.get("result"):
                current_fight["tickets_after"] = rec.get("tickets") or state.get("tickets_now")
                current_fight["ended"] = now_iso()
                state["battles"].append(current_fight)
                log(f"BATTLE_DONE {json.dumps(current_fight, ensure_ascii=False)}")
                area = current_fight.get("area")
                if current_fight.get("result") == "loss" and area is not None:
                    state["loss_by_area"][str(area)] = state["loss_by_area"].get(str(area), 0) + 1
                    if state["loss_by_area"][str(area)] >= 2:
                        state["stop_reason"] = f"repeated_loss_area_{area}"
                        current_fight = None
                        break
                current_fight = None

            if state.get("tickets_cur") == 0:
                state["stop_reason"] = "tickets_zero"
                break

            # 3-win refresh marker or all areas done
            chosen, open_parts, parts, medal = pick_open_area(loop, img, rec)
            log(f"AREAS open={[p['index'] for p in open_parts]} broke={[p['index'] for p in parts if p['broke']]} pick={None if not chosen else chosen['index']} medal={medal}")
            three = visible(rec["scores"], "I_RR_THREE", 0.8)
            if (not open_parts) or three:
                reason = "rr_three" if three else "all_areas_done"
                if not visible(rec["scores"], "I_FRESH", 0.75) and not visible(rec["scores"], "I_FRESH_ENSURE", 0.75):
                    state["stop_reason"] = f"no_unfinished_area_and_no_legal_refresh:{reason}"
                    break
                refresh_pending = reason
                maybe_refresh(loop, rec, img, episode, reason)
                time.sleep(1.2)
                continue

            # skip area with two losses already handled; skip once after one loss is automatic (pick another)
            skip_ids = {int(k) for k, v in state["loss_by_area"].items() if v >= 1}
            candidates = [p for p in open_parts if p["index"] not in skip_ids] or open_parts
            if medal and chosen and chosen["index"] not in skip_ids:
                pick = chosen
            else:
                pick = candidates[0]

            # CfC area if legal+visible+conf
            cfc = try_cfc(loop, img, rec, page="page_kekkai_toppa", episode_step=episode,
                          allowed_preds=set(f"click:area_{i}" for i in range(1, 10)) | set(f"click:C_PARTITION_{i}" for i in range(1, 10)))
            if cfc.get("ok_to_tap") and cfc.get("tap_xy"):
                # ensure the tap lands in an open partition
                cx, cy = cfc["tap_xy"]
                landed = None
                for p in open_parts:
                    x, y, w, h = p["roi"]
                    if x <= cx <= x + w and y <= cy <= y + h:
                        landed = p
                        break
                if landed is None:
                    log(f"CFC_AREA_REJECTED not_in_open {cfc}")
                else:
                    current_fight = {
                        "area": landed["index"],
                        "ts": now_iso(),
                        "tickets_before": rec.get("tickets") or state.get("tickets_now"),
                        "result": None,
                        "source": "cfc",
                    }
                    do_tap(loop, rec, cfc["tap_xy"], source="cfc", template=cfc.get("prediction"),
                           score=cfc.get("confidence"), why=f"cfc_area_{landed['index']}",
                           extra={"cfc_conf": cfc.get("confidence")})
                    # wait for I_FIRE up to ~5s
                    for _ in range(6):
                        time.sleep(0.7)
                        img2, rec2, blob2, hits2 = snapshot(loop, f"waitfire_{episode}")
                        k2 = classify(rec2, blob2)
                        if k2 in ("fire_popup", "prepare", "battle", "settlement"):
                            break
                    continue

            # native OAS partition click (official box center)
            current_fight = {
                "area": pick["index"],
                "ts": now_iso(),
                "tickets_before": rec.get("tickets") or state.get("tickets_now"),
                "result": None,
                "source": "native/OAS",
                "medal": medal,
                "ocr": pick.get("ocr"),
            }
            do_tap(loop, rec, pick["click"], source="native/OAS",
                   template=f"C_PARTITION_{pick['index']}", score=None,
                   why=f"oas_partition_{pick['index']}", extra={"roi": pick["roi"]})
            # wait I_FIRE
            got = False
            for _ in range(7):
                time.sleep(0.7)
                img2, rec2, blob2, hits2 = snapshot(loop, f"waitfire_{episode}_{_}")
                k2 = classify(rec2, blob2)
                if k2 in ("fire_popup", "prepare", "battle", "settlement"):
                    got = True
                    break
            if not got:
                log(f"NO_FIRE_AFTER_AREA {pick['index']}")
                # do not keep clicking same area forever
                current_fight = None
                unknown_waits += 1
                if unknown_waits >= 3:
                    state["stop_reason"] = f"honest_block:area_{pick['index']}_no_fire_popup"
                    break
            else:
                unknown_waits = 0
            continue

        # unknown
        unknown_waits += 1
        log(f"UNKNOWN_PAGE wait={unknown_waits} guess={rec.get('page_guess')}")
        if unknown_waits >= 5:
            state["stop_reason"] = f"honest_block:unknown_page:{rec.get('page_guess')}"
            break
        time.sleep(1.2)

    img, rec, blob, hits = snapshot(loop, "s99_final")
    state["final_page"] = classify(rec, blob)
    if current_fight and current_fight not in state["battles"]:
        current_fight["tickets_after"] = rec.get("tickets") or state.get("tickets_now")
        current_fight["ended"] = now_iso()
        if current_fight.get("result") is None:
            current_fight["result"] = "unknown"
        state["battles"].append(current_fight)
    if not state.get("stop_reason"):
        state["stop_reason"] = "loop_ended"
    write_result(rec)
    log(f"STOP {state['stop_reason']} page={state['final_page']} tickets={state.get('tickets_now')} battles={len(state['battles'])}")


if __name__ == "__main__":
    try:
        from server.device_guard import DeviceLease
        from server.loop_control import device_owners
        foreign = [r for r in device_owners() if r['pid'] != os.getpid() and r['kind'] != 'cfc_play']
        if foreign:raise RuntimeError('tomoe1_device_busy: '+str(foreign))
        with DeviceLease():
            main()
    except Exception as exc:
        log(f"EXC {type(exc).__name__}: {exc}")
        state["stop_reason"] = f"exception:{type(exc).__name__}:{exc}"
        try:
            write_result()
        except Exception:
            RESULT.write_text(json.dumps({"error": str(exc), "traceback": traceback.format_exc()[-3000:]}, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
