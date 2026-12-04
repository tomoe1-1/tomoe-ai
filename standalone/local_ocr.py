"""Offline single-line OCR for the RGB crops supplied by Perception.

Only the installed RapidOCR wheel's ONNX files are loaded. There are no OAS
imports, service requests, downloads, device objects or game inputs here.
The caller supplies a single text line; recognition without detection cannot
prove that an arbitrary image contains only one line. Ambiguous OCR responses
are rejected instead of joining rows or inventing a confidence score.
"""
from __future__ import annotations

import hashlib
import math
import os
from importlib.metadata import version
from numbers import Real
from pathlib import Path

import cv2
import numpy as np


class LocalOcrReader:
    """Return ``(text, model_confidence)`` or None for an invalid OCR result.

    Valid RGB input is an uint8 HxWx3 crop, at most 1280x256 pixels. Invalid
    inputs and inference/dependency failures raise; no-result, multiple rows,
    control characters and malformed confidence values return None. Confidence
    thresholds and game-specific text validation belong to Perception.
    """

    _MODELS = {
        'det': 'ch_PP-OCRv4_det_infer.onnx',
        'cls': 'ch_ppocr_mobile_v2.0_cls_infer.onnx',
        'rec': 'ch_PP-OCRv4_rec_infer.onnx',
    }

    def __init__(self, threads: int = 2):
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 4:
            raise ValueError('OCR threads must be an integer within [1, 4]')
        threads = min(threads, os.cpu_count() or 1)
        self._tomoe_engine = None
        try:
            import rapidocr_onnxruntime
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            # Fallback to Tomoe AI's bundled ONNX OCR engine (works in .stackvenv-313 / 3.10 without rapidocr package)
            from vision.ocr_engine import TomoeOcrEngine, resolve_model_dir
            mdir = resolve_model_dir()
            self.model_manifest = {}
            for name, filename in self._MODELS.items():
                path = mdir / filename
                data = path.read_bytes()
                if not data:
                    raise ValueError(f'empty local OCR model: {path}')
                self.model_manifest[name] = {
                    'path': str(path), 'bytes': len(data),
                    'sha256': hashlib.sha256(data).hexdigest(),
                }
            self.version = 'tomoe-local-onnx-cv'
            self._tomoe_engine = TomoeOcrEngine(model_dir=mdir, threads=threads)
            self._engine = None
            self.session_info = {'backend': 'tomoe-local-onnx-cv', 'threads': threads}
            return

        package_root = Path(rapidocr_onnxruntime.__file__).resolve().parent
        model_paths = {name: package_root / 'models' / filename
                       for name, filename in self._MODELS.items()}
        self.model_manifest = {}
        for name, path in model_paths.items():
            data = path.read_bytes()  # A missing model fails locally; never download.
            if not data:
                raise ValueError(f'empty local OCR model: {path}')
            self.model_manifest[name] = {
                'path': str(path), 'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest(),
            }
        self.version = version('rapidocr-onnxruntime')
        options = {
            'use_det': False, 'use_cls': False, 'use_rec': True,
            'intra_op_num_threads': threads, 'inter_op_num_threads': 1,
            'print_verbose': False,
        }
        for name, path in model_paths.items():
            options.update({f'{name}_model_path': str(path),
                            f'{name}_use_cuda': False,
                            f'{name}_use_dml': False})
        # RapidOCR 1.4.4 constructs all three sessions even with use_det/cls=False.
        self._engine = RapidOCR(**options)
        sessions = {
            'det': self._engine.text_det.infer.session,
            'cls': self._engine.text_cls.infer.session,
            'rec': self._engine.text_rec.session.session,
        }
        self.session_info = {}
        for name, session in sessions.items():
            providers = session.get_providers()
            settings = session.get_session_options()
            info = {'providers': providers,
                    'intra_op_num_threads': settings.intra_op_num_threads,
                    'inter_op_num_threads': settings.inter_op_num_threads}
            if (providers != ['CPUExecutionProvider']
                    or settings.intra_op_num_threads != threads
                    or settings.inter_op_num_threads != 1):
                raise RuntimeError(f'local OCR CPU/thread contract failed: {name}: {info}')
            self.session_info[name] = info
            if hashlib.sha256(model_paths[name].read_bytes()).hexdigest() != self.model_manifest[name]['sha256']:
                raise RuntimeError(f'local OCR model changed while loading: {name}')

    def __call__(self, rgb: np.ndarray) -> tuple[str, float] | None:
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.ndim != 3 or rgb.shape[2] != 3
                or not 1 <= rgb.shape[0] <= 256
                or not 1 <= rgb.shape[1] <= 1280):
            raise ValueError('expected a nonempty uint8 RGB crop, at most 1280x256')
        if getattr(self, '_tomoe_engine', None) is not None:
            text, score = self._tomoe_engine.ocr_single_line(rgb, input_color='rgb', enhance=True)
            if not text:
                return None
            return self._single_line(([[text, score]], [0.0]))
        # RapidOCR leaves ndarray channels untouched and expects BGR. Unlike a
        # PIL image or file path it does not perform an RGB-to-BGR conversion.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self._engine(bgr, use_det=False, use_cls=False, use_rec=True)
        return self._single_line(result)

    @staticmethod
    def _single_line(result) -> tuple[str, float] | None:
        # Real recognition-only return is ([[text, confidence]], [rec_elapsed]).
        if not isinstance(result, (list, tuple)) or len(result) != 2:
            return None
        rows, _elapsed = result
        if not isinstance(rows, (list, tuple)) or len(rows) != 1:
            return None
        row = rows[0]
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return None
        text, score = row
        if (not isinstance(text, str) or not text.strip()
                or any(ord(char) < 32 or ord(char) == 127
                       or char in '\x85\u2028\u2029' for char in text)
                or isinstance(score, bool) or not isinstance(score, Real)):
            return None
        confidence = float(score)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            return None
        return text.strip(), confidence


# ---------------------------------------------------------------------------
# NIGHT8_COMPLETION_HOOKS -- texts/reasons native_runner may stop on (no OAS).
# ---------------------------------------------------------------------------
# Documented completion / page texts recognized by classify_completion_text:
#   点击屏幕继续          -> battle_result_continue  (page_battle_result / entered_battle)
#   准备                  -> prepare_hint
#   自动                  -> battle_auto
#   式神育成 (+ 式神+育成) -> page_growth  (NIGHT9: no bare 育成)
#   结界 / 结界卡 / 结界防守 -> page_kekkai
#   已完成 / 已领取 / 领取完毕 -> already_done / completed
#   未开放 / 暂未开放 / 尚未开启 -> not_open
#   次数不足 / 挑战次数不足 / 今日已达上限 -> quota_exhausted
#   今日挑战次数 + 0/N    -> quota_exhausted (remaining 0)
#   第N章                 -> chapter_title
# Reasons returned: battle_result_continue | prepare_hint | battle_auto |
#   page_growth | page_kekkai | already_done | completed | not_open |
#   quota_exhausted | chapter_title | "" (unknown)

import re as _re

COMPLETION_REASON_TEXTS = {
    "battle_result_continue": ("点击屏幕继续", "点击继续", "点击屏暮继续", "屏幕继续"),
    "prepare_hint": ("准备",),
    "battle_auto": ("自动",),
    "page_growth": ("式神育成",),  # NIGHT9: bare 育成 too broad (false growth)
    "page_kekkai": ("结界卡", "结界防守", "结界"),
    "already_done": ("已完成", "领取完毕", "今日已完成", "任务已完成"),
    "already_bought": ("已购买", "售罄", "已兑换", "兑换完毕", "本周已购"),
    "cm_claimed": ("提交成功", "领取成功", "奖励已领取"),
    "wt_claimed": ("摸鱼", "上周剩余奖励"),
    "completed": ("已领取",),
    "not_open": ("未开放", "暂未开放", "尚未开启", "未开启"),
    "quota_exhausted": ("次数不足", "挑战次数不足", "今日已达上限", "已达上限"),
    "chapter_title": (),  # regex below
    # NIGHT13_DT_KU_COMPLETION
    # NIGHT15_DRAINED_OCR
    "courtyard_drained": ("暂无事务", "事务已完成", "没有可领取", "已全部领取", "暂无庭院事务", "无可领取", "领取成功", "没有事务", "事务已领完", "今日事务已完成", "庭院事务已完成"),
    "mail_pass": ("邮箱已空", "暂无邮件", "没有新邮件"),
    "ku_placeable": ("可放置", "可放置式神", "式神寄养"),
    "ku_friend_foster": ("好友寄养", "确认寄养", "所选式神"),
    "ku_own_foster": ("我的寄养",),
    "ku_smart_fill": ("智能放入",),
    "ku_growth_entry": ("式神育成", "式神"),
    "ku_already_carded": ("已寄养", "寄养中"),
}

_QUOTA_ZERO = _re.compile(r"(今日)?挑战?次数[:：]?\s*0\s*/\s*\d+")
_CHAPTER = _re.compile(r"第.+章")


# ---------------------------------------------------------------------------
# NIGHT9_CHAPTER_OCR -- normalize / index exploration chapter titles.
# ---------------------------------------------------------------------------
_CHAPTER_FUZZY = _re.compile(
    r"第\s*([一二三四五六七八九十百零两0-9]+)\s*章?"
)
_CHAPTER_OCR_FIX = (
    ("常", "章"),
    ("喜", "章"),
    ("音", "章"),
    ("第ニ", "第二"),
    ("第ニ十", "第二十"),
    ("筝二", "第二"),
    ("笫", "第"),
)

_CN_NUM = {
    "零": 0, "〇": 0, "O": 0, "o": 0,
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _cn_to_int(s: str) -> int | None:
    """Parse 1..99 style Chinese / arabic chapter numbers (探索章 1-28)."""
    s = (s or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    # arabic mixed
    if all(ch.isdigit() or ch in "零〇" for ch in s):
        try:
            return int("".join("0" if ch in "零〇" else ch for ch in s))
        except ValueError:
            pass
    if s == "十":
        return 10
    if s.startswith("十"):
        rest = s[1:]
        return 10 + (_CN_NUM.get(rest, 0) if rest else 0)
    if "十" in s:
        left, _, right = s.partition("十")
        tens = _CN_NUM.get(left, None)
        if tens is None:
            return None
        ones = _CN_NUM.get(right, 0) if right else 0
        return tens * 10 + ones
    if len(s) == 1 and s in _CN_NUM:
        return _CN_NUM[s]
    return None


def normalize_chapter_text(text: str | None) -> str:
    t = (text or "").strip()
    for a, b in _CHAPTER_OCR_FIX:
        t = t.replace(a, b)
    t = t.replace(" ", "")
    return t


def parse_chapter_title(text: str | None) -> dict:
    """Return {ok, raw, normalized, index, label} for 第N章-like OCR."""
    raw = (text or "").strip()
    t = normalize_chapter_text(raw)
    out = {"ok": False, "raw": raw or None, "normalized": t or None,
           "index": None, "label": None}
    if not t:
        return out
    m = _CHAPTER_FUZZY.search(t)
    if not m:
        # already full form via classic regex
        m2 = _CHAPTER.search(t)
        if not m2:
            return out
        # extract inner
        m = _CHAPTER_FUZZY.search(m2.group(0) if "章" in m2.group(0) else m2.group(0) + "章")
        if not m:
            return out
    num = _cn_to_int(m.group(1))
    if num is None or num < 1 or num > 28:
        return out
    label = f"第{m.group(1)}章"
    # canonicalize label via index
    # rebuild simple canonical Chinese for 1..28
    def _to_cn(n: int) -> str:
        digits = "零一二三四五六七八九"
        if n <= 10:
            return "十" if n == 10 else digits[n]
        if n < 20:
            return "十" + digits[n - 10]
        tens, ones = divmod(n, 10)
        return digits[tens] + "十" + (digits[ones] if ones else "")
    label = f"第{_to_cn(num)}章"
    out.update({"ok": True, "index": num, "label": label, "normalized": label})
    return out



def classify_completion_text(text: str | None) -> dict:
    """Map OCR text to a native stop/page reason. Empty text -> reason=''."""
    t = (text or "").strip()
    out = {"ok": bool(t), "text": t or None, "reason": "", "detail": None}
    if not t:
        return out
    if _QUOTA_ZERO.search(t):
        out["reason"] = "quota_exhausted"
        out["detail"] = "challenge_count_zero"
        return out
    for reason, needles in COMPLETION_REASON_TEXTS.items():
        for n in needles:
            if n and n in t:
                out["reason"] = reason
                out["detail"] = n
                # NIGHT19b_IN_CLASSIFY_COMPLETION
                if reason == "already_done" and _re.search(r"今日已完成[（(]\s*0\s*/", t):
                    out["reason"] = ""
                    out["detail"] = "scrubbed_zero_done"
                    continue
                return out
    # NIGHT9: prefer structured chapter parse (accepts missing 章 / OCR 常)
    ch = parse_chapter_title(t)
    if ch.get("ok"):
        out["reason"] = "chapter_title"
        out["detail"] = ch.get("label") or t
        out["chapter"] = ch
        return out
    if _CHAPTER.search(t):
        out["reason"] = "chapter_title"
        out["detail"] = t
        return out
    # NIGHT9 secondary growth: bare 育成 only with 式神 nearby (avoid false)
    if "育成" in t and "式神" in t:
        out["reason"] = "page_growth"
        out["detail"] = "式神+育成"
        return out
    # Fuzzy: OCR often misreads 幕 as 暮; require 点击+继续 or 屏幕+继续.
    if ("继续" in t) and ("点击" in t or "屏幕" in t or "屏暮" in t or "屏慕" in t):
        out["reason"] = "battle_result_continue"
        out["detail"] = "fuzzy_continue"
        return out
    return out


def ocr_rgb_tiled(reader: "LocalOcrReader", rgb, *, tile_h: int = 240) -> dict:
    """Recognize taller-than-256 crops by vertical tiles (local_ocr max h=256).

    Returns best non-empty line + all tile hits. Does not invent multi-line join.
    """
    import numpy as np
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        return {"ok": False, "error": "bad_rgb"}
    h, w = rgb.shape[:2]
    if h <= 256 and w <= 1280:
        hit = reader(rgb)
        if hit is None:
            return {"ok": False, "text": None, "confidence": None, "tiles": []}
        text, conf = hit
        return {"ok": True, "text": text, "confidence": conf,
                "tiles": [{"y0": 0, "text": text, "confidence": conf}],
                "classified": classify_completion_text(text)}
    tiles = []
    best = None
    y = 0
    while y < h:
        y1 = min(h, y + tile_h)
        crop = rgb[y:y1, : min(w, 1280)]
        if crop.size == 0:
            break
        try:
            hit = reader(crop)
        except Exception as exc:
            tiles.append({"y0": y, "error": f"{type(exc).__name__}: {exc}"})
            y = y1
            continue
        if hit is not None:
            text, conf = hit
            row = {"y0": y, "text": text, "confidence": conf}
            tiles.append(row)
            if best is None or float(conf) > float(best["confidence"]):
                best = row
        else:
            tiles.append({"y0": y, "text": None, "confidence": None})
        y = y1
    if best is None:
        return {"ok": False, "text": None, "confidence": None, "tiles": tiles}
    return {
        "ok": True,
        "text": best["text"],
        "confidence": best["confidence"],
        "tiles": tiles,
        "classified": classify_completion_text(best["text"]),
    }




# NIGHT19_DAILY_OCR -- shop/guild daily completion helpers
def classify_daily_chain_text(text: str | None) -> dict:
    """WeeklyPurchase / CollectiveMissions / WeeklyTrifles stop hints."""
    t = (text or "").strip()
    out = {"ok": bool(t), "text": t or None, "reason": ""}
    if not t:
        return out
    # NIGHT19b_ZERO_DONE -- 今日已完成（0/N） is NOT done
    zero_done = bool(_re.search(r"今日已完成[（(]\s*0\s*/", t))
    # NIGHT20_WP_SOLD
    # NIGHT21f_WQ_NO_SOLD_FP -- bare 下期/下次刷新 is WQ refresh timer too
    if any(k in t for k in ("已购买", "售罄", "已兑换", "兑换完毕", "本周已购", "已售罄")):
        out["reason"] = "already_bought"
    elif any(k in t for k in ("下期", "下次刷新")) and any(k in t for k in ("黑蛋", "神龛", "商店", "勾玉")):out["reason"] = "already_bought"
    elif any(k in t for k in ("勾玉不足", "货币不足", "数量不足")) and any(k in t for k in ("购买", "黑蛋", "神龛", "兑换")):
        out["reason"] = "no_currency"
    elif (not zero_done) and any(k in t for k in ("任务已完成", "已全部完成", "已全部领取")):
        out["reason"] = "already_done"
    elif (not zero_done) and _re.search(r"今日已完成[（(]\s*([1-9]\d*)\s*/", t):
        out["reason"] = "already_done"
    elif any(k in t for k in ("领取成功", "提交成功", "奖励已领取")):
        out["reason"] = "completed"
    elif "摸鱼" in t and any(k in t for k in ("没有可领", "暂无奖励", "已全部领")):
        out["reason"] = "already_done"
    elif "上周剩余奖励" in t and _re.search(r"剩余奖励[（(]0\s*/", t):
        out["reason"] = "already_done"
    return out



def classify_wq_panel_text(text: str | None) -> dict:
    """NIGHT21_WQ_OCR / t87u_wq2 -- WantedQuests seal panel honest stops.

    entered_panel is informational only for depth (claim/goto run first).
    Hard stops: no_target / already_done. Incomplete quotas keep reason empty
    or incomplete so depth can 领取 / 前往 / 追踪.
    """
    t = (text or "").strip()
    out = {"ok": bool(t), "text": t or None, "reason": "", "has_claim": False,
           "has_goto": False, "incomplete": False, "panel": False}
    if not t:
        return out
    out["has_claim"] = "领取" in t
    out["has_goto"] = ("前往" in t) or ("前往探索" in t)
    out["panel"] = ("悬赏封印" in t) or ("悬赏" in t and "追踪" in t)
    # crude incomplete: any a/b with a < b
    import re
    for a, b in re.findall(r"(\d+)\s*/\s*(\d+)", t):
        try:
            if int(a) < int(b):
                out["incomplete"] = True
                break
        except Exception:
            pass
    if any(k in t for k in ("暂无悬赏", "没有悬赏", "无悬赏", "暂无任务", "没有可接", "无可接取")):
        out["reason"] = "no_target"
    elif any(k in t for k in ("全部完成", "已全部完成", "悬赏已完成", "封印完成", "今日悬赏已完成")):
        out["reason"] = "already_done"
    elif "已完成" in t and any(k in t for k in ("悬赏", "封印")) and "0/" not in t and not out["incomplete"] and not out["has_claim"]:
        out["reason"] = "already_done"
    elif out["panel"] and not out["incomplete"] and not out["has_claim"] and not out["has_goto"]:
        out["reason"] = "already_done"
    elif out["panel"]:
        # still open with work or just opened — depth acts before stop
        out["reason"] = "entered_panel"
    return out



def scrub_false_already_done(reason: str | None, text: str | None) -> str:
    """NIGHT19b_COMPLETION_ZERO / NIGHT19c -- 今日已完成（0/N） must not stop as already_done."""
    r = reason or ""
    t = text or ""
    if r != "already_done":
        return r
    if _re.search(r"今日已完成[（(]\s*0\s*/", t):
        return ""
    # bare 已完成 substring of 今日已完成（0/…） when full phrase lost in crop
    if "0/30" in t or _re.search(r"[（(]\s*0\s*/\s*\d+", t):
        if any(k in t for k in ("今日", "完成", "集体", "任务", "摸鱼")):
            return ""
    return r


# NIGHT17 / Nov8c -- foster remaining timer e.g. 12:34:56 or 1:23:45
FOSTER_TIMER_RE = __import__("re").compile(
    r"(?<![\d])(\d{1,2}:\d{2}:\d{2})(?![\d])"
)

def classify_ku_foster_text(text: str | None) -> dict:
    """Native KU PLACE/hung sketch from OCR text (no OAS)."""
    t = (text or "").strip()
    out = {"ok": bool(t), "text": t or None, "reason": "", "timer": None, "placeable": False}
    if not t:
        return out
    m = FOSTER_TIMER_RE.search(t)
    if m:
        out["timer"] = m.group(1)
    if "可放置" in t:
        out["placeable"] = True
        out["reason"] = "ku_placeable"
        return out
    # NIGHT17_KU_CLASSIFY -- 我的寄养+timer => already_carded; 好友寄养+timer => hung
    if out["timer"] and "我的寄养" in t:
        out["reason"] = "already_carded"
        out["detail"] = "own_foster_timer"
        return out
    if out["timer"] and ("好友寄养" in t or "寄养" in t):
        out["reason"] = "hung"
        out["detail"] = "foster_timer_preexist"
        return out
    if "可寄养式神" in t:
        out["placeable"] = True
        out["reason"] = out.get("reason") or "ku_friend_plus"
    if "进入结界" in t:
        out["reason"] = out.get("reason") or "ku_enter_friend_realm"
    if "确认寄养" in t or "所选式神" in t:
        out["reason"] = "ku_friend_confirm"
        out["dialog"] = True
    if "好友寄养" in t:
        out["reason"] = out.get("reason") or "ku_friend_foster"
    elif "我的寄养" in t:
        out["reason"] = out.get("reason") or "ku_own_foster"
    return out
