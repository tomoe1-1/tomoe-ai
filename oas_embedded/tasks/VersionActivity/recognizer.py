# This Python file uses the following encoding: utf-8
"""版本活动（倚梦飞行：绮想之夜探索 / 安可合战战斗）纯视觉/OCR 页面解析器（无 OAS 运行时副作用）。

独立于 GameUi/assets，可在任意工作目录和单元测试中安全导入；
同时供 `tasks/VersionActivity/page.py` 与 `server/teacher_student.py` 复用。
"""
from __future__ import annotations

import re
from typing import Any, Optional

import cv2
import numpy as np

# 活动主页特征关键词分组（至少命中 2 个不同功能模块才判定为主页，避免误判普通页面）
_HUB_MARKER_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("explore_entry", ("绮想之夜", "牌中幻境")),
    ("battle_entry", ("安可合战", "罪狱试炼")),
    ("card_story", ("牌中事象",)),
    ("event_shop", ("风物商铺", "飨筵商店", "缣箧商店")),
    ("freeze_frame", ("绮想定格",)),
    ("curtain_card", ("启幕名柬", "启幕名束")),
    ("chronicle", ("风物志", "万华集")),
    ("daily_signin", ("每日签到",)),
    ("legacy_hub", ("刻世礼帖", "归席补给", "血宴再临", "偿还之夜", "困兽弈局")),
)

# 活动总览右侧版本活动横幅特征词（确认已选中「版本活动」页签再点「前往活动」）
_VERSION_BANNER_KEYWORDS: tuple[str, ...] = (
    "倚梦飞行",
    "联动版本活动",
    "大型版本活动",
    "版本活动限时开启",
)

# 危险购买 / 资源不足弹窗关键词（命中后严禁点击确认/购买，立即取消并停止对应玩法）
_PURCHASE_OR_INSUFFICIENT_KEYWORDS: tuple[str, ...] = (
    "次数不足",
    "挑战次数不足",
    "门票不足",
    "道具不足",
    "体力不足",
    "勾玉购买",
    "魂玉",
    "立即购买",
    "确认购买",
    "前往商店",
    "前往购买",
    "消耗勾玉",
    "充值",
)

# 安全探索事件（非购买类）禁用上下文词（仅校验弹窗/正文区 y>=130，避免顶部全服抽卡广播「召唤出了稀有SSR」误触发）
_UNSAFE_EVENT_CONTEXT_KEYWORDS: tuple[str, ...] = (
    "购买",
    "商店",
    "勾玉",
    "魂玉",
    "充值",
    "礼包",
    "支付",
    "抽卡",
    "消耗",
    "花费",
    "不足",
)

# 确认进入下一层/安全探索事件弹窗的正文关键词（与右侧「确定/确认」按钮配对）
_SAFE_CONFIRM_PROMPT_KEYWORDS: tuple[str, ...] = (
    "下一层",
    "前往下一层",
    "进入下一层",
    "本层还有",
    "未领取",
    "继续探索",
    "是否前往",
    "是否进入",
)

_BUTTON_FORBIDDEN_PUNCT: tuple[str, ...] = ("？", "?", "，", ",", "。", "、", "：", ":", "!", "！")

_FLOOR_TITLE_RE = re.compile(r"第[一二三四五六七八九十百零\d]+层")
_UNLOADED_FLOOR_TITLE_RE = re.compile(r"第[^\n]*[-－—_]+[^\n]*层")
_REMAINING_RE = re.compile(r"剩余(?:挑战次数)?[:：]?\s*(\d+)\s*次?")
_INT_ONLY_RE = re.compile(r"^\d{1,5}$")
_TICKET_INT_RE = re.compile(r"^(\d{1,5})\s*\+?$")


def _norm_va_text(text: str) -> str:
    """统一简繁体/常见形近字（例如主页竖排艺术字 OCR 常将「绮想之夜」识为「綺想之夜」）。"""
    return str(text or "").replace("綺", "绮").replace("戰", "战")


def _is_short_button_label(text: str, *, max_len: int = 8) -> bool:
    t = str(text or "").strip()
    if not t or len(t) > max_len:
        return False
    return not any(p in t for p in _BUTTON_FORBIDDEN_PUNCT)


def _detect_safe_map_event_action(
    items: list[dict[str, Any]],
    *,
    purchase_or_insufficient: bool,
) -> Optional[dict[str, Any]]:
    """识别牌中幻境地图/探索过程中的安全非战斗弹窗动作（绝不点击正文句或购买弹窗）。"""
    if purchase_or_insufficient or not items:
        return None
    # 排除顶部 y<120 的全服抽卡走马灯广播（如「召唤出了稀有SSR...」），只校验正文与弹窗区
    body_joined = " ".join(it["text"] for it in items if it["cy"] >= 120)
    if any(u in body_joined for u in _UNSAFE_EVENT_CONTEXT_KEYWORDS):
        return None

    # 1. 中央安全确认弹窗（例如「本层还有未领取的宝箱或道具，是否前往下一层？」-> 必须点击右侧「确定/确认」按钮，绝不点正文）
    dialog_prompt = " ".join(it["text"] for it in items if _in_rect(it, (340, 190, 600, 210)))
    if dialog_prompt and any(k in dialog_prompt for k in _SAFE_CONFIRM_PROMPT_KEYWORDS):
        for it in items:
            t = it["text"]
            if (
                _in_rect(it, (560, 380, 360, 165))
                and _is_short_button_label(t, max_len=6)
                and any(k in t for k in ("确定", "确认", "前往", "进入", "继续"))
            ):
                return {"kind": "confirm_next_floor", "box": it["box"], "text": t}

    # 2. 右上角剧情跳过按钮
    for it in items:
        t = it["text"]
        if _in_rect(it, (1100, 10, 175, 75)) and _is_short_button_label(t, max_len=6) and "跳过" in t:
            return {"kind": "skip", "box": it["box"], "text": t}

    # 3. 独立短文本按钮（如「前往下一层」「进入下一层」「领取奖励」「开启宝箱」「收下」「继续探索」；
    #    刻意排除裸「下一层」以避免误点地图底部的传送门标签，且要求无标点短文本）
    for it in items:
        t = it["text"]
        if _in_rect(it, (380, 380, 520, 260)) and _is_short_button_label(t, max_len=6) and any(
            k in t for k in ("前往下一层", "进入下一层")
        ):
            return {"kind": "next_floor", "box": it["box"], "text": t}

    for it in items:
        t = it["text"]
        if _in_rect(it, (380, 400, 860, 250)) and _is_short_button_label(t, max_len=6) and any(
            k in t for k in ("领取奖励", "开启宝箱", "领取", "开启", "打开", "收下", "继续探索")
        ):
            return {"kind": "claim", "box": it["box"], "text": t}

    # 4. 奖励/探索结果「点击空白处继续」遮罩
    for it in items:
        t = it["text"]
        if _in_rect(it, (300, 500, 680, 210)) and any(
            k in t for k in ("点击空白处继续", "点击屏幕继续", "点击任意位置继续", "点击继续")
        ):
            return {"kind": "continue", "box": it["box"], "text": t}

    return None


def _normalize_image_1280(image: Any) -> Optional[np.ndarray]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    if (h, w) == (720, 1280):
        return image[:, :, :3]
    if h <= 0 or w <= 0:
        return None
    return cv2.resize(image[:, :, :3], (1280, 720), interpolation=cv2.INTER_CUBIC)


def _normalize_ocr_items(raw_items: Any) -> list[dict[str, Any]]:
    """统一将 Tomoe PP-OCRv6 dict / OAS BoxedResult 列表规整为 (x, y, w, h, cx, cy, text, score)。"""
    out: list[dict[str, Any]] = []
    if not raw_items:
        return out
    for it in raw_items:
        if isinstance(it, dict):
            text = str(it.get("text") or it.get("ocr_text") or "").strip()
            box = it.get("box") if it.get("box") is not None else it.get("bbox")
            score = float(it.get("score") or 1.0)
        else:
            text = str(getattr(it, "ocr_text", "") or getattr(it, "text", "") or "").strip()
            box = getattr(it, "box", None)
            score = float(getattr(it, "score", 1.0) or 1.0)
        if not text or box is None:
            continue
        try:
            arr = np.asarray(box, dtype=float)
            if arr.ndim == 2 and arr.shape[0] >= 4:
                x1 = int(round(float(arr[:, 0].min())))
                y1 = int(round(float(arr[:, 1].min())))
                x2 = int(round(float(arr[:, 0].max())))
                y2 = int(round(float(arr[:, 1].max())))
            elif arr.ndim == 1 and arr.size >= 4:
                x1, y1, v3, v4 = (int(round(float(v))) for v in arr[:4])
                if v3 > x1 and v4 > y1 and (v3 > 400 or v4 > 400):
                    x2, y2 = v3, v4
                else:
                    x2, y2 = x1 + max(1, v3), y1 + max(1, v4)
            else:
                continue
        except Exception:
            continue
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        out.append({
            "text": text,
            "score": score,
            "box": (x1, y1, w, h),
            "cx": x1 + w // 2,
            "cy": y1 + h // 2,
        })
    return out


def _run_local_ocr(image: np.ndarray, *, input_color: str = "rgb") -> list[dict[str, Any]]:
    norm = _normalize_image_1280(image)
    if norm is None:
        return []
    try:
        from vision.ocr_engine import get_ocr_engine

        eng = get_ocr_engine()
        raw = eng.detect_and_ocr(norm, input_color=input_color)
        return _normalize_ocr_items(raw)
    except Exception:
        pass
    try:
        from module.atom.ocr import RuleOcr

        ocr = RuleOcr(
            roi=(0, 0, 1280, 720),
            area=(0, 0, 1280, 720),
            mode="Full",
            method="Default",
            keyword="",
            name="va_fullscreen_fallback",
        )
        raw = ocr.detect_and_ocr(norm)
        return _normalize_ocr_items(raw)
    except Exception:
        return []


def _in_rect(item: dict[str, Any], rect: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = rect
    cx, cy = item["cx"], item["cy"]
    return rx <= cx <= rx + rw and ry <= cy <= ry + rh


def parse_remaining_count(text: str) -> Optional[int]:
    if not text:
        return None
    m = _REMAINING_RE.search(str(text))
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def _parse_ticket_int(text: str) -> Optional[int]:
    m = _TICKET_INT_RE.match(str(text or "").strip())
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def analyze_version_activity_frame(
    image: Any,
    *,
    ocr_items: Any = None,
    input_color: str = "rgb",
) -> dict[str, Any]:
    """解析版本活动（倚梦飞行：绮想之夜探索 / 安可合战战斗）单帧画面，输出页面类型、关键按钮框与剩余挑战次数。"""
    items = _normalize_ocr_items(ocr_items) if ocr_items is not None else _run_local_ocr(image, input_color=input_color)

    info: dict[str, Any] = {
        "page": None,
        "overview_has_version_banner": False,
        "overview_version_row_box": None,
        "overview_goto_box": None,
        "hub_card_realm_box": None,
        "hub_prison_trial_box": None,
        "map_floor_label": None,
        "map_unloaded": False,
        "map_card_row_y": None,
        "map_trial_row_y": None,
        "card_remaining": None,
        "trial_remaining": None,
        "event_title": None,
        "challenge_box": None,
        "purchase_or_insufficient": False,
        "cancel_box": None,
        "safe_map_event_action": None,
        "items": items,
    }
    if not items:
        return info

    # 1. 危险购买 / 资源不足弹窗检测（中心区域 240..1040, 130..580）
    center_texts = [it["text"] for it in items if _in_rect(it, (240, 130, 800, 450))]
    center_joined = " ".join(center_texts)
    if any(kw in center_joined for kw in _PURCHASE_OR_INSUFFICIENT_KEYWORDS):
        info["purchase_or_insufficient"] = True
        for it in items:
            if _in_rect(it, (260, 320, 760, 260)) and any(k in it["text"] for k in ("取消", "暂不", "放弃", "关闭")):
                info["cancel_box"] = it["box"]
                break

    # 1b. 排除非版本活动页面（英杰试炼：梦墟秘境/梦虚秘境/兵藏秘境/传承试炼/鬼兵演武，或旧队伍冲突弹窗），
    #     避免其底栏「奖励预览 / 队伍预设 / 式神录 / 挑战」与顶部「阵容助手」误判为版本活动页（回归：7fe50874）。
    all_joined = " ".join(it["text"] for it in items)
    if (
        any(k in center_joined for k in ("已经在队伍中", "返回旧队伍", "退出当前队伍"))
        or ("返回队伍" in center_joined and "退出" in center_joined)
        or any(k in all_joined for k in ("梦墟秘境", "梦虚秘境", "兵藏秘境", "传承试炼", "鬼兵演武", "关卡进度", "历练技能"))
        or ("历练" in all_joined and "局内" in all_joined and "祝福" in all_joined)
    ):
        return info

    # 2. 活动总览（page_act_list）
    has_overview_title = any(
        _in_rect(it, (110, 5, 220, 62)) and ("活动总览" in it["text"] or "活动列表" in it["text"])
        for it in items
    )
    if has_overview_title:
        info["page"] = "page_act_list"
        sidebar_event_header_box = None
        for it in items:
            t = _norm_va_text(it["text"])
            # 庭院「友/精灵/寄」贴纸偶发遮挡左侧「版本活动」末字（实测 OCR 读为「版本活」）
            if _in_rect(it, (15, 75, 215, 600)) and ("版本活动" in t or "版本活" in t):
                info["overview_version_row_box"] = it["box"]
            elif _in_rect(it, (0, 70, 200, 520)) and "倚梦飞行" in t:
                sidebar_event_header_box = it["box"]
            if it["cx"] >= 300 and any(kw in t for kw in _VERSION_BANNER_KEYWORDS):
                info["overview_has_version_banner"] = True
            if _in_rect(it, (1010, 600, 255, 105)) and "前往活动" in t:
                info["overview_goto_box"] = it["box"]
        if info["overview_version_row_box"] is None and sidebar_event_header_box is not None:
            _, hy, _, hh = sidebar_event_header_box
            info["overview_version_row_box"] = (40, min(645, hy + hh + 18), 72, 30)
        return info

    # 3. 战斗模式挑战页：安可合战（兼容旧期罪狱试炼，先判定顶部标题或左下「必定双倍」）
    has_anke_title = any(
        _in_rect(it, (125, 5, 215, 62))
        and any(k in _norm_va_text(it["text"]) for k in ("安可合战", "安可合", "可合战"))
        for it in items
    )
    has_legacy_trial_title = any(
        _in_rect(it, (125, 5, 215, 62))
        and any(k in it["text"] for k in ("罪狱试炼", "罪狱试", "狱试炼"))
        for it in items
    )
    has_double_drop = any(
        _in_rect(it, (20, 550, 440, 85)) and "必定双倍" in it["text"]
        for it in items
    )
    has_trial_title = has_anke_title or has_legacy_trial_title or has_double_drop
    # 限制挑战按钮中心 X <= 1235，避免页面右滑入场动画半截露出时过早点偏
    trial_challenge_item = next(
        (
            it
            for it in items
            if _in_rect(it, (1065, 560, 170, 130)) and "挑战" in it["text"]
        ),
        None,
    )
    if has_trial_title:
        info["page"] = "page_version_activity_trial"
        if trial_challenge_item is not None:
            info["challenge_box"] = trial_challenge_item["box"]
        for it in items:
            if _in_rect(it, (20, 550, 440, 85)):
                rem = parse_remaining_count(it["text"])
                if rem is not None:
                    info["trial_remaining"] = rem
                    break
        if info["trial_remaining"] is None:
            # 安可合战顶栏：左侧(x~750..850)为「五倍」道具（常为0），中间(x~900..1035)为普通门票(如300)，
            # 右侧(x~1140..1230)为体力；严禁误读五倍道具 0 导致提前停打！
            top_ticket_rect = (750, 5, 125, 52) if has_legacy_trial_title and not has_anke_title else (900, 10, 135, 52)
            for it in items:
                if _in_rect(it, top_ticket_rect):
                    val = _parse_ticket_int(it["text"])
                    if val is not None:
                        info["trial_remaining"] = val
                        break
        info["safe_map_event_action"] = _detect_safe_map_event_action(
            items, purchase_or_insufficient=bool(info["purchase_or_insufficient"])
        )
        if isinstance(info["safe_map_event_action"], dict) and info["trial_remaining"] == 0:
            info["trial_remaining"] = None
        return info

    # 3b. 探索模式直战页：倚梦飞行「绮想之夜」（顶左标题「绮想之夜」，右上门票，右下「战斗」按钮）
    has_explore_title = any(
        _in_rect(it, (125, 5, 215, 62))
        and any(k in _norm_va_text(it["text"]) for k in ("绮想之夜", "绮想之", "想之夜"))
        for it in items
    )
    has_soul_supply = any(
        _in_rect(it, (40, 440, 220, 110)) and "御魂自选补给" in it["text"]
        for it in items
    )
    has_card_buff_bar = any(
        _in_rect(it, (680, 570, 420, 90)) and "牌札加成" in it["text"]
        for it in items
    )
    explore_action_item = next(
        (
            it
            for it in items
            if _in_rect(it, (1085, 560, 150, 130))
            and any(k in _norm_va_text(it["text"]) for k in ("战斗", "挑战"))
        ),
        None,
    )
    if has_explore_title or (has_soul_supply and has_card_buff_bar and explore_action_item is not None):
        info["page"] = "page_version_activity_explore"
        if explore_action_item is not None:
            info["challenge_box"] = explore_action_item["box"]
        for it in items:
            if _in_rect(it, (1110, 5, 145, 52)):
                val = _parse_ticket_int(it["text"])
                if val is not None:
                    info["card_remaining"] = val
                    break
        info["safe_map_event_action"] = _detect_safe_map_event_action(
            items, purchase_or_insufficient=bool(info["purchase_or_insufficient"])
        )
        if isinstance(info["safe_map_event_action"], dict) and info["card_remaining"] == 0:
            info["card_remaining"] = None
        return info

    # 4. 牌中幻境战斗类弹窗（兼容旧期大地图事件弹窗，优先于背景地图识别，避免被底层「第X层」误覆盖）
    event_title_item = next(
        (
            it
            for it in items
            if _in_rect(it, (35, 25, 360, 120))
            and "罪狱试炼" not in it["text"]
            and "安可合战" not in it["text"]
            and any(
                k in it["text"]
                for k in (
                    "战斗事件",
                    "精英战斗",
                    "首领战斗",
                    "普通战斗",
                    "最终战斗",
                    "首领事件",
                    "挑战事件",
                    "战斗",
                    "首领",
                    "精英",
                    "守卫",
                    "妖魔",
                    "BOSS",
                )
            )
        ),
        None,
    )
    event_challenge_item = next(
        (
            it
            for it in items
            if _in_rect(it, (1055, 505, 180, 145)) and "挑战" in it["text"]
        ),
        None,
    )
    has_event_helper = any(
        _in_rect(it, (250, 40, 220, 115)) and any(k in it["text"] for k in ("阵容", "助手"))
        for it in items
    )
    has_event_reward = any(
        _in_rect(it, (20, 490, 250, 125)) and "奖励预览" in it["text"]
        for it in items
    )
    has_event_preset_bar = any(
        _in_rect(it, (720, 520, 380, 120)) and any(k in it["text"] for k in ("队伍预设", "协战", "式神录"))
        for it in items
    )
    is_event_modal = (
        (event_title_item is not None and (event_challenge_item is not None or has_event_helper or has_event_reward))
        or (event_challenge_item is not None and (has_event_helper or (has_event_reward and has_event_preset_bar)))
    )
    if is_event_modal:
        info["page"] = "page_version_activity_event"
        info["event_title"] = event_title_item["text"] if event_title_item is not None else "战斗事件"
        if event_challenge_item is not None:
            info["challenge_box"] = event_challenge_item["box"]
        for it in items:
            if _in_rect(it, (1110, 5, 145, 52)) and _INT_ONLY_RE.match(it["text"]):
                info["card_remaining"] = int(it["text"])
                break
        return info

    # 5. 牌中幻境探索地图页（兼容旧期大地图：第X层 + 左上角快捷跳转面板 / 右下渡鸦笼梦花）
    floor_item = next(
        (it for it in items if _in_rect(it, (125, 5, 190, 62)) and _FLOOR_TITLE_RE.search(it["text"])),
        None,
    )
    unloaded_floor_item = next(
        (it for it in items if _in_rect(it, (125, 5, 190, 62)) and _UNLOADED_FLOOR_TITLE_RE.search(it["text"])),
        None,
    )
    left_card_item = next(
        (it for it in items if _in_rect(it, (15, 95, 220, 90)) and "牌中幻境" in it["text"]),
        None,
    )
    left_trial_item = next(
        (it for it in items if _in_rect(it, (15, 175, 220, 100)) and "罪狱试炼" in it["text"]),
        None,
    )
    has_map_bottom = any(
        _in_rect(it, (1020, 640, 255, 75)) and any(k in it["text"] for k in ("渡鸦", "笼梦花"))
        for it in items
    )
    has_map_controls = (
        any(_in_rect(it, (10, 560, 140, 80)) and "奖励预览" in it["text"] for it in items)
        or any(_in_rect(it, (780, 640, 210, 80)) and any(k in it["text"] for k in ("阵容", "自动")) for it in items)
    )
    if (
        floor_item is not None
        or unloaded_floor_item is not None
        or (left_card_item is not None and left_trial_item is not None)
        or has_map_bottom
    ):
        info["page"] = "page_version_activity_map"
        if floor_item is not None:
            info["map_floor_label"] = floor_item["text"]
        info["map_unloaded"] = bool(
            unloaded_floor_item is not None
            or (floor_item is None and has_map_bottom and not has_map_controls)
        )
        if left_card_item is not None:
            info["map_card_row_y"] = left_card_item["cy"]
        if left_trial_item is not None:
            info["map_trial_row_y"] = left_trial_item["cy"]
        rem_rows = []
        for it in items:
            if _in_rect(it, (15, 125, 240, 160)):
                rem = parse_remaining_count(it["text"])
                if rem is not None:
                    rem_rows.append((it["cy"], rem))
        rem_rows.sort(key=lambda pair: pair[0])
        card_y = info["map_card_row_y"] if info["map_card_row_y"] is not None else 129
        trial_y = info["map_trial_row_y"] if info["map_trial_row_y"] is not None else 214
        for ry, rem in rem_rows:
            if abs(ry - (card_y + 28)) <= 36 and info["card_remaining"] is None:
                info["card_remaining"] = rem
            elif abs(ry - (trial_y + 30)) <= 36 and info["trial_remaining"] is None:
                info["trial_remaining"] = rem
        if info["card_remaining"] is None:
            for it in items:
                if _in_rect(it, (1120, 5, 135, 52)) and _INT_ONLY_RE.match(it["text"]):
                    info["card_remaining"] = int(it["text"])
                    break
        info["safe_map_event_action"] = _detect_safe_map_event_action(
            items, purchase_or_insufficient=bool(info["purchase_or_insufficient"])
        )
        # 若中央确认弹窗覆盖导致背景变暗，避免误将残缺 OCR 读数当作剩余 0 次而提前收尾
        if isinstance(info["safe_map_event_action"], dict) and info["safe_map_event_action"].get("kind") == "confirm_next_floor":
            if info["card_remaining"] == 0:
                info["card_remaining"] = None
            if info["trial_remaining"] == 0:
                info["trial_remaining"] = None
        return info

    # 6. 活动主页（page_version_activity_hub：倚梦飞行，同时兼容旧期命局无归）
    norm_texts = [_norm_va_text(it["text"]) for it in items]
    matched_groups = {
        gid
        for gid, variants in _HUB_MARKER_GROUPS
        if any(any(v in nt for v in variants) for nt in norm_texts)
    }
    if len(matched_groups) >= 2:
        info["page"] = "page_version_activity_hub"
        explore_sub_box = None
        battle_sub_box = None
        for it, nt in zip(items, norm_texts):
            # 倚梦飞行主入口：「绮想之夜」(探索) / 「安可合战」(战斗)
            if any(k in nt for k in ("绮想之夜", "想之夜")) and _in_rect(it, (640, 90, 240, 300)):
                info["hub_card_realm_box"] = it["box"]
            elif "探索" in nt and _in_rect(it, (670, 220, 120, 140)):
                explore_sub_box = it["box"]
            elif any(k in nt for k in ("安可合战", "可合战")) and _in_rect(it, (50, 200, 200, 300)):
                info["hub_prison_trial_box"] = it["box"]
            elif "战斗" in nt and _in_rect(it, (55, 340, 120, 140)):
                battle_sub_box = it["box"]
            # 旧期主页兜底
            elif "牌中幻境" in nt and _in_rect(it, (180, 150, 220, 240)) and info["hub_card_realm_box"] is None:
                info["hub_card_realm_box"] = it["box"]
            elif "罪狱试炼" in nt and _in_rect(it, (140, 360, 220, 220)) and info["hub_prison_trial_box"] is None:
                info["hub_prison_trial_box"] = it["box"]
        if info["hub_card_realm_box"] is None and explore_sub_box is not None:
            info["hub_card_realm_box"] = explore_sub_box
        if info["hub_prison_trial_box"] is None and battle_sub_box is not None:
            info["hub_prison_trial_box"] = battle_sub_box
        return info

    # 7. 独立非战斗探索事件/剧情弹窗（page=None 时提供安全动作，严禁含购买词）
    info["safe_map_event_action"] = _detect_safe_map_event_action(
        items, purchase_or_insufficient=bool(info["purchase_or_insufficient"])
    )

    return info


def detect_version_activity_page(image: Any, *, ocr_items: Any = None, input_color: str = "rgb") -> Optional[str]:
    return analyze_version_activity_frame(image, ocr_items=ocr_items, input_color=input_color).get("page")
