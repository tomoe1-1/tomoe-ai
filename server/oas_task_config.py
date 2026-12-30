"""Full OAS task configuration schema, localized metadata, persistence, and runtime helpers.

Reads and validates every OAS task's complete parameter groups (including
``switch_soul`` presets, dungeon mode/layer selectors, battle/invite configs,
shop toggles, daily/weekly trifles, etc.) directly from ``oas_embedded``
without spawning an OAS server or mutating process working directory.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import threading
from datetime import datetime, time as dt_time
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Query

WORKSPACE = Path(__file__).resolve().parents[1]
_FILE_LOCK = threading.RLock()
_PROFILE_RE = re.compile(r"^[\w\-\u4e00-\u9fff]{1,64}$")

# Chinese fallbacks for the few OAS group keys missing from zh-CN.json
_GROUP_TITLE_FALLBACK: dict[str, str] = {
    "scheduler": "调度器",
    "restart_config": "重启设置",
    "racing_battle_conf": "竞速战斗设置",
    "version_activity_config": "版本活动设置（倚梦飞行）",
    "card_realm_battle_conf": "绮想之夜（探索）战斗设置",
    "prison_trial_battle_conf": "安可合战（战斗）战斗设置",
    "switch_soul": "执行任务前切换御魂",
    "switch_soul_config": "执行任务前切换御魂",
    "switch_soul_config_1": "换御魂（阵容一）",
    "switch_soul_config_2": "换御魂（阵容二）",
    "demon_soul_config": "逢魔各首领切换御魂",
    "best_demon_soul_config": "极逢魔各首领切换御魂",
    "bondling_switch_soul": "契灵探查与结契切换御魂",
    "dokan_member_switch_soul": "道馆成员战切换御魂",
    "dokan_owner_switch_soul": "道馆馆主战切换御魂",
    "pk_switch_soul_conf": "六道首领战切换御魂",
    "team_flow": "组队协同（MQTT）",
    "invite_info_list_1": "协作被邀请人 #1",
    "sup_account_list_1": "协作小号 #1",
}

# Chinese fallbacks for the 46 OAS field keys missing from zh-CN.json
_ARG_LABEL_FALLBACK: dict[str, str] = {
    "broker": "MQTT 服务器地址",
    "port": "MQTT 端口",
    "username": "MQTT 用户名",
    "password": "MQTT 密码",
    "transport": "传输协议",
    "ca": "CA 证书路径",
    "error_learning_enabled": "本地错误经验学习",
    "error_repeated": "连续异常时停止",
    "enable_daily": "启用每日自动重启",
    "card_type": "结界卡类型",
    "min_taiko_num": "太鼓最低勾玉",
    "min_fish_num": "斗鱼最低体力",
    "card_not_found_count": "未找到结界卡重试次数",
    "enable_greed": "是否启用贪吃鬼",
    "enable_maneki": "是否启用奉纳",
    "racing_limit": "竞速挑战次数上限",
    "wait_interval": "等待检查间隔",
    "fire_sequence": "出击顺序",
    "powerful_list": "强力追击列表",
    "synthesis_list": "合成列表",
    "switch_once": "仅切换一次御魂",
    "one_star": "一星御魂预设",
    "enable_one_star_preset": "启用一星队伍预设",
    "two_stars": "二星御魂预设",
    "enable_two_stars_preset": "启用二星队伍预设",
    "three_stars": "三星御魂预设",
    "enable_three_stars_preset": "启用三星队伍预设",
    "four_stars": "四星御魂预设",
    "enable_four_stars_preset": "启用四星队伍预设",
    "five_stars": "五星御魂预设",
    "enable_five_stars_preset": "启用五星队伍预设",
    "six_stars": "六星御魂预设",
    "enable_six_stars_preset": "启用六星队伍预设",
    "bondling_search_enable": "启用契灵探查",
    "check_enable": "检查契灵上限",
    "limit_num": "限制挑战次数",
    "search_switch": "探查御魂预设",
    "bondling_2_1_switch": "二期契灵预设 1",
    "bondling_2_2_switch": "二期契灵预设 2",
    "bondling_2_3_switch": "二期契灵预设 3",
    "bondling_2_4_switch": "二期契灵预设 4",
    "double_scrolls": "绘卷刷取模式",
    "policy_mode": "决策模型模式",
    "lineup": "目标阵容",
    "stop_goal": "对局达成目标",
    "lineup_mode": "阵容选择模式",
    "recommended_lineup_name": "游戏推荐阵容名称",
    "realm_vote": "开局幻境投票",
    "auto_refresh_grigri": "自动刷新低分符咒",
    "use_recommended_badge": "参考局内「荐」标",
    "role": "组队角色",
    "invite_friend_list": "邀请跨区好友",
    "detection_interval": "检测间隔",
    "monitor_duration": "监控持续时长",
    "recheck_interval": "复查间隔",
    "run_days": "运行星期",
    "use_ocr": "启用 OCR 识别",
    "play_modes": "玩法选择",
    "card_realm_limit": "绮想之夜（探索）挑战次数",
    "prison_trial_limit": "安可合战（战斗）挑战次数",
}

# Friendly Chinese labels for common English enum values in OAS
_ENUM_LABEL_FALLBACK: dict[str, str] = {
    "leader": "队长",
    "member": "队员",
    "alone": "单人",
    "wild": "野队",
    "auto_find": "自动寻找",
    "recent_friend": "最近好友",
    "choose": "按位置选择",
    "name": "按名称识别",
    "green_left1": "左一",
    "green_left2": "左二",
    "green_left3": "左三",
    "green_left4": "左四",
    "green_left5": "左五",
    "green_main": "主阴阳师",
    "same_server": "同区好友",
    "different_server": "跨区好友",
    "default": "默认（综合收益）",
    "fish": "优先斗鱼（体力）",
    "taiko": "优先太鼓（勾玉）",
    "Refresh": "刷新",
    "Continue": "继续",
    "Exit": "退出",
    "Filter": "过滤器优先 (Filter)",
    "FIFO": "先来后到 (FIFO)",
    "Priority": "高优先级优先 (Priority)",
    "auto": "自动",
    "accept": "接受",
    "reject": "拒绝",
    "only_jade": "仅接受勾玉",
    "ignore": "忽略",
    "wait_10s": "等待 10 秒",
    "restart": "重启游戏",
    "goto_main": "返回庭院",
    "close_game": "关闭游戏",
    "close_emulator": "关闭模拟器",
    "finish": "完成当前局",
    "exit": "直接退出",
    "BOSS_ONLY": "仅打首领",
    "BOSS_AND_GENERAL": "首领与副将",
    "ALL": "全部",
    "EASY": "简单",
    "NORMAL": "普通",
    "HARD": "困难",
    "JadeAndFood": "勾玉与体力",
    "JadeOnly": "仅勾玉",
    "FoodOnly": "仅体力",
    "All": "全部",
    "NoInvite": "不邀请",
}

# Field-scoped enum labels so shared keys like "auto" / "none" stay distinct and unambiguous
_ARG_ENUM_LABELS: dict[str, dict[str, str]] = {
    "play_modes": {
        "绮想之夜": "绮想之夜（探索）",
        "安可合战": "安可合战（战斗）",
    },
    "policy_mode": {
        "hybrid": "混合小模型（推荐）",
        "neural": "纯小模型决策",
        "rule": "规则策略基线",
    },
    "lineup": {
        "auto": "AI 自动选择",
        "arakawa": "荒川",
        "mingfu": "冥府",
        "haiguo": "海国",
        "hanshuang": "寒霜",
        "dajiangshan": "大江山",
        "pinganjing": "平安京",
        "huyao": "狐妖",
        "liuhuo": "流火",
        "qijiaoshan": "七角山",
        "liudao": "六道言灵",
    },
    "stop_goal": {
        "none": "打满设定局数",
        "top2": "前二即停（冲分）",
        "first": "吃鸡即停（冲第一）",
    },
    "realm_vote": {
        "auto": "智能优选（自动投票）",
        "none": "不投票（等待截止）",
        "孔雀国": "孔雀国（开局主羁绊纹章）",
        "常世之国": "常世之国（全金符咒）",
        "香行域": "香行域（开局5费式神）",
        "铃鹿山": "铃鹿山",
        "月之海": "月之海",
        "真言塔": "真言塔",
        "净佛刹": "净佛刹",
        "错季森": "错季森",
        "熏香域": "熏香域",
        "永生之海": "永生之海",
        "善见城": "善见城（无利息幻境）",
    },
}

# Key mode/gameplay fields highlighted in task-list summary badges
_HIGHLIGHT_ARG_KEYS: tuple[str, ...] = (
    "layer",
    "user_status",
    "sougenbi_class",
    "kirin_type",
    "goryou_class",
    "exploration_level",
    "current_chapter",
    "boss_number",
    "herotest_type",
    "herotest_mode",
    "skill_mode",
    "bondling_mode",
    "bondling_stone_class",
    "bondling_class",
    "missions_select",
    "utilize_rule",
    "select_friend_list",
    "card_type",
    "card_rule",
    "order_attack",
    "when_attack_fail",
    "duel_score",
    "target_score",
    "lineup",
    "policy_mode",
    "stop_goal",
    "lineup_mode",
    "lineup_bond",
    "match_mode",
    "role",
    "scroll_number",
    "limit_count",
    "play_modes",
)


def _resolve_oas_repo(oas_repo: str | Path | None = None) -> Path:
    if oas_repo:
        return Path(oas_repo)
    env = os.environ.get("TOMOE_OAS_DIR", "").strip()
    if env:
        return Path(env)
    embedded = WORKSPACE / "oas_embedded"
    if (embedded / "module" / "config").is_dir():
        return embedded
    legacy = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
    return legacy if legacy.is_dir() else embedded


def _ensure_oas_importable(oas_repo: Path) -> None:
    """Append OAS repo containing ConfigModel AFTER WORKSPACE on sys.path so oas_embedded/server.py never shadows tomoe-ai/server."""
    root_str = str(WORKSPACE.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    embedded = WORKSPACE / "oas_embedded"
    candidates: list[Path] = []
    if (oas_repo / "module" / "config" / "config_model.py").is_file():
        candidates.append(oas_repo)
    if (embedded / "module" / "config" / "config_model.py").is_file():
        candidates.append(embedded)
    if not candidates:
        candidates.append(oas_repo)
    for cand in candidates:
        cand_str = str(cand.resolve())
        if cand_str not in sys.path:
            sys.path.append(cand_str)
    existing_server = sys.modules.get("server")
    if existing_server is not None and not hasattr(existing_server, "__path__"):
        sys.modules.pop("server", None)


def _sanitize_profile(profile: str | None) -> str:
    clean = str(profile or "tomoe1").strip() or "tomoe1"
    if clean in (".", "..") or "/" in clean or "\\" in clean or not _PROFILE_RE.match(clean):
        raise ValueError(f"非法的配置实例名称：{clean}")
    return clean


def _to_underscore(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", str(name or "").strip())
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


@lru_cache(maxsize=4)
def _load_i18n(oas_repo_str: str) -> dict[str, str]:
    repo = Path(oas_repo_str)
    merged: dict[str, str] = {}
    for rel in (
        Path("assets") / "i18n" / "zh-CN.json",
        Path("module") / "config" / "i18n" / "zh-CN.json",
    ):
        p = repo / rel
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(v, str) and v.strip():
                            merged[str(k)] = v
            except Exception:
                pass
    return merged


def _has_cjk(text: str | None) -> bool:
    return bool(text) and any("\u4e00" <= ch <= "\u9fff" for ch in str(text))


def _i18n_group_title(group_key: str, i18n: dict[str, str]) -> str:
    val = i18n.get(group_key)
    if val and (_has_cjk(val) or group_key not in _GROUP_TITLE_FALLBACK):
        return val
    if group_key in _GROUP_TITLE_FALLBACK:
        return _GROUP_TITLE_FALLBACK[group_key]
    # Handle list-indexed groups like invite_info_list_2 -> invite_info_list
    m = re.match(r"^(.+)_(\d+)$", group_key)
    if m:
        base, idx = m.group(1), m.group(2)
        base_title = i18n.get(base) or _GROUP_TITLE_FALLBACK.get(base)
        if base_title:
            return f"{base_title} #{idx}"
    return group_key


def _i18n_arg_label(arg_name: str, raw_title: str | None, i18n: dict[str, str]) -> str:
    val = i18n.get(arg_name)
    if val and (_has_cjk(val) or arg_name not in _ARG_LABEL_FALLBACK):
        return val
    if arg_name in _ARG_LABEL_FALLBACK:
        return _ARG_LABEL_FALLBACK[arg_name]
    # If Pydantic Field(title=...) already contains CJK characters, prefer it directly
    if _has_cjk(raw_title):
        return str(raw_title)
    return raw_title or arg_name


def _sanitize_user_desc(text: str) -> str:
    if not text:
        return ""
    s = re.sub(r"无需重启\s*OAS", "无需重启程序", text, flags=re.IGNORECASE)
    s = re.sub(r"\bOAS\b", "脚本", s, flags=re.IGNORECASE)
    return s


def _i18n_arg_description(raw_desc: str | None, i18n: dict[str, str]) -> str:
    if not raw_desc:
        return ""
    if raw_desc in i18n:
        return _sanitize_user_desc(i18n[raw_desc])
    if raw_desc.endswith("_help") and raw_desc.replace(" ", "_") == raw_desc:
        return ""
    return _sanitize_user_desc(raw_desc)


def _i18n_enum_label(val: Any, i18n: dict[str, str], arg_name: str = "") -> str:
    s = str(val)
    if arg_name:
        scoped = _ARG_ENUM_LABELS.get(arg_name)
        if scoped and s in scoped:
            return scoped[s]
    if s in i18n:
        return i18n[s]
    if s in _ENUM_LABEL_FALLBACK:
        return _ENUM_LABEL_FALLBACK[s]
    return s


def _group_category(group_key: str, task_key: str) -> str:
    lk = group_key.lower()
    if lk == "scheduler":
        return "scheduler"
    if "soul" in lk and task_key != "souls_tidy":
        return "switch_soul"
    if "battle" in lk:
        return "battle"
    if "invite" in lk:
        return "invite"
    return "mode"


def _json_safe_value(val: Any) -> Any:
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, list):
        return [_json_safe_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, dt_time):
        return val.strftime("%H:%M:%S")
    # OAS TimeDelta (or datetime.timedelta)
    if hasattr(val, "days") and hasattr(val, "seconds") and not isinstance(val, (int, float, bool)):
        total = max(0, int(val.days) * 86400 + int(val.seconds))
        days = total // 86400
        rem = total % 86400
        hours = rem // 3600
        mins = (rem % 3600) // 60
        secs = rem % 60
        return f"{days:02d} {hours:02d}:{mins:02d}:{secs:02d}"
    return val


def _normalize_raw_profile_dict(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    out.pop("config_name", None)
    for sec_key, sec_val in list(out.items()):
        if isinstance(sec_val, dict):
            sec_sched = sec_val.get("scheduler")
            if isinstance(sec_sched, dict) and sec_sched.get("server_update") in ("", None):
                sec_val = dict(sec_val)
                sec_sched = dict(sec_sched)
                sec_sched["server_update"] = "09:00:00"
                sec_val["scheduler"] = sec_sched
                out[sec_key] = sec_val
    return out


def _read_profile_raw(profile: str, oas_repo: Path) -> tuple[dict[str, Any], bool]:
    cfg_dir = oas_repo / "config"
    cfg_path = cfg_dir / f"{profile}.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8-sig")), True
    tpl_path = cfg_dir / "template.json"
    if tpl_path.is_file():
        return json.loads(tpl_path.read_text(encoding="utf-8-sig")), False
    return {}, False


def _write_profile_raw(profile: str, data: dict[str, Any], oas_repo: Path) -> Path:
    cfg_dir = oas_repo / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{profile}.json"
    payload = dict(data)
    payload["config_name"] = profile
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(cfg_path)
    return cfg_path


def _load_config_model(profile: str, oas_repo: Path) -> tuple[Any, dict[str, Any], bool]:
    _ensure_oas_importable(oas_repo)
    from module.config.config_model import ConfigModel

    raw, exists = _read_profile_raw(profile, oas_repo)
    clean = _normalize_raw_profile_dict(raw)
    model = ConfigModel(config_name=profile, **clean)
    return model, raw, exists


def _canonical_task_id(task: str, oas_repo: Path) -> tuple[str, str]:
    """Return (CamelCase task id if known else input, snake_case field key)."""
    from trace.task_groups import task_groups

    task_key = _to_underscore(task)
    for g in task_groups(oas_repo):
        for tid in (g.get("tasks") or []):
            if _to_underscore(tid) == task_key:
                return tid, task_key
    return str(task).strip(), task_key


def _coerce_arg_value(arg_type: str, value: Any, enum_values: list[Any] | None = None) -> Any:
    if arg_type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        s = str(value).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
        raise ValueError(f"无法解析布尔值：{value!r}")
    if arg_type == "integer":
        if isinstance(value, bool):
            raise ValueError("整数参数不能为布尔值")
        return int(str(value).strip())
    if arg_type == "number":
        if isinstance(value, bool):
            raise ValueError("数值参数不能为布尔值")
        return float(str(value).strip())
    if arg_type in ("string", "multi_line"):
        return "" if value is None else str(value)
    if arg_type == "enum":
        if isinstance(value, Enum):
            value = value.value
        if enum_values and value not in enum_values:
            str_map = {str(ev): ev for ev in enum_values}
            if str(value) in str_map:
                return str_map[str(value)]
            raise ValueError(f"无效选项 {value!r}，可选：{enum_values}")
        return value
    if arg_type == "multi_enum":
        if value is None:
            items: list[Any] = []
        elif isinstance(value, list):
            items = [v.value if isinstance(v, Enum) else v for v in value]
        elif isinstance(value, str):
            raw_s = value.strip()
            if not raw_s:
                items = []
            elif raw_s.startswith("["):
                items = json.loads(raw_s)
            else:
                items = [x.strip() for x in re.split(r"[,，\n]+", raw_s) if x.strip()]
        else:
            raise ValueError(f"多选参数格式无效：{value!r}")
        if enum_values:
            str_map = {str(ev): ev for ev in enum_values}
            out = []
            for it in items:
                if it in enum_values:
                    out.append(it)
                elif str(it) in str_map:
                    out.append(str_map[str(it)])
                else:
                    raise ValueError(f"无效多选项 {it!r}，可选：{enum_values}")
            return out
        return items
    if arg_type == "time":
        s = str(value or "").strip()
        if not s:
            return "09:00:00"
        m = re.match(r"^(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?$", s)
        if not m:
            raise ValueError(f"时间格式应为 HH:MM:SS，收到：{value!r}")
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            raise ValueError(f"时间超出范围：{value!r}")
        return f"{hh:02d}:{mm:02d}:{ss:02d}"
    if arg_type == "date_time":
        s = str(value or "").strip().replace("T", " ")
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(s, fmt).strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        raise ValueError(f"日期时间格式应为 YYYY-MM-DD HH:MM:SS，收到：{value!r}")
    if arg_type == "time_delta":
        s = str(value or "").strip()
        m = re.match(r"^(\d{1,2})\s+(\d{1,2}):(\d{1,2}):(\d{1,2})$", s)
        if not m:
            raise ValueError(f"时间间隔格式应为 DD HH:MM:SS，收到：{value!r}")
        dd, hh, mm, ss = (int(m.group(i)) for i in range(1, 5))
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            raise ValueError(f"时间间隔超出范围：{value!r}")
        return f"{dd:02d} {hh:02d}:{mm:02d}:{ss:02d}"
    return value


def _serialize_groups_payload(
    task_id: str,
    task_key: str,
    model: Any,
    i18n: dict[str, str],
) -> list[dict[str, Any]]:
    raw_groups = model.script_task(task_key) or {}
    groups_out: list[dict[str, Any]] = []
    for gkey, items in raw_groups.items():
        cat = _group_category(gkey, task_key)
        args_out: list[dict[str, Any]] = []
        for it in items:
            arg_name = str(it.get("name") or "")
            arg_type = str(it.get("type") or "string")
            val = _json_safe_value(it.get("value"))
            default = _json_safe_value(it.get("default"))
            enum_raw = it.get("enumEnum")
            options = None
            if isinstance(enum_raw, list):
                options = [
                    {
                        "value": _json_safe_value(ev),
                        "label": _i18n_enum_label(_json_safe_value(ev), i18n, arg_name=arg_name),
                    }
                    for ev in enum_raw
                ]
            args_out.append({
                "name": arg_name,
                "label": _i18n_arg_label(arg_name, it.get("title"), i18n),
                "description": _i18n_arg_description(it.get("description"), i18n),
                "type": arg_type,
                "value": val,
                "default": default,
                **({"options": options} if options is not None else {}),
            })
        groups_out.append({
            "key": gkey,
            "title": _i18n_group_title(gkey, i18n),
            "category": cat,
            "args": args_out,
        })
    return groups_out


def get_task_config(
    task: str,
    profile: str = "tomoe1",
    oas_repo: str | Path | None = None,
) -> dict[str, Any]:
    """Return full localized OAS config schema & current values for one task."""
    from trace.task_names import task_name as get_task_cn_name

    repo = _resolve_oas_repo(oas_repo)
    prof = _sanitize_profile(profile)
    task_id, task_key = _canonical_task_id(task, repo)
    i18n = _load_i18n(str(repo.resolve()))

    with _FILE_LOCK:
        model, _, exists = _load_config_model(prof, repo)
        if getattr(model, task_key, None) is None:
            raise KeyError(f"OAS 配置模型中未找到任务：{task}")
        groups = _serialize_groups_payload(task_id, task_key, model, i18n)

    non_sched = [g for g in groups if g["category"] != "scheduler"]
    has_soul = any(g["category"] == "switch_soul" for g in groups)
    has_mode = any(g["category"] in ("mode", "battle", "invite") for g in groups)
    return {
        "ok": True,
        "task": task_id,
        "task_key": task_key,
        "task_name": get_task_cn_name(task_id, repo),
        "profile": prof,
        "config_exists": exists,
        "has_switch_soul": has_soul,
        "has_mode_options": has_mode,
        "non_scheduler_group_count": len(non_sched),
        "groups": groups,
    }


def update_task_config(
    task: str,
    *,
    groups: dict[str, dict[str, Any]] | None = None,
    updates: list[dict[str, Any]] | None = None,
    profile: str = "tomoe1",
    oas_repo: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and atomically save OAS task parameter updates to config/{profile}.json."""
    repo = _resolve_oas_repo(oas_repo)
    prof = _sanitize_profile(profile)
    task_id, task_key = _canonical_task_id(task, repo)

    flat_updates: list[tuple[str, str, Any]] = []
    if isinstance(groups, dict):
        for gkey, arg_map in groups.items():
            if not isinstance(arg_map, dict):
                continue
            for aname, aval in arg_map.items():
                flat_updates.append((str(gkey), str(aname), aval))
    if isinstance(updates, list):
        for item in updates:
            if not isinstance(item, dict):
                continue
            gkey = str(item.get("group") or "").strip()
            aname = str(item.get("argument") or item.get("name") or "").strip()
            if gkey and aname:
                flat_updates.append((gkey, aname, item.get("value")))

    if not flat_updates:
        raise ValueError("未提供任何需要保存的配置参数")

    with _FILE_LOCK:
        model, raw, _ = _load_config_model(prof, repo)
        task_obj = getattr(model, task_key, None)
        if task_obj is None:
            raise KeyError(f"OAS 配置模型中未找到任务：{task}")

        schema_groups = model.script_task(task_key) or {}
        schema_index: dict[str, dict[str, dict[str, Any]]] = {
            gk: {str(it["name"]): it for it in items}
            for gk, items in schema_groups.items()
        }

        # Work on JSON-serialized dict of this task so list-backed groups (e.g. FindJade) validate cleanly
        task_dump = task_obj.model_dump(mode="json")
        applied: list[str] = []
        for gkey, aname, raw_val in flat_updates:
            g_schema = schema_index.get(gkey)
            if g_schema is None:
                raise ValueError(f"任务 {task_id} 不存在配置组：{gkey}")
            a_schema = g_schema.get(aname)
            if a_schema is None:
                raise ValueError(f"配置组 {gkey} 不存在参数：{aname}")
            coerced = _coerce_arg_value(
                str(a_schema.get("type") or "string"),
                raw_val,
                a_schema.get("enumEnum"),
            )
            if gkey == "scheduler" and aname == "server_update" and coerced in ("", None):
                coerced = "09:00:00"
            if gkey not in task_dump or not isinstance(task_dump[gkey], dict):
                task_dump[gkey] = {}
            task_dump[gkey][aname] = coerced
            applied.append(f"{gkey}.{aname}")

        # Validate the entire task section through OAS's Pydantic model
        validated_task = type(task_obj).model_validate(task_dump)
        validated_dump = validated_task.model_dump(mode="json")

        # Merge into raw profile JSON (preserving unrelated fields & formatting)
        merged_raw = copy.deepcopy(raw)
        merged_raw[task_key] = validated_dump
        _write_profile_raw(prof, merged_raw, repo)

    result = get_task_config(task_id, profile=prof, oas_repo=repo)
    result["updated_fields"] = applied
    return result


def reset_task_config(
    task: str,
    *,
    profile: str = "tomoe1",
    group: str | None = None,
    oas_repo: str | Path | None = None,
) -> dict[str, Any]:
    """Reset one task (or a single group inside it) back to OAS Pydantic defaults."""
    repo = _resolve_oas_repo(oas_repo)
    prof = _sanitize_profile(profile)
    task_id, task_key = _canonical_task_id(task, repo)

    with _FILE_LOCK:
        model, raw, _ = _load_config_model(prof, repo)
        task_obj = getattr(model, task_key, None)
        if task_obj is None:
            raise KeyError(f"OAS 配置模型中未找到任务：{task}")
        default_task = type(task_obj)()
        default_dump = default_task.model_dump(mode="json")
        merged_raw = copy.deepcopy(raw)
        if group:
            if group not in default_dump:
                raise ValueError(f"任务 {task_id} 不存在配置组：{group}")
            cur_sec = dict(task_obj.model_dump(mode="json"))
            cur_sec[group] = default_dump[group]
            validated_task = type(task_obj).model_validate(cur_sec)
            merged_raw[task_key] = validated_task.model_dump(mode="json")
        else:
            merged_raw[task_key] = default_dump
        _write_profile_raw(prof, merged_raw, repo)

    result = get_task_config(task_id, profile=prof, oas_repo=repo)
    result["reset"] = group or "all"
    return result


def _extract_switch_soul_summary(groups: list[dict[str, Any]]) -> tuple[bool, bool, str]:
    soul_groups = [g for g in groups if g["category"] == "switch_soul"]
    hunt_group = next((g for g in groups if g["key"] == "hunt_config"), None)
    if not soul_groups and hunt_group is None:
        return False, False, ""
    enabled_parts: list[str] = []
    for g in soul_groups:
        amap = {a["name"]: a["value"] for a in g["args"]}
        is_on = (
            bool(amap.get("enable"))
            or bool(amap.get("enable_switch_by_name"))
            or bool(amap.get("auto_switch_soul"))
            or any(
                k.startswith("enable_switch_") and bool(v)
                for k, v in amap.items()
            )
        )
        if not is_on:
            continue
        if amap.get("auto_switch_soul"):
            enabled_parts.append("按层自动换御魂")
        elif amap.get("enable_switch_by_name") and amap.get("group_name") and amap.get("team_name"):
            enabled_parts.append(f"{amap['group_name']}/{amap['team_name']}")
        else:
            gt = str(amap.get("switch_group_team") or "").strip()
            if gt and gt != "-1,-1":
                enabled_parts.append(f"预设 {gt}")
            elif g["key"] in ("demon_soul_config", "best_demon_soul_config"):
                enabled_parts.append("极逢魔换御魂" if g["key"].startswith("best_") else "按周几逢魔换御魂")
            elif g["key"] == "bondling_switch_soul":
                enabled_parts.append("契灵预设换御魂")
            else:
                enabled_parts.append("已开启")
    if hunt_group is not None:
        hmap = {a["name"]: a["value"] for a in hunt_group["args"]}
        for hk, hlabel in (("kirin_group_team", "麒麟"), ("netherworld_group_team", "阴界")):
            val = str(hmap.get(hk) or "").strip()
            if _parse_soul_spec(val) is not None:
                enabled_parts.append(f"{hlabel} {val}")
    return True, bool(enabled_parts), " · ".join(enabled_parts)


def _extract_mode_highlights(groups: list[dict[str, Any]], i18n: dict[str, str]) -> list[str]:
    highlights: list[str] = []
    for g in groups:
        if g["category"] not in ("mode",):
            continue
        for a in g["args"]:
            name = a["name"]
            if name not in _HIGHLIGHT_ARG_KEYS:
                continue
            val = a["value"]
            if val in (None, "", [], False):
                continue
            if name == "limit_count":
                if isinstance(val, int) and val > 0 and len(highlights) < 2:
                    highlights.append(f"{val}次")
                continue
            if name == "boss_number":
                highlights.append(f"{val}个鬼王")
                continue
            if name == "stop_goal" and val == "none":
                continue
            if isinstance(val, list):
                txt = "/".join(_i18n_enum_label(v, i18n, arg_name=name) for v in val[:3])
            else:
                txt = _i18n_enum_label(val, i18n, arg_name=name)
            if txt and txt not in highlights:
                highlights.append(txt)
            if len(highlights) >= 3:
                return highlights
    return highlights


def summarize_all_task_configs(
    profile: str = "tomoe1",
    oas_repo: str | Path | None = None,
) -> dict[str, Any]:
    """Build a fast per-task summary of OAS config groups, switch_soul status, and active modes."""
    from trace.task_groups import task_groups

    repo = _resolve_oas_repo(oas_repo)
    prof = _sanitize_profile(profile)
    i18n = _load_i18n(str(repo.resolve()))

    task_ids: list[str] = []
    seen: set[str] = set()
    for grp in task_groups(repo):
        for tid in (grp.get("tasks") or []):
            if tid and tid not in seen:
                seen.add(tid)
                task_ids.append(tid)

    with _FILE_LOCK:
        model, _, exists = _load_config_model(prof, repo)
        summary: dict[str, dict[str, Any]] = {}
        for tid in task_ids:
            tkey = _to_underscore(tid)
            if getattr(model, tkey, None) is None:
                continue
            groups = _serialize_groups_payload(tid, tkey, model, i18n)
            non_sched = [g for g in groups if g["category"] != "scheduler"]
            has_soul, soul_on, soul_label = _extract_switch_soul_summary(groups)
            mode_highlights = _extract_mode_highlights(groups, i18n)
            summary[tid] = {
                "task": tid,
                "task_key": tkey,
                "has_switch_soul": has_soul,
                "switch_soul_enabled": soul_on,
                "switch_soul_label": soul_label,
                "has_mode_options": any(g["category"] in ("mode", "battle", "invite") for g in groups),
                "group_count": len(non_sched),
                "group_titles": [g["title"] for g in non_sched],
                "mode_highlights": mode_highlights,
            }

    return {
        "ok": True,
        "profile": prof,
        "config_exists": exists,
        "task_count": len(summary),
        "tasks": summary,
    }


_DEMON_WEEKDAY_BOSSES: tuple[str, ...] = (
    "kiryou_utahime",
    "shinkirou",
    "tsuchigumo",
    "gashadokuro",
    "namazu",
    "oboroguruma",
    "nightly_aramitama",
)

_BONDLING_CLASS_SWITCH_FIELD: dict[str, str] = {
    "镇墓兽": "tomb_guard_switch",
    "茨球": "snowball_switch",
    "小黑": "little_kuro_switch",
    "火灵": "azure_basan_switch",
    "针女": "bondling_2_1_switch",
    "薙魂": "bondling_2_2_switch",
    "月魔兔": "bondling_2_3_switch",
    "狐火": "bondling_2_4_switch",
}


def _parse_group_team_pair(raw: str) -> tuple[int, int] | None:
    if not raw:
        return None
    norm = str(raw).strip().replace("，", ",")
    if "," not in norm:
        return None
    parts = [p.strip() for p in norm.split(",", 1)]
    try:
        g, t = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if g >= 1 and t >= 1:
        return g, t
    return None


def _parse_soul_spec(raw: Any) -> tuple[str, Any, Any] | None:
    """Parse OAS switch-soul spec ('1,2' -> by_index, '日常,地鬼' -> by_name; ignores defaults)."""
    s = str(raw or "").strip().replace("，", ",")
    if not s or "," not in s:
        return None
    low = s.lower().replace(" ", "")
    if low in ("-1,-1", "group,team"):
        return None
    g_raw, t_raw = (p.strip() for p in s.split(",", 1))
    if not g_raw or not t_raw:
        return None
    try:
        g_int, t_int = int(g_raw), int(t_raw)
        if g_int >= 1 and t_int >= 1:
            return ("by_index", g_int, t_int)
        return None
    except ValueError:
        return ("by_name", g_raw, t_raw)


def _plans_from_standard_switch_group(ss: Any, group_key: str) -> list[dict[str, Any]]:
    """Resolve standard OAS SwitchSoulConfig (enable & enable_switch_by_name are independent)."""
    if ss is None:
        return []
    out: list[dict[str, Any]] = []
    if bool(getattr(ss, "enable_switch_by_name", False)):
        gname = str(getattr(ss, "group_name", "") or "").strip()
        tname = str(getattr(ss, "team_name", "") or "").strip()
        if gname and tname:
            out.append({
                "enabled": True,
                "mode": "by_name",
                "group": gname,
                "team": tname,
                "group_key": group_key,
                "reason": "switch_by_name",
            })
    if bool(getattr(ss, "enable", False)):
        raw_gt = str(getattr(ss, "switch_group_team", "") or "").strip()
        parsed = _parse_group_team_pair(raw_gt)
        if parsed is not None:
            out.append({
                "enabled": True,
                "mode": "by_index",
                "group": parsed[0],
                "team": parsed[1],
                "group_key": group_key,
                "reason": "switch_by_index",
            })
    return out


def resolve_task_switch_soul_plans(
    task: str,
    config_obj: Any,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Inspect a live OAS Config / ConfigModel and resolve all pre-task SwitchSoul targets."""
    if config_obj is None:
        return []
    root = getattr(config_obj, "model", config_obj)
    task_key = _to_underscore(task)
    task_cfg = getattr(root, task_key, None)
    if task_cfg is None:
        return []

    plans: list[dict[str, Any]] = []
    seen: set[tuple[str, Any, Any]] = set()

    def _add(plan: dict[str, Any]) -> None:
        sig = (str(plan.get("mode")), plan.get("group"), plan.get("team"))
        if sig not in seen:
            seen.add(sig)
            plans.append(plan)

    # 1. Orochi: standard switch_soul + per-layer auto_switch_soul
    if task_key == "orochi":
        ss = getattr(task_cfg, "switch_soul", None)
        oc = getattr(task_cfg, "orochi_config", None)
        if ss is not None and bool(getattr(ss, "auto_switch_soul", False)) and oc is not None:
            layer_val = getattr(oc, "layer", None)
            layer_str = str(getattr(layer_val, "value", layer_val) or "")
            layer_field = {
                "拾层": "ten_switch",
                "悲鸣": "eleven_switch",
                "神罚": "twelve_switch",
                "虚无": "thirteen_switch",
            }.get(layer_str)
            if layer_field:
                spec = _parse_soul_spec(getattr(ss, layer_field, ""))
                if spec is not None:
                    _add({
                        "enabled": True,
                        "mode": spec[0],
                        "group": spec[1],
                        "team": spec[2],
                        "group_key": "switch_soul",
                        "reason": f"orochi_auto_layer:{layer_str}",
                    })
        for p in _plans_from_standard_switch_group(ss, "switch_soul"):
            _add(p)
        return plans

    # 2. EternitySea: two independent teams (switch_soul_config_1 & switch_soul_config_2)
    if task_key == "eternity_sea":
        for attr in ("switch_soul_config_1", "switch_soul_config_2"):
            for p in _plans_from_standard_switch_group(getattr(task_cfg, attr, None), attr):
                _add(p)
        return plans

    # 3. DemonEncounter: weekday normal / extreme boss preset
    if task_key == "demon_encounter":
        wd = (now or datetime.now()).weekday()
        boss_name = _DEMON_WEEKDAY_BOSSES[wd % 7]
        best_sel = getattr(task_cfg, "best_demon_boss_config", None)
        use_best = bool(getattr(best_sel, f"best_demon_{boss_name}_select", False)) if best_sel is not None else False
        if use_best:
            bss = getattr(task_cfg, "best_demon_soul_config", None)
            if bss is not None and bool(getattr(bss, "enable", False)):
                spec = _parse_soul_spec(getattr(bss, f"best_demon_{boss_name}", ""))
                if spec is not None:
                    _add({
                        "enabled": True,
                        "mode": spec[0],
                        "group": spec[1],
                        "team": spec[2],
                        "group_key": "best_demon_soul_config",
                        "reason": f"best_demon:{boss_name}",
                    })
        if not plans:
            dss = getattr(task_cfg, "demon_soul_config", None)
            if dss is not None and bool(getattr(dss, "enable", False)):
                spec = _parse_soul_spec(getattr(dss, f"demon_{boss_name}", ""))
                if spec is not None:
                    _add({
                        "enabled": True,
                        "mode": spec[0],
                        "group": spec[1],
                        "team": spec[2],
                        "group_key": "demon_soul_config",
                        "reason": f"demon:{boss_name}",
                    })
        return plans

    # 4. BondlingFairyland: search_switch & class-specific switch
    if task_key == "bondling_fairyland":
        bss = getattr(task_cfg, "bondling_switch_soul", None)
        bc = getattr(task_cfg, "bondling_config", None)
        if bss is not None and bool(getattr(bss, "enable", False)):
            bmode = str(getattr(getattr(bc, "bondling_mode", None), "value", getattr(bc, "bondling_mode", "")) or "")
            bcls = str(getattr(getattr(bc, "bondling_stone_class", None), "value", getattr(bc, "bondling_stone_class", "")) or "")
            ustatus = str(getattr(getattr(bc, "user_status", None), "value", getattr(bc, "user_status", "")) or "")
            if "只刷探查" in bmode:
                spec = _parse_soul_spec(getattr(bss, "search_switch", ""))
                if spec is not None:
                    _add({
                        "enabled": True,
                        "mode": spec[0],
                        "group": spec[1],
                        "team": spec[2],
                        "group_key": "bondling_switch_soul",
                        "reason": "bondling_search",
                    })
            else:
                cls_field = _BONDLING_CLASS_SWITCH_FIELD.get(bcls)
                if cls_field:
                    spec = _parse_soul_spec(getattr(bss, cls_field, ""))
                    if spec is not None:
                        _add({
                            "enabled": True,
                            "mode": spec[0],
                            "group": spec[1],
                            "team": spec[2],
                            "group_key": "bondling_switch_soul",
                            "reason": f"bondling_class:{bcls}",
                        })
                if bool(getattr(bc, "bondling_search_enable", False)) and ustatus == "alone":
                    spec = _parse_soul_spec(getattr(bss, "search_switch", ""))
                    if spec is not None:
                        _add({
                            "enabled": True,
                            "mode": spec[0],
                            "group": spec[1],
                            "team": spec[2],
                            "group_key": "bondling_switch_soul",
                            "reason": "bondling_search",
                        })
        return plans

    # 5. Dokan: member switch soul (primary before entering), fallback to owner
    if task_key == "dokan":
        for attr in ("dokan_member_switch_soul", "dokan_owner_switch_soul"):
            found = _plans_from_standard_switch_group(getattr(task_cfg, attr, None), attr)
            if found:
                for p in found:
                    _add(p)
                break
        return plans

    # 6. Hunt: Mon-Thu Kirin vs Fri-Sun Netherworld
    if task_key == "hunt":
        hc = getattr(task_cfg, "hunt_config", None)
        if hc is not None:
            wd = (now or datetime.now()).weekday()
            field = "kirin_group_team" if wd <= 3 else "netherworld_group_team"
            spec = _parse_soul_spec(getattr(hc, field, ""))
            if spec is not None:
                _add({
                    "enabled": True,
                    "mode": spec[0],
                    "group": spec[1],
                    "team": spec[2],
                    "group_key": "hunt_config",
                    "reason": f"hunt:{field}",
                })
        return plans

    # 7. Standard switch_soul / switch_soul_config / switch_soul_config_1 / pk_switch_soul_conf
    for attr in ("switch_soul", "switch_soul_config", "switch_soul_config_1", "switch_soul_config_2", "pk_switch_soul_conf"):
        for p in _plans_from_standard_switch_group(getattr(task_cfg, attr, None), attr):
            _add(p)
    return plans


def resolve_task_switch_soul_plan(
    task: str,
    config_obj: Any,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Backwards-compatible single-plan wrapper over resolve_task_switch_soul_plans."""
    plans = resolve_task_switch_soul_plans(task, config_obj, now=now)
    return plans[0] if plans else None


_BUFF_ORDER: tuple[str, ...] = ("awake", "soul", "gold_50", "gold_100", "exp_50", "exp_100")


def resolve_task_buff_plan(
    task: str,
    config_obj: Any,
) -> list[str]:
    """Resolve ordered OAS GeneralBuff actions configured for a task.

    Returns a deduplicated list in top-to-bottom drawer order from:
    ``("awake", "soul", "gold_50", "gold_100", "exp_50", "exp_100")``.
    """
    if config_obj is None:
        return []
    root = getattr(config_obj, "model", config_obj)
    task_key = _to_underscore(task)
    task_cfg = getattr(root, task_key, None)
    if task_cfg is None:
        task_cfg = getattr(config_obj, task_key, None)
    if task_cfg is None:
        return []

    wanted: set[str] = set()

    def _collect_standard_clicks(grp: Any, *, require_enable: bool = False) -> None:
        if grp is None:
            return
        if require_enable and not bool(getattr(grp, "buff_enable", False)):
            return
        for field_name, buff_name in (
            ("buff_awake_click", "awake"),
            ("buff_soul_click", "soul"),
            ("buff_gold_50_click", "gold_50"),
            ("buff_gold_100_click", "gold_100"),
            ("buff_exp_50_click", "exp_50"),
            ("buff_exp_100_click", "exp_100"),
        ):
            if bool(getattr(grp, field_name, False)):
                wanted.add(buff_name)

    if task_key == "exploration":
        _collect_standard_clicks(getattr(task_cfg, "exploration_config", None))
    elif task_key == "orochi":
        oc = getattr(task_cfg, "orochi_config", None)
        if oc is not None and bool(getattr(oc, "soul_buff_enable", False)):
            wanted.add("soul")
    elif task_key == "evo_zone":
        ec = getattr(task_cfg, "evo_zone_config", None)
        if ec is not None and bool(getattr(ec, "soul_buff_enable", False)):
            wanted.add("awake")
    elif task_key == "experience_youkai":
        _collect_standard_clicks(getattr(task_cfg, "experience_youkai", None))
    elif task_key == "gold_youkai":
        _collect_standard_clicks(getattr(task_cfg, "gold_youkai", None))
    elif task_key == "nian":
        _collect_standard_clicks(getattr(task_cfg, "nian_config", None))
    elif task_key == "tako":
        _collect_standard_clicks(getattr(task_cfg, "tako_config", None))
    elif task_key == "sougenbi":
        _collect_standard_clicks(getattr(task_cfg, "sougenbi_config", None), require_enable=True)
    elif task_key == "hero_test":
        hc = getattr(task_cfg, "herotest", None)
        if hc is not None:
            if bool(getattr(hc, "exp_50_buff_enable_help", False)):
                wanted.add("exp_50")
            if bool(getattr(hc, "exp_100_buff_enable_help", False)):
                wanted.add("exp_100")
    elif task_key == "secret":
        sc = getattr(task_cfg, "secret_config", None)
        if sc is not None:
            if bool(getattr(sc, "secret_gold_50", False)):
                wanted.add("gold_50")
            if bool(getattr(sc, "secret_gold_100", False)):
                wanted.add("gold_100")

    return [b for b in _BUFF_ORDER if b in wanted]


def apply_task_buffs(
    task_runner: Any,
    buffs: list[str],
    *,
    is_open: bool = True,
    goto_main: bool = True,
) -> dict[str, Any]:
    """Open or close OAS GeneralBuff switches on courtyard using task_runner."""
    action = "open" if is_open else "close"
    ordered = [b for b in _BUFF_ORDER if b in set(buffs or [])]
    if not ordered:
        return {"ok": True, "action": action, "buffs": [], "applied": [], "failed": [], "error": None}
    if task_runner is None:
        return {"ok": False, "action": action, "buffs": ordered, "applied": [], "failed": list(ordered), "error": "missing_runner"}

    buff_obj = task_runner
    if not (callable(getattr(buff_obj, "open_buff", None)) and callable(getattr(buff_obj, "close_buff", None))):
        cfg = getattr(task_runner, "config", None)
        dev = getattr(task_runner, "device", None)
        if cfg is None or dev is None:
            return {
                "ok": False,
                "action": action,
                "buffs": ordered,
                "applied": [],
                "failed": list(ordered),
                "error": "missing_general_buff_interface",
            }
        from tasks.Component.GeneralBuff.general_buff import GeneralBuff
        buff_obj = GeneralBuff(cfg, dev)

    dev = getattr(task_runner, "device", None)
    if dev is not None:
        for rst in ("click_record_clear", "stuck_record_clear"):
            fn = getattr(dev, rst, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    if goto_main:
        goto_fn = getattr(task_runner, "goto_page", None) or getattr(task_runner, "ui_goto", None)
        if callable(goto_fn):
            try:
                from tasks.GameUi.page import page_main as _oas_page_main
            except Exception:
                _oas_page_main = "page_main"
            try:
                goto_fn(_oas_page_main)
            except Exception:
                pass

    applied: list[str] = []
    failed: list[str] = []
    panel_opened = False
    error: str | None = None
    try:
        buff_obj.open_buff()
        panel_opened = True
        for name in ordered:
            fn = getattr(buff_obj, name, None)
            if not callable(fn):
                failed.append(name)
                continue
            try:
                res = fn(is_open=is_open)
                if res is False or res is None:
                    failed.append(name)
                else:
                    applied.append(name)
            except Exception as exc:
                failed.append(name)
                error = error or f"{name}:{type(exc).__name__}:{exc}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        for name in ordered:
            if name not in applied and name not in failed:
                failed.append(name)
    finally:
        if panel_opened:
            try:
                buff_obj.close_buff()
            except Exception as exc:
                error = error or f"close_buff:{type(exc).__name__}:{exc}"
        if dev is not None:
            for rst in ("click_record_clear", "stuck_record_clear"):
                fn = getattr(dev, rst, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass

    return {
        "ok": bool(panel_opened and not failed and error is None),
        "action": action,
        "buffs": ordered,
        "applied": applied,
        "failed": failed,
        "error": error,
    }


def format_active_task_config_prompt(
    task: str,
    config_obj: Any,
    oas_repo: str | Path | None = None,
) -> str:
    """Format a compact Chinese summary of the user's OAS task config for LLM teacher guidance."""
    if config_obj is None:
        return ""
    repo = _resolve_oas_repo(oas_repo)
    i18n = _load_i18n(str(repo.resolve()))
    root = getattr(config_obj, "model", config_obj)
    task_key = _to_underscore(task)
    task_cfg = getattr(root, task_key, None)
    if task_cfg is None or not hasattr(task_cfg, "model_dump"):
        return ""

    try:
        dump = task_cfg.model_dump(mode="json")
    except Exception:
        return ""
    if not isinstance(dump, dict):
        return ""

    parts: list[str] = []
    disabled_groups: list[str] = []
    is_multi_shop = task_key == "weekly_purchase"
    max_parts = 12 if is_multi_shop else 4
    for gkey, gval in dump.items():
        if gkey == "scheduler" or not isinstance(gval, dict):
            continue
        gtitle = _i18n_group_title(gkey, i18n)
        cat = _group_category(gkey, task_key)
        if cat == "switch_soul":
            if (
                not gval.get("enable")
                and not gval.get("enable_switch_by_name")
                and not gval.get("auto_switch_soul")
                and not any(k.startswith("enable_switch_") and bool(v) for k, v in gval.items())
            ):
                continue
        if is_multi_shop:
            if ("enable" in gval and not gval.get("enable")) or (
                gkey == "itachi_coin_shop" and not gval.get("itachi_coin_buy_jade")
            ):
                disabled_groups.append(gtitle)
                continue
        items: list[str] = []
        for k, v in gval.items():
            if v in (None, "", [], "-1,-1", "group,team"):
                continue
            if cat == "battle" and v is False:
                continue
            if is_multi_shop and v in (False, 0):
                continue
            if cat == "invite" and k == "friend_list" and not str(v).strip():
                continue
            label = _i18n_arg_label(k, None, i18n)
            if isinstance(v, bool):
                vtxt = "开" if v else "关"
            elif isinstance(v, list):
                vtxt = "/".join(_i18n_enum_label(x, i18n, arg_name=k) for x in v[:4])
            else:
                vtxt = _i18n_enum_label(v, i18n, arg_name=k)
            items.append(f"{label}={vtxt}")
            if len(items) >= 8:
                break
        if items:
            parts.append(f"{gtitle}({', '.join(items)})")
        if len(parts) >= max_parts:
            break
    if disabled_groups:
        parts.append(f"未启用(禁止进入)={' / '.join(disabled_groups)}")
    return "；".join(parts)


def resolve_chess_runtime_config(
    profile: str = "tomoe1",
    oas_repo: str | Path | None = None,
    *,
    lineup_override: str | None = None,
) -> dict[str, Any]:
    """Load validated ChessPro runtime config from config/{profile}.json with safe defaults."""
    from chess_pro.catalog import resolve_chess_runtime_config as _load_chess_cfg

    repo = _resolve_oas_repo(oas_repo)
    prof = _sanitize_profile(profile)
    with _FILE_LOCK:
        return _load_chess_cfg(profile=prof, oas_repo=repo, lineup_override=lineup_override)


def attach_routes(app, default_oas: Path | None = None) -> None:
    """Attach OAS task configuration endpoints to the FastAPI app."""

    @app.get("/tomoe-ai/oas/task-configs/summary")
    def oas_task_configs_summary(
        profile: str = Query(default="tomoe1"),
        oas: str | None = Query(default=None),
    ):
        try:
            return summarize_all_task_configs(profile=profile, oas_repo=oas or default_oas)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")

    @app.get("/tomoe-ai/tasks/{task}/config")
    def oas_task_config_get(
        task: str,
        profile: str = Query(default="tomoe1"),
        oas: str | None = Query(default=None),
    ):
        try:
            return get_task_config(task, profile=profile, oas_repo=oas or default_oas)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")

    @app.post("/tomoe-ai/tasks/{task}/config")
    def oas_task_config_save(
        task: str,
        body: dict,
        oas: str | None = Query(default=None),
    ):
        if not isinstance(body, dict):
            raise HTTPException(400, "body must be a JSON object")
        profile = str(body.get("profile") or body.get("config") or "tomoe1")
        try:
            return update_task_config(
                task,
                groups=body.get("groups"),
                updates=body.get("updates"),
                profile=profile,
                oas_repo=oas or default_oas,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")

    @app.post("/tomoe-ai/tasks/{task}/config/reset")
    def oas_task_config_reset(
        task: str,
        body: dict | None = None,
        profile: str = Query(default="tomoe1"),
        oas: str | None = Query(default=None),
    ):
        body = body or {}
        eff_profile = str(body.get("profile") or body.get("config") or profile or "tomoe1")
        group = body.get("group")
        try:
            return reset_task_config(
                task,
                profile=eff_profile,
                group=str(group) if group else None,
                oas_repo=oas or default_oas,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")
