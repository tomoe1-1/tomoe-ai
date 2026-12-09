"""OAS 任务中文名映射 —— 模型、接口与报告的展示统一跟随 OAS。

数据来源（按优先级）：
1. ``<OAS>/module/config/i18n/zh-CN.json``  —— OAS 配置界面使用的中文名
2. ``<OAS>/assets/i18n/zh-CN.json``          —— 新增任务的补充中文名
3. 本文件的 ``_FALLBACK`` 快照               —— OAS 目录不可用时的后备

内部标签（日志解析、模型 label、API 路由参数）仍保留英文命令名，
展示层通过 :func:`task_name` / :func:`localize_label` 转成 OAS 中文名。
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

_WORKSPACE = Path(__file__).resolve().parents[1]


def _resolve_default_oas() -> Path:
    env = os.environ.get("TOMOE_OAS_DIR", "").strip()
    if env:
        return Path(env)
    embedded = _WORKSPACE / "oas_embedded"
    if (embedded / "module" / "config").is_dir():
        return embedded
    legacy = Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install")
    return legacy if legacy.is_dir() else embedded


DEFAULT_OAS = _resolve_default_oas()

_OAS_I18N_FILES = (
    Path("module") / "config" / "i18n" / "zh-CN.json",
    Path("assets") / "i18n" / "zh-CN.json",
)

# Snapshot of the OAS task table (2026-10-21). Keys are OAS command names.
_FALLBACK = {
    "AbyssShadows": "狭间暗域",
    "ActivityShikigami": "当期爬塔",
    "AreaBoss": "地域鬼王",
    "AutoCheckinBigGod": "大神签到",
    "BondlingFairyland": "契灵之境",
    "Chess": "百鬼棋局",
    "CollectiveMissions": "集体任务",
    "DailyTrifles": "每日琐事",
    "Delegation": "式神委派",
    "DemonEncounter": "逢魔之时",
    "DemonRetreat": "首领退治",
    "Dokan": "道馆",
    "DraftDuel": "协同对弈",
    "Duel": "斗技",
    "DyeTrials": "灵染试炼",
    "EternitySea": "永生之海",
    "EvoZone": "觉醒副本",
    "ExperienceYoukai": "经验妖怪",
    "Exploration": "探索",
    "FallenSun": "日轮之陨",
    "FindJade": "寻找协作任务",
    "FloatParade": "花车巡游",
    "FrogBoss": "对弈竞猜",
    "GlobalGame": "全局配置",
    "GoldYoukai": "金币妖怪",
    "GoryouRealm": "御灵之境",
    "GuguArtStudio": "呱呱画室",
    "GuildActivityMonitor": "寮活动监控",
    "GuildBanquet": "寮宴会",
    "HeroTest": "英杰试炼",
    "Hunt": "狩猎战",
    "Hyakkiyakou": "百鬼夜行",
    "KekkaiActivation": "结界挂卡",
    "KekkaiUtilize": "结界蹭卡",
    "KittyShop": "猫咪铺子",
    "LBS": "LBS鬼王",
    "MartialArts": "武道大会",
    "MemoryScrolls": "绘卷",
    "MetaDemon": "超鬼王",
    "MomentActivity": "拾此一瞬",
    "Moonlight": "月华流光",
    "MysteryShop": "神秘商店",
    "Nian": "年兽",
    "Orochi": "八岐大蛇",
    "OrochiMoans": "御魂悲鸣",
    "OtherWorldTwilight": "彼世逢魔",
    "Pets": "小猫咪",
    "Quiz": "智力竞赛",
    "RealmRaid": "个人突破",
    "Restart": "重启",
    "RyouToppa": "寮突破",
    "Script": "脚本设置",
    "Secret": "秘闻副本",
    "SixRealms": "六道之门",
    "Sougenbi": "业原火",
    "SoulsTidy": "御魂整理",
    "Tako": "石距",
    "TalismanPass": "花合战",
    "TrueOrochi": "真八岐大蛇",
    "VersionActivity": "版本活动",
    "WantedQuests": "悬赏封印",
    "WeeklyPurchase": "每周购买",
    "WeeklyTrifles": "每周琐事",
}


@lru_cache(maxsize=8)
def _oas_names(oas_repo: str) -> dict:
    """Read the task-name entries from OAS's own i18n tables."""
    names = {}
    repo = Path(oas_repo)
    for rel in _OAS_I18N_FILES:
        path = repo / rel
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                names.setdefault(key, value.strip())
    return names


def task_names(oas_repo=None) -> dict:
    """English OAS command name -> OAS Chinese display name."""
    names = dict(_FALLBACK)
    names.update(_oas_names(str(oas_repo or DEFAULT_OAS)))
    return names


def task_name(task: str, oas_repo=None) -> str:
    """Chinese display name for one OAS task; unknown names pass through."""
    if not task:
        return task
    return task_names(oas_repo).get(task, task)


def localize_label(label: str, sep: str = " · ", oas_repo=None) -> str:
    """Localise the task prefix of a ``Task|page`` model label."""
    if not label:
        return label
    head, sep_found, tail = label.partition("|")
    zh = task_name(head, oas_repo)
    return f"{zh}{sep}{tail}" if sep_found else zh
