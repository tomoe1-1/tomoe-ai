"""OAS 任务分类 —— 与 OAS 配置菜单（module/config/config_menu.py）一致。

OAS 的任务面板按固定顺序分组：脚本 / 御魂副本 / 日常任务 / 肝帝专属 /
阴阳寮 / 每周任务 / 限时活动。本模块直接解析 OAS 的菜单定义，组名从
OAS 的 zh-CN 翻译表读取；OAS 目录不可用时退回内置快照。

OAS 菜单未收录的新任务（例如 OrochiMoans）归入「其他」，避免散落。
"""
from __future__ import annotations

import ast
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

# Ordered snapshot of OAS's config menu (2026-10-21).
_FALLBACK_MENU = (
    ("Script", ["Script", "GlobalGame", "Restart"]),
    ("Soul Zones", ["Orochi", "Sougenbi", "FallenSun", "EternitySea",
                    "SixRealms", "OtherWorldTwilight"]),
    ("Daily Task", ["DailyTrifles", "AreaBoss", "GoldYoukai",
                    "ExperienceYoukai", "Nian", "TalismanPass",
                    "DemonEncounter", "Pets", "SoulsTidy", "Delegation",
                    "WantedQuests", "Tako", "AutoCheckinBigGod"]),
    ("Liver Emperor Exclusive", ["BondlingFairyland", "EvoZone",
                                 "GoryouRealm", "Exploration", "Hyakkiyakou",
                                 "HeroTest", "FindJade", "MemoryScrolls"]),
    ("Guild", ["KekkaiUtilize", "KekkaiActivation", "RealmRaid", "RyouToppa",
               "Dokan", "CollectiveMissions", "Hunt", "AbyssShadows",
               "GuildBanquet", "DemonRetreat", "GuildActivityMonitor"]),
    ("Weekly Task", ["TrueOrochi", "WeeklyPurchase", "Secret",
                     "WeeklyTrifles", "MysteryShop", "Duel", "Chess",
                     "DraftDuel"]),
    ("Activity Task", ["VersionActivity", "Moonlight", "MomentActivity",
                       "ActivityShikigami", "MartialArts", "MetaDemon",
                       "FrogBoss", "FloatParade", "LBS", "Quiz", "KittyShop",
                       "DyeTrials", "GuguArtStudio"]),
)

_FALLBACK_NAMES = {
    "Script": "脚本",
    "Soul Zones": "御魂副本",
    "Daily Task": "日常任务",
    "Liver Emperor Exclusive": "肝帝专属",
    "Guild": "阴阳寮",
    "Weekly Task": "每周任务",
    "Activity Task": "限时活动",
}

OTHER = "其他"


@lru_cache(maxsize=4)
def _menu(oas_repo: str) -> tuple:
    """Parse ``self.menu["Group"] = [...]`` assignments from config_menu.py."""
    path = Path(oas_repo) / "module" / "config" / "config_menu.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return _FALLBACK_MENU

    items = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Subscript):
                continue
            try:
                key = ast.literal_eval(target.slice)
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if (isinstance(key, str) and isinstance(value, list)
                    and all(isinstance(x, str) for x in value)):
                items.append((key, value))
    return tuple(items) or _FALLBACK_MENU


@lru_cache(maxsize=4)
def _group_names(oas_repo: str) -> dict:
    path = Path(oas_repo) / "module" / "config" / "i18n" / "zh-CN.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def task_groups(oas_repo=None) -> list:
    """Ordered OAS groups: ``[{"key", "name", "tasks"}, ...]``."""
    repo = str(oas_repo or DEFAULT_OAS)
    names = dict(_FALLBACK_NAMES)
    names.update({k: v for k, v in _group_names(repo).items()
                  if isinstance(v, str)})
    skip = {"Overview", "TaskList", "Tools"}
    out = []
    for key, members in _menu(repo):
        if key in skip or not members:
            continue
        out.append({"key": key, "name": names.get(key, key),
                    "tasks": list(members)})
    return out


def group_rows(rows, oas_repo=None) -> list:
    """Bucket API task rows into OAS groups (first membership wins).

    Rows that OAS's menu does not cover are collected in a trailing
    「其他」 group so nothing is silently dropped.
    """
    groups = task_groups(oas_repo)
    by_task = {row["task"]: row for row in rows}
    seen = set()
    buckets = []
    for g in groups:
        picked = []
        for task in g["tasks"]:
            row = by_task.get(task)
            if row is not None and task not in seen:
                row["group"] = g["name"]
                picked.append(row)
                seen.add(task)
        if picked:
            buckets.append({"key": g["key"], "name": g["name"],
                            "tasks": picked})
    other = [row for row in rows if row["task"] not in seen]
    for row in other:
        row["group"] = OTHER
    if other:
        buckets.append({"key": "Other", "name": OTHER, "tasks": other})
    return buckets
