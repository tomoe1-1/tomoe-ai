"""任务准入范围策略（Task Scope Policy）。

用户明确规则：
- 不跑（明确禁用）：
  1. 限时活动（Activity Task 整组，如月华流光、超鬼王、对弈竞猜、当期爬塔等）
  2. 六道之门（SixRealms）
  3. 寮活动监控（GuildActivityMonitor）
  4. 非阴阳师常规界面/系统工具项（Script / GlobalGame / Restart / GameUi / GotoMain /
     Utils / Component / CustomTask / AutoStory / AutoCheckinBigGod）
- 可跑（其余全部 43 项常规任务）：
  - 若小模型已通过门禁（READY / PARTIAL），优先小模型直跑（未知页由 OAS + 大模型兜底）；
  - 若小模型缺数据或样本不足（NO_DATA / THIN / NEEDS_WORK），参考 OAS 页面图与规则知识，
    由大模型在当前画面可见安全离散候选中选动作教小模型，并将验证成功的轨迹归档回灌训练。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from trace.task_groups import task_groups
from trace.task_names import task_name

# 非业务任务或外部独立 APP / 教程辅助项（不属于阴阳师常规可跑任务）
SYSTEM_NON_TASKS = frozenset({
    "Script",
    "GlobalGame",
    "Restart",
    "GameUi",
    "GotoMain",
    "Utils",
    "Component",
    "CustomTask",
    "AutoStory",
    "AutoCheckinBigGod",
    "MetaDemonTicket",
})

# 用户明确启用并接入实机执行的当期限时活动白名单
ALLOWED_ACTIVITY_TASKS = frozenset({
    "VersionActivity",       # 版本活动（倚梦飞行：绮想之夜探索 / 安可合战战斗）
})

# 静态兜底的限时活动任务集合（同时会动态合并 OAS config_menu 中的 Activity Task 组）
STATIC_ACTIVITY_TASKS = frozenset({
    "Moonlight",
    "MomentActivity",
    "ActivityShikigami",
    "MartialArts",
    "MetaDemon",
    "MetaDemonTicket",
    "FrogBoss",
    "FloatParade",
    "LBS",
    "Quiz",
    "KittyShop",
    "DyeTrials",
    "GuguArtStudio",
})

# 用户点名不跑的单体任务
EXPLICIT_EXCLUDED_TASKS = frozenset({
    "SixRealms",             # 六道之门
    "GuildActivityMonitor",  # 寮活动监控
})

# 批量「将任务都跑一遍」时的推荐分组与优先顺序：
# 先清日常与寮福利 -> 再跑御魂/肝帝日常 -> 最后跑每周任务
GROUP_RUN_ORDER = (
    "Daily Task",
    "Guild",
    "Soul Zones",
    "Liver Emperor Exclusive",
    "Weekly Task",
    "Activity Task",
)

PRIORITY_FIRST = (
    "DailyTrifles",
    "KekkaiUtilize",
    "KekkaiActivation",
    "WantedQuests",
    "AreaBoss",
    "CollectiveMissions",
    "TalismanPass",
    "Pets",
    "GoldYoukai",
    "ExperienceYoukai",
    "Tako",
    "Nian",
    "Delegation",
    "DemonEncounter",
    "Hunt",
    "RealmRaid",
    "RyouToppa",
    "SoulsTidy",
)


def activity_group_tasks(oas_repo: str | Path | None = None) -> set[str]:
    """返回 OAS 菜单中归属「限时活动 (Activity Task)」的全部任务 ID。"""
    out = set(STATIC_ACTIVITY_TASKS)
    try:
        for g in task_groups(oas_repo):
            if g.get("key") == "Activity Task" or g.get("name") == "限时活动":
                out.update(str(t) for t in (g.get("tasks") or []) if t)
    except Exception:
        pass
    return out


def exclusion_reason(task: str, oas_repo: str | Path | None = None) -> str | None:
    """若任务按策略不跑，返回中文排除原因；允许运行则返回 None。"""
    if not task or not isinstance(task, str):
        return "无效任务标识"
    if task in ALLOWED_ACTIVITY_TASKS:
        return None
    if task == "SixRealms":
        return "按策略排除：六道之门不跑"
    if task == "GuildActivityMonitor":
        return "按策略排除：寮活动监控任务不跑"
    if task in activity_group_tasks(oas_repo):
        return "按策略排除：限时活动任务不跑"
    if task in SYSTEM_NON_TASKS:
        return "系统配置或外部辅助项，不纳入常规任务执行"
    return None


def is_task_allowed(task: str, oas_repo: str | Path | None = None) -> bool:
    """任务是否在用户允许运行的范围内。"""
    return exclusion_reason(task, oas_repo) is None


def execution_strategy(task: str, verdict: str | None,
                       oas_repo: str | Path | None = None) -> dict:
    """返回任务的准入结论、执行驱动模式与说明文案。"""
    reason = exclusion_reason(task, oas_repo)
    if reason is not None:
        return {
            "supported": False,
            "excluded": True,
            "execution_mode": "excluded",
            "support_note": reason,
        }
    v = (verdict or "NO_DATA").upper()
    if v in ("READY", "PARTIAL"):
        return {
            "supported": True,
            "excluded": False,
            "execution_mode": "small_model_with_teacher_fallback",
            "support_note": f"小模型已认证（{v}），优先本地小模型执行，未知界面由 OAS 知识 + 大模型兜底",
        }
    return {
        "supported": True,
        "excluded": False,
        "execution_mode": "oas_teacher_distill",
        "support_note": (
            f"当前小模型数据状态为 {v}：参考 OAS 规则与页面导航图，"
            "由大模型在可见安全候选中选动作带教执行，成功步骤自动归档蒸馏给小模型"
        ),
    }


def order_runnable_tasks(tasks: Iterable[str],
                         oas_repo: str | Path | None = None) -> list[str]:
    """对可运行任务按「优先日常 -> 分组顺序」稳定排序。"""
    task_list = [t for t in tasks if is_task_allowed(t, oas_repo)]
    group_index: dict[str, tuple[int, int]] = {}
    try:
        groups = task_groups(oas_repo)
        key_rank = {k: i for i, k in enumerate(GROUP_RUN_ORDER)}
        for g in groups:
            gr = key_rank.get(g.get("key"), len(GROUP_RUN_ORDER))
            for idx, t in enumerate(g.get("tasks") or []):
                group_index.setdefault(t, (gr, idx))
    except Exception:
        pass
    pri_rank = {t: i for i, t in enumerate(PRIORITY_FIRST)}

    def sort_key(t: str):
        if t in pri_rank:
            return (0, pri_rank[t], 0, t)
        gr, idx = group_index.get(t, (99, 999))
        return (1, gr, idx, t)

    seen = set()
    unique = []
    for t in task_list:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    unique.sort(key=sort_key)
    return unique


def build_native_tasks_catalog(oas_repo: str | Path | None = None) -> list[dict]:
    """生成完整的任务注册表项（含 43 项可跑常规任务 + 按策略标记排除的限时活动/六道/寮监控）。"""
    rows: list[dict] = []
    seen: set[str] = set()
    for g in task_groups(oas_repo):
        gkey = g.get("key")
        gname = g.get("name") or gkey
        if gkey in ("Script", "gamehelper"):
            continue
        for tid in (g.get("tasks") or []):
            if tid in SYSTEM_NON_TASKS or tid in seen:
                continue
            seen.add(tid)
            reason = exclusion_reason(tid, oas_repo)
            entry: dict = {
                "id": tid,
                "name": task_name(tid, oas_repo),
                "group": gname,
                "excluded": reason is not None,
            }
            if reason is not None:
                entry["exclude_reason"] = reason
                entry["depth"] = "excluded_by_policy"
            else:
                entry["depth"] = "oas_teacher_ready"
            rows.append(entry)
    return rows
