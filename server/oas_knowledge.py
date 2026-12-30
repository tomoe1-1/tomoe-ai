"""OAS 离线知识提取器（AST 解析，零 OAS 进程依赖）。

用途：当某个任务缺少训练数据（NO_DATA / THIN / NEEDS_WORK）时，直接从本地
`oas_embedded/tasks`（或 `DEFAULT_OAS/tasks`）解析 OAS 是如何实现该任务的：
1. 全局与任务级页面跳转图：`page_a.connect(page_b, ActionAsset)` + BFS 最短导航边；
2. 任务入口页：`script_task.py` 中 `goto_page(page_xxx)` / `ui_goto(page_xxx)` 的目标页；
3. 任务专属资产：`tasks/<Task>/assets.py` 中的 `RuleImage`（名称、模板路径、ROI、阈值、说明）；
4. 任务执行步骤摘要：从 `script_task.py` 提取方法文档字符串与按序调用的 `I_*` 离散动作（自动经过
   `server.action_policy` 过滤充值/购买/抽卡等高危动作）；
5. 为「大模型教小模型」构造结构化的 `oas_guide_summary(task, current_page)` 与页面候选动作列表。
"""
from __future__ import annotations

import ast
import json
import os
import re
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from trace.task_names import task_name

try:
    from . import action_policy
    from .task_scope import ALLOWED_ACTIVITY_TASKS, is_task_allowed
except ImportError:
    import action_policy
    from task_scope import ALLOWED_ACTIVITY_TASKS, is_task_allowed

WORKSPACE = Path(__file__).resolve().parents[1]
EMBEDDED_OAS = WORKSPACE / "oas_embedded"
_ENV_OAS = os.environ.get("TOMOE_OAS_DIR", "").strip()
EXTERNAL_OAS = Path(_ENV_OAS) if _ENV_OAS else (
    EMBEDDED_OAS if (EMBEDDED_OAS / "tasks").is_dir() else Path(
        r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install"
    )
)

# 通用安全全局返回/关闭/战斗准备/结算动作（作为各页面兜底候选）
GLOBAL_SAFE_BY_PAGE: dict[str, tuple[str, ...]] = {
    "page_main": (
        "click:I_MAIN_GOTO_EXPLORATION",
        "click:I_MAIN_GOTO_TOWN",
        "click:I_MAIN_GOTO_GUILD",
        "click:I_MAIN_GOTO_DAILY",
        "click:I_ENTER_COURTYARD_AFFAIRS",
        "click:I_PET_HOUSE",
    ),
    "page_battle_prepare": (
        "click:I_PREPARE_HIGHLIGHT",
        "click:I_PREPARE_DARK",
        "click:GB_PREPARE_HIGHLIGHT",
    ),
    "page_battle": (
        "click:I_PREPARE_HIGHLIGHT",
        "click:I_UI_CANCEL",
        "click:I_FALSE",
    ),
    "page_battle_result": (
        "click:SETTLEMENT_RESULT_CONTINUE",
        "click:I_WIN",
        "click:I_DE_WIN",
        "click:I_REWARD",
        "click:C_UI_REWARD",
    ),
    "page_reward": (
        "click:SETTLEMENT_RESULT_CONTINUE",
        "click:I_UI_REWARD",
        "click:I_REWARD",
        "click:C_UI_REWARD",
    ),
}

COMMON_BACK_TARGETS = (
    "click:I_UI_BACK_YELLOW",
    "click:UI_UI_BACK_YELLOW",
    "click:I_UI_BACK_BLUE",
    "click:I_UI_BACK_RED",
    "click:UI_UI_BACK_RED",
    "click:I_UI_BACK_CIRCLE",
)

# 明确禁止进入的门户（限时活动 / 六道之门）
EXCLUDED_PORTAL_PAGES = frozenset({
    "page_activity",
    "page_act_list",
    "page_version_hub",
    "page_activity_map_home",
    "page_activity_stage",
    "page_version_trial",
    "page_six_gates",
})
EXCLUDED_PORTAL_ASSETS = frozenset({
    "I_MAIN_GOTO_ACTIVITY",
    "I_ACT_LIST_EXPAND",
    "I_EXPLORATION_TO_MOON_SEA",
    "I_EXPLORATION_TO_INCENSE_REALM",
    "I_EXPLORATION_TO_SEASONRIFT_FOREST",
    "I_EXPLORATION_TO_PURE_BUDDHA_REALM",
    "I_EXPLORATION_TO_MANTRA_TOWER",
    "I_EXPLORATION_TO_PEACOCK_KINGDOM",
})

# 部分任务直接从庭院/探索通过专属入口进入（未单独调用 goto_page）
FALLBACK_ENTRY_PAGES: dict[str, tuple[str, ...]] = {
    "WantedQuests": ("page_main",),
    "SoulsTidy": ("page_shikigami_records",),
    "KekkaiActivation": ("page_guild",),
    "KekkaiUtilize": ("page_guild",),
    "CollectiveMissions": ("page_shirin", "page_guild"),
    "GuildBanquet": ("page_guild",),
    "DemonRetreat": ("page_guild",),
    "Dokan": ("page_dokan_map", "page_dokan", "page_guild"),
    "GoldYoukai": ("page_exploration",),
    "ExperienceYoukai": ("page_exploration",),
    "Nian": ("page_exploration",),
    "Tako": ("page_exploration",),
    "Sougenbi": ("page_soul_zones",),
    "Orochi": ("page_soul_zones",),
    "FallenSun": ("page_soul_zones",),
    "EternitySea": ("page_soul_zones",),
    "OtherWorldTwilight": ("page_owt", "page_demon_encounter"),
    "TrueOrochi": ("page_orochi", "page_soul_zones"),
    "EvoZone": ("page_awake_zones",),
    "GoryouRealm": ("page_goryou_realm",),
    "BondlingFairyland": ("page_bondling_fairyland",),
    "Exploration": ("page_exploration",),
    "AreaBoss": ("page_area_boss",),
    "Secret": ("page_secret_zones",),
    "Delegation": ("page_delegation",),
    "HeroTest": ("page_hero_test",),
    "RealmRaid": ("page_realm_raid",),
    "RyouToppa": ("page_kekkai_toppa", "page_realm_raid"),
    "DemonEncounter": ("page_demon_encounter",),
    "Hunt": ("page_hunt",),
    "Duel": ("page_duel",),
    "DraftDuel": ("page_draft_duel",),
    "Hyakkiyakou": ("page_hyakkiyakou",),
    "Chess": ("page_chess",),
    "Pets": ("page_pet",),
    "DailyTrifles": ("page_main", "page_courtyard_affairs", "page_daily"),
    "TalismanPass": ("page_daily",),
    "WeeklyTrifles": ("page_guild", "page_main"),
    "WeeklyPurchase": ("page_summon",),
    "MysteryShop": ("page_mall",),
    "AbyssShadows": ("page_guild",),
    "FindJade": ("page_exploration", "page_main"),
    "MemoryScrolls": ("page_summon", "page_main"),
    "VersionActivity": (
        "page_version_activity_hub",
        "page_version_activity_explore",
        "page_version_activity_trial",
        "page_version_activity_map",
        "page_version_activity_event",
    ),
}


def resolve_oas_root(oas_repo: str | Path | None = None) -> Path:
    """优先使用显式传入且含 tasks/ 的目录，其次 oas_embedded，最后 DEFAULT_OAS。"""
    if oas_repo:
        p = Path(oas_repo)
        if (p / "tasks").is_dir():
            return p
    if (EMBEDDED_OAS / "tasks").is_dir():
        return EMBEDDED_OAS
    return EXTERNAL_OAS


def _safe_literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


@lru_cache(maxsize=2)
def _load_prebaked_bundle() -> dict:
    """Load pre-baked OAS knowledge JSON (used in zero-source compiled builds)."""
    p = WORKSPACE / "models" / "oas_knowledge_bundle.json"
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@lru_cache(maxsize=4)
def load_page_graph(oas_root_str: str) -> dict[str, list[dict]]:
    """解析 OAS GameUi/default_pages.py 与各任务 page.py 中的页面连接有向图。

    返回: {src_page: [{"dst": dst_page, "asset": "I_...", "owner": "GameUiAssets"}, ...]}
    """
    root = Path(oas_root_str)
    tasks_dir = root / "tasks"
    edges: dict[str, list[dict]] = {}
    if not tasks_dir.is_dir():
        return _load_prebaked_bundle().get("page_graph") or edges

    page_files = [tasks_dir / "GameUi" / "default_pages.py"]
    page_files.extend(sorted(tasks_dir.glob("*/page.py")))
    if not any(pf.is_file() for pf in page_files):
        return _load_prebaked_bundle().get("page_graph") or edges

    for pf in page_files:
        if not pf.is_file():
            continue
        try:
            tree = ast.parse(pf.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "connect"
                    and isinstance(func.value, ast.Name)):
                continue
            src = func.value.id
            if not node.args:
                continue
            dst_node = node.args[0]
            if not isinstance(dst_node, ast.Name):
                continue
            dst = dst_node.id
            act_node = node.args[1] if len(node.args) >= 2 else None
            if act_node is None:
                for kw in node.keywords:
                    if kw.arg == "action":
                        act_node = kw.value
                        break
            asset_name = None
            owner = None
            if isinstance(act_node, ast.Attribute) and isinstance(act_node.value, ast.Name):
                owner = act_node.value.id
                asset_name = act_node.attr
            elif isinstance(act_node, ast.Name) and act_node.id.startswith(("I_", "C_")):
                asset_name = act_node.id
            if not asset_name or not asset_name.startswith(("I_", "C_")):
                continue
            row = {"src": src, "dst": dst, "asset": asset_name, "owner": owner or ""}
            bucket = edges.setdefault(src, [])
            if row not in bucket:
                bucket.append(row)
    return edges


def shortest_page_route(current_page: str | None, target_pages: Iterable[str],
                        oas_repo: str | Path | None = None,
                        *, allow_activity_portals: bool = False) -> list[dict]:
    """在 OAS 页面图上 BFS 求 current_page 到任一 target_page 的最短转移边序列。"""
    if not current_page:
        return []
    targets = [p for p in target_pages if p]
    if not targets or current_page in targets:
        return []
    graph = load_page_graph(str(resolve_oas_root(oas_repo)))
    if current_page not in graph:
        return []
    target_set = set(targets)
    queue = deque([(current_page, [])])
    visited = {current_page}
    allowed_act_pages = frozenset({"page_act_list", "page_activity"}) if allow_activity_portals else frozenset()
    allowed_act_assets = frozenset({"I_ACT_LIST_EXPAND", "I_MAIN_GOTO_ACTIVITY"}) if allow_activity_portals else frozenset()
    while queue:
        node, path = queue.popleft()
        if len(path) >= 6:
            continue
        for edge in graph.get(node, ()):
            dst = edge["dst"]
            if (dst in EXCLUDED_PORTAL_PAGES and dst not in allowed_act_pages) or (
                edge["asset"] in EXCLUDED_PORTAL_ASSETS and edge["asset"] not in allowed_act_assets
            ):
                continue
            # 式神录/阴阳术是上下文返回的辅助页（点返回只能回到来源页），绝不可作为跨页中转虫洞
            if dst in ("page_shikigami_records", "page_onmyodo") and dst not in target_set:
                continue
            if node in ("page_shikigami_records", "page_onmyodo") and dst != "page_main":
                continue
            if action_policy.classify(edge["asset"]) == "deny":
                continue
            next_path = path + [edge]
            if dst in target_set:
                return next_path
            if dst not in visited:
                visited.add(dst)
                queue.append((dst, next_path))
    return []


@lru_cache(maxsize=128)
def parse_task_assets(oas_root_str: str, task: str) -> dict[str, dict]:
    """解析 tasks/<task>/assets.py 中的全部 RuleImage / RuleClick 定义。"""
    ap = Path(oas_root_str) / "tasks" / task / "assets.py"
    if not ap.is_file():
        return (_load_prebaked_bundle().get("task_assets") or {}).get(task) or {}
    text = ap.read_text(encoding="utf-8", errors="ignore")
    # 提取上方注释行用于辅助理解资产语义
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    out: dict[str, dict] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        fn = node.value.func
        fn_name = fn.id if isinstance(fn, ast.Name) else (
            fn.attr if isinstance(fn, ast.Attribute) else "")
        if fn_name not in ("RuleImage", "RuleClick", "RuleSwipe"):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            aid = target.id
            kw = {k.arg: _safe_literal(k.value) for k in node.value.keywords if k.arg}
            comment = ""
            lineno = getattr(node, "lineno", 0)
            for back in range(max(0, lineno - 3), max(0, lineno - 1)):
                s = lines[back].strip()
                if s.startswith("#"):
                    comment = s.lstrip("# ").strip()
            out[aid] = {
                "id": aid,
                "kind": fn_name,
                "file": kw.get("file"),
                "roi_front": kw.get("roi_front"),
                "roi_back": kw.get("roi_back"),
                "threshold": kw.get("threshold", 0.8),
                "description": kw.get("description") or comment,
                "safe_class": action_policy.classify(aid),
            }
    return out


@lru_cache(maxsize=128)
def extract_task_knowledge(task: str, oas_repo: str | Path | None = None) -> dict:
    """提取单个 OAS 任务的完整实现知识（入口页、动作流、安全资产、方法说明）。"""
    root = resolve_oas_root(oas_repo)
    tdir = root / "tasks" / task
    assets = parse_task_assets(str(root), task)

    entry_pages: list[str] = []
    ordered_actions: list[str] = []
    method_notes: list[str] = []

    uses_general_room = False
    if tdir.is_dir():
        py_files = sorted(p for p in tdir.rglob("*.py")
                          if p.name not in ("assets.py", "config.py", "__init__.py"))
        if not py_files:
            prebaked = (_load_prebaked_bundle().get("task_knowledge") or {}).get(task)
            if isinstance(prebaked, dict):
                return dict(prebaked)
        # 保证 script_task.py 最先解析
        py_files.sort(key=lambda p: (0 if p.name == "script_task.py" else 1, p.name))
        for pf in py_files:
            txt = pf.read_text(encoding="utf-8", errors="ignore")
            if "GeneralRoom" in txt:
                uses_general_room = True
            for m in re.finditer(
                r"(?:goto_page|ui_goto|ui_goto_page)\(\s*(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?(page_[a-zA-Z0-9_]+)",
                txt,
            ):
                pg = m.group(1)
                if pg not in ("page_main", "page_shikigami_records", "page_onmyodo", "page_mall_recommend") and pg not in entry_pages:
                    entry_pages.append(pg)
            for m in re.finditer(r"self\.(I_[A-Z0-9_]+)", txt):
                aid = m.group(1)
                # 排除纯检测锚点 I_CHECK_*（检测图标不可当按钮乱点）
                if aid.startswith("I_CHECK_"):
                    continue
                if action_policy.classify(aid) == "deny":
                    continue
                if aid not in ordered_actions:
                    ordered_actions.append(aid)
            try:
                tree = ast.parse(txt)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and not node.name.startswith("__"):
                        doc = ast.get_docstring(node) or ""
                        doc_first = doc.strip().splitlines()[0].strip() if doc.strip() else ""
                        if doc_first and len(method_notes) < 8:
                            method_notes.append(f"{node.name}: {doc_first[:60]}")
            except SyntaxError:
                pass

    if uses_general_room:
        for gr_aid in (
            "I_CREATE_ROOM",
            "I_CREATE_ENSURE",
            "I_CREATE_ENSURE_2",
            "I_ENSURE_PUBLIC_FALSE",
            "I_ENSURE_PUBLIC_FALSE_2",
            "I_GR_AUTO_MATCH",
            "I_GR_REFRESH",
            "I_FIRE",
        ):
            if gr_aid not in ordered_actions and action_policy.classify(gr_aid) != "deny":
                ordered_actions.append(gr_aid)

    for fb in FALLBACK_ENTRY_PAGES.get(task, ()):
        if fb not in entry_pages:
            entry_pages.append(fb)
    # 若已解析出明确子副本页（如 page_goryou_realm），剔除仅因返回路径引入的 page_exploration 避免在探索页误判已到达
    if (
        "page_exploration" in entry_pages
        and len(entry_pages) > 1
        and task not in ("Exploration", "GoldYoukai", "ExperienceYoukai", "Nian", "Tako", "FindJade")
    ):
        entry_pages = [p for p in entry_pages if p != "page_exploration"]
    if task == "Dokan" and any(p in entry_pages for p in ("page_dokan_map", "page_dokan")):
        entry_pages = [p for p in entry_pages if p != "page_guild"]
    if not entry_pages:
        entry_pages.append("page_main")

    safe_image_assets = [
        aid for aid, meta in assets.items()
        if meta["kind"] == "RuleImage"
        and not aid.startswith("I_CHECK_")
        and meta["safe_class"] != "deny"
    ]
    # 合并 script_task.py 中引用的顺序 + assets.py 剩余安全 RuleImage
    all_safe_actions: list[str] = []
    for aid in ordered_actions + safe_image_assets:
        if aid not in all_safe_actions and action_policy.classify(aid) != "deny":
            all_safe_actions.append(aid)

    return {
        "task": task,
        "name": task_name(task, root),
        "allowed": is_task_allowed(task, root),
        "oas_task_dir_exists": tdir.is_dir(),
        "entry_pages": entry_pages,
        "ordered_actions": [f"click:{a}" for a in all_safe_actions[:32]],
        "asset_descriptions": {
            f"click:{aid}": meta["description"]
            for aid, meta in assets.items()
            if meta.get("description") and meta["safe_class"] != "deny"
        },
        "method_notes": method_notes,
        "safe_asset_count": len(all_safe_actions),
    }


def candidate_labels_for_page(task: str, page: Optional[str],
                              oas_repo: str | Path | None = None) -> list[str]:
    """根据 OAS 页面图 + 任务知识，返回 `(task, page)` 下推荐的离散候选动作列表。"""
    if not task or not is_task_allowed(task, oas_repo):
        return []
    info = extract_task_knowledge(task, oas_repo)
    root = resolve_oas_root(oas_repo)
    graph = load_page_graph(str(root))
    out: list[str] = []

    allow_act = task in ALLOWED_ACTIVITY_TASKS
    allowed_act_assets = frozenset({"I_ACT_LIST_EXPAND", "I_MAIN_GOTO_ACTIVITY"}) if allow_act else frozenset()

    def add(lab: str):
        if not lab or not isinstance(lab, str):
            return
        norm = lab if ":" in lab else f"click:{lab}"
        bare = norm.split(":", 1)[-1]
        if bare in EXCLUDED_PORTAL_ASSETS and bare not in allowed_act_assets:
            return
        if action_policy.classify(norm) == "deny":
            return
        if norm not in out:
            out.append(norm)

    # 1. 战斗准备 / 结算页优先固定安全动作
    if page in ("page_battle_prepare", "page_battle", "page_battle_result", "page_reward"):
        for lab in GLOBAL_SAFE_BY_PAGE.get(page, ()):
            add(lab)
        for lab in info["ordered_actions"][:8]:
            if any(k in lab for k in ("PREPARE", "WIN", "REWARD", "CONTINUE", "SKIP")):
                add(lab)
        return out

    # 2. 若当前页还没到任务入口页，优先放 OAS 页面图的最短导航下一步！
    entry_pages = info["entry_pages"]
    if page and page not in entry_pages:
        route = shortest_page_route(page, entry_pages, root, allow_activity_portals=allow_act)
        if route:
            add(f"click:{route[0]['asset']}")
        elif allow_act and page == "page_main":
            add("click:I_VA_COURTYARD_ACTIVITY")
            add("click:I_ACT_LIST_EXPAND")

    # 3. 若已在任务入口页 / 子页面 / 未知页（或庭院直达型任务），加入任务专属 OAS 动作
    if page in entry_pages or page is None or page == "unknown" or "page_main" in entry_pages:
        for lab in info["ordered_actions"]:
            add(lab)

    # 4. 加入当前页面在 OAS 页面图上的合法出边（如返回上层、进入子页）
    if page and page in graph:
        for edge in graph[page]:
            add(f"click:{edge['asset']}")

    # 5. 任务核心动作兜底（有些子页面识别为通用页名时仍可点任务内按钮）
    for lab in info["ordered_actions"][:16]:
        add(lab)

    # 6. 非庭院页允许安全返回按钮兜底
    if page and page != "page_main":
        for lab in COMMON_BACK_TARGETS:
            add(lab)

    return out


def oas_guide_summary(task: str, current_page: Optional[str] = None,
                      oas_repo: str | Path | None = None) -> dict:
    """生成供大模型 Teacher 阅读的 OAS 做法结构化指南。"""
    info = extract_task_knowledge(task, oas_repo)
    entry_pages = info["entry_pages"]
    allow_act = task in ALLOWED_ACTIVITY_TASKS
    route = shortest_page_route(current_page, entry_pages, oas_repo, allow_activity_portals=allow_act) if current_page else []
    route_desc = " -> ".join(
        f"{e['src']} --(click:{e['asset']})--> {e['dst']}" for e in route
    )
    next_nav = f"click:{route[0]['asset']}" if route else None

    lines = [
        f"任务：{info['name']}（{task}）",
        f"OAS 目标入口页：{', '.join(entry_pages)}",
    ]
    if current_page:
        lines.append(f"当前识别页面：{current_page}")
    if route_desc:
        lines.append(f"OAS 页面导航路径：{route_desc}（推荐下一步：{next_nav}）")
    elif current_page and current_page in entry_pages:
        lines.append("当前已处于任务目标页，按 OAS 内部流程点击挑战/领取/确认或结算。")
    if info["ordered_actions"]:
        lines.append("OAS 脚本关键动作序列：" + " -> ".join(info["ordered_actions"][:12]))
    if info["method_notes"]:
        lines.append("OAS 逻辑要点：" + "；".join(info["method_notes"][:5]))
    if task == "AreaBoss":
        lines.append(
            "地域鬼王闭环要求：进入地域鬼王后打开筛选（热门/收藏）-> 选鬼王挑战 -> 准备页必须点击准备鼓（I_PREPARE_HIGHLIGHT）"
            " -> 等待战斗结束并完成结算领奖验收 -> 关闭鬼王详情（I_AB_CLOSE_RED） -> 从地域鬼王与探索逐级返回庭院（page_main），回到庭院后才算完成。"
        )
    if task == "WeeklyPurchase":
        lines.append(
            "每周购买闭环要求：必须严格按当前用户 weekly_purchase 配置中明确启用的商店模块执行，"
            "绝禁止进入未启用的商店（特别是千物宝箱 thousand_things.enable=关 时严禁进入珍旅居 page_travel / 千物宝库）；"
            "目标商品已售罄或已买完时立即关闭弹窗并退出到庭院（page_main），全部已启用模块执行完毕且回到庭院后才算完成。"
        )
    if task == "HeroTest":
        lines.append(
            "英杰试炼闭环要求：按配置 herotest.layer（鬼兵演武/兵藏秘境/传承试炼/梦虚秘境）切换对应英杰并进入模式页，"
            "按 limit_count、limit_time 与门票/满级状态连续挑战，战后祝福 4 选 1 弹窗先按 skill_mode 选卡再点确定，"
            "绝不可打 1 场或在挑战入口未消耗次数前草率退出，满足收尾条件后安全返回庭院（page_main）。"
        )
    if task == "VersionActivity":
        lines.append(
            "版本活动（倚梦飞行）闭环要求：从庭院右侧「活动」进入活动总览 -> 选择左侧「版本活动」并点击「前往活动」进入倚梦飞行主页；"
            "按用户勾选玩法依次执行「绮想之夜」（探索模式，进入后点击右下角「战斗」）与「安可合战」（战斗模式，返回主页进入后点击右下角「挑战」）；"
            "严禁点击商店/礼包/购买/勾玉补票按钮，达成设定次数、剩余次数为 0 或超时后安全逐级返回庭院（page_main）。"
        )
    lines.append("通用原则：遇准备页点准备鼓（I_PREPARE_HIGHLIGHT），遇结算/奖励页点继续领取，次数耗尽/已完成则安全返回庭院。")

    return {
        "task": task,
        "name": info["name"],
        "allowed": info["allowed"],
        "entry_pages": entry_pages,
        "current_page": current_page,
        "recommended_nav_action": next_nav,
        "route": route,
        "ordered_actions": info["ordered_actions"][:20],
        "method_notes": info["method_notes"],
        "summary_text": "\n".join(lines),
    }


def export_knowledge_bundle(oas_repo: str | Path | None = None) -> dict:
    """Pre-bake all OAS page graphs, task assets & task knowledge into one JSON
    bundle so zero-source compiled packages need zero ``.py`` files in oas_embedded."""
    root = resolve_oas_root(oas_repo)
    tasks_dir = root / "tasks"
    tasks = sorted(
        p.name for p in tasks_dir.iterdir()
        if p.is_dir() and p.name not in ("__pycache__", "Utils", "Component")
    ) if tasks_dir.is_dir() else []
    graph = load_page_graph(str(root))
    assets_map: dict[str, dict] = {}
    know_map: dict[str, dict] = {}
    for t in tasks:
        a = parse_task_assets(str(root), t)
        if a:
            assets_map[t] = a
        know_map[t] = extract_task_knowledge(t, root)
    return {
        "schema": "oas-knowledge-bundle-v1",
        "page_graph": graph,
        "task_assets": assets_map,
        "task_knowledge": know_map,
    }
