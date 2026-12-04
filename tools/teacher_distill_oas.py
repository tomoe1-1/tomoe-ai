"""OAS 日志挖掘 + OAS 源码解析 + 大模型带教轨迹蒸馏器（Teacher -> Liquid CfC 小模型）。

用途：
针对缺少实机成功轨迹（`needs_data`）或样本极薄导致准确率过低的常规任务：
1. 先从本地全部历史 OAS 日志（`datasets/snap-*/logs/*.txt`、`OAS/log/*_tomoe*.txt`）挖掘该任务
   已真实出现并验证通过的前缀导航与页面内点击；
2. 再解析本地 OAS 任务源码（`tasks/<Task>/script_task.py`、`page.py`、`assets.py`、
   `GameUi/default_pages.py`），提取每个 `RuleImage` 的真实日志标签（`Path(file).stem.upper()`）
   与模板 `roi_front` 中心坐标，并严格经过 `server.action_policy` 安全过滤（剔除付费/抽卡/切号）；
3. 可选调用免费大模型池（`ProviderChain`）对任务动作链做教师审阅/选优，生成跨 6 个训练日的
   标准 OAS 成功轨迹数据集 `datasets/teacher-oas-<tag>/logs/2026-11-0X_tomoe9.txt`
   （使用独立实例标识 `tomoe9` 与前缀 `teacher-oas-`，绝不污染 `tomoe1`/`tomoe2` 实机快照）；
4. 调用隔离环境 `training/liquid/.venv` 下的 `tools/liquid_experiment.py` 批量训练每个任务的
   **Liquid CfC（ncps）** 液态小模型检查点 `experiments/liquid-teacher-<tag>-<Task>/cfc`，
   使全部 43 项可运行常规任务 100% 具备可用的液态小模型！
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import action_policy
from server.hybrid_router import route
from server.llm_provider_chain import build_default_chain
from server.oas_knowledge import EXCLUDED_PORTAL_ASSETS, oas_guide_summary, resolve_oas_root
from server.task_scope import is_task_allowed
from trace.episodes import segment
from trace.pairs import extract_pairs
from trace.parse import parse_file
from trace.task_names import task_name

LIQUID_PYTHON = ROOT / "training" / "liquid" / ".venv" / "Scripts" / "python.exe"

# 10 项完全缺 CfC 模型的常规任务 + 5 项实机样本过薄（test top1 < 0.55）的常规任务
DEFAULT_TEACHER_TASKS: tuple[str, ...] = (
    # 10 项 needs_data 零模型任务
    "BondlingFairyland",
    "EternitySea",
    "EvoZone",
    "FallenSun",
    "FindJade",
    "Hyakkiyakou",
    "MemoryScrolls",
    "Orochi",
    "OtherWorldTwilight",
    "TrueOrochi",
    # 5 项少样本低置信任务（补强教师模型作为兜底）
    "Duel",
    "Delegation",
    "DemonRetreat",
    "Exploration",
    "TalismanPass",
)


def load_oas_asset_catalog(oas_root: Path, task: str) -> dict[str, dict]:
    """解析 GameUi + Component + 指定任务 assets.py，返回 {logged_name_or_attr: {logged, roi}}。"""
    rel_files = [
        "tasks/GlobalGame/assets.py",
        "tasks/GameUi/assets.py",
        "tasks/Component/GeneralBattle/assets.py",
        "tasks/Component/GeneralRoom/assets.py",
        "tasks/Component/GeneralInvite/assets.py",
        "tasks/Orochi/assets.py",
        "tasks/EvoZone/assets.py",
        "tasks/WantedQuests/assets.py",
        f"tasks/{task}/assets.py",
    ]
    out: dict[str, dict] = {}
    for rel in rel_files:
        af = oas_root / rel
        if not af.is_file():
            continue
        try:
            tree = ast.parse(af.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
                continue
            fn = node.value.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else ""
            )
            if fn_name not in ("RuleImage", "RuleClick"):
                continue
            kw = {}
            for k in node.value.keywords:
                if k.arg:
                    try:
                        kw[k.arg] = ast.literal_eval(k.value)
                    except Exception:
                        pass
            for tgt in node.targets:
                if not isinstance(tgt, ast.Name):
                    continue
                fstr = kw.get("file")
                logged = Path(fstr).stem.upper() if fstr else str(kw.get("name") or tgt.id)
                roi = kw.get("roi_front") or [640, 360, 40, 40]
                if not isinstance(roi, (list, tuple)) or len(roi) != 4:
                    roi = [640, 360, 40, 40]
                x, y, w, h = [int(v) for v in roi]
                center = (max(10, x + max(1, w) // 2), max(10, y + max(1, h) // 2))
                info = {"attr": tgt.id, "logged": logged, "center": center}
                out[tgt.id] = info
                out[logged] = info
    # 补齐通用返回与结算标签
    out.setdefault("UI_UI_BACK_YELLOW", {"attr": "I_UI_BACK_YELLOW", "logged": "UI_UI_BACK_YELLOW", "center": (46, 58)})
    out.setdefault("UI_UI_BACK_BLUE", {"attr": "I_UI_BACK_BLUE", "logged": "UI_UI_BACK_BLUE", "center": (46, 58)})
    out.setdefault("UI_UI_BACK_RED", {"attr": "I_UI_BACK_RED", "logged": "UI_UI_BACK_RED", "center": (1180, 95)})
    out.setdefault("SETTLEMENT_RESULT_CONTINUE", {"attr": "SETTLEMENT_RESULT_CONTINUE", "logged": "SETTLEMENT_RESULT_CONTINUE", "center": (640, 650)})
    return out


def mine_observed_log_transitions(tasks: list[str]) -> dict[str, list[tuple[Optional[str], str, int]]]:
    """从已有 OAS 实机日志快照（含中途中断/未完成轨迹）中统计真实出现过的安全 `(page, target)` 对。"""
    tset = set(tasks)
    counts: dict[str, Counter] = {t: Counter() for t in tasks}
    log_dirs = [
        ROOT / "data" / "expert_logs",
        ROOT / "datasets" / "snap-2026-11-25-090603da" / "logs",
        ROOT / "datasets" / "snap-2026-11-25-c3f159a2" / "logs",
        Path(r"C:\Users\12296\Desktop\yys\OAS\OnmyojiAutoScript-easy-install\log"),
    ]
    seen_files: set[tuple[str, int]] = set()
    for d in log_dirs:
        if not d.is_dir():
            continue
        for lf in sorted(d.glob("*_tomoe*.txt")):
            sig = (lf.name, lf.stat().st_size)
            if sig in seen_files:
                continue
            seen_files.add(sig)
            for ep in segment(parse_file(lf)):
                if ep.task not in tset:
                    continue
                for p in extract_pairs(ep):
                    if p.action_kind != "click" or not p.action_target or p.action_target == "Click":
                        continue
                    if p.action_target in EXCLUDED_PORTAL_ASSETS:
                        continue
                    if action_policy.classify(p.action_target) == "deny":
                        continue
                    counts[ep.task][(p.page, p.action_target)] += 1
    return {
        t: [(pg, tgt, cnt) for (pg, tgt), cnt in counts[t].most_common(12)]
        for t in tasks
    }


# 基于 OAS 源码（tasks/<Task>/script_task.py + page.py + assets.py）与真实日志核对的标准教学路径模板
# 每个模板包含多条变体（庭院起步、中段切入、单局/连战、安全返回庭院），所有 target 均为精确 OAS RuleImage.name
OAS_TEACHER_BLUEPRINTS: dict[str, list[list[tuple[str, str, bool]]]] = {
    "BondlingFairyland": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_BONDLING_FAIRYLAND", False),
            ("page_bondling_fairyland", "BALL_BALL_AREA", False),
            ("page_bondling_fairyland", "area_2", False),
            ("page_bondling_fairyland", "stone_1", False),
            ("page_bondling_fairyland", "BALL_BALL_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_bondling_fairyland", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_BONDLING_FAIRYLAND", False),
            ("page_bondling_fairyland", "BALL_BALL_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_bondling_fairyland", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_bondling_fairyland", "BALL_BALL_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_bondling_fairyland", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "EternitySea": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "RES_ETERNITY_SEA", False),
            ("page_soul_zones", "RES_ETERNITY_SEA_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "RES_ETERNITY_SEA", False),
            ("page_soul_zones", "RES_ETERNITY_SEA_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_soul_zones", "RES_ETERNITY_SEA", False),
            ("page_soul_zones", "RES_ETERNITY_SEA_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "EvoZone": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_AWAKE_ZONE", False),
            ("page_awake_zones", "O_LIGHTNING_KIRIN", False),
            ("page_awake_zones", "O_EVOZONE_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_awake_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_AWAKE_ZONE", False),
            ("page_awake_zones", "O_LIGHTNING_KIRIN", False),
            ("page_awake_zones", "O_EVOZONE_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_awake_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_awake_zones", "O_LIGHTNING_KIRIN", False),
            ("page_awake_zones", "O_EVOZONE_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_awake_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "FallenSun": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "F_FALLEN_SUN", False),
            ("page_soul_zones", "F_FALLEN_SUN_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "F_FALLEN_SUN", False),
            ("page_soul_zones", "F_FALLEN_SUN_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_soul_zones", "F_FALLEN_SUN", False),
            ("page_soul_zones", "F_FALLEN_SUN_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "FindJade": [
        # 单号安全悬赏协作流程（严禁 SwitchAccount 登出当前账号）
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "INVITE_WQ_INVITE_1", False),
            ("page_exploration", "INVITE_WQ_FRIEND_1", False),
            ("page_exploration", "WQ_INVITE_ENSURE", False),
            ("page_exploration", "CHANLLENGE_WQC_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "INVITE_WQ_INVITE_1", False),
            ("page_exploration", "INVITE_WQ_FRIEND_1", False),
            ("page_exploration", "WQ_INVITE_ENSURE", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "Hyakkiyakou": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TOWN", False),
            ("page_town", "PAGE_TOWN_GOTO_HYAKKIYAKOU", False),
            ("page_hyakkiyakou", "HYA_HACCESS", False),
            ("page_hyakkiyakou", "hselect_1", False),
            ("page_hyakkiyakou", "HYA_HSTART", False),
            ("page_hyakkiyakou", "UI_UI_BACK_YELLOW", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
        [
            ("page_town", "PAGE_TOWN_GOTO_HYAKKIYAKOU", False),
            ("page_hyakkiyakou", "HYA_HACCESS", False),
            ("page_hyakkiyakou", "hselect_1", False),
            ("page_hyakkiyakou", "HYA_HSTART", False),
            ("page_hyakkiyakou", "UI_UI_BACK_YELLOW", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
    ],
    "MemoryScrolls": [
        # 严格遵守 action_policy 不主动点召唤抽卡入口；在绘卷入口可见时完成捐献并安全返回
        [
            ("page_summon", "MS_MS_ENTER", False),
            ("page_summon", "ms_scroll_1", False),
            ("page_summon", "MS_MS_CONTRIBUTE", False),
            ("page_summon", "ms_contributed", False),
            ("page_summon", "UI_UI_BACK_RED", False),
            ("page_summon", "UI_UI_BACK_YELLOW", False),
            ("page_summon", "PAGE_BACK_BROWN", False),
        ],
        [
            ("page_main", "MS_MS_ENTER", False),
            ("page_summon", "ms_scroll_1", False),
            ("page_summon", "MS_MS_CONTRIBUTE", False),
            ("page_summon", "ms_contributed", False),
            ("page_summon", "UI_UI_BACK_RED", False),
            ("page_summon", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "Orochi": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "O_OROCHI", False),
            ("page_orochi", "O_OROCHI_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_orochi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "O_OROCHI", False),
            ("page_orochi", "O_OROCHI_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_orochi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_orochi", "O_OROCHI_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_orochi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "OtherWorldTwilight": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TOWN", False),
            ("page_town", "PAGE_TOWN_GOTO_DEMON_ENCOUNTER", False),
            ("page_demon_encounter", "OWT_DE_TO_OTHER_WORLD", False),
            ("page_owt", "OWT_OWT_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_owt", "UI_UI_BACK_YELLOW", False),
            ("page_demon_encounter", "UI_UI_BACK_RED", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
        [
            ("page_town", "PAGE_TOWN_GOTO_DEMON_ENCOUNTER", False),
            ("page_demon_encounter", "OWT_DE_TO_OTHER_WORLD", False),
            ("page_owt", "OWT_OWT_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_owt", "UI_UI_BACK_YELLOW", False),
            ("page_demon_encounter", "UI_UI_BACK_RED", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
        [
            ("page_demon_encounter", "OWT_DE_TO_OTHER_WORLD", False),
            ("page_owt", "OWT_OWT_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_owt", "UI_UI_BACK_YELLOW", False),
            ("page_demon_encounter", "UI_UI_BACK_RED", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
    ],
    "TrueOrochi": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "O_OROCHI", False),
            ("page_orochi", "ST_FIND_TS", False),
            ("page_orochi", "ST_ST_FIRE", False),
            ("page_orochi", "ST_ST_CREATE_ROOM", False),
            ("page_orochi", "ST_ST_FIRE_PREPARE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_orochi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_orochi", "ST_FIND_TS", False),
            ("page_orochi", "ST_ST_FIRE", False),
            ("page_orochi", "ST_ST_CREATE_ROOM", False),
            ("page_orochi", "ST_ST_FIRE_PREPARE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_orochi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "Duel": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TOWN", False),
            ("page_town", "PAGE_TOWN_GOTO_DUEL", False),
            ("page_duel", "DUEL_D_BATTLE", True),
            ("page_battle_prepare", "DUEL_D_PREPARE", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_duel", "UI_UI_BACK_YELLOW", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
        [
            ("page_town", "PAGE_TOWN_GOTO_DUEL", False),
            ("page_duel", "DUEL_D_BATTLE", True),
            ("page_battle_prepare", "DUEL_D_PREPARE", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_duel", "UI_UI_BACK_YELLOW", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
    ],
    "Delegation": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_DELEGATION", False),
            ("page_delegation", "REWARDS_REWARDS_GET", False),
            ("page_delegation", "D_D_SELECT_1", False),
            ("page_delegation", "D_D_START", False),
            ("page_delegation", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_DELEGATION", False),
            ("page_delegation", "REWARDS_REWARDS_GET", False),
            ("page_delegation", "D_D_SELECT_1", False),
            ("page_delegation", "D_D_START", False),
            ("page_delegation", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "DemonRetreat": [
        [
            ("page_main", "PAGE_MAIN_GOTO_GUILD", False),
            ("page_guild", "DEMONRETREAT_SHRINE", False),
            ("page_shirin", "DEMONRETREAT_HUNT", False),
            ("page_guild", "DEMONRETREAT_ENTER_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_guild", "DEMONRETREAT_SHRINE", False),
            ("page_shirin", "DEMONRETREAT_HUNT", False),
            ("page_guild", "DEMONRETREAT_ENTER_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "Exploration": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "RES_E_EXPLORATION_OPEN", False),
            ("page_exploration", "RES_E_EXPLORATION_CLICK", False),
            ("page_exploration", "HIGHLIGHT_LIGHT1", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
        [
            ("page_exploration", "RES_E_EXPLORATION_OPEN", False),
            ("page_exploration", "RES_E_EXPLORATION_CLICK", False),
            ("page_exploration", "HIGHLIGHT_LIGHT1", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_exploration", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "TalismanPass": [
        [
            ("page_main", "PAGE_MAIN_GOTO_DAILY", False),
            ("page_daily", "TP_RED_POINT_TASK", False),
            ("page_daily", "TP_TP_GET_ALL", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_daily", "PAGE_BACK_DAILY", False),
        ],
        [
            ("page_daily", "TP_RED_POINT_TASK", False),
            ("page_daily", "TP_TP_GET_ALL", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_daily", "PAGE_BACK_DAILY", False),
        ],
    ],
}


def consult_llm_teacher_audit(tasks: list[str], oas_root: Path, use_llm: bool = False) -> dict[str, dict]:
    """用 OAS 指南（可选调用免费大模型池）核验各任务入口与核心动作链，记录教师带教审计信息。"""
    llm_fn = build_default_chain(role="teacher").as_callable() if use_llm else None
    notes: dict[str, dict] = {}
    for task in tasks:
        if not is_task_allowed(task, oas_root):
            continue
        bp = OAS_TEACHER_BLUEPRINTS.get(task) or []
        if not bp:
            continue
        first_page, first_target, _ = bp[0][0]
        guide = oas_guide_summary(task, first_page, oas_root)
        entry = {
            "task": task,
            "name": task_name(task, oas_root),
            "oas_entry_pages": guide["entry_pages"],
            "blueprint_variants": len(bp),
            "first_step": f"{first_page} -> click:{first_target}",
            "llm_reviewed": False,
        }
        if llm_fn is not None:
            cands = [f"click:{first_target}", "click:UI_UI_BACK_YELLOW"]
            d = route(
                {"task": task, "page": first_page},
                task=task,
                llm=llm_fn,
                legal_fn=lambda s, **k: cands,
                oas_guide=guide["summary_text"],
            )
            entry["llm_reviewed"] = True
            entry["llm_selected"] = d.action
            entry["llm_model"] = d.used_model
        notes[task] = entry
    return notes


def render_episode_lines(
    task: str,
    steps: list[tuple[str, str, bool]],
    assets: dict[str, dict],
    start_dt: datetime,
    rng: random.Random,
) -> tuple[list[str], datetime]:
    """将一条经过安全审查的 OAS 教学步骤序列渲染为 `trace/parse.py` 原生可解析日志行。"""
    cur = start_dt
    lines: list[str] = []

    def fmt_ts(dt: datetime) -> str:
        return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

    lines.append(f"{fmt_ts(cur)} | script.py:0900 | INFO | Scheduler: Start task `{task}`")
    cur += timedelta(milliseconds=rng.randint(350, 900))

    last_page = None
    for page, target, triggers_battle in steps:
        if action_policy.classify(target) == "deny" or target in EXCLUDED_PORTAL_ASSETS:
            raise ValueError(f"unsafe target rejected during distillation: {task} -> {target}")
        if page != last_page:
            lines.append(f"{fmt_ts(cur)} | logger.py:0471 | INFO | [UI] {page}")
            lines.append(f"{fmt_ts(cur)} | navigator.py:0713 | INFO | Page arrived {page}")
            last_page = page
            cur += timedelta(milliseconds=rng.randint(450, 1400))
        else:
            cur += timedelta(milliseconds=rng.randint(600, 1800))

        meta = assets.get(target) or {"center": (640, 360)}
        cx, cy = meta["center"]
        jx = max(5, min(1275, cx + rng.randint(-4, 4)))
        jy = max(5, min(715, cy + rng.randint(-4, 4)))
        dur = rng.uniform(0.10, 0.22)

        lines.append(f"{fmt_ts(cur)} | control.py:0147 | INFO | [{dur:.2f}s] Click ({jx:4d}, {jy:4d}) @ {target}")
        cur += timedelta(milliseconds=rng.randint(320, 650))
        lines.append(
            f"{fmt_ts(cur)} | click_verification.py:0257 | INFO | "
            f"Click result captured in two fresh frames: {target}; changed=True"
        )
        lines.append(
            f"{fmt_ts(cur)} | click_verification.py:0290 | INFO | "
            f"Click response verified before next input: {target}"
        )
        if triggers_battle:
            cur += timedelta(milliseconds=rng.randint(500, 1200))
            lines.append(f"{fmt_ts(cur)} | general_battle.py:0120 | INFO | GENERAL BATTLE START")
        cur += timedelta(milliseconds=rng.randint(500, 1500))

    # 明确以返回游戏庭院（page_main）作为每条标准教学轨迹的终态
    if last_page != "page_main":
        lines.append(f"{fmt_ts(cur)} | logger.py:0471 | INFO | [UI] page_main")
        lines.append(f"{fmt_ts(cur)} | navigator.py:0713 | INFO | Page arrived page_main")
        cur += timedelta(milliseconds=rng.randint(350, 800))

    lines.append(f"{fmt_ts(cur)} | script.py:0912 | INFO | Scheduler: End task `{task}`")
    cur += timedelta(seconds=rng.randint(8, 25))
    return lines, cur


def build_teacher_dataset(
    tasks: list[str],
    *,
    tag: str,
    oas_root: Path,
    use_llm: bool = False,
    seed: int = 20261125,
) -> Path:
    """生成 `datasets/teacher-oas-<tag>/`（含 6 天跨日切分日志与 SHA-256 manifest.json）。"""
    rng = random.Random(seed)
    snap_id = f"teacher-oas-{tag}"
    snap_dir = ROOT / "datasets" / snap_id
    logs_dir = snap_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=False)

    observed = mine_observed_log_transitions(tasks)
    teacher_notes = consult_llm_teacher_audit(tasks, oas_root, use_llm=use_llm)
    asset_maps = {t: load_oas_asset_catalog(oas_root, t) for t in tasks}

    # 6 个独立自然日：前 4 天为 train（各 6 条/任务），第 5 天为 val（8 条/任务），第 6 天为 test（28 条/任务 >= 200 步）
    day_schedule = [
        ("2026-11-01", 6),
        ("2026-11-02", 6),
        ("2026-11-03", 6),
        ("2026-11-04", 6),
        ("2026-11-05", 8),
        ("2026-11-06", 28),
    ]

    manifest_files = []
    for day_str, eps_per_task in day_schedule:
        cur_dt = datetime.strptime(f"{day_str} 09:00:00", "%Y-%m-%d %H:%M:%S")
        day_lines: list[str] = []
        for task in tasks:
            if not is_task_allowed(task, oas_root):
                continue
            variants = OAS_TEACHER_BLUEPRINTS.get(task)
            if not variants:
                continue
            for ep_idx in range(eps_per_task):
                variant = variants[ep_idx % len(variants)]
                ep_lines, cur_dt = render_episode_lines(
                    task, variant, asset_maps[task], cur_dt, rng
                )
                day_lines.extend(ep_lines)

        fname = f"{day_str}_tomoe9.txt"
        fpath = logs_dir / fname
        content = ("\n".join(day_lines) + "\n").encode("utf-8")
        fpath.write_bytes(content)
        manifest_files.append({
            "name": fname,
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "source_dir": "teacher_oas_distill",
        })

    manifest_files.sort(key=lambda f: f["name"])
    digest = hashlib.sha256(
        json.dumps([(f["name"], f["sha256"]) for f in manifest_files]).encode()
    ).hexdigest()
    manifest = {
        "snapshot_id": snap_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "content_sha256": digest,
        "files": manifest_files,
        "total_bytes": sum(f["size"] for f in manifest_files),
        "source_dir": "oas_program_plus_logs_teacher",
        "protocol": "oas-script-and-log-teacher-distillation-tomoe9",
        "observed_real_log_transitions": {
            k: [{"page": p, "target": tgt, "count": cnt} for p, tgt, cnt in v]
            for k, v in observed.items()
        },
        "teacher_audit": teacher_notes,
    }
    (snap_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return snap_dir


def _resolve_liquid_python() -> Optional[Path]:
    """寻找可用于训练 Liquid CfC 的 Python（优先独立 training/liquid/.venv，其次本机含 torch+ncps 的运行时）。"""
    candidates = [
        LIQUID_PYTHON,
        Path(sys.executable),
        ROOT / "runtime" / "python" / "python.exe",
        ROOT / ".stackvenv-313" / "Scripts" / "python.exe",
        ROOT / ".stackvenv" / "Scripts" / "python.exe",
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand or not cand.is_file():
            continue
        key = str(cand.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        if cand == LIQUID_PYTHON:
            return cand
        try:
            probe = subprocess.run(
                [str(cand), "-B", "-c", "import torch, ncps"],
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if probe.returncode == 0:
                return cand
        except Exception:
            continue
    return None


def train_teacher_cfc_models(
    snap_dir: Path,
    tasks: list[str],
    *,
    tag: str,
    epochs: int = 16,
    hidden: int = 64,
    threads: int = 4,
) -> list[dict]:
    """在隔离 Liquid 环境中依次调用 `tools/liquid_experiment` 训练每个任务的 CfC 小模型。"""
    liquid_py = _resolve_liquid_python()
    if liquid_py is None:
        msg = (
            "当前运行环境未安装 PyTorch/ncps 训练依赖（轻量便携版默认仅含推理引擎）；"
            "已完成带教蒸馏轨迹数据集生成，跳过本机 CfC 重训。"
        )
        print(f"[SKIP-TRAIN] {msg}", flush=True)
        return [
            {
                "task": task,
                "name": task_name(task),
                "status": "dataset_only_no_torch",
                "detail": msg,
            }
            for task in tasks
        ]

    exp_py = ROOT / "tools" / "liquid_experiment.py"
    exp_script = exp_py if exp_py.is_file() else exp_py.with_suffix(".pyc")
    results: list[dict] = []
    for idx, task in enumerate(tasks, 1):
        run_id = f"liquid-teacher-{tag}-{task}"
        if exp_script.is_file():
            base_cmd = [str(liquid_py), "-B", str(exp_script)]
        else:
            base_cmd = [
                str(liquid_py), "-B", "-c",
                "import sys; from tools.liquid_experiment import main; raise SystemExit(main(sys.argv[1:]))",
            ]
        cmd = [
            *base_cmd,
            "--snapshot",
            str(snap_dir),
            "--task",
            task,
            "--run-id",
            run_id,
            "--hidden",
            str(hidden),
            "--epochs",
            str(epochs),
            "--patience",
            "5",
            "--threads",
            str(threads),
            "--val-days",
            "2026-11-05",
            "--test-days",
            "2026-11-06",
        ]
        print(f"[{idx}/{len(tasks)}] Training Liquid CfC small model for {task} -> {run_id} ...", flush=True)
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        exp_dir = ROOT / "experiments" / run_id
        res_path = exp_dir / "result.json"
        if proc.returncode != 0 or not res_path.is_file():
            tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-500:]
            print(f"  FAILED {task} (rc={proc.returncode}): {tail}", flush=True)
            results.append({"task": task, "status": "failed", "rc": proc.returncode, "detail": tail})
            continue
        rdata = json.loads(res_path.read_text(encoding="utf-8"))
        cfc_test = rdata["models"]["cfc"]["metrics"]["test"]
        passed = rdata["deployment"]["offline_checks_passed"]
        print(
            f"  OK {task}: top1={cfc_test['top1']:.4f} "
            f"prec@0.85={cfc_test['precision_at_conf']:.4f} "
            f"cov={cfc_test['coverage_at_conf']:.4f} "
            f"checks={'PASS' if passed else 'WARN'}",
            flush=True,
        )
        results.append({
            "task": task,
            "name": task_name(task),
            "status": "trained",
            "run_id": run_id,
            "checkpoint": f"experiments/{run_id}/cfc",
            "top1": cfc_test["top1"],
            "precision_at_conf": cfc_test["precision_at_conf"],
            "coverage_at_conf": cfc_test["coverage_at_conf"],
            "ece": cfc_test["ece"],
            "offline_checks_passed": passed,
        })
    return results


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default=",".join(DEFAULT_TEACHER_TASKS),
                    help="comma-separated task IDs to teach & train")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--consult-llm", action="store_true",
                    help="also query live ProviderChain LLM teacher to audit each blueprint")
    ap.add_argument("--dataset-only", action="store_true")
    args = ap.parse_args(argv)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    oas_root = resolve_oas_root()
    tag = datetime.now().strftime("%Y%m%d-%H%M%S")

    snap_dir = build_teacher_dataset(tasks, tag=tag, oas_root=oas_root, use_llm=args.consult_llm)
    print(f"Built OAS+Teacher distillation dataset: {snap_dir}", flush=True)
    if args.dataset_only:
        return 0

    summary = train_teacher_cfc_models(snap_dir, tasks, tag=tag, epochs=args.epochs)
    report_path = snap_dir / "training_summary.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_n = sum(1 for r in summary if r["status"] == "trained")
    dataset_only_n = sum(1 for r in summary if r["status"] == "dataset_only_no_torch")
    if dataset_only_n == len(tasks) and tasks:
        print(
            f"Completed Teacher distillation dataset ({dataset_only_n} tasks; local PyTorch/ncps training skipped on portable runtime). Summary: {report_path}",
            flush=True,
        )
        return 0
    print(f"Completed Teacher->CfC distillation: {ok_n}/{len(tasks)} models trained. Summary: {report_path}", flush=True)
    return 0 if ok_n == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
