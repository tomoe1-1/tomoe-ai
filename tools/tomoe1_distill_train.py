"""专项训练 `tomoe1` 真机蒸馏 Liquid CfC（v3）候选权重（严格影子模式）。

输入来源：
- `data/expert_logs/*_tomoe1.txt`（实机验收期间自动归档的双帧验证有效点击日志）；
- OAS 任务源码与页面导航图（用于补全庭院出发前缀、安全动作蓝图与返回庭院 `page_main` 闭环，
  并过滤修复前产生的误判/徘徊点击）。

安全与隔离不变量：
- 严格只读/影子训练：绝不连接模拟器、绝不发送游戏点击（`execute=False`）；
- 绝不修改 `models/current.json`、`models/model_v2.*` 或 `models/cfc_selected.json`（`tomoe2` 索引）；
- 独立快照前缀 `datasets/tomoe1-distill-<tag>/` 与实例标签 `tomoe1distill`，绝不污染 `tomoe2` 归档隔离；
- 词表全量经过 `server.action_policy != "deny"` 与 `EXCLUDED_PORTAL_ASSETS` 审查；
- 训练产出登记至 [`models/cfc_tomoe1_distilled.json`](file:///f:/tomoe-ai/models/cfc_tomoe1_distilled.json)，
  供 `HybridTeacherPolicy(..., config_name="tomoe1")` 在无更高优先级 `cfc_selected.json` 时启用。
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")

from server import action_policy
from server.oas_knowledge import (
    EXCLUDED_PORTAL_ASSETS,
    extract_task_knowledge,
    resolve_oas_root,
    shortest_page_route,
)
from server.task_scope import is_task_allowed
from tools.teacher_distill_oas import (
    OAS_TEACHER_BLUEPRINTS,
    load_oas_asset_catalog,
    render_episode_lines,
)
from trace.episodes import segment
from trace.liquid_model import ShadowPolicy, load_checkpoint
from trace.pairs import extract_pairs
from trace.parse import parse_file
from trace.task_names import task_name

LIQUID_PYTHON = ROOT / "training" / "liquid" / ".venv" / "Scripts" / "python.exe"
EXPERT_LOG_DIR = ROOT / "data" / "expert_logs"
REGISTRY_OUT = ROOT / "models" / "cfc_tomoe1_distilled.json"

# 修复前已知误判或偏航的噪声点击（按 (task, target) 或 (task, page, target) 剔除，绝不喂给 CfC）
NOISE_TRANSITIONS: set[tuple[str, Optional[str], str]] = {
    ("FallenSun", "page_awake_zones", "UI_UI_BACK_YELLOW"),
    ("Orochi", "page_awake_zones", "UI_UI_BACK_YELLOW"),
    ("EternitySea", "page_awake_zones", "UI_UI_BACK_YELLOW"),
    ("OtherWorldTwilight", "page_town", "PAGE_TOWN_GOTO_HUNT"),
    ("OtherWorldTwilight", "page_hunt_kirin", "UI_UI_BACK_YELLOW"),
    ("OtherWorldTwilight", "page_demon_encounter", "OWT_OWT_CHECK_MAP"),
    ("Chess", "page_town", "PAGE_TOWN_GOTO_HYAKKIYAKOU"),
    ("Chess", "page_town", "UI_UI_BACK_RED"),
    ("Chess", "page_town", "PAGE_TOWN_GOTO_MAIN"),
    ("MysteryShop", "page_main", "PAGE_MAIN_GOTO_TOWN"),
    ("MysteryShop", "page_town", "PAGE_TOWN_GOTO_HYAKKIYAKOU"),
    ("MysteryShop", "page_town", "UI_UI_BACK_RED"),
    ("MysteryShop", "page_town", "PAGE_TOWN_GOTO_MAIN"),
    ("MysteryShop", "page_main", "PAGE_MAIN_GOTO_FRIENDS"),
    ("MysteryShop", "page_friends", "UI_UI_BACK_RED"),
    ("WeeklyTrifles", "page_guild", "WT_WT_FOLD_WINDOW"),
    ("WeeklyTrifles", "page_guild", "I_WT_FOLD_WINDOW"),
    ("Pets", "page_main", "PAGE_MAIN_GOTO_SHIKIGAMI_RECORDS"),
    ("Pets", "page_shikigami_records", "UI_UI_BACK_YELLOW"),
    ("FindJade", "page_exploration", "PAGE_EXPLORATION_GOTO_DELEGATION"),
    ("FindJade", "page_delegation", "UI_UI_BACK_YELLOW"),
    ("FindJade", "page_exploration", "PAGE_EXPLORATION_GOTO_HERO_TEST"),
    ("Exploration", "page_exploration", "UI_UI_BACK_YELLOW"),
    ("DemonRetreat", "page_guild", "DEMONRETREAT_DEMON_BACK_CHECK"),
}

# 补全 OAS_TEACHER_BLUEPRINTS 未显式列出的其余常规任务安全蓝图（均以回庭院 page_main 收尾）
EXTRA_BLUEPRINTS: dict[str, list[list[tuple[str, str, bool]]]] = {
    "Pets": [
        [
            ("page_main", "PET_PET_HOUSE", False),
            ("page_pet", "PET_PET_FEAST", False),
            ("page_pet", "PET_PET_FEED", False),
            ("page_pet", "UI_UI_BACK_CIRCLE", False),
        ],
        [
            ("page_pet", "PET_PET_FEAST", False),
            ("page_pet", "PET_PET_FEED", False),
            ("page_pet", "UI_UI_BACK_CIRCLE", False),
        ],
    ],
    "DailyTrifles": [
        [
            ("page_main", "PAGE_MAIN_GOTO_COURTYARD_AFFAIRS", False),
            ("page_courtyard_affairs", "DT_ENTER_DAILY", False),
            ("page_courtyard_affairs", "UI_UI_BACK_RED", False),
        ],
        [
            ("page_courtyard_affairs", "DT_ENTER_DAILY", False),
            ("page_courtyard_affairs", "UI_UI_BACK_RED", False),
        ],
    ],
    "WantedQuests": [
        [
            ("page_main", "WQ_WQ_SEAL", False),
            ("page_wanted", "WQ_TRACE_ENABLE", False),
            ("page_wanted", "UI_UI_BACK_RED", False),
        ],
        [
            ("page_wanted", "WQ_TRACE_ENABLE", False),
            ("page_wanted", "UI_UI_BACK_RED", False),
        ],
    ],
    "SoulsTidy": [
        [
            ("page_main", "PAGE_MAIN_GOTO_SHIKIGAMI_RECORDS", False),
            ("page_shikigami_records", "ST_ST_REPLACE", False),
            ("page_souls", "ST_ST_TIDY", False),
            ("page_souls", "UI_UI_BACK_YELLOW", False),
            ("page_shikigami_records", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_shikigami_records", "ST_ST_REPLACE", False),
            ("page_souls", "ST_ST_TIDY", False),
            ("page_souls", "UI_UI_BACK_YELLOW", False),
            ("page_shikigami_records", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "WeeklyTrifles": [
        [
            ("page_main", "PAGE_MAIN_GOTO_GUILD", False),
            ("page_guild", "WT_WT_OPEN_FOLD_WINDOW", False),
            ("page_touch_fish", "WT_WT_SAVE_ALL", False),
            ("page_touch_fish", "WT_WT_TF_GOTO_MAIN", False),
        ],
        [
            ("page_guild", "WT_WT_OPEN_FOLD_WINDOW", False),
            ("page_touch_fish", "WT_WT_TF_GOTO_MAIN", False),
        ],
    ],
    "WeeklyPurchase": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TRAVEL", False),
            ("page_travel", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_main", "PAGE_MAIN_GOTO_GUILD", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "CollectiveMissions": [
        [
            ("page_main", "PAGE_MAIN_GOTO_GUILD", False),
            ("page_guild", "PAGE_GUILD_TO_SHRIN", False),
            ("page_shirin", "CM_CM_CM", False),
            ("page_collective_missions", "CM_CM_SWITCH", False),
            ("page_collective_missions", "CM_CM_CLOSE", False),
            ("page_shirin", "UI_UI_BACK_YELLOW", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_collective_missions", "CM_CM_SWITCH", False),
            ("page_collective_missions", "CM_CM_CLOSE", False),
            ("page_shirin", "UI_UI_BACK_YELLOW", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "Dokan": [
        [
            ("page_main", "PAGE_MAIN_GOTO_GUILD", False),
            ("page_guild", "PAGE_GUILD_TO_SHRIN", False),
            ("page_shirin", "RES_RYOU_DOKAN_CENTER_CHALLENGE", False),
            ("page_shirin", "UI_UI_BACK_YELLOW", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_guild", "PAGE_GUILD_TO_SHRIN", False),
            ("page_shirin", "UI_UI_BACK_YELLOW", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "KekkaiActivation": [
        [
            ("page_main", "PAGE_MAIN_GOTO_GUILD", False),
            ("page_guild", "KU_GUILD_REALM", False),
            ("page_guild_realm", "I_CARD_ENTRY", False),
            ("page_guild_card", "I_A_ACTIVATE_YELLOW", False),
            ("page_guild_card", "UI_UI_BACK_RED", False),
            ("page_guild_realm", "UI_UI_BACK_YELLOW", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_guild_realm", "I_CARD_ENTRY", False),
            ("page_guild_card", "UI_UI_BACK_RED", False),
            ("page_guild_realm", "UI_UI_BACK_YELLOW", False),
            ("page_guild", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "Chess": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TOWN", False),
            ("page_town", "PAGE_TOWN_GOTO_ENTERTAINMENT", False),
            ("page_entertainment", "PAGE_ENTERTAINMENT_GOTO_CHESS", False),
            ("page_chess", "CHESS_CHESS_START", False),
            ("page_chess", "UI_UI_BACK_YELLOW", False),
            ("page_entertainment", "UI_UI_BACK_YELLOW", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
        [
            ("page_town", "PAGE_TOWN_GOTO_ENTERTAINMENT", False),
            ("page_entertainment", "PAGE_ENTERTAINMENT_GOTO_CHESS", False),
            ("page_chess", "UI_UI_BACK_YELLOW", False),
            ("page_entertainment", "UI_UI_BACK_YELLOW", False),
            ("page_town", "PAGE_TOWN_GOTO_MAIN", False),
        ],
    ],
    "MysteryShop": [
        [
            ("page_main", "PAGE_MAIN_GOTO_MALL", False),
            ("page_mall", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_main", "PAGE_MAIN_GOTO_MALL", False),
            ("page_mall_recommend", "UI_UI_BACK_YELLOW", False),
            ("page_mall", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "RealmRaid": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_REALM_RAID", False),
            ("page_realm_raid", "RES_MEDAL_5", False),
            ("page_realm_raid", "RES_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_realm_raid", "RES_BACK_RED", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_realm_raid", "RES_MEDAL_5", False),
            ("page_realm_raid", "RES_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_realm_raid", "RES_BACK_RED", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "HeroTest": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_HERO_TEST", False),
            ("page_hero_test", "AS_GBB", False),
            ("page_hero_mode", "AS_BATTLE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_hero_mode", "AS_GBB_BACK", False),
            ("page_hero_test", "AS_BACK", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_exploration", "PAGE_EXPLORATION_GOTO_HERO_TEST", False),
            ("page_hero_test", "AS_GBB", False),
            ("page_hero_mode", "AS_BATTLE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_hero_mode", "AS_GBB_BACK", False),
            ("page_hero_test", "AS_BACK", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "Sougenbi": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_SOUL_ZONE", False),
            ("page_soul_zones", "S_S_SOUGENBI", False),
            ("page_sougenbi", "S_S_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_sougenbi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_sougenbi", "S_S_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_sougenbi", "UI_UI_BACK_YELLOW", False),
            ("page_soul_zones", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
    ],
    "GoldYoukai": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TEAM", False),
            ("page_team", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_main", "PAGE_MAIN_GOTO_TEAM", False),
            ("page_team", "DT_COURTYARD_AFFAIRS_BACK", False),
        ],
    ],
    "Nian": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TEAM", False),
            ("page_team", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_main", "PAGE_MAIN_GOTO_TEAM", False),
            ("page_team", "DT_COURTYARD_AFFAIRS_BACK", False),
        ],
    ],
    "Tako": [
        [
            ("page_main", "PAGE_MAIN_GOTO_TEAM", False),
            ("page_team", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_main", "PAGE_MAIN_GOTO_TEAM", False),
            ("page_team", "UI_UI_BACK_BLUE", False),
        ],
    ],
    "GoryouRealm": [
        [
            ("page_main", "PAGE_MAIN_GOTO_EXPLORATION", False),
            ("page_exploration", "PAGE_EXPLORATION_GOTO_GORYOU_REALM", False),
            ("page_goryou_realm", "GR_GR_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_reward", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_goryou_realm", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
        [
            ("page_goryou_realm", "GR_GR_FIRE", True),
            ("page_battle_prepare", "GB_PREPARE_HIGHLIGHT", False),
            ("page_battle_result", "SETTLEMENT_RESULT_CONTINUE", False),
            ("page_goryou_realm", "UI_UI_BACK_YELLOW", False),
            ("page_exploration", "UI_UI_BACK_YELLOW", False),
        ],
    ],
}


def load_curated_tomoe1_transitions(expert_dir: Path = EXPERT_LOG_DIR) -> dict[str, list[list[tuple[str, str, bool]]]]:
    """解析 `data/expert_logs/*_tomoe1.txt` 并过滤危险/偏航噪声，返回各任务真实验证步骤片段。"""
    by_task: dict[str, list[list[tuple[str, str, bool]]]] = {}
    if not expert_dir.is_dir():
        return by_task
    for lf in sorted(expert_dir.glob("*_tomoe1.txt")):
        for ep in segment(parse_file(lf)):
            if ep.outcome != "success":
                continue
            steps: list[tuple[str, str, bool]] = []
            for p in extract_pairs(ep):
                if p.action_kind != "click" or not p.action_target or p.action_target == "Click":
                    continue
                tgt = p.action_target
                pg = p.page or "page_main"
                if tgt in EXCLUDED_PORTAL_ASSETS or action_policy.classify(tgt) == "deny":
                    continue
                if (ep.task, pg, tgt) in NOISE_TRANSITIONS or (ep.task, None, tgt) in NOISE_TRANSITIONS:
                    continue
                # 避免同一页无限连续重复同一按钮污染序列
                if len(steps) >= 2 and steps[-1][:2] == (pg, tgt) and steps[-2][:2] == (pg, tgt):
                    continue
                triggers_battle = any(k in tgt for k in ("FIRE", "BATTLE", "CHALLENGE"))
                steps.append((pg, tgt, triggers_battle))
            if steps:
                by_task.setdefault(ep.task, []).append(steps)
    return by_task


def _merge_real_and_blueprint_variants(
    task: str,
    real_eps: list[list[tuple[str, str, bool]]],
    oas_root: Path,
) -> list[list[tuple[str, str, bool]]]:
    """将清洗后的 `tomoe1` 真机验证片段与 OAS 安全蓝图合成多变体训练轨迹（均以回庭院收尾）。"""
    variants: list[list[tuple[str, str, bool]]] = []
    base_bps = OAS_TEACHER_BLUEPRINTS.get(task) or EXTRA_BLUEPRINTS.get(task) or []
    for bp in base_bps:
        clean_bp = [
            step for step in bp
            if step[1] not in EXCLUDED_PORTAL_ASSETS and action_policy.classify(step[1]) != "deny"
        ]
        if clean_bp:
            variants.append(clean_bp)

    for rep in real_eps:
        # 补齐从 page_main 到真机片段首帧页的 OAS 最短安全前缀 + 末帧页返庭院后缀
        first_pg = rep[0][0]
        last_pg = rep[-1][0]
        prefix: list[tuple[str, str, bool]] = []
        if first_pg and first_pg != "page_main":
            route_in = shortest_page_route("page_main", [first_pg], oas_root)
            for edge in route_in or []:
                asset = str(edge.get("asset") or "")
                src_pg = str(edge.get("src") or edge.get("from") or "")
                if src_pg and asset and asset not in EXCLUDED_PORTAL_ASSETS and action_policy.classify(asset) != "deny":
                    prefix.append((src_pg, asset, False))
        suffix: list[tuple[str, str, bool]] = []
        if last_pg and last_pg != "page_main":
            route_out = shortest_page_route(last_pg, ["page_main"], oas_root)
            for edge in route_out or []:
                asset = str(edge.get("asset") or "")
                src_pg = str(edge.get("src") or edge.get("from") or "")
                if src_pg and asset and asset not in EXCLUDED_PORTAL_ASSETS and action_policy.classify(asset) != "deny":
                    suffix.append((src_pg, asset, False))
            if not suffix:
                suffix.append((last_pg, "UI_UI_BACK_YELLOW", False))
        full = prefix + list(rep) + suffix
        if full:
            variants.append(full)
            if prefix:
                # 同时保留直接从内页切入的变体，增强恢复泛化
                variants.append(list(rep) + suffix)

    # 兜底：若任务既无蓝图又被过滤空，从 OAS 导航图构建最小安全往返路径
    if not variants:
        kn = extract_task_knowledge(task, oas_root)
        eps = [p for p in (kn.get("entry_pages") or ()) if p and p != "page_main"]
        if eps:
            r_in = shortest_page_route("page_main", [eps[0]], oas_root) or []
            r_out = shortest_page_route(eps[0], ["page_main"], oas_root) or []
            seq = [
                (str(e.get("src") or e.get("from") or ""), str(e["asset"]), False)
                for e in (r_in + r_out)
                if (e.get("src") or e.get("from")) and e.get("asset") and e["asset"] not in EXCLUDED_PORTAL_ASSETS and action_policy.classify(e["asset"]) != "deny"
            ]
            if seq:
                variants.append(seq)
    return variants


def build_tomoe1_distill_snapshot(
    tasks: list[str],
    real_by_task: dict[str, list[list[tuple[str, str, bool]]]],
    *,
    tag: str,
    oas_root: Path,
    seed: int = 20261126,
) -> tuple[Path, dict[str, dict]]:
    """生成独立 SHA-256 校验快照 `datasets/tomoe1-distill-<tag>/`（实例标签 `tomoe1distill`）。"""
    rng = random.Random(seed)
    snap_id = f"tomoe1-distill-{tag}"
    snap_dir = ROOT / "datasets" / snap_id
    logs_dir = snap_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=False)

    task_meta: dict[str, dict] = {}
    variants_by_task: dict[str, list[list[tuple[str, str, bool]]]] = {}
    assets_by_task: dict[str, dict] = {}
    for t in tasks:
        if not is_task_allowed(t, oas_root):
            continue
        vars_t = _merge_real_and_blueprint_variants(t, real_by_task.get(t, []), oas_root)
        if not vars_t:
            continue
        variants_by_task[t] = vars_t
        assets_by_task[t] = load_oas_asset_catalog(oas_root, t)
        real_clicks = sum(len(ep) for ep in real_by_task.get(t, []))
        task_meta[t] = {
            "real_episodes": len(real_by_task.get(t, [])),
            "real_curated_clicks": real_clicks,
            "variants": len(vars_t),
        }

    # 6 个自然日：前 4 天 train（各 6 局），第 5 天 val（8 局），第 6 天 test（24 局）
    day_schedule = [
        ("2026-11-21", 6),
        ("2026-11-22", 6),
        ("2026-11-23", 6),
        ("2026-11-24", 6),
        ("2026-11-25", 8),
        ("2026-11-26", 24),
    ]

    manifest_files = []
    for day_str, eps_per_task in day_schedule:
        cur_dt = datetime.strptime(f"{day_str} 09:00:00", "%Y-%m-%d %H:%M:%S")
        day_lines: list[str] = []
        for t, vars_t in variants_by_task.items():
            for ep_idx in range(eps_per_task):
                variant = vars_t[ep_idx % len(vars_t)]
                ep_lines, cur_dt = render_episode_lines(t, variant, assets_by_task[t], cur_dt, rng)
                day_lines.extend(ep_lines)
        fname = f"{day_str}_tomoe1distill.txt"
        fpath = logs_dir / fname
        content = ("\n".join(day_lines) + "\n").encode("utf-8")
        fpath.write_bytes(content)
        manifest_files.append({
            "name": fname,
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "source_dir": "tomoe1_live_distill",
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
        "source_dir": "tomoe1_live_verified_plus_oas",
        "protocol": "tomoe1-live-distillation-v3-shadow-only",
        "tasks": task_meta,
    }
    (snap_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return snap_dir, task_meta


def _train_one_task(
    snap_dir: Path,
    task: str,
    tag: str,
    *,
    epochs: int,
    hidden: int,
    threads: int,
    real_info: dict,
) -> dict:
    run_id = f"liquid-tomoe1-distill-{tag}-{task}"
    cmd = [
        str(LIQUID_PYTHON),
        "-B",
        str(ROOT / "tools" / "liquid_experiment.py"),
        "--snapshot", str(snap_dir),
        "--task", task,
        "--run-id", run_id,
        "--arch", "v3",
        "--cfc-mode", "no_gate",
        "--hidden", str(hidden),
        "--backbone-layers", "2",
        "--dropout", "0.15",
        "--label-smoothing", "0.02",
        "--ema-decay", "0.985",
        "--epochs", str(epochs),
        "--patience", "8",
        "--threads", str(threads),
        "--val-days", "2026-11-25",
        "--test-days", "2026-11-26",
    ]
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
    cfc_dir = exp_dir / "cfc"
    if proc.returncode != 0 or not res_path.is_file() or not (cfc_dir / "policy.pt").is_file():
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
        return {"task": task, "status": "failed", "rc": proc.returncode, "detail": tail}

    rdata = json.loads(res_path.read_text(encoding="utf-8"))
    cfc_val = rdata["models"]["cfc"]["metrics"]["val"]
    cfc_test = rdata["models"]["cfc"]["metrics"]["test"]

    # 离线重载与安全门禁审计（ShadowPolicy + action_policy）
    _, _, meta = load_checkpoint(cfc_dir, device="cpu")
    shadow = ShadowPolicy(cfc_dir, device="cpu", confidence=0.85, allow_execute=False)
    unsafe = [
        lab for lab in shadow.labels
        if action_policy.classify(lab) == "deny" or lab.split(":", 1)[-1] in EXCLUDED_PORTAL_ASSETS
    ]
    return {
        "task": task,
        "name": task_name(task),
        "status": "trained",
        "run_id": run_id,
        "checkpoint": f"experiments/{run_id}/cfc",
        "snapshot_id": snap_dir.name,
        "provenance": "tomoe1_live_distill",
        "arch": "v3",
        "hidden": hidden,
        "cfc_mode": "no_gate",
        "real_episodes": real_info.get("real_episodes", 0),
        "real_curated_clicks": real_info.get("real_curated_clicks", 0),
        "val_top1": round(float(cfc_val.get("top1", 0.0)), 4),
        "val_prec": round(float(cfc_val.get("precision_at_conf", 0.0)), 4),
        "val_cov": round(float(cfc_val.get("coverage_at_conf", 0.0)), 4),
        "test_top1": round(float(cfc_test.get("top1", 0.0)), 4),
        "test_prec": round(float(cfc_test.get("precision_at_conf", 0.0)), 4),
        "test_cov": round(float(cfc_test.get("coverage_at_conf", 0.0)), 4),
        "test_ece": round(float(cfc_test.get("ece", 0.0)), 4),
        "temperature": round(float((meta.get("calibration") or {}).get("temperature", 1.0)), 4),
        "safety_violations": len(unsafe),
        "unsafe_labels": unsafe,
        "offline_checks_passed": bool(rdata["deployment"]["offline_checks_passed"] and not unsafe),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default="all_expert", help="'all_expert' or comma-separated task IDs")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    oas_root = resolve_oas_root()
    real_by_task = load_curated_tomoe1_transitions()
    if args.tasks == "all_expert":
        # 覆盖 `2026-11-26_tomoe1.txt` 中出现的全部常规任务（含被清洗过滤的任务，确保全覆盖）
        all_seen: set[str] = set()
        for lf in sorted(EXPERT_LOG_DIR.glob("*_tomoe1.txt")):
            for ep in segment(parse_file(lf)):
                if is_task_allowed(ep.task, oas_root):
                    all_seen.add(ep.task)
        tasks = sorted(all_seen)
    else:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip() and is_task_allowed(t.strip(), oas_root)]

    tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    snap_dir, task_meta = build_tomoe1_distill_snapshot(tasks, real_by_task, tag=tag, oas_root=oas_root)
    print(f"Built tomoe1 distilled snapshot: {snap_dir} ({len(task_meta)} tasks)", flush=True)

    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                _train_one_task,
                snap_dir,
                t,
                tag,
                epochs=args.epochs,
                hidden=args.hidden,
                threads=args.threads,
                real_info=task_meta[t],
            ): t
            for t in sorted(task_meta)
        }
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            results.append(rec)
            if rec["status"] == "trained":
                print(
                    f"  [OK] {rec['task']:20s} | real_clicks={rec['real_curated_clicks']:2d} | "
                    f"val={rec['val_top1']:.3f} test={rec['test_top1']:.3f} "
                    f"prec@0.85={rec['test_prec']:.3f} cov={rec['test_cov']:.3f} "
                    f"ece={rec['test_ece']:.3f} viol={rec['safety_violations']}",
                    flush=True,
                )
            else:
                print(f"  [FAIL] {rec['task']:20s}: {rec.get('detail', '')[:200]}", flush=True)

    results.sort(key=lambda r: r["task"])
    ok_rows = [r for r in results if r["status"] == "trained" and r["safety_violations"] == 0]
    registry = {
        "schema_version": 1,
        "mode": "shadow_only",
        "execute": False,
        "auto_promote": False,
        "instance": "tomoe1",
        "snapshot_id": snap_dir.name,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total_tasks": len(results),
            "trained_ok": len(ok_rows),
            "safety_violations": sum(r.get("safety_violations", 0) for r in results),
            "macro_test_top1": round(sum(r["test_top1"] for r in ok_rows) / len(ok_rows), 4) if ok_rows else 0.0,
            "macro_test_prec": round(sum(r["test_prec"] for r in ok_rows) / len(ok_rows), 4) if ok_rows else 0.0,
            "macro_test_cov": round(sum(r["test_cov"] for r in ok_rows) / len(ok_rows), 4) if ok_rows else 0.0,
            "macro_test_ece": round(sum(r["test_ece"] for r in ok_rows) / len(ok_rows), 4) if ok_rows else 0.0,
        },
        "tasks": {r["task"]: r for r in ok_rows},
    }
    tmp = REGISTRY_OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, REGISTRY_OUT)
    (snap_dir / "training_summary.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved tomoe1 distilled registry: {REGISTRY_OUT}", flush=True)
    print(json.dumps(registry["summary"], ensure_ascii=False, indent=2), flush=True)
    return 0 if len(ok_rows) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
