"""End-to-end visual + Liquid-CfC coordinate policy for Tomoe AI.

Architecture:
    RGB screenshot (512x288, exact 16:9 of 1280x720)
      -> MobileNetV3-Small multi-scale FPN (stride 16 -> 18x32 spatial map, 40px/cell)
      -> Continuous-time Liquid CfC temporal cell (task + history + dt + changed)
      -> FiLM spatial conditioning + CoordConv
      -> Multi-head action decoder:
           * action_type: click / drag / swipe / back / wait / done
           * start_heatmap (18x32) + sub-cell offset -> pixel (x1, y1)
           * end_heatmap   (18x32) + sub-cell offset -> pixel (x2, y2)

No OAS RuleImage button definitions are required at decision or execution time.
"""
from __future__ import annotations

from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
TRAJECTORY_ROOT = WORKSPACE / "data" / "e2e_trajectories"
MODEL_ROOT = WORKSPACE / "models" / "e2e_policy"
REGISTRY_PATH = MODEL_ROOT / "registry.json"

SCREEN_W = 1280
SCREEN_H = 720
INPUT_W = 512
INPUT_H = 288
GRID_W = 32   # 1280 / 32 = 40 px per cell
GRID_H = 18   #  720 / 18 = 40 px per cell

ACTION_TYPES: tuple[str, ...] = ("click", "drag", "swipe", "back", "wait", "done")
ACTION_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ACTION_TYPES)}
IDX_TO_ACTION: dict[int, str] = {i: name for i, name in enumerate(ACTION_TYPES)}

# Priority hard tasks requested first (semantic/visual/drag/scroll heavy)
PRIORITY_TASKS: tuple[str, ...] = (
    "DraftDuel",
    "WantedQuests",
    "KekkaiUtilize",
)

# Canonical task vocabulary (0 reserved for unknown/generic task)
KNOWN_TASKS: tuple[str, ...] = (
    "<UNK>",
    "DraftDuel",
    "WantedQuests",
    "KekkaiUtilize",
    "RyouToppa",
    "RealmRaid",
    "AreaBoss",
    "Hunt",
    "Duel",
    "Tako",
    "Nian",
    "DemonEncounter",
    "Delegation",
    "DailyTrifles",
    "WeeklyTrifles",
    "WeeklyPurchase",
    "KekkaiActivation",
    "Orochi",
    "EvoZone",
    "Exploration",
    "Secret",
    "SoulsTidy",
    "Sougenbi",
    "GoryouRealm",
    "GoldYoukai",
    "ExperienceYoukai",
    "BondlingFairyland",
    "HeroTest",
    "Hyakkiyakou",
    "Pets",
    "TalismanPass",
    "CollectiveMissions",
    "AbyssShadows",
    "TrueOrochi",
    "OtherWorldTwilight",
    "Chess",
    # Added live tasks (appended at tail to keep indices 0..35 backward-compatible)
    "DemonRetreat",
    "Dokan",
    "FallenSun",
    "GuildBanquet",
    "MysteryShop",
    "_bootstrap_grounding",
)
TASK_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(KNOWN_TASKS)}


def task_to_id(task: str | None) -> int:
    if not task:
        return 0
    return TASK_TO_IDX.get(str(task).strip(), 0)


def clamp_pixel(x: float, y: float, w: int = SCREEN_W, h: int = SCREEN_H) -> tuple[int, int]:
    ix = int(round(max(0.0, min(float(w - 1), float(x)))))
    iy = int(round(max(0.0, min(float(h - 1), float(y)))))
    return ix, iy
