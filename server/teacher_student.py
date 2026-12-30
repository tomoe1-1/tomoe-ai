"""大模型教小模型（Teacher-Student）实机混合策略适配器。

在不修改冻结文件 `trace/live.py` 的前提下，通过 `LiveRunner(model=HybridTeacherPolicy(...))`
注入三级决策与轨迹蒸馏闭环：
1. Tier 1（小模型优先）：
   - 先查询当前任务是否已有训练好的 Liquid CfC 检查点（如 `experiments/liquid-*-<Task>/cfc`）
     或已认证的 `PolicyModel`（READY/PARTIAL）；
   - 若小模型置信度 >= 阈值、动作经过 `action_policy` 安全校验，且当前画面真实可见（`appear()`），
     直接返回小模型预测执行！
2. Tier 2（缺数据/未学会界面 -> 看 OAS 做法 + 大模型教小模型）：
   - 从 `live.runner`（OAS `ScriptTask`）实时探测当前画面**真实可见**（`appear(rule) == True`）
     的安全 `RuleImage` 离散按钮，优先排列 OAS 页面图最短导航边与任务专属 `RuleImage`；
   - 提取 `oas_knowledge.oas_guide_summary(task, page)`（OAS 对该任务的导航路线与操作步骤）；
   - 调用 `ProviderChain`（Kilo 免费池 / OFM 轮换，禁代理）让大模型从可见离散候选中挑选一个动作 ID
     （严禁输出坐标，实际点击坐标由 OAS `RuleImage` 模板真实匹配框中心提供）；
   - 若免费大模型上游暂时全部限流/离线，且 OAS 页面图给出了当前页到目标入口页的唯一明确安全导航边
     （且该按钮在当前画面真实可见），则使用 OAS 规则导航兜底推进，否则安全弃权（`abstain`）。
3. 蒸馏回流（Verified Distillation Archive）：
   - 记录大模型/OAS 带教点击时的模板匹配中心坐标；
   - 下一步由 `LiveRunner` 双帧差分确认 `state.last_changed is True`（点击真实生效）后记入有效步骤；
   - 运行正常结束时调用 `learning_archive.archive_episode(..., sync_expert_logs=True)` 写成标准 OAS
     成功日志，供 `autotrain` / `liquid_batch` / `gate.py` 自动训练液态小模型！
"""
from __future__ import annotations

from datetime import datetime, time as dt_time, timedelta
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import action_policy
from .hybrid_router import TIER_LLM, TIER_LOCAL, route
from .learning_archive import archive_episode
from .llm_provider_chain import build_default_chain
from .oas_knowledge import (
    EXCLUDED_PORTAL_ASSETS,
    candidate_labels_for_page,
    extract_task_knowledge,
    oas_guide_summary,
    resolve_oas_root,
    shortest_page_route,
)
from .reference_lookup import consult_with_references, lookup_references
from .task_scope import ALLOWED_ACTIVITY_TASKS, is_task_allowed

WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "models"
EXPERIMENTS_DIR = WORKSPACE / "experiments"


CFC_SELECTED_FILE = MODEL_DIR / "cfc_selected.json"
CFC_TOMOE1_DISTILLED_FILE = MODEL_DIR / "cfc_tomoe1_distilled.json"

# 结界蹭卡 / 挂卡：默认 6 小时寄养周期、收益档位理论上限与换算系数（100 勾玉 ≈ 180 体力，与 OAS 一致）
KEKKAI_UTILIZE_CYCLE_SECONDS = 6 * 3600

# 空跑退避规则：(任务, 终态原因) -> (退避秒数, 来源标签)。
# 只在本轮确实“什么都没做成”时生效，避免按固定短间隔反复空跑占用模拟器。
IDLE_BACKOFF_RULES: dict[tuple[str, str], tuple[int, str]] = {
    ("Delegation", "nothing_to_do"): (8 * 3600, "backoff_delegation_idle_8h"),
    ("RealmRaid", "account_blocked"): (3 * 3600, "backoff_realm_raid_no_ticket_3h"),
    ("RealmRaid", "ticket_insufficient"): (3 * 3600, "backoff_realm_raid_no_ticket_3h"),
    ("RyouToppa", "no_attackable_targets"): (2 * 3600, "backoff_ryou_no_target_2h"),
    ("RyouToppa", "ryou_no_attackable_targets"): (2 * 3600, "backoff_ryou_no_target_2h"),
}


def idle_backoff_for(task: str, reason: Optional[str], stats: Optional[dict] = None) -> Optional[tuple[int, str]]:
    """若本轮属于可退避的空跑，返回 (退避秒数, 来源标签)；否则返回 None。

    寮突破只有在本轮 0 场战斗时才退避；个人突破只有未结算任何战斗时才退避。
    """
    rule = IDLE_BACKOFF_RULES.get((str(task or ""), str(reason or "")))
    if rule is None:
        return None
    st = stats if isinstance(stats, dict) else {}
    if task == "RyouToppa" and int(st.get("ryou_battles_fought") or 0) > 0:
        return None
    if task == "RealmRaid" and st.get("battle_settlement_observed") is True:
        return None
    return rule
KEKKAI_AP_TO_JADE_DIVISOR = 1.8
KEKKAI_CARD_TIER_CEILINGS: dict[str, tuple[str, int, int]] = {
    "taiko4": ("太鼓", 4, 59),
    "taiko5": ("太鼓", 5, 67),
    "taiko6": ("太鼓", 6, 76),
    "fish4": ("斗鱼", 4, 118),
    "fish5": ("斗鱼", 5, 134),
    "fish6": ("斗鱼", 6, 151),
}


def parse_kekkai_duration_seconds(raw) -> Optional[int]:
    """解析结界卡 / 寄养剩余时长（timedelta、HH:MM:SS 或中文「X天Y小时Z分」），返回正秒数。"""
    if raw is None:
        return None
    if isinstance(raw, timedelta):
        sec = int(round(raw.total_seconds()))
        return sec if sec > 0 else None
    if isinstance(raw, (int, float)):
        sec = int(round(float(raw)))
        return sec if sec > 0 else None
    text = str(raw).strip()
    if not text:
        return None
    m_hms = re.search(r"(\d{1,3})\s*[:：]\s*([0-5]?\d)\s*[:：]\s*([0-5]?\d)", text)
    if m_hms:
        h, m, s = int(m_hms.group(1)), int(m_hms.group(2)), int(m_hms.group(3))
        total = h * 3600 + m * 60 + s
        return total if total > 0 else None
    m_cn = re.search(
        r"(?:(\d+)\s*天)?\s*(?:(\d+)\s*(?:小时|时))?\s*(?:(\d+)\s*(?:分钟|分))?\s*(?:(\d+)\s*秒)?",
        text,
    )
    if m_cn and any(m_cn.groups()):
        d = int(m_cn.group(1) or 0)
        h = int(m_cn.group(2) or 0)
        m = int(m_cn.group(3) or 0)
        s = int(m_cn.group(4) or 0)
        total = d * 86400 + h * 3600 + m * 60 + s
        return total if total > 0 else None
    return None


def is_kekkai_zero_duration(raw) -> bool:
    """判断 OCR/时间对象是否明确为 00:00:00（旧结界卡已到期但尚未在结界页收取）。"""
    if raw is None:
        return False
    if isinstance(raw, timedelta):
        return int(round(raw.total_seconds())) == 0
    if isinstance(raw, (int, float)):
        return int(round(float(raw))) == 0
    text = str(raw).strip()
    if not text:
        return False
    norm = (
        text.replace("O", "0")
        .replace("o", "0")
        .replace("D", "0")
        .replace("：", ":")
        .replace(".", ":")
    )
    m_hms = re.search(r"(?<!\d)(\d{1,3})\s*:\s*([0-5]?\d)\s*:\s*([0-5]?\d)(?!\d)", norm)
    if m_hms:
        h, m, s = int(m_hms.group(1)), int(m_hms.group(2)), int(m_hms.group(3))
        return (h * 3600 + m * 60 + s) == 0
    if re.fullmatch(r"0{6}", re.sub(r"\s+", "", norm)):
        return True
    return False


def format_kekkai_duration_hms(seconds: int) -> str:
    """格式化剩余秒数为 HH:MM:SS（支持超过 24 小时如 26:00:00）。"""
    sec = max(0, int(seconds))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def kekkai_card_reward_score(card_type: str, card_value: int, rule: str = "default") -> tuple[int, float]:
    """计算蹭卡收益优先级分数（数值越大收益越高）。

    default: 按 1 勾玉 = 1.8 体力统一折算（与 OAS 一致），实现跨太鼓/斗鱼收益最大化；
    kaiko:   优先太鼓最大化，无太鼓时回退斗鱼最大化；
    fish:    优先斗鱼最大化，无斗鱼时回退太鼓最大化。
    """
    val = int(card_value or 0)
    if val <= 0 or card_type not in ("太鼓", "斗鱼"):
        return (0, 0.0)
    r = str(rule or "default").strip().lower()
    if r == "kaiko":
        if card_type == "太鼓":
            return (2, float(val))
        return (1, float(val) / KEKKAI_AP_TO_JADE_DIVISOR)
    if r == "fish":
        if card_type == "斗鱼":
            return (2, float(val))
        return (1, float(val))
    if card_type == "斗鱼":
        return (2, float(val) / KEKKAI_AP_TO_JADE_DIVISOR)
    return (2, float(val))


def kekkai_is_global_max_reward(card_type: str, card_value: int, rule: str = "default") -> bool:
    """判断当前卡片是否已达到该策略的理论全局最高收益（命中后可立即停扫直入）。"""
    val = int(card_value or 0)
    r = str(rule or "default").strip().lower()
    if r == "kaiko":
        return card_type == "太鼓" and val >= 76
    if r == "fish":
        return card_type == "斗鱼" and val >= 151
    # default 模式下 6 星满值斗鱼 151 体力折算 83.89 勾玉 > 6 星满值太鼓 76 勾玉
    return card_type == "斗鱼" and val >= 151


def _selected_cfc_checkpoint(task: str) -> Optional[Path]:
    """若存在经严格验证集筛选的影子检查点索引 `models/cfc_selected.json`，优先返回对应目录。"""
    if not CFC_SELECTED_FILE.is_file():
        return None
    try:
        data = json.loads(CFC_SELECTED_FILE.read_text(encoding="utf-8"))
        entry = (data.get("tasks") or {}).get(task)
        if not isinstance(entry, dict):
            return None
        rel = entry.get("checkpoint")
        if not isinstance(rel, str) or not rel:
            return None
        cand = Path(rel)
        if not cand.is_absolute():
            cand = WORKSPACE / cand
        if (cand / "policy.json").is_file() and (cand / "policy.pt").is_file():
            return cand
    except Exception:
        return None
    return None


def _tomoe1_distilled_cfc_checkpoint(task: str) -> Optional[Path]:
    """若存在 `tomoe1` 真机蒸馏训练产出的候选索引 `models/cfc_tomoe1_distilled.json`，返回对应目录。"""
    if not CFC_TOMOE1_DISTILLED_FILE.is_file():
        return None
    try:
        data = json.loads(CFC_TOMOE1_DISTILLED_FILE.read_text(encoding="utf-8"))
        entry = (data.get("tasks") or {}).get(task)
        if not isinstance(entry, dict):
            return None
        rel = entry.get("checkpoint")
        if not isinstance(rel, str) or not rel:
            return None
        cand = Path(rel)
        if not cand.is_absolute():
            cand = WORKSPACE / cand
        if (cand / "policy.json").is_file() and (cand / "policy.pt").is_file():
            return cand
    except Exception:
        return None
    return None


def find_latest_cfc_checkpoint(task: str, *, config_name: Optional[str] = None) -> Optional[Path]:
    """Return the newest eligible task checkpoint, ordered by policy weight mtime.

    Validation-selected and tomoe1-distilled checkpoints remain eligible alongside
    real-log checkpoints with test top1 >= 0.55 and teacher-distilled fallbacks.
    Weak real-log checkpoints are used only when no eligible checkpoint exists.
    """
    if not task or not EXPERIMENTS_DIR.is_dir():
        return None

    eligible: dict[Path, None] = {}
    selected = _selected_cfc_checkpoint(task)
    if selected is not None:
        eligible[selected] = None
    if config_name == "tomoe1":
        distilled = _tomoe1_distilled_cfc_checkpoint(task)
        if distilled is not None:
            eligible[distilled] = None
    real_weak: list[Path] = []

    raw_dirs: list[Path] = []
    for p in EXPERIMENTS_DIR.glob(f"liquid-*-{task}/cfc/policy.json"):
        if (p.parent / "policy.pt").is_file():
            raw_dirs.append(p.parent)
    if task == "RyouToppa":
        for p in EXPERIMENTS_DIR.glob("run-cycle*/cfc/policy.json"):
            if (p.parent / "policy.pt").is_file():
                raw_dirs.append(p.parent)

    for cfc_dir in raw_dirs:
        run_name = cfc_dir.parent.name
        top1 = None
        res_file = cfc_dir.parent / "result.json"
        if res_file.is_file():
            try:
                rdata = json.loads(res_file.read_text(encoding="utf-8"))
                top1 = float((((rdata.get("models") or {}).get("cfc") or {}).get("metrics") or {}).get("test", {}).get("top1"))
            except Exception:
                top1 = None
        if run_name.startswith(("liquid-teacher-", "liquid-tomoe1-distill-")) or top1 is None or top1 >= 0.55:
            eligible[cfc_dir] = None
        else:
            real_weak.append(cfc_dir)

    candidates = list(eligible) or real_weak
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "policy.pt").stat().st_mtime)


def _load_gate_verdict(task: str) -> str:
    gate_path = MODEL_DIR / "gate_report.json"
    if not gate_path.is_file():
        return "NO_DATA"
    try:
        data = json.loads(gate_path.read_text(encoding="utf-8"))
        return str((data.get("tasks") or {}).get(task, {}).get("verdict") or "NO_DATA")
    except Exception:
        return "NO_DATA"


class _AreaBossLifecycle:
    """地域鬼王全闭环状态跟踪器：进鬼王 -> 点准备 -> 战斗 -> 结算验收 -> 返回庭院。"""

    SLOTS = ("I_BATTLE_1", "I_BATTLE_2", "I_BATTLE_3")
    SLOT_ALIASES = {
        "RES_BATTLE_1": "I_BATTLE_1",
        "I_BATTLE_1": "I_BATTLE_1",
        "RES_BATTLE_2": "I_BATTLE_2",
        "I_BATTLE_2": "I_BATTLE_2",
        "RES_BATTLE_3": "I_BATTLE_3",
        "I_BATTLE_3": "I_BATTLE_3",
    }

    def __init__(self) -> None:
        self.entered_area_boss: bool = False
        self.target_bosses: int = 1
        self.current_slot: Optional[str] = None
        self.slot_fire_attempts: int = 0
        self.slot_outcomes: dict[str, str] = {}
        self.unavailable_slots: set[str] = set()
        self.unassigned_fought_count: int = 0
        self.already_ranked_count: int = 0
        self.quota_exhausted_on_fire: bool = False

        self.in_active_fight: bool = False
        self.current_fight_prepare_clicked: bool = False
        self.current_fight_saw_combat: bool = False
        self.current_fight_saw_win_or_reward: bool = False
        self.current_fight_saw_defeat: bool = False

        self.prepare_clicked_count: int = 0
        self.combat_observed_count: int = 0
        self.settlement_observed_count: int = 0
        self.settlement_verified_count: int = 0
        self.challenges_done: bool = False
        self.courtyard_completed_emitted: bool = False
        self.last_settlement_label: Optional[str] = None


class _CourtyardReturnLifecycle:
    """通用任务收尾返庭院状态机：任何常规任务完成自身进度后必须先回到庭院（page_main）再结束。"""

    PROGRESS_STOP_HOOKS: tuple[str, ...] = (
        "_talisman_progress_stop",
        "_delegation_progress_stop",
        "_pets_progress_stop",
        "_dt_progress_stop",
        "_souls_progress_stop",
        "_evo_progress_stop",
        "_queue_progress_stop",
        "_backrow_progress_stop",
        "_kekkai_progress_stop",
    )

    def __init__(self, max_steps: int = 10) -> None:
        self.pending: bool = False
        self.trigger_reason: Optional[str] = None
        self.trigger_hook: Optional[str] = None
        self.steps: int = 0
        self.max_steps: int = int(max_steps)
        self.verified: bool = False
        self.completed_emitted: bool = False


class HybridTeacherPolicy:
    """兼容 `trace.model.PolicyModel` 接口的三级教学策略（供 `LiveRunner` 零侵入挂载）。"""

    def __init__(
        self,
        task: str,
        *,
        config_name: str = "tomoe1",
        oas_repo: str | Path | None = None,
        base_model=None,
        llm_callable: Optional[Callable] = None,
        sink: Optional[Callable[[dict], None]] = None,
        enable_archive: bool = True,
        enable_cfc: Optional[bool] = None,
        enable_reference_fallback: bool = True,
        enable_web_reference: Optional[bool] = None,
        web_fetcher: Optional[Callable] = None,
        time_budget_s: Optional[float] = None,
    ):
        self.task = task
        self.config_name = config_name
        self.oas_repo = Path(oas_repo) if oas_repo else None
        self.base_model = base_model
        self._llm = llm_callable
        self.sink = sink or (lambda ev: None)
        self.enable_archive = enable_archive
        # 实机默认启用已训练的 Liquid CfC 检查点；离线单测显式注入 mock model/llm 时默认不拉起外部进程
        self.enable_cfc = (base_model is None and llm_callable is None) if enable_cfc is None else bool(enable_cfc)
        self.enable_reference_fallback = bool(enable_reference_fallback)
        # 实机默认允许免代理查阅在线 WIKI；离线注入 mock llm 且未给 web_fetcher 时默认仅查本地资料，保证单测零外网依赖
        self.enable_web_reference = (
            (llm_callable is None or web_fetcher is not None)
            if enable_web_reference is None
            else bool(enable_web_reference)
        )
        self.web_fetcher = web_fetcher
        env_tb = os.environ.get("TOMOE_TIME_BUDGET_S", "").strip()
        self._time_budget_explicit: bool = (time_budget_s is not None) or bool(env_tb)
        self.time_budget_s = (
            float(time_budget_s)
            if time_budget_s is not None
            else (float(env_tb) if env_tb else 245.0)
        )
        self.live = None  # 由调用方在构造 LiveRunner 后绑定
        self.verdict = _load_gate_verdict(task)
        self.cfc_dir = find_latest_cfc_checkpoint(task, config_name=config_name) if self.enable_cfc else None
        self._cfc_vocab: Optional[list[str]] = None
        self._cfc_session = f"live-{int(time.time() * 1000)}"
        self._cfc_step = 0
        self._recent_actions: list[str] = []
        self._page_action_counts: dict[tuple[Optional[str], str], int] = {}
        self._pending_step: Optional[dict] = None
        self._verified_steps: list[dict] = []
        self._ab = _AreaBossLifecycle()
        self._cr = _CourtyardReturnLifecycle()
        self._started_monotonic = time.monotonic()
        self._generic_battle_entered: bool = False
        self._generic_battle_saw_settlement: bool = False
        self._visited_target_page: bool = False
        self._inner_non_main_steps: int = 0
        self._target_page_steps: int = 0
        self._target_pages_cache: Optional[set[str]] = None
        self.teacher_calls = 0
        self.teacher_hits = 0
        self.oas_nav_fallbacks = 0
        self.small_model_hits = 0
        self.cfc_hits = 0
        self.reference_lookups = 0
        self.reference_hits = 0
        # 结界挂卡 / 结界蹭卡真实后置条件核验状态（杜绝仅点按钮或误读本寮倒计时即伪报完成）
        self._ka_activated_clicked: bool = False
        self._ka_activate_clicks: int = 0
        self._ka_public_confirm_clicks: int = 0
        self._ka_invite_verified: bool = False
        self._ka_expired_harvest_attempts: int = 0
        self._ka_need_expired_harvest: bool = False
        self._ku_placed_verified: bool = False
        self._ku_shiki_clicked: bool = False
        self._ku_utilize_retries: int = 0
        self._ku_tab_switched: bool = False
        # 结界挂卡剩余时长、蹭卡收益最大化与结界经验/饭盒领取状态
        self._ka_card_res_seconds: Optional[int] = None
        self._ka_card_res_text: Optional[str] = None
        self._ku_res_seconds: Optional[int] = None
        self._ku_res_text: Optional[str] = None
        self._kekkai_realm_harvest_done: bool = False
        self._kekkai_utilize_exp_done: bool = False
        self._kekkai_card_exp_done: bool = False
        self._kekkai_ap_box_done: bool = False
        self._kekkai_exp_jug_done: bool = False
        self._ku_best_choice: Optional[dict] = None
        self._ku_failed_choices: set[tuple[str, str, int]] = set()
        self._kekkai_auto_fill_done: bool = False
        self._kekkai_auto_fill_clicks: int = 0
        self._kekkai_growth_enter_tries: int = 0
        self._ka_post_harvest_autofill_done: bool = False
        # 御魂整理（SoulsTidy）确定性闭环状态：严格区分「贪吃鬼进食」与「弃置御魂奉纳」两阶段，
        # 绝不在仅点开贪吃鬼入口后被冻结 trace/live.py 的 _souls_progress_stop 提前伪报 tidied。
        self._st_lifecycle_complete: bool = False
        self._st_greed_done: bool = False
        self._st_greed_fed: bool = False
        self._st_feed_sent: bool = False
        self._st_feed_sent_at: float = 0.0
        self._st_feed_confirmed: bool = False
        self._st_feed_after_polls: int = 0
        self._st_feed_incomplete_waits: int = 0
        self._st_feed_confirm_clicks: int = 0
        self._st_unselected_clicks: int = 0
        self._st_greed_open_clicks: int = 0
        self._st_habit_clicks: int = 0
        self._st_close_greed_clicks: int = 0
        self._st_in_bongna: bool = False
        self._st_bongna_done: bool = False
        self._st_bongna_open_clicks: int = 0
        self._st_abandoned_tab_clicks: int = 0
        self._st_sort_verified: bool = False
        self._st_sort_clicks: int = 0
        self._st_donate_clicked: bool = False
        self._st_donate_saw_response: bool = False
        self._st_donate_wait_polls: int = 0
        self._st_donate_retries: int = 0
        self._st_select_attempts: int = 0
        self._st_no_discard_polls: int = 0
        self._st_donated_count: int = 0
        self._st_entering_records_at: float = 0.0
        self._st_records_load_waits: int = 0
        # 逢魔之时（DemonEncounter）确定性极速进本闭环状态（回归：2026-12-16 17345472）
        self._de_boss_searched: bool = False
        self._de_boss_center_clicks: int = 0
        self._de_boss_fire_unchanged: int = 0
        self._de_boss_reselects: int = 0
        # 通用「正在连接......」网络重连/维护樱花卷轴浮层等待与超时自愈（回归：3c19b7fe）
        self._net_connect_waits: int = 0
        self._net_connect_timed_out: bool = False
        self._net_connect_max_waits: int = 16
        self._net_connect_sleep_s: float = 1.5
        self._net_connect_ocr = None
        # 秘闻副本（Secret）多层连打与斗技（Duel）战后状态追踪
        self._secret_layers_cleared: int = 0
        self._secret_current_layer: Optional[int] = None
        self._secret_last_outcome: Optional[str] = None
        self._secret_fire_clicked: bool = False
        self._secret_battle_entered_for_layer: bool = False
        self._secret_fire_inert_retries: int = 0
        self._secret_layer_clicked: bool = False
        self._secret_selected_pos: Optional[tuple[int, int, int, int]] = None
        self._secret_swipe_tries: int = 0
        self._duel_combat_seen: bool = False
        self._duel_combat_started_at: float = 0.0
        # 悬赏封印（WantedQuests）确定性闭环状态：
        # 兼容新版菱形「一键追踪/取消追踪」按钮（OCR+旧模板双路），全程以面板 OCR 核验为准，
        # 绝不放任冻结 trace/live.py 的 _backrow_progress_stop 因旧模板失配 2 拍即伪报 already_done。
        self._wq_lifecycle_complete: bool = False
        self._wq_panel_verified_complete: bool = False
        self._wq_phase: str = "open_panel"
        self._wq_traced: bool = False
        self._wq_visited_exploration: bool = False
        self._wq_panel_verify_stable: int = 0
        self._wq_panel_no_trace_polls: int = 0
        self._wq_panel_claim_clicks: int = 0
        self._wq_last_claim_box: Optional[tuple[int, int, int, int]] = None
        self._wq_seal_miss_polls: int = 0
        self._wq_special_main_clicks: int = 0
        self._wq_battles_settled: int = 0
        self._wq_in_combat_route: bool = False
        self._wq_initial_unfinished: Optional[int] = None
        self._wq_need_num: int = 1
        self._wq_current_monster: str = ""
        self._wq_current_route_type: Optional[str] = None
        self._wq_current_target_fights: int = 1
        self._wq_current_route_fights: int = 0
        self._wq_current_boss_only: bool = False
        self._wq_executed_routes: set[tuple[str, str, int]] = set()
        self._wq_skipped_names: set[str] = set()
        self._wq_list_scrolls: int = 0
        self._wq_invited_slots: set[int] = set()
        self._wq_invite_active_slot: Optional[int] = None
        self._wq_invite_modal_picks: int = 0
        self._wq_invite_modal_steps: int = 0
        self._wq_invite_ensure_fails: int = 0
        self._wq_invite_tried_diff_svr: bool = False
        self._wq_invite_clicked_boxes: set[tuple[int, int]] = set()
        self._wq_invite_total_opens: int = 0
        # 每周购买（WeeklyPurchase）按用户 OAS 配置确定性闭环状态：
        # 严格只执行用户启用的商店模块，绝不误入未启用的珍旅居/千物宝库，也绝不把「进界面看一眼」伪报为完成。
        self._wp_lifecycle_complete: bool = False
        self._wp_executed: bool = False
        self._wp_all_succeeded: bool = False
        self._wp_enabled_sections: list[str] = []
        self._wp_completed_sections: list[str] = []
        self._wp_failed_sections: list[dict] = []
        self._wp_skipped_sections: list[str] = []
        # 每日琐事（DailyTrifles）按用户 OAS 配置确定性闭环状态：
        # 严格执行用户启用的每日召唤/庭院事务/收取邮件/寮祈愿捐赠/好友吉闻/商店签到与购体，
        # 绝不在中途卡住时以 progress 伪报完成。
        self._dt_lifecycle_complete: bool = False
        self._dt_executed: bool = False
        self._dt_all_succeeded: bool = False
        self._dt_enabled_sections: list[str] = []
        self._dt_completed_sections: list[str] = []
        self._dt_failed_sections: list[dict] = []
        self._dt_skipped_sections: list[str] = []
        self._wq_exp_swipes: int = 0
        self._wq_exp_chapter_passes: int = 0
        self._wq_exp_fought_in_chapter: bool = False
        self._wq_exp_exiting: bool = False
        self._wq_verify_reenter: int = 0
        self._wq_unusable_routes: int = 0
        self._wq_untrace_detail_clicks: int = 0
        self._wq_untraced_total: int = 0
        self._wq_goto_clicked_at: float = 0.0
        self._wq_goto_wait_polls: int = 0
        self._wq_unrevealed_mystery: bool = False
        self._wq_challenge_locked: bool = False
        # 寮突破（RyouToppa）确定性多场闭环状态：
        # 拦截冻结 trace/live.py 的 _backrow_progress_stop（其在正常开启界面见到 I_RYOU_REWARD 且未弹出 I_FIRE 时
        # 必然误报 already_done 导致看一眼就退出），按 OAS RyouToppa/script_task.py 完整打完可用进攻机会后返庭院。
        self._rt_lifecycle_complete: bool = False
        self._rt_battles_fought: int = 0
        self._rt_battles_won: int = 0
        self._rt_battles_settled: int = 0
        self._rt_current_area: Optional[int] = None
        self._rt_fire_clicked: bool = False
        self._rt_fire_clicked_at: float = 0.0
        self._rt_fire_wait_polls: int = 0
        self._rt_battle_entered_for_target: bool = False
        self._rt_last_outcome: Optional[str] = None
        self._rt_tried_areas: dict[int, int] = {}
        self._rt_failed_areas: set[int] = set()
        self._rt_skipped_areas: set[int] = set()
        self._rt_zero_ticket_polls: int = 0
        self._rt_lock_clicks: int = 0
        self._rt_tab_clicks: int = 0
        self._rr_zero_ticket_polls: int = 0
        self._rr_fire_unchanged: int = 0
        self._rr_battles_fought: int = 0
        self._rr_battles_won: int = 0
        self._rr_battles_settled: int = 0
        self._rr_battle_entered_for_target: bool = False
        self._rr_last_outcome: Optional[str] = None
        self._rr_init_tickets: Optional[int] = None
        self._rr_refresh_pending: bool = False
        self._rr_no_medal_polls: int = 0
        self._rr_pending_target_index: Optional[int] = None
        self._rr_exit_four_remaining: int = 0
        self._rr_exit_four_reentry_pending: bool = False
        self._rr_exit_four_done_count: int = 0
        self._rr_exit_four_idle_polls: int = 0
        self._rr_main_pan_waits: int = 0
        self._main_nav_pan_waits: int = 0
        # 英杰试炼（HeroTest）确定性多场闭环状态：
        # 对齐 OAS HeroTest/script_task.py，按配置 layer / limit_count / limit_time / skill_mode / lock_team_enable
        # 切换英杰 -> 进对应副本 -> 对齐锁阵容 -> 核验门票/满级 -> 连续开战与战后按策略选祝福，
        # 直到打满次数/超时/门票耗尽/满级再安全返庭院，杜绝打 1 场或在挑战入口误退。
        self._ht_battles_fought: int = 0
        self._ht_battles_won: int = 0
        self._ht_battles_settled: int = 0
        self._ht_fire_clicked: bool = False
        self._ht_fire_clicked_at: float = 0.0
        self._ht_fire_wait_polls: int = 0
        self._ht_fire_inert_retries: int = 0
        self._ht_battle_entered_for_round: bool = False
        self._ht_last_outcome: Optional[str] = None
        self._ht_lock_clicks: int = 0
        self._ht_zero_ticket_polls: int = 0
        self._ht_bless_card_clicked: bool = False
        self._ht_switch_tries: int = 0
        # 御灵之境（GoryouRealm）确定性多场闭环状态：
        # 对齐 OAS GoryouRealm/script_task.py，按配置 goryou_class / limit_count / limit_time / lock_team_enable
        # 庭院 -> 探索 -> 御灵 -> 选对应御灵与三层 -> 对齐锁阵容 -> 连续开战并统计结算场次，
        # 直到打满 limit_count / 达到 limit_time / 门票耗尽 / 动作预算留出返庭院余量后再安全返庭院。
        self._gr_lifecycle_complete: bool = False
        self._gr_battles_fought: int = 0
        self._gr_battles_won: int = 0
        self._gr_battles_settled: int = 0
        self._gr_fire_clicked: bool = False
        self._gr_fire_clicked_at: float = 0.0
        self._gr_fire_wait_polls: int = 0
        self._gr_fire_inert_retries: int = 0
        self._gr_battle_entered_for_round: bool = False
        self._gr_last_outcome: Optional[str] = None
        self._gr_lock_clicks: int = 0
        self._gr_enter_boss_tries: int = 0
        self._gr_hit_configured_time_limit: bool = False
        # 探索（Exploration）确定性闭环状态：
        # 对齐 OAS Exploration/script_task.py，支持精准定向翻页选章（绝不误点当前屏其他章节）、
        # 入口章名二次校验、单刷/队长邀请好友/队员接邀、加成开关、打满 minions_cnt/limit_time、
        # 小纸人/宝箱/UP筛选/自动轮换狗粮与安全退章返庭院。
        self._exp_battles_fought: int = 0
        self._exp_battles_settled: int = 0
        self._exp_swipes: int = 0
        self._exp_chapter_swipes: int = 0
        self._exp_chapter_stall_count: int = 0
        self._exp_last_visible_chapters: Optional[tuple[int, ...]] = None
        self._exp_chapter_unavailable: bool = False
        self._exp_chapter_tab_clicked: bool = False
        self._exp_last_monster_type: str = ""
        self._exp_boss_settled: bool = False
        self._exp_post_boss_polls: int = 0
        self._exp_need_exit_chapter: bool = False
        self._exp_invited_once: bool = False
        self._exp_entrance_mismatch_retries: int = 0
        self._exp_wait_start_mono: float = time.monotonic()
        self._pre_task_buffs_handled: bool = False
        self._exp_buffs_opened: list[str] = []
        self._post_task_buffs_closed: bool = False
        self._exp_scrolls_yield: Optional[dict[str, Any]] = None
        self._exp_hit_configured_time_limit: bool = False
        self._exp_fill_exhausted_until: float = 0.0
        self._exp_last_fill_mono: float = 0.0
        self._exp_last_fill_count: int = 0
        self._exp_toggle_retry_after_fill: int = 0
        # 版本活动（VersionActivity：倚梦飞行 -> 绮想之夜探索 / 安可合战战斗）确定性闭环状态：
        self._va_card_battles_settled: int = 0
        self._va_trial_battles_settled: int = 0
        self._va_battles_settled: int = 0
        self._va_done_modes: set[str] = set()
        self._va_fire_clicked: bool = False
        self._va_fire_mode: Optional[str] = None
        self._va_fire_clicked_at: float = 0.0
        self._va_fire_wait_polls: int = 0
        self._va_fire_inert_retries: int = 0
        self._va_battle_entered_for_round: bool = False
        self._va_last_outcome: Optional[str] = None
        self._va_map_go_clicked_at: float = 0.0
        self._va_map_go_waits: int = 0
        self._va_courtyard_scan_tries: int = 0
        self._va_overview_swipes: int = 0
        self._va_safe_event_inert_clicks: int = 0
        self._va_last_safe_event_sig: Optional[tuple[str, tuple[int, int, int, int]]] = None
        self._va_map_unloaded_waits: int = 0
        self._va_map_reenter_count: int = 0
        self._va_map_stuck_aborted: bool = False
        self._va_frame_cache: Optional[tuple[tuple[Any, ...], dict[str, Any]]] = None

    def bind_live_runner(self, live_runner) -> "HybridTeacherPolicy":
        self.live = live_runner
        if live_runner is None:
            return self

        # 实机绑定时确保 OAS RuleOcr 全部走 Tomoe AI 集成 OCR（:22271 HTTP + 本地 ONNX 回退），不再走 OAS 22268
        runner_obj = getattr(live_runner, "runner", None)
        dev_obj = getattr(runner_obj, "device", None)
        if (
            dev_obj is not None
            and type(dev_obj).__name__ != "SimpleNamespace"
            and os.environ.get("TOMOE_OCR_INTEGRATED") != "1"
        ):
            try:
                from vision.ocr_bridge import install_tomoe_ocr_bridge
                install_tomoe_ocr_bridge()
            except Exception:
                pass

        # 包装 _pick_unbanned：返庭院 / 战斗准备结算 / 地域鬼王闭环动作绝不被冻结 trace/live.py 的
        # 任务专属 prefer/defer 规则劫持回任务内按钮（例如 Pets 返庭院时被 cooldown_rerank 回 I_PET_FEAST）。
        orig_pick_unbanned = getattr(live_runner, "_pick_unbanned", None)
        if callable(orig_pick_unbanned):
            _PROTECTED_SOURCES = frozenset({
                "return_to_courtyard",
                "area_boss_return_courtyard",
                "area_boss_close_detail",
                "area_boss_select_boss",
                "area_boss_select_tab",
                "area_boss_open_filter",
                "area_boss_fire",
                "battle_prepare_click",
                "battle_settlement_click",
                "oas_modal_action",
            })

            def _wrapped_pick_unbanned(state, label, prob, source):
                if label is not None and source in _PROTECTED_SOURCES:
                    self._unban_labels(label)
                    return label, prob, source, None
                if label is None and source == "cooldown_exhausted":
                    return None, prob, "cooldown_exhausted", None
                if label is None and (
                    self._cr.pending
                    or self._cr.completed_emitted
                    or (self.task == "AreaBoss" and self._ab.challenges_done)
                ):
                    return None, prob, source, None
                return orig_pick_unbanned(state, label, prob, source)

            try:
                live_runner._pick_unbanned = _wrapped_pick_unbanned
            except Exception:
                pass

        # 包装 _identify_page 与 _settle_page：
        # 1) 未注册的"获得奖励"弹窗（I_UI_REWARD / I_UI_REWARD_NEW）立即识别为 page_reward，由结算处理器 1 拍收掉；
        # 2) 静态未注册弹窗（如花合战 3 选 1 领奖弹窗）连续 3 拍画面像素稳定即结束 settle（8s 替代 60s），避免拖爆 360s 超时。
        last_settled_page: list[Optional[str]] = [None]
        in_settle_page: list[bool] = [False]
        orig_identify_page = getattr(live_runner, "_identify_page", None)
        if callable(orig_identify_page):
            def _identify_page_impl(settled=None):
                # 探索（Exploration）高频内页快捷识别：先以单次批量匹配判定章节内页/入口/退出框，
                # 避免先跑 OAS 全量双帧识页 + 60 模板 _rule_page_latch 再被覆写（每步立省 ~1.1s）
                if self.task == "Exploration":
                    runner_exp_id = getattr(live_runner, "runner", None)
                    if runner_exp_id is not None and hasattr(runner_exp_id, "prepare_appear_cache"):
                        self._rule_appears(
                            "I_BATTLE_INFO", "I_UI_REWARD_NEW", "I_UI_REWARD", "I_REWARD",
                            "I_WIN", "I_FALSE", "I_E_CHECK_EXIT", "I_E_EXIT_CONFIRM",
                            "I_E_OPEN_SETTINGS", "I_E_SETTINGS_BUTTON",
                            "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF",
                            "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                            "I_E_EXPLORATION_CLICK", "I_EXP_CREATE_TEAM",
                        )
                    if not self._rule_appears("I_BATTLE_INFO", "I_UI_REWARD_NEW", "I_UI_REWARD", "I_REWARD", "I_WIN", "I_FALSE"):
                        if self._rule_appears("I_E_CHECK_EXIT") and self._rule_appears("I_E_EXIT_CONFIRM"):
                            return "page_exp_exit"
                        if self._rule_appears("I_E_OPEN_SETTINGS"):
                            return "page_exp_settings"
                        if self._rule_appears(
                            "I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF",
                            "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                        ):
                            return "page_exp_main"
                        if self._rule_appears("I_E_EXPLORATION_CLICK", "I_EXP_CREATE_TEAM"):
                            return "page_exp_entrance"
                if self.task == "VersionActivity":
                    runner_va_id = getattr(live_runner, "runner", None)
                    if not self._rule_appears(
                        "I_BATTLE_INFO", "I_PREPARE_HIGHLIGHT", "I_PREPARE_DARK",
                        "I_UI_REWARD_NEW", "I_UI_REWARD", "I_REWARD", "I_WIN", "I_DE_WIN", "I_FALSE",
                    ):
                        if self._rule_appears("I_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_TOWN"):
                            pg_va_main = orig_identify_page(settled=settled)
                            if pg_va_main:
                                return pg_va_main
                        va_info_id = self._va_analyze_frame(runner_va_id)
                        va_pg = va_info_id.get("page")
                        if va_pg:
                            return va_pg
                pg = orig_identify_page(settled=settled)
                # 解决冻结 trace/live.py 中 I_BATTLE_START（战斗底部行动条图标）落入 page_exploration 探针，
                # 导致战斗过场/大招遮挡 I_BATTLE_INFO 单帧时误判 page_exploration、提前跳出 battle_wait
                # 并触发 6~58s 外部 LLM 甚至在战中误点 I_EXIT 的问题（回归：dc99dc4b / 6a9abff3 / e9fa17e8 / 2fa86258 / 10c5f64b）。
                if (
                    pg == "page_exploration"
                    and self._rule_appears("I_EXIT", "GB_EXIT", "I_BATTLE_INFO", "I_BATTLE_START")
                    and not self._rule_appears(
                        "I_CHECK_EXPLORATION",
                        "I_EXPLORATION_TITLE",
                        "I_EXPLORATION_GOTO_REALM_RAID",
                        "I_EXPLORATION_GOTO_SOUL_ZONE",
                        "I_EXPLORATION_GOTO_AREA_BOSS",
                        "I_EXPLORATION_GOTO_AWAKE_ZONE",
                        "I_EXPLORATION_GOTO_SECRET_ZONES",
                        "I_E_EXPLORATION_OPEN",
                        "I_E_EXPLORATION_CLICK",
                        "I_NORMAL_BATTLE_BUTTON",
                        "I_BOSS_BATTLE_BUTTON",
                        "I_E_SETTINGS_BUTTON",
                        "I_E_AUTO_ROTATE_ON",
                        "I_E_AUTO_ROTATE_OFF",
                    )
                ):
                    return "page_battle_prepare" if self._rule_appears("I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT") else "page_battle"
                if pg is None and self._rule_appears("I_UI_REWARD_NEW", "I_UI_REWARD", "I_REWARD", "I_REWARD_GOLD"):
                    return "page_reward"
                if pg is None and self.task == "Delegation" and self._rule_appears("I_REWARDS_CHAT", "I_REWARDS_MIN"):
                    return "page_delegation"
                if pg is None and self.task == "Hyakkiyakou" and self._rule_appears("I_HSTART", "I_HTITLE", "I_HEND"):
                    return "page_hyakkiyakou"
                # 解决冻结 trace/live.py 中 I_FORM_TEAM 先于 page_soul_zones 误判为 page_awake_zones 的问题
                if (
                    self.task in ("FallenSun", "EternitySea", "Orochi", "TrueOrochi")
                    and pg in (None, "page_awake_zones")
                    and not self._rule_appears("I_CHECK_AWAKE", "I_FIRE_KIRIN", "I_WIND_KIRIN", "I_WATER_KIRIN", "I_LIGHTNING_KIRIN")
                    and self._rule_appears(
                        "I_FALLEN_SUN_FIRE", "I_FALLEN_SUN_LOCK", "I_FALLEN_SUN_UNLOCK",
                        "I_OROCHI_FIRE", "I_ETERNITY_SEA_FIRE", "I_FORM_TEAM", "I_CHECK_SOUL_ZONES",
                    )
                ):
                    return "page_soul_zones"
                if self.task == "OtherWorldTwilight" and self._rule_appears("I_OWT_FIRE", "I_OWT_TEAM", "I_OWT_CHECK_MAP"):
                    return "page_owt"
                if self.task == "HeroTest":
                    if (
                        not self._any_battle_or_settlement_visible()
                        and not self._rule_appears("I_BCMJ_SKILL_ADD_CONFIRM")
                        and self._rule_appears(
                            "I_CHECK_HERO1_EXP", "I_CHECK_HERO1_SKILL",
                            "I_CHECK_HERO2_EXP", "I_CHECK_HERO2_SKILL",
                            "I_BATTLE", "I_BCMJ_BATTLE",
                        )
                    ):
                        return "page_hero_mode"
                    if (
                        pg is None
                        and not self._any_battle_or_settlement_visible()
                        and not self._rule_appears("I_BCMJ_SKILL_ADD_CONFIRM")
                        and self._rule_appears(
                            "I_CHECK_HERO_TEST", "I_CHECK_HERO1", "I_CHECK_HERO2",
                            "I_GBB", "I_BCMJ", "I_ENTER_CCSL", "I_ENTER_MXMJ",
                        )
                    ):
                        return "page_hero_test"
                if self._rule_appears(
                    "I_CHESS_EXIT_TO_LOBBY", "I_CHESS_EXIT_TO_LOBBY_2",
                    "I_REWARD_CHESS", "I_CHECK_CHESS_RANK", "I_CHESS_RANK_GOTO_LOBBY",
                ):
                    return "page_chess_result"
                if self.task == "Chess":
                    if self._rule_appears("I_CHECK_CHESS_BATTLE"):
                        return "page_chess_battle"
                    if self._rule_appears("I_CHECK_CHESS", "I_CHESS_START"):
                        return "page_chess"
                    if self._rule_appears("I_CHECK_ENTERTAINMENT", "I_ENTERTAINMENT_GOTO_CHESS"):
                        return "page_entertainment"
                elif pg is None:
                    if self._rule_appears("I_CHECK_CHESS", "I_CHESS_START"):
                        return "page_chess"
                    if self._rule_appears("I_CHECK_ENTERTAINMENT", "I_ENTERTAINMENT_GOTO_CHESS"):
                        return "page_entertainment"
                if self.task == "WeeklyTrifles" and self._rule_appears("I_CHECK_TOUCH_FISH", "I_WT_SAVE_ALL", "I_WT_TF_GOTO_MAIN"):
                    return "page_touch_fish"
                if self.task == "Dokan" and pg is None:
                    if self._rule_appears(
                        "I_RYOU_DOKAN_CHECK",
                        "I_RYOU_DOKAN_CENTER_TOP",
                        "I_RYOU_DOKAN_START_CHALLENGE",
                        "I_RYOU_DOKAN_GATHERING",
                    ):
                        return "page_dokan"
                    if self._rule_appears(
                        "I_RYOU_DOKAN_FOUND_DOKAN",
                        "I_RYOU_DOKAN_FINDING_DOKAN",
                        "I_RYOU_DOKAN_CREATE_DOKAN",
                    ):
                        return "page_dokan_map"
                if (
                    self.task == "DraftDuel"
                    and pg is None
                    and not self._any_battle_or_settlement_visible()
                    and self._rule_appears("I_POST_DRAFT_ROSTER", "I_DRAFT_NOT_OPEN", "I_LOBBY_BATTLE")
                ):
                    return "page_draft_duel"
                if self.task == "KekkaiUtilize" or self.task == "KekkaiActivation":
                    if pg is None:
                        if self._rule_appears("I_AP_EXTRACT"):
                            return "page_gr_ap_box"
                        if self._rule_appears("I_EXP_EXTRACT"):
                            return "page_gr_exp_jug"
                if self.task == "Secret" and pg is None:
                    if self._rule_appears("I_SE_FIRE", "I_SE_PLACEMENT", "I_WQSE_SPECIAL_FIRE"):
                        return "page_secret_chapter"
                # 解决冻结 trace/live.py 中 I_FIRE 命中 page_area_boss 导致寮突破/个人突破「进攻」浮窗被误判为地域鬼王的问题
                if (
                    self.task == "RyouToppa"
                    and pg in (None, "page_realm_raid", "page_area_boss")
                    and not self._any_battle_or_settlement_visible()
                    and not self._rule_appears("I_REAL_RAID_REFRESH", "I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED")
                    and self._rule_appears(
                        "I_TOPPA_RECORD",
                        "I_RYOU_REWARD",
                        "I_RYOU_REWARD_90",
                        "I_SELECT_RYOU_BUTTON",
                        "I_NO_SELECT_RYOU",
                        "I_START_TOPPA_BUTTON",
                        "I_GUILD_ORDERS_REWARDS",
                        "I_SUCCESS_PENETRATION",
                        "I_TOPPA_LOCK_TEAM",
                        "I_TOPPA_UNLOCK_TEAM",
                    )
                ):
                    return "page_kekkai_toppa"
                if (
                    self.task == "RealmRaid"
                    and pg in (None, "page_area_boss")
                    and not self._any_battle_or_settlement_visible()
                    and not self._rule_appears("I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED")
                    and self._rule_appears(
                        "I_CHECK_REALM_RAID",
                        "I_REAL_RAID_REFRESH",
                        "I_RR_FIRE",
                        "I_FIRE",
                        "I_MEDAL_0",
                        "I_MEDAL_1",
                        "I_MEDAL_2",
                        "I_MEDAL_3",
                        "I_MEDAL_4",
                        "I_MEDAL_5",
                    )
                ):
                    return "page_realm_raid"
                if self.task == "Duel":
                    if self._rule_appears("I_D_VICTORY", "I_D_FAIL", "I_D_WIN_SHARE"):
                        return "page_battle_result"
                    if pg in (None, "page_shikigami_records") and self._rule_appears(
                        "I_CHECK_DUEL", "I_D_HELP", "I_D_BATTLE", "I_D_BATTLE2",
                        "I_D_BATTLE_PROTECT", "I_BATTLE_WITH_TRAIN", "I_BATTLE_WITH_TRAIN2",
                    ):
                        return "page_duel"
                if self.task == "SoulsTidy" and pg is None:
                    if self._rule_appears(
                        "I_ST_CAT",
                        "I_ST_ABANDONED_SELECTED",
                        "I_ST_DONATE",
                        "I_ST_GOD_PRESENT",
                        "I_ST_LUCK",
                        "I_ST_SMALL_LUCK",
                        "I_ST_UNSELECTED",
                        "I_ST_SOUL_OVERFLOW",
                    ) or self._souls_feed_identity(getattr(live_runner, "runner", None)) > 0:
                        return "page_souls"
                if self.task == "Exploration":
                    if self._rule_appears("I_E_CHECK_EXIT") and self._rule_appears("I_E_EXIT_CONFIRM"):
                        return "page_exp_exit"
                    if self._rule_appears("I_E_OPEN_SETTINGS"):
                        return "page_exp_settings"
                    if pg in (None, "page_exploration") and self._rule_appears(
                        "I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF",
                        "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                    ):
                        return "page_exp_main"
                    if (
                        pg in (None, "page_exploration", "page_exp_entrance", "page_battle_team")
                        and not self._rule_appears("I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF")
                        and self._rule_appears(
                            "I_GI_EMOJI_1", "I_GI_EMOJI_2", "I_ADD_1", "I_ADD_2",
                            "I_ADD_NEW_1", "I_ADD_NEW_2", "I_ADD_NEW_3", "I_ADD_NEW_4",
                            "I_GI_IN_ROOM", "I_INVITE_ENSURE", "I_LOAD_FRIEND",
                        )
                    ):
                        return "page_battle_team"
                    if pg in (None, "page_exploration") and self._rule_appears("I_E_EXPLORATION_CLICK", "I_EXP_CREATE_TEAM"):
                        return "page_exp_entrance"
                if self.task == "WantedQuests":
                    if self._rule_appears("I_E_CHECK_EXIT") and self._rule_appears("I_E_EXIT_CONFIRM"):
                        return "page_exp_exit"
                    if pg in (None, "page_exploration", "page_wanted") and self._rule_appears(
                        "I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF",
                        "I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON",
                    ):
                        return "page_exp_main"
                    if pg in (None, "page_exploration", "page_wanted") and self._rule_appears("I_E_EXPLORATION_CLICK"):
                        return "page_exp_entrance"
                    if self._rule_appears("I_WQC_FIRE"):
                        return "page_wanted_challenge"
                    if pg in (None, "page_wanted") and self._rule_appears(
                        "I_WQSE_FIRE", "I_SE_FIRE", "I_WQSE_SPECIAL_FIRE",
                    ):
                        return "page_secret_chapter"
                    if self._rule_appears(
                        "I_TRACE_TRUE", "I_TRACE_FALSE", "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4",
                    ) or (
                        pg in (None, "page_wanted", "page_exploration")
                        and self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED")
                        and self._wq_parse_detail_ocr(getattr(live_runner, "runner", None)) is not None
                    ):
                        return "page_wanted_detail"
                    if pg in (None, "page_main") and self._wq_is_panel_open(getattr(live_runner, "runner", None)):
                        return "page_wanted"
                # OpenCV + 本地集成 OCR 兜底：仅在 OAS 模板未识别出页面且有真实 1280x720 画面时启用，不走 22268
                if pg is None:
                    dev = getattr(getattr(live_runner, "runner", None), "device", None)
                    img = getattr(dev, "image", None)
                    if (
                        img is not None
                        and getattr(img, "shape", None) == (720, 1280, 3)
                        and str(getattr(img, "dtype", "")) == "uint8"
                    ):
                        try:
                            import cv2
                            from vision.ocr_bridge import get_tomoe_ocr_proxy
                            # 仅扫底部结算提示带（低耗时 <20ms），避免每拍全图 OCR 拖慢循环
                            strip_rgb = img[600:715, 360:920]
                            txt, sc = get_tomoe_ocr_proxy().ocr_single_line(strip_rgb)
                            if txt and sc >= 0.65 and any(
                                k in txt for k in ("点击屏幕继续", "点击屏暮继续", "点击继续", "屏幕继续")
                            ):
                                return "page_battle_result"
                        except Exception:
                            pass
                return pg

            def _wrapped_identify_page(settled=None):
                res = _identify_page_impl(settled=settled)
                # 同步非 settle 步（如冷启动首步 i=0 或 wait 后）的当前页，避免点击后 settle poll=0 误判为“新页”而提前返回旧页
                if res is not None and not in_settle_page[0]:
                    last_settled_page[0] = res
                return res

            try:
                live_runner._identify_page = _wrapped_identify_page
            except Exception:
                pass

        # 包装 _exploration_chapter_select：过滤掉探索界面上的非章节活动横幅（如「英杰试炼」），
        # 按用户配置的 exploration_level 定向翻页直到命中目标章才点击，绝不误点当前屏的其他章节！
        if self.task == "Exploration":
            orig_exp_select = getattr(live_runner, "_exploration_chapter_select", None)
            if callable(orig_exp_select):
                def _wrapped_exploration_chapter_select():
                    r = getattr(live_runner, "runner", None)
                    if r is None:
                        return orig_exp_select()
                    return self._exp_select_target_chapter(r)

                try:
                    live_runner._exploration_chapter_select = _wrapped_exploration_chapter_select
                except Exception:
                    pass

        # 包装 _battle_exit_confirm_visible：避免冻结 trace/live.py 中的红+金纯色启发式
        # 在式神委派地图等非战斗页误报「确认退出战斗吗？」导致 37 轮 BATTLE_EXIT_CANCEL 死循环；
        # 战后返庭院（含探索主动退章/退出确认）期间亦不再误触发取消。
        orig_battle_exit = getattr(live_runner, "_battle_exit_confirm_visible", None)
        if callable(orig_battle_exit):
            exit_fire_count = {"n": 0}

            def _wrapped_battle_exit_confirm_visible() -> bool:
                if self._rr_exit_four_active():
                    exit_fire_count["n"] = 0
                    return False
                if self._cr.pending and (not self._generic_battle_entered or self._generic_battle_saw_settlement):
                    exit_fire_count["n"] = 0
                    return False
                if (
                    self.task == "Exploration"
                    and not self._exp_need_exit_chapter
                    and not self._cr.pending
                    and self._rule_appears("I_E_EXIT_CANCEL")
                ):
                    exit_fire_count["n"] += 1
                    return exit_fire_count["n"] <= 2
                cur_pg = None
                try:
                    r_obj = getattr(live_runner, "runner", None)
                    if r_obj is not None and hasattr(r_obj, "ui_get_current_page"):
                        raw_p = r_obj.ui_get_current_page()
                        cur_pg = getattr(raw_p, "name", None) or (str(raw_p) if raw_p is not None else None)
                except Exception:
                    cur_pg = None
                # 严禁在尚未进入战斗准备/战斗中（如真蛇 I_ST_FIRE 挑战确认、组队单人开战确认 page_battle_team / page=None）时
                # 把开战确认框的黄色「确定」(与 I_EXIT_ENSURE 同模板) 误判为「确认退出战斗」而强点左侧「取消」！
                in_real_combat = (
                    bool(self._generic_battle_entered and not self._generic_battle_saw_settlement)
                    or (
                        self.task == "AreaBoss"
                        and self._ab.in_active_fight
                        and (self._ab.current_fight_prepare_clicked or self._ab.current_fight_saw_combat)
                    )
                    or self._rule_appears("I_BATTLE_INFO")
                    or cur_pg in ("page_battle", "page_battle_prepare")
                )
                if not in_real_combat:
                    exit_fire_count["n"] = 0
                    return False
                if self._rule_appears("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW"):
                    exit_fire_count["n"] += 1
                    return exit_fire_count["n"] <= 3
                if cur_pg not in ("page_battle", "page_battle_prepare"):
                    exit_fire_count["n"] = 0
                    return False
                if exit_fire_count["n"] >= 2:
                    return False
                res = bool(orig_battle_exit())
                if res:
                    exit_fire_count["n"] += 1
                else:
                    exit_fire_count["n"] = 0
                return res

            try:
                live_runner._battle_exit_confirm_visible = _wrapped_battle_exit_confirm_visible
            except Exception:
                pass

        orig_settle_page = getattr(live_runner, "_settle_page", None)
        if callable(orig_settle_page):
            # OAS get_current_page() 内部已执行双帧连续复核（navigator._detect_pages），
            # 对以下低抖动菜单/地图/结算页在页面切换后 1 轮 OAS 复核即等价于实机 2 帧连续一致；
            # 若仍停留在点击前同页、来自单帧 rule_page_latch 或处于战斗/准备页，则要求 2 轮（实机 2~4 帧）。
            _FAST_SINGLE_SETTLE_PAGES = frozenset({
                "page_main",
                "page_exploration",
                "page_exp_entrance",
                "page_exp_main",
                "page_exp_exit",
                "page_kekkai_toppa",
                "page_realm_raid",
                "page_area_boss",
                "page_area_boss_detail",
                "page_town",
                "page_guild",
                "page_guild_realm",
                "page_guild_realm_growth",
                "page_guild_realm_utilize",
                "page_guild_card",
                "page_wanted",
                "page_delegation",
                "page_mall",
                "page_activity",
                "page_act_list",
                "page_version_activity_hub",
                "page_version_activity_explore",
                "page_version_activity_map",
                "page_version_activity_event",
                "page_version_activity_trial",
                "page_demon_encounter",
                "page_draft_duel",
                "page_hero_test",
                "page_hero_mode",
                "page_soul_zones",
                "page_orochi",
                "page_awake_zones",
                "page_battle_result",
                "page_reward",
            })

            def _frame_sig():
                dev = getattr(getattr(live_runner, "runner", None), "device", None)
                img = getattr(dev, "image", None)
                if img is None or not hasattr(img, "shape"):
                    return None
                try:
                    # 下采样 1/16 步长，毫秒级检测静态画面
                    return img[::16, ::16].astype("int16")
                except Exception:
                    return None

            def _wrapped_settle_page(i: int, settled_hint=None):
                runner = getattr(live_runner, "runner", None)
                if runner is None:
                    return orig_settle_page(i, settled_hint=settled_hint)
                stop_ev = getattr(live_runner, "stop_event", None)
                emit_fn = getattr(live_runner, "_emit", None)
                stats = getattr(live_runner, "stats", None)
                try:
                    settle_sleep_s = max(
                        0.05,
                        min(1.0, float(os.environ.get("TOMOE_SETTLE_SLEEP_S", "0.15") or 0.15)),
                    )
                except ValueError:
                    settle_sleep_s = 0.15
                need_override: Optional[int] = None
                _ovr_raw = os.environ.get("TOMOE_SETTLE_NEED_OVERRIDE", "").strip()
                if _ovr_raw:
                    try:
                        need_override = max(1, min(3, int(_ovr_raw)))
                    except ValueError:
                        need_override = None
                prev_settled = last_settled_page[0]
                stable = 0
                null_static = 0
                last = None
                last_sig = None
                page = None
                in_settle_page[0] = True
                try:
                    for poll in range(14):
                        if stop_ev is not None and stop_ev.is_set():
                            break
                        if poll > 0:
                            time.sleep(settle_sleep_s)
                            try:
                                runner.screenshot()
                            except Exception:
                                pass
                        _settled = settled_hint if poll == 0 else True
                        fills_before = int(stats.get("rule_page_fills", 0) or 0) if isinstance(stats, dict) else 0
                        page = live_runner._identify_page(settled=_settled)
                        from_rule_latch = (
                            isinstance(stats, dict)
                            and int(stats.get("rule_page_fills", 0) or 0) > fills_before
                        )
                        if page is not None and page == last:
                            stable += 1
                        else:
                            stable = 1 if page is not None else 0
                        if need_override is not None:
                            need_stable = need_override
                        elif page is None:
                            need_stable = 2
                        elif (
                            page in _FAST_SINGLE_SETTLE_PAGES
                            and not from_rule_latch
                            and (poll > 0 or page != prev_settled)
                            # 点完章节入口「探索」按钮后，入口浮窗收起会短暂透出 1 帧底层 page_exploration 再切入 page_exp_main；
                            # 绝不可在 poll=0 单帧误判已落回大地图，必须再复核 1 帧避免章节内误跑选章滑屏！
                            and not (poll == 0 and prev_settled == "page_exp_entrance" and page == "page_exploration")
                        ):
                            need_stable = 1
                        else:
                            need_stable = 2
                        if callable(emit_fn):
                            try:
                                emit_fn(type="settle", i=i, poll=poll, page=page, stable=stable, need=need_stable)
                            except Exception:
                                pass
                        if page is not None and stable >= need_stable:
                            last_settled_page[0] = page
                            if isinstance(stats, dict):
                                stats["transition_settles"] = int(stats.get("transition_settles", 0) or 0) + 1
                            return page
                        if page is None:
                            if self.task == "DraftDuel" and poll >= 1:
                                dd_active = bool(
                                    getattr(self, "_dd_start_clicked", False)
                                    or getattr(self, "_dd_entered_draft", False)
                                    or getattr(self, "_dd_combat_entered", False)
                                )
                                if not dd_active and hasattr(runner, "_round_number") and callable(runner._round_number):
                                    try:
                                        dd_active = runner._round_number() is not None
                                    except Exception:
                                        dd_active = False
                                if dd_active:
                                    break
                            sig = _frame_sig()
                            is_dark_fade = False
                            if sig is not None:
                                try:
                                    is_dark_fade = float(sig.mean()) < 28.0
                                except Exception:
                                    is_dark_fade = False
                            if (
                                not is_dark_fade
                                and sig is not None
                                and last_sig is not None
                                and sig.shape == last_sig.shape
                            ):
                                try:
                                    diff = float(abs(sig - last_sig).mean())
                                except Exception:
                                    diff = 999.0
                                if diff < 3.0:
                                    null_static += 1
                                else:
                                    null_static = 0
                            else:
                                null_static = 0
                            last_sig = None if is_dark_fade else sig
                            # 暗屏过场动画（如庭院->探索 ~1.5s 黑屏淡入）绝不可误判为静态未注册弹窗而提前跳出 settle
                            if (
                                (not is_dark_fade and null_static >= 2 and poll >= 2)
                                or (not is_dark_fade and poll >= 5 and last is None and stable == 0)
                                or (is_dark_fade and poll >= 8)
                            ):
                                break
                        else:
                            null_static = 0
                            last_sig = None
                        last = page
                    if page is not None:
                        last_settled_page[0] = page
                        if isinstance(stats, dict):
                            stats["transition_settles"] = int(stats.get("transition_settles", 0) or 0) + 1
                    return page
                finally:
                    in_settle_page[0] = False

            try:
                live_runner._settle_page = _wrapped_settle_page
            except Exception:
                pass

        # 包装 _hard_close_settings_overlay：
        # 冻结 trace/live.py 在每次任务启动时会盲点右上角 (1220, 55)/(1235, 48)，在庭院会正好点开右上角聊天/对话图标并触发 60s 连点保护。
        # 若当前已处于庭院（含卷轴收起态）或任何已识别的常规页面，直接跳过盲点，绝不误开对话窗口；
        # 若刚初始化首帧为过渡态 None，则先短等重截最多 2 帧复核，避免冷启动误触发 12 秒连点卡顿。
        orig_hard_close_settings = getattr(live_runner, "_hard_close_settings_overlay", None)
        if callable(orig_hard_close_settings):
            def _wrapped_hard_close_settings_overlay(reason: str = "start") -> bool:
                runner = getattr(live_runner, "runner", None)
                dev = getattr(runner, "device", None) if runner is not None else None
                if runner is not None and dev is not None and getattr(dev, "image", None) is None and hasattr(runner, "screenshot"):
                    try:
                        runner.screenshot()
                    except Exception:
                        pass

                def _probe_clean_page() -> tuple[bool, Optional[str]]:
                    if self._settings_overlay_visible():
                        return False, "settings_overlay"
                    cur_page = None
                    if runner is not None:
                        for pg_fn_name in ("ui_get_current_page", "get_current_page"):
                            pg_fn = getattr(runner, pg_fn_name, None)
                            if callable(pg_fn):
                                try:
                                    raw_pg = pg_fn()
                                    if raw_pg is not None:
                                        cur_page = getattr(raw_pg, "name", None) or str(raw_pg)
                                        break
                                except Exception:
                                    pass
                    on_collapsed_yard = False
                    if runner is not None and not cur_page:
                        try:
                            from tasks.GameUi.courtyard import collapsed_scroll_button
                            on_collapsed_yard = collapsed_scroll_button(runner) is not None
                        except Exception:
                            on_collapsed_yard = False
                    chat_open = self._rule_appears("I_CHAT_CLOSE_BUTTON", "I_HARVEST_CHAT_CLOSE")
                    if cur_page or on_collapsed_yard or self._is_courtyard_confirmed() or chat_open:
                        label = cur_page or ("page_main" if (on_collapsed_yard or not chat_open) else "chat_open")
                        return True, label
                    return False, None

                is_clean, clean_label = _probe_clean_page()
                if (
                    not is_clean
                    and runner is not None
                    and hasattr(runner, "screenshot")
                    and getattr(getattr(dev, "image", None), "shape", None) == (720, 1280, 3)
                ):
                    for _retry in range(2):
                        time.sleep(0.25)
                        try:
                            runner.screenshot()
                        except Exception:
                            break
                        is_clean, clean_label = _probe_clean_page()
                        if is_clean:
                            break

                if is_clean:
                    stats = getattr(live_runner, "stats", None)
                    if isinstance(stats, dict):
                        stats["settings_overlay"] = "skipped_clean_page"
                    self._emit(
                        type="settings_overlay",
                        event="skipped_clean_page",
                        reason=reason,
                        page=clean_label,
                    )
                    return False
                if clean_label == "settings_overlay" and runner is not None:
                    # 设置界面已精确识出：直接点设置右上角红叉 I_UI_BACK_RED，绝不盲点 (1220, 55)
                    rule_close = self.live._resolve_rule("I_UI_BACK_RED") if hasattr(self.live, "_resolve_rule") else getattr(runner, "I_UI_BACK_RED", None)
                    if rule_close is not None and hasattr(runner, "appear_then_click"):
                        try:
                            if runner.appear_then_click(rule_close):
                                stats = getattr(live_runner, "stats", None)
                                if isinstance(stats, dict):
                                    stats["settings_overlay"] = "closed_settings_panel"
                                self._emit(
                                    type="settings_overlay",
                                    event="closed_settings_panel",
                                    reason=reason,
                                    page="settings_overlay",
                                )
                                return True
                        except Exception:
                            pass
                return bool(orig_hard_close_settings(reason=reason))

            try:
                live_runner._hard_close_settings_overlay = _wrapped_hard_close_settings_overlay
            except Exception:
                pass

        if self.task == "AreaBoss":
            orig_q_stop = getattr(live_runner, "_queue_progress_stop", None)

            def _hooked_queue_progress_stop(page):
                nc_stop = self._consume_network_connecting_timeout_stop()
                if nc_stop is not None:
                    return nc_stop
                ab_stop = self._check_area_boss_courtyard_completion(page)
                if ab_stop is not None:
                    return ab_stop
                if callable(orig_q_stop):
                    return orig_q_stop(page)
                return None

            try:
                live_runner._queue_progress_stop = _hooked_queue_progress_stop
            except Exception:
                pass
            return self

        if self.task == "WeeklyPurchase":
            try:
                live_runner._wp_shrine_latched = 1
                live_runner._wp_want_leave_guild = False
            except Exception:
                pass

        if self.task == "DailyTrifles":
            try:
                live_runner._dt_want_leave_courtyard = False
            except Exception:
                pass

        # 其余 42 项常规任务：拦截全部 9 个内部进度早停钩子，强制先走安全路径返回庭院（page_main）
        # 并通过双帧庭院确认后才允许结束任务，避免停留在内页即被误判完成或污染下一个队列任务。
        # 同时包装主循环内抢跑的 _hard_* 辅助函数：返庭院期间一律停手；且结界寄养已挂出倒计时时立即放行早停。
        for hard_name in (
            "_hunt_hard_start_confirm",
            "_ku_hard_click_add",
            "_ku_hard_select_card",
            "_ku_hard_enter_realm",
            "_ku_hard_place_confirm",
            "_wp_hard_enter_shrine",
            "_wp_hard_leave_guild",
            "_dt_hard_enter_courtyard",
        ):
            orig_hard = getattr(live_runner, hard_name, None)
            if not callable(orig_hard):
                continue

            def _make_hard_guard(fn, hname):
                def _guarded_hard(*args, **kwargs):
                    if self._cr.pending or self._cr.completed_emitted:
                        return False
                    if self.task == "WeeklyPurchase" and hname in ("_wp_hard_enter_shrine", "_wp_hard_leave_guild"):
                        return False
                    if self.task == "DailyTrifles" and hname == "_dt_hard_enter_courtyard":
                        return False
                    if hname == "_ku_hard_click_add":
                        if self._kekkai_should_yield_for_auto_fill("page_guild_realm_growth"):
                            return False
                        fn_timer = getattr(live_runner, "_ku_foster_timer_visible", None)
                        fn_friend = getattr(live_runner, "_ku_in_friend_realm", None)
                        try:
                            if callable(fn_timer) and fn_timer():
                                return False
                            if callable(fn_friend) and fn_friend() and not self._rule_appears("I_UTILIZE_ADD"):
                                return False
                        except Exception:
                            pass
                    if hname == "_ku_hard_select_card" and self.task == "KekkaiUtilize":
                        return self._ku_select_best_card_max_yield(fn)
                    if hname == "_ku_hard_enter_realm" and self.task == "KekkaiUtilize":
                        st = getattr(live_runner, "stats", None) or {}
                        if int(st.get("ku_enter_not_landed") or 0) > 0 and self._ku_best_choice is not None:
                            self._ku_failed_choices.add((
                                str(self._ku_best_choice.get("group") or "same_server"),
                                str(self._ku_best_choice.get("card_type") or ""),
                                int(self._ku_best_choice.get("card_value") or 0),
                            ))
                            self._ku_best_choice = None
                            live_runner._ku_card_selected = False
                            if isinstance(st, dict):
                                st["ku_enter_not_landed"] = 0
                            return False
                    if hname == "_ku_hard_place_confirm":
                        fn_timer = getattr(live_runner, "_ku_foster_timer_visible", None)
                        fn_slot = getattr(live_runner, "_ku_foster_slot_available", None)
                        try:
                            slot_open = bool(callable(fn_slot) and fn_slot())
                            if callable(fn_timer) and fn_timer():
                                if not slot_open:
                                    return False
                            # 已点过确认且不再有确认框与「可放置」提示时停止盲点底部式神，交由 _kekkai_progress_stop 收尾返庭院
                            st = getattr(live_runner, "stats", None) or {}
                            if (
                                int(st.get("ku_confirm_click") or 0) >= 1
                                and not slot_open
                                and not self._rule_appears(
                                    "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
                                    "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL",
                                )
                            ):
                                return False
                        except Exception:
                            pass
                    return fn(*args, **kwargs)
                return _guarded_hard

            try:
                setattr(live_runner, hard_name, _make_hard_guard(orig_hard, hard_name))
            except Exception:
                pass

        # 包装 _demon_quota_exhausted：今日逢魔次数 0/1 耗尽时先锁定返庭院（page_demon_encounter->page_town->page_main），
        # 绝不在逢魔内页直接 break 滞留。
        orig_demon_quota = getattr(live_runner, "_demon_quota_exhausted", None)
        if callable(orig_demon_quota):
            def _wrapped_demon_quota_exhausted() -> bool:
                if self._cr.pending or self._cr.completed_emitted:
                    return False
                if bool(orig_demon_quota()):
                    self._latch_generic_courtyard_return(
                        "page_demon_encounter", "quota_exhausted", hook_name="_queue_progress_stop"
                    )
                    return False
                return False

            try:
                live_runner._demon_quota_exhausted = _wrapped_demon_quota_exhausted
            except Exception:
                pass

        # 包装 _demon_in_gather_courtyard：
        # 1) 返庭院中或本轮逢魔首领已打完结算（_generic_battle_saw_settlement=True）后，绝不再在战后集结场景原地傻等
        #    DE_GATHER_COURTYARD_WAIT，立即交由 HybridTeacherPolicy 关弹窗并沿 OAS 页面图安全返回庭院；
        # 2) 战前集结倒计时若连续等待超过上限或临近时间预算，也交回策略检查，避免 360s worker_timeout。
        orig_demon_gather = getattr(live_runner, "_demon_in_gather_courtyard", None)
        if callable(orig_demon_gather):
            def _wrapped_demon_in_gather_courtyard() -> bool:
                if self._cr.pending or self._cr.completed_emitted or self._generic_battle_saw_settlement:
                    return False
                eff_de_budget = self._effective_time_budget_s()
                if (time.monotonic() - self._started_monotonic) >= max(60.0, eff_de_budget - 60.0):
                    return False
                waits = int((getattr(live_runner, "stats", None) or {}).get("de_gather_waiting", 0) or 0)
                if waits >= 36:
                    return False
                return bool(orig_demon_gather())

            try:
                live_runner._demon_in_gather_courtyard = _wrapped_demon_in_gather_courtyard
            except Exception:
                pass

        # 包装 _ku_foster_timer_visible：
        # 在自家育成页（page_guild_realm_growth）只要 I_UTILIZE_ADD（"+"寄养位）仍可见，说明寄养位明确为空，
        # 绝不能被冻结 trace/live.py 宽 ROI (500,0,780,220) 误读自家结界卡剩余时间而伪报 foster_timer_preexist / hung！
        # 无论自家还是好友结界，只要 OAS 官方精确控件 O_UTILIZE_RES_TIME 读出正剩余时长，即铁证已寄养（不被误匹配的 I_U_ADD_2 掩盖）。
        orig_ku_timer = getattr(live_runner, "_ku_foster_timer_visible", None)
        if self.task == "KekkaiUtilize" and callable(orig_ku_timer):
            def _ku_res_time_positive() -> bool:
                r = getattr(live_runner, "runner", None)
                ocr = getattr(r, "O_UTILIZE_RES_TIME", None) if r is not None else None
                img = getattr(getattr(r, "device", None), "image", None) if r is not None else None
                if ocr is not None and img is not None:
                    try:
                        val = ocr.ocr(img)
                        from datetime import timedelta as _td
                        if isinstance(val, _td):
                            sec = int(round(val.total_seconds()))
                            if sec > 0:
                                stats = getattr(live_runner, "stats", None)
                                if isinstance(stats, dict):
                                    stats["ku_res_time"] = str(val)
                                self._record_kekkai_next_run(
                                    task="KekkaiUtilize",
                                    remaining_seconds=sec,
                                    source="foster_res_time",
                                    preserve_display=str(val),
                                )
                                return True
                            return False
                        sval = str(val or "").strip()
                        if sval and sval not in ("0", "00:00:00", "0:00:00") and ":" in sval:
                            stats = getattr(live_runner, "stats", None)
                            if isinstance(stats, dict):
                                stats["ku_res_time"] = sval
                            sec = parse_kekkai_duration_seconds(sval)
                            if sec:
                                self._record_kekkai_next_run(
                                    task="KekkaiUtilize",
                                    remaining_seconds=sec,
                                    source="foster_res_time",
                                    preserve_display=sval,
                                )
                            return True
                    except Exception:
                        pass
                return False

            def _wrapped_ku_foster_timer_visible() -> bool:
                if self._rule_appears("I_UTILIZE_ADD"):
                    return False
                in_friend = False
                for fn_nm in ("_ku_in_friend_realm", "_ku_friend_realm_name"):
                    fn = getattr(live_runner, fn_nm, None)
                    if callable(fn):
                        try:
                            if fn():
                                in_friend = True
                                break
                        except Exception:
                            pass
                stats_now = getattr(live_runner, "stats", None) or {}
                entered_from_empty = (
                    int(getattr(live_runner, "_ku_enter_click", 0) or 0) > 0
                    or int(stats_now.get("ku_enter_click") or 0) > 0
                )
                confirmed_now = (
                    bool(getattr(self, "_ku_placed_verified", False))
                    or int(getattr(live_runner, "_ku_confirm_click", 0) or 0) > 0
                    or int(stats_now.get("ku_confirm_click") or 0) > 0
                )
                if in_friend or entered_from_empty:
                    # 好友双坑位结界中，右侧坑位 (1140,117) 往往已被其他好友占用并带有倒计时，
                    # 而左侧 [友] 坑位 (I_U_ADD_2) 仍为空！若本轮从自家空 "+" 刚进入好友结界且尚未点击确认寄养，
                    # 绝不能把别人占坑的倒计时误当成自己已寄养而提前退出！
                    if entered_from_empty and not confirmed_now:
                        return False
                    if entered_from_empty and confirmed_now:
                        # 已确认放上式神后，同样不可用好友右侧坑位 O_UTILIZE_RES_TIME 覆盖我方刚满的 6 小时周期
                        if self._rule_appears("I_U_ADD_1"):
                            return False
                        return bool(orig_ku_timer())
                    # 未经本轮进入好友结界（例如复检已寄养好友结界），保留原有精确检测路径
                    if _ku_res_time_positive():
                        return True
                    # I_U_ADD_2 (threshold 0.7) 在好友结界已寄养后仍会误匹配右上角背景，
                    # 仅在明确出现 I_U_ADD_1 或同时存在「可放置」提示时才认为寄养位仍空。
                    if self._rule_appears("I_U_ADD_1"):
                        return False
                    if self._rule_appears("I_U_ADD_2"):
                        fn_slot = getattr(live_runner, "_ku_foster_slot_available", None)
                        try:
                            if callable(fn_slot) and fn_slot():
                                return False
                        except Exception:
                            pass
                    return bool(orig_ku_timer())
                # 自家育成页：右上角 (1140,117) O_UTILIZE_RES_TIME 确为「我的寄养」倒计时
                if _ku_res_time_positive():
                    return True
                return False

            try:
                live_runner._ku_foster_timer_visible = _wrapped_ku_foster_timer_visible
            except Exception:
                pass

        for hook_name in _CourtyardReturnLifecycle.PROGRESS_STOP_HOOKS:
            orig_fn = getattr(live_runner, hook_name, None)
            if not callable(orig_fn):
                continue

            def _make_wrapped(fn, hname):
                def _wrapped_stop(page):
                    return self._intercept_progress_stop(hname, fn, page)
                return _wrapped_stop

            try:
                setattr(live_runner, hook_name, _make_wrapped(orig_fn, hook_name))
            except Exception:
                pass
        return self

    def _ensure_base_model(self):
        if self.base_model is not None:
            return self.base_model
        from trace.model import PolicyModel
        if self.task in ("Chess", "DraftDuel"):
            spec_dir = MODEL_DIR / "chess_specialist"
            try:
                self.base_model = PolicyModel.load(spec_dir, 1)
                return self.base_model
            except Exception:
                pass
        self.base_model = PolicyModel.load(MODEL_DIR, 2)
        return self.base_model

    def _ensure_llm(self) -> Callable:
        if self._llm is None:
            self._llm = build_default_chain(role="teacher").as_callable()
        return self._llm

    def _emit(self, **ev):
        ev.setdefault("ts", time.time())
        try:
            self.sink(ev)
        except Exception:
            pass

    def _commit_pending_if_verified(self, state) -> None:
        """若上一步是 Teacher/OAS 动作且本帧确认画面发生变化（last_changed=True），记为成功样本。"""
        if self._pending_step is None:
            return
        pending = self._pending_step
        self._pending_step = None
        changed = getattr(state, "last_changed", None)
        page_now = getattr(state, "page", None)
        # 页面切换或双帧像素变化均为真实生效证据；未变化（changed is False）则丢弃不记
        if changed is True or (page_now and pending.get("page") and page_now != pending.get("page")):
            pending["outcome"] = "success"
            pending["verified"] = True
            pending["changed"] = True
            self._verified_steps.append(pending)

    def _rule_center(self, label: str) -> Optional[dict]:
        """从 OAS RuleImage 的真实匹配框 roi_front 提取中心坐标（绝不编造坐标）。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return None
        target = label.split(":", 1)[-1] if ":" in label else label
        if target in ("SETTLEMENT_RESULT_CONTINUE", "SETTLEMENT_CONTINUE"):
            return {"x": 640, "y": 660}
        rule = self.live._resolve_rule(target)
        if rule is None:
            return None
        roi = getattr(rule, "roi_front", None) or getattr(rule, "roi_back", None)
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            x, y, w, h = [int(v) for v in roi]
            if w > 0 and h > 0:
                return {"x": x + w // 2, "y": y + h // 2}
        return None

    def scan_visible_candidates(self, page: Optional[str], *, include_recovery: bool = False) -> list[str]:
        """在当前帧上扫描所有真实可见（appear==True）且安全可点的离散 OAS 候选动作。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return candidate_labels_for_page(self.task, page, self.oas_repo)

        runner = self.live.runner
        banned = set((getattr(self.live, "_click_cooldown", None) or {}).keys())
        # 先按 OAS 页面导航与脚本推荐顺序排候选，再补充该任务专属及少量常用返回/确认按钮
        # （避免遍历 runner 全部 200+ 无关全局属性导致图像服务帧过期与秒级延迟）
        ordered_probes = list(candidate_labels_for_page(self.task, page, self.oas_repo))
        pets_house_cv_ok = False
        if self.task == "Pets" and page == "page_main":
            if not self._rule_appears("I_PET_HOUSE") and hasattr(self.live, "_pets_bind_house_template"):
                try:
                    pets_house_cv_ok = bool(self.live._pets_bind_house_template())
                except Exception:
                    pets_house_cv_ok = False
            if "click:I_PET_HOUSE" in ordered_probes:
                ordered_probes.remove("click:I_PET_HOUSE")
            ordered_probes.insert(0, "click:I_PET_HOUSE")
        # 始终优先纳入任务专属脚本动作与实例显式挂载的 I_* 属性（兼容测试双替身与真实 OAS ScriptTask，
        # 同时避免在真实 ScriptTask 上盲扫 200+ 无关全局模板导致图像服务帧过期）
        allow_act_portals = self.task in ALLOWED_ACTIVITY_TASKS
        allowed_act_assets = frozenset({"I_ACT_LIST_EXPAND", "I_MAIN_GOTO_ACTIVITY"}) if allow_act_portals else frozenset()
        try:
            task_kn = extract_task_knowledge(self.task, self.oas_repo)
            for ta in list(task_kn.get("ordered_actions") or ()) + list((task_kn.get("asset_descriptions") or {}).keys()):
                lab = ta if str(ta).startswith("click:") else f"click:{ta}"
                tgt = lab.split(":", 1)[-1]
                if tgt.startswith("I_CHECK_") or (tgt in EXCLUDED_PORTAL_ASSETS and tgt not in allowed_act_assets):
                    continue
                if lab not in ordered_probes:
                    ordered_probes.append(lab)
        except Exception:
            pass
        for attr in sorted(getattr(runner, "__dict__", {}).keys()):
            if not attr.startswith("I_") or attr.startswith("I_CHECK_") or (attr in EXCLUDED_PORTAL_ASSETS and attr not in allowed_act_assets):
                continue
            cand = f"click:{attr}"
            if cand not in ordered_probes:
                ordered_probes.append(cand)
        if include_recovery:
            try:
                if hasattr(runner, "screenshot") and getattr(runner, "device", None) is not None:
                    runner.screenshot()
            except Exception:
                pass
            for rec_attr in (
                "I_UI_BACK_YELLOW",
                "I_UI_BACK_RED",
                "I_UI_BACK_BLUE",
                "I_BACK_BLUE",
                "I_TOWN_GOTO_MAIN",
                "I_UI_BACK_CIRCLE",
                "I_UI_CONFIRM",
                "I_UI_CONFIRM_SAMLL",
                "I_UI_CANCEL",
                "I_BACK_BL",
                "I_BACK_Y",
                "I_PREPARE_HIGHLIGHT",
                "I_WIN",
                "I_REWARD",
            ):
                rc = f"click:{rec_attr}"
                if rc not in ordered_probes:
                    ordered_probes.append(rc)

        visible: list[str] = []
        for lab in ordered_probes:
            if lab in banned:
                continue
            if action_policy.classify(lab) == "deny":
                continue
            target = lab.split(":", 1)[-1]
            if (target in EXCLUDED_PORTAL_ASSETS and target not in allowed_act_assets) or target.startswith("I_CHECK_"):
                continue
            if target in ("SETTLEMENT_RESULT_CONTINUE", "SETTLEMENT_CONTINUE"):
                if page in ("page_battle_result", "page_reward"):
                    visible.append("click:SETTLEMENT_RESULT_CONTINUE")
                continue
            if target == "I_PET_HOUSE" and pets_house_cv_ok and lab not in visible:
                visible.append(lab)
                continue
            rule = self.live._resolve_rule(target)
            if rule is None or not hasattr(rule, "match"):
                continue
            try:
                if runner.appear(rule):
                    visible.append(lab)
            except Exception:
                continue
        if self.task == "TalismanPass":
            if any(k in visible for k in ("click:I_TP_LEVEL_1", "click:I_TP_LEVEL_2", "click:I_TP_LEVEL_3")):
                # 花合战 3 选 1 领奖弹窗浮在 page_daily 之上，过滤掉被暗幕遮住的背景按钮，防止误点红点关掉弹窗
                modal_only = [
                    v for v in visible
                    if v in (
                        "click:I_OVERFLOW_CONFIRME",
                        "click:I_TP_LEVEL_2",
                        "click:I_TP_LEVEL_1",
                        "click:I_TP_LEVEL_3",
                    )
                ]
                if modal_only:
                    visible = sorted(
                        modal_only,
                        key=lambda x: (
                            0 if x == "click:I_OVERFLOW_CONFIRME" else
                            1 if x == "click:I_TP_LEVEL_2" else 2
                        ),
                    )
            elif "click:I_TP_LEVEL_2" in visible and "click:I_TP_SOUL_2" in visible:
                visible = [v for v in visible if v != "click:I_TP_SOUL_2"]
        if page in ("page_battle_prepare", "page_battle_team", "page_battle", "page_chess_battle"):
            # 战斗准备/战斗中/棋局内绝不向模型暴露返回按钮，防止误触「确认退出战斗吗？」弹窗
            non_back = [
                v for v in visible
                if not any(k in v for k in ("BACK_CIRCLE", "BACK_YELLOW", "BACK_RED", "BACK_BLUE", "GOTO_MAIN"))
            ]
            visible = non_back
        if self.task == "Delegation" and "click:I_REWARDS_MIN" in visible and len(visible) > 1:
            # I_REWARDS_MIN 在 OAS Delegation 中仅用于检测右侧委派列表已展开，点击它会把列表收起
            visible = [v for v in visible if v != "click:I_REWARDS_MIN"]
        if self.task == "WeeklyTrifles" and "click:I_WT_FOLD_WINDOW" in visible and len(visible) > 1:
            # I_WT_FOLD_WINDOW 在 OAS WeeklyTrifles 中代表左侧列表已展开，点击会折叠列表
            visible = [v for v in visible if v != "click:I_WT_FOLD_WINDOW"]
        if self.task == "OtherWorldTwilight" and "click:I_OWT_CHECK_MAP" in visible and len(visible) > 1:
            # I_OWT_CHECK_MAP 是 page_owt 页面状态锚点，并非可点击挑战按钮
            visible = [v for v in visible if v != "click:I_OWT_CHECK_MAP"]
        if self.task == "Chess" and page == "page_town":
            visible = [
                v for v in visible
                if v not in ("click:CHESS_MARKET_TOGGLE", "click:I_TOWN_GOTO_HYAKKIYAKOU", "click:I_TOWN_GOTO_MAIN")
            ]
        if self.task == "Chess" and page in ("page_chess", "page_chess_battle", None):
            visible = [
                v for v in visible
                if v not in ("click:I_CANCEL_WAITING", "click:I_DT_COURTYARD_BACK", "click:I_OPEN_LINEUP", "click:I_QUESTION_CHECK")
            ]
        if self.task == "Duel":
            # 绝不向模型暴露取消匹配/练习切磋/队伍切换按钮，避免取消匹配或死循环
            visible = [
                v for v in visible
                if v not in (
                    "click:I_EXIT_WAITING",
                    "click:I_BATTLE_WITH_TRAIN",
                    "click:I_BATTLE_WITH_TRAIN2",
                    "click:I_D_TEAM",
                    "click:I_D_TEAM_SWTICH",
                )
            ]
        if self.task == "DraftDuel":
            # I_DRAFT_NOT_OPEN/I_POST_DRAFT_ROSTER 是状态检测锚点，I_CANCEL_WAITING 会取消匹配
            visible = [
                v for v in visible
                if v not in ("click:I_DRAFT_NOT_OPEN", "click:I_POST_DRAFT_ROSTER", "click:I_CANCEL_WAITING")
            ]
        if self.task == "RealmRaid" and page == "page_realm_raid":
            if any(v.startswith("click:I_MEDAL_") or v == "click:I_FIRE" for v in visible):
                focused = [
                    v for v in visible
                    if v not in ("click:I_RR_PERSON", "click:I_UNLOCK", "click:I_LOCK", "click:I_FRESH", "click:I_RYOU_TOPPA", "click:I_REALM_RAID_GOTO_SHIKIGAMI_RECORDS")
                ]
                if focused:
                    visible = sorted(
                        focused,
                        key=lambda x: (0 if x == "click:I_FIRE" else 1 if x.startswith("click:I_MEDAL_") else 2),
                    )
        return visible

    def _canonical_archive_label(self, label: str) -> str:
        """归档日志时优先采用 OAS RuleImage.name（与原生 OAS 日志词表一致），便于 CfC 蒸馏对齐。"""
        if not label or ":" not in label or self.live is None or getattr(self.live, "runner", None) is None:
            return label
        kind, target = label.split(":", 1)
        rule = self.live._resolve_rule(target)
        raw_name = getattr(rule, "name", None) if rule is not None else None
        if isinstance(raw_name, str) and raw_name.strip():
            resolved = self.live._model_resolve(raw_name.strip()) if hasattr(self.live, "_model_resolve") else raw_name.strip()
            return f"{kind}:{resolved}"
        return label

    def _try_liquid_cfc(self, state, threshold: float) -> tuple[Optional[str], float]:
        """若该任务已有训练好的 Liquid CfC 检查点，先在当前可见候选内尝试液态小模型推理。"""
        if not self.enable_cfc or self.cfc_dir is None:
            return None, 0.0
        try:
            from tools.liquid_play import _torch_available as _lp_torch_ok
            if not _lp_torch_ok():
                # 严禁在实机热循环里每步拉起 3.5s 冷启动子进程；无进程内 ncps 时直接交由毫秒级本地策略/OAS规则
                return None, 0.0
        except Exception:
            return None, 0.0
        if self._cfc_vocab is None:
            try:
                meta = json.loads((self.cfc_dir / "policy.json").read_text(encoding="utf-8"))
                vals = ((meta.get("featurizer") or {}).get("vocabs") or {}).get("label") or []
                if isinstance(vals, dict):
                    vals = vals.get("values") or []
                self._cfc_vocab = [str(v) for v in vals if isinstance(v, str) and v != "__none__"]
            except Exception:
                self._cfc_vocab = []
        if not self._cfc_vocab:
            return None, 0.0
        page_now = getattr(state, "page", None)
        hub_pages = ("page_main", "page_exploration", "page_town", "page_guild", "page_shirin")
        legal_cfc = [
            lab for lab in self._cfc_vocab
            if action_policy.classify(lab) != "deny"
            and (self.live is None or self.live._label_likely_executable(lab))
            and not (
                page_now in hub_pages
                and self._page_action_counts.get((page_now, lab), 0) >= 2
            )
        ]
        # 尚未触发返庭院/未完成战斗前，禁止 CfC 在内页直接点返回/回庭院（杜绝「进寮/进神社/进大厅看一眼就点返回出来」）
        if (
            not self._cr.pending
            and not self._generic_battle_saw_settlement
            and page_now
            and page_now != "page_main"
            and legal_cfc
        ):
            if self.task in self._LIFECYCLE_MANAGED_TASKS or self.task in self._BATTLE_TASKS:
                legal_cfc = [lab for lab in legal_cfc if not self._is_exit_only_label(lab)]
            elif page_now in ("page_exploration", "page_town", "page_guild", "page_shirin") and not self._visited_target_page and self.live is not None:
                try:
                    nav_rec = oas_guide_summary(self.task, page_now, self.oas_repo).get("recommended_nav_action")
                except Exception:
                    nav_rec = None
                if isinstance(nav_rec, str) and self.live._label_likely_executable(nav_rec):
                    legal_cfc = [
                        lab for lab in legal_cfc
                        if lab == nav_rec or (
                            not (page_now == "page_exploration" and lab.startswith("click:I_EXPLORATION_GOTO_"))
                            and not self._is_exit_only_label(lab)
                        )
                    ]
        if not legal_cfc:
            return None, 0.0
        try:
            from tools.liquid_play import build_state, decide
            st_dict = build_state(
                self.task,
                getattr(state, "page", None),
                episode_step=self._cfc_step,
                prev_target=getattr(state, "prev_target", None),
                steps_in_page=getattr(state, "steps_in_page", 0),
                last_changed=getattr(state, "last_changed", None),
                battle_count=getattr(state, "battle_count", 0),
                area_mask=getattr(state, "area_mask", 0),
            )
            res = decide(
                st_dict,
                device=self.config_name or "tomoe1",
                session=self._cfc_session,
                timestamp=time.time(),
                legal_labels=legal_cfc,
                allow_execute=True,
                model=self.cfc_dir,
                confidence=max(0.70, float(threshold)),
                allow_subprocess=False,
            )
            self._cfc_step += 1
            pred = res.get("prediction")
            conf = float(res.get("confidence") or 0.0)
            if res.get("would_accept") and isinstance(pred, str) and pred in legal_cfc:
                return pred, conf
        except Exception:
            return None, 0.0
        return None, 0.0

    def predict_one(self, pair):
        model = self._ensure_base_model()
        return model.predict_one(pair)

    def predict_topk(self, pair, k: int = 5):
        model = self._ensure_base_model()
        return model.predict_topk(pair, k=k)

    def _find_visible_rule_label(self, candidates: tuple[str, ...]) -> Optional[str]:
        """按优先级检查当前帧是否真实出现给定 RuleImage，返回可执行的 click:* 标签。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return None
        runner = self.live.runner
        banned = set((getattr(self.live, "_click_cooldown", None) or {}).keys())
        for name in candidates:
            lab = f"click:{name}"
            if lab in banned:
                continue
            if action_policy.classify(lab) == "deny":
                continue
            rule = self.live._resolve_rule(name)
            if rule is None or not hasattr(rule, "match"):
                continue
            try:
                if runner.appear(rule):
                    return lab
            except Exception:
                continue
        return None

    def _rule_appears(self, *names: str) -> bool:
        """检查当前帧上任意一个给定名称的 RuleImage 是否真实出现（多规则自动批量预取缓存）。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return False
        runner = self.live.runner
        resolved: list[Any] = []
        for name in names:
            rule = self.live._resolve_rule(name) if hasattr(self.live, "_resolve_rule") else getattr(runner, name, None)
            if rule is not None and hasattr(rule, "match"):
                resolved.append(rule)
        if not resolved:
            return False
        if len(resolved) >= 2 and hasattr(runner, "prepare_appear_cache"):
            try:
                runner.prepare_appear_cache(resolved)
            except Exception:
                pass
        for rule in resolved:
            try:
                if runner.appear(rule):
                    return True
            except Exception:
                continue
        return False

    def _unban_labels(self, *labels: str) -> None:
        cool = getattr(self.live, "_click_cooldown", None) if self.live is not None else None
        if isinstance(cool, dict):
            for lab in labels:
                cool.pop(lab, None)
                if isinstance(lab, str) and ":" in lab:
                    kind, tgt = lab.split(":", 1)
                    if tgt.startswith("I_"):
                        cool.pop(f"{kind}:UI_{tgt[2:]}", None)
                    elif tgt.startswith("UI_"):
                        cool.pop(f"{kind}:I_{tgt[3:]}", None)

    def _confirm_oas_page_progress(self, page: Optional[str], last_changed: Optional[bool] = None) -> None:
        """页面确认切换或画面实测发生变化后，调用 OAS 官方 device.confirm_control_progress 确认控件生效，
        避免跨页或同页双层弹窗（如式神录详情→列表）复用同一返回键被判 ClickResponseUnchanged。"""
        prev_page = getattr(self, "_last_confirmed_page", None)
        if (page and prev_page and page != prev_page) or (last_changed is True):
            runner = getattr(self.live, "runner", None) if self.live is not None else None
            device = getattr(runner, "device", None)
            if device is not None and hasattr(device, "confirm_control_progress"):
                btns = []
                pending = getattr(device, "_verified_click", None)
                if isinstance(pending, dict) and pending.get("name"):
                    btns.append(str(pending["name"]))
                last_pair = getattr(self, "_cr_last_pair", None)
                if last_pair and last_pair[1]:
                    btns.append(str(last_pair[1]))
                    rule = self.live._resolve_rule(last_pair[1]) if hasattr(self.live, "_resolve_rule") else getattr(runner, last_pair[1], None)
                    if rule is not None:
                        btns.append(rule)
                        rname = getattr(rule, "name", None)
                        if rname:
                            btns.append(str(rname))
                if btns:
                    try:
                        device.confirm_control_progress(btns)
                    except Exception:
                        pass
        if page:
            self._last_confirmed_page = page

    def _clear_device_click_history(self) -> None:
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        device = getattr(runner, "device", None)
        if device is not None and hasattr(device, "click_record_clear"):
            try:
                device.click_record_clear()
            except Exception:
                pass

    def _sync_live_ab_stats(self) -> None:
        if self.task != "AreaBoss" or self.live is None:
            return
        stats = getattr(self.live, "stats", None)
        if not isinstance(stats, dict):
            return
        stats["ab_entered"] = bool(self._ab.entered_area_boss)
        stats["ab_prepare_clicked"] = int(self._ab.prepare_clicked_count)
        stats["ab_combat_observed"] = int(self._ab.combat_observed_count)
        stats["ab_settlement_observed"] = int(self._ab.settlement_observed_count)
        stats["ab_settlement_verified"] = int(self._ab.settlement_verified_count)
        stats["ab_already_ranked"] = int(self._ab.already_ranked_count)
        stats["ab_unavailable_slots"] = len(self._ab.unavailable_slots)
        stats["ab_target_bosses"] = int(self._ab.target_bosses)

    def _ab_fight_context_active(self) -> bool:
        """仅当本轮已进入地域鬼王并通过挑战按钮（I_FIRE）发起鬼王战时，准备/战斗/结算才计入地域鬼王进度。"""
        return (
            self.task == "AreaBoss"
            and bool(self._ab.entered_area_boss)
            and bool(self._ab.in_active_fight)
        )

    def _ab_reset_active_fight(self) -> None:
        self._ab.in_active_fight = False
        self._ab.current_fight_prepare_clicked = False
        self._ab.current_fight_saw_combat = False
        self._ab.current_fight_saw_win_or_reward = False
        self._ab.current_fight_saw_defeat = False
        self._ab.last_settlement_label = None

    def _any_battle_or_settlement_visible(self) -> bool:
        return self._rule_appears(
            "I_BATTLE_INFO",
            "I_PREPARE_HIGHLIGHT",
            "I_PREPARE_DARK",
            "I_WIN",
            "I_DE_WIN",
            "I_D_VICTORY",
            "I_D_WIN_SHARE",
            "I_D_FAIL",
            "I_FALSE",
            "I_REWARD",
            "I_UI_REWARD",
            "I_UI_REWARD_NEW",
            "I_REWARD_GOLD",
            "I_REWARD_STATISTICS",
            "I_BATTLE_STATE_INFO",
        )

    def _record_settlement_observation(self, page: Optional[str]) -> None:
        has_win_or_reward = self._rule_appears(
            "I_WIN",
            "I_DE_WIN",
            "I_D_VICTORY",
            "I_D_WIN_SHARE",
            "I_REWARD",
            "I_UI_REWARD",
            "I_UI_REWARD_NEW",
            "I_REWARD_GOLD",
            "I_REWARD_STATISTICS",
            "I_BATTLE_STATE_INFO",
        )
        has_defeat = self._rule_appears("I_FALSE", "I_D_FAIL")
        if self.task == "AreaBoss":
            if self._ab_fight_context_active():
                self._ab.settlement_observed_count += 1
                if has_win_or_reward or (page in ("page_battle_result", "page_reward") and not has_defeat):
                    self._ab.current_fight_saw_win_or_reward = True
                elif has_defeat:
                    self._ab.current_fight_saw_defeat = True
                self._sync_live_ab_stats()
        elif (
            self._generic_battle_entered
            or page == "page_battle_result"
            or has_defeat
            or self._rule_appears("I_WIN", "I_DE_WIN", "I_REWARD_STATISTICS")
        ):
            self._generic_battle_entered = True
            self._generic_battle_saw_settlement = True

    def _pick_settlement_action(self, page: Optional[str]) -> tuple[str, float, str]:
        """选择当前结算/奖励层真实可执行的点击动作，并轮换标签防 CIRCUIT_BREAKER。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        # 离线单测 FakeScriptTask 无 device 时直接走通用 SETTLEMENT_RESULT_CONTINUE
        if runner is None or getattr(runner, "device", None) is None:
            return "click:SETTLEMENT_RESULT_CONTINUE", 0.96, "battle_settlement_click"

        self._clear_device_click_history()
        # 若「确认退出战斗吗？」弹窗叠在胜利结算页之上，即使当前任务 runner 未继承 GeneralBattleAssets
        # 也直接加载 GeneralBattleAssets 模板识别，并调用 LiveRunner 点左侧红色「取消」关掉弹窗
        exit_modal_up = self._rule_appears("I_EXIT_DIALOG_NEW", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW")
        if not exit_modal_up:
            try:
                img = getattr(getattr(runner, "device", None), "image", None)
                if img is not None:
                    from tasks.Component.GeneralBattle.assets import GeneralBattleAssets
                    for ename in ("I_EXIT_DIALOG_NEW", "I_EXIT_ENSURE_NEW", "I_EXIT_ENSURE"):
                        erule = getattr(GeneralBattleAssets, ename, None)
                        if erule is not None and hasattr(erule, "match") and erule.match(img):
                            exit_modal_up = True
                            break
            except Exception:
                pass
        if exit_modal_up:
            cancel_fn = getattr(self.live, "_cancel_battle_exit_dialog", None)
            if callable(cancel_fn):
                try:
                    cancel_fn(reason="settlement_exit_modal")
                    if hasattr(runner, "screenshot"):
                        runner.screenshot()
                except Exception:
                    pass
        popup_hit = self._find_visible_rule_label((
            "I_OVER_GHOST",
            "I_GB_SKIN_CONFIRM",
            "I_GB_CLOSE_RED",
        ))
        if popup_hit:
            self._ab.last_settlement_label = popup_hit
            return popup_hit, 0.96, "battle_settlement_click"

        banned = set((getattr(self.live, "_click_cooldown", None) or {}).keys())
        last_lab = self._ab.last_settlement_label

        # 仅在 settlement_continue_click 真能给出非空点击目标时才返回 SETTLEMENT_RESULT_CONTINUE，
        # 避免 page_reward 无文字提示时返回 None 触发 LiveRunner UNSUPPORTED + 6步封禁。
        can_use_prompt = False
        if "click:SETTLEMENT_RESULT_CONTINUE" not in banned:
            try:
                from tasks.GameUi.settlement_prompt import settlement_continue_click
                can_use_prompt = settlement_continue_click(runner) is not None
            except Exception:
                can_use_prompt = False
        if self.task == "TrueOrochi" and self._rule_appears("I_ST_FRAME", "I_GREED_GHOST"):
            ts_settle_nm = "I_ST_FRAME" if self._rule_appears("I_ST_FRAME") else "I_GREED_GHOST"
            ts_settle_lab = f"click:{ts_settle_nm}"
            self._unban_labels(ts_settle_lab)
            self._clear_device_click_history()
            self._ab.last_settlement_label = ts_settle_lab
            return ts_settle_lab, 0.96, "battle_settlement_click"

        if can_use_prompt and last_lab != "click:SETTLEMENT_RESULT_CONTINUE":
            self._ab.last_settlement_label = "click:SETTLEMENT_RESULT_CONTINUE"
            return "click:SETTLEMENT_RESULT_CONTINUE", 0.96, "battle_settlement_click"

        # 若是「获得奖励」弹窗（I_UI_REWARD / I_UI_REWARD_NEW 同时命中标题栏），切忌在两个标题模板间乒乓互点：
        # 阴阳师「获得奖励」需点弹窗外部空白区（C_UI_REWARD / 暗色边缘）才能一次关闭！
        ui_reward_modal = self._rule_appears("I_UI_REWARD", "I_UI_REWARD_NEW")
        if ui_reward_modal:
            tries = int(getattr(self, "_ui_reward_dismiss_tries", 0) or 0)
            self._ui_reward_dismiss_tries = tries + 1
            if tries >= 1:
                from module.atom.click import RuleClick
                dismiss_spots = (
                    ("C_UI_REWARD", None),
                    ("C_RANDOM_RIGHT", None),
                    ("C_RANDOM_LEFT", None),
                    ("C_REWARD_DISMISS_OUTSIDE_L", (95, 170, 90, 90)),
                    ("C_REWARD_DISMISS_OUTSIDE_R", (1090, 170, 90, 90)),
                    ("C_REWARD_DISMISS_OUTSIDE_B", (580, 615, 120, 45)),
                )
                for nm, box in dismiss_spots:
                    lab = f"click:{nm}"
                    if lab in banned or lab == last_lab:
                        continue
                    rule = self.live._resolve_rule(nm) if hasattr(self.live, "_resolve_rule") else getattr(runner, nm, None)
                    if rule is None and box is not None:
                        rule = RuleClick(roi_front=box, roi_back=box, name=nm.lower())
                        setattr(runner, nm, rule)
                    if rule is not None:
                        self._unban_labels(lab)
                        self._ab.last_settlement_label = lab
                        return lab, 0.96, "battle_settlement_click"
        else:
            self._ui_reward_dismiss_tries = 0

        # 优先点可见奖励/胜利图标或安全右侧结算区，并避免与上一拍同标签连击触发 stuck>=3
        image_cands = ("I_REWARD", "I_UI_REWARD", "I_UI_REWARD_NEW", "I_WIN", "I_DE_WIN", "I_FALSE")
        for nm in image_cands:
            lab = f"click:{nm}"
            if lab in banned or lab == last_lab:
                continue
            if self._rule_appears(nm):
                self._ab.last_settlement_label = lab
                return lab, 0.96, "battle_settlement_click"

        # 确保至少有外部空白点击位，即使当前任务 runner 未定义 C_RANDOM_RIGHT/C_RANDOM_LEFT 也能安全轮换消弹
        try:
            from module.atom.click import RuleClick
            for nm, box in (
                ("C_REWARD_DISMISS_OUTSIDE_R", (1090, 170, 90, 90)),
                ("C_REWARD_DISMISS_OUTSIDE_L", (95, 170, 90, 90)),
                ("C_REWARD_DISMISS_OUTSIDE_B", (580, 615, 120, 45)),
            ):
                if not hasattr(runner, nm):
                    setattr(runner, nm, RuleClick(roi_front=box, roi_back=box, name=nm.lower()))
        except Exception:
            pass

        click_cands = (
            "C_UI_REWARD",
            "C_RANDOM_RIGHT",
            "C_RANDOM_LEFT",
            "C_RANDOM_BOTTOM",
            "C_REWARD_DISMISS_OUTSIDE_R",
            "C_REWARD_DISMISS_OUTSIDE_L",
            "C_REWARD_DISMISS_OUTSIDE_B",
        )
        for nm in click_cands:
            lab = f"click:{nm}"
            if lab in banned or lab == last_lab:
                continue
            rule = self.live._resolve_rule(nm) if hasattr(self.live, "_resolve_rule") else getattr(runner, nm, None)
            if rule is not None:
                self._unban_labels(lab)
                self._ab.last_settlement_label = lab
                return lab, 0.96, "battle_settlement_click"

        if can_use_prompt:
            self._ab.last_settlement_label = "click:SETTLEMENT_RESULT_CONTINUE"
            return "click:SETTLEMENT_RESULT_CONTINUE", 0.96, "battle_settlement_click"

        # 最终解封安全右侧结算区兜底
        self._unban_labels("click:C_UI_REWARD")
        self._ab.last_settlement_label = "click:C_UI_REWARD"
        return "click:C_UI_REWARD", 0.96, "battle_settlement_click"

    def _arm_battle_stuck_guard(self, runner) -> None:
        """同 OAS GeneralBattle._ensure_battle_stuck_guard/_tick_long_battle：
        在战斗中持续刷新长等待标记 BATTLE_STATUS_S，杜绝 60s stuck_timer 误触发 ESC_EXIT_BATTLE_CONFIRM 主动退战。
        """
        dev = getattr(runner, "device", None) if runner is not None else None
        if dev is None:
            return
        try:
            if hasattr(dev, "stuck_record_clear"):
                dev.stuck_record_clear()
            if hasattr(dev, "stuck_record_add"):
                dev.stuck_record_add("BATTLE_STATUS_S")
        except Exception:
            pass

    def _reset_device_stuck_timer(self) -> None:
        """在大模型带教/资料检索等长耗时返回后清空底层 60s stuck_timer，避免误触发 Android BACK 逃逸。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        dev = getattr(runner, "device", None) if runner is not None else None
        if dev is not None and hasattr(dev, "stuck_record_clear"):
            try:
                dev.stuck_record_clear()
            except Exception:
                pass

    def _detect_battle_outcome(self, runner) -> Optional[str]:
        """在当前帧上识别真实胜负/奖励结算（优先 runner 模板，缺省回退 GeneralBattleAssets 模板与 OCR 胜负弹窗识别）。"""
        win_names = (
            "I_WIN",
            "I_DE_WIN",
            "I_EXP_WIN",
            "I_GOLD_WIN",
            "I_D_VICTORY",
            "I_D_WIN_SHARE",
            "I_RYOU_DOKAN_WIN",
            "I_RYOU_DOKAN_BATTLE_OVER",
            "I_RYOU_DOKAN_TOPPA_RANK",
            "I_GREED_GHOST",
            "I_ST_FRAME",
        )
        lose_names = ("I_FALSE", "I_D_FAIL")
        reward_names = (
            "I_REWARD",
            "I_UI_REWARD",
            "I_UI_REWARD_NEW",
            "I_REWARD_GOLD",
            "I_REWARD_STATISTICS",
            "I_BATTLE_STATE_INFO",
            "I_REWARD_CHESS",
            "I_GAME_OVER_1",
            "I_GAME_OVER_2",
        )
        if self._rule_appears(*win_names):
            return "win"
        if self._rule_appears(*lose_names):
            return "lose"
        if self._rule_appears(*reward_names):
            return "reward"
        in_active_combat = self._rule_appears("I_BATTLE_INFO")
        # 兼容百鬼弈/协同对弈等 OCR 结算提示：先查明确胜负（O_TERMINAL_RESULT / O_BATTLE_DEFEAT / 模板 / 金色大胜 / 横幅），
        # 仅在无法判定胜负时才把「点击屏幕继续」(O_RESULT_CONTINUE) 兜底记为 "result"，避免提前短路掩盖 win/lose！
        result_continue_hit = False
        if runner is not None and not in_active_combat:
            img_for_ocr = getattr(getattr(runner, "device", None), "image", None)
            for onm in ("O_TERMINAL_RESULT", "O_BATTLE_DEFEAT", "O_RESULT_CONTINUE"):
                orule = getattr(runner, onm, None)
                if orule is None:
                    continue
                try:
                    kw = str(getattr(orule, "keyword", "") or "").strip()
                    if kw and hasattr(runner, "ocr_appear"):
                        if runner.ocr_appear(orule):
                            if onm == "O_RESULT_CONTINUE":
                                result_continue_hit = True
                            else:
                                return "result"
                    elif not kw and img_for_ocr is not None and self._generic_battle_entered and hasattr(orule, "ocr"):
                        otxt = str(orule.ocr(img_for_ocr) or "").strip()
                        if onm == "O_BATTLE_DEFEAT" and "失败" in otxt and "协同对弈" not in otxt:
                            return "lose"
                        if (
                            onm == "O_TERMINAL_RESULT"
                            and "协同对弈" not in otxt
                            and any(k in otxt for k in ("番胜", "获得大胜", "挑战失败", "失败"))
                        ):
                            if "失败" in otxt:
                                return "lose"
                            return "win"
                        if onm == "O_RESULT_CONTINUE" and any(
                            k in otxt for k in ("点击屏幕继续", "点击屏暮继续", "屏幕继续", "点击继续")
                        ):
                            result_continue_hit = True
                except Exception:
                    pass
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is not None:
            try:
                from tasks.Component.GeneralBattle.assets import GeneralBattleAssets
                for nm in ("I_WIN", "I_DE_WIN"):
                    rule = getattr(GeneralBattleAssets, nm, None)
                    if rule is not None and hasattr(rule, "match") and rule.match(img):
                        return "win"
                f_rule = getattr(GeneralBattleAssets, "I_FALSE", None)
                if f_rule is not None and hasattr(f_rule, "match") and f_rule.match(img):
                    return "lose"
                for nm in ("I_REWARD", "I_REWARD_GOLD", "I_REWARD_STATISTICS"):
                    rule = getattr(GeneralBattleAssets, nm, None)
                    if rule is not None and hasattr(rule, "match") and rule.match(img):
                        return "reward"
            except Exception:
                pass
            if self.task in ("Duel", "DraftDuel") and not in_active_combat:
                try:
                    from tasks.Duel.assets import DuelAssets
                    for nm in ("I_D_VICTORY", "I_D_WIN_SHARE"):
                        rule = getattr(DuelAssets, nm, None)
                        if rule is not None and hasattr(rule, "match") and rule.match(img):
                            return "win"
                    df_rule = getattr(DuelAssets, "I_D_FAIL", None)
                    if df_rule is not None and hasattr(df_rule, "match") and df_rule.match(img):
                        return "lose"
                except Exception:
                    pass
            # DraftDuel「获得大胜」右上金色艺术字识别（对齐 OAS DraftDuel/script_task.py:_victory_screen，仅限真实入战脱战后，
            # 要求连续 2 帧命中且非战斗中，防止大招金色全屏特效单帧遮挡 I_BATTLE_INFO 时误判胜利）
            if in_active_combat:
                self._dd_gold_win_streak = 0
            if (
                self.task == "DraftDuel"
                and getattr(self, "_dd_combat_entered", False)
                and not in_active_combat
                and getattr(img, "shape", None) == (720, 1280, 3)
                and not self._rule_appears("I_POST_DRAFT_ROSTER", "I_LOBBY_BATTLE", "I_DRAFT_NOT_OPEN")
            ):
                try:
                    import cv2
                    area_hsv = cv2.cvtColor(img[20:255, 950:1240], cv2.COLOR_RGB2HSV)
                    gold_px = (
                        (area_hsv[:, :, 0] >= 8)
                        & (area_hsv[:, :, 0] <= 38)
                        & (area_hsv[:, :, 1] > 80)
                        & (area_hsv[:, :, 2] > 120)
                    )
                    if int(gold_px.sum()) >= 15000:
                        streak = int(getattr(self, "_dd_gold_win_streak", 0) or 0) + 1
                        self._dd_gold_win_streak = streak
                        if streak >= 2:
                            return "win"
                    else:
                        self._dd_gold_win_streak = 0
                except Exception:
                    self._dd_gold_win_streak = 0
            # 通用战斗结算弹窗 OCR 兜底：识别「胜利 / 失败 / 挑战成功 / 挑战失败 / 拔得头筹」
            if (
                getattr(img, "ndim", 0) == 3
                and self.task in self._BATTLE_TASKS
                and self._generic_battle_entered
                and not in_active_combat
            ):
                try:
                    from module.atom.ocr import RuleOcr
                    settle_ocr = getattr(self, "_battle_outcome_ocr", None)
                    if settle_ocr is None:
                        settle_ocr = RuleOcr(
                            roi=(260, 40, 760, 210),
                            area=(260, 40, 760, 210),
                            mode="Single",
                            method="Default",
                            keyword="",
                            name="battle_settlement_banner",
                        )
                        self._battle_outcome_ocr = settle_ocr
                    btxt = str(settle_ocr.ocr(img) or "")
                    if btxt and not any(m in btxt for m in ("周边屋", "商店", "礼包屋", "皮肤屋", "秘魂屋")):
                        if any(k in btxt for k in ("胜利", "挑战成功", "拔得头筹", "突破成功")):
                            return "win"
                        if any(k in btxt for k in ("失败", "挑战失败", "突破失败")):
                            return "lose"
                except Exception:
                    pass
        if result_continue_hit:
            return "result"
        return None

    def _note_battle_settlement_outcome(self, outcome: Optional[str]) -> str:
        """记录战斗结算弹窗结果（胜利/失败/奖励），同步到运行 stats 作为战斗闭环证据。"""
        norm = str(outcome or "result")
        if self.task != "AreaBoss":
            self._generic_battle_entered = True
            self._generic_battle_saw_settlement = True
            if self.task == "DraftDuel":
                self._dd_last_draft_ts = time.monotonic()
            if self.task == "Secret":
                self._secret_battle_entered_for_layer = True
                if norm in ("win", "lose") or self._secret_last_outcome is None:
                    self._secret_last_outcome = norm
            if self.task == "RyouToppa":
                self._rt_battle_entered_for_target = True
                if norm in ("win", "lose") or self._rt_last_outcome is None:
                    self._rt_last_outcome = norm
            if self.task == "RealmRaid":
                self._rr_battle_entered_for_target = True
                if norm in ("win", "lose") or self._rr_last_outcome is None:
                    self._rr_last_outcome = norm
            if self.task == "HeroTest":
                self._ht_battle_entered_for_round = True
                if norm in ("win", "lose") or self._ht_last_outcome is None:
                    self._ht_last_outcome = norm
            if self.task == "GoryouRealm":
                self._gr_battle_entered_for_round = True
                if norm in ("win", "lose") or self._gr_last_outcome is None:
                    self._gr_last_outcome = norm
            if self.task == "VersionActivity":
                self._va_battle_entered_for_round = True
                if norm in ("win", "lose") or self._va_last_outcome is None:
                    self._va_last_outcome = norm
        if norm in ("win", "lose"):
            self._battle_victory_or_defeat_seen = True
            self._last_battle_outcome = norm
        elif not getattr(self, "_last_battle_outcome", None):
            self._last_battle_outcome = norm
        outcomes = getattr(self, "_battle_settlement_outcomes", None)
        if not isinstance(outcomes, list):
            outcomes = []
            self._battle_settlement_outcomes = outcomes
        outcomes.append(norm)
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if isinstance(stats, dict):
            stats["battle_entered"] = True
            stats["battle_settlement_observed"] = True
            stats["battle_settlement_count"] = len(outcomes)
            if norm in ("win", "lose") or not stats.get("battle_outcome"):
                stats["battle_outcome"] = self._last_battle_outcome
            if getattr(self, "_battle_victory_or_defeat_seen", False):
                stats["battle_victory_or_defeat_seen"] = True
        return norm

    def _mark_prepare_click(self, selected: str, page: Optional[str]) -> tuple[str, float, str]:
        self._clear_device_click_history()
        self._unban_labels(selected)
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        self._arm_battle_stuck_guard(runner)
        if self.task == "AreaBoss":
            if self._ab_fight_context_active():
                self._ab.current_fight_prepare_clicked = True
                self._ab.prepare_clicked_count += 1
                self._sync_live_ab_stats()
        else:
            self._generic_battle_entered = True
            if self.task == "Secret":
                self._secret_battle_entered_for_layer = True
            if self.task == "RyouToppa":
                self._rt_battle_entered_for_target = True
            if self.task == "HeroTest":
                self._ht_battle_entered_for_round = True
            if self.task == "GoryouRealm":
                self._gr_battle_entered_for_round = True
            if self.task == "VersionActivity":
                self._va_battle_entered_for_round = True
        self._emit(type="battle_prepare", task=self.task, page=page, selected=selected)
        self._recent_actions.append(selected)
        return selected, 0.96, "battle_prepare_click"

    def _pick_hero_test_blessing_action(
        self,
        runner,
        page: Optional[str],
    ) -> Optional[tuple[str, float, str]]:
        """HeroTest（兵藏秘境 / 梦虚秘境）战后「请选择奖励」4 选 1 祝福弹窗处理。

        对齐 OAS HeroTest/script_task.py 的 hero1_skill_wait / hero2_skill_wait 优先级：
        第 1 拍按配置 layer 与 skill_mode（PVE/PVP）选技能祝福卡（无命中则兜底第 1 张卡），
        第 2 拍点击底部金色「确定」。
        """
        try:
            img_ht = getattr(getattr(runner, "device", None), "image", None)
            ht_bless_open = self._rule_appears("I_BCMJ_SKILL_ADD_CONFIRM")
            if not ht_bless_open and page is None and img_ht is not None and getattr(img_ht, "ndim", 0) == 3:
                ht_b_ocr = getattr(self, "_ht_bless_header_ocr", None)
                if ht_b_ocr is None:
                    from module.atom.ocr import RuleOcr
                    ht_b_ocr = RuleOcr(
                        roi=(450, 30, 380, 80),
                        area=(450, 30, 380, 80),
                        mode="Single",
                        method="Default",
                        keyword="选择奖励",
                        name="ht_bless_header",
                    )
                    self._ht_bless_header_ocr = ht_b_ocr
                b_hdr = str(ht_b_ocr.ocr(img_ht) or "")
                ht_bless_open = ("选择奖励" in b_hdr) or ("请选择" in b_hdr)
            if not ht_bless_open:
                return None

            self._note_battle_settlement_outcome("reward")
            self._record_settlement_observation("page_reward")
            if not getattr(self, "_ht_bless_card_clicked", False):
                self._ht_bless_card_clicked = True
                ht_layer = self._oas_cfg_str("herotest", "layer")
                ht_skill_mode = (self._oas_cfg_str("herotest", "skill_mode") or "PVE").strip().upper()
                if ht_layer == "兵藏秘境":
                    skill_order = (
                        "I_BCMJ_SKILL_ADD1",
                        "I_BCMJ_SKILL_ADD2",
                        "I_BCMJ_BLESS",
                        "I_BCMJ_PROPERTY_ADD_CRITICAL",
                        "I_BCMJ__DEFALUT_ATTRIBUTE",
                    )
                elif ht_layer == "梦虚秘境":
                    if ht_skill_mode == "PVP":
                        skill_order = (
                            "I_HERO2_SKILL7",
                            "I_HERO2_SKILL8",
                            "I_HERO2_SKILL9",
                            "I_HERO2_SKILL10",
                            "I_HERO2_SKILL11",
                            "I_HERO2_SKILL12",
                        )
                    else:
                        skill_order = (
                            "I_HERO2_SKILL1",
                            "I_HERO2_SKILL2",
                            "I_HERO2_SKILL3",
                            "I_HERO2_SKILL4",
                            "I_HERO2_SKILL5",
                            "I_HERO2_SKILL6",
                        )
                else:
                    skill_order = ()
                for sk_name in skill_order:
                    if self._rule_appears(sk_name):
                        lab = f"click:{sk_name}"
                        self._unban_labels(lab)
                        self._clear_device_click_history()
                        self._recent_actions.append(lab)
                        return lab, 0.96, "battle_settlement_click"
                if not hasattr(runner, "C_HERO_BLESS_CARD_1"):
                    from module.atom.click import RuleClick
                    setattr(
                        runner,
                        "C_HERO_BLESS_CARD_1",
                        RuleClick(roi_front=(175, 340, 120, 120), roi_back=(175, 340, 120, 120), name="hero_bless_card_1"),
                    )
                self._unban_labels("click:C_HERO_BLESS_CARD_1")
                self._clear_device_click_history()
                self._recent_actions.append("click:C_HERO_BLESS_CARD_1")
                return "click:C_HERO_BLESS_CARD_1", 0.96, "battle_settlement_click"

            self._ht_bless_card_clicked = False
            if self._rule_appears("I_BCMJ_SKILL_ADD_CONFIRM"):
                self._unban_labels("click:I_BCMJ_SKILL_ADD_CONFIRM")
                self._clear_device_click_history()
                self._recent_actions.append("click:I_BCMJ_SKILL_ADD_CONFIRM")
                return "click:I_BCMJ_SKILL_ADD_CONFIRM", 0.96, "battle_settlement_click"
            if not hasattr(runner, "C_HERO_BLESS_CONFIRM"):
                from module.atom.click import RuleClick
                setattr(
                    runner,
                    "C_HERO_BLESS_CONFIRM",
                    RuleClick(roi_front=(580, 650, 120, 44), roi_back=(580, 650, 120, 44), name="hero_bless_confirm"),
                )
            self._unban_labels("click:C_HERO_BLESS_CONFIRM")
            self._clear_device_click_history()
            self._recent_actions.append("click:C_HERO_BLESS_CONFIRM")
            return "click:C_HERO_BLESS_CONFIRM", 0.96, "battle_settlement_click"
        except Exception:
            return None

    def _rr_exit_four_active(self) -> bool:
        return self.task == "RealmRaid" and (
            int(getattr(self, "_rr_exit_four_remaining", 0) or 0) > 0
            or bool(getattr(self, "_rr_exit_four_reentry_pending", False))
        )

    def _rr_reset_exit_four(self, *, clear_target: bool = False) -> None:
        self._rr_exit_four_remaining = 0
        self._rr_exit_four_reentry_pending = False
        self._rr_exit_four_idle_polls = 0
        if clear_target:
            self._rr_pending_target_index = None

    def _rr_detect_medal_partition_index(self, runner, medal_name: str) -> Optional[int]:
        """对齐 OAS RealmRaid.find_one：根据匹配勋章中心点判定其落在 3×3 九宫格中的第几格（1=左上角第一格）。"""
        rule = (
            self.live._resolve_rule(medal_name)
            if self.live is not None and hasattr(self.live, "_resolve_rule")
            else getattr(runner, medal_name, None)
        )
        if rule is None:
            return None
        roi = getattr(rule, "roi_front", None)
        if not isinstance(roi, (list, tuple)) or len(roi) != 4:
            return None
        try:
            cx = float(roi[0]) + float(roi[2]) / 2.0
            cy = float(roi[1]) + float(roi[3]) / 2.0
        except (TypeError, ValueError):
            return None
        rra = None
        for idx in range(1, 10):
            pname = f"C_PARTITION_{idx}"
            prule = getattr(runner, pname, None)
            if prule is None:
                if rra is None:
                    try:
                        from tasks.RealmRaid.assets import RealmRaidAssets as _RRA
                        rra = _RRA
                    except Exception:
                        rra = False
                if rra:
                    prule = getattr(rra, pname, None)
            proi = getattr(prule, "roi_front", None) if prule is not None else None
            if not isinstance(proi, (list, tuple)) or len(proi) != 4:
                continue
            try:
                x1, y1, w1, h1 = [float(v) for v in proi]
            except (TypeError, ValueError):
                continue
            if x1 <= cx <= (x1 + w1) and y1 <= cy <= (y1 + h1):
                return idx
        return None

    def _handle_realm_raid_exit_four(self, runner, page: Optional[str]) -> Optional[tuple[str, float, str]]:
        """个人突破「打九退四」状态机（对齐 OAS RealmRaid exit_four）：
        进攻左上角第 1 格时，入战后立即点 I_EXIT -> I_EXIT_ENSURE 退战，再在失败界面点 I_FIRE_AGAIN
        （含新版「是否再次挑战?」弹窗 I_RAID_CONFIRM_Q + I_RAID_CONFIRM_ENSURE / I_SHOW_AGAIN / I_FRESH_ENSURE）
        连续退 4 次，第 5 次入战后交还常规战斗流程打赢结算，保持 57 级结界。
        """
        if not self._rr_exit_four_active():
            return None

        def _ef_act(label: str) -> tuple[str, float, str]:
            self._rr_exit_four_idle_polls = 0
            self._unban_labels(label)
            self._clear_device_click_history()
            self._recent_actions.append(label)
            return label, 0.96, "realm_raid_exit_four"

        def _check_frame(cur_page: Optional[str]) -> tuple[str, Optional[tuple[str, float, str]]]:
            # 0) 已回到个人突破主界面（如点击 I_FIRE 未入战或意外退回列表）：解除退四状态交由列表页处理
            if cur_page == "page_realm_raid" or (
                self._rule_appears("I_BACK_RED", "I_RR_PERSON")
                and not self._rule_appears("I_EXIT", "I_FIRE_AGAIN", "I_FALSE", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW")
            ):
                self._rr_reset_exit_four(clear_target=False)
                return "abort", None

            reentry = bool(getattr(self, "_rr_exit_four_reentry_pending", False))
            rem = int(getattr(self, "_rr_exit_four_remaining", 0) or 0)

            # 1) 新版「是否再次挑战?」确认框（I_RAID_CONFIRM_Q + I_RAID_CONFIRM_ENSURE）
            if self._rule_appears("I_RAID_CONFIRM_Q") and self._rule_appears("I_RAID_CONFIRM_ENSURE", "I_FRESH_ENSURE"):
                btn = "I_RAID_CONFIRM_ENSURE" if self._rule_appears("I_RAID_CONFIRM_ENSURE") else "I_FRESH_ENSURE"
                return "act", _ef_act(f"click:{btn}")

            # 2) 再战确认弹窗的「不再提示」与旧版「确定」
            if reentry:
                if self._rule_appears("I_SHOW_AGAIN"):
                    return "act", _ef_act("click:I_SHOW_AGAIN")
                if self._rule_appears("I_FRESH_ENSURE") and not self._rule_appears("I_EXIT_DIALOG_NEW"):
                    return "act", _ef_act("click:I_FRESH_ENSURE")

            # 3) 退战确认弹窗（优先匹配新框标题 I_EXIT_DIALOG_NEW + I_EXIT_ENSURE_NEW，或旧框 I_EXIT_ENSURE）
            if rem > 0 and not reentry:
                if self._rule_appears("I_EXIT_DIALOG_NEW") and self._rule_appears("I_EXIT_ENSURE_NEW"):
                    return "act", _ef_act("click:I_EXIT_ENSURE_NEW")
                if self._rule_appears("I_EXIT_ENSURE"):
                    return "act", _ef_act("click:I_EXIT_ENSURE")

            # 4) 失败界面出现「再次挑战」（I_FIRE_AGAIN）：完成一次退战并触发再战
            if self._rule_appears("I_FIRE_AGAIN"):
                if not reentry:
                    self._rr_exit_four_remaining = max(0, rem - 1)
                    self._rr_exit_four_reentry_pending = True
                    self._rr_exit_four_done_count = int(getattr(self, "_rr_exit_four_done_count", 0) or 0) + 1
                    self._emit(
                        type="realm_raid_exit_four_step",
                        done=self._rr_exit_four_done_count,
                        remaining=self._rr_exit_four_remaining,
                    )
                return "act", _ef_act("click:I_FIRE_AGAIN")

            # 5) 已进入/重新进入战斗（准备页或战斗中，出现 I_EXIT / I_BATTLE_INFO / 准备鼓，且无失败界面）
            in_battle_now = (
                cur_page in ("page_battle_prepare", "page_battle")
                or self._rule_appears("I_EXIT", "GB_EXIT", "I_BATTLE_INFO", "I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT")
            ) and not self._rule_appears("I_FALSE", "I_WIN", "I_DE_WIN")
            if in_battle_now:
                if reentry:
                    self._rr_exit_four_reentry_pending = False
                    if rem <= 0:
                        self._rr_pending_target_index = None
                        self._rr_exit_four_idle_polls = 0
                        self._emit(
                            type="realm_raid_exit_four_complete",
                            exits_done=int(getattr(self, "_rr_exit_four_done_count", 0) or 0),
                        )
                        return "complete", None
                if rem > 0:
                    exit_btn = "I_EXIT" if self._rule_appears("I_EXIT") else ("GB_EXIT" if self._rule_appears("GB_EXIT") else None)
                    if exit_btn is not None:
                        return "act", _ef_act(f"click:{exit_btn}")

            # 6) 若意外出现胜利结算（如敌方直接退场），交还常规结算流程
            if self._rule_appears("I_WIN", "I_DE_WIN"):
                self._rr_reset_exit_four(clear_target=True)
                return "abort", None

            return "wait", None

        status, action = _check_frame(page)
        if status == "act":
            return action
        if status in ("abort", "complete"):
            return None

        # 过场加载帧（如刚点退战等待 I_FIRE_AGAIN 淡入、或刚点再战等待入场 I_EXIT）：短轮询避免落入常规结算把失败页点掉
        if hasattr(runner, "screenshot") and callable(runner.screenshot):
            stop_ev = getattr(self.live, "stop_event", None)
            for _ in range(8):
                if stop_ev is not None and stop_ev.is_set():
                    return None
                time.sleep(0.35)
                try:
                    runner.screenshot()
                except Exception:
                    break
                status, action = _check_frame(None)
                if status == "act":
                    return action
                if status in ("abort", "complete"):
                    return None

        self._rr_exit_four_idle_polls = int(getattr(self, "_rr_exit_four_idle_polls", 0) or 0) + 1
        if self._rr_exit_four_idle_polls >= 2:
            self._rr_reset_exit_four(clear_target=True)
        return None

    def _handle_battle_phase(self, page: Optional[str]) -> Optional[tuple[str, float, str]]:
        """处理战斗准备（点准备）、战斗中等待结算、以及多层结算领奖。"""
        if self.task == "SoulsTidy":
            # 御魂整理无战斗环节；奉纳领奖弹窗（I_UI_REWARD / 神赐 / 吉运）由 SoulsTidy 闭环接管，
            # 绝不误记为战斗结算而提前打断连续奉纳循环。
            return None
        if self.live is None or getattr(self.live, "runner", None) is None:
            return None

        runner = self.live.runner
        if self._rr_exit_four_active():
            rr_ef_act = self._handle_realm_raid_exit_four(runner, page)
            if rr_ef_act is not None:
                return rr_ef_act
        prepare_names = (
            "I_PREPARE_HIGHLIGHT",
            "GB_PREPARE_HIGHLIGHT",
            "I_PREPARE_DARK",
            "GI_PREPARE",
            "I_BATTLE_PREPARE",
        )
        settlement_names = (
            "I_WIN",
            "I_DE_WIN",
            "I_EXP_WIN",
            "I_GOLD_WIN",
            "I_D_VICTORY",
            "I_D_WIN_SHARE",
            "I_D_FAIL",
            "I_RYOU_DOKAN_WIN",
            "I_RYOU_DOKAN_BATTLE_OVER",
            "I_RYOU_DOKAN_TOPPA_RANK",
            "I_GREED_GHOST",
            "I_ST_FRAME",
            "I_REWARD",
            "I_UI_REWARD",
            "I_UI_REWARD_NEW",
            "I_REWARD_GOLD",
            "I_REWARD_STATISTICS",
            "I_BATTLE_STATE_INFO",
            "I_FALSE",
        )

        # 1. 准备界面：若有御魂不一致弹窗先关弹窗，真蛇先勾自动上阵，再等准备鼓亮起并点击准备
        if self.task == "TrueOrochi":
            if self._rule_appears("I_ST_AUTO_FALSE"):
                self._generic_battle_entered = True
                self._unban_labels("click:I_ST_AUTO_FALSE")
                self._clear_device_click_history()
                self._recent_actions.append("click:I_ST_AUTO_FALSE")
                return "click:I_ST_AUTO_FALSE", 0.96, "battle_prepare_modal"
            if self._rule_appears("I_ST_FIRE_PREPARE"):
                return self._mark_prepare_click("click:I_ST_FIRE_PREPARE", page or "page_battle_prepare")
            if page == "page_battle_prepare" and self._rule_appears("I_ST_AUTO_TRUE") and hasattr(runner, "screenshot"):
                self._generic_battle_entered = True
                stop_ev_ts = getattr(self.live, "stop_event", None)
                for _ in range(6):
                    if stop_ev_ts is not None and stop_ev_ts.is_set():
                        return None
                    time.sleep(0.8)
                    try:
                        runner.screenshot()
                    except Exception:
                        break
                    if not self._rule_appears("I_BUFF", "I_ST_AUTO_TRUE"):
                        page = "page_battle"
                        break
        if page in ("page_battle_prepare", "page_battle_team"):
            diff_soul = self._find_visible_rule_label(("I_CONFIRM_CLOSE_DIFF_SOUL",))
            if diff_soul:
                self._recent_actions.append(diff_soul)
                return diff_soul, 0.96, "battle_prepare_modal"
            bright_hit = self._find_visible_rule_label(("I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT", "GI_PREPARE"))
            if bright_hit:
                return self._mark_prepare_click(bright_hit, page)
            if hasattr(runner, "screenshot"):
                stop_ev = getattr(self.live, "stop_event", None)
                for _ in range(5):
                    if stop_ev is not None and stop_ev.is_set():
                        return None
                    time.sleep(0.7)
                    try:
                        runner.screenshot()
                    except Exception:
                        break
                    bright_hit = self._find_visible_rule_label(("I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT", "GI_PREPARE"))
                    if bright_hit:
                        return self._mark_prepare_click(bright_hit, page)
                    # 自动开战/锁阵容时可能跳过准备鼓直接进入战斗或极速结算：提前跳出 3.5s 等待交由战斗/结算闭环接管
                    if page == "page_battle_prepare" and (
                        self._rule_appears("I_BATTLE_INFO")
                        or self._detect_battle_outcome(runner) is not None
                        or self._find_visible_rule_label(settlement_names) is not None
                    ):
                        break
            fallback_prep = self._find_visible_rule_label(prepare_names)
            if fallback_prep:
                return self._mark_prepare_click(fallback_prep, page)
            # 准备页已自动切入战斗（如 e8528cfe 锁阵容/自动开战跳过准备鼓，画面仅剩 I_EXIT / I_BATTLE_START / I_BATTLE_INFO 或已出结算）：
            # 绝不 return None 抛给 30s 外部 LLM，直接降级为 page_battle 交由下方结算/等待闭环接管。
            if page == "page_battle_prepare" and (
                self._rule_appears("I_BATTLE_INFO", "I_EXIT", "GB_EXIT", "I_BATTLE_START")
                or self._detect_battle_outcome(runner) is not None
                or self._find_visible_rule_label(settlement_names) is not None
            ):
                page = "page_battle"
            else:
                return None

        non_battle_back_visible = self._rule_appears(
            "I_UI_BACK_BLUE",
            "I_UI_BACK_YELLOW",
            "I_UI_BACK_RED",
            "I_UI_BACK_CIRCLE",
            "I_BACK_BLUE",
            "I_EXPLORATION_TO_MAIN",
            "I_TOWN_GOTO_MAIN",
        )
        # 2. 结算 / 奖励界面：记录结算观察并点击推进到下一层直至退出战斗
        # 同时兼容浮在常规页面之上的"获得奖励"弹窗（I_UI_REWARD / I_UI_REWARD_NEW）
        # 以及战后额外奖励遮罩（如宠物「发现宝藏」/亲密度/成就弹窗导致 page=None 且返回键被遮挡）
        has_reward_banner = self._rule_appears(
            "I_UI_REWARD",
            "I_UI_REWARD_NEW",
            "I_D_VICTORY",
            "I_D_WIN_SHARE",
            "I_D_FAIL",
            "I_EXP_WIN",
            "I_GOLD_WIN",
            "I_RYOU_DOKAN_WIN",
            "I_RYOU_DOKAN_BATTLE_OVER",
            "I_RYOU_DOKAN_TOPPA_RANK",
            "I_GREED_GHOST",
            "I_ST_FRAME",
            "I_BCMJ_WIN",
        )
        if page is not None:
            self._post_settlement_overlay_clicks = 0
        # HeroTest（兵藏秘境 / 梦虚秘境）战后「请选择奖励」4 选 1 祝福弹窗：
        # 无论底层是否透出 page_hero_mode，必须先按 OAS 技能优先级（PVE/PVP/源赖光）选卡再点底部金色「确定」，点空白无效！
        if (
            self.task == "HeroTest"
            and page in (None, "page_hero_mode", "page_battle_result", "page_reward")
            and not self._rule_appears("I_BATTLE_INFO")
        ):
            ht_bless_act = self._pick_hero_test_blessing_action(runner, page)
            if ht_bless_act is not None:
                return ht_bless_act
        dd_on_active_screen = False
        if self.task == "DraftDuel" and page is None:
            # 协同对弈为多局梯次（最高 6 番胜 / 3 败终结）：单局结算后切入下局选人/上阵/大厅时，
            # 绝不可被 post_settlement_overlay 盲点 C_UI_REWARD 劫持，必须交回 DraftDuel 闭环续打。
            if self._rule_appears("I_POST_DRAFT_ROSTER", "I_DRAFT_NOT_OPEN", "I_LOBBY_BATTLE"):
                dd_on_active_screen = True
            else:
                try:
                    if hasattr(runner, "_round_number") and callable(runner._round_number) and runner._round_number() is not None:
                        dd_on_active_screen = True
                except Exception:
                    pass
                if not dd_on_active_screen:
                    img_ov = getattr(getattr(runner, "device", None), "image", None)
                    if img_ov is not None and getattr(img_ov, "ndim", 0) == 3:
                        try:
                            from module.atom.ocr import RuleOcr
                            auto_ov = getattr(self, "_dd_auto_deploy_ocr", None)
                            if auto_ov is None:
                                auto_ov = RuleOcr(roi=(915, 580, 140, 115), area=(915, 580, 140, 115), mode="Single", method="Default", keyword="自动", name="dd_auto_deploy_btn")
                                self._dd_auto_deploy_ocr = auto_ov
                            cfm_ov = getattr(runner, "O_BATTLE_CONFIRM", None) or getattr(self, "_dd_confirm_deploy_ocr", None)
                            if cfm_ov is None:
                                cfm_ov = RuleOcr(roi=(1060, 540, 210, 110), area=(1060, 540, 210, 110), mode="Single", method="Default", keyword="确定", name="dd_confirm_deploy_btn")
                                self._dd_confirm_deploy_ocr = cfm_ov
                            at = str(auto_ov.ocr(img_ov) or "")
                            ct = str(cfm_ov.ocr(img_ov) or "")
                            if ("自动" in at) or ("上阵" in at) or ("确定" in ct) or ("確定" in ct):
                                dd_on_active_screen = True
                        except Exception:
                            pass
        ht_on_active_screen = (
            self.task == "HeroTest"
            and page is None
            and self._rule_appears(
                "I_BATTLE",
                "I_BCMJ_BATTLE",
                "I_START_CHALLENGE",
                "I_BCMJ_RESET_CONFIRM",
                "I_REAL_MONEY",
                "I_SWITCH_HERO1",
                "I_SWITCH_HERO2",
                "I_CHECK_HERO1_EXP",
                "I_CHECK_HERO1_SKILL",
                "I_CHECK_HERO2_EXP",
                "I_CHECK_HERO2_SKILL",
            )
        )
        overlay_cap = 2 if self.task == "DraftDuel" else 4
        post_settlement_overlay = (
            page is None
            and not self._cr.pending
            and not non_battle_back_visible
            and not dd_on_active_screen
            and not ht_on_active_screen
            and int(getattr(self, "_post_settlement_overlay_clicks", 0) or 0) < overlay_cap
            and (
                self._generic_battle_saw_settlement
                or (self.task == "AreaBoss" and self._ab.in_active_fight and (
                    self._ab.current_fight_saw_win_or_reward or self._ab.current_fight_saw_defeat
                ))
            )
            and not self._rule_appears("I_AB_CLOSE_RED", "I_CHECK_AREA_BOSS", "I_FILTER", "I_AB_FILTER_OPENED")
        )
        detected_here = None
        if page in ("page_battle_result", "page_reward") or has_reward_banner or post_settlement_overlay or page is None:
            detected_here = self._detect_battle_outcome(runner)
        if (
            page in ("page_battle_result", "page_reward")
            or has_reward_banner
            or post_settlement_overlay
            or (page is None and (detected_here is not None or self._find_visible_rule_label(settlement_names) is not None))
        ):
            outcome_val = detected_here or ("reward" if post_settlement_overlay else "result")
            if self.task != "AreaBoss" and (
                self._generic_battle_entered
                or page == "page_battle_result"
                or outcome_val in ("win", "lose")
                or self._rule_appears(
                    "I_WIN", "I_DE_WIN", "I_EXP_WIN", "I_GOLD_WIN",
                    "I_D_VICTORY", "I_D_WIN_SHARE", "I_D_FAIL",
                    "I_RYOU_DOKAN_WIN", "I_RYOU_DOKAN_BATTLE_OVER", "I_RYOU_DOKAN_TOPPA_RANK",
                    "I_FALSE", "I_REWARD_STATISTICS",
                )
            ):
                self._note_battle_settlement_outcome(outcome_val)
            self._record_settlement_observation(page or "page_reward")
            if post_settlement_overlay and not has_reward_banner and detected_here is None:
                self._post_settlement_overlay_clicks = int(getattr(self, "_post_settlement_overlay_clicks", 0) or 0) + 1
            lab, conf, src = self._pick_settlement_action(page or "page_reward")
            self._emit(
                type="battle_settlement",
                task=self.task,
                page=page or ("post_reward_overlay" if post_settlement_overlay else "page_battle_result"),
                outcome=outcome_val,
                selected=lab,
            )
            self._recent_actions.append(lab)
            return lab, conf, src

        # 3. 战斗进行中（含点完准备后切镜/大招动画导致的短暂 page=None）
        in_combat_transition = (
            page is None
            and not non_battle_back_visible
            and (
                (
                    self.task == "AreaBoss"
                    and self._ab.in_active_fight
                    and (self._ab.current_fight_prepare_clicked or self._ab.current_fight_saw_combat)
                )
                or (self.task != "AreaBoss" and self._generic_battle_entered and not self._generic_battle_saw_settlement)
            )
        )
        if page == "page_battle" or in_combat_transition:
            if self.task != "AreaBoss":
                self._generic_battle_entered = True
                if self.task == "Secret":
                    self._secret_battle_entered_for_layer = True
                if self.task == "RyouToppa":
                    self._rt_battle_entered_for_target = True
                if self.task == "HeroTest":
                    self._ht_battle_entered_for_round = True
                if self.task == "GoryouRealm":
                    self._gr_battle_entered_for_round = True
                if self.task == "VersionActivity":
                    self._va_battle_entered_for_round = True
                if self.task == "Duel" and (page == "page_battle" or self._rule_appears("I_BATTLE_INFO")):
                    if not self._duel_combat_seen:
                        self._duel_combat_started_at = time.monotonic()
                    self._duel_combat_seen = True
                if self.task == "DraftDuel" and (page == "page_battle" or self._rule_appears("I_BATTLE_INFO")):
                    # 防止尚未进协同对弈大厅前被外来队列（如残留年兽）拉进战斗误置 _dd_combat_entered，
                    # 导致进大厅后立刻误判 series_ended 退场（复现 2026-12-05 f7854759）
                    if (
                        getattr(self, "_dd_visited_lobby", False)
                        or getattr(self, "_dd_entered_draft", False)
                        or getattr(self, "_dd_start_clicked", False)
                        or getattr(self, "_dd_combat_entered", False)
                    ):
                        self._dd_combat_entered = True
                        # 每场新战入战时重置单局自动上阵、大厅点击计数、匹配/等队长计时与结算遮罩计数，
                        # 支持连打至 6 番胜或 3 败结算，杜绝战间回大厅误触发 matchmaking_timeout
                        self._dd_start_clicked = False
                        self._dd_start_clicked_at = 0.0
                        self._dd_captain_wait_start = 0.0
                        self._dd_auto_deploy_clicked = False
                        self._dd_lobby_clicks = 0
                        self._dd_gold_win_streak = 0
                        self._post_settlement_overlay_clicks = 0
                        self._dd_last_draft_ts = time.monotonic()
            if self.task == "AreaBoss":
                if self._ab_fight_context_active():
                    if (page == "page_battle" or self._rule_appears("I_BATTLE_INFO")) and not self._ab.current_fight_saw_combat:
                        self._ab.current_fight_saw_combat = True
                        self._ab.combat_observed_count += 1
                        self._sync_live_ab_stats()
            hit = self._find_visible_rule_label(("I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT"))
            if hit and not (self.task == "TrueOrochi" and self._rule_appears("I_ST_AUTO_TRUE")):
                return self._mark_prepare_click(hit, page or "page_battle")
            if not hasattr(runner, "screenshot"):
                return None
            stop_ev = getattr(self.live, "stop_event", None)
            dev = getattr(runner, "device", None)
            self._arm_battle_stuck_guard(runner)
            esc_before = int(getattr(dev, "_escape_attempts", 0) or 0) if dev is not None else 0
            wait_deadline = time.monotonic() + (
                1380.0 if self.task == "OtherWorldTwilight"
                else 900.0 if self.task == "Hunt"
                else 500.0 if self.task == "TrueOrochi"
                else 480.0 if self.task == "Duel"
                else 360.0
            )
            last_emit = 0.0
            last_guard = time.monotonic()
            last_auto_check = 0.0
            null_streak = 0
            ts_auto_prep_streak = 0
            while time.monotonic() < wait_deadline:
                if stop_ev is not None and stop_ev.is_set():
                    return None
                now = time.monotonic()
                if now - last_guard >= 20.0:
                    self._arm_battle_stuck_guard(runner)
                    last_guard = now
                if now - last_emit >= 6.0:
                    self._emit(type="battle_wait", task=self.task, page="page_battle",
                               note="战斗进行中，等待自动战斗结束与结算验收")
                    _rec = getattr(getattr(runner, "device", None), "_e2e_recorder", None)
                    if _rec is not None:
                        try:
                            _rec.record_wait(getattr(runner.device, "image", None), reason="battle_wait")
                        except Exception:
                            pass
                    last_emit = now
                try:
                    bw_poll_s = max(0.25, min(2.0, float(os.environ.get("TOMOE_BATTLE_WAIT_POLL_S", "0.55") or 0.55)))
                except ValueError:
                    bw_poll_s = 0.55
                time.sleep(bw_poll_s)
                try:
                    runner.screenshot()
                except Exception:
                    return None
                # 严禁将底层 ESC 强制退战伪装成正常胜利结算
                if dev is not None and int(getattr(dev, "_escape_attempts", 0) or 0) > esc_before:
                    self._emit(type="battle_esc_interrupted", task=self.task, page="page_battle")
                    return None
                # 批量预取本帧战斗核心锚点（1 次 RPC 替代十余次串行匹配）
                if hasattr(runner, "prepare_appear_cache"):
                    try:
                        _bw_rules = []
                        for _bn in (
                            "I_BATTLE_INFO", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW",
                            "I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT",
                            "I_WIN", "I_FALSE", "I_REWARD", "I_UI_REWARD", "I_UI_REWARD_NEW",
                        ):
                            _br = self.live._resolve_rule(_bn) if hasattr(self.live, "_resolve_rule") else getattr(runner, _bn, None)
                            if _br is not None and hasattr(_br, "match"):
                                _bw_rules.append(_br)
                        if _bw_rules:
                            runner.prepare_appear_cache(_bw_rules)
                    except Exception:
                        pass
                # 防止误触战斗退出确认弹窗
                if hasattr(self.live, "_battle_exit_confirm_visible"):
                    try:
                        if self.live._battle_exit_confirm_visible():
                            self.live._cancel_battle_exit_dialog(reason="teacher_battle_wait")
                            self._arm_battle_stuck_guard(runner)
                            continue
                    except Exception:
                        pass
                in_active_combat_anchor = self._rule_appears("I_BATTLE_INFO")
                if self._ab_fight_context_active() and in_active_combat_anchor and not self._ab.current_fight_saw_combat:
                    self._ab.current_fight_saw_combat = True
                    self._ab.combat_observed_count += 1
                    self._sync_live_ab_stats()
                if self.task == "TrueOrochi":
                    if self._rule_appears("I_ST_AUTO_FALSE"):
                        self._unban_labels("click:I_ST_AUTO_FALSE")
                        self._clear_device_click_history()
                        self._recent_actions.append("click:I_ST_AUTO_FALSE")
                        return "click:I_ST_AUTO_FALSE", 0.96, "battle_prepare_modal"
                    if self._rule_appears("I_ST_FIRE_PREPARE"):
                        return self._mark_prepare_click("click:I_ST_FIRE_PREPARE", "page_battle_prepare")
                hit = self._find_visible_rule_label(("I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT"))
                if hit:
                    if self.task == "TrueOrochi" and self._rule_appears("I_ST_AUTO_TRUE"):
                        ts_auto_prep_streak += 1
                        if ts_auto_prep_streak < 6:
                            continue
                    ts_auto_prep_streak = 0
                    return self._mark_prepare_click(hit, "page_battle_prepare")
                ts_auto_prep_streak = 0
                outcome = self._detect_battle_outcome(runner)
                if outcome is not None or self._find_visible_rule_label(settlement_names):
                    if self.task != "AreaBoss" or self._ab_fight_context_active():
                        norm_out = self._note_battle_settlement_outcome(outcome or "result")
                    else:
                        norm_out = str(outcome or "result")
                    self._record_settlement_observation("page_battle_result")
                    lab, conf, src = self._pick_settlement_action("page_battle_result")
                    self._emit(
                        type="battle_settlement",
                        task=self.task,
                        page="page_battle_result",
                        outcome=norm_out,
                        selected=lab,
                    )
                    self._recent_actions.append(lab)
                    return lab, conf, src
                # 战斗锚点仍在且无结算弹窗：跳过高耗 _identify_page（省掉 1 次额外截屏 + 60 模板扫描）
                if in_active_combat_anchor:
                    cur_page = "page_battle"
                else:
                    try:
                        cur_page = self.live._identify_page(settled=False)
                    except Exception:
                        cur_page = None
                if cur_page in ("page_battle_result", "page_reward"):
                    outcome = self._detect_battle_outcome(runner)
                    raw_out = outcome or ("reward" if cur_page == "page_reward" else "result")
                    if self.task != "AreaBoss" or self._ab_fight_context_active():
                        norm_out = self._note_battle_settlement_outcome(raw_out)
                    else:
                        norm_out = str(raw_out)
                    self._record_settlement_observation(cur_page)
                    lab, conf, src = self._pick_settlement_action(cur_page)
                    self._emit(
                        type="battle_settlement",
                        task=self.task,
                        page=cur_page,
                        outcome=norm_out,
                        selected=lab,
                    )
                    self._recent_actions.append(lab)
                    return lab, conf, src
                if cur_page == "page_battle":
                    null_streak = 0
                    if self._ab_fight_context_active() and not self._ab.current_fight_saw_combat:
                        self._ab.current_fight_saw_combat = True
                        self._ab.combat_observed_count += 1
                        self._sync_live_ab_stats()
                    # 巡检是否误处于「手动」模式，若是则自动切换为「自动」防止战斗空等停滞
                    if now - last_auto_check >= 4.5 and (now - float(getattr(self, "_last_auto_recover_at", 0.0) or 0.0)) >= 8.0:
                        last_auto_check = now
                        img = getattr(dev, "image", None) if dev is not None else None
                        if img is not None:
                            try:
                                from tasks.Component.GeneralBattle.assets import GeneralBattleAssets
                                hand_txt = str(GeneralBattleAssets.O_BATTLE_HAND.ocr(img) or "")
                                if "手动" in hand_txt:
                                    auto_txt = str(GeneralBattleAssets.O_BATTLE_AUTO.ocr(img) or "")
                                    if "自动" not in auto_txt:
                                        from module.atom.click import RuleClick
                                        if not hasattr(runner, "C_BATTLE_RECOVER_AUTO"):
                                            setattr(
                                                runner,
                                                "C_BATTLE_RECOVER_AUTO",
                                                RuleClick(
                                                    roi_front=(35, 644, 52, 34),
                                                    roi_back=(35, 644, 52, 34),
                                                    name="battle_recover_auto",
                                                ),
                                            )
                                        self._last_auto_recover_at = now
                                        self._unban_labels("click:C_BATTLE_RECOVER_AUTO")
                                        self._clear_device_click_history()
                                        self._arm_battle_stuck_guard(runner)
                                        self._emit(type="battle_auto_recovered", task=self.task, page="page_battle")
                                        self._recent_actions.append("click:C_BATTLE_RECOVER_AUTO")
                                        return "click:C_BATTLE_RECOVER_AUTO", 0.96, "battle_auto_recover"
                            except Exception:
                                pass
                    continue
                if cur_page is None:
                    null_streak += 1
                    # 若短暂黑屏/大招过场后已落回地域鬼王详情页，跳出给后续状态机验收
                    if self._rule_appears("I_AB_CLOSE_RED", "I_CHECK_AREA_BOSS", "I_FILTER", "I_AB_FILTER_OPENED"):
                        return None
                    if in_combat_transition and null_streak >= 10:
                        return None
                    continue
                # 防御性兜底：若战斗图标（I_EXIT / GB_EXIT / I_BATTLE_INFO / I_BATTLE_START）仍在画面且未出现
                # 真正的探索大地图锚点，说明单帧误命中了冻结 trace/live.py 的 I_BATTLE_START -> page_exploration 探针，
                # 继续等待战斗结束，绝不跳出 battle_wait 触发 LLM 误点 I_EXIT。
                if (
                    cur_page == "page_exploration"
                    and self._rule_appears("I_EXIT", "GB_EXIT", "I_BATTLE_INFO", "I_BATTLE_START")
                    and not self._rule_appears(
                        "I_CHECK_EXPLORATION",
                        "I_EXPLORATION_TITLE",
                        "I_EXPLORATION_GOTO_REALM_RAID",
                        "I_EXPLORATION_GOTO_SOUL_ZONE",
                        "I_EXPLORATION_GOTO_AREA_BOSS",
                    )
                ):
                    continue
                # 已切换到非战斗页面（例如结算消失直接回到鬼王详情页 / 斗技大厅 / 町中）
                if self.task == "Duel" and self._duel_combat_seen and cur_page in ("page_duel", "page_town", "page_shikigami_records"):
                    self._note_battle_settlement_outcome("result")
                return None
            if self._rule_appears("I_BATTLE_INFO") or page == "page_battle":
                self._arm_battle_stuck_guard(runner)
                return None, 1.0, "cooldown_exhausted"
        return None

    def _ab_read_boss_config(self) -> tuple[int, bool]:
        """读取 OAS 配置中的鬼王挑战数量（1..3）与热门/收藏开关；离线测试缺省 1 只、热门。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        boss_cfg = getattr(getattr(getattr(runner, "config", None), "area_boss", None), "boss", None)
        if boss_cfg is None:
            return 1, False
        try:
            n = int(getattr(boss_cfg, "boss_number", 1) or 1)
        except (TypeError, ValueError):
            n = 1
        n = max(1, min(3, n))
        use_collect = bool(getattr(boss_cfg, "use_collect", False))
        return n, use_collect

    def _ab_slot_greyed_out(self, slot_name: str) -> bool:
        """同 OAS ScriptTask._battle_is_available：在真实 1280x720 帧上检测挑战按钮是否置灰（饱和度<60）。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        image = getattr(getattr(runner, "device", None), "image", None)
        rule = getattr(runner, slot_name, None) if runner is not None else None
        roi = getattr(rule, "roi_front", None) if rule is not None else None
        if image is None or not isinstance(roi, (list, tuple)) or len(roi) != 4:
            return False
        if getattr(image, "shape", None) != (720, 1280, 3) or str(getattr(image, "dtype", "")) != "uint8":
            return False
        try:
            import cv2
            x, y, w, h = [int(v) for v in roi]
            crop = image[y:y + h, x:x + w]
            if crop.size == 0:
                return False
            sat = float(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
            return sat < 60.0
        except Exception:
            return False

    def _ab_sync_prev_action(self, state, page: Optional[str]) -> None:
        prev = getattr(state, "prev_target", None)
        if not isinstance(prev, str) or not prev:
            return
        canon_slot = _AreaBossLifecycle.SLOT_ALIASES.get(prev)
        if canon_slot:
            self._ab.current_slot = canon_slot
            self._ab.slot_fire_attempts = 0
        elif prev in ("RES_FIRE", "I_FIRE", "GI_FIRE"):
            if page in ("page_area_boss", "page_area_boss_detail") and not self._any_battle_or_settlement_visible():
                self._ab.slot_fire_attempts += 1
                if getattr(self.live, "_ab_invalid_fire", False) or self._ab.slot_fire_attempts >= 2:
                    self._ab.quota_exhausted_on_fire = True
                    if self._ab.current_slot:
                        self._ab.unavailable_slots.add(self._ab.current_slot)
                        self._ab.slot_outcomes.setdefault(self._ab.current_slot, "unavailable")
            elif self._ab.entered_area_boss:
                self._ab.in_active_fight = True
        elif prev in ("I_PREPARE_HIGHLIGHT", "GB_PREPARE_HIGHLIGHT", "I_PREPARE_DARK", "GB_PREPARE_DARK", "GI_PREPARE"):
            if self._ab_fight_context_active():
                self._ab.current_fight_prepare_clicked = True
                if self._ab.prepare_clicked_count <= 0:
                    self._ab.prepare_clicked_count = 1
        self._sync_live_ab_stats()

    def _ab_recompute_challenges_done(self) -> bool:
        accounted = len(self._ab.slot_outcomes) + self._ab.unassigned_fought_count
        done = bool(
            accounted >= self._ab.target_bosses
            or (self._ab.quota_exhausted_on_fire and (self._ab.settlement_verified_count >= 1 or accounted >= 1))
        )
        self._ab.challenges_done = done
        return done

    def _ab_leave_area_boss_map(self) -> Optional[tuple[str, float, str]]:
        """从地域鬼王主图安全返回探索页，通过绑定动态别名绕过 live._area_boss_should_defer_fire 的返回拦截。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return None
        runner = self.live.runner
        for back_name in ("I_UI_BACK_YELLOW", "I_BACK_BLUE", "I_UI_BACK_BLUE", "I_UI_BACK_RED", "I_UI_BACK_CIRCLE"):
            rule = self.live._resolve_rule(back_name) if hasattr(self.live, "_resolve_rule") else getattr(runner, back_name, None)
            if rule is None or not hasattr(rule, "match"):
                continue
            try:
                if runner.appear(rule):
                    setattr(runner, "I_AB_RETURN_EXPLORATION", rule)
                    lab = "click:I_AB_RETURN_EXPLORATION"
                    self._unban_labels(lab, f"click:{back_name}")
                    self._recent_actions.append(lab)
                    self._emit(type="area_boss_return", task=self.task, page="page_area_boss",
                               via=back_name, selected=lab)
                    return lab, 0.96, "area_boss_return_courtyard"
            except Exception:
                continue
        return None

    def _nian_find_cancel_confirm_btn(self, runner) -> Optional[str]:
        """识别年兽取消排队二次确认悬浮窗的「确定」按钮（兼容旧模板、新版双菱形确认键与 OCR 兜底）。"""
        if self.live is None or runner is None:
            return None
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is not None and getattr(img, "ndim", 0) == 3:
            try:
                from module.device.escape_popup import game_exit_dialog_present
                if game_exit_dialog_present(img):
                    return None
            except Exception:
                pass
        # 严禁把「确认退出战斗吗？」弹窗误认成年兽取消排队确认窗
        if self._rule_appears("I_EXIT_DIALOG_NEW"):
            return None
        for conf_btn in ("I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL", "I_UI_CONFIRM_V2", "I_UI_CONFIRM_YES"):
            if self._rule_appears(conf_btn):
                return conf_btn
        nian_context = bool(
            getattr(self, "_nian_cancel_clicked", False)
            or self._rule_appears("I_N_WAITING", "I_UI_CANCEL", "I_UI_CANCEL_SAMLL")
        )
        if nian_context:
            for conf_btn in ("I_EXIT_ENSURE_NEW", "I_HARVEST_MAIL_CONFIRM", "I_EXIT_ENSURE"):
                if self._rule_appears(conf_btn):
                    return conf_btn
            if img is not None and getattr(img, "shape", None) == (720, 1280, 3):
                try:
                    from module.atom.click import RuleClick
                    from module.atom.ocr import RuleOcr

                    roi_x, roi_y, roi_w, roi_h = 260, 100, 760, 540
                    ocr_rule = getattr(self, "_nian_cancel_modal_ocr", None)
                    if ocr_rule is None:
                        ocr_rule = RuleOcr(
                            roi=(roi_x, roi_y, roi_w, roi_h),
                            area=(roi_x, roi_y, roi_w, roi_h),
                            mode="Full",
                            method="Default",
                            keyword="",
                            name="nian_cancel_modal",
                        )
                        self._nian_cancel_modal_ocr = ocr_rule
                    items = ocr_rule.detect_and_ocr(img, logDisplay=False) or []
                    parsed: list[tuple[str, tuple[int, int, int, int]]] = []
                    for it in items:
                        txt = self._wq_norm_text(getattr(it, "ocr_text", ""))
                        box = getattr(it, "box", None)
                        if not txt or box is None:
                            continue
                        rx, ry, rw, rh = self._wq_box_xywh(box)
                        if rw <= 0 or rh <= 0:
                            continue
                        parsed.append((txt, (rx + roi_x, ry + roi_y, rw, rh)))
                    joined = "".join(t for t, _ in parsed)
                    if (
                        joined
                        and "退出游戏" not in joined
                        and "离开游戏" not in joined
                        and any(k in joined for k in ("取消", "排队", "匹配", "退出", "停止", "离开"))
                    ):
                        cancel_xs = [
                            b[0] + b[2] / 2.0 for t, b in parsed if t == "取消" or "取消" in t
                        ]
                        min_cx = min(cancel_xs) if cancel_xs else None
                        candidates = [
                            b for t, b in parsed
                            if t in ("确定", "确认") and b[1] >= 150
                        ]
                        if min_cx is not None:
                            right_cands = [b for b in candidates if (b[0] + b[2] / 2.0) > min_cx + 30]
                            if right_cands:
                                candidates = right_cands
                        if candidates:
                            # 优先选靠右/靠下的「确定」按钮并适当外扩点击区域
                            bx, by, bw, bh = max(candidates, key=lambda b: (b[0], b[1]))
                            pad_x = max(12, int((110 - bw) / 2)) if bw < 110 else 6
                            pad_y = max(8, int((44 - bh) / 2)) if bh < 44 else 4
                            click_box = (
                                max(0, bx - pad_x),
                                max(0, by - pad_y),
                                min(1280 - max(0, bx - pad_x), bw + 2 * pad_x),
                                min(720 - max(0, by - pad_y), bh + 2 * pad_y),
                            )
                            setattr(
                                runner,
                                "C_NIAN_CANCEL_CONFIRM",
                                RuleClick(roi_front=click_box, roi_back=click_box, name="nian_cancel_confirm"),
                            )
                            return "C_NIAN_CANCEL_CONFIRM"
                except Exception:
                    pass
        return None

    def _is_courtyard_confirmed(self) -> bool:
        """在当前帧上确认处于庭院（page_main）且无战斗/结算/鬼王叠层。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return False
        if self._any_battle_or_settlement_visible() or self._rule_appears("I_AB_CLOSE_RED", "I_CHECK_AREA_BOSS"):
            return False
        if self.task == "Nian" and (
            self._rule_appears("I_N_WAITING")
            or (
                getattr(self, "_nian_cancel_clicked", False)
                and self._nian_find_cancel_confirm_btn(self.live.runner) is not None
            )
        ):
            return False
        runner = self.live.runner
        try:
            from tasks.GameUi.courtyard import courtyard_visible
            if courtyard_visible(runner):
                return True
        except Exception:
            pass
        if self._rule_appears("I_CHECK_EXPLORATION", "I_CHECK_TOWN"):
            return False
        return self._rule_appears(
            "I_CHECK_MAIN",
            "I_MAIN_GOTO_SHIKIGAMI_RECORDS",
            "I_MAIN_GOTO_EXPLORATION",
            "I_MAIN_GOTO_GUILD",
        )

    def _check_area_boss_courtyard_completion(self, page: Optional[str]) -> Optional[str]:
        """当地域鬼王完成挑战与结算验收并回到庭院（page_main）后，双帧确认庭院再标记完成。"""
        if self.task != "AreaBoss" or not self._ab.challenges_done or self._ab.courtyard_completed_emitted:
            return None
        if page != "page_main":
            return None
        if not self._is_courtyard_confirmed():
            return None
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        if runner is not None and hasattr(runner, "screenshot"):
            try:
                runner.screenshot()
            except Exception:
                return None
            if not self._is_courtyard_confirmed():
                return None

        self._ab.courtyard_completed_emitted = True
        self._sync_live_ab_stats()
        stats = getattr(self.live, "stats", None)
        fought_ok = (
            self._ab.settlement_verified_count >= 1
            and (self._ab.prepare_clicked_count >= 1 or self._ab.combat_observed_count >= 1)
        )
        if isinstance(stats, dict):
            stats["ab_courtyard_verified"] = True
            stats["ab_courtyard_verified_at"] = time.time()
            stats["courtyard_verified"] = True
            stats["courtyard_verified_at"] = stats["ab_courtyard_verified_at"]
            if fought_ok:
                stats["task_completed"] = True
            else:
                stats["ab_already_done_today"] = True

        if fought_ok:
            self._emit(
                type="area_boss_completed",
                task=self.task,
                page="page_main",
                fought=self._ab.settlement_verified_count,
                prepare_clicked=self._ab.prepare_clicked_count,
                combat_observed=self._ab.combat_observed_count,
                courtyard_verified=True,
            )
            return "area_boss_completed"

        self._emit(
            type="area_boss_returned_no_new_fight",
            task=self.task,
            page="page_main",
            already_ranked=self._ab.already_ranked_count,
            unavailable=len(self._ab.unavailable_slots),
            courtyard_verified=True,
        )
        return "area_boss_already_done_returned"

    def _confirm_courtyard_dual_frame(self, page: Optional[str]) -> bool:
        """双帧确认当前处于游戏庭院（page_main），避免误识别或残影。"""
        if page != "page_main":
            return False
        if not self._is_courtyard_confirmed():
            return False
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        if runner is not None and hasattr(runner, "screenshot"):
            try:
                runner.screenshot()
            except Exception:
                return False
            if not self._is_courtyard_confirmed():
                return False
        return True

    def _ka_public_dialog_identity(self) -> int:
        """调用 OAS 官方像素模板检测结界挂卡「是否公开寄养」确认弹窗（命中 3 个区域=3）。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is None:
            return 0
        try:
            from tasks.KekkaiActivation.activation import public_identity
            return int(public_identity(img) or 0)
        except Exception:
            return 0

    def _ka_public_dialog_visible(self) -> bool:
        """判断是否正弹出结界挂卡公开寄养确认弹窗。"""
        if self._ka_public_dialog_identity() == 3:
            return True
        if self._ka_activated_clicked and self._rule_appears("I_UI_CONFIRM") and self._rule_appears("I_UI_CANCEL"):
            return True
        return False

    def _ka_ensure_public_confirm_label(self) -> str:
        """返回公开寄养确认弹窗的「确定」离散动作标签（优先挂接 OAS 精确 RuleClick）。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        if runner is not None:
            if not hasattr(runner, "KEKKAI_PUBLIC_HOSTING_CONFIRM_ONCE"):
                try:
                    from module.atom.click import RuleClick
                    runner.KEKKAI_PUBLIC_HOSTING_CONFIRM_ONCE = RuleClick(
                        (689, 423, 130, 32),
                        (669, 411, 171, 58),
                        name="KEKKAI_PUBLIC_HOSTING_CONFIRM_ONCE",
                    )
                except Exception:
                    pass
            if hasattr(runner, "KEKKAI_PUBLIC_HOSTING_CONFIRM_ONCE") and (
                self._ka_public_dialog_identity() == 3 or not self._rule_appears("I_UI_CONFIRM")
            ):
                return "click:KEKKAI_PUBLIC_HOSTING_CONFIRM_ONCE"
        return "click:I_UI_CONFIRM"

    def _ka_card_truly_active(self, *, dual_frame: bool = False) -> bool:
        """严格按 OAS activation.py 标准判定结界卡已真正激活：
        必须无公开寄养弹窗、无空位/黄色激活键，且 I_A_INVITE（邀请）出现，
        同时不能是到期未收取的 00:00:00 过期卡；
        dual_frame=True 时额外重新截一帧双帧确认。绝不把 I_A_DEMOUNT 当成已激活！
        """
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        if runner is None or self.live is None:
            return False

        def _check_once() -> bool:
            if self._ka_public_dialog_identity() > 0 or self._ka_public_dialog_visible():
                return False
            if self._rule_appears("I_A_EMPTY", "I_A_ACTIVATE_YELLOW"):
                return False
            rule = self.live._resolve_rule("I_A_INVITE")
            if rule is None:
                return False
            try:
                invite_ok = bool(runner.appear(rule, threshold=0.8))
            except TypeError:
                try:
                    invite_ok = bool(runner.appear(rule))
                except Exception:
                    return False
            except Exception:
                return False
            if not invite_ok:
                return False
            # 到期未收取的旧结界卡在 page_guild_card 也会显示 I_A_INVITE + 00:00:00，绝不可误判为已激活
            _sec, explicit_zero = self._ka_probe_card_remaining_time()
            if explicit_zero:
                return False
            return True

        if not _check_once():
            return False
        if dual_frame and hasattr(runner, "screenshot"):
            try:
                runner.screenshot()
            except Exception:
                return False
            if not _check_once():
                return False
        return True

    def _kekkai_stop_requested(self) -> bool:
        ev = getattr(self.live, "stop_event", None) if self.live is not None else None
        return bool(ev is not None and callable(getattr(ev, "is_set", None)) and ev.is_set())

    def _ku_is_in_friend_realm_safe(self) -> bool:
        """判断是否正处于好友结界（防止误在好友结界点击食盒/酒壶/宝箱）。"""
        if self.live is None:
            return False
        for fn_nm in ("_ku_friend_realm_name", "_ku_in_friend_realm"):
            fn = getattr(self.live, fn_nm, None)
            if callable(fn):
                try:
                    if fn():
                        return True
                except Exception:
                    pass
        return False

    def _record_kekkai_next_run(
        self,
        *,
        task: str,
        remaining_seconds: int,
        source: str,
        preserve_display: Optional[str] = None,
        extra: Optional[dict] = None,
    ) -> Optional[str]:
        """将结界挂卡（按结界卡剩余时长）或结界蹭卡（每6小时/按实际寄养倒计时）的下次执行时间写入回执 stats。"""
        sec = int(remaining_seconds or 0)
        if sec <= 0:
            return None
        display = preserve_display or format_kekkai_duration_hms(sec)
        target_dt = datetime.now().astimezone() + timedelta(seconds=sec)
        iso = target_dt.isoformat(timespec="seconds")
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if task == "KekkaiActivation":
            if source != "card_expired_retry_10m":
                self._ka_card_res_seconds = sec
                self._ka_card_res_text = display
                if isinstance(stats, dict):
                    stats["ka_card_res_time"] = display
                    stats["ka_card_res_seconds"] = sec
        elif task == "KekkaiUtilize":
            self._ku_res_seconds = sec
            self._ku_res_text = display
            if isinstance(stats, dict):
                stats["ku_res_time"] = display
                stats["ku_res_seconds"] = sec
        if isinstance(stats, dict):
            stats["next_run_seconds"] = sec
            stats["recommended_next_run"] = iso
            stats["next_run_source"] = source
        payload = {
            "type": "kekkai",
            "event": "next_run_computed",
            "task": task,
            "remaining_time": display,
            "remaining_seconds": sec,
            "recommended_next_run": iso,
            "source": source,
        }
        if isinstance(extra, dict):
            payload.update(extra)
        self._emit(**payload)
        return iso

    def _ka_probe_card_remaining_time(self) -> tuple[Optional[int], bool]:
        """探测结界卡页面（page_guild_card）当前结界卡的剩余时间。
        返回 (正剩余秒数或None, 是否明确读到00:00:00到期未收取)。
        """
        if self.live is None:
            return None, False
        runner = getattr(self.live, "runner", None)
        if runner is None:
            return None, False
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None:
            return None, False

        saw_zero = False
        ocr = getattr(runner, "O_CARD_ALL_TIME", None)
        if ocr is not None:
            # 优先使用 ocr_single 读取原始文本，准确区分真实「00:00:00」与空串/OCR 失败
            ocr_single_fn = getattr(ocr, "ocr_single", None)
            if callable(ocr_single_fn):
                try:
                    raw_text = ocr_single_fn(img)
                    sec = parse_kekkai_duration_seconds(raw_text)
                    if sec and sec > 0:
                        return sec, False
                    if is_kekkai_zero_duration(raw_text):
                        saw_zero = True
                except Exception:
                    pass
            else:
                for method_name in ("ocr_duration", "ocr"):
                    fn = getattr(ocr, method_name, None)
                    if callable(fn):
                        try:
                            val = fn(img)
                            sec = parse_kekkai_duration_seconds(val)
                            if sec and sec > 0:
                                return sec, False
                            if is_kekkai_zero_duration(val):
                                saw_zero = True
                        except Exception:
                            pass

        # 兜底：若为 1280x720 真实画面，放宽右侧剩余时长区域 OCR（兼容不同字号/偏移）
        if (
            getattr(img, "shape", None) == (720, 1280, 3)
            and str(getattr(img, "dtype", "")) == "uint8"
        ):
            try:
                from module.atom.ocr import RuleOcr
                wide_ocr = RuleOcr(
                    roi=(870, 235, 220, 80),
                    area=(870, 235, 220, 80),
                    mode="Single",
                    method="Default",
                    keyword="",
                    name="ka_card_time_wide",
                )
                raw_wide = wide_ocr.ocr(img)
                sec = parse_kekkai_duration_seconds(raw_wide)
                if sec and sec > 0:
                    return sec, False
                if is_kekkai_zero_duration(raw_wide):
                    saw_zero = True
            except Exception:
                pass
        return None, saw_zero

    def _ka_is_expired_card_visible(self) -> bool:
        """判断是否在结界卡页面明确看到已到期未收取的 00:00:00 结界卡。"""
        sec, explicit_zero = self._ka_probe_card_remaining_time()
        return bool(explicit_zero and not sec)

    def _ka_read_card_remaining_time(self) -> Optional[int]:
        """在结界卡页面（page_guild_card）读取当前激活结界卡的剩余持续时间，用于动态排程。"""
        if self.live is None:
            return None
        runner = getattr(self.live, "runner", None)
        if runner is None:
            return None

        sec, _explicit_zero = self._ka_probe_card_remaining_time()
        if sec is None and self._ka_activated_clicked and hasattr(runner, "screenshot"):
            # 刚激活时卡片时长数字可能有短暂过渡动画，补截一帧重读
            try:
                time.sleep(0.55)
                runner.screenshot()
                sec, _explicit_zero = self._ka_probe_card_remaining_time()
            except Exception:
                sec = None

        if sec and sec > 0:
            self._record_kekkai_next_run(
                task="KekkaiActivation",
                remaining_seconds=sec,
                source="card_remaining_time",
            )
            return sec
        return None

    def _kekkai_auto_fill_enabled(self) -> bool:
        """检查当前结界任务是否按用户 OAS 配置启用了式神育成「智能放入」（I_AUTO_FILL）。"""
        if self.task == "KekkaiUtilize":
            return bool(self._oas_cfg_bool("utilize_config", "auto_fill", default=False))
        if self.task == "KekkaiActivation":
            af = bool(self._oas_cfg_bool("activation_config", "auto_fill", default=False))
            eb = bool(self._oas_cfg_bool("activation_config", "exchange_before", default=True))
            em = bool(self._oas_cfg_bool("activation_config", "exchange_max", default=True))
            return af and (eb or em)
        return False

    def _kekkai_in_friend_realm_growth(self) -> bool:
        """判断是否处于好友结界/好友寄养页（严禁在好友结界点击自家育成按钮）。"""
        if self._ku_is_in_friend_realm_safe():
            return True
        if self._rule_appears("I_CHECK_FRIEND_REALM_1", "I_CHECK_FRIEND_REALM_2", "I_CHECK_FRIEND_REALM_3"):
            return True
        if self.task == "KekkaiUtilize" and self.live is not None:
            stats = getattr(self.live, "stats", None) or {}
            if (
                int(getattr(self.live, "_ku_enter_click", 0) or 0) > 0
                or int(stats.get("ku_enter_click") or 0) > 0
            ):
                return True
        return False

    def _kekkai_should_yield_for_auto_fill(self, page: Optional[str]) -> bool:
        """在自家式神育成页尚未完成「智能放入」前，暂停抢跑 hard:KU_ADD 与早停 hung，交由策略先点 I_AUTO_FILL。"""
        if self.task not in ("KekkaiUtilize", "KekkaiActivation"):
            return False
        if page != "page_guild_realm_growth":
            return False
        if not self._kekkai_auto_fill_enabled():
            return False
        if bool(getattr(self, "_kekkai_auto_fill_done", False)):
            return False
        if int(getattr(self, "_kekkai_auto_fill_clicks", 0) or 0) >= 2:
            return False
        if self._kekkai_in_friend_realm_growth():
            return False
        return self._rule_appears("I_AUTO_FILL") and not self._rule_appears("I_REMOVE_ALL")

    def _kekkai_enter_growth_action(self, runner) -> Optional[str]:
        """构造从自家结界主界面（page_guild_realm）点击「式神育成」木牌进入育成页的确定性标签。"""
        if runner is None:
            return None
        ocr_rule = getattr(runner, "O_R_SHIKIGAMI", None)
        if ocr_rule is not None:
            img = getattr(getattr(runner, "device", None), "image", None)
            if (
                img is not None
                and getattr(img, "shape", None) == (720, 1280, 3)
                and str(getattr(img, "dtype", "")) == "uint8"
            ):
                try:
                    box = ocr_rule.ocr(img)
                    if box and len(box) == 4 and int(box[2]) > 0 and int(box[3]) > 0:
                        return "click:O_R_SHIKIGAMI"
                except Exception:
                    pass
                # 竖排毛笔字「式神育成」水平 OCR 返回 (0,0,0,0) 时，直接瞄准中部「式神育成」木牌区域，
                # 避免 O_R_SHIKIGAMI 宽 ROI 上半部分落入空白天空。
                try:
                    from module.atom.click import RuleClick
                    sign_rule = RuleClick(
                        roi_front=(625, 330, 65, 120),
                        roi_back=(625, 330, 65, 120),
                        name="KEKKAI_SHIKIGAMI_SIGN",
                    )
                    setattr(runner, "KEKKAI_SHIKIGAMI_SIGN", sign_rule)
                    return "click:KEKKAI_SHIKIGAMI_SIGN"
                except Exception:
                    return "click:O_R_SHIKIGAMI"
            return "click:O_R_SHIKIGAMI"
        if hasattr(runner, "R_SHIKIGAMI"):
            return "click:R_SHIKIGAMI"
        return None

    def _kekkai_find_card_exp_bubble_click(self):
        """检测自家结界右侧「结界卡」上方的 EXP 经验气泡。

        实机取证（2026-12-14 cdfb7677 / 0cdf2611）：OAS 的 I_CARD_EXP（0.46）与 I_A_HARVEST_EXP（0.41）
        在当前结界皮肤上失配，且 KekkaiUtilize runner 不含 I_CARD_ENTRY_*；
        而 I_UTILIZE_EXP 模板在右侧结界卡区域 [820:1120, 90:330] 精确命中 0.829（无气泡时 <0.55），
        本地 OCR 同区识别 'EXP' 置信度 0.9999。两者结合实现零误报精准点击。
        """
        if self.live is None:
            return None
        runner = getattr(self.live, "runner", None)
        if runner is None:
            return None
        img = getattr(getattr(runner, "device", None), "image", None)
        if (
            img is None
            or getattr(img, "shape", None) != (720, 1280, 3)
            or str(getattr(img, "dtype", "")) != "uint8"
        ):
            return None

        click_xy: Optional[tuple[int, int]] = None
        asset_name = "KEKKAI_CARD_EXP_TPL"
        try:
            import cv2
            u_rule = getattr(runner, "I_UTILIZE_EXP", None)
            tpl = getattr(u_rule, "image", None) if u_rule is not None else None
            if tpl is not None and getattr(tpl, "ndim", 0) == 3:
                x0, y0, x1, y1 = 820, 90, 1120, 330
                crop = img[y0:y1, x0:x1]
                th, tw = tpl.shape[:2]
                if crop.shape[0] >= th and crop.shape[1] >= tw:
                    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
                    _, mx, _, loc = cv2.minMaxLoc(res)
                    if float(mx) >= 0.72:
                        click_xy = (x0 + int(loc[0]) + tw // 2, y0 + int(loc[1]) + th // 2)
        except Exception:
            click_xy = None

        if click_xy is None:
            try:
                import numpy as np
                from vision.ocr_bridge import get_tomoe_ocr_proxy
                ox0, oy0, ox1, oy1 = 830, 110, 1080, 320
                crop_ocr = img[oy0:oy1, ox0:ox1]
                for item in (get_tomoe_ocr_proxy().detect_and_ocr(crop_ocr) or []):
                    txt = str(getattr(item, "ocr_text", "") or getattr(item, "text", "") or "").strip().upper()
                    sc = float(getattr(item, "score", 0.0) or 0.0)
                    box = getattr(item, "box", None)
                    if box is not None and sc >= 0.75 and (txt == "EXP" or (txt.startswith("EXP") and len(txt) <= 4)):
                        arr = np.asarray(box, dtype=np.float32)
                        cx = ox0 + int(round(float(arr[:, 0].mean())))
                        cy = oy0 + int(round(float(arr[:, 1].mean())))
                        click_xy = (cx, cy)
                        asset_name = "KEKKAI_CARD_EXP_OCR"
                        break
            except Exception:
                click_xy = None

        if click_xy is None:
            return None
        bx, by = click_xy
        roi = (max(0, bx - 16), max(0, by - 16), 32, 32)
        try:
            from module.atom.click import RuleClick
            return RuleClick(roi_front=roi, roi_back=roi, name=asset_name)
        except Exception:
            import types
            return types.SimpleNamespace(name=asset_name, roi_front=roi, roi_back=roi)

    def _kekkai_find_card_harvest_bubble_click(self, *, force_above_sign: bool = False):
        """在自家结界页定位「结界卡」牌子正上方的圆形收获气泡（兼容 6 星太阴等 OAS 缺模板气泡）。
        - 首先通过 CARD_ENTRY 规则定位「结界卡」牌子位置（兼容默认/恋心/花海等所有结界皮肤）；
        - 在牌子正上方物理带内检测金边深底圆形收获气泡（4 象限金环 + 深色内芯，空背景零误报）；
        - 当 force_above_sign=True（刚在 page_guild_card 实测 00:00:00 到期未收取后回结界强收）时，
          即使气泡暂时被跑马灯/提示条部分遮挡，也会返回牌子正上方标准气泡坐标进行收取。
        """
        if self.live is None:
            return None
        runner = getattr(self.live, "runner", None)
        if runner is None:
            return None

        sign_roi = None
        for entry_name in (
            "I_CARD_ENTRY_LIANXIN",
            "I_CARD_ENTRY_HUAHAI",
            "I_CARD_ENTRY_TOMOE1",
            "I_CARD_ENTRY_NATIVE",
            "I_CARD_ENTRY",
            "I_CARD_ENTRY_TEXT",
        ):
            r = self._kekkai_appear_rule(entry_name)
            if r is not None and getattr(r, "roi_front", None) is not None:
                try:
                    rf = tuple(int(v) for v in r.roi_front)
                    if len(rf) == 4 and rf[2] > 0 and rf[3] > 0:
                        sign_roi = rf
                        break
                except Exception:
                    pass

        if sign_roi is None:
            if not force_above_sign:
                return None
            sign_roi = (930, 360, 25, 78)

        sx, sy, sw, _sh = sign_roi
        scx = sx + sw // 2
        click_xy: Optional[tuple[int, int]] = None

        img = getattr(getattr(runner, "device", None), "image", None)
        if (
            img is not None
            and getattr(img, "shape", None) == (720, 1280, 3)
            and str(getattr(img, "dtype", "")) == "uint8"
        ):
            try:
                import cv2
                import numpy as np

                x0 = max(0, scx - 75)
                x1 = min(1280, scx + 85)
                y0 = max(0, sy - 195)
                y1 = min(720, sy - 50)
                roi_rgb = img[y0:y1, x0:x1]
                if roi_rgb.size > 0:
                    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
                    gold = (
                        (hsv[:, :, 0] >= 10)
                        & (hsv[:, :, 0] <= 36)
                        & (hsv[:, :, 1] >= 55)
                        & (hsv[:, :, 2] >= 90)
                    ).astype(np.uint8)
                    dark = (hsv[:, :, 2] < 70).astype(np.uint8)
                    yy, xx = np.ogrid[-42:43, -42:43]
                    dist2 = xx * xx + yy * yy
                    ring_mask = ((dist2 >= 32 * 32) & (dist2 <= 42 * 42)).astype(np.float32)
                    ring_mask /= float(ring_mask.sum())
                    inner_mask = (dist2 <= 30 * 30).astype(np.float32)
                    inner_mask /= float(inner_mask.sum())
                    gold_ring = cv2.filter2D(gold.astype(np.float32), -1, ring_mask, borderType=cv2.BORDER_CONSTANT)
                    dark_inner = cv2.filter2D(dark.astype(np.float32), -1, inner_mask, borderType=cv2.BORDER_CONSTANT)
                    score = gold_ring * (0.4 + 0.6 * np.minimum(1.0, dark_inner / 0.20))

                    cx0 = max(0, (scx - 25) - x0)
                    cx1 = min(score.shape[1], (scx + 35) - x0)
                    cy0 = max(0, (sy - 145) - y0)
                    cy1 = min(score.shape[0], (sy - 85) - y0)
                    if cx1 > cx0 and cy1 > cy0:
                        sub = score[cy0:cy1, cx0:cx1]
                        _min_v, _max_v, _min_l, loc = cv2.minMaxLoc(sub)
                        cx = cx0 + int(loc[0])
                        cy = cy0 + int(loc[1])
                        gr = float(gold_ring[cy, cx])
                        di = float(dark_inner[cy, cx])
                        h_r, w_r = gold.shape
                        quad_hits = 0
                        for qx in (-1, 1):
                            for qy in (-1, 1):
                                cnt = 0
                                tot = 0
                                for dx in range(-42, 43, 2):
                                    for dy in range(-42, 43, 2):
                                        if dx * qx > 0 and dy * qy > 0 and 32 * 32 <= dx * dx + dy * dy <= 42 * 42:
                                            px = cx + dx
                                            py = cy + dy
                                            if 0 <= px < w_r and 0 <= py < h_r:
                                                tot += 1
                                                cnt += int(gold[py, px])
                                if tot > 0 and cnt / tot >= 0.18:
                                    quad_hits += 1
                        if gr >= 0.30 and di >= 0.08 and quad_hits >= 3:
                            click_xy = (x0 + cx, y0 + cy)
            except Exception:
                click_xy = None

        if click_xy is None and force_above_sign:
            click_xy = (min(1260, max(20, scx + 6)), max(80, sy - 115))

        if click_xy is None:
            return None

        bx, by = click_xy
        roi = (max(0, bx - 16), max(0, by - 16), 32, 32)
        try:
            from module.atom.click import RuleClick
            return RuleClick(roi_front=roi, roi_back=roi, name="KEKKAI_CARD_HARVEST_BUBBLE")
        except Exception:
            import types
            return types.SimpleNamespace(name="KEKKAI_CARD_HARVEST_BUBBLE", roi_front=roi, roi_back=roi)

    def _kekkai_appear_rule(self, name: str, *, threshold: Optional[float] = None):
        """检查规则是否命中当前帧，并返回对应 RuleImage（保持 roi_front 刷新为实测坐标）。"""
        if self.live is None:
            return None
        runner = getattr(self.live, "runner", None)
        if runner is None or not hasattr(runner, "appear"):
            return None
        rule = self.live._resolve_rule(name) if hasattr(self.live, "_resolve_rule") else getattr(runner, name, None)
        if rule is None:
            return None
        try:
            if threshold is not None:
                try:
                    ok = bool(runner.appear(rule, threshold=threshold))
                except TypeError:
                    ok = bool(runner.appear(rule))
            else:
                ok = bool(runner.appear(rule))
            return rule if ok else None
        except Exception:
            return None

    def _kekkai_box_ap_rule(self):
        """检测结界体力食盒（饭盒），兼容「满」角标轻微遮挡导致的阈值微降。"""
        rule = self._kekkai_appear_rule("I_BOX_AP")
        if rule is not None:
            return rule
        # 仅在 OAS 紧凑食盒 ROI 内放宽到 0.63，避免漏掉「满」态饭盒
        return self._kekkai_appear_rule("I_BOX_AP", threshold=0.63)

    def _kekkai_collect_realm_rewards(self, *, only_utilize_exp: bool = False) -> dict:
        """在自家寮结界主界面（page_guild_realm）统一领取：
        1) 寄养经验气泡（I_UTILIZE_EXP）
        2) 结界卡经验/宝箱（I_CARD_EXP / I_A_HARVEST_*）
        3) 体力食盒/饭盒（I_BOX_AP -> I_AP_EXTRACT -> 关奖励 -> 关弹窗）
        4) 经验酒壶（I_BOX_EXP_MAX / I_BOX_EXP -> O_BOX_EXP -> I_EXP_EXTRACT -> 溢出确认 -> 关弹窗）
        结界挂卡（KekkaiActivation）与结界蹭卡（KekkaiUtilize）共用此闭环。
        """
        summary = {
            "utilize_exp": False,
            "card_exp": False,
            "ap_box": False,
            "ap_box_extracted": False,
            "exp_jug": False,
            "exp_jug_status": "absent",
        }
        if self.task not in ("KekkaiActivation", "KekkaiUtilize"):
            return summary
        if self.live is None or self._kekkai_stop_requested():
            return summary
        if self._ku_is_in_friend_realm_safe():
            return summary
        runner = getattr(self.live, "runner", None)
        if runner is None or not hasattr(runner, "click"):
            return summary

        stats = getattr(self.live, "stats", None)
        use_sleep = getattr(getattr(getattr(runner, "device", None), "image", None), "shape", None) == (720, 1280, 3)

        def _sleep(sec: float) -> None:
            if use_sleep and sec > 0:
                time.sleep(sec)

        def _refresh_frame() -> None:
            if hasattr(runner, "screenshot"):
                try:
                    runner.screenshot()
                except Exception:
                    pass

        def _click_rule(rule) -> bool:
            if rule is None:
                return False
            self._clear_device_click_history()
            try:
                runner.click(rule)
                return True
            except Exception:
                return False

        def _dismiss_reward_overlay(max_tries: int = 4) -> bool:
            dismissed = False
            for _ in range(max_tries):
                if self._kekkai_stop_requested():
                    break
                if not self._rule_appears("I_UI_REWARD", "I_UI_REWARD_NEW", "I_REWARD"):
                    break
                dismissed = True
                dismiss_rule = getattr(runner, "KU_AP_REWARD_DISMISS", None)
                if dismiss_rule is None:
                    try:
                        from module.atom.click import RuleClick
                        dismiss_rule = RuleClick(
                            roi_front=(100, 300, 50, 100),
                            roi_back=(100, 300, 50, 100),
                            name="KU_AP_REWARD_DISMISS",
                        )
                        setattr(runner, "KU_AP_REWARD_DISMISS", dismiss_rule)
                    except Exception:
                        dismiss_rule = getattr(runner, "C_UI_REWARD", None)
                if dismiss_rule is not None:
                    _click_rule(dismiss_rule)
                else:
                    hit = self._kekkai_appear_rule("I_UI_REWARD") or self._kekkai_appear_rule("I_UI_REWARD_NEW")
                    _click_rule(hit)
                _sleep(0.45)
                _refresh_frame()
            return dismissed

        def _close_realm_modal(marker_name: str, max_tries: int = 4) -> None:
            for _ in range(max_tries):
                if self._kekkai_stop_requested():
                    break
                _dismiss_reward_overlay(max_tries=2)
                if not self._rule_appears(marker_name):
                    break
                close_rule = (
                    self._kekkai_appear_rule("I_UI_BACK_RED")
                    or self._kekkai_appear_rule("I_RED_CLOSE")
                    or self._kekkai_appear_rule("I_CLOSE_RED")
                )
                if close_rule is None:
                    break
                _click_rule(close_rule)
                _sleep(0.45)
                _refresh_frame()

        # 读取配置开关（默认全部开启，与用户「经验和饭盒都要领」一致）
        box_ap_enable = True
        box_exp_enable = True
        box_exp_waste = True
        try:
            u_cfg = getattr(getattr(getattr(runner, "config", None), "kekkai_utilize", None), "utilize_config", None)
            if u_cfg is not None:
                box_ap_enable = bool(getattr(u_cfg, "box_ap_enable", True))
                box_exp_enable = bool(getattr(u_cfg, "box_exp_enable", True))
                box_exp_waste = bool(getattr(u_cfg, "box_exp_waste", True))
        except Exception:
            pass

        # 1) 寄养经验气泡（式神育成上方 EXP）
        if not self._kekkai_utilize_exp_done and not self._kekkai_stop_requested():
            rule_uexp = self._kekkai_appear_rule("I_UTILIZE_EXP")
            if rule_uexp is not None:
                if _click_rule(rule_uexp):
                    _sleep(0.6)
                    _refresh_frame()
                    _dismiss_reward_overlay()
                    summary["utilize_exp"] = True
                    self._kekkai_utilize_exp_done = True
                    if isinstance(stats, dict):
                        stats["kekkai_harvest_utilize_exp"] = True
                    self._emit(type="kekkai", event="realm_harvest", item="utilize_exp", ok=True)

        if only_utilize_exp:
            return summary

        # 2) 结界卡经验/宝箱/到期收获气泡（结界卡上方：兼容 6 星太阴与现版皮肤 EXP 气泡，以及 00:00:00 回结界强收）
        force_expired_harvest = bool(getattr(self, "_ka_need_expired_harvest", False))
        if (not self._kekkai_card_exp_done or force_expired_harvest) and not self._kekkai_stop_requested():
            card_harvest_names = (
                "I_CARD_EXP",
                "I_A_HARVEST_EXP",
                "I_A_HARVEST_FISH4",
                "I_A_HARVEST_KAIKO_6",
                "I_A_HARVEST_KAIKO_4",
                "I_A_HARVEST_KAIKO_3",
                "I_A_HARVEST_FISH_6",
                "I_A_HARVEST_FISH_3",
                "I_A_HARVEST_MOON_3",
            )
            harvest_rule = None
            harvest_asset = None
            for cname in card_harvest_names:
                rule_cexp = self._kekkai_appear_rule(cname)
                if rule_cexp is not None:
                    harvest_rule = rule_cexp
                    harvest_asset = cname
                    break
            if harvest_rule is None:
                exp_bubble = self._kekkai_find_card_exp_bubble_click()
                if exp_bubble is not None:
                    harvest_rule = exp_bubble
                    harvest_asset = str(getattr(exp_bubble, "name", "KEKKAI_CARD_EXP_TPL"))
            if harvest_rule is None:
                bubble_rule = self._kekkai_find_card_harvest_bubble_click(force_above_sign=force_expired_harvest)
                if bubble_rule is not None:
                    harvest_rule = bubble_rule
                    harvest_asset = (
                        "KEKKAI_CARD_EXPIRED_BUBBLE_FALLBACK"
                        if force_expired_harvest
                        else "KEKKAI_CARD_HARVEST_BUBBLE"
                    )
            if harvest_rule is not None:
                if _click_rule(harvest_rule):
                    _sleep(1.6)
                    _refresh_frame()
                    _dismiss_reward_overlay()
                    summary["card_exp"] = True
                    self._kekkai_card_exp_done = True
                    self._ka_need_expired_harvest = False
                    if isinstance(stats, dict):
                        stats["kekkai_harvest_card_exp"] = True
                        stats["ka_harvested"] = int(stats.get("ka_harvested") or 0) + 1
                    self._emit(type="kekkai", event="realm_harvest", item="card_exp", asset=harvest_asset, ok=True)
            elif force_expired_harvest:
                self._ka_need_expired_harvest = False

        # 3) 体力食盒（饭盒）
        if box_ap_enable and not self._kekkai_ap_box_done and not self._kekkai_stop_requested():
            rule_ap = self._kekkai_box_ap_rule()
            if rule_ap is not None:
                summary["ap_box"] = True
                extracted = False
                if _click_rule(rule_ap):
                    for _ in range(5):
                        _sleep(0.4)
                        _refresh_frame()
                        if self._rule_appears("I_AP_EXTRACT"):
                            break
                    if self._rule_appears("I_AP_EXTRACT"):
                        for attempt in range(2):
                            if self._kekkai_stop_requested():
                                break
                            ext_rule = self._kekkai_appear_rule("I_AP_EXTRACT")
                            if ext_rule is not None:
                                _click_rule(ext_rule)
                            for _ in range(4):
                                _sleep(0.4)
                                _refresh_frame()
                                if self._rule_appears("I_UI_REWARD", "I_UI_REWARD_NEW", "I_REWARD"):
                                    _dismiss_reward_overlay()
                                    extracted = True
                                    break
                                if not self._rule_appears("I_AP_EXTRACT"):
                                    extracted = True
                                    break
                            if extracted:
                                break
                        _close_realm_modal("I_AP_EXTRACT")
                self._kekkai_ap_box_done = True
                summary["ap_box_extracted"] = extracted
                if isinstance(stats, dict):
                    stats["kekkai_harvest_ap_box"] = True
                    stats["kekkai_ap_box_extracted"] = bool(extracted)
                self._emit(type="kekkai", event="realm_harvest", item="ap_box", extracted=bool(extracted))

        # 4) 经验酒壶（含「满」态）
        if box_exp_enable and not self._kekkai_exp_jug_done and not self._kekkai_stop_requested():
            rule_exp = self._kekkai_appear_rule("I_BOX_EXP_MAX") or self._kekkai_appear_rule("I_BOX_EXP")
            if rule_exp is not None:
                summary["exp_jug"] = True
                exp_status = "opened_only"
                if _click_rule(rule_exp):
                    for _ in range(5):
                        _sleep(0.4)
                        _refresh_frame()
                        if self._rule_appears("I_EXP_EXTRACT"):
                            break
                    if self._rule_appears("I_EXP_EXTRACT"):
                        daily_max = False
                        o_box = getattr(runner, "O_BOX_EXP", None)
                        img = getattr(getattr(runner, "device", None), "image", None)
                        if o_box is not None and img is not None:
                            try:
                                cur, _, total = o_box.ocr(img)
                                if int(total or 0) > 0 and int(cur or 0) >= int(total or 0):
                                    daily_max = True
                                    exp_status = "daily_max"
                            except Exception:
                                pass
                        if not daily_max:
                            def _exp_jug_confirm_popup_visible() -> tuple[bool, bool]:
                                """Return (visible, template_matched) for the full-level exp confirm modal."""
                                if self._rule_appears("I_UI_CONFIRM") and self._rule_appears("I_UI_CANCEL"):
                                    return True, True
                                cur_img = getattr(getattr(runner, "device", None), "image", None)
                                if not use_sleep or cur_img is None:
                                    return False, False
                                try:
                                    prompt_ocr = getattr(runner, "_exp_jug_prompt_ocr", None)
                                    if prompt_ocr is None:
                                        from module.atom.ocr import RuleOcr
                                        prompt_ocr = RuleOcr(
                                            roi=(410, 270, 460, 120),
                                            area=(410, 270, 460, 120),
                                            mode="Single",
                                            method="Default",
                                            keyword="",
                                            name="exp_jug_confirm_prompt",
                                        )
                                        setattr(runner, "_exp_jug_prompt_ocr", prompt_ocr)
                                    ptxt = str(prompt_ocr.ocr(cur_img) or "")
                                    if any(k in ptxt for k in ("满级", "是否提取", "确认是否")):
                                        return True, False
                                except Exception:
                                    pass
                                return False, False

                            def _click_exp_jug_confirm_choice(template_matched: bool) -> None:
                                btn_name = "I_UI_CONFIRM" if box_exp_waste else "I_UI_CANCEL"
                                btn_rule = self._kekkai_appear_rule(btn_name) if template_matched else None
                                if btn_rule is None:
                                    try:
                                        from module.atom.click import RuleClick
                                        roi = (700, 420, 100, 36) if box_exp_waste else (475, 420, 100, 36)
                                        btn_rule = RuleClick(roi_front=roi, roi_back=roi, name=f"EXP_JUG_{btn_name}")
                                    except Exception:
                                        btn_rule = getattr(runner, btn_name, None)
                                _click_rule(btn_rule)

                            for _ in range(2):
                                if self._kekkai_stop_requested():
                                    break
                                ext_rule = self._kekkai_appear_rule("I_EXP_EXTRACT")
                                if ext_rule is None:
                                    break
                                _click_rule(ext_rule)
                                _sleep(0.65)
                                _refresh_frame()
                                popup_vis, tpl_ok = _exp_jug_confirm_popup_visible()
                                if not popup_vis and use_sleep and not self._rule_appears("I_EXP_EXTRACT"):
                                    _sleep(0.45)
                                    _refresh_frame()
                                    popup_vis, tpl_ok = _exp_jug_confirm_popup_visible()
                                if popup_vis:
                                    _click_exp_jug_confirm_choice(tpl_ok)
                                    _sleep(0.6)
                                    _refresh_frame()
                                    _dismiss_reward_overlay(max_tries=2)
                                    exp_status = "extracted" if box_exp_waste else "cancelled_waste"
                                    break
                                if _dismiss_reward_overlay(max_tries=2) or not self._rule_appears("I_EXP_EXTRACT"):
                                    exp_status = "extracted"
                                    break
                                exp_status = "extracted"
                        _close_realm_modal("I_EXP_EXTRACT")
                        if use_sleep and self._rule_appears("I_UI_BACK_RED") and not self._rule_appears("I_BOX_EXP_MAX"):
                            close_r = self._kekkai_appear_rule("I_UI_BACK_RED")
                            if close_r is not None:
                                _click_rule(close_r)
                                _sleep(0.45)
                                _refresh_frame()
                self._kekkai_exp_jug_done = True
                summary["exp_jug_status"] = exp_status
                if isinstance(stats, dict):
                    stats["kekkai_harvest_exp_jug"] = True
                    stats["kekkai_exp_jug_status"] = exp_status
                self._emit(type="kekkai", event="realm_harvest", item="exp_jug", status=exp_status)

        self._kekkai_realm_harvest_done = True
        return summary

    def _ku_select_best_card_max_yield(self, orig_fn) -> bool:
        """结界蹭卡收益最大化选卡器：
        - 全量扫描「同区好友」+「跨区好友」四星及以上太鼓/斗鱼；
        - 点击卡片并用 O_CARD_NUM 实测具体勾玉/体力收益，按 1 勾玉 = 1.8 体力统一折算（或遵循配置策略）；
        - 采用精确分支定界剪枝（跳过理论上限不超过当前最优值的低星档位），命中理论全局最高值立即停扫直入；
        - 扫描完毕后回定位并锁定全局最高收益结界卡，供下一步进入好友结界寄养。
        """
        if self.live is None or self._kekkai_stop_requested():
            return False
        runner = getattr(self.live, "runner", None)
        dev = getattr(runner, "device", None) if runner is not None else None
        has_oas_scan = (
            runner is not None
            and getattr(dev, "image", None) is not None
            and hasattr(runner, "order_targets")
            and hasattr(runner, "C_SELECT_CARD")
            and callable(getattr(runner, "check_card_num", None))
        )
        if not has_oas_scan:
            return bool(orig_fn()) if callable(orig_fn) else False

        # 解析配置规则（忽略 lazy_mode：用户明确要求按收益最大化蹭卡）
        rule = "default"
        preferred_group = "same_server"
        min_taiko = 0
        min_fish = 0
        try:
            u_cfg = getattr(getattr(getattr(runner, "config", None), "kekkai_utilize", None), "utilize_config", None)
            if u_cfg is not None:
                raw_rule = getattr(u_cfg, "utilize_rule", "default")
                rule = str(getattr(raw_rule, "value", raw_rule) or "default").strip().lower()
                raw_grp = getattr(u_cfg, "select_friend_list", "same_server")
                preferred_group = str(getattr(raw_grp, "value", raw_grp) or "same_server").strip().lower()
                min_taiko = int(getattr(u_cfg, "min_taiko_value", 0) or 0)
                min_fish = int(getattr(u_cfg, "min_fish_value", 0) or 0)
        except Exception:
            pass
        if preferred_group not in ("same_server", "different_server"):
            preferred_group = "same_server"
        other_group = "different_server" if preferred_group == "same_server" else "same_server"

        # 构造扫描目标（同时覆盖 6/5/4 星斗鱼和太鼓，保证跨类型可比较与回退）
        scan_grid = getattr(runner, "order_targets", None)
        try:
            from module.atom.image_grid import ImageGrid
            full_targets = [
                getattr(runner, nm, None)
                for nm in (
                    "I_U_FISH_6", "I_U_TAIKO_6",
                    "I_U_FISH_5", "I_U_TAIKO_5",
                    "I_U_FISH_4", "I_U_TAIKO_4",
                )
            ]
            if all(t is not None for t in full_targets):
                scan_grid = ImageGrid(full_targets)
        except Exception:
            pass

        def _resolve_tier_info(target) -> Optional[tuple[str, int, int]]:
            try:
                from tasks.KekkaiUtilize.utils import target_to_card_class
                cc = target_to_card_class(target)
                ti = getattr(runner, "CARD_TIER_INFO", {}).get(cc)
                if ti:
                    return ti
                key = str(getattr(cc, "value", cc) or "").lower()
                if key in KEKKAI_CARD_TIER_CEILINGS:
                    return KEKKAI_CARD_TIER_CEILINGS[key]
            except Exception:
                pass
            nm = str(getattr(target, "name", target) or "").lower()
            for key, info in KEKKAI_CARD_TIER_CEILINGS.items():
                star = key[-1]
                kind = key[:-1]
                if kind in nm and star in nm:
                    return info
            return None

        def _dedup(raw_cards):
            fn = getattr(runner, "_deduplicate_card_matches", None)
            if callable(fn):
                try:
                    return fn(raw_cards)
                except Exception:
                    pass
            return [(*item, ()) for item in (raw_cards or [])]

        def _in_utilize_popup() -> bool:
            return any(
                self._kekkai_appear_rule(nm) is not None
                for nm in ("I_UTILIZE_FRIEND_GROUP", "I_UTILIZE_ZONES_GROUP", "I_U_ENTER_REALM")
            )

        def _switch_group(group_name: str, *, reset_to_top: bool) -> bool:
            self._clear_device_click_history()
            if not _in_utilize_popup():
                return False
            btn_name = "I_UTILIZE_FRIEND_GROUP" if group_name == "same_server" else "I_UTILIZE_ZONES_GROUP"
            friend_arg = group_name
            try:
                from tasks.KekkaiUtilize.config import SelectFriendList
                friend_arg = (
                    SelectFriendList.SAME_SERVER
                    if group_name == "same_server"
                    else SelectFriendList.DIFFERENT_SERVER
                )
            except Exception:
                pass
            if reset_to_top and callable(getattr(runner, "_reset_utilize_friend_list", None)):
                try:
                    runner._reset_utilize_friend_list(friend_arg)
                    if self._kekkai_appear_rule(btn_name) is not None:
                        return True
                except Exception:
                    pass
                self._clear_device_click_history()
                if not _in_utilize_popup():
                    return False
                if self._kekkai_appear_rule(btn_name) is not None:
                    return True
            if callable(getattr(runner, "switch_friend_list", None)):
                try:
                    res = runner.switch_friend_list(friend_arg)
                    if res is not False and _in_utilize_popup():
                        return True
                except Exception:
                    pass
                self._clear_device_click_history()
                if not _in_utilize_popup():
                    return False
            btn = self._kekkai_appear_rule(btn_name)
            if btn is not None:
                try:
                    runner.click(btn)
                    time.sleep(0.5)
                    return True
                except Exception:
                    pass
            return _in_utilize_popup()

        def _swipe_list() -> None:
            self._clear_device_click_history()
            if callable(getattr(runner, "perform_swipe_action", None)):
                try:
                    runner.perform_swipe_action()
                    return
                except Exception:
                    pass
            if hasattr(dev, "swipe_adb"):
                try:
                    dev.swipe_adb((420, 535), (420, 120), duration=1.5)
                    time.sleep(1.2)
                except Exception:
                    pass

        use_sleep = getattr(getattr(dev, "image", None), "shape", None) == (720, 1280, 3)

        def _sleep(sec: float) -> None:
            if use_sleep and sec > 0:
                time.sleep(sec)

        def _read_selected_card_yield() -> tuple[str, int]:
            for retry in range(2):
                try:
                    ctype, cval = runner.check_card_num()
                    if ctype in ("太鼓", "斗鱼") and int(cval or 0) > 0:
                        return str(ctype), int(cval)
                except Exception:
                    pass
                if retry == 0:
                    _sleep(0.55)
            return "unknown", 0

        def _click_card_area(area) -> None:
            self._clear_device_click_history()
            runner.C_SELECT_CARD.roi_front = area
            if hasattr(runner.C_SELECT_CARD, "roi_back"):
                runner.C_SELECT_CARD.roi_back = area
            runner.click(runner.C_SELECT_CARD)
            _sleep(0.85)

        def _list_has_empty() -> bool:
            return self._kekkai_appear_rule("I_U_EMPTY_CARD") is not None

        best: Optional[dict] = None
        best_selected_now = False
        global_max_hit = False
        scanned_cards = 0
        scanned_groups: list[str] = []
        deadline = time.monotonic() + 70.0
        max_swipes_per_group = 12

        for g_idx, group in enumerate((preferred_group, other_group)):
            if self._kekkai_stop_requested() or time.monotonic() >= deadline or global_max_hit:
                break
            # 首次进入默认停在同区顶部；重试或切换分组时必须显式切换并复位到顶部完整扫描
            if g_idx == 0:
                if (
                    self._ku_failed_choices
                    or group != "same_server"
                    or self._kekkai_appear_rule("I_UTILIZE_FRIEND_GROUP") is None
                ):
                    if not _switch_group(group, reset_to_top=bool(self._ku_failed_choices)):
                        break
            else:
                if not _switch_group(group, reset_to_top=True):
                    break
            scanned_groups.append(group)
            miss_count = 0

            for swipe_idx in range(max_swipes_per_group + 1):
                if self._kekkai_stop_requested() or time.monotonic() >= deadline or global_max_hit:
                    break
                try:
                    runner.screenshot()
                except Exception:
                    break
                cur_img = getattr(dev, "image", None)
                if cur_img is None or not _in_utilize_popup():
                    break
                try:
                    raw_cards = scan_grid.find_everyone(cur_img, frame_id=getattr(dev, "image_frame_id", None))
                except TypeError:
                    raw_cards = scan_grid.find_everyone(cur_img)
                except Exception:
                    raw_cards = []
                cards = _dedup(raw_cards)

                if not cards:
                    miss_count += 1
                    if miss_count >= 2 or _list_has_empty():
                        break
                    _swipe_list()
                    best_selected_now = False
                    continue

                miss_count = 0
                for card_row in cards:
                    if self._kekkai_stop_requested() or time.monotonic() >= deadline or global_max_hit:
                        break
                    target, _tpl_score, area = card_row[0], card_row[1], card_row[2]
                    tier_info = _resolve_tier_info(target)
                    # 分支定界剪枝：该档位理论最高分 <= 当前已确认最优分 -> 无需点击浪费时间
                    if tier_info is not None and best is not None:
                        t_type, _t_star, t_max = tier_info
                        ceil_score = kekkai_card_reward_score(t_type, t_max, rule)
                        if ceil_score <= best["score"]:
                            continue

                    _click_card_area(area)
                    best_selected_now = False
                    card_type, card_value = _read_selected_card_yield()
                    if card_type not in ("太鼓", "斗鱼") or card_value <= 0:
                        continue
                    scanned_cards += 1
                    if (group, card_type, card_value) in self._ku_failed_choices:
                        continue
                    if card_type == "太鼓" and min_taiko > 0 and card_value < min_taiko:
                        continue
                    if card_type == "斗鱼" and min_fish > 0 and card_value < min_fish:
                        continue

                    cand_score = kekkai_card_reward_score(card_type, card_value, rule)
                    if best is None or cand_score > best["score"]:
                        best = {
                            "group": group,
                            "card_type": card_type,
                            "card_value": card_value,
                            "score": cand_score,
                            "star": tier_info[1] if tier_info else 0,
                        }
                        best_selected_now = True
                        self._emit(
                            type="kekkai",
                            event="utilize_best_updated",
                            group=group,
                            card_type=card_type,
                            card_value=card_value,
                            score=round(cand_score[1], 2),
                            scanned_cards=scanned_cards,
                        )
                    if best_selected_now and kekkai_is_global_max_reward(card_type, card_value, rule):
                        global_max_hit = True
                        break

                if global_max_hit or _list_has_empty():
                    break
                _swipe_list()
                best_selected_now = False

        if best is None:
            # 若蹭卡列表弹窗已关闭（例如异常退出到式神育成/结界），切勿盲点行区域并伪造选中状态
            if not _in_utilize_popup():
                return False
            # 同区+跨区均无四星及以上太鼓/斗鱼，回退原逻辑选择可见最高星卡（如三星/太阴）
            return bool(orig_fn()) if callable(orig_fn) else False

        # 若当前画面已正好选中最优卡，直接进入；否则回到对应分组顶部精准重定位该最高收益卡
        located = bool(best_selected_now and self._rule_appears("I_U_ENTER_REALM"))
        if not located:
            if not _switch_group(best["group"], reset_to_top=True):
                return False
            reloc_miss = 0
            fallback_selected = False
            for _ in range(max_swipes_per_group + 1):
                if self._kekkai_stop_requested() or time.monotonic() >= deadline + 30.0:
                    break
                try:
                    runner.screenshot()
                except Exception:
                    break
                cur_img = getattr(dev, "image", None)
                if cur_img is None or not _in_utilize_popup():
                    break
                try:
                    raw_cards = scan_grid.find_everyone(cur_img, frame_id=getattr(dev, "image_frame_id", None))
                except TypeError:
                    raw_cards = scan_grid.find_everyone(cur_img)
                except Exception:
                    raw_cards = []
                cards = _dedup(raw_cards)
                if not cards:
                    reloc_miss += 1
                    if reloc_miss >= 2 or _list_has_empty():
                        break
                    _swipe_list()
                    continue
                reloc_miss = 0
                for card_row in cards:
                    if self._kekkai_stop_requested():
                        break
                    target, _tpl_score, area = card_row[0], card_row[1], card_row[2]
                    tier_info = _resolve_tier_info(target)
                    if tier_info is not None:
                        t_type, _t_star, t_max = tier_info
                        if t_type != best["card_type"] or t_max < best["card_value"]:
                            continue
                    _click_card_area(area)
                    ctype, cval = _read_selected_card_yield()
                    if ctype == best["card_type"] and cval >= best["card_value"]:
                        if (best["group"], ctype, cval) not in self._ku_failed_choices:
                            best["card_value"] = cval
                            located = True
                            break
                    elif ctype in ("太鼓", "斗鱼") and cval > 0:
                        fallback_selected = True
                if located or _list_has_empty():
                    break
                _swipe_list()
            if not located and not fallback_selected:
                if not _in_utilize_popup():
                    return False
                return bool(orig_fn()) if callable(orig_fn) else False

        self._ku_best_choice = dict(best)
        self.live._ku_card_selected = True
        stats = getattr(self.live, "stats", None)
        if isinstance(stats, dict):
            stats["ku_card_selected"] = 1
            stats["ku_hard_select"] = f"optimal:{best['card_type']}@{best['card_value']}:{best['group']}"
            stats["ku_best_card_type"] = best["card_type"]
            stats["ku_best_card_value"] = best["card_value"]
            stats["ku_best_card_group"] = best["group"]
            stats["ku_best_card_score"] = round(best["score"][1], 2)
            stats["ku_scanned_cards"] = scanned_cards
            stats["ku_scanned_groups"] = scanned_groups
        self._emit(
            type="kekkai",
            event="optimal_card_selected",
            group=best["group"],
            card_type=best["card_type"],
            card_value=best["card_value"],
            score=round(best["score"][1], 2),
            scanned_cards=scanned_cards,
            scanned_groups=scanned_groups,
        )
        return True

    def _finalize_generic_courtyard_completion(
        self,
        page: Optional[str],
        trigger_reason: Optional[str] = None,
    ) -> Optional[str]:
        """双帧确认回到庭院（page_main）后记录庭院回执并放行任务结束。"""
        if not self._confirm_courtyard_dual_frame(page):
            return None
        reason = trigger_reason or self._cr.trigger_reason or "returned_courtyard"
        self._cr.pending = False
        self._cr.verified = True
        self._cr.completed_emitted = True
        now_ts = time.time()
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if isinstance(stats, dict):
            stats["courtyard_verified"] = True
            stats["courtyard_verified_at"] = now_ts
            stats["courtyard_return_trigger"] = reason
            stats["courtyard_return_steps"] = self._cr.steps
            # 结界挂卡：仅当本轮真实点击激活（_ka_activated_clicked）、完成公开寄养确认弹窗后
            # 在两帧新画面中实测看到 I_A_INVITE（_ka_invite_verified=True）且通过双帧庭院验收时，
            # 才签发显式 task_completed=True；未见到 I_A_INVITE 时绝不残留 ka_activated 假标记。
            if self.task == "KekkaiActivation":
                if (
                    getattr(self, "_ka_activated_clicked", False) is True
                    and getattr(self, "_ka_invite_verified", False) is True
                    and reason == "activated"
                ):
                    stats["ka_activated"] = True
                    stats["ka_invite_verified"] = True
                    stats["task_completed"] = True
                elif not getattr(self, "_ka_invite_verified", False):
                    stats.pop("ka_activated", None)
                if self._ka_card_res_seconds and not stats.get("recommended_next_run"):
                    self._record_kekkai_next_run(
                        task="KekkaiActivation",
                        remaining_seconds=self._ka_card_res_seconds,
                        source="card_remaining_time",
                        preserve_display=self._ka_card_res_text,
                    )
            if self.task == "KekkaiUtilize":
                if getattr(self, "_ku_placed_verified", False) is True or int(stats.get("ku_confirm_click") or 0) > 0:
                    stats["ku_placed_verified"] = True
                    if int(stats.get("ku_confirm_click") or 0) > 0:
                        stats["ku_new_foster"] = True
                if not stats.get("recommended_next_run"):
                    if stats.get("ku_new_foster") is True and not self._ku_res_seconds:
                        obs_sec = None
                    else:
                        obs_sec = (
                            self._ku_res_seconds
                            or parse_kekkai_duration_seconds(stats.get("ku_res_time"))
                            or parse_kekkai_duration_seconds(stats.get("ku_foster_timer"))
                        )
                    if obs_sec and obs_sec > 0:
                        self._record_kekkai_next_run(
                            task="KekkaiUtilize",
                            remaining_seconds=obs_sec,
                            source="foster_res_time",
                        )
                    elif reason == "hung" or stats.get("ku_placed_verified") is True:
                        self._record_kekkai_next_run(
                            task="KekkaiUtilize",
                            remaining_seconds=KEKKAI_UTILIZE_CYCLE_SECONDS,
                            source="foster_default_6h",
                        )
                    elif reason in ("utilize_failed", "no_cards", "enter_failed"):
                        # 坑位被他人抢先占用（进入好友结界未落地）时竞争窗口很短，5 分钟后重试；其余失败仍 10 分钟。
                        grabbed = int(stats.get("ku_enter_not_landed") or 0) > 0 or bool(self._ku_failed_choices)
                        self._record_kekkai_next_run(
                            task="KekkaiUtilize",
                            remaining_seconds=300 if grabbed else 600,
                            source="foster_retry_5m_slot_taken" if grabbed else "foster_retry_10m",
                        )
            # 空跑退避：委派无事可做 / 个人突破无券 / 寮突破无可攻击目标时，
            # 不再按固定短间隔反复空跑，而是写入较长的 recommended_next_run 供调度器采纳。
            if not stats.get("recommended_next_run"):
                bstats = dict(stats)
                bstats["ryou_battles_fought"] = int(getattr(self, "_rt_battles_fought", 0) or 0)
                bstats["battle_settlement_observed"] = bool(getattr(self, "_generic_battle_saw_settlement", False))
                backoff = idle_backoff_for(self.task, reason, bstats)
                if backoff is not None:
                    self._record_kekkai_next_run(
                        task=self.task,
                        remaining_seconds=backoff[0],
                        source=backoff[1],
                    )
            if self.task == "SoulsTidy":
                en_greed = self._oas_cfg_bool("simple_tidy", "enable_greed", default=True) is not False
                en_maneki = self._oas_cfg_bool("simple_tidy", "enable_maneki", default=True) is not False
                stats["st_greed_enabled"] = en_greed
                stats["st_maneki_enabled"] = en_maneki
                stats["st_greed_done"] = bool(self._st_greed_done)
                stats["st_greed_fed"] = bool(self._st_greed_fed)
                stats["st_bongna_done"] = bool(self._st_bongna_done)
                stats["st_donated_count"] = int(self._st_donated_count)
                stats["task_completed"] = bool(self._st_lifecycle_complete)
            if self.task == "WantedQuests":
                stats["wq_panel_verified"] = bool(self._wq_panel_verified_complete)
                stats["wq_traced"] = bool(self._wq_traced)
                stats["wq_battles_settled"] = int(self._wq_battles_settled)
                if self._wq_initial_unfinished is not None:
                    stats["wq_initial_unfinished"] = int(self._wq_initial_unfinished)
                if self._wq_skipped_names:
                    stats["wq_skipped_names"] = sorted(self._wq_skipped_names)
                if self._wq_unrevealed_mystery:
                    stats["wq_unrevealed_mystery_skipped"] = True
                stats["task_completed"] = bool(
                    self._wq_panel_verified_complete
                    and reason in ("wanted_quests_completed", "already_done")
                )
            if self.task == "WeeklyPurchase":
                stats["wp_enabled_sections"] = list(self._wp_enabled_sections)
                stats["wp_completed_sections"] = list(self._wp_completed_sections)
                stats["wp_failed_sections"] = list(self._wp_failed_sections)
                stats["wp_skipped_sections"] = list(self._wp_skipped_sections)
                stats["wp_enabled_count"] = len(self._wp_enabled_sections)
                stats["wp_completed_count"] = len(self._wp_completed_sections)
                stats["wp_failed_count"] = len(self._wp_failed_sections)
                stats["task_completed"] = bool(
                    self._wp_lifecycle_complete
                    and self._wp_all_succeeded
                    and not self._wp_failed_sections
                    and reason in ("weekly_purchase_completed", "nothing_to_do")
                )
            if self.task == "DailyTrifles":
                stats["dt_enabled_sections"] = list(self._dt_enabled_sections)
                stats["dt_completed_sections"] = list(self._dt_completed_sections)
                stats["dt_failed_sections"] = list(self._dt_failed_sections)
                stats["dt_skipped_sections"] = list(self._dt_skipped_sections)
                stats["dt_enabled_count"] = len(self._dt_enabled_sections)
                stats["dt_completed_count"] = len(self._dt_completed_sections)
                stats["dt_failed_count"] = len(self._dt_failed_sections)
                stats["task_completed"] = bool(
                    self._dt_lifecycle_complete
                    and self._dt_all_succeeded
                    and not self._dt_failed_sections
                    and reason in ("daily_trifles_completed", "nothing_to_do")
                )
            # 战斗任务严格验收：必须真实经历过战斗并观测到胜利/失败/结算弹窗（_generic_battle_saw_settlement）
            # 且以 battle_settled 双帧回到庭院后，才签发 task_completed=True；未见到战斗结算弹窗一律标为未完成！
            if self.task in self._BATTLE_TASKS:
                if self.task == "Secret":
                    stats["secret_layers_cleared"] = int(self._secret_layers_cleared)
                    stats["secret_max_layer"] = int(self._secret_target_max_layer())
                    if self._secret_current_layer is not None:
                        stats["secret_last_layer"] = int(self._secret_current_layer)
                if self.task == "RyouToppa":
                    stats["ryou_battles_fought"] = int(self._rt_battles_fought)
                    stats["ryou_battles_won"] = int(self._rt_battles_won)
                    stats["ryou_battles_settled"] = int(self._rt_battles_settled)
                if self.task == "RealmRaid":
                    stats["realm_raid_battles_fought"] = int(getattr(self, "_rr_battles_fought", 0) or 0)
                    stats["realm_raid_battles_won"] = int(getattr(self, "_rr_battles_won", 0) or 0)
                    stats["realm_raid_battles_settled"] = int(getattr(self, "_rr_battles_settled", 0) or 0)
                    stats["realm_raid_exit_four_exits"] = int(getattr(self, "_rr_exit_four_done_count", 0) or 0)
                if self.task == "HeroTest":
                    ht_lim_cnt, ht_lim_sec = self._ht_limits(
                        getattr(self.live, "runner", None) if self.live is not None else None
                    )
                    stats["hero_test_battles_fought"] = int(self._ht_battles_fought)
                    stats["hero_test_battles_won"] = int(self._ht_battles_won)
                    stats["hero_test_battles_settled"] = int(self._ht_battles_settled)
                    stats["hero_test_limit_count"] = int(ht_lim_cnt)
                    stats["hero_test_limit_seconds"] = int(round(ht_lim_sec))
                if self.task == "GoryouRealm":
                    gr_lim_cnt, gr_lim_sec = self._gr_limits(
                        getattr(self.live, "runner", None) if self.live is not None else None
                    )
                    stats["goryou_battles_fought"] = int(self._gr_battles_fought)
                    stats["goryou_battles_won"] = int(self._gr_battles_won)
                    stats["goryou_battles_settled"] = int(self._gr_battles_settled)
                    stats["goryou_limit_count"] = int(gr_lim_cnt)
                    stats["goryou_limit_seconds"] = int(round(gr_lim_sec))
                if self.task == "VersionActivity":
                    stats["va_card_battles_settled"] = int(self._va_card_battles_settled)
                    stats["va_trial_battles_settled"] = int(self._va_trial_battles_settled)
                    stats["va_battles_settled"] = int(self._va_battles_settled)
                    stats["va_done_modes"] = sorted(self._va_done_modes)
                if self.task == "Exploration":
                    runner_exp = getattr(self.live, "runner", None) if self.live is not None else None
                    self._exp_ensure_buffs_closed(runner_exp)
                    exp_num, exp_lbl = self._exp_target_chapter(runner_exp)
                    exp_minions_target, exp_limit_sec = self._exp_limits(runner_exp)
                    stats["exp_battles_fought"] = int(self._exp_battles_fought)
                    stats["exp_battles_settled"] = int(self._exp_battles_settled)
                    stats["exp_minions_target"] = int(exp_minions_target)
                    stats["exp_limit_seconds"] = int(round(exp_limit_sec))
                    if exp_lbl:
                        stats["exp_chapter"] = exp_lbl
                    if exp_num is not None:
                        stats["exp_chapter_num"] = int(exp_num)
                    stats["exp_user_status"] = self._exp_user_status(runner_exp)
                    stats["exp_buffs_opened"] = list(self._exp_buffs_opened)
                    stats["exp_buffs_closed"] = bool(self._post_task_buffs_closed)
                    stats["exp_invited"] = bool(self._exp_invited_once)
                    if reason == "exploration_scrolls_threshold" or self._exp_scrolls_yield is not None:
                        yield_info = dict(self._exp_scrolls_yield or {})
                        cd_sec = int(yield_info.get("cd_seconds") or 1800)
                        cd_sec = max(60, min(86400, cd_sec))
                        if "current" in yield_info:
                            stats["exp_scrolls_current"] = int(yield_info["current"])
                        if "total" in yield_info:
                            stats["exp_scrolls_total"] = int(yield_info["total"])
                        if "threshold" in yield_info:
                            stats["exp_scrolls_threshold"] = int(yield_info["threshold"])
                        stats["trigger_task"] = str(yield_info.get("trigger_task") or "RealmRaid")
                        stats["trigger_task_reason"] = "exploration_scrolls_threshold"
                        stats["next_run_seconds"] = cd_sec
                        stats["next_run_source"] = "exploration_scrolls_yield"
                        try:
                            from datetime import datetime as _dt, timedelta as _td
                            stats["recommended_next_run"] = (
                                _dt.now().astimezone() + _td(seconds=cd_sec)
                            ).isoformat(timespec="seconds")
                        except Exception:
                            pass
                settled_any = bool(
                    self._generic_battle_saw_settlement
                    or (self.task == "Secret" and self._secret_layers_cleared > 0)
                    or (self.task == "RyouToppa" and self._rt_battles_settled > 0)
                    or (self.task == "RealmRaid" and int(getattr(self, "_rr_battles_settled", 0) or 0) > 0)
                    or (self.task == "HeroTest" and self._ht_battles_settled > 0)
                    or (self.task == "GoryouRealm" and self._gr_battles_settled > 0)
                    or (self.task == "Exploration" and self._exp_battles_settled > 0)
                    or (self.task == "VersionActivity" and self._va_battles_settled > 0)
                )
                stats["battle_entered"] = bool(self._generic_battle_entered or settled_any)
                stats["battle_settlement_observed"] = settled_any
                stats["battle_victory_or_defeat_seen"] = bool(getattr(self, "_battle_victory_or_defeat_seen", False))
                if getattr(self, "_last_battle_outcome", None):
                    stats["battle_outcome"] = self._last_battle_outcome
                if self.task == "DraftDuel":
                    battle_done_reasons = ("battle_settled", "series_ended", "series_6wins")
                elif self.task == "Secret":
                    battle_done_reasons = (
                        "secret_cleared",
                        "secret_target_reached",
                        "secret_already_cleared",
                        "secret_defeat",
                        "battle_settled",
                    )
                elif self.task == "RyouToppa":
                    battle_done_reasons = (
                        "battle_settled",
                        "ryou_tickets_exhausted",
                        "ryou_raid_completed",
                        "ryou_limit_reached",
                        "ryou_time_limit",
                        "ryou_no_attackable_targets",
                        "ryou_budget_done",
                    )
                elif self.task == "RealmRaid":
                    battle_done_reasons = (
                        "battle_settled",
                        "realm_raid_limit_reached",
                        "realm_raid_tickets_exhausted",
                        "realm_raid_time_limit",
                        "realm_raid_budget_done",
                        "realm_raid_no_target",
                        "realm_raid_defeat_exit",
                    )
                elif self.task == "HeroTest":
                    battle_done_reasons = (
                        "battle_settled",
                        "hero_test_limit_reached",
                        "hero_test_time_limit",
                        "hero_test_tickets_exhausted",
                        "hero_test_level_max",
                        "hero_test_budget_done",
                    )
                elif self.task == "GoryouRealm":
                    battle_done_reasons = (
                        "goryou_limit_reached",
                        "goryou_time_limit",
                        "goryou_tickets_exhausted",
                        "goryou_budget_done",
                    )
                elif self.task == "Exploration":
                    # 探索严禁把「突破券满让路 / 动作步数预算耗尽 / 单场 battle_settled / 中途异常退出」误判为已完成：
                    # 仅在真实打满配置的 minions_cnt（exploration_limit_reached）或真实达到用户配置的 limit_time（exploration_time_limit）时才标记完成。
                    exp_target_cnt = int(stats.get("exp_minions_target", 0) or 0)
                    exp_reached_target = (exp_target_cnt <= 0) or (self._exp_battles_settled >= exp_target_cnt)
                    exp_hit_time_cap = bool(getattr(self, "_exp_hit_configured_time_limit", True))
                    if reason == "exploration_limit_reached" and exp_reached_target:
                        battle_done_reasons = ("exploration_limit_reached",)
                    elif reason == "exploration_time_limit" and exp_hit_time_cap:
                        battle_done_reasons = ("exploration_time_limit",)
                    else:
                        battle_done_reasons = ()
                elif self.task == "VersionActivity":
                    battle_done_reasons = (
                        "battle_settled",
                        "version_activity_completed",
                        "version_activity_time_limit",
                        "version_activity_budget_done",
                    )
                else:
                    battle_done_reasons = ("battle_settled",)
                if (
                    (self.task == "Secret" and reason == "secret_already_cleared")
                    or (
                        self.task == "VersionActivity"
                        and reason in ("version_activity_no_attempts", "version_activity_nothing_enabled")
                    )
                    or (settled_any and reason in battle_done_reasons)
                ):
                    stats["battle_settlement_verified"] = bool(settled_any)
                    stats["task_completed"] = True
                else:
                    stats["battle_settlement_verified"] = False
                    stats["task_completed"] = False
        self._emit(
            type="courtyard_return_verified",
            task=self.task,
            page="page_main",
            trigger_reason=reason,
            return_steps=self._cr.steps,
            courtyard_verified=True,
        )
        return reason

    _DEDICATED_STOP_TASKS = frozenset({
        "Pets",
        "TalismanPass",
        "DailyTrifles",
        "WantedQuests",
        "SoulsTidy",
        "Delegation",
        "KekkaiUtilize",
        "KekkaiActivation",
        "CollectiveMissions",
        "WeeklyPurchase",
    })

    # 战斗类任务：正常执行都会经历开战与胜利/失败战斗结算弹窗；
    # 绝不允许「进界面看一眼就回庭院（target_checked_returned）」冒充完成，必须以真实结算弹窗作为完成证明。
    _BATTLE_TASKS = frozenset({
        "Orochi",
        "Sougenbi",
        "FallenSun",
        "EternitySea",
        "OtherWorldTwilight",
        "TrueOrochi",
        "EvoZone",
        "GoryouRealm",
        "BondlingFairyland",
        "Exploration",
        "AreaBoss",
        "Secret",
        "HeroTest",
        "RealmRaid",
        "RyouToppa",
        "Hunt",
        "DemonEncounter",
        "Tako",
        "ExperienceYoukai",
        "GoldYoukai",
        "Nian",
        "Duel",
        "DraftDuel",
        "Dokan",
        "AbyssShadows",
        "DemonRetreat",
        "VersionActivity",
    })

    # 由 _handle_task_oas_lifecycle 负责完整入场/等待/退出闭环的任务：
    # 绝不放任小模型直接点返回，也绝不因 generic target_checked_returned / no_actionable_target_left 过早草率退场。
    _LIFECYCLE_MANAGED_TASKS = _DEDICATED_STOP_TASKS | frozenset({
        "DraftDuel",
        "Duel",
        "Chess",
        "Tako",
        "ExperienceYoukai",
        "GoldYoukai",
        "Nian",
        "Secret",
        "TrueOrochi",
        "HeroTest",
        "GoryouRealm",
        "RyouToppa",
        "Exploration",
        "Hunt",
        "Dokan",
        "GuildBanquet",
        "WeeklyTrifles",
        "MysteryShop",
        "DemonRetreat",
        "MemoryScrolls",
        "VersionActivity",
    })

    def _get_target_pages(self) -> set[str]:
        if self._target_pages_cache is None:
            try:
                eps = list(extract_task_knowledge(self.task, self.oas_repo).get("entry_pages") or ())
            except Exception:
                eps = []
            non_main = [p for p in eps if p and p != "page_main"]
            specific = [p for p in non_main if p != "page_exploration"]
            self._target_pages_cache = set(specific or non_main)
        return self._target_pages_cache

    def _latch_generic_courtyard_return(self, page: Optional[str], stop_str: str, hook_name: str = "_queue_progress_stop") -> None:
        self._cr.pending = True
        self._cr.trigger_reason = stop_str
        self._cr.trigger_hook = hook_name
        self._cr.steps = 0
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if isinstance(stats, dict):
            stats["courtyard_verified"] = False
            stats["courtyard_return_trigger"] = stop_str
        self._emit(
            type="courtyard_return_started",
            task=self.task,
            page=page,
            hook=hook_name,
            trigger_reason=stop_str,
        )

    @staticmethod
    def _is_exit_only_label(label: str) -> bool:
        tgt = label.split(":", 1)[-1] if ":" in label else label
        if tgt in ("I_ST_SOULS_CLOSE", "I_MAIN_SCROLL_CLOSE", "I_WT_OPEN_FOLD_WINDOW"):
            return False
        return any(k in tgt for k in ("BACK", "GOTO_MAIN", "TO_MAIN", "CLOSE", "CANCEL"))

    def _intercept_progress_stop(self, hook_name: str, orig_fn, page: Optional[str]) -> Optional[str]:
        """拦截常规任务的内部早停钩子：未回到庭院前先驱返庭院，确认回到庭院后再放行停止。"""
        if hook_name == "_queue_progress_stop":
            nc_stop = self._consume_network_connecting_timeout_stop()
            if nc_stop is not None:
                return nc_stop
        if self._cr.completed_emitted:
            return None
        if self._cr.pending:
            if self._cr.trigger_hook and hook_name != self._cr.trigger_hook:
                return None
            if page == "page_main":
                done_reason = self._finalize_generic_courtyard_completion(page)
                if done_reason is not None:
                    return done_reason
            if self._cr.steps >= self._cr.max_steps:
                reason = self._cr.trigger_reason or "courtyard_return_budget"
                self._cr.pending = False
                stats = getattr(self.live, "stats", None) if self.live is not None else None
                if isinstance(stats, dict):
                    stats["courtyard_verified"] = False
                    stats["courtyard_return_incomplete"] = True
                    stats["courtyard_return_trigger"] = reason
                    stats["courtyard_return_steps"] = self._cr.steps
                    stats["task_completed"] = False
                self._emit(
                    type="courtyard_return_incomplete",
                    task=self.task,
                    page=page,
                    trigger_reason=reason,
                    return_steps=self._cr.steps,
                    courtyard_verified=False,
                )
                return reason
            return None

        # 通用战后结算完成 / 目标页已查验并回庭院的收尾放行（覆盖无内置早停钩子的常规任务）
        if hook_name == "_queue_progress_stop" and self.task != "AreaBoss":
            battle_pages = ("page_battle_prepare", "page_battle_team", "page_battle", "page_battle_result", "page_reward", None)
            if (
                self._generic_battle_saw_settlement
                and self.task not in ("DraftDuel", "Secret", "WantedQuests", "RyouToppa", "HeroTest", "Exploration", "RealmRaid", "VersionActivity", "GoryouRealm")
                and (
                    page not in battle_pages
                    or (self.task == "DemonEncounter" and page is None)
                )
                and not self._any_battle_or_settlement_visible()
            ):
                if page == "page_main":
                    done_reason = self._finalize_generic_courtyard_completion(page, "battle_settled")
                    if done_reason is not None:
                        return done_reason
                self._latch_generic_courtyard_return(page, "battle_settled", hook_name="_queue_progress_stop")
                return None
            if (
                self.task == "MemoryScrolls"
                and page == "page_main"
                and not self._rule_appears("I_MS_ENTER")
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "not_open")
                if done_reason is not None:
                    return done_reason
            if (
                self.task == "Hunt"
                and page == "page_main"
                and not self._is_hunt_open_window()
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "not_open")
                if done_reason is not None:
                    return done_reason
            if (
                self.task == "Duel"
                and page == "page_main"
                and not self._is_duel_open_window()
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "not_open")
                if done_reason is not None:
                    return done_reason
            if (
                self.task == "DraftDuel"
                and page == "page_main"
                and not self._is_draft_duel_open_window()
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "not_open")
                if done_reason is not None:
                    return done_reason
            if (
                self.task == "DemonEncounter"
                and page == "page_main"
                and not self._generic_battle_entered
                and not self._generic_battle_saw_settlement
                and not self._is_demon_encounter_open_window()
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "not_open")
                if done_reason is not None:
                    return done_reason
            if self.task == "FindJade" and page == "page_main":
                # OAS FindJade 依赖 SwitchAccount 切换小号刷勾玉协作；未配置小号或安全策略禁切号时直接庭院安全收尾
                done_reason = self._finalize_generic_courtyard_completion(page, "no_sub_accounts")
                if done_reason is not None:
                    return done_reason
            if (
                self.task not in self._LIFECYCLE_MANAGED_TASKS
                and self.task not in self._BATTLE_TASKS
                and self._visited_target_page
                and self._inner_non_main_steps >= 2
                and page == "page_main"
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "target_checked_returned")
                if done_reason is not None:
                    return done_reason
            has_real_device = (
                self.live is not None
                and getattr(getattr(self.live, "runner", None), "device", None) is not None
            )
            effective_budget_s = self._effective_time_budget_s()
            if (
                has_real_device
                and page == "page_main"
                and not self._any_battle_or_settlement_visible()
                and (time.monotonic() - self._started_monotonic) >= effective_budget_s
            ):
                done_reason = self._finalize_generic_courtyard_completion(page, "time_budget_courtyard_return")
                if done_reason is not None:
                    return done_reason

        raw_stop = orig_fn(page)
        if not raw_stop:
            return None
        stop_str = str(raw_stop)

        # 严格拦截冻结 trace/live.py 中的伪早停：
        # 1) KekkaiActivation: 点击 I_A_ACTIVATE_YELLOW 后会弹出「是否公开寄养」确认框，
        #    冻结代码点击即置 _ka_activated=True 导致未点确认框就早停伪报 activated；
        #    未实测看到 I_A_INVITE（_ka_invite_verified=True）前一律拒绝早停！
        if self.task == "KekkaiActivation" and hook_name == "_kekkai_progress_stop":
            if self._kekkai_should_yield_for_auto_fill(page):
                return None
            stats = getattr(self.live, "stats", None) if self.live is not None else None
            if stop_str == "activated" and not getattr(self, "_ka_invite_verified", False):
                if self._ka_activated_clicked and self._ka_card_truly_active(dual_frame=True):
                    self._ka_invite_verified = True
                    self._ka_read_card_remaining_time()
                else:
                    if isinstance(stats, dict):
                        stats.pop("ka_activated", None)
                    return None
            if stop_str == "already_activated":
                if not self._ka_card_truly_active(dual_frame=self._ka_activated_clicked):
                    return None
                if self._ka_activated_clicked:
                    self._ka_invite_verified = True
                    stop_str = "activated"
                self._ka_read_card_remaining_time()

        # 2) KekkaiUtilize: 只要 I_UTILIZE_ADD（空寄养位"+"）可见，或本轮已点过 "+"/进入好友结界但从未真正放上式神，
        #    绝不允许把好友结界中其他玩家的倒计时误判为 foster_timer_preexist / hung！
        if self.task == "KekkaiUtilize" and hook_name == "_kekkai_progress_stop" and stop_str == "hung":
            stats = getattr(self.live, "stats", None) if self.live is not None else None
            if self._kekkai_should_yield_for_auto_fill(page):
                if isinstance(stats, dict):
                    stats.pop("ku_hung", None)
                    stats.pop("ku_hung_via", None)
                    stats.pop("ku_foster_timer", None)
                return None
            saw_empty_slot = self._rule_appears("I_UTILIZE_ADD")
            confirmed_now = bool(
                getattr(self, "_ku_placed_verified", False)
                or int((stats or {}).get("ku_confirm_click") or 0) > 0
                or int(getattr(self.live, "_ku_confirm_click", 0) or 0) > 0
            )
            entered_without_confirm = bool(
                (
                    int((stats or {}).get("ku_enter_click") or 0) > 0
                    or int(getattr(self.live, "_ku_enter_click", 0) or 0) > 0
                )
                and not confirmed_now
            )
            placed_or_timer = bool(
                confirmed_now
                or bool((stats or {}).get("ku_res_time"))
            )
            preexist_after_add = (
                isinstance(stats, dict)
                and stats.get("ku_hung_via") == "foster_timer_preexist"
                and int(stats.get("ku_add_click") or 0) > 0
                and not placed_or_timer
            )
            if saw_empty_slot or entered_without_confirm or preexist_after_add:
                if isinstance(stats, dict):
                    stats.pop("ku_hung", None)
                    stats.pop("ku_hung_via", None)
                    stats.pop("ku_foster_timer", None)
                return None

        # 3) SoulsTidy: 冻结 trace/live.py 点击 I_ST_GREED 入口即置 _st_core+=1 并立即早停伪报 tidied，
        #    导致刚点开贪吃鬼弹窗就被返庭院关掉，既没喂食也没奉纳。在 SoulsTidy 确定性闭环完成全部已启用阶段前，
        #    一律拦截冻结 _souls_progress_stop 的伪早停！
        if self.task == "SoulsTidy" and hook_name == "_souls_progress_stop":
            if not getattr(self, "_st_lifecycle_complete", False):
                return None

        # 4) WantedQuests: 冻结 trace/live.py 的 _backrow_progress_stop 仅检查旧版 I_TRACE_ENABLE / I_TRACE_DISABLE
        #    圆形模板，新版菱形「一键追踪」按钮匹配不到时连续 2 拍即伪报 already_done；
        #    在悬赏封印确定性闭环完成全流程并经 OCR 面板核验前，一律拦截冻结 _backrow_progress_stop 的伪早停！
        if self.task == "WantedQuests" and hook_name == "_backrow_progress_stop":
            if not getattr(self, "_wq_lifecycle_complete", False):
                return None

        # 5) WeeklyPurchase: 冻结 trace/live.py 的 _backrow_progress_stop 仅盯神龛旧模板且完全无视用户配置；
        #    在每周购买按用户配置执行完全部已启用商店并返庭院前，一律拦截冻结早停！
        if self.task == "WeeklyPurchase" and hook_name == "_backrow_progress_stop":
            if not getattr(self, "_wp_lifecycle_complete", False):
                return None

        # 6) RyouToppa: 冻结 trace/live.py 的 _backrow_progress_stop 只要看到常驻的 I_RYOU_REWARD/I_RYOU_REWARD_90
        #    且尚未点击结界卡片弹出 I_FIRE 就立即误报 already_done（导致刚进寮突破看一眼就退、一场不打），
        #    且单张卡片被抢打无响应即置 _backrow_account_blocked 强杀整轮任务；
        #    在寮突破确定性闭环确认真实收尾条件前，一律拦截冻结 _backrow_progress_stop！
        if self.task == "RyouToppa" and hook_name == "_backrow_progress_stop":
            if not getattr(self, "_rt_lifecycle_complete", False):
                return None

        # 7) DailyTrifles: 冻结 trace/live.py 的 _dt_progress_stop 在未完成用户全部已启用子项前以 progress 早停
        #    （导致邮件/庭院事务未完整清完且召唤/吉闻/商店签到完全未跑就被误判完成推到明天）；
        #    在每日琐事按用户配置执行完全部已启用子项并返庭院前，一律拦截冻结早停！
        if self.task == "DailyTrifles" and hook_name in ("_dt_progress_stop", "_queue_progress_stop"):
            if not getattr(self, "_dt_lifecycle_complete", False):
                return None

        # 8) GoryouRealm: 冻结 trace/live.py 的 _backrow_progress_stop 在 I_GR_FIRE 单次点击未立刻切换时
        #    会直接置 _backrow_account_blocked 强杀整轮任务；在御灵多场闭环确认真实收尾条件前，一律拦截！
        if self.task == "GoryouRealm" and hook_name == "_backrow_progress_stop":
            if not getattr(self, "_gr_lifecycle_complete", False):
                return None

        # 若已在庭院且双帧确认无叠层，直接记录庭院回执并放行结束
        if page == "page_main":
            done_reason = self._finalize_generic_courtyard_completion(page, stop_str)
            if done_reason is not None:
                return done_reason

        # 尚在内页：锁定进入返庭院收尾阶段，阻止在子页面提前结束
        self._latch_generic_courtyard_return(page, stop_str, hook_name=hook_name)
        return None

    def _settings_overlay_visible(self) -> bool:
        """检测庭院上方是否被误点打开了「设置」浮窗（底部卷轴仍可见导致误判 page_main，2026-12-11 fe862b91）。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return False
        runner = self.live.runner
        dev = getattr(runner, "device", None)
        img = getattr(dev, "image", None) if dev is not None else None
        if img is None or getattr(img, "shape", None) != (720, 1280, 3):
            return False
        rule_red = self.live._resolve_rule("I_UI_BACK_RED") if hasattr(self.live, "_resolve_rule") else getattr(runner, "I_UI_BACK_RED", None)
        if rule_red is None or not hasattr(rule_red, "match"):
            return False
        try:
            if not bool(runner.appear(rule_red)):
                return False
            roi = getattr(rule_red, "roi_front", None)
            if not roi or len(roi) < 2:
                return False
            rx, ry = int(roi[0]), int(roi[1])
            # 设置浮窗红叉固定在 [1094, 79, 34, 38] 附近；先用廉价模板+坐标门控避免常规帧调用 OCR
            if not (1060 <= rx <= 1145 and 50 <= ry <= 130):
                return False
            from module.atom.ocr import RuleOcr
            title_ocr = RuleOcr(
                roi=(560, 52, 160, 56),
                area=(560, 52, 160, 56),
                mode="Single",
                method="Default",
                keyword="",
                name="settings_title_probe",
            )
            txt = str(title_ocr.ocr(img) or "")
            return "设置" in txt
        except Exception:
            return False

    def _courtyard_character_menu_visible(self) -> bool:
        """检测庭院是否因误触阴阳师角色而放大右移并弹出「切换皮肤/观察/替换/姿度配饰」菱形菜单（回归：2026-12-16 62ee854d）。

        先用廉价模板门控（探索灯笼可见则绝非镜头放大态）避免常规帧调用 OCR。
        """
        if self.live is None or getattr(self.live, "runner", None) is None:
            return False
        runner = self.live.runner
        dev = getattr(runner, "device", None)
        img = getattr(dev, "image", None) if dev is not None else None
        if img is None or getattr(img, "ndim", 0) != 3 or img.shape[:2] != (720, 1280):
            return False
        if self._rule_appears("I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"):
            return False
        try:
            ocr_probe = getattr(self, "_main_char_menu_ocr", None)
            if ocr_probe is None:
                from module.atom.ocr import RuleOcr
                ocr_probe = RuleOcr(
                    roi=(650, 320, 360, 290),
                    area=(650, 320, 360, 290),
                    mode="Full",
                    method="Default",
                    keyword="",
                    name="main_char_menu_probe",
                )
                self._main_char_menu_ocr = ocr_probe
            items = ocr_probe.detect_and_ocr(img) or []
            joined = "".join(str(getattr(it, "ocr_text", "") or "").replace(" ", "") for it in items)
            if not joined:
                return False
            return (
                ("切换" in joined and "皮肤" in joined)
                or ("姿度" in joined and "配饰" in joined)
                or ("观察" in joined and "替换" in joined)
            )
        except Exception:
            return False

    def _consume_network_connecting_timeout_stop(self) -> Optional[str]:
        """若持续「正在连接......」超时（例如周三维护或断网），以非完成原因安全停机，避免盲点触发 circuit_breaker。"""
        if not getattr(self, "_net_connect_timed_out", False):
            return None
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if isinstance(stats, dict):
            stats["task_completed"] = False
            stats["network_connecting_timeout"] = int(getattr(self, "_net_connect_waits", 0) or 0)
        return "network_connecting_timeout"

    def _network_connecting_overlay_visible(self) -> bool:
        """检测全屏压暗中央的樱花卷轴「正在连接......」网络重连/维护浮层（回归：2026-12-16 3c19b7fe、89ad4416、f8d1a40b）。

        1. 零 RPC 本地像素门控：除米色卷轴 + 左侧粉色樱花外，必须同时满足全屏压暗背景对比度
           （卷轴上下邻域压暗且明显暗于卷轴），从源头排除探索第 28 章粉海/浅云等明亮画面。
        2. 候选帧做一次小框 RuleOcr 复核：若 OCR 正常返回（含空串 `""`），严格以 OCR 结果为准，
           绝不因空文本回退到纯颜色兜底（防止明亮粉白场景误触发 16 次超时停机）。
        3. 仅当 OCR 引擎异常不可用时，才启用含压暗对比度 + 卷轴内深色文字笔画的强视觉兜底。
        """
        if self.live is None or getattr(self.live, "runner", None) is None:
            return False
        runner = self.live.runner
        dev = getattr(runner, "device", None)
        img = getattr(dev, "image", None) if dev is not None else None
        if img is None or getattr(img, "ndim", 0) != 3:
            return False
        h, w = img.shape[:2]
        if h < 180 or w < 320:
            return False
        try:
            import cv2  # type: ignore

            sx, sy = w / 1280.0, h / 720.0
            scroll = img[int(326 * sy):int(394 * sy), int(560 * sx):int(795 * sx)]
            sakura = img[int(315 * sy):int(410 * sy), int(488 * sx):int(598 * sx)]
            above = img[int(260 * sy):int(305 * sy), int(520 * sx):int(800 * sx)]
            below = img[int(415 * sy):int(460 * sy), int(520 * sx):int(800 * sx)]
            if scroll.size == 0 or sakura.size == 0 or above.size == 0 or below.size == 0:
                return False
            hsv_scroll = cv2.cvtColor(scroll, cv2.COLOR_RGB2HSV)
            beige_ratio = float(((hsv_scroll[:, :, 1] < 65) & (hsv_scroll[:, :, 2] > 165)).mean())
            r = sakura[:, :, 0].astype(int)
            g = sakura[:, :, 1].astype(int)
            b = sakura[:, :, 2].astype(int)
            pink_ratio = float(((r > 190) & ((r - g) > 35) & (b > 130)).mean())
            if beige_ratio < 0.45 or pink_ratio < 0.22:
                return False
            scroll_v = float(hsv_scroll[:, :, 2].mean())
            above_v = float(cv2.cvtColor(above, cv2.COLOR_RGB2HSV)[:, :, 2].mean())
            below_v = float(cv2.cvtColor(below, cv2.COLOR_RGB2HSV)[:, :, 2].mean())
            # 真实「正在连接......」浮层必带半透明黑纱全屏压暗（实测 above_v≈56、below_v≈61、scroll_v≈188）；
            # 探索第 28 章粉海浅云（89ad4416 / f8d1a40b）above_v≈202、below_v≈217，零 RPC 直接拒绝。
            if above_v > 145.0 or below_v > 145.0 or (scroll_v - above_v) < 45.0 or (scroll_v - below_v) < 45.0:
                return False
            # 候选帧做 OCR 复核（兼容 1280x720 与缩放图）
            try:
                ocr_probe = getattr(self, "_net_connect_ocr", None)
                if ocr_probe is None:
                    from module.atom.ocr import RuleOcr
                    ocr_probe = RuleOcr(
                        roi=(560, 326, 240, 70),
                        area=(560, 326, 240, 70),
                        mode="Single",
                        method="Default",
                        keyword="",
                        name="network_connecting_probe",
                    )
                    self._net_connect_ocr = ocr_probe
                ocr_img = img if (h == 720 and w == 1280) else cv2.resize(img, (1280, 720))
                txt = str(ocr_probe.ocr(ocr_img) or "").replace(" ", "").strip()
                return bool(txt and any(k in txt for k in ("正在连接", "连接", "重连", "断线", "网络")))
            except Exception:
                pass
            # 仅当 OCR 不可用/抛异常时，启用强视觉 + 压暗对比 + 卷轴深色文字笔画兜底
            dark_in_scroll = float((hsv_scroll[:, :, 2] < 130).mean())
            return (
                beige_ratio >= 0.60
                and pink_ratio >= 0.35
                and dark_in_scroll >= 0.05
                and above_v <= 120.0
                and below_v <= 120.0
                and (scroll_v - above_v) >= 60.0
                and (scroll_v - below_v) >= 60.0
            )
        except Exception:
            return False

    def _stray_exp_chapter_escape_action(self, page: Optional[str]) -> Optional[tuple[str, float, str]]:
        """跨任务残留在探索副本章节（page_exp_main / page_exp_exit）的自愈逃逸（回归：2026-12-16 89ad4416 -> f8d1a40b）。

        当非 Exploration/WantedQuests 任务因前序任务异常退出而停在探索章节地图或退出确认弹窗时，
        确定性点击 I_UI_BACK_YELLOW -> I_E_EXIT_CONFIRM 退出章节回到探索大地图，避免误留在章节内或误点取消。
        """
        if (
            self.task in ("Exploration", "WantedQuests")
            or self._cr.pending
            or self._any_battle_or_settlement_visible()
            or page not in (None, "page_exploration", "page_exp_main", "page_exp_exit")
            or self.live is None
            or getattr(self.live, "runner", None) is None
        ):
            return None
        runner = self.live.runner
        if not hasattr(runner, "appear"):
            return None
        need_assets = (
            "I_E_CHECK_EXIT",
            "I_E_EXIT_CONFIRM",
            "I_E_SETTINGS_BUTTON",
            "I_E_AUTO_ROTATE_ON",
            "I_E_AUTO_ROTATE_OFF",
        )
        missing = [nm for nm in need_assets if getattr(runner, nm, None) is None]
        if missing:
            try:
                from tasks.Exploration.assets import ExplorationAssets as _EA
                for nm in missing:
                    rule = getattr(_EA, nm, None)
                    if rule is not None:
                        setattr(runner, nm, rule)
            except Exception:
                pass
        if self._rule_appears("I_E_CHECK_EXIT") and self._rule_appears("I_E_EXIT_CONFIRM"):
            lab = "click:I_E_EXIT_CONFIRM"
            self._unban_labels(lab)
            self._clear_device_click_history()
            self._recent_actions.append(lab)
            return lab, 0.96, "stray_exp_chapter_exit_confirm"
        if (
            not self._rule_appears("I_CHECK_EXPLORATION", "I_EXPLORATION_TITLE", "I_EXPLORATION_GOTO_REALM_RAID")
            and self._rule_appears("I_E_SETTINGS_BUTTON", "I_E_AUTO_ROTATE_ON", "I_E_AUTO_ROTATE_OFF")
            and self._rule_appears("I_UI_BACK_YELLOW")
        ):
            lab = "click:I_UI_BACK_YELLOW"
            self._unban_labels(lab)
            self._clear_device_click_history()
            self._recent_actions.append(lab)
            return lab, 0.96, "stray_exp_chapter_back"
        return None

    def _draft_temp_leave_appears(self, runner) -> bool:
        """跨任务检测残留的「确认退出协同对弈? -> 暂离」弹窗，防止前一轮协同对弈异常残留卡死后续全部任务。"""
        if self.live is None or runner is None:
            return False
        rule = self.live._resolve_rule("I_DRAFT_TEMP_LEAVE") if hasattr(self.live, "_resolve_rule") else getattr(runner, "I_DRAFT_TEMP_LEAVE", None)
        if rule is None:
            try:
                from tasks.DraftDuel.assets import DraftDuelAssets as _DD
                rule = getattr(_DD, "I_DRAFT_TEMP_LEAVE", None)
                if rule is not None:
                    setattr(runner, "I_DRAFT_TEMP_LEAVE", rule)
            except Exception:
                rule = None
        if rule is None or not hasattr(rule, "match"):
            return False
        try:
            return bool(runner.appear(rule))
        except Exception:
            return False

    def _drive_generic_courtyard_return(self, page: Optional[str], last_changed=None) -> Optional[tuple[str, float, str]]:
        """任务主体进度完成后，沿 OAS 页面图安全逐步返回庭院（page_main），严禁重进任务或点退出游戏框。"""
        if not self._cr.pending or self.live is None or getattr(self.live, "runner", None) is None:
            return None
        self._confirm_oas_page_progress(page, last_changed=last_changed)

        stuck_set: set[tuple[Optional[str], str]] = getattr(self, "_cr_stuck_buttons", set())
        if not hasattr(self, "_cr_stuck_buttons"):
            self._cr_stuck_buttons = stuck_set
        pair_hits: dict[tuple[Optional[str], str], int] = getattr(self, "_cr_pair_hits", {})
        if not hasattr(self, "_cr_pair_hits"):
            self._cr_pair_hits = pair_hits
        last_cr_pair = getattr(self, "_cr_last_pair", None)
        if last_changed is False and last_cr_pair and last_cr_pair[0] == page:
            stuck_set.add(last_cr_pair)
        if last_cr_pair and last_cr_pair[0] == page:
            lname = last_cr_pair[1]
            if lname != "I_N_WAITING" and not lname.startswith("DELEGATION_DIALOGUE_ADVANCE"):
                lim = 2 if page is not None else 3
                if pair_hits.get(last_cr_pair, 0) >= lim:
                    stuck_set.add(last_cr_pair)

        def _pick(asset_name: str, via: str) -> tuple[str, float, str]:
            lab = f"click:{asset_name}"
            self._unban_labels(lab)
            self._clear_device_click_history()
            self._cr.steps += 1
            self._cr_last_pair = (page, asset_name)
            pair_hits[(page, asset_name)] = pair_hits.get((page, asset_name), 0) + 1
            self._recent_actions.append(lab)
            self._emit(
                type="courtyard_return_step",
                task=self.task,
                page=page,
                via=via,
                selected=lab,
                step=self._cr.steps,
                trigger_reason=self._cr.trigger_reason,
            )
            return lab, 0.96, "return_to_courtyard"

        # 0. Nian 返庭院前必须先取消顶部「年兽 排队中」横幅（I_N_WAITING）及二次确认弹窗，
        #    防止回到庭院后残留排队延迟拉进战斗并污染后续任务（例如把 AreaBoss / Tako 拉进年兽）。
        if self.task == "Nian":
            runner_nian = getattr(self.live, "runner", None)
            nian_waiting = self._rule_appears("I_N_WAITING")
            nian_clicked = bool(getattr(self, "_nian_cancel_clicked", False))
            if nian_waiting or nian_clicked:
                conf_btn = self._nian_find_cancel_confirm_btn(runner_nian)
                if conf_btn is not None:
                    self._nian_cancel_clicked = False
                    return _pick(conf_btn, "nian_cancel_matchmaking_confirm")
                if nian_waiting:
                    self._nian_cancel_clicked = True
                    return _pick("I_N_WAITING", "nian_cancel_matchmaking")
                self._nian_cancel_clicked = False

        # 跨任务安全关闭资源扩展包下载弹窗「「xxx」扩展包下载」（如「式神音频」扩展包下载，回归：6f0f5af5 / 2532af3c / 6d815dbb）：
        # 先勾选一次「30天内不再提醒」再点左侧红色「取消」，严禁点右侧黄色「下载」或被弹窗挡住原地连点返回键。
        if (
            page != "page_main"
            or not self._is_courtyard_confirmed()
            or last_changed is False
            or bool(getattr(self, "_expansion_pack_cancel_pending", False))
        ):
            exp_pack_lab = self._expansion_pack_download_action(getattr(self.live, "runner", None), page)
            if exp_pack_lab:
                if exp_pack_lab == "click:C_EXPANSION_PACK_CANCEL":
                    stuck_set.clear()
                return _pick(exp_pack_lab.split(":", 1)[-1], "expansion_pack_download_dismiss")

        if page == "page_main":
            # 若庭院上方叠着设置/活动弹窗（如设置页 I_UI_BACK_RED 可见且未通过庭院确认），先关闭红叉再完成双帧庭院验收
            if (
                self._settings_overlay_visible()
                or (
                    not self._is_courtyard_confirmed()
                    and self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED")
                    and not self._rule_appears("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW")
                )
            ):
                red_btn = "I_UI_BACK_RED" if self._rule_appears("I_UI_BACK_RED") else "UI_UI_BACK_RED"
                if (page, red_btn) not in stuck_set:
                    return _pick(red_btn, "courtyard_overlay_close_red")
            # 保持 pending 状态由下一拍 _intercept_progress_stop 完成双帧庭院确认并正常退出主循环
            return None, 1.0, "courtyard_return_wait_stop"

        # 跨任务安全退出残留的协同对弈确认弹窗「暂离」(OAS DraftDuelAssets.I_DRAFT_TEMP_LEAVE)
        if page != "page_main" and self._draft_temp_leave_appears(getattr(self.live, "runner", None)):
            return _pick("I_DRAFT_TEMP_LEAVE", "draft_duel_temp_leave")

        # 跨任务安全关闭「检测到您已经在队伍中了，请选择返回旧队伍还是退出当前队伍。」弹窗（点右侧黄色「退出」，严禁点「返回队伍」或「退出游戏」）
        if page != "page_main":
            team_exit_lab = self._already_in_team_exit_action(getattr(self.live, "runner", None), page)
            if team_exit_lab:
                return _pick(team_exit_lab.split(":", 1)[-1], "already_in_team_exit")

        # 跨任务安全关闭斗技页「部分被动阴阳术已卸下，是否一键装备？」提示弹窗（点「忽略」解除遮挡后再点左上角返回）
        if page in ("page_duel", None):
            duel_ignore_lab = self._duel_passive_prompt_ignore_action(getattr(self.live, "runner", None), page)
            if duel_ignore_lab:
                return _pick(duel_ignore_lab.split(":", 1)[-1], "duel_passive_prompt_ignore")

        # 协同对弈大厅退出确认弹窗「暂离」(OAS DraftDuelAssets.I_DRAFT_TEMP_LEAVE)、
        # 整轮结算后弹出的「是否向协同对弈的队友发送好友邀请？」(O_FRIEND_CANCEL -> C_FRIEND_CANCEL)
        # 以及第二局备战页退出确认弹窗
        if self.task == "DraftDuel" and page != "page_main":
            if self._rule_appears("I_DRAFT_TEMP_LEAVE"):
                return _pick("I_DRAFT_TEMP_LEAVE", "draft_duel_temp_leave")
            runner_dd = getattr(self.live, "runner", None)
            img_dd = getattr(getattr(runner_dd, "device", None), "image", None)
            if runner_dd is not None and img_dd is not None and getattr(img_dd, "ndim", 0) == 3 and page != "page_battle":
                try:
                    from module.atom.click import RuleClick
                    from module.atom.ocr import RuleOcr
                    fc_ocr = getattr(runner_dd, "O_FRIEND_CANCEL", None) or getattr(self, "_dd_friend_cancel_ocr", None)
                    if fc_ocr is None:
                        fc_ocr = RuleOcr(roi=(435, 434, 165, 65), area=(435, 434, 165, 65), mode="Single", method="Default", keyword="", name="dd_friend_cancel")
                        self._dd_friend_cancel_ocr = fc_ocr
                    fa_ocr = getattr(self, "_dd_friend_add_ocr", None)
                    if fa_ocr is None:
                        fa_ocr = RuleOcr(roi=(665, 434, 180, 65), area=(665, 434, 180, 65), mode="Single", method="Default", keyword="", name="dd_friend_add")
                        self._dd_friend_add_ocr = fa_ocr
                    if "取消" in str(fc_ocr.ocr(img_dd) or "") and "好友" in str(fa_ocr.ocr(img_dd) or ""):
                        if not hasattr(runner_dd, "C_FRIEND_CANCEL"):
                            setattr(
                                runner_dd,
                                "C_FRIEND_CANCEL",
                                RuleClick(roi_front=(479, 443, 95, 49), roi_back=(479, 443, 95, 49), name="friend_cancel"),
                            )
                        return _pick("C_FRIEND_CANCEL", "draft_duel_dismiss_friend_invite")
                except Exception:
                    pass
            if self._generic_battle_saw_settlement and page != "page_battle":
                if runner_dd is not None and img_dd is not None and getattr(img_dd, "ndim", 0) == 3:
                    try:
                        from module.atom.click import RuleClick
                        from module.device.escape_popup import battle_exit_confirm_point
                        pt = battle_exit_confirm_point(img_dd)
                        if pt is not None:
                            cx, cy = int(pt[0]), int(pt[1])
                            box = (max(0, cx - 25), max(0, cy - 18), 50, 36)
                            setattr(
                                runner_dd,
                                "C_DRAFT_BATTLE_EXIT_CONFIRM",
                                RuleClick(roi_front=box, roi_back=box, name="draft_battle_exit_confirm"),
                            )
                            return _pick("C_DRAFT_BATTLE_EXIT_CONFIRM", "draft_duel_battle_exit_confirm")
                    except Exception:
                        pass
                    if page is None:
                        try:
                            from module.atom.click import RuleClick
                            from module.atom.ocr import RuleOcr
                            modal_ocr = getattr(self, "_dd_exit_modal_ocr", None)
                            if modal_ocr is None:
                                modal_ocr = RuleOcr(
                                    roi=(340, 180, 600, 380),
                                    area=(340, 180, 600, 380),
                                    mode="Full",
                                    method="Default",
                                    keyword="",
                                    name="dd_exit_modal",
                                )
                                self._dd_exit_modal_ocr = modal_ocr
                            items = modal_ocr.detect_and_ocr(img_dd, logDisplay=False) or []
                            joined = "".join(str(getattr(it, "ocr_text", "") or "") for it in items)
                            if (
                                "退出游戏" not in joined
                                and any(k in joined for k in ("退出战斗", "离开战斗", "离开房间", "离开队伍", "放弃", "暂离"))
                            ):
                                target_item = None
                                for want in ("暂离", "确定", "确认"):
                                    for it in items:
                                        txt = str(getattr(it, "ocr_text", "") or "").replace(" ", "").strip()
                                        if want in txt:
                                            target_item = it
                                            break
                                    if target_item is not None:
                                        break
                                if target_item is not None and getattr(target_item, "box", None) is not None:
                                    mx, my = target_item.box.mean(axis=0)
                                    cx = int(mx) + 340
                                    cy = int(my) + 180
                                    box = (max(0, cx - 25), max(0, cy - 18), 50, 36)
                                    setattr(
                                        runner_dd,
                                        "C_DRAFT_MODAL_EXIT_CONFIRM",
                                        RuleClick(roi_front=box, roi_back=box, name="draft_modal_exit_confirm"),
                                    )
                                    return _pick("C_DRAFT_MODAL_EXIT_CONFIRM", "draft_duel_modal_exit_confirm")
                        except Exception:
                            pass

        # 严禁点击退出确认框里的「确定」；若在子页面弹出确认框（如结界突破刷新确认），
        # 先安全点左侧红色「取消」关掉弹窗，再继续返庭院（绝不点确定、绝不弃权滞留）。
        # 特例：DraftDuel（协同对弈）首局打完结算进入下一轮备战厅、Chess（百鬼棋局）在棋局内触发安全返庭院、
        # 或 DemonEncounter（逢魔之时）首领战结算后从首领集结大厅点返回弹出的「确认退出」框，均需点确定后逐级返庭院（绝不用于 page_main）。
        de_exit_confirm = (
            (
                self.task == "DemonEncounter"
                and (
                    (self._generic_battle_saw_settlement and page in ("page_demon_encounter", None))
                    # 时间预算到期时仍在首领集结大厅（非战斗中）点返回弹出的「确认退出」必须点确定，否则取消/返回无限循环（回归：cb1388b3）
                    or page == "page_demon_encounter"
                )
            )
            # 狩猎战结算后从狩猎房间点返回同样弹「确认退出」，已结算且不在战斗页时点确定（回归：cc913f72）
            or (
                self.task == "Hunt"
                and getattr(self, "_generic_battle_saw_settlement", False)
                and page not in ("page_battle", "page_battle_prepare", "page_main")
            )
        )
        if self._rule_appears("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW") or (
            de_exit_confirm and self._rule_appears("I_UI_CONFIRM_YES")
        ):
            if (
                (
                    self.task == "DraftDuel"
                    and self._generic_battle_saw_settlement
                    and page not in ("page_main", "page_battle")
                )
                or (
                    self.task == "Chess"
                    and page in ("page_chess_battle", "page_chess_result", None)
                )
                or de_exit_confirm
            ):
                if self.task == "Chess":
                    via_tag = "chess_leave_match_lobby"
                elif self.task == "DemonEncounter":
                    via_tag = "demon_encounter_leave_boss_hall"
                elif self.task == "Hunt":
                    via_tag = "hunt_leave_room_after_settle"
                else:
                    via_tag = "draft_duel_leave_series_lobby"
                confirm_candidates = (
                    ("I_UI_CONFIRM_YES", "I_EXIT_ENSURE_NEW", "I_EXIT_ENSURE")
                    if self.task in ("DemonEncounter", "Hunt")
                    else ("I_EXIT_ENSURE_NEW", "I_EXIT_ENSURE")
                )
                for confirm_btn in confirm_candidates:
                    if self._rule_appears(confirm_btn):
                        return _pick(confirm_btn, via_tag)
                runner_dd = getattr(self.live, "runner", None)
                if runner_dd is not None:
                    try:
                        from module.atom.click import RuleClick
                        if not hasattr(runner_dd, "C_DRAFT_EXIT_CONFIRM"):
                            setattr(
                                runner_dd,
                                "C_DRAFT_EXIT_CONFIRM",
                                RuleClick(roi_front=(685, 415, 130, 45), roi_back=(685, 415, 130, 45), name="draft_exit_confirm"),
                            )
                        return _pick("C_DRAFT_EXIT_CONFIRM", via_tag)
                    except Exception:
                        pass
            if page != "page_main":
                if self._rule_appears("I_UI_CANCEL"):
                    return _pick("I_UI_CANCEL", "dismiss_confirm_cancel")
                cancel_fn = getattr(self.live, "_cancel_battle_exit_dialog", None)
                if callable(cancel_fn):
                    try:
                        if cancel_fn(reason="courtyard_return_dismiss_confirm"):
                            runner = getattr(self.live, "runner", None)
                            if runner is not None and hasattr(runner, "screenshot"):
                                runner.screenshot()
                    except Exception:
                        pass
            else:
                return None, 0.0, "courtyard_return_exit_dialog_blocked"

        # 百鬼棋局若在棋局内或名次结算页触发返庭院（覆盖所有任务，防止前序 Chess 遗留结算页卡死后续任务）：
        # 优先点击可见的「返回大厅」键；若在阶段二「第X名 点击空白处继续」页则安全点击空白处推进或调用 OAS 官方处理器。
        if page == "page_chess_result" or (self.task == "Chess" and page == "page_chess_battle"):
            if page == "page_chess_battle" and self._rule_appears("I_UI_BACK_CIRCLE", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                for cb in ("I_UI_BACK_CIRCLE", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                    if self._rule_appears(cb):
                        return _pick(cb, "chess_battle_open_exit_dialog")
            if page == "page_chess_result":
                for chess_btn in ("I_CHESS_RANK_GOTO_LOBBY", "I_CHESS_EXIT_TO_LOBBY", "I_CHESS_EXIT_TO_LOBBY_2"):
                    if (page, chess_btn) not in stuck_set and self._rule_appears(chess_btn):
                        return _pick(chess_btn, f"chess_result_exit:{chess_btn}")
            runner = getattr(self.live, "runner", None)
            if runner is not None:
                try:
                    from tasks.GameUi.chess_battle import handle_chess_battle_page, handle_chess_result_page
                    handler = handle_chess_result_page if page == "page_chess_result" else handle_chess_battle_page
                    if page == "page_chess_result" and not hasattr(runner, "return_to_chess_lobby"):
                        raise AttributeError("runner lacks return_to_chess_lobby")
                    handler(runner)
                    if hasattr(runner, "screenshot"):
                        runner.screenshot()
                    if hasattr(self.live, "_identify_page"):
                        refreshed = self.live._identify_page(settled=True)
                        if refreshed:
                            page = refreshed
                    self._confirm_oas_page_progress(page, last_changed=last_changed)
                    self._clear_device_click_history()
                    self._emit(
                        type="courtyard_return_step",
                        task=self.task,
                        page=page,
                        via=f"oas_{handler.__name__}",
                        selected=None,
                        step=self._cr.steps,
                        trigger_reason=self._cr.trigger_reason,
                    )
                    if page == "page_main":
                        return None, 1.0, "courtyard_return_wait_stop"
                except Exception:
                    if page == "page_chess_result":
                        try:
                            from module.atom.click import RuleClick
                            if not hasattr(runner, "C_CHESS_RESULT_CONTINUE"):
                                setattr(
                                    runner,
                                    "C_CHESS_RESULT_CONTINUE",
                                    RuleClick(
                                        roi_front=(580, 660, 120, 35),
                                        roi_back=(580, 660, 120, 35),
                                        name="chess_result_continue",
                                    ),
                                )
                            return _pick("C_CHESS_RESULT_CONTINUE", "chess_result_safe_continue")
                        except Exception:
                            pass

        # 0b. Delegation 返庭院前先走完「完成任务 / 领奖 / NPC 对话」遮罩（期间左上角返回箭头被隐藏）
        if self.task == "Delegation" and page in ("page_delegation", None):
            runner_obj = getattr(self.live, "runner", None)
            if runner_obj is not None:
                # 优先调用 OAS 官方委派对话推进器（自动识别字幕变化并推进到 I_REWARDS_DONE / 委派主界面）
                if not self._rule_appears("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_EXPLORATION_TO_MAIN"):
                    try:
                        from tasks.Delegation.dialogue import advance_delegation_dialogue, dialogue_visible
                        if dialogue_visible(runner_obj):
                            advance_delegation_dialogue(runner_obj)
                            if hasattr(runner_obj, "screenshot"):
                                runner_obj.screenshot()
                            self._clear_device_click_history()
                    except Exception:
                        pass
                # 绑定多个独立命名的对话推进点击位，避免连续点同一 I_REWARDS_CHAT 触发 ClickResponseUnchanged
                dlg_boxes = (
                    (420, 620, 120, 48),
                    (530, 620, 120, 48),
                    (640, 620, 120, 48),
                    (460, 570, 120, 48),
                    (580, 570, 120, 48),
                    (500, 520, 140, 60),
                    (640, 520, 140, 60),
                    (430, 520, 140, 60),
                )
                try:
                    from module.atom.click import RuleClick
                    if not hasattr(runner_obj, "DELEGATION_DIALOGUE_ADVANCE"):
                        setattr(
                            runner_obj,
                            "DELEGATION_DIALOGUE_ADVANCE",
                            RuleClick(roi_front=(420, 620, 120, 48), roi_back=(420, 620, 120, 48), name="delegation_dialogue_advance"),
                        )
                    for idx, box in enumerate(dlg_boxes):
                        cname = f"DELEGATION_DIALOGUE_ADVANCE_{idx}"
                        if not hasattr(runner_obj, cname):
                            setattr(
                                runner_obj,
                                cname,
                                RuleClick(roi_front=box, roi_back=box, name=f"delegation_dialogue_advance_{idx}"),
                            )
                except Exception:
                    pass
            # 若出现奖励结算遮罩，优先点暗区关奖
            if self._rule_appears("I_UI_REWARD", "I_UI_REWARD_NEW"):
                if runner_obj is not None and hasattr(runner_obj, "C_UI_REWARD"):
                    return _pick("C_UI_REWARD", "delegation_reward_dismiss")
                return _pick("DELEGATION_DIALOGUE_ADVANCE_5", "delegation_reward_dismiss")
            for dl_btn in ("I_REWARDS_DONE", "I_REWARDS_GET", "I_REWARDS_FALSE", "I_CHAT_1", "I_CHAT_2", "I_D_BACK", "I_D_CANCEL"):
                if (page, dl_btn) not in stuck_set and self._rule_appears(dl_btn):
                    self._cr.max_steps = max(self._cr.max_steps, 20)
                    return _pick(dl_btn, "delegation_modal_advance")
            if not self._rule_appears("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_EXPLORATION_TO_MAIN"):
                if runner_obj is not None:
                    self._cr.max_steps = max(self._cr.max_steps, 20)
                    rot = int(getattr(self, "_dl_cr_rot", 0) or 0)
                    self._dl_cr_rot = rot + 1
                    cname = f"DELEGATION_DIALOGUE_ADVANCE_{rot % 8}"
                    if hasattr(runner_obj, cname):
                        return _pick(cname, "delegation_dialogue_advance")
                    if hasattr(runner_obj, "DELEGATION_DIALOGUE_ADVANCE"):
                        return _pick("DELEGATION_DIALOGUE_ADVANCE", "delegation_dialogue_advance")

        # 0c. 结界挂卡 / 结界蹭卡返庭院路过自家结界（page_guild_realm）或停留食盒/酒壶弹窗时：
        #     确保把经验酒壶、体力食盒（饭盒）、寄养经验与结界卡经验全部领完再离场，绝不漏领。
        if self.task in ("KekkaiActivation", "KekkaiUtilize"):
            if page in ("page_gr_ap_box", "page_gr_exp_jug") or self._rule_appears("I_AP_EXTRACT", "I_EXP_EXTRACT"):
                for close_btn in ("I_UI_BACK_RED", "I_RED_CLOSE", "I_CLOSE_RED"):
                    if self._rule_appears(close_btn):
                        return _pick(close_btn, "kekkai_close_box_modal")
            if page == "page_guild_realm" and not self._ku_is_in_friend_realm_safe():
                need_harvest = (
                    not getattr(self, "_kekkai_realm_harvest_done", False)
                    or (not getattr(self, "_kekkai_utilize_exp_done", False) and self._rule_appears("I_UTILIZE_EXP"))
                    or (not getattr(self, "_kekkai_card_exp_done", False) and self._kekkai_find_card_exp_bubble_click() is not None)
                    or (not getattr(self, "_kekkai_ap_box_done", False) and self._kekkai_box_ap_rule() is not None)
                    or (not getattr(self, "_kekkai_exp_jug_done", False) and self._rule_appears("I_BOX_EXP_MAX", "I_BOX_EXP"))
                )
                if need_harvest:
                    self._kekkai_collect_realm_rewards()

        # 0d. Dokan 从道馆内部（page_dokan）返庭院时，先点道馆退出并确认离开道馆回道馆地图
        if self.task == "Dokan" and page in ("page_dokan", None) and page != "page_main":
            if self._rule_appears("I_RYOU_DOKAN_EXIT_ENSURE"):
                return _pick("I_RYOU_DOKAN_EXIT_ENSURE", "dokan_leave_confirm")
            if self._rule_appears("I_RYOU_DOKAN_DOKAN_QUIT"):
                return _pick("I_RYOU_DOKAN_DOKAN_QUIT", "dokan_leave_btn")

        # 0e. DraftDuel 返庭院：若弹出组队大厅「暂离」确认框（I_DRAFT_TEMP_LEAVE）优先点击暂离；
        #     若停留在第二局备战上阵页（page=None 且无常规返回模板），点左上角返回唤出确认框再安全离场。
        if self.task == "DraftDuel" and page != "page_main":
            if self._rule_appears("I_DRAFT_TEMP_LEAVE"):
                return _pick("I_DRAFT_TEMP_LEAVE", "draft_duel_temp_leave")
            if (
                page is None
                and self._generic_battle_saw_settlement
                and not self._rule_appears(
                    "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW",
                    "I_UI_BACK_BLUE", "I_UI_BACK_YELLOW", "I_UI_BACK_RED", "I_TOWN_GOTO_MAIN",
                )
            ):
                runner_dd = getattr(self.live, "runner", None)
                if runner_dd is not None and (None, "C_DRAFT_TOPLEFT_EXIT") not in stuck_set:
                    try:
                        from module.atom.click import RuleClick
                        if not hasattr(runner_dd, "C_DRAFT_TOPLEFT_EXIT"):
                            setattr(
                                runner_dd,
                                "C_DRAFT_TOPLEFT_EXIT",
                                RuleClick(roi_front=(20, 20, 48, 48), roi_back=(20, 20, 48, 48), name="draft_topleft_exit"),
                            )
                        return _pick("C_DRAFT_TOPLEFT_EXIT", "draft_duel_open_exit_dialog")
                    except Exception:
                        pass

        # 1. 先处理子页面内确认/关闭浮层（覆盖全部常规任务 OAS 安全弹窗关闭键，绝不含退出游戏框）
        if self.task == "WantedQuests" and page in ("page_wanted_detail", "page_wanted"):
            if self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED"):
                back_wq = "I_UI_BACK_RED" if self._rule_appears("I_UI_BACK_RED") else "UI_UI_BACK_RED"
                return _pick(back_wq, "wanted_close_detail")
            runner_wq = getattr(self.live, "runner", None)
            if page == "page_wanted_detail" and runner_wq is not None and (page, "C_WQ_TRACE_ONE_CLOSE") not in stuck_set:
                self._wq_ensure_click_rule(runner_wq, "C_WQ_TRACE_ONE_CLOSE", (170, 30, 400, 100))
                return _pick("C_WQ_TRACE_ONE_CLOSE", "wanted_close_detail_blank")
        if self.task == "RyouToppa" and page in ("page_kekkai_toppa", "page_realm_raid", None):
            runner_rt = getattr(self.live, "runner", None)
            if (
                runner_rt is not None
                and self._rule_appears("I_RR_FIRE", "I_FIRE", "RES_FIRE")
                and hasattr(runner_rt, "C_SAFE_AREA")
                and (page, "C_SAFE_AREA") not in stuck_set
            ):
                return _pick("C_SAFE_AREA", "ryou_toppa_close_fire_popup")
        if self.task == "HeroTest" and self._rule_appears("I_REAL_MONEY"):
            for ht_cancel in ("I_UI_CANCEL", "I_RED_CLOSE", "I_UI_BACK_RED", "I_CLOSE_RED"):
                if (page, ht_cancel) not in stuck_set and self._rule_appears(ht_cancel):
                    return _pick(ht_cancel, "hero_test_close_purchase_modal")
        if self.task == "Exploration":
            if self._rule_appears("I_GI_SURE") and (page, "I_GI_SURE") not in stuck_set:
                if page == "page_battle_team" or self._rule_appears("I_BACK_YELLOW", "I_GI_EMOJI_1", "I_GI_EMOJI_2"):
                    return _pick("I_GI_SURE", "exploration_exit_room_confirm")
                if self._rule_appears("I_GI_CANCEL") and (page, "I_GI_CANCEL") not in stuck_set:
                    return _pick("I_GI_CANCEL", "exploration_dismiss_reinvite")
            if page == "page_battle_team":
                for room_back in ("I_BACK_YELLOW", "I_UI_BACK_YELLOW", "I_GR_BACK_YELLOW"):
                    if (page, room_back) not in stuck_set and self._rule_appears(room_back):
                        return _pick(room_back, "exploration_exit_room")
            if page == "page_exp_settings":
                for set_exit in ("I_E_SURE_BUTTON", "I_RED_CLOSE", "I_UI_BACK_YELLOW"):
                    if (page, set_exit) not in stuck_set and self._rule_appears(set_exit):
                        return _pick(set_exit, "exploration_exit_settings")
        if self.task == "VersionActivity" and page != "page_main":
            runner_va = getattr(self.live, "runner", None)
            if runner_va is not None:
                va_cr_info = self._va_analyze_frame(runner_va)
                if va_cr_info.get("purchase_or_insufficient"):
                    c_box = va_cr_info.get("cancel_box")
                    if c_box is not None and (page, "C_VA_CANCEL_PURCHASE") not in stuck_set:
                        self._wq_ensure_click_rule(runner_va, "C_VA_CANCEL_PURCHASE", c_box)
                        return _pick("C_VA_CANCEL_PURCHASE", "version_activity_cancel_purchase")
                    for c_btn in ("I_UI_CANCEL", "I_UI_BACK_RED", "I_RED_CLOSE"):
                        if (page, c_btn) not in stuck_set and self._rule_appears(c_btn):
                            return _pick(c_btn, "version_activity_close_purchase")
                if page == "page_version_activity_event" and (page, "C_VA_EVENT_CLOSE") not in stuck_set:
                    self._wq_ensure_click_rule(runner_va, "C_VA_EVENT_CLOSE", (1208, 78, 32, 30))
                    return _pick("C_VA_EVENT_CLOSE", "version_activity_close_event_modal")
                if page in (
                    "page_version_activity_explore",
                    "page_version_activity_trial",
                    "page_version_activity_map",
                    "page_version_activity_hub",
                    "page_act_list",
                ):
                    if (page, "I_UI_BACK_YELLOW") not in stuck_set and self._rule_appears("I_UI_BACK_YELLOW"):
                        return _pick("I_UI_BACK_YELLOW", "version_activity_back_yellow")
                    if (page, "C_VA_TOPLEFT_BACK") not in stuck_set:
                        self._wq_ensure_click_rule(runner_va, "C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                        return _pick("C_VA_TOPLEFT_BACK", "version_activity_back_topleft")
        modal_close_names = (
            "I_E_EXIT_CONFIRM",
            "I_ST_GREED_CLOSE",
            "I_CM_CLOSE",
            "I_CLOSE_LUCK_RED",
            "I_AB_CLOSE_RED",
            "I_ITACHI_SHOP_CLOSE",
            "I_DE_SHEET_CLOSE",
            "I_LETTER_CLOSE",
            "I_RYOU_DOKAN_DOKAN_INFO_CLOSE",
            "I_RED_CLOSE",
            "I_BCMJ_RESET_CLOSE",
            "I_HCLOSE_RED",
            "I_PLANT_TREE_CLOSE",
            "I_STONE_CLOSE",
            "I_GB_CLOSE_RED",
            "I_AD_CLOSE_RED",
            "I_ACTIVITY_GENERAL_CLOSE_RED",
            "I_PAPER_DOLL_CLOSE",
            "I_CLOSE_RED",
        )
        for modal_name in modal_close_names:
            if (page, modal_name) not in stuck_set and self._rule_appears(modal_name):
                return _pick(modal_name, "modal_close")

        # 2. 按 OAS 页面图最短路径走向 page_main
        if page:
            back_route = shortest_page_route(page, ["page_main"], self.oas_repo)
            if back_route:
                nav_asset = back_route[0]["asset"]
                if (page, nav_asset) not in stuck_set and self._rule_appears(nav_asset):
                    return _pick(nav_asset, f"oas_route:{nav_asset}")

        # 3. 兜底：点当前帧可见的安全返回按钮（若某按钮在当前页连续无变化则自动跳过换下一个）
        #    注意：I_WT_TF_GOTO_MAIN 仅在每周琐事摸鱼页置顶；其他任务必须优先尝试标准返回键（黄/蓝/红叉等），
        #    仅当全部标准返回键都不可见时才兜底，防止在悬赏详情/协同弹窗等页面误匹配左上角图标卡死。
        is_touch_fish = (self.task == "WeeklyTrifles" or self._rule_appears("I_CHECK_TOUCH_FISH", "I_WT_SAVE_ALL"))
        std_back_candidates = (
            "I_TOWN_GOTO_MAIN",
            "I_EXPLORATION_TO_MAIN",
            "I_UI_BACK_YELLOW",
            "UI_UI_BACK_YELLOW",
            "I_BACK_DAILY",
            "I_DT_COURTYARD_BACK",
            "I_GR_BACK_YELLOW",
            "I_UI_BACK_BLUE",
            "UI_UI_BACK_BLUE",
            "I_BACK_BLUE",
            "I_UI_BACK_RED",
            "UI_UI_BACK_RED",
            "I_UI_BACK_CIRCLE",
            "I_BACK_BROWN",
            "I_GBB_BACK",
            "I_BACK",
        )
        back_candidates = (
            (("I_WT_TF_GOTO_MAIN",) + std_back_candidates)
            if is_touch_fish
            else (std_back_candidates + ("I_WT_TF_GOTO_MAIN",))
        )
        for back_name in back_candidates:
            if (page, back_name) not in stuck_set and self._rule_appears(back_name):
                return _pick(back_name, f"safe_back:{back_name}")

        # 若全部候选都曾被标记无变化，放开重试一次以防瞬态漏检
        for back_name in modal_close_names + back_candidates:
            if self._rule_appears(back_name):
                return _pick(back_name, f"safe_back_retry:{back_name}")

        # 未找到安全返回控件时绝不让小模型重新进任务，也绝不把切页/按钮发光过渡帧误判为 abstain 丢掉真实 trigger_reason
        # （回归：2026-12-11 7393de07 / b7d9c3df 在 page_town 点完 I_TOWN_GOTO_MAIN 后路牌高亮遮挡模板导致误报 abstain）
        self._cr.steps += 1
        runner_cr = getattr(self.live, "runner", None)
        if getattr(getattr(runner_cr, "device", None), "image", None) is not None:
            time.sleep(0.5)
        return None, 1.0, "courtyard_return_wait_transition"

    def _handle_area_boss_lifecycle(self, state, page: Optional[str]) -> Optional[tuple[str, float, str]]:
        """驱动地域鬼王从选王开战、战后结算验收、关闭详情到逐级返回庭院的完整闭环。"""
        if self.task != "AreaBoss" or self.live is None or getattr(self.live, "runner", None) is None:
            return None

        runner = self.live.runner
        target_bosses, use_collect = self._ab_read_boss_config()
        self._ab.target_bosses = target_bosses
        self._ab_sync_prev_action(state, page)

        # 0. 地域鬼王结算后偶发进入阵容分享页（page_area_boss_share）：点击左上角蓝色返回键退回鬼王详情，
        #    避免因无离散规则连续 8 轮 teacher_abstain 卡死（回归：2026-12-13 5876bb2e）。
        if page == "page_area_boss_share":
            if self._rule_appears("I_AREA_SHARE_BACK"):
                self._unban_labels("click:I_AREA_SHARE_BACK")
                self._clear_device_click_history()
                self._recent_actions.append("click:I_AREA_SHARE_BACK")
                return "click:I_AREA_SHARE_BACK", 0.96, "area_boss_leave_share"
            try:
                from module.atom.click import RuleClick
                if not hasattr(runner, "AREA_SHARE_RETURN_ONCE"):
                    setattr(
                        runner,
                        "AREA_SHARE_RETURN_ONCE",
                        RuleClick(roi_front=(35, 35, 44, 44), roi_back=(35, 35, 44, 44), name="AREA_SHARE_RETURN_ONCE"),
                    )
            except Exception:
                pass
            self._unban_labels("click:AREA_SHARE_RETURN_ONCE")
            self._clear_device_click_history()
            self._recent_actions.append("click:AREA_SHARE_RETURN_ONCE")
            return "click:AREA_SHARE_RETURN_ONCE", 0.96, "area_boss_leave_share"

        detail_open = (
            self._rule_appears("I_AB_CLOSE_RED")
            or page == "page_area_boss_detail"
            or (page == "page_area_boss" and self._rule_appears("I_FIRE") and not self._rule_appears("I_AB_FILTER_OPENED"))
        )
        on_ab_scene = (
            page in ("page_area_boss", "page_area_boss_detail")
            or detail_open
            or self._rule_appears("I_CHECK_AREA_BOSS", "I_AB_FILTER_OPENED", "I_FILTER")
        )
        was_entered_area_boss = bool(self._ab.entered_area_boss)
        if on_ab_scene:
            self._ab.entered_area_boss = True
            self._sync_live_ab_stats()
        elif self._ab.in_active_fight and page == "page_main" and not self._any_battle_or_settlement_visible():
            # 地域鬼王战斗结算后只会落回鬼王详情页，绝不会直接退回庭院；若在庭院看到悬空的 in_active_fight，立刻清零防误算。
            self._ab_reset_active_fight()

        # 1. 战后结算验收：刚从一场鬼王战斗脱离并落回非战斗的地域鬼王详情/主图
        just_settled_detail = False
        if (
            was_entered_area_boss
            and self._ab.in_active_fight
            and page not in ("page_battle_prepare", "page_battle_team", "page_battle", "page_battle_result", "page_reward")
            and not self._any_battle_or_settlement_visible()
            and on_ab_scene
        ):
            rank_obtained = False
            if detail_open and hasattr(runner, "I_AB_GROUP_RANK_NONE"):
                rank_obtained = not self._rule_appears("I_AB_GROUP_RANK_NONE")
            fought_started = self._ab.current_fight_prepare_clicked or self._ab.current_fight_saw_combat
            if (self._ab.current_slot is not None or detail_open) and (
                self._ab.current_fight_saw_win_or_reward or (rank_obtained and fought_started)
            ):
                self._ab.settlement_verified_count += 1
                if self._ab.current_slot:
                    self._ab.slot_outcomes[self._ab.current_slot] = "fought"
                else:
                    self._ab.unassigned_fought_count += 1
                self._sync_live_ab_stats()
                self._emit(
                    type="area_boss_settlement_verified",
                    task=self.task,
                    page=page or "page_area_boss_detail",
                    slot=self._ab.current_slot,
                    settlement_verified=self._ab.settlement_verified_count,
                    target_bosses=target_bosses,
                )
            elif self._ab.current_fight_saw_defeat and self._ab.current_slot:
                self._ab.slot_outcomes[self._ab.current_slot] = "defeated"

            self._ab_reset_active_fight()
            just_settled_detail = detail_open

        self._ab_recompute_challenges_done()

        # 2. 在地域鬼王场景内（详情页 / 筛选列表 / 主地图）
        if on_ab_scene:
            if detail_open:
                # 若打开的是今天已经取得小组排名的鬼王（无 I_AB_GROUP_RANK_NONE），按 OAS 规则直接关详情跳过不重打；
                # 特例：若当日全部前序槽位均已获排名且本轮尚未实际打过任何鬼王（settlement_verified_count == 0），
                # 在最后一个目标槽位（且 I_FIRE 可点、未报错）保留实战 1 场以完成真实战斗+结算页+回庭院闭环验收。
                last_target_slot = _AreaBossLifecycle.SLOTS[
                    max(0, min(target_bosses, len(_AreaBossLifecycle.SLOTS)) - 1)
                ]
                force_verify_fight = (
                    self._ab.settlement_verified_count == 0
                    and self._ab.unassigned_fought_count == 0
                    and self._ab.current_slot == last_target_slot
                    and (target_bosses == 1 or self._ab.already_ranked_count >= target_bosses - 1)
                    and self._rule_appears("I_FIRE", "RES_FIRE", "GI_FIRE")
                    and not bool(getattr(self.live, "_ab_invalid_fire", False))
                )
                if (
                    not just_settled_detail
                    and not force_verify_fight
                    and hasattr(runner, "I_AB_GROUP_RANK_NONE")
                    and self._rule_appears("I_AB_CLOSE_RED")
                    and not self._rule_appears("I_AB_GROUP_RANK_NONE")
                ):
                    slot_key = self._ab.current_slot
                    if slot_key and slot_key not in self._ab.slot_outcomes:
                        if self._ab.unassigned_fought_count > 0:
                            self._ab.unassigned_fought_count -= 1
                            self._ab.slot_outcomes[slot_key] = "fought"
                        else:
                            self._ab.already_ranked_count += 1
                            self._ab.slot_outcomes[slot_key] = "already_ranked"
                    elif not slot_key and self._ab.unassigned_fought_count == 0:
                        self._ab.already_ranked_count += 1
                    self._sync_live_ab_stats()
                    self._ab_recompute_challenges_done()

                should_close_detail = (
                    self._ab.challenges_done
                    or just_settled_detail
                    or bool(self._ab.current_slot and self._ab.current_slot in self._ab.slot_outcomes)
                    or bool(getattr(self.live, "_ab_invalid_fire", False))
                )
                if should_close_detail:
                    close_hit = self._find_visible_rule_label(("I_AB_CLOSE_RED", "RES_AB_CLOSE_RED", "I_UI_BACK_RED"))
                    if close_hit is None and self._rule_appears("I_AB_CLOSE_RED"):
                        self._unban_labels("click:I_AB_CLOSE_RED")
                        close_hit = "click:I_AB_CLOSE_RED"
                    if close_hit:
                        # 置 _ab_invalid_fire=True 让冻结的 LiveRunner._area_boss_should_defer_fire 放行红叉关闭
                        try:
                            self.live._ab_invalid_fire = True
                        except Exception:
                            pass
                        self._unban_labels(close_hit, "click:I_AB_CLOSE_RED", "click:RES_AB_CLOSE_RED")
                        self._recent_actions.append(close_hit)
                        return close_hit, 0.96, "area_boss_close_detail"

                # 详情页尚未挑战：点击挑战按钮进入准备页
                self._unban_labels("click:I_FIRE", "click:RES_FIRE")
                fire_hit = self._find_visible_rule_label(("I_FIRE", "RES_FIRE", "GI_FIRE"))
                if fire_hit:
                    try:
                        self.live._ab_invalid_fire = False
                    except Exception:
                        pass
                    self._ab.in_active_fight = True
                    self._ab.current_fight_prepare_clicked = False
                    self._ab.current_fight_saw_combat = False
                    self._ab.current_fight_saw_win_or_reward = False
                    self._ab.current_fight_saw_defeat = False
                    self._recent_actions.append(fire_hit)
                    return fire_hit, 0.96, "area_boss_fire"

            # 详情已关闭：若鬼王目标数已达成，立即退出地域鬼王返回探索/庭院
            if self._ab.challenges_done:
                leave_act = self._ab_leave_area_boss_map()
                if leave_act is not None:
                    return leave_act

            # 鬼王目标尚未打满：打开筛选 -> 切换热门/收藏 -> 选择可用槽位
            filter_open = self._rule_appears("I_AB_FILTER_OPENED")
            if filter_open:
                if (
                    use_collect
                    and hasattr(runner, "I_AB_FILTER_TITLE_COLLECTION")
                    and not self._rule_appears("I_AB_FILTER_TITLE_COLLECTION")
                    and hasattr(runner, "C_AB_COLLECTION_BTN")
                ):
                    self._recent_actions.append("click:C_AB_COLLECTION_BTN")
                    return "click:C_AB_COLLECTION_BTN", 0.94, "area_boss_select_tab"
                if (
                    not use_collect
                    and self._rule_appears("I_AB_FILTER_TITLE_REWARD")
                    and hasattr(runner, "C_AB_FAMOUS_BTN")
                ):
                    self._recent_actions.append("click:C_AB_FAMOUS_BTN")
                    return "click:C_AB_FAMOUS_BTN", 0.94, "area_boss_select_tab"

                for slot in _AreaBossLifecycle.SLOTS[:target_bosses]:
                    if slot in self._ab.slot_outcomes:
                        continue
                    if self._ab_slot_greyed_out(slot):
                        self._ab.unavailable_slots.add(slot)
                        self._ab.slot_outcomes[slot] = "unavailable"
                        self._sync_live_ab_stats()
                        continue
                    if self._rule_appears(slot):
                        self._ab.current_slot = slot
                        self._ab.slot_fire_attempts = 0
                        try:
                            self.live._ab_invalid_fire = False
                        except Exception:
                            pass
                        lab = f"click:{slot}"
                        self._unban_labels(lab)
                        self._recent_actions.append(lab)
                        return lab, 0.95, "area_boss_select_boss"

                if self._ab_recompute_challenges_done():
                    leave_act = self._ab_leave_area_boss_map()
                    if leave_act is not None:
                        return leave_act

                if (
                    not use_collect
                    and hasattr(runner, "I_AB_FILTER_TITLE_FAMOUS")
                    and not self._rule_appears("I_AB_FILTER_TITLE_FAMOUS")
                    and hasattr(runner, "C_AB_FAMOUS_BTN")
                ):
                    self._recent_actions.append("click:C_AB_FAMOUS_BTN")
                    return "click:C_AB_FAMOUS_BTN", 0.94, "area_boss_select_tab"

            else:
                # 兼容直接暴露 I_BATTLE_1（无筛选头）的场景，否则先点右上角筛选按钮 I_FILTER
                if not self._rule_appears("I_FILTER"):
                    for slot in _AreaBossLifecycle.SLOTS[:target_bosses]:
                        if slot not in self._ab.slot_outcomes and self._rule_appears(slot):
                            self._ab.current_slot = slot
                            self._ab.slot_fire_attempts = 0
                            lab = f"click:{slot}"
                            self._unban_labels(lab)
                            self._recent_actions.append(lab)
                            return lab, 0.95, "area_boss_select_boss"
                if self._rule_appears("I_FILTER"):
                    self._unban_labels("click:I_FILTER", "click:RES_FILTER")
                    self._recent_actions.append("click:I_FILTER")
                    return "click:I_FILTER", 0.95, "area_boss_open_filter"

        # 3. 鬼王挑战已完成且已离开地域鬼王页：沿探索等中间页一路返回庭院（严禁小模型重新进探索/鬼王）
        if self._ab.challenges_done:
            if page == "page_main":
                self._check_area_boss_courtyard_completion("page_main")
                return None, 1.0, "area_boss_at_courtyard"

            exit_confirm = self._find_visible_rule_label(("I_E_EXIT_CONFIRM",))
            if exit_confirm:
                self._recent_actions.append(exit_confirm)
                return exit_confirm, 0.96, "area_boss_return_courtyard"

            if page:
                back_route = shortest_page_route(page, ["page_main"], self.oas_repo)
                if back_route:
                    nav_asset = back_route[0]["asset"]
                    if self._rule_appears(nav_asset):
                        lab = f"click:{nav_asset}"
                        self._unban_labels(lab)
                        self._recent_actions.append(lab)
                        self._emit(type="area_boss_return", task=self.task, page=page,
                                   via=nav_asset, selected=lab)
                        return lab, 0.96, "area_boss_return_courtyard"

            for back_name in (
                "I_UI_BACK_YELLOW",
                "I_UI_BACK_BLUE",
                "I_BACK_BLUE",
                "I_UI_BACK_RED",
                "I_UI_BACK_CIRCLE",
                "I_TOWN_GOTO_MAIN",
            ):
                if self._rule_appears(back_name):
                    lab = f"click:{back_name}"
                    self._unban_labels(lab)
                    self._recent_actions.append(lab)
                    self._emit(type="area_boss_return", task=self.task, page=page,
                               via=back_name, selected=lab)
                    return lab, 0.96, "area_boss_return_courtyard"

        return None

    def _oas_task_cfg(self):
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        cfg = getattr(runner, "config", None)
        if cfg is None:
            return None
        root = getattr(cfg, "model", cfg)
        s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", str(self.task or "").strip())
        task_key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
        return getattr(root, task_key, None)

    def _oas_cfg_str(self, section: str, field: str, default: str = "") -> str:
        tcfg = self._oas_task_cfg()
        sec = getattr(tcfg, section, None) if tcfg is not None else None
        val = getattr(sec, field, None) if sec is not None else None
        if val is None:
            return default
        raw = getattr(val, "value", val)
        s = str(raw).strip()
        return s if s else default

    def _oas_cfg_bool(self, section: str, field: str, default: Optional[bool] = None) -> Optional[bool]:
        tcfg = self._oas_task_cfg()
        sec = getattr(tcfg, section, None) if tcfg is not None else None
        if sec is None or not hasattr(sec, field):
            return default
        val = getattr(sec, field)
        if val is None:
            return default
        return bool(val)

    def _select_oas_layer_once(self, runner, layer: str, key: str) -> bool:
        """Select a configured OAS dungeon layer (e.g. 神罚/悲鸣/拾层/叁层) via L_LAYER_LIST once."""
        if not layer:
            return False
        done = getattr(self, "_selected_oas_layers", None)
        if done is None:
            done = set()
            self._selected_oas_layers = done
        if key in done:
            return False
        layer_list = getattr(runner, "L_LAYER_LIST", None)
        list_find = getattr(runner, "list_find", None)
        dev = getattr(runner, "device", None)
        if layer_list is None or not callable(list_find) or dev is None or not callable(getattr(dev, "click", None)):
            return False
        done.add(key)
        try:
            pos = list_find(layer_list, layer)
            if pos:
                dev.click(x=pos[0], y=pos[1])
                self._emit(type="oas_stage_selected", task=self.task, stage=layer, key=key)
                if callable(getattr(runner, "screenshot", None)):
                    time.sleep(0.25)
                    runner.screenshot()
                return True
        except Exception:
            pass
        return False

    def _sync_team_lock_once(
        self,
        runner,
        lock_rule: str,
        unlock_rule: str,
        *,
        battle_section: str = "general_battle_config",
        key: str = "lock",
    ) -> Optional[str]:
        """Respect OAS general_battle_config.lock_team_enable if configured and toggle icon is visible."""
        want_lock = self._oas_cfg_bool(battle_section, "lock_team_enable", default=None)
        if want_lock is None:
            return None
        synced = getattr(self, "_synced_team_locks", None)
        if synced is None:
            synced = set()
            self._synced_team_locks = synced
        if key in synced:
            return None
        if want_lock and self._rule_appears(unlock_rule):
            synced.add(key)
            return f"click:{unlock_rule}"
        if (not want_lock) and self._rule_appears(lock_rule):
            synced.add(key)
            return f"click:{lock_rule}"
        synced.add(key)
        return None

    # ---- SoulsTidy (御魂整理) OAS 确定性闭环辅助 ----

    @staticmethod
    def _souls_feed_identity(runner) -> int:
        """Exact OAS feeding confirmation modal detector (returns 0..3; 3 = exact match)."""
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is None or getattr(img, "shape", None) != (720, 1280, 3):
            return 0
        try:
            from tasks.SoulsTidy.feed_modal import feed_identity
            return int(feed_identity(img) or 0)
        except Exception:
            return 0

    def _souls_feed_modal_state(self, runner) -> str:
        """Classify feeding confirmation foreground without blindly confirming unknown dialogs."""
        fid = self._souls_feed_identity(runner)
        if fid == 3:
            return "exact"
        if fid > 0:
            return "incomplete"
        if self._st_feed_sent and self._rule_appears("I_UI_CONFIRM"):
            img = getattr(getattr(runner, "device", None), "image", None)
            if img is not None and getattr(img, "ndim", 0) == 3:
                try:
                    from module.atom.ocr import RuleOcr
                    q_ocr = getattr(self, "_st_feed_question_ocr", None)
                    if q_ocr is None:
                        q_ocr = RuleOcr(
                            roi=(430, 250, 420, 105),
                            area=(430, 250, 420, 105),
                            mode="Single",
                            method="Default",
                            keyword="",
                            name="st_feed_question",
                        )
                        self._st_feed_question_ocr = q_ocr
                    txt = str(q_ocr.ocr(img) or "")
                    if "吞噬" in txt and any(k in txt for k in ("弃置", "进食习惯", "御魂")):
                        return "ocr_verified"
                except Exception:
                    pass
            return "unknown_confirm"
        return "none"

    @staticmethod
    def _souls_ensure_click_rule(runner, attr_name: str, box: tuple[int, int, int, int]) -> str:
        if runner is not None and not hasattr(runner, attr_name):
            try:
                from module.atom.click import RuleClick
                setattr(runner, attr_name, RuleClick(roi_front=box, roi_back=box, name=attr_name.lower()))
            except Exception:
                pass
        return f"click:{attr_name}"

    @staticmethod
    def _souls_close_habits_box(runner) -> Optional[tuple[int, int, int, int]]:
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is None or getattr(img, "shape", None) != (720, 1280, 3):
            return None
        try:
            from tasks.SoulsTidy.feeding_ui import recognize_feeding_ui
            scene = recognize_feeding_ui(img)
            if getattr(scene, "phase", None) == "feeding_habits":
                for tgt in (getattr(scene, "targets", None) or ()):
                    if getattr(tgt, "key", None) == "close_habits":
                        b = getattr(tgt, "bounds", None)
                        if b and len(b) == 4:
                            return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        except Exception:
            pass
        return None

    def _souls_bongna_entry_action(self, runner) -> Optional[str]:
        """Match OAS I_ST_BONGNA (default threshold first, then threshold=0.6 per script_task.py:180)."""
        if self._rule_appears("I_ST_BONGNA"):
            return "click:I_ST_BONGNA"
        rule = getattr(runner, "I_ST_BONGNA", None)
        if rule is not None and hasattr(runner, "appear"):
            try:
                if runner.appear(rule, threshold=0.6):
                    roi = getattr(rule, "roi_front", None) or (1154, 202, 77, 97)
                    box = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
                    return self._souls_ensure_click_rule(runner, "C_ST_BONGNA", box)
            except Exception:
                pass
        return None

    @staticmethod
    def _souls_ocr_match(runner, rule_name: str) -> bool:
        rule = getattr(runner, rule_name, None) if runner is not None else None
        if rule is None:
            return False
        try:
            if hasattr(runner, "ocr_appear"):
                return bool(runner.ocr_appear(rule))
        except Exception:
            pass
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None or not hasattr(rule, "ocr"):
            return False
        try:
            res = rule.ocr(img)
            kw = str(getattr(rule, "keyword", "") or "").strip()
            if isinstance(res, tuple):
                return res != (0, 0, 0, 0)
            txt = str(res or "").strip()
            return bool(txt) and (not kw or kw in txt)
        except Exception:
            return False

    @staticmethod
    def _souls_read_gold(runner) -> Optional[int]:
        rule = getattr(runner, "O_ST_GOLD", None) if runner is not None else None
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if rule is None or img is None or not hasattr(rule, "ocr"):
            return None
        try:
            raw = rule.ocr(img)
            if isinstance(raw, bool):
                return None
            if isinstance(raw, int):
                return raw
            if isinstance(raw, float):
                return int(raw)
            digits = re.sub(r"\D+", "", str(raw or ""))
            return int(digits) if digits else None
        except Exception:
            return None

    def _souls_has_discardable(self, runner) -> bool:
        """Align with OAS SoulsTidy/script_task.py:find_discard_souls."""
        if self._rule_appears("I_ST_SOUL_STACK", "I_ST_SOUL_STACK_1", "I_ST_LEVEL_0"):
            return True
        rule = getattr(runner, "O_ST_FIRST_LEVEL", None) if runner is not None else None
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if rule is not None and img is not None and hasattr(rule, "ocr"):
            try:
                txt = str(rule.ocr(img) or "").strip()
                if txt in ("+0", "古"):
                    return True
            except Exception:
                pass
        return False

    # ---- 通用软时间预算 & 秘闻副本（Secret）多层连打辅助 ----

    def _gr_limits(self, runner=None) -> tuple[int, float]:
        """读取御灵之境（GoryouRealm）的 limit_count 与 limit_time（秒）。"""
        lim_cnt = 30
        lim_sec = 1800.0
        tcfg_gr = self._oas_task_cfg()
        gcfg = getattr(tcfg_gr, "goryou_config", None) if tcfg_gr is not None else None
        if gcfg is None and runner is not None:
            try:
                cfg_obj = getattr(runner, "config", None)
                gr_root = getattr(cfg_obj, "goryou_realm", None) or getattr(
                    getattr(cfg_obj, "model", None), "goryou_realm", None
                )
                gcfg = getattr(gr_root, "goryou_config", None)
            except Exception:
                gcfg = None
        if gcfg is not None:
            raw_cnt = getattr(gcfg, "limit_count", None)
            if raw_cnt is not None:
                try:
                    lim_cnt = max(1, int(raw_cnt))
                except (TypeError, ValueError):
                    pass
            raw_t = getattr(gcfg, "limit_time", None)
            if raw_t is not None:
                try:
                    if hasattr(raw_t, "hour") and hasattr(raw_t, "minute"):
                        sec_v = (
                            int(raw_t.hour) * 3600
                            + int(raw_t.minute) * 60
                            + int(getattr(raw_t, "second", 0))
                        )
                        if sec_v > 0:
                            lim_sec = float(sec_v)
                    elif isinstance(raw_t, str) and ":" in raw_t:
                        parts = [int(p) for p in raw_t.strip().split(":")]
                        if len(parts) == 3:
                            sec_v = parts[0] * 3600 + parts[1] * 60 + parts[2]
                            if sec_v > 0:
                                lim_sec = float(sec_v)
                except (TypeError, ValueError):
                    pass
        return lim_cnt, lim_sec

    def _ht_limits(self, runner=None) -> tuple[int, float]:
        """读取英杰试炼（HeroTest）的 limit_count 与 limit_time（秒）。"""
        lim_cnt = 100
        lim_sec = 1800.0
        tcfg_ht = self._oas_task_cfg()
        hcfg = getattr(tcfg_ht, "herotest", None) if tcfg_ht is not None else None
        if hcfg is None and runner is not None:
            try:
                cfg_obj = getattr(runner, "config", None)
                ht_root = getattr(cfg_obj, "hero_test", None) or getattr(
                    getattr(cfg_obj, "model", None), "hero_test", None
                )
                hcfg = getattr(ht_root, "herotest", None)
            except Exception:
                hcfg = None
        if hcfg is not None:
            raw_cnt = getattr(hcfg, "limit_count", None)
            if raw_cnt is not None:
                try:
                    lim_cnt = max(1, int(raw_cnt))
                except (TypeError, ValueError):
                    pass
            raw_t = getattr(hcfg, "limit_time", None)
            if raw_t is not None:
                try:
                    if hasattr(raw_t, "hour") and hasattr(raw_t, "minute"):
                        sec_v = (
                            int(raw_t.hour) * 3600
                            + int(raw_t.minute) * 60
                            + int(getattr(raw_t, "second", 0))
                        )
                        if sec_v > 0:
                            lim_sec = float(sec_v)
                    elif isinstance(raw_t, str) and ":" in raw_t:
                        parts = [int(p) for p in raw_t.strip().split(":")]
                        if len(parts) == 3:
                            sec_v = parts[0] * 3600 + parts[1] * 60 + parts[2]
                            if sec_v > 0:
                                lim_sec = float(sec_v)
                except (TypeError, ValueError):
                    pass
        return lim_cnt, lim_sec

    def _effective_time_budget_s(self) -> float:
        """返回与 isolated_model 硬超时匹配的软返庭院时间预算（留足非战斗页回庭院缓冲）。"""
        if self.task == "Chess":
            return min(self.time_budget_s, 340.0)
        if self._time_budget_explicit:
            return self.time_budget_s
        if self.task == "Secret":
            return max(self.time_budget_s, 1320.0)
        if self.task == "WantedQuests":
            return max(self.time_budget_s, 1020.0)
        if self.task == "Duel":
            return max(self.time_budget_s, 600.0)
        if self.task == "RyouToppa":
            return max(self.time_budget_s, 600.0)
        if self.task == "RealmRaid":
            return max(self.time_budget_s, 1080.0)
        if self.task == "HeroTest":
            runner_ht = getattr(self.live, "runner", None) if self.live is not None else None
            _, ht_lim_s = self._ht_limits(runner_ht)
            return max(self.time_budget_s, min(7200.0, max(1080.0, float(ht_lim_s) + 60.0)))
        if self.task == "DraftDuel":
            return max(self.time_budget_s, 1500.0)
        if self.task in ("Nian", "DemonEncounter", "Hunt"):
            return max(self.time_budget_s, 620.0)
        if self.task == "Exploration":
            runner_exp = getattr(self.live, "runner", None) if self.live is not None else None
            _, lim_s = self._exp_limits(runner_exp)
            return max(self.time_budget_s, min(3300.0, max(1080.0, float(lim_s) + 60.0)))
        if self.task == "VersionActivity":
            runner_va = getattr(self.live, "runner", None) if self.live is not None else None
            _, _, _, va_lim_s = self._va_config(runner_va)
            return max(self.time_budget_s, min(7000.0, max(1680.0, float(va_lim_s) + 60.0)))
        if self.task == "GoryouRealm":
            runner_gr = getattr(self.live, "runner", None) if self.live is not None else None
            _, gr_lim_s = self._gr_limits(runner_gr)
            return max(self.time_budget_s, min(10800.0, max(1080.0, float(gr_lim_s) + 60.0)))
        if self.task in ("OtherWorldTwilight", "TrueOrochi"):
            return max(self.time_budget_s, 1320.0)
        return self.time_budget_s

    # ---- 版本活动（VersionActivity：倚梦飞行 -> 绮想之夜探索 / 安可合战战斗）辅助 ----

    def _va_config(self, runner) -> tuple[list[str], int, int, float]:
        """读取用户配置的玩法顺序、探索（绮想之夜）/ 战斗（安可合战）次数上限与运行时间上限（秒）。"""
        modes: list[str] = ["card_realm", "prison_trial"]
        card_limit = 100
        trial_limit = 50
        limit_sec = 5400.0
        try:
            cfg = getattr(runner, "config", None) if runner is not None else None
            va_root = getattr(cfg, "version_activity", None) or getattr(getattr(cfg, "model", None), "version_activity", None)
            va_cfg = getattr(va_root, "version_activity_config", None)
            if va_cfg is not None:
                raw_card = getattr(va_cfg, "card_realm_limit", None)
                if raw_card is not None:
                    card_limit = max(0, int(raw_card))
                raw_trial = getattr(va_cfg, "prison_trial_limit", None)
                if raw_trial is not None:
                    trial_limit = max(0, int(raw_trial))
                ordered = getattr(va_cfg, "ordered_modes", None)
                if ordered is not None:
                    modes = list(ordered)
                else:
                    raw_modes = getattr(va_cfg, "play_modes", None)
                    if raw_modes is not None:
                        sel = {str(getattr(m, "value", m)) for m in raw_modes}
                        modes = []
                        if (sel & {"绮想之夜", "綺想之夜", "探索", "牌中幻境", "card_realm", "explore"}) and card_limit > 0:
                            modes.append("card_realm")
                        if (sel & {"安可合战", "战斗", "罪狱试炼", "prison_trial", "battle"}) and trial_limit > 0:
                            modes.append("prison_trial")
                lim_s_prop = getattr(va_cfg, "limit_time_seconds", None)
                if lim_s_prop is not None and float(lim_s_prop) > 0:
                    limit_sec = float(lim_s_prop)
                else:
                    lt = getattr(va_cfg, "limit_time", None)
                    if lt is not None and hasattr(lt, "hour"):
                        sec = int(lt.hour) * 3600 + int(lt.minute) * 60 + int(lt.second)
                        if sec > 0:
                            limit_sec = float(sec)
        except Exception:
            pass
        return modes, card_limit, trial_limit, limit_sec

    def _va_analyze_frame(self, runner) -> dict[str, Any]:
        """对当前帧运行版本活动 OCR/视觉解析（单帧缓存，避免同一帧重复 OCR）。"""
        empty: dict[str, Any] = {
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
            "items": [],
        }
        if runner is None:
            return empty
        dev = getattr(runner, "device", None)
        img = getattr(dev, "image", None) if dev is not None else None
        mock_items = getattr(runner, "_va_ocr_items", None)
        if img is None and mock_items is None:
            return empty
        frame_id = getattr(dev, "image_frame_id", None) if dev is not None else None
        img_sig = None
        if img is not None:
            try:
                img_sig = img[::64, ::64, 0].tobytes()
            except Exception:
                img_sig = None
        cache_key = (
            id(img) if img is not None else None,
            frame_id,
            getattr(img, "shape", None) if img is not None else None,
            img_sig,
            id(mock_items) if mock_items is not None else None,
        )
        if self._va_frame_cache is not None and self._va_frame_cache[0] == cache_key:
            return self._va_frame_cache[1]
        try:
            oas_root = str(resolve_oas_root(self.oas_repo))
            if oas_root not in sys.path:
                sys.path.append(oas_root)
            from tasks.VersionActivity.recognizer import analyze_version_activity_frame

            info = analyze_version_activity_frame(
                img,
                ocr_items=mock_items,
                input_color="rgb",
            )
        except Exception:
            info = empty
        self._va_frame_cache = (cache_key, info)
        return info

    # ---- 探索（Exploration）章节解析、定向翻页选章、加成与组队邀请辅助 ----

    _EXP_CHAPTER_CN_MAP: tuple[tuple[str, int], ...] = (
        ("二十八", 28), ("二十七", 27), ("二十六", 26), ("二十五", 25),
        ("二十四", 24), ("二十三", 23), ("二十二", 22), ("二十一", 21),
        ("二十", 20), ("十九", 19), ("十八", 18), ("十七", 17),
        ("十六", 16), ("十五", 15), ("十四", 14), ("十三", 13),
        ("十二", 12), ("十一", 11), ("十", 10),
        ("九", 9), ("八", 8), ("七", 7), ("六", 6), ("五", 5),
        ("四", 4), ("三", 3), ("二", 2), ("一", 1),
    )
    _EXP_CHAPTER_LABELS: dict[int, str] = {
        num: f"第{cn}章" for cn, num in _EXP_CHAPTER_CN_MAP
    }
    _EXP_BAD_BANNER_KEYWORDS: tuple[str, ...] = (
        "英杰", "试炼", "番外", "御魂", "觉醒", "秘闻", "地域", "突破", "委派", "契灵", "六道", "妖气",
    )

    @classmethod
    def _canonical_exploration_chapter(cls, num: int) -> str:
        return cls._EXP_CHAPTER_LABELS.get(int(num), f"第{num}章")

    @classmethod
    def _parse_exploration_chapter_num(cls, text: object, *, allow_bare_number: bool = False) -> Optional[int]:
        """将探索章节文本归一化为 1~28 整数章节号，自动剔除非章节活动横幅与空格/OCR误字。"""
        if text is None:
            return None
        raw = str(getattr(text, "value", text) or "").strip()
        if not raw:
            return None
        if any(bad in raw for bad in cls._EXP_BAD_BANNER_KEYWORDS):
            return None
        clean = re.sub(r"[\s\u3000·・:：\-_「」【】\[\]()（）]+", "", raw)
        if not clean:
            return None
        # 1) 优先匹配「第<中文数字>[章/草/童/彰/早]」或「第<中文数字>」
        m_cn = re.search(r"第([一二三四五六七八九十廿]{1,3})(?:[章草童彰早]|$)", clean)
        if m_cn:
            tok = m_cn.group(1).replace("廿", "二十")
            for cn, num in cls._EXP_CHAPTER_CN_MAP:
                if tok == cn:
                    return num
        # 2) 匹配「第<阿拉伯数字>章」或「<阿拉伯数字>章」
        m_dig = re.search(r"第?(\d{1,2})[章草童彰早]", clean)
        if m_dig:
            val = int(m_dig.group(1))
            if 1 <= val <= 28:
                return val
        m_dig2 = re.search(r"第(\d{1,2})(?:$|[^\d])", clean)
        if m_dig2:
            val = int(m_dig2.group(1))
            if 1 <= val <= 28:
                return val
        # 3) 兼容 OCR 偶发漏「第」但保留完整「十八章」「二十八章」
        for cn, num in cls._EXP_CHAPTER_CN_MAP:
            if f"{cn}章" in clean:
                return num
        if allow_bare_number:
            if clean.isdigit():
                val = int(clean)
                if 1 <= val <= 28:
                    return val
            for cn, num in cls._EXP_CHAPTER_CN_MAP:
                if clean == cn:
                    return num
        return None

    @staticmethod
    def _exp_get_config(runner) -> tuple[object, object, object]:
        cfg = getattr(runner, "config", None) if runner is not None else None
        if cfg is None:
            return None, None, None
        exp_root = getattr(cfg, "exploration", None)
        if exp_root is None:
            model = getattr(cfg, "model", None)
            if model is not None:
                exp_root = getattr(model, "exploration", None)
        if exp_root is None:
            return None, None, None
        return (
            exp_root,
            getattr(exp_root, "exploration_config", None),
            getattr(exp_root, "invite_config", None),
        )

    def _exp_target_chapter(self, runner) -> tuple[Optional[int], str]:
        _, exp_cfg, _ = self._exp_get_config(runner)
        if exp_cfg is None:
            return None, ""
        lvl = getattr(exp_cfg, "exploration_level", None)
        if lvl is None:
            return None, ""
        raw_val = str(getattr(lvl, "value", lvl) or "").strip()
        num = self._parse_exploration_chapter_num(raw_val, allow_bare_number=True)
        if num is not None:
            return num, self._canonical_exploration_chapter(num)
        return None, raw_val

    def _exp_user_status(self, runner) -> str:
        _, exp_cfg, _ = self._exp_get_config(runner)
        if exp_cfg is None:
            return "alone"
        raw = getattr(exp_cfg, "user_status", None)
        val = str(getattr(raw, "value", raw) or "alone").strip().lower()
        return val if val in ("alone", "leader", "member") else "alone"

    def _exp_limits(self, runner) -> tuple[int, float]:
        _, exp_cfg, _ = self._exp_get_config(runner)
        minions_cnt = 30
        limit_sec = 1800.0
        if exp_cfg is not None:
            raw_cnt = getattr(exp_cfg, "minions_cnt", None)
            if raw_cnt is not None:
                try:
                    minions_cnt = max(0, int(raw_cnt))
                except (TypeError, ValueError):
                    minions_cnt = 30
            raw_lt = getattr(exp_cfg, "limit_time", None)
            if raw_lt is not None:
                if hasattr(raw_lt, "hour") and hasattr(raw_lt, "minute") and hasattr(raw_lt, "second"):
                    sec = int(raw_lt.hour) * 3600 + int(raw_lt.minute) * 60 + int(raw_lt.second)
                    if sec > 0:
                        limit_sec = float(sec)
                elif isinstance(raw_lt, str) and ":" in raw_lt:
                    try:
                        pts = [int(p) for p in raw_lt.strip().split(":")]
                        if len(pts) == 3:
                            sec = pts[0] * 3600 + pts[1] * 60 + pts[2]
                            if sec > 0:
                                limit_sec = float(sec)
                    except (TypeError, ValueError):
                        pass
        return minions_cnt, limit_sec

    def _exp_invite_wait_seconds(self, runner) -> float:
        _, _, inv_cfg = self._exp_get_config(runner)
        if inv_cfg is None:
            return 120.0
        wt = getattr(inv_cfg, "wait_time", None)
        if wt is None:
            return 120.0
        if hasattr(wt, "hour") and hasattr(wt, "minute") and hasattr(wt, "second"):
            sec = int(wt.hour) * 3600 + int(wt.minute) * 60 + int(wt.second)
            return float(max(15, sec))
        if isinstance(wt, str) and ":" in wt:
            try:
                pts = [int(p) for p in wt.strip().split(":")]
                if len(pts) == 3:
                    return float(max(15, pts[0] * 3600 + pts[1] * 60 + pts[2]))
            except (TypeError, ValueError):
                pass
        return 120.0

    def _exp_read_entrance_chapter(self, runner) -> Optional[int]:
        """在探索章节入口页（page_exp_entrance）通过左上角章名 OCR 核验实际打开的章节。"""
        dev = getattr(runner, "device", None) if runner is not None else None
        img = getattr(dev, "image", None)
        if (
            img is None
            or getattr(img, "shape", None) != (720, 1280, 3)
            or str(getattr(img, "dtype", "")) != "uint8"
        ):
            return None
        try:
            title_ocr = getattr(self, "_exp_entrance_title_ocr", None)
            if title_ocr is None:
                from module.atom.ocr import RuleOcr
                title_ocr = RuleOcr(
                    roi=(125, 6, 235, 58),
                    area=(125, 6, 235, 58),
                    mode="Single",
                    method="Default",
                    keyword="",
                    name="exp_entrance_chapter_title",
                )
                self._exp_entrance_title_ocr = title_ocr
            txt = str(title_ocr.ocr(img) or "").strip()
            return self._parse_exploration_chapter_num(txt)
        except Exception:
            return None

    def _exp_ensure_buffs_opened(self, runner, page: Optional[str]) -> None:
        """若 model_run_worker 尚未开启加成且当前在庭院，按探索配置自动开启经验/金币加成。"""
        if self._pre_task_buffs_handled or runner is None or page != "page_main":
            return
        self._pre_task_buffs_handled = True
        cfg = getattr(runner, "config", None)
        if cfg is None:
            return
        try:
            from .oas_task_config import resolve_task_buff_plan, apply_task_buffs
            buffs = resolve_task_buff_plan("Exploration", cfg)
        except Exception:
            return
        if not buffs:
            return
        self._emit(type="buff_apply_started", action="open", task="Exploration", buffs=list(buffs))
        res = apply_task_buffs(runner, buffs, is_open=True, goto_main=False)
        self._exp_buffs_opened = list(res.get("applied") or [])
        self._emit(
            type="buff_applied",
            action="open",
            ok=bool(res.get("ok")),
            task="Exploration",
            buffs=list(buffs),
            applied=list(self._exp_buffs_opened),
            failed=list(res.get("failed") or []),
            error=res.get("error"),
        )

    def _exp_ensure_buffs_closed(self, runner) -> None:
        """探索结束回到庭院时关闭本次开启的加成，防止浪费加成时长。"""
        if self._post_task_buffs_closed or not self._exp_buffs_opened or runner is None:
            return
        self._post_task_buffs_closed = True
        buffs = list(self._exp_buffs_opened)
        try:
            from .oas_task_config import apply_task_buffs
            res = apply_task_buffs(runner, buffs, is_open=False, goto_main=False)
            self._emit(
                type="buff_applied",
                action="close",
                ok=bool(res.get("ok")),
                task="Exploration",
                buffs=buffs,
                applied=list(res.get("applied") or []),
                failed=list(res.get("failed") or []),
                error=res.get("error"),
            )
        except Exception:
            pass

    @staticmethod
    def _exp_click_ocr_chapter(r, ocr, raw_text: str, res_obj, chapter_num: int) -> bool:
        """优先走 OAS ocr_appear_click 点击目标章节；重检抖动时退回本次已检出的精确框中心。"""
        ocr_click = getattr(r, "ocr_appear_click", None)
        if callable(ocr_click) and raw_text:
            try:
                ocr.keyword = raw_text
                if ocr_click(ocr, interval=0):
                    return True
            except Exception:
                pass
            finally:
                try:
                    ocr.keyword = ""
                except Exception:
                    pass
        box = getattr(res_obj, "box", None)
        roi = getattr(ocr, "roi", None) or getattr(ocr, "area", None)
        dev = getattr(r, "device", None)
        if box is not None and roi and len(roi) >= 4 and dev is not None and callable(getattr(dev, "click", None)):
            try:
                xs = [float(pt[0]) for pt in box]
                ys = [float(pt[1]) for pt in box]
                if xs and ys:
                    cx = int(round(float(roi[0]) + (min(xs) + max(xs)) / 2.0))
                    cy = int(round(float(roi[1]) + (min(ys) + max(ys)) / 2.0))
                    if 0 <= cx < 1280 and 0 <= cy < 720:
                        return dev.click(x=cx, y=cy, control_name=f"exploration_chapter_{chapter_num}") is not False
            except Exception:
                pass
        return False

    def _exp_swipe_chapter_list(self, r, direction: str, gap: int = 1) -> bool:
        """按方向滑动探索章节列表：direction='up' 找更小章节（如 23->18），'down' 找更大章节（如 18->28）。"""
        dev = getattr(r, "device", None)
        img = getattr(dev, "image", None)
        is_real_img = (
            img is not None
            and getattr(img, "shape", None) == (720, 1280, 3)
            and str(getattr(img, "dtype", "")) == "uint8"
        )
        self._clear_device_click_history()
        self._reset_device_stuck_timer()
        if gap >= 4 and is_real_img and dev is not None and callable(getattr(dev, "swipe", None)):
            try:
                if direction == "up":
                    dev.swipe(p1=(1142, 245), p2=(1142, 495))
                else:
                    dev.swipe(p1=(1142, 505), p2=(1142, 255))
                return True
            except Exception:
                pass
        swipe_attr = "S_SWIPE_LEVEL_UP" if direction == "up" else "S_SWIPE_LEVEL_DOWN"
        swipe_rule = getattr(r, swipe_attr, None)
        if swipe_rule is not None and callable(getattr(r, "swipe", None)):
            try:
                r.swipe(swipe_rule)
                return True
            except Exception:
                pass
        if dev is not None and callable(getattr(dev, "swipe", None)):
            try:
                if direction == "up":
                    dev.swipe(p1=(1142, 328), p2=(1143, 444))
                else:
                    dev.swipe(p1=(1143, 486), p2=(1143, 367))
                return True
            except Exception:
                pass
        return False

    def _exp_select_target_chapter(self, r) -> Optional[str]:
        """在探索地图界面精准查找并点击配置章节，支持定向翻页、折叠展开与主线页签切换，绝不误点错章。"""
        user_status = self._exp_user_status(r)
        target_num, target_label = self._exp_target_chapter(r)

        def _snap():
            try:
                if callable(getattr(r, "screenshot", None)):
                    r.screenshot()
            except Exception:
                pass

        _snap()

        # 已在章节地图内时（非队员）直接点可见战斗按钮
        if user_status != "member":
            for nm in ("I_NORMAL_BATTLE_BUTTON", "I_BOSS_BATTLE_BUTTON", "I_BATTLE_START"):
                rule = getattr(r, nm, None)
                if rule is not None:
                    try:
                        if r.appear(rule):
                            r.click(rule)
                            return nm
                    except Exception:
                        continue

        # 已处于章节入口弹窗时：先核验章节号，单刷点探索，组队交由 page_exp_entrance 建房邀请
        ent_click = getattr(r, "I_E_EXPLORATION_CLICK", None)
        ent_team = getattr(r, "I_EXP_CREATE_TEAM", None)
        in_entrance = False
        try:
            in_entrance = bool(
                (ent_click is not None and r.appear(ent_click))
                or (ent_team is not None and r.appear(ent_team))
            )
        except Exception:
            in_entrance = False
        if in_entrance:
            if target_num is not None:
                opened_num = self._exp_read_entrance_chapter(r)
                if opened_num is not None and opened_num != target_num:
                    back_rule = getattr(r, "I_UI_BACK_YELLOW", None)
                    if back_rule is not None:
                        try:
                            if r.appear(back_rule):
                                r.click(back_rule)
                                return "wrong_chapter_back"
                        except Exception:
                            pass
            if user_status == "alone":
                for nm in ("I_E_EXPLORATION_CLICK", "I_E_EXPLORATION_OPEN", "I_E_SURE_BUTTON"):
                    rule = getattr(r, nm, None)
                    if rule is not None:
                        try:
                            if r.appear(rule):
                                r.click(rule)
                                return nm
                        except Exception:
                            continue
            return None

        # 右侧章节栏被折叠时先展开
        folder_rule = getattr(r, "I_E_OPEN_FOLDER", None)
        if folder_rule is not None:
            try:
                if r.appear(folder_rule):
                    r.click(folder_rule)
                    return "I_E_OPEN_FOLDER"
            except Exception:
                pass

        ocr = getattr(r, "O_E_EXPLORATION_LEVEL_NUMBER", None)
        dev = getattr(r, "device", None)
        if ocr is None or dev is None:
            return None

        def _scan_visible_chapters() -> list[tuple[int, str, object]]:
            parsed: list[tuple[int, str, object]] = []
            try:
                results = ocr.detect_and_ocr(dev.image)
            except Exception:
                results = []
            for res in results or []:
                raw_t = str(getattr(res, "ocr_text", None) or getattr(res, "text", "") or "").strip()
                num = self._parse_exploration_chapter_num(raw_t)
                if num is not None:
                    parsed.append((num, raw_t, res))
            return parsed

        # 情况 B：未配置特定章节（如轻量单元测试）-> 过滤非章节横幅后优先点最高可见章节
        if target_num is None:
            parsed = _scan_visible_chapters()
            for num, raw_t, res_obj in reversed(parsed):
                if self._exp_click_ocr_chapter(r, ocr, raw_t, res_obj, num):
                    return f"chapter:{raw_t}"
            if self._exp_swipe_chapter_list(r, "down", gap=1):
                return "S_SWIPE_LEVEL_DOWN"
            return None

        # 情况 A：明确配置了目标章节（如 第十八章）-> 仅点击目标章，未见时按大小方向定向翻页，绝不乱点！
        is_real_img = (
            getattr(dev, "image", None) is not None
            and getattr(dev.image, "shape", None) == (720, 1280, 3)
            and str(getattr(dev.image, "dtype", "")) == "uint8"
        )
        max_iters = 26
        stall_count = 0
        empty_swipes = 0
        last_vis: Optional[tuple[int, ...]] = None
        last_swipe_dir: Optional[str] = None

        for step_idx in range(max_iters):
            if self._kekkai_stop_requested():
                return None
            if step_idx > 0:
                if is_real_img:
                    time.sleep(0.65)
                _snap()
            # 选章/翻页过程中若已进入章节内页或入口页，立即退出选章循环（绝不误置 _exp_chapter_unavailable 强退！）
            if self._rule_appears(
                "I_E_SETTINGS_BUTTON",
                "I_E_AUTO_ROTATE_ON",
                "I_E_AUTO_ROTATE_OFF",
                "I_NORMAL_BATTLE_BUTTON",
                "I_BOSS_BATTLE_BUTTON",
            ):
                self._exp_chapter_unavailable = False
                return "chapter_already_entered"
            if step_idx > 0:
                try:
                    if (ent_click is not None and r.appear(ent_click)) or (ent_team is not None and r.appear(ent_team)):
                        return "chapter_entrance_opened"
                except Exception:
                    pass

            parsed = _scan_visible_chapters()
            exact_hits = [item for item in parsed if item[0] == target_num]
            if exact_hits:
                num, raw_t, res_obj = exact_hits[0]
                if self._exp_click_ocr_chapter(r, ocr, raw_t, res_obj, num):
                    self._exp_chapter_stall_count = 0
                    self._exp_last_visible_chapters = None
                    self._exp_chapter_unavailable = False
                    self._emit(
                        type="exploration_chapter_selected",
                        target_chapter=target_label,
                        matched_text=raw_t,
                        swipes=step_idx,
                    )
                    return f"chapter:{target_label}"

            if parsed:
                empty_swipes = 0
                vis_nums = tuple(sorted({num for num, _, _ in parsed}))
                min_vis, max_vis = vis_nums[0], vis_nums[-1]
                if vis_nums == last_vis:
                    stall_count += 1
                else:
                    stall_count = 0
                    last_vis = vis_nums
                if stall_count >= 3:
                    self._exp_chapter_stall_count = stall_count
                    self._exp_last_visible_chapters = vis_nums
                    self._exp_chapter_unavailable = True
                    self._emit(
                        type="exploration_chapter_unavailable",
                        target_chapter=target_label,
                        visible_chapters=list(vis_nums),
                        swipes=step_idx,
                    )
                    return None
                if target_num < min_vis:
                    direction = "up"
                    gap = min_vis - target_num
                elif target_num > max_vis:
                    direction = "down"
                    gap = target_num - max_vis
                else:
                    # 目标在可见区间内但当前帧漏检：轻滑微调方向
                    direction = "down" if last_swipe_dir == "up" else "up"
                    gap = 1
                last_swipe_dir = direction
                self._exp_chapter_swipes += 1
                if not self._exp_swipe_chapter_list(r, direction, gap=gap):
                    return None
            else:
                # 当前右侧栏读不到任何章节：若在「玩法」页签，先点「主线」切回主线章节列表
                if is_real_img and not self._exp_chapter_tab_clicked:
                    try:
                        from module.atom.ocr import RuleOcr
                        tab_ocr = RuleOcr(
                            roi=(1040, 165, 115, 50),
                            area=(1040, 165, 115, 50),
                            mode="Single",
                            method="Default",
                            keyword="主线",
                            name="exp_mainline_tab",
                        )
                        if "主线" in str(tab_ocr.ocr(dev.image) or ""):
                            self._exp_chapter_tab_clicked = True
                            dev.click(x=1098, y=190, control_name="exp_mainline_tab")
                            continue
                    except Exception:
                        pass
                empty_swipes += 1
                if empty_swipes >= 4:
                    # 若当前已不在探索大地图（例如误点返回已落回 page_main），绝不误标章节不存在（回归：532a8141）
                    cur_pg_check = None
                    if self.live is not None and hasattr(self.live, "_identify_page"):
                        try:
                            cur_pg_check = self.live._identify_page(settled=False)
                        except Exception:
                            cur_pg_check = None
                    if cur_pg_check is not None and cur_pg_check != "page_exploration":
                        return None
                    self._exp_chapter_unavailable = True
                    self._emit(
                        type="exploration_chapter_unavailable",
                        target_chapter=target_label,
                        visible_chapters=[],
                        swipes=step_idx,
                    )
                    return None
                direction = "up" if (target_num <= 14 and empty_swipes % 2 == 1) else "down"
                self._exp_chapter_swipes += 1
                if not self._exp_swipe_chapter_list(r, direction, gap=1):
                    return None

        self._exp_chapter_unavailable = True
        self._emit(
            type="exploration_chapter_unavailable",
            target_chapter=target_label,
            visible_chapters=list(last_vis or ()),
            swipes=max_iters,
        )
        return None

    def _secret_target_max_layer(self) -> int:
        """按用户配置决定秘闻最大挑战层数；未显式限制时默认打通所有未通关层（1~10层）。"""
        tcfg = self._oas_task_cfg()
        sec = getattr(tcfg, "secret_config", None) if tcfg is not None else None
        if sec is not None:
            for field_nm in ("max_layer", "target_layer"):
                raw_lim = getattr(sec, field_nm, None)
                if raw_lim is not None:
                    try:
                        val = int(raw_lim)
                        if 1 <= val <= 10:
                            return val
                    except (TypeError, ValueError):
                        pass
            l9 = getattr(sec, "layer_9", None)
            l10 = getattr(sec, "layer_10", None)
            if l10 is True:
                return 10
            if l9 is True and l10 is False:
                return 9
        return 10

    def _secret_is_cleared(self, runner) -> bool:
        """对齐 OAS Secret/script_task.py 判断本周秘闻是否已全部通关。"""
        if self._rule_appears("I_SE_FINISHED_1"):
            return True
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is not None:
            try:
                from tasks.WeeklyTrifles.assets import WeeklyTriflesAssets
                share_rule = getattr(WeeklyTriflesAssets, "I_WT_SE_SHARE", None)
                if share_rule is not None and hasattr(runner, "appear") and runner.appear(share_rule):
                    return True
            except Exception:
                pass
            tot_ocr = getattr(runner, "O_SE_TOTAL_TIME", None)
            if tot_ocr is not None and hasattr(tot_ocr, "ocr"):
                try:
                    raw = (
                        tot_ocr.ocr_single(img)
                        if hasattr(tot_ocr, "ocr_single")
                        else tot_ocr.ocr(img)
                    )
                    txt = str(raw or "").strip()
                    if txt and ("尚未" not in txt) and any(ch in txt for ch in (":", "：", "分", "秒")):
                        return True
                except Exception:
                    pass
        return False

    @staticmethod
    def _secret_find_unpassed_layer(runner) -> tuple[Optional[int], Optional[tuple[int, int, int, int]]]:
        """对齐 OAS Secret/script_task.py:find_battle —— 在当前列表页查找「未通关」层及其坐标。"""
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is None:
            return None, None
        gold_layer_map = {10000: 1, 18000: 1, 20000: 2, 30000: 3, 40000: 4, 50000: 5}

        def _parse_int(raw) -> Optional[int]:
            if isinstance(raw, bool) or raw is None:
                return None
            if isinstance(raw, int):
                return raw
            if isinstance(raw, float):
                return int(raw)
            digits = re.sub(r"\D+", "", str(raw or ""))
            return int(digits) if digits else None

        def _infer_layer(pos: tuple[int, int, int, int], *, is_last: bool) -> Optional[int]:
            jade_ocr = getattr(runner, "O_SE_JADE", None)
            gold_ocr = getattr(runner, "O_SE_GOLD", None)
            if jade_ocr is not None and hasattr(jade_ocr, "ocr"):
                orig_roi = list(getattr(jade_ocr, "roi", (321, 228, 37, 37)))
                try:
                    jade_ocr.roi = [int(pos[0]) - 118, int(pos[1]) + 37, orig_roi[2], orig_roi[3]]
                    jade_num = _parse_int(jade_ocr.ocr(img))
                    if jade_num is not None and 7 <= jade_num <= 70 and jade_num % 7 == 0:
                        return jade_num // 7
                except Exception:
                    pass
                finally:
                    try:
                        jade_ocr.roi = orig_roi
                    except Exception:
                        pass
            if gold_ocr is not None and hasattr(gold_ocr, "ocr"):
                orig_groi = list(getattr(gold_ocr, "roi", (360, 225, 52, 39)))
                try:
                    gold_ocr.roi = [int(pos[0]) - 74, int(pos[1]) + 38, orig_groi[2], orig_groi[3]]
                    gold_num = _parse_int(gold_ocr.ocr(img))
                    if gold_num in gold_layer_map:
                        return gold_layer_map[gold_num]
                except Exception:
                    pass
                finally:
                    try:
                        gold_ocr.roi = orig_groi
                    except Exception:
                        pass
            if is_last and int(pos[1]) > 520:
                return 10
            return None

        for rule_name, is_last in (("O_SE_NO_PASS", False), ("O_SE_NO_PASS_LAST", True)):
            ocr_rule = getattr(runner, rule_name, None)
            if ocr_rule is None or not hasattr(ocr_rule, "ocr"):
                continue
            try:
                pos = ocr_rule.ocr(img)
            except Exception:
                continue
            if isinstance(pos, (tuple, list)) and len(pos) >= 4 and tuple(int(v) for v in pos[:4]) != (0, 0, 0, 0):
                box = (int(pos[0]), int(pos[1]), int(pos[2]), int(pos[3]))
                return _infer_layer(box, is_last=is_last), box
        return None, None

    # ---- 悬赏封印（WantedQuests）OCR 面板核验与多路线执行辅助 ----

    @staticmethod
    def _wq_ensure_click_rule(runner, attr_name: str, box: tuple[int, int, int, int]) -> str:
        """创建或刷新动态 RuleClick，确保每次坐标更新都实时生效（避免旧坐标复用）。"""
        x = max(0, min(1265, int(box[0])))
        y = max(0, min(705, int(box[1])))
        w = max(12, min(1280 - x, int(box[2])))
        h = max(12, min(720 - y, int(box[3])))
        rect = (x, y, w, h)
        if runner is not None:
            existing = getattr(runner, attr_name, None)
            if existing is not None and hasattr(existing, "roi_front"):
                try:
                    existing.roi_front = list(rect)
                    existing.roi_back = list(rect)
                    return f"click:{attr_name}"
                except Exception:
                    pass
            try:
                from module.atom.click import RuleClick
                setattr(runner, attr_name, RuleClick(roi_front=rect, roi_back=rect, name=attr_name.lower()))
            except Exception:
                pass
        return f"click:{attr_name}"

    @staticmethod
    def _wq_box_xywh(box) -> tuple[int, int, int, int]:
        xs = [int(pt[0]) for pt in box]
        ys = [int(pt[1]) for pt in box]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    @staticmethod
    def _wq_norm_text(text: str) -> str:
        return "".join(str(text or "").split()).replace("／", "/").replace("：", ":")

    def _wq_panel_ocr_results(self, runner) -> list:
        """读取悬赏封印主面板 OCR 框（ROI=(90,40,1185,675)，单次扫描覆盖标题、四张卡进度与右下追踪键）。"""
        dev = getattr(runner, "device", None) if runner is not None else None
        img = getattr(dev, "image", None) if dev is not None else None
        if img is None or getattr(img, "ndim", 0) != 3 or img.shape[0] < 650 or img.shape[1] < 1200:
            return []
        frame_id = getattr(dev, "image_frame_id", None)
        cache_key = (id(img), frame_id) if frame_id is not None else None
        if cache_key is not None and getattr(self, "_wq_ocr_cache_key", None) == cache_key:
            cached = getattr(self, "_wq_ocr_cache_val", None)
            if isinstance(cached, list):
                return list(cached)
        try:
            ocr_rule = getattr(self, "_wq_panel_ocr_rule", None)
            if ocr_rule is None:
                from module.atom.ocr import RuleOcr
                ocr_rule = RuleOcr(
                    roi=(90, 40, 1185, 675),
                    area=(90, 40, 1185, 675),
                    mode="Full",
                    method="Default",
                    keyword="",
                    name="wq_panel_full",
                )
                self._wq_panel_ocr_rule = ocr_rule
            res = ocr_rule.detect_and_ocr(img, logDisplay=False) or []
            if res:
                out_list = list(res)
                if cache_key is not None:
                    self._wq_ocr_cache_key = cache_key
                    self._wq_ocr_cache_val = out_list
                return list(out_list)
        except Exception:
            pass
        try:
            import numpy as np
            from vision.ocr_bridge import TomoeBoxedResult
            from vision.ocr_engine import get_ocr_engine

            crop = img[40:715, 90:1275]
            raw = get_ocr_engine().detect_and_ocr(crop) or []
            out = []
            for row in raw:
                pts = row.get("box")
                txt = str(row.get("ocr_text") or "")
                sc = float(row.get("score") or 0.0)
                if pts is not None and txt:
                    out.append(TomoeBoxedResult(np.asarray(pts, dtype=np.float32), None, txt, sc))
            if cache_key is not None:
                self._wq_ocr_cache_key = cache_key
                self._wq_ocr_cache_val = out
            return list(out)
        except Exception:
            return []

    def _wq_parse_detail_ocr(self, runner) -> Optional[dict]:
        """用 OCR 识别新版单个悬赏妖怪详情弹窗（含多行「类型 + 地点(数量:N) + 前往」），防止误判为主面板。"""
        results = self._wq_panel_ocr_results(runner)
        if not results:
            return None
        roi_x, roi_y = 90, 40
        parsed: list[tuple[str, tuple[int, int, int, int]]] = []
        for item in results:
            txt = self._wq_norm_text(getattr(item, "ocr_text", ""))
            box = getattr(item, "box", None)
            if not txt or box is None:
                continue
            rx, ry, rw, rh = self._wq_box_xywh(box)
            if rw <= 0 or rh <= 0:
                continue
            parsed.append((txt, (rx + roi_x, ry + roi_y, rw, rh)))
        goto_items = [
            (t, b) for t, b in parsed
            if "前往" in t and b[0] >= 940 and 200 <= b[1] <= 610
        ]
        if not goto_items:
            return None
        back_red = self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED")
        joined_all = "".join(t for t, _ in parsed)
        if not back_red and not any(k in joined_all for k in ("数量", "击败", "式神碎片", "探索", "秘闻", "挑战")):
            return None

        monster_name = ""
        for t, (ax, ay, aw, ah) in parsed:
            if ax >= 500 and ay <= 245 and "击败" in t:
                m_mon = re.search(r"击败(?:\d+[个只名]?)?([\u4e00-\u9fffA-Za-z·]+)", t)
                if m_mon:
                    monster_name = m_mon.group(1).strip()
                    break

        routes: list[dict] = []
        for _, (gx, gy, gw, gh) in sorted(goto_items, key=lambda x: x[1][1]):
            g_cy = gy + gh / 2.0
            row_items = [
                (t, b) for t, b in parsed
                if b[0] >= 520 and b[0] < gx - 15 and abs((b[1] + b[3] / 2.0) - g_cy) <= 32
            ]
            row_items.sort(key=lambda x: x[1][0])
            if not row_items:
                continue
            raw_type = ""
            info_parts: list[str] = []
            for t, _ in row_items:
                if t == "推荐":
                    continue
                if not raw_type:
                    if t in ("式神碎片", "式神", "挑战") or "式神碎片" in t:
                        raw_type = "挑战"
                        rem = t.replace("式神碎片", "").replace("挑战", "").strip()
                        if rem:
                            info_parts.append(rem)
                        continue
                    for known_t in ("探索", "秘闻", "妖气封印", "妖气", "御魂"):
                        if t == known_t or t.startswith(known_t):
                            raw_type = "妖气" if known_t.startswith("妖气") else known_t
                            rem = t[len(known_t):].strip()
                            if rem:
                                info_parts.append(rem)
                            break
                    if raw_type:
                        continue
                info_parts.append(t)
            if not raw_type:
                continue
            info_txt = "".join(info_parts).replace("（", "(").replace("）", ")")
            m_info = re.search(r"(.+?)\s*\(?[数教]量[:：]\s*(\d+)", info_txt)
            if not m_info:
                continue
            dest = m_info.group(1).strip()
            number = max(1, int(m_info.group(2)))
            click_box = (
                max(0, gx - 18),
                max(0, gy - 8),
                min(1280 - max(0, gx - 18), gw + 36),
                min(720 - max(0, gy - 8), gh + 16),
            )
            routes.append({
                "route_type": raw_type,
                "dest": dest,
                "number": number,
                "goto_box": click_box,
            })

        trace_entries = [
            (t, b) for t, b in parsed
            if b[0] >= 1085 and b[1] >= 520 and any(k in t for k in ("追", "踪", "取消"))
        ]
        trace_box = None
        trace_is_cancel = False
        if trace_entries:
            x1 = min(b[0] for _, b in trace_entries)
            y1 = min(b[1] for _, b in trace_entries)
            x2 = max(b[0] + b[2] for _, b in trace_entries)
            y2 = max(b[1] + b[3] for _, b in trace_entries)
            trace_box = (x1, y1, x2 - x1, y2 - y1)
            trace_is_cancel = any("取消" in t for t, _ in trace_entries)

        return {
            "monster": monster_name,
            "routes": routes,
            "goto_count": len(goto_items),
            "trace_box": trace_box,
            "trace_is_cancel": trace_is_cancel,
        }

    def _wq_analyze_panel(self, runner) -> dict:
        """结合 OAS 旧模板与本地 OCR 分析悬赏封印主面板真实状态（兼容新版菱形「一键追踪/取消追踪」）。"""
        tpl_enable = self._rule_appears("I_TRACE_ENABLE")
        tpl_disable = self._rule_appears("I_TRACE_DISABLE")
        back_red = self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED")
        results = self._wq_panel_ocr_results(runner)

        roi_x, roi_y = 90, 40
        norm_texts: list[str] = []
        trace_items: list[tuple[str, tuple[int, int, int, int]]] = []
        claim_boxes: list[tuple[int, int, int, int]] = []
        invite_boxes: list[tuple[int, tuple[int, int, int, int]]] = []
        invite_slots_seen: set[int] = set()
        dead_claims: set[tuple[int, int, int, int]] = getattr(self, "_wq_dead_claim_boxes", set())

        for item in results:
            txt = self._wq_norm_text(getattr(item, "ocr_text", ""))
            if not txt:
                continue
            norm_texts.append(txt)
            box = getattr(item, "box", None)
            if box is None:
                continue
            rx, ry, rw, rh = self._wq_box_xywh(box)
            if rw <= 0 or rh <= 0:
                continue
            abs_box = (rx + roi_x, ry + roi_y, rw, rh)
            ax, ay, aw, ah = abs_box
            if ax >= 1085 and ay >= 580 and any(k in txt for k in ("追踪", "一键", "取消", "键")):
                trace_items.append((txt, abs_box))
            if txt in ("领取", "可领取") and 110 <= ax <= 1160 and 200 <= ay <= 580:
                if abs_box not in dead_claims:
                    claim_boxes.append(abs_box)
            if ("邀请好友" in txt or (txt == "邀请" and 330 <= ay <= 460)) and 100 <= ax <= 1150 and 320 <= ay <= 470:
                slot_idx = max(0, min(3, (ax - 90) // 265))
                if slot_idx not in invite_slots_seen:
                    invite_slots_seen.add(slot_idx)
                    # 点在卡片红条「+」圆按钮或「邀请好友」条上（兼容 2026 新版位置）
                    btn_x = max(105, ax - 52)
                    btn_y = max(320, ay - 4)
                    invite_boxes.append((slot_idx, (btn_x, btn_y, 48, max(36, ah + 8))))

        for idx_i, tpl_name in enumerate(("I_WQ_INVITE_1", "I_WQ_INVITE_2", "I_WQ_INVITE_3")):
            if idx_i not in invite_slots_seen and self._rule_appears(tpl_name):
                rule_obj = getattr(runner, tpl_name, None)
                rf = getattr(rule_obj, "roi_front", None)
                if rf is not None and len(rf) >= 4:
                    invite_slots_seen.add(idx_i)
                    invite_boxes.append((idx_i, (int(rf[0]), int(rf[1]), int(rf[2]), int(rf[3]))))

        trace_state = "none"
        trace_box: Optional[tuple[int, int, int, int]] = None
        if trace_items:
            tr_joined = "".join(t for t, _ in trace_items)
            xs1 = [b[0] for _, b in trace_items]
            ys1 = [b[1] for _, b in trace_items]
            xs2 = [b[0] + b[2] for _, b in trace_items]
            ys2 = [b[1] + b[3] for _, b in trace_items]
            union_box = (min(xs1), min(ys1), max(xs2) - min(xs1), max(ys2) - min(ys1))
            if "取消" in tr_joined:
                trace_state = "disable"
                trace_box = union_box
            elif ("一键" in tr_joined) or ("键" in tr_joined and "追踪" in tr_joined) or ("追踪" in tr_joined):
                trace_state = "enable"
                trace_box = union_box
        if trace_state == "none":
            if tpl_disable:
                trace_state = "disable"
            elif tpl_enable:
                trace_state = "enable"

        has_title = any("悬赏封印" in t for t in norm_texts)
        has_refresh = any("下次刷新" in t for t in norm_texts)
        has_defeat = any("击败" in t for t in norm_texts)
        has_goto = any("前往" in t for t in norm_texts)
        if has_goto and not has_title and not has_refresh:
            return {
                "is_panel": False,
                "has_ocr": bool(results),
                "trace_state": "none",
                "trace_box": None,
                "claim_boxes": [],
                "invite_boxes": [],
                "unfinished": [],
                "friend_pending": [],
                "mystery": {},
                "mystery_unknown": False,
                "verified_complete": False,
            }
        is_panel = bool(
            has_title
            or has_refresh
            or trace_state in ("enable", "disable")
            or (has_defeat and back_red)
        )

        unfinished: list[str] = []
        friend_pending: list[str] = []
        mystery: dict = {}
        mystery_unknown = False
        completed_coop: list = []

        if results:
            used_oas_parser = False
            try:
                from tasks.WantedQuests.script_task import ScriptTask as _WQTask
                completed_coop = list(_WQTask._completed_cooperation_regions(results))
                mystery = dict(_WQTask._unrevealed_mystery_regions(results))
                ignored = list(completed_coop) + list(mystery.values())
                unfinished, friend_pending, _ = _WQTask._panel_unfinished_quests(results, ignored)
                mystery_unknown = bool(_WQTask._unverified_mystery_visible(results, mystery))
                used_oas_parser = True
            except Exception:
                used_oas_parser = False
            if not used_oas_parser:
                for txt in norm_texts:
                    m = re.search(r"(?<!\d)(\d{1,2})[7/](\d{1,2})(?!\d)", txt)
                    if m:
                        cur_n, tot_n = int(m.group(1)), int(m.group(2))
                        if 0 <= cur_n < tot_n <= 14:
                            unfinished.append(f"{cur_n}/{tot_n}")

        # 只有真正在 OCR 完整识别到悬赏面板且确认无未完成计数、无待领奖励、无未核验神秘妖怪、
        # 且右下角已不存在「一键追踪」时，才允许认证面板已完成。
        panel_identified = bool(
            results
            and (
                (has_title and has_refresh and back_red)
                or (completed_coop and back_red)
                or (trace_state == "disable" and (has_title or has_refresh or back_red))
            )
        )
        verified_complete = bool(
            panel_identified
            and not unfinished
            and not mystery_unknown
            and not claim_boxes
            and trace_state != "enable"
        )
        return {
            "is_panel": is_panel,
            "has_ocr": bool(results),
            "trace_state": trace_state,
            "trace_box": trace_box,
            "claim_boxes": claim_boxes,
            "invite_boxes": invite_boxes,
            "unfinished": list(unfinished),
            "friend_pending": list(friend_pending),
            "mystery": mystery,
            "mystery_unknown": mystery_unknown,
            "verified_complete": verified_complete,
        }

    def _wq_is_panel_open(self, runner) -> bool:
        if self._rule_appears("I_TRACE_ENABLE", "I_TRACE_DISABLE"):
            return True
        if not self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED"):
            return False
        info = self._wq_analyze_panel(runner)
        return bool(info.get("is_panel"))

    def _wq_get_invite_config(self, runner) -> tuple[bool, str]:
        """读取悬赏协作邀请配置，返回 (是否允许自动邀请, 指定好友昵称)。"""
        coop_type = "Any"
        vip_name = ""
        try:
            cfg = None
            if runner is not None and hasattr(runner, "get_config") and callable(runner.get_config):
                cfg = runner.get_config()
            elif runner is not None:
                wq_cfg = getattr(getattr(runner, "config", None), "wanted_quests", None)
                cfg = getattr(wq_cfg, "wanted_quests_config", None)
            if cfg is not None:
                raw_ct = getattr(cfg, "cooperation_type", "Any")
                coop_type = str(getattr(raw_ct, "value", raw_ct) or "Any")
                vip_name = str(getattr(cfg, "invite_friend_name", "") or "").strip()
        except Exception:
            pass
        if coop_type.strip().lower() == "noinvite":
            return False, vip_name
        return True, vip_name

    def _wq_analyze_invite_modal(self, runner) -> dict:
        """识别悬赏协作邀请好友弹窗（兼容 OAS 旧模板与新版 OCR 界面）。"""
        tpl_ensure = self._rule_appears("I_WQ_INVITE_ENSURE")
        tpl_cancel = self._rule_appears("I_WQ_INVITE_CANCEL")
        tpl_selected = self._rule_appears("I_WQ_INVITE_SELECTED")
        if not tpl_ensure and not tpl_cancel and self._wq_invite_active_slot is None:
            return {
                "is_open": False,
                "tpl_ensure": False,
                "tpl_cancel": False,
                "selected": False,
                "ensure_box": None,
                "cancel_box": None,
                "diff_svr_box": None,
                "friend_items": [],
            }

        results = self._wq_panel_ocr_results(runner)
        roi_x, roi_y = 90, 40
        ensure_box = None
        cancel_box = None
        diff_svr_box = None
        has_modal_header = False
        raw_items: list[tuple[str, tuple[int, int, int, int]]] = []
        for item in results:
            txt = self._wq_norm_text(getattr(item, "ocr_text", ""))
            box = getattr(item, "box", None)
            if not txt or box is None:
                continue
            rx, ry, rw, rh = self._wq_box_xywh(box)
            if rw <= 0 or rh <= 0:
                continue
            abs_box = (rx + roi_x, ry + roi_y, rw, rh)
            ax, ay, aw, ah = abs_box
            raw_items.append((txt, abs_box))
            if ay >= 470 and txt in ("确定", "确认", "邀请", "发送邀请", "确定邀请"):
                ensure_box = abs_box
            elif ay >= 470 and txt == "取消":
                cancel_box = abs_box
            elif ay <= 200 and any(k in txt for k in ("跨区", "跨服")):
                diff_svr_box = abs_box
                has_modal_header = True
            elif ay <= 200 and any(k in txt for k in ("好友", "本服", "寮友", "选择", "邀请")):
                has_modal_header = True

        is_open = bool(
            tpl_ensure
            or tpl_cancel
            or (ensure_box is not None and (cancel_box is not None or has_modal_header))
        )
        if not is_open:
            return {
                "is_open": False,
                "tpl_ensure": tpl_ensure,
                "tpl_cancel": tpl_cancel,
                "selected": tpl_selected,
                "ensure_box": ensure_box,
                "cancel_box": cancel_box,
                "diff_svr_box": diff_svr_box,
                "friend_items": [],
            }

        y_bottom = (ensure_box[1] - 18) if ensure_box is not None else 515
        skip_words = (
            "好友", "跨区", "跨服", "本服", "寮友", "最近", "确定", "确认", "取消",
            "邀请", "协作", "选择", "在线", "离线", "小时前", "分钟前", "天前",
            "刚刚", "悬赏封印", "一键追踪", "取消追踪", "下次刷新", "搜索", "输入",
            "亲友", "羁绊", "Lv", "LV", "lv",
        )
        friend_items: list[tuple[str, tuple[int, int, int, int]]] = []
        for txt, b in raw_items:
            ax, ay, aw, ah = b
            if not (155 <= ay <= y_bottom and 160 <= ax <= 1020):
                continue
            if any(sw in txt for sw in skip_words):
                continue
            if re.fullmatch(r"[\d/.,:%+\-]+", txt):
                continue
            # 过滤左侧或卡片中残余的等级/进度
            if "击败" in txt or "碎片" in txt:
                continue
            friend_items.append((txt, b))
        friend_items.sort(key=lambda kv: (kv[1][1] // 45, kv[1][0]))
        return {
            "is_open": True,
            "tpl_ensure": tpl_ensure,
            "tpl_cancel": tpl_cancel,
            "selected": tpl_selected,
            "ensure_box": ensure_box,
            "cancel_box": cancel_box,
            "diff_svr_box": diff_svr_box,
            "friend_items": friend_items,
        }

    def _wq_sidebar_find_quest(self, runner) -> Optional[tuple[int, int, tuple[int, int, int, int]]]:
        """在探索大地图左侧追踪栏查找第一个未完成悬赏（cur < tot），返回 (cur, tot, click_box)。"""
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is None:
            return None
        if hasattr(runner, "find_wq") and callable(runner.find_wq):
            try:
                cur, found, tot, area = runner.find_wq(
                    img, allow_edge_fallback=(self._wq_list_scrolls >= 4)
                )
                if found == 1 and tot > cur >= 0 and isinstance(area, (list, tuple)) and len(area) >= 4:
                    box = (int(area[0]), int(area[1]), int(area[2]), int(area[3]))
                    if box[2] > 0 and box[3] > 0:
                        return int(cur), int(tot), box
            except Exception:
                pass
        return None

    def _wq_choose_route(self, runner, num_want: int) -> dict:
        """在单个悬赏详情弹窗上读取怪物名与推荐路线（遵循用户 OAS battle_priority / unwanted_boss_names）。"""
        visible_gotos = [nm for nm in ("I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4") if self._rule_appears(nm)]
        detail_ocr = None if visible_gotos else self._wq_parse_detail_ocr(runner)
        if not visible_gotos and (detail_ocr is None or not detail_ocr.get("routes")):
            return {
                "action": "untrace",
                "reason": "no_goto_visible",
                "trace_box": (detail_ocr or {}).get("trace_box"),
                "trace_is_cancel": bool((detail_ocr or {}).get("trace_is_cancel", False)),
            }
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        monster_name = str((detail_ocr or {}).get("monster") or "").strip()
        if not monster_name and img is not None:
            m_ocr = getattr(runner, "O_WQ_MONSTER_TYPE", None)
            if m_ocr is not None and hasattr(m_ocr, "detect_text"):
                try:
                    monster_name = str(m_ocr.detect_text(img) or "").strip()
                except Exception:
                    monster_name = ""
        raw_unwanted = self._oas_cfg_str("wanted_quests_config", "unwanted_boss_names")
        unwanted_set = {
            s.strip() for s in re.split(r"[，,]", raw_unwanted or "") if s.strip()
        }
        if monster_name and monster_name in unwanted_set:
            self._wq_skipped_names.add(monster_name)
            return {
                "action": "skip_boss",
                "monster": monster_name,
                "trace_box": (detail_ocr or {}).get("trace_box"),
                "trace_is_cancel": bool((detail_ocr or {}).get("trace_is_cancel", False)),
            }

        if not visible_gotos and detail_ocr is not None:
            raw_prio = self._oas_cfg_str("wanted_quests_config", "battle_priority") or ""
            prio_list: list[str] = []
            for part in raw_prio.replace(" ", "").replace("\n", "").split(">"):
                p = part.strip()
                if p in ("挑战", "探索", "秘闻", "妖气") and p not in prio_list:
                    prio_list.append(p)
            if not prio_list:
                prio_list = ["挑战", "秘闻", "探索"]
            challenge_tickets: Optional[int] = None
            if img is not None:
                num_ocr = getattr(runner, "O_WQ_NUMBER", None)
                if num_ocr is not None and hasattr(num_ocr, "ocr"):
                    try:
                        raw_num = num_ocr.ocr(img)
                        if isinstance(raw_num, (int, float)):
                            challenge_tickets = int(raw_num)
                        elif isinstance(raw_num, str) and re.search(r"\d+", raw_num):
                            challenge_tickets = int(re.search(r"\d+", raw_num).group(0))
                    except Exception:
                        challenge_tickets = None
            cands: list[dict] = []
            for rt in detail_ocr.get("routes") or []:
                rtype = str(rt["route_type"])
                dest = str(rt["dest"])
                number = max(1, int(rt["number"]))
                if rtype not in prio_list:
                    continue
                if rtype == "秘闻" and (dest.endswith(("捌", "玖", "拾", "番外")) or "番外" in dest):
                    continue
                if (rtype, dest, number) in self._wq_executed_routes:
                    continue
                if rtype == "挑战" and challenge_tickets is not None and challenge_tickets < 5:
                    continue
                cands.append(rt)
            if cands:
                cands.sort(key=lambda r: (prio_list.index(str(r["route_type"])), -int(r["number"])))
                chosen = cands[0]
                number = max(1, int(chosen["number"]))
                need = max(1, int(num_want))
                do_num = need // number + (1 if need % number > 0 else 0)
                self._wq_ensure_click_rule(runner, "C_WQ_GOTO_OCR", chosen["goto_box"])
                return {
                    "action": "goto",
                    "goto_attr": "C_WQ_GOTO_OCR",
                    "route_type": str(chosen["route_type"]),
                    "dest": str(chosen["dest"]),
                    "number": number,
                    "do_num": max(1, do_num),
                    "monster": monster_name,
                    "boss_only": monster_name in {"酒吞", "酒吞童子", "阎魔"},
                }
            return {
                "action": "untrace",
                "reason": "no_executable_route",
                "monster": monster_name,
                "trace_box": (detail_ocr or {}).get("trace_box"),
                "trace_is_cancel": bool((detail_ocr or {}).get("trace_is_cancel", False)),
            }

        if img is not None and hasattr(runner, "get_ordered_wq_infos") and callable(runner.get_ordered_wq_infos):
            try:
                ordered = runner.get_ordered_wq_infos(max(1, int(num_want))) or []
                filtered = [
                    info for info in ordered
                    if (str(getattr(info.type, "value", info.type)), str(info.dest), int(info.number))
                    not in self._wq_executed_routes
                ]
                chosen = None
                if filtered and hasattr(runner, "get_need_exec_wq") and callable(runner.get_need_exec_wq):
                    chosen = runner.get_need_exec_wq(filtered)
                elif filtered:
                    chosen = filtered[0]
                if chosen is not None:
                    goto_attr = None
                    for nm in visible_gotos:
                        if getattr(runner, nm, None) is chosen.goto_btn:
                            goto_attr = nm
                            break
                    if goto_attr is None:
                        goto_attr = visible_gotos[0]
                    rtype = str(getattr(chosen.type, "value", chosen.type))
                    return {
                        "action": "goto",
                        "goto_attr": goto_attr,
                        "route_type": rtype,
                        "dest": str(chosen.dest),
                        "number": int(chosen.number),
                        "do_num": max(1, int(chosen.do_num)),
                        "monster": monster_name,
                        "boss_only": monster_name in {"酒吞", "酒吞童子", "阎魔"},
                    }
                return {
                "action": "untrace",
                "reason": "no_executable_route",
                "monster": monster_name,
                "trace_box": (detail_ocr or {}).get("trace_box"),
                "trace_is_cancel": bool((detail_ocr or {}).get("trace_is_cancel", False)),
            }
            except Exception:
                pass

        # 无实图离线单测兜底：按第一个可见前往按钮推进
        return {
            "action": "goto",
            "goto_attr": visible_gotos[0],
            "route_type": "挑战",
            "dest": "mock",
            "number": 1,
            "do_num": max(1, int(num_want)),
            "monster": monster_name,
            "boss_only": False,
        }

    def _wq_find_exp_golden_halo_battle(self, img, runner) -> Optional[tuple[int, int, int, int]]:
        """在探索章节内本地检测带金色高亮光环的悬赏目标双剑图标（抗动画旋转相位抖动，零 RPC 延迟）。"""
        if img is None or getattr(img, "ndim", 0) != 3:
            return None
        try:
            import cv2
            import numpy as np
            h_img, w_img = int(img.shape[0]), int(img.shape[1])
            if h_img < 300 or w_img < 600:
                return None
            work = img if (w_img == 1280 and h_img == 720) else cv2.resize(img, (1280, 720), interpolation=cv2.INTER_LINEAR)
            tpl_rgb = getattr(self, "_wq_normal_battle_tpl_rgb", None)
            if tpl_rgb is None:
                tpl_path = None
                nb = getattr(runner, "I_NORMAL_BATTLE_BUTTON", None) if runner is not None else None
                raw_file = getattr(nb, "file", None) if nb is not None else None
                cands = []
                if raw_file:
                    p_raw = Path(str(raw_file))
                    cands.append(p_raw)
                    if not p_raw.is_absolute():
                        cands.append(Path(self.oas_repo) / p_raw)
                cands.append(Path(self.oas_repo) / "tasks" / "Exploration" / "res" / "res_normal_battle_button.png")
                for cand in cands:
                    if cand.is_file():
                        tpl_path = cand
                        break
                if tpl_path is None:
                    return None
                raw_tpl = cv2.imread(str(tpl_path))
                if raw_tpl is None:
                    return None
                tpl_rgb = cv2.cvtColor(raw_tpl, cv2.COLOR_BGR2RGB)
                self._wq_normal_battle_tpl_rgb = tpl_rgb
            th, tw = int(tpl_rgb.shape[0]), int(tpl_rgb.shape[1])
            y_top, y_bot = 80, 560
            crop = work[y_top:y_bot, :]
            if crop.shape[0] < th or crop.shape[1] < tw:
                return None
            res = cv2.matchTemplate(crop, tpl_rgb, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= 0.75)
            if len(xs) == 0:
                return None
            pts = sorted(
                ((float(res[int(y), int(x)]), int(x), int(y) + y_top) for y, x in zip(ys, xs)),
                reverse=True,
            )
            kept: list[tuple[float, int, int]] = []
            for sc, x, y in pts:
                if all(abs(x - kx) > 45 or abs(y - ky) > 45 for _, kx, ky in kept):
                    kept.append((sc, x, y))
                    if len(kept) >= 8:
                        break
            best_ratio = 0.0
            best_box: Optional[tuple[int, int, int, int]] = None
            r_out = 58
            for _, x, y in kept:
                cx, cy = x + tw // 2, y + th // 2
                x0, y0 = max(0, cx - r_out), max(0, cy - r_out)
                x1, y1 = min(1280, cx + r_out), min(720, cy + r_out)
                patch = work[y0:y1, x0:x1]
                hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
                ph, pw = patch.shape[:2]
                yy, xx = np.ogrid[:ph, :pw]
                r2 = (xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2
                ring = (r2 >= 34 ** 2) & (r2 <= 54 ** 2)
                ring_px = int(ring.sum())
                if ring_px <= 0:
                    continue
                bright_halo = ring & (
                    ((hsv[..., 2] >= 220) & (hsv[..., 0] >= 14) & (hsv[..., 0] <= 38) & (hsv[..., 1] >= 80))
                    | ((hsv[..., 2] >= 242) & (hsv[..., 1] <= 90))
                )
                ratio = float(bright_halo.sum()) / float(ring_px)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_box = (int(x), int(y), tw, th)
            if best_box is not None and best_ratio >= 0.045:
                return best_box
        except Exception:
            pass
        return None

    def _wq_find_exp_highlight(self, runner) -> Optional[tuple[int, int, int, int]]:
        """在探索章节内查找悬赏目标怪的闪烁高亮标记（先尝试 OAS HighLight.TEMPLATE_GIF，未命中时回退金色光环双剑本地检测）。"""
        if runner is None:
            return None
        if hasattr(runner, "appear"):
            try:
                gif = getattr(runner, "TEMPLATE_GIF", None)
                if gif is not None and runner.appear(gif):
                    roi = getattr(gif, "roi_front", None)
                    if isinstance(roi, (list, tuple)) and len(roi) >= 4:
                        return (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            except Exception:
                pass
        img = getattr(getattr(runner, "device", None), "image", None)
        return self._wq_find_exp_golden_halo_battle(img, runner)

    @staticmethod
    def _wq_secret_dialogue_visible(runner) -> bool:
        img = getattr(getattr(runner, "device", None), "image", None) if runner is not None else None
        if img is None:
            return False
        try:
            from tasks.WantedQuests.secret_dialogue import dialogue_visible
            return bool(dialogue_visible(img))
        except Exception:
            return False

    @staticmethod
    def _wp_get_config(runner):
        cfg = getattr(runner, "config", None)
        if cfg is None:
            return None
        wp = getattr(cfg, "weekly_purchase", None)
        if wp is not None:
            return wp
        model = getattr(cfg, "model", None)
        if model is not None:
            return getattr(model, "weekly_purchase", None)
        return None

    @staticmethod
    def _wp_plan_enabled_sections(wp_cfg) -> tuple[list[str], list[str]]:
        """严格按用户 weekly_purchase 配置解析启用的商店模块与跳过的商店模块。"""
        if wp_cfg is None:
            return [], []

        def _pos_int(obj, attr: str) -> int:
            try:
                return max(0, int(getattr(obj, attr, 0) or 0))
            except (TypeError, ValueError):
                return 0

        def _on(obj, attr: str) -> bool:
            return bool(getattr(obj, attr, False))

        checks: list[tuple[str, bool]] = []
        tt = getattr(wp_cfg, "thousand_things", None)
        checks.append((
            "thousand_things",
            bool(tt and _on(tt, "enable") and (
                _on(tt, "earn_money")
                or _on(tt, "mystery_amulet")
                or _on(tt, "black_daruma_fragment")
                or _on(tt, "ap")
            )),
        ))
        sh = getattr(wp_cfg, "shrine", None)
        checks.append((
            "shrine",
            bool(sh and _on(sh, "enable") and (
                _on(sh, "black_daruma")
                or _on(sh, "white_daruma_five")
                or _on(sh, "white_daruma_four")
            )),
        ))
        gs = getattr(wp_cfg, "guild_store", None)
        checks.append((
            "guild_store",
            bool(gs and _on(gs, "enable") and (
                _on(gs, "honor_gift")
                or _on(gs, "mystery_amulet")
                or _on(gs, "black_daruma_scrap")
                or _pos_int(gs, "skin_ticket") > 0
            )),
        ))
        it = getattr(wp_cfg, "itachi_coin_shop", None)
        checks.append((
            "itachi_coin_shop",
            bool(it and _on(it, "itachi_coin_buy_jade")),
        ))
        cons = getattr(wp_cfg, "consignment", None)
        checks.append((
            "consignment",
            bool(cons and _on(cons, "enable") and _on(cons, "buy_sale_ticket")),
        ))
        sc = getattr(wp_cfg, "scales", None)
        checks.append((
            "scales",
            bool(sc and _on(sc, "enable") and (
                _pos_int(sc, "orochi_scales") > 0
                or _pos_int(sc, "demon_souls") > 0
                or _pos_int(sc, "picture_book_scrap") > 0
            )),
        ))
        bl = getattr(wp_cfg, "bondlings", None)
        checks.append((
            "bondlings",
            bool(bl and _on(bl, "enable") and (
                _pos_int(bl, "random_soul") > 0
                or _pos_int(bl, "bondling_stone") > 0
                or _pos_int(bl, "high_bondling_discs") > 0
                or _pos_int(bl, "medium_bondling_discs") > 0
            )),
        ))
        sp = getattr(wp_cfg, "special_room", None)
        checks.append((
            "special_room",
            bool(sp and _on(sp, "enable") and (
                _on(sp, "totem_pass")
                or _pos_int(sp, "medium_bondling_discs") > 0
                or _pos_int(sp, "low_bondling_discs") > 0
            )),
        ))
        hr = getattr(wp_cfg, "honor_room", None)
        checks.append((
            "honor_room",
            bool(hr and _on(hr, "enable") and (
                _on(hr, "mystery_amulet")
                or _on(hr, "black_daruma_scrap")
            )),
        ))
        fp = getattr(wp_cfg, "friendship_points", None)
        checks.append((
            "friendship_points",
            bool(fp and _on(fp, "enable") and (
                _on(fp, "white_daruma")
                or _pos_int(fp, "red_daruma") > 0
                or _pos_int(fp, "broken_amulet") > 0
            )),
        ))
        md = getattr(wp_cfg, "medal_room", None)
        checks.append((
            "medal_room",
            bool(md and _on(md, "enable") and (
                _on(md, "black_daruma")
                or _on(md, "mystery_amulet")
                or _on(md, "ap_100")
                or _on(md, "random_soul")
                or _on(md, "white_daruma")
                or _pos_int(md, "challenge_pass") > 0
                or _pos_int(md, "red_daruma") > 0
                or _pos_int(md, "broken_amulet") > 0
            )),
        ))
        ch = getattr(wp_cfg, "charisma", None)
        checks.append((
            "charisma",
            bool(ch and _on(ch, "enable") and (
                _on(ch, "black_daruma_scrap")
                or _on(ch, "mystery_amulet")
            )),
        ))
        enabled = [name for name, active in checks if active]
        skipped = [name for name, active in checks if not active]
        return enabled, skipped

    def _wp_exit_shrine_to_summon(self, runner) -> None:
        """神龛执行结束后先退出到召唤页，确保后续 goto_page 精准识别页面。"""
        if runner is None or not callable(getattr(runner, "screenshot", None)) or not callable(getattr(runner, "appear", None)):
            return
        next_period = getattr(runner, "I_S_NEXT_PERIOD", None)
        back_yellow = getattr(runner, "I_UI_BACK_YELLOW", None)
        check_summon = getattr(runner, "I_CHECK_SUMMON", None)
        check_main = getattr(runner, "I_CHECK_MAIN", None)
        if back_yellow is None:
            return
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._kekkai_stop_requested():
                break
            try:
                runner.screenshot()
                if check_summon is not None and runner.appear(check_summon):
                    break
                if check_main is not None and runner.appear(check_main):
                    break
                if next_period is not None and not runner.appear(next_period):
                    break
                if callable(getattr(runner, "appear_then_click", None)):
                    runner.appear_then_click(back_yellow, interval=1.0)
                else:
                    break
            except Exception:
                break
            time.sleep(0.3)

    def _wp_execute_configured_shops(self, runner, current_page: Optional[str]) -> tuple[str, Optional[str]]:
        """严格按用户 weekly_purchase 配置执行已启用商店并收集真实结果。"""
        from contextlib import nullcontext

        wp_cfg = self._wp_get_config(runner)
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if wp_cfg is None:
            self._wp_executed = True
            self._wp_lifecycle_complete = True
            self._wp_all_succeeded = False
            self._wp_enabled_sections = []
            self._wp_completed_sections = []
            self._wp_skipped_sections = []
            self._wp_failed_sections = [{"section": "config", "error": "missing_weekly_purchase_config"}]
            if isinstance(stats, dict):
                stats["wp_enabled_sections"] = []
                stats["wp_completed_sections"] = []
                stats["wp_failed_sections"] = list(self._wp_failed_sections)
                stats["wp_skipped_sections"] = []
            self._emit(
                type="weekly_purchase_summary",
                enabled_sections=[],
                completed_sections=[],
                failed_sections=list(self._wp_failed_sections),
                skipped_sections=[],
                all_succeeded=False,
            )
            return "weekly_purchase_incomplete", current_page

        enabled, skipped = self._wp_plan_enabled_sections(wp_cfg)
        self._wp_enabled_sections = list(enabled)
        self._wp_skipped_sections = list(skipped)
        self._wp_completed_sections = []
        self._wp_failed_sections = []
        self._emit(
            type="weekly_purchase_plan",
            enabled_sections=list(enabled),
            skipped_sections=list(skipped),
        )
        if not enabled:
            self._wp_executed = True
            self._wp_lifecycle_complete = True
            self._wp_all_succeeded = True
            if isinstance(stats, dict):
                stats["wp_enabled_sections"] = []
                stats["wp_completed_sections"] = []
                stats["wp_failed_sections"] = []
                stats["wp_skipped_sections"] = list(skipped)
            self._emit(
                type="weekly_purchase_summary",
                enabled_sections=[],
                completed_sections=[],
                failed_sections=[],
                skipped_sections=list(skipped),
                all_succeeded=True,
            )
            return "nothing_to_do", current_page

        guard_ctx = nullcontext()
        dev = getattr(runner, "device", None)
        if dev is not None and getattr(dev, "_task_flow_guard", None) is None:
            try:
                from module.script.task_flow_guard import TaskFlowGuard
                guard_ctx = TaskFlowGuard(runner, dev, command="WeeklyPurchase")
            except Exception:
                guard_ctx = nullcontext()

        interrupted = False

        def _reset_between() -> None:
            self._reset_device_stuck_timer()
            self._clear_device_click_history()

        def _run_section(sec_name: str, meth_name: str, *args) -> bool:
            nonlocal interrupted
            if self._kekkai_stop_requested():
                interrupted = True
                return False
            fn = getattr(runner, meth_name, None)
            if not callable(fn):
                err = f"missing_executor:{sec_name}"
                self._wp_failed_sections.append({"section": sec_name, "error": err})
                self._emit(type="weekly_purchase_section", section=sec_name, status="failed", error=err)
                return False
            _reset_between()
            self._emit(type="weekly_purchase_section", section=sec_name, status="started")
            try:
                fn(*args)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                if "purchase UI unsupported" in err:
                    # 未产生任何支付，商店 UI 与脚本不匹配：记为跳过（非失败），避免每小时重复整套周常采购
                    self._wp_skipped_sections.append(sec_name)
                    self._emit(type="weekly_purchase_section", section=sec_name, status="skipped", error=err)
                    _reset_between()
                    return True
                self._wp_failed_sections.append({"section": sec_name, "error": err})
                self._emit(type="weekly_purchase_section", section=sec_name, status="failed", error=err)
                _reset_between()
                return False
            self._wp_completed_sections.append(sec_name)
            self._emit(type="weekly_purchase_section", section=sec_name, status="done")
            _reset_between()
            return True

        mall_sections = (
            ("consignment", "execute_consignment"),
            ("scales", "execute_scales"),
            ("bondlings", "execute_bondlings"),
            ("special_room", "execute_special"),
            ("honor_room", "execute_honor"),
            ("friendship_points", "execute_friendship"),
            ("medal_room", "execute_medal"),
            ("charisma", "execute_charisma"),
        )
        enabled_set = set(enabled)
        enabled_mall = [(name, meth) for name, meth in mall_sections if name in enabled_set]

        with guard_ctx:
            # 若启动时停留在未启用的千物宝库弹窗内，先安全关闭弹窗回到珍旅居，避免干扰后续导航
            if "thousand_things" not in enabled_set and (
                current_page == "page_collective_missions" or self._rule_appears("I_TT_CHECK")
            ):
                for _ in range(2):
                    if self._rule_appears("I_TT_ENTER") or self._rule_appears("I_CHECK_MAIN"):
                        break
                    closed = False
                    for close_attr in ("I_UI_BACK_RED", "I_CM_CLOSE"):
                        rule_obj = getattr(runner, close_attr, None)
                        if rule_obj is not None and callable(getattr(runner, "appear_then_click", None)):
                            try:
                                if runner.appear_then_click(rule_obj, interval=0.8):
                                    closed = True
                                    time.sleep(0.5)
                                    if callable(getattr(runner, "screenshot", None)):
                                        runner.screenshot()
                                    break
                            except Exception:
                                pass
                    if not closed:
                        break

            if "thousand_things" in enabled_set and not interrupted:
                _run_section("thousand_things", "execute_tt", wp_cfg.thousand_things)
            if "shrine" in enabled_set and not interrupted:
                ok_shrine = _run_section("shrine", "execute_shrine", wp_cfg.shrine)
                if ok_shrine or self._rule_appears("I_S_NEXT_PERIOD"):
                    self._wp_exit_shrine_to_summon(runner)
            if "guild_store" in enabled_set and not interrupted:
                _run_section("guild_store", "execute_guild", wp_cfg.guild_store)
            if "itachi_coin_shop" in enabled_set and not interrupted:
                ok_itachi = _run_section("itachi_coin_shop", "execute_itachi_coin_shop", wp_cfg.itachi_coin_shop)
                if not ok_itachi and not interrupted:
                    # 若鼬乐币商店异常残留未关闭的礼盒弹窗或停留在 page_itachi_shop，先安全收尾再进商店，
                    # 防止残留弹窗导致后续 enter_mall 触发 Recovery reached main 连坐失败 6 个杂货铺/蛇皮模块。
                    _reset_between()
                    try:
                        from module.atom.click import RuleClick
                        if callable(getattr(runner, "screenshot", None)):
                            runner.screenshot()
                        if not self._rule_appears("I_CHECK_MAIN", "I_ITACHI_SHOP_CHECK", "I_CHECK_CHESS"):
                            dismiss_click = RuleClick((1000, 660, 1, 1), (1000, 660, 1, 1), name="itachi_fail_dismiss")
                            if callable(getattr(runner, "click", None)):
                                runner.click(dismiss_click)
                                time.sleep(0.6)
                                if callable(getattr(runner, "screenshot", None)):
                                    runner.screenshot()
                        if self._rule_appears("I_ITACHI_SHOP_CLOSE") and callable(getattr(runner, "appear_then_click", None)):
                            runner.appear_then_click(getattr(runner, "I_ITACHI_SHOP_CLOSE"), interval=0.5)
                            time.sleep(0.5)
                    except Exception:
                        pass
                    _reset_between()

            if enabled_mall and not interrupted:
                goto_fn = getattr(runner, "goto_page", None)
                mall_entered = False
                if callable(goto_fn):
                    try:
                        from tasks.GameUi.page import page_mall, page_mall_recommend
                    except Exception:
                        page_mall, page_mall_recommend = "page_mall", "page_mall_recommend"
                    _reset_between()
                    last_mall_exc = None
                    for mall_try in range(2):
                        try:
                            try:
                                goto_fn(page_mall_recommend, confirm_wait=2.5, accepted_pages=(page_mall,))
                            except TypeError:
                                goto_fn(page_mall_recommend)
                            mall_entered = True
                            last_mall_exc = None
                            break
                        except Exception as exc:
                            last_mall_exc = exc
                            # 若首次 goto_page 因前序商店残留弹窗触发了 ESC 恢复并已回到庭院（Recovery reached main），
                            # 清理状态后再从庭院重新进入商城一次，避免连坐跳过全部 6 个商城子模块。
                            if mall_try == 0 and "Recovery reached main" in str(exc):
                                _reset_between()
                                try:
                                    if callable(getattr(runner, "screenshot", None)):
                                        runner.screenshot()
                                except Exception:
                                    pass
                                continue
                            break
                    if not mall_entered and last_mall_exc is not None:
                        err = f"enter_mall:{type(last_mall_exc).__name__}: {last_mall_exc}"
                        for sec_name, _ in enabled_mall:
                            self._wp_failed_sections.append({"section": sec_name, "error": err})
                            self._emit(type="weekly_purchase_section", section=sec_name, status="failed", error=err)
                else:
                    mall_entered = True

                if mall_entered:
                    for sec_name, meth_name in enabled_mall:
                        if interrupted:
                            break
                        ok_mall_sec = _run_section(sec_name, meth_name)
                        if not ok_mall_sec and callable(getattr(runner, "appear_then_click", None)):
                            for close_attr in ("I_UI_BACK_RED", "I_CM_CLOSE"):
                                rule_obj = getattr(runner, close_attr, None)
                                if rule_obj is not None:
                                    try:
                                        if runner.appear_then_click(rule_obj, interval=0.5):
                                            time.sleep(0.4)
                                            break
                                    except Exception:
                                        pass
                    back_mall = getattr(runner, "back_mall", None)
                    if callable(back_mall) and not interrupted:
                        try:
                            if not self._rule_appears("I_CHECK_MALL", "I_CHECK_MAIN"):
                                back_mall()
                        except Exception:
                            pass

            # 尝试用 OAS 导航直接返回庭院（page_main）；即便失败也会交由 _return_courtyard 逐步安全返庭院
            if not interrupted:
                goto_fn = getattr(runner, "goto_page", None)
                if callable(goto_fn):
                    try:
                        from tasks.GameUi.page import page_main as _oas_page_main
                    except Exception:
                        _oas_page_main = "page_main"
                    _reset_between()
                    try:
                        goto_fn(_oas_page_main)
                    except Exception:
                        pass

        refreshed_page = current_page
        try:
            if callable(getattr(runner, "screenshot", None)):
                runner.screenshot()
            if self.live is not None and callable(getattr(self.live, "_identify_page", None)):
                ident = self.live._identify_page(settled=True)
                if ident is not None:
                    refreshed_page = ident
        except Exception:
            pass

        self._wp_executed = True
        self._wp_lifecycle_complete = True
        self._wp_all_succeeded = bool(
            not interrupted
            and not self._wp_failed_sections
            and set(enabled) <= (set(self._wp_completed_sections) | set(self._wp_skipped_sections))
        )
        if isinstance(stats, dict):
            stats["wp_enabled_sections"] = list(enabled)
            stats["wp_completed_sections"] = list(self._wp_completed_sections)
            stats["wp_failed_sections"] = list(self._wp_failed_sections)
            stats["wp_skipped_sections"] = list(skipped)
            stats["wp_enabled_count"] = len(enabled)
            stats["wp_completed_count"] = len(self._wp_completed_sections)
            stats["wp_failed_count"] = len(self._wp_failed_sections)
        self._emit(
            type="weekly_purchase_summary",
            enabled_sections=list(enabled),
            completed_sections=list(self._wp_completed_sections),
            failed_sections=list(self._wp_failed_sections),
            skipped_sections=list(skipped),
            all_succeeded=self._wp_all_succeeded,
        )
        reason = "weekly_purchase_completed" if self._wp_all_succeeded else "weekly_purchase_incomplete"
        return reason, refreshed_page

    @staticmethod
    def _dt_get_config(runner):
        cfg = getattr(runner, "config", None)
        if cfg is None:
            return None
        dt = getattr(cfg, "daily_trifles", None)
        if dt is not None:
            return dt
        model = getattr(cfg, "model", None)
        if model is not None:
            return getattr(model, "daily_trifles", None)
        return None

    @staticmethod
    def _dt_plan_enabled_sections(dt_cfg) -> tuple[list[str], list[str]]:
        """严格按用户 daily_trifles 配置解析启用的子项与跳过的子项。"""
        if dt_cfg is None:
            return [], []

        def _on(obj, attr: str) -> bool:
            return bool(getattr(obj, attr, False))

        def _pos_int(obj, attr: str) -> int:
            try:
                return max(0, int(getattr(obj, attr, 0) or 0))
            except (TypeError, ValueError):
                return 0

        tc = getattr(dt_cfg, "trifles_config", None)
        gd = getattr(dt_cfg, "guild_donate", None)
        checks: list[tuple[str, bool]] = [
            ("one_summon", bool(tc and _on(tc, "one_summon"))),
            ("courtyard_affairs", bool(tc and _on(tc, "courtyard_affairs"))),
            ("pickup_email", bool(tc and _on(tc, "pickup_email"))),
            ("guild_donate", bool(gd and _on(gd, "enable"))),
            ("luck_msg", bool(tc and _on(tc, "luck_msg"))),
            ("store", bool(tc and (_on(tc, "store_sign") or _pos_int(tc, "buy_sushi_count") > 0))),
        ]
        enabled = [name for name, active in checks if active]
        skipped = [name for name, active in checks if not active]
        return enabled, skipped

    def _dt_execute_configured_trifles(self, runner, current_page: Optional[str]) -> tuple[str, Optional[str]]:
        """严格按用户 daily_trifles 配置执行已启用每日琐事子项并收集真实结果。"""
        from contextlib import nullcontext

        dt_cfg = self._dt_get_config(runner)
        stats = getattr(self.live, "stats", None) if self.live is not None else None
        if dt_cfg is None:
            self._dt_executed = True
            self._dt_lifecycle_complete = True
            self._dt_all_succeeded = False
            self._dt_enabled_sections = []
            self._dt_completed_sections = []
            self._dt_skipped_sections = []
            self._dt_failed_sections = [{"section": "config", "error": "missing_daily_trifles_config"}]
            if isinstance(stats, dict):
                stats["dt_enabled_sections"] = []
                stats["dt_completed_sections"] = []
                stats["dt_failed_sections"] = list(self._dt_failed_sections)
                stats["dt_skipped_sections"] = []
                stats["dt_enabled_count"] = 0
                stats["dt_completed_count"] = 0
                stats["dt_failed_count"] = 1
            self._emit(
                type="daily_trifles_summary",
                enabled_sections=[],
                completed_sections=[],
                failed_sections=list(self._dt_failed_sections),
                skipped_sections=[],
                all_succeeded=False,
            )
            return "daily_trifles_incomplete", current_page

        enabled, skipped = self._dt_plan_enabled_sections(dt_cfg)
        self._dt_enabled_sections = list(enabled)
        self._dt_skipped_sections = list(skipped)
        self._dt_completed_sections = []
        self._dt_failed_sections = []
        self._emit(
            type="daily_trifles_plan",
            enabled_sections=list(enabled),
            skipped_sections=list(skipped),
        )
        if not enabled:
            self._dt_executed = True
            self._dt_lifecycle_complete = True
            self._dt_all_succeeded = True
            if isinstance(stats, dict):
                stats["dt_enabled_sections"] = []
                stats["dt_completed_sections"] = []
                stats["dt_failed_sections"] = []
                stats["dt_skipped_sections"] = list(skipped)
                stats["dt_enabled_count"] = 0
                stats["dt_completed_count"] = 0
                stats["dt_failed_count"] = 0
            self._emit(
                type="daily_trifles_summary",
                enabled_sections=[],
                completed_sections=[],
                failed_sections=[],
                skipped_sections=list(skipped),
                all_succeeded=True,
            )
            return "nothing_to_do", current_page

        guard_ctx = nullcontext()
        dev = getattr(runner, "device", None)
        if dev is not None and getattr(dev, "_task_flow_guard", None) is None:
            try:
                from module.script.task_flow_guard import TaskFlowGuard
                guard_ctx = TaskFlowGuard(runner, dev, command="DailyTrifles")
            except Exception:
                guard_ctx = nullcontext()

        interrupted = False
        section_methods = (
            ("one_summon", "run_one_summon"),
            ("courtyard_affairs", "run_courtyard_affairs"),
            ("pickup_email", "run_pickup_email"),
            ("guild_donate", "run_guild_donate"),
            ("luck_msg", "run_luck_msg"),
            ("store", "run_store"),
        )
        enabled_set = set(enabled)

        def _reset_between() -> None:
            self._reset_device_stuck_timer()
            self._clear_device_click_history()

        def _save_config() -> None:
            cfg = getattr(runner, "config", None)
            save_fn = getattr(cfg, "save", None)
            if callable(save_fn):
                try:
                    save_fn()
                except Exception:
                    pass

        def _recover_to_main() -> None:
            goto_fn = getattr(runner, "goto_page", None)
            if not callable(goto_fn):
                return
            try:
                from tasks.GameUi.page import page_main as _oas_page_main
            except Exception:
                _oas_page_main = "page_main"
            _reset_between()
            try:
                goto_fn(_oas_page_main)
            except Exception:
                pass

        def _run_section(sec_name: str, meth_name: str) -> bool:
            nonlocal interrupted
            if self._kekkai_stop_requested():
                interrupted = True
                return False
            fn = getattr(runner, meth_name, None)
            if not callable(fn):
                err = f"missing_executor:{sec_name}"
                self._dt_failed_sections.append({"section": sec_name, "error": err})
                self._emit(type="daily_trifles_section", section=sec_name, status="failed", error=err)
                return False
            _reset_between()
            self._emit(type="daily_trifles_section", section=sec_name, status="started")
            try:
                fn()
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._dt_failed_sections.append({"section": sec_name, "error": err})
                self._emit(type="daily_trifles_section", section=sec_name, status="failed", error=err)
                _save_config()
                _reset_between()
                _recover_to_main()
                return False
            _save_config()
            self._dt_completed_sections.append(sec_name)
            self._emit(type="daily_trifles_section", section=sec_name, status="done")
            _reset_between()
            return True

        with guard_ctx:
            try:
                for sec_name, meth_name in section_methods:
                    if sec_name not in enabled_set:
                        continue
                    if interrupted:
                        break
                    _run_section(sec_name, meth_name)
            finally:
                _save_config()

            if not interrupted:
                _recover_to_main()

        refreshed_page = current_page
        try:
            if callable(getattr(runner, "screenshot", None)):
                runner.screenshot()
            if self.live is not None and callable(getattr(self.live, "_identify_page", None)):
                ident = self.live._identify_page(settled=True)
                if ident is not None:
                    refreshed_page = ident
        except Exception:
            pass

        self._dt_executed = True
        self._dt_lifecycle_complete = True
        self._dt_all_succeeded = bool(
            not interrupted
            and not self._dt_failed_sections
            and len(self._dt_completed_sections) == len(enabled)
        )
        if isinstance(stats, dict):
            stats["dt_enabled_sections"] = list(enabled)
            stats["dt_completed_sections"] = list(self._dt_completed_sections)
            stats["dt_failed_sections"] = list(self._dt_failed_sections)
            stats["dt_skipped_sections"] = list(skipped)
            stats["dt_enabled_count"] = len(enabled)
            stats["dt_completed_count"] = len(self._dt_completed_sections)
            stats["dt_failed_count"] = len(self._dt_failed_sections)
        self._emit(
            type="daily_trifles_summary",
            enabled_sections=list(enabled),
            completed_sections=list(self._dt_completed_sections),
            failed_sections=list(self._dt_failed_sections),
            skipped_sections=list(skipped),
            all_succeeded=self._dt_all_succeeded,
        )
        reason = "daily_trifles_completed" if self._dt_all_succeeded else "daily_trifles_incomplete"
        return reason, refreshed_page

    def _duel_passive_prompt_ignore_action(self, runner, page: Optional[str]) -> Optional[str]:
        """识别斗技页「部分被动阴阳术已卸下，是否一键装备？」弹窗并返回点击「忽略」动作。"""
        if runner is None or page not in ("page_duel", None):
            return None
        if self._any_battle_or_settlement_visible():
            return None
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None or getattr(img, "ndim", 0) != 3:
            return None
        try:
            from module.atom.click import RuleClick
            from module.atom.ocr import RuleOcr
            modal_ocr = getattr(self, "_duel_passive_modal_ocr", None)
            if modal_ocr is None:
                modal_ocr = RuleOcr(
                    roi=(410, 270, 460, 210),
                    area=(410, 270, 460, 210),
                    mode="Full",
                    method="Default",
                    keyword="",
                    name="duel_passive_modal",
                )
                self._duel_passive_modal_ocr = modal_ocr
            items = modal_ocr.detect_and_ocr(img, logDisplay=False) or []
            joined = "".join(str(getattr(it, "ocr_text", "") or "").replace(" ", "") for it in items)
            if not joined or "忽略" not in joined:
                return None
            if not any(k in joined for k in ("被动阴阳术", "阴阳术已卸下", "一键装备", "未佩戴御魂")):
                return None
            ignore_box = (465, 415, 120, 46)
            for it in items:
                txt = str(getattr(it, "ocr_text", "") or "").replace(" ", "").strip()
                if "忽略" in txt and getattr(it, "box", None) is not None:
                    try:
                        mx, my = it.box.mean(axis=0)
                        cx = int(mx) + 410
                        cy = int(my) + 270
                        ignore_box = (max(0, cx - 45), max(0, cy - 20), 90, 40)
                        break
                    except Exception:
                        pass
            setattr(
                runner,
                "C_DUEL_PASSIVE_IGNORE",
                RuleClick(roi_front=ignore_box, roi_back=ignore_box, name="duel_passive_ignore"),
            )
            return "click:C_DUEL_PASSIVE_IGNORE"
        except Exception:
            return None

    def _already_in_team_exit_action(self, runner, page: Optional[str]) -> Optional[str]:
        """识别通用旧队伍冲突弹窗「检测到您已经在队伍中了，请选择返回旧队伍还是退出当前队伍。」并返回点击右侧黄色「退出」动作。"""
        if runner is None or page in ("page_main", "page_battle", "page_battle_result", "page_reward"):
            return None
        if self._any_battle_or_settlement_visible():
            return None
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None or getattr(img, "ndim", 0) != 3:
            return None
        if int(img.shape[0]) < 480 or int(img.shape[1]) < 880:
            return None
        try:
            from module.atom.click import RuleClick
            from module.atom.ocr import RuleOcr
            modal_ocr = getattr(self, "_already_in_team_modal_ocr", None)
            if modal_ocr is None:
                modal_ocr = RuleOcr(
                    roi=(340, 220, 600, 290),
                    area=(340, 220, 600, 290),
                    mode="Full",
                    method="Default",
                    keyword="",
                    name="already_in_team_modal",
                )
                self._already_in_team_modal_ocr = modal_ocr
            items = modal_ocr.detect_and_ocr(img, logDisplay=False) or []
            joined = "".join(str(getattr(it, "ocr_text", "") or "").replace(" ", "") for it in items)
            if not joined or "退出游戏" in joined:
                return None
            matched = (
                "已经在队伍中" in joined
                or "返回旧队伍" in joined
                or "退出当前队伍" in joined
                or ("返回队伍" in joined and "退出" in joined)
            )
            if not matched:
                return None
            exit_box = (680, 412, 145, 50)
            for it in items:
                txt = str(getattr(it, "ocr_text", "") or "").replace(" ", "").strip()
                if (
                    "退出" in txt
                    and not any(bad in txt for bad in ("队伍", "当前", "返回", "游戏"))
                    and getattr(it, "box", None) is not None
                ):
                    try:
                        mx, my = it.box.mean(axis=0)
                        cx = int(mx) + 340
                        cy = int(my) + 220
                        if cx >= 600 and cy >= 380:
                            exit_box = (max(0, cx - 55), max(0, cy - 22), 110, 44)
                            break
                    except Exception:
                        pass
            setattr(
                runner,
                "C_ALREADY_IN_TEAM_EXIT",
                RuleClick(roi_front=exit_box, roi_back=exit_box, name="already_in_team_exit"),
            )
            return "click:C_ALREADY_IN_TEAM_EXIT"
        except Exception:
            return None

    def _expansion_pack_download_action(self, runner, page: Optional[str]) -> Optional[str]:
        """识别资源扩展包下载弹窗（如「「式神音频」扩展包下载」）并安全勾选「30天内不再提醒」后点击左侧红色「取消」，严禁点击右侧「下载」。"""
        if runner is None or page in ("page_battle", "page_battle_result", "page_reward"):
            return None
        if self._any_battle_or_settlement_visible():
            return None
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None or getattr(img, "ndim", 0) != 3:
            return None
        if int(img.shape[0]) < 560 or int(img.shape[1]) < 960:
            return None
        try:
            from module.atom.click import RuleClick
            from module.atom.ocr import RuleOcr
            modal_ocr = getattr(self, "_expansion_pack_modal_ocr", None)
            if modal_ocr is None:
                modal_ocr = RuleOcr(
                    roi=(300, 140, 680, 440),
                    area=(300, 140, 680, 440),
                    mode="Full",
                    method="Default",
                    keyword="",
                    name="expansion_pack_modal",
                )
                self._expansion_pack_modal_ocr = modal_ocr
            items = modal_ocr.detect_and_ocr(img, logDisplay=False) or []
            joined = "".join(str(getattr(it, "ocr_text", "") or "").replace(" ", "") for it in items)
            if not joined or "退出游戏" in joined:
                self._expansion_pack_cancel_pending = False
                return None
            matched = (
                "扩展包下载" in joined
                or ("扩展包" in joined and ("是否下载" in joined or "后台下载" in joined))
                or ("30天内不再提醒" in joined and "取消" in joined and "下载" in joined)
            )
            if not matched:
                self._expansion_pack_cancel_pending = False
                return None

            # 步骤 1：若存在「30天内不再提醒」且本轮尚未勾选，先点一次左侧单选框，避免 30 天内反复弹窗阻断任务。
            if not bool(getattr(self, "_expansion_pack_suppress_tapped", False)):
                for it in items:
                    txt = str(getattr(it, "ocr_text", "") or "").replace(" ", "")
                    if "不再提醒" in txt:
                        chk_box = (420, 404, 28, 28)
                        box = getattr(it, "box", None)
                        if box is not None:
                            try:
                                x0 = int(min(pt[0] for pt in box)) + 300
                                cy = int(sum(pt[1] for pt in box) / len(box)) + 140
                                if 440 <= x0 <= 560 and 370 <= cy <= 470:
                                    chk_box = (max(0, x0 - 48), max(0, cy - 14), 28, 28)
                            except Exception:
                                pass
                        setattr(
                            runner,
                            "C_EXPANSION_PACK_SUPPRESS",
                            RuleClick(roi_front=chk_box, roi_back=chk_box, name="expansion_pack_suppress"),
                        )
                        self._expansion_pack_suppress_tapped = True
                        self._expansion_pack_cancel_pending = True
                        return "click:C_EXPANSION_PACK_SUPPRESS"

            # 步骤 2：点击左侧红色「取消」（严禁点击右侧 x>=640 的黄色「下载」按钮）。
            cancel_box = (410, 486, 150, 48)
            for it in items:
                txt = str(getattr(it, "ocr_text", "") or "").replace(" ", "").strip()
                if "取消" in txt and len(txt) <= 4 and getattr(it, "box", None) is not None:
                    try:
                        mx, my = it.box.mean(axis=0)
                        cx = int(mx) + 300
                        cy = int(my) + 140
                        if 360 <= cx <= 620 and cy >= 440:
                            cancel_box = (max(0, cx - 65), max(0, cy - 22), 130, 44)
                            break
                    except Exception:
                        pass
            setattr(
                runner,
                "C_EXPANSION_PACK_CANCEL",
                RuleClick(roi_front=cancel_box, roi_back=cancel_box, name="expansion_pack_cancel"),
            )
            self._expansion_pack_cancel_pending = False
            return "click:C_EXPANSION_PACK_CANCEL"
        except Exception:
            return None

    def _stray_summon_result_confirm_action(self, runner, page: Optional[str]) -> Optional[str]:
        """识别意外滞留的十连/单抽召唤结算页（「确定」+「再次召唤」），只点左侧「确定」安全退出，严禁误点「再次召唤」。"""
        if runner is None or page is not None:
            return None
        if self._any_battle_or_settlement_visible():
            return None
        img = getattr(getattr(runner, "device", None), "image", None)
        if img is None or getattr(img, "ndim", 0) != 3:
            return None
        try:
            from module.atom.click import RuleClick
            from module.atom.ocr import RuleOcr
            sum_ocr = getattr(self, "_summon_result_bottom_ocr", None)
            if sum_ocr is None:
                sum_ocr = RuleOcr(
                    roi=(400, 605, 480, 85),
                    area=(400, 605, 480, 85),
                    mode="Full",
                    method="Default",
                    keyword="",
                    name="summon_result_bottom",
                )
                self._summon_result_bottom_ocr = sum_ocr
            items = sum_ocr.detect_and_ocr(img, logDisplay=False) or []
            joined = "".join(str(getattr(it, "ocr_text", "") or "").replace(" ", "") for it in items)
            if "确定" not in joined or "再次召唤" not in joined:
                return None
            confirm_box = (445, 625, 120, 44)
            for it in items:
                txt = str(getattr(it, "ocr_text", "") or "").replace(" ", "").strip()
                if "确定" in txt and "再次召唤" not in txt and getattr(it, "box", None) is not None:
                    try:
                        mx, my = it.box.mean(axis=0)
                        cx = int(mx) + 400
                        cy = int(my) + 605
                        if cx < 640:
                            confirm_box = (max(0, cx - 45), max(0, cy - 20), 90, 40)
                            break
                    except Exception:
                        pass
            setattr(
                runner,
                "C_RESULT_PANEL_CONFIRM_EXIT",
                RuleClick(roi_front=confirm_box, roi_back=confirm_box, name="result_panel_confirm_exit"),
            )
            return "click:C_RESULT_PANEL_CONFIRM_EXIT"
        except Exception:
            return None

    def _handle_task_oas_lifecycle(self, state, page: Optional[str]) -> Optional[tuple[str, float, str]]:
        """针对 9 项已通过 OAS 源码确诊流程卡点的任务提供确定性 OAS 闭环动作，避免死循环耗尽预算。"""
        if self.live is None or getattr(self.live, "runner", None) is None:
            return None
        runner = self.live.runner
        last_changed = getattr(state, "last_changed", None)

        def _act(label: str, conf: float = 0.96, source: str = "oas_modal_action") -> tuple[str, float, str]:
            self._unban_labels(label)
            self._clear_device_click_history()
            self._recent_actions.append(label)
            return label, conf, source

        def _return_courtyard(reason: str) -> Optional[tuple[str, float, str]]:
            self._latch_generic_courtyard_return(page, reason, hook_name="_queue_progress_stop")
            res = self._drive_generic_courtyard_return(page, last_changed=last_changed)
            if res is not None and res[0] is None and res[2] in ("courtyard_return_wait_stop", "courtyard_return_wait_transition"):
                if res[2] == "courtyard_return_wait_stop" and self.task == "DailyTrifles" and self.live is not None and self._dt_all_succeeded:
                    setattr(self.live, "_dt_courtyard_done", True)
                return None, 1.0, "cooldown_exhausted"
            return res

        def _wait(reason_tag: str, sleep_s: float = 0.6) -> tuple[None, float, str]:
            """在匹配中/对手选人/组队等队友/宴会/集结期间安全等待一拍（不计入 abstain、不触发 60s stuck 逃逸）。"""
            self._reset_device_stuck_timer()
            if sleep_s > 0 and getattr(getattr(runner, "device", None), "image", None) is not None:
                time.sleep(sleep_s)
            self._emit(type="lifecycle_wait", task=self.task, page=page, reason=reason_tag)
            return None, 1.0, "cooldown_exhausted"

        # 0. 通用剧情/动画过场「跳过」处理（覆盖任意任务首次进入剧情如彼世逢魔/英杰试炼/秘闻/探索等）
        if page is None and not self._any_battle_or_settlement_visible():
            if getattr(self, "_story_skip_clicked_at", 0.0) and (time.monotonic() - self._story_skip_clicked_at) < 12.0:
                for conf_btn in ("I_UI_CONFIRM_YES", "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL"):
                    if self._rule_appears(conf_btn):
                        self._story_skip_clicked_at = 0.0
                        return _act(f"click:{conf_btn}")
            if self._rule_appears("I_SKIP"):
                self._story_skip_clicked_at = time.monotonic()
                return _act("click:I_SKIP")
            try:
                img = getattr(getattr(runner, "device", None), "image", None)
                if img is not None and getattr(img, "ndim", 0) == 3:
                    skip_ocr = getattr(self, "_story_skip_ocr", None)
                    if skip_ocr is None:
                        from module.atom.ocr import RuleOcr
                        skip_ocr = RuleOcr(
                            roi=(1115, 15, 155, 70),
                            area=(1140, 26, 95, 42),
                            mode="Single",
                            method="Default",
                            keyword="跳过",
                            name="story_skip_top_right",
                        )
                        self._story_skip_ocr = skip_ocr
                    txt = str(skip_ocr.ocr(img) or "")
                    if "跳过" in txt:
                        if not hasattr(runner, "C_STORY_SKIP_TOP_RIGHT"):
                            from module.atom.click import RuleClick
                            setattr(
                                runner,
                                "C_STORY_SKIP_TOP_RIGHT",
                                RuleClick(
                                    roi_front=(1155, 32, 62, 30),
                                    roi_back=(1155, 32, 62, 30),
                                    name="story_skip_top_right",
                                ),
                            )
                        self._story_skip_clicked_at = time.monotonic()
                        return _act("click:C_STORY_SKIP_TOP_RIGHT")
                    # 宠物战后「发现宝藏」等额外奖励弹窗（page=None），识别标题后点右侧暗区安全关闭
                    treasure_ocr = getattr(self, "_pet_treasure_ocr", None)
                    if treasure_ocr is None:
                        from module.atom.ocr import RuleOcr
                        treasure_ocr = RuleOcr(
                            roi=(420, 115, 440, 115),
                            area=(420, 115, 440, 115),
                            mode="Single",
                            method="Default",
                            keyword="发现宝藏",
                            name="pet_treasure_title",
                        )
                        self._pet_treasure_ocr = treasure_ocr
                    t_txt = str(treasure_ocr.ocr(img) or "")
                    if any(k in t_txt for k in ("发现宝藏", "宝藏", "获得奖励")):
                        from module.atom.click import RuleClick
                        boxes = ((1120, 220, 90, 90), (1120, 480, 90, 90), (95, 170, 90, 90))
                        rot = int(getattr(self, "_pet_treasure_rot", 0) or 0)
                        self._pet_treasure_rot = rot + 1
                        cname = f"C_PET_TREASURE_DISMISS_{rot % 3}"
                        if not hasattr(runner, cname):
                            box = boxes[rot % 3]
                            setattr(runner, cname, RuleClick(roi_front=box, roi_back=box, name=cname.lower()))
                        return _act(f"click:{cname}")
            except Exception:
                pass

        # 0b. 跨任务安全清理前序遗留画面：
        #     1) 百鬼棋局结算页（page_chess_result：含阶段二「第X名 点击空白处继续」与阶段三「百鬼棋局 · 第X名 返回大厅」积分榜）；
        #     2) 非百鬼棋局/每周采购任务误落入棋局大厅或鼬乐园（page_chess / page_entertainment）直接左上角返回；
        #     3) 非斗技任务误落入斗技页且被「部分被动阴阳术已卸下」弹窗遮挡时，先点「忽略」解除遮挡；
        #     4) 意外滞留的召唤结算页（「确定」+「再次召唤」）只点左侧「确定」安全退出，绝不误点「再次召唤」。
        if self.task != "Chess":
            if page == "page_chess_result" or self._rule_appears(
                "I_CHESS_RANK_GOTO_LOBBY", "I_CHECK_CHESS_RANK", "I_CHESS_EXIT_TO_LOBBY", "I_CHESS_EXIT_TO_LOBBY_2"
            ):
                for chess_btn in ("I_CHESS_RANK_GOTO_LOBBY", "I_CHESS_EXIT_TO_LOBBY", "I_CHESS_EXIT_TO_LOBBY_2"):
                    if self._rule_appears(chess_btn):
                        return _act(f"click:{chess_btn}")
                try:
                    from module.atom.click import RuleClick
                    if not hasattr(runner, "C_CHESS_RESULT_CONTINUE"):
                        setattr(
                            runner,
                            "C_CHESS_RESULT_CONTINUE",
                            RuleClick(
                                roi_front=(580, 660, 120, 35),
                                roi_back=(580, 660, 120, 35),
                                name="chess_result_continue",
                            ),
                        )
                    return _act("click:C_CHESS_RESULT_CONTINUE")
                except Exception:
                    pass
            if self.task != "WeeklyPurchase" and page in ("page_chess", "page_entertainment"):
                for back_btn in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW"):
                    if self._rule_appears(back_btn):
                        return _act(f"click:{back_btn}")
        if self.task != "Duel" and page == "page_duel":
            duel_ignore_lab = self._duel_passive_prompt_ignore_action(runner, page)
            if duel_ignore_lab:
                return _act(duel_ignore_lab)
        if page is None and not self._any_battle_or_settlement_visible():
            summon_confirm_lab = self._stray_summon_result_confirm_action(runner, page)
            if summon_confirm_lab:
                return _act(summon_confirm_lab)
        #     5) 非版本活动任务误停留在前序版本活动页面（绮想之夜/安可合战/活动主页/旧地图/事件弹窗/活动总览），
        #        直接 0-LLM 逐级退出返回庭院，避免在 page=None 上耗 3 分钟调大模型（回归：4588be75 / 2c597a25）。
        if (
            self.task not in ("VersionActivity", "MomentActivity", "ActivityShikigami", "Moonlight", "MetaDemon", "FrogBoss")
            and page in (None, "page_act_list", "page_activity")
            and not self._any_battle_or_settlement_visible()
        ):
            va_stray = self._va_analyze_frame(runner)
            va_stray_page = va_stray.get("page") if isinstance(va_stray, dict) else None
            if va_stray_page == "page_version_activity_event":
                return _act(self._wq_ensure_click_rule(runner, "C_VA_EVENT_CLOSE", (1208, 78, 32, 30)))
            if va_stray_page in (
                "page_version_activity_explore",
                "page_version_activity_map",
                "page_version_activity_hub",
                "page_version_activity_trial",
                "page_act_list",
            ):
                for back_btn in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW"):
                    if self._rule_appears(back_btn):
                        return _act(f"click:{back_btn}")
                return _act(self._wq_ensure_click_rule(runner, "C_VA_TOPLEFT_BACK", (18, 16, 47, 46)))

        # 1. FallenSun（日轮之陨）：修复 page_awake_zones 误判，按配置选层（壹层/贰层/叁层/日蚀）并点挑战
        if self.task == "FallenSun" and page == "page_soul_zones":
            if self._rule_appears("I_FALLEN_SUN_FIRE"):
                fs_layer = self._oas_cfg_str("fallen_sun_config", "layer")
                self._select_oas_layer_once(runner, fs_layer, "FallenSun:layer")
                lock_act = self._sync_team_lock_once(
                    runner, "I_FALLEN_SUN_LOCK", "I_FALLEN_SUN_UNLOCK", key="FallenSun:lock"
                )
                if lock_act:
                    return _act(lock_act)
                return _act("click:I_FALLEN_SUN_FIRE")
            if self._rule_appears("I_FALLEN_SUN"):
                return _act("click:I_FALLEN_SUN")

        # 1b. Orochi（八岐大蛇）：按 OAS 配置选层（拾层/悲鸣/神罚/虚无等）与锁阵容后再点挑战
        if self.task == "Orochi" and page in ("page_soul_zones", "page_orochi"):
            if self._rule_appears("I_OROCHI_FIRE", "I_OROCHI_WILD_FIRE"):
                orochi_layer = self._oas_cfg_str("orochi_config", "layer")
                self._select_oas_layer_once(runner, orochi_layer, "Orochi:layer")
                lock_act = self._sync_team_lock_once(
                    runner, "I_OROCHI_LOCK", "I_OROCHI_UNLOCK", key="Orochi:lock"
                )
                if lock_act:
                    return _act(lock_act)
                user_status = self._oas_cfg_str("orochi_config", "user_status")
                fire_order = (
                    ("I_OROCHI_WILD_FIRE", "I_OROCHI_FIRE")
                    if user_status == "wild"
                    else ("I_OROCHI_FIRE", "I_OROCHI_WILD_FIRE")
                )
                for orochi_fire in fire_order:
                    if self._rule_appears(orochi_fire):
                        return _act(f"click:{orochi_fire}")
            elif self._rule_appears("I_OROCHI"):
                return _act("click:I_OROCHI")

        # 1b2. TrueOrochi（真·八岐大蛇）：优先进入真蛇入口（I_FIND_TS）完成真蛇建房与战斗结算；
        #      若当前无真蛇图标且开启挑战十层触发（默认开启），自动选拾层挑战大蛇以完成战斗结算闭环。
        if self.task == "TrueOrochi" and not self._generic_battle_saw_settlement:
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_EXPLORATION"):
                return _act("click:I_MAIN_GOTO_EXPLORATION")
            if page == "page_exploration" and self._rule_appears("I_EXPLORATION_GOTO_SOUL_ZONE"):
                return _act("click:I_EXPLORATION_GOTO_SOUL_ZONE")
            if self._rule_appears("I_GREED_GHOST", "I_ST_FRAME"):
                self._note_battle_settlement_outcome("win")
                self._record_settlement_observation("page_reward")
                btn_ts_settle = "I_ST_FRAME" if self._rule_appears("I_ST_FRAME") else "I_GREED_GHOST"
                self._emit(
                    type="battle_settlement",
                    task=self.task,
                    page="page_battle_result",
                    outcome="win",
                    selected=f"click:{btn_ts_settle}",
                )
                return _act(f"click:{btn_ts_settle}", source="battle_settlement_click")
            if self._rule_appears("I_ST_AUTO_FALSE"):
                self._generic_battle_entered = True
                return _act("click:I_ST_AUTO_FALSE")
            if self._rule_appears("I_ST_FIRE_PREPARE"):
                return self._mark_prepare_click("click:I_ST_FIRE_PREPARE", page or "page_battle_prepare")
            if getattr(self, "_to_entered_true_flow", False):
                from module.atom.click import RuleClick
                for ts_cfm in ("I_ST_FIRE_CONFIRM", "I_UI_CONFIRM_YES", "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL"):
                    if self._rule_appears(ts_cfm):
                        return _act(f"click:{ts_cfm}")
                if self._rule_appears("I_EXIT_ENSURE_NEW", "I_EXIT_ENSURE"):
                    setattr(
                        runner,
                        "C_TS_FIRE_CONFIRM",
                        RuleClick(roi_front=(765, 412, 70, 38), roi_back=(765, 412, 70, 38), name="ts_fire_confirm"),
                    )
                    return _act("click:C_TS_FIRE_CONFIRM")
                for priv_false in ("I_ENSURE_PRIVATE_FALSE", "I_ENSURE_PRIVATE_FALSE_2"):
                    if self._rule_appears(priv_false):
                        self._ts_private_ocr_clicked = True
                        return _act(f"click:{priv_false}")
                for cr_btn in ("I_ST_CREATE_ROOM", "I_CREATE_ENSURE", "I_CREATE_ENSURE_2"):
                    if self._rule_appears(cr_btn):
                        return _act(f"click:{cr_btn}")
                # 兼容新版弹窗皮肤：识别真蛇体力挑战确认弹窗（左红取消/右金确定）与新版建房「不公开 / 创建」弹窗
                try:
                    img_ts = getattr(getattr(runner, "device", None), "image", None)
                    if img_ts is not None and getattr(img_ts, "ndim", 0) == 3 and img_ts.shape[0] >= 650 and img_ts.shape[1] >= 1200:
                        import numpy as np
                        from module.atom.ocr import RuleOcr
                        ts_m_ocr = getattr(self, "_ts_modal_ocr", None)
                        if ts_m_ocr is None:
                            ts_m_ocr = RuleOcr(
                                roi=(340, 190, 600, 440),
                                area=(340, 190, 600, 440),
                                mode="Full",
                                method="Default",
                                keyword="",
                                name="ts_prebattle_modal",
                            )
                            self._ts_modal_ocr = ts_m_ocr
                        boxed = ts_m_ocr.detect_and_ocr(img_ts, logDisplay=False) or []
                        modal_txt = "".join(str(getattr(r, "ocr_text", "") or "") for r in boxed)
                        safe_modal = not any(bad in modal_txt for bad in ("勾玉", "魂玉", "购买", "充值", "退出"))
                        if safe_modal:
                            for r in boxed:
                                rtxt = str(getattr(r, "ocr_text", "") or "")
                                pts = getattr(r, "box", None)
                                if pts is None:
                                    continue
                                bx = int(min(p[0] for p in pts)) + 340
                                by = int(min(p[1] for p in pts)) + 190
                                bw = max(28, int(max(p[0] for p in pts) - min(p[0] for p in pts)))
                                bh = max(24, int(max(p[1] for p in pts) - min(p[1] for p in pts)))
                                if ("确定" in rtxt or "确认" in rtxt) and bx >= 560 and by >= 350:
                                    setattr(
                                        runner,
                                        "C_TS_FIRE_CONFIRM",
                                        RuleClick(roi_front=(bx, by, bw, bh), roi_back=(bx, by, bw, bh), name="ts_fire_confirm"),
                                    )
                                    return _act("click:C_TS_FIRE_CONFIRM")
                            arr_ts = np.asarray(img_ts)
                            left_p = arr_ts[410:450, 450:510].astype("float32")
                            right_p = arr_ts[410:450, 770:830].astype("float32")
                            lr, lg, lb = left_p[..., 0].mean(), left_p[..., 1].mean(), left_p[..., 2].mean()
                            rr, rg, rb = right_p[..., 0].mean(), right_p[..., 1].mean(), right_p[..., 2].mean()
                            if (
                                lr > 140
                                and (lr - (lg + lb) / 2) > 35
                                and rr > 150
                                and rg > 120
                                and rb < 140
                                and ((rr + rg) / 2 - rb) > 45
                            ):
                                setattr(
                                    runner,
                                    "C_TS_FIRE_CONFIRM",
                                    RuleClick(roi_front=(770, 412, 60, 38), roi_back=(770, 412, 60, 38), name="ts_fire_confirm"),
                                )
                                return _act("click:C_TS_FIRE_CONFIRM")
                            if (
                                not getattr(self, "_ts_private_ocr_clicked", False)
                                and not self._rule_appears("I_ENSURE_PRIVATE", "I_ENSURE_PRIVATE_2")
                            ):
                                for r in boxed:
                                    rtxt = str(getattr(r, "ocr_text", "") or "")
                                    pts = getattr(r, "box", None)
                                    if pts is not None and "不公开" in rtxt:
                                        bx = int(min(p[0] for p in pts)) + 340
                                        by = int(min(p[1] for p in pts)) + 190
                                        bh = max(24, int(max(p[1] for p in pts) - min(p[1] for p in pts)))
                                        if by >= 340:
                                            self._ts_private_ocr_clicked = True
                                            cbox = (max(300, bx - 36), by, 30, bh)
                                            setattr(
                                                runner,
                                                "C_TS_PRIVATE_BOX",
                                                RuleClick(roi_front=cbox, roi_back=cbox, name="ts_private_box"),
                                            )
                                            return _act("click:C_TS_PRIVATE_BOX")
                            for r in boxed:
                                rtxt = str(getattr(r, "ocr_text", "") or "")
                                pts = getattr(r, "box", None)
                                if pts is not None and "创建" in rtxt:
                                    bx = int(min(p[0] for p in pts)) + 340
                                    by = int(min(p[1] for p in pts)) + 190
                                    bw = max(36, int(max(p[0] for p in pts) - min(p[0] for p in pts)))
                                    bh = max(28, int(max(p[1] for p in pts) - min(p[1] for p in pts)))
                                    if by >= 420:
                                        setattr(
                                            runner,
                                            "C_TS_CREATE_ROOM",
                                            RuleClick(roi_front=(bx, by, bw, bh), roi_back=(bx, by, bw, bh), name="ts_create_room"),
                                        )
                                        return _act("click:C_TS_CREATE_ROOM")
                except Exception:
                    pass
                if self._rule_appears("I_FIRE", "GI_FIRE"):
                    ts_fire = "I_FIRE" if self._rule_appears("I_FIRE") else "GI_FIRE"
                    return _act(f"click:{ts_fire}")
                if self._rule_appears("I_ST_FIRE"):
                    return _act("click:I_ST_FIRE")
            if page in ("page_soul_zones", "page_orochi"):
                if self._rule_appears("I_FIND_TS"):
                    self._to_entered_true_flow = True
                    return _act("click:I_FIND_TS")
                if self._rule_appears("I_OROCHI") and not self._rule_appears("I_OROCHI_FIRE", "I_OROCHI_WILD_FIRE"):
                    return _act("click:I_OROCHI")
                if self._rule_appears("I_OROCHI_FIRE", "I_OROCHI_WILD_FIRE"):
                    find_help = self._oas_cfg_bool("true_orochi_config", "find_true_orochi", default=True)
                    if find_help is False:
                        return _return_courtyard("not_open")
                    self._select_oas_layer_once(runner, "拾层", "TrueOrochi:layer10")
                    to_fire = "I_OROCHI_FIRE" if self._rule_appears("I_OROCHI_FIRE") else "I_OROCHI_WILD_FIRE"
                    return _act(f"click:{to_fire}")

        # 1b3. Secret（秘闻副本）：探索 -> 秘闻副本 -> 进入本章（I_SE_ENTER）-> 按配置/未通关层循环打通全部层数
        #      对齐 OAS Secret/script_task.py：自动查找「未通关」层（含下滑 S_SE_DOWN_SEIPE）-> 选层 -> 挑战 ->
        #      胜利续打下一层，战败或达到目标层数/全部通关后安全返庭院。
        if self.task == "Secret":
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_EXPLORATION"):
                return _act("click:I_MAIN_GOTO_EXPLORATION")
            if page == "page_exploration" and self._rule_appears("I_EXPLORATION_GOTO_SECRET_ZONES"):
                return _act("click:I_EXPLORATION_GOTO_SECRET_ZONES")
            if page == "page_secret_zones":
                for se_enter in ("I_SE_ENTER", "SE_SE_ENTER"):
                    if self._rule_appears(se_enter):
                        return _act(f"click:{se_enter}")
            if page in ("page_secret_chapter", None) and self._rule_appears("I_SE_FIRE", "I_SE_PLACEMENT", "I_WQSE_SPECIAL_FIRE"):
                # 刚打完一层落回秘闻章节页：仅在真实入战/结算后才计入本层战果；战败立即停手返庭院，胜利续打下一层
                if self._secret_fire_clicked:
                    self._secret_fire_clicked = False
                    if self._secret_battle_entered_for_layer or self._generic_battle_saw_settlement:
                        self._secret_battle_entered_for_layer = False
                        self._secret_fire_inert_retries = 0
                        self._secret_layer_clicked = False
                        self._secret_selected_pos = None
                        self._secret_swipe_tries = 0
                        self._post_settlement_overlay_clicks = 0
                        if self._secret_last_outcome == "lose":
                            return _return_courtyard("secret_defeat")
                        self._secret_layers_cleared += 1
                        if self._secret_layers_cleared >= 12:
                            return _return_courtyard("secret_cleared")
                    else:
                        self._secret_fire_inert_retries += 1
                        if self._secret_fire_inert_retries >= 4:
                            return _return_courtyard("secret_cleared" if self._secret_layers_cleared > 0 else "secret_already_cleared")
                if self._rule_appears("I_CHAT_CLOSE_BUTTON"):
                    return _act("click:I_CHAT_CLOSE_BUTTON")
                if self._secret_is_cleared(runner):
                    return _return_courtyard("secret_cleared" if self._secret_layers_cleared > 0 else "secret_already_cleared")

                img_se = getattr(getattr(runner, "device", None), "image", None)
                max_layer = self._secret_target_max_layer()
                if img_se is not None:
                    layer, pos = self._secret_find_unpassed_layer(runner)
                    if pos is not None:
                        self._secret_swipe_tries = 0
                        if layer is not None and layer > max_layer:
                            return _return_courtyard("secret_target_reached")
                        if (not self._secret_layer_clicked) or (self._secret_selected_pos != pos):
                            self._secret_selected_pos = pos
                            self._secret_layer_clicked = True
                            self._secret_current_layer = layer
                            click_rule = getattr(runner, "C_SE_CLICK_LAYER", None)
                            if click_rule is not None:
                                try:
                                    click_rule.roi_front = list(pos)
                                    click_rule.roi_back = list(pos)
                                except Exception:
                                    pass
                                return _act("click:C_SE_CLICK_LAYER")
                            return _act(self._souls_ensure_click_rule(runner, "C_SE_CLICK_LAYER", pos))
                        # 已选定该未通关层，点击挑战开打
                        for se_fire in ("I_SE_FIRE", "I_WQSE_SPECIAL_FIRE"):
                            if self._rule_appears(se_fire):
                                self._secret_fire_clicked = True
                                self._secret_battle_entered_for_layer = False
                                self._secret_layer_clicked = False
                                self._secret_last_outcome = None
                                self._generic_battle_saw_settlement = False
                                self._post_settlement_overlay_clicks = 0
                                self._emit(
                                    type="secret_layer_fire",
                                    layer=layer,
                                    max_layer=max_layer,
                                    cleared=self._secret_layers_cleared,
                                )
                                return _act(f"click:{se_fire}")
                    else:
                        # 当前视野未见到「未通关」：若非已通关则向下滑动查找后续层
                        if self._secret_swipe_tries < 6:
                            self._secret_swipe_tries += 1
                            if not hasattr(runner, "S_SE_DOWN_SEIPE"):
                                try:
                                    from module.atom.swipe import RuleSwipe
                                    runner.S_SE_DOWN_SEIPE = RuleSwipe(
                                        roi_front=(229, 520, 124, 27),
                                        roi_back=(217, 390, 145, 35),
                                        mode="default",
                                        name="se_down_seipe",
                                    )
                                except Exception:
                                    pass
                            if hasattr(runner, "S_SE_DOWN_SEIPE"):
                                return _act("swipe:S_SE_DOWN_SEIPE")
                        return _return_courtyard("secret_cleared" if self._secret_layers_cleared > 0 else "secret_already_cleared")
                else:
                    # 离线无图单测回退：首层开打，打完后正常收尾
                    if self._secret_layers_cleared > 0:
                        return _return_courtyard("secret_cleared")
                    for se_fire in ("I_SE_FIRE", "I_WQSE_SPECIAL_FIRE"):
                        if self._rule_appears(se_fire):
                            self._secret_fire_clicked = True
                            self._secret_battle_entered_for_layer = False
                            self._secret_last_outcome = None
                            self._generic_battle_saw_settlement = False
                            return _act(f"click:{se_fire}")

        # 1c. Sougenbi（业原火）：进业原火后按配置切换 贪/嗔/痴 再点挑战
        if self.task == "Sougenbi" and page in ("page_soul_zones", "page_sougenbi", None):
            if self._rule_appears("I_S_CHECK_SOUGENBI"):
                s_cls = self._oas_cfg_str("sougenbi_config", "sougenbi_class")
                cls_map = {
                    "贪": ("I_S_FIRE_GREED", "C_C_GREED"),
                    "嗔": ("I_S_FIRE_ANGER", "C_C_ANGER"),
                    "痴": ("I_S_FIRE_FOOLERY", "C_C_FOOLERY"),
                }
                if s_cls in cls_map:
                    chk_rule, click_rule = cls_map[s_cls]
                    tries = int(getattr(self, "_sougenbi_cls_tries", 0) or 0)
                    if not self._rule_appears(chk_rule) and tries < 3 and hasattr(runner, click_rule):
                        self._sougenbi_cls_tries = tries + 1
                        self._emit(type="oas_stage_selected", task=self.task, stage=s_cls, rule=click_rule)
                        return _act(f"click:{click_rule}")
                lock_act = self._sync_team_lock_once(
                    runner, "I_S_TEAM_LOCK", "I_S_TEAM_UNLOCK", key="Sougenbi:lock"
                )
                if lock_act:
                    return _act(lock_act)
                if self._rule_appears("I_S_FIRE"):
                    return _act("click:I_S_FIRE")
            elif page == "page_soul_zones" and self._rule_appears("I_S_SOUGENBI"):
                return _act("click:I_S_SOUGENBI")

        # 1d. EternitySea（永生之海）：进永生之海后按配置选层（壹层-肆层）再点挑战
        if self.task == "EternitySea" and page == "page_soul_zones":
            if self._rule_appears("I_ETERNITY_SEA_FIRE"):
                es_layer = self._oas_cfg_str("eternity_sea_config", "layer")
                self._select_oas_layer_once(runner, es_layer, "EternitySea:layer")
                lock_act = self._sync_team_lock_once(
                    runner, "I_NEWETERNITYSEA_LOCK", "I_ETERNITYSEA_UNLOCK", key="EternitySea:lock"
                )
                if lock_act:
                    return _act(lock_act)
                return _act("click:I_ETERNITY_SEA_FIRE")
            if self._rule_appears("I_ETERNITY_SEA"):
                return _act("click:I_ETERNITY_SEA")

        # 1e. EvoZone（觉醒副本）：按配置优先切换到 火/风/水/雷麒麟，再选挑战层数（壹层-拾层）并点挑战
        if self.task == "EvoZone" and page == "page_awake_zones":
            kirin_type = self._oas_cfg_str("evo_zone_config", "kirin_type")
            kirin_rule = {
                "火麒麟": "I_FIRE_KIRIN",
                "风麒麟": "I_WIND_KIRIN",
                "水麒麟": "I_WATER_KIRIN",
                "雷麒麟": "I_LIGHTNING_KIRIN",
            }.get(kirin_type)
            if (
                kirin_rule
                and not getattr(self, "_evo_kirin_clicked", False)
                and self._rule_appears(kirin_rule)
            ):
                self._evo_kirin_clicked = True
                self._emit(type="oas_stage_selected", task=self.task, stage=kirin_type, rule=kirin_rule)
                return _act(f"click:{kirin_rule}")
            if self._rule_appears("I_EVOZONE_FIRE"):
                evo_layer = self._oas_cfg_str("evo_zone_config", "layer")
                self._select_oas_layer_once(runner, evo_layer, "EvoZone:layer")
                lock_act = self._sync_team_lock_once(
                    runner, "I_EVOZONE_LOCK", "I_EVOZONE_UNLOCK", key="EvoZone:lock"
                )
                if lock_act:
                    return _act(lock_act)
                return _act("click:I_EVOZONE_FIRE")

        # 1f. GoryouRealm（御灵之境）：对齐 OAS GoryouRealm/script_task.py 完整多场闭环：
        #     庭院 -> 探索 -> 御灵 -> 选择配置御灵（暗神龙/暗白蔵主/暗黑豹/暗孔雀/随机）与三层 ->
        #     对齐锁阵容 -> 按 limit_count & limit_time 连续开战，直到打满次数/超时/门票耗尽/预算留足余量后再安全返庭院。
        if self.task == "GoryouRealm":
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_EXPLORATION"):
                return _act("click:I_MAIN_GOTO_EXPLORATION")
            if page == "page_exploration" and self._rule_appears("I_EXPLORATION_GOTO_GORYOU_REALM"):
                return _act("click:I_EXPLORATION_GOTO_GORYOU_REALM")

            # 开局或中途落入无关界面（如 page_act_list / 阴阳寮 / 町中 / 其他探索子页）直接确定性退回，避免 100s LLM 兜底
            if (
                page not in ("page_main", "page_exploration", "page_goryou_realm", None)
                and page not in ("page_battle_prepare", "page_battle_team", "page_battle", "page_battle_result", "page_reward")
                and not self._any_battle_or_settlement_visible()
            ):
                for b in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW", "I_UI_BACK_RED", "UI_UI_BACK_RED", "I_UI_BACK_BLUE", "UI_UI_BACK_BLUE"):
                    if self._rule_appears(b):
                        return _act(f"click:{b}")

            # 点完挑战后若弹出购买/门票不足弹窗（可能遮挡 I_GR_FIRE 或使 page=None），先关弹窗再返庭院结束
            if (
                self._gr_fire_clicked
                and not self._gr_battle_entered_for_round
                and not self._any_battle_or_settlement_visible()
                and self._rule_appears("I_UI_CANCEL", "I_RED_CLOSE", "I_CLOSE_RED", "I_REAL_MONEY")
            ):
                self._gr_ticket_modal_seen = True
                for close_btn in ("I_UI_CANCEL", "I_RED_CLOSE", "I_CLOSE_RED", "I_UI_BACK_RED"):
                    if self._rule_appears(close_btn):
                        self._gr_fire_clicked = False
                        return _act(f"click:{close_btn}")
                self._gr_lifecycle_complete = True
                return _return_courtyard("goryou_tickets_exhausted")

            on_gr_surface = (
                page == "page_goryou_realm"
                or (page is None and self._rule_appears("I_GR_FIRE"))
            )
            if on_gr_surface and not self._any_battle_or_settlement_visible():
                lim_cnt, lim_sec = self._gr_limits(runner)
                gr_cls = self._oas_cfg_str("goryou_config", "goryou_class")
                if getattr(self, "_gr_ticket_modal_seen", False):
                    self._gr_lifecycle_complete = True
                    return _return_courtyard("goryou_tickets_exhausted")

                # A) 刚打完一场落回御灵挑战界面：结清本场战果，清零单场标记，继续连打
                if (
                    (self._gr_fire_clicked and (self._gr_battle_entered_for_round or self._generic_battle_saw_settlement))
                    or (not self._gr_fire_clicked and self._generic_battle_saw_settlement)
                ):
                    outcome_gr = self._gr_last_outcome
                    self._gr_fire_clicked = False
                    self._gr_fire_clicked_at = 0.0
                    self._gr_fire_wait_polls = 0
                    self._gr_fire_inert_retries = 0
                    self._gr_battle_entered_for_round = False
                    self._gr_last_outcome = None
                    self._generic_battle_entered = False
                    self._generic_battle_saw_settlement = False
                    self._post_settlement_overlay_clicks = 0
                    if self.live is not None:
                        try:
                            setattr(self.live, "_backrow_account_blocked", False)
                        except Exception:
                            pass
                    self._gr_battles_fought += 1
                    self._gr_battles_settled += 1
                    if outcome_gr != "lose":
                        self._gr_battles_won += 1
                    self._emit(
                        type="goryou_battle_done",
                        goryou_class=gr_cls or "default",
                        outcome=outcome_gr or "win",
                        battles_fought=self._gr_battles_fought,
                        battles_won=self._gr_battles_won,
                        limit_count=lim_cnt,
                    )

                # B) 次数 / 时间 / 动作预算核验（与 OAS GoryouRealm/script_task.py 一致）
                if self._gr_battles_fought >= lim_cnt:
                    self._gr_lifecycle_complete = True
                    return _return_courtyard("goryou_limit_reached")
                elapsed_gr = time.monotonic() - self._started_monotonic
                eff_gr_budget = min(lim_sec, max(90.0, self._effective_time_budget_s() - 25.0))
                if elapsed_gr >= eff_gr_budget:
                    self._gr_hit_configured_time_limit = bool(elapsed_gr >= lim_sec - 5.0)
                    self._gr_lifecycle_complete = True
                    return _return_courtyard(
                        "goryou_time_limit" if self._gr_battles_settled > 0 else "time_budget_courtyard_return"
                    )
                max_budget_gr = int(getattr(self, "_run_max_actions", 0) or 0)
                used_steps_gr = int(getattr(self, "_predict_calls", 0) or 0)
                if max_budget_gr > 0 and (max_budget_gr - used_steps_gr) <= 8:
                    self._gr_lifecycle_complete = True
                    return _return_courtyard(
                        "goryou_budget_done" if self._gr_battles_settled > 0 else "goryou_budget_exhausted"
                    )

                # C) 点完挑战后未切入战斗时的防死点与无门票检测（对齐 OAS enter_battle 2~4 次重试退出）
                if self._gr_fire_clicked and not self._gr_battle_entered_for_round:
                    elapsed_fire = time.monotonic() - float(self._gr_fire_clicked_at or 0.0)
                    if last_changed is not False and self._gr_fire_wait_polls < 2 and elapsed_fire < 4.0:
                        self._gr_fire_wait_polls += 1
                        return _wait("goryou_battle_start_wait", sleep_s=1.0)
                    if self._gr_fire_inert_retries < 3:
                        self._gr_fire_inert_retries += 1
                        self._gr_fire_clicked = False
                        self._gr_fire_wait_polls = 0
                    else:
                        self._gr_lifecycle_complete = True
                        return _return_courtyard("goryou_tickets_exhausted")

                # D) 挑战按钮可见：先确保选定三层（若刚从四御灵总览切入）、同步锁阵容，再点挑战开下一场
                if self._rule_appears("I_GR_FIRE"):
                    if (
                        getattr(self, "_goryou_boss_clicked", False)
                        and not getattr(self, "_goryou_lv3_clicked", False)
                        and hasattr(runner, "C_GR_LEVEL_3")
                    ):
                        self._goryou_lv3_clicked = True
                        return _act("click:C_GR_LEVEL_3")
                    if self._gr_lock_clicks < 2:
                        want_lock = self._oas_cfg_bool("general_battle_config", "lock_team_enable", default=None)
                        if want_lock is True and self._rule_appears("I_GR_UNLOCK") and not self._rule_appears("I_GR_LOCK"):
                            self._gr_lock_clicks += 1
                            return _act("click:I_GR_UNLOCK")
                        if want_lock is False and self._rule_appears("I_GR_LOCK") and not self._rule_appears("I_GR_UNLOCK"):
                            self._gr_lock_clicks += 1
                            return _act("click:I_GR_LOCK")
                    self._gr_fire_clicked = True
                    self._gr_fire_clicked_at = time.monotonic()
                    self._gr_fire_wait_polls = 0
                    self._gr_battle_entered_for_round = False
                    return _act("click:I_GR_FIRE")

                # E) 四御灵总览页（I_GR_FIRE 尚未出现）：按配置选择 暗神龙/暗白蔵主/暗黑豹/暗孔雀/随机 与三层
                gr_map = {
                    "暗神龙": "C_GR_C_1",
                    "暗白蔵主": "C_GR_C_2",
                    "暗黑豹": "C_GR_C_3",
                    "暗孔雀": "C_GR_C_4",
                }
                if gr_cls == "随机" or not gr_cls:
                    chosen_gr = getattr(self, "_goryou_random_rule", None)
                    if not chosen_gr:
                        chosen_gr = f"C_GR_C_{(datetime.now().weekday() % 4) + 1}"
                        self._goryou_random_rule = chosen_gr
                else:
                    chosen_gr = gr_map.get(gr_cls)
                if chosen_gr and hasattr(runner, chosen_gr):
                    if not getattr(self, "_goryou_boss_clicked", False):
                        self._goryou_boss_clicked = True
                        self._gr_enter_boss_tries += 1
                        self._emit(type="oas_stage_selected", task=self.task, stage=gr_cls or "随机", rule=chosen_gr)
                        return _act(f"click:{chosen_gr}")
                    if not getattr(self, "_goryou_lv3_clicked", False) and hasattr(runner, "C_GR_LEVEL_3"):
                        self._goryou_lv3_clicked = True
                        return _act("click:C_GR_LEVEL_3")
                    if self._gr_enter_boss_tries < 2:
                        self._goryou_boss_clicked = False
                        self._goryou_lv3_clicked = False
                        return _act(f"click:{chosen_gr}")
                    # 连续两次点击对应御灵仍未弹出 I_GR_FIRE（例如周一未开放或选定御灵当日未开）
                    self._gr_lifecycle_complete = True
                    return _return_courtyard("goryou_not_open")

        # 2. OtherWorldTwilight：町中 -> 逢魔之时 -> I_DE_TO_OTHER_WORLD -> page_owt -> I_OWT_FIRE
        if self.task == "OtherWorldTwilight":
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TOWN"):
                return _act("click:I_MAIN_GOTO_TOWN")
            if page == "page_town" and self._rule_appears("I_TOWN_GOTO_DEMON_ENCOUNTER"):
                return _act("click:I_TOWN_GOTO_DEMON_ENCOUNTER")
            if page == "page_demon_encounter":
                if self._rule_appears("I_DE_TO_OTHER_WORLD"):
                    return _act("click:I_DE_TO_OTHER_WORLD")
                self._owt_de_miss = getattr(self, "_owt_de_miss", 0) + 1
                if self._owt_de_miss >= 2:
                    return _return_courtyard("not_open")
            if page == "page_owt":
                if self._rule_appears("I_OWT_FIRE"):
                    return _act("click:I_OWT_FIRE")
                self._owt_no_fire = getattr(self, "_owt_no_fire", 0) + 1
                if self._owt_no_fire >= 2:
                    return _return_courtyard("no_actionable_target_left")

        # 3. HeroTest（英杰试炼）：对齐 OAS HeroTest/script_task.py 完整多场闭环：
        #    庭院 -> 探索 -> 英杰试炼 -> 切换对应英杰 -> 进入配置副本（鬼兵演武/兵藏秘境/传承试炼/梦虚秘境）->
        #    锁阵容/门票与满级核验 -> 按 limit_count & limit_time 连续开战、处理满级确认/重置/战后祝福选卡，
        #    直到打满次数/超时/门票耗尽/满级后再安全返庭院（杜绝打 1 场或在挑战入口误退）。
        if self.task == "HeroTest":
            def _ht_limits() -> tuple[int, float]:
                return self._ht_limits(runner)

            def _ht_parse_plus_card(raw_val) -> int:
                s = str(raw_val or "").strip()
                if not s:
                    return 0
                import re as _re
                m = _re.search(r"\d+", s)
                return int(m.group(0)) if m else 0

            def _ht_read_zero_tickets(layer_name: str) -> bool:
                if layer_name not in ("兵藏秘境", "梦虚秘境"):
                    return False
                if not hasattr(runner, "O_ART_WAR_CARD"):
                    return False
                dev_ht = getattr(runner, "device", None)
                img_ht = getattr(dev_ht, "image", None)
                if img_ht is None or getattr(img_ht, "ndim", 0) != 3:
                    return False
                try:
                    cu, res_n, total_n = runner.O_ART_WAR_CARD.ocr(img_ht)
                    if not (total_n > 0 and cu == 0 and (cu + res_n) == total_n):
                        self._ht_zero_ticket_polls = 0
                        return False
                    if hasattr(runner, "O_ART_WAR_CARD_PLUS"):
                        plus_n = _ht_parse_plus_card(runner.O_ART_WAR_CARD_PLUS.ocr(img_ht))
                        if plus_n >= 1:
                            self._ht_zero_ticket_polls = 0
                            return False
                    # 实机存在 screenshot 时即时复核 1 帧，防止单帧 OCR 抖动误判 0 门票
                    if (
                        self._ht_zero_ticket_polls == 0
                        and hasattr(runner, "screenshot")
                        and callable(runner.screenshot)
                    ):
                        self._ht_zero_ticket_polls = 1
                        time.sleep(0.35)
                        try:
                            runner.screenshot()
                            img_re = getattr(dev_ht, "image", None)
                            if img_re is not None and getattr(img_re, "ndim", 0) == 3:
                                cu2, res2, tot2 = runner.O_ART_WAR_CARD.ocr(img_re)
                                if not (tot2 > 0 and cu2 == 0 and (cu2 + res2) == tot2):
                                    self._ht_zero_ticket_polls = 0
                                    return False
                                if hasattr(runner, "O_ART_WAR_CARD_PLUS"):
                                    if _ht_parse_plus_card(runner.O_ART_WAR_CARD_PLUS.ocr(img_re)) >= 1:
                                        self._ht_zero_ticket_polls = 0
                                        return False
                        except Exception:
                            pass
                    self._ht_zero_ticket_polls += 1
                    return True
                except Exception:
                    return False

            def _ht_real_money_modal_confirmed() -> bool:
                if not self._rule_appears("I_REAL_MONEY"):
                    return False
                # 已点击挑战后弹出购买窗，或可见弹窗关闭/取消按钮，直接确认为门票不足
                if self._ht_fire_clicked or self._rule_appears("I_RED_CLOSE", "I_UI_BACK_RED", "I_UI_CANCEL", "I_CLOSE_RED"):
                    return True
                img_rm = getattr(getattr(runner, "device", None), "image", None)
                if img_rm is None or getattr(img_rm, "ndim", 0) != 3:
                    return True
                try:
                    from module.atom.ocr import RuleOcr
                    rm_ocr = getattr(self, "_ht_real_money_ocr", None)
                    if rm_ocr is None:
                        rm_ocr = RuleOcr(
                            roi=(340, 140, 600, 420),
                            area=(340, 140, 600, 420),
                            mode="Full",
                            method="Default",
                            keyword="",
                            name="ht_real_money_modal",
                        )
                        self._ht_real_money_ocr = rm_ocr
                    boxed = rm_ocr.detect_and_ocr(img_rm, logDisplay=False) or []
                    txt = "".join(str(getattr(r, "ocr_text", "") or "") for r in boxed)
                    return any(k in txt for k in ("购买", "不足", "勾玉", "魂玉", "礼包", "消耗", "兵道帖", "补充"))
                except Exception:
                    return False

            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_EXPLORATION"):
                return _act("click:I_MAIN_GOTO_EXPLORATION")
            if page == "page_exploration" and self._rule_appears("I_EXPLORATION_GOTO_HERO_TEST"):
                return _act("click:I_EXPLORATION_GOTO_HERO_TEST")

            ht_layer = self._oas_cfg_str("herotest", "layer")
            ht_map = {
                "鬼兵演武": ("I_GBB", "I_CHECK_HERO1", "I_SWITCH_HERO1"),
                "兵藏秘境": ("I_BCMJ", "I_CHECK_HERO1", "I_SWITCH_HERO1"),
                "传承试炼": ("I_ENTER_CCSL", "I_CHECK_HERO2", "I_SWITCH_HERO2"),
                "梦虚秘境": ("I_ENTER_MXMJ", "I_CHECK_HERO2", "I_SWITCH_HERO2"),
            }

            if page in ("page_hero_test", None):
                if ht_layer in ht_map:
                    target_btn, chk_hero, sw_hero = ht_map[ht_layer]
                    if self._rule_appears(sw_hero):
                        return _act(f"click:{sw_hero}")
                    if page == "page_hero_test":
                        if self._rule_appears(target_btn):
                            self._emit(type="oas_stage_selected", task=self.task, stage=ht_layer, rule=target_btn)
                            return _act(f"click:{target_btn}")
                        if (
                            not self._rule_appears(chk_hero)
                            and self._rule_appears("I_CHECK_HERO_TEST")
                            and hasattr(runner, "C_SWITCH_HERO_BTN")
                            and int(getattr(self, "_ht_switch_tries", 0) or 0) < 3
                        ):
                            self._ht_switch_tries = int(getattr(self, "_ht_switch_tries", 0) or 0) + 1
                            return _act("click:C_SWITCH_HERO_BTN")
                elif page == "page_hero_test":
                    # 仅在未配置指定关卡时兜底选择任意可见模式，避免已配置某副本时误进其他模式
                    for mode_btn in ("I_GBB", "I_ENTER_CCSL", "I_BCMJ", "I_ENTER_MXMJ"):
                        if self._rule_appears(mode_btn):
                            return _act(f"click:{mode_btn}")

            if page in ("page_hero_mode", None) and not self._any_battle_or_settlement_visible():
                lim_cnt, lim_sec = _ht_limits()
                on_mode_surface = (
                    page == "page_hero_mode"
                    or self._rule_appears(
                        "I_BATTLE", "I_BCMJ_BATTLE",
                        "I_CHECK_HERO1_EXP", "I_CHECK_HERO1_SKILL",
                        "I_CHECK_HERO2_EXP", "I_CHECK_HERO2_SKILL",
                    )
                )

                # A) 刚打完一场落回副本挑战界面：先结清本场战果，再决定继续连打还是收尾
                if on_mode_surface and (
                    (self._ht_fire_clicked and (self._ht_battle_entered_for_round or self._generic_battle_saw_settlement))
                    or (not self._ht_fire_clicked and self._generic_battle_saw_settlement)
                ):
                    outcome_ht = self._ht_last_outcome
                    self._ht_fire_clicked = False
                    self._ht_fire_clicked_at = 0.0
                    self._ht_fire_wait_polls = 0
                    self._ht_fire_inert_retries = 0
                    self._ht_battle_entered_for_round = False
                    self._ht_last_outcome = None
                    self._generic_battle_entered = False
                    self._generic_battle_saw_settlement = False
                    self._post_settlement_overlay_clicks = 0
                    self._ht_zero_ticket_polls = 0
                    self._ht_bless_card_clicked = False
                    self._ht_battles_fought += 1
                    self._ht_battles_settled += 1
                    if outcome_ht != "lose":
                        self._ht_battles_won += 1
                    self._emit(
                        type="hero_test_battle_done",
                        layer=ht_layer or "default",
                        outcome=outcome_ht or "win",
                        battles_fought=self._ht_battles_fought,
                        battles_won=self._ht_battles_won,
                        limit_count=lim_cnt,
                    )

                # B) 优先处理模式内弹窗（祝福 4 选 1 -> 确认开始挑战/满级提示 -> 确认重置 -> 门票购买窗）
                ht_bless_act = self._pick_hero_test_blessing_action(runner, page)
                if ht_bless_act is not None:
                    return ht_bless_act

                if self._rule_appears("I_START_CHALLENGE"):
                    self._ht_fire_clicked = True
                    self._ht_fire_clicked_at = time.monotonic()
                    self._ht_fire_wait_polls = 0
                    return _act("click:I_START_CHALLENGE")

                # 满级确认弹窗：「当前...等级已满，是否继续挑战」-> 点黄色「开始挑战」(680, 415, 150, 50)
                try:
                    img = getattr(getattr(runner, "device", None), "image", None)
                    if img is not None and getattr(img, "ndim", 0) == 3:
                        ht_ocr = getattr(self, "_hero_start_ocr", None)
                        if ht_ocr is None:
                            from module.atom.ocr import RuleOcr
                            ht_ocr = RuleOcr(
                                roi=(655, 400, 200, 80),
                                area=(655, 400, 200, 80),
                                mode="Single",
                                method="Default",
                                keyword="开始挑战",
                                name="hero_start_challenge_ocr",
                            )
                            self._hero_start_ocr = ht_ocr
                        if "开始挑战" in str(ht_ocr.ocr(img) or ""):
                            if not hasattr(runner, "C_HERO_START_CHALLENGE"):
                                from module.atom.click import RuleClick
                                setattr(
                                    runner,
                                    "C_HERO_START_CHALLENGE",
                                    RuleClick(
                                        roi_front=(680, 415, 150, 50),
                                        roi_back=(680, 415, 150, 50),
                                        name="hero_start_challenge",
                                    ),
                                )
                            self._ht_fire_clicked = True
                            self._ht_fire_clicked_at = time.monotonic()
                            self._ht_fire_wait_polls = 0
                            return _act("click:C_HERO_START_CHALLENGE")
                except Exception:
                    pass

                if self._rule_appears("I_BCMJ_RESET_CONFIRM"):
                    self._ht_fire_clicked = False
                    self._ht_fire_clicked_at = 0.0
                    self._ht_fire_wait_polls = 0
                    self._ht_fire_inert_retries = 0
                    return _act("click:I_BCMJ_RESET_CONFIRM")

                if _ht_real_money_modal_confirmed():
                    return _return_courtyard(
                        "hero_test_tickets_exhausted" if self._ht_battles_settled > 0 else "ticket_exhausted"
                    )

                if on_mode_surface:
                    # C) 次数 / 时间 / 动作预算 / OAS can_run（满级与门票）核验
                    if self._ht_battles_fought >= lim_cnt:
                        return _return_courtyard("hero_test_limit_reached")
                    eff_ht_budget = min(lim_sec, max(90.0, self._effective_time_budget_s() - 25.0))
                    if (time.monotonic() - self._started_monotonic) >= eff_ht_budget:
                        return _return_courtyard(
                            "hero_test_time_limit" if self._ht_battles_settled > 0 else "time_budget_courtyard_return"
                        )
                    max_budget_ht = int(getattr(self, "_run_max_actions", 0) or 0)
                    used_steps_ht = int(getattr(self, "_predict_calls", 0) or 0)
                    if max_budget_ht > 0 and (max_budget_ht - used_steps_ht) <= 6:
                        return _return_courtyard(
                            "hero_test_budget_done" if self._ht_battles_settled > 0 else "hero_test_budget_exhausted"
                        )
                    if ht_layer == "传承试炼" and self._rule_appears("I_HERO_EXP_MAX"):
                        return _return_courtyard("hero_test_level_max")
                    if _ht_read_zero_tickets(ht_layer):
                        return _return_courtyard(
                            "hero_test_tickets_exhausted" if self._ht_battles_settled > 0 else "ticket_exhausted"
                        )

                    # D) 锁阵容 / 解锁阵容配置对齐（general_battle.lock_team_enable）
                    if self._ht_lock_clicks < 2:
                        want_lock = self._oas_cfg_bool("general_battle", "lock_team_enable", default=None)
                        if want_lock is not None:
                            if ht_layer in ("兵藏秘境", "梦虚秘境"):
                                lock_img, unlock_img = "I_BCMJ_LOCK", "I_BCMJ_UNLOCK"
                            else:
                                lock_img, unlock_img = "I_LOCK", "I_UNLOCK"
                            if want_lock is True and self._rule_appears(unlock_img) and not self._rule_appears(lock_img):
                                self._ht_lock_clicks += 1
                                return _act(f"click:{unlock_img}")
                            if want_lock is False and self._rule_appears(lock_img) and not self._rule_appears(unlock_img):
                                self._ht_lock_clicks += 1
                                return _act(f"click:{lock_img}")

                    # E) 点击挑战按钮进入下一场战斗（含切场短暂等待与防死点保护）
                    if self._ht_fire_clicked and not self._ht_battle_entered_for_round:
                        elapsed_ht = time.monotonic() - float(self._ht_fire_clicked_at or 0.0)
                        if last_changed is not False and self._ht_fire_wait_polls < 2 and elapsed_ht < 4.0:
                            self._ht_fire_wait_polls += 1
                            return _wait("hero_test_battle_start_wait", sleep_s=1.0)
                        if self._ht_fire_inert_retries < 3:
                            self._ht_fire_inert_retries += 1
                            self._ht_fire_clicked = False
                            self._ht_fire_wait_polls = 0
                        else:
                            return _return_courtyard(
                                "hero_test_tickets_exhausted" if self._ht_battles_settled > 0 else "hero_test_fire_blocked"
                            )

                    fire_target = None
                    for fire_btn in ("I_BATTLE", "I_BCMJ_BATTLE"):
                        if self._rule_appears(fire_btn):
                            fire_target = fire_btn
                            break
                    if fire_target is None:
                        o_fire = getattr(runner, "O_FIRE", None)
                        if o_fire is not None and hasattr(runner, "appear"):
                            try:
                                if runner.appear(o_fire):
                                    fire_target = "O_FIRE"
                            except Exception:
                                pass
                    if fire_target is not None:
                        self._ht_fire_clicked = True
                        self._ht_fire_clicked_at = time.monotonic()
                        self._ht_fire_wait_polls = 0
                        self._ht_battle_entered_for_round = False
                        self._ht_last_outcome = None
                        self._generic_battle_entered = False
                        self._generic_battle_saw_settlement = False
                        self._post_settlement_overlay_clicks = 0
                        self._ht_bless_card_clicked = False
                        return _act(f"click:{fire_target}")

        # 4a. 结界挂卡与结界蹭卡共用：
        #     1) 在阴阳寮主页（page_guild，或展开左侧活动横幅导致 page=None）确定性点 I_GUILD_REALM 进入结界（避免 31b731ba/76ad6751/dbe6487f 走 LLM 兜底误点 I_GUILD_AP 或耗时 130s）；
        #     2) 进入自家结界主界面（page_guild_realm）时先领取经验（寄养EXP+结界卡+经验酒壶）与饭盒（体力食盒）
        if self.task in ("KekkaiActivation", "KekkaiUtilize"):
            # 步数预算保护：预留最后 6 步从结界深层（page_guild_realm_growth -> realm -> guild -> main）安全返庭院，
            # 杜绝在好友结界内 budget_exhausted 遗弃导致后续任务误触发登录超时（回归：2262021e / 5c059e07 / dbe26904）。
            _kk_max = int(getattr(self, "_run_max_actions", 0) or 0)
            _kk_used = int(getattr(self, "_predict_calls", 0) or 0)
            if _kk_max > 0 and (_kk_max - _kk_used) <= 6 and page != "page_main":
                return _return_courtyard("kekkai_budget_return")
            if (
                not self._any_battle_or_settlement_visible()
                and (
                    page == "page_guild"
                    or (
                        page is None
                        and self._rule_appears("I_GUILD_INFO", "I_GUILD_EXPAND", "I_GUILD_COLLAPSE", "I_GUILD_WISH")
                    )
                )
            ):
                if self._rule_appears("I_GUILD_REALM"):
                    return _act("click:I_GUILD_REALM")
                if self._rule_appears("I_GUILD_EXPAND"):
                    return _act("click:I_GUILD_EXPAND")
            if page in ("page_gr_ap_box", "page_gr_exp_jug") or self._rule_appears("I_AP_EXTRACT", "I_EXP_EXTRACT"):
                for close_btn in ("I_UI_BACK_RED", "I_RED_CLOSE", "I_CLOSE_RED"):
                    if self._rule_appears(close_btn):
                        return _act(f"click:{close_btn}")
            # 自家式神育成页（page_guild_realm_growth）：若用户配置了 auto_fill=True，
            # 优先点击右下角「智能放入」（I_AUTO_FILL）一键换下满级式神并补满未满级狗粮，直到出现「一键卸下」（I_REMOVE_ALL）。
            # 严禁在好友结界点击。
            if (
                page == "page_guild_realm_growth"
                and not self._kekkai_in_friend_realm_growth()
                and self._kekkai_auto_fill_enabled()
                and not getattr(self, "_kekkai_auto_fill_done", False)
            ):
                af_clicks = int(getattr(self, "_kekkai_auto_fill_clicks", 0) or 0)
                if self._rule_appears("I_REMOVE_ALL"):
                    self._kekkai_auto_fill_done = True
                    self._emit(
                        type="kekkai",
                        event="auto_fill_done",
                        task=self.task,
                        via="remove_all_visible",
                        clicks=af_clicks,
                    )
                elif af_clicks >= 2 or (af_clicks >= 1 and last_changed is False):
                    self._kekkai_auto_fill_done = True
                    self._emit(
                        type="kekkai",
                        event="auto_fill_done",
                        task=self.task,
                        via="retry_capped",
                        clicks=af_clicks,
                    )
                elif self._rule_appears("I_AUTO_FILL"):
                    self._kekkai_auto_fill_clicks = af_clicks + 1
                    stats = getattr(self.live, "stats", None)
                    if isinstance(stats, dict):
                        stats["kekkai_auto_fill_clicks"] = self._kekkai_auto_fill_clicks
                    self._emit(
                        type="kekkai",
                        event="auto_fill_click",
                        task=self.task,
                        attempt=self._kekkai_auto_fill_clicks,
                    )
                    return _act("click:I_AUTO_FILL")
                else:
                    self._kekkai_auto_fill_done = True

            # KekkaiActivation 完成「智能放入」后从育成页返回自家结界主界面，继续收菜并进入结界卡界面
            if self.task == "KekkaiActivation" and page == "page_guild_realm_growth":
                for back_btn in ("I_UI_BACK_BLUE", "UI_UI_BACK_BLUE"):
                    if self._rule_appears(back_btn):
                        return _act(f"click:{back_btn}")

            if page == "page_guild_realm" and not self._ku_is_in_friend_realm_safe():
                af_enabled = self._kekkai_auto_fill_enabled()
                af_done = bool(getattr(self, "_kekkai_auto_fill_done", False))
                enter_tries = int(getattr(self, "_kekkai_growth_enter_tries", 0) or 0)
                enough_budget = (_kk_max <= 0) or ((_kk_max - _kk_used) > 10)
                want_pre_harvest_autofill = af_enabled and (
                    self.task == "KekkaiUtilize"
                    or bool(self._oas_cfg_bool("activation_config", "exchange_before", default=True))
                )
                # 开启智能放入时先进入自家育成页点「智能放入」换下满级式神，再收结界卡 EXP 与经验酒壶，
                # 防止结界卡经验与酒壶经验全部灌给已满级白蛋/狗粮（对齐 OAS check_max_lv 顺序）。
                if (
                    want_pre_harvest_autofill
                    and not af_done
                    and enter_tries < 2
                    and enough_budget
                    and not getattr(self, "_ka_activated_clicked", False)
                    and not getattr(self, "_ka_invite_verified", False)
                ):
                    if not getattr(self, "_kekkai_utilize_exp_done", False):
                        self._kekkai_collect_realm_rewards(only_utilize_exp=True)
                    enter_lab = self._kekkai_enter_growth_action(runner)
                    if enter_lab is not None:
                        self._kekkai_growth_enter_tries = enter_tries + 1
                        self._emit(
                            type="kekkai",
                            event="enter_growth_for_auto_fill",
                            task=self.task,
                            attempt=self._kekkai_growth_enter_tries,
                            label=enter_lab,
                        )
                        return _act(enter_lab)
                    self._kekkai_auto_fill_done = True
                elif want_pre_harvest_autofill and not af_done and enter_tries >= 2:
                    self._kekkai_auto_fill_done = True

                if not self._kekkai_realm_harvest_done:
                    harvest_summary = self._kekkai_collect_realm_rewards()
                    # KekkaiActivation 开启 exchange_max 时：若刚收了结界卡 EXP/酒壶（或未做 exchange_before），
                    # 补进一次育成页把刚升满级的式神再用「智能放入」换掉。
                    need_post_harvest_af = (
                        self.task == "KekkaiActivation"
                        and af_enabled
                        and bool(self._oas_cfg_bool("activation_config", "exchange_max", default=True))
                        and not getattr(self, "_ka_post_harvest_autofill_done", False)
                        and enough_budget
                        and not getattr(self, "_ka_activated_clicked", False)
                        and not getattr(self, "_ka_invite_verified", False)
                        and (
                            not want_pre_harvest_autofill
                            or bool(harvest_summary.get("card_exp"))
                            or harvest_summary.get("exp_jug_status") == "extracted"
                        )
                    )
                    if need_post_harvest_af:
                        self._ka_post_harvest_autofill_done = True
                        self._kekkai_auto_fill_done = False
                        self._kekkai_auto_fill_clicks = 0
                        enter_lab = self._kekkai_enter_growth_action(runner)
                        if enter_lab is not None:
                            self._kekkai_growth_enter_tries = int(getattr(self, "_kekkai_growth_enter_tries", 0) or 0) + 1
                            self._emit(
                                type="kekkai",
                                event="enter_growth_for_post_harvest_auto_fill",
                                task=self.task,
                                label=enter_lab,
                            )
                            return _act(enter_lab)
                        self._kekkai_auto_fill_done = True
                    if self.task == "KekkaiActivation" and getattr(self, "_ka_expired_harvest_attempts", 0) > 0:
                        for entry_name in (
                            "I_CARD_ENTRY_LIANXIN",
                            "I_CARD_ENTRY_HUAHAI",
                            "I_CARD_ENTRY_TOMOE1",
                            "I_CARD_ENTRY_NATIVE",
                            "I_CARD_ENTRY",
                            "I_CARD_ENTRY_TEXT",
                        ):
                            if self._rule_appears(entry_name):
                                return _act(f"click:{entry_name}")

        # 4. KekkaiActivation：严格按 OAS activation.py 真实游戏流程闭环：
        #    选卡 -> 点 I_A_ACTIVATE_YELLOW -> 若弹出「公开寄养确认框」必须点确定 -> 两帧实测出现 I_A_INVITE 才算已激活！
        #    并读取 O_CARD_ALL_TIME 剩余结界卡时间作为下次挂卡排程依据；绝不再用 I_A_DEMOUNT 充当已激活证据。
        #    若看到 I_A_INVITE 但剩余时长为 00:00:00（旧卡到期未收取），先关弹窗回结界点掉收获气泡再重新进页补挂。
        if self.task == "KekkaiActivation" and (
            page == "page_guild_card"
            or self._rule_appears("I_A_CHECK_CARD", "I_CHECK_GUILD_CARD")
            or self._ka_public_dialog_visible()
        ):
            if self._ka_public_dialog_visible():
                if self._ka_public_confirm_clicks >= 3:
                    return _return_courtyard("activation_unconfirmed")
                self._ka_public_confirm_clicks += 1
                confirm_label = self._ka_ensure_public_confirm_label()
                self._emit(
                    type="kekkai",
                    event="public_hosting_confirm_click",
                    attempt=self._ka_public_confirm_clicks,
                    label=confirm_label,
                )
                return _act(confirm_label)
            if self._ka_card_truly_active(dual_frame=True):
                self._ka_invite_verified = True
                self._ka_read_card_remaining_time()
                reason = "activated" if self._ka_activated_clicked else "already_activated"
                return _return_courtyard(reason)
            if (
                not self._ka_activated_clicked
                and not self._rule_appears("I_A_EMPTY", "I_A_ACTIVATE_YELLOW")
                and self._rule_appears("I_A_INVITE")
                and self._ka_is_expired_card_visible()
            ):
                if getattr(self, "_ka_expired_harvest_attempts", 0) < 2:
                    self._ka_expired_harvest_attempts = getattr(self, "_ka_expired_harvest_attempts", 0) + 1
                    self._ka_need_expired_harvest = True
                    self._kekkai_realm_harvest_done = False
                    self._kekkai_card_exp_done = False
                    self._unban_labels(
                        "click:I_CARD_ENTRY",
                        "click:I_CARD_ENTRY_NATIVE",
                        "click:I_CARD_ENTRY_TEXT",
                        "click:I_CARD_ENTRY_TOMOE1",
                        "click:I_CARD_ENTRY_LIANXIN",
                        "click:I_CARD_ENTRY_HUAHAI",
                        "click:I_CM_CLOSE",
                    )
                    self._emit(
                        type="kekkai",
                        event="card_expired_uncollected_detected",
                        attempt=self._ka_expired_harvest_attempts,
                    )
                    for close_btn in ("I_CM_CLOSE", "I_UI_BACK_RED", "I_UI_BACK_YELLOW"):
                        if self._rule_appears(close_btn):
                            return _act(f"click:{close_btn}")
                self._record_kekkai_next_run(
                    task="KekkaiActivation",
                    remaining_seconds=600,
                    source="card_expired_retry_10m",
                    preserve_display="00:10:00",
                )
                return _return_courtyard("card_expired_uncollected")
            is_empty = self._rule_appears("I_A_EMPTY")
            can_activate = self._rule_appears("I_A_ACTIVATE_YELLOW")
            if not is_empty and can_activate:
                if self._ka_activate_clicks >= 3:
                    stats = getattr(self.live, "stats", None)
                    if isinstance(stats, dict):
                        stats.pop("ka_activated", None)
                    return _return_courtyard("activation_unconfirmed")
                self._ka_activated_clicked = True
                self._ka_activate_clicks += 1
                return _act("click:I_A_ACTIVATE_YELLOW")
            self._ka_select_tries = getattr(self, "_ka_select_tries", 0) + 1
            if self._ka_select_tries > 4:
                return _return_courtyard("no_card_available")
            ka_card_type = self._oas_cfg_str("activation_config", "card_type")
            kaiko_cards = ("I_CARDS_KAIKO_6", "I_CARDS_KAIKO_5", "I_CARDS_KAIKO_4", "I_CARDS_KAIKO_3")
            fish_cards = ("I_CARDS_FISH_6", "I_CARDS_FISH_5", "I_CARDS_FISH_4", "I_CARDS_FISH_3")
            moon_cards = ("I_CARDS_MOON_6", "I_CARDS_MOON_5", "I_CARDS_MOON_4", "I_CARDS_MOON_3", "I_CARDS_MOON_2", "I_CARDS_MOON_1", "I_A_CARD_ALL")
            card_order = (fish_cards + kaiko_cards + moon_cards) if ka_card_type == "斗鱼" else (kaiko_cards + fish_cards + moon_cards)
            for card_btn in card_order:
                if self._rule_appears(card_btn):
                    return _act(f"click:{card_btn}")
            if hasattr(runner, "C_A_SELECT_AUTO"):
                return _act("click:C_A_SELECT_AUTO")

        # 4b. KekkaiUtilize：杜绝空寄养位（I_UTILIZE_ADD 可见）伪报 hung；进好友结界失败时切换列表重试，
        #     多次仍无法放上式神时诚实以 utilize_failed 返回庭院，绝不伪报已蹭上。
        if self.task == "KekkaiUtilize":
            stats = getattr(self.live, "stats", None)
            if page == "page_guild_realm_growth" and self._rule_appears("I_UTILIZE_ADD"):
                if isinstance(stats, dict):
                    stats.pop("ku_hung", None)
                    stats.pop("ku_hung_via", None)
                if self._ku_utilize_retries >= 4:
                    return _return_courtyard("utilize_failed")
                self._ku_utilize_retries += 1
                return _act("click:I_UTILIZE_ADD")
            # 好友结界内：若寄养倒计时已可见（且非空寄养位），说明已蹭上，直接安全返庭院（杜绝 I_U_ADD_2 误匹配死循环）
            fn_timer = getattr(self.live, "_ku_foster_timer_visible", None) if self.live is not None else None
            if (
                page in ("page_guild_realm_growth", "page_guild_realm", None)
                and not self._rule_appears("I_UTILIZE_ADD")
                and callable(fn_timer)
            ):
                try:
                    if fn_timer():
                        self._ku_placed_verified = True
                        if isinstance(stats, dict):
                            stats["ku_hung"] = 1
                            stats["ku_placed_verified"] = True
                        return _return_courtyard("hung")
                except Exception:
                    pass
            # 好友结界内：选式神后点击确认弹窗（必须优先匹配 KekkaiUtilize 专属 I_U_CONFIRM_SMALL / I_U_CONFIRM_ALTERNATE，
            # 否则会因只查 GameUi 的 I_UI_CONFIRM 而漏点「确定」，被背景常驻的 I_U_ADD_1 抢走循环点式神并误报 utilize_failed；
            # 回归：2026-12-14 7d397136 / c476263b）。
            ku_confirm_btn = None
            for _cb in ("I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE"):
                if self._rule_appears(_cb):
                    ku_confirm_btn = _cb
                    break
            if ku_confirm_btn is None and self._ku_shiki_clicked:
                for _cb in ("I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL"):
                    if self._rule_appears(_cb):
                        ku_confirm_btn = _cb
                        break
            if ku_confirm_btn is not None:
                self._ku_placed_verified = True
                if self.live is not None:
                    try:
                        setattr(self.live, "_ku_confirm_click", int(getattr(self.live, "_ku_confirm_click", 0) or 0) + 1)
                    except Exception:
                        pass
                if isinstance(stats, dict):
                    stats["ku_placed_verified"] = True
                self._emit(type="kekkai", event="foster_confirm_click", label=f"click:{ku_confirm_btn}")
                return _act(f"click:{ku_confirm_btn}")
            # 已点击确认寄养且确认弹窗已关闭 -> 直接安全返庭院标记 hung，防止双坑位好友结界残留另一空坑继续重选式神
            if self._ku_placed_verified:
                if isinstance(stats, dict):
                    stats["ku_hung"] = 1
                    stats["ku_placed_verified"] = True
                return _return_courtyard("hung")
            # 已进入好友结界并尝试放式神但 0 次弹出确认窗：若已试满 4 次或退回好友结界庭院，说明坑位已满，立即安全返庭院走 5 分钟重试
            if (
                self.live is not None
                and int(getattr(self.live, "_ku_enter_click", 0) or 0) > 0
                and int(getattr(self.live, "_ku_confirm_click", 0) or 0) == 0
                and not getattr(self, "_ku_placed_verified", False)
            ):
                place_add = int(getattr(self.live, "_ku_place_add", 0) or 0)
                place_attempts = max(place_add, int(getattr(self, "_ku_modal_shiki_tries", 0) or 0))
                left_growth_to_courtyard = (
                    place_attempts >= 1
                    and page in (None, "page_guild_realm")
                    and self._rule_appears("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW")
                    and not self._rule_appears(
                        "I_UI_BACK_BLUE", "UI_UI_BACK_BLUE",
                        "I_RS_RECORDS_SHIKI", "I_U_CONFIRM_SMALL", "I_U_CONFIRM_ALTERNATE",
                        "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL", "I_U_ADD_1", "I_U_ADD_2",
                    )
                )
                if place_add >= 4 or left_growth_to_courtyard:
                    return _return_courtyard("utilize_failed")
            if self._rule_appears("I_U_ADD_1", "I_U_ADD_2"):
                tries = int(getattr(self, "_ku_modal_shiki_tries", 0) or 0)
                if tries >= 6:
                    return _return_courtyard("utilize_failed")
                shiki_btns = [
                    b for b in ("C_SHIKIGAMI_LEFT_1", "C_SHIKIGAMI_LEFT_2", "C_SHIKIGAMI_LEFT_3")
                    if hasattr(runner, b)
                ]
                if shiki_btns:
                    shiki_btn = shiki_btns[tries % len(shiki_btns)]
                    self._ku_modal_shiki_tries = tries + 1
                    self._ku_shiki_clicked = True
                    return _act(f"click:{shiki_btn}")
            if page == "page_guild_realm_utilize":
                enter_fails = int((stats or {}).get("ku_enter_not_landed", 0) or 0)
                if enter_fails >= 3:
                    return _return_courtyard("utilize_failed")
                if enter_fails >= 1 and self._ku_best_choice is not None:
                    self._ku_failed_choices.add((
                        str(self._ku_best_choice.get("group") or "same_server"),
                        str(self._ku_best_choice.get("card_type") or ""),
                        int(self._ku_best_choice.get("card_value") or 0),
                    ))
                    self._ku_best_choice = None
                    if self.live is not None:
                        self.live._ku_card_selected = False
                if enter_fails >= 1 and not self._ku_tab_switched and self._rule_appears("I_UTILIZE_ZONES_GROUP"):
                    self._ku_tab_switched = True
                    return _act("click:I_UTILIZE_ZONES_GROUP")

        # 5. DemonRetreat：仅周六开放；进神社查验领奖/入口后非开放日直接安全返庭院，杜绝 寮<->神社 循环
        if self.task == "DemonRetreat":
            if page == "page_guild" and not getattr(self, "_dr_checked_shrine", False):
                if self._rule_appears("I_SHRINE"):
                    return _act("click:I_SHRINE")
            if page == "page_shirin":
                self._dr_checked_shrine = True
                self._dr_shrine_steps = getattr(self, "_dr_shrine_steps", 0) + 1
                if self._rule_appears("I_REWARD_ALL"):
                    return _act("click:I_REWARD_ALL")
                if self._rule_appears("I_ENTER_FIRE"):
                    return _act("click:I_ENTER_FIRE")
                if self._rule_appears("I_RANK_LSIT"):
                    return _return_courtyard("already_done")
                check_date = getattr(runner, "check_date", None)
                if callable(check_date):
                    try:
                        if not check_date(datetime.now()):
                            return _return_courtyard("not_open")
                    except Exception:
                        pass
                if self._rule_appears("I_HUNT") and getattr(self, "_dr_hunt_clicks", 0) < 2:
                    self._dr_hunt_clicks = getattr(self, "_dr_hunt_clicks", 0) + 1
                    return _act("click:I_HUNT")
                if self._dr_shrine_steps >= 2:
                    return _return_courtyard("not_open")

        # 6. MysteryShop：直达商店核查神秘商店入口（仅周三/周六开放，且严守 action_policy 不购买）
        if self.task == "MysteryShop":
            # 进入神秘商店子页后 page 识别为 None（非 page_mall），必须先在任意页判定 I_MS_SHARE，
            # 防止跌入教师 LLM 误点商品/分享并耗尽时间预算（实机 2026-12-09 a2a8a261）。
            if self._rule_appears("I_MS_SHARE"):
                return _return_courtyard("target_checked_returned")
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_MALL"):
                return _act("click:I_MAIN_GOTO_MALL")
            if page == "page_mall_recommend":
                for close_btn in ("I_AD_CLOSE_RED", "I_UI_BACK_YELLOW"):
                    if self._rule_appears(close_btn):
                        return _act(f"click:{close_btn}")
            if page == "page_mall":
                if self._rule_appears("I_ME_ENTER") and not getattr(self, "_ms_entered", False):
                    self._ms_entered = True
                    return _act("click:I_ME_ENTER")
                return _return_courtyard("not_open")
            # 若上一任务被中断遗留在探索地图/其它非商店页面，先确定性退回庭院再进商店，避免空等教师超时
            if page not in ("page_main", "page_mall_recommend", "page_mall") and not self._rule_appears("I_ME_ENTER"):
                for esc_btn in ("I_E_EXIT_CONFIRM", "I_EXPLORATION_TO_MAIN", "I_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_UI_BACK_RED"):
                    if self._rule_appears(esc_btn):
                        return _act(f"click:{esc_btn}")

        # 7. WeeklyTrifles：进寮 -> 展开折叠列表（绝不点收起）-> 调用 OAS enter_touch_fish -> 存储并返庭院
        if self.task == "WeeklyTrifles":
            if self._oas_cfg_bool("trifles", "save_touch_fish", default=True) is False and page == "page_main":
                return _return_courtyard("target_checked_returned")
            if page == "page_main" and not getattr(self, "_wt_checked_guild", False) and self._rule_appears("I_MAIN_GOTO_GUILD"):
                return _act("click:I_MAIN_GOTO_GUILD")
            if page == "page_guild":
                self._wt_checked_guild = True
                if self._rule_appears("I_WT_OPEN_FOLD_WINDOW"):
                    return _act("click:I_WT_OPEN_FOLD_WINDOW")
                if not getattr(self, "_wt_tried_touch_fish", False):
                    self._wt_tried_touch_fish = True
                    entered_tf = False
                    try:
                        from tasks.WeeklyTrifles.touch_fish_entry import enter_touch_fish
                        entered_tf = bool(enter_touch_fish(runner))
                    except Exception:
                        entered_tf = False
                    if hasattr(runner, "screenshot"):
                        try:
                            runner.screenshot()
                        except Exception:
                            pass
                    if not (entered_tf or self._rule_appears("I_CHECK_TOUCH_FISH", "I_WT_SAVE_ALL", "I_WT_TF_GOTO_MAIN")):
                        return _return_courtyard("target_checked_returned")
                    page = "page_touch_fish"
                else:
                    return _return_courtyard("target_checked_returned")
            if page == "page_touch_fish":
                if self._rule_appears("I_WT_HAPPY_GET"):
                    return _act("click:I_WT_HAPPY_GET")
                if self._rule_appears("I_WT_TF_CONFIRM"):
                    return _act("click:I_WT_TF_CONFIRM")
                if self._rule_appears("I_WT_SAVE_ALL") and not getattr(self, "_wt_saved_clicked", False):
                    self._wt_saved_clicked = True
                    return _act("click:I_WT_SAVE_ALL")
                reason = "touch_fish_saved" if getattr(self, "_wt_saved_clicked", False) else "already_done"
                return _return_courtyard(reason)

        # 7b. WeeklyPurchase（每周购买）：严格读取用户配置（config/{profile}.json -> weekly_purchase），
        #     仅执行用户明确启用的商店模块（千物宝箱 / 神龛 / 功勋商店 / 鼬乐币 / 商店子模块），
        #     绝不误入未启用的珍旅居/千物宝库，执行完毕后返回庭院并诚实签发完成/未完成回执。
        if self.task == "WeeklyPurchase":
            if self._wp_executed:
                if not self._wp_enabled_sections:
                    return _return_courtyard("nothing_to_do")
                return _return_courtyard(
                    "weekly_purchase_completed" if self._wp_all_succeeded else "weekly_purchase_incomplete"
                )
            wp_reason, wp_page = self._wp_execute_configured_shops(runner, page)
            if wp_page is not None:
                page = wp_page
            return _return_courtyard(wp_reason)

        # 8. Exploration：完整探索闭环（加成开启/关闭 + 定向精准选章 + 入口章名校验 +
        #    单刷 / 队长建房邀请好友 / 队员接邀 + 小纸人/宝箱/UP怪/自动轮换 + 多场打满 minions_cnt/limit_time 后返庭院）
        if self.task == "Exploration":
            battle_pages_exp = ("page_battle_prepare", "page_battle_team", "page_battle", "page_battle_result", "page_reward")
            if (
                self._generic_battle_saw_settlement
                and page not in battle_pages_exp
                and not self._any_battle_or_settlement_visible()
            ):
                self._exp_battles_fought += 1
                self._exp_battles_settled += 1
                self._exp_wait_start_mono = time.monotonic()
                self._exp_swipes = 0
                self._exp_toggle_retry_after_fill = 0
                if self._exp_last_monster_type == "boss":
                    self._exp_boss_settled = True
                    self._exp_post_boss_polls = 0
                try:
                    runner.current_count = self._exp_battles_settled
                except Exception:
                    pass
                self._generic_battle_entered = False
                self._generic_battle_saw_settlement = False
                self._post_settlement_overlay_clicks = 0
                target_num_log, target_lbl_log = self._exp_target_chapter(runner)
                minions_cnt_log, _ = self._exp_limits(runner)
                self._emit(
                    type="exploration_battle_done",
                    chapter=target_lbl_log or None,
                    chapter_num=target_num_log,
                    monster_type=self._exp_last_monster_type or "normal",
                    battles_settled=self._exp_battles_settled,
                    minions_cnt=minions_cnt_log,
                )

            # 在庭院且 worker 尚未预处理加成时，按探索配置开启金币/经验加成
            if page == "page_main" and not self._pre_task_buffs_handled:
                self._exp_ensure_buffs_opened(runner, page)

            exp_root, exp_cfg, invite_cfg = self._exp_get_config(runner)
            user_status = self._exp_user_status(runner)
            target_num, target_label = self._exp_target_chapter(runner)
            minions_cnt, limit_sec = self._exp_limits(runner)
            collect_paper = bool(getattr(exp_cfg, "collect_paper_reward", True)) if exp_cfg is not None else True
            auto_rotate_val = str(
                getattr(getattr(exp_cfg, "auto_rotate", None), "value", getattr(exp_cfg, "auto_rotate", "不")) or "不"
            ).strip() if exp_cfg is not None else "不"
            up_type_val = str(
                getattr(getattr(exp_cfg, "up_type", None), "value", getattr(exp_cfg, "up_type", "up_all")) or "up_all"
            ).strip() if exp_cfg is not None else "up_all"
            default_invite = bool(getattr(invite_cfg, "default_invite", True)) if invite_cfg is not None else True

            in_exp_combat = (
                page in ("page_battle_prepare", "page_battle", "page_battle_result", "page_reward")
                or self._any_battle_or_settlement_visible()
            )

            def _exp_finish(reason: str):
                self._exp_need_exit_chapter = True
                return _return_courtyard(reason)

            # 全局停止条件检查（仅在非战斗/结算画面触发）
            if not in_exp_combat:
                if self._exp_battles_settled >= minions_cnt:
                    return _exp_finish("exploration_limit_reached")
                elapsed_exp = time.monotonic() - self._started_monotonic
                internal_exp_budget = max(90.0, self._effective_time_budget_s() - 30.0)
                eff_exp_budget = min(limit_sec, internal_exp_budget)
                if elapsed_exp >= eff_exp_budget:
                    if elapsed_exp >= limit_sec and self._exp_battles_settled > 0:
                        self._exp_hit_configured_time_limit = True
                        return _exp_finish("exploration_time_limit")
                    return _exp_finish("time_budget_courtyard_return")
                max_budget_exp = int(getattr(self, "_run_max_actions", 0) or 0)
                used_steps_exp = int(getattr(self, "_predict_calls", 0) or 0)
                if max_budget_exp > 0 and (max_budget_exp - used_steps_exp) <= 8:
                    return _exp_finish(
                        "exploration_budget_done" if self._exp_battles_settled > 0 else "exploration_budget_exhausted"
                    )
                if self._exp_chapter_unavailable:
                    if page == "page_exp_main":
                        self._exp_chapter_unavailable = False
                    else:
                        return _exp_finish("exploration_chapter_not_found")
                # 若开局意外滞留在探索分支外的页面（如前一任务遗留的御灵/阴阳寮/结界/町中/其他探索子页），立即确定性退回，
                # 避免走外部 LLM 耗时 40~85s 才点返回（回归：2026-12-13 f36a7b82 / ac3f7b08）。
                if page in (
                    "page_guild",
                    "page_guild_realm",
                    "page_guild_realm_growth",
                    "page_guild_realm_utilize",
                    "page_town",
                    "page_shirin",
                    "page_mall",
                    "page_daily",
                    "page_activity",
                    "page_act_list",
                    "page_summon",
                    "page_goryou_realm",
                    "page_soul_zones",
                    "page_awake_zones",
                    "page_realm_raid",
                    "page_area_boss",
                    "page_delegation",
                    "page_hero_test",
                    "page_hero_mode",
                    "page_secret_zones",
                    "page_six_gates",
                    "page_bondling_fairyland",
                    "page_wanted",
                ):
                    for _eb in ("I_TOWN_GOTO_MAIN", "I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW", "I_UI_BACK_BLUE", "I_UI_BACK_RED"):
                        if self._rule_appears(_eb):
                            return _act(f"click:{_eb}")

                # 绘卷模式突破票上限检测（仅在探索大地图或章节入口页且读数可信时）
                scrolls_cfg = getattr(exp_root, "scrolls", None) if exp_root is not None else None
                if (
                    scrolls_cfg is not None
                    and bool(getattr(scrolls_cfg, "scrolls_enable", False))
                    and page in ("page_exploration", "page_exp_entrance")
                    and callable(getattr(runner, "_read_realm_raid_scrolls", None))
                ):
                    try:
                        import tasks.Exploration.page as _exp_pages
                        pg_obj = _exp_pages.page_exp_entrance if page == "page_exp_entrance" else _exp_pages.page_exploration
                        cu_s, _, tot_s = runner._read_realm_raid_scrolls(pg_obj)
                        thresh = int(getattr(scrolls_cfg, "scrolls_threshold", 25) or 25)
                        if tot_s > 0 and cu_s <= tot_s and cu_s >= thresh:
                            cd_sec = 1800
                            raw_cd = getattr(scrolls_cfg, "scrolls_cd", None)
                            if raw_cd is not None:
                                try:
                                    if hasattr(raw_cd, "total_seconds"):
                                        parsed_cd = int(raw_cd.total_seconds())
                                    elif isinstance(raw_cd, (int, float)):
                                        parsed_cd = int(raw_cd)
                                    else:
                                        s_cd = str(raw_cd).strip()
                                        days_cd = 0
                                        if " " in s_cd:
                                            d_part, s_cd = s_cd.split(" ", 1)
                                            days_cd = int(d_part.strip())
                                        hms = [int(x) for x in s_cd.strip().split(":")]
                                        if len(hms) == 3:
                                            parsed_cd = days_cd * 86400 + hms[0] * 3600 + hms[1] * 60 + hms[2]
                                        else:
                                            parsed_cd = 1800
                                    if parsed_cd > 0:
                                        cd_sec = max(60, min(86400, parsed_cd))
                                except Exception:
                                    cd_sec = 1800
                            self._exp_scrolls_yield = {
                                "current": int(cu_s),
                                "total": int(tot_s),
                                "threshold": int(thresh),
                                "cd_seconds": cd_sec,
                                "trigger_task": "RealmRaid",
                            }
                            self._emit(
                                type="exploration_scrolls_yield",
                                current=int(cu_s),
                                total=int(tot_s),
                                threshold=int(thresh),
                                cd_seconds=cd_sec,
                                trigger_task="RealmRaid",
                            )
                            return _exp_finish("exploration_scrolls_threshold")
                    except Exception:
                        pass

            # 退出探索确认弹窗
            if page == "page_exp_exit" or (
                self._rule_appears("I_E_CHECK_EXIT") and self._rule_appears("I_E_EXIT_CONFIRM")
            ):
                if self._exp_need_exit_chapter or self._cr.pending:
                    self._exp_need_exit_chapter = False
                    self._exp_last_monster_type = ""
                    self._exp_boss_settled = False
                    self._exp_post_boss_polls = 0
                    self._exp_swipes = 0
                    self._exp_wait_start_mono = time.monotonic()
                    return _act("click:I_E_EXIT_CONFIRM")
                if self._rule_appears("I_E_EXIT_CANCEL"):
                    return _act("click:I_E_EXIT_CANCEL")

            # 探索自动轮换狗粮设置页
            if page == "page_exp_settings" or self._rule_appears("I_E_OPEN_SETTINGS"):
                if auto_rotate_val == "是" and callable(getattr(runner, "fill_shikigami", None)):
                    fill_err: Optional[str] = None
                    fill_res: Any = None
                    try:
                        self._clear_device_click_history()
                        self._reset_device_stuck_timer()
                        try:
                            fill_res = runner.fill_shikigami(raise_on_empty=False)
                        except TypeError:
                            fill_res = runner.fill_shikigami()
                        if callable(getattr(runner, "screenshot", None)):
                            runner.screenshot()
                    except Exception as exc:
                        fill_err = f"{type(exc).__name__}: {exc}"
                        try:
                            if callable(getattr(runner, "screenshot", None)):
                                runner.screenshot()
                        except Exception:
                            pass
                    fill_info = (
                        fill_res
                        if isinstance(fill_res, dict)
                        else getattr(runner, "_last_fill_result", None)
                    )
                    after_cnt = int(fill_info.get("after", 0) or 0) if isinstance(fill_info, dict) else None
                    before_cnt = int(fill_info.get("before", 0) or 0) if isinstance(fill_info, dict) else None
                    added_cnt = int(fill_info.get("added", 0) or 0) if isinstance(fill_info, dict) else None
                    aborted_fill = bool(fill_info.get("aborted", False)) if isinstance(fill_info, dict) else False
                    self._exp_last_fill_mono = time.monotonic()
                    self._exp_toggle_retry_after_fill = 0
                    if fill_err is not None:
                        self._exp_last_fill_count = int(after_cnt or 0)
                        if self._exp_last_fill_count <= 0:
                            self._exp_fill_exhausted_until = time.monotonic() + 120.0
                    elif after_cnt is not None:
                        self._exp_last_fill_count = after_cnt
                        if after_cnt <= 0 and not aborted_fill:
                            self._exp_fill_exhausted_until = time.monotonic() + 120.0
                        else:
                            self._exp_fill_exhausted_until = 0.0
                    rarity_val = str(
                        getattr(getattr(exp_cfg, "choose_rarity", None), "value", getattr(exp_cfg, "choose_rarity", "N卡")) or "N卡"
                    ).strip() if exp_cfg is not None else "N卡"
                    self._emit(
                        type="exploration_auto_rotate_fill",
                        ok=(fill_err is None and not aborted_fill and (after_cnt is None or after_cnt > 0)),
                        before=before_cnt,
                        after=after_cnt,
                        added=added_cnt,
                        rarity=rarity_val,
                        aborted=aborted_fill,
                        error=fill_err,
                    )
                    # 若仍在设置弹窗内，仅点击「确定」或红色关闭，绝不落到 I_UI_BACK_YELLOW
                    if self._rule_appears("I_E_OPEN_SETTINGS"):
                        for close_set in ("I_E_SURE_BUTTON", "I_RED_CLOSE"):
                            if self._rule_appears(close_set):
                                return _act(f"click:{close_set}")
                        return _wait("exp_settings_still_open", sleep_s=0.4)
                    # 已回到探索主界面：若自动轮换处于关闭且有可用狗粮，精确点击左侧圆形开关开启
                    if (
                        self._rule_appears("I_E_AUTO_ROTATE_OFF")
                        and not self._rule_appears("I_E_AUTO_ROTATE_ON")
                        and time.monotonic() >= self._exp_fill_exhausted_until
                    ):
                        self._exp_toggle_retry_after_fill = 1
                        toggle_act = (
                            "click:C_AUTO_ROTATE_TOGGLE"
                            if hasattr(runner, "C_AUTO_ROTATE_TOGGLE")
                            else "click:I_E_AUTO_ROTATE_OFF"
                        )
                        return _act(toggle_act)
                    # 已返回探索主界面且自动轮换已开启（或确认无狗粮可加）：等待下一拍回到主界面决策，切勿误点退章返回键
                    return _wait("exp_fill_shikigami_done", sleep_s=0.3)
                for close_set in ("I_E_SURE_BUTTON", "I_RED_CLOSE"):
                    if self._rule_appears(close_set):
                        return _act(f"click:{close_set}")
                if self._rule_appears("I_E_OPEN_SETTINGS") and self._rule_appears("I_UI_BACK_YELLOW"):
                    return _act("click:I_UI_BACK_YELLOW")

            # 队长战后「继续邀请队友?」确认弹窗（I_GI_SURE）
            if (
                user_status == "leader"
                and page in ("page_exploration", "page_exp_entrance", None)
                and not in_exp_combat
                and self._rule_appears("I_GI_SURE")
            ):
                if callable(getattr(runner, "check_and_invite", None)):
                    try:
                        self._clear_device_click_history()
                        self._reset_device_stuck_timer()
                        if runner.check_and_invite(default_invite):
                            self._exp_wait_start_mono = time.monotonic()
                            return _wait("exp_leader_reinvite_done", sleep_s=0.4)
                    except Exception:
                        pass
                if default_invite and self._rule_appears("I_I_NO_DEFAULT"):
                    return _act("click:I_I_NO_DEFAULT")
                return _act("click:I_GI_SURE")

            # 队员在庭院/探索/入口接受队长邀请
            if user_status == "member" and page in ("page_main", "page_exploration", "page_exp_entrance", None) and not in_exp_combat:
                if self._rule_appears("I_I_ACCEPT", "I_I_ACCEPT_APPRENTICE", "I_I_ACCEPT_DEFAULT"):
                    if callable(getattr(runner, "check_then_accept", None)):
                        try:
                            self._clear_device_click_history()
                            self._reset_device_stuck_timer()
                            if runner.check_then_accept():
                                self._exp_wait_start_mono = time.monotonic()
                                return _wait("exp_member_accepted_invite", sleep_s=0.4)
                        except Exception:
                            pass
                    for acc_btn in ("I_I_ACCEPT_DEFAULT", "I_I_ACCEPT", "I_I_ACCEPT_APPRENTICE"):
                        if self._rule_appears(acc_btn):
                            return _act(f"click:{acc_btn}")
                if page in ("page_exploration", "page_exp_entrance"):
                    for box_btn in ("I_E_REWARD_BOX_SMALL", "I_E_REWARD_BOX_BIG"):
                        if self._rule_appears(box_btn):
                            return _act(f"click:{box_btn}")
                if (time.monotonic() - self._exp_wait_start_mono) >= self._exp_invite_wait_seconds(runner):
                    return _exp_finish("exploration_member_wait_timeout")
                return _wait("exp_member_wait_invite", sleep_s=1.0)

            # 庭院 -> 探索大地图（单刷 / 队长）
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_EXPLORATION"):
                return _act("click:I_MAIN_GOTO_EXPLORATION")

            # 队长建房弹窗（不公开 + 创建确认，可能在 page_exp_entrance 或 page=None 弹出）
            if (
                user_status == "leader"
                and not in_exp_combat
                and page in ("page_exp_entrance", None)
                and self._rule_appears("I_EXP_CREATE_ENSURE", "I_CREATE_ENSURE", "I_CREATE_ENSURE_2")
            ):
                for priv_off in ("I_ENSURE_PRIVATE_FALSE", "I_ENSURE_PRIVATE_FALSE_2"):
                    if self._rule_appears(priv_off):
                        return _act(f"click:{priv_off}")
                for cr_ok in ("I_EXP_CREATE_ENSURE", "I_CREATE_ENSURE", "I_CREATE_ENSURE_2"):
                    if self._rule_appears(cr_ok):
                        return _act(f"click:{cr_ok}")

            # 组队房间内（page_battle_team）：队长邀请好友并等待开战 / 队员等待队长开战
            if page == "page_battle_team" and not in_exp_combat:
                if user_status == "leader":
                    is_first_inv = (self._exp_battles_settled == 0 and not self._exp_invited_once)
                    friends_list = list(getattr(invite_cfg, "friend_list_v", []) or []) if invite_cfg is not None else []
                    self._emit(
                        type="exploration_team_invite_started",
                        friends=friends_list,
                        is_first=is_first_inv,
                        chapter=target_label or None,
                    )
                    if callable(getattr(runner, "run_invite", None)) and invite_cfg is not None:
                        self._clear_device_click_history()
                        self._reset_device_stuck_timer()
                        try:
                            inv_ok = bool(runner.run_invite(invite_cfg, is_first_inv))
                        except Exception as exc:
                            inv_ok = False
                            self._emit(
                                type="exploration_team_invite_error",
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        self._exp_invited_once = True
                        self._emit(
                            type="exploration_team_invite_done",
                            ok=inv_ok,
                            friends=friends_list,
                            is_first=is_first_inv,
                        )
                        if inv_ok:
                            self._exp_wait_start_mono = time.monotonic()
                            if callable(getattr(runner, "screenshot", None)):
                                try:
                                    runner.screenshot()
                                except Exception:
                                    pass
                            return _wait("exp_team_entered_map", sleep_s=0.4)
                        if callable(getattr(runner, "exit_room", None)):
                            try:
                                runner.exit_room()
                            except Exception:
                                pass
                        return _exp_finish("exploration_invite_failed")
                    # 无 run_invite 方法时的兜底单步动作（单元测试/轻桩）
                    for add_btn in ("I_ADD_2", "I_ADD_1", "I_ADD_NEW_1"):
                        if self._rule_appears(add_btn):
                            return _act(f"click:{add_btn}")
                    if self._rule_appears("I_FIRE"):
                        return _act("click:I_FIRE")
                    return _wait("exp_leader_wait_room", sleep_s=1.0)
                if user_status == "member":
                    if (time.monotonic() - self._exp_wait_start_mono) >= self._exp_invite_wait_seconds(runner):
                        if callable(getattr(runner, "exit_room", None)):
                            try:
                                runner.exit_room()
                            except Exception:
                                pass
                        return _exp_finish("exploration_member_wait_timeout")
                    return _wait("exp_member_wait_room", sleep_s=1.0)
                # 单刷模式误入房间则退出
                for back_rm in ("I_BACK_YELLOW", "I_UI_BACK_YELLOW", "I_GR_BACK_YELLOW"):
                    if self._rule_appears(back_rm):
                        return _act(f"click:{back_rm}")

            # 探索大地图（page_exploration）：先收宝箱，再精准选章
            if page == "page_exploration":
                self._exp_need_exit_chapter = False
                self._exp_last_monster_type = ""
                self._exp_boss_settled = False
                self._exp_post_boss_polls = 0
                self._exp_swipes = 0
                if user_status == "alone":
                    for box_btn in ("I_E_REWARD_BOX_SMALL", "I_E_REWARD_BOX_BIG"):
                        if self._rule_appears(box_btn):
                            return _act(f"click:{box_btn}")
                return _act("click:EXPLORATION_CHAPTER_SELECT")

            # 探索章节入口页（page_exp_entrance）：先核验章节是否匹配，再按身份进单刷或建房组队
            if page == "page_exp_entrance":
                self._exp_need_exit_chapter = False
                self._exp_last_monster_type = ""
                self._exp_boss_settled = False
                self._exp_post_boss_polls = 0
                self._exp_swipes = 0
                if self._rule_appears("I_E_REWARD_BOX_SMALL"):
                    return _act("click:I_E_REWARD_BOX_SMALL")
                if target_num is not None:
                    opened_num = self._exp_read_entrance_chapter(runner)
                    if opened_num is not None and opened_num != target_num:
                        self._exp_entrance_mismatch_retries += 1
                        self._emit(
                            type="exploration_chapter_mismatch",
                            expected=target_label,
                            actual=self._canonical_exploration_chapter(opened_num),
                            retries=self._exp_entrance_mismatch_retries,
                        )
                        if self._exp_entrance_mismatch_retries > 5:
                            return _exp_finish("exploration_chapter_mismatch")
                        if self._rule_appears("I_UI_BACK_YELLOW"):
                            return _act("click:I_UI_BACK_YELLOW")
                    else:
                        self._exp_entrance_mismatch_retries = 0
                if user_status == "leader":
                    if self._rule_appears("I_EXP_CREATE_TEAM"):
                        return _act("click:I_EXP_CREATE_TEAM")
                    if self._rule_appears("I_CREATE_ROOM"):
                        return _act("click:I_CREATE_ROOM")
                elif self._rule_appears("I_E_EXPLORATION_CLICK"):
                    return _act("click:I_E_EXPLORATION_CLICK")

            # 探索副本主界面（page_exp_main）：收宝箱/小纸人 -> 队友在线检测 -> 自动轮换 -> 打怪/右滑 -> 清空退章
            if page == "page_exp_main":
                for box_btn in ("I_E_REWARD_BOX_SMALL", "I_E_REWARD_BOX_BIG"):
                    if self._rule_appears(box_btn):
                        return _act(f"click:{box_btn}")
                if self._exp_boss_settled and not collect_paper:
                    self._exp_need_exit_chapter = True
                    if self._rule_appears("I_UI_BACK_YELLOW"):
                        return _act("click:I_UI_BACK_YELLOW")
                if collect_paper and self._rule_appears("I_BATTLE_REWARD"):
                    self._exp_wait_start_mono = time.monotonic()
                    self._exp_post_boss_polls = 0
                    return _act("click:I_BATTLE_REWARD")
                if user_status != "alone" and not self._exp_boss_settled:
                    if getattr(runner, "I_TEAM_EMOJI", None) is not None and not self._rule_appears("I_TEAM_EMOJI"):
                        self._exp_need_exit_chapter = True
                        if self._rule_appears("I_UI_BACK_YELLOW"):
                            return _act("click:I_UI_BACK_YELLOW")
                if (
                    auto_rotate_val == "是"
                    and self._rule_appears("I_E_AUTO_ROTATE_OFF")
                    and not self._rule_appears("I_E_AUTO_ROTATE_ON")
                ):
                    now_exp_rot = time.monotonic()
                    # 刚补完狗粮但自动轮换开关尚未点亮时，直接补点圆形开关，避免重复进出设置页
                    if (
                        self._exp_last_fill_count > 0
                        and (now_exp_rot - self._exp_last_fill_mono) < 12.0
                        and self._exp_toggle_retry_after_fill < 3
                    ):
                        self._exp_toggle_retry_after_fill += 1
                        toggle_act = (
                            "click:C_AUTO_ROTATE_TOGGLE"
                            if hasattr(runner, "C_AUTO_ROTATE_TOGGLE")
                            else "click:I_E_AUTO_ROTATE_OFF"
                        )
                        return _act(toggle_act)
                    if now_exp_rot >= self._exp_fill_exhausted_until:
                        if hasattr(runner, "C_CLICK_SETTINGS"):
                            return _act("click:C_CLICK_SETTINGS")
                        if self._rule_appears("I_E_SETTINGS_BUTTON"):
                            return _act("click:I_E_SETTINGS_BUTTON")
                elif (
                    auto_rotate_val == "不"
                    and self._rule_appears("I_E_AUTO_ROTATE_ON")
                    and not self._rule_appears("I_E_AUTO_ROTATE_OFF")
                ):
                    toggle_off_act = (
                        "click:C_AUTO_ROTATE_TOGGLE"
                        if hasattr(runner, "C_AUTO_ROTATE_TOGGLE")
                        else "click:I_E_AUTO_ROTATE_ON"
                    )
                    return _act(toggle_off_act)
                if user_status == "member":
                    if (time.monotonic() - self._exp_wait_start_mono) >= self._exp_invite_wait_seconds(runner):
                        self._exp_need_exit_chapter = True
                        if self._rule_appears("I_UI_BACK_YELLOW"):
                            return _act("click:I_UI_BACK_YELLOW")
                        return _exp_finish("exploration_member_wait_timeout")
                    return _wait("exp_member_wait_battle", sleep_s=1.0)
                if self._exp_boss_settled and not self._rule_appears("I_BOSS_BATTLE_BUTTON"):
                    if collect_paper and self._exp_post_boss_polls < 2:
                        self._exp_post_boss_polls += 1
                        return _wait("exp_wait_paper_reward", sleep_s=0.8)
                    # Boss 已打完且无剩余小纸人：退出当前章重新开一轮
                    self._exp_need_exit_chapter = True
                    if self._rule_appears("I_UI_BACK_YELLOW"):
                        return _act("click:I_UI_BACK_YELLOW")
                if self._rule_appears("I_BOSS_BATTLE_BUTTON"):
                    self._exp_last_monster_type = "boss"
                    self._exp_swipes = 0
                    return _act("click:I_BOSS_BATTLE_BUTTON")
                if up_type_val != "up_all" and callable(getattr(runner, "search_up_fight", None)):
                    try:
                        up_btn = runner.search_up_fight()
                    except Exception:
                        up_btn = None
                    if up_btn is not None:
                        self._exp_last_monster_type = "normal"
                        self._exp_swipes = 0
                        rf = getattr(up_btn, "roi_front", None)
                        if rf is not None and len(rf) >= 4:
                            try:
                                from module.atom.click import RuleClick
                                box_rf = (int(rf[0]), int(rf[1]), max(1, int(rf[2])), max(1, int(rf[3])))
                                setattr(
                                    runner,
                                    "C_EXP_UP_MONSTER",
                                    RuleClick(roi_front=box_rf, roi_back=box_rf, name="exp_up_monster"),
                                )
                                return _act("click:C_EXP_UP_MONSTER")
                            except Exception:
                                pass
                        return _act("click:I_NORMAL_BATTLE_BUTTON")
                else:
                    for fight_btn in ("I_NORMAL_BATTLE_BUTTON", "I_BATTLE_START"):
                        if self._rule_appears(fight_btn):
                            self._exp_last_monster_type = "normal"
                            self._exp_swipes = 0
                            return _act(f"click:{fight_btn}")
                at_end_28 = bool(target_num == 28 and self._rule_appears("I_SWIPE_END"))
                if not at_end_28 and self._exp_swipes < 3 and hasattr(runner, "S_SWIPE_BACKGROUND_RIGHT"):
                    self._exp_swipes += 1
                    return _act("swipe:S_SWIPE_BACKGROUND_RIGHT")
                # 地图已滑到尽头无目标怪：退出当前章节进入下一轮（直到打满 minions_cnt 或超时）
                self._exp_need_exit_chapter = True
                self._exp_swipes = 0
                if self._rule_appears("I_UI_BACK_YELLOW"):
                    return _act("click:I_UI_BACK_YELLOW")
                return _exp_finish(
                    "exploration_exit_chapter_failed" if self._exp_battles_settled > 0 else "no_actionable_target_left"
                )

        # 8b. BondlingFairyland（契灵之境）：按配置选择地域（平安京/逢魔之原）与模式（探查/结契）
        if self.task == "BondlingFairyland":
            b_cls = self._oas_cfg_str("bondling_config", "bondling_stone_class")
            b_mode = self._oas_cfg_str("bondling_config", "bondling_mode")
            area1_classes = {"镇墓兽", "火灵", "茨球", "小黑"}
            area2_classes = {"针女", "薙魂", "月魔兔", "狐火"}
            target_area_rule = (
                "C_AREA_1" if b_cls in area1_classes else ("C_AREA_2" if b_cls in area2_classes else "")
            )
            if self._rule_appears("I_CHECK_AREA") and target_area_rule and hasattr(runner, target_area_rule):
                self._bf_area_selected = True
                self._emit(type="oas_stage_selected", task=self.task, stage=f"{b_cls}({target_area_rule})", rule=target_area_rule)
                return _act(f"click:{target_area_rule}")
            if page == "page_bondling_fairyland" or self._rule_appears("I_BF_STORE", "I_BALL_AREA"):
                if target_area_rule and not getattr(self, "_bf_area_selected", False) and self._rule_appears("I_BALL_AREA"):
                    tries = int(getattr(self, "_bf_area_open_tries", 0) or 0)
                    if tries < 2:
                        self._bf_area_open_tries = tries + 1
                        return _act("click:I_BALL_AREA")
                    self._bf_area_selected = True
                if "只刷探查" in b_mode:
                    if self._rule_appears("I_BF_SEARSH"):
                        return _act("click:I_BF_SEARSH")
                else:
                    for b_btn in (
                        "I_BF_LOCAL_1_AZURE_BASAN",
                        "I_BF_LOCAL_2_SNOWBALL",
                        "I_BF_LOCAL_3_LITTLE_KURO",
                        "I_BF_LOCAL_5_TOMB_GUARD",
                        "I_BF_SEARSH",
                    ):
                        if self._rule_appears(b_btn):
                            return _act(f"click:{b_btn}")

        # 9. Chess：庭院 -> 町中 -> 游乐场（I_TOWN_GOTO_ENTERTAINMENT，带飘动灯笼 3 帧抗抖重采）-> 百鬼棋局 -> 开局/匹配等待/结算返庭院
        if self.task == "Chess":
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TOWN"):
                return _act("click:I_MAIN_GOTO_TOWN")
            if page == "page_town":
                for attempt in range(3):
                    if self._rule_appears("I_TOWN_GOTO_ENTERTAINMENT"):
                        return _act("click:I_TOWN_GOTO_ENTERTAINMENT")
                    if attempt < 2 and hasattr(runner, "screenshot"):
                        time.sleep(0.35)
                        try:
                            runner.screenshot()
                        except Exception:
                            break
            if page == "page_entertainment":
                if self._rule_appears("I_SKIP"):
                    return _act("click:I_SKIP")
                if self._rule_appears("I_ENTERTAINMENT_GOTO_CHESS"):
                    return _act("click:I_ENTERTAINMENT_GOTO_CHESS")
            if page == "page_chess_result" or self._rule_appears(
                "I_GAME_OVER_1", "I_GAME_OVER_2", "I_CHESS_EXIT_TO_LOBBY", "I_CHESS_EXIT_TO_LOBBY_2", "I_REWARD_CHESS"
            ):
                self._generic_battle_saw_settlement = True
                return _return_courtyard("battle_settled")
            if self._rule_appears("I_CANCEL_WAITING"):
                wait_since = float(getattr(self, "_chess_start_clicked_at", 0.0) or 0.0)
                if wait_since and (time.monotonic() - wait_since) > 120.0:
                    return _return_courtyard("matchmaking_timeout")
                return _wait("chess_matchmaking", sleep_s=1.0)
            if page == "page_chess_battle" or self._rule_appears(
                "I_CHECK_CHESS_BATTLE", "I_SELECT_GRIGRI", "I_USE_SOUL", "I_MARKET", "I_EXPERIENCE"
            ):
                self._chess_entered_battle = True
                if self._rule_appears("I_SELECT_GRIGRI"):
                    if not hasattr(runner, "C_GRIGRI_OPTION_2"):
                        try:
                            from module.atom.click import RuleClick
                            setattr(
                                runner,
                                "C_GRIGRI_OPTION_2",
                                RuleClick(roi_front=(598, 205, 90, 130), roi_back=(598, 205, 90, 130), name="grigri_option_2"),
                            )
                        except Exception:
                            pass
                    if hasattr(runner, "C_GRIGRI_OPTION_2"):
                        return _act("click:C_GRIGRI_OPTION_2")
                if self._rule_appears("I_USE_SOUL"):
                    for soul_btn in ("I_SELECT_SOUL_1", "I_SELECT_SOUL_2", "I_SELECT_SOUL_3", "I_USE_SOUL"):
                        if self._rule_appears(soul_btn):
                            return _act(f"click:{soul_btn}")
            if page == "page_chess":
                # 仅在真实进入过棋局对局（_chess_entered_battle=True）后回到大厅才算本局结算结束；
                # 严禁在刚点完 I_CHESS_START 仍在匹配过渡时就误判 battle_settled 逃跑！
                if getattr(self, "_chess_entered_battle", False):
                    return _return_courtyard("battle_settled")
                if self._rule_appears("I_CHESS_START"):
                    clicked_at = float(getattr(self, "_chess_start_clicked_at", 0.0) or 0.0)
                    if not getattr(self, "_chess_started_match", False) or (time.monotonic() - clicked_at) >= 12.0:
                        self._chess_started_match = True
                        self._chess_start_clicked_at = time.monotonic()
                        return _act("click:I_CHESS_START")
                    return _wait("chess_matchmaking", sleep_s=1.0)
                if getattr(self, "_chess_started_match", False):
                    if (time.monotonic() - float(getattr(self, "_chess_start_clicked_at", 0.0) or 0.0)) < 120.0:
                        return _wait("chess_matchmaking", sleep_s=1.0)
                    return _return_courtyard("matchmaking_timeout")

        # 10. DailyTrifles（每日琐事）：严格读取用户配置（config/{profile}.json -> daily_trifles），
        #     按配置执行每日召唤 / 庭院事务 / 收取邮件 / 寮祈愿捐赠 / 好友吉闻 / 商店签到与购体，
        #     全部完成后返回庭院并诚实签发 daily_trifles_completed / daily_trifles_incomplete 回执。
        if self.task == "DailyTrifles":
            if self._dt_executed:
                if not self._dt_enabled_sections:
                    return _return_courtyard("nothing_to_do")
                return _return_courtyard(
                    "daily_trifles_completed" if self._dt_all_succeeded else "daily_trifles_incomplete"
                )
            dt_reason, dt_page = self._dt_execute_configured_trifles(runner, page)
            if dt_page is not None:
                page = dt_page
            return _return_courtyard(dt_reason)

        # 10b. WantedQuests（悬赏封印）：庭院开板 -> OCR 核验真实进度 + 新/旧版一键追踪 ->
        #      探索左侧追踪栏逐条执行（挑战/秘闻/探索多轮战斗）-> 回庭院二次核验面板确认全清。
        #      彻底消除旧版圆形 I_TRACE_ENABLE 模板失配导致的 2 拍伪 already_done。
        if self.task == "WantedQuests":
            battle_pages = ("page_battle_prepare", "page_battle_team", "page_battle", "page_battle_result", "page_reward")
            if self._generic_battle_saw_settlement and page not in battle_pages:
                if self._wq_in_combat_route:
                    self._wq_battles_settled += 1
                    self._wq_current_route_fights += 1
                    self._wq_in_combat_route = False
                    self._wq_exp_fought_in_chapter = True
                self._generic_battle_saw_settlement = False
                self._generic_battle_entered = False
                self._post_settlement_overlay_clicks = 0

            # 步数余量预警：留足 8 步安全退出章节/探索并回庭院，绝不超时硬杀或伪报 already_done
            max_budget = int(getattr(self, "_run_max_actions", 0) or 0)
            used_steps = int(getattr(self, "_predict_calls", 0) or 0)
            if max_budget > 0 and (max_budget - used_steps) <= 8:
                self._wq_lifecycle_complete = True
                self._wq_panel_verified_complete = False
                return _return_courtyard("wanted_budget_courtyard_return")

            # 探索退出确认弹窗 & 探索/悬赏宝箱
            if page == "page_exp_exit" or (
                self._rule_appears("I_E_CHECK_EXIT") and self._rule_appears("I_E_EXIT_CONFIRM")
            ):
                return _act("click:I_E_EXIT_CONFIRM")
            if self._rule_appears("I_WQ_BOX"):
                return _act("click:I_WQ_BOX")
            if page == "page_exploration" and self._rule_appears("I_E_REWARD_BOX_BIG"):
                return _act("click:I_E_REWARD_BOX_BIG")

            # 秘闻剧情对话推进
            if self._wq_current_route_type == "秘闻" and self._wq_secret_dialogue_visible(runner):
                return _act(self._wq_ensure_click_rule(runner, "C_SECRET_CHAT", (540, 615, 180, 40)))

            # 1) 挑战券战斗界面（I_WQC_FIRE）
            if page == "page_wanted_challenge" or self._rule_appears("I_WQC_FIRE"):
                self._wq_goto_clicked_at = 0.0
                self._wq_goto_wait_polls = 0
                if self._wq_current_route_fights >= self._wq_current_target_fights:
                    self._wq_current_route_type = None
                    for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED", "I_UI_BACK_YELLOW"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                if not self._wq_challenge_locked and self._rule_appears("I_WQC_UNLOCK"):
                    self._wq_challenge_locked = True
                    return _act("click:I_WQC_UNLOCK")
                if self._rule_appears("I_WQC_FIRE"):
                    self._wq_in_combat_route = True
                    return _act("click:I_WQC_FIRE")

            # 2) 秘闻副本界面（I_WQSE_FIRE / I_SE_FIRE / I_WQSE_SPECIAL_FIRE）
            if page == "page_secret_chapter" or self._rule_appears(
                "I_WQSE_FIRE", "I_SE_FIRE", "I_WQSE_SPECIAL_FIRE",
            ):
                self._wq_goto_clicked_at = 0.0
                self._wq_goto_wait_polls = 0
                if self._rule_appears("I_CHAT_CLOSE_BUTTON"):
                    return _act("click:I_CHAT_CLOSE_BUTTON")
                if self._rule_appears("I_WQSE_SPECIAL_FIRE") or (
                    self._wq_current_route_fights >= self._wq_current_target_fights
                ):
                    self._wq_current_route_type = None
                    for b in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW", "I_UI_BACK_RED", "I_UI_BACK_BLUE"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                for sf in ("I_WQSE_FIRE", "I_SE_FIRE"):
                    if self._rule_appears(sf):
                        self._wq_in_combat_route = True
                        return _act(f"click:{sf}")

            # 3) 探索章节地图内（page_exp_main）
            if page == "page_exp_main":
                self._wq_goto_clicked_at = 0.0
                self._wq_goto_wait_polls = 0
                if self._rule_appears("I_BATTLE_REWARD"):
                    return _act("click:I_BATTLE_REWARD")
                if self._rule_appears("I_GET_REWARD") and self._rule_appears("I_RED_CLOSE"):
                    return _act("click:I_RED_CLOSE")
                if self._rule_appears("I_BOSS_BATTLE_BUTTON"):
                    self._wq_in_combat_route = True
                    return _act("click:I_BOSS_BATTLE_BUTTON")
                hl_box = self._wq_find_exp_highlight(runner)
                if hl_box is not None:
                    self._wq_in_combat_route = True
                    self._wq_exp_swipes = 0
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_EXP_HIGHLIGHT", hl_box))
                if self._wq_current_boss_only and self._rule_appears("I_NORMAL_BATTLE_BUTTON"):
                    self._wq_in_combat_route = True
                    return _act("click:I_NORMAL_BATTLE_BUTTON")
                if self._rule_appears("I_SWIPE_END") or self._wq_exp_swipes >= 4:
                    self._wq_exp_exiting = True
                    for b in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                if hasattr(runner, "S_SWIPE_BACKGROUND_RIGHT"):
                    self._wq_exp_swipes += 1
                    return _act("swipe:S_SWIPE_BACKGROUND_RIGHT")
                self._wq_exp_exiting = True
                for b in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                    if self._rule_appears(b):
                        return _act(f"click:{b}")

            # 4) 探索章节入口弹窗（page_exp_entrance）
            if page == "page_exp_entrance" or self._rule_appears("I_E_EXPLORATION_CLICK"):
                self._wq_goto_clicked_at = 0.0
                self._wq_goto_wait_polls = 0
                if self._wq_exp_exiting:
                    self._wq_exp_exiting = False
                    self._wq_exp_chapter_passes += 1
                if self._wq_exp_chapter_passes >= self._wq_current_target_fights or (
                    self._wq_exp_chapter_passes > 0 and not self._wq_exp_fought_in_chapter
                ):
                    self._wq_exp_chapter_passes = 0
                    self._wq_exp_fought_in_chapter = False
                    self._wq_exp_swipes = 0
                    self._wq_current_route_type = None
                    for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED", "I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                if self._rule_appears("I_E_EXPLORATION_CLICK"):
                    self._wq_exp_swipes = 0
                    self._wq_exp_fought_in_chapter = False
                    return _act("click:I_E_EXPLORATION_CLICK")

            # 5) 单个悬赏妖怪详情弹窗（page_wanted_detail，兼容旧版 I_GOTO_1..4 与新版 OCR「前往」列表）
            wq_detail_ocr = None
            if (
                page != "page_wanted_detail"
                and not self._rule_appears("I_TRACE_TRUE", "I_TRACE_FALSE", "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4")
                and page in (None, "page_wanted", "page_exploration")
                and self._rule_appears("I_UI_BACK_RED", "UI_UI_BACK_RED")
            ):
                wq_detail_ocr = self._wq_parse_detail_ocr(runner)
            if (
                page == "page_wanted_detail"
                or self._rule_appears("I_TRACE_TRUE", "I_TRACE_FALSE", "I_GOTO_1", "I_GOTO_2", "I_GOTO_3", "I_GOTO_4")
                or wq_detail_ocr is not None
            ):
                if self._rule_appears("I_TRACE_FALSE") and not self._rule_appears("I_TRACE_TRUE"):
                    for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_TRACE_ONE_CLOSE", (170, 30, 400, 100)))
                choice = self._wq_choose_route(runner, self._wq_need_num)
                if choice.get("action") == "goto":
                    self._wq_current_route_type = choice["route_type"]
                    self._wq_current_target_fights = int(choice["do_num"])
                    self._wq_current_route_fights = 0
                    self._wq_current_monster = str(choice.get("monster") or "")
                    self._wq_current_boss_only = bool(choice.get("boss_only"))
                    self._wq_exp_chapter_passes = 0
                    self._wq_exp_swipes = 0
                    self._wq_exp_fought_in_chapter = False
                    self._wq_exp_exiting = False
                    self._wq_challenge_locked = False
                    self._wq_untrace_detail_clicks = 0
                    self._wq_goto_clicked_at = time.monotonic()
                    self._wq_goto_wait_polls = 0
                    self._wq_executed_routes.add(
                        (str(choice["route_type"]), str(choice["dest"]), int(choice["number"]))
                    )
                    self._emit(
                        type="wanted_route_selected",
                        monster=self._wq_current_monster,
                        route_type=self._wq_current_route_type,
                        dest=choice["dest"],
                        do_num=self._wq_current_target_fights,
                        goto=choice["goto_attr"],
                    )
                    return _act(f"click:{choice['goto_attr']}")
                if self._rule_appears("I_TRACE_TRUE"):
                    self._wq_untrace_detail_clicks += 1
                    self._wq_untraced_total += 1
                    return _act("click:I_TRACE_TRUE")
                untrace_box = choice.get("trace_box")
                if (
                    untrace_box is not None
                    and bool(choice.get("trace_is_cancel", False))
                    and self._wq_untrace_detail_clicks < 2
                    and self._wq_untraced_total < 8
                ):
                    self._wq_untrace_detail_clicks += 1
                    self._wq_untraced_total += 1
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_UNTRACE_OCR", untrace_box))
                if self._wq_untrace_detail_clicks == 0:
                    self._wq_unusable_routes += 1
                self._wq_untrace_detail_clicks = 0
                for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED"):
                    if self._rule_appears(b):
                        return _act(f"click:{b}")
                return _act(self._wq_ensure_click_rule(runner, "C_WQ_TRACE_ONE_CLOSE", (170, 30, 400, 100)))

            # 5.5) 悬赏协作邀请好友弹窗（支持指定好友与默认最多 5 人批量邀请）
            inv_modal = self._wq_analyze_invite_modal(runner)
            if not inv_modal["is_open"]:
                self._wq_invite_modal_steps = 0
                self._wq_invite_ensure_fails = 0
            if inv_modal["is_open"]:
                self._wq_invite_modal_steps += 1
                invite_enabled, vip_name = self._wq_get_invite_config(runner)
                _last_inv_act = str(self._recent_actions[-1] if self._recent_actions else "")
                if _last_inv_act in ("click:I_WQ_INVITE_ENSURE", "click:C_WQ_INVITE_ENSURE"):
                    self._wq_invite_ensure_fails = int(getattr(self, "_wq_invite_ensure_fails", 0) or 0) + 1

                def _click_invite_ensure():
                    if self._wq_invite_active_slot is not None:
                        self._wq_invited_slots.add(self._wq_invite_active_slot)
                    self._wq_invite_active_slot = None
                    if inv_modal["tpl_ensure"]:
                        return _act("click:I_WQ_INVITE_ENSURE")
                    if inv_modal["ensure_box"] is not None:
                        return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_ENSURE", inv_modal["ensure_box"]))
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_ENSURE", (500, 540, 132, 60)))

                def _click_invite_cancel():
                    if self._wq_invite_active_slot is not None:
                        self._wq_invited_slots.add(self._wq_invite_active_slot)
                    self._wq_invite_active_slot = None
                    self._wq_invite_modal_steps = 0
                    self._wq_invite_modal_picks = 0
                    self._wq_invite_ensure_fails = 0
                    if inv_modal["tpl_cancel"]:
                        return _act("click:I_WQ_INVITE_CANCEL")
                    if inv_modal["cancel_box"] is not None:
                        return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_CANCEL", inv_modal["cancel_box"]))
                    for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_CANCEL", (230, 540, 132, 60)))

                # 若点完「邀请/确定」后弹窗未关闭（如 0 人有效选中或按钮置灰导致 changed=False），
                # 立即改点「取消」关闭弹窗继续悬赏，绝不死点 I_WQ_INVITE_ENSURE 触发连点封禁与 C_SPECIAL_MAIN 死循环（回归：eb356906）。
                if (
                    not invite_enabled
                    or self._wq_invite_modal_steps > 10
                    or (int(getattr(self, "_wq_invite_ensure_fails", 0) or 0) >= 1 and last_changed is False)
                    or int(getattr(self, "_wq_invite_ensure_fails", 0) or 0) >= 2
                ):
                    if int(getattr(self, "_wq_invite_ensure_fails", 0) or 0) >= 1:
                        self._emit(type="wanted_invite_cancel", mode="ensure_inert")
                    return _click_invite_cancel()

                if vip_name:
                    if inv_modal["selected"] or (self._wq_invite_modal_picks > 0 and last_changed is not False):
                        self._emit(type="wanted_invite_confirm", mode="vip", friend=vip_name)
                        return _click_invite_ensure()
                    matched_box = None
                    for fname, fbox in inv_modal["friend_items"]:
                        if vip_name in fname or fname in vip_name:
                            matched_box = fbox
                            break
                    if matched_box is not None:
                        self._wq_invite_modal_picks += 1
                        return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_FRIEND", matched_box))
                    if not self._wq_invite_tried_diff_svr:
                        self._wq_invite_tried_diff_svr = True
                        if self._rule_appears("I_WQ_INVITE_DIFF_SVR"):
                            return _act("click:I_WQ_INVITE_DIFF_SVR")
                        if inv_modal["diff_svr_box"] is not None:
                            return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_DIFF_SVR", inv_modal["diff_svr_box"]))
                    self._emit(type="wanted_invite_cancel", mode="vip_not_found", friend=vip_name)
                    return _click_invite_cancel()

                # 默认批量邀请（对应 OAS invite_five：最多勾选 5 位好友后点确定）
                if self._wq_invite_modal_picks < 5:
                    next_box = None
                    for _fname, fbox in inv_modal["friend_items"]:
                        key_xy = (fbox[0] // 40, fbox[1] // 40)
                        if key_xy not in self._wq_invite_clicked_boxes:
                            self._wq_invite_clicked_boxes.add(key_xy)
                            next_box = fbox
                            break
                    if next_box is not None:
                        self._wq_invite_modal_picks += 1
                        return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_FRIEND", next_box))
                    if inv_modal["tpl_ensure"] and not inv_modal["friend_items"]:
                        f_attr = f"I_WQ_FRIEND_{self._wq_invite_modal_picks + 1}"
                        if hasattr(runner, f_attr):
                            self._wq_invite_modal_picks += 1
                            return _act(f"click:{f_attr}")
                if inv_modal["selected"] or self._wq_invite_modal_picks > 0:
                    self._emit(type="wanted_invite_confirm", mode="batch", picks=self._wq_invite_modal_picks)
                    return _click_invite_ensure()
                self._emit(type="wanted_invite_cancel", mode="no_friend")
                return _click_invite_cancel()

            # 6) 悬赏封印主面板（page_wanted）
            if page == "page_wanted" or self._wq_is_panel_open(runner):
                if last_changed is False and self._wq_last_claim_box is not None:
                    dead = getattr(self, "_wq_dead_claim_boxes", None)
                    if dead is None:
                        dead = set()
                        self._wq_dead_claim_boxes = dead
                    dead.add(self._wq_last_claim_box)
                    self._wq_last_claim_box = None
                if self._wq_invite_active_slot is not None and last_changed is False:
                    # 点击该卡位「+ 邀请好友」未弹出邀请框，记入已尝试集合避免死循环
                    self._wq_invited_slots.add(self._wq_invite_active_slot)
                    self._wq_invite_active_slot = None
                    self._wq_invite_modal_steps = 0
                info = self._wq_analyze_panel(runner)
                self._emit(
                    type="wanted_panel_checked",
                    phase=self._wq_phase,
                    trace_state=info["trace_state"],
                    unfinished_count=len(info["unfinished"]),
                    unfinished=info["unfinished"][:6],
                    invite_count=len(info.get("invite_boxes") or []),
                    mystery_count=len(info["mystery"]),
                    verified_complete=info["verified_complete"],
                    has_ocr=info["has_ocr"],
                )
                if self._wq_initial_unfinished is None and info["has_ocr"]:
                    self._wq_initial_unfinished = len(info["unfinished"])

                # 6a. 面板卡片上有可领取奖励，先领奖
                if info["claim_boxes"] and self._wq_panel_claim_clicks < 6:
                    cbox = info["claim_boxes"][0]
                    self._wq_panel_claim_clicks += 1
                    self._wq_last_claim_box = cbox
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_CLAIM", cbox))

                # 6a.5 存在未邀请的协作悬赏卡片（如「+ 邀请好友」），先邀请好友再追踪/离开
                invite_enabled, _vip = self._wq_get_invite_config(runner)
                if invite_enabled and self._wq_invite_total_opens < 6:
                    pending_invites = [
                        (s_idx, ibox)
                        for s_idx, ibox in (info.get("invite_boxes") or [])
                        if s_idx not in self._wq_invited_slots
                    ]
                    if pending_invites and (
                        info["trace_state"] != "enable" or self._wq_phase == "verify_panel"
                    ):
                        s_idx, ibox = pending_invites[0]
                        self._wq_invite_active_slot = s_idx
                        self._wq_invite_modal_picks = 0
                        self._wq_invite_modal_steps = 0
                        self._wq_invite_ensure_fails = 0
                        self._wq_invite_tried_diff_svr = False
                        self._wq_invite_clicked_boxes = set()
                        self._wq_invite_total_opens += 1
                        self._emit(type="wanted_invite_open", slot=s_idx, box=list(ibox))
                        return _act(self._wq_ensure_click_rule(runner, "C_WQ_INVITE_OPEN", ibox))

                # 6b. OCR 确认面板无未完成悬赏（双帧确认防过渡帧误判）
                if info["verified_complete"]:
                    self._wq_panel_verify_stable += 1
                    if self._wq_panel_verify_stable < 2:
                        return _wait("wq_panel_verify_confirm", sleep_s=0.45)
                    self._wq_panel_verified_complete = True
                    self._wq_lifecycle_complete = True
                    self._wq_unrevealed_mystery = bool(info["mystery"])
                    if self._wq_battles_settled > 0:
                        done_reason = "wanted_quests_completed"
                    elif info["mystery"]:
                        done_reason = "wanted_unrevealed_mystery"
                    else:
                        done_reason = "already_done"
                    return _return_courtyard(done_reason)

                self._wq_panel_verify_stable = 0

                # 6c. 已从探索回来核验但仍有未完成悬赏：最多再入一次探索，否则诚实回报 wanted_unfinished
                if self._wq_phase == "verify_panel":
                    if (
                        self._wq_verify_reenter < 1
                        and self._wq_unusable_routes == 0
                        and info["trace_state"] in ("enable", "disable")
                    ):
                        self._wq_verify_reenter += 1
                        self._wq_list_scrolls = 0
                        self._wq_phase = "panel_check"
                    else:
                        self._wq_lifecycle_complete = True
                        self._wq_panel_verified_complete = False
                        return _return_courtyard("wanted_unfinished")

                # 6d. 尚未全部追踪：优先点新版 OCR 框（或旧模板）「一键追踪」
                if info["trace_state"] == "enable":
                    self._wq_panel_no_trace_polls = 0
                    if info["trace_box"] is not None:
                        return _act(self._wq_ensure_click_rule(runner, "C_WQ_TRACE_ENABLE", info["trace_box"]))
                    if self._rule_appears("I_TRACE_ENABLE"):
                        return _act("click:I_TRACE_ENABLE")

                # 6e. 已全部追踪（出现「取消追踪」）：关面板去探索做悬赏
                if info["trace_state"] == "disable":
                    self._wq_traced = True
                    self._wq_phase = "goto_exploration"
                    for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")

                # 6f. 未识别到追踪按钮但面板未通过完成核验：绝不伪报 already_done
                self._wq_panel_no_trace_polls += 1
                if self._wq_panel_no_trace_polls < 2:
                    return _wait("wq_panel_trace_settle", sleep_s=0.5)
                if not self._wq_visited_exploration:
                    self._wq_phase = "goto_exploration"
                    for b in ("I_UI_BACK_RED", "UI_UI_BACK_RED"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                self._wq_lifecycle_complete = True
                self._wq_panel_verified_complete = False
                return _return_courtyard("wanted_unfinished")

            # 7) 探索大地图（page_exploration）
            if page == "page_exploration":
                self._wq_visited_exploration = True
                self._wq_untrace_detail_clicks = 0
                if self._wq_exp_exiting:
                    self._wq_exp_exiting = False
                    self._wq_exp_chapter_passes = 0
                if self._wq_phase == "verify_panel":
                    self._wq_goto_clicked_at = 0.0
                    self._wq_goto_wait_polls = 0
                    for b in ("I_EXPLORATION_TO_MAIN", "I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                # 点完「前往」后探索地图会先收起详情卷轴并自动平移视角再弹出目标章节/式神碎片界面（约 1~2s），
                # 短等 1~2 拍让跳转落地，避免立刻误点左侧悬赏栏把详情卷轴重新盖到目标章节上（回归：1159d0e7 step_0005->0007）。
                if (
                    self._wq_goto_clicked_at > 0.0
                    and (time.monotonic() - self._wq_goto_clicked_at) < 4.0
                    and self._wq_goto_wait_polls < 2
                    and self._wq_current_route_type in ("挑战", "探索", "秘闻")
                ):
                    self._wq_goto_wait_polls += 1
                    return _wait("wq_goto_transition_wait", sleep_s=1.0)
                self._wq_goto_clicked_at = 0.0
                self._wq_goto_wait_polls = 0
                if self._wq_unusable_routes >= 2:
                    if self._wq_list_scrolls < 4 and hasattr(runner, "S_WQ_LIST_UP"):
                        self._wq_unusable_routes = 0
                        self._wq_list_scrolls += 1
                        return _act("swipe:S_WQ_LIST_UP")
                    self._wq_phase = "verify_panel"
                    for b in ("I_EXPLORATION_TO_MAIN", "I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW"):
                        if self._rule_appears(b):
                            return _act(f"click:{b}")
                found_q = self._wq_sidebar_find_quest(runner)
                if found_q is not None:
                    cur_q, tot_q, q_box = found_q
                    self._wq_need_num = max(1, tot_q - cur_q)
                    self._wq_phase = "exploration_loop"
                    return _act(self._wq_ensure_click_rule(runner, "C_WQ_SIDEBAR_ITEM", q_box))
                if self._wq_list_scrolls < 4 and hasattr(runner, "S_WQ_LIST_UP"):
                    self._wq_list_scrolls += 1
                    return _act("swipe:S_WQ_LIST_UP")
                self._wq_phase = "verify_panel"
                for b in ("I_EXPLORATION_TO_MAIN", "I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW"):
                    if self._rule_appears(b):
                        return _act(f"click:{b}")

            # 8) 庭院主界面（page_main）
            if page == "page_main":
                if self._wq_phase == "goto_exploration":
                    for nav in ("I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"):
                        if self._rule_appears(nav):
                            return _act(f"click:{nav}")
                else:
                    seal_order = (
                        ("I_WQ_DONE", "WQ_WQ_DONE", "I_WQ_SEAL", "WQ_WQ_SEAL")
                        if self._wq_phase == "verify_panel"
                        else ("I_WQ_SEAL", "WQ_WQ_SEAL", "I_WQ_DONE", "WQ_WQ_DONE")
                    )
                    for seal_btn in seal_order:
                        if self._rule_appears(seal_btn):
                            self._wq_seal_miss_polls = 0
                            return _act(f"click:{seal_btn}")
                    if bool(getattr(runner, "special_main", False)) and self._wq_special_main_clicks < 2 and hasattr(runner, "C_SPECIAL_MAIN"):
                        self._wq_special_main_clicks += 1
                        return _act("click:C_SPECIAL_MAIN")
                    self._wq_seal_miss_polls += 1
                    if self._wq_seal_miss_polls >= 3:
                        self._wq_lifecycle_complete = True
                        self._wq_panel_verified_complete = False
                        return _return_courtyard("wanted_seal_not_found")
                    return _wait("wq_seal_probe", sleep_s=0.5)

            # 9) 误入无关探索子页面（如侧栏滑动误触秘闻副本/英杰试炼/御魂/觉醒等）时立即退回上级页面，避免卡死或触发 60s LLM 兜底
            if page in (
                "page_secret_zones",
                "page_soul_zones",
                "page_awake_zones",
                "page_realm_raid",
                "page_area_boss",
                "page_delegation",
                "page_goryou_realm",
                "page_hero_test",
                "page_hero_mode",
                "page_six_realms",
                "page_six_gates",
                "page_bondling_fairyland",
                "page_fallen_sun",
                "page_eternity_sea",
                "page_sougenbi",
                "page_kekkai_toppa",
            ):
                for b in ("I_UI_BACK_YELLOW", "UI_UI_BACK_YELLOW", "I_UI_BACK_RED", "UI_UI_BACK_RED", "I_UI_BACK_BLUE"):
                    if self._rule_appears(b):
                        return _act(f"click:{b}")

        # 11. MemoryScrolls：绘卷仅新式神降临当周开放且入口在召唤屋（受 action_policy 禁抽卡护栏保护）；
        #     严守 0 抽卡底线，不在庭院反复超时卡死
        if self.task == "MemoryScrolls":
            if self._rule_appears("I_MS_ENTER"):
                return _act("click:I_MS_ENTER")
            return _return_courtyard("not_open")

        # 12. Dokan：对齐 OAS Dokan/script_task.py：庭院 -> 寮 -> 神社 -> 道馆地图 -> 进入活跃道馆/开战；
        #     仅在真正查验道馆地图确认未开启/已完成/次数用尽后才安全返庭院，绝不进神社看一眼就点返回
        if self.task == "Dokan":
            if self._oas_cfg_bool("dokan_config", "monday_to_thursday", default=False) and datetime.now().weekday() >= 4:
                return _return_courtyard("not_open")
            if self._rule_appears("I_RYOU_DOKAN_START_CHALLENGE") and not self._rule_appears("I_DOKAN_BOSS_WAITING"):
                return _act("click:I_RYOU_DOKAN_START_CHALLENGE")
            if self._rule_appears("I_RYOU_DOKAN_GATHERING", "I_DOKAN_BOSS_WAITING"):
                return _wait("dokan_gathering", sleep_s=1.0)
            if self._rule_appears(
                "I_RYOU_DOKAN_FINISHED",
                "I_RYOU_DOKAN_REMAIN_ATTACK_COUNT_DONE",
                "I_RYOU_DOKAN_REMAIN_ATTACK_COUNT_ZERO",
            ):
                self._clear_device_click_history()
                return _return_courtyard("already_done")
            if self._rule_appears("I_RYOU_DOKAN_FOUND_DOKAN"):
                # 道馆已开启：使用 OAS map_enter_dokan / O_DOKAN_MAP 点击地图上的活跃道馆进入道馆突破
                try:
                    o_map = getattr(runner, "O_DOKAN_MAP", None)
                    img = getattr(getattr(runner, "device", None), "image", None)
                    if o_map is not None and img is not None:
                        pos = o_map.ocr_full(img)
                        if pos and pos != (0, 0, 0, 0):
                            from module.atom.click import RuleClick
                            cx = max(20, int(pos[0] + pos[2] / 2) - 25)
                            cy = max(20, int(pos[1] - 20) - 20)
                            setattr(
                                runner,
                                "C_DOKAN_MAP_ENTER",
                                RuleClick(roi_front=(cx, cy, 50, 40), roi_back=(cx, cy, 50, 40), name="dokan_map_enter"),
                            )
                            return _act("click:C_DOKAN_MAP_ENTER")
                except Exception:
                    pass
            if self._rule_appears("I_RYOU_DOKAN_FINDING_DOKAN", "I_RYOU_DOKAN_CREATE_DOKAN"):
                self._clear_device_click_history()
                return _return_courtyard("not_open")
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_GUILD"):
                return _act("click:I_MAIN_GOTO_GUILD")
            if page == "page_guild":
                for shrine_btn in ("I_GUILD_TO_SHRIN", "I_RYOU_SHENSHE", "I_SHRINE"):
                    if self._rule_appears(shrine_btn):
                        return _act(f"click:{shrine_btn}")
            if page == "page_shirin":
                for dokan_btn in ("I_SCENE_SHENSHE", "I_RYOU_DOKAN"):
                    if self._rule_appears(dokan_btn):
                        self._dokan_shrine_miss = 0
                        return _act(f"click:{dokan_btn}")
                miss = int(getattr(self, "_dokan_shrine_miss", 0) or 0) + 1
                self._dokan_shrine_miss = miss
                if miss >= 2:
                    return _return_courtyard("not_open")

        # 13. Delegation：按用户 OAS delegation_config 确定性闭环（领奖/对话 -> 匹配已启用委派 -> 选人出发 -> 无可做项秒返庭院，避免卡在 page_delegation 触发 60s×2 教师空转）
        if self.task == "Delegation":
            if not self._any_battle_or_settlement_visible():
                if page == "page_main" and self._rule_appears("I_MAIN_GOTO_EXPLORATION"):
                    return _act("click:I_MAIN_GOTO_EXPLORATION")
                if page == "page_exploration" and self._rule_appears("I_EXPLORATION_GOTO_DELEGATION"):
                    return _act("click:I_EXPLORATION_GOTO_DELEGATION")
            dlg_boxes = (
                (420, 620, 120, 48),
                (530, 620, 120, 48),
                (640, 620, 120, 48),
                (460, 570, 120, 48),
                (580, 570, 120, 48),
                (500, 520, 140, 60),
                (640, 520, 140, 60),
                (430, 520, 140, 60),
            )
            try:
                from module.atom.click import RuleClick
                if not hasattr(runner, "DELEGATION_DIALOGUE_ADVANCE"):
                    setattr(
                        runner,
                        "DELEGATION_DIALOGUE_ADVANCE",
                        RuleClick(roi_front=(420, 620, 120, 48), roi_back=(420, 620, 120, 48), name="delegation_dialogue_advance"),
                    )
                for idx, box in enumerate(dlg_boxes):
                    cname = f"DELEGATION_DIALOGUE_ADVANCE_{idx}"
                    if not hasattr(runner, cname):
                        setattr(runner, cname, RuleClick(roi_front=box, roi_back=box, name=f"delegation_dialogue_advance_{idx}"))
            except Exception:
                pass
            if page in ("page_delegation", None):
                for dlg_btn in ("I_REWARDS_DONE", "I_REWARDS_GET", "I_REWARDS_FALSE", "I_CHAT_1", "I_CHAT_2"):
                    if self._rule_appears(dlg_btn):
                        self._dl_in_dialogue = True
                        self._dl_claimed = True
                        return _act(f"click:{dlg_btn}")
                if self._rule_appears("I_REWARDS_CHAT"):
                    self._dl_in_dialogue = True
                    self._dl_claimed = True
                    tries = int(getattr(self, "_dl_chat_clicks", 0) or 0)
                    self._dl_chat_clicks = tries + 1
                    if tries == 0:
                        return _act("click:I_REWARDS_CHAT")
                    if tries < 10:
                        return _act(f"click:DELEGATION_DIALOGUE_ADVANCE_{(tries - 1) % 8}")
                    return _return_courtyard("claimed")
                # 委派中/确认/跳过/选人出发子流程（严格对齐 OAS Delegation/script_task.py）
                if self._rule_appears("I_D_BACK"):
                    tried = getattr(self, "_dl_tried_keywords", None)
                    if tried is None:
                        tried = set()
                        self._dl_tried_keywords = tried
                    active_kw = getattr(self, "_dl_active_keyword", None)
                    if active_kw:
                        tried.add(active_kw)
                    self._dl_active_keyword = None
                    return _act("click:I_D_BACK")
                if self._rule_appears("I_D_SKIP"):
                    return _act("click:I_D_SKIP")
                if self._rule_appears("I_D_CONFIRM"):
                    return _act("click:I_D_CONFIRM")
                if self._rule_appears("I_D_START"):
                    if not self._rule_appears("I_D_SELECT_1"):
                        return _act("click:C_D_ALL")
                    if not getattr(self, "_dl_c5_clicked", False):
                        self._dl_c5_clicked = True
                        return _act("click:C_D_5")
                    tried = getattr(self, "_dl_tried_keywords", None)
                    if tried is None:
                        tried = set()
                        self._dl_tried_keywords = tried
                    active_kw = getattr(self, "_dl_active_keyword", None)
                    if active_kw:
                        tried.add(active_kw)
                    self._dl_active_keyword = None
                    self._dl_c5_clicked = False
                    self._dl_dispatched = True
                    return _act("click:I_D_START")
                # 在 NPC 对话剧情遮罩期间，左上角黄色返回箭头被隐藏（即使 page 仍判为 page_delegation 或 None）
                if not self._rule_appears("I_UI_BACK_YELLOW", "I_UI_BACK_BLUE"):
                    tries = int(getattr(self, "_dl_dlg_clicks", 0) or 0)
                    if tries < 12:
                        self._dl_dlg_clicks = tries + 1
                        self._dl_in_dialogue = True
                        return _act(f"click:DELEGATION_DIALOGUE_ADVANCE_{tries % 8}")
                elif page == "page_delegation" and self._rule_appears("I_UI_BACK_YELLOW"):
                    if getattr(self, "_dl_claimed", False) and not getattr(self, "_dl_dispatched", False):
                        # 领奖对话已结束并回到正常委派主界面
                        self._dl_in_dialogue = False
                    # 先检查是否有已完成的委派待领奖（O_D_DONE）
                    done_ocr = getattr(runner, "O_D_DONE", None)
                    ocr_appear_fn = getattr(runner, "ocr_appear", None)
                    has_done_row = False
                    if done_ocr is not None and callable(ocr_appear_fn):
                        try:
                            has_done_row = bool(ocr_appear_fn(done_ocr))
                        except Exception:
                            has_done_row = False
                    if has_done_row:
                        done_clicks = int(getattr(self, "_dl_done_row_clicks", 0) or 0)
                        if done_clicks < 3:
                            self._dl_done_row_clicks = done_clicks + 1
                            return _act("click:DELEGATION_COMPLETED_ROW")
                    # 按用户 OAS delegation_config 顺序扫描右侧列表，命中则直接点击进入委派
                    if self._rule_appears("I_REWARDS_MIN", "I_CHECK_DELEGATION"):
                        img_dl = getattr(getattr(runner, "device", None), "image", None)
                        name_ocr = getattr(runner, "O_D_NAME", None)
                        dl_cfg = getattr(getattr(getattr(runner, "config", None), "delegation", None), "delegation_config", None)
                        if img_dl is not None and name_ocr is not None and dl_cfg is not None:
                            tried = getattr(self, "_dl_tried_keywords", None)
                            if tried is None:
                                tried = set()
                                self._dl_tried_keywords = tried
                            kw_clicks = getattr(self, "_dl_kw_clicks", None)
                            if kw_clicks is None:
                                kw_clicks = {}
                                self._dl_kw_clicks = kw_clicks
                            cfg_pairs = (
                                ("miyoshino_painting", "画"),
                                ("bird_feather", "鸟羽"),
                                ("find_earring", "寻找耳环"),
                                ("cat_boss", "猫老大"),
                                ("miyoshino", "接送"),
                                ("strange_trace", "痕迹"),
                            )
                            for attr_name, kw in cfg_pairs:
                                if not bool(getattr(dl_cfg, attr_name, False)):
                                    continue
                                if kw in tried or int(kw_clicks.get(kw, 0)) >= 2:
                                    continue
                                try:
                                    name_ocr.keyword = kw
                                    box = name_ocr.ocr_full(img_dl)
                                except Exception:
                                    box = (0, 0, 0, 0)
                                if box and len(box) == 4 and float(box[2]) > 0 and float(box[3]) > 0:
                                    rx, ry, rw, rh = int(box[0]), int(box[1]), max(16, int(box[2])), max(16, int(box[3]))
                                    try:
                                        from module.atom.click import RuleClick
                                        setattr(
                                            runner,
                                            "DELEGATION_TARGET_ROW",
                                            RuleClick(roi_front=(rx, ry, rw, rh), roi_back=(rx, ry, rw, rh), name="DELEGATION_TARGET_ROW"),
                                        )
                                        self._dl_active_keyword = kw
                                        self._dl_c5_clicked = False
                                        kw_clicks[kw] = int(kw_clicks.get(kw, 0)) + 1
                                        return _act("click:DELEGATION_TARGET_ROW")
                                    except Exception:
                                        pass
                        # 无已完成委派、且右侧列表无任何用户已启用目标委派 -> 立即返庭院结束，避免触发教师长耗时空等
                        if getattr(self, "_dl_dispatched", False):
                            return _return_courtyard("dispatched")
                        if getattr(self, "_dl_claimed", False) or getattr(self, "_dl_in_dialogue", False):
                            return _return_courtyard("claimed")
                        return _return_courtyard("nothing_to_do")

        # 14. DraftDuel（协同对弈）：对齐 OAS DraftDuel/script_task.py：
        #     1) 先校验开放时间窗（周一~周五 10:00-23:00，周六~周日 8:00-23:00）；
        #     2) 大厅左上「未开启」(I_DRAFT_NOT_OPEN) 是"当前无进行中梯次、待点「战」开新局"的正常初始状态，
        #        绝不可将其误判为活动未开放而转身退出！仅在已打完/选过人回到未开启（梯次结束/队友解散）时才返庭院；
        #     3) 点击「战」(I_LOBBY_BATTLE) 后处理门票确认/匹配等待、选式神（OAS 精确 C_SELECT + choose_pick）、
        #        自动上阵/确定上阵及队友离开/结算继续。
        if self.task == "DraftDuel":
            if not self._is_draft_duel_open_window():
                return _return_courtyard("not_open")
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TOWN"):
                return _act("click:I_MAIN_GOTO_TOWN")
            if page == "page_town" and self._rule_appears("I_TOWN_GOTO_DRAFT_DUEL"):
                return _act("click:I_TOWN_GOTO_DRAFT_DUEL")
            # 确认开局/门票弹窗（点击「战」后可能弹出，严禁误点退出游戏框）
            if (
                getattr(self, "_dd_start_clicked", False)
                and page != "page_main"
                and not self._rule_appears("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW")
            ):
                for cfm_btn in ("I_UI_CONFIRM_YES", "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL"):
                    if self._rule_appears(cfm_btn):
                        self._dd_start_clicked_at = time.monotonic()
                        return _act(f"click:{cfm_btn}")
            if self._rule_appears("I_CANCEL_WAITING"):
                started_at = float(getattr(self, "_dd_start_clicked_at", 0.0) or 0.0)
                if started_at and (time.monotonic() - started_at) > 120.0:
                    return _return_courtyard("matchmaking_timeout")
                return _wait("draft_duel_matchmaking", sleep_s=1.0)
            if page == "page_draft_duel":
                self._dd_visited_lobby = True
                # 先关掉残留的「是否向协同对弈的队友发送好友邀请？」弹窗，防止挡住大厅按钮与左上角返回
                try:
                    img_dl = getattr(getattr(runner, "device", None), "image", None)
                    if img_dl is not None and getattr(img_dl, "ndim", 0) == 3:
                        from module.atom.click import RuleClick
                        from module.atom.ocr import RuleOcr
                        fc_ocr = getattr(runner, "O_FRIEND_CANCEL", None) or getattr(self, "_dd_friend_cancel_ocr", None)
                        if fc_ocr is None:
                            fc_ocr = RuleOcr(roi=(435, 434, 165, 65), area=(435, 434, 165, 65), mode="Single", method="Default", keyword="", name="dd_friend_cancel")
                            self._dd_friend_cancel_ocr = fc_ocr
                        fa_ocr = getattr(self, "_dd_friend_add_ocr", None)
                        if fa_ocr is None:
                            fa_ocr = RuleOcr(roi=(665, 434, 180, 65), area=(665, 434, 180, 65), mode="Single", method="Default", keyword="", name="dd_friend_add")
                            self._dd_friend_add_ocr = fa_ocr
                        if "取消" in str(fc_ocr.ocr(img_dl) or "") and "好友" in str(fa_ocr.ocr(img_dl) or ""):
                            if not hasattr(runner, "C_FRIEND_CANCEL"):
                                setattr(
                                    runner,
                                    "C_FRIEND_CANCEL",
                                    RuleClick(roi_front=(479, 443, 95, 49), roi_back=(479, 443, 95, 49), name="friend_cancel"),
                                )
                            return _act("click:C_FRIEND_CANCEL")
                except Exception:
                    pass
                # 协同对弈为整轮梯次制（最高 6 番胜 / 3 败判负，以整轮结算回到未开启或 6 番胜为准，绝不打完第一把就退！）
                entered_series = bool(
                    getattr(self, "_dd_entered_draft", False)
                    or getattr(self, "_dd_combat_entered", False)
                )
                if entered_series and self._rule_appears("I_DRAFT_NOT_OPEN"):
                    return _return_courtyard("series_ended")
                lobby_role = None
                if hasattr(runner, "_post_draft_lobby_role") and callable(runner._post_draft_lobby_role):
                    try:
                        lobby_role = runner._post_draft_lobby_role()
                    except Exception:
                        lobby_role = None
                if lobby_role == "finished":
                    t_seen = int(getattr(self, "_dd_terminal_seen", 0) or 0) + 1
                    self._dd_terminal_seen = t_seen
                    if t_seen >= 2:
                        return _return_courtyard("series_6wins")
                    return _wait("draft_duel_series_confirm", sleep_s=0.6)
                if lobby_role == "unopened" and entered_series:
                    return _return_courtyard("series_ended")
                self._dd_terminal_seen = 0
                if self._rule_appears("I_LOBBY_BATTLE"):
                    tries = int(getattr(self, "_dd_lobby_clicks", 0) or 0)
                    inert = int(getattr(self, "_dd_inert_clicks", 0) or 0)
                    if tries > 0 and last_changed is False:
                        inert += 1
                        self._dd_inert_clicks = inert
                    elif last_changed is True:
                        inert = 0
                        self._dd_inert_clicks = 0
                    if tries >= 4 or inert >= 3:
                        return _return_courtyard("not_open")
                    self._dd_lobby_clicks = tries + 1
                    self._dd_start_clicked = True
                    self._dd_start_clicked_at = time.monotonic()
                    self._dd_auto_deploy_clicked = False
                    if self._rule_appears("I_DRAFT_NOT_OPEN"):
                        self._dd_picked_team = []
                        self._dd_pending_pick = None
                        self._dd_last_round_num = None
                        self._dd_last_offers = None
                    return _act("click:I_LOBBY_BATTLE")
                # 战间回到选后大厅且已进入本轮（队员等队长点「战」）：优先等待队长，绝不拿首局残留 _dd_start_clicked 误报 matchmaking_timeout
                if self._rule_appears("I_POST_DRAFT_ROSTER") and not self._rule_appears("I_CANCEL_WAITING"):
                    if entered_series:
                        self._dd_start_clicked = False
                        self._dd_start_clicked_at = 0.0
                    wait_cap = float(getattr(self, "_dd_captain_wait_start", 0.0) or 0.0)
                    if not wait_cap:
                        self._dd_captain_wait_start = time.monotonic()
                        wait_cap = self._dd_captain_wait_start
                    if (time.monotonic() - wait_cap) < 150.0:
                        return _wait("draft_duel_waiting_captain", sleep_s=1.0)
                    return _return_courtyard("waiting_timeout")
                # 点完「战」后按钮隐藏（正在匹配中）
                if getattr(self, "_dd_start_clicked", False):
                    if (time.monotonic() - float(getattr(self, "_dd_start_clicked_at", 0.0) or 0.0)) < 120.0:
                        return _wait("draft_duel_matchmaking", sleep_s=1.0)
                    return _return_courtyard("matchmaking_timeout")
            if page is None and not self._any_battle_or_settlement_visible():
                try:
                    img = getattr(getattr(runner, "device", None), "image", None)
                    if img is not None and getattr(img, "ndim", 0) == 3:
                        from module.atom.click import RuleClick
                        from module.atom.ocr import RuleOcr
                        # 1) 选式神阶段（15 选 5）：对齐 OAS DraftDuelAssets.O_ROUND + C_SELECT + strategy.choose_pick
                        round_num = None
                        if hasattr(runner, "_round_number") and callable(runner._round_number):
                            try:
                                round_num = runner._round_number()
                            except Exception:
                                round_num = None
                        pick_hit = round_num is not None
                        if not pick_hit:
                            pick_ocr = getattr(self, "_dd_pick_ocr", None)
                            if pick_ocr is None:
                                pick_ocr = RuleOcr(roi=(450, 120, 380, 55), area=(450, 120, 380, 55), mode="Single", method="Default", keyword="选择", name="dd_pick_header")
                                self._dd_pick_ocr = pick_ocr
                            hdr_txt = str(pick_ocr.ocr(img) or "")
                            pick_hit = (
                                ("请选择" in hdr_txt or "名式神" in hdr_txt)
                                and not any(w in hdr_txt for w in ("对方", "敌方", "队友", "等待"))
                            )
                        if pick_hit:
                            self._dd_entered_draft = True
                            self._dd_start_clicked = False
                            self._dd_start_clicked_at = 0.0
                            self._dd_captain_wait_start = 0.0
                            self._dd_last_draft_ts = time.monotonic()
                            self._dd_lobby_clicks = 0
                            self._dd_auto_deploy_clicked = False
                            picked_team = getattr(self, "_dd_picked_team", None)
                            if not isinstance(picked_team, list):
                                picked_team = []
                            prev_round = getattr(self, "_dd_last_round_num", None)
                            pending_pick = getattr(self, "_dd_pending_pick", None)
                            # 新一局第 1 轮清空旧队；仅在轮次真正推进或画面变化时才把上一轮待定人选写入已选队，
                            # 避免点击落空(changed=False)或满 5 人导致 choose_pick 抛 ValueError 退化为盲点 rot%3。
                            if round_num == 1 and (prev_round is None or prev_round > 1):
                                picked_team = []
                                pending_pick = None
                            elif pending_pick is not None:
                                pend_round, pend_name = pending_pick
                                advanced = (
                                    (round_num is not None and pend_round is not None and round_num > pend_round)
                                    or (round_num is None and last_changed is True)
                                )
                                if advanced and pend_name and pend_name not in picked_team:
                                    picked_team.append(pend_name)
                                    picked_team = picked_team[-4:]
                                    pending_pick = None
                            self._dd_picked_team = picked_team
                            self._dd_pending_pick = pending_pick
                            self._dd_last_round_num = round_num

                            pick_idx = None
                            chosen_name = None
                            chosen_score = None
                            chosen_reasons = []
                            raw_names = []
                            norm_names = []
                            try:
                                o_names = getattr(runner, "O_NAMES", None)
                                if o_names and len(o_names) == 3:
                                    import importlib
                                    import tasks.DraftDuel.strategy as dd_strat
                                    strat_file = getattr(dd_strat, "__file__", None)
                                    if strat_file and os.path.isfile(strat_file):
                                        mtime = os.path.getmtime(strat_file)
                                        if mtime != getattr(dd_strat, "_STRATEGY_MTIME", 0):
                                            dd_strat._STRATEGY_MTIME = mtime
                                            dd_strat = importlib.reload(dd_strat)
                                    choose_pick = dd_strat.choose_pick
                                    normalize_name = dd_strat.normalize_name
                                    cur_img = img
                                    for attempt in range(2):
                                        raw_names = [str(r.ocr(cur_img) or "") for r in o_names]
                                        norm_names = [normalize_name(v) for v in raw_names]
                                        valid_names = [n for n in norm_names if n]
                                        if len(valid_names) >= 2:
                                            break
                                        if attempt == 0 and hasattr(runner, "screenshot"):
                                            time.sleep(0.25)
                                            try:
                                                runner.screenshot()
                                                nxt = getattr(getattr(runner, "device", None), "image", None)
                                                if nxt is not None and getattr(nxt, "ndim", 0) == 3:
                                                    cur_img = nxt
                                            except Exception:
                                                pass
                                    valid_names = [n for n in norm_names if n]
                                    if len(valid_names) >= 1:
                                        # 始终确保传给 choose_pick 的已选队列长度 < 5 且与当前候选不完全重合
                                        safe_team = [n for n in picked_team if n][:4]
                                        if not any(n not in safe_team for n in valid_names):
                                            safe_team = []
                                        decision = choose_pick(valid_names, safe_team, team_size=5)
                                        if decision.name in norm_names:
                                            pick_idx = norm_names.index(decision.name)
                                            chosen_name = decision.name
                                            chosen_score = round(float(decision.score), 2)
                                            chosen_reasons = list(decision.reasons)
                                            self._dd_pending_pick = (round_num, decision.name)
                            except Exception as exc:
                                pick_idx = None
                                chosen_reasons = [f"strategy_err:{type(exc).__name__}"]
                            used_fallback = pick_idx is None
                            if pick_idx is None:
                                rot = int(getattr(self, "_dd_pick_rot", 0) or 0)
                                self._dd_pick_rot = rot + 1
                                pick_idx = rot % 3
                            self._emit(
                                type="draft_pick",
                                task=self.task,
                                round=round_num,
                                raw_offers=raw_names,
                                offers=norm_names,
                                chosen=chosen_name,
                                pick_idx=pick_idx,
                                score=chosen_score,
                                reasons=chosen_reasons,
                                team=list(picked_team),
                                fallback=used_fallback,
                            )
                            # 使用 OAS 实测 1280x720 C_SELECT 按钮中心区（收敛下缘，避免点到 y=685..700 落空）
                            pick_boxes = ((365, 638, 65, 44), (735, 638, 65, 44), (1105, 638, 65, 44))
                            cname = f"C_DRAFT_PICK_{pick_idx}"
                            if not hasattr(runner, cname):
                                box = pick_boxes[pick_idx]
                                setattr(runner, cname, RuleClick(roi_front=box, roi_back=box, name=cname.lower()))
                            return _act(f"click:{cname}")
                        # 2) 上阵确认阶段：分别检测「自动上阵」(x=915..1055) 与「确定」鼓(x=1060..1270)，
                        #    避免单框 Single OCR 跨两按钮时只读到「自动上阵」漏掉「确定」而白等 50s 倒计时。
                        deploy_ready = False
                        if hasattr(runner, "_battle_ready") and callable(runner._battle_ready):
                            try:
                                deploy_ready = bool(runner._battle_ready())
                            except Exception:
                                deploy_ready = False
                        auto_ocr = getattr(self, "_dd_auto_deploy_ocr", None)
                        if auto_ocr is None:
                            auto_ocr = RuleOcr(roi=(915, 580, 140, 115), area=(915, 580, 140, 115), mode="Single", method="Default", keyword="自动", name="dd_auto_deploy_btn")
                            self._dd_auto_deploy_ocr = auto_ocr
                        confirm_ocr = getattr(runner, "O_BATTLE_CONFIRM", None) or getattr(self, "_dd_confirm_deploy_ocr", None)
                        if confirm_ocr is None:
                            confirm_ocr = RuleOcr(roi=(1060, 540, 210, 110), area=(1060, 540, 210, 110), mode="Single", method="Default", keyword="确定", name="dd_confirm_deploy_btn")
                            self._dd_confirm_deploy_ocr = confirm_ocr
                        atxt = str(auto_ocr.ocr(img) or "")
                        ctxt = str(confirm_ocr.ocr(img) or "")
                        confirm_text_hit = ("确定" in ctxt) or ("確定" in ctxt)
                        auto_text_hit = ("自动" in atxt) or ("上阵" in atxt)
                        if deploy_ready or auto_text_hit or confirm_text_hit:
                            self._dd_entered_draft = True
                            self._dd_start_clicked = False
                            self._dd_start_clicked_at = 0.0
                            self._dd_captain_wait_start = 0.0
                            self._dd_last_draft_ts = time.monotonic()
                            if not getattr(self, "_dd_auto_deploy_clicked", False) and auto_text_hit:
                                self._dd_auto_deploy_clicked = True
                                if hasattr(runner, "_click_auto_form") and callable(runner._click_auto_form):
                                    try:
                                        if runner._click_auto_form() and hasattr(runner, "C_AUTO_FORM"):
                                            return _act("click:C_AUTO_FORM")
                                    except Exception:
                                        pass
                                if not hasattr(runner, "C_DRAFT_AUTO_DEPLOY"):
                                    setattr(runner, "C_DRAFT_AUTO_DEPLOY", RuleClick(roi_front=(935, 605, 65, 55), roi_back=(935, 605, 65, 55), name="draft_auto_deploy"))
                                return _act("click:C_DRAFT_AUTO_DEPLOY")
                            if deploy_ready and hasattr(runner, "C_BATTLE_CONFIRM"):
                                return _act("click:C_BATTLE_CONFIRM")
                            if not deploy_ready and not confirm_text_hit:
                                return _wait("draft_duel_deploy_wait", sleep_s=0.8)
                            if not hasattr(runner, "C_DRAFT_DEPLOY_CONFIRM"):
                                # 鼓形「确定」按钮文字偏右，向鼓心偏左收敛（对齐 OAS _battle_ready 的 cx-35）
                                setattr(runner, "C_DRAFT_DEPLOY_CONFIRM", RuleClick(roi_front=(1105, 575, 70, 70), roi_back=(1105, 575, 70, 70), name="draft_deploy_confirm"))
                            return _act("click:C_DRAFT_DEPLOY_CONFIRM")
                        # 3) 队友离开提示框
                        leave_ocr = getattr(self, "_dd_leave_ocr", None)
                        if leave_ocr is None:
                            leave_ocr = RuleOcr(roi=(380, 260, 520, 160), area=(380, 260, 520, 160), mode="Single", method="Default", keyword="队友", name="dd_teammate_leave")
                            self._dd_leave_ocr = leave_ocr
                        if "队友" in str(leave_ocr.ocr(img) or ""):
                            self._dd_last_draft_ts = time.monotonic()
                            if hasattr(runner, "C_TEAMMATE_LEAVE_CONFIRM"):
                                return _act("click:C_TEAMMATE_LEAVE_CONFIRM")
                            if not hasattr(runner, "C_DRAFT_LEAVE_OK"):
                                setattr(runner, "C_DRAFT_LEAVE_OK", RuleClick(roi_front=(705, 398, 70, 45), roi_back=(705, 398, 70, 45), name="draft_leave_ok"))
                            return _act("click:C_DRAFT_LEAVE_OK")
                        # 4) 协同对弈单局/整轮结算横幅（「点击屏幕继续」/「拔得头筹」MVP 分享 /「X番胜」终结算）
                        cont_ocr = getattr(self, "_dd_cont_ocr", None)
                        if cont_ocr is None:
                            cont_ocr = RuleOcr(roi=(492, 657, 290, 55), area=(492, 657, 290, 55), mode="Single", method="Default", keyword="继续", name="dd_result_continue")
                            self._dd_cont_ocr = cont_ocr
                        if "继续" in str(cont_ocr.ocr(img) or ""):
                            self._generic_battle_saw_settlement = True
                            self._dd_last_draft_ts = time.monotonic()
                            if not hasattr(runner, "C_DRAFT_RESULT_CONTINUE"):
                                setattr(runner, "C_DRAFT_RESULT_CONTINUE", RuleClick(roi_front=(492, 657, 290, 55), roi_back=(492, 657, 290, 55), name="draft_result_continue"))
                            return _act("click:C_DRAFT_RESULT_CONTINUE")
                        if getattr(self, "_dd_combat_entered", False):
                            banner_ocr = getattr(runner, "O_FINAL_BANNER", None) or getattr(self, "_dd_banner_ocr", None)
                            if banner_ocr is None:
                                banner_ocr = RuleOcr(roi=(420, 205, 450, 235), area=(420, 205, 450, 235), mode="Single", method="Default", keyword="", name="dd_final_banner")
                                self._dd_banner_ocr = banner_ocr
                            btxt = str(banner_ocr.ocr(img) or "")
                            if (
                                self._rule_appears("I_D_WIN_SHARE")
                                or "拔得头筹" in btxt
                                or "番胜" in btxt
                                or ("分享" in btxt and "协同" not in btxt)
                            ):
                                self._generic_battle_saw_settlement = True
                                self._dd_last_draft_ts = time.monotonic()
                                if hasattr(runner, "C_SETTLEMENT_DISMISS"):
                                    return _act("click:C_SETTLEMENT_DISMISS")
                                if not hasattr(runner, "C_DRAFT_SETTLE_DISMISS"):
                                    setattr(runner, "C_DRAFT_SETTLE_DISMISS", RuleClick(roi_front=(620, 670, 45, 35), roi_back=(620, 670, 45, 35), name="draft_settle_dismiss"))
                                return _act("click:C_DRAFT_SETTLE_DISMISS")
                except Exception:
                    pass
                # 匹配中 / 对手选人回合 / 连胜战间动画过场：耐心等待，绝不交回大模型乱点或误判 abstain
                if (
                    getattr(self, "_dd_start_clicked", False)
                    or getattr(self, "_dd_entered_draft", False)
                    or getattr(self, "_dd_combat_entered", False)
                ):
                    last_active = max(
                        float(getattr(self, "_dd_start_clicked_at", 0.0) or 0.0),
                        float(getattr(self, "_dd_last_draft_ts", 0.0) or 0.0),
                    )
                    if last_active and (time.monotonic() - last_active) < 180.0:
                        return _wait("draft_duel_turn_wait", sleep_s=0.8)

        # 15. Hunt（狩猎战）：对齐 OAS Hunt/script_task.py 时间窗与弹窗闭环：
        #     修复 I_KIRIN_CHALLAGE 拼写，支持麒麟助战确认弹窗与阴界开战确认弹窗，杜绝误点取消后伪报 not_open
        if self.task == "Hunt":
            if not self._is_hunt_open_window():
                return _return_courtyard("not_open")
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TOWN"):
                return _act("click:I_MAIN_GOTO_TOWN")
            if page == "page_town":
                tries = int(getattr(self, "_hunt_town_clicks", 0) or 0)
                if tries >= 2:
                    return _return_courtyard("not_open")
                if self._rule_appears("I_TOWN_GOTO_HUNT"):
                    self._hunt_town_clicks = tries + 1
                    return _act("click:I_TOWN_GOTO_HUNT")
            if page == "page_battle_team" and self._rule_appears("I_FIRE"):
                self._hunt_empty_polls = 0
                return _act("click:I_FIRE")
            if page in ("page_hunt_kirin", "page_hunt", None):
                if self._rule_appears("I_KIRIN_END"):
                    return _return_courtyard("kirin_already_defeated")
                if self._rule_appears("I_NW_DONE"):
                    return _return_courtyard("already_done")
                # 麒麟助战/首领确认弹窗（必须优先于背景按钮与空轮询计数，否则会被返庭院当成退出弹窗点取消）
                try:
                    from tasks.Hunt.kirin_assist import kirin_assist_visible
                    if kirin_assist_visible(runner):
                        self._hunt_empty_polls = 0
                        if not hasattr(runner, "C_KIRIN_ASSIST_CONFIRM"):
                            from module.atom.click import RuleClick
                            setattr(
                                runner,
                                "C_KIRIN_ASSIST_CONFIRM",
                                RuleClick(roi_front=(669, 415, 167, 48), roi_back=(669, 415, 167, 48), name="kirin_assist_confirm"),
                            )
                        return _act("click:C_KIRIN_ASSIST_CONFIRM")
                except Exception:
                    pass
                # 阴界之门开战确认弹窗与详情页挑战按钮（点 I_NW 弹层后 page 常为 None，必须直点避免 43s LLM 兜底，回归：4fac920e）
                if self._rule_appears("I_NW_START_Q") and self._rule_appears("I_NW_START_CONFIRM"):
                    self._hunt_empty_polls = 0
                    if hasattr(runner, "C_NW_START_CONFIRM"):
                        return _act("click:C_NW_START_CONFIRM")
                    return _act("click:I_NW_START_CONFIRM")
                if page is None:
                    for nw_btn in ("I_NW_CHALLAGE", "I_NW_CONFIRM"):
                        if self._rule_appears(nw_btn):
                            self._hunt_empty_polls = 0
                            return _act(f"click:{nw_btn}")
                if page in ("page_hunt_kirin", "page_hunt") or getattr(self, "_hunt_challenge_clicked", False):
                    if self._rule_appears("I_UI_CONFIRM") and not self._rule_appears("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW"):
                        self._hunt_empty_polls = 0
                        return _act("click:I_UI_CONFIRM")
                if page in ("page_hunt_kirin", "page_hunt"):
                    for h_btn in (
                        "I_KIRIN_CHALLAGE",
                        "I_KIRIN_CHALLENGE",
                        "I_NW_CHALLAGE",
                        "I_NW_CONFIRM",
                        "I_FIRE",
                        "I_NW",
                        "I_FIRE_KIRIN",
                        "I_WIND_KIRIN",
                        "I_WATER_KIRIN",
                        "I_LIGHTNING_KIRIN",
                    ):
                        if self._rule_appears(h_btn):
                            self._hunt_empty_polls = 0
                            if h_btn in ("I_KIRIN_CHALLAGE", "I_KIRIN_CHALLENGE"):
                                inert = int(getattr(self, "_hunt_kirin_inert", 0) or 0)
                                if getattr(self, "_hunt_challenge_clicked", False) and last_changed is False:
                                    inert += 1
                                    self._hunt_kirin_inert = inert
                                else:
                                    self._hunt_kirin_inert = 0
                                if inert >= 4:
                                    return _return_courtyard("not_open")
                                self._hunt_challenge_clicked = True
                            return _act(f"click:{h_btn}")
                    empties = int(getattr(self, "_hunt_empty_polls", 0) or 0) + 1
                    self._hunt_empty_polls = empties
                    if empties >= 3:
                        return _return_courtyard("not_open")

        # 16. TalismanPass（花合战）：已在任务页/奖励页有「全部领取」(I_TP_GET_ALL) 时优先领取，
        #     避免小模型反复点击已选中页签上的 I_RED_POINT_TASK 导致原地连点触发 circuit_breaker
        if self.task == "TalismanPass":
            for tp_modal in (
                "I_OVERFLOW_CONFIRME",
                "I_TP_LEVEL_2",
                "I_TP_LEVEL_1",
                "I_TP_LEVEL_3",
                "I_TP_SOUL_3",
                "I_TP_SOUL_2",
                "I_TP_SOUL_1",
                "I_UI_REWARD",
                "I_REWARD",
            ):
                if self._rule_appears(tp_modal):
                    self._tp_claimed = True
                    self._clear_device_click_history()
                    return _act(f"click:{tp_modal}")
            if page == "page_daily":
                if self._rule_appears("I_TP_GET_ALL"):
                    tries = int(getattr(self, "_tp_get_all_clicks", 0) or 0)
                    if tries < 6:
                        self._tp_get_all_clicks = tries + 1
                        self._tp_claimed = True
                        self._clear_device_click_history()
                        return _act("click:I_TP_GET_ALL")
                if self._rule_appears("I_RED_POINT_LEVEL"):
                    tries = int(getattr(self, "_tp_level_tab_clicks", 0) or 0)
                    if tries < 3:
                        self._tp_level_tab_clicks = tries + 1
                        return _act("click:I_RED_POINT_LEVEL")
                in_task_tab = self._rule_appears("I_TP_GOTO", "I_TP_EXP")
                if (not in_task_tab) and self._rule_appears("I_RED_POINT_TASK"):
                    tries = int(getattr(self, "_tp_task_tab_clicks", 0) or 0)
                    if tries < 2:
                        self._tp_task_tab_clicks = tries + 1
                        return _act("click:I_RED_POINT_TASK")
                if in_task_tab:
                    for sub_tab in ("I_RED_POINT_WEEK", "I_RED_POINT_MONTH", "I_RED_POINT_DAY"):
                        if self._rule_appears(sub_tab):
                            sub_seen = getattr(self, "_tp_subtab_clicks", None)
                            if not isinstance(sub_seen, dict):
                                sub_seen = {}
                                self._tp_subtab_clicks = sub_seen
                            if sub_seen.get(sub_tab, 0) < 1:
                                sub_seen[sub_tab] = 1
                                return _act(f"click:{sub_tab}")
                return _return_courtyard("claimed" if getattr(self, "_tp_claimed", False) else "already_done")

        # 17. Pets（小猫咪）：对齐 OAS Pets/script_task.py::_feed —— 进小屋点快速喂养，
        #     弹窗内 OCR 校验消耗（ap==0 且 gold==0 表示今日已喂满）后先关弹窗再返庭院，杜绝开关弹窗死循环
        if self.task == "Pets":
            if self._rule_appears("I_PET_SKIP"):
                self._pets_checked_done = True
                self._clear_device_click_history()
                return _act("click:I_PET_SKIP")
            if page == "page_main":
                if getattr(self, "_pets_checked_done", False) or int(getattr(self, "_pets_feed_clicks", 0) or 0) > 0:
                    return _return_courtyard("fed" if int(getattr(self, "_pets_feed_clicks", 0) or 0) > 0 else "already_fed")
                if self._rule_appears("I_PET_HOUSE"):
                    self._clear_device_click_history()
                    return _act("click:I_PET_HOUSE")
                if self.live is not None and hasattr(self.live, "_pets_bind_house_template"):
                    try:
                        if self.live._pets_bind_house_template():
                            if hasattr(runner, "C_PET_HOUSE_DOOR"):
                                self._clear_device_click_history()
                                return _act("click:C_PET_HOUSE_DOOR")
                            if self._rule_appears("I_PET_HOUSE"):
                                self._clear_device_click_history()
                                return _act("click:I_PET_HOUSE")
                    except Exception:
                        pass
            if page == "page_pet":
                if self._rule_appears("I_PET_FEED"):
                    ap_val = None
                    gold_val = None
                    img = getattr(getattr(runner, "device", None), "image", None)
                    if img is not None:
                        for attr_name in ("O_PET_FEED_AP", "O_PET_PLAY_GOLD"):
                            ocr_rule = getattr(runner, attr_name, None)
                            if ocr_rule is None:
                                continue
                            try:
                                raw_n = ocr_rule.ocr(img)
                                parsed = int(raw_n) if isinstance(raw_n, (int, float)) else int(re.sub(r"\D+", "", str(raw_n or "")) or -1)
                                if parsed >= 0:
                                    if attr_name == "O_PET_FEED_AP":
                                        ap_val = parsed
                                    else:
                                        gold_val = parsed
                            except Exception:
                                pass
                    feed_clicks = int(getattr(self, "_pets_feed_clicks", 0) or 0)
                    already_full = (
                        (ap_val == 0 and (gold_val in (0, None)))
                        or (ap_val is None and gold_val == 0)
                    )
                    if already_full or feed_clicks >= 2:
                        self._pets_checked_done = True
                        if self._rule_appears("I_UI_BACK_CIRCLE"):
                            self._clear_device_click_history()
                            return _act("click:I_UI_BACK_CIRCLE")
                        return _return_courtyard("fed" if feed_clicks > 0 else "already_fed")
                    self._pets_feed_clicks = feed_clicks + 1
                    self._clear_device_click_history()
                    return _act("click:I_PET_FEED")
                if getattr(self, "_pets_checked_done", False) or int(getattr(self, "_pets_feed_clicks", 0) or 0) > 0:
                    return _return_courtyard("fed" if int(getattr(self, "_pets_feed_clicks", 0) or 0) > 0 else "already_fed")
                feast_clicks = int(getattr(self, "_pets_feast_clicks", 0) or 0)
                if feast_clicks < 2 and self._rule_appears("I_PET_FEAST"):
                    self._pets_feast_clicks = feast_clicks + 1
                    self._clear_device_click_history()
                    return _act("click:I_PET_FEAST")
                # 对齐 OAS default_pages.py:page_pet enter_success_hook：进宠物小屋时底部菜单默认收起，
                # 必须先点爪印 I_PET_CLAW 展开「快速喂养」(I_PET_FEAST)，绝不能刚进屋看一眼没见到 I_PET_FEAST 就误报 already_fed！
                claw_clicks = int(getattr(self, "_pets_claw_clicks", 0) or 0)
                if claw_clicks < 2 and self._rule_appears("I_PET_CLAW"):
                    self._pets_claw_clicks = claw_clicks + 1
                    self._clear_device_click_history()
                    return _act("click:I_PET_CLAW")
                return _return_courtyard("already_fed")

        # 17b. SoulsTidy（御魂整理）：对齐 OAS SoulsTidy/script_task.py 完整两阶段闭环：
        #      1) 依据 simple_tidy.enable_greed 执行贪吃鬼进食（I_ST_GREED -> I_ST_GREED_HABIT -> I_ST_FEED_NOW -> 精确进食确认）；
        #      2) 务必先关闭进食小屋/进食习惯弹窗（绝不透过弹窗误点奉纳）；
        #      3) 依据 simple_tidy.enable_maneki 执行弃置御魂奉纳（I_ST_BONGNA -> 已弃置 -> 等级/星级排序 -> 长按 L_ONE -> 金币校验 -> I_ST_DONATE -> 收奖循环）。
        if self.task == "SoulsTidy":
            enable_greed = self._oas_cfg_bool("simple_tidy", "enable_greed", default=True) is not False
            enable_maneki = self._oas_cfg_bool("simple_tidy", "enable_maneki", default=True) is not False

            def _st_finish() -> Optional[tuple[str, float, str]]:
                self._st_lifecycle_complete = True
                if not enable_greed and not enable_maneki:
                    reason = "disabled"
                elif self._st_greed_fed or self._st_donated_count > 0:
                    reason = "tidied"
                else:
                    reason = "already_tidy"
                return _return_courtyard(reason)

            # 0) 两个开关全关直接回庭院
            if not enable_greed and not enable_maneki:
                return _st_finish()

            # 1) 御魂数量超过上限提示弹窗
            if self._rule_appears("I_ST_SOUL_OVERFLOW") or self._souls_ocr_match(runner, "O_ST_OVERFLOW"):
                ov_rule = getattr(runner, "O_ST_OVERFLOW", None)
                ov_roi = getattr(ov_rule, "roi", None) or (686, 397, 109, 48)
                ov_box = (int(ov_roi[0]), int(ov_roi[1]), int(ov_roi[2]), int(ov_roi[3]))
                return _act(self._souls_ensure_click_rule(runner, "C_ST_OVERFLOW_OK", ov_box))

            # 2) 若已完成所有启用阶段，先确保关闭残留进食弹窗再安全返庭院
            greed_pending = enable_greed and not self._st_greed_done
            maneki_pending = enable_maneki and not self._st_bongna_done

            # 3) 庭院 -> 式神录
            if page == "page_main":
                if not greed_pending and not maneki_pending:
                    return _st_finish()
                for nav_btn in ("I_MAIN_GOTO_SHIKIGAMI_RECORDS", "PAGE_MAIN_GOTO_SHIKIGAMI_RECORDS"):
                    if self._rule_appears(nav_btn):
                        self._st_entering_records_at = time.monotonic()
                        self._st_records_load_waits = 0
                        return _act(f"click:{nav_btn}")
                return None

            # 4) 检测当前是否已经进入御魂界面 / 进食弹窗 / 奉纳界面
            feed_modal = self._souls_feed_modal_state(runner)
            on_donation = self._rule_appears("I_ST_CAT") or (
                self._st_in_bongna and (
                    self._st_donate_clicked
                    or self._rule_appears(
                        "I_ST_ABANDONED_SELECTED",
                        "I_ST_DONATE",
                        "I_ST_GOD_PRESENT",
                        "I_ST_LUCK",
                        "I_ST_SMALL_LUCK",
                        "I_UI_REWARD",
                        "I_UI_REWARD_NEW",
                        "I_UI_CONFIRM",
                        "I_UI_CONFIRM_SAMLL",
                        "I_UI_BACK_RED",
                    )
                )
            )
            in_greed_ui = (
                feed_modal != "none"
                or self._rule_appears("I_ST_GREED_HABIT", "I_ST_FEED_NOW", "I_ST_GREED_CLOSE", "I_ST_UNSELECTED")
            )
            on_souls_main = self._rule_appears("I_ST_GREED", "I_ST_TIDY") or (
                self._souls_bongna_entry_action(runner) is not None
            )

            # 5) 若尚未进入御魂/进食/奉纳界面：处理式神录跳转或从无关界面先退回庭院
            if not on_donation and not in_greed_ui and not on_souls_main:
                if self._rule_appears("I_ST_REPLACE"):
                    self._st_entering_records_at = 0.0
                    return _act("click:I_ST_REPLACE")
                if self._rule_appears("I_ST_SOULS"):
                    self._st_entering_records_at = 0.0
                    return _act("click:I_ST_SOULS")
                if self._rule_appears("I_ST_SOULS_CLOSE"):
                    self._st_entering_records_at = 0.0
                    return _act("click:I_ST_SOULS_CLOSE")
                if page == "page_shikigami_records" or self._rule_appears("I_CHECK_RECORDS"):
                    self._st_entering_records_at = 0.0
                    self._st_records_load_waits = 0
                    return _act(self._souls_ensure_click_rule(runner, "C_ST_DETAIL", (1188, 318, 87, 74)))
                # 刚从庭院点进「式神录」时左侧列表滑动加载需要 ~0.5~1.0s（顶部已出 < 但尚无 I_CHECK_RECORDS 致 page=None）；
                # 短等式神录列表滑出，绝不在加载瞬间误点 I_UI_BACK_YELLOW 把式神录又关回庭院（回归：2026-12-14 cd517119）。
                entering_at = float(getattr(self, "_st_entering_records_at", 0.0) or 0.0)
                load_waits = int(getattr(self, "_st_records_load_waits", 0) or 0)
                if page is None and entering_at > 0.0 and (time.monotonic() - entering_at) < 6.0 and load_waits < 4:
                    self._st_records_load_waits = load_waits + 1
                    return _wait("souls_tidy_records_loading", sleep_s=0.6)
                self._st_entering_records_at = 0.0
                # 避免如未知起始页盲点 C_ST_DETAIL：先退回庭院再走式神录
                for back_btn in (
                    "I_WT_TF_GOTO_MAIN",
                    "I_TOWN_GOTO_MAIN",
                    "I_EXPLORATION_TO_MAIN",
                    "I_UI_BACK_YELLOW",
                    "UI_UI_BACK_YELLOW",
                    "I_UI_BACK_BLUE",
                    "I_UI_BACK_RED",
                ):
                    if self._rule_appears(back_btn):
                        return _act(f"click:{back_btn}")
                return None

            # 6) 阶段一：贪吃鬼吃御魂（enable_greed=True）
            if greed_pending:
                # 6a. 精确处理进食确认弹窗（绝不盲点未知确认框）
                if feed_modal in ("exact", "ocr_verified"):
                    if not self._st_feed_sent:
                        return _act(self._souls_ensure_click_rule(runner, "C_ST_FEED_CANCEL", (439, 410, 174, 59)))
                    if self._st_feed_confirm_clicks >= 3:
                        self._st_greed_done = True
                    else:
                        self._st_feed_confirmed = True
                        self._st_greed_fed = True
                        self._st_feed_confirm_clicks += 1
                        self._emit(
                            type="souls_tidy_lifecycle",
                            phase="greed",
                            event="feed_confirm",
                            mode=feed_modal,
                        )
                        if feed_modal == "ocr_verified" and self._rule_appears("I_UI_CONFIRM"):
                            return _act("click:I_UI_CONFIRM")
                        return _act(self._souls_ensure_click_rule(runner, "C_ST_FEED_CONFIRM", (667, 410, 173, 59)))
                elif feed_modal == "incomplete":
                    self._st_feed_incomplete_waits += 1
                    if self._st_feed_incomplete_waits < 4:
                        return _wait("souls_tidy_feed_modal_settle", sleep_s=0.5)
                    self._st_greed_done = True
                elif feed_modal == "unknown_confirm":
                    self._emit(type="souls_tidy_lifecycle", phase="greed", event="unknown_confirm_abort")
                    self._st_greed_done = True
                    if self._rule_appears("I_UI_CANCEL"):
                        return _act("click:I_UI_CANCEL")
                else:
                    self._st_feed_incomplete_waits = 0

                if not self._st_greed_done:
                    # 6b. 勾选「不再提示」等未选复选框（OAS issue #662）
                    if self._st_feed_sent and self._rule_appears("I_ST_UNSELECTED") and self._st_unselected_clicks < 2:
                        self._st_unselected_clicks += 1
                        return _act("click:I_ST_UNSELECTED")
                    # 6c. 进食习惯页：点击「立即进食」(I_ST_FEED_NOW) 并等待喂食完成
                    if self._rule_appears("I_ST_FEED_NOW"):
                        if not self._st_feed_sent:
                            self._st_feed_sent = True
                            self._st_feed_sent_at = time.monotonic()
                            self._st_feed_after_polls = 0
                            self._emit(type="souls_tidy_lifecycle", phase="greed", event="click_feed_now")
                            return _act("click:I_ST_FEED_NOW")
                        self._st_feed_after_polls += 1
                        elapsed_feed = time.monotonic() - float(self._st_feed_sent_at or 0.0)
                        if self._st_feed_confirmed:
                            if self._st_feed_after_polls >= 2 or elapsed_feed >= 2.5:
                                self._st_greed_done = True
                                self._st_greed_fed = True
                            else:
                                return _wait("souls_tidy_feed_post_confirm", sleep_s=0.6)
                        else:
                            if self._st_feed_after_polls == 1 and last_changed is True:
                                self._st_greed_fed = True
                            if self._st_feed_after_polls >= 2 or elapsed_feed >= 3.0:
                                self._st_greed_done = True
                            else:
                                return _wait("souls_tidy_feed_settle", sleep_s=0.8)
                    # 6d. 进食小屋页：点击「进食习惯」(I_ST_GREED_HABIT)
                    elif self._rule_appears("I_ST_GREED_HABIT"):
                        if self._st_habit_clicks >= 4:
                            self._st_greed_done = True
                        else:
                            self._st_habit_clicks += 1
                            return _act("click:I_ST_GREED_HABIT")
                    # 6e. 御魂主界面：点击「贪吃鬼」(I_ST_GREED) 打开进食小屋
                    elif not on_donation and self._rule_appears("I_ST_GREED"):
                        if self._st_greed_open_clicks >= 4:
                            self._st_greed_done = True
                        else:
                            self._st_greed_open_clicks += 1
                            return _act("click:I_ST_GREED")
                    elif on_donation:
                        # 已经在奉纳界面则不再回头开贪吃鬼
                        self._st_greed_done = True

            # 7) 贪吃鬼阶段完成后（或未启用贪吃鬼时），务必先关闭进食小屋/进食习惯弹窗
            #    注意：进食小屋会盖住御魂界面但右侧「奉纳」字样仍可透出，必须先关窗再进入奉纳或返庭院！
            if not enable_greed or self._st_greed_done:
                if feed_modal == "exact":
                    return _act(self._souls_ensure_click_rule(runner, "C_ST_FEED_CANCEL", (439, 410, 174, 59)))
                if self._rule_appears("I_ST_UNSELECTED") and self._st_unselected_clicks < 2:
                    self._st_unselected_clicks += 1
                    return _act("click:I_ST_UNSELECTED")
                if self._st_close_greed_clicks < 6:
                    if self._rule_appears("I_ST_GREED_CLOSE"):
                        self._st_close_greed_clicks += 1
                        return _act("click:I_ST_GREED_CLOSE")
                    if self._rule_appears("I_ST_FEED_NOW"):
                        self._st_close_greed_clicks += 1
                        close_box = self._souls_close_habits_box(runner) or (750, 560, 120, 55)
                        return _act(self._souls_ensure_click_rule(runner, "C_ST_HABITS_CLOSE", close_box))
                    if self._rule_appears("I_ST_GREED_HABIT"):
                        self._st_close_greed_clicks += 1
                        return _act(self._souls_ensure_click_rule(runner, "C_ST_GREED_CLOSE_FALLBACK", (933, 211, 35, 37)))

            # 8) 阶段二：奉纳弃置御魂（enable_maneki=True）
            if enable_maneki and not self._st_bongna_done:
                # 8a. 已点击「奉纳」后处理二次确认与奖励/神赐/吉运弹窗，等待回到弃置列表且金币归零
                if self._st_donate_clicked:
                    for cfm_btn in ("I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL"):
                        if self._rule_appears(cfm_btn):
                            self._st_donate_saw_response = True
                            return _act(f"click:{cfm_btn}")
                    if self._rule_appears("I_ST_GOD_PRESENT", "I_ST_LUCK", "I_ST_SMALL_LUCK", "I_UI_REWARD", "I_UI_REWARD_NEW"):
                        self._st_donate_saw_response = True
                        if hasattr(runner, "C_UI_REWARD"):
                            return _act("click:C_UI_REWARD")
                        return _act(self._souls_ensure_click_rule(runner, "C_ST_REWARD_DISMISS", (1048, 195, 208, 368)))
                    if self._rule_appears("I_ST_CAT") and self._rule_appears("I_ST_ABANDONED_SELECTED"):
                        gold_now = self._souls_read_gold(runner)
                        if gold_now == 0:
                            if self._st_donate_saw_response or self._st_donate_wait_polls >= 2:
                                self._st_donated_count += 1
                                self._st_donate_clicked = False
                                self._st_donate_saw_response = False
                                self._st_donate_wait_polls = 0
                                self._st_donate_retries = 0
                                self._st_select_attempts = 0
                                self._st_no_discard_polls = 0
                                self._emit(
                                    type="souls_tidy_lifecycle",
                                    phase="bongna",
                                    event="donated",
                                    count=self._st_donated_count,
                                )
                            else:
                                self._st_donate_wait_polls += 1
                                return _wait("souls_tidy_donate_reward_wait", sleep_s=0.6)
                        elif gold_now is not None and gold_now > 0:
                            self._st_donate_wait_polls += 1
                            if self._st_donate_wait_polls >= 2 and self._st_donate_retries < 2 and self._rule_appears("I_ST_DONATE"):
                                self._st_donate_retries += 1
                                self._st_donate_wait_polls = 0
                                return _act("click:I_ST_DONATE")
                            if self._st_donate_retries >= 2 and self._st_donate_wait_polls >= 2:
                                self._st_donate_clicked = False
                                self._st_bongna_done = True
                            else:
                                return _wait("souls_tidy_donate_wait", sleep_s=0.5)
                        else:
                            self._st_donate_wait_polls += 1
                            if self._st_donate_wait_polls >= 4:
                                self._st_donate_clicked = False
                            else:
                                return _wait("souls_tidy_donate_ocr_wait", sleep_s=0.5)
                    else:
                        self._st_donate_wait_polls += 1
                        if self._st_donate_wait_polls < 6:
                            return _wait("souls_tidy_donate_anim", sleep_s=0.6)
                        self._st_donate_clicked = False

                if not self._st_bongna_done:
                    # 8b. 防止好友消息弹窗干扰（对齐 OAS script_task.py:190, 224）
                    if self._st_in_bongna and self._rule_appears("I_UI_BACK_RED"):
                        return _act("click:I_UI_BACK_RED")

                    # 8c. 未进入奉纳界面（未见招财猫）：点右侧「奉纳」进入
                    if not self._rule_appears("I_ST_CAT"):
                        bongna_act = self._souls_bongna_entry_action(runner)
                        if bongna_act and self._st_bongna_open_clicks < 4:
                            self._st_bongna_open_clicks += 1
                            return _act(bongna_act)
                        self._st_bongna_done = True
                    else:
                        self._st_in_bongna = True
                        # 8d. 必须先确认处于「已弃置」页签，严禁奉纳非弃置御魂！
                        if not self._rule_appears("I_ST_ABANDONED_SELECTED"):
                            if self._st_abandoned_tab_clicks >= 4:
                                self._emit(type="souls_tidy_lifecycle", phase="bongna", event="abandoned_tab_unverified")
                                self._st_bongna_done = True
                            else:
                                self._st_abandoned_tab_clicks += 1
                                return _act(self._souls_ensure_click_rule(runner, "C_ST_ABANDONED_TAB", (32, 112, 107, 52)))
                        # 8e. 必须先确认按「等级/星级」排序（对齐 OAS pre_confirm），避免误奉纳已强化御魂！
                        elif not self._st_sort_verified:
                            if self._souls_ocr_match(runner, "O_ST_SORT_LEVEL_1"):
                                self._st_sort_verified = True
                            elif self._st_sort_clicks >= 6:
                                self._emit(type="souls_tidy_lifecycle", phase="bongna", event="sort_unverified")
                                self._st_bongna_done = True
                            elif self._souls_ocr_match(runner, "O_ST_SORT_LEVEL_2"):
                                self._st_sort_clicks += 1
                                r = getattr(runner, "O_ST_SORT_LEVEL_2", None)
                                roi = getattr(r, "roi", None) or (400, 290, 128, 42)
                                return _act(self._souls_ensure_click_rule(
                                    runner, "C_ST_SORT_LEVEL_2", (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
                                ))
                            else:
                                matched_sort = None
                                for sname in ("O_ST_SORT_TIME", "O_ST_SORT_TYPE", "O_ST_SORT_LOCATION"):
                                    if self._souls_ocr_match(runner, sname):
                                        matched_sort = sname
                                        break
                                self._st_sort_clicks += 1
                                if matched_sort is not None:
                                    r = getattr(runner, matched_sort, None)
                                    roi = getattr(r, "roi", None) or (387, 118, 110, 42)
                                    return _act(self._souls_ensure_click_rule(
                                        runner, "C_ST_SORT_DROPDOWN", (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
                                    ))
                                return _wait("souls_tidy_sort_ocr", sleep_s=0.5)

                        # 8f. 已在「已弃置」+「等级/星级」：长按 L_ONE 选中并校验金币 > 0 后点击「奉纳」
                        if not self._st_bongna_done and self._st_sort_verified:
                            gold_val = self._souls_read_gold(runner)
                            if gold_val is not None and gold_val > 0 and self._rule_appears("I_ST_DONATE"):
                                self._st_donate_clicked = True
                                self._st_donate_saw_response = False
                                self._st_donate_wait_polls = 0
                                self._st_donate_retries = 0
                                self._st_select_attempts = 0
                                self._emit(
                                    type="souls_tidy_lifecycle",
                                    phase="bongna",
                                    event="click_donate",
                                    gold=gold_val,
                                )
                                return _act("click:I_ST_DONATE")
                            if self._souls_has_discardable(runner):
                                if self._st_donated_count >= 40 or self._st_select_attempts >= 3:
                                    self._st_bongna_done = True
                                else:
                                    self._st_select_attempts += 1
                                    self._st_no_discard_polls = 0
                                    if not hasattr(runner, "L_ONE"):
                                        try:
                                            from module.atom.long_click import RuleLongClick
                                            runner.L_ONE = RuleLongClick(
                                                roi_front=(88, 272, 100, 78),
                                                roi_back=(88, 272, 100, 78),
                                                duration=1500,
                                                name="one",
                                            )
                                        except Exception:
                                            pass
                                    return _act("click:L_ONE")
                            else:
                                self._st_no_discard_polls += 1
                                if self._st_no_discard_polls < 2:
                                    return _wait("souls_tidy_confirm_no_discard", sleep_s=0.6)
                                self._st_bongna_done = True

            # 9) 全部已启用阶段完成 -> 返庭院收尾
            if (not enable_greed or self._st_greed_done) and (not enable_maneki or self._st_bongna_done):
                return _st_finish()
            return None

        # 18. Duel（斗技）：对齐 OAS Duel/script_task.py 开放时间窗（12:00-23:00）与完整匹配/选人/准备闭环：
        #     匹配中看到 I_EXIT_WAITING 绝不点击取消，也不误判 not_open；非开放时段/仅练习入口才返庭院；
        #     已真实进入斗技战斗并退回大厅/町中时，关闭段位/提示浮层后立即安全返庭院，绝不重开第二把撞超时强杀。
        if self.task == "Duel":
            if not self._is_duel_open_window():
                return _return_courtyard("not_open")
            if (
                self._duel_combat_seen
                and page in ("page_town", "page_duel", "page_shikigami_records")
                and not self._any_battle_or_settlement_visible()
                and not self._rule_appears(
                    "I_BATTLE_INFO", "I_EXIT_WAITING", "I_D_AUTO_ENTRY",
                    "I_D_PREPARE", "I_BAN", "I_BAN_ENSURE", "I_D_WORD_BATTLE", "I_D_CHECK_BAN",
                )
            ):
                if page == "page_duel" and self._rule_appears("I_DUEL_MAIN_UESLESS_MESSAGE", "I_WHITE_DOG") and self._rule_appears("I_UI_BACK_RED"):
                    return _act("click:I_UI_BACK_RED")
                if not self._generic_battle_saw_settlement:
                    self._note_battle_settlement_outcome("result")
                return _return_courtyard("battle_settled")
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TOWN"):
                return _act("click:I_MAIN_GOTO_TOWN")
            if page == "page_town" and self._rule_appears("I_TOWN_GOTO_DUEL"):
                return _act("click:I_TOWN_GOTO_DUEL")
            # 处理点击「战」后弹出的「部分被动阴阳术已卸下，是否一键装备？」/「式神未佩戴御魂提示」（点左侧「忽略」继续匹配）
            duel_ignore_lab = self._duel_passive_prompt_ignore_action(runner, page)
            if duel_ignore_lab:
                self._duel_match_started_at = time.monotonic()
                return _act(duel_ignore_lab)
            if self._rule_appears("I_EXIT_WAITING"):
                wait_since = float(getattr(self, "_duel_match_started_at", 0.0) or 0.0)
                if not wait_since:
                    self._duel_match_started_at = time.monotonic()
                    wait_since = self._duel_match_started_at
                if (time.monotonic() - wait_since) > 90.0:
                    return _return_courtyard("matchmaking_timeout")
                return _wait("duel_matchmaking", sleep_s=1.0)
            for duel_prep in ("I_D_AUTO_ENTRY", "I_D_PREPARE", "I_BAN_ENSURE", "I_BAN"):
                if self._rule_appears(duel_prep):
                    self._duel_empty_checks = 0
                    return _act(f"click:{duel_prep}")
            if self._rule_appears("I_D_WORD_BATTLE", "I_D_CHECK_BAN"):
                return _wait("duel_draft_wait", sleep_s=0.8)
            if page == "page_duel":
                if self._rule_appears("I_DUEL_MAIN_UESLESS_MESSAGE", "I_WHITE_DOG") and self._rule_appears("I_UI_BACK_RED"):
                    return _act("click:I_UI_BACK_RED")
                for duel_btn in ("I_D_BATTLE", "I_D_BATTLE2", "I_D_BATTLE_PROTECT"):
                    if self._rule_appears(duel_btn):
                        self._duel_empty_checks = 0
                        self._duel_match_started_at = time.monotonic()
                        return _act(f"click:{duel_btn}")
                if self._rule_appears("I_BATTLE_WITH_TRAIN", "I_BATTLE_WITH_TRAIN2"):
                    return _return_courtyard("not_open")
                checks = int(getattr(self, "_duel_empty_checks", 0) or 0) + 1
                self._duel_empty_checks = checks
                if checks >= 2:
                    return _return_courtyard("not_open")

        # 19. Tako / ExperienceYoukai / GoldYoukai（组队副本：石距 / 经验妖怪 / 金币妖怪）：
        #     对齐 OAS GeneralRoom 闭环：庭院 -> 组队 -> 选目标副本 -> 校验冷却 -> 创建公开房间 -> 确认建房 -> 房内等队友 -> 点挑战开战
        #     彻底消除此前因候选缺失导致在 page_team 仅点 1 下即触发 no_actionable_target_left 退出的问题
        if self.task in ("Tako", "ExperienceYoukai", "GoldYoukai"):
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TEAM"):
                return _act("click:I_MAIN_GOTO_TEAM")
            if page in ("page_team", "page_battle_team", None) and not self._any_battle_or_settlement_visible():
                # 0) 点击挑战后若弹出「队伍人数不满，是否继续挑战？」确认弹窗，点击确定立即开战
                if (
                    getattr(self, "_team_fire_clicked", False)
                    and not self._rule_appears("I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW", "I_EXIT_DIALOG_NEW")
                ):
                    for solo_cfm in ("I_UI_CONFIRM_YES", "I_UI_CONFIRM", "I_UI_CONFIRM_SAMLL"):
                        if self._rule_appears(solo_cfm):
                            return _act(f"click:{solo_cfm}")
                # 1) 建房确认弹窗：先勾选公开再点确认创建
                if self._rule_appears("I_CREATE_ENSURE", "I_CREATE_ENSURE_2"):
                    for pub_btn in ("I_ENSURE_PUBLIC_FALSE", "I_ENSURE_PUBLIC_FALSE_2"):
                        if self._rule_appears(pub_btn):
                            return _act(f"click:{pub_btn}")
                    cfm = "I_CREATE_ENSURE" if self._rule_appears("I_CREATE_ENSURE") else "I_CREATE_ENSURE_2"
                    self._team_room_created = True
                    self._team_room_wait_start = time.monotonic()
                    return _act(f"click:{cfm}")
                # 2) 已进入房间内：有人加入或等待到期后点击挑战（I_FIRE）
                in_room = False
                if hasattr(runner, "is_in_room") and callable(runner.is_in_room):
                    try:
                        in_room = bool(runner.is_in_room())
                    except Exception:
                        in_room = False
                if not in_room:
                    in_room = self._rule_appears("I_ADD_1", "I_ADD_5_1", "I_ADD_4_1") or (
                        getattr(self, "_team_room_created", False) and self._rule_appears("I_FIRE", "GI_FIRE")
                    )
                if in_room:
                    wait_start = float(getattr(self, "_team_room_wait_start", 0.0) or 0.0)
                    if not wait_start:
                        self._team_room_wait_start = time.monotonic()
                        wait_start = self._team_room_wait_start
                    elapsed = time.monotonic() - wait_start
                    empty_slot_rule = "I_ADD_1" if self.task == "Tako" else "I_ADD_5_1"
                    teammate_joined = not self._rule_appears(empty_slot_rule)
                    can_fire = teammate_joined or (self.task != "Tako" and elapsed >= 30.0)
                    if can_fire:
                        for fire_btn in ("I_FIRE", "GI_FIRE", "RES_FIRE"):
                            if self._rule_appears(fire_btn):
                                self._team_fire_clicked = True
                                return _act(f"click:{fire_btn}")
                    if self.task == "Tako" and elapsed >= 55.0:
                        return _return_courtyard("no_teammate")
                    return _wait("team_room_wait", sleep_s=1.0)
                # 3) 组队列表页：先选准目标副本，再点创建房间
                if page == "page_team":
                    if self.task == "GoldYoukai":
                        zone_name, zone_key = "金币妖怪", "金币"
                    elif self.task == "ExperienceYoukai":
                        zone_name, zone_key = "经验妖怪", "经验"
                    else:
                        is_weekend = 5 <= datetime.now().weekday() <= 6
                        zone_name = "愤怒的石距" if is_weekend else "石距"
                        zone_key = "石距"
                    zone_selected = False
                    img = getattr(getattr(runner, "device", None), "image", None)
                    if self.task == "GoldYoukai" and hasattr(runner, "_gold_zone_selected"):
                        try:
                            zone_selected = bool(runner._gold_zone_selected())
                        except Exception:
                            zone_selected = False
                    if not zone_selected and img is not None:
                        ocr_zone = getattr(runner, "O_GR_ZONES_NAME", None)
                        if ocr_zone is not None:
                            try:
                                zone_selected = zone_key in str(ocr_zone.ocr(img) or "")
                            except Exception:
                                zone_selected = False
                    if not zone_selected:
                        ztries = int(getattr(self, "_team_zone_tries", 0) or 0)
                        if ztries < 3:
                            self._team_zone_tries = ztries + 1
                            if self.task in ("GoldYoukai", "ExperienceYoukai"):
                                return _act("click:YOUDAI_ZONE_SELECT")
                            # Tako: 直接调用 OAS check_zones(zone_name) 选定石距/愤怒的石距后刷新画面进入建房
                            if hasattr(runner, "check_zones") and callable(runner.check_zones):
                                try:
                                    if runner.check_zones(zone_name):
                                        if hasattr(runner, "screenshot"):
                                            runner.screenshot()
                                        zone_selected = True
                                except Exception:
                                    pass
                            if not zone_selected and hasattr(runner, "list_find") and hasattr(runner, "L_TEAM_LIST"):
                                try:
                                    pos = runner.list_find(runner.L_TEAM_LIST, zone_name, max_swipe=8)
                                    if pos and isinstance(pos, tuple) and len(pos) >= 2:
                                        from module.atom.click import RuleClick
                                        cx, cy = max(20, int(pos[0]) - 25), max(20, int(pos[1]) - 15)
                                        setattr(
                                            runner,
                                            "C_TEAM_ZONE_TARGET",
                                            RuleClick(roi_front=(cx, cy, 50, 30), roi_back=(cx, cy, 50, 30), name="team_zone_target"),
                                        )
                                        return _act("click:C_TEAM_ZONE_TARGET")
                                except Exception:
                                    pass
                    if zone_selected:
                        if not getattr(self, "_team_cooldown_checked", False):
                            self._team_cooldown_checked = True
                            if hasattr(runner, "check_team_cooldown") and callable(runner.check_team_cooldown):
                                try:
                                    if runner.check_team_cooldown(zone_name):
                                        return _return_courtyard("cooldown")
                                except Exception:
                                    pass
                        if self._rule_appears("I_CREATE_ROOM"):
                            ctries = int(getattr(self, "_team_create_tries", 0) or 0)
                            if ctries >= 3:
                                return _return_courtyard("ticket_insufficient")
                            self._team_create_tries = ctries + 1
                            return _act("click:I_CREATE_ROOM")
                        no_cr = int(getattr(self, "_team_no_create_polls", 0) or 0) + 1
                        self._team_no_create_polls = no_cr
                        if no_cr >= 2:
                            return _return_courtyard("ticket_insufficient")

        # 20. GuildBanquet（寮宴会）：进寮后严格校验 I_BANQUET_FLAG，开宴中留在宴会等待结束并自动换满级狗粮，
        #     未开宴明确以 not_open 返庭院，杜绝进寮直接点返回两圈后伪报 target_checked_returned
        if self.task == "GuildBanquet":
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_GUILD"):
                return _act("click:I_MAIN_GOTO_GUILD")
            if page == "page_guild":
                if self._rule_appears("I_BANQUET_FLAG"):
                    self._gb_saw_banquet = True
                    self._gb_not_open_checks = 0
                    if self._rule_appears("I_BANQUET_EXP_FULL") and self._oas_cfg_bool(
                        "guild_banquet_config", "auto_switch_shikigami", default=False
                    ):
                        if self._rule_appears("I_BANQUET_SWITCH"):
                            return _act("click:I_BANQUET_SWITCH")
                    return _wait("guild_banquet_ongoing", sleep_s=2.0)
                if getattr(self, "_gb_saw_banquet", False):
                    return _return_courtyard("banquet_finished")
                checks = int(getattr(self, "_gb_not_open_checks", 0) or 0) + 1
                self._gb_not_open_checks = checks
                if checks >= 2:
                    return _return_courtyard("not_open")
                return _wait("guild_banquet_check", sleep_s=0.5)

        # 21. DemonEncounter（逢魔之时）：对齐 OAS DemonEncounter/script_task.py：
        #     非开放时段（非 17:00-23:00）直接安全返回庭院；开放时段走 0-LLM 确定性极速进本闭环
        #     （庭院 -> 町中 -> 逢魔 -> 搜首领 -> 点集结地图 -> 秒点「集结挑战」-> 确认/集结等待），
        #     杜绝外部 LLM 65s 慢响应导致 53s 集结倒计时归零且在过期面板死循环（回归：2026-12-16 17345472）。
        if self.task == "DemonEncounter" and not self._generic_battle_entered and not self._generic_battle_saw_settlement:
            if (
                page in ("page_main", "page_town", "page_demon_encounter")
                and not self._is_demon_encounter_open_window()
            ):
                return _return_courtyard("not_open")

            if not self._any_battle_or_settlement_visible():
                # 21a. 庭院/町中确定性入口导航（0 LLM）
                if page == "page_main":
                    for btn in ("I_MAIN_GOTO_TOWN", "PAGE_MAIN_GOTO_TOWN"):
                        if self._rule_appears(btn):
                            return _act(f"click:{btn}")
                if page == "page_town":
                    for btn in ("I_TOWN_GOTO_DEMON_ENCOUNTER", "PAGE_TOWN_GOTO_DEMON_ENCOUNTER"):
                        if self._rule_appears(btn):
                            return _act(f"click:{btn}")

                # 21b. 首次点击集结挑战后的确认框（对齐 OAS L162-165）
                if self._rule_appears("I_BOSS_CONFIRM"):
                    self._de_boss_fire_unchanged = 0
                    if self._rule_appears("I_BOSS_NO_SELECT"):
                        return _act("click:I_BOSS_NO_SELECT")
                    return _act("click:I_BOSS_CONFIRM")

                # 21c. 已进入首领集结庭院：安全等待开战，不触发慢速 LLM 或乱点
                in_de_gather_now = self._rule_appears("I_BOSS_GATHER")
                if not in_de_gather_now and self.live is not None:
                    fn_g = getattr(self.live, "_demon_in_gather_courtyard", None)
                    if callable(fn_g):
                        try:
                            in_de_gather_now = bool(fn_g())
                        except Exception:
                            in_de_gather_now = False
                if in_de_gather_now:
                    self._de_boss_fire_unchanged = 0
                    return _wait("de_boss_gather_wait", sleep_s=2.0)

                # 21d. 首领集结详情面板已打开（I_BOSS_FIRE / I_BEST_BOSS_FIRE 可见）：秒点挑战或满员/过期换车
                fire_btn = None
                if self._rule_appears("I_BEST_BOSS_FIRE"):
                    fire_btn = "I_BEST_BOSS_FIRE"
                elif self._rule_appears("I_BOSS_FIRE"):
                    fire_btn = "I_BOSS_FIRE"
                if fire_btn is not None:
                    last_lab = self._recent_actions[-1] if self._recent_actions else ""
                    if last_lab in ("click:I_BOSS_FIRE", "click:I_BEST_BOSS_FIRE") and last_changed is False:
                        self._de_boss_fire_unchanged = int(getattr(self, "_de_boss_fire_unchanged", 0) or 0) + 1
                    else:
                        self._de_boss_fire_unchanged = 0
                    room_full = False
                    try:
                        img_de = getattr(getattr(runner, "device", None), "image", None)
                        people_ocr = getattr(
                            runner,
                            "O_DE_BEST_BOSS_PEOPLE" if fire_btn == "I_BEST_BOSS_FIRE" else "O_DE_BOSS_PEOPLE",
                            None,
                        )
                        if img_de is not None and people_ocr is not None and callable(getattr(people_ocr, "ocr", None)):
                            cur_p, _, tot_p = people_ocr.ocr(img_de)
                            if int(tot_p or 0) == 300 and int(cur_p or 0) >= 290:
                                room_full = True
                    except Exception:
                        room_full = False
                    if room_full or self._de_boss_fire_unchanged >= 2:
                        self._de_boss_fire_unchanged = 0
                        self._de_boss_searched = False
                        self._de_boss_center_clicks = 0
                        self._de_boss_reselects = int(getattr(self, "_de_boss_reselects", 0) or 0) + 1
                        for close_btn in ("I_DE_SHEET_CLOSE", "I_UI_BACK_RED"):
                            if self._rule_appears(close_btn):
                                return _act(f"click:{close_btn}")
                        if self._de_boss_reselects >= 3:
                            return _return_courtyard("quota_exhausted")
                    return _act(f"click:{fire_btn}")

                # 21e. 逢魔地图页（page_demon_encounter）：按配置搜首领/极逢魔 -> 点中央集结区打开详情
                if page == "page_demon_encounter":
                    self._de_boss_fire_unchanged = 0
                    if int(getattr(self, "_de_boss_reselects", 0) or 0) >= 3:
                        return _return_courtyard("quota_exhausted")
                    use_best = False
                    try:
                        de_cfg = getattr(getattr(runner, "config", None), "demon_encounter", None)
                        best_cfg = getattr(de_cfg, "best_demon_boss_config", None)
                        if best_cfg is not None:
                            from tasks.DemonEncounter.config import BossType
                            bname = BossType(datetime.now().weekday()).name
                            use_best = bool(getattr(best_cfg, f"best_demon_{bname}_select", False))
                    except Exception:
                        use_best = False
                    search_btn = "I_DE_BOSS_BEST" if (use_best and self._rule_appears("I_DE_BOSS_BEST")) else "I_DE_BOSS"
                    if not getattr(self, "_de_boss_searched", False):
                        if self._rule_appears(search_btn):
                            self._de_boss_searched = True
                            self._de_boss_center_clicks = 0
                            return _act(f"click:{search_btn}")
                    else:
                        if int(getattr(self, "_de_boss_center_clicks", 0) or 0) < 2 and hasattr(runner, "C_DM_BOSS_CLICK"):
                            self._de_boss_center_clicks = int(getattr(self, "_de_boss_center_clicks", 0) or 0) + 1
                            return _act("click:C_DM_BOSS_CLICK")
                        self._de_boss_searched = False
                        self._de_boss_center_clicks = 0
                        self._de_boss_reselects = int(getattr(self, "_de_boss_reselects", 0) or 0) + 1
                        if self._de_boss_reselects >= 3:
                            return _return_courtyard("quota_exhausted")
                        if self._rule_appears(search_btn):
                            self._de_boss_searched = True
                            return _act(f"click:{search_btn}")

        # 22. Nian（年兽）：对齐 OAS Nian/script_task.py：庭院 -> 组队 -> 选年兽 -> 校验 4h 冷却 -> 自动匹配等待；
        #     超时或步数余量不足时必须主动取消 I_N_WAITING 排队再返庭院，绝不留残余队列污染后续任务。
        if self.task == "Nian" and not self._generic_battle_saw_settlement:
            if page not in ("page_main", "page_team", "page_battle_team", "page_battle", "page_battle_prepare", "page_battle_result", "page_reward", None):
                back_step = self._drive_generic_courtyard_return(page)
                if back_step is not None:
                    return back_step
            if page in ("page_main", "page_team", "page_battle_team", None) and not self._any_battle_or_settlement_visible():
                if self._rule_appears("I_N_WAITING"):
                    wait_n = float(getattr(self, "_nian_wait_started_at", 0.0) or 0.0)
                    if not wait_n:
                        self._nian_wait_started_at = time.monotonic()
                        wait_n = self._nian_wait_started_at
                    wait_steps = int(getattr(self, "_nian_wait_steps", 0) or 0)
                    max_budget = int(getattr(self, "_run_max_actions", 0) or 0)
                    used_steps = int(getattr(self, "_predict_calls", 0) or 0)
                    low_budget = (
                        (max_budget > 0 and (max_budget - used_steps) <= 7)
                        or wait_steps >= 60
                    )
                    if (time.monotonic() - wait_n) > 480.0 or low_budget:
                        return _return_courtyard("matchmaking_timeout")
                    self._nian_wait_steps = wait_steps + 1
                    if getattr(getattr(runner, "device", None), "image", None) is not None and hasattr(runner, "screenshot"):
                        stop_ev = getattr(self.live, "stop_event", None)
                        poll_until = min(time.monotonic() + 25.0, wait_n + 480.0)
                        while time.monotonic() < poll_until:
                            if stop_ev is not None and stop_ev.is_set():
                                break
                            self._reset_device_stuck_timer()
                            # 对齐 OAS Nian/script_task.py: 排队满 240s 轻点一次安全区防休眠/假死
                            if (
                                (time.monotonic() - wait_n) >= 240.0
                                and not getattr(self, "_nian_mid_safe_clicked", False)
                            ):
                                self._nian_mid_safe_clicked = True
                                safe_click = getattr(runner, "C_CLIC_SAFE", None)
                                if safe_click is not None and hasattr(runner, "click"):
                                    try:
                                        runner.click(safe_click)
                                    except Exception:
                                        pass
                            time.sleep(min(1.1, max(0.05, poll_until - time.monotonic())))
                            if stop_ev is not None and stop_ev.is_set():
                                break
                            try:
                                runner.screenshot()
                            except Exception:
                                break
                            if self._any_battle_or_settlement_visible() or not self._rule_appears("I_N_WAITING"):
                                break
                            if hasattr(runner, "is_in_room") and callable(runner.is_in_room):
                                try:
                                    if runner.is_in_room():
                                        break
                                except Exception:
                                    pass
                        return _wait("nian_matchmaking", sleep_s=0.0)
                    return _wait("nian_matchmaking", sleep_s=1.0)
            if page == "page_main" and self._rule_appears("I_MAIN_GOTO_TEAM"):
                return _act("click:I_MAIN_GOTO_TEAM")
            if page in ("page_team", "page_battle_team", None) and not self._any_battle_or_settlement_visible():
                nian_in_room = False
                if hasattr(runner, "is_in_room") and callable(runner.is_in_room):
                    try:
                        nian_in_room = bool(runner.is_in_room())
                    except Exception:
                        nian_in_room = False
                if nian_in_room:
                    if not self._rule_appears("I_FIRE_FAIL") and self._rule_appears("I_FIRE", "GI_FIRE"):
                        btn_nf = "I_FIRE" if self._rule_appears("I_FIRE") else "GI_FIRE"
                        return _act(f"click:{btn_nf}")
                    return _wait("nian_room_wait", sleep_s=1.0)
                if page == "page_team":
                    if not getattr(self, "_nian_zone_checked", False):
                        self._nian_zone_checked = True
                        if hasattr(runner, "check_zones") and callable(runner.check_zones):
                            try:
                                runner.check_zones("年兽")
                                if hasattr(runner, "screenshot"):
                                    runner.screenshot()
                            except Exception:
                                pass
                    if not getattr(self, "_nian_cd_checked", False):
                        self._nian_cd_checked = True
                        for cd_fn_name, cd_args in (("check_team_cooldown", ("年兽",)), ("check_cd", ())):
                            cd_fn = getattr(runner, cd_fn_name, None)
                            if callable(cd_fn):
                                try:
                                    if cd_fn(*cd_args):
                                        return _return_courtyard("cooldown")
                                except Exception:
                                    pass
                    if self._rule_appears("I_GR_AUTO_MATCH"):
                        ntries = int(getattr(self, "_nian_match_clicks", 0) or 0)
                        if ntries >= 3:
                            return _return_courtyard("cooldown")
                        self._nian_match_clicks = ntries + 1
                        self._nian_wait_started_at = time.monotonic()
                        self._nian_wait_steps = 0
                        self._nian_cancel_clicked = False
                        self._nian_mid_safe_clicked = False
                        return _act("click:I_GR_AUTO_MATCH")

        # 23. RyouToppa（寮突破）：对齐 OAS RyouToppa/script_task.py 完整多场闭环：
        #     庭院 -> 探索 -> 结界突破 -> 阴阳寮标签 -> 检查100%/未开/剩余进攻次数/锁阵容 ->
        #     点击结界卡勋章带热点 -> 点进攻进战结算 -> 战后按胜负更新目标列表并连打直至次数归零/上限/100%/无可打目标再安全返庭院。
        if self.task == "RyouToppa":
            def _rt_finish(reason: str) -> Optional[tuple[str, float, str]]:
                self._rt_lifecycle_complete = True
                return _return_courtyard(reason)

            def _rt_raid_limits() -> tuple[int, float, bool]:
                lim_cnt = 50
                lim_sec = 1800.0
                skip_diff = True
                tcfg_rt = self._oas_task_cfg()
                rcfg = getattr(tcfg_rt, "raid_config", None) if tcfg_rt is not None else None
                if rcfg is not None:
                    raw_cnt = getattr(rcfg, "limit_count", None)
                    if raw_cnt is not None:
                        try:
                            lim_cnt = max(1, int(raw_cnt))
                        except (TypeError, ValueError):
                            pass
                    raw_t = getattr(rcfg, "limit_time", None)
                    if raw_t is not None:
                        try:
                            if hasattr(raw_t, "hour") and hasattr(raw_t, "minute"):
                                sec_v = int(raw_t.hour) * 3600 + int(raw_t.minute) * 60 + int(getattr(raw_t, "second", 0))
                                if sec_v > 0:
                                    lim_sec = float(sec_v)
                            elif isinstance(raw_t, str) and ":" in raw_t:
                                parts = [int(p) for p in raw_t.strip().split(":")]
                                if len(parts) == 3:
                                    sec_v = parts[0] * 3600 + parts[1] * 60 + parts[2]
                                    if sec_v > 0:
                                        lim_sec = float(sec_v)
                        except (TypeError, ValueError):
                            pass
                    raw_skip = getattr(rcfg, "skip_difficult", None)
                    if raw_skip is not None:
                        skip_diff = bool(raw_skip)
                return lim_cnt, lim_sec, skip_diff

            def _rt_read_zero_tickets() -> bool:
                if not (self._rule_appears("I_TOPPA_RECORD") and hasattr(runner, "O_NUMBER")):
                    return False
                dev_rt = getattr(runner, "device", None)
                img_rt = getattr(dev_rt, "image", None)
                if img_rt is None:
                    return False
                try:
                    cu, res_n, total_n = runner.O_NUMBER.ocr(img_rt)
                    if cu == 0 and total_n > 0 and (cu + res_n) == total_n:
                        # 真机存在 screenshot 时即时复核 1 帧，杜绝单帧 OCR 抖动误判 0/6
                        if (
                            self._rt_zero_ticket_polls == 0
                            and hasattr(img_rt, "ndim")
                            and hasattr(runner, "screenshot")
                            and callable(runner.screenshot)
                        ):
                            self._rt_zero_ticket_polls = 1
                            time.sleep(0.35)
                            try:
                                runner.screenshot()
                                img_re = getattr(dev_rt, "image", None)
                                if img_re is not None:
                                    cu2, res2, tot2 = runner.O_NUMBER.ocr(img_re)
                                    if not (cu2 == 0 and tot2 > 0 and (cu2 + res2) == tot2):
                                        self._rt_zero_ticket_polls = 0
                                        return False
                            except Exception:
                                pass
                        self._rt_zero_ticket_polls += 1
                        return True
                    self._rt_zero_ticket_polls = 0
                except Exception:
                    pass
                return False

            def _rt_target_already_attacked() -> bool:
                fn_atk = getattr(runner, "_area_already_attacked", None)
                if callable(fn_atk):
                    try:
                        return bool(fn_atk())
                    except Exception:
                        return False
                return False

            if page not in (
                "page_main",
                "page_exploration",
                "page_realm_raid",
                "page_kekkai_toppa",
                "page_battle",
                "page_battle_prepare",
                "page_battle_result",
                "page_reward",
                None,
            ):
                back_step = self._drive_generic_courtyard_return(page)
                if back_step is not None:
                    return back_step

            if page == "page_main":
                for nav_exp in ("I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"):
                    if self._rule_appears(nav_exp):
                        return _act(f"click:{nav_exp}")
            if page == "page_exploration" and self._rule_appears("I_EXPLORATION_GOTO_REALM_RAID"):
                return _act("click:I_EXPLORATION_GOTO_REALM_RAID")

            if page in ("page_kekkai_toppa", "page_realm_raid", None) and not self._any_battle_or_settlement_visible():
                try:
                    from tasks.RealmRaid.assets import RealmRaidAssets
                    if not hasattr(runner, "I_RR_FIRE") and hasattr(RealmRaidAssets, "I_FIRE"):
                        setattr(runner, "I_RR_FIRE", RealmRaidAssets.I_FIRE)
                except Exception:
                    pass

                on_ryou_tab = (
                    page == "page_kekkai_toppa"
                    or (
                        not self._rule_appears("I_REAL_RAID_REFRESH")
                        and self._rule_appears(
                            "I_TOPPA_RECORD",
                            "I_RYOU_REWARD",
                            "I_RYOU_REWARD_90",
                            "I_NO_SELECT_RYOU",
                            "I_SELECT_RYOU_BUTTON",
                            "I_GUILD_ORDERS_REWARDS",
                            "I_START_TOPPA_BUTTON",
                            "I_SUCCESS_PENETRATION",
                        )
                    )
                )
                if not on_ryou_tab:
                    if self._rule_appears("I_RYOU_TOPPA"):
                        tab_tries = int(getattr(self, "_rt_tab_clicks", 0) or 0)
                        if tab_tries == 0:
                            self._rt_tab_clicks = 1
                            return _act("click:I_RYOU_TOPPA")
                        if tab_tries == 1:
                            # 首击若落在结界突破面板淡入瞬间被 OAS click_verification 锁住（ClickResponseUnchanged），
                            # 用独立命名的同位 RuleClick 补发 1 次真实重试，避免连撞 9 次 CLICK_BLOCKED 触发 CIRCUIT_BREAKER（回归：e1985caa）。
                            self._rt_tab_clicks = 2
                            if not hasattr(runner, "C_RYOU_TOPPA_TAB_RETRY"):
                                try:
                                    from module.atom.click import RuleClick
                                    src_rule = getattr(runner, "I_RYOU_TOPPA", None)
                                    box = tuple(getattr(src_rule, "roi_front", (1191, 352, 78, 116)))
                                    setattr(
                                        runner,
                                        "C_RYOU_TOPPA_TAB_RETRY",
                                        RuleClick(roi_front=box, roi_back=box, name="ryou_toppa_tab_retry"),
                                    )
                                except Exception:
                                    pass
                            if hasattr(runner, "C_RYOU_TOPPA_TAB_RETRY"):
                                return _act("click:C_RYOU_TOPPA_TAB_RETRY")
                            return _act("click:I_RYOU_TOPPA")
                        self._rt_lifecycle_complete = True
                        return _return_courtyard("ryou_tab_unavailable")
                else:
                    self._rt_tab_clicks = 0
                    lim_cnt, lim_sec, skip_diff = _rt_raid_limits()

                    # A) 刚打完一场落回寮突破页：先结清本场战果，再决定续打下一场还是收尾
                    if (
                        (self._rt_fire_clicked and (self._rt_battle_entered_for_target or self._generic_battle_saw_settlement))
                        or (not self._rt_fire_clicked and self._generic_battle_saw_settlement)
                    ):
                        outcome_rt = self._rt_last_outcome
                        fought_area = self._rt_current_area
                        self._rt_fire_clicked = False
                        self._rt_fire_clicked_at = 0.0
                        self._rt_fire_wait_polls = 0
                        self._rt_battle_entered_for_target = False
                        self._rt_last_outcome = None
                        self._generic_battle_entered = False
                        self._generic_battle_saw_settlement = False
                        self._post_settlement_overlay_clicks = 0
                        self._rt_zero_ticket_polls = 0
                        self._rt_battles_fought += 1
                        self._rt_battles_settled += 1
                        if outcome_rt == "lose":
                            if skip_diff and fought_area is not None:
                                self._rt_failed_areas.add(fought_area)
                        else:
                            self._rt_battles_won += 1
                            # 胜利后被攻破的结界卡片沉底、后续卡片顺序前移一位
                            self._rt_tried_areas.clear()
                            self._rt_skipped_areas.clear()
                            if fought_area is not None and self._rt_failed_areas:
                                self._rt_failed_areas = {
                                    (f if f < fought_area else f - 1)
                                    for f in self._rt_failed_areas
                                    if f != fought_area
                                }
                        self._emit(
                            type="ryou_toppa_battle_done",
                            area=fought_area,
                            outcome=outcome_rt or "win",
                            battles_fought=self._rt_battles_fought,
                            battles_won=self._rt_battles_won,
                            limit_count=lim_cnt,
                        )

                    # B) 当前已有「进攻」浮窗弹出
                    fire_btn = None
                    for rt_f in ("I_RR_FIRE", "I_FIRE", "RES_FIRE"):
                        if self._rule_appears(rt_f):
                            fire_btn = rt_f
                            break
                    if fire_btn is not None:
                        if self._rt_fire_clicked:
                            # 刚点过进攻但未进入战斗：若已被他人攻打或等待超时，关浮窗换下一个目标，绝不死点同一个 I_FIRE
                            already_atk = _rt_target_already_attacked()
                            elapsed_fire = time.monotonic() - float(self._rt_fire_clicked_at or 0.0)
                            if already_atk or last_changed is False or self._rt_fire_wait_polls >= 2 or elapsed_fire >= 5.0:
                                if self._rt_current_area is not None:
                                    self._rt_skipped_areas.add(self._rt_current_area)
                                self._rt_fire_clicked = False
                                self._rt_fire_clicked_at = 0.0
                                self._rt_fire_wait_polls = 0
                                if hasattr(runner, "C_SAFE_AREA"):
                                    return _act("click:C_SAFE_AREA")
                            else:
                                self._rt_fire_wait_polls += 1
                                return _wait("ryou_toppa_battle_start_wait", sleep_s=1.0)
                        else:
                            self._rt_fire_clicked = True
                            self._rt_fire_clicked_at = time.monotonic()
                            self._rt_fire_wait_polls = 0
                            self._rt_battle_entered_for_target = False
                            self._rt_last_outcome = None
                            self._generic_battle_entered = False
                            self._generic_battle_saw_settlement = False
                            self._post_settlement_overlay_clicks = 0
                            return _act(f"click:{fire_btn}")
                    elif self._rt_fire_clicked:
                        # 浮窗已自动消失但尚未进战（例如提示已被攻打后自动收起），重置后跳过该目标继续选卡
                        if _rt_target_already_attacked() and self._rt_current_area is not None:
                            self._rt_skipped_areas.add(self._rt_current_area)
                        self._rt_fire_clicked = False
                        self._rt_fire_clicked_at = 0.0
                        self._rt_fire_wait_polls = 0

                    # C) 整寮 100% 攻破检查
                    if self._rule_appears("I_SUCCESS_PENETRATION"):
                        return _rt_finish("ryou_raid_completed" if self._rt_battles_settled > 0 else "already_completed")
                    try:
                        if hasattr(runner, "_ryou_raid_complete") and callable(runner._ryou_raid_complete) and runner._ryou_raid_complete():
                            return _rt_finish("ryou_raid_completed" if self._rt_battles_settled > 0 else "already_completed")
                    except Exception:
                        pass

                    # D) 未开寮突 / 管理员开寮流程
                    if self._rule_appears("I_NO_SELECT_RYOU"):
                        return _rt_finish("not_open")
                    if self._rule_appears("I_SELECT_RYOU_BUTTON"):
                        if self._oas_cfg_bool("raid_config", "ryou_access", default=False):
                            return _act("click:I_SELECT_RYOU_BUTTON")
                        return _rt_finish("not_open")
                    if self._rule_appears("I_GUILD_ORDERS_REWARDS") and hasattr(runner, "C_SELECT_FIRST_RYOU"):
                        return _act("click:C_SELECT_FIRST_RYOU")
                    if self._rule_appears("I_START_TOPPA_BUTTON"):
                        return _act("click:I_START_TOPPA_BUTTON")

                    # E) 次数 / 时间 / 动作预算上限检查（给安全返庭院预留步数与时间缓冲）
                    if self._rt_battles_fought >= lim_cnt:
                        return _rt_finish("ryou_limit_reached")
                    eff_rt_budget = min(lim_sec, max(60.0, self._effective_time_budget_s() - 20.0))
                    if (time.monotonic() - self._started_monotonic) >= eff_rt_budget:
                        return _rt_finish("ryou_time_limit" if self._rt_battles_settled > 0 else "time_budget_courtyard_return")
                    max_budget_rt = int(getattr(self, "_run_max_actions", 0) or 0)
                    used_steps_rt = int(getattr(self, "_predict_calls", 0) or 0)
                    if max_budget_rt > 0 and (max_budget_rt - used_steps_rt) <= 6:
                        return _rt_finish("ryou_budget_done" if self._rt_battles_settled > 0 else "ryou_budget_exhausted")

                    # F) 剩余击败次数检查（O_NUMBER == 0/6）
                    if _rt_read_zero_tickets():
                        return _rt_finish("ryou_tickets_exhausted" if self._rt_battles_settled > 0 else "cooldown")

                    # G) 锁阵容 / 解锁阵容配置对齐（general_battle_config.lock_team_enable）
                    if self._rt_lock_clicks < 2:
                        want_lock = self._oas_cfg_bool("general_battle_config", "lock_team_enable", default=None)
                        if want_lock is True and self._rule_appears("I_TOPPA_UNLOCK_TEAM") and not self._rule_appears("I_TOPPA_LOCK_TEAM"):
                            self._rt_lock_clicks += 1
                            return _act("click:I_TOPPA_UNLOCK_TEAM")
                        if want_lock is False and self._rule_appears("I_TOPPA_LOCK_TEAM") and not self._rule_appears("I_TOPPA_UNLOCK_TEAM"):
                            self._rt_lock_clicks += 1
                            return _act("click:I_TOPPA_LOCK_TEAM")

                    # H) 挑选可攻打的结界卡片（1..8），优先点击 OAS 实机验证的勋章带热点避免标题栏无响应
                    for idx_a in range(1, 9):
                        if idx_a in self._rt_failed_areas or idx_a in self._rt_skipped_areas:
                            continue
                        if self._rt_tried_areas.get(idx_a, 0) >= 2:
                            continue
                        if self._rule_appears(
                            f"I_AREA_{idx_a}_FINISHED",
                            f"I_AREA_{idx_a}_FINISHED_NEW",
                            f"I_AREA_{idx_a}_IS_FAILURE",
                            f"I_AREA_{idx_a}_IS_FAILURE_NEW",
                        ):
                            self._rt_tried_areas[idx_a] = 99
                            continue
                        try:
                            if hasattr(runner, "_area_finished") and callable(runner._area_finished) and runner._area_finished(idx_a - 1):
                                self._rt_tried_areas[idx_a] = 99
                                continue
                        except Exception:
                            pass
                        hotspot = (
                            560 + ((idx_a - 1) % 2) * 330,
                            205 + ((idx_a - 1) // 2) * 135,
                            145,
                            30,
                        )
                        rt_click_attr = f"C_RT_AREA_{idx_a}"
                        self._wq_ensure_click_rule(runner, rt_click_attr, hotspot)
                        if hasattr(runner, rt_click_attr):
                            self._rt_current_area = idx_a
                            self._rt_tried_areas[idx_a] = self._rt_tried_areas.get(idx_a, 0) + 1
                            return _act(f"click:{rt_click_attr}")
                        c_nm = f"C_AREA_{idx_a}"
                        if hasattr(runner, c_nm):
                            self._rt_current_area = idx_a
                            self._rt_tried_areas[idx_a] = self._rt_tried_areas.get(idx_a, 0) + 1
                            return _act(f"click:{c_nm}")

                    return _rt_finish("ryou_no_attackable_targets" if self._rt_battles_settled > 0 else "no_attackable_targets")

        if self.task == "VersionActivity":
            va_modes, va_card_limit, va_trial_limit, va_limit_sec = self._va_config(runner)
            va_info = self._va_analyze_frame(runner)
            va_page = va_info.get("page") or page

            # A) 若刚打完一场战斗落回版本活动界面，先结清本场战果并刷新剩余次数状态
            on_va_surface = va_page in (
                "page_version_activity_explore",
                "page_version_activity_event",
                "page_version_activity_map",
                "page_version_activity_trial",
                "page_version_activity_hub",
            )
            if on_va_surface and (
                (self._va_fire_clicked and (self._va_battle_entered_for_round or self._generic_battle_saw_settlement))
                or (not self._va_fire_clicked and self._generic_battle_saw_settlement)
            ):
                done_mode = self._va_fire_mode
                if done_mode is None:
                    done_mode = "prison_trial" if va_page == "page_version_activity_trial" else "card_realm"
                outcome_va = self._va_last_outcome
                self._va_fire_clicked = False
                self._va_fire_mode = None
                self._va_fire_clicked_at = 0.0
                self._va_fire_wait_polls = 0
                self._va_fire_inert_retries = 0
                self._va_battle_entered_for_round = False
                self._va_last_outcome = None
                self._va_map_go_clicked_at = 0.0
                self._va_map_go_waits = 0
                self._generic_battle_entered = False
                self._generic_battle_saw_settlement = False
                self._post_settlement_overlay_clicks = 0
                self._va_battles_settled += 1
                if done_mode == "card_realm":
                    self._va_card_battles_settled += 1
                elif done_mode == "prison_trial":
                    self._va_trial_battles_settled += 1
                self._emit(
                    type="version_activity_battle_done",
                    mode=done_mode,
                    outcome=outcome_va or "win",
                    card_battles_settled=self._va_card_battles_settled,
                    card_limit=va_card_limit,
                    trial_battles_settled=self._va_trial_battles_settled,
                    trial_limit=va_trial_limit,
                    battles_settled=self._va_battles_settled,
                )

            # B) 同步各玩法次数达成与剩余次数为 0 的终止状态
            if not va_modes:
                return _return_courtyard("version_activity_nothing_enabled")
            if self._va_card_battles_settled >= va_card_limit:
                self._va_done_modes.add("card_realm")
            if self._va_trial_battles_settled >= va_trial_limit:
                self._va_done_modes.add("prison_trial")
            if va_info.get("card_remaining") == 0:
                self._va_done_modes.add("card_realm")
            if va_info.get("trial_remaining") == 0:
                self._va_done_modes.add("prison_trial")

            def _va_active_mode() -> Optional[str]:
                for m in va_modes:
                    if m not in self._va_done_modes:
                        return m
                return None

            def _va_click_box(attr_name: str, box: tuple[int, int, int, int]) -> tuple[str, float, str]:
                lab = self._wq_ensure_click_rule(runner, attr_name, box)
                return _act(lab)

            # C) 危险购买 / 次数不足弹窗最高优先级安全拦截（绝不点击确定/购买）
            if va_info.get("purchase_or_insufficient"):
                cur_m = self._va_fire_mode or _va_active_mode()
                if cur_m:
                    self._va_done_modes.add(cur_m)
                self._va_fire_clicked = False
                self._va_fire_mode = None
                self._va_fire_wait_polls = 0
                c_box = va_info.get("cancel_box")
                if c_box is not None:
                    return _va_click_box("C_VA_CANCEL_PURCHASE", c_box)
                for cancel_btn in ("I_UI_CANCEL", "I_UI_BACK_RED", "I_RED_CLOSE"):
                    if self._rule_appears(cancel_btn):
                        return _act(f"click:{cancel_btn}")
                if va_page == "page_version_activity_event":
                    return _va_click_box("C_VA_EVENT_CLOSE", (1208, 78, 32, 30))
                if self._rule_appears("I_UI_BACK_YELLOW"):
                    return _act("click:I_UI_BACK_YELLOW")
                return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))

            # D) 全局时间预算 / 动作预算 / 全部玩法完成检查
            eff_va_budget = min(va_limit_sec, max(90.0, self._effective_time_budget_s() - 25.0))
            if (time.monotonic() - self._started_monotonic) >= eff_va_budget:
                return _return_courtyard(
                    "version_activity_time_limit" if self._va_battles_settled > 0 else "time_budget_courtyard_return"
                )
            max_budget_va = int(getattr(self, "_run_max_actions", 0) or 0)
            used_steps_va = int(getattr(self, "_predict_calls", 0) or 0)
            if max_budget_va > 0 and (max_budget_va - used_steps_va) <= 8:
                return _return_courtyard(
                    "version_activity_budget_done" if self._va_battles_settled > 0 else "version_activity_budget_exhausted"
                )

            active_mode = _va_active_mode()
            if active_mode is None:
                if va_page == "page_version_activity_event":
                    return _va_click_box("C_VA_EVENT_CLOSE", (1208, 78, 32, 30))
                if getattr(self, "_va_map_stuck_aborted", False) and self._va_card_battles_settled < va_card_limit:
                    return _return_courtyard("version_activity_map_stuck")
                return _return_courtyard(
                    "version_activity_completed" if self._va_battles_settled > 0 else "version_activity_no_attempts"
                )

            # E) 逐页确定性闭环导航与开战（庭院与町中右侧均存在「活动」总览入口，0-LLM 直接点击）
            if va_page in ("page_main", "page_town"):
                for act_icon in ("I_VA_COURTYARD_ACTIVITY", "I_VA_COURTYARD_ACTIVITY_RECENT", "I_ACT_LIST_EXPAND"):
                    if self._rule_appears(act_icon):
                        self._va_courtyard_scan_tries = 0
                        return _act(f"click:{act_icon}")
                if self._va_courtyard_scan_tries < 6:
                    self._va_courtyard_scan_tries += 1
                    dev_va = getattr(runner, "device", None)
                    if self._rule_appears("I_TOGGLE_BUTTON") and self._va_courtyard_scan_tries % 2 == 0:
                        return _act("click:I_TOGGLE_BUTTON")
                    if dev_va is not None and hasattr(dev_va, "swipe"):
                        try:
                            if self._va_courtyard_scan_tries <= 2:
                                dev_va.swipe((1203, 235), (1203, 471))
                            else:
                                dev_va.swipe((1203, 471), (1203, 235))
                        except Exception:
                            pass
                    return _wait("version_activity_scan_courtyard_bar", sleep_s=0.5)
                return _return_courtyard("version_activity_entry_not_found")

            if va_page == "page_act_list":
                if va_info.get("overview_has_version_banner"):
                    self._va_overview_swipes = 0
                    goto_box = va_info.get("overview_goto_box") or (1070, 632, 145, 46)
                    return _va_click_box("C_VA_GOTO_ACTIVITY", goto_box)
                row_box = va_info.get("overview_version_row_box")
                if row_box is not None:
                    self._va_overview_swipes = 0
                    return _va_click_box("C_VA_OVERVIEW_ROW", row_box)
                if self._va_overview_swipes < 5:
                    self._va_overview_swipes += 1
                    dev_va = getattr(runner, "device", None)
                    if dev_va is not None and hasattr(dev_va, "swipe"):
                        try:
                            if self._va_overview_swipes <= 2:
                                dev_va.swipe((115, 220), (115, 540))
                            else:
                                dev_va.swipe((115, 540), (115, 220))
                        except Exception:
                            pass
                    return _wait("version_activity_scan_overview_sidebar", sleep_s=0.5)
                return _return_courtyard("version_activity_not_open")

            if va_page == "page_version_activity_hub":
                for ov_btn in ("I_ACTIVITY_SIGNIN_CLOSE", "I_SKIP_BUTTON", "I_CONFIRM_SKIP"):
                    if self._rule_appears(ov_btn):
                        return _act(f"click:{ov_btn}")
                def _va_shrink_hub_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
                    bx, by, bw, bh = (int(v) for v in box)
                    # 竖排艺术字 OCR 框偏高（~190px），向中心偏上收紧热区避免点到外边缘空白处空点
                    px = min(bw // 4, 16) if bw > 36 else 0
                    py_top = min(bh // 6, 26) if bh > 80 else 0
                    py_bot = min(bh // 3, 55) if bh > 80 else 0
                    nw = max(16, bw - 2 * px)
                    nh = max(24, bh - py_top - py_bot)
                    return (bx + px, by + py_top, nw, nh)
                if active_mode == "card_realm":
                    raw_hub_box = va_info.get("hub_card_realm_box")
                    hub_box = _va_shrink_hub_box(raw_hub_box) if raw_hub_box is not None else (744, 180, 44, 96)
                    return _va_click_box("C_VA_HUB_CARD_REALM", hub_box)
                raw_trial_box = va_info.get("hub_prison_trial_box")
                trial_box = _va_shrink_hub_box(raw_trial_box) if raw_trial_box is not None else (122, 290, 42, 92)
                return _va_click_box("C_VA_HUB_PRISON_TRIAL", trial_box)

            if va_page == "page_version_activity_explore":
                safe_ev = va_info.get("safe_map_event_action")
                if isinstance(safe_ev, dict) and safe_ev.get("box"):
                    ev_sig = (str(safe_ev.get("kind") or ""), tuple(int(v) for v in safe_ev["box"]))
                    if last_changed is False and self._va_last_safe_event_sig == ev_sig:
                        self._va_safe_event_inert_clicks += 1
                    else:
                        self._va_safe_event_inert_clicks = 0
                    if self._va_safe_event_inert_clicks < 3:
                        self._va_last_safe_event_sig = ev_sig
                        return _va_click_box("C_VA_SAFE_MAP_EVENT", safe_ev["box"])
                else:
                    self._va_safe_event_inert_clicks = 0
                    self._va_last_safe_event_sig = None
                if active_mode != "card_realm":
                    self._va_fire_clicked = False
                    self._va_fire_mode = None
                    if self._rule_appears("I_UI_BACK_YELLOW"):
                        return _act("click:I_UI_BACK_YELLOW")
                    return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                if self._va_fire_clicked and not self._va_battle_entered_for_round:
                    elapsed_va = time.monotonic() - float(self._va_fire_clicked_at or 0.0)
                    if last_changed is not False and self._va_fire_wait_polls < 2 and elapsed_va < 4.0:
                        self._va_fire_wait_polls += 1
                        return _wait("version_activity_explore_battle_start_wait", sleep_s=0.8)
                    if self._va_fire_inert_retries < 3:
                        self._va_fire_inert_retries += 1
                        self._va_fire_clicked = False
                        self._va_fire_wait_polls = 0
                    else:
                        self._va_done_modes.add("card_realm")
                        self._va_fire_clicked = False
                        self._va_fire_mode = None
                        self._va_fire_inert_retries = 0
                        if _va_active_mode() is None:
                            return _return_courtyard(
                                "version_activity_completed" if self._va_battles_settled > 0 else "version_activity_no_attempts"
                            )
                        if self._rule_appears("I_UI_BACK_YELLOW"):
                            return _act("click:I_UI_BACK_YELLOW")
                        return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                ch_box = va_info.get("challenge_box") or (1130, 608, 92, 62)
                self._va_fire_clicked = True
                self._va_fire_mode = "card_realm"
                self._va_fire_clicked_at = time.monotonic()
                self._va_fire_wait_polls = 0
                self._va_battle_entered_for_round = False
                self._va_last_outcome = None
                return _va_click_box("C_VA_EXPLORE_BATTLE", ch_box)

            if va_page == "page_version_activity_map":
                safe_ev = va_info.get("safe_map_event_action")
                if isinstance(safe_ev, dict) and safe_ev.get("box"):
                    ev_sig = (str(safe_ev.get("kind") or ""), tuple(int(v) for v in safe_ev["box"]))
                    if last_changed is False and self._va_last_safe_event_sig == ev_sig:
                        self._va_safe_event_inert_clicks += 1
                    else:
                        self._va_safe_event_inert_clicks = 0
                    if self._va_safe_event_inert_clicks < 3:
                        self._va_last_safe_event_sig = ev_sig
                        self._va_map_go_clicked_at = 0.0
                        self._va_map_go_waits = 0
                        return _va_click_box("C_VA_SAFE_MAP_EVENT", safe_ev["box"])
                else:
                    self._va_safe_event_inert_clicks = 0
                    self._va_last_safe_event_sig = None
                if active_mode == "card_realm":
                    # 客户端偶发战后回地图卡在「第--层」白雾空棋盘（无六边形格子/无奖励预览，点「>>」完全无响应；
                    # 回归：2026-12-14 e997be43 仅打 3/100 场剩 297 次就误报 completed）。
                    # 先短等加载，若仍未渲染则退回活动主页（page_version_activity_hub）重新进入牌中幻境自愈刷新！
                    if va_info.get("map_unloaded"):
                        unloaded_waits = int(getattr(self, "_va_map_unloaded_waits", 0) or 0)
                        if unloaded_waits < 2:
                            self._va_map_unloaded_waits = unloaded_waits + 1
                            return _wait("version_activity_map_loading", sleep_s=0.8)
                        reenter_cnt = int(getattr(self, "_va_map_reenter_count", 0) or 0)
                        self._va_map_unloaded_waits = 0
                        self._va_map_go_inert = 0
                        self._va_map_go_clicked_at = 0.0
                        self._va_map_go_waits = 0
                        if reenter_cnt < 3:
                            self._va_map_reenter_count = reenter_cnt + 1
                            self._emit(
                                type="version_activity_map_reload",
                                reason="map_unloaded_placeholder",
                                attempt=self._va_map_reenter_count,
                                card_remaining=va_info.get("card_remaining"),
                            )
                            if self._rule_appears("I_UI_BACK_YELLOW"):
                                return _act("click:I_UI_BACK_YELLOW")
                            return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                        self._va_map_stuck_aborted = True
                        self._va_done_modes.add("card_realm")
                        self._emit(type="version_activity_mode_exhausted", mode="card_realm", reason="map_unloaded_stuck")
                        return _wait("version_activity_card_realm_exhausted", sleep_s=0.3)
                    self._va_map_unloaded_waits = 0
                    if (
                        self._va_map_go_clicked_at > 0
                        and (time.monotonic() - self._va_map_go_clicked_at) < 3.5
                        and last_changed is not False
                        and self._va_map_go_waits < 3
                    ):
                        self._va_map_go_waits += 1
                        return _wait("version_activity_map_walk_wait", sleep_s=0.7)
                    # 连续点「>>」仍停留地图、始终进不了牌中幻境事件页：
                    # 若仍有剩余次数且尚未重进刷新，先退回活动主页重进刷新地图自愈，绝不直接伪报 completed！
                    go_inert = int(getattr(self, "_va_map_go_inert", 0) or 0)
                    if go_inert >= 4:
                        reenter_cnt = int(getattr(self, "_va_map_reenter_count", 0) or 0)
                        self._va_map_go_inert = 0
                        self._va_map_go_clicked_at = 0.0
                        self._va_map_go_waits = 0
                        if va_info.get("card_remaining") != 0 and reenter_cnt < 3:
                            self._va_map_reenter_count = reenter_cnt + 1
                            self._emit(
                                type="version_activity_map_reload",
                                reason="map_go_inert_reload",
                                attempt=self._va_map_reenter_count,
                                card_remaining=va_info.get("card_remaining"),
                            )
                            if self._rule_appears("I_UI_BACK_YELLOW"):
                                return _act("click:I_UI_BACK_YELLOW")
                            return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                        if va_info.get("card_remaining") != 0:
                            self._va_map_stuck_aborted = True
                        self._va_done_modes.add("card_realm")
                        self._emit(type="version_activity_mode_exhausted", mode="card_realm", reason="map_go_no_event")
                        return _wait("version_activity_card_realm_exhausted", sleep_s=0.3)
                    self._va_map_go_inert = go_inert + 1
                    self._va_map_go_clicked_at = time.monotonic()
                    self._va_map_go_waits = 0
                    row1_y = int(va_info.get("map_card_row_y") or 130)
                    return _va_click_box("C_VA_MAP_CARD_REALM_GO", (238, max(95, row1_y - 13), 28, 28))
                # 牌中幻境已完成或仅选罪狱试炼时，直接从地图左上第二行「>>」跳转罪狱试炼
                row2_y = int(va_info.get("map_trial_row_y") or 214)
                return _va_click_box("C_VA_MAP_PRISON_TRIAL_GO", (238, max(175, row2_y - 13), 28, 28))

            if va_page == "page_version_activity_event":
                self._va_map_go_clicked_at = 0.0
                self._va_map_go_waits = 0
                self._va_map_go_inert = 0
                self._va_map_unloaded_waits = 0
                self._va_map_reenter_count = 0
                if active_mode != "card_realm":
                    self._va_fire_clicked = False
                    self._va_fire_mode = None
                    return _va_click_box("C_VA_EVENT_CLOSE", (1208, 78, 32, 30))
                if self._va_fire_clicked and not self._va_battle_entered_for_round:
                    elapsed_va = time.monotonic() - float(self._va_fire_clicked_at or 0.0)
                    if last_changed is not False and self._va_fire_wait_polls < 2 and elapsed_va < 4.0:
                        self._va_fire_wait_polls += 1
                        return _wait("version_activity_event_battle_start_wait", sleep_s=0.8)
                    if self._va_fire_inert_retries < 3:
                        self._va_fire_inert_retries += 1
                        self._va_fire_clicked = False
                        self._va_fire_wait_polls = 0
                    else:
                        self._va_done_modes.add("card_realm")
                        self._va_fire_clicked = False
                        self._va_fire_mode = None
                        self._va_fire_inert_retries = 0
                        return _va_click_box("C_VA_EVENT_CLOSE", (1208, 78, 32, 30))
                ch_box = va_info.get("challenge_box") or (1112, 542, 102, 60)
                self._va_fire_clicked = True
                self._va_fire_mode = "card_realm"
                self._va_fire_clicked_at = time.monotonic()
                self._va_fire_wait_polls = 0
                self._va_battle_entered_for_round = False
                self._va_last_outcome = None
                return _va_click_box("C_VA_EVENT_CHALLENGE", ch_box)

            if va_page == "page_version_activity_trial":
                safe_ev_tr = va_info.get("safe_map_event_action")
                if isinstance(safe_ev_tr, dict) and safe_ev_tr.get("box"):
                    ev_sig = (str(safe_ev_tr.get("kind") or ""), tuple(int(v) for v in safe_ev_tr["box"]))
                    if last_changed is False and self._va_last_safe_event_sig == ev_sig:
                        self._va_safe_event_inert_clicks += 1
                    else:
                        self._va_safe_event_inert_clicks = 0
                    if self._va_safe_event_inert_clicks < 3:
                        self._va_last_safe_event_sig = ev_sig
                        return _va_click_box("C_VA_SAFE_MAP_EVENT", safe_ev_tr["box"])
                else:
                    self._va_safe_event_inert_clicks = 0
                    self._va_last_safe_event_sig = None
                if active_mode != "prison_trial":
                    self._va_fire_clicked = False
                    self._va_fire_mode = None
                    if self._rule_appears("I_UI_BACK_YELLOW"):
                        return _act("click:I_UI_BACK_YELLOW")
                    return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                if self._va_fire_clicked and not self._va_battle_entered_for_round:
                    elapsed_va = time.monotonic() - float(self._va_fire_clicked_at or 0.0)
                    if last_changed is not False and self._va_fire_wait_polls < 2 and elapsed_va < 4.0:
                        self._va_fire_wait_polls += 1
                        return _wait("version_activity_trial_battle_start_wait", sleep_s=0.8)
                    if self._va_fire_inert_retries < 3:
                        self._va_fire_inert_retries += 1
                        self._va_fire_clicked = False
                        self._va_fire_wait_polls = 0
                    else:
                        self._va_done_modes.add("prison_trial")
                        self._va_fire_clicked = False
                        self._va_fire_mode = None
                        self._va_fire_inert_retries = 0
                        if _va_active_mode() is None:
                            return _return_courtyard(
                                "version_activity_completed" if self._va_battles_settled > 0 else "version_activity_no_attempts"
                            )
                        if self._rule_appears("I_UI_BACK_YELLOW"):
                            return _act("click:I_UI_BACK_YELLOW")
                        return _va_click_box("C_VA_TOPLEFT_BACK", (18, 16, 47, 46))
                ch_box = va_info.get("challenge_box") or (1125, 595, 102, 56)
                self._va_fire_clicked = True
                self._va_fire_mode = "prison_trial"
                self._va_fire_clicked_at = time.monotonic()
                self._va_fire_wait_polls = 0
                self._va_battle_entered_for_round = False
                self._va_last_outcome = None
                return _va_click_box("C_VA_TRIAL_CHALLENGE", ch_box)

            # F) 过渡帧 / 非战斗事件弹窗 / 签到弹窗安全处理
            safe_ev_any = va_info.get("safe_map_event_action")
            if isinstance(safe_ev_any, dict) and safe_ev_any.get("box"):
                return _va_click_box("C_VA_SAFE_MAP_EVENT", safe_ev_any["box"])
            for ov_btn in ("I_ACTIVITY_SIGNIN_CLOSE", "I_SKIP_BUTTON", "I_CONFIRM_SKIP"):
                if self._rule_appears(ov_btn):
                    return _act(f"click:{ov_btn}")
            if self._va_fire_clicked or (
                self._va_map_go_clicked_at > 0 and (time.monotonic() - self._va_map_go_clicked_at) < 4.0
            ):
                return _wait("version_activity_transition_wait", sleep_s=0.6)

        return None

    @staticmethod
    def _is_demon_encounter_open_window(now: Optional[datetime] = None) -> bool:
        """与 OAS DemonEncounter/script_task.py:check_time 对齐的逢魔之时开放时间窗（17:00-23:00）。"""
        cur = now if now is not None else datetime.now()
        return 17 <= cur.hour < 23

    @staticmethod
    def _is_hunt_open_window(now: Optional[datetime] = None) -> bool:
        """与 OAS Hunt/script_task.py:check_datetime 对齐的狩猎战开放时间窗检查。"""
        cur = now if now is not None else datetime.now()
        wd = cur.weekday()
        t = cur.time()
        if 0 <= wd <= 3:
            return dt_time(6, 0) <= t <= dt_time(23, 0)
        return dt_time(17, 0) <= t <= dt_time(23, 0)

    @staticmethod
    def _is_duel_open_window(now: Optional[datetime] = None) -> bool:
        """与 OAS Duel/script_task.py 对齐的斗技开放时间窗检查（12:00-23:00）。"""
        cur = now if now is not None else datetime.now()
        t = cur.time()
        return dt_time(12, 0) <= t < dt_time(23, 0)

    @staticmethod
    def _is_draft_duel_open_window(now: Optional[datetime] = None) -> bool:
        """与游戏内协同对弈公告对齐的开放时间窗检查（周一~周五 10:00-23:00，周六~周日 8:00-23:00）。"""
        cur = now if now is not None else datetime.now()
        wd = cur.weekday()
        t = cur.time()
        if wd <= 4:
            return dt_time(10, 0) <= t < dt_time(23, 0)
        return dt_time(8, 0) <= t < dt_time(23, 0)

    def _handle_wanted_invite_if_open(self) -> bool:
        """若当前实机画面叠有「协助悬赏封印」浮窗，按 OAS 策略（默认接受）立即接取并刷新帧。"""
        runner = getattr(self.live, "runner", None) if self.live is not None else None
        dev = getattr(runner, "device", None) if runner is not None else None
        img = getattr(dev, "image", None) if dev is not None else None
        if img is None:
            return False
        try:
            from standalone.wanted_invite import detect_wanted_invite, handle_wanted_invite
            wi = detect_wanted_invite(img, input_color="rgb", profile=self.config_name or "tomoe1")
            if not wi.get("present"):
                return False
            click_fn = getattr(dev, "click", None) or getattr(dev, "tap", None)
            shot_fn = getattr(dev, "screenshot", None)
            if not callable(click_fn) or not callable(shot_fn):
                return False
            prev_guard = getattr(dev, "_handling_invitation", False)
            try:
                setattr(dev, "_handling_invitation", True)
                res = handle_wanted_invite(
                    screenshot_fn=shot_fn,
                    tap_fn=lambda x, y: click_fn(int(x), int(y)),
                    initial_image=img,
                    input_color="rgb",
                    profile=self.config_name or "tomoe1",
                    stable_frames=2,
                )
            finally:
                try:
                    setattr(dev, "_handling_invitation", prev_guard)
                except Exception:
                    pass
            if res.get("handled"):
                if hasattr(runner, "screenshot"):
                    try:
                        runner.screenshot()
                    except Exception:
                        pass
                return True
        except Exception:
            return False
        return False

    def predict_with_backoff(self, state, threshold: float = 0.7):
        """三级混合推理入口：战斗准备/结算与任务闭环 -> 小模型（Liquid CfC / PolicyModel） -> OAS 引导大模型带教 -> 安全弃权。"""
        self._commit_pending_if_verified(state)
        if not is_task_allowed(self.task, self.oas_repo):
            return None, 0.0, "abstain"
        if self._handle_wanted_invite_if_open():
            if self.live is not None and hasattr(self.live, "_identify_page"):
                try:
                    refreshed = self.live._identify_page(settled=False)
                    if refreshed:
                        state.page = refreshed
                except Exception:
                    pass

        self._predict_calls = int(getattr(self, "_predict_calls", 0) or 0) + 1
        page = getattr(state, "page", None)
        # 跨任务网络重连/周三维护「正在连接......」浮层保护：
        # 浮层存在时游戏点击全部无效，若直接放行会原地连点 10 次撞 CIRCUIT_BREAKER（回归：3c19b7fe）。
        # 改为耐心等待恢复；若持续超时（~30s，典型为停服维护或断网），则以 network_connecting_timeout 安全停机。
        if self._network_connecting_overlay_visible():
            self._net_connect_waits = int(getattr(self, "_net_connect_waits", 0) or 0) + 1
            self._reset_device_stuck_timer()
            if self.task == "DailyTrifles" and self.live is not None:
                try:
                    setattr(self.live, "_dt_wait_main", 0)
                except Exception:
                    pass
            max_waits = max(1, int(getattr(self, "_net_connect_max_waits", 16) or 16))
            if self._net_connect_waits >= max_waits:
                self._net_connect_timed_out = True
                self._emit(
                    type="network_connecting_timeout",
                    task=self.task,
                    page=page,
                    waits=self._net_connect_waits,
                    max_waits=max_waits,
                )
                return None, 1.0, "cooldown_exhausted"
            sleep_s = float(getattr(self, "_net_connect_sleep_s", 1.5) or 0.0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            self._emit(
                type="network_connecting_wait",
                task=self.task,
                page=page,
                waits=self._net_connect_waits,
                max_waits=max_waits,
            )
            return None, 1.0, "cooldown_exhausted"
        if getattr(self, "_net_connect_waits", 0):
            self._net_connect_waits = 0
        self._confirm_oas_page_progress(page, last_changed=getattr(state, "last_changed", None))
        if (
            self.task == "AreaBoss"
            and self._ab.entered_area_boss
            and not self._ab.in_active_fight
            and getattr(state, "prev_target", None) in ("RES_FIRE", "I_FIRE", "GI_FIRE")
            and page in ("page_battle_prepare", "page_battle", "page_battle_result", "page_reward")
        ):
            self._ab.in_active_fight = True
        battle_action = self._handle_battle_phase(page)
        if battle_action is not None:
            return battle_action

        # 跨任务庭院镜头自愈：若前序任务误点阴阳师导致庭院放大右移并弹出「切换皮肤/观察/替换/姿度配饰」菜单
        # （导致左侧「探索」「封」移出画面，回归：62ee854d），轻点左上方安全空白天空立即收起菜单并复位广角镜头。
        if (
            page == "page_main"
            and not self._cr.pending
            and not self._any_battle_or_settlement_visible()
            and self._courtyard_character_menu_visible()
            and self.live is not None
            and getattr(self.live, "runner", None) is not None
        ):
            runner_cm = self.live.runner
            if not hasattr(runner_cm, "C_MAIN_DISMISS_CHAR_MENU"):
                from module.atom.click import RuleClick
                setattr(
                    runner_cm,
                    "C_MAIN_DISMISS_CHAR_MENU",
                    RuleClick(
                        roi_front=(320, 175, 110, 75),
                        roi_back=(320, 175, 110, 75),
                        name="main_dismiss_char_menu",
                    ),
                )
            lab = "click:C_MAIN_DISMISS_CHAR_MENU"
            self._unban_labels(lab)
            self._clear_device_click_history()
            self._recent_actions.append(lab)
            return lab, 0.96, "stray_courtyard_char_menu_dismiss"

        stray_exp_action = self._stray_exp_chapter_escape_action(page)
        if stray_exp_action is not None:
            return stray_exp_action

        # 跨任务通用自愈：检测到旧队伍冲突弹窗「检测到您已经在队伍中了，请选择返回旧队伍还是退出当前队伍。」
        # （例如前序协同对弈暂离或协战残留组队状态，导致英杰试炼/版本活动/突破/秘闻/鬼王等点挑战被拦截）
        # 优先点击右侧黄色「退出」解除旧队伍并重置挑战连点状态，严禁点「返回队伍」或放任触发 hero_test_fire_blocked / circuit_breaker（回归：dfc3796e / 7fe50874）。
        if (
            not self._cr.pending
            and self.live is not None
            and getattr(self.live, "runner", None) is not None
            and not self._any_battle_or_settlement_visible()
            and page not in ("page_main", "page_battle", "page_battle_result", "page_reward")
            and (
                getattr(state, "last_changed", None) is False
                or page is None
                or page in (
                    "page_hero_mode",
                    "page_version_activity_explore",
                    "page_version_activity_event",
                    "page_version_activity_trial",
                    "page_area_boss",
                    "page_realm_raid",
                    "page_ryou_toppa",
                    "page_secret",
                    "page_goryou_realm",
                    "page_soul_zones",
                    "page_orochi",
                    "page_exploration",
                )
                or bool(getattr(self, "_ht_fire_clicked", False))
                or int(getattr(self, "_predict_calls", 0) or 0) <= 3
            )
        ):
            team_exit_lab = self._already_in_team_exit_action(getattr(self.live, "runner", None), page)
            if team_exit_lab:
                self._ht_fire_clicked = False
                self._ht_fire_clicked_at = 0.0
                self._ht_fire_wait_polls = 0
                self._ht_fire_inert_retries = 0
                if hasattr(self, "_rr_fire_unchanged"):
                    self._rr_fire_unchanged = 0
                if hasattr(self, "_rt_fire_unchanged"):
                    self._rt_fire_unchanged = 0
                self._unban_labels(team_exit_lab)
                self._clear_device_click_history()
                self._recent_actions.append(team_exit_lab)
                return team_exit_lab, 0.96, "already_in_team_exit"

        # 跨任务通用自愈：检测到资源扩展包下载弹窗（如「「式神音频」扩展包下载」，回归：6f0f5af5 / 2532af3c / 6d815dbb）
        # 先勾选一次「30天内不再提醒」再点左侧红色「取消」，严禁点右侧黄色「下载」或被弹窗遮挡连续触发 circuit_breaker。
        if (
            not self._cr.pending
            and self.live is not None
            and getattr(self.live, "runner", None) is not None
            and not self._any_battle_or_settlement_visible()
            and page not in ("page_battle", "page_battle_result", "page_reward")
            and (
                getattr(state, "last_changed", None) is False
                or bool(getattr(self, "_expansion_pack_cancel_pending", False))
                or page in ("page_shikigami_records", None)
                or int(getattr(self, "_predict_calls", 0) or 0) <= 3
            )
        ):
            exp_pack_lab = self._expansion_pack_download_action(getattr(self.live, "runner", None), page)
            if exp_pack_lab:
                self._unban_labels(exp_pack_lab)
                self._clear_device_click_history()
                self._recent_actions.append(exp_pack_lab)
                return exp_pack_lab, 0.96, "expansion_pack_download_dismiss"

        if self.task == "AreaBoss":
            # 若刚在 _handle_battle_phase 轮询后落回鬼王页，刷新当前真实页面再跑闭环状态机
            if page in ("page_battle", None) and self.live is not None and hasattr(self.live, "_identify_page"):
                try:
                    refreshed = self.live._identify_page(settled=False)
                    if refreshed:
                        page = refreshed
                except Exception:
                    pass
            ab_action = self._handle_area_boss_lifecycle(state, page)
            if ab_action is not None:
                return ab_action

        if self._cr.pending:
            cr_action = self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))
            if cr_action is not None:
                if cr_action[0] is None and cr_action[2] in ("courtyard_return_wait_stop", "courtyard_return_wait_transition"):
                    if cr_action[2] == "courtyard_return_wait_stop" and self.task == "DailyTrifles" and self.live is not None and self._dt_all_succeeded:
                        setattr(self.live, "_dt_courtyard_done", True)
                    return None, 1.0, "cooldown_exhausted"
                return cr_action

        # 通用常规任务进度追踪与安全返庭院熔断（覆盖战后结算落回非战斗页、以及长耗时前提前安全回庭院）
        if self.task != "AreaBoss":
            battle_pages = ("page_battle_prepare", "page_battle_team", "page_battle", "page_battle_result", "page_reward")
            if page and page != "page_main" and page not in battle_pages:
                self._inner_non_main_steps += 1
                if page in self._get_target_pages():
                    self._visited_target_page = True
                    self._target_page_steps += 1
            if (
                self.task == "Hunt"
                and page in ("page_hunt_kirin", "page_hunt")
                and self._rule_appears("I_KIRIN_END")
            ):
                self._latch_generic_courtyard_return(page, "kirin_already_defeated", hook_name="_queue_progress_stop")
                cr_action = self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))
                if cr_action is not None:
                    return cr_action
            post_battle_ready = (
                page is not None
                or self._rule_appears(
                    "I_UI_BACK_BLUE",
                    "I_UI_BACK_YELLOW",
                    "I_UI_BACK_RED",
                    "I_UI_BACK_CIRCLE",
                    "I_BACK_BLUE",
                    "I_EXPLORATION_TO_MAIN",
                    "I_TOWN_GOTO_MAIN",
                )
            )
            if (
                self._generic_battle_saw_settlement
                and self.task not in ("DraftDuel", "Secret", "WantedQuests", "RyouToppa", "HeroTest", "Exploration", "RealmRaid", "VersionActivity", "GoryouRealm")
                and page not in battle_pages
                and post_battle_ready
                and not self._any_battle_or_settlement_visible()
            ):
                self._latch_generic_courtyard_return(page, "battle_settled", hook_name="_queue_progress_stop")
                cr_action = self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))
                if cr_action is not None:
                    return cr_action
            has_real_device = (
                self.live is not None
                and getattr(getattr(self.live, "runner", None), "device", None) is not None
            )
            effective_budget_s = self._effective_time_budget_s()
            in_active_battle = (
                page in battle_pages
                or self._any_battle_or_settlement_visible()
                or self._rule_appears("I_BATTLE_INFO")
            )
            if (
                has_real_device
                and (not in_active_battle or self.task == "Chess")
                and (time.monotonic() - self._started_monotonic) >= effective_budget_s
            ):
                self._latch_generic_courtyard_return(page, "time_budget_courtyard_return", hook_name="_queue_progress_stop")
                cr_action = self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))
                if cr_action is not None:
                    return cr_action

        # 跨任务开局/中途自愈：若前一任务异常残留「确认退出协同对弈? -> 暂离」弹窗，直接点暂离脱困，绝不卡死后续任务
        if (
            self.task != "DraftDuel"
            and page is None
            and not self._any_battle_or_settlement_visible()
            and self.live is not None
            and self._draft_temp_leave_appears(getattr(self.live, "runner", None))
        ):
            lab = "click:I_DRAFT_TEMP_LEAVE"
            self._unban_labels(lab)
            self._clear_device_click_history()
            self._recent_actions.append(lab)
            return lab, 0.96, "stray_draft_duel_dismiss"

        # 跨任务开局/中途自愈：若误点庭院左上角头像打开了「设置」浮窗（底部卷轴仍可见导致误判 page_main），
        # 直接点击设置右上角红叉 I_UI_BACK_RED 关闭，杜绝在设置页无限 teacher_abstain 卡死（回归：fe862b91）。
        if (
            page in ("page_main", None)
            and not self._any_battle_or_settlement_visible()
            and self._settings_overlay_visible()
        ):
            lab = "click:I_UI_BACK_RED"
            self._unban_labels(lab)
            self._clear_device_click_history()
            self._recent_actions.append(lab)
            return lab, 0.96, "stray_settings_overlay_dismiss"

        oas_action = self._handle_task_oas_lifecycle(state, page)
        if oas_action is not None:
            return oas_action

        # 百鬼夜行完整闭环（OAS script_task.py：选鬼王 C_HSELECT_2 -> 开始 I_HSTART -> 撒豆/等结束 I_HEND -> 关窗回庭院）
        if self.task == "Hyakkiyakou" and self.live is not None and getattr(self.live, "runner", None) is not None:
            if self._rule_appears("I_HEND"):
                self._hya_finished_round = True
                lab = "click:I_HEND"
                self._unban_labels(lab)
                self._clear_device_click_history()
                self._recent_actions.append(lab)
                return lab, 0.96, "oas_modal_action"
            if getattr(self, "_hya_finished_round", False) and (
                self._rule_appears("I_HCLOSE_RED", "I_HACCESS") or page in ("page_town", "page_main")
            ):
                self._latch_generic_courtyard_return(page, "hyakkiyakou_round_done", hook_name="_queue_progress_stop")
                cr_action = self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))
                if cr_action is not None:
                    return cr_action
            if self._rule_appears("I_HSTART"):
                if not self._rule_appears("I_HSELECTED") and not getattr(self, "_hya_selected_boss", False):
                    self._hya_selected_boss = True
                    lab = "click:C_HSELECT_2"
                    self._unban_labels(lab)
                    self._clear_device_click_history()
                    self._recent_actions.append(lab)
                    return lab, 0.96, "oas_modal_action"
                self._hya_started_round = True
                lab = "click:I_HSTART"
                self._unban_labels(lab)
                self._clear_device_click_history()
                self._recent_actions.append(lab)
                return lab, 0.96, "oas_modal_action"
            if getattr(self, "_hya_started_round", False) and not getattr(self, "_hya_finished_round", False):
                # 百鬼撒豆行进中：在中间区域轻点撒豆直至出现 I_HEND 结算
                if page is None and not self._rule_appears("I_HACCESS", "I_HCLOSE_RED", "I_TOWN_GOTO_MAIN"):
                    lab = "click:C_HSELECT_2"
                    self._unban_labels(lab)
                    self._clear_device_click_history()
                    self._recent_actions.append(lab)
                    return lab, 0.94, "oas_modal_action"

        # 个人突破（RealmRaid）多场连打闭环：对齐 OAS raid_config（number_attack / number_base / order_attack / when_attack_fail / three_refresh）
        if self.task == "RealmRaid" and page != "page_realm_raid":
            self._rr_fire_unchanged = 0
            if page != "page_main":
                self._rr_main_pan_waits = 0
            # 确定性入口导航（庭院 -> 探索 -> 结界突破），避免起手走慢速 LLM 决策与超时回退
            if not self._any_battle_or_settlement_visible():
                if page == "page_main":
                    for nav_exp in ("I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"):
                        if self._rule_appears(nav_exp):
                            self._rr_main_pan_waits = 0
                            lab = f"click:{nav_exp}"
                            self._unban_labels(lab)
                            self._recent_actions.append(lab)
                            return lab, 0.96, "oas_modal_action"
                    # 刚点击庭院「探索」灯笼（changed=True），过场镜头平移约 1.2~1.5s 期间 settle 可能在灯笼移出画面后
                    # 仍回报 page_main；若此时探索大地图已出现则直点结界突破，否则短等一拍避免白白触发 60~115s LLM 超时
                    # （回归：dc99dc4b / e9fa17e8 / 2fa86258）。
                    for nav_rr in ("I_EXPLORATION_GOTO_REALM_RAID", "PAGE_EXPLORATION_GOTO_REALM_RAID"):
                        if self._rule_appears(nav_rr):
                            self._rr_main_pan_waits = 0
                            lab = f"click:{nav_rr}"
                            self._unban_labels(lab)
                            self._recent_actions.append(lab)
                            return lab, 0.96, "oas_modal_action"
                    if (
                        self._recent_actions
                        and self._recent_actions[-1] in ("click:I_MAIN_GOTO_EXPLORATION", "click:PAGE_MAIN_GOTO_EXPLORATION")
                        and getattr(state, "last_changed", None) is True
                        and int(getattr(self, "_rr_main_pan_waits", 0) or 0) < 2
                    ):
                        self._rr_main_pan_waits = int(getattr(self, "_rr_main_pan_waits", 0) or 0) + 1
                        time.sleep(0.45)
                        return None, 1.0, "cooldown_exhausted"
                if page == "page_exploration":
                    for nav_rr in ("I_EXPLORATION_GOTO_REALM_RAID", "PAGE_EXPLORATION_GOTO_REALM_RAID"):
                        if self._rule_appears(nav_rr):
                            lab = f"click:{nav_rr}"
                            self._unban_labels(lab)
                            self._recent_actions.append(lab)
                            return lab, 0.96, "oas_modal_action"
        if self.task == "RealmRaid" and page == "page_realm_raid" and self.live is not None and getattr(self.live, "runner", None) is not None:
            runner_rr = getattr(self.live, "runner", None)
            dev_rr = getattr(runner_rr, "device", None)

            def _rr_finish(reason_code: str):
                self._latch_generic_courtyard_return(page, reason_code, hook_name="_queue_progress_stop")
                return self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))

            def _rr_finish_no_ticket(ev_name: str):
                if int(getattr(self, "_rr_battles_settled", 0) or 0) > 0:
                    return _rr_finish("realm_raid_tickets_exhausted")
                try:
                    setattr(self.live, "_rr_no_target", True)
                    st_rr = getattr(self.live, "stats", None)
                    if isinstance(st_rr, dict):
                        st_rr["ticket_insufficient"] = 1
                except Exception:
                    pass
                self._emit(type="account_block", task=self.task, page=page, event=ev_name)
                self._latch_generic_courtyard_return(page, "ticket_insufficient", hook_name="_queue_progress_stop")
                return self._drive_generic_courtyard_return(page, last_changed=getattr(state, "last_changed", None))

            # 读取 OAS raid_config（无 config 时保持安全默认值，兼容单测）
            rr_cfg = getattr(getattr(getattr(runner_rr, "config", None), "realm_raid", None), "raid_config", None)
            try:
                rr_num_attack = max(1, min(30, int(getattr(rr_cfg, "number_attack", 30) or 30)))
            except (TypeError, ValueError):
                rr_num_attack = 30
            try:
                rr_num_base = max(0, min(30, int(getattr(rr_cfg, "number_base", 0) or 0)))
            except (TypeError, ValueError):
                rr_num_base = 0
            rr_three_refresh = bool(getattr(rr_cfg, "three_refresh", False))
            rr_exit_four = bool(getattr(rr_cfg, "exit_four", False))
            rr_when_fail_raw = getattr(rr_cfg, "when_attack_fail", "Refresh")
            rr_when_fail = str(getattr(rr_when_fail_raw, "value", rr_when_fail_raw) or "Refresh").strip().lower()
            rr_order_raw = str(getattr(rr_cfg, "order_attack", "") or "").strip()

            # 0) 刚完成一场突破返回个人突破页：更新连打计数，按配置处理战败策略
            if getattr(self, "_rr_battle_entered_for_target", False):
                self._rr_battle_entered_for_target = False
                self._rr_pending_target_index = None
                self._rr_reset_exit_four(clear_target=True)
                self._rr_battles_fought = int(getattr(self, "_rr_battles_fought", 0) or 0) + 1
                self._rr_battles_settled = int(getattr(self, "_rr_battles_settled", 0) or 0) + 1
                last_lost = getattr(self, "_rr_last_outcome", None) == "lose"
                if not last_lost:
                    self._rr_battles_won = int(getattr(self, "_rr_battles_won", 0) or 0) + 1
                self._rr_last_outcome = None
                self._rr_fire_unchanged = 0
                self._rr_no_medal_polls = 0
                self._emit(
                    type="realm_raid_battle_done",
                    fought=self._rr_battles_fought,
                    settled=self._rr_battles_settled,
                    won=int(getattr(self, "_rr_battles_won", 0) or 0),
                    last_lost=last_lost,
                )
                if last_lost:
                    if rr_when_fail == "exit":
                        cr_rr = _rr_finish("realm_raid_defeat_exit")
                        if cr_rr is not None:
                            return cr_rr
                    elif rr_when_fail == "refresh":
                        self._rr_refresh_pending = True

            # 0b) 3/6/9 胜达摩/结界奖励浮层优先领取
            if self._rule_appears("I_SOUL_RAID"):
                lab = "click:I_SOUL_RAID"
                self._unban_labels(lab)
                self._clear_device_click_history()
                self._recent_actions.append(lab)
                return lab, 0.96, "oas_modal_action"

            # 0c) 刷新确认弹窗：若本轮主动发起刷新则确认，否则取消保留 8/9 进度
            if self._rule_appears("I_FRESH_ENSURE", "I_EXIT_ENSURE", "I_EXIT_ENSURE_NEW"):
                if getattr(self, "_rr_refresh_pending", False) and self._rule_appears("I_FRESH_ENSURE"):
                    self._rr_refresh_pending = False
                    lab = "click:I_FRESH_ENSURE"
                    self._unban_labels(lab)
                    self._clear_device_click_history()
                    self._recent_actions.append(lab)
                    return lab, 0.96, "oas_modal_action"
                cancel_fn = getattr(self.live, "_cancel_battle_exit_dialog", None)
                if callable(cancel_fn):
                    try:
                        cancel_fn(reason="realm_raid_cancel_refresh")
                        if hasattr(runner_rr, "screenshot"):
                            runner_rr.screenshot()
                    except Exception:
                        pass

            def _rr_read_tickets() -> tuple[Optional[int], Optional[int]]:
                img_rr = getattr(dev_rr, "image", None)
                if img_rr is None:
                    return None, None
                o_num = getattr(runner_rr, "O_NUMBER", None)
                if o_num is None:
                    try:
                        from tasks.RealmRaid.assets import RealmRaidAssets as _RRA
                        o_num = getattr(_RRA, "O_NUMBER", None)
                    except Exception:
                        o_num = None
                if o_num is None or not hasattr(o_num, "ocr"):
                    return None, None
                try:
                    cu, res_n, total_n = o_num.ocr(img_rr)
                    if total_n >= 10 and (cu + res_n) == total_n:
                        if cu == 0:
                            if (
                                self._rr_zero_ticket_polls == 0
                                and hasattr(img_rr, "ndim")
                                and hasattr(runner_rr, "screenshot")
                                and callable(runner_rr.screenshot)
                            ):
                                self._rr_zero_ticket_polls = 1
                                time.sleep(0.35)
                                try:
                                    runner_rr.screenshot()
                                    img_re = getattr(dev_rr, "image", None)
                                    if img_re is not None:
                                        cu2, res2, tot2 = o_num.ocr(img_re)
                                        if tot2 >= 10 and (cu2 + res2) == tot2:
                                            if cu2 > 0:
                                                self._rr_zero_ticket_polls = 0
                                                return int(cu2), int(tot2)
                                        else:
                                            self._rr_zero_ticket_polls = 0
                                            return None, None
                                except Exception:
                                    pass
                            self._rr_zero_ticket_polls += 1
                            return 0, int(total_n)
                        self._rr_zero_ticket_polls = 0
                        return int(cu), int(total_n)
                    self._rr_zero_ticket_polls = 0
                except Exception:
                    pass
                return None, None

            # 1) 突破券余量、保底线与次数上限检查（对齐 OAS RealmRaid/script_task.py:check_ticket）
            rr_cu, rr_tot = _rr_read_tickets()
            rr_settled = int(getattr(self, "_rr_battles_settled", 0) or 0)
            if rr_cu is not None and rr_tot is not None:
                if getattr(self, "_rr_init_tickets", None) is None:
                    self._rr_init_tickets = rr_cu
                if rr_cu == 0:
                    cr_rr = _rr_finish_no_ticket("realm_raid_zero_tickets")
                    if cr_rr is not None:
                        return cr_rr
                if rr_num_base > 0 and rr_cu <= rr_num_base:
                    cr_rr = _rr_finish("realm_raid_limit_reached") if rr_settled > 0 else _rr_finish_no_ticket("realm_raid_below_base")
                    if cr_rr is not None:
                        return cr_rr
                if (int(self._rr_init_tickets) - rr_cu) >= rr_num_attack:
                    cr_rr = _rr_finish("realm_raid_limit_reached")
                    if cr_rr is not None:
                        return cr_rr

            if rr_settled >= rr_num_attack:
                cr_rr = _rr_finish("realm_raid_limit_reached")
                if cr_rr is not None:
                    return cr_rr

            # 1b) 时间与步数预算保护（在安全非战斗页提前返庭院，不触发 worker_timeout / budget_exhausted）
            eff_rr_budget = max(90.0, self._effective_time_budget_s() - 30.0)
            if (time.monotonic() - self._started_monotonic) >= eff_rr_budget:
                cr_rr = _rr_finish("realm_raid_time_limit" if rr_settled > 0 else "time_budget_courtyard_return")
                if cr_rr is not None:
                    return cr_rr
            max_budget_rr = int(getattr(self, "_run_max_actions", 0) or 0)
            used_steps_rr = int(getattr(self, "_predict_calls", 0) or 0)
            if max_budget_rr > 0 and (max_budget_rr - used_steps_rr) <= 6:
                cr_rr = _rr_finish("realm_raid_budget_done" if rr_settled > 0 else "realm_raid_budget_exhausted")
                if cr_rr is not None:
                    return cr_rr

            # 1c) 三胜刷新 / 战败主动刷新
            if rr_three_refresh and self._rule_appears("I_RR_THREE"):
                self._rr_refresh_pending = True
            if getattr(self, "_rr_refresh_pending", False):
                if self._rule_appears("I_FRESH"):
                    lab = "click:I_FRESH"
                    self._unban_labels(lab)
                    self._clear_device_click_history()
                    self._recent_actions.append(lab)
                    return lab, 0.96, "oas_modal_action"
                # 刷新冷却中（未见刷新按钮）时先取消等待，继续打剩余可打结界
                self._rr_refresh_pending = False

            # 2) 进攻按钮连续点击无变化兜底（防 OCR 被遮挡时死点 I_FIRE 触发 circuit_breaker）
            if self._rule_appears("I_FIRE"):
                prev_rr = getattr(state, "prev_target", None)
                chg_rr = getattr(state, "last_changed", None)
                if prev_rr in ("I_FIRE", "RES_FIRE", "I_FIRE_AGAIN") and chg_rr is False:
                    self._rr_fire_unchanged += 1
                elif chg_rr is True:
                    self._rr_fire_unchanged = 0
                if self._rr_fire_unchanged >= 2:
                    self._rr_reset_exit_four(clear_target=True)
                    cr_rr = _rr_finish_no_ticket("realm_raid_fire_unchanged")
                    if cr_rr is not None:
                        return cr_rr
                if rr_exit_four and getattr(self, "_rr_pending_target_index", None) == 1:
                    self._rr_exit_four_remaining = 4
                    self._rr_exit_four_reentry_pending = False
                    self._rr_exit_four_idle_polls = 0
                    self._emit(type="realm_raid_exit_four_armed", target_index=1, exits=4)
                else:
                    self._rr_reset_exit_four(clear_target=False)
                lab = "click:I_FIRE"
                self._unban_labels(lab)
                self._recent_actions.append(lab)
                return lab, 0.96, "oas_modal_action"

            self._rr_fire_unchanged = 0
            medal_order: list[str] = ["I_MEDAL_5_FROG"]
            if rr_order_raw:
                for tok in re.split(r"[>\s,]+", rr_order_raw):
                    if tok in ("0", "1", "2", "3", "4", "5"):
                        m_name = f"I_MEDAL_{tok}"
                        if m_name not in medal_order:
                            medal_order.append(m_name)
            for fallback_m in (
                "I_MEDAL_0", "I_MEDAL_1", "I_MEDAL_2",
                "I_MEDAL_3", "I_MEDAL_4", "I_MEDAL_5", "I_MEDAL_3_2",
            ):
                if fallback_m not in medal_order:
                    medal_order.append(fallback_m)
            for rr_medal in medal_order:
                if self._rule_appears(rr_medal):
                    self._rr_no_medal_polls = 0
                    self._rr_pending_target_index = self._rr_detect_medal_partition_index(runner_rr, rr_medal)
                    lab = f"click:{rr_medal}"
                    self._unban_labels(lab)
                    self._clear_device_click_history()
                    self._recent_actions.append(lab)
                    return lab, 0.95, "oas_modal_action"

            # 无可打勋章（全部已破或战败）：尝试刷新，刷新不可用则安全返庭院
            if self._rule_appears("I_FRESH"):
                self._rr_refresh_pending = True
                lab = "click:I_FRESH"
                self._unban_labels(lab)
                self._clear_device_click_history()
                self._recent_actions.append(lab)
                return lab, 0.96, "oas_modal_action"
            self._rr_no_medal_polls = int(getattr(self, "_rr_no_medal_polls", 0) or 0) + 1
            if self._rr_no_medal_polls >= 2:
                cr_rr = _rr_finish("realm_raid_no_target" if rr_settled > 0 else "no_target")
                if cr_rr is not None:
                    return cr_rr

        if self.task == "TalismanPass" and self.live is not None and getattr(self.live, "runner", None) is not None:
            for tp_modal in ("I_OVERFLOW_CONFIRME", "I_TP_LEVEL_2", "I_TP_LEVEL_1", "I_TP_LEVEL_3"):
                if self._rule_appears(tp_modal):
                    lab = f"click:{tp_modal}"
                    self._unban_labels(lab)
                    self._clear_device_click_history()
                    self._recent_actions.append(lab)
                    return lab, 0.96, "oas_modal_action"

        if page != "page_main":
            self._main_nav_pan_waits = 0
        elif (
            not self._any_battle_or_settlement_visible()
            and self._recent_actions
            and getattr(state, "last_changed", None) is True
            and int(getattr(self, "_main_nav_pan_waits", 0) or 0) < 3
        ):
            _last_nav = str(self._recent_actions[-1] or "")
            _pan_nav_checks = {
                "click:I_MAIN_GOTO_EXPLORATION": ("I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"),
                "click:PAGE_MAIN_GOTO_EXPLORATION": ("I_MAIN_GOTO_EXPLORATION", "PAGE_MAIN_GOTO_EXPLORATION"),
                "click:I_MAIN_GOTO_TOWN": ("I_MAIN_GOTO_TOWN", "PAGE_MAIN_GOTO_TOWN"),
                "click:PAGE_MAIN_GOTO_TOWN": ("I_MAIN_GOTO_TOWN", "PAGE_MAIN_GOTO_TOWN"),
                "click:I_MAIN_GOTO_GUILD": ("I_MAIN_GOTO_GUILD", "PAGE_MAIN_GOTO_GUILD"),
                "click:PAGE_MAIN_GOTO_GUILD": ("I_MAIN_GOTO_GUILD", "PAGE_MAIN_GOTO_GUILD"),
            }
            _nav_rules = _pan_nav_checks.get(_last_nav)
            if _nav_rules is not None and not self._rule_appears(*_nav_rules):
                # 刚在庭院点击探索/町中/阴阳寮灯笼（changed=True），过场镜头平移约 1.2~1.6s，
                # 此时灯笼已移出画面但 settle 仍可能回报 page_main；短等一拍待新页渲染完毕，
                # 杜绝全任务落入 60~129s 外部 LLM 甚至误点 I_UI_BACK_YELLOW 退回庭院（回归：540c5e44 / 510a1078 / f63650c6）。
                self._main_nav_pan_waits = int(getattr(self, "_main_nav_pan_waits", 0) or 0) + 1
                time.sleep(0.5)
                return None, 1.0, "cooldown_exhausted"

        model = self._ensure_base_model()

        # 1a. 若该任务已有训练好的 Liquid CfC 小模型且当前画面按钮合法高置信，优先采用液态小模型
        cfc_label, cfc_conf = self._try_liquid_cfc(state, threshold)
        if cfc_label is not None:
            self.cfc_hits += 1
            self.small_model_hits += 1
            self._recent_actions.append(cfc_label)
            self._page_action_counts[(page, cfc_label)] = self._page_action_counts.get((page, cfc_label), 0) + 1
            return cfc_label, cfc_conf, "liquid_cfc"

        # 1b. 再询问本地蒸馏小模型（仅当该任务已认证 READY/PARTIAL 时直接采信模型/backoff）
        local_label, local_prob, local_src = model.predict_with_backoff(state, threshold)
        local_learned = self.verdict in ("READY", "PARTIAL")
        if (local_learned and local_label is not None
                and action_policy.classify(local_label) != "deny"
                and (self.live is None or self.live._label_likely_executable(local_label))):
            self.small_model_hits += 1
            self._recent_actions.append(local_label)
            self._page_action_counts[(page, local_label)] = self._page_action_counts.get((page, local_label), 0) + 1
            return local_label, float(local_prob), local_src

        # 2. 小模型未覆盖 / 缺数据 / 当前画面不可点 -> 扫描当前画面真实可见按钮 + OAS 指南 + 大模型带教
        steps_in_page = int(getattr(state, "steps_in_page", 0) or 0)
        last_changed = getattr(state, "last_changed", None)
        stuck_or_unknown = (
            page in (None, "unknown", "page_unknown")
            or last_changed is False
            or steps_in_page >= 2
        )

        visible = self.scan_visible_candidates(page, include_recovery=stuck_or_unknown)
        if not visible and not stuck_or_unknown:
            visible = self.scan_visible_candidates(page, include_recovery=True)
        if not visible:
            return None, float(local_prob or 0.0), "abstain"

        # 2a. scan_visible_candidates(include_recovery=True) 会刷新一帧实机截图；
        #     若极速战斗结束后的结算/准备按钮（如 I_WIN / I_REWARD / I_PREPARE_HIGHLIGHT）刚好在新帧中淡入，
        #     立即交回 _handle_battle_phase 确定性结算，避免为此触发 60s 外部 LLM 兜底（回归：bdb73e72 / 3618df2d）。
        if self.task != "SoulsTidy" and any(
            v in (
                "click:I_WIN",
                "click:I_DE_WIN",
                "click:I_FALSE",
                "click:I_REWARD",
                "click:I_UI_REWARD",
                "click:I_UI_REWARD_NEW",
                "click:I_PREPARE_HIGHLIGHT",
            )
            for v in visible
        ):
            refreshed_battle = self._handle_battle_phase(page)
            if refreshed_battle is not None:
                return refreshed_battle

        # 2b. 若过场动画滞后导致 state.page 仍停在 page_main 或加载帧 None，但新帧实际已切入目标页（如 page_exploration / page_exp_main），
        #     先刷新真实页名并重跑任务确定性闭环，避免携带过期页名调 LLM 误点 I_UI_BACK_YELLOW 退回庭院（回归：532a8141 / 540c5e44）。
        if (
            self.live is not None
            and hasattr(self.live, "_identify_page")
            and (
                page is None
                or (page == "page_main" and not self._rule_appears("I_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_GUILD"))
            )
        ):
            try:
                refreshed_pg = self.live._identify_page(settled=False)
            except Exception:
                refreshed_pg = None
            if refreshed_pg and refreshed_pg != page:
                page = refreshed_pg
                try:
                    state.page = refreshed_pg
                except Exception:
                    pass
                refreshed_oas = self._handle_task_oas_lifecycle(state, page)
                if refreshed_oas is not None:
                    return refreshed_oas
                if self.task == "RealmRaid" and page == "page_exploration":
                    for nav_rr in ("I_EXPLORATION_GOTO_REALM_RAID", "PAGE_EXPLORATION_GOTO_REALM_RAID"):
                        if self._rule_appears(nav_rr):
                            lab = f"click:{nav_rr}"
                            self._unban_labels(lab)
                            self._recent_actions.append(lab)
                            return lab, 0.96, "oas_modal_action"

        # 避免连续重复死点同一无变化按钮，以及在枢纽页（庭院/探索/町中/阴阳寮）反复走同一个死胡同往返循环
        if len(self._recent_actions) >= 2 and len(visible) > 1:
            if (
                self._recent_actions[-1] == self._recent_actions[-2]
                and (last_changed is False or steps_in_page >= 3)
            ):
                repeated = self._recent_actions[-1]
                filtered_vis = [v for v in visible if v != repeated]
                if filtered_vis:
                    visible = filtered_vis
        if page in ("page_main", "page_exploration", "page_town", "page_guild") and len(visible) > 1:
            non_loop = [v for v in visible if self._page_action_counts.get((page, v), 0) < 2]
            if non_loop:
                visible = non_loop

        # 对于无内置早停/生命周期闭环钩子的任务：进入 OAS 目标页检查后，若画面仅剩返回/关闭按钮（活动未开、次数耗尽或商城付费受限）
        # 或在目标页已连续查验 >= 5 拍仍未开战，则立刻锁定安全返庭院，避免无意义死循环拖满 360s
        if (
            self.task != "AreaBoss"
            and self.task not in self._LIFECYCLE_MANAGED_TASKS
            and self._visited_target_page
            and page != "page_main"
            and not self._generic_battle_entered
        ):
            has_real_device = (
                self.live is not None
                and getattr(getattr(self.live, "runner", None), "device", None) is not None
            )
            exit_only = all(self._is_exit_only_label(v) for v in visible)
            target_step_cap = 14 if self.task == "DemonEncounter" else 5
            in_de_gather = False
            if self.task == "DemonEncounter" and self.live is not None:
                fn_de_gather = getattr(self.live, "_demon_in_gather_courtyard", None)
                if callable(fn_de_gather):
                    try:
                        in_de_gather = bool(fn_de_gather())
                    except Exception:
                        in_de_gather = False
            if not in_de_gather and (
                (exit_only and self._target_page_steps >= 2)
                or (has_real_device and self._target_page_steps >= target_step_cap)
            ):
                self._latch_generic_courtyard_return(page, "no_actionable_target_left", hook_name="_queue_progress_stop")
                cr_action = self._drive_generic_courtyard_return(page, last_changed=last_changed)
                if cr_action is not None:
                    return cr_action

        guide_info = oas_guide_summary(self.task, page, self.oas_repo)
        nav_rec = guide_info.get("recommended_nav_action")
        if nav_rec and nav_rec in visible:
            visible = [nav_rec] + [v for v in visible if v != nav_rec]
        guide_text = guide_info["summary_text"]
        try:
            from .oas_task_config import format_active_task_config_prompt
            runner_cfg = getattr(getattr(self.live, "runner", None), "config", None)
            cfg_prompt = format_active_task_config_prompt(self.task, runner_cfg, self.oas_repo)
            if cfg_prompt:
                guide_text = guide_text + "\n\n【当前用户 OAS 任务配置】\n" + cfg_prompt
        except Exception:
            pass
        notes = extract_task_knowledge(self.task, self.oas_repo).get("asset_descriptions", {})

        # 若当前已处于未知页面或连续点击未生效，主动提前查阅相关资料注入本轮提示词
        proactive_ref = None
        if self.enable_reference_fallback and stuck_or_unknown:
            self.reference_lookups += 1
            proactive_ref = lookup_references(
                self.task,
                page=page,
                visible_candidates=visible,
                oas_repo=self.oas_repo,
                enable_web=self.enable_web_reference,
                web_fetcher=self.web_fetcher,
            )
            if proactive_ref.get("formatted_text"):
                guide_text = guide_text + "\n\n【卡点/未知画面·查阅资料参考】\n" + proactive_ref["formatted_text"]

        self.teacher_calls += 1
        decision = route(
            {"task": self.task, "page": page},
            task=self.task,
            local_prediction=local_label,
            local_confidence=float(local_prob or 0.0),
            local_learned=local_learned,
            llm=self._ensure_llm(),
            legal_fn=lambda s, **k: visible,
            local_threshold=threshold,
            oas_guide=guide_text,
            recent_actions=self._recent_actions[-6:],
            candidate_notes=notes,
        )
        self._reset_device_stuck_timer()

        chosen = decision.action
        chosen_source = "oas_llm_teacher" if proactive_ref is None else "reference_llm_fallback"
        used_model = decision.used_model

        # 2.5 遇到不会的兜底：首轮大模型未能选出离散动作（或上游异常），自动查阅相关资料二次研判/源码匹配兜底
        if chosen is None and self.enable_reference_fallback:
            if proactive_ref is not None:
                # 本步已在首轮注入多源资料并调用过模型，不再重复联网拉取与二轮慢调用；直接复用 OAS 源码匹配兜底
                recent_tail = set(self._recent_actions[-2:]) if (last_changed is False or steps_in_page >= 3) else set()
                for cand in (proactive_ref.get("script_matched_visible") or ()):
                    if cand in visible and cand not in recent_tail:
                        chosen = cand
                        chosen_source = "oas_code_reference_fallback"
                        self.reference_hits += 1
                        break
            else:
                expanded_vis = self.scan_visible_candidates(page, include_recovery=True)
                # 防御性兜底：首轮 LLM 耗时后新帧已切入探索大地图，绝不携带过期 page="page_main"
                # 进入二次 consult_with_references 误选 I_UI_BACK_YELLOW 退回庭院（回归：540c5e44 / 510a1078）。
                if (
                    page == "page_main"
                    and expanded_vis
                    and not self._rule_appears("I_MAIN_GOTO_EXPLORATION", "I_MAIN_GOTO_GUILD")
                    and any(
                        v in (
                            "click:I_EXPLORATION_TITLE",
                            "click:I_EXPLORATION_GOTO_REALM_RAID",
                            "click:I_EXPLORATION_GOTO_SOUL_ZONE",
                            "click:I_EXPLORATION_GOTO_AREA_BOSS",
                            "click:I_EXPLORATION_GOTO_DELEGATION",
                            "click:I_UI_BACK_YELLOW",
                        )
                        for v in expanded_vis
                    )
                ):
                    return None, 1.0, "cooldown_exhausted"
                if expanded_vis:
                    if (
                        len(self._recent_actions) >= 2
                        and len(expanded_vis) > 1
                        and self._recent_actions[-1] == self._recent_actions[-2]
                        and (last_changed is False or steps_in_page >= 3)
                    ):
                        rep = self._recent_actions[-1]
                        expanded_vis = [v for v in expanded_vis if v != rep] or expanded_vis
                    visible = expanded_vis

                self.reference_lookups += 1
                llm_for_ref = None if str(decision.reason).startswith("llm_error") else self._ensure_llm()
                ref_res = consult_with_references(
                    visible,
                    task=self.task,
                    page=page,
                    oas_guide=guide_info["summary_text"],
                    recent_actions=self._recent_actions[-6:],
                    candidate_notes=notes,
                    llm=llm_for_ref,
                    oas_repo=self.oas_repo,
                    enable_web=self.enable_web_reference,
                    web_fetcher=self.web_fetcher,
                    trigger_reason=str(decision.reason or "teacher_abstain"),
                )
                self._emit(
                    type="reference_lookup",
                    task=self.task,
                    page=page,
                    trigger_reason=decision.reason,
                    sources_used=ref_res.get("sources_used", []),
                    selected=ref_res.get("selected"),
                    source=ref_res.get("source"),
                )
                if ref_res.get("selected"):
                    chosen = ref_res["selected"]
                    chosen_source = str(ref_res.get("source") or "reference_llm_fallback")
                    used_model = ref_res.get("used_model") or used_model
                    self.reference_hits += 1

        # 若大模型首轮与资料查阅均未给出离散动作，但 OAS 页面图存在明确安全导航边（含皮肤/CV 别名），用 OAS 导航边兜底
        if chosen is None:
            nav_rec = guide_info.get("recommended_nav_action")
            nav_aliases = [nav_rec] if nav_rec else []
            if nav_rec == "click:I_PET_HOUSE":
                nav_aliases.append("click:I_PET_HOUSE_CV")
            for cand_nav in nav_aliases:
                if cand_nav and cand_nav in visible:
                    chosen = cand_nav
                    chosen_source = "oas_route_fallback"
                    self.oas_nav_fallbacks += 1
                    break

        if chosen is None:
            self._emit(
                type="teacher_abstain",
                task=self.task,
                page=page,
                visible_count=len(visible),
                reason=decision.reason,
            )
            return None, float(local_prob or 0.0), "abstain"

        if chosen_source in ("oas_llm_teacher", "reference_llm_fallback"):
            self.teacher_hits += 1
            if proactive_ref is not None and chosen_source == "reference_llm_fallback":
                self.reference_hits += 1

        tap = self._rule_center(chosen)
        if tap is not None:
            self._pending_step = {
                "page": page,
                "target": self._canonical_archive_label(chosen),
                "tap": tap,
                "ts": time.time(),
                "source": chosen_source,
                "used_model": used_model,
            }
        self._recent_actions.append(chosen)
        self._page_action_counts[(page, chosen)] = self._page_action_counts.get((page, chosen), 0) + 1
        self._emit(
            type="teacher_decision",
            task=self.task,
            page=page,
            selected=chosen,
            source=chosen_source,
            used_model=used_model,
            visible_candidates=visible[:12],
        )
        return chosen, 0.88, chosen_source

    def finalize_episode(self, stats: dict) -> dict:
        """运行收尾：若无致命错误且有已验证的带教步骤，归档为标准 OAS 成功轨迹供小模型蒸馏。"""
        # 若最后一步点击已经由 LiveRunner 计入 actions 且未报错，补做一次提交检查
        if self._pending_step is not None and not stats.get("error"):
            if int(stats.get("actions") or 0) > 0:
                p = self._pending_step
                p["outcome"] = "success"
                p["verified"] = True
                p["changed"] = True
                self._verified_steps.append(p)
            self._pending_step = None

        summary = {
            "task": self.task,
            "verdict_before": self.verdict,
            "small_model_hits": self.small_model_hits,
            "cfc_hits": self.cfc_hits,
            "teacher_calls": self.teacher_calls,
            "teacher_hits": self.teacher_hits,
            "reference_lookups": self.reference_lookups,
            "reference_hits": self.reference_hits,
            "oas_nav_fallbacks": self.oas_nav_fallbacks,
            "verified_teacher_steps": len(self._verified_steps),
            "archived": False,
        }
        if not self.enable_archive or not self._verified_steps:
            return summary
        if (
            stats.get("error")
            or stats.get("task_completed") is False
            or str(stats.get("reason") or "").lower() in (
                "fatal",
                "worker_exception",
                "target_checked_returned",
                "weekly_purchase_incomplete",
                "daily_trifles_incomplete",
                "progress",
                "wanted_unfinished",
                "wanted_budget_courtyard_return",
                "activation_unconfirmed",
                "utilize_failed",
            )
        ):
            summary["skip_reason"] = "run_had_error_or_incomplete"
            return summary

        arch = archive_episode(
            self._verified_steps,
            task=self.task,
            instance=self.config_name,
            episode_outcome="success",
            sync_expert_logs=True,
        )
        summary["archived"] = bool(arch.get("archived"))
        summary["archive_snapshot"] = arch.get("snapshot_id")
        summary["expert_log"] = arch.get("expert_log")
        return summary
