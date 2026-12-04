"""三级混合执行决策路由（小模型 -> OAS知识+大模型带教 -> 停下等人）。

1. 液态小模型/已认证策略有把握 + 动作学过 + 当前画面真能点 -> Tier1 本地直接执行。
2. 否则参考 OAS 实现知识（oas_knowledge），交免费大模型（供应商/模型轮换、禁代理）：
   只从当前画面可点安全动作里选一个离散 id，不能给坐标；选不出 -> Tier3 停下等人。
3. 成功步骤由 learning_archive 按 OAS 格式归档回灌小模型；失败不记。

本模块只做决策，不派发任何设备输入。可注入依赖，离线可测。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from .action_policy import classify as _classify
    from .discrete_action_schema import build_messages, validate as validate_discrete
    from .llm_provider_chain import build_default_chain
    from .oas_knowledge import candidate_labels_for_page, extract_task_knowledge, oas_guide_summary
except ImportError:  # 直接脚本运行
    from action_policy import classify as _classify
    from discrete_action_schema import build_messages, validate as validate_discrete
    from llm_provider_chain import build_default_chain
    from oas_knowledge import candidate_labels_for_page, extract_task_knowledge, oas_guide_summary

TIER_LOCAL = "local_liquid"
TIER_LLM = "free_llm"
TIER_STOP = "stop_wait_human"


def _field(state, name, default=None):
    if isinstance(state, Mapping):
        return state.get(name, default)
    return getattr(state, name, default)


def _default_legal(state, task=None, vocab=None):
    from trace.liquid_legal import legal_labels_for
    resolved_task = task if task is not None else _field(state, "task")
    page = _field(state, "page")
    labs = legal_labels_for(state, task=resolved_task, vocab=vocab)
    if labs:
        return labs
    # 对 RyouToppa 之外的 42 项常规任务，当画面是已知 OAS 页面时，从 OAS 页面图与脚本提取候选
    if (resolved_task and resolved_task != "RyouToppa"
            and isinstance(page, str) and page.startswith("page_")
            and page != "page_unknown"):
        oas_cands = candidate_labels_for_page(str(resolved_task), page)
        if vocab is not None:
            vset = set(vocab)
            oas_cands = [c for c in oas_cands if c in vset]
        return oas_cands
    return []


def normalize_action(value, candidates):
    """把小模型输出归一到候选 id；不在候选里一律 None（不给坐标）。"""
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    if v in candidates:
        return v
    if not v.startswith("click:") and ("click:" + v) in candidates:
        return "click:" + v
    return None


def safe_candidates(state, *, task=None, vocab=None, legal_fn=None):
    """当前画面可点且非禁用的离散动作集合。deny 优先排除，其余保留并审计。"""
    legal_fn = legal_fn or _default_legal
    try:
        labels = legal_fn(state, task=task, vocab=vocab) or []
    except Exception as exc:  # 候选供给失败 = 无可点动作，安全侧停
        return [], [{"reason": f"legal_candidates_error: {exc}"}]
    candidates, rejected = [], []
    for lab in labels:
        lab = str(lab)
        if _classify(lab) == "deny":
            rejected.append({"target": lab, "reason": "denied_by_action_policy"})
        else:
            candidates.append(lab)
    return candidates, rejected


def is_learned(action, *, task=None, gate=None, vocab=None):
    """动作是否学过：gate verdict READY/PARTIAL 且在训练词表内。"""
    from trace.liquid_legal import DEFAULT_VOCAB
    words = set(vocab) if vocab is not None else set(DEFAULT_VOCAB)
    if action not in words:
        return False
    if gate is None:
        return True
    entry = gate.get("tasks", {}).get(task) if isinstance(gate, Mapping) else None
    if not isinstance(entry, Mapping):
        return False
    return entry.get("verdict") in ("READY", "PARTIAL")


@dataclass
class Decision:
    tier: str
    action: Optional[str]
    candidates: list[str] = field(default_factory=list)
    source: str = ""
    reason: str = ""
    confidence: Optional[float] = None
    used_model: Optional[str] = None
    tried_models: list[str] = field(default_factory=list)
    oas_guide: Optional[str] = None
    audit: list[dict] = field(default_factory=list)

    def to_dict(self):
        out = {
            "tier": self.tier,
            "action": self.action,
            "candidates": self.candidates,
            "source": self.source,
            "reason": self.reason,
            "confidence": self.confidence,
            "used_model": self.used_model,
            "tried_models": self.tried_models,
            "audit": self.audit,
            "execution_dispatched": False,
        }
        if self.oas_guide:
            out["oas_guide"] = self.oas_guide
        return out


def route(
    state,
    *,
    task=None,
    local_prediction=None,
    local_confidence=0.0,
    local_learned=False,
    user_goal=None,
    vocab=None,
    llm=None,
    legal_fn=None,
    local_threshold=0.7,
    oas_guide: Optional[str] = None,
    recent_actions: Optional[Sequence[str]] = None,
    candidate_notes: Optional[Mapping[str, str]] = None,
    enable_reference_fallback: bool = False,
    enable_web_reference: bool = True,
    oas_repo: Optional[str | Path] = None,
    web_fetcher: Optional[Callable] = None,
) -> Decision:
    """三级决策（可选开启查阅资料二次兜底）。llm 注入签名：llm(messages) -> (reply, meta_dict)。"""
    resolved_task = task if task is not None else _field(state, "task")
    candidates, rejected = safe_candidates(state, task=resolved_task, vocab=vocab,
                                           legal_fn=legal_fn)
    page = _field(state, "page")

    # Tier 1：有把握 + 学过 + 画面真能点（预测命中可点候选）
    pred = normalize_action(local_prediction, candidates)
    if local_learned and local_confidence >= local_threshold and pred:
        return Decision(
            tier=TIER_LOCAL, action=pred, candidates=candidates,
            source="liquid_cfc",
            reason="confident + learned + visible",
            confidence=local_confidence, oas_guide=oas_guide, audit=rejected,
        )

    # Tier 2：免费大模型（附带 OAS 做法指南），只能从候选里选离散 id
    if candidates and llm is not None:
        guide_text = oas_guide
        notes = candidate_notes
        if guide_text is None and resolved_task:
            try:
                guide_text = oas_guide_summary(str(resolved_task), page).get("summary_text")
                if notes is None:
                    notes = extract_task_knowledge(str(resolved_task)).get("asset_descriptions")
            except Exception:
                guide_text = None
        messages = build_messages(
            candidates, page=page, task=resolved_task, user_goal=user_goal,
            oas_guide=guide_text, recent_actions=recent_actions,
            candidate_notes=notes,
        )
        try:
            reply, meta = llm(messages)
        except Exception as exc:  # 供应商全失败：若开启资料查阅兜底则尝试 OAS 源码参考匹配，否则停下
            err_reason = f"llm_error: {exc}"
            if enable_reference_fallback:
                try:
                    from .reference_lookup import consult_with_references
                except ImportError:
                    from reference_lookup import consult_with_references
                ref = consult_with_references(
                    candidates,
                    task=str(resolved_task or ""),
                    page=page,
                    user_goal=user_goal,
                    oas_guide=guide_text,
                    recent_actions=recent_actions,
                    candidate_notes=notes,
                    llm=None,
                    oas_repo=oas_repo,
                    enable_web=enable_web_reference,
                    web_fetcher=web_fetcher,
                    trigger_reason=err_reason,
                )
                if ref.get("selected"):
                    return Decision(
                        tier=TIER_LLM,
                        action=ref["selected"],
                        candidates=candidates,
                        source=str(ref.get("source") or "oas_code_reference_fallback"),
                        reason=str(ref.get("reason") or "reference_fallback_after_llm_error"),
                        oas_guide=ref.get("reference_summary") or guide_text,
                        audit=rejected,
                    )
            return Decision(
                tier=TIER_STOP, action=None, candidates=candidates,
                source="free_llm", reason=err_reason,
                oas_guide=guide_text, audit=rejected,
            )
        meta = meta or {}
        tried = list(meta.get("tried_models") or [])
        used = meta.get("used_model")
        sel = validate_discrete(reply, candidates)
        if sel:
            return Decision(
                tier=TIER_LLM, action=sel, candidates=candidates,
                source="free_llm", reason="selected from visible candidates with OAS guide",
                used_model=used, tried_models=tried,
                oas_guide=guide_text, audit=rejected,
            )
        if enable_reference_fallback:
            try:
                from .reference_lookup import consult_with_references
            except ImportError:
                from reference_lookup import consult_with_references
            ref = consult_with_references(
                candidates,
                task=str(resolved_task or ""),
                page=page,
                user_goal=user_goal,
                oas_guide=guide_text,
                recent_actions=recent_actions,
                candidate_notes=notes,
                llm=llm,
                oas_repo=oas_repo,
                enable_web=enable_web_reference,
                web_fetcher=web_fetcher,
                trigger_reason="first_pass_abstain",
            )
            if ref.get("selected"):
                return Decision(
                    tier=TIER_LLM,
                    action=ref["selected"],
                    candidates=candidates,
                    source=str(ref.get("source") or "reference_llm_fallback"),
                    reason=str(ref.get("reason") or "selected_after_consulting_references"),
                    used_model=ref.get("used_model") or used,
                    tried_models=list(dict.fromkeys([*tried, *(ref.get("tried_models") or [])])),
                    oas_guide=ref.get("reference_summary") or guide_text,
                    audit=rejected,
                )
        reason = "llm_no_valid_discrete_action"
    elif not candidates:
        reason = "no_safe_visible_candidate"
    else:
        reason = "no_llm_available"

    # Tier 3：停下等人
    return Decision(tier=TIER_STOP, action=None, candidates=candidates,
                    source="human", reason=reason, oas_guide=oas_guide,
                    audit=rejected)


def attach_routes(app):
    """决策路由：默认本地只读决策；显式传 use_llm=true 时启用 OAS 指南 + 免费大模型带教预览。"""
    from fastapi import Body

    @app.post("/tomoe-ai/hybrid/decide")
    def hybrid_decide(body: dict = Body(...)):
        state = body.get("state") or {}
        task = body.get("task") or state.get("task")
        page = state.get("page")
        use_llm = bool(body.get("use_llm", False))
        use_oas = bool(body.get("use_oas", True))
        use_ref = bool(body.get("use_reference_fallback", use_llm))
        guide = oas_guide_summary(str(task), page)["summary_text"] if (use_oas and task) else None
        model_override = (body.get("model") or "").strip() or None
        if use_llm:
            chain_obj = build_default_chain(role="teacher")
            llm_fn = (lambda msgs: chain_obj.call(msgs, model=model_override)) if model_override else chain_obj.as_callable()
        else:
            llm_fn = None
        vis = body.get("visible_candidates")
        legal_override = (lambda s, **k: list(vis)) if isinstance(vis, list) else None
        d = route(
            state,
            task=task,
            local_prediction=body.get("local_prediction"),
            local_confidence=float(body.get("local_confidence") or 0),
            local_learned=bool(body.get("local_learned")),
            user_goal=body.get("user_goal"),
            vocab=body.get("vocab"),
            llm=llm_fn,
            legal_fn=legal_override,
            oas_guide=guide,
            recent_actions=body.get("recent_actions"),
            enable_reference_fallback=use_ref,
        )
        return d.to_dict()

    @app.get("/tomoe-ai/hybrid/policy")
    def hybrid_policy():
        from .llm_provider_chain import load_llm_config, public_llm_config
        pub = public_llm_config(load_llm_config())
        return {
            "tiers": [TIER_LOCAL, TIER_LLM, TIER_STOP],
            "local_confidence_threshold": 0.7,
            "oas_teacher_enabled": True,
            "reference_fallback_enabled": True,
            "llm": {
                "provider": pub["provider"],
                "base_url": pub["base_url"],
                "teacher_model": pub["teacher_model"],
                "agent_model": pub["agent_model"],
                "models": pub["models"],
                "fallback_to_kilo": pub["fallback_to_kilo"],
                "agent_tools_enabled": pub["agent_tools_enabled"],
                "candidates_only": True,
                "oas_guide_injected": True,
                "coordinates_from_model": False,
                "providers_rotate": True,
                "proxy": "disabled",
                "on_no_selection": TIER_STOP,
            },
            "learning": {"archive_only_success": True, "coordinates_from_template": True},
            "execution_dispatched": False,
        }


def _selftest():
    state = {"page": "page_main", "task": "RyouToppa", "area_mask": 0}
    cands, rejected = safe_candidates(state)
    assert "click:PAGE_MAIN_GOTO_EXPLORATION" in cands, cands
    assert not rejected

    d = route(state, task="RyouToppa",
              local_prediction="click:PAGE_MAIN_GOTO_EXPLORATION",
              local_confidence=0.95, local_learned=True)
    assert d.tier == TIER_LOCAL and d.action == cands[0], d

    # 测试无数据任务（如 FallenSun）自动从 OAS 页面图拿到候选并交由大模型带教选择
    fs_state = {"page": "page_main", "task": "FallenSun"}
    fake_llm = lambda messages: ('{"selected":"click:I_MAIN_GOTO_EXPLORATION"}',
                                 {"used_model": "free-1", "tried_models": ["free-1"]})
    d_fs = route(fs_state, task="FallenSun", llm=fake_llm)
    assert d_fs.tier == TIER_LLM and d_fs.action == "click:I_MAIN_GOTO_EXPLORATION", d_fs

    abstain = lambda messages: ('{"selected":null}', {"tried_models": ["free-1"]})
    d = route(state, task="RyouToppa", llm=abstain)
    assert d.tier == TIER_STOP and d.action is None, d

    d = route({"page": "page_unknown", "task": "RyouToppa"}, llm=fake_llm)
    assert d.tier == TIER_STOP and d.reason == "no_safe_visible_candidate", d
    print("SELFTEST PASS (hybrid router: local / OAS+LLM teacher / stop / no-candidate)")


if __name__ == "__main__":
    _selftest()
