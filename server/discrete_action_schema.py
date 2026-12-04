"""大模型只允许从「当前画面可点动作」里选一个离散 id，不能给坐标。

支持附带 OAS 实现参考（oas_guide）、候选语义注释（candidate_notes）与近期已点动作
（recent_actions，避免重复死循环）。
不命中候选 / 格式错 = abstain（停下等人），绝不当成可执行动作。
"""
from __future__ import annotations

import json
import re
from typing import Mapping, Sequence

SYSTEM = (
    "你是阴阳师离散动作教学器（大模型教小模型）。只能参考 OAS 做法说明，"
    "从给定的「当前画面可点候选动作」列表里选择一个最合理的动作 id。"
    '严格输出 JSON：{"selected": "<候选id>"}；若候选都无法推进任务或任务已完成，'
    '输出 {"selected": null}。'
    "禁止输出坐标(x/y)、像素位置、代码、解释，也不要声明已经点击或已完成。"
    "禁止输出候选之外的任何 id。"
)


def build_messages(
    candidates: Sequence[str],
    page: str | None = None,
    task: str | None = None,
    user_goal: str | None = None,
    *,
    oas_guide: str | None = None,
    recent_actions: Sequence[str] | None = None,
    candidate_notes: Mapping[str, str] | None = None,
):
    """构造只暴露离散候选 id 与 OAS 做法指南的 messages（无坐标、无代码权限）。"""
    ids = [str(c) for c in candidates]
    notes = candidate_notes or {}
    lines = ["当前画面真实可见且安全可点的离散动作（只能从中选一个）："]
    for i, c in enumerate(ids, 1):
        desc = str(notes.get(c) or "").strip()
        # 绝不在注释里泄露纯数字坐标
        if desc and not re.search(r"\b\d{2,4}\s*,\s*\d{2,4}\b", desc):
            lines.append(f"  {i}. {c}  （{desc[:50]}）")
        else:
            lines.append(f"  {i}. {c}")
    if page:
        lines.append(f"当前画面：{page}")
    if task:
        lines.append(f"目标：{task}")
    if user_goal:
        lines.append(f"用户意图：{user_goal}")
    if recent_actions:
        recent = [str(a) for a in list(recent_actions)[-6:] if a]
        if recent:
            lines.append("近期已执行动作（避免无效重复死循环）：" + " -> ".join(recent))
    if oas_guide:
        lines.append("OAS 实现参考：\n" + str(oas_guide).strip()[:1200])
    lines.append("若以上动作都无法达成目标，选 null 并停下等待人工。")
    user = "\n".join(lines)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


def validate(reply, candidates):
    """返回被选中的候选 id；不合法/选不出一律返回 None（=停下等人）。"""
    valid = {str(c) for c in candidates}
    if not isinstance(reply, str) or len(reply) > 4000:
        return None
    text = reply.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        # 兼容推理模型偶发前后空白包裹单个 JSON 对象（仍要求对象仅含 selected 键）
        m = re.search(r"\{[^{}]*\}", text)
        if m and text.startswith("{") and text.endswith("}"):
            text = m.group(0)
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or set(data) - {"selected"}:
        return None
    if data.get("selected") is None:
        return None
    sel = data["selected"]
    if not isinstance(sel, str) or sel not in valid:
        return None
    return sel


def _selftest():
    cands = ["click:PAGE_MAIN_GOTO_EXPLORATION", "click:UI_UI_BACK_YELLOW"]
    assert validate('{"selected":"click:PAGE_MAIN_GOTO_EXPLORATION"}', cands) == cands[0]
    assert validate('```json\n{"selected":"click:UI_UI_BACK_YELLOW"}\n```', cands) == cands[1]
    assert validate('{"selected":null}', cands) is None
    assert validate('{"selected":"click:NOT_IN_LIST"}', cands) is None
    assert validate('{"x":300,"y":400,"selected":"click:UI_UI_BACK_YELLOW"}', cands) is None
    assert validate("我不确定", cands) is None
    m = build_messages(cands, page="page_main", task="回庭院", oas_guide="先点探索再返回")
    assert "坐标" in m[0]["content"] and "300" not in m[1]["content"]
    assert "OAS 实现参考" in m[1]["content"]
    print("SELFTEST PASS (discrete action schema + OAS guide)")


if __name__ == "__main__":
    _selftest()
