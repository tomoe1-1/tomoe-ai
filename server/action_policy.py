"""统一动作安全策略 — 探索器与 skill 执行共用的 fail-closed 门禁。

背景：原来禁用逻辑硬编码在 trace/live.py:2069-2080 的 _evo_should_defer
（且只对 EvoZone/Orochi 生效），新任务/新动作没有统一护栏。本模块把
"哪些动作永远不能自动触发"抽成全局策略，任何自动派发前都必须过这一关。

原则
----
* fail-closed：不在 allow 白名单、且命中 deny 模式 → 拒绝；无法判断 → 拒绝。
* deny 优先于 allow：即便一个 target 名义上像导航，只要含付费/不可逆关键词即拒。
* 纯函数、零依赖：可被 explorer / mission / 测试离线调用，不碰设备。

目标字符串约定：OAS 的 target 形如 "I_S_BUY_UP" / "click:PAGE_MAIN_GOTO_MALL"
/ "I_AREA_BOSS"。大小写不敏感匹配。
"""
from __future__ import annotations

import re
from typing import Iterable

# ---- deny：付费 / 抽卡 / 商城 / 不可逆 / 确认支付 --------------------------
DENY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:^|[^A-Za-z])(?:RECHARGE|TOPUP|PAY|PAID)(?:$|[^A-Za-z])|购买|充值|支付", "payment"),
    (r"BUY|PURCHASE|SHOP|(?:^|[^A-Za-z])MALL(?:$|[^A-Za-z])|商店|商城", "purchase"),
    (r"SUMMON|GACHA|抽卡|召唤|祈愿", "gacha"),
    (r"TOKEN_PAY|TICKET_BUY|S_S_BUY", "currency_spend"),
    (r"DISMANTLE|SELL|分解|出售|销毁|RECYCLE", "irreversible"),
    (r"CONFIRM_(PAY|BUY|PURCHASE|ORDER)|确认支付|确认购买", "confirm_payment"),
    (r"SWITCH_ACCOUNT|SA_USER_CENTER|LOGOUT|切换账号|退出登录", "account_switch"),
)

# ---- allow：安全导航 / 领取 / 进入战斗 ------------------------------------
ALLOW_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:^|_)(?:UI_)*BACK(?:_|$)|返回|RETURN|^BACK", "navigation"),
    (r"GOTO_|进入|打开|NAVIGATE", "navigation"),
    (r"CLAIM|领取|REWARDS_GET|收取|HARVEST", "claim"),
    (r"(?:^|_)(?:G_)?ACCEPT(?:_|$)|ACCEPT_WANTED|接受悬赏", "cooperate_accept"),
    (r"AREA_BOSS|DELEGATION|AWAKED?_ZONE|SOUL_ZONE|OROCHI|探索|EXPLORATION", "pve_entry"),
    (r"FIRE|START|CHALLENGE|挑战|开战|BATTLE", "pve_start"),
    (r"(?:^|[_:])(?:I|C)_VA_(?:COURTYARD_ACTIVITY|GOTO_ACTIVITY|HUB_|MAP_|EVENT_|TRIAL_|EXPLORE_)", "pve_entry"),
)

_COMPILED_DENY = tuple((re.compile(p, re.I), tag) for p, tag in DENY_PATTERNS)
_COMPILED_ALLOW = tuple((re.compile(p, re.I), tag) for p, tag in ALLOW_PATTERNS)


def classify(target: str | None) -> str:
    """返回 'deny' | 'allow' | 'unknown'。"""
    if not target or not isinstance(target, str):
        return "deny"
    for pat, _ in _COMPILED_DENY:
        if pat.search(target):
            return "deny"
    for pat, _ in _COMPILED_ALLOW:
        if pat.search(target):
            return "allow"
    return "unknown"


def deny_reason(target: str | None) -> str | None:
    """命中 deny 时返回类别标签，否则 None。"""
    if not target or not isinstance(target, str):
        return "empty_target"
    for pat, tag in _COMPILED_DENY:
        if pat.search(target):
            return tag
    return None


def allow_category(target: str | None) -> str | None:
    """命中 allow 时返回类别标签，否则 None。"""
    if not target or not isinstance(target, str):
        return None
    for pat, tag in _COMPILED_ALLOW:
        if pat.search(target):
            return tag
    return None


def is_safe(target: str | None, *, allow_unknown: bool = False) -> bool:
    """默认 fail-closed：只有明确 allow 才放行。
    allow_unknown 仅供只读分析器统计用，不应用于派发。"""
    c = classify(target)
    if c == "deny":
        return False
    if c == "allow":
        return True
    return bool(allow_unknown)


def filter_targets(targets: Iterable[str | None], *,
                   allow_unknown: bool = False) -> tuple[list[str], list[dict]]:
    """批量过滤，返回 (安全动作, 被拒记录)。便于探索器记录审计。"""
    safe: list[str] = []
    rejected: list[dict] = []
    for t in targets:
        if is_safe(t, allow_unknown=allow_unknown):
            safe.append(t)
        else:
            rejected.append({"target": t, "reason": deny_reason(t) or classify(t)})
    return safe, rejected


if __name__ == "__main__":
    samples = [
        "I_AREA_BOSS", "click:PAGE_MAIN_GOTO_MALL", "I_S_BUY_UP",
        "I_SUMMON", "I_TICKET_BUY", "UI_UI_BACK_YELLOW",
        "I_REWARDS_GET", "I_D_CONFIRM", "I_OROCHI_FIRE", None, "UNKNOWN_X",
    ]
    for s in samples:
        print(f"{str(s):32} -> {classify(s):7} {deny_reason(s) or allow_category(s) or ''}")
