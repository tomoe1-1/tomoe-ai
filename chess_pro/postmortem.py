"""Automatic post-mortem review engine for 百鬼棋局 (chess_pro).

Whenever a completed match does NOT reach 1st place (rank != 1), this module
dissects the match record + per-round event stream across 8 diagnostic axes:
  1. Primary synergy completion (e.g. stuck at 5/6 instead of 6/6)
  2. Board population vs level & deploy bounce waste
  3. Equipment (soul / emblem / hakuzosu_protect) bounce & idle-in-hand waste
  4. Bench overflow (8-slot limit -> shop_bench_full_break)
  5. Economy & survival all-in discipline (died with unspent gold / low level)
  6. Star-up quality (2*/3* carry count vs archetype)
  7. HP bleed timeline (early / mid / late phase breakdown)
  8. Ranked concrete optimization priorities + rolling multi-game trend

Outputs:
  - F:\\tomoe-ai\\data\\chess_pro\\postmortems.jsonl  (append-only structured log)
  - F:\\tomoe-ai\\models\\chess_pro_postmortem_latest.md  (human-readable latest + trend report)

CLI usage:
  python -m chess_pro.postmortem --last 15 --write-report
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as _dt
import json
from pathlib import Path
from typing import Any, Iterable, Optional

from chess_pro.catalog import BOND_TIERS, PLAYBOOKS, UNIT_BY_ROMAJI

_WORKSPACE = Path(__file__).resolve().parents[1]
DATA_DIR = _WORKSPACE / "data" / "chess_pro"
GAMES_LOG = DATA_DIR / "games.jsonl"
EVENTS_LOG = DATA_DIR / "events.jsonl"
POSTMORTEM_LOG = DATA_DIR / "postmortems.jsonl"
LATEST_REPORT_MD = _WORKSPACE / "models" / "chess_pro_postmortem_latest.md"


def _now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _target_primary_tier(lineup_key: Optional[str]) -> int:
    pb = PLAYBOOKS.get(str(lineup_key or ""))
    if pb is None:
        return 6
    tiers = BOND_TIERS.get(pb.primary_bond, (2, 4, 6))
    if pb.primary_bond == "六道":
        return 1
    if 6 in tiers:
        return 6
    if 5 in tiers:
        return 5
    return tiers[-1] if tiers else 6


def analyze_match_postmortem(
    record: dict[str, Any],
    events: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Produce a structured post-mortem diagnosis for a single completed game."""
    evs = list(events)
    gid = str(record.get("game_id") or "")
    lineup = str(record.get("lineup") or "")
    display = str(record.get("display_name") or lineup or "unknown")
    rank = record.get("rank")
    max_round = int(record.get("max_round") or 0)
    final_level = int(record.get("final_level") or 0)
    final_gold = int(record.get("final_gold") or 0)
    final_hp = int(record.get("final_hp") or 0)
    summary = record.get("board_summary") or {}
    stats = record.get("stats") or {}

    pb = PLAYBOOKS.get(lineup)
    archetype = pb.archetype if pb else "fast8"
    primary_bond = pb.primary_bond if pb else ""
    target_tier = _target_primary_tier(lineup)

    n_units = int(summary.get("n_units") or 0)
    n_2star = int(summary.get("n_2star") or 0)
    n_3star = int(summary.get("n_3star") or 0)
    primary_cnt = int(summary.get("primary_bond_count") or 0)
    bonds = dict(summary.get("bonds") or {})

    ec = Counter(str(e.get("event") or "") for e in evs)
    deploys = ec["deploy"]
    dep_bounced = ec["deploy_bounced"]
    dep_total = deploys + dep_bounced
    dep_bounce_rate = round(dep_bounced / dep_total, 3) if dep_total > 0 else 0.0

    equips = ec["equip"]
    eq_bounced = ec["equip_bounced"]
    eq_total = equips + eq_bounced
    eq_bounce_rate = round(eq_bounced / eq_total, 3) if eq_total > 0 else 0.0

    bench_full_breaks = ec["shop_bench_full_break"]
    shop_unchanged_breaks = ec["shop_unchanged_break"]
    worker_swaps = ec["worker_swap"]
    swap_reverts = ec["deploy_swap_reverted"]
    recall_unknowns = ec["recall_unknown"]
    refreshes = ec["refresh"] + ec["free_refresh"]
    buys = ec["buy"]
    sells = ec["sell"]

    # Detect zero-click level_up spam
    lv_zero_clicks = sum(1 for e in evs if e.get("event") == "level_up" and int(e.get("clicks") or 0) == 0)

    # Detect protect/emblem items that bounced and stayed stuck in hand
    bounced_protect = sum(1 for e in evs if e.get("event") == "equip_bounced" and e.get("kind") == "protect")
    ok_protect = sum(1 for e in evs if e.get("event") == "equip" and e.get("kind") == "protect")
    emblem_bounced_by_item = Counter(
        str(e.get("item") or "")
        for e in evs
        if e.get("event") == "equip_bounced" and e.get("kind") == "emblem"
    )
    emblem_ok_by_item = Counter(
        str(e.get("item") or "")
        for e in evs
        if e.get("event") == "equip" and e.get("kind") == "emblem"
    )
    stuck_emblems = [
        item for item, cnt in emblem_bounced_by_item.items()
        if cnt >= 2 and emblem_ok_by_item.get(item, 0) == 0
    ]

    # Detect sold 4/5-cost core units (possible bench-cleanup misfire)
    sold_high_cost_core: list[str] = []
    for e in evs:
        if e.get("event") == "sell":
            rom = str(e.get("unit") or "")
            u = UNIT_BY_ROMAJI.get(rom)
            if u and u.cost >= 4 and pb and rom in pb.unit_map:
                sold_high_cost_core.append(f"R{e.get('round')}:{u.name}({u.cost}费)")

    # Extract HP curve by round to locate primary bleed phase
    hp_by_round: dict[int, int] = {}
    gold_by_round: dict[int, int] = {}
    lv_by_round: dict[int, int] = {}
    for e in evs:
        rno = e.get("round")
        if rno is None:
            continue
        r_int = int(rno)
        if e.get("hp") is not None:
            hp_by_round[r_int] = int(e["hp"])
        if e.get("gold") is not None:
            gold_by_round[r_int] = int(e["gold"])
        if e.get("level") is not None:
            lv_by_round[r_int] = int(e["level"])

    hp_early = hp_by_round.get(min((r for r in hp_by_round if r >= 10), default=0))
    hp_mid = hp_by_round.get(min((r for r in hp_by_round if r >= 18), default=0))
    bleed_phase = "endgame(R20+)"
    if hp_early is not None and hp_early <= 55:
        bleed_phase = "early(R1-R10)"
    elif hp_mid is not None and hp_mid <= 38:
        bleed_phase = "mid(R11-R19)"

    est_wasted_prep_s = round((dep_bounced + eq_bounced) * 1.6, 1)

    # ---- Findings & Severity Scoring ----
    findings: list[dict[str, Any]] = []

    def add_finding(code: str, severity: int, title: str, detail: str, suggestion: str) -> None:
        findings.append({
            "code": code,
            "severity": severity,  # 10=critical, 7=high, 4=medium
            "title": title,
            "detail": detail,
            "suggestion": suggestion,
        })

    # 1. Primary synergy gap
    if primary_bond and target_tier > 1 and primary_cnt < target_tier and max_round >= 15:
        gap = target_tier - primary_cnt
        sev = 10 if (gap == 1 and max_round >= 20) else 8
        add_finding(
            "PRIMARY_SYNERGY_SHORTFALL",
            sev,
            f"主羁绊未凑满档位（{primary_bond} {primary_cnt}/{target_tier}）",
            f"终局仅凑出 {primary_bond}={primary_cnt}（目标 {target_tier} 档），当前羁绊={bonds}。",
            "提高差1张满档的主羁绊式神买卡与换子优先级，允许用1星非主羁绊单位（含4费挂件）换出6档质变。",
        )

    # 2. Under-populated board or tracking drift
    if final_level >= 6 and n_units > 0 and n_units <= final_level - 2:
        add_finding(
            "BOARD_UNDER_POPULATED_OR_UNTRACKED",
            9,
            f"终局识别人口偏低（{n_units}/{final_level}）",
            f"等级已到 {final_level} 阶，但棋盘仅追踪到 {n_units} 个式神（部署成功 {deploys}/{dep_total}，弹回 {dep_bounced} 次）。",
            "通过棋盘中央 N/M 人口读数或首次空位弹回即时判定满人口，避免反复空拖消耗备战时间并切入换子流程。",
        )
    elif dep_bounced >= 8 and dep_bounce_rate >= 0.45:
        add_finding(
            "HIGH_DEPLOY_BOUNCE",
            8,
            f"部署弹回率过高（{dep_bounced}/{dep_total} = {int(dep_bounce_rate * 100)}%）",
            f"整局部署弹回 {dep_bounced} 次（含误换回退 {swap_reverts} 次），浪费约 {round(dep_bounced * 1.6, 1)}s 备战时间。",
            "满人口时立刻停止空位拖拽，改为显式 worker_swap 换出低星/非主羁绊单位。",
        )

    # 3. Equipment / protect / emblem bounce loops
    if bounced_protect >= 2 and ok_protect == 0:
        add_finding(
            "PROTECT_BOUNCE_LOOP",
            9,
            f"守护之印反复弹回未装备（弹回 {bounced_protect} 次）",
            "守护之印持续滞留备战席，既浪费主C保命效果又占用 1/8 备战席格位。",
            "_pick_protect_slot 必须遵守 excluded 列表并跳过白藏主自身/已带印单位，自动回退到其余高星核心。",
        )
    if stuck_emblems:
        add_finding(
            "EMBLEM_STUCK_IN_HAND",
            9,
            f"羁绊纹章反复弹回未装备（{', '.join(stuck_emblems)}）",
            f"纹章弹回统计={dict(emblem_bounced_by_item)}，但整局成功装备=0，直接导致差1张凑不齐高阶羁绊。",
            "记录每格纹章不兼容集合跨回合生效，提高纹章单回合换格尝试上限至 8 格并优先非同羁绊式神。",
        )
    elif eq_bounced >= 10 and eq_bounce_rate >= 0.45:
        add_finding(
            "HIGH_EQUIP_BOUNCE",
            7,
            f"装备弹回率偏高（{eq_bounced}/{eq_total} = {int(eq_bounce_rate * 100)}%）",
            f"御魂/纹章弹回 {eq_bounced} 次，浪费约 {round(eq_bounced * 1.6, 1)}s 备战时间。",
            "遇到满格槽位立即持久化 2/2 满装标记，优先拖给已知未满装核心位。",
        )

    # 4. Bench overflow blocking late-game rolldown
    if bench_full_breaks >= 1:
        add_finding(
            "BENCH_FULL_BLOCKED_SHOP",
            8 if bench_full_breaks >= 2 else 6,
            f"备战席满格中断买牌/D牌（{bench_full_breaks} 次）",
            "百鬼棋局备战席上限 8 格，满格时直接退出商店导致错过 4/5 费核心卡与合星。",
            "将备战席上限阈值严格对齐 8 格，7 格起主动清理冗余低价值卡；买牌遇满格时备战期自动清1格后重开商店继续买。",
        )

    # 5. Economy & unspent gold at death
    if final_gold >= 12 and (rank is None or rank >= 2):
        add_finding(
            "DIED_WITH_UNSPENT_GOLD",
            9 if final_gold >= 20 else 7,
            f"出局时残留未花金币（{final_gold}g，血量快照 {final_hp}）",
            f"决赛/残血期未把金币转化为战力（R{max_round} Lv{final_level} 余 {final_gold}g），备战期无效弹回或神经止损过早阻断了 D 牌。",
            "残血（<=40HP）及 R20+ 禁止神经模型覆盖 stop，缩短前置无效弹回耗时并加大单次升阶/D牌爆发。",
        )
    if lv_zero_clicks >= 5:
        add_finding(
            "LEVEL_UP_ZERO_CLICK_SPAM",
            7,
            f"升阶空点循环（0 点击事件 {lv_zero_clicks} 次）",
            "经济判定返回 level_up 但实际因保息阈值无法点击，反复空转浪费备战时间。",
            "保持 burst==0 立即跳出并确保 decide_economy_action 与 burst 门槛完全一致。",
        )
    if max_round >= 22 and final_level <= 7 and archetype in ("fast8", "fast9"):
        add_finding(
            "LEVEL_BEHIND_LOBBY",
            8,
            f"高回合等级落后（R{max_round} 仅 Lv{final_level}）",
            f"{archetype} 阵容在 R{max_round} 仍停留在 {final_level} 阶，难以搜出关键 4/5 费主C并凑齐 6 羁绊。",
            "R19+ 且 HP<=46 时下调保息底线至 30g，允许单回合连续点满升阶不再拖延 4 回合。",
        )

    # 6. Star-up ceiling
    if max_round >= 22:
        if archetype in ("reroll6", "reroll7") and n_3star == 0:
            add_finding(
                "REROLL_NO_3STAR",
                8,
                f"赌狗阵容未追出任何 3 星（{display}，2星={n_2star}，3星=0）",
                f"R{max_round} 结束仍为 0 个三星核心，后期数值打不过对手 9 阶高费阵容。",
                "卡在目标 D 牌等级时减少非核心购入、提前清理备战席留足追三对子位。",
            )
        elif archetype in ("fast8", "fast9") and n_2star < 4 and n_3star == 0:
            add_finding(
                "LOW_STAR_CEILING",
                7,
                f"决赛圈星级偏低（2星仅 {n_2star} 个，3星=0）",
                f"R{max_round} Lv{final_level} 仅有 {n_2star} 个二星，高费主C缺少二星锁血能力。",
                "保护 4/5 费对子不被清仓误卖，并优先把金币集中用于 8/9 阶主C搜卡与升二。",
            )

    if sold_high_cost_core:
        add_finding(
            "SOLD_HIGH_COST_CORE",
            8,
            f"备战清理疑似误卖高费核心（{', '.join(sold_high_cost_core[:4])}）",
            "在冲刺 2 星阶段把阵容内 4/5 费对子卖掉，直接拖慢终局上限。",
            "plan_bench_sells 严格保护 4/5 费对子（copies==2），优先卖非阵容卡与 1~2 费冗余卡。",
        )

    if bleed_phase != "endgame(R20+)" and (rank is None or rank >= 4):
        add_finding(
            "EARLY_OR_MID_HP_BLEED",
            6,
            f"失血过早（主失血段：{bleed_phase}）",
            f"R10 附近血量={hp_early}，R18 附近血量={hp_mid}，进入决赛圈容错太低。",
            "前中期避免裸空人口并尽早合出 2 星打工/前排，防止还没到 8/9 阶就被提前抬走。",
        )

    findings.sort(key=lambda f: (-f["severity"], f["code"]))
    needs_review = (rank != 1)
    top_actions = [f["suggestion"] for f in findings[:3]]

    return {
        "ts": _now_iso(),
        "game_id": gid,
        "lineup": lineup,
        "display_name": display,
        "archetype": archetype,
        "rank": rank,
        "is_first_place": rank == 1,
        "needs_review": needs_review,
        "max_round": max_round,
        "final_level": final_level,
        "final_gold": final_gold,
        "final_hp": final_hp,
        "metrics": {
            "n_units": n_units,
            "n_2star": n_2star,
            "n_3star": n_3star,
            "primary_bond": primary_bond,
            "primary_bond_count": primary_cnt,
            "primary_bond_target": target_tier,
            "deploys_ok": deploys,
            "deploys_bounced": dep_bounced,
            "deploy_bounce_rate": dep_bounce_rate,
            "equips_ok": equips,
            "equips_bounced": eq_bounced,
            "equip_bounce_rate": eq_bounce_rate,
            "bench_full_breaks": bench_full_breaks,
            "shop_unchanged_breaks": shop_unchanged_breaks,
            "worker_swaps": worker_swaps,
            "swap_reverts": swap_reverts,
            "recall_unknowns": recall_unknowns,
            "buys": buys,
            "sells": sells,
            "refreshes": refreshes,
            "lv_zero_clicks": lv_zero_clicks,
            "bounced_protect": bounced_protect,
            "stuck_emblems": stuck_emblems,
            "sold_high_cost_core": sold_high_cost_core,
            "bleed_phase": bleed_phase,
            "est_wasted_prep_s": est_wasted_prep_s,
            "stats_recorded": stats,
        },
        "findings": findings,
        "top_actions": top_actions,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except ValueError:
            continue
    return out


def format_postmortem_markdown(
    latest: dict[str, Any],
    recent_non_first: list[dict[str, Any]],
) -> str:
    """Render concise Chinese Markdown report for the latest non-#1 match + rolling trend."""
    m = latest.get("metrics") or {}
    lines: list[str] = [
        "# 百鬼棋局（chess_pro）未登顶自动复盘报告",
        "",
        f"- **更新时间**：{latest.get('ts')}",
        f"- **最近一局**：`{latest.get('game_id')}`（{latest.get('display_name')} / `{latest.get('archetype')}`）",
        f"- **终局成绩**：第 **{latest.get('rank') or '?'}** 名 ｜ R{latest.get('max_round')} ｜ Lv{latest.get('final_level')} ｜ 余钱 {latest.get('final_gold')}g ｜ 快照血量 {latest.get('final_hp')}",
        f"- **阵容与星级**：识别人口 {m.get('n_units')}/{latest.get('final_level')} ｜ 2星={m.get('n_2star')} / 3星={m.get('n_3star')} ｜ 主羁绊 {m.get('primary_bond')} {m.get('primary_bond_count')}/{m.get('primary_bond_target')}",
        f"- **操作效率**：部署 {m.get('deploys_ok')}/{int(m.get('deploys_ok', 0)) + int(m.get('deploys_bounced', 0))}（弹回率 {int(float(m.get('deploy_bounce_rate', 0)) * 100)}%）｜ 装备 {m.get('equips_ok')}/{int(m.get('equips_ok', 0)) + int(m.get('equips_bounced', 0))}（弹回率 {int(float(m.get('equip_bounce_rate', 0)) * 100)}%）｜ 满席中断 {m.get('bench_full_breaks')} 次 ｜ 估算浪费备战时间 ~{m.get('est_wasted_prep_s')}s",
        "",
        "## 本局核心失利点（按优先级排序）",
        "",
    ]
    findings = latest.get("findings") or []
    if not findings:
        lines.append("- 本局操作指标无明显硬伤，主要为对手决赛圈成型上限更高或来牌方差。")
    else:
        for idx, f in enumerate(findings, 1):
            lines.append(f"{idx}. **[P{f['severity']}] {f['title']}** (`{f['code']}`)")
            lines.append(f"   - 现象：{f['detail']}")
            lines.append(f"   - 优化：{f['suggestion']}")

    if recent_non_first:
        n = len(recent_non_first)
        issue_counts = Counter(
            f["code"] for pm in recent_non_first for f in (pm.get("findings") or [])
        )
        issue_titles = {
            f["code"]: f["title"].split("（")[0]
            for pm in recent_non_first
            for f in (pm.get("findings") or [])
        }
        avg_dep_b = sum(float((pm.get("metrics") or {}).get("deploy_bounce_rate") or 0.0) for pm in recent_non_first) / n
        avg_eq_b = sum(float((pm.get("metrics") or {}).get("equip_bounce_rate") or 0.0) for pm in recent_non_first) / n
        avg_gold = sum(int(pm.get("final_gold") or 0) for pm in recent_non_first) / n
        lines.extend([
            "",
            f"## 近 {n} 局未登顶高频共性瓶颈",
            "",
            f"- 平均部署弹回率：**{avg_dep_b * 100:.1f}%** ｜ 平均装备弹回率：**{avg_eq_b * 100:.1f}%** ｜ 出局平均余钱：**{avg_gold:.1f}g**",
            "",
            "| 瓶颈代码 | 出现频次 | 占比 | 问题概览 |",
            "|---|---:|---:|---|",
        ])
        for code, cnt in issue_counts.most_common(10):
            lines.append(f"| `{code}` | {cnt}/{n} | {cnt / n * 100:.0f}% | {issue_titles.get(code, code)} |")

    return "\n".join(lines) + "\n"


def record_postmortem(
    record: dict[str, Any],
    events: Optional[Iterable[dict[str, Any]]] = None,
    *,
    postmortem_log: Path = POSTMORTEM_LOG,
    report_md: Path = LATEST_REPORT_MD,
    events_log: Path = EVENTS_LOG,
) -> Optional[dict[str, Any]]:
    """Run post-mortem when rank != 1, append to postmortems.jsonl, and refresh latest Markdown report."""
    if record.get("rank") == 1:
        return None
    gid = str(record.get("game_id") or "")
    if events is None:
        all_evs = _load_jsonl(events_log)
        evs = [e for e in all_evs if str(e.get("game_id") or "") == gid]
    else:
        evs = list(events)

    pm = analyze_match_postmortem(record, evs)
    postmortem_log.parent.mkdir(parents=True, exist_ok=True)
    with postmortem_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(pm, ensure_ascii=False) + "\n")

    recent = [r for r in _load_jsonl(postmortem_log) if r.get("needs_review")][-10:]
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(format_postmortem_markdown(pm, recent), encoding="utf-8")
    return pm


def backfill_recent_postmortems(
    last_n: int = 15,
    *,
    games_log: Path = GAMES_LOG,
    events_log: Path = EVENTS_LOG,
    postmortem_log: Path = POSTMORTEM_LOG,
    report_md: Path = LATEST_REPORT_MD,
) -> list[dict[str, Any]]:
    """Backfill structured post-mortems for recent non-#1 games that have not been reviewed yet."""
    games = _load_jsonl(games_log)
    if last_n > 0:
        games = games[-last_n:]
    existing_ids = {str(r.get("game_id") or "") for r in _load_jsonl(postmortem_log)}
    by_gid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in _load_jsonl(events_log):
        by_gid[str(ev.get("game_id") or "")].append(ev)

    created: list[dict[str, Any]] = []
    for g in games:
        if g.get("rank") == 1:
            continue
        gid = str(g.get("game_id") or "")
        if gid in existing_ids:
            continue
        pm = analyze_match_postmortem(g, by_gid.get(gid, []))
        postmortem_log.parent.mkdir(parents=True, exist_ok=True)
        with postmortem_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(pm, ensure_ascii=False) + "\n")
        existing_ids.add(gid)
        created.append(pm)

    all_pms = [r for r in _load_jsonl(postmortem_log) if r.get("needs_review")]
    if all_pms:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(format_postmortem_markdown(all_pms[-1], all_pms[-10:]), encoding="utf-8")
    return created


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze non-#1 chess_pro matches and emit post-mortem reports.")
    parser.add_argument("--last", type=int, default=15, help="Number of recent games to inspect (0=all).")
    parser.add_argument("--write-report", action="store_true", help="Backfill postmortems.jsonl and refresh latest report.")
    args = parser.parse_args(argv)
    if args.write_report:
        created = backfill_recent_postmortems(last_n=args.last)
        print(f"Backfilled {len(created)} post-mortems -> {POSTMORTEM_LOG}")
        if LATEST_REPORT_MD.is_file():
            print(LATEST_REPORT_MD.read_text(encoding="utf-8"))
        return 0
    games = _load_jsonl(GAMES_LOG)
    if args.last > 0:
        games = games[-args.last:]
    by_gid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in _load_jsonl(EVENTS_LOG):
        by_gid[str(ev.get("game_id") or "")].append(ev)
    non_first = [analyze_match_postmortem(g, by_gid.get(str(g.get("game_id") or ""), [])) for g in games if g.get("rank") != 1]
    if non_first:
        print(format_postmortem_markdown(non_first[-1], non_first))
    else:
        print("All inspected games finished 1st place!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
