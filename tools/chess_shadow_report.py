"""Shadow report: would the chess brain have played better than OAS?

Replays every traced tactical event through the trained brain and compares
its suggestion with the action the OAS expert actually took. The decisive
question is not raw agreement but outcome separation: do games where the
brain disagreed with the expert end worse (or better) than games where they
agreed? Until that evidence exists, the brain stays in shadow mode.

Usage:
  python tools/chess_shadow_report.py            # print report
  python tools/chess_shadow_report.py --write    # also write md/json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trace.chess_features import action_of
from tools.chess_advisor import ChessAdvisor
from tools.chess_brain import load_games

KIND_LABEL = {"buy": "buy", "buy_ok": "buy", "refresh": "refresh",
              "level_up": "level_up", "deploy": "deploy",
              "deploy_one": "deploy", "equip_soul": "equip_soul",
              "bean": "bean"}


def build_report(data_dir: Path, advisor: ChessAdvisor) -> dict:
    games = load_games(data_dir)
    rows = []
    for game in games:
        rank = game["rank"]
        agree = disagree = 0
        by_action = defaultdict(lambda: [0, 0])   # action -> [agree, total]
        for event in game["events"]:
            actual = action_of(event)
            if actual is None:
                continue
            advice = advisor.advise(event)
            suggested = advice["action"]
            hit = suggested == actual
            agree += int(hit)
            disagree += int(not hit)
            stat = by_action[actual]
            stat[1] += 1
            stat[0] += int(hit)
        rows.append({
            "game": game["events"][0].get("game") if game["events"] else None,
            "rank": rank, "top4": rank <= 4,
            "agree": agree, "disagree": disagree,
            "total": agree + disagree,
            "by_action": {k: v for k, v in by_action.items()},
        })

    total_events = sum(r["total"] for r in rows)
    total_agree = sum(r["agree"] for r in rows)
    top4 = [r for r in rows if r["top4"]]
    rest = [r for r in rows if not r["top4"]]

    def rate(rows_, key):
        vals = [r[key] / r["total"] for r in rows_ if r["total"]]
        return (sum(vals) / len(vals)) if vals else None

    # Per-action recall across all games.
    per_action = defaultdict(lambda: [0, 0])
    for r in rows:
        for action, (hits, n) in r["by_action"].items():
            per_action[action][0] += hits
            per_action[action][1] += n

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "games": len(rows),
        "events": total_events,
        "agreement": (total_agree / total_events) if total_events else None,
        "top4_games": len(top4),
        "rest_games": len(rest),
        "disagree_rate_top4": rate(top4, "disagree"),
        "disagree_rate_rest": rate(rest, "disagree"),
        "per_action": {k: {"hit": v[0], "n": v[1],
                           "recall": v[0] / v[1] if v[1] else None}
                       for k, v in sorted(per_action.items())},
        "rows": rows,
    }
    return report


def render_md(report: dict) -> str:
    lines = [
        "# 棋局大脑影子报告 (brain vs OAS expert)",
        "",
        f"- generated: {report['generated_at']}",
        f"- games: {report['games']}  events: {report['events']}  "
        f"agreement: {report['agreement']:.1%}" if report["agreement"] is not None
        else f"- games: {report['games']}  events: {report['events']}",
        "",
        "## 每个动作族：大脑与专家的一致率",
        "",
        "| action | n | recall |",
        "|---|---:|---:|",
    ]
    for action, stat in report["per_action"].items():
        rec = f"{stat['recall']:.0%}" if stat["recall"] is not None else "n/a"
        lines.append(f"| {action} | {stat['n']} | {rec} |")
    lines += [
        "",
        "## 关键证据：分歧率与对局结果的关系",
        "",
        "如果大脑的建议真的更好，那么它分歧的对局应该系统性好于（或差于）"
        "一致的对局——这是放权前必须看到的信号。",
        "",
        f"- top4 局平均分歧率: {report['disagree_rate_top4']}",
        f"- 淘汰局平均分歧率: {report['disagree_rate_rest']}",
        "",
        "## 逐局",
        "",
        "| game | rank | top4 | agree | disagree | rate |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for r in report["rows"]:
        rate_str = f"{r['agree'] / r['total']:.0%}" if r["total"] else "n/a"
        lines.append(f"| {r['game']} | {r['rank']} | {'Y' if r['top4'] else '-'} "
                     f"| {r['agree']} | {r['disagree']} | {rate_str} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "live"))
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    advisor = ChessAdvisor()
    report = build_report(Path(args.data_dir), advisor)
    print(f"games={report['games']} events={report['events']} "
          f"agreement={report['agreement']}")
    print("per-action recall (brain vs expert):")
    for action, stat in report["per_action"].items():
        rec = f"{stat['recall']:.0%}" if stat["recall"] is not None else "n/a"
        print(f"  {action:<12} {stat['hit']}/{stat['n']} ({rec})")
    print(f"disagree rate: top4={report['disagree_rate_top4']} "
          f"rest={report['disagree_rate_rest']}")
    if args.write:
        md = ROOT / "models" / "chess_shadow_report.md"
        md.write_text(render_md(report), encoding="utf-8")
        js = ROOT / "models" / "chess_shadow_report.json"
        js.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                      encoding="utf-8")
        print(f"written: {md}")


if __name__ == "__main__":
    main()
