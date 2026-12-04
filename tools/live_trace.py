"""Turn the read-only OAS JSONL trace into outcome-labeled datasets.

The OAS recorder writes events, not training rows. This module groups those
events into Chess games / DraftDuel matches and joins every decision or pick
with the final result, so a later value model or ranker can learn from
outcomes rather than imitating clicks.

Examples:
    python tools/live_trace.py --summary
    python tools/live_trace.py --export-dir datasets/live
    python tools/live_trace.py --since 2026-10-22 --export-dir datasets/live
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE_DIR = ROOT / "data" / "live"
DEFAULT_EXPORT_DIR = ROOT / "datasets" / "live"


def trace_files(trace_dir: Path, since: str | None = None) -> list[Path]:
    files = sorted(Path(trace_dir).glob("*.jsonl"))
    if since:
        files = [path for path in files if path.stem >= since]
    return files


def read_events(paths: Iterable[Path]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        events.append(event)
        except (OSError, UnicodeDecodeError):
            continue
    return events


def group_episodes(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group events into games/matches without assuming run_id uniqueness.

    A new start event always begins a new episode, even if a prior episode of
    the same task never emitted its end event. That makes a crashed or
    interrupted OAS run harmless to the dataset builder.
    """
    groups: list[dict[str, Any]] = []
    current: dict[tuple[Any, Any], dict[str, Any]] = {}
    for event in events:
        task = event.get("task")
        kind = event.get("event")
        if not task:
            continue
        key = (event.get("run_id"), task)
        if kind in ("game_start", "match_start"):
            group = {
                "id": f"{task}-{len(groups) + 1}",
                "task": task,
                "run_id": event.get("run_id"),
                "start_ts": event.get("ts"),
                "number": event.get("game", event.get("match")),
                "events": [event],
            }
            groups.append(group)
            current[key] = group
            continue
        group = current.get(key)
        if group is None:
            if kind not in {
                "decision", "game_end", "offers", "pick", "lineup",
                "battle_result", "match_end", "shop_scan", "shop_purchase",
            }:
                continue
            group = {
                "id": f"{task}-{len(groups) + 1}",
                "task": task,
                "run_id": event.get("run_id"),
                "start_ts": event.get("ts"),
                "number": event.get("game", event.get("match")),
                "events": [],
            }
            groups.append(group)
            current[key] = group
        group["events"].append(event)
        if kind in ("game_end", "match_end"):
            current.pop(key, None)
    return groups


def _last(events: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    for event in reversed(events):
        if event.get("event") == kind:
            return event
    return None


def _chess_state(decision: dict[str, Any]) -> dict[str, Any]:
    observation = decision.get("observation") or {}
    board = decision.get("board") or {}
    flags = decision.get("flags") or {}
    return {
        "round": decision.get("round"),
        "mode": decision.get("mode"),
        "mode_normalized": decision.get("mode_normalized"),
        "phase": decision.get("phase"),
        "prep_done": bool(decision.get("prep_done")),
        "gold": observation.get("gold"),
        "level": observation.get("level"),
        "remaining_seconds": observation.get("remaining_seconds"),
        "in_game": observation.get("in_game"),
        "lineup": decision.get("lineup"),
        "board": {
            "names": board.get("lineup") or [],
            "positions": board.get("positions") or {},
            "attributes": board.get("attributes") or {},
            "deployed_positions": board.get("deployed_positions") or [],
        },
        "hand": decision.get("hand") or {},
        "flags": flags,
    }


def chess_rows(groups: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in groups:
        if group["task"] != "Chess":
            continue
        end = _last(group["events"], "game_end")
        if not end:
            continue
        rank = end.get("rank")
        if not isinstance(rank, int) or not 1 <= rank <= 8:
            continue
        shop = None
        for event in group["events"]:
            if event.get("event") == "shop_scan":
                shop = {
                    "slots": event.get("slots"),
                    "targets": event.get("targets"),
                    "gold": event.get("gold"),
                }
            if event.get("event") != "decision":
                continue
            rows.append({
                "episode": group["id"],
                "run_id": group["run_id"],
                "number": group["number"],
                "round": event.get("round"),
                "action": event.get("action"),
                "state": _chess_state(event),
                "shop": shop,
                "outcome": {"rank": rank, "top4": rank <= 4},
            })
    return rows


def draft_rows(groups: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in groups:
        if group["task"] != "DraftDuel":
            continue
        result_event = None
        for event in group["events"]:
            if (event.get("event") == "match_end"
                    and event.get("result") in ("win", "loss")):
                result_event = event
        if result_event is None:
            for event in group["events"]:
                if (event.get("event") == "battle_result"
                        and event.get("result") in ("win", "loss")):
                    result_event = event
                    break
        if result_event is None:
            continue
        result = result_event["result"]
        offers_by_round = {
            event.get("round"): event.get("offers") or []
            for event in group["events"] if event.get("event") == "offers"
        }
        lineup_event = _last(group["events"], "lineup") or {}
        for event in group["events"]:
            if event.get("event") != "pick":
                continue
            rows.append({
                "episode": group["id"],
                "run_id": group["run_id"],
                "number": group["number"],
                "round": event.get("round"),
                "chosen": event.get("chosen"),
                "score": event.get("score"),
                "reasons": event.get("reasons") or [],
                "souls": event.get("souls") or [],
                "position": event.get("position"),
                "accepted": bool(event.get("accepted")),
                "team": event.get("team") or [],
                "offers": offers_by_round.get(event.get("round"), []),
                "lineup": lineup_event.get("lineup") or [],
                "lineup_source": lineup_event.get("source"),
                "outcome": {"result": result, "win": result == "win"},
            })
    return rows


def summarize(groups: Iterable[dict[str, Any]]) -> dict[str, Any]:
    groups = list(groups)
    chess_games = 0
    chess_top4 = 0
    chess_ranks: list[int] = []
    draft_wins = 0
    draft_losses = 0
    actions: Counter[str] = Counter()
    for group in groups:
        if group["task"] == "Chess":
            end = _last(group["events"], "game_end")
            rank = end.get("rank") if end else None
            if isinstance(rank, int) and 1 <= rank <= 8:
                chess_games += 1
                chess_ranks.append(rank)
                chess_top4 += int(rank <= 4)
            for event in group["events"]:
                if event.get("event") == "decision":
                    actions[str(event.get("action"))] += 1
        elif group["task"] == "DraftDuel":
            result = next((
                event.get("result") for event in reversed(group["events"])
                if event.get("event") == "match_end"
                and event.get("result") in ("win", "loss")
            ), None)
            if result is None:
                result = next((
                    event.get("result") for event in group["events"]
                    if event.get("event") == "battle_result"
                    and event.get("result") in ("win", "loss")
                ), None)
            if result == "win":
                draft_wins += 1
            elif result == "loss":
                draft_losses += 1
    draft_total = draft_wins + draft_losses
    return {
        "episodes": len(groups),
        "chess": {
            "games": chess_games,
            "top4": chess_top4,
            "top4_rate": round(chess_top4 / chess_games, 4) if chess_games else None,
            "avg_rank": round(sum(chess_ranks) / len(chess_ranks), 3)
            if chess_ranks else None,
            "decisions": sum(actions.values()),
            "actions": dict(actions.most_common()),
        },
        "draft": {
            "matches": draft_total,
            "wins": draft_wins,
            "losses": draft_losses,
            "win_rate": round(draft_wins / draft_total, 4) if draft_total else None,
            "picks": sum(1 for group in groups if group["task"] == "DraftDuel"
                         for event in group["events"]
                         if event.get("event") == "pick"),
        },
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", default=str(DEFAULT_TRACE_DIR))
    parser.add_argument("--since", help="first YYYY-MM-DD file to read")
    parser.add_argument("--summary", action="store_true",
                        help="print the event/outcome summary (default)")
    parser.add_argument("--export-dir", help="write chess_decisions.jsonl and draft_picks.jsonl")
    args = parser.parse_args(argv)

    files = trace_files(Path(args.trace_dir), args.since)
    events = read_events(files)
    groups = group_episodes(events)
    summary = summarize(groups)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.export_dir:
        chess = chess_rows(groups)
        draft = draft_rows(groups)
        chess_path = Path(args.export_dir) / "chess_decisions.jsonl"
        draft_path = Path(args.export_dir) / "draft_picks.jsonl"
        write_jsonl(chess_path, chess)
        write_jsonl(draft_path, draft)
        print(f"wrote {len(chess)} chess rows -> {chess_path}")
        print(f"wrote {len(draft)} draft rows -> {draft_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
