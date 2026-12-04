"""Read-only evaluation of the chess knowledge prior.

Two useful views:

  * knowledge-only: what would the corpus heuristic do on every traced
    tactical event, and how often does it match the OAS expert?
  * fallback sweep: the RL advisor only falls back to knowledge below a
    confidence threshold.  Sweep that threshold offline to see the tradeoff
    before changing ``KNOWLEDGE_CONF_THRESHOLD``.

This tool never drives the game and never writes model files.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.chess_brain import load_games
from tools.chess_knowledge import knowledge_action
from trace.chess_features import action_of


def _tactical_events(data_dir: Path):
    for game in load_games(data_dir):
        for event in game["events"]:
            expert = action_of(event)
            if expert is not None:
                yield event, expert


def evaluate_knowledge(events):
    total = agree = 0
    per_expert = collections.defaultdict(lambda: [0, 0])
    pred_dist = collections.Counter()
    confusion = collections.Counter()
    for event, expert in events:
        ka = knowledge_action(event)
        pred = ka.get("action")
        total += 1
        hit = pred == expert
        agree += int(hit)
        per_expert[expert][0] += int(hit)
        per_expert[expert][1] += 1
        pred_dist[pred] += 1
        confusion[(expert, pred)] += 1

    print(f"knowledge-only: {agree}/{total} ({agree / max(total, 1):.1%})")
    print("  per expert:")
    for name, (hits, n) in sorted(per_expert.items()):
        print(f"    {name:<10} {hits:>4}/{n:<4} ({hits / n:.1%})")
    print(f"  predicted distribution: {dict(pred_dist)}")
    print("  top confusions:")
    for (expert, pred), n in confusion.most_common(8):
        print(f"    expert={expert:<10} pred={str(pred):<10} n={n}")
    return total, agree


def sweep_threshold(events, thresholds):
    try:
        from tools.chess_advisor import ChessAdvisor
    except Exception as exc:
        print(f"advisor unavailable, skip sweep: {exc}")
        return
    advisor = ChessAdvisor()
    rows = []
    for event, expert in events:
        adv = advisor.advise(event)
        ka = knowledge_action(event)
        rows.append((expert, adv.get("action"), float(adv.get("confidence") or 0.0),
                     ka.get("action")))
    print("threshold sweep (knowledge used only when RL confidence < threshold):")
    for t in thresholds:
        hits = used = 0
        for expert, rl, conf, kn in rows:
            use_kn = bool(kn) and conf < t
            pred = kn if use_kn else rl
            used += int(use_kn)
            hits += int(pred == expert)
        print(f"  t={t:.2f}  used={used:>3}  agreement={hits}/{len(rows)} "
              f"({hits / max(len(rows), 1):.1%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "live"))
    ap.add_argument("--thresholds", default="0.35,0.5,0.7,0.9,1.01",
                    help="comma-separated confidence thresholds")
    ap.add_argument("--no-advisor", action="store_true",
                    help="knowledge-only evaluation; do not load the RL advisor")
    args = ap.parse_args()

    events = list(_tactical_events(Path(args.data_dir)))
    print(f"tactical events: {len(events)}")
    evaluate_knowledge(events)
    if not args.no_advisor:
        thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
        sweep_threshold(events, thresholds)


if __name__ == "__main__":
    main()
