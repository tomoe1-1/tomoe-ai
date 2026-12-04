"""A/B report for the model-takeover experiment.

Joins the three trace streams that the takeover experiment produces:

  1. ``chess_control``  -- every takeover decision (position, model action,
     confidence, what the automation was going to do, whether the model's
     action really happened);
  2. ``tactical_result`` -- the ``took_effect`` verdict for the action that
     was actually taken, which arrives one decision later;
  3. ``game_start`` / ``game_end`` -- the per-game rank.

The output answers the only question that matters for the milestone: does
letting the policy head drive change the result, and did any takeover
actually happen?

Usage:
    python tools/chess_control_report.py [--data-dir F:\\tomoe-ai\\data\\live]
                                         [--control-run RUN_ID]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The safety envelope: the model may command these families at >= min_conf,
# and never these two.
ALLOWED = ("buy", "deploy", "bean", "equip_soul")
FORBIDDEN = ("refresh", "level_up")


def load(data_dir: Path):
    control, results, starts, ends = [], [], [], []
    for path in sorted(Path(data_dir).glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("task") != "Chess":
                    continue
                name = ev.get("event")
                if name == "chess_control":
                    control.append(ev)
                elif name == "tactical_result":
                    results.append(ev)
                elif name == "game_start":
                    starts.append(ev)
                elif name == "game_end":
                    ends.append(ev)
    return control, results, starts, ends


def attach_effect(control: list, results: list) -> list:
    """Attach the took_effect verdict of the action that was really taken.

    The control record is written when the decision is made; the
    ``tactical_result`` that carries ``took_effect`` for that action is
    written later. Within one run the two streams are ordered, so the
    verdict of the next result after a decision is the one that belongs to
    it.
    """
    by_run = defaultdict(list)
    for r in results:
        by_run[r.get("run_id")].append(r)

    for c in control:
        c = c  # noqa: PLW2901
        c["effect_verdict"] = None
        c["effect_kind"] = None
        if not c.get("executed"):
            continue
        run = c.get("run_id")
        later = [r for r in by_run.get(run, [])
                 if (r.get("ts") or "") >= (c.get("ts") or "")]
        later.sort(key=lambda r: r.get("ts") or "")
        if later:
            c["effect_kind"] = later[0].get("kind")
            c["effect_verdict"] = later[0].get("took_effect")
    return control


def is_genuine(rec: dict) -> bool:
    """True when the record came from a real game, not from the test suite.

    The dry-run unit tests drive :func:`decide` with a fake owner, so their
    records have no real position behind them (no frame id). They are still
    written to the live trace, so every report has to separate them -- a
    takeover "executed" by a fake owner proves nothing about the game.
    """
    obs = (rec.get("features") or {}).get("observation") or {}
    return obs.get("frame_id") is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "live"))
    ap.add_argument("--control-run", default=None,
                    help="only report this run_id (the experiment game)")
    ap.add_argument("--min-confidence", type=float, default=0.85)
    args = ap.parse_args()

    control, results, starts, ends = load(Path(args.data_dir))
    control = attach_effect(control, results)
    n_artifacts = sum(1 for c in control if not is_genuine(c))
    control = [c for c in control if is_genuine(c)]
    if n_artifacts:
        print(f"(skipped {n_artifacts} dry-run test records: no real position "
              f"behind them)")
        print()

    if args.control_run:
        control = [c for c in control if c.get("run_id") == args.control_run]
        starts = [s for s in starts if s.get("run_id") == args.control_run]
        ends = [e for e in ends if e.get("run_id") == args.control_run]

    # ---- per-run summary
    runs = defaultdict(lambda: {"control": 0, "takeover": 0, "executed": 0,
                                 "reasons": Counter(), "games": set()})
    for c in control:
        r = runs[c.get("run_id")]
        r["control"] += 1
        r["reasons"][c.get("reason")] += 1
        if c.get("decision") == "takeover":
            r["takeover"] += 1
        if c.get("executed"):
            r["executed"] += 1
        if c.get("game") is not None:
            r["games"].add(c.get("game"))
    for s in starts:
        runs[s.get("run_id")]["games"].add(s.get("game"))

    print("=" * 72)
    print("1. takeover decisions per run")
    print("=" * 72)
    for run, r in sorted(runs.items(), key=lambda kv: -kv[1]["control"]):
        print(f"  run {run}: decisions={r['control']} "
              f"takeover_decisions={r['takeover']} executed={r['executed']}")
        for reason, n in r["reasons"].most_common():
            print(f"      {reason:26s} {n}")

    # ---- the takeovers themselves
    print()
    print("=" * 72)
    print("2. every takeover decision (position / model action / outcome)")
    print("=" * 72)
    real = [c for c in control if c.get("decision") == "takeover"]
    if not real:
        print("  (none)")
    for c in real:
        print(f"  {c.get('ts')} game={c.get('game')} round={c.get('round')}")
        print(f"      planned(automation) = {c.get('planned_action')}")
        print(f"      model action        = {c.get('model_action')} "
              f"conf={c.get('confidence')} value_top4={c.get('value_top4')}")
        print(f"      decision={c.get('decision')} reason={c.get('reason')} "
              f"executed={c.get('executed')} effect={c.get('effect')}")
        if c.get("effect_verdict") is not None:
            print(f"      -> took_effect={c.get('effect_verdict')} "
                  f"(kind={c.get('effect_kind')})")
        feats = c.get("features") or {}
        obs = feats.get("observation") or {}
        print(f"      position: gold={obs.get('gold')} level={obs.get('level')} "
              f"mode={obs.get('mode')} phase={feats.get('phase')}")

    # ---- did any takeover change the action, and did it work?
    print()
    print("=" * 72)
    print("3. takeover outcome summary")
    print("=" * 72)
    overrides = [c for c in real
                 if c.get("model_action") != c.get("planned_action")]
    print(f"  takeover decisions:            {len(real)}")
    print(f"  of which a real override:     {len(overrides)}")
    print(f"  executed (clicked for real):   "
          f"{sum(1 for c in real if c.get('executed'))}")
    print(f"  dry_run (nothing clicked):     "
          f"{sum(1 for c in real if c.get('effect') == 'dry_run')}")
    verdicts = Counter(c.get("effect_verdict") for c in overrides
                       if c.get("executed"))
    print(f"  took_effect of executed overrides: {dict(verdicts)}")
    if overrides:
        print("  override pairs (automation -> model):")
        for (p, m), n in Counter((c.get("planned_action"),
                                  c.get("model_action"))
                                 for c in overrides).most_common():
            print(f"      {p:12s} -> {m:12s} {n}")

    # ---- did the model ever try to touch a forbidden family?
    print()
    print("=" * 72)
    print("4. safety-envelope audit")
    print("=" * 72)
    viol = [c for c in control
            if c.get("decision") == "takeover"
            and c.get("model_action") in FORBIDDEN]
    print(f"  takeovers of a FORBIDDEN family (must be 0): {len(viol)}")
    over = [c for c in control
            if c.get("decision") == "takeover"
            and isinstance(c.get("confidence"), (int, float))
            and c.get("confidence") < args.min_confidence]
    print(f"  takeovers below min_confidence (must be 0):   {len(over)}")
    forced = [c for c in control
              if c.get("decision") == "takeover"
              and c.get("model_action") not in ALLOWED]
    print(f"  takeovers outside the allowed set (must be 0): {len(forced)}")
    per_game = Counter()
    for c in real:
        if c.get("executed"):
            per_game[(c.get("run_id"), c.get("game"))] += 1
    over_budget = {k: v for k, v in per_game.items() if v > 12}
    print(f"  games over the 12-takeover budget: {over_budget or 'none'}")

    # ---- game results
    print()
    print("=" * 72)
    print("5. game results")
    print("=" * 72)
    ranks = []
    for e in ends:
        rank = e.get("rank")
        if rank is None:
            continue
        ranks.append((e.get("run_id"), e.get("game"), rank, e.get("ts")))
    for run, game, rank, ts in ranks:
        tag = ""
        if run in runs and runs[run]["takeover"]:
            tag = "  <-- had takeover decisions"
        print(f"  {run} game={game} rank={rank} end={ts}{tag}")
    if ranks:
        rs = [r[2] for r in ranks]
        top4 = sum(1 for r in rs if r <= 4)
        print(f"\n  games with rank: {len(rs)}  top4={top4} "
              f"({top4/len(rs):.1%})  avg_rank={sum(rs)/len(rs):.2f}")
    else:
        print("  (no finished games yet)")

    # ---- compare the experiment run against the automation baseline
    print()
    print("=" * 72)
    print("6. experiment vs automation baseline")
    print("=" * 72)
    exp = [r for r in ranks
           if args.control_run is None or r[0] == args.control_run]
    base = [r for r in ranks
            if args.control_run is None or r[0] != args.control_run]
    if not exp:
        print("  no experiment game has finished yet -> "
              "SAMPLE INSUFFICIENT, no conclusion")
    if exp:
        er = [r[2] for r in exp]
        print(f"  experiment games: n={len(er)} ranks={er} "
              f"top4={sum(1 for r in er if r<=4)} "
              f"avg={sum(er)/len(er):.2f}")
    if base:
        br = [r[2] for r in base]
        print(f"  automation games: n={len(br)} top4={sum(1 for r in br if r<=4)} "
              f"({sum(1 for r in br if r<=4)/len(br):.1%}) "
              f"avg={sum(br)/len(br):.2f}")
    if exp and len(exp) < 3:
        print("\n  >> fewer than 3 experiment games: any rank difference is "
              "noise, not skill. Do not conclude.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
