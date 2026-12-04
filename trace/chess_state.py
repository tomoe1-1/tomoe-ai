"""Chess / DraftDuel decision-state extraction (read-only, no device).

The review identified the root cause of the Chess strategy model's poor
performance (held-out top-1 ~27%): the policy is trained only on
(page, prev_target) symbolic features, but a Chess decision depends on
*game state* (round, mode, phase, preparation flag, and — crucially — the
economic/board state: gold, shop, hand, lineup) that the distillation
pipeline never feeds in.

This module extracts every explicit `Decision` event OAS already logs
(`Chess decision: round=.., mode=.., phase=.., prep_done=.., action=..`)
and the associated `ChipRead` events, so we can:

  * quantify how many real decision points exist in the logs,
  * see the action distribution per (mode, phase),
  * and make explicit which state fields are MISSING from the logs
    (gold / hand / lineup / shop) — those require an OAS runtime hook
    (reading the live Chess page objects), not more log replay.

It does NOT modify OAS and needs no emulator. It is the first step of the
review's "棋牌 state provider" line.

For live collection, OAS now writes read-only JSONL events to
``data/live/YYYY-MM-DD.jsonl`` (see ``OAS/.../module/tomoe_trace.py``).
``tools/live_trace.py`` joins those decisions to game outcomes. Hand-card
detail is still the main missing field; shop scans and the board snapshot are
already captured.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import List, Optional

# Import path may be relative (within trace) or absolute (tools).
try:
    from .episodes import Episode
    from .parse import parse_file
    from .schema import Decision, ChipRead
except ImportError:  # when run as a top-level script via tools
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from trace.episodes import Episode
    from trace.parse import parse_file
    from trace.schema import Decision, ChipRead


@dataclass
class ChessDecision:
    ts: object
    round: int
    mode: str
    phase: str
    prep_done: bool
    action: str
    chip_text: Optional[str] = None   # last ChipRead seen before this decision


@dataclass
class ChessEpisodeState:
    task: str
    episode_key: str
    decisions: List[ChessDecision] = field(default_factory=list)
    chip_reads: int = 0
    # Fields that OAS logs DO provide vs what a real policy needs:
    has_structured_state = True           # decisions are structured
    missing_state = ("gold", "hand", "lineup", "shop")  # NOT in logs


def extract_chess(ep: Episode) -> ChessEpisodeState:
    """Pull Chess/DraftDuel decisions and chip reads from one episode."""
    st = ChessEpisodeState(task=ep.task, episode_key=f"{ep.task}|{ep.start.isoformat()}")
    last_chip: Optional[str] = None
    for ev in ep.events:
        if isinstance(ev, ChipRead):
            st.chip_reads += 1
            last_chip = ev.text
        elif isinstance(ev, Decision):
            st.decisions.append(ChessDecision(
                ts=ev.ts, round=ev.round, mode=ev.mode, phase=ev.phase,
                prep_done=ev.prep_done, action=ev.action, chip_text=last_chip))
    return st


# ---- feature view the policy COULD consume once state is available ----
def decision_feature_vector(d: ChessDecision) -> dict:
    """What a model could use IF the missing state were supplied.

    Currently only round/mode/phase/prep are derivable from logs; gold/hand/
    lineup/shop would have to be injected by an OAS runtime hook.
    """
    return {
        "round": d.round,
        "round_bucket": min(d.round, 12),
        "mode": d.mode,
        "phase": d.phase,
        "prep_done": int(d.prep_done),
        # placeholders — MUST be filled by a runtime hook, not the log:
        "gold": None, "hand_size": None, "lineup": None, "shop": None,
    }


def analyze(episodes: List[Episode]) -> dict:
    """Aggregate decision coverage across episodes (read-only stats)."""
    states = [extract_chess(ep) for ep in episodes if ep.task in ("Chess", "DraftDuel")]
    all_dec = [d for st in states for d in st.decisions]
    by_mode_phase = Counter()
    by_action = Counter()
    for d in all_dec:
        by_mode_phase[(d.mode, d.phase)] += 1
        by_action[d.action] += 1
    return {
        "n_chess_episodes": len(states),
        "n_decisions": len(all_dec),
        "chip_reads_total": sum(st.chip_reads for st in states),
        "action_distribution": dict(by_action.most_common()),
        "mode_phase_distribution": {f"{m}/{p}": c
                                     for (m, p), c in by_mode_phase.most_common()},
        "missing_state_fields": list(ChessEpisodeState.missing_state),
        "note": ("Decisions are structured and usable as GOLD labels, but the "
                 "policy cannot predict them without gold/hand/lineup/shop, "
                 "which require an OAS runtime hook (live Chess page objects)."),
    }


def _main(argv) -> int:
    import json
    from trace.episodes import segment
    if not argv:
        print("usage: python -m trace.chess_state <log_or_dir> [<log_or_dir> ...]")
        return 2
    episodes = []
    for path in argv:
        from pathlib import Path
        p = Path(path)
        files = sorted(p.glob("*_tomoe*.txt")) if p.is_dir() else [p]
        for f in files:
            episodes.extend(segment(parse_file(f)))
    print(json.dumps(analyze(episodes), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
