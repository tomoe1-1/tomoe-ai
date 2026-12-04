"""Chess brain advisor: replay the trained brain over traced games.

Two modes:
  --replay [dir]   Backtest: for every traced event, compare the brain's
                   suggested action family with the action the OAS expert
                   actually took, and report its top-4 value estimate per
                   game. This is the honest way to see whether the brain
                   learned anything before it is allowed near a live game.
  --event JSON     Advise on one traced event (for future runtime use).

The brain only reads models/chess_brain/. It never drives the game.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trace.chess_features import (ACTIONS, action_of, feature_names,
                                  outcome_of, vectorize)

try:
    from tools.chess_knowledge import knowledge_action, KNOWLEDGE_CONF_THRESHOLD
except Exception:  # knowledge module is optional; advisor degrades gracefully
    knowledge_action = None
    KNOWLEDGE_CONF_THRESHOLD = 0.35


class ChessAdvisor:
    def __init__(self, model_dir=None, version=None):
        model_dir = Path(model_dir or ROOT / "models" / "chess_brain")
        if version is None:
            # Resolve the serving version from the promotion pointer so the
            # advisor always advises with the latest promoted model.
            ptr = model_dir / "current.json"
            if ptr.exists():
                try:
                    version = int(json.loads(ptr.read_text(encoding="utf-8"))["version"])
                except Exception:
                    version = 1
            else:
                version = 1
        meta_path = model_dir / f"model_v{version}.json"
        npz_path = model_dir / f"model_v{version}.npz"
        if not meta_path.exists() or not npz_path.exists():
            raise FileNotFoundError(f"no brain model at {model_dir} (v{version})")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        z = np.load(npz_path)
        self.W, self.b = z["W"], z["b"]
        self.vW, self.vb = z["vW"], float(z["vb"])
        self.mean, self.std = z["mean"], z["std"]
        self.lineups = self.meta.get("lineups", [])
        self.policy_enabled = self.meta.get("policy", {}).get("enabled", False)

    def advise(self, event: dict) -> dict:
        row = np.asarray(vectorize(event, self.lineups), dtype=np.float64)
        xs = (row - self.mean) / self.std
        logits = self.W @ xs + self.b
        logits = logits - logits.max()
        probs = np.exp(logits)
        probs = probs / probs.sum()
        order = np.argsort(-probs)[:3]
        value = float(1.0 / (1.0 + np.exp(-float(np.clip(self.vW @ xs + self.vb,
                                                         -30, 30)))))
        rl_action = ACTIONS[int(order[0])]
        rl_conf = float(probs[order[0]])
        result = {
            "value_top4": round(value, 4),
            "action": rl_action,
            "confidence": round(rl_conf, 4),
            "ranking": [[ACTIONS[int(i)], round(float(probs[i]), 4)]
                        for i in order],
            "policy_enabled": self.policy_enabled,
            "knowledge": None,
        }
        # Parallel teacher: when the RL brain is uncertain, defer to the web
        # knowledge prior so sparse/unknown positions still get a grounded call.
        if knowledge_action is not None and rl_conf < KNOWLEDGE_CONF_THRESHOLD:
            ka = knowledge_action(event)
            if ka.get("action"):
                result["knowledge"] = ka
                result["action"] = ka["action"]
                result["knowledge_used"] = True
        return result


def replay(data_dir, advisor):
    from tools.chess_brain import load_games
    games = load_games(Path(data_dir))
    agree = total = 0
    per_action = {}
    values = []
    for game in games:
        game_values = []
        for event in game["events"]:
            adv = advisor.advise(event)
            game_values.append(adv["value_top4"])
            expert = action_of(event)
            if expert is None:
                continue
            total += 1
            hit = adv["action"] == expert
            agree += int(hit)
            stat = per_action.setdefault(expert, [0, 0])
            stat[1] += 1
            stat[0] += int(hit)
        if game_values:
            values.append((game["rank"], np.mean(game_values)))
    print(f"replayed games: {len(games)}")
    if total:
        print(f"action agreement with expert: {agree}/{total} "
              f"({agree / total:.1%})")
        for name, (hits, n) in sorted(per_action.items()):
            print(f"  {name:<12} {hits}/{n} ({hits / n:.0%})")
    else:
        print("no tactical events yet - policy head has nothing to replay")
    if values:
        print("value_top4 (mean per game, by rank):")
        for rank, value in sorted(values):
            print(f"  rank {rank}: {value:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "live"))
    ap.add_argument("--event", help="advise on one traced event (JSON)")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    advisor = ChessAdvisor()
    if args.event:
        print(json.dumps(advisor.advise(json.loads(args.event)),
                         ensure_ascii=False))
        return
    if args.replay or True:
        replay(args.data_dir, advisor)


if __name__ == "__main__":
    main()
