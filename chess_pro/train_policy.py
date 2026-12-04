"""Train ChessProPolicyValueNet (PyTorch CUDA -> NumPy .npz) via Winner-Weighted Distillation & AWR.

Combines:
  1. Multi-lineup 8-player S4 simulated trajectories across ALL 10 playbooks
     (3.0x weight on 1st-place games, 1.3x on 2nd-3rd, 0.25x on 5th-8th -> Advantage-Weighted!)
  2. Real live verified matches from `data/chess_pro/games.jsonl` & `events.jsonl`
     (upweighted 5.0x on verified real 1st-place victories!)

Run with PyTorch CUDA venv:
  F:\\tomoe-ai\\.stackvenv-313\\Scripts\\python.exe -m chess_pro.train_policy --sim-games 45
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_pro.brain import ChessBrain, get_shared_policy_net
from chess_pro.catalog import PLAYBOOKS, UNIT_BY_ROMAJI
from chess_pro.policy_model import (
    ECON_ACTIONS,
    POLICY_MODEL_PATH,
    ChessProPolicyValueNet,
    extract_buy_features,
    extract_econ_features,
    extract_value_features,
)
from chess_pro.simulator import simulate_lobby
from chess_pro.vision import ShopCard

LIVE_GAMES_LOG = ROOT / "data" / "chess_pro" / "games.jsonl"
LIVE_EVENTS_LOG = ROOT / "data" / "chess_pro" / "events.jsonl"
ACTION_TO_IDX = {a: i for i, a in enumerate(ECON_ACTIONS)}


def _rank_weight(rank: int, live: bool = False) -> float:
    base = {1: 3.0, 2: 1.5, 3: 1.1, 4: 0.75}.get(rank, 0.25)
    return base * (2.0 if live else 1.0)


def _rank_win_target(rank: int) -> float:
    return {1: 1.0, 2: 0.65, 3: 0.45, 4: 0.25}.get(rank, 0.05)


def collect_dataset(sim_games_per_lineup: int = 40) -> dict[str, np.ndarray]:
    econ_x, econ_y, econ_w = [], [], []
    buy_x, buy_y, buy_w = [], [], []
    val_x, val_y, val_w = [], [], []

    # 1. Generate rich 10-lineup S4 simulated trajectories using rule teacher!
    t0 = time.monotonic()
    rank_hist: Counter[int] = Counter()
    for key in PLAYBOOKS:
        for g in range(sim_games_per_lineup):
            realm = "善见域" if g % 6 == 0 else ("孔雀国" if g % 4 == 1 else "铃鹿山")
            res = simulate_lobby(
                key,
                seed=7000 + abs(hash(key)) % 997 + g * 19,
                realm=realm,
                opponent_mode="mixed",
                hero_policy_mode="rule",
                collect_traces=True,
            )
            rank = int(res["rank"])
            rank_hist[rank] += 1
            rw = _rank_weight(rank, live=False)
            vt = _rank_win_target(rank)
            for feat, act in res["traces"]["econ"]:
                if act in ACTION_TO_IDX:
                    econ_x.append(feat)
                    econ_y.append(ACTION_TO_IDX[act])
                    econ_w.append(rw)
            for feat, bought in res["traces"]["buy"]:
                buy_x.append(feat)
                buy_y.append(1.0 if bought else 0.0)
                buy_w.append(rw)
            for feat in res["traces"]["val"]:
                val_x.append(feat)
                val_y.append(vt)
                val_w.append(1.0)

    # 2. Replay real tomoe1 live games (especially verified 1st-place victories!)
    live_games_used = 0
    if LIVE_GAMES_LOG.is_file():
        game_meta: dict[str, dict] = {}
        for line in LIVE_GAMES_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec.get("rank"), int) and 1 <= rec["rank"] <= 8:
                game_meta[rec["game_id"]] = rec

        # Extract live economy & final value states from events.jsonl + games.jsonl
        ev_by_game: dict[str, list[dict]] = {}
        if LIVE_EVENTS_LOG.is_file():
            for line in LIVE_EVENTS_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                gid = ev.get("game_id")
                if gid in game_meta:
                    ev_by_game.setdefault(gid, []).append(ev)

        for gid, rec in game_meta.items():
            rank = int(rec["rank"])
            rw = _rank_weight(rank, live=True)
            vt = _rank_win_target(rank)
            live_games_used += 1
            brain = ChessBrain(rec["lineup"], policy_mode="rule")
            if rec.get("realm"):
                brain.set_realm(rec["realm"])
            for ev in ev_by_game.get(gid, []):
                etype = ev.get("event")
                r = ev.get("round")
                if r:
                    brain.update_hud(round_no=int(r))
                if etype in ("level_up", "refresh"):
                    ev_lv = ev.get("level")
                    ev_emax = {1: 2, 2: 6, 3: 10, 4: 18, 5: 24, 6: 36, 7: 48, 8: 66}.get(int(ev_lv)) if ev_lv else None
                    brain.update_hud(
                        gold=ev.get("gold"),
                        level=ev_lv,
                        exp_max=ev_emax,
                        hp=ev.get("hp"),
                    )
                    econ_x.append(extract_econ_features(brain))
                    econ_y.append(ACTION_TO_IDX[etype])
                    econ_w.append(rw)
                    val_x.append(extract_value_features(brain))
                    val_y.append(vt)
                    val_w.append(3.0 if rank == 1 else 1.5)
                elif etype == "deploy" and ev.get("unit") and ev.get("slot"):
                    brain.record_deploy(ev["unit"], int(ev["slot"]), star=int(ev.get("star") or 1))
                elif etype == "buy" and ev.get("unit"):
                    u = UNIT_BY_ROMAJI.get(ev["unit"])
                    if u is not None:
                        price = int(ev.get("price") or u.cost)
                        g_after = ev.get("gold_after")
                        if g_after is not None:
                            brain.gold = int(g_after) + price
                        sc = ShopCard(int(ev.get("slot") or 1), u.romaji, u.name, price, (0, 0))
                        buy_x.append(extract_buy_features(brain, sc, hand_size=4))
                        buy_y.append(1.0)
                        buy_w.append(rw)
            # Final terminal value state
            bs = rec.get("board_summary") or {}
            brain.update_hud(
                round_no=int(rec.get("max_round") or 25),
                gold=int(rec.get("final_gold") or 0),
                level=int(rec.get("final_level") or 8),
                hp=int(rec.get("final_hp") or (50 if rank == 1 else 0)),
            )
            val_x.append(extract_value_features(brain))
            val_y.append(vt)
            val_w.append(5.0 if rank == 1 else 2.5)

    dt = time.monotonic() - t0
    print(
        f"[train_policy] Collected {len(econ_x)} econ, {len(buy_x)} buy, {len(val_x)} val samples "
        f"in {dt:.1f}s | sim_ranks={dict(sorted(rank_hist.items()))} | live_games={live_games_used}"
    )
    return {
        "econ_x": np.asarray(econ_x, dtype=np.float32),
        "econ_y": np.asarray(econ_y, dtype=np.int64),
        "econ_w": np.asarray(econ_w, dtype=np.float32),
        "buy_x": np.asarray(buy_x, dtype=np.float32),
        "buy_y": np.asarray(buy_y, dtype=np.float32),
        "buy_w": np.asarray(buy_w, dtype=np.float32),
        "val_x": np.asarray(val_x, dtype=np.float32),
        "val_y": np.asarray(val_y, dtype=np.float32),
        "val_w": np.asarray(val_w, dtype=np.float32),
    }


def _train_mlp_classifier(X: np.ndarray, y: np.ndarray, w: np.ndarray, hidden: tuple[int, int], out_dim: int, epochs: int, device):
    import torch
    import torch.nn as nn

    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
    Xn = (X - mean) / std

    # 85/15 train/val split
    n = len(X)
    perm = np.random.default_rng(42).permutation(n)
    split = int(n * 0.85)
    tr_idx, va_idx = perm[:split], perm[split:]

    model = nn.Sequential(
        nn.Linear(X.shape[1], hidden[0]),
        nn.ReLU(),
        nn.Linear(hidden[0], hidden[1]),
        nn.ReLU(),
        nn.Linear(hidden[1], out_dim),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tx = torch.tensor(Xn[tr_idx], dtype=torch.float32, device=device)
    tw = torch.tensor(w[tr_idx], dtype=torch.float32, device=device)
    vx = torch.tensor(Xn[va_idx], dtype=torch.float32, device=device)

    if out_dim > 1:
        ty = torch.tensor(y[tr_idx], dtype=torch.long, device=device)
        vy = torch.tensor(y[va_idx], dtype=torch.long, device=device)
        # Mild class balancing so minority level_up/refresh stay sharp
        counts = np.bincount(y[tr_idx], minlength=out_dim).astype(np.float32)
        cw = np.clip((counts.sum() / np.maximum(1.0, counts)) ** 0.35, 0.7, 2.5)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, device=device), reduction="none")
    else:
        ty = torch.tensor(y[tr_idx], dtype=torch.float32, device=device)[:, None]
        vy = torch.tensor(y[va_idx], dtype=torch.float32, device=device)[:, None]
        crit = nn.BCEWithLogitsLoss(reduction="none")

    bs = 1024
    for _ in range(epochs):
        idx = torch.randperm(len(tx), device=device)
        for i in range(0, len(tx), bs):
            b = idx[i : i + bs]
            opt.zero_grad()
            logits = model(tx[b])
            if out_dim > 1:
                loss = (crit(logits, ty[b]) * tw[b]).mean()
            else:
                loss = (crit(logits, ty[b]) * tw[b][:, None]).mean()
            loss.backward()
            opt.step()
        sched.step()

    with torch.no_grad():
        vlogits = model(vx)
        if out_dim > 1:
            vacc = float((vlogits.argmax(dim=1) == vy).float().mean().item())
        else:
            vpreds = (torch.sigmoid(vlogits) >= 0.5).float()
            vacc = float((vpreds == (vy >= 0.5).float()).float().mean().item())

    layers = [m for m in model if isinstance(m, nn.Linear)]
    weights = {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "W1": layers[0].weight.detach().cpu().numpy().T.astype(np.float32),
        "b1": layers[0].bias.detach().cpu().numpy().astype(np.float32),
        "W2": layers[1].weight.detach().cpu().numpy().T.astype(np.float32),
        "b2": layers[1].bias.detach().cpu().numpy().astype(np.float32),
        "W3": layers[2].weight.detach().cpu().numpy().T.astype(np.float32),
        "b3": layers[2].bias.detach().cpu().numpy().astype(np.float32),
    }
    return weights, vacc


def train_and_export(sim_games_per_lineup: int = 40, epochs: int = 35, out_path: Path = POLICY_MODEL_PATH) -> Path:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = collect_dataset(sim_games_per_lineup=sim_games_per_lineup)

    econ_w, econ_acc = _train_mlp_classifier(
        ds["econ_x"], ds["econ_y"], ds["econ_w"], (64, 32), 3, epochs=epochs, device=device
    )
    buy_w, buy_acc = _train_mlp_classifier(
        ds["buy_x"], ds["buy_y"], ds["buy_w"], (48, 24), 1, epochs=epochs, device=device
    )
    val_w, val_acc = _train_mlp_classifier(
        ds["val_x"], ds["val_y"], ds["val_w"], (48, 24), 1, epochs=epochs, device=device
    )

    payload = {"version": np.array("chess_policy_v1")}
    for prefix, wdict in (("econ", econ_w), ("buy", buy_w), ("val", val_w)):
        for k, arr in wdict.items():
            payload[f"{prefix}_{k}"] = arr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    get_shared_policy_net(reload=True)
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[train_policy] DONE on {device} | econ_val_acc={econ_acc:.3f} | buy_val_acc={buy_acc:.3f} | "
        f"val_critic_acc={val_acc:.3f} | size={size_kb:.1f}KB | saved={out_path}"
    )
    return out_path


def benchmark_modes(games_per_lineup: int = 20) -> None:
    """Offline A/B benchmark across ALL 10 lineups: rule vs hybrid vs pure neural small model!"""
    print(f"\n=== A/B BENCHMARK ({games_per_lineup} games x {len(PLAYBOOKS)} lineups = {games_per_lineup * len(PLAYBOOKS)} lobbies/mode) ===")
    for mode in ("rule", "hybrid", "neural"):
        tot_1st = 0
        tot_top4 = 0
        tot_rank = 0
        tot_n = 0
        per_lu = []
        for key in PLAYBOOKS:
            ranks = []
            for g in range(games_per_lineup):
                realm = "善见域" if g % 6 == 0 else ("孔雀国" if g % 4 == 1 else "铃鹿山")
                res = simulate_lobby(
                    key,
                    seed=9000 + abs(hash(key)) % 991 + g * 23,
                    realm=realm,
                    opponent_mode="mixed",
                    hero_policy_mode=mode,
                )
                ranks.append(int(res["rank"]))
            t1 = sum(1 for r in ranks if r == 1)
            t4 = sum(1 for r in ranks if r <= 4)
            tot_1st += t1
            tot_top4 += t4
            tot_rank += sum(ranks)
            tot_n += len(ranks)
            per_lu.append((key, t1, len(ranks), sum(ranks) / len(ranks)))
        print(
            f"  MODE={mode:6s} | 1st={tot_1st:3d}/{tot_n} ({tot_1st/tot_n:5.1%}) | "
            f"Top4={tot_top4:3d}/{tot_n} ({tot_top4/tot_n:5.1%}) | avg_rank={tot_rank/tot_n:.2f}"
        )
        print("    per-lineup 1st:", " ".join(f"{k}:{t1}/{n}" for k, t1, n, _ in per_lu))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ChessPro Policy-Value Small Model on GPU")
    parser.add_argument("--sim-games", type=int, default=45, help="Simulated games per lineup (x10 lineups)")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs per head")
    parser.add_argument("--benchmark", type=int, default=20, help="Games per lineup for rule vs hybrid vs neural A/B")
    args = parser.parse_args()

    train_and_export(sim_games_per_lineup=args.sim_games, epochs=args.epochs)
    if args.benchmark > 0:
        benchmark_modes(games_per_lineup=args.benchmark)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
