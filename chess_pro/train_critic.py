"""Train ChessPro LearnedValueCritic (PyTorch CUDA -> NumPy .npz) on simulated + live games.

Uses F:\\tomoe-ai\\.stackvenv-313\\Scripts\\python.exe (PyTorch 2.8 + CUDA) to train
a compact 2-layer MLP predicting P(Top-1) from mid/late game state features and
exports zero-dependency NumPy weights to F:\\tomoe-ai\\models\\chess_pro\\value_critic.npz
so .playvenv can load it with <0.1ms inference latency.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_pro.brain import CRITIC_PATH
from chess_pro.catalog import PLAYBOOKS
from chess_pro.simulator import simulate_lobby

LIVE_GAMES_LOG = ROOT / "data" / "chess_pro" / "games.jsonl"


def _featurize(row: dict) -> np.ndarray:
    return np.array(
        [
            float(row.get("level", row.get("final_level", 6))) / 10.0,
            float(row.get("hp", row.get("final_hp", 50))) / 100.0,
            float(row.get("gold_end", row.get("final_gold", 0))) / 60.0,
            float(row.get("n_units", 0)) / 10.0,
            float(row.get("n_2star", 0)) / 10.0,
            float(row.get("n_3star", 0)) / 5.0,
            float(row.get("n_core", 0)) / 10.0,
            float(row.get("primary_bond_count", 0)) / 8.0,
            1.0 if row.get("realm") == "善见城" else 0.0,
        ],
        dtype=np.float32,
    )


def train_and_export(sim_games_per_lineup: int = 80) -> Path:
    import torch
    import torch.nn as nn

    xs: list[np.ndarray] = []
    ys: list[float] = []
    weights: list[float] = []

    # 1. Simulated trajectories across ALL 9 lineups
    for key in PLAYBOOKS:
        for g in range(sim_games_per_lineup):
            realm = "善见城" if g % 5 == 0 else "铃鹿山"
            res = simulate_lobby(key, seed=5000 + hash(key) % 991 + g * 13, realm=realm, opponent_mode="mixed")
            xs.append(_featurize(res))
            ys.append(1.0 if res["rank"] == 1 else (0.45 if res["rank"] <= 3 else 0.0))
            weights.append(1.0)

    # 2. Live verified games from tomoe1 (upweighted 4x!)
    if LIVE_GAMES_LOG.is_file():
        for line in LIVE_GAMES_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rank = rec.get("rank")
            if not isinstance(rank, int) or not (1 <= rank <= 8):
                continue
            bs = rec.get("board_summary") or {}
            flat = {**rec, **bs}
            xs.append(_featurize(flat))
            ys.append(1.0 if rank == 1 else (0.45 if rank <= 3 else 0.0))
            weights.append(4.0)

    X = np.stack(xs, axis=0)
    y = np.array(ys, dtype=np.float32)[:, None]
    w = np.array(weights, dtype=np.float32)[:, None]

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xn = (X - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)

    tx = torch.tensor(Xn, dtype=torch.float32, device=device)
    ty = torch.tensor(y, dtype=torch.float32, device=device)
    tw = torch.tensor(w, dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for _ in range(350):
        opt.zero_grad()
        loss = (bce(model(tx), ty) * tw).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = torch.sigmoid(model(tx)).cpu().numpy().reshape(-1)
        acc = float(((preds >= 0.5) == (y.reshape(-1) >= 0.5)).mean())

    W1 = model[0].weight.detach().cpu().numpy().T.astype(np.float64)
    b1 = model[0].bias.detach().cpu().numpy().astype(np.float64)
    W2 = model[2].weight.detach().cpu().numpy().T.astype(np.float64)
    b2 = model[2].bias.detach().cpu().numpy().astype(np.float64)

    CRITIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CRITIC_PATH, W1=W1, b1=b1, W2=W2, b2=b2, mean=mean.astype(np.float64), std=std.astype(np.float64))
    print(f"[train_critic] Trained on {len(X)} games (device={device}) | train_acc={acc:.3f} | saved={CRITIC_PATH}")
    return CRITIC_PATH


if __name__ == "__main__":
    train_and_export()
