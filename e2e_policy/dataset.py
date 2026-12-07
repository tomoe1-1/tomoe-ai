"""Sequence dataset and synchronized spatial augmentation for E2E visual+CfC training."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import (
    ACTION_TO_IDX,
    ACTION_TYPES,
    INPUT_H,
    INPUT_W,
    SCREEN_H,
    SCREEN_W,
    TRAJECTORY_ROOT,
    task_to_id,
)
from .model import STEP_SCALAR_DIM

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_NORM_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_norm_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair = _NORM_CACHE.get(device)
    if pair is None:
        mean_255 = torch.tensor([0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0], dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)
        inv_std_255 = torch.tensor([1.0 / (0.229 * 255.0), 1.0 / (0.224 * 255.0), 1.0 / (0.225 * 255.0)], dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)
        pair = (mean_255, inv_std_255)
        _NORM_CACHE[device] = pair
    return pair


def prepare_batch_images(batch_dev: dict[str, torch.Tensor]) -> torch.Tensor:
    """Convert raw uint8 (B, T, H, W, 3) batches into augmented + normalized (B, T, 3, H, W) float32 on-device.

    Eliminates the single-threaded CPU numpy/OpenCV bottleneck (~25s/epoch) by transferring
    4x smaller uint8 tensors and executing exact BORDER_REPLICATE shift + brightness/contrast
    + ImageNet normalization on GPU in <1ms/batch. Already-normalized float32 tensors pass through.
    """
    imgs = batch_dev["images"]
    if imgs.dtype != torch.uint8:
        return imgs
    B, T, H, W, _ = imgs.shape
    x = imgs.permute(0, 1, 4, 2, 3).contiguous()  # (B, T, 3, H, W) uint8
    aug = batch_dev.get("aug_params")
    if aug is not None:
        shift_x = torch.round(aug[:, 0] * float(W)).to(torch.long)
        shift_y = torch.round(aug[:, 1] * float(H)).to(torch.long)
        if bool((shift_x != 0).any().item() or (shift_y != 0).any().item()):
            ys = (torch.arange(H, device=x.device).view(1, H) - shift_y.view(B, 1)).clamp(0, H - 1)
            xs = (torch.arange(W, device=x.device).view(1, W) - shift_x.view(B, 1)).clamp(0, W - 1)
            x = x.gather(3, ys[:, None, None, :, None].expand(B, T, 3, H, W))
            x = x.gather(4, xs[:, None, None, None, :].expand(B, T, 3, H, W))
    xf = x.to(torch.float32)
    if aug is not None:
        bright = aug[:, 2].view(B, 1, 1, 1, 1)
        cont = aug[:, 3].view(B, 1, 1, 1, 1)
        if bool(((bright != 1.0) | (cont != 1.0)).any().item()):
            mean = xf.mean(dim=(2, 3, 4), keepdim=True)
            xf = ((xf - mean) * cont + mean * bright).clamp_(0.0, 255.0)
    mean_255, inv_std_255 = _get_norm_tensors(xf.device)
    xf.sub_(mean_255).mul_(inv_std_255)
    return xf


def preprocess_rgb(rgb: np.ndarray) -> np.ndarray:
    """Resize RGB uint8 frame to (3, INPUT_H, INPUT_W) normalized float32 CHW."""
    if rgb.shape[1] != INPUT_W or rgb.shape[0] != INPUT_H:
        resized = cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    else:
        resized = rgb
    chw = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def load_rgb_image(path: Path, *, target_wh: Optional[tuple[int, int]] = (INPUT_W, INPUT_H)) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to decode image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if target_wh is not None and (rgb.shape[1] != target_wh[0] or rgb.shape[0] != target_wh[1]):
        rgb = cv2.resize(rgb, target_wh, interpolation=cv2.INTER_AREA)
    return rgb


def is_live_episode(ep: dict) -> bool:
    ep_name = str(ep.get("episode_id") or "").split("/", 1)[-1]
    return not ep_name.startswith(("bootstrap", "vlm_"))


def build_step_scalar(
    prev_x1: float,
    prev_y1: float,
    prev_x2: float,
    prev_y2: float,
    last_changed: Optional[bool],
    dt_s: float,
    step_idx: int,
    same_spot_streak: int,
) -> np.ndarray:
    dt = max(0.0, min(120.0, float(dt_s)))
    return np.array(
        [
            float(prev_x1) / SCREEN_W,
            float(prev_y1) / SCREEN_H,
            float(prev_x2) / SCREEN_W,
            float(prev_y2) / SCREEN_H,
            1.0 if last_changed is True else 0.0,
            1.0 if last_changed is False else 0.0,
            math.log1p(dt) / math.log1p(120.0),
            1.0 if dt < 2.0 else 0.0,
            1.0 if dt >= 8.0 else 0.0,
            min(1.0, float(step_idx) / 60.0),
            min(1.0, float(same_spot_streak) / 5.0),
        ],
        dtype=np.float32,
    )


def discover_episodes(
    roots: Iterable[Path] = (TRAJECTORY_ROOT,),
    tasks: Optional[Iterable[str]] = None,
    include_unchanged: bool = False,
) -> list[dict]:
    """Load recorded episodes as chronological step lists.

    Each returned item:
      {"episode_id": str, "task": str, "steps": [step_dict, ...]}
    """
    task_filter = set(tasks) if tasks else None
    episodes: list[dict] = []

    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for steps_file in sorted(root.rglob("steps.jsonl")):
            ep_dir = steps_file.parent
            raw_steps: list[dict] = []
            for line in steps_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                task = str(rec.get("task") or ep_dir.parent.name)
                if task_filter is not None and task not in task_filter:
                    continue
                kind = str(rec.get("kind") or "")
                if kind not in ACTION_TO_IDX:
                    continue
                # Filter out ineffective clicks unless explicitly requested
                if (
                    not include_unchanged
                    and kind in ("click", "drag", "swipe")
                    and rec.get("changed") is False
                ):
                    continue
                frame_rel = rec.get("frame")
                if not frame_rel:
                    continue
                frame_path = Path(frame_rel)
                if not frame_path.is_absolute():
                    frame_path = ep_dir / frame_rel
                if not frame_path.is_file():
                    continue
                rec = dict(rec)
                rec["task"] = task
                rec["frame_path"] = str(frame_path)
                raw_steps.append(rec)
            if raw_steps:
                meta = {}
                meta_file = ep_dir / "episode.json"
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                episodes.append(
                    {
                        "episode_id": f"{raw_steps[0]['task']}/{ep_dir.name}",
                        "task": raw_steps[0]["task"],
                        "steps": raw_steps,
                        "meta": meta,
                    }
                )
    return episodes


def _episode_hash_u01(episode_id: str, seed: int = 42) -> float:
    h = hashlib.sha1(f"{seed}:{episode_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def split_episodes(
    episodes: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
    *,
    live_only_val: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Deterministic hash-bucketed episode-level split grouped per task.

    Properties:
      1. Stable across dataset growth: adding new episodes never reshuffles existing
         train/val assignments (eliminates metric jitter & cross-model warm-start leakage).
      2. Honest live validation (`live_only_val=True`): once a task has >=2 live episodes,
         historical `bootstrap_*` frames stay strictly in train so 4s-lagged old captures
         never distort real validation accuracy or promotion gates.
    """
    by_task: dict[str, list[dict]] = {}
    for ep in episodes:
        by_task.setdefault(ep["task"], []).append(ep)

    train_eps: list[dict] = []
    val_eps: list[dict] = []

    def _partition_stable(pool: list[dict]) -> tuple[list[dict], list[dict]]:
        if len(pool) <= 1:
            return list(pool), []
        scored = sorted(pool, key=lambda e: (_episode_hash_u01(e["episode_id"], seed), e["episode_id"]))
        v_list = [e for e in scored if _episode_hash_u01(e["episode_id"], seed) < val_ratio]
        t_list = [e for e in scored if _episode_hash_u01(e["episode_id"], seed) >= val_ratio]
        # Guarantee >=1 in val and >=1 in train using deterministic hash order
        if not v_list:
            v_list = [scored[0]]
            t_list = scored[1:]
        elif not t_list:
            t_list = [scored[-1]]
            v_list = scored[:-1]
        return t_list, v_list

    for task, eps in sorted(by_task.items()):
        live_pool = [e for e in eps if is_live_episode(e)]
        boot_pool = [e for e in eps if not is_live_episode(e)]
        if live_only_val and len(live_pool) >= 2:
            # Keep all historical bootstrap episodes in train; hold out pure live episodes
            t_live, v_live = _partition_stable(live_pool)
            train_eps.extend(boot_pool)
            train_eps.extend(t_live)
            val_eps.extend(v_live)
        else:
            t_all, v_all = _partition_stable(eps)
            train_eps.extend(t_all)
            val_eps.extend(v_all)
    return train_eps, val_eps


def augment_episode_frame(
    rgb: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    dx_frac: float,
    dy_frac: float,
    brightness: float,
    contrast: float,
) -> tuple[np.ndarray, float, float, float, float]:
    """Synchronized small translation + photometric jitter (preserves exact target coords)."""
    h, w = rgb.shape[:2]
    shift_x = int(round(dx_frac * w))
    shift_y = int(round(dy_frac * h))
    if shift_x != 0 or shift_y != 0:
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        img = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    else:
        img = rgb

    if brightness != 1.0 or contrast != 1.0:
        f = img.astype(np.float32)
        mean = f.mean()
        f = (f - mean) * contrast + mean * brightness
        img = np.clip(f, 0, 255).astype(np.uint8)

    # Shift coordinates in 1280x720 canonical space by the exact same fraction
    nx1 = max(0.0, min(float(SCREEN_W - 1), float(x1) + dx_frac * SCREEN_W))
    ny1 = max(0.0, min(float(SCREEN_H - 1), float(y1) + dy_frac * SCREEN_H))
    nx2 = max(0.0, min(float(SCREEN_W - 1), float(x2) + dx_frac * SCREEN_W))
    ny2 = max(0.0, min(float(SCREEN_H - 1), float(y2) + dy_frac * SCREEN_H))
    return img, nx1, ny1, nx2, ny2


def compute_recency_weight(
    step_ts: Optional[float],
    ref_ts: Optional[float],
    *,
    half_life_days: float = 14.0,
    min_weight: float = 0.15,
) -> float:
    """Exponential time-decay weight relative to the newest timestamp of the same task.

    New UI frames get 1.0; frames `half_life_days` older decay to 0.5, floored at
    `min_weight` so stale pre-patch UI layouts automatically yield to newer runs.
    """
    if half_life_days <= 0.0:
        return 1.0
    if not isinstance(step_ts, (int, float)) or step_ts <= 0:
        return float(max(min_weight, min(1.0, 0.5)))
    if not isinstance(ref_ts, (int, float)) or ref_ts <= 0:
        return 1.0
    age_days = max(0.0, (float(ref_ts) - float(step_ts)) / 86400.0)
    decay = 0.5 ** (age_days / float(half_life_days))
    return float(max(min_weight, min(1.0, decay)))


# Full-screen arbitrary settlement clicks whose ground-truth coordinates are purely random
# across the whole 1280x720 screen; normalizing ONLY during training prevents gradient scatter
# while evaluation checks real safe zones without altering ground truth.
_RANDOM_SETTLEMENT_CONTROLS = frozenset({"SETTLEMENT_RANDOM_CLICK"})
_SETTLEMENT_TRAIN_TARGET = (640.0, 693.0)


def _compute_prefix_history(steps: list[dict], start: int) -> tuple[int, float, float, float, float, Optional[bool], int]:
    """Compute exact causal (prev_act, prev_x1..y2, last_changed, same_streak) entering *start*."""
    prev_act = len(ACTION_TYPES)
    prev_x1 = prev_y1 = prev_x2 = prev_y2 = 0.0
    last_changed: Optional[bool] = None
    same_streak = 0
    for rec in steps[:start]:
        aid = ACTION_TO_IDX.get(rec.get("kind"), len(ACTION_TYPES))
        ch = rec.get("changed")
        if ch is False and rec.get("kind") in ("click", "drag", "swipe"):
            same_streak += 1
        elif ch is True:
            same_streak = 0
        last_changed = ch if isinstance(ch, bool) else None
        prev_act = aid
        prev_x1 = float(rec.get("x1", 0.0))
        prev_y1 = float(rec.get("y1", 0.0))
        prev_x2 = float(rec.get("x2", prev_x1))
        prev_y2 = float(rec.get("y2", prev_y1))
    return prev_act, prev_x1, prev_y1, prev_x2, prev_y2, last_changed, same_streak


class E2ESequenceDataset(Dataset):
    """Chunked episode dataset returning (seq_len) visual+temporal training windows."""

    def __init__(
        self,
        episodes: list[dict],
        seq_len: int = 8,
        augment: bool = False,
        seed: int = 42,
        cache_max_frames: int = 4500,
        recency_half_life_days: float = 14.0,
        min_recency_weight: float = 0.15,
        mask_unchanged_loss: bool = True,
        shared_frame_cache: Optional[dict[str, np.ndarray]] = None,
        raw_uint8: bool = False,
    ):
        self.seq_len = max(1, int(seq_len))
        self.augment = augment
        self.rng = random.Random(seed)
        self.cache_max_frames = int(cache_max_frames)
        self.recency_half_life_days = float(recency_half_life_days)
        self.min_recency_weight = float(min_recency_weight)
        self.mask_unchanged_loss = bool(mask_unchanged_loss)
        self.raw_uint8 = bool(raw_uint8)
        self._frame_cache: dict[str, np.ndarray] = shared_frame_cache if shared_frame_cache is not None else {}
        self._task_latest_ts: dict[str, float] = {}
        self.chunks: list[tuple[list[dict], int, tuple]] = []
        for ep in episodes:
            steps = ep["steps"]
            task = str(ep.get("task") or "")
            for s in steps:
                ts_val = s.get("ts")
                if isinstance(ts_val, (int, float)) and ts_val > 0:
                    prev_max = self._task_latest_ts.get(task, 0.0)
                    if float(ts_val) > prev_max:
                        self._task_latest_ts[task] = float(ts_val)
            for start in range(0, len(steps), self.seq_len):
                init_hist = _compute_prefix_history(steps, start)
                self.chunks.append((steps[start : start + self.seq_len], start, init_hist))

    def _get_rgb(self, path_str: str) -> np.ndarray:
        cached = self._frame_cache.get(path_str)
        if cached is not None:
            return cached
        # Cache compact 512x288 uint8 RGB (~442 KB/frame, avoids per-epoch resize & float32 bloat)
        rgb = load_rgb_image(Path(path_str), target_wh=(INPUT_W, INPUT_H))
        if len(self._frame_cache) < self.cache_max_frames:
            self._frame_cache[path_str] = rgb
        return rgb

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        steps, base_offset, init_hist = self.chunks[idx]
        T = self.seq_len

        if self.raw_uint8:
            images = np.zeros((T, INPUT_H, INPUT_W, 3), dtype=np.uint8)
        else:
            images = np.zeros((T, 3, INPUT_H, INPUT_W), dtype=np.float32)
        task_ids = np.zeros((T,), dtype=np.int64)
        prev_actions = np.full((T,), len(ACTION_TYPES), dtype=np.int64)
        step_scalars = np.zeros((T, STEP_SCALAR_DIM), dtype=np.float32)
        dts = np.ones((T, 1), dtype=np.float32)
        action_ids = np.zeros((T,), dtype=np.int64)
        x1s = np.zeros((T,), dtype=np.float32)
        y1s = np.zeros((T,), dtype=np.float32)
        x2s = np.zeros((T,), dtype=np.float32)
        y2s = np.zeros((T,), dtype=np.float32)
        valid_mask = np.zeros((T,), dtype=np.float32)
        sample_weight = np.ones((T,), dtype=np.float32)

        # Consistent augmentation per sequence window so temporal coherence holds
        if self.augment:
            dx_frac = self.rng.uniform(-0.025, 0.025)
            dy_frac = self.rng.uniform(-0.025, 0.025)
            brightness = self.rng.uniform(0.88, 1.12)
            contrast = self.rng.uniform(0.90, 1.10)
        else:
            dx_frac = dy_frac = 0.0
            brightness = contrast = 1.0

        prev_act, prev_x1, prev_y1, prev_x2, prev_y2, last_changed, same_streak = init_hist
        # Apply the exact same chunk spatial shift to inherited prev_coords so frames align
        if self.augment and prev_act < len(ACTION_TYPES):
            prev_x1 = max(0.0, min(float(SCREEN_W - 1), prev_x1 + dx_frac * SCREEN_W))
            prev_y1 = max(0.0, min(float(SCREEN_H - 1), prev_y1 + dy_frac * SCREEN_H))
            prev_x2 = max(0.0, min(float(SCREEN_W - 1), prev_x2 + dx_frac * SCREEN_W))
            prev_y2 = max(0.0, min(float(SCREEN_H - 1), prev_y2 + dy_frac * SCREEN_H))

        for t, rec in enumerate(steps):
            rgb = self._get_rgb(rec["frame_path"])
            rx1 = float(rec.get("x1", 0.0))
            ry1 = float(rec.get("y1", 0.0))
            rx2 = float(rec.get("x2", rx1))
            ry2 = float(rec.get("y2", ry1))

            # Training-only target convergence for full-screen random settlement taps
            if self.augment and rec.get("kind") == "click" and str(rec.get("control_name") or "") in _RANDOM_SETTLEMENT_CONTROLS:
                rx1, ry1 = _SETTLEMENT_TRAIN_TARGET
                rx2, ry2 = rx1, ry1

            if self.raw_uint8:
                if rgb.shape[1] != INPUT_W or rgb.shape[0] != INPUT_H:
                    images[t] = cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
                else:
                    images[t] = rgb
                if self.augment:
                    rx1 = max(0.0, min(float(SCREEN_W - 1), rx1 + dx_frac * SCREEN_W))
                    ry1 = max(0.0, min(float(SCREEN_H - 1), ry1 + dy_frac * SCREEN_H))
                    rx2 = max(0.0, min(float(SCREEN_W - 1), rx2 + dx_frac * SCREEN_W))
                    ry2 = max(0.0, min(float(SCREEN_H - 1), ry2 + dy_frac * SCREEN_H))
            else:
                if self.augment:
                    rgb, rx1, ry1, rx2, ry2 = augment_episode_frame(
                        rgb, rx1, ry1, rx2, ry2, dx_frac, dy_frac, brightness, contrast
                    )
                images[t] = preprocess_rgb(rgb)
            task_ids[t] = task_to_id(rec.get("task"))
            prev_actions[t] = prev_act
            dt_val = float(rec.get("dt_s", 1.5))
            dts[t, 0] = max(0.05, min(120.0, dt_val))
            step_scalars[t] = build_step_scalar(
                prev_x1, prev_y1, prev_x2, prev_y2,
                last_changed, dt_val, base_offset + t, same_streak,
            )

            aid = ACTION_TO_IDX[rec["kind"]]
            action_ids[t] = aid
            x1s[t], y1s[t], x2s[t], y2s[t] = rx1, ry1, rx2, ry2
            valid_mask[t] = 1.0

            ch = rec.get("changed")
            is_unchanged_spatial = (
                self.mask_unchanged_loss
                and rec.get("kind") in ("click", "drag", "swipe")
                and ch is False
            )
            if is_unchanged_spatial:
                # Keep frame in sequence so CfC sees changed_false/same_streak on step t+1,
                # but zero its own supervision weight so we never imitate an ineffective click.
                w = 0.0
            else:
                w = float(rec.get("weight", 1.0))
                src = str(rec.get("source") or "")
                if src == "bootstrap_aligned_hist":
                    # Historical timestamp-aligned frames have slight latency jitter
                    w *= 0.6
                elif src == "e2e_primary" and not rec.get("dagger_correction"):
                    # Downweight unverified self-play to avoid self-reinforcing drift
                    w *= 0.5
                elif not src.startswith("bootstrap"):
                    # Exact live-recorded synchronous frames carry higher signal
                    w *= 2.0
                if rec.get("dagger_correction"):
                    w *= 2.0
                t_key = str(rec.get("task") or "")
                w *= compute_recency_weight(
                    rec.get("ts"),
                    self._task_latest_ts.get(t_key),
                    half_life_days=self.recency_half_life_days,
                    min_weight=self.min_recency_weight,
                )
            sample_weight[t] = w

            # Advance causal history
            if ch is False and rec.get("kind") in ("click", "drag", "swipe"):
                same_streak += 1
            elif ch is True:
                same_streak = 0
            last_changed = ch if isinstance(ch, bool) else None
            prev_act = aid
            prev_x1, prev_y1, prev_x2, prev_y2 = rx1, ry1, rx2, ry2

        out = {
            "images": torch.from_numpy(images),
            "task_ids": torch.from_numpy(task_ids),
            "prev_actions": torch.from_numpy(prev_actions),
            "step_scalars": torch.from_numpy(step_scalars),
            "dts": torch.from_numpy(dts),
            "action_ids": torch.from_numpy(action_ids),
            "x1": torch.from_numpy(x1s),
            "y1": torch.from_numpy(y1s),
            "x2": torch.from_numpy(x2s),
            "y2": torch.from_numpy(y2s),
            "valid_mask": torch.from_numpy(valid_mask),
            "sample_weight": torch.from_numpy(sample_weight),
        }
        if self.raw_uint8:
            out["aug_params"] = torch.tensor([dx_frac, dy_frac, brightness, contrast], dtype=torch.float32)
        return out
