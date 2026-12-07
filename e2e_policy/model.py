"""Lightweight Visual + Continuous-Time Liquid CfC Spatial Policy Network.

Design goals:
  * ~1.5M–2.2M parameters (< 15 MB checkpoint, < 150 MB VRAM, ~5–15 ms/frame on RTX 5060)
  * Pure PyTorch + torchvision (no external ncps dependency)
  * Multi-scale MobileNetV3-Small FPN onto exact 18x32 spatial grid (40x40 px/cell on 1280x720)
  * CoordConv channels so spatial heads know exact screen position
  * Closed-form continuous-time Liquid CfC recurrent cell conditioned on dt, task,
    previous action type/coords, last_changed, step progress, and repeat streak
  * FiLM conditioning injects temporal memory into the 18x32 spatial decoder
  * Direct pixel output via spatial heatmap + sub-cell (dx, dy) offset for start & end points
    plus 6-way action head (click, drag, swipe, back, wait, done)
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from . import (
    ACTION_TYPES,
    GRID_H,
    GRID_W,
    IDX_TO_ACTION,
    INPUT_H,
    INPUT_W,
    KNOWN_TASKS,
    SCREEN_H,
    SCREEN_W,
)
from .safety import PixelAction

# Number of continuous/scalar step-context features fed into temporal cell
# [prev_x1, prev_y1, prev_x2, prev_y2, changed_true, changed_false,
#  log_dt, dt_fast, dt_slow, step_frac, same_spot_streak]
STEP_SCALAR_DIM = 11


class LiquidCfCCell(nn.Module):
    """Pure-PyTorch Closed-form Continuous-time (CfC) recurrent cell.

    Implements the closed-form liquid neural update:
        gate(z, dt) = sigmoid(-(tau_a(z) * log1p(dt) + tau_b(z)))
        h_next = gate * tanh(ff1(z)) + (1 - gate) * tanh(ff2(z))
    with LayerNorm stabilization for long multi-step gameplay episodes.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        z_dim = input_dim + hidden_dim
        self.backbone = nn.Sequential(
            nn.Linear(z_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.ff1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.ff2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.tau_a = nn.Linear(hidden_dim * 2, hidden_dim)
        self.tau_b = nn.Linear(hidden_dim * 2, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        h: Optional[torch.Tensor],
        dt: torch.Tensor,
    ) -> torch.Tensor:
        """Step the cell.

        Args:
            x:  (B, input_dim)
            h:  (B, hidden_dim) or None
            dt: (B, 1) elapsed seconds >= 0
        """
        if h is None:
            h = x.new_zeros((x.shape[0], self.hidden_dim))
        dt_scaled = torch.log1p(dt.clamp(min=0.0, max=120.0))
        z = self.backbone(torch.cat([x, h], dim=-1))
        f_val = torch.tanh(self.ff1(z))
        g_val = torch.tanh(self.ff2(z))
        # Positive time-constant slope ensures monotonic decay with dt
        decay_rate = F.softplus(self.tau_a(z))
        gate = torch.sigmoid(-(decay_rate * dt_scaled + self.tau_b(z)))
        h_next = gate * f_val + (1.0 - gate) * g_val
        return self.out_norm(h_next + 0.25 * h)


class MobileNetV3FPNEncoder(nn.Module):
    """Multi-scale MobileNetV3-Small encoder projecting to 18x32 spatial + global vector.

    For 512x288 input:
      * features[0..3]  -> stride 8  (36x64, C=24)
      * features[4..8]  -> stride 16 (18x32, C=48)
      * features[9..12] -> stride 32 (9x16,  C=576)
    """

    def __init__(self, fpn_dim: int = 128, global_dim: int = 192, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        try:
            backbone = mobilenet_v3_small(weights=weights)
        except Exception:
            backbone = mobilenet_v3_small(weights=None)
        feats = backbone.features
        self.stage_s8 = nn.Sequential(*list(feats[:4]))    # out C=24, stride 8
        self.stage_s16 = nn.Sequential(*list(feats[4:9]))  # out C=48, stride 16
        self.stage_s32 = nn.Sequential(*list(feats[9:]))   # out C=576, stride 32

        self.proj_s8 = nn.Conv2d(24, fpn_dim, kernel_size=1, bias=False)
        self.proj_s16 = nn.Conv2d(48, fpn_dim, kernel_size=1, bias=False)
        self.proj_s32 = nn.Conv2d(576, fpn_dim, kernel_size=1, bias=False)

        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim),
            nn.SiLU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(576 * 2, global_dim),
            nn.LayerNorm(global_dim),
            nn.SiLU(),
        )
        self.fpn_dim = fpn_dim
        self.global_dim = global_dim

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args: images (N, 3, 288, 512) -> (spatial (N, fpn_dim, 18, 32), global (N, global_dim))."""
        f8 = self.stage_s8(images)
        f16 = self.stage_s16(f8)
        f32 = self.stage_s32(f16)

        p8 = F.avg_pool2d(self.proj_s8(f8), kernel_size=2, stride=2)
        p16 = self.proj_s16(f16)
        p32 = F.interpolate(self.proj_s32(f32), size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)

        if p8.shape[-2:] != (GRID_H, GRID_W):
            p8 = F.interpolate(p8, size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)
        if p16.shape[-2:] != (GRID_H, GRID_W):
            p16 = F.interpolate(p16, size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)

        spatial = self.fpn_fuse(p8 + p16 + p32)
        avg_pool = f32.mean(dim=(-2, -1))
        max_pool = f32.amax(dim=(-2, -1))
        global_vec = self.global_proj(torch.cat([avg_pool, max_pool], dim=-1))
        return spatial, global_vec


class E2EVisualCfCPolicy(nn.Module):
    """End-to-end visual + Liquid-CfC spatial coordinate policy."""

    def __init__(
        self,
        num_tasks: int = len(KNOWN_TASKS),
        num_actions: int = len(ACTION_TYPES),
        fpn_dim: int = 128,
        global_dim: int = 192,
        hidden_dim: int = 192,
        task_emb_dim: int = 32,
        prev_action_emb_dim: int = 16,
        dropout: float = 0.1,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.num_actions = num_actions
        self.fpn_dim = fpn_dim
        self.global_dim = global_dim
        self.hidden_dim = hidden_dim
        self.task_emb_dim = task_emb_dim
        self.prev_action_emb_dim = prev_action_emb_dim
        self.dropout = dropout

        self.visual = MobileNetV3FPNEncoder(
            fpn_dim=fpn_dim,
            global_dim=global_dim,
            pretrained=pretrained_backbone,
        )
        self.task_emb = nn.Embedding(num_tasks, task_emb_dim)
        # +1 index for "no previous action" (start of episode)
        self.prev_action_emb = nn.Embedding(num_actions + 1, prev_action_emb_dim)

        temporal_in = global_dim + task_emb_dim + prev_action_emb_dim + STEP_SCALAR_DIM
        self.temporal = LiquidCfCCell(temporal_in, hidden_dim, dropout=dropout)

        # FiLM modulation (gamma, beta) conditioned on temporal state h_t
        self.film = nn.Linear(hidden_dim, fpn_dim * 2)

        # Precomputed CoordConv channels (2, GRID_H, GRID_W) in [-1, 1]
        ys = torch.linspace(-1.0, 1.0, GRID_H).view(1, GRID_H, 1).expand(1, GRID_H, GRID_W)
        xs = torch.linspace(-1.0, 1.0, GRID_W).view(1, 1, GRID_W).expand(1, GRID_H, GRID_W)
        self.register_buffer("_coord_grid", torch.cat([xs, ys], dim=0).unsqueeze(0), persistent=False)

        # Shared spatial decoder after FiLM + CoordConv
        self.spatial_decoder = nn.Sequential(
            nn.Conv2d(fpn_dim + 2, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim),
            nn.SiLU(),
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim),
            nn.SiLU(),
        )
        # Start point: 1 heatmap channel + 2 sub-cell offset channels (dx, dy)
        self.start_head = nn.Conv2d(fpn_dim, 3, kernel_size=1)
        # End point (drag/swipe): 1 heatmap channel + 2 sub-cell offset channels (dx, dy)
        self.end_head = nn.Conv2d(fpn_dim, 3, kernel_size=1)

        # Action-type head combines temporal hidden state + pooled conditioned spatial features
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim + fpn_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

        # Learnable / calibrated inference temperatures
        self.register_buffer("action_temperature", torch.tensor(1.0))
        self.register_buffer("spatial_temperature", torch.tensor(1.0))

    def config_dict(self) -> dict:
        return {
            "num_tasks": self.num_tasks,
            "num_actions": self.num_actions,
            "fpn_dim": self.fpn_dim,
            "global_dim": self.global_dim,
            "hidden_dim": self.hidden_dim,
            "task_emb_dim": self.task_emb_dim,
            "prev_action_emb_dim": self.prev_action_emb_dim,
            "dropout": self.dropout,
            "input_w": INPUT_W,
            "input_h": INPUT_H,
            "grid_w": GRID_W,
            "grid_h": GRID_H,
        }

    def forward_sequence(
        self,
        images: torch.Tensor,         # (B, T, 3, 288, 512)
        task_ids: torch.Tensor,       # (B, T) long
        prev_actions: torch.Tensor,   # (B, T) long in [0..num_actions]
        step_scalars: torch.Tensor,   # (B, T, STEP_SCALAR_DIM) float
        dts: torch.Tensor,            # (B, T, 1) float
        h0: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B, T = images.shape[:2]
        flat_imgs = images.reshape(B * T, *images.shape[2:])
        spatial_flat, global_flat = self.visual(flat_imgs)
        spatial_seq = spatial_flat.reshape(B, T, self.fpn_dim, GRID_H, GRID_W)
        global_seq = global_flat.reshape(B, T, self.global_dim)

        t_emb = self.task_emb(task_ids.clamp(0, self.num_tasks - 1))
        pa_emb = self.prev_action_emb(prev_actions.clamp(0, self.num_actions))
        temporal_in = torch.cat([global_seq, t_emb, pa_emb, step_scalars], dim=-1)

        h = h0
        hs = []
        for t in range(T):
            h = self.temporal(temporal_in[:, t], h, dts[:, t])
            hs.append(h)
        h_seq = torch.stack(hs, dim=1)  # (B, T, hidden_dim)

        # Apply FiLM conditioning to spatial maps in one batched pass
        h_flat = h_seq.reshape(B * T, self.hidden_dim)
        gamma, beta = self.film(h_flat).chunk(2, dim=-1)
        gamma = gamma.view(B * T, self.fpn_dim, 1, 1)
        beta = beta.view(B * T, self.fpn_dim, 1, 1)
        cond_spatial = spatial_flat * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        coords = self._coord_grid.expand(B * T, -1, -1, -1).to(dtype=cond_spatial.dtype)
        dec = self.spatial_decoder(torch.cat([cond_spatial, coords], dim=1))

        start_raw = self.start_head(dec)
        end_raw = self.end_head(dec)

        start_logits = start_raw[:, 0].reshape(B, T, GRID_H, GRID_W)
        start_offset = torch.sigmoid(start_raw[:, 1:3]).reshape(B, T, 2, GRID_H, GRID_W)
        end_logits = end_raw[:, 0].reshape(B, T, GRID_H, GRID_W)
        end_offset = torch.sigmoid(end_raw[:, 1:3]).reshape(B, T, 2, GRID_H, GRID_W)

        dec_pool = dec.mean(dim=(-2, -1))
        action_logits = self.action_head(torch.cat([h_flat, dec_pool], dim=-1)).reshape(B, T, self.num_actions)

        return {
            "action_logits": action_logits,
            "start_logits": start_logits,
            "start_offset": start_offset,
            "end_logits": end_logits,
            "end_offset": end_offset,
            "h_last": h,
        }

    @torch.no_grad()
    def step(
        self,
        image: torch.Tensor,         # (1, 3, 288, 512)
        task_id: torch.Tensor,       # (1,) long
        prev_action: torch.Tensor,   # (1,) long
        step_scalar: torch.Tensor,   # (1, STEP_SCALAR_DIM) float
        dt: torch.Tensor,            # (1, 1) float
        h: Optional[torch.Tensor] = None,
    ) -> tuple[PixelAction, torch.Tensor]:
        out = self.forward_sequence(
            images=image.unsqueeze(1),
            task_ids=task_id.unsqueeze(1),
            prev_actions=prev_action.unsqueeze(1),
            step_scalars=step_scalar.unsqueeze(1),
            dts=dt.unsqueeze(1),
            h0=h,
        )
        act_t = float(self.action_temperature.item()) or 1.0
        sp_t = float(self.spatial_temperature.item()) or 1.0

        act_probs = F.softmax(out["action_logits"][0, 0] / act_t, dim=-1)
        act_idx = int(act_probs.argmax().item())
        act_conf = float(act_probs[act_idx].item())
        kind = IDX_TO_ACTION[act_idx]

        x1, y1, sp1_conf = decode_spatial_point(
            out["start_logits"][0, 0] / sp_t,
            out["start_offset"][0, 0],
        )
        x2, y2, sp2_conf = decode_spatial_point(
            out["end_logits"][0, 0] / sp_t,
            out["end_offset"][0, 0],
        )

        if kind in ("back", "wait", "done"):
            combined_conf = act_conf
            sp1_conf_out, sp2_conf_out = 1.0, 1.0
        elif kind == "click":
            combined_conf = act_conf * math.sqrt(max(1e-6, sp1_conf))
            sp1_conf_out, sp2_conf_out = sp1_conf, 1.0
        else:
            combined_conf = act_conf * math.sqrt(max(1e-6, sp1_conf * sp2_conf))
            sp1_conf_out, sp2_conf_out = sp1_conf, sp2_conf

        action = PixelAction(
            kind=kind,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            conf=combined_conf,
            action_conf=act_conf,
            spatial_conf=sp1_conf_out,
            end_spatial_conf=sp2_conf_out,
        )
        return action, out["h_last"]


def decode_spatial_point(
    heatmap_logits: torch.Tensor,  # (GRID_H, GRID_W)
    offset_map: torch.Tensor,      # (2, GRID_H, GRID_W) in [0, 1]
    screen_w: int = SCREEN_W,
    screen_h: int = SCREEN_H,
) -> tuple[int, int, float]:
    """Decode peak spatial cell + sub-cell offset into exact pixel coordinates.

    Returns (px, py, local_3x3_mass) where local_3x3_mass is the probability mass
    within the 3x3 neighborhood of the peak cell (better calibrated than single-cell peak
    when Gaussian soft targets spread mass over adjacent cells).
    """
    probs = F.softmax(heatmap_logits.reshape(-1), dim=0).reshape(GRID_H, GRID_W)
    flat_idx = int(probs.argmax().item())
    gy, gx = divmod(flat_idx, GRID_W)
    dx = float(offset_map[0, gy, gx].item())
    dy = float(offset_map[1, gy, gx].item())

    y0, y1 = max(0, gy - 1), min(GRID_H, gy + 2)
    x0, x1 = max(0, gx - 1), min(GRID_W, gx + 2)
    local_mass = float(probs[y0:y1, x0:x1].sum().item())

    px = int(round(((gx + dx) / GRID_W) * screen_w))
    py = int(round(((gy + dy) / GRID_H) * screen_h))
    px = max(0, min(screen_w - 1, px))
    py = max(0, min(screen_h - 1, py))
    return px, py, local_mass


def load_compatible_state_dict(model: E2EVisualCfCPolicy, state_dict: dict[str, torch.Tensor]) -> None:
    """Load *state_dict* into *model*, cleanly adapting `task_emb.weight` if KNOWN_TASKS grew."""
    own = model.state_dict()
    adapted: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k not in own:
            continue
        if v.shape == own[k].shape:
            adapted[k] = v
        elif k == "task_emb.weight" and v.ndim == 2 and own[k].ndim == 2 and v.shape[1] == own[k].shape[1]:
            merged = own[k].clone()
            n_copy = min(v.shape[0], merged.shape[0])
            merged[:n_copy] = v[:n_copy].to(merged.device, dtype=merged.dtype)
            adapted[k] = merged
    model.load_state_dict(adapted, strict=True)


def encode_gaussian_target(
    px: torch.Tensor,          # (...) in [0, SCREEN_W)
    py: torch.Tensor,          # (...) in [0, SCREEN_H)
    sigma: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode pixel coordinates into:
      * soft 2D Gaussian distribution over (GRID_H * GRID_W)
      * integer cell indices (gy, gx)
      * sub-cell offsets (dx, dy) in [0, 1]
    """
    fx = (px.float() / SCREEN_W).clamp(0.0, 1.0 - 1e-5) * GRID_W
    fy = (py.float() / SCREEN_H).clamp(0.0, 1.0 - 1e-5) * GRID_H
    gx = fx.floor().long().clamp(0, GRID_W - 1)
    gy = fy.floor().long().clamp(0, GRID_H - 1)
    dx = (fx - gx.float()).clamp(0.0, 1.0)
    dy = (fy - gy.float()).clamp(0.0, 1.0)

    grid_x = torch.arange(GRID_W, device=px.device, dtype=torch.float32)
    grid_y = torch.arange(GRID_H, device=px.device, dtype=torch.float32)
    dist2 = (grid_y.view(1, GRID_H, 1) - gy.float().reshape(-1, 1, 1)) ** 2 + (
        grid_x.view(1, 1, GRID_W) - gx.float().reshape(-1, 1, 1)
    ) ** 2
    soft = F.softmax((-dist2 / (2.0 * sigma * sigma)).reshape(-1, GRID_H * GRID_W), dim=-1)
    return soft.reshape(*px.shape, GRID_H * GRID_W), gy, gx, dx, dy


def compute_e2e_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    action_weights: Optional[torch.Tensor] = None,
    sigma: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-task sequence loss: action CE + Gaussian heatmap KL + offset SmoothL1."""
    mask = batch["valid_mask"].float()                 # (B, T)
    sample_w = batch["sample_weight"].float() * mask   # (B, T)
    denom = sample_w.sum().clamp(min=1.0)

    act_logits = outputs["action_logits"]              # (B, T, A)
    act_targets = batch["action_ids"].long()           # (B, T)
    act_ce = F.cross_entropy(
        act_logits.reshape(-1, act_logits.shape[-1]),
        act_targets.reshape(-1),
        weight=action_weights,
        reduction="none",
    ).reshape_as(mask)
    loss_act = (act_ce * sample_w).sum() / denom

    # Start spatial supervision on click (0), drag (1), swipe (2)
    has_start = ((act_targets <= 2) & (mask > 0.5)).float() * batch["sample_weight"].float()
    start_denom = has_start.sum().clamp(min=1.0)
    soft1, gy1, gx1, dx1, dy1 = encode_gaussian_target(batch["x1"], batch["y1"], sigma=sigma)
    log_p1 = F.log_softmax(outputs["start_logits"].reshape(*act_targets.shape, GRID_H * GRID_W), dim=-1)
    kl1 = -(soft1 * log_p1).sum(dim=-1)
    loss_start_hm = (kl1 * has_start).sum() / start_denom

    # Gather predicted sub-cell offset at target cell (gy1, gx1)
    B, T = act_targets.shape
    b_idx = torch.arange(B, device=act_targets.device).view(B, 1).expand(B, T)
    t_idx = torch.arange(T, device=act_targets.device).view(1, T).expand(B, T)
    pred_off1 = outputs["start_offset"][b_idx, t_idx, :, gy1, gx1]  # (B, T, 2)
    tgt_off1 = torch.stack([dx1, dy1], dim=-1)
    off1_err = F.smooth_l1_loss(pred_off1, tgt_off1, reduction="none").mean(dim=-1)
    loss_start_off = (off1_err * has_start).sum() / start_denom

    # End spatial supervision on drag (1), swipe (2)
    has_end = (((act_targets == 1) | (act_targets == 2)) & (mask > 0.5)).float() * batch["sample_weight"].float()
    end_count = has_end.sum()
    if end_count.item() > 0:
        soft2, gy2, gx2, dx2, dy2 = encode_gaussian_target(batch["x2"], batch["y2"], sigma=sigma)
        log_p2 = F.log_softmax(outputs["end_logits"].reshape(*act_targets.shape, GRID_H * GRID_W), dim=-1)
        kl2 = -(soft2 * log_p2).sum(dim=-1)
        loss_end_hm = (kl2 * has_end).sum() / end_count.clamp(min=1.0)
        pred_off2 = outputs["end_offset"][b_idx, t_idx, :, gy2, gx2]
        tgt_off2 = torch.stack([dx2, dy2], dim=-1)
        off2_err = F.smooth_l1_loss(pred_off2, tgt_off2, reduction="none").mean(dim=-1)
        loss_end_off = (off2_err * has_end).sum() / end_count.clamp(min=1.0)
    else:
        loss_end_hm = act_logits.new_tensor(0.0)
        loss_end_off = act_logits.new_tensor(0.0)

    total = loss_act + 1.2 * loss_start_hm + 0.8 * loss_start_off + 1.2 * loss_end_hm + 0.8 * loss_end_off
    metrics = {
        "total": float(total.item()),
        "action": float(loss_act.item()),
        "start_hm": float(loss_start_hm.item()),
        "start_off": float(loss_start_off.item()),
        "end_hm": float(loss_end_hm.item()),
        "end_off": float(loss_end_off.item()),
    }
    return total, metrics
