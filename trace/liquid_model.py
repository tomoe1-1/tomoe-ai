"""Optional PyTorch policies and a strictly non-executing shadow adapter.

Nothing here imports a device, runner, OAS, scheduler or production updater.
CfCCell receives explicit (batch, 1) time intervals; padding cannot advance
memory. GRU and MLP also see the same causal, clipped time feature.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import Featurizer
from .liquid_data import TimeConfig
from .training import apply_temperature


class TemporalPolicy(nn.Module):
    def __init__(self, kind, feature_dim, n_labels, hidden=64, time_config=None,
                 arch="v1", dropout=0.0, cfc_mode="default", backbone_layers=1):
        super().__init__()
        if kind not in ("mlp", "gru", "cfc"):
            raise ValueError(f"unsupported temporal policy: {kind}")
        if arch not in ("v1", "v2", "v3"):
            raise ValueError(f"unsupported architecture: {arch}")
        if min(feature_dim, n_labels, hidden) < 1:
            raise ValueError("model dimensions must be positive")
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if backbone_layers < 1:
            raise ValueError("backbone_layers must be positive")
        self.kind, self.hidden = kind, hidden
        self.feature_dim, self.n_labels = feature_dim, n_labels
        self.time_config = time_config or TimeConfig()
        self.arch = arch
        self.dropout = float(dropout)
        self.cfc_mode = cfc_mode
        self.backbone_layers = int(backbone_layers)

        if arch == "v1":
            self.encoder = nn.Sequential(nn.Linear(feature_dim + 1, hidden), nn.Tanh())
            if kind == "cfc":
                try:
                    from ncps.torch import CfCCell
                except ImportError as exc:
                    raise ImportError("CfC requires ncps; run training/liquid/setup.ps1") from exc
                self.cell = CfCCell(hidden, hidden, mode=cfc_mode, backbone_units=hidden,
                                    backbone_layers=backbone_layers, backbone_dropout=self.dropout)
            elif kind == "gru":
                self.cell = nn.GRUCell(hidden, hidden)
            self.head = nn.Linear(hidden, n_labels)
        else:
            # v2: multi-scale causal time basis (5) + 8-bit area_mask unpack (8)
            # v3: additionally unpacks causal steps_in_page/episode_step/battle_count cues (+10)
            extra_dim = 13 if arch == "v2" else (23 if feature_dim >= 11 else 13)
            self._v3_step_cues = (arch == "v3" and feature_dim >= 11)
            in_dim = feature_dim + extra_dim
            self.register_buffer("_bit_shifts", torch.arange(8, dtype=torch.int64))
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(self.dropout),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            self.out_norm_x = nn.LayerNorm(hidden)
            self.out_drop = nn.Dropout(self.dropout)
            if kind == "cfc":
                try:
                    from ncps.torch import CfCCell
                except ImportError as exc:
                    raise ImportError("CfC requires ncps; run training/liquid/setup.ps1") from exc
                self.cell = CfCCell(
                    hidden, hidden,
                    mode=cfc_mode,
                    backbone_activation="silu",
                    backbone_units=hidden * 2,
                    backbone_layers=backbone_layers,
                    backbone_dropout=self.dropout,
                )
                self.out_norm_h = nn.LayerNorm(hidden)
                if arch == "v3":
                    self.fusion_gate = nn.Linear(hidden * 2, hidden)
                    self.head = nn.Linear(hidden * 3, n_labels)
                else:
                    self.head = nn.Linear(hidden * 2, n_labels)
            elif kind == "gru":
                self.cell = nn.GRUCell(hidden, hidden)
                self.out_norm_h = nn.LayerNorm(hidden)
                if arch == "v3":
                    self.fusion_gate = nn.Linear(hidden * 2, hidden)
                    self.head = nn.Linear(hidden * 3, n_labels)
                else:
                    self.head = nn.Linear(hidden * 2, n_labels)
            else:
                self.head = nn.Linear(hidden, n_labels)

    def _encode_inputs(self, features, deltas):
        if self.arch == "v1":
            time_feature = torch.log1p(deltas) / math.log1p(self.time_config.max_delta_s)
            return self.encoder(torch.cat((features, time_feature.unsqueeze(-1)), -1))
        # Causal multi-scale continuous-time basis + bit-exact area_mask unpack
        dt_log = torch.log1p(deltas) / math.log1p(self.time_config.max_delta_s)
        dt_lin = deltas / self.time_config.max_delta_s
        dt_fast = torch.exp(-deltas / 1.0)
        dt_med = torch.exp(-deltas / 5.0)
        dt_slow = torch.exp(-deltas / 30.0)
        time_feats = torch.stack((dt_log, dt_lin, dt_fast, dt_med, dt_slow), dim=-1)
        mask_int = torch.clamp(torch.round(features[..., -1] * 255.0), 0.0, 255.0).to(torch.int64)
        mask_bits = ((mask_int.unsqueeze(-1) >> self._bit_shifts) & 1).to(features.dtype)
        parts = [features, time_feats, mask_bits]
        if self._v3_step_cues:
            # Causal numeric layout tail (trace/features.py):
            # -11: steps_in_page/20, -5: episode_step/100, -2: battle_count/30
            steps_raw = torch.clamp(torch.round(features[..., -11] * 20.0), 0.0, 20.0)
            ep_raw = torch.clamp(torch.round(features[..., -5] * 100.0), 0.0, 100.0)
            bat_raw = torch.clamp(torch.round(features[..., -2] * 30.0), 0.0, 30.0)
            step_cues = torch.stack((
                torch.log1p(steps_raw) / math.log1p(20.0),
                (steps_raw == 0).to(features.dtype),
                (steps_raw == 1).to(features.dtype),
                (steps_raw == 2).to(features.dtype),
                (steps_raw >= 3).to(features.dtype),
                torch.log1p(ep_raw) / math.log1p(100.0),
                (ep_raw == 0).to(features.dtype),
                (ep_raw >= 10).to(features.dtype),
                torch.log1p(bat_raw) / math.log1p(30.0),
                (bat_raw > 0).to(features.dtype),
            ), dim=-1)
            parts.append(step_cues)
        return self.encoder(torch.cat(parts, dim=-1))

    def forward(self, features, deltas, resets, hidden=None, valid=None):
        batch, length, dimension = features.shape
        if dimension != self.feature_dim or length < 1:
            raise ValueError("invalid feature shape")
        if deltas.shape != (batch, length) or resets.shape != (batch, length):
            raise ValueError("time/reset shapes must match the sequence")
        encoded = self._encode_inputs(features, deltas)
        if self.kind == "mlp":
            if self.arch == "v1":
                return self.head(encoded), None
            return self.head(self.out_drop(self.out_norm_x(encoded))), None
        if hidden is None:
            hidden = features.new_zeros((batch, self.hidden))
        if valid is None:
            valid = torch.ones_like(resets, dtype=torch.bool)
        outputs = []
        for step in range(length):
            reset = (resets[:, step] & valid[:, step]).unsqueeze(-1)
            hidden = torch.where(reset, torch.zeros_like(hidden), hidden)
            if self.kind == "cfc":
                _, updated = self.cell(encoded[:, step], hidden,
                                       deltas[:, step, None] / self.time_config.scale_s)
            else:
                updated = self.cell(encoded[:, step], hidden)
            hidden = torch.where(valid[:, step, None], updated, hidden)
            if self.arch == "v1":
                outputs.append(self.head(hidden))
            elif self.arch == "v2":
                fused = torch.cat((self.out_norm_h(hidden), self.out_norm_x(encoded[:, step])), dim=-1)
                outputs.append(self.head(self.out_drop(fused)))
            else:
                hn = self.out_norm_h(hidden)
                xn = self.out_norm_x(encoded[:, step])
                gate = torch.sigmoid(self.fusion_gate(torch.cat((hn, xn), dim=-1)))
                fused = torch.cat((hn * gate, xn * (1.0 - gate), hn + xn), dim=-1)
                outputs.append(self.head(self.out_drop(fused)))
        return torch.stack(outputs, 1), hidden


class EnsembleTemporalPolicy(nn.Module):
    """Probability-space Bayesian Model Average over verified TemporalPolicy members.

    Each member runs with its own isolated hidden state and validation-calibrated
    temperature; forward() returns log(sum_m w_m * softmax(logits_m / T_m)) so
    downstream `logits.softmax(-1)` and `ShadowPolicy` temperature calibration
    work without changing the shadow contract or checkpoint format_version.
    """

    def __init__(self, members, member_specs, feature_dim, n_labels, time_config=None):
        super().__init__()
        if not members or len(members) != len(member_specs):
            raise ValueError("ensemble requires at least one member with matching specs")
        self.kind = "cfc"
        self.arch = "v3_ens"
        self.dropout = 0.0
        self.cfc_mode = "ensemble"
        self.feature_dim = int(feature_dim)
        self.n_labels = int(n_labels)
        self.time_config = time_config or TimeConfig()
        self.members = nn.ModuleList(members)
        cleaned_specs = []
        total_w = 0.0
        for spec in member_specs:
            t = float(spec.get("temperature", 1.0))
            w = float(spec.get("weight", 1.0))
            if not math.isfinite(t) or t <= 0 or not math.isfinite(w) or w <= 0:
                raise ValueError("ensemble member temperature and weight must be finite positive")
            total_w += w
            cleaned_specs.append({
                "kind": str(spec["kind"]),
                "hidden": int(spec["hidden"]),
                "arch": str(spec.get("arch", "v1")),
                "dropout": float(spec.get("dropout", 0.0)),
                "cfc_mode": str(spec.get("cfc_mode", "default")),
                "backbone_layers": int(spec.get("backbone_layers", 1)),
                "temperature": t,
                "weight": w,
                **({"source_run": str(spec["source_run"])} if spec.get("source_run") else {}),
            })
        for spec in cleaned_specs:
            spec["weight"] = spec["weight"] / total_w
        self.member_specs = cleaned_specs
        self.hidden = max(m.hidden for m in self.members)
        self.backbone_layers = max(m.backbone_layers for m in self.members)

    @classmethod
    def from_specs(cls, member_specs, feature_dim, n_labels, time_config=None):
        tc = time_config or TimeConfig()
        members = [
            TemporalPolicy(
                spec["kind"], feature_dim, n_labels, int(spec["hidden"]), tc,
                arch=spec.get("arch", "v1"),
                dropout=float(spec.get("dropout", 0.0)),
                cfc_mode=spec.get("cfc_mode", "default"),
                backbone_layers=int(spec.get("backbone_layers", 1)),
            )
            for spec in member_specs
        ]
        return cls(members, member_specs, feature_dim, n_labels, tc)

    def forward(self, features, deltas, resets, hidden=None, valid=None):
        if hidden is None:
            prev_hiddens = [None] * len(self.members)
        else:
            if not isinstance(hidden, (tuple, list)) or len(hidden) != len(self.members):
                raise ValueError("ensemble hidden state must match member count")
            prev_hiddens = hidden
        next_hiddens = []
        weighted_probs = None
        for member, spec, prev_h in zip(self.members, self.member_specs, prev_hiddens):
            logits_m, next_h = member(features, deltas, resets, hidden=prev_h, valid=valid)
            probs_m = torch.softmax(logits_m / float(spec["temperature"]), dim=-1)
            w = float(spec["weight"])
            weighted_probs = probs_m * w if weighted_probs is None else weighted_probs + probs_m * w
            next_hiddens.append(next_h)
        return torch.log(weighted_probs.clamp_min(1e-12)), tuple(next_hiddens)


def save_checkpoint(directory, model, featurizer, temperature, data):
    """Write a new candidate directory, never overwrite an existing model."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    weights = directory / "policy.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, weights)
    payload = {
        "format_version": 1, "mode": "shadow_only", "execute": False,
        "kind": model.kind, "hidden": model.hidden,
        "feature_dim": model.feature_dim, "n_labels": model.n_labels,
        "featurizer": featurizer.to_dict(),
        "time_config": asdict(model.time_config), "temperature": float(temperature),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "data": data,
    }
    if isinstance(model, EnsembleTemporalPolicy):
        payload["arch"] = model.arch
        payload["cfc_mode"] = model.cfc_mode
        payload["ensemble_members"] = model.member_specs
    elif (model.arch != "v1" or model.dropout != 0.0
            or model.cfc_mode != "default" or model.backbone_layers != 1):
        payload["arch"] = model.arch
        payload["dropout"] = model.dropout
        payload["cfc_mode"] = model.cfc_mode
        payload["backbone_layers"] = model.backbone_layers
    (directory / "policy.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_checkpoint(directory, device="cpu"):
    directory = Path(directory)
    payload = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
    if (payload.get("format_version") != 1 or payload.get("mode") != "shadow_only"
            or payload.get("execute") is not False):
        raise ValueError("not a supported shadow-only checkpoint")
    temperature = float(payload["temperature"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("checkpoint temperature must be finite and positive")
    featurizer = Featurizer.from_dict(payload["featurizer"])
    if (featurizer.dim != payload["feature_dim"]
            or len(featurizer.vocabs["label"]) != payload["n_labels"]):
        raise ValueError("checkpoint feature/label schema mismatch")
    weights = directory / "policy.pt"
    weight_bytes = weights.read_bytes()
    if hashlib.sha256(weight_bytes).hexdigest() != payload["weights_sha256"]:
        raise ValueError("checkpoint weight checksum mismatch")
    if "ensemble_members" in payload:
        model = EnsembleTemporalPolicy.from_specs(
            payload["ensemble_members"], featurizer.dim, payload["n_labels"],
            TimeConfig(**payload["time_config"]),
        )
    else:
        model = TemporalPolicy(
            payload["kind"], featurizer.dim, payload["n_labels"],
            payload["hidden"], TimeConfig(**payload["time_config"]),
            arch=payload.get("arch", "v1"),
            dropout=float(payload.get("dropout", 0.0)),
            cfc_mode=payload.get("cfc_mode", "default"),
            backbone_layers=int(payload.get("backbone_layers", 1)),
        )
    # No pickled models or arbitrary checkpoint objects are deserialized.
    model.load_state_dict(torch.load(BytesIO(weight_bytes), map_location="cpu", weights_only=True))
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("checkpoint contains non-finite parameters")
    model.to(device).eval()
    return model, featurizer, payload


class ShadowPolicy:
    """Consume decision-aligned observations, not arbitrary screenshot polls.

    Memory is bounded and isolated per device/session/task. Actual previous
    controller actions populate the state; model predictions never become
    labels or inputs by themselves. Even a legal, confident prediction always
    returns action=None and execute=False.
    """

    def __init__(self, directory, device="cpu", confidence=0.85, max_streams=32,
                 allow_execute=False):
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        if max_streams < 1:
            raise ValueError("max_streams must be positive")
        self.model, self.featurizer, self.meta = load_checkpoint(directory, device)
        self.device = device
        self.confidence, self.max_streams = confidence, max_streams
        # Runtime play switch only. Checkpoint meta stays shadow_only.
        self.allow_execute = bool(allow_execute)
        self.labels = self.featurizer.vocabs["label"].values
        self.tasks = set(self.meta["data"]["tasks"])
        if not self.tasks or not all(t in self.featurizer.vocabs["task"].index for t in self.tasks):
            raise ValueError("checkpoint tasks do not match the feature schema")
        self.memory = OrderedDict()

    def reset(self, device=None):
        if device is None:
            self.memory.clear()
        else:
            self.memory.pop(device, None)

    def observe(self, pair, *, device, session, timestamp, legal_labels=None,
                baseline_label=None):
        if not isinstance(device, str) or not device or not isinstance(session, str) or not session:
            raise ValueError("explicit device and session IDs are required")
        result = {
            "mode": "shadow_only", "execute": False, "action": None,
            "device": device, "session": session, "task": pair.task,
            "episode_step": pair.episode_step, "prediction": None,
            "confidence": 0.0, "would_accept": False,
            "model_kind": self.model.kind, "model_sha256": self.meta["weights_sha256"],
        }
        if pair.task not in self.tasks:
            self.reset(device)
            return dict(result, abstain_reason="untrained_task")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)):
            self.reset(device)
            return dict(result, abstain_reason="invalid_timestamp")
        if isinstance(pair.episode_step, bool) or not isinstance(pair.episode_step, int) or pair.episode_step < 0:
            self.reset(device)
            return dict(result, abstain_reason="invalid_episode_step")
        if legal_labels is not None and (not isinstance(legal_labels, (list, tuple, set))
                                        or not all(isinstance(v, str) for v in legal_labels)):
            raise ValueError("legal_labels must be an explicit collection of labels")
        old = self.memory.get(device)
        reason = None
        if old is None:
            reason = "new_stream"
        elif old["session"] != session or old["task"] != pair.task:
            reason = "new_session_or_task"
        elif timestamp < old["timestamp"]:
            self.reset(device)
            return dict(result, abstain_reason="timestamp_regressed")
        elif pair.episode_step <= old["step"]:
            return dict(result, abstain_reason="duplicate_or_regressed_step")
        elif pair.episode_step != old["step"] + 1:
            reason = "missing_decision_steps"
        previous = None if reason else old["timestamp"]
        delta, reset = self.model.time_config.interval(previous, timestamp)
        if reset and reason is None:
            reason = "long_observation_gap"
        hidden = None if reset else old["hidden"]
        try:
            row = self.featurizer.vector(pair)
            if not np.isfinite(row).all():
                raise ValueError("non-finite features")
            x = torch.as_tensor(row, dtype=torch.float32, device=self.device)[None, None]
            dt = torch.tensor([[delta]], dtype=torch.float32, device=self.device)
            rst = torch.tensor([[reset]], dtype=torch.bool, device=self.device)
            with torch.inference_mode():
                logits, hidden = self.model(x, dt, rst, hidden)
                raw = logits[0, 0].softmax(-1).cpu().numpy()
            probs = apply_temperature(raw[None], self.meta["temperature"])[0]
            if not np.isfinite(probs).all():
                raise ValueError("non-finite probabilities")
        except (TypeError, ValueError, OverflowError) as exc:
            self.reset(device)
            return dict(result, abstain_reason="invalid_state", detail=str(exc))
        self.memory[device] = {
            "session": session, "task": pair.task, "timestamp": timestamp,
            "step": pair.episode_step, "hidden": hidden,
        }
        self.memory.move_to_end(device)
        while len(self.memory) > self.max_streams:
            self.memory.popitem(last=False)
        index = int(probs.argmax())
        prediction, confidence = self.labels[index], float(probs[index])
        if pair.page not in self.featurizer.vocabs["page"].index or pair.page in (None, "__none__"):
            abstain = "unknown_page"
        elif prediction == "__none__":
            abstain = "reserved_label"
        elif confidence < self.confidence:
            abstain = "low_confidence"
        elif legal_labels is None:
            abstain = "legal_candidates_not_supplied"
        elif prediction not in legal_labels:
            abstain = "no_verified_legal_candidate"
        else:
            abstain = None
        would = abstain is None
        out = dict(result, prediction=prediction, confidence=confidence,
                   would_accept=would, abstain_reason=abstain,
                   memory_reset=reset, reset_reason=reason, delta_s=delta,
                   baseline_agreement=(prediction == baseline_label
                                       if baseline_label is not None else None))
        if would and self.allow_execute:
            out["execute"] = True
            out["action"] = prediction
            out["mode"] = "execute_authorized"
        return out
