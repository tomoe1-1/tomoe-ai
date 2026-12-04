"""Model persistence and inference for the distillation policy.

Format (models/model_vN.npz + models/model_vN.json):
    npz: W (n_labels, feature_dim) float32, b (n_labels,) float32
    json: featurizer (vocabs + alias map + dropped features), metrics,
          data provenance

The model is a multinomial logistic regression (softmax); inference is a
single matvec, cheap enough to run on every frame later.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import Featurizer


class PolicyModel:
    def __init__(self, W: np.ndarray, b: np.ndarray, featurizer: Featurizer,
                 backoff: dict = None, temperature: float = 1.0):
        self.W = W
        self.b = b
        self.featurizer = featurizer
        # Post-hoc calibration fitted on the validation role; 1.0 means the
        # model is used as trained (older model files have no field).
        self.temperature = float(temperature or 1.0)
        # (task, page) -> majority label, built from training pairs. Used
        # when the model itself is unconfident — a counting baseline is a
        # better guess than a spread-out softmax in ambiguous states.
        self.backoff = dict(backoff or {})

    @property
    def n_labels(self) -> int:
        return self.W.shape[0]

    @property
    def labels(self) -> list:
        return self.featurizer.vocabs["label"].values

    def probs(self, pair) -> np.ndarray:
        x = self.featurizer.vector(pair)
        logits = (self.W @ x + self.b) / self.temperature
        logits -= logits.max()
        np.exp(logits, out=logits)
        logits /= logits.sum()
        return logits

    def predict_one(self, pair):
        """Return (label_string, prob)."""
        p = self.probs(pair)
        i = int(p.argmax())
        return self.labels[i], float(p[i])

    def predict_topk(self, pair, k: int = 3):
        p = self.probs(pair)
        top = np.argsort(-p)[:k]
        return [(self.labels[i], float(p[i])) for i in top]

    def predict_with_backoff(self, pair, threshold: float = 0.7):
        """Model prediction, falling back to the (task, page) majority when
        the model is unconfident. Returns (label_or_None, prob, source)."""
        p = self.probs(pair)
        i = int(p.argmax())
        if p[i] >= threshold:
            return self.labels[i], float(p[i]), "model"
        fb = self.backoff.get((pair.task, pair.page))
        if fb is not None:
            return fb, float(p[i]), "backoff"
        return None, float(p[i]), "abstain"

    def save(self, model_dir, version: int, meta: dict) -> tuple:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        npz_path = model_dir / f"model_v{version}.npz"
        json_path = model_dir / f"model_v{version}.json"
        np.savez(npz_path, W=self.W.astype(np.float32), b=self.b.astype(np.float32))
        payload = {
            "version": version,
            "n_labels": int(self.n_labels),
            "feature_dim": int(self.featurizer.dim),
            "featurizer": self.featurizer.to_dict(),
            "temperature": self.temperature,
            "backoff": {f"{t}|{p}": l for (t, p), l in self.backoff.items()},
            "metrics": meta.get("metrics", {}),
            "data": meta.get("data", {}),
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                             encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, model_dir, version: int) -> "PolicyModel":
        model_dir = Path(model_dir)
        with np.load(model_dir / f"model_v{version}.npz") as z:
            W, b = z["W"], z["b"]
        payload = json.loads((model_dir / f"model_v{version}.json")
                             .read_text(encoding="utf-8"))
        backoff = {}
        for k, l in payload.get("backoff", {}).items():
            t, _, p = k.partition("|")
            backoff[(t, p)] = l
        return cls(W, b, Featurizer.from_dict(payload["featurizer"]), backoff,
                   temperature=payload.get("temperature", 1.0))
