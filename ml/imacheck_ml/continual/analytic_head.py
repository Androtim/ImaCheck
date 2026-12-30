"""Exact Recursive Least Squares (RLS) + Cosine k-NN Continual Classifier with Exact Unlearning."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from imacheck_ml.config import ContinualConfig


@dataclass
class StoredSample:
    """Exact stored representation of a feedback sample for k-NN and rank-1 unlearning."""

    sample_id: str
    embedding: np.ndarray  # float64 unit vector, shape (D,)
    label: int  # 0 = real, 1 = AI-generated
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContinualPrediction:
    """Blended prediction returned by `AnalyticContinualClassifier.predict`."""

    blended_prob: float
    base_prob: float
    rls_prob: float
    knn_prob: float
    max_similarity: float
    num_memory_samples: int
    adaptation_strength: float


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _normalize_embedding(embedding: np.ndarray, expected_dim: int) -> np.ndarray:
    vec = np.asarray(embedding, dtype=np.float64).reshape(-1)
    if vec.shape[0] != expected_dim:
        raise ValueError(
            f"Expected embedding of dimension {expected_dim}, got {vec.shape[0]}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError("Embedding contains NaN or Inf values.")
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec


class AnalyticContinualClassifier:
    """On-device/server Analytic Online Head combining Exact RLS Ridge Regression & Cosine k-NN.

    Mathematical Guarantees:
      - Maintains exact regularized normal equations in float64:
            A = diag(lambda, ..., lambda, bias_lambda) + sum_i w_i * x_tilde_i x_tilde_i^T
            b = sum_i w_i * t_i * x_tilde_i
            w = A^{-1} b
        where `x_tilde = [unit_embedding, 1.0]` and `t_i = 2 * label_i - 1 in {-1, +1}`.
      - `add_sample(sample_id, embedding, label)` executes a rank-1 update (`A += w x x^T`, `b += w t x`)
        and solves `w = A^{-1} b`.
      - `unlearn_sample(sample_id)` executes exact mathematical rank-1 unlearning
        (`A -= w x x^T`, `b -= w t x`), removes `sample_id` from both RLS and Cosine k-NN memory,
        and recomputes `w` — mathematically identical to never having seen that sample!
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        ridge_lambda: float = 1.0,
        bias_lambda: float = 1e-2,
        rls_score_scale: float = 2.5,
        knn_k: int = 7,
        knn_temperature: float = 0.15,
        base_blend_weight: float = 0.50,
        rls_blend_weight: float = 0.30,
        knn_blend_weight: float = 0.20,
        warmup_samples_for_full_blend: int = 16,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0.")
        if ridge_lambda <= 0.0 or bias_lambda <= 0.0:
            raise ValueError("ridge_lambda and bias_lambda must be strictly positive.")

        self.embedding_dim = int(embedding_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.bias_lambda = float(bias_lambda)
        self.rls_score_scale = float(rls_score_scale)
        self.knn_k = max(1, int(knn_k))
        self.knn_temperature = max(1e-3, float(knn_temperature))
        self.base_blend_weight = float(base_blend_weight)
        self.rls_blend_weight = float(rls_blend_weight)
        self.knn_blend_weight = float(knn_blend_weight)
        self.warmup_samples_for_full_blend = max(1, int(warmup_samples_for_full_blend))

        self._aug_dim = self.embedding_dim + 1
        self.A: np.ndarray = self._initial_A()
        self.b: np.ndarray = np.zeros(self._aug_dim, dtype=np.float64)
        self.w: np.ndarray = np.zeros(self._aug_dim, dtype=np.float64)
        self._samples: dict[str, StoredSample] = {}

    @classmethod
    def from_config(cls, config: ContinualConfig) -> "AnalyticContinualClassifier":
        return cls(
            embedding_dim=config.embedding_dim,
            ridge_lambda=config.rls_ridge_lambda,
            bias_lambda=config.rls_bias_lambda,
            rls_score_scale=config.rls_score_scale,
            knn_k=config.knn_k,
            knn_temperature=config.knn_temperature,
            base_blend_weight=config.base_blend_weight,
            rls_blend_weight=config.rls_blend_weight,
            knn_blend_weight=config.knn_blend_weight,
            warmup_samples_for_full_blend=config.warmup_samples_for_full_blend,
        )

    def _initial_A(self) -> np.ndarray:
        diag = np.full(self._aug_dim, self.ridge_lambda, dtype=np.float64)
        diag[-1] = self.bias_lambda
        return np.diag(diag)

    @staticmethod
    def _augment(unit_vec: np.ndarray) -> np.ndarray:
        x_tilde = np.empty(unit_vec.shape[0] + 1, dtype=np.float64)
        x_tilde[:-1] = unit_vec
        x_tilde[-1] = 1.0
        return x_tilde

    def _solve_weights(self) -> None:
        if not self._samples:
            self.w = np.zeros(self._aug_dim, dtype=np.float64)
            return
        self.w = np.linalg.solve(self.A, self.b)

    @property
    def num_samples(self) -> int:
        return len(self._samples)

    @property
    def sample_ids(self) -> list[str]:
        return list(self._samples.keys())

    @property
    def weights(self) -> np.ndarray:
        """Copy of current linear weights `w[:D]`."""
        return self.w[:-1].copy()

    @property
    def bias(self) -> float:
        """Current linear bias scalar `w[D]`."""
        return float(self.w[-1])

    def has_sample(self, sample_id: str) -> bool:
        return sample_id in self._samples

    def add_sample(
        self,
        sample_id: str,
        embedding: np.ndarray,
        label: int,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add (or cleanly replace) a labeled sample via exact rank-1 RLS update + k-NN store."""
        if label not in (0, 1):
            raise ValueError(f"label must be 0 (real) or 1 (AI), got {label!r}.")
        if weight <= 0.0:
            raise ValueError(f"weight must be > 0, got {weight!r}.")

        # Idempotent replacement: unlearn old record first so no duplicate mass accumulates
        if sample_id in self._samples:
            self.unlearn_sample(sample_id)

        unit_vec = _normalize_embedding(embedding, self.embedding_dim)
        x_tilde = self._augment(unit_vec)
        target = 1.0 if int(label) == 1 else -1.0

        self.A += float(weight) * np.outer(x_tilde, x_tilde)
        self.b += float(weight) * target * x_tilde
        self._samples[sample_id] = StoredSample(
            sample_id=str(sample_id),
            embedding=unit_vec,
            label=int(label),
            weight=float(weight),
            metadata=dict(metadata) if metadata else {},
        )
        self._solve_weights()

    def unlearn_sample(self, sample_id: str) -> bool:
        """Exact mathematical rank-1 unlearning: `A -= w x x^T`, `b -= w y x`, remove from k-NN.

        Returns True if the sample existed and was unlearned, False otherwise.
        """
        stored = self._samples.pop(sample_id, None)
        if stored is None:
            return False

        x_tilde = self._augment(stored.embedding)
        target = 1.0 if stored.label == 1 else -1.0

        self.A -= stored.weight * np.outer(x_tilde, x_tilde)
        self.b -= stored.weight * target * x_tilde
        # Enforce exact symmetry after floating-point subtraction
        self.A = 0.5 * (self.A + self.A.T)
        self._solve_weights()
        return True

    def recompute_from_scratch(self) -> None:
        """Rebuild `A`, `b`, and `w` from scratch using stored samples to eliminate drift."""
        self.A = self._initial_A()
        self.b = np.zeros(self._aug_dim, dtype=np.float64)
        for stored in self._samples.values():
            x_tilde = self._augment(stored.embedding)
            target = 1.0 if stored.label == 1 else -1.0
            self.A += stored.weight * np.outer(x_tilde, x_tilde)
            self.b += stored.weight * target * x_tilde
        self._solve_weights()

    def predict_rls_score(self, embedding: np.ndarray) -> float:
        """Compute raw RLS ridge regression score in approximately [-1, +1]."""
        if not self._samples:
            return 0.0
        unit_vec = _normalize_embedding(embedding, self.embedding_dim)
        x_tilde = self._augment(unit_vec)
        return float(np.dot(self.w, x_tilde))

    def predict_rls_prob(self, embedding: np.ndarray) -> float:
        """Convert RLS ridge score to calibrated probability in (0, 1)."""
        if not self._samples:
            return 0.5
        score = self.predict_rls_score(embedding)
        return _sigmoid(self.rls_score_scale * score)

    def predict_knn_prob(self, embedding: np.ndarray) -> tuple[float, float]:
        """Cosine k-NN prototype probability and maximum cosine similarity."""
        if not self._samples:
            return 0.5, 0.0

        unit_vec = _normalize_embedding(embedding, self.embedding_dim)
        stored_list = list(self._samples.values())
        mat = np.stack([s.embedding for s in stored_list], axis=0)  # (N, D)
        labels = np.array([float(s.label) for s in stored_list], dtype=np.float64)
        sample_weights = np.array([s.weight for s in stored_list], dtype=np.float64)

        sims = mat @ unit_vec  # Cosine similarity in [-1, 1]
        k = min(self.knn_k, sims.shape[0])
        if k < sims.shape[0]:
            top_idx = np.argpartition(sims, -k)[-k:]
        else:
            top_idx = np.arange(sims.shape[0])

        top_sims = sims[top_idx]
        top_labels = labels[top_idx]
        top_weights = sample_weights[top_idx]

        max_sim = float(np.max(top_sims))
        scaled = (top_sims - max_sim) / self.knn_temperature
        attn = np.exp(scaled) * top_weights
        denom = float(np.sum(attn))
        if denom <= 1e-12:
            return 0.5, max_sim
        knn_prob = float(np.sum(attn * top_labels) / denom)
        return knn_prob, max_sim

    def predict(
        self,
        embedding: np.ndarray,
        base_ai_prob: float,
    ) -> ContinualPrediction:
        """Blend frozen backbone `base_ai_prob` with Exact RLS and Cosine k-NN predictions."""
        base_p = float(np.clip(base_ai_prob, 1e-6, 1.0 - 1e-6))
        if not self._samples:
            return ContinualPrediction(
                blended_prob=base_p,
                base_prob=base_p,
                rls_prob=0.5,
                knn_prob=0.5,
                max_similarity=0.0,
                num_memory_samples=0,
                adaptation_strength=0.0,
            )

        rls_p = self.predict_rls_prob(embedding)
        knn_p, max_sim = self.predict_knn_prob(embedding)

        # Ramp adaptation strength smoothly as verified samples accumulate
        count_ramp = min(1.0, self.num_samples / float(self.warmup_samples_for_full_blend))
        # High similarity to a known memory sample gives immediate local correction power
        sim_gate = max(0.0, min(1.0, (max_sim - 0.55) / 0.40))

        eff_rls_w = self.rls_blend_weight * count_ramp
        eff_knn_w = self.knn_blend_weight * max(count_ramp, sim_gate)
        eff_base_w = self.base_blend_weight + (
            (self.rls_blend_weight - eff_rls_w) + (self.knn_blend_weight - eff_knn_w)
        )

        total_w = eff_base_w + eff_rls_w + eff_knn_w
        blended = (eff_base_w * base_p + eff_rls_w * rls_p + eff_knn_w * knn_p) / total_w
        adaptation_strength = (eff_rls_w + eff_knn_w) / total_w

        return ContinualPrediction(
            blended_prob=float(np.clip(blended, 0.0, 1.0)),
            base_prob=base_p,
            rls_prob=rls_p,
            knn_prob=knn_p,
            max_similarity=max_sim,
            num_memory_samples=self.num_samples,
            adaptation_strength=float(adaptation_strength),
        )

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize full exact state (including A, b, w, and sample store) to JSON-ready dict."""
        return {
            "format_version": 1,
            "config": {
                "embedding_dim": self.embedding_dim,
                "ridge_lambda": self.ridge_lambda,
                "bias_lambda": self.bias_lambda,
                "rls_score_scale": self.rls_score_scale,
                "knn_k": self.knn_k,
                "knn_temperature": self.knn_temperature,
                "base_blend_weight": self.base_blend_weight,
                "rls_blend_weight": self.rls_blend_weight,
                "knn_blend_weight": self.knn_blend_weight,
                "warmup_samples_for_full_blend": self.warmup_samples_for_full_blend,
            },
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "w": self.w.tolist(),
            "samples": [
                {
                    "sample_id": s.sample_id,
                    "embedding": s.embedding.tolist(),
                    "label": s.label,
                    "weight": s.weight,
                    "metadata": s.metadata,
                }
                for s in self._samples.values()
            ],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "AnalyticContinualClassifier":
        cfg = state["config"]
        obj = cls(**cfg)
        obj.A = np.asarray(state["A"], dtype=np.float64)
        obj.b = np.asarray(state["b"], dtype=np.float64)
        obj.w = np.asarray(state["w"], dtype=np.float64)
        for item in state.get("samples", []):
            obj._samples[item["sample_id"]] = StoredSample(
                sample_id=str(item["sample_id"]),
                embedding=np.asarray(item["embedding"], dtype=np.float64),
                label=int(item["label"]),
                weight=float(item.get("weight", 1.0)),
                metadata=dict(item.get("metadata", {})),
            )
        return obj

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_state_dict()), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "AnalyticContinualClassifier":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state_dict(payload)

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        samples_list = list(self._samples.values())
        embeddings = (
            np.stack([s.embedding for s in samples_list], axis=0)
            if samples_list
            else np.zeros((0, self.embedding_dim), dtype=np.float64)
        )
        labels = np.array([s.label for s in samples_list], dtype=np.int64)
        weights = np.array([s.weight for s in samples_list], dtype=np.float64)
        sample_meta_json = json.dumps(
            [{"sample_id": s.sample_id, "metadata": s.metadata} for s in samples_list]
        )
        config_json = json.dumps(self.to_state_dict()["config"])

        np.savez_compressed(
            out,
            A=self.A,
            b=self.b,
            w=self.w,
            embeddings=embeddings,
            labels=labels,
            weights=weights,
            sample_meta_json=np.array(sample_meta_json),
            config_json=np.array(config_json),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "AnalyticContinualClassifier":
        with np.load(Path(path), allow_pickle=False) as data:
            cfg = json.loads(str(data["config_json"].item()))
            obj = cls(**cfg)
            obj.A = np.asarray(data["A"], dtype=np.float64)
            obj.b = np.asarray(data["b"], dtype=np.float64)
            obj.w = np.asarray(data["w"], dtype=np.float64)
            embeddings = np.asarray(data["embeddings"], dtype=np.float64)
            labels = np.asarray(data["labels"], dtype=np.int64)
            weights = np.asarray(data["weights"], dtype=np.float64)
            meta_list = json.loads(str(data["sample_meta_json"].item()))

            for idx, info in enumerate(meta_list):
                sid = str(info["sample_id"])
                obj._samples[sid] = StoredSample(
                    sample_id=sid,
                    embedding=embeddings[idx],
                    label=int(labels[idx]),
                    weight=float(weights[idx]),
                    metadata=dict(info.get("metadata", {})),
                )
        return obj
