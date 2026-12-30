"""Zero-bloat LoRA merging, CheckpointManifest for GDPR clean rebuilds, RegressionGate, and CapacityPlateauMonitor."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from imacheck_ml.config import BENCHMARK_SLICES, ContinualConfig, ModelTierName

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


class NumPyLoRALinear:
    """Pure-NumPy LoRA Linear layer demonstrating exact zero-bloat weight merging.

    Forward:
        y = x @ W^T + b + (alpha / r) * ((x @ A^T) @ B^T)

    After `merge_into_base()`:
        W_new = W + (alpha / r) * (B @ A)
        A, B cleared -> zero runtime overhead and mathematically identical outputs!
    """

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        rank: int = 8,
        alpha: float = 16.0,
        lora_A: np.ndarray | None = None,
        lora_B: np.ndarray | None = None,
        seed: int = 42,
    ) -> None:
        self.weight = np.asarray(weight, dtype=np.float64).copy()
        if self.weight.ndim != 2:
            raise ValueError("weight must be 2D of shape (out_features, in_features).")
        self.out_features, self.in_features = self.weight.shape
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64).copy()

        if rank <= 0:
            raise ValueError("LoRA rank must be > 0.")
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.merged = False

        rng = np.random.default_rng(seed)
        if lora_A is not None:
            self.lora_A = np.asarray(lora_A, dtype=np.float64).copy()
        else:
            self.lora_A = rng.normal(
                0.0, 1.0 / math.sqrt(self.in_features), size=(self.rank, self.in_features)
            )
        if lora_B is not None:
            self.lora_B = np.asarray(lora_B, dtype=np.float64).copy()
        else:
            self.lora_B = np.zeros((self.out_features, self.rank), dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        out = x_arr @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        if not self.merged:
            delta = (x_arr @ self.lora_A.T) @ self.lora_B.T
            out = out + self.scaling * delta
        return out

    def merge_into_base(self) -> np.ndarray:
        """Merge LoRA delta directly into `weight`: `W_new = W + (alpha/r) * B @ A`."""
        if not self.merged:
            self.weight = self.weight + self.scaling * (self.lora_B @ self.lora_A)
            self.lora_A = np.zeros_like(self.lora_A)
            self.lora_B = np.zeros_like(self.lora_B)
            self.merged = True
        return self.weight.copy()


if TORCH_AVAILABLE:

    class LoRALinear(nn.Module):
        """Lightweight PyTorch LoRA wrapper around `nn.Linear` with exact weight merging.

        When merged via `merge_into_base()`, computes:
            W_new = W + (alpha / r) * (B @ A)
        and returns a standard `nn.Linear` layer with ZERO runtime bloat or stacked adapters.
        """

        def __init__(
            self,
            base_linear: nn.Linear,
            rank: int = 8,
            alpha: float = 16.0,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if rank <= 0:
                raise ValueError("LoRA rank must be > 0.")
            self.base = base_linear
            self.in_features = base_linear.in_features
            self.out_features = base_linear.out_features
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
            self.merged = False

            # Freeze base weights so only low-rank adapters update during LoRA fine-tuning
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

            device = base_linear.weight.device
            dtype = base_linear.weight.dtype
            self.lora_A = nn.Parameter(
                torch.empty(self.rank, self.in_features, device=device, dtype=dtype)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(self.out_features, self.rank, device=device, dtype=dtype)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if not self.merged:
                lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
                out = out + self.scaling * lora_out
            return out

        @torch.no_grad()
        def merge_into_base(self) -> nn.Linear:
            """Fold `(alpha / r) * B @ A` into base weights and return plain `nn.Linear`."""
            if not self.merged:
                delta_w = (self.lora_B @ self.lora_A) * self.scaling
                self.base.weight.add_(delta_w.to(dtype=self.base.weight.dtype))
                self.lora_A.zero_()
                self.lora_B.zero_()
                self.merged = True
            self.base.weight.requires_grad_(True)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(True)
            return self.base

    def inject_lora_into_module(
        module: nn.Module,
        target_name_substrings: Sequence[str] = ("fc", "proj", "head", "qkv", "pwconv"),
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> list[str]:
        """Replace matching `nn.Linear` submodules with `LoRALinear` in-place."""
        replaced: list[str] = []
        for full_name, child in list(module.named_modules()):
            if not isinstance(child, nn.Linear):
                continue
            if target_name_substrings and not any(s in full_name for s in target_name_substrings):
                continue
            parts = full_name.split(".")
            parent = module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(
                parent,
                parts[-1],
                LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
            )
            replaced.append(full_name)
        return replaced

    @torch.no_grad()
    def merge_all_lora(module: nn.Module) -> list[str]:
        """Merge every `LoRALinear` submodule back into a plain `nn.Linear` (zero runtime bloat)."""
        merged_names: list[str] = []
        for full_name, child in list(module.named_modules()):
            if not isinstance(child, LoRALinear):
                continue
            parts = full_name.split(".")
            parent = module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], child.merge_into_base())
            merged_names.append(full_name)
        return merged_names

else:

    class LoRALinear(NumPyLoRALinear):  # type: ignore[no-redef]
        """Fallback alias to `NumPyLoRALinear` when PyTorch is not installed."""


@dataclass
class CheckpointManifest:
    """Lineage and consent manifest enabling provable GDPR / retroactive-denial clean rebuilds."""

    version: str
    base_checkpoint_id: str
    backbone_tier: ModelTierName = "standard"
    parent_version: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    included_submission_ids: list[str] = field(default_factory=list)
    revoked_submission_ids: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    total_training_samples: int = 0
    notes: str = ""

    def active_submission_ids(self) -> list[str]:
        """Return included submission IDs excluding any revoked IDs, preserving order."""
        revoked = set(self.revoked_submission_ids)
        seen: set[str] = set()
        active: list[str] = []
        for sid in self.included_submission_ids:
            if sid not in revoked and sid not in seen:
                seen.add(sid)
                active.append(sid)
        return active

    def requires_clean_rebuild(self, newly_revoked_ids: Iterable[str]) -> bool:
        """True if any newly revoked/denied submission was baked into this checkpoint's weights."""
        revoked_set = set(newly_revoked_ids)
        included_set = set(self.included_submission_ids)
        return bool(included_set.intersection(revoked_set))

    def plan_clean_rebuild(
        self,
        all_approved_ids: Sequence[str],
        all_revoked_ids: Sequence[str],
        new_version: str,
    ) -> "CheckpointManifest":
        """Create a provably clean rebuild manifest anchored to immutable `base_checkpoint_id`."""
        revoked_set = set(self.revoked_submission_ids) | set(all_revoked_ids)
        clean_included: list[str] = []
        seen: set[str] = set()
        for sid in all_approved_ids:
            if sid not in revoked_set and sid not in seen:
                seen.add(sid)
                clean_included.append(sid)

        return CheckpointManifest(
            version=new_version,
            base_checkpoint_id=self.base_checkpoint_id,
            backbone_tier=self.backbone_tier,
            parent_version=None,  # Clean rebuild starts directly from immutable base checkpoint
            included_submission_ids=clean_included,
            revoked_submission_ids=sorted(revoked_set),
            metrics={},
            total_training_samples=self.total_training_samples,
            notes=f"Clean rebuild from immutable base {self.base_checkpoint_id} excluding {len(revoked_set)} revoked IDs.",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointManifest":
        return cls(**data)

    @classmethod
    def from_json(cls, raw: str) -> "CheckpointManifest":
        return cls.from_dict(json.loads(raw))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CheckpointManifest":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class GateResult:
    """Decision from `RegressionGate.evaluate`."""

    passed: bool
    failed_slices: list[str]
    missing_slices: list[str]
    deltas: dict[str, float]
    reason: str


class RegressionGate:
    """Validates candidate models on fixed benchmark slices and blocks regressions."""

    def __init__(
        self,
        tolerances: dict[str, float] | None = None,
        min_floors: dict[str, float] | None = None,
        required_slices: Sequence[str] = BENCHMARK_SLICES,
    ) -> None:
        default_cfg = ContinualConfig()
        self.required_slices = tuple(required_slices)
        self.tolerances = dict(
            tolerances if tolerances is not None else default_cfg.regression_tolerances
        )
        self.min_floors = dict(
            min_floors if min_floors is not None else default_cfg.min_slice_floors
        )

    def evaluate(
        self,
        baseline_metrics: dict[str, float],
        candidate_metrics: dict[str, float],
    ) -> GateResult:
        """Return GateResult; refuses promotion if any required slice is missing or regresses."""
        missing_slices: list[str] = []
        failed_slices: list[str] = []
        deltas: dict[str, float] = {}
        reasons: list[str] = []

        for slice_name in self.required_slices:
            if slice_name not in candidate_metrics:
                missing_slices.append(slice_name)
                reasons.append(f"Missing candidate metric for required slice '{slice_name}'.")
                continue

            cand_val = float(candidate_metrics[slice_name])
            floor = self.min_floors.get(slice_name)
            if floor is not None and cand_val < floor:
                failed_slices.append(slice_name)
                reasons.append(
                    f"Slice '{slice_name}'={cand_val:.4f} fell below floor {floor:.4f}."
                )

            if slice_name in baseline_metrics:
                base_val = float(baseline_metrics[slice_name])
                delta = cand_val - base_val
                deltas[slice_name] = delta
                tol = self.tolerances.get(slice_name, 0.01)
                if delta < -tol:
                    if slice_name not in failed_slices:
                        failed_slices.append(slice_name)
                    reasons.append(
                        f"Slice '{slice_name}' regressed by {delta:+.4f} "
                        f"(exceeds max drop -{tol:.4f}; baseline={base_val:.4f}, candidate={cand_val:.4f})."
                    )

        passed = not missing_slices and not failed_slices
        summary = (
            "All benchmark slices passed regression gate."
            if passed
            else " | ".join(reasons)
        )
        return GateResult(
            passed=passed,
            failed_slices=failed_slices,
            missing_slices=missing_slices,
            deltas=deltas,
            reason=summary,
        )


@dataclass(frozen=True)
class CapacityRunPoint:
    """Single historical run observation for capacity plateau monitoring."""

    version: str
    num_samples: int
    mean_accuracy: float


@dataclass(frozen=True)
class PlateauRecommendation:
    """Recommendation emitted by `CapacityPlateauMonitor`."""

    saturated: bool
    current_tier: ModelTierName
    recommended_tier: ModelTierName
    should_upgrade_and_redistill: bool
    data_growth_ratio: float
    accuracy_gain: float
    reason: str


class CapacityPlateauMonitor:
    """Monitors accuracy vs. dataset size across continual runs to detect backbone saturation."""

    _TIER_PROGRESSION: dict[ModelTierName, ModelTierName] = {
        "lite": "standard",
        "standard": "teacher",
        "teacher": "teacher",
    }

    def __init__(
        self,
        min_gain: float = 0.004,
        min_data_growth_ratio: float = 1.5,
        window: int = 3,
        accuracy_ceiling: float = 0.985,
    ) -> None:
        self.min_gain = float(min_gain)
        self.min_data_growth_ratio = float(min_data_growth_ratio)
        self.window = max(2, int(window))
        self.accuracy_ceiling = float(accuracy_ceiling)

    def evaluate(
        self,
        history: Sequence[CapacityRunPoint],
        current_tier: ModelTierName,
    ) -> PlateauRecommendation:
        if len(history) < self.window:
            return PlateauRecommendation(
                saturated=False,
                current_tier=current_tier,
                recommended_tier=current_tier,
                should_upgrade_and_redistill=False,
                data_growth_ratio=1.0,
                accuracy_gain=0.0,
                reason=f"Insufficient run history ({len(history)} < {self.window}); continue current tier.",
            )

        recent = list(history[-self.window :])
        first = recent[0]
        last = recent[-1]
        data_growth = last.num_samples / float(max(1, first.num_samples))
        acc_gain = last.mean_accuracy - first.mean_accuracy

        if last.mean_accuracy >= self.accuracy_ceiling:
            return PlateauRecommendation(
                saturated=False,
                current_tier=current_tier,
                recommended_tier=current_tier,
                should_upgrade_and_redistill=False,
                data_growth_ratio=data_growth,
                accuracy_gain=acc_gain,
                reason=(
                    f"Accuracy ({last.mean_accuracy:.4f}) is at or above ceiling "
                    f"({self.accuracy_ceiling:.4f}); no backbone upgrade needed."
                ),
            )

        saturated = data_growth >= self.min_data_growth_ratio and acc_gain < self.min_gain
        if saturated:
            next_tier = self._TIER_PROGRESSION[current_tier]
            action = (
                f"Upgrade backbone from '{current_tier}' to '{next_tier}' and re-distill."
                if next_tier != current_tier
                else "Upgrade cloud teacher backbone family (e.g. ConvNeXt-Base -> SwinV2-Large/EVA-02) and re-distill."
            )
            return PlateauRecommendation(
                saturated=True,
                current_tier=current_tier,
                recommended_tier=next_tier,
                should_upgrade_and_redistill=True,
                data_growth_ratio=data_growth,
                accuracy_gain=acc_gain,
                reason=(
                    f"Capacity plateau detected: data grew {data_growth:.2f}x "
                    f"({first.num_samples} -> {last.num_samples}) with only {acc_gain:+.4f} accuracy gain. {action}"
                ),
            )

        return PlateauRecommendation(
            saturated=False,
            current_tier=current_tier,
            recommended_tier=current_tier,
            should_upgrade_and_redistill=False,
            data_growth_ratio=data_growth,
            accuracy_gain=acc_gain,
            reason=(
                f"Backbone '{current_tier}' still scaling well: data grew {data_growth:.2f}x "
                f"with {acc_gain:+.4f} accuracy gain."
            ),
        )
