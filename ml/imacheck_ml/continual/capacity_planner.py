"""Automatic Pre-Train Capacity & Architecture Planner for Stage 2/3 L4 Consolidation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from imacheck_ml.continual.lora_replay import (
    CapacityPlateauMonitor,
    CapacityRunPoint,
)

TeacherBackboneName = Literal["swinv2-base", "swinv2-large"]
PlannerActionName = Literal["lora_merge", "expand_head_and_lora", "upgrade_backbone"]

TEACHER_BACKBONE_PARAMS_M: dict[TeacherBackboneName, float] = {
    "swinv2-base": 87.2,
    "swinv2-large": 197.0,
}

MAX_EXTRA_RESIDUAL_BLOCKS = 2


@dataclass(frozen=True)
class ArchitectureSpec:
    """Declarative architecture & capacity plan executed prior to L4 consolidation training."""

    teacher_backbone: TeacherBackboneName = "swinv2-base"
    teacher_params_m: float = 87.2
    head_hidden_dim: int = 512
    extra_residual_blocks: int = 0
    lora_rank: int = 8
    action: PlannerActionName = "lora_merge"
    reason: str = "Baseline v2.0.0 SwinV2-Base architecture."

    def __post_init__(self) -> None:
        if self.teacher_backbone not in TEACHER_BACKBONE_PARAMS_M:
            raise ValueError(
                f"Unsupported teacher_backbone '{self.teacher_backbone}'. "
                f"Expected one of {tuple(TEACHER_BACKBONE_PARAMS_M.keys())}."
            )
        if self.head_hidden_dim not in (512, 768):
            raise ValueError(
                f"Unsupported head_hidden_dim={self.head_hidden_dim}. Expected 512 or 768."
            )
        if not (0 <= self.extra_residual_blocks <= MAX_EXTRA_RESIDUAL_BLOCKS):
            raise ValueError(
                f"extra_residual_blocks must be in [0, {MAX_EXTRA_RESIDUAL_BLOCKS}], "
                f"got {self.extra_residual_blocks}."
            )
        if self.lora_rank not in (8, 16, 32):
            raise ValueError(f"lora_rank must be one of (8, 16, 32), got {self.lora_rank}.")
        if self.action not in ("lora_merge", "expand_head_and_lora", "upgrade_backbone"):
            raise ValueError(f"Unsupported action '{self.action}'.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArchitectureSpec":
        backbone: TeacherBackboneName = data.get("teacher_backbone", "swinv2-base")
        default_params = TEACHER_BACKBONE_PARAMS_M.get(backbone, 87.2)
        return cls(
            teacher_backbone=backbone,
            teacher_params_m=float(data.get("teacher_params_m", default_params)),
            head_hidden_dim=int(data.get("head_hidden_dim", 512)),
            extra_residual_blocks=int(data.get("extra_residual_blocks", 0)),
            lora_rank=int(data.get("lora_rank", 8)),
            action=data.get("action", "lora_merge"),
            reason=str(data.get("reason", "")),
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json() + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ArchitectureSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def adaptive_lora_rank(new_samples_count: int) -> int:
    """Pick LoRA rank from consolidation batch size (`<250 -> 8`, `250..749 -> 16`, `>=750 -> 32`)."""
    count = max(0, int(new_samples_count))
    if count >= 750:
        return 32
    if count >= 250:
        return 16
    return 8


def _coerce_run_points(
    history: Sequence[CapacityRunPoint | Mapping[str, Any]],
) -> list[CapacityRunPoint]:
    points: list[CapacityRunPoint] = []
    for item in history:
        if isinstance(item, CapacityRunPoint):
            points.append(item)
        else:
            version = str(item.get("version", "unknown"))
            num_samples = int(item.get("num_samples", item.get("total_training_samples", 0)))
            mean_acc = float(
                item.get(
                    "mean_accuracy",
                    item.get("pooled_accuracy", item.get("accuracy", 0.0)),
                )
            )
            points.append(
                CapacityRunPoint(
                    version=version,
                    num_samples=num_samples,
                    mean_accuracy=mean_acc,
                )
            )
    return points


class CapacityPlanner:
    """Pre-train automatic architecture & capacity planner backed by `CapacityPlateauMonitor`.

    Decision Policy:
      - Case A (`upgrade_backbone`): Global capacity saturation detected by
        `CapacityPlateauMonitor` (`data_growth >= 1.5x`, `acc_gain < 0.004`, below `0.985` ceiling)
        -> escalate teacher backbone to `"swinv2-large"` (`197.0M`), widen `head_hidden_dim=768`,
        `extra_residual_blocks=min(current + 1, 2)`, `lora_rank=16`.
      - Case B (`expand_head_and_lora`): Not globally saturated, BUT hard-slice gap `> 0.04`
        (e.g., Reddit/UI lags Core by >4%) OR `new_samples_count >= 500` while
        `current.extra_residual_blocks < 2` -> widen `head_hidden_dim=768`, increment
        `extra_residual_blocks += 1` (identity-preserving zero-init block), `lora_rank=16`
        (or `32` if `new_samples_count >= 750`).
      - Case C (`lora_merge`): Normal consolidation batch -> keep current backbone & head,
        select adaptive `lora_rank` (`8` for `<250`, `16` for `250..749`, `32` for `>=750`),
        and merge `W_new = W + (alpha/r) * B @ A` with zero runtime bloat.
    """

    def __init__(
        self,
        plateau_monitor: CapacityPlateauMonitor | None = None,
        slice_gap_threshold: float = 0.04,
        head_expand_min_samples: int = 500,
        high_rank_min_samples: int = 750,
    ) -> None:
        self.plateau_monitor = plateau_monitor or CapacityPlateauMonitor(
            min_gain=0.004,
            min_data_growth_ratio=1.5,
            window=3,
            accuracy_ceiling=0.985,
        )
        self.slice_gap_threshold = float(slice_gap_threshold)
        self.head_expand_min_samples = int(head_expand_min_samples)
        self.high_rank_min_samples = int(high_rank_min_samples)

    def decide(
        self,
        history: Sequence[CapacityRunPoint | Mapping[str, Any]],
        new_samples_count: int,
        slice_gap: float = 0.0,
        current_spec: ArchitectureSpec | None = None,
    ) -> ArchitectureSpec:
        """Compute the pre-train `ArchitectureSpec` action for the upcoming consolidation run."""
        current = current_spec or ArchitectureSpec()
        count = max(0, int(new_samples_count))
        gap = float(slice_gap)

        run_points = _coerce_run_points(history)
        plateau = self.plateau_monitor.evaluate(run_points, current_tier="teacher")

        # Case A: Global capacity saturation -> escalate backbone to SwinV2-Large (197M)
        if plateau.saturated:
            next_blocks = min(current.extra_residual_blocks + 1, MAX_EXTRA_RESIDUAL_BLOCKS)
            return ArchitectureSpec(
                teacher_backbone="swinv2-large",
                teacher_params_m=TEACHER_BACKBONE_PARAMS_M["swinv2-large"],
                head_hidden_dim=768,
                extra_residual_blocks=next_blocks,
                lora_rank=16,
                action="upgrade_backbone",
                reason=(
                    f"Global capacity plateau detected (data_growth={plateau.data_growth_ratio:.2f}x, "
                    f"acc_gain={plateau.accuracy_gain:+.4f} < {self.plateau_monitor.min_gain:.4f}): "
                    f"upgrading teacher backbone {current.teacher_backbone} -> swinv2-large (197.0M), "
                    f"head_hidden_dim=768, extra_residual_blocks={next_blocks}, lora_rank=16."
                ),
            )

        # Case B: Hard-slice lag or large feedback wave while residual head still has room to grow
        if current.extra_residual_blocks < MAX_EXTRA_RESIDUAL_BLOCKS and (
            gap > self.slice_gap_threshold or count >= self.head_expand_min_samples
        ):
            next_blocks = min(current.extra_residual_blocks + 1, MAX_EXTRA_RESIDUAL_BLOCKS)
            rank = 32 if count >= self.high_rank_min_samples else 16
            triggers: list[str] = []
            if gap > self.slice_gap_threshold:
                triggers.append(f"hard-slice gap {gap:.4f} > {self.slice_gap_threshold:.4f}")
            if count >= self.head_expand_min_samples:
                triggers.append(f"new_samples_count={count} >= {self.head_expand_min_samples}")
            trigger_desc = " and ".join(triggers)
            return ArchitectureSpec(
                teacher_backbone=current.teacher_backbone,
                teacher_params_m=current.teacher_params_m,
                head_hidden_dim=768,
                extra_residual_blocks=next_blocks,
                lora_rank=rank,
                action="expand_head_and_lora",
                reason=(
                    f"Targeted head expansion triggered by {trigger_desc}: widening head_hidden_dim -> 768, "
                    f"appending identity-preserving ResidualRefinementBlock ({current.extra_residual_blocks} -> {next_blocks}), "
                    f"and training LoRA adapters (rank={rank}) before exact weight merge."
                ),
            )

        # Case C: Standard consolidation batch -> zero-bloat LoRA fine-tune & exact merge
        rank = adaptive_lora_rank(count)
        return ArchitectureSpec(
            teacher_backbone=current.teacher_backbone,
            teacher_params_m=current.teacher_params_m,
            head_hidden_dim=current.head_hidden_dim,
            extra_residual_blocks=current.extra_residual_blocks,
            lora_rank=rank,
            action="lora_merge",
            reason=(
                f"Backbone {current.teacher_backbone} scaling cleanly (slice_gap={gap:.4f}, "
                f"new_samples={count}): running zero-bloat LoRA (rank={rank}) with experience replay "
                f"and exact weight merge W_new = W + (alpha/r) * B @ A."
            ),
        )
