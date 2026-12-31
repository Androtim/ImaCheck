"""Continual learning, exact mathematical unlearning, LoRA weight merging, and regression gating."""

from imacheck_ml.continual.analytic_head import (
    AnalyticContinualClassifier,
    ContinualPrediction,
    StoredSample,
)
from imacheck_ml.continual.capacity_planner import (
    ArchitectureSpec,
    CapacityPlanner,
    adaptive_lora_rank,
)
from imacheck_ml.continual.lora_replay import (
    CapacityPlateauMonitor,
    CapacityRunPoint,
    CheckpointManifest,
    GateResult,
    LoRALinear,
    NumPyLoRALinear,
    PlateauRecommendation,
    RegressionGate,
)

__all__ = [
    "AnalyticContinualClassifier",
    "ContinualPrediction",
    "StoredSample",
    "ArchitectureSpec",
    "CapacityPlanner",
    "adaptive_lora_rank",
    "NumPyLoRALinear",
    "LoRALinear",
    "CheckpointManifest",
    "GateResult",
    "RegressionGate",
    "CapacityRunPoint",
    "PlateauRecommendation",
    "CapacityPlateauMonitor",
]
