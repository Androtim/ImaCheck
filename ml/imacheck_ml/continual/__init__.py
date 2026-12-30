"""Continual learning, exact mathematical unlearning, LoRA weight merging, and regression gating."""

from imacheck_ml.continual.analytic_head import (
    AnalyticContinualClassifier,
    ContinualPrediction,
    StoredSample,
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
    "NumPyLoRALinear",
    "LoRALinear",
    "CheckpointManifest",
    "GateResult",
    "RegressionGate",
    "CapacityRunPoint",
    "PlateauRecommendation",
    "CapacityPlateauMonitor",
]
