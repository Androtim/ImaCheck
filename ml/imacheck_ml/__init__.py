"""ImaCheck ML package: training, continual learning, exact unlearning, and ONNX export."""

from imacheck_ml.config import (
    BENCHMARK_SLICES,
    MEDIA_TYPE_TO_INDEX,
    MEDIA_TYPES,
    MODEL_TIER_SPECS,
    AugmentationConfig,
    ContinualConfig,
    ModelTierSpec,
    TrainingConfig,
    get_tier_spec,
)

__all__ = [
    "BENCHMARK_SLICES",
    "MEDIA_TYPES",
    "MEDIA_TYPE_TO_INDEX",
    "MODEL_TIER_SPECS",
    "AugmentationConfig",
    "ContinualConfig",
    "ModelTierSpec",
    "TrainingConfig",
    "get_tier_spec",
]
__version__ = "0.1.0"
