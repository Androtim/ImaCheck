"""Model architectures, distillation losses, and Stage-1 UI gatekeeper."""

from imacheck_ml.models.gatekeeper import (
    GatekeeperClassifier,
    GatekeeperDecision,
    GatekeeperFeatures,
    UIHeuristicGatekeeper,
)
from imacheck_ml.models.multihead import (
    TIMM_AVAILABLE,
    TORCH_AVAILABLE,
    DecodedMultiHeadPrediction,
    DistillationLoss,
    ImaCheckMultiHeadNet,
    MultiHeadOutput,
    calibrated_sigmoid,
    decode_prediction,
    softmax_np,
)

__all__ = [
    "TIMM_AVAILABLE",
    "TORCH_AVAILABLE",
    "DecodedMultiHeadPrediction",
    "DistillationLoss",
    "ImaCheckMultiHeadNet",
    "MultiHeadOutput",
    "calibrated_sigmoid",
    "decode_prediction",
    "softmax_np",
    "GatekeeperClassifier",
    "GatekeeperDecision",
    "GatekeeperFeatures",
    "UIHeuristicGatekeeper",
]
