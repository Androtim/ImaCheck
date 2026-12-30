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

from imacheck_ml.models.video_aggregator import (
    LIKELY_AI_THRESHOLD,
    UNCERTAIN_LOWER_THRESHOLD,
    VIDEO_SUSPICIOUS_FRAME_THRESHOLD,
    SuspiciousSegment,
    VideoAggregationConfig,
    VideoAggregationResult,
    VideoFrameSample,
    VideoTemporalAggregator,
    aggregate_video_frames,
    compute_top_quartile_mean,
    compute_trimmed_mean,
    extract_suspicious_segments,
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
    "LIKELY_AI_THRESHOLD",
    "UNCERTAIN_LOWER_THRESHOLD",
    "VIDEO_SUSPICIOUS_FRAME_THRESHOLD",
    "SuspiciousSegment",
    "VideoAggregationConfig",
    "VideoAggregationResult",
    "VideoFrameSample",
    "VideoTemporalAggregator",
    "aggregate_video_frames",
    "compute_top_quartile_mean",
    "compute_trimmed_mean",
    "extract_suspicious_segments",
]
