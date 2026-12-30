"""Typed configuration dataclasses and model tier specifications for ImaCheck ML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

MediaTypeName = Literal[
    "photo",
    "screenshot_ui",
    "meme_text",
    "art_3d_game",
    "photo_of_screen",
]

MEDIA_TYPES: tuple[MediaTypeName, ...] = (
    "photo",
    "screenshot_ui",
    "meme_text",
    "art_3d_game",
    "photo_of_screen",
)

MEDIA_TYPE_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(MEDIA_TYPES)}

BENCHMARK_SLICES: tuple[str, ...] = (
    "openfake_val",
    "reddit_wild",
    "ui_screenshots",
    "camera_rephoto",
    "art_3d_game",
)

ModelTierName = Literal["lite", "standard", "teacher"]


@dataclass(frozen=True)
class ModelTierSpec:
    """Architecture, sizing, and deployment specification for a model tier."""

    tier: ModelTierName
    backbone_name: str
    alt_backbones: tuple[str, ...]
    input_size: int
    embedding_dim: int
    approx_params_millions: float
    target_int8_mb_min: float
    target_int8_mb_max: float
    recommended_runtime: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_TIER_SPECS: dict[ModelTierName, ModelTierSpec] = {
    "lite": ModelTierSpec(
        tier="lite",
        backbone_name="mobilenetv4_conv_small.e2400_r224_in1k",
        alt_backbones=(
            "mobilenetv4_conv_small",
            "mobilenetv3_large_100",
        ),
        input_size=224,
        embedding_dim=256,
        approx_params_millions=3.8,
        target_int8_mb_min=10.0,
        target_int8_mb_max=15.0,
        recommended_runtime="android_cpu_nnapi",
        description="Ultra-fast on-device MobileNetV4-S student (~10-15 MB INT8 ONNX).",
    ),
    "standard": ModelTierSpec(
        tier="standard",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        alt_backbones=(
            "convnext_tiny",
            "convnext_small",
        ),
        input_size=288,
        embedding_dim=384,
        approx_params_millions=28.6,
        target_int8_mb_min=25.0,
        target_int8_mb_max=45.0,
        recommended_runtime="android_flagship_gpu_or_server",
        description="High-accuracy ConvNeXt-Tiny student (~25-45 MB INT8 ONNX).",
    ),
    "teacher": ModelTierSpec(
        tier="teacher",
        backbone_name="convnext_base.fb_in22k_ft_in1k_384",
        alt_backbones=(
            "swinv2_base_window12to24_192to384.ms_in22k_ft_in1k",
            "convnext_base",
            "swinv2_base_window12_192",
        ),
        input_size=384,
        embedding_dim=512,
        approx_params_millions=88.6,
        target_int8_mb_min=90.0,
        target_int8_mb_max=120.0,
        recommended_runtime="colab_gpu_teacher",
        description="Cloud teacher backbone (ConvNeXt-Base / SwinV2-Base, ~88M params).",
    ),
}


def get_tier_spec(tier: ModelTierName) -> ModelTierSpec:
    """Return the ModelTierSpec for a given tier name."""
    if tier not in MODEL_TIER_SPECS:
        valid = ", ".join(MODEL_TIER_SPECS.keys())
        raise ValueError(f"Unknown model tier '{tier}'. Expected one of: {valid}")
    return MODEL_TIER_SPECS[tier]


@dataclass
class AugmentationConfig:
    """Configuration for realistic social, born-digital, and re-photography augmentations."""

    social_compression_prob: float = 0.65
    social_min_passes: int = 1
    social_max_passes: int = 3
    jpeg_quality_range: tuple[int, int] = (38, 88)
    webp_quality_range: tuple[int, int] = (40, 88)
    downscale_ratio_range: tuple[float, float] = (0.55, 0.95)

    meme_overlay_prob: float = 0.15
    screenshot_frame_prob: float = 0.15
    camera_rephoto_prob: float = 0.20

    moire_strength_range: tuple[float, float] = (0.04, 0.18)
    subpixel_strength_range: tuple[float, float] = (0.03, 0.12)
    glare_strength_range: tuple[float, float] = (0.05, 0.25)
    perspective_jitter: float = 0.06
    defocus_blur_range: tuple[float, float] = (0.3, 1.5)
    white_balance_shift: float = 0.12
    sensor_noise_std: float = 0.015

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AugmentationConfig":
        normalized = dict(data)
        for key in (
            "jpeg_quality_range",
            "webp_quality_range",
            "downscale_ratio_range",
            "moire_strength_range",
            "subpixel_strength_range",
            "glare_strength_range",
            "defocus_blur_range",
        ):
            if key in normalized and isinstance(normalized[key], list):
                normalized[key] = tuple(normalized[key])
        return cls(**normalized)


@dataclass
class TrainingConfig:
    """Training, distillation, and Google Colab/Drive checkpointing configuration."""

    tier: ModelTierName = "teacher"
    backbone_override: str | None = None
    pretrained: bool = True
    num_generator_classes: int = 12
    batch_size: int = 32
    grad_accum_steps: int = 2
    epochs: int = 5
    steps_per_epoch: int = 2000
    learning_rate: float = 2e-4
    backbone_lr_multiplier: float = 0.25
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    label_smoothing: float = 0.05

    ai_loss_weight: float = 1.0
    media_type_loss_weight: float = 0.35
    generator_loss_weight: float = 0.20

    distill_alpha: float = 0.5
    distill_temperature: float = 3.0
    distill_embedding_weight: float = 0.25

    num_workers: int = 4
    seed: int = 42
    drive_root: str = "/content/drive/MyDrive/ImaCheck"
    checkpoint_dir: str = "/content/drive/MyDrive/ImaCheck/checkpoints"
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    @property
    def tier_spec(self) -> ModelTierSpec:
        return get_tier_spec(self.tier)

    @property
    def resolved_backbone(self) -> str:
        return self.backbone_override or self.tier_spec.backbone_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingConfig":
        payload = dict(data)
        if "augmentation" in payload and isinstance(payload["augmentation"], dict):
            payload["augmentation"] = AugmentationConfig.from_dict(payload["augmentation"])
        return cls(**payload)


@dataclass
class ContinualConfig:
    """Configuration for Analytic RLS/k-NN online adaptation, LoRA replay, and gating."""

    # Analytic online head (on-device + exact unlearning)
    embedding_dim: int = 256
    rls_ridge_lambda: float = 1.0
    rls_bias_lambda: float = 1e-2
    rls_score_scale: float = 2.5
    knn_k: int = 7
    knn_temperature: float = 0.15
    base_blend_weight: float = 0.50
    rls_blend_weight: float = 0.30
    knn_blend_weight: float = 0.20
    warmup_samples_for_full_blend: int = 16
    max_memory_samples: int = 2048

    # Cloud LoRA continual update + experience replay
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    replay_ratio: float = 0.65

    # Regression gate & capacity saturation monitoring
    regression_tolerances: dict[str, float] = field(
        default_factory=lambda: {
            "openfake_val": 0.010,
            "reddit_wild": 0.015,
            "ui_screenshots": 0.005,
            "camera_rephoto": 0.015,
            "art_3d_game": 0.015,
        }
    )
    min_slice_floors: dict[str, float] = field(
        default_factory=lambda: {
            "openfake_val": 0.85,
            "reddit_wild": 0.80,
            "ui_screenshots": 0.90,
            "camera_rephoto": 0.75,
            "art_3d_game": 0.75,
        }
    )
    plateau_min_gain: float = 0.004
    plateau_min_data_growth_ratio: float = 1.5
    plateau_window: int = 3
    accuracy_ceiling: float = 0.985

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContinualConfig":
        return cls(**data)
