"""Multi-head AI detection network (`ImaCheckMultiHeadNet`) and knowledge distillation loss."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from imacheck_ml.config import MEDIA_TYPES, ModelTierName, get_tier_spec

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

try:
    import timm  # type: ignore[import-not-found]

    TIMM_AVAILABLE = True
except ImportError:
    timm = None
    TIMM_AVAILABLE = False


class MultiHeadOutput(NamedTuple):
    """Structured forward output of `ImaCheckMultiHeadNet`."""

    ai_logit: Any  # Tensor shape (B,) - temperature-calibrated logit
    raw_ai_logit: Any  # Tensor shape (B,) - unscaled logit
    ai_prob: Any  # Tensor shape (B,) - sigmoid(ai_logit)
    media_type_logits: Any  # Tensor shape (B, 5)
    media_type_probs: Any  # Tensor shape (B, 5)
    embedding: Any  # Tensor shape (B, embedding_dim), L2-normalized
    generator_logits: Any | None  # Optional Tensor shape (B, num_generators)


@dataclass
class DecodedMultiHeadPrediction:
    """Human-readable decoded output from model logits/probabilities."""

    ai_prob: float
    ai_logit: float
    media_type: str
    media_type_probs: dict[str, float]
    embedding: np.ndarray


def calibrated_sigmoid(logit: float | np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled sigmoid in NumPy."""
    temp = max(1e-3, float(temperature))
    scaled = np.asarray(logit, dtype=np.float64) / temp
    return np.where(
        scaled >= 0.0,
        1.0 / (1.0 + np.exp(-scaled)),
        np.exp(scaled) / (1.0 + np.exp(scaled)),
    )


def softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable NumPy softmax."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def decode_prediction(
    ai_logit: float,
    media_type_logits: np.ndarray,
    embedding: np.ndarray,
    temperature: float = 1.0,
) -> DecodedMultiHeadPrediction:
    """Decode raw model outputs into calibrated probabilities and named media type."""
    ai_prob = float(calibrated_sigmoid(ai_logit, temperature=temperature))
    mt_probs_arr = softmax_np(media_type_logits)
    mt_probs = {name: float(mt_probs_arr[i]) for i, name in enumerate(MEDIA_TYPES)}
    top_idx = int(np.argmax(mt_probs_arr))
    emb = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(emb))
    if norm > 1e-12:
        emb = emb / norm
    return DecodedMultiHeadPrediction(
        ai_prob=ai_prob,
        ai_logit=float(ai_logit),
        media_type=MEDIA_TYPES[top_idx],
        media_type_probs=mt_probs,
        embedding=emb,
    )


if TORCH_AVAILABLE:

    class _DepthwiseSeparableBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(
                    in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
                ),
                nn.BatchNorm2d(in_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class LightweightFallbackBackbone(nn.Module):
        """Compact depthwise-separable ConvNet fallback when `timm` is unavailable."""

        def __init__(self, out_features: int = 256) -> None:
            super().__init__()
            self.num_features = out_features
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                _DepthwiseSeparableBlock(32, 64, stride=2),
                _DepthwiseSeparableBlock(64, 128, stride=2),
                _DepthwiseSeparableBlock(128, out_features, stride=2),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.features(x)

    class ResidualRefinementBlock(nn.Module):
        """Identity-preserving residual MLP block for zero-disruption capacity expansion.

        Architecture:
            LayerNorm(dim) -> Linear(dim, dim) -> GELU -> Linear(dim, dim)

        The final Linear layer's weight and bias are strictly zero-initialized so at
        initialization `block(x) == x + 0 == x`, allowing continual capacity expansion
        without perturbing pretrained representations while still receiving non-zero
        gradients on the first backward pass.
        """

        def __init__(self, dim: int) -> None:
            super().__init__()
            if dim <= 0:
                raise ValueError(f"ResidualRefinementBlock dim must be > 0, got {dim}.")
            self.dim = int(dim)
            self.norm = nn.LayerNorm(self.dim)
            self.fc1 = nn.Linear(self.dim, self.dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(self.dim, self.dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(self.act(self.fc1(self.norm(x))))

    class ImaCheckMultiHeadNet(nn.Module):
        """Multi-head AI detector wrapping `timm` backbones or a lightweight fallback.

        Heads:
          - `ai_logit`: Binary Real vs. AI logit with learnable inference temperature.
          - `media_type_logits`: 5-class Media-Type head
            (`photo`, `screenshot_ui`, `meme_text`, `art_3d_game`, `photo_of_screen`).
          - `generator_logits`: Optional OpenFake generator-family classifier head.
          - `embedding`: L2-normalized penultimate feature vector (`embedding_dim`) for
            the on-device Analytic RLS + Cosine k-NN continual head.
        """

        def __init__(
            self,
            tier: ModelTierName = "standard",
            backbone_name: str | None = None,
            pretrained: bool = True,
            embedding_dim: int | None = None,
            num_media_types: int = len(MEDIA_TYPES),
            num_generators: int | None = 12,
            dropout: float = 0.2,
            use_fallback_backbone: bool = False,
            head_hidden_dim: int | None = None,
            extra_residual_blocks: int = 0,
        ) -> None:
            super().__init__()
            spec = get_tier_spec(tier)
            self.tier = tier
            self.backbone_name = backbone_name or spec.backbone_name
            self.embedding_dim = embedding_dim or spec.embedding_dim
            self.num_media_types = num_media_types
            self.num_generators = num_generators
            self.head_hidden_dim = head_hidden_dim
            self.extra_residual_blocks = max(0, int(extra_residual_blocks))

            if not use_fallback_backbone and TIMM_AVAILABLE:
                self.backbone = timm.create_model(
                    self.backbone_name,
                    pretrained=pretrained,
                    num_classes=0,
                    global_pool="avg",
                )
                backbone_dim = int(getattr(self.backbone, "num_features", self.embedding_dim))
                self.using_fallback = False
            else:
                backbone_dim = max(128, self.embedding_dim)
                self.backbone = LightweightFallbackBackbone(out_features=backbone_dim)
                self.using_fallback = True

            if head_hidden_dim is not None:
                self.embedding_proj = nn.Sequential(
                    nn.LayerNorm(backbone_dim),
                    nn.Dropout(p=dropout),
                    nn.Linear(backbone_dim, head_hidden_dim),
                    nn.GELU(),
                    nn.LayerNorm(head_hidden_dim),
                    nn.Linear(head_hidden_dim, self.embedding_dim),
                    nn.GELU(),
                    nn.LayerNorm(self.embedding_dim),
                )
            else:
                self.embedding_proj = nn.Sequential(
                    nn.LayerNorm(backbone_dim),
                    nn.Dropout(p=dropout),
                    nn.Linear(backbone_dim, self.embedding_dim),
                    nn.GELU(),
                    nn.LayerNorm(self.embedding_dim),
                )

            self.residual_blocks = nn.ModuleList(
                [ResidualRefinementBlock(self.embedding_dim) for _ in range(self.extra_residual_blocks)]
            )

            # Primary binary AI head + learnable log-temperature (initialized to T=1.0)
            self.ai_head = nn.Linear(self.embedding_dim, 1)
            self.log_temperature = nn.Parameter(torch.zeros(1))

            # Auxiliary 5-class Media-Type head
            self.media_type_head = nn.Linear(self.embedding_dim, num_media_types)

            # Optional generator-family head
            self.generator_head: nn.Linear | None = (
                nn.Linear(self.embedding_dim, num_generators)
                if num_generators is not None and num_generators > 0
                else None
            )

        @property
        def temperature(self) -> torch.Tensor:
            """Clamped positive inference temperature scalar."""
            return torch.exp(self.log_temperature).clamp(min=0.05, max=10.0)

        def _project_and_refine(self, x: torch.Tensor) -> torch.Tensor:
            feats = self.backbone(x)
            proj = self.embedding_proj(feats)
            for block in self.residual_blocks:
                proj = block(proj)
            return proj

        def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
            """Extract L2-normalized penultimate embedding of shape `(B, embedding_dim)`."""
            proj = self._project_and_refine(x)
            return F.normalize(proj, p=2, dim=-1, eps=1e-8)

        def forward(self, x: torch.Tensor) -> MultiHeadOutput:
            proj = self._project_and_refine(x)
            embedding = F.normalize(proj, p=2, dim=-1, eps=1e-8)

            raw_ai_logit = self.ai_head(proj).squeeze(-1)
            ai_logit = raw_ai_logit / self.temperature
            ai_prob = torch.sigmoid(ai_logit)

            media_type_logits = self.media_type_head(proj)
            media_type_probs = F.softmax(media_type_logits, dim=-1)

            generator_logits = (
                self.generator_head(proj) if self.generator_head is not None else None
            )

            return MultiHeadOutput(
                ai_logit=ai_logit,
                raw_ai_logit=raw_ai_logit,
                ai_prob=ai_prob,
                media_type_logits=media_type_logits,
                media_type_probs=media_type_probs,
                embedding=embedding,
                generator_logits=generator_logits,
            )

    class MultiHeadDetector(nn.Module):
        """Production 3-head ONNX detector with adaptive residual head capacity expansion.

        Strict ONNX Contract:
          Input:  `input`             -> float32 `[B, 3, H, W]`
          Output: `ai_logit`          -> float32 `[B, 1]`  (temperature-calibrated AI logit)
                  `media_type_logits` -> float32 `[B, 5]`  (5-class Media-Type logits)
                  `embedding`         -> float32 `[B, 64]` (L2-normalized unit embedding)

        Supports widening `head_hidden_dim` (default 512, expandable to 768) and stacking
        identity-preserving `ResidualRefinementBlock`s (`extra_residual_blocks`: 0, 1, 2)
        while preserving the exact 3-head ONNX interface.
        """

        def __init__(
            self,
            tier: ModelTierName = "standard",
            backbone_name: str | None = None,
            pretrained: bool = False,
            embedding_dim: int = 64,
            num_media_types: int = len(MEDIA_TYPES),
            head_hidden_dim: int = 512,
            extra_residual_blocks: int = 0,
            dropout: float = 0.2,
            use_fallback_backbone: bool = False,
        ) -> None:
            super().__init__()
            if head_hidden_dim <= 0:
                raise ValueError(f"head_hidden_dim must be > 0, got {head_hidden_dim}.")
            if extra_residual_blocks < 0:
                raise ValueError(f"extra_residual_blocks must be >= 0, got {extra_residual_blocks}.")

            spec = get_tier_spec(tier)
            self.tier = tier
            self.backbone_name = backbone_name or spec.backbone_name
            self.embedding_dim = int(embedding_dim)
            self.num_media_types = int(num_media_types)
            self.head_hidden_dim = int(head_hidden_dim)
            self.extra_residual_blocks = int(extra_residual_blocks)

            if not use_fallback_backbone and TIMM_AVAILABLE:
                self.backbone = timm.create_model(
                    self.backbone_name,
                    pretrained=pretrained,
                    num_classes=0,
                    global_pool="avg",
                )
                backbone_dim = int(getattr(self.backbone, "num_features", self.head_hidden_dim))
                self.using_fallback = False
            else:
                backbone_dim = max(128, min(512, self.head_hidden_dim))
                self.backbone = LightweightFallbackBackbone(out_features=backbone_dim)
                self.using_fallback = True

            self.backbone_dim = backbone_dim
            self.fusion_head = nn.Sequential(
                nn.LayerNorm(backbone_dim),
                nn.Dropout(p=dropout),
                nn.Linear(backbone_dim, self.head_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(self.head_hidden_dim),
            )
            self.residual_blocks = nn.ModuleList(
                [ResidualRefinementBlock(self.head_hidden_dim) for _ in range(self.extra_residual_blocks)]
            )

            self.ai_head = nn.Linear(self.head_hidden_dim, 1)
            self.ai_bias_shift = nn.Parameter(torch.zeros(1))
            self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))

            self.media_type_head = nn.Linear(self.head_hidden_dim, self.num_media_types)
            self.embedding_head = nn.Sequential(
                nn.Linear(self.head_hidden_dim, self.embedding_dim),
                nn.LayerNorm(self.embedding_dim),
            )

        def set_temperature(self, temp: float) -> None:
            self.temperature.fill_(max(0.25, min(5.0, float(temp))))

        def add_residual_refinement_block(self) -> ResidualRefinementBlock:
            """Append a zero-initialized identity-preserving ResidualRefinementBlock in-place."""
            device = self.ai_head.weight.device
            dtype = self.ai_head.weight.dtype
            block = ResidualRefinementBlock(self.head_hidden_dim).to(device=device, dtype=dtype)
            self.residual_blocks.append(block)
            self.extra_residual_blocks = len(self.residual_blocks)
            return block

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            feats = self.backbone(x)
            hidden = self.fusion_head(feats)
            for block in self.residual_blocks:
                hidden = block(hidden)

            ai_logit = (self.ai_head(hidden) + self.ai_bias_shift) / self.temperature
            media_type_logits = self.media_type_head(hidden)

            emb_raw = self.embedding_head(hidden)
            norm = torch.sqrt(torch.sum(emb_raw * emb_raw, dim=-1, keepdim=True) + 1e-12)
            embedding = emb_raw / norm
            return ai_logit, media_type_logits, embedding

    class OnnxExportWrapper(nn.Module):
        """Thin wrapper returning plain tensors `(ai_prob, ai_logit, media_type_probs, embedding)` for ONNX."""

        def __init__(self, model: ImaCheckMultiHeadNet) -> None:
            super().__init__()
            self.model = model

        def forward(
            self, image: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.model(image)
            return out.ai_prob, out.ai_logit, out.media_type_probs, out.embedding

    class DistillationLoss(nn.Module):
        """Multi-task supervised + Teacher->Student Knowledge Distillation loss.

        Combines:
          - Supervised BCE-with-logits (with optional label smoothing) on `ai_logit`
          - Supervised CrossEntropy on 5-class `media_type_logits`
          - Optional supervised CrossEntropy on `generator_logits` (masked to AI samples)
          - Teacher -> Student KL divergence on binary AI distribution (T-scaled 2-class logits)
          - Teacher -> Student KL divergence on 5-class `media_type_logits`
          - Optional cosine alignment loss when teacher & student share embedding dimension
        """

        def __init__(
            self,
            ai_loss_weight: float = 1.0,
            media_type_loss_weight: float = 0.35,
            generator_loss_weight: float = 0.20,
            distill_alpha: float = 0.5,
            temperature: float = 3.0,
            label_smoothing: float = 0.05,
            embedding_align_weight: float = 0.25,
        ) -> None:
            super().__init__()
            self.ai_loss_weight = ai_loss_weight
            self.media_type_loss_weight = media_type_loss_weight
            self.generator_loss_weight = generator_loss_weight
            self.distill_alpha = distill_alpha
            self.temperature = max(1e-3, float(temperature))
            self.label_smoothing = label_smoothing
            self.embedding_align_weight = embedding_align_weight

        @staticmethod
        def _binary_kl_divergence(
            student_logit: torch.Tensor,
            teacher_logit: torch.Tensor,
            temperature: float,
        ) -> torch.Tensor:
            """KL(teacher || student) over 2-class binary logits `[0, logit]` at temperature T."""
            zeros = torch.zeros_like(student_logit)
            s_2cls = torch.stack([zeros, student_logit], dim=-1) / temperature
            t_2cls = torch.stack([zeros, teacher_logit.detach()], dim=-1) / temperature
            loss = F.kl_div(
                F.log_softmax(s_2cls, dim=-1),
                F.softmax(t_2cls, dim=-1),
                reduction="batchmean",
            )
            return loss * (temperature * temperature)

        def forward(
            self,
            student_out: MultiHeadOutput,
            ai_targets: torch.Tensor,
            media_type_targets: torch.Tensor | None = None,
            generator_targets: torch.Tensor | None = None,
            teacher_out: MultiHeadOutput | None = None,
        ) -> dict[str, torch.Tensor]:
            ai_targets_f = ai_targets.float()
            if self.label_smoothing > 0.0:
                smoothed = ai_targets_f * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            else:
                smoothed = ai_targets_f

            sup_ai_loss = F.binary_cross_entropy_with_logits(student_out.ai_logit, smoothed)
            total_sup = self.ai_loss_weight * sup_ai_loss

            losses: dict[str, torch.Tensor] = {"sup_ai_loss": sup_ai_loss}

            if media_type_targets is not None:
                sup_mt_loss = F.cross_entropy(
                    student_out.media_type_logits,
                    media_type_targets.long(),
                    label_smoothing=self.label_smoothing,
                )
                losses["sup_media_type_loss"] = sup_mt_loss
                total_sup = total_sup + self.media_type_loss_weight * sup_mt_loss

            if (
                generator_targets is not None
                and student_out.generator_logits is not None
            ):
                valid_mask = generator_targets >= 0
                if bool(valid_mask.any()):
                    sup_gen_loss = F.cross_entropy(
                        student_out.generator_logits[valid_mask],
                        generator_targets[valid_mask].long(),
                    )
                    losses["sup_generator_loss"] = sup_gen_loss
                    total_sup = total_sup + self.generator_loss_weight * sup_gen_loss

            if teacher_out is None or self.distill_alpha <= 0.0:
                losses["total_loss"] = total_sup
                return losses

            T = self.temperature
            kd_ai = self._binary_kl_divergence(student_out.ai_logit, teacher_out.ai_logit, T)
            kd_mt = (
                F.kl_div(
                    F.log_softmax(student_out.media_type_logits / T, dim=-1),
                    F.softmax(teacher_out.media_type_logits.detach() / T, dim=-1),
                    reduction="batchmean",
                )
                * (T * T)
            )
            kd_total = self.ai_loss_weight * kd_ai + self.media_type_loss_weight * kd_mt

            if (
                self.embedding_align_weight > 0.0
                and student_out.embedding.shape == teacher_out.embedding.shape
            ):
                cos_align = (
                    1.0 - F.cosine_similarity(student_out.embedding, teacher_out.embedding.detach(), dim=-1)
                ).mean()
                losses["kd_embedding_loss"] = cos_align
                kd_total = kd_total + self.embedding_align_weight * cos_align

            losses["kd_ai_loss"] = kd_ai
            losses["kd_media_type_loss"] = kd_mt
            losses["total_loss"] = (
                (1.0 - self.distill_alpha) * total_sup + self.distill_alpha * kd_total
            )
            return losses

else:

    class ResidualRefinementBlock:  # type: ignore[no-redef]
        """Import-guarded stub raising a clear error when PyTorch is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "PyTorch is required to instantiate `ResidualRefinementBlock`. "
                "Install with `pip install torch`."
            )

    class ImaCheckMultiHeadNet:  # type: ignore[no-redef]
        """Import-guarded stub raising a clear error when PyTorch is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "PyTorch is required to instantiate `ImaCheckMultiHeadNet`. "
                "Install with `pip install torch timm`."
            )

    class MultiHeadDetector:  # type: ignore[no-redef]
        """Import-guarded stub raising a clear error when PyTorch is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "PyTorch is required to instantiate `MultiHeadDetector`. "
                "Install with `pip install torch timm`."
            )

    class DistillationLoss:  # type: ignore[no-redef]
        """Import-guarded stub raising a clear error when PyTorch is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "PyTorch is required to instantiate `DistillationLoss`. "
                "Install with `pip install torch`."
            )
