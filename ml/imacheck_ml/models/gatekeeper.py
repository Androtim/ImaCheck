"""Stage-1 UI / Homescreen / Non-photo Gatekeeper and media viewport bounding-box detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

GatekeeperCategory = Literal[
    "photo_content",
    "mixed_feed_with_media",
    "ui_homescreen",
    "text_screen",
]


@dataclass(frozen=True)
class GatekeeperFeatures:
    """Fast structural image descriptors used to separate UI chrome from photographic media."""

    flat_region_ratio: float
    axis_aligned_edge_ratio: float
    quantized_color_ratio: float
    natural_texture_coverage: float


@dataclass(frozen=True)
class GatekeeperDecision:
    """Stage-1 decision determining whether to skip a screen or analyze an extracted media ROI."""

    should_analyze: bool
    predicted_category: GatekeeperCategory
    ui_score: float  # [0.0 = pure photo, 1.0 = pure UI/homescreen]
    media_bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) in original image coords
    features: GatekeeperFeatures


class UIHeuristicGatekeeper:
    """Zero-dependency Stage-1 UI/homescreen filter and photographic viewport extractor.

    Runs in a few milliseconds on CPU/mobile using downsampled gradient and color-entropy
    maps so ImaCheck skips launcher homescreens, settings menus, and pure chat text screens
    while cleanly cropping the photo/video viewport out of social feed screenshots.
    """

    def __init__(
        self,
        analysis_width: int = 160,
        flat_grad_threshold: float = 0.015,
        ui_skip_threshold: float = 0.72,
        min_media_area_ratio: float = 0.14,
        grid_cells: int = 16,
    ) -> None:
        self.analysis_width = analysis_width
        self.flat_grad_threshold = flat_grad_threshold
        self.ui_skip_threshold = ui_skip_threshold
        self.min_media_area_ratio = min_media_area_ratio
        self.grid_cells = grid_cells

    def _downsample(self, image: Image.Image) -> np.ndarray:
        img = image.convert("RGB")
        w, h = img.size
        target_w = min(w, self.analysis_width)
        scale = target_w / max(1, w)
        target_h = max(32, int(round(h * scale)))
        small = img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        return np.asarray(small, dtype=np.float32) / 255.0

    def extract_features_and_bbox(
        self, image: Image.Image
    ) -> tuple[GatekeeperFeatures, tuple[int, int, int, int] | None]:
        orig_w, orig_h = image.size
        arr = self._downsample(image)
        h, w, _ = arr.shape

        # Luminance & gradients
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
        gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
        grad_mag = np.sqrt(gx * gx + gy * gy)

        flat_region_ratio = float(np.mean(grad_mag < self.flat_grad_threshold))

        # Axis-aligned edge ratio: UI borders/buttons produce strong horizontal OR vertical edges
        strong_mask = grad_mag > 0.08
        if int(np.sum(strong_mask)) > 10:
            gx_s = gx[strong_mask]
            gy_s = gy[strong_mask]
            axis_aligned = (gx_s > 3.5 * gy_s) | (gy_s > 3.5 * gx_s)
            axis_aligned_edge_ratio = float(np.mean(axis_aligned))
        else:
            axis_aligned_edge_ratio = 0.0

        # Quantized color diversity (12-bit RGB histogram occupancy)
        q_rgb = (np.clip(arr, 0.0, 0.999) * 16.0).astype(np.int32)
        color_codes = (q_rgb[:, :, 0] << 8) | (q_rgb[:, :, 1] << 4) | q_rgb[:, :, 2]
        unique_colors = int(np.unique(color_codes).size)
        # Natural photographs occupy far more quantized 12-bit bins than flat UI themes
        quantized_color_ratio = float(min(1.0, unique_colors / 350.0))

        # Grid-based natural-texture map to localize embedded photo/video viewport
        rows = min(self.grid_cells, max(4, h // 4))
        cols = min(self.grid_cells, max(4, w // 4))
        cell_h = h / rows
        cell_w = w / cols
        photo_cell_mask = np.zeros((rows, cols), dtype=bool)

        for r in range(rows):
            y1 = int(round(r * cell_h))
            y2 = max(y1 + 1, int(round((r + 1) * cell_h)))
            for c in range(cols):
                x1 = int(round(c * cell_w))
                x2 = max(x1 + 1, int(round((c + 1) * cell_w)))
                patch_grad = grad_mag[y1:y2, x1:x2]
                patch_colors = color_codes[y1:y2, x1:x2]

                non_flat = float(np.mean(patch_grad >= self.flat_grad_threshold))
                local_unique = int(np.unique(patch_colors).size)
                # Photographic patches have continuous gradients + diverse color bins
                if non_flat >= 0.42 and local_unique >= 12:
                    photo_cell_mask[r, c] = True

        natural_texture_coverage = float(np.mean(photo_cell_mask))
        media_bbox = self._largest_textured_bbox(photo_cell_mask, orig_w, orig_h)

        features = GatekeeperFeatures(
            flat_region_ratio=flat_region_ratio,
            axis_aligned_edge_ratio=axis_aligned_edge_ratio,
            quantized_color_ratio=quantized_color_ratio,
            natural_texture_coverage=natural_texture_coverage,
        )
        return features, media_bbox

    def _largest_textured_bbox(
        self, mask: np.ndarray, orig_w: int, orig_h: int
    ) -> tuple[int, int, int, int] | None:
        """Find bounding box of the largest 4-connected textured photographic region."""
        rows, cols = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        best_cells: list[tuple[int, int]] = []

        for r in range(rows):
            for c in range(cols):
                if not mask[r, c] or visited[r, c]:
                    continue
                stack = [(r, c)]
                visited[r, c] = True
                component: list[tuple[int, int]] = []
                while stack:
                    cr, cc = stack.pop()
                    component.append((cr, cc))
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
                if len(component) > len(best_cells):
                    best_cells = component

        if not best_cells:
            return None

        area_ratio = len(best_cells) / float(rows * cols)
        if area_ratio < self.min_media_area_ratio:
            return None

        min_r = min(r for r, _ in best_cells)
        max_r = max(r for r, _ in best_cells) + 1
        min_c = min(c for _, c in best_cells)
        max_c = max(c for _, c in best_cells) + 1

        x1 = max(0, int(round(min_c * orig_w / cols)))
        y1 = max(0, int(round(min_r * orig_h / rows)))
        x2 = min(orig_w, int(round(max_c * orig_w / cols)))
        y2 = min(orig_h, int(round(max_r * orig_h / rows)))

        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        return (x1, y1, x2, y2)

    def assess_frame(self, image: Image.Image) -> GatekeeperDecision:
        """Classify frame as photo, mixed feed with media viewport, UI homescreen, or text screen."""
        features, media_bbox = self.extract_features_and_bbox(image)
        orig_w, orig_h = image.size

        # Combine structural cues into a bounded UI score in [0, 1]
        low_color_score = 1.0 - features.quantized_color_ratio
        low_texture_score = 1.0 - features.natural_texture_coverage
        ui_score = float(
            np.clip(
                0.35 * features.flat_region_ratio
                + 0.25 * features.axis_aligned_edge_ratio
                + 0.20 * low_color_score
                + 0.20 * low_texture_score,
                0.0,
                1.0,
            )
        )

        # If a clear photographic viewport exists inside UI chrome, extract & analyze it
        if media_bbox is not None:
            bx1, by1, bx2, by2 = media_bbox
            bbox_area_ratio = ((bx2 - bx1) * (by2 - by1)) / float(max(1, orig_w * orig_h))
            if bbox_area_ratio >= 0.70 and ui_score < 0.45:
                return GatekeeperDecision(
                    should_analyze=True,
                    predicted_category="photo_content",
                    ui_score=ui_score,
                    media_bbox=(0, 0, orig_w, orig_h),
                    features=features,
                )
            if ui_score < self.ui_skip_threshold or bbox_area_ratio >= 0.22:
                return GatekeeperDecision(
                    should_analyze=True,
                    predicted_category="mixed_feed_with_media",
                    ui_score=ui_score,
                    media_bbox=media_bbox,
                    features=features,
                )

        # No substantial photographic region found -> skip UI homescreen / text screen
        category: GatekeeperCategory = (
            "text_screen"
            if features.flat_region_ratio > 0.75 and features.quantized_color_ratio < 0.15
            else "ui_homescreen"
        )
        return GatekeeperDecision(
            should_analyze=False,
            predicted_category=category,
            ui_score=max(ui_score, self.ui_skip_threshold),
            media_bbox=None,
            features=features,
        )

    def crop_media_region(
        self, image: Image.Image
    ) -> tuple[Image.Image, GatekeeperDecision]:
        """Run gatekeeper and return cropped media viewport (or full image if full-bleed)."""
        decision = self.assess_frame(image)
        if decision.media_bbox is None:
            return image.convert("RGB"), decision
        x1, y1, x2, y2 = decision.media_bbox
        return image.convert("RGB").crop((x1, y1, x2, y2)), decision


if TORCH_AVAILABLE:

    class GatekeeperClassifier(nn.Module):
        """Optional tiny learned Stage-1 gatekeeper CNN (128x128 input -> 2-class skip/analyze + bbox)."""

        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            self.should_analyze_head = nn.Linear(64, 1)
            self.bbox_head = nn.Linear(64, 4)  # normalized (cx, cy, w, h)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            feats = self.encoder(x)
            analyze_logit = self.should_analyze_head(feats).squeeze(-1)
            bbox_norm = torch.sigmoid(self.bbox_head(feats))
            return analyze_logit, bbox_norm

else:

    class GatekeeperClassifier:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "PyTorch is required to instantiate `GatekeeperClassifier`. "
                "Use `UIHeuristicGatekeeper` for zero-dependency Stage-1 gating."
            )
