#!/usr/bin/env python3
"""Reproducible CPU training, evaluation, and ONNX export for ImaCheck Lite v1.0.0.

Streams a balanced real/AI subset from `ComplexDataLab/OpenFake` on Hugging Face
(without downloading the multi-hundred-GB corpus), mixes in realistic social-media
compression, screenshot UI, meme text, stylized/3D art, and camera-of-screen
re-photography domain augmentations, fine-tunes a pretrained MobileNetV3-Small
multi-head vision network with 2-stage unfreezing, calibrates inference temperature
on a held-out validation fold, evaluates on the strictly held-out OpenFake `test`
split, exports a clean opset-17 FP32 ONNX binary verified with `onnxruntime`, and
writes the real SHA-256 `manifest.json` to `public/models/manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision import transforms as T

# Ensure local `imacheck_ml` package is importable when running as a standalone script
ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from imacheck_ml.config import MEDIA_TYPE_TO_INDEX, MEDIA_TYPES  # noqa: E402
from imacheck_ml.data.augmentations import (  # noqa: E402
    apply_social_media_compression,
    simulate_camera_of_screen,
    synthesize_meme_overlay,
    synthesize_screenshot_frame,
)
from imacheck_ml.export.onnx_export import compute_sha256, get_file_size_bytes  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ONNX_INPUT_SIZE = 224
EMBEDDING_DIM = 64

OPENFAKE_ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET_ID = "ComplexDataLab/OpenFake"
DATASET_CONFIG = "core"


@dataclass
class CachedSample:
    sample_id: str
    path: Path
    label: int  # 0 = real, 1 = fake/AI
    generator: str
    split: str
    sha256: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def center_crop_resize(img: Image.Image, size: int) -> Image.Image:
    """Aspect-preserving center crop + bilinear resize matching `shared/src/onnxPreprocess.ts`."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    crop = min(w, h)
    left = (w - crop) // 2
    top = (h - crop) // 2
    cropped = rgb.crop((left, top, left + crop, top + crop))
    return cropped.resize((size, size), resample=Image.Resampling.BILINEAR)


def synthesize_art_3d_game_style(
    image: Image.Image,
    rng: np.random.Generator,
) -> Image.Image:
    """Fast vectorized cel-shaded / vector illustration / game-render stylization."""
    img = image.convert("RGB")
    w, h = img.size

    # Fast smooth shading via low-res roundtrip + color quantization + crisp ink contours
    low_w = max(48, w // 3)
    low_h = max(48, h // 3)
    smoothed = img.resize((low_w, low_h), resample=Image.Resampling.BILINEAR).resize(
        (w, h), resample=Image.Resampling.BICUBIC
    )
    arr = np.asarray(smoothed, dtype=np.float32) / 255.0

    # Quantize to 5-7 cel-shading levels + boost chroma saturation
    levels = float(rng.integers(5, 8))
    quant = np.round(arr * levels) / levels
    gray = np.mean(quant, axis=-1, keepdims=True)
    sat = float(rng.uniform(1.35, 1.75))
    quant = np.clip(gray + (quant - gray) * sat, 0.0, 1.0)

    # Fast finite-difference contour edges (cel-ink outlines)
    gx = np.abs(np.diff(gray[:, :, 0], axis=1, prepend=gray[:, :1, 0]))
    gy = np.abs(np.diff(gray[:, :, 0], axis=0, prepend=gray[:1, :, 0]))
    edge_mag = np.sqrt(gx * gx + gy * gy)
    edge_mask = np.clip((edge_mag - 0.06) * 5.0, 0.0, 1.0)

    stylized = np.clip(quant * (1.0 - 0.8 * edge_mask[:, :, None]), 0.0, 1.0)
    out = Image.fromarray((stylized * 255.0).astype(np.uint8), mode="RGB")

    # Optional game-HUD overlay (health bar + minimap) on ~45% of samples
    if float(rng.random()) < 0.45:
        draw = ImageDraw.Draw(out)
        bar_w = int(w * float(rng.uniform(0.24, 0.38)))
        bar_h = max(8, int(h * 0.04))
        x0, y0 = int(w * 0.05), int(h * 0.05)
        draw.rectangle([x0 - 2, y0 - 2, x0 + bar_w + 2, y0 + bar_h + 2], fill=(15, 18, 26))
        fill_w = int(bar_w * float(rng.uniform(0.4, 0.95)))
        bar_color = (46, 213, 115) if float(rng.random()) < 0.6 else (255, 71, 87)
        draw.rectangle([x0, y0, x0 + fill_w, y0 + bar_h], fill=bar_color)
        r = max(14, int(min(w, h) * 0.09))
        cx, cy = w - r - 10, h - r - 10
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            fill=(22, 34, 48),
            outline=(120, 210, 255),
            width=2,
        )
        draw.polygon([(cx, cy - 5), (cx - 4, cy + 4), (cx + 4, cy + 4)], fill=(255, 220, 80))

    return out


def synthesize_procedural_3d_render(
    size: int,
    rng: np.random.Generator,
) -> Image.Image:
    """Synthesize a clean procedural 3D/vector CG scene (Phong spheres + low-poly landscape)."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    top_col = rng.uniform(0.08, 0.85, size=3).astype(np.float32)
    bot_col = rng.uniform(0.05, 0.75, size=3).astype(np.float32)
    bg = top_col[None, None, :] * (1.0 - yy[:, :, None]) + bot_col[None, None, :] * yy[:, :, None]

    light = np.array(
        [float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.8, -0.2)), 0.75],
        dtype=np.float32,
    )
    light = light / (np.linalg.norm(light) + 1e-8)

    for _ in range(int(rng.integers(2, 5))):
        cx = float(rng.uniform(0.2, 0.8))
        cy = float(rng.uniform(0.2, 0.8))
        rad = float(rng.uniform(0.11, 0.28))
        dx = (xx - cx) / rad
        dy = (yy - cy) / rad
        r2 = dx * dx + dy * dy
        mask = r2 <= 1.0
        if not np.any(mask):
            continue
        dz = np.sqrt(np.maximum(0.0, 1.0 - r2))
        ndotl = np.clip(dx * light[0] + dy * light[1] + dz * light[2], 0.0, 1.0)
        spec = np.power(np.clip(dz * 0.7 + ndotl * 0.5, 0.0, 1.0), 16.0)
        albedo = rng.uniform(0.15, 0.95, size=3).astype(np.float32)
        shaded = (0.18 + 0.82 * ndotl[:, :, None]) * albedo[None, None, :] + 0.45 * spec[:, :, None]
        bg = np.where(mask[:, :, None], shaded, bg)

    img = Image.fromarray(np.clip(bg * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(2, 5))):
        pts = [
            (int(rng.integers(0, size)), int(rng.integers(int(size * 0.45), size)))
            for _ in range(3)
        ]
        fill = tuple(int(c) for c in rng.integers(30, 240, size=3))
        draw.polygon(pts, fill=fill)
    return img


def _fetch_rows_page(
    session: requests.Session,
    split: str,
    offset: int,
    length: int = 100,
) -> list[dict[str, Any]]:
    url = (
        f"{OPENFAKE_ROWS_API}?dataset={DATASET_ID}"
        f"&config={DATASET_CONFIG}&split={split}&offset={offset}&length={length}"
    )
    for attempt in range(4):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 200:
                payload = resp.json()
                return [item["row"] for item in payload.get("rows", [])]
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 422:
                print(f"[OpenFake] Skipping unindexed offset={offset} on split='{split}' (HTTP 422)")
                return []
            resp.raise_for_status()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def _download_and_cache_image(
    args: tuple[dict[str, Any], Path, str, int],
) -> CachedSample | None:
    row, cache_dir, split, cache_size = args
    raw_label = str(row.get("label", "")).strip().lower()
    if raw_label not in ("real", "fake"):
        return None
    label = 1 if raw_label == "fake" else 0
    img_info = row.get("image")
    if not isinstance(img_info, dict) or not img_info.get("src"):
        return None

    row_id = str(row.get("row_id") or "")
    sha = str(row.get("image_sha256") or "")
    if not sha:
        sha = hashlib.sha256((row_id + img_info["src"]).encode("utf-8")).hexdigest()
    sample_id = f"{split}_{sha[:16]}"
    generator = str(row.get("model") or ("real" if label == 0 else "unknown_ai"))
    out_path = cache_dir / split / f"{sample_id}.png"

    if out_path.exists() and out_path.stat().st_size > 100:
        return CachedSample(
            sample_id=sample_id,
            path=out_path,
            label=label,
            generator=generator,
            split=split,
            sha256=sha,
        )

    url = img_info["src"]
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=25)
            if resp.status_code == 200 and resp.content:
                with Image.open(io.BytesIO(resp.content)) as im:
                    im_sq = center_crop_resize(im, cache_size)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    im_sq.save(out_path, format="PNG")
                return CachedSample(
                    sample_id=sample_id,
                    path=out_path,
                    label=label,
                    generator=generator,
                    split=split,
                    sha256=sha,
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
        except Exception:
            if attempt == 2:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_openfake_balanced_split(
    split: str,
    target_per_class: int,
    offsets: list[int],
    cache_dir: Path,
    exclude_shas: set[str] | None = None,
    cache_size: int = 256,
    max_workers: int = 12,
) -> list[CachedSample]:
    """Fetch a balanced real/fake subset from Hugging Face OpenFake using spaced offsets."""
    meta_file = cache_dir / f"{split}_index_{target_per_class}.json"
    exclude_set = set(exclude_shas or set())

    if meta_file.exists():
        cached_entries = json.loads(meta_file.read_text(encoding="utf-8"))
        samples: list[CachedSample] = []
        valid = True
        for entry in cached_entries:
            p = Path(entry["path"])
            if not p.exists() or entry["sha256"] in exclude_set:
                valid = False
                break
            samples.append(
                CachedSample(
                    sample_id=entry["sample_id"],
                    path=p,
                    label=int(entry["label"]),
                    generator=entry["generator"],
                    split=entry["split"],
                    sha256=entry["sha256"],
                )
            )
        if valid and len(samples) == 2 * target_per_class:
            print(f"[OpenFake] Loaded {len(samples)} cached {split} samples from {meta_file}")
            return samples

    session = requests.Session()
    session.headers.update({"User-Agent": "ImaCheck-ML-Trainer/1.0"})

    real_rows: list[dict[str, Any]] = []
    fake_rows: list[dict[str, Any]] = []
    seen_shas = set(exclude_set)

    needed = int(target_per_class * 1.15) + 10
    for offset in offsets:
        if len(real_rows) >= needed and len(fake_rows) >= needed:
            break
        rows = _fetch_rows_page(session, split=split, offset=offset, length=100)
        for row in rows:
            raw_label = str(row.get("label", "")).strip().lower()
            sha = str(row.get("image_sha256") or "")
            if sha and sha in seen_shas:
                continue
            if raw_label == "real" and len(real_rows) < needed:
                if sha:
                    seen_shas.add(sha)
                real_rows.append(row)
            elif raw_label == "fake" and len(fake_rows) < needed:
                if sha:
                    seen_shas.add(sha)
                fake_rows.append(row)

    print(
        f"[OpenFake] Collected {len(real_rows)} real + {len(fake_rows)} fake candidate rows "
        f"from split='{split}' across {len(offsets)} offsets. Downloading concurrently..."
    )

    candidate_rows = real_rows + fake_rows
    tasks = [(row, cache_dir, split, cache_size) for row in candidate_rows]

    reals: list[CachedSample] = []
    fakes: list[CachedSample] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sample in pool.map(_download_and_cache_image, tasks):
            if sample is None or sample.sha256 in exclude_set:
                continue
            if sample.label == 0 and len(reals) < target_per_class:
                reals.append(sample)
            elif sample.label == 1 and len(fakes) < target_per_class:
                fakes.append(sample)
            if len(reals) >= target_per_class and len(fakes) >= target_per_class:
                break

    if len(reals) < target_per_class or len(fakes) < target_per_class:
        raise RuntimeError(
            f"Insufficient OpenFake {split} images downloaded: got {len(reals)} real, "
            f"{len(fakes)} fake (needed {target_per_class} each)."
        )

    combined: list[CachedSample] = []
    for r_s, f_s in zip(reals[:target_per_class], fakes[:target_per_class]):
        combined.append(r_s)
        combined.append(f_s)

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(
        json.dumps(
            [
                {
                    "sample_id": s.sample_id,
                    "path": str(s.path),
                    "label": s.label,
                    "generator": s.generator,
                    "split": s.split,
                    "sha256": s.sha256,
                }
                for s in combined
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    gen_counts = Counter(s.generator for s in combined)
    print(
        f"[OpenFake] Cached {len(combined)} balanced {split} samples "
        f"(top sources/generators: {gen_counts.most_common(8)})"
    )
    return combined


class OpenFakeMultiHeadDataset(Dataset):
    """In-memory RGB dataset yielding `(tensor, ai_label, ai_mask, media_type_label)`."""

    def __init__(
        self,
        samples: list[CachedSample],
        mode: str = "train",  # "train" | "eval_clean" | "eval_domain"
        input_size: int = ONNX_INPUT_SIZE,
        procedural_art_count: int = 0,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.mode = mode
        self.input_size = input_size
        self.procedural_art_count = procedural_art_count if mode == "train" else 0
        self.seed = seed

        # Preload RGB images into RAM (~180 MB for 1,000 256x256 images) for fast CPU epochs
        self.images: list[Image.Image] = []
        for s in samples:
            with Image.open(s.path) as im:
                self.images.append(im.convert("RGB").copy())

        self.train_crop = T.Compose(
            [
                T.RandomCrop(input_size),
                T.RandomHorizontalFlip(p=0.5),
            ]
        )
        self.to_tensor_norm = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        # Precompute deterministic eval tensors so validation/test loops are instantaneous
        self._cached_eval: list[tuple[torch.Tensor, float, float, int]] | None = None
        if mode in ("eval_clean", "eval_domain"):
            self._cached_eval = [self._build_eval_item(i) for i in range(len(self.samples))]

    def _build_eval_item(self, idx: int) -> tuple[torch.Tensor, float, float, int]:
        sample = self.samples[idx]
        img = self.images[idx]
        if self.mode == "eval_clean":
            img_sq = center_crop_resize(img, self.input_size)
            return (
                self.to_tensor_norm(img_sq),
                float(sample.label),
                1.0,
                MEDIA_TYPE_TO_INDEX["photo"],
            )

        rng = np.random.default_rng(self.seed + idx * 1009)
        target_mt = idx % len(MEDIA_TYPES)
        img_sq = center_crop_resize(img, self.input_size)
        if target_mt == MEDIA_TYPE_TO_INDEX["photo"]:
            if float(rng.random()) < 0.45:
                img_sq = apply_social_media_compression(img_sq, rng=rng, min_passes=1, max_passes=1)
        elif target_mt == MEDIA_TYPE_TO_INDEX["screenshot_ui"]:
            img_sq = synthesize_screenshot_frame(img_sq, rng=rng)
        elif target_mt == MEDIA_TYPE_TO_INDEX["meme_text"]:
            img_sq = synthesize_meme_overlay(img_sq, rng=rng)
        elif target_mt == MEDIA_TYPE_TO_INDEX["art_3d_game"]:
            if idx % 2 == 0:
                img_sq = synthesize_art_3d_game_style(img_sq, rng=rng)
            else:
                img_sq = synthesize_procedural_3d_render(self.input_size, rng=rng)
        elif target_mt == MEDIA_TYPE_TO_INDEX["photo_of_screen"]:
            img_sq = simulate_camera_of_screen(img_sq, rng=rng)
        return self.to_tensor_norm(img_sq), float(sample.label), 1.0, target_mt

    def __len__(self) -> int:
        return len(self.samples) + self.procedural_art_count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, float, int]:
        if self._cached_eval is not None:
            return self._cached_eval[idx]

        rng = np.random.default_rng()
        if idx >= len(self.samples):
            img = synthesize_procedural_3d_render(self.input_size, rng=rng)
            if float(rng.random()) < 0.30:
                img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
            return self.to_tensor_norm(img), 0.0, 0.0, MEDIA_TYPE_TO_INDEX["art_3d_game"]

        sample = self.samples[idx]
        img = self.images[idx]

        roll = float(rng.random())
        ai_mask = 1.0
        media_type = MEDIA_TYPE_TO_INDEX["photo"]

        if roll < 0.64:
            # Native-pixel random crop preserves subtle forensic textures!
            img = self.train_crop(img)
            if float(rng.random()) < 0.30:
                img = apply_social_media_compression(
                    img, rng=rng, min_passes=1, max_passes=2, jpeg_quality_range=(45, 92)
                )
            media_type = MEDIA_TYPE_TO_INDEX["photo"]
        elif roll < 0.73:
            img = self.train_crop(img)
            img = synthesize_screenshot_frame(img, rng=rng)
            media_type = MEDIA_TYPE_TO_INDEX["screenshot_ui"]
        elif roll < 0.82:
            img = self.train_crop(img)
            img = synthesize_meme_overlay(img, rng=rng)
            media_type = MEDIA_TYPE_TO_INDEX["meme_text"]
        elif roll < 0.91:
            img = self.train_crop(img)
            img = synthesize_art_3d_game_style(img, rng=rng)
            ai_mask = 0.0
            media_type = MEDIA_TYPE_TO_INDEX["art_3d_game"]
        else:
            img = self.train_crop(img)
            img = simulate_camera_of_screen(img, rng=rng)
            media_type = MEDIA_TYPE_TO_INDEX["photo_of_screen"]

        return self.to_tensor_norm(img), float(sample.label), ai_mask, media_type


class ImaCheckLiteMobileNetV3(nn.Module):
    """Compact pretrained MobileNetV3-Small + High-Pass Forensic Residual multi-head detector.

    Combines:
      1. Pretrained ImageNet `mobilenet_v3_small` semantic/texture backbone (576-dim)
      2. Lightweight local High-Pass Residual (`x - AvgPool3x3(x)`) forensic CNN branch (64-dim)
         to capture high-frequency diffusion/GAN pixel residuals across unseen generators.

    ONNX Contract:
      Input:  `input`             -> float32 [B, 3, 224, 224] (ImageNet normalized)
      Output: `ai_logit`          -> float32 [B, 1]  (temperature-calibrated AI logit)
              `media_type_logits` -> float32 [B, 5]  (photo, screenshot_ui, meme_text, art_3d_game, photo_of_screen)
              `embedding`         -> float32 [B, 64] (L2-normalized unit embedding)
    """

    def __init__(
        self,
        embedding_dim: int = EMBEDDING_DIM,
        num_media_types: int = len(MEDIA_TYPES),
        dropout: float = 0.25,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        backbone_dim = 576

        # Dedicated local high-pass forensic residual branch (~42K params, pure ONNX ops)
        self.lowpass = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.forensic_branch = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        fused_dim = backbone_dim + 64

        self.embedding_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 192),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(192, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.ai_head = nn.Linear(embedding_dim, 1)
        self.media_type_head = nn.Linear(embedding_dim, num_media_types)
        self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))

    def set_temperature(self, temp: float) -> None:
        clamped = max(0.25, min(5.0, float(temp)))
        self.temperature.fill_(clamped)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        feat = self.avgpool(feat)
        feat = torch.flatten(feat, 1)

        # High-pass local pixel residual (NPR-style forensic signal)
        highpass = x - self.lowpass(x)
        forensic = torch.flatten(self.forensic_branch(highpass), 1)
        fused = torch.cat([feat, forensic], dim=1)

        proj = self.embedding_proj(fused)

        norm = torch.sqrt(torch.sum(proj * proj, dim=-1, keepdim=True) + 1e-12)
        embedding = proj / norm

        ai_logit = self.ai_head(proj) / self.temperature
        media_type_logits = self.media_type_head(proj)
        return ai_logit, media_type_logits, embedding


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(labels[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


@torch.no_grad()
def evaluate_clean_binary(
    model: nn.Module,
    loader: DataLoader,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for x, y_ai, _mask, _y_mt in loader:
        ai_logit, _mt_logits, _emb = model(x)
        all_logits.append(ai_logit.squeeze(-1).cpu().numpy())
        all_labels.append(y_ai.numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels).astype(np.int64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
    preds = (probs >= 0.5).astype(np.int64)

    acc = float(accuracy_score(labels, preds))
    auroc = float(roc_auc_score(labels, probs))
    f1 = float(f1_score(labels, preds, zero_division=0))

    real_mask = labels == 0
    fake_mask = labels == 1
    tn = int(np.sum((preds == 0) & real_mask))
    fp = int(np.sum((preds == 1) & real_mask))
    tp = int(np.sum((preds == 1) & fake_mask))
    fn = int(np.sum((preds == 0) & fake_mask))

    metrics = {
        "accuracy": round(acc, 4),
        "auroc": round(auroc, 4),
        "f1": round(f1, 4),
        "real_specificity": round(float(tn / max(1, tn + fp)), 4),
        "fake_recall": round(float(tp / max(1, tp + fn)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "ece": round(compute_ece(probs, labels), 4),
    }
    return metrics, logits, labels


@torch.no_grad()
def evaluate_media_type(model: nn.Module, loader: DataLoader) -> tuple[float, dict[str, float]]:
    model.eval()
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    for x, _y_ai, _mask, y_mt in loader:
        _ai_logit, mt_logits, _emb = model(x)
        preds_all.append(torch.argmax(mt_logits, dim=-1).cpu().numpy())
        targets_all.append(y_mt.numpy())

    preds = np.concatenate(preds_all)
    targets = np.concatenate(targets_all)
    overall = float(np.mean(preds == targets))
    per_class: dict[str, float] = {}
    for idx, name in enumerate(MEDIA_TYPES):
        mask = targets == idx
        if np.any(mask):
            per_class[name] = round(float(np.mean(preds[mask] == targets[mask])), 4)
    return round(overall, 4), per_class


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Grid + local search for scalar temperature minimizing binary NLL on validation set."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)

    best_temp = 1.0
    best_nll = float("inf")
    for temp in np.linspace(0.4, 3.5, 63):
        nll = float(F.binary_cross_entropy_with_logits(logits_t / float(temp), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(temp)

    for temp in np.linspace(max(0.25, best_temp - 0.1), min(5.0, best_temp + 0.1), 41):
        nll = float(F.binary_cross_entropy_with_logits(logits_t / float(temp), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(temp)

    return round(best_temp, 4)


def export_verified_onnx(
    model: ImaCheckLiteMobileNetV3,
    output_path: Path,
    opset: int = 17,
) -> dict[str, Any]:
    """Export single-file FP32 ONNX model and verify graph, opset, and ONNX Runtime parity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy = torch.randn(1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE, dtype=torch.float32)

    sidecar = Path(str(output_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    with torch.no_grad():
        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": opset,
            "do_constant_folding": True,
            "input_names": ["input"],
            "output_names": ["ai_logit", "media_type_logits", "embedding"],
            "dynamic_axes": {
                "input": {0: "batch_size"},
                "ai_logit": {0: "batch_size"},
                "media_type_logits": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
        }
        try:
            torch.onnx.export(model, dummy, str(output_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, str(output_path), **export_kwargs)

    onnx_model = onnx.load(str(output_path), load_external_data=True)
    if sidecar.exists():
        onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
        sidecar.unlink()
        onnx_model = onnx.load(str(output_path))

    onnx.checker.check_model(onnx_model)
    op_types = sorted({node.op_type for node in onnx_model.graph.node})

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    test_batch = torch.randn(4, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE, dtype=torch.float32)
    with torch.no_grad():
        pt_ai, pt_mt, pt_emb = model(test_batch)

    ort_outs = sess.run(
        ["ai_logit", "media_type_logits", "embedding"],
        {"input": test_batch.numpy()},
    )
    max_diff_ai = float(np.max(np.abs(pt_ai.numpy() - ort_outs[0])))
    max_diff_mt = float(np.max(np.abs(pt_mt.numpy() - ort_outs[1])))
    max_diff_emb = float(np.max(np.abs(pt_emb.numpy() - ort_outs[2])))

    ort_b1 = sess.run(
        ["ai_logit", "media_type_logits", "embedding"],
        {"input": test_batch[:1].numpy()},
    )
    emb_norms = np.linalg.norm(ort_outs[2], axis=-1)
    assert ort_b1[0].shape == (1, 1), f"Unexpected ai_logit shape: {ort_b1[0].shape}"
    assert ort_b1[1].shape == (1, 5), f"Unexpected media_type_logits shape: {ort_b1[1].shape}"
    assert ort_b1[2].shape == (1, EMBEDDING_DIM), f"Unexpected embedding shape: {ort_b1[2].shape}"
    assert np.allclose(emb_norms, 1.0, atol=1e-4), f"Embedding not unit-normalized: {emb_norms}"
    assert max(max_diff_ai, max_diff_mt, max_diff_emb) < 1e-3, (
        f"PyTorch vs ORT numerical mismatch: ai={max_diff_ai}, mt={max_diff_mt}, emb={max_diff_emb}"
    )

    return {
        "opset": opset,
        "op_types": op_types,
        "max_diff_ai": max_diff_ai,
        "max_diff_mt": max_diff_mt,
        "max_diff_emb": max_diff_emb,
    }


def evaluate_onnx_on_heldout(
    onnx_path: Path,
    clean_loader: DataLoader,
    domain_loader: DataLoader,
) -> dict[str, Any]:
    """Run the EXACT exported ONNX binary via onnxruntime on held-out OpenFake test split."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    latencies_ms: list[float] = []

    for x, y_ai, _mask, _y_mt in clean_loader:
        x_np = x.numpy()
        t0 = time.perf_counter()
        ai_logit, _mt_logits, _emb = sess.run(
            ["ai_logit", "media_type_logits", "embedding"],
            {"input": x_np},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms / max(1, x_np.shape[0]))
        all_logits.append(ai_logit.reshape(-1))
        all_labels.append(y_ai.numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels).astype(np.int64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
    preds = (probs >= 0.5).astype(np.int64)

    real_mask = labels == 0
    fake_mask = labels == 1
    tn = int(np.sum((preds == 0) & real_mask))
    fp = int(np.sum((preds == 1) & real_mask))
    tp = int(np.sum((preds == 1) & fake_mask))
    fn = int(np.sum((preds == 0) & fake_mask))

    mt_preds_list: list[np.ndarray] = []
    mt_targets_list: list[np.ndarray] = []
    for x, _y_ai, _mask, y_mt in domain_loader:
        _ai_logit, mt_logits, _emb = sess.run(
            ["ai_logit", "media_type_logits", "embedding"],
            {"input": x.numpy()},
        )
        mt_preds_list.append(np.argmax(mt_logits, axis=-1))
        mt_targets_list.append(y_mt.numpy())

    mt_preds = np.concatenate(mt_preds_list)
    mt_targets = np.concatenate(mt_targets_list)
    mt_acc = float(np.mean(mt_preds == mt_targets))
    mt_per_class = {
        name: round(float(np.mean(mt_preds[mt_targets == i] == i)), 4)
        for i, name in enumerate(MEDIA_TYPES)
        if np.any(mt_targets == i)
    }

    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "auroc": round(float(roc_auc_score(labels, probs)), 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "media_type_accuracy": round(mt_acc, 4),
        "media_type_per_class": mt_per_class,
        "real_specificity": round(float(tn / max(1, tn + fp)), 4),
        "fake_recall": round(float(tp / max(1, tp + fn)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "ece": round(compute_ece(probs, labels), 4),
        "avg_inference_ms_per_image": round(float(np.mean(latencies_ms)), 2),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "sample_predictions": [
            {
                "true_label": int(labels[i]),
                "ai_prob": round(float(probs[i]), 4),
                "ai_logit": round(float(logits[i]), 4),
            }
            for i in range(min(8, len(labels)))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and export ImaCheck Lite ONNX model on real OpenFake data."
    )
    parser.add_argument("--train-per-class", type=int, default=420, help="Balanced train+val images per class")
    parser.add_argument("--test-per-class", type=int, default=100, help="Balanced held-out test images per class")
    parser.add_argument("--epochs", type=int, default=12, help="Total fine-tuning epochs")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Stage-1 epochs with early blocks frozen")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ML_ROOT / "cache" / "openfake_lite",
        help="Local cache directory for fetched OpenFake PNGs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "public" / "models",
        help="Output directory for ONNX model and manifest.json",
    )
    args = parser.parse_args()

    t_start = time.time()
    set_seed(args.seed)
    torch.set_num_threads(4)

    print("=== ImaCheck Lite v1.0.0: Real OpenFake Training & ONNX Export ===")
    print(f"CPU threads: {torch.get_num_threads()} | PyTorch {torch.__version__} | ORT {ort.__version__}")

    train_offsets = [
        0, 6000, 12000, 18000, 24000, 30000, 36000, 42000,
        48000, 54000, 60000, 66000, 72000, 78000, 84000, 90000,
        96000, 102000, 108000, 132000, 144000, 156000, 168000, 180000,
    ]
    test_offsets = [0, 8000, 16000, 24000, 32000, 42000, 50000]

    train_val_samples = fetch_openfake_balanced_split(
        split="train",
        target_per_class=args.train_per_class,
        offsets=train_offsets,
        cache_dir=args.cache_dir,
    )
    train_shas = {s.sha256 for s in train_val_samples}

    test_samples = fetch_openfake_balanced_split(
        split="test",
        target_per_class=args.test_per_class,
        offsets=test_offsets,
        cache_dir=args.cache_dir,
        exclude_shas=train_shas,
    )

    rng_split = np.random.default_rng(args.seed)
    reals = [s for s in train_val_samples if s.label == 0]
    fakes = [s for s in train_val_samples if s.label == 1]
    rng_split.shuffle(reals)
    rng_split.shuffle(fakes)

    val_per_class = max(40, int(round(len(reals) * 0.15)))
    val_samples = reals[:val_per_class] + fakes[:val_per_class]
    train_samples = reals[val_per_class:] + fakes[val_per_class:]
    print(
        f"Dataset splits: train={len(train_samples)} ({len(train_samples)//2} real / {len(train_samples)//2} fake), "
        f"val={len(val_samples)} ({val_per_class} real / {val_per_class} fake), "
        f"held-out test={len(test_samples)} ({args.test_per_class} real / {args.test_per_class} fake)"
    )

    train_ds = OpenFakeMultiHeadDataset(
        train_samples,
        mode="train",
        procedural_art_count=48,
        seed=args.seed,
    )
    val_clean_ds = OpenFakeMultiHeadDataset(val_samples, mode="eval_clean", seed=args.seed)
    val_domain_ds = OpenFakeMultiHeadDataset(val_samples, mode="eval_domain", seed=args.seed + 100)
    test_clean_ds = OpenFakeMultiHeadDataset(test_samples, mode="eval_clean", seed=args.seed)
    test_domain_ds = OpenFakeMultiHeadDataset(test_samples, mode="eval_domain", seed=args.seed + 200)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_clean_loader = DataLoader(val_clean_ds, batch_size=32, shuffle=False, num_workers=0)
    val_domain_loader = DataLoader(val_domain_ds, batch_size=32, shuffle=False, num_workers=0)
    test_clean_loader = DataLoader(test_clean_ds, batch_size=32, shuffle=False, num_workers=0)
    test_domain_loader = DataLoader(test_domain_ds, batch_size=32, shuffle=False, num_workers=0)

    model = ImaCheckLiteMobileNetV3(
        embedding_dim=EMBEDDING_DIM,
        num_media_types=len(MEDIA_TYPES),
        dropout=0.25,
        pretrained=True,
    )

    early_params = [p for idx in range(4) for p in model.features[idx].parameters()]
    upper_params = [p for idx in range(4, len(model.features)) for p in model.features[idx].parameters()]
    head_params = (
        list(model.forensic_branch.parameters())
        + list(model.embedding_proj.parameters())
        + list(model.ai_head.parameters())
        + list(model.media_type_head.parameters())
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: MobileNetV3-Small + HighPass Forensic Multi-Head | total_params={total_params:,}")

    optimizer = torch.optim.AdamW(
        [
            {"params": early_params, "lr": 1.8e-4, "weight_decay": 1.5e-2},
            {"params": upper_params, "lr": 4.5e-4, "weight_decay": 1.5e-2},
            {"params": head_params, "lr": 1.8e-3, "weight_decay": 1.5e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1.5e-5
    )

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        freeze_early = epoch <= args.warmup_epochs
        for p in early_params:
            p.requires_grad = not freeze_early

        model.train()
        if freeze_early:
            for idx in range(4):
                model.features[idx].eval()

        loss_sum = 0.0
        steps = 0
        for x, y_ai, ai_mask, y_mt in train_loader:
            optimizer.zero_grad(set_to_none=True)
            ai_logit, mt_logits, _emb = model(x)

            y_ai_f = y_ai.float()
            y_smooth = y_ai_f * 0.96 + 0.02
            bce_per_sample = F.binary_cross_entropy_with_logits(
                ai_logit.squeeze(-1), y_smooth, reduction="none"
            )
            mask_f = ai_mask.float()
            ai_loss = (bce_per_sample * mask_f).sum() / mask_f.sum().clamp(min=1.0)

            mt_loss = F.cross_entropy(mt_logits, y_mt.long(), label_smoothing=0.05)
            loss = ai_loss + 0.40 * mt_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()

        val_metrics, _, _ = evaluate_clean_binary(model, val_clean_loader)
        val_mt_acc, _ = evaluate_media_type(model, val_domain_loader)
        composite = 0.80 * val_metrics["auroc"] + 0.20 * val_mt_acc
        elapsed = time.time() - ep_t0

        stage_tag = "S1-warmup" if freeze_early else "S2-full  "
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} [{stage_tag}] ({elapsed:.1f}s) | "
            f"loss={loss_sum/max(1, steps):.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_auroc={val_metrics['auroc']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_mt_acc={val_mt_acc:.4f}"
        )

        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    print(f"Loaded best checkpoint from epoch {best_epoch} (composite={best_score:.4f})")

    # Post-hoc temperature calibration strictly on validation fold
    model.set_temperature(1.0)
    val_pre_metrics, val_raw_logits, val_labels = evaluate_clean_binary(model, val_clean_loader)
    optimal_temp = calibrate_temperature(val_raw_logits, val_labels)
    model.set_temperature(optimal_temp)
    val_post_metrics, _, _ = evaluate_clean_binary(model, val_clean_loader)
    print(
        f"Temperature calibration on val: T={optimal_temp:.4f} | "
        f"val_ece {val_pre_metrics['ece']:.4f} -> {val_post_metrics['ece']:.4f}"
    )

    # Export FP32 ONNX opset 17 & verify with onnxruntime
    onnx_filename = "imacheck-lite-v1.0.0.onnx"
    onnx_path = args.output_dir / onnx_filename
    export_info = export_verified_onnx(model, onnx_path, opset=17)

    sha256 = compute_sha256(onnx_path)
    size_bytes = get_file_size_bytes(onnx_path)
    size_mb = round(size_bytes / (1024.0 * 1024.0), 3)

    # Evaluate the EXACT exported ONNX binary via onnxruntime on held-out OpenFake test split
    test_metrics = evaluate_onnx_on_heldout(onnx_path, test_clean_loader, test_domain_loader)
    print("\n=== HELD-OUT OPENFAKE TEST METRICS (verified via ONNX Runtime) ===")
    print(json.dumps(test_metrics, indent=2))
    print(
        f"\nExported ONNX: {onnx_path} | size={size_bytes:,} bytes ({size_mb} MB) | sha256={sha256}"
    )
    print(
        f"ONNX ops ({len(export_info['op_types'])}): {export_info['op_types']}"
    )
    print(
        f"PyTorch vs ORT max abs diff: ai={export_info['max_diff_ai']:.2e}, "
        f"mt={export_info['max_diff_mt']:.2e}, emb={export_info['max_diff_emb']:.2e}"
    )

    # Write real SHA-256 manifest.json to public/models/manifest.json
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    released_at_ms = int(time.time() * 1000)

    metrics_payload = {
        "accuracy": test_metrics["accuracy"],
        "auroc": test_metrics["auroc"],
        "f1": test_metrics["f1"],
        "media_type_accuracy": test_metrics["media_type_accuracy"],
        "real_specificity": test_metrics["real_specificity"],
        "fake_recall": test_metrics["fake_recall"],
        "fpr": test_metrics["fpr"],
        "ece": test_metrics["ece"],
        "avg_inference_ms_cpu": test_metrics["avg_inference_ms_per_image"],
        "test_samples": len(test_samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "calibrated_temperature": optimal_temp,
        "dataset": "ComplexDataLab/OpenFake (core) + ImaCheck domain augmentations",
    }

    lite_entry = {
        "id": "imacheck_lite_v1_0_0",
        "version": "1.0.0",
        "tier": "lite",
        "sequenceNumber": 1,
        "architecture": "mobilenet_v3_small-multihead-fp32-onnx",
        "sizeBytes": size_bytes,
        "sha256": sha256,
        "downloadUrl": f"/models/{onnx_filename}",
        "opsetVersion": 17,
        "input": {
            "name": "input",
            "shape": [1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE],
            "dtype": "float32",
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "outputs": {
            "ai_logit": [1, 1],
            "media_type_logits": [1, len(MEDIA_TYPES)],
            "embedding": [1, EMBEDDING_DIM],
        },
        "mediaTypes": list(MEDIA_TYPES),
        "metrics": metrics_payload,
        "includedSubmissionCount": 0,
        "revokedSubmissionIds": [],
        "isActive": True,
        "releaseNotes": (
            "Real MobileNetV3-Small multi-head ONNX checkpoint fine-tuned on ComplexDataLab/OpenFake "
            "(core) with social compression, screenshot UI, meme text, stylized/3D art, and camera-of-screen "
            "domain augmentations. Verified in ONNX Runtime CPU (opset 17, FP32, WASM/Node/Android compatible)."
        ),
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
    }

    standard_entry = {
        **lite_entry,
        "id": "imacheck_standard_v1_0_0",
        "tier": "standard",
        "releaseNotes": (
            "Points to verified MobileNetV3-Small v1.0.0 ONNX checkpoint until larger GPU-distilled "
            "ConvNeXt-Tiny checkpoint is published."
        ),
    }

    manifest = {
        "manifestVersion": 1,
        "version": "1.0.0",
        "sequenceNumber": 1,
        "tier": "lite",
        "downloadUrl": f"/models/{onnx_filename}",
        "sizeBytes": size_bytes,
        "sha256": sha256,
        "architecture": "mobilenet_v3_small-multihead-fp32-onnx",
        "opsetVersion": 17,
        "input": lite_entry["input"],
        "outputs": lite_entry["outputs"],
        "mediaTypes": list(MEDIA_TYPES),
        "metrics": metrics_payload,
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
        "lite": lite_entry,
        "standard": standard_entry,
        "models": {
            "lite": lite_entry,
            "standard": standard_entry,
        },
    }

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote real SHA-256 manifest to {manifest_path}")
    print(f"Total pipeline wall time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
