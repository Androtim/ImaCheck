#!/usr/bin/env python3
"""Reproducible CPU training, evaluation, regression gating, and ONNX export for ImaCheck Lite v1.1.0.

Upgrades over v1.0.0:
  - ~3x larger balanced OpenFake (`core`) dataset: 2,400 train + 300 val calibration + 300 strictly held-out test
  - Stronger pretrained `mobilenet_v3_large` backbone (960-dim) paired with a Multi-Scale High-Pass
    Forensic Residual CNN (`x - AvgPool3x3(x)` + `x - AvgPool5x5(x)`, Avg+Max pooling) using pure
    opset-17 ONNX ops (100% compatible with onnxruntime-node, onnxruntime-web WASM, and Android ORT)
  - 2-stage training (frozen backbone head warmup -> upper-50% backbone + full forensic branch fine-tuning)
    with differential LRs, cosine schedule, label smoothing, JPEG/domain augmentations, and EMA weights
  - Strict Regression Gate: promotes `imacheck-lite-v1.1.0.onnx` to `public/models/manifest.json`
    (`version: "1.1.0"`, `sequenceNumber: 2`) ONLY if it beats `v1.0.0` (`test_auroc > 0.8033`,
    `test_accuracy > 0.735`, `media_type_accuracy >= 0.95`, `size <= 18 MB`, ORT verified).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import io
import json
import random
import shutil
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

# Promotion gate thresholds (must strictly beat v1.0.0)
V1_0_0_TEST_ACCURACY = 0.735
V1_0_0_TEST_AUROC = 0.8033
MIN_MEDIA_TYPE_ACCURACY = 0.95
MAX_MODEL_SIZE_BYTES = 18 * 1024 * 1024  # 18 MB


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

    low_w = max(48, w // 3)
    low_h = max(48, h // 3)
    smoothed = img.resize((low_w, low_h), resample=Image.Resampling.BILINEAR).resize(
        (w, h), resample=Image.Resampling.BICUBIC
    )
    arr = np.asarray(smoothed, dtype=np.float32) / 255.0

    levels = float(rng.integers(5, 8))
    quant = np.round(arr * levels) / levels
    gray = np.mean(quant, axis=-1, keepdims=True)
    sat = float(rng.uniform(1.35, 1.75))
    quant = np.clip(gray + (quant - gray) * sat, 0.0, 1.0)

    gx = np.abs(np.diff(gray[:, :, 0], axis=1, prepend=gray[:, :1, 0]))
    gy = np.abs(np.diff(gray[:, :, 0], axis=0, prepend=gray[:1, :, 0]))
    edge_mag = np.sqrt(gx * gx + gy * gy)
    edge_mask = np.clip((edge_mag - 0.06) * 5.0, 0.0, 1.0)

    stylized = np.clip(quant * (1.0 - 0.8 * edge_mask[:, :, None]), 0.0, 1.0)
    out = Image.fromarray((stylized * 255.0).astype(np.uint8), mode="RGB")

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
                return []
            resp.raise_for_status()
        except requests.RequestException:
            if attempt == 3:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def _download_and_cache_image(
    args: tuple[dict[str, Any], Path, Path | None, str, int],
) -> CachedSample | None:
    row, cache_dir, legacy_cache_dir, split, cache_size = args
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

    # Reuse existing file in primary or legacy v1.0 cache!
    if out_path.exists() and out_path.stat().st_size > 100:
        return CachedSample(sample_id, out_path, label, generator, split, sha)

    if legacy_cache_dir is not None:
        legacy_path = legacy_cache_dir / split / f"{sample_id}.png"
        if legacy_path.exists() and legacy_path.stat().st_size > 100:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy_path, out_path)
            return CachedSample(sample_id, out_path, label, generator, split, sha)

    url = img_info["src"]
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=25)
            if resp.status_code == 200 and resp.content:
                with Image.open(io.BytesIO(resp.content)) as im:
                    im_sq = center_crop_resize(im, cache_size)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    im_sq.save(out_path, format="PNG")
                return CachedSample(sample_id, out_path, label, generator, split, sha)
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
    legacy_cache_dir: Path | None = None,
    exclude_shas: set[str] | None = None,
    cache_size: int = 256,
    max_workers: int = 8,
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
    session.headers.update({"User-Agent": "ImaCheck-ML-Trainer/1.1"})

    real_rows: list[dict[str, Any]] = []
    fake_rows: list[dict[str, Any]] = []
    seen_shas = set(exclude_set)

    # Seed from legacy v1.0 index if present (guarantees superset / apples-to-apples test overlap)
    if legacy_cache_dir is not None:
        legacy_globs = sorted(legacy_cache_dir.glob(f"{split}_index_*.json"), reverse=True)
        for lg in legacy_globs[:1]:
            for entry in json.loads(lg.read_text(encoding="utf-8")):
                sha = entry["sha256"]
                p = Path(entry["path"])
                if sha in seen_shas or not p.exists():
                    continue
                seen_shas.add(sha)
                fake_row = {
                    "label": "fake" if int(entry["label"]) == 1 else "real",
                    "model": entry["generator"],
                    "image_sha256": sha,
                    "row_id": entry["sample_id"],
                    "image": {"src": "cached"},
                }
                if int(entry["label"]) == 0:
                    real_rows.append(fake_row)
                else:
                    fake_rows.append(fake_row)
            print(
                f"[OpenFake] Pre-seeded {len(real_rows)} real + {len(fake_rows)} fake "
                f"from legacy cache {lg.name}"
            )

    needed = int(target_per_class * 1.12) + 12
    fetched_pages = 0
    for offset in offsets:
        if len(real_rows) >= needed and len(fake_rows) >= needed:
            break
        rows = _fetch_rows_page(session, split=split, offset=offset, length=100)
        if not rows:
            continue
        fetched_pages += 1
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
        f"[OpenFake] Split='{split}': {len(real_rows)} real + {len(fake_rows)} fake candidates "
        f"({fetched_pages} API pages fetched). Downloading/copying with {max_workers} threads..."
    )

    # Interleave candidates so both classes finish together
    candidate_rows: list[dict[str, Any]] = []
    max_len = max(len(real_rows), len(fake_rows))
    for i in range(max_len):
        if i < len(real_rows):
            candidate_rows.append(real_rows[i])
        if i < len(fake_rows):
            candidate_rows.append(fake_rows[i])

    tasks = [(row, cache_dir, legacy_cache_dir, split, cache_size) for row in candidate_rows]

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
        f"(top sources/generators: {gen_counts.most_common(10)})"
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
        self.color_jitter = T.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10)
        self.to_tensor_norm = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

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

        if roll < 0.66:
            img = self.train_crop(img)
            if float(rng.random()) < 0.25:
                img = self.color_jitter(img)
            if float(rng.random()) < 0.38:
                img = apply_social_media_compression(
                    img, rng=rng, min_passes=1, max_passes=2, jpeg_quality_range=(42, 92)
                )
            media_type = MEDIA_TYPE_TO_INDEX["photo"]
        elif roll < 0.745:
            img = self.train_crop(img)
            img = synthesize_screenshot_frame(img, rng=rng)
            media_type = MEDIA_TYPE_TO_INDEX["screenshot_ui"]
        elif roll < 0.83:
            img = self.train_crop(img)
            img = synthesize_meme_overlay(img, rng=rng)
            media_type = MEDIA_TYPE_TO_INDEX["meme_text"]
        elif roll < 0.915:
            img = self.train_crop(img)
            img = synthesize_art_3d_game_style(img, rng=rng)
            ai_mask = 0.0
            media_type = MEDIA_TYPE_TO_INDEX["art_3d_game"]
        else:
            img = self.train_crop(img)
            img = simulate_camera_of_screen(img, rng=rng)
            media_type = MEDIA_TYPE_TO_INDEX["photo_of_screen"]

        return self.to_tensor_norm(img), float(sample.label), ai_mask, media_type


class ImaCheckLiteV11Net(nn.Module):
    """Pretrained MobileNetV3-Large + Multi-Scale High-Pass Forensic Residual Multi-Head Detector.

    Combines:
      1. Pretrained ImageNet `mobilenet_v3_large` backbone (960-dim semantic & texture features)
      2. Multi-Scale High-Pass Forensic Residual branch:
         `hp3 = x - AvgPool3x3(x)` + `hp5 = x - AvgPool5x5(x)` -> 6-channel residual CNN
         with dual GlobalAvgPool + GlobalMaxPool (256-dim -> 128-dim forensic vector)
         capturing both global micro-noise statistics and localized synthesis anomalies.

    ONNX Contract (opset 17, pure standard ops — WASM/Node/Android compatible):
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
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_large(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        backbone_dim = 960

        # Parameter-free multi-scale local low-pass filters for high-pass residual extraction
        self.lowpass3 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.lowpass5 = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)

        # Compact 4-layer forensic residual CNN (~88K params, fast CPU & standard ONNX ops)
        self.forensic_conv = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.forensic_avg = nn.AdaptiveAvgPool2d(1)
        self.forensic_max = nn.AdaptiveMaxPool2d(1)
        self.forensic_proj = nn.Sequential(
            nn.Linear(192, 128),
            nn.Hardswish(inplace=True),
        )

        fused_dim = backbone_dim + 128  # 1088
        self.embedding_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.ai_head = nn.Linear(embedding_dim, 1)
        self.media_type_head = nn.Linear(embedding_dim, num_media_types)
        self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))
        self.frozen_prefix_len: int = 0

    def set_temperature(self, temp: float) -> None:
        clamped = max(0.25, min(5.0, float(temp)))
        self.temperature.fill_(clamped)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and self.frozen_prefix_len > 0:
            with torch.no_grad():
                h = x
                for i in range(self.frozen_prefix_len):
                    h = self.features[i](h)
            for i in range(self.frozen_prefix_len, len(self.features)):
                h = self.features[i](h)
            feat = self.avgpool(h)
        else:
            feat = self.features(x)
            feat = self.avgpool(feat)
        feat = torch.flatten(feat, 1)

        # Multi-scale high-pass local pixel residuals (3x3 fine + 5x5 mid-scale)
        hp3 = x - self.lowpass3(x)
        hp5 = x - self.lowpass5(x)
        hp = torch.cat([hp3, hp5], dim=1)
        fmap = self.forensic_conv(hp)
        f_avg = torch.flatten(self.forensic_avg(fmap), 1)
        f_max = torch.flatten(self.forensic_max(fmap), 1)
        forensic = self.forensic_proj(torch.cat([f_avg, f_max], dim=1))

        fused = torch.cat([feat, forensic], dim=1)
        proj = self.embedding_proj(fused)

        norm = torch.sqrt(torch.sum(proj * proj, dim=-1, keepdim=True) + 1e-12)
        embedding = proj / norm

        ai_logit = self.ai_head(proj) / self.temperature
        media_type_logits = self.media_type_head(proj)
        return ai_logit, media_type_logits, embedding


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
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

    real_mask = labels == 0
    fake_mask = labels == 1
    tn = int(np.sum((preds == 0) & real_mask))
    fp = int(np.sum((preds == 1) & real_mask))
    tp = int(np.sum((preds == 1) & fake_mask))
    fn = int(np.sum((preds == 0) & fake_mask))

    metrics = {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "auroc": round(float(roc_auc_score(labels, probs)), 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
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


def calibrate_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """2-parameter Platt calibration `(logits + bias_shift) / temp` minimizing val NLL."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)

    log_temp = nn.Parameter(torch.zeros(1))
    bias_shift = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp, bias_shift], lr=0.1, max_iter=100)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.35, max=4.5)
        scaled = (logits_t + bias_shift) / temp
        loss = F.binary_cross_entropy_with_logits(scaled, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    final_temp = float(torch.exp(log_temp).clamp(min=0.35, max=4.5).item())
    final_bias = float(bias_shift.clamp(min=-2.0, max=2.0).item())
    return round(final_temp, 4), round(final_bias, 4)


def export_verified_onnx(
    model: ImaCheckLiteV11Net,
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
        f"PyTorch vs ORT mismatch: ai={max_diff_ai}, mt={max_diff_mt}, emb={max_diff_emb}"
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
    """Run an exported ONNX binary via onnxruntime on held-out OpenFake test split."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    latencies_ms: list[float] = []

    # Warmup single image
    warmup_x = np.zeros((1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE), dtype=np.float32)
    sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": warmup_x})

    # Measure true single-image latency on 20 single frames
    single_latencies: list[float] = []
    for x, y_ai, _mask, _y_mt in clean_loader:
        x_np = x.numpy()
        if len(single_latencies) < 20:
            for j in range(min(x_np.shape[0], 20 - len(single_latencies))):
                t0 = time.perf_counter()
                sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x_np[j : j + 1]})
                single_latencies.append((time.perf_counter() - t0) * 1000.0)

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
        "avg_inference_ms_batch_per_image": round(float(np.mean(latencies_ms)), 2),
        "avg_inference_ms_single": round(float(np.mean(single_latencies)), 2),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "test_samples": int(len(labels)),
    }


def _build_train_offsets() -> list[int]:
    """Generate diverse spaced OpenFake train offsets (multiple contiguous blocks across 0..180k)."""
    anchors = [
        0, 6000, 12000, 24000, 30000, 36000, 42000, 48000, 54000,
        60000, 72000, 84000, 90000, 96000, 102000, 108000,
        132000, 144000, 156000, 168000, 180000,
    ]
    offsets: list[int] = []
    # Sweep 4 pages (400 rows) per anchor, interleaved by page depth so we sample broadly first
    for step in (0, 100, 200, 300):
        for a in anchors:
            offsets.append(a + step)
    return offsets


def _build_test_offsets() -> list[int]:
    anchors = [0, 8000, 16000, 24000, 32000, 42000, 50000, 60000]
    offsets: list[int] = []
    for step in (0, 100, 200):
        for a in anchors:
            offsets.append(a + step)
    return offsets


def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.96) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                ema_state[k].mul_(decay).add_(v.detach().cpu(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v.detach().cpu())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, gate, and export ImaCheck Lite v1.1.0 ONNX model."
    )
    parser.add_argument("--train-per-class", type=int, default=1350, help="Balanced train+val images per class (default 1350 -> 2400 train + 300 val)")
    parser.add_argument("--test-per-class", type=int, default=150, help="Balanced held-out test images per class (default 150 -> 300 test)")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Stage-1 frozen backbone epochs")
    parser.add_argument("--finetune-epochs", type=int, default=7, help="Stage-2 upper-50% unfrozen epochs")
    parser.add_argument("--batch-size", type=int, default=48, help="Training batch size")
    parser.add_argument("--unfreeze-from", type=int, default=9, help="Unfreeze MobileNetV3-Large features[unfreeze_from:] in Stage 2 (9 of 17 = upper ~50% blocks)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch/cache OpenFake images and exit")
    parser.add_argument("--resume", action="store_true", help="Resume training from saved checkpoint in cache-dir")
    parser.add_argument("--stop-after-epoch", type=int, default=0, help="Stop cleanly after this epoch number (0 = run all + export)")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ML_ROOT / ".cache" / "openfake_v1_1",
        help="Gitignored cache directory for v1.1.0 OpenFake PNGs",
    )
    parser.add_argument(
        "--legacy-cache-dir",
        type=Path,
        default=ML_ROOT / "cache" / "openfake_lite",
        help="Existing v1.0.0 OpenFake cache directory to reuse PNGs from",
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

    print("=== ImaCheck Lite v1.1.0: Upgraded OpenFake Training, Gating & ONNX Export ===")
    print(f"CPU threads: {torch.get_num_threads()} | PyTorch {torch.__version__} | ORT {ort.__version__}")

    legacy_dir = args.legacy_cache_dir if args.legacy_cache_dir.exists() else None
    train_val_samples = fetch_openfake_balanced_split(
        split="train",
        target_per_class=args.train_per_class,
        offsets=_build_train_offsets(),
        cache_dir=args.cache_dir,
        legacy_cache_dir=legacy_dir,
        max_workers=8,
    )
    train_shas = {s.sha256 for s in train_val_samples}

    test_samples = fetch_openfake_balanced_split(
        split="test",
        target_per_class=args.test_per_class,
        offsets=_build_test_offsets(),
        cache_dir=args.cache_dir,
        legacy_cache_dir=legacy_dir,
        exclude_shas=train_shas,
        max_workers=8,
    )

    if args.fetch_only:
        print(f"Fetch-only complete in {time.time() - t_start:.1f}s.")
        return

    rng_split = np.random.default_rng(args.seed)
    reals = [s for s in train_val_samples if s.label == 0]
    fakes = [s for s in train_val_samples if s.label == 1]
    rng_split.shuffle(reals)
    rng_split.shuffle(fakes)

    val_per_class = 150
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
        procedural_art_count=96,
        seed=args.seed,
    )
    val_clean_ds = OpenFakeMultiHeadDataset(val_samples, mode="eval_clean", seed=args.seed)
    val_domain_ds = OpenFakeMultiHeadDataset(val_samples, mode="eval_domain", seed=args.seed + 100)
    test_clean_ds = OpenFakeMultiHeadDataset(test_samples, mode="eval_clean", seed=args.seed)
    test_domain_ds = OpenFakeMultiHeadDataset(test_samples, mode="eval_domain", seed=args.seed + 200)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_clean_loader = DataLoader(val_clean_ds, batch_size=64, shuffle=False, num_workers=0)
    val_domain_loader = DataLoader(val_domain_ds, batch_size=64, shuffle=False, num_workers=0)
    test_clean_loader = DataLoader(test_clean_ds, batch_size=64, shuffle=False, num_workers=0)
    test_domain_loader = DataLoader(test_domain_ds, batch_size=64, shuffle=False, num_workers=0)

    model = ImaCheckLiteV11Net(
        embedding_dim=EMBEDDING_DIM,
        num_media_types=len(MEDIA_TYPES),
        dropout=0.25,
        pretrained=True,
    )

    n_blocks = len(model.features)
    unfreeze_idx = max(0, min(n_blocks - 1, args.unfreeze_from))
    frozen_backbone_params = [p for idx in range(unfreeze_idx) for p in model.features[idx].parameters()]
    upper_backbone_params = [p for idx in range(unfreeze_idx, n_blocks) for p in model.features[idx].parameters()]
    forensic_and_head_params = (
        list(model.forensic_conv.parameters())
        + list(model.forensic_proj.parameters())
        + list(model.embedding_proj.parameters())
        + list(model.ai_head.parameters())
        + list(model.media_type_head.parameters())
    )

    total_params = sum(p.numel() for p in model.parameters())
    upper_p_count = sum(p.numel() for p in upper_backbone_params)
    head_p_count = sum(p.numel() for p in forensic_and_head_params)
    print(
        f"Model: MobileNetV3-Large + MultiScale HighPass Forensic | total_params={total_params:,} "
        f"(upper_backbone[{unfreeze_idx}:{n_blocks}]={upper_p_count:,}, forensic+heads={head_p_count:,})"
    )

    for p in frozen_backbone_params:
        p.requires_grad = False

    ckpt_path = args.cache_dir / "v1_1_train_checkpoint.pt"
    total_epochs = args.warmup_epochs + args.finetune_epochs

    s1_opt = torch.optim.AdamW(forensic_and_head_params, lr=1.5e-3, weight_decay=1e-2)
    s1_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        s1_opt, T_max=max(1, args.warmup_epochs), eta_min=3e-4
    )
    s2_opt = torch.optim.AdamW(
        [
            {"params": upper_backbone_params, "lr": 1.8e-4, "weight_decay": 1.5e-2},
            {"params": forensic_and_head_params, "lr": 1.0e-3, "weight_decay": 1.5e-2},
        ]
    )
    s2_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        s2_opt, T_max=max(1, args.finetune_epochs), eta_min=1.5e-5
    )

    start_epoch = 1
    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    ema_state: dict[str, torch.Tensor] | None = None

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        s1_opt.load_state_dict(ckpt["s1_opt"])
        s1_sched.load_state_dict(ckpt["s1_sched"])
        s2_opt.load_state_dict(ckpt["s2_opt"])
        s2_sched.load_state_dict(ckpt["s2_sched"])
        start_epoch = int(ckpt["completed_epoch"]) + 1
        best_score = float(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        best_state = ckpt["best_state"]
        ema_state = ckpt["ema_state"]
        print(
            f"[Resume] Loaded checkpoint from {ckpt_path} "
            f"(completed_epoch={start_epoch - 1}, best_epoch={best_epoch}, best_score={best_score:.4f})"
        )

    ema_model = copy.deepcopy(model)

    def _save_ckpt(completed_epoch: int) -> None:
        torch.save(
            {
                "completed_epoch": completed_epoch,
                "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "s1_opt": s1_opt.state_dict(),
                "s1_sched": s1_sched.state_dict(),
                "s2_opt": s2_opt.state_dict(),
                "s2_sched": s2_sched.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "ema_state": ema_state,
            },
            ckpt_path,
        )

    # Unified epoch loop across Stage 1 (frozen backbone) and Stage 2 (upper-50% unfrozen + EMA)
    for epoch in range(start_epoch, total_epochs + 1):
        ep_t0 = time.time()
        in_stage1 = epoch <= args.warmup_epochs

        if in_stage1:
            for p in upper_backbone_params:
                p.requires_grad = False
            for p in forensic_and_head_params:
                p.requires_grad = True
            model.frozen_prefix_len = n_blocks
            model.train()
            model.features.eval()
            active_opt = s1_opt
            active_sched = s1_sched
            clip_params = forensic_and_head_params
            mt_weight = 0.40
        else:
            for p in upper_backbone_params:
                p.requires_grad = True
            for p in forensic_and_head_params:
                p.requires_grad = True
            model.frozen_prefix_len = unfreeze_idx
            model.train()
            for idx in range(unfreeze_idx):
                model.features[idx].eval()
            if ema_state is None:
                ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            active_opt = s2_opt
            active_sched = s2_sched
            clip_params = upper_backbone_params + forensic_and_head_params
            mt_weight = 0.35

        loss_sum = 0.0
        steps = 0
        for x, y_ai, ai_mask, y_mt in train_loader:
            active_opt.zero_grad(set_to_none=True)
            ai_logit, mt_logits, _emb = model(x)

            y_ai_f = y_ai.float()
            y_smooth = y_ai_f * 0.95 + 0.025  # label smoothing 0.05
            bce_per_sample = F.binary_cross_entropy_with_logits(
                ai_logit.squeeze(-1), y_smooth, reduction="none"
            )
            mask_f = ai_mask.float()
            ai_loss = (bce_per_sample * mask_f).sum() / mask_f.sum().clamp(min=1.0)
            mt_loss = F.cross_entropy(mt_logits, y_mt.long(), label_smoothing=0.05)

            loss = ai_loss + mt_weight * mt_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=2.0)
            active_opt.step()

            if not in_stage1 and ema_state is not None:
                update_ema(ema_state, model, decay=0.95)

            loss_sum += float(loss.item())
            steps += 1

        active_sched.step()

        model.frozen_prefix_len = 0
        val_metrics, _, _ = evaluate_clean_binary(model, val_clean_loader)
        val_mt_acc, _ = evaluate_media_type(model, val_domain_loader)
        composite = 0.85 * val_metrics["auroc"] + 0.15 * val_mt_acc

        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if in_stage1:
            print(
                f"Epoch {epoch:02d}/{total_epochs:02d} [S1-frozen] ({time.time() - ep_t0:.1f}s) | "
                f"loss={loss_sum/max(1, steps):.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} val_auroc={val_metrics['auroc']:.4f} "
                f"val_f1={val_metrics['f1']:.4f} val_mt_acc={val_mt_acc:.4f}"
            )
        else:
            assert ema_state is not None
            ema_model.load_state_dict(ema_state)
            ema_metrics, _, _ = evaluate_clean_binary(ema_model, val_clean_loader)
            # Only compute EMA domain mt_acc if EMA AUROC is competitive (saves ~12s/epoch)
            ema_mt_acc = val_mt_acc
            if ema_metrics["auroc"] >= val_metrics["auroc"] - 0.005 or epoch == total_epochs:
                ema_mt_acc, _ = evaluate_media_type(ema_model, val_domain_loader)
            ema_composite = 0.85 * ema_metrics["auroc"] + 0.15 * ema_mt_acc
            if ema_composite > best_score:
                best_score = ema_composite
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
            print(
                f"Epoch {epoch:02d}/{total_epochs:02d} [S2-upper ] ({time.time() - ep_t0:.1f}s) | "
                f"loss={loss_sum/max(1, steps):.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} val_auroc={val_metrics['auroc']:.4f} mt={val_mt_acc:.4f} | "
                f"EMA acc={ema_metrics['accuracy']:.4f} auroc={ema_metrics['auroc']:.4f} mt={ema_mt_acc:.4f}"
            )

        _save_ckpt(epoch)

        if args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch and epoch < total_epochs:
            print(
                f"[Checkpoint] Saved cleanly after epoch {epoch}/{total_epochs} "
                f"({time.time() - t_start:.1f}s). Re-run with --resume to continue."
            )
            return

    assert best_state is not None
    model.load_state_dict(best_state)
    model.frozen_prefix_len = 0
    print(f"Selected best checkpoint from epoch {best_epoch} (val composite={best_score:.4f})")

    # Post-hoc Platt calibration (temperature + bias shift) strictly on validation split
    model.set_temperature(1.0)
    val_pre, val_raw_logits, val_labels = evaluate_clean_binary(model, val_clean_loader)
    optimal_temp, bias_shift = calibrate_platt(val_raw_logits, val_labels)
    with torch.no_grad():
        model.ai_head.bias.add_(bias_shift)
    model.set_temperature(optimal_temp)
    val_post, _, _ = evaluate_clean_binary(model, val_clean_loader)
    print(
        f"Platt calibration on val (N={len(val_samples)}): T={optimal_temp:.4f}, bias_shift={bias_shift:+.4f} | "
        f"val_acc {val_pre['accuracy']:.4f} -> {val_post['accuracy']:.4f}, "
        f"val_ece {val_pre['ece']:.4f} -> {val_post['ece']:.4f}"
    )

    # Export candidate FP32 ONNX opset 17 & verify parity
    candidate_onnx = args.cache_dir / "candidate-imacheck-lite-v1.1.0.onnx"
    export_info = export_verified_onnx(model, candidate_onnx, opset=17)
    cand_size = get_file_size_bytes(candidate_onnx)
    cand_sha = compute_sha256(candidate_onnx)
    cand_mb = round(cand_size / (1024.0 * 1024.0), 3)

    # Evaluate candidate v1.1.0 via ONNX Runtime on strictly held-out OpenFake test split (N=300)
    v11_test = evaluate_onnx_on_heldout(candidate_onnx, test_clean_loader, test_domain_loader)

    # Also evaluate existing v1.0.0 on the EXACT same held-out test split (N=300) for apples-to-apples comparison
    v10_path = args.output_dir / "imacheck-lite-v1.0.0.onnx"
    v10_same_split = None
    if v10_path.exists():
        v10_same_split = evaluate_onnx_on_heldout(v10_path, test_clean_loader, test_domain_loader)

    print("\n=== APPLES-TO-APPLES HELD-OUT OPENFAKE TEST COMPARISON (ONNX Runtime) ===")
    if v10_same_split is not None:
        print(f"v1.0.0 on N={v10_same_split['test_samples']} test: {json.dumps(v10_same_split, indent=2)}")
    print(f"v1.1.0 on N={v11_test['test_samples']} test: {json.dumps(v11_test, indent=2)}")
    print(
        f"Candidate ONNX: size={cand_size:,} bytes ({cand_mb} MB) | sha256={cand_sha}\n"
        f"ONNX ops ({len(export_info['op_types'])}): {export_info['op_types']}\n"
        f"PyTorch vs ORT max abs diff: ai={export_info['max_diff_ai']:.2e}, "
        f"mt={export_info['max_diff_mt']:.2e}, emb={export_info['max_diff_emb']:.2e}"
    )

    # --- STRICT REGRESSION GATE ---
    gate_checks = {
        "auroc_beats_v1_0_0_reported": v11_test["auroc"] > V1_0_0_TEST_AUROC,
        "accuracy_beats_v1_0_0_reported": v11_test["accuracy"] > V1_0_0_TEST_ACCURACY,
        "media_type_gte_0_95": v11_test["media_type_accuracy"] >= MIN_MEDIA_TYPE_ACCURACY,
        "size_lte_18mb": cand_size <= MAX_MODEL_SIZE_BYTES,
    }
    if v10_same_split is not None:
        gate_checks["auroc_beats_v1_0_0_same_split"] = v11_test["auroc"] > v10_same_split["auroc"]
        gate_checks["accuracy_beats_v1_0_0_same_split"] = v11_test["accuracy"] > v10_same_split["accuracy"]

    print("\n=== STRICT REGRESSION GATE ===")
    print(json.dumps(gate_checks, indent=2))
    gate_passed = all(gate_checks.values())

    if not gate_passed:
        print(
            "\n[GATE FAILED] Keeping v1.0.0 active in public/models/manifest.json. "
            f"Candidate left at {candidate_onnx} for diagnostics."
        )
        print(f"Total pipeline wall time: {time.time() - t_start:.1f}s")
        sys.exit(2)

    # Promote v1.1.0 to public/models/imacheck-lite-v1.1.0.onnx & update manifest.json
    onnx_filename = "imacheck-lite-v1.1.0.onnx"
    final_onnx_path = args.output_dir / onnx_filename
    shutil.copy2(candidate_onnx, final_onnx_path)
    final_sha = compute_sha256(final_onnx_path)
    final_size = get_file_size_bytes(final_onnx_path)
    assert final_sha == cand_sha and final_size == cand_size

    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    released_at_ms = int(time.time() * 1000)

    metrics_payload = {
        "accuracy": v11_test["accuracy"],
        "auroc": v11_test["auroc"],
        "f1": v11_test["f1"],
        "media_type_accuracy": v11_test["media_type_accuracy"],
        "real_specificity": v11_test["real_specificity"],
        "fake_recall": v11_test["fake_recall"],
        "fpr": v11_test["fpr"],
        "ece": v11_test["ece"],
        "avg_inference_ms_cpu": v11_test["avg_inference_ms_single"],
        "avg_inference_ms_batch_cpu": v11_test["avg_inference_ms_batch_per_image"],
        "test_samples": len(test_samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "calibrated_temperature": optimal_temp,
        "dataset": "ComplexDataLab/OpenFake (core) + ImaCheck domain augmentations",
    }

    lite_entry = {
        "id": "imacheck_lite_v1_1_0",
        "version": "1.1.0",
        "tier": "lite",
        "sequenceNumber": 2,
        "architecture": "mobilenet_v3_large-multiscale-highpass-multihead-fp32-onnx",
        "sizeBytes": final_size,
        "sha256": final_sha,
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
            "Upgraded MobileNetV3-Large + Multi-Scale High-Pass Forensic Residual (3x3 + 5x5) multi-head "
            "ONNX checkpoint trained on 2,400 balanced ComplexDataLab/OpenFake (core) images + 300 val "
            "calibration images with realistic social JPEG/WebP, screenshot UI, meme text, stylized/3D art, "
            "and camera-of-screen augmentations. Passed strict regression gate over v1.0.0 on 300 strictly "
            "held-out OpenFake test images (opset 17, FP32, WASM/Node/Android compatible)."
        ),
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
    }

    standard_entry = {
        **lite_entry,
        "id": "imacheck_standard_v1_1_0",
        "tier": "standard",
        "releaseNotes": (
            "Points to verified MobileNetV3-Large + Multi-Scale High-Pass v1.1.0 ONNX checkpoint "
            "until larger GPU-distilled ConvNeXt-Tiny checkpoint is published."
        ),
    }

    manifest = {
        "manifestVersion": 1,
        "version": "1.1.0",
        "sequenceNumber": 2,
        "tier": "lite",
        "downloadUrl": f"/models/{onnx_filename}",
        "sizeBytes": final_size,
        "sha256": final_sha,
        "architecture": lite_entry["architecture"],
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
    print(f"\n[GATE PASSED] Promoted {final_onnx_path} and updated {manifest_path}")
    print(f"Total pipeline wall time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
