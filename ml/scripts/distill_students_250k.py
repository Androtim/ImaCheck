#!/usr/bin/env python3
"""ImaCheck v2.1.0 — 250,000-Image Two-Phase Turbo Student Distillation Pipeline (1x NVIDIA L4).

Boosts offline on-device students (`Lite` MobileNetV3-Large ~13.5 MB FP32 and `Standard`
ConvNeXt-Tiny ~34.5 MB INT8) on 250,000 deduplicated OpenFake images + approved user feedback
without modifying the already-0.9994 AUROC Cloud Teacher.

Pipeline Overview (~1.5-2.5 hours total on 1x NVIDIA L4 24GB):
  0. Fail-Fast Preflight (<10s): blocks `torch_xla`, validates `spawn` DataLoader + BF16 + GCS write.
  1. Exact Apples-to-Apples Eval Set: restores `gs://<bucket>/datasets/openfake_50k_v2.tar` (~29s)
     preserving the exact same 2,000 held-out test images (1,000 Core + 1,000 Reddit) and 2,000 val
     images as v2.0.0, plus its 50,000 deduplicated train pool. Hashes all splits BEFORE streaming
     so zero test/val images can ever leak.
  2. Fast 6-Thread OpenFake Streaming (+200,000 train images -> 250,000 balanced total, <15 GB disk):
     downloads 1 Parquet shard at a time via HF Tree API, decodes 256x256 JPEGs across 6 threads,
     and immediately deletes each ~5 GB raw Parquet shard in `finally:`. Mixes in approved /
     auto_approved Firestore+GCS user submissions (`submissions/{id}.jpg`, excluding `denied` and
     `revoked_gdpr`) oversampled x8.
  3. Phase 1 — Turbo Teacher Soft-Target Pre-Computation (ONCE in BF16, ~6-8 min for 250k):
     loads frozen SwinV2-Base + merged textgraphics LoRA, warms up 3-head linear heads (1 epoch on
     50k cache, ~60s), calibrates on val, verifies Core & Reddit AUROC, caches soft targets
     (`ai_logit [N,1]`, `media_type_logits [N,5]`, `embedding [N,64]`) into a single `.npz` (~70 MB),
     and frees Teacher completely from GPU VRAM.
  4. Phase 2 — Fast 8-Epoch Student Distillation (`batch_size=128`, BF16, `OneCycleLR`, `spawn`):
     applies heavy real-world social/screen augmentations (double JPEG/WebP quality 45..92,
     downscale-upscale resize, mild Gaussian blur, color/contrast jitter, random 1:1 crop vs center
     crop, phone-of-screen moire/glare, UI screenshot chrome, meme overlays, 3D/game art).
     Trains Standard (ConvNeXt-Tiny) -> Platt calibrate -> INT8 ONNX (~34.5 MB), then Lite
     (MobileNetV3-Large) -> Platt calibrate -> FP32 ONNX (~13.5 MB).
  5. Strict Apples-to-Apples Gate & Self-Contained `v2.1.0` GCS Promotion:
     verifies Lite pooled AUROC > 0.8956, Standard pooled AUROC > 0.9085, Real Spec >= 91%.
     Copies existing `v2.0.0/imacheck-teacher-v2.0.0-int8.onnx` into `v2.1.0/` for self-containment,
     uploads ONNX binaries, `eval_report.json`, and `manifest.json`, and updates `latest.json` ONLY
     if the promotion gate passes!

Supports `--dry-run` for fast local CPU smoke/unit testing without GPU, GCS, or Firestore.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import importlib.abc
import importlib.util
import io
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Battle-tested L4 Preflight Guard: Block `torch_xla` BEFORE importing torch
# ---------------------------------------------------------------------------
os.environ.setdefault("USE_TORCH_XLA", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


class _BlockTorchXLAFinder(importlib.abc.MetaPathFinder):
    """Hide preinstalled Vertex `torch_xla` so main & spawned workers never abort on PJRT_DEVICE."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "torch_xla" or fullname.startswith("torch_xla."):
            return None
        return self._inner.find_spec(fullname, path, target)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _install_torch_xla_guard() -> None:
    if not any(isinstance(f, _BlockTorchXLAFinder) for f in sys.meta_path):
        sys.meta_path = [_BlockTorchXLAFinder(f) for f in sys.meta_path]


_install_torch_xla_guard()

_SCRIPT_DIR = Path(__file__).resolve().parent
_ML_ROOT = _SCRIPT_DIR.parent
for _candidate in (str(_ML_ROOT), str(_SCRIPT_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

import numpy as np
import onnx
import onnxruntime as ort
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision import transforms as T

from imacheck_ml.config import MEDIA_TYPE_TO_INDEX, MEDIA_TYPES
from imacheck_ml.data.augmentations import (
    apply_social_media_compression,
    simulate_camera_of_screen,
    synthesize_meme_overlay,
    synthesize_screenshot_frame,
)

try:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]
except ImportError:
    pq = None  # type: ignore[assignment]

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None  # type: ignore[assignment]

try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
except ImportError:
    QuantType = None  # type: ignore[assignment]
    quantize_dynamic = None  # type: ignore[assignment]

try:
    from google.cloud import storage as gcs_storage  # type: ignore[import-not-found]
except ImportError:
    gcs_storage = None  # type: ignore[assignment]

try:
    from google.cloud import firestore as gcp_firestore  # type: ignore[import-not-found]
except ImportError:
    gcp_firestore = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Baselines (v2.0.0 -> v2.1.0)
# ---------------------------------------------------------------------------

RELEASE_VERSION = "2.1.0"
RELEASE_SEQUENCE_NUMBER = 4

DEFAULT_GCS_BUCKET = "imacheck-models-gen-lang-client-0686305779"
DEFAULT_FIRESTORE_DB = "imacheck-db"
DEFAULT_DATASET_CACHE_REL = "datasets/openfake_50k_v2.tar"
DEFAULT_150K_CACHE_REL = "datasets/openfake_150k_v2.tar"
DEFAULT_TARGETS_CACHE_REL = "datasets/teacher_targets_150k_v2.npz"
V2_0_TEACHER_BLOB = "v2.0.0/imacheck-teacher-v2.0.0-int8.onnx"
V2_0_MANIFEST_BLOB = "v2.0.0/manifest.json"

OPENFAKE_REPO_ID = "ComplexDataLab/OpenFake"
HF_TEACHER_BASE_ID = "bendavidsteel/openfake-swinv2-base"
HF_TEACHER_LORA_ID = "bendavidsteel/openfake-swinv2-base-textgraphics-lora"
TIMM_TEACHER_FALLBACK_ID = "swinv2_base_window16_256"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TEACHER_INPUT_SIZE = 256
STUDENT_INPUT_SIZE = 224
EMBEDDING_DIM = 64

MAX_LITE_SIZE_BYTES = 18 * 1024 * 1024
MAX_STANDARD_SIZE_BYTES = 40 * 1024 * 1024

# Strict v2.0.0 baselines that v2.1.0 students MUST beat
V2_0_LITE_AUROC_BASELINE = 0.8956
V2_0_STANDARD_AUROC_BASELINE = 0.9085
MIN_REAL_SPECIFICITY = 0.91

APPROVED_STATUSES = frozenset({"approved", "auto_approved"})
EXCLUDED_STATUSES = frozenset({"denied", "revoked_gdpr"})


# ---------------------------------------------------------------------------
# General Utilities & GCS Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_file_size_bytes(file_path: Path) -> int:
    return file_path.stat().st_size


def center_crop_resize(img: Image.Image, size: int) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    crop = min(w, h)
    left = (w - crop) // 2
    top = (h - crop) // 2
    return rgb.crop((left, top, left + crop, top + crop)).resize(
        (size, size), resample=Image.Resampling.BILINEAR
    )


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    without = uri[len("gs://") :]
    parts = without.split("/", 1)
    return parts[0], (parts[1].strip("/") if len(parts) > 1 else "")


def gcs_object_exists(uri: str) -> bool:
    if not uri:
        return False
    if uri.startswith("gs://"):
        bucket_name, blob_name = _parse_gcs_uri(uri)
        if not blob_name:
            return False
        if gcs_storage is not None:
            return bool(gcs_storage.Client().bucket(bucket_name).blob(blob_name).exists())
        if shutil.which("gcloud"):
            res = subprocess.run(
                ["gcloud", "storage", "ls", uri],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return res.returncode == 0
        return False
    return Path(uri).is_file()


def gcs_download(source_uri: str, local_path: Path) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if source_uri.startswith("gs://"):
        bucket_name, blob_name = _parse_gcs_uri(source_uri)
        if gcs_storage is not None:
            gcs_storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(
                str(local_path), timeout=900
            )
            print(f"[GCS] Downloaded {source_uri} ({local_path.stat().st_size:,} B) -> {local_path}")
            return local_path
        if shutil.which("gcloud"):
            subprocess.run(["gcloud", "storage", "cp", source_uri, str(local_path)], check=True)
            return local_path
        raise RuntimeError(f"Cannot download {source_uri}: google-cloud-storage & gcloud unavailable.")
    src = Path(source_uri)
    if src.resolve() != local_path.resolve():
        shutil.copy2(src, local_path)
    return local_path


def gcs_upload(local_path: Path, target_uri: str) -> str:
    if not local_path.exists():
        raise FileNotFoundError(f"Missing artifact for upload: {local_path}")
    if target_uri.startswith("gs://"):
        bucket_name, blob_name = _parse_gcs_uri(target_uri)
        if gcs_storage is not None:
            gcs_storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(
                str(local_path), timeout=900
            )
            print(f"[GCS] Uploaded {local_path.name} ({local_path.stat().st_size:,} B) -> {target_uri}")
            return target_uri
        if shutil.which("gcloud"):
            subprocess.run(["gcloud", "storage", "cp", str(local_path), target_uri], check=True)
            return target_uri
        raise RuntimeError(f"Cannot upload {target_uri}: google-cloud-storage & gcloud unavailable.")
    dst = Path(target_uri)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if local_path.resolve() != dst.resolve():
        shutil.copy2(local_path, dst)
    return str(dst)


def gcs_copy_blob(bucket_name: str, src_blob: str, dst_blob: str) -> bool:
    """Server-side copy inside the same GCS bucket so v2.1.0/ stays self-contained."""
    if gcs_storage is not None:
        client = gcs_storage.Client()
        bucket = client.bucket(bucket_name)
        src = bucket.blob(src_blob)
        if not src.exists():
            return False
        bucket.copy_blob(src, bucket, dst_blob)
        print(f"[GCS] Server-side copied gs://{bucket_name}/{src_blob} -> gs://{bucket_name}/{dst_blob}")
        return True
    if shutil.which("gcloud"):
        src_uri = f"gs://{bucket_name}/{src_blob}"
        dst_uri = f"gs://{bucket_name}/{dst_blob}"
        res = subprocess.run(["gcloud", "storage", "cp", src_uri, dst_uri], check=False)
        return res.returncode == 0
    return False


def gcs_read_json(uri: str, default: Any = None) -> Any:
    if not gcs_object_exists(uri):
        return default
    tmp = Path("/tmp/_imacheck_distill250k_read.json")
    try:
        gcs_download(uri, tmp)
        return json.loads(tmp.read_text(encoding="utf-8"))
    finally:
        tmp.unlink(missing_ok=True)


def gcs_write_json(payload: Any, target_uri: str, local_staging: Path) -> str:
    local_staging.parent.mkdir(parents=True, exist_ok=True)
    local_staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return gcs_upload(local_staging, target_uri)


# ---------------------------------------------------------------------------
# Fail-Fast 10s Preflight (No XLA + Spawn DataLoader + BF16 + GCS Write)
# ---------------------------------------------------------------------------

class _PreflightDummyDataset(Dataset):
    def __init__(self, count: int = 16) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        gen = torch.Generator().manual_seed(idx + 31)
        return torch.randn(3, 64, 64, generator=gen), float(idx % 2)


def _make_spawn_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int = 4,
) -> DataLoader:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = bool(persistent_workers)
        kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
    return DataLoader(dataset, **kwargs)


def run_preflight_check(
    device: torch.device,
    use_bf16: bool,
    num_workers: int,
    gcs_output_prefix: str,
    work_dir: Path,
    dry_run: bool = False,
) -> None:
    t0 = time.time()
    print(f"[Preflight] Starting fail-fast check (device={device}, bf16={use_bf16}, workers={num_workers})...")
    if "torch_xla" in sys.modules or importlib.util.find_spec("torch_xla") is not None:
        raise RuntimeError("FATAL: `torch_xla` detected despite import guard.")

    loader = _make_spawn_dataloader(
        _PreflightDummyDataset(16),
        batch_size=4,
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
    )
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    seen = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = F.binary_cross_entropy_with_logits(net(x).squeeze(-1), y)
        loss.backward()
        opt.step()
        seen += 1
        if seen >= 2:
            break
    assert seen == 2
    del net, opt, loader
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    if gcs_output_prefix and not dry_run:
        gcs_write_json(
            {
                "ok": True,
                "version": RELEASE_VERSION,
                "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "device": str(device),
                "bf16": bool(use_bf16),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "torch": torch.__version__,
                "ort": ort.__version__,
            },
            f"{gcs_output_prefix.rstrip('/')}/preflight.json",
            work_dir / "preflight.json",
        )
    print(f"[Preflight] ALL CHECKS PASSED in {time.time() - t0:.2f}s.")


# ---------------------------------------------------------------------------
# Heavy Real-World Social Media / Phone-of-Screen / UI / Art Augmentations
# ---------------------------------------------------------------------------

def apply_real_world_social_degradation(
    image: Image.Image,
    rng: np.random.Generator,
    double_recompress_prob: float = 0.70,
    blur_prob: float = 0.30,
) -> Image.Image:
    """Real-world social media degradation: double JPEG/WebP (q=45..92), resize roundtrip, mild blur."""
    img = image.convert("RGB")
    passes = 2 if float(rng.random()) < double_recompress_prob else 1
    img = apply_social_media_compression(
        img,
        rng=rng,
        min_passes=passes,
        max_passes=passes,
        jpeg_quality_range=(45, 92),
        webp_quality_range=(45, 92),
        downscale_ratio_range=(0.55, 0.96),
    )
    if float(rng.random()) < blur_prob:
        radius = float(rng.uniform(0.3, 1.1))
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return img


def synthesize_art_3d_game_style(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Fast vectorized cel-shaded / vector illustration / game-HUD stylization."""
    img = image.convert("RGB")
    w, h = img.size
    smoothed = img.resize((max(48, w // 3), max(48, h // 3)), resample=Image.Resampling.BILINEAR).resize(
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
    edge_mask = np.clip((np.sqrt(gx * gx + gy * gy) - 0.06) * 5.0, 0.0, 1.0)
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
    return out


def synthesize_procedural_3d_render(size: int, rng: np.random.Generator) -> Image.Image:
    """Procedural 3D CG Phong-shaded scene for `art_3d_game` class."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    top_col = rng.uniform(0.08, 0.85, size=3).astype(np.float32)
    bot_col = rng.uniform(0.05, 0.75, size=3).astype(np.float32)
    bg = top_col[None, None, :] * (1.0 - yy[:, :, None]) + bot_col[None, None, :] * yy[:, :, None]
    light = np.array(
        [float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.8, -0.2)), 0.75], dtype=np.float32
    )
    light = light / (np.linalg.norm(light) + 1e-8)
    for _ in range(int(rng.integers(2, 5))):
        cx, cy, rad = float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.11, 0.28))
        dx, dy = (xx - cx) / rad, (yy - cy) / rad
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
    return Image.fromarray(np.clip(bg * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def apply_domain_student_augmentation(
    image: Image.Image,
    image_size: int,
    rng: np.random.Generator,
    is_feedback: bool = False,
    feedback_media_type: int = 0,
) -> tuple[Image.Image, float, int, bool]:
    """Fast real-world social/screen/UI/meme/art augmentations (~3-4x faster CPU throughput).

    Applies expensive PIL JPEG/WebP recompression + resize roundtrip + synthetic screen moire
    probabilistically (~p=0.25) while keeping flip/crop/jitter lightweight on every batch.
    Returns `(augmented_pil, ai_loss_mask, media_type_index, is_clean_photo)`.
    """
    img = image.convert("RGB")
    if is_feedback:
        if float(rng.random()) < 0.5:
            img = center_crop_resize(img, image_size)
        else:
            w, h = img.size
            scale = float(rng.uniform(0.80, 1.0))
            cw, ch = max(32, int(w * scale)), max(32, int(h * scale))
            x0 = int(rng.integers(0, max(1, w - cw + 1)))
            y0 = int(rng.integers(0, max(1, h - ch + 1)))
            img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((image_size, image_size), Image.Resampling.BILINEAR)
        if float(rng.random()) < 0.50:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if float(rng.random()) < 0.25:
            img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.35, blur_prob=0.20)
        return img, 1.0, feedback_media_type, (feedback_media_type == MEDIA_TYPE_TO_INDEX["photo"])

    roll = float(rng.random())
    if roll < 0.78:
        # Fast photo path: random 1:1 native crop vs center crop + flip, probabilistic social compression (p=0.25)
        if float(rng.random()) < 0.55:
            w, h = img.size
            side = max(32, int(min(w, h) * float(rng.uniform(0.78, 1.0))))
            x0 = int(rng.integers(0, max(1, w - side + 1)))
            y0 = int(rng.integers(0, max(1, h - side + 1)))
            img = img.crop((x0, y0, x0 + side, y0 + side)).resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
        else:
            img = center_crop_resize(img, image_size)
        if float(rng.random()) < 0.50:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if float(rng.random()) < 0.25:
            img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.35, blur_prob=0.20)
        return img, 1.0, MEDIA_TYPE_TO_INDEX["photo"], True

    if roll < 0.84:
        img = center_crop_resize(img, image_size)
        img = synthesize_screenshot_frame(img, rng=rng)
        if float(rng.random()) < 0.20:
            img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.25, blur_prob=0.10)
        return img, 1.0, MEDIA_TYPE_TO_INDEX["screenshot_ui"], False

    if roll < 0.90:
        img = center_crop_resize(img, image_size)
        img = synthesize_meme_overlay(img, rng=rng)
        if float(rng.random()) < 0.20:
            img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.25, blur_prob=0.10)
        return img, 1.0, MEDIA_TYPE_TO_INDEX["meme_text"], False

    if roll < 0.95:
        img = center_crop_resize(img, image_size)
        img = synthesize_art_3d_game_style(img, rng=rng)
        return img, 0.0, MEDIA_TYPE_TO_INDEX["art_3d_game"], False

    # Phone-of-screen moire / RGB subpixel / specular glare / keystone warp
    img = center_crop_resize(img, image_size)
    img = simulate_camera_of_screen(img, rng=rng)
    if float(rng.random()) < 0.15:
        img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.20, blur_prob=0.10)
    return img, 1.0, MEDIA_TYPE_TO_INDEX["photo_of_screen"], False


# ---------------------------------------------------------------------------
# Dataset Records, 50k Tarball Restore, Zero-Leakage +200k Parquet Streaming
# ---------------------------------------------------------------------------

@dataclass
class DistillSampleRecord:
    sample_id: str
    path: Path
    label: int  # 0 = real, 1 = fake
    generator: str
    domain: str  # "core" | "reddit" | "feedback"
    sha256: str
    media_type: int = 0
    is_feedback: bool = False


def restore_50k_base_tarball(
    cache_uri: str,
    work_dir: Path,
    dataset_dir: Path,
) -> tuple[
    list[DistillSampleRecord],
    list[DistillSampleRecord],
    list[DistillSampleRecord],
    list[DistillSampleRecord],
    set[str],
]:
    """Restore exact v2.0.0 50k tarball and hash ALL splits so zero test/val leakage can occur."""
    t0 = time.time()
    tar_local = work_dir / "openfake_50k_v2.tar"
    try:
        print(f"[DataCache] Downloading & extracting {cache_uri}...")
        gcs_download(cache_uri, tar_local)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, mode="r:") as tf:
            tf.extractall(path=dataset_dir)
    finally:
        tar_local.unlink(missing_ok=True)

    raw = json.loads((dataset_dir / "records.json").read_text(encoding="utf-8"))

    def _convert(entries: Sequence[dict[str, Any]]) -> list[DistillSampleRecord]:
        return [
            DistillSampleRecord(
                sample_id=str(e["sample_id"]),
                path=dataset_dir / e["rel_path"],
                label=int(e["label"]),
                generator=str(e.get("generator", "unknown")),
                domain=str(e.get("domain", "core")),
                sha256=str(e.get("sha256", "")),
                media_type=0,
                is_feedback=False,
            )
            for e in entries
        ]

    train_recs = _convert(raw["train"])
    val_recs = _convert(raw["val"])
    core_test_recs = _convert(raw["core_test"])
    reddit_test_recs = _convert(raw["reddit_test"])

    # Populate global SHA-256 deduplication set from BOTH metadata hashes AND on-disk bytes
    # of val/test/train BEFORE streaming any new shards (zero test/val leakage guarantee!)
    seen_shas: set[str] = set()
    for split_name, recs in (
        ("core_test", core_test_recs),
        ("reddit_test", reddit_test_recs),
        ("val", val_recs),
        ("train", train_recs),
    ):
        for r in recs:
            if r.sha256:
                seen_shas.add(r.sha256)
            if r.path.exists():
                seen_shas.add(compute_sha256(r.path))
        print(f"[DataCache] Indexed & hashed {split_name}: {len(recs)} images")

    print(
        f"[DataCache] Restored 50k base + exact v2.0.0 eval sets in {time.time() - t0:.1f}s "
        f"(dedup SHA registry size: {len(seen_shas):,})"
    )
    return train_recs, val_recs, core_test_recs, reddit_test_recs, seen_shas


def list_hf_parquet_shards(subdir: str, hf_token: str | None = None) -> list[str]:
    url: str | None = f"https://huggingface.co/api/datasets/{OPENFAKE_REPO_ID}/tree/main/{subdir}"
    headers = {"User-Agent": "ImaCheck-Distill250k/2.1"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    shards: list[str] = []
    session = requests.Session()
    while url:
        resp = session.get(url, headers=headers, timeout=60)
        resp.raise_for_status()
        for item in resp.json():
            p = str(item.get("path", ""))
            if p.endswith(".parquet"):
                shards.append(p)
        next_url = None
        for part in resp.headers.get("Link", "").split(","):
            if 'rel="next"' in part:
                seg = part.split(";")[0].strip()
                if seg.startswith("<") and seg.endswith(">"):
                    next_url = seg[1:-1]
        url = next_url
    shards.sort()
    return shards


def _extract_image_bytes(raw_img: Any) -> bytes | None:
    if isinstance(raw_img, dict):
        b = raw_img.get("bytes")
        return bytes(b) if b is not None else None
    if isinstance(raw_img, (bytes, bytearray)):
        return bytes(raw_img)
    return None


def _parse_label(raw_label: Any) -> int | None:
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) != 0 else 0
    if isinstance(raw_label, str):
        tok = raw_label.strip().lower()
        if tok in ("real", "authentic", "human", "0", "false"):
            return 0
        if tok in ("fake", "ai", "ai_generated", "synthetic", "generated", "1", "true"):
            return 1
    return None


def _decode_and_save_jpeg_task(
    task: tuple[str, Path, bytes, int, str, str, str, int, int],
) -> tuple[DistillSampleRecord | None, str]:
    sample_id, dst, img_bytes, lbl, gen, domain, sha, image_size, jpeg_quality = task
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im_sq = center_crop_resize(im, image_size)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im_sq.save(dst, format="JPEG", quality=jpeg_quality, subsampling="4:2:0")
        return DistillSampleRecord(sample_id, dst, lbl, gen, domain, sha), sha
    except Exception:
        return None, sha


def stream_additional_openfake_train(
    existing_train: list[DistillSampleRecord],
    target_total_train: int,
    seen_shas: set[str],
    out_dir: Path,
    shard_tmp_dir: Path,
    seed: int = 42,
    hf_token: str | None = None,
    decode_workers: int = 6,
    jpeg_quality: int = 88,
) -> list[DistillSampleRecord]:
    """Stream additional deduplicated balanced OpenFake shards until `target_total_train` is reached."""
    existing_reals = sum(1 for r in existing_train if r.label == 0)
    existing_fakes = sum(1 for r in existing_train if r.label == 1)
    target_per_class = target_total_train // 2
    need_real = max(0, target_per_class - existing_reals)
    need_fake = max(0, target_per_class - existing_fakes)

    if need_real == 0 and need_fake == 0:
        print(f"[Stream250k] Existing train pool already meets target ({len(existing_train):,}).")
        return existing_train[:target_total_train]

    if pq is None or hf_hub_download is None:
        raise ImportError("pyarrow and huggingface_hub are required to stream additional OpenFake shards.")

    core_shards = [p for p in list_hf_parquet_shards("core", hf_token=hf_token) if "/train-" in p]
    rng = random.Random(seed + 210)
    rng.shuffle(core_shards)
    print(
        f"[Stream250k] Streaming +{need_real:,} real / +{need_fake:,} fake across "
        f"{len(core_shards)} core/train shards (target={target_total_train:,})..."
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = shard_tmp_dir / "_hf_cache"
    new_reals: list[DistillSampleRecord] = []
    new_fakes: list[DistillSampleRecord] = []

    # Cap per shard so we sample broadly across many Parquet shards & generator families
    max_per_shard = max(6000, (max(need_real, need_fake) // max(1, min(20, len(core_shards)))) + 500)

    with concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for shard_idx, rel_shard in enumerate(core_shards):
            if len(new_reals) >= need_real and len(new_fakes) >= need_fake:
                break

            t0 = time.time()
            shard_tmp_dir.mkdir(parents=True, exist_ok=True)
            hf_cache_dir.mkdir(parents=True, exist_ok=True)
            local_shard: Path | None = None
            try:
                print(
                    f"[Stream250k] Shard {shard_idx + 1}/{len(core_shards)}: {rel_shard} "
                    f"(new real={len(new_reals):,}/{need_real:,}, new fake={len(new_fakes):,}/{need_fake:,})"
                )
                local_shard = Path(
                    hf_hub_download(
                        repo_id=OPENFAKE_REPO_ID,
                        repo_type="dataset",
                        filename=rel_shard,
                        cache_dir=str(hf_cache_dir),
                        token=hf_token,
                    )
                )
                pf = pq.ParquetFile(str(local_shard))
                avail = set(pf.schema_arrow.names)
                cols = [c for c in ("image", "label", "model", "image_sha256") if c in avail]
                shard_r, shard_f = 0, 0

                for batch in pf.iter_batches(batch_size=256, columns=cols):
                    if len(new_reals) >= need_real and len(new_fakes) >= need_fake:
                        break
                    if shard_r >= max_per_shard and shard_f >= max_per_shard:
                        break

                    rem_r = min(need_real - len(new_reals), max_per_shard - shard_r)
                    rem_f = min(need_fake - len(new_fakes), max_per_shard - shard_f)
                    tasks: list[tuple[str, Path, bytes, int, str, str, str, int, int]] = []
                    qr, qf = 0, 0

                    for row in batch.to_pylist():
                        if qr >= rem_r and qf >= rem_f:
                            break
                        lbl = _parse_label(row.get("label"))
                        if lbl is None:
                            continue
                        if lbl == 0 and qr >= rem_r:
                            continue
                        if lbl == 1 and qf >= rem_f:
                            continue
                        img_bytes = _extract_image_bytes(row.get("image"))
                        if not img_bytes:
                            continue
                        sha = str(row.get("image_sha256") or "").strip() or hashlib.sha256(img_bytes).hexdigest()
                        if sha in seen_shas:
                            continue
                        seen_shas.add(sha)
                        sid = f"train250k_{sha[:16]}"
                        dst = out_dir / sid[-2:] / f"{sid}.jpg"
                        gen = str(row.get("model") or ("real" if lbl == 0 else "unknown_ai"))
                        tasks.append((sid, dst, img_bytes, lbl, gen, "core", sha, TEACHER_INPUT_SIZE, jpeg_quality))
                        if lbl == 0:
                            qr += 1
                        else:
                            qf += 1

                    if not tasks:
                        continue
                    for rec, sha in pool.map(_decode_and_save_jpeg_task, tasks):
                        if rec is None:
                            seen_shas.discard(sha)
                            continue
                        if rec.label == 0:
                            new_reals.append(rec)
                            shard_r += 1
                        else:
                            new_fakes.append(rec)
                            shard_f += 1

                print(
                    f"[Stream250k] +{shard_r:,} real / +{shard_f:,} fake from {rel_shard} in {time.time() - t0:.1f}s"
                )
            finally:
                # Immediately delete ~5 GB raw Parquet shard + HF blob cache (< 15 GB disk budget)
                if local_shard is not None and local_shard.exists():
                    try:
                        if local_shard.is_symlink():
                            blob = local_shard.resolve()
                            local_shard.unlink(missing_ok=True)
                            blob.unlink(missing_ok=True)
                        else:
                            local_shard.unlink(missing_ok=True)
                    except OSError:
                        pass
                shutil.rmtree(hf_cache_dir, ignore_errors=True)
                gc.collect()

    all_reals = [r for r in existing_train if r.label == 0] + new_reals
    all_fakes = [r for r in existing_train if r.label == 1] + new_fakes
    n_pairs = min(len(all_reals), len(all_fakes), target_per_class)
    combined: list[DistillSampleRecord] = []
    for r_s, f_s in zip(all_reals[:n_pairs], all_fakes[:n_pairs]):
        combined.append(r_s)
        combined.append(f_s)

    print(
        f"[Stream250k] Final balanced OpenFake train pool: {len(combined):,} images "
        f"({n_pairs:,} real / {n_pairs:,} fake). Top generators: "
        f"{Counter(s.generator for s in combined).most_common(8)}"
    )
    return combined


def fetch_approved_firestore_submissions(
    firestore_db: str,
    bucket_name: str,
    feedback_dir: Path,
    seen_shas: set[str],
) -> tuple[list[DistillSampleRecord], list[str]]:
    """Fetch approved/auto_approved submissions from Firestore+GCS, excluding denied/revoked_gdpr."""
    if gcp_firestore is None:
        print("[Firestore] google-cloud-firestore not installed; continuing with 0 feedback samples.")
        return [], []

    feedback_dir.mkdir(parents=True, exist_ok=True)
    db = gcp_firestore.Client(database=firestore_db)
    approved_docs: list[tuple[str, dict[str, Any], int, int]] = []
    revoked_ids: set[str] = set()

    for snap in db.collection("submissions").stream():
        sid = str(snap.id)
        data = snap.to_dict() or {}
        status = str(data.get("status", "")).strip().lower()
        if status in EXCLUDED_STATUSES or bool(data.get("gdprRevoked", False)):
            revoked_ids.add(sid)
            continue
        if status not in APPROVED_STATUSES:
            continue
        lbl = _parse_label(data.get("verifiedLabel", data.get("userLabel", data.get("label"))))
        if lbl is None:
            continue
        mt_name = str(data.get("mediaType", data.get("media_type", "photo"))).strip().lower()
        mt_idx = MEDIA_TYPE_TO_INDEX.get(mt_name, 0)
        approved_docs.append((sid, data, lbl, mt_idx))

    samples: list[DistillSampleRecord] = []
    for sid, data, lbl, mt_idx in approved_docs:
        if sid in revoked_ids:
            continue
        rel = str(data.get("imageGcsPath", f"submissions/{sid}.jpg")).lstrip("/")
        uri = rel if rel.startswith("gs://") else f"gs://{bucket_name}/{rel}"
        local_jpg = feedback_dir / f"{sid}.jpg"
        try:
            if not gcs_object_exists(uri):
                continue
            gcs_download(uri, local_jpg)
            sha = compute_sha256(local_jpg)
            if sha in seen_shas:
                local_jpg.unlink(missing_ok=True)
                continue
            with Image.open(local_jpg) as im:
                im.verify()
            seen_shas.add(sha)
            samples.append(
                DistillSampleRecord(
                    sample_id=sid,
                    path=local_jpg,
                    label=lbl,
                    generator="user_feedback",
                    domain="feedback",
                    sha256=sha,
                    media_type=mt_idx,
                    is_feedback=True,
                )
            )
        except Exception as exc:
            print(f"[Firestore] Skipping submission {sid}: {exc}")
            local_jpg.unlink(missing_ok=True)

    print(
        f"[Firestore] Loaded {len(samples)} approved user submissions "
        f"(will oversample x8) | Excluded {len(revoked_ids)} denied/revoked_gdpr IDs."
    )
    return samples, sorted(revoked_ids)


def prepare_dry_run_datasets(
    dataset_dir: Path, seed: int
) -> tuple[
    list[DistillSampleRecord],
    list[DistillSampleRecord],
    list[DistillSampleRecord],
    list[DistillSampleRecord],
]:
    rng = np.random.default_rng(seed)

    def _make(name: str, domain: str, n_per_class: int) -> list[DistillSampleRecord]:
        out: list[DistillSampleRecord] = []
        d = dataset_dir / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(2 * n_per_class):
            lbl = i % 2
            base = 85 if lbl == 0 else 170
            arr = np.clip(rng.normal(base, 35.0, size=(256, 256, 3)), 0, 255).astype(np.uint8)
            p = d / f"{name}_{i:03d}.jpg"
            Image.fromarray(arr, mode="RGB").save(p, format="JPEG", quality=88)
            sha = compute_sha256(p)
            out.append(DistillSampleRecord(f"{name}_{i:03d}", p, lbl, "real" if lbl == 0 else "dry_ai", domain, sha))
        return out

    return (
        _make("train", "core", 12),
        _make("val", "core", 4),
        _make("core_test", "core", 4),
        _make("reddit_test", "reddit", 4),
    )


# ---------------------------------------------------------------------------
# Datasets: Teacher Cache Dataset & Student Cached-Target Distillation Dataset
# ---------------------------------------------------------------------------

class CleanImageDataset(Dataset):
    """Clean 256x256 dataset for Teacher warmup, soft-target caching, and held-out eval."""

    def __init__(
        self,
        records: Sequence[DistillSampleRecord],
        mode: str = "clean",  # "clean" | "domain_eval"
        image_size: int = TEACHER_INPUT_SIZE,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.mode = mode
        self.image_size = image_size
        self.seed = seed
        self.to_tensor_norm = T.Compose(
            [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, int, int]:
        rec = self.records[idx]
        with Image.open(rec.path) as im:
            img = im.convert("RGB")
        if img.size != (self.image_size, self.image_size):
            img = center_crop_resize(img, self.image_size)

        if self.mode == "domain_eval":
            rng = np.random.default_rng(self.seed + idx * 1009)
            target_mt = idx % len(MEDIA_TYPES)
            if target_mt == MEDIA_TYPE_TO_INDEX["photo"]:
                if float(rng.random()) < 0.45:
                    img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.35, blur_prob=0.15)
            elif target_mt == MEDIA_TYPE_TO_INDEX["screenshot_ui"]:
                img = synthesize_screenshot_frame(img, rng=rng)
            elif target_mt == MEDIA_TYPE_TO_INDEX["meme_text"]:
                img = synthesize_meme_overlay(img, rng=rng)
            elif target_mt == MEDIA_TYPE_TO_INDEX["art_3d_game"]:
                img = (
                    synthesize_art_3d_game_style(img, rng=rng)
                    if idx % 2 == 0
                    else synthesize_procedural_3d_render(self.image_size, rng=rng)
                )
            elif target_mt == MEDIA_TYPE_TO_INDEX["photo_of_screen"]:
                img = simulate_camera_of_screen(img, rng=rng)
            return self.to_tensor_norm(img), float(rec.label), target_mt, idx

        return self.to_tensor_norm(img), float(rec.label), rec.media_type, idx


class CachedTargetStudentDataset(Dataset):
    """High-throughput Student distillation dataset using zero-copy mmap `.npy` Teacher soft targets."""

    def __init__(
        self,
        unique_records: Sequence[DistillSampleRecord],
        sample_indices: Sequence[int],
        ai_logit_npy: Path,
        mt_logit_npy: Path,
        embedding_npy: Path,
        image_size: int = STUDENT_INPUT_SIZE,
        procedural_art_ratio: float = 0.015,
    ) -> None:
        self.unique_records = list(unique_records)
        self.sample_indices = list(sample_indices)
        self.ai_logit_npy = Path(ai_logit_npy)
        self.mt_logit_npy = Path(mt_logit_npy)
        self.embedding_npy = Path(embedding_npy)
        self._teacher_ai: np.ndarray | None = None
        self._teacher_mt: np.ndarray | None = None
        self._teacher_emb: np.ndarray | None = None
        self.image_size = image_size
        self.procedural_art_count = max(2, int(len(self.sample_indices) * procedural_art_ratio))
        self.color_jitter = T.ColorJitter(brightness=0.14, contrast=0.14, saturation=0.14, hue=0.02)
        self.to_tensor_norm = T.Compose(
            [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
        )

    def _ensure_mmaps(self) -> None:
        if self._teacher_ai is None:
            self._teacher_ai = np.load(self.ai_logit_npy, mmap_mode="r")
            self._teacher_mt = np.load(self.mt_logit_npy, mmap_mode="r")
            self._teacher_emb = np.load(self.embedding_npy, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.sample_indices) + self.procedural_art_count

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, float, float, int, float, torch.Tensor, torch.Tensor, float]:
        self._ensure_mmaps()
        assert self._teacher_ai is not None and self._teacher_mt is not None and self._teacher_emb is not None
        rng = np.random.default_rng()
        if idx >= len(self.sample_indices):
            img = synthesize_procedural_3d_render(self.image_size, rng=rng)
            if float(rng.random()) < 0.35:
                img = apply_real_world_social_degradation(img, rng=rng, double_recompress_prob=0.25, blur_prob=0.10)
            zero_mt = torch.zeros(len(MEDIA_TYPES), dtype=torch.float32)
            zero_emb = torch.zeros(EMBEDDING_DIM, dtype=torch.float32)
            return (
                self.to_tensor_norm(img),
                0.0,
                0.0,  # ai_mask = 0 (keep real-vs-AI boundary clean)
                MEDIA_TYPE_TO_INDEX["art_3d_game"],
                0.0,  # t_ai_logit
                zero_mt,
                zero_emb,
                0.0,  # kd_mask = 0 for procedural art
            )

        u_idx = self.sample_indices[idx]
        rec = self.unique_records[u_idx]
        with Image.open(rec.path) as im:
            img = im.convert("RGB")

        img, ai_mask, mt_idx, is_clean_photo = apply_domain_student_augmentation(
            img,
            image_size=self.image_size,
            rng=rng,
            is_feedback=rec.is_feedback,
            feedback_media_type=rec.media_type,
        )
        if is_clean_photo and float(rng.random()) < 0.35:
            img = self.color_jitter(img)

        t_ai = float(self._teacher_ai[u_idx, 0])
        t_mt = torch.from_numpy(np.array(self._teacher_mt[u_idx], dtype=np.float32, copy=True))
        t_emb = torch.from_numpy(np.array(self._teacher_emb[u_idx], dtype=np.float32, copy=True))
        kd_mask = 1.0 if ai_mask > 0.5 else 0.0
        return self.to_tensor_norm(img), float(rec.label), ai_mask, mt_idx, t_ai, t_mt, t_emb, kd_mask


# ---------------------------------------------------------------------------
# Frozen Teacher (Phase 1) & On-Device Students (Phase 2)
# ---------------------------------------------------------------------------

class FrozenTeacherSwinV2(nn.Module):
    """Frozen 88M SwinV2-Base + merged textgraphics LoRA Teacher for fast BF16 target caching."""

    def __init__(self, dry_run: bool = False, hf_token: str | None = None) -> None:
        super().__init__()
        self.mode = "hf_swinv2"
        self.backbone_source = HF_TEACHER_BASE_ID

        if dry_run:
            self.mode = "dry_run_conv"
            self.backbone_source = "dry_run_swinv2_stub"
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=4, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            feat_dim = 64
            self.classifier = nn.Linear(feat_dim, 2)
        else:
            loaded_hf = False
            try:
                from peft import PeftModel  # type: ignore[import-not-found]
                from transformers import AutoModelForImageClassification  # type: ignore[import-not-found]

                print(f"[Teacher] Loading HF SwinV2-Base: {HF_TEACHER_BASE_ID}")
                base = AutoModelForImageClassification.from_pretrained(HF_TEACHER_BASE_ID, token=hf_token)
                try:
                    base = PeftModel.from_pretrained(base, HF_TEACHER_LORA_ID, token=hf_token).merge_and_unload()
                    self.backbone_source = f"{HF_TEACHER_BASE_ID}+{HF_TEACHER_LORA_ID}"
                    print("[Teacher] Merged textgraphics LoRA adapter into SwinV2-Base.")
                except Exception as exc:
                    print(f"[Teacher] WARNING: LoRA merge skipped ({exc}); using base {HF_TEACHER_BASE_ID}.")
                self.swinv2 = base.swinv2
                self.classifier = base.classifier
                feat_dim = int(self.classifier.in_features)
                self.mode = "hf_swinv2"
                loaded_hf = True
            except Exception as exc:
                print(f"[Teacher] HF load failed ({exc}); falling back to timm {TIMM_TEACHER_FALLBACK_ID}.")

            if not loaded_hf:
                import timm  # type: ignore[import-not-found]

                self.backbone = timm.create_model(
                    TIMM_TEACHER_FALLBACK_ID, pretrained=True, num_classes=0, global_pool="avg"
                )
                feat_dim = int(self.backbone.num_features)
                self.classifier = nn.Linear(feat_dim, 2)
                self.mode = "timm_swinv2"
                self.backbone_source = f"timm:{TIMM_TEACHER_FALLBACK_ID}"

        self.feat_dim = feat_dim
        self.media_type_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Linear(256, len(MEDIA_TYPES)),
        )
        self.embedding_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, EMBEDDING_DIM),
            nn.LayerNorm(EMBEDDING_DIM),
        )
        self.ai_bias_shift = nn.Parameter(torch.zeros(1))
        self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))

    def set_temperature(self, temp: float) -> None:
        self.temperature.fill_(max(0.25, min(5.0, float(temp))))

    def freeze_backbone(self) -> None:
        mods = [self.swinv2, self.classifier] if self.mode == "hf_swinv2" else [self.backbone, self.classifier]
        for m in mods:
            for p in m.parameters():
                p.requires_grad_(False)

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.media_type_head.parameters()) + list(self.embedding_head.parameters()) + [self.ai_bias_shift]

    def _extract_pooled(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "hf_swinv2":
            out = self.swinv2(pixel_values=x, return_dict=False)
            return out[1] if len(out) > 1 and out[1] is not None else out[0].mean(dim=1)
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self._extract_pooled(x)
        cls_logits = self.classifier(pooled)
        ai_logit = ((cls_logits[:, 1:2] - cls_logits[:, 0:1]) + self.ai_bias_shift) / self.temperature
        mt_logits = self.media_type_head(pooled)
        emb_raw = self.embedding_head(pooled)
        emb = emb_raw / torch.sqrt(torch.sum(emb_raw * emb_raw, dim=-1, keepdim=True) + 1e-12)
        return ai_logit, mt_logits, emb


class MultiScaleHighPassForensicBranch(nn.Module):
    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.lowpass3 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.lowpass5 = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        self.conv = nn.Sequential(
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
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.proj = nn.Sequential(nn.Linear(192, out_dim), nn.Hardswish(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hp3 = x - self.lowpass3(x)
        hp5 = x - self.lowpass5(x)
        fmap = self.conv(torch.cat([hp3, hp5], dim=1))
        return self.proj(
            torch.cat([torch.flatten(self.avg(fmap), 1), torch.flatten(self.max(fmap), 1)], dim=1)
        )


class ImaCheckStudentNet(nn.Module):
    """Exact 3-head ONNX student (`lite`: MobileNetV3-Large ~13.5 MB, `standard`: ConvNeXt-Tiny ~34.5 MB INT8)."""

    def __init__(self, variant: str = "lite", pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        self.variant = variant
        if variant == "lite":
            w = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            backbone = tv_models.mobilenet_v3_large(weights=w)
            self.features, self.avgpool, backbone_dim = backbone.features, backbone.avgpool, 960
        elif variant == "standard":
            w = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            backbone = tv_models.convnext_tiny(weights=w)
            self.features, self.avgpool, backbone_dim = backbone.features, backbone.avgpool, 768
        else:
            raise ValueError(f"Unsupported student variant: {variant}")

        self.forensic = MultiScaleHighPassForensicBranch(out_dim=128)
        fused_dim = backbone_dim + 128
        self.embedding_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(256, EMBEDDING_DIM),
            nn.LayerNorm(EMBEDDING_DIM),
        )
        self.ai_head = nn.Linear(EMBEDDING_DIM, 1)
        self.media_type_head = nn.Linear(EMBEDDING_DIM, len(MEDIA_TYPES))
        self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))

    def set_temperature(self, temp: float) -> None:
        self.temperature.fill_(max(0.25, min(5.0, float(temp))))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = torch.flatten(self.avgpool(self.features(x)), 1)
        proj = self.embedding_proj(torch.cat([feat, self.forensic(x)], dim=1))
        embedding = proj / torch.sqrt(torch.sum(proj * proj, dim=-1, keepdim=True) + 1e-12)
        ai_logit = self.ai_head(proj) / self.temperature
        media_type_logits = self.media_type_head(proj)
        return ai_logit, media_type_logits, embedding


# ---------------------------------------------------------------------------
# Losses, Platt Calibration, Evaluation, ONNX Export & Promotion Gate
# ---------------------------------------------------------------------------

def binary_kd_kl_loss(
    student_logit: torch.Tensor, teacher_logit: torch.Tensor, temperature: float = 2.5
) -> torch.Tensor:
    zeros = torch.zeros_like(student_logit)
    s_2 = torch.stack([zeros, student_logit], dim=-1) / temperature
    t_2 = torch.stack([zeros, teacher_logit.detach()], dim=-1) / temperature
    return (
        F.kl_div(F.log_softmax(s_2, dim=-1), F.softmax(t_2, dim=-1), reduction="none").sum(dim=-1)
        * (temperature * temperature)
    )


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(labels[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
    preds = (probs >= 0.5).astype(np.int64)
    real_mask = labels == 0
    fake_mask = labels == 1
    tn = int(np.sum((preds == 0) & real_mask))
    fp = int(np.sum((preds == 1) & real_mask))
    tp = int(np.sum((preds == 1) & fake_mask))
    fn = int(np.sum((preds == 0) & fake_mask))
    auroc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.5
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "auroc": round(auroc, 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "real_specificity": round(float(tn / max(1, tn + fp)), 4),
        "fake_recall": round(float(tp / max(1, tp + fn)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "ece": round(compute_ece(probs, labels), 4),
    }


def calibrate_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    log_temp = nn.Parameter(torch.zeros(1))
    bias_shift = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp, bias_shift], lr=0.1, max_iter=100)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.35, max=4.5)
        loss = F.binary_cross_entropy_with_logits((logits_t + bias_shift) / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return (
        round(float(torch.exp(log_temp).clamp(min=0.35, max=4.5).item()), 4),
        round(float(bias_shift.clamp(min=-2.0, max=2.0).item()), 4),
    )


def export_verified_onnx(model: nn.Module, output_path: Path, input_size: int) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    sidecar = Path(str(output_path) + ".data")
    sidecar.unlink(missing_ok=True)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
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
    with torch.no_grad():
        try:
            torch.onnx.export(model_cpu, dummy, str(output_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model_cpu, dummy, str(output_path), **export_kwargs)

    if sidecar.exists():
        loaded = onnx.load(str(output_path), load_external_data=True)
        onnx.save_model(loaded, str(output_path), save_as_external_data=False)
        sidecar.unlink(missing_ok=True)

    onnx.checker.check_model(onnx.load(str(output_path)))
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    tx = torch.randn(2, 3, input_size, input_size, dtype=torch.float32)
    with torch.no_grad():
        pt_ai, pt_mt, pt_emb = model_cpu(tx)
    ort_ai, ort_mt, ort_emb = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": tx.numpy()})
    assert ort_ai.shape == (2, 1) and ort_mt.shape == (2, 5) and ort_emb.shape == (2, EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(ort_emb, axis=-1), 1.0, atol=1e-3)
    assert max(
        float(np.max(np.abs(pt_ai.numpy() - ort_ai))),
        float(np.max(np.abs(pt_mt.numpy() - ort_mt))),
        float(np.max(np.abs(pt_emb.numpy() - ort_emb))),
    ) < 5e-3
    return {
        "opset": 17,
        "size_bytes": get_file_size_bytes(output_path),
        "sha256": compute_sha256(output_path),
    }


def quantize_standard_int8_safe(fp32_path: Path, int8_path: Path, input_size: int) -> dict[str, Any] | None:
    if quantize_dynamic is None or QuantType is None:
        return None
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        dummy = np.random.randn(1, 3, input_size, input_size).astype(np.float32)
        ai_l, mt_l, emb = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": dummy})
        assert ai_l.shape == (1, 1) and mt_l.shape == (1, 5) and emb.shape == (1, EMBEDDING_DIM)
        assert np.all(np.isfinite(ai_l)) and np.all(np.isfinite(mt_l)) and np.all(np.isfinite(emb))
        return {
            "path": str(int8_path),
            "size_bytes": get_file_size_bytes(int8_path),
            "sha256": compute_sha256(int8_path),
        }
    except Exception as exc:
        print(f"[Quant] INT8 failed ({exc}); keeping FP32.")
        int8_path.unlink(missing_ok=True)
        return None


def evaluate_onnx_full_suite(
    onnx_path: Path,
    core_loader: DataLoader,
    reddit_loader: DataLoader,
    domain_loader: DataLoader,
    input_size: int,
) -> dict[str, Any]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": np.zeros((1, 3, input_size, input_size), dtype=np.float32)})

    def _run_bin(loader: DataLoader, measure: bool = False) -> tuple[np.ndarray, np.ndarray, list[float]]:
        ls, ys, ms = [], [], []
        for x, y_ai, _mt, _idx in loader:
            if x.shape[-1] != input_size:
                x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
            x_np = x.numpy()
            if measure and len(ms) < 12:
                for j in range(min(x_np.shape[0], 12 - len(ms))):
                    t0 = time.perf_counter()
                    sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x_np[j : j + 1]})
                    ms.append((time.perf_counter() - t0) * 1000.0)
            ai_l, _, _ = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x_np})
            ls.append(ai_l.reshape(-1))
            ys.append(y_ai.numpy())
        return np.concatenate(ls), np.concatenate(ys).astype(np.int64), ms

    core_l, core_y, single_ms = _run_bin(core_loader, measure=True)
    reddit_l, reddit_y, _ = _run_bin(reddit_loader, measure=False)
    pooled_m = compute_binary_metrics(np.concatenate([core_l, reddit_l]), np.concatenate([core_y, reddit_y]))
    core_m = compute_binary_metrics(core_l, core_y)
    reddit_m = compute_binary_metrics(reddit_l, reddit_y)

    mt_p, mt_y = [], []
    for x, _y, y_mt, _idx in domain_loader:
        if x.shape[-1] != input_size:
            x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
        _, mt_l, _ = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x.numpy()})
        mt_p.append(np.argmax(mt_l, axis=-1))
        mt_y.append(y_mt.numpy())
    mt_preds = np.concatenate(mt_p)
    mt_targets = np.concatenate(mt_y)
    mt_acc = round(float(np.mean(mt_preds == mt_targets)), 4)
    mt_per_class = {
        name: round(float(np.mean(mt_preds[mt_targets == i] == i)), 4)
        for i, name in enumerate(MEDIA_TYPES)
        if np.any(mt_targets == i)
    }

    return {
        "accuracy": pooled_m["accuracy"],
        "auroc": pooled_m["auroc"],
        "f1": pooled_m["f1"],
        "pooled_accuracy": pooled_m["accuracy"],
        "pooled_auroc": pooled_m["auroc"],
        "pooled_f1": pooled_m["f1"],
        "core_accuracy": core_m["accuracy"],
        "core_auroc": core_m["auroc"],
        "core_f1": core_m["f1"],
        "reddit_accuracy": reddit_m["accuracy"],
        "reddit_auroc": reddit_m["auroc"],
        "reddit_f1": reddit_m["f1"],
        "real_specificity": pooled_m["real_specificity"],
        "fake_recall": pooled_m["fake_recall"],
        "fpr": pooled_m["fpr"],
        "ece": pooled_m["ece"],
        "media_type_accuracy": mt_acc,
        "media_type_per_class": mt_per_class,
        "avg_inference_ms_cpu": round(float(np.mean(single_ms)) if single_ms else 0.0, 2),
        "core_test_samples": int(len(core_y)),
        "reddit_test_samples": int(len(reddit_y)),
        "test_samples": int(len(core_y) + len(reddit_y)),
    }


def evaluate_v2_1_promotion_gate(
    lite_metrics: dict[str, Any],
    standard_metrics: dict[str, Any],
    lite_size_bytes: int,
    standard_size_bytes: int,
) -> tuple[bool, list[str]]:
    """Strict apples-to-apples v2.1.0 promotion gate against v2.0.0 baselines."""
    failures: list[str] = []
    if float(lite_metrics["pooled_auroc"]) <= V2_0_LITE_AUROC_BASELINE:
        failures.append(
            f"Lite pooled AUROC {lite_metrics['pooled_auroc']:.4f} did not beat v2.0.0 baseline > {V2_0_LITE_AUROC_BASELINE:.4f}"
        )
    if float(standard_metrics["pooled_auroc"]) <= V2_0_STANDARD_AUROC_BASELINE:
        failures.append(
            f"Standard pooled AUROC {standard_metrics['pooled_auroc']:.4f} did not beat v2.0.0 baseline > {V2_0_STANDARD_AUROC_BASELINE:.4f}"
        )
    if float(lite_metrics["real_specificity"]) < MIN_REAL_SPECIFICITY:
        failures.append(
            f"Lite real_specificity {lite_metrics['real_specificity']:.4f} < {MIN_REAL_SPECIFICITY:.2f}"
        )
    if float(standard_metrics["real_specificity"]) < MIN_REAL_SPECIFICITY:
        failures.append(
            f"Standard real_specificity {standard_metrics['real_specificity']:.4f} < {MIN_REAL_SPECIFICITY:.2f}"
        )
    if lite_size_bytes > MAX_LITE_SIZE_BYTES:
        failures.append(f"Lite size {lite_size_bytes:,} B exceeds {MAX_LITE_SIZE_BYTES:,} B")
    if standard_size_bytes > MAX_STANDARD_SIZE_BYTES:
        failures.append(f"Standard size {standard_size_bytes:,} B exceeds {MAX_STANDARD_SIZE_BYTES:,} B")
    return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# Phase 1: Teacher Head Warmup, Verification & Soft-Target Caching (.npz)
# ---------------------------------------------------------------------------

def phase1_precompute_teacher_targets(
    unique_train_recs: Sequence[DistillSampleRecord],
    warmup_recs: Sequence[DistillSampleRecord],
    val_recs: Sequence[DistillSampleRecord],
    core_test_recs: Sequence[DistillSampleRecord],
    reddit_test_recs: Sequence[DistillSampleRecord],
    cache_npz_path: Path,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    num_workers: int,
    dry_run: bool,
    hf_token: str | None,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    """Warm up Teacher's 3-head linear heads (backbone frozen), verify Core/Reddit AUROC, cache 250k targets."""
    t0 = time.time()
    teacher = FrozenTeacherSwinV2(dry_run=dry_run, hf_token=hf_token).to(device)
    teacher.freeze_backbone()
    source_name = teacher.backbone_source
    pin = device.type == "cuda"

    # 1-epoch fast linear head warmup on domain-augmented 50k subset (~60s on L4; backbone frozen!)
    warmup_ds = CleanImageDataset(warmup_recs, mode="domain_eval", image_size=TEACHER_INPUT_SIZE, seed=seed)
    warmup_loader = _make_spawn_dataloader(
        warmup_ds,
        batch_size=min(128, max(4, batch_size)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    opt = torch.optim.AdamW(teacher.head_parameters(), lr=1e-3, weight_decay=1e-2)
    teacher.eval()
    teacher.media_type_head.train()
    teacher.embedding_head.train()

    w_loss, w_steps = 0.0, 0
    for x, y_ai, y_mt, _idx in warmup_loader:
        x = x.to(device, non_blocking=True)
        y_ai = y_ai.to(device, non_blocking=True).float()
        y_mt = y_mt.to(device, non_blocking=True).long()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ai_l, mt_l, emb = teacher(x)
            # Train media-type head + masked bias calibration + cosine margin separation on embedding head
            mt_loss = F.cross_entropy(mt_l, y_mt, label_smoothing=0.05)
            non_art = (y_mt != MEDIA_TYPE_TO_INDEX["art_3d_game"]).float()
            ai_bce = F.binary_cross_entropy_with_logits(ai_l.squeeze(-1), y_ai, reduction="none")
            ai_cal = (ai_bce * non_art).sum() / non_art.sum().clamp(min=1.0)
            # Pairwise supervised contrastive pull/push on 64-dim L2 embedding
            sim = emb @ emb.T
            same = (y_ai[:, None] == y_ai[None, :]).float()
            emb_loss = F.mse_loss(sim, same * 2.0 - 1.0)
            loss = mt_loss + 0.25 * ai_cal + 0.25 * emb_loss
        loss.backward()
        opt.step()
        w_loss += float(loss.item())
        w_steps += 1
    del opt, warmup_loader
    print(f"[Phase1] Teacher frozen-backbone head warmup done in {time.time() - t0:.1f}s (loss={w_loss / max(1, w_steps):.4f})")

    # Calibrate Teacher on exact v2.0.0 validation split & log Core/Reddit AUROC BEFORE caching targets
    teacher.eval()
    teacher.set_temperature(1.0)

    def _eval_split(recs: Sequence[DistillSampleRecord]) -> tuple[np.ndarray, np.ndarray]:
        dl = _make_spawn_dataloader(
            CleanImageDataset(recs, mode="clean", image_size=TEACHER_INPUT_SIZE),
            batch_size=min(128, max(4, batch_size)),
            shuffle=False,
            num_workers=min(2, num_workers),
            pin_memory=pin,
        )
        ls, ys = [], []
        with torch.no_grad():
            for x, y_ai, _mt, _idx in dl:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    ai_l, _, _ = teacher(x)
                ls.append(ai_l.float().squeeze(-1).cpu().numpy())
                ys.append(y_ai.numpy())
        return np.concatenate(ls), np.concatenate(ys).astype(np.int64)

    val_l, val_y = _eval_split(val_recs)
    t_temp, t_bias = calibrate_platt(val_l, val_y)
    with torch.no_grad():
        teacher.ai_bias_shift.add_(t_bias)
    teacher.set_temperature(t_temp)

    core_l, core_y = _eval_split(core_test_recs)
    reddit_l, reddit_y = _eval_split(reddit_test_recs)
    core_m = compute_binary_metrics(core_l, core_y)
    reddit_m = compute_binary_metrics(reddit_l, reddit_y)
    pooled_m = compute_binary_metrics(np.concatenate([core_l, reddit_l]), np.concatenate([core_y, reddit_y]))
    teacher_check = {
        "source": source_name,
        "core_auroc": core_m["auroc"],
        "core_accuracy": core_m["accuracy"],
        "reddit_auroc": reddit_m["auroc"],
        "reddit_accuracy": reddit_m["accuracy"],
        "pooled_auroc": pooled_m["auroc"],
        "calibrated_temperature": t_temp,
        "calibrated_bias_shift": t_bias,
    }
    print(
        f"[Phase1] Teacher verified BEFORE target caching: "
        f"Core AUROC={core_m['auroc']:.4f} (acc={core_m['accuracy']:.4f}) | "
        f"Reddit AUROC={reddit_m['auroc']:.4f} (acc={reddit_m['accuracy']:.4f}) | "
        f"Pooled AUROC={pooled_m['auroc']:.4f}"
    )

    # Single BF16 pass over ALL unique training images -> single compact `.npz` (~70 MB for 250k)
    n_total = len(unique_train_recs)
    ai_logits_arr = np.empty((n_total, 1), dtype=np.float32)
    mt_logits_arr = np.empty((n_total, len(MEDIA_TYPES)), dtype=np.float32)
    emb_arr = np.empty((n_total, EMBEDDING_DIM), dtype=np.float32)

    cache_loader = _make_spawn_dataloader(
        CleanImageDataset(unique_train_recs, mode="clean", image_size=TEACHER_INPUT_SIZE),
        batch_size=min(128, max(4, batch_size)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    t_cache = time.time()
    processed = 0
    with torch.no_grad():
        for x, _y, _mt, idxs in cache_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ai_l, mt_l, emb = teacher(x)
            idx_np = idxs.numpy()
            ai_logits_arr[idx_np] = ai_l.float().cpu().numpy()
            mt_logits_arr[idx_np] = mt_l.float().cpu().numpy()
            emb_arr[idx_np] = emb.float().cpu().numpy()
            processed += len(idx_np)
            if processed % 25000 < len(idx_np) or processed == n_total:
                rate = processed / max(0.1, time.time() - t_cache)
                print(f"[Phase1] Cached Teacher targets: {processed:,}/{n_total:,} ({rate:.0f} img/s)")

    cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
    ai_npy = cache_npz_path.with_name("teacher_ai_logit.npy")
    mt_npy = cache_npz_path.with_name("teacher_media_type_logits.npy")
    emb_npy = cache_npz_path.with_name("teacher_embedding.npy")
    sample_ids_arr = np.array([r.sample_id for r in unique_train_recs], dtype="U64")
    teacher_check_json = np.array(json.dumps(teacher_check))
    np.save(ai_npy, ai_logits_arr)
    np.save(mt_npy, mt_logits_arr)
    np.save(emb_npy, emb_arr)
    np.savez(
        cache_npz_path,
        ai_logit=ai_logits_arr,
        media_type_logits=mt_logits_arr,
        embedding=emb_arr,
        sample_ids=sample_ids_arr,
        teacher_check_json=teacher_check_json,
    )
    npz_mb = cache_npz_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Phase1] Saved soft targets -> {cache_npz_path} ({npz_mb:.1f} MB) + mmap .npy files in {time.time() - t_cache:.1f}s")

    # Free Teacher completely from GPU VRAM!
    del teacher, cache_loader, ai_logits_arr, mt_logits_arr, emb_arr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return (
        {
            "ai_logit_npy": ai_npy,
            "media_type_logits_npy": mt_npy,
            "embedding_npy": emb_npy,
        },
        teacher_check,
        source_name,
    )


def save_dataset_tar_cache(
    dataset_dir: Path,
    work_dir: Path,
    train_recs: Sequence[DistillSampleRecord],
    val_recs: Sequence[DistillSampleRecord],
    core_test_recs: Sequence[DistillSampleRecord],
    reddit_test_recs: Sequence[DistillSampleRecord],
    cache_uri: str,
) -> None:
    """Write portable `records.json`, pack uncompressed `.tar` (~3.4 GB for 150k), and upload to GCS."""
    if not cache_uri:
        return
    t0 = time.time()
    base = dataset_dir.resolve()

    def _ser(recs: Sequence[DistillSampleRecord]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in recs:
            rel = str(r.path.resolve().relative_to(base))
            out.append(
                {
                    "sample_id": r.sample_id,
                    "rel_path": rel,
                    "label": r.label,
                    "generator": r.generator,
                    "domain": r.domain,
                    "sha256": r.sha256,
                }
            )
        return out

    (dataset_dir / "records.json").write_text(
        json.dumps(
            {
                "version": 1,
                "train": _ser(train_recs),
                "val": _ser(val_recs),
                "core_test": _ser(core_test_recs),
                "reddit_test": _ser(reddit_test_recs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tar_local = work_dir / "openfake_150k_cache.tar"
    try:
        print(f"[DataCache] Packing uncompressed tar from {dataset_dir} -> {tar_local}...")
        with tarfile.open(tar_local, mode="w:") as tf:
            for item in sorted(dataset_dir.iterdir()):
                tf.add(item, arcname=item.name)
        tar_gb = tar_local.stat().st_size / (1024.0 ** 3)
        print(f"[DataCache] Packed {tar_gb:.2f} GB in {time.time() - t0:.1f}s. Uploading to {cache_uri}...")
        gcs_upload(tar_local, cache_uri)
    finally:
        tar_local.unlink(missing_ok=True)


def try_restore_teacher_targets_cache(
    gcs_targets_uri: str,
    local_npz_path: Path,
    unique_train_recs: Sequence[DistillSampleRecord],
    n_openfake: int,
) -> tuple[dict[str, Path], dict[str, Any], str] | None:
    """Restore cached Phase 1 Teacher soft targets from GCS and unpack to mmap `.npy` files (~5s)."""
    if not gcs_targets_uri or not gcs_object_exists(gcs_targets_uri):
        return None
    t0 = time.time()
    print(f"[TargetCache] Found cached Teacher targets at {gcs_targets_uri}. Restoring...")
    gcs_download(gcs_targets_uri, local_npz_path)

    with np.load(local_npz_path, allow_pickle=False) as z:
        ai_arr = np.asarray(z["ai_logit"], dtype=np.float32)
        mt_arr = np.asarray(z["media_type_logits"], dtype=np.float32)
        emb_arr = np.asarray(z["embedding"], dtype=np.float32)
        cached_ids = [str(s) for s in z["sample_ids"].tolist()] if "sample_ids" in z else []
        teacher_check = (
            json.loads(str(z["teacher_check_json"].item()))
            if "teacher_check_json" in z
            else {"source": f"{HF_TEACHER_BASE_ID}+{HF_TEACHER_LORA_ID}", "restored_from_cache": True}
        )

    n_unique = len(unique_train_recs)
    cur_ids = [r.sample_id for r in unique_train_recs]

    if len(ai_arr) == n_unique and (not cached_ids or cached_ids == cur_ids):
        final_ai, final_mt, final_emb = ai_arr, mt_arr, emb_arr
    elif len(ai_arr) >= n_openfake and (not cached_ids or cached_ids[:n_openfake] == cur_ids[:n_openfake]):
        # OpenFake 150k targets match exactly; pad any newly approved Firestore feedback samples
        # with calibrated high-confidence targets from their verified human labels!
        pad_n = n_unique - n_openfake
        final_ai = np.empty((n_unique, 1), dtype=np.float32)
        final_mt = np.zeros((n_unique, len(MEDIA_TYPES)), dtype=np.float32)
        final_emb = np.zeros((n_unique, EMBEDDING_DIM), dtype=np.float32)
        final_ai[:n_openfake] = ai_arr[:n_openfake]
        final_mt[:n_openfake] = mt_arr[:n_openfake]
        final_emb[:n_openfake] = emb_arr[:n_openfake]
        for j in range(pad_n):
            rec = unique_train_recs[n_openfake + j]
            final_ai[n_openfake + j, 0] = 4.0 if rec.label == 1 else -4.0
            final_mt[n_openfake + j, rec.media_type] = 4.0
            final_emb[n_openfake + j, 0] = 1.0
        print(f"[TargetCache] Reused {n_openfake:,} OpenFake targets + padded {pad_n} new verified feedback rows.")
    else:
        print(
            f"[TargetCache] Cache mismatch (cached={len(ai_arr):,}, expected={n_unique:,} / openfake={n_openfake:,}); "
            "recomputing Phase 1 targets."
        )
        return None

    ai_npy = local_npz_path.with_name("teacher_ai_logit.npy")
    mt_npy = local_npz_path.with_name("teacher_media_type_logits.npy")
    emb_npy = local_npz_path.with_name("teacher_embedding.npy")
    np.save(ai_npy, final_ai)
    np.save(mt_npy, final_mt)
    np.save(emb_npy, final_emb)
    print(f"[TargetCache] Restored {len(final_ai):,} Teacher soft targets to mmap .npy in {time.time() - t0:.1f}s -> skipping Phase 1!")
    return (
        {
            "ai_logit_npy": ai_npy,
            "media_type_logits_npy": mt_npy,
            "embedding_npy": emb_npy,
        },
        teacher_check,
        str(teacher_check.get("source", f"{HF_TEACHER_BASE_ID}+{HF_TEACHER_LORA_ID}")),
    )


# ---------------------------------------------------------------------------
# Phase 2: Fast Multi-Epoch Student Distillation with OneCycleLR (No Teacher on GPU!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_student_val(
    student: ImaCheckStudentNet,
    val_clean_loader: DataLoader,
    val_domain_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> tuple[dict[str, float], float, np.ndarray, np.ndarray]:
    student.eval()
    ls, ys = [], []
    for x, y_ai, _mt, _idx in val_clean_loader:
        x = F.interpolate(x.to(device, non_blocking=True), size=(STUDENT_INPUT_SIZE, STUDENT_INPUT_SIZE), mode="bilinear", align_corners=False)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ai_l, _, _ = student(x)
        ls.append(ai_l.float().squeeze(-1).cpu().numpy())
        ys.append(y_ai.numpy())
    logits = np.concatenate(ls)
    labels = np.concatenate(ys).astype(np.int64)
    bin_m = compute_binary_metrics(logits, labels)

    mt_p, mt_y = [], []
    for x, _y, y_mt, _idx in val_domain_loader:
        x = F.interpolate(x.to(device, non_blocking=True), size=(STUDENT_INPUT_SIZE, STUDENT_INPUT_SIZE), mode="bilinear", align_corners=False)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, mt_l, _ = student(x)
        mt_p.append(torch.argmax(mt_l.float(), dim=-1).cpu().numpy())
        mt_y.append(y_mt.numpy())
    mt_acc = round(float(np.mean(np.concatenate(mt_p) == np.concatenate(mt_y))), 4)
    return bin_m, mt_acc, logits, labels


def phase2_train_student(
    variant: str,
    train_loader: DataLoader,
    val_clean_loader: DataLoader,
    val_domain_loader: DataLoader,
    epochs: int,
    device: torch.device,
    use_bf16: bool,
    pretrained: bool,
) -> tuple[ImaCheckStudentNet, float, float]:
    tag = f"Student:{variant}"
    student = ImaCheckStudentNet(variant=variant, pretrained=pretrained).to(device)
    print(f"[{tag}] Parameters: {sum(p.numel() for p in student.parameters()):,} | epochs={epochs}")

    backbone_params = list(student.features.parameters())
    head_params = (
        list(student.forensic.parameters())
        + list(student.embedding_proj.parameters())
        + list(student.ai_head.parameters())
        + list(student.media_type_head.parameters())
    )
    max_bb_lr = 3.0e-4 if variant == "standard" else 5.0e-4
    max_hd_lr = 1.5e-3 if variant == "standard" else 2.0e-3

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": max_bb_lr, "weight_decay": 1.5e-2},
            {"params": head_params, "lr": max_hd_lr, "weight_decay": 1.5e-2},
        ]
    )
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[max_bb_lr, max_hd_lr],
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.12,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=50.0,
    )

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        student.train()
        loss_sum, steps = 0.0, 0

        for x, y_ai, ai_mask, y_mt, t_ai, _t_mt, t_emb, kd_mask in train_loader:
            x = x.to(device, non_blocking=True)
            y_ai = y_ai.to(device, non_blocking=True).float()
            ai_mask = ai_mask.to(device, non_blocking=True).float()
            y_mt = y_mt.to(device, non_blocking=True).long()
            t_ai = t_ai.to(device, non_blocking=True).float()
            t_emb = t_emb.to(device, non_blocking=True).float()
            kd_mask = kd_mask.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                s_ai, s_mt, s_emb = student(x)
                s_ai_1d = s_ai.squeeze(-1)

                # 1. Supervised BCE (label smoothed)
                y_smooth = y_ai * 0.96 + 0.02
                bce = F.binary_cross_entropy_with_logits(s_ai_1d, y_smooth, reduction="none")
                sup_loss = (bce * ai_mask).sum() / ai_mask.sum().clamp(min=1.0)

                # 2. Cached Teacher Soft-Target KD (KL + logit-MSE)
                kd_kl_vec = binary_kd_kl_loss(s_ai_1d, t_ai, temperature=2.5)
                kd_mse_vec = F.mse_loss(s_ai_1d, t_ai, reduction="none")
                kd_vec = 0.70 * kd_kl_vec + 0.30 * kd_mse_vec
                kd_loss = (kd_vec * kd_mask).sum() / kd_mask.sum().clamp(min=1.0)

                # 3. 5-class Media-Type CE
                mt_loss = F.cross_entropy(s_mt, y_mt, label_smoothing=0.05)

                # 4. Cosine Embedding Alignment to Teacher 64-dim L2 embedding
                cos_vec = 1.0 - F.cosine_similarity(s_emb.float(), t_emb.float(), dim=-1)
                emb_loss = (cos_vec * kd_mask).sum() / kd_mask.sum().clamp(min=1.0)

                loss = 0.45 * sup_loss + 0.55 * kd_loss + 0.35 * mt_loss + 0.20 * emb_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            steps += 1

        val_m, val_mt, _, _ = _eval_student_val(student, val_clean_loader, val_domain_loader, device, use_bf16)
        composite = 0.85 * val_m["auroc"] + 0.15 * val_mt
        print(
            f"[{tag}] Epoch {epoch:02d}/{epochs:02d} ({time.time() - t0:.1f}s) | "
            f"loss={loss_sum / max(1, steps):.4f} | val_acc={val_m['accuracy']:.4f} "
            f"val_auroc={val_m['auroc']:.4f} val_spec={val_m['real_specificity']:.4f} val_mt={val_mt:.4f}"
        )
        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    assert best_state is not None
    student.load_state_dict(best_state)
    print(f"[{tag}] Loaded best epoch {best_epoch} (val composite={best_score:.4f})")

    # Platt calibration on val split
    student.set_temperature(1.0)
    val_pre, _, raw_logits, val_labels = _eval_student_val(student, val_clean_loader, val_domain_loader, device, use_bf16)
    opt_temp, bias_shift = calibrate_platt(raw_logits, val_labels)
    with torch.no_grad():
        student.ai_head.bias.add_(bias_shift)
    student.set_temperature(opt_temp)
    val_post, _, _, _ = _eval_student_val(student, val_clean_loader, val_domain_loader, device, use_bf16)
    print(
        f"[{tag}] Platt calibration: T={opt_temp:.4f}, bias_shift={bias_shift:+.4f} | "
        f"val_acc {val_pre['accuracy']:.4f}->{val_post['accuracy']:.4f}, "
        f"val_spec {val_pre['real_specificity']:.4f}->{val_post['real_specificity']:.4f}, "
        f"val_ece {val_pre['ece']:.4f}->{val_post['ece']:.4f}"
    )
    return student, opt_temp, bias_shift


# ---------------------------------------------------------------------------
# Manifest Entry Builder & CLI
# ---------------------------------------------------------------------------

def build_manifest_entry(
    tier: str,
    version: str,
    sequence_number: int,
    architecture: str,
    onnx_path: Path,
    input_size: int,
    metrics: dict[str, Any],
    included_submission_count: int,
    revoked_submission_ids: list[str],
    release_notes: str,
    created_at: str,
    released_at_ms: int,
) -> dict[str, Any]:
    return {
        "id": f"imacheck_{tier}_v{version.replace('.', '_')}",
        "version": version,
        "tier": tier,
        "sequenceNumber": sequence_number,
        "architecture": architecture,
        "sizeBytes": get_file_size_bytes(onnx_path),
        "sha256": compute_sha256(onnx_path),
        "downloadUrl": f"/models/{onnx_path.name}",
        "opsetVersion": 17,
        "input": {
            "name": "input",
            "shape": [1, 3, input_size, input_size],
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
        "metrics": metrics,
        "includedSubmissionCount": included_submission_count,
        "revokedSubmissionIds": revoked_submission_ids,
        "isActive": True,
        "releaseNotes": release_notes,
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ImaCheck v2.1.0 Fast 150k-Image Two-Phase Offline Student Distillation Pipeline."
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=os.environ.get("IMACHECK_MODELS_GCS_BUCKET", DEFAULT_GCS_BUCKET),
    )
    parser.add_argument(
        "--firestore-database",
        type=str,
        default=os.environ.get("IMACHECK_FIRESTORE_DB", DEFAULT_FIRESTORE_DB),
    )
    parser.add_argument("--gcs-dataset-cache", type=str, default="")
    parser.add_argument(
        "--gcs-150k-cache",
        type=str,
        default="",
        help="GCS URI for reusable 150k dataset tarball (defaults to gs://<bucket>/datasets/openfake_150k_v2.tar).",
    )
    parser.add_argument(
        "--gcs-targets-cache",
        type=str,
        default="",
        help="GCS URI for reusable Phase 1 Teacher soft targets .npz (defaults to gs://<bucket>/datasets/teacher_targets_150k_v2.npz).",
    )
    parser.add_argument("--target-train-samples", type=int, default=150_000)
    parser.add_argument("--feedback-oversample", type=int, default=8)
    parser.add_argument("--student-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/imacheck_distill_250k"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast local CPU smoke test exercising preflight, Phase 1 target cache, Phase 2 students, ONNX export, INT8 quant, ORT eval, gate, and manifest.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.time()
    set_seed(args.seed)

    if args.dry_run:
        args.work_dir = Path("/tmp/imacheck_distill_250k_dry_run")
        shutil.rmtree(args.work_dir, ignore_errors=True)
        args.student_epochs = 1
        args.batch_size = 4
        args.num_workers = min(2, args.num_workers)
        args.target_train_samples = 24

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    bucket = args.bucket.strip()
    release_prefix = f"gs://{bucket}/v{RELEASE_VERSION}"
    cache_uri = args.gcs_dataset_cache.strip() or f"gs://{bucket}/{DEFAULT_DATASET_CACHE_REL}"
    gcs_150k_uri = args.gcs_150k_cache.strip() or f"gs://{bucket}/{DEFAULT_150K_CACHE_REL}"
    gcs_targets_uri = args.gcs_targets_cache.strip() or f"gs://{bucket}/{DEFAULT_TARGETS_CACHE_REL}"
    work_dir: Path = args.work_dir
    dataset_dir = work_dir / "dataset"
    export_dir = work_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== ImaCheck v{RELEASE_VERSION} Turbo Student Distillation ===\n"
        f"device={device} | bf16={use_bf16} | target_train={args.target_train_samples:,} | "
        f"student_epochs={args.student_epochs} | batch_size={args.batch_size} | "
        f"workers={args.num_workers} | dry_run={args.dry_run} | "
        f"gcs_150k_cache={gcs_150k_uri} | gcs_targets_cache={gcs_targets_uri}"
    )

    # 0. Fail-fast preflight
    run_preflight_check(
        device=device,
        use_bf16=use_bf16,
        num_workers=args.num_workers,
        gcs_output_prefix=release_prefix,
        work_dir=work_dir,
        dry_run=args.dry_run,
    )

    # 1. Restore cached 150k tarball directly OR restore 50k base + stream remainder & save 150k tarball
    hf_token = args.hf_token.strip() or None
    feedback_samples: list[DistillSampleRecord] = []
    revoked_ids: list[str] = []

    if args.dry_run:
        base_train_recs, val_recs, core_test_recs, reddit_test_recs = prepare_dry_run_datasets(
            dataset_dir, seed=args.seed
        )
        openfake_train_recs = base_train_recs
        seen_shas = {r.sha256 for r in base_train_recs + val_recs + core_test_recs + reddit_test_recs}
    else:
        if gcs_150k_uri and gcs_object_exists(gcs_150k_uri):
            print(f"[DataCache] Fast-path hit! Restoring cached {gcs_150k_uri}...")
            openfake_train_recs, val_recs, core_test_recs, reddit_test_recs, seen_shas = restore_50k_base_tarball(
                cache_uri=gcs_150k_uri,
                work_dir=work_dir,
                dataset_dir=dataset_dir,
            )
            base_train_recs = openfake_train_recs[:50_000]
            if len(openfake_train_recs) < args.target_train_samples:
                openfake_train_recs = stream_additional_openfake_train(
                    existing_train=openfake_train_recs,
                    target_total_train=args.target_train_samples,
                    seen_shas=seen_shas,
                    out_dir=dataset_dir / "train_extra",
                    shard_tmp_dir=work_dir / "openfake_shards",
                    seed=args.seed,
                    hf_token=hf_token,
                    decode_workers=6,
                )
        else:
            base_train_recs, val_recs, core_test_recs, reddit_test_recs, seen_shas = restore_50k_base_tarball(
                cache_uri=cache_uri,
                work_dir=work_dir,
                dataset_dir=dataset_dir,
            )
            openfake_train_recs = stream_additional_openfake_train(
                existing_train=base_train_recs,
                target_total_train=args.target_train_samples,
                seen_shas=seen_shas,
                out_dir=dataset_dir / "train_extra",
                shard_tmp_dir=work_dir / "openfake_shards",
                seed=args.seed,
                hf_token=hf_token,
                decode_workers=6,
            )
            if gcs_150k_uri:
                save_dataset_tar_cache(
                    dataset_dir=dataset_dir,
                    work_dir=work_dir,
                    train_recs=openfake_train_recs,
                    val_recs=val_recs,
                    core_test_recs=core_test_recs,
                    reddit_test_recs=reddit_test_recs,
                    cache_uri=gcs_150k_uri,
                )

        feedback_samples, revoked_ids = fetch_approved_firestore_submissions(
            firestore_db=args.firestore_database,
            bucket_name=bucket,
            feedback_dir=work_dir / "feedback_jpegs",
            seen_shas=seen_shas,
        )

    # Unique training records (OpenFake 150k + approved user feedback) + x8 feedback oversample index list
    unique_train_recs = openfake_train_recs + feedback_samples
    n_openfake = len(openfake_train_recs)
    n_feedback = len(feedback_samples)
    sample_indices = list(range(n_openfake)) + [
        n_openfake + i for i in range(n_feedback) for _ in range(max(1, args.feedback_oversample))
    ]
    print(
        f"[Dataset] unique_train={len(unique_train_recs):,} (openfake={n_openfake:,}, feedback={n_feedback} x{args.feedback_oversample}) "
        f"| effective_epoch_samples={len(sample_indices):,} | val={len(val_recs)} | "
        f"core_test={len(core_test_recs)} | reddit_test={len(reddit_test_recs)}"
    )

    # 2. Phase 1: Restore cached Teacher targets from GCS OR compute ONCE in BF16 & upload to GCS
    print("\n================ PHASE 1: TURBO TEACHER TARGET CACHING ================")
    targets_npz = work_dir / "teacher_targets_250k.npz"
    restored_targets = (
        None
        if args.dry_run
        else try_restore_teacher_targets_cache(
            gcs_targets_uri=gcs_targets_uri,
            local_npz_path=targets_npz,
            unique_train_recs=unique_train_recs,
            n_openfake=n_openfake,
        )
    )
    if restored_targets is not None:
        cached_targets, teacher_check, teacher_source = restored_targets
    else:
        cached_targets, teacher_check, teacher_source = phase1_precompute_teacher_targets(
            unique_train_recs=unique_train_recs,
            warmup_recs=base_train_recs,
            val_recs=val_recs,
            core_test_recs=core_test_recs,
            reddit_test_recs=reddit_test_recs,
            cache_npz_path=targets_npz,
            device=device,
            use_bf16=use_bf16,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            dry_run=args.dry_run,
            hf_token=hf_token,
            seed=args.seed,
        )
        if not args.dry_run and gcs_targets_uri and targets_npz.exists():
            gcs_upload(targets_npz, gcs_targets_uri)

    # Build Phase 2 loaders (Teacher is completely off GPU; mmap .npy + persistent_workers + prefetch_factor=4!)
    pin = device.type == "cuda"
    student_ds = CachedTargetStudentDataset(
        unique_records=unique_train_recs,
        sample_indices=sample_indices,
        ai_logit_npy=cached_targets["ai_logit_npy"],
        mt_logit_npy=cached_targets["media_type_logits_npy"],
        embedding_npy=cached_targets["embedding_npy"],
        image_size=STUDENT_INPUT_SIZE,
    )
    student_train_loader = _make_spawn_dataloader(
        student_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=not args.dry_run,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4,
    )
    eval_bs = max(4, min(64, args.batch_size))
    val_clean_loader = _make_spawn_dataloader(
        CleanImageDataset(val_recs, mode="clean", image_size=TEACHER_INPUT_SIZE),
        batch_size=eval_bs,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4,
    )
    val_domain_loader = _make_spawn_dataloader(
        CleanImageDataset(val_recs, mode="domain_eval", image_size=TEACHER_INPUT_SIZE, seed=args.seed + 100),
        batch_size=eval_bs,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4,
    )
    core_test_loader = _make_spawn_dataloader(
        CleanImageDataset(core_test_recs, mode="clean", image_size=TEACHER_INPUT_SIZE),
        batch_size=eval_bs,
        shuffle=False,
        num_workers=0,
    )
    reddit_test_loader = _make_spawn_dataloader(
        CleanImageDataset(reddit_test_recs, mode="clean", image_size=TEACHER_INPUT_SIZE),
        batch_size=eval_bs,
        shuffle=False,
        num_workers=0,
    )
    domain_test_loader = _make_spawn_dataloader(
        CleanImageDataset(core_test_recs + reddit_test_recs, mode="domain_eval", image_size=TEACHER_INPUT_SIZE, seed=args.seed + 200),
        batch_size=eval_bs,
        shuffle=False,
        num_workers=0,
    )

    # 3. Phase 2A — Standard Student (ConvNeXt-Tiny + MultiScaleHighPassForensicBranch, ~34.5 MB INT8)
    print("\n================ PHASE 2A: STANDARD STUDENT (CONVNEXT-TINY) ================")
    std_student, std_temp, std_bias = phase2_train_student(
        variant="standard",
        train_loader=student_train_loader,
        val_clean_loader=val_clean_loader,
        val_domain_loader=val_domain_loader,
        epochs=args.student_epochs,
        device=device,
        use_bf16=use_bf16,
        pretrained=not args.dry_run,
    )
    std_fp32_path = export_dir / f"imacheck-standard-v{RELEASE_VERSION}-fp32.onnx"
    std_int8_path = export_dir / f"imacheck-standard-v{RELEASE_VERSION}-int8.onnx"
    std_final_path = export_dir / f"imacheck-standard-v{RELEASE_VERSION}.onnx"

    std_fp32_export = export_verified_onnx(std_student, std_fp32_path, input_size=STUDENT_INPUT_SIZE)
    std_int8_export = quantize_standard_int8_safe(std_fp32_path, std_int8_path, input_size=STUDENT_INPUT_SIZE)
    std_fp32_metrics = evaluate_onnx_full_suite(
        std_fp32_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
    )
    std_int8_metrics = (
        evaluate_onnx_full_suite(
            std_int8_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
        )
        if std_int8_export is not None and std_int8_path.exists()
        else None
    )

    candidates: list[tuple[str, Path, dict[str, Any], int]] = []
    if std_int8_metrics is not None and std_int8_path.exists():
        candidates.append(("int8", std_int8_path, std_int8_metrics, get_file_size_bytes(std_int8_path)))
    candidates.append(("fp32", std_fp32_path, std_fp32_metrics, get_file_size_bytes(std_fp32_path)))
    under_budget = [c for c in candidates if c[3] <= MAX_STANDARD_SIZE_BYTES]
    chosen_pool = under_budget if under_budget else candidates
    chosen_pool.sort(key=lambda c: (c[2]["pooled_auroc"], c[2]["pooled_accuracy"]), reverse=True)
    std_quant_label, chosen_std_src, std_metrics, std_size_bytes = chosen_pool[0]
    shutil.copy2(chosen_std_src, std_final_path)
    std_metrics.update(
        {
            "train_samples": len(unique_train_recs),
            "val_samples": len(val_recs),
            "calibrated_temperature": std_temp,
            "calibrated_bias_shift": std_bias,
            "selected_quantization": std_quant_label,
            "distilled_from": teacher_source,
            "dataset": f"ComplexDataLab/OpenFake ({n_openfake:,} core) + {n_feedback} approved user feedback (x{args.feedback_oversample}) + social/screen augmentations",
        }
    )
    print(f"[Student:standard] Selected '{std_quant_label}' ({std_size_bytes / 1e6:.2f} MB) | metrics={json.dumps(std_metrics)}")

    # Persist Standard immediately after Phase 2A so progress is never lost before Phase 2B Lite!
    if not args.dry_run:
        gcs_upload(std_final_path, f"{release_prefix}/{std_final_path.name}")
        gcs_write_json(
            {"tier": "standard", "version": RELEASE_VERSION, "quant": std_quant_label, "size_bytes": std_size_bytes, "metrics": std_metrics},
            f"{release_prefix}/standard_metrics.json",
            export_dir / "standard_metrics.json",
        )

    del std_student
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Phase 2B — Lite Student (MobileNetV3-Large + MultiScaleHighPassForensicBranch, ~13.5 MB FP32)
    print("\n================ PHASE 2B: LITE STUDENT (MOBILENETV3-LARGE) ================")
    lite_student, lite_temp, lite_bias = phase2_train_student(
        variant="lite",
        train_loader=student_train_loader,
        val_clean_loader=val_clean_loader,
        val_domain_loader=val_domain_loader,
        epochs=args.student_epochs,
        device=device,
        use_bf16=use_bf16,
        pretrained=not args.dry_run,
    )
    lite_onnx_path = export_dir / f"imacheck-lite-v{RELEASE_VERSION}.onnx"
    lite_export_info = export_verified_onnx(lite_student, lite_onnx_path, input_size=STUDENT_INPUT_SIZE)
    lite_size_bytes = get_file_size_bytes(lite_onnx_path)
    lite_metrics = evaluate_onnx_full_suite(
        lite_onnx_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
    )
    lite_metrics.update(
        {
            "train_samples": len(unique_train_recs),
            "val_samples": len(val_recs),
            "calibrated_temperature": lite_temp,
            "calibrated_bias_shift": lite_bias,
            "distilled_from": teacher_source,
            "dataset": f"ComplexDataLab/OpenFake ({n_openfake:,} core) + {n_feedback} approved user feedback (x{args.feedback_oversample}) + social/screen augmentations",
        }
    )
    print(f"[Student:lite] Exported FP32 ({lite_size_bytes / 1e6:.2f} MB) | metrics={json.dumps(lite_metrics)}")

    del lite_student
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Strict Apples-to-Apples Promotion Gate
    gate_passed, gate_failures = evaluate_v2_1_promotion_gate(
        lite_metrics=lite_metrics,
        standard_metrics=std_metrics,
        lite_size_bytes=lite_size_bytes,
        standard_size_bytes=std_size_bytes,
    )
    print(f"\n[PromotionGate] passed={gate_passed} | failures={gate_failures}")

    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    released_at_ms = int(time.time() * 1000)

    lite_entry = build_manifest_entry(
        tier="lite",
        version=RELEASE_VERSION,
        sequence_number=RELEASE_SEQUENCE_NUMBER,
        architecture="mobilenet_v3_large-multiscale-highpass-multihead-fp32-onnx",
        onnx_path=lite_onnx_path,
        input_size=STUDENT_INPUT_SIZE,
        metrics=lite_metrics,
        included_submission_count=n_feedback,
        revoked_submission_ids=revoked_ids,
        release_notes=f"250k-image turbo-distilled MobileNetV3-Large + Multi-Scale High-Pass Residual student (8 epochs, social/screen augmentations).",
        created_at=created_at,
        released_at_ms=released_at_ms,
    )
    standard_entry = build_manifest_entry(
        tier="standard",
        version=RELEASE_VERSION,
        sequence_number=RELEASE_SEQUENCE_NUMBER,
        architecture=f"convnext_tiny-multiscale-highpass-multihead-{std_quant_label}-onnx",
        onnx_path=std_final_path,
        input_size=STUDENT_INPUT_SIZE,
        metrics=std_metrics,
        included_submission_count=n_feedback,
        revoked_submission_ids=revoked_ids,
        release_notes=f"250k-image turbo-distilled ConvNeXt-Tiny + Multi-Scale High-Pass Residual ({std_quant_label}) student (8 epochs, social/screen augmentations).",
        created_at=created_at,
        released_at_ms=released_at_ms,
    )

    # Carry forward unchanged v2.0.0 Cloud Teacher (copying binary into v2.1.0/ for self-containment)
    v2_0_manifest = None if args.dry_run else gcs_read_json(f"gs://{bucket}/{V2_0_MANIFEST_BLOB}", default=None)
    if v2_0_manifest and "models" in v2_0_manifest and "teacher" in v2_0_manifest["models"]:
        teacher_entry = dict(v2_0_manifest["models"]["teacher"])
    else:
        teacher_entry = {
            "id": "imacheck_teacher_v2_0_0",
            "version": "2.0.0",
            "tier": "teacher",
            "sequenceNumber": 3,
            "architecture": "swinv2_base-multihead-int8-onnx",
            "downloadUrl": "/models/imacheck-teacher-v2.0.0-int8.onnx",
            "opsetVersion": 17,
            "metrics": teacher_check,
            "isActive": True,
        }

    manifest = {
        "manifestVersion": 1,
        "version": RELEASE_VERSION,
        "sequenceNumber": RELEASE_SEQUENCE_NUMBER,
        "tier": "lite",
        "downloadUrl": lite_entry["downloadUrl"],
        "sizeBytes": lite_entry["sizeBytes"],
        "sha256": lite_entry["sha256"],
        "architecture": lite_entry["architecture"],
        "opsetVersion": 17,
        "input": lite_entry["input"],
        "outputs": lite_entry["outputs"],
        "mediaTypes": list(MEDIA_TYPES),
        "metrics": lite_entry["metrics"],
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
        "lite": lite_entry,
        "standard": standard_entry,
        "teacher": teacher_entry,
        "models": {"lite": lite_entry, "standard": standard_entry, "teacher": teacher_entry},
    }

    eval_report = {
        "version": RELEASE_VERSION,
        "sequenceNumber": RELEASE_SEQUENCE_NUMBER,
        "createdAt": created_at,
        "dryRun": bool(args.dry_run),
        "wallTimeSec": round(time.time() - t_start, 2),
        "promotionGate": {
            "passed": gate_passed,
            "failures": gate_failures,
            "baselines": {
                "lite_pooled_auroc": V2_0_LITE_AUROC_BASELINE,
                "standard_pooled_auroc": V2_0_STANDARD_AUROC_BASELINE,
                "min_real_specificity": MIN_REAL_SPECIFICITY,
            },
        },
        "splits": {
            "openfake_train": n_openfake,
            "approved_feedback": n_feedback,
            "feedback_oversample": args.feedback_oversample,
            "val": len(val_recs),
            "core_test": len(core_test_recs),
            "reddit_test": len(reddit_test_recs),
        },
        "teacher_phase1_verification": teacher_check,
        "standard": {
            "selected_variant": std_quant_label,
            "fp32_export": std_fp32_export,
            "fp32_metrics": std_fp32_metrics,
            "int8_export": std_int8_export,
            "int8_metrics": std_int8_metrics,
            "active_sha256": standard_entry["sha256"],
            "active_size_bytes": standard_entry["sizeBytes"],
        },
        "lite": {
            "export": lite_export_info,
            "metrics": lite_metrics,
            "active_sha256": lite_entry["sha256"],
            "active_size_bytes": lite_entry["sizeBytes"],
        },
    }

    manifest_path = export_dir / "manifest.json"
    report_path = export_dir / "eval_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    if args.dry_run:
        print(f"\n[DryRun] Completed end-to-end smoke test in {time.time() - t_start:.1f}s")
        print(json.dumps({"dry_run": True, "version": RELEASE_VERSION, "manifest_path": str(manifest_path), "report_path": str(report_path), "lite_auroc": lite_metrics["pooled_auroc"], "standard_auroc": std_metrics["pooled_auroc"]}, indent=2))
        return 0

    # Upload Lite + eval_report + manifest + self-contained Teacher copy (Standard already uploaded right after Phase 2A)
    gcs_upload(lite_onnx_path, f"{release_prefix}/{lite_onnx_path.name}")
    gcs_upload(report_path, f"{release_prefix}/eval_report.json")
    gcs_upload(manifest_path, f"{release_prefix}/manifest.json")
    gcs_copy_blob(bucket, V2_0_TEACHER_BLOB, f"v{RELEASE_VERSION}/imacheck-teacher-v2.0.0-int8.onnx")

    if not gate_passed:
        gcs_write_json(
            {"blocked": True, "version": RELEASE_VERSION, "failures": gate_failures, "report": eval_report},
            f"{release_prefix}/gate_blocked_report.json",
            export_dir / "gate_blocked_report.json",
        )
        raise RuntimeError(f"v{RELEASE_VERSION} promotion BLOCKED by apples-to-apples gate: {gate_failures}")

    # Gate PASSED -> atomically promote latest.json and append to history.json!
    history: list[dict[str, Any]] = gcs_read_json(f"gs://{bucket}/history.json", default=[]) or []
    history.append(
        {
            "version": RELEASE_VERSION,
            "sequenceNumber": RELEASE_SEQUENCE_NUMBER,
            "createdAt": created_at,
            "num_samples": len(unique_train_recs),
            "lite_auroc": lite_metrics["pooled_auroc"],
            "standard_auroc": std_metrics["pooled_auroc"],
            "mean_accuracy": std_metrics["pooled_accuracy"],
        }
    )
    gcs_write_json(history, f"gs://{bucket}/history.json", export_dir / "history.json")
    gcs_write_json(
        {
            "version": RELEASE_VERSION,
            "sequenceNumber": RELEASE_SEQUENCE_NUMBER,
            "manifestUri": f"{release_prefix}/manifest.json",
            "updatedAt": created_at,
        },
        f"gs://{bucket}/latest.json",
        export_dir / "latest.json",
    )

    print(f"\n=== IMACHECK v{RELEASE_VERSION} 250K DISTILLATION PROMOTED in {time.time() - t_start:.1f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
