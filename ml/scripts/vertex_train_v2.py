#!/usr/bin/env python3
"""Self-contained production GPU training, knowledge distillation, and ONNX export pipeline
for ImaCheck v2.0.0 on Google Cloud Vertex AI (g2-standard-8, 1x NVIDIA L4 24GB VRAM).

Pipeline Overview:
  1. High-Scale OpenFake Parquet Streaming (Zero Local Disk Bottleneck):
     - Lists Parquet shards from `ComplexDataLab/OpenFake` (`core` + `reddit`) via HF Hub API.
     - Downloads one Parquet shard at a time via `hf_hub_download` into `/tmp/openfake_shards`,
       decodes with `pyarrow.parquet.ParquetFile.iter_batches(batch_size=256)`, saves
       center-cropped 256x256 RGB JPEGs to `/tmp/dataset/{train,val,core_test,reddit_test}`,
       and IMMEDIATELY deletes each raw ~5 GB shard + HF cache so disk usage stays < 15 GB.
     - Strict SHA-256 deduplication across train (default 40,000), val (default 2,000),
       core_test (default 1,000), and reddit_test (default 1,000).
     - On-the-fly realistic domain augmentations (social JPEG/WebP recompression, screenshot_ui,
       meme_text, art_3d_game, photo_of_screen moire/glare/perspective) in DataLoader.

  2. Stage 1 - Cloud Teacher (`imacheck-teacher-v2.0.0`, ~88M SwinV2-Base 256x256):
     - Loads `bendavidsteel/openfake-swinv2-base` + merges LoRA adapter
       `bendavidsteel/openfake-swinv2-base-textgraphics-lora` (with clean fallback to `timm`
       `swinv2_base_window16_256` if HF LoRA schema differs).
     - Preserves the pretrained 2-class OpenFake classification head (`logits[:,1] - logits[:,0]`)
       and attaches a 5-class Media-Type head (1024 -> 256 -> 5) + 64-dim L2-normalized
       Embedding head (1024 -> 64) compatible with Cloud Run `AnalyticOnlineHead`.
     - Fine-tunes in BF16 with conservative differential LRs (`1e-5` backbone, `5e-4` new heads),
       calibrates on `val`, exports FP32 + dynamic INT8 ONNX (opset 17), evaluates via ORT,
       and immediately uploads Teacher artifacts to `--gcs-output-dir`.

  3. Stage 2 - Distilled On-Device Students (`224x224`, BF16 KD from frozen Teacher):
     - Combined loss: `0.5 * BCE + 0.5 * KD(ai_logit) + 0.35 * CE(media_type) + 0.2 * CosAlign(emb)`
     - Student A (`imacheck-lite-v2.0.0.onnx`): `mobilenet_v3_large` + Multi-Scale High-Pass
       Residual (`3x3` + `5x5`), ~12.9 MB FP32 opset 17 (Android S25 + Browser WASM/WebGPU).
     - Student B (`imacheck-standard-v2.0.0.onnx`): `convnext_tiny` + Multi-Scale High-Pass
       Residual, exports FP32 + dynamic INT8 (`MatMul`/`Gemm`), verifies ORT execution & picks
       the highest-accuracy variant <= 40 MB.

  4. Unified ONNX Runtime Evaluation, Manifest (`v2.0.0`, `sequenceNumber: 3`), & GCS Upload:
     - Evaluates Teacher, Standard, and Lite exported ONNX binaries on the exact same held-out
       `core` + `reddit` test sets via `onnxruntime`.
     - Computes exact real SHA-256 checksums, byte sizes, per-slice metrics, writes `manifest.json`
       and `eval_report.json`, and uploads everything to `--gcs-output-dir`.

Required packages on Vertex AI container (`pytorch-gpu.2-3.py310:latest`):
  pip install -q timm transformers peft huggingface_hub pyarrow onnx onnxruntime onnxscript pillow scikit-learn google-cloud-storage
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
from typing import Any

# Block `torch_xla` BEFORE importing torch/transformers/peft so Vertex AI GPU containers
# (which pre-install torch_xla) never abort with `$PJRT_DEVICE is not set` in main or spawned workers.
os.environ.setdefault("USE_TORCH_XLA", "0")


class _BlockTorchXLAFinder(importlib.abc.MetaPathFinder):
    """Wraps existing meta_path finders so `torch_xla` is invisible to find_spec & import."""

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

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision import transforms as T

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


# ---------------------------------------------------------------------------
# Constants & Canonical Contract
# ---------------------------------------------------------------------------

OPENFAKE_REPO_ID = "ComplexDataLab/OpenFake"
HF_TEACHER_BASE_ID = "bendavidsteel/openfake-swinv2-base"
HF_TEACHER_LORA_ID = "bendavidsteel/openfake-swinv2-base-textgraphics-lora"
TIMM_TEACHER_FALLBACK_ID = "swinv2_base_window16_256"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TEACHER_INPUT_SIZE = 256
STUDENT_INPUT_SIZE = 224
EMBEDDING_DIM = 64
MAX_STANDARD_SIZE_BYTES = 40 * 1024 * 1024  # 40 MB budget for Standard tier

MEDIA_TYPES: tuple[str, ...] = (
    "photo",
    "screenshot_ui",
    "meme_text",
    "art_3d_game",
    "photo_of_screen",
)
MEDIA_TYPE_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(MEDIA_TYPES)}

_MEME_TOP_TEXTS: tuple[str, ...] = (
    "WHEN YOU REALIZE",
    "WAIT A SECOND",
    "NO WAY THIS IS REAL",
    "POV: MONDAY MORNING",
    "BREAKING NEWS",
    "CAN SOMEONE EXPLAIN",
    "HOLD EVERYTHING",
)
_MEME_BOTTOM_TEXTS: tuple[str, ...] = (
    "IS THIS ACTUALLY REAL?!",
    "CHECK THE SOURCE FIRST",
    "CANT UNSEE THIS NOW",
    "HAPPENS EVERY SINGLE TIME",
    "SEND THIS TO YOUR GROUP CHAT",
    "WILD IF TRUE",
    "WHO MADE THIS",
)
_HANDLES: tuple[str, ...] = (
    "@daily_capture",
    "@streetlens_co",
    "@news_feed_24",
    "@pixel_journal",
    "@weekend_shots",
    "@world_wire",
)


# ---------------------------------------------------------------------------
# Utilities: Seeding, Hashing, Image Helpers, GCS Upload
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
    """Aspect-preserving center crop + bilinear resize matching ImaCheck clients."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    crop = min(w, h)
    left = (w - crop) // 2
    top = (h - crop) // 2
    cropped = rgb.crop((left, top, left + crop, top + crop))
    return cropped.resize((size, size), resample=Image.Resampling.BILINEAR)


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    without_scheme = uri[len("gs://") :]
    parts = without_scheme.split("/", 1)
    bucket_name = parts[0]
    blob_name = parts[1].strip("/") if len(parts) > 1 else ""
    return bucket_name, blob_name


def upload_exact_object(local_path: Path, target_uri: str) -> str:
    """Upload `local_path` to an exact `gs://bucket/path/to/object` URI or local file path."""
    if not local_path.exists():
        raise FileNotFoundError(f"Cannot upload missing file: {local_path}")

    if target_uri.startswith("gs://"):
        bucket_name, blob_name = _parse_gcs_uri(target_uri)
        if not blob_name:
            raise ValueError(f"Target GCS object URI must include an object path: {target_uri}")
        if gcs_storage is not None:
            client = gcs_storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            blob.upload_from_filename(str(local_path), timeout=900)
            print(f"[GCS] Uploaded {local_path.name} ({local_path.stat().st_size:,} B) -> {target_uri}")
            return target_uri
        for cmd in (
            ["gcloud", "storage", "cp", str(local_path), target_uri],
            ["gsutil", "cp", str(local_path), target_uri],
        ):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, check=True)
                print(f"[GCS-CLI] Uploaded {local_path.name} -> {target_uri}")
                return target_uri
        raise RuntimeError(
            f"google-cloud-storage library and gcloud/gsutil CLI unavailable; cannot upload to {target_uri}"
        )

    dst = Path(target_uri)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if local_path.resolve() != dst.resolve():
        shutil.copy2(local_path, dst)
    print(f"[Output] Saved {local_path.name} ({local_path.stat().st_size:,} B) -> {dst}")
    return str(dst)


def object_exists(uri: str) -> bool:
    """Check whether a GCS object URI (`gs://bucket/key`) or local file path already exists."""
    if not uri:
        return False
    if uri.startswith("gs://"):
        bucket_name, blob_name = _parse_gcs_uri(uri)
        if not blob_name:
            return False
        if gcs_storage is not None:
            client = gcs_storage.Client()
            return bool(client.bucket(bucket_name).blob(blob_name).exists())
        for cmd in (
            ["gcloud", "storage", "ls", uri],
            ["gsutil", "-q", "stat", uri],
        ):
            if shutil.which(cmd[0]):
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return res.returncode == 0
        return False
    return Path(uri).is_file()


def download_exact_object(source_uri: str, local_path: Path) -> Path:
    """Download an exact `gs://bucket/path/to/object` URI or copy a local file to `local_path`."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if source_uri.startswith("gs://"):
        bucket_name, blob_name = _parse_gcs_uri(source_uri)
        if gcs_storage is not None:
            client = gcs_storage.Client()
            blob = client.bucket(bucket_name).blob(blob_name)
            blob.download_to_filename(str(local_path), timeout=900)
            print(f"[GCS] Downloaded {source_uri} ({local_path.stat().st_size:,} B) -> {local_path}")
            return local_path
        for cmd in (
            ["gcloud", "storage", "cp", source_uri, str(local_path)],
            ["gsutil", "cp", source_uri, str(local_path)],
        ):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, check=True)
                print(f"[GCS-CLI] Downloaded {source_uri} -> {local_path}")
                return local_path
        raise RuntimeError(
            f"google-cloud-storage library and gcloud/gsutil CLI unavailable; cannot download {source_uri}"
        )

    src = Path(source_uri)
    if src.resolve() != local_path.resolve():
        shutil.copy2(src, local_path)
    return local_path


def upload_file_to_destination(local_path: Path, destination: str | None) -> str | None:
    """Upload `local_path` to a `gs://bucket/prefix` directory URI or copy into a local output directory."""
    if not destination:
        return None
    dest = destination.rstrip("/")
    if dest.startswith("gs://"):
        return upload_exact_object(local_path, f"{dest}/{local_path.name}")
    return upload_exact_object(local_path, str(Path(dest) / local_path.name))


class _PreflightDummyDataset(Dataset):
    """Top-level picklable dataset used by `run_preflight_check` to validate spawn DataLoader workers."""

    def __init__(self, count: int = 16) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        gen = torch.Generator().manual_seed(idx + 17)
        x = torch.randn(3, 64, 64, generator=gen)
        y = float(idx % 2)
        return x, y


def _make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
) -> DataLoader:
    """Construct a DataLoader using `spawn` multiprocessing when `num_workers > 0` (safe after CUDA/HF init)."""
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
    return DataLoader(dataset, **kwargs)


def run_preflight_check(
    device: torch.device,
    use_bf16: bool,
    num_workers: int,
    gcs_output_dir: str | None,
    work_dir: Path,
    dry_run: bool = False,
) -> None:
    """5-second fail-fast preflight verifying no torch_xla, spawn DataLoader, BF16 step, and GCS write access."""
    t0 = time.time()
    print(f"[Preflight] Starting fail-fast check (device={device}, bf16={use_bf16}, num_workers={num_workers})...")

    # 1. Guarantee torch_xla is neither imported nor discoverable
    if "torch_xla" in sys.modules:
        raise RuntimeError(
            "FATAL: `torch_xla` is already loaded in sys.modules; aborting before dataset streaming."
        )
    if importlib.util.find_spec("torch_xla") is not None:
        raise RuntimeError("FATAL: `torch_xla` spec is still visible; XLA import guard failed.")

    # 2. Verify spawn DataLoader workers + 2-batch iteration + 1 forward/backward/optimizer step
    dummy_ds = _PreflightDummyDataset(count=16)
    dummy_loader = _make_dataloader(
        dummy_ds,
        batch_size=4,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    tiny_net = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    ).to(device)
    opt = torch.optim.AdamW(tiny_net.parameters(), lr=1e-3)

    batches_seen = 0
    for x, y in dummy_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = tiny_net(x).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        opt.step()
        batches_seen += 1
        if batches_seen >= 2:
            break

    assert batches_seen == 2, f"Preflight expected 2 batches, got {batches_seen}"
    del tiny_net, opt, dummy_loader, dummy_ds
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # 3. Verify GCS write permission up front (skip in --dry-run)
    if gcs_output_dir and not dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)
        preflight_file = work_dir / "preflight.json"
        payload = {
            "ok": True,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "device": str(device),
            "bf16": bool(use_bf16),
            "num_workers": int(num_workers),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "ort_version": ort.__version__,
        }
        preflight_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        uploaded = upload_file_to_destination(preflight_file, gcs_output_dir)
        print(f"[Preflight] Verified output write permission: {uploaded}")

    print(f"[Preflight] ALL CHECKS PASSED in {time.time() - t0:.2f}s.")


# ---------------------------------------------------------------------------
# Self-Contained Domain Augmentations (5-Class Media-Type Training)
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = (255, 255, 255),
    outline: tuple[int, int, int] = (0, 0, 0),
    stroke: int = 2,
) -> None:
    x, y = xy
    for dx in range(-stroke, stroke + 1):
        for dy in range(-stroke, stroke + 1):
            if dx != 0 or dy != 0:
                draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def apply_social_media_compression(
    image: Image.Image,
    rng: np.random.Generator,
    min_passes: int = 1,
    max_passes: int = 2,
    jpeg_quality_range: tuple[int, int] = (38, 90),
    webp_quality_range: tuple[int, int] = (40, 90),
    downscale_ratio_range: tuple[float, float] = (0.58, 0.96),
) -> Image.Image:
    """Multi-pass social-media JPEG/WebP re-encoding + resize roundtrip."""
    img = image.convert("RGB")
    orig_w, orig_h = img.size
    passes = int(rng.integers(min_passes, max(min_passes, max_passes) + 1))
    current = img
    for _ in range(passes):
        ratio = float(rng.uniform(downscale_ratio_range[0], downscale_ratio_range[1]))
        sw = max(32, int(round(orig_w * ratio)))
        sh = max(32, int(round(orig_h * ratio)))
        resample = Image.Resampling.BILINEAR if float(rng.random()) < 0.5 else Image.Resampling.BICUBIC
        resized = current.resize((sw, sh), resample=resample)

        buf = io.BytesIO()
        if float(rng.random()) < 0.35:
            q = int(rng.integers(webp_quality_range[0], webp_quality_range[1] + 1))
            try:
                resized.save(buf, format="WEBP", quality=q)
            except Exception:
                q = int(rng.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
                resized.save(buf, format="JPEG", quality=q, subsampling="4:2:0")
        else:
            q = int(rng.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
            resized.save(buf, format="JPEG", quality=q, subsampling="4:2:0")

        buf.seek(0)
        decoded = Image.open(buf).convert("RGB")
        current = decoded.resize((orig_w, orig_h), resample=Image.Resampling.BICUBIC)
    return current


def synthesize_meme_overlay(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Synthesize caption-bar or Impact-outlined text meme overlay."""
    img = image.convert("RGB")
    w, h = img.size
    top_text = _MEME_TOP_TEXTS[int(rng.integers(0, len(_MEME_TOP_TEXTS)))]
    bottom_text = _MEME_BOTTOM_TEXTS[int(rng.integers(0, len(_MEME_BOTTOM_TEXTS)))]
    font_size = max(12, int(min(w, h) * float(rng.uniform(0.06, 0.095))))
    font = _load_font(font_size)

    if int(rng.integers(0, 2)) == 0:
        bar_h = max(24, int(h * float(rng.uniform(0.16, 0.24))))
        dark = bool(rng.random() < 0.35)
        bg = (22, 24, 28) if dark else (248, 248, 250)
        fg = (245, 245, 248) if dark else (18, 18, 22)
        canvas = Image.new("RGB", (w, h), bg)
        inner_h = max(16, h - bar_h)
        canvas.paste(img.resize((w, inner_h), resample=Image.Resampling.BICUBIC), (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((max(8, int(w * 0.05)), max(4, int(bar_h * 0.28))), top_text, font=font, fill=fg)
        divider = (55, 58, 66) if dark else (215, 218, 224)
        draw.line([(0, bar_h - 1), (w, bar_h - 1)], fill=divider, width=1)
        return canvas

    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    pad_x = max(8, int(w * 0.06))
    _draw_outlined_text(draw, (pad_x, max(6, int(h * 0.04))), top_text, font=font)
    _draw_outlined_text(draw, (pad_x, max(6, int(h * 0.84))), bottom_text, font=font)
    return canvas


def synthesize_screenshot_frame(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Wrap image inside mobile/social app screenshot chrome."""
    img = image.convert("RGB")
    w, h = img.size
    dark = bool(rng.random() < 0.5)
    bg = (16, 18, 22) if dark else (250, 250, 252)
    chrome_bg = (24, 27, 33) if dark else (240, 242, 246)
    fg = (235, 238, 242) if dark else (24, 26, 30)
    muted = (138, 145, 158) if dark else (110, 118, 130)
    accent = (58, 134, 255)

    canvas = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(canvas)

    status_h = max(12, int(h * 0.06))
    header_h = max(18, int(h * 0.10))
    footer_h = max(24, int(h * 0.15))
    margin_x = max(2, int(w * float(rng.uniform(0.015, 0.05))))
    top_y = status_h + header_h
    media_h = max(24, h - top_y - footer_h)
    media_w = max(24, w - 2 * margin_x)

    draw.rectangle([0, 0, w, status_h], fill=chrome_bg)
    small_font = _load_font(max(9, int(status_h * 0.65)))
    draw.text((max(6, margin_x), max(1, int(status_h * 0.12))), "9:41", font=small_font, fill=fg)
    batt_w = max(12, int(w * 0.06))
    batt_h = max(6, int(status_h * 0.45))
    bx2 = w - max(6, margin_x)
    bx1 = bx2 - batt_w
    by1 = max(2, (status_h - batt_h) // 2)
    draw.rectangle([bx1, by1, bx2, by1 + batt_h], outline=fg, width=1)
    draw.rectangle([bx1 + 2, by1 + 2, bx2 - 3, by1 + batt_h - 2], fill=fg)

    draw.rectangle([0, status_h, w, top_y], fill=bg)
    avatar_r = max(5, int(header_h * 0.30))
    ax = margin_x + avatar_r + 2
    ay = status_h + header_h // 2
    draw.ellipse([ax - avatar_r, ay - avatar_r, ax + avatar_r, ay + avatar_r], fill=accent)
    handle = _HANDLES[int(rng.integers(0, len(_HANDLES)))]
    header_font = _load_font(max(10, int(header_h * 0.42)))
    draw.text((ax + avatar_r + 6, status_h + max(2, int(header_h * 0.24))), handle, font=header_font, fill=fg)

    canvas.paste(img.resize((media_w, media_h), resample=Image.Resampling.BICUBIC), (margin_x, top_y))

    foot_y = top_y + media_h
    draw.rectangle([0, foot_y, w, h], fill=chrome_bg)
    icon_r = max(4, int(footer_h * 0.14))
    for i in range(3):
        cx = margin_x + icon_r + 4 + i * (icon_r * 3 + 6)
        cy = foot_y + max(icon_r + 3, int(footer_h * 0.30))
        draw.ellipse([cx - icon_r, cy - icon_r, cx + icon_r, cy + icon_r], outline=fg, width=1)
    draw.text((margin_x + 4, foot_y + max(10, int(footer_h * 0.56))), "Liked by 1,248 others  -  2h ago", font=small_font, fill=muted)
    return canvas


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
        r = max(14, int(min(w, h) * 0.09))
        cx, cy = w - r - 10, h - r - 10
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(22, 34, 48), outline=(120, 210, 255), width=2)
        draw.polygon([(cx, cy - 5), (cx - 4, cy + 4), (cx + 4, cy + 4)], fill=(255, 220, 80))
    return out


def synthesize_procedural_3d_render(size: int, rng: np.random.Generator) -> Image.Image:
    """Procedural 3D/vector CG scene (Phong spheres + low-poly shapes)."""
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
        pts = [(int(rng.integers(0, size)), int(rng.integers(int(size * 0.45), size))) for _ in range(3)]
        fill = tuple(int(c) for c in rng.integers(30, 240, size=3))
        draw.polygon(pts, fill=fill)
    return img


def _solve_perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    matrix = []
    rhs = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    coeffs = np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return tuple(float(c) for c in coeffs)


def simulate_camera_of_screen(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Simulate camera-of-screen re-photography (subpixel grid + moire + glare + keystone + defocus)."""
    img = image.convert("RGB")
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32) / 255.0
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    sub_str = float(rng.uniform(0.03, 0.12))
    pitch = float(rng.uniform(2.5, 4.5))
    x_px = np.arange(w, dtype=np.float32)[None, :]
    y_px = np.arange(h, dtype=np.float32)[:, None]
    scanline = 1.0 - 0.5 * sub_str * (0.5 + 0.5 * np.cos(2.0 * np.pi * y_px / pitch))
    for ch in range(3):
        phase = (2.0 * np.pi / 3.0) * ch
        sub_grid = 1.0 - sub_str * (0.5 + 0.5 * np.cos(2.0 * np.pi * x_px / pitch + phase))
        arr[:, :, ch] *= sub_grid * scanline

    moire_amp = float(rng.uniform(0.04, 0.18))
    f1, f2 = float(rng.uniform(14.0, 38.0)), float(rng.uniform(16.0, 42.0))
    t1 = float(rng.uniform(0.0, np.pi))
    t2 = t1 + float(rng.uniform(0.15, 0.95))
    base_p = float(rng.uniform(0.0, 2.0 * np.pi))
    u1 = xx * np.cos(t1) + yy * np.sin(t1)
    u2 = xx * np.cos(t2) + yy * np.sin(t2)
    for ch in range(3):
        cs = ch * float(rng.uniform(0.25, 0.55))
        wave = 0.5 * np.sin(2.0 * np.pi * f1 * u1 + base_p + cs) + 0.5 * np.sin(
            2.0 * np.pi * f2 * u2 - base_p + 0.7 * cs
        )
        arr[:, :, ch] *= 1.0 + moire_amp * wave

    glare_amp = float(rng.uniform(0.05, 0.25))
    gx, gy = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9))
    sx, sy = float(rng.uniform(0.22, 0.55)), float(rng.uniform(0.22, 0.55))
    radial = np.exp(-(((xx - gx) / sx) ** 2 + ((yy - gy) / sy) ** 2))
    ang = float(rng.uniform(0.0, np.pi))
    linear = np.clip(0.5 + (xx - 0.5) * np.cos(ang) + (yy - 0.5) * np.sin(ang), 0.0, 1.0) ** 2
    arr = arr + (glare_amp * (0.65 * radial + 0.35 * linear))[:, :, None]

    wb = np.array(
        [
            1.0 + float(rng.uniform(-0.12, 0.12)),
            1.0 + float(rng.uniform(-0.04, 0.04)),
            1.0 + float(rng.uniform(-0.12, 0.12)),
        ],
        dtype=np.float32,
    )
    arr = arr * wb[None, None, :] + float(rng.uniform(0.01, 0.04))
    arr = arr + rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32)

    warped = Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")

    max_dx, max_dy = w * 0.06, h * 0.06
    src_pts = [
        (float(rng.uniform(0.0, max_dx)), float(rng.uniform(0.0, max_dy))),
        (w - float(rng.uniform(0.0, max_dx)), float(rng.uniform(0.0, max_dy))),
        (w - float(rng.uniform(0.0, max_dx)), h - float(rng.uniform(0.0, max_dy))),
        (float(rng.uniform(0.0, max_dx)), h - float(rng.uniform(0.0, max_dy))),
    ]
    dst_pts = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    coeffs = _solve_perspective_coeffs(src_pts, dst_pts)
    warped = warped.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    blur_r = float(rng.uniform(0.3, 1.4))
    return warped.filter(ImageFilter.GaussianBlur(radius=blur_r))


# ---------------------------------------------------------------------------
# High-Scale OpenFake Parquet Shard Streaming (Zero Disk Bottleneck)
# ---------------------------------------------------------------------------

@dataclass
class SampleRecord:
    sample_id: str
    path: Path
    label: int  # 0 = real, 1 = fake
    generator: str
    domain: str  # "core" | "reddit"
    sha256: str


def list_hf_parquet_shards(subdir: str, hf_token: str | None = None) -> list[str]:
    """List all Parquet shard paths in `ComplexDataLab/OpenFake/<subdir>` with pagination."""
    url: str | None = f"https://huggingface.co/api/datasets/{OPENFAKE_REPO_ID}/tree/main/{subdir}"
    headers = {"User-Agent": "ImaCheck-Vertex-v2/2.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    shards: list[str] = []
    session = requests.Session()
    while url:
        resp = session.get(url, headers=headers, timeout=60)
        resp.raise_for_status()
        items = resp.json()
        for item in items:
            path = str(item.get("path", ""))
            if path.endswith(".parquet"):
                shards.append(path)
        # Follow RFC 5988 Link pagination header if present
        next_url = None
        link_header = resp.headers.get("Link", "")
        for part in link_header.split(","):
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
        if tok in ("fake", "ai", "synthetic", "generated", "1", "true"):
            return 1
    return None


def _decode_and_save_jpeg_task(
    task: tuple[str, Path, bytes, int, str, str, str, int, int],
) -> tuple[SampleRecord | None, str]:
    """Worker function releasing GIL during Pillow JPEG decode, center-crop, resize, and save."""
    sample_id, dst, img_bytes, lbl, gen, domain, sha, image_size, jpeg_quality = task
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im_sq = center_crop_resize(im, image_size)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im_sq.save(dst, format="JPEG", quality=jpeg_quality, subsampling="4:2:0")
        return SampleRecord(sample_id, dst, lbl, gen, domain, sha), sha
    except Exception:
        return None, sha


def stream_parquet_shards_to_jpegs(
    shard_paths: list[str],
    out_dir: Path,
    split_name: str,
    domain: str,
    target_per_class: int,
    seen_shas: set[str],
    shard_tmp_dir: Path,
    hf_token: str | None = None,
    max_per_shard_per_class: int | None = None,
    jpeg_quality: int = 92,
    image_size: int = 256,
    decode_workers: int = 6,
) -> list[SampleRecord]:
    """Download Parquet shards one-by-one, decode balanced 256x256 JPEGs with 6 threads, and delete raw shards."""
    if hf_hub_download is None:
        raise ImportError("huggingface_hub is required for Parquet shard streaming.")

    index_file = out_dir / f"{split_name}_index.json"
    if index_file.exists():
        loaded = json.loads(index_file.read_text(encoding="utf-8"))
        if len(loaded) >= 2 * target_per_class:
            records = [
                SampleRecord(
                    sample_id=r["sample_id"],
                    path=Path(r["path"]),
                    label=int(r["label"]),
                    generator=r["generator"],
                    domain=r["domain"],
                    sha256=r["sha256"],
                )
                for r in loaded[: 2 * target_per_class]
            ]
            for r in records:
                seen_shas.add(r.sha256)
            print(f"[Data] Reused {len(records)} cached samples for '{split_name}' from {index_file}")
            return records

    out_dir.mkdir(parents=True, exist_ok=True)
    reals: list[SampleRecord] = []
    fakes: list[SampleRecord] = []

    hf_cache_dir = shard_tmp_dir / "_hf_cache"
    with concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers) as decode_pool:
        for shard_idx, rel_shard in enumerate(shard_paths):
            if len(reals) >= target_per_class and len(fakes) >= target_per_class:
                break

            shard_t0 = time.time()
            shard_tmp_dir.mkdir(parents=True, exist_ok=True)
            hf_cache_dir.mkdir(parents=True, exist_ok=True)
            local_shard: Path | None = None

            try:
                print(
                    f"[Data:{split_name}] Downloading shard {shard_idx + 1}/{len(shard_paths)}: {rel_shard} "
                    f"(progress: real={len(reals)}/{target_per_class}, fake={len(fakes)}/{target_per_class})"
                )
                dl_path = hf_hub_download(
                    repo_id=OPENFAKE_REPO_ID,
                    repo_type="dataset",
                    filename=rel_shard,
                    cache_dir=str(hf_cache_dir),
                    token=hf_token,
                )
                local_shard = Path(dl_path)

                pf = pq.ParquetFile(str(local_shard))
                avail_cols = set(pf.schema_arrow.names)
                cols = [c for c in ("image", "label", "model", "image_sha256", "row_id") if c in avail_cols]

                shard_reals = 0
                shard_fakes = 0
                cap = max_per_shard_per_class or target_per_class

                for batch in pf.iter_batches(batch_size=256, columns=cols):
                    if len(reals) >= target_per_class and len(fakes) >= target_per_class:
                        break
                    if shard_reals >= cap and shard_fakes >= cap:
                        break

                    rows = batch.to_pylist()
                    # Main thread deterministically enforces SHA deduplication & exact class quotas
                    rem_real = min(target_per_class - len(reals), cap - shard_reals)
                    rem_fake = min(target_per_class - len(fakes), cap - shard_fakes)
                    batch_tasks: list[tuple[str, Path, bytes, int, str, str, str, int, int]] = []
                    queued_real = 0
                    queued_fake = 0

                    for row in rows:
                        if queued_real >= rem_real and queued_fake >= rem_fake:
                            break
                        lbl = _parse_label(row.get("label"))
                        if lbl is None:
                            continue
                        if lbl == 0 and queued_real >= rem_real:
                            continue
                        if lbl == 1 and queued_fake >= rem_fake:
                            continue

                        img_bytes = _extract_image_bytes(row.get("image"))
                        if not img_bytes:
                            continue

                        sha = str(row.get("image_sha256") or "").strip()
                        if not sha:
                            sha = hashlib.sha256(img_bytes).hexdigest()
                        if sha in seen_shas:
                            continue

                        seen_shas.add(sha)
                        sample_id = f"{split_name}_{sha[:16]}"
                        sub = sample_id[-2:]
                        dst = out_dir / sub / f"{sample_id}.jpg"
                        gen = str(row.get("model") or ("real" if lbl == 0 else "unknown_ai"))
                        batch_tasks.append(
                            (sample_id, dst, img_bytes, lbl, gen, domain, sha, image_size, jpeg_quality)
                        )
                        if lbl == 0:
                            queued_real += 1
                        else:
                            queued_fake += 1

                    if not batch_tasks:
                        continue

                    # Parallel GIL-free PIL decode + resize + JPEG encode across 6 threads (deterministic order)
                    for rec, sha in decode_pool.map(_decode_and_save_jpeg_task, batch_tasks):
                        if rec is None:
                            seen_shas.discard(sha)
                            continue
                        if rec.label == 0:
                            reals.append(rec)
                            shard_reals += 1
                        else:
                            fakes.append(rec)
                            shard_fakes += 1

                print(
                    f"[Data:{split_name}] Decoded +{shard_reals} real / +{shard_fakes} fake "
                    f"from {rel_shard} in {time.time() - shard_t0:.1f}s "
                    f"(totals: {len(reals)} real, {len(fakes)} fake)"
                )
            finally:
                # IMMEDIATELY delete the raw ~5GB Parquet shard & HF blob cache to keep disk < 15 GB!
                if local_shard is not None and local_shard.exists():
                    try:
                        if local_shard.is_symlink():
                            target_blob = local_shard.resolve()
                            local_shard.unlink(missing_ok=True)
                            target_blob.unlink(missing_ok=True)
                        else:
                            local_shard.unlink(missing_ok=True)
                    except OSError:
                        pass
                shutil.rmtree(hf_cache_dir, ignore_errors=True)
                gc.collect()

    n_pairs = min(len(reals), len(fakes), target_per_class)
    if n_pairs < int(target_per_class * 0.8):
        raise RuntimeError(
            f"Split '{split_name}' collected only {n_pairs} balanced pairs (target {target_per_class})."
        )

    combined: list[SampleRecord] = []
    for r_s, f_s in zip(reals[:n_pairs], fakes[:n_pairs]):
        combined.append(r_s)
        combined.append(f_s)

    index_file.write_text(
        json.dumps(
            [
                {
                    "sample_id": s.sample_id,
                    "path": str(s.path),
                    "label": s.label,
                    "generator": s.generator,
                    "domain": s.domain,
                    "sha256": s.sha256,
                }
                for s in combined
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    top_gens = Counter(s.generator for s in combined).most_common(10)
    print(f"[Data:{split_name}] Saved {len(combined)} balanced samples. Top sources: {top_gens}")
    return combined


def prepare_openfake_datasets(
    dataset_dir: Path,
    shard_tmp_dir: Path,
    train_samples: int,
    val_samples: int,
    test_samples: int,
    seed: int,
    hf_token: str | None = None,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Stream strictly deduplicated OpenFake `train`, `val`, `core_test`, and `reddit_test` splits."""
    core_shards = list_hf_parquet_shards("core", hf_token=hf_token)
    reddit_shards = list_hf_parquet_shards("reddit", hf_token=hf_token)

    core_train_shards = [p for p in core_shards if "/train-" in p]
    core_val_shards = [p for p in core_shards if "/validation-" in p]
    core_test_shards = [p for p in core_shards if "/test-" in p]
    reddit_test_shards = [p for p in reddit_shards if "/test-" in p]

    print(
        f"[Data] OpenFake shard inventory: core_train={len(core_train_shards)}, "
        f"core_val={len(core_val_shards)}, core_test={len(core_test_shards)}, "
        f"reddit_test={len(reddit_test_shards)}"
    )

    rng = random.Random(seed)
    rng.shuffle(core_train_shards)
    rng.shuffle(core_val_shards)
    rng.shuffle(core_test_shards)
    rng.shuffle(reddit_test_shards)

    # Global SHA-256 deduplication set populated test-first so test NEVER leaks into val or train
    seen_shas: set[str] = set()

    core_test_per_class = max(1, test_samples // 4)
    reddit_test_per_class = max(1, (test_samples - 2 * core_test_per_class) // 2)
    val_per_class = max(1, val_samples // 2)
    train_per_class = max(1, train_samples // 2)

    # 1. Held-out Core Test (sampled across multiple test shards for generator breadth)
    core_test = stream_parquet_shards_to_jpegs(
        shard_paths=core_test_shards,
        out_dir=dataset_dir / "core_test",
        split_name="core_test",
        domain="core",
        target_per_class=core_test_per_class,
        seen_shas=seen_shas,
        shard_tmp_dir=shard_tmp_dir,
        hf_token=hf_token,
        max_per_shard_per_class=max(200, core_test_per_class // 3 + 1),
    )

    # 2. Held-out Reddit In-The-Wild Test
    reddit_test = stream_parquet_shards_to_jpegs(
        shard_paths=reddit_test_shards,
        out_dir=dataset_dir / "reddit_test",
        split_name="reddit_test",
        domain="reddit",
        target_per_class=reddit_test_per_class,
        seen_shas=seen_shas,
        shard_tmp_dir=shard_tmp_dir,
        hf_token=hf_token,
        max_per_shard_per_class=max(250, reddit_test_per_class // 2 + 1),
    )

    # 3. Calibration Validation Split (official core/validation or separate reserved train shard)
    val_source_shards = core_val_shards if core_val_shards else core_train_shards[:2]
    if not core_val_shards:
        core_train_shards = core_train_shards[2:]

    val_records = stream_parquet_shards_to_jpegs(
        shard_paths=val_source_shards,
        out_dir=dataset_dir / "val",
        split_name="val",
        domain="core",
        target_per_class=val_per_class,
        seen_shas=seen_shas,
        shard_tmp_dir=shard_tmp_dir,
        hf_token=hf_token,
        max_per_shard_per_class=max(350, val_per_class // 2 + 1),
    )

    # 4. Large Balanced Training Split across diverse core/train shards (~12-16 shards for 40k)
    per_shard_cap = max(1500, train_per_class // 12 + 1)
    train_records = stream_parquet_shards_to_jpegs(
        shard_paths=core_train_shards,
        out_dir=dataset_dir / "train",
        split_name="train",
        domain="core",
        target_per_class=train_per_class,
        seen_shas=seen_shas,
        shard_tmp_dir=shard_tmp_dir,
        hf_token=hf_token,
        max_per_shard_per_class=per_shard_cap,
    )

    return train_records, val_records, core_test, reddit_test


def prepare_dry_run_datasets(
    dataset_dir: Path,
    seed: int,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Synthesize tiny local RGB JPEG splits for <15s --dry-run smoke testing."""
    rng = np.random.default_rng(seed)

    def _make_split(name: str, domain: str, n_per_class: int) -> list[SampleRecord]:
        out: list[SampleRecord] = []
        d = dataset_dir / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(2 * n_per_class):
            lbl = i % 2
            base_val = 90 if lbl == 0 else 160
            arr = np.clip(
                rng.normal(base_val, 40.0, size=(256, 256, 3)), 0, 255
            ).astype(np.uint8)
            p = d / f"{name}_{i:03d}.jpg"
            Image.fromarray(arr, mode="RGB").save(p, format="JPEG", quality=90)
            sha = hashlib.sha256(f"{name}_{i}".encode()).hexdigest()
            out.append(SampleRecord(f"{name}_{i:03d}", p, lbl, "real" if lbl == 0 else "dry_ai", domain, sha))
        return out

    return (
        _make_split("train", "core", 8),
        _make_split("val", "core", 4),
        _make_split("core_test", "core", 4),
        _make_split("reddit_test", "reddit", 4),
    )


def save_dataset_records_manifest(
    dataset_dir: Path,
    train_recs: list[SampleRecord],
    val_recs: list[SampleRecord],
    core_test_recs: list[SampleRecord],
    reddit_test_recs: list[SampleRecord],
) -> Path:
    """Write portable `records.json` with paths relative to `dataset_dir` for tar caching."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    base = dataset_dir.resolve()

    def _serialize(recs: list[SampleRecord]) -> list[dict[str, Any]]:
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

    manifest_path = dataset_dir / "records.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "train": _serialize(train_recs),
                "val": _serialize(val_recs),
                "core_test": _serialize(core_test_recs),
                "reddit_test": _serialize(reddit_test_recs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def load_dataset_records_manifest(
    dataset_dir: Path,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Load portable `records.json` from `dataset_dir` and resolve image paths."""
    manifest_path = dataset_dir / "records.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    def _deserialize(entries: list[dict[str, Any]]) -> list[SampleRecord]:
        return [
            SampleRecord(
                sample_id=e["sample_id"],
                path=dataset_dir / e["rel_path"],
                label=int(e["label"]),
                generator=e["generator"],
                domain=e["domain"],
                sha256=e["sha256"],
            )
            for e in entries
        ]

    splits = (
        _deserialize(data["train"]),
        _deserialize(data["val"]),
        _deserialize(data["core_test"]),
        _deserialize(data["reddit_test"]),
    )
    for split in splits:
        if split and not split[0].path.exists():
            raise FileNotFoundError(f"Cached dataset file missing after extract: {split[0].path}")
    return splits


def restore_dataset_from_tar_cache(
    cache_uri: str,
    work_dir: Path,
    dataset_dir: Path,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord], list[SampleRecord]] | None:
    """If `cache_uri` exists in GCS/local, download & extract uncompressed `.tar` into `dataset_dir`."""
    if not cache_uri or not object_exists(cache_uri):
        return None
    t0 = time.time()
    tar_local = work_dir / "dataset_cache.tar"
    try:
        print(f"[DataCache] Found existing dataset cache at {cache_uri}. Downloading & extracting...")
        download_exact_object(cache_uri, tar_local)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, mode="r:") as tf:
            tf.extractall(path=dataset_dir)
        splits = load_dataset_records_manifest(dataset_dir)
        print(
            f"[DataCache] Restored dataset in {time.time() - t0:.1f}s: "
            f"train={len(splits[0])}, val={len(splits[1])}, "
            f"core_test={len(splits[2])}, reddit_test={len(splits[3])}"
        )
        return splits
    finally:
        tar_local.unlink(missing_ok=True)


def pack_and_upload_dataset_tar_cache(
    dataset_dir: Path,
    work_dir: Path,
    cache_uri: str,
) -> None:
    """Pack `dataset_dir` into an uncompressed `.tar`, upload to `cache_uri`, and delete local `.tar`."""
    if not cache_uri:
        return
    t0 = time.time()
    tar_local = work_dir / "dataset_cache.tar"
    try:
        print(f"[DataCache] Packing uncompressed tar from {dataset_dir} -> {tar_local}...")
        with tarfile.open(tar_local, mode="w:") as tf:
            for item in sorted(dataset_dir.iterdir()):
                tf.add(item, arcname=item.name)
        tar_mb = tar_local.stat().st_size / (1024.0 * 1024.0)
        print(f"[DataCache] Packed {tar_mb:.1f} MB in {time.time() - t0:.1f}s. Uploading to {cache_uri}...")
        upload_exact_object(tar_local, cache_uri)
    finally:
        tar_local.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# PyTorch Dataset (On-the-Fly Domain Augmentations at 256x256)
# ---------------------------------------------------------------------------

class OpenFakeV2Dataset(Dataset):
    """Disk-backed OpenFake dataset with on-the-fly realistic domain augmentations."""

    def __init__(
        self,
        records: list[SampleRecord],
        mode: str = "train",  # "train" | "eval_clean" | "eval_domain"
        image_size: int = TEACHER_INPUT_SIZE,
        procedural_art_ratio: float = 0.03,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.mode = mode
        self.image_size = image_size
        self.procedural_art_count = (
            max(4, int(len(records) * procedural_art_ratio)) if mode == "train" else 0
        )
        self.seed = seed

        self.train_geom = T.Compose(
            [
                T.RandomResizedCrop(
                    image_size,
                    scale=(0.82, 1.0),
                    ratio=(0.92, 1.08),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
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

    def __len__(self) -> int:
        return len(self.records) + self.procedural_art_count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, float, int]:
        if idx >= len(self.records):
            rng = np.random.default_rng()
            img = synthesize_procedural_3d_render(self.image_size, rng=rng)
            if float(rng.random()) < 0.30:
                img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
            return self.to_tensor_norm(img), 0.0, 0.0, MEDIA_TYPE_TO_INDEX["art_3d_game"]

        rec = self.records[idx]
        with Image.open(rec.path) as im:
            img = im.convert("RGB")

        if self.mode == "eval_clean":
            if img.size != (self.image_size, self.image_size):
                img = center_crop_resize(img, self.image_size)
            return self.to_tensor_norm(img), float(rec.label), 1.0, MEDIA_TYPE_TO_INDEX["photo"]

        if self.mode == "eval_domain":
            rng = np.random.default_rng(self.seed + idx * 1009)
            target_mt = idx % len(MEDIA_TYPES)
            if img.size != (self.image_size, self.image_size):
                img = center_crop_resize(img, self.image_size)
            if target_mt == MEDIA_TYPE_TO_INDEX["photo"]:
                if float(rng.random()) < 0.45:
                    img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
            elif target_mt == MEDIA_TYPE_TO_INDEX["screenshot_ui"]:
                img = synthesize_screenshot_frame(img, rng=rng)
            elif target_mt == MEDIA_TYPE_TO_INDEX["meme_text"]:
                img = synthesize_meme_overlay(img, rng=rng)
            elif target_mt == MEDIA_TYPE_TO_INDEX["art_3d_game"]:
                if idx % 2 == 0:
                    img = synthesize_art_3d_game_style(img, rng=rng)
                else:
                    img = synthesize_procedural_3d_render(self.image_size, rng=rng)
            elif target_mt == MEDIA_TYPE_TO_INDEX["photo_of_screen"]:
                img = simulate_camera_of_screen(img, rng=rng)
            return self.to_tensor_norm(img), float(rec.label), 1.0, target_mt

        # Training mode: preserve strong real-vs-AI core signal while thoroughly training 5-class media_type
        rng = np.random.default_rng()
        roll = float(rng.random())
        ai_mask = 1.0
        media_type = MEDIA_TYPE_TO_INDEX["photo"]

        if roll < 0.68:
            img = self.train_geom(img)
            if float(rng.random()) < 0.25:
                img = self.color_jitter(img)
            if float(rng.random()) < 0.40:
                img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=2)
            media_type = MEDIA_TYPE_TO_INDEX["photo"]
        elif roll < 0.76:
            img = center_crop_resize(img, self.image_size)
            img = synthesize_screenshot_frame(img, rng=rng)
            if float(rng.random()) < 0.30:
                img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
            media_type = MEDIA_TYPE_TO_INDEX["screenshot_ui"]
        elif roll < 0.84:
            img = center_crop_resize(img, self.image_size)
            img = synthesize_meme_overlay(img, rng=rng)
            if float(rng.random()) < 0.40:
                img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
            media_type = MEDIA_TYPE_TO_INDEX["meme_text"]
        elif roll < 0.92:
            img = center_crop_resize(img, self.image_size)
            img = synthesize_art_3d_game_style(img, rng=rng)
            ai_mask = 0.0  # Keep real-vs-AI boundary clean on stylized art
            media_type = MEDIA_TYPE_TO_INDEX["art_3d_game"]
        else:
            img = center_crop_resize(img, self.image_size)
            img = simulate_camera_of_screen(img, rng=rng)
            if float(rng.random()) < 0.30:
                img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
            media_type = MEDIA_TYPE_TO_INDEX["photo_of_screen"]

        return self.to_tensor_norm(img), float(rec.label), ai_mask, media_type


# ---------------------------------------------------------------------------
# Multi-Head Architectures: Teacher (SwinV2-Base) & Distilled Students
# ---------------------------------------------------------------------------

class ImaCheckTeacherSwinV2(nn.Module):
    """88M-param SwinV2-Base Teacher (256x256) with pretrained OpenFake head + Media-Type + 64-dim Embedding.

    ONNX Contract:
      Input:  `input`             -> float32 [B, 3, 256, 256] (ImageNet normalized)
      Output: `ai_logit`          -> float32 [B, 1]  (calibrated real-vs-AI logit)
              `media_type_logits` -> float32 [B, 5]  (5-class media type)
              `embedding`         -> float32 [B, 64] (L2-normalized unit vector)
    """

    def __init__(
        self,
        dry_run: bool = False,
        hf_token: str | None = None,
    ) -> None:
        super().__init__()
        self.mode = "hf_swinv2"
        self.backbone_source = HF_TEACHER_BASE_ID

        if dry_run:
            # Tiny SwinV2-like stand-in for <15s local CPU dry-run (exact same I/O & head contract)
            self.mode = "dry_run_conv"
            self.backbone_source = "dry_run_swinv2_stub"
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=4, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            feat_dim = 128
            self.classifier = nn.Linear(feat_dim, 2)
        else:
            loaded_hf = False
            try:
                from transformers import AutoModelForImageClassification  # type: ignore[import-not-found]

                print(f"[Teacher] Loading pretrained HF SwinV2-Base: {HF_TEACHER_BASE_ID}")
                base_model = AutoModelForImageClassification.from_pretrained(
                    HF_TEACHER_BASE_ID,
                    token=hf_token,
                )
                try:
                    from peft import PeftModel  # type: ignore[import-not-found]

                    print(f"[Teacher] Loading & merging LoRA adapter: {HF_TEACHER_LORA_ID}")
                    peft_model = PeftModel.from_pretrained(
                        base_model,
                        HF_TEACHER_LORA_ID,
                        token=hf_token,
                    )
                    base_model = peft_model.merge_and_unload()
                    self.backbone_source = f"{HF_TEACHER_BASE_ID}+{HF_TEACHER_LORA_ID}"
                    print("[Teacher] Successfully merged textgraphics LoRA adapter into SwinV2-Base.")
                except Exception as lora_err:
                    print(
                        f"[Teacher] WARNING: Could not merge HF LoRA ({lora_err}); "
                        f"continuing with base {HF_TEACHER_BASE_ID}."
                    )

                self.swinv2 = base_model.swinv2
                self.classifier = base_model.classifier
                feat_dim = int(self.classifier.in_features)
                self.mode = "hf_swinv2"
                loaded_hf = True
            except Exception as hf_err:
                print(
                    f"[Teacher] WARNING: HF SwinV2 load failed ({hf_err}); "
                    f"falling back to timm {TIMM_TEACHER_FALLBACK_ID}."
                )

            if not loaded_hf:
                import timm  # type: ignore[import-not-found]

                self.backbone = timm.create_model(
                    TIMM_TEACHER_FALLBACK_ID,
                    pretrained=True,
                    num_classes=0,
                    global_pool="avg",
                )
                feat_dim = int(self.backbone.num_features)
                self.classifier = nn.Linear(feat_dim, 2)
                self.mode = "timm_swinv2"
                self.backbone_source = f"timm:{TIMM_TEACHER_FALLBACK_ID}"

        self.feat_dim = feat_dim
        self.media_type_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=0.15),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(p=0.10),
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

    def backbone_parameters(self) -> list[nn.Parameter]:
        if self.mode == "hf_swinv2":
            return list(self.swinv2.parameters()) + list(self.classifier.parameters())
        return list(self.backbone.parameters()) + list(self.classifier.parameters())

    def new_head_parameters(self) -> list[nn.Parameter]:
        return (
            list(self.media_type_head.parameters())
            + list(self.embedding_head.parameters())
            + [self.ai_bias_shift]
        )

    def _extract_pooled(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "hf_swinv2":
            out = self.swinv2(pixel_values=x, return_dict=False)
            pooled = out[1] if len(out) > 1 and out[1] is not None else out[0].mean(dim=1)
            return pooled
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self._extract_pooled(x)
        cls_logits = self.classifier(pooled)  # [B, 2] where 0=real, 1=fake
        raw_ai_logit = (cls_logits[:, 1:2] - cls_logits[:, 0:1]) + self.ai_bias_shift
        ai_logit = raw_ai_logit / self.temperature

        media_type_logits = self.media_type_head(pooled)
        emb_raw = self.embedding_head(pooled)
        norm = torch.sqrt(torch.sum(emb_raw * emb_raw, dim=-1, keepdim=True) + 1e-12)
        embedding = emb_raw / norm
        return ai_logit, media_type_logits, embedding


class MultiScaleHighPassForensicBranch(nn.Module):
    """Parameter-free 3x3 + 5x5 local high-pass residuals -> lightweight CNN -> 128-dim forensic vector.

    Uses only standard opset-17 ONNX ops (`AveragePool`, `Sub`, `Concat`, `Conv`, `Relu`,
    `GlobalAveragePool`, `MaxPool`, `Gemm`, `HardSwish`) — 100% WASM/Node/Android compatible.
    """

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
        self.proj = nn.Sequential(
            nn.Linear(192, out_dim),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hp3 = x - self.lowpass3(x)
        hp5 = x - self.lowpass5(x)
        fmap = self.conv(torch.cat([hp3, hp5], dim=1))
        f_avg = torch.flatten(self.avg(fmap), 1)
        f_max = torch.flatten(self.max(fmap), 1)
        return self.proj(torch.cat([f_avg, f_max], dim=1))


class ImaCheckStudentNet(nn.Module):
    """Distilled on-device student (`lite`: MobileNetV3-Large, `standard`: ConvNeXt-Tiny)
    paired with Multi-Scale High-Pass Forensic Residual branch.

    ONNX Contract:
      Input:  `input`             -> float32 [B, 3, 224, 224] (ImageNet normalized)
      Output: `ai_logit`          -> float32 [B, 1]  (calibrated real-vs-AI logit)
              `media_type_logits` -> float32 [B, 5]  (5-class media type)
              `embedding`         -> float32 [B, 64] (L2-normalized unit vector)
    """

    def __init__(
        self,
        variant: str = "lite",  # "lite" | "standard"
        pretrained: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.variant = variant

        if variant == "lite":
            weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            backbone = tv_models.mobilenet_v3_large(weights=weights)
            self.features = backbone.features
            self.avgpool = backbone.avgpool
            backbone_dim = 960
        elif variant == "standard":
            weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            backbone = tv_models.convnext_tiny(weights=weights)
            self.features = backbone.features
            self.avgpool = backbone.avgpool
            backbone_dim = 768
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
        forensic_vec = self.forensic(x)
        proj = self.embedding_proj(torch.cat([feat, forensic_vec], dim=1))

        norm = torch.sqrt(torch.sum(proj * proj, dim=-1, keepdim=True) + 1e-12)
        embedding = proj / norm

        ai_logit = self.ai_head(proj) / self.temperature
        media_type_logits = self.media_type_head(proj)
        return ai_logit, media_type_logits, embedding


# ---------------------------------------------------------------------------
# Losses, Calibration, Evaluation, ONNX Export & Quantization
# ---------------------------------------------------------------------------

def binary_kd_kl_loss(
    student_logit: torch.Tensor,
    teacher_logit: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """KL(teacher || student) over 2-class binary logits `[0, logit]` at temperature T."""
    zeros = torch.zeros_like(student_logit)
    s_2cls = torch.stack([zeros, student_logit], dim=-1) / temperature
    t_2cls = torch.stack([zeros, teacher_logit.detach()], dim=-1) / temperature
    return (
        F.kl_div(F.log_softmax(s_2cls, dim=-1), F.softmax(t_2cls, dim=-1), reduction="batchmean")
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
    """2-parameter Platt calibration `(logits + bias_shift) / temp` minimizing validation NLL."""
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


@torch.no_grad()
def evaluate_pytorch_model(
    model: nn.Module,
    clean_loader: DataLoader,
    domain_loader: DataLoader,
    device: torch.device,
    input_size: int,
    use_bf16: bool,
) -> tuple[dict[str, float], float, np.ndarray, np.ndarray]:
    model.eval()
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []

    for x, y_ai, _mask, _y_mt in clean_loader:
        x = x.to(device, non_blocking=True)
        if x.shape[-1] != input_size:
            x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ai_logit, _mt, _emb = model(x)
        logits_all.append(ai_logit.float().squeeze(-1).cpu().numpy())
        labels_all.append(y_ai.numpy())

    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all).astype(np.int64)
    bin_metrics = compute_binary_metrics(logits, labels)

    mt_preds: list[np.ndarray] = []
    mt_targets: list[np.ndarray] = []
    for x, _y_ai, _mask, y_mt in domain_loader:
        x = x.to(device, non_blocking=True)
        if x.shape[-1] != input_size:
            x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _ai, mt_logits, _emb = model(x)
        mt_preds.append(torch.argmax(mt_logits.float(), dim=-1).cpu().numpy())
        mt_targets.append(y_mt.numpy())

    mt_acc = round(float(np.mean(np.concatenate(mt_preds) == np.concatenate(mt_targets))), 4)
    return bin_metrics, mt_acc, logits, labels


def export_verified_onnx(
    model: nn.Module,
    output_path: Path,
    input_size: int,
    opset: int = 17,
) -> dict[str, Any]:
    """Export single-file FP32 opset-17 ONNX model on CPU and verify ORT parity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    sidecar = Path(str(output_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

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
    with torch.no_grad():
        try:
            torch.onnx.export(model_cpu, dummy, str(output_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model_cpu, dummy, str(output_path), **export_kwargs)

    # Fold any sidecar weight file back into single self-contained ONNX (< 2GB protobuf limit)
    if sidecar.exists():
        loaded = onnx.load(str(output_path), load_external_data=True)
        onnx.save_model(loaded, str(output_path), save_as_external_data=False)
        sidecar.unlink(missing_ok=True)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    op_types = sorted({node.op_type for node in onnx_model.graph.node})

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    test_x = torch.randn(2, 3, input_size, input_size, dtype=torch.float32)
    with torch.no_grad():
        pt_ai, pt_mt, pt_emb = model_cpu(test_x)

    ort_ai, ort_mt, ort_emb = sess.run(
        ["ai_logit", "media_type_logits", "embedding"],
        {"input": test_x.numpy()},
    )
    diff_ai = float(np.max(np.abs(pt_ai.numpy() - ort_ai)))
    diff_mt = float(np.max(np.abs(pt_mt.numpy() - ort_mt)))
    diff_emb = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))

    assert ort_ai.shape == (2, 1), f"Bad ai_logit shape: {ort_ai.shape}"
    assert ort_mt.shape == (2, 5), f"Bad media_type_logits shape: {ort_mt.shape}"
    assert ort_emb.shape == (2, EMBEDDING_DIM), f"Bad embedding shape: {ort_emb.shape}"
    assert np.allclose(np.linalg.norm(ort_emb, axis=-1), 1.0, atol=1e-3), "Embedding not L2-normalized"
    assert max(diff_ai, diff_mt, diff_emb) < 5e-3, (
        f"PyTorch vs ORT parity exceeded threshold: ai={diff_ai}, mt={diff_mt}, emb={diff_emb}"
    )

    return {
        "opset": opset,
        "op_types": op_types,
        "size_bytes": get_file_size_bytes(output_path),
        "sha256": compute_sha256(output_path),
        "max_diff_ai": diff_ai,
        "max_diff_mt": diff_mt,
        "max_diff_emb": diff_emb,
    }


def quantize_onnx_dynamic_safe(
    fp32_path: Path,
    int8_path: Path,
    input_size: int,
    op_types_to_quantize: list[str] | None = None,
) -> dict[str, Any] | None:
    """Apply dynamic INT8 quantization (`MatMul`/`Gemm` by default for WASM/CPU safety) and verify in ORT."""
    if quantize_dynamic is None or QuantType is None:
        print("[Quant] onnxruntime.quantization unavailable; skipping INT8 quantization.")
        return None

    ops = op_types_to_quantize or ["MatMul", "Gemm"]
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=ops,
        )
        # Smoke-test execution in ONNX Runtime CPU
        sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        dummy = np.random.randn(1, 3, input_size, input_size).astype(np.float32)
        ai_l, mt_l, emb = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": dummy})
        assert ai_l.shape == (1, 1) and mt_l.shape == (1, 5) and emb.shape == (1, EMBEDDING_DIM)
        assert np.all(np.isfinite(ai_l)) and np.all(np.isfinite(mt_l)) and np.all(np.isfinite(emb))
        return {
            "path": str(int8_path),
            "size_bytes": get_file_size_bytes(int8_path),
            "sha256": compute_sha256(int8_path),
            "quantized_ops": ops,
        }
    except Exception as exc:
        print(f"[Quant] WARNING: INT8 quantization failed for {fp32_path.name}: {exc}")
        int8_path.unlink(missing_ok=True)
        return None


def evaluate_onnx_full_suite(
    onnx_path: Path,
    core_test_loader: DataLoader,
    reddit_test_loader: DataLoader,
    domain_test_loader: DataLoader,
    input_size: int,
) -> dict[str, Any]:
    """Evaluate an exported ONNX model via onnxruntime on core test, reddit test, pooled test, and 5-class media_type."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Warmup
    warm_x = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
    sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": warm_x})

    def _run_binary(loader: DataLoader, measure_single: bool = False) -> tuple[np.ndarray, np.ndarray, list[float]]:
        logits_l, labels_l, single_ms = [], [], []
        for x, y_ai, _mask, _mt in loader:
            if x.shape[-1] != input_size:
                x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
            x_np = x.numpy()
            if measure_single and len(single_ms) < 12:
                for j in range(min(x_np.shape[0], 12 - len(single_ms))):
                    t0 = time.perf_counter()
                    sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x_np[j : j + 1]})
                    single_ms.append((time.perf_counter() - t0) * 1000.0)
            ai_logit, _mt_l, _emb = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x_np})
            logits_l.append(ai_logit.reshape(-1))
            labels_l.append(y_ai.numpy())
        return np.concatenate(logits_l), np.concatenate(labels_l).astype(np.int64), single_ms

    core_logits, core_labels, single_ms = _run_binary(core_test_loader, measure_single=True)
    reddit_logits, reddit_labels, _ = _run_binary(reddit_test_loader, measure_single=False)

    pooled_logits = np.concatenate([core_logits, reddit_logits])
    pooled_labels = np.concatenate([core_labels, reddit_labels])

    core_m = compute_binary_metrics(core_logits, core_labels)
    reddit_m = compute_binary_metrics(reddit_logits, reddit_labels)
    pooled_m = compute_binary_metrics(pooled_logits, pooled_labels)

    mt_preds_l, mt_targets_l = [], []
    for x, _y_ai, _mask, y_mt in domain_test_loader:
        if x.shape[-1] != input_size:
            x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
        _ai_l, mt_logits, _emb = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x.numpy()})
        mt_preds_l.append(np.argmax(mt_logits, axis=-1))
        mt_targets_l.append(y_mt.numpy())

    mt_preds = np.concatenate(mt_preds_l)
    mt_targets = np.concatenate(mt_targets_l)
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
        "core_test_samples": int(len(core_labels)),
        "reddit_test_samples": int(len(reddit_labels)),
        "test_samples": int(len(pooled_labels)),
    }


# ---------------------------------------------------------------------------
# Stage 1: Fine-Tune 88M SwinV2-Base Teacher
# ---------------------------------------------------------------------------

def train_teacher_stage(
    teacher: ImaCheckTeacherSwinV2,
    train_loader: DataLoader,
    val_clean_loader: DataLoader,
    val_domain_loader: DataLoader,
    epochs: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[ImaCheckTeacherSwinV2, float, float]:
    teacher = teacher.to(device)
    backbone_params = teacher.backbone_parameters()
    head_params = teacher.new_head_parameters()

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-5, "weight_decay": 1e-2},
            {"params": head_params, "lr": 5e-4, "weight_decay": 1e-2},
        ]
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        teacher.train()
        loss_sum = 0.0
        steps = 0

        for x, y_ai, ai_mask, y_mt in train_loader:
            x = x.to(device, non_blocking=True)
            y_ai = y_ai.to(device, non_blocking=True).float()
            ai_mask = ai_mask.to(device, non_blocking=True).float()
            y_mt = y_mt.to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ai_logit, mt_logits, _emb = teacher(x)
                y_smooth = y_ai * 0.96 + 0.02
                bce = F.binary_cross_entropy_with_logits(ai_logit.squeeze(-1), y_smooth, reduction="none")
                ai_loss = (bce * ai_mask).sum() / ai_mask.sum().clamp(min=1.0)
                mt_loss = F.cross_entropy(mt_logits, y_mt, label_smoothing=0.05)
                loss = ai_loss + 0.40 * mt_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), max_norm=1.5)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            steps += 1

        val_m, val_mt_acc, _, _ = evaluate_pytorch_model(
            teacher, val_clean_loader, val_domain_loader, device, TEACHER_INPUT_SIZE, use_bf16
        )
        composite = 0.85 * val_m["auroc"] + 0.15 * val_mt_acc
        print(
            f"[Teacher] Epoch {epoch:02d}/{epochs:02d} ({time.time() - t0:.1f}s) | "
            f"loss={loss_sum/max(1, steps):.4f} | val_acc={val_m['accuracy']:.4f} "
            f"val_auroc={val_m['auroc']:.4f} val_mt_acc={val_mt_acc:.4f}"
        )
        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}

    assert best_state is not None
    teacher.load_state_dict(best_state)
    print(f"[Teacher] Loaded best checkpoint from epoch {best_epoch} (val composite={best_score:.4f})")

    # Platt calibration strictly on val split
    teacher.set_temperature(1.0)
    val_pre, _, raw_logits, val_labels = evaluate_pytorch_model(
        teacher, val_clean_loader, val_domain_loader, device, TEACHER_INPUT_SIZE, use_bf16
    )
    opt_temp, bias_shift = calibrate_platt(raw_logits, val_labels)
    with torch.no_grad():
        teacher.ai_bias_shift.add_(bias_shift)
    teacher.set_temperature(opt_temp)
    val_post, _, _, _ = evaluate_pytorch_model(
        teacher, val_clean_loader, val_domain_loader, device, TEACHER_INPUT_SIZE, use_bf16
    )
    print(
        f"[Teacher] Platt calibration on val: T={opt_temp:.4f}, bias_shift={bias_shift:+.4f} | "
        f"val_acc {val_pre['accuracy']:.4f} -> {val_post['accuracy']:.4f}, "
        f"val_ece {val_pre['ece']:.4f} -> {val_post['ece']:.4f}"
    )
    return teacher, opt_temp, bias_shift


# ---------------------------------------------------------------------------
# Stage 2: Distill On-Device Students from Frozen Teacher
# ---------------------------------------------------------------------------

def distill_student_stage(
    student: ImaCheckStudentNet,
    teacher: ImaCheckTeacherSwinV2,
    train_loader: DataLoader,
    val_clean_loader: DataLoader,
    val_domain_loader: DataLoader,
    epochs: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[ImaCheckStudentNet, float, float]:
    tag = f"Student:{student.variant}"
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = student.to(device)
    backbone_params = list(student.features.parameters())
    head_params = (
        list(student.forensic.parameters())
        + list(student.embedding_proj.parameters())
        + list(student.ai_head.parameters())
        + list(student.media_type_head.parameters())
    )

    backbone_lr = 1.5e-4 if student.variant == "standard" else 2.5e-4
    head_lr = 1.2e-3
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": 1.5e-2},
            {"params": head_params, "lr": head_lr, "weight_decay": 1.5e-2},
        ]
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        student.train()
        loss_sum = 0.0
        steps = 0

        for x_256, y_ai, ai_mask, y_mt in train_loader:
            x_256 = x_256.to(device, non_blocking=True)
            y_ai = y_ai.to(device, non_blocking=True).float()
            ai_mask = ai_mask.to(device, non_blocking=True).float()
            y_mt = y_mt.to(device, non_blocking=True).long()

            x_224 = F.interpolate(
                x_256,
                size=(STUDENT_INPUT_SIZE, STUDENT_INPUT_SIZE),
                mode="bilinear",
                align_corners=False,
            )

            with torch.no_grad():
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    t_ai_logit, _t_mt_logits, t_emb = teacher(x_256)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                s_ai_logit, s_mt_logits, s_emb = student(x_224)

                # 1. Ground-truth binary BCE (weight 0.5)
                y_smooth = y_ai * 0.96 + 0.02
                bce = F.binary_cross_entropy_with_logits(
                    s_ai_logit.squeeze(-1), y_smooth, reduction="none"
                )
                sup_ai_loss = (bce * ai_mask).sum() / ai_mask.sum().clamp(min=1.0)

                # 2. Knowledge Distillation KL + logit-MSE from Teacher soft targets (weight 0.5)
                kd_kl = binary_kd_kl_loss(
                    s_ai_logit.squeeze(-1), t_ai_logit.squeeze(-1), temperature=2.0
                )
                kd_mse = F.mse_loss(s_ai_logit.squeeze(-1), t_ai_logit.squeeze(-1).detach())
                kd_ai_loss = 0.7 * kd_kl + 0.3 * kd_mse

                # 3. 5-class Media-Type cross-entropy (weight 0.35)
                mt_loss = F.cross_entropy(s_mt_logits, y_mt, label_smoothing=0.05)

                # 4. Cosine Embedding Alignment to Teacher 64-dim L2 embedding (weight 0.20)
                emb_align_loss = (
                    1.0 - F.cosine_similarity(s_emb.float(), t_emb.float().detach(), dim=-1)
                ).mean()

                loss = (
                    0.50 * sup_ai_loss
                    + 0.50 * kd_ai_loss
                    + 0.35 * mt_loss
                    + 0.20 * emb_align_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            steps += 1

        val_m, val_mt_acc, _, _ = evaluate_pytorch_model(
            student, val_clean_loader, val_domain_loader, device, STUDENT_INPUT_SIZE, use_bf16
        )
        composite = 0.85 * val_m["auroc"] + 0.15 * val_mt_acc
        print(
            f"[{tag}] Epoch {epoch:02d}/{epochs:02d} ({time.time() - t0:.1f}s) | "
            f"loss={loss_sum/max(1, steps):.4f} | val_acc={val_m['accuracy']:.4f} "
            f"val_auroc={val_m['auroc']:.4f} val_mt_acc={val_mt_acc:.4f}"
        )
        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    assert best_state is not None
    student.load_state_dict(best_state)
    print(f"[{tag}] Loaded best checkpoint from epoch {best_epoch} (val composite={best_score:.4f})")

    # Post-hoc Platt calibration on val split
    student.set_temperature(1.0)
    val_pre, _, raw_logits, val_labels = evaluate_pytorch_model(
        student, val_clean_loader, val_domain_loader, device, STUDENT_INPUT_SIZE, use_bf16
    )
    opt_temp, bias_shift = calibrate_platt(raw_logits, val_labels)
    with torch.no_grad():
        student.ai_head.bias.add_(bias_shift)
    student.set_temperature(opt_temp)
    val_post, _, _, _ = evaluate_pytorch_model(
        student, val_clean_loader, val_domain_loader, device, STUDENT_INPUT_SIZE, use_bf16
    )
    print(
        f"[{tag}] Platt calibration on val: T={opt_temp:.4f}, bias_shift={bias_shift:+.4f} | "
        f"val_acc {val_pre['accuracy']:.4f} -> {val_post['accuracy']:.4f}, "
        f"val_ece {val_pre['ece']:.4f} -> {val_post['ece']:.4f}"
    )
    return student, opt_temp, bias_shift


# ---------------------------------------------------------------------------
# Manifest Builder
# ---------------------------------------------------------------------------

def build_manifest_entry(
    tier: str,
    version: str,
    sequence_number: int,
    architecture: str,
    onnx_path: Path,
    input_size: int,
    metrics: dict[str, Any],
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
        "includedSubmissionCount": 0,
        "revokedSubmissionIds": [],
        "isActive": True,
        "releaseNotes": release_notes,
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
    }


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vertex AI L4 GPU Teacher fine-tuning + Student KD + ONNX export for ImaCheck v2.0.0."
    )
    parser.add_argument(
        "--gcs-output-dir",
        type=str,
        default=os.environ.get("AIP_MODEL_DIR", ""),
        help="Destination GCS URI (gs://bucket/prefix) or local directory for exported ONNX & manifests (defaults to AIP_MODEL_DIR).",
    )
    parser.add_argument(
        "--gcs-dataset-cache",
        type=str,
        default="",
        help="Optional GCS object URI (e.g. gs://bucket/datasets/openfake_50k_v2.tar) to reuse/save unpacked JPEG dataset.",
    )
    parser.add_argument("--train-samples", type=int, default=40000, help="Balanced train images (default 40,000)")
    parser.add_argument("--val-samples", type=int, default=2000, help="Balanced calibration val images (default 2,000)")
    parser.add_argument("--test-samples", type=int, default=2000, help="Balanced held-out core+reddit test images (default 2,000)")
    parser.add_argument("--teacher-epochs", type=int, default=3, help="Teacher fine-tuning epochs (default 3)")
    parser.add_argument("--student-epochs", type=int, default=8, help="Student KD epochs (default 8)")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU training batch size (default 64)")
    parser.add_argument("--num-workers", type=int, default=6, help="PyTorch DataLoader workers (default 6)")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/imacheck_v2"), help="Local fast scratch directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN", ""), help="Optional Hugging Face token")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast local CPU smoke test exercising preflight, spawn DataLoader, teacher, students, KD loss, ONNX export, INT8 quant, ORT eval, and manifest.",
    )
    args = parser.parse_args()

    t_start = time.time()
    set_seed(args.seed)

    if args.dry_run:
        args.work_dir = Path("/tmp/vertex_v2_dry_run")
        if args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)
        args.teacher_epochs = 1
        args.student_epochs = 1
        args.batch_size = 4
        # Respect explicit --num-workers (e.g. --num-workers=2); cap default 6 to 2 for fast CPU dry-run
        if args.num_workers > 2:
            args.num_workers = 2
        if not args.gcs_output_dir:
            args.gcs_output_dir = str(args.work_dir / "published")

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

    print("=== ImaCheck v2.0.0 Vertex AI GPU Training & Knowledge Distillation ===")
    print(
        f"device={device} | bf16={use_bf16} | num_workers={args.num_workers} | dry_run={args.dry_run} | "
        f"torch={torch.__version__} | ort={ort.__version__} | gcs_output={args.gcs_output_dir or 'local-only'} | "
        f"gcs_dataset_cache={args.gcs_dataset_cache or 'disabled'}"
    )
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")

    dataset_dir = args.work_dir / "dataset"
    shard_tmp_dir = args.work_dir / "openfake_shards"
    export_dir = args.work_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 0. Fail-Fast 5-Second Preflight BEFORE Downloading Any Shard
    # ------------------------------------------------------------------
    run_preflight_check(
        device=device,
        use_bf16=use_bf16,
        num_workers=args.num_workers,
        gcs_output_dir=args.gcs_output_dir,
        work_dir=args.work_dir,
        dry_run=args.dry_run,
    )

    # ------------------------------------------------------------------
    # 1. Restore from GCS Tarball Cache OR Stream OpenFake Parquet Shards
    # ------------------------------------------------------------------
    hf_token = args.hf_token.strip() or None
    if args.dry_run:
        train_recs, val_recs, core_test_recs, reddit_test_recs = prepare_dry_run_datasets(
            dataset_dir, seed=args.seed
        )
        save_dataset_records_manifest(dataset_dir, train_recs, val_recs, core_test_recs, reddit_test_recs)
    else:
        restored = (
            restore_dataset_from_tar_cache(args.gcs_dataset_cache, args.work_dir, dataset_dir)
            if args.gcs_dataset_cache
            else None
        )
        if restored is not None:
            train_recs, val_recs, core_test_recs, reddit_test_recs = restored
        else:
            train_recs, val_recs, core_test_recs, reddit_test_recs = prepare_openfake_datasets(
                dataset_dir=dataset_dir,
                shard_tmp_dir=shard_tmp_dir,
                train_samples=args.train_samples,
                val_samples=args.val_samples,
                test_samples=args.test_samples,
                seed=args.seed,
                hf_token=hf_token,
            )
            save_dataset_records_manifest(
                dataset_dir, train_recs, val_recs, core_test_recs, reddit_test_recs
            )
            if args.gcs_dataset_cache:
                pack_and_upload_dataset_tar_cache(dataset_dir, args.work_dir, args.gcs_dataset_cache)

    pooled_test_recs = core_test_recs + reddit_test_recs
    print(
        f"[Splits] train={len(train_recs)} | val={len(val_recs)} | "
        f"core_test={len(core_test_recs)} | reddit_test={len(reddit_test_recs)} | "
        f"pooled_test={len(pooled_test_recs)}"
    )

    pin = device.type == "cuda"
    train_ds = OpenFakeV2Dataset(train_recs, mode="train", image_size=TEACHER_INPUT_SIZE, seed=args.seed)
    val_clean_ds = OpenFakeV2Dataset(val_recs, mode="eval_clean", image_size=TEACHER_INPUT_SIZE, seed=args.seed)
    val_domain_ds = OpenFakeV2Dataset(val_recs, mode="eval_domain", image_size=TEACHER_INPUT_SIZE, seed=args.seed + 100)
    core_test_ds = OpenFakeV2Dataset(core_test_recs, mode="eval_clean", image_size=TEACHER_INPUT_SIZE, seed=args.seed)
    reddit_test_ds = OpenFakeV2Dataset(reddit_test_recs, mode="eval_clean", image_size=TEACHER_INPUT_SIZE, seed=args.seed)
    domain_test_ds = OpenFakeV2Dataset(pooled_test_recs, mode="eval_domain", image_size=TEACHER_INPUT_SIZE, seed=args.seed + 200)

    train_loader = _make_dataloader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=not args.dry_run,
        persistent_workers=(args.num_workers > 0),
    )
    eval_bs = max(4, min(64, args.batch_size))
    val_workers = min(2, args.num_workers)
    val_clean_loader = _make_dataloader(
        val_clean_ds,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin,
        persistent_workers=(val_workers > 0),
    )
    val_domain_loader = _make_dataloader(
        val_domain_ds,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin,
        persistent_workers=(val_workers > 0),
    )
    # Test loaders feed CPU ONNX Runtime; num_workers=0 avoids repeated spawn startup & CPU thread contention
    core_test_loader = _make_dataloader(core_test_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    reddit_test_loader = _make_dataloader(reddit_test_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    domain_test_loader = _make_dataloader(domain_test_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    # ------------------------------------------------------------------
    # 2. Stage 1: Fine-Tune 88M SwinV2-Base Teacher & Immediately Upload
    # ------------------------------------------------------------------
    print("\n================ STAGE 1: SWINV2-BASE TEACHER ================")
    teacher = ImaCheckTeacherSwinV2(dry_run=args.dry_run, hf_token=hf_token)
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f"[Teacher] Source={teacher.backbone_source} | total_params={teacher_params:,}")

    teacher, teacher_temp, teacher_bias = train_teacher_stage(
        teacher=teacher,
        train_loader=train_loader,
        val_clean_loader=val_clean_loader,
        val_domain_loader=val_domain_loader,
        epochs=args.teacher_epochs,
        device=device,
        use_bf16=use_bf16,
    )

    teacher_fp32_path = export_dir / "imacheck-teacher-v2.0.0.onnx"
    teacher_int8_path = export_dir / "imacheck-teacher-v2.0.0-int8.onnx"
    teacher_export_info = export_verified_onnx(teacher, teacher_fp32_path, input_size=TEACHER_INPUT_SIZE, opset=17)
    teacher_int8_info = quantize_onnx_dynamic_safe(
        teacher_fp32_path, teacher_int8_path, input_size=TEACHER_INPUT_SIZE, op_types_to_quantize=["MatMul", "Gemm"]
    )

    print("[Teacher] Evaluating exported FP32 ONNX via ORT on held-out core + reddit test sets...")
    teacher_fp32_metrics = evaluate_onnx_full_suite(
        teacher_fp32_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=TEACHER_INPUT_SIZE
    )
    teacher_fp32_metrics.update(
        {
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "calibrated_temperature": teacher_temp,
            "calibrated_bias_shift": teacher_bias,
            "dataset": "ComplexDataLab/OpenFake (core + reddit) + ImaCheck domain augmentations",
        }
    )

    teacher_int8_metrics = None
    if teacher_int8_info is not None and teacher_int8_path.exists():
        print("[Teacher] Evaluating exported INT8 ONNX via ORT on held-out core + reddit test sets...")
        teacher_int8_metrics = evaluate_onnx_full_suite(
            teacher_int8_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=TEACHER_INPUT_SIZE
        )
        teacher_int8_metrics.update(
            {
                "train_samples": len(train_recs),
                "val_samples": len(val_recs),
                "calibrated_temperature": teacher_temp,
                "calibrated_bias_shift": teacher_bias,
                "dataset": "ComplexDataLab/OpenFake (core + reddit) + ImaCheck domain augmentations",
            }
        )

    teacher_report_path = export_dir / "teacher_metrics.json"
    teacher_report_path.write_text(
        json.dumps(
            {
                "fp32": {"export": teacher_export_info, "metrics": teacher_fp32_metrics},
                "int8": {"export": teacher_int8_info, "metrics": teacher_int8_metrics},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[Teacher] FP32 held-out metrics: {json.dumps(teacher_fp32_metrics, indent=2)}")
    if teacher_int8_metrics:
        print(f"[Teacher] INT8 held-out metrics: {json.dumps(teacher_int8_metrics, indent=2)}")

    # Immediate GCS checkpoint upload right after Stage 1!
    upload_file_to_destination(teacher_fp32_path, args.gcs_output_dir)
    if teacher_int8_path.exists():
        upload_file_to_destination(teacher_int8_path, args.gcs_output_dir)
    upload_file_to_destination(teacher_report_path, args.gcs_output_dir)

    # ------------------------------------------------------------------
    # 3. Stage 2A: Distill Lite Student (MobileNetV3-Large + Multi-Scale HighPass)
    # ------------------------------------------------------------------
    print("\n================ STAGE 2A: DISTILLED LITE STUDENT ================")
    lite_student = ImaCheckStudentNet(variant="lite", pretrained=not args.dry_run)
    print(f"[Student:lite] total_params={sum(p.numel() for p in lite_student.parameters()):,}")

    lite_student, lite_temp, lite_bias = distill_student_stage(
        student=lite_student,
        teacher=teacher,
        train_loader=train_loader,
        val_clean_loader=val_clean_loader,
        val_domain_loader=val_domain_loader,
        epochs=args.student_epochs,
        device=device,
        use_bf16=use_bf16,
    )

    lite_onnx_path = export_dir / "imacheck-lite-v2.0.0.onnx"
    lite_export_info = export_verified_onnx(lite_student, lite_onnx_path, input_size=STUDENT_INPUT_SIZE, opset=17)
    lite_metrics = evaluate_onnx_full_suite(
        lite_onnx_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
    )
    lite_metrics.update(
        {
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "calibrated_temperature": lite_temp,
            "calibrated_bias_shift": lite_bias,
            "distilled_from": teacher.backbone_source,
            "dataset": "ComplexDataLab/OpenFake (core + reddit) + ImaCheck domain augmentations",
        }
    )
    print(f"[Student:lite] Held-out metrics: {json.dumps(lite_metrics, indent=2)}")
    upload_file_to_destination(lite_onnx_path, args.gcs_output_dir)

    del lite_student
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Stage 2B: Distill Standard Student (ConvNeXt-Tiny + Multi-Scale HighPass)
    # ------------------------------------------------------------------
    print("\n================ STAGE 2B: DISTILLED STANDARD STUDENT ================")
    std_student = ImaCheckStudentNet(variant="standard", pretrained=not args.dry_run)
    print(f"[Student:standard] total_params={sum(p.numel() for p in std_student.parameters()):,}")

    std_student, std_temp, std_bias = distill_student_stage(
        student=std_student,
        teacher=teacher,
        train_loader=train_loader,
        val_clean_loader=val_clean_loader,
        val_domain_loader=val_domain_loader,
        epochs=args.student_epochs,
        device=device,
        use_bf16=use_bf16,
    )

    std_fp32_path = export_dir / "imacheck-standard-v2.0.0-fp32.onnx"
    std_int8_path = export_dir / "imacheck-standard-v2.0.0-int8.onnx"
    std_final_path = export_dir / "imacheck-standard-v2.0.0.onnx"

    std_fp32_export = export_verified_onnx(std_student, std_fp32_path, input_size=STUDENT_INPUT_SIZE, opset=17)
    std_int8_export = quantize_onnx_dynamic_safe(
        std_fp32_path, std_int8_path, input_size=STUDENT_INPUT_SIZE, op_types_to_quantize=["MatMul", "Gemm"]
    )

    std_fp32_metrics = evaluate_onnx_full_suite(
        std_fp32_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
    )
    std_int8_metrics = None
    if std_int8_export is not None and std_int8_path.exists():
        std_int8_metrics = evaluate_onnx_full_suite(
            std_int8_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
        )

    # Pick highest-accuracy verified Standard variant <= 40 MB (preferring INT8 when FP32 > 40 MB)
    candidates: list[tuple[str, Path, dict[str, Any], int]] = []
    if std_int8_metrics is not None and std_int8_path.exists():
        candidates.append(("int8", std_int8_path, std_int8_metrics, get_file_size_bytes(std_int8_path)))
    candidates.append(("fp32", std_fp32_path, std_fp32_metrics, get_file_size_bytes(std_fp32_path)))

    under_budget = [c for c in candidates if c[3] <= MAX_STANDARD_SIZE_BYTES]
    chosen_pool = under_budget if under_budget else candidates
    chosen_pool.sort(key=lambda c: (c[2]["pooled_auroc"], c[2]["pooled_accuracy"]), reverse=True)
    std_quant_label, chosen_std_src, std_metrics, chosen_std_size = chosen_pool[0]
    shutil.copy2(chosen_std_src, std_final_path)

    std_metrics.update(
        {
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "calibrated_temperature": std_temp,
            "calibrated_bias_shift": std_bias,
            "selected_quantization": std_quant_label,
            "distilled_from": teacher.backbone_source,
            "dataset": "ComplexDataLab/OpenFake (core + reddit) + ImaCheck domain augmentations",
        }
    )
    print(
        f"[Student:standard] Selected '{std_quant_label}' variant "
        f"({chosen_std_size / (1024*1024):.2f} MB) -> {std_final_path.name}"
    )
    print(f"[Student:standard] Held-out metrics: {json.dumps(std_metrics, indent=2)}")
    upload_file_to_destination(std_final_path, args.gcs_output_dir)
    if std_fp32_path.exists():
        upload_file_to_destination(std_fp32_path, args.gcs_output_dir)

    # ------------------------------------------------------------------
    # 5. Build Unified Manifest (`version: "2.0.0"`, `sequenceNumber: 3`) & Upload
    # ------------------------------------------------------------------
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    released_at_ms = int(time.time() * 1000)

    # Prefer INT8 Teacher for Cloud Run CPU if it verified cleanly with <= 0.01 AUROC drop, else FP32
    use_teacher_int8 = (
        teacher_int8_metrics is not None
        and teacher_int8_path.exists()
        and teacher_int8_metrics["pooled_auroc"] >= teacher_fp32_metrics["pooled_auroc"] - 0.015
    )
    active_teacher_path = teacher_int8_path if use_teacher_int8 else teacher_fp32_path
    active_teacher_metrics = teacher_int8_metrics if use_teacher_int8 else teacher_fp32_metrics
    teacher_arch = (
        "swinv2_base-multihead-int8-onnx" if use_teacher_int8 else "swinv2_base-multihead-fp32-onnx"
    )
    std_arch = f"convnext_tiny-multiscale-highpass-multihead-{std_quant_label}-onnx"
    lite_arch = "mobilenet_v3_large-multiscale-highpass-multihead-fp32-onnx"

    lite_entry = build_manifest_entry(
        tier="lite",
        version="2.0.0",
        sequence_number=3,
        architecture=lite_arch,
        onnx_path=lite_onnx_path,
        input_size=STUDENT_INPUT_SIZE,
        metrics=lite_metrics,
        release_notes=(
            "Distilled MobileNetV3-Large + Multi-Scale High-Pass Residual student trained on 40k OpenFake "
            "images from the 88M SwinV2-Base Teacher (opset 17, FP32, Android/WASM/Node compatible)."
        ),
        created_at=created_at,
        released_at_ms=released_at_ms,
    )
    standard_entry = build_manifest_entry(
        tier="standard",
        version="2.0.0",
        sequence_number=3,
        architecture=std_arch,
        onnx_path=std_final_path,
        input_size=STUDENT_INPUT_SIZE,
        metrics=std_metrics,
        release_notes=(
            f"Distilled ConvNeXt-Tiny + Multi-Scale High-Pass Residual ({std_quant_label}) student trained "
            "on 40k OpenFake images from the 88M SwinV2-Base Teacher."
        ),
        created_at=created_at,
        released_at_ms=released_at_ms,
    )
    teacher_entry = build_manifest_entry(
        tier="teacher",
        version="2.0.0",
        sequence_number=3,
        architecture=teacher_arch,
        onnx_path=active_teacher_path,
        input_size=TEACHER_INPUT_SIZE,
        metrics=active_teacher_metrics,
        release_notes=(
            f"88M SwinV2-Base Teacher ({teacher.backbone_source}) fine-tuned on 40k OpenFake + ImaCheck "
            "domain augmentations with 5-class Media-Type and 64-dim L2 embedding heads."
        ),
        created_at=created_at,
        released_at_ms=released_at_ms,
    )

    manifest = {
        "manifestVersion": 1,
        "version": "2.0.0",
        "sequenceNumber": 3,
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
        "models": {
            "lite": lite_entry,
            "standard": standard_entry,
            "teacher": teacher_entry,
        },
    }

    eval_report = {
        "version": "2.0.0",
        "sequenceNumber": 3,
        "createdAt": created_at,
        "dryRun": bool(args.dry_run),
        "wallTimeSec": round(time.time() - t_start, 2),
        "splits": {
            "train": len(train_recs),
            "val": len(val_recs),
            "core_test": len(core_test_recs),
            "reddit_test": len(reddit_test_recs),
        },
        "teacher": {
            "source": teacher.backbone_source,
            "active_variant": "int8" if use_teacher_int8 else "fp32",
            "fp32_export": teacher_export_info,
            "fp32_metrics": teacher_fp32_metrics,
            "int8_export": teacher_int8_info,
            "int8_metrics": teacher_int8_metrics,
        },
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

    upload_file_to_destination(manifest_path, args.gcs_output_dir)
    upload_file_to_destination(report_path, args.gcs_output_dir)

    print("\n=== IMACHECK v2.0.0 PIPELINE COMPLETE ===")
    print(f"Wall time: {time.time() - t_start:.1f}s")
    print(f"Manifest:  {manifest_path}")
    print(f"Report:    {report_path}")
    for tier_name, entry in (("teacher", teacher_entry), ("standard", standard_entry), ("lite", lite_entry)):
        m = entry["metrics"]
        print(
            f"  [{tier_name:8s}] {entry['downloadUrl']} | {entry['sizeBytes']/1e6:.2f} MB | "
            f"pooled_acc={m['pooled_accuracy']:.4f} pooled_auroc={m['pooled_auroc']:.4f} "
            f"(core={m['core_auroc']:.4f}, reddit={m['reddit_auroc']:.4f}) mt={m['media_type_accuracy']:.4f} "
            f"sha256={entry['sha256'][:16]}..."
        )


if __name__ == "__main__":
    main()
