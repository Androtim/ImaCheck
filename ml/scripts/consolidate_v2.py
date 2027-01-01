#!/usr/bin/env python3
"""Serverless L4 Continual Consolidation & Automatic Pre-Train Capacity Scaling (`consolidate_v2.py`).

Runs on Cloud Run Jobs (1x NVIDIA L4, 8 vCPU, 32 GiB RAM, europe-west4):
  1. Blocks `torch_xla` at module top and enforces `spawn` DataLoader workers.
  2. Downloads `latest.json`, `history.json`, `manifest.json`, and `checkpoint_manifest.json` from GCS.
  3. Pulls `approved` / `auto_approved` feedback submissions from Firestore (`imacheck-db`) and
     their clean JPEGs from GCS (`submissions/{id}.jpg`), strictly excluding `denied` and
     `revoked_gdpr` records (GDPR Art. 17 compliant; triggers clean rebuild from immutable base
     checkpoint if any previously baked-in submission was retroactively revoked).
  4. Restores the cached 54k OpenFake replay tarball (`datasets/openfake_50k_v2.tar`) in ~10s
     for Experience Replay (preventing catastrophic forgetting) + held-out Core & Reddit test sets.
  5. Runs `CapacityPlanner.decide(...)` BEFORE training and uploads `architecture_decision.json`.
  6. Executes the planned architecture action on L4 BF16:
       - `lora_merge`: inject LoRA (adaptive rank 8/16/32), train with replay, merge `W_new = W + (alpha/r)*B@A`
       - `expand_head_and_lora`: widen head to 768 + zero-init `ResidualRefinementBlock` + LoRA merge
       - `upgrade_backbone`: step up teacher backbone `swinv2-base` (87.2M) -> `swinv2-large` (197.0M)
  7. Runs 2-parameter Platt calibration on `val`, evaluates Teacher ONNX on held-out Core + Reddit
     test sets, and enforces `RegressionGate` before promoting.
  8. Warm-start re-distills `Standard` (ConvNeXt-Tiny) and `Lite` (MobileNetV3-Large) for 2-3 fast
     epochs, exports all 3 opset-17 ONNX models (`ai_logit [B,1]`, `media_type_logits [B,5]`,
     `embedding [B,64]`), and uploads `manifest.json`, `checkpoint_manifest.json`, `eval_report.json`,
     updated `history.json`, and `latest.json` pointer to GCS.

Supports `--dry-run-plan` to compute and emit the exact JSON consolidation plan without GPU/GCS/Firestore.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.abc
import importlib.util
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

# Ensure `imacheck_ml` package is importable when script runs directly from ml/scripts/ or /tmp/
_SCRIPT_DIR = Path(__file__).resolve().parent
_ML_ROOT = _SCRIPT_DIR.parent
for _candidate in (str(_ML_ROOT), str(_SCRIPT_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

import numpy as np
from PIL import Image

from imacheck_ml.config import MEDIA_TYPE_TO_INDEX, MEDIA_TYPES
from imacheck_ml.continual.capacity_planner import (
    TEACHER_BACKBONE_PARAMS_M,
    ArchitectureSpec,
    CapacityPlanner,
)
from imacheck_ml.continual.lora_replay import (
    CapacityRunPoint,
    CheckpointManifest,
    RegressionGate,
)
from imacheck_ml.data.augmentations import (
    apply_social_media_compression,
    simulate_camera_of_screen,
    synthesize_meme_overlay,
    synthesize_screenshot_frame,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models as tv_models
    from torchvision import transforms as T

    from imacheck_ml.continual.lora_replay import inject_lora_into_module, merge_all_lora
    from imacheck_ml.models.multihead import ResidualRefinementBlock

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = Any  # type: ignore[misc,assignment]
    Dataset = object  # type: ignore[misc,assignment]
    tv_models = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    inject_lora_into_module = None  # type: ignore[assignment]
    merge_all_lora = None  # type: ignore[assignment]
    ResidualRefinementBlock = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    onnx = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
except ImportError:
    QuantType = None  # type: ignore[assignment]
    quantize_dynamic = None  # type: ignore[assignment]

try:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
except ImportError:
    accuracy_score = None  # type: ignore[assignment]
    f1_score = None  # type: ignore[assignment]
    roc_auc_score = None  # type: ignore[assignment]

try:
    from google.cloud import storage as gcs_storage  # type: ignore[import-not-found]
except ImportError:
    gcs_storage = None  # type: ignore[assignment]

try:
    from google.cloud import firestore as gcp_firestore  # type: ignore[import-not-found]
except ImportError:
    gcp_firestore = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_GCS_BUCKET = "imacheck-models-gen-lang-client-0686305779"
DEFAULT_FIRESTORE_DB = "imacheck-db"
DEFAULT_DATASET_CACHE_REL = "datasets/openfake_50k_v2.tar"

HF_TEACHER_BASE_ID = "bendavidsteel/openfake-swinv2-base"
HF_TEACHER_LORA_ID = "bendavidsteel/openfake-swinv2-base-textgraphics-lora"
TIMM_SWINV2_BASE_ID = "swinv2_base_window16_256"
TIMM_SWINV2_LARGE_ID = "swinv2_large_window12to16_192to256"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TEACHER_INPUT_SIZE = 256
STUDENT_INPUT_SIZE = 224
EMBEDDING_DIM = 64
MAX_STANDARD_SIZE_BYTES = 40 * 1024 * 1024

APPROVED_STATUSES = frozenset({"approved", "auto_approved"})
EXCLUDED_STATUSES = frozenset({"denied", "revoked_gdpr"})


# ---------------------------------------------------------------------------
# Version & Utility Helpers
# ---------------------------------------------------------------------------

def bump_minor_version(current_version: str) -> str:
    """Increment patch/minor semantic version (e.g. `2.0.0` -> `2.1.0`, `2.1.0` -> `2.2.0`)."""
    cleaned = current_version.strip().lstrip("v")
    parts = cleaned.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return f"{major}.{minor + 1}.0"
    except (ValueError, IndexError):
        return "2.1.0"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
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


def gcs_read_json(uri: str, default: Any = None) -> Any:
    if not gcs_object_exists(uri):
        return default
    tmp = Path("/tmp/_imacheck_read_tmp.json")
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
# Sample Records, Replay Tarball, and Firestore Submission Loader (GDPR Safe)
# ---------------------------------------------------------------------------

@dataclass
class ConsolidationSample:
    sample_id: str
    path: Path
    label: int  # 0 = real, 1 = ai_generated
    media_type: int = 0  # index into MEDIA_TYPES
    domain: str = "core"  # "core" | "reddit" | "feedback"
    is_feedback: bool = False


def restore_replay_tarball(
    cache_uri: str,
    work_dir: Path,
    dataset_dir: Path,
) -> tuple[
    list[ConsolidationSample],
    list[ConsolidationSample],
    list[ConsolidationSample],
    list[ConsolidationSample],
]:
    """Restore cached 54k OpenFake replay tarball (`datasets/openfake_50k_v2.tar`) in ~10s."""
    t0 = time.time()
    tar_local = work_dir / "openfake_replay.tar"
    try:
        print(f"[ReplayCache] Restoring {cache_uri} -> {dataset_dir}...")
        gcs_download(cache_uri, tar_local)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, mode="r:") as tf:
            tf.extractall(path=dataset_dir)
    finally:
        tar_local.unlink(missing_ok=True)

    records_path = dataset_dir / "records.json"
    raw = json.loads(records_path.read_text(encoding="utf-8"))

    def _convert(entries: Sequence[dict[str, Any]]) -> list[ConsolidationSample]:
        return [
            ConsolidationSample(
                sample_id=str(e["sample_id"]),
                path=dataset_dir / e["rel_path"],
                label=int(e["label"]),
                media_type=MEDIA_TYPE_TO_INDEX.get(str(e.get("media_type", "photo")), 0),
                domain=str(e.get("domain", "core")),
                is_feedback=False,
            )
            for e in entries
        ]

    train_s = _convert(raw["train"])
    val_s = _convert(raw["val"])
    core_test_s = _convert(raw["core_test"])
    reddit_test_s = _convert(raw["reddit_test"])
    print(
        f"[ReplayCache] Restored in {time.time() - t0:.1f}s: "
        f"train={len(train_s)}, val={len(val_s)}, "
        f"core_test={len(core_test_s)}, reddit_test={len(reddit_test_s)}"
    )
    return train_s, val_s, core_test_s, reddit_test_s


def _parse_submission_label(doc: dict[str, Any]) -> int | None:
    raw = doc.get("verifiedLabel", doc.get("userLabel", doc.get("label")))
    if isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, (int, float)):
        return 1 if int(raw) != 0 else 0
    if isinstance(raw, str):
        tok = raw.strip().lower()
        if tok in {"real", "authentic", "human", "0", "false"}:
            return 0
        if tok in {"ai", "fake", "ai_generated", "synthetic", "generated", "1", "true"}:
            return 1
    return None


def fetch_firestore_submissions(
    firestore_db: str,
    bucket_name: str,
    feedback_dir: Path,
) -> tuple[list[ConsolidationSample], list[str]]:
    """Pull approved/auto_approved submissions from Firestore & clean JPEGs from GCS.

    Strictly excludes `denied` and `revoked_gdpr` submissions (GDPR Art. 17 safe!) and
    returns `(approved_samples, revoked_ids)`.
    """
    if gcp_firestore is None:
        raise ImportError(
            "google-cloud-firestore is required for live consolidation. "
            "Install with `pip install google-cloud-firestore`."
        )

    feedback_dir.mkdir(parents=True, exist_ok=True)
    db = gcp_firestore.Client(database=firestore_db)
    docs = db.collection("submissions").stream()

    approved_docs: list[tuple[str, dict[str, Any], int, int]] = []
    revoked_ids: set[str] = set()

    for snap in docs:
        sid = str(snap.id)
        data = snap.to_dict() or {}
        status = str(data.get("status", "")).strip().lower()
        if status in EXCLUDED_STATUSES or bool(data.get("gdprRevoked", False)):
            revoked_ids.add(sid)
            continue
        if status not in APPROVED_STATUSES:
            continue
        label = _parse_submission_label(data)
        if label is None:
            continue
        mt_name = str(data.get("mediaType", data.get("media_type", "photo"))).strip().lower()
        mt_idx = MEDIA_TYPE_TO_INDEX.get(mt_name, 0)
        approved_docs.append((sid, data, label, mt_idx))

    # Double-enforce GDPR exclusion before downloading any bytes
    approved_samples: list[ConsolidationSample] = []
    for sid, data, label, mt_idx in approved_docs:
        if sid in revoked_ids:
            continue
        gcs_path = str(data.get("imageGcsPath", f"submissions/{sid}.jpg")).lstrip("/")
        if gcs_path.startswith("gs://"):
            source_uri = gcs_path
        else:
            source_uri = f"gs://{bucket_name}/{gcs_path}"
        local_jpg = feedback_dir / f"{sid}.jpg"
        try:
            if not gcs_object_exists(source_uri):
                print(f"[Firestore] Skipping submission {sid}: missing GCS JPEG at {source_uri}")
                continue
            gcs_download(source_uri, local_jpg)
            # Validate readable JPEG
            with Image.open(local_jpg) as im:
                im.verify()
            approved_samples.append(
                ConsolidationSample(
                    sample_id=sid,
                    path=local_jpg,
                    label=label,
                    media_type=mt_idx,
                    domain="feedback",
                    is_feedback=True,
                )
            )
        except Exception as exc:
            print(f"[Firestore] Skipping corrupt/unreadable submission {sid}: {exc}")
            local_jpg.unlink(missing_ok=True)

    print(
        f"[Firestore] Loaded {len(approved_samples)} approved/auto_approved samples "
        f"| Excluded {len(revoked_ids)} denied/revoked_gdpr IDs."
    )
    return approved_samples, sorted(revoked_ids)


# ---------------------------------------------------------------------------
# Dry-Run Architecture & Consolidation Plan Builder (Zero GPU/GCS Required)
# ---------------------------------------------------------------------------

def compute_consolidation_plan(
    history: Sequence[dict[str, Any]],
    current_manifest: dict[str, Any],
    current_ckpt_manifest: CheckpointManifest,
    approved_ids: Sequence[str],
    revoked_ids: Sequence[str],
    current_spec: ArchitectureSpec | None = None,
    slice_gap_override: float | None = None,
) -> dict[str, Any]:
    """Compute pre-train `ArchitectureSpec`, version bump, and GDPR clean-rebuild plan."""
    current_version = str(current_manifest.get("version", current_ckpt_manifest.version or "2.0.0"))
    current_seq = int(current_manifest.get("sequenceNumber", 3))
    next_version = bump_minor_version(current_version)
    next_seq = current_seq + 1

    revoked_set = set(current_ckpt_manifest.revoked_submission_ids) | set(revoked_ids)
    eligible_approved = [sid for sid in approved_ids if sid not in revoked_set]
    previously_included = set(current_ckpt_manifest.included_submission_ids)
    new_samples_count = len([sid for sid in eligible_approved if sid not in previously_included])
    if new_samples_count == 0 and eligible_approved:
        new_samples_count = len(eligible_approved)

    # Derive hard-slice gap (Core Acc - Reddit Acc) from current Teacher/Lite metrics
    teacher_metrics = (
        current_manifest.get("models", {}).get("teacher", {}).get("metrics")
        or current_manifest.get("metrics")
        or {}
    )
    core_acc = float(teacher_metrics.get("core_accuracy", teacher_metrics.get("accuracy", 0.85)))
    reddit_acc = float(teacher_metrics.get("reddit_accuracy", core_acc))
    derived_slice_gap = max(0.0, core_acc - reddit_acc)
    slice_gap = float(slice_gap_override) if slice_gap_override is not None else derived_slice_gap

    planner = CapacityPlanner()
    decision = planner.decide(
        history=history,
        new_samples_count=new_samples_count,
        slice_gap=slice_gap,
        current_spec=current_spec,
    )

    requires_clean_rebuild = current_ckpt_manifest.requires_clean_rebuild(revoked_ids)
    if requires_clean_rebuild:
        next_ckpt_manifest = current_ckpt_manifest.plan_clean_rebuild(
            all_approved_ids=eligible_approved,
            all_revoked_ids=sorted(revoked_set),
            new_version=next_version,
        )
    else:
        combined_ids = sorted(
            (set(current_ckpt_manifest.active_submission_ids()) | set(eligible_approved))
            - revoked_set
        )
        next_ckpt_manifest = CheckpointManifest(
            version=next_version,
            base_checkpoint_id=current_ckpt_manifest.base_checkpoint_id,
            backbone_tier="teacher",
            parent_version=current_ckpt_manifest.version,
            included_submission_ids=combined_ids,
            revoked_submission_ids=sorted(revoked_set),
            total_training_samples=current_ckpt_manifest.total_training_samples + new_samples_count,
            notes=f"Incremental L4 consolidation ({decision.action}, rank={decision.lora_rank}).",
        )

    return {
        "current_version": current_version,
        "next_version": next_version,
        "current_sequence_number": current_seq,
        "next_sequence_number": next_seq,
        "new_samples_count": new_samples_count,
        "eligible_approved_count": len(eligible_approved),
        "revoked_excluded_count": len(revoked_set),
        "slice_gap": round(slice_gap, 4),
        "gdpr_clean_rebuild": requires_clean_rebuild,
        "starting_checkpoint_source": (
            f"immutable_base:{current_ckpt_manifest.base_checkpoint_id}"
            if requires_clean_rebuild
            else f"current:{current_version}"
        ),
        "architecture_decision": decision.to_dict(),
        "next_checkpoint_manifest": next_ckpt_manifest.to_dict(),
        "actions": [
            "preflight_no_xla_and_spawn_workers",
            "restore_openfake_50k_replay_tarball",
            "fetch_approved_firestore_submissions_excluding_gdpr_revoked",
            f"apply_architecture_action:{decision.action}",
            "platt_calibrate_and_run_regression_gate",
            "warm_start_redistill_standard_and_lite_students",
            "export_3_onnx_tiers_and_publish_manifest_history_latest",
        ],
    }


# ---------------------------------------------------------------------------
# PyTorch Adaptive Teacher, Students, Dataset, Training & Export (GPU Stage)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    def _make_spawn_dataloader(
        dataset: Dataset,
        *,
        batch_size: int,
        shuffle: bool,
        num_workers: int,
        pin_memory: bool = False,
        drop_last: bool = False,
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
            kwargs["persistent_workers"] = True
        return DataLoader(dataset, **kwargs)

    class ReplayConsolidationDataset(Dataset):
        """Experience Replay + Approved Feedback dataset with domain augmentations."""

        def __init__(
            self,
            samples: Sequence[ConsolidationSample],
            mode: str = "train",  # "train" | "eval_clean" | "eval_domain"
            image_size: int = TEACHER_INPUT_SIZE,
            seed: int = 42,
        ) -> None:
            self.samples = list(samples)
            self.mode = mode
            self.image_size = image_size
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
            self.to_tensor_norm = T.Compose(
                [
                    T.ToTensor(),
                    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, float, int]:
            rec = self.samples[idx]
            with Image.open(rec.path) as im:
                img = im.convert("RGB")

            if self.mode == "eval_clean":
                if img.size != (self.image_size, self.image_size):
                    img = center_crop_resize(img, self.image_size)
                return self.to_tensor_norm(img), float(rec.label), 1.0, rec.media_type

            if self.mode == "eval_domain":
                rng = np.random.default_rng(self.seed + idx * 1009)
                target_mt = idx % len(MEDIA_TYPES)
                img = center_crop_resize(img, self.image_size)
                if target_mt == MEDIA_TYPE_TO_INDEX["photo"]:
                    if float(rng.random()) < 0.45:
                        img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=1)
                elif target_mt == MEDIA_TYPE_TO_INDEX["screenshot_ui"]:
                    img = synthesize_screenshot_frame(img, rng=rng)
                elif target_mt == MEDIA_TYPE_TO_INDEX["meme_text"]:
                    img = synthesize_meme_overlay(img, rng=rng)
                elif target_mt == MEDIA_TYPE_TO_INDEX["photo_of_screen"]:
                    img = simulate_camera_of_screen(img, rng=rng)
                return self.to_tensor_norm(img), float(rec.label), 1.0, target_mt

            rng = np.random.default_rng()
            mt = rec.media_type
            if rec.is_feedback:
                img = self.train_geom(img)
                if float(rng.random()) < 0.35:
                    img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=2)
                return self.to_tensor_norm(img), float(rec.label), 1.0, mt

            roll = float(rng.random())
            if roll < 0.72:
                img = self.train_geom(img)
                if float(rng.random()) < 0.40:
                    img = apply_social_media_compression(img, rng=rng, min_passes=1, max_passes=2)
                mt = MEDIA_TYPE_TO_INDEX["photo"]
            elif roll < 0.82:
                img = center_crop_resize(img, self.image_size)
                img = synthesize_screenshot_frame(img, rng=rng)
                mt = MEDIA_TYPE_TO_INDEX["screenshot_ui"]
            elif roll < 0.91:
                img = center_crop_resize(img, self.image_size)
                img = synthesize_meme_overlay(img, rng=rng)
                mt = MEDIA_TYPE_TO_INDEX["meme_text"]
            else:
                img = center_crop_resize(img, self.image_size)
                img = simulate_camera_of_screen(img, rng=rng)
                mt = MEDIA_TYPE_TO_INDEX["photo_of_screen"]

            return self.to_tensor_norm(img), float(rec.label), 1.0, mt

    class AdaptiveConsolidationTeacher(nn.Module):
        """Adaptive SwinV2 Teacher (`swinv2-base` 87.2M or `swinv2-large` 197M) with zero-init ResidualRefinementBlocks.

        Strict ONNX Contract:
          Input:  `input`             -> `[B, 3, 256, 256]`
          Output: `ai_logit`          -> `[B, 1]`
                  `media_type_logits` -> `[B, 5]`
                  `embedding`         -> `[B, 64]` (L2-normalized)
        """

        def __init__(
            self,
            spec: ArchitectureSpec,
            hf_token: str | None = None,
        ) -> None:
            super().__init__()
            self.spec = spec
            self.mode = "timm_swinv2"
            self.backbone_source = spec.teacher_backbone

            if spec.teacher_backbone == "swinv2-large":
                import timm  # type: ignore[import-not-found]

                print(f"[Teacher] Upgrading backbone -> timm:{TIMM_SWINV2_LARGE_ID} (197.0M)")
                self.backbone = timm.create_model(
                    TIMM_SWINV2_LARGE_ID,
                    pretrained=True,
                    num_classes=0,
                    global_pool="avg",
                )
                feat_dim = int(self.backbone.num_features)
                self.backbone_source = f"timm:{TIMM_SWINV2_LARGE_ID}"
            else:
                loaded_hf = False
                try:
                    from peft import PeftModel  # type: ignore[import-not-found]
                    from transformers import AutoModelForImageClassification  # type: ignore[import-not-found]

                    base_model = AutoModelForImageClassification.from_pretrained(
                        HF_TEACHER_BASE_ID, token=hf_token
                    )
                    try:
                        base_model = PeftModel.from_pretrained(
                            base_model, HF_TEACHER_LORA_ID, token=hf_token
                        ).merge_and_unload()
                        self.backbone_source = f"{HF_TEACHER_BASE_ID}+{HF_TEACHER_LORA_ID}"
                    except Exception:
                        self.backbone_source = HF_TEACHER_BASE_ID
                    self.swinv2 = base_model.swinv2
                    feat_dim = int(base_model.classifier.in_features)
                    self.mode = "hf_swinv2"
                    loaded_hf = True
                except Exception as exc:
                    print(f"[Teacher] HF SwinV2-Base unavailable ({exc}); using timm fallback.")

                if not loaded_hf:
                    import timm  # type: ignore[import-not-found]

                    self.backbone = timm.create_model(
                        TIMM_SWINV2_BASE_ID,
                        pretrained=True,
                        num_classes=0,
                        global_pool="avg",
                    )
                    feat_dim = int(self.backbone.num_features)
                    self.backbone_source = f"timm:{TIMM_SWINV2_BASE_ID}"

            self.feat_dim = feat_dim
            self.head_hidden_dim = int(spec.head_hidden_dim)
            self.fusion_head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(p=0.15),
                nn.Linear(feat_dim, self.head_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(self.head_hidden_dim),
            )
            self.residual_blocks = nn.ModuleList(
                [
                    ResidualRefinementBlock(self.head_hidden_dim)
                    for _ in range(int(spec.extra_residual_blocks))
                ]
            )
            self.ai_head = nn.Linear(self.head_hidden_dim, 1)
            self.ai_bias_shift = nn.Parameter(torch.zeros(1))
            self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))
            self.media_type_head = nn.Linear(self.head_hidden_dim, len(MEDIA_TYPES))
            self.embedding_head = nn.Sequential(
                nn.Linear(self.head_hidden_dim, EMBEDDING_DIM),
                nn.LayerNorm(EMBEDDING_DIM),
            )

        def set_temperature(self, temp: float) -> None:
            self.temperature.fill_(max(0.25, min(5.0, float(temp))))

        def enable_gradient_checkpointing(self) -> bool:
            """Enable backbone gradient checkpointing (HF SwinV2 or timm SwinV2) to cut VRAM."""
            if self.mode == "hf_swinv2" and hasattr(self, "swinv2"):
                if hasattr(self.swinv2, "gradient_checkpointing_enable"):
                    try:
                        self.swinv2.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        self.swinv2.gradient_checkpointing_enable()
                    # Note: Do NOT call swinv2.enable_input_require_grads() because HF Swinv2PatchEmbeddings
                    # returns a (embeddings, output_dimensions) tuple; requiring grad on pixel_values works cleanly.
                    self._grad_ckpt_enabled = True
                    return True
            elif hasattr(self, "backbone") and hasattr(self.backbone, "set_grad_checkpointing"):
                self.backbone.set_grad_checkpointing(True)
                self._grad_ckpt_enabled = True
                return True
            return False

        def disable_gradient_checkpointing(self) -> None:
            """Disable gradient checkpointing prior to eval, ONNX export, and student KD."""
            self._grad_ckpt_enabled = False
            if self.mode == "hf_swinv2" and hasattr(self, "swinv2"):
                if hasattr(self.swinv2, "gradient_checkpointing_disable"):
                    self.swinv2.gradient_checkpointing_disable()
            elif hasattr(self, "backbone") and hasattr(self.backbone, "set_grad_checkpointing"):
                self.backbone.set_grad_checkpointing(False)

        def _extract_pooled(self, x: torch.Tensor) -> torch.Tensor:
            if self.training and getattr(self, "_grad_ckpt_enabled", False) and not x.requires_grad:
                x = x.detach().requires_grad_(True)
            if self.mode == "hf_swinv2":
                out = self.swinv2(pixel_values=x, return_dict=False)
                return out[1] if len(out) > 1 and out[1] is not None else out[0].mean(dim=1)
            return self.backbone(x)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            pooled = self._extract_pooled(x)
            hidden = self.fusion_head(pooled)
            for block in self.residual_blocks:
                hidden = block(hidden)

            ai_logit = (self.ai_head(hidden) + self.ai_bias_shift) / self.temperature
            media_type_logits = self.media_type_head(hidden)
            emb_raw = self.embedding_head(hidden)
            norm = torch.sqrt(torch.sum(emb_raw * emb_raw, dim=-1, keepdim=True) + 1e-12)
            embedding = emb_raw / norm
            return ai_logit, media_type_logits, embedding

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
            return self.proj(torch.cat([torch.flatten(self.avg(fmap), 1), torch.flatten(self.max(fmap), 1)], dim=1))

    class ConsolidationStudentNet(nn.Module):
        """Warm-start Student (`lite` MobileNetV3-Large or `standard` ConvNeXt-Tiny) matching 3-head ONNX contract."""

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
            norm = torch.sqrt(torch.sum(proj * proj, dim=-1, keepdim=True) + 1e-12)
            embedding = proj / norm
            ai_logit = self.ai_head(proj) / self.temperature
            media_type_logits = self.media_type_head(proj)
            return ai_logit, media_type_logits, embedding

    def _binary_kd_kl_loss(
        student_logit: torch.Tensor, teacher_logit: torch.Tensor, temperature: float = 2.0
    ) -> torch.Tensor:
        zeros = torch.zeros_like(student_logit)
        s_2 = torch.stack([zeros, student_logit], dim=-1) / temperature
        t_2 = torch.stack([zeros, teacher_logit.detach()], dim=-1) / temperature
        return (
            F.kl_div(F.log_softmax(s_2, dim=-1), F.softmax(t_2, dim=-1), reduction="batchmean")
            * (temperature * temperature)
        )

    def _calibrate_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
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

    def _compute_binary_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
        preds = (probs >= 0.5).astype(np.int64)
        real_mask = labels == 0
        fake_mask = labels == 1
        tn = int(np.sum((preds == 0) & real_mask))
        fp = int(np.sum((preds == 1) & real_mask))
        tp = int(np.sum((preds == 1) & fake_mask))
        fn = int(np.sum((preds == 0) & fake_mask))
        auroc = (
            float(roc_auc_score(labels, probs))
            if roc_auc_score is not None and len(np.unique(labels)) > 1
            else 0.5
        )
        acc = float(accuracy_score(labels, preds)) if accuracy_score is not None else float(np.mean(preds == labels))
        f1 = float(f1_score(labels, preds, zero_division=0)) if f1_score is not None else 0.0
        return {
            "accuracy": round(acc, 4),
            "auroc": round(auroc, 4),
            "f1": round(f1, 4),
            "real_specificity": round(float(tn / max(1, tn + fp)), 4),
            "fake_recall": round(float(tp / max(1, tp + fn)), 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
        }

    def _export_verified_onnx(model: nn.Module, output_path: Path, input_size: int) -> dict[str, Any]:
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

        if sidecar.exists() and onnx is not None:
            loaded = onnx.load(str(output_path), load_external_data=True)
            onnx.save_model(loaded, str(output_path), save_as_external_data=False)
            sidecar.unlink(missing_ok=True)

        if onnx is not None:
            onnx.checker.check_model(onnx.load(str(output_path)))

        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        tx = torch.randn(2, 3, input_size, input_size, dtype=torch.float32)
        ort_ai, ort_mt, ort_emb = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": tx.numpy()})
        assert ort_ai.shape == (2, 1) and ort_mt.shape == (2, 5) and ort_emb.shape == (2, EMBEDDING_DIM)
        assert np.allclose(np.linalg.norm(ort_emb, axis=-1), 1.0, atol=1e-3)
        return {
            "size_bytes": output_path.stat().st_size,
            "sha256": compute_sha256(output_path),
            "opset": 17,
        }

    def _evaluate_onnx_slices(
        onnx_path: Path,
        core_loader: DataLoader,
        reddit_loader: DataLoader,
        domain_loader: DataLoader,
        input_size: int,
    ) -> dict[str, Any]:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        def _eval_bin(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
            ls, ys = [], []
            for x, y_ai, _m, _mt in loader:
                if x.shape[-1] != input_size:
                    x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
                ai_l, _, _ = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x.numpy()})
                ls.append(ai_l.reshape(-1))
                ys.append(y_ai.numpy())
            return np.concatenate(ls), np.concatenate(ys).astype(np.int64)

        core_l, core_y = _eval_bin(core_loader)
        reddit_l, reddit_y = _eval_bin(reddit_loader)
        pooled_m = _compute_binary_metrics(np.concatenate([core_l, reddit_l]), np.concatenate([core_y, reddit_y]))
        core_m = _compute_binary_metrics(core_l, core_y)
        reddit_m = _compute_binary_metrics(reddit_l, reddit_y)

        mt_p, mt_y = [], []
        for x, _y, _m, y_mt in domain_loader:
            if x.shape[-1] != input_size:
                x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
            _, mt_l, _ = sess.run(["ai_logit", "media_type_logits", "embedding"], {"input": x.numpy()})
            mt_p.append(np.argmax(mt_l, axis=-1))
            mt_y.append(y_mt.numpy())
        mt_preds = np.concatenate(mt_p)
        mt_targets = np.concatenate(mt_y)
        mt_acc = round(float(np.mean(mt_preds == mt_targets)), 4)
        ui_mask = mt_targets == MEDIA_TYPE_TO_INDEX["screenshot_ui"]
        rephoto_mask = mt_targets == MEDIA_TYPE_TO_INDEX["photo_of_screen"]

        return {
            **pooled_m,
            "pooled_accuracy": pooled_m["accuracy"],
            "pooled_auroc": pooled_m["auroc"],
            "pooled_f1": pooled_m["f1"],
            "core_accuracy": core_m["accuracy"],
            "core_auroc": core_m["auroc"],
            "reddit_accuracy": reddit_m["accuracy"],
            "reddit_auroc": reddit_m["auroc"],
            "media_type_accuracy": mt_acc,
            "ui_screenshots_accuracy": round(float(np.mean(mt_preds[ui_mask] == mt_targets[ui_mask])), 4) if np.any(ui_mask) else mt_acc,
            "camera_rephoto_accuracy": round(float(np.mean(mt_preds[rephoto_mask] == mt_targets[rephoto_mask])), 4) if np.any(rephoto_mask) else mt_acc,
        }

    def _train_adaptive_teacher(
        teacher: AdaptiveConsolidationTeacher,
        spec: ArchitectureSpec,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        device: torch.device,
        use_bf16: bool,
        grad_accum_steps: int = 2,
    ) -> tuple[AdaptiveConsolidationTeacher, float, float]:
        grad_accum_steps = max(1, int(grad_accum_steps))
        teacher = teacher.to(device)
        used_lora = False

        if spec.action in ("lora_merge", "expand_head_and_lora"):
            # Freeze backbone, inject LoRA adapters (rank=spec.lora_rank, alpha=2*rank)
            for p in teacher.parameters():
                p.requires_grad_(False)
            injected = inject_lora_into_module(
                teacher,
                target_name_substrings=("query", "key", "value", "qkv", "proj", "dense", "fc"),
                rank=spec.lora_rank,
                alpha=float(spec.lora_rank * 2),
                dropout=0.05,
            )
            used_lora = len(injected) > 0
            # Keep adaptive heads & residual refinement blocks trainable
            for mod in (
                teacher.fusion_head,
                teacher.residual_blocks,
                teacher.ai_head,
                teacher.media_type_head,
                teacher.embedding_head,
            ):
                for p in mod.parameters():
                    p.requires_grad_(True)
            teacher.ai_bias_shift.requires_grad_(True)
            trainable = [p for p in teacher.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-2)
            print(
                f"[Teacher] Action={spec.action} | LoRA injected into {len(injected)} layers "
                f"(rank={spec.lora_rank}, alpha={spec.lora_rank * 2}) | "
                f"extra_residual_blocks={spec.extra_residual_blocks} | grad_accum_steps={grad_accum_steps}"
            )
        else:
            # upgrade_backbone: full BF16 fine-tuning of SwinV2-Large (197M) with differential LR
            backbone_params = list(teacher.backbone.parameters())
            head_params = [
                p
                for n, p in teacher.named_parameters()
                if not n.startswith("backbone.")
            ]
            trainable = backbone_params + head_params
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": 8e-6, "weight_decay": 1e-2},
                    {"params": head_params, "lr": 3e-4, "weight_decay": 1e-2},
                ]
            )
            print(
                f"[Teacher] Action=upgrade_backbone ({spec.teacher_backbone}, {spec.teacher_params_m}M) | "
                f"grad_accum_steps={grad_accum_steps}"
            )

        gc_enabled = teacher.enable_gradient_checkpointing()
        print(f"[Teacher] Gradient checkpointing enabled={gc_enabled}")

        total_batches = len(train_loader)
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            teacher.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, steps = 0.0, 0
            for batch_idx, (x, y_ai, ai_mask, y_mt) in enumerate(train_loader, start=1):
                x = x.to(device, non_blocking=True)
                y_ai = y_ai.to(device, non_blocking=True).float()
                ai_mask = ai_mask.to(device, non_blocking=True).float()
                y_mt = y_mt.to(device, non_blocking=True).long()

                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    ai_logit, mt_logits, _emb = teacher(x)
                    y_smooth = y_ai * 0.96 + 0.02
                    bce = F.binary_cross_entropy_with_logits(ai_logit.squeeze(-1), y_smooth, reduction="none")
                    ai_loss = (bce * ai_mask).sum() / ai_mask.sum().clamp(min=1.0)
                    mt_loss = F.cross_entropy(mt_logits, y_mt, label_smoothing=0.05)
                    loss = ai_loss + 0.40 * mt_loss

                (loss / float(grad_accum_steps)).backward()
                loss_sum += float(loss.item())
                steps += 1

                if batch_idx % grad_accum_steps == 0 or batch_idx == total_batches:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.5)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            print(f"[Teacher] Epoch {epoch}/{epochs} ({time.time() - t0:.1f}s) | loss={loss_sum / max(1, steps):.4f}")

        teacher.disable_gradient_checkpointing()
        del optimizer
        if used_lora:
            merged = merge_all_lora(teacher)
            print(f"[Teacher] Merged {len(merged)} LoRA layers into base weights (W_new = W + (alpha/r)*B@A, zero bloat).")

        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        # Platt calibration on val
        teacher.eval()
        teacher.set_temperature(1.0)
        v_logits, v_labels = [], []
        with torch.no_grad():
            for x, y_ai, _m, _mt in val_loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    ai_l, _, _ = teacher(x)
                v_logits.append(ai_l.float().squeeze(-1).cpu().numpy())
                v_labels.append(y_ai.numpy())
        opt_temp, bias_shift = _calibrate_platt(np.concatenate(v_logits), np.concatenate(v_labels))
        with torch.no_grad():
            teacher.ai_bias_shift.add_(bias_shift)
        teacher.set_temperature(opt_temp)
        print(f"[Teacher] Platt calibration: T={opt_temp:.4f}, bias_shift={bias_shift:+.4f}")
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        return teacher, opt_temp, bias_shift

    def _warm_start_redistill_student(
        variant: str,
        teacher: AdaptiveConsolidationTeacher,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        device: torch.device,
        use_bf16: bool,
        warm_start_ckpt: Path | None = None,
    ) -> tuple[ConsolidationStudentNet, float, float]:
        student = ConsolidationStudentNet(variant=variant, pretrained=True).to(device)
        if warm_start_ckpt is not None and warm_start_ckpt.exists():
            state = torch.load(warm_start_ckpt, map_location=device)
            sd = state.get("model_state_dict", state)
            student.load_state_dict(sd, strict=False)
            print(f"[Student:{variant}] Loaded warm-start weights from {warm_start_ckpt}")

        teacher = teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        lr = 8e-5 if variant == "standard" else 1.5e-4
        optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            student.train()
            loss_sum, steps = 0.0, 0
            for x_256, y_ai, ai_mask, y_mt in train_loader:
                x_256 = x_256.to(device, non_blocking=True)
                y_ai = y_ai.to(device, non_blocking=True).float()
                ai_mask = ai_mask.to(device, non_blocking=True).float()
                y_mt = y_mt.to(device, non_blocking=True).long()
                x_224 = F.interpolate(x_256, size=(STUDENT_INPUT_SIZE, STUDENT_INPUT_SIZE), mode="bilinear", align_corners=False)

                with torch.no_grad():
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        t_ai, _, t_emb = teacher(x_256)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    s_ai, s_mt, s_emb = student(x_224)
                    y_smooth = y_ai * 0.96 + 0.02
                    sup = (F.binary_cross_entropy_with_logits(s_ai.squeeze(-1), y_smooth, reduction="none") * ai_mask).sum() / ai_mask.sum().clamp(min=1.0)
                    kd = 0.7 * _binary_kd_kl_loss(s_ai.squeeze(-1), t_ai.squeeze(-1)) + 0.3 * F.mse_loss(s_ai.squeeze(-1), t_ai.squeeze(-1).detach())
                    mt_loss = F.cross_entropy(s_mt, y_mt, label_smoothing=0.05)
                    cos_align = (1.0 - F.cosine_similarity(s_emb.float(), t_emb.float().detach(), dim=-1)).mean()
                    loss = 0.50 * sup + 0.50 * kd + 0.35 * mt_loss + 0.20 * cos_align
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
                optimizer.step()
                loss_sum += float(loss.item())
                steps += 1
            print(f"[Student:{variant}] Fast KD Epoch {epoch}/{epochs} ({time.time() - t0:.1f}s) | loss={loss_sum / max(1, steps):.4f}")

        student.eval()
        student.set_temperature(1.0)
        v_logits, v_labels = [], []
        with torch.no_grad():
            for x, y_ai, _m, _mt in val_loader:
                x = F.interpolate(x.to(device, non_blocking=True), size=(STUDENT_INPUT_SIZE, STUDENT_INPUT_SIZE), mode="bilinear", align_corners=False)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    ai_l, _, _ = student(x)
                v_logits.append(ai_l.float().squeeze(-1).cpu().numpy())
                v_labels.append(y_ai.numpy())
        opt_temp, bias_shift = _calibrate_platt(np.concatenate(v_logits), np.concatenate(v_labels))
        with torch.no_grad():
            student.ai_head.bias.add_(bias_shift)
        student.set_temperature(opt_temp)
        print(f"[Student:{variant}] Platt calibration: T={opt_temp:.4f}, bias_shift={bias_shift:+.4f}")
        return student, opt_temp, bias_shift


# ---------------------------------------------------------------------------
# Main CLI Orchestration
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ImaCheck Stage 2/3 Serverless L4 Continual Consolidation & Automatic Capacity Scaling."
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=os.environ.get("IMACHECK_MODELS_GCS_BUCKET", DEFAULT_GCS_BUCKET),
        help="GCS models bucket (default: env IMACHECK_MODELS_GCS_BUCKET).",
    )
    parser.add_argument(
        "--firestore-database",
        type=str,
        default=os.environ.get("IMACHECK_FIRESTORE_DB", DEFAULT_FIRESTORE_DB),
        help="Firestore database ID containing `submissions` collection.",
    )
    parser.add_argument(
        "--gcs-dataset-cache",
        type=str,
        default="",
        help="GCS URI of cached 54k OpenFake replay tarball (defaults to gs://<bucket>/datasets/openfake_50k_v2.tar).",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/imacheck_consolidate_v2"))
    parser.add_argument("--teacher-epochs", type=int, default=2)
    parser.add_argument("--student-epochs", type=int, default=3)
    parser.add_argument(
        "--teacher-batch-size",
        type=int,
        default=24,
        help="Micro-batch size for SwinV2 Teacher training (fits SwinV2-Base & SwinV2-Large in <14 GB L4 VRAM).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=2,
        help="Gradient accumulation steps for Teacher training (effective batch = teacher_batch_size * grad_accum_steps).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for fast ConvNeXt-Tiny / MobileNetV3-Large student distillation.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--replay-ratio", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN", ""))

    # Dry-run planning mode (no GPU / GCS / Firestore required)
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Compute and print the JSON pre-train capacity & consolidation plan without GPU/GCS/Firestore.",
    )
    parser.add_argument("--dry-run-new-samples", type=int, default=320)
    parser.add_argument("--dry-run-slice-gap", type=float, default=0.025)
    parser.add_argument("--dry-run-revoked-count", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)

    # ------------------------------------------------------------------
    # Fast --dry-run-plan mode (unit/smoke tests, zero GPU/GCS required)
    # ------------------------------------------------------------------
    if args.dry_run_plan:
        sample_history = [
            {"version": "2.0.0", "num_samples": 50_000, "mean_accuracy": 0.892},
        ]
        sample_manifest = {
            "version": "2.0.0",
            "sequenceNumber": 3,
            "models": {
                "teacher": {
                    "metrics": {
                        "core_accuracy": 0.915,
                        "reddit_accuracy": round(0.915 - args.dry_run_slice_gap, 4),
                    }
                }
            },
        }
        sample_ckpt = CheckpointManifest(
            version="2.0.0",
            base_checkpoint_id="teacher_base_v2_0_0",
            backbone_tier="teacher",
            included_submission_ids=["sub_existing_001"],
            total_training_samples=50_000,
        )
        approved_ids = [f"sub_new_{i:04d}" for i in range(max(0, args.dry_run_new_samples))]
        revoked_ids = (
            ["sub_existing_001"]
            if args.dry_run_revoked_count > 0
            else []
        )
        plan = compute_consolidation_plan(
            history=sample_history,
            current_manifest=sample_manifest,
            current_ckpt_manifest=sample_ckpt,
            approved_ids=approved_ids,
            revoked_ids=revoked_ids,
            current_spec=ArchitectureSpec(),
            slice_gap_override=args.dry_run_slice_gap,
        )
        plan["dry_run_plan"] = True
        plan["bucket"] = args.bucket
        plan["firestore_database"] = args.firestore_database
        plan["teacher_batch_size"] = args.teacher_batch_size
        plan["grad_accum_steps"] = args.grad_accum_steps
        plan["student_batch_size"] = args.batch_size
        print(json.dumps(plan, indent=2))
        return 0

    if not TORCH_AVAILABLE or ort is None:
        raise RuntimeError("PyTorch and onnxruntime are required for live L4 consolidation.")

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if "torch_xla" in sys.modules or importlib.util.find_spec("torch_xla") is not None:
        raise RuntimeError("FATAL: torch_xla detected despite XLA import guard.")

    bucket = args.bucket.strip()
    cache_uri = args.gcs_dataset_cache.strip() or f"gs://{bucket}/{DEFAULT_DATASET_CACHE_REL}"
    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    export_dir = work_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load latest pointer, current manifest, checkpoint manifest, and history.json from GCS
    latest_ptr = gcs_read_json(f"gs://{bucket}/latest.json", default={"version": "2.0.0", "sequenceNumber": 3})
    cur_ver = str(latest_ptr.get("version", "2.0.0"))
    current_manifest = gcs_read_json(f"gs://{bucket}/v{cur_ver}/manifest.json", default=latest_ptr) or latest_ptr
    history: list[dict[str, Any]] = gcs_read_json(f"gs://{bucket}/history.json", default=[]) or []

    ckpt_raw = gcs_read_json(f"gs://{bucket}/v{cur_ver}/checkpoint_manifest.json", default=None)
    if ckpt_raw:
        current_ckpt_manifest = CheckpointManifest.from_dict(ckpt_raw)
    else:
        current_ckpt_manifest = CheckpointManifest(
            version=cur_ver,
            base_checkpoint_id="teacher_base_v2_0_0",
            backbone_tier="teacher",
            total_training_samples=50_000,
        )

    cur_spec_raw = gcs_read_json(f"gs://{bucket}/v{cur_ver}/architecture_decision.json", default=None)
    current_spec = ArchitectureSpec.from_dict(cur_spec_raw) if cur_spec_raw else ArchitectureSpec()

    # 2. Fetch approved/auto_approved Firestore submissions + exclude denied/revoked_gdpr (GDPR Art. 17)
    feedback_samples, revoked_ids = fetch_firestore_submissions(
        firestore_db=args.firestore_database,
        bucket_name=bucket,
        feedback_dir=work_dir / "feedback_jpegs",
    )

    # 3. Compute Pre-Train Capacity & Architecture Decision BEFORE training & upload to GCS
    plan = compute_consolidation_plan(
        history=history,
        current_manifest=current_manifest,
        current_ckpt_manifest=current_ckpt_manifest,
        approved_ids=[s.sample_id for s in feedback_samples],
        revoked_ids=revoked_ids,
        current_spec=current_spec,
    )
    next_version = plan["next_version"]
    next_seq = int(plan["next_sequence_number"])
    release_prefix = f"gs://{bucket}/v{next_version}"
    arch_spec = ArchitectureSpec.from_dict(plan["architecture_decision"])
    next_ckpt_manifest = CheckpointManifest.from_dict(plan["next_checkpoint_manifest"])

    print(f"[Consolidate] Planned release v{next_version} (seq {next_seq}) | action={arch_spec.action}")
    print(f"[Consolidate] Reason: {arch_spec.reason}")
    gcs_write_json(
        arch_spec.to_dict(),
        f"{release_prefix}/architecture_decision.json",
        export_dir / "architecture_decision.json",
    )

    # 4. Restore 54k OpenFake replay tarball (~10s) & assemble Experience Replay mix
    replay_train, val_recs, core_test_recs, reddit_test_recs = restore_replay_tarball(
        cache_uri=cache_uri,
        work_dir=work_dir,
        dataset_dir=work_dir / "replay_dataset",
    )
    rng = random.Random(args.seed)
    replay_sample_count = max(
        min(len(replay_train), 8000),
        int(len(feedback_samples) * (args.replay_ratio / max(0.05, 1.0 - args.replay_ratio))),
    )
    sampled_replay = rng.sample(replay_train, k=min(len(replay_train), replay_sample_count))
    # Upsample verified feedback lightly so new concepts get clear gradient signal alongside replay
    fb_repeat = max(1, min(6, len(sampled_replay) // max(1, len(feedback_samples) * 3))) if feedback_samples else 0
    combined_train = sampled_replay + (feedback_samples * fb_repeat)
    rng.shuffle(combined_train)
    print(
        f"[Replay] Combined train set: {len(combined_train)} "
        f"(replay={len(sampled_replay)}, feedback={len(feedback_samples)} x{fb_repeat})"
    )

    pin = device.type == "cuda"
    train_dataset = ReplayConsolidationDataset(
        combined_train, mode="train", image_size=TEACHER_INPUT_SIZE, seed=args.seed
    )
    teacher_train_loader = _make_spawn_dataloader(
        train_dataset,
        batch_size=args.teacher_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    val_loader = _make_spawn_dataloader(
        ReplayConsolidationDataset(val_recs, mode="eval_clean", image_size=TEACHER_INPUT_SIZE, seed=args.seed),
        batch_size=min(32, args.batch_size),
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=pin,
    )
    core_test_loader = _make_spawn_dataloader(
        ReplayConsolidationDataset(core_test_recs, mode="eval_clean", image_size=TEACHER_INPUT_SIZE),
        batch_size=min(64, args.batch_size),
        shuffle=False,
        num_workers=0,
    )
    reddit_test_loader = _make_spawn_dataloader(
        ReplayConsolidationDataset(reddit_test_recs, mode="eval_clean", image_size=TEACHER_INPUT_SIZE),
        batch_size=min(64, args.batch_size),
        shuffle=False,
        num_workers=0,
    )
    domain_test_loader = _make_spawn_dataloader(
        ReplayConsolidationDataset(core_test_recs + reddit_test_recs, mode="eval_domain", image_size=TEACHER_INPUT_SIZE, seed=args.seed + 200),
        batch_size=min(64, args.batch_size),
        shuffle=False,
        num_workers=0,
    )

    # 5. Build Adaptive Teacher, optionally load warm-start weights (unless GDPR clean rebuild or backbone upgrade)
    teacher = AdaptiveConsolidationTeacher(spec=arch_spec, hf_token=args.hf_token.strip() or None)
    if not plan["gdpr_clean_rebuild"] and arch_spec.action != "upgrade_backbone":
        prev_ckpt_uri = f"gs://{bucket}/v{cur_ver}/teacher_checkpoint.pt"
        if gcs_object_exists(prev_ckpt_uri):
            local_prev = gcs_download(prev_ckpt_uri, work_dir / "prev_teacher.pt")
            state = torch.load(local_prev, map_location="cpu")
            teacher.load_state_dict(state.get("model_state_dict", state), strict=False)
            print(f"[Teacher] Warm-started from {prev_ckpt_uri}")

    teacher, t_temp, t_bias = _train_adaptive_teacher(
        teacher=teacher,
        spec=arch_spec,
        train_loader=teacher_train_loader,
        val_loader=val_loader,
        epochs=args.teacher_epochs,
        device=device,
        use_bf16=use_bf16,
        grad_accum_steps=args.grad_accum_steps,
    )
    del teacher_train_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    teacher_pt_path = export_dir / "teacher_checkpoint.pt"
    torch.save({"version": next_version, "arch_spec": arch_spec.to_dict(), "model_state_dict": teacher.state_dict()}, teacher_pt_path)

    teacher_onnx_path = export_dir / f"imacheck-teacher-v{next_version}.onnx"
    _export_verified_onnx(teacher, teacher_onnx_path, input_size=TEACHER_INPUT_SIZE)
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    teacher_metrics = _evaluate_onnx_slices(
        teacher_onnx_path, core_test_loader, reddit_test_loader, domain_test_loader, input_size=TEACHER_INPUT_SIZE
    )
    teacher_metrics.update({"calibrated_temperature": t_temp, "calibrated_bias_shift": t_bias})

    # 6. Enforce RegressionGate on held-out Core + Reddit + Media-Type slices before promoting
    prev_t_metrics = current_manifest.get("models", {}).get("teacher", {}).get("metrics", {})
    baseline_slices = {
        "openfake_val": float(prev_t_metrics.get("core_accuracy", 0.0)),
        "reddit_wild": float(prev_t_metrics.get("reddit_accuracy", 0.0)),
        "ui_screenshots": float(prev_t_metrics.get("media_type_accuracy", 0.0)),
        "camera_rephoto": float(prev_t_metrics.get("media_type_accuracy", 0.0)),
    }
    candidate_slices = {
        "openfake_val": float(teacher_metrics["core_accuracy"]),
        "reddit_wild": float(teacher_metrics["reddit_accuracy"]),
        "ui_screenshots": float(teacher_metrics["ui_screenshots_accuracy"]),
        "camera_rephoto": float(teacher_metrics["camera_rephoto_accuracy"]),
    }
    gate = RegressionGate(
        required_slices=("openfake_val", "reddit_wild", "ui_screenshots", "camera_rephoto"),
        min_floors={"openfake_val": 0.70, "reddit_wild": 0.65, "ui_screenshots": 0.85, "camera_rephoto": 0.70},
    )
    gate_result = gate.evaluate(
        baseline_metrics={k: v for k, v in baseline_slices.items() if v > 0.0},
        candidate_metrics=candidate_slices,
    )
    print(f"[RegressionGate] passed={gate_result.passed} | {gate_result.reason}")
    if not gate_result.passed:
        gcs_write_json(
            {
                "blocked": True,
                "version": next_version,
                "gate_result": gate_result.__dict__,
                "candidate_metrics": teacher_metrics,
                "architecture_decision": arch_spec.to_dict(),
            },
            f"{release_prefix}/regression_blocked_report.json",
            export_dir / "regression_blocked_report.json",
        )
        raise RuntimeError(f"Consolidation blocked by RegressionGate: {gate_result.reason}")

    # 7. Fast warm-start re-distillation of Standard (ConvNeXt-Tiny) & Lite (MobileNetV3-Large)
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    student_train_loader = _make_spawn_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    student_artifacts: dict[str, tuple[Path, dict[str, Any]]] = {}
    for variant in ("standard", "lite"):
        prev_stu_uri = f"gs://{bucket}/v{cur_ver}/{variant}_checkpoint.pt"
        warm_ckpt = (
            gcs_download(prev_stu_uri, work_dir / f"prev_{variant}.pt")
            if gcs_object_exists(prev_stu_uri) and not plan["gdpr_clean_rebuild"]
            else None
        )
        stu, s_temp, s_bias = _warm_start_redistill_student(
            variant=variant,
            teacher=teacher,
            train_loader=student_train_loader,
            val_loader=val_loader,
            epochs=args.student_epochs,
            device=device,
            use_bf16=use_bf16,
            warm_start_ckpt=warm_ckpt,
        )
        stu_pt = export_dir / f"{variant}_checkpoint.pt"
        torch.save({"version": next_version, "model_state_dict": stu.state_dict()}, stu_pt)
        gcs_upload(stu_pt, f"{release_prefix}/{stu_pt.name}")

        fp32_onnx = export_dir / f"imacheck-{variant}-v{next_version}.onnx"
        _export_verified_onnx(stu, fp32_onnx, input_size=STUDENT_INPUT_SIZE)

        final_onnx = fp32_onnx
        if variant == "standard" and quantize_dynamic is not None and QuantType is not None:
            int8_onnx = export_dir / f"imacheck-standard-v{next_version}-int8.onnx"
            try:
                quantize_dynamic(
                    model_input=str(fp32_onnx),
                    model_output=str(int8_onnx),
                    weight_type=QuantType.QUInt8,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )
                if int8_onnx.stat().st_size <= MAX_STANDARD_SIZE_BYTES:
                    shutil.copy2(int8_onnx, final_onnx)
            except Exception as exc:
                print(f"[Quant] Standard INT8 skipped: {exc}")

        s_metrics = _evaluate_onnx_slices(
            final_onnx, core_test_loader, reddit_test_loader, domain_test_loader, input_size=STUDENT_INPUT_SIZE
        )
        s_metrics.update({"calibrated_temperature": s_temp, "calibrated_bias_shift": s_bias})
        student_artifacts[variant] = (final_onnx, s_metrics)

        del stu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 8. Upload all 3 ONNX binaries, manifests, history.json, and atomic latest.json pointer
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    released_at_ms = int(time.time() * 1000)

    def _entry(tier: str, path: Path, input_size: int, arch_label: str, metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"imacheck_{tier}_v{next_version.replace('.', '_')}",
            "version": next_version,
            "tier": tier,
            "sequenceNumber": next_seq,
            "architecture": arch_label,
            "sizeBytes": path.stat().st_size,
            "sha256": compute_sha256(path),
            "downloadUrl": f"/models/{path.name}",
            "opsetVersion": 17,
            "input": {"name": "input", "shape": [1, 3, input_size, input_size], "dtype": "float32", "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            "outputs": {"ai_logit": [1, 1], "media_type_logits": [1, len(MEDIA_TYPES)], "embedding": [1, EMBEDDING_DIM]},
            "mediaTypes": list(MEDIA_TYPES),
            "metrics": metrics,
            "includedSubmissionCount": len(next_ckpt_manifest.active_submission_ids()),
            "revokedSubmissionIds": next_ckpt_manifest.revoked_submission_ids,
            "isActive": True,
            "createdAt": created_at,
            "releasedAtMs": released_at_ms,
        }

    lite_path, lite_metrics = student_artifacts["lite"]
    std_path, std_metrics = student_artifacts["standard"]

    lite_entry = _entry("lite", lite_path, STUDENT_INPUT_SIZE, "mobilenet_v3_large-multiscale-highpass-multihead-fp32-onnx", lite_metrics)
    std_entry = _entry("standard", std_path, STUDENT_INPUT_SIZE, "convnext_tiny-multiscale-highpass-multihead-int8-onnx", std_metrics)
    teacher_entry = _entry("teacher", teacher_onnx_path, TEACHER_INPUT_SIZE, f"{arch_spec.teacher_backbone}-adaptive-multihead-fp32-onnx", teacher_metrics)

    for artifact in (teacher_pt_path, teacher_onnx_path, std_path, lite_path):
        gcs_upload(artifact, f"{release_prefix}/{artifact.name}")

    manifest_payload = {
        "manifestVersion": 1,
        "version": next_version,
        "sequenceNumber": next_seq,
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
        "architectureDecision": arch_spec.to_dict(),
        "createdAt": created_at,
        "releasedAtMs": released_at_ms,
        "lite": lite_entry,
        "standard": std_entry,
        "teacher": teacher_entry,
        "models": {"lite": lite_entry, "standard": std_entry, "teacher": teacher_entry},
    }
    gcs_write_json(manifest_payload, f"{release_prefix}/manifest.json", export_dir / "manifest.json")

    next_ckpt_manifest.metrics = {
        "openfake_val": float(teacher_metrics["core_accuracy"]),
        "reddit_wild": float(teacher_metrics["reddit_accuracy"]),
        "ui_screenshots": float(teacher_metrics["ui_screenshots_accuracy"]),
        "camera_rephoto": float(teacher_metrics["camera_rephoto_accuracy"]),
    }
    gcs_write_json(
        next_ckpt_manifest.to_dict(),
        f"{release_prefix}/checkpoint_manifest.json",
        export_dir / "checkpoint_manifest.json",
    )

    history.append(
        {
            "version": next_version,
            "sequenceNumber": next_seq,
            "createdAt": created_at,
            "num_samples": next_ckpt_manifest.total_training_samples,
            "mean_accuracy": float(teacher_metrics["pooled_accuracy"]),
            "core_accuracy": float(teacher_metrics["core_accuracy"]),
            "reddit_accuracy": float(teacher_metrics["reddit_accuracy"]),
            "architecture_decision": arch_spec.to_dict(),
        }
    )
    gcs_write_json(history, f"gs://{bucket}/history.json", export_dir / "history.json")
    gcs_write_json(
        {
            "version": next_version,
            "sequenceNumber": next_seq,
            "manifestUri": f"{release_prefix}/manifest.json",
            "updatedAt": created_at,
            "architectureDecision": arch_spec.to_dict(),
        },
        f"gs://{bucket}/latest.json",
        export_dir / "latest.json",
    )

    print(f"=== IMACHECK CONSOLIDATION v{next_version} COMPLETE in {time.time() - t_start:.1f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
