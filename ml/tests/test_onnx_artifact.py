"""End-to-end verification tests for exported ImaCheck v2.0.0 ONNX model, eval report, and SHA-256 manifest."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from imacheck_ml.config import MEDIA_TYPES
from imacheck_ml.export.onnx_export import (
    compute_sha256,
    get_file_size_bytes,
    verify_artifact_checksum,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "public" / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"
EVAL_REPORT_PATH = MODELS_DIR / "eval_report.json"
MAX_LITE_SIZE_BYTES = 18 * 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _active_onnx_path() -> tuple[dict, Path]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rel = str(manifest["downloadUrl"]).lstrip("/")
    onnx_path = REPO_ROOT / "public" / rel
    return manifest, onnx_path


def _preprocess_pil(img: Image.Image, size: int = 224) -> np.ndarray:
    rgb = img.convert("RGB")
    w, h = rgb.size
    crop = min(w, h)
    left = (w - crop) // 2
    top = (h - crop) // 2
    resized = rgb.crop((left, top, left + crop, top + crop)).resize(
        (size, size), resample=Image.Resampling.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    nchw = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    return (nchw - IMAGENET_MEAN) / IMAGENET_STD


def test_manifest_and_onnx_sha256_integrity() -> None:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    assert EVAL_REPORT_PATH.exists(), f"Missing eval report: {EVAL_REPORT_PATH}"
    manifest, onnx_path = _active_onnx_path()
    assert onnx_path.exists(), f"Missing active ONNX binary: {onnx_path}"

    assert manifest["version"] == "2.1.0"
    assert manifest["sequenceNumber"] == 4
    assert manifest["tier"] == "lite"
    assert manifest["downloadUrl"] == "/models/imacheck-lite-v2.1.0.onnx"
    assert manifest["mediaTypes"] == list(MEDIA_TYPES)

    actual_size = get_file_size_bytes(onnx_path)
    actual_sha = compute_sha256(onnx_path)
    assert actual_size <= MAX_LITE_SIZE_BYTES
    assert manifest["sizeBytes"] == actual_size
    assert manifest["sha256"] == actual_sha
    assert verify_artifact_checksum(onnx_path, manifest["sha256"])

    # Verify nested lite entry matches local v2.1.0 ONNX binary exactly
    lite_entry = manifest["models"]["lite"]
    assert lite_entry["version"] == "2.1.0"
    assert lite_entry["sequenceNumber"] == 4
    assert lite_entry["sha256"] == actual_sha
    assert lite_entry["sizeBytes"] == actual_size
    assert lite_entry["downloadUrl"] == "/models/imacheck-lite-v2.1.0.onnx"

    # Verify all 3 tiers (lite/standard v2.1.0, teacher v2.0.0) are registered with valid hashes & metrics
    expected_versions = {"lite": ("2.1.0", 4), "standard": ("2.1.0", 4), "teacher": ("2.0.0", 3)}
    for tier, (exp_ver, exp_seq) in expected_versions.items():
        entry = manifest["models"][tier]
        assert entry["version"] == exp_ver
        assert entry["sequenceNumber"] == exp_seq
        assert SHA256_RE.match(entry["sha256"]), f"Invalid SHA-256 for {tier}: {entry['sha256']}"
        assert int(entry["sizeBytes"]) > 0
        m = entry["metrics"]
        for key in ("accuracy", "auroc", "f1", "media_type_accuracy", "real_specificity", "fake_recall"):
            assert 0.0 < float(m[key]) <= 1.0, f"Invalid metric {tier}.{key}: {m[key]}"

    # Lite v2.1.0 must strictly beat v2.0.0 baseline (AUROC 0.8956, Core AUROC 0.9159)
    lite_metrics = manifest["metrics"]
    assert float(lite_metrics["auroc"]) > 0.8956
    assert float(lite_metrics["core_auroc"]) > 0.95
    assert float(lite_metrics["media_type_accuracy"]) >= 0.95

    # Cross-check eval_report.json parity
    report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["version"] == "2.1.0"
    assert report["sequenceNumber"] == 4
    assert report["dryRun"] is False
    assert report["lite"]["active_sha256"] == actual_sha
    assert report["lite"]["active_size_bytes"] == actual_size


def test_onnx_runtime_inference_contract() -> None:
    ort = pytest.importorskip("onnxruntime")
    _manifest, onnx_path = _active_onnx_path()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    input_names = [i.name for i in sess.get_inputs()]
    output_names = [o.name for o in sess.get_outputs()]
    assert input_names == ["input"]
    assert output_names == ["ai_logit", "media_type_logits", "embedding"]

    img1 = Image.fromarray(np.full((256, 256, 3), 120, dtype=np.uint8), mode="RGB")
    img2 = Image.fromarray(
        np.random.default_rng(7).integers(0, 256, size=(256, 256, 3), dtype=np.uint8),
        mode="RGB",
    )
    batch = np.concatenate([_preprocess_pil(img1), _preprocess_pil(img2)], axis=0)
    ai_logit, mt_logits, emb = sess.run(output_names, {"input": batch})

    assert ai_logit.shape == (2, 1)
    assert mt_logits.shape == (2, 5)
    assert emb.shape == (2, 64)
    assert np.all(np.isfinite(ai_logit))
    assert np.all(np.isfinite(mt_logits))
    assert np.all(np.isfinite(emb))

    norms = np.linalg.norm(emb, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)
