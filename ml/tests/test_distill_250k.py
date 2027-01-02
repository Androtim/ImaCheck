"""Tests for ImaCheck v2.1.0 250k-image turbo student distillation pipeline, augmentations, gate, and YAML."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ML_ROOT = Path(__file__).resolve().parent.parent
DISTILL_SCRIPT = ML_ROOT / "scripts" / "distill_students_250k.py"
DISTILL_YAML = ML_ROOT / "scripts" / "cloudrun_distill_250k.yaml"


def _load_distill_module():
    spec = importlib.util.spec_from_file_location("distill_students_250k", DISTILL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_real_world_social_and_moire_augmentations() -> None:
    mod = _load_distill_module()
    rng = np.random.default_rng(123)
    arr = rng.integers(20, 235, size=(256, 256, 3), dtype=np.uint8)
    base_img = Image.fromarray(arr, mode="RGB")

    # Double JPEG/WebP + resize + mild blur preserves dimensions and alters pixels
    degraded = mod.apply_real_world_social_degradation(
        base_img, rng=np.random.default_rng(7), double_recompress_prob=1.0, blur_prob=1.0
    )
    assert degraded.size == (256, 256)
    assert degraded.mode == "RGB"
    assert not np.array_equal(np.asarray(degraded), arr)

    # Exercise all 5 domain branches across deterministic seeds
    seen_media_types: set[int] = set()
    for seed in range(40):
        aug_img, ai_mask, mt_idx, _is_clean = mod.apply_domain_student_augmentation(
            base_img, image_size=224, rng=np.random.default_rng(seed)
        )
        assert aug_img.size == (224, 224)
        assert aug_img.mode == "RGB"
        assert ai_mask in (0.0, 1.0)
        assert 0 <= mt_idx < 5
        seen_media_types.add(mt_idx)

    # All 5 classes (photo, screenshot_ui, meme_text, art_3d_game, photo_of_screen) must be covered
    assert seen_media_types == {0, 1, 2, 3, 4}


def test_v2_1_promotion_gate_strict_baselines() -> None:
    mod = _load_distill_module()

    good_lite = {"pooled_auroc": 0.9250, "real_specificity": 0.935}
    good_std = {"pooled_auroc": 0.9450, "real_specificity": 0.942}
    passed, failures = mod.evaluate_v2_1_promotion_gate(
        lite_metrics=good_lite,
        standard_metrics=good_std,
        lite_size_bytes=13_600_000,
        standard_size_bytes=34_500_000,
    )
    assert passed is True
    assert failures == []

    # Regression below v2.0.0 Lite AUROC (0.8956) or Real Spec (< 0.91) must fail
    bad_lite = {"pooled_auroc": 0.8950, "real_specificity": 0.905}
    passed_bad, failures_bad = mod.evaluate_v2_1_promotion_gate(
        lite_metrics=bad_lite,
        standard_metrics=good_std,
        lite_size_bytes=13_600_000,
        standard_size_bytes=34_500_000,
    )
    assert passed_bad is False
    assert len(failures_bad) == 2

    # Regression below v2.0.0 Standard AUROC (0.9085) or oversize (> 40 MB) must fail
    bad_std = {"pooled_auroc": 0.9080, "real_specificity": 0.92}
    passed_std, failures_std = mod.evaluate_v2_1_promotion_gate(
        lite_metrics=good_lite,
        standard_metrics=bad_std,
        lite_size_bytes=13_600_000,
        standard_size_bytes=45_000_000,
    )
    assert passed_std is False
    assert len(failures_std) == 2


def test_cloudrun_distill_250k_yaml_spec() -> None:
    assert DISTILL_YAML.exists(), f"Missing Cloud Run YAML: {DISTILL_YAML}"
    text = DISTILL_YAML.read_text(encoding="utf-8")
    for required in (
        "name: imacheck-distill-250k-gpu",
        "europe-west4",
        "run.googleapis.com/launch-stage: BETA",
        "run.googleapis.com/accelerator: nvidia-l4",
        "timeoutSeconds: 21600",
        'cpu: "8"',
        "memory: 32Gi",
        'nvidia.com/gpu: "1"',
        "PYTORCH_CUDA_ALLOC_CONF",
        "distill_students_250k.py",
        "imacheck_ml.tar.gz",
        "--target-train-samples=250000",
        "--student-epochs=8",
        "--batch-size=128",
    ):
        assert required in text, f"Expected '{required}' in {DISTILL_YAML.name}"


def test_distill_students_250k_dry_run_end_to_end() -> None:
    assert DISTILL_SCRIPT.exists(), f"Missing script: {DISTILL_SCRIPT}"
    res = subprocess.run(
        [sys.executable, str(DISTILL_SCRIPT), "--dry-run", "--num-workers=0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"distill_students_250k.py --dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    # Verify exported manifest, eval report, and teacher .npz target cache exist & are valid
    work_dir = Path("/tmp/imacheck_distill_250k_dry_run")
    manifest_path = work_dir / "exports" / "manifest.json"
    report_path = work_dir / "exports" / "eval_report.json"
    targets_npz = work_dir / "teacher_targets_250k.npz"
    lite_onnx = work_dir / "exports" / "imacheck-lite-v2.1.0.onnx"
    std_onnx = work_dir / "exports" / "imacheck-standard-v2.1.0.onnx"

    assert manifest_path.exists()
    assert report_path.exists()
    assert targets_npz.exists()
    assert lite_onnx.exists()
    assert std_onnx.exists()

    with np.load(targets_npz) as z:
        assert z["ai_logit"].shape == (24, 1)
        assert z["media_type_logits"].shape == (24, 5)
        assert z["embedding"].shape == (24, 64)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == "2.1.0"
    assert manifest["sequenceNumber"] == 4
    assert set(manifest["models"].keys()) == {"lite", "standard", "teacher"}
    assert manifest["models"]["lite"]["outputs"] == {
        "ai_logit": [1, 1],
        "media_type_logits": [1, 5],
        "embedding": [1, 64],
    }
    assert manifest["models"]["standard"]["outputs"] == {
        "ai_logit": [1, 1],
        "media_type_logits": [1, 5],
        "embedding": [1, 64],
    }
