"""Tests for LoRA exact weight merging, CheckpointManifest, RegressionGate, CapacityPlateauMonitor, ONNX manifest, and Colab notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from imacheck_ml.config import (
    BENCHMARK_SLICES,
    MODEL_TIER_SPECS,
    TrainingConfig,
    get_tier_spec,
)
from imacheck_ml.continual.lora_replay import (
    CapacityPlateauMonitor,
    CapacityRunPoint,
    CheckpointManifest,
    NumPyLoRALinear,
    RegressionGate,
)
from imacheck_ml.export.onnx_export import (
    build_artifact_entry,
    load_model_manifest,
    verify_artifact_checksum,
    write_model_manifest,
)
from imacheck_ml.models.multihead import decode_prediction


def test_lora_weight_merge_exact_mathematical_equivalence() -> None:
    rng = np.random.default_rng(42)
    in_dim, out_dim, rank = 32, 16, 4
    alpha = 12.0

    w_base = rng.normal(0.0, 0.2, size=(out_dim, in_dim))
    bias = rng.normal(0.0, 0.1, size=(out_dim,))
    lora_A = rng.normal(0.0, 0.3, size=(rank, in_dim))
    lora_B = rng.normal(0.0, 0.3, size=(out_dim, rank))

    layer = NumPyLoRALinear(
        weight=w_base,
        bias=bias,
        rank=rank,
        alpha=alpha,
        lora_A=lora_A,
        lora_B=lora_B,
    )

    x = rng.normal(0.0, 1.0, size=(10, in_dim))
    out_before_merge = layer.forward(x)

    w_merged = layer.merge_into_base()
    expected_w = w_base + (alpha / rank) * (lora_B @ lora_A)
    np.testing.assert_allclose(w_merged, expected_w, atol=1e-12)
    assert layer.merged is True
    assert np.all(layer.lora_A == 0.0)
    assert np.all(layer.lora_B == 0.0)

    out_after_merge = layer.forward(x)
    np.testing.assert_allclose(out_after_merge, out_before_merge, atol=1e-12)


def test_checkpoint_manifest_gdpr_clean_rebuild(tmp_path: Path) -> None:
    manifest = CheckpointManifest(
        version="1.1.0",
        base_checkpoint_id="standard_base_v1_abcdef1234",
        backbone_tier="standard",
        parent_version="1.0.0",
        included_submission_ids=["sub_01", "sub_02", "sub_03"],
        revoked_submission_ids=[],
        metrics={"openfake_val": 0.94},
        total_training_samples=50_000,
    )

    saved = manifest.save(tmp_path / "checkpoint_manifest.json")
    loaded = CheckpointManifest.load(saved)
    assert loaded.base_checkpoint_id == manifest.base_checkpoint_id
    assert loaded.active_submission_ids() == ["sub_01", "sub_02", "sub_03"]

    # Revoking an unrelated ID does NOT require clean rebuild
    assert loaded.requires_clean_rebuild(["sub_999"]) is False

    # Revoking a baked-in ID MUST trigger a clean rebuild from immutable base
    assert loaded.requires_clean_rebuild(["sub_02"]) is True
    clean_plan = loaded.plan_clean_rebuild(
        all_approved_ids=["sub_01", "sub_02", "sub_03", "sub_04"],
        all_revoked_ids=["sub_02"],
        new_version="1.2.0",
    )
    assert clean_plan.base_checkpoint_id == loaded.base_checkpoint_id
    assert clean_plan.parent_version is None
    assert "sub_02" not in clean_plan.included_submission_ids
    assert clean_plan.included_submission_ids == ["sub_01", "sub_03", "sub_04"]
    assert "sub_02" in clean_plan.revoked_submission_ids


def test_regression_gate_pass_and_fail_modes() -> None:
    baseline = {
        "openfake_val": 0.940,
        "reddit_wild": 0.890,
        "ui_screenshots": 0.965,
        "camera_rephoto": 0.850,
        "art_3d_game": 0.870,
    }
    gate = RegressionGate()

    # Pass: improvements & tiny acceptable noise within tolerance
    good_candidate = {
        "openfake_val": 0.946,
        "reddit_wild": 0.895,
        "ui_screenshots": 0.963,  # -0.002 within 0.005 tolerance
        "camera_rephoto": 0.862,
        "art_3d_game": 0.874,
    }
    res_pass = gate.evaluate(baseline, good_candidate)
    assert res_pass.passed is True
    assert res_pass.failed_slices == []
    assert res_pass.missing_slices == []

    # Fail: ui_screenshots regressed beyond strict 0.005 tolerance
    regressed_ui = dict(good_candidate, ui_screenshots=0.950)
    res_fail = gate.evaluate(baseline, regressed_ui)
    assert res_fail.passed is False
    assert "ui_screenshots" in res_fail.failed_slices

    # Fail: missing required benchmark slice
    incomplete = {k: v for k, v in good_candidate.items() if k != "camera_rephoto"}
    res_missing = gate.evaluate(baseline, incomplete)
    assert res_missing.passed is False
    assert "camera_rephoto" in res_missing.missing_slices


def test_capacity_plateau_monitor_recommendations() -> None:
    monitor = CapacityPlateauMonitor(
        min_gain=0.005,
        min_data_growth_ratio=1.5,
        window=3,
        accuracy_ceiling=0.985,
    )

    # Still scaling well -> stay on current tier
    scaling_history = [
        CapacityRunPoint("1.0.0", 50_000, 0.880),
        CapacityRunPoint("1.1.0", 75_000, 0.895),
        CapacityRunPoint("1.2.0", 100_000, 0.912),
    ]
    rec_ok = monitor.evaluate(scaling_history, current_tier="lite")
    assert rec_ok.saturated is False
    assert rec_ok.should_upgrade_and_redistill is False
    assert rec_ok.recommended_tier == "lite"

    # Data doubled (2x) with only +0.002 gain -> capacity plateau!
    plateau_history = [
        CapacityRunPoint("1.0.0", 50_000, 0.902),
        CapacityRunPoint("1.1.0", 75_000, 0.903),
        CapacityRunPoint("1.2.0", 100_000, 0.904),
    ]
    rec_upgrade_lite = monitor.evaluate(plateau_history, current_tier="lite")
    assert rec_upgrade_lite.saturated is True
    assert rec_upgrade_lite.should_upgrade_and_redistill is True
    assert rec_upgrade_lite.recommended_tier == "standard"

    rec_upgrade_std = monitor.evaluate(plateau_history, current_tier="standard")
    assert rec_upgrade_std.saturated is True
    assert rec_upgrade_std.recommended_tier == "teacher"


def test_model_tier_specs_config_and_onnx_manifest_roundtrip(tmp_path: Path) -> None:
    assert set(MODEL_TIER_SPECS.keys()) == {"lite", "standard", "teacher"}
    assert get_tier_spec("lite").target_int8_mb_max <= 15.0
    assert 25.0 <= get_tier_spec("standard").target_int8_mb_min <= 45.0
    assert get_tier_spec("teacher").approx_params_millions > 80.0
    assert len(BENCHMARK_SLICES) == 5

    cfg = TrainingConfig(tier="standard", epochs=3)
    cfg_rt = TrainingConfig.from_dict(cfg.to_dict())
    assert cfg_rt.tier == "standard"
    assert cfg_rt.epochs == 3

    decoded = decode_prediction(
        ai_logit=2.0,
        media_type_logits=np.array([0.1, 0.2, 3.0, 0.0, -0.5]),
        embedding=np.array([3.0, 4.0]),
        temperature=1.0,
    )
    assert decoded.ai_prob > 0.85
    assert decoded.media_type == "meme_text"
    np.testing.assert_allclose(np.linalg.norm(decoded.embedding), 1.0, atol=1e-6)

    # Create mock ONNX files and verify OTA manifest + SHA-256 verification
    lite_bin = tmp_path / "imacheck_lite_1.0.0_int8.onnx"
    std_bin = tmp_path / "imacheck_standard_1.0.0_int8.onnx"
    lite_bin.write_bytes(b"mock-onnx-lite-weights-payload")
    std_bin.write_bytes(b"mock-onnx-standard-weights-payload-extended")

    lite_entry = build_artifact_entry(lite_bin, "lite", "1.0.0", "https://cdn.imacheck.app/models/v1")
    std_entry = build_artifact_entry(std_bin, "standard", "1.0.0", "https://cdn.imacheck.app/models/v1")

    assert verify_artifact_checksum(lite_bin, lite_entry.sha256) is True
    assert verify_artifact_checksum(lite_bin, "0" * 64) is False

    manifest_file = write_model_manifest(
        entries=[lite_entry, std_entry],
        output_path=tmp_path / "model_manifest.json",
        release_version="1.0.0",
    )
    loaded_manifest = load_model_manifest(manifest_file)
    assert loaded_manifest.release_version == "1.0.0"
    assert set(loaded_manifest.models.keys()) == {"lite", "standard"}
    assert loaded_manifest.models["lite"].sha256 == lite_entry.sha256
    assert loaded_manifest.models["standard"].size_bytes == std_bin.stat().st_size


def test_colab_notebooks_are_valid_json_and_valid_python_syntax() -> None:
    nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
    expected_notebooks = [
        "01_train_teacher_openfake.ipynb",
        "02_distill_and_export_onnx.ipynb",
        "03_continual_lora_update_and_unlearn.ipynb",
    ]
    for name in expected_notebooks:
        nb_path = nb_dir / name
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert isinstance(data["cells"], list) and len(data["cells"]) >= 5

        code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 4
        for cell in code_cells:
            source = "".join(cell["source"])
            # Filter Colab shell/magic lines (!pip, !nvidia-smi, %...) preserving indentation
            cleaned_lines = [
                (
                    line[: len(line) - len(line.lstrip())] + "pass"
                    if line.lstrip().startswith(("!", "%"))
                    else line
                )
                for line in source.splitlines()
            ]
            ast.parse("\n".join(cleaned_lines), filename=name)
