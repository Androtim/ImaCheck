"""Unit tests for CapacityPlanner, ResidualRefinementBlock, MultiHeadDetector ONNX export, and consolidate_v2 dry-run."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from imacheck_ml.continual import (
    ArchitectureSpec,
    CapacityPlanner,
    CapacityRunPoint,
)

ML_ROOT = Path(__file__).resolve().parent.parent
CONSOLIDATE_SCRIPT = ML_ROOT / "scripts" / "consolidate_v2.py"
CLOUDRUN_YAML = ML_ROOT / "scripts" / "cloudrun_consolidate_v2.yaml"


# ---------------------------------------------------------------------------
# 1. CapacityPlanner — All 3 Branches + Adaptive LoRA Ranks
# ---------------------------------------------------------------------------

def test_capacity_planner_lora_merge_branch_and_adaptive_ranks() -> None:
    planner = CapacityPlanner()
    scaling_history = [
        CapacityRunPoint("2.0.0", 50_000, 0.880),
        CapacityRunPoint("2.1.0", 65_000, 0.895),
        CapacityRunPoint("2.2.0", 80_000, 0.912),
    ]
    base_spec = ArchitectureSpec()

    # < 250 samples -> lora_rank = 8
    plan_small = planner.decide(scaling_history, new_samples_count=120, slice_gap=0.02, current_spec=base_spec)
    assert plan_small.action == "lora_merge"
    assert plan_small.teacher_backbone == "swinv2-base"
    assert plan_small.teacher_params_m == 87.2
    assert plan_small.head_hidden_dim == 512
    assert plan_small.extra_residual_blocks == 0
    assert plan_small.lora_rank == 8

    # 250..749 samples (under 500 head-expansion trigger) -> lora_rank = 16
    plan_med = planner.decide(scaling_history, new_samples_count=350, slice_gap=0.015, current_spec=base_spec)
    assert plan_med.action == "lora_merge"
    assert plan_med.lora_rank == 16

    # >= 750 samples when extra_residual_blocks already at max (2) -> lora_merge with lora_rank = 32
    max_head_spec = ArchitectureSpec(
        teacher_backbone="swinv2-base",
        teacher_params_m=87.2,
        head_hidden_dim=768,
        extra_residual_blocks=2,
        lora_rank=16,
    )
    plan_large_capped = planner.decide(
        scaling_history, new_samples_count=820, slice_gap=0.01, current_spec=max_head_spec
    )
    assert plan_large_capped.action == "lora_merge"
    assert plan_large_capped.head_hidden_dim == 768
    assert plan_large_capped.extra_residual_blocks == 2
    assert plan_large_capped.lora_rank == 32


def test_capacity_planner_expand_head_and_lora_branch() -> None:
    planner = CapacityPlanner()
    healthy_history = [
        {"version": "2.0.0", "num_samples": 50_000, "mean_accuracy": 0.890},
        {"version": "2.1.0", "num_samples": 60_000, "mean_accuracy": 0.902},
    ]

    # Trigger 1: Hard-slice gap > 0.04 (Reddit/UI lags Core by >4%)
    plan_gap = planner.decide(
        healthy_history,
        new_samples_count=180,
        slice_gap=0.055,
        current_spec=ArchitectureSpec(head_hidden_dim=512, extra_residual_blocks=0),
    )
    assert plan_gap.action == "expand_head_and_lora"
    assert plan_gap.teacher_backbone == "swinv2-base"
    assert plan_gap.teacher_params_m == 87.2
    assert plan_gap.head_hidden_dim == 768
    assert plan_gap.extra_residual_blocks == 1
    assert plan_gap.lora_rank == 16

    # Trigger 2: Large feedback batch >= 750 while extra_residual_blocks == 1 -> increments to 2 & rank 32
    plan_big = planner.decide(
        healthy_history,
        new_samples_count=800,
        slice_gap=0.01,
        current_spec=plan_gap,
    )
    assert plan_big.action == "expand_head_and_lora"
    assert plan_big.head_hidden_dim == 768
    assert plan_big.extra_residual_blocks == 2
    assert plan_big.lora_rank == 32


def test_capacity_planner_upgrade_backbone_branch_on_saturation() -> None:
    planner = CapacityPlanner()
    # Data grew 2.0x (50k -> 100k) with only +0.002 accuracy gain (< 0.004) below 0.985 ceiling
    saturated_history = [
        CapacityRunPoint("2.0.0", 50_000, 0.900),
        CapacityRunPoint("2.1.0", 75_000, 0.901),
        CapacityRunPoint("2.2.0", 100_000, 0.902),
    ]
    current = ArchitectureSpec(
        teacher_backbone="swinv2-base",
        teacher_params_m=87.2,
        head_hidden_dim=512,
        extra_residual_blocks=0,
        lora_rank=8,
    )
    plan = planner.decide(
        saturated_history,
        new_samples_count=200,
        slice_gap=0.01,
        current_spec=current,
    )
    assert plan.action == "upgrade_backbone"
    assert plan.teacher_backbone == "swinv2-large"
    assert plan.teacher_params_m == 197.0
    assert plan.head_hidden_dim == 768
    assert plan.extra_residual_blocks == 1
    assert plan.lora_rank == 16

    # Verify serialization roundtrip
    rt = ArchitectureSpec.from_dict(plan.to_dict())
    assert rt == plan


# ---------------------------------------------------------------------------
# 2. ResidualRefinementBlock Identity Init & Gradient Flow
# ---------------------------------------------------------------------------

def test_residual_refinement_block_identity_at_init_and_trainable() -> None:
    torch = pytest.importorskip("torch")
    from imacheck_ml.models.multihead import ResidualRefinementBlock

    torch.manual_seed(7)
    block = ResidualRefinementBlock(dim=768)
    x = torch.randn(4, 768, requires_grad=True)

    # Strictly identity-preserving at initialization: block(x) == x + 0 == x
    y = block(x)
    assert torch.allclose(y, x, atol=1e-6)

    # Must receive non-zero gradients on backward pass and learn non-identity refinement
    target = torch.randn_like(y)
    loss = torch.nn.functional.mse_loss(y, target)
    loss.backward()

    assert block.fc2.weight.grad is not None
    assert block.fc2.bias.grad is not None
    assert float(block.fc2.weight.grad.abs().sum().item()) > 0.0
    assert float(block.fc2.bias.grad.abs().sum().item()) > 0.0

    # After 1 optimizer step, output smoothly moves away from exact identity
    opt = torch.optim.SGD(block.parameters(), lr=0.1)
    opt.step()
    with torch.no_grad():
        y_after = block(x.detach())
    assert not torch.allclose(y_after, x.detach(), atol=1e-6)


# ---------------------------------------------------------------------------
# 3. MultiHeadDetector 3-Head Contract & ONNX Export
# ---------------------------------------------------------------------------

def test_multihead_detector_adaptive_head_shapes_and_onnx_export(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    from imacheck_ml.models.multihead import MultiHeadDetector

    torch.manual_seed(42)
    model = MultiHeadDetector(
        tier="standard",
        pretrained=False,
        embedding_dim=64,
        head_hidden_dim=768,
        extra_residual_blocks=1,
        use_fallback_backbone=True,
    ).eval()

    x = torch.randn(3, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        ai_logit, media_type_logits, embedding = model(x)

    assert ai_logit.shape == (3, 1)
    assert media_type_logits.shape == (3, 5)
    assert embedding.shape == (3, 64)
    norms = torch.linalg.norm(embedding, dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    # Live identity-preserving expansion: adding another zero-init block must not change outputs!
    model.add_residual_refinement_block()
    assert model.extra_residual_blocks == 2
    with torch.no_grad():
        ai_logit_2, mt_2, emb_2 = model(x)
    assert torch.allclose(ai_logit_2, ai_logit, atol=1e-6)
    assert torch.allclose(mt_2, media_type_logits, atol=1e-6)
    assert torch.allclose(emb_2, embedding, atol=1e-6)

    # Export to opset-17 ONNX and verify strict 3-head contract via onnx.checker & ORT
    onnx_path = tmp_path / "multihead_detector_adaptive.onnx"
    export_kwargs = {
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
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        try:
            torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["input"]
    assert [o.name for o in sess.get_outputs()] == ["ai_logit", "media_type_logits", "embedding"]

    ort_ai, ort_mt, ort_emb = sess.run(
        ["ai_logit", "media_type_logits", "embedding"],
        {"input": x.numpy()},
    )
    assert ort_ai.shape == (3, 1)
    assert ort_mt.shape == (3, 5)
    assert ort_emb.shape == (3, 64)
    np.testing.assert_allclose(np.linalg.norm(ort_emb, axis=-1), np.ones(3), atol=1e-4)
    np.testing.assert_allclose(ort_ai, ai_logit.numpy(), atol=1e-4)
    np.testing.assert_allclose(ort_mt, media_type_logits.numpy(), atol=1e-4)
    np.testing.assert_allclose(ort_emb, embedding.numpy(), atol=1e-4)


# ---------------------------------------------------------------------------
# 4. consolidate_v2.py --dry-run-plan & Cloud Run Job YAML Check
# ---------------------------------------------------------------------------

def test_consolidate_v2_dry_run_plan_cli() -> None:
    assert CONSOLIDATE_SCRIPT.exists(), f"Missing script: {CONSOLIDATE_SCRIPT}"
    res = subprocess.run(
        [
            sys.executable,
            str(CONSOLIDATE_SCRIPT),
            "--dry-run-plan",
            "--dry-run-new-samples=600",
            "--dry-run-slice-gap=0.05",
            "--dry-run-revoked-count=1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"consolidate_v2.py failed: {res.stderr}"
    payload = json.loads(res.stdout)
    assert payload["dry_run_plan"] is True
    assert payload["next_version"] == "2.1.0"
    assert payload["gdpr_clean_rebuild"] is True
    decision = payload["architecture_decision"]
    assert decision["action"] == "expand_head_and_lora"
    assert decision["head_hidden_dim"] == 768
    assert decision["extra_residual_blocks"] == 1
    assert decision["lora_rank"] == 16


def test_cloudrun_consolidate_yaml_spec() -> None:
    assert CLOUDRUN_YAML.exists(), f"Missing Cloud Run YAML: {CLOUDRUN_YAML}"
    text = CLOUDRUN_YAML.read_text(encoding="utf-8")
    for required in (
        "name: imacheck-consolidate-gpu",
        "europe-west4",
        "run.googleapis.com/launch-stage: BETA",
        "run.googleapis.com/accelerator: nvidia-l4",
        "timeoutSeconds: 7200",
        'cpu: "8"',
        "memory: 32Gi",
        'nvidia.com/gpu: "1"',
        "consolidate_v2.py",
    ):
        assert required in text, f"Expected '{required}' in {CLOUDRUN_YAML.name}"
