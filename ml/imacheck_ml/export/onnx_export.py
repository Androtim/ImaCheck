"""ONNX opset-17 export, dynamic INT8 quantization, SHA-256 verification, and OTA model manifest generation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from imacheck_ml.config import MEDIA_TYPES, ModelTierName, get_tier_spec

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import onnx  # type: ignore[import-not-found]

    ONNX_AVAILABLE = True
except ImportError:
    onnx = None
    ONNX_AVAILABLE = False

try:
    import onnxruntime as ort  # type: ignore[import-not-found]
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]

    ORT_AVAILABLE = True
except ImportError:
    ort = None
    QuantType = None
    quantize_dynamic = None
    ORT_AVAILABLE = False


ONNX_INPUT_NAMES: tuple[str, ...] = ("image",)
ONNX_OUTPUT_NAMES: tuple[str, ...] = (
    "ai_prob",
    "ai_logit",
    "media_type_probs",
    "embedding",
)


def compute_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_file_size_bytes(file_path: str | Path) -> int:
    return Path(file_path).stat().st_size


def get_file_size_mb(file_path: str | Path) -> float:
    return round(get_file_size_bytes(file_path) / (1024.0 * 1024.0), 4)


def verify_artifact_checksum(artifact_path: str | Path, expected_sha256: str) -> bool:
    """Verify that an on-disk ONNX/model artifact matches its expected SHA-256 digest."""
    actual = compute_sha256(artifact_path)
    return actual.lower() == expected_sha256.strip().lower()


@dataclass
class ModelArtifactEntry:
    """OTA artifact metadata for a single exported model tier (`lite` or `standard`)."""

    tier: ModelTierName
    version: str
    filename: str
    download_url: str
    sha256: str
    size_bytes: int
    size_mb: float
    input_size: int
    embedding_dim: int
    quantization: str = "int8_dynamic"
    opset_version: int = 17
    input_names: list[str] = field(default_factory=lambda: list(ONNX_INPUT_NAMES))
    output_names: list[str] = field(default_factory=lambda: list(ONNX_OUTPUT_NAMES))
    media_types: list[str] = field(default_factory=lambda: list(MEDIA_TYPES))
    backbone_name: str = ""
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelArtifactEntry":
        return cls(**data)


@dataclass
class OTAModelManifest:
    """Top-level `model_manifest.json` consumed by ImaCheck mobile/extension clients for OTA updates."""

    manifest_version: int = 1
    release_version: str = "0.1.0"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    min_app_version: str = "0.1.0"
    default_tier: ModelTierName = "lite"
    models: dict[str, ModelArtifactEntry] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "release_version": self.release_version,
            "created_at": self.created_at,
            "min_app_version": self.min_app_version,
            "default_tier": self.default_tier,
            "models": {tier: entry.to_dict() for tier, entry in self.models.items()},
            "notes": self.notes,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OTAModelManifest":
        raw_models = data.get("models", {})
        models = {
            tier: ModelArtifactEntry.from_dict(entry)
            for tier, entry in raw_models.items()
        }
        return cls(
            manifest_version=int(data.get("manifest_version", 1)),
            release_version=str(data.get("release_version", "0.1.0")),
            created_at=str(data.get("created_at", "")),
            min_app_version=str(data.get("min_app_version", "0.1.0")),
            default_tier=data.get("default_tier", "lite"),
            models=models,
            notes=str(data.get("notes", "")),
        )


def build_artifact_entry(
    artifact_path: str | Path,
    tier: ModelTierName,
    version: str,
    base_download_url: str,
    quantization: str = "int8_dynamic",
    opset_version: int = 17,
    metrics: dict[str, float] | None = None,
) -> ModelArtifactEntry:
    """Create a `ModelArtifactEntry` with verified SHA-256 and file size for an exported file."""
    path = Path(artifact_path)
    spec = get_tier_spec(tier)
    sha256 = compute_sha256(path)
    size_bytes = get_file_size_bytes(path)
    size_mb = round(size_bytes / (1024.0 * 1024.0), 4)
    url = f"{base_download_url.rstrip('/')}/{path.name}"
    return ModelArtifactEntry(
        tier=tier,
        version=version,
        filename=path.name,
        download_url=url,
        sha256=sha256,
        size_bytes=size_bytes,
        size_mb=size_mb,
        input_size=spec.input_size,
        embedding_dim=spec.embedding_dim,
        quantization=quantization,
        opset_version=opset_version,
        backbone_name=spec.backbone_name,
        metrics=dict(metrics) if metrics else {},
    )


def write_model_manifest(
    entries: Sequence[ModelArtifactEntry],
    output_path: str | Path,
    release_version: str,
    min_app_version: str = "0.1.0",
    default_tier: ModelTierName = "lite",
    notes: str = "",
) -> Path:
    """Emit `model_manifest.json` containing OTA entries (typically `lite` and `standard`)."""
    manifest = OTAModelManifest(
        release_version=release_version,
        min_app_version=min_app_version,
        default_tier=default_tier,
        models={entry.tier: entry for entry in entries},
        notes=notes,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.to_json(), encoding="utf-8")
    return out


def load_model_manifest(manifest_path: str | Path) -> OTAModelManifest:
    """Read and parse `model_manifest.json`."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return OTAModelManifest.from_dict(raw)


def export_multihead_to_onnx(
    model: Any,
    output_path: str | Path,
    input_size: int = 224,
    opset: int = 17,
) -> Path:
    """Export an `ImaCheckMultiHeadNet` to ONNX with dynamic batch axis and opset 17."""
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required to export models to ONNX. Install with `pip install torch onnx`."
        )

    from imacheck_ml.models.multihead import ImaCheckMultiHeadNet, OnnxExportWrapper

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    model.eval()
    wrapper = OnnxExportWrapper(model) if isinstance(model, ImaCheckMultiHeadNet) else model
    wrapper.eval()

    device = next(wrapper.parameters()).device
    dummy_input = torch.randn(1, 3, input_size, input_size, device=device, dtype=torch.float32)

    dynamic_axes = {
        "image": {0: "batch_size"},
        "ai_prob": {0: "batch_size"},
        "ai_logit": {0: "batch_size"},
        "media_type_probs": {0: "batch_size"},
        "embedding": {0: "batch_size"},
    }

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(out),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=list(ONNX_INPUT_NAMES),
            output_names=list(ONNX_OUTPUT_NAMES),
            dynamic_axes=dynamic_axes,
        )

    if was_training:
        model.train()

    if ONNX_AVAILABLE:
        onnx_model = onnx.load(str(out))
        onnx.checker.check_model(onnx_model)

    return out


def quantize_onnx_int8(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
) -> Path:
    """Apply ONNX Runtime INT8 dynamic quantization to an exported FP32 ONNX graph."""
    if not ORT_AVAILABLE or quantize_dynamic is None or QuantType is None:
        raise ImportError(
            "onnxruntime is required for INT8 quantization. Install with `pip install onnxruntime`."
        )

    src = Path(fp32_onnx_path)
    dst = Path(int8_onnx_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QUInt8,
    )
    return dst


def validate_onnx_runtime(
    onnx_path: str | Path,
    input_size: int,
    batch_size: int = 2,
) -> dict[str, tuple[int, ...]]:
    """Run a synthetic batch through ONNX Runtime and return output tensor shapes."""
    if not ORT_AVAILABLE or ort is None:
        raise ImportError(
            "onnxruntime is required to validate ONNX inference. Install with `pip install onnxruntime`."
        )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    dummy = np.random.randn(batch_size, 3, input_size, input_size).astype(np.float32)
    outputs = sess.run(list(ONNX_OUTPUT_NAMES), {"image": dummy})
    return {name: tuple(arr.shape) for name, arr in zip(ONNX_OUTPUT_NAMES, outputs)}


def export_and_package_tier(
    model: Any,
    tier: ModelTierName,
    output_dir: str | Path,
    version: str,
    base_download_url: str,
    opset: int = 17,
    quantize_int8: bool = True,
    metrics: dict[str, float] | None = None,
) -> ModelArtifactEntry:
    """End-to-end export: PyTorch -> FP32 ONNX (opset 17) -> INT8 ONNX -> SHA-256 entry."""
    spec = get_tier_spec(tier)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = out_dir / f"imacheck_{tier}_{version}_fp32.onnx"
    export_multihead_to_onnx(model, fp32_path, input_size=spec.input_size, opset=opset)

    if quantize_int8:
        final_path = out_dir / f"imacheck_{tier}_{version}_int8.onnx"
        quantize_onnx_int8(fp32_path, final_path)
        quant_label = "int8_dynamic"
    else:
        final_path = fp32_path
        quant_label = "fp32"

    if ORT_AVAILABLE:
        validate_onnx_runtime(final_path, input_size=spec.input_size, batch_size=1)

    return build_artifact_entry(
        artifact_path=final_path,
        tier=tier,
        version=version,
        base_download_url=base_download_url,
        quantization=quant_label,
        opset_version=opset,
        metrics=metrics,
    )
