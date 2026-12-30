# ImaCheck ML Pipeline (`imacheck_ml`)

Modular training, continual learning, exact mathematical unlearning, domain augmentation, ONNX INT8 export, and Google Colab notebook suite for **ImaCheck**.

## Architecture Highlights
- **Swappable Dataset Abstraction (`imacheck_ml.data.openfake_stream`)**: Streams `ComplexDataLab/OpenFake` (`core`, `reddit`, `supplement`) with zero full-dataset disk downloads via Hugging Face `datasets` streaming, balanced real/fake queues, generator-family mapping, and optional Google Drive shard caching. Built behind `DatasetSource` so CC-BY-NC-4.0 datasets can be swapped for commercial-clean corpora cleanly.
- **Realistic Domain Augmentations (`imacheck_ml.data.augmentations`)**: Pure NumPy/Pillow multi-pass social media JPEG/WebP compression, synthetic meme/text-overlay and mobile UI screenshot framing (mitigating born-digital false positives), and a physical camera-of-screen simulator (sinusoidal chromatic moiré, RGB subpixel pitch attenuation, specular screen glare, perspective warp, defocus blur, white-balance shift).
- **Multi-Head Architecture & Distillation (`imacheck_ml.models.multihead`)**: Wraps `timm` backbones (`lite` MobileNetV4-S, `standard` ConvNeXt-Tiny, `teacher` ConvNeXt-Base / SwinV2-Base) with calibrated binary AI detection, 5-class Media-Type head (`photo`, `screenshot_ui`, `meme_text`, `art_3d_game`, `photo_of_screen`), optional generator-family head, L2-normalized embedding output, and `DistillationLoss`.
- **Stage-1 UI Gatekeeper (`imacheck_ml.models.gatekeeper`)**: Fast homescreen/UI skip detector and photographic viewport bounding-box extractor.
- **Exact Unlearning Analytic Head (`imacheck_ml.continual.analytic_head`)**: Exact Recursive Least Squares (RLS) ridge regression with rank-1 downdates (`A -= x x^T`, `b -= y x`) paired with Cosine k-NN prototype memory.
- **Zero-Bloat LoRA + Replay + Regression Gate (`imacheck_ml.continual.lora_replay`)**: LoRA weight merging (`W_new = W + (alpha/r) * B @ A`), `CheckpointManifest` for provable GDPR/retroactive-denial clean rebuilds, 5-slice `RegressionGate`, and `CapacityPlateauMonitor`.
- **ONNX INT8 Export & OTA Manifest (`imacheck_ml.export.onnx_export`)**: Exports multi-head models at opset 17, applies dynamic INT8 quantization, verifies SHA-256 checksums, and emits `model_manifest.json`.

## Running Tests
```bash
pytest
```
