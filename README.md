# ImaCheck

**Privacy-first, cross-platform AI-generated image detector** for **Web**, **Chrome & Firefox**, **Android**, and **Self-Hosted / Cloud Run Deep Check**.

ImaCheck combines instant on-device provenance inspection and compact ONNX vision models with an optional cloud deep-check cascade featuring continuous learning and exact mathematical unlearning.

---

## Key Capabilities

- **3-Layer Detection Cascade**:
  - **Layer 0 (Local Provenance)**: Instant C2PA / JUMBF manifest, EXIF, IPTC, XMP, and PNG metadata inspection.
  - **Layer 1 (On-Device Vision)**: Quantized ONNX Student models (`Lite` and `Standard`) + Stage-1 Gatekeeper running locally in WebAssembly/WebGPU, WebExtensions, and Android ONNX Runtime Mobile.
  - **Layer 2 (Optional Cloud Deep Check)**: High-accuracy Teacher + **Analytic Online Head (RLS + k-NN)** + optional **Google Cloud Verify AI (SynthID)** watermark verification. Images are processed in memory and discarded unless explicitly contributed.
- **Multi-Head Vision Outputs**:
  - **Real vs AI** calibrated probability & uncertainty margin
  - **5-Class Media Type**: `Photo`, `Digital Art / Illustration`, `Anime / Manga`, `3D Render / CGI`, `Document / Screenshot / Text`
  - **Generator Family**: `Diffusion / Latent`, `GAN`, `Autoregressive / Multimodal`, `Unknown / Other`
  - **Zero-Shot Topic Analytics**: Aggregated non-PII category trends for admin quality monitoring
- **Continuous Learning & Exact Unlearning**:
  - 2-tier **Trusted Contributor** moderation workflow with rate limiting.
  - Instant online adaptation via **Recursive Least Squares (RLS)** + **k-NN** similarity memory.
  - **Exact Mathematical Unlearning** (GDPR Art. 17): RLS rank-1 subtraction + k-NN removal + immutable checkpoint manifest exclusion for periodic Colab LoRA rebuilds.
- **Privacy & Self-Hosting**:
  - Local-first default; configurable **Auto Deep Check** (`Off`, `Uncertain Only`, `Always` with quota & offline fallback).
  - Configure a **Custom Self-Hosted Server URL** in the Web App, Browser Extension, and Android App.

---

## Architecture Overview

```mermaid
flowchart LR
    User["User / Browser / Android App"] --> L0["Layer 0: Local Metadata<br/>C2PA / EXIF / IPTC / PNG"]
    L0 --> L1["Layer 1: On-Device ONNX<br/>Stage-1 Gatekeeper + Lite/Std Student"]
    L1 -->|"High confidence or Local-only"| Result["Probabilistic Result + UI"]
    L1 -->|"Manual Deep Check or Opt-in Escalation"| L2["Layer 2: Cloud / Self-Hosted API"]
    L2 --> Teacher["Teacher Backbone + Analytic Head<br/>(RLS + k-NN)"]
    L2 --> SynthID["Optional SynthID Hook<br/>(Google Cloud Verify AI)"]
    Teacher --> Result
    SynthID --> Result
    User -.->|"Explicit Consent Only"| Contrib["2-Tier Contributor Queue"]
    Contrib -->|"Approved"| Update["RLS/k-NN Update + Colab LoRA"]
    Contrib -.->|"GDPR Unlearn Request"| Unlearn["RLS Rank-1 Subtract + k-NN Purge"]
```

For full technical details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

---

## Quickstart

### 1. Local Development (Backend + Web App)

```bash
# Install root/backend and web dependencies
npm install
npm --prefix web install

# Run shared contract tests and web build
npm test
npm --prefix web run build

# Start the local backend + web server
npm start
```

Configure optional environment variables via `.env` (never commit `.env`). See [docs/HANDOFF.md](docs/HANDOFF.md) and [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) for all environment variables.

### 2. ML & Google Colab Training

Local machines should **not** download the full `ComplexDataLab/OpenFake` dataset. Use streaming in Python (`datasets(..., streaming=True)`) and run training/distillation in **Google Colab**:

```bash
# Create local ML virtual environment for unit tests & lightweight checks
python3 -m venv .venv
source .venv/bin/activate
pip install -r ml/requirements.txt
pytest ml/tests
```

Open the training notebooks in `ml/notebooks/` inside Google Colab (A100 / L4 recommended with Google Drive mounted for checkpoints and ONNX exports).

### 3. Browser Extension (Chrome & Firefox)

```bash
# Build Chrome and Firefox MV3 bundles
npm --prefix extension install
npm --prefix extension run build
```

- **Chrome / Chromium**: Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/dist/chrome` (or `extension/dist` depending on build layout).
- **Firefox**: Open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on**, and select `extension/dist/firefox/manifest.json`.

### 4. Android Studio Setup

1. Open `android/` in **Android Studio** (JDK 17, Android SDK 34+).
2. Sync Gradle and run on a device or emulator (API 26+).
3. On-device scanning uses **ONNX Runtime Mobile**; optional screen/app inspection uses `MediaProjection` with explicit user consent and foreground notification (never `AccessibilityService`).

### 5. Self-Hosting

You can run your own ImaCheck Deep Check backend via Docker or Google Cloud Run and point the Web App, Extension, and Android App to your custom server URL. See [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md).

---

## Documentation & Governance

- [AGENTS.md](AGENTS.md) — Engineering, privacy, storage, and modular boundary rules
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Detailed system design & `git subtree split` guide
- [docs/DECISIONS.md](docs/DECISIONS.md) — Architecture Decision Records (ADRs 001–010)
- [docs/COMPLIANCE_EU_GDPR.md](docs/COMPLIANCE_EU_GDPR.md) — GDPR, CNIL, EU AI Act, Play Store & Web Store compliance
- [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) — Docker, Hugging Face weights, and custom endpoint setup
- [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md) & [docs/HANDOFF.md](docs/HANDOFF.md) — Cross-agent continuity logs

---

## Licensing

- **Source Code**: Licensed under the [MIT License](LICENSE).
- **OpenFake-Trained Model Weights**: Models fine-tuned or distilled using [`ComplexDataLab/OpenFake`](https://huggingface.co/datasets/ComplexDataLab/OpenFake) are subject to **`CC-BY-NC-4.0`** (Non-Commercial Attribution). See [LICENSE](LICENSE) for full details.
