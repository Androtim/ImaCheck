# Architecture Decision Records (ADRs)

Append-only log of key architectural, privacy, ML, and platform decisions made for **ImaCheck**.

---

## ADR-001: 3-Layer Detection Cascade (Local-First + Optional Ephemeral Cloud)
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Users need fast, private AI-image detection across web, browser extensions, and mobile without silently uploading every image they view.
- **Decision**: Implement a 3-layer cascade: Layer 0 (local C2PA/EXIF/IPTC/PNG metadata), Layer 1 (on-device ONNX Stage-1 Gatekeeper + Student model), and Layer 2 (optional Cloud Deep Check in ephemeral RAM with zero image persistence).
- **Options Considered**:
  1. Cloud-only API (rejected: violates privacy-first principle, high latency/cost, fails offline).
  2. On-device only (rejected: cannot run large teacher ensembles, SynthID, or rapid online adaptation).
- **Rationale**: Balances instant privacy-preserving local inference with optional high-accuracy cloud verification.

---

## ADR-002: Dataset Choice (`ComplexDataLab/OpenFake`) with Streaming & License Abstraction
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Modern AI image generators evolve rapidly, requiring diverse up-to-date training data while staying within strict local disk constraints and clear licensing terms.
- **Decision**: Use `ComplexDataLab/OpenFake` streamed via Hugging Face `datasets(..., streaming=True)` inside Google Colab (Google AI Ultra: 30 TB Drive, 2,000 compute units). Keep source code under **MIT** and mark OpenFake-trained weights as **CC-BY-NC-4.0**, wrapped behind a dataset adapter interface in `ml/` for future commercial dataset swaps.
- **Options Considered**:
  1. Download full datasets onto local/cloud dev VM (rejected: disk exhaustion).
  2. Hardcode OpenFake schema directly inside training loops (rejected: locks out future commercial licensing).
- **Rationale**: Enables immediate high-quality training without local storage bottlenecks while preserving a clean path to commercial licensing later.

---

## ADR-003: Multi-Head Vision Taxonomy & Probabilistic EU AI Act Disclosures
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Binary "Real vs AI" scores alone are ambiguous across illustrations, anime, 3D renders, and screenshots, and binary assertions risk misleading users under EU AI Act transparency norms.
- **Decision**: Train and serve multi-head outputs (`ai_probability`, 5-class `media_type`, `generator_family`, plus aggregate-only zero-shot `topic_analytics`) and mandate probabilistic advisory wording in all UIs and API responses.
- **Options Considered**:
  1. Single binary sigmoid output (rejected: poor calibration across non-photographic media and limited diagnostic value).
- **Rationale**: Improves calibration per media domain, aids forensic context, and aligns with EU AI Act probabilistic disclosure principles.

---

## ADR-004: Analytic Online Head (RLS + k-NN) & Exact Mathematical Unlearning
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Continuous learning from user contributions introduces GDPR Art. 17 ("Right to Erasure") risks if samples are baked irreversibly into neural network weights via online SGD.
- **Decision**: Use an **Analytic Online Head** combining **Recursive Least Squares (RLS)** and **k-NN** similarity memory for instant updates, paired with exact RLS rank-1 subtraction (`A -= x x^T`, `B -= x y^T`) + k-NN removal + immutable checkpoint manifest exclusion for periodic Colab LoRA rebuilds.
- **Options Considered**:
  1. Online SGD fine-tuning in production (rejected: catastrophic forgetting and inability to guarantee exact sample unlearning).
  2. Full Colab retraining on every single contribution (rejected: hours of latency and high compute cost).
- **Rationale**: Delivers seconds-fast continuous adaptation and mathematically provable unlearning on demand.

---

## ADR-005: 2-Tier Trusted Contributor Moderation & Privacy-Preserving Admin Analytics
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Unmoderated crowd-sourced labels are vulnerable to label poisoning and spam.
- **Decision**: Implement a 2-tier Trusted Contributor workflow (Tier 0 standard submissions -> moderation queue; Tier 1 trusted contributors; Tier 2 reviewers/admins) protected by rate limiting and Firestore (`imacheck-db`) aggregate-only analytics (no PII, no raw IPs, no full URLs).
- **Options Considered**:
  1. Auto-ingest all user reports immediately into RLS (rejected: trivial adversarial poisoning).
- **Rationale**: Protects model integrity while enabling community-driven adaptation against newly released generators.

---

## ADR-006: Android Capture via `MediaProjection` + `UsageStatsManager` (No `AccessibilityService`)
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Android users want to check images shown inside other apps (social feeds, messaging apps) via a quick overlay or Share Target.
- **Decision**: Support Android Share Target plus an explicit user-triggered `MediaProjection` capture flow (with foreground service notification) and optional consented `UsageStatsManager` context. Explicitly **ban `AccessibilityService`** for UI scraping.
- **Options Considered**:
  1. `AccessibilityService` screen scraping (rejected: severe Google Play policy rejection risk and excessive privacy exposure).
- **Rationale**: Complies strictly with Google Play policies and ensures the user explicitly initiates and sees every screen capture.

---

## ADR-007: Reproducible MV3 WebExtension for Both Chrome and Firefox
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Chrome Web Store and Mozilla Add-ons (AMO) require strict MV3 compliance, no remote code execution, and verifiable source-to-bundle builds (especially AMO).
- **Decision**: Build a unified Manifest V3 TypeScript codebase in `extension/` targeting both Chrome and Firefox with Shadow DOM isolated UI badges, local ONNX/metadata scanning, and documented deterministic build steps (`npm --prefix extension run build`).
- **Options Considered**:
  1. Separate unbundled JS codebases or remote-hosted scripts (rejected: violates CWS/AMO policies and doubles maintenance).
- **Rationale**: Single maintainable codebase passing both store review requirements.

---

## ADR-008: Google Cloud Region (`europe-west1`), Firestore (`imacheck-db`), & Verify AI SynthID Hook
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: ImaCheck targets EU/France GDPR & CNIL compliance and uses GCP project `gen-lang-client-0686305779`.
- **Decision**: Host Cloud Run and Cloud Firestore (`imacheck-db`) in EU (`europe-west1`), and integrate an optional server-side Google Cloud Verify AI (SynthID) adapter gated behind allowlist availability.
- **Options Considered**:
  1. US-central hosting (rejected: unnecessary EU-to-US data transfer compliance friction).
- **Rationale**: Keeps EU user requests and contribution metadata within EU residency while remaining portable via Docker for self-hosters.

---

## ADR-009: Smart Local Model Update UX & Escalation Policy Modes
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Frequent model updates can drain mobile batteries/cellular plans if pushed aggressively, while users also want flexibility between strict offline privacy and automatic cloud verification.
- **Decision**: Prompt for local ONNX updates only when `>= 5` versions behind or `>= 12–24h` elapsed, provide a Wi-Fi-only toggle + manual check button, and offer `Local-First`, `Auto Deep Check (Uncertain)`, and `Auto Deep Check (Always with quota + offline fallback)` modes plus a **Custom Self-Hosted Server URL** setting.
- **Options Considered**:
  1. Silent background model downloads on every launch (rejected: excessive bandwidth consumption and surprise battery drain).
- **Rationale**: Respects user bandwidth, battery, and endpoint sovereignty.

---

## ADR-010: Modular Monorepo Ready for `git subtree split`
- **Date**: 2026-12-30
- **Status**: Accepted
- **Context**: Early velocity benefits from a single repository (`shared/`, `ml/`, `web/`, `extension/`, `android/`, backend), while future growth may require independent repos and release cadences.
- **Decision**: Enforce strict directory isolation, shared contracts exclusively in `shared/`, per-module dependency files, and module-scoped CI jobs so `git subtree split` can extract any module cleanly later.
- **Options Considered**:
  1. Six separate repositories from Day 1 (rejected: high schema drift and orchestration overhead during Phase 1).
- **Rationale**: Gives monorepo iteration speed today with zero-pain multi-repo extraction tomorrow.

---

## ADR-011: Cloud Run Jobs NVIDIA L4 GPU (`launch-stage: BETA`) for v2.0.0 Training
- **Date**: 2026-12-31
- **Status**: Accepted
- **Context**: Training the `87.2M` `SwinV2-Base` Cloud Teacher + distilled `ConvNeXt-Tiny` (`Standard`) and `MobileNetV3-Large` (`Lite`) v2.0.0 models on 50k–80k OpenFake images requires NVIDIA L4 GPU acceleration, while the GCP project hit `GPUS_ALL_REGIONS = 0` on GCE and Vertex AI GPU quota caps.
- **Decision**: Run `ml/scripts/vertex_train_v2.py` inside a **Cloud Run Job** with an NVIDIA L4 GPU (`run.googleapis.com/launch-stage: BETA`, `europe-west1`) reading/writing model artifacts to `gs://imacheck-models-gen-lang-client-0686305779`.
- **Options Considered**:
  1. GCE GPU VM or Vertex AI Custom Job (rejected: blocked by `GPUS_ALL_REGIONS = 0` and Vertex GPU quota limits).
  2. CPU-only container training (rejected: days-long runtime for SwinV2-Base + ConvNeXt-Tiny).
- **Rationale**: Cloud Run L4 Jobs run serverless within available quota and stream artifacts straight to GCS for Cloud Run serving.

---

## ADR-012: Block `torch_xla`, Enforce `spawn` + 5s CUDA/GCS Preflight + GCS Tarball Cache
- **Date**: 2026-12-31
- **Status**: Accepted
- **Context**: Initial PyTorch container runs risked silent TPU/XLA import hangs, `fork` deadlocks with CUDA, slow per-image HTTP streaming, and long waits before discovering missing GPU/GCS permissions.
- **Decision**: Explicitly block `torch_xla` imports, enforce `spawn` DataLoader workers with 6-thread PIL decoding, execute a **5-second fail-fast CUDA + GCS write preflight** before data loading, and cache the curated OpenFake dataset tarball at `gs://imacheck-models-gen-lang-client-0686305779/datasets/openfake_50k_v2.tar`.
- **Options Considered**:
  1. Stream every epoch directly over Hugging Face HTTP (rejected: network stalls and epoch-to-epoch variance).
- **Rationale**: Guarantees rapid failure if L4/GCS is misconfigured and maximizes GPU utilization during training.

---

## ADR-013: Deterministic `android/app/imacheck-debug.keystore` for In-Place GitHub Updates
- **Date**: 2026-12-31
- **Status**: Accepted
- **Context**: Ephemeral CI debug keystores generate a fresh signing certificate on every GitHub Actions run, causing Android to reject updates from the in-app GitHub Releases self-updater with `INSTALL_FAILED_UPDATE_INCOMPATIBLE`.
- **Decision**: Commit a deterministic non-Play-Store debug keystore (`android/app/imacheck-debug.keystore`, exempted via `android/app/.gitignore`) used exclusively by `directDebug` CI builds (`v1.0.0-beta.6+`).
- **Options Considered**:
  1. Instruct users to uninstall before every update (rejected: wipes local settings/tokens and breaks one-tap self-update).
- **Rationale**: Enables seamless in-place APK upgrades across CI releases while keeping Play Store release signing keys completely separate and private.

---

## ADR-014: `direct` vs `playStore` Android Product Flavors
- **Date**: 2026-12-31
- **Status**: Accepted
- **Context**: Direct GitHub APK users want zero-popup silent one-tap screen inspection from the Quick Settings tile/overlay, whereas Google Play strictly restricts `AccessibilityService` usage.
- **Decision**: Split Android into two Gradle product flavors: `direct` (includes `ImaCheckAccessibilityService` with `canTakeScreenshot=true, canRetrieveWindowContent=false`, Quick Settings 450 ms shade-dismiss scan, and `TYPE_ACCESSIBILITY_OVERLAY`) and `playStore` (zero `AccessibilityService`; uses `MediaProjection` + Share Target + CameraX).
- **Options Considered**:
  1. Single APK forcing `MediaProjection` consent dialogs on every capture for GitHub users (rejected: degraded UX for sideloaded users).
  2. Shipping `AccessibilityService` in Play Store builds (rejected: violates ADR-006 and Play Store policy).
- **Rationale**: Gives each distribution channel the optimal, policy-compliant UX from a single shared Kotlin codebase.

---

## ADR-015: Custom-Tab Google Sign-In + Revocable `imk_` Device Token Handoff
- **Date**: 2026-12-31
- **Status**: Accepted
- **Context**: Native Android Google Sign-In SDKs bind tightly to SHA-1 signing certificates, breaking across forked/local/CI builds, and browser extensions cannot run Firebase popup flows cleanly in all contexts.
- **Decision**: Authenticate via Chrome Custom Tab (`${origin}/settings?app_connect=android`) -> `imacheck://connect?token=...`, issuing revocable `imk_...` personal device tokens stored strictly as SHA-256 hashes in Firestore `device_tokens/{hash}`.
- **Options Considered**:
  1. Native Credential Manager / Google Sign-In per APK SHA-1 (rejected: breaks when keystore changes or self-hosted URLs are used).
- **Rationale**: Works identically across custom self-hosted servers, Android `direct`/`playStore`, and Chrome/Firefox 1-click Contribute, with instant server-side revocation.

