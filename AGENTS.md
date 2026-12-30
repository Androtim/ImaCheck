# AGENTS.md — Repository Governance & Engineering Guardrails

This file defines mandatory engineering, privacy, legal, storage, and architectural rules for **ImaCheck** across all AI coding agents and human contributors.

---

## 1. Mission & Core Architecture Summary

ImaCheck is a privacy-first, cross-platform AI-generated image detector (**Android App**, **Chrome/Firefox Extension**, **Web App**, and **Cloud/Self-Hosted Deep Check Backend**).

Detection follows a strict **3-Layer Cascade**:
1. **Layer 0 (Local Metadata & Provenance)**: Instant on-device C2PA / JUMBF, EXIF, IPTC, XMP, and PNG chunk inspection.
2. **Layer 1 (Local On-Device Vision — Stage-1 Gatekeeper + Student)**: On-device ONNX Runtime models (`Lite` / `Standard` student distilled from the teacher) producing calibrated probabilities, multi-head outputs (`Real vs AI`, 5-class `Media Type`, `Generator Family`), and an uncertainty/margin score.
3. **Layer 2 (Optional Cloud Deep Check)**: Triggered only by explicit user action or opt-in escalation policy. Runs the **Teacher + Analytic Online Head (RLS + k-NN)** and optional **Google Cloud Verify AI (SynthID)** hook. **Images are processed ephemerally in memory and never stored unless the user explicitly chooses to contribute a labeled sample.**

---

## 2. Privacy, GDPR (EU/France), CNIL & EU AI Act Guardrails

- **Data Minimization & Zero Silent Uploads**:
  - Local-first by default. Never transmit images, pixel buffers, page URLs, or browsing history to any server without explicit user invocation or explicit opt-in Auto Deep Check mode.
  - Cloud Deep Check endpoints must process uploaded images **strictly in memory** (ephemeral RAM buffer) and discard pixel data immediately after inference.
  - Do **not** log raw IP addresses, raw images, or full referring URLs in application logs or analytics.
- **GDPR & CNIL (France / EU)**:
  - Hosted infrastructure defaults to **`europe-west1`** (Belgium, EU) with Firestore database `imacheck-db` in EU multi-region/regional configuration.
  - Separate **Strictly Necessary** security/rate-limit state from **Optional** telemetry/contributions.
  - Provide explicit, granular consent before any user contribution (image + label + perceptual hash) is saved for continuous learning.
  - Support **Right to Erasure (Art. 17 GDPR)**: users and contributors must be able to request deletion/unlearning of any contributed sample, triggering **exact mathematical unlearning** (RLS rank-1 subtraction + k-NN index removal + immutable checkpoint manifest exclusion for LoRA rebuilds).
- **EU AI Act Probabilistic Disclosures**:
  - Never present detection results as absolute proof or legal fact.
  - UI, API responses, and extensions must frame scores as **probabilistic indicators** (e.g., `"Estimated AI probability: 87% — uncertain/advisory"`), clearly separating cryptographic provenance (`C2PA verified`) from statistical ML estimates.
- **Store Compliance**:
  - **Google Play**: Android screen/in-app capture MUST use `MediaProjection` (with explicit foreground notification and user media-projection consent dialog) and optional `UsageStatsManager` ONLY where explicitly consented. **NEVER use `AccessibilityService` for scraping screen content or automating clicks.**
  - **Chrome Web Store & Mozilla AMO**: No obfuscated or minified-without-source code, no remote code execution (`eval`, dynamic remote JS), deterministic reproducible builds with `web/` and `extension/` source-to-dist build instructions documented.

---

## 3. Modular Monorepo Strict Boundaries (`git subtree split` Ready)

ImaCheck is structured as a modular monorepo with clean boundaries so any module can be extracted into its own standalone repository later via `git subtree split`:

| Directory | Responsibility | Allowed Dependencies |
|---|---|---|
| `shared/` | Canonical JSON schemas, TypeScript/Python contracts, label taxonomies, error codes, C2PA/metadata rules | Zero runtime framework dependencies |
| `ml/` | Dataset streaming, Colab training notebooks, distillation, ONNX export, evaluation, RLS/k-NN math | `shared/` schemas only (via relative path or synced contract) |
| `backend/` (or `server.js` + `routes/` at root) | Cloud Run / Express API, Deep Check inference, Auth/Roles, Firestore persistence, Verify AI hook, Rate limiting | `shared/`, built `web/dist/` |
| `web/` | React/Vite Web App, Inspector UI, Contributor Portal, Admin Analytics Dashboard | `shared/` |
| `extension/` | Manifest V3 Chrome & Firefox WebExtension (Shadow DOM badges, context menu, popup, custom server URL) | `shared/` |
| `android/` | Kotlin/Jetpack Compose Android app (ONNX Runtime Mobile, `MediaProjection` overlay, Share Target, custom server URL) | `shared/` taxonomy constants |

**Boundary Rules**:
- Never import internal files across `ml/`, `android/`, `extension/`, and `web/`. Exchange types and label mappings exclusively through `shared/`.
- Do not hardcode ImaCheck's production Cloud Run URL as non-overridable; every client (`web/`, `extension/`, `android/`) must allow configuring a **Custom Self-Hosted Server URL**.

---

## 4. Storage, Training & Licensing Rules

- **Limited Local Storage**:
  - Do **NOT** download the full `ComplexDataLab/OpenFake` dataset or multi-gigabyte checkpoints onto the local workstation or cloud dev VM.
  - Always stream `ComplexDataLab/OpenFake` via Hugging Face `datasets(..., streaming=True)` during evaluation/training.
  - Heavy training, teacher evaluation, and LoRA rebuilds run in **Google Colab** (configured for Google AI Ultra: 30 TB Drive + 2,000 Colab compute units), exporting compact quantized ONNX artifacts (`Lite` and `Standard`) and lightweight weight deltas.
- **Dataset Abstraction & Licensing**:
  - Source code in this repository is licensed under the **MIT License**.
  - Model weights trained or fine-tuned on `ComplexDataLab/OpenFake` are subject to **`CC-BY-NC-4.0`** (Creative Commons Attribution-NonCommercial 4.0 International) because OpenFake carries non-commercial terms.
  - Keep dataset loading behind a clean adapter/interface in `ml/` so `OpenFake` can be swapped for a commercially licensed dataset in the future without rewriting training or serving pipelines.
- **No Committed Secrets or Large Model Binaries**:
  - Never commit `.env` files, service-account JSON keys, API keys, HF tokens, or OAuth credentials.
  - Never commit large `*.onnx`, `*.pt`, or `*.safetensors` binaries (only tiny synthetic test fixtures under `tests/fixtures/` are permitted).

---

## 5. Cross-Agent Handoff Logging Requirement (`docs/`)

Every multi-phase milestone, architecture change, or session handoff MUST keep `docs/` up to date so any cloud or local agent can resume immediately without chat transcripts:
- `docs/ARCHITECTURE.md` — System design, data flows, APIs, and `git subtree split` instructions.
- `docs/DECISIONS.md` — Append-only Architecture Decision Records (ADRs).
- `docs/PROGRESS_LOG.md` — Chronological log of completed work, commands run, and test results.
- `docs/HANDOFF.md` — Exact current status, environment setup, external services, blockers, and prioritized next steps.
