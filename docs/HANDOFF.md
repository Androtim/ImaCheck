# Cross-Agent Handoff Guide

Use this document to resume work on **ImaCheck** from any local workstation or cloud agent session without needing prior chat transcripts.

---

## 1. Current Repository & Live Production State

- **Local Cloud Workspace**: `/home/antigravity/ImaCheck`
- **Git Branch**: `main` (`v2.0.0` Stable prepped; **`v2.1.0`** 150k distilled students promoted)
- **GitHub Remote**: `https://github.com/Androtim/ImaCheck.git` (attached & pushing cleanly on `main`)
- **Current Phase**: **`v2.1.0` 150k Student Distillation Complete & `v2.0.0` Stable Release Prep — Live on Cloud Run (`imacheck-00015-fmf`, `europe-west1`)** — `imacheck-distill-250k-gpu-khwwf` (`3h 09m`) passed `PromotionGate` (`Lite` `0.9564` Core / `0.9181` Pooled AUROC; `Standard` `0.9668` Core / `0.9287` Pooled AUROC), paired with Layer 0 `COSE_Sign1` + ASN.1 DER X.509 C2PA verification, 64-dim temporal consistency video forensics, Android 4-pt homography de-warp + `86.1 MB` R8 APKs, 12-page visual guide (`docs/ImaCheck-Technical-Guide-v2.0.pdf`), and Store Pack (`docs/STORE_LISTING.md`).
- **Architecture & Decisions**: Read [ARCHITECTURE.md](ARCHITECTURE.md), [DECISIONS.md](DECISIONS.md), [UI_DESIGN_SPEC.md](UI_DESIGN_SPEC.md), and [STORE_LISTING.md](STORE_LISTING.md) before making structural, UI, or store-release changes.
- **Guardrails**: Read [../AGENTS.md](../AGENTS.md) before touching any code or training scripts.

---

## 2. Verified Module & Artifact Status

| Module / Artifact | Status | Verified Command & Result |
|---|---|---|
| `imacheck-teacher-v2.0.0-int8.onnx` (Cloud Teacher `v2.0.0`) | **Live on Cloud Run `imacheck`** | `87.2M` `SwinV2-Base` + merged `textgraphics-lora`, `91.3 MB`, `256×256`, `143.2 ms` CPU; Core `99.10%` / `0.9994` AUROC, Reddit `96.20%` / `0.9917` AUROC, Pooled **`97.65%` / `0.9964`**, Real Spec **`97.90%`** |
| `imacheck-standard-v2.1.0.onnx` (Standard `v2.1.0`) | **Promoted (`v2.1.0/`, GCS `/models/*`)** | `28.2M` `ConvNeXt-Tiny` INT8 (`34.48 MB`, `150k` + `22` user pics ×8, `21.92 ms` CPU); Core **`88.70%` / `0.9668` AUROC**, Reddit **`78.60%` / `0.8773`**, Pooled **`83.65%` / `0.9287`**, Val `93.75% / 0.9803`, Real Spec **`95.50%`**, 5-Cls MT `96.40%` |
| `imacheck-lite-v2.1.0.onnx` (Lite `v2.1.0`) | **Promoted (`v2.1.0/`, SHA-256 verified)** | `3.39M` `MobileNetV3-Large` FP32 (`13.55 MB`, `150k` + `22` user pics ×8, `8.06 ms` CPU); Core **`86.80%` / `0.9564` AUROC**, Reddit **`76.70%` / `0.8686`**, Pooled **`81.75%` / `0.9181`**, Val `92.65% / 0.9773`, Real Spec **`93.70%`**, 5-Cls MT `96.10%` (`100.0%` UI), SHA-256 `2720bcfc69fc1c3b156313e3630d89ab3224f29f21bba97003a6cce4418769f8` |
| `shared/` (`@imacheck/core`) | Verified (**`21/21`**) | `bun run typecheck && bun run build && bun test` (COSE_Sign1 + ASN.1 DER X.509 C2PA verification, 64-d temporal video consistency, native multi-crop) |
| `ml/` (`imacheck_ml` + `vertex_train_v2.py` + `CapacityPlanner`) | Verified (**`38/38`**) | `.venv/bin/python -m pytest` (150k 2-phase distillation, `PromotionGate`, Stage 2/3 LoRA + `ResidualRefinementBlock`) |
| Root / `backend/` (`server.js` + `backend/`) | Live (`imacheck-00015-fmf`, **`13/13`**) | `node --check server.js && npm test` (GCS `history.json`/`latest.json` hot-reload, `/models/*` proxy, `/tmp/imacheck-teacher.onnx`, `device_tokens/{hash}`, `/api/releases/latest`) |
| `web/` (Minimal Utility PWA + `/apps` + Admin Consolidation) | Live (`imacheck-pwa-v4`, 0 console errors) | Apple/Squoosh minimal `/`, `/apps` download portal, `?app_connect=android` handoff, Admin consolidation UI; `bun run typecheck && bun run build` clean |
| `extension/` (Chrome + Firefox MV3) | Verified & 1-Click Contribute | `bun run typecheck && bun run build:all` -> `dist/chrome/` + `dist/firefox/` (CWS/AMO pack in `docs/STORE_LISTING.md`) |
| `android/` (`direct` + `playStore` flavors) | Adaptive UI & R8 Ready (**`40/40 × 2`**) | `./gradlew testDirectDebugUnitTest testPlayStoreDebugUnitTest assembleDirectRelease assemblePlayStoreRelease` (4-pt quad homography `Matrix.setPolyToPoly`, `86.1 MB` R8 APKs, landscape `NavigationRail` + circular shutter rail, `aapt2` zero-Accessibility check) |
| `docs/ImaCheck-Technical-Guide-v2.0.pdf` & `docs/STORE_LISTING.md` | Ready (**12 pages**) | Re-rendered 12-page visual engineering guide PDF (`v2.1.0` benchmarks) + Chrome Web Store, Firefox AMO & Google Play submission pack |

---

## 3. Exact Firebase & Google Cloud Live State

| Resource | Configured Value | Live Status |
|---|---|---|
| **GCP Project** | `gen-lang-client-0686305779` | Active (`BYOP`, billing enabled) |
| **Canonical Region** | `europe-west1` (Belgium, EU) | Required for EU/France GDPR & CNIL alignment |
| **Cloud Run Service** | `imacheck` in `europe-west1` (live revision **`imacheck-00015-fmf`**) | **LIVE (`Ready: True`, zero console errors)** at `https://imacheck-855271205467.europe-west1.run.app` (`imacheck-pwa-v4`, Cloud Teacher `imacheck-teacher-v2.0.0-int8.onnx` live, GCS `history.json`/`latest.json` hot-reload, `/models/*` proxy, `/api/releases/latest`, `firestoreConnected: true`) and `https://imacheck-rgdtcq5x3q-ew.a.run.app` |
| **Cloud Run GPU Jobs & GCS Caches** | `imacheck-distill-250k-gpu-khwwf` (`3h 09m`), `imacheck-v2-gpu-trainer-jwmvd`, `imacheck-consolidate-gpu` (`europe-west4`) | **`v2.1.0` Distillation COMPLETED & PASSED `PromotionGate`**; permanent GCS caches at `gs://imacheck-models-gen-lang-client-0686305779/datasets/openfake_150k_v2.tar` (`3.01 GB`), `teacher_targets_150k_v2.npz` (`76.7 MB`), and `v2.1.0/` |
| **Firebase Web App** | `ImaCheck` (`appId: 1:855271205467:web:ea4757e7231cc5cfe76d7e`) | Active (`firebase-applet-config.json` & `web/src/firebase-applet-config.json`) |
| **Firestore Database** | `imacheck-db` (Firestore Enterprise) in `europe-west1` | Provisioned & Connected (`device_tokens/{hash}`, contributor queue, analytics) |
| **Firebase Auth** | Google Sign-In + revocable `imk_` device tokens | Authorized domains / redirect URIs: `http://localhost`, `gen-lang-client-0686305779.firebaseapp.com`, `gen-lang-client-0686305779.web.app`, `https://imacheck-855271205467.europe-west1.run.app`, `https://imacheck-rgdtcq5x3q-ew.a.run.app`; Android Custom-Tab `?app_connect=android` -> `imacheck://connect?token=...` |
| **Firestore Security Rules** | `firestore.rules` | Independently audited **5/5 (0 findings)** and released live to `cloud.firestore/imacheck-db` (`projects/gen-lang-client-0686305779/rulesets/59959c11-4f58-4fdf-8f40-ba18986494b6`) |
| **Google Cloud Verify AI (SynthID)** | Server-side adapter (`VERIFY_AI_ENABLED=false`) | Allowlist-gated; degrades cleanly until project `gen-lang-client-0686305779` is allowlisted |

> **Security Rule**: Never commit `.env`, Firebase Admin JSON files, GCP service account keys, Play Store release keystores, or Hugging Face tokens. Public client metadata (`firebase-applet-config.json`, `firebase-blueprint.json`, `.firebaserc`, `firestore.rules`), `android/app/imacheck-debug.keystore` (non-Play `directDebug` CI updates only), and `public/models/imacheck-lite-v2.0.0.onnx` (`13.55 MB` `CC-BY-NC-4.0`) are safe and tracked intentionally.

---

## 4. Resuming From a Local Computer (`git clone`)

To clone and run every check on a fresh local workstation:

```bash
# 1. Clone (includes public/models/imacheck-lite-v1.0.0.onnx & manifest.json out of the box)
git clone https://github.com/Androtim/ImaCheck.git
cd ImaCheck

# 2. Build & test @imacheck/core first (required by root backend and web/)
cd shared && bun install --frozen-lockfile && bun run typecheck && bun run build && bun test && cd ..

# 3. Verify root backend (includes sharp + ONNX engine + video deep-check tests)
bun install --frozen-lockfile
node --check server.js && npm test

# 4. Verify Web PWA (includes self-hosted @fontsource fonts & real sample specimens)
cd web && bun install --frozen-lockfile && bun run typecheck && bun run build && cd ..

# 5. Verify Chrome + Firefox MV3 Browser Extensions
cd extension && bun install --frozen-lockfile && bun run typecheck && bun run build:all && cd ..

# 6. Verify ML pipeline + real ONNX artifact checks
python3 -m venv ml/.venv
ml/.venv/bin/python -m pip install -e "./ml[dev,export]"
cd ml && .venv/bin/python -m pytest && cd ..

# 7. Verify Android unit tests (both direct & playStore flavors) + Stable release APKs (JDK 17 + Android SDK 35)
cd android && ./gradlew testDirectDebugUnitTest testPlayStoreDebugUnitTest assembleDirectRelease assemblePlayStoreRelease --no-daemon && cd ..
```

### Environment Variables (`.env.example` -> `.env`)
Copy `.env.example` to `.env` for local backend runs (never commit `.env`):
- `PORT=8080`
- `GCP_PROJECT_ID=gen-lang-client-0686305779`
- `FIRESTORE_DATABASE_ID=imacheck-db`
- `CORS_ALLOWED_ORIGINS`
- `VERIFY_AI_ENABLED=false` (set `true` only after Verify AI allowlist approval)

---

## 5. Google Colab Scale-Up Training & Hugging Face Setup

1. **Google Colab (Google AI Ultra: 30 TB Drive + 2,000 compute units)**:
   - Open `ml/notebooks/01_train_teacher_openfake.ipynb`, `02_distill_and_export_onnx.ipynb`, and `03_continual_lora_update_and_unlearn.ipynb` in Google Colab (A100/H100 recommended) to scale beyond the v1.0.0 baseline (`AUROC 0.8033`) across full streamed `ComplexDataLab/OpenFake` (`streaming=True`).
   - Export updated `Lite` & `Standard` ONNX models + SHA-256 `manifest.json` to Google Drive (`/content/drive/MyDrive/ImaCheck`) and/or Hugging Face Hub.
2. **Hugging Face Hub (Optional)**:
   - Store `HF_TOKEN` only in Colab Secrets or local environment variables.
   - Weights trained on `ComplexDataLab/OpenFake` carry **`CC-BY-NC-4.0`** attribution.

---

## 6. Google Cloud Verify AI (SynthID) Allowlist Instructions

1. Submit the Vertex AI / Google Cloud Verify AI access request referencing GCP project **`gen-lang-client-0686305779`** and region **`europe-west1`**.
2. Once approved, enable the Verify AI API on `gen-lang-client-0686305779` and grant the Cloud Run runtime service account caller permissions.
3. Set `VERIFY_AI_ENABLED=true` and `VERIFY_AI_LOCATION=europe-west1` in Cloud Run configuration.

---

## 7. Prioritized Next Steps (Phases 2, 3 & 4)

### Phase 2 — Promote `v2.1.0` Lite Offline & Ship Stable Release
1. Sync `public/models/imacheck-lite-v2.1.0.onnx` (and `manifest.json`) if bundling `v2.1.0` directly into the repository/APK, and push the Stable tag via `.github/workflows/release.yml` (`assembleDirectRelease` + `assemblePlayStoreRelease` with `aapt2` zero-Accessibility verification, `86.1 MB` R8 APKs, plus Chrome & Firefox MV3 zips).
2. Verify the release `direct` APK on a physical Android device (4-pt homography CameraX cropper, portrait + landscape `NavigationRail` / full-screen circular shutter rail, `Standard` `v2.1.0` download via GCS `/models/*` proxy, Quick Settings tile, 1-tap Google Sign-In `imacheck://connect?token=...`, in-app Contribute, Mobile Admin consolidation controls, and in-app Stable/Beta updater).
3. Submit **Chrome Web Store**, **Firefox Add-ons (AMO)**, and **Google Play (`playStore` flavor)** listings using [STORE_LISTING.md](STORE_LISTING.md) and `extension/scripts/package-amo.mjs`.

### Phase 3 — Live Continuous Learning Consolidation & Verify AI Activation
1. Trigger and monitor `imacheck-consolidate-gpu` (`europe-west4`) via the Web/Android Admin consolidation UI to verify Stage 2/3 `CapacityPlanner` LoRA + `ResidualRefinementBlock` updates and GCS `history.json`/`latest.json` hot-reload on Cloud Run (`imacheck-00015-fmf`).
2. Activate `VERIFY_AI_ENABLED=true` once Google Cloud Verify AI allowlist approval is granted for `gen-lang-client-0686305779`.

### Phase 4 — Final Legal & Public Release Polish
1. Fill in the French *Mentions légales* fields from [COMPLIANCE_EU_GDPR.md](COMPLIANCE_EU_GDPR.md) before public marketing launch.
2. Configure dedicated Play App Signing / release keystore secrets in GitHub Actions before publishing the `playStore` bundle (`./gradlew bundlePlayStoreRelease`).
