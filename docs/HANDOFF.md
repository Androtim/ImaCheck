# Cross-Agent Handoff Guide

Use this document to resume work on **ImaCheck** from any local workstation or cloud agent session without needing prior chat transcripts.

---

## 1. Current Repository & Live Production State

- **Local Cloud Workspace**: `/home/antigravity/ImaCheck`
- **Git Branch**: `main` (latest shipped beta: **`v2.0.0-beta.7`**; ready for **`v2.0.0` Stable** tag)
- **GitHub Remote**: `https://github.com/Androtim/ImaCheck.git` (attached & pushing cleanly on `main`)
- **Current Phase**: **`v2.0.0` Stable Launch Prep — Live on Cloud Run (`imacheck-00015-fmf`, `europe-west1`)** — Shipped `v2.0.0-beta.6` (adaptive landscape/portrait Android UI), `v2.0.0-beta.7` (Stage 2/3 L4 consolidation job `imacheck-consolidate-gpu` in `europe-west4`, `CapacityPlanner` auto-scaling, GCS `history.json`/`latest.json` hot-reload, Web & Android Admin consolidation UI), 12-page visual engineering guide (`docs/ImaCheck-Technical-Guide-v2.0.pdf`), and Store Submission Pack (`docs/STORE_LISTING.md`).
- **Architecture & Decisions**: Read [ARCHITECTURE.md](ARCHITECTURE.md), [DECISIONS.md](DECISIONS.md), [UI_DESIGN_SPEC.md](UI_DESIGN_SPEC.md), and [STORE_LISTING.md](STORE_LISTING.md) before making structural, UI, or store-release changes.
- **Guardrails**: Read [../AGENTS.md](../AGENTS.md) before touching any code or training scripts.

---

## 2. Verified Module & Artifact Status

| Module / Artifact | Status | Verified Command & Result |
|---|---|---|
| `imacheck-teacher-v2.0.0-int8.onnx` (Cloud Teacher) | **Live on Cloud Run `imacheck`** | `87.2M` `SwinV2-Base` + merged `textgraphics-lora`, `91.30 MB`, `256×256`, `143 ms/img` CPU; Pooled Acc **`97.65%`**, Pooled AUROC **`0.9964`** (Core `99.10%` / `0.9994`; Reddit `96.20%` / `0.9917`), Real Spec `97.9%`, Media-Type `94.95%`, SHA-256 `3c20921c94201509d2c5ca0cc848c16c98d7bfc1ba11b1d05f8dbda0589b958f` (FP32 `351.4 MB` in GCS: `99.2%` Real Spec, `0.9978` Pooled AUROC) |
| `imacheck-standard-v2.0.0.onnx` (Standard) | **Served via GCS `/models/*` proxy** | `28.2M` `ConvNeXt-Tiny` + High-Pass Residual INT8, `34.48 MB`, `22.15 ms/img` CPU; Pooled Acc **`80.65%`**, Pooled AUROC **`0.9085`** (Core `0.9351`, Reddit `0.8785`), Media-Type `98.70%`, SHA-256 `de95075839ec4aa8ad05e306e2d04a7b1df6b01a35b8343f2b6f8392d4ccb2a5` |
| `public/models/imacheck-lite-v2.0.0.onnx` (Lite) | **Committed (`!`-exception) & Offline APK/Web/Ext** | `3.39M` `MobileNetV3-Large` + High-Pass Residual FP32, `13.55 MB`, `5.33 ms/img` CPU; Val Acc `89.85%` / `0.9580` AUROC; Held-out Pooled Acc **`77.60%`** / **`0.8956`** AUROC (Core `0.9159`, Reddit `0.8729`, Real Spec `93.3%`, Media-Type `98.90%`), SHA-256 `1eb56ad46efac163884f0e7d3a18e41c7e6a005aff50cccb8c5ba209690b6bf2` |
| `shared/` (`@imacheck/core`) | Verified | `bun run typecheck && bun run build && bun test` (includes native-res multi-crop & video helpers) |
| `ml/` (`imacheck_ml` + `vertex_train_v2.py` + `CapacityPlanner`) | Verified | `.venv/bin/python -m pytest` (Stage 2/3 consolidation, LoRA rank scaling, 768-d zero-init `ResidualRefinementBlock`, `SwinV2-Large` escalation) |
| Root / `backend/` (`server.js` + `backend/`) | Live (`imacheck-00015-fmf`) | `node --check server.js && npm test` (GCS `history.json`/`latest.json` hot-reload, `/models/*` proxy, `/tmp/imacheck-teacher.onnx`, `device_tokens/{hash}`, `/api/releases/latest`) |
| `web/` (Minimal Utility PWA + `/apps` + Admin Consolidation) | Live (`imacheck-pwa-v4`, 0 console errors) | Apple/Squoosh minimal `/`, `/apps` download portal, `?app_connect=android` handoff, Admin consolidation UI; `bun run typecheck && bun run build` clean |
| `extension/` (Chrome + Firefox MV3) | Verified & 1-Click Contribute | `bun run typecheck && bun run build:all` -> `dist/chrome/` + `dist/firefox/` (CWS/AMO pack in `docs/STORE_LISTING.md`) |
| `android/` (`direct` + `playStore` flavors) | Adaptive UI & Release Ready (`v2.0.0-beta.7`) | `./gradlew testDirectDebugUnitTest testPlayStoreDebugUnitTest assembleDirectRelease assemblePlayStoreRelease` (full-screen camera shutter rail, `NavigationRail`, 2-pane screens, Admin consolidation UI, `aapt2` zero-Accessibility check) |
| `docs/ImaCheck-Technical-Guide-v2.0.pdf` & `docs/STORE_LISTING.md` | Ready | 12-page visual engineering guide PDF + Chrome Web Store, Firefox AMO & Google Play submission pack |

---

## 3. Exact Firebase & Google Cloud Live State

| Resource | Configured Value | Live Status |
|---|---|---|
| **GCP Project** | `gen-lang-client-0686305779` | Active (`BYOP`, billing enabled) |
| **Canonical Region** | `europe-west1` (Belgium, EU) | Required for EU/France GDPR & CNIL alignment |
| **Cloud Run Service** | `imacheck` in `europe-west1` (live revision **`imacheck-00015-fmf`**) | **LIVE (`Ready: True`, zero console errors)** at `https://imacheck-855271205467.europe-west1.run.app` (`imacheck-pwa-v4`, Cloud Teacher `imacheck-teacher-v2.0.0-int8.onnx` live, GCS `history.json`/`latest.json` hot-reload, `/models/*` proxy, `/api/releases/latest`, `firestoreConnected: true`) and `https://imacheck-rgdtcq5x3q-ew.a.run.app` |
| **Cloud Run GPU Jobs** | `imacheck-v2-gpu-trainer-jwmvd` (`europe-west1`) & `imacheck-consolidate-gpu` (`europe-west4`, L4) | **Trainer COMPLETED (`12976.7s` / `3h 36m`)**; **`imacheck-consolidate-gpu`** provisioned in `europe-west4` for Stage 2/3 continual consolidation + `CapacityPlanner` auto-scaling |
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

### Phase 2 — `v2.0.0` Stable Release & Store Submissions
1. Tag and push **`v2.0.0`** so `.github/workflows/release.yml` runs unit tests, builds minified `assembleDirectRelease` (`ImaCheck-v2.0.0-android-direct.apk`) + `assemblePlayStoreRelease` (`ImaCheck-v2.0.0-android-playstore.apk` with `aapt2` zero-Accessibility verification), and packages Chrome & Firefox MV3 zips.
2. Verify `v2.0.0` `direct` APK on a physical Android device (portrait + landscape `NavigationRail` / full-screen camera shutter rail, `Standard` download via GCS `/models/*` proxy, Quick Settings tile, 1-tap Google Sign-In `imacheck://connect?token=...`, in-app Contribute, Mobile Admin consolidation controls, and in-app Stable/Beta updater).
3. Submit **Chrome Web Store**, **Firefox Add-ons (AMO)**, and **Google Play (`playStore` flavor)** listings using [STORE_LISTING.md](STORE_LISTING.md) and `extension/scripts/package-amo.mjs`.

### Phase 3 — Live Continuous Learning Consolidation & Verify AI Activation
1. Trigger and monitor `imacheck-consolidate-gpu` (`europe-west4`) via the Web/Android Admin consolidation UI to verify Stage 2/3 `CapacityPlanner` LoRA + `ResidualRefinementBlock` updates and GCS `history.json`/`latest.json` hot-reload on Cloud Run (`imacheck-00015-fmf`).
2. Activate `VERIFY_AI_ENABLED=true` once Google Cloud Verify AI allowlist approval is granted for `gen-lang-client-0686305779`.

### Phase 4 — Final Legal & Public Release Polish
1. Fill in the French *Mentions légales* fields from [COMPLIANCE_EU_GDPR.md](COMPLIANCE_EU_GDPR.md) before public marketing launch.
2. Configure dedicated Play App Signing / release keystore secrets in GitHub Actions before publishing the `playStore` bundle (`./gradlew bundlePlayStoreRelease`).
