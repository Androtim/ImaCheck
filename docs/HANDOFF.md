# Cross-Agent Handoff Guide

Use this document to resume work on **ImaCheck** from any local workstation or cloud agent session without needing prior chat transcripts.

---

## 1. Current Repository & Live Production State

- **Local Cloud Workspace**: `/home/antigravity/ImaCheck`
- **Git Branch**: `main` (latest release tag: **`v1.0.0-beta.6`**; prior betas: `beta.3`, `beta.4`, `beta.5`)
- **GitHub Remote**: `https://github.com/Androtim/ImaCheck.git` (attached & pushing cleanly on `main`)
- **Current Phase**: **Live on Cloud Run (`imacheck-00009-dkh`) & NVIDIA L4 `v2.0.0` Training Active (`imacheck-v2-gpu-trainer-jwmvd`)** — Shipped `v1.0.0-beta.6` (deterministic `imacheck-debug.keystore`), `direct` / `playStore` Android flavors, revocable `imk_` device tokens + 1-tap `?app_connect=android` Google Sign-In handoff, `/apps` download page + cached `GET /api/releases/latest`, native-resolution multi-crop tiling (`5/3/1`-crop), and GCS `/models/*` streaming proxy + async Cloud Teacher loader.
- **Architecture & Decisions**: Read [ARCHITECTURE.md](ARCHITECTURE.md), [DECISIONS.md](DECISIONS.md), and [UI_DESIGN_SPEC.md](UI_DESIGN_SPEC.md) before making structural or UI changes.
- **Guardrails**: Read [../AGENTS.md](../AGENTS.md) before touching any code or training scripts.

---

## 2. Verified Module & Artifact Status

| Module / Artifact | Status | Verified Command & Result |
|---|---|---|
| `public/models/imacheck-lite-v1.0.0.onnx` (v1 baseline) | Committed (`!`-exception in `.gitignore`) | `4,425,941` bytes (`4.22 MB`), SHA-256 `2275cf89971ea4e40e2b51fd23e44321db2227b32a67a109d772cf2385cf79e5`; held-out AUROC `0.8033`, 5-class Media-Type `99.5%`, `2.59 ms/img` CPU |
| `v2.0.0` L4 GPU Training (`imacheck-v2-gpu-trainer-jwmvd`) | **In Progress -> v2.0.0 metrics pending** | Cloud Run L4 Job (`europe-west1`) preflight passed in `7.88s`; training `SwinV2-Base` Teacher (`87.2M` + `textgraphics-lora`), `ConvNeXt-Tiny` (`Standard`), and `MobileNetV3-Large` (`Lite`) on `gs://imacheck-models-gen-lang-client-0686305779/datasets/openfake_50k_v2.tar` |
| `shared/` (`@imacheck/core`) | Verified | `bun run typecheck && bun run build && bun test` (includes native-res multi-crop & video helpers) |
| `ml/` (`imacheck_ml` + `vertex_train_v2.py` + Colab notebooks) | Verified | `.venv/bin/python -m pytest` (`torch_xla` blocked, `spawn` DataLoader, 5s CUDA/GCS preflight, 6-thread PIL decode) |
| Root / `backend/` (`server.js` + `backend/`) | Live (`imacheck-00009-dkh`) | `node --check server.js && npm test` (GCS `/models/*` proxy, `/tmp/imacheck-teacher.onnx`, `device_tokens/{hash}`, `/api/releases/latest`) |
| `web/` (Minimal Utility PWA + `/apps`) | Live (`imacheck-pwa-v4`, 0 console errors) | Apple/Squoosh minimal `/`, `/apps` direct-download portal, `?app_connect=android` Custom-Tab handoff; `bun run typecheck && bun run build` clean |
| `extension/` (Chrome + Firefox MV3) | Verified & 1-Click Contribute | `bun run typecheck && bun run build:all` -> `dist/chrome/` + `dist/firefox/` (released in `v1.0.0-beta.3..beta.6`) |
| `android/` (`direct` + `playStore` flavors) | Compiled & Released (`v1.0.0-beta.6`) | `./gradlew testDirectDebugUnitTest testPlayStoreDebugUnitTest assembleDirectDebug` (`imacheck-debug.keystore`, Quick Settings tile, Stable/Beta updater, Native Mobile Admin tab) |

---

## 3. Exact Firebase & Google Cloud Live State

| Resource | Configured Value | Live Status |
|---|---|---|
| **GCP Project** | `gen-lang-client-0686305779` | Active (`BYOP`, billing enabled) |
| **Canonical Region** | `europe-west1` (Belgium, EU) | Required for EU/France GDPR & CNIL alignment |
| **Cloud Run Service** | `imacheck` in `europe-west1` (revisions **`imacheck-00001-h9f` -> `imacheck-00009-dkh`**) | **LIVE (`Ready: True`, zero console errors)** at `https://imacheck-855271205467.europe-west1.run.app` (`imacheck-pwa-v4`, GCS `/models/*` proxy, `/api/releases/latest`, `firestoreConnected: true`) and `https://imacheck-rgdtcq5x3q-ew.a.run.app` |
| **Cloud Run GPU Job (v2.0.0)** | `imacheck-v2-gpu-trainer-jwmvd` in `europe-west1` (NVIDIA L4, `BETA`) | **In Progress -> v2.0.0 metrics pending** (CUDA/GCS preflight passed in `7.88s`; artifacts target `gs://imacheck-models-gen-lang-client-0686305779`) |
| **Firebase Web App** | `ImaCheck` (`appId: 1:855271205467:web:ea4757e7231cc5cfe76d7e`) | Active (`firebase-applet-config.json` & `web/src/firebase-applet-config.json`) |
| **Firestore Database** | `imacheck-db` (Firestore Enterprise) in `europe-west1` | Provisioned & Connected (`device_tokens/{hash}`, contributor queue, analytics) |
| **Firebase Auth** | Google Sign-In + revocable `imk_` device tokens | Authorized domains / redirect URIs: `http://localhost`, `gen-lang-client-0686305779.firebaseapp.com`, `gen-lang-client-0686305779.web.app`, `https://imacheck-855271205467.europe-west1.run.app`, `https://imacheck-rgdtcq5x3q-ew.a.run.app`; Android Custom-Tab `?app_connect=android` -> `imacheck://connect?token=...` |
| **Firestore Security Rules** | `firestore.rules` | Independently audited **5/5 (0 findings)** and released live to `cloud.firestore/imacheck-db` (`projects/gen-lang-client-0686305779/rulesets/59959c11-4f58-4fdf-8f40-ba18986494b6`) |
| **Google Cloud Verify AI (SynthID)** | Server-side adapter (`VERIFY_AI_ENABLED=false`) | Allowlist-gated; degrades cleanly until project `gen-lang-client-0686305779` is allowlisted |

> **Security Rule**: Never commit `.env`, Firebase Admin JSON files, GCP service account keys, Play Store release keystores, or Hugging Face tokens. Public client metadata (`firebase-applet-config.json`, `firebase-blueprint.json`, `.firebaserc`, `firestore.rules`), `android/app/imacheck-debug.keystore` (non-Play `directDebug` CI updates only), and `public/models/imacheck-lite-v1.0.0.onnx` (`4.22 MB` `CC-BY-NC-4.0`) are safe and tracked intentionally.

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

# 7. Verify Android unit tests (both direct & playStore flavors) & direct debug APK (JDK 17 + Android SDK 35)
cd android && ./gradlew testDirectDebugUnitTest testPlayStoreDebugUnitTest assembleDirectDebug --no-daemon && cd ..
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

### Phase 2 — Finalize v2.0.0 L4 Artifacts & Device Testing
1. Once Cloud Run L4 job `imacheck-v2-gpu-trainer-jwmvd` completes, record final `v2.0.0` metrics (`Lite`, `Standard`, and `Cloud Teacher` AUROC/F1) in `docs/PROGRESS_LOG.md`, point `.github/workflows/release.yml` to the v2.0.0 Lite artifact if bundling offline, and verify `IMACHECK_TEACHER_GCS_URI` loads cleanly on Cloud Run.
2. Test `v1.0.0-beta.6` (or `v2.0.0`) `directDebug` APK on a physical Android device (Quick Settings tile, 1-tap Google Sign-In `imacheck://connect?token=...`, in-app Contribute, Mobile Admin tab, and in-place Stable/Beta updater).
3. Sideload `extension/dist/chrome/` and `extension/dist/firefox/` to verify 1-click Contribute and multi-crop scanning across social feeds.

### Phase 3 — Live Continuous Learning & Verify AI Activation
1. Exercise the live Contributor -> Moderator -> RLS/k-NN update -> GDPR Art. 17 exact unlearning lifecycle against live Cloud Run (`https://imacheck-855271205467.europe-west1.run.app`) + Firestore `imacheck-db`.
2. Activate `VERIFY_AI_ENABLED=true` once Google Cloud Verify AI allowlist approval is granted.

### Phase 4 — Store Submissions & EU Legal Publication
1. Fill in the French *Mentions légales* fields from [COMPLIANCE_EU_GDPR.md](COMPLIANCE_EU_GDPR.md) before public marketing launch.
2. Generate release-signed Android AAB (`./gradlew bundleRelease`) and submit Google Play Data Safety + `MediaProjection` review materials.
3. Package reproducible Chrome Web Store & Mozilla AMO bundles (`extension/scripts/package-amo.mjs` + `extension/README_AMO_REPRODUCIBLE_BUILD.md`).
