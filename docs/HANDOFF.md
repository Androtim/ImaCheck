# Cross-Agent Handoff Guide

Use this document to resume work on **ImaCheck** from any local workstation or cloud agent session without needing prior chat transcripts.

---

## 1. Current Repository State

- **Local Cloud Workspace**: `/home/antigravity/ImaCheck`
- **Git Branch**: `main`
- **GitHub Remote**: `https://github.com/Androtim/ImaCheck.git` (Local `main` is committed and ready to push via `git push -u origin main` once write access is granted to Antigravity for GitHub at `https://github.com/apps/antigravity-for-github/installations/new`, or pushed directly from the user's computer)
- **Current Phase**: **Phase 1 Complete & Live on Cloud Run (`europe-west1`)** — All modules verified, Firestore Enterprise DB & audited security rules live, Cloud Run revision `imacheck-00001-h9f` live (`Ready: True`), ready for Phase 2 (Colab baseline training, Android Studio SDK build, live continuous learning verification).
- **Architecture & Decisions**: Read [ARCHITECTURE.md](ARCHITECTURE.md) and [DECISIONS.md](DECISIONS.md) before making structural changes.
- **Guardrails**: Read [../AGENTS.md](../AGENTS.md) before touching any code or training scripts.

---

## 2. Verified Module Status (Snapshot)

| Module | Status | Verified Command & Result |
|---|---|---|
| `shared/` (`@imacheck/core`) | Complete | `bun run typecheck && bun run build && bun test` -> **13 pass / 0 fail** (`346 expect()` calls) |
| `ml/` (`imacheck_ml` + 3 Colab notebooks) | Complete | `python3 -m pytest` -> **17 passed** (`0.59s`) |
| Root / `backend/` (`server.js` + `backend/`) | Complete | `node --check server.js && npm test` -> **2 pass / 0 fail** |
| `web/` (React 19 + Vite 6 PWA) | Complete | `bun run typecheck && bun run build` -> **Clean build** (`1626 modules`, `4.75s`) |
| `extension/` (Chrome + Firefox MV3) | Complete | `bun run typecheck && bun run build:all` -> **Built `dist/chrome/` + `dist/firefox/`** |
| `android/` (Kotlin + Jetpack Compose) | Scaffold Complete | Gradle project (`AndroidManifest.xml`, `MediaProjection` overlay, `OnnxDetectorEngine.kt`, `ShareReceiveActivity.kt`); requires local Android Studio / SDK 34+ to compile |

---

## 3. Exact Firebase & Google Cloud State

| Resource | Configured Value | Status |
|---|---|---|
| **GCP Project** | `gen-lang-client-0686305779` | Active (`BYOP`, billing enabled) |
| **Canonical Region** | `europe-west1` (Belgium, EU) | Required for EU/France GDPR & CNIL alignment |
| **Firebase Web App** | `ImaCheck` (`appId: 1:855271205467:web:ea4757e7231cc5cfe76d7e`) | Active (`firebase-applet-config.json` & `web/src/firebase-applet-config.json`) |
| **Firestore Database** | `imacheck-db` (Firestore Enterprise) in `europe-west1` | Provisioned & Live |
| **Firebase Auth** | Google Sign-In enabled | Authorized domains / redirect URIs: `http://localhost`, `gen-lang-client-0686305779.firebaseapp.com`, `gen-lang-client-0686305779.web.app`, `https://imacheck-855271205467.europe-west1.run.app`, `https://imacheck-rgdtcq5x3q-ew.a.run.app` |
| **Firestore Security Rules** | `firestore.rules` | Independently audited **5/5 (0 findings)** and released live to `cloud.firestore/imacheck-db` (`projects/gen-lang-client-0686305779/rulesets/59959c11-4f58-4fdf-8f40-ba18986494b6`) |
| **Cloud Run Service** | `imacheck` in `europe-west1` (revision `imacheck-00001-h9f`) | **LIVE (`Ready: True`)** — `https://imacheck-855271205467.europe-west1.run.app` & `https://imacheck-rgdtcq5x3q-ew.a.run.app` (`.gcloudignore` excludes `web/node_modules/`, `shared/node_modules/`, non-runtime sources, and `*.d.ts` so `--no-build` deploys stay < 250 MiB) |
| **Google Cloud Verify AI (SynthID)** | Server-side adapter (`VERIFY_AI_ENABLED=false`) | Allowlist-gated; degrades cleanly until project `gen-lang-client-0686305779` is allowlisted |

> **Security Rule**: Never commit `.env`, Firebase Admin JSON files, GCP service account keys, or Hugging Face tokens. Note that `firebase-applet-config.json`, `firebase-blueprint.json`, `.firebaserc`, and `firestore.rules` are public client/project metadata and safe to commit.

---

## 4. Resuming From a Local Computer Agent (`git clone`)

If you are a local agent starting fresh on a developer workstation:

```bash
# 1. Clone the repository
git clone https://github.com/Androtim/ImaCheck.git
cd ImaCheck

# 2. Build shared core first (required by root backend and web/)
cd shared && bun install --frozen-lockfile && bun run typecheck && bun run build && bun test && cd ..

# 3. Verify root backend
bun install --frozen-lockfile
node --check server.js && npm test

# 4. Verify Web PWA
cd web && bun install --frozen-lockfile && bun run typecheck && bun run build && cd ..

# 5. Verify Browser Extensions (Chrome + Firefox)
cd extension && bun install --frozen-lockfile && bun run typecheck && bun run build:all && cd ..

# 6. Verify ML tests locally (lightweight — no full OpenFake download!)
python3 -m venv .venv
source .venv/bin/activate
pip install -e "./ml[dev]"
cd ml && python3 -m pytest && cd ..
```

### Android Studio Setup (Local Workstation)
1. Open `ImaCheck/android` in **Android Studio** (JDK 17, Android SDK 34+).
2. Sync Gradle and run `./gradlew testDebugUnitTest` or deploy to an Android emulator/device (API 26+).
3. Confirm `MediaProjection` consent + foreground service notification work cleanly and verify **no `AccessibilityService`** is ever added.

### Environment Variables (`.env.example` -> `.env`)
Copy `.env.example` to `.env` for local backend runs (never commit `.env`). Key variables:
- `PORT=8080`
- `GCP_PROJECT_ID=gen-lang-client-0686305779`
- `FIRESTORE_DATABASE_ID=imacheck-db`
- `CORS_ALLOWED_ORIGINS`
- `VERIFY_AI_ENABLED=false` (set `true` only after Verify AI allowlist approval)

---

## 5. Google Colab & Hugging Face Setup

1. **Google Colab (Google AI Ultra: 30 TB Drive + 2,000 compute units)**:
   - Open `ml/notebooks/01_train_teacher_openfake.ipynb`, `02_distill_and_export_onnx.ipynb`, and `03_continual_lora_update_and_unlearn.ipynb` in Google Colab.
   - Stream `ComplexDataLab/OpenFake` (`streaming=True`) directly in Colab; write checkpoints and exported ONNX (`Lite` / `Standard` + Stage-1 Gatekeeper) to Google Drive (`/content/drive/MyDrive/ImaCheck`).
2. **Hugging Face Hub (Optional)**:
   - Store `HF_TOKEN` only in Colab Secrets or local environment variables.
   - Any weights derived from `ComplexDataLab/OpenFake` must carry **`CC-BY-NC-4.0`** attribution.

---

## 6. Google Cloud Verify AI (SynthID) Allowlist Instructions

1. Submit the Vertex AI / Google Cloud Verify AI access request referencing GCP project **`gen-lang-client-0686305779`** and region **`europe-west1`**.
2. Once approved, enable the Verify AI API on `gen-lang-client-0686305779` and grant the Cloud Run runtime service account caller permissions.
3. Set `VERIFY_AI_ENABLED=true` and `VERIFY_AI_LOCATION=europe-west1` in Cloud Run configuration.

---

## 7. Prioritized Next Steps (Phases 2, 3 & 4)

### Phase 2 — GitHub Push, Colab Baseline Training & Android Build
1. Push local `main` to GitHub (`git push -u origin main`) after granting write access to **Antigravity for GitHub** at `https://github.com/apps/antigravity-for-github/installations/new` (or push directly from your local machine).
2. Run `ml/notebooks/01` and `02` in Google Colab to train the baseline Teacher and export quantized `Lite` + `Standard` ONNX models + SHA-256 `manifest.json`.
3. Compile & test the Android app (`android/`) in Android Studio with real ONNX assets bundled/downloaded.

### Phase 3 — Live Continuous Learning & Verify AI Activation
1. Exercise the live Contributor -> Moderator -> RLS/k-NN update -> GDPR Art. 17 exact unlearning lifecycle against live Cloud Run (`https://imacheck-855271205467.europe-west1.run.app`) + Firestore `imacheck-db`.
2. Activate `VERIFY_AI_ENABLED=true` once Google Cloud Verify AI allowlist approval is granted.

### Phase 4 — Store Submissions & EU Legal Publication
1. Fill in the French *Mentions légales* fields from [COMPLIANCE_EU_GDPR.md](COMPLIANCE_EU_GDPR.md) and publish `/legal` and `/privacy`.
2. Submit signed Android AAB to Google Play (Data Safety + `MediaProjection` video/declaration).
3. Submit Chrome Web Store & Mozilla AMO packages (using `extension/scripts/package-amo.mjs` and `extension/README_AMO_REPRODUCIBLE_BUILD.md`).
