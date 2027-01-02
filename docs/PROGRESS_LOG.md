# Progress Log

Chronological log of completed milestones, files created/modified, verification commands, and test outcomes.

---

## Phase 1 — Repository Bootstrap, Parallel Module Build & Live Security Verification (2026-12-30)

### Summary
Completed the initial **ImaCheck** modular monorepo (`main` branch, remote `https://github.com/Androtim/ImaCheck.git`), including governance/CI/compliance docs, `@imacheck/core` (`shared/`), Python ML pipeline & Colab notebooks (`ml/`), Express Cloud Run backend (`server.js` + `backend/`), React/Vite PWA (`web/`), MV3 Chrome & Firefox WebExtension (`extension/`), Kotlin/Compose Android app (`android/`), and independently audited Firestore Security Rules (`firestore.rules`) deployed live to `imacheck-db`.

---

## Live Cloud Run Deployment (`europe-west1`) & Auth Setup (2026-12-30)

- **Cloud Run Service**: Initial `imacheck` deployment to `europe-west1` (`gen-lang-client-0686305779`, revision `imacheck-00001-h9f`).
- **Firebase Auth Redirect Domains**: Authorized `http://localhost`, `https://imacheck-855271205467.europe-west1.run.app`, and `https://imacheck-rgdtcq5x3q-ew.a.run.app` for Google Sign-In on Firebase Web App `ImaCheck` (`appId: 1:855271205467:web:ea4757e7231cc5cfe76d7e`).
- **`.gcloudignore` Optimization**: Excluded `web/node_modules/`, `shared/node_modules/`, non-runtime source directories, and `*.d.ts` while preserving root `node_modules/` and `web/dist/` so `--no-build` deploys remain under 250 MiB.

---

## Phase 1 Final — Real OpenFake ONNX Model, Full Video Forensics, 15/15 Editorial UI Redesign & Compiled Android APK (2026-12-30)

### Key Milestones Delivered
1. **Real OpenFake-Trained ONNX v1.0.0 Artifact (`public/models/`)**:
   - Exported `public/models/imacheck-lite-v1.0.0.onnx` (`4,425,941` bytes / `4.22 MB`, SHA-256 `2275cf89971ea4e40e2b51fd23e44321db2227b32a67a109d772cf2385cf79e5`) and `public/models/manifest.json` via `ml/scripts/train_and_export_lite.py` (un-ignored in `.gitignore` so local clones run real neural inference out of the box).
   - Verified held-out metrics: **AUROC `0.8033`**, **5-class Media-Type accuracy `99.5%`**, **`2.59 ms/img` CPU** inference latency, with Colab notebooks (`ml/notebooks/01–03`) ready for full A100/H100 scale-up.
2. **End-to-End Video Forensics (All 5 Layers)**:
   - Temporal keyframe sampling, spliced-clip segment detection, C2PA/provenance preservation, and frame aggregation across `shared/src/video.ts`, `ml/imacheck_ml/models/video_aggregator.py`, `backend/routes/public.js` (`POST /api/deep-check-video`), `web/src/components/VideoInspector.tsx` + `web/src/lib/videoScanner.ts`, `extension/src/shared/videoSampler.ts`, and `android/.../ml/VideoFrameScanner.kt`.
3. **Editorial Web PWA & Universal Chrome+Firefox Extension Redesign (15/15 PASS)**:
   - Ground-up editorial redesign (`docs/UI_DESIGN_SPEC.md`) signed off **15/15 PASS** by the Independent Design Critic against live Cloud Run revision **`imacheck-00004-fn8`**.
   - Self-hosted `@fontsource` fonts (`Newsreader`, `Plus Jakarta Sans`, `JetBrains Mono`) bundled in `web/dist/` for zero GDPR IP leaks to third-party font CDNs.
   - Real 16:9 architectural AI & OpenFake photo specimens (`web/public/samples/`), interactive video suspicious-segment timeline, strict `Local Only` default + explicit consent + Evidence Discrepancy guard.
4. **Live Cloud Run Production State (`imacheck-00004-fn8`)**:
   - Revision **`imacheck-00004-fn8`** live at `https://imacheck-855271205467.europe-west1.run.app` (`onnxLoaded: true`, `onnxModelVersion: "1.0.0"`, `firestoreConnected: true`, `firestore.rules` audited **5/5** and released live on `cloud.firestore/imacheck-db`).
5. **Real Compiled Android APK & JUnit Verification (`android/`)**:
   - Compiled signed debug APK `/home/antigravity/ImaCheck/android/app/build/outputs/apk/debug/app-debug.apk` (**`93,174,519` bytes** / **`88.9 MB`**) with `ANDROID_HOME=/opt/android-sdk` and verified **`12/12`** JUnit 4 unit tests passing (strictly zero `AccessibilityService`).

### Final Cross-Module Verification Results (2026-12-30)

| Module | Verification Command | Result |
|---|---|---|
| `shared/` (`@imacheck/core`) | `bun run typecheck && bun run build && bun test` | **PASS** — Typecheck & build clean; **19 pass / 0 fail** (`378 expect()` calls) |
| `ml/` (`imacheck_ml`) | `.venv/bin/python -m pytest` | **PASS** — **26 passed** in `3.71s` (including ONNX SHA-256 + `onnxruntime` CPU inference & video aggregator tests) |
| Root / `backend/` | `node --check server.js && npm test` | **PASS** — Syntax valid; **5 pass / 0 fail** (`1530.82ms`, including `sharp` + `OnnxInferenceEngine` + `/api/deep-check-video`) |
| `web/` (PWA) | `bun run typecheck && bun run build` | **PASS** — `tsc --noEmit` clean; `vite build` succeeded (`1644 modules`, self-hosted `@fontsource` + `ort-wasm-simd-threaded.jsep`, `8.54s`) |
| `extension/` (Chrome + Firefox) | `bun run typecheck && bun run build:all` | **PASS** — `tsc --noEmit` clean; built `dist/chrome/` (`background.js:457ae1f571b2`, `content.js:125872ada84e`) and `dist/firefox/` (`background.js:457ae1f571b2`, `content.js:125872ada84e`) |
| `android/` (Gradle / Kotlin) | `ANDROID_HOME=/opt/android-sdk ./gradlew testDebugUnitTest --no-daemon` | **PASS** — `BUILD SUCCESSFUL`; **12/12** JUnit 4 tests (`ImaCheckCoreTest`) passing; `app-debug.apk` (`93,174,519` bytes) verified |
| `firestore.rules` & Design Audit | Independent Security Audit & Design Critic | **PASS** — Firestore rules **5/5 (0 findings)** live; Editorial Web & Extension redesign **15/15 PASS** on `imacheck-00004-fn8` |

---

## Radical Minimal Utility UI Redesign & GitHub Attachment (2026-12-30)

- **Web PWA Redesign (`web/`)**: Rebuilt the Web PWA around an Apple Photos / Squoosh-inspired minimal utility aesthetic:
  - Ultra-clean `/` main canvas (**17 words** total on the landing state) keeping the primary upload/drop/camera action front-and-center.
  - Collapsed **`Details`** drawer for Layer 0 provenance, multi-head probabilities, and forensic breakdowns (disclosed cleanly on demand without cluttering the verdict card).
  - **iOS-style grouped Settings** (`SettingsView.tsx`) for Escalation Mode, Custom Self-Hosted Server URL, Wi-Fi-only model updates, and legal links.
  - Service Worker bumped to **`imacheck-pwa-v4`** (`web/public/sw.js`).
- **Live Verification (`imacheck-00005-5mg`)**: Deployed to Cloud Run revision **`imacheck-00005-5mg`** (`https://imacheck-855271205467.europe-west1.run.app`) with **zero console errors**.
- **GitHub Sync**: `Androtim/ImaCheck` attached for write access and pushing cleanly to `https://github.com/Androtim/ImaCheck.git` on `main`.

---

## Native Multi-Crop, Direct/PlayStore Flavors, Device Tokens & L4 `v2.0.0` Run (2026-12-31)

### Releases & Cloud Run Deployments
- **GitHub Releases Shipped**:
  - **`v1.0.0-beta.3`**: Aspect-preserving preprocessing & native-resolution multi-crop tiling (`5`-crop Cloud Deep Check, `3`-crop Web/Android manual checks, `1`-crop fast Overlay/Video), plus automated APK version stamping in `.github/workflows/release.yml`.
  - **`v1.0.0-beta.4`**: Android Quick Settings Scan Tile (`ImaCheckTileService`), screen-off/idle battery auto-stop, Stable/Beta GitHub Releases in-app updater, `/apps` direct-download page, and cached `GET /api/releases/latest`.
  - **`v1.0.0-beta.5`**: Android `direct` vs `playStore` product flavors (`ImaCheckAccessibilityService` with `canTakeScreenshot=true, canRetrieveWindowContent=false` + 450 ms shade-dismiss RAM scan + `TYPE_ACCESSIBILITY_OVERLAY` on `direct`; zero `AccessibilityService` on `playStore`), revocable `imk_...` personal device tokens (`device_tokens/{hash}`), 1-tap `?app_connect=android` -> `imacheck://connect?token=...` Google Sign-In handoff, Android in-app Contribute, native Mobile Admin tab (`admin` role only), and Chrome/Firefox 1-click Contribute.
  - **`v1.0.0-beta.6`**: Deterministic `android/app/imacheck-debug.keystore` for seamless in-place GitHub APK updates (resolving `INSTALL_FAILED_UPDATE_INCOMPATIBLE`) + fixed Lite model size label.
- **Cloud Run Revisions**: Deployed sequentially through **`imacheck-00009-dkh`** (`europe-west1`, `https://imacheck-855271205467.europe-west1.run.app`) with GCS streaming proxy (`/models/*`) and async Cloud Teacher loader (`/tmp/imacheck-teacher.onnx`).

### Completed NVIDIA L4 `v2.0.0` Training Job (`imacheck-v2-gpu-trainer-jwmvd`)
- **Cloud Run GPU Job**: `imacheck-v2-gpu-trainer-jwmvd` (`europe-west1`, NVIDIA L4 GPU, `run.googleapis.com/launch-stage: BETA`) completed in **`12976.7s` (`3h 36m`)** on `50,000` train + `2,000` val + `2,000` held-out Core & Reddit test images using cached dataset tarball `gs://imacheck-models-gen-lang-client-0686305779/datasets/openfake_50k_v2.tar` (`1.18 GiB`).
- **Verified `v2.0.0` Model Metrics**:
  - **Cloud Teacher (`imacheck-teacher-v2.0.0-int8.onnx`)**: `87.2M` `SwinV2-Base` + merged `textgraphics-lora`, `91.30 MB`, `256×256`, `143 ms/img` CPU, **live on Cloud Run `imacheck`** — Pooled Acc **`97.65%`**, Pooled AUROC **`0.9964`** (Core `99.10%` / `0.9994` AUROC; Reddit `96.20%` / `0.9917` AUROC), Real Specificity **`97.9%`**, 5-class Media-Type **`94.95%`**, SHA-256 `3c20921c94201509d2c5ca0cc848c16c98d7bfc1ba11b1d05f8dbda0589b958f` (FP32 `351.4 MB` archived in GCS: `99.2%` Real Spec, `0.9978` Pooled AUROC).
  - **Distilled Standard (`imacheck-standard-v2.0.0.onnx`)**: `28.2M` `ConvNeXt-Tiny` + High-Pass Residual INT8, `34.48 MB`, `22.15 ms/img` CPU, **served via GCS `/models/*` proxy** — Pooled Acc **`80.65%`**, Pooled AUROC **`0.9085`** (Core `0.9351`, Reddit `0.8785`), Media-Type **`98.70%`**, SHA-256 `de95075839ec4aa8ad05e306e2d04a7b1df6b01a35b8343f2b6f8392d4ccb2a5`.
  - **Distilled Lite (`imacheck-lite-v2.0.0.onnx`)**: `3.39M` `MobileNetV3-Large` + High-Pass Residual FP32, `13.55 MB`, `5.33 ms/img` CPU, **bundled offline in Android APK & Web/Extension** — Val Acc **`89.85%`** / **`0.9580`** AUROC; Held-out Pooled Acc **`77.60%`** / **`0.8956`** AUROC (Core `0.9159`, Reddit `0.8729`, Real Specificity **`93.3%`**, Media-Type **`98.90%`**), SHA-256 `1eb56ad46efac163884f0e7d3a18e41c7e6a005aff50cccb8c5ba209690b6bf2`.
- **Upcoming Release**: **`v2.0.0-beta.1`** packaging `imacheck-lite-v2.0.0.onnx` into Android `directDebug` APK + Chrome/Firefox MV3 extensions.

---

## Adaptive Android UI, Stage 2/3 L4 Consolidation & `v2.0.0` Stable Launch Prep (2027-01-01)

### Releases & Cloud Run Production State
- **Shipped Releases (`v2.0.0-beta.1` -> `v2.0.0-beta.7`)**:
  - **`v2.0.0-beta.6`**: Adaptive landscape/portrait Android UI (full-screen camera shutter rail, `NavigationRail` in landscape/tablet layouts, and responsive 2-pane inspection/settings screens).
  - **`v2.0.0-beta.7`**: Stage 2/3 L4 continual consolidation pipeline (`imacheck-consolidate-gpu` Cloud Run Job in `europe-west4`), `CapacityPlanner` auto-scaling (LoRA rank scaling, 768-d zero-init `ResidualRefinementBlock`, and `SwinV2-Large` plateau escalation), GCS `history.json`/`latest.json` model hot-reload, and Web/Android Admin consolidation UI.
- **Live Cloud Run Revision**: **`imacheck-00015-fmf`** (`europe-west1`, `https://imacheck-855271205467.europe-west1.run.app`, `Ready: True`).

### `v2.0.0` Stable Launch & Documentation Deliverables
- **`docs/ImaCheck-Technical-Guide-v2.0.pdf`**: 12-page visual engineering guide PDF generated from `docs/ImaCheck-Technical-Guide-v2.0.html`.
- **`docs/STORE_LISTING.md`**: Complete submission pack for **Chrome Web Store**, **Firefox Add-ons (AMO)**, and **Google Play (`playStore` flavor)** with permission justifications, `https://imacheck-app.cloud.run/legal` privacy disclosures, and `CC-BY-NC-4.0` OpenFake attribution.
- **`.github/workflows/release.yml`**: Preserves `v*-beta*` prerelease `directDebug` builds while adding `assembleDirectRelease` + `assemblePlayStoreRelease` builds on stable `v*` tags (with `aapt2` zero-`AccessibilityService` verification on `playStore`, and `ImaCheck-${TAG}-android-direct.apk` ordered first for `AppUpdater` compatibility).

---

## `v2.0.0` Stable & `v2.1.0` 150k-Image L4 Student Distillation (2027-01-02)

### Distillation Job & PromotionGate (`imacheck-distill-250k-gpu-khwwf`)
- **Cloud Run L4 Job**: `imacheck-distill-250k-gpu-khwwf` (`3h 09m`) completed 2-phase turbo distillation on **150,000** OpenFake images + **22 user pics ×8** and **PASSED `PromotionGate`** against the exact same 2,000 strictly held-out Core Test + Reddit Test images as `v2.0.0`.
- **Permanent GCS Caches & Prefix**:
  - `gs://imacheck-models-gen-lang-client-0686305779/datasets/openfake_150k_v2.tar` (`3.01 GB`)
  - `gs://imacheck-models-gen-lang-client-0686305779/datasets/teacher_targets_150k_v2.npz` (`76.7 MB`)
  - `gs://imacheck-models-gen-lang-client-0686305779/v2.1.0/`
- **Verified Held-Out Benchmarks**:
  - **Cloud Teacher INT8 (`v2.0.0` preserved, `91.3 MB`, `87.2M` `SwinV2-Base`)**: Core **`99.10%` / `0.9994` AUROC**, Reddit **`96.20%` / `0.9917` AUROC**, Pooled **`97.65%` / `0.9964`**, Real Spec **`97.90%`**, `143.2 ms` CPU.
  - **Standard INT8 (`v2.1.0`, `34.48 MB`, `28.2M` `ConvNeXt-Tiny`, 150k + 22 user pics ×8)**: Core **`88.70%` / `0.9668` AUROC** (up from `83.20% / 0.9351`), Reddit **`78.60%` / `0.8773` AUROC**, Pooled **`83.65%` / `0.9287` AUROC** (up from `80.65% / 0.9085`), Val **`93.75%` / `0.9803` AUROC**, Real Spec **`95.50%`**, 5-Class Media-Type `96.40%`, `21.92 ms` CPU.
  - **Lite FP32 (`v2.1.0`, `13.55 MB`, `3.39M` `MobileNetV3-Large`, 150k + 22 user pics ×8, SHA-256 `2720bcfc69fc1c3b156313e3630d89ab3224f29f21bba97003a6cce4418769f8`)**: Core **`86.80%` / `0.9564` AUROC** (+7.00% acc / +0.0405 AUROC vs `v2.0.0`), Reddit **`76.70%` / `0.8686` AUROC**, Pooled **`81.75%` / `0.9181` AUROC** (+4.15% acc), Val **`92.65%` / `0.9773` AUROC**, Real Spec **`93.70%`**, 5-Class Media-Type `96.10%` (`100.0%` screenshot UI), `8.06 ms` CPU.

### Hardening & Updated Cross-Module Verification Counts
- **Forensic & Mobile Upgrades**: Layer 0 `COSE_Sign1` + ASN.1 DER X.509 C2PA structural verification; inter-frame 64-dim temporal consistency video forensics (`consistent` / `flicker_detected` / `splice_suspected`); Android 4-point quad perspective homography de-warp (`Matrix.setPolyToPoly`) and R8 minified `86.1 MB` release APKs.
- **Test Suites**: `shared/` **`21/21`**, `backend/` **`13/13`**, `ml/` **`38/38`**, `android/` **`40/40` × 2 flavors** (`direct` + `playStore`).
- **Guide PDF**: Re-rendered `docs/ImaCheck-Technical-Guide-v2.0.pdf` (verified **12 pages**) with `v2.1.0` benchmarks and capabilities.





