# ImaCheck Store Submission Pack (`v2.0.0`)

Ready-to-paste metadata, descriptions, permission justifications, privacy disclosures, and licensing attributions for **Chrome Web Store**, **Firefox Add-ons (AMO)**, and **Google Play (`playStore` flavor)**.

- **Privacy Policy & Legal Disclosures**: `https://imacheck-app.cloud.run/legal` (Cloud Run origin: `https://imacheck-855271205467.europe-west1.run.app/legal`)
- **Source Repository**: `https://github.com/Androtim/ImaCheck`
- **Source License**: MIT (`LICENSE`)
- **Bundled Model Weights License**: `CC-BY-NC-4.0` (fine-tuned/distilled on `ComplexDataLab/OpenFake`)

---

## 1. Chrome Web Store (CWS)

- **Name**: `ImaCheck — AI Image & Video Verifier`
- **Short Description** *(112 chars)*:
  `Private, on-device AI image & video verifier: C2PA provenance, ONNX vision detection, and optional deep checks.`
- **Category**: `Tools` / `Productivity`
- **Full Description**:
  ImaCheck helps you evaluate whether photos, illustrations, and video clips were generated or edited with AI—starting strictly on your own device.

  **Key Features**
  - **Local-First & Zero Silent Uploads**: Metadata inspection and on-device ONNX vision models run inside your browser. Page images never leave your device unless you explicitly click **Deep Check** or opt into Auto Deep Check.
  - **Cryptographic Provenance (Layer 0)**: Reads C2PA / JUMBF Content Credentials, EXIF camera tags, IPTC/XMP `DigitalSourceType`, and ComfyUI / Automatic1111 / Stable Diffusion PNG metadata chunks.
  - **On-Device Neural Detection (`Lite` & `Standard`)**: Uses multi-scale high-pass residual features and native-resolution multi-crop tiling (`224×224`) so high-resolution photos aren't blurred by forced downscaling.
  - **Calibrated Probabilistic Badges**: Displays clear advisory indicators (`Verified AI`, `Likely AI`, `Uncertain`, `Likely Real`) in isolated Shadow DOM pills without breaking page layouts.
  - **Video Keyframe Timeline**: Samples keyframes across web video elements to flag spliced synthetic segments.
  - **Self-Hostable & 1-Click Contribute**: Point to your own Cloud Run / Docker endpoint in Settings, or use a revocable personal device token (`imk_...`) to submit consented corrections.

- **Permission Justifications**:
  - `activeTab`: Reads the currently active tab's visible media URLs/elements only when the user opens the popup or triggers a page/frame scan.
  - `storage`: Persists user preferences locally (escalation mode, model tier `Lite`/`Standard`, custom server URL, Wi-Fi update preference, and optional revocable device token).
  - `contextMenus` *(if enabled for right-click image checks)* / `alarms`: Triggers on-demand verification of a right-clicked image and schedules lightweight periodic model-manifest version checks (`>=12h` cooldown).
  - `host_permissions` (`https://*/*`, `http://*/*`): Required so the content script can attach isolated Shadow DOM verification pills to `<img>` / `<video>` elements across social feeds and fetch image bytes locally for on-device ONNX inference when CORS allows.

- **Privacy Practices Disclosure**:
  - **User Activity / Web History**: Not collected or sold.
  - **Website Content**: Processed locally in browser RAM. Images are only sent to the configured Deep Check server (`europe-west1` or user's custom URL) on explicit user action or opt-in consent, and discarded immediately after inference.
  - **Privacy URL**: `https://imacheck-app.cloud.run/legal`

---

## 2. Firefox Add-ons (AMO)

- **Name**: `ImaCheck`
- **Summary** *(under 250 chars)*:
  `Local-first AI image & video provenance (C2PA, XMP, PNG) and on-device ONNX detector with optional ephemeral cloud verification.`
- **Categories**: `Privacy & Security`, `Photos, Music & Videos`
- **AMO Reproducible Build & Review Notes**:
  - Manifest V3 Gecko ID: `imacheck@androtim.github.io` (`strict_min_version: 128.0`).
  - `data_collection_permissions`: `required: ["none"]`, `optional: ["websiteContent"]` (explicit opt-in Deep Check only).
  - Zero remote scripts, zero `eval()`, zero obfuscated code; all TypeScript & ONNX Runtime WASM assets are compiled deterministically via:
    ```bash
    cd extension && bun install --frozen-lockfile && bun run build:firefox
    ```
  - Full AMO source archive packaging script: `node extension/scripts/package-amo.mjs` (documented in `extension/README_AMO_REPRODUCIBLE_BUILD.md`).
- **Permission Justifications**: Identical to Chrome Web Store (`activeTab`, `storage`, `alarms`, `contextMenus` if enabled, and `https://*/*` / `http://*/*` for local DOM pill overlay and image buffer inspection).

---

## 3. Google Play Store (`playStore` Product Flavor)

> **Build Variant Note**: Always upload the **`playStore`** flavor (`ImaCheck-v2.0.0-android-playstore.apk` / `bundlePlayStoreRelease` AAB). The `playStore` flavor is compiled with `SUPPORTS_ACCESSIBILITY_CAPTURE = false` and **contains ZERO `AccessibilityService` or `BIND_ACCESSIBILITY_SERVICE`** in its merged `AndroidManifest.xml` (verified by `aapt2` in CI).

- **App Name**: `ImaCheck — AI Media Verifier`
- **Short Description** *(78 chars)*:
  `Check AI-generated images & videos privately on-device with C2PA & ONNX AI.`
- **Full Description**:
  ImaCheck is a privacy-first AI image and video verification tool built for journalists, creators, and everyday users.

  **How It Works**
  - **100% Local-First**: Inspects C2PA Content Credentials, EXIF/XMP provenance, and runs quantized ONNX neural models directly on your phone—even completely offline.
  - **Native-Resolution Multi-Crop Scanning**: Preserves original pixel details with 3-crop tiling for sharper detection of modern diffusion, GAN, and autoregressive generators.
  - **Camera, Gallery, Video & Share Sheet**: Scan photos or videos directly, point your camera at a screen or print, or share any image/video from another app straight to ImaCheck.
  - **Floating Overlay Scan (`MediaProjection`)**: Start an optional user-consented screen check overlay with a visible status notification and instant stop control.
  - **Optional Ephemeral Cloud Deep Check**: Escalate uncertain scans to our `87.2M` Cloud Teacher in the EU (`europe-west1`)—images are processed strictly in RAM and never saved unless you explicitly submit a labeled contribution.
  - **Probabilistic Transparency (EU AI Act)**: Results are presented as calibrated statistical probabilities alongside cryptographic provenance—never overstated as absolute proof.

- **Permission Justifications (Google Play App Content / Sensitive Permissions)**:
  - `CAMERA`: Enables live viewfinder scanning of physical prints or external screens inside the Camera tab; frames stay on-device unless the user triggers a Deep Check.
  - `INTERNET`: Optional only—used for user-triggered Cloud Deep Check, downloading updated `Standard`/`Lite` ONNX model weights, checking GitHub release info, and optional Contributor/Admin sync. Core Layer 0 + Layer 1 detection works offline.
  - `SYSTEM_ALERT_WINDOW`: Displays the compact floating verification badge over other apps only when the user explicitly starts the Floating Overlay tool.
  - `FOREGROUND_SERVICE_MEDIA_PROJECTION`: Required by Android 14+ to run the user-consented `MediaProjection` screen-capture foreground service (`FloatingOverlayService`) with a persistent notification and one-tap Stop button. Captures are processed ephemerally in RAM and never recorded or uploaded silently.
  - **Zero `AccessibilityService`**: Explicitly omitted from the `playStore` flavor (`SUPPORTS_ACCESSIBILITY_CAPTURE = false`).

- **Data Safety & Privacy Summary**:
  - **Privacy Policy URL**: `https://imacheck-app.cloud.run/legal`
  - **Personal Data Collected**: None required for scanning. Optional Google Sign-In (`?app_connect=android` -> revocable `imk_` token) is used only if a user chooses to submit community training samples or access Reviewer/Admin tools.
  - **Ephemeral Processing**: Cloud Deep Check images are held in volatile RAM only for inference duration and discarded immediately.
  - **Deletion / Exact Unlearning**: Contributors can delete their account/tokens and trigger exact mathematical unlearning (RLS rank-1 subtraction + k-NN purge + LoRA manifest exclusion) per GDPR Art. 17.

---

## 4. Dataset & Model Attribution (`CC-BY-NC-4.0`)

Include the following attribution notice in store listings and "About / Licenses" screens:

> ImaCheck source code is licensed under the **MIT License**. Pre-trained and distilled ONNX models (`imacheck-lite-v2.0.0`, `imacheck-standard-v2.0.0`, `imacheck-teacher-v2.0.0`) trained on **`ComplexDataLab/OpenFake`** are distributed under **CC-BY-NC-4.0** (Attribution-NonCommercial 4.0 International) and are intended for non-commercial verification, research, and transparency use.
