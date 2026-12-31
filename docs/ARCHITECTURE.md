# ImaCheck System Architecture

This document describes the complete technical architecture of **ImaCheck**, including its 3-layer detection cascade, multi-head vision outputs, continuous learning and exact mathematical unlearning engine, contributor moderation workflow, smart local model update UX, escalation modes, and modular monorepo boundaries.

---

## 1. High-Level Directory Map

```text
ImaCheck/
├── AGENTS.md                   # Governance, privacy, licensing, and boundary rules
├── LICENSE                     # MIT (code) + CC-BY-NC-4.0 notice (OpenFake weights)
├── README.md                   # Overview & quickstart
├── server.js                   # Cloud Run / Express API + serves web/dist
├── package.json                # Root backend scripts & dependencies
├── shared/                     # Canonical JSON schemas, taxonomies, metadata rules
├── ml/                         # HF streaming, Colab training, ONNX export, RLS/k-NN math
├── web/                        # React/Vite Web App (Inspector, Contributor, Admin)
├── extension/                  # Manifest V3 Chrome & Firefox WebExtension
├── android/                    # Kotlin/Jetpack Compose Android App (ORT Mobile)
├── docs/                       # Cross-agent handoff, ADRs, compliance, self-hosting
└── .github/workflows/ci.yml    # Multi-module CI pipeline
```

---

## 2. 3-Layer Detection Cascade

ImaCheck separates **cryptographic provenance** from **statistical vision inference**, keeping raw pixels on-device by default.

```mermaid
flowchart TD
    Input["Input Image (File, Clipboard, Share Intent, Webpage Image, Screen Capture)"] --> L0

    subgraph Layer0["Layer 0: Local Provenance & Metadata (0 ms network)"]
        L0["C2PA / JUMBF Manifest Parser<br/>EXIF / IPTC / XMP / PNG Chunks"]
    end

    L0 -->|"C2PA Digital Source Type / Software Tag"| L1

    subgraph Layer1["Layer 1: On-Device Vision (ONNX Runtime)"]
        GK["Stage-1 Gatekeeper<br/>(Fast Resize/Blur/Screenshot/Non-Synthetic Filter)"]
        ST["Student Model (Lite or Standard ONNX)<br/>Calibrated Probabilities + Uncertainty Margin"]
        GK --> ST
    end

    L1 --> Policy{"Escalation Policy<br/>(Local-First | Uncertain | Always)"}
    Policy -->|"Local sufficient or Offline"| Output["Probabilistic Result Card<br/>(EU AI Act Advisory Disclosure)"]

    Policy -->|"Explicit Deep Check or Opt-In Escalation"| L2

    subgraph Layer2["Layer 2: Optional Cloud / Self-Hosted Deep Check"]
        RAM["Ephemeral RAM Buffer<br/>(Zero Disk Write, Discarded Post-Inference)"]
        Teacher["Teacher Vision Backbone<br/>+ Multi-Head Projections"]
        Analytic["Analytic Online Head<br/>(RLS Linear Head + k-NN Similarity Memory)"]
        VerifyAI["Google Cloud Verify AI Hook<br/>(SynthID Watermark Check, Allowlist-Gated)"]
        RAM --> Teacher --> Analytic
        RAM --> VerifyAI
    end

    Analytic --> Fusion["Calibrated Score Fusion"]
    VerifyAI --> Fusion
    Fusion --> Output
```

### Layer 0 — Local Metadata & Provenance
- **Runs 100% locally** on Web, Extension, and Android before any ML tensor allocation.
- Inspects:
  - **C2PA / JUMBF** boxes (Content Credentials, `c2pa.ai_generated`, `digitalSourceType` IPTC URIs, signer assertion status).
  - **EXIF / IPTC / XMP** software tags (`Adobe Firefly`, `Midjourney`, `DALL-E`, `Stable Diffusion`, `ComfyUI`, camera make/model/lens consistency).
  - **PNG text chunks** (`tEXt` / `iTXt` / `zTXt` parameters, `parameters`, `prompt`, `workflow`, `Dream`).
- Metadata is treated as **advisory/supporting evidence** unless cryptographically signed and verified (C2PA). Missing metadata never proves authenticity because social platforms strip EXIF.

### Layer 1 — On-Device ONNX (`Lite` / `Standard`) + Stage-1 Gatekeeper
- **Stage-1 Gatekeeper**: Ultra-lightweight pre-filter evaluating image quality, aspect/resolution viability, and obvious screenshot/document heuristics to route cleanly and avoid wasted compute on tiny icons/avatars (especially in browser extension passive scanning).
- **Two-Tier On-Device Student Models** (distilled in `ml/scripts/vertex_train_v2.py` from the v2.0.0 Teacher):
  - **`Lite` (`MobileNetV3-Large` + Multi-Scale High-Pass Residual, `224×224` INT8 ONNX)**: Default for mobile web, browser extension passive scanning, Android Quick Settings / overlay scans, and low-RAM devices.
  - **`Standard` (`ConvNeXt-Tiny`, `224×224` INT8 ONNX)**: Higher-precision on-device model selectable in Web, Extension, and Android Settings (Wi-Fi-only download option).
- **Native-Resolution Multi-Crop Tiling**:
  - Preserves aspect ratio on the global context view and selects **variance-ranked 1:1 original-pixel patches** (preventing destructive downscale/squash distortion that erases synthetic generation artifacts on high-resolution photos):
    - **5-crop** on Cloud Deep Check (`backend/forensics.js` + `onnxEngine.js`)
    - **3-crop** on Web & Android manual scans
    - **1-crop** on fast Android Overlay / Video keyframe scans
- Outputs calibrated logit temperature-scaled probability $P(\text{AI})$ plus an **uncertainty margin** (entropy / distance from 0.5 threshold) used to decide whether to recommend or trigger Layer 2 escalation.

### Layer 2 — Optional Cloud Deep Check (Ephemeral) & GCS Teacher Serving
- Invoked **only** when:
  1. User explicitly clicks **"Deep Check"**, OR
  2. User opted into **Auto Deep Check (`Uncertain` or `Always`)** within configured quota and with online connectivity.
- Runs on Cloud Run (`europe-west1`) or the user's **Custom Self-Hosted Server URL**.
- Components:
  - **Cloud Teacher (`87.2M` `SwinV2-Base` + merged `textgraphics-lora`, `256×256` ONNX)**: Loaded asynchronously on startup from GCS (`IMACHECK_TEACHER_GCS_URI`) into `/tmp/imacheck-teacher.onnx`, keeping container images small while serving high-accuracy 5-crop inference.
  - **GCS Streaming Proxy (`/models/*`)**: Streams published model artifacts and `manifest.json` cleanly from Cloud Storage without blowing up Cloud Run deployment size.
  - **Analytic Online Head (RLS + k-NN)**: Continuously updated linear projection + normalized embedding similarity index over verified community contributions (without running fragile SGD in production).
  - **Google Cloud Verify AI (SynthID) Hook**: Optional server-side adapter calling Vertex AI / Google Cloud Verify AI watermark detection when allowlisted credentials and project configuration are present; degrades gracefully to `unavailable` when not configured.
- **Zero Retention**: Uploaded image bytes stay strictly in RAM for the duration of the HTTP request and are never written to Cloud Storage or Firestore unless the user separately submits an explicit, consented contribution.

---

## 3. Multi-Head Vision Outputs

Every model tier (Student & Teacher) aligns with the canonical `shared/` taxonomy:

| Head | Output Type | Classes / Semantics |
|---|---|---|
| **1. `ai_probability`** | Calibrated scalar $[0, 1]$ + uncertainty | `real`, `ai_generated`, `uncertain` (with EU AI Act probabilistic disclaimer) |
| **2. `media_type`** | 5-class softmax | `photo`, `digital_art_illustration`, `anime_manga`, `3d_render_cgi`, `document_screenshot_text` |
| **3. `generator_family`** | Multi-class softmax | `diffusion_latent`, `gan`, `autoregressive_multimodal`, `unknown_other` (plus `not_applicable` when Real) |
| **4. `topic_analytics`** | Zero-shot CLIP/SigLIP-style cosine projection (aggregate only) | Non-PII coarse topic buckets (`portrait`, `landscape`, `news_event`, `product`, `meme_text`, `art_design`, `other`) used solely for aggregate drift & admin analytics |

---

## 4. Continuous Learning & Exact Mathematical Unlearning

ImaCheck implements **true continuous learning** paired with **exact, verifiable GDPR Art. 17 unlearning** across two time horizons:

```mermaid
sequenceDiagram
    participant Contrib as Contributor (Tier 1 / Tier 2)
    participant Mod as Moderator / Auto-Gate
    participant RLS as Analytic Online Head (RLS + k-NN)
    participant Manifest as Immutable Checkpoint Manifest
    participant Colab as Colab LoRA Rebuild

    Contrib->>Mod: Submit sample (Image + Label + Consent)
    Mod->>RLS: Approved -> Extract Teacher Embedding x_i, Label y_i
    RLS->>RLS: Rank-1 RLS Update (W, P) + Add (id, x_i, y_i) to k-NN Bank
    RLS->>Manifest: Append Contribution ID to Active Manifest

    Note over Contrib,Colab: Right to Erasure / Label Revocation (Exact Unlearning)
    Contrib->>RLS: Request Erasure for Contribution ID i
    RLS->>RLS: Exact RLS Rank-1 Downdate (Sherman-Morrison Subtraction)
    RLS->>RLS: Remove Embedding x_i from k-NN Bank
    RLS->>Manifest: Mark ID i as Excluded / Tombstoned
    Manifest->>Colab: Next Scheduled LoRA Rebuild Excludes ID i From Base Checkpoint
```

### Fast Path: Analytic Online Head (RLS + k-NN)
- Given frozen/LoRA teacher embeddings $\mathbf{x}_i \in \mathbb{R}^d$ (L2-normalized) and targets $\mathbf{y}_i$:
  - **Recursive Least Squares (RLS)** maintains sufficient statistics $\mathbf{A} = \lambda \mathbf{I} + \sum_{k \in S} \mathbf{x}_k \mathbf{x}_k^\top$ and $\mathbf{B} = \sum_{k \in S} \mathbf{x}_k \mathbf{y}_k^\top$ (or inverse covariance $\mathbf{P} = \mathbf{A}^{-1}$ via Sherman-Morrison).
  - **Exact Addition**: $\mathbf{A} \leftarrow \mathbf{A} + \mathbf{x}_i \mathbf{x}_i^\top$, $\mathbf{B} \leftarrow \mathbf{B} + \mathbf{x}_i \mathbf{y}_i^\top$, $\mathbf{W} = \mathbf{A}^{-1}\mathbf{B}$.
  - **Exact Mathematical Unlearning**: Because matrix addition is associative and commutative, removing contribution $i$ performs the exact rank-1 subtraction:
    $$\mathbf{A} \leftarrow \mathbf{A} - \mathbf{x}_i \mathbf{x}_i^\top, \quad \mathbf{B} \leftarrow \mathbf{B} - \mathbf{x}_i \mathbf{y}_i^\top$$
    (or numerically stabilized Cholesky / Woodbury downdate with periodic exact recomputation from active embeddings), yielding the **bit-for-bit equivalent** weights as if sample $i$ had never been included.
  - **k-NN Similarity Memory**: Stores only non-raw feature vectors + metadata IDs; deletion removes the vector by ID immediately.

### Slow Path: Immutable Checkpoint Manifest + Colab LoRA Rebuild
- Every Colab Teacher LoRA + Student Distillation run consumes an **immutable JSON manifest** of approved contribution IDs (excluding any tombstoned/unlearned IDs) starting from the clean pre-contribution base checkpoint.
- Once a new LoRA + distilled ONNX pair is published, the Analytic Online Head resets cleanly to residual samples added after that manifest cutoff.
- This guarantees **zero residual memorization** of deleted samples even in deep LoRA weights.

---

## 5. Contributor Workflow, Admin Analytics & Rate Limiting

### 2-Tier Trusted Contributor System
- **Tier 0 (Standard User)**: Can submit flagged samples with explicit GDPR consent into the **Pending Moderation Queue**. Rate-limited per user/session.
- **Tier 1 (Trusted Contributor)**: Earned via consistent verified submissions or admin promotion. Submissions undergo lightweight automated sanity checks (duplicate perceptual hash check, teacher confidence check) before queuing or fast-track review.
- **Tier 2 (Senior Reviewer / Moderator)**: Can approve, reject, relabel, or trigger unlearning on queued submissions via the Web Admin/Reviewer portal.

### Admin Analytics (Privacy-Preserving)
- Powered by Firestore (`imacheck-db`) aggregate counters and zero-shot topic buckets.
- Tracks:
  - Daily/hourly Deep Check volume, escalation rate, latency percentiles, and SynthID availability.
  - Generator family & media type distribution shifts.
  - Contributor queue backlog, acceptance rate, and unlearning audit trail.
- **Zero PII**: No raw images from inference, no IP addresses, no full page URLs stored in analytics documents.

### Rate Limiting & Revocable Personal Device Tokens (`imk_...`)
- Tiered token-bucket / sliding-window rate limits enforced at the Express middleware layer (`backend/rateLimit.js`):
  - Anonymous / Free Deep Check quota (per-IP-hash / per-device-token daily cap).
  - Contributor submission caps per tier.
  - Admin endpoints protected by Firebase Auth custom claims or **revocable personal device tokens** linked to an `admin` user.
- **Revocable Personal Device Tokens (`imk_...`)**:
  - Generated from authenticated Web sessions (`SettingsView.tsx` or `?app_connect=android`), returned once in plaintext, and persisted **strictly as SHA-256 hashes** in Firestore `device_tokens/{hash}` (`backend/store.js`, `backend/auth.js`).
  - **1-Tap Android Sign-In Handoff**: Android launches a Chrome Custom Tab to `${serverOrigin}/settings?app_connect=android`, signs in via Google Sign-In, and redirects back via `imacheck://connect?token=...` (`AccountAdminClient.kt`), unlocking **in-app Contribute**, the **native Mobile Admin tab** (visible to `admin` role only), and **1-click Chrome/Firefox Extension Contribute** without brittle SHA-1 APK OAuth coupling.

---

## 6. Smart Local Model Update UX

Local ONNX models (`Lite` / `Standard`) evolve alongside cloud updates without annoying users or wasting mobile data:
- **Version Manifest Polling**: Lightweight `GET /api/models/manifest` check returns current semantic version, SHA-256 checksum, byte size, and model release notes.
- **Smart Prompt Policy**:
  - Do **not** interrupt the user on every minor online RLS bump.
  - Prompt for a local ONNX download only when **$\ge 5$ model versions behind** OR **$\ge 12\text{–}24\text{ hours}$** have elapsed since the last update check and a newer distilled Student bundle is published.
- **User Controls**:
  - **Wi-Fi-only toggle** (enabled by default on Android).
  - **Manual "Check for Model Updates" button** in Web, Extension, and Android settings.
  - **SHA-256 verification + atomic swap** so failed downloads never corrupt the active local ONNX model.

---

## 7. Escalation Modes & Custom Self-Hosted Server URL

Every client (`web/`, `extension/`, `android/`) supports three detection modes:

| Mode | Behavior | Offline Fallback |
|---|---|---|
| **`local_first` (Default)** | Runs Layer 0 + Layer 1 only. Shows a **"Run Deep Check"** button if user wants Layer 2 verification. | 100% functional offline |
| **`auto_uncertain`** | Automatically escalates to Layer 2 **only** when Layer 1 uncertainty margin falls in the gray zone (e.g., $0.30 \le P(\text{AI}) \le 0.70$) AND within daily quota. | Gracefully returns Layer 1 result with `"Offline — local estimate"` badge |
| **`auto_always`** | Automatically calls Layer 2 for user-initiated scans within quota (never passive webpage thumbnails in extension unless explicitly enabled). | Gracefully falls back to Layer 1 |

### Custom Self-Hosted Server URL
- All clients store an optional `customServerUrl` (validated `https://` in production, `http://localhost` permitted for dev) and optional bearer/API key header.
- Switching the endpoint routes all Layer 2 Deep Check and Model Manifest requests to the user's own Docker / Cloud Run instance.

---

## 7b. Android Product Flavors, Distribution & In-App Updater

- **Gradle Product Flavors (`android/app/build.gradle.kts`)**:
  - **`direct` (GitHub Releases APK)**: Includes privacy-first `ImaCheckAccessibilityService` (`android:canTakeScreenshot="true"`, `android:canRetrieveWindowContent="false"` — hardware screenshot only; never inspects window text, passwords, or keystrokes), `ImaCheckTileService` (Quick Settings tile with 450 ms shade-dismiss RAM-only scan), and `TYPE_ACCESSIBILITY_OVERLAY` floating result pill for zero-popup screen inspection.
  - **`playStore` (Google Play Build)**: Contains **ZERO `AccessibilityService`**, relying exclusively on `MediaProjection`, CameraX, and Share Target (`ShareReceiveActivity`) to comply strictly with Google Play Accessibility policies.
- **Deterministic Signing Keystore (`android/app/imacheck-debug.keystore`)**: Committed deterministically for `directDebug` CI builds so GitHub Release APK upgrades install cleanly in place without `INSTALL_FAILED_UPDATE_INCOMPATIBLE`.
- **In-App Stable/Beta Updater & `/apps` Download Portal**:
  - Web PWA `/apps` route and cached `GET /api/releases/latest` endpoint surface GitHub Release artifacts (`ImaCheck-<tag>-android-debug.apk`, Chrome MV3 `.zip`, Firefox MV3 `.zip`).
  - Android checks `GET /api/releases/latest` (supporting Stable & Beta channels) and compares against `BuildConfig.VERSION_NAME` / `BuildConfig.VERSION_CODE` stamped by `.github/workflows/release.yml` (`-PimacheckVersionName`, `-PimacheckVersionCode`).

---

## 8. Modular Monorepo Split Guide (`git subtree split`)

ImaCheck maintains strict boundaries across `shared/`, `ml/`, `web/`, `extension/`, `android/`, and backend (`server.js`) so any component can be extracted into a standalone repository with full commit history preserved:

```bash
# Example 1: Extract ML training & evaluation pipeline into its own repo
git subtree split --prefix=ml -b split-ml
# Push to a new remote repository:
# git push git@github.com:Androtim/imacheck-ml.git split-ml:main

# Example 2: Extract Android app into its own repo
git subtree split --prefix=android -b split-android
# git push git@github.com:Androtim/imacheck-android.git split-android:main

# Example 3: Extract Chrome/Firefox extension into its own repo
git subtree split --prefix=extension -b split-extension
# git push git@github.com:Androtim/imacheck-extension.git split-extension:main

# Example 4: Extract shared contracts & taxonomies into a versioned package repo
git subtree split --prefix=shared -b split-shared
# git push git@github.com:Androtim/imacheck-shared.git split-shared:main
```

### Rules to Keep `git subtree split` Clean
1. Each module directory keeps its own dependency manifest (`ml/requirements.txt`, `web/package.json`, `extension/package.json`, `android/build.gradle.kts`).
2. Cross-module imports must only reference `shared/` via explicit sync/copy scripts or package dependency rather than deep relative paths into sibling app internals.
3. CI jobs in `.github/workflows/ci.yml` are already scoped per module directory.
