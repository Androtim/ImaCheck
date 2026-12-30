# ImaCheck Android (Kotlin + Jetpack Compose)

Native Android app scaffold targeting **Android SDK 35** (`minSdk = 26`, tuned for modern flagships like Samsung Galaxy S25 with NNAPI/NPU acceleration as well as Android 8.0+ devices).

---

## Architecture & Play Store Compliance

- **No `AccessibilityService`**: Uses `FOREGROUND_SERVICE_MEDIA_PROJECTION` + `SYSTEM_ALERT_WINDOW` + `PACKAGE_USAGE_STATS` (app allowlist) with a **Prominent In-App Disclosure Modal** before requesting screen capture.
- **Stage-1 UI / Homescreen Gatekeeper**: Automatically skips launcher homescreens and system UI during continuous auto-scan to save battery and prevent false alerts.
- **Dual-Mode Floating Pill** (`FloatingOverlayService.kt`):
  - **Toggle-On Continuous Auto-Scan** across allowlisted social/browser apps.
  - **One-Tap Instant Scan** when paused.
  - Calibrated 4-state pill (`Verified AI`, `Likely AI XX%`, `Uncertain`, `Likely Real`) + tap-to-expand breakdown.
- **CameraX Live Scanner** (`CameraScanScreen.kt`):
  - Live viewfinder with draggable 4-corner quad overlay + `PerspectiveWarpProcessor` (`Matrix.setPolyToPoly`) and manual circle selector.
- **Local Provenance + EXIF/GPS Stripper** (`LocalProvenanceReader.kt`):
  - Zero-network inspection for C2PA JUMBF / `caBX`, PNG ComfyUI / A1111 / SD chunks, XMP `DigitalSourceType`, and EXIF tags.
  - Strips GPS coordinates and EXIF/XMP metadata before any optional community contribution.
- **Share Sheet Integration** (`ShareReceiveActivity.kt`):
  - Share any image from Gallery, Instagram, WhatsApp, or X directly to **Check with ImaCheck**.

---

## Opening in Android Studio & Dropping in `.onnx` Models

1. **Open Project**:
   - Launch **Android Studio (Ladybug / Meerkat or newer)**.
   - Select **Open** and choose `/home/antigravity/ImaCheck/android/`.
   - Let Gradle sync dependencies (`onnxruntime-android`, CameraX `1.4.1`, Jetpack Compose BOM `2024.12.01`).

2. **Add Exported ONNX Models (Optional — Forensic Fallback Works Out of the Box)**:
   - Create `app/src/main/assets/models/` if not already present.
   - Copy exported ONNX files from your `ml/` pipeline into:
     - `app/src/main/assets/models/imacheck_lite.onnx` (~12 MB)
     - `app/src/main/assets/models/imacheck_standard.onnx` (~32 MB)
   - If `.onnx` files are omitted, `OnnxDetectorEngine` automatically falls back to the built-in CPU forensic pixel scorer + local C2PA/PNG provenance reader.

3. **Build & Sideload Debug APK**:
   ```bash
   # From /home/antigravity/ImaCheck/android/
   ./gradlew assembleDebug
   adb install -r app/build/outputs/apk/debug/app-debug.apk
   ```
   Or click **Run ▶** in Android Studio with USB debugging enabled.
