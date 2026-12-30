# ImaCheck Browser Extension — Reproducible Build & Store Submission Guide

This document provides exact, deterministic build instructions for **Mozilla Add-ons (AMO)** source-code review and **Chrome Web Store** permission/privacy verification.

---

## 1. Environment & Tooling Requirements

- **Runtime**: Node.js `>= 20.11.0` (tested on Node 20/22) or Bun `>= 1.1.0`
- **Dependencies**: Exact pinned versions in `package.json` (`esbuild@0.24.2`, `typescript@5.7.3`, `@types/chrome@0.0.287`)
- **Zero hidden codegen or network fetches during build**: Icons (`icons/icon-*.png`) are generated deterministically via pure Node `zlib` in `scripts/build.mjs`, and bundles are emitted unminified (`minify: false`) with no timestamps for transparent reviewer inspection.

---

## 2. Deterministic Build Steps (AMO Reviewer Verification)

From the `extension/` directory:

```bash
# 1. Install pinned dependencies cleanly
bun install --frozen-lockfile
# OR with npm:
# npm ci

# 2. Run strict TypeScript typecheck
bun run typecheck

# 3. Build BOTH Chromium MV3 (dist/chrome/) and Firefox Gecko MV3 (dist/firefox/)
bun run build:all
# OR separately:
# npm run build:chrome
# npm run build:firefox

# 4. Create deterministic ZIP archives with normalized timestamps and sorted entries
bun run pack:reproducible
```

### Verify Byte-for-Byte Reproducibility

```bash
sha256sum dist/firefox/*.js dist/firefox/*.html dist/firefox/*.css dist/firefox/manifest.json
# Clean & rebuild:
rm -rf dist/ && bun run build:all
sha256sum dist/firefox/*.js dist/firefox/*.html dist/firefox/*.css dist/firefox/manifest.json
```

All SHA-256 hashes must match identically across builds.

---

## 3. Firefox Gecko MV3 Manifest Details

`dist/firefox/manifest.json` includes:
- `browser_specific_settings.gecko.id`: `"imacheck@androtim.github.io"`
- `browser_specific_settings.gecko.strict_min_version`: `"128.0"`
- `browser_specific_settings.gecko.data_collection_permissions`:
  - `required`: `["none"]` (default **Local-first** mode sends zero data off-device)
  - `optional`: `["websiteContent"]` (only when user explicitly clicks **Deep Check** or opts into Auto Deep Check in Options)
- `background`: `{ "scripts": ["background.js"], "type": "module" }`

---

## 4. Chrome Web Store Permission Justifications

| Permission / Host | Plain-English Justification |
| :--- | :--- |
| `storage` | Stores user preferences locally (master toggle, per-site enable/disable overrides, default scan mode, model tier, custom Deep Check URL, and smart update banner state). |
| `alarms` | Schedules a lightweight background check every 12 hours for optional ONNX model manifest updates without keeping a background timer running. |
| `activeTab` | Reads the active tab's domain name when the user opens the popup so they can toggle ImaCheck on or off for that specific website. |
| `host_permissions` (`https://*/*`, `http://*/*`) | Enables inspecting visible feed images (`>= 140x140px`) across social feeds and websites, and allows the background service worker to fetch raw image bytes for local C2PA/PNG/XMP binary inspection when cross-origin canvas access is restricted by CORS. |

### Privacy Policy & GDPR Compliance Summary
- **Single Purpose**: Verify whether images displayed on web pages contain AI provenance metadata (C2PA, PNG generation chunks, XMP DigitalSourceType) or synthetic pixel signatures.
- **On-device mode never sends page images to any server.**
- **Remote Deep Check** is strictly opt-in (either per-image click with consent notice, or explicit opt-in toggle in Options) and supports pointing to the user's own self-hosted inference endpoint.
- **No analytics, no tracking cookies, no browsing history collection, no sale of user data.**
