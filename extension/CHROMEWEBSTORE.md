# Chrome Web Store Listing & Review Metadata — ImaCheck

## Listing Info
- **Extension Name**: ImaCheck — AI Image Verifier
- **Short Description**: Local-first AI image provenance (C2PA, PNG metadata, XMP) and on-device forensic verifier with unobtrusive corner pills.
- **Category**: Productivity / Tools
- **Default Language**: English

## Detailed Description (User-Facing)
ImaCheck helps you spot AI-generated and manipulated images as you browse Instagram, X, Reddit, YouTube, and the wider web—without sacrificing your privacy.

- **Local-First & Private**: On-device mode never sends page images to any server. All metadata checks and baseline pixel analysis run locally in your browser.
- **Zero-Dependency Provenance Inspection**: Detects C2PA Content Credentials (JUMBF / `caBX`), ComfyUI / Automatic1111 / Stable Diffusion PNG metadata chunks, and IPTC/XMP `DigitalSourceType`.
- **Calibrated 4-State Corner Pill**: Displays `Verified AI`, `Likely AI XX%`, `Uncertain`, or `Likely Real` cleanly in the corner of images (`>= 140x140px`) without altering page layouts.
- **Expandable Breakdown Card**: Click any pill to view Provenance vs. On-device ML scores, detected Media Type (`Photo`, `Screenshot/UI`, `Meme`, `3D/Game`), and an optional one-click Deep Check with explicit consent.
- **Self-Hostable Deep Check**: Configure your own Deep Check server URL in Options, or use Local-first mode completely offline.
- **Lite & Standard ONNX Model Tiers**: Works out of the box with the built-in forensic scorer and optionally downloads Lite (~12 MB) or Standard (~32 MB) ONNX weights.

## Privacy & Data Use Disclosure
- **Personally Identifiable Information**: Not collected.
- **Web History / Browsing Activity**: Not collected.
- **Website Content**: Processed locally in-browser by default. Only sent to the user's configured Deep Check URL if the user explicitly clicks "Deep Check" or enables Auto Deep Check consent in Settings.

## Packaging Exclusions
Before uploading to Chrome Web Store or AMO:
- Upload the contents of `dist/chrome/` (or `dist/releases/imacheck-chrome-v1.0.0.zip`) for CWS.
- Exclude `node_modules/`, `.git/`, `src/`, and `.md` docs from the store runtime ZIP (AMO accepts a separate source archive alongside `dist/firefox/`).
