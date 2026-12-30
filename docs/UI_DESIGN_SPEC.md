# ImaCheck — UI & Interaction Design Specification

**Document Owner:** UX Research Director  
**Status:** Authoritative Specification (v2.0)  
**Audience:** Frontend Builder (execute verbatim) & Independent Design Critic (grade screenshots strictly against Section 6)  
**Scope:** Web Application (`/`, `/contribute`, `/admin`, `/settings`, `/legal`), responsive from `390px` mobile to `1440px+` desktop, Light (default) and Dark themes.

---

## 0. Research Foundations & Creative Direction

ImaCheck is a **forensic instrument and editorial provenance reader**, not a consumer SaaS marketing landing page. Every visual and interaction decision in this specification is grounded in four real-world craft benchmarks:

1. **C2PA 2.2 User Experience Recommendations & Adobe Content Credentials Verify (`verify.contentauthenticity.org`)**:
   - **Strict Separation of Evidence Paths:** Cryptographic provenance (`C2PA` / Content Credentials) produces a *defined state* (`Valid · Trusted Signer`, `Present · Unverified`, `Tampered`, or `Absent`). Neural forensics produces a *probability*. **Never average or blend them into one opaque score.** Present them as parallel rows bound to the same SHA-256 file hash.
   - **Progressive Disclosure (L1 → L2 → L3):** L1 is a compact, non-obstructive indicator on/near the media; L2 is the scannable provenance summary (Signer, Claim Generator, Digital Source Type, Timestamp) inside the Dossier; L3 is the expandable assertion/ingredient/EXIF/hash breakdown.
   - **Calm Neutrality on Missing Provenance:** Screenshots and social-media recompression strip C2PA metadata routinely. Missing provenance MUST NEVER render in alarm red or lower trustworthiness on its own.
   - **Objective Language:** Distinguish *"Signed as AI-generated"* from *"Likely AI (probabilistic estimate)"* and avoid value judgments.
2. **Leica / Halide Optical Camera Instrumentation**:
   - Unobstructed dark proofing surfaces and optical viewfinders so media colors are judged neutrally without white-glare bias.
   - Etched tabular monospace readouts (`JetBrains Mono`, `tabular-nums`) for all measurements, timestamps, hashes, and probabilities.
   - High-contrast dark scrims over live camera video so controls maintain `>= 7:1` contrast over any bright or dark subject.
3. **Swiss Editorial Print & Archival Lab Grid**:
   - Warm archival paper canvas (`#F6F5F0`) paired with carbon ink (`#151513`), `2px` structural section rules, and `1px` hairline row dividers instead of soft-shadow rounded card stacks.
   - Flush-left typographic hierarchy carrying the layout; chromatic ink reserved strictly for calibrated forensic verdicts and active state focus.
4. **Rauno Freiberg / Linear / Teenage Engineering Precision Craft**:
   - Flat elevation (`0px` ambient card shadows), tight structural geometry (`2px`–`6px` radii), and crisp mechanical transitions (`120ms`–`160ms`, zero gratuitous bounce).
   - **Fitts's Law & Touch Ergonomics:** Minimum `44×44px` touch hit targets for all mobile actions, crop handles, and scrubbers.
   - **Touch Content Visibility:** Offset magnification loupe above active finger drags during 4-corner/lasso cropping so the thumb never occludes the corner being aligned.
   - **Interruptible Video Scrubbing:** Dragging the video forensic timeline continues tracking smoothly even if the pointer drifts vertically away from the scrubber rail.

---

## 1. Visual Identity & Anti-AI-Slop Rules (Hard Bans)

The Frontend Builder MUST obey every ban below. A single violation triggers an **automatic Design Critic fail**.

### 1.1 Explicitly Banned "AI Slop" Patterns (2025–2026 Tells)
| # | Banned Pattern | Why It Is Banned | Required Replacement |
|---|---|---|---|
| 1 | **`Sparkles` icons (`lucide-react` `Sparkles`, `✦`, `✨`), cartoon brains, robots, glowing orbs, or `Zap` bolts** | Universal signature of machine-generated AI sites; undermines forensic credibility. | Plain geometric instrument icons (`1.5px` stroke, e.g. `Crosshair`, `Scan`, `FileCheck`, `Sliders`, `Camera`, `Film`) or clean typography with no icon. **Remove every `Sparkles` import from the entire codebase.** |
| 2 | **Neon cyan (`#22d3ee`, `#06b6d4`), electric purple/indigo (`#7170ff`, `#a855f7`), or glowing gradients/blobs** | Cliché dark-mode AI template styling; distracts from media color accuracy. | Monochrome archival paper / matte charcoal base with restrained print-grade vermilion, ochre, and pine used *only* for semantic verdicts. |
| 3 | **Default Tailwind `slate` (`#0f172a`, `#475569`, `#94a3b8`) and `sky` (`#0284c7`, `#0369a1`) palettes** | Immediately identifiable default LLM stylesheet. | Exact warm archival stone/ink light tokens and matte instrument charcoal dark tokens in Section 2. |
| 4 | **Nested card-inside-card-inside-card soup** | Visual clutter, wasted mobile width, muddy hierarchy. | Maximum **1 surface container depth** (`--surface` on `--bg`). All internal grouping uses `1px solid var(--border)` hairlines or `2px solid var(--rule-ink)` section rules. |
| 5 | **Headline "biscuit" eyebrow pills** (e.g., rounded pill `Local-First AI Forensics` above H1) | Pure marketing filler that pushes the tool below the fold. | Direct flush-left `Newsreader` H1 + concise 1-line body subtitle. |
| 6 | **Decorative 3-card feature rows or Bento icon grids** | Empty marketing chrome before the actual tool. | Inspector opens directly onto the working Dropzone + 3 real clickable forensic test specimens. |
| 7 | **Gradient text fills (`background-clip: text`)** on headings or percentages | Low-legibility gimmick that harms numeric scanning. | Solid carbon ink (`--text`) or solid semantic verdict ink (`--verdict-*`). |
| 8 | **Pillow radii (`16px`–`24px` cards) & heavy soft drop shadows (`0 10px 30px`)** | Generic "vibecoded" rounded-card look. | Sharp structural radii (`2px`, `4px`, `6px`) and flat `1px` hairlines (`box-shadow: none` on all inline panels). |
| 9 | **Glassmorphism (`backdrop-filter: blur`) on normal cards/headers** | Muddy contrast on light archival paper. | Permitted **ONLY** on floating high-contrast scrim controls overlaid directly on live camera video. |
| 10 | **Hover bounce / `translateY(-2px)` card lifts** | Distracting, cheap micro-motion. | Crisp `140ms` border-color or paper-to-ink inversion transitions only. |
| 11 | **Repetitive privacy nagging banners** | Repeating "100% private, zero tracking, stays on your device!" on every card/section signals insecurity and bloats UI. | State local-first behavior calmly once in the Inspector subhead, once in Settings, and formally in `/legal`. |
| 12 | **Empty ML jargon walls on idle state** | Showing blank/zeroed "ONNX tensor / cosine head / logit" widgets before any file is loaded confuses users. | On idle `/`, show only the Dropzone, 3 clickable test specimens, and (if signed in & non-empty) Recent Inspections. |

---

## 2. Exact Design Tokens (CSS Custom Properties)

Replace the entire token block in `web/src/styles/app.css` verbatim. **Light Mode is the default** (`:root` / `data-theme="light"`). Dark Mode activates via `data-theme="dark"` (or `prefers-color-scheme: dark` when preference is `system`).

### 2.1 Google Fonts Loading (`web/index.html`)
Load these three families with `display=swap` and `preconnect`:
```html
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link
  href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap"
  rel="stylesheet"
/>
```

### 2.2 Complete CSS Custom Properties
```css
:root,
[data-theme='light'] {
  color-scheme: light;

  /* Surfaces — Warm Archival Paper */
  --bg: #F6F5F0;
  --surface: #FFFFFF;
  --surface-subtle: #ECEAE2;
  --surface-hover: #E4E1D6;
  --proofing-mat: #1A1A18;          /* Neutral dark mat behind inspected images/videos */

  /* Hairlines & Structural Rules */
  --border: #DDD9CE;
  --border-strong: #C2BDB0;
  --rule-ink: #151513;

  /* Ink Hierarchy (All >= 4.5:1 WCAG AA on --bg and --surface) */
  --text: #151513;
  --text-secondary: #5E5B53;
  --text-muted: #6C685F;            /* 5.0:1 on #F6F5F0, 5.5:1 on #FFFFFF */

  /* Primary Interactive Ink (Swiss Print Inversion — zero electric blue buttons) */
  --action-bg: #151513;
  --action-bg-hover: #2C2B27;
  --action-text: #F6F5F0;
  --focus-ring: #151513;
  --link-ink: #151513;
  --link-underline: #A9A496;

  /* Print-Grade Calibrated Verdict Palette (Light) */
  --verdict-ai: #B83320;            /* Vermilion — VERIFIED_AI & LIKELY_AI */
  --verdict-ai-bg: #FAF0EE;
  --verdict-ai-border: #E5C1BA;

  --verdict-uncertain: #A16207;     /* Ochre — UNCERTAIN */
  --verdict-uncertain-bg: #FBF7EB;
  --verdict-uncertain-border: #E4D19E;

  --verdict-real: #1B6B46;          /* Pine — LIKELY_REAL */
  --verdict-real-bg: #EEF6F1;
  --verdict-real-border: #B8D9C7;

  /* Status Aliases */
  --danger: #B83320;
  --danger-bg: #FAF0EE;
  --warning: #A16207;
  --warning-bg: #FBF7EB;
  --success: #1B6B46;
  --success-bg: #EEF6F1;

  /* Camera Viewfinder Scrim (Always high-contrast optical dark) */
  --scrim-bg: rgba(17, 17, 16, 0.84);
  --scrim-border: rgba(242, 240, 234, 0.18);
  --scrim-text: #F2F0EA;
  --scrim-muted: #B8B4AA;

  /* Typography */
  --font-serif: 'Newsreader', Georgia, 'Times New Roman', serif;
  --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

  /* Strict Geometric Radii (Never >= 12px on cards/buttons) */
  --radius-xs: 2px;                 /* Stamps, inline code, timeline ticks */
  --radius-sm: 4px;                 /* Buttons, inputs, segmented controls, badges */
  --radius-md: 6px;                 /* Main canvas frame, dossier panel, modal */

  /* Elevation — Flat by Default */
  --shadow-none: none;
  --shadow-overlay: 0 8px 24px rgba(21, 21, 19, 0.14);

  /* Spacing Scale (Strict 4px/8px Grid) */
  --space-1: 4px;
  --space-2: 8px;
  --space-3: 12px;
  --space-4: 16px;
  --space-5: 20px;
  --space-6: 24px;
  --space-8: 32px;
  --space-10: 40px;
  --space-12: 48px;

  /* Motion */
  --dur-fast: 120ms;
  --dur-base: 160ms;
  --ease-crisp: cubic-bezier(0.2, 0, 0, 1);

  /* Layout Metrics */
  --header-h-desktop: 56px;
  --header-h-mobile: 52px;
  --mobile-nav-h: 56px;
  --container-max: 1240px;
  --reading-max: 760px;

  accent-color: var(--text);
}

[data-theme='dark'] {
  color-scheme: dark;

  /* Surfaces — Matte Instrument Charcoal */
  --bg: #111110;
  --surface: #181816;
  --surface-subtle: #20201D;
  --surface-hover: #282723;
  --proofing-mat: #0B0B0A;

  /* Hairlines & Structural Rules */
  --border: #282723;
  --border-strong: #3C3A34;
  --rule-ink: #F2F0EA;

  /* Ink Hierarchy (All >= 4.5:1 WCAG AA on --bg and --surface) */
  --text: #F2F0EA;
  --text-secondary: #A9A59B;
  --text-muted: #8C887E;            /* 5.2:1 on #181816, 5.7:1 on #111110 */

  /* Primary Interactive Ink */
  --action-bg: #F2F0EA;
  --action-bg-hover: #DCD9D0;
  --action-text: #111110;
  --focus-ring: #F2F0EA;
  --link-ink: #F2F0EA;
  --link-underline: #6B6860;

  /* Print-Grade Calibrated Verdict Palette (Dark — Luminous, Non-Neon) */
  --verdict-ai: #EE7664;
  --verdict-ai-bg: #291816;
  --verdict-ai-border: #592C26;

  --verdict-uncertain: #E4B44C;
  --verdict-uncertain-bg: #262013;
  --verdict-uncertain-border: #52421F;

  --verdict-real: #5BC492;
  --verdict-real-bg: #13251D;
  --verdict-real-border: #254F3B;

  --danger: #EE7664;
  --danger-bg: #291816;
  --warning: #E4B44C;
  --warning-bg: #262013;
  --success: #5BC492;
  --success-bg: #13251D;

  --shadow-overlay: 0 12px 32px rgba(0, 0, 0, 0.55);
}
```

### 2.3 Typographic Scale & Numeric Discipline
| Role | Font Family | Size (Desktop / Mobile) | Weight | Line-Height | Tracking | Usage Rule |
|---|---|---|---|---|---|---|
| **Page Title (H1)** | `--font-serif` | `34px` / `26px` | `500` | `1.12` | `-0.02em` | Flush-left. One per route. Never gradient-filled. |
| **Section Heading (H2)** | `--font-serif` | `22px` / `19px` | `500` | `1.22` | `-0.015em` | Paired with `2px solid var(--rule-ink)` top rule on major editorial blocks. |
| **Panel Subhead (H3)** | `--font-sans` | `15px` / `14px` | `600` | `1.35` | `-0.005em` | Dossier rows, settings rails, table headers. |
| **Body Prose** | `--font-sans` | `15px` / `14.5px` | `400` | `1.58` | `0` | Legal view uses `15.5px` / `1.68` line-height. |
| **Secondary / Helper** | `--font-sans` | `13px` / `13px` | `400` | `1.48` | `0` | Uses `--text-secondary`. |
| **Editorial Lede / Caption** | `--font-serif` italic | `14px` / `13.5px` | `400` | `1.45` | `0` | Used sparingly for specimen notes or legal dates. |
| **Instrument Label** | `--font-mono` | `11px` / `11px` | `500` | `1.2` | `+0.08em` | Uppercase section indices (`01 · PROVENANCE`, `TRY A SAMPLE`). |
| **Forensic Metric** | `--font-mono` | `30px` / `26px` | `600` | `1.0` | `-0.02em` | `font-variant-numeric: tabular-nums;` mandatory on all percentages, hashes, timecodes, counts, quotas. |

---

## 3. Information Architecture & URL Routing

Replace React state-only tab switching with real browser URL routing (`window.history.pushState` + `popstate` listener, with `server.js` serving `index.html` for all five routes).

### 3.1 Canonical Route Table
| Path | Label | Access | Purpose |
|---|---|---|---|
| `/` | `Inspector` | Public | Image, Video, Paste, and Live Camera forensic workbench + 3 real clickable specimens. |
| `/contribute` | `Contribute` | Public (actions require sign-in) | Trust-tier explainer, contributor application, EXIF-stripped specimen upload, user submission log. |
| `/admin` | `Admin` | Role-gated (`profile?.role === 'admin'`) | Hidden from nav for non-admins. Submission review queue, Approve / Deny & Unlearn, contributor analytics & rate-limit/ban controls. Direct URL visit by non-admin shows a clean `403 — Restricted Access` editorial plate. |
| `/settings` | `Settings` | Public (GDPR actions disabled when signed out) | Theme selector, scan policy, Model Manager (`Lite` vs `Standard`), Custom Self-Hosted Server URL, GDPR Export & Delete. |
| `/legal` | `Legal` | Public | Cleanly separated reading hub: Privacy Policy (GDPR/CNIL), EU AI Act Model Card, complete French *Mentions légales*, `ComplexDataLab/OpenFake` `CC-BY-NC-4.0` attribution, Terms. |

### 3.2 Responsive 1-Row Top Header Specification
- **Desktop (`>= 768px`):**
  - Single horizontal row, **exact height `56px`**, sticky `top: 0`, `background: var(--bg)`, `border-bottom: 1px solid var(--border)`.
  - Inner container: `max-width: var(--container-max); margin: 0 auto; padding: 0 24px; display: flex; align-items: center; justify-content: space-between; gap: 20px;`.
  - **Left Zone:** Crisp geometric aperture SVG mark (`20×20px`, monochrome ink) + wordmark `ImaCheck` in `Newsreader` `19px` weight `500` (`letter-spacing: -0.02em`). **Remove the subtitle tagline (`Local-First Forensic Inspector`) from the header** so the bar stays uncluttered.
  - **Center-Left Nav (`<nav aria-label="Primary">`):** Horizontal text-only links (`Inspector`, `Contribute`, [`Admin`], `Settings`, `Legal`) in `Plus Jakarta Sans` `14px` weight `500`. **NO icons next to desktop nav text, NO pill backgrounds.** Active route uses `--text` ink and a crisp `2px solid var(--rule-ink)` bottom bar aligned flush to the header bottom border. Inactive links use `--text-secondary`, transitioning to `--text` in `120ms`.
  - **Right Utility Zone (`gap: 10px`):**
    1. Minimal connectivity readout: `6px` status dot (`--verdict-real` online / `--text-muted` offline) + `Online` or `Offline` in `JetBrains Mono` `11px` uppercase. (No heavy rounded pill border.)
    2. Theme toggle button (`32×32px`, `border: 1px solid var(--border)`, `border-radius: 4px`, crisp `Sun`/`Moon` `15px` icon).
    3. Auth control:
       - Signed out: Compact `Sign in` button (`height: 32px; padding: 0 12px; font-size: 13px; background: var(--action-bg); color: var(--action-text); border-radius: 4px`). **Never write "Sign in with Google" in the top bar** — keep it compact (`Sign in`) to prevent width bloat.
       - Signed in: Truncated display name / email (`max-width: 120px`, `12px` mono) + compact `Sign out` ghost button (`height: 32px`).

- **Mobile (`390px` viewport — `< 768px`):**
  - **Top Header Height: strictly `<= 52px` (`height: 52px`)**, `padding: 0 12px`, `overflow-x: clip`.
  - **Guaranteed ZERO Horizontal Overflow:** `document.documentElement.scrollWidth <= window.innerWidth` (`<= 390px`) across every route.
  - Top bar displays ONLY:
    - Left: `18×18px` brand mark + `ImaCheck` (`17px` Newsreader) + subtle `6px` online/offline dot immediately beside the wordmark (with `aria-label`).
    - Right: `34×34px` Theme toggle + compact `Sign in` (`height: 34px; padding: 0 10px; font-size: 12.5px`) or compact user initial chip + `Sign out` icon button (`34×34px`).
  - **Bottom Tab Bar (`<nav aria-label="Mobile navigation">`):** Fixed `bottom: 0; left: 0; right: 0;`, `height: calc(56px + env(safe-area-inset-bottom))`, `background: var(--surface)`, `border-top: 1px solid var(--border)`, `z-index: 40`.
    - Equal-width grid (`grid-template-columns: repeat(N, minmax(0, 1fr))` where `N = 4` or `5` if admin).
    - Each tab has `min-height: 48px`, `16px` crisp geometric icon (`1.5px` stroke) stacked over `10.5px` label (`Inspector`, `Contribute`, [`Admin`], `Settings`, `Legal`), active state marked by a `2px solid var(--rule-ink)` top rule and `--text` ink (inactive `--text-muted`).

---

## 4. Screen-by-Screen UX & Placement Blueprint

### 4.1 Inspector (`/`)

#### A. Idle State (Before Media Loaded)
Layout: Focused single column (`max-width: 920px; margin: 0 auto; padding: 32px 24px 48px` desktop; `padding: 20px 14px 80px` mobile).

1. **Compact Editorial Masthead (Flush-Left):**
   - H1 (`Newsreader`, `34px` desktop / `26px` mobile): `Inspect image & video authenticity.`
   - 1-line subtitle (`--text-secondary`, `14.5px`, max `62ch`): `Cryptographic C2PA credentials and on-device neural forensics. Media stays in your browser unless you opt into Deep Check.`
   - **Zero eyebrow pills, zero decorative counters, zero feature cards.**
2. **Input Mode Bar (Inline above Dropzone):**
   - Clean 2-tab hairline switcher (`border-bottom: 1px solid var(--border)`, `gap: 20px`):
     - `Upload / Paste` (active by default — accepts both Images & Videos!)
     - `Live Camera`
   - Right-aligned on desktop (wrapping cleanly below on mobile): concise keyboard hint `⌘V / Ctrl+V to paste` in `11.5px` `JetBrains Mono` `--text-muted`.
3. **Breathing Forensic Dropzone (`Upload / Paste` mode):**
   - Single flat surface (`background: var(--surface); border: 1px dashed var(--border-strong); border-radius: 6px; padding: 40px 24px` desktop / `28px 16px` mobile).
   - Drag-over state: `border-style: solid; border-color: var(--rule-ink); background: var(--surface-subtle);` (no neon glow!).
   - Centered optical reticle icon (`24px`, `1.5px` stroke, `--text-secondary`).
   - Direct primary instruction (`15px` weight `500`): `Drop an image or video here to inspect`
   - Action row (`gap: 10px`, centered):
     - Primary button (`--action-bg`): `Select File` (`accept="image/jpeg,image/png,image/webp,image/avif,video/mp4,video/webm,video/quicktime"`)
     - Secondary hairline button (`border: 1px solid var(--border-strong)`): `Paste from Clipboard`
   - Supported format ledger (`JetBrains Mono`, `11.5px`, `--text-muted`, `margin-top: 16px`):
     `IMAGES: JPEG · PNG · WebP · AVIF   |   VIDEO: MP4 · WebM · MOV`
4. **Three Clickable Real Test Specimens (`margin-top: 28px`):**
   - Section label (`11px` uppercase `JetBrains Mono`, `letter-spacing: 0.08em`, `--text-muted`, `margin-bottom: 10px`): `TEST SPECIMENS — CLICK TO RUN REAL LOCAL INSPECTION`
   - 3-column grid on desktop (`grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px;`), 1-column compact horizontal rows on mobile (`390px`).
   - Each specimen button (`background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 10px; text-align: left;`) hovers to `border-color: var(--rule-ink)`:
     1. **Specimen 01 — C2PA Verified AI** (`tag: C2PA · AI`): Real bundled image with an embedded valid C2PA generative-AI manifest. Demonstrates `VERIFIED AI` cryptographic badge + L2/L3 provenance disclosure.
     2. **Specimen 02 — Real Photograph** (`tag: PHOTO · EXIF`): Real bundled natural camera photograph with intact EXIF metadata. Demonstrates `LIKELY REAL` + camera metadata row.
     3. **Specimen 03 — UI / Meme Graphic** (`tag: UI / MEME`): Real bundled screenshot/meme graphic with overlaid text. Demonstrates the Media Type caveat (`Screenshot / Meme`) and honest probabilistic uncertainty.
   - Each item renders a real `16:10` specimen thumbnail (`object-fit: cover; border-radius: 2px; border: 1px solid var(--border)`), crisp title (`13.5px` weight `600`), mono tag (`11px`), and 1-line description (`12px` `--text-secondary`).
5. **Recent Saved Inspections (Signed-In Only, Non-Empty Only):**
   - If `user && history.length > 0`, render below a `2px solid var(--rule-ink)` top rule: compact Swiss index table (`Date` mono | `Verdict` stamp | `Score` mono | `Media Type` | `Delete` icon button). **Do NOT render an empty-state placeholder box when logged out or empty.**

#### B. Active State — Image Inspection Workbench
Layout: Asymmetric 2-column desktop workbench (`max-width: var(--container-max); grid-template-columns: minmax(0, 1.32fr) minmax(370px, 1fr); gap: 24px; align-items: start;`). Below `960px`, stacks cleanly in 1 column (Media Proofing Stage on top, Forensic Dossier directly beneath).

**Left Column — Interactive Proofing Canvas:**
- Flat frame (`background: var(--surface); border: 1px solid var(--border); border-radius: 6px; overflow: hidden;`).
- **Top Metadata Bar (`height: 40px; padding: 0 12px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between;`):**
  - Left: filename (`13px` weight `500`, `text-overflow: ellipsis`) + dimensions & file size in `JetBrains Mono` `11.5px` `--text-muted` (e.g., `1600×1066 · 412 KB`).
  - Right: `1:1 / Fit` zoom button (`28px` height) + `New Scan` hairline button (`28px` height).
- **Dark Proofing Mat (`background: var(--proofing-mat); min-height: 360px; max-height: 68vh; display: grid; place-items: center; position: relative;`):**
  - Inspected image rendered crisp (`object-fit: contain`, zero rounded corners on the specimen itself so pixel edges remain intact).
  - **C2PA L1 Indicator (Conditional):** Rendered ONLY when C2PA credentials are detected. Positioned top-right (`top: 12px; right: 12px`), compact dark scrim stamp (`cr` / `Content Credentials · Signed`) that scrolls to / expands the L2/L3 Provenance row on click.
  - While analyzing: sleek `2px` hairline indeterminate progress rule across the top edge of the proofing mat + mono status label (`Extracting provenance & running ONNX…`) — **NO giant spinning neon rings.**

**Right Column — Forensic Dossier (`1` flat panel, hairline-divided rows, ZERO nested cards):**
Container: `background: var(--surface); border: 1px solid var(--border); border-radius: 6px; overflow: hidden;`. Every internal section is separated strictly by `border-top: 1px solid var(--border); padding: 16px 20px;`.

1. **Row 01 — Calibrated Verdict Band (4-State):**
   - Subtle semantic tint background (`--verdict-ai-bg` / `--verdict-uncertain-bg` / `--verdict-real-bg`) with a `4px` solid left edge accent (`--verdict-*`).
   - Top flex row (`align-items: baseline; justify-content: space-between; gap: 12px`):
     - Left: Crisp `2px`-radius **Verdict Stamp** (`JetBrains Mono`, `11.5px` uppercase, weight `600`, tracked `+0.06em`):
       - `VERIFIED AI` (solid `--verdict-ai` fill, light text — cryptographic proof!)
       - `LIKELY AI` (outlined `1px solid var(--verdict-ai-border)`, `--verdict-ai` text)
       - `UNCERTAIN` (outlined `1px solid var(--verdict-uncertain-border)`, `--verdict-uncertain` text)
       - `LIKELY REAL` (outlined `1px solid var(--verdict-real-border)`, `--verdict-real` text)
     - Right: **Monospace Readout** (`30px` `JetBrains Mono` `600`, `tabular-nums`, colored in `--verdict-*`):
       - For `VERIFIED_AI`: `C2PA` (with `11px` sub-label `Signed AI origin`) or `99%` if showing model score below.
       - For `LIKELY_AI` / `UNCERTAIN`: e.g. `87%` + `11px` label `AI likelihood`.
       - For `LIKELY_REAL`: e.g. `92%` + `11px` label `Real likelihood`.
   - Bottom 1-line plain-language interpretation (`13.5px`, `--text`, `margin-top: 8px`).
2. **Row 02 — Provenance & C2PA (L2 Summary + Expandable L3):**
   - Section index header: `01 · PROVENANCE & CONTENT CREDENTIALS` (`11px` mono uppercase `--text-muted`) + right-aligned defined status label (`Valid · Trusted Signer` in `--verdict-real` or `--verdict-ai` depending on assertion; `Absent` in neutral `--text-secondary` — NEVER red!).
   - **L2 Key-Value Grid** (2-column hairline definition list, `13px`): `Signer`, `Generator / Tool`, `Digital Source`, `Signed Timestamp`. When absent, displays calm 1-line note: *"No embedded C2PA manifest found. Screenshots and social platforms commonly strip metadata."*
   - **L3 Expandable Disclosure (`<details>`):** Toggle label `Inspect full metadata, EXIF & SHA-256` (`12.5px` `--text-secondary`). Reveals raw assertions, EXIF camera make/model/software, and full `SHA-256` hash in `JetBrains Mono` `11.5px` with a one-click `Copy` button.
3. **Row 03 — Neural Forensics (Local ONNX vs Online Head):**
   - Section index header: `02 · NEURAL ANALYSIS` (`11px` mono uppercase `--text-muted`).
   - **Sub-row A — Local ONNX Backbone:** Label (`Local ONNX · Lite v1.0.0`), tabular percentage (`84% AI`), latency (`42 ms`), and a flat `4px` horizontal hairline meter (`background: var(--surface-subtle)`, filled bar in neutral ink or verdict color — zero glow).
   - **Sub-row B — Online Analytic Head (Deep Check):**
     - Before Deep Check: Label (`Online Deep Check`), status `Not run — local result only` in `--text-muted`.
     - After Deep Check: Label (`Online Ensemble Head · v…`), tabular percentage, agreement tag (`Agrees with local` / `Refined score`), latency (`ms`), and matching `4px` meter bar.
   - **Evidence Discrepancy Guard (Conditional):** If valid C2PA camera provenance contradicts a high neural AI score (or vice versa), show a calm ochre hairline callout (`border-left: 3px solid var(--verdict-uncertain)`): *"Evidence conflict: Cryptographic provenance and pixel heuristics disagree. Review full L3 metadata before concluding."*
4. **Row 04 — Media Type & Calibration Caveat:**
   - Section index header: `03 · MEDIA CLASSIFICATION & LIMITATIONS` (`11px` mono uppercase `--text-muted`).
   - Inline mono tag for detected class (`Photograph`, `Screenshot / UI`, `Meme / Text Overlay`, `Photo of Screen`, `Digital Art`, `Video Frame`) + concise 1-sentence domain caveat explaining accuracy bounds (e.g., for UI/Meme: *"Rendered UI chrome and overlaid text can confound neural classifiers; interpret probabilistic scores conservatively."*).
5. **Row 05 — Forensic Actions:**
   - Primary row (`display: flex; flex-wrap: wrap; gap: 8px;`):
     - **Run Deep Check** (`--action-bg` button, shows quota in mono e.g. `Deep Check (8/10)` or `Deep Check Complete ✓` once run; disabled with tooltip if offline).
     - **Check on synthid.com ↗** (hairline secondary button opening `https://synthid.com` in `target="_blank" rel="noopener noreferrer"` for Google SynthID watermark verification).
   - Secondary utility links (`margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;`):
     - `Save to History` (changes to `Saved ✓` once persisted; prompts sign-in if logged out)
     - `Report / Contribute Sample →` (navigates to `/contribute` with current specimen pre-staged).

#### C. Active State — Video Inspection & Interactive Keyframe Timeline
When an `MP4`, `WebM`, or `MOV` file is dropped/selected:
- **Left Column — Video Proofing Player + Forensic Timeline Scrubber:**
  1. `<video>` canvas inside `--proofing-mat` (`aspect-ratio: 16 / 9; max-height: 54vh`) with clean Play/Pause (`Space`), `-1 frame` / `+1 frame` step buttons, and live `JetBrains Mono` timecode (`00:04.20 / 00:18.50`).
  2. **Per-Frame Forensic Timeline Scrubber (`padding: 12px 16px; border-top: 1px solid var(--border); background: var(--surface);`):**
     - Interactive timeline bar (`height: 44px` hit target, `100%` width, `touch-action: none` so scrubbing works on mobile without page scroll):
       - Renders sampled keyframes as vertical `4px`-wide histogram/tick bars scaled in height by AI probability (`0%`–`100%`) and colored in print-grade verdict ink (`--verdict-ai`, `--verdict-uncertain`, `--verdict-real`).
       - Active playhead is a crisp `2px` `--rule-ink` vertical line with a top triangular notch; supports pointer capture (`setPointerCapture`) so dragging off the track vertically never cancels the scrub.
       - Hover/drag tooltip shows `00:06.4 · 91% AI` in `JetBrains Mono`.
     - **Keyframe Filmstrip Strip** directly below the scrubber (`display: flex; gap: 6px; overflow-x: auto; padding-bottom: 4px;`):
       - Displays extracted keyframe thumbnails (`72×42px`, `border-radius: 2px`) with bottom mono overlay (`00:02.0` + `88%`) and a `2px` bottom semantic color bar.
       - Active/selected keyframe gets a `2px solid var(--rule-ink)` outline; clicking seeks `<video>` to that timestamp and updates the Dossier's **Selected Frame** readout.
- **Right Column — Video Forensic Dossier:**
  - Row 01 Verdict reflects **Aggregate Video Verdict** (e.g., `LIKELY AI · 89% peak`) with summary subtitle (`Peak 89% at 00:06.4 · Median 74% · 7 of 12 keyframes flagged`).
  - Adds a dedicated hairline **Selected Frame Readout** (`Frame #04 @ 00:06.4 · Local ONNX 89% · Media: Video Frame`) that dynamically tracks scrubbing, plus all standard Provenance (container C2PA/metadata), Neural, Caveat, and Action rows.

#### D. Active State — Live Camera & Interactive Crop Ergonomics
When `Live Camera` tab is active:
- **Optical Viewfinder Frame (`background: #0B0B0A; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; position: relative;`):**
  - Unobstructed live camera `<video>` (`aspect-ratio: 4 / 3` desktop, `aspect-ratio: 3 / 4` mobile `390px`, `max-height: 70dvh`).
  - **Top High-Contrast Scrim Bar** (`position: absolute; top: 0; inset-inline: 0; height: 48px; background: var(--scrim-bg); backdrop-filter: blur(8px); border-bottom: 1px solid var(--scrim-border); color: var(--scrim-text);`):
    - Left: `Auto-Frame` status toggle button (`Screen Lock: ON` / `OFF` in `11.5px` mono; when locked on a screen, draws crisp `2px` optical corner brackets around the detected rectangle).
    - Right: `Flip` camera button (`min-width: 44px; min-height: 36px; color: var(--scrim-text)` with `FlipHorizontal2` icon + `Flip` label) and `Cancel` button.
  - **Bottom High-Contrast Shutter Bar** (`position: absolute; bottom: 0; inset-inline: 0; height: 76px; background: var(--scrim-bg); backdrop-filter: blur(8px); border-top: 1px solid var(--scrim-border);`):
    - Centered Leica-style **Shutter Button**: `56×56px` circular outer ring (`2px solid #F2F0EA`) with `44×44px` tactile inner white disc (`transform: scale(0.92)` on `:active`, `100ms`).
    - Left/Right helper labels in `--scrim-muted` `11px` mono (`PHOTO-OF-SCREEN MODE`).
- **Frozen Capture & Precision Crop Stage:**
  - Dimmed mask (`rgba(11, 11, 10, 0.58)`) outside the active crop shape (`4-Corner` perspective quad, `Circle`, or freehand `Lasso`).
  - **Crop Handles:** `14px` visual crosshair ring (`2px` `#F2F0EA` stroke with `1px` `#111110` outer halo for visibility over white OR black pixels) wrapped in an invisible `44×44px` touch target.
  - **Touch Content Visibility Loupe:** While actively dragging a `4-Corner` handle or drawing `Lasso` on touch/pointer devices, render a `76×76px` circular `2×` magnified canvas loupe positioned `68px` directly above the active pointer (`border: 2px solid #F2F0EA; box-shadow: 0 4px 16px rgba(0,0,0,0.5)`) with a central `1px` crosshair reticle.
  - **Bottom High-Contrast Crop Toolbar (`background: var(--scrim-bg); color: var(--scrim-text);`):**
    - Segmented crop-mode buttons (`4-Corner` | `Circle` | `Lasso`), each `min-height: 38px`, active item inverted (`background: #F2F0EA; color: #111110`).
    - Action buttons: `Retake` (ghost light text) + `Inspect Crop` (primary high-contrast `#F2F0EA` button with `#111110` ink).

---

### 4.2 Contribute (`/contribute`)

Layout: `max-width: 1020px; margin: 0 auto; padding: 32px 24px 56px` desktop (`20px 14px 80px` mobile).

1. **Editorial Header:**
   - H1 (`Newsreader`): `Contribute verified specimens.`
   - Subtitle (`--text-secondary`): `Help calibrate ImaCheck against emerging image and video generators. All uploads are stripped of EXIF and GPS metadata locally before leaving your device.`
2. **Side-by-Side Trust Tier Specification (`2` columns on desktop `>= 720px`, stacked on mobile):**
   - Rendered as a single hairline-framed 2-column ledger (`background: var(--surface); border: 1px solid var(--border); border-radius: 6px;`) separated down the middle by `1px solid var(--border)` — **NOT colorful SaaS pricing cards!**
   - **Left Column — `TIER 01 · TRUSTED CONTRIBUTOR` (`Moderated Queue`):**
     - Current-tier indicator stamp ONLY if user holds this role (`Your Tier`).
     - Concise 3-line bullet specification: Submit EXIF-stripped labeled specimens → Reviewed by a human admin → Merged into the online analytic head upon approval.
     - Mono metadata line: `Quota: 20/day · Moderation: Required`
   - **Right Column — `TIER 02 · CORE AUTO-TRUSTED` (`Instant Layer + Audit`):**
     - Current-tier indicator stamp ONLY if user holds this role (`Your Tier`).
     - Concise 3-line bullet specification: Granted to vetted domain experts → Specimens immediately update the live online analytic head → Every update is audit-logged and supports exact one-click unlearning.
     - Mono metadata line: `Quota: High · Moderation: Post-hoc Audit & Unlearn`
3. **Single Auth Gate (Signed-Out State — ZERO Duplicate Sign-In Buttons!):**
   - When `user === null`: Render **exactly ONE** clean editorial gate row below the tier ledger (`background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 20px 24px; display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;`):
     - Text: *"Sign in to apply for Trusted Contributor access or submit verified specimens."*
     - Single button (`--action-bg`): `Sign in with Google`
   - **Rule:** Do NOT also render disabled duplicate Sign-In buttons in empty application/submission cards below it!
4. **Role-Aware Workspace (Signed-In State):**
   - **Standard Member (`role === 'user'`):**
     - If no pending application: Clean single-column **Contributor Application Form** (`border-top: 2px solid var(--rule-ink); padding-top: 20px`): Display Name, Verification Background / Motivation textarea, Submit Application button.
     - If application pending: Quiet status strip (`PENDING REVIEW` ochre stamp + submitted timestamp + motivation quote).
   - **Trusted Contributor / Core Auto-Trusted / Admin:**
     - **Specimen Submission Form** (`background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 20px;`):
       - File selector + thumbnail preview + **Client-Side EXIF Strip Confirmation** in `JetBrains Mono` (`EXIF/GPS stripped · 412 KB → 398 KB · SHA-256: 9a4f…2c1e`).
       - Ground Truth segmented toggle (`AI-Generated` | `Real / Authentic`).
       - Media Type select + optional Generator / Platform fields (`e.g. Flux 2, Midjourney v7, Leica M11`).
       - Explicit GDPR Art. 6(1)(a) consent checkbox (must be checked before submit is enabled).
       - Submit button (`Submit for Review` for Tier 1; `Submit & Apply to Online Head` for Tier 2/Admin).
     - **My Submissions Ledger** (`margin-top: 32px`, `2px solid var(--rule-ink)` top rule): Swiss index table (`Preview` | `Hash` mono | `Label` | `Media Type` | `Status` stamp | `Online Head` | `Date` mono).

---

### 4.3 Admin (`/admin`)

Layout: `max-width: var(--container-max); margin: 0 auto; padding: 28px 24px 56px` desktop (`18px 14px 80px` mobile).

1. **Access Guard:**
   - If `!user || profile?.role !== 'admin'`, render a clean centered editorial plate (`403 · RESTRICTED CONSOLE`) explaining admin privileges are required, with one hairline button back to `/` (`Return to Inspector`).
2. **Header + Monochrome Telemetry Strip:**
   - H1 (`Newsreader`): `Moderation & Forensic Operations`
   - Directly beneath: 4-column hairline-divided KPI bar (`background: var(--surface); border: 1px solid var(--border); border-radius: 4px; display: grid; grid-template-columns: repeat(4, 1fr);` — `2×2` on mobile):
     - `PENDING SPECIMENS` | `PENDING APPLICATIONS` | `ONLINE HEAD SAMPLES` | `ACTIVE CONTRIBUTORS`
     - Each cell displays uppercase `10.5px` mono label + `24px` `JetBrains Mono` `600` tabular count. **Zero colored gradient icons or sparklines.**
3. **Sub-Navigation Hairline Tabs (`border-bottom: 1px solid var(--border); margin-top: 24px;`):**
   - `Review Queue (N)` | `Applications (N)` | `Contributors & Limits (N)`
4. **Data-Dense Editorial Tables (`2px solid var(--rule-ink)` top rule, `1px solid var(--border)` row hairlines, responsive horizontal scroll wrapper on `< 768px`):**
   - **Tab 1 — Review Queue:**
     - Filter toolbar: compact inline selects for `Status` (`All`, `Pending`, `Auto-Approved`, `Approved`, `Denied`, `Revoked`), `Media Type`, and `Label`.
     - Columns: `Specimen` (`44×44` crisp thumb + `SHA-256` 8-char mono prefix), `Ground Truth` (`AI` vermilion stamp / `REAL` pine stamp), `Media & Source`, `Submitter`, `Status & Head Sync` (`Applied` mono dot), `Actions`.
     - Inline Actions:
       - **Approve** (`height: 30px`, pine border `--verdict-real-border`, `--verdict-real` text, fills on hover).
       - **Deny & Unlearn** (`height: 30px`, vermilion border `--verdict-ai-border`, `--verdict-ai` text). Clicking opens `ConfirmDialog` explicitly stating whether exact analytic unlearning will be executed on the online head.
   - **Tab 2 — Contributor Applications:**
     - Columns: `Applicant` (name + mono email), `Motivation`, `Submitted` (mono date), `Status`, `Decision` (`Approve Tier 1` | `Grant Core Tier 2` | `Reject`).
   - **Tab 3 — Contributors & Analytics:**
     - Columns: `Contributor`, `Role` (inline `<select>`: `user`, `contributor`, `core_trusted`, `admin`), `Accuracy / Volume` (mono `14 approved · 1 denied`), `Daily Quota` (compact `64px` mono numeric input + `Save` button), `Access` (`Ban` / `Unban` toggle opening `ConfirmDialog`).

---

### 4.4 Settings (`/settings`)

**Cleanly separated from `/legal`!** Layout: `max-width: 840px; margin: 0 auto; padding: 32px 24px 56px` desktop (`20px 14px 80px` mobile).

Structure: Swiss 2-column settings ledger (`grid-template-columns: 240px minmax(0, 1fr); gap: 24px; padding: 24px 0; border-top: 1px solid var(--border);` on desktop; single column on `< 720px`). **No nested cards.**

1. **Header:** H1 (`Newsreader`): `Settings` + 1-line subtitle: `Configure local inference, model weights, appearance, and account data.`
2. **Row 01 — Appearance:**
   - Left rail: `Theme` + helper (`Archival Light is the default proofing workspace.`)
   - Right control: 3-way hairline segmented control (`Light` | `Dark` | `System`).
3. **Row 02 — Scan Policy & Deep Check:**
   - Left rail: `Escalation Policy` + daily quota counter in mono (`Deep Check: 2 / 10 used today`).
   - Right control: 3 clean radio rows separated by hairlines:
     - `Local Only` — Never send images off-device.
     - `Ask on Uncertain` *(Default)* — Show one-click Deep Check button when local confidence is inconclusive.
     - `Auto-Escalate Uncertain` — Automatically run Deep Check when online and local verdict is Uncertain.
4. **Row 03 — On-Device Model Manager:**
   - Left rail: `Local ONNX Weights` + installed manifest version & SHA-256 status in mono (`Installed: Lite v1.0.0 · Verified`).
   - Right control:
     - 2-column hairline selector (`Lite` ~6 MB fast mobile/CPU vs `Standard` ~24 MB higher accuracy desktop) with active `2px solid var(--rule-ink)` border.
     - Action row: `Check & Download Update` (`--action-bg` button) + `Clear Cached Weights` (subtle hairline button).
     - **Real Deterministic Progress Bar (visible during download):**
       - Status row in `JetBrains Mono` `12px`: `Downloading standard-v1.1.0.onnx…` + right-aligned `64% · 15.4 / 24.0 MB`.
       - Flat `4px` track (`--surface-subtle`) with sharp `--rule-ink` fill (`transition: width 120ms linear`).
   - **Smart Model Update Banner (`ModelUpdateBanner.tsx`, mounted globally beneath top header):**
     - Trigger rule: Visible ONLY when `hoursSinceLastPrompt >= 12` AND (`pendingOnlineUpdates >= 5` OR `hasNewOnnxBackbone`).
     - Visual style: Slim `1px` bottom-bordered warm stone bar (`background: var(--surface-subtle); min-height: 44px;`), single row on desktop: mono label (`MODEL UPDATE · +7 verified updates`), inline `Update now` button (`height: 28px`, shows live progress bar inline when clicked), and `Later (12h)` ghost dismiss button.
5. **Row 04 — Custom Self-Hosted Server:**
   - Left rail: `Self-Hosted Backend` + concise link to self-hosting docs.
   - Right control:
     - `Server Base URL` input (`placeholder="https://imacheck.example.org"`, `font-family: var(--font-mono); font-size: 13px;`).
     - `API Key (optional)` password input (`font-family: var(--font-mono)`).
     - Action row: `Test Connection` (renders inline mono status `OK · 48ms · v1.0.0` in `--verdict-real` or error in `--verdict-ai`), `Save Endpoint`, and `Restore Default`.
6. **Row 05 — Account & GDPR Data Rights:**
   - Left rail: `Personal Data (GDPR)` + calm note on data minimization.
   - Right control:
     - Two explicit buttons: `Export My Data (JSON)` (hairline) and `Delete Account & Unlearn` (vermilion hairline `--verdict-ai`).
     - **MANDATORY LOGGED-OUT BEHAVIOR:** When `user === null`, **BOTH buttons MUST have `disabled` and `aria-disabled="true"`** (`opacity: 0.45; cursor: not-allowed; pointer-events: none;`) AND display a clear inline helper directly above/below in `--text-secondary`: **`Sign in required to export or delete account data.`** Clicking disabled buttons does nothing. When signed in, Delete opens `ConfirmDialog` requiring explicit confirmation before revoking account & triggering exact unlearning.

---

### 4.5 Legal (`/legal`)

**Cleanly separated editorial reading room.** Layout: `max-width: var(--reading-max); margin: 0 auto; padding: 36px 24px 64px` desktop (`20px 14px 84px` mobile).

1. **Header:**
   - H1 (`Newsreader`): `Legal, Privacy & Model Transparency`
   - Editorial italic subhead (`Newsreader` italic, `--text-secondary`): `European Union (GDPR / EU AI Act) & French statutory disclosures.`
2. **Section Switcher Bar (Hairline horizontal tabs, scrollable cleanly if needed on narrow screens without overflowing the page):**
   - `Privacy (GDPR / CNIL)` | `EU AI Act Model Card` | `Mentions légales` | `Licenses & OpenFake`
   - Supports deep-linking via URL hash or query (`/legal#privacy`, `/legal#ai-act`, `/legal#mentions`, `/legal#licenses`) from the site footer.
3. **Editorial Prose Styling:**
   - Crisp `Newsreader` `22px` section headings topped by `2px solid var(--rule-ink)`, `Plus Jakarta Sans` `15.5px` (`line-height: 1.68`) body text, clean hairline `<dl>` / `<table>` metadata blocks for statutory fields, and `JetBrains Mono` for hashes, legal citations, and license identifiers.
4. **Required Content Completeness:**
   - **Privacy Policy (GDPR / CNIL):** Data controller identity, local-first zero-upload default, explicit zero tracking/advertising cookies declaration (exempt from ePrivacy consent banner under CNIL guidance), legal bases (`Art. 6(1)(a)`, `6(1)(b)`, `6(1)(f)`), retention schedules, user rights (access, portability, erasure + exact unlearning), CNIL supervisory authority contact (`https://www.cnil.fr`).
   - **EU AI Act Model Card:** Art. 50 synthetic-content detection transparency statement, architecture summary (on-device ONNX + optional continual analytic head), calibration & uncertainty disclosures, known failure modes (screenshots, social recompression, camera recapture moiré, unseen generators), human-in-the-loop oversight.
   - **Mentions légales (France — Loi n° 2004-575 LCEN):** Complete French statutory block (`Éditeur du site`, `Directeur de la publication`, `Hébergement` with EU/GCP host details, `Contact`, `Propriété intellectuelle`, `Données personnelles`).
   - **Dataset Attribution & Open Licenses:** Prominent, accurate attribution to **`ComplexDataLab/OpenFake`** under **`CC-BY-NC-4.0`** (`Creative Commons Attribution-NonCommercial 4.0 International`, clickable link to `https://creativecommons.org/licenses/by-nc/4.0/`), non-commercial training-data notice, C2PA open standard acknowledgment, and open-source software license summary.

---

### 4.6 Toasts, Modals & Site Footer

- **Toasts (`aria-live="polite"`):**
  - Desktop (`>= 768px`): Fixed `top: 68px; right: 20px; width: 340px; z-index: 60;` — completely clear of the header and footer.
  - Mobile (`< 768px`): Fixed `bottom: calc(var(--mobile-nav-h) + 16px); left: 12px; right: 12px; z-index: 60;` (`bottom: 72px` minimum!) — **ZERO overlap with the mobile bottom tab bar or footer.**
  - Visual anatomy: `background: var(--surface); border: 1px solid var(--border-strong); border-left: 3px solid var(--verdict-* or --rule-ink); border-radius: 4px; padding: 12px 14px; box-shadow: var(--shadow-overlay);`. Max 3 visible simultaneously.
- **Modals (`ConfirmDialog`):**
  - Backdrop: `rgba(17, 17, 16, 0.56)` (no heavy colored tint).
  - Dialog panel: `background: var(--surface); border: 1px solid var(--border-strong); border-radius: 6px; max-width: 440px; padding: 24px; box-shadow: var(--shadow-overlay);`. Focus-trapped, `Escape` closes.
- **Site Footer (`<footer>`):**
  - `border-top: 1px solid var(--border); background: var(--bg); margin-top: auto;`
  - Desktop padding: `18px 24px`. Mobile padding: `18px 14px calc(var(--mobile-nav-h) + 20px)` so footer links are never hidden behind the mobile bottom bar.
  - Layout: Left monochrome colophon (`ImaCheck · Local-first media forensics`). Right horizontal list of **clearly interactive underlined muted links** (`color: var(--text-secondary); text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--link-underline); font-size: 13px;`, transitioning to `color: var(--text); text-decoration-color: var(--text);` on hover):
    - `Privacy (GDPR)` → `/legal#privacy`
    - `EU AI Act` → `/legal#ai-act`
    - `Mentions légales` → `/legal#mentions`
    - `OpenFake (CC-BY-NC-4.0)` → `/legal#licenses`

---

## 5. Component Interaction & Accessibility Contract

- **Keyboard & Focus:** Every interactive element uses `:focus-visible { outline: 2px solid var(--focus-ring); outline-offset: 2px; }`. Never remove outlines.
- **Reduced Motion:** Respect `@media (prefers-reduced-motion: reduce)` by setting `--dur-fast: 0ms; --dur-base: 0ms;`.
- **Contrast Floor:** Minimum `4.5:1` for all normal text, `3:1` for large headings/UI borders, and `>= 7:1` for camera scrim controls.
- **Image Integrity:** Never apply heavy border-radius (`> 2px`), vignettes, or hover zoom transforms to inspected forensic specimens — users must see unmodified pixel boundaries.

---

## 6. Strict 15-Point Design Critic Grading Rubric

The Independent Design Critic MUST evaluate screenshots (Desktop `1440×900` Light & Dark, Mobile `390×844` Light & Dark, Idle & Active Inspector, Video Timeline, Camera/Crop, Contribute, Admin, Settings, Legal) against all **15 Pass/Fail criteria**.

**Release Gate:** **15 / 15 PASS required** (zero critical failures). Any `FAIL` must be fixed before sign-off.

| # | Criterion | Exact Pass Condition | Automatic Fail Trigger |
|---|---|---|---|
| **01** | **Zero AI-Slop Tells** | Zero `Sparkles` icons (`✦`/`✨`), zero neon cyan/purple glows, zero `bg-clip-text` gradients, zero eyebrow biscuit pills, zero bento/3-card feature rows, zero hover-bounce lifts. | Presence of *any* banned pattern from Section 1.1 anywhere in DOM or screenshots. |
| **02** | **Archival Light & Matte Dark Tokens** | Light default uses `#F6F5F0` paper / `#FFFFFF` surface / `#151513` ink / `#DDD9CE` hairlines; Dark uses `#111110` / `#181816` / `#F2F0EA` / `#282723`; verdicts use restrained vermilion `#B83320`, ochre `#A16207`, pine `#1B6B46` (and calibrated dark equivalents). | Any Tailwind default `slate`/`sky` hexes (`#0f172a`, `#0284c7`, `#22d3ee`) remaining in rendered UI. |
| **03** | **Real Font Pairing & Tabular Readouts** | `Newsreader` renders on headings/wordmark, `Plus Jakarta Sans` on UI prose, `JetBrains Mono` with `tabular-nums` on every percentage, hash, timestamp, quota, and KPI count. | Fallback to generic system sans/Inter everywhere or proportional numerals jittering on scores/timecodes. |
| **04** | **Flat Hairline Discipline (No Card Soup)** | Max 1 panel surface depth (`--surface` on `--bg`); internal sections separated by `1px` hairlines or `2px` ink rules; `box-shadow: none` on inline surfaces; radii `<= 6px`. | Nested rounded cards inside cards, pillow `16px+` card corners, or ambient drop shadows on inline cards. |
| **05** | **1-Row Header & Real URL Routing** | Top nav routes cleanly between `/`, `/contribute`, `/admin` (admin-only), `/settings`, `/legal` via real URLs; desktop header `<= 56px` with text-only active-underlined links. | Settings & Legal still combined, broken/missing URL routes, or bloated 2-row desktop header. |
| **06** | **Mobile `390px` Zero-Overflow & Compact Chrome** | At `390×844`, `scrollWidth <= 390` on EVERY route; top header `<= 52px`; bottom tab bar cleanly displays all tabs with `>= 44px` tap targets; no clipped text or cramped buttons. | Any horizontal scrollbar/overflow (`scrollWidth > 390`), header `> 52px`, or squished/overlapping header controls. |
| **07** | **Inspector Idle Utility & 3 Real Test Specimens** | Idle `/` opens straight into Dropzone (`JPEG/PNG/WebP/AVIF/MP4/WebM/MOV` explicitly labeled) + **3 clickable real test specimens** (`C2PA Verified AI`, `Real Photograph`, `UI/Meme Graphic`); zero empty ML jargon wall. | Missing specimens, fake/broken sample clicks, missing video formats, or empty placeholder score widgets on idle. |
| **08** | **Forensic Dossier Separation & Honesty** | Active Inspector displays dark proofing mat (left) + hairline-divided Forensic Dossier (right) with 4-state verdict stamp + mono %, **separate** C2PA Provenance (L2→L3) and Neural (Local ONNX vs Online Head) rows, Media Type caveat, one-click `Deep Check`, `synthid.com ↗`, Save & Report. | Averaging C2PA + ML into one blended metric, red alarm styling on missing C2PA, or missing `synthid.com` / Deep Check actions. |
| **09** | **Interactive Video Forensic Timeline** | Loading an MP4/WebM/MOV displays video player + interactive per-frame forensic timeline scrubber (color-coded ticks + scrubbable playhead + keyframe filmstrip) synced to Dossier frame breakdown. | Video rejected, static non-interactive progress bar, or no per-frame forensic score visualization. |
| **10** | **Camera Viewfinder & Crop Ergonomics** | Live camera uses high-contrast dark scrim bars (`>= 7:1` contrast) for `Flip`, `Auto-Frame`, Shutter, and `4-Corner` / `Circle` / `Lasso` crop controls with `>= 44px` handles and touch magnification loupe. | Low-contrast white-on-bright controls over video, cramped `< 36px` crop handles, or missing crop modes. |
| **11** | **Contribute 2-Tier Clarity & Single Auth Gate** | `/contribute` presents clean side-by-side comparison of `Trusted Contributor` vs `Core Auto-Trusted`, EXIF-strip verification, and **at most ONE** Sign-In CTA in main content when signed out. | Duplicate Sign-In buttons stacked across multiple sections/cards, or unclear distinction between the two trust tiers. |
| **12** | **Admin Editorial Table & Moderation Controls** | `/admin` is role-gated, uses monochrome KPI strip + crisp hairline editorial tables with working `Approve`, `Deny & Unlearn` (with confirmation), contributor analytics, daily rate-limit editor, and Ban/Unban controls. | Admin link exposed to non-admins, broken moderation table overflow, or missing unlearn confirmation. |
| **13** | **Settings Model Manager & Logged-Out GDPR Guard** | `/settings` cleanly houses Theme, Scan Policy, working `Lite`/`Standard` Model Manager with real progress bar + 12h/5-update banner, Custom Server URL, and **disabled GDPR Export/Delete buttons with explicit "Sign in required" note when signed out**. | Legal text still dumped inside `/settings`, fake progress bar, or enabled GDPR Export/Delete buttons when logged out. |
| **14** | **Complete Separated `/legal` Editorial Hub** | `/legal` renders comfortable editorial typography (`<= 760px` measure) with complete Privacy Policy (GDPR/CNIL), EU AI Act Model Card, complete French *Mentions légales*, and `ComplexDataLab/OpenFake` `CC-BY-NC-4.0` attribution. | Missing French *Mentions légales*, missing `OpenFake` `CC-BY-NC-4.0` attribution, or unreadable wall-of-text styling. |
| **15** | **Zero-Overlap Toasts & Underlined Interactive Footer** | Toasts render at `top: 68px` (desktop) / `bottom: >= 72px` (mobile) with zero overlap against bottom nav or footer; footer displays clearly underlined interactive links to `/legal` sections. | Toast covering mobile nav or footer, or unstyled footer text that does not look clickable. |
