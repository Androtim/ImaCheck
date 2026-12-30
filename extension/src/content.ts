import { calibrateVerdict } from './shared/calibration';
import { scoreImageForensics } from './shared/forensics';
import { tryRunOnnxHook } from './shared/onnxHook';
import { inspectLocalProvenance } from './shared/provenance';
import type {
  CalibratedState,
  CalibratedVerdict,
  DeepCheckResult,
  ImaCheckSettings,
  ProvenanceResult,
  TabScanStats,
} from './shared/types';
import {
  getExtApi,
  getSettings,
  isSiteEnabled,
  sendRuntimeMessage,
} from './shared/webext';

const MIN_IMAGE_DIMENSION_PX = 140;
const MAX_CONCURRENT_SCANS = 2;

const SHADOW_CSS = `
:host {
  all: initial;
  position: fixed;
  z-index: 2147483640;
  pointer-events: none;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color-scheme: light dark;
}

*, *::before, *::after {
  box-sizing: border-box;
}

.ic-wrap {
  position: relative;
  display: inline-flex;
  flex-direction: column;
  align-items: flex-end;
  pointer-events: auto;
}

.ic-pill {
  appearance: none;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.24);
  font: 600 11.5px/1.25 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  letter-spacing: 0.01em;
  color: #ffffff;
  background: rgba(24, 24, 27, 0.88);
  backdrop-filter: blur(8px);
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.28);
  cursor: pointer;
  user-select: none;
  transition: transform 120ms ease, box-shadow 120ms ease;
}

.ic-pill:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.36);
}

.ic-pill:focus-visible {
  outline: 2px solid #38bdf8;
  outline-offset: 2px;
}

.ic-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}

.ic-pill[data-state="verified_ai"] {
  background: rgba(153, 27, 27, 0.94);
  border-color: rgba(254, 202, 202, 0.45);
}
.ic-pill[data-state="verified_ai"] .ic-dot {
  background: #fca5a5;
}

.ic-pill[data-state="likely_ai"] {
  background: rgba(194, 65, 12, 0.94);
  border-color: rgba(254, 215, 170, 0.45);
}
.ic-pill[data-state="likely_ai"] .ic-dot {
  background: #fdba74;
}

.ic-pill[data-state="uncertain"] {
  background: rgba(113, 63, 18, 0.92);
  border-color: rgba(254, 240, 138, 0.42);
}
.ic-pill[data-state="uncertain"] .ic-dot {
  background: #fde047;
}

.ic-pill[data-state="likely_real"] {
  background: rgba(17, 94, 89, 0.92);
  border-color: rgba(153, 246, 228, 0.42);
}
.ic-pill[data-state="likely_real"] .ic-dot {
  background: #5eead4;
}

.ic-card {
  margin-top: 6px;
  width: 292px;
  padding: 12px;
  border-radius: 12px;
  background: light-dark(#ffffff, #18181b);
  color: light-dark(#111827, #f4f4f5);
  border: 1px solid light-dark(#e5e7eb, #27272a);
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
  font-size: 12px;
  line-height: 1.45;
  text-align: left;
}

.ic-card[hidden] {
  display: none;
}

.ic-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.ic-title {
  font-weight: 700;
  font-size: 13px;
}

.ic-badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 6px;
  font-size: 10.5px;
  font-weight: 600;
  background: light-dark(#f3f4f6, #27272a);
  color: light-dark(#374151, #d4d4d8);
}

.ic-close {
  appearance: none;
  border: none;
  background: transparent;
  color: inherit;
  cursor: pointer;
  font-size: 15px;
  line-height: 1;
  padding: 2px 4px;
  border-radius: 4px;
}

.ic-close:hover {
  background: light-dark(#f3f4f6, #27272a);
}

.ic-rows {
  display: grid;
  gap: 6px;
  margin: 8px 0;
  padding: 8px;
  border-radius: 8px;
  background: light-dark(#f9fafb, #09090b);
  border: 1px solid light-dark(#e5e7eb, #27272a);
}

.ic-row {
  display: flex;
  justify-content: space-between;
  gap: 8px;
}

.ic-row-k {
  color: light-dark(#6b7280, #a1a1aa);
  font-weight: 500;
}

.ic-row-v {
  font-weight: 600;
  text-align: right;
  word-break: break-word;
}

.ic-explain {
  margin: 6px 0 8px;
  color: light-dark(#4b5563, #d4d4d8);
  font-size: 11.5px;
}

.ic-consent {
  margin: 6px 0 8px;
  padding: 6px 8px;
  border-radius: 6px;
  font-size: 11px;
  background: light-dark(#eff6ff, #172554);
  color: light-dark(#1e3a8a, #bfdbfe);
}

.ic-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 8px;
}

.ic-btn {
  appearance: none;
  border: 1px solid light-dark(#0f766e, #14b8a6);
  background: light-dark(#0f766e, #0d9488);
  color: #ffffff;
  border-radius: 8px;
  padding: 6px 10px;
  font: 600 11.5px/1.2 system-ui, sans-serif;
  cursor: pointer;
}

.ic-btn:disabled {
  opacity: 0.6;
  cursor: wait;
}

.ic-link {
  color: light-dark(#0f766e, #5eead4);
  font-weight: 600;
  font-size: 11.5px;
  text-decoration: none;
}

.ic-link:hover {
  text-decoration: underline;
}
`;

const sharedSheet =
  typeof CSSStyleSheet !== 'undefined' ? new CSSStyleSheet() : null;
if (sharedSheet) {
  sharedSheet.replaceSync(SHADOW_CSS);
}

interface OverlayRecord {
  img: HTMLImageElement;
  host: HTMLElement;
  pill: HTMLButtonElement;
  card: HTMLDivElement;
  verdict: CalibratedVerdict;
  sha256Hex: string;
  jpegCropBase64?: string;
  width: number;
  height: number;
  expanded: boolean;
}

const overlays = new Map<HTMLImageElement, OverlayRecord>();
const scannedSrcByElement = new WeakMap<HTMLImageElement, string>();
const queuedImages = new Set<HTMLImageElement>();
let activeScans = 0;
let currentSettings: ImaCheckSettings | null = null;
let siteActive = true;
let intersectionObs: IntersectionObserver | null = null;
let mutationObs: MutationObserver | null = null;
let resizeObs: ResizeObserver | null = null;
let positionScheduled = false;
let statsFlushTimer: number | null = null;

function base64ToUint8(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest('SHA-256', copy.buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function emptyProvenance(): ProvenanceResult {
  return {
    checked: false,
    format: 'unknown',
    hasC2pa: false,
    hasPngGenMetadata: false,
    digitalSourceType: null,
    generatorName: null,
    cameraMakeModel: null,
    aiVerified: false,
    aiHint: false,
    findings: [],
    summary: 'Unavailable (inline or protected stream)',
  };
}

function getEffectiveImageSrc(img: HTMLImageElement): string {
  return img.currentSrc || img.src || '';
}

function isEligibleImage(img: HTMLImageElement): boolean {
  if (!img.isConnected) return false;
  const src = getEffectiveImageSrc(img);
  if (!src || src.startsWith('data:image/svg')) return false;
  const rect = img.getBoundingClientRect();
  const w = Math.max(rect.width, img.naturalWidth || 0);
  const h = Math.max(rect.height, img.naturalHeight || 0);
  return (
    rect.width >= MIN_IMAGE_DIMENSION_PX &&
    rect.height >= MIN_IMAGE_DIMENSION_PX &&
    w >= MIN_IMAGE_DIMENSION_PX &&
    h >= MIN_IMAGE_DIMENSION_PX
  );
}

async function extractPixelsAndBytes(
  img: HTMLImageElement,
  src: string,
): Promise<{
  imageData: ImageData;
  rawBytes: Uint8Array | null;
  jpegCropBase64?: string;
  width: number;
  height: number;
}> {
  const targetW = Math.min(256, Math.max(64, img.naturalWidth || 256));
  const targetH = Math.min(256, Math.max(64, img.naturalHeight || 256));
  const canvas = document.createElement('canvas');
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Canvas 2D unavailable.');
  }

  let rawBytes: Uint8Array | null = null;
  let drewDirectly = false;

  // Attempt direct draw first (fastest, zero network if same-origin or CORS-enabled)
  try {
    ctx.drawImage(img, 0, 0, targetW, targetH);
    const imageData = ctx.getImageData(0, 0, targetW, targetH);
    drewDirectly = true;

    // Fetch bytes via background only for HTTP(S) images to inspect C2PA/PNG chunks
    if (/^https?:\/\//i.test(src)) {
      const resp = await sendRuntimeMessage<{
        base64: string;
        mimeType: string;
        byteLength: number;
      }>({ type: 'FETCH_IMAGE_BYTES', url: src });
      if (resp.ok) {
        rawBytes = base64ToUint8(resp.data.base64);
      }
    }

    const dataUrl = canvas.toDataURL('image/jpeg', 0.82);
    const jpegCropBase64 = dataUrl.split(',')[1];
    return {
      imageData,
      rawBytes,
      jpegCropBase64,
      width: img.naturalWidth || targetW,
      height: img.naturalHeight || targetH,
    };
  } catch {
    if (drewDirectly) throw new Error('Unexpected canvas failure');
  }

  // CORS tainted canvas: fetch bytes in background worker and decode locally via Blob
  const resp = await sendRuntimeMessage<{
    base64: string;
    mimeType: string;
    byteLength: number;
  }>({ type: 'FETCH_IMAGE_BYTES', url: src });

  if (!resp.ok) {
    throw new Error(resp.error);
  }

  rawBytes = base64ToUint8(resp.data.base64);
  const blobCopy = new Uint8Array(rawBytes.byteLength);
  blobCopy.set(rawBytes);
  const blob = new Blob([blobCopy.buffer], { type: resp.data.mimeType });
  const bitmap = await createImageBitmap(blob);
  try {
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);
    const imageData = ctx.getImageData(0, 0, targetW, targetH);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.82);
    return {
      imageData,
      rawBytes,
      jpegCropBase64: dataUrl.split(',')[1],
      width: bitmap.width || targetW,
      height: bitmap.height || targetH,
    };
  } finally {
    bitmap.close();
  }
}

function schedulePositionUpdate(): void {
  if (positionScheduled) return;
  positionScheduled = true;
  requestAnimationFrame(() => {
    positionScheduled = false;
    for (const [img, rec] of overlays.entries()) {
      if (!img.isConnected) {
        rec.host.remove();
        overlays.delete(img);
        continue;
      }
      const rect = img.getBoundingClientRect();
      const visible =
        rect.width >= MIN_IMAGE_DIMENSION_PX &&
        rect.height >= MIN_IMAGE_DIMENSION_PX &&
        rect.bottom > 0 &&
        rect.top < window.innerHeight &&
        rect.right > 0 &&
        rect.left < window.innerWidth;

      if (!visible) {
        rec.host.style.display = 'none';
        continue;
      }
      rec.host.style.display = 'block';
      const top = Math.max(4, Math.min(window.innerHeight - 36, rect.top + 8));
      const right = Math.max(8, window.innerWidth - rect.right + 8);
      rec.host.style.top = `${Math.round(top)}px`;
      rec.host.style.right = `${Math.round(right)}px`;
      rec.host.style.left = 'auto';
    }
  });
}

function scheduleStatsReport(): void {
  if (statsFlushTimer !== null) return;
  statsFlushTimer = window.setTimeout(() => {
    statsFlushTimer = null;
    const stats: TabScanStats = {
      hostname: location.hostname,
      scanned: overlays.size,
      verifiedAi: 0,
      likelyAi: 0,
      uncertain: 0,
      likelyReal: 0,
    };
    for (const rec of overlays.values()) {
      const s: CalibratedState = rec.verdict.state;
      if (s === 'verified_ai') stats.verifiedAi++;
      else if (s === 'likely_ai') stats.likelyAi++;
      else if (s === 'uncertain') stats.uncertain++;
      else stats.likelyReal++;
    }
    void sendRuntimeMessage({ type: 'REPORT_TAB_STATS', stats });
  }, 400);
}

function renderCardContent(rec: OverlayRecord, settings: ImaCheckSettings): void {
  const { card, verdict } = rec;
  card.replaceChildren();

  const head = document.createElement('div');
  head.className = 'ic-card-head';

  const title = document.createElement('span');
  title.className = 'ic-title';
  title.textContent = verdict.pillLabel;

  const rightGroup = document.createElement('div');
  rightGroup.style.display = 'flex';
  rightGroup.style.alignItems = 'center';
  rightGroup.style.gap = '6px';

  const mediaBadge = document.createElement('span');
  mediaBadge.className = 'ic-badge';
  mediaBadge.textContent = verdict.forensic.mediaType;

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'ic-close';
  closeBtn.setAttribute('aria-label', 'Close ImaCheck details');
  closeBtn.textContent = '×';
  closeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    rec.expanded = false;
    card.hidden = true;
    rec.pill.setAttribute('aria-expanded', 'false');
  });

  rightGroup.append(mediaBadge, closeBtn);
  head.append(title, rightGroup);

  const rows = document.createElement('div');
  rows.className = 'ic-rows';

  const addRow = (k: string, v: string) => {
    const r = document.createElement('div');
    r.className = 'ic-row';
    const ks = document.createElement('span');
    ks.className = 'ic-row-k';
    ks.textContent = k;
    const vs = document.createElement('span');
    vs.className = 'ic-row-v';
    vs.textContent = v;
    r.append(ks, vs);
    rows.append(r);
  };

  addRow(
    'Provenance',
    verdict.provenance.aiVerified
      ? verdict.provenance.generatorName ?? 'C2PA / Gen Metadata'
      : verdict.provenance.hasC2pa
        ? 'C2PA Present'
        : 'None detected',
  );
  addRow(
    'On-device ML',
    `${Math.round(verdict.forensic.aiProbability * 100)}% AI (${verdict.forensic.engine === 'onnx' ? `ONNX ${verdict.forensic.modelTier}` : 'Local Forensic'})`,
  );
  addRow('Mode', verdict.modeUsed);
  if (verdict.deepCheck) {
    addRow(
      'Deep Check',
      verdict.deepCheck.offlineFallback
        ? 'Offline fallback (local)'
        : `${Math.round((verdict.deepCheck.aiProbability ?? 0) * 100)}% AI`,
    );
  }

  const explain = document.createElement('p');
  explain.className = 'ic-explain';
  explain.textContent = verdict.explanation;

  const consent = document.createElement('div');
  consent.className = 'ic-consent';
  consent.textContent =
    'Privacy notice: On-device analysis never leaves your browser. Clicking "Deep Check" sends only this image hash & crop to your configured server.';

  const actions = document.createElement('div');
  actions.className = 'ic-actions';

  const deepBtn = document.createElement('button');
  deepBtn.type = 'button';
  deepBtn.className = 'ic-btn';
  deepBtn.textContent = verdict.deepCheck && !verdict.deepCheck.offlineFallback
    ? 'Re-run Deep Check'
    : 'Deep Check (Consent)';

  deepBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    deepBtn.disabled = true;
    deepBtn.textContent = 'Checking…';
    const resp = await sendRuntimeMessage<DeepCheckResult>({
      type: 'DEEP_CHECK_IMAGE',
      imageUrl: getEffectiveImageSrc(rec.img),
      sha256Hex: rec.sha256Hex,
      imageBase64Jpeg: rec.jpegCropBase64,
      width: rec.width,
      height: rec.height,
      mediaType: rec.verdict.forensic.mediaType,
      localScore: rec.verdict.forensic.aiProbability,
    });
    const dc: DeepCheckResult = resp.ok
      ? resp.data
      : { ok: true, offlineFallback: true, error: resp.error };
    rec.verdict = calibrateVerdict({
      provenance: rec.verdict.provenance,
      forensic: rec.verdict.forensic,
      deepCheck: dc,
      modeUsed: rec.verdict.modeUsed,
    });
    updateOverlayVisuals(rec, settings);
    scheduleStatsReport();
  });

  const contribLink = document.createElement('a');
  contribLink.className = 'ic-link';
  const baseContrib = settings.contributeUrl || 'https://imacheck.org/contribute';
  const urlObj = new URL(baseContrib);
  urlObj.searchParams.set('verdict', verdict.state);
  urlObj.searchParams.set('media', verdict.forensic.mediaType);
  contribLink.href = urlObj.toString();
  contribLink.target = '_blank';
  contribLink.rel = 'noopener noreferrer';
  contribLink.textContent = 'Report / Contribute';

  actions.append(deepBtn, contribLink);
  card.append(head, rows, explain, consent, actions);
}

function updateOverlayVisuals(
  rec: OverlayRecord,
  settings: ImaCheckSettings,
): void {
  rec.pill.setAttribute('data-state', rec.verdict.state);
  const labelSpan = rec.pill.querySelector('.ic-pill-text');
  if (labelSpan) {
    labelSpan.textContent = rec.verdict.pillLabel;
  }
  renderCardContent(rec, settings);
}

function mountOverlay(
  img: HTMLImageElement,
  verdict: CalibratedVerdict,
  sha256: string,
  width: number,
  height: number,
  jpegCropBase64: string | undefined,
  settings: ImaCheckSettings,
): void {
  const existing = overlays.get(img);
  if (existing) {
    existing.verdict = verdict;
    existing.sha256Hex = sha256;
    existing.jpegCropBase64 = jpegCropBase64;
    updateOverlayVisuals(existing, settings);
    schedulePositionUpdate();
    return;
  }

  const host = document.createElement('div');
  host.setAttribute('data-imacheck-host', 'true');
  const shadow = host.attachShadow({ mode: 'open' });
  if (sharedSheet) {
    shadow.adoptedStyleSheets = [sharedSheet];
  } else {
    const style = document.createElement('style');
    style.textContent = SHADOW_CSS;
    shadow.append(style);
  }

  const wrap = document.createElement('div');
  wrap.className = 'ic-wrap';

  const pill = document.createElement('button');
  pill.type = 'button';
  pill.className = 'ic-pill';
  pill.setAttribute('data-state', verdict.state);
  pill.setAttribute('aria-expanded', 'false');
  pill.title = 'ImaCheck AI Verification — click for breakdown';

  const dot = document.createElement('span');
  dot.className = 'ic-dot';
  const text = document.createElement('span');
  text.className = 'ic-pill-text';
  text.textContent = verdict.pillLabel;
  pill.append(dot, text);

  const card = document.createElement('div');
  card.className = 'ic-card';
  card.hidden = true;
  card.setAttribute('role', 'dialog');
  card.setAttribute('aria-label', 'ImaCheck verification breakdown');

  const rec: OverlayRecord = {
    img,
    host,
    pill,
    card,
    verdict,
    sha256Hex: sha256,
    jpegCropBase64,
    width,
    height,
    expanded: false,
  };

  pill.addEventListener('click', (e) => {
    e.stopPropagation();
    e.preventDefault();
    rec.expanded = !rec.expanded;
    card.hidden = !rec.expanded;
    pill.setAttribute('aria-expanded', String(rec.expanded));
  });

  renderCardContent(rec, settings);
  wrap.append(pill, card);
  shadow.append(wrap);
  document.documentElement.append(host);

  overlays.set(img, rec);
  resizeObs?.observe(img);
  schedulePositionUpdate();
}

async function analyzeImage(img: HTMLImageElement): Promise<void> {
  if (!siteActive || !currentSettings) return;
  if (!isEligibleImage(img)) return;

  const src = getEffectiveImageSrc(img);
  if (scannedSrcByElement.get(img) === src) return;
  scannedSrcByElement.set(img, src);

  try {
    const { imageData, rawBytes, jpegCropBase64, width, height } =
      await extractPixelsAndBytes(img, src);

    const provenance = rawBytes
      ? await inspectLocalProvenance(rawBytes)
      : emptyProvenance();

    const baselineForensic = scoreImageForensics(imageData);
    const onnxForensic = await tryRunOnnxHook(
      imageData,
      currentSettings.modelTier,
      baselineForensic.mediaType,
      baselineForensic.signals,
    );
    const forensic = onnxForensic ?? baselineForensic;

    const hashSource = rawBytes ?? new Uint8Array(imageData.data.buffer);
    const sha256 = await sha256Hex(hashSource);

    let verdict = calibrateVerdict({
      provenance,
      forensic,
      deepCheck: null,
      modeUsed: currentSettings.defaultMode,
    });

    mountOverlay(
      img,
      verdict,
      sha256,
      width,
      height,
      jpegCropBase64,
      currentSettings,
    );
    scheduleStatsReport();

    // Auto Deep Check modes (only when user explicitly granted auto-consent)
    const shouldAutoDeepCheck =
      !provenance.aiVerified &&
      currentSettings.deepCheckAutoConsent &&
      (currentSettings.defaultMode === 'auto-always' ||
        (currentSettings.defaultMode === 'auto-uncertain' &&
          verdict.state === 'uncertain'));

    if (shouldAutoDeepCheck) {
      const resp = await sendRuntimeMessage<DeepCheckResult>({
        type: 'DEEP_CHECK_IMAGE',
        imageUrl: src,
        sha256Hex: sha256,
        imageBase64Jpeg: jpegCropBase64,
        width,
        height,
        mediaType: forensic.mediaType,
        localScore: forensic.aiProbability,
      });
      const dc: DeepCheckResult = resp.ok
        ? resp.data
        : { ok: true, offlineFallback: true, error: resp.error };

      verdict = calibrateVerdict({
        provenance,
        forensic,
        deepCheck: dc,
        modeUsed: currentSettings.defaultMode,
      });
      const rec = overlays.get(img);
      if (rec && currentSettings) {
        rec.verdict = verdict;
        updateOverlayVisuals(rec, currentSettings);
        scheduleStatsReport();
      }
    }
  } catch {
    // Skip unreadable / broken images silently
  }
}

function drainQueue(): void {
  while (activeScans < MAX_CONCURRENT_SCANS && queuedImages.size > 0) {
    const next = queuedImages.values().next().value;
    if (!next) break;
    queuedImages.delete(next);
    activeScans++;
    void analyzeImage(next).finally(() => {
      activeScans--;
      drainQueue();
    });
  }
}

function enqueueImage(img: HTMLImageElement): void {
  if (!siteActive) return;
  if (!isEligibleImage(img)) return;
  const src = getEffectiveImageSrc(img);
  if (scannedSrcByElement.get(img) === src) return;
  queuedImages.add(img);
  drainQueue();
}

function observeImageElement(img: HTMLImageElement): void {
  if (!siteActive) return;
  intersectionObs?.observe(img);
  if (img.complete) {
    enqueueImage(img);
  } else {
    img.addEventListener('load', () => enqueueImage(img), { once: true });
  }
}

function scanSubtree(root: Node): void {
  if (!siteActive) return;
  if (root instanceof HTMLImageElement) {
    observeImageElement(root);
    return;
  }
  if (root instanceof Element || root instanceof Document) {
    const imgs = root.querySelectorAll('img');
    for (const img of imgs) {
      observeImageElement(img);
    }
  }
}

function teardownOverlays(): void {
  queuedImages.clear();
  for (const rec of overlays.values()) {
    rec.host.remove();
  }
  overlays.clear();
  intersectionObs?.disconnect();
  mutationObs?.disconnect();
  resizeObs?.disconnect();
}

function startScanning(): void {
  if (!siteActive) return;

  intersectionObs = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting && entry.target instanceof HTMLImageElement) {
          enqueueImage(entry.target);
        }
      }
      schedulePositionUpdate();
    },
    { rootMargin: '250px 0px' },
  );

  resizeObs = new ResizeObserver(() => {
    schedulePositionUpdate();
  });

  mutationObs = new MutationObserver((mutations) => {
    for (const m of mutations) {
      for (const node of m.addedNodes) {
        if (
          node instanceof HTMLElement &&
          node.hasAttribute('data-imacheck-host')
        ) {
          continue;
        }
        scanSubtree(node);
      }
      if (
        m.type === 'attributes' &&
        m.target instanceof HTMLImageElement &&
        (m.attributeName === 'src' || m.attributeName === 'srcset')
      ) {
        observeImageElement(m.target);
      }
    }
  });

  mutationObs.observe(document.documentElement, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['src', 'srcset'],
  });

  scanSubtree(document);
  scheduleStatsReport();
}

async function init(): Promise<void> {
  currentSettings = await getSettings();
  siteActive = isSiteEnabled(currentSettings, location.hostname);

  window.addEventListener('scroll', schedulePositionUpdate, { passive: true });
  window.addEventListener('resize', schedulePositionUpdate, { passive: true });

  const ext = getExtApi();
  ext.storage.onChanged.addListener((changes, area) => {
    if (area !== 'local' || !changes.settings) return;
    void (async () => {
      currentSettings = await getSettings();
      const nextActive = isSiteEnabled(currentSettings, location.hostname);
      if (!nextActive && siteActive) {
        siteActive = false;
        teardownOverlays();
        void sendRuntimeMessage({
          type: 'REPORT_TAB_STATS',
          stats: {
            hostname: location.hostname,
            scanned: 0,
            verifiedAi: 0,
            likelyAi: 0,
            uncertain: 0,
            likelyReal: 0,
          },
        });
      } else if (nextActive && !siteActive) {
        siteActive = true;
        startScanning();
      } else if (nextActive) {
        for (const rec of overlays.values()) {
          updateOverlayVisuals(rec, currentSettings);
        }
      }
    })();
  });

  if (siteActive) {
    startScanning();
  }
}

void init();
