import { calibrateVerdict } from './shared/calibration';
import { scoreImageForensics } from './shared/forensics';
import { tryRunOnnxHook } from './shared/onnxHook';
import { inspectLocalProvenance } from './shared/provenance';
import {
  DEFAULT_CONTRIBUTE_URL,
  type CalibratedState,
  type CalibratedVerdict,
  type DeepCheckResult,
  type ForensicResult,
  type ImaCheckSettings,
  type ProvenanceResult,
  type TabScanStats,
  type VideoFrameSample,
} from './shared/types';
import {
  aggregateVideoFrames,
  isEligibleVideo,
  MAX_VIDEO_FRAMES,
  MIN_VIDEO_HEIGHT_PX,
  MIN_VIDEO_WIDTH_PX,
  sampleVideoKeyframe,
  VIDEO_SAMPLE_INTERVAL_MS,
} from './shared/videoSampler';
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
  font-family: 'Inter', 'Helvetica Neue', system-ui, -apple-system, sans-serif;
  color-scheme: light dark;
  --ic-bg: light-dark(#F7F6F2, #111110);
  --ic-surface: light-dark(#FFFFFF, #191917);
  --ic-hairline: light-dark(#DFDCD3, #2B2A26);
  --ic-ink: light-dark(#161614, #F2F0EA);
  --ic-muted: light-dark(#5C5A54, #9E9B92);
  --ic-ai: #C23B22;
  --ic-uncertain: #A86A14;
  --ic-real: #1D6A46;
  --ic-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

@media (prefers-color-scheme: dark) {
  :host {
    --ic-bg: #111110;
    --ic-surface: #191917;
    --ic-hairline: #2B2A26;
    --ic-ink: #F2F0EA;
    --ic-muted: #9E9B92;
  }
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
  padding: 3px 8px;
  border-radius: 4px;
  border: 1px solid var(--ic-hairline);
  background: var(--ic-surface);
  color: var(--ic-ink);
  font-family: var(--ic-mono);
  font-size: 11px;
  font-weight: 600;
  line-height: 1.3;
  letter-spacing: 0.01em;
  cursor: pointer;
  user-select: none;
}

.ic-pill:hover {
  background: var(--ic-bg);
}

.ic-pill:focus-visible {
  outline: 2px solid var(--ic-ink);
  outline-offset: 2px;
}

.ic-dot {
  width: 7px;
  height: 7px;
  border-radius: 2px;
  flex-shrink: 0;
}

.ic-pill[data-state="verified_ai"],
.ic-pill[data-state="likely_ai"] {
  border-color: var(--ic-ai);
}

.ic-pill[data-state="verified_ai"] .ic-dot,
.ic-pill[data-state="likely_ai"] .ic-dot {
  background: var(--ic-ai);
}

.ic-pill[data-state="uncertain"] {
  border-color: var(--ic-uncertain);
}

.ic-pill[data-state="uncertain"] .ic-dot {
  background: var(--ic-uncertain);
}

.ic-pill[data-state="likely_real"] {
  border-color: var(--ic-real);
}

.ic-pill[data-state="likely_real"] .ic-dot {
  background: var(--ic-real);
}

.ic-card {
  margin-top: 4px;
  width: 304px;
  padding: 12px;
  border-radius: 6px;
  background: var(--ic-surface);
  color: var(--ic-ink);
  border: 1px solid var(--ic-hairline);
  font-size: 12px;
  line-height: 1.45;
  text-align: left;
}

.ic-card[hidden] {
  display: none;
}

.ic-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--ic-hairline);
}

.ic-head-left {
  display: flex;
  align-items: center;
  gap: 7px;
}

.ic-verdict-tag {
  font-family: var(--ic-mono);
  font-weight: 700;
  font-size: 12px;
}

.ic-verdict-tag[data-state="verified_ai"],
.ic-verdict-tag[data-state="likely_ai"] {
  color: var(--ic-ai);
}

.ic-verdict-tag[data-state="uncertain"] {
  color: var(--ic-uncertain);
}

.ic-verdict-tag[data-state="likely_real"] {
  color: var(--ic-real);
}

.ic-head-right {
  display: flex;
  align-items: center;
  gap: 6px;
}

.ic-media-label {
  font-family: var(--ic-mono);
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 6px;
  border-radius: 4px;
  border: 1px solid var(--ic-hairline);
  background: var(--ic-bg);
  color: var(--ic-muted);
}

.ic-close {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--ic-muted);
  cursor: pointer;
  font-family: var(--ic-mono);
  font-size: 14px;
  line-height: 1;
  padding: 2px 5px;
  border-radius: 4px;
}

.ic-close:hover {
  border-color: var(--ic-hairline);
  color: var(--ic-ink);
}

.ic-table {
  display: grid;
  margin: 8px 0;
}

.ic-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  padding: 5px 0;
  border-bottom: 1px solid var(--ic-hairline);
}

.ic-row:last-child {
  border-bottom: none;
}

.ic-row-k {
  color: var(--ic-muted);
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  flex-shrink: 0;
}

.ic-row-v {
  font-family: var(--ic-mono);
  font-size: 11px;
  font-weight: 600;
  text-align: right;
  word-break: break-word;
}

.ic-frames {
  margin: 6px 0 8px;
  padding-top: 6px;
  border-top: 1px solid var(--ic-hairline);
  display: grid;
  gap: 4px;
}

.ic-frames-title {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ic-muted);
}

.ic-frame-bar {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 4px;
}

.ic-frame-cell {
  display: grid;
  gap: 2px;
}

.ic-frame-meter {
  height: 5px;
  border-radius: 2px;
  background: var(--ic-hairline);
  overflow: hidden;
}

.ic-frame-fill {
  height: 100%;
}

.ic-frame-meta {
  font-family: var(--ic-mono);
  font-size: 9.5px;
  color: var(--ic-muted);
  display: flex;
  justify-content: space-between;
}

.ic-explain {
  margin: 6px 0;
  color: var(--ic-muted);
  font-size: 11.5px;
}

.ic-consent {
  margin: 6px 0 10px;
  padding-top: 6px;
  border-top: 1px solid var(--ic-hairline);
  font-size: 10.5px;
  color: var(--ic-muted);
}

.ic-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.ic-btn {
  appearance: none;
  border: 1px solid var(--ic-ink);
  background: var(--ic-ink);
  color: var(--ic-bg);
  border-radius: 4px;
  padding: 5px 10px;
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
}

.ic-btn:hover {
  opacity: 0.9;
}

.ic-btn:disabled {
  opacity: 0.55;
  cursor: wait;
}

.ic-link {
  color: var(--ic-ink);
  font-weight: 600;
  font-size: 11.5px;
  text-decoration: underline;
  text-underline-offset: 2px;
}
`;

const sharedSheet =
  typeof CSSStyleSheet !== 'undefined' ? new CSSStyleSheet() : null;
if (sharedSheet) {
  sharedSheet.replaceSync(SHADOW_CSS);
}

type MediaElement = HTMLImageElement | HTMLVideoElement;

interface OverlayRecord {
  el: MediaElement;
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

interface VideoTracker {
  video: HTMLVideoElement;
  samples: VideoFrameSample[];
  sampledBuckets: Set<number>;
  timerId: number | null;
  lastForensic: ForensicResult | null;
  sampling: boolean;
  onPlay: () => void;
  onPauseOrSeek: () => void;
}

const overlays = new Map<MediaElement, OverlayRecord>();
const scannedSrcByImage = new WeakMap<HTMLImageElement, string>();
const videoTrackers = new Map<HTMLVideoElement, VideoTracker>();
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

function emptyProvenance(format: ProvenanceResult['format'] = 'unknown'): ProvenanceResult {
  return {
    checked: false,
    format,
    hasC2pa: false,
    hasPngGenMetadata: false,
    digitalSourceType: null,
    generatorName: null,
    cameraMakeModel: null,
    aiVerified: false,
    aiHint: false,
    findings: [],
    summary:
      format === 'video'
        ? 'Keyframe canvas sampling (stream metadata not exposed in DOM)'
        : 'Unavailable (inline or protected stream)',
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

  try {
    ctx.drawImage(img, 0, 0, targetW, targetH);
    const imageData = ctx.getImageData(0, 0, targetW, targetH);
    drewDirectly = true;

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
    return {
      imageData,
      rawBytes,
      jpegCropBase64: dataUrl.split(',')[1],
      width: img.naturalWidth || targetW,
      height: img.naturalHeight || targetH,
    };
  } catch {
    if (drewDirectly) throw new Error('Unexpected canvas failure');
  }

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
    for (const [el, rec] of overlays.entries()) {
      if (!el.isConnected) {
        rec.host.remove();
        overlays.delete(el);
        continue;
      }
      const rect = el.getBoundingClientRect();
      const minW =
        el instanceof HTMLVideoElement
          ? MIN_VIDEO_WIDTH_PX
          : MIN_IMAGE_DIMENSION_PX;
      const minH =
        el instanceof HTMLVideoElement
          ? MIN_VIDEO_HEIGHT_PX
          : MIN_IMAGE_DIMENSION_PX;

      const visible =
        rect.width >= minW &&
        rect.height >= minH &&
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

function formatTimestamp(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

function colorForProb(prob: number): string {
  if (prob >= 0.68) return '#C23B22';
  if (prob <= 0.34) return '#1D6A46';
  return '#A86A14';
}

function renderCardContent(rec: OverlayRecord, settings: ImaCheckSettings): void {
  const { card, verdict } = rec;
  card.replaceChildren();

  const head = document.createElement('div');
  head.className = 'ic-head';

  const headLeft = document.createElement('div');
  headLeft.className = 'ic-head-left';

  const verdictTag = document.createElement('span');
  verdictTag.className = 'ic-verdict-tag';
  verdictTag.setAttribute('data-state', verdict.state);
  verdictTag.textContent = verdict.pillLabel;
  headLeft.append(verdictTag);

  const headRight = document.createElement('div');
  headRight.className = 'ic-head-right';

  const mediaLabel = document.createElement('span');
  mediaLabel.className = 'ic-media-label';
  mediaLabel.textContent =
    verdict.targetKind === 'video'
      ? `Video · ${verdict.forensic.mediaType}`
      : verdict.forensic.mediaType;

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

  headRight.append(mediaLabel, closeBtn);
  head.append(headLeft, headRight);

  const table = document.createElement('div');
  table.className = 'ic-table';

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
    table.append(r);
  };

  addRow(
    'Provenance',
    verdict.provenance.aiVerified
      ? verdict.provenance.generatorName ?? 'C2PA / Gen Chunk'
      : verdict.provenance.hasC2pa
        ? 'C2PA Present'
        : verdict.provenance.digitalSourceType ?? 'None detected',
  );

  const engineTag =
    verdict.forensic.engine === 'onnx'
      ? `ONNX ${verdict.forensic.modelTier}`
      : 'Local Forensic';
  addRow(
    'Neural / ML',
    `${Math.round(verdict.forensic.aiProbability * 100)}% AI (${engineTag})`,
  );
  addRow('Mode', verdict.modeUsed);
  if (verdict.deepCheck) {
    addRow(
      'Deep Check',
      verdict.deepCheck.offlineFallback
        ? 'Offline fallback'
        : `${Math.round((verdict.deepCheck.aiProbability ?? 0) * 100)}% AI`,
    );
  }

  card.append(head, table);

  if (verdict.videoFrames && verdict.videoFrames.length > 0) {
    const framesBox = document.createElement('div');
    framesBox.className = 'ic-frames';

    const title = document.createElement('div');
    title.className = 'ic-frames-title';
    title.textContent = `Keyframes (${verdict.videoFrames.length}/${MAX_VIDEO_FRAMES} · Trimmed Mean + Peak)`;

    const bar = document.createElement('div');
    bar.className = 'ic-frame-bar';

    for (const f of verdict.videoFrames) {
      const cell = document.createElement('div');
      cell.className = 'ic-frame-cell';

      const meter = document.createElement('div');
      meter.className = 'ic-frame-meter';
      const fill = document.createElement('div');
      fill.className = 'ic-frame-fill';
      fill.style.width = `${Math.max(8, Math.round(f.aiProbability * 100))}%`;
      fill.style.background = colorForProb(f.aiProbability);
      meter.append(fill);

      const meta = document.createElement('div');
      meta.className = 'ic-frame-meta';
      const ts = document.createElement('span');
      ts.textContent = formatTimestamp(f.timestampSec);
      const pct = document.createElement('span');
      pct.textContent = `${Math.round(f.aiProbability * 100)}%`;
      meta.append(ts, pct);

      cell.append(meter, meta);
      bar.append(cell);
    }

    framesBox.append(title, bar);
    card.append(framesBox);
  }

  const explain = document.createElement('p');
  explain.className = 'ic-explain';
  explain.textContent = verdict.explanation;

  const consent = document.createElement('div');
  consent.className = 'ic-consent';
  consent.textContent =
    'On-device analysis stays in your browser. Deep Check sends only this hash & resized JPEG crop to your configured server.';

  const actions = document.createElement('div');
  actions.className = 'ic-actions';

  const deepBtn = document.createElement('button');
  deepBtn.type = 'button';
  deepBtn.className = 'ic-btn';
  deepBtn.textContent =
    verdict.deepCheck && !verdict.deepCheck.offlineFallback
      ? 'Re-run Deep Check'
      : 'Deep Check';

  deepBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    deepBtn.disabled = true;
    deepBtn.textContent = 'Checking…';
    const mediaUrl =
      rec.el instanceof HTMLImageElement
        ? getEffectiveImageSrc(rec.el)
        : rec.el.currentSrc || location.href;
    const resp = await sendRuntimeMessage<DeepCheckResult>({
      type: 'DEEP_CHECK_IMAGE',
      imageUrl: mediaUrl,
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
      targetKind: rec.verdict.targetKind,
      provenance: rec.verdict.provenance,
      forensic: rec.verdict.forensic,
      deepCheck: dc,
      modeUsed: rec.verdict.modeUsed,
      videoFrames: rec.verdict.videoFrames,
    });
    updateOverlayVisuals(rec, settings);
    scheduleStatsReport();
  });

  const contribLink = document.createElement('a');
  contribLink.className = 'ic-link';
  const baseContrib = settings.contributeUrl || DEFAULT_CONTRIBUTE_URL;
  const urlObj = new URL(baseContrib);
  urlObj.searchParams.set('verdict', verdict.state);
  urlObj.searchParams.set('media', verdict.forensic.mediaType);
  contribLink.href = urlObj.toString();
  contribLink.target = '_blank';
  contribLink.rel = 'noopener noreferrer';
  contribLink.textContent = 'Report';

  actions.append(deepBtn, contribLink);
  card.append(explain, consent, actions);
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
  el: MediaElement,
  verdict: CalibratedVerdict,
  sha256: string,
  width: number,
  height: number,
  jpegCropBase64: string | undefined,
  settings: ImaCheckSettings,
): void {
  const existing = overlays.get(el);
  if (existing) {
    existing.verdict = verdict;
    existing.sha256Hex = sha256;
    existing.jpegCropBase64 = jpegCropBase64 ?? existing.jpegCropBase64;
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
  pill.title = 'ImaCheck Verification — click for breakdown';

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
    el,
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

  overlays.set(el, rec);
  resizeObs?.observe(el);
  schedulePositionUpdate();
}

async function analyzeImage(img: HTMLImageElement): Promise<void> {
  if (!siteActive || !currentSettings) return;
  if (!isEligibleImage(img)) return;

  const src = getEffectiveImageSrc(img);
  if (scannedSrcByImage.get(img) === src) return;
  scannedSrcByImage.set(img, src);

  try {
    const { imageData, rawBytes, jpegCropBase64, width, height } =
      await extractPixelsAndBytes(img, src);

    const provenance = rawBytes
      ? await inspectLocalProvenance(rawBytes)
      : emptyProvenance('unknown');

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
      targetKind: 'image',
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
        targetKind: 'image',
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

async function sampleTrackedVideo(tracker: VideoTracker): Promise<void> {
  if (!siteActive || !currentSettings) return;
  if (tracker.sampling || tracker.samples.length >= MAX_VIDEO_FRAMES) return;
  if (!isEligibleVideo(tracker.video)) return;

  const bucket = Math.round(tracker.video.currentTime * 4);
  if (tracker.sampledBuckets.has(bucket) && tracker.samples.length > 0) {
    return;
  }

  tracker.sampling = true;
  try {
    const result = await sampleVideoKeyframe(
      tracker.video,
      tracker.samples.length + 1,
      currentSettings.modelTier,
    );
    if (!result) return;

    tracker.sampledBuckets.add(bucket);
    tracker.samples.push(result.sample);
    tracker.lastForensic = result.forensic;

    const aggregated = aggregateVideoFrames(tracker.samples, result.forensic);
    const provenance = emptyProvenance('video');
    const verdict = calibrateVerdict({
      targetKind: 'video',
      provenance,
      forensic: aggregated,
      deepCheck: null,
      modeUsed: currentSettings.defaultMode,
      videoFrames: [...tracker.samples],
    });

    const sha = result.jpegCropBase64
      ? await sha256Hex(base64ToUint8(result.jpegCropBase64))
      : `video_${tracker.samples.length}`;

    mountOverlay(
      tracker.video,
      verdict,
      sha,
      tracker.video.videoWidth || 256,
      tracker.video.videoHeight || 160,
      result.jpegCropBase64,
      currentSettings,
    );
    scheduleStatsReport();

    if (tracker.samples.length >= MAX_VIDEO_FRAMES && tracker.timerId !== null) {
      window.clearInterval(tracker.timerId);
      tracker.timerId = null;
    }
  } finally {
    tracker.sampling = false;
  }
}

function attachVideoTracker(video: HTMLVideoElement): void {
  if (!siteActive || videoTrackers.has(video)) return;

  const tracker: VideoTracker = {
    video,
    samples: [],
    sampledBuckets: new Set<number>(),
    timerId: null,
    lastForensic: null,
    sampling: false,
    onPlay: () => {
      void sampleTrackedVideo(tracker);
      if (
        tracker.timerId === null &&
        tracker.samples.length < MAX_VIDEO_FRAMES
      ) {
        tracker.timerId = window.setInterval(() => {
          if (video.paused || video.ended || !video.isConnected) {
            if (tracker.timerId !== null) {
              window.clearInterval(tracker.timerId);
              tracker.timerId = null;
            }
            return;
          }
          void sampleTrackedVideo(tracker);
        }, VIDEO_SAMPLE_INTERVAL_MS);
      }
    },
    onPauseOrSeek: () => {
      void sampleTrackedVideo(tracker);
    },
  };

  video.addEventListener('play', tracker.onPlay);
  video.addEventListener('loadeddata', tracker.onPauseOrSeek);
  video.addEventListener('seeked', tracker.onPauseOrSeek);
  video.addEventListener('pause', tracker.onPauseOrSeek);

  videoTrackers.set(video, tracker);
  intersectionObs?.observe(video);

  if (video.readyState >= 2) {
    if (!video.paused && !video.ended) {
      tracker.onPlay();
    } else {
      void sampleTrackedVideo(tracker);
    }
  }
}

function detachAllVideoTrackers(): void {
  for (const [video, tracker] of videoTrackers.entries()) {
    if (tracker.timerId !== null) {
      window.clearInterval(tracker.timerId);
    }
    video.removeEventListener('play', tracker.onPlay);
    video.removeEventListener('loadeddata', tracker.onPauseOrSeek);
    video.removeEventListener('seeked', tracker.onPauseOrSeek);
    video.removeEventListener('pause', tracker.onPauseOrSeek);
  }
  videoTrackers.clear();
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
  if (scannedSrcByImage.get(img) === src) return;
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
  if (root instanceof HTMLVideoElement) {
    attachVideoTracker(root);
    return;
  }
  if (root instanceof Element || root instanceof Document) {
    for (const img of root.querySelectorAll('img')) {
      observeImageElement(img);
    }
    for (const vid of root.querySelectorAll('video')) {
      attachVideoTracker(vid);
    }
  }
}

function teardownOverlays(): void {
  queuedImages.clear();
  detachAllVideoTrackers();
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
        if (!entry.isIntersecting) continue;
        if (entry.target instanceof HTMLImageElement) {
          enqueueImage(entry.target);
        } else if (entry.target instanceof HTMLVideoElement) {
          const tracker = videoTrackers.get(entry.target);
          if (tracker) void sampleTrackedVideo(tracker);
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
