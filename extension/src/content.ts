import { calibrateVerdict } from './shared/calibration';
import { scoreImageForensics } from './shared/forensics';
import { tryRunOnnxHook } from './shared/onnxHook';
import { inspectLocalProvenance } from './shared/provenance';
import {
  DEFAULT_CONTRIBUTE_URL,
  type CalibratedState,
  type CalibratedVerdict,
  type ContributeResult,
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
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;
  color-scheme: light dark;
  --ic-bg: #F4F4F5;
  --ic-surface: #FFFFFF;
  --ic-border: #E4E4E7;
  --ic-ink: #09090B;
  --ic-muted: #71717A;
  --ic-ai: #DC2626;
  --ic-uncertain: #D97706;
  --ic-real: #16A34A;
  --ic-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

@media (prefers-color-scheme: dark) {
  :host {
    --ic-bg: #0D0D0F;
    --ic-surface: #18181B;
    --ic-border: #27272A;
    --ic-ink: #FAFAFA;
    --ic-muted: #A1A1AA;
    --ic-ai: #F87171;
    --ic-uncertain: #FBBF24;
    --ic-real: #4ADE80;
  }
}

@supports (color: light-dark(white, black)) {
  :host {
    --ic-bg: light-dark(#F4F4F5, #0D0D0F);
    --ic-surface: light-dark(#FFFFFF, #18181B);
    --ic-border: light-dark(#E4E4E7, #27272A);
    --ic-ink: light-dark(#09090B, #FAFAFA);
    --ic-muted: light-dark(#71717A, #A1A1AA);
    --ic-ai: light-dark(#DC2626, #F87171);
    --ic-uncertain: light-dark(#D97706, #FBBF24);
    --ic-real: light-dark(#16A34A, #4ADE80);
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
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--ic-border);
  background: var(--ic-surface);
  color: var(--ic-ink);
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1.25;
  letter-spacing: -0.01em;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
  cursor: pointer;
  user-select: none;
  transition: transform 120ms ease;
}

.ic-pill:hover {
  transform: translateY(-1px);
}

.ic-pill:focus-visible {
  outline: 2px solid var(--ic-ink);
  outline-offset: 2px;
}

.ic-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  flex-shrink: 0;
}

.ic-pill[data-state="verified_ai"] .ic-dot,
.ic-pill[data-state="likely_ai"] .ic-dot {
  background: var(--ic-ai);
}

.ic-pill[data-state="uncertain"] .ic-dot {
  background: var(--ic-uncertain);
}

.ic-pill[data-state="likely_real"] .ic-dot {
  background: var(--ic-real);
}

.ic-card {
  margin-top: 6px;
  width: 264px;
  padding: 12px 14px;
  border-radius: 14px;
  background: var(--ic-surface);
  color: var(--ic-ink);
  border: 1px solid var(--ic-border);
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
  font-size: 12.5px;
  line-height: 1.4;
  text-align: left;
  display: grid;
  gap: 8px;
}

.ic-card[hidden] {
  display: none;
}

.ic-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.ic-verdict {
  font-weight: 700;
  font-size: 13.5px;
  letter-spacing: -0.01em;
}

.ic-verdict[data-state="verified_ai"],
.ic-verdict[data-state="likely_ai"] {
  color: var(--ic-ai);
}

.ic-verdict[data-state="uncertain"] {
  color: var(--ic-uncertain);
}

.ic-verdict[data-state="likely_real"] {
  color: var(--ic-real);
}

.ic-close {
  appearance: none;
  border: none;
  background: var(--ic-bg);
  color: var(--ic-muted);
  cursor: pointer;
  width: 22px;
  height: 22px;
  border-radius: 999px;
  font-size: 14px;
  line-height: 1;
  display: inline-grid;
  place-items: center;
}

.ic-close:hover {
  color: var(--ic-ink);
}

.ic-reason {
  margin: 0;
  color: var(--ic-muted);
  font-size: 12px;
}

.ic-btn {
  appearance: none;
  width: 100%;
  border: none;
  background: var(--ic-ink);
  color: var(--ic-surface);
  border-radius: 999px;
  padding: 7px 12px;
  font-family: inherit;
  font-size: 12px;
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

.ic-details {
  border-top: 1px solid var(--ic-border);
  padding-top: 6px;
}

.ic-details summary {
  cursor: pointer;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--ic-muted);
  user-select: none;
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.ic-details summary::-webkit-details-marker {
  display: none;
}

.ic-details summary::after {
  content: "›";
  font-size: 14px;
  transition: transform 140ms ease;
}

.ic-details[open] summary::after {
  transform: rotate(90deg);
}

.ic-details-body {
  display: grid;
  gap: 5px;
  margin-top: 8px;
}

.ic-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  font-size: 11.5px;
}

.ic-row-k {
  color: var(--ic-muted);
}

.ic-row-v {
  font-family: var(--ic-mono);
  font-size: 11px;
  font-weight: 600;
  text-align: right;
  word-break: break-word;
}

.ic-frame-bar {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 4px;
  margin: 4px 0;
}

.ic-frame-cell {
  display: grid;
  gap: 2px;
}

.ic-frame-meter {
  height: 4px;
  border-radius: 999px;
  background: var(--ic-bg);
  overflow: hidden;
}

.ic-frame-fill {
  height: 100%;
  border-radius: 999px;
}

.ic-frame-meta {
  font-family: var(--ic-mono);
  font-size: 9.5px;
  color: var(--ic-muted);
  text-align: center;
}

.ic-report {
  display: inline-block;
  margin-top: 2px;
  color: var(--ic-muted);
  font-size: 11.5px;
  font-weight: 600;
  text-decoration: none;
}

.ic-report:hover {
  color: var(--ic-ink);
  text-decoration: underline;
}

.ic-contrib {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding-top: 6px;
  border-top: 1px solid var(--ic-border);
}

.ic-contrib-label {
  font-size: 11px;
  font-weight: 600;
  color: var(--ic-muted);
}

.ic-contrib-btns {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.ic-contrib-btn {
  appearance: none;
  border: 1px solid var(--ic-border);
  background: var(--ic-bg);
  color: var(--ic-ink);
  border-radius: 999px;
  padding: 3px 10px;
  font-family: inherit;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}

.ic-contrib-btn[data-label="real"]:hover {
  border-color: var(--ic-real);
  color: var(--ic-real);
}

.ic-contrib-btn[data-label="ai"]:hover {
  border-color: var(--ic-ai);
  color: var(--ic-ai);
}

.ic-contrib-btn:disabled {
  opacity: 0.55;
  cursor: wait;
}

.ic-contrib-status {
  font-size: 11px;
  font-weight: 600;
  color: var(--ic-muted);
}

.ic-contrib-status[data-live="true"] {
  color: var(--ic-real);
}

.ic-contrib-status[data-err="true"] {
  color: var(--ic-ai);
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
    summary: format === 'video' ? 'Frame stream' : 'None',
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

function resolveManifestInputSize(settings: ImaCheckSettings): number {
  const m = settings.latestManifest;
  if (!m) return 224;
  return settings.modelTier === 'standard'
    ? (m.standardInputSize ?? 224)
    : (m.liteInputSize ?? 224);
}

async function extractPixelsAndBytes(
  img: HTMLImageElement,
  src: string,
  targetInputSize = 224,
): Promise<{
  imageData: ImageData;
  rawBytes: Uint8Array | null;
  jpegCropBase64?: string;
  width: number;
  height: number;
}> {
  const initialW = img.naturalWidth || 256;
  const initialH = img.naturalHeight || 256;
  const initialMinDim = Math.min(initialW, initialH);
  const canvasSize = Math.min(
    Math.max(256, targetInputSize),
    Math.max(64, initialMinDim),
  );
  const canvas = document.createElement('canvas');
  canvas.width = canvasSize;
  canvas.height = canvasSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Canvas 2D unavailable.');
  }

  let rawBytes: Uint8Array | null = null;
  let drewDirectly = false;

  try {
    const sx = Math.floor((initialW - initialMinDim) / 2);
    const sy = Math.floor((initialH - initialMinDim) / 2);
    ctx.drawImage(
      img,
      sx,
      sy,
      initialMinDim,
      initialMinDim,
      0,
      0,
      canvasSize,
      canvasSize,
    );
    const imageData = ctx.getImageData(0, 0, canvasSize, canvasSize);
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
      width: img.naturalWidth || canvasSize,
      height: img.naturalHeight || canvasSize,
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
    const bmpMinDim = Math.min(bitmap.width, bitmap.height);
    const bmpCanvasSize = Math.min(
      Math.max(256, targetInputSize),
      Math.max(64, bmpMinDim),
    );
    canvas.width = bmpCanvasSize;
    canvas.height = bmpCanvasSize;
    const sx = Math.floor((bitmap.width - bmpMinDim) / 2);
    const sy = Math.floor((bitmap.height - bmpMinDim) / 2);
    ctx.drawImage(
      bitmap,
      sx,
      sy,
      bmpMinDim,
      bmpMinDim,
      0,
      0,
      bmpCanvasSize,
      bmpCanvasSize,
    );
    const imageData = ctx.getImageData(0, 0, bmpCanvasSize, bmpCanvasSize);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.82);
    return {
      imageData,
      rawBytes,
      jpegCropBase64: dataUrl.split(',')[1],
      width: bitmap.width || bmpCanvasSize,
      height: bitmap.height || bmpCanvasSize,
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

function colorForProb(prob: number): string {
  if (prob >= 0.68) return '#DC2626';
  if (prob <= 0.34) return '#16A34A';
  return '#D97706';
}

function renderCardContent(rec: OverlayRecord, settings: ImaCheckSettings): void {
  const { card, verdict } = rec;
  card.replaceChildren();

  const head = document.createElement('div');
  head.className = 'ic-head';

  const verdictLabel = document.createElement('span');
  verdictLabel.className = 'ic-verdict';
  verdictLabel.setAttribute('data-state', verdict.state);
  verdictLabel.textContent = verdict.pillLabel;

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'ic-close';
  closeBtn.setAttribute('aria-label', 'Close');
  closeBtn.textContent = '×';
  closeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    rec.expanded = false;
    card.hidden = true;
    rec.pill.setAttribute('aria-expanded', 'false');
  });

  head.append(verdictLabel, closeBtn);

  const reason = document.createElement('p');
  reason.className = 'ic-reason';
  reason.textContent = verdict.explanation;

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

  const details = document.createElement('details');
  details.className = 'ic-details';
  const summary = document.createElement('summary');
  summary.textContent = 'Details';

  const body = document.createElement('div');
  body.className = 'ic-details-body';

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
    body.append(r);
  };

  addRow(
    'Provenance',
    verdict.provenance.aiVerified
      ? verdict.provenance.generatorName ?? 'C2PA AI'
      : verdict.provenance.hasC2pa
        ? 'C2PA'
        : verdict.provenance.digitalSourceType ?? 'None',
  );
  addRow(
    'Model',
    verdict.forensic.engine === 'onnx'
      ? `ONNX ${verdict.forensic.modelTier}`
      : 'Local Forensic',
  );
  addRow('Media Type', verdict.forensic.mediaType);

  if (verdict.videoFrames && verdict.videoFrames.length > 0) {
    const bar = document.createElement('div');
    bar.className = 'ic-frame-bar';
    for (const f of verdict.videoFrames) {
      const cell = document.createElement('div');
      cell.className = 'ic-frame-cell';
      const meter = document.createElement('div');
      meter.className = 'ic-frame-meter';
      const fill = document.createElement('div');
      fill.className = 'ic-frame-fill';
      fill.style.width = `${Math.max(10, Math.round(f.aiProbability * 100))}%`;
      fill.style.background = colorForProb(f.aiProbability);
      meter.append(fill);

      const meta = document.createElement('div');
      meta.className = 'ic-frame-meta';
      meta.textContent = `${Math.round(f.aiProbability * 100)}%`;

      cell.append(meter, meta);
      bar.append(cell);
    }
    body.append(bar);
  }

  const reportLink = document.createElement('a');
  reportLink.className = 'ic-report';
  const baseContrib = settings.contributeUrl || DEFAULT_CONTRIBUTE_URL;
  const urlObj = new URL(baseContrib);
  urlObj.searchParams.set('verdict', verdict.state);
  urlObj.searchParams.set('media', verdict.forensic.mediaType);
  reportLink.href = urlObj.toString();
  reportLink.target = '_blank';
  reportLink.rel = 'noopener noreferrer';
  reportLink.textContent = 'Report wrong';

  body.append(reportLink);
  details.append(summary, body);
  card.append(head, reason, deepBtn);

  if (settings.deviceToken?.trim()) {
    const contribRow = document.createElement('div');
    contribRow.className = 'ic-contrib';

    const contribLabel = document.createElement('span');
    contribLabel.className = 'ic-contrib-label';
    contribLabel.textContent = 'Contribute';

    const contribBtns = document.createElement('div');
    contribBtns.className = 'ic-contrib-btns';

    const statusEl = document.createElement('span');
    statusEl.className = 'ic-contrib-status';
    statusEl.hidden = true;

    const sendContribution = async (label: 'real' | 'ai') => {
      realBtn.disabled = true;
      aiBtn.disabled = true;
      statusEl.hidden = false;
      statusEl.removeAttribute('data-live');
      statusEl.removeAttribute('data-err');
      statusEl.textContent = 'Sending…';
      contribBtns.hidden = true;

      const mediaUrl =
        rec.el instanceof HTMLImageElement
          ? getEffectiveImageSrc(rec.el)
          : rec.el.currentSrc || location.href;

      const resp = await sendRuntimeMessage<ContributeResult>({
        type: 'CONTRIBUTE_MEDIA',
        label,
        imageBase64Jpeg: rec.jpegCropBase64,
        imageUrl: mediaUrl,
        sha256Hex: rec.sha256Hex,
        mediaType: rec.verdict.forensic.mediaType,
        sourceApp: location.hostname || 'unknown',
        localScore: rec.verdict.forensic.aiProbability,
      });

      if (resp.ok && resp.data.ok) {
        statusEl.textContent = resp.data.statusLabel;
        if (resp.data.appliedLive) {
          statusEl.setAttribute('data-live', 'true');
        }
      } else {
        const errMsg = resp.ok ? resp.data.error : resp.error;
        statusEl.textContent = errMsg || 'Failed';
        statusEl.setAttribute('data-err', 'true');
        contribBtns.hidden = false;
        realBtn.disabled = false;
        aiBtn.disabled = false;
      }
    };

    const realBtn = document.createElement('button');
    realBtn.type = 'button';
    realBtn.className = 'ic-contrib-btn';
    realBtn.setAttribute('data-label', 'real');
    realBtn.textContent = 'Real';
    realBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      void sendContribution('real');
    });

    const aiBtn = document.createElement('button');
    aiBtn.type = 'button';
    aiBtn.className = 'ic-contrib-btn';
    aiBtn.setAttribute('data-label', 'ai');
    aiBtn.textContent = 'AI';
    aiBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      void sendContribution('ai');
    });

    contribBtns.append(realBtn, aiBtn);
    contribRow.append(contribLabel, contribBtns, statusEl);
    card.append(contribRow);
  }

  card.append(details);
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
  card.setAttribute('aria-label', 'ImaCheck result');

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

  const publishInspection = () => {
    const mediaUrl =
      rec.el instanceof HTMLImageElement
        ? getEffectiveImageSrc(rec.el)
        : rec.el.currentSrc || location.href;
    void sendRuntimeMessage({
      type: 'SET_ACTIVE_INSPECTION',
      inspection: {
        imageUrl: mediaUrl,
        imageBase64Jpeg: rec.jpegCropBase64,
        sha256Hex: rec.sha256Hex,
        mediaType: rec.verdict.forensic.mediaType,
        sourceApp: location.hostname || 'unknown',
        localScore: rec.verdict.forensic.aiProbability,
        pillLabel: rec.verdict.pillLabel,
      },
    });
  };

  pill.addEventListener('click', (e) => {
    e.stopPropagation();
    e.preventDefault();
    rec.expanded = !rec.expanded;
    card.hidden = !rec.expanded;
    pill.setAttribute('aria-expanded', String(rec.expanded));
    if (rec.expanded) {
      publishInspection();
    }
  });

  renderCardContent(rec, settings);
  wrap.append(pill, card);
  shadow.append(wrap);
  document.documentElement.append(host);

  overlays.set(el, rec);
  resizeObs?.observe(el);
  publishInspection();
  schedulePositionUpdate();
}

async function analyzeImage(img: HTMLImageElement): Promise<void> {
  if (!siteActive || !currentSettings) return;
  if (!isEligibleImage(img)) return;

  const src = getEffectiveImageSrc(img);
  if (scannedSrcByImage.get(img) === src) return;
  scannedSrcByImage.set(img, src);

  try {
    const inputSize = resolveManifestInputSize(currentSettings);
    const { imageData, rawBytes, jpegCropBase64, width, height } =
      await extractPixelsAndBytes(img, src, inputSize);

    const provenance = rawBytes
      ? await inspectLocalProvenance(rawBytes)
      : emptyProvenance('unknown');

    const baselineForensic = scoreImageForensics(imageData);
    const onnxForensic = await tryRunOnnxHook(
      imageData,
      currentSettings.modelTier,
      baselineForensic.mediaType,
      baselineForensic.signals,
      inputSize,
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
    const inputSize = resolveManifestInputSize(currentSettings);
    const result = await sampleVideoKeyframe(
      tracker.video,
      tracker.samples.length + 1,
      currentSettings.modelTier,
      inputSize,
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
