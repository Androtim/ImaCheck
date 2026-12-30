import {
  combineVerdict,
  extractLightweightImageFeatures,
  parseProvenance,
  stripSensitiveMetadata,
  type CombinedVerdict,
  type MediaType,
  type MlPrediction,
  type ModelTier,
  type ProvenanceResult,
} from '@imacheck/core';

export interface ForensicSignalMetric {
  id: string;
  label: string;
  score: number; // 0..100 visual intensity
  detail: string;
}

export interface LocalAnalysisBundle {
  fileName: string;
  mimeType: string;
  byteLength: number;
  width: number;
  height: number;
  sha256: string;
  previewDataUrl: string;
  strippedThumbnailDataUrl: string;
  rawBytes: Uint8Array;
  strippedBytes: Uint8Array;
  embedding: number[];
  provenance: ProvenanceResult;
  localMl: MlPrediction;
  verdict: CombinedVerdict;
  forensicMetrics: ForensicSignalMetric[];
  sourceMode: 'upload' | 'camera';
  analyzedAtMs: number;
  durationMs: number;
}

export interface DetectedRect {
  x: number; // normalized 0..1
  y: number; // normalized 0..1
  w: number; // normalized 0..1
  h: number; // normalized 0..1
  confidence: number; // 0..1
}

function clamp01(n: number): number {
  if (!Number.isFinite(n)) return 0.5;
  return Math.max(0, Math.min(1, n));
}

function sigmoid(x: number): number {
  if (x >= 20) return 1;
  if (x <= -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

export async function computeSha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest('SHA-256', copy.buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

export function uint8ToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, i + chunkSize);
    parts.push(String.fromCharCode(...sub));
  }
  return btoa(parts.join(''));
}

async function decodeImageElement(bytes: Uint8Array, mimeType: string): Promise<HTMLImageElement> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: mimeType || 'image/jpeg' });
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = 'async';
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Unsupported or corrupted image file.'));
      img.src = url;
    });
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function createThumbnailDataUrl(
  bytes: Uint8Array,
  mimeType: string,
  maxDim = 320,
  quality = 0.72,
): Promise<string> {
  const img = await decodeImageElement(bytes, mimeType);
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
  const w = Math.max(1, Math.round((img.naturalWidth || 1) * scale));
  const h = Math.max(1, Math.round((img.naturalHeight || 1) * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(img, 0, 0, w, h);
  let dataUrl = canvas.toDataURL('image/jpeg', quality);
  // Ensure under firebase-blueprint.json maxLength (100,000 chars)
  if (dataUrl.length > 92000) {
    dataUrl = canvas.toDataURL('image/jpeg', 0.5);
  }
  return dataUrl;
}

/**
 * Estimates the 5-class domain MediaType from raw RGBA statistics,
 * 64-dim forensic features, and capture source context.
 */
function estimateMediaType(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  features: Float32Array,
  sourceMode: 'upload' | 'camera',
  hintPhotoOfScreen: boolean,
): { mediaType: MediaType; flatRatio: number; moireScore: number; sharpTextRatio: number } {
  const pixelCount = width * height;
  const stride = Math.max(1, Math.floor(pixelCount / 16000));
  let flatCount = 0;
  let highContrastEdges = 0;
  let highSatCount = 0;
  let sampleCount = 0;

  for (let y = 1; y < height - 1; y += Math.max(1, Math.round(Math.sqrt(stride)))) {
    for (let x = 1; x < width - 1; x += Math.max(1, Math.round(Math.sqrt(stride)))) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx]!;
      const g = rgba[idx + 1]!;
      const b = rgba[idx + 2]!;
      const rR = rgba[idx + 4]!;
      const gR = rgba[idx + 5]!;
      const bR = rgba[idx + 6]!;
      const rD = rgba[idx + width * 4]!;
      const gD = rgba[idx + width * 4 + 1]!;
      const bD = rgba[idx + width * 4 + 2]!;

      const diff =
        Math.abs(r - rR) +
        Math.abs(g - gR) +
        Math.abs(b - bR) +
        Math.abs(r - rD) +
        Math.abs(g - gD) +
        Math.abs(b - bD);

      if (diff <= 3) flatCount++;
      if (diff >= 190) highContrastEdges++;

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      if (sat > 0.65 && maxC > 60) highSatCount++;

      sampleCount++;
    }
  }

  const denom = Math.max(1, sampleCount);
  const flatRatio = flatCount / denom;
  const sharpTextRatio = highContrastEdges / denom;
  const highSatRatio = highSatCount / denom;

  // Features 44..55 encode JPEG 8x8 blockiness, 4x4 periodicity, 2x2 checkerboard energy
  const periodicEnergy = Math.abs(features[48] ?? 0) + Math.abs(features[49] ?? 0) + Math.abs(features[52] ?? 0);
  const moireScore = clamp01(periodicEnergy * 0.45);

  if (hintPhotoOfScreen || (sourceMode === 'camera' && moireScore > 0.42)) {
    return { mediaType: 'photo_of_screen', flatRatio, moireScore, sharpTextRatio };
  }
  if (flatRatio > 0.46 && sharpTextRatio > 0.03) {
    return { mediaType: 'screenshot_ui', flatRatio, moireScore, sharpTextRatio };
  }
  if (sharpTextRatio > 0.065 && flatRatio > 0.16 && flatRatio <= 0.46) {
    return { mediaType: 'meme_text', flatRatio, moireScore, sharpTextRatio };
  }
  if (highSatRatio > 0.42 && flatRatio > 0.22) {
    return { mediaType: 'art_3d_game', flatRatio, moireScore, sharpTextRatio };
  }
  return { mediaType: 'photo', flatRatio, moireScore, sharpTextRatio };
}

/**
 * Calibrated on-device Layer 1 forensic estimator operating on the canonical
 * 64-dimensional feature vector from `@imacheck/core`.
 */
function scoreFromForensicFeatures(
  features: Float32Array,
  mediaType: MediaType,
  modelTier: ModelTier,
  modelVersion: string,
  flatRatio: number,
  moireScore: number,
): { mlPrediction: MlPrediction; metrics: ForensicSignalMetric[] } {
  // Feature slices from extractLightweightImageFeatures:
  // [0..15]: Multi-scale Laplacian high-frequency stats
  // [16..27]: RGB noise residual variances & cross-channel correlations
  // [28..43]: 8-bin Saturation + 8-bin Luminance histograms
  // [44..55]: 8x8 JPEG blockiness, 4x4 grid periodicity, 2x2 checkerboard energy
  // [56..63]: Spatial 4x4 patch heterogeneity & noise-floor quantiles
  let hfEnergy = 0;
  for (let i = 0; i < 16; i++) hfEnergy += Math.abs(features[i] ?? 0);
  hfEnergy /= 16;

  let chromaCorr = 0;
  for (let i = 16; i < 28; i++) chromaCorr += features[i] ?? 0;
  chromaCorr /= 12;

  let satEntropy = 0;
  for (let i = 28; i < 36; i++) {
    const p = Math.max(1e-6, Math.abs(features[i] ?? 0));
    satEntropy -= p * Math.log2(p);
  }

  let gridArtifact = 0;
  for (let i = 44; i < 56; i++) gridArtifact += Math.abs(features[i] ?? 0);
  gridArtifact /= 12;

  let patchHetero = 0;
  for (let i = 56; i < 64; i++) patchHetero += Math.abs(features[i] ?? 0);
  patchHetero /= 8;

  // Calibrated conservative logit that stays honest (never claims 99% from pixels alone).
  // Smooth high-frequency rolloff + uniform noise floor + strong 2x2/4x4 grid artifacts push score higher;
  // organic multi-scale variance + natural patch heterogeneity push score lower.
  const smoothnessSignal = clamp01(1 - hfEnergy * 1.35);
  const uniformitySignal = clamp01(1 - patchHetero * 1.4);
  const gridSignal = clamp01(gridArtifact * 1.8);
  const chromaSignal = clamp01(0.5 + chromaCorr * 0.6);

  let rawLogit =
    (smoothnessSignal - 0.5) * 1.45 +
    (uniformitySignal - 0.48) * 1.15 +
    (gridSignal - 0.45) * 0.95 +
    (chromaSignal - 0.5) * 0.55;

  // Dampen toward uncertain for difficult non-photo domains so we avoid false accusations
  if (mediaType === 'photo_of_screen' || mediaType === 'screenshot_ui' || mediaType === 'meme_text') {
    rawLogit *= 0.55;
  } else if (mediaType === 'art_3d_game') {
    rawLogit *= 0.72;
  }

  const aiProbability = clamp01(sigmoid(rawLogit));
  // Conservative confidence reflects on-device statistical uncertainty
  const distanceFromHalf = Math.abs(aiProbability - 0.5);
  const baseConf = mediaType === 'photo' ? 0.56 + distanceFromHalf * 0.72 : 0.42 + distanceFromHalf * 0.52;
  const confidence = clamp01(Math.min(0.88, baseConf));

  const metrics: ForensicSignalMetric[] = [
    {
      id: 'hf_residual',
      label: 'High-Frequency Texture Roll-off',
      score: Math.round(smoothnessSignal * 100),
      detail:
        smoothnessSignal > 0.62
          ? 'Unusually smooth micro-texture relative to natural optical noise.'
          : 'Micro-texture variance consistent with organic detail.',
    },
    {
      id: 'spatial_uniformity',
      label: 'Noise-Floor Homogeneity',
      score: Math.round(uniformitySignal * 100),
      detail:
        uniformitySignal > 0.6
          ? 'Uniform noise distribution across spatial patches.'
          : 'Natural spatial heterogeneity across highlight and shadow zones.',
    },
    {
      id: 'grid_periodicity',
      label: 'Upsampling & Grid Periodicity',
      score: Math.round(gridSignal * 100),
      detail:
        moireScore > 0.4
          ? 'Periodic subpixel/grid pattern detected (possible screen capture or upscaler).'
          : gridSignal > 0.58
            ? 'Mild periodic 2x2 / 4x4 spatial artifacts observed.'
            : 'No strong upsampling checkerboard periodicity detected.',
    },
    {
      id: 'chromatic_balance',
      label: 'Cross-Channel Color Residual',
      score: Math.round(chromaSignal * 100),
      detail: `Color channel correlation index (${flatRatio > 0.4 ? 'high flat UI regions' : `saturation entropy ${satEntropy.toFixed(2)}`}).`,
    },
  ];

  return {
    mlPrediction: {
      aiProbability,
      confidence,
      mediaType,
      modelVersion,
      modelTier,
      embedding: Array.from(features),
      featuresSummary: {
        hfEnergy: Number(hfEnergy.toFixed(4)),
        patchHeterogeneity: Number(patchHetero.toFixed(4)),
        gridArtifact: Number(gridArtifact.toFixed(4)),
        chromaCorrelation: Number(chromaCorr.toFixed(4)),
      },
    },
    metrics,
  };
}

export async function analyzeImageLocally(options: {
  bytes: Uint8Array;
  fileName: string;
  mimeType: string;
  sourceMode: 'upload' | 'camera';
  modelTier: ModelTier;
  modelVersion: string;
  hintPhotoOfScreen?: boolean;
}): Promise<LocalAnalysisBundle> {
  const started = performance.now();
  const {
    bytes,
    fileName,
    mimeType,
    sourceMode,
    modelTier,
    modelVersion,
    hintPhotoOfScreen = false,
  } = options;

  // Layer 0: 100% local C2PA / PNG / XMP / EXIF provenance parsing
  const provenance = parseProvenance(bytes);
  const strippedBytes = stripSensitiveMetadata(bytes);
  const sha256 = await computeSha256Hex(strippedBytes);

  // Decode & extract 64-dim forensic feature vector
  const img = await decodeImageElement(bytes, mimeType);
  const naturalWidth = img.naturalWidth || 1;
  const naturalHeight = img.naturalHeight || 1;

  const maxSide = 512;
  const scale = Math.min(1, maxSide / Math.max(naturalWidth, naturalHeight));
  const w = Math.max(16, Math.round(naturalWidth * scale));
  const h = Math.max(16, Math.round(naturalHeight * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context is unavailable in this browser.');
  ctx.drawImage(img, 0, 0, w, h);

  const imageData = ctx.getImageData(0, 0, w, h);
  const features = extractLightweightImageFeatures(imageData.data, w, h);

  const { mediaType, flatRatio, moireScore } = estimateMediaType(
    imageData.data,
    w,
    h,
    features,
    sourceMode,
    hintPhotoOfScreen,
  );

  const { mlPrediction, metrics } = scoreFromForensicFeatures(
    features,
    mediaType,
    modelTier,
    modelVersion,
    flatRatio,
    moireScore,
  );

  const verdict = combineVerdict(provenance, mlPrediction);

  // Build preview + compact EXIF-stripped thumbnail
  const previewDataUrl = canvas.toDataURL('image/jpeg', 0.88);
  const strippedThumbnailDataUrl = await createThumbnailDataUrl(strippedBytes, mimeType, 280, 0.72);

  return {
    fileName,
    mimeType,
    byteLength: bytes.byteLength,
    width: naturalWidth,
    height: naturalHeight,
    sha256,
    previewDataUrl,
    strippedThumbnailDataUrl,
    rawBytes: bytes,
    strippedBytes,
    embedding: Array.from(features),
    provenance,
    localMl: mlPrediction,
    verdict,
    forensicMetrics: metrics,
    sourceMode,
    analyzedAtMs: Date.now(),
    durationMs: Math.max(1, Math.round(performance.now() - started)),
  };
}

/**
 * Lightweight real-time Sobel edge & row/column energy projection detector
 * for highlighting a dominant screen, monitor, or printed photo rectangle in the camera viewfinder.
 */
export function detectScreenRectangle(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): DetectedRect | null {
  if (width < 32 || height < 32) return null;

  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = 0.299 * rgba[p]! + 0.587 * rgba[p + 1]! + 0.114 * rgba[p + 2]!;
  }

  const rowEnergy = new Float32Array(height);
  const colEnergy = new Float32Array(width);
  let totalEdge = 0;

  for (let y = 1; y < height - 1; y++) {
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      const tl = gray[rowOff - width + x - 1]!;
      const tc = gray[rowOff - width + x]!;
      const tr = gray[rowOff - width + x + 1]!;
      const ml = gray[rowOff + x - 1]!;
      const mr = gray[rowOff + x + 1]!;
      const bl = gray[rowOff + width + x - 1]!;
      const bc = gray[rowOff + width + x]!;
      const br = gray[rowOff + width + x + 1]!;

      const gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const absGx = Math.abs(gx);
      const absGy = Math.abs(gy);
      const mag = absGx + absGy;

      if (mag > 95) {
        // Horizontal edges contribute to top/bottom borders; vertical edges to left/right borders
        if (absGy > absGx * 1.15) rowEnergy[y] += absGy;
        if (absGx > absGy * 1.15) colEnergy[x] += absGx;
        totalEdge += mag;
      }
    }
  }

  if (totalEdge < width * height * 2.5) return null;

  // Find strongest top, bottom, left, right border peaks in outer 5%..45% margins
  const findPeak = (arr: Float32Array, start: number, end: number): { idx: number; val: number } => {
    let bestIdx = start;
    let bestVal = -1;
    for (let i = start; i <= end; i++) {
      const v =
        (arr[Math.max(0, i - 1)] ?? 0) * 0.25 +
        (arr[i] ?? 0) * 0.5 +
        (arr[Math.min(arr.length - 1, i + 1)] ?? 0) * 0.25;
      if (v > bestVal) {
        bestVal = v;
        bestIdx = i;
      }
    }
    return { idx: bestIdx, val: bestVal };
  };

  const marginX = Math.max(3, Math.floor(width * 0.04));
  const marginY = Math.max(3, Math.floor(height * 0.04));
  const top = findPeak(rowEnergy, marginY, Math.floor(height * 0.42));
  const bottom = findPeak(rowEnergy, Math.floor(height * 0.58), height - marginY - 1);
  const left = findPeak(colEnergy, marginX, Math.floor(width * 0.42));
  const right = findPeak(colEnergy, Math.floor(width * 0.58), width - marginX - 1);

  const avgRow = rowEnergy.reduce((a, b) => a + b, 0) / height;
  const avgCol = colEnergy.reduce((a, b) => a + b, 0) / width;

  const topRatio = avgRow > 0 ? top.val / avgRow : 0;
  const botRatio = avgRow > 0 ? bottom.val / avgRow : 0;
  const leftRatio = avgCol > 0 ? left.val / avgCol : 0;
  const rightRatio = avgCol > 0 ? right.val / avgCol : 0;

  const wNorm = (right.idx - left.idx) / width;
  const hNorm = (bottom.idx - top.idx) / height;

  if (wNorm < 0.22 || hNorm < 0.22 || wNorm > 0.94 || hNorm > 0.94) {
    return null;
  }

  const peakStrength = (topRatio + botRatio + leftRatio + rightRatio) / 4;
  if (peakStrength < 1.55) return null;

  const confidence = clamp01((peakStrength - 1.3) / 3.2);
  return {
    x: left.idx / width,
    y: top.idx / height,
    w: wNorm,
    h: hNorm,
    confidence,
  };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const MEDIA_TYPE_LABELS: Record<MediaType, string> = {
  photo: 'Photograph',
  screenshot_ui: 'Screenshot / UI',
  meme_text: 'Meme / Text Overlay',
  art_3d_game: '3D Render / Illustration / Game',
  photo_of_screen: 'Photo of Screen',
};
