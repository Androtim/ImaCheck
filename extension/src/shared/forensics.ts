import type { ForensicResult, ForensicSignals, MediaType } from './types';

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/**
 * Classifies an image patch into MediaType (`Photo`, `Screenshot/UI`, `Meme`, `3D/Game`)
 * using lightweight spatial, histogram, and axis-aligned edge heuristics.
 */
function classifyMediaType(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): { mediaType: MediaType; flatColorRatio: number } {
  const totalPixels = width * height;
  if (totalPixels === 0) {
    return { mediaType: 'Photo', flatColorRatio: 0 };
  }

  // Quantized 4-bit-per-channel color histogram (4096 buckets) + flat-run detection
  const buckets = new Uint32Array(4096);
  let flatTransitions = 0;
  let axisStrongEdges = 0;
  let nearWhiteOrBlack = 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x++) {
      const i = rowOff + x * 4;
      const r = rgba[i];
      const g = rgba[i + 1];
      const b = rgba[i + 2];

      const qr = r >> 4;
      const qg = g >> 4;
      const qb = b >> 4;
      buckets[(qr << 8) | (qg << 4) | qb]++;

      if ((r > 242 && g > 242 && b > 242) || (r < 14 && g < 14 && b < 14)) {
        nearWhiteOrBlack++;
      }

      if (x > 0) {
        const prev = i - 4;
        const dr = Math.abs(r - rgba[prev]);
        const dg = Math.abs(g - rgba[prev + 1]);
        const db = Math.abs(b - rgba[prev + 2]);
        const diff = dr + dg + db;
        if (diff <= 3) flatTransitions++;
        if (diff > 180) axisStrongEdges++;
      }
    }
  }

  // Top 8 quantized buckets concentration
  let max1 = 0;
  let max2 = 0;
  let max3 = 0;
  let activeBuckets = 0;
  for (let k = 0; k < 4096; k++) {
    const c = buckets[k];
    if (c > 0) activeBuckets++;
    if (c > max1) {
      max3 = max2;
      max2 = max1;
      max1 = c;
    } else if (c > max2) {
      max3 = max2;
      max2 = c;
    } else if (c > max3) {
      max3 = c;
    }
  }

  const top3Ratio = (max1 + max2 + max3) / totalPixels;
  const flatColorRatio = flatTransitions / Math.max(1, totalPixels - height);
  const crispEdgeRatio = axisStrongEdges / totalPixels;
  const extremeBwRatio = nearWhiteOrBlack / totalPixels;

  if (flatColorRatio > 0.52 && (top3Ratio > 0.42 || activeBuckets < 260)) {
    return { mediaType: 'Screenshot/UI', flatColorRatio };
  }
  if (extremeBwRatio > 0.24 && crispEdgeRatio > 0.035) {
    return { mediaType: 'Meme', flatColorRatio };
  }
  if (flatColorRatio > 0.36 && activeBuckets < 520) {
    return { mediaType: '3D/Game', flatColorRatio };
  }
  return { mediaType: 'Photo', flatColorRatio };
}

/**
 * Pure on-device Canvas 2D forensic pixel scorer.
 * Extracts:
 *  1) High-frequency Laplacian residual attenuation vs mid-frequency energy
 *  2) 8x8 block noise variance uniformity (camera sensor shot-noise check)
 *  3) Saturation & chrominance anomaly
 *  4) Edge micro-contrast sharpness ratio
 */
export function scoreImageForensics(imageData: ImageData): ForensicResult {
  const start = performance.now();
  const { width, height, data } = imageData;
  const n = width * height;

  if (n < 64 || width < 16 || height < 16) {
    return {
      engine: 'canvas-forensic',
      modelTier: 'builtin',
      aiProbability: 0.5,
      confidence: 0.1,
      mediaType: 'Photo',
      signals: {
        highFreqAttenuation: 0.5,
        noiseUniformity: 0.5,
        saturationAnomaly: 0.5,
        edgeMicroContrast: 0.5,
        flatColorRatio: 0,
      },
      elapsedMs: performance.now() - start,
    };
  }

  const luma = new Float32Array(n);
  let satSum = 0;
  let highSatCount = 0;

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = data[p] / 255;
    const g = data[p + 1] / 255;
    const b = data[p + 2] / 255;
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;

    const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
    const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    satSum += sat;
    if (sat > 0.72) highSatCount++;
  }

  // Laplacian & Sobel micro-contrast energy on interior pixels
  let lapSum = 0;
  let lapSqSum = 0;
  let gradSum = 0;
  let count = 0;

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      const c = luma[idx];
      const lap =
        luma[idx - 1] +
        luma[idx + 1] +
        luma[idx - width] +
        luma[idx + width] -
        4 * c;
      const gx = luma[idx + 1] - luma[idx - 1];
      const gy = luma[idx + width] - luma[idx - width];
      const grad = Math.hypot(gx, gy);

      const absLap = Math.abs(lap);
      lapSum += absLap;
      lapSqSum += lap * lap;
      gradSum += grad;
      count++;
    }
  }

  const meanLap = lapSum / Math.max(1, count);
  const meanGrad = gradSum / Math.max(1, count);
  const lapRms = Math.sqrt(lapSqSum / Math.max(1, count));

  // Ratio of fine-detail residual to edge gradient:
  // Real camera photos usually preserve higher fine sensor noise relative to macro edges.
  const hfToEdgeRatio = meanLap / Math.max(0.008, meanGrad);
  const highFreqAttenuation = clamp01(1 - (hfToEdgeRatio - 0.35) / 0.95);

  // 8x8 block residual variance uniformity
  const blockSize = 8;
  const blockVars: number[] = [];
  for (let by = 1; by + blockSize < height - 1; by += blockSize) {
    for (let bx = 1; bx + blockSize < width - 1; bx += blockSize) {
      let sum = 0;
      let sumSq = 0;
      let bc = 0;
      for (let dy = 0; dy < blockSize; dy++) {
        const row = (by + dy) * width;
        for (let dx = 0; dx < blockSize; dx++) {
          const idx = row + bx + dx;
          const lap =
            luma[idx - 1] +
            luma[idx + 1] +
            luma[idx - width] +
            luma[idx + width] -
            4 * luma[idx];
          sum += lap;
          sumSq += lap * lap;
          bc++;
        }
      }
      const m = sum / bc;
      const v = Math.max(0, sumSq / bc - m * m);
      blockVars.push(v);
    }
  }

  let bvMean = 0;
  for (const v of blockVars) bvMean += v;
  bvMean /= Math.max(1, blockVars.length);

  let bvStd = 0;
  for (const v of blockVars) bvStd += (v - bvMean) * (v - bvMean);
  bvStd = Math.sqrt(bvStd / Math.max(1, blockVars.length));

  // Coefficient of variation of noise across blocks
  const cov = bvStd / Math.max(1e-5, bvMean);
  // Overly uniform or ultra-low-noise blocks increase synthetic likelihood
  const noiseUniformity = clamp01(1 - (cov - 0.6) / 2.2);

  const avgSat = satSum / n;
  const highSatRatio = highSatCount / n;
  const saturationAnomaly = clamp01(0.55 * avgSat + 0.9 * highSatRatio);

  const edgeMicroContrast = clamp01(lapRms / 0.14);

  const { mediaType, flatColorRatio } = classifyMediaType(data, width, height);

  // Calibrated conservative linear combination so built-in heuristic avoids wild false positives
  const z =
    1.15 * (highFreqAttenuation - 0.5) +
    0.85 * (noiseUniformity - 0.5) +
    0.65 * (saturationAnomaly - 0.35) -
    0.45 * (edgeMicroContrast - 0.45) -
    0.25;

  let aiProbability = sigmoid(z);
  // Screenshots / UI / Memes are naturally low-noise & high-saturation; damp score toward uncertain/real
  if (mediaType === 'Screenshot/UI' || mediaType === 'Meme') {
    aiProbability = 0.25 + (aiProbability - 0.5) * 0.35;
  }
  aiProbability = clamp01(aiProbability);

  // Built-in Canvas heuristic keeps moderate confidence so calibrated pill stays honest
  const distanceFromMid = Math.abs(aiProbability - 0.5) * 2;
  const confidence = clamp01(0.32 + 0.38 * distanceFromMid);

  const signals: ForensicSignals = {
    highFreqAttenuation,
    noiseUniformity,
    saturationAnomaly,
    edgeMicroContrast,
    flatColorRatio,
  };

  return {
    engine: 'canvas-forensic',
    modelTier: 'builtin',
    aiProbability,
    confidence,
    mediaType,
    signals,
    elapsedMs: performance.now() - start,
  };
}
