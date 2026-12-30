export interface AnalyticOnlineHeadOptions {
  lambda?: number;
  topK?: number;
}

export interface AnalyticSampleEntry {
  id: string;
  embedding: number[];
  label: 0 | 1;
}

export interface AnalyticOnlineHeadSnapshot {
  version: 1;
  dim: number;
  lambda: number;
  topK: number;
  P: number[];
  b: number[];
  samples: AnalyticSampleEntry[];
}

export interface AnalyticPredictionResult {
  aiProbability: number;
  ridgeProbability: number;
  knnProbability: number | null;
  maxSimilarity: number;
  sampleCount: number;
  baseProb: number;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0.5;
  if (v < 0) return 0;
  if (v > 1) return 1;
  return v;
}

function sigmoid(x: number): number {
  if (x >= 35) return 1;
  if (x <= -35) return 0;
  return 1 / (1 + Math.exp(-x));
}

function normalizeEmbedding(embedding: ArrayLike<number>, dim: number): Float64Array {
  if (embedding.length !== dim) {
    throw new Error(
      `Expected embedding of dimension ${dim}, received ${embedding.length}.`,
    );
  }
  const out = new Float64Array(dim);
  let normSq = 0;
  for (let i = 0; i < dim; i++) {
    const val = embedding[i] ?? 0;
    if (!Number.isFinite(val)) {
      throw new Error(`Non-finite embedding value at index ${i}.`);
    }
    out[i] = val;
    normSq += val * val;
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    const inv = 1 / norm;
    for (let i = 0; i < dim; i++) {
      out[i] = out[i]! * inv;
    }
  }
  return out;
}

/**
 * Pure-TypeScript Analytic Online Classifier combining:
 * 1. Exact Recursive Least Squares (RLS) Ridge Regression with Sherman-Morrison
 *    rank-1 updates and exact rank-1 downdate machine unlearning.
 * 2. Cosine k-NN similarity memory for fast local adaptation and clean forgetting.
 */
export class AnalyticOnlineHead {
  readonly dim: number;
  readonly lambda: number;
  readonly topK: number;

  private readonly augDim: number;
  private P: Float64Array;
  private b: Float64Array;
  private w: Float64Array;
  private readonly samples = new Map<
    string,
    { normVec: Float64Array; label: 0 | 1 }
  >();

  constructor(dim = 64, options: AnalyticOnlineHeadOptions = {}) {
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new Error(`dim must be a positive integer, got ${dim}.`);
    }
    const lambda = options.lambda ?? 1.0;
    if (!Number.isFinite(lambda) || lambda <= 0) {
      throw new Error(`lambda must be > 0, got ${lambda}.`);
    }
    const topK = options.topK ?? 5;
    if (!Number.isInteger(topK) || topK <= 0) {
      throw new Error(`topK must be a positive integer, got ${topK}.`);
    }

    this.dim = dim;
    this.lambda = lambda;
    this.topK = topK;
    this.augDim = dim + 1;

    this.P = new Float64Array(this.augDim * this.augDim);
    const invLambda = 1 / lambda;
    for (let i = 0; i < this.augDim; i++) {
      this.P[i * this.augDim + i] = invLambda;
    }
    this.b = new Float64Array(this.augDim);
    this.w = new Float64Array(this.augDim);
  }

  get size(): number {
    return this.samples.size;
  }

  hasSample(sampleId: string): boolean {
    return this.samples.has(sampleId);
  }

  /**
   * Returns a copy of the current ridge weight vector (length `dim + 1`, last element is bias).
   */
  getWeights(): Float64Array {
    return this.w.slice();
  }

  private buildAugmented(normVec: Float64Array): Float64Array {
    const u = new Float64Array(this.augDim);
    u.set(normVec, 0);
    u[this.dim] = 1;
    return u;
  }

  private recomputeWeights(): void {
    const D = this.augDim;
    for (let i = 0; i < D; i++) {
      let sum = 0;
      const rowOff = i * D;
      for (let j = 0; j < D; j++) {
        sum += this.P[rowOff + j]! * this.b[j]!;
      }
      this.w[i] = sum;
    }
  }

  private applyRank1Update(u: Float64Array, target: number, sign: 1 | -1): void {
    const D = this.augDim;
    const Pu = new Float64Array(D);
    for (let i = 0; i < D; i++) {
      let sum = 0;
      const rowOff = i * D;
      for (let j = 0; j < D; j++) {
        sum += this.P[rowOff + j]! * u[j]!;
      }
      Pu[i] = sum;
    }

    let uTPu = 0;
    for (let i = 0; i < D; i++) {
      uTPu += u[i]! * Pu[i]!;
    }

    const denom = sign === 1 ? 1 + uTPu : 1 - uTPu;
    const safeDenom = Math.abs(denom) < 1e-12 ? (denom >= 0 ? 1e-12 : -1e-12) : denom;
    const scale = sign === 1 ? -1 / safeDenom : 1 / safeDenom;

    for (let i = 0; i < D; i++) {
      const rowOff = i * D;
      const pui = Pu[i]!;
      for (let j = i; j < D; j++) {
        const updated = this.P[rowOff + j]! + scale * pui * Pu[j]!;
        this.P[rowOff + j] = updated;
        this.P[j * D + i] = updated;
      }
    }

    for (let i = 0; i < D; i++) {
      this.b[i] = this.b[i]! + sign * target * u[i]!;
    }

    this.recomputeWeights();
  }

  /**
   * Adds or replaces a labeled sample (`1` = AI, `0` = real) via exact Sherman-Morrison update.
   */
  addSample(sampleId: string, embedding: ArrayLike<number>, label: 0 | 1): void {
    if (this.samples.has(sampleId)) {
      this.unlearnSample(sampleId);
    }

    const normVec = normalizeEmbedding(embedding, this.dim);
    const u = this.buildAugmented(normVec);
    const target = label === 1 ? 1 : -1;

    this.applyRank1Update(u, target, 1);
    this.samples.set(sampleId, { normVec, label });
  }

  /**
   * Exactly removes a previously added sample via Sherman-Morrison rank-1 downdate
   * and deletes it from the cosine k-NN memory.
   */
  unlearnSample(sampleId: string): boolean {
    const existing = this.samples.get(sampleId);
    if (!existing) return false;

    const u = this.buildAugmented(existing.normVec);
    const target = existing.label === 1 ? 1 : -1;

    this.applyRank1Update(u, target, -1);
    this.samples.delete(sampleId);
    return true;
  }

  /**
   * Predicts AI probability by blending the base model probability with the
   * online RLS ridge head and cosine k-NN memory.
   */
  predict(
    embedding: ArrayLike<number>,
    baseProb: number,
  ): AnalyticPredictionResult {
    const cleanBase = clamp01(baseProb);
    const normVec = normalizeEmbedding(embedding, this.dim);

    if (this.samples.size === 0) {
      return {
        aiProbability: cleanBase,
        ridgeProbability: 0.5,
        knnProbability: null,
        maxSimilarity: 0,
        sampleCount: 0,
        baseProb: cleanBase,
      };
    }

    let rawRidge = this.w[this.dim]!;
    for (let i = 0; i < this.dim; i++) {
      rawRidge += this.w[i]! * normVec[i]!;
    }
    const ridgeProbability = sigmoid(3.0 * rawRidge);

    const neighbors: Array<{ sim: number; label: 0 | 1 }> = [];
    let maxSimilarity = 0;

    for (const entry of this.samples.values()) {
      let sim = 0;
      for (let i = 0; i < this.dim; i++) {
        sim += normVec[i]! * entry.normVec[i]!;
      }
      if (sim > maxSimilarity) maxSimilarity = sim;
      if (sim > 0) {
        neighbors.push({ sim, label: entry.label });
      }
    }

    let knnProbability: number | null = null;
    if (neighbors.length > 0) {
      neighbors.sort((a, b) => b.sim - a.sim);
      const top = neighbors.slice(0, this.topK);
      let weightedLabelSum = 0;
      let weightSum = 0;
      for (const n of top) {
        const w = Math.pow(n.sim, 4);
        weightedLabelSum += w * n.label;
        weightSum += w;
      }
      if (weightSum > 1e-12) {
        knnProbability = clamp01(weightedLabelSum / weightSum);
      }
    }

    const onlineProb =
      knnProbability !== null
        ? 0.6 * ridgeProbability + 0.4 * knnProbability
        : ridgeProbability;

    const sampleFactor = this.samples.size / (this.samples.size + 4);
    const simBoost =
      maxSimilarity > 0.8
        ? 0.85 * Math.pow((maxSimilarity - 0.8) / 0.2, 0.7)
        : 0;
    const headWeight = Math.min(0.9, Math.max(sampleFactor * 0.75, simBoost));

    const aiProbability = clamp01(
      (1 - headWeight) * cleanBase + headWeight * onlineProb,
    );

    return {
      aiProbability,
      ridgeProbability,
      knnProbability,
      maxSimilarity,
      sampleCount: this.samples.size,
      baseProb: cleanBase,
    };
  }

  serialize(): AnalyticOnlineHeadSnapshot {
    const samples: AnalyticSampleEntry[] = [];
    for (const [id, entry] of this.samples.entries()) {
      samples.push({
        id,
        embedding: Array.from(entry.normVec),
        label: entry.label,
      });
    }
    return {
      version: 1,
      dim: this.dim,
      lambda: this.lambda,
      topK: this.topK,
      P: Array.from(this.P),
      b: Array.from(this.b),
      samples,
    };
  }

  static deserialize(
    data: AnalyticOnlineHeadSnapshot | string,
  ): AnalyticOnlineHead {
    const snap: AnalyticOnlineHeadSnapshot =
      typeof data === 'string'
        ? (JSON.parse(data) as AnalyticOnlineHeadSnapshot)
        : data;

    if (snap.version !== 1) {
      throw new Error(`Unsupported snapshot version: ${String(snap.version)}`);
    }

    const head = new AnalyticOnlineHead(snap.dim, {
      lambda: snap.lambda,
      topK: snap.topK,
    });

    const expectedLen = (snap.dim + 1) * (snap.dim + 1);
    if (snap.P.length !== expectedLen || snap.b.length !== snap.dim + 1) {
      throw new Error('Corrupted AnalyticOnlineHead snapshot dimensions.');
    }

    head.P = Float64Array.from(snap.P);
    head.b = Float64Array.from(snap.b);
    head.recomputeWeights();

    for (const s of snap.samples) {
      const normVec = normalizeEmbedding(s.embedding, snap.dim);
      head.samples.set(s.id, { normVec, label: s.label });
    }

    return head;
  }
}

export const LIGHTWEIGHT_FEATURE_DIM = 64;

function downsampleLuma2x(
  luma: Float32Array,
  w: number,
  h: number,
): { data: Float32Array; w: number; h: number } {
  const nw = Math.max(1, Math.floor(w / 2));
  const nh = Math.max(1, Math.floor(h / 2));
  const out = new Float32Array(nw * nh);

  for (let y = 0; y < nh; y++) {
    const sy = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy + 1);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx + 1);
      out[y * nw + x] =
        0.25 *
        (luma[sy * w + sx]! +
          luma[sy * w + sx1]! +
          luma[sy1 * w + sx]! +
          luma[sy1 * w + sx1]!);
    }
  }
  return { data: out, w: nw, h: nh };
}

function computeLaplacianStats(
  luma: Float32Array,
  w: number,
  h: number,
): {
  meanAbs: number;
  std: number;
  kurtosisProxy: number;
  sharpEdgeRatio: number;
  meanGrad: number;
} {
  if (w < 3 || h < 3) {
    return { meanAbs: 0, std: 0, kurtosisProxy: 0, sharpEdgeRatio: 0, meanGrad: 0 };
  }

  let sumAbs = 0;
  let sumSq = 0;
  let sumGrad = 0;
  let sharpEdges = 0;
  let moderateEdges = 0;
  let count = 0;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const center = luma[idx]!;
      const left = luma[idx - 1]!;
      const right = luma[idx + 1]!;
      const up = luma[idx - w]!;
      const down = luma[idx + w]!;

      const lap = Math.abs(4 * center - left - right - up - down);
      const gx = right - left;
      const gy = down - up;
      const grad = Math.sqrt(gx * gx + gy * gy);

      sumAbs += lap;
      sumSq += lap * lap;
      sumGrad += grad;
      if (grad > 0.12) sharpEdges++;
      if (grad > 0.03) moderateEdges++;
      count++;
    }
  }

  if (count === 0) {
    return { meanAbs: 0, std: 0, kurtosisProxy: 0, sharpEdgeRatio: 0, meanGrad: 0 };
  }

  const meanAbs = sumAbs / count;
  const meanSq = sumSq / count;
  const variance = Math.max(0, meanSq - meanAbs * meanAbs);
  const std = Math.sqrt(variance);
  const kurtosisProxy = meanSq / (meanAbs * meanAbs + 1e-6);
  const sharpEdgeRatio = sharpEdges / (moderateEdges + 1);
  const meanGrad = sumGrad / count;

  return { meanAbs, std, kurtosisProxy, sharpEdgeRatio, meanGrad };
}

function pearsonCorrelation(a: Float32Array, b: Float32Array): number {
  const n = a.length;
  if (n === 0) return 0;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i++) {
    sumA += a[i]!;
    sumB += b[i]!;
  }
  const meanA = sumA / n;
  const meanB = sumB / n;

  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i]! - meanA;
    const db = b[i]! - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }

  const den = Math.sqrt(denA * denB);
  return den > 1e-10 ? num / den : 0;
}

/**
 * Deterministic 64-dimensional forensic image feature extractor operating on raw RGBA pixels.
 * Computes:
 * - Multi-scale Laplacian high-frequency statistics (16 dims)
 * - RGB noise residual variances, cross-channel correlations, and color stats (12 dims)
 * - 8-bin Saturation & 8-bin Luminance histograms (16 dims)
 * - 8x8 JPEG blockiness, 4x4 grid periodicity, and 2x2 checkerboard energy (12 dims)
 * - Spatial 4x4 patch heterogeneity and noise-floor quantiles (8 dims)
 */
export function extractLightweightImageFeatures(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): Float32Array {
  const features = new Float32Array(LIGHTWEIGHT_FEATURE_DIM);
  const pixelCount = width * height;
  if (width <= 0 || height <= 0 || rgba.length < pixelCount * 4) {
    return features;
  }

  const rArr = new Float32Array(pixelCount);
  const gArr = new Float32Array(pixelCount);
  const bArr = new Float32Array(pixelCount);
  const luma = new Float32Array(pixelCount);
  const sat = new Float32Array(pixelCount);

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;

  for (let i = 0; i < pixelCount; i++) {
    const p = i * 4;
    const r = (rgba[p] ?? 0) / 255;
    const g = (rgba[p + 1] ?? 0) / 255;
    const b = (rgba[p + 2] ?? 0) / 255;

    rArr[i] = r;
    gArr[i] = g;
    bArr[i] = b;
    sumR += r;
    sumG += g;
    sumB += b;

    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    luma[i] = y;

    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const s = maxC > 1e-6 ? (maxC - minC) / maxC : 0;
    sat[i] = s;

    const sBin = Math.min(7, Math.floor(s * 8));
    const yBin = Math.min(7, Math.floor(y * 8));
    features[28 + sBin] = features[28 + sBin]! + 1;
    features[36 + yBin] = features[36 + yBin]! + 1;
  }

  // Normalize histograms (dims 28..43)
  const invPixels = 1 / pixelCount;
  for (let i = 28; i < 44; i++) {
    features[i] = features[i]! * invPixels;
  }

  // 1. Multi-scale Laplacian & gradient stats (dims 0..15)
  const s1 = computeLaplacianStats(luma, width, height);
  const d2 = downsampleLuma2x(luma, width, height);
  const s2 = computeLaplacianStats(d2.data, d2.w, d2.h);
  const d3 = downsampleLuma2x(d2.data, d2.w, d2.h);
  const s3 = computeLaplacianStats(d3.data, d3.w, d3.h);

  const scales = [s1, s2, s3] as const;
  for (let idx = 0; idx < 3; idx++) {
    const st = scales[idx]!;
    const base = idx * 4;
    features[base] = st.meanAbs;
    features[base + 1] = st.std;
    features[base + 2] = Math.min(10, st.kurtosisProxy) / 10;
    features[base + 3] = st.sharpEdgeRatio;
  }
  features[12] = s1.meanAbs / (s2.meanAbs + 1e-5);
  features[13] = s2.meanAbs / (s3.meanAbs + 1e-5);
  features[14] = s1.meanAbs / (s3.meanAbs + 1e-5);
  features[15] = s1.meanGrad / (s1.meanAbs + 1e-5);

  // 2. Color-channel noise residual & correlation (dims 16..27)
  const meanR = sumR * invPixels;
  const meanG = sumG * invPixels;
  const meanB = sumB * invPixels;
  let varR = 0;
  let varG = 0;
  let varB = 0;
  for (let i = 0; i < pixelCount; i++) {
    const dr = rArr[i]! - meanR;
    const dg = gArr[i]! - meanG;
    const db = bArr[i]! - meanB;
    varR += dr * dr;
    varG += dg * dg;
    varB += db * db;
  }

  const innerCount = Math.max(0, (width - 2) * (height - 2));
  const resR = new Float32Array(innerCount);
  const resG = new Float32Array(innerCount);
  const resB = new Float32Array(innerCount);

  if (innerCount > 0) {
    let k = 0;
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const idx = y * width + x;
        const avgR =
          0.25 * (rArr[idx - 1]! + rArr[idx + 1]! + rArr[idx - width]! + rArr[idx + width]!);
        const avgG =
          0.25 * (gArr[idx - 1]! + gArr[idx + 1]! + gArr[idx - width]! + gArr[idx + width]!);
        const avgB =
          0.25 * (bArr[idx - 1]! + bArr[idx + 1]! + bArr[idx - width]! + bArr[idx + width]!);
        resR[k] = rArr[idx]! - avgR;
        resG[k] = gArr[idx]! - avgG;
        resB[k] = bArr[idx]! - avgB;
        k++;
      }
    }
  }

  const stdRes = (arr: Float32Array): number => {
    if (arr.length === 0) return 0;
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i]! * arr[i]!;
    return Math.sqrt(s / arr.length);
  };

  features[16] = stdRes(resR);
  features[17] = stdRes(resG);
  features[18] = stdRes(resB);
  features[19] = pearsonCorrelation(resR, resG);
  features[20] = pearsonCorrelation(resG, resB);
  features[21] = pearsonCorrelation(resR, resB);
  features[22] = meanR;
  features[23] = meanG;
  features[24] = meanB;
  features[25] = Math.sqrt(varR * invPixels);
  features[26] = Math.sqrt(varG * invPixels);
  features[27] = Math.sqrt(varB * invPixels);

  // 3. 8x8 JPEG blockiness, 4x4 grid periodicity, 2x2 checkerboard energy (dims 44..55)
  let h8BoundSum = 0;
  let h8BoundCount = 0;
  let h8IntSum = 0;
  let h8IntCount = 0;
  let h4BoundSum = 0;
  let h4BoundCount = 0;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 1; x < width; x++) {
      const diff = Math.abs(luma[row + x]! - luma[row + x - 1]!);
      if (x % 8 === 0) {
        h8BoundSum += diff;
        h8BoundCount++;
      } else {
        h8IntSum += diff;
        h8IntCount++;
      }
      if (x % 4 === 0) {
        h4BoundSum += diff;
        h4BoundCount++;
      }
    }
  }

  let v8BoundSum = 0;
  let v8BoundCount = 0;
  let v8IntSum = 0;
  let v8IntCount = 0;
  let v4BoundSum = 0;
  let v4BoundCount = 0;

  for (let y = 1; y < height; y++) {
    const row = y * width;
    const prevRow = (y - 1) * width;
    for (let x = 0; x < width; x++) {
      const diff = Math.abs(luma[row + x]! - luma[prevRow + x]!);
      if (y % 8 === 0) {
        v8BoundSum += diff;
        v8BoundCount++;
      } else {
        v8IntSum += diff;
        v8IntCount++;
      }
      if (y % 4 === 0) {
        v4BoundSum += diff;
        v4BoundCount++;
      }
    }
  }

  const h8Bound = h8BoundCount > 0 ? h8BoundSum / h8BoundCount : 0;
  const h8Int = h8IntCount > 0 ? h8IntSum / h8IntCount : 0;
  const v8Bound = v8BoundCount > 0 ? v8BoundSum / v8BoundCount : 0;
  const v8Int = v8IntCount > 0 ? v8IntSum / v8IntCount : 0;
  const h4Bound = h4BoundCount > 0 ? h4BoundSum / h4BoundCount : 0;
  const v4Bound = v4BoundCount > 0 ? v4BoundSum / v4BoundCount : 0;

  features[44] = h8Bound;
  features[45] = h8Int;
  features[46] = h8Bound / (h8Int + 1e-5);
  features[47] = v8Bound;
  features[48] = v8Int;
  features[49] = v8Bound / (v8Int + 1e-5);
  features[50] = h4Bound / (h8Int + 1e-5);
  features[51] = v4Bound / (v8Int + 1e-5);
  features[52] = 0.5 * (features[46]! + features[49]!);

  let cbSum = 0;
  let cbSqSum = 0;
  let cbCount = 0;
  for (let y = 0; y < height - 1; y++) {
    const r0 = y * width;
    const r1 = (y + 1) * width;
    for (let x = 0; x < width - 1; x++) {
      const val = Math.abs(
        luma[r0 + x]! + luma[r1 + x + 1]! - luma[r0 + x + 1]! - luma[r1 + x]!,
      );
      cbSum += val;
      cbSqSum += val * val;
      cbCount++;
    }
  }
  const cbMean = cbCount > 0 ? cbSum / cbCount : 0;
  const cbStd =
    cbCount > 0 ? Math.sqrt(Math.max(0, cbSqSum / cbCount - cbMean * cbMean)) : 0;
  features[53] = cbMean;
  features[54] = cbStd;
  features[55] = cbMean / (s1.meanAbs + 1e-5);

  // 4. Spatial 4x4 patch heterogeneity & noise floor quantiles (dims 56..63)
  const grid = 4;
  const patchLaps: number[] = [];
  const patchSats: number[] = [];
  const patchResStds: number[] = [];

  for (let gy = 0; gy < grid; gy++) {
    const y0 = Math.floor((gy * height) / grid);
    const y1 = Math.floor(((gy + 1) * height) / grid);
    for (let gx = 0; gx < grid; gx++) {
      const x0 = Math.floor((gx * width) / grid);
      const x1 = Math.floor(((gx + 1) * width) / grid);
      if (x1 <= x0 || y1 <= y0) continue;

      let pSatSum = 0;
      let pCount = 0;
      let pLapSum = 0;
      let pLapCount = 0;
      let pResSq = 0;

      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = y * width + x;
          pSatSum += sat[idx]!;
          pCount++;

          if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
            const lap = Math.abs(
              4 * luma[idx]! -
                luma[idx - 1]! -
                luma[idx + 1]! -
                luma[idx - width]! -
                luma[idx + width]!,
            );
            pLapSum += lap;
            pResSq += lap * lap;
            pLapCount++;
          }
        }
      }

      if (pCount > 0) patchSats.push(pSatSum / pCount);
      if (pLapCount > 0) {
        patchLaps.push(pLapSum / pLapCount);
        patchResStds.push(Math.sqrt(pResSq / pLapCount));
      }
    }
  }

  const arrMeanStd = (vals: number[]): { mean: number; std: number; min: number; max: number } => {
    if (vals.length === 0) return { mean: 0, std: 0, min: 0, max: 0 };
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (const v of vals) {
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const mean = sum / vals.length;
    let sq = 0;
    for (const v of vals) sq += (v - mean) * (v - mean);
    return { mean, std: Math.sqrt(sq / vals.length), min, max };
  };

  const lapStats = arrMeanStd(patchLaps);
  const satStats = arrMeanStd(patchSats);

  features[56] = lapStats.mean;
  features[57] = lapStats.std;
  features[58] = lapStats.min;
  features[59] = lapStats.max;
  features[60] = satStats.mean;
  features[61] = satStats.std;

  if (patchResStds.length > 0) {
    const sorted = [...patchResStds].sort((a, b) => a - b);
    const p10Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.1));
    const p90Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9));
    features[62] = sorted[p10Idx]!;
    features[63] = sorted[p90Idx]!;
  }

  return features;
}
