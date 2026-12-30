import type { MediaType, MlPrediction } from './types.js';

export const ONNX_INPUT_SIZE = 224;
export const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
export const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

export const MEDIA_TYPE_CLASSES: readonly MediaType[] = [
  'photo',
  'screenshot_ui',
  'meme_text',
  'art_3d_game',
  'photo_of_screen',
] as const;

export interface DecodedOnnxOutput {
  prediction: MlPrediction;
  embedding: number[];
  mediaTypeProbabilities: Record<MediaType, number>;
}

function sigmoid(logit: number): number {
  if (!Number.isFinite(logit)) return 0.5;
  if (logit >= 35) return 1;
  if (logit <= -35) return 0;
  return 1 / (1 + Math.exp(-logit));
}

function softmax5(logits: ArrayLike<number>): {
  probs: [number, number, number, number, number];
  argmaxIndex: number;
} {
  const raw: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  let maxVal = -Infinity;

  for (let i = 0; i < 5; i++) {
    const v = i < logits.length && Number.isFinite(logits[i]!) ? logits[i]! : -1e9;
    raw[i] = v;
    if (v > maxVal) maxVal = v;
  }

  const exps: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  let sumExp = 0;
  for (let i = 0; i < 5; i++) {
    const e = Math.exp(raw[i]! - maxVal);
    exps[i] = e;
    sumExp += e;
  }

  const invSum = sumExp > 0 ? 1 / sumExp : 0.2;
  let argmaxIndex = 0;
  let bestProb = -1;
  const probs: [number, number, number, number, number] = [0, 0, 0, 0, 0];

  for (let i = 0; i < 5; i++) {
    const p = sumExp > 0 ? exps[i]! * invSum : 0.2;
    probs[i] = p;
    if (p > bestProb) {
      bestProb = p;
      argmaxIndex = i;
    }
  }

  return { probs, argmaxIndex };
}

function l2Normalize(vec: ArrayLike<number>): number[] {
  const len = vec.length;
  const out = new Array<number>(len);
  let normSq = 0;
  for (let i = 0; i < len; i++) {
    const v = Number.isFinite(vec[i]!) ? vec[i]! : 0;
    out[i] = v;
    normSq += v * v;
  }

  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    const inv = 1 / norm;
    for (let i = 0; i < len; i++) {
      out[i] = out[i]! * inv;
    }
  }
  return out;
}

/**
 * Converts raw RGBA uint8 pixels (`width x height`) into an ImageNet-normalized NCHW
 * `Float32Array(3 * targetSize * targetSize)` using aspect-preserving center-crop
 * and bilinear interpolation.
 */
export function rgbaToNchwFloat32(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  targetSize: number = ONNX_INPUT_SIZE,
): Float32Array {
  if (!Number.isInteger(width) || width <= 0) {
    throw new Error(`width must be a positive integer, got ${width}.`);
  }
  if (!Number.isInteger(height) || height <= 0) {
    throw new Error(`height must be a positive integer, got ${height}.`);
  }
  if (!Number.isInteger(targetSize) || targetSize <= 0) {
    throw new Error(`targetSize must be a positive integer, got ${targetSize}.`);
  }
  if (rgba.length < width * height * 4) {
    throw new Error(
      `RGBA buffer too small: expected at least ${width * height * 4} bytes, got ${rgba.length}.`,
    );
  }

  const planeSize = targetSize * targetSize;
  const out = new Float32Array(3 * planeSize);

  const cropSize = Math.min(width, height);
  const cropX = (width - cropSize) * 0.5;
  const cropY = (height - cropSize) * 0.5;
  const scale = cropSize / targetSize;

  const meanR = IMAGENET_MEAN[0];
  const meanG = IMAGENET_MEAN[1];
  const meanB = IMAGENET_MEAN[2];
  const invStdR = 1 / IMAGENET_STD[0];
  const invStdG = 1 / IMAGENET_STD[1];
  const invStdB = 1 / IMAGENET_STD[2];

  const rOffset = 0;
  const gOffset = planeSize;
  const bOffset = planeSize * 2;
  const inv255 = 1 / 255;

  for (let dy = 0; dy < targetSize; dy++) {
    const syRaw = cropY + (dy + 0.5) * scale - 0.5;
    const sy = Math.max(0, Math.min(height - 1, syRaw));
    const y0 = Math.floor(sy);
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = sy - y0;
    const fy0 = 1 - fy;

    const row0 = y0 * width;
    const row1 = y1 * width;
    const dstRow = dy * targetSize;

    for (let dx = 0; dx < targetSize; dx++) {
      const sxRaw = cropX + (dx + 0.5) * scale - 0.5;
      const sx = Math.max(0, Math.min(width - 1, sxRaw));
      const x0 = Math.floor(sx);
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = sx - x0;
      const fx0 = 1 - fx;

      const w00 = fx0 * fy0;
      const w10 = fx * fy0;
      const w01 = fx0 * fy;
      const w11 = fx * fy;

      const p00 = (row0 + x0) * 4;
      const p10 = (row0 + x1) * 4;
      const p01 = (row1 + x0) * 4;
      const p11 = (row1 + x1) * 4;

      const r =
        (rgba[p00]! * w00 +
          rgba[p10]! * w10 +
          rgba[p01]! * w01 +
          rgba[p11]! * w11) *
        inv255;
      const g =
        (rgba[p00 + 1]! * w00 +
          rgba[p10 + 1]! * w10 +
          rgba[p01 + 1]! * w01 +
          rgba[p11 + 1]! * w11) *
        inv255;
      const b =
        (rgba[p00 + 2]! * w00 +
          rgba[p10 + 2]! * w10 +
          rgba[p01 + 2]! * w01 +
          rgba[p11 + 2]! * w11) *
        inv255;

      const outIdx = dstRow + dx;
      out[rOffset + outIdx] = (r - meanR) * invStdR;
      out[gOffset + outIdx] = (g - meanG) * invStdG;
      out[bOffset + outIdx] = (b - meanB) * invStdB;
    }
  }

  return out;
}

/**
 * Decodes raw ONNX model head outputs (`aiLogit`, 5-class `mediaTypeLogits`, and `embedding`)
 * into a calibrated `MlPrediction` and L2-normalized embedding vector.
 */
export function decodeOnnxOutputs(
  aiLogit: number,
  mediaTypeLogits: ArrayLike<number>,
  embedding: ArrayLike<number>,
  modelVersion: string,
): DecodedOnnxOutput {
  const aiProbability = sigmoid(aiLogit);
  const { probs, argmaxIndex } = softmax5(mediaTypeLogits);
  const mediaType = MEDIA_TYPE_CLASSES[argmaxIndex] ?? 'photo';
  const normalizedEmbedding = l2Normalize(embedding);

  const mediaTypeProbabilities: Record<MediaType, number> = {
    photo: probs[0],
    screenshot_ui: probs[1],
    meme_text: probs[2],
    art_3d_game: probs[3],
    photo_of_screen: probs[4],
  };

  const confidence = Math.min(0.98, 0.4 + Math.abs(aiProbability - 0.5) * 1.15);

  const prediction: MlPrediction = {
    aiProbability,
    confidence,
    mediaType,
    modelVersion,
    embedding: normalizedEmbedding,
  };

  return {
    prediction,
    embedding: normalizedEmbedding,
    mediaTypeProbabilities,
  };
}
