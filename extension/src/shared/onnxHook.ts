import type { ForensicResult, MediaType, ModelTier } from './types';

/**
 * Typed surface matching `onnxruntime-web` InferenceSession.
 */
export interface OrtTensorLike {
  data: Float32Array;
  dims: number[];
}

export interface OrtSessionLike {
  inputNames: string[];
  outputNames: string[];
  run(
    feeds: Record<string, OrtTensorLike>,
  ): Promise<Record<string, { data: Float32Array; dims?: number[] }>>;
}

export interface OrtGlobalLike {
  Tensor: new (
    type: 'float32',
    data: Float32Array,
    dims: number[],
  ) => OrtTensorLike;
  InferenceSession: {
    create(
      buffer: ArrayBuffer | Uint8Array,
      options?: { executionProviders?: string[] },
    ): Promise<OrtSessionLike>;
  };
}

const DB_NAME = 'imacheck_models_db';
const STORE_NAME = 'models';
const MEDIA_TYPE_LABELS: readonly MediaType[] = [
  'Photo',
  'Screenshot/UI',
  'Meme',
  '3D/Game',
];

function openModelsDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'tier' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export interface CachedOnnxModel {
  tier: ModelTier;
  version: string;
  filename: string;
  sha256: string;
  inputSize?: number;
  downloadedAt: number;
  bytes: ArrayBuffer;
}

export async function computeSha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

export async function saveOnnxModelToCache(
  model: CachedOnnxModel,
): Promise<void> {
  const db = await openModelsDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(model);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
  cachedSession = null;
}

export async function loadOnnxModelFromCache(
  tier: ModelTier,
): Promise<CachedOnnxModel | null> {
  try {
    const db = await openModelsDb();
    const result = await new Promise<CachedOnnxModel | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(tier);
      req.onsuccess = () => resolve((req.result as CachedOnnxModel) ?? null);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return result;
  } catch {
    return null;
  }
}

export async function clearOnnxModelCache(): Promise<void> {
  cachedSession = null;
  try {
    const db = await openModelsDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // Ignore IDB unavailable errors
  }
}

export const DEFAULT_MODEL_INPUT_SIZE = 224;

/**
 * Converts RGBA ImageData into an aspect-preserving center-square-cropped,
 * ImageNet-normalized NCHW Float32Array [1, 3, inputSize, inputSize]
 * matching the exported ONNX checkpoint signature (default 224).
 */
export function imageDataToNchwTensor(
  imageData: ImageData,
  inputSize = DEFAULT_MODEL_INPUT_SIZE,
): Float32Array {
  const { width, height, data } = imageData;
  const targetSize = Math.max(32, Math.round(inputSize || DEFAULT_MODEL_INPUT_SIZE));
  const minDim = Math.min(width, height);
  const cropX = Math.floor((width - minDim) / 2);
  const cropY = Math.floor((height - minDim) / 2);

  const out = new Float32Array(3 * targetSize * targetSize);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const planeSize = targetSize * targetSize;

  for (let y = 0; y < targetSize; y++) {
    const sy =
      cropY + Math.min(minDim - 1, Math.floor((y * minDim) / targetSize));
    for (let x = 0; x < targetSize; x++) {
      const sx =
        cropX + Math.min(minDim - 1, Math.floor((x * minDim) / targetSize));
      const p = (sy * width + sx) * 4;
      const dst = y * targetSize + x;
      out[dst] = (data[p] / 255 - mean[0]) / std[0];
      out[planeSize + dst] = (data[p + 1] / 255 - mean[1]) / std[1];
      out[2 * planeSize + dst] = (data[p + 2] / 255 - mean[2]) / std[2];
    }
  }
  return out;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function resolveOutputTensor(
  outputs: Record<string, { data: Float32Array; dims?: number[] }>,
  outputNames: string[],
  preferredNames: string[],
  fallbackIndex: number,
): Float32Array | null {
  for (const name of preferredNames) {
    const hit = outputs[name]?.data;
    if (hit && hit.length > 0) return hit;
  }
  const byIndexName = outputNames[fallbackIndex];
  if (byIndexName && outputs[byIndexName]?.data?.length) {
    return outputs[byIndexName].data;
  }
  return null;
}

function decodeMediaTypeLogits(
  logits: Float32Array | null,
  fallback: MediaType,
): MediaType {
  if (!logits || logits.length < 4) return fallback;
  let bestIdx = 0;
  let bestVal = logits[0];
  for (let i = 1; i < 4; i++) {
    if (logits[i] > bestVal) {
      bestVal = logits[i];
      bestIdx = i;
    }
  }
  return MEDIA_TYPE_LABELS[bestIdx] ?? fallback;
}

let cachedSession: {
  tier: ModelTier;
  version: string;
  inputSize: number;
  session: OrtSessionLike;
} | null = null;

/**
 * Real `onnxruntime-web` 3-output hook (`ai_logit`, `media_type_logits`, `embedding`).
 * Verifies cached model SHA-256 on load, executes inference when `globalThis.ort` is present
 * and an `.onnx` model is cached in IndexedDB, and falls back smoothly to `null` otherwise.
 */
export async function tryRunOnnxHook(
  imageData: ImageData,
  tier: ModelTier,
  fallbackMediaType: MediaType,
  fallbackSignals: ForensicResult['signals'],
  manifestInputSize?: number,
): Promise<ForensicResult | null> {
  const ort = (globalThis as unknown as { ort?: OrtGlobalLike }).ort;
  if (!ort || !ort.InferenceSession || !ort.Tensor) {
    return null;
  }

  const start = performance.now();
  try {
    if (!cachedSession || cachedSession.tier !== tier) {
      const model = await loadOnnxModelFromCache(tier);
      if (!model) return null;

      if (model.sha256) {
        const verifiedSha = await computeSha256Hex(model.bytes);
        if (verifiedSha.toLowerCase() !== model.sha256.toLowerCase()) {
          await clearOnnxModelCache();
          return null;
        }
      }

      const session = await ort.InferenceSession.create(model.bytes, {
        executionProviders: ['webgpu', 'wasm'],
      });
      const resolvedInputSize = Math.max(
        32,
        Math.round(model.inputSize ?? manifestInputSize ?? DEFAULT_MODEL_INPUT_SIZE),
      );
      cachedSession = {
        tier,
        version: model.version,
        inputSize: resolvedInputSize,
        session,
      };
    }

    const inputSize = Math.max(
      32,
      Math.round(manifestInputSize ?? cachedSession.inputSize ?? DEFAULT_MODEL_INPUT_SIZE),
    );
    const inputData = imageDataToNchwTensor(imageData, inputSize);
    const inputName = cachedSession.session.inputNames[0] ?? 'input';
    const tensor = new ort.Tensor('float32', inputData, [
      1,
      3,
      inputSize,
      inputSize,
    ]);
    const outputs = await cachedSession.session.run({ [inputName]: tensor });

    const outNames = cachedSession.session.outputNames;
    const aiLogitData = resolveOutputTensor(
      outputs,
      outNames,
      ['ai_logit', 'logits', 'output'],
      0,
    );
    if (!aiLogitData || aiLogitData.length === 0) return null;

    let aiProb: number;
    if (aiLogitData.length >= 2) {
      const maxL = Math.max(aiLogitData[0], aiLogitData[1]);
      const e0 = Math.exp(aiLogitData[0] - maxL);
      const e1 = Math.exp(aiLogitData[1] - maxL);
      aiProb = e1 / (e0 + e1);
    } else {
      aiProb = sigmoid(aiLogitData[0]);
    }

    const mediaLogitsData = resolveOutputTensor(
      outputs,
      outNames,
      ['media_type_logits', 'media_logits'],
      1,
    );
    const resolvedMediaType = decodeMediaTypeLogits(
      mediaLogitsData,
      fallbackMediaType,
    );

    const embeddingData = resolveOutputTensor(
      outputs,
      outNames,
      ['embedding', 'features'],
      2,
    );

    return {
      engine: 'onnx',
      modelTier: tier,
      aiProbability: Math.min(1, Math.max(0, aiProb)),
      confidence: Math.min(1, 0.6 + Math.abs(aiProb - 0.5) * 0.8),
      mediaType: resolvedMediaType,
      signals: fallbackSignals,
      elapsedMs: performance.now() - start,
      embeddingDim: embeddingData?.length,
    };
  } catch {
    return null;
  }
}
