import type { ForensicResult, MediaType, ModelTier } from './types';

/**
 * Minimal typed surface matching `onnxruntime-web` InferenceSession when the
 * user downloads an ONNX model + runtime or attaches `globalThis.ort`.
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
  ): Promise<Record<string, { data: Float32Array }>>;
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
  sha256: string;
  downloadedAt: number;
  bytes: ArrayBuffer;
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

/**
 * Converts 224x224 RGBA ImageData into ImageNet-normalized NCHW Float32Array [1, 3, 224, 224]
 * matching the standard ONNX export pipeline in `ml/`.
 */
export function imageDataToNchwTensor(imageData: ImageData): Float32Array {
  const { width, height, data } = imageData;
  const targetSize = 224;
  const out = new Float32Array(3 * targetSize * targetSize);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const planeSize = targetSize * targetSize;

  for (let y = 0; y < targetSize; y++) {
    const sy = Math.min(height - 1, Math.floor((y * height) / targetSize));
    for (let x = 0; x < targetSize; x++) {
      const sx = Math.min(width - 1, Math.floor((x * width) / targetSize));
      const p = (sy * width + sx) * 4;
      const dst = y * targetSize + x;
      out[dst] = (data[p] / 255 - mean[0]) / std[0];
      out[planeSize + dst] = (data[p + 1] / 255 - mean[1]) / std[1];
      out[2 * planeSize + dst] = (data[p + 2] / 255 - mean[2]) / std[2];
    }
  }
  return out;
}

let cachedSession: { tier: ModelTier; session: OrtSessionLike } | null = null;

/**
 * Optional `onnxruntime-web` hook.
 * If `globalThis.ort` is present AND a trained `.onnx` model has been cached in IndexedDB
 * for the requested tier, runs ONNX inference; otherwise returns `null` so the caller
 * seamlessly uses the built-in Canvas 2D forensic scorer.
 */
export async function tryRunOnnxHook(
  imageData: ImageData,
  tier: ModelTier,
  mediaType: MediaType,
  fallbackSignals: ForensicResult['signals'],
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
      const session = await ort.InferenceSession.create(model.bytes, {
        executionProviders: ['webgpu', 'wasm'],
      });
      cachedSession = { tier, session };
    }

    const inputData = imageDataToNchwTensor(imageData);
    const inputName = cachedSession.session.inputNames[0] ?? 'input';
    const outputName = cachedSession.session.outputNames[0] ?? 'logits';
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);
    const outputs = await cachedSession.session.run({ [inputName]: tensor });
    const logits = outputs[outputName]?.data;
    if (!logits || logits.length === 0) return null;

    // Supports either single-logit binary output or 2-class [real, ai] softmax
    let aiProb: number;
    if (logits.length >= 2) {
      const maxL = Math.max(logits[0], logits[1]);
      const e0 = Math.exp(logits[0] - maxL);
      const e1 = Math.exp(logits[1] - maxL);
      aiProb = e1 / (e0 + e1);
    } else {
      aiProb = 1 / (1 + Math.exp(-logits[0]));
    }

    return {
      engine: 'onnx',
      modelTier: tier,
      aiProbability: Math.min(1, Math.max(0, aiProb)),
      confidence: Math.min(1, 0.55 + Math.abs(aiProb - 0.5) * 0.9),
      mediaType,
      signals: fallbackSignals,
      elapsedMs: performance.now() - start,
    };
  } catch {
    return null;
  }
}
