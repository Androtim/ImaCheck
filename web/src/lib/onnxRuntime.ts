import type * as OrtModule from 'onnxruntime-web';
import {
  decodeOnnxOutputs,
  ONNX_INPUT_SIZE,
  rgbaToNchwFloat32,
  type DecodedOnnxOutput,
  type ModelManifest,
  type ModelTier,
} from '@imacheck/core';
import { getApiBaseUrl, type AppSettings } from './settings';

const ONNX_CACHE_NAME = 'imacheck-onnx-models-v1';

let ortPromise: Promise<typeof OrtModule> | null = null;
async function getOrt(): Promise<typeof OrtModule> {
  if (!ortPromise) {
    ortPromise = import('onnxruntime-web').then((mod) => {
      mod.env.wasm.numThreads = 1;
      mod.env.wasm.proxy = false;
      return mod;
    });
  }
  return ortPromise;
}

export interface OnnxDownloadProgress {
  receivedBytes: number;
  totalBytes: number;
  percent: number;
  stage: 'fetching' | 'verifying' | 'initializing' | 'done';
}

export interface OnnxDownloadResult {
  version: string;
  tier: ModelTier;
  sha256: string;
  sizeBytes: number;
  inputSize: number;
  cached: boolean;
  sessionReady: boolean;
}

export interface OnnxInferenceResult extends DecodedOnnxOutput {
  engine: 'onnx';
  modelVersion: string;
  modelTier: ModelTier;
  inputSize: number;
  latencyMs: number;
}

let activeSession: OrtModule.InferenceSession | null = null;
let activeSessionKey: string | null = null;
let activeSessionVersion = '1.0.0';
let activeSessionTier: ModelTier = 'lite';
let activeSessionInputSize = ONNX_INPUT_SIZE;

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest('SHA-256', copy.buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function cacheKeyFor(tier: ModelTier): string {
  return `/cached-onnx/imacheck-${tier}.onnx`;
}

function sanitizeInputSize(val: unknown): number {
  const n = Number(val);
  if (Number.isFinite(n) && n >= 64 && n <= 1024) return Math.round(n);
  return ONNX_INPUT_SIZE;
}

async function initSessionFromBytes(
  bytes: Uint8Array,
  tier: ModelTier,
  version: string,
  inputSize = ONNX_INPUT_SIZE,
): Promise<boolean> {
  const cleanSize = sanitizeInputSize(inputSize);
  const key = `${tier}:${version}:${cleanSize}:${bytes.byteLength}`;
  if (activeSession && activeSessionKey === key) return true;
  try {
    const ort = await getOrt();
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    activeSession = session;
    activeSessionKey = key;
    activeSessionVersion = version;
    activeSessionTier = tier;
    activeSessionInputSize = cleanSize;
    return true;
  } catch (err) {
    console.warn('ONNX session creation notice:', err);
    return false;
  }
}

export async function downloadAndCacheOnnxModel(
  manifest: ModelManifest & { inputSize?: number },
  settings: Pick<AppSettings, 'customServerUrl' | 'customApiKey'>,
  onProgress?: (p: OnnxDownloadProgress) => void,
): Promise<OnnxDownloadResult> {
  const baseUrl = getApiBaseUrl(settings);
  const rawUrl = (manifest.downloadUrl || `/models/imacheck-${manifest.tier}-v${manifest.version}.onnx`).trim();
  const targetUrl = /^https?:\/\//i.test(rawUrl)
    ? rawUrl
    : `${baseUrl}${rawUrl.startsWith('/') ? '' : '/'}${rawUrl}`;

  const totalEstimate = Math.max(1, manifest.sizeBytes || 1);
  onProgress?.({ receivedBytes: 0, totalBytes: totalEstimate, percent: 2, stage: 'fetching' });

  const headers: Record<string, string> = {};
  if (settings.customApiKey.trim()) headers['X-API-Key'] = settings.customApiKey.trim();

  const resp = await fetch(targetUrl, { headers });
  if (!resp.ok) {
    throw new Error(`Model artifact download failed (HTTP ${resp.status}).`);
  }

  const contentType = resp.headers.get('content-type') || '';
  if (contentType.includes('text/html')) {
    throw new Error('Model endpoint returned HTML instead of a binary .onnx artifact.');
  }

  const headerTotal = Number(resp.headers.get('content-length') || '0');
  const expectedTotal = headerTotal > 0 ? headerTotal : totalEstimate;

  let bytes: Uint8Array;
  if (resp.body) {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        received += value.byteLength;
        const pct = Math.min(86, Math.max(5, Math.round((received / Math.max(received, expectedTotal)) * 84)));
        onProgress?.({
          receivedBytes: received,
          totalBytes: Math.max(received, expectedTotal),
          percent: pct,
          stage: 'fetching',
        });
      }
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
  }

  if (bytes.byteLength < 64) {
    throw new Error('Downloaded model artifact is empty or truncated.');
  }

  onProgress?.({
    receivedBytes: bytes.byteLength,
    totalBytes: bytes.byteLength,
    percent: 90,
    stage: 'verifying',
  });

  const actualSha = await sha256Hex(bytes);
  if (manifest.sha256 && /^[a-f0-9]{64}$/i.test(manifest.sha256)) {
    if (actualSha.toLowerCase() !== manifest.sha256.toLowerCase()) {
      throw new Error(
        `SHA-256 verification failed (expected ${manifest.sha256.slice(0, 12)}…, received ${actualSha.slice(0, 12)}…).`,
      );
    }
  }

  const resolvedInputSize = sanitizeInputSize(manifest.inputSize);
  let cached = false;
  if (typeof window !== 'undefined' && 'caches' in window) {
    try {
      const cache = await caches.open(ONNX_CACHE_NAME);
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await cache.put(
        cacheKeyFor(manifest.tier),
        new Response(copy.buffer, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-ImaCheck-Version': manifest.version,
            'X-ImaCheck-Tier': manifest.tier,
            'X-ImaCheck-Sha256': actualSha,
            'X-ImaCheck-Input-Size': String(resolvedInputSize),
          },
        }),
      );
      cached = true;
    } catch {
      cached = false;
    }
  }

  onProgress?.({
    receivedBytes: bytes.byteLength,
    totalBytes: bytes.byteLength,
    percent: 96,
    stage: 'initializing',
  });

  const sessionReady = await initSessionFromBytes(
    bytes,
    manifest.tier,
    manifest.version,
    resolvedInputSize,
  );

  onProgress?.({
    receivedBytes: bytes.byteLength,
    totalBytes: bytes.byteLength,
    percent: 100,
    stage: 'done',
  });

  return {
    version: manifest.version,
    tier: manifest.tier,
    sha256: actualSha,
    sizeBytes: bytes.byteLength,
    inputSize: resolvedInputSize,
    cached,
    sessionReady,
  };
}

export async function getCachedTierInfo(tier: 'lite' | 'standard'): Promise<{
  cached: boolean;
  version: string | null;
  inputSize: number;
}> {
  if (typeof window === 'undefined' || !('caches' in window)) {
    return { cached: false, version: null, inputSize: ONNX_INPUT_SIZE };
  }
  try {
    const cache = await caches.open(ONNX_CACHE_NAME);
    const resp = await cache.match(cacheKeyFor(tier));
    if (!resp) return { cached: false, version: null, inputSize: ONNX_INPUT_SIZE };
    return {
      cached: true,
      version: resp.headers.get('X-ImaCheck-Version') || '1.0.0',
      inputSize: sanitizeInputSize(resp.headers.get('X-ImaCheck-Input-Size')),
    };
  } catch {
    return { cached: false, version: null, inputSize: ONNX_INPUT_SIZE };
  }
}

export async function hydrateCachedOnnxSession(preferredTier: ModelTier): Promise<{
  ready: boolean;
  version: string | null;
  tier: ModelTier;
  sha256: string | null;
  sizeBytes: number;
  inputSize: number;
}> {
  if (activeSession && activeSessionTier === preferredTier) {
    return {
      ready: true,
      version: activeSessionVersion,
      tier: activeSessionTier,
      sha256: null,
      sizeBytes: 0,
      inputSize: activeSessionInputSize,
    };
  }
  if (typeof window === 'undefined' || !('caches' in window)) {
    return {
      ready: false,
      version: null,
      tier: preferredTier,
      sha256: null,
      sizeBytes: 0,
      inputSize: ONNX_INPUT_SIZE,
    };
  }

  const tiersToTry: ModelTier[] =
    preferredTier === 'standard' ? ['standard', 'lite'] : ['lite', 'standard'];

  try {
    const cache = await caches.open(ONNX_CACHE_NAME);
    for (const tier of tiersToTry) {
      const resp = await cache.match(cacheKeyFor(tier));
      if (!resp) continue;
      const version = resp.headers.get('X-ImaCheck-Version') || '1.0.0';
      const sha256 = resp.headers.get('X-ImaCheck-Sha256');
      const inputSize = sanitizeInputSize(resp.headers.get('X-ImaCheck-Input-Size'));
      const buf = await resp.arrayBuffer();
      const bytes = new Uint8Array(buf);
      const ok = await initSessionFromBytes(bytes, tier, version, inputSize);
      if (ok) {
        return { ready: true, version, tier, sha256, sizeBytes: bytes.byteLength, inputSize };
      }
    }
  } catch {
    // Cache read error — gracefully stay in fallback mode
  }

  return {
    ready: false,
    version: null,
    tier: preferredTier,
    sha256: null,
    sizeBytes: 0,
    inputSize: ONNX_INPUT_SIZE,
  };
}

export async function runLocalOnnxInference(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  preferredTier: ModelTier,
): Promise<OnnxInferenceResult | null> {
  if (!activeSession || activeSessionTier !== preferredTier) {
    const hydrated = await hydrateCachedOnnxSession(preferredTier);
    if (!hydrated.ready || !activeSession) return null;
  }

  const started = performance.now();
  try {
    const ort = await getOrt();
    const inputSize = activeSessionInputSize || ONNX_INPUT_SIZE;
    const nchw = rgbaToNchwFloat32(rgba, width, height, inputSize);
    const inputName = activeSession.inputNames[0] || 'input';
    const inputTensor = new ort.Tensor('float32', nchw, [1, 3, inputSize, inputSize]);
    const outputs = await activeSession.run({ [inputName]: inputTensor });

    const outNames = activeSession.outputNames;
    const aiTensor = outputs['ai_logit'] ?? outputs[outNames[0] ?? ''];
    const mediaTensor = outputs['media_type_logits'] ?? outputs[outNames[1] ?? ''];
    const embTensor = outputs['embedding'] ?? outputs[outNames[2] ?? ''];

    if (!aiTensor || !mediaTensor || !embTensor) return null;

    const aiData = aiTensor.data as Float32Array;
    const mediaData = mediaTensor.data as Float32Array;
    const embData = embTensor.data as Float32Array;

    const aiLogit = Number(aiData[0] ?? 0);
    const decoded = decodeOnnxOutputs(aiLogit, mediaData, embData, activeSessionVersion);

    return {
      ...decoded,
      engine: 'onnx',
      modelVersion: activeSessionVersion,
      modelTier: activeSessionTier,
      inputSize,
      latencyMs: Math.max(1, Math.round(performance.now() - started)),
    };
  } catch (err) {
    console.warn('Local ONNX inference fell back to forensic heuristics:', err);
    return null;
  }
}

export async function clearCachedOnnxModels(): Promise<void> {
  activeSession = null;
  activeSessionKey = null;
  if (typeof window !== 'undefined' && 'caches' in window) {
    try {
      await caches.delete(ONNX_CACHE_NAME);
    } catch {
      // ignore
    }
  }
}
