import fs from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';
import * as ort from 'onnxruntime-node';
import {
  ONNX_INPUT_SIZE,
  rgbaToNchwFloat32,
  decodeOnnxOutputs,
} from '@imacheck/core';
import { readDiskModelManifest } from './models.js';
import { downloadGcsFileAtomic, fetchGcsObject, parseGsUri } from './gcs.js';

const DEFAULT_TEACHER_INPUT_SIZE = 256;
const DEFAULT_TEACHER_VERSION = '2.0.0';
const DEFAULT_TEACHER_ARCH = 'swinv2_base_window16_256-multihead-int8-onnx';
const DEFAULT_MAX_NATIVE_CROPS = 4;
const BLANK_PATCH_ENERGY_THRESHOLD = 0.004;
const TEACHER_ERROR_RETRY_MS = 60_000;

function l2NormalizeArray(vec) {
  const len = vec.length;
  const out = new Array(len);
  let normSq = 0;
  for (let i = 0; i < len; i++) {
    const v = Number.isFinite(vec[i]) ? Number(vec[i]) : 0;
    out[i] = v;
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    const inv = 1 / norm;
    for (let i = 0; i < len; i++) {
      out[i] *= inv;
    }
  }
  return out;
}

function boxIoU(a, b, size) {
  const x1 = Math.max(a.left, b.left);
  const y1 = Math.max(a.top, b.top);
  const x2 = Math.min(a.left + size, b.left + size);
  const y2 = Math.min(a.top + size, b.top + size);
  if (x2 <= x1 || y2 <= y1) return 0;
  const inter = (x2 - x1) * (y2 - y1);
  const union = 2 * size * size - inter;
  return union > 0 ? inter / union : 0;
}

function buildNativeCropCandidates(width, height, targetSize) {
  const maxLeft = Math.max(0, width - targetSize);
  const maxTop = Math.max(0, height - targetSize);
  const clampLeft = (v) => Math.max(0, Math.min(maxLeft, Math.round(v)));
  const clampTop = (v) => Math.max(0, Math.min(maxTop, Math.round(v)));

  const raw = [];
  const add = (left, top) => {
    raw.push({ left: clampLeft(left), top: clampTop(top) });
  };

  // 1. Exact center
  add((width - targetSize) * 0.5, (height - targetSize) * 0.5);

  // 2. 4 inner quadrants (25% / 75% centers)
  for (const fx of [0.25, 0.75]) {
    for (const fy of [0.25, 0.75]) {
      add(width * fx - targetSize * 0.5, height * fy - targetSize * 0.5);
    }
  }

  // 3. Aspect-aware grid sampling along both axes (covers tall 9:16 & wide 16:9 thoroughly)
  const cols = width >= height * 1.4 ? 4 : 3;
  const rows = height >= width * 1.4 ? 4 : 3;
  for (let r = 0; r < rows; r++) {
    const fy = rows === 1 ? 0.5 : 0.08 + (0.84 * r) / (rows - 1);
    for (let c = 0; c < cols; c++) {
      const fx = cols === 1 ? 0.5 : 0.08 + (0.84 * c) / (cols - 1);
      add(maxLeft * fx, maxTop * fy);
    }
  }

  // Deduplicate near-identical boxes (within 8px)
  const deduped = [];
  for (const cand of raw) {
    const exists = deduped.some(
      (d) => Math.abs(d.left - cand.left) <= 8 && Math.abs(d.top - cand.top) <= 8
    );
    if (!exists) deduped.push(cand);
  }
  return deduped;
}

function scorePatchEnergyOnProxy(proxyGray, proxyW, proxyH, origW, origH, box, targetSize) {
  const sx0 = Math.max(0, Math.min(proxyW - 1, Math.floor((box.left / origW) * proxyW)));
  const sy0 = Math.max(0, Math.min(proxyH - 1, Math.floor((box.top / origH) * proxyH)));
  const sx1 = Math.max(
    sx0 + 1,
    Math.min(proxyW, Math.ceil(((box.left + targetSize) / origW) * proxyW))
  );
  const sy1 = Math.max(
    sy0 + 1,
    Math.min(proxyH, Math.ceil(((box.top + targetSize) / origH) * proxyH))
  );

  let sum = 0;
  let sumSq = 0;
  let gradSum = 0;
  let gradCount = 0;
  let count = 0;

  for (let y = sy0; y < sy1; y++) {
    const rowOff = y * proxyW;
    for (let x = sx0; x < sx1; x++) {
      const v = proxyGray[rowOff + x] / 255;
      sum += v;
      sumSq += v * v;
      count++;
      if (x + 1 < sx1) {
        gradSum += Math.abs(v - proxyGray[rowOff + x + 1] / 255);
        gradCount++;
      }
      if (y + 1 < sy1) {
        gradSum += Math.abs(v - proxyGray[(y + 1) * proxyW + x] / 255);
        gradCount++;
      }
    }
  }

  if (count === 0) return 0;
  const mean = sum / count;
  const variance = Math.max(0, sumSq / count - mean * mean);
  const std = Math.sqrt(variance);
  const meanGrad = gradCount > 0 ? gradSum / gradCount : 0;
  return meanGrad + 0.5 * std;
}

/**
 * Selects up to `maxNativeCrops` native 1:1 targetSize x targetSize crop boxes ranked by
 * pixel gradient/variance detail energy while skipping blank/solid borders and avoiding heavy overlap.
 */
async function selectNativeCropBoxes(nodeBuf, origW, origH, targetSize, maxNativeCrops) {
  if (
    maxNativeCrops <= 0 ||
    Math.min(origW, origH) < targetSize ||
    Math.max(origW, origH) <= targetSize * 1.15
  ) {
    return [];
  }

  const centerBox = {
    left: Math.max(0, Math.floor((origW - targetSize) / 2)),
    top: Math.max(0, Math.floor((origH - targetSize) / 2)),
  };

  if (maxNativeCrops === 1) {
    return [centerBox];
  }

  // Lightweight grayscale proxy (~<=64KB) for fast gradient + variance detail scoring
  const { data: proxyGray, info: proxyInfo } = await sharp(nodeBuf)
    .rotate()
    .resize(256, 256, { fit: 'inside', withoutEnlargement: true })
    .grayscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const candidates = buildNativeCropCandidates(origW, origH, targetSize);
  const cx = (origW - targetSize) * 0.5;
  const cy = (origH - targetSize) * 0.5;
  const maxDist = Math.hypot(cx, cy) || 1;

  const scored = candidates.map((box) => {
    const energy = scorePatchEnergyOnProxy(
      proxyGray,
      proxyInfo.width,
      proxyInfo.height,
      origW,
      origH,
      box,
      targetSize
    );
    const centerBias = 1 - Math.hypot(box.left - cx, box.top - cy) / maxDist;
    return { ...box, energy, centerBias };
  });

  // Prefer non-blank patches when any detailed region exists; otherwise fall back to all candidates
  const detailed = scored.filter((c) => c.energy >= BLANK_PATCH_ENERGY_THRESHOLD);
  const pool = detailed.length > 0 ? detailed : scored;

  pool.sort((a, b) => {
    if (Math.abs(b.energy - a.energy) > 1e-6) return b.energy - a.energy;
    return b.centerBias - a.centerBias;
  });

  const selected = [];
  // Pass 1: strictly non-overlapping / well-spaced patches (IoU <= 0.25)
  for (const cand of pool) {
    if (selected.length >= maxNativeCrops) break;
    const overlaps = selected.some((s) => boxIoU(s, cand, targetSize) > 0.25);
    if (!overlaps) {
      selected.push({ left: cand.left, top: cand.top, energy: cand.energy });
    }
  }

  // Pass 2: if fewer than 2 patches were picked and detailed candidates remain, allow modest overlap (IoU <= 0.45)
  if (selected.length < Math.min(2, maxNativeCrops)) {
    for (const cand of pool) {
      if (selected.length >= maxNativeCrops) break;
      const already = selected.some((s) => s.left === cand.left && s.top === cand.top);
      if (already) continue;
      const overlaps = selected.some((s) => boxIoU(s, cand, targetSize) > 0.45);
      if (!overlaps) {
        selected.push({ left: cand.left, top: cand.top, energy: cand.energy });
      }
    }
  }

  return selected.length > 0 ? selected : [centerBox];
}

/**
 * Decodes an encoded JPEG/PNG/WebP/AVIF image buffer strictly in RAM via sharp,
 * resizes with aspect-preserving center cover to targetSize x targetSize, and converts
 * to an ImageNet-normalized NCHW Float32 ort.Tensor.
 * Works dynamically for 224 (local-lite), 256 (cloud-teacher), or any valid square input size.
 */
export async function preprocessImageBufferToTensor(imageBytes, targetSize = ONNX_INPUT_SIZE) {
  const size = Number.isInteger(targetSize) && targetSize >= 32 ? targetSize : ONNX_INPUT_SIZE;
  const nodeBuf = Buffer.isBuffer(imageBytes)
    ? imageBytes
    : Buffer.from(imageBytes.buffer, imageBytes.byteOffset, imageBytes.byteLength);

  const rgbaBuf = await sharp(nodeBuf)
    .rotate()
    .ensureAlpha()
    .resize(size, size, { fit: 'cover', position: 'centre' })
    .raw()
    .toBuffer();

  const nchw = rgbaToNchwFloat32(rgbaBuf, size, size, size);
  return new ort.Tensor('float32', nchw, [1, 3, size, size]);
}

/**
 * Builds View 0 (aspect-preserving global center-cover tensor) plus up to `maxNativeCrops`
 * 1:1 native-resolution pixel patch tensors (ZERO downscaling!) for high-res, portrait (9:16),
 * and landscape (16:9) images.
 */
export async function extractMultiCropTensors(
  imageBytes,
  targetSize = ONNX_INPUT_SIZE,
  { maxNativeCrops = DEFAULT_MAX_NATIVE_CROPS } = {}
) {
  const size = Number.isInteger(targetSize) && targetSize >= 32 ? targetSize : ONNX_INPUT_SIZE;
  const nodeBuf = Buffer.isBuffer(imageBytes)
    ? imageBytes
    : Buffer.from(imageBytes.buffer, imageBytes.byteOffset, imageBytes.byteLength);

  const meta = await sharp(nodeBuf).metadata();
  const rotated = typeof meta.orientation === 'number' && meta.orientation >= 5 && meta.orientation <= 8;
  const origW = Number(rotated ? meta.height : meta.width) || size;
  const origH = Number(rotated ? meta.width : meta.height) || size;

  // View 0: Aspect-preserving square center-cover global view (NEVER stretches aspect ratio)
  const globalTensor = await preprocessImageBufferToTensor(nodeBuf, size);

  // Views 1..N: Native 1:1 pixel resolution patches (ZERO downscaling)
  const nativeBoxes = await selectNativeCropBoxes(nodeBuf, origW, origH, size, maxNativeCrops);
  const nativeTensors = [];

  for (const box of nativeBoxes) {
    const patchRgba = await sharp(nodeBuf)
      .rotate()
      .extract({ left: box.left, top: box.top, width: size, height: size })
      .ensureAlpha()
      .raw()
      .toBuffer();
    const nchw = rgbaToNchwFloat32(patchRgba, size, size, size);
    nativeTensors.push(new ort.Tensor('float32', nchw, [1, 3, size, size]));
  }

  return {
    originalDimensions: { width: origW, height: origH },
    globalTensor,
    nativeTensors,
    nativeBoxes,
  };
}

/**
 * Dynamically inspects an onnxruntime-node InferenceSession's input metadata
 * to determine square spatial input size (H/W) if fixed in the ONNX graph.
 */
export function detectSessionInputSize(session, fallbackSize = ONNX_INPUT_SIZE) {
  try {
    const meta = session?.inputMetadata;
    if (!meta) return fallbackSize;

    let entry = null;
    if (Array.isArray(meta) && meta.length > 0) {
      entry = meta[0];
    } else if (typeof meta === 'object') {
      const inputName =
        Array.isArray(session.inputNames) && session.inputNames.length > 0
          ? session.inputNames[0]
          : Object.keys(meta)[0];
      entry = inputName ? meta[inputName] : null;
    }

    const shape = entry?.shape || entry?.dimensions;
    if (Array.isArray(shape) && shape.length >= 4) {
      const h = Number(shape[2]);
      const w = Number(shape[3]);
      if (Number.isInteger(h) && h >= 32 && h <= 2048 && h === w) {
        return h;
      }
    }
  } catch {
    // Ignore metadata inspection issues and fall back cleanly
  }
  return fallbackSize;
}

function readAdjacentLocalManifest(modelFilePath) {
  try {
    const manifestPath = path.join(path.dirname(modelFilePath), 'manifest.json');
    if (!fs.existsSync(manifestPath)) return null;
    return JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  } catch {
    return null;
  }
}

function extractTeacherMetadataFromManifest(manifest, fallbackVersion, fallbackSize) {
  if (!manifest || typeof manifest !== 'object') {
    return {
      version: fallbackVersion,
      inputSize: fallbackSize,
      architecture: DEFAULT_TEACHER_ARCH,
    };
  }
  const entry = manifest.teacher || manifest.models?.teacher || manifest;
  const version =
    typeof entry.version === 'string' && entry.version.trim()
      ? entry.version.trim()
      : fallbackVersion;
  const architecture =
    typeof entry.architecture === 'string' && entry.architecture.trim()
      ? entry.architecture.trim()
      : DEFAULT_TEACHER_ARCH;

  let inputSize = fallbackSize;
  const shape = entry?.input?.shape;
  if (Array.isArray(shape) && shape.length >= 4) {
    const h = Number(shape[2]);
    if (Number.isInteger(h) && h >= 32 && h <= 2048) {
      inputSize = h;
    }
  }

  return { version, inputSize, architecture };
}

/**
 * Dual-tier neural network ONNX inference engine powered by onnxruntime-node + sharp:
 * 1. Local Lite ONNX session (224x224 default from public/models/manifest.json) — zero GCS dependency.
 * 2. Optional Cloud Teacher ONNX session (256x256 default) loaded from IMACHECK_TEACHER_LOCAL_PATH
 *    or downloaded asynchronously on startup from IMACHECK_TEACHER_GCS_URI to /tmp/imacheck-teacher.onnx
 *    without blocking Express app.listen / Cloud Run startup probes.
 *
 * Uses Native-Resolution Multi-Crop Tiling (aspect-preserving global view + 1:1 native pixel patches)
 * to preserve microscopic artifacts across arbitrary portrait (9:16), landscape (16:9), and high-res images.
 */
export class OnnxInferenceEngine {
  constructor({
    modelsDir,
    modelPath = '',
    teacherGcsUri = '',
    teacherLocalPath = '',
    teacherCachePath = '/tmp/imacheck-teacher.onnx',
    teacherInputSize = DEFAULT_TEACHER_INPUT_SIZE,
    teacherInputSizeExplicit = false,
    teacherVersion = DEFAULT_TEACHER_VERSION,
    modelsGcsBucket = '',
    fetchFn = fetch,
    getAccessToken,
  } = {}) {
    this.modelsDir = modelsDir;
    this.explicitModelPath = modelPath;

    // Local Lite session state
    this.session = null;
    this.loaded = false;
    this.modelVersion = null;
    this.modelPath = null;
    this.architecture = null;
    this.localInputSize = ONNX_INPUT_SIZE;
    this._loadingPromise = null;

    // Optional Cloud Teacher session state
    this.teacherGcsUri = (teacherGcsUri || '').trim();
    this.teacherLocalPath = (teacherLocalPath || '').trim();
    this.teacherCachePath = (teacherCachePath || '/tmp/imacheck-teacher.onnx').trim();
    this.configuredTeacherInputSize =
      Number.isInteger(teacherInputSize) && teacherInputSize >= 32
        ? teacherInputSize
        : DEFAULT_TEACHER_INPUT_SIZE;
    this.teacherInputSizeExplicit = Boolean(teacherInputSizeExplicit);
    this.configuredTeacherVersion = (teacherVersion || DEFAULT_TEACHER_VERSION).trim();
    this.modelsGcsBucket = (modelsGcsBucket || '').trim();
    this.dynamicModelsGcsPrefix = '';
    this.latestPointer = null;
    this._lastLatestCheckAt = 0;
    this._fetchFn = fetchFn;
    this._getAccessToken = getAccessToken;

    this.teacherSession = null;
    this.teacherLoaded = false;
    this.teacherModelVersion = null;
    this.teacherInputSize = null;
    this.teacherArchitecture = null;
    this.teacherStatus =
      this.teacherLocalPath || this.teacherGcsUri ? 'downloading' : 'disabled';
    this._teacherLoadingPromise = null;
    this._teacherLastErrorAt = 0;
  }

  resolveModelTarget() {
    const diskManifest = readDiskModelManifest(this.modelsDir);
    const liteEntry = diskManifest?.lite || diskManifest?.models?.lite || diskManifest || null;

    if (this.explicitModelPath) {
      return {
        filePath: this.explicitModelPath,
        version: liteEntry?.version || '1.0.0',
        architecture: liteEntry?.architecture || 'mobilenet_v3_small-multihead-fp32-onnx',
      };
    }

    if (liteEntry?.downloadUrl && typeof liteEntry.downloadUrl === 'string') {
      const base = path.basename(liteEntry.downloadUrl);
      if (base && base.endsWith('.onnx')) {
        const candidate = path.join(this.modelsDir, base);
        if (fs.existsSync(candidate)) {
          return {
            filePath: candidate,
            version: liteEntry.version || '1.0.0',
            architecture: liteEntry.architecture || 'mobilenet_v3_small-multihead-fp32-onnx',
          };
        }
      }
    }

    const v21Path = path.join(this.modelsDir, 'imacheck-lite-v2.1.0.onnx');
    const v2Path = path.join(this.modelsDir, 'imacheck-lite-v2.0.0.onnx');
    const defaultPath = fs.existsSync(v21Path)
      ? v21Path
      : fs.existsSync(v2Path)
        ? v2Path
        : path.join(this.modelsDir, 'imacheck-lite-v1.0.0.onnx');
    const inferredVersion = defaultPath === v21Path ? '2.1.0' : defaultPath === v2Path ? '2.0.0' : '1.0.0';
    return {
      filePath: defaultPath,
      version: liteEntry?.version || inferredVersion,
      architecture:
        liteEntry?.architecture ||
        (defaultPath === v21Path || defaultPath === v2Path
          ? 'mobilenet_v3_large-multiscale-highpass-multihead-fp32-onnx'
          : 'mobilenet_v3_small-multihead-fp32-onnx'),
    };
  }

  async initLocal() {
    if (this.loaded && this.session) {
      return this.getStatus();
    }
    if (this._loadingPromise) {
      return this._loadingPromise;
    }

    this._loadingPromise = (async () => {
      try {
        const target = this.resolveModelTarget();
        if (!target.filePath || !fs.existsSync(target.filePath)) {
          this.loaded = false;
          this.modelVersion = null;
          this.modelPath = null;
          return this.getStatus();
        }

        const session = await ort.InferenceSession.create(target.filePath, {
          executionProviders: ['cpu'],
        });

        this.session = session;
        this.loaded = true;
        this.modelVersion = target.version;
        this.modelPath = target.filePath;
        this.architecture = target.architecture;
        this.localInputSize = detectSessionInputSize(session, ONNX_INPUT_SIZE);
        return this.getStatus();
      } catch (err) {
        console.error('[ImaCheck] ONNX model failed to load:', err?.message || 'load_error');
        this.session = null;
        this.loaded = false;
        this.modelVersion = null;
        this.modelPath = null;
        return this.getStatus();
      } finally {
        this._loadingPromise = null;
      }
    })();

    return this._loadingPromise;
  }

  async _loadTeacherFromFile(filePath, metadataOverride = null) {
    const loadStartedAt = Date.now();
    const localManifest = metadataOverride || readAdjacentLocalManifest(filePath);
    const meta = extractTeacherMetadataFromManifest(
      localManifest,
      this.configuredTeacherVersion,
      this.configuredTeacherInputSize
    );

    const session = await ort.InferenceSession.create(filePath, {
      executionProviders: ['cpu'],
    });

    const fallbackSize = this.teacherInputSizeExplicit
      ? this.configuredTeacherInputSize
      : meta.inputSize;
    const detectedSize = detectSessionInputSize(session, fallbackSize);

    this.teacherSession = session;
    this.teacherLoaded = true;
    this.teacherModelVersion = meta.version;
    this.teacherInputSize = detectedSize;
    this.teacherArchitecture = meta.architecture;
    this.teacherStatus = 'ready';
    this._teacherLastErrorAt = 0;

    const loadMs = Math.max(1, Date.now() - loadStartedAt);
    console.log(
      `[ImaCheck] Cloud Teacher ready (v${meta.version}, ${detectedSize}x${detectedSize}, loaded in ${loadMs}ms)`
    );
  }

  async _fetchAdjacentGcsManifest(teacherGcsUri) {
    const parsed = parseGsUri(teacherGcsUri);
    if (!parsed) return null;
    const lastSlash = parsed.objectPath.lastIndexOf('/');
    const manifestObj =
      lastSlash >= 0
        ? `${parsed.objectPath.slice(0, lastSlash + 1)}manifest.json`
        : 'manifest.json';
    const manifestUri = `gs://${parsed.bucket}/${manifestObj}`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const resp = await fetchGcsObject(manifestUri, {
        fetchFn: this._fetchFn,
        getAccessToken: this._getAccessToken,
        signal: controller.signal,
      });
      if (!resp.ok) return null;
      return await resp.json();
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  startTeacherBackgroundLoad() {
    if (this._teacherLoadingPromise) {
      return this._teacherLoadingPromise;
    }
    if (!this.teacherLocalPath && !this.teacherGcsUri) {
      this.teacherStatus = 'disabled';
      return Promise.resolve(this.getStatus());
    }

    this._teacherLoadingPromise = (async () => {
      try {
        if (this.teacherLocalPath) {
          if (!fs.existsSync(this.teacherLocalPath)) {
            console.error('[ImaCheck] Cloud Teacher local path not found');
            this.teacherStatus = 'error';
            this.teacherLoaded = false;
            this._teacherLastErrorAt = Date.now();
            return this.getStatus();
          }
          this.teacherStatus = 'downloading';
          await this._loadTeacherFromFile(this.teacherLocalPath);
          return this.getStatus();
        }

        // GCS-backed Cloud Teacher: never blocks server startup
        this.teacherStatus = 'downloading';
        console.log('[ImaCheck] Cloud Teacher downloading from GCS...');
        const dlStartedAt = Date.now();
        const gcsManifest = await this._fetchAdjacentGcsManifest(this.teacherGcsUri);

        if (!fs.existsSync(this.teacherCachePath)) {
          await downloadGcsFileAtomic(this.teacherGcsUri, this.teacherCachePath, {
            fetchFn: this._fetchFn,
            getAccessToken: this._getAccessToken,
          });
        }

        const dlMs = Math.max(1, Date.now() - dlStartedAt);
        const sizeBytes = fs.existsSync(this.teacherCachePath)
          ? fs.statSync(this.teacherCachePath).size
          : 0;
        const sizeMB = (sizeBytes / (1024 * 1024)).toFixed(1);
        console.log(
          `[ImaCheck] Cloud Teacher downloaded (${sizeMB} MB in ${dlMs}ms), initializing ONNX session...`
        );

        await this._loadTeacherFromFile(this.teacherCachePath, gcsManifest);
        return this.getStatus();
      } catch (err) {
        console.error(
          '[ImaCheck] Cloud Teacher model failed to load:',
          err?.message || 'teacher_load_error'
        );
        this.teacherSession = null;
        this.teacherLoaded = false;
        this.teacherModelVersion = null;
        this.teacherInputSize = null;
        this.teacherArchitecture = null;
        this.teacherStatus = 'error';
        this._teacherLastErrorAt = Date.now();
        return this.getStatus();
      } finally {
        this._teacherLoadingPromise = null;
      }
    })();

    return this._teacherLoadingPromise;
  }

  /**
   * Awaits an in-flight Cloud Teacher GCS download + ORT session init up to `timeoutMs`
   * so Cloud Run keeps CPUs unthrottled during cold-start warmup or the first Deep Check.
   */
  async waitForTeacherReady(timeoutMs = 25000) {
    if (this.teacherLoaded && this.teacherSession) {
      return true;
    }
    if (!this.teacherGcsUri && !this.teacherLocalPath) {
      return false;
    }
    if (this.teacherStatus === 'error') {
      if (Date.now() - this._teacherLastErrorAt < TEACHER_ERROR_RETRY_MS) {
        return false;
      }
    }

    const loadPromise = this._teacherLoadingPromise || this.startTeacherBackgroundLoad();
    let timer;
    try {
      await Promise.race([
        loadPromise,
        new Promise((resolve) => {
          timer = setTimeout(resolve, timeoutMs);
          if (typeof timer.unref === 'function') timer.unref();
        }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }

    return this.teacherLoaded && Boolean(this.teacherSession);
  }

  getEffectiveModelsGcsPrefix(fallbackPrefix = '') {
    return this.dynamicModelsGcsPrefix || fallbackPrefix || '';
  }

  /**
   * Optional GCS `latest.json` pointer check so newly promoted consolidation versions (e.g. v2.1.0)
   * hot-reload automatically without redeploying Cloud Run.
   * 100% backwards-compatible if `IMACHECK_MODELS_GCS_BUCKET` is unset or `latest.json` does not exist.
   */
  async checkAndReloadFromLatestPointer({ force = false, bucket } = {}) {
    const targetBucket = (bucket || this.modelsGcsBucket || '').trim();
    if (!targetBucket) {
      return {
        ok: true,
        checked: false,
        reloaded: false,
        reason: 'bucket_not_configured',
        latestVersion: this.teacherModelVersion || this.modelVersion,
        teacherStatus: this.teacherStatus,
      };
    }

    const now = Date.now();
    if (!force && now - this._lastLatestCheckAt < 60_000) {
      return {
        ok: true,
        checked: false,
        reloaded: false,
        reason: 'throttled',
        latestVersion: this.latestPointer?.version || this.teacherModelVersion || this.modelVersion,
        teacherStatus: this.teacherStatus,
      };
    }
    this._lastLatestCheckAt = now;

    const latestUri = `gs://${targetBucket}/latest.json`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    let pointer = null;
    try {
      const resp = await fetchGcsObject(latestUri, {
        fetchFn: this._fetchFn,
        getAccessToken: this._getAccessToken,
        signal: controller.signal,
      });
      if (!resp.ok) {
        return {
          ok: true,
          checked: true,
          reloaded: false,
          reason: resp.status === 404 ? 'latest_not_found' : `http_${resp.status}`,
          latestVersion: this.teacherModelVersion || this.modelVersion,
          teacherStatus: this.teacherStatus,
        };
      }
      pointer = await resp.json();
    } catch {
      return {
        ok: true,
        checked: true,
        reloaded: false,
        reason: 'fetch_error',
        latestVersion: this.teacherModelVersion || this.modelVersion,
        teacherStatus: this.teacherStatus,
      };
    } finally {
      clearTimeout(timer);
    }

    if (!pointer || typeof pointer !== 'object') {
      return {
        ok: true,
        checked: true,
        reloaded: false,
        reason: 'invalid_pointer',
        latestVersion: this.teacherModelVersion || this.modelVersion,
        teacherStatus: this.teacherStatus,
      };
    }

    this.latestPointer = pointer;
    const latestVersion = typeof pointer.version === 'string' ? pointer.version.trim() : '';
    const rawPrefix =
      typeof pointer.modelsGcsPrefix === 'string' && pointer.modelsGcsPrefix.trim()
        ? pointer.modelsGcsPrefix.trim().replace(/\/+$/, '')
        : typeof pointer.prefix === 'string' && pointer.prefix.trim()
        ? `gs://${targetBucket}/${pointer.prefix.trim().replace(/^\/+|\/+$/g, '')}`
        : latestVersion
        ? `gs://${targetBucket}/v${latestVersion.replace(/^v/i, '')}`
        : '';

    if (rawPrefix && parseGsUri(`${rawPrefix}/manifest.json`)) {
      this.dynamicModelsGcsPrefix = rawPrefix;
    }

    const nextTeacherUri =
      typeof pointer.teacherGcsUri === 'string' && pointer.teacherGcsUri.trim()
        ? pointer.teacherGcsUri.trim()
        : typeof pointer.teacherFile === 'string' && rawPrefix
        ? `${rawPrefix}/${path.basename(pointer.teacherFile)}`
        : '';

    const previousVersion = this.teacherModelVersion || this.configuredTeacherVersion;
    const versionChanged = Boolean(latestVersion && latestVersion !== this.teacherModelVersion);
    const uriChanged = Boolean(nextTeacherUri && nextTeacherUri !== this.teacherGcsUri);

    if (nextTeacherUri && parseGsUri(nextTeacherUri) && (versionChanged || uriChanged || force)) {
      const safeVer = (latestVersion || String(Date.now())).replace(/[^a-zA-Z0-9._-]/g, '_');
      this.teacherGcsUri = nextTeacherUri;
      if (latestVersion) this.configuredTeacherVersion = latestVersion;
      if (Number.isInteger(pointer.inputSize) && pointer.inputSize >= 32) {
        this.configuredTeacherInputSize = pointer.inputSize;
      }
      this.teacherCachePath = `/tmp/imacheck-teacher-${safeVer}.onnx`;
      this._teacherLoadingPromise = null;
      this.teacherStatus = 'downloading';
      console.log(
        `[ImaCheck] Hot-reloading Cloud Teacher from latest.json (v${latestVersion || 'unknown'})...`
      );
      if (force) {
        await this.startTeacherBackgroundLoad();
      } else {
        void this.startTeacherBackgroundLoad();
      }
      return {
        ok: true,
        checked: true,
        reloaded: true,
        previousVersion,
        latestVersion: latestVersion || this.teacherModelVersion,
        modelsGcsPrefix: this.dynamicModelsGcsPrefix,
        teacherStatus: this.teacherStatus,
      };
    }

    return {
      ok: true,
      checked: true,
      reloaded: false,
      previousVersion,
      latestVersion: latestVersion || this.teacherModelVersion || this.modelVersion,
      modelsGcsPrefix: this.dynamicModelsGcsPrefix,
      teacherStatus: this.teacherStatus,
    };
  }

  async init() {
    await this.initLocal();

    if (this.teacherLocalPath) {
      await this.startTeacherBackgroundLoad();
    } else if (this.teacherGcsUri) {
      void this.startTeacherBackgroundLoad();
    } else {
      this.teacherStatus = 'disabled';
    }

    return this.getStatus();
  }

  async ensureLoaded() {
    if (this.loaded && this.session) return true;
    const target = this.resolveModelTarget();
    if (!target.filePath || !fs.existsSync(target.filePath)) {
      return false;
    }
    await this.initLocal();
    return this.loaded && Boolean(this.session);
  }

  getStatus() {
    return {
      onnxLoaded: this.loaded,
      onnxModelVersion: this.modelVersion,
      modelPath: this.loaded ? this.modelPath : null,
      architecture: this.loaded ? this.architecture : null,
      teacherLoaded: this.teacherLoaded,
      teacherModelVersion: this.teacherLoaded ? this.teacherModelVersion : null,
      teacherInputSize: this.teacherLoaded ? this.teacherInputSize : null,
      teacherStatus: this.teacherStatus,
    };
  }

  async _runSingleTensor(session, inputTensor) {
    const inputName =
      Array.isArray(session.inputNames) && session.inputNames.length > 0
        ? session.inputNames[0]
        : 'input';

    const outputs = await session.run({ [inputName]: inputTensor });

    const outNames = session.outputNames || [];
    const aiTensor = outputs.ai_logit || (outNames[0] ? outputs[outNames[0]] : null);
    const mtTensor = outputs.media_type_logits || (outNames[1] ? outputs[outNames[1]] : null);
    const embTensor = outputs.embedding || (outNames[2] ? outputs[outNames[2]] : null);

    if (!aiTensor || !mtTensor || !embTensor) {
      return null;
    }

    return {
      aiLogit: Number(aiTensor.data[0]),
      mediaTypeLogits: Array.from(mtTensor.data, Number),
      unitEmbedding: l2NormalizeArray(embTensor.data),
    };
  }

  async _runSession(
    session,
    imageBytes,
    { inputSize, version, modelTier, architecture, isTeacher, maxNativeCrops = DEFAULT_MAX_NATIVE_CROPS }
  ) {
    const startedAt = Date.now();
    const { originalDimensions, globalTensor, nativeTensors } = await extractMultiCropTensors(
      imageBytes,
      inputSize,
      { maxNativeCrops }
    );

    const globalRaw = await this._runSingleTensor(session, globalTensor);
    if (!globalRaw) return null;

    const nativeRaws = [];
    for (const patchTensor of nativeTensors) {
      const patchRaw = await this._runSingleTensor(session, patchTensor);
      if (patchRaw) nativeRaws.push(patchRaw);
    }

    const nativeResolutionCrops = nativeRaws.length;
    const cropCount = 1 + nativeResolutionCrops;
    const multiCropApplied = nativeResolutionCrops > 0;

    let fusedAiLogit = globalRaw.aiLogit;
    let fusedMtLogits = globalRaw.mediaTypeLogits;
    let fusedEmbedding = globalRaw.unitEmbedding;

    if (multiCropApplied) {
      // Fuse ai_logit: 0.45 * global + 0.55 * mean(nativePatches)
      let nativeAiSum = 0;
      for (const p of nativeRaws) nativeAiSum += p.aiLogit;
      const nativeAiMean = nativeAiSum / nativeResolutionCrops;
      fusedAiLogit = 0.45 * globalRaw.aiLogit + 0.55 * nativeAiMean;

      // Fuse media_type_logits: 0.60 * global + 0.40 * mean(nativePatches)
      const mtLen = globalRaw.mediaTypeLogits.length;
      fusedMtLogits = new Array(mtLen);
      for (let c = 0; c < mtLen; c++) {
        let patchMtSum = 0;
        for (const p of nativeRaws) {
          patchMtSum += Number(p.mediaTypeLogits[c] ?? 0);
        }
        fusedMtLogits[c] =
          0.6 * Number(globalRaw.mediaTypeLogits[c] ?? 0) +
          0.4 * (patchMtSum / nativeResolutionCrops);
      }

      // Fuse embedding: mean of L2-normalized crop embeddings, then re-L2-normalize to unit length
      const embLen = globalRaw.unitEmbedding.length;
      const meanEmb = new Array(embLen).fill(0);
      for (let i = 0; i < embLen; i++) {
        let s = globalRaw.unitEmbedding[i];
        for (const p of nativeRaws) {
          s += Number(p.unitEmbedding[i] ?? 0);
        }
        meanEmb[i] = s / cropCount;
      }
      fusedEmbedding = l2NormalizeArray(meanEmb);
    }

    const decoded = decodeOnnxOutputs(fusedAiLogit, fusedMtLogits, fusedEmbedding, version);

    return {
      aiProbability: decoded.prediction.aiProbability,
      confidence: decoded.prediction.confidence ?? 0.75,
      mediaType: decoded.prediction.mediaType || 'photo',
      mediaTypeProbabilities: decoded.mediaTypeProbabilities,
      embedding: decoded.embedding,
      modelVersion: version,
      teacherModelVersion: isTeacher ? version : null,
      modelTier,
      architecture: architecture || null,
      inputSize,
      cropCount,
      nativeResolutionCrops,
      originalDimensions,
      multiCropApplied,
      provider: 'onnxruntime-node',
      latencyMs: Math.max(1, Date.now() - startedAt),
    };
  }

  /**
   * Runs real neural network inference strictly in RAM from encoded JPEG/PNG/WebP/AVIF bytes
   * with Native-Resolution Multi-Crop Tiling.
   * Prefers Cloud Teacher (e.g. 256x256) when loaded; falls back smoothly to Local Lite (224x224)
   * while downloading or if unconfigured. Returns null if no ONNX model is available or image bytes are invalid.
   */
  async inferFromImageBuffer(imageBytes, { maxNativeCrops = DEFAULT_MAX_NATIVE_CROPS } = {}) {
    // Keep Cloud Run CPUs unthrottled on the first cold-start Deep Check if GCS download is still in flight
    if (
      this.teacherGcsUri &&
      !this.teacherLoaded &&
      this.teacherStatus === 'downloading'
    ) {
      await this.waitForTeacherReady(25000);
    }

    if (this.teacherLoaded && this.teacherSession) {
      try {
        const teacherRes = await this._runSession(this.teacherSession, imageBytes, {
          inputSize: this.teacherInputSize || this.configuredTeacherInputSize,
          version: this.teacherModelVersion || this.configuredTeacherVersion,
          modelTier: 'cloud-teacher',
          architecture: this.teacherArchitecture || DEFAULT_TEACHER_ARCH,
          isTeacher: true,
          maxNativeCrops,
        });
        if (teacherRes) return teacherRes;
      } catch {
        // Fall through to local-lite if teacher inference fails on this image
      }
    }

    const ready = await this.ensureLoaded();
    if (!ready || !this.session) {
      return null;
    }

    try {
      return await this._runSession(this.session, imageBytes, {
        inputSize: this.localInputSize || ONNX_INPUT_SIZE,
        version: this.modelVersion || '1.0.0',
        modelTier: 'local-lite',
        architecture: this.architecture || 'mobilenet_v3_small-multihead-fp32-onnx',
        isTeacher: false,
        maxNativeCrops,
      });
    } catch {
      // Gracefully fall back if bytes cannot be decoded by sharp (e.g. truncated/synthetic bytes)
      return null;
    }
  }
}
