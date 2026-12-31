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
const DEFAULT_TEACHER_ARCH = 'convnext_small-multihead-int8-onnx';

/**
 * Decodes an encoded JPEG/PNG/WebP/AVIF image buffer strictly in RAM via sharp,
 * resizes to targetSize x targetSize, and converts to an ImageNet-normalized NCHW Float32 ort.Tensor.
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
    .resize(size, size, { fit: 'cover' })
    .raw()
    .toBuffer();

  const nchw = rgbaToNchwFloat32(rgbaBuf, size, size, size);
  return new ort.Tensor('float32', nchw, [1, 3, size, size]);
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
 * When teacherSession is ready, inferFromImageBuffer() prefers Cloud Teacher automatically and
 * falls back smoothly to local-lite while downloading or if unconfigured.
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

    const defaultPath = path.join(this.modelsDir, 'imacheck-lite-v1.0.0.onnx');
    return {
      filePath: defaultPath,
      version: liteEntry?.version || '1.0.0',
      architecture: liteEntry?.architecture || 'mobilenet_v3_small-multihead-fp32-onnx',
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
            return this.getStatus();
          }
          this.teacherStatus = 'downloading';
          await this._loadTeacherFromFile(this.teacherLocalPath);
          return this.getStatus();
        }

        // GCS-backed Cloud Teacher: never blocks server startup
        this.teacherStatus = 'downloading';
        const gcsManifest = await this._fetchAdjacentGcsManifest(this.teacherGcsUri);

        if (!fs.existsSync(this.teacherCachePath)) {
          await downloadGcsFileAtomic(this.teacherGcsUri, this.teacherCachePath, {
            fetchFn: this._fetchFn,
            getAccessToken: this._getAccessToken,
          });
        }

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
        return this.getStatus();
      } finally {
        this._teacherLoadingPromise = null;
      }
    })();

    return this._teacherLoadingPromise;
  }

  async init() {
    // Load local-lite eagerly (fast local disk, zero GCS dependency)
    await this.initLocal();

    // Load Cloud Teacher:
    // - If IMACHECK_TEACHER_LOCAL_PATH is configured, await local disk load directly.
    // - If IMACHECK_TEACHER_GCS_URI is configured, kick off asynchronously so Cloud Run
    //   startup probes pass immediately without waiting on GCS download.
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

  async _runSession(session, imageBytes, { inputSize, version, modelTier, architecture, isTeacher }) {
    const startedAt = Date.now();
    const inputTensor = await preprocessImageBufferToTensor(imageBytes, inputSize);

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

    const aiLogit = Number(aiTensor.data[0]);
    const mediaTypeLogits = mtTensor.data;
    const rawEmbedding = embTensor.data;

    const decoded = decodeOnnxOutputs(aiLogit, mediaTypeLogits, rawEmbedding, version);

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
      provider: 'onnxruntime-node',
      latencyMs: Math.max(1, Date.now() - startedAt),
    };
  }

  /**
   * Runs real neural network inference strictly in RAM from encoded JPEG/PNG/WebP/AVIF bytes.
   * Prefers Cloud Teacher (e.g. 256x256) when loaded; falls back smoothly to Local Lite (224x224)
   * while downloading or if unconfigured. Returns null if no ONNX model is available or image bytes are invalid.
   */
  async inferFromImageBuffer(imageBytes) {
    if (this.teacherLoaded && this.teacherSession) {
      try {
        const teacherRes = await this._runSession(this.teacherSession, imageBytes, {
          inputSize: this.teacherInputSize || this.configuredTeacherInputSize,
          version: this.teacherModelVersion || this.configuredTeacherVersion,
          modelTier: 'cloud-teacher',
          architecture: this.teacherArchitecture || DEFAULT_TEACHER_ARCH,
          isTeacher: true,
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
      });
    } catch {
      // Gracefully fall back if bytes cannot be decoded by sharp (e.g. truncated/synthetic bytes)
      return null;
    }
  }
}
