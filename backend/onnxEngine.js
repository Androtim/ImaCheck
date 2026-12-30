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

/**
 * Real neural network ONNX inference engine powered by onnxruntime-node + sharp.
 * - Loads public/models/imacheck-lite-v1.0.0.onnx (or manifest-specified ONNX) when present.
 * - Decodes JPEG/PNG/WebP/AVIF strictly in RAM via sharp -> RGBA -> ImageNet-normalized NCHW Float32.
 * - Runs ONNX session and decodes ai_logit, media_type_logits, and 64-dim L2-normalized embedding
 *   via @imacheck/core decodeOnnxOutputs().
 * - Gracefully returns null if the .onnx file is not yet present on disk.
 */
export class OnnxInferenceEngine {
  constructor({ modelsDir, modelPath = '' } = {}) {
    this.modelsDir = modelsDir;
    this.explicitModelPath = modelPath;
    this.session = null;
    this.loaded = false;
    this.modelVersion = null;
    this.modelPath = null;
    this.architecture = null;
    this._loadingPromise = null;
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

  async init() {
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

  async ensureLoaded() {
    if (this.loaded && this.session) return true;
    const target = this.resolveModelTarget();
    if (!target.filePath || !fs.existsSync(target.filePath)) {
      return false;
    }
    await this.init();
    return this.loaded && Boolean(this.session);
  }

  getStatus() {
    return {
      onnxLoaded: this.loaded,
      onnxModelVersion: this.modelVersion,
      modelPath: this.loaded ? this.modelPath : null,
      architecture: this.loaded ? this.architecture : null,
    };
  }

  /**
   * Runs real neural network inference strictly in RAM from encoded JPEG/PNG/WebP/AVIF bytes.
   * Returns null if ONNX is unavailable or the input bytes are not decodable image pixels.
   */
  async inferFromImageBuffer(imageBytes) {
    const ready = await this.ensureLoaded();
    if (!ready || !this.session) {
      return null;
    }

    const startedAt = Date.now();
    try {
      const nodeBuf = Buffer.from(
        imageBytes.buffer,
        imageBytes.byteOffset,
        imageBytes.byteLength
      );

      const rgbaBuf = await sharp(nodeBuf)
        .rotate()
        .ensureAlpha()
        .resize(ONNX_INPUT_SIZE, ONNX_INPUT_SIZE, { fit: 'cover' })
        .raw()
        .toBuffer();

      const nchw = rgbaToNchwFloat32(
        rgbaBuf,
        ONNX_INPUT_SIZE,
        ONNX_INPUT_SIZE,
        ONNX_INPUT_SIZE
      );

      const inputName =
        Array.isArray(this.session.inputNames) && this.session.inputNames.length > 0
          ? this.session.inputNames[0]
          : 'input';

      const inputTensor = new ort.Tensor('float32', nchw, [
        1,
        3,
        ONNX_INPUT_SIZE,
        ONNX_INPUT_SIZE,
      ]);

      const outputs = await this.session.run({ [inputName]: inputTensor });

      const outNames = this.session.outputNames || [];
      const aiTensor = outputs.ai_logit || (outNames[0] ? outputs[outNames[0]] : null);
      const mtTensor = outputs.media_type_logits || (outNames[1] ? outputs[outNames[1]] : null);
      const embTensor = outputs.embedding || (outNames[2] ? outputs[outNames[2]] : null);

      if (!aiTensor || !mtTensor || !embTensor) {
        return null;
      }

      const aiLogit = Number(aiTensor.data[0]);
      const mediaTypeLogits = mtTensor.data;
      const rawEmbedding = embTensor.data;
      const version = this.modelVersion || '1.0.0';

      const decoded = decodeOnnxOutputs(aiLogit, mediaTypeLogits, rawEmbedding, version);

      return {
        aiProbability: decoded.prediction.aiProbability,
        confidence: decoded.prediction.confidence ?? 0.75,
        mediaType: decoded.prediction.mediaType || 'photo',
        mediaTypeProbabilities: decoded.mediaTypeProbabilities,
        embedding: decoded.embedding,
        modelVersion: version,
        modelTier: 'lite',
        provider: 'onnxruntime-node',
        latencyMs: Math.max(1, Date.now() - startedAt),
      };
    } catch {
      // Gracefully fall back if bytes cannot be decoded by sharp (e.g. truncated/synthetic bytes)
      return null;
    }
  }
}
