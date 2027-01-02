import {
  aggregateVideoVerdicts,
  combineVerdict,
  parseProvenance,
  type ModelTier,
  type ProvenanceResult,
  type VideoDetectionResult,
  type VideoFrameSample,
} from '@imacheck/core';
import { analyzeRgbaFrame, computeSha256Hex } from './forensics';

export interface VideoTemporalConsistency {
  flag: 'consistent' | 'inter_frame_flicker' | 'splice_suspected' | string;
  meanEmbeddingJump?: number;
  maxEmbeddingJump?: number;
  maxJumpTimestampSec?: number;
  summary?: string;
}

export interface AnalyzedVideoFrame extends VideoFrameSample {
  embedding?: number[];
  thumbnailDataUrl: string;
  engineLabel: string;
  latencyMs: number;
}

export interface VideoAnalysisBundle {
  fileName: string;
  mimeType: string;
  byteLength: number;
  width: number;
  height: number;
  durationSec: number;
  sha256: string;
  objectUrl: string;
  frames: AnalyzedVideoFrame[];
  result: VideoDetectionResult;
  temporalConsistency?: VideoTemporalConsistency;
  provenance: ProvenanceResult;
  inferenceEngine: 'onnx' | 'fallback';
  engineLabel: string;
  peakFrameIndex: number;
  medianAiProbability: number;
  flaggedCount: number;
  analyzedAtMs: number;
  durationMs: number;
}

function seekVideo(video: HTMLVideoElement, timestampSec: number): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      resolve();
    }, 3500);
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error('Failed to seek video frame.'));
    };
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
    };
    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    try {
      video.currentTime = Math.max(0, timestampSec);
    } catch {
      cleanup();
      resolve();
    }
  });
}

export async function analyzeVideoLocally(options: {
  file: File;
  modelTier: ModelTier;
  modelVersion: string;
  maxFrames?: number;
  onProgress?: (current: number, total: number) => void;
}): Promise<VideoAnalysisBundle> {
  const started = performance.now();
  const { file, modelTier, modelVersion, maxFrames = 8, onProgress } = options;

  // Hash up to first 4 MB for fast browser responsiveness on large videos
  const hashSlice = new Uint8Array(await file.slice(0, 4 * 1024 * 1024).arrayBuffer());
  const sha256 = await computeSha256Hex(hashSlice);
  const provenance = parseProvenance(hashSlice);

  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = objectUrl;

  await new Promise<void>((resolve, reject) => {
    const onLoaded = () => {
      video.removeEventListener('loadeddata', onLoaded);
      video.removeEventListener('error', onErr);
      resolve();
    };
    const onErr = () => {
      video.removeEventListener('loadeddata', onLoaded);
      video.removeEventListener('error', onErr);
      reject(new Error('Unable to decode video file in this browser.'));
    };
    video.addEventListener('loadeddata', onLoaded, { once: true });
    video.addEventListener('error', onErr, { once: true });
  });

  const durationSec = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
  const videoWidth = video.videoWidth || 640;
  const videoHeight = video.videoHeight || 360;

  const targetCount = Math.min(maxFrames, Math.max(4, Math.min(8, Math.ceil(durationSec))));
  const timestamps: number[] = [];
  for (let i = 0; i < targetCount; i++) {
    const frac = targetCount === 1 ? 0.5 : 0.05 + (i / (targetCount - 1)) * 0.9;
    timestamps.push(Number((durationSec * frac).toFixed(2)));
  }

  const maxSide = 384;
  const scale = Math.min(1, maxSide / Math.max(videoWidth, videoHeight));
  const w = Math.max(32, Math.round(videoWidth * scale));
  const h = Math.max(32, Math.round(videoHeight * scale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = w;
  workCanvas.height = h;
  const wCtx = workCanvas.getContext('2d', { willReadFrequently: true });
  if (!wCtx) throw new Error('Canvas 2D context unavailable.');

  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = 144;
  thumbCanvas.height = 84;
  const tCtx = thumbCanvas.getContext('2d');

  const analyzedFrames: AnalyzedVideoFrame[] = [];
  let inferenceEngine: 'onnx' | 'fallback' = 'fallback';
  let engineLabel = 'Fast Local Fallback';

  for (let i = 0; i < timestamps.length; i++) {
    const ts = timestamps[i]!;
    onProgress?.(i + 1, timestamps.length);
    await seekVideo(video, ts);
    wCtx.drawImage(video, 0, 0, w, h);
    const framePixels = wCtx.getImageData(0, 0, w, h);

    const frameEval = await analyzeRgbaFrame({
      rgba: framePixels.data,
      width: w,
      height: h,
      modelTier,
      modelVersion,
      sourceMode: 'upload',
      multiCrop: false,
    });

    inferenceEngine = frameEval.inferenceEngine;
    engineLabel = frameEval.engineLabel;

    const frameVerdict = combineVerdict(provenance, frameEval.localMl);

    let thumbUrl = '';
    if (tCtx) {
      tCtx.drawImage(workCanvas, 0, 0, 144, 84);
      thumbUrl = thumbCanvas.toDataURL('image/jpeg', 0.7);
    }

    const frameEmbedding =
      frameEval.localMl.embedding && frameEval.localMl.embedding.length > 0
        ? frameEval.localMl.embedding
        : frameEval.embedding;

    analyzedFrames.push({
      frameIndex: i,
      timestampSec: ts,
      verdict: frameVerdict,
      aiProbability: frameVerdict.aiProbability,
      mediaType: frameVerdict.mediaType,
      features: frameEval.embedding,
      embedding: frameEmbedding,
      thumbnailDataUrl: thumbUrl,
      engineLabel: frameEval.engineLabel,
      latencyMs: frameEval.latencyMs,
    });
  }

  const aggregated = aggregateVideoVerdicts(analyzedFrames, provenance);
  const coreTemporal = (
    aggregated as VideoDetectionResult & { temporalConsistency?: VideoTemporalConsistency }
  ).temporalConsistency;

  let peakFrameIndex = 0;
  let peakScore = -1;
  const sortedProbs = analyzedFrames.map((f) => f.aiProbability).sort((a, b) => a - b);
  const medianAiProbability =
    sortedProbs.length > 0 ? sortedProbs[Math.floor(sortedProbs.length / 2)]! : 0.5;
  let flaggedCount = 0;

  analyzedFrames.forEach((f, idx) => {
    if (f.aiProbability > peakScore) {
      peakScore = f.aiProbability;
      peakFrameIndex = idx;
    }
    if (f.aiProbability >= 0.65) flaggedCount++;
  });

  // Use @imacheck/core temporalConsistency directly when present, or derive a clean cosine-jump summary
  const temporalConsistency: VideoTemporalConsistency | undefined =
    coreTemporal ?? computeFallbackTemporalConsistency(analyzedFrames);

  return {
    fileName: file.name || 'video-specimen.mp4',
    mimeType: file.type || 'video/mp4',
    byteLength: file.size,
    width: videoWidth,
    height: videoHeight,
    durationSec,
    sha256,
    objectUrl,
    frames: analyzedFrames,
    result: aggregated,
    temporalConsistency,
    provenance,
    inferenceEngine,
    engineLabel,
    peakFrameIndex,
    medianAiProbability,
    flaggedCount,
    analyzedAtMs: Date.now(),
    durationMs: Math.max(1, Math.round(performance.now() - started)),
  };
}

function cosineDistance(a: ReadonlyArray<number>, b: ReadonlyArray<number>): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom < 1e-12) return 0;
  return Math.max(0, Math.min(2, 1 - dot / denom));
}

function computeFallbackTemporalConsistency(
  frames: ReadonlyArray<AnalyzedVideoFrame>,
): VideoTemporalConsistency | undefined {
  const valid = frames.filter((f) => Array.isArray(f.embedding) && f.embedding.length > 0);
  if (valid.length < 2) return undefined;

  let sumJump = 0;
  let maxJump = -1;
  let maxJumpTs = valid[1]!.timestampSec;

  for (let i = 1; i < valid.length; i++) {
    const jump = cosineDistance(valid[i - 1]!.embedding!, valid[i]!.embedding!);
    sumJump += jump;
    if (jump > maxJump) {
      maxJump = jump;
      maxJumpTs = valid[i]!.timestampSec;
    }
  }

  const meanJump = sumJump / (valid.length - 1);
  if (maxJump >= 0.45 && maxJump > meanJump * 1.8) {
    return {
      flag: 'splice_suspected',
      meanEmbeddingJump: Number(meanJump.toFixed(4)),
      maxEmbeddingJump: Number(maxJump.toFixed(4)),
      maxJumpTimestampSec: maxJumpTs,
    };
  }
  if (meanJump >= 0.28) {
    return {
      flag: 'inter_frame_flicker',
      meanEmbeddingJump: Number(meanJump.toFixed(4)),
      maxEmbeddingJump: Number(maxJump.toFixed(4)),
      maxJumpTimestampSec: maxJumpTs,
    };
  }
  return {
    flag: 'consistent',
    meanEmbeddingJump: Number(meanJump.toFixed(4)),
    maxEmbeddingJump: Number(maxJump.toFixed(4)),
    maxJumpTimestampSec: maxJumpTs,
  };
}
