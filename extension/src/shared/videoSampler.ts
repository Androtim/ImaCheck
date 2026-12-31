import { scoreImageForensics } from './forensics';
import { tryRunOnnxHook } from './onnxHook';
import type {
  ForensicResult,
  MediaType,
  ModelTier,
  VideoFrameSample,
} from './types';

export const MIN_VIDEO_WIDTH_PX = 200;
export const MIN_VIDEO_HEIGHT_PX = 160;
export const MAX_VIDEO_FRAMES = 5;
export const VIDEO_SAMPLE_INTERVAL_MS = 1500;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function isEligibleVideo(video: HTMLVideoElement): boolean {
  if (!video.isConnected) return false;
  if (video.readyState < 2) return false; // HAVE_CURRENT_DATA or higher
  const rect = video.getBoundingClientRect();
  return (
    rect.width >= MIN_VIDEO_WIDTH_PX && rect.height >= MIN_VIDEO_HEIGHT_PX
  );
}

/**
 * Captures the current `<video>` frame onto a bounded offscreen `<canvas>` (max 256px)
 * and evaluates it using the ONNX model (if loaded) or Canvas 2D forensic scorer.
 * Returns `null` safely if the video stream is CORS-tainted or DRM-protected.
 */
export async function sampleVideoKeyframe(
  video: HTMLVideoElement,
  frameIndex: number,
  modelTier: ModelTier,
  inputSize = 224,
): Promise<{
  sample: VideoFrameSample;
  forensic: ForensicResult;
  jpegCropBase64?: string;
} | null> {
  if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
    return null;
  }

  const minDim = Math.min(video.videoWidth, video.videoHeight);
  const sx = Math.floor((video.videoWidth - minDim) / 2);
  const sy = Math.floor((video.videoHeight - minDim) / 2);
  const canvasSize = Math.min(Math.max(256, inputSize), Math.max(96, minDim));

  const canvas = document.createElement('canvas');
  canvas.width = canvasSize;
  canvas.height = canvasSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  try {
    ctx.drawImage(
      video,
      sx,
      sy,
      minDim,
      minDim,
      0,
      0,
      canvasSize,
      canvasSize,
    );
    const imageData = ctx.getImageData(0, 0, canvasSize, canvasSize);
    const baseline = scoreImageForensics(imageData);
    const onnx = await tryRunOnnxHook(
      imageData,
      modelTier,
      baseline.mediaType,
      baseline.signals,
      inputSize,
    );
    const forensic = onnx ?? baseline;

    let jpegCropBase64: string | undefined;
    try {
      jpegCropBase64 = canvas.toDataURL('image/jpeg', 0.8).split(',')[1];
    } catch {
      jpegCropBase64 = undefined;
    }

    return {
      sample: {
        frameIndex,
        timestampSec: Number.isFinite(video.currentTime)
          ? Math.max(0, video.currentTime)
          : 0,
        aiProbability: forensic.aiProbability,
        confidence: forensic.confidence,
        mediaType: forensic.mediaType,
        engine: forensic.engine,
      },
      forensic,
      jpegCropBase64,
    };
  } catch {
    // CORS-tainted MSE stream or protected playback — fail quietly without mutating video element
    return null;
  }
}

/**
 * Aggregates up to 5 video frame scores using trimmed-mean + peak-suspicion voting.
 */
export function aggregateVideoFrames(
  frames: VideoFrameSample[],
  lastForensic: ForensicResult,
): ForensicResult {
  if (frames.length === 0) return lastForensic;

  const probs = frames.map((f) => f.aiProbability).sort((a, b) => a - b);
  let trimmedSlice = probs;
  if (probs.length >= 4) {
    trimmedSlice = probs.slice(1, probs.length - 1);
  } else if (probs.length === 3) {
    trimmedSlice = probs.slice(1);
  }

  const trimmedMean =
    trimmedSlice.reduce((acc, v) => acc + v, 0) / trimmedSlice.length;
  const peakProb = probs[probs.length - 1];
  const highVoteRatio =
    probs.filter((p) => p >= 0.68).length / Math.max(1, probs.length);

  // Trimmed mean stabilizes noise while peak-suspicion voting catches localized AI segments
  const aggregatedProb = clamp01(
    0.6 * trimmedMean + 0.3 * peakProb + 0.1 * highVoteRatio,
  );

  // Majority vote for mediaType
  const counts = new Map<MediaType, number>();
  for (const f of frames) {
    counts.set(f.mediaType, (counts.get(f.mediaType) ?? 0) + 1);
  }
  let dominantType = lastForensic.mediaType;
  let bestCount = -1;
  for (const [mt, c] of counts.entries()) {
    if (c > bestCount) {
      bestCount = c;
      dominantType = mt;
    }
  }

  const avgConf =
    frames.reduce((acc, f) => acc + f.confidence, 0) / frames.length;

  return {
    ...lastForensic,
    aiProbability: aggregatedProb,
    confidence: clamp01(avgConf + 0.08),
    mediaType: dominantType,
  };
}
