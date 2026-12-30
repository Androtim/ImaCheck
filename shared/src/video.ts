import type {
  MediaType,
  ProvenanceResult,
  VerdictBand,
  VideoDetectionResult,
  VideoFrameSample,
  VideoSuspiciousSegment,
} from './types.js';
import { LIKELY_AI_THRESHOLD, UNCERTAIN_LOWER_THRESHOLD } from './verdict.js';

export const VIDEO_SUSPICIOUS_FRAME_THRESHOLD = 0.65;

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

function bandFromProbability(aiProbability: number): VerdictBand {
  if (aiProbability >= LIKELY_AI_THRESHOLD) return 'LIKELY_AI';
  if (aiProbability >= UNCERTAIN_LOWER_THRESHOLD) return 'UNCERTAIN';
  return 'LIKELY_REAL';
}

function getDominantMediaType(frames: ReadonlyArray<VideoFrameSample>): MediaType {
  if (frames.length === 0) return 'photo';
  const counts = new Map<MediaType, number>();
  for (const frame of frames) {
    counts.set(frame.mediaType, (counts.get(frame.mediaType) ?? 0) + 1);
  }
  let bestType: MediaType = frames[0]!.mediaType;
  let bestCount = -1;
  for (const [type, count] of counts.entries()) {
    if (count > bestCount) {
      bestCount = count;
      bestType = type;
    }
  }
  return bestType;
}

function buildVideoCaveats(
  dominantMediaType: MediaType,
  provenance?: ProvenanceResult,
): string[] {
  const caveats: string[] = [];

  if (dominantMediaType === 'art_3d_game') {
    caveats.push(
      'Video frames predominantly depict 3D renders, digital art, or video game footage, which share smooth shading and synthetic texture statistics with AI-generated video.',
    );
  } else if (dominantMediaType === 'screenshot_ui') {
    caveats.push(
      'Video frames predominantly show UI/screen recordings with sharp vector text and flat fills, reducing camera-sensor forensic reliability.',
    );
  } else if (dominantMediaType === 'photo_of_screen') {
    caveats.push(
      'Video appears to be recorded off a physical screen, introducing moiré patterns and secondary camera noise that distort pixel forensics.',
    );
  } else if (dominantMediaType === 'meme_text') {
    caveats.push(
      'Video frames contain heavy text overlays or social-media re-compression artifacts that obscure underlying forensic residuals.',
    );
  }

  if (
    provenance &&
    provenance.cameraHints.length > 0 &&
    !provenance.hasVerifiedAiProvenance
  ) {
    caveats.push(
      `Container camera metadata hints (${provenance.cameraHints.join(
        ', ',
      )}) are informational only and do not prove video authenticity.`,
    );
  }

  return caveats;
}

function extractSuspiciousSegments(
  sortedFrames: ReadonlyArray<VideoFrameSample>,
): {
  segments: VideoSuspiciousSegment[];
  maxConsecutiveHigh: number;
  bestSegmentMean: number;
} {
  const segments: VideoSuspiciousSegment[] = [];
  let maxConsecutiveHigh = 0;
  let bestSegmentMean = 0;

  let runStartIdx = -1;
  let runPeak = 0;
  let runSum = 0;

  const finalizeRun = (endIdx: number) => {
    if (runStartIdx < 0) return;
    const len = endIdx - runStartIdx + 1;
    const runMean = runSum / len;
    segments.push({
      startSec: sortedFrames[runStartIdx]!.timestampSec,
      endSec: sortedFrames[endIdx]!.timestampSec,
      peakAiProbability: runPeak,
    });
    if (
      len > maxConsecutiveHigh ||
      (len === maxConsecutiveHigh && runMean > bestSegmentMean)
    ) {
      maxConsecutiveHigh = len;
      bestSegmentMean = runMean;
    }
    runStartIdx = -1;
    runPeak = 0;
    runSum = 0;
  };

  for (let i = 0; i < sortedFrames.length; i++) {
    const prob = clamp01(sortedFrames[i]!.aiProbability);
    if (prob >= VIDEO_SUSPICIOUS_FRAME_THRESHOLD) {
      if (runStartIdx < 0) {
        runStartIdx = i;
        runPeak = prob;
        runSum = prob;
      } else {
        if (prob > runPeak) runPeak = prob;
        runSum += prob;
      }
    } else {
      finalizeRun(i - 1);
    }
  }
  finalizeRun(sortedFrames.length - 1);

  return { segments, maxConsecutiveHigh, bestSegmentMean };
}

function computeTrimmedMean(probs: ReadonlyArray<number>): number {
  const n = probs.length;
  if (n === 0) return 0.5;
  const sorted = [...probs].sort((a, b) => a - b);

  if (n <= 2) {
    let sum = 0;
    for (const p of sorted) sum += p;
    return sum / n;
  }

  const trim = Math.max(1, Math.floor(n * 0.15));
  const start = Math.min(trim, Math.floor((n - 1) / 2));
  const end = n - start;
  let sum = 0;
  for (let i = start; i < end; i++) {
    sum += sorted[i]!;
  }
  return sum / Math.max(1, end - start);
}

function computeTopQuartileMean(probs: ReadonlyArray<number>): number {
  const n = probs.length;
  if (n === 0) return 0.5;
  const sortedDesc = [...probs].sort((a, b) => b - a);
  const topCount = Math.max(1, Math.ceil(n * 0.25));
  let sum = 0;
  for (let i = 0; i < topCount; i++) {
    sum += sortedDesc[i]!;
  }
  return sum / topCount;
}

/**
 * Aggregates sampled video keyframe verdicts into a single calibrated `VideoDetectionResult`
 * using robust temporal aggregation:
 * - Trimmed mean across frames (resistant to isolated noisy frames)
 * - Top-quartile peak suspicion (catches AI-generated clips spliced into real footage)
 * - Consecutive-frame consistency bonus for sustained suspicious segments
 */
export function aggregateVideoVerdicts(
  frames: ReadonlyArray<VideoFrameSample>,
  provenance?: ProvenanceResult,
): VideoDetectionResult {
  const sortedFrames = [...frames].sort((a, b) =>
    a.timestampSec !== b.timestampSec
      ? a.timestampSec - b.timestampSec
      : a.frameIndex - b.frameIndex,
  );

  const hasContainerVerifiedAi = Boolean(
    provenance?.hasVerifiedAiProvenance || provenance?.hasStrongAiMetadata,
  );
  const hasFrameVerifiedAi = sortedFrames.some(
    (f) => f.verdict.band === 'VERIFIED_AI',
  );

  if (sortedFrames.length === 0) {
    const caveats = buildVideoCaveats('photo', provenance);
    if (hasContainerVerifiedAi) {
      const prob = provenance?.hasVerifiedAiProvenance ? 0.99 : 0.95;
      caveats.push(
        'No video frames were sampled; verdict is based on container provenance metadata.',
      );
      return {
        verdict: 'VERIFIED_AI',
        aiProbability: prob,
        confidence: 0.95,
        frameCount: 0,
        suspiciousSegments: [],
        frames: [],
        dominantMediaType: 'photo',
        provenance,
        caveats,
        summary: `Verified AI video provenance detected (${
          provenance?.generators.join(', ') || 'container metadata'
        }) with 0 frames sampled.`,
      };
    }

    caveats.push('No video frames were sampled for temporal forensic analysis.');
    return {
      verdict: 'UNCERTAIN',
      aiProbability: 0.5,
      confidence: 0,
      frameCount: 0,
      suspiciousSegments: [],
      frames: [],
      dominantMediaType: 'photo',
      provenance,
      caveats,
      summary: 'Unable to determine video authenticity: 0 frames analyzed.',
    };
  }

  const dominantMediaType = getDominantMediaType(sortedFrames);
  const caveats = buildVideoCaveats(dominantMediaType, provenance);
  const probs = sortedFrames.map((f) => clamp01(f.aiProbability));
  const { segments, maxConsecutiveHigh, bestSegmentMean } =
    extractSuspiciousSegments(sortedFrames);

  const trimmedMean = computeTrimmedMean(probs);
  const topQuartileMean = computeTopQuartileMean(probs);

  let consistencyBonus = 0;
  if (maxConsecutiveHigh >= 2) {
    const strength = Math.max(
      0,
      Math.min(1, (bestSegmentMean - VIDEO_SUSPICIOUS_FRAME_THRESHOLD) / 0.25),
    );
    const runFactor = Math.min(1, (maxConsecutiveHigh - 1) / 2);
    consistencyBonus = 0.2 * runFactor * (0.4 + 0.6 * strength);
  }

  if (hasContainerVerifiedAi || hasFrameVerifiedAi) {
    const prob = Math.max(
      provenance?.hasVerifiedAiProvenance || hasFrameVerifiedAi ? 0.97 : 0.95,
      topQuartileMean,
    );
    if (
      provenance?.hasStrongAiMetadata &&
      !provenance.hasVerifiedAiProvenance &&
      !hasFrameVerifiedAi
    ) {
      caveats.push(
        'AI provenance was read from unsigned container metadata rather than a cryptographic signature.',
      );
    }
    return {
      verdict: 'VERIFIED_AI',
      aiProbability: clamp01(prob),
      confidence: 0.98,
      frameCount: sortedFrames.length,
      suspiciousSegments: segments,
      frames: sortedFrames,
      dominantMediaType,
      provenance,
      caveats,
      summary: `Verified AI provenance detected across ${sortedFrames.length} sampled video frames.`,
    };
  }

  const aiProbability = clamp01(
    0.6 * trimmedMean + 0.4 * topQuartileMean + consistencyBonus,
  );
  const verdict = bandFromProbability(aiProbability);

  const baseConfidence = Math.min(
    0.96,
    0.42 + Math.abs(aiProbability - 0.5) * 1.1,
  );
  const frameCoverageBoost = Math.min(0.08, sortedFrames.length * 0.01);
  const confidence = clamp01(baseConfidence + frameCoverageBoost);

  if (segments.length > 0 && trimmedMean < 0.55) {
    const rangeText = segments
      .map((s) => `${s.startSec.toFixed(1)}s–${s.endSec.toFixed(1)}s`)
      .join(', ');
    caveats.push(
      `Suspicious AI-like segment(s) detected at ${rangeText} within otherwise lower-scoring footage (possible spliced or partially generated clip).`,
    );
  }

  if (verdict === 'UNCERTAIN') {
    caveats.push(
      'Temporal forensic signals fall in the uncertain band (35%–72%); video compression, re-encoding, or mixed real/synthetic frames may reduce certainty.',
    );
  }

  let summary: string;
  if (verdict === 'LIKELY_AI') {
    summary =
      segments.length > 0 && trimmedMean < 0.55
        ? `Likely AI or spliced AI segment(s) detected across ${sortedFrames.length} frames (aggregate ${(
            aiProbability * 100
          ).toFixed(0)}%, ${segments.length} suspicious segment${
            segments.length > 1 ? 's' : ''
          }).`
        : `Likely AI-generated video across ${sortedFrames.length} sampled frames (aggregate ${(
            aiProbability * 100
          ).toFixed(0)}%).`;
  } else if (verdict === 'LIKELY_REAL') {
    summary = `Likely real video across ${sortedFrames.length} sampled frames (aggregate ${(
      aiProbability * 100
    ).toFixed(0)}% AI likelihood).`;
  } else {
    summary = `Uncertain video authenticity across ${sortedFrames.length} sampled frames (aggregate ${(
      aiProbability * 100
    ).toFixed(0)}% AI likelihood).`;
  }

  return {
    verdict,
    aiProbability,
    confidence,
    frameCount: sortedFrames.length,
    suspiciousSegments: segments,
    frames: sortedFrames,
    dominantMediaType,
    provenance,
    caveats,
    summary,
  };
}
