import type {
  CalibratedState,
  CalibratedVerdict,
  DeepCheckResult,
  ForensicResult,
  ProvenanceResult,
  ScanMode,
  VideoFrameSample,
} from './types';

/**
 * Combines local provenance, on-device forensic/ML score (or video multi-frame aggregate),
 * and optional Deep Check into ultra-compact calibrated 4-state labels:
 *  - `verified_ai` -> "C2PA AI" (or "C2PA AI · 5f")
 *  - `likely_ai`   -> "AI · 84%" (or "AI · 5f")
 *  - `uncertain`   -> "Uncertain" (or "Uncertain · 5f")
 *  - `likely_real` -> "Real" (or "Real · 5f")
 */
export function calibrateVerdict(params: {
  targetKind?: 'image' | 'video';
  provenance: ProvenanceResult;
  forensic: ForensicResult;
  deepCheck: DeepCheckResult | null;
  modeUsed: ScanMode;
  videoFrames?: VideoFrameSample[];
}): CalibratedVerdict {
  const {
    targetKind = 'image',
    provenance,
    forensic,
    deepCheck,
    modeUsed,
    videoFrames,
  } = params;

  const isVideo = targetKind === 'video' && videoFrames && videoFrames.length > 0;
  const frameTag = isVideo ? ` · ${videoFrames.length}f` : '';

  if (provenance.aiVerified) {
    const reason = provenance.generatorName
      ? `${provenance.generatorName} metadata`
      : 'C2PA AI provenance';
    return {
      targetKind,
      state: 'verified_ai',
      pillLabel: `C2PA AI${frameTag}`,
      aiPercent: 99,
      provenance,
      forensic,
      deepCheck,
      modeUsed,
      explanation: reason,
      videoFrames,
    };
  }

  let effectiveProb = forensic.aiProbability;
  if (
    deepCheck &&
    deepCheck.ok &&
    !deepCheck.offlineFallback &&
    typeof deepCheck.aiProbability === 'number'
  ) {
    effectiveProb = 0.3 * forensic.aiProbability + 0.7 * deepCheck.aiProbability;
  }

  if (provenance.aiHint && effectiveProb < 0.75) {
    effectiveProb = Math.min(0.92, effectiveProb + 0.22);
  }

  const aiPercent = Math.round(effectiveProb * 100);

  let state: CalibratedState;
  let pillLabel: string;

  if (effectiveProb >= 0.68) {
    state = 'likely_ai';
    pillLabel = isVideo ? `AI${frameTag}` : `AI · ${aiPercent}%`;
  } else if (effectiveProb <= 0.34) {
    state = 'likely_real';
    pillLabel = `Real${frameTag}`;
  } else {
    state = 'uncertain';
    pillLabel = `Uncertain${frameTag}`;
  }

  let explanation = isVideo
    ? `${aiPercent}% synthetic signal across ${videoFrames.length} frames`
    : `${aiPercent}% synthetic signal · ${forensic.mediaType}`;

  if (deepCheck?.offlineFallback) {
    explanation += ' (offline fallback)';
  } else if (deepCheck?.ok && typeof deepCheck.aiProbability === 'number') {
    explanation = `Deep Check ${Math.round(deepCheck.aiProbability * 100)}% AI · ${forensic.mediaType}`;
  }

  return {
    targetKind,
    state,
    pillLabel,
    aiPercent,
    provenance,
    forensic,
    deepCheck,
    modeUsed,
    explanation,
    videoFrames,
  };
}
