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
 * and optional Deep Check into the calibrated 4-state verdict:
 *  - `verified_ai` -> "Verified AI"
 *  - `likely_ai`   -> "Likely AI XX%" (or "Likely AI XX% · 5f" for video)
 *  - `uncertain`   -> "Uncertain"
 *  - `likely_real` -> "Likely Real"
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

  const frameSuffix =
    targetKind === 'video' && videoFrames && videoFrames.length > 0
      ? ` · ${videoFrames.length}f`
      : '';

  if (provenance.aiVerified) {
    return {
      targetKind,
      state: 'verified_ai',
      pillLabel: `Verified AI${frameSuffix}`,
      aiPercent: 99,
      provenance,
      forensic,
      deepCheck,
      modeUsed,
      explanation: provenance.summary,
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
    pillLabel = `Likely AI ${aiPercent}%${frameSuffix}`;
  } else if (effectiveProb <= 0.34) {
    state = 'likely_real';
    pillLabel = `Likely Real${frameSuffix}`;
  } else {
    state = 'uncertain';
    pillLabel = `Uncertain${frameSuffix}`;
  }

  const engineLabel =
    forensic.engine === 'onnx'
      ? `ONNX (${forensic.modelTier})`
      : 'Local Forensic Scorer';

  let explanation =
    targetKind === 'video' && videoFrames
      ? `${engineLabel} across ${videoFrames.length} sampled frame${videoFrames.length === 1 ? '' : 's'}: ${aiPercent}% AI signal (${forensic.mediaType}).`
      : `${engineLabel}: ${aiPercent}% AI signal (${forensic.mediaType}).`;

  if (deepCheck?.offlineFallback) {
    explanation += ' Deep Check offline — local fallback active.';
  } else if (deepCheck?.ok && typeof deepCheck.aiProbability === 'number') {
    explanation += ` Deep Check: ${Math.round(deepCheck.aiProbability * 100)}% AI.`;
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
