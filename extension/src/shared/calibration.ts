import type {
  CalibratedState,
  CalibratedVerdict,
  DeepCheckResult,
  ForensicResult,
  ProvenanceResult,
  ScanMode,
} from './types';

/**
 * Combines local provenance, on-device forensic/ML score, and optional Deep Check
 * into the calibrated 4-state verdict:
 *  - `verified_ai` -> "Verified AI"
 *  - `likely_ai`   -> "Likely AI XX%"
 *  - `uncertain`   -> "Uncertain"
 *  - `likely_real` -> "Likely Real"
 */
export function calibrateVerdict(params: {
  provenance: ProvenanceResult;
  forensic: ForensicResult;
  deepCheck: DeepCheckResult | null;
  modeUsed: ScanMode;
}): CalibratedVerdict {
  const { provenance, forensic, deepCheck, modeUsed } = params;

  // 1. Cryptographic / explicit AI provenance short-circuits to Verified AI
  if (provenance.aiVerified) {
    return {
      state: 'verified_ai',
      pillLabel: 'Verified AI',
      aiPercent: 99,
      provenance,
      forensic,
      deepCheck,
      modeUsed,
      explanation: provenance.summary,
    };
  }

  // 2. Blend on-device score with Deep Check if available and not offline fallback
  let effectiveProb = forensic.aiProbability;
  if (
    deepCheck &&
    deepCheck.ok &&
    !deepCheck.offlineFallback &&
    typeof deepCheck.aiProbability === 'number'
  ) {
    effectiveProb = 0.3 * forensic.aiProbability + 0.7 * deepCheck.aiProbability;
  }

  // Metadata AI hint nudges probability upward conservatively
  if (provenance.aiHint && effectiveProb < 0.75) {
    effectiveProb = Math.min(0.92, effectiveProb + 0.22);
  }

  const aiPercent = Math.round(effectiveProb * 100);

  let state: CalibratedState;
  let pillLabel: string;

  if (effectiveProb >= 0.68) {
    state = 'likely_ai';
    pillLabel = `Likely AI ${aiPercent}%`;
  } else if (effectiveProb <= 0.34) {
    state = 'likely_real';
    pillLabel = 'Likely Real';
  } else {
    state = 'uncertain';
    pillLabel = 'Uncertain';
  }

  const engineLabel =
    forensic.engine === 'onnx'
      ? `ONNX (${forensic.modelTier})`
      : 'On-device Forensic Scorer';

  let explanation = `${engineLabel}: ${aiPercent}% AI signal (${forensic.mediaType}).`;
  if (deepCheck?.offlineFallback) {
    explanation += ' Deep Check offline — showing local fallback result.';
  } else if (deepCheck?.ok && typeof deepCheck.aiProbability === 'number') {
    explanation += ` Deep Check: ${Math.round(deepCheck.aiProbability * 100)}% AI.`;
  }

  return {
    state,
    pillLabel,
    aiPercent,
    provenance,
    forensic,
    deepCheck,
    modeUsed,
    explanation,
  };
}
