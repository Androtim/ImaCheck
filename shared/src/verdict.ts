import type {
  CombinedVerdict,
  DeepCheckEscalationDecision,
  DeepCheckMode,
  DeepCheckResult,
  MediaType,
  MlPrediction,
  ProvenanceResult,
  VerdictBand,
} from './types.js';

export const LIKELY_AI_THRESHOLD = 0.72;
export const UNCERTAIN_LOWER_THRESHOLD = 0.35;
export const SYNTHID_VERIFIED_CONFIDENCE = 0.85;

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

function buildMediaTypeCaveats(mediaType: MediaType): string[] {
  switch (mediaType) {
    case 'art_3d_game':
      return [
        '3D renders, digital illustrations, and video game screenshots share smooth lighting and synthetic texture statistics with AI-generated imagery, which can elevate AI scores.',
      ];
    case 'photo_of_screen':
      return [
        'Photographing a screen introduces moiré interference, subpixel grid artifacts, and secondary camera noise that distort pixel-level forensic signals.',
      ];
    case 'screenshot_ui':
      return [
        'UI screenshots and software-rendered graphics contain sharp vector edges and flat regions rather than camera sensor noise, reducing pixel-forensic reliability.',
      ];
    case 'meme_text':
      return [
        'Memes and heavily edited images often undergo multiple social-media re-compressions and text overlays that obscure underlying sensor or generator artifacts.',
      ];
    case 'photo':
    default:
      return [];
  }
}

/**
 * Combines provenance signals, local ML prediction, and optional Deep Check results
 * into a calibrated 4-state verdict (`VERIFIED_AI`, `LIKELY_AI`, `UNCERTAIN`, `LIKELY_REAL`)
 * with honest caveats.
 */
export function combineVerdict(
  provenance: ProvenanceResult,
  localMl: MlPrediction,
  deepCheck?: DeepCheckResult,
): CombinedVerdict {
  const mediaType: MediaType =
    deepCheck?.mediaType ?? localMl.mediaType ?? 'photo';
  const localProb = clamp01(localMl.aiProbability);
  const usedDeepCheck = Boolean(deepCheck);
  const caveats: string[] = [...buildMediaTypeCaveats(mediaType)];
  const reasons: string[] = [];

  const hasSynthId =
    Boolean(deepCheck?.hasSynthId) ||
    (deepCheck?.synthIdConfidence ?? 0) >= SYNTHID_VERIFIED_CONFIDENCE;

  if (provenance.hasVerifiedAiProvenance || provenance.hasStrongAiMetadata || hasSynthId) {
    let aiProbability = 0.99;
    let confidence = 0.99;
    let basis: CombinedVerdict['basis'] = 'provenance';

    if (provenance.hasVerifiedAiProvenance) {
      reasons.push(
        `C2PA AI provenance with signed COSE_Sign1 + X.509 structure detected${
          provenance.generators.length > 0
            ? ` (${provenance.generators.join(', ')})`
            : ''
        }.`,
      );
      caveats.push(
        'C2PA structural check verified JUMBF c2cl claim and c2cs COSE_Sign1 + X.509 chain presence; online CA trust/revocation is not checked offline.',
      );
    }

    if (hasSynthId) {
      basis = provenance.hasVerifiedAiProvenance ? 'hybrid' : 'deep_check';
      const synthConf = clamp01(deepCheck?.synthIdConfidence ?? 0.97);
      aiProbability = Math.max(0.97, synthConf);
      confidence = Math.max(0.95, synthConf);
      reasons.push('SynthID AI watermark detected during Deep Check.');
    }

    if (provenance.hasStrongAiMetadata) {
      reasons.push(
        `Strong AI generator metadata found${
          provenance.generators.length > 0
            ? ` (${provenance.generators.join(', ')})`
            : ''
        }.`,
      );
      if (!provenance.hasVerifiedAiProvenance && !hasSynthId) {
        aiProbability = Math.max(0.95, localProb);
        confidence = 0.93;
        caveats.push(
          'AI provenance was read from unsigned embedded metadata (e.g., PNG workflow or IPTC/XMP tags) rather than a cryptographic signature.',
        );
      }
    }

    if (deepCheck?.explanation) {
      reasons.push(deepCheck.explanation);
    }

    return {
      band: 'VERIFIED_AI',
      aiProbability,
      confidence,
      mediaType,
      basis,
      caveats,
      reasons,
      provenance,
      usedDeepCheck,
    };
  }

  let aiProbability: number;
  let confidence: number;
  let basis: CombinedVerdict['basis'];

  if (deepCheck) {
    const deepProb = clamp01(deepCheck.aiProbability);
    const deepWeight = clamp01(deepCheck.confidence) * 0.8 + 0.1;
    const localWeight = (clamp01(localMl.confidence ?? 0.6)) * 0.25;
    const weightSum = deepWeight + localWeight;
    aiProbability = clamp01(
      (deepProb * deepWeight + localProb * localWeight) /
        (weightSum > 0 ? weightSum : 1),
    );
    confidence = clamp01(
      Math.max(deepCheck.confidence, Math.abs(aiProbability - 0.5) * 1.6),
    );
    basis = 'hybrid';
    reasons.push(
      `Combined local forensic score (${(localProb * 100).toFixed(
        0,
      )}%) with Deep Check score (${(deepProb * 100).toFixed(0)}%).`,
    );
    if (deepCheck.explanation) {
      reasons.push(deepCheck.explanation);
    }
  } else {
    aiProbability = localProb;
    const distConfidence = Math.min(0.95, 0.4 + Math.abs(aiProbability - 0.5) * 1.1);
    confidence = clamp01(localMl.confidence ?? distConfidence);
    basis = 'local_ml';
    reasons.push(
      `Calibrated local forensic model score: ${(aiProbability * 100).toFixed(0)}% AI likelihood.`,
    );
  }

  const band = bandFromProbability(aiProbability);

  if (provenance.c2paSignatureStatus === 'unsigned_claim_only') {
    caveats.push(
      'Unsigned or bare AI provenance claim text was found without a valid JUMBF COSE_Sign1 + X.509 signature structure and was not treated as verified provenance.',
    );
  }

  if (provenance.cameraHints.length > 0) {
    caveats.push(
      `Camera EXIF hints present (${provenance.cameraHints.join(
        ', ',
      )}) — informational context only; EXIF metadata can be forged or stripped and does not prove an image is real.`,
    );
  }

  if (band === 'UNCERTAIN') {
    caveats.push(
      'Forensic signals fall in the uncertain range (35%–72%); heavy compression, resizing, or post-processing may have obscured the origin.',
    );
  }

  return {
    band,
    aiProbability,
    confidence,
    mediaType,
    basis,
    caveats,
    reasons,
    provenance,
    usedDeepCheck,
  };
}

/**
 * Determines whether to escalate an analyzed image to cloud Deep Check based on user mode,
 * current verdict band, network availability, and remaining Deep Check quota.
 */
export function shouldEscalateToDeepCheck(
  mode: DeepCheckMode,
  verdict: CombinedVerdict,
  isOnline: boolean,
  quotaRemaining: number,
): DeepCheckEscalationDecision {
  if (!isOnline) {
    return {
      shouldEscalate: false,
      reason: 'offline_fallback',
      effectiveMode: 'local_first',
    };
  }

  if (quotaRemaining <= 0) {
    return {
      shouldEscalate: false,
      reason: 'quota_exhausted_fallback',
      effectiveMode: 'local_first',
    };
  }

  if (verdict.usedDeepCheck) {
    return {
      shouldEscalate: false,
      reason: 'already_deep_checked',
      effectiveMode: mode,
    };
  }

  if (mode === 'local_first') {
    return {
      shouldEscalate: false,
      reason: 'local_first_mode',
      effectiveMode: 'local_first',
    };
  }

  if (mode === 'auto_uncertain') {
    if (verdict.band === 'UNCERTAIN') {
      return {
        shouldEscalate: true,
        reason: 'auto_uncertain_triggered',
        effectiveMode: 'auto_uncertain',
      };
    }
    return {
      shouldEscalate: false,
      reason: 'auto_uncertain_confident_skip',
      effectiveMode: 'auto_uncertain',
    };
  }

  return {
    shouldEscalate: true,
    reason: 'auto_always_triggered',
    effectiveMode: 'auto_always',
  };
}
