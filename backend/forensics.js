import {
  LIGHTWEIGHT_FEATURE_DIM,
  parseProvenance,
  combineVerdict,
} from '@imacheck/core';

function clamp01(v) {
  if (!Number.isFinite(v)) return 0.5;
  if (v < 0) return 0;
  if (v > 1) return 1;
  return v;
}

function sigmoid(x) {
  if (x >= 20) return 1;
  if (x <= -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

export function emptyProvenanceResult() {
  return {
    format: 'unknown',
    hasC2pa: false,
    hasVerifiedAiProvenance: false,
    hasStrongAiMetadata: false,
    c2paClaims: [],
    generators: [],
    cameraHints: [],
    pngTextEntries: {},
    signals: [],
    summary: 'No raw image bytes inspected; scored from feature vector only.',
  };
}

/**
 * Deterministic 64-dimensional byte-level forensic descriptor derived strictly in RAM
 * when a client invokes /api/deep-check with imageBase64 alone (without pre-extracted RGBA features).
 */
export function extractDeterministicByteFeatures(bytes) {
  const vec = new Array(LIGHTWEIGHT_FEATURE_DIM).fill(0);
  const n = bytes.byteLength;
  if (n === 0) return vec;

  // Sample up to 262,144 bytes evenly across the buffer for bounded O(1) latency
  const maxSamples = 262_144;
  const step = Math.max(1, Math.floor(n / maxSamples));

  const hist16 = new Float64Array(16);
  const diffHist16 = new Float64Array(16);
  const blockMeans = new Float64Array(16);
  const blockCounts = new Float64Array(16);

  let sum = 0;
  let sumSq = 0;
  let diffSum = 0;
  let diffSq = 0;
  let zeroCount = 0;
  let highCount = 0;
  let transitions = 0;
  let count = 0;
  let prev = bytes[0];

  for (let i = 0; i < n; i += step) {
    const b = bytes[i];
    const norm = b / 255;
    sum += norm;
    sumSq += norm * norm;
    hist16[b >> 4] += 1;

    const d = Math.abs(b - prev);
    const dNorm = d / 255;
    diffSum += dNorm;
    diffSq += dNorm * dNorm;
    diffHist16[d >> 4] += 1;
    if (d > 64) transitions++;
    if (b === 0) zeroCount++;
    if (b >= 240) highCount++;

    const seg = Math.min(15, Math.floor((i * 16) / n));
    blockMeans[seg] += norm;
    blockCounts[seg] += 1;

    prev = b;
    count++;
  }

  const invCount = count > 0 ? 1 / count : 1;
  const mean = sum * invCount;
  const variance = Math.max(0, sumSq * invCount - mean * mean);
  const diffMean = diffSum * invCount;
  const diffVar = Math.max(0, diffSq * invCount - diffMean * diffMean);

  // Shannon entropy across 16 coarse bins (normalized 0..1)
  let entropy = 0;
  for (let i = 0; i < 16; i++) {
    const p = hist16[i] * invCount;
    vec[i] = p;
    if (p > 0) entropy -= p * Math.log2(p);
  }
  const normEntropy = entropy / 4.0;

  for (let i = 0; i < 16; i++) {
    vec[16 + i] = diffHist16[i] * invCount;
  }

  for (let i = 0; i < 16; i++) {
    vec[32 + i] = blockCounts[i] > 0 ? blockMeans[i] / blockCounts[i] : 0;
  }

  // Summary forensic statistics in dims 48..63
  vec[48] = mean;
  vec[49] = Math.sqrt(variance);
  vec[50] = diffMean;
  vec[51] = Math.sqrt(diffVar);
  vec[52] = normEntropy;
  vec[53] = transitions * invCount;
  vec[54] = zeroCount * invCount;
  vec[55] = highCount * invCount;
  vec[56] = Math.min(1, Math.log10(n + 1) / 7);
  // Format magic indicators (JPEG / PNG / WebP)
  vec[57] = n >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 ? 1 : 0;
  vec[58] = n >= 4 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47 ? 1 : 0;
  vec[59] = n >= 12 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[8] === 0x57 && bytes[9] === 0x45 ? 1 : 0;

  // Spatial gradient across 4 quarters of file payload
  for (let q = 0; q < 4; q++) {
    const a = vec[32 + q * 4];
    const b = vec[32 + q * 4 + 3];
    vec[60 + q] = Math.abs(b - a);
  }

  return vec;
}

/**
 * Calibrated Layer-2 Teacher/Forensic heuristic scorer over the 64-dim forensic feature vector
 * and optional provenance cues. Produces a conservative, calibrated base probability [0.08, 0.92]
 * before AnalyticOnlineHead adjustment so honest UNCERTAIN verdicts are preserved.
 */
export function runBuiltinTeacherScorer(features, provenance, requestedMediaType) {
  let energy = 0;
  let highFreq = 0;
  let smoothness = 0;
  let checkerboard = 0;

  for (let i = 0; i < 16; i++) {
    highFreq += Math.abs(features[i] || 0);
  }
  highFreq /= 16;

  for (let i = 16; i < 32; i++) {
    smoothness += Math.abs(features[i] || 0);
  }
  smoothness /= 16;

  for (let i = 32; i < 48; i++) {
    checkerboard += Math.abs(features[i] || 0);
  }
  checkerboard /= 16;

  for (let i = 48; i < LIGHTWEIGHT_FEATURE_DIM; i++) {
    energy += features[i] || 0;
  }
  energy /= 16;

  // Calibrated linear logit centered near 0 so ambiguous inputs stay in UNCERTAIN
  const logit =
    0.55 * (smoothness - highFreq) +
    0.35 * (checkerboard - 0.35) +
    0.25 * (energy - 0.35) -
    (provenance.cameraHints.length > 0 ? 0.25 : 0);

  const baseProb = Math.min(0.92, Math.max(0.08, sigmoid(logit)));
  const confidence = clamp01(0.45 + Math.abs(baseProb - 0.5) * 1.1);

  const mediaType = requestedMediaType || 'photo';
  return {
    aiProbability: baseProb,
    confidence,
    mediaType,
    modelVersion: '0.1.0-teacher-forensic',
    modelTier: 'teacher',
    provider: 'builtin-forensic-teacher',
  };
}

/**
 * Optionally forwards raw image bytes (base64) + features to a self-hosted Python ML Teacher worker.
 * Gracefully returns null if unconfigured or unavailable so Deep Check never crashes.
 */
export async function callPythonMlWorker({ config, imageBase64, features, filename, mediaType }) {
  if (!config.pythonMlWorkerUrl) return null;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const headers = { 'Content-Type': 'application/json' };
    if (config.pythonMlWorkerToken) {
      headers.Authorization = `Bearer ${config.pythonMlWorkerToken}`;
    }

    const resp = await fetch(`${config.pythonMlWorkerUrl}/infer`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        imageBase64: imageBase64 || undefined,
        features,
        filename: filename || undefined,
        mediaType: mediaType || undefined,
      }),
      signal: controller.signal,
    });

    if (!resp.ok) return null;
    const data = await resp.json();
    if (!data || typeof data.aiProbability !== 'number') return null;

    return {
      aiProbability: clamp01(data.aiProbability),
      confidence: clamp01(typeof data.confidence === 'number' ? data.confidence : 0.78),
      mediaType: data.mediaType || mediaType || 'photo',
      generatorFamily: data.generatorFamily || 'unknown_other',
      modelVersion: data.modelVersion || 'python-ml-worker-0.1.0',
      modelTier: 'teacher',
      features:
        Array.isArray(data.features) && data.features.length === LIGHTWEIGHT_FEATURE_DIM
          ? data.features
          : null,
      provider: 'python-ml-worker',
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

/**
 * Optional Google Cloud Verify AI API (SynthID + C2PA) adapter.
 * When not enabled/configured, cleanly returns the unavailable_fallback contract.
 */
export async function checkGoogleVerifyAi({ config, imageBytes, filename }) {
  const fallback = {
    checked: false,
    status: 'unavailable_fallback',
    provider: 'Google SynthID',
    fallbackUrl: 'https://synthid.com/',
  };

  if (!config.verifyAiEnabled || !config.verifyAiEndpoint || !imageBytes) {
    return fallback;
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const headers = { 'Content-Type': 'application/json' };
    if (config.verifyAiApiKey) {
      headers['x-goog-api-key'] = config.verifyAiApiKey;
    }

    const base64Content = Buffer.from(
      imageBytes.buffer,
      imageBytes.byteOffset,
      imageBytes.byteLength
    ).toString('base64');

    const resp = await fetch(config.verifyAiEndpoint, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        image: { content: base64Content },
        filename: filename || 'ephemeral-upload',
        checks: ['SYNTHID', 'C2PA'],
      }),
      signal: controller.signal,
    });

    if (!resp.ok) {
      return fallback;
    }

    const data = await resp.json();
    const detected = Boolean(
      data?.synthId?.detected ?? data?.watermarkDetected ?? data?.hasSynthId ?? false
    );
    const confidence = clamp01(
      Number(data?.synthId?.confidence ?? data?.confidence ?? (detected ? 0.96 : 0.1))
    );

    return {
      checked: true,
      status: detected ? 'detected' : 'not_detected',
      detected,
      confidence,
      provider: 'Google SynthID',
      fallbackUrl: 'https://synthid.com/',
    };
  } catch {
    return fallback;
  } finally {
    clearTimeout(timeout);
  }
}

/**
 * Full ephemeral RAM-only Deep Check pipeline:
 * Layer 0 provenance -> Layer 2 Teacher (+ optional Python worker) -> AnalyticOnlineHead
 * -> Optional Google Verify AI (SynthID) -> Calibrated 4-state verdict with EU AI Act caveats.
 */
export async function runDeepCheckPipeline({
  config,
  onlineModel,
  imageBytes,
  imageBase64,
  features,
  filename,
  mediaType,
  localMl,
}) {
  const startedAt = Date.now();

  // Layer 0: Provenance (in RAM only)
  const provenance = imageBytes ? parseProvenance(imageBytes) : emptyProvenanceResult();

  // Feature vector (use client-provided 64-dim forensic features or derive deterministically in RAM)
  let featureVec = features || (imageBytes ? extractDeterministicByteFeatures(imageBytes) : null);

  // Layer 2a: Optional self-hosted Python ML Worker
  const workerPred = await callPythonMlWorker({
    config,
    imageBase64,
    features: featureVec,
    filename,
    mediaType,
  });

  if (workerPred?.features) {
    featureVec = workerPred.features;
  }

  // Layer 2b: Teacher / Forensic base score
  const teacherPred =
    workerPred ||
    runBuiltinTeacherScorer(featureVec, provenance, mediaType || localMl?.mediaType);

  // Layer 2c: Analytic Online Head (RLS Ridge + Cosine k-NN with exact unlearning)
  const onlineAdjustment = onlineModel.predict(featureVec, teacherPred.aiProbability);

  // Layer 2d: Optional Google Cloud Verify AI (SynthID)
  const synthId = await checkGoogleVerifyAi({
    config,
    imageBytes,
    filename,
  });

  const deepCheckResult = {
    aiProbability: onlineAdjustment.aiProbability,
    confidence: clamp01(
      Math.max(
        teacherPred.confidence,
        onlineAdjustment.sampleCount > 0 ? Math.min(0.95, 0.55 + onlineAdjustment.maxSimilarity * 0.4) : 0
      )
    ),
    hasSynthId: Boolean(synthId.checked && synthId.detected),
    synthIdConfidence: synthId.checked ? synthId.confidence : undefined,
    mediaType: teacherPred.mediaType,
    modelVersion: teacherPred.modelVersion,
    modelTier: 'teacher',
    explanation:
      onlineAdjustment.sampleCount > 0
        ? `Teacher model (${teacherPred.provider}) adjusted by Analytic Online Head (${onlineAdjustment.sampleCount} active samples).`
        : `Server Teacher model (${teacherPred.provider}) forensic score.`,
    checkedAtMs: Date.now(),
  };

  const localMlInput =
    localMl && typeof localMl.aiProbability === 'number'
      ? {
          aiProbability: clamp01(localMl.aiProbability),
          confidence: clamp01(localMl.confidence ?? 0.6),
          mediaType: localMl.mediaType || teacherPred.mediaType,
          modelVersion: localMl.modelVersion || 'local-client',
          modelTier: localMl.modelTier || 'lite',
        }
      : {
          aiProbability: teacherPred.aiProbability,
          confidence: teacherPred.confidence,
          mediaType: teacherPred.mediaType,
          modelVersion: teacherPred.modelVersion,
          modelTier: 'teacher',
        };

  const verdict = combineVerdict(provenance, localMlInput, deepCheckResult);

  // EU AI Act probabilistic advisory disclosure
  const euDisclosure =
    'Probabilistic forensic estimate only — not absolute proof or legal fact. Cryptographic provenance (C2PA/SynthID) is reported separately from statistical ML scores.';
  if (!verdict.caveats.includes(euDisclosure)) {
    verdict.caveats.push(euDisclosure);
  }

  const latencyMs = Math.max(1, Date.now() - startedAt);

  return {
    provenance,
    ml: {
      baseAiProbability: teacherPred.aiProbability,
      aiProbability: onlineAdjustment.aiProbability,
      confidence: deepCheckResult.confidence,
      mediaType: teacherPred.mediaType,
      modelVersion: teacherPred.modelVersion,
      modelTier: teacherPred.modelTier,
      provider: teacherPred.provider,
    },
    synthId,
    onlineAdjustment,
    verdict,
    latencyMs,
  };
}
