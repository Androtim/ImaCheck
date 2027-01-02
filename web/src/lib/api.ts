import type {
  DeepCheckResult,
  MediaType,
  ModelManifest,
  ModelTier,
  UserRole,
} from '@imacheck/core';
import { auth } from './firebase';
import { getApiBaseUrl, type AppSettings } from './settings';
import { uint8ToBase64 } from './forensics';

async function buildAuthHeaders(
  settings: Pick<AppSettings, 'customApiKey'>,
  contentType = 'application/json',
): Promise<Record<string, string>> {
  const headers: Record<string, string> = {
    'X-ImaCheck-Client': 'web-pwa/2.0.0',
  };
  if (contentType) headers['Content-Type'] = contentType;
  if (settings.customApiKey.trim()) {
    headers['X-API-Key'] = settings.customApiKey.trim();
  }
  const user = auth.currentUser;
  if (user) {
    try {
      const token = await user.getIdToken();
      headers['Authorization'] = `Bearer ${token}`;
    } catch {
      // Proceed without bearer token if refresh failed offline
    }
  }
  return headers;
}

export interface BootstrapMeResponse {
  ok: boolean;
  profile?: {
    ownerId: string;
    email: string;
    displayName?: string;
    role: UserRole;
    dailyQuotaUsed: number;
    quotaResetDate: string;
    rateLimitPerDay: number;
    banned: boolean;
    gdprConsentAt?: string;
    createdAt: string;
    updatedAt: string;
  };
  error?: string;
}

export async function fetchCurrentUserMe(
  settings: Pick<AppSettings, 'customServerUrl' | 'customApiKey'>,
): Promise<BootstrapMeResponse> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(`${baseUrl}/api/me`, {
      method: 'GET',
      headers,
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return {
        ok: false,
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    return {
      ok: true,
      profile: body.profile as BootstrapMeResponse['profile'],
    };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export interface DeepCheckApiResponse {
  ok: boolean;
  offlineFallback: boolean;
  result?: DeepCheckResult;
  engineLabel?: string;
  engineTier?: string;
  engineVersion?: string;
  cropCount?: number;
  nativeResolutionCrops?: number;
  quotaRemaining?: number;
  latencyMs?: number;
  error?: string;
}

export function formatDeepCheckEngineLabel(
  tierRaw: string | undefined,
  versionRaw: string | undefined,
): string {
  const cleanVer = versionRaw ? (versionRaw.startsWith('v') ? versionRaw : `v${versionRaw}`) : '';
  const suffix = cleanVer ? ` (${cleanVer})` : '';
  const tier = (tierRaw || '').toLowerCase();
  if (tier === 'cloud-teacher' || tier === 'teacher') {
    return `Cloud Teacher${suffix}`;
  }
  if (tier === 'standard') {
    return `Cloud Standard${suffix}`;
  }
  if (tier === 'lite') {
    return `Cloud Lite${suffix}`;
  }
  return `Cloud Engine${suffix}`;
}

export async function requestDeepCheck(params: {
  strippedBytes: Uint8Array;
  sha256: string;
  width: number;
  height: number;
  mediaType: MediaType;
  localScore: number;
  embedding: number[];
  sourceMode?: 'upload' | 'camera';
  filename?: string;
  settings: AppSettings;
}): Promise<DeepCheckApiResponse> {
  const baseUrl = getApiBaseUrl(params.settings);
  const endpoint = `${baseUrl}/api/deep-check`;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 12000);
  const started = performance.now();

  try {
    const headers = await buildAuthHeaders(params.settings);
    const imageBase64 = uint8ToBase64(params.strippedBytes);
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        consentConfirmed: true,
        sha256: params.sha256,
        imageBase64,
        features: params.embedding,
        width: params.width,
        height: params.height,
        mediaType: params.mediaType,
        sourceMode: params.sourceMode ?? 'upload',
        filename: params.filename ?? '',
        localMl: {
          aiProbability: params.localScore,
          mediaType: params.mediaType,
        },
      }),
    });

    if (!resp.ok) {
      let detail = `Deep Check returned HTTP ${resp.status}`;
      try {
        const body = (await resp.json()) as { error?: string; message?: string };
        detail = body.message || body.error || detail;
      } catch {
        // ignore
      }
      return {
        ok: false,
        offlineFallback: resp.status === 503 || resp.status === 502 || resp.status === 504,
        error: detail,
      };
    }

    const data = (await resp.json()) as {
      aiProbability?: number;
      confidence?: number;
      hasSynthId?: boolean;
      synthIdConfidence?: number;
      mediaType?: MediaType;
      modelVersion?: string;
      modelTier?: string;
      explanation?: string;
      checkedAtMs?: number;
      quotaRemaining?: number;
      latencyMs?: number;
      deepCheck?: DeepCheckResult & { modelTier?: string };
      verdict?: {
        aiProbability?: number;
        confidence?: number;
        mediaType?: MediaType;
        reasons?: string[];
      };
      ml?: {
        aiProbability?: number;
        confidence?: number;
        mediaType?: MediaType;
        modelVersion?: string;
        teacherModelVersion?: string | null;
        modelTier?: string;
        architecture?: string | null;
        cropCount?: number;
        nativeResolutionCrops?: number;
      };
      synthId?: {
        detected?: boolean;
        confidence?: number;
        status?: string;
      };
    };

    const dc = data.deepCheck;
    const aiProb =
      dc?.aiProbability ??
      data.verdict?.aiProbability ??
      data.ml?.aiProbability ??
      data.aiProbability;

    if (typeof aiProb !== 'number') {
      return {
        ok: false,
        offlineFallback: true,
        error: 'Unexpected response format from Deep Check endpoint.',
      };
    }

    const rawConfidence =
      dc?.confidence ?? data.verdict?.confidence ?? data.ml?.confidence ?? data.confidence ?? 0.84;
    const hasSynthId = Boolean(dc?.hasSynthId ?? data.synthId?.detected ?? data.hasSynthId);
    const synthIdConfidence =
      dc?.synthIdConfidence ?? data.synthId?.confidence ?? data.synthIdConfidence;

    const rawTier = dc?.modelTier ?? data.ml?.modelTier ?? data.modelTier ?? 'teacher';
    const rawVersion =
      data.ml?.teacherModelVersion ??
      dc?.modelVersion ??
      data.ml?.modelVersion ??
      data.modelVersion ??
      '2.0.0';
    const normalizedTier: ModelTier =
      rawTier === 'lite' || rawTier === 'standard' ? rawTier : 'teacher';

    return {
      ok: true,
      offlineFallback: false,
      engineTier: rawTier,
      engineVersion: rawVersion,
      engineLabel: formatDeepCheckEngineLabel(rawTier, rawVersion),
      cropCount: typeof data.ml?.cropCount === 'number' ? data.ml.cropCount : undefined,
      nativeResolutionCrops:
        typeof data.ml?.nativeResolutionCrops === 'number'
          ? data.ml.nativeResolutionCrops
          : undefined,
      quotaRemaining: typeof data.quotaRemaining === 'number' ? data.quotaRemaining : undefined,
      latencyMs: typeof data.latencyMs === 'number' ? data.latencyMs : Math.round(performance.now() - started),
      result: {
        aiProbability: Math.max(0, Math.min(1, aiProb)),
        confidence: Math.max(0, Math.min(1, rawConfidence)),
        hasSynthId,
        synthIdConfidence: typeof synthIdConfidence === 'number' ? synthIdConfidence : undefined,
        mediaType: dc?.mediaType ?? data.verdict?.mediaType ?? data.ml?.mediaType ?? params.mediaType,
        modelVersion: rawVersion,
        modelTier: normalizedTier,
        explanation:
          dc?.explanation ??
          data.explanation ??
          (data.verdict?.reasons?.length ? data.verdict.reasons.join(' ') : undefined) ??
          'Ephemeral Deep Check teacher + online analytic head completed; pixels discarded from RAM.',
        checkedAtMs: dc?.checkedAtMs ?? data.checkedAtMs ?? Date.now(),
      },
    };
  } catch (err: unknown) {
    return {
      ok: false,
      offlineFallback: true,
      error:
        err instanceof Error && err.name === 'AbortError'
          ? 'Deep Check timed out — keeping local on-device result.'
          : 'Deep Check server unreachable — keeping local on-device result.',
    };
  } finally {
    window.clearTimeout(timeout);
  }
}

export interface DeepCheckVideoApiResponse {
  ok: boolean;
  offlineFallback: boolean;
  aiProbability?: number;
  confidence?: number;
  verdict?: string;
  engineLabel?: string;
  engineTier?: string;
  engineVersion?: string;
  explanation?: string;
  quotaRemaining?: number;
  latencyMs?: number;
  frameScores?: number[];
  temporalConsistency?: {
    flag: string;
    meanEmbeddingJump?: number;
    maxEmbeddingJump?: number;
    maxJumpTimestampSec?: number;
    summary?: string;
  };
  error?: string;
}

export async function requestDeepCheckVideo(params: {
  filename: string;
  durationSec: number;
  frames: Array<{
    frameIndex: number;
    timestampSec: number;
    features: number[];
    embedding?: number[];
    mediaType: MediaType;
    localAiProbability: number;
  }>;
  settings: AppSettings;
}): Promise<DeepCheckVideoApiResponse> {
  const baseUrl = getApiBaseUrl(params.settings);
  const endpoint = `${baseUrl}/api/deep-check-video`;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 16000);
  const started = performance.now();

  try {
    const headers = await buildAuthHeaders(params.settings);
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        consentConfirmed: true,
        filename: params.filename,
        durationSec: params.durationSec,
        frames: params.frames,
      }),
    });

    if (!resp.ok) {
      let detail = `Video Deep Check returned HTTP ${resp.status}`;
      try {
        const body = (await resp.json()) as { error?: string; message?: string };
        detail = body.error || body.message || detail;
      } catch {
        // ignore
      }
      return {
        ok: false,
        offlineFallback: resp.status === 503 || resp.status === 502 || resp.status === 504 || resp.status === 404,
        error: detail,
      };
    }

    const data = (await resp.json()) as Record<string, unknown>;
    const videoRes = (data.video ?? data.result ?? data) as Record<string, unknown>;
    const aiProbability =
      typeof videoRes.aiProbability === 'number'
        ? videoRes.aiProbability
        : typeof data.aiProbability === 'number'
          ? data.aiProbability
          : undefined;

    if (typeof aiProbability !== 'number') {
      return { ok: false, offlineFallback: true, error: 'Malformed Video Deep Check response.' };
    }

    const rawFrames = Array.isArray(videoRes.frames) ? videoRes.frames : [];
    const frameScores = rawFrames
      .map((f) => (typeof (f as Record<string, unknown>)?.aiProbability === 'number' ? Number((f as Record<string, unknown>).aiProbability) : null))
      .filter((v): v is number => v !== null);

    const mlMeta = (data.ml ?? videoRes.ml ?? {}) as Record<string, unknown>;
    const rawTier =
      typeof mlMeta.modelTier === 'string'
        ? mlMeta.modelTier
        : typeof data.modelTier === 'string'
          ? data.modelTier
          : 'teacher';
    const rawVersion =
      typeof mlMeta.teacherModelVersion === 'string'
        ? mlMeta.teacherModelVersion
        : typeof mlMeta.modelVersion === 'string'
          ? mlMeta.modelVersion
          : typeof data.modelVersion === 'string'
            ? data.modelVersion
            : '2.0.0';

    const rawTemporal = (videoRes.temporalConsistency ?? data.temporalConsistency) as
      | DeepCheckVideoApiResponse['temporalConsistency']
      | undefined;

    return {
      ok: true,
      offlineFallback: false,
      aiProbability: Math.max(0, Math.min(1, aiProbability)),
      confidence: typeof videoRes.confidence === 'number' ? videoRes.confidence : 0.82,
      verdict: typeof videoRes.verdict === 'string' ? videoRes.verdict : undefined,
      engineTier: rawTier,
      engineVersion: rawVersion,
      engineLabel: formatDeepCheckEngineLabel(rawTier, rawVersion),
      explanation:
        typeof videoRes.summary === 'string'
          ? videoRes.summary
          : typeof data.explanation === 'string'
            ? data.explanation
            : 'Online analytic head evaluated extracted keyframe descriptors in ephemeral RAM.',
      quotaRemaining: typeof data.quotaRemaining === 'number' ? data.quotaRemaining : undefined,
      latencyMs: typeof data.latencyMs === 'number' ? data.latencyMs : Math.round(performance.now() - started),
      frameScores: frameScores.length > 0 ? frameScores : undefined,
      temporalConsistency:
        rawTemporal && typeof rawTemporal.flag === 'string' ? rawTemporal : undefined,
    };
  } catch (err: unknown) {
    return {
      ok: false,
      offlineFallback: true,
      error:
        err instanceof Error && err.name === 'AbortError'
          ? 'Video Deep Check timed out — keeping local keyframe result.'
          : 'Video Deep Check server unreachable — keeping local keyframe result.',
    };
  } finally {
    window.clearTimeout(timeout);
  }
}

export interface ExtendedModelManifest extends ModelManifest {
  inputSize?: number;
  architecture?: string;
}

export interface ManifestBundle {
  lite: ExtendedModelManifest;
  standard: ExtendedModelManifest;
  hasStandardEntry: boolean;
  fromServer: boolean;
}

const FALLBACK_MANIFESTS: Record<'lite' | 'standard', ExtendedModelManifest> = {
  lite: {
    version: '2.1.0',
    tier: 'lite',
    sequenceNumber: 4,
    sizeBytes: 13_553_314,
    inputSize: 224,
    downloadUrl: '/models/imacheck-lite-v2.1.0.onnx',
    releasedAtMs: Date.now() - 86_400_000,
    releaseNotes: 'Lightweight MobileNetV3-Large on-device student distilled on 150k images.',
  },
  standard: {
    version: '2.1.0',
    tier: 'standard',
    sequenceNumber: 4,
    sizeBytes: 34_484_588,
    inputSize: 224,
    downloadUrl: '/models/imacheck-standard-v2.1.0.onnx',
    releasedAtMs: Date.now() - 86_400_000,
    releaseNotes: 'Higher-capacity ConvNeXt-Tiny INT8 on-device student distilled on 150k images.',
  },
};

function parseInputSize(raw: Record<string, unknown> | undefined): number {
  if (!raw) return 224;
  if (typeof raw.inputSize === 'number' && Number.isFinite(raw.inputSize) && raw.inputSize >= 64) {
    return Math.round(raw.inputSize);
  }
  const inputObj = raw.input as { shape?: unknown } | undefined;
  if (inputObj && Array.isArray(inputObj.shape) && inputObj.shape.length >= 4) {
    const dim = Number(inputObj.shape[2]);
    if (Number.isFinite(dim) && dim >= 64) return Math.round(dim);
  }
  return 224;
}

function normalizeManifestEntry(
  raw: Record<string, unknown> | undefined,
  tier: 'lite' | 'standard',
): ExtendedModelManifest {
  if (!raw) return FALLBACK_MANIFESTS[tier];
  return {
    version: typeof raw.version === 'string' ? raw.version : FALLBACK_MANIFESTS[tier].version,
    tier,
    sequenceNumber:
      typeof raw.sequenceNumber === 'number'
        ? raw.sequenceNumber
        : FALLBACK_MANIFESTS[tier].sequenceNumber,
    sizeBytes:
      typeof raw.sizeBytes === 'number' ? raw.sizeBytes : FALLBACK_MANIFESTS[tier].sizeBytes,
    inputSize: parseInputSize(raw),
    architecture: typeof raw.architecture === 'string' ? raw.architecture : undefined,
    sha256: typeof raw.sha256 === 'string' ? raw.sha256 : undefined,
    downloadUrl:
      typeof raw.downloadUrl === 'string' ? raw.downloadUrl : FALLBACK_MANIFESTS[tier].downloadUrl,
    releasedAtMs:
      typeof raw.releasedAtMs === 'number'
        ? raw.releasedAtMs
        : typeof raw.createdAt === 'string'
          ? Date.parse(raw.createdAt) || Date.now()
          : Date.now(),
    releaseNotes:
      typeof raw.releaseNotes === 'string'
        ? raw.releaseNotes
        : 'Distilled ONNX checkpoint with latest community unlearning manifest.',
  };
}

function parseManifestJson(json: Record<string, unknown>): ManifestBundle {
  const tiers = (json.models ?? json.tiers ?? json) as Record<string, unknown>;

  if (Array.isArray(tiers)) {
    const liteRaw = tiers.find((m) => (m as Record<string, unknown>)?.tier === 'lite') as
      | Record<string, unknown>
      | undefined;
    const stdRaw = tiers.find((m) => (m as Record<string, unknown>)?.tier === 'standard') as
      | Record<string, unknown>
      | undefined;
    const lite = normalizeManifestEntry(liteRaw, 'lite');
    const hasStandardEntry = Boolean(stdRaw && typeof stdRaw.downloadUrl === 'string');
    const standard = hasStandardEntry
      ? normalizeManifestEntry(stdRaw, 'standard')
      : { ...lite, tier: 'lite' as const };
    return { lite, standard, hasStandardEntry, fromServer: true };
  }

  const liteRaw = (tiers.lite ?? json.lite ?? (json.tier === 'lite' ? json : undefined)) as
    | Record<string, unknown>
    | undefined;
  const stdRaw = (tiers.standard ?? json.standard ?? (json.tier === 'standard' ? json : undefined)) as
    | Record<string, unknown>
    | undefined;

  const lite = normalizeManifestEntry(liteRaw, 'lite');
  const hasStandardEntry = Boolean(stdRaw && typeof stdRaw.downloadUrl === 'string');
  const standard = hasStandardEntry
    ? normalizeManifestEntry(stdRaw, 'standard')
    : { ...lite, tier: 'lite' as const };

  return { lite, standard, hasStandardEntry, fromServer: true };
}

export async function fetchModelManifestBundle(
  settings: Pick<AppSettings, 'customServerUrl' | 'customApiKey'>,
): Promise<ManifestBundle> {
  const baseUrl = getApiBaseUrl(settings);
  const endpoints = [`${baseUrl}/api/models/manifest`, `${baseUrl}/models/manifest.json`];

  for (const url of endpoints) {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 7000);
    try {
      const headers = await buildAuthHeaders(settings, '');
      const resp = await fetch(url, {
        method: 'GET',
        headers,
        signal: controller.signal,
      });
      if (!resp.ok) continue;
      const contentType = resp.headers.get('content-type') || '';
      if (contentType.includes('text/html')) continue;
      const json = (await resp.json()) as Record<string, unknown>;
      return parseManifestJson(json);
    } catch {
      // Try next endpoint
    } finally {
      window.clearTimeout(timeout);
    }
  }

  return { ...FALLBACK_MANIFESTS, hasStandardEntry: false, fromServer: false };
}

export async function testServerHealth(
  serverUrl: string,
  apiKey: string,
): Promise<{ ok: boolean; latencyMs: number; message: string }> {
  const base = serverUrl.trim().replace(/\/+$/, '');
  if (base && !/^https?:\/\//i.test(base)) {
    return { ok: false, latencyMs: 0, message: 'URL must start with https:// or http://localhost' };
  }
  const started = performance.now();
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 6000);
  try {
    const headers: Record<string, string> = {};
    if (apiKey.trim()) headers['X-API-Key'] = apiKey.trim();
    const resp = await fetch(`${base}/api/health`, { headers, signal: controller.signal });
    const latencyMs = Math.round(performance.now() - started);
    if (!resp.ok) {
      return { ok: false, latencyMs, message: `HTTP ${resp.status}` };
    }
    const body = (await resp.json().catch(() => ({}))) as { onlineHeadSamples?: number };
    const samplesNote =
      typeof body.onlineHeadSamples === 'number' ? ` · ${body.onlineHeadSamples} head samples` : '';
    return { ok: true, latencyMs, message: `OK · ${latencyMs}ms${samplesNote}` };
  } catch {
    return {
      ok: false,
      latencyMs: Math.round(performance.now() - started),
      message: 'Unreachable or blocked by CORS',
    };
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function postContributorApplication(
  payload: { reason: string; gdprConsent: true },
  settings: AppSettings,
): Promise<{ ok: boolean; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/contributor/apply`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    const data = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return {
        ok: false,
        error: String(data.error ?? data.message ?? `Application failed (HTTP ${resp.status})`),
      };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export interface SubmissionPayload {
  label: 'ai' | 'real';
  mediaType: MediaType;
  sourceMode: 'upload' | 'camera' | 'extension' | 'overlay';
  platformTag?: string;
  generatorHint?: string;
  imageHash: string;
  thumbnailDataUrl: string;
  embedding: number[];
  gdprConsent: true;
  exifStripped: true;
}

export async function postTrainingSubmission(
  payload: SubmissionPayload,
  settings: AppSettings,
): Promise<{ ok: boolean; id?: string; status?: string; appliedToOnlineModel?: boolean; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/submissions`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        ...payload,
        features: payload.embedding,
      }),
    });
    const data = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return {
        ok: false,
        error: String(data.error ?? data.message ?? `Submission failed (HTTP ${resp.status})`),
      };
    }
    const sub = (data.submission ?? data) as Record<string, unknown>;
    return {
      ok: true,
      id: typeof sub.id === 'string' ? sub.id : undefined,
      status: typeof sub.status === 'string' ? sub.status : undefined,
      appliedToOnlineModel: Boolean(sub.appliedToOnlineModel),
    };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function postAdminDecideApplication(
  appId: string,
  decision: 'approve_contributor' | 'approve_core_trusted' | 'reject',
  settings: AppSettings,
): Promise<{ ok: boolean; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/admin/applications/${encodeURIComponent(appId)}/decide`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ decision }),
    });
    if (!resp.ok) {
      const body = (await resp.json().catch(() => ({}))) as { error?: string; message?: string };
      return { ok: false, error: body.error || body.message || `HTTP ${resp.status}` };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function postAdminDecideSubmission(
  subId: string,
  decision: 'approve' | 'deny',
  settings: AppSettings,
): Promise<{ ok: boolean; unlearned?: boolean; message?: string; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/admin/submissions/${encodeURIComponent(subId)}/decide`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ decision }),
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return { ok: false, error: String(body.error ?? body.message ?? `HTTP ${resp.status}`) };
    }
    return {
      ok: true,
      unlearned: Boolean(body.unlearned),
      message: typeof body.message === 'string' ? body.message : undefined,
    };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function postAdminModerateUser(
  uid: string,
  updates: { banned?: boolean; rateLimitPerDay?: number; role?: UserRole },
  settings: AppSettings,
): Promise<{ ok: boolean; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/admin/users/${encodeURIComponent(uid)}/moderation`, {
      method: 'POST',
      headers,
      body: JSON.stringify(updates),
    });
    if (!resp.ok) {
      const body = (await resp.json().catch(() => ({}))) as { error?: string; message?: string };
      return { ok: false, error: body.error || body.message || `HTTP ${resp.status}` };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function fetchGdprExport(
  settings: AppSettings,
): Promise<{ ok: boolean; data?: unknown; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(`${baseUrl}/api/gdpr/export`, {
      method: 'GET',
      headers,
    });
    if (!resp.ok) {
      return { ok: false, error: `HTTP ${resp.status}` };
    }
    const data = await resp.json();
    return { ok: true, data };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function requestGdprAccountDeletion(
  settings: AppSettings,
): Promise<{ ok: boolean; unlearnedCount?: number; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, 'application/json');
    const resp = await fetch(`${baseUrl}/api/gdpr/account`, {
      method: 'DELETE',
      headers,
      body: JSON.stringify({ confirmDelete: true }),
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return { ok: false, error: String(body.error ?? body.message ?? `HTTP ${resp.status}`) };
    }
    return {
      ok: true,
      unlearnedCount: typeof body.unlearnedCount === 'number' ? body.unlearnedCount : 0,
    };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export const GITHUB_RELEASES_URL = 'https://github.com/Androtim/ImaCheck/releases';

export interface ReleaseAssetInfo {
  name: string;
  url: string;
  sizeBytes?: number;
}

export interface ReleaseChannelInfo {
  tag: string;
  name?: string;
  publishedAt?: string;
  htmlUrl: string;
  prerelease: boolean;
  androidApk: ReleaseAssetInfo | null;
  chromeZip: ReleaseAssetInfo | null;
  firefoxZip: ReleaseAssetInfo | null;
}

export interface LatestReleasesResult {
  ok: boolean;
  stable: ReleaseChannelInfo | null;
  beta: ReleaseChannelInfo | null;
  releasesUrl: string;
}

function normalizeAsset(raw: unknown): ReleaseAssetInfo | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const url =
    typeof obj.url === 'string'
      ? obj.url
      : typeof obj.downloadUrl === 'string'
        ? obj.downloadUrl
        : typeof obj.browser_download_url === 'string'
          ? obj.browser_download_url
          : '';
  if (!url) return null;
  const name = typeof obj.name === 'string' ? obj.name : url.split('/').pop() || 'download';
  const size =
    typeof obj.sizeBytes === 'number'
      ? obj.sizeBytes
      : typeof obj.size === 'number'
        ? obj.size
        : undefined;
  return { name, url, sizeBytes: size };
}

function normalizeReleaseChannel(raw: unknown, defaultPrerelease: boolean): ReleaseChannelInfo | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const tag =
    typeof obj.tag === 'string'
      ? obj.tag
      : typeof obj.tag_name === 'string'
        ? obj.tag_name
        : typeof obj.version === 'string'
          ? obj.version
          : '';
  if (!tag) return null;

  const htmlUrl =
    typeof obj.htmlUrl === 'string'
      ? obj.htmlUrl
      : typeof obj.html_url === 'string'
        ? obj.html_url
        : typeof obj.url === 'string'
          ? obj.url
          : GITHUB_RELEASES_URL;

  const assetsRaw = obj.assets;
  let androidApk: ReleaseAssetInfo | null = null;
  let chromeZip: ReleaseAssetInfo | null = null;
  let firefoxZip: ReleaseAssetInfo | null = null;

  if (Array.isArray(assetsRaw)) {
    for (const item of assetsRaw) {
      const asset = normalizeAsset(item);
      if (!asset) continue;
      if (!androidApk && /\.apk$/i.test(asset.name)) {
        androidApk = asset;
      } else if (!chromeZip && /\.zip$/i.test(asset.name) && /chrom|edge|brave|mv3/i.test(asset.name)) {
        chromeZip = asset;
      } else if (!firefoxZip && /\.zip$/i.test(asset.name) && /firefox|gecko/i.test(asset.name)) {
        firefoxZip = asset;
      }
    }
  } else if (assetsRaw && typeof assetsRaw === 'object') {
    const a = assetsRaw as Record<string, unknown>;
    androidApk = normalizeAsset(a.androidApk ?? a.android ?? a.apk);
    chromeZip = normalizeAsset(a.chromeZip ?? a.chrome ?? a.chromium);
    firefoxZip = normalizeAsset(a.firefoxZip ?? a.firefox);
  }

  // Also check top-level asset fields if backend flattens them
  androidApk = androidApk ?? normalizeAsset(obj.androidApk ?? obj.android ?? obj.apk);
  chromeZip = chromeZip ?? normalizeAsset(obj.chromeZip ?? obj.chrome);
  firefoxZip = firefoxZip ?? normalizeAsset(obj.firefoxZip ?? obj.firefox);

  return {
    tag,
    name: typeof obj.name === 'string' ? obj.name : undefined,
    publishedAt:
      typeof obj.publishedAt === 'string'
        ? obj.publishedAt
        : typeof obj.published_at === 'string'
          ? obj.published_at
          : undefined,
    htmlUrl,
    prerelease:
      typeof obj.prerelease === 'boolean'
        ? obj.prerelease
        : typeof obj.isPrerelease === 'boolean'
          ? obj.isPrerelease
          : defaultPrerelease,
    androidApk,
    chromeZip,
    firefoxZip,
  };
}

export async function fetchLatestReleases(
  settings?: Pick<AppSettings, 'customServerUrl' | 'customApiKey'>,
): Promise<LatestReleasesResult> {
  const baseUrl = settings ? getApiBaseUrl(settings) : '';
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 7000);
  try {
    const headers = settings ? await buildAuthHeaders(settings, '') : {};
    const resp = await fetch(`${baseUrl}/api/releases/latest`, {
      method: 'GET',
      headers,
      signal: controller.signal,
    });
    if (!resp.ok) {
      return { ok: false, stable: null, beta: null, releasesUrl: GITHUB_RELEASES_URL };
    }
    const contentType = resp.headers.get('content-type') || '';
    if (contentType.includes('text/html')) {
      return { ok: false, stable: null, beta: null, releasesUrl: GITHUB_RELEASES_URL };
    }
    const json = (await resp.json()) as Record<string, unknown>;
    const channels = (json.channels ?? json) as Record<string, unknown>;
    const stable = normalizeReleaseChannel(channels.stable, false);
    const beta = normalizeReleaseChannel(channels.beta ?? channels.prerelease, true);
    const releasesUrl =
      typeof json.releasesUrl === 'string' && /^https?:\/\//i.test(json.releasesUrl)
        ? json.releasesUrl
        : GITHUB_RELEASES_URL;
    return {
      ok: Boolean(stable || beta),
      stable,
      beta,
      releasesUrl,
    };
  } catch {
    return { ok: false, stable: null, beta: null, releasesUrl: GITHUB_RELEASES_URL };
  } finally {
    window.clearTimeout(timeout);
  }
}

export interface DeviceTokenInfo {
  id: string;
  label: string;
  createdAt?: string;
  lastUsedAt?: string;
  expiresAt?: string;
}

export async function createDeviceToken(
  label: string,
  settings: AppSettings,
): Promise<{ ok: boolean; token?: string; item?: DeviceTokenInfo; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/me/device-token`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ label }),
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return {
        ok: false,
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    const nested = (body.deviceToken ?? body) as Record<string, unknown>;
    const token =
      typeof body.token === 'string'
        ? body.token
        : typeof nested.token === 'string'
          ? nested.token
          : '';
    if (!token) {
      return { ok: false, error: 'Missing token in server response.' };
    }
    const item: DeviceTokenInfo | undefined =
      typeof (nested.id ?? body.id) === 'string'
        ? {
            id: String(nested.id ?? body.id),
            label: typeof nested.label === 'string' ? nested.label : label,
            createdAt:
              typeof nested.createdAt === 'string'
                ? nested.createdAt
                : new Date().toISOString(),
            expiresAt: typeof nested.expiresAt === 'string' ? nested.expiresAt : undefined,
          }
        : undefined;
    return { ok: true, token, item };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function listDeviceTokens(
  settings: AppSettings,
): Promise<{ ok: boolean; tokens: DeviceTokenInfo[]; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(`${baseUrl}/api/me/device-tokens`, {
      method: 'GET',
      headers,
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok) {
      return {
        ok: false,
        tokens: [],
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    const rawList = Array.isArray(body.tokens)
      ? body.tokens
      : Array.isArray(body.deviceTokens)
        ? body.deviceTokens
        : Array.isArray(body.items)
          ? body.items
          : [];
    const tokens: DeviceTokenInfo[] = [];
    for (const entry of rawList) {
      const obj = entry as Record<string, unknown>;
      if (!obj || typeof obj.id !== 'string') continue;
      tokens.push({
        id: obj.id,
        label: typeof obj.label === 'string' ? obj.label : 'Connected device',
        createdAt: typeof obj.createdAt === 'string' ? obj.createdAt : undefined,
        lastUsedAt: typeof obj.lastUsedAt === 'string' ? obj.lastUsedAt : undefined,
        expiresAt: typeof obj.expiresAt === 'string' ? obj.expiresAt : undefined,
      });
    }
    return { ok: true, tokens };
  } catch {
    return { ok: false, tokens: [], error: 'Server unreachable.' };
  }
}

export async function revokeDeviceToken(
  id: string,
  settings: AppSettings,
): Promise<{ ok: boolean; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(`${baseUrl}/api/me/device-token/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      headers,
    });
    if (!resp.ok) {
      const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
      return {
        ok: false,
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export interface AdminSubmissionImageResult {
  ok: boolean;
  url?: string;
  resolution?: string | null;
  error?: string;
}

export async function fetchAdminSubmissionImageUrl(
  submissionId: string,
  settings: AppSettings,
): Promise<AdminSubmissionImageResult> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(
      `${baseUrl}/api/admin/submissions/${encodeURIComponent(submissionId)}/image`,
      {
        method: 'GET',
        headers,
      },
    );
    if (!resp.ok) {
      return { ok: false, error: `HTTP ${resp.status}` };
    }
    const contentType = resp.headers.get('content-type') || '';
    if (!contentType.startsWith('image/') && contentType.includes('json')) {
      return { ok: false, error: 'Full-resolution image not available.' };
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const resolution = resp.headers.get('X-ImaCheck-Image-Resolution');
    return { ok: true, url, resolution };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export interface ConsolidationArchitecture {
  teacherBackbone: string;
  teacherParamsM: number;
  headHiddenDim: number;
  extraResidualBlocks: number;
  loraRank: number;
}

export interface ConsolidationPlan extends ConsolidationArchitecture {
  action: 'lora_merge' | 'expand_head_and_lora' | 'upgrade_backbone';
  reason: string;
}

export interface ConsolidationActiveJob {
  executionName: string;
  state: 'running' | 'succeeded' | 'failed';
  startedAt: string;
  triggeredBy: 'admin' | 'auto';
  plannedAction?: string;
}

export interface ConsolidationStatus {
  ok: boolean;
  newApprovedSinceLastRun: number;
  threshold: number;
  autoTriggerEnabled: boolean;
  cooldownHours: number;
  lastRunAt: string | null;
  lastPromotedVersion: string;
  activeJob: ConsolidationActiveJob | null;
  currentArchitecture: ConsolidationArchitecture;
  nextPlan: ConsolidationPlan;
}

export async function fetchAdminConsolidationStatus(
  settings: AppSettings,
): Promise<{ ok: boolean; status?: ConsolidationStatus; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(`${baseUrl}/api/admin/consolidation/status`, {
      method: 'GET',
      headers,
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok || !body.ok) {
      return {
        ok: false,
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    return { ok: true, status: body as unknown as ConsolidationStatus };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function postAdminConsolidationConfig(
  payload: { threshold?: number; autoTriggerEnabled?: boolean; cooldownHours?: number },
  settings: AppSettings,
): Promise<{ ok: boolean; status?: ConsolidationStatus; error?: string }> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/admin/consolidation/config`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok || !body.ok) {
      return {
        ok: false,
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    return { ok: true, status: body as unknown as ConsolidationStatus };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}

export async function postAdminConsolidationTrigger(
  payload: { force?: boolean },
  settings: AppSettings,
): Promise<{
  ok: boolean;
  triggered?: boolean;
  mode?: string;
  executionName?: string;
  status?: ConsolidationStatus;
  error?: string;
}> {
  const baseUrl = getApiBaseUrl(settings);
  try {
    const headers = await buildAuthHeaders(settings);
    const resp = await fetch(`${baseUrl}/api/admin/consolidation/trigger`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    if (!resp.ok || !body.ok) {
      return {
        ok: false,
        error: String(body.error ?? body.message ?? `HTTP ${resp.status}`),
      };
    }
    return {
      ok: true,
      triggered: Boolean(body.triggered),
      mode: typeof body.mode === 'string' ? body.mode : undefined,
      executionName: typeof body.executionName === 'string' ? body.executionName : undefined,
      status: body.status as ConsolidationStatus | undefined,
    };
  } catch {
    return { ok: false, error: 'Server unreachable.' };
  }
}
