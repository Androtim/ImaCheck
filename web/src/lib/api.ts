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
  quotaRemaining?: number;
  latencyMs?: number;
  error?: string;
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
      modelTier?: ModelTier;
      explanation?: string;
      checkedAtMs?: number;
      quotaRemaining?: number;
      latencyMs?: number;
      deepCheck?: DeepCheckResult;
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
        modelTier?: ModelTier;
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

    return {
      ok: true,
      offlineFallback: false,
      quotaRemaining: typeof data.quotaRemaining === 'number' ? data.quotaRemaining : undefined,
      latencyMs: typeof data.latencyMs === 'number' ? data.latencyMs : Math.round(performance.now() - started),
      result: {
        aiProbability: Math.max(0, Math.min(1, aiProb)),
        confidence: Math.max(0, Math.min(1, rawConfidence)),
        hasSynthId,
        synthIdConfidence: typeof synthIdConfidence === 'number' ? synthIdConfidence : undefined,
        mediaType: dc?.mediaType ?? data.verdict?.mediaType ?? data.ml?.mediaType ?? params.mediaType,
        modelVersion: dc?.modelVersion ?? data.ml?.modelVersion ?? data.modelVersion ?? 'teacher-online-v1',
        modelTier: dc?.modelTier ?? data.ml?.modelTier ?? data.modelTier ?? 'teacher',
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
  explanation?: string;
  quotaRemaining?: number;
  latencyMs?: number;
  frameScores?: number[];
  error?: string;
}

export async function requestDeepCheckVideo(params: {
  filename: string;
  durationSec: number;
  frames: Array<{
    frameIndex: number;
    timestampSec: number;
    features: number[];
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

    return {
      ok: true,
      offlineFallback: false,
      aiProbability: Math.max(0, Math.min(1, aiProbability)),
      confidence: typeof videoRes.confidence === 'number' ? videoRes.confidence : 0.82,
      verdict: typeof videoRes.verdict === 'string' ? videoRes.verdict : undefined,
      explanation:
        typeof videoRes.summary === 'string'
          ? videoRes.summary
          : typeof data.explanation === 'string'
            ? data.explanation
            : 'Online analytic head evaluated extracted keyframe descriptors in ephemeral RAM.',
      quotaRemaining: typeof data.quotaRemaining === 'number' ? data.quotaRemaining : undefined,
      latencyMs: typeof data.latencyMs === 'number' ? data.latencyMs : Math.round(performance.now() - started),
      frameScores: frameScores.length > 0 ? frameScores : undefined,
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

export interface ManifestBundle {
  lite: ModelManifest;
  standard: ModelManifest;
  fromServer: boolean;
}

const FALLBACK_MANIFESTS: Record<'lite' | 'standard', ModelManifest> = {
  lite: {
    version: '1.0.0',
    tier: 'lite',
    sequenceNumber: 1,
    sizeBytes: 6 * 1024 * 1024,
    downloadUrl: '/models/imacheck-lite-v1.0.0.onnx',
    releasedAtMs: Date.now() - 86_400_000,
    releaseNotes: 'Lightweight on-device ONNX student backbone.',
  },
  standard: {
    version: '1.0.0',
    tier: 'standard',
    sequenceNumber: 1,
    sizeBytes: 24 * 1024 * 1024,
    downloadUrl: '/models/imacheck-standard-v1.0.0.onnx',
    releasedAtMs: Date.now() - 86_400_000,
    releaseNotes: 'Higher-capacity on-device ONNX student backbone.',
  },
};

function normalizeManifestEntry(
  raw: Record<string, unknown> | undefined,
  tier: 'lite' | 'standard',
): ModelManifest {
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

export async function fetchModelManifestBundle(
  settings: Pick<AppSettings, 'customServerUrl' | 'customApiKey'>,
): Promise<ManifestBundle> {
  const baseUrl = getApiBaseUrl(settings);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 7000);
  try {
    const headers = await buildAuthHeaders(settings, '');
    const resp = await fetch(`${baseUrl}/api/models/manifest`, {
      method: 'GET',
      headers,
      signal: controller.signal,
    });
    if (!resp.ok) {
      return { ...FALLBACK_MANIFESTS, fromServer: false };
    }
    const json = (await resp.json()) as Record<string, unknown>;
    const tiers = (json.tiers ?? json.models ?? json) as Record<string, unknown>;

    if (Array.isArray(tiers)) {
      const liteRaw = tiers.find((m) => (m as Record<string, unknown>)?.tier === 'lite') as
        | Record<string, unknown>
        | undefined;
      const stdRaw = tiers.find((m) => (m as Record<string, unknown>)?.tier === 'standard') as
        | Record<string, unknown>
        | undefined;
      return {
        lite: normalizeManifestEntry(liteRaw, 'lite'),
        standard: normalizeManifestEntry(stdRaw, 'standard'),
        fromServer: true,
      };
    }

    const liteRaw = (tiers.lite ?? (json.tier === 'lite' ? json : undefined)) as
      | Record<string, unknown>
      | undefined;
    const stdRaw = (tiers.standard ?? (json.tier === 'standard' ? json : undefined)) as
      | Record<string, unknown>
      | undefined;

    return {
      lite: normalizeManifestEntry(liteRaw, 'lite'),
      standard: normalizeManifestEntry(stdRaw, 'standard'),
      fromServer: true,
    };
  } catch {
    return { ...FALLBACK_MANIFESTS, fromServer: false };
  } finally {
    window.clearTimeout(timeout);
  }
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
