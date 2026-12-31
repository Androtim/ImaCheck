import {
  computeSha256Hex,
  saveOnnxModelToCache,
} from './shared/onnxHook';
import {
  DEFAULT_DEEP_CHECK_URL,
  DEFAULT_MODEL_MANIFEST_URL,
  DEFAULT_SETTINGS,
  TWELVE_HOURS_MS,
  type ActiveTabInspection,
  type ContributeResult,
  type DeepCheckResult,
  type DeviceProfile,
  type MediaType,
  type ModelManifestInfo,
  type ModelTier,
  type RuntimeRequest,
  type RuntimeResponse,
  type TabScanStats,
} from './shared/types';
import { getExtApi, getSettings, updateSettings } from './shared/webext';

const MODEL_POLL_ALARM = 'imacheck-model-manifest-poll';
const MAX_IMAGE_FETCH_BYTES = 15 * 1024 * 1024; // 15 MB safety cap

const ext = getExtApi();

function uint8ToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, i + chunkSize);
    parts.push(String.fromCharCode(...sub));
  }
  return btoa(parts.join(''));
}

function resolveDeepCheckEndpoint(rawServerUrl: string): string {
  const clean = (rawServerUrl || DEFAULT_DEEP_CHECK_URL).trim().replace(/\/+$/, '');
  if (/\/(api\/)?deep-check$/i.test(clean)) {
    return clean;
  }
  return `${clean}/api/deep-check`;
}

function resolveManifestEndpoint(
  rawManifestUrl: string,
  rawServerUrl: string,
): string {
  const trimmed = rawManifestUrl.trim();
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  const base = (rawServerUrl || DEFAULT_DEEP_CHECK_URL).trim().replace(/\/+$/, '');
  return base ? `${base}/api/models/manifest` : DEFAULT_MODEL_MANIFEST_URL;
}

function resolveUrlMaybeRelative(candidate: string, baseUrl: string): string {
  if (!candidate) return '';
  try {
    return new URL(candidate, baseUrl).toString();
  } catch {
    return candidate;
  }
}

function resolveServerOrigin(rawServerUrl: string): string {
  const raw = (rawServerUrl || DEFAULT_DEEP_CHECK_URL).trim();
  try {
    const u = new URL(raw);
    return u.origin;
  } catch {
    return raw.replace(/\/+(api\/.*)?$/, '');
  }
}

function mapMediaTypeForApi(mt: MediaType): string {
  switch (mt) {
    case 'Screenshot/UI':
      return 'screenshot_ui';
    case 'Meme':
      return 'meme_text';
    case '3D/Game':
      return 'art_3d_game';
    default:
      return 'photo';
  }
}

async function handleFetchDeviceProfile(
  tokenOverride?: string,
): Promise<DeviceProfile> {
  const settings = await getSettings();
  const token = (tokenOverride ?? settings.deviceToken ?? '').trim();
  if (!token) {
    await updateSettings({ deviceToken: '', deviceProfile: null });
    throw new Error('Enter a device token (imk_...) first.');
  }

  const base = resolveServerOrigin(settings.deepCheckServerUrl);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8_000);

  try {
    let resp = await fetch(`${base}/api/me/profile`, {
      method: 'GET',
      headers: {
        Authorization: `Bearer ${token}`,
        'X-ImaCheck-Client': 'webext-mv3/2.0.0',
      },
      credentials: 'omit',
      signal: controller.signal,
    });

    if (resp.status === 404) {
      resp = await fetch(`${base}/api/me`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${token}`,
          'X-ImaCheck-Client': 'webext-mv3/2.0.0',
        },
        credentials: 'omit',
        signal: controller.signal,
      });
    }

    const payload = (await resp.json().catch(() => ({}))) as {
      ok?: boolean;
      error?: string;
      email?: string;
      role?: string;
      profile?: { email?: string; role?: string };
    };

    if (!resp.ok) {
      throw new Error(payload.error || `Token rejected (HTTP ${resp.status}).`);
    }

    const p = payload.profile ?? payload;
    const email = (p.email ?? '').trim();
    const role = (p.role ?? 'user').trim();
    if (!email) {
      throw new Error('Invalid profile response from server.');
    }

    const profile: DeviceProfile = { email, role };
    await updateSettings({ deviceToken: token, deviceProfile: profile });
    return profile;
  } finally {
    clearTimeout(timer);
  }
}

async function handleContributeMedia(
  req: Extract<RuntimeRequest, { type: 'CONTRIBUTE_MEDIA' }>,
): Promise<ContributeResult> {
  const settings = await getSettings();
  const token = (settings.deviceToken ?? '').trim();
  if (!token) {
    return {
      ok: false,
      appliedLive: false,
      statusLabel: 'Token required',
      error: 'Add your imk_... device token in the ImaCheck popup first.',
    };
  }

  let imageBase64 = req.imageBase64Jpeg;
  if (!imageBase64 && req.imageUrl && /^https?:\/\//i.test(req.imageUrl)) {
    const fetched = await handleFetchImageBytes(req.imageUrl);
    imageBase64 = fetched.base64;
  }
  if (!imageBase64) {
    return {
      ok: false,
      appliedLive: false,
      statusLabel: 'No image bytes',
      error: 'Unable to capture image bytes for contribution.',
    };
  }

  const base = resolveServerOrigin(settings.deepCheckServerUrl);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 12_000);

  try {
    const resp = await fetch(`${base}/api/contributions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
        'X-ImaCheck-Client': 'webext-mv3/2.0.0',
      },
      credentials: 'omit',
      body: JSON.stringify({
        imageBase64,
        label: req.label,
        mediaType: mapMediaTypeForApi(req.mediaType),
        sourceApp: req.sourceApp,
        sourceMode: 'extension',
        sha256: req.sha256Hex,
        localScore: req.localScore,
        gdprConsent: true,
      }),
      signal: controller.signal,
    });

    const data = (await resp.json().catch(() => ({}))) as {
      ok?: boolean;
      error?: string;
      appliedLive?: boolean;
      appliedToOnlineModel?: boolean;
      status?: string;
      submission?: {
        id?: string;
        status?: string;
        appliedToOnlineModel?: boolean;
      };
    };

    if (!resp.ok || data.ok === false) {
      return {
        ok: false,
        appliedLive: false,
        statusLabel: 'Failed',
        error: data.error || `Contribution failed (HTTP ${resp.status}).`,
      };
    }

    const role = settings.deviceProfile?.role;
    const appliedLive =
      data.appliedLive === true ||
      data.appliedToOnlineModel === true ||
      data.status === 'auto_approved' ||
      data.submission?.appliedToOnlineModel === true ||
      data.submission?.status === 'auto_approved' ||
      role === 'core_trusted' ||
      role === 'admin';

    return {
      ok: true,
      appliedLive,
      statusLabel: appliedLive ? 'Applied live' : 'Submitted for review',
      submissionId: data.submission?.id,
    };
  } catch (err) {
    return {
      ok: false,
      appliedLive: false,
      statusLabel: 'Offline',
      error: err instanceof Error ? err.message : 'Contribution request failed.',
    };
  } finally {
    clearTimeout(timer);
  }
}

async function handleFetchImageBytes(
  url: string,
): Promise<{ base64: string; mimeType: string; byteLength: number }> {
  if (!/^https?:\/\//i.test(url)) {
    throw new Error('Only http/https image URLs can be fetched.');
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10_000);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      credentials: 'omit',
      cache: 'force-cache',
      signal: controller.signal,
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} while fetching image.`);
    }
    const contentLength = Number(resp.headers.get('content-length') ?? '0');
    if (contentLength > MAX_IMAGE_FETCH_BYTES) {
      throw new Error('Image exceeds 15 MB inspection limit.');
    }
    const buffer = await resp.arrayBuffer();
    if (buffer.byteLength > MAX_IMAGE_FETCH_BYTES) {
      throw new Error('Image exceeds 15 MB inspection limit.');
    }
    const mimeType = resp.headers.get('content-type') ?? 'application/octet-stream';
    const base64 = uint8ToBase64(new Uint8Array(buffer));
    return { base64, mimeType, byteLength: buffer.byteLength };
  } finally {
    clearTimeout(timer);
  }
}

async function handleDeepCheck(
  req: Extract<RuntimeRequest, { type: 'DEEP_CHECK_IMAGE' }>,
): Promise<DeepCheckResult> {
  const settings = await getSettings();
  const rawServer = (settings.deepCheckServerUrl || DEFAULT_DEEP_CHECK_URL).trim();

  if (!/^https?:\/\//i.test(rawServer)) {
    return {
      ok: true,
      offlineFallback: true,
      error: 'Invalid or unconfigured Deep Check server URL.',
    };
  }

  const endpoint = resolveDeepCheckEndpoint(rawServer);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8_000);
  try {
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-ImaCheck-Client': 'webext-mv3/1.0.0',
      },
      credentials: 'omit',
      body: JSON.stringify({
        sha256: req.sha256Hex,
        imageBase64Jpeg: req.imageBase64Jpeg,
        width: req.width,
        height: req.height,
        mediaType: req.mediaType,
        localScore: req.localScore,
      }),
      signal: controller.signal,
    });

    if (!resp.ok) {
      return {
        ok: true,
        offlineFallback: true,
        error: `Deep Check server returned HTTP ${resp.status}.`,
      };
    }

    const data = (await resp.json()) as {
      aiProbability?: number;
      ai_probability?: number;
      provider?: string;
      explanation?: string;
    };

    const prob =
      typeof data.aiProbability === 'number'
        ? data.aiProbability
        : data.ai_probability;

    if (typeof prob !== 'number') {
      return {
        ok: true,
        offlineFallback: true,
        error: 'Malformed Deep Check response.',
      };
    }

    return {
      ok: true,
      offlineFallback: false,
      aiProbability: Math.min(1, Math.max(0, prob)),
      provider: data.provider ?? endpoint,
      explanation: data.explanation,
    };
  } catch (err) {
    return {
      ok: true,
      offlineFallback: true,
      error:
        err instanceof Error
          ? `Server unreachable (${err.message}); using local fallback.`
          : 'Deep Check offline; using local fallback.',
    };
  } finally {
    clearTimeout(timer);
  }
}

interface RawManifestPayload {
  latestVersion?: string;
  latest_version?: string;
  version?: string;
  updatesBehind?: number;
  updates_behind?: number;
  releasedAt?: string;
  released_at?: string;
  releaseNotes?: string;
  release_notes?: string;
  liteUrl?: string;
  liteFilename?: string;
  liteSizeMb?: number;
  liteSha256?: string;
  liteInputSize?: number;
  standardUrl?: string;
  standardFilename?: string;
  standardSizeMb?: number;
  standardSha256?: string;
  standardInputSize?: number;
  inputSize?: number;
  input_size?: number;
  models?: {
    lite?: {
      filename?: string;
      url?: string;
      download_url?: string;
      size_mb?: number;
      sizeMb?: number;
      sha256?: string;
      input_size?: number;
      inputSize?: number;
    };
    standard?: {
      filename?: string;
      url?: string;
      download_url?: string;
      size_mb?: number;
      sizeMb?: number;
      sha256?: string;
      input_size?: number;
      inputSize?: number;
    };
  };
}

function normalizeManifest(
  json: RawManifestPayload,
  manifestUrl: string,
  now: number,
): ModelManifestInfo | null {
  const latestVersion =
    json.latestVersion ?? json.latest_version ?? json.version ?? '';
  if (!latestVersion) return null;

  const liteNode = json.models?.lite;
  const stdNode = json.models?.standard;

  const liteUrl = resolveUrlMaybeRelative(
    json.liteUrl ?? liteNode?.url ?? liteNode?.download_url ?? '',
    manifestUrl,
  );
  const standardUrl = resolveUrlMaybeRelative(
    json.standardUrl ?? stdNode?.url ?? stdNode?.download_url ?? '',
    manifestUrl,
  );

  return {
    latestVersion,
    updatesBehind: json.updatesBehind ?? json.updates_behind ?? 1,
    releasedAt:
      json.releasedAt ?? json.released_at ?? new Date(now).toISOString(),
    liteUrl,
    liteFilename:
      json.liteFilename ??
      liteNode?.filename ??
      `imacheck-lite-v${latestVersion}.onnx`,
    liteSizeMb: json.liteSizeMb ?? liteNode?.sizeMb ?? liteNode?.size_mb ?? 12,
    liteSha256: json.liteSha256 ?? liteNode?.sha256 ?? '',
    liteInputSize:
      json.liteInputSize ??
      liteNode?.inputSize ??
      liteNode?.input_size ??
      json.inputSize ??
      json.input_size ??
      224,
    standardUrl,
    standardFilename:
      json.standardFilename ??
      stdNode?.filename ??
      `imacheck-standard-v${latestVersion}.onnx`,
    standardSizeMb:
      json.standardSizeMb ?? stdNode?.sizeMb ?? stdNode?.size_mb ?? 32,
    standardSha256: json.standardSha256 ?? stdNode?.sha256 ?? '',
    standardInputSize:
      json.standardInputSize ??
      stdNode?.inputSize ??
      stdNode?.input_size ??
      json.inputSize ??
      json.input_size ??
      224,
    releaseNotes:
      json.releaseNotes ??
      json.release_notes ??
      'Updated ONNX forensic checkpoint.',
  };
}

async function pollModelManifest(force = false): Promise<ModelManifestInfo | null> {
  const settings = await getSettings();
  const now = Date.now();
  if (
    !force &&
    settings.latestManifest &&
    now - settings.lastModelCheckAt < TWELVE_HOURS_MS
  ) {
    return settings.latestManifest;
  }

  const manifestUrl = resolveManifestEndpoint(
    settings.modelManifestUrl,
    settings.deepCheckServerUrl,
  );
  if (!/^https?:\/\//i.test(manifestUrl)) {
    return settings.latestManifest;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8_000);
  try {
    const resp = await fetch(manifestUrl, {
      method: 'GET',
      credentials: 'omit',
      cache: 'no-cache',
      signal: controller.signal,
    });
    if (!resp.ok) {
      await updateSettings({ lastModelCheckAt: now });
      return settings.latestManifest;
    }
    const json = (await resp.json()) as RawManifestPayload;
    const manifest = normalizeManifest(json, manifestUrl, now);
    if (!manifest) {
      await updateSettings({ lastModelCheckAt: now });
      return settings.latestManifest;
    }

    await updateSettings({
      lastModelCheckAt: now,
      latestManifest: manifest,
    });
    return manifest;
  } catch {
    await updateSettings({ lastModelCheckAt: now });
    return settings.latestManifest;
  } finally {
    clearTimeout(timer);
  }
}

async function handleDownloadModel(
  tier: ModelTier,
): Promise<{
  version: string;
  tier: ModelTier;
  filename: string;
  sizeBytes: number;
  sha256: string;
}> {
  const manifest = await pollModelManifest(true);
  if (!manifest) {
    throw new Error(
      'Model manifest server is unreachable. Built-in Canvas 2D forensic scorer remains active offline.',
    );
  }

  const url = tier === 'standard' ? manifest.standardUrl : manifest.liteUrl;
  const filename =
    tier === 'standard' ? manifest.standardFilename : manifest.liteFilename;
  const expectedSha =
    tier === 'standard' ? manifest.standardSha256 : manifest.liteSha256;

  if (!url || !/^https?:\/\//i.test(url)) {
    throw new Error(`No download URL published for ${tier} tier.`);
  }

  const resp = await fetch(url, { credentials: 'omit' });
  if (!resp.ok) {
    throw new Error(`Model download failed (HTTP ${resp.status}).`);
  }
  const bytes = await resp.arrayBuffer();
  const actualSha = await computeSha256Hex(bytes);
  if (expectedSha && expectedSha.toLowerCase() !== actualSha.toLowerCase()) {
    throw new Error(
      `SHA-256 verification failed for ${filename} (expected ${expectedSha.slice(0, 12)}…, got ${actualSha.slice(0, 12)}…).`,
    );
  }

  const inputSize =
    tier === 'standard' ? manifest.standardInputSize : manifest.liteInputSize;

  await saveOnnxModelToCache({
    tier,
    version: manifest.latestVersion,
    filename,
    sha256: actualSha,
    inputSize,
    downloadedAt: Date.now(),
    bytes,
  });

  await updateSettings({
    modelTier: tier,
    installedModelTier: tier,
    installedModelVersion: manifest.latestVersion,
    installedModelFilename: filename,
    installedModelSha256: actualSha,
    lastUpdatePromptAt: Date.now(),
    updateBannerDismissedForVersion: manifest.latestVersion,
  });

  return {
    version: manifest.latestVersion,
    tier,
    filename,
    sizeBytes: bytes.byteLength,
    sha256: actualSha,
  };
}

async function updateTabBadge(tabId: number, stats: TabScanStats): Promise<void> {
  const key = `tabStats_${tabId}`;
  await ext.storage.local.set({ [key]: stats });
  const flagged = stats.verifiedAi + stats.likelyAi;
  try {
    await ext.action.setBadgeText({
      tabId,
      text: flagged > 0 ? String(flagged) : '',
    });
    await ext.action.setBadgeBackgroundColor({
      tabId,
      color: flagged > 0 ? '#DC2626' : '#16A34A',
    });
  } catch {
    // Tab may have closed
  }
}

ext.runtime.onInstalled.addListener((details) => {
  void (async () => {
    if (details.reason === 'install') {
      const existing = await ext.storage.local.get('settings');
      if (!existing?.settings) {
        await ext.storage.local.set({ settings: DEFAULT_SETTINGS });
      }
    }
    await ext.alarms.create(MODEL_POLL_ALARM, {
      delayInMinutes: 1,
      periodInMinutes: 720,
    });
  })();
});

ext.runtime.onStartup.addListener(() => {
  void ext.alarms.create(MODEL_POLL_ALARM, {
    delayInMinutes: 1,
    periodInMinutes: 720,
  });
});

ext.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === MODEL_POLL_ALARM) {
    void pollModelManifest(false);
  }
});

ext.tabs.onRemoved.addListener((tabId) => {
  void ext.storage.local.remove([
    `tabStats_${tabId}`,
    `tabInspection_${tabId}`,
  ]);
});

ext.runtime.onMessage.addListener((message: RuntimeRequest, sender, sendResponse) => {
  (async () => {
    try {
      switch (message.type) {
        case 'PING': {
          sendResponse({ ok: true, data: { pong: true } } satisfies RuntimeResponse<{ pong: true }>);
          break;
        }
        case 'FETCH_IMAGE_BYTES': {
          const data = await handleFetchImageBytes(message.url);
          sendResponse({ ok: true, data } satisfies RuntimeResponse<typeof data>);
          break;
        }
        case 'DEEP_CHECK_IMAGE': {
          const data = await handleDeepCheck(message);
          sendResponse({ ok: true, data } satisfies RuntimeResponse<typeof data>);
          break;
        }
        case 'FETCH_DEVICE_PROFILE': {
          const data = await handleFetchDeviceProfile(message.token);
          sendResponse({ ok: true, data } satisfies RuntimeResponse<typeof data>);
          break;
        }
        case 'CONTRIBUTE_MEDIA': {
          const data = await handleContributeMedia(message);
          sendResponse({ ok: true, data } satisfies RuntimeResponse<typeof data>);
          break;
        }
        case 'SET_ACTIVE_INSPECTION': {
          if (sender.tab?.id !== undefined) {
            await ext.storage.local.set({
              [`tabInspection_${sender.tab.id}`]: message.inspection,
            });
          }
          sendResponse({ ok: true, data: null } satisfies RuntimeResponse<null>);
          break;
        }
        case 'GET_ACTIVE_INSPECTION': {
          const key = `tabInspection_${message.tabId}`;
          const res = await ext.storage.local.get(key);
          sendResponse({
            ok: true,
            data: (res?.[key] as ActiveTabInspection | undefined) ?? null,
          } satisfies RuntimeResponse<ActiveTabInspection | null>);
          break;
        }
        case 'CHECK_MODEL_MANIFEST': {
          const data = await pollModelManifest(Boolean(message.force));
          sendResponse({ ok: true, data } satisfies RuntimeResponse<typeof data>);
          break;
        }
        case 'DOWNLOAD_MODEL': {
          const data = await handleDownloadModel(message.tier);
          sendResponse({ ok: true, data } satisfies RuntimeResponse<typeof data>);
          break;
        }
        case 'DISMISS_UPDATE_BANNER': {
          await updateSettings({
            lastUpdatePromptAt: Date.now(),
            updateBannerDismissedForVersion: message.version,
          });
          sendResponse({ ok: true, data: null } satisfies RuntimeResponse<null>);
          break;
        }
        case 'REPORT_TAB_STATS': {
          if (sender.tab?.id !== undefined) {
            await updateTabBadge(sender.tab.id, message.stats);
          }
          sendResponse({ ok: true, data: null } satisfies RuntimeResponse<null>);
          break;
        }
        case 'GET_TAB_STATS': {
          const key = `tabStats_${message.tabId}`;
          const res = await ext.storage.local.get(key);
          sendResponse({
            ok: true,
            data: (res?.[key] as TabScanStats | undefined) ?? null,
          } satisfies RuntimeResponse<TabScanStats | null>);
          break;
        }
        case 'OPEN_OPTIONS': {
          await ext.runtime.openOptionsPage();
          sendResponse({ ok: true, data: null } satisfies RuntimeResponse<null>);
          break;
        }
        default:
          sendResponse({
            ok: false,
            error: 'Unknown message type.',
          } satisfies RuntimeResponse<never>);
      }
    } catch (err) {
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      } satisfies RuntimeResponse<never>);
    }
  })();

  return true;
});
