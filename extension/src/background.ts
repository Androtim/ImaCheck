import { saveOnnxModelToCache } from './shared/onnxHook';
import {
  DEFAULT_DEEP_CHECK_URL,
  DEFAULT_MODEL_MANIFEST_URL,
  DEFAULT_SETTINGS,
  TWELVE_HOURS_MS,
  type DeepCheckResult,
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

async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  const bytes = new Uint8Array(digest);
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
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
  const serverUrl = (settings.deepCheckServerUrl || DEFAULT_DEEP_CHECK_URL).trim();

  if (!/^https?:\/\//i.test(serverUrl)) {
    return {
      ok: true,
      offlineFallback: true,
      error: 'Invalid or unconfigured Deep Check server URL.',
    };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8_000);
  try {
    const resp = await fetch(serverUrl, {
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
      provider?: string;
      explanation?: string;
    };

    if (typeof data.aiProbability !== 'number') {
      return {
        ok: true,
        offlineFallback: true,
        error: 'Malformed Deep Check response.',
      };
    }

    return {
      ok: true,
      offlineFallback: false,
      aiProbability: Math.min(1, Math.max(0, data.aiProbability)),
      provider: data.provider ?? serverUrl,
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

  const manifestUrl = (
    settings.modelManifestUrl || DEFAULT_MODEL_MANIFEST_URL
  ).trim();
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
    const json = (await resp.json()) as Partial<ModelManifestInfo>;
    if (!json.latestVersion) {
      await updateSettings({ lastModelCheckAt: now });
      return settings.latestManifest;
    }

    const manifest: ModelManifestInfo = {
      latestVersion: json.latestVersion,
      updatesBehind:
        typeof json.updatesBehind === 'number' ? json.updatesBehind : 1,
      releasedAt: json.releasedAt ?? new Date(now).toISOString(),
      liteUrl: json.liteUrl ?? '',
      liteSizeMb: json.liteSizeMb ?? 12,
      liteSha256: json.liteSha256 ?? '',
      standardUrl: json.standardUrl ?? '',
      standardSizeMb: json.standardSizeMb ?? 32,
      standardSha256: json.standardSha256 ?? '',
      releaseNotes: json.releaseNotes ?? 'Latest forensic ONNX checkpoint.',
    };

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
): Promise<{ version: string; tier: ModelTier; sizeBytes: number; sha256: string }> {
  const manifest = await pollModelManifest(true);
  if (!manifest) {
    throw new Error(
      'Model manifest server is unreachable. Built-in Canvas 2D forensic scorer remains active offline.',
    );
  }

  const url = tier === 'standard' ? manifest.standardUrl : manifest.liteUrl;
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
  const actualSha = await sha256Hex(bytes);
  if (expectedSha && expectedSha.toLowerCase() !== actualSha.toLowerCase()) {
    throw new Error('Model SHA-256 verification failed.');
  }

  await saveOnnxModelToCache({
    tier,
    version: manifest.latestVersion,
    sha256: actualSha,
    downloadedAt: Date.now(),
    bytes,
  });

  await updateSettings({
    modelTier: tier,
    installedModelTier: tier,
    installedModelVersion: manifest.latestVersion,
    lastUpdatePromptAt: Date.now(),
    updateBannerDismissedForVersion: manifest.latestVersion,
  });

  return {
    version: manifest.latestVersion,
    tier,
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
      color: flagged > 0 ? '#dc2626' : '#0f766e',
    });
  } catch {
    // Tab may have closed
  }
}

// Synchronous top-level event listener registration (MV3 requirement)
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
      periodInMinutes: 720, // Every 12 hours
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
  void ext.storage.local.remove(`tabStats_${tabId}`);
});

ext.runtime.onMessage.addListener((message: RuntimeRequest, sender, sendResponse) => {
  (async () => {
    try {
      switch (message.type) {
        case 'PING': {
          const okResp: RuntimeResponse<{ pong: true }> = {
            ok: true,
            data: { pong: true },
          };
          sendResponse(okResp);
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

  return true; // Keep message channel open for async response
});
