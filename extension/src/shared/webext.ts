import {
  DEFAULT_CONTRIBUTE_URL,
  DEFAULT_DEEP_CHECK_URL,
  DEFAULT_MODEL_MANIFEST_URL,
  DEFAULT_SETTINGS,
  type ImaCheckSettings,
  type RuntimeRequest,
  type RuntimeResponse,
} from './types';

interface WebExtGlobal {
  browser?: typeof chrome;
  chrome?: typeof chrome;
}

/**
 * Returns the active WebExtension namespace (`browser` on Firefox when available,
 * falling back to `chrome` on Chromium and Firefox MV3).
 */
export function getExtApi(): typeof chrome {
  const g = globalThis as unknown as WebExtGlobal;
  if (g.chrome && g.chrome.runtime) {
    return g.chrome;
  }
  if (g.browser && g.browser.runtime) {
    return g.browser;
  }
  throw new Error('WebExtension runtime API is unavailable in this context.');
}

function migrateLegacyDefaults(raw: Partial<ImaCheckSettings>): Partial<ImaCheckSettings> {
  const out = { ...raw };
  if (
    out.deepCheckServerUrl &&
    out.deepCheckServerUrl.includes('api.imacheck.org')
  ) {
    out.deepCheckServerUrl = DEFAULT_DEEP_CHECK_URL;
  }
  if (
    out.modelManifestUrl &&
    out.modelManifestUrl.includes('models.imacheck.org')
  ) {
    out.modelManifestUrl = DEFAULT_MODEL_MANIFEST_URL;
  }
  if (
    out.contributeUrl &&
    out.contributeUrl.includes('imacheck.org/contribute')
  ) {
    out.contributeUrl = DEFAULT_CONTRIBUTE_URL;
  }
  return out;
}

export async function getSettings(): Promise<ImaCheckSettings> {
  const ext = getExtApi();
  const stored = await ext.storage.local.get('settings');
  const raw = migrateLegacyDefaults(
    (stored?.settings ?? {}) as Partial<ImaCheckSettings>,
  );
  return {
    ...DEFAULT_SETTINGS,
    ...raw,
    siteOverrides: {
      ...DEFAULT_SETTINGS.siteOverrides,
      ...(raw.siteOverrides ?? {}),
    },
  };
}

export async function updateSettings(
  patch: Partial<ImaCheckSettings>,
): Promise<ImaCheckSettings> {
  const ext = getExtApi();
  const current = await getSettings();
  const next: ImaCheckSettings = {
    ...current,
    ...patch,
    siteOverrides: patch.siteOverrides
      ? { ...patch.siteOverrides }
      : { ...current.siteOverrides },
  };
  await ext.storage.local.set({ settings: next });
  return next;
}

export function isSiteEnabled(
  settings: ImaCheckSettings,
  hostname: string,
): boolean {
  if (!settings.masterEnabled) return false;
  if (!hostname) return true;
  const normalized = hostname.toLowerCase();
  if (normalized in settings.siteOverrides) {
    return settings.siteOverrides[normalized];
  }
  return true;
}

export async function sendRuntimeMessage<T = unknown>(
  message: RuntimeRequest,
): Promise<RuntimeResponse<T>> {
  const ext = getExtApi();
  try {
    const response = (await ext.runtime.sendMessage(message)) as
      | RuntimeResponse<T>
      | undefined;
    if (!response) {
      return { ok: false, error: 'Empty response from background script.' };
    }
    return response;
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export function shouldShowSmartUpdateBanner(
  settings: ImaCheckSettings,
  nowMs = Date.now(),
): boolean {
  const manifest = settings.latestManifest;
  if (!manifest) return false;

  const currentVersion = settings.installedModelVersion ?? '0.0.0';
  if (manifest.latestVersion === currentVersion) return false;
  if (settings.updateBannerDismissedForVersion === manifest.latestVersion) {
    return false;
  }

  const updatesBehindMet = manifest.updatesBehind >= 5;
  const timeThresholdMet =
    settings.lastUpdatePromptAt === 0 ||
    nowMs - settings.lastUpdatePromptAt >= 12 * 60 * 60 * 1000;

  return updatesBehindMet || timeThresholdMet;
}
