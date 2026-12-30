import type { DeepCheckMode, LocalModelState, ModelTier } from '@imacheck/core';

export type ThemePreference = 'light' | 'dark' | 'system';

export interface AppSettings {
  deepCheckMode: DeepCheckMode;
  localOnlyLocked: boolean;
  modelTier: ModelTier;
  wifiOnly: boolean;
  customServerUrl: string;
  customApiKey: string;
  installedModelVersion: string | null;
  installedModelSequence: number;
  installedModelSha256: string | null;
  installedModelSizeBytes: number;
  hasCachedOnnxWeights: boolean;
  lastModelPromptAtMs: number | null;
  dismissedModelVersion: string | null;
  dailyDeepCheckLimit: number;
  dailyDeepCheckUsed: number;
  quotaDate: string;
}

const SETTINGS_KEY = 'imacheck-web-settings-v2';
export const COLOR_SCHEME_KEY = 'imacheck-color-scheme';

function todayUtc(): string {
  return new Date().toISOString().slice(0, 10);
}

export const DEFAULT_APP_SETTINGS: AppSettings = {
  deepCheckMode: 'local_first',
  localOnlyLocked: false,
  modelTier: 'lite',
  wifiOnly: true,
  customServerUrl: '',
  customApiKey: '',
  installedModelVersion: null,
  installedModelSequence: 0,
  installedModelSha256: null,
  installedModelSizeBytes: 0,
  hasCachedOnnxWeights: false,
  lastModelPromptAtMs: null,
  dismissedModelVersion: null,
  dailyDeepCheckLimit: 25,
  dailyDeepCheckUsed: 0,
  quotaDate: todayUtc(),
};

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_APP_SETTINGS, quotaDate: todayUtc() };
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    const today = todayUtc();
    const isNewDay = parsed.quotaDate !== today;
    return {
      ...DEFAULT_APP_SETTINGS,
      ...parsed,
      quotaDate: today,
      dailyDeepCheckUsed: isNewDay ? 0 : Math.max(0, parsed.dailyDeepCheckUsed ?? 0),
    };
  } catch {
    return { ...DEFAULT_APP_SETTINGS, quotaDate: todayUtc() };
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore restricted storage gracefully.
  }
}

export function toLocalModelState(settings: AppSettings, isOnWifi: boolean): LocalModelState {
  return {
    installedVersion: settings.installedModelVersion,
    installedSequence: settings.installedModelSequence,
    tier: settings.modelTier,
    lastPromptedAtMs: settings.lastModelPromptAtMs,
    dismissedVersion: settings.dismissedModelVersion,
    wifiOnly: settings.wifiOnly,
    isOnWifi,
  };
}

export function getApiBaseUrl(settings: Pick<AppSettings, 'customServerUrl'>): string {
  const custom = settings.customServerUrl.trim().replace(/\/+$/, '');
  if (!custom) return '';
  if (/^https?:\/\//i.test(custom)) return custom;
  return '';
}

export function getSystemColorScheme(): 'dark' | 'light' {
  if (typeof window === 'undefined') return 'light';
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

/**
 * Light Mode (Archival Paper #F6F5F0) is the authoritative default per UI_DESIGN_SPEC.md.
 */
export function readStoredThemePreference(): ThemePreference {
  try {
    const v = localStorage.getItem(COLOR_SCHEME_KEY);
    if (v === 'light' || v === 'dark' || v === 'system') return v;
  } catch {
    // ignore
  }
  return 'light';
}

export function getResolvedColorScheme(pref: ThemePreference): 'dark' | 'light' {
  if (pref === 'dark' || pref === 'light') return pref;
  return getSystemColorScheme();
}

export function applyThemePreference(pref: ThemePreference): void {
  const resolved = getResolvedColorScheme(pref);
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = resolved;
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (meta) meta.content = resolved;
  }
  try {
    localStorage.setItem(COLOR_SCHEME_KEY, pref);
  } catch {
    // ignore
  }
}

export function toggleHeaderColorScheme(currentPref: ThemePreference): ThemePreference {
  const resolved = getResolvedColorScheme(currentPref);
  const nextPref: ThemePreference = resolved === 'light' ? 'dark' : 'light';
  applyThemePreference(nextPref);
  return nextPref;
}

export function detectIsOnWifi(): boolean {
  if (typeof navigator === 'undefined') return true;
  const nav = navigator as Navigator & {
    connection?: { type?: string; saveData?: boolean; effectiveType?: string };
  };
  const conn = nav.connection;
  if (!conn) return true;
  if (conn.saveData) return false;
  if (conn.type === 'cellular') return false;
  if (conn.type === 'wifi' || conn.type === 'ethernet') return true;
  return true;
}
