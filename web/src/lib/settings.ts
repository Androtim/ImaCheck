import type { DeepCheckMode, LocalModelState, ModelTier } from '@imacheck/core';

export type ThemePreference = 'system' | 'dark' | 'light';

export interface AppSettings {
  deepCheckMode: DeepCheckMode;
  modelTier: ModelTier;
  wifiOnly: boolean;
  customServerUrl: string;
  customApiKey: string;
  installedModelVersion: string | null;
  installedModelSequence: number;
  lastModelPromptAtMs: number | null;
  dismissedModelVersion: string | null;
  dailyDeepCheckLimit: number;
  dailyDeepCheckUsed: number;
  quotaDate: string;
}

const SETTINGS_KEY = 'imacheck-web-settings-v1';
export const COLOR_SCHEME_KEY = 'imacheck-color-scheme';

function todayUtc(): string {
  return new Date().toISOString().slice(0, 10);
}

export const DEFAULT_APP_SETTINGS: AppSettings = {
  deepCheckMode: 'local_first',
  modelTier: 'lite',
  wifiOnly: true,
  customServerUrl: '',
  customApiKey: '',
  installedModelVersion: '1.0.0-local',
  installedModelSequence: 1,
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
    // Ignore restricted storage mode gracefully.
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
  if (typeof window === 'undefined') return 'dark';
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function readStoredThemePreference(): ThemePreference {
  try {
    const v = localStorage.getItem(COLOR_SCHEME_KEY);
    if (v === 'dark' || v === 'light') return v;
  } catch {
    // ignore
  }
  return 'system';
}

export function applyThemePreference(pref: ThemePreference): void {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (pref === 'system') {
    if (meta) meta.content = 'light dark';
    try {
      localStorage.removeItem(COLOR_SCHEME_KEY);
    } catch {
      // ignore
    }
  } else {
    if (meta) meta.content = pref;
    try {
      localStorage.setItem(COLOR_SCHEME_KEY, pref);
    } catch {
      // ignore
    }
  }
}

export function getResolvedColorScheme(pref: ThemePreference): 'dark' | 'light' {
  if (pref === 'dark' || pref === 'light') return pref;
  return getSystemColorScheme();
}

export function toggleTwoStateColorScheme(currentPref: ThemePreference): ThemePreference {
  const rendered = getResolvedColorScheme(currentPref);
  const target: 'dark' | 'light' = rendered === 'dark' ? 'light' : 'dark';
  const sys = getSystemColorScheme();
  // Per Modern Web Guidance: if target matches system preference, remove stored override.
  const nextPref: ThemePreference = target === sys ? 'system' : target;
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
