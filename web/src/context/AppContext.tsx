import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import { doc, onSnapshot, type Unsubscribe } from 'firebase/firestore';
import type { MediaType, UserRole } from '@imacheck/core';
import { fetchCurrentUserMe } from '../lib/api';
import {
  auth,
  db,
  getStandaloneUrl,
  handleFirestoreError,
  isEmbeddedWebview,
  OperationType,
  signInWithGooglePopup,
  signOutCurrentUser,
  verifyAuthenticatedConnectivity,
} from '../lib/firebase';
import { hydrateCachedOnnxSession } from '../lib/onnxRuntime';
import {
  applyThemePreference,
  COLOR_SCHEME_KEY,
  detectIsOnWifi,
  loadSettings,
  readStoredThemePreference,
  saveSettings,
  toggleHeaderColorScheme,
  type AppSettings,
  type ThemePreference,
} from '../lib/settings';

export type AppRoute = 'inspector' | 'apps' | 'contribute' | 'admin' | 'settings' | 'legal';

export function routeFromPathname(pathname: string): AppRoute {
  const clean = pathname.replace(/\/+$/, '') || '/';
  if (clean === '/apps' || clean === '/downloads') return 'apps';
  if (clean === '/contribute') return 'contribute';
  if (clean === '/admin') return 'admin';
  if (clean === '/settings') return 'settings';
  if (clean === '/legal' || clean === '/privacy') return 'legal';
  return 'inspector';
}

export function pathFromRoute(route: AppRoute, hash = ''): string {
  const base =
    route === 'apps'
      ? '/apps'
      : route === 'contribute'
        ? '/contribute'
        : route === 'admin'
          ? '/admin'
          : route === 'settings'
            ? '/settings'
            : route === 'legal'
              ? '/legal'
              : '/';
  return hash ? `${base}${hash.startsWith('#') ? hash : `#${hash}`}` : base;
}

export interface UserProfileDoc {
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
}

export interface PendingContributionDraft {
  fileName: string;
  mimeType: string;
  rawBytes: Uint8Array;
  suggestedMediaType: MediaType;
  sourceMode: 'upload' | 'camera';
  suggestedLabel?: 'ai' | 'real';
  generatorHint?: string;
}

export interface ToastMessage {
  id: string;
  tone: 'info' | 'success' | 'warning' | 'danger';
  title: string;
  detail?: string;
}

interface AppContextValue {
  route: AppRoute;
  urlHash: string;
  navigate: (to: AppRoute | string, hash?: string) => void;
  user: User | null;
  authReady: boolean;
  profile: UserProfileDoc | null;
  settings: AppSettings;
  updateSettings: (patch: Partial<AppSettings>) => void;
  themePref: ThemePreference;
  setThemePref: (pref: ThemePreference) => void;
  toggleTheme: () => void;
  isOnline: boolean;
  isOnWifi: boolean;
  authFallback: { visible: boolean; url: string; message: string };
  clearAuthFallback: () => void;
  triggerGoogleSignIn: () => Promise<User | null>;
  signOut: () => Promise<void>;
  pendingContribution: PendingContributionDraft | null;
  setPendingContribution: (draft: PendingContributionDraft | null) => void;
  openContributeWithDraft: (draft: PendingContributionDraft) => void;
  toasts: ToastMessage[];
  pushToast: (toast: Omit<ToastMessage, 'id'>) => void;
  dismissToast: (id: string) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [route, setRoute] = useState<AppRoute>(() =>
    typeof window === 'undefined' ? 'inspector' : routeFromPathname(window.location.pathname),
  );
  const [urlHash, setUrlHash] = useState<string>(() =>
    typeof window === 'undefined' ? '' : window.location.hash.replace(/^#/, ''),
  );
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [profile, setProfile] = useState<UserProfileDoc | null>(null);
  const [settings, setSettings] = useState<AppSettings>(() => loadSettings());
  const [themePref, setThemePrefState] = useState<ThemePreference>(() =>
    readStoredThemePreference(),
  );
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator === 'undefined' ? true : navigator.onLine,
  );
  const [isOnWifi, setIsOnWifi] = useState<boolean>(() => detectIsOnWifi());
  const [authFallback, setAuthFallback] = useState({
    visible: false,
    url: getStandaloneUrl(),
    message: '',
  });
  const [pendingContribution, setPendingContribution] =
    useState<PendingContributionDraft | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const pushToast = useCallback((toast: Omit<ToastMessage, 'id'>) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-2), { ...toast, id }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4800);
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const updateSettings = useCallback((patch: Partial<AppSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      saveSettings(next);
      return next;
    });
  }, []);

  const navigate = useCallback((to: AppRoute | string, hash = '') => {
    let targetPath: string;
    let targetRoute: AppRoute;
    let targetHash = hash.replace(/^#/, '');

    if (to.startsWith('/')) {
      const [p, h = ''] = to.split('#');
      targetRoute = routeFromPathname(p || '/');
      targetHash = targetHash || h;
      targetPath = pathFromRoute(targetRoute, targetHash);
    } else {
      targetRoute = to as AppRoute;
      targetPath = pathFromRoute(targetRoute, targetHash);
    }

    if (typeof window !== 'undefined') {
      const currentFull = `${window.location.pathname}${window.location.hash}`;
      if (currentFull !== targetPath) {
        window.history.pushState({ route: targetRoute, hash: targetHash }, '', targetPath);
      }
      window.scrollTo({ top: 0, behavior: 'auto' });
    }
    setRoute(targetRoute);
    setUrlHash(targetHash);
  }, []);

  useEffect(() => {
    const syncFromLocation = () => {
      setRoute(routeFromPathname(window.location.pathname));
      setUrlHash(window.location.hash.replace(/^#/, ''));
    };
    window.addEventListener('popstate', syncFromLocation);
    window.addEventListener('hashchange', syncFromLocation);
    return () => {
      window.removeEventListener('popstate', syncFromLocation);
      window.removeEventListener('hashchange', syncFromLocation);
    };
  }, []);

  // Ensure theme attribute stays synced on mount & system change
  useEffect(() => {
    applyThemePreference(themePref);
    if (themePref !== 'system') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applyThemePreference('system');
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [themePref]);

  const setThemePref = useCallback((pref: ThemePreference) => {
    applyThemePreference(pref);
    setThemePrefState(pref);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemePrefState((prev) => toggleHeaderColorScheme(prev));
  }, []);

  // Cross-tab theme sync
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === COLOR_SCHEME_KEY) {
        const next = readStoredThemePreference();
        applyThemePreference(next);
        setThemePrefState(next);
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  // Online / Wi-Fi listeners
  useEffect(() => {
    const handleOnline = () => {
      setIsOnline(true);
      setIsOnWifi(detectIsOnWifi());
    };
    const handleOffline = () => setIsOnline(false);
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  // Hydrate cached ONNX weights if already downloaded previously
  useEffect(() => {
    void hydrateCachedOnnxSession(settings.modelTier).then((res) => {
      if (res.ready && res.version) {
        updateSettings({
          hasCachedOnnxWeights: true,
          installedModelTier: res.tier === 'standard' ? 'standard' : 'lite',
          installedModelVersion: res.version,
          ...(res.sha256 ? { installedModelSha256: res.sha256 } : {}),
          ...(res.sizeBytes > 0 ? { installedModelSizeBytes: res.sizeBytes } : {}),
        });
      }
    });
    // Run once on initial boot
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const settingsRef = useRef(settings);
  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  // Scoped Firebase Auth & UserProfile listener (bootstrap server-owned profile via GET /api/me)
  useEffect(() => {
    let unsubProfile: Unsubscribe | null = null;
    const unsubAuth = onAuthStateChanged(auth, (nextUser) => {
      unsubProfile?.();
      unsubProfile = null;
      setUser(nextUser);
      setAuthReady(true);

      if (!nextUser) {
        setProfile(null);
        return;
      }

      void verifyAuthenticatedConnectivity(nextUser.uid);

      void fetchCurrentUserMe(settingsRef.current).then((res) => {
        if (res.ok && res.profile) {
          setProfile(res.profile);
        }
      });

      const profileRef = doc(db, 'userProfiles', nextUser.uid);
      unsubProfile = onSnapshot(
        profileRef,
        (snap) => {
          if (snap.exists()) {
            setProfile(snap.data() as UserProfileDoc);
          }
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.GET, `userProfiles/${nextUser.uid}`);
          } catch {
            // Structured error logged via handleFirestoreError
          }
        },
      );
    });

    return () => {
      unsubProfile?.();
      unsubAuth();
    };
  }, []);

  const triggerGoogleSignIn = useCallback(async (): Promise<User | null> => {
    const outcome = await signInWithGooglePopup();
    if (outcome.user) {
      setAuthFallback({ visible: false, url: outcome.standaloneUrl, message: '' });
      pushToast({
        tone: 'success',
        title: 'Signed in',
        detail: outcome.user.email ?? outcome.user.displayName ?? undefined,
      });
      return outcome.user;
    }
    if (outcome.needsBrowserFallback || isEmbeddedWebview()) {
      setAuthFallback({
        visible: true,
        url: outcome.standaloneUrl,
        message:
          outcome.errorMessage ||
          'Open ImaCheck in a full browser tab to complete Google Sign-In.',
      });
    } else if (outcome.errorMessage) {
      pushToast({
        tone: 'warning',
        title: 'Sign-in not completed',
        detail: outcome.errorMessage,
      });
    }
    return null;
  }, [pushToast]);

  const signOut = useCallback(async () => {
    await signOutCurrentUser();
    setProfile(null);
    pushToast({ tone: 'info', title: 'Signed out' });
  }, [pushToast]);

  const openContributeWithDraft = useCallback(
    (draft: PendingContributionDraft) => {
      setPendingContribution(draft);
      navigate('contribute');
    },
    [navigate],
  );

  return (
    <AppContext.Provider
      value={{
        route,
        urlHash,
        navigate,
        user,
        authReady,
        profile,
        settings,
        updateSettings,
        themePref,
        setThemePref,
        toggleTheme,
        isOnline,
        isOnWifi,
        authFallback,
        clearAuthFallback: () => setAuthFallback((prev) => ({ ...prev, visible: false })),
        triggerGoogleSignIn,
        signOut,
        pendingContribution,
        setPendingContribution,
        openContributeWithDraft,
        toasts,
        pushToast,
        dismissToast,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}
