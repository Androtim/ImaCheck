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
import {
  applyThemePreference,
  COLOR_SCHEME_KEY,
  detectIsOnWifi,
  loadSettings,
  readStoredThemePreference,
  saveSettings,
  toggleTwoStateColorScheme,
  type AppSettings,
  type ThemePreference,
} from '../lib/settings';

export type ActiveView = 'scan' | 'contribute' | 'admin' | 'settings';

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
  activeView: ActiveView;
  setActiveView: (view: ActiveView) => void;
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
  const [activeView, setActiveView] = useState<ActiveView>('scan');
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
    setToasts((prev) => [...prev.slice(-3), { ...toast, id }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 5200);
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

  const setThemePref = useCallback((pref: ThemePreference) => {
    applyThemePreference(pref);
    setThemePrefState(pref);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemePrefState((prev) => toggleTwoStateColorScheme(prev));
  }, []);

  // Cross-tab theme sync per Modern Web Guidance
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

      // Connectivity check strictly inside onAuthStateChanged on authenticated path
      void verifyAuthenticatedConnectivity(nextUser.uid);

      // Bootstrap/sync server-owned profile via authenticated GET /api/me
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
        title: 'Signed in with Google',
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
    if (activeView === 'admin') setActiveView('scan');
    pushToast({ tone: 'info', title: 'Signed out' });
  }, [activeView, pushToast]);

  const openContributeWithDraft = useCallback((draft: PendingContributionDraft) => {
    setPendingContribution(draft);
    setActiveView('contribute');
  }, []);

  return (
    <AppContext.Provider
      value={{
        activeView,
        setActiveView,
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
