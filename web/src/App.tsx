import React from 'react';
import {
  Download,
  LogOut,
  Moon,
  PlusCircle,
  Scan,
  Shield,
  SlidersHorizontal,
  Sun,
  X,
} from 'lucide-react';
import { AppProvider, pathFromRoute, useApp, type AppRoute } from './context/AppContext';
import { AuthFallbackNotice } from './components/AuthFallbackNotice';
import { ModelUpdateBanner } from './components/ModelUpdateBanner';
import { ScanView } from './views/ScanView';
import { AppsView } from './views/AppsView';
import { ContributorView } from './views/ContributorView';
import { AdminView } from './views/AdminView';
import { SettingsView } from './views/SettingsView';
import { LegalView } from './views/LegalView';
import { getResolvedColorScheme } from './lib/settings';

const BrandMark: React.FC = () => (
  <svg
    className="brand-mark"
    viewBox="0 0 24 24"
    fill="none"
    aria-hidden="true"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
  >
    <path d="M4 9V6a2 2 0 0 1 2-2h3M15 4h3a2 2 0 0 1 2 2v3M20 15v3a2 2 0 0 1-2 2h-3M9 20H6a2 2 0 0 1-2-2v-3" />
    <circle cx="12" cy="12" r="3.5" />
  </svg>
);

const AppShell: React.FC = () => {
  const {
    route,
    navigate,
    user,
    profile,
    themePref,
    toggleTheme,
    triggerGoogleSignIn,
    signOut,
    toasts,
    dismissToast,
  } = useApp();

  const resolvedTheme = getResolvedColorScheme(themePref);
  const isAdmin = profile?.role === 'admin';

  const handleLinkClick = (
    e: React.MouseEvent<HTMLAnchorElement>,
    target: AppRoute,
    hash = '',
  ) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    navigate(target, hash);
  };

  const userInitial = (profile?.displayName || user?.displayName || user?.email || 'U')
    .trim()
    .charAt(0)
    .toUpperCase();

  const mobileTabs: Array<{ id: AppRoute; label: string; icon: React.ReactNode }> = [
    { id: 'inspector', label: 'Check', icon: <Scan size={18} strokeWidth={1.75} /> },
    { id: 'apps', label: 'Apps', icon: <Download size={18} strokeWidth={1.75} /> },
    { id: 'contribute', label: 'Contribute', icon: <PlusCircle size={18} strokeWidth={1.75} /> },
    ...(isAdmin
      ? [{ id: 'admin' as const, label: 'Admin', icon: <Shield size={18} strokeWidth={1.75} /> }]
      : []),
    { id: 'settings', label: 'Settings', icon: <SlidersHorizontal size={18} strokeWidth={1.75} /> },
  ];

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="top-header-inner">
          <a
            href="/"
            className="brand-link"
            onClick={(e) => handleLinkClick(e, 'inspector')}
          >
            <BrandMark />
            <span>ImaCheck</span>
          </a>

          <div className="header-right">
            <nav className="header-nav" aria-label="Main">
              <a
                href="/apps"
                className="header-nav-link"
                aria-current={route === 'apps' ? 'page' : undefined}
                onClick={(e) => handleLinkClick(e, 'apps')}
              >
                Apps
              </a>
              <a
                href="/contribute"
                className="header-nav-link"
                aria-current={route === 'contribute' ? 'page' : undefined}
                onClick={(e) => handleLinkClick(e, 'contribute')}
              >
                Contribute
              </a>
              {isAdmin && (
                <a
                  href="/admin"
                  className="header-nav-link"
                  aria-current={route === 'admin' ? 'page' : undefined}
                  onClick={(e) => handleLinkClick(e, 'admin')}
                >
                  Admin
                </a>
              )}
              <a
                href="/settings"
                className="header-nav-link"
                aria-current={route === 'settings' ? 'page' : undefined}
                onClick={(e) => handleLinkClick(e, 'settings')}
              >
                Settings
              </a>
            </nav>

            <button
              type="button"
              className="icon-btn"
              onClick={toggleTheme}
              aria-label={resolvedTheme === 'light' ? 'Dark mode' : 'Light mode'}
              title={resolvedTheme === 'light' ? 'Dark mode' : 'Light mode'}
            >
              {resolvedTheme === 'light' ? (
                <Moon size={17} strokeWidth={1.75} />
              ) : (
                <Sun size={17} strokeWidth={1.75} />
              )}
            </button>

            {user ? (
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                <span className="avatar-chip" title={user.email ?? undefined}>
                  {userInitial}
                </span>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => void signOut()}
                  aria-label="Sign out"
                  title="Sign out"
                >
                  <LogOut size={16} strokeWidth={1.75} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void triggerGoogleSignIn()}
              >
                Sign in
              </button>
            )}
          </div>
        </div>
      </header>

      <ModelUpdateBanner />

      <main className="main-content">
        <AuthFallbackNotice />

        {route === 'inspector' && <ScanView />}
        {route === 'apps' && <AppsView />}
        {route === 'contribute' && <ContributorView />}
        {route === 'admin' && <AdminView />}
        {route === 'settings' && <SettingsView />}
        {route === 'legal' && <LegalView />}
      </main>

      <footer className="site-footer">
        <div className="site-footer-links">
          <a
            href="/legal#privacy"
            onClick={(e) => handleLinkClick(e, 'legal', 'privacy')}
          >
            Privacy
          </a>
          <a
            href="/legal#mentions"
            onClick={(e) => handleLinkClick(e, 'legal', 'mentions')}
          >
            Legal
          </a>
        </div>
      </footer>

      <nav className="mobile-nav" aria-label="Mobile">
        <div
          className="mobile-nav-grid"
          style={{ gridTemplateColumns: `repeat(${mobileTabs.length}, minmax(0, 1fr))` }}
        >
          {mobileTabs.map((item) => (
            <a
              key={item.id}
              href={pathFromRoute(item.id)}
              className="mobile-nav-link"
              aria-current={route === item.id ? 'page' : undefined}
              onClick={(e) => handleLinkClick(e, item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </a>
          ))}
        </div>
      </nav>

      <div className="toast-stack" aria-live="polite" aria-atomic="true">
        {toasts.map((t) => (
          <div key={t.id} className="toast">
            <div>
              <strong style={{ display: 'block', fontSize: '13.5px' }}>{t.title}</strong>
              {t.detail && (
                <span style={{ fontSize: '12.5px', color: 'var(--text-secondary)' }}>
                  {t.detail}
                </span>
              )}
            </div>
            <button
              type="button"
              className="icon-btn"
              style={{ width: 28, height: 28 }}
              onClick={() => dismissToast(t.id)}
              aria-label="Dismiss"
            >
              <X size={14} strokeWidth={1.75} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
};

export const App: React.FC = () => (
  <AppProvider>
    <AppShell />
  </AppProvider>
);

export default App;
