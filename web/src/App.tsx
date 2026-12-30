import React from 'react';
import {
  FileCheck,
  LogOut,
  Moon,
  Scale,
  Scan,
  Shield,
  Sliders,
  Sun,
  X,
} from 'lucide-react';
import { AppProvider, pathFromRoute, useApp, type AppRoute } from './context/AppContext';
import { AuthFallbackNotice } from './components/AuthFallbackNotice';
import { ModelUpdateBanner } from './components/ModelUpdateBanner';
import { ScanView } from './views/ScanView';
import { ContributorView } from './views/ContributorView';
import { AdminView } from './views/AdminView';
import { SettingsView } from './views/SettingsView';
import { LegalView } from './views/LegalView';
import { getResolvedColorScheme } from './lib/settings';

const ApertureMark: React.FC<{ className?: string }> = ({ className }) => (
  <svg
    className={className}
    viewBox="0 0 24 24"
    fill="none"
    aria-hidden="true"
    stroke="currentColor"
    strokeWidth="1.75"
    strokeLinecap="square"
  >
    <path d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4" />
    <circle cx="12" cy="12" r="4.25" />
    <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none" />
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
    isOnline,
    triggerGoogleSignIn,
    signOut,
    toasts,
    dismissToast,
  } = useApp();

  const resolvedTheme = getResolvedColorScheme(themePref);
  const isAdmin = profile?.role === 'admin';

  const navItems: Array<{ id: AppRoute; label: string; icon: React.ReactNode }> = [
    { id: 'inspector', label: 'Inspector', icon: <Scan size={16} strokeWidth={1.5} /> },
    { id: 'contribute', label: 'Contribute', icon: <FileCheck size={16} strokeWidth={1.5} /> },
    ...(isAdmin
      ? [{ id: 'admin' as const, label: 'Admin', icon: <Shield size={16} strokeWidth={1.5} /> }]
      : []),
    { id: 'settings', label: 'Settings', icon: <Sliders size={16} strokeWidth={1.5} /> },
    { id: 'legal', label: 'Legal', icon: <Scale size={16} strokeWidth={1.5} /> },
  ];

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

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="top-header-inner">
          <div className="header-left">
            <a
              href="/"
              className="brand-link"
              onClick={(e) => handleLinkClick(e, 'inspector')}
              aria-label="ImaCheck Inspector Home"
            >
              <ApertureMark className="brand-mark" />
              <span className="brand-wordmark">ImaCheck</span>
              <span
                className={`status-dot mobile-online-dot ${isOnline ? 'online' : 'offline'}`}
                aria-label={isOnline ? 'Online' : 'Offline'}
              />
            </a>

            {/* Desktop Center-Left Text-Only Nav */}
            <nav className="desktop-nav" aria-label="Primary">
              {navItems.map((item) => (
                <a
                  key={item.id}
                  href={pathFromRoute(item.id)}
                  className="desktop-nav-link"
                  aria-current={route === item.id ? 'page' : undefined}
                  onClick={(e) => handleLinkClick(e, item.id)}
                >
                  {item.label}
                </a>
              ))}
            </nav>
          </div>

          <div className="header-right">
            <span className="status-readout" title={isOnline ? 'Connected' : 'Offline — local mode'}>
              <span className={`status-dot ${isOnline ? 'online' : 'offline'}`} />
              <span>{isOnline ? 'Online' : 'Offline'}</span>
            </span>

            <button
              type="button"
              className="theme-toggle-btn"
              onClick={toggleTheme}
              aria-label={
                resolvedTheme === 'light' ? 'Switch to dark theme' : 'Switch to light theme'
              }
              title={resolvedTheme === 'light' ? 'Switch to dark theme' : 'Switch to light theme'}
            >
              {resolvedTheme === 'light' ? (
                <Moon size={15} strokeWidth={1.5} />
              ) : (
                <Sun size={15} strokeWidth={1.5} />
              )}
            </button>

            {user ? (
              <div className="header-user-wrap">
                <span className="header-user-name" title={user.email ?? undefined}>
                  {profile?.displayName || user.displayName || user.email}
                </span>
                <span className="header-user-initial" aria-hidden="true">
                  {userInitial}
                </span>
                <button
                  type="button"
                  className="header-signout-btn"
                  onClick={() => void signOut()}
                  aria-label="Sign out"
                >
                  <LogOut size={14} strokeWidth={1.5} />
                  <span className="header-signout-label">Sign out</span>
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="header-auth-btn"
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
        {route === 'contribute' && <ContributorView />}
        {route === 'admin' && <AdminView />}
        {route === 'settings' && <SettingsView />}
        {route === 'legal' && <LegalView />}
      </main>

      <footer className="site-footer">
        <div className="site-footer-inner">
          <span className="footer-colophon">ImaCheck · Local-first media forensics</span>
          <div className="footer-links">
            <a
              href="/legal#privacy"
              className="footer-link"
              onClick={(e) => handleLinkClick(e, 'legal', 'privacy')}
            >
              Privacy (GDPR)
            </a>
            <a
              href="/legal#ai-act"
              className="footer-link"
              onClick={(e) => handleLinkClick(e, 'legal', 'ai-act')}
            >
              EU AI Act
            </a>
            <a
              href="/legal#mentions"
              className="footer-link"
              onClick={(e) => handleLinkClick(e, 'legal', 'mentions')}
            >
              Mentions légales
            </a>
            <a
              href="/legal#licenses"
              className="footer-link"
              onClick={(e) => handleLinkClick(e, 'legal', 'licenses')}
            >
              OpenFake (CC-BY-NC-4.0)
            </a>
          </div>
        </div>
      </footer>

      {/* Mobile Fixed Bottom Tab Bar */}
      <nav className="mobile-nav" aria-label="Mobile navigation">
        <div
          className="mobile-nav-grid"
          style={{ gridTemplateColumns: `repeat(${navItems.length}, minmax(0, 1fr))` }}
        >
          {navItems.map((item) => (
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

      {/* Non-Overlapping Toast Stack */}
      <div className="toast-stack" aria-live="polite" aria-atomic="true">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.tone}`}>
            <div>
              <strong style={{ display: 'block', fontSize: '13px' }}>{t.title}</strong>
              {t.detail && (
                <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>{t.detail}</span>
              )}
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              style={{ padding: '0 4px', height: '24px' }}
              onClick={() => dismissToast(t.id)}
              aria-label="Dismiss notification"
            >
              <X size={13} strokeWidth={1.5} />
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
