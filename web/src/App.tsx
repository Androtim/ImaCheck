import React from 'react';
import {
  Award,
  LogIn,
  LogOut,
  Moon,
  ScanSearch,
  Settings,
  ShieldCheck,
  Sun,
  X,
} from 'lucide-react';
import { AppProvider, useApp, type ActiveView } from './context/AppContext';
import { AuthFallbackNotice } from './components/AuthFallbackNotice';
import { ModelUpdateBanner } from './components/ModelUpdateBanner';
import { ScanView } from './views/ScanView';
import { ContributorView } from './views/ContributorView';
import { AdminView } from './views/AdminView';
import { SettingsLegalView } from './views/SettingsLegalView';
import { getResolvedColorScheme } from './lib/settings';

const AppShell: React.FC = () => {
  const {
    activeView,
    setActiveView,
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

  const navItems: Array<{ id: ActiveView; label: string; icon: React.ReactNode }> = [
    { id: 'scan', label: 'Scanner', icon: <ScanSearch size={16} /> },
    { id: 'contribute', label: 'Contribute', icon: <Award size={16} /> },
    ...(isAdmin
      ? [{ id: 'admin' as const, label: 'Admin', icon: <ShieldCheck size={16} /> }]
      : []),
    { id: 'settings', label: 'Settings & Legal', icon: <Settings size={16} /> },
  ];

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="top-header-inner">
          <button
            type="button"
            className="brand-btn"
            onClick={() => setActiveView('scan')}
            aria-label="ImaCheck Home"
          >
            <img src="/icon.svg" alt="" className="brand-mark" />
            <span>
              <span className="brand-name">ImaCheck</span>
              <span className="brand-tag">Local-First Forensic Inspector</span>
            </span>
          </button>

          <nav className="primary-nav" aria-label="Main navigation">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className="nav-item"
                aria-current={activeView === item.id ? 'page' : undefined}
                onClick={() => setActiveView(item.id)}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}
          </nav>

          <div className="header-actions">
            <span
              className="badge"
              title={isOnline ? 'Connected — optional Deep Check available' : 'Offline — local scanner active'}
            >
              <span className={`status-dot ${isOnline ? 'online' : 'offline'}`} />
              <span style={{ display: 'inline' }}>{isOnline ? 'Online' : 'Offline'}</span>
            </span>

            <button
              type="button"
              className="btn btn-icon"
              onClick={toggleTheme}
              aria-label={
                resolvedTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'
              }
              title={resolvedTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            >
              {resolvedTheme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            </button>

            {user ? (
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                <span
                  className="badge badge-accent"
                  style={{ maxWidth: '150px', overflow: 'hidden', textOverflow: 'ellipsis' }}
                  title={user.email ?? undefined}
                >
                  {profile?.displayName || user.displayName || user.email}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void signOut()}
                  aria-label="Sign out"
                >
                  <LogOut size={14} /> Sign Out
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void triggerGoogleSignIn()}
              >
                <LogIn size={14} /> Sign in with Google
              </button>
            )}
          </div>
        </div>
      </header>

      <ModelUpdateBanner />

      <main className="main-content">
        <AuthFallbackNotice />

        {activeView === 'scan' && <ScanView />}
        {activeView === 'contribute' && <ContributorView />}
        {activeView === 'admin' && <AdminView />}
        {activeView === 'settings' && <SettingsLegalView />}
      </main>

      <footer className="site-footer">
        <div className="site-footer-inner">
          <span>
            <strong>ImaCheck</strong> — Privacy-first AI image authenticity inspection. Local-first
            by default, zero tracking cookies.
          </span>
          <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setActiveView('settings')}
            >
              Privacy, EU AI Act & Mentions légales
            </button>
          </div>
        </div>
      </footer>

      {/* Mobile Bottom Navigation */}
      <nav className="mobile-nav" aria-label="Mobile navigation">
        <div className="mobile-nav-inner">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              className="mobile-nav-btn"
              aria-current={activeView === item.id ? 'page' : undefined}
              onClick={() => setActiveView(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </div>
      </nav>

      {/* Toast Stack */}
      <div className="toast-stack" aria-live="polite" aria-atomic="true">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.tone}`}>
            <div>
              <strong style={{ display: 'block', fontSize: '0.86rem' }}>{t.title}</strong>
              {t.detail && (
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{t.detail}</span>
              )}
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-icon"
              style={{ minWidth: 28, minHeight: 28, padding: 4 }}
              onClick={() => dismissToast(t.id)}
              aria-label="Dismiss notification"
            >
              <X size={14} />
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
