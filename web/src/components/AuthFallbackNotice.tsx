import React from 'react';
import { ExternalLink, ShieldAlert, X } from 'lucide-react';
import { useApp } from '../context/AppContext';

export const AuthFallbackNotice: React.FC = () => {
  const { authFallback, clearAuthFallback } = useApp();
  if (!authFallback.visible) return null;

  return (
    <div
      className="callout callout-warning"
      role="alert"
      style={{ marginBottom: '1rem', justifyContent: 'space-between', alignItems: 'center' }}
    >
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.7rem' }}>
        <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
        <div>
          <strong style={{ display: 'block', marginBottom: '0.2rem' }}>
            Browser window required for Google Sign-In
          </strong>
          <span>{authFallback.message}</span>
        </div>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexShrink: 0 }}>
        <a
          href={authFallback.url}
          target="_blank"
          rel="noopener noreferrer"
          className="btn btn-primary btn-sm"
        >
          <ExternalLink size={14} /> Open in Browser to Sign In
        </a>
        <button
          type="button"
          className="btn btn-ghost btn-icon"
          onClick={clearAuthFallback}
          aria-label="Dismiss sign-in notice"
        >
          <X size={15} />
        </button>
      </div>
    </div>
  );
};
