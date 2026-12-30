import React from 'react';
import { ExternalLink, X } from 'lucide-react';
import { useApp } from '../context/AppContext';

export const AuthFallbackNotice: React.FC = () => {
  const { authFallback, clearAuthFallback } = useApp();
  if (!authFallback.visible) return null;

  return (
    <div style={{ maxWidth: 'var(--container-max)', margin: '12px auto 0', padding: '0 24px' }}>
      <div className="notice-bar warning" role="alert">
        <div>
          <strong style={{ display: 'block', marginBottom: '2px' }}>
            Open in a full browser tab to sign in
          </strong>
          <span style={{ color: 'var(--text-secondary)' }}>{authFallback.message}</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexShrink: 0 }}>
          <a
            href={authFallback.url}
            target="_blank"
            rel="noopener noreferrer"
            className="btn btn-primary btn-sm"
          >
            <ExternalLink size={14} strokeWidth={1.5} /> Open in Browser to Sign In
          </a>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={clearAuthFallback}
            aria-label="Dismiss sign-in notice"
          >
            <X size={15} strokeWidth={1.5} />
          </button>
        </div>
      </div>
    </div>
  );
};
