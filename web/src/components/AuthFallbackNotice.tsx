import React from 'react';
import { ExternalLink, X } from 'lucide-react';
import { useApp } from '../context/AppContext';

export const AuthFallbackNotice: React.FC = () => {
  const { authFallback, clearAuthFallback } = useApp();
  if (!authFallback.visible) return null;

  return (
    <div style={{ maxWidth: '560px', width: '100%', margin: '12px auto 0', padding: '0 20px' }}>
      <div
        className="group-list"
        role="alert"
        style={{ padding: '14px 16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}
      >
        <span style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
          {authFallback.message}
        </span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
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
            className="icon-btn"
            onClick={clearAuthFallback}
            aria-label="Dismiss"
          >
            <X size={15} />
          </button>
        </div>
      </div>
    </div>
  );
};
