import React, { useState } from 'react';
import { Download, FileJson, Trash2 } from 'lucide-react';
import { collection, getDocs, query, where } from 'firebase/firestore';
import type { ModelTier } from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { ConfirmDialog } from '../components/ConfirmDialog';
import {
  fetchGdprExport,
  fetchModelManifestBundle,
  requestGdprAccountDeletion,
  testServerHealth,
} from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import { formatBytes } from '../lib/forensics';
import {
  clearCachedOnnxModels,
  downloadAndCacheOnnxModel,
  type OnnxDownloadProgress,
} from '../lib/onnxRuntime';
import { getSystemColorScheme, type ThemePreference } from '../lib/settings';

export const SettingsView: React.FC = () => {
  const {
    user,
    profile,
    settings,
    updateSettings,
    themePref,
    setThemePref,
    signOut,
    pushToast,
  } = useApp();

  const [serverDraft, setServerDraft] = useState(settings.customServerUrl);
  const [apiKeyDraft, setApiKeyDraft] = useState(settings.customApiKey);
  const [testingHealth, setTestingHealth] = useState(false);
  const [healthStatus, setHealthStatus] = useState<{ ok: boolean; text: string } | null>(null);

  const [downloadingModel, setDownloadingModel] = useState(false);
  const [dlProgress, setDlProgress] = useState<OnnxDownloadProgress | null>(null);
  const [dlFileName, setDlFileName] = useState<string>('');

  const [exportingGdpr, setExportingGdpr] = useState(false);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [deletingAccount, setDeletingAccount] = useState(false);

  const systemScheme = getSystemColorScheme();
  const activeTier: 'lite' | 'standard' = settings.modelTier === 'standard' ? 'standard' : 'lite';

  const handleSaveServerConfig = () => {
    const trimmed = serverDraft.trim().replace(/\/+$/, '');
    if (trimmed && !/^https?:\/\//i.test(trimmed)) {
      pushToast({
        tone: 'warning',
        title: 'Invalid server URL',
        detail: 'Enter a valid https:// URL or http://localhost for development.',
      });
      return;
    }
    updateSettings({ customServerUrl: trimmed, customApiKey: apiKeyDraft.trim() });
    pushToast({
      tone: 'success',
      title: trimmed ? 'Self-hosted endpoint saved' : 'Default server endpoint restored',
    });
  };

  const handleRestoreDefaultServer = () => {
    setServerDraft('');
    setApiKeyDraft('');
    setHealthStatus(null);
    updateSettings({ customServerUrl: '', customApiKey: '' });
    pushToast({ tone: 'info', title: 'Restored default server endpoint' });
  };

  const handleTestHealth = async () => {
    setTestingHealth(true);
    setHealthStatus(null);
    const res = await testServerHealth(serverDraft, apiKeyDraft);
    setHealthStatus({ ok: res.ok, text: res.message });
    setTestingHealth(false);
  };

  const handleDownloadModel = async () => {
    setDownloadingModel(true);
    setDlProgress({ receivedBytes: 0, totalBytes: 1, percent: 2, stage: 'fetching' });
    try {
      const bundle = await fetchModelManifestBundle(settings);
      const manifest = bundle[activeTier];
      setDlFileName(`imacheck-${activeTier}-v${manifest.version}.onnx`);
      const res = await downloadAndCacheOnnxModel(manifest, settings, setDlProgress);
      updateSettings({
        installedModelVersion: res.version,
        installedModelSequence: manifest.sequenceNumber,
        installedModelSha256: res.sha256,
        installedModelSizeBytes: res.sizeBytes,
        hasCachedOnnxWeights: true,
        lastModelPromptAtMs: Date.now(),
        dismissedModelVersion: null,
      });
      pushToast({
        tone: 'success',
        title: `ONNX ${activeTier === 'standard' ? 'Standard' : 'Lite'} v${res.version} ready`,
        detail: `${formatBytes(res.sizeBytes)} · SHA-256 verified (${res.sha256.slice(0, 12)}…)`,
      });
    } catch (err: unknown) {
      pushToast({
        tone: 'danger',
        title: 'Model download failed',
        detail: err instanceof Error ? err.message : 'Unable to fetch .onnx weights.',
      });
    } finally {
      setDownloadingModel(false);
    }
  };

  const handleClearCachedWeights = async () => {
    await clearCachedOnnxModels();
    updateSettings({
      hasCachedOnnxWeights: false,
      installedModelVersion: null,
      installedModelSequence: 0,
      installedModelSha256: null,
      installedModelSizeBytes: 0,
    });
    setDlProgress(null);
    pushToast({
      tone: 'info',
      title: 'Cached ONNX weights cleared',
      detail: 'Inspector will use Fast Local Fallback until weights are downloaded.',
    });
  };

  const handleExportGdprData = async () => {
    if (!user) return;
    setExportingGdpr(true);
    try {
      const apiRes = await fetchGdprExport(settings);
      let payload = apiRes.ok ? apiRes.data : null;

      if (!payload) {
        let subsSnap;
        let appsSnap;
        let histSnap;
        try {
          [subsSnap, appsSnap, histSnap] = await Promise.all([
            getDocs(query(collection(db, 'submissions'), where('ownerId', '==', user.uid))),
            getDocs(
              query(collection(db, 'contributorApplications'), where('ownerId', '==', user.uid)),
            ),
            getDocs(query(collection(db, 'scanHistory'), where('ownerId', '==', user.uid))),
          ]);
        } catch (err: unknown) {
          handleFirestoreError(err, OperationType.LIST, 'gdprExport');
        }
        payload = {
          exportedAt: new Date().toISOString(),
          account: {
            uid: user.uid,
            email: user.email,
            displayName: user.displayName,
            profile,
          },
          contributorApplications: appsSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
          submissions: subsSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
          scanHistory: histSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
        };
      }

      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `imacheck-gdpr-export-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);

      pushToast({
        tone: 'success',
        title: 'GDPR data export downloaded',
        detail: 'Portable JSON archive (Art. 15 & Art. 20).',
      });
    } catch {
      pushToast({ tone: 'danger', title: 'Export failed' });
    } finally {
      setExportingGdpr(false);
    }
  };

  const handleDeleteAccount = async () => {
    if (!user) return;
    setDeletingAccount(true);
    try {
      const res = await requestGdprAccountDeletion(settings);
      if (!res.ok) {
        pushToast({
          tone: 'danger',
          title: 'Account deletion failed',
          detail: res.error || 'Unable to reach deletion endpoint.',
        });
        return;
      }
      setDeleteDialogOpen(false);
      await signOut();
      pushToast({
        tone: 'success',
        title: 'Account erased & specimens unlearned',
        detail: `Mathematically unlearned ${res.unlearnedCount ?? 0} submitted specimen(s).`,
      });
    } finally {
      setDeletingAccount(false);
    }
  };

  return (
    <div className="page-settings">
      <header style={{ marginBottom: '20px' }}>
        <h1 className="page-h1">Settings</h1>
        <p className="page-subtitle">
          Configure local inference, model weights, appearance, and account data.
        </p>
      </header>

      {/* Row 01 — Appearance */}
      <section className="settings-row" aria-label="Theme">
        <div>
          <h2 className="settings-rail-title">Theme</h2>
          <p className="settings-rail-desc">
            Archival Light is the default proofing workspace.
          </p>
        </div>
        <div>
          <div className="segmented" role="group" aria-label="Color theme">
            {(
              [
                { id: 'light', label: 'Light' },
                { id: 'dark', label: 'Dark' },
                { id: 'system', label: `System (${systemScheme})` },
              ] as Array<{ id: ThemePreference; label: string }>
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="segmented-btn"
                aria-pressed={themePref === opt.id}
                onClick={() => setThemePref(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Row 02 — Scan Policy & Deep Check */}
      <section className="settings-row" aria-label="Escalation policy">
        <div>
          <h2 className="settings-rail-title">Escalation Policy</h2>
          <p className="settings-rail-desc">
            Controls whether uncertain scans trigger ephemeral RAM Deep Check.
          </p>
          <p className="mono" style={{ margin: '8px 0 0', fontSize: '11.5px', color: 'var(--text-muted)' }}>
            Deep Check: {settings.dailyDeepCheckUsed} / {settings.dailyDeepCheckLimit} used today
          </p>
        </div>

        <div className="radio-ledger" role="radiogroup" aria-label="Deep Check escalation policy">
          <label className="radio-ledger-item">
            <input
              type="radio"
              name="escalation-policy"
              value="local_only"
              checked={settings.localOnlyLocked}
              onChange={() =>
                updateSettings({ localOnlyLocked: true, deepCheckMode: 'local_first' })
              }
              style={{ marginTop: '3px' }}
            />
            <div>
              <div style={{ fontSize: '13.5px', fontWeight: 600 }}>Local Only</div>
              <div style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                Never send images off-device. Deep Check upload actions are hard-disabled across the
                inspector.
              </div>
            </div>
          </label>

          <label className="radio-ledger-item">
            <input
              type="radio"
              name="escalation-policy"
              value="ask_uncertain"
              checked={!settings.localOnlyLocked && settings.deepCheckMode === 'local_first'}
              onChange={() =>
                updateSettings({ localOnlyLocked: false, deepCheckMode: 'local_first' })
              }
              style={{ marginTop: '3px' }}
            />
            <div>
              <div style={{ fontSize: '13.5px', fontWeight: 600 }}>
                Ask on Uncertain (Default)
              </div>
              <div style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                Keep pixels on-device by default and show a one-click Deep Check button when you
                choose online verification.
              </div>
            </div>
          </label>

          <label className="radio-ledger-item">
            <input
              type="radio"
              name="escalation-policy"
              value="auto_uncertain"
              checked={!settings.localOnlyLocked && settings.deepCheckMode !== 'local_first'}
              onChange={() =>
                updateSettings({ localOnlyLocked: false, deepCheckMode: 'auto_uncertain' })
              }
              style={{ marginTop: '3px' }}
            />
            <div>
              <div style={{ fontSize: '13.5px', fontWeight: 600 }}>Auto-Escalate Uncertain</div>
              <div style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                Automatically invoke ephemeral RAM Deep Check when online and local score falls in
                the uncertain 35%–72% band.
              </div>
            </div>
          </label>
        </div>
      </section>

      {/* Row 03 — On-Device ONNX Model Manager */}
      <section className="settings-row" aria-label="Local ONNX weights">
        <div>
          <h2 className="settings-rail-title">Local ONNX Weights</h2>
          <p className="settings-rail-desc">
            Download verified neural weights into browser Cache Storage for offline neural
            inspection.
          </p>
          <p className="mono" style={{ margin: '8px 0 0', fontSize: '11.5px', color: 'var(--text-muted)' }}>
            {settings.hasCachedOnnxWeights && settings.installedModelVersion
              ? `Installed: ${activeTier === 'standard' ? 'Standard' : 'Lite'} v${settings.installedModelVersion} · Verified`
              : 'Engine: Fast Local Fallback (no weights cached)'}
          </p>
          {settings.installedModelSha256 && (
            <p className="mono" style={{ margin: '3px 0 0', fontSize: '11px', color: 'var(--text-muted)' }}>
              SHA-256: {settings.installedModelSha256.slice(0, 14)}…
            </p>
          )}
        </div>

        <div className="form-stack" style={{ gap: '12px' }}>
          <div className="model-tier-grid" role="group" aria-label="ONNX model tier">
            {(
              [
                {
                  id: 'lite',
                  title: 'Lite',
                  size: '~4.2 MB',
                  desc: 'Fast mobile & CPU inference.',
                },
                {
                  id: 'standard',
                  title: 'Standard',
                  size: '~24–32 MB',
                  desc: 'Higher accuracy desktop backbone.',
                },
              ] as Array<{ id: ModelTier; title: string; size: string; desc: string }>
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                className={`model-tier-btn ${activeTier === t.id ? 'active' : ''}`}
                aria-pressed={activeTier === t.id}
                onClick={() => updateSettings({ modelTier: t.id })}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                  <strong style={{ fontSize: '14px' }}>{t.title}</strong>
                  <span className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                    {t.size}
                  </span>
                </div>
                <span style={{ fontSize: '12.5px', color: 'var(--text-secondary)' }}>{t.desc}</span>
              </button>
            ))}
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={settings.wifiOnly}
              onChange={(e) => updateSettings({ wifiOnly: e.target.checked })}
            />
            <span style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
              Prompt for background model updates on Wi-Fi only (smart 12h / 5-update threshold).
            </span>
          </label>

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={downloadingModel}
              onClick={() => void handleDownloadModel()}
            >
              <Download size={14} strokeWidth={1.5} />
              {downloadingModel ? 'Downloading…' : 'Check & Download Update'}
            </button>
            <button
              type="button"
              className="btn"
              disabled={downloadingModel || !settings.hasCachedOnnxWeights}
              onClick={() => void handleClearCachedWeights()}
            >
              Clear Cached Weights
            </button>
          </div>

          {/* Real Deterministic Download Progress Bar */}
          {downloadingModel && dlProgress && (
            <div style={{ display: 'grid', gap: '6px' }}>
              <div
                className="mono"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '12px',
                  color: 'var(--text-secondary)',
                }}
              >
                <span>
                  {dlProgress.stage === 'verifying'
                    ? 'Verifying SHA-256 checksum…'
                    : dlProgress.stage === 'initializing'
                      ? 'Initializing ONNX WASM session…'
                      : `Downloading ${dlFileName || 'model.onnx'}…`}
                </span>
                <span>
                  {dlProgress.percent}% · {formatBytes(dlProgress.receivedBytes)} /{' '}
                  {formatBytes(dlProgress.totalBytes)}
                </span>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{
                    width: `${dlProgress.percent}%`,
                    transition: 'width 120ms linear',
                  }}
                />
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Row 04 — Custom Self-Hosted Server */}
      <section className="settings-row" aria-label="Self-hosted backend">
        <div>
          <h2 className="settings-rail-title">Self-Hosted Backend</h2>
          <p className="settings-rail-desc">
            Route optional Deep Check and model manifest requests to your own instance.
          </p>
        </div>

        <div className="form-stack" style={{ gap: '12px' }}>
          <div className="field">
            <label className="field-label" htmlFor="custom-server-url">
              Server Base URL
            </label>
            <input
              id="custom-server-url"
              className="input mono"
              style={{ fontSize: '13px' }}
              type="url"
              value={serverDraft}
              onChange={(e) => setServerDraft(e.target.value)}
              placeholder="https://imacheck.example.org"
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="custom-api-key">
              API Key (optional)
            </label>
            <input
              id="custom-api-key"
              className="input mono"
              style={{ fontSize: '13px' }}
              type="password"
              value={apiKeyDraft}
              onChange={(e) => setApiKeyDraft(e.target.value)}
              placeholder="Optional X-API-Key header"
              autoComplete="off"
            />
          </div>

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              type="button"
              className="btn"
              disabled={testingHealth}
              onClick={() => void handleTestHealth()}
            >
              {testingHealth ? 'Testing…' : 'Test Connection'}
            </button>
            <button type="button" className="btn btn-primary" onClick={handleSaveServerConfig}>
              Save Endpoint
            </button>
            <button type="button" className="btn btn-ghost" onClick={handleRestoreDefaultServer}>
              Restore Default
            </button>
            {healthStatus && (
              <span
                className="mono"
                style={{
                  fontSize: '12px',
                  color: healthStatus.ok ? 'var(--verdict-real)' : 'var(--verdict-ai)',
                }}
              >
                {healthStatus.text}
              </span>
            )}
          </div>
        </div>
      </section>

      {/* Row 05 — Account & GDPR Data Rights (MANDATORY Logged-Out Disabled Guard) */}
      <section className="settings-row" aria-label="Personal data and GDPR rights">
        <div>
          <h2 className="settings-rail-title">Personal Data (GDPR)</h2>
          <p className="settings-rail-desc">
            Export all account records (Art. 15 / 20) or permanently delete your account and
            mathematically unlearn all submitted specimens (Art. 17).
          </p>
        </div>

        <div style={{ display: 'grid', gap: '10px', alignContent: 'start' }}>
          {!user && (
            <p style={{ margin: 0, fontSize: '13px', color: 'var(--text-secondary)', fontWeight: 500 }}>
              Sign in required to export or delete account data.
            </p>
          )}

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn"
              disabled={!user || exportingGdpr}
              aria-disabled={!user || exportingGdpr}
              onClick={() => void handleExportGdprData()}
            >
              <FileJson size={14} strokeWidth={1.5} />
              {exportingGdpr ? 'Exporting…' : 'Export My Data (JSON)'}
            </button>

            <button
              type="button"
              className="btn btn-danger"
              disabled={!user}
              aria-disabled={!user}
              onClick={() => {
                if (user) setDeleteDialogOpen(true);
              }}
            >
              <Trash2 size={14} strokeWidth={1.5} /> Delete Account &amp; Unlearn
            </button>
          </div>
        </div>
      </section>

      <ConfirmDialog
        open={deleteDialogOpen}
        title="Delete Account & Unlearn All Specimens?"
        description="This permanently erases your profile, contributor applications, scan history, and every training specimen you submitted — executing exact RLS rank-1 unlearning on the online head and excluding all specimen IDs from future checkpoint rebuilds."
        confirmLabel="Delete Account & Unlearn"
        danger
        requireTypedPhrase="DELETE"
        busy={deletingAccount}
        onConfirm={handleDeleteAccount}
        onClose={() => setDeleteDialogOpen(false)}
      />
    </div>
  );
};
