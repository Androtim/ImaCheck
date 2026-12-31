import React, { useEffect, useState } from 'react';
import { ChevronDown, Download } from 'lucide-react';
import { collection, getDocs, query, where } from 'firebase/firestore';
import { useApp } from '../context/AppContext';
import { ConfirmDialog } from '../components/ConfirmDialog';
import {
  fetchGdprExport,
  fetchModelManifestBundle,
  requestGdprAccountDeletion,
  testServerHealth,
  type ManifestBundle,
} from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import { formatBytes } from '../lib/forensics';
import {
  clearCachedOnnxModels,
  downloadAndCacheOnnxModel,
  getCachedTierInfo,
  hydrateCachedOnnxSession,
  type OnnxDownloadProgress,
} from '../lib/onnxRuntime';
import type { ThemePreference } from '../lib/settings';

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
  const [healthText, setHealthText] = useState<{ ok: boolean; text: string } | null>(null);

  const [downloadingModel, setDownloadingModel] = useState(false);
  const [dlProgress, setDlProgress] = useState<OnnxDownloadProgress | null>(null);
  const [manifestBundle, setManifestBundle] = useState<ManifestBundle | null>(null);
  const [tierCache, setTierCache] = useState<{
    lite: { cached: boolean; version: string | null };
    standard: { cached: boolean; version: string | null };
  }>({
    lite: { cached: false, version: null },
    standard: { cached: false, version: null },
  });

  const [exportingGdpr, setExportingGdpr] = useState(false);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [deletingAccount, setDeletingAccount] = useState(false);

  const selectedTier: 'lite' | 'standard' =
    settings.modelTier === 'standard' ? 'standard' : 'lite';

  useEffect(() => {
    let active = true;
    void fetchModelManifestBundle(settings).then((b) => {
      if (active) setManifestBundle(b);
    });
    void Promise.all([getCachedTierInfo('lite'), getCachedTierInfo('standard')]).then(
      ([liteInfo, stdInfo]) => {
        if (active) {
          setTierCache({
            lite: { cached: liteInfo.cached, version: liteInfo.version },
            standard: { cached: stdInfo.cached, version: stdInfo.version },
          });
        }
      },
    );
    return () => {
      active = false;
    };
  }, [settings.customServerUrl, settings.customApiKey, settings.hasCachedOnnxWeights]);

  const deepCheckSelection: 'off' | 'ask' | 'auto' = settings.localOnlyLocked
    ? 'off'
    : settings.deepCheckMode === 'local_first'
      ? 'ask'
      : 'auto';

  const setDeepCheckSelection = (mode: 'off' | 'ask' | 'auto') => {
    if (mode === 'off') {
      updateSettings({ localOnlyLocked: true, deepCheckMode: 'local_first' });
    } else if (mode === 'ask') {
      updateSettings({ localOnlyLocked: false, deepCheckMode: 'local_first' });
    } else {
      updateSettings({ localOnlyLocked: false, deepCheckMode: 'auto_uncertain' });
    }
  };

  const handleSelectTier = (tier: 'lite' | 'standard') => {
    updateSettings({ modelTier: tier });
    void hydrateCachedOnnxSession(tier).then((res) => {
      if (res.ready && res.version) {
        updateSettings({
          hasCachedOnnxWeights: true,
          installedModelTier: res.tier === 'standard' ? 'standard' : 'lite',
          installedModelVersion: res.version,
        });
      }
    });
  };

  const handleDownloadModel = async () => {
    setDownloadingModel(true);
    setDlProgress({ receivedBytes: 0, totalBytes: 13_553_394, percent: 4, stage: 'fetching' });
    try {
      const bundle = await fetchModelManifestBundle(settings);
      setManifestBundle(bundle);
      const useStandard = selectedTier === 'standard' && bundle.hasStandardEntry;
      let targetManifest = useStandard ? bundle.standard : bundle.lite;
      let fallbackToLite = selectedTier === 'standard' && !bundle.hasStandardEntry;

      let res;
      try {
        res = await downloadAndCacheOnnxModel(targetManifest, settings, setDlProgress);
      } catch (err) {
        // Fall back cleanly to Lite if Standard artifact isn't available yet
        if (targetManifest.tier === 'standard') {
          targetManifest = bundle.lite;
          fallbackToLite = true;
          res = await downloadAndCacheOnnxModel(targetManifest, settings, setDlProgress);
        } else {
          throw err;
        }
      }

      const resolvedTier: 'lite' | 'standard' = res.tier === 'standard' ? 'standard' : 'lite';
      updateSettings({
        modelTier: resolvedTier,
        installedModelTier: resolvedTier,
        installedModelVersion: res.version,
        installedModelSequence: targetManifest.sequenceNumber,
        installedModelSha256: res.sha256,
        installedModelSizeBytes: res.sizeBytes,
        hasCachedOnnxWeights: true,
        lastModelPromptAtMs: Date.now(),
        dismissedModelVersion: null,
      });
      setTierCache((prev) => ({
        ...prev,
        [resolvedTier]: { cached: true, version: res.version },
      }));
      pushToast({
        tone: 'success',
        title: `${resolvedTier === 'standard' ? 'Standard' : 'Lite'} v${res.version} ready`,
        detail: fallbackToLite
          ? `Standard unavailable — loaded Lite (${formatBytes(res.sizeBytes)})`
          : `${formatBytes(res.sizeBytes)} verified`,
      });
    } catch (err: unknown) {
      pushToast({
        tone: 'danger',
        title: 'Download failed',
        detail: err instanceof Error ? err.message : 'Unable to fetch model.',
      });
    } finally {
      setDownloadingModel(false);
    }
  };

  const handleClearModel = async () => {
    await clearCachedOnnxModels();
    updateSettings({
      hasCachedOnnxWeights: false,
      installedModelTier: null,
      installedModelVersion: null,
      installedModelSequence: 0,
      installedModelSha256: null,
      installedModelSizeBytes: 0,
    });
    setTierCache({
      lite: { cached: false, version: null },
      standard: { cached: false, version: null },
    });
    setDlProgress(null);
    pushToast({ tone: 'info', title: 'Local model cleared' });
  };

  const handleSaveServer = () => {
    const trimmed = serverDraft.trim().replace(/\/+$/, '');
    if (trimmed && !/^https?:\/\//i.test(trimmed)) {
      pushToast({ tone: 'warning', title: 'Enter a valid https:// URL' });
      return;
    }
    updateSettings({ customServerUrl: trimmed, customApiKey: apiKeyDraft.trim() });
    pushToast({ tone: 'success', title: trimmed ? 'Server saved' : 'Default server restored' });
  };

  const handleTestHealth = async () => {
    setTestingHealth(true);
    setHealthText(null);
    const res = await testServerHealth(serverDraft, apiKeyDraft);
    setHealthText({ ok: res.ok, text: res.message });
    setTestingHealth(false);
  };

  const handleExportData = async () => {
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
            getDocs(query(collection(db, 'contributorApplications'), where('ownerId', '==', user.uid))),
            getDocs(query(collection(db, 'scanHistory'), where('ownerId', '==', user.uid))),
          ]);
        } catch (err: unknown) {
          handleFirestoreError(err, OperationType.LIST, 'gdprExport');
        }
        payload = {
          exportedAt: new Date().toISOString(),
          account: { uid: user.uid, email: user.email, displayName: user.displayName, profile },
          contributorApplications: appsSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
          submissions: subsSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
          scanHistory: histSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
        };
      }

      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `imacheck-export-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      pushToast({ tone: 'success', title: 'Export downloaded' });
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
        pushToast({ tone: 'danger', title: 'Deletion failed', detail: res.error });
        return;
      }
      setDeleteDialogOpen(false);
      await signOut();
      pushToast({ tone: 'success', title: 'Account deleted' });
    } finally {
      setDeletingAccount(false);
    }
  };

  return (
    <div className="page-centered">
      <h1 className="page-title">Settings</h1>

      {/* General Group */}
      <div className="group-section">
        <div className="group-list">
          <div className="group-row">
            <span className="row-title">Appearance</span>
            <div className="segmented" role="group" aria-label="Appearance">
              {(
                [
                  { id: 'system', label: 'Auto' },
                  { id: 'light', label: 'Light' },
                  { id: 'dark', label: 'Dark' },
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

          <div className="group-row">
            <span className="row-title">Deep Check</span>
            <div className="segmented" role="group" aria-label="Deep Check policy">
              {(
                [
                  { id: 'off', label: 'Off' },
                  { id: 'ask', label: 'Ask' },
                  { id: 'auto', label: 'Auto' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className="segmented-btn"
                  aria-pressed={deepCheckSelection === opt.id}
                  onClick={() => setDeepCheckSelection(opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Local Model Group */}
      <div className="group-section">
        <div className="group-label">Local Model</div>
        <div className="group-list">
          <div className="group-row">
            <span className="row-title">Model Tier</span>
            <div className="segmented" role="group" aria-label="Local model tier">
              <button
                type="button"
                className="segmented-btn"
                aria-pressed={selectedTier === 'lite'}
                disabled={downloadingModel}
                onClick={() => handleSelectTier('lite')}
              >
                Lite
              </button>
              <button
                type="button"
                className="segmented-btn"
                aria-pressed={selectedTier === 'standard'}
                disabled={downloadingModel}
                onClick={() => handleSelectTier('standard')}
              >
                Standard
              </button>
            </div>
          </div>

          <div className="group-row-stack">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
              <div>
                <div className="row-title">
                  {selectedTier === 'standard' ? 'Standard' : 'Lite'} (
                  {formatBytes(
                    selectedTier === 'standard'
                      ? manifestBundle?.standard.sizeBytes ?? 33_554_432
                      : manifestBundle?.lite.sizeBytes ?? 13_553_394,
                  )}
                  )
                </div>
                <div className="row-sub">
                  {tierCache[selectedTier].cached && tierCache[selectedTier].version
                    ? `Ready · v${tierCache[selectedTier].version}`
                    : selectedTier === 'standard' && tierCache.lite.cached && tierCache.lite.version
                      ? `Not downloaded (using Lite v${tierCache.lite.version})`
                      : 'Not downloaded'}
                </div>
              </div>

              <div style={{ display: 'flex', gap: '8px' }}>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={downloadingModel}
                  onClick={() => void handleDownloadModel()}
                >
                  <Download size={14} />
                  {downloadingModel
                    ? `${dlProgress?.percent ?? 0}%`
                    : tierCache[selectedTier].cached
                      ? 'Update'
                      : 'Download'}
                </button>
                {(tierCache.lite.cached || tierCache.standard.cached || settings.hasCachedOnnxWeights) && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={downloadingModel}
                    onClick={() => void handleClearModel()}
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>

            {downloadingModel && dlProgress && (
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{ width: `${dlProgress.percent}%`, background: 'var(--text)' }}
                />
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Custom Server (Collapsible) */}
      <div className="group-section">
        <div className="group-label">Server</div>
        <div className="group-list">
          <div className="group-row-stack">
            <details>
              <summary
                style={{
                  listStyle: 'none',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  fontSize: '14.5px',
                  fontWeight: 600,
                }}
              >
                <span>Custom server URL</span>
                <ChevronDown size={16} style={{ color: 'var(--text-muted)' }} />
              </summary>

              <div style={{ display: 'grid', gap: '10px', marginTop: '14px' }}>
                <input
                  className="input mono"
                  style={{ fontSize: '13px' }}
                  type="url"
                  value={serverDraft}
                  onChange={(e) => setServerDraft(e.target.value)}
                  placeholder="https://imacheck.example.org"
                />
                <input
                  className="input mono"
                  style={{ fontSize: '13px' }}
                  type="password"
                  value={apiKeyDraft}
                  onChange={(e) => setApiKeyDraft(e.target.value)}
                  placeholder="API key (optional)"
                  autoComplete="off"
                />
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
                  <button type="button" className="btn btn-primary btn-sm" onClick={handleSaveServer}>
                    Save
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={testingHealth}
                    onClick={() => void handleTestHealth()}
                  >
                    {testingHealth ? 'Testing…' : 'Test'}
                  </button>
                  {settings.customServerUrl && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        setServerDraft('');
                        setApiKeyDraft('');
                        setHealthText(null);
                        updateSettings({ customServerUrl: '', customApiKey: '' });
                        pushToast({ tone: 'info', title: 'Reset to default' });
                      }}
                    >
                      Reset
                    </button>
                  )}
                  {healthText && (
                    <span
                      className="mono"
                      style={{
                        fontSize: '12px',
                        color: healthText.ok ? 'var(--verdict-real)' : 'var(--verdict-ai)',
                      }}
                    >
                      {healthText.text}
                    </span>
                  )}
                </div>
              </div>
            </details>
          </div>
        </div>
      </div>

      {/* Account & Data (GDPR) */}
      <div className="group-section">
        <div className="group-label">Account &amp; Data</div>
        <div className="group-list">
          <div className="group-row-stack">
            {!user && (
              <div className="row-sub" style={{ marginTop: 0 }}>
                Sign in to manage account data.
              </div>
            )}
            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-sm"
                style={{ background: 'var(--card)' }}
                disabled={!user || exportingGdpr}
                aria-disabled={!user || exportingGdpr}
                onClick={() => void handleExportData()}
              >
                {exportingGdpr ? 'Exporting…' : 'Export data'}
              </button>

              <button
                type="button"
                className="btn btn-danger btn-sm"
                disabled={!user}
                aria-disabled={!user}
                onClick={() => {
                  if (user) setDeleteDialogOpen(true);
                }}
              >
                Delete account
              </button>
            </div>
          </div>
        </div>
      </div>

      <ConfirmDialog
        open={deleteDialogOpen}
        title="Delete account?"
        description="Erases your profile, history, and unlearns all submitted examples permanently."
        confirmLabel="Delete account"
        danger
        requireTypedPhrase="DELETE"
        busy={deletingAccount}
        onConfirm={handleDeleteAccount}
        onClose={() => setDeleteDialogOpen(false)}
      />
    </div>
  );
};
