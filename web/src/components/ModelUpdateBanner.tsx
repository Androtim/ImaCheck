import React, { useEffect, useMemo, useState } from 'react';
import { Download, RefreshCw, Sparkles, Wifi, X } from 'lucide-react';
import {
  evaluateModelUpdatePrompt,
  type ModelTier,
  type UpdatePromptDecision,
} from '@imacheck/core';
import { useApp } from '../context/AppContext';
import {
  downloadAndCacheModel,
  fetchModelManifestBundle,
  type ManifestBundle,
} from '../lib/api';
import { formatBytes } from '../lib/forensics';
import { toLocalModelState } from '../lib/settings';

export const ModelUpdateBanner: React.FC = () => {
  const { settings, updateSettings, isOnline, isOnWifi, pushToast } = useApp();
  const [bundle, setBundle] = useState<ManifestBundle | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);

  useEffect(() => {
    if (!isOnline) return;
    let active = true;
    void fetchModelManifestBundle(settings).then((res) => {
      if (active) setBundle(res);
    });
    return () => {
      active = false;
    };
  }, [isOnline, settings.customServerUrl, settings.customApiKey]);

  const activeTier: 'lite' | 'standard' =
    settings.modelTier === 'standard' ? 'standard' : 'lite';

  const latestManifest = bundle ? bundle[activeTier] : null;

  const decision: UpdatePromptDecision | null = useMemo(() => {
    if (!latestManifest || !bundle?.fromServer) return null;
    const localState = toLocalModelState(settings, isOnWifi);
    return evaluateModelUpdatePrompt(localState, latestManifest, Date.now());
  }, [bundle?.fromServer, isOnWifi, latestManifest, settings]);

  if (!decision || !decision.shouldPrompt || !latestManifest) {
    return null;
  }

  const handleSelectTier = (tier: ModelTier) => {
    updateSettings({ modelTier: tier });
  };

  const handleDismiss = () => {
    updateSettings({
      dismissedModelVersion: latestManifest.version,
      lastModelPromptAtMs: Date.now(),
    });
  };

  const handleDownload = async () => {
    setDownloading(true);
    setProgressPct(5);
    try {
      const result = await downloadAndCacheModel(latestManifest, settings, setProgressPct);
      updateSettings({
        installedModelVersion: latestManifest.version,
        installedModelSequence: latestManifest.sequenceNumber,
        lastModelPromptAtMs: Date.now(),
        dismissedModelVersion: null,
      });
      pushToast({
        tone: 'success',
        title: `Local ${activeTier === 'standard' ? 'Standard' : 'Lite'} model updated`,
        detail: `v${latestManifest.version} verified (${formatBytes(result.sizeBytes)}).`,
      });
    } catch (err: unknown) {
      pushToast({
        tone: 'warning',
        title: 'Model download interrupted',
        detail: err instanceof Error ? err.message : 'Unable to download model artifact.',
      });
    } finally {
      setDownloading(false);
    }
  };

  return (
    <aside className="update-banner" aria-label="Local model update available">
      <div className="update-banner-inner">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
          <span className="badge badge-accent">
            <Sparkles size={13} /> Model Update
          </span>
          <span>
            <strong>v{latestManifest.version}</strong> is available (
            {decision.updatesBehind} update{decision.updatesBehind === 1 ? '' : 's'} ahead •{' '}
            {formatBytes(latestManifest.sizeBytes)})
          </span>
          {settings.wifiOnly && (
            <span className="badge" title="Wi-Fi only downloads enabled in Settings">
              <Wifi size={12} /> Wi-Fi only
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
          <div className="mode-switch" role="group" aria-label="Model tier">
            <button
              type="button"
              aria-pressed={activeTier === 'lite'}
              onClick={() => handleSelectTier('lite')}
              disabled={downloading}
            >
              Lite (~12MB)
            </button>
            <button
              type="button"
              aria-pressed={activeTier === 'standard'}
              onClick={() => handleSelectTier('standard')}
              disabled={downloading}
            >
              Standard (~32MB)
            </button>
          </div>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => void handleDownload()}
            disabled={downloading}
          >
            {downloading ? (
              <>
                <RefreshCw size={14} /> {progressPct}%
              </>
            ) : (
              <>
                <Download size={14} /> Download Latest Model
              </>
            )}
          </button>

          <button
            type="button"
            className="btn btn-ghost btn-icon"
            onClick={handleDismiss}
            aria-label="Dismiss model update prompt"
            disabled={downloading}
          >
            <X size={16} />
          </button>
        </div>
      </div>
    </aside>
  );
};
