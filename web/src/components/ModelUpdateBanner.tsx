import React, { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { evaluateModelUpdatePrompt, type UpdatePromptDecision } from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { fetchModelManifestBundle, type ManifestBundle } from '../lib/api';
import { formatBytes } from '../lib/forensics';
import { downloadAndCacheOnnxModel, type OnnxDownloadProgress } from '../lib/onnxRuntime';
import { toLocalModelState } from '../lib/settings';

export const ModelUpdateBanner: React.FC = () => {
  const { settings, updateSettings, isOnline, isOnWifi, pushToast } = useApp();
  const [bundle, setBundle] = useState<ManifestBundle | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<OnnxDownloadProgress | null>(null);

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
    if (!settings.hasCachedOnnxWeights && settings.installedModelSequence === 0) {
      return null;
    }
    const localState = toLocalModelState(settings, isOnWifi);
    return evaluateModelUpdatePrompt(localState, latestManifest, Date.now());
  }, [bundle?.fromServer, isOnWifi, latestManifest, settings]);

  if (!decision || !decision.shouldPrompt || !latestManifest) {
    return null;
  }

  const handleDismiss = () => {
    updateSettings({
      dismissedModelVersion: latestManifest.version,
      lastModelPromptAtMs: Date.now(),
    });
  };

  const handleDownload = async () => {
    setDownloading(true);
    setProgress({
      receivedBytes: 0,
      totalBytes: latestManifest.sizeBytes,
      percent: 4,
      stage: 'fetching',
    });
    try {
      const result = await downloadAndCacheOnnxModel(latestManifest, settings, setProgress);
      const resolvedTier: 'lite' | 'standard' = result.tier === 'standard' ? 'standard' : 'lite';
      updateSettings({
        installedModelTier: resolvedTier,
        installedModelVersion: latestManifest.version,
        installedModelSequence: latestManifest.sequenceNumber,
        installedModelSha256: result.sha256,
        installedModelSizeBytes: result.sizeBytes,
        hasCachedOnnxWeights: true,
        lastModelPromptAtMs: Date.now(),
        dismissedModelVersion: null,
      });
      pushToast({
        tone: 'success',
        title: `Model updated to v${latestManifest.version}`,
        detail: `${formatBytes(result.sizeBytes)} verified`,
      });
    } catch (err: unknown) {
      pushToast({
        tone: 'warning',
        title: 'Update failed',
        detail: err instanceof Error ? err.message : 'Try again later.',
      });
    } finally {
      setDownloading(false);
    }
  };

  return (
    <aside className="update-banner" aria-label="Model update available">
      <div className="update-banner-inner">
        <span>
          New local model <strong>v{latestManifest.version}</strong> ({formatBytes(latestManifest.sizeBytes)})
        </span>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {downloading && progress ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <div className="bar-track" style={{ width: '96px' }}>
                <div
                  className="bar-fill"
                  style={{ width: `${progress.percent}%`, background: 'var(--text)' }}
                />
              </div>
              <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                {progress.percent}%
              </span>
            </div>
          ) : (
            <button
              type="button"
              className="btn btn-primary btn-xs"
              onClick={() => void handleDownload()}
            >
              <Download size={12} /> Update
            </button>
          )}
          <button
            type="button"
            className="btn btn-xs"
            onClick={handleDismiss}
            disabled={downloading}
          >
            Later
          </button>
        </div>
      </div>
    </aside>
  );
};
