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
    // Never interrupt first-time idle visitor if they haven't dismissed/installed yet unless >= 5 updates behind or >= 12h elapsed after an installed version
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
      updateSettings({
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
        title: `ONNX ${activeTier === 'standard' ? 'Standard' : 'Lite'} v${latestManifest.version} verified`,
        detail: `${formatBytes(result.sizeBytes)} · SHA-256 ${result.sha256.slice(0, 12)}…`,
      });
    } catch (err: unknown) {
      pushToast({
        tone: 'warning',
        title: 'Model update incomplete',
        detail: err instanceof Error ? err.message : 'Unable to download .onnx artifact.',
      });
    } finally {
      setDownloading(false);
    }
  };

  return (
    <aside className="update-banner" aria-label="Local ONNX model update available">
      <div className="update-banner-inner">
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <span className="instrument-label" style={{ color: 'var(--text)' }}>
            MODEL UPDATE · +{decision.updatesBehind} {decision.updatesBehind === 1 ? 'UPDATE' : 'UPDATES'}
          </span>
          <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
            {activeTier === 'standard' ? 'Standard' : 'Lite'} v{latestManifest.version} ·{' '}
            {formatBytes(latestManifest.sizeBytes)}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          {downloading && progress ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px', minWidth: '180px' }}>
              <div className="meter-track" style={{ width: '110px' }}>
                <div
                  className="meter-fill"
                  style={{ width: `${progress.percent}%`, transition: 'width 120ms linear' }}
                />
              </div>
              <span className="mono" style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
                {progress.percent}%
              </span>
            </div>
          ) : (
            <button
              type="button"
              className="btn btn-primary btn-xs"
              onClick={() => void handleDownload()}
            >
              <Download size={13} strokeWidth={1.5} /> Update now
            </button>
          )}
          <button
            type="button"
            className="btn btn-ghost btn-xs"
            onClick={handleDismiss}
            disabled={downloading}
          >
            Later (12h)
          </button>
        </div>
      </div>
    </aside>
  );
};
