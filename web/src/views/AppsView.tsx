import React, { useEffect, useState } from 'react';
import { ChevronDown, Download, ExternalLink, Globe, Smartphone } from 'lucide-react';
import { useApp } from '../context/AppContext';
import {
  fetchLatestReleases,
  GITHUB_RELEASES_URL,
  type LatestReleasesResult,
  type ReleaseChannelInfo,
} from '../lib/api';
import { formatBytes } from '../lib/forensics';

type ReleaseChannel = 'stable' | 'beta';

function formatTagLabel(tag: string | undefined): string {
  if (!tag) return '';
  return tag.startsWith('v') ? tag : `v${tag}`;
}

export const AppsView: React.FC = () => {
  const { settings } = useApp();
  const [releases, setReleases] = useState<LatestReleasesResult | null>(null);
  const [channel, setChannel] = useState<ReleaseChannel>('stable');

  useEffect(() => {
    let active = true;
    void fetchLatestReleases(settings).then((res) => {
      if (!active) return;
      setReleases(res);
      // Default to Stable if present; otherwise switch to Beta automatically
      if (!res.stable && res.beta) {
        setChannel('beta');
      } else {
        setChannel('stable');
      }
    });
    return () => {
      active = false;
    };
  }, [settings.customServerUrl, settings.customApiKey]);

  const activeRelease: ReleaseChannelInfo | null =
    channel === 'stable'
      ? releases?.stable ?? releases?.beta ?? null
      : releases?.beta ?? releases?.stable ?? null;

  const isBetaShown = Boolean(
    activeRelease && (channel === 'beta' || activeRelease.prerelease || !releases?.stable),
  );

  const fallbackUrl = activeRelease?.htmlUrl || releases?.releasesUrl || GITHUB_RELEASES_URL;
  const androidAsset = activeRelease?.androidApk ?? null;
  const chromeAsset = activeRelease?.chromeZip ?? null;
  const firefoxAsset = activeRelease?.firefoxZip ?? null;
  const tagText = formatTagLabel(activeRelease?.tag);

  return (
    <div className="page-centered">
      <div className="apps-header-row">
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <h1 className="page-title">Apps</h1>
          {tagText && (
            <span className="pill-tag">
              {isBetaShown ? `Beta ${tagText}` : tagText}
            </span>
          )}
        </div>

        <div className="segmented" role="group" aria-label="Release channel">
          <button
            type="button"
            className="segmented-btn"
            aria-pressed={channel === 'stable'}
            disabled={Boolean(releases && !releases.stable && releases.beta)}
            onClick={() => setChannel('stable')}
          >
            Stable
          </button>
          <button
            type="button"
            className="segmented-btn"
            aria-pressed={channel === 'beta'}
            disabled={Boolean(releases && !releases.beta && releases.stable)}
            onClick={() => setChannel('beta')}
          >
            Beta
          </button>
        </div>
      </div>

      <div className="group-section">
        <div className="group-list">
          {/* 1. Android APK */}
          <div className="group-row">
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: '12px', minWidth: 0, flex: '1 1 220px' }}>
              <Smartphone size={18} strokeWidth={1.75} style={{ marginTop: '3px', flexShrink: 0, color: 'var(--text-secondary)' }} />
              <div style={{ minWidth: 0 }}>
                <div className="row-title">
                  Android
                  {androidAsset?.sizeBytes ? (
                    <span className="mono" style={{ fontSize: '12px', fontWeight: 400, color: 'var(--text-muted)', marginLeft: '8px' }}>
                      {formatBytes(androidAsset.sizeBytes)}
                      {tagText ? ` · ${tagText}` : ''}
                    </span>
                  ) : null}
                </div>
                <div className="row-sub">
                  Offline camera, Share Sheet &amp; Quick Settings tile
                </div>
              </div>
            </div>

            {androidAsset ? (
              <a
                href={androidAsset.url}
                download={androidAsset.name}
                className="btn btn-primary btn-sm"
              >
                <Download size={14} /> Download APK
              </a>
            ) : (
              <a
                href={fallbackUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-primary btn-sm"
              >
                <Download size={14} /> Download APK
              </a>
            )}
          </div>

          {/* 2. Chrome / Edge / Brave */}
          <div className="group-row-stack">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', minWidth: 0 }}>
                <Globe size={18} strokeWidth={1.75} style={{ flexShrink: 0, color: 'var(--text-secondary)' }} />
                <div>
                  <div className="row-title">
                    Chrome / Edge / Brave
                    {chromeAsset?.sizeBytes ? (
                      <span className="mono" style={{ fontSize: '12px', fontWeight: 400, color: 'var(--text-muted)', marginLeft: '8px' }}>
                        {formatBytes(chromeAsset.sizeBytes)}
                      </span>
                    ) : null}
                  </div>
                </div>
              </div>

              {chromeAsset ? (
                <a
                  href={chromeAsset.url}
                  download={chromeAsset.name}
                  className="btn btn-sm"
                  style={{ background: 'var(--card)' }}
                >
                  <Download size={14} /> Download .zip
                </a>
              ) : (
                <a
                  href={fallbackUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-sm"
                  style={{ background: 'var(--card)' }}
                >
                  <Download size={14} /> Download .zip
                </a>
              )}
            </div>

            <details className="install-steps">
              <summary>
                Install steps <ChevronDown size={14} />
              </summary>
              <ol>
                <li>Unzip the downloaded file.</li>
                <li>
                  Open <span className="mono">chrome://extensions</span> and enable{' '}
                  <strong>Developer mode</strong>.
                </li>
                <li>
                  Click <strong>Load unpacked</strong> and select the unzipped folder.
                </li>
              </ol>
            </details>
          </div>

          {/* 3. Firefox */}
          <div className="group-row-stack">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', minWidth: 0 }}>
                <Globe size={18} strokeWidth={1.75} style={{ flexShrink: 0, color: 'var(--text-secondary)' }} />
                <div>
                  <div className="row-title">
                    Firefox
                    {firefoxAsset?.sizeBytes ? (
                      <span className="mono" style={{ fontSize: '12px', fontWeight: 400, color: 'var(--text-muted)', marginLeft: '8px' }}>
                        {formatBytes(firefoxAsset.sizeBytes)}
                      </span>
                    ) : null}
                  </div>
                </div>
              </div>

              {firefoxAsset ? (
                <a
                  href={firefoxAsset.url}
                  download={firefoxAsset.name}
                  className="btn btn-sm"
                  style={{ background: 'var(--card)' }}
                >
                  <Download size={14} /> Download .zip
                </a>
              ) : (
                <a
                  href={fallbackUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-sm"
                  style={{ background: 'var(--card)' }}
                >
                  <Download size={14} /> Download .zip
                </a>
              )}
            </div>

            <details className="install-steps">
              <summary>
                Install steps <ChevronDown size={14} />
              </summary>
              <ol>
                <li>
                  Open <span className="mono">about:debugging</span> and select{' '}
                  <strong>This Firefox</strong>.
                </li>
                <li>
                  Click <strong>Load Temporary Add-on</strong> and choose the downloaded{' '}
                  <span className="mono">.zip</span> (or its <span className="mono">manifest.json</span>).
                </li>
              </ol>
            </details>
          </div>
        </div>
      </div>

      <div style={{ marginTop: '20px', textAlign: 'center' }}>
        <a
          href={releases?.releasesUrl || GITHUB_RELEASES_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="quiet-link"
        >
          All releases &amp; source on GitHub <ExternalLink size={12} />
        </a>
      </div>
    </div>
  );
};
