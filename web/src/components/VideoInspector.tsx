import React, { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, ExternalLink, X } from 'lucide-react';
import type { VerdictBand } from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { requestDeepCheckVideo } from '../lib/api';
import { formatTimecode, MEDIA_TYPE_LABELS } from '../lib/forensics';
import type { VideoAnalysisBundle, VideoTemporalConsistency } from '../lib/videoScanner';

interface VideoInspectorProps {
  bundle: VideoAnalysisBundle;
  onNewScan: () => void;
  onSaveHistory: (verdict: VerdictBand, aiProbability: number, usedDeepCheck: boolean) => void;
  savingHistory: boolean;
  savedHistory: boolean;
}

function formatShortTimestamp(sec: number | undefined): string {
  if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) return '0:00';
  const mins = Math.floor(sec / 60);
  const secs = Math.floor(sec % 60);
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

function formatTemporalStatus(
  tc: VideoTemporalConsistency,
  frameCount: number,
): { text: string; tone: '' | 'real' | 'uncertain' | 'ai' } {
  const ts = formatShortTimestamp(tc.maxJumpTimestampSec);
  const flag = (tc.flag || '').toLowerCase();
  if (flag === 'splice_suspected' || flag === 'splice') {
    return {
      text: tc.summary || `Splice suspected around ${ts}`,
      tone: 'ai',
    };
  }
  if (flag === 'inter_frame_flicker' || flag === 'flicker' || flag === 'inconsistent') {
    return {
      text: tc.summary || `Inter-frame flicker detected at ${ts}`,
      tone: 'uncertain',
    };
  }
  return {
    text: tc.summary || `Consistent across ${frameCount} frames`,
    tone: 'real',
  };
}

function humanBand(band: VerdictBand): string {
  switch (band) {
    case 'VERIFIED_AI':
      return 'AI Generated';
    case 'LIKELY_AI':
      return 'Likely AI';
    case 'UNCERTAIN':
      return 'Uncertain';
    case 'LIKELY_REAL':
      return 'Likely Real';
  }
}

function probColor(prob: number): string {
  if (prob >= 0.72) return 'var(--verdict-ai)';
  if (prob >= 0.35) return 'var(--verdict-uncertain)';
  return 'var(--verdict-real)';
}

export const VideoInspector: React.FC<VideoInspectorProps> = ({
  bundle,
  onNewScan,
  onSaveHistory,
  savingHistory,
  savedHistory,
}) => {
  const { settings, updateSettings, isOnline, pushToast } = useApp();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const railRef = useRef<HTMLDivElement | null>(null);

  const [currentTime, setCurrentTime] = useState(0);
  const [selectedFrameIdx, setSelectedFrameIdx] = useState(bundle.peakFrameIndex);
  const [scrubbing, setScrubbing] = useState(false);

  const [deepCheckBusy, setDeepCheckBusy] = useState(false);
  const [deepCheckData, setDeepCheckData] = useState<{
    aiProbability: number;
    latencyMs: number;
    engineLabel?: string;
    temporalConsistency?: VideoTemporalConsistency;
  } | null>(null);

  const quotaRemaining = Math.max(0, settings.dailyDeepCheckLimit - settings.dailyDeepCheckUsed);

  useEffect(() => {
    setSelectedFrameIdx(bundle.peakFrameIndex);
    setDeepCheckData(null);
  }, [bundle]);

  const syncSelectedFrame = (t: number) => {
    let bestIdx = 0;
    let bestDist = Infinity;
    bundle.frames.forEach((f, idx) => {
      const d = Math.abs(f.timestampSec - t);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = idx;
      }
    });
    setSelectedFrameIdx(bestIdx);
  };

  const seekTo = (t: number) => {
    const clamped = Math.max(0, Math.min(bundle.durationSec, t));
    if (videoRef.current) videoRef.current.currentTime = clamped;
    setCurrentTime(clamped);
    syncSelectedFrame(clamped);
  };

  const scrubFromClientX = (clientX: number) => {
    const rail = railRef.current;
    if (!rail) return;
    const rect = rail.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    seekTo(frac * bundle.durationSec);
  };

  const handleRunVideoDeepCheck = async () => {
    if (!isOnline || settings.localOnlyLocked || deepCheckData || deepCheckBusy) return;
    if (quotaRemaining <= 0) {
      pushToast({ tone: 'warning', title: 'Daily Deep Check limit reached' });
      return;
    }
    setDeepCheckBusy(true);
    try {
      const resp = await requestDeepCheckVideo({
        filename: bundle.fileName,
        durationSec: bundle.durationSec,
        frames: bundle.frames.map((f) => ({
          frameIndex: f.frameIndex,
          timestampSec: f.timestampSec,
          features: f.features ?? [],
          embedding: f.embedding,
          mediaType: f.mediaType,
          localAiProbability: f.aiProbability,
        })),
        settings,
      });
      if (resp.ok && typeof resp.aiProbability === 'number') {
        setDeepCheckData({
          aiProbability: resp.aiProbability,
          latencyMs: resp.latencyMs ?? 0,
          engineLabel: resp.engineLabel,
          temporalConsistency: resp.temporalConsistency,
        });
        updateSettings({ dailyDeepCheckUsed: settings.dailyDeepCheckUsed + 1 });
      } else {
        pushToast({
          tone: 'warning',
          title: 'Deep Check unavailable',
          detail: resp.error || 'Using local result.',
        });
      }
    } finally {
      setDeepCheckBusy(false);
    }
  };

  const peakFrame = bundle.frames[bundle.peakFrameIndex] ?? bundle.frames[0];
  const selectedFrame = bundle.frames[selectedFrameIdx] ?? bundle.frames[0];
  const finalProb = deepCheckData
    ? Math.max(0, Math.min(1, deepCheckData.aiProbability * 0.7 + bundle.result.aiProbability * 0.3))
    : bundle.result.aiProbability;
  const finalBand: VerdictBand =
    finalProb >= 0.72 ? 'LIKELY_AI' : finalProb >= 0.35 ? 'UNCERTAIN' : 'LIKELY_REAL';
  const playheadPct =
    bundle.durationSec > 0 ? Math.max(0, Math.min(100, (currentTime / bundle.durationSec) * 100)) : 0;

  return (
    <div className="result-shell">
      <div className="result-grid">
        <div>
          <div className="media-stage media-stage-video">
            <video
              ref={videoRef}
              src={bundle.objectUrl}
              controls
              playsInline
              onTimeUpdate={() => {
                if (!scrubbing && videoRef.current) {
                  const t = videoRef.current.currentTime;
                  setCurrentTime(t);
                  syncSelectedFrame(t);
                }
              }}
            />
            <button
              type="button"
              className="floating-pill floating-close"
              onClick={onNewScan}
              aria-label="Check another"
            >
              <X size={14} /> New
            </button>
          </div>

          {/* Slim Interactive Color-Coded Scrubber */}
          <div className="video-scrubber-box">
            <div
              ref={railRef}
              className="video-scrubber-rail"
              role="slider"
              tabIndex={0}
              aria-label="Video timeline"
              aria-valuemin={0}
              aria-valuemax={Number(bundle.durationSec.toFixed(1))}
              aria-valuenow={Number(currentTime.toFixed(1))}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                setScrubbing(true);
                scrubFromClientX(e.clientX);
              }}
              onPointerMove={(e) => {
                if (scrubbing) scrubFromClientX(e.clientX);
              }}
              onPointerUp={() => setScrubbing(false)}
              onPointerCancel={() => setScrubbing(false)}
            >
              {bundle.frames.map((frame) => {
                const leftPct =
                  bundle.durationSec > 0 ? (frame.timestampSec / bundle.durationSec) * 100 : 50;
                const heightPx = Math.max(6, Math.round(frame.aiProbability * 26));
                return (
                  <span
                    key={frame.frameIndex}
                    className="video-tick"
                    style={{
                      left: `${leftPct}%`,
                      height: `${heightPx}px`,
                      background: probColor(frame.aiProbability),
                    }}
                  />
                );
              })}
              <span className="video-playhead" style={{ left: `${playheadPct}%` }} />
            </div>

            <div className="video-strip">
              {bundle.frames.map((frame, idx) => (
                <button
                  key={frame.frameIndex}
                  type="button"
                  className={`video-thumb-btn ${selectedFrameIdx === idx ? 'active' : ''}`}
                  onClick={() => seekTo(frame.timestampSec)}
                  title={`${formatTimecode(frame.timestampSec)} · ${Math.round(frame.aiProbability * 100)}% AI`}
                >
                  {frame.thumbnailDataUrl && (
                    <img src={frame.thumbnailDataUrl} alt={`Frame at ${formatTimecode(frame.timestampSec)}`} />
                  )}
                  <span
                    className="video-thumb-dot"
                    style={{ background: probColor(frame.aiProbability) }}
                  />
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Clean Uncluttered Verdict Column */}
        <div className="verdict-column">
          <h1 className={`verdict-heading ${finalBand}`}>{humanBand(finalBand)}</h1>

          <div className="verdict-stat-block">
            <span className="verdict-stat-text">
              {finalBand === 'LIKELY_REAL'
                ? `${Math.round((1 - finalProb) * 100)}% real`
                : `${Math.round(finalProb * 100)}% AI`}
            </span>
            <div className="bar-track">
              <div
                className={`bar-fill ${finalBand}`}
                style={{
                  width: `${Math.max(4, Math.round((finalBand === 'LIKELY_REAL' ? 1 - finalProb : finalProb) * 100))}%`,
                }}
              />
            </div>
          </div>

          <p className="verdict-caption">
            Peak {Math.round((peakFrame?.aiProbability ?? 0) * 100)}% at{' '}
            {formatTimecode(peakFrame?.timestampSec ?? 0)} ({bundle.frames.length} frames)
          </p>

          <div className="verdict-actions">
            <button
              type="button"
              className={deepCheckData ? 'btn' : 'btn btn-primary'}
              disabled={
                Boolean(deepCheckData) ||
                deepCheckBusy ||
                !isOnline ||
                settings.localOnlyLocked
              }
              onClick={() => void handleRunVideoDeepCheck()}
            >
              {deepCheckData ? (
                <>
                  <Check size={15} /> Deep checked
                </>
              ) : deepCheckBusy ? (
                'Checking…'
              ) : (
                'Deep Check'
              )}
            </button>

            <button type="button" className="btn" onClick={onNewScan}>
              Check another
            </button>
          </div>

          {settings.localOnlyLocked && (
            <span style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
              Deep Check off in Settings
            </span>
          )}

          <details className="details-drawer">
            <summary>
              Details <ChevronDown size={15} />
            </summary>
            <div className="details-content">
              <dl className="details-kv">
                <dt>Selected</dt>
                <dd className="mono">
                  {selectedFrame
                    ? `${formatTimecode(selectedFrame.timestampSec)} · ${Math.round(selectedFrame.aiProbability * 100)}% AI`
                    : '—'}
                </dd>

                {(() => {
                  const tc = deepCheckData?.temporalConsistency ?? bundle.temporalConsistency;
                  if (!tc) return null;
                  const formatted = formatTemporalStatus(tc, bundle.frames.length);
                  return (
                    <>
                      <dt>Temporal</dt>
                      <dd>
                        <span className={`pill-tag ${formatted.tone}`}>{formatted.text}</span>
                      </dd>
                    </>
                  );
                })()}

                {(bundle.provenance.c2paSignatureStatus === 'signed_structure_present' ||
                  bundle.provenance.c2paSignatureStatus === 'unsigned_claim_only') && (
                  <>
                    <dt>C2PA</dt>
                    <dd>
                      {bundle.provenance.c2paSignatureStatus === 'signed_structure_present' ? (
                        <span className="pill-tag real">
                          COSE_Sign1 + X.509 structure verified
                        </span>
                      ) : (
                        <span className="pill-tag uncertain">
                          Unsigned/bare text claim ignored (not cryptographic proof)
                        </span>
                      )}
                    </dd>
                  </>
                )}

                <dt>Engine</dt>
                <dd>{deepCheckData?.engineLabel ?? bundle.engineLabel}</dd>

                <dt>Local model</dt>
                <dd>
                  {bundle.engineLabel} ({Math.round(bundle.result.aiProbability * 100)}% AI)
                </dd>
                <dt>Deep Check</dt>
                <dd>
                  {deepCheckData
                    ? `${Math.round(deepCheckData.aiProbability * 100)}% AI`
                    : 'Not run'}
                </dd>
                <dt>Type</dt>
                <dd>Video · {MEDIA_TYPE_LABELS[bundle.result.dominantMediaType]}</dd>
                <dt>SHA-256</dt>
                <dd className="mono" style={{ fontSize: '11.5px' }}>
                  {bundle.sha256.slice(0, 24)}…
                </dd>
              </dl>

              <div className="details-links">
                <a
                  href="https://synthid.com"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="quiet-link"
                >
                  Check on synthid.com <ExternalLink size={12} />
                </a>
                <button
                  type="button"
                  className="quiet-link"
                  disabled={savingHistory || savedHistory}
                  onClick={() => onSaveHistory(finalBand, finalProb, Boolean(deepCheckData))}
                >
                  {savedHistory ? 'Saved' : 'Save'}
                </button>
              </div>

              <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                Probabilistic estimate, not legal proof.
              </span>
            </div>
          </details>
        </div>
      </div>
    </div>
  );
};
