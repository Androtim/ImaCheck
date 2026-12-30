import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Cloud,
  Copy,
  ExternalLink,
  Pause,
  Play,
} from 'lucide-react';
import type { VerdictBand } from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { requestDeepCheckVideo } from '../lib/api';
import { formatBytes, formatTimecode, MEDIA_TYPE_LABELS } from '../lib/forensics';
import type { VideoAnalysisBundle } from '../lib/videoScanner';

interface VideoInspectorProps {
  bundle: VideoAnalysisBundle;
  onNewScan: () => void;
  onSaveHistory: (verdict: VerdictBand, aiProbability: number, usedDeepCheck: boolean) => void;
  savingHistory: boolean;
  savedHistory: boolean;
}

function bandStampClass(band: VerdictBand): string {
  switch (band) {
    case 'VERIFIED_AI':
      return 'stamp stamp-verified-ai';
    case 'LIKELY_AI':
      return 'stamp stamp-likely-ai';
    case 'UNCERTAIN':
      return 'stamp stamp-uncertain';
    case 'LIKELY_REAL':
      return 'stamp stamp-likely-real';
  }
}

function bandLabel(band: VerdictBand): string {
  switch (band) {
    case 'VERIFIED_AI':
      return 'VERIFIED AI';
    case 'LIKELY_AI':
      return 'LIKELY AI';
    case 'UNCERTAIN':
      return 'UNCERTAIN';
    case 'LIKELY_REAL':
      return 'LIKELY REAL';
  }
}

function probBarColor(prob: number): string {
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

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [selectedFrameIdx, setSelectedFrameIdx] = useState(bundle.peakFrameIndex);
  const [scrubbing, setScrubbing] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<{ ts: number; prob: number } | null>(null);

  const [deepCheckBusy, setDeepCheckBusy] = useState(false);
  const [deepCheckData, setDeepCheckData] = useState<{
    aiProbability: number;
    explanation: string;
    latencyMs: number;
  } | null>(null);
  const [deepCheckNotice, setDeepCheckNotice] = useState<string | null>(null);

  const quotaRemaining = Math.max(0, settings.dailyDeepCheckLimit - settings.dailyDeepCheckUsed);

  useEffect(() => {
    setSelectedFrameIdx(bundle.peakFrameIndex);
    setDeepCheckData(null);
    setDeepCheckNotice(null);
  }, [bundle]);

  const syncSelectedFrameForTime = (t: number) => {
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

  const seekToTime = (t: number) => {
    const clamped = Math.max(0, Math.min(bundle.durationSec, t));
    if (videoRef.current) videoRef.current.currentTime = clamped;
    setCurrentTime(clamped);
    syncSelectedFrameForTime(clamped);
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  };

  const updateScrubFromPointer = (clientX: number) => {
    const rail = railRef.current;
    if (!rail) return;
    const rect = rail.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const targetSec = frac * bundle.durationSec;
    seekToTime(targetSec);
    // Find closest frame score for readout
    let closest = bundle.frames[0];
    let minD = Infinity;
    for (const f of bundle.frames) {
      const d = Math.abs(f.timestampSec - targetSec);
      if (d < minD) {
        minD = d;
        closest = f;
      }
    }
    if (closest) setHoverInfo({ ts: targetSec, prob: closest.aiProbability });
  };

  const handleRunVideoDeepCheck = async () => {
    if (!isOnline) {
      setDeepCheckNotice('Offline — Deep Check Video unavailable; keeping local keyframe analysis.');
      return;
    }
    if (quotaRemaining <= 0) {
      setDeepCheckNotice('Daily Deep Check quota reached.');
      return;
    }
    setDeepCheckBusy(true);
    setDeepCheckNotice(null);
    try {
      const resp = await requestDeepCheckVideo({
        filename: bundle.fileName,
        durationSec: bundle.durationSec,
        frames: bundle.frames.map((f) => ({
          frameIndex: f.frameIndex,
          timestampSec: f.timestampSec,
          features: f.features ?? [],
          mediaType: f.mediaType,
          localAiProbability: f.aiProbability,
        })),
        settings,
      });
      if (resp.ok && typeof resp.aiProbability === 'number') {
        setDeepCheckData({
          aiProbability: resp.aiProbability,
          explanation: resp.explanation || 'Online video keyframe head evaluated in ephemeral RAM.',
          latencyMs: resp.latencyMs ?? 0,
        });
        updateSettings({ dailyDeepCheckUsed: settings.dailyDeepCheckUsed + 1 });
        pushToast({
          tone: 'success',
          title: 'Video Deep Check complete',
          detail: 'Keyframe descriptors evaluated in RAM and discarded.',
        });
      } else {
        setDeepCheckNotice(resp.error || 'Video Deep Check endpoint unreachable — using local result.');
      }
    } finally {
      setDeepCheckBusy(false);
    }
  };

  const selectedFrame = bundle.frames[selectedFrameIdx] ?? bundle.frames[0];
  const peakFrame = bundle.frames[bundle.peakFrameIndex] ?? bundle.frames[0];
  const finalProb = deepCheckData
    ? Math.max(0, Math.min(1, deepCheckData.aiProbability * 0.7 + bundle.result.aiProbability * 0.3))
    : bundle.result.aiProbability;
  const finalBand: VerdictBand =
    finalProb >= 0.72 ? 'LIKELY_AI' : finalProb >= 0.35 ? 'UNCERTAIN' : 'LIKELY_REAL';
  const playheadPct =
    bundle.durationSec > 0 ? Math.max(0, Math.min(100, (currentTime / bundle.durationSec) * 100)) : 0;

  return (
    <div className="workbench-grid">
      {/* Left Column: Video Proofing Player + Interactive Per-Frame Forensic Timeline */}
      <div className="proofing-frame">
        <div className="proofing-bar">
          <div className="proofing-bar-left">
            <span className="proofing-filename" title={bundle.fileName}>
              {bundle.fileName}
            </span>
            <span className="proofing-dims">
              {bundle.width}×{bundle.height} · {formatBytes(bundle.byteLength)}
            </span>
          </div>
          <div className="proofing-bar-right">
            <button type="button" className="btn btn-xs" onClick={onNewScan}>
              New Scan
            </button>
          </div>
        </div>

        <div className="video-mat">
          <video
            ref={videoRef}
            src={bundle.objectUrl}
            playsInline
            onTimeUpdate={() => {
              if (!scrubbing && videoRef.current) {
                const t = videoRef.current.currentTime;
                setCurrentTime(t);
                syncSelectedFrameForTime(t);
              }
            }}
            onEnded={() => setIsPlaying(false)}
          />
        </div>

        {/* Transport Bar */}
        <div className="video-transport">
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <button type="button" className="btn btn-xs" onClick={togglePlay} aria-label={isPlaying ? 'Pause' : 'Play'}>
              {isPlaying ? <Pause size={13} strokeWidth={1.5} /> : <Play size={13} strokeWidth={1.5} />}
              {isPlaying ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => seekToTime(currentTime - 1 / 24)}
              aria-label="Step back 1 frame"
            >
              <ChevronLeft size={13} strokeWidth={1.5} /> -1f
            </button>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => seekToTime(currentTime + 1 / 24)}
              aria-label="Step forward 1 frame"
            >
              +1f <ChevronRight size={13} strokeWidth={1.5} />
            </button>
          </div>

          <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
            {formatTimecode(currentTime)} / {formatTimecode(bundle.durationSec)}
          </span>
        </div>

        {/* Interactive Per-Frame Forensic Timeline Scrubber */}
        <div className="video-scrubber-wrap">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              marginBottom: '6px',
            }}
          >
            <span className="instrument-label">PER-FRAME FORENSIC TIMELINE</span>
            <span className="mono" style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
              {hoverInfo
                ? `${formatTimecode(hoverInfo.ts)} · ${Math.round(hoverInfo.prob * 100)}% AI`
                : selectedFrame
                  ? `Frame #${String(selectedFrame.frameIndex + 1).padStart(2, '0')} @ ${formatTimecode(selectedFrame.timestampSec)} · ${Math.round(selectedFrame.aiProbability * 100)}% AI`
                  : ''}
            </span>
          </div>

          <div
            ref={railRef}
            className="scrubber-rail"
            role="slider"
            tabIndex={0}
            aria-label="Video forensic timeline scrubber"
            aria-valuemin={0}
            aria-valuemax={Number(bundle.durationSec.toFixed(1))}
            aria-valuenow={Number(currentTime.toFixed(1))}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setScrubbing(true);
              updateScrubFromPointer(e.clientX);
            }}
            onPointerMove={(e) => {
              if (scrubbing) {
                updateScrubFromPointer(e.clientX);
              } else {
                const rect = e.currentTarget.getBoundingClientRect();
                const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
                const ts = frac * bundle.durationSec;
                let closest = bundle.frames[0];
                let minD = Infinity;
                for (const f of bundle.frames) {
                  const d = Math.abs(f.timestampSec - ts);
                  if (d < minD) {
                    minD = d;
                    closest = f;
                  }
                }
                if (closest) setHoverInfo({ ts, prob: closest.aiProbability });
              }
            }}
            onPointerUp={() => setScrubbing(false)}
            onPointerCancel={() => setScrubbing(false)}
            onPointerLeave={() => {
              if (!scrubbing) setHoverInfo(null);
            }}
            onKeyDown={(e) => {
              if (e.key === 'ArrowRight') {
                e.preventDefault();
                seekToTime(currentTime + bundle.durationSec / 16);
              } else if (e.key === 'ArrowLeft') {
                e.preventDefault();
                seekToTime(currentTime - bundle.durationSec / 16);
              }
            }}
          >
            {/* Suspicious segment highlight bands */}
            {bundle.result.suspiciousSegments.map((seg, idx) => {
              const leftPct = (seg.startSec / Math.max(0.1, bundle.durationSec)) * 100;
              const widthPct = Math.max(
                2,
                ((seg.endSec - seg.startSec) / Math.max(0.1, bundle.durationSec)) * 100,
              );
              return (
                <div
                  key={idx}
                  style={{
                    position: 'absolute',
                    left: `${leftPct}%`,
                    width: `${widthPct}%`,
                    top: 0,
                    bottom: 0,
                    background: 'var(--verdict-ai-bg)',
                    pointerEvents: 'none',
                  }}
                />
              );
            })}

            {/* Per-frame vertical probability ticks */}
            {bundle.frames.map((frame) => {
              const leftPct =
                bundle.durationSec > 0 ? (frame.timestampSec / bundle.durationSec) * 100 : 50;
              const heightPx = Math.max(6, Math.round(frame.aiProbability * 34));
              return (
                <span
                  key={frame.frameIndex}
                  className="scrubber-tick"
                  style={{
                    left: `${leftPct}%`,
                    height: `${heightPx}px`,
                    background: probBarColor(frame.aiProbability),
                  }}
                />
              );
            })}

            {/* Active playhead */}
            <span className="scrubber-playhead" style={{ left: `${playheadPct}%` }} />
          </div>

          {/* Keyframe Filmstrip */}
          <div className="filmstrip" role="list" aria-label="Sampled keyframes">
            {bundle.frames.map((frame, idx) => (
              <button
                key={frame.frameIndex}
                type="button"
                role="listitem"
                className={`filmstrip-item ${selectedFrameIdx === idx ? 'active' : ''}`}
                onClick={() => seekToTime(frame.timestampSec)}
                title={`Jump to ${formatTimecode(frame.timestampSec)} (${Math.round(frame.aiProbability * 100)}% AI)`}
              >
                {frame.thumbnailDataUrl && (
                  <img
                    src={frame.thumbnailDataUrl}
                    alt={`Keyframe ${idx + 1} at ${formatTimecode(frame.timestampSec)}`}
                  />
                )}
                <div className="filmstrip-caption">
                  <span>{formatTimecode(frame.timestampSec)}</span>
                  <span>{Math.round(frame.aiProbability * 100)}%</span>
                </div>
                <div
                  className="filmstrip-bar"
                  style={{ background: probBarColor(frame.aiProbability) }}
                />
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Right Column: Video Forensic Dossier */}
      <aside className="dossier" aria-label="Video Forensic Dossier">
        {/* Row 01: Aggregate Video Verdict */}
        <div className={`dossier-row verdict-band ${finalBand}`}>
          <div className="verdict-top">
            <span className={bandStampClass(finalBand)}>{bandLabel(finalBand)}</span>
            <div className="verdict-score-block">
              <div className={`verdict-score ${finalBand}`}>
                {finalBand === 'LIKELY_REAL'
                  ? `${Math.round((1 - finalProb) * 100)}%`
                  : `${Math.round(finalProb * 100)}%`}
              </div>
              <span className="verdict-score-sub">
                {finalBand === 'LIKELY_REAL' ? 'Real likelihood' : 'Aggregate AI likelihood'}
              </span>
            </div>
          </div>
          <p className="verdict-summary">
            Peak <span className="mono">{Math.round((peakFrame?.aiProbability ?? 0) * 100)}%</span> at{' '}
            <span className="mono">{formatTimecode(peakFrame?.timestampSec ?? 0)}</span> · Median{' '}
            <span className="mono">{Math.round(bundle.medianAiProbability * 100)}%</span> ·{' '}
            <span className="mono">
              {bundle.flaggedCount} of {bundle.frames.length}
            </span>{' '}
            keyframes flagged.
          </p>
        </div>

        {/* Selected Frame Live Readout */}
        {selectedFrame && (
          <div className="dossier-row">
            <div className="dossier-row-head">
              <span className="instrument-label">SELECTED KEYFRAME</span>
              <span className="mono" style={{ fontSize: '12px', color: 'var(--text)' }}>
                #{String(selectedFrame.frameIndex + 1).padStart(2, '0')} @{' '}
                {formatTimecode(selectedFrame.timestampSec)}
              </span>
            </div>
            <div className="meter-row">
              <div className="meter-head">
                <span>{selectedFrame.engineLabel}</span>
                <span className="mono">
                  {Math.round(selectedFrame.aiProbability * 100)}% AI · {selectedFrame.latencyMs} ms
                </span>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{
                    width: `${Math.max(3, Math.round(selectedFrame.aiProbability * 100))}%`,
                    background: probBarColor(selectedFrame.aiProbability),
                  }}
                />
              </div>
            </div>
          </div>
        )}

        {/* Row 02: Container Provenance */}
        <div className="dossier-row">
          <div className="dossier-row-head">
            <span className="instrument-label">01 · CONTAINER PROVENANCE</span>
            <span className="mono" style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
              {bundle.provenance.hasC2pa ? 'Present' : 'Absent'}
            </span>
          </div>
          <p style={{ margin: 0, fontSize: '13px', color: 'var(--text-secondary)' }}>
            {bundle.provenance.hasC2pa
              ? bundle.provenance.summary
              : 'No embedded C2PA manifest found in container header. Video re-encoding routinely strips provenance boxes.'}
          </p>
          <details className="l3-disclosure">
            <summary>Inspect container hash &amp; temporal summary</summary>
            <div className="l3-body">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)', wordBreak: 'break-all' }}>
                  SHA-256: {bundle.sha256}
                </span>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => {
                    void navigator.clipboard?.writeText(bundle.sha256);
                    pushToast({ tone: 'info', title: 'SHA-256 copied' });
                  }}
                >
                  <Copy size={12} strokeWidth={1.5} /> Copy
                </button>
              </div>
              <p style={{ margin: 0, color: 'var(--text-secondary)' }}>{bundle.result.summary}</p>
            </div>
          </details>
        </div>

        {/* Row 03: Neural Forensics */}
        <div className="dossier-row">
          <div className="dossier-row-head">
            <span className="instrument-label">02 · NEURAL ANALYSIS</span>
            <span className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
              {bundle.durationMs} ms total
            </span>
          </div>

          <div className="meter-row">
            <div className="meter-head">
              <span>{bundle.engineLabel}</span>
              <span className="mono">{Math.round(bundle.result.aiProbability * 100)}% AI</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{ width: `${Math.max(3, Math.round(bundle.result.aiProbability * 100))}%` }}
              />
            </div>
          </div>

          <div className="meter-row">
            <div className="meter-head">
              <span>Online Video Deep Check</span>
              <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                {deepCheckData
                  ? `${Math.round(deepCheckData.aiProbability * 100)}% AI · ${deepCheckData.latencyMs} ms`
                  : 'Not run — local keyframes only'}
              </span>
            </div>
            {deepCheckData && (
              <>
                <div className="meter-track">
                  <div
                    className="meter-fill"
                    style={{
                      width: `${Math.max(3, Math.round(deepCheckData.aiProbability * 100))}%`,
                    }}
                  />
                </div>
                <p style={{ margin: '4px 0 0', fontSize: '12px', color: 'var(--text-secondary)' }}>
                  {deepCheckData.explanation}
                </p>
              </>
            )}
          </div>
        </div>

        {/* Row 04: Media Classification & Caveat */}
        <div className="dossier-row">
          <div className="dossier-row-head">
            <span className="instrument-label">03 · MEDIA CLASSIFICATION &amp; LIMITATIONS</span>
            <span className="stamp stamp-neutral">
              Video · {MEDIA_TYPE_LABELS[bundle.result.dominantMediaType]}
            </span>
          </div>
          <p style={{ margin: 0, fontSize: '13px', color: 'var(--text-secondary)' }}>
            Temporal compression (H.264/VP9/AV1) and motion blur attenuate frame-level forensic
            traces; treat keyframe scores as probabilistic indicators rather than proof.
          </p>
        </div>

        {/* Row 05: Actions */}
        <div className="dossier-row">
          {deepCheckNotice && (
            <div className="notice-bar warning" style={{ marginBottom: '10px' }}>
              <span>{deepCheckNotice}</span>
            </div>
          )}

          {settings.localOnlyLocked && (
            <p className="mono" style={{ margin: '0 0 10px', fontSize: '11.5px', color: 'var(--text-muted)' }}>
              Disabled by Local Only policy (adjust in Settings).
            </p>
          )}

          <div className="dossier-actions-primary">
            <button
              type="button"
              className={deepCheckData ? 'btn' : 'btn btn-primary'}
              disabled={
                Boolean(deepCheckData) ||
                deepCheckBusy ||
                !isOnline ||
                settings.localOnlyLocked
              }
              aria-disabled={
                Boolean(deepCheckData) ||
                deepCheckBusy ||
                !isOnline ||
                settings.localOnlyLocked
              }
              onClick={() => void handleRunVideoDeepCheck()}
              title={
                settings.localOnlyLocked
                  ? 'Disabled by Local Only policy'
                  : !isOnline
                    ? 'Reconnect to run online Deep Check'
                    : undefined
              }
            >
              {deepCheckData ? (
                <>
                  <Check size={14} strokeWidth={1.5} /> Deep Check Complete
                </>
              ) : (
                <>
                  <Cloud size={14} strokeWidth={1.5} />
                  {deepCheckBusy
                    ? 'Analyzing keyframes…'
                    : `Deep Check Video (${quotaRemaining}/${settings.dailyDeepCheckLimit})`}
                </>
              )}
            </button>

            <a
              href="https://synthid.com"
              target="_blank"
              rel="noopener noreferrer"
              className="btn"
            >
              Check on synthid.com <ExternalLink size={13} strokeWidth={1.5} />
            </a>
          </div>

          <div className="dossier-actions-secondary">
            <button
              type="button"
              className="text-action-btn"
              disabled={savingHistory || savedHistory}
              onClick={() => onSaveHistory(finalBand, finalProb, Boolean(deepCheckData))}
            >
              {savedHistory ? 'Saved to History' : savingHistory ? 'Saving…' : 'Save to History'}
            </button>
          </div>
        </div>
      </aside>
    </div>
  );
};
