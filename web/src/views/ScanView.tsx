import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookmarkCheck,
  BookmarkPlus,
  Camera,
  CheckCircle2,
  ChevronDown,
  ClipboardPaste,
  Cloud,
  Cpu,
  ExternalLink,
  FileSearch,
  Flag,
  History,
  Info,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  WifiOff,
} from 'lucide-react';
import {
  addDoc,
  collection,
  deleteDoc,
  doc,
  limit,
  onSnapshot,
  orderBy,
  query,
  where,
  type Unsubscribe,
} from 'firebase/firestore';
import {
  combineVerdict,
  shouldEscalateToDeepCheck,
  type CombinedVerdict,
  type DeepCheckResult,
  type MediaType,
  type VerdictBand,
} from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { CameraScanner } from '../components/CameraScanner';
import { requestDeepCheck } from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import {
  analyzeImageLocally,
  formatBytes,
  MEDIA_TYPE_LABELS,
  type LocalAnalysisBundle,
} from '../lib/forensics';

interface SavedScanItem {
  id: string;
  ownerId: string;
  verdict: VerdictBand;
  aiProbability: number;
  mediaType: MediaType;
  provenanceSummary?: string;
  usedDeepCheck: boolean;
  createdAt: string;
}

function verdictPillLabel(verdict: CombinedVerdict): string {
  const pct = Math.round(verdict.aiProbability * 100);
  switch (verdict.band) {
    case 'VERIFIED_AI':
      return 'Verified AI';
    case 'LIKELY_AI':
      return `Likely AI (${pct}%)`;
    case 'UNCERTAIN':
      return `Uncertain (${pct}%)`;
    case 'LIKELY_REAL':
      return `Likely Real (${100 - pct}%)`;
  }
}

function verdictToneColor(band: VerdictBand): string {
  switch (band) {
    case 'VERIFIED_AI':
      return 'var(--verdict-verified-ai)';
    case 'LIKELY_AI':
      return 'var(--verdict-likely-ai)';
    case 'UNCERTAIN':
      return 'var(--verdict-uncertain)';
    case 'LIKELY_REAL':
      return 'var(--verdict-likely-real)';
  }
}

export const ScanView: React.FC = () => {
  const {
    user,
    settings,
    updateSettings,
    isOnline,
    triggerGoogleSignIn,
    openContributeWithDraft,
    pushToast,
  } = useApp();

  const [inputMode, setInputMode] = useState<'upload' | 'camera'>('upload');
  const [dragging, setDragging] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<LocalAnalysisBundle | null>(null);
  const [deepCheckResult, setDeepCheckResult] = useState<DeepCheckResult | null>(null);
  const [deepCheckBusy, setDeepCheckBusy] = useState(false);
  const [deepCheckNotice, setDeepCheckNotice] = useState<string | null>(null);
  const [savingHistory, setSavingHistory] = useState(false);
  const [savedCurrentScan, setSavedCurrentScan] = useState(false);
  const [history, setHistory] = useState<SavedScanItem[]>([]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const effectiveVerdict: CombinedVerdict | null = analysis
    ? deepCheckResult
      ? combineVerdict(analysis.provenance, analysis.localMl, deepCheckResult)
      : analysis.verdict
    : null;

  const quotaRemaining = Math.max(
    0,
    settings.dailyDeepCheckLimit - settings.dailyDeepCheckUsed,
  );

  // Scoped realtime scanHistory listener when authenticated
  useEffect(() => {
    let unsub: Unsubscribe | null = null;
    if (!user) {
      setHistory([]);
      return;
    }
    const q = query(
      collection(db, 'scanHistory'),
      where('ownerId', '==', user.uid),
      orderBy('createdAt', 'desc'),
      limit(12),
    );
    unsub = onSnapshot(
      q,
      (snap) => {
        const items: SavedScanItem[] = snap.docs.map((d) => ({
          id: d.id,
          ...(d.data() as Omit<SavedScanItem, 'id'>),
        }));
        setHistory(items);
      },
      (err) => {
        try {
          handleFirestoreError(err, OperationType.LIST, 'scanHistory');
        } catch {
          // Structured error logged
        }
      },
    );
    return () => {
      unsub?.();
    };
  }, [user]);

  const executeDeepCheck = useCallback(
    async (bundle: LocalAnalysisBundle, isAutomatic: boolean) => {
      if (!isOnline) {
        setDeepCheckNotice(
          'Offline mode active — Deep Check unavailable, displaying calibrated local on-device result.',
        );
        return;
      }
      if (quotaRemaining <= 0) {
        setDeepCheckNotice('Daily Deep Check quota reached — displaying local on-device result.');
        return;
      }
      setDeepCheckBusy(true);
      setDeepCheckNotice(null);
      try {
        const resp = await requestDeepCheck({
          strippedBytes: bundle.strippedBytes,
          sha256: bundle.sha256,
          width: bundle.width,
          height: bundle.height,
          mediaType: bundle.verdict.mediaType,
          localScore: bundle.localMl.aiProbability,
          embedding: bundle.embedding,
          sourceMode: bundle.sourceMode,
          filename: bundle.fileName,
          settings,
        });
        if (resp.ok && resp.result) {
          setDeepCheckResult(resp.result);
          updateSettings({ dailyDeepCheckUsed: settings.dailyDeepCheckUsed + 1 });
          if (!isAutomatic) {
            pushToast({
              tone: 'success',
              title: 'Deep Check completed',
              detail: 'Image processed ephemerally in RAM and discarded immediately.',
            });
          }
        } else {
          setDeepCheckNotice(
            resp.error ||
              'Deep Check server unreachable — automatically fell back to on-device verdict.',
          );
          if (!isAutomatic) {
            pushToast({
              tone: 'warning',
              title: 'Offline fallback active',
              detail: resp.error || 'Using local on-device forensic score.',
            });
          }
        }
      } finally {
        setDeepCheckBusy(false);
      }
    },
    [isOnline, pushToast, quotaRemaining, settings, updateSettings],
  );

  const runLocalScan = useCallback(
    async (
      bytes: Uint8Array,
      fileName: string,
      mimeType: string,
      sourceMode: 'upload' | 'camera',
      hintPhotoOfScreen = false,
    ) => {
      setAnalyzing(true);
      setDeepCheckResult(null);
      setDeepCheckNotice(null);
      setSavedCurrentScan(false);
      try {
        const bundle = await analyzeImageLocally({
          bytes,
          fileName,
          mimeType,
          sourceMode,
          modelTier: settings.modelTier,
          modelVersion: settings.installedModelVersion || '1.0.0-local',
          hintPhotoOfScreen,
        });
        setAnalysis(bundle);
        setInputMode('upload');

        // Honor escalation mode (local_first / auto_uncertain / auto_always) with offline fallback
        const esc = shouldEscalateToDeepCheck(
          settings.deepCheckMode,
          bundle.verdict,
          isOnline,
          quotaRemaining,
        );
        if (esc.shouldEscalate) {
          void executeDeepCheck(bundle, true);
        } else if (
          settings.deepCheckMode !== 'local_first' &&
          (esc.reason === 'offline_fallback' || esc.reason === 'quota_exhausted_fallback')
        ) {
          setDeepCheckNotice(
            esc.reason === 'offline_fallback'
              ? 'Offline — automatically fell back to local on-device analysis.'
              : 'Daily Deep Check quota reached — using local on-device analysis.',
          );
        }
      } catch (err: unknown) {
        pushToast({
          tone: 'danger',
          title: 'Could not analyze image',
          detail: err instanceof Error ? err.message : 'Please select a valid JPEG, PNG, or WebP.',
        });
      } finally {
        setAnalyzing(false);
      }
    },
    [
      executeDeepCheck,
      isOnline,
      pushToast,
      quotaRemaining,
      settings.deepCheckMode,
      settings.installedModelVersion,
      settings.modelTier,
    ],
  );

  const handleFileObject = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/')) {
        pushToast({
          tone: 'warning',
          title: 'Unsupported file type',
          detail: 'Choose a JPEG, PNG, or WebP image file.',
        });
        return;
      }
      if (file.size > 25 * 1024 * 1024) {
        pushToast({
          tone: 'warning',
          title: 'File exceeds 25 MB limit',
          detail: 'Please choose a smaller image.',
        });
        return;
      }
      const bytes = new Uint8Array(await file.arrayBuffer());
      await runLocalScan(bytes, file.name || 'pasted-image.png', file.type, 'upload');
    },
    [pushToast, runLocalScan],
  );

  // Global clipboard paste listener for instant Ctrl+V / Cmd+V scanning
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            void handleFileObject(file);
            return;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [handleFileObject]);

  const handleSaveScanHistory = async () => {
    if (!effectiveVerdict || !analysis) return;
    setSavingHistory(true);
    try {
      let currentUser = user;
      if (!currentUser) {
        currentUser = await triggerGoogleSignIn();
        if (!currentUser) return;
      }
      const record = {
        ownerId: currentUser.uid,
        verdict: effectiveVerdict.band,
        aiProbability: Number(effectiveVerdict.aiProbability.toFixed(4)),
        mediaType: effectiveVerdict.mediaType,
        provenanceSummary: (effectiveVerdict.provenance.summary || 'No provenance signals').slice(
          0,
          1000,
        ),
        usedDeepCheck: effectiveVerdict.usedDeepCheck,
        createdAt: new Date().toISOString(),
      };
      try {
        await addDoc(collection(db, 'scanHistory'), record);
        setSavedCurrentScan(true);
        pushToast({
          tone: 'success',
          title: 'Saved to scan history',
          detail: 'Only verdict summary metadata was saved — no raw image uploaded.',
        });
      } catch (err: unknown) {
        handleFirestoreError(err, OperationType.CREATE, 'scanHistory');
      }
    } catch {
      pushToast({
        tone: 'warning',
        title: 'Could not save scan history',
        detail: 'Check your connection or sign-in status and try again.',
      });
    } finally {
      setSavingHistory(false);
    }
  };

  const handleDeleteHistoryItem = async (id: string) => {
    try {
      await deleteDoc(doc(db, 'scanHistory', id));
      pushToast({ tone: 'info', title: 'Scan history entry removed' });
    } catch (err: unknown) {
      try {
        handleFirestoreError(err, OperationType.DELETE, `scanHistory/${id}`);
      } catch {
        pushToast({ tone: 'warning', title: 'Unable to delete history entry' });
      }
    }
  };

  const handleReportContribute = () => {
    if (!analysis || !effectiveVerdict) return;
    openContributeWithDraft({
      fileName: analysis.fileName,
      mimeType: analysis.mimeType,
      rawBytes: analysis.rawBytes,
      suggestedMediaType: effectiveVerdict.mediaType,
      sourceMode: analysis.sourceMode,
      suggestedLabel:
        effectiveVerdict.band === 'VERIFIED_AI' || effectiveVerdict.band === 'LIKELY_AI'
          ? 'ai'
          : effectiveVerdict.band === 'LIKELY_REAL'
            ? 'real'
            : undefined,
      generatorHint: analysis.provenance.generators[0],
    });
  };

  const modeLabel =
    settings.deepCheckMode === 'local_first'
      ? 'Local-first'
      : settings.deepCheckMode === 'auto_uncertain'
        ? 'Auto Uncertain'
        : 'Always Deep Check';

  return (
    <div style={{ display: 'grid', gap: '1.35rem' }}>
      <header className="section-header" style={{ marginBottom: 0 }}>
        <div>
          <h1 className="section-title">On-Device Authenticity Inspector</h1>
          <p className="section-subtitle">
            Drop, paste, or point your camera at any image. Provenance and forensic pixel analysis
            run 100% locally in your browser with zero silent uploads.
          </p>
        </div>

        <div className="mode-switch" role="group" aria-label="Scanner input mode">
          <button
            type="button"
            aria-pressed={inputMode === 'upload'}
            onClick={() => setInputMode('upload')}
          >
            <Upload size={15} /> Upload / Paste
          </button>
          <button
            type="button"
            aria-pressed={inputMode === 'camera'}
            onClick={() => setInputMode('camera')}
          >
            <Camera size={15} /> Live Camera
          </button>
        </div>
      </header>

      <div className="scanner-grid">
        {/* Left column: Input / Camera / Image Stage */}
        <section className="card" aria-label="Image input">
          {inputMode === 'camera' ? (
            <CameraScanner
              onCaptureAnalyzed={(bytes, name, hintScreen) => {
                void runLocalScan(bytes, name, 'image/jpeg', 'camera', hintScreen);
              }}
            />
          ) : (
            <div style={{ display: 'grid', gap: '1rem' }}>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/avif"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleFileObject(file);
                  e.target.value = '';
                }}
              />

              {analysis ? (
                <>
                  <div className="image-stage">
                    <img src={analysis.previewDataUrl} alt={`Analyzed preview: ${analysis.fileName}`} />
                  </div>
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '0.65rem',
                      fontSize: '0.82rem',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
                      <span className="badge mono">
                        {analysis.width} × {analysis.height}
                      </span>
                      <span className="badge mono">{formatBytes(analysis.byteLength)}</span>
                      <span className="badge mono">{analysis.provenance.format.toUpperCase()}</span>
                      <span className="badge">
                        <Cpu size={12} /> {analysis.durationMs} ms local
                      </span>
                    </div>
                    <div style={{ display: 'flex', gap: '0.45rem' }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <Upload size={14} /> New Image
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => setInputMode('camera')}
                      >
                        <Camera size={14} /> Camera
                      </button>
                    </div>
                  </div>
                </>
              ) : (
                <div
                  className={`dropzone ${dragging ? 'dragging' : ''}`}
                  role="button"
                  tabIndex={0}
                  aria-label="Upload or drop an image to inspect locally"
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    const file = e.dataTransfer.files?.[0];
                    if (file) void handleFileObject(file);
                  }}
                >
                  <div className="dropzone-icon">
                    <FileSearch size={26} />
                  </div>
                  <h2 style={{ margin: '0 0 0.35rem', fontSize: '1.12rem', fontWeight: 720 }}>
                    {analyzing ? 'Inspecting pixels & provenance locally…' : 'Drop an image or click to browse'}
                  </h2>
                  <p style={{ margin: '0 auto 1.1rem', color: 'var(--text-muted)', maxWidth: '42ch', fontSize: '0.9rem' }}>
                    Supports JPEG, PNG, and WebP up to 25 MB. Press{' '}
                    <kbd className="mono" style={{ fontSize: '0.82rem' }}>
                      Ctrl+V
                    </kbd>{' '}
                    / <kbd className="mono">⌘V</kbd> anywhere to paste directly from clipboard.
                  </p>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'center',
                      gap: '0.55rem',
                      flexWrap: 'wrap',
                    }}
                  >
                    <span className="badge badge-accent">
                      <ShieldCheck size={12} /> 100% On-Device Default
                    </span>
                    <span className="badge">
                      <ClipboardPaste size={12} /> Paste Ready
                    </span>
                    <span className="badge">Mode: {modeLabel}</span>
                  </div>
                </div>
              )}

              {/* Privacy & Mode summary */}
              <div className="callout" style={{ fontSize: '0.82rem' }}>
                <Info size={16} style={{ flexShrink: 0, marginTop: '0.1rem', color: 'var(--accent)' }} />
                <div>
                  <strong>Active scan policy: {modeLabel}.</strong>{' '}
                  {settings.deepCheckMode === 'local_first'
                    ? 'Images never leave your device unless you explicitly press Run Deep Check.'
                    : settings.deepCheckMode === 'auto_uncertain'
                      ? 'Uncertain local scans (35%–72%) automatically request an ephemeral Deep Check in RAM when online, with automatic local fallback.'
                      : 'Scans automatically request an ephemeral Deep Check in RAM when online (never stored), with automatic offline fallback.'}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Right column: Calibrated 4-State Verdict & Expandable Breakdown */}
        <section className="card" aria-label="Analysis results">
          {!effectiveVerdict || !analysis ? (
            <div
              style={{
                display: 'grid',
                gap: '1rem',
                padding: '1.25rem 0.5rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <Sparkles size={18} style={{ color: 'var(--accent)' }} />
                <h2 style={{ margin: 0, fontSize: '1.08rem' }}>3-Layer Forensic Cascade</h2>
              </div>
              <div className="card-subtle" style={{ display: 'grid', gap: '0.35rem' }}>
                <strong style={{ fontSize: '0.88rem' }}>Layer 0 — Provenance & C2PA (0 ms)</strong>
                <span style={{ fontSize: '0.83rem', color: 'var(--text-muted)' }}>
                  Inspects JUMBF/C2PA Content Credentials, PNG generation workflows, IPTC/XMP
                  DigitalSourceType, and EXIF software hints locally.
                </span>
              </div>
              <div className="card-subtle" style={{ display: 'grid', gap: '0.35rem' }}>
                <strong style={{ fontSize: '0.88rem' }}>Layer 1 — On-Device Forensic Vision</strong>
                <span style={{ fontSize: '0.83rem', color: 'var(--text-muted)' }}>
                  Extracts 64-dimensional multi-scale Laplacian, noise residual, grid periodicity,
                  and chromatic features plus 5-class Media Type estimation offline.
                </span>
              </div>
              <div className="card-subtle" style={{ display: 'grid', gap: '0.35rem' }}>
                <strong style={{ fontSize: '0.88rem' }}>Layer 2 — Optional Ephemeral Deep Check</strong>
                <span style={{ fontSize: '0.83rem', color: 'var(--text-muted)' }}>
                  On-demand high-capacity check with continuous online head and SynthID watermark
                  hook. Processed strictly in RAM — never saved.
                </span>
              </div>
            </div>
          ) : (
            <div style={{ display: 'grid', gap: '1rem' }}>
              {/* Hero 4-State Calibrated Pill */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '0.75rem',
                  flexWrap: 'wrap',
                }}
              >
                <div className={`verdict-pill ${effectiveVerdict.band}`}>
                  {effectiveVerdict.band === 'VERIFIED_AI' && <ShieldAlert size={19} />}
                  {effectiveVerdict.band === 'LIKELY_AI' && <AlertTriangle size={19} />}
                  {effectiveVerdict.band === 'UNCERTAIN' && <Info size={19} />}
                  {effectiveVerdict.band === 'LIKELY_REAL' && <CheckCircle2 size={19} />}
                  <span>{verdictPillLabel(effectiveVerdict)}</span>
                </div>

                <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                  <span className="badge">
                    {MEDIA_TYPE_LABELS[effectiveVerdict.mediaType]}
                  </span>
                  <span className="badge mono">
                    Conf {Math.round(effectiveVerdict.confidence * 100)}%
                  </span>
                </div>
              </div>

              {/* Calibrated Probability Gauge */}
              <div style={{ display: 'grid', gap: '0.4rem' }}>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: '0.82rem',
                    color: 'var(--text-muted)',
                  }}
                >
                  <span>Estimated AI probability</span>
                  <strong className="mono" style={{ color: 'var(--text)' }}>
                    {Math.round(effectiveVerdict.aiProbability * 100)}%
                  </strong>
                </div>
                <div className="meter-track" aria-hidden="true">
                  <div
                    className="meter-fill"
                    style={{
                      width: `${Math.max(4, Math.round(effectiveVerdict.aiProbability * 100))}%`,
                      background: verdictToneColor(effectiveVerdict.band),
                    }}
                  />
                </div>
                <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-faint)' }}>
                  Probabilistic indicator, not definitive legal proof. Cryptographic provenance
                  (C2PA / SynthID) is reported separately from statistical visual estimates.
                </p>
              </div>

              {/* Primary reasons */}
              <ul
                style={{
                  margin: 0,
                  paddingLeft: '1.15rem',
                  fontSize: '0.88rem',
                  display: 'grid',
                  gap: '0.3rem',
                }}
              >
                {effectiveVerdict.reasons.map((r, idx) => (
                  <li key={idx}>{r}</li>
                ))}
              </ul>

              {deepCheckNotice && (
                <div className="callout callout-warning" style={{ fontSize: '0.82rem' }}>
                  <WifiOff size={16} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
                  <span>{deepCheckNotice}</span>
                </div>
              )}

              {/* Primary Action Controls */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={deepCheckBusy}
                  onClick={() => void executeDeepCheck(analysis, false)}
                >
                  {deepCheckBusy ? (
                    <>
                      <RefreshCw size={15} /> Running Deep Check…
                    </>
                  ) : (
                    <>
                      <Cloud size={15} /> {deepCheckResult ? 'Re-run Deep Check' : 'Run Deep Check'}
                    </>
                  )}
                </button>

                <a
                  href="https://synthid.com"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn"
                  title="Verify Google SynthID watermark externally on synthid.com"
                >
                  <ExternalLink size={14} /> Check on synthid.com
                </a>

                <button
                  type="button"
                  className="btn"
                  onClick={handleSaveScanHistory}
                  disabled={savingHistory || savedCurrentScan}
                >
                  {savedCurrentScan ? (
                    <>
                      <BookmarkCheck size={15} /> Saved
                    </>
                  ) : (
                    <>
                      <BookmarkPlus size={15} /> {savingHistory ? 'Saving…' : 'Save History'}
                    </>
                  )}
                </button>

                <button type="button" className="btn" onClick={handleReportContribute}>
                  <Flag size={15} /> Report / Contribute Label
                </button>
              </div>

              {/* Expandable Signal Breakdown */}
              <details className="breakdown-details" open>
                <summary className="breakdown-summary">
                  <span>Signal Breakdown (Provenance, Local ML, Caveats & Deep Check)</span>
                  <ChevronDown size={17} />
                </summary>

                <div style={{ display: 'grid', gap: '0.85rem', marginTop: '0.75rem' }}>
                  {/* Layer 0: Provenance */}
                  <div className="card-subtle" style={{ display: 'grid', gap: '0.45rem' }}>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: '0.5rem',
                      }}
                    >
                      <strong style={{ fontSize: '0.86rem' }}>Layer 0 — Provenance & C2PA</strong>
                      <span
                        className={`badge ${
                          analysis.provenance.hasVerifiedAiProvenance ||
                          analysis.provenance.hasStrongAiMetadata
                            ? 'badge-danger'
                            : ''
                        }`}
                      >
                        {analysis.provenance.hasC2pa ? 'C2PA Present' : 'No C2PA Box'}
                      </span>
                    </div>
                    <p style={{ margin: 0, fontSize: '0.83rem', color: 'var(--text-muted)' }}>
                      {analysis.provenance.summary || 'No embedded provenance or generator tags found.'}
                    </p>
                    {analysis.provenance.signals.length > 0 && (
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                        {analysis.provenance.signals.map((sig, i) => (
                          <span
                            key={i}
                            className={`badge ${sig.indicatesAi ? 'badge-danger' : 'badge-accent'}`}
                          >
                            {sig.label}
                            {sig.generator ? `: ${sig.generator}` : ''}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Layer 1: On-Device ML & 64-dim forensic feature metrics */}
                  <div className="card-subtle" style={{ display: 'grid', gap: '0.6rem' }}>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: '0.5rem',
                        flexWrap: 'wrap',
                      }}
                    >
                      <strong style={{ fontSize: '0.86rem' }}>Layer 1 — On-Device Forensic ML</strong>
                      <span className="badge mono">
                        {settings.modelTier.toUpperCase()} • v{settings.installedModelVersion || '1.0.0'}
                      </span>
                    </div>
                    <div style={{ display: 'grid', gap: '0.5rem' }}>
                      {analysis.forensicMetrics.map((m) => (
                        <div key={m.id} style={{ display: 'grid', gap: '0.2rem' }}>
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              fontSize: '0.8rem',
                            }}
                          >
                            <span>{m.label}</span>
                            <span className="mono">{m.score}%</span>
                          </div>
                          <div className="meter-track" style={{ height: '6px' }}>
                            <div
                              className="meter-fill"
                              style={{
                                width: `${Math.max(4, m.score)}%`,
                                background: 'var(--accent)',
                              }}
                            />
                          </div>
                          <span style={{ fontSize: '0.76rem', color: 'var(--text-faint)' }}>
                            {m.detail}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Media Type & Caveats */}
                  <div className="card-subtle" style={{ display: 'grid', gap: '0.4rem' }}>
                    <strong style={{ fontSize: '0.86rem' }}>
                      Media Type & Reliability Caveats ({MEDIA_TYPE_LABELS[effectiveVerdict.mediaType]})
                    </strong>
                    {effectiveVerdict.caveats.length === 0 ? (
                      <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                        Standard photographic profile detected. Note that social media re-compression
                        can still reduce forensic certainty.
                      </p>
                    ) : (
                      <ul
                        style={{
                          margin: 0,
                          paddingLeft: '1.1rem',
                          fontSize: '0.82rem',
                          color: 'var(--text-muted)',
                          display: 'grid',
                          gap: '0.3rem',
                        }}
                      >
                        {effectiveVerdict.caveats.map((c, i) => (
                          <li key={i}>{c}</li>
                        ))}
                      </ul>
                    )}
                  </div>

                  {/* Layer 2: Deep Check Result */}
                  <div className="card-subtle" style={{ display: 'grid', gap: '0.4rem' }}>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                      }}
                    >
                      <strong style={{ fontSize: '0.86rem' }}>Layer 2 — Deep Check & Watermark</strong>
                      <span className={`badge ${deepCheckResult ? 'badge-accent' : ''}`}>
                        {deepCheckResult ? 'Completed (RAM Only)' : 'Not Run'}
                      </span>
                    </div>
                    {deepCheckResult ? (
                      <div style={{ display: 'grid', gap: '0.35rem', fontSize: '0.83rem' }}>
                        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                          <span className="badge mono">
                            Teacher Score: {Math.round(deepCheckResult.aiProbability * 100)}%
                          </span>
                          <span
                            className={`badge ${
                              deepCheckResult.hasSynthId ? 'badge-danger' : 'badge-success'
                            }`}
                          >
                            SynthID:{' '}
                            {deepCheckResult.hasSynthId ? 'Detected' : 'Not detected / unavailable'}
                          </span>
                        </div>
                        {deepCheckResult.explanation && (
                          <p style={{ margin: 0, color: 'var(--text-muted)' }}>
                            {deepCheckResult.explanation}
                          </p>
                        )}
                      </div>
                    ) : (
                      <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                        Run an optional ephemeral Deep Check for high-capacity analysis and online
                        community head matching ({quotaRemaining}/{settings.dailyDeepCheckLimit}{' '}
                        remaining today).
                      </p>
                    )}
                  </div>
                </div>
              </details>
            </div>
          )}
        </section>
      </div>

      {/* Saved Scan History (shown once signed in, never blocks scanner) */}
      {user && (
        <section className="card" aria-label="Saved scan history">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '0.75rem',
              marginBottom: '0.9rem',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <History size={18} style={{ color: 'var(--accent)' }} />
              <h2 style={{ margin: 0, fontSize: '1.05rem' }}>Saved Scan History</h2>
            </div>
            <span className="badge">{history.length} recent</span>
          </div>

          {history.length === 0 ? (
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-muted)' }}>
              No saved scans yet. Press <strong>Save History</strong> after any scan to record a
              privacy-preserving summary (verdict metadata only — no images stored).
            </p>
          ) : (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))',
                gap: '0.75rem',
              }}
            >
              {history.map((item) => (
                <div
                  key={item.id}
                  className="card-subtle"
                  style={{ display: 'grid', gap: '0.45rem' }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: '0.5rem',
                    }}
                  >
                    <span className={`verdict-pill ${item.verdict}`} style={{ fontSize: '0.78rem', padding: '0.26rem 0.65rem' }}>
                      {item.verdict.replace('_', ' ')} • {Math.round(item.aiProbability * 100)}%
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-icon"
                      aria-label="Delete saved scan"
                      onClick={() => void handleDeleteHistoryItem(item.id)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                  <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                    <span className="badge">{MEDIA_TYPE_LABELS[item.mediaType]}</span>
                    {item.usedDeepCheck && <span className="badge badge-accent">Deep Check</span>}
                  </div>
                  {item.provenanceSummary && (
                    <p
                      style={{
                        margin: 0,
                        fontSize: '0.78rem',
                        color: 'var(--text-muted)',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {item.provenanceSummary}
                    </p>
                  )}
                  <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-faint)' }}>
                    {new Date(item.createdAt).toLocaleString()}
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
};
