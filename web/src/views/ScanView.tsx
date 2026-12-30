import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  ChevronDown,
  ClipboardPaste,
  Cloud,
  Copy,
  Crosshair,
  ExternalLink,
  Trash2,
  Upload,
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
import { ConfirmDialog } from '../components/ConfirmDialog';
import { VideoInspector } from '../components/VideoInspector';
import { requestDeepCheck } from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import {
  analyzeImageLocally,
  formatBytes,
  MEDIA_TYPE_LABELS,
  type LocalAnalysisBundle,
} from '../lib/forensics';
import { analyzeVideoLocally, type VideoAnalysisBundle } from '../lib/videoScanner';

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

interface TestSpecimen {
  id: string;
  title: string;
  tag: string;
  description: string;
  url: string;
  fileName: string;
  mimeType: string;
}

const TEST_SPECIMENS: TestSpecimen[] = [
  {
    id: 'c2pa-ai',
    title: 'Specimen 01 — C2PA Verified AI',
    tag: 'C2PA · AI',
    description: 'Embedded C2PA AI manifest + ComfyUI workflow metadata.',
    url: '/samples/specimen-c2pa-ai.png',
    fileName: 'specimen-c2pa-ai.png',
    mimeType: 'image/png',
  },
  {
    id: 'real-photo',
    title: 'Specimen 02 — Real Photograph',
    tag: 'PHOTO · EXIF',
    description: 'Natural optical texture with intact camera EXIF metadata.',
    url: '/samples/specimen-real-photo.jpg',
    fileName: 'specimen-real-photo.jpg',
    mimeType: 'image/jpeg',
  },
  {
    id: 'ui-meme',
    title: 'Specimen 03 — UI / Meme Graphic',
    tag: 'UI / MEME',
    description: 'Rendered typography demonstrating media-type calibration caveat.',
    url: '/samples/specimen-ui-meme.png',
    fileName: 'specimen-ui-meme.png',
    mimeType: 'image/png',
  },
];

function stampClassFor(band: VerdictBand): string {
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

function stampLabelFor(band: VerdictBand): string {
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

function plainVerdictSummary(verdict: CombinedVerdict): string {
  switch (verdict.band) {
    case 'VERIFIED_AI':
      return verdict.provenance.hasVerifiedAiProvenance
        ? 'Signed as AI-generated via embedded Content Credentials (C2PA).'
        : 'Strong AI generator metadata or watermark detected in this file.';
    case 'LIKELY_AI':
      return 'Probabilistic visual forensics indicate a high likelihood of synthetic generation.';
    case 'UNCERTAIN':
      return 'Forensic signals are inconclusive; compression, editing, or non-photo content may limit certainty.';
    case 'LIKELY_REAL':
      return 'Visual texture and noise statistics align with natural camera capture; not a cryptographic guarantee.';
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
  const [analyzeStatus, setAnalyzeStatus] = useState('Extracting provenance & running local model…');
  const [zoomActual, setZoomActual] = useState(false);

  const [imageAnalysis, setImageAnalysis] = useState<LocalAnalysisBundle | null>(null);
  const [videoAnalysis, setVideoAnalysis] = useState<VideoAnalysisBundle | null>(null);

  const [deepCheckResult, setDeepCheckResult] = useState<DeepCheckResult | null>(null);
  const [deepCheckLatency, setDeepCheckLatency] = useState<number>(0);
  const [deepCheckBusy, setDeepCheckBusy] = useState(false);
  const [deepCheckNotice, setDeepCheckNotice] = useState<string | null>(null);
  const [consentDialogOpen, setConsentDialogOpen] = useState(false);
  const [rememberSessionConsent, setRememberSessionConsent] = useState(true);

  const [savingHistory, setSavingHistory] = useState(false);
  const [savedCurrentScan, setSavedCurrentScan] = useState(false);
  const [history, setHistory] = useState<SavedScanItem[]>([]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const provenanceSectionRef = useRef<HTMLDivElement | null>(null);
  const l3DetailsRef = useRef<HTMLDetailsElement | null>(null);

  const effectiveVerdict: CombinedVerdict | null = imageAnalysis
    ? deepCheckResult
      ? combineVerdict(imageAnalysis.provenance, imageAnalysis.localMl, deepCheckResult)
      : imageAnalysis.verdict
    : null;

  // Dynamic Evidence Discrepancy Guard evaluating BOTH localMl and deepCheckResult against cryptographic provenance
  const evidenceDiscrepancy = (() => {
    if (!imageAnalysis) return false;
    const prov = imageAnalysis.provenance;
    const localProb = imageAnalysis.localMl.aiProbability;
    const deepProb = deepCheckResult?.aiProbability;
    if (prov.hasVerifiedAiProvenance) {
      return localProb < 0.4 || (typeof deepProb === 'number' && deepProb < 0.4);
    }
    if (!prov.hasStrongAiMetadata && (prov.hasC2pa || prov.cameraHints.length > 0)) {
      return localProb >= 0.72 || (typeof deepProb === 'number' && deepProb >= 0.72);
    }
    return false;
  })();

  const hasSessionConsent = (): boolean => {
    try {
      return sessionStorage.getItem('imacheck-deepcheck-consent-session') === '1';
    } catch {
      return false;
    }
  };

  const triggerManualDeepCheck = () => {
    if (!imageAnalysis || settings.localOnlyLocked || deepCheckResult || deepCheckBusy || !isOnline) {
      return;
    }
    if (hasSessionConsent()) {
      void executeDeepCheck(imageAnalysis, false);
    } else {
      setConsentDialogOpen(true);
    }
  };

  const quotaRemaining = Math.max(0, settings.dailyDeepCheckLimit - settings.dailyDeepCheckUsed);

  // Release video object URL cleanly on swap/unmount
  useEffect(() => {
    return () => {
      if (videoAnalysis?.objectUrl) URL.revokeObjectURL(videoAnalysis.objectUrl);
    };
  }, [videoAnalysis]);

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
        setHistory(
          snap.docs.map((d) => ({
            id: d.id,
            ...(d.data() as Omit<SavedScanItem, 'id'>),
          })),
        );
      },
      (err) => {
        try {
          handleFirestoreError(err, OperationType.LIST, 'scanHistory');
        } catch {
          // Structured error logged
        }
      },
    );
    return () => unsub?.();
  }, [user]);

  const executeDeepCheck = useCallback(
    async (bundle: LocalAnalysisBundle, isAutomatic: boolean) => {
      if (!isOnline) {
        setDeepCheckNotice('Offline — Deep Check unavailable, displaying local on-device result.');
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
          setDeepCheckLatency(resp.latencyMs ?? 0);
          updateSettings({ dailyDeepCheckUsed: settings.dailyDeepCheckUsed + 1 });
          if (!isAutomatic) {
            pushToast({
              tone: 'success',
              title: 'Deep Check complete',
              detail: 'Evaluated in ephemeral RAM and discarded.',
            });
          }
        } else {
          setDeepCheckNotice(
            resp.error || 'Deep Check endpoint unreachable — keeping local on-device result.',
          );
          if (!isAutomatic) {
            pushToast({
              tone: 'warning',
              title: 'Local fallback active',
              detail: resp.error || 'Online endpoint unreachable.',
            });
          }
        }
      } finally {
        setDeepCheckBusy(false);
      }
    },
    [isOnline, pushToast, quotaRemaining, settings, updateSettings],
  );

  const runLocalImageScan = useCallback(
    async (
      bytes: Uint8Array,
      fileName: string,
      mimeType: string,
      sourceMode: 'upload' | 'camera',
      hintPhotoOfScreen = false,
    ) => {
      setAnalyzing(true);
      setAnalyzeStatus('Extracting provenance & running local model…');
      setVideoAnalysis(null);
      setDeepCheckResult(null);
      setDeepCheckNotice(null);
      setSavedCurrentScan(false);
      setZoomActual(false);
      try {
        const bundle = await analyzeImageLocally({
          bytes,
          fileName,
          mimeType,
          sourceMode,
          modelTier: settings.modelTier,
          modelVersion: settings.installedModelVersion || '1.0.0',
          hintPhotoOfScreen,
        });
        setImageAnalysis(bundle);
        setInputMode('upload');

        const esc = settings.localOnlyLocked
          ? { shouldEscalate: false, reason: 'local_first_mode' as const, effectiveMode: 'local_first' as const }
          : shouldEscalateToDeepCheck(
              settings.deepCheckMode,
              bundle.verdict,
              isOnline,
              quotaRemaining,
            );
        if (esc.shouldEscalate) {
          void executeDeepCheck(bundle, true);
        } else if (
          !settings.localOnlyLocked &&
          settings.deepCheckMode !== 'local_first' &&
          (esc.reason === 'offline_fallback' || esc.reason === 'quota_exhausted_fallback')
        ) {
          setDeepCheckNotice(
            esc.reason === 'offline_fallback'
              ? 'Offline — fell back to local on-device analysis.'
              : 'Daily Deep Check quota reached — using local on-device analysis.',
          );
        }
      } catch (err: unknown) {
        pushToast({
          tone: 'danger',
          title: 'Could not inspect image',
          detail: err instanceof Error ? err.message : 'Select a valid JPEG, PNG, WebP, or AVIF.',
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

  const runLocalVideoScan = useCallback(
    async (file: File) => {
      setAnalyzing(true);
      setAnalyzeStatus('Extracting video keyframes (1/8)…');
      setImageAnalysis(null);
      setDeepCheckResult(null);
      setDeepCheckNotice(null);
      setSavedCurrentScan(false);
      try {
        const bundle = await analyzeVideoLocally({
          file,
          modelTier: settings.modelTier,
          modelVersion: settings.installedModelVersion || '1.0.0',
          maxFrames: 8,
          onProgress: (cur, total) => setAnalyzeStatus(`Analyzing video keyframe ${cur}/${total}…`),
        });
        setVideoAnalysis(bundle);
        setInputMode('upload');
      } catch (err: unknown) {
        pushToast({
          tone: 'danger',
          title: 'Could not inspect video',
          detail: err instanceof Error ? err.message : 'Select a supported MP4, WebM, or MOV video.',
        });
      } finally {
        setAnalyzing(false);
      }
    },
    [pushToast, settings.installedModelVersion, settings.modelTier],
  );

  const handleFileObject = useCallback(
    async (file: File) => {
      if (file.type.startsWith('video/') || /\.(mp4|webm|mov)$/i.test(file.name)) {
        if (file.size > 120 * 1024 * 1024) {
          pushToast({ tone: 'warning', title: 'Video exceeds 120 MB browser limit' });
          return;
        }
        await runLocalVideoScan(file);
        return;
      }

      if (!file.type.startsWith('image/')) {
        pushToast({
          tone: 'warning',
          title: 'Unsupported file format',
          detail: 'Select a JPEG, PNG, WebP, AVIF image or MP4, WebM, MOV video.',
        });
        return;
      }
      if (file.size > 25 * 1024 * 1024) {
        pushToast({ tone: 'warning', title: 'Image exceeds 25 MB limit' });
        return;
      }
      const bytes = new Uint8Array(await file.arrayBuffer());
      await runLocalImageScan(bytes, file.name || 'pasted-image.png', file.type, 'upload');
    },
    [pushToast, runLocalImageScan, runLocalVideoScan],
  );

  const handleLoadSpecimen = async (specimen: TestSpecimen) => {
    setAnalyzing(true);
    setAnalyzeStatus(`Loading ${specimen.fileName}…`);
    try {
      const resp = await fetch(specimen.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const bytes = new Uint8Array(await resp.arrayBuffer());
      await runLocalImageScan(bytes, specimen.fileName, specimen.mimeType, 'upload');
    } catch {
      setAnalyzing(false);
      pushToast({ tone: 'danger', title: 'Failed to load test specimen' });
    }
  };

  const handlePasteButton = async () => {
    if (!navigator.clipboard?.read) {
      pushToast({
        tone: 'info',
        title: 'Use keyboard paste',
        detail: 'Press Ctrl+V or ⌘V anywhere on this page to inspect a copied image.',
      });
      return;
    }
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith('image/'));
        if (imgType) {
          const blob = await item.getType(imgType);
          const file = new File([blob], 'clipboard-image.png', { type: imgType });
          await handleFileObject(file);
          return;
        }
      }
      pushToast({ tone: 'warning', title: 'No image found on clipboard' });
    } catch {
      pushToast({
        tone: 'info',
        title: 'Press Ctrl+V / ⌘V to paste',
        detail: 'Browser clipboard read requires keyboard paste permission.',
      });
    }
  };

  // Global keyboard paste listener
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

  const persistScanHistory = async (
    verdictBand: VerdictBand,
    aiProbability: number,
    mediaType: MediaType,
    provenanceSummary: string,
    usedDeepCheck: boolean,
  ) => {
    setSavingHistory(true);
    try {
      let currentUser = user;
      if (!currentUser) {
        currentUser = await triggerGoogleSignIn();
        if (!currentUser) return;
      }
      const record = {
        ownerId: currentUser.uid,
        verdict: verdictBand,
        aiProbability: Number(aiProbability.toFixed(4)),
        mediaType,
        provenanceSummary: (provenanceSummary || 'No embedded provenance signals').slice(0, 1000),
        usedDeepCheck,
        createdAt: new Date().toISOString(),
      };
      try {
        await addDoc(collection(db, 'scanHistory'), record);
        setSavedCurrentScan(true);
        pushToast({
          tone: 'success',
          title: 'Saved to history',
          detail: 'Verdict summary recorded; raw media was not uploaded.',
        });
      } catch (err: unknown) {
        handleFirestoreError(err, OperationType.CREATE, 'scanHistory');
      }
    } catch {
      pushToast({ tone: 'warning', title: 'Could not save scan history' });
    } finally {
      setSavingHistory(false);
    }
  };

  const handleDeleteHistoryItem = async (id: string) => {
    try {
      await deleteDoc(doc(db, 'scanHistory', id));
      pushToast({ tone: 'info', title: 'History entry removed' });
    } catch (err: unknown) {
      try {
        handleFirestoreError(err, OperationType.DELETE, `scanHistory/${id}`);
      } catch {
        pushToast({ tone: 'warning', title: 'Unable to delete history entry' });
      }
    }
  };

  const resetToIdle = () => {
    setImageAnalysis(null);
    setVideoAnalysis(null);
    setDeepCheckResult(null);
    setDeepCheckNotice(null);
    setSavedCurrentScan(false);
    setZoomActual(false);
  };

  const handleReportContribute = () => {
    if (!imageAnalysis || !effectiveVerdict) return;
    openContributeWithDraft({
      fileName: imageAnalysis.fileName,
      mimeType: imageAnalysis.mimeType,
      rawBytes: imageAnalysis.rawBytes,
      suggestedMediaType: effectiveVerdict.mediaType,
      sourceMode: imageAnalysis.sourceMode,
      suggestedLabel:
        effectiveVerdict.band === 'VERIFIED_AI' || effectiveVerdict.band === 'LIKELY_AI'
          ? 'ai'
          : effectiveVerdict.band === 'LIKELY_REAL'
            ? 'real'
            : undefined,
      generatorHint: imageAnalysis.provenance.generators[0],
    });
  };

  const isActiveWorkbench = Boolean(imageAnalysis || videoAnalysis);

  return (
    <div className={isActiveWorkbench ? 'page-wide' : 'page-narrow'}>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/avif,video/mp4,video/webm,video/quicktime"
        className="sr-only"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleFileObject(file);
          e.target.value = '';
        }}
      />

      {/* IDLE STATE */}
      {!isActiveWorkbench && (
        <div>
          <header>
            <h1 className="page-h1">Inspect image &amp; video authenticity.</h1>
            <p className="page-subtitle">
              Cryptographic C2PA credentials and on-device neural forensics. Media stays in your
              browser unless you opt into Deep Check.
            </p>
          </header>

          {/* Hairline Input Mode Bar */}
          <div className="hairline-tabs" style={{ marginTop: '24px', marginBottom: '16px' }}>
            <div className="hairline-tablist" role="tablist" aria-label="Inspection input source">
              <button
                type="button"
                role="tab"
                className="hairline-tab"
                aria-selected={inputMode === 'upload'}
                onClick={() => setInputMode('upload')}
              >
                <Upload size={15} strokeWidth={1.5} /> Upload / Paste
              </button>
              <button
                type="button"
                role="tab"
                className="hairline-tab"
                aria-selected={inputMode === 'camera'}
                onClick={() => setInputMode('camera')}
              >
                <Camera size={15} strokeWidth={1.5} /> Live Camera
              </button>
            </div>
            <span className="mono paste-hint" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
              ⌘V / Ctrl+V to paste
            </span>
          </div>

          {inputMode === 'camera' ? (
            <CameraScanner
              onCaptureAnalyzed={(bytes, name, hintScreen) => {
                void runLocalImageScan(bytes, name, 'image/jpeg', 'camera', hintScreen);
              }}
              onCancel={() => setInputMode('upload')}
            />
          ) : (
            <>
              <div
                className={`dropzone ${dragging ? 'dragging' : ''}`}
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
                <div className="dropzone-reticle" aria-hidden="true">
                  <Crosshair size={24} strokeWidth={1.5} />
                </div>
                <p className="dropzone-title">
                  {analyzing ? analyzeStatus : 'Drop an image or video here to inspect'}
                </p>

                <div className="dropzone-actions">
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={analyzing}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Select File
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={analyzing}
                    onClick={() => void handlePasteButton()}
                  >
                    <ClipboardPaste size={14} strokeWidth={1.5} /> Paste from Clipboard
                  </button>
                </div>

                <div className="format-ledger">
                  IMAGES: JPEG · PNG · WebP · AVIF &nbsp;|&nbsp; VIDEO: MP4 · WebM · MOV
                </div>
              </div>

              {/* 3 Real Clickable Forensic Test Specimens */}
              <section className="specimens-section" aria-label="Forensic test specimens">
                <div className="instrument-label">
                  TEST SPECIMENS — CLICK TO RUN REAL LOCAL INSPECTION
                </div>
                <div className="specimens-grid">
                  {TEST_SPECIMENS.map((sp) => (
                    <button
                      key={sp.id}
                      type="button"
                      className="specimen-btn"
                      disabled={analyzing}
                      onClick={() => void handleLoadSpecimen(sp)}
                    >
                      <img src={sp.url} alt={sp.title} className="specimen-thumb" loading="lazy" />
                      <div className="specimen-meta">
                        <span className="specimen-tag">{sp.tag}</span>
                        <span className="specimen-title">{sp.title}</span>
                        <span className="specimen-desc">{sp.description}</span>
                      </div>
                    </button>
                  ))}
                </div>
              </section>

              {/* Recent Saved Inspections (Rendered ONLY when signed in AND non-empty) */}
              {user && history.length > 0 && (
                <section className="section-rule" style={{ marginTop: '36px' }} aria-label="Recent inspections">
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'baseline',
                      marginBottom: '12px',
                    }}
                  >
                    <h2 className="section-h2">Recent Inspections</h2>
                    <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                      {history.length} saved
                    </span>
                  </div>

                  <div className="editorial-table-wrap">
                    <table className="editorial-table">
                      <thead>
                        <tr>
                          <th scope="col">Date</th>
                          <th scope="col">Verdict</th>
                          <th scope="col">Score</th>
                          <th scope="col">Media Type</th>
                          <th scope="col" aria-label="Remove" />
                        </tr>
                      </thead>
                      <tbody>
                        {history.map((item) => (
                          <tr key={item.id}>
                            <td className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
                              {new Date(item.createdAt).toLocaleDateString()} ·{' '}
                              {new Date(item.createdAt).toLocaleTimeString([], {
                                hour: '2-digit',
                                minute: '2-digit',
                              })}
                            </td>
                            <td>
                              <span className={stampClassFor(item.verdict)}>
                                {stampLabelFor(item.verdict)}
                              </span>
                            </td>
                            <td className="mono">{Math.round(item.aiProbability * 100)}% AI</td>
                            <td>{MEDIA_TYPE_LABELS[item.mediaType]}</td>
                            <td style={{ textAlign: 'right' }}>
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                aria-label="Delete history entry"
                                onClick={() => void handleDeleteHistoryItem(item.id)}
                              >
                                <Trash2 size={14} strokeWidth={1.5} />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      )}

      {/* ACTIVE VIDEO WORKBENCH */}
      {videoAnalysis && (
        <VideoInspector
          bundle={videoAnalysis}
          onNewScan={resetToIdle}
          savingHistory={savingHistory}
          savedHistory={savedCurrentScan}
          onSaveHistory={(band, prob, usedDeep) => {
            void persistScanHistory(
              band,
              prob,
              videoAnalysis.result.dominantMediaType,
              videoAnalysis.result.summary,
              usedDeep,
            );
          }}
        />
      )}

      {/* ACTIVE IMAGE WORKBENCH */}
      {imageAnalysis && effectiveVerdict && (
        <div className="workbench-grid">
          {/* Left Column — Interactive Proofing Canvas */}
          <div className="proofing-frame">
            <div className="proofing-bar">
              <div className="proofing-bar-left">
                <span className="proofing-filename" title={imageAnalysis.fileName}>
                  {imageAnalysis.fileName}
                </span>
                <span className="proofing-dims">
                  {imageAnalysis.width}×{imageAnalysis.height} · {formatBytes(imageAnalysis.byteLength)}
                </span>
              </div>
              <div className="proofing-bar-right">
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setZoomActual((v) => !v)}
                >
                  {zoomActual ? 'Fit' : '1:1'}
                </button>
                <button type="button" className="btn btn-xs" onClick={resetToIdle}>
                  New Scan
                </button>
              </div>
            </div>

            <div className="proofing-mat">
              <img
                src={imageAnalysis.previewDataUrl}
                alt={`Inspected specimen: ${imageAnalysis.fileName}`}
                className={zoomActual ? 'actual' : 'fit'}
              />

              {/* C2PA L1 Indicator (Conditional — only when C2PA present) */}
              {imageAnalysis.provenance.hasC2pa && (
                <button
                  type="button"
                  className="c2pa-l1-badge"
                  onClick={() => {
                    if (l3DetailsRef.current) l3DetailsRef.current.open = true;
                    provenanceSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
                  }}
                >
                  <span className="c2pa-monogram" aria-hidden="true">cr</span>
                  <span>Content Credentials · Signed</span>
                </button>
              )}

              {(analyzing || deepCheckBusy) && (
                <>
                  <div className="progress-rule-track" aria-hidden="true">
                    <div className="progress-rule-bar" />
                  </div>
                  <span className="analyzing-pill">
                    {deepCheckBusy ? 'Running ephemeral Deep Check…' : analyzeStatus}
                  </span>
                </>
              )}
            </div>
          </div>

          {/* Right Column — Single Flat Hairline-Divided Forensic Dossier */}
          <aside className="dossier" aria-label="Forensic Dossier">
            {/* Row 01 — Calibrated 4-State Verdict Band */}
            <div className={`dossier-row verdict-band ${effectiveVerdict.band}`}>
              <div className="verdict-top">
                <span className={stampClassFor(effectiveVerdict.band)}>
                  {stampLabelFor(effectiveVerdict.band)}
                </span>
                <div className="verdict-score-block">
                  <div className={`verdict-score ${effectiveVerdict.band}`}>
                    {effectiveVerdict.band === 'VERIFIED_AI' &&
                    imageAnalysis.provenance.hasVerifiedAiProvenance
                      ? 'C2PA'
                      : effectiveVerdict.band === 'LIKELY_REAL'
                        ? `${Math.round((1 - effectiveVerdict.aiProbability) * 100)}%`
                        : `${Math.round(effectiveVerdict.aiProbability * 100)}%`}
                  </div>
                  <span className="verdict-score-sub">
                    {effectiveVerdict.band === 'VERIFIED_AI' &&
                    imageAnalysis.provenance.hasVerifiedAiProvenance
                      ? 'Signed AI origin'
                      : effectiveVerdict.band === 'LIKELY_REAL'
                        ? 'Real likelihood'
                        : 'AI likelihood'}
                  </span>
                </div>
              </div>
              <p className="verdict-summary">{plainVerdictSummary(effectiveVerdict)}</p>
            </div>

            {/* Row 02 — Cryptographic Provenance & C2PA (Strictly Separate from Neural Score) */}
            <div className="dossier-row" ref={provenanceSectionRef}>
              <div className="dossier-row-head">
                <span className="instrument-label">01 · PROVENANCE &amp; CONTENT CREDENTIALS</span>
                <span
                  className="mono"
                  style={{
                    fontSize: '11.5px',
                    fontWeight: 500,
                    color:
                      imageAnalysis.provenanceL2.state === 'valid_ai'
                        ? 'var(--verdict-ai)'
                        : 'var(--text-secondary)',
                  }}
                >
                  {imageAnalysis.provenanceL2.statusLabel}
                </span>
              </div>

              {imageAnalysis.provenanceL2.state !== 'absent' ? (
                <dl className="kv-grid">
                  {imageAnalysis.provenanceL2.signer && (
                    <>
                      <dt>Signer</dt>
                      <dd>{imageAnalysis.provenanceL2.signer}</dd>
                    </>
                  )}
                  {imageAnalysis.provenanceL2.generator && (
                    <>
                      <dt>Generator</dt>
                      <dd>{imageAnalysis.provenanceL2.generator}</dd>
                    </>
                  )}
                  {imageAnalysis.provenanceL2.digitalSourceType && (
                    <>
                      <dt>Digital Source</dt>
                      <dd className="mono" style={{ fontSize: '12px' }}>
                        {imageAnalysis.provenanceL2.digitalSourceType}
                      </dd>
                    </>
                  )}
                  {imageAnalysis.provenanceL2.timestamp && (
                    <>
                      <dt>Timestamp</dt>
                      <dd className="mono" style={{ fontSize: '12px' }}>
                        {imageAnalysis.provenanceL2.timestamp}
                      </dd>
                    </>
                  )}
                </dl>
              ) : (
                <p style={{ margin: 0, fontSize: '13px', color: 'var(--text-secondary)' }}>
                  No embedded C2PA manifest found. Screenshots and social platforms routinely strip
                  metadata.
                  {imageAnalysis.provenanceL2.cameraHint && (
                    <>
                      {' '}
                      Informational EXIF camera hint:{' '}
                      <span className="mono" style={{ fontSize: '12px', color: 'var(--text)' }}>
                        {imageAnalysis.provenanceL2.cameraHint}
                      </span>
                      .
                    </>
                  )}
                </p>
              )}

              {/* L3 Expandable Metadata, EXIF & SHA-256 */}
              <details className="l3-disclosure" ref={l3DetailsRef}>
                <summary>
                  <span>Inspect full metadata, EXIF &amp; SHA-256</span>
                  <ChevronDown size={14} strokeWidth={1.5} />
                </summary>
                <div className="l3-body">
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '8px',
                    }}
                  >
                    <span
                      className="mono"
                      style={{ fontSize: '11.5px', color: 'var(--text-muted)', wordBreak: 'break-all' }}
                    >
                      SHA-256: {imageAnalysis.sha256}
                    </span>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => {
                        void navigator.clipboard?.writeText(imageAnalysis.sha256);
                        pushToast({ tone: 'info', title: 'SHA-256 copied' });
                      }}
                    >
                      <Copy size={12} strokeWidth={1.5} /> Copy
                    </button>
                  </div>

                  {imageAnalysis.provenance.signals.length > 0 && (
                    <dl className="kv-grid" style={{ fontSize: '12px' }}>
                      {imageAnalysis.provenance.signals.map((sig, i) => (
                        <React.Fragment key={i}>
                          <dt className="mono" style={{ fontSize: '11px' }}>
                            {sig.kind}
                          </dt>
                          <dd>
                            {sig.label}
                            {sig.generator ? ` (${sig.generator})` : ''}
                            {sig.value ? ` — ${sig.value.slice(0, 120)}` : ''}
                          </dd>
                        </React.Fragment>
                      ))}
                    </dl>
                  )}

                  {imageAnalysis.provenance.cameraHints.length > 0 && (
                    <div style={{ color: 'var(--text-secondary)' }}>
                      Camera EXIF (informational only; can be stripped or forged):{' '}
                      <span className="mono">{imageAnalysis.provenance.cameraHints.join(', ')}</span>
                    </div>
                  )}
                </div>
              </details>
            </div>

            {/* Row 03 — Neural Forensics (Local ONNX / Fallback vs Online Deep Check) */}
            <div className="dossier-row">
              <div className="dossier-row-head">
                <span className="instrument-label">02 · NEURAL ANALYSIS</span>
                <span className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                  {imageAnalysis.durationMs} ms
                </span>
              </div>

              <div className="meter-row">
                <div className="meter-head">
                  <span style={{ fontWeight: 500 }}>{imageAnalysis.engineLabel}</span>
                  <span className="mono">
                    {Math.round(imageAnalysis.localMl.aiProbability * 100)}% AI
                  </span>
                </div>
                <div className="meter-track">
                  <div
                    className="meter-fill"
                    style={{
                      width: `${Math.max(3, Math.round(imageAnalysis.localMl.aiProbability * 100))}%`,
                    }}
                  />
                </div>
              </div>

              <div className="meter-row">
                <div className="meter-head">
                  <span style={{ fontWeight: 500 }}>Online Analytic Head</span>
                  <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                    {deepCheckResult
                      ? `${Math.round(deepCheckResult.aiProbability * 100)}% AI · ${deepCheckLatency} ms`
                      : 'Not run — local result only'}
                  </span>
                </div>
                {deepCheckResult && (
                  <>
                    <div className="meter-track">
                      <div
                        className="meter-fill"
                        style={{
                          width: `${Math.max(3, Math.round(deepCheckResult.aiProbability * 100))}%`,
                        }}
                      />
                    </div>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        fontSize: '12px',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <span>
                        {Math.abs(deepCheckResult.aiProbability - imageAnalysis.localMl.aiProbability) < 0.2
                          ? 'Agrees with local'
                          : 'Refined score'}
                      </span>
                      <span className="mono">
                        SynthID: {deepCheckResult.hasSynthId ? 'Detected' : 'Not detected'}
                      </span>
                    </div>
                  </>
                )}
              </div>

              {/* Dynamic Evidence Discrepancy Guard */}
              {evidenceDiscrepancy && (
                <div className="discrepancy-note">
                  <strong>Evidence discrepancy:</strong>{' '}
                  {imageAnalysis.provenance.hasVerifiedAiProvenance
                    ? 'Cryptographic Content Credentials assert AI-generated origin while probabilistic pixel heuristics scored low. Cryptographic credentials take precedence over statistical pixel signals.'
                    : 'Camera metadata / provenance and probabilistic pixel heuristics disagree. Review full L3 metadata before concluding.'}
                </div>
              )}
            </div>

            {/* Row 04 — Media Type & Calibration Caveat */}
            <div className="dossier-row">
              <div className="dossier-row-head">
                <span className="instrument-label">03 · MEDIA CLASSIFICATION &amp; LIMITATIONS</span>
                <span className="stamp stamp-neutral">
                  {MEDIA_TYPE_LABELS[effectiveVerdict.mediaType]}
                </span>
              </div>
              <p style={{ margin: 0, fontSize: '13px', color: 'var(--text-secondary)' }}>
                {effectiveVerdict.caveats[0] ||
                  'Probabilistic indicator, not legal proof. Heavy social-media recompression or resizing can reduce forensic reliability.'}
              </p>
            </div>

            {/* Row 05 — Forensic Actions */}
            <div className="dossier-row">
              {deepCheckNotice && (
                <div className="notice-bar warning" style={{ marginBottom: '10px' }}>
                  <span>{deepCheckNotice}</span>
                </div>
              )}

              {settings.localOnlyLocked && (
                <p
                  className="mono"
                  style={{
                    margin: '0 0 10px',
                    fontSize: '11.5px',
                    color: 'var(--text-muted)',
                  }}
                >
                  Disabled by Local Only policy (adjust in Settings).
                </p>
              )}

              <div className="dossier-actions-primary">
                <button
                  type="button"
                  className={deepCheckResult ? 'btn' : 'btn btn-primary'}
                  disabled={
                    Boolean(deepCheckResult) ||
                    deepCheckBusy ||
                    !isOnline ||
                    settings.localOnlyLocked
                  }
                  aria-disabled={
                    Boolean(deepCheckResult) ||
                    deepCheckBusy ||
                    !isOnline ||
                    settings.localOnlyLocked
                  }
                  onClick={triggerManualDeepCheck}
                  title={
                    settings.localOnlyLocked
                      ? 'Disabled by Local Only policy'
                      : !isOnline
                        ? 'Reconnect to run online Deep Check'
                        : undefined
                  }
                >
                  {deepCheckResult ? (
                    <>
                      <Check size={14} strokeWidth={1.5} /> Deep Check Complete
                    </>
                  ) : (
                    <>
                      <Cloud size={14} strokeWidth={1.5} />
                      {deepCheckBusy
                        ? 'Running Deep Check…'
                        : `Run Deep Check (${quotaRemaining}/${settings.dailyDeepCheckLimit})`}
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
                  disabled={savingHistory || savedCurrentScan}
                  onClick={() =>
                    void persistScanHistory(
                      effectiveVerdict.band,
                      effectiveVerdict.aiProbability,
                      effectiveVerdict.mediaType,
                      effectiveVerdict.provenance.summary,
                      effectiveVerdict.usedDeepCheck,
                    )
                  }
                >
                  {savedCurrentScan
                    ? 'Saved to History'
                    : savingHistory
                      ? 'Saving…'
                      : 'Save to History'}
                </button>

                <button
                  type="button"
                  className="text-action-btn"
                  onClick={handleReportContribute}
                >
                  Report / Contribute Sample →
                </button>
              </div>
            </div>
          </aside>
        </div>
      )}

      <ConfirmDialog
        open={consentDialogOpen}
        title="Confirm Ephemeral EU Deep Check"
        description="Send EXIF-stripped image bytes to ImaCheck EU (europe-west1) for ephemeral RAM neural & SynthID verification? Bytes are discarded immediately after scoring."
        confirmLabel="Send for Deep Check"
        checkboxLabel="Don't ask again for this session"
        checkboxChecked={rememberSessionConsent}
        onCheckboxChange={setRememberSessionConsent}
        onConfirm={() => {
          if (rememberSessionConsent) {
            try {
              sessionStorage.setItem('imacheck-deepcheck-consent-session', '1');
            } catch {
              // ignore
            }
          }
          setConsentDialogOpen(false);
          if (imageAnalysis) void executeDeepCheck(imageAnalysis, false);
        }}
        onClose={() => setConsentDialogOpen(false)}
      />
    </div>
  );
};
