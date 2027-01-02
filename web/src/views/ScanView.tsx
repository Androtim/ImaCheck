import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  Upload,
  X,
} from 'lucide-react';
import { addDoc, collection } from 'firebase/firestore';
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
  MEDIA_TYPE_LABELS,
  type LocalAnalysisBundle,
} from '../lib/forensics';
import { analyzeVideoLocally, type VideoAnalysisBundle } from '../lib/videoScanner';

interface SampleItem {
  id: string;
  label: string;
  url: string;
  fileName: string;
  mimeType: string;
}

const SAMPLES: SampleItem[] = [
  {
    id: 'ai',
    label: 'AI',
    url: '/samples/specimen-c2pa-ai.png',
    fileName: 'specimen-c2pa-ai.png',
    mimeType: 'image/png',
  },
  {
    id: 'photo',
    label: 'Photo',
    url: '/samples/specimen-real-photo.jpg',
    fileName: 'specimen-real-photo.jpg',
    mimeType: 'image/jpeg',
  },
  {
    id: 'ui',
    label: 'UI',
    url: '/samples/specimen-ui-meme.png',
    fileName: 'specimen-ui-meme.png',
    mimeType: 'image/png',
  },
];

function humanVerdictTitle(band: VerdictBand): string {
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

function shortSummaryLine(verdict: CombinedVerdict, bundle: LocalAnalysisBundle): string {
  if (verdict.band === 'VERIFIED_AI') {
    const gen = bundle.provenance.generators[0];
    return gen ? `Signed by ${gen}` : 'Verified AI credentials found';
  }
  if (verdict.mediaType === 'screenshot_ui') return 'UI screenshot — harder to verify';
  if (verdict.mediaType === 'meme_text') return 'Text overlay — harder to verify';
  if (verdict.mediaType === 'photo_of_screen') return 'Photo of screen — moiré limits accuracy';
  if (verdict.mediaType === 'art_3d_game') return 'Digital art or 3D render';
  if (verdict.band === 'LIKELY_REAL') return 'Matches natural photo texture';
  if (verdict.band === 'LIKELY_AI') return 'Shows synthetic visual patterns';
  return 'Unclear — compression or edits';
}

export const ScanView: React.FC = () => {
  const {
    navigate,
    user,
    settings,
    updateSettings,
    isOnline,
    triggerGoogleSignIn,
    openContributeWithDraft,
    pushToast,
  } = useApp();

  const [cameraOpen, setCameraOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);

  const [imageAnalysis, setImageAnalysis] = useState<LocalAnalysisBundle | null>(null);
  const [videoAnalysis, setVideoAnalysis] = useState<VideoAnalysisBundle | null>(null);

  const [deepCheckResult, setDeepCheckResult] = useState<DeepCheckResult | null>(null);
  const [deepCheckEngineLabel, setDeepCheckEngineLabel] = useState<string | null>(null);
  const [deepCheckCropInfo, setDeepCheckCropInfo] = useState<{
    cropCount: number;
    nativeResolutionCrops: number;
  } | null>(null);
  const [deepCheckBusy, setDeepCheckBusy] = useState(false);
  const [consentDialogOpen, setConsentDialogOpen] = useState(false);
  const [rememberSessionConsent, setRememberSessionConsent] = useState(true);

  const [savingHistory, setSavingHistory] = useState(false);
  const [savedCurrentScan, setSavedCurrentScan] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const detailsRef = useRef<HTMLDetailsElement | null>(null);

  const effectiveVerdict: CombinedVerdict | null = imageAnalysis
    ? deepCheckResult
      ? combineVerdict(imageAnalysis.provenance, imageAnalysis.localMl, deepCheckResult)
      : imageAnalysis.verdict
    : null;

  const hasConflict = (() => {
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

  const quotaRemaining = Math.max(0, settings.dailyDeepCheckLimit - settings.dailyDeepCheckUsed);

  useEffect(() => {
    return () => {
      if (videoAnalysis?.objectUrl) URL.revokeObjectURL(videoAnalysis.objectUrl);
    };
  }, [videoAnalysis]);

  const executeDeepCheck = useCallback(
    async (bundle: LocalAnalysisBundle, isAutomatic: boolean) => {
      if (!isOnline || settings.localOnlyLocked) return;
      if (quotaRemaining <= 0) {
        if (!isAutomatic) pushToast({ tone: 'warning', title: 'Daily Deep Check limit reached' });
        return;
      }
      setDeepCheckBusy(true);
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
          setDeepCheckEngineLabel(resp.engineLabel ?? null);
          if (typeof resp.cropCount === 'number') {
            setDeepCheckCropInfo({
              cropCount: resp.cropCount,
              nativeResolutionCrops: resp.nativeResolutionCrops ?? 0,
            });
          }
          updateSettings({ dailyDeepCheckUsed: settings.dailyDeepCheckUsed + 1 });
        } else if (!isAutomatic) {
          pushToast({
            tone: 'warning',
            title: 'Deep Check unavailable',
            detail: resp.error || 'Using local result.',
          });
        }
      } finally {
        setDeepCheckBusy(false);
      }
    },
    [isOnline, pushToast, quotaRemaining, settings, updateSettings],
  );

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

  const runLocalImageScan = useCallback(
    async (
      bytes: Uint8Array,
      fileName: string,
      mimeType: string,
      sourceMode: 'upload' | 'camera',
      hintPhotoOfScreen = false,
    ) => {
      setAnalyzing(true);
      setVideoAnalysis(null);
      setDeepCheckResult(null);
      setDeepCheckEngineLabel(null);
      setDeepCheckCropInfo(null);
      setSavedCurrentScan(false);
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
        setCameraOpen(false);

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
        }
      } catch (err: unknown) {
        pushToast({
          tone: 'danger',
          title: 'Could not open image',
          detail: err instanceof Error ? err.message : 'Try a JPEG, PNG, or WebP.',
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
      settings.localOnlyLocked,
      settings.modelTier,
    ],
  );

  const runLocalVideoScan = useCallback(
    async (file: File) => {
      setAnalyzing(true);
      setImageAnalysis(null);
      setDeepCheckResult(null);
      setSavedCurrentScan(false);
      try {
        const bundle = await analyzeVideoLocally({
          file,
          modelTier: settings.modelTier,
          modelVersion: settings.installedModelVersion || '1.0.0',
          maxFrames: 8,
        });
        setVideoAnalysis(bundle);
        setCameraOpen(false);
      } catch (err: unknown) {
        pushToast({
          tone: 'danger',
          title: 'Could not open video',
          detail: err instanceof Error ? err.message : 'Try an MP4, WebM, or MOV file.',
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
          pushToast({ tone: 'warning', title: 'Video must be under 120 MB' });
          return;
        }
        await runLocalVideoScan(file);
        return;
      }

      if (!file.type.startsWith('image/')) {
        pushToast({ tone: 'warning', title: 'Please choose an image or video' });
        return;
      }
      if (file.size > 25 * 1024 * 1024) {
        pushToast({ tone: 'warning', title: 'Image must be under 25 MB' });
        return;
      }
      const bytes = new Uint8Array(await file.arrayBuffer());
      await runLocalImageScan(bytes, file.name || 'image.png', file.type, 'upload');
    },
    [pushToast, runLocalImageScan, runLocalVideoScan],
  );

  const handleSampleClick = async (sample: SampleItem) => {
    setAnalyzing(true);
    try {
      const resp = await fetch(sample.url);
      if (!resp.ok) throw new Error('Sample unavailable');
      const bytes = new Uint8Array(await resp.arrayBuffer());
      await runLocalImageScan(bytes, sample.fileName, sample.mimeType, 'upload');
    } catch {
      setAnalyzing(false);
      pushToast({ tone: 'danger', title: 'Could not load sample' });
    }
  };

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
        provenanceSummary: (provenanceSummary || 'No provenance').slice(0, 1000),
        usedDeepCheck,
        createdAt: new Date().toISOString(),
      };
      try {
        await addDoc(collection(db, 'scanHistory'), record);
        setSavedCurrentScan(true);
        pushToast({ tone: 'success', title: 'Saved' });
      } catch (err: unknown) {
        handleFirestoreError(err, OperationType.CREATE, 'scanHistory');
      }
    } catch {
      pushToast({ tone: 'warning', title: 'Could not save' });
    } finally {
      setSavingHistory(false);
    }
  };

  const resetScan = () => {
    setImageAnalysis(null);
    setVideoAnalysis(null);
    setDeepCheckResult(null);
    setDeepCheckEngineLabel(null);
    setDeepCheckCropInfo(null);
    setSavedCurrentScan(false);
    setCameraOpen(false);
  };

  const handleReportWrong = () => {
    if (!imageAnalysis || !effectiveVerdict) return;
    openContributeWithDraft({
      fileName: imageAnalysis.fileName,
      mimeType: imageAnalysis.mimeType,
      rawBytes: imageAnalysis.rawBytes,
      suggestedMediaType: effectiveVerdict.mediaType,
      sourceMode: imageAnalysis.sourceMode,
      suggestedLabel:
        effectiveVerdict.band === 'VERIFIED_AI' || effectiveVerdict.band === 'LIKELY_AI'
          ? 'real'
          : 'ai',
      generatorHint: imageAnalysis.provenance.generators[0],
    });
  };

  const fileInputEl = (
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
  );

  // ACTIVE VIDEO RESULT
  if (videoAnalysis) {
    return (
      <>
        {fileInputEl}
        <VideoInspector
          bundle={videoAnalysis}
          onNewScan={resetScan}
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
      </>
    );
  }

  // ACTIVE IMAGE RESULT
  if (imageAnalysis && effectiveVerdict) {
    const isVerifiedC2pa =
      effectiveVerdict.band === 'VERIFIED_AI' && imageAnalysis.provenance.hasVerifiedAiProvenance;
    const displayPct =
      effectiveVerdict.band === 'LIKELY_REAL'
        ? Math.round((1 - effectiveVerdict.aiProbability) * 100)
        : Math.round(effectiveVerdict.aiProbability * 100);
    const statLabel = isVerifiedC2pa
      ? 'Verified by C2PA'
      : effectiveVerdict.band === 'LIKELY_REAL'
        ? `${displayPct}% real`
        : `${displayPct}% AI`;

    return (
      <div className="result-shell">
        {fileInputEl}
        <div className="result-grid">
          {/* Left: Distraction-Free Preview */}
          <div className="media-stage">
            <img src={imageAnalysis.previewDataUrl} alt={imageAnalysis.fileName} />

            <button
              type="button"
              className="floating-pill floating-close"
              onClick={resetScan}
              aria-label="Check another"
            >
              <X size={14} /> New
            </button>

            {imageAnalysis.provenance.hasC2pa && (
              <button
                type="button"
                className="floating-pill floating-c2pa"
                onClick={() => {
                  if (detailsRef.current) detailsRef.current.open = true;
                }}
              >
                <span className="c2pa-dot" aria-hidden="true">
                  cr
                </span>
                <span>C2PA</span>
              </button>
            )}
          </div>

          {/* Right: Clean Uncluttered Verdict Column */}
          <div className="verdict-column">
            <h1 className={`verdict-heading ${effectiveVerdict.band}`}>
              {humanVerdictTitle(effectiveVerdict.band)}
            </h1>

            <div className="verdict-stat-block">
              <span className="verdict-stat-text">{statLabel}</span>
              <div className="bar-track">
                <div
                  className={`bar-fill ${effectiveVerdict.band}`}
                  style={{ width: `${isVerifiedC2pa ? 100 : Math.max(4, displayPct)}%` }}
                />
              </div>
            </div>

            <p className="verdict-caption">
              {shortSummaryLine(effectiveVerdict, imageAnalysis)}
            </p>

            {hasConflict && (
              <p className="verdict-override-note">
                {imageAnalysis.provenance.hasVerifiedAiProvenance
                  ? 'C2PA signature overrides pixel estimate.'
                  : 'Camera metadata disagrees with pixel estimate.'}
              </p>
            )}

            <div className="verdict-actions">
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
              >
                {deepCheckResult ? (
                  <>
                    <Check size={15} /> Deep checked
                  </>
                ) : deepCheckBusy ? (
                  'Checking…'
                ) : (
                  'Deep Check'
                )}
              </button>

              <button type="button" className="btn" onClick={resetScan}>
                Check another
              </button>
            </div>

            {settings.localOnlyLocked && (
              <span style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
                Deep Check off in Settings
              </span>
            )}

            {/* Collapsed Details Drawer (Closed by Default!) */}
            <details className="details-drawer" ref={detailsRef}>
              <summary>
                Details <ChevronDown size={15} />
              </summary>

              <div className="details-content">
                <dl className="details-kv">
                  <dt>Provenance</dt>
                  <dd>
                    {imageAnalysis.provenance.hasVerifiedAiProvenance
                      ? `C2PA AI (${imageAnalysis.provenance.generators.join(', ') || 'signed'})`
                      : imageAnalysis.provenance.hasC2pa
                        ? 'C2PA present'
                        : imageAnalysis.provenance.cameraHints.length > 0
                          ? `EXIF (${imageAnalysis.provenance.cameraHints[0]})`
                          : 'None'}
                  </dd>

                  {(imageAnalysis.provenance.c2paSignatureStatus === 'signed_structure_present' ||
                    imageAnalysis.provenance.c2paSignatureStatus === 'unsigned_claim_only') && (
                    <>
                      <dt>C2PA</dt>
                      <dd>
                        {imageAnalysis.provenance.c2paSignatureStatus === 'signed_structure_present' ? (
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
                  <dd>{deepCheckEngineLabel ?? imageAnalysis.engineLabel}</dd>

                  <dt>Local model</dt>
                  <dd>
                    {imageAnalysis.engineLabel} · {Math.round(imageAnalysis.localMl.aiProbability * 100)}% AI
                  </dd>

                  <dt>Deep Check</dt>
                  <dd>
                    {deepCheckResult
                      ? `${Math.round(deepCheckResult.aiProbability * 100)}% AI`
                      : 'Not run'}
                  </dd>

                  <dt>SynthID</dt>
                  <dd>
                    {deepCheckResult
                      ? deepCheckResult.hasSynthId
                        ? 'Detected'
                        : 'Not detected'
                      : '—'}
                  </dd>

                  <dt>Type</dt>
                  <dd>{MEDIA_TYPE_LABELS[effectiveVerdict.mediaType]}</dd>

                  <dt>Resolution</dt>
                  <dd className="mono" style={{ fontSize: '12px' }}>
                    {(() => {
                      const dims = `${imageAnalysis.originalDimensions.width}×${imageAnalysis.originalDimensions.height}`;
                      const crops = deepCheckCropInfo?.cropCount ?? imageAnalysis.cropCount;
                      const nativeCrops =
                        deepCheckCropInfo?.nativeResolutionCrops ??
                        imageAnalysis.nativeResolutionCrops ??
                        0;
                      if (typeof crops === 'number' && crops > 0) {
                        const cropWord = crops === 1 ? 'crop' : 'crops';
                        return nativeCrops > 0
                          ? `${dims} · ${crops} ${cropWord} (${nativeCrops} native 1:1)`
                          : `${dims} · ${crops} ${cropWord}`;
                      }
                      return dims;
                    })()}
                  </dd>

                  <dt>SHA-256</dt>
                  <dd className="mono" style={{ fontSize: '11.5px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <span>{imageAnalysis.sha256.slice(0, 16)}…</span>
                    <button
                      type="button"
                      className="quiet-link"
                      aria-label="Copy SHA-256"
                      onClick={() => {
                        void navigator.clipboard?.writeText(imageAnalysis.sha256);
                        pushToast({ tone: 'info', title: 'Copied' });
                      }}
                    >
                      <Copy size={12} />
                    </button>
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
                    {savedCurrentScan ? 'Saved' : 'Save'}
                  </button>

                  <button type="button" className="quiet-link" onClick={handleReportWrong}>
                    Report wrong
                  </button>
                </div>

                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Probabilistic estimate, not legal proof.
                </span>
              </div>
            </details>
          </div>
        </div>

        <ConfirmDialog
          open={consentDialogOpen}
          title="Run Deep Check?"
          description="Sends an EXIF-stripped copy to our EU server for ephemeral RAM analysis and discards it immediately."
          confirmLabel="Continue"
          checkboxLabel="Don't ask again this session"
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
  }

  // CAMERA MODE
  if (cameraOpen) {
    return (
      <div className="idle-shell" style={{ justifyContent: 'flex-start', paddingTop: '20px' }}>
        {fileInputEl}
        <CameraScanner
          onCaptureAnalyzed={(bytes, name, hintScreen) => {
            void runLocalImageScan(bytes, name, 'image/jpeg', 'camera', hintScreen);
          }}
          onCancel={() => setCameraOpen(false)}
        />
      </div>
    );
  }

  // IDLE HOME SCREEN — Ultra-calm, <= 20 visible words total!
  return (
    <div className="idle-shell">
      {fileInputEl}

      <h1 className="idle-title">Real or AI?</h1>

      <div
        className={`drop-canvas ${dragging ? 'dragging' : ''}`}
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
        <Upload size={26} strokeWidth={1.75} className="drop-icon" aria-hidden="true" />
        <p className="drop-heading">
          {analyzing ? 'Checking…' : 'Drop an image or video'}
        </p>

        <div className="drop-buttons">
          <button
            type="button"
            className="btn btn-primary"
            disabled={analyzing}
            onClick={() => fileInputRef.current?.click()}
          >
            Choose file
          </button>
          <button
            type="button"
            className="btn"
            disabled={analyzing}
            onClick={() => setCameraOpen(true)}
          >
            <Camera size={16} strokeWidth={1.75} /> Camera
          </button>
        </div>

        <p className="drop-paste-hint">or paste</p>
      </div>

      <div className="try-row">
        <span className="try-label">Try:</span>
        <div className="try-thumbs">
          {SAMPLES.map((sample) => (
            <button
              key={sample.id}
              type="button"
              className="sample-thumb-btn"
              disabled={analyzing}
              onClick={() => void handleSampleClick(sample)}
            >
              <img src={sample.url} alt={sample.label} className="sample-thumb-img" />
              <span className="sample-thumb-caption">{sample.label}</span>
            </button>
          ))}
        </div>
      </div>

      <p className="get-app-line">
        Get the app:{' '}
        <a
          href="/apps"
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
            e.preventDefault();
            navigate('apps');
          }}
        >
          Android APK · Chrome · Firefox
        </a>
      </p>
    </div>
  );
};
