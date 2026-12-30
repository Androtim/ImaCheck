import React, { useEffect, useRef, useState } from 'react';
import { Check, Upload } from 'lucide-react';
import {
  collection,
  limit,
  onSnapshot,
  orderBy,
  query,
  where,
  type Unsubscribe,
} from 'firebase/firestore';
import {
  extractLightweightImageFeatures,
  stripSensitiveMetadata,
  type MediaType,
} from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { postContributorApplication, postTrainingSubmission } from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import {
  computeSha256Hex,
  createThumbnailDataUrl,
  MEDIA_TYPE_LABELS,
} from '../lib/forensics';

interface ApplicationDoc {
  id: string;
  ownerId: string;
  reason: string;
  status: 'pending' | 'approved' | 'rejected';
  createdAt: string;
}

interface SubmissionDoc {
  id: string;
  ownerId: string;
  label: 'ai' | 'real';
  mediaType: MediaType;
  thumbnailDataUrl?: string;
  status: 'pending' | 'approved' | 'auto_approved' | 'denied' | 'revoked_gdpr';
  createdAt: string;
}

interface PreparedSample {
  fileName: string;
  imageHash: string;
  thumbnailDataUrl: string;
  embedding: number[];
  sourceMode: 'upload' | 'camera';
}

async function prepareStrippedSample(
  rawBytes: Uint8Array,
  fileName: string,
  mimeType: string,
  sourceMode: 'upload' | 'camera',
): Promise<PreparedSample> {
  const stripped = stripSensitiveMetadata(rawBytes);
  const imageHash = await computeSha256Hex(stripped);
  const thumbnailDataUrl = await createThumbnailDataUrl(stripped, mimeType, 280, 0.72);

  const copy = new Uint8Array(stripped.byteLength);
  copy.set(stripped);
  const blob = new Blob([copy.buffer], { type: mimeType || 'image/jpeg' });
  const url = URL.createObjectURL(blob);
  let embedding: number[] = [];
  try {
    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Could not decode image.'));
      img.src = url;
    });
    const maxSide = 384;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
    const w = Math.max(16, Math.round((img.naturalWidth || 1) * scale));
    const h = Math.max(16, Math.round((img.naturalHeight || 1) * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      ctx.drawImage(img, 0, 0, w, h);
      const data = ctx.getImageData(0, 0, w, h);
      embedding = Array.from(extractLightweightImageFeatures(data.data, w, h));
    }
  } finally {
    URL.revokeObjectURL(url);
  }

  return { fileName, imageHash, thumbnailDataUrl, embedding, sourceMode };
}

export const ContributorView: React.FC = () => {
  const {
    user,
    profile,
    settings,
    triggerGoogleSignIn,
    pendingContribution,
    setPendingContribution,
    pushToast,
  } = useApp();

  const [applications, setApplications] = useState<ApplicationDoc[]>([]);
  const [reason, setReason] = useState('');
  const [appConsent, setAppConsent] = useState(false);
  const [submittingApp, setSubmittingApp] = useState(false);

  const [mySubmissions, setMySubmissions] = useState<SubmissionDoc[]>([]);
  const [prepared, setPrepared] = useState<PreparedSample | null>(null);
  const [preparingSample, setPreparingSample] = useState(false);
  const [label, setLabel] = useState<'ai' | 'real'>('ai');
  const [mediaType, setMediaType] = useState<MediaType>('photo');
  const [generatorHint, setGeneratorHint] = useState('');
  const [datasetConsent, setDatasetConsent] = useState(false);
  const [submittingSample, setSubmittingSample] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!pendingContribution) return;
    let cancelled = false;
    setPreparingSample(true);
    void prepareStrippedSample(
      pendingContribution.rawBytes,
      pendingContribution.fileName,
      pendingContribution.mimeType,
      pendingContribution.sourceMode,
    )
      .then((sample) => {
        if (cancelled) return;
        setPrepared(sample);
        setMediaType(pendingContribution.suggestedMediaType);
        if (pendingContribution.suggestedLabel) setLabel(pendingContribution.suggestedLabel);
        if (pendingContribution.generatorHint) setGeneratorHint(pendingContribution.generatorHint);
        setPendingContribution(null);
      })
      .catch(() => {
        if (!cancelled) setPendingContribution(null);
      })
      .finally(() => {
        if (!cancelled) setPreparingSample(false);
      });
    return () => {
      cancelled = true;
    };
  }, [pendingContribution, setPendingContribution]);

  useEffect(() => {
    if (!user) {
      setApplications([]);
      setMySubmissions([]);
      return;
    }

    const unsubs: Unsubscribe[] = [];
    unsubs.push(
      onSnapshot(
        query(
          collection(db, 'contributorApplications'),
          where('ownerId', '==', user.uid),
          orderBy('createdAt', 'desc'),
          limit(5),
        ),
        (snap) => {
          setApplications(
            snap.docs.map((d) => ({ id: d.id, ...(d.data() as Omit<ApplicationDoc, 'id'>) })),
          );
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, 'contributorApplications');
          } catch {
            // logged
          }
        },
      ),
    );

    unsubs.push(
      onSnapshot(
        query(
          collection(db, 'submissions'),
          where('ownerId', '==', user.uid),
          orderBy('createdAt', 'desc'),
          limit(15),
        ),
        (snap) => {
          setMySubmissions(
            snap.docs.map((d) => ({ id: d.id, ...(d.data() as Omit<SubmissionDoc, 'id'>) })),
          );
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, 'submissions');
          } catch {
            // logged
          }
        },
      ),
    );

    return () => {
      for (const u of unsubs) u();
    };
  }, [user]);

  const latestPendingApp = applications.find((a) => a.status === 'pending');
  const canSubmitSamples =
    profile?.role === 'contributor' ||
    profile?.role === 'core_trusted' ||
    profile?.role === 'admin';

  const handleApply = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = reason.trim();
    if (!user || trimmed.length < 10 || !appConsent) return;
    setSubmittingApp(true);
    try {
      const res = await postContributorApplication(
        { reason: trimmed.slice(0, 2000), gdprConsent: true },
        settings,
      );
      if (!res.ok) {
        pushToast({ tone: 'danger', title: 'Could not submit', detail: res.error });
        return;
      }
      setReason('');
      setAppConsent(false);
      pushToast({ tone: 'success', title: 'Application sent' });
    } finally {
      setSubmittingApp(false);
    }
  };

  const handlePickSample = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      pushToast({ tone: 'warning', title: 'Choose a JPEG, PNG, or WebP' });
      return;
    }
    setPreparingSample(true);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const sample = await prepareStrippedSample(
        bytes,
        file.name || 'sample.jpg',
        file.type,
        'upload',
      );
      setPrepared(sample);
    } catch {
      pushToast({ tone: 'danger', title: 'Could not process image' });
    } finally {
      setPreparingSample(false);
    }
  };

  const handleSubmitSample = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user || !prepared || !datasetConsent || profile?.banned) return;
    setSubmittingSample(true);
    try {
      const res = await postTrainingSubmission(
        {
          label,
          mediaType,
          sourceMode: prepared.sourceMode,
          generatorHint: generatorHint.trim().slice(0, 64) || undefined,
          imageHash: prepared.imageHash,
          thumbnailDataUrl: prepared.thumbnailDataUrl,
          embedding: prepared.embedding,
          gdprConsent: true,
          exifStripped: true,
        },
        settings,
      );
      if (!res.ok) {
        pushToast({ tone: 'danger', title: 'Submission failed', detail: res.error });
        return;
      }
      setPrepared(null);
      setGeneratorHint('');
      setDatasetConsent(false);
      pushToast({
        tone: 'success',
        title: res.appliedToOnlineModel ? 'Added to model' : 'Submitted for review',
      });
    } finally {
      setSubmittingSample(false);
    }
  };

  return (
    <div className="page-centered">
      <h1 className="page-title">Help train ImaCheck</h1>
      <p className="page-sub">Send labeled examples to improve detection.</p>

      <div style={{ display: 'flex', gap: '8px', marginTop: '16px', flexWrap: 'wrap' }}>
        <span className={`pill-tag ${profile?.role === 'contributor' ? 'real' : ''}`}>
          Reviewed
        </span>
        <span
          className={`pill-tag ${
            profile?.role === 'core_trusted' || profile?.role === 'admin' ? 'real' : ''
          }`}
        >
          Auto-trusted
        </span>
      </div>

      {/* Signed-out: single clean button */}
      {!user && (
        <div style={{ marginTop: '28px' }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => void triggerGoogleSignIn()}
          >
            Sign in with Google
          </button>
        </div>
      )}

      {/* Signed-in: Apply */}
      {user && !canSubmitSamples && (
        <div className="group-section">
          {latestPendingApp ? (
            <div className="group-list">
              <div className="group-row">
                <div>
                  <div className="row-title">Application pending</div>
                  <div className="row-sub">
                    Sent {new Date(latestPendingApp.createdAt).toLocaleDateString()}
                  </div>
                </div>
                <span className="pill-tag uncertain">Pending</span>
              </div>
            </div>
          ) : (
            <form className="group-list" onSubmit={(e) => void handleApply(e)}>
              <div className="group-row-stack">
                <div className="row-title">Request access</div>
                <textarea
                  className="textarea"
                  required
                  minLength={10}
                  maxLength={2000}
                  value={reason}
                  onChange={(e) => setReason(e.target.value)}
                  placeholder="Tell us briefly why you'd like to contribute…"
                />
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={appConsent}
                    onChange={(e) => setAppConsent(e.target.checked)}
                    required
                  />
                  <span>I consent to review of this application (GDPR).</span>
                </label>
                <div>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={submittingApp || reason.trim().length < 10 || !appConsent}
                  >
                    {submittingApp ? 'Sending…' : 'Apply'}
                  </button>
                </div>
              </div>
            </form>
          )}
        </div>
      )}

      {/* Signed-in Contributor: Submit Sample */}
      {user && canSubmitSamples && (
        <>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="sr-only"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handlePickSample(f);
              e.target.value = '';
            }}
          />

          <form className="group-section" onSubmit={(e) => void handleSubmitSample(e)}>
            <div className="group-list">
              <div className="group-row-stack">
                {!prepared ? (
                  <button
                    type="button"
                    className="btn"
                    style={{ width: '100%' }}
                    disabled={preparingSample}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload size={15} /> {preparingSample ? 'Stripping EXIF…' : 'Choose image'}
                  </button>
                ) : (
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      <img
                        src={prepared.thumbnailDataUrl}
                        alt=""
                        style={{ width: 52, height: 52, borderRadius: '10px', objectFit: 'cover' }}
                      />
                      <div>
                        <div className="row-title" style={{ fontSize: '13.5px' }}>
                          {prepared.fileName}
                        </div>
                        <span className="pill-tag real" style={{ marginTop: '4px', padding: '2px 8px', fontSize: '11.5px' }}>
                          <Check size={12} /> EXIF stripped
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      Change
                    </button>
                  </div>
                )}

                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
                  <div className="segmented" role="group" aria-label="Label">
                    <button
                      type="button"
                      className="segmented-btn"
                      aria-pressed={label === 'ai'}
                      onClick={() => setLabel('ai')}
                    >
                      AI
                    </button>
                    <button
                      type="button"
                      className="segmented-btn"
                      aria-pressed={label === 'real'}
                      onClick={() => setLabel('real')}
                    >
                      Real
                    </button>
                  </div>

                  <select
                    aria-label="Media type"
                    className="select"
                    style={{ width: 'auto', padding: '7px 10px' }}
                    value={mediaType}
                    onChange={(e) => setMediaType(e.target.value as MediaType)}
                  >
                    {(Object.keys(MEDIA_TYPE_LABELS) as MediaType[]).map((mt) => (
                      <option key={mt} value={mt}>
                        {MEDIA_TYPE_LABELS[mt]}
                      </option>
                    ))}
                  </select>
                </div>

                <input
                  className="input"
                  maxLength={64}
                  value={generatorHint}
                  onChange={(e) => setGeneratorHint(e.target.value)}
                  placeholder="Generator or camera (optional)"
                />

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={datasetConsent}
                    onChange={(e) => setDatasetConsent(e.target.checked)}
                    required
                  />
                  <span>I consent to use this EXIF-stripped image for training (removable anytime).</span>
                </label>

                <div>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={submittingSample || !prepared || !datasetConsent || Boolean(profile?.banned)}
                  >
                    {submittingSample ? 'Submitting…' : 'Submit'}
                  </button>
                </div>
              </div>
            </div>
          </form>

          {mySubmissions.length > 0 && (
            <div className="group-section">
              <div className="group-label">Recent</div>
              <div className="group-list">
                {mySubmissions.map((sub) => (
                  <div key={sub.id} className="group-row">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                      {sub.thumbnailDataUrl && (
                        <img
                          src={sub.thumbnailDataUrl}
                          alt=""
                          style={{ width: 38, height: 38, borderRadius: '8px', objectFit: 'cover' }}
                        />
                      )}
                      <div>
                        <div className="row-title" style={{ fontSize: '13.5px' }}>
                          {sub.label === 'ai' ? 'AI' : 'Real'} · {MEDIA_TYPE_LABELS[sub.mediaType]}
                        </div>
                        <div className="row-sub" style={{ fontSize: '12px' }}>
                          {new Date(sub.createdAt).toLocaleDateString()}
                        </div>
                      </div>
                    </div>
                    <span
                      className={`pill-tag ${
                        sub.status === 'approved' || sub.status === 'auto_approved'
                          ? 'real'
                          : sub.status === 'denied' || sub.status === 'revoked_gdpr'
                            ? 'ai'
                            : 'uncertain'
                      }`}
                    >
                      {sub.status.replace('_', ' ')}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
