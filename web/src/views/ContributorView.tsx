import React, { useEffect, useRef, useState } from 'react';
import { FileCheck, Send, Upload } from 'lucide-react';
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
  formatBytes,
  MEDIA_TYPE_LABELS,
} from '../lib/forensics';

interface ApplicationDoc {
  id: string;
  ownerId: string;
  email: string;
  displayName?: string;
  reason: string;
  status: 'pending' | 'approved' | 'rejected';
  createdAt: string;
}

interface SubmissionDoc {
  id: string;
  ownerId: string;
  label: 'ai' | 'real';
  mediaType: MediaType;
  sourceMode: 'upload' | 'camera' | 'extension' | 'overlay';
  platformTag?: string;
  generatorHint?: string;
  imageHash: string;
  thumbnailDataUrl?: string;
  status: 'pending' | 'approved' | 'auto_approved' | 'denied' | 'revoked_gdpr';
  appliedToOnlineModel: boolean;
  gdprConsent: boolean;
  exifStripped: boolean;
  createdAt: string;
}

interface PreparedSample {
  fileName: string;
  mimeType: string;
  rawByteLength: number;
  strippedByteLength: number;
  imageHash: string;
  thumbnailDataUrl: string;
  embedding: number[];
  sourceMode: 'upload' | 'camera';
}

function statusStamp(status: SubmissionDoc['status']): { label: string; cls: string } {
  switch (status) {
    case 'approved':
      return { label: 'Approved', cls: 'stamp stamp-likely-real' };
    case 'auto_approved':
      return { label: 'Auto-Approved', cls: 'stamp stamp-likely-real' };
    case 'denied':
      return { label: 'Denied · Unlearned', cls: 'stamp stamp-likely-ai' };
    case 'revoked_gdpr':
      return { label: 'Revoked (GDPR)', cls: 'stamp stamp-likely-ai' };
    default:
      return { label: 'Pending', cls: 'stamp stamp-uncertain' };
  }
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
      img.onerror = () => reject(new Error('Could not decode stripped image.'));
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

  return {
    fileName,
    mimeType,
    rawByteLength: rawBytes.byteLength,
    strippedByteLength: stripped.byteLength,
    imageHash,
    thumbnailDataUrl,
    embedding,
    sourceMode,
  };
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
  const [appGdprConsent, setAppGdprConsent] = useState(false);
  const [submittingApp, setSubmittingApp] = useState(false);

  const [mySubmissions, setMySubmissions] = useState<SubmissionDoc[]>([]);
  const [prepared, setPrepared] = useState<PreparedSample | null>(null);
  const [preparingSample, setPreparingSample] = useState(false);
  const [label, setLabel] = useState<'ai' | 'real'>('ai');
  const [mediaType, setMediaType] = useState<MediaType>('photo');
  const [platformTag, setPlatformTag] = useState('');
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
          limit(25),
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
    const trimmedReason = reason.trim();
    if (!user || trimmedReason.length < 10 || !appGdprConsent) return;
    setSubmittingApp(true);
    try {
      const apiRes = await postContributorApplication(
        { reason: trimmedReason.slice(0, 2000), gdprConsent: true },
        settings,
      );
      if (!apiRes.ok) {
        pushToast({
          tone: 'danger',
          title: 'Application could not be submitted',
          detail: apiRes.error || 'Please verify your connection and try again.',
        });
        return;
      }
      setReason('');
      setAppGdprConsent(false);
      pushToast({
        tone: 'success',
        title: 'Contributor application submitted',
        detail: 'An administrator will review your request shortly.',
      });
    } finally {
      setSubmittingApp(false);
    }
  };

  const handlePickSampleFile = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      pushToast({ tone: 'warning', title: 'Select a JPEG, PNG, or WebP image' });
      return;
    }
    setPreparingSample(true);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const sample = await prepareStrippedSample(
        bytes,
        file.name || 'specimen.jpg',
        file.type,
        'upload',
      );
      setPrepared(sample);
    } catch (err: unknown) {
      pushToast({
        tone: 'danger',
        title: 'Failed to prepare specimen',
        detail: err instanceof Error ? err.message : 'Invalid image data.',
      });
    } finally {
      setPreparingSample(false);
    }
  };

  const handleSubmitSample = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user || !prepared || !datasetConsent) return;
    if (profile?.banned) {
      pushToast({ tone: 'danger', title: 'Account restricted from submitting samples' });
      return;
    }
    setSubmittingSample(true);
    try {
      const apiRes = await postTrainingSubmission(
        {
          label,
          mediaType,
          sourceMode: prepared.sourceMode,
          platformTag: platformTag.trim().slice(0, 64) || undefined,
          generatorHint: generatorHint.trim().slice(0, 64) || undefined,
          imageHash: prepared.imageHash,
          thumbnailDataUrl: prepared.thumbnailDataUrl,
          embedding: prepared.embedding,
          gdprConsent: true,
          exifStripped: true,
        },
        settings,
      );
      if (!apiRes.ok) {
        pushToast({
          tone: 'danger',
          title: 'Submission failed',
          detail: apiRes.error || 'Unable to submit specimen to the server.',
        });
        return;
      }

      setPrepared(null);
      setPlatformTag('');
      setGeneratorHint('');
      setDatasetConsent(false);

      pushToast({
        tone: 'success',
        title: apiRes.appliedToOnlineModel
          ? 'Applied to online analytic head'
          : 'Specimen queued for review',
        detail: apiRes.appliedToOnlineModel
          ? 'Logged in audit feed with exact unlearning support.'
          : 'EXIF-stripped specimen added to the moderation queue.',
      });
    } finally {
      setSubmittingSample(false);
    }
  };

  return (
    <div className="page-contribute">
      <header>
        <h1 className="page-h1">Contribute verified specimens.</h1>
        <p className="page-subtitle">
          Help calibrate ImaCheck against emerging image and video generators. All uploads are
          stripped of EXIF and GPS metadata locally before leaving your device.
        </p>
      </header>

      {/* Side-by-Side 2-Column Trust Tier Ledger */}
      <section className="tier-ledger" aria-label="Contributor trust tiers">
        <div className="tier-col">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
            <span className="instrument-label">TIER 01 · TRUSTED CONTRIBUTOR</span>
            {profile?.role === 'contributor' && <span className="stamp stamp-likely-real">Your Tier</span>}
          </div>
          <strong style={{ fontSize: '15px' }}>Moderated Review Queue</strong>
          <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '13.5px', color: 'var(--text-secondary)', display: 'grid', gap: '4px' }}>
            <li>Submit EXIF-stripped labeled real or AI specimens.</li>
            <li>Reviewed by a human moderator before ingestion.</li>
            <li>Merged into the online analytic head upon approval.</li>
          </ul>
          <div className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)', marginTop: '4px' }}>
            Quota: 20/day · Moderation: Required
          </div>
        </div>

        <div className="tier-col">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
            <span className="instrument-label">TIER 02 · CORE AUTO-TRUSTED</span>
            {(profile?.role === 'core_trusted' || profile?.role === 'admin') && (
              <span className="stamp stamp-likely-real">Your Tier</span>
            )}
          </div>
          <strong style={{ fontSize: '15px' }}>Instant Online Layer + Post-Hoc Audit</strong>
          <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '13.5px', color: 'var(--text-secondary)', display: 'grid', gap: '4px' }}>
            <li>Granted to vetted domain specialists and reviewers.</li>
            <li>Specimens immediately adapt the live online analytic head.</li>
            <li>Every update is audit-logged and supports exact mathematical unlearning.</li>
          </ul>
          <div className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)', marginTop: '4px' }}>
            Quota: High · Moderation: Post-hoc Audit &amp; Unlearn
          </div>
        </div>
      </section>

      {/* SIGNED-OUT STATE: Exactly ONE clean editorial auth gate */}
      {!user && (
        <div className="auth-gate-bar">
          <span style={{ fontSize: '14px', color: 'var(--text-secondary)' }}>
            Sign in to apply for Trusted Contributor access or submit verified specimens.
          </span>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => void triggerGoogleSignIn()}
          >
            Sign in with Google
          </button>
        </div>
      )}

      {/* SIGNED-IN ROLE-AWARE WORKSPACE */}
      {user && !canSubmitSamples && (
        <section className="section-rule" style={{ marginTop: '28px' }}>
          {latestPendingApp ? (
            <div className="panel panel-pad" style={{ display: 'grid', gap: '8px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                <span className="stamp stamp-uncertain">PENDING REVIEW</span>
                <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Submitted {new Date(latestPendingApp.createdAt).toLocaleString()}
                </span>
              </div>
              <p style={{ margin: 0, fontSize: '14px', color: 'var(--text-secondary)' }}>
                “{latestPendingApp.reason}”
              </p>
            </div>
          ) : (
            <form className="form-stack" onSubmit={(e) => void handleApply(e)} style={{ maxWidth: '680px' }}>
              <div>
                <h2 className="section-h2">Apply for Contributor Access</h2>
                <p style={{ margin: '4px 0 0', fontSize: '13.5px', color: 'var(--text-secondary)' }}>
                  Share your verification background with photography, digital illustration, or
                  generative AI models.
                </p>
              </div>

              <div className="field">
                <label className="field-label" htmlFor="contrib-reason">
                  Verification Background &amp; Motivation
                </label>
                <textarea
                  id="contrib-reason"
                  className="textarea"
                  required
                  minLength={10}
                  maxLength={2000}
                  value={reason}
                  onChange={(e) => setReason(e.target.value)}
                  placeholder="Example: I test newly released diffusion models alongside camera RAW photographs and want to help reduce false positives."
                />
                <span className="field-hint mono">
                  {reason.trim().length} / 2000 characters (minimum 10)
                </span>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={appGdprConsent}
                  onChange={(e) => setAppGdprConsent(e.target.checked)}
                  required
                />
                <span>
                  I consent under GDPR Art. 6(1)(a) to processing my application for contributor
                  review.
                </span>
              </label>

              <div>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={submittingApp || reason.trim().length < 10 || !appGdprConsent}
                >
                  <Send size={14} strokeWidth={1.5} />{' '}
                  {submittingApp ? 'Submitting…' : 'Submit Application'}
                </button>
              </div>
            </form>
          )}
        </section>
      )}

      {user && canSubmitSamples && (
        <>
          <section className="panel panel-pad" style={{ marginTop: '24px' }} aria-label="Submit training specimen">
            <form className="form-stack" onSubmit={(e) => void handleSubmitSample(e)}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: '12px', flexWrap: 'wrap' }}>
                <h2 className="section-h2">Submit Labeled Specimen</h2>
                <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Quota: {profile?.dailyQuotaUsed ?? 0} / {profile?.rateLimitPerDay ?? 20} today
                </span>
              </div>

              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handlePickSampleFile(file);
                  e.target.value = '';
                }}
              />

              {!prepared ? (
                <div className="dropzone" style={{ padding: '24px 16px' }}>
                  <p className="dropzone-title">
                    {preparingSample
                      ? 'Stripping EXIF/GPS & computing 64-dim forensic vector…'
                      : 'Select an image specimen to strip metadata locally'}
                  </p>
                  <div className="dropzone-actions">
                    <button
                      type="button"
                      className="btn"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      <Upload size={14} strokeWidth={1.5} /> Select Image
                    </button>
                  </div>
                </div>
              ) : (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '14px',
                    flexWrap: 'wrap',
                    padding: '12px 14px',
                    border: '1px solid var(--border)',
                    borderRadius: 'var(--radius-sm)',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                    <img
                      src={prepared.thumbnailDataUrl}
                      alt="EXIF-stripped preview"
                      style={{
                        width: 64,
                        height: 64,
                        objectFit: 'cover',
                        borderRadius: 'var(--radius-xs)',
                        border: '1px solid var(--border)',
                      }}
                    />
                    <div style={{ display: 'grid', gap: '3px' }}>
                      <strong style={{ fontSize: '13.5px' }}>{prepared.fileName}</strong>
                      <span
                        className="mono"
                        style={{
                          fontSize: '11.5px',
                          color: 'var(--verdict-real)',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '5px',
                        }}
                      >
                        <FileCheck size={13} strokeWidth={1.5} />
                        EXIF/GPS stripped · {formatBytes(prepared.rawByteLength)} →{' '}
                        {formatBytes(prepared.strippedByteLength)} · SHA-256:{' '}
                        {prepared.imageHash.slice(0, 8)}…{prepared.imageHash.slice(-4)}
                      </span>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Replace
                  </button>
                </div>
              )}

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
                  gap: '14px',
                }}
              >
                <div className="field">
                  <span className="field-label">Ground Truth</span>
                  <div className="segmented" role="group" aria-label="Ground truth label">
                    <button
                      type="button"
                      className="segmented-btn"
                      aria-pressed={label === 'ai'}
                      onClick={() => setLabel('ai')}
                      style={{ flex: 1 }}
                    >
                      AI-Generated
                    </button>
                    <button
                      type="button"
                      className="segmented-btn"
                      aria-pressed={label === 'real'}
                      onClick={() => setLabel('real')}
                      style={{ flex: 1 }}
                    >
                      Real / Authentic
                    </button>
                  </div>
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="contrib-media">
                    Media Type
                  </label>
                  <select
                    id="contrib-media"
                    className="select"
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

                <div className="field">
                  <label className="field-label" htmlFor="contrib-gen">
                    Generator / Camera (optional)
                  </label>
                  <input
                    id="contrib-gen"
                    className="input"
                    maxLength={64}
                    value={generatorHint}
                    onChange={(e) => setGeneratorHint(e.target.value)}
                    placeholder="e.g. Flux 2, Midjourney v7, Leica M11"
                  />
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="contrib-platform">
                    Source Platform (optional)
                  </label>
                  <input
                    id="contrib-platform"
                    className="input"
                    maxLength={64}
                    value={platformTag}
                    onChange={(e) => setPlatformTag(e.target.value)}
                    placeholder="e.g. web, camera, instagram"
                  />
                </div>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={datasetConsent}
                  onChange={(e) => setDatasetConsent(e.target.checked)}
                  required
                />
                <span>
                  <strong>Explicit GDPR Art. 6(1)(a) Consent:</strong> I confirm EXIF/GPS metadata
                  has been stripped, no personal private data is included, and I consent to
                  continual model training with full Art. 17 right to exact mathematical unlearning.
                </span>
              </label>

              <div>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={submittingSample || !prepared || !datasetConsent || Boolean(profile?.banned)}
                >
                  <Send size={14} strokeWidth={1.5} />
                  {submittingSample
                    ? 'Submitting…'
                    : profile?.role === 'core_trusted' || profile?.role === 'admin'
                      ? 'Submit & Apply to Online Head'
                      : 'Submit for Review'}
                </button>
              </div>
            </form>
          </section>

          {/* My Submissions Ledger */}
          <section className="section-rule" style={{ marginTop: '32px' }} aria-label="My submissions">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'baseline',
                marginBottom: '12px',
              }}
            >
              <h2 className="section-h2">My Submissions</h2>
              <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                {mySubmissions.length} recorded
              </span>
            </div>

            {mySubmissions.length === 0 ? (
              <p style={{ margin: 0, fontSize: '13.5px', color: 'var(--text-secondary)' }}>
                No specimens submitted yet.
              </p>
            ) : (
              <div className="editorial-table-wrap">
                <table className="editorial-table">
                  <thead>
                    <tr>
                      <th scope="col">Preview</th>
                      <th scope="col">Hash</th>
                      <th scope="col">Label</th>
                      <th scope="col">Media Type</th>
                      <th scope="col">Status</th>
                      <th scope="col">Online Head</th>
                      <th scope="col">Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mySubmissions.map((sub) => {
                      const st = statusStamp(sub.status);
                      return (
                        <tr key={sub.id}>
                          <td>
                            {sub.thumbnailDataUrl ? (
                              <img
                                src={sub.thumbnailDataUrl}
                                alt=""
                                style={{
                                  width: 40,
                                  height: 40,
                                  objectFit: 'cover',
                                  borderRadius: 'var(--radius-xs)',
                                  border: '1px solid var(--border)',
                                  display: 'block',
                                }}
                              />
                            ) : (
                              <span className="mono" style={{ color: 'var(--text-muted)' }}>—</span>
                            )}
                          </td>
                          <td className="mono" style={{ fontSize: '12px' }}>
                            {sub.imageHash.slice(0, 10)}
                          </td>
                          <td>
                            <span
                              className={
                                sub.label === 'ai'
                                  ? 'stamp stamp-likely-ai'
                                  : 'stamp stamp-likely-real'
                              }
                            >
                              {sub.label.toUpperCase()}
                            </span>
                          </td>
                          <td>{MEDIA_TYPE_LABELS[sub.mediaType]}</td>
                          <td>
                            <span className={st.cls}>{st.label}</span>
                          </td>
                          <td className="mono" style={{ fontSize: '12px' }}>
                            {sub.appliedToOnlineModel ? 'Applied' : '—'}
                          </td>
                          <td className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                            {new Date(sub.createdAt).toLocaleDateString()}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
};
