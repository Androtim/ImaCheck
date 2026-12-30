import React, { useEffect, useRef, useState } from 'react';
import {
  Award,
  CheckCircle2,
  Clock,
  FileCheck2,
  Lock,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react';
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
  type UserRole,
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

function roleDisplay(role: UserRole | undefined, hasPendingApp: boolean): {
  label: string;
  tone: string;
  desc: string;
} {
  if (role === 'admin') {
    return {
      label: 'Admin',
      tone: 'badge-accent',
      desc: 'Full moderation, contributor approval, and instant auto-trusted sample ingestion.',
    };
  }
  if (role === 'core_trusted') {
    return {
      label: 'Core Auto-Trusted',
      tone: 'badge-success',
      desc: 'Your verified samples immediately update the online analytic head and remain audit-logged for exact unlearning.',
    };
  }
  if (role === 'contributor') {
    return {
      label: 'Trusted Contributor',
      tone: 'badge-accent',
      desc: 'You can submit EXIF-stripped training samples into the moderated continual learning queue.',
    };
  }
  if (hasPendingApp) {
    return {
      label: 'Pending Review',
      tone: 'badge-warning',
      desc: 'Your Trusted Contributor application is awaiting review.',
    };
  }
  return {
    label: 'Standard Member',
    tone: '',
    desc: 'Apply below to become a Trusted Contributor and help improve detection across new generators.',
  };
}

function statusBadge(status: SubmissionDoc['status']): { label: string; cls: string } {
  switch (status) {
    case 'approved':
      return { label: 'Approved', cls: 'badge-success' };
    case 'auto_approved':
      return { label: 'Auto-Approved', cls: 'badge-accent' };
    case 'denied':
      return { label: 'Denied & Unlearned', cls: 'badge-danger' };
    case 'revoked_gdpr':
      return { label: 'Revoked (GDPR)', cls: 'badge-danger' };
    default:
      return { label: 'Pending Review', cls: 'badge-warning' };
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

  // Compute 64-dim forensic embedding from stripped pixels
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

  // Application form state
  const [applications, setApplications] = useState<ApplicationDoc[]>([]);
  const [reason, setReason] = useState('');
  const [appGdprConsent, setAppGdprConsent] = useState(false);
  const [submittingApp, setSubmittingApp] = useState(false);

  // Sample submission state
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

  // Auto-load draft transferred from Scanner's "Report / Contribute Label" shortcut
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

  // Scoped Firestore listeners for user's own applications & submissions
  useEffect(() => {
    if (!user) {
      setApplications([]);
      setMySubmissions([]);
      return;
    }

    const unsubs: Unsubscribe[] = [];
    const appQ = query(
      collection(db, 'contributorApplications'),
      where('ownerId', '==', user.uid),
      orderBy('createdAt', 'desc'),
      limit(5),
    );
    unsubs.push(
      onSnapshot(
        appQ,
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

    const subQ = query(
      collection(db, 'submissions'),
      where('ownerId', '==', user.uid),
      orderBy('createdAt', 'desc'),
      limit(25),
    );
    unsubs.push(
      onSnapshot(
        subQ,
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
  const tierInfo = roleDisplay(profile?.role, Boolean(latestPendingApp));

  const handleApply = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmedReason = reason.trim();
    if (!user || trimmedReason.length < 10 || !appGdprConsent) return;
    setSubmittingApp(true);
    try {
      const apiRes = await postContributorApplication(
        {
          reason: trimmedReason.slice(0, 2000),
          gdprConsent: true,
        },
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
        file.name || 'sample.jpg',
        file.type,
        'upload',
      );
      setPrepared(sample);
    } catch (err: unknown) {
      pushToast({
        tone: 'danger',
        title: 'Failed to prepare image',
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
      pushToast({
        tone: 'danger',
        title: 'Account restricted',
        detail: 'Submissions are currently disabled for your account.',
      });
      return;
    }
    setSubmittingSample(true);
    try {
      const payload = {
        label,
        mediaType,
        sourceMode: prepared.sourceMode,
        platformTag: platformTag.trim().slice(0, 64) || undefined,
        generatorHint: generatorHint.trim().slice(0, 64) || undefined,
        imageHash: prepared.imageHash,
        thumbnailDataUrl: prepared.thumbnailDataUrl,
        embedding: prepared.embedding,
        gdprConsent: true as const,
        exifStripped: true as const,
      };

      const apiRes = await postTrainingSubmission(payload, settings);
      if (!apiRes.ok) {
        pushToast({
          tone: 'danger',
          title: 'Submission failed',
          detail: apiRes.error || 'Unable to submit sample to the server.',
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
          ? 'Sample ingested into online model'
          : 'Training sample submitted',
        detail: apiRes.appliedToOnlineModel
          ? 'Auto-trusted contribution applied immediately and logged for audit/unlearning.'
          : 'EXIF-stripped sample added to the moderation review queue.',
      });
    } finally {
      setSubmittingSample(false);
    }
  };

  if (!user) {
    return (
      <section className="card" style={{ maxWidth: '680px', margin: '1rem auto' }}>
        <div style={{ display: 'grid', gap: '1rem' }}>
          <span className="badge badge-accent" style={{ width: 'fit-content' }}>
            <Award size={14} /> 2-Tier Trusted Contributor Program
          </span>
          <h1 className="section-title">Help Keep AI Detection Accurate</h1>
          <p style={{ margin: 0, color: 'var(--text-muted)' }}>
            Trusted Contributors submit verified, EXIF-stripped real and AI-generated samples to
            keep ImaCheck resilient against emerging generators. Every contribution requires
            explicit GDPR consent and supports exact mathematical unlearning on request.
          </p>
          <div className="callout callout-accent">
            <ShieldCheck size={18} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
            <span>
              <strong>Zero-EXIF Guarantee:</strong> GPS, camera serials, and personal metadata are
              stripped locally in your browser before any sample is transmitted.
            </span>
          </div>
          <div>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void triggerGoogleSignIn()}
            >
              Sign in with Google to Apply or Contribute
            </button>
          </div>
        </div>
      </section>
    );
  }

  return (
    <div style={{ display: 'grid', gap: '1.35rem' }}>
      <header className="section-header" style={{ marginBottom: 0 }}>
        <div>
          <h1 className="section-title">Trusted Contributor Portal</h1>
          <p className="section-subtitle">
            Manage your contributor trust tier and submit privacy-stripped training samples with
            verifiable GDPR Art. 17 unlearning support.
          </p>
        </div>
        <span className={`badge ${tierInfo.tone}`} style={{ fontSize: '0.84rem', padding: '0.35rem 0.85rem' }}>
          <Award size={15} /> {tierInfo.label}
        </span>
      </header>

      {/* Current Trust Tier Card */}
      <section className="card" aria-label="Contributor trust status">
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '1rem',
          }}
        >
          <div style={{ display: 'grid', gap: '0.3rem' }}>
            <strong style={{ fontSize: '1.02rem' }}>
              {profile?.displayName || user.displayName || user.email}
            </strong>
            <span style={{ fontSize: '0.88rem', color: 'var(--text-muted)' }}>{tierInfo.desc}</span>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <span className="badge mono">
              Daily quota: {profile?.dailyQuotaUsed ?? 0} / {profile?.rateLimitPerDay ?? 25}
            </span>
            {profile?.banned && (
              <span className="badge badge-danger">
                <ShieldAlert size={13} /> Restricted
              </span>
            )}
          </div>
        </div>
      </section>

      {/* Application Form (for non-contributors) */}
      {!canSubmitSamples && (
        <section className="card" aria-label="Apply to be a Trusted Contributor">
          {latestPendingApp ? (
            <div className="callout callout-warning">
              <Clock size={19} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
              <div>
                <strong>Application Pending Review</strong>
                <p style={{ margin: '0.25rem 0 0', fontSize: '0.88rem' }}>
                  Submitted on {new Date(latestPendingApp.createdAt).toLocaleString()}. Once
                  approved, the EXIF-stripped training submission workflow will unlock right here.
                </p>
              </div>
            </div>
          ) : (
            <form className="form-grid" onSubmit={(e) => void handleApply(e)}>
              <div>
                <h2 style={{ margin: 0, fontSize: '1.12rem' }}>
                  Apply to be a Trusted Contributor
                </h2>
                <p style={{ margin: '0.25rem 0 0', fontSize: '0.88rem', color: 'var(--text-muted)' }}>
                  Tell us about your familiarity with photography, digital art, or AI image
                  generators and why you would like to contribute labeled samples.
                </p>
              </div>

              <div className="field">
                <label className="field-label" htmlFor="contrib-reason">
                  Why would you like to join? (10–2,000 characters)
                </label>
                <textarea
                  id="contrib-reason"
                  className="textarea"
                  required
                  minLength={10}
                  maxLength={2000}
                  value={reason}
                  onChange={(e) => setReason(e.target.value)}
                  placeholder="Example: I test newly released diffusion and photography workflows and want to help reduce false positives on real camera RAW exports..."
                />
                <span className="field-hint">{reason.trim().length} / 2000 characters (minimum 10)</span>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={appGdprConsent}
                  onChange={(e) => setAppGdprConsent(e.target.checked)}
                  required
                />
                <span>
                  I consent under GDPR Art. 6(1)(a) to the processing of my application details for
                  Trusted Contributor moderation, and acknowledge I may export or erase my account
                  at any time in Settings.
                </span>
              </label>

              <div>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={submittingApp || reason.trim().length < 10 || !appGdprConsent}
                >
                  <Send size={15} /> {submittingApp ? 'Submitting…' : 'Submit Contributor Application'}
                </button>
              </div>
            </form>
          )}
        </section>
      )}

      {/* Approved Contributor: Submit Training Sample Workflow */}
      {canSubmitSamples && (
        <section className="card" aria-label="Submit training sample">
          <form className="form-grid" onSubmit={(e) => void handleSubmitSample(e)}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: '0.5rem',
              }}
            >
              <div>
                <h2 style={{ margin: 0, fontSize: '1.12rem' }}>Submit Labeled Training Sample</h2>
                <p style={{ margin: '0.2rem 0 0', fontSize: '0.86rem', color: 'var(--text-muted)' }}>
                  Images are automatically stripped of EXIF/GPS metadata on your device before
                  submission.
                </p>
              </div>
              <span className="badge badge-success">
                <Lock size={12} /> Client-Side EXIF Stripping Active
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
              <div
                className="dropzone"
                style={{ padding: '1.8rem 1rem' }}
                role="button"
                tabIndex={0}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
              >
                <div className="dropzone-icon" style={{ width: 46, height: 46 }}>
                  <Upload size={22} />
                </div>
                <strong>
                  {preparingSample
                    ? 'Stripping EXIF/GPS metadata & extracting 64-dim vector…'
                    : 'Choose an image to strip metadata & label'}
                </strong>
                <p style={{ margin: '0.35rem 0 0', fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                  Only a compact EXIF-stripped preview, SHA-256 hash, and 64-dim feature vector are
                  submitted.
                </p>
              </div>
            ) : (
              <div
                className="card-subtle"
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: '1rem',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                }}
              >
                <div style={{ display: 'flex', gap: '0.9rem', alignItems: 'center' }}>
                  <img
                    src={prepared.thumbnailDataUrl}
                    alt="Stripped training sample preview"
                    style={{
                      width: 84,
                      height: 84,
                      objectFit: 'cover',
                      borderRadius: '10px',
                      border: '1px solid var(--border)',
                    }}
                  />
                  <div style={{ display: 'grid', gap: '0.28rem' }}>
                    <strong style={{ fontSize: '0.92rem' }}>{prepared.fileName}</strong>
                    <span className="badge badge-success" style={{ width: 'fit-content' }}>
                      <FileCheck2 size={13} /> EXIF / GPS / Personal Metadata Stripped Locally
                    </span>
                    <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                      {formatBytes(prepared.rawByteLength)} → {formatBytes(prepared.strippedByteLength)}{' '}
                      • SHA-256 {prepared.imageHash.slice(0, 14)}…
                    </span>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Change Image
                </button>
              </div>
            )}

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                gap: '0.9rem',
              }}
            >
              <div className="field">
                <span className="field-label">Ground-Truth Label</span>
                <div className="mode-switch" role="group" aria-label="Ground truth label">
                  <button
                    type="button"
                    aria-pressed={label === 'ai'}
                    onClick={() => setLabel('ai')}
                    style={{ flex: 1 }}
                  >
                    <Sparkles size={14} /> AI-Generated
                  </button>
                  <button
                    type="button"
                    aria-pressed={label === 'real'}
                    onClick={() => setLabel('real')}
                    style={{ flex: 1 }}
                  >
                    <CheckCircle2 size={14} /> Real / Authentic
                  </button>
                </div>
              </div>

              <div className="field">
                <label className="field-label" htmlFor="sub-media-type">
                  Media Type
                </label>
                <select
                  id="sub-media-type"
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
                <label className="field-label" htmlFor="sub-platform">
                  Platform Tag (optional)
                </label>
                <input
                  id="sub-platform"
                  className="input"
                  maxLength={64}
                  value={platformTag}
                  onChange={(e) => setPlatformTag(e.target.value)}
                  placeholder="e.g., instagram, x, web, camera"
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="sub-generator">
                  Generator Hint (optional)
                </label>
                <input
                  id="sub-generator"
                  className="input"
                  maxLength={64}
                  value={generatorHint}
                  onChange={(e) => setGeneratorHint(e.target.value)}
                  placeholder="e.g., midjourney-v6, flux, firefly"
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
                <strong>Explicit GDPR Dataset Consent (Art. 6(1)(a)):</strong> I confirm this sample
                contains no private personal data, EXIF/GPS metadata has been stripped, and I
                consent to its use in ImaCheck continual model training. I understand I can trigger
                exact mathematical unlearning at any time via GDPR Account Deletion in Settings.
              </span>
            </label>

            <div>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={submittingSample || !prepared || !datasetConsent || Boolean(profile?.banned)}
              >
                <Send size={15} />{' '}
                {submittingSample
                  ? 'Submitting Sample…'
                  : profile?.role === 'core_trusted' || profile?.role === 'admin'
                    ? 'Submit & Auto-Ingest Sample'
                    : 'Submit Sample for Review'}
              </button>
            </div>
          </form>
        </section>
      )}

      {/* User's Own Submissions List */}
      <section className="card" aria-label="My submissions">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginBottom: '0.9rem',
          }}
        >
          <h2 style={{ margin: 0, fontSize: '1.05rem' }}>My Submissions</h2>
          <span className="badge">{mySubmissions.length} total</span>
        </div>

        {mySubmissions.length === 0 ? (
          <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-muted)' }}>
            No training samples submitted yet.
          </p>
        ) : (
          <div style={{ display: 'grid', gap: '0.65rem' }}>
            {mySubmissions.map((sub) => {
              const badge = statusBadge(sub.status);
              return (
                <div
                  key={sub.id}
                  className="card-subtle"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '0.85rem',
                    flexWrap: 'wrap',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                    {sub.thumbnailDataUrl ? (
                      <img
                        src={sub.thumbnailDataUrl}
                        alt="Submitted sample"
                        style={{
                          width: 52,
                          height: 52,
                          objectFit: 'cover',
                          borderRadius: '8px',
                          border: '1px solid var(--border)',
                        }}
                      />
                    ) : (
                      <div
                        style={{
                          width: 52,
                          height: 52,
                          borderRadius: '8px',
                          background: 'var(--bg-subtle)',
                          display: 'grid',
                          placeItems: 'center',
                        }}
                      >
                        <FileCheck2 size={18} />
                      </div>
                    )}
                    <div style={{ display: 'grid', gap: '0.2rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
                        <strong style={{ fontSize: '0.9rem' }}>
                          {sub.label === 'ai' ? 'AI-Generated' : 'Real / Authentic'}
                        </strong>
                        <span className="badge">{MEDIA_TYPE_LABELS[sub.mediaType]}</span>
                        {sub.generatorHint && (
                          <span className="badge mono">{sub.generatorHint}</span>
                        )}
                      </div>
                      <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-faint)' }}>
                        {new Date(sub.createdAt).toLocaleString()} • {sub.imageHash.slice(0, 12)}…
                      </span>
                    </div>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                    {sub.appliedToOnlineModel && (
                      <span className="badge badge-success">Active in Online Model</span>
                    )}
                    <span className={`badge ${badge.cls}`}>{badge.label}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
