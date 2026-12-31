import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Ban,
  Check,
  Cpu,
  Maximize2,
  Play,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  collection,
  limit,
  onSnapshot,
  orderBy,
  query,
  type Unsubscribe,
} from 'firebase/firestore';
import type { MediaType, UserRole } from '@imacheck/core';
import { useApp, type UserProfileDoc } from '../context/AppContext';
import { ConfirmDialog } from '../components/ConfirmDialog';
import {
  fetchAdminConsolidationStatus,
  fetchAdminSubmissionImageUrl,
  postAdminConsolidationConfig,
  postAdminConsolidationTrigger,
  postAdminDecideApplication,
  postAdminDecideSubmission,
  postAdminModerateUser,
  type ConsolidationPlan,
  type ConsolidationStatus,
} from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import { MEDIA_TYPE_LABELS } from '../lib/forensics';

type AdminTab = 'submissions' | 'applications' | 'contributors';

interface ApplicationRecord {
  id: string;
  ownerId: string;
  email: string;
  displayName?: string;
  reason: string;
  status: 'pending' | 'approved' | 'rejected';
  createdAt: string;
}

interface SubmissionRecordDoc {
  id: string;
  ownerId: string;
  label: 'ai' | 'real';
  mediaType: MediaType;
  sourceMode: 'upload' | 'camera' | 'extension' | 'overlay';
  generatorHint?: string;
  imageHash: string;
  thumbnailDataUrl?: string;
  status: 'pending' | 'approved' | 'auto_approved' | 'denied' | 'revoked_gdpr';
  appliedToOnlineModel: boolean;
  createdAt: string;
}

const ROLE_LABELS: Record<UserRole, string> = {
  user: 'Standard',
  contributor: 'Needs Review',
  core_trusted: 'Auto-Approve',
  admin: 'Admin',
};

const TIER_OPTIONS: Array<{ role: 'user' | 'contributor' | 'core_trusted'; label: string }> = [
  { role: 'user', label: 'Standard' },
  { role: 'contributor', label: 'Needs Review' },
  { role: 'core_trusted', label: 'Auto-Approve' },
];

const THRESHOLD_OPTIONS = [100, 250, 500] as const;

function formatPlanLabel(plan: ConsolidationPlan): string {
  if (plan.action === 'upgrade_backbone') {
    return `Upgrade → ${plan.teacherBackbone} ${plan.teacherParamsM}M`;
  }
  if (plan.action === 'expand_head_and_lora') {
    return `Expand head ${plan.headHiddenDim}-d + residual`;
  }
  return `LoRA r=${plan.loraRank} merge`;
}

export const AdminView: React.FC = () => {
  const { user, profile, settings, navigate, pushToast } = useApp();

  const [activeTab, setActiveTab] = useState<AdminTab>('submissions');
  const [applications, setApplications] = useState<ApplicationRecord[]>([]);
  const [submissions, setSubmissions] = useState<SubmissionRecordDoc[]>([]);
  const [users, setUsers] = useState<UserProfileDoc[]>([]);

  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [pendingDenySub, setPendingDenySub] = useState<SubmissionRecordDoc | null>(null);
  const [pendingBanUser, setPendingBanUser] = useState<UserProfileDoc | null>(null);
  const [rateDrafts, setRateDrafts] = useState<Record<string, string>>({});

  // Full-Resolution Image Lightbox State
  const [lightboxSub, setLightboxSub] = useState<SubmissionRecordDoc | null>(null);
  const [lightboxImageUrl, setLightboxImageUrl] = useState<string | null>(null);
  const [lightboxResolution, setLightboxResolution] = useState<string | null>(null);
  const [lightboxLoading, setLightboxLoading] = useState(false);
  const [lightboxZoomed, setLightboxZoomed] = useState(false);
  const [lightboxNaturalWidth, setLightboxNaturalWidth] = useState<number>(0);
  const lightboxRef = useRef<HTMLDialogElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  // Model Consolidation & Auto-Scaling State
  const [consolidation, setConsolidation] = useState<ConsolidationStatus | null>(null);
  const [consolidationBusy, setConsolidationBusy] = useState(false);

  const isAdmin = Boolean(user && profile?.role === 'admin');

  const userEmailById = useMemo(() => {
    const map = new Map<string, string>();
    for (const u of users) {
      map.set(u.ownerId, u.email);
    }
    return map;
  }, [users]);

  useEffect(() => {
    if (!isAdmin) {
      setApplications([]);
      setSubmissions([]);
      setUsers([]);
      return;
    }

    const unsubs: Unsubscribe[] = [];
    unsubs.push(
      onSnapshot(
        query(collection(db, 'contributorApplications'), orderBy('createdAt', 'desc'), limit(60)),
        (snap) => {
          setApplications(
            snap.docs.map((d) => ({ id: d.id, ...(d.data() as Omit<ApplicationRecord, 'id'>) })),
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
        query(collection(db, 'submissions'), orderBy('createdAt', 'desc'), limit(120)),
        (snap) => {
          setSubmissions(
            snap.docs.map((d) => ({
              id: d.id,
              ...(d.data() as Omit<SubmissionRecordDoc, 'id'>),
            })),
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

    unsubs.push(
      onSnapshot(
        query(collection(db, 'userProfiles'), orderBy('updatedAt', 'desc'), limit(100)),
        (snap) => {
          setUsers(snap.docs.map((d) => d.data() as UserProfileDoc));
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, 'userProfiles');
          } catch {
            // logged
          }
        },
      ),
    );

    return () => {
      for (const u of unsubs) u();
    };
  }, [isAdmin]);

  // Fetch Model Consolidation & Auto-Scaling status when admin opens console
  useEffect(() => {
    if (!isAdmin) {
      setConsolidation(null);
      return;
    }
    let active = true;
    void fetchAdminConsolidationStatus(settings).then((res) => {
      if (active && res.ok && res.status) setConsolidation(res.status);
    });
    return () => {
      active = false;
    };
  }, [isAdmin, settings.customServerUrl, settings.customApiKey]);

  // Gently poll consolidation status while an L4 job is actively running
  useEffect(() => {
    if (!isAdmin || consolidation?.activeJob?.state !== 'running') return;
    const timer = window.setInterval(() => {
      void fetchAdminConsolidationStatus(settings).then((res) => {
        if (res.ok && res.status) setConsolidation(res.status);
      });
    }, 15000);
    return () => window.clearInterval(timer);
  }, [isAdmin, consolidation?.activeJob?.state, settings]);

  const revokeLightboxUrl = () => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
  };

  // Manage Lightbox native <dialog> + authenticated full-res image fetch + clean ObjectURL revocation
  useEffect(() => {
    const dialog = lightboxRef.current;
    if (!lightboxSub) {
      if (dialog?.open) dialog.close();
      revokeLightboxUrl();
      setLightboxImageUrl(null);
      setLightboxResolution(null);
      setLightboxZoomed(false);
      setLightboxNaturalWidth(0);
      return;
    }

    if (dialog && !dialog.open) dialog.showModal();
    setLightboxZoomed(false);
    setLightboxNaturalWidth(0);
    setLightboxResolution(null);
    setLightboxImageUrl(lightboxSub.thumbnailDataUrl || null);
    setLightboxLoading(true);

    let cancelled = false;
    void fetchAdminSubmissionImageUrl(lightboxSub.id, settings).then((res) => {
      if (cancelled) {
        if (res.url) URL.revokeObjectURL(res.url);
        return;
      }
      setLightboxLoading(false);
      if (res.ok && res.url) {
        revokeLightboxUrl();
        objectUrlRef.current = res.url;
        setLightboxImageUrl(res.url);
        if (res.resolution) setLightboxResolution(res.resolution);
      }
    });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lightboxSub?.id]);

  // Revoke ObjectURL on unmount
  useEffect(() => () => revokeLightboxUrl(), []);

  // Backdrop click-to-close on Lightbox dialog
  useEffect(() => {
    const dialog = lightboxRef.current;
    if (!dialog) return;
    let downOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    const onDown = (e: PointerEvent) => {
      downOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (downOutside && isOutside(e)) dialog.close();
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  // Keep open lightbox synced if submission updates in real time
  const activeLightboxSub = useMemo(() => {
    if (!lightboxSub) return null;
    return submissions.find((s) => s.id === lightboxSub.id) ?? lightboxSub;
  }, [lightboxSub, submissions]);

  const stats = useMemo(
    () => ({
      pendingSubs: submissions.filter((s) => s.status === 'pending').length,
      pendingApps: applications.filter((a) => a.status === 'pending').length,
      onlineActive: submissions.filter((s) => s.appliedToOnlineModel).length,
      contributors: users.filter(
        (u) => !u.banned && (u.role === 'contributor' || u.role === 'core_trusted' || u.role === 'admin'),
      ).length,
    }),
    [applications, submissions, users],
  );

  const filteredSubmissions = useMemo(
    () => submissions.filter((s) => statusFilter === 'all' || s.status === statusFilter),
    [statusFilter, submissions],
  );

  const handleDecideApp = async (
    app: ApplicationRecord,
    decision: 'approve_contributor' | 'approve_core_trusted' | 'reject',
  ) => {
    setBusyId(app.id);
    try {
      const res = await postAdminDecideApplication(app.id, decision, settings);
      if (!res.ok) {
        pushToast({ tone: 'danger', title: 'Update failed', detail: res.error });
        return;
      }
      pushToast({
        tone: 'success',
        title:
          decision === 'reject'
            ? 'Application rejected'
            : decision === 'approve_core_trusted'
              ? 'Approved (Auto-Approve)'
              : 'Approved (Needs Review)',
      });
    } finally {
      setBusyId(null);
    }
  };

  const handleDecideSub = async (sub: SubmissionRecordDoc, decision: 'approve' | 'deny') => {
    setBusyId(sub.id);
    try {
      const res = await postAdminDecideSubmission(sub.id, decision, settings);
      if (!res.ok) {
        pushToast({ tone: 'danger', title: 'Update failed', detail: res.error });
        return;
      }
      pushToast({
        tone: 'success',
        title:
          decision === 'deny'
            ? res.unlearned
              ? 'Denied & unlearned'
              : 'Denied'
            : 'Approved',
      });
      if (lightboxSub?.id === sub.id) {
        setLightboxSub(null);
      }
    } finally {
      setBusyId(null);
      setPendingDenySub(null);
    }
  };

  const handleModerate = async (
    target: UserProfileDoc,
    updates: { banned?: boolean; rateLimitPerDay?: number; role?: UserRole },
    msg: string,
  ) => {
    setBusyId(target.ownerId);
    try {
      const res = await postAdminModerateUser(target.ownerId, updates, settings);
      if (!res.ok) {
        pushToast({ tone: 'danger', title: 'Update failed', detail: res.error });
        return;
      }
      pushToast({ tone: 'success', title: msg });
    } finally {
      setBusyId(null);
      setPendingBanUser(null);
    }
  };

  const handleUpdateConsolidationConfig = async (patch: {
    threshold?: number;
    autoTriggerEnabled?: boolean;
  }) => {
    setConsolidationBusy(true);
    try {
      const res = await postAdminConsolidationConfig(patch, settings);
      if (!res.ok || !res.status) {
        pushToast({ tone: 'danger', title: 'Config update failed', detail: res.error });
        return;
      }
      setConsolidation(res.status);
      pushToast({ tone: 'success', title: 'Consolidation policy updated' });
    } finally {
      setConsolidationBusy(false);
    }
  };

  const handleTriggerConsolidation = async () => {
    setConsolidationBusy(true);
    try {
      const res = await postAdminConsolidationTrigger({ force: true }, settings);
      if (!res.ok) {
        pushToast({ tone: 'danger', title: 'Consolidation trigger failed', detail: res.error });
        return;
      }
      if (res.status) setConsolidation(res.status);
      pushToast({
        tone: 'success',
        title: res.triggered ? 'Consolidation started' : 'Consolidation queued',
        detail: res.executionName ? `Job ${res.executionName}` : undefined,
      });
    } finally {
      setConsolidationBusy(false);
    }
  };

  if (!isAdmin) {
    return (
      <div className="page-centered" style={{ textAlign: 'center', paddingTop: '72px' }}>
        <h1 className="page-title">Admin access required</h1>
        <p className="page-sub">Sign in with an administrator account to view this page.</p>
        <div style={{ marginTop: '24px' }}>
          <button type="button" className="btn" onClick={() => navigate('inspector')}>
            <ArrowLeft size={15} /> Back to Check
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="page-admin">
      <h1 className="page-title">Admin</h1>

      <div className="stat-row">
        <div className="stat-tile">
          <div className="stat-label">Pending samples</div>
          <div className="stat-val">{stats.pendingSubs}</div>
        </div>
        <div className="stat-tile">
          <div className="stat-label">Applications</div>
          <div className="stat-val">{stats.pendingApps}</div>
        </div>
        <div className="stat-tile">
          <div className="stat-label">In online model</div>
          <div className="stat-val">{stats.onlineActive}</div>
        </div>
        <div className="stat-tile">
          <div className="stat-label">Contributors</div>
          <div className="stat-val">{stats.contributors}</div>
        </div>
      </div>

      {/* Model Consolidation & Auto-Scaling Panel */}
      {consolidation && (
        <section
          className="group-list"
          style={{ marginTop: '14px' }}
          aria-label="Model Consolidation and Auto-Scaling"
        >
          <div className="group-row-stack" style={{ gap: '12px' }}>
            {/* Top Header Row */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '12px',
                flexWrap: 'wrap',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                <Cpu size={16} strokeWidth={1.75} style={{ color: 'var(--text-secondary)' }} />
                <span className="row-title">Model Consolidation &amp; Auto-Scaling</span>
                <span className="pill-tag mono" style={{ fontSize: '11.5px' }}>
                  {consolidation.lastPromotedVersion.startsWith('v')
                    ? consolidation.lastPromotedVersion
                    : `v${consolidation.lastPromotedVersion}`}{' '}
                  · {consolidation.currentArchitecture.teacherBackbone} (
                  {consolidation.currentArchitecture.teacherParamsM}M) ·{' '}
                  {consolidation.currentArchitecture.headHiddenDim}-d head
                </span>
                {consolidation.activeJob && (
                  <span
                    className={`pill-tag ${
                      consolidation.activeJob.state === 'succeeded'
                        ? 'real'
                        : consolidation.activeJob.state === 'failed'
                          ? 'ai'
                          : 'uncertain'
                    }`}
                  >
                    {consolidation.activeJob.state === 'running'
                      ? 'Running'
                      : consolidation.activeJob.state === 'succeeded'
                        ? 'Succeeded'
                        : 'Failed'}
                  </span>
                )}
              </div>

              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={consolidationBusy || consolidation.activeJob?.state === 'running'}
                onClick={() => void handleTriggerConsolidation()}
              >
                <Play size={13} />
                {consolidation.activeJob?.state === 'running'
                  ? 'Consolidating…'
                  : 'Consolidate & Re-Distill'}
              </button>
            </div>

            {/* Approved Samples Progress Bar */}
            <div style={{ display: 'grid', gap: '6px' }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'baseline',
                  fontSize: '12.5px',
                  color: 'var(--text-secondary)',
                }}
              >
                <span>
                  <strong className="mono" style={{ color: 'var(--text)' }}>
                    {consolidation.newApprovedSinceLastRun} / {consolidation.threshold}
                  </strong>{' '}
                  approved samples toward next L4 retrain
                </span>
                <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  {Math.min(
                    100,
                    Math.round(
                      (consolidation.newApprovedSinceLastRun /
                        Math.max(1, consolidation.threshold)) *
                        100,
                    ),
                  )}
                  %
                </span>
              </div>
              <div className="bar-track" style={{ background: 'var(--surface-hover)' }}>
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.round(
                        (consolidation.newApprovedSinceLastRun /
                          Math.max(1, consolidation.threshold)) *
                          100,
                      ),
                    )}%`,
                    background:
                      consolidation.newApprovedSinceLastRun >= consolidation.threshold
                        ? 'var(--verdict-real)'
                        : 'var(--text)',
                  }}
                />
              </div>
            </div>

            {/* Next Auto-Scaling Plan + Policy Controls */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '12px',
                flexWrap: 'wrap',
                paddingTop: '4px',
                borderTop: '1px solid var(--border)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap', minWidth: 0 }}>
                <span
                  className={`pill-tag ${
                    consolidation.nextPlan.action === 'upgrade_backbone'
                      ? 'uncertain'
                      : 'real'
                  }`}
                >
                  Next: {formatPlanLabel(consolidation.nextPlan)}
                </span>
                <span style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
                  {consolidation.nextPlan.reason}
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                <label
                  className="checkbox-row"
                  style={{ fontSize: '12.5px', alignItems: 'center', gap: '6px' }}
                >
                  <input
                    type="checkbox"
                    style={{ marginTop: 0 }}
                    checked={consolidation.autoTriggerEnabled}
                    disabled={consolidationBusy}
                    onChange={(e) =>
                      void handleUpdateConsolidationConfig({
                        autoTriggerEnabled: e.target.checked,
                      })
                    }
                  />
                  <span>Auto-trigger</span>
                </label>

                <div className="segmented" role="group" aria-label="Retrain threshold">
                  {THRESHOLD_OPTIONS.map((val) => (
                    <button
                      key={val}
                      type="button"
                      className="segmented-btn mono"
                      style={{ height: '26px', padding: '0 9px', fontSize: '12px' }}
                      aria-pressed={consolidation.threshold === val}
                      disabled={consolidationBusy}
                      onClick={() => {
                        if (consolidation.threshold === val) return;
                        void handleUpdateConsolidationConfig({ threshold: val });
                      }}
                    >
                      {val}
                    </button>
                  ))}
                </div>

                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  {consolidation.cooldownHours}h cooldown
                </span>
              </div>
            </div>
          </div>
        </section>
      )}

      <div className="legal-tabs" role="tablist" aria-label="Admin tabs" style={{ marginBottom: '18px' }}>
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={activeTab === 'submissions'}
          onClick={() => setActiveTab('submissions')}
        >
          Samples ({submissions.length})
        </button>
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={activeTab === 'applications'}
          onClick={() => setActiveTab('applications')}
        >
          Applications ({applications.length})
        </button>
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={activeTab === 'contributors'}
          onClick={() => setActiveTab('contributors')}
        >
          Users ({users.length})
        </button>
      </div>

      {/* Tab 1: Samples */}
      {activeTab === 'submissions' && (
        <div style={{ display: 'grid', gap: '12px' }}>
          <div>
            <select
              aria-label="Filter status"
              className="select"
              style={{ width: 'auto', padding: '7px 12px' }}
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
            >
              <option value="all">All statuses</option>
              <option value="pending">Pending</option>
              <option value="auto_approved">Auto-approved</option>
              <option value="approved">Approved</option>
              <option value="denied">Denied</option>
              <option value="revoked_gdpr">Revoked</option>
            </select>
          </div>

          <div className="table-scroll">
            <table className="clean-table">
              <thead>
                <tr>
                  <th>Sample</th>
                  <th>Label</th>
                  <th>Type</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredSubmissions.length === 0 ? (
                  <tr>
                    <td colSpan={5} style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                      No samples
                    </td>
                  </tr>
                ) : (
                  filteredSubmissions.map((sub) => (
                    <tr key={sub.id}>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                          <button
                            type="button"
                            className="admin-thumb-btn"
                            aria-label={`Inspect full-resolution sample ${sub.imageHash.slice(0, 8)}`}
                            title="Inspect full-resolution image"
                            onClick={() => setLightboxSub(sub)}
                          >
                            {sub.thumbnailDataUrl ? (
                              <img src={sub.thumbnailDataUrl} alt="" />
                            ) : (
                              <Maximize2 size={15} style={{ color: 'var(--text-muted)' }} />
                            )}
                            <span className="admin-thumb-zoom" aria-hidden="true">
                              <ZoomIn size={15} />
                            </span>
                          </button>
                          <div style={{ display: 'grid', gap: '2px' }}>
                            <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                              {sub.imageHash.slice(0, 8)}
                            </span>
                            {userEmailById.get(sub.ownerId) && (
                              <span style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                                {userEmailById.get(sub.ownerId)}
                              </span>
                            )}
                          </div>
                        </div>
                      </td>
                      <td>
                        <span className={`pill-tag ${sub.label === 'ai' ? 'ai' : 'real'}`}>
                          {sub.label.toUpperCase()}
                        </span>
                      </td>
                      <td>{MEDIA_TYPE_LABELS[sub.mediaType]}</td>
                      <td>
                        <span className="pill-tag">{sub.status.replace('_', ' ')}</span>
                      </td>
                      <td>
                        <div style={{ display: 'flex', gap: '6px' }}>
                          <button
                            type="button"
                            className="btn btn-approve btn-xs"
                            disabled={
                              busyId === sub.id ||
                              sub.status === 'approved' ||
                              sub.status === 'auto_approved'
                            }
                            onClick={() => void handleDecideSub(sub, 'approve')}
                          >
                            <Check size={12} />{' '}
                            {sub.status === 'auto_approved'
                              ? 'Auto-approved'
                              : sub.status === 'approved'
                                ? 'Approved'
                                : 'Approve'}
                          </button>
                          <button
                            type="button"
                            className="btn btn-danger btn-xs"
                            disabled={busyId === sub.id || sub.status === 'denied'}
                            onClick={() => setPendingDenySub(sub)}
                          >
                            <Ban size={12} /> Deny &amp; Unlearn
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Tab 2: Applications */}
      {activeTab === 'applications' && (
        <div className="table-scroll">
          <table className="clean-table">
            <thead>
              <tr>
                <th>Applicant</th>
                <th>Note</th>
                <th>Status</th>
                <th>Decision</th>
              </tr>
            </thead>
            <tbody>
              {applications.length === 0 ? (
                <tr>
                  <td colSpan={4} style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                    No applications
                  </td>
                </tr>
              ) : (
                applications.map((app) => (
                  <tr key={app.id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{app.displayName || 'User'}</div>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{app.email}</div>
                    </td>
                    <td style={{ maxWidth: '300px', color: 'var(--text-secondary)' }}>{app.reason}</td>
                    <td>
                      <span className="pill-tag">{app.status}</span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn btn-approve btn-xs"
                          disabled={busyId === app.id}
                          onClick={() => void handleDecideApp(app, 'approve_contributor')}
                        >
                          Approve (Needs Review)
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          disabled={busyId === app.id}
                          onClick={() => void handleDecideApp(app, 'approve_core_trusted')}
                        >
                          Approve (Auto-Approve)
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-xs"
                          disabled={busyId === app.id}
                          onClick={() => void handleDecideApp(app, 'reject')}
                        >
                          Reject
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* Tab 3: Users & Trust Tiers */}
      {activeTab === 'contributors' && (
        <div className="table-scroll">
          <table className="clean-table">
            <thead>
              <tr>
                <th>User</th>
                <th>Trust Tier</th>
                <th>Daily limit</th>
                <th>Access</th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => {
                const draftVal = rateDrafts[u.ownerId] ?? String(u.rateLimitPerDay ?? 25);
                const isTargetAdmin = u.role === 'admin';
                return (
                  <tr key={u.ownerId}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{u.displayName || 'Member'}</div>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{u.email}</div>
                    </td>
                    <td>
                      {isTargetAdmin ? (
                        <span className="pill-tag real">{ROLE_LABELS.admin}</span>
                      ) : (
                        <div
                          className="segmented"
                          role="group"
                          aria-label={`Trust tier for ${u.email}`}
                        >
                          {TIER_OPTIONS.map((opt) => (
                            <button
                              key={opt.role}
                              type="button"
                              className="segmented-btn"
                              style={{ height: '28px', padding: '0 10px', fontSize: '12px' }}
                              aria-pressed={u.role === opt.role}
                              disabled={busyId === u.ownerId}
                              onClick={() => {
                                if (u.role === opt.role) return;
                                void handleModerate(
                                  u,
                                  { role: opt.role },
                                  `Set to ${ROLE_LABELS[opt.role]}`,
                                );
                              }}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                      )}
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                        <input
                          type="number"
                          min={0}
                          max={10000}
                          className="input mono"
                          style={{ width: '72px', padding: '5px 8px', fontSize: '13px' }}
                          value={draftVal}
                          onChange={(e) =>
                            setRateDrafts((prev) => ({ ...prev, [u.ownerId]: e.target.value }))
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-xs"
                          disabled={busyId === u.ownerId}
                          onClick={() =>
                            void handleModerate(
                              u,
                              { rateLimitPerDay: Math.max(0, Math.round(Number(draftVal) || 0)) },
                              'Limit updated',
                            )
                          }
                        >
                          Save
                        </button>
                      </div>
                    </td>
                    <td>
                      <button
                        type="button"
                        className={`btn btn-xs ${u.banned ? 'btn-approve' : 'btn-danger'}`}
                        disabled={busyId === u.ownerId || u.ownerId === user?.uid}
                        onClick={() => setPendingBanUser(u)}
                      >
                        {u.banned ? 'Unban' : 'Ban'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Full-Resolution Image Lightbox Modal */}
      <dialog
        ref={lightboxRef}
        className="lightbox-dialog"
        aria-label="Inspect submission image"
        onClose={() => setLightboxSub(null)}
      >
        {activeLightboxSub && (
          <>
            <div className="lightbox-head">
              <div className="lightbox-meta">
                <span className={`pill-tag ${activeLightboxSub.label === 'ai' ? 'ai' : 'real'}`}>
                  {activeLightboxSub.label.toUpperCase()}
                </span>
                <span className="pill-tag">{MEDIA_TYPE_LABELS[activeLightboxSub.mediaType]}</span>
                <span className="pill-tag">{activeLightboxSub.status.replace('_', ' ')}</span>
                {lightboxResolution && (
                  <span className="pill-tag mono" style={{ fontSize: '11.5px' }}>
                    {lightboxResolution}
                  </span>
                )}
                {userEmailById.get(activeLightboxSub.ownerId) && (
                  <span style={{ color: 'var(--text-muted)', fontSize: '12.5px' }}>
                    {userEmailById.get(activeLightboxSub.ownerId)}
                  </span>
                )}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setLightboxZoomed((z) => !z)}
                  disabled={!lightboxImageUrl}
                >
                  {lightboxZoomed ? <ZoomOut size={13} /> : <ZoomIn size={13} />}
                  {lightboxZoomed ? '1× Fit' : '2× Zoom'}
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  style={{ width: 32, height: 32 }}
                  onClick={() => lightboxRef.current?.close()}
                  aria-label="Close lightbox"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <div className={`lightbox-stage ${lightboxZoomed ? 'zoomed' : ''}`}>
              {lightboxImageUrl ? (
                <img
                  src={lightboxImageUrl}
                  alt={`Submission ${activeLightboxSub.imageHash.slice(0, 8)}`}
                  className={lightboxZoomed ? 'zoomed' : 'fit'}
                  style={
                    lightboxZoomed && lightboxNaturalWidth > 0
                      ? { width: `${lightboxNaturalWidth * 2}px` }
                      : undefined
                  }
                  onClick={() => setLightboxZoomed((z) => !z)}
                  onLoad={(e) => {
                    const img = e.currentTarget;
                    if (img.naturalWidth > 0) {
                      setLightboxNaturalWidth(img.naturalWidth);
                      setLightboxResolution((prev) =>
                        prev || `${img.naturalWidth}×${img.naturalHeight}`,
                      );
                    }
                  }}
                />
              ) : (
                <span style={{ color: '#A1A1AA', fontSize: '13.5px' }}>
                  {lightboxLoading ? 'Loading full-resolution image…' : 'Image unavailable'}
                </span>
              )}
            </div>

            <div className="lightbox-foot">
              <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                #{activeLightboxSub.imageHash.slice(0, 12)}
                {lightboxLoading ? ' · Loading full-res…' : ''}
              </span>

              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-approve btn-sm"
                  disabled={
                    busyId === activeLightboxSub.id ||
                    activeLightboxSub.status === 'approved' ||
                    activeLightboxSub.status === 'auto_approved'
                  }
                  onClick={() => void handleDecideSub(activeLightboxSub, 'approve')}
                >
                  <Check size={14} />{' '}
                  {activeLightboxSub.status === 'auto_approved'
                    ? 'Auto-approved'
                    : activeLightboxSub.status === 'approved'
                      ? 'Approved'
                      : 'Approve'}
                </button>
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  disabled={busyId === activeLightboxSub.id || activeLightboxSub.status === 'denied'}
                  onClick={() => {
                    const target = activeLightboxSub;
                    lightboxRef.current?.close();
                    setPendingDenySub(target);
                  }}
                >
                  <Ban size={14} /> Deny &amp; Unlearn
                </button>
              </div>
            </div>
          </>
        )}
      </dialog>

      <ConfirmDialog
        open={Boolean(pendingDenySub)}
        title="Deny & unlearn sample?"
        description="Removes this sample from the online model via exact rank-1 downdate and excludes it from future checkpoints."
        confirmLabel="Deny & Unlearn"
        danger
        busy={Boolean(pendingDenySub && busyId === pendingDenySub.id)}
        onConfirm={async () => {
          if (pendingDenySub) await handleDecideSub(pendingDenySub, 'deny');
        }}
        onClose={() => setPendingDenySub(null)}
      />

      <ConfirmDialog
        open={Boolean(pendingBanUser)}
        title={pendingBanUser?.banned ? 'Unban user?' : 'Ban user?'}
        description={
          pendingBanUser?.banned
            ? `Restore access for ${pendingBanUser.email}.`
            : `Suspend submissions and Deep Check for ${pendingBanUser?.email}.`
        }
        confirmLabel={pendingBanUser?.banned ? 'Unban' : 'Ban'}
        danger={!pendingBanUser?.banned}
        busy={Boolean(pendingBanUser && busyId === pendingBanUser.ownerId)}
        onConfirm={async () => {
          if (pendingBanUser) {
            await handleModerate(
              pendingBanUser,
              { banned: !pendingBanUser.banned },
              pendingBanUser.banned ? 'Unbanned' : 'Banned',
            );
          }
        }}
        onClose={() => setPendingBanUser(null)}
      />
    </div>
  );
};
