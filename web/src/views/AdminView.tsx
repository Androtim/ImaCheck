import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Ban,
  Check,
  CheckCircle2,
  Filter,
  Gauge,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  UserCheck,
  Users,
  X,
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
  postAdminDecideApplication,
  postAdminDecideSubmission,
  postAdminModerateUser,
} from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import { MEDIA_TYPE_LABELS } from '../lib/forensics';

type AdminTab = 'applications' | 'submissions' | 'analytics';

interface ApplicationRecord {
  id: string;
  ownerId: string;
  email: string;
  displayName?: string;
  reason: string;
  status: 'pending' | 'approved' | 'rejected';
  reviewedBy?: string;
  reviewedAt?: string;
  createdAt: string;
}

interface SubmissionRecordDoc {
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
  reviewedBy?: string;
  reviewedAt?: string;
  createdAt: string;
}

export const AdminView: React.FC = () => {
  const { user, profile, settings, triggerGoogleSignIn, pushToast } = useApp();

  const [activeTab, setActiveTab] = useState<AdminTab>('applications');
  const [applications, setApplications] = useState<ApplicationRecord[]>([]);
  const [submissions, setSubmissions] = useState<SubmissionRecordDoc[]>([]);
  const [users, setUsers] = useState<UserProfileDoc[]>([]);

  // Filters
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [mediaFilter, setMediaFilter] = useState<string>('all');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [unlearnBanner, setUnlearnBanner] = useState<string | null>(null);
  const [pendingDenySub, setPendingDenySub] = useState<SubmissionRecordDoc | null>(null);
  const [rateDrafts, setRateDrafts] = useState<Record<string, string>>({});

  const isAdmin = Boolean(user && profile?.role === 'admin');

  // Attach realtime listeners strictly when authenticated as admin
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

  const kpis = useMemo(() => {
    const pendingApps = applications.filter((a) => a.status === 'pending').length;
    const pendingSubs = submissions.filter((s) => s.status === 'pending').length;
    const onlineActive = submissions.filter((s) => s.appliedToOnlineModel).length;
    const bannedCount = users.filter((u) => u.banned).length;
    return { pendingApps, pendingSubs, onlineActive, bannedCount };
  }, [applications, submissions, users]);

  const filteredSubmissions = useMemo(() => {
    return submissions.filter((s) => {
      if (statusFilter !== 'all' && s.status !== statusFilter) return false;
      if (mediaFilter !== 'all' && s.mediaType !== mediaFilter) return false;
      return true;
    });
  }, [mediaFilter, statusFilter, submissions]);

  // Compute per-contributor analytics table
  const analyticsRows = useMemo(() => {
    const now = Date.now();
    const oneDayAgo = now - 24 * 60 * 60 * 1000;
    const thirtyDaysAgo = now - 30 * 24 * 60 * 60 * 1000;

    return users.map((u) => {
      const userSubs = submissions.filter((s) => s.ownerId === u.ownerId);
      const dailyCount = userSubs.filter((s) => Date.parse(s.createdAt) >= oneDayAgo).length;
      const monthlyCount = userSubs.filter((s) => Date.parse(s.createdAt) >= thirtyDaysAgo).length;
      const aiCount = userSubs.filter((s) => s.label === 'ai').length;
      const realCount = userSubs.filter((s) => s.label === 'real').length;
      const deniedCount = userSubs.filter(
        (s) => s.status === 'denied' || s.status === 'revoked_gdpr',
      ).length;
      const rejectionRate =
        userSubs.length > 0 ? Math.round((deniedCount / userSubs.length) * 100) : 0;
      const aiPct = userSubs.length > 0 ? Math.round((aiCount / userSubs.length) * 100) : 0;
      const sourceModes = Array.from(new Set(userSubs.map((s) => s.sourceMode)));

      return {
        profile: u,
        total: userSubs.length,
        dailyCount,
        monthlyCount,
        aiCount,
        realCount,
        aiPct,
        rejectionRate,
        sourceModes,
      };
    });
  }, [submissions, users]);

  const handleReviewApplication = async (
    app: ApplicationRecord,
    decision: 'approve_contributor' | 'approve_core_trusted' | 'reject',
  ) => {
    if (!user) return;
    setBusyId(app.id);
    try {
      const apiRes = await postAdminDecideApplication(app.id, decision, settings);
      if (!apiRes.ok) {
        pushToast({
          tone: 'danger',
          title: 'Unable to update application',
          detail: apiRes.error || 'Server rejected the moderation request.',
        });
        return;
      }
      pushToast({
        tone: decision === 'reject' ? 'info' : 'success',
        title:
          decision === 'approve_core_trusted'
            ? 'Approved as Core Auto-Trusted'
            : decision === 'approve_contributor'
              ? 'Approved as Trusted Contributor'
              : 'Application rejected',
        detail: app.email,
      });
    } finally {
      setBusyId(null);
    }
  };

  const handleReviewSubmission = async (
    sub: SubmissionRecordDoc,
    decision: 'approve' | 'deny',
  ) => {
    if (!user) return;
    setBusyId(sub.id);
    try {
      const apiRes = await postAdminDecideSubmission(sub.id, decision, settings);
      if (!apiRes.ok) {
        pushToast({
          tone: 'danger',
          title: 'Moderation update failed',
          detail: apiRes.error || 'Server rejected the submission decision.',
        });
        return;
      }

      if (decision === 'deny') {
        const msg = apiRes.unlearned
          ? `Sample ${sub.imageHash.slice(0, 12)}… denied and mathematically unlearned via exact RLS rank-1 downdate + k-NN removal and excluded from future checkpoint manifests.`
          : `Sample ${sub.imageHash.slice(0, 12)}… denied and excluded from the online model and future checkpoint manifests.`;
        setUnlearnBanner(msg);
        pushToast({
          tone: 'success',
          title: apiRes.unlearned ? 'Denied & Mathematically Unlearned' : 'Submission Denied',
          detail: apiRes.unlearned
            ? 'Exact rank-1 subtraction removed this sample from the online model.'
            : 'Sample marked denied and blocked from model ingestion.',
        });
      } else {
        pushToast({
          tone: 'success',
          title: 'Submission approved',
          detail: 'Sample incorporated into the online analytic head.',
        });
      }
    } finally {
      setBusyId(null);
      setPendingDenySub(null);
    }
  };

  const handleModerateUser = async (
    target: UserProfileDoc,
    updates: { banned?: boolean; rateLimitPerDay?: number; role?: UserRole },
    successTitle: string,
  ) => {
    setBusyId(target.ownerId);
    try {
      const apiRes = await postAdminModerateUser(target.ownerId, updates, settings);
      if (!apiRes.ok) {
        pushToast({
          tone: 'danger',
          title: 'Could not update contributor account',
          detail: apiRes.error || 'Server rejected the moderation request.',
        });
        return;
      }
      pushToast({ tone: 'success', title: successTitle, detail: target.email });
    } finally {
      setBusyId(null);
    }
  };

  if (!user) {
    return (
      <section className="card" style={{ maxWidth: '580px', margin: '1rem auto' }}>
        <div style={{ display: 'grid', gap: '0.9rem' }}>
          <span className="badge badge-accent" style={{ width: 'fit-content' }}>
            <ShieldCheck size={14} /> Administrator Console
          </span>
          <h1 className="section-title">Admin Sign-In Required</h1>
          <p style={{ margin: 0, color: 'var(--text-muted)' }}>
            Sign in with an authorized administrator Google account to review contributor
            applications, moderate training samples, and monitor abuse metrics.
          </p>
          <div>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void triggerGoogleSignIn()}
            >
              Sign in with Google
            </button>
          </div>
        </div>
      </section>
    );
  }

  if (!isAdmin) {
    return (
      <section className="card" style={{ maxWidth: '580px', margin: '1rem auto' }}>
        <div className="callout callout-warning">
          <ShieldAlert size={20} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
          <div>
            <strong>Administrator privileges required</strong>
            <p style={{ margin: '0.3rem 0 0', fontSize: '0.88rem' }}>
              You are signed in as <strong>{user.email}</strong> (role:{' '}
              <span className="mono">{profile?.role ?? 'user'}</span>). Only accounts with{' '}
              <span className="mono">admin</span> role can access moderation and unlearning
              controls.
            </p>
          </div>
        </div>
      </section>
    );
  }

  return (
    <div style={{ display: 'grid', gap: '1.25rem' }}>
      <header className="section-header" style={{ marginBottom: 0 }}>
        <div>
          <h1 className="section-title">Admin Review & Analytics Console</h1>
          <p className="section-subtitle">
            Approve trusted contributors, audit continual learning samples with exact mathematical
            unlearning, and enforce abuse protections.
          </p>
        </div>
        <span className="badge badge-accent">
          <ShieldCheck size={14} /> Admin: {user.email}
        </span>
      </header>

      {/* Summary KPIs */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Pending Applications</div>
          <div className="kpi-value">{kpis.pendingApps}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Pending Submissions</div>
          <div className="kpi-value">{kpis.pendingSubs}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Active Online Samples</div>
          <div className="kpi-value" style={{ color: 'var(--accent)' }}>
            {kpis.onlineActive}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Banned Accounts</div>
          <div className="kpi-value" style={{ color: kpis.bannedCount > 0 ? 'var(--danger)' : undefined }}>
            {kpis.bannedCount}
          </div>
        </div>
      </div>

      {unlearnBanner && (
        <div className="callout callout-success" role="status">
          <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
          <div style={{ flex: 1 }}>
            <strong>Exact Unlearning Confirmed</strong>
            <p style={{ margin: '0.2rem 0 0', fontSize: '0.86rem' }}>{unlearnBanner}</p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-icon"
            onClick={() => setUnlearnBanner(null)}
            aria-label="Dismiss unlearning confirmation"
          >
            <X size={15} />
          </button>
        </div>
      )}

      {/* Accessible Sub-Tabs */}
      <div className="card">
        <div className="tablist" role="tablist" aria-label="Admin console sections">
          <button
            type="button"
            role="tab"
            id="tab-applications"
            className="tab-btn"
            aria-selected={activeTab === 'applications'}
            onClick={() => setActiveTab('applications')}
          >
            <UserCheck size={15} /> Contributor Applications ({kpis.pendingApps})
          </button>
          <button
            type="button"
            role="tab"
            id="tab-submissions"
            className="tab-btn"
            aria-selected={activeTab === 'submissions'}
            onClick={() => setActiveTab('submissions')}
          >
            <Sparkles size={15} /> Submission Review & Audit ({submissions.length})
          </button>
          <button
            type="button"
            role="tab"
            id="tab-analytics"
            className="tab-btn"
            aria-selected={activeTab === 'analytics'}
            onClick={() => setActiveTab('analytics')}
          >
            <Activity size={15} /> Contributor Analytics & Abuse ({users.length})
          </button>
        </div>

        {/* Tab 1: Contributor Applications */}
        <div role="tabpanel" aria-labelledby="tab-applications" hidden={activeTab !== 'applications'}>
          {applications.length === 0 ? (
            <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '0.9rem' }}>
              No contributor applications on record yet.
            </p>
          ) : (
            <div style={{ display: 'grid', gap: '0.85rem' }}>
              {applications.map((app) => (
                <article
                  key={app.id}
                  className="card-subtle"
                  style={{ display: 'grid', gap: '0.7rem' }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'flex-start',
                      gap: '0.75rem',
                      flexWrap: 'wrap',
                    }}
                  >
                    <div>
                      <strong>{app.displayName || 'Applicant'}</strong>{' '}
                      <span className="mono" style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                        ({app.email})
                      </span>
                      <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-faint)' }}>
                        Applied {new Date(app.createdAt).toLocaleString()}
                      </div>
                    </div>
                    <span
                      className={`badge ${
                        app.status === 'approved'
                          ? 'badge-success'
                          : app.status === 'rejected'
                            ? 'badge-danger'
                            : 'badge-warning'
                      }`}
                    >
                      {app.status.toUpperCase()}
                    </span>
                  </div>

                  <p style={{ margin: 0, fontSize: '0.9rem', whiteSpace: 'pre-wrap' }}>
                    {app.reason}
                  </p>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
                    <button
                      type="button"
                      className="btn btn-success btn-sm"
                      disabled={busyId === app.id}
                      onClick={() => void handleReviewApplication(app, 'approve_contributor')}
                    >
                      <Check size={14} /> Approve as Contributor
                    </button>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={busyId === app.id}
                      onClick={() => void handleReviewApplication(app, 'approve_core_trusted')}
                    >
                      <ShieldCheck size={14} /> Approve as Core Auto-Trusted
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={busyId === app.id}
                      onClick={() => void handleReviewApplication(app, 'reject')}
                    >
                      <X size={14} /> Reject
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>

        {/* Tab 2: Submission Review & Audit Feed */}
        <div role="tabpanel" aria-labelledby="tab-submissions" hidden={activeTab !== 'submissions'}>
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: '0.6rem',
              alignItems: 'center',
              marginBottom: '1rem',
            }}
          >
            <span className="badge">
              <Filter size={12} /> Filters
            </span>
            {(['all', 'pending', 'auto_approved', 'approved', 'denied', 'revoked_gdpr'] as const).map(
              (st) => (
                <button
                  key={st}
                  type="button"
                  className={`btn btn-sm ${statusFilter === st ? 'btn-primary' : ''}`}
                  onClick={() => setStatusFilter(st)}
                >
                  {st === 'all' ? 'All' : st.replace('_', ' ')}
                </button>
              ),
            )}
            <select
              aria-label="Filter by media type"
              className="select"
              style={{ width: 'auto', padding: '0.35rem 0.65rem', fontSize: '0.82rem' }}
              value={mediaFilter}
              onChange={(e) => setMediaFilter(e.target.value)}
            >
              <option value="all">All Media Types</option>
              {(Object.keys(MEDIA_TYPE_LABELS) as MediaType[]).map((mt) => (
                <option key={mt} value={mt}>
                  {MEDIA_TYPE_LABELS[mt]}
                </option>
              ))}
            </select>
          </div>

          {filteredSubmissions.length === 0 ? (
            <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '0.9rem' }}>
              No submissions match the selected filters.
            </p>
          ) : (
            <div style={{ display: 'grid', gap: '0.8rem' }}>
              {filteredSubmissions.map((sub) => (
                <article
                  key={sub.id}
                  className="card-subtle"
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '1rem',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', flex: '1 1 300px' }}>
                    {sub.thumbnailDataUrl ? (
                      <img
                        src={sub.thumbnailDataUrl}
                        alt="Submission thumbnail"
                        style={{
                          width: 68,
                          height: 68,
                          objectFit: 'cover',
                          borderRadius: '10px',
                          border: '1px solid var(--border)',
                          flexShrink: 0,
                        }}
                      />
                    ) : (
                      <div
                        style={{
                          width: 68,
                          height: 68,
                          borderRadius: '10px',
                          background: 'var(--bg-subtle)',
                          display: 'grid',
                          placeItems: 'center',
                          flexShrink: 0,
                        }}
                      >
                        <Sparkles size={20} />
                      </div>
                    )}

                    <div style={{ display: 'grid', gap: '0.3rem' }}>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', alignItems: 'center' }}>
                        <span
                          className={`badge ${sub.label === 'ai' ? 'badge-danger' : 'badge-success'}`}
                        >
                          {sub.label === 'ai' ? 'AI' : 'REAL'}
                        </span>
                        <span className="badge">{MEDIA_TYPE_LABELS[sub.mediaType]}</span>
                        <span className="badge mono">{sub.sourceMode}</span>
                        {sub.platformTag && <span className="badge">{sub.platformTag}</span>}
                        {sub.generatorHint && <span className="badge mono">{sub.generatorHint}</span>}
                      </div>

                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', alignItems: 'center' }}>
                        <span
                          className={`badge ${
                            sub.status === 'approved'
                              ? 'badge-success'
                              : sub.status === 'auto_approved'
                                ? 'badge-accent'
                                : sub.status === 'denied' || sub.status === 'revoked_gdpr'
                                  ? 'badge-danger'
                                  : 'badge-warning'
                          }`}
                        >
                          {sub.status.replace('_', ' ')}
                        </span>
                        {sub.appliedToOnlineModel && (
                          <span className="badge badge-accent">In Online Head</span>
                        )}
                        <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-faint)' }}>
                          {new Date(sub.createdAt).toLocaleString()} • #{sub.imageHash.slice(0, 10)}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn-success btn-sm"
                      disabled={busyId === sub.id || sub.status === 'approved'}
                      onClick={() => void handleReviewSubmission(sub, 'approve')}
                    >
                      <Check size={14} /> Approve
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={busyId === sub.id || sub.status === 'denied'}
                      onClick={() => setPendingDenySub(sub)}
                    >
                      <Ban size={14} /> Deny & Unlearn
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>

        {/* Tab 3: Contributor Analytics & Abuse Protection (Responsive Table) */}
        <div role="tabpanel" aria-labelledby="tab-analytics" hidden={activeTab !== 'analytics'}>
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="contributor-analytics-caption"
            className="table-wrapper"
          >
            <table className="data-table">
              <caption id="contributor-analytics-caption">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
                  <Users size={14} /> Per-contributor activity, label balance, rejection rate, and
                  abuse controls
                </span>
              </caption>
              <thead>
                <tr>
                  <th scope="col">Contributor</th>
                  <th scope="col">Daily / 30d</th>
                  <th scope="col">AI vs Real Ratio</th>
                  <th scope="col">Rejection Rate</th>
                  <th scope="col">Source Modes</th>
                  <th scope="col">Rate Limit / Day</th>
                  <th scope="col">Abuse Controls</th>
                </tr>
              </thead>
              <tbody>
                {analyticsRows.length === 0 ? (
                  <tr>
                    <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                      No contributor profiles loaded yet.
                    </td>
                  </tr>
                ) : (
                  analyticsRows.map((row) => {
                    const u = row.profile;
                    const draftVal = rateDrafts[u.ownerId] ?? String(u.rateLimitPerDay ?? 25);
                    return (
                      <tr key={u.ownerId}>
                        <th scope="row">
                          <div style={{ display: 'grid', gap: '0.18rem' }}>
                            <span>{u.displayName || 'Member'}</span>
                            <span
                              className="mono"
                              style={{ fontSize: '0.74rem', color: 'var(--text-muted)', fontWeight: 400 }}
                            >
                              {u.email}
                            </span>
                            <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                              <span className="badge">{u.role}</span>
                              {u.banned && <span className="badge badge-danger">BANNED</span>}
                            </div>
                          </div>
                        </th>

                        <td data-label="Daily / 30d" className="mono">
                          {row.dailyCount} / {row.monthlyCount}
                        </td>

                        <td data-label="AI vs Real Ratio">
                          <div style={{ display: 'grid', gap: '0.25rem', minWidth: '120px' }}>
                            <span className="mono" style={{ fontSize: '0.76rem' }}>
                              {row.aiCount} AI / {row.realCount} Real ({row.aiPct}%)
                            </span>
                            <div className="meter-track" style={{ height: '6px' }}>
                              <div
                                className="meter-fill"
                                style={{
                                  width: `${row.total === 0 ? 0 : row.aiPct}%`,
                                  background: 'var(--verdict-likely-ai)',
                                }}
                              />
                            </div>
                          </div>
                        </td>

                        <td data-label="Rejection Rate">
                          <span
                            className={`badge mono ${
                              row.rejectionRate >= 30 ? 'badge-danger' : 'badge-success'
                            }`}
                          >
                            {row.rejectionRate}%
                          </span>
                        </td>

                        <td data-label="Source Modes">
                          <div style={{ display: 'flex', gap: '0.25rem', flexWrap: 'wrap' }}>
                            {row.sourceModes.length === 0 ? (
                              <span style={{ color: 'var(--text-faint)' }}>—</span>
                            ) : (
                              row.sourceModes.map((m) => (
                                <span key={m} className="badge mono">
                                  {m}
                                </span>
                              ))
                            )}
                          </div>
                        </td>

                        <td data-label="Rate Limit / Day">
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                            <input
                              type="number"
                              min={0}
                              max={500}
                              aria-label={`Daily rate limit for ${u.email}`}
                              className="input mono"
                              style={{ width: '74px', padding: '0.3rem 0.45rem', fontSize: '0.82rem' }}
                              value={draftVal}
                              onChange={(e) =>
                                setRateDrafts((prev) => ({
                                  ...prev,
                                  [u.ownerId]: e.target.value,
                                }))
                              }
                            />
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={busyId === u.ownerId}
                              onClick={() => {
                                const parsed = Math.max(0, Math.min(500, Number(draftVal) || 0));
                                void handleModerateUser(
                                  u,
                                  { rateLimitPerDay: parsed },
                                  `Rate limit set to ${parsed}/day`,
                                );
                              }}
                            >
                              <SlidersHorizontal size={13} /> Save
                            </button>
                          </div>
                        </td>

                        <td data-label="Abuse Controls">
                          <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={busyId === u.ownerId}
                              title="Throttle contributor to 5 operations/day"
                              onClick={() => {
                                setRateDrafts((prev) => ({ ...prev, [u.ownerId]: '5' }));
                                void handleModerateUser(
                                  u,
                                  { rateLimitPerDay: 5 },
                                  'Account throttled to 5/day',
                                );
                              }}
                            >
                              <Gauge size={13} /> Throttle
                            </button>

                            <button
                              type="button"
                              className={`btn btn-sm ${u.banned ? 'btn-success' : 'btn-danger'}`}
                              disabled={busyId === u.ownerId || u.ownerId === user.uid}
                              onClick={() =>
                                void handleModerateUser(
                                  u,
                                  { banned: !u.banned },
                                  u.banned ? 'Account unbanned' : 'Account banned',
                                )
                              }
                            >
                              <Ban size={13} /> {u.banned ? 'Unban' : 'Ban'}
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Native <dialog> Confirmation for Deny & Unlearn */}
      <ConfirmDialog
        open={Boolean(pendingDenySub)}
        title="Deny & Mathematically Unlearn Sample?"
        description="This marks the submission denied, executes an exact Sherman-Morrison RLS rank-1 subtraction + k-NN vector removal from the online model, and excludes the sample ID from future checkpoint rebuilds."
        confirmLabel="Deny & Unlearn Sample"
        danger
        busy={Boolean(pendingDenySub && busyId === pendingDenySub.id)}
        onConfirm={async () => {
          if (pendingDenySub) {
            await handleReviewSubmission(pendingDenySub, 'deny');
          }
        }}
        onClose={() => setPendingDenySub(null)}
      />
    </div>
  );
};
