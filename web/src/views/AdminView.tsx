import React, { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, Ban, Check, X } from 'lucide-react';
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

type AdminTab = 'submissions' | 'applications' | 'contributors';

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
  const { user, profile, settings, navigate, pushToast } = useApp();

  const [activeTab, setActiveTab] = useState<AdminTab>('submissions');
  const [applications, setApplications] = useState<ApplicationRecord[]>([]);
  const [submissions, setSubmissions] = useState<SubmissionRecordDoc[]>([]);
  const [users, setUsers] = useState<UserProfileDoc[]>([]);

  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [mediaFilter, setMediaFilter] = useState<string>('all');
  const [labelFilter, setLabelFilter] = useState<string>('all');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [unlearnNotice, setUnlearnNotice] = useState<string | null>(null);

  const [pendingDenySub, setPendingDenySub] = useState<SubmissionRecordDoc | null>(null);
  const [pendingBanUser, setPendingBanUser] = useState<UserProfileDoc | null>(null);
  const [rateDrafts, setRateDrafts] = useState<Record<string, string>>({});

  const isAdmin = Boolean(user && profile?.role === 'admin');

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
    const pendingSubs = submissions.filter((s) => s.status === 'pending').length;
    const pendingApps = applications.filter((a) => a.status === 'pending').length;
    const onlineActive = submissions.filter((s) => s.appliedToOnlineModel).length;
    const activeContribs = users.filter(
      (u) => !u.banned && (u.role === 'contributor' || u.role === 'core_trusted' || u.role === 'admin'),
    ).length;
    return { pendingSubs, pendingApps, onlineActive, activeContribs };
  }, [applications, submissions, users]);

  const filteredSubmissions = useMemo(() => {
    return submissions.filter((s) => {
      if (statusFilter !== 'all' && s.status !== statusFilter) return false;
      if (mediaFilter !== 'all' && s.mediaType !== mediaFilter) return false;
      if (labelFilter !== 'all' && s.label !== labelFilter) return false;
      return true;
    });
  }, [labelFilter, mediaFilter, statusFilter, submissions]);

  const contributorRows = useMemo(() => {
    const userById = new Map(users.map((u) => [u.ownerId, u]));
    return users.map((u) => {
      const userSubs = submissions.filter((s) => s.ownerId === u.ownerId);
      const approved = userSubs.filter(
        (s) => s.status === 'approved' || s.status === 'auto_approved',
      ).length;
      const denied = userSubs.filter(
        (s) => s.status === 'denied' || s.status === 'revoked_gdpr',
      ).length;
      return { profile: u, approved, denied, total: userSubs.length, exists: userById.has(u.ownerId) };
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
          title: 'Application decision failed',
          detail: apiRes.error || 'Server rejected the moderation request.',
        });
        return;
      }
      pushToast({
        tone: decision === 'reject' ? 'info' : 'success',
        title:
          decision === 'approve_core_trusted'
            ? 'Granted Core Auto-Trusted (Tier 2)'
            : decision === 'approve_contributor'
              ? 'Approved Trusted Contributor (Tier 1)'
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
          ? `Specimen #${sub.imageHash.slice(0, 8)} denied and mathematically unlearned via exact RLS rank-1 downdate + k-NN removal.`
          : `Specimen #${sub.imageHash.slice(0, 8)} denied and excluded from future checkpoint manifests.`;
        setUnlearnNotice(msg);
        pushToast({
          tone: 'success',
          title: apiRes.unlearned ? 'Denied & Mathematically Unlearned' : 'Specimen Denied',
        });
      } else {
        pushToast({
          tone: 'success',
          title: 'Specimen approved & applied to online head',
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
          title: 'Moderation update failed',
          detail: apiRes.error || 'Server rejected the moderation request.',
        });
        return;
      }
      pushToast({ tone: 'success', title: successTitle, detail: target.email });
    } finally {
      setBusyId(null);
      setPendingBanUser(null);
    }
  };

  // Clean 403 Editorial Plate for non-admins / signed-out visitors
  if (!isAdmin) {
    return (
      <div className="page-narrow">
        <div
          className="panel panel-pad"
          style={{ maxWidth: '520px', margin: '32px auto', display: 'grid', gap: '12px' }}
        >
          <span className="instrument-label">403 · RESTRICTED CONSOLE</span>
          <h1 className="page-h1" style={{ fontSize: '26px' }}>
            Administrator privileges required.
          </h1>
          <p style={{ margin: 0, fontSize: '14px', color: 'var(--text-secondary)' }}>
            This operational console is restricted to authorized ImaCheck administrators for
            specimen moderation, exact unlearning, and abuse rate-limiting.
          </p>
          <div style={{ marginTop: '6px' }}>
            <button type="button" className="btn" onClick={() => navigate('inspector')}>
              <ArrowLeft size={14} strokeWidth={1.5} /> Return to Inspector
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="page-wide">
      <header>
        <h1 className="page-h1">Moderation &amp; Forensic Operations</h1>
        <p className="page-subtitle">
          Review community specimens, manage exact unlearning on the online analytic head, and
          enforce contributor quotas.
        </p>
      </header>

      {/* Monochrome 4-Cell KPI Telemetry Strip */}
      <div className="kpi-strip" aria-label="Operational metrics">
        <div className="kpi-cell">
          <div className="instrument-label">PENDING SPECIMENS</div>
          <div className="kpi-val">{kpis.pendingSubs}</div>
        </div>
        <div className="kpi-cell">
          <div className="instrument-label">PENDING APPLICATIONS</div>
          <div className="kpi-val">{kpis.pendingApps}</div>
        </div>
        <div className="kpi-cell">
          <div className="instrument-label">ONLINE HEAD SAMPLES</div>
          <div className="kpi-val">{kpis.onlineActive}</div>
        </div>
        <div className="kpi-cell">
          <div className="instrument-label">ACTIVE CONTRIBUTORS</div>
          <div className="kpi-val">{kpis.activeContribs}</div>
        </div>
      </div>

      {unlearnNotice && (
        <div className="notice-bar success" style={{ marginTop: '16px' }} role="status">
          <span>
            <strong>Exact Unlearning Confirmed:</strong> {unlearnNotice}
          </span>
          <button
            type="button"
            className="btn btn-ghost btn-xs"
            onClick={() => setUnlearnNotice(null)}
            aria-label="Dismiss notice"
          >
            <X size={14} strokeWidth={1.5} />
          </button>
        </div>
      )}

      {/* Hairline Sub-Navigation Tabs */}
      <div className="hairline-tabs" style={{ marginTop: '24px', marginBottom: '16px' }}>
        <div className="hairline-tablist" role="tablist" aria-label="Admin sections">
          <button
            type="button"
            role="tab"
            id="admin-tab-submissions"
            className="hairline-tab"
            aria-selected={activeTab === 'submissions'}
            onClick={() => setActiveTab('submissions')}
          >
            Review Queue ({submissions.length})
          </button>
          <button
            type="button"
            role="tab"
            id="admin-tab-applications"
            className="hairline-tab"
            aria-selected={activeTab === 'applications'}
            onClick={() => setActiveTab('applications')}
          >
            Applications ({applications.length})
          </button>
          <button
            type="button"
            role="tab"
            id="admin-tab-contributors"
            className="hairline-tab"
            aria-selected={activeTab === 'contributors'}
            onClick={() => setActiveTab('contributors')}
          >
            Contributors &amp; Limits ({users.length})
          </button>
        </div>
      </div>

      {/* Tab 1: Review Queue */}
      <div role="tabpanel" aria-labelledby="admin-tab-submissions" hidden={activeTab !== 'submissions'}>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginBottom: '12px' }}>
          <select
            aria-label="Filter by status"
            className="select"
            style={{ width: 'auto', fontSize: '13px', padding: '6px 10px' }}
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="all">Status: All</option>
            <option value="pending">Pending</option>
            <option value="auto_approved">Auto-Approved</option>
            <option value="approved">Approved</option>
            <option value="denied">Denied</option>
            <option value="revoked_gdpr">Revoked (GDPR)</option>
          </select>

          <select
            aria-label="Filter by media type"
            className="select"
            style={{ width: 'auto', fontSize: '13px', padding: '6px 10px' }}
            value={mediaFilter}
            onChange={(e) => setMediaFilter(e.target.value)}
          >
            <option value="all">Media: All</option>
            {(Object.keys(MEDIA_TYPE_LABELS) as MediaType[]).map((mt) => (
              <option key={mt} value={mt}>
                {MEDIA_TYPE_LABELS[mt]}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by ground truth"
            className="select"
            style={{ width: 'auto', fontSize: '13px', padding: '6px 10px' }}
            value={labelFilter}
            onChange={(e) => setLabelFilter(e.target.value)}
          >
            <option value="all">Label: All</option>
            <option value="ai">AI</option>
            <option value="real">Real</option>
          </select>
        </div>

        <div className="editorial-table-wrap">
          <table className="editorial-table">
            <thead>
              <tr>
                <th scope="col">Specimen</th>
                <th scope="col">Ground Truth</th>
                <th scope="col">Media &amp; Source</th>
                <th scope="col">Status &amp; Head Sync</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredSubmissions.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ color: 'var(--text-muted)', textAlign: 'center' }}>
                    No specimens match the selected filters.
                  </td>
                </tr>
              ) : (
                filteredSubmissions.map((sub) => (
                  <tr key={sub.id}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                        {sub.thumbnailDataUrl ? (
                          <img
                            src={sub.thumbnailDataUrl}
                            alt=""
                            style={{
                              width: 44,
                              height: 44,
                              objectFit: 'cover',
                              borderRadius: 'var(--radius-xs)',
                              border: '1px solid var(--border)',
                              flexShrink: 0,
                            }}
                          />
                        ) : (
                          <div
                            style={{
                              width: 44,
                              height: 44,
                              borderRadius: 'var(--radius-xs)',
                              border: '1px solid var(--border)',
                              background: 'var(--surface-subtle)',
                              flexShrink: 0,
                            }}
                          />
                        )}
                        <div style={{ display: 'grid', gap: '2px' }}>
                          <span className="mono" style={{ fontSize: '12px' }}>
                            #{sub.imageHash.slice(0, 8)}
                          </span>
                          <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                            {new Date(sub.createdAt).toLocaleDateString()}
                          </span>
                        </div>
                      </div>
                    </td>
                    <td>
                      <span
                        className={
                          sub.label === 'ai' ? 'stamp stamp-likely-ai' : 'stamp stamp-likely-real'
                        }
                      >
                        {sub.label.toUpperCase()}
                      </span>
                    </td>
                    <td>
                      <div>{MEDIA_TYPE_LABELS[sub.mediaType]}</div>
                      <div className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                        {sub.sourceMode}
                        {sub.generatorHint ? ` · ${sub.generatorHint}` : ''}
                      </div>
                    </td>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                        <span className="stamp stamp-neutral">{sub.status.replace('_', ' ')}</span>
                        {sub.appliedToOnlineModel && (
                          <span className="mono" style={{ fontSize: '11px', color: 'var(--verdict-real)' }}>
                            ● Applied
                          </span>
                        )}
                      </div>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '6px', flexWrap: 'nowrap' }}>
                        <button
                          type="button"
                          className="btn btn-approve btn-sm"
                          disabled={busyId === sub.id || sub.status === 'approved'}
                          onClick={() => void handleReviewSubmission(sub, 'approve')}
                        >
                          <Check size={13} strokeWidth={1.5} /> Approve
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          disabled={busyId === sub.id || sub.status === 'denied'}
                          onClick={() => setPendingDenySub(sub)}
                        >
                          <Ban size={13} strokeWidth={1.5} /> Deny &amp; Unlearn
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

      {/* Tab 2: Applications */}
      <div role="tabpanel" aria-labelledby="admin-tab-applications" hidden={activeTab !== 'applications'}>
        <div className="editorial-table-wrap">
          <table className="editorial-table">
            <thead>
              <tr>
                <th scope="col">Applicant</th>
                <th scope="col">Motivation</th>
                <th scope="col">Submitted</th>
                <th scope="col">Status</th>
                <th scope="col">Decision</th>
              </tr>
            </thead>
            <tbody>
              {applications.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ color: 'var(--text-muted)', textAlign: 'center' }}>
                    No contributor applications yet.
                  </td>
                </tr>
              ) : (
                applications.map((app) => (
                  <tr key={app.id}>
                    <td>
                      <div style={{ fontWeight: 500 }}>{app.displayName || 'Applicant'}</div>
                      <div className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                        {app.email}
                      </div>
                    </td>
                    <td style={{ maxWidth: '340px', fontSize: '13px', color: 'var(--text-secondary)' }}>
                      {app.reason}
                    </td>
                    <td className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                      {new Date(app.createdAt).toLocaleDateString()}
                    </td>
                    <td>
                      <span
                        className={
                          app.status === 'approved'
                            ? 'stamp stamp-likely-real'
                            : app.status === 'rejected'
                              ? 'stamp stamp-likely-ai'
                              : 'stamp stamp-uncertain'
                        }
                      >
                        {app.status}
                      </span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn btn-approve btn-sm"
                          disabled={busyId === app.id}
                          onClick={() => void handleReviewApplication(app, 'approve_contributor')}
                        >
                          Approve Tier 1
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={busyId === app.id}
                          onClick={() => void handleReviewApplication(app, 'approve_core_trusted')}
                        >
                          Grant Core Tier 2
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          disabled={busyId === app.id}
                          onClick={() => void handleReviewApplication(app, 'reject')}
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
      </div>

      {/* Tab 3: Contributors & Rate Limits */}
      <div role="tabpanel" aria-labelledby="admin-tab-contributors" hidden={activeTab !== 'contributors'}>
        <div className="editorial-table-wrap">
          <table className="editorial-table">
            <thead>
              <tr>
                <th scope="col">Contributor</th>
                <th scope="col">Role</th>
                <th scope="col">Volume</th>
                <th scope="col">Daily Quota</th>
                <th scope="col">Access</th>
              </tr>
            </thead>
            <tbody>
              {contributorRows.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ color: 'var(--text-muted)', textAlign: 'center' }}>
                    No user profiles loaded yet.
                  </td>
                </tr>
              ) : (
                contributorRows.map((row) => {
                  const u = row.profile;
                  const draftVal = rateDrafts[u.ownerId] ?? String(u.rateLimitPerDay ?? 25);
                  return (
                    <tr key={u.ownerId}>
                      <td>
                        <div style={{ fontWeight: 500 }}>{u.displayName || 'Member'}</div>
                        <div className="mono" style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                          {u.email}
                        </div>
                      </td>
                      <td>
                        <select
                          aria-label={`Role for ${u.email}`}
                          className="select"
                          style={{ width: 'auto', fontSize: '12.5px', padding: '5px 8px' }}
                          value={u.role}
                          disabled={busyId === u.ownerId || u.ownerId === user?.uid}
                          onChange={(e) => {
                            const nextRole = e.target.value as UserRole;
                            void handleModerateUser(u, { role: nextRole }, `Role updated to ${nextRole}`);
                          }}
                        >
                          <option value="user">user</option>
                          <option value="contributor">contributor</option>
                          <option value="core_trusted">core_trusted</option>
                          <option value="admin">admin</option>
                        </select>
                      </td>
                      <td className="mono" style={{ fontSize: '12px', whiteSpace: 'nowrap' }}>
                        {row.approved} approved · {row.denied} denied
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <input
                            type="number"
                            min={0}
                            max={10000}
                            aria-label={`Daily quota for ${u.email}`}
                            className="input mono"
                            style={{ width: '68px', padding: '5px 6px', fontSize: '12.5px' }}
                            value={draftVal}
                            onChange={(e) =>
                              setRateDrafts((prev) => ({ ...prev, [u.ownerId]: e.target.value }))
                            }
                          />
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={busyId === u.ownerId}
                            onClick={() => {
                              const parsed = Math.max(0, Math.min(10000, Math.round(Number(draftVal) || 0)));
                              void handleModerateUser(
                                u,
                                { rateLimitPerDay: parsed },
                                `Daily quota set to ${parsed}`,
                              );
                            }}
                          >
                            Save
                          </button>
                        </div>
                      </td>
                      <td>
                        <button
                          type="button"
                          className={`btn btn-sm ${u.banned ? 'btn-approve' : 'btn-danger'}`}
                          disabled={busyId === u.ownerId || u.ownerId === user?.uid}
                          onClick={() => setPendingBanUser(u)}
                        >
                          {u.banned ? 'Unban' : 'Ban'}
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confirm Deny & Unlearn */}
      <ConfirmDialog
        open={Boolean(pendingDenySub)}
        title="Deny & Mathematically Unlearn Specimen?"
        description={
          pendingDenySub?.appliedToOnlineModel
            ? 'This specimen is currently active in the online analytic head. Denying it will immediately execute an exact Sherman-Morrison RLS rank-1 downdate + k-NN removal and exclude it from future checkpoint builds.'
            : 'This marks the specimen denied and permanently prevents it from entering the online analytic head or future checkpoints.'
        }
        confirmLabel="Deny & Unlearn"
        danger
        busy={Boolean(pendingDenySub && busyId === pendingDenySub.id)}
        onConfirm={async () => {
          if (pendingDenySub) await handleReviewSubmission(pendingDenySub, 'deny');
        }}
        onClose={() => setPendingDenySub(null)}
      />

      {/* Confirm Ban / Unban */}
      <ConfirmDialog
        open={Boolean(pendingBanUser)}
        title={pendingBanUser?.banned ? 'Restore Account Access?' : 'Ban Contributor Account?'}
        description={
          pendingBanUser?.banned
            ? `Re-enable Deep Check and submission privileges for ${pendingBanUser.email}.`
            : `Immediately suspend Deep Check and specimen submission access for ${pendingBanUser?.email}.`
        }
        confirmLabel={pendingBanUser?.banned ? 'Unban Account' : 'Ban Account'}
        danger={!pendingBanUser?.banned}
        busy={Boolean(pendingBanUser && busyId === pendingBanUser.ownerId)}
        onConfirm={async () => {
          if (pendingBanUser) {
            await handleModerateUser(
              pendingBanUser,
              { banned: !pendingBanUser.banned },
              pendingBanUser.banned ? 'Account unbanned' : 'Account banned',
            );
          }
        }}
        onClose={() => setPendingBanUser(null)}
      />
    </div>
  );
};
