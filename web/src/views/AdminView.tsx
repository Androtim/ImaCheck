import React, { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, Ban, Check } from 'lucide-react';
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
      pushToast({ tone: 'success', title: decision === 'reject' ? 'Rejected' : 'Approved' });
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
                          {sub.thumbnailDataUrl && (
                            <img
                              src={sub.thumbnailDataUrl}
                              alt=""
                              style={{ width: 40, height: 40, borderRadius: '8px', objectFit: 'cover' }}
                            />
                          )}
                          <span className="mono" style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                            {sub.imageHash.slice(0, 8)}
                          </span>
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
                            disabled={busyId === sub.id || sub.status === 'approved'}
                            onClick={() => void handleDecideSub(sub, 'approve')}
                          >
                            <Check size={12} /> Approve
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
                          Contributor
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          disabled={busyId === app.id}
                          onClick={() => void handleDecideApp(app, 'approve_core_trusted')}
                        >
                          Auto-trusted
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

      {activeTab === 'contributors' && (
        <div className="table-scroll">
          <table className="clean-table">
            <thead>
              <tr>
                <th>User</th>
                <th>Role</th>
                <th>Daily limit</th>
                <th>Access</th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => {
                const draftVal = rateDrafts[u.ownerId] ?? String(u.rateLimitPerDay ?? 25);
                return (
                  <tr key={u.ownerId}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{u.displayName || 'Member'}</div>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{u.email}</div>
                    </td>
                    <td>
                      <select
                        aria-label={`Role for ${u.email}`}
                        className="select"
                        style={{ width: 'auto', padding: '5px 8px', fontSize: '13px' }}
                        value={u.role}
                        disabled={busyId === u.ownerId || u.ownerId === user?.uid}
                        onChange={(e) =>
                          void handleModerate(u, { role: e.target.value as UserRole }, 'Role updated')
                        }
                      >
                        <option value="user">user</option>
                        <option value="contributor">contributor</option>
                        <option value="core_trusted">core_trusted</option>
                        <option value="admin">admin</option>
                      </select>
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
