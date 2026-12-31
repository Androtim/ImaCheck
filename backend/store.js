import crypto from 'node:crypto';
import { initializeApp, getApps, getApp } from 'firebase-admin/app';
import { getAuth } from 'firebase-admin/auth';
import { getFirestore } from 'firebase-admin/firestore';

function sortDescByCreatedAt(items) {
  return [...items].sort((a, b) => {
    const ta = a?.createdAt ? Date.parse(a.createdAt) : 0;
    const tb = b?.createdAt ? Date.parse(b.createdAt) : 0;
    return tb - ta;
  });
}

function generateId(prefix = '') {
  const rand = crypto.randomBytes(10).toString('hex');
  return prefix ? `${prefix}_${rand}` : rand;
}

function clone(obj) {
  return obj === undefined ? undefined : structuredClone(obj);
}

/**
 * In-memory store strictly for automated tests when IMACHECK_TEST_STORE=memory
 * and K_SERVICE is NOT set.
 */
export class MemoryStore {
  constructor() {
    this.kind = 'memory';
    this.connected = true;
    this.userProfiles = new Map();
    this.contributorApplications = new Map();
    this.submissions = new Map();
    this.modelVersions = new Map();
    this.scanHistory = new Map();
    this.auditLogs = new Map();
    this.deviceTokens = new Map();
    this.submissionImages = new Map();
    this.systemDocs = new Map();
  }

  async checkConnection() {
    return this.connected;
  }

  async getUserProfile(uid) {
    const doc = this.userProfiles.get(uid);
    return doc ? clone(doc) : null;
  }

  async setUserProfile(uid, data) {
    const record = { id: uid, ...clone(data) };
    this.userProfiles.set(uid, record);
    return clone(record);
  }

  async updateUserProfile(uid, patch) {
    const existing = this.userProfiles.get(uid);
    if (!existing) return null;
    const updated = { ...existing, ...clone(patch) };
    this.userProfiles.set(uid, updated);
    return clone(updated);
  }

  async deleteUserProfile(uid) {
    return this.userProfiles.delete(uid);
  }

  async listUserProfiles() {
    return Array.from(this.userProfiles.values()).map(clone);
  }

  async createApplication(data) {
    const id = generateId('app');
    const record = { id, ...clone(data) };
    this.contributorApplications.set(id, record);
    return clone(record);
  }

  async getApplication(appId) {
    const doc = this.contributorApplications.get(appId);
    return doc ? clone(doc) : null;
  }

  async updateApplication(appId, patch) {
    const existing = this.contributorApplications.get(appId);
    if (!existing) return null;
    const updated = { ...existing, ...clone(patch) };
    this.contributorApplications.set(appId, updated);
    return clone(updated);
  }

  async listApplicationsByOwner(uid) {
    const items = [];
    for (const doc of this.contributorApplications.values()) {
      if (doc.ownerId === uid) items.push(clone(doc));
    }
    return sortDescByCreatedAt(items);
  }

  async listAllApplications() {
    return sortDescByCreatedAt(Array.from(this.contributorApplications.values()).map(clone));
  }

  async deleteApplicationsByOwner(uid) {
    let count = 0;
    for (const [id, doc] of this.contributorApplications.entries()) {
      if (doc.ownerId === uid) {
        this.contributorApplications.delete(id);
        count++;
      }
    }
    return count;
  }

  async createSubmission(data) {
    const id = data.id || generateId('sub');
    const record = { ...clone(data), id };
    this.submissions.set(id, record);
    return clone(record);
  }

  async getSubmission(subId) {
    const doc = this.submissions.get(subId);
    return doc ? clone(doc) : null;
  }

  async updateSubmission(subId, patch) {
    const existing = this.submissions.get(subId);
    if (!existing) return null;
    const updated = { ...existing, ...clone(patch) };
    this.submissions.set(subId, updated);
    return clone(updated);
  }

  async listSubmissionsByOwner(uid) {
    const items = [];
    for (const doc of this.submissions.values()) {
      if (doc.ownerId === uid) items.push(clone(doc));
    }
    return sortDescByCreatedAt(items);
  }

  async listAppliedSubmissions() {
    const items = [];
    for (const doc of this.submissions.values()) {
      if (
        doc.appliedToOnlineModel === true &&
        (doc.status === 'approved' || doc.status === 'auto_approved')
      ) {
        items.push(clone(doc));
      }
    }
    return items;
  }

  async listAllSubmissions() {
    return sortDescByCreatedAt(Array.from(this.submissions.values()).map(clone));
  }

  async listModelVersions() {
    return sortDescByCreatedAt(Array.from(this.modelVersions.values()).map(clone));
  }

  async createModelVersion(data) {
    const id = data.id || generateId('mv');
    const record = { ...clone(data), id };
    this.modelVersions.set(id, record);
    return clone(record);
  }

  async getActiveModelVersion(tier) {
    for (const doc of this.modelVersions.values()) {
      if (doc.tier === tier && doc.isActive === true) {
        return clone(doc);
      }
    }
    return null;
  }

  async updateModelVersion(versionId, patch) {
    const existing = this.modelVersions.get(versionId);
    if (!existing) return null;
    const updated = { ...existing, ...clone(patch) };
    this.modelVersions.set(versionId, updated);
    return clone(updated);
  }

  async deactivateModelVersionsForTier(tier, exceptId = null) {
    for (const [id, doc] of this.modelVersions.entries()) {
      if (doc.tier === tier && doc.isActive && id !== exceptId) {
        this.modelVersions.set(id, { ...doc, isActive: false });
      }
    }
  }

  async listScanHistoryByOwner(uid, limit = 100) {
    const items = [];
    for (const doc of this.scanHistory.values()) {
      if (doc.ownerId === uid) items.push(clone(doc));
    }
    return sortDescByCreatedAt(items).slice(0, limit);
  }

  async createScanHistory(data) {
    const id = generateId('scan');
    const record = { id, ...clone(data) };
    this.scanHistory.set(id, record);
    return clone(record);
  }

  async deleteScanHistoryByOwner(uid) {
    let count = 0;
    for (const [id, doc] of this.scanHistory.entries()) {
      if (doc.ownerId === uid) {
        this.scanHistory.delete(id);
        count++;
      }
    }
    return count;
  }

  async createAuditLog(data) {
    const id = generateId('log');
    const record = { id, ...clone(data) };
    this.auditLogs.set(id, record);
    return clone(record);
  }

  async listAuditLogs(limit = 100) {
    return sortDescByCreatedAt(Array.from(this.auditLogs.values()).map(clone)).slice(0, limit);
  }

  async createDeviceToken(tokenHash, data) {
    const record = { id: tokenHash, ...clone(data) };
    this.deviceTokens.set(tokenHash, record);
    return clone(record);
  }

  async getDeviceToken(tokenHash) {
    const doc = this.deviceTokens.get(tokenHash);
    return doc ? clone(doc) : null;
  }

  async listDeviceTokensByUid(uid) {
    const items = [];
    for (const doc of this.deviceTokens.values()) {
      if (doc.uid === uid && !doc.revoked) items.push(clone(doc));
    }
    return sortDescByCreatedAt(items);
  }

  async touchDeviceToken(tokenHash, lastUsedAt) {
    const existing = this.deviceTokens.get(tokenHash);
    if (!existing) return null;
    const updated = { ...existing, lastUsedAt };
    this.deviceTokens.set(tokenHash, updated);
    return clone(updated);
  }

  async revokeDeviceToken(tokenHash, revokedAt) {
    const existing = this.deviceTokens.get(tokenHash);
    if (!existing) return null;
    const updated = { ...existing, revoked: true, revokedAt };
    this.deviceTokens.set(tokenHash, updated);
    return clone(updated);
  }

  async deleteDeviceTokensByOwner(uid) {
    let count = 0;
    for (const [id, doc] of this.deviceTokens.entries()) {
      if (doc.uid === uid) {
        this.deviceTokens.delete(id);
        count++;
      }
    }
    return count;
  }

  async putSubmissionImage(subId, buffer) {
    const buf = Buffer.isBuffer(buffer) ? Buffer.from(buffer) : Buffer.from(buffer);
    this.submissionImages.set(subId, buf);
    return true;
  }

  async getSubmissionImage(subId) {
    const buf = this.submissionImages.get(subId);
    return buf ? Buffer.from(buf) : null;
  }

  async deleteSubmissionImage(subId) {
    return this.submissionImages.delete(subId);
  }

  async getSystemDoc(docId) {
    const doc = this.systemDocs.get(docId);
    return doc ? clone(doc) : null;
  }

  async setSystemDoc(docId, data) {
    const record = { id: docId, ...clone(data) };
    this.systemDocs.set(docId, record);
    return clone(record);
  }
}

/**
 * Production Cloud Firestore store using firebase-admin/firestore
 * targeting firebase-applet-config.json's firestoreDatabaseId ("imacheck-db").
 */
export class FirestoreStore {
  constructor(firebaseConfig) {
    this.kind = 'firestore';
    this.firebaseConfig = firebaseConfig;
    this.connected = false;

    const app =
      getApps().length > 0
        ? getApp()
        : initializeApp({
            projectId: firebaseConfig.projectId,
          });

    this.adminApp = app;
    this.auth = getAuth(app);
    this.db = getFirestore(app, firebaseConfig.firestoreDatabaseId);
  }

  async checkConnection() {
    try {
      await this.db.collection('modelVersions').limit(1).get();
      this.connected = true;
      return true;
    } catch {
      this.connected = false;
      return false;
    }
  }

  async getUserProfile(uid) {
    const snap = await this.db.collection('userProfiles').doc(uid).get();
    if (!snap.exists) return null;
    return { id: snap.id, ...snap.data() };
  }

  async setUserProfile(uid, data) {
    const payload = { ...data };
    delete payload.id;
    await this.db.collection('userProfiles').doc(uid).set(payload);
    return { id: uid, ...payload };
  }

  async updateUserProfile(uid, patch) {
    const ref = this.db.collection('userProfiles').doc(uid);
    const snap = await ref.get();
    if (!snap.exists) return null;
    const payload = { ...patch };
    delete payload.id;
    await ref.update(payload);
    const after = await ref.get();
    return { id: after.id, ...after.data() };
  }

  async deleteUserProfile(uid) {
    await this.db.collection('userProfiles').doc(uid).delete();
    return true;
  }

  async listUserProfiles() {
    const snap = await this.db.collection('userProfiles').get();
    return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
  }

  async createApplication(data) {
    const payload = { ...data };
    delete payload.id;
    const ref = await this.db.collection('contributorApplications').add(payload);
    return { id: ref.id, ...payload };
  }

  async getApplication(appId) {
    const snap = await this.db.collection('contributorApplications').doc(appId).get();
    if (!snap.exists) return null;
    return { id: snap.id, ...snap.data() };
  }

  async updateApplication(appId, patch) {
    const ref = this.db.collection('contributorApplications').doc(appId);
    const snap = await ref.get();
    if (!snap.exists) return null;
    const payload = { ...patch };
    delete payload.id;
    await ref.update(payload);
    const after = await ref.get();
    return { id: after.id, ...after.data() };
  }

  async listApplicationsByOwner(uid) {
    const snap = await this.db
      .collection('contributorApplications')
      .where('ownerId', '==', uid)
      .get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
  }

  async listAllApplications() {
    const snap = await this.db.collection('contributorApplications').get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
  }

  async deleteApplicationsByOwner(uid) {
    const snap = await this.db
      .collection('contributorApplications')
      .where('ownerId', '==', uid)
      .get();
    if (snap.empty) return 0;
    let deleted = 0;
    for (let i = 0; i < snap.docs.length; i += 400) {
      const batch = this.db.batch();
      const slice = snap.docs.slice(i, i + 400);
      for (const doc of slice) {
        batch.delete(doc.ref);
        deleted++;
      }
      await batch.commit();
    }
    return deleted;
  }

  async createSubmission(data) {
    const payload = { ...data };
    const explicitId = payload.id;
    delete payload.id;
    if (explicitId) {
      await this.db.collection('submissions').doc(explicitId).set(payload);
      return { id: explicitId, ...payload };
    }
    const ref = await this.db.collection('submissions').add(payload);
    return { id: ref.id, ...payload };
  }

  async getSubmission(subId) {
    const snap = await this.db.collection('submissions').doc(subId).get();
    if (!snap.exists) return null;
    return { id: snap.id, ...snap.data() };
  }

  async updateSubmission(subId, patch) {
    const ref = this.db.collection('submissions').doc(subId);
    const snap = await ref.get();
    if (!snap.exists) return null;
    const payload = { ...patch };
    delete payload.id;
    await ref.update(payload);
    const after = await ref.get();
    return { id: after.id, ...after.data() };
  }

  async listSubmissionsByOwner(uid) {
    const snap = await this.db.collection('submissions').where('ownerId', '==', uid).get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
  }

  async listAppliedSubmissions() {
    const snap = await this.db
      .collection('submissions')
      .where('appliedToOnlineModel', '==', true)
      .get();
    return snap.docs
      .map((d) => ({ id: d.id, ...d.data() }))
      .filter((s) => s.status === 'approved' || s.status === 'auto_approved');
  }

  async listAllSubmissions() {
    const snap = await this.db.collection('submissions').get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
  }

  async listModelVersions() {
    const snap = await this.db.collection('modelVersions').get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
  }

  async createModelVersion(data) {
    const payload = { ...data };
    delete payload.id;
    const ref = await this.db.collection('modelVersions').add(payload);
    return { id: ref.id, ...payload };
  }

  async getActiveModelVersion(tier) {
    const snap = await this.db
      .collection('modelVersions')
      .where('tier', '==', tier)
      .get();
    const active = snap.docs
      .map((d) => ({ id: d.id, ...d.data() }))
      .find((m) => m.isActive === true);
    return active || null;
  }

  async updateModelVersion(versionId, patch) {
    const ref = this.db.collection('modelVersions').doc(versionId);
    const snap = await ref.get();
    if (!snap.exists) return null;
    const payload = { ...patch };
    delete payload.id;
    await ref.update(payload);
    const after = await ref.get();
    return { id: after.id, ...after.data() };
  }

  async deactivateModelVersionsForTier(tier, exceptId = null) {
    const snap = await this.db
      .collection('modelVersions')
      .where('tier', '==', tier)
      .get();
    const toUpdate = snap.docs.filter((d) => d.data().isActive === true && d.id !== exceptId);
    if (toUpdate.length === 0) return;
    const batch = this.db.batch();
    for (const doc of toUpdate) {
      batch.update(doc.ref, { isActive: false });
    }
    await batch.commit();
  }

  async listScanHistoryByOwner(uid, limit = 100) {
    const snap = await this.db.collection('scanHistory').where('ownerId', '==', uid).get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() }))).slice(0, limit);
  }

  async createScanHistory(data) {
    const payload = { ...data };
    delete payload.id;
    const ref = await this.db.collection('scanHistory').add(payload);
    return { id: ref.id, ...payload };
  }

  async deleteScanHistoryByOwner(uid) {
    const snap = await this.db.collection('scanHistory').where('ownerId', '==', uid).get();
    if (snap.empty) return 0;
    let deleted = 0;
    for (let i = 0; i < snap.docs.length; i += 400) {
      const batch = this.db.batch();
      const slice = snap.docs.slice(i, i + 400);
      for (const doc of slice) {
        batch.delete(doc.ref);
        deleted++;
      }
      await batch.commit();
    }
    return deleted;
  }

  async createAuditLog(data) {
    const payload = { ...data };
    delete payload.id;
    const ref = await this.db.collection('auditLogs').add(payload);
    return { id: ref.id, ...payload };
  }

  async listAuditLogs(limit = 100) {
    const snap = await this.db.collection('auditLogs').get();
    return sortDescByCreatedAt(snap.docs.map((d) => ({ id: d.id, ...d.data() }))).slice(0, limit);
  }

  async createDeviceToken(tokenHash, data) {
    const payload = { ...data };
    delete payload.id;
    await this.db.collection('device_tokens').doc(tokenHash).set(payload);
    return { id: tokenHash, ...payload };
  }

  async getDeviceToken(tokenHash) {
    const snap = await this.db.collection('device_tokens').doc(tokenHash).get();
    if (!snap.exists) return null;
    return { id: snap.id, ...snap.data() };
  }

  async listDeviceTokensByUid(uid) {
    const snap = await this.db.collection('device_tokens').where('uid', '==', uid).get();
    return sortDescByCreatedAt(
      snap.docs
        .map((d) => ({ id: d.id, ...d.data() }))
        .filter((d) => !d.revoked)
    );
  }

  async touchDeviceToken(tokenHash, lastUsedAt) {
    const ref = this.db.collection('device_tokens').doc(tokenHash);
    await ref.update({ lastUsedAt });
    return true;
  }

  async revokeDeviceToken(tokenHash, revokedAt) {
    const ref = this.db.collection('device_tokens').doc(tokenHash);
    const snap = await ref.get();
    if (!snap.exists) return null;
    await ref.update({ revoked: true, revokedAt });
    const after = await ref.get();
    return { id: after.id, ...after.data() };
  }

  async deleteDeviceTokensByOwner(uid) {
    const snap = await this.db.collection('device_tokens').where('uid', '==', uid).get();
    if (snap.empty) return 0;
    let deleted = 0;
    for (let i = 0; i < snap.docs.length; i += 400) {
      const batch = this.db.batch();
      const slice = snap.docs.slice(i, i + 400);
      for (const doc of slice) {
        batch.delete(doc.ref);
        deleted++;
      }
      await batch.commit();
    }
    return deleted;
  }

  async putSubmissionImage(_subId, _buffer) {
    return false;
  }

  async getSubmissionImage(_subId) {
    return null;
  }

  async deleteSubmissionImage(_subId) {
    return false;
  }

  async getSystemDoc(docId) {
    const snap = await this.db.collection('system').doc(docId).get();
    if (!snap.exists) return null;
    return { id: snap.id, ...snap.data() };
  }

  async setSystemDoc(docId, data) {
    const payload = { ...data };
    delete payload.id;
    await this.db.collection('system').doc(docId).set(payload, { merge: true });
    return { id: docId, ...payload };
  }
}

export function createStore(config) {
  if (config.testMemoryMode && !process.env.K_SERVICE) {
    return new MemoryStore();
  }
  return new FirestoreStore(config.firebase);
}
