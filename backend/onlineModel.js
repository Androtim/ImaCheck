import { AnalyticOnlineHead, LIGHTWEIGHT_FEATURE_DIM } from '@imacheck/core';

/**
 * Manages the in-memory AnalyticOnlineHead (RLS Ridge + Cosine k-NN)
 * hydrated from Firestore approved/auto_approved submissions so instant
 * continuous learning and exact mathematical unlearning survive restarts.
 */
export class OnlineModelService {
  constructor(options = {}) {
    this.dim = options.dim || LIGHTWEIGHT_FEATURE_DIM;
    this.head = new AnalyticOnlineHead(this.dim, {
      lambda: options.lambda ?? 1.0,
      topK: options.topK ?? 5,
    });
    this.revokedIds = new Set();
    this.hydrated = false;
    this.lastUpdatedAt = null;
  }

  async hydrateFromStore(store) {
    try {
      const allSubs = await store.listAllSubmissions();
      let loaded = 0;
      for (const sub of allSubs) {
        if (sub.status === 'revoked_gdpr' || sub.status === 'denied') {
          this.revokedIds.add(sub.id);
          continue;
        }
        if (
          sub.appliedToOnlineModel === true &&
          (sub.status === 'approved' || sub.status === 'auto_approved') &&
          Array.isArray(sub.embedding) &&
          sub.embedding.length === this.dim
        ) {
          const label = sub.label === 'ai' ? 1 : 0;
          this.head.addSample(sub.id, sub.embedding, label);
          loaded++;
        }
      }
      this.hydrated = true;
      this.lastUpdatedAt = new Date().toISOString();
      return { ok: true, loaded, revoked: this.revokedIds.size };
    } catch (err) {
      // Do not crash server startup if Firestore credentials are unavailable locally.
      this.hydrated = false;
      return { ok: false, loaded: 0, revoked: this.revokedIds.size, error: err?.message || 'hydration_failed' };
    }
  }

  addSample(sampleId, embedding, label) {
    const numericLabel = label === 1 || label === 'ai' ? 1 : 0;
    this.revokedIds.delete(sampleId);
    this.head.addSample(sampleId, embedding, numericLabel);
    this.lastUpdatedAt = new Date().toISOString();
    return this.getStats();
  }

  unlearnSample(sampleId) {
    const removed = this.head.unlearnSample(sampleId);
    this.revokedIds.add(sampleId);
    this.lastUpdatedAt = new Date().toISOString();
    return removed;
  }

  hasSample(sampleId) {
    return this.head.hasSample(sampleId);
  }

  predict(features, baseProb) {
    return this.head.predict(features, baseProb);
  }

  getWeightsSnapshot() {
    return Array.from(this.head.getWeights());
  }

  getStats() {
    return {
      sampleCount: this.head.size,
      revokedCount: this.revokedIds.size,
      dim: this.dim,
      hydrated: this.hydrated,
      lastUpdatedAt: this.lastUpdatedAt,
    };
  }
}
