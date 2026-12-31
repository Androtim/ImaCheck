import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import * as ort from 'onnxruntime-node';
import {
  stripSensitiveMetadata,
  ONNX_INPUT_SIZE,
  rgbaToNchwFloat32,
} from '@imacheck/core';
import { startServer, createApp } from '../server.js';
import { getRuntimeConfig, isTestMemoryMode } from '../backend/config.js';
import { MemoryStore } from '../backend/store.js';
import {
  OnnxInferenceEngine,
  preprocessImageBufferToTensor,
  extractMultiCropTensors,
  detectSessionInputSize,
} from '../backend/onnxEngine.js';
import { parseGsUri, uploadGcsObject, deleteGcsObject } from '../backend/gcs.js';
import {
  computeNextArchitecturePlan,
  triggerConsolidationJob,
  buildConsolidationStatus,
} from '../backend/consolidation.js';

process.env.IMACHECK_TEST_STORE = 'memory';

const TEST_USERS = {
  'tok-admin': {
    uid: 'uid-admin',
    email: 'androtim2006@gmail.com',
    displayName: 'ImaCheck Admin',
    emailVerified: true,
  },
  'tok-user1': {
    uid: 'uid-user1',
    email: 'alice@example.com',
    displayName: 'Alice Contributor',
    emailVerified: true,
  },
  'tok-user2': {
    uid: 'uid-user2',
    email: 'bob@example.com',
    displayName: 'Bob Trusted',
    emailVerified: true,
  },
};

async function testTokenVerifier(token) {
  const user = TEST_USERS[token];
  if (!user) throw new Error('Invalid test token');
  return user;
}

function makeFeatureVector(seed, bias = 0.0) {
  const vec = new Array(64);
  for (let i = 0; i < 64; i++) {
    vec[i] = Number((Math.sin(seed * 17.3 + i * 0.71) * 0.4 + 0.5 + bias).toFixed(6));
  }
  return vec;
}

/**
 * Builds a minimal valid PNG with a tEXt chunk ("parameters" = Stable Diffusion prompt)
 * so Layer 0 parseProvenance() detects strong AI generator metadata.
 */
function buildSyntheticAiPng() {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
      c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  };
  const makeChunk = (type, data) => {
    const typeBuf = Buffer.from(type, 'ascii');
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const body = Buffer.concat([typeBuf, data]);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(crc32(body), 0);
    return Buffer.concat([lenBuf, body, crcBuf]);
  };

  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(1, 0); // width 1
  ihdr.writeUInt32BE(1, 4); // height 1
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const textPayload = Buffer.from(
    'parameters\0a futuristic city\nSteps: 28, Sampler: Euler a, CFG scale: 7, Model: flux1-dev',
    'latin1'
  );
  const idat = Buffer.from([0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01]);

  return Buffer.concat([
    sig,
    makeChunk('IHDR', ihdr),
    makeChunk('tEXt', textPayload),
    makeChunk('IDAT', idat),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

/**
 * Builds a minimal JPEG containing an APP1 EXIF/GPS segment so we can assert
 * stripSensitiveMetadata() removes GPS/EXIF before hashing.
 */
function buildSyntheticJpegWithExif() {
  const soi = Buffer.from([0xff, 0xd8]);
  const exifContent = Buffer.from('Exif\0\0FAKE_GPS_48.8566_2.3522_Canon_EOS_R5', 'ascii');
  const app1Len = Buffer.alloc(2);
  app1Len.writeUInt16BE(exifContent.length + 2, 0);
  const app1 = Buffer.concat([Buffer.from([0xff, 0xe1]), app1Len, exifContent]);

  // Minimal SOS + dummy scan data + EOI
  const sosBody = Buffer.from([0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x12, 0x34]);
  const sos = Buffer.concat([Buffer.from([0xff, 0xda]), sosBody]);
  const eoi = Buffer.from([0xff, 0xd9]);

  return Buffer.concat([soi, app1, sos, eoi]);
}

async function api(baseUrl, path, { method = 'GET', token, body, headers = {} } = {}) {
  const reqHeaders = { ...headers };
  if (token) reqHeaders.Authorization = `Bearer ${token}`;
  if (body !== undefined) reqHeaders['Content-Type'] = 'application/json';

  const res = await fetch(`${baseUrl}${path}`, {
    method,
    headers: reqHeaders,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const json = await res.json();
  return { status: res.status, json, headers: res.headers };
}

test('Cloud Run safety guard disables IMACHECK_TEST_STORE=memory when K_SERVICE is set', () => {
  const prevKService = process.env.K_SERVICE;
  const prevStore = process.env.IMACHECK_TEST_STORE;
  try {
    process.env.IMACHECK_TEST_STORE = 'memory';
    process.env.K_SERVICE = 'imacheck-prod';
    assert.equal(isTestMemoryMode(), false);
    delete process.env.K_SERVICE;
    assert.equal(isTestMemoryMode(), true);
  } finally {
    if (prevKService === undefined) delete process.env.K_SERVICE;
    else process.env.K_SERVICE = prevKService;
    if (prevStore === undefined) delete process.env.IMACHECK_TEST_STORE;
    else process.env.IMACHECK_TEST_STORE = prevStore;
  }
});

test('ImaCheck full end-to-end backend API, 2-tier approval, retroactive unlearning, and GDPR lifecycle', async (t) => {
  const store = new MemoryStore();
  const config = {
    ...getRuntimeConfig(),
    testMemoryMode: true,
    deepCheckAnonDailyLimit: 3,
    defaultUserDailyLimit: 50,
    defaultContributorDailyLimit: 5,
    defaultCoreTrustedDailyLimit: 10,
  };

  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;

  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // 1. Health check
  {
    const { status, json } = await api(baseUrl, '/api/health');
    assert.equal(status, 200);
    assert.equal(json.ok, true);
    assert.equal(json.service, 'imacheck');
    assert.equal(json.onlineHeadSamples, 0);
    assert.equal(json.verifyAiEnabled, false);
    assert.equal(json.firestoreConnected, true);
    assert.equal(json.onnxLoaded, true);
    assert.equal(json.onnxModelVersion, '2.0.0');
    assert.equal(json.teacherLoaded, false);
    assert.equal(json.teacherModelVersion, null);
    assert.equal(json.teacherInputSize, null);
    assert.equal(json.teacherStatus, 'disabled');
  }

  // 2. Models manifest returns real trained v2.0.0 OpenFake ONNX artifact metadata
  {
    const { status, json } = await api(baseUrl, '/api/models/manifest');
    assert.equal(status, 200);
    assert.equal(json.ok, true);
    assert.equal(json.serverVersion, '0.1.0');
    assert.equal(json.lite.tier, 'lite');
    assert.equal(json.lite.version, '2.0.0');
    assert.match(json.lite.architecture, /mobilenet/i);
    assert.equal(json.lite.downloadUrl, '/models/imacheck-lite-v2.0.0.onnx');
    assert.equal(json.standard.tier, 'standard');
    assert.equal(json.standard.version, '2.0.0');
    assert.ok(Array.isArray(json.history) && json.history.length >= 2);
  }

  // 3. Deep Check: consent required, Layer 0 provenance, SynthID fallback, anonymous rate limit
  {
    const noConsent = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      body: { features: makeFeatureVector(1), consentConfirmed: false },
    });
    assert.equal(noConsent.status, 400);
    assert.equal(noConsent.json.code, 'CONSENT_REQUIRED');

    const aiPng = buildSyntheticAiPng();
    const res1 = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      body: {
        imageBase64: `data:image/png;base64,${aiPng.toString('base64')}`,
        filename: 'flux-sample.png',
        sourceMode: 'upload',
        consentConfirmed: true,
      },
    });
    assert.equal(res1.status, 200);
    assert.equal(res1.json.ok, true);
    assert.equal(res1.json.provenance.format, 'png');
    assert.equal(res1.json.provenance.hasStrongAiMetadata, true);
    assert.equal(res1.json.verdict.band, 'VERIFIED_AI');
    assert.equal(res1.json.synthId.checked, false);
    assert.equal(res1.json.synthId.status, 'unavailable_fallback');
    assert.equal(res1.json.synthId.provider, 'Google SynthID');
    assert.equal(res1.json.synthId.fallbackUrl, 'https://synthid.com/');
    assert.equal(res1.json.quotaRemaining, 2);
    assert.equal(typeof res1.json.latencyMs, 'number');

    // Consume remaining anonymous daily quota (limit = 3)
    const res2 = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      body: { features: makeFeatureVector(2), consentConfirmed: true },
    });
    assert.equal(res2.status, 200);
    assert.equal(res2.json.quotaRemaining, 1);

    const res3 = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      body: { features: makeFeatureVector(3), consentConfirmed: true },
    });
    assert.equal(res3.status, 200);
    assert.equal(res3.json.quotaRemaining, 0);

    const res4 = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      body: { features: makeFeatureVector(4), consentConfirmed: true },
    });
    assert.equal(res4.status, 429);
    assert.equal(res4.json.code, 'DAILY_QUOTA_EXCEEDED');
  }

  // 4. Auth checks + /api/me auto-role provisioning
  {
    const unauth = await api(baseUrl, '/api/me');
    assert.equal(unauth.status, 401);

    const adminMe = await api(baseUrl, '/api/me', { token: 'tok-admin' });
    assert.equal(adminMe.status, 200);
    assert.equal(adminMe.json.profile.role, 'admin');
    assert.equal(adminMe.json.profile.email, 'androtim2006@gmail.com');

    const user1Me = await api(baseUrl, '/api/me', { token: 'tok-user1' });
    assert.equal(user1Me.status, 200);
    assert.equal(user1Me.json.profile.role, 'user');

    // Non-admin blocked from admin routes
    const forbiddenAdmin = await api(baseUrl, '/api/admin/overview', { token: 'tok-user1' });
    assert.equal(forbiddenAdmin.status, 403);

    // Non-contributor blocked from submitting
    const forbiddenSubmit = await api(baseUrl, '/api/submissions', {
      method: 'POST',
      token: 'tok-user1',
      body: {
        label: 'ai',
        mediaType: 'photo',
        sourceMode: 'upload',
        features: makeFeatureVector(10),
        gdprConsent: true,
      },
    });
    assert.equal(forbiddenSubmit.status, 403);
  }

  // 5. 2-Tier Contributor Approval: Tier 1 (contributor -> pending) & Tier 2 (core_trusted -> auto_approved)
  let user1SubId;
  let user2SubId;
  const user1Features = makeFeatureVector(101, 0.2);
  const user2Features = makeFeatureVector(202, -0.15);

  {
    // User 1 applies -> Admin approves as 'contributor'
    const app1 = await api(baseUrl, '/api/contributor/apply', {
      method: 'POST',
      token: 'tok-user1',
      body: { reason: 'I review AI art daily and want to help calibrate ImaCheck.', gdprConsent: true },
    });
    assert.equal(app1.status, 201);
    assert.equal(app1.json.application.status, 'pending');

    const decide1 = await api(baseUrl, `/api/admin/applications/${app1.json.application.id}/decide`, {
      method: 'POST',
      token: 'tok-admin',
      body: { decision: 'approve_contributor' },
    });
    assert.equal(decide1.status, 200);
    assert.equal(decide1.json.userProfile.role, 'contributor');

    // User 1 submits with JPEG containing EXIF GPS -> must strip EXIF before hashing and queue as pending
    const jpegWithExif = buildSyntheticJpegWithExif();
    const expectedStrippedHash = crypto
      .createHash('sha256')
      .update(stripSensitiveMetadata(new Uint8Array(jpegWithExif)))
      .digest('hex');
    const rawHash = crypto.createHash('sha256').update(jpegWithExif).digest('hex');
    assert.notEqual(expectedStrippedHash, rawHash, 'EXIF stripping must alter bytes before hashing');

    const sub1 = await api(baseUrl, '/api/submissions', {
      method: 'POST',
      token: 'tok-user1',
      body: {
        label: 'ai',
        mediaType: 'photo',
        sourceMode: 'upload',
        platformTag: 'web',
        generatorHint: 'flux',
        features: user1Features,
        imageBase64: `data:image/jpeg;base64,${jpegWithExif.toString('base64')}`,
        gdprConsent: true,
      },
    });
    assert.equal(sub1.status, 201);
    assert.equal(sub1.json.submission.status, 'pending');
    assert.equal(sub1.json.submission.appliedToOnlineModel, false);
    assert.equal(sub1.json.submission.exifStripped, true);
    assert.equal(sub1.json.submission.imageHash, expectedStrippedHash);
    user1SubId = sub1.json.submission.id;

    // Online head still has 0 samples while submission is pending
    const healthBefore = await api(baseUrl, '/api/health');
    assert.equal(healthBefore.json.onlineHeadSamples, 0);

    // Admin approves User 1's submission -> online head updates immediately
    const approveSub1 = await api(baseUrl, `/api/admin/submissions/${user1SubId}/decide`, {
      method: 'POST',
      token: 'tok-admin',
      body: { decision: 'approve' },
    });
    assert.equal(approveSub1.status, 200);
    assert.equal(approveSub1.json.submission.status, 'approved');
    assert.equal(approveSub1.json.submission.appliedToOnlineModel, true);
    assert.equal(approveSub1.json.onlineModel.sampleCount, 1);

    // User 2 applies -> Admin approves as 'core_trusted'
    await api(baseUrl, '/api/me', { token: 'tok-user2' });
    const app2 = await api(baseUrl, '/api/contributor/apply', {
      method: 'POST',
      token: 'tok-user2',
      body: { reason: 'Digital forensics researcher submitting verified camera photos.', gdprConsent: true },
    });
    assert.equal(app2.status, 201);

    const decide2 = await api(baseUrl, `/api/admin/applications/${app2.json.application.id}/decide`, {
      method: 'POST',
      token: 'tok-admin',
      body: { decision: 'approve_core_trusted' },
    });
    assert.equal(decide2.status, 200);
    assert.equal(decide2.json.userProfile.role, 'core_trusted');
  }

  // 6. Retroactive Deny + Exact Mathematical Unlearning on core_trusted auto_approved sample
  {
    const weightsBefore = started.onlineModel.getWeightsSnapshot();
    const predBefore = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      token: 'tok-admin',
      body: { features: user2Features, consentConfirmed: true },
    });
    assert.equal(predBefore.status, 200);
    const probBefore = predBefore.json.onlineAdjustment.aiProbability;

    // User 2 (core_trusted) submits a 'real' sample -> immediately auto_approved & applied!
    const sub2 = await api(baseUrl, '/api/submissions', {
      method: 'POST',
      token: 'tok-user2',
      body: {
        label: 'real',
        mediaType: 'photo',
        sourceMode: 'camera',
        features: user2Features,
        gdprConsent: true,
      },
    });
    assert.equal(sub2.status, 201);
    assert.equal(sub2.json.submission.status, 'auto_approved');
    assert.equal(sub2.json.submission.appliedToOnlineModel, true);
    user2SubId = sub2.json.submission.id;

    const healthDuring = await api(baseUrl, '/api/health');
    assert.equal(healthDuring.json.onlineHeadSamples, 2);

    const predDuring = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      token: 'tok-admin',
      body: { features: user2Features, consentConfirmed: true },
    });
    assert.equal(predDuring.status, 200);
    assert.ok(
      predDuring.json.onlineAdjustment.aiProbability < probBefore,
      'Real sample should reduce AI probability for identical feature vector'
    );

    // Admin retroactively DENIES User 2's auto_approved submission -> exact unlearning!
    const denySub2 = await api(baseUrl, `/api/admin/submissions/${user2SubId}/decide`, {
      method: 'POST',
      token: 'tok-admin',
      body: { decision: 'deny' },
    });
    assert.equal(denySub2.status, 200);
    assert.equal(denySub2.json.submission.status, 'denied');
    assert.equal(denySub2.json.submission.appliedToOnlineModel, false);
    assert.equal(denySub2.json.unlearned, true);
    assert.equal(denySub2.json.onlineModel.sampleCount, 1);

    const weightsAfter = started.onlineModel.getWeightsSnapshot();
    for (let i = 0; i < weightsBefore.length; i++) {
      assert.ok(
        Math.abs(weightsAfter[i] - weightsBefore[i]) < 1e-8,
        `Weight[${i}] must match pre-sample value exactly after Sherman-Morrison unlearning`
      );
    }

    const predAfter = await api(baseUrl, '/api/deep-check', {
      method: 'POST',
      token: 'tok-admin',
      body: { features: user2Features, consentConfirmed: true },
    });
    assert.ok(
      Math.abs(predAfter.json.onlineAdjustment.aiProbability - probBefore) < 1e-8,
      'Deep Check AI probability must return exactly to pre-sample baseline after unlearning'
    );

    // Active model version must record the revoked submission ID for LoRA rebuild exclusion
    const versions = await store.listModelVersions();
    assert.ok(
      versions.some((m) => Array.isArray(m.revokedSubmissionIds) && m.revokedSubmissionIds.includes(user2SubId)),
      'Revoked submission ID must be recorded on active model version'
    );
  }

  // 7. Admin moderation (rate limit & ban), OTA model publish, and Overview analytics
  {
    // Lower User 1's daily rate limit to 1 (User 1 already has 1 submission today) -> 429
    const modLimit = await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
      method: 'POST',
      token: 'tok-admin',
      body: { rateLimitPerDay: 1 },
    });
    assert.equal(modLimit.status, 200);

    const rateLimited = await api(baseUrl, '/api/submissions', {
      method: 'POST',
      token: 'tok-user1',
      body: {
        label: 'real',
        mediaType: 'photo',
        sourceMode: 'extension',
        features: makeFeatureVector(303),
        gdprConsent: true,
      },
    });
    assert.equal(rateLimited.status, 429);
    assert.equal(rateLimited.json.code, 'SUBMISSION_RATE_LIMIT');

    // Ban User 1 -> 403
    const modBan = await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
      method: 'POST',
      token: 'tok-admin',
      body: { banned: true },
    });
    assert.equal(modBan.status, 200);
    assert.equal(modBan.json.profile.banned, true);

    const bannedSubmit = await api(baseUrl, '/api/submissions', {
      method: 'POST',
      token: 'tok-user1',
      body: {
        label: 'real',
        mediaType: 'photo',
        sourceMode: 'upload',
        features: makeFeatureVector(304),
        gdprConsent: true,
      },
    });
    assert.equal(bannedSubmit.status, 403);
    assert.equal(bannedSubmit.json.code, 'ACCOUNT_BANNED');

    // Publish new OTA Lite model v0.2.0
    const publish = await api(baseUrl, '/api/admin/models/publish', {
      method: 'POST',
      token: 'tok-admin',
      body: {
        version: '0.2.0',
        tier: 'lite',
        architecture: 'mobilenetv4-conv-small-int8-onnx',
        sizeBytes: 12_100_000,
        sha256: 'a'.repeat(64),
        downloadUrl: 'https://cdn.imacheck.example/models/lite-0.2.0.onnx',
        metrics: { accuracy: 0.931, auroc: 0.977, ece: 0.024, fpr: 0.031 },
        releaseNotes: 'Distilled student update with Flux & SD3.5 improvements.',
      },
    });
    assert.equal(publish.status, 201);
    assert.equal(publish.json.modelVersion.version, '0.2.0');

    const manifestAfter = await api(baseUrl, '/api/models/manifest');
    assert.equal(manifestAfter.json.lite.version, '0.2.0');

    // Admin overview returns contributor analytics & audit logs
    const overview = await api(baseUrl, '/api/admin/overview', { token: 'tok-admin' });
    assert.equal(overview.status, 200);
    assert.ok(overview.json.applications.length >= 2);
    assert.ok(overview.json.submissions.length >= 2);
    assert.ok(overview.json.contributors.length >= 2);
    const bobStats = overview.json.contributors.find((c) => c.uid === 'uid-user2');
    assert.ok(bobStats);
    assert.equal(bobStats.total, 1);
    assert.equal(bobStats.rejectionRate, 1);
    assert.equal(bobStats.sourceModes.camera, 1);
    assert.equal(overview.json.onlineModel.sampleCount, 1);
    assert.ok(overview.json.auditLogs.length >= 4);
  }

  // 8. Scan history isolation + GDPR Export + GDPR Art. 17 Account Delete & Exact Unlearning
  {
    const scan1 = await api(baseUrl, '/api/scan-history', {
      method: 'POST',
      token: 'tok-user1',
      body: {
        verdict: 'LIKELY_AI',
        aiProbability: 0.86,
        mediaType: 'photo',
        provenanceSummary: 'No C2PA found',
        usedDeepCheck: true,
      },
    });
    assert.equal(scan1.status, 201);

    const scan2 = await api(baseUrl, '/api/scan-history', {
      method: 'POST',
      token: 'tok-user2',
      body: {
        verdict: 'LIKELY_REAL',
        aiProbability: 0.14,
        mediaType: 'photo',
        provenanceSummary: 'Camera EXIF hint',
        usedDeepCheck: false,
      },
    });
    assert.equal(scan2.status, 201);

    // User 2 only sees User 2's scan history
    const user2History = await api(baseUrl, '/api/scan-history', { token: 'tok-user2' });
    assert.equal(user2History.status, 200);
    assert.equal(user2History.json.items.length, 1);
    assert.equal(user2History.json.items[0].ownerId, 'uid-user2');

    // User 2 submits another auto_approved sample before requesting GDPR deletion
    const weightsBeforeGdprSample = started.onlineModel.getWeightsSnapshot();
    const sub3 = await api(baseUrl, '/api/submissions', {
      method: 'POST',
      token: 'tok-user2',
      body: {
        label: 'ai',
        mediaType: 'art_3d_game',
        sourceMode: 'overlay',
        features: makeFeatureVector(404, 0.3),
        thumbnailDataUrl: 'data:image/png;base64,iVBORw0KGgo=',
        gdprConsent: true,
      },
    });
    assert.equal(sub3.status, 201);
    assert.equal(sub3.json.submission.appliedToOnlineModel, true);
    assert.equal(started.onlineModel.getStats().sampleCount, 2);

    // GDPR Art. 15 Export
    const exported = await api(baseUrl, '/api/gdpr/export', { token: 'tok-user2' });
    assert.equal(exported.status, 200);
    assert.equal(exported.json.uid, 'uid-user2');
    assert.equal(exported.json.profile.ownerId, 'uid-user2');
    assert.equal(exported.json.submissions.length, 2);
    assert.equal(exported.json.scanHistory.length, 1);
    assert.equal(exported.json.applications.length, 1);

    // GDPR Art. 17 Delete requires confirmDelete: true
    const badDel = await api(baseUrl, '/api/gdpr/account', {
      method: 'DELETE',
      token: 'tok-user2',
      body: { confirmDelete: false },
    });
    assert.equal(badDel.status, 400);

    // Execute GDPR Art. 17 Account Delete + Exact Mathematical Unlearning
    const del = await api(baseUrl, '/api/gdpr/account', {
      method: 'DELETE',
      token: 'tok-user2',
      body: { confirmDelete: true },
    });
    assert.equal(del.status, 200);
    assert.equal(del.json.ok, true);
    assert.equal(del.json.unlearnedCount, 1);
    assert.equal(started.onlineModel.getStats().sampleCount, 1);

    // Weights must match pre-User2-sample state exactly!
    const weightsAfterGdpr = started.onlineModel.getWeightsSnapshot();
    for (let i = 0; i < weightsBeforeGdprSample.length; i++) {
      assert.ok(
        Math.abs(weightsAfterGdpr[i] - weightsBeforeGdprSample[i]) < 1e-8,
        `Weight[${i}] must be restored after GDPR account erasure unlearning`
      );
    }

    // Verify PII & thumbnails cleared, submissions marked revoked_gdpr, profile/apps/history deleted
    assert.equal(await store.getUserProfile('uid-user2'), null);
    assert.equal((await store.listApplicationsByOwner('uid-user2')).length, 0);
    assert.equal((await store.listScanHistoryByOwner('uid-user2')).length, 0);
    const user2SubsAfter = await store.listSubmissionsByOwner('uid-user2');
    assert.equal(user2SubsAfter.length, 2);
    for (const s of user2SubsAfter) {
      assert.equal(s.status, 'revoked_gdpr');
      assert.equal(s.appliedToOnlineModel, false);
      assert.equal(s.thumbnailDataUrl, '');
      assert.deepEqual(s.embedding, []);
    }
  }

  // 9. Startup Hydration: new server instance sharing the same store hydrates approved sample
  {
    const fresh = await createApp({
      store,
      config,
      tokenVerifier: testTokenVerifier,
    });
    assert.equal(fresh.onlineModel.getStats().sampleCount, 1);
    assert.equal(fresh.onlineModel.hasSample(user1SubId), true);
  }
});

test('/models/* serves real binary ONNX with matching SHA-256, integrates manifest.json, and returns 404 JSON (never index.html) for missing models', async (t) => {
  const tmpModelsDir = fs.mkdtempSync(path.join(os.tmpdir(), 'imacheck-models-'));
  const tmpWebDistDir = fs.mkdtempSync(path.join(os.tmpdir(), 'imacheck-webdist-'));
  t.after(() => {
    fs.rmSync(tmpModelsDir, { recursive: true, force: true });
    fs.rmSync(tmpWebDistDir, { recursive: true, force: true });
  });

  // Put a sentinel SPA index.html in webDistDir to prove /models/* NEVER falls through to SPA HTML
  fs.writeFileSync(
    path.join(tmpWebDistDir, 'index.html'),
    '<!doctype html><html><body>SPA_SENTINEL</body></html>',
    'utf8'
  );

  // Write a real binary payload and exact SHA-256 manifest.json into tmpModelsDir
  const binaryModelBytes = crypto.randomBytes(4096);
  const expectedSha256 = crypto.createHash('sha256').update(binaryModelBytes).digest('hex');
  const onnxFilename = 'imacheck-lite-v1.0.0.onnx';
  fs.writeFileSync(path.join(tmpModelsDir, onnxFilename), binaryModelBytes);

  const diskManifest = {
    manifestVersion: 1,
    version: '1.0.0',
    sequenceNumber: 1,
    tier: 'lite',
    downloadUrl: `/models/${onnxFilename}`,
    sizeBytes: binaryModelBytes.byteLength,
    sha256: expectedSha256,
    architecture: 'mobilenet_v3_small-multihead-fp32-onnx',
    opsetVersion: 17,
    metrics: {
      accuracy: 0.925,
      auroc: 0.974,
      ece: 0.024,
      fpr: 0.035,
    },
    createdAt: '2026-12-30T08:00:00.000Z',
    releasedAtMs: Date.parse('2026-12-30T08:00:00.000Z'),
    lite: {
      id: 'imacheck_lite_v1_0_0',
      version: '1.0.0',
      tier: 'lite',
      sequenceNumber: 1,
      architecture: 'mobilenet_v3_small-multihead-fp32-onnx',
      sizeBytes: binaryModelBytes.byteLength,
      sha256: expectedSha256,
      downloadUrl: `/models/${onnxFilename}`,
      metrics: {
        accuracy: 0.925,
        auroc: 0.974,
        ece: 0.024,
        fpr: 0.035,
      },
      isActive: true,
      createdAt: '2026-12-30T08:00:00.000Z',
      releasedAtMs: Date.parse('2026-12-30T08:00:00.000Z'),
    },
  };
  fs.writeFileSync(
    path.join(tmpModelsDir, 'manifest.json'),
    JSON.stringify(diskManifest, null, 2),
    'utf8'
  );

  const store = new MemoryStore();
  const config = {
    ...getRuntimeConfig(),
    testMemoryMode: true,
    modelsDir: tmpModelsDir,
    webDistDir: tmpWebDistDir,
  };

  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // 1. Missing /models/*.onnx MUST return HTTP 404 JSON, never index.html
  const missingRes = await fetch(`${baseUrl}/models/non-existent-model.onnx`);
  assert.equal(missingRes.status, 404);
  assert.match(missingRes.headers.get('content-type') || '', /application\/json/i);
  const missingJson = await missingRes.json();
  assert.equal(missingJson.ok, false);
  assert.equal(missingJson.error, 'Model file not found');

  // 2. Existing .onnx serves exact binary with application/octet-stream, CORP cross-origin, Cache-Control, and matching SHA-256
  const binRes = await fetch(`${baseUrl}/models/${onnxFilename}`);
  assert.equal(binRes.status, 200);
  assert.equal(binRes.headers.get('content-type'), 'application/octet-stream');
  assert.equal(binRes.headers.get('cross-origin-resource-policy'), 'cross-origin');
  assert.equal(binRes.headers.get('cache-control'), 'public, max-age=3600');
  const downloadedBuf = Buffer.from(await binRes.arrayBuffer());
  assert.equal(downloadedBuf.byteLength, binaryModelBytes.byteLength);
  const downloadedSha = crypto.createHash('sha256').update(downloadedBuf).digest('hex');
  assert.equal(downloadedSha, expectedSha256);

  // 3. /api/models/manifest returns the exact real SHA-256, sizeBytes, OpenFake metrics, and downloadUrl
  const manifestRes = await api(baseUrl, '/api/models/manifest');
  assert.equal(manifestRes.status, 200);
  assert.equal(manifestRes.json.lite.version, '1.0.0');
  assert.equal(manifestRes.json.lite.sha256, expectedSha256);
  assert.equal(manifestRes.json.lite.sizeBytes, binaryModelBytes.byteLength);
  assert.equal(manifestRes.json.lite.downloadUrl, `/models/${onnxFilename}`);
  assert.equal(manifestRes.json.lite.metrics.auroc, 0.974);
  assert.equal(manifestRes.json.lite.metrics.accuracy, 0.925);

  // 4. Non-/models, non-/api route still serves SPA index.html cleanly
  const spaRes = await fetch(`${baseUrl}/inspector`);
  assert.equal(spaRes.status, 200);
  const spaHtml = await spaRes.text();
  assert.match(spaHtml, /SPA_SENTINEL/);
});

test('OnnxInferenceEngine decodes real PNG via sharp + rgbaToNchwFloat32 + ort.Tensor and feeds 64-dim neural embedding into AnalyticOnlineHead', async (t) => {
  // Generate a real 64x64 PNG image in RAM with sharp
  const pngBuffer = await sharp({
    create: {
      width: 64,
      height: 64,
      channels: 4,
      background: { r: 120, g: 180, b: 90, alpha: 1 },
    },
  })
    .png()
    .toBuffer();

  // Verify sharp -> rgbaToNchwFloat32 -> onnxruntime-node Tensor directly
  const rgba = await sharp(pngBuffer)
    .ensureAlpha()
    .resize(ONNX_INPUT_SIZE, ONNX_INPUT_SIZE, { fit: 'cover' })
    .raw()
    .toBuffer();
  const nchw = rgbaToNchwFloat32(rgba, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE);
  const tensor = new ort.Tensor('float32', nchw, [1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE]);
  assert.deepEqual(tensor.dims, [1, 3, 224, 224]);
  assert.equal(tensor.data.length, 3 * 224 * 224);

  // Wire a deterministic ORT-compatible session into OnnxInferenceEngine to verify the full pipeline
  const engine = new OnnxInferenceEngine({ modelsDir: os.tmpdir() });
  const neuralEmb = new Float32Array(64);
  for (let i = 0; i < 64; i++) neuralEmb[i] = i % 2 === 0 ? 0.25 : -0.15;

  let capturedInputDims = null;
  engine.loaded = true;
  engine.modelVersion = '1.0.0-test';
  engine.architecture = 'mobilenet_v3_small-multihead-fp32-onnx';
  engine.session = {
    inputNames: ['input'],
    outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
    async run(feeds) {
      capturedInputDims = feeds.input.dims;
      return {
        ai_logit: { data: new Float32Array([2.2]) }, // sigmoid(2.2) ~= 0.90
        media_type_logits: { data: new Float32Array([0.1, 0.2, 0.0, 3.1, -0.5]) }, // art_3d_game
        embedding: { data: neuralEmb },
      };
    },
  };

  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    onnxEngine: engine,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // Health reports onnxLoaded: true and onnxModelVersion
  const health = await api(baseUrl, '/api/health');
  assert.equal(health.status, 200);
  assert.equal(health.json.onnxLoaded, true);
  assert.equal(health.json.onnxModelVersion, '1.0.0-test');

  // Deep check runs real sharp + rgbaToNchwFloat32 + ONNX session + AnalyticOnlineHead
  const deepRes = await api(baseUrl, '/api/deep-check', {
    method: 'POST',
    body: {
      imageBase64: `data:image/png;base64,${pngBuffer.toString('base64')}`,
      filename: 'neural-test.png',
      consentConfirmed: true,
    },
  });
  assert.equal(deepRes.status, 200);
  assert.deepEqual(capturedInputDims, [1, 3, 224, 224]);
  assert.equal(deepRes.json.ml.provider, 'onnxruntime-node');
  assert.equal(deepRes.json.ml.modelVersion, '1.0.0-test');
  assert.equal(deepRes.json.ml.mediaType, 'art_3d_game');
  assert.ok(deepRes.json.ml.baseAiProbability > 0.85);
  assert.equal(deepRes.json.verdict.band, 'LIKELY_AI');

  // Verify real exported v2.0.0 ONNX in public/models/ loads cleanly via manifest.json & runs ORT inference!
  const realOnnxPath = path.join(getRuntimeConfig().modelsDir, 'imacheck-lite-v2.0.0.onnx');
  assert.equal(fs.existsSync(realOnnxPath), true, 'public/models/imacheck-lite-v2.0.0.onnx must exist');
  const realEngine = new OnnxInferenceEngine({
    modelsDir: getRuntimeConfig().modelsDir,
  });
  const status = await realEngine.init();
  assert.equal(status.onnxLoaded, true);
  assert.equal(status.onnxModelVersion, '2.0.0');
  assert.equal(status.modelPath, realOnnxPath);
  const pred = await realEngine.inferFromImageBuffer(new Uint8Array(pngBuffer));
  assert.ok(pred !== null);
  assert.equal(pred.provider, 'onnxruntime-node');
  assert.equal(pred.modelVersion, '2.0.0');
  assert.equal(pred.embedding.length, 64);
  assert.ok(pred.aiProbability >= 0 && pred.aiProbability <= 1);
});

test('POST /api/deep-check-video validates consent/frames, scores all-real videos, and flags suspiciousSegments on spliced partial-AI videos', async (t) => {
  const store = new MemoryStore();
  const config = {
    ...getRuntimeConfig(),
    testMemoryMode: true,
    deepCheckAnonDailyLimit: 20,
  };

  // Use a deterministic ONNX engine keyed on frame image average brightness:
  // Dark frames (r=20) -> real (logit -2.6, prob ~0.07), Bright frames (r=230) -> AI (logit +2.8, prob ~0.94)
  const videoOnnxEngine = new OnnxInferenceEngine({ modelsDir: os.tmpdir() });
  videoOnnxEngine.loaded = true;
  videoOnnxEngine.modelVersion = '1.0.0-video-test';
  videoOnnxEngine.session = {
    inputNames: ['input'],
    outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
    async run(feeds) {
      const r0 = feeds.input.data[0]; // normalized red channel: bright > 0, dark < 0
      const isAi = r0 > 0;
      const emb = new Float32Array(64).fill(isAi ? 0.125 : -0.125);
      return {
        ai_logit: { data: new Float32Array([isAi ? 2.8 : -2.6]) },
        media_type_logits: { data: new Float32Array([3.0, 0.1, 0.0, 0.0, 0.0]) }, // photo
        embedding: { data: emb },
      };
    },
  };

  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    onnxEngine: videoOnnxEngine,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  const realFramePng = await sharp({
    create: { width: 32, height: 32, channels: 4, background: { r: 20, g: 25, b: 30, alpha: 1 } },
  })
    .png()
    .toBuffer();
  const aiFramePng = await sharp({
    create: { width: 32, height: 32, channels: 4, background: { r: 235, g: 230, b: 240, alpha: 1 } },
  })
    .png()
    .toBuffer();

  const realB64 = `data:image/png;base64,${realFramePng.toString('base64')}`;
  const aiB64 = `data:image/png;base64,${aiFramePng.toString('base64')}`;

  // 1. Consent is strictly required
  const noConsent = await api(baseUrl, '/api/deep-check-video', {
    method: 'POST',
    body: {
      consentConfirmed: false,
      frames: [{ frameIndex: 0, timestampSec: 0, imageBase64: realB64 }],
    },
  });
  assert.equal(noConsent.status, 400);
  assert.equal(noConsent.json.code, 'CONSENT_REQUIRED');

  // 2. Empty or >12 frames rejected
  const emptyFrames = await api(baseUrl, '/api/deep-check-video', {
    method: 'POST',
    body: { consentConfirmed: true, frames: [] },
  });
  assert.equal(emptyFrames.status, 400);
  assert.equal(emptyFrames.json.code, 'INVALID_FRAMES');

  const tooManyFrames = await api(baseUrl, '/api/deep-check-video', {
    method: 'POST',
    body: {
      consentConfirmed: true,
      frames: Array.from({ length: 13 }, (_, idx) => ({
        frameIndex: idx,
        timestampSec: idx,
        features: makeFeatureVector(idx),
      })),
    },
  });
  assert.equal(tooManyFrames.status, 400);
  assert.equal(tooManyFrames.json.code, 'INVALID_FRAMES');

  // 3. All-real video (4 real frames) -> LIKELY_REAL with 0 suspiciousSegments
  const allReal = await api(baseUrl, '/api/deep-check-video', {
    method: 'POST',
    body: {
      consentConfirmed: true,
      filename: 'vacation-clip.mp4',
      frames: [
        { frameIndex: 0, timestampSec: 0.0, imageBase64: realB64 },
        { frameIndex: 1, timestampSec: 2.0, imageBase64: realB64 },
        { frameIndex: 2, timestampSec: 4.0, imageBase64: realB64 },
        { frameIndex: 3, timestampSec: 6.0, imageBase64: realB64 },
      ],
    },
  });
  assert.equal(allReal.status, 200);
  assert.equal(allReal.json.ok, true);
  assert.equal(allReal.json.video.verdict, 'LIKELY_REAL');
  assert.equal(allReal.json.video.frameCount, 4);
  assert.equal(allReal.json.video.suspiciousSegments.length, 0);
  assert.equal(allReal.json.synthId.status, 'unavailable_fallback');
  assert.equal(typeof allReal.json.quotaRemaining, 'number');
  assert.equal(typeof allReal.json.latencyMs, 'number');

  // 4. Spliced partial-AI video (real at 0s, 2s -> AI splice at 4s, 6s -> real at 8s, 10s)
  const spliced = await api(baseUrl, '/api/deep-check-video', {
    method: 'POST',
    body: {
      consentConfirmed: true,
      filename: 'spliced-news-clip.mp4',
      frames: [
        { frameIndex: 0, timestampSec: 0.0, imageBase64: realB64 },
        { frameIndex: 1, timestampSec: 2.0, imageBase64: realB64 },
        { frameIndex: 2, timestampSec: 4.0, imageBase64: aiB64 },
        { frameIndex: 3, timestampSec: 6.0, imageBase64: aiB64 },
        { frameIndex: 4, timestampSec: 8.0, imageBase64: realB64 },
        { frameIndex: 5, timestampSec: 10.0, imageBase64: realB64 },
      ],
    },
  });
  assert.equal(spliced.status, 200);
  assert.equal(spliced.json.ok, true);
  assert.equal(spliced.json.video.frameCount, 6);
  assert.equal(spliced.json.video.suspiciousSegments.length, 1);
  assert.equal(spliced.json.video.suspiciousSegments[0].startSec, 4.0);
  assert.equal(spliced.json.video.suspiciousSegments[0].endSec, 6.0);
  assert.ok(spliced.json.video.suspiciousSegments[0].peakAiProbability >= 0.85);
  assert.ok(
    spliced.json.video.caveats.some((c) => /Suspicious AI-like segment/i.test(c)),
    'Must include spliced suspicious segment caveat'
  );
  assert.ok(
    spliced.json.video.caveats.some((c) => /Probabilistic forensic estimate/i.test(c)),
    'Must include EU AI Act probabilistic disclosure caveat'
  );
});

test('v2.0.0 Cloud Teacher supports dynamic 224/256 preprocessing, IMACHECK_TEACHER_LOCAL_PATH fallback, and prefers Cloud Teacher over local-lite when ready', async (t) => {
  const pngBuffer = await sharp({
    create: {
      width: 96,
      height: 64,
      channels: 4,
      background: { r: 180, g: 110, b: 210, alpha: 1 },
    },
  })
    .png()
    .toBuffer();

  // 1. Dynamic inputSize preprocessing helper works cleanly for both 224 and 256
  const tensor224 = await preprocessImageBufferToTensor(pngBuffer, 224);
  assert.deepEqual(tensor224.dims, [1, 3, 224, 224]);
  assert.equal(tensor224.data.length, 3 * 224 * 224);

  const tensor256 = await preprocessImageBufferToTensor(pngBuffer, 256);
  assert.deepEqual(tensor256.dims, [1, 3, 256, 256]);
  assert.equal(tensor256.data.length, 3 * 256 * 256);

  // 2. Dynamic input metadata detection extracts 256 from session.inputMetadata
  assert.equal(
    detectSessionInputSize(
      { inputNames: ['input'], inputMetadata: { input: { shape: [1, 3, 256, 256] } } },
      224
    ),
    256
  );
  assert.equal(
    detectSessionInputSize(
      { inputNames: ['input'], inputMetadata: [{ dimensions: ['batch', 3, 256, 256] }] },
      224
    ),
    256
  );
  assert.equal(detectSessionInputSize({ inputNames: ['input'] }, 256), 256);

  // 3. IMACHECK_TEACHER_LOCAL_PATH pointing to missing file cleanly enters error state & falls back to local-lite
  const fallbackEngine = new OnnxInferenceEngine({
    modelsDir: os.tmpdir(),
    teacherLocalPath: path.join(os.tmpdir(), 'definitely-missing-teacher-v2.onnx'),
    teacherInputSize: 256,
    teacherVersion: '2.0.0',
  });
  await fallbackEngine.init();
  const errStatus = fallbackEngine.getStatus();
  assert.equal(errStatus.teacherLoaded, false);
  assert.equal(errStatus.teacherStatus, 'error');
  assert.equal(errStatus.teacherModelVersion, null);
  assert.equal(errStatus.teacherInputSize, null);

  // Attach local-lite session and confirm fallback returns local-lite with 224x224
  let liteCapturedDims = null;
  fallbackEngine.loaded = true;
  fallbackEngine.modelVersion = '1.0.0';
  fallbackEngine.architecture = 'mobilenet_v3_small-multihead-fp32-onnx';
  fallbackEngine.localInputSize = 224;
  fallbackEngine.session = {
    inputNames: ['input'],
    outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
    async run(feeds) {
      liteCapturedDims = feeds.input.dims;
      return {
        ai_logit: { data: new Float32Array([-1.8]) },
        media_type_logits: { data: new Float32Array([2.5, 0.1, 0.0, 0.0, 0.0]) },
        embedding: { data: new Float32Array(64).fill(0.1) },
      };
    },
  };

  const fallbackPred = await fallbackEngine.inferFromImageBuffer(new Uint8Array(pngBuffer));
  assert.ok(fallbackPred);
  assert.deepEqual(liteCapturedDims, [1, 3, 224, 224]);
  assert.equal(fallbackPred.modelTier, 'local-lite');
  assert.equal(fallbackPred.teacherModelVersion, null);

  // 4. Once Cloud Teacher session is ready, /api/health reports teacherStatus='ready' and
  //    both /api/deep-check & /api/deep-check-video prefer Cloud Teacher at 256x256!
  let teacherCapturedDims = null;
  fallbackEngine.teacherLoaded = true;
  fallbackEngine.teacherStatus = 'ready';
  fallbackEngine.teacherModelVersion = '2.0.0';
  fallbackEngine.teacherInputSize = 256;
  fallbackEngine.teacherArchitecture = 'convnext_small-multihead-int8-onnx';
  fallbackEngine.teacherSession = {
    inputNames: ['input'],
    outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
    async run(feeds) {
      teacherCapturedDims = feeds.input.dims;
      return {
        ai_logit: { data: new Float32Array([2.6]) },
        media_type_logits: { data: new Float32Array([3.2, 0.0, 0.0, 0.1, 0.0]) },
        embedding: { data: new Float32Array(64).fill(0.2) },
      };
    },
  };

  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    onnxEngine: fallbackEngine,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  const health = await api(baseUrl, '/api/health');
  assert.equal(health.status, 200);
  assert.equal(health.json.onnxLoaded, true);
  assert.equal(health.json.onnxModelVersion, '1.0.0');
  assert.equal(health.json.teacherLoaded, true);
  assert.equal(health.json.teacherModelVersion, '2.0.0');
  assert.equal(health.json.teacherInputSize, 256);
  assert.equal(health.json.teacherStatus, 'ready');

  const deepRes = await api(baseUrl, '/api/deep-check', {
    method: 'POST',
    body: {
      imageBase64: `data:image/png;base64,${pngBuffer.toString('base64')}`,
      filename: 'teacher-test.png',
      consentConfirmed: true,
    },
  });
  assert.equal(deepRes.status, 200);
  assert.deepEqual(teacherCapturedDims, [1, 3, 256, 256]);
  assert.equal(deepRes.json.ml.modelTier, 'cloud-teacher');
  assert.equal(deepRes.json.ml.teacherModelVersion, '2.0.0');
  assert.equal(deepRes.json.ml.architecture, 'convnext_small-multihead-int8-onnx');
  assert.equal(deepRes.json.ml.inputSize, 256);
});

test('/models/* rejects path traversal (400/404) and streams missing large models from IMACHECK_MODELS_GCS_PREFIX via ADC', async (t) => {
  assert.deepEqual(parseGsUri('gs://imacheck-models-demo/v2.0.0/model.onnx'), {
    bucket: 'imacheck-models-demo',
    objectPath: 'v2.0.0/model.onnx',
  });
  assert.equal(parseGsUri('gs://imacheck-models-demo/v2.0.0/../secret'), null);

  const tmpModelsDir = fs.mkdtempSync(path.join(os.tmpdir(), 'imacheck-gcs-models-'));
  t.after(() => fs.rmSync(tmpModelsDir, { recursive: true, force: true }));

  const fakeStandardBytes = crypto.randomBytes(2048);
  const fakeManifestJson = JSON.stringify({ version: '2.0.0', tier: 'standard' });
  const requestedUrls = [];

  const mockGcsFetch = async (url, init) => {
    requestedUrls.push({ url, auth: init?.headers?.Authorization });
    if (url.includes('imacheck-standard-v2.0.0.onnx')) {
      return new Response(fakeStandardBytes, {
        status: 200,
        headers: { 'content-length': String(fakeStandardBytes.byteLength) },
      });
    }
    if (url.includes('manifest.json')) {
      return new Response(fakeManifestJson, { status: 200 });
    }
    return new Response('Not Found', { status: 404 });
  };

  const store = new MemoryStore();
  const config = {
    ...getRuntimeConfig(),
    testMemoryMode: true,
    modelsDir: tmpModelsDir,
    modelsGcsPrefix: 'gs://imacheck-models-gen-lang-client-0686305779/v2.0.0',
  };

  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    gcsFetchFn: mockGcsFetch,
    gcsGetAccessToken: async () => 'mock-adc-token',
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  const rawGetStatus = (rawPath) =>
    new Promise((resolve, reject) => {
      const req = http.request(
        { hostname: '127.0.0.1', port: started.port, path: rawPath, method: 'GET' },
        (res) => {
          res.resume();
          resolve(res.statusCode);
        }
      );
      req.on('error', reject);
      req.end();
    });

  // 1. Path traversal attempts MUST be rejected with 400 or 404 (never served or proxied!)
  const encodedTraversalStatus = await rawGetStatus('/models/%2e%2e/package.json');
  assert.ok(encodedTraversalStatus === 400 || encodedTraversalStatus === 404);
  assert.equal(requestedUrls.length, 0);

  const rawDotDotStatus = await rawGetStatus('/models/../package.json');
  assert.ok(rawDotDotStatus === 400 || rawDotDotStatus === 404);
  assert.equal(requestedUrls.length, 0);

  const slashTraversal = await fetch(`${baseUrl}/models/..%2fserver.js`);
  assert.ok(slashTraversal.status === 400 || slashTraversal.status === 404);
  assert.equal(requestedUrls.length, 0);

  const nestedPath = await fetch(`${baseUrl}/models/sub/evil.onnx`);
  assert.ok(nestedPath.status === 400 || nestedPath.status === 404);
  assert.equal(requestedUrls.length, 0);

  const badExt = await fetch(`${baseUrl}/models/secrets.env`);
  assert.ok(badExt.status === 400 || badExt.status === 404);
  assert.equal(requestedUrls.length, 0);

  // 2. Valid .onnx not on local disk streams from GCS with immutable caching & octet-stream
  const gcsOnnxRes = await fetch(`${baseUrl}/models/imacheck-standard-v2.0.0.onnx`);
  assert.equal(gcsOnnxRes.status, 200);
  assert.equal(gcsOnnxRes.headers.get('content-type'), 'application/octet-stream');
  assert.equal(gcsOnnxRes.headers.get('cache-control'), 'public, max-age=31536000, immutable');
  const streamedBuf = Buffer.from(await gcsOnnxRes.arrayBuffer());
  assert.deepEqual(streamedBuf, fakeStandardBytes);
  assert.equal(requestedUrls[0].auth, 'Bearer mock-adc-token');

  // 3. manifest.json streamed from GCS uses Cache-Control: no-cache
  const gcsManifestRes = await fetch(`${baseUrl}/models/manifest.json`);
  assert.equal(gcsManifestRes.status, 200);
  assert.equal(gcsManifestRes.headers.get('cache-control'), 'no-cache');
  assert.deepEqual(await gcsManifestRes.json(), { version: '2.0.0', tier: 'standard' });

  // 4. Missing file in GCS returns 404 JSON
  const missingGcsRes = await fetch(`${baseUrl}/models/does-not-exist.onnx`);
  assert.equal(missingGcsRes.status, 404);
  const missingJson = await missingGcsRes.json();
  assert.equal(missingJson.ok, false);
  assert.equal(missingJson.error, 'Model file not found');
});

test('Native-Resolution Multi-Crop Tiling preserves 9:16 (720x1280) and 16:9 (1280x720) native pixels, fuses logits/embeddings, and handles video & tiny-image modes', async (t) => {
  // Helper: creates a textured RGB buffer with blank outer border and high-frequency checkerboard interior
  async function makeTexturedPng(width, height) {
    const raw = Buffer.alloc(width * height * 3);
    const padX = Math.floor(width * 0.12);
    const padY = Math.floor(height * 0.12);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 3;
        const inInterior = x >= padX && x < width - padX && y >= padY && y < height - padY;
        if (!inInterior) {
          // Blank sky/border region
          raw[idx] = 220;
          raw[idx + 1] = 232;
          raw[idx + 2] = 245;
        } else {
          // High-detail checkerboard + gradient texture
          const checker = (((x >> 3) + (y >> 3)) & 1) === 0 ? 40 : 215;
          raw[idx] = (checker + (x % 37)) & 0xff;
          raw[idx + 1] = (255 - checker + (y % 29)) & 0xff;
          raw[idx + 2] = ((x * 3 + y * 5) % 256) & 0xff;
        }
      }
    }
    return await sharp(raw, { raw: { width, height, channels: 3 } }).png().toBuffer();
  }

  const verticalPng = await makeTexturedPng(720, 1280); // 9:16 portrait
  const horizontalPng = await makeTexturedPng(1280, 720); // 16:9 landscape
  const tinyPng = await sharp({
    create: { width: 160, height: 160, channels: 4, background: { r: 90, g: 120, b: 150, alpha: 1 } },
  })
    .png()
    .toBuffer();

  // 1. Direct extractMultiCropTensors check on 9:16 vertical (720x1280) and 16:9 horizontal (1280x720)
  const vCrops = await extractMultiCropTensors(verticalPng, 256, { maxNativeCrops: 4 });
  assert.deepEqual(vCrops.originalDimensions, { width: 720, height: 1280 });
  assert.deepEqual(vCrops.globalTensor.dims, [1, 3, 256, 256]);
  assert.ok(vCrops.nativeTensors.length >= 2 && vCrops.nativeTensors.length <= 4);
  for (const nt of vCrops.nativeTensors) {
    assert.deepEqual(nt.dims, [1, 3, 256, 256]);
  }
  for (const box of vCrops.nativeBoxes) {
    assert.ok(box.left >= 0 && box.left + 256 <= 720);
    assert.ok(box.top >= 0 && box.top + 256 <= 1280);
  }

  const hCrops = await extractMultiCropTensors(horizontalPng, 256, { maxNativeCrops: 4 });
  assert.deepEqual(hCrops.originalDimensions, { width: 1280, height: 720 });
  assert.deepEqual(hCrops.globalTensor.dims, [1, 3, 256, 256]);
  assert.ok(hCrops.nativeTensors.length >= 2 && hCrops.nativeTensors.length <= 4);
  for (const box of hCrops.nativeBoxes) {
    assert.ok(box.left >= 0 && box.left + 256 <= 1280);
    assert.ok(box.top >= 0 && box.top + 256 <= 720);
  }

  // 2. Wire deterministic multi-crop ONNX session (View 0 returns logit 0.5, native patches return logit 2.5)
  let callIndex = 0;
  const multiCropEngine = new OnnxInferenceEngine({ modelsDir: os.tmpdir() });
  multiCropEngine.teacherLoaded = true;
  multiCropEngine.teacherStatus = 'ready';
  multiCropEngine.teacherModelVersion = '2.0.0';
  multiCropEngine.teacherInputSize = 256;
  multiCropEngine.teacherArchitecture = 'convnext_small-multihead-int8-onnx';
  multiCropEngine.teacherSession = {
    inputNames: ['input'],
    outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
    async run(feeds) {
      assert.deepEqual(feeds.input.dims, [1, 3, 256, 256]);
      const idx = callIndex++;
      const isGlobal = idx === 0;
      const emb = new Float32Array(64);
      for (let i = 0; i < 64; i++) {
        emb[i] = isGlobal ? Math.cos(i * 0.2) : Math.sin(i * 0.2 + idx * 0.1);
      }
      return {
        ai_logit: { data: new Float32Array([isGlobal ? 0.5 : 2.5]) },
        media_type_logits: {
          data: new Float32Array(
            isGlobal ? [3.0, 0.2, 0.1, 0.0, -0.5] : [1.0, 0.5, 0.1, 0.8, -0.2]
          ),
        },
        embedding: { data: emb },
      };
    },
  };

  // Verify 9:16 vertical via engine (single-image maxNativeCrops=4)
  callIndex = 0;
  const vPred = await multiCropEngine.inferFromImageBuffer(new Uint8Array(verticalPng));
  assert.ok(vPred);
  assert.deepEqual(vPred.originalDimensions, { width: 720, height: 1280 });
  assert.equal(vPred.multiCropApplied, true);
  assert.ok(vPred.nativeResolutionCrops >= 2 && vPred.nativeResolutionCrops <= 4);
  assert.equal(vPred.cropCount, 1 + vPred.nativeResolutionCrops);
  // Exact logit fusion check: 0.45 * 0.5 + 0.55 * 2.5 = 1.60 -> sigmoid(1.60)
  const expectedFusedProb = 1 / (1 + Math.exp(-(0.45 * 0.5 + 0.55 * 2.5)));
  assert.ok(Math.abs(vPred.aiProbability - expectedFusedProb) < 1e-6);
  assert.equal(vPred.embedding.length, 64);
  const vNorm = Math.sqrt(vPred.embedding.reduce((s, x) => s + x * x, 0));
  assert.ok(Math.abs(vNorm - 1.0) < 1e-5, `Expected unit-norm fused embedding, got ${vNorm}`);

  // Verify 16:9 horizontal via POST /api/deep-check
  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    onnxEngine: multiCropEngine,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  callIndex = 0;
  const hRes = await api(baseUrl, '/api/deep-check', {
    method: 'POST',
    body: {
      imageBase64: `data:image/png;base64,${horizontalPng.toString('base64')}`,
      filename: 'landscape-16x9.png',
      consentConfirmed: true,
    },
  });
  assert.equal(hRes.status, 200);
  assert.deepEqual(hRes.json.ml.originalDimensions, { width: 1280, height: 720 });
  assert.equal(hRes.json.ml.multiCropApplied, true);
  assert.ok(hRes.json.ml.cropCount > 1);
  assert.ok(hRes.json.ml.nativeResolutionCrops >= 1);
  assert.ok(Number.isFinite(hRes.json.ml.aiProbability));
  assert.ok(Math.abs(hRes.json.ml.baseAiProbability - expectedFusedProb) < 1e-6);

  // Verify video mode uses maxNativeCrops=1 (1 global + 1 center native patch => cropCount=2)
  callIndex = 0;
  const vVideoPred = await multiCropEngine.inferFromImageBuffer(new Uint8Array(horizontalPng), {
    maxNativeCrops: 1,
  });
  assert.equal(vVideoPred.cropCount, 2);
  assert.equal(vVideoPred.nativeResolutionCrops, 1);
  assert.equal(vVideoPred.multiCropApplied, true);

  // Verify tiny image (160x160 <= 256) gracefully falls back to 1 aspect-preserved view
  callIndex = 0;
  const tinyPred = await multiCropEngine.inferFromImageBuffer(new Uint8Array(tinyPng));
  assert.deepEqual(tinyPred.originalDimensions, { width: 160, height: 160 });
  assert.equal(tinyPred.cropCount, 1);
  assert.equal(tinyPred.nativeResolutionCrops, 0);
  assert.equal(tinyPred.multiCropApplied, false);
});

test('GET /api/releases/latest normalizes stable/beta GitHub assets, caches for 5 minutes, and falls back gracefully on upstream errors', async (t) => {
  const mockGitHubReleases = [
    {
      tag_name: 'v9.9.9-draft',
      draft: true,
      prerelease: false,
      html_url: 'https://github.com/Androtim/ImaCheck/releases/tag/v9.9.9-draft',
      published_at: '2026-12-31T08:00:00Z',
      assets: [],
    },
    {
      tag_name: 'v2.1.0-beta.1',
      draft: false,
      prerelease: true,
      html_url: 'https://github.com/Androtim/ImaCheck/releases/tag/v2.1.0-beta.1',
      published_at: '2026-12-31T07:30:00Z',
      assets: [
        {
          name: 'imacheck-android-v2.1.0-beta.1.apk',
          browser_download_url: 'https://github.com/Androtim/ImaCheck/releases/download/v2.1.0-beta.1/imacheck-android-v2.1.0-beta.1.apk',
          size: 18500000,
        },
        {
          name: 'imacheck-extension-v2.1.0-beta.1-chrome.zip',
          browser_download_url: 'https://github.com/Androtim/ImaCheck/releases/download/v2.1.0-beta.1/imacheck-extension-v2.1.0-beta.1-chrome.zip',
          size: 420000,
        },
        {
          name: 'imacheck-extension-v2.1.0-beta.1-firefox.zip',
          browser_download_url: 'https://github.com/Androtim/ImaCheck/releases/download/v2.1.0-beta.1/imacheck-extension-v2.1.0-beta.1-firefox.zip',
          size: 415000,
        },
      ],
    },
    {
      tag_name: 'v2.0.0',
      draft: false,
      prerelease: false,
      html_url: 'https://github.com/Androtim/ImaCheck/releases/tag/v2.0.0',
      published_at: '2026-12-30T12:00:00Z',
      assets: [
        {
          name: 'imacheck-android-v2.0.0.apk',
          browser_download_url: 'https://github.com/Androtim/ImaCheck/releases/download/v2.0.0/imacheck-android-v2.0.0.apk',
          size: 18000000,
        },
        {
          name: 'imacheck-extension-v2.0.0-chrome.zip',
          browser_download_url: 'https://github.com/Androtim/ImaCheck/releases/download/v2.0.0/imacheck-extension-v2.0.0-chrome.zip',
          size: 400000,
        },
        {
          name: 'imacheck-extension-v2.0.0-firefox.zip',
          browser_download_url: 'https://github.com/Androtim/ImaCheck/releases/download/v2.0.0/imacheck-extension-v2.0.0-firefox.zip',
          size: 398000,
        },
      ],
    },
  ];

  let fetchCalls = 0;
  let capturedHeaders = null;
  const mockFetch = async (url, init) => {
    fetchCalls++;
    capturedHeaders = init?.headers || null;
    assert.equal(url, 'https://api.github.com/repos/Androtim/ImaCheck/releases?per_page=15');
    return new Response(JSON.stringify(mockGitHubReleases), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    releasesFetchFn: mockFetch,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // 1. First request fetches from GitHub and normalizes both stable and beta channels
  const res1 = await api(baseUrl, '/api/releases/latest');
  assert.equal(res1.status, 200);
  assert.equal(fetchCalls, 1);
  assert.equal(capturedHeaders?.Accept, 'application/vnd.github+json');
  assert.equal(capturedHeaders?.['User-Agent'], 'ImaCheck-Server');
  assert.equal(res1.json.repoUrl, 'https://github.com/Androtim/ImaCheck');
  assert.equal(res1.json.releasesUrl, 'https://github.com/Androtim/ImaCheck/releases');
  assert.equal(res1.json.stable.tag, 'v2.0.0');
  assert.equal(res1.json.stable.version, '2.0.0');
  assert.equal(res1.json.stable.prerelease, false);
  assert.equal(res1.json.stable.assets.androidApk.name, 'imacheck-android-v2.0.0.apk');
  assert.equal(res1.json.stable.assets.chromeZip.name, 'imacheck-extension-v2.0.0-chrome.zip');
  assert.equal(res1.json.stable.assets.firefoxZip.name, 'imacheck-extension-v2.0.0-firefox.zip');
  assert.equal(res1.json.beta.tag, 'v2.1.0-beta.1');
  assert.equal(res1.json.beta.prerelease, true);
  assert.equal(res1.json.beta.assets.androidApk.size, 18500000);
  assert.deepEqual(res1.json.recommended, res1.json.stable);

  // 2. Second request serves from 5-minute in-memory cache without re-querying GitHub
  const res2 = await api(baseUrl, '/api/releases/latest');
  assert.equal(res2.status, 200);
  assert.equal(fetchCalls, 1);
  assert.deepEqual(res2.json, res1.json);

  // 3. Upstream failure / timeout returns HTTP 200 graceful fallback payload
  const failingStarted = await startServer({
    port: 0,
    host: '127.0.0.1',
    store: new MemoryStore(),
    config,
    releasesFetchFn: async () => {
      throw new Error('Simulated GitHub timeout');
    },
    tokenVerifier: testTokenVerifier,
  });
  const failingBaseUrl = `http://127.0.0.1:${failingStarted.port}`;
  t.after(() => new Promise((resolve) => failingStarted.server.close(resolve)));

  const fallbackRes = await api(failingBaseUrl, '/api/releases/latest');
  assert.equal(fallbackRes.status, 200);
  assert.equal(fallbackRes.json.repoUrl, 'https://github.com/Androtim/ImaCheck');
  assert.equal(fallbackRes.json.releasesUrl, 'https://github.com/Androtim/ImaCheck/releases');
  assert.equal(fallbackRes.json.stable, null);
  assert.equal(fallbackRes.json.beta, null);
  assert.equal(fallbackRes.json.recommended, null);
});

test('Personal Device Tokens authenticate /api/me/profile, /api/contributions, and /api/admin/overview, enforce bans, and immediately return 401 after revocation or invalid imk_ token', async (t) => {
  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // 1. Admin creates a Personal Device Token using Firebase session
  const createdAdminToken = await api(baseUrl, '/api/me/device-token', {
    method: 'POST',
    token: 'tok-admin',
    body: { label: 'Galaxy S25 Admin' },
  });
  assert.equal(createdAdminToken.status, 201);
  assert.equal(createdAdminToken.json.ok, true);
  assert.match(createdAdminToken.json.token, /^imk_[A-Za-z0-9_-]{40,}$/);
  assert.match(createdAdminToken.json.id, /^[a-f0-9]{12}$/);
  assert.equal(createdAdminToken.json.label, 'Galaxy S25 Admin');

  const adminDeviceToken = createdAdminToken.json.token;
  const adminTokenId = createdAdminToken.json.id;
  const expectedHash = crypto.createHash('sha256').update(adminDeviceToken).digest('hex');
  assert.equal(adminTokenId, expectedHash.slice(0, 12));

  // Verify raw token is NEVER stored anywhere in device_tokens
  const storedRecord = await store.getDeviceToken(expectedHash);
  assert.ok(storedRecord);
  assert.equal(storedRecord.uid, 'uid-admin');
  assert.equal(storedRecord.revoked, false);
  assert.ok(!JSON.stringify(storedRecord).includes(adminDeviceToken), 'Raw device token must never be stored');

  // 2. Authenticate GET /api/me/profile with Authorization: Bearer imk_...
  const meProfile = await api(baseUrl, '/api/me/profile', { token: adminDeviceToken });
  assert.equal(meProfile.status, 200);
  assert.equal(meProfile.json.profile.ownerId, 'uid-admin');
  assert.equal(meProfile.json.profile.role, 'admin');

  // 3. Authenticate POST /api/contributions with Authorization: Bearer imk_...
  const contrib = await api(baseUrl, '/api/contributions', {
    method: 'POST',
    token: adminDeviceToken,
    body: {
      label: 'ai',
      mediaType: 'photo',
      sourceMode: 'overlay',
      features: makeFeatureVector(707, 0.2),
      gdprConsent: true,
    },
  });
  assert.equal(contrib.status, 201);
  assert.equal(contrib.json.submission.status, 'auto_approved');
  assert.equal(contrib.json.submission.ownerId, 'uid-admin');

  // 4. Authenticate GET /api/admin/overview with admin's device token
  const adminOverview = await api(baseUrl, '/api/admin/overview', { token: adminDeviceToken });
  assert.equal(adminOverview.status, 200);
  assert.equal(adminOverview.json.ok, true);
  assert.ok(adminOverview.json.submissions.length >= 1);

  // 5. List active device tokens (never returns raw token or full hash!)
  const listed = await api(baseUrl, '/api/me/device-tokens', { token: adminDeviceToken });
  assert.equal(listed.status, 200);
  assert.equal(listed.json.tokens.length, 1);
  assert.equal(listed.json.tokens[0].id, adminTokenId);
  assert.equal(listed.json.tokens[0].label, 'Galaxy S25 Admin');
  assert.equal(listed.json.tokens[0].token, undefined);
  assert.ok(!JSON.stringify(listed.json).includes(adminDeviceToken));
  assert.ok(!JSON.stringify(listed.json).includes(expectedHash));

  // 6. Standard user device token cannot access admin endpoints and cannot bypass ban
  const user1TokenRes = await api(baseUrl, '/api/me/device-token', {
    method: 'POST',
    token: 'tok-user1',
    body: { label: 'Chrome Extension' },
  });
  assert.equal(user1TokenRes.status, 201);
  const user1DeviceToken = user1TokenRes.json.token;

  const user1AdminDenied = await api(baseUrl, '/api/admin/overview', { token: user1DeviceToken });
  assert.equal(user1AdminDenied.status, 403);

  // Cross-user revocation must return 404
  const crossRevoke = await api(baseUrl, `/api/me/device-token/${adminTokenId}`, {
    method: 'DELETE',
    token: user1DeviceToken,
  });
  assert.equal(crossRevoke.status, 404);

  // Ban user1 -> existing device token immediately blocked with 403 ACCOUNT_BANNED
  const banUser1 = await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
    method: 'POST',
    token: adminDeviceToken,
    body: { banned: true },
  });
  assert.equal(banUser1.status, 200);

  const bannedDeviceAccess = await api(baseUrl, '/api/me/profile', { token: user1DeviceToken });
  assert.equal(bannedDeviceAccess.status, 403);
  assert.equal(bannedDeviceAccess.json.code, 'ACCOUNT_BANNED');

  // 7. Revoking admin's device token immediately returns 401 on subsequent requests
  const revoked = await api(baseUrl, `/api/me/device-token/${adminTokenId}`, {
    method: 'DELETE',
    token: 'tok-admin',
  });
  assert.equal(revoked.status, 200);
  assert.equal(revoked.json.revoked, true);

  const afterRevokeProfile = await api(baseUrl, '/api/me/profile', { token: adminDeviceToken });
  assert.equal(afterRevokeProfile.status, 401);

  const afterRevokeAdmin = await api(baseUrl, '/api/admin/overview', { token: adminDeviceToken });
  assert.equal(afterRevokeAdmin.status, 401);

  // 8. Invalid / forged imk_ token returns 401
  const invalidTokenRes = await api(baseUrl, '/api/me/profile', {
    token: 'imk_forged_invalid_token_abcdefghijklmnopqrstuvwxyz',
  });
  assert.equal(invalidTokenRes.status, 401);
});

test('waitForTeacherReady, GET /api/health?warmup=1, and inferFromImageBuffer await an in-flight async Cloud Teacher download', async (t) => {
  const pngBuffer = await sharp({
    create: { width: 64, height: 64, channels: 4, background: { r: 100, g: 140, b: 180, alpha: 1 } },
  })
    .png()
    .toBuffer();

  // 1. Test GET /api/health (instant) vs GET /api/health?warmup=1 (awaits in-flight teacher load)
  let resolveWarmupLoad;
  const warmupEngine = new OnnxInferenceEngine({
    modelsDir: os.tmpdir(),
    teacherGcsUri: 'gs://imacheck-models-demo/v2.0.0/imacheck-teacher-v2.0.0-int8.onnx',
    teacherInputSize: 256,
    teacherVersion: '2.0.0',
  });
  warmupEngine.teacherStatus = 'downloading';
  warmupEngine._teacherLoadingPromise = new Promise((resolve) => {
    resolveWarmupLoad = () => {
      warmupEngine.teacherSession = {
        inputNames: ['input'],
        outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
        async run() {
          return {
            ai_logit: { data: new Float32Array([2.1]) },
            media_type_logits: { data: new Float32Array([3.0, 0.1, 0.0, 0.0, 0.0]) },
            embedding: { data: new Float32Array(64).fill(0.125) },
          };
        },
      };
      warmupEngine.teacherLoaded = true;
      warmupEngine.teacherModelVersion = '2.0.0';
      warmupEngine.teacherInputSize = 256;
      warmupEngine.teacherStatus = 'ready';
      warmupEngine._teacherLoadingPromise = null;
      resolve(warmupEngine.getStatus());
    };
  });

  // Override init() so startServer does not replace our controlled in-flight promise
  warmupEngine.init = async () => warmupEngine.getStatus();

  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    onnxEngine: warmupEngine,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // Default GET /api/health returns immediately while downloading
  const instantHealth = await api(baseUrl, '/api/health');
  assert.equal(instantHealth.status, 200);
  assert.equal(instantHealth.json.teacherStatus, 'downloading');
  assert.equal(instantHealth.json.teacherLoaded, false);

  // waitForTeacherReady respects short timeout while still downloading
  const timedOut = await warmupEngine.waitForTeacherReady(25);
  assert.equal(timedOut, false);

  // GET /api/health?warmup=1 awaits in-flight load and returns ready!
  setTimeout(resolveWarmupLoad, 40);
  const warmedHealth = await api(baseUrl, '/api/health?warmup=1');
  assert.equal(warmedHealth.status, 200);
  assert.equal(warmedHealth.json.teacherStatus, 'ready');
  assert.equal(warmedHealth.json.teacherLoaded, true);
  assert.equal(warmedHealth.json.teacherModelVersion, '2.0.0');
  assert.equal(warmedHealth.json.teacherInputSize, 256);

  // 2. inferFromImageBuffer() awaits an in-flight async teacher download and prefers cloud-teacher
  const inferEngine = new OnnxInferenceEngine({
    modelsDir: os.tmpdir(),
    teacherGcsUri: 'gs://imacheck-models-demo/v2.0.0/imacheck-teacher-v2.0.0-int8.onnx',
    teacherInputSize: 256,
    teacherVersion: '2.0.0',
  });
  inferEngine.teacherStatus = 'downloading';
  inferEngine._teacherLoadingPromise = new Promise((resolve) => {
    setTimeout(() => {
      inferEngine.teacherSession = {
        inputNames: ['input'],
        outputNames: ['ai_logit', 'media_type_logits', 'embedding'],
        async run(feeds) {
          assert.deepEqual(feeds.input.dims, [1, 3, 256, 256]);
          return {
            ai_logit: { data: new Float32Array([2.4]) },
            media_type_logits: { data: new Float32Array([3.1, 0.0, 0.0, 0.0, 0.0]) },
            embedding: { data: new Float32Array(64).fill(0.2) },
          };
        },
      };
      inferEngine.teacherLoaded = true;
      inferEngine.teacherModelVersion = '2.0.0';
      inferEngine.teacherInputSize = 256;
      inferEngine.teacherStatus = 'ready';
      inferEngine._teacherLoadingPromise = null;
      resolve(inferEngine.getStatus());
    }, 50);
  });

  const pred = await inferEngine.inferFromImageBuffer(new Uint8Array(pngBuffer));
  assert.ok(pred);
  assert.equal(pred.modelTier, 'cloud-teacher');
  assert.equal(pred.teacherModelVersion, '2.0.0');
  assert.equal(pred.architecture, 'swinv2_base_window16_256-multihead-int8-onnx');
  assert.equal(pred.inputSize, 256);
});

test('Full-resolution EXIF-stripped submission image storage, admin inspection endpoint (full + legacy thumbnail + RBAC), GDPR cleanup, and role transitions', async (t) => {
  // 1. Verify GCS uploadGcsObject & deleteGcsObject helpers (including 404 ignore)
  {
    const gcsCalls = [];
    const mockFetch = async (url, init) => {
      gcsCalls.push({ url, method: init?.method, headers: init?.headers });
      if (init?.method === 'POST') return new Response('{}', { status: 200 });
      if (init?.method === 'DELETE' && url.includes('already-gone')) {
        return new Response('Not Found', { status: 404 });
      }
      return new Response(null, { status: 204 });
    };
    const up = await uploadGcsObject(
      'gs://imacheck-models-demo/submissions/sub_test.jpg',
      Buffer.from('jpeg-bytes'),
      'image/jpeg',
      { fetchFn: mockFetch, getAccessToken: async () => 'adc-rw-token' }
    );
    assert.equal(up.ok, true);
    assert.match(gcsCalls[0].url, /upload\/storage\/v1\/b\/imacheck-models-demo\/o\?uploadType=media&name=submissions%2Fsub_test\.jpg/);
    assert.equal(gcsCalls[0].headers.Authorization, 'Bearer adc-rw-token');
    assert.equal(gcsCalls[0].headers['Content-Type'], 'image/jpeg');

    const delOk = await deleteGcsObject('gs://imacheck-models-demo/submissions/sub_test.jpg', {
      fetchFn: mockFetch,
      getAccessToken: async () => 'adc-rw-token',
    });
    assert.equal(delOk.ok, true);

    const del404 = await deleteGcsObject('gs://imacheck-models-demo/submissions/already-gone.jpg', {
      fetchFn: mockFetch,
      getAccessToken: async () => 'adc-rw-token',
    });
    assert.equal(del404.ok, true);
    assert.equal(del404.notFound, true);
  }

  // 2. Boot test server and test full-resolution submission image flow
  const store = new MemoryStore();
  const config = { ...getRuntimeConfig(), testMemoryMode: true };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  // Provision admin + user1 + admin Personal Device Token
  await api(baseUrl, '/api/me', { token: 'tok-admin' });
  await api(baseUrl, '/api/me', { token: 'tok-user1' });
  const adminTokenRes = await api(baseUrl, '/api/me/device-token', {
    method: 'POST',
    token: 'tok-admin',
    body: { label: 'Android Admin Inspection' },
  });
  assert.equal(adminTokenRes.status, 201);
  const adminDeviceToken = adminTokenRes.json.token;

  // Create a real 640x480 PNG image with sharp
  const fullPngBuf = await sharp({
    create: { width: 640, height: 480, channels: 4, background: { r: 75, g: 135, b: 215, alpha: 1 } },
  })
    .png()
    .toBuffer();

  // Admin submits via POST /api/contributions WITHOUT thumbnailDataUrl -> full JPEG stored + 160px auto-thumbnail generated
  const fullSubRes = await api(baseUrl, '/api/contributions', {
    method: 'POST',
    token: 'tok-admin',
    body: {
      label: 'ai',
      mediaType: 'photo',
      sourceMode: 'upload',
      features: makeFeatureVector(801, 0.25),
      imageBase64: `data:image/png;base64,${fullPngBuf.toString('base64')}`,
      gdprConsent: true,
    },
  });
  assert.equal(fullSubRes.status, 201);
  assert.equal(fullSubRes.json.submission.hasFullImage, true);
  assert.match(fullSubRes.json.submission.thumbnailDataUrl, /^data:image\/jpeg;base64,/);
  const fullSubId = fullSubRes.json.submission.id;

  // GET /api/admin/overview reports hasFullImage: true on the submission
  const overviewRes = await api(baseUrl, '/api/admin/overview', { token: adminDeviceToken });
  assert.equal(overviewRes.status, 200);
  const overviewSub = overviewRes.json.submissions.find((s) => s.id === fullSubId);
  assert.ok(overviewSub);
  assert.equal(overviewSub.hasFullImage, true);

  // GET /api/admin/submissions/:id/image -> 200 full JPEG for admin (both Firebase & imk_ device token!)
  for (const tok of ['tok-admin', adminDeviceToken]) {
    const imgRes = await fetch(`${baseUrl}/api/admin/submissions/${fullSubId}/image`, {
      headers: { Authorization: `Bearer ${tok}` },
    });
    assert.equal(imgRes.status, 200);
    assert.equal(imgRes.headers.get('content-type'), 'image/jpeg');
    assert.equal(imgRes.headers.get('cache-control'), 'private, max-age=300');
    assert.equal(imgRes.headers.get('x-imacheck-image-resolution'), 'full');
    const imgBuf = Buffer.from(await imgRes.arrayBuffer());
    const meta = await sharp(imgBuf).metadata();
    assert.equal(meta.format, 'jpeg');
    assert.equal(meta.width, 640);
    assert.equal(meta.height, 480);
    assert.equal(meta.exif, undefined, 'Stored full-res JPEG must remain EXIF-free');
  }

  // Non-admin receives 403 Forbidden on GET /api/admin/submissions/:id/image
  const nonAdminImgRes = await fetch(`${baseUrl}/api/admin/submissions/${fullSubId}/image`, {
    headers: { Authorization: 'Bearer tok-user1' },
  });
  assert.equal(nonAdminImgRes.status, 403);

  // 3. Legacy submission with only thumbnailDataUrl falls back cleanly with X-ImaCheck-Image-Resolution: thumbnail
  const tinyThumbPng = await sharp({
    create: { width: 32, height: 32, channels: 4, background: { r: 200, g: 50, b: 80, alpha: 1 } },
  })
    .png()
    .toBuffer();
  const legacySubRes = await api(baseUrl, '/api/contributions', {
    method: 'POST',
    token: 'tok-admin',
    body: {
      label: 'real',
      mediaType: 'photo',
      sourceMode: 'upload',
      features: makeFeatureVector(802, -0.2),
      thumbnailDataUrl: `data:image/png;base64,${tinyThumbPng.toString('base64')}`,
      gdprConsent: true,
    },
  });
  assert.equal(legacySubRes.status, 201);
  assert.equal(legacySubRes.json.submission.hasFullImage, false);
  const legacySubId = legacySubRes.json.submission.id;

  const legacyImgRes = await fetch(`${baseUrl}/api/admin/submissions/${legacySubId}/image`, {
    headers: { Authorization: `Bearer ${adminDeviceToken}` },
  });
  assert.equal(legacyImgRes.status, 200);
  assert.equal(legacyImgRes.headers.get('content-type'), 'image/png');
  assert.equal(legacyImgRes.headers.get('x-imacheck-image-resolution'), 'thumbnail');
  assert.ok((await legacyImgRes.arrayBuffer()).byteLength > 0);

  // 4. Role transitions: user <-> contributor (pending / Needs Review) <-> core_trusted (auto_approved)
  const submitAsUser1 = (seed) =>
    api(baseUrl, '/api/contributions', {
      method: 'POST',
      token: 'tok-user1',
      body: {
        label: 'ai',
        mediaType: 'photo',
        sourceMode: 'upload',
        features: makeFeatureVector(seed, 0.1),
        imageBase64: `data:image/png;base64,${fullPngBuf.toString('base64')}`,
        gdprConsent: true,
      },
    });

  // Starts as 'user' -> 403
  assert.equal((await submitAsUser1(901)).status, 403);

  // Promote to 'contributor' -> pending, appliedToOnlineModel: false
  await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
    method: 'POST',
    token: 'tok-admin',
    body: { role: 'contributor' },
  });
  const contribPending = await submitAsUser1(902);
  assert.equal(contribPending.status, 201);
  assert.equal(contribPending.json.submission.status, 'pending');
  assert.equal(contribPending.json.submission.appliedToOnlineModel, false);
  assert.equal(contribPending.json.submission.hasFullImage, true);
  const user1SubId = contribPending.json.submission.id;

  // Promote to 'core_trusted' -> auto_approved, appliedToOnlineModel: true
  await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
    method: 'POST',
    token: 'tok-admin',
    body: { role: 'core_trusted' },
  });
  const trustedAuto = await submitAsUser1(903);
  assert.equal(trustedAuto.status, 201);
  assert.equal(trustedAuto.json.submission.status, 'auto_approved');
  assert.equal(trustedAuto.json.submission.appliedToOnlineModel, true);

  // Demote back to 'contributor' -> pending again
  await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
    method: 'POST',
    token: 'tok-admin',
    body: { role: 'contributor' },
  });
  const demotedPending = await submitAsUser1(904);
  assert.equal(demotedPending.status, 201);
  assert.equal(demotedPending.json.submission.status, 'pending');
  assert.equal(demotedPending.json.submission.appliedToOnlineModel, false);

  // Demote back to 'user' -> 403
  await api(baseUrl, '/api/admin/users/uid-user1/moderation', {
    method: 'POST',
    token: 'tok-admin',
    body: { role: 'user' },
  });
  assert.equal((await submitAsUser1(905)).status, 403);

  // 5. GDPR Art. 17 deletion deletes stored full-resolution images for user1
  const gdprDel = await api(baseUrl, '/api/gdpr/account', {
    method: 'DELETE',
    token: 'tok-user1',
    body: { confirmDelete: true },
  });
  assert.equal(gdprDel.status, 200);
  const afterGdprImgRes = await fetch(`${baseUrl}/api/admin/submissions/${user1SubId}/image`, {
    headers: { Authorization: 'Bearer tok-admin' },
  });
  assert.equal(afterGdprImgRes.status, 404);
});

test('Stage 2/3 Consolidation Planner (lora_merge, expand_head_and_lora, upgrade_backbone), admin endpoints, 409 concurrency lock, Cloud Run Jobs trigger, and latest.json reload', async (t) => {
  // 1. Pure computeNextArchitecturePlan across all 3 scaling paths
  {
    const baseArch = {
      teacherBackbone: 'swinv2-base',
      teacherParamsM: 87.2,
      headHiddenDim: 512,
      extraResidualBlocks: 0,
      loraRank: 8,
    };
    const baseHist = [
      {
        version: '2.0.0',
        numSamples: 50000,
        meanAccuracy: 0.9765,
        coreAccuracy: 0.991,
        redditAccuracy: 0.962,
        timestamp: '2026-12-31T15:08:00.525Z',
      },
    ];

    // Path A: lora_merge (rank 8 for <250, rank 16 for 250..499, rank 32 for >=750 when blocks maxed)
    const pSmall = computeNextArchitecturePlan({
      history: baseHist,
      newApprovedSinceLastRun: 120,
      currentArchitecture: baseArch,
    });
    assert.equal(pSmall.action, 'lora_merge');
    assert.equal(pSmall.loraRank, 8);
    assert.equal(pSmall.teacherBackbone, 'swinv2-base');
    assert.equal(pSmall.headHiddenDim, 512);

    const pMed = computeNextArchitecturePlan({
      history: baseHist,
      newApprovedSinceLastRun: 320,
      currentArchitecture: baseArch,
    });
    assert.equal(pMed.action, 'lora_merge');
    assert.equal(pMed.loraRank, 16);

    const pMaxedBlocks = computeNextArchitecturePlan({
      history: baseHist,
      newApprovedSinceLastRun: 800,
      currentArchitecture: { ...baseArch, extraResidualBlocks: 2, headHiddenDim: 768 },
    });
    assert.equal(pMaxedBlocks.action, 'lora_merge');
    assert.equal(pMaxedBlocks.loraRank, 32);

    // Path B: expand_head_and_lora via hard-slice gap (> 0.04) or >= 500 new samples
    const pGap = computeNextArchitecturePlan({
      history: [
        {
          version: '2.0.0',
          numSamples: 50000,
          meanAccuracy: 0.96,
          coreAccuracy: 0.985,
          redditAccuracy: 0.935, // gap = 0.05 > 0.04
          timestamp: '2026-12-31T15:08:00.525Z',
        },
      ],
      newApprovedSinceLastRun: 100,
      currentArchitecture: baseArch,
    });
    assert.equal(pGap.action, 'expand_head_and_lora');
    assert.equal(pGap.headHiddenDim, 768);
    assert.equal(pGap.extraResidualBlocks, 1);
    assert.equal(pGap.loraRank, 16);

    const pLargeBatch = computeNextArchitecturePlan({
      history: baseHist,
      newApprovedSinceLastRun: 800,
      currentArchitecture: baseArch,
    });
    assert.equal(pLargeBatch.action, 'expand_head_and_lora');
    assert.equal(pLargeBatch.headHiddenDim, 768);
    assert.equal(pLargeBatch.extraResidualBlocks, 1);
    assert.equal(pLargeBatch.loraRank, 32);

    // Path C: upgrade_backbone on accuracy plateau (>=3 runs, >=1.5x data growth, accGain < 0.004, lastAcc < 0.985)
    const pPlateau = computeNextArchitecturePlan({
      history: [
        { version: '2.0.0', numSamples: 50000, meanAccuracy: 0.96, coreAccuracy: 0.97, redditAccuracy: 0.95, timestamp: '2026-10-01T00:00:00Z' },
        { version: '2.1.0', numSamples: 64000, meanAccuracy: 0.961, coreAccuracy: 0.971, redditAccuracy: 0.951, timestamp: '2026-11-01T00:00:00Z' },
        { version: '2.2.0', numSamples: 80000, meanAccuracy: 0.962, coreAccuracy: 0.972, redditAccuracy: 0.952, timestamp: '2026-12-01T00:00:00Z' },
      ],
      newApprovedSinceLastRun: 300,
      currentArchitecture: baseArch,
    });
    assert.equal(pPlateau.action, 'upgrade_backbone');
    assert.equal(pPlateau.teacherBackbone, 'swinv2-large');
    assert.equal(pPlateau.teacherParamsM, 197.0);
    assert.equal(pPlateau.headHiddenDim, 768);
    assert.equal(pPlateau.extraResidualBlocks, 1);
    assert.equal(pPlateau.loraRank, 16);
  }

  // 2. Admin Consolidation endpoints + validation + 409 concurrency lock + latest.json reload
  const store = new MemoryStore();
  let latestJsonPayload = null;
  const mockGcsFetch = async (url) => {
    if (url.includes('latest.json')) {
      if (!latestJsonPayload) return new Response('Not Found', { status: 404 });
      return new Response(JSON.stringify(latestJsonPayload), { status: 200 });
    }
    return new Response('Not Found', { status: 404 });
  };

  const config = {
    ...getRuntimeConfig(),
    testMemoryMode: true,
    modelsGcsBucket: 'imacheck-models-demo',
    consolidationJobName: '',
    consolidationJobRegion: '',
  };
  const started = await startServer({
    port: 0,
    host: '127.0.0.1',
    store,
    config,
    gcsFetchFn: mockGcsFetch,
    gcsGetAccessToken: async () => 'mock-adc',
    tokenVerifier: testTokenVerifier,
  });
  const baseUrl = `http://127.0.0.1:${started.port}`;
  t.after(() => new Promise((resolve) => started.server.close(resolve)));

  await api(baseUrl, '/api/me', { token: 'tok-admin' });
  await api(baseUrl, '/api/me', { token: 'tok-user1' });

  // Non-admin blocked
  assert.equal((await api(baseUrl, '/api/admin/consolidation/status', { token: 'tok-user1' })).status, 403);

  // Initial status returns exact locked contract
  const status1 = await api(baseUrl, '/api/admin/consolidation/status', { token: 'tok-admin' });
  assert.equal(status1.status, 200);
  assert.equal(status1.json.ok, true);
  assert.equal(status1.json.newApprovedSinceLastRun, 0);
  assert.equal(status1.json.threshold, 250);
  assert.equal(status1.json.autoTriggerEnabled, false);
  assert.equal(status1.json.cooldownHours, 24);
  assert.equal(status1.json.lastRunAt, null);
  assert.equal(status1.json.lastPromotedVersion, '2.0.0');
  assert.equal(status1.json.activeJob, null);
  assert.equal(status1.json.currentArchitecture.teacherBackbone, 'swinv2-base');
  assert.equal(status1.json.nextPlan.action, 'lora_merge');

  // Config validation rejects out-of-range values
  const badThresh = await api(baseUrl, '/api/admin/consolidation/config', {
    method: 'POST',
    token: 'tok-admin',
    body: { threshold: 10 },
  });
  assert.equal(badThresh.status, 400);

  const badCooldown = await api(baseUrl, '/api/admin/consolidation/config', {
    method: 'POST',
    token: 'tok-admin',
    body: { cooldownHours: 500 },
  });
  assert.equal(badCooldown.status, 400);

  const badAuto = await api(baseUrl, '/api/admin/consolidation/config', {
    method: 'POST',
    token: 'tok-admin',
    body: { autoTriggerEnabled: 'yes' },
  });
  assert.equal(badAuto.status, 400);

  // Valid config update persists cleanly
  const updatedCfg = await api(baseUrl, '/api/admin/consolidation/config', {
    method: 'POST',
    token: 'tok-admin',
    body: { threshold: 100, autoTriggerEnabled: true, cooldownHours: 12 },
  });
  assert.equal(updatedCfg.status, 200);
  assert.equal(updatedCfg.json.threshold, 100);
  assert.equal(updatedCfg.json.autoTriggerEnabled, true);
  assert.equal(updatedCfg.json.cooldownHours, 12);

  // Trigger in local/test dry_run mode succeeds and sets activeJob.state = 'running'
  const trig1 = await api(baseUrl, '/api/admin/consolidation/trigger', {
    method: 'POST',
    token: 'tok-admin',
    body: { force: false },
  });
  assert.equal(trig1.status, 200);
  assert.equal(trig1.json.ok, true);
  assert.equal(trig1.json.triggered, true);
  assert.equal(trig1.json.mode, 'dry_run');
  assert.match(trig1.json.executionName, /^dry-run-/);
  assert.equal(trig1.json.status.activeJob.state, 'running');

  // Second trigger while running MUST return 409 Concurrency Lock (even with force: true)
  const trigConflict = await api(baseUrl, '/api/admin/consolidation/trigger', {
    method: 'POST',
    token: 'tok-admin',
    body: { force: true },
  });
  assert.equal(trigConflict.status, 409);
  assert.equal(trigConflict.json.code, 'CONSOLIDATION_JOB_RUNNING');

  // 3. Cloud Run Jobs v2 REST API trigger + execution completion polling clears lock
  const cloudStore = new MemoryStore();
  const runCalls = [];
  let jobCompleted = false;
  const mockCloudRunFetch = async (url, init) => {
    runCalls.push({ url, method: init?.method, body: init?.body });
    if (init?.method === 'POST' && url.includes(':run')) {
      return new Response(
        JSON.stringify({
          metadata: {
            name: 'projects/imacheck-proj/locations/europe-west4/jobs/imacheck-consolidate-gpu/executions/exec-123',
          },
        }),
        { status: 200 }
      );
    }
    if (init?.method === 'GET' && url.includes('/executions/exec-123')) {
      return new Response(
        JSON.stringify(
          jobCompleted
            ? {
                succeededCount: 1,
                completionTime: '2026-12-31T20:15:00Z',
                conditions: [{ type: 'Completed', state: 'CONDITION_SUCCEEDED' }],
              }
            : { conditions: [{ type: 'Completed', state: 'CONDITION_PENDING' }] }
        ),
        { status: 200 }
      );
    }
    return new Response('Not Found', { status: 404 });
  };

  const cloudTrig = await triggerConsolidationJob({
    triggeredBy: 'admin',
    force: false,
    store: cloudStore,
    onlineModel: started.onlineModel,
    env: {
      IMACHECK_CONSOLIDATION_JOB_NAME: 'imacheck-consolidate-gpu',
      IMACHECK_CONSOLIDATION_JOB_REGION: 'europe-west4',
      GOOGLE_CLOUD_PROJECT: 'imacheck-proj',
    },
    fetchFn: mockCloudRunFetch,
    getAccessToken: async () => 'mock-run-token',
  });
  assert.equal(cloudTrig.mode, 'cloud_run_job');
  assert.match(runCalls[0].url, /run\.googleapis\.com\/v2\/projects\/imacheck-proj\/locations\/europe-west4\/jobs\/imacheck-consolidate-gpu:run$/);
  const sentBody = JSON.parse(runCalls[0].body);
  const envEntries = sentBody.overrides.containerOverrides[0].env;
  assert.ok(envEntries.some((e) => e.name === 'IMACHECK_TRIGGERED_BY' && e.value === 'admin'));
  assert.ok(envEntries.some((e) => e.name === 'IMACHECK_PLANNED_ACTION' && e.value === 'lora_merge'));

  // Poll after job finishes -> activeJob automatically transitions to 'succeeded' (clears lock!)
  jobCompleted = true;
  const polledStatus = await buildConsolidationStatus({
    store: cloudStore,
    onlineModel: started.onlineModel,
    fetchFn: mockCloudRunFetch,
    getAccessToken: async () => 'mock-run-token',
  });
  assert.equal(polledStatus.activeJob.state, 'succeeded');

  // 4. Reload-models endpoint stays 100% backwards-compatible when latest.json is absent, and picks up v2.1.0 prefix when present
  const reloadMissing = await api(baseUrl, '/api/admin/consolidation/reload-models', {
    token: 'tok-admin',
  });
  assert.equal(reloadMissing.status, 200);
  assert.equal(reloadMissing.json.reloaded, false);
  assert.equal(reloadMissing.json.reason, 'latest_not_found');

  latestJsonPayload = {
    version: '2.1.0',
    prefix: 'v2.1.0',
  };
  const reloadPresent = await api(baseUrl, '/api/admin/consolidation/reload-models', {
    token: 'tok-admin',
  });
  assert.equal(reloadPresent.status, 200);
  assert.equal(reloadPresent.json.latestVersion, '2.1.0');
  assert.equal(reloadPresent.json.modelsGcsPrefix, 'gs://imacheck-models-demo/v2.1.0');
  assert.equal(started.onnxEngine.getEffectiveModelsGcsPrefix(), 'gs://imacheck-models-demo/v2.1.0');
});








