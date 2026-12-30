import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { stripSensitiveMetadata } from '@imacheck/core';
import { startServer, createApp } from '../server.js';
import { getRuntimeConfig, isTestMemoryMode } from '../backend/config.js';
import { MemoryStore } from '../backend/store.js';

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
  }

  // 2. Models manifest returns v0.1.0 baseline lite (~12MB MobileNetV4-S) & standard (~32MB ConvNeXt-Tiny)
  {
    const { status, json } = await api(baseUrl, '/api/models/manifest');
    assert.equal(status, 200);
    assert.equal(json.ok, true);
    assert.equal(json.serverVersion, '0.1.0');
    assert.equal(json.lite.tier, 'lite');
    assert.equal(json.lite.version, '0.1.0');
    assert.match(json.lite.architecture, /mobilenetv4/i);
    assert.equal(json.standard.tier, 'standard');
    assert.match(json.standard.architecture, /convnext-tiny/i);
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
