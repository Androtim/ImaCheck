import crypto from 'node:crypto';
import { Router } from 'express';
import { stripSensitiveMetadata } from '@imacheck/core';
import { ensureUserProfile } from '../auth.js';
import { utcDateString } from '../config.js';
import { recordRevocationOnActiveModel } from '../models.js';
import {
  ValidationError,
  VALID_LABELS,
  VALID_MEDIA_TYPES,
  VALID_SOURCE_MODES,
  VALID_VERDICTS,
  assertEnum,
  decodeBase64Image,
  sanitizeString,
  sha256Hex,
  validateFeaturesVector,
  validateThumbnailDataUrl,
  validateTopicTags,
} from '../validation.js';

export function createUserRouter({ store, config, onlineModel, auth }) {
  const router = Router();

  router.get('/me', auth.requireAuth, async (req, res, next) => {
    try {
      const profile = await ensureUserProfile(store, config, req.user);
      const [applications, submissions] = await Promise.all([
        store.listApplicationsByOwner(req.user.uid),
        store.listSubmissionsByOwner(req.user.uid),
      ]);

      const submissionCounts = {
        total: submissions.length,
        pending: 0,
        approved: 0,
        autoApproved: 0,
        denied: 0,
        revokedGdpr: 0,
      };

      for (const s of submissions) {
        if (s.status === 'pending') submissionCounts.pending++;
        else if (s.status === 'approved') submissionCounts.approved++;
        else if (s.status === 'auto_approved') submissionCounts.autoApproved++;
        else if (s.status === 'denied') submissionCounts.denied++;
        else if (s.status === 'revoked_gdpr') submissionCounts.revokedGdpr++;
      }

      return res.json({
        ok: true,
        profile,
        application: applications[0] || null,
        submissionCounts,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/contributor/apply', auth.requireAuth, async (req, res, next) => {
    try {
      const profile = await ensureUserProfile(store, config, req.user);
      if (profile.banned) {
        return res.status(403).json({
          ok: false,
          error: 'Suspended accounts cannot apply for contributor access.',
          code: 'ACCOUNT_BANNED',
        });
      }

      const body = req.body || {};
      if (body.gdprConsent !== true) {
        throw new ValidationError(
          'Explicit GDPR consent (gdprConsent: true) is required to apply as a contributor.',
          'GDPR_CONSENT_REQUIRED'
        );
      }

      const reason = sanitizeString(body.reason, 2000);
      if (reason.length < 10) {
        throw new ValidationError(
          'Please provide a reason of at least 10 characters explaining how you plan to contribute.',
          'INVALID_REASON'
        );
      }

      const existingApps = await store.listApplicationsByOwner(req.user.uid);
      const pendingApp = existingApps.find((a) => a.status === 'pending');
      if (pendingApp) {
        return res.status(409).json({
          ok: false,
          error: 'You already have a pending contributor application under review.',
          code: 'APPLICATION_ALREADY_PENDING',
          application: pendingApp,
        });
      }

      const nowIso = new Date().toISOString();
      const application = await store.createApplication({
        ownerId: req.user.uid,
        email: profile.email,
        displayName: profile.displayName || '',
        reason,
        status: 'pending',
        createdAt: nowIso,
      });

      await store.updateUserProfile(req.user.uid, {
        gdprConsentAt: nowIso,
        updatedAt: nowIso,
      });

      await store.createAuditLog({
        actorId: req.user.uid,
        action: 'contributor_apply',
        targetType: 'contributorApplication',
        targetId: application.id,
        details: { role: profile.role },
        createdAt: nowIso,
      });

      return res.status(201).json({
        ok: true,
        application,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/submissions', auth.requireAuth, async (req, res, next) => {
    try {
      const profile = await ensureUserProfile(store, config, req.user);
      if (profile.banned) {
        return res.status(403).json({
          ok: false,
          error: 'Your account is suspended from submitting samples.',
          code: 'ACCOUNT_BANNED',
        });
      }

      const allowedContributorRoles = new Set(['contributor', 'core_trusted', 'admin']);
      if (!allowedContributorRoles.has(profile.role)) {
        return res.status(403).json({
          ok: false,
          error: 'Contributor approval is required before submitting labeled samples.',
          code: 'CONTRIBUTOR_ROLE_REQUIRED',
        });
      }

      const body = req.body || {};
      if (body.gdprConsent !== true) {
        throw new ValidationError(
          'Explicit GDPR consent (gdprConsent: true) is required for every dataset submission.',
          'GDPR_CONSENT_REQUIRED'
        );
      }

      const label = assertEnum(body.label, VALID_LABELS, 'label');
      const mediaType = assertEnum(body.mediaType, VALID_MEDIA_TYPES, 'mediaType');
      const sourceMode = assertEnum(body.sourceMode, VALID_SOURCE_MODES, 'sourceMode');
      const embedding = validateFeaturesVector(body.features ?? body.embedding, 'features');

      // Enforce per-user daily submission rateLimitPerDay
      const today = utcDateString();
      const userSubmissions = await store.listSubmissionsByOwner(req.user.uid);
      const submissionsToday = userSubmissions.filter(
        (s) => typeof s.createdAt === 'string' && s.createdAt.startsWith(today)
      ).length;
      const limit = Number(profile.rateLimitPerDay ?? config.defaultContributorDailyLimit);
      if (submissionsToday >= limit) {
        return res.status(429).json({
          ok: false,
          error: `Daily submission rate limit (${limit}/day) reached.`,
          code: 'SUBMISSION_RATE_LIMIT',
        });
      }

      // GDPR EXIF/GPS stripping: NEVER store unstripped EXIF/GPS bytes
      let imageHash = '';
      if (typeof body.imageBase64 === 'string' && body.imageBase64.trim().length > 0) {
        const rawBytes = decodeBase64Image(body.imageBase64, config.maxImageBytes);
        const strippedBytes = stripSensitiveMetadata(rawBytes);
        imageHash = sha256Hex(strippedBytes);
      } else if (typeof body.imageHash === 'string' && body.imageHash.trim().length > 0) {
        const cleaned = sanitizeString(body.imageHash, 128);
        if (!/^[a-zA-Z0-9:_-]{8,128}$/.test(cleaned)) {
          throw new ValidationError('Invalid imageHash format.', 'INVALID_IMAGE_HASH');
        }
        imageHash = cleaned;
      } else {
        imageHash = sha256Hex(JSON.stringify({ embedding, mediaType, label }));
      }

      const platformTag = sanitizeString(body.platformTag, 64, '');
      const generatorHint = sanitizeString(body.generatorHint, 64, '');
      const topicTags = validateTopicTags(body.topicTags);
      let thumbnailDataUrl = validateThumbnailDataUrl(body.thumbnailDataUrl);
      if (thumbnailDataUrl) {
        const mimeMatch = thumbnailDataUrl.match(/^data:(image\/(?:png|jpeg|jpg|webp));base64,/);
        const rawThumb = decodeBase64Image(thumbnailDataUrl, 100_000);
        const strippedThumb = stripSensitiveMetadata(rawThumb);
        const mime = mimeMatch ? mimeMatch[1] : 'image/jpeg';
        thumbnailDataUrl = `data:${mime};base64,${Buffer.from(
          strippedThumb.buffer,
          strippedThumb.byteOffset,
          strippedThumb.byteLength
        ).toString('base64')}`;
      }

      const nowIso = new Date().toISOString();
      const subId = `sub_${crypto.randomBytes(10).toString('hex')}`;
      const isTrusted = profile.role === 'core_trusted' || profile.role === 'admin';

      const activeTeacher = await store.getActiveModelVersion('teacher');
      const checkpointId = activeTeacher ? activeTeacher.id : 'baseline_teacher_v0_1_0';

      const submissionDoc = {
        id: subId,
        ownerId: req.user.uid,
        label,
        mediaType,
        sourceMode,
        platformTag,
        generatorHint,
        topicTags,
        imageHash,
        thumbnailDataUrl,
        embedding,
        status: isTrusted ? 'auto_approved' : 'pending',
        appliedToOnlineModel: isTrusted,
        checkpointId: isTrusted ? checkpointId : '',
        gdprConsent: true,
        exifStripped: true,
        createdAt: nowIso,
      };

      const submission = await store.createSubmission(submissionDoc);

      if (isTrusted) {
        onlineModel.addSample(submission.id, embedding, label === 'ai' ? 1 : 0);
        if (activeTeacher) {
          await store.updateModelVersion(activeTeacher.id, {
            includedSubmissionCount: Number(activeTeacher.includedSubmissionCount || 0) + 1,
          });
        }
      }

      await store.updateUserProfile(req.user.uid, {
        gdprConsentAt: profile.gdprConsentAt || nowIso,
        updatedAt: nowIso,
      });

      await store.createAuditLog({
        actorId: req.user.uid,
        action: isTrusted ? 'submission_auto_approved' : 'submission_created',
        targetType: 'submission',
        targetId: submission.id,
        details: {
          role: profile.role,
          label,
          mediaType,
          sourceMode,
          appliedToOnlineModel: isTrusted,
          exifStripped: true,
        },
        createdAt: nowIso,
      });

      return res.status(201).json({
        ok: true,
        submission,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.get('/submissions/mine', auth.requireAuth, async (req, res, next) => {
    try {
      const submissions = await store.listSubmissionsByOwner(req.user.uid);
      return res.json({
        ok: true,
        submissions,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.get('/scan-history', auth.requireAuth, async (req, res, next) => {
    try {
      const items = await store.listScanHistoryByOwner(req.user.uid, 100);
      return res.json({
        ok: true,
        items,
        history: items,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/scan-history', auth.requireAuth, async (req, res, next) => {
    try {
      await ensureUserProfile(store, config, req.user);
      const body = req.body || {};

      const verdict = assertEnum(body.verdict, VALID_VERDICTS, 'verdict');
      const mediaType = assertEnum(body.mediaType, VALID_MEDIA_TYPES, 'mediaType');
      const aiProbability = Number(body.aiProbability);
      if (!Number.isFinite(aiProbability) || aiProbability < 0 || aiProbability > 1) {
        throw new ValidationError('aiProbability must be a finite number between 0 and 1.', 'INVALID_PROBABILITY');
      }
      if (typeof body.usedDeepCheck !== 'boolean') {
        throw new ValidationError('usedDeepCheck must be a boolean.', 'INVALID_BOOLEAN');
      }

      const provenanceSummary = sanitizeString(body.provenanceSummary, 1000, '');
      const nowIso = new Date().toISOString();

      const entry = await store.createScanHistory({
        ownerId: req.user.uid,
        verdict,
        aiProbability,
        mediaType,
        provenanceSummary,
        usedDeepCheck: body.usedDeepCheck,
        createdAt: nowIso,
      });

      return res.status(201).json({
        ok: true,
        entry,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.get('/gdpr/export', auth.requireAuth, async (req, res, next) => {
    try {
      const uid = req.user.uid;
      const [profile, applications, submissions, scanHistory] = await Promise.all([
        store.getUserProfile(uid),
        store.listApplicationsByOwner(uid),
        store.listSubmissionsByOwner(uid),
        store.listScanHistoryByOwner(uid, 500),
      ]);

      const nowIso = new Date().toISOString();
      await store.createAuditLog({
        actorId: uid,
        action: 'gdpr_export',
        targetType: 'userProfile',
        targetId: uid,
        details: {
          applicationCount: applications.length,
          submissionCount: submissions.length,
          scanHistoryCount: scanHistory.length,
        },
        createdAt: nowIso,
      });

      return res.json({
        ok: true,
        exportedAt: nowIso,
        uid,
        profile,
        applications,
        submissions,
        scanHistory,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.delete('/gdpr/account', auth.requireAuth, async (req, res, next) => {
    try {
      const body = req.body || {};
      if (body.confirmDelete !== true) {
        throw new ValidationError(
          'Account erasure requires explicit confirmation (confirmDelete: true).',
          'CONFIRM_DELETE_REQUIRED'
        );
      }

      const uid = req.user.uid;
      const nowIso = new Date().toISOString();
      const submissions = await store.listSubmissionsByOwner(uid);

      let unlearnedCount = 0;
      for (const sub of submissions) {
        const wasInOnlineModel =
          sub.appliedToOnlineModel === true || onlineModel.hasSample(sub.id);

        if (wasInOnlineModel) {
          const removed = onlineModel.unlearnSample(sub.id);
          if (removed || sub.appliedToOnlineModel === true) {
            unlearnedCount++;
          }
          await recordRevocationOnActiveModel(store, sub.id);
        }

        // Tombstone submission for GDPR Art. 17 + LoRA rebuild exclusion while scrubbing PII/thumbnail/embedding
        await store.updateSubmission(sub.id, {
          status: 'revoked_gdpr',
          appliedToOnlineModel: false,
          thumbnailDataUrl: '',
          embedding: [],
          platformTag: '',
          generatorHint: '',
          topicTags: [],
          reviewedAt: nowIso,
        });
      }

      const [deletedScans, deletedApps] = await Promise.all([
        store.deleteScanHistoryByOwner(uid),
        store.deleteApplicationsByOwner(uid),
      ]);
      await store.deleteUserProfile(uid);

      await store.createAuditLog({
        actorId: uid,
        action: 'gdpr_account_delete',
        targetType: 'userProfile',
        targetId: uid,
        details: {
          unlearnedCount,
          revokedSubmissions: submissions.length,
          deletedScans,
          deletedApps,
        },
        createdAt: nowIso,
      });

      return res.json({
        ok: true,
        unlearnedCount,
        revokedSubmissions: submissions.length,
        deletedScans,
        deletedApplications: deletedApps,
      });
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
