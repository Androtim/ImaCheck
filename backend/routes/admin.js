import { Readable } from 'node:stream';
import { Router } from 'express';
import { utcDateString, utcMonthString } from '../config.js';
import { normalizeModelManifest, recordRevocationOnActiveModel } from '../models.js';
import { fetchGcsObject } from '../gcs.js';
import {
  buildConsolidationStatus,
  updateConsolidationConfig,
  triggerConsolidationJob,
  maybeAutoTriggerConsolidation,
  loadConsolidationState,
  saveConsolidationState,
} from '../consolidation.js';
import {
  ValidationError,
  VALID_ROLES,
  VALID_TIERS,
  assertEnum,
  sanitizeString,
  validateSha256Hex,
} from '../validation.js';

function computeContributorAnalytics(users, submissions) {
  const today = utcDateString();
  const thisMonth = utcMonthString();

  const byUid = new Map();
  for (const user of users) {
    byUid.set(user.ownerId || user.id, {
      uid: user.ownerId || user.id,
      email: user.email || '',
      displayName: user.displayName || '',
      role: user.role || 'user',
      banned: Boolean(user.banned),
      rateLimitPerDay: Number(user.rateLimitPerDay ?? 0),
      dailyCount: 0,
      monthlyCount: 0,
      total: 0,
      aiCount: 0,
      realCount: 0,
      aiRealRatio: 0,
      approvedCount: 0,
      deniedCount: 0,
      pendingCount: 0,
      revokedCount: 0,
      rejectionRate: 0,
      sourceModes: {
        upload: 0,
        camera: 0,
        extension: 0,
        overlay: 0,
      },
    });
  }

  for (const sub of submissions) {
    const uid = sub.ownerId;
    if (!byUid.has(uid)) {
      byUid.set(uid, {
        uid,
        email: '',
        displayName: 'Deleted / Anonymous User',
        role: 'user',
        banned: false,
        rateLimitPerDay: 0,
        dailyCount: 0,
        monthlyCount: 0,
        total: 0,
        aiCount: 0,
        realCount: 0,
        aiRealRatio: 0,
        approvedCount: 0,
        deniedCount: 0,
        pendingCount: 0,
        revokedCount: 0,
        rejectionRate: 0,
        sourceModes: {
          upload: 0,
          camera: 0,
          extension: 0,
          overlay: 0,
        },
      });
    }

    const stats = byUid.get(uid);
    stats.total++;
    if (typeof sub.createdAt === 'string') {
      if (sub.createdAt.startsWith(today)) stats.dailyCount++;
      if (sub.createdAt.startsWith(thisMonth)) stats.monthlyCount++;
    }

    if (sub.label === 'ai') stats.aiCount++;
    else if (sub.label === 'real') stats.realCount++;

    if (sub.status === 'approved' || sub.status === 'auto_approved') stats.approvedCount++;
    else if (sub.status === 'denied') stats.deniedCount++;
    else if (sub.status === 'pending') stats.pendingCount++;
    else if (sub.status === 'revoked_gdpr') stats.revokedCount++;

    if (sub.sourceMode && Object.prototype.hasOwnProperty.call(stats.sourceModes, sub.sourceMode)) {
      stats.sourceModes[sub.sourceMode]++;
    }
  }

  const results = [];
  for (const entry of byUid.values()) {
    entry.aiRealRatio = entry.total > 0 ? Number((entry.aiCount / entry.total).toFixed(4)) : 0;
    const decided = entry.approvedCount + entry.deniedCount;
    entry.rejectionRate = decided > 0 ? Number((entry.deniedCount / decided).toFixed(4)) : 0;
    if (entry.role !== 'user' || entry.total > 0) {
      results.push(entry);
    }
  }

  return results.sort((a, b) => b.total - a.total);
}

export function createAdminRouter({
  store,
  config,
  onlineModel,
  onnxEngine,
  auth,
  gcsFetchFn,
  gcsGetAccessToken,
}) {
  const router = Router();
  router.use(auth.requireAdmin);

  router.get('/overview', async (_req, res, next) => {
    try {
      const [applications, submissions, users, modelVersions, auditLogs] = await Promise.all([
        store.listAllApplications(),
        store.listAllSubmissions(),
        store.listUserProfiles(),
        store.listModelVersions(),
        store.listAuditLogs(100),
      ]);

      const contributors = computeContributorAnalytics(users, submissions);

      return res.json({
        ok: true,
        applications,
        submissions: submissions.slice(0, 200).map((sub) => ({
          ...sub,
          hasFullImage: Boolean(sub.hasFullImage || sub.fullImageGcsUri),
        })),
        contributors,
        users,
        onlineModel: onlineModel.getStats(),
        modelVersions: modelVersions.map(normalizeModelManifest),
        auditLogs,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.get(
    '/submissions/:id/image',
    auth.requireAuth,
    auth.requireRole('admin'),
    async (req, res, next) => {
      try {
        const subId = sanitizeString(req.params.id, 128);
        const sub = await store.getSubmission(subId);
        if (!sub) {
          return res.status(404).json({
            ok: false,
            error: 'Submission not found.',
            code: 'NOT_FOUND',
          });
        }

        // 1. Production GCS full-resolution EXIF-stripped JPEG
        if (sub.fullImageGcsUri) {
          try {
            const gcsResp = await fetchGcsObject(sub.fullImageGcsUri, {
              fetchFn: gcsFetchFn,
              getAccessToken: gcsGetAccessToken,
            });
            if (gcsResp.ok) {
              res.setHeader('Content-Type', 'image/jpeg');
              res.setHeader('Cache-Control', 'private, max-age=300');
              res.setHeader('X-ImaCheck-Image-Resolution', 'full');
              if (gcsResp.body) {
                const readable = Readable.fromWeb(gcsResp.body);
                readable.on('error', () => {
                  if (!res.headersSent) {
                    res.status(502).json({
                      ok: false,
                      error: 'Image stream interrupted.',
                      code: 'IMAGE_STREAM_ERROR',
                    });
                  } else {
                    res.end();
                  }
                });
                return readable.pipe(res);
              }
              const buf = Buffer.from(await gcsResp.arrayBuffer());
              return res.status(200).send(buf);
            }
          } catch {
            // Fall through cleanly to memory/thumbnail fallback
          }
        }

        // 2. Local / test MemoryStore full-resolution EXIF-stripped JPEG
        if (typeof store.getSubmissionImage === 'function') {
          const memBuf = await store.getSubmissionImage(subId);
          if (memBuf && memBuf.byteLength > 0) {
            res.setHeader('Content-Type', 'image/jpeg');
            res.setHeader('Cache-Control', 'private, max-age=300');
            res.setHeader('X-ImaCheck-Image-Resolution', 'full');
            return res.status(200).send(memBuf);
          }
        }

        // 3. Legacy pre-GCS submission fallback: decode embedded thumbnailDataUrl
        if (typeof sub.thumbnailDataUrl === 'string' && sub.thumbnailDataUrl.length > 0) {
          const match = sub.thumbnailDataUrl.match(
            /^data:(image\/(?:png|jpeg|jpg|webp));base64,([A-Za-z0-9+/=\s]+)$/
          );
          if (match) {
            const mime = match[1] === 'image/jpg' ? 'image/jpeg' : match[1];
            const buf = Buffer.from(match[2].replace(/\s+/g, ''), 'base64');
            res.setHeader('Content-Type', mime);
            res.setHeader('Cache-Control', 'private, max-age=300');
            res.setHeader('X-ImaCheck-Image-Resolution', 'thumbnail');
            return res.status(200).send(buf);
          }
        }

        return res.status(404).json({
          ok: false,
          error: 'No image available for this submission.',
          code: 'IMAGE_NOT_FOUND',
        });
      } catch (err) {
        return next(err);
      }
    }
  );

  router.post('/applications/:appId/decide', async (req, res, next) => {
    try {
      const { appId } = req.params;
      const decision = req.body?.decision;
      const validDecisions = new Set(['approve_contributor', 'approve_core_trusted', 'reject']);
      if (typeof decision !== 'string' || !validDecisions.has(decision)) {
        throw new ValidationError(
          'decision must be one of: approve_contributor, approve_core_trusted, reject.',
          'INVALID_DECISION'
        );
      }

      const app = await store.getApplication(appId);
      if (!app) {
        return res.status(404).json({
          ok: false,
          error: 'Contributor application not found.',
          code: 'NOT_FOUND',
        });
      }

      const nowIso = new Date().toISOString();
      const status = decision === 'reject' ? 'rejected' : 'approved';
      const updatedApp = await store.updateApplication(appId, {
        status,
        reviewedBy: req.user.uid,
        reviewedAt: nowIso,
      });

      let updatedProfile = await store.getUserProfile(app.ownerId);
      if (decision !== 'reject' && updatedProfile) {
        const targetRole =
          updatedProfile.role === 'admin'
            ? 'admin'
            : decision === 'approve_core_trusted'
            ? 'core_trusted'
            : 'contributor';

        const minLimit =
          targetRole === 'core_trusted'
            ? config.defaultCoreTrustedDailyLimit
            : targetRole === 'contributor'
            ? config.defaultContributorDailyLimit
            : updatedProfile.rateLimitPerDay;

        updatedProfile = await store.updateUserProfile(app.ownerId, {
          role: targetRole,
          rateLimitPerDay: Math.max(Number(updatedProfile.rateLimitPerDay || 0), minLimit),
          updatedAt: nowIso,
        });
      }

      await store.createAuditLog({
        actorId: req.user.uid,
        action: `application_${decision}`,
        targetType: 'contributorApplication',
        targetId: appId,
        details: {
          applicantUid: app.ownerId,
          decision,
          newRole: updatedProfile?.role || null,
        },
        createdAt: nowIso,
      });

      return res.json({
        ok: true,
        application: updatedApp,
        userProfile: updatedProfile,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/submissions/:subId/decide', async (req, res, next) => {
    try {
      const { subId } = req.params;
      const decision = req.body?.decision;
      if (decision !== 'approve' && decision !== 'deny') {
        throw new ValidationError('decision must be either "approve" or "deny".', 'INVALID_DECISION');
      }

      const sub = await store.getSubmission(subId);
      if (!sub) {
        return res.status(404).json({
          ok: false,
          error: 'Submission not found.',
          code: 'NOT_FOUND',
        });
      }

      const nowIso = new Date().toISOString();

      if (decision === 'approve') {
        if (sub.status === 'revoked_gdpr') {
          return res.status(409).json({
            ok: false,
            error: 'Cannot approve a submission that was revoked via GDPR Art. 17 erasure.',
            code: 'GDPR_REVOKED',
          });
        }
        if (!Array.isArray(sub.embedding) || sub.embedding.length !== onlineModel.dim) {
          throw new ValidationError(
            'Submission is missing a valid 64-dimensional embedding vector.',
            'MISSING_EMBEDDING'
          );
        }

        const activeTeacher = await store.getActiveModelVersion('teacher');
        onlineModel.addSample(sub.id, sub.embedding, sub.label === 'ai' ? 1 : 0);

        const updated = await store.updateSubmission(subId, {
          status: 'approved',
          appliedToOnlineModel: true,
          checkpointId: activeTeacher ? activeTeacher.id : 'baseline_teacher_v0_1_0',
          reviewedBy: req.user.uid,
          reviewedAt: nowIso,
        });

        if (activeTeacher && !sub.appliedToOnlineModel) {
          await store.updateModelVersion(activeTeacher.id, {
            includedSubmissionCount: Number(activeTeacher.includedSubmissionCount || 0) + 1,
          });
        }

        await store.createAuditLog({
          actorId: req.user.uid,
          action: 'approve_submission',
          targetType: 'submission',
          targetId: subId,
          details: {
            previousStatus: sub.status,
            label: sub.label,
            appliedToOnlineModel: true,
          },
          createdAt: nowIso,
        });

        // Non-blocking Stage 2/3 auto-consolidation check
        void maybeAutoTriggerConsolidation({
          store,
          onlineModel,
          config,
          fetchFn: gcsFetchFn,
          getAccessToken: gcsGetAccessToken,
        }).catch(() => {});

        return res.json({
          ok: true,
          submission: updated,
          unlearned: false,
          onlineModel: onlineModel.getStats(),
        });
      }

      // Deny (supports retroactive mathematical unlearning if previously auto_approved/approved!)
      const wasApplied = sub.appliedToOnlineModel === true || onlineModel.hasSample(sub.id);
      let unlearned = false;
      if (wasApplied) {
        unlearned = onlineModel.unlearnSample(sub.id);
        await recordRevocationOnActiveModel(store, sub.id);
      }

      const updated = await store.updateSubmission(subId, {
        status: 'denied',
        appliedToOnlineModel: false,
        reviewedBy: req.user.uid,
        reviewedAt: nowIso,
      });

      await store.createAuditLog({
        actorId: req.user.uid,
        action: wasApplied ? 'deny_and_unlearn_submission' : 'deny_submission',
        targetType: 'submission',
        targetId: subId,
        details: {
          previousStatus: sub.status,
          wasApplied,
          unlearned,
        },
        createdAt: nowIso,
      });

      return res.json({
        ok: true,
        submission: updated,
        unlearned,
        onlineModel: onlineModel.getStats(),
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/users/:uid/moderation', async (req, res, next) => {
    try {
      const { uid } = req.params;
      const body = req.body || {};

      const existing = await store.getUserProfile(uid);
      if (!existing) {
        return res.status(404).json({
          ok: false,
          error: 'User profile not found.',
          code: 'NOT_FOUND',
        });
      }

      const patch = {};
      if (body.role !== undefined) {
        patch.role = assertEnum(body.role, VALID_ROLES, 'role');
        if (uid === req.user.uid && patch.role !== 'admin') {
          throw new ValidationError('Admins cannot demote their own admin role.', 'SELF_DEMOTE_FORBIDDEN');
        }
      }

      if (body.rateLimitPerDay !== undefined) {
        const limit = Number(body.rateLimitPerDay);
        if (!Number.isInteger(limit) || limit < 0 || limit > 100_000) {
          throw new ValidationError(
            'rateLimitPerDay must be an integer between 0 and 100000.',
            'INVALID_RATE_LIMIT'
          );
        }
        patch.rateLimitPerDay = limit;
      }

      if (body.banned !== undefined) {
        if (typeof body.banned !== 'boolean') {
          throw new ValidationError('banned must be a boolean.', 'INVALID_BANNED');
        }
        if (uid === req.user.uid && body.banned === true) {
          throw new ValidationError('Admins cannot ban their own account.', 'SELF_BAN_FORBIDDEN');
        }
        patch.banned = body.banned;
      }

      if (Object.keys(patch).length === 0) {
        throw new ValidationError(
          'Provide at least one moderation field: role, rateLimitPerDay, or banned.',
          'EMPTY_MODERATION_PATCH'
        );
      }

      const nowIso = new Date().toISOString();
      patch.updatedAt = nowIso;
      const updated = await store.updateUserProfile(uid, patch);

      await store.createAuditLog({
        actorId: req.user.uid,
        action: 'moderate_user',
        targetType: 'userProfile',
        targetId: uid,
        details: patch,
        createdAt: nowIso,
      });

      return res.json({
        ok: true,
        profile: updated,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/models/publish', async (req, res, next) => {
    try {
      const body = req.body || {};
      const version = sanitizeString(body.version, 64);
      if (!version) {
        throw new ValidationError('version is required.', 'INVALID_VERSION');
      }

      const tier = assertEnum(body.tier, VALID_TIERS, 'tier');
      const architecture = sanitizeString(body.architecture, 100);
      if (!architecture) {
        throw new ValidationError('architecture is required.', 'INVALID_ARCHITECTURE');
      }

      const sizeBytes = Number(body.sizeBytes);
      if (!Number.isInteger(sizeBytes) || sizeBytes < 0) {
        throw new ValidationError('sizeBytes must be a non-negative integer.', 'INVALID_SIZE');
      }

      const sha256 = validateSha256Hex(body.sha256, 'sha256');
      const downloadUrl = sanitizeString(body.downloadUrl, 512);
      if (!downloadUrl) {
        throw new ValidationError('downloadUrl is required.', 'INVALID_DOWNLOAD_URL');
      }

      const existingVersions = await store.listModelVersions();
      const tierVersions = existingVersions.filter((v) => v.tier === tier);
      const maxSeq = tierVersions.reduce(
        (acc, v) => Math.max(acc, Number(v.sequenceNumber || 0)),
        0
      );

      let sequenceNumber = maxSeq + 1;
      if (body.sequenceNumber !== undefined) {
        const parsedSeq = Number(body.sequenceNumber);
        if (!Number.isInteger(parsedSeq) || parsedSeq < 1) {
          throw new ValidationError('sequenceNumber must be a positive integer.', 'INVALID_SEQUENCE');
        }
        sequenceNumber = parsedSeq;
      }

      const metrics = {};
      if (body.metrics && typeof body.metrics === 'object') {
        for (const k of ['accuracy', 'auroc', 'ece', 'fpr']) {
          if (body.metrics[k] !== undefined) {
            const val = Number(body.metrics[k]);
            if (Number.isFinite(val)) metrics[k] = val;
          }
        }
      }

      const revokedSubmissionIds = Array.isArray(body.revokedSubmissionIds)
        ? body.revokedSubmissionIds.map((id) => sanitizeString(String(id), 128)).filter(Boolean)
        : Array.from(onlineModel.revokedIds);

      const includedSubmissionCount =
        body.includedSubmissionCount !== undefined && Number.isInteger(Number(body.includedSubmissionCount))
          ? Math.max(0, Number(body.includedSubmissionCount))
          : onlineModel.getStats().sampleCount;

      const nowIso = new Date().toISOString();
      const newModel = await store.createModelVersion({
        version,
        tier,
        sequenceNumber,
        architecture,
        sizeBytes,
        sha256,
        downloadUrl,
        metrics,
        includedSubmissionCount,
        revokedSubmissionIds,
        isActive: true,
        releaseNotes: sanitizeString(body.releaseNotes, 500, ''),
        createdAt: nowIso,
      });

      await store.deactivateModelVersionsForTier(tier, newModel.id);

      await store.createAuditLog({
        actorId: req.user.uid,
        action: 'publish_model',
        targetType: 'modelVersion',
        targetId: newModel.id,
        details: { version, tier, sequenceNumber, sizeBytes },
        createdAt: nowIso,
      });

      return res.status(201).json({
        ok: true,
        modelVersion: normalizeModelManifest(newModel),
      });
    } catch (err) {
      return next(err);
    }
  });

  // Stage 2/3 Automated Consolidation Orchestration & Pre-Train Capacity Planner
  router.get('/consolidation/status', async (_req, res, next) => {
    try {
      const status = await buildConsolidationStatus({
        store,
        onlineModel,
        fetchFn: gcsFetchFn,
        getAccessToken: gcsGetAccessToken,
      });
      return res.json(status);
    } catch (err) {
      return next(err);
    }
  });

  router.post('/consolidation/config', async (req, res, next) => {
    try {
      const body = req.body || {};
      const status = await updateConsolidationConfig({
        store,
        onlineModel,
        patch: {
          threshold: body.threshold,
          autoTriggerEnabled: body.autoTriggerEnabled,
          cooldownHours: body.cooldownHours,
        },
      });

      await store.createAuditLog({
        actorId: req.user.uid,
        action: 'update_consolidation_config',
        targetType: 'consolidation',
        targetId: 'consolidation',
        details: {
          threshold: status.threshold,
          autoTriggerEnabled: status.autoTriggerEnabled,
          cooldownHours: status.cooldownHours,
        },
        createdAt: new Date().toISOString(),
      });

      return res.json(status);
    } catch (err) {
      return next(err);
    }
  });

  router.post('/consolidation/trigger', async (req, res, next) => {
    try {
      const force = Boolean(req.body?.force);
      const result = await triggerConsolidationJob({
        triggeredBy: 'admin',
        force,
        store,
        onlineModel,
        config,
        fetchFn: gcsFetchFn,
        getAccessToken: gcsGetAccessToken,
      });

      await store.createAuditLog({
        actorId: req.user.uid,
        action: 'trigger_consolidation_job',
        targetType: 'consolidation',
        targetId: result.executionName,
        details: {
          force,
          mode: result.mode,
          plannedAction: result.status?.nextPlan?.action || null,
        },
        createdAt: new Date().toISOString(),
      });

      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  const handleReloadModels = async (_req, res, next) => {
    try {
      if (!onnxEngine || typeof onnxEngine.checkAndReloadFromLatestPointer !== 'function') {
        return res.json({
          ok: true,
          checked: false,
          reloaded: false,
          reason: 'onnx_engine_unavailable',
        });
      }

      const reloadResult = await onnxEngine.checkAndReloadFromLatestPointer({
        force: true,
        bucket: config.modelsGcsBucket,
      });

      if (reloadResult.reloaded && reloadResult.latestVersion) {
        const current = await loadConsolidationState(store);
        await saveConsolidationState(store, {
          ...current,
          lastPromotedVersion: reloadResult.latestVersion,
        });
      }

      await store.createAuditLog({
        actorId: _req.user.uid,
        action: 'reload_models_from_latest',
        targetType: 'consolidation',
        targetId: reloadResult.latestVersion || 'latest',
        details: {
          reloaded: Boolean(reloadResult.reloaded),
          latestVersion: reloadResult.latestVersion || null,
        },
        createdAt: new Date().toISOString(),
      });

      return res.json(reloadResult);
    } catch (err) {
      return next(err);
    }
  };

  router.get('/consolidation/reload-models', handleReloadModels);
  router.post('/consolidation/reload-models', handleReloadModels);

  return router;
}
