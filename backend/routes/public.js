import { Router } from 'express';
import { buildModelsManifestResponse } from '../models.js';
import { runDeepCheckPipeline } from '../forensics.js';
import { ensureUserProfile } from '../auth.js';
import { utcDateString } from '../config.js';
import {
  ValidationError,
  VALID_MEDIA_TYPES,
  VALID_SOURCE_MODES,
  decodeBase64Image,
  sanitizeString,
  validateFeaturesVector,
} from '../validation.js';

export function createPublicRouter({ store, config, onlineModel, rateLimiter, auth }) {
  const router = Router();

  router.get('/health', async (_req, res) => {
    let firestoreConnected = false;
    try {
      firestoreConnected = await store.checkConnection();
    } catch {
      firestoreConnected = false;
    }

    return res.json({
      ok: true,
      service: 'imacheck',
      onlineHeadSamples: onlineModel.getStats().sampleCount,
      verifyAiEnabled: config.verifyAiEnabled,
      firestoreConnected,
    });
  });

  router.get('/models/manifest', async (_req, res, next) => {
    try {
      const manifest = await buildModelsManifestResponse(store, config.serverVersion);
      return res.json(manifest);
    } catch (err) {
      return next(err);
    }
  });

  router.post('/deep-check', auth.optionalAuth, async (req, res, next) => {
    try {
      const body = req.body || {};

      // Privacy guardrail: explicit user consent is mandatory before any cloud Deep Check.
      if (body.consentConfirmed !== true) {
        return res.status(400).json({
          ok: false,
          error:
            'Explicit user consent (consentConfirmed: true) is required before sending media or features to Deep Check.',
          code: 'CONSENT_REQUIRED',
        });
      }

      // Burst protection (using ephemeral hashed IP; never logs raw IP)
      const burst = rateLimiter.checkBurst(req);
      if (!burst.allowed) {
        res.setHeader('Retry-After', String(burst.retryAfterSec));
        return res.status(429).json({
          ok: false,
          error: 'Too many Deep Check requests in a short window. Please retry shortly.',
          code: 'BURST_RATE_LIMIT',
        });
      }

      const hasImage = typeof body.imageBase64 === 'string' && body.imageBase64.trim().length > 0;
      const hasFeatures = body.features !== undefined && body.features !== null;
      if (!hasImage && !hasFeatures) {
        throw new ValidationError(
          'Provide at least one of imageBase64 or a 64-dimensional features array.',
          'MISSING_INPUT'
        );
      }

      // Optional enum validations
      let mediaType = undefined;
      if (body.mediaType !== undefined && body.mediaType !== null && body.mediaType !== '') {
        if (typeof body.mediaType !== 'string' || !VALID_MEDIA_TYPES.has(body.mediaType)) {
          throw new ValidationError('Invalid mediaType.', 'INVALID_MEDIA_TYPE');
        }
        mediaType = body.mediaType;
      }

      if (body.sourceMode !== undefined && body.sourceMode !== null && body.sourceMode !== '') {
        if (typeof body.sourceMode !== 'string' || !VALID_SOURCE_MODES.has(body.sourceMode)) {
          throw new ValidationError('Invalid sourceMode.', 'INVALID_SOURCE_MODE');
        }
      }

      const filename = sanitizeString(body.filename, 180, '');
      const validatedFeatures = hasFeatures ? validateFeaturesVector(body.features, 'features') : null;

      // Ephemeral RAM-only decoding (never written to disk or DB)
      let imageBytes = null;
      if (hasImage) {
        imageBytes = decodeBase64Image(body.imageBase64, config.maxImageBytes);
      }

      // Enforce per-user or per-hashed-IP daily quota
      let quotaRemaining = 0;
      if (req.user) {
        const profile = await ensureUserProfile(store, config, req.user);
        if (profile.banned) {
          return res.status(403).json({
            ok: false,
            error: 'This account is suspended from Deep Check.',
            code: 'ACCOUNT_BANNED',
          });
        }

        const today = utcDateString();
        const usedToday = profile.quotaResetDate === today ? Number(profile.dailyQuotaUsed || 0) : 0;
        const limit = Number(profile.rateLimitPerDay ?? config.defaultUserDailyLimit);

        if (usedToday >= limit) {
          return res.status(429).json({
            ok: false,
            error: 'Daily Deep Check quota reached for this account. Try again after UTC midnight or use local-first mode.',
            code: 'DAILY_QUOTA_EXCEEDED',
            quotaRemaining: 0,
          });
        }

        const nextUsed = usedToday + 1;
        await store.updateUserProfile(req.user.uid, {
          dailyQuotaUsed: nextUsed,
          quotaResetDate: today,
          updatedAt: new Date().toISOString(),
        });
        quotaRemaining = Math.max(0, limit - nextUsed);
      } else {
        const anonQuota = rateLimiter.consumeAnonDailyQuota(req);
        if (!anonQuota.allowed) {
          return res.status(429).json({
            ok: false,
            error:
              'Daily anonymous Deep Check quota reached. Sign in for higher quota, self-host your own server, or continue offline in local-first mode.',
            code: 'DAILY_QUOTA_EXCEEDED',
            quotaRemaining: 0,
          });
        }
        quotaRemaining = anonQuota.quotaRemaining;
      }

      const result = await runDeepCheckPipeline({
        config,
        onlineModel,
        imageBytes,
        imageBase64: hasImage ? body.imageBase64 : undefined,
        features: validatedFeatures,
        filename,
        mediaType,
        localMl: body.localMl,
      });

      // Explicitly drop reference to RAM buffer immediately after inference
      imageBytes = null;

      return res.json({
        ok: true,
        provenance: result.provenance,
        ml: result.ml,
        synthId: result.synthId,
        onlineAdjustment: result.onlineAdjustment,
        verdict: result.verdict,
        quotaRemaining,
        latencyMs: result.latencyMs,
      });
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
