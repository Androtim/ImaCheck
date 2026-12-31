import { Router } from 'express';
import { parseProvenance } from '@imacheck/core';
import { buildModelsManifestResponse } from '../models.js';
import { runDeepCheckPipeline, runVideoDeepCheckPipeline } from '../forensics.js';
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

function sanitizeContainerProvenance(raw) {
  if (!raw || typeof raw !== 'object') return undefined;
  return {
    format: typeof raw.format === 'string' ? raw.format : 'unknown',
    hasC2pa: Boolean(raw.hasC2pa),
    hasVerifiedAiProvenance: Boolean(raw.hasVerifiedAiProvenance),
    hasStrongAiMetadata: Boolean(raw.hasStrongAiMetadata),
    c2paClaims: Array.isArray(raw.c2paClaims) ? raw.c2paClaims.slice(0, 20).map((s) => sanitizeString(String(s), 256)) : [],
    generators: Array.isArray(raw.generators) ? raw.generators.slice(0, 20).map((s) => sanitizeString(String(s), 128)) : [],
    cameraHints: Array.isArray(raw.cameraHints) ? raw.cameraHints.slice(0, 20).map((s) => sanitizeString(String(s), 128)) : [],
    pngTextEntries: {},
    signals: Array.isArray(raw.signals) ? raw.signals.slice(0, 30) : [],
    summary: sanitizeString(raw.summary, 500, 'Container provenance supplied by client.'),
  };
}

async function enforceDeepCheckQuota({ req, res, store, config, rateLimiter }) {
  const burst = rateLimiter.checkBurst(req);
  if (!burst.allowed) {
    res.setHeader('Retry-After', String(burst.retryAfterSec));
    res.status(429).json({
      ok: false,
      error: 'Too many Deep Check requests in a short window. Please retry shortly.',
      code: 'BURST_RATE_LIMIT',
    });
    return { allowed: false };
  }

  if (req.user) {
    const profile = await ensureUserProfile(store, config, req.user);
    if (profile.banned) {
      res.status(403).json({
        ok: false,
        error: 'This account is suspended from Deep Check.',
        code: 'ACCOUNT_BANNED',
      });
      return { allowed: false };
    }

    const today = utcDateString();
    const usedToday = profile.quotaResetDate === today ? Number(profile.dailyQuotaUsed || 0) : 0;
    const limit = Number(profile.rateLimitPerDay ?? config.defaultUserDailyLimit);

    if (usedToday >= limit) {
      res.status(429).json({
        ok: false,
        error:
          'Daily Deep Check quota reached for this account. Try again after UTC midnight or use local-first mode.',
        code: 'DAILY_QUOTA_EXCEEDED',
        quotaRemaining: 0,
      });
      return { allowed: false };
    }

    const nextUsed = usedToday + 1;
    await store.updateUserProfile(req.user.uid, {
      dailyQuotaUsed: nextUsed,
      quotaResetDate: today,
      updatedAt: new Date().toISOString(),
    });
    return { allowed: true, quotaRemaining: Math.max(0, limit - nextUsed) };
  }

  const anonQuota = rateLimiter.consumeAnonDailyQuota(req);
  if (!anonQuota.allowed) {
    res.status(429).json({
      ok: false,
      error:
        'Daily anonymous Deep Check quota reached. Sign in for higher quota, self-host your own server, or continue offline in local-first mode.',
      code: 'DAILY_QUOTA_EXCEEDED',
      quotaRemaining: 0,
    });
    return { allowed: false };
  }
  return { allowed: true, quotaRemaining: anonQuota.quotaRemaining };
}

const GITHUB_REPO_URL = 'https://github.com/Androtim/ImaCheck';
const GITHUB_RELEASES_URL = `${GITHUB_REPO_URL}/releases`;
const GITHUB_RELEASES_API_URL = 'https://api.github.com/repos/Androtim/ImaCheck/releases?per_page=15';
const RELEASES_CACHE_TTL_MS = 300_000;
const RELEASES_FETCH_TIMEOUT_MS = 5_000;

function emptyReleasesPayload() {
  return {
    repoUrl: GITHUB_REPO_URL,
    releasesUrl: GITHUB_RELEASES_URL,
    stable: null,
    beta: null,
    recommended: null,
  };
}

function normalizeGitHubRelease(rel) {
  if (!rel || typeof rel !== 'object') return null;
  const tag = typeof rel.tag_name === 'string' ? rel.tag_name : '';
  const assetsList = Array.isArray(rel.assets) ? rel.assets : [];

  let androidApk = null;
  let chromeZip = null;
  let firefoxZip = null;

  for (const asset of assetsList) {
    if (!asset || typeof asset.name !== 'string' || typeof asset.browser_download_url !== 'string') {
      continue;
    }
    const lower = asset.name.toLowerCase();
    const normalized = {
      name: asset.name,
      url: asset.browser_download_url,
      size: Number.isFinite(Number(asset.size)) ? Number(asset.size) : 0,
    };
    if (!androidApk && lower.endsWith('.apk')) {
      androidApk = normalized;
    } else if (!chromeZip && lower.endsWith('-chrome.zip')) {
      chromeZip = normalized;
    } else if (!firefoxZip && lower.endsWith('-firefox.zip')) {
      firefoxZip = normalized;
    }
  }

  return {
    tag,
    version: tag.replace(/^v/i, ''),
    publishedAt: rel.published_at || rel.created_at || null,
    releaseUrl: typeof rel.html_url === 'string' && rel.html_url ? rel.html_url : GITHUB_RELEASES_URL,
    prerelease: Boolean(rel.prerelease),
    assets: {
      androidApk,
      chromeZip,
      firefoxZip,
    },
  };
}

export function createPublicRouter({
  store,
  config,
  onlineModel,
  onnxEngine,
  rateLimiter,
  auth,
  releasesFetchFn = fetch,
}) {
  const router = Router();
  let releasesCache = null; // { payload, expiresAt }
  let releasesInFlight = null;

  router.get('/health', async (req, res) => {
    if (
      onnxEngine &&
      (req.query?.warmup === '1' || req.query?.warmup === 'true')
    ) {
      if (config.modelsGcsBucket && typeof onnxEngine.checkAndReloadFromLatestPointer === 'function') {
        await onnxEngine.checkAndReloadFromLatestPointer({ force: false }).catch(() => {});
      }
      if (typeof onnxEngine.waitForTeacherReady === 'function') {
        await onnxEngine.waitForTeacherReady(25000);
      }
    }

    let firestoreConnected = false;
    try {
      firestoreConnected = await store.checkConnection();
    } catch {
      firestoreConnected = false;
    }

    const onnxStatus = onnxEngine
      ? onnxEngine.getStatus()
      : {
          onnxLoaded: false,
          onnxModelVersion: null,
          teacherLoaded: false,
          teacherModelVersion: null,
          teacherInputSize: null,
          teacherStatus: 'disabled',
        };

    return res.json({
      ok: true,
      service: 'imacheck',
      onlineHeadSamples: onlineModel.getStats().sampleCount,
      verifyAiEnabled: config.verifyAiEnabled,
      firestoreConnected,
      onnxLoaded: onnxStatus.onnxLoaded,
      onnxModelVersion: onnxStatus.onnxModelVersion,
      teacherLoaded: Boolean(onnxStatus.teacherLoaded),
      teacherModelVersion: onnxStatus.teacherModelVersion ?? null,
      teacherInputSize: onnxStatus.teacherInputSize ?? null,
      teacherStatus: onnxStatus.teacherStatus || 'disabled',
    });
  });

  router.get('/models/manifest', async (_req, res, next) => {
    try {
      const manifest = await buildModelsManifestResponse(
        store,
        config.serverVersion,
        config.modelsDir
      );
      return res.json(manifest);
    } catch (err) {
      return next(err);
    }
  });

  router.get('/releases/latest', async (_req, res) => {
    const now = Date.now();
    if (releasesCache && releasesCache.expiresAt > now) {
      res.setHeader('Cache-Control', 'public, max-age=300');
      return res.json(releasesCache.payload);
    }

    if (!releasesInFlight) {
      releasesInFlight = (async () => {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), RELEASES_FETCH_TIMEOUT_MS);
        try {
          const resp = await releasesFetchFn(GITHUB_RELEASES_API_URL, {
            method: 'GET',
            headers: {
              Accept: 'application/vnd.github+json',
              'User-Agent': 'ImaCheck-Server',
            },
            signal: controller.signal,
          });
          if (!resp.ok) {
            return { ok: false, payload: emptyReleasesPayload() };
          }
          const rawList = await resp.json();
          if (!Array.isArray(rawList)) {
            return { ok: false, payload: emptyReleasesPayload() };
          }

          const published = rawList.filter((r) => r && !r.draft);
          const stableRaw = published.find((r) => !r.prerelease) || null;
          const betaRaw = published.find((r) => Boolean(r.prerelease)) || null;

          const stable = stableRaw ? normalizeGitHubRelease(stableRaw) : null;
          const beta = betaRaw ? normalizeGitHubRelease(betaRaw) : null;

          const payload = {
            repoUrl: GITHUB_REPO_URL,
            releasesUrl: GITHUB_RELEASES_URL,
            stable,
            beta,
            recommended: stable || beta || null,
          };

          releasesCache = {
            payload,
            expiresAt: Date.now() + RELEASES_CACHE_TTL_MS,
          };
          return { ok: true, payload };
        } catch {
          return { ok: false, payload: emptyReleasesPayload() };
        } finally {
          clearTimeout(timer);
          releasesInFlight = null;
        }
      })();
    }

    const result = await releasesInFlight;
    if (result.ok) {
      res.setHeader('Cache-Control', 'public, max-age=300');
    }
    return res.status(200).json(result.payload);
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

      const hasImage = typeof body.imageBase64 === 'string' && body.imageBase64.trim().length > 0;
      const hasFeatures = body.features !== undefined && body.features !== null;
      if (!hasImage && !hasFeatures) {
        throw new ValidationError(
          'Provide at least one of imageBase64 or a 64-dimensional features array.',
          'MISSING_INPUT'
        );
      }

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

      const quota = await enforceDeepCheckQuota({ req, res, store, config, rateLimiter });
      if (!quota.allowed) return;

      const result = await runDeepCheckPipeline({
        config,
        onlineModel,
        onnxEngine,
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
        quotaRemaining: quota.quotaRemaining,
        latencyMs: result.latencyMs,
      });
    } catch (err) {
      return next(err);
    }
  });

  router.post('/deep-check-video', auth.optionalAuth, async (req, res, next) => {
    try {
      const contentLength = Number(req.headers['content-length'] || 0);
      if (Number.isFinite(contentLength) && contentLength > config.maxVideoPayloadBytes) {
        return res.status(413).json({
          ok: false,
          error: 'Video Deep Check payload exceeds the 25 MB limit.',
          code: 'PAYLOAD_TOO_LARGE',
        });
      }

      const body = req.body || {};

      if (body.consentConfirmed !== true) {
        return res.status(400).json({
          ok: false,
          error:
            'Explicit user consent (consentConfirmed: true) is required before sending video keyframes to Deep Check.',
          code: 'CONSENT_REQUIRED',
        });
      }

      if (!Array.isArray(body.frames) || body.frames.length < 1 || body.frames.length > config.maxVideoFrames) {
        throw new ValidationError(
          `frames must be an array containing between 1 and ${config.maxVideoFrames} sampled keyframes.`,
          'INVALID_FRAMES'
        );
      }

      const filename = sanitizeString(body.filename, 180, '');

      // Optional container provenance (object or base64 container header bytes)
      let containerProvenance = sanitizeContainerProvenance(body.containerProvenance);
      if (!containerProvenance && typeof body.containerBase64 === 'string' && body.containerBase64.trim().length > 0) {
        const containerBytes = decodeBase64Image(body.containerBase64, 2 * 1024 * 1024);
        containerProvenance = parseProvenance(containerBytes);
      }

      const parsedFrames = [];
      let totalDecodedBytes = 0;

      for (let i = 0; i < body.frames.length; i++) {
        const rawFrame = body.frames[i];
        if (!rawFrame || typeof rawFrame !== 'object') {
          throw new ValidationError(`frames[${i}] must be an object.`, 'INVALID_FRAME');
        }

        const frameIndex = rawFrame.frameIndex !== undefined ? Number(rawFrame.frameIndex) : i;
        if (!Number.isInteger(frameIndex) || frameIndex < 0) {
          throw new ValidationError(`frames[${i}].frameIndex must be a non-negative integer.`, 'INVALID_FRAME');
        }

        const timestampSec = Number(rawFrame.timestampSec);
        if (!Number.isFinite(timestampSec) || timestampSec < 0) {
          throw new ValidationError(`frames[${i}].timestampSec must be a non-negative number.`, 'INVALID_FRAME');
        }

        const hasImage = typeof rawFrame.imageBase64 === 'string' && rawFrame.imageBase64.trim().length > 0;
        const hasFeatures = rawFrame.features !== undefined && rawFrame.features !== null;
        if (!hasImage && !hasFeatures) {
          throw new ValidationError(
            `frames[${i}] must include imageBase64 or a 64-dimensional features array.`,
            'MISSING_FRAME_INPUT'
          );
        }

        let mediaType = undefined;
        if (rawFrame.mediaType !== undefined && rawFrame.mediaType !== null && rawFrame.mediaType !== '') {
          if (typeof rawFrame.mediaType !== 'string' || !VALID_MEDIA_TYPES.has(rawFrame.mediaType)) {
            throw new ValidationError(`frames[${i}].mediaType is invalid.`, 'INVALID_MEDIA_TYPE');
          }
          mediaType = rawFrame.mediaType;
        }

        const validatedFeatures = hasFeatures
          ? validateFeaturesVector(rawFrame.features, `frames[${i}].features`)
          : null;

        let imageBytes = null;
        if (hasImage) {
          imageBytes = decodeBase64Image(rawFrame.imageBase64, config.maxImageBytes);
          totalDecodedBytes += imageBytes.byteLength;
          if (totalDecodedBytes > config.maxVideoPayloadBytes) {
            const err = new ValidationError(
              'Combined video keyframe payloads exceed the 25 MB limit.',
              'PAYLOAD_TOO_LARGE'
            );
            err.statusCode = 413;
            throw err;
          }
        }

        parsedFrames.push({
          frameIndex,
          timestampSec,
          imageBytes,
          imageBase64: hasImage ? rawFrame.imageBase64 : undefined,
          features: validatedFeatures,
          mediaType,
          localMl: rawFrame.localMl,
        });
      }

      const quota = await enforceDeepCheckQuota({ req, res, store, config, rateLimiter });
      if (!quota.allowed) return;

      const result = await runVideoDeepCheckPipeline({
        config,
        onlineModel,
        onnxEngine,
        frames: parsedFrames,
        filename,
        containerProvenance,
      });

      return res.json({
        ok: true,
        video: result.video,
        synthId: result.synthId,
        quotaRemaining: quota.quotaRemaining,
        latencyMs: result.latencyMs,
      });
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
