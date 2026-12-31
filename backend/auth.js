import crypto from 'node:crypto';
import { getAuth } from 'firebase-admin/auth';
import { getApps, getApp, initializeApp } from 'firebase-admin/app';
import { utcDateString } from './config.js';

export const DEVICE_TOKEN_PREFIX = 'imk_';

export function generateDeviceToken() {
  return `${DEVICE_TOKEN_PREFIX}${crypto.randomBytes(32).toString('base64url')}`;
}

export function hashDeviceToken(token) {
  return crypto.createHash('sha256').update(String(token)).digest('hex');
}

export function createFirebaseTokenVerifier(firebaseConfig) {
  return async function verifyFirebaseIdToken(idToken) {
    const app =
      getApps().length > 0
        ? getApp()
        : initializeApp({ projectId: firebaseConfig.projectId });
    const decoded = await getAuth(app).verifyIdToken(idToken);
    return {
      uid: decoded.uid,
      email: (decoded.email || '').toLowerCase(),
      displayName: decoded.name || '',
      emailVerified: Boolean(decoded.email_verified),
    };
  };
}

function extractBearerToken(req) {
  const header = req.headers.authorization;
  if (typeof header !== 'string') return null;
  const match = header.match(/^Bearer\s+(.+)$/i);
  if (!match) return null;
  const token = match[1].trim();
  return token.length > 0 ? token : null;
}

export async function ensureUserProfile(store, config, authUser) {
  const nowIso = new Date().toISOString();
  const today = utcDateString();
  const email = (authUser.email || '').toLowerCase();
  const isConfiguredAdmin = Boolean(email) && config.adminEmails.has(email);

  const existing = await store.getUserProfile(authUser.uid);
  if (existing) {
    const patch = {};
    if (existing.quotaResetDate !== today) {
      patch.quotaResetDate = today;
      patch.dailyQuotaUsed = 0;
    }
    if (isConfiguredAdmin && existing.role !== 'admin') {
      patch.role = 'admin';
      patch.rateLimitPerDay = Math.max(existing.rateLimitPerDay || 0, 1000);
    }
    if (email && existing.email !== email) {
      patch.email = email;
    }
    if (authUser.displayName && !existing.displayName) {
      patch.displayName = authUser.displayName.slice(0, 100);
    }
    if (Object.keys(patch).length > 0) {
      patch.updatedAt = nowIso;
      return await store.updateUserProfile(authUser.uid, patch);
    }
    return existing;
  }

  const role = isConfiguredAdmin ? 'admin' : 'user';
  const defaultLimit =
    role === 'admin' ? 1000 : config.defaultUserDailyLimit;

  const newProfile = {
    ownerId: authUser.uid,
    email: email || `${authUser.uid}@users.imacheck.local`,
    displayName: (authUser.displayName || (email ? email.split('@')[0] : 'ImaCheck User')).slice(0, 100),
    role,
    dailyQuotaUsed: 0,
    quotaResetDate: today,
    rateLimitPerDay: defaultLimit,
    banned: false,
    createdAt: nowIso,
    updatedAt: nowIso,
  };

  return await store.setUserProfile(authUser.uid, newProfile);
}

export function createAuthMiddleware({ store, config, tokenVerifier }) {
  const verifyIdToken = tokenVerifier || createFirebaseTokenVerifier(config.firebase);

  async function authenticateBearer(token) {
    if (token.startsWith(DEVICE_TOKEN_PREFIX)) {
      if (token.length < 20 || token.length > 128) {
        return {
          ok: false,
          status: 401,
          code: 'INVALID_DEVICE_TOKEN',
          error: 'Invalid or revoked device token.',
        };
      }

      const tokenHash = hashDeviceToken(token);
      const record = await store.getDeviceToken(tokenHash);
      if (!record || record.revoked || !record.uid) {
        return {
          ok: false,
          status: 401,
          code: 'INVALID_DEVICE_TOKEN',
          error: 'Invalid or revoked device token.',
        };
      }

      // Always load live user profile so role changes, bans, rate limits, and admin bootstrap apply immediately
      const profile = await ensureUserProfile(store, config, {
        uid: record.uid,
        email: (record.email || '').toLowerCase(),
        displayName: '',
        emailVerified: true,
      });

      if (profile.banned) {
        return {
          ok: false,
          status: 403,
          code: 'ACCOUNT_BANNED',
          error: 'Account is suspended.',
        };
      }

      // Update lastUsedAt asynchronously without blocking request latency
      void store.touchDeviceToken(tokenHash, new Date().toISOString()).catch(() => {});

      return {
        ok: true,
        user: {
          uid: record.uid,
          email: (profile.email || record.email || '').toLowerCase(),
          displayName: profile.displayName || '',
          emailVerified: true,
          authMethod: 'device_token',
        },
        profile,
      };
    }

    const user = await verifyIdToken(token);
    if (!user || !user.uid) {
      return {
        ok: false,
        status: 401,
        code: 'INVALID_TOKEN',
        error: 'Invalid authentication token.',
      };
    }
    return { ok: true, user, profile: null };
  }

  const requireAuth = async (req, res, next) => {
    try {
      const token = extractBearerToken(req);
      if (!token) {
        return res.status(401).json({
          ok: false,
          error: 'Authentication required. Provide a valid Firebase ID token or personal device token in Authorization: Bearer <token>.',
          code: 'AUTH_REQUIRED',
        });
      }
      const result = await authenticateBearer(token);
      if (!result.ok) {
        return res.status(result.status).json({
          ok: false,
          error: result.error,
          code: result.code,
        });
      }
      req.user = result.user;
      if (result.profile) req.profile = result.profile;
      return next();
    } catch {
      return res.status(401).json({
        ok: false,
        error: 'Authentication token verification failed or token expired.',
        code: 'TOKEN_VERIFICATION_FAILED',
      });
    }
  };

  const optionalAuth = async (req, res, next) => {
    const token = extractBearerToken(req);
    if (!token) {
      req.user = null;
      return next();
    }
    try {
      const result = await authenticateBearer(token);
      if (!result.ok) {
        return res.status(result.status).json({
          ok: false,
          error: result.error,
          code: result.code,
        });
      }
      req.user = result.user;
      if (result.profile) req.profile = result.profile;
      return next();
    } catch {
      return res.status(401).json({
        ok: false,
        error: 'Authentication token verification failed or token expired.',
        code: 'TOKEN_VERIFICATION_FAILED',
      });
    }
  };

  const requireRole = (requiredRole) => async (req, res, next) => {
    try {
      const profile = req.profile || (await ensureUserProfile(store, config, req.user));
      req.profile = profile;
      if (profile.banned) {
        return res.status(403).json({
          ok: false,
          error: 'Account is suspended.',
          code: 'ACCOUNT_BANNED',
        });
      }
      if (profile.role !== requiredRole) {
        return res.status(403).json({
          ok: false,
          error: requiredRole === 'admin' ? 'Administrator privileges required.' : `${requiredRole} role required.`,
          code: requiredRole === 'admin' ? 'ADMIN_REQUIRED' : 'ROLE_REQUIRED',
        });
      }
      return next();
    } catch (err) {
      return next(err);
    }
  };

  const requireAdmin = async (req, res, next) => {
    return requireAuth(req, res, () => requireRole('admin')(req, res, next));
  };

  return {
    requireAuth,
    optionalAuth,
    requireRole,
    requireAdmin,
  };
}
