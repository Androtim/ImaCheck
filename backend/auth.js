import { getAuth } from 'firebase-admin/auth';
import { getApps, getApp, initializeApp } from 'firebase-admin/app';
import { utcDateString } from './config.js';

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

  const requireAuth = async (req, res, next) => {
    try {
      const token = extractBearerToken(req);
      if (!token) {
        return res.status(401).json({
          ok: false,
          error: 'Authentication required. Provide a valid Firebase ID token in Authorization: Bearer <token>.',
          code: 'AUTH_REQUIRED',
        });
      }
      const user = await verifyIdToken(token);
      if (!user || !user.uid) {
        return res.status(401).json({
          ok: false,
          error: 'Invalid authentication token.',
          code: 'INVALID_TOKEN',
        });
      }
      req.user = user;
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
      const user = await verifyIdToken(token);
      if (!user || !user.uid) {
        return res.status(401).json({
          ok: false,
          error: 'Invalid authentication token.',
          code: 'INVALID_TOKEN',
        });
      }
      req.user = user;
      return next();
    } catch {
      return res.status(401).json({
        ok: false,
        error: 'Authentication token verification failed or token expired.',
        code: 'TOKEN_VERIFICATION_FAILED',
      });
    }
  };

  const requireAdmin = async (req, res, next) => {
    return requireAuth(req, res, async () => {
      try {
        const profile = await ensureUserProfile(store, config, req.user);
        req.profile = profile;
        if (profile.banned) {
          return res.status(403).json({
            ok: false,
            error: 'Account is suspended.',
            code: 'ACCOUNT_BANNED',
          });
        }
        if (profile.role !== 'admin') {
          return res.status(403).json({
            ok: false,
            error: 'Administrator privileges required.',
            code: 'ADMIN_REQUIRED',
          });
        }
        return next();
      } catch (err) {
        return next(err);
      }
    });
  };

  return {
    requireAuth,
    optionalAuth,
    requireAdmin,
  };
}
