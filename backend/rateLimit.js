import crypto from 'node:crypto';
import { utcDateString } from './config.js';

/**
 * Privacy-preserving rate limiter:
 * - Never stores or logs raw IP addresses; hashes IP with an ephemeral per-process HMAC key.
 * - Tracks per-hashed-IP daily quotas (anonymous) and short burst windows.
 */
export class PrivacyRateLimiter {
  constructor(config) {
    this.config = config;
    this.salt = crypto.randomBytes(32);
    this.dailyByKey = new Map(); // key -> { date: 'YYYY-MM-DD', count: number }
    this.burstByKey = new Map(); // key -> number[] timestamps
  }

  hashClientKey(rawIp) {
    const normalized = String(rawIp || 'unknown').trim();
    return crypto.createHmac('sha256', this.salt).update(normalized).digest('hex').slice(0, 24);
  }

  extractClientIp(req) {
    const forwarded = req.headers['x-forwarded-for'];
    if (typeof forwarded === 'string' && forwarded.length > 0) {
      return forwarded.split(',')[0].trim();
    }
    return req.socket?.remoteAddress || req.ip || 'unknown';
  }

  checkBurst(req) {
    const key = this.hashClientKey(this.extractClientIp(req));
    const now = Date.now();
    const windowMs = 60_000;
    const limit = this.config.deepCheckBurstPerMin;

    const recent = (this.burstByKey.get(key) || []).filter((ts) => now - ts < windowMs);
    if (recent.length >= limit) {
      this.burstByKey.set(key, recent);
      return { allowed: false, retryAfterSec: Math.max(1, Math.ceil((windowMs - (now - recent[0])) / 1000)) };
    }
    recent.push(now);
    this.burstByKey.set(key, recent);
    return { allowed: true };
  }

  consumeAnonDailyQuota(req) {
    const key = this.hashClientKey(this.extractClientIp(req));
    const today = utcDateString();
    const limit = this.config.deepCheckAnonDailyLimit;
    const entry = this.dailyByKey.get(key);

    let count = 0;
    if (entry && entry.date === today) {
      count = entry.count;
    }

    if (count >= limit) {
      return { allowed: false, quotaRemaining: 0, limit };
    }

    const nextCount = count + 1;
    this.dailyByKey.set(key, { date: today, count: nextCount });
    return {
      allowed: true,
      quotaRemaining: Math.max(0, limit - nextCount),
      limit,
    };
  }
}
