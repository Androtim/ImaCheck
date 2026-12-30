import crypto from 'node:crypto';
import { LIGHTWEIGHT_FEATURE_DIM } from '@imacheck/core';

export const VALID_LABELS = new Set(['ai', 'real']);
export const VALID_MEDIA_TYPES = new Set([
  'photo',
  'screenshot_ui',
  'meme_text',
  'art_3d_game',
  'photo_of_screen',
]);
export const VALID_SOURCE_MODES = new Set(['upload', 'camera', 'extension', 'overlay']);
export const VALID_ROLES = new Set(['user', 'contributor', 'core_trusted', 'admin']);
export const VALID_TIERS = new Set(['lite', 'standard', 'teacher']);
export const VALID_VERDICTS = new Set(['VERIFIED_AI', 'LIKELY_AI', 'UNCERTAIN', 'LIKELY_REAL']);

export class ValidationError extends Error {
  constructor(message, code = 'VALIDATION_ERROR') {
    super(message);
    this.name = 'ValidationError';
    this.statusCode = 400;
    this.code = code;
  }
}

export function sanitizeString(value, maxLength = 256, fallback = '') {
  if (typeof value !== 'string') return fallback;
  const trimmed = value.trim();
  if (trimmed.length > maxLength) {
    return trimmed.slice(0, maxLength);
  }
  return trimmed;
}

export function assertEnum(value, allowedSet, fieldName) {
  if (typeof value !== 'string' || !allowedSet.has(value)) {
    throw new ValidationError(
      `Invalid ${fieldName}. Expected one of: ${Array.from(allowedSet).join(', ')}.`,
      'INVALID_ENUM'
    );
  }
  return value;
}

export function validateFeaturesVector(features, fieldName = 'features') {
  if (!Array.isArray(features) || features.length !== LIGHTWEIGHT_FEATURE_DIM) {
    throw new ValidationError(
      `${fieldName} must be an array of exactly ${LIGHTWEIGHT_FEATURE_DIM} finite numbers.`,
      'INVALID_FEATURES'
    );
  }
  const out = new Array(LIGHTWEIGHT_FEATURE_DIM);
  for (let i = 0; i < LIGHTWEIGHT_FEATURE_DIM; i++) {
    const v = Number(features[i]);
    if (!Number.isFinite(v) || Math.abs(v) > 1e6) {
      throw new ValidationError(
        `${fieldName}[${i}] must be a finite number within [-1e6, 1e6].`,
        'INVALID_FEATURES'
      );
    }
    out[i] = v;
  }
  return out;
}

/**
 * Decodes a base64 string (with optional data:image/...;base64, prefix) into a Uint8Array
 * strictly in RAM, enforcing the byte limit before allocation.
 */
export function decodeBase64Image(imageBase64, maxBytes = 10 * 1024 * 1024) {
  if (typeof imageBase64 !== 'string' || imageBase64.trim().length === 0) {
    throw new ValidationError('imageBase64 must be a non-empty string.', 'INVALID_IMAGE');
  }

  let payload = imageBase64.trim();
  const dataUrlMatch = payload.match(/^data:image\/[a-zA-Z0-9.+-]+;base64,(.+)$/s);
  if (dataUrlMatch) {
    payload = dataUrlMatch[1];
  }

  // Strip whitespace inside base64
  payload = payload.replace(/\s+/g, '');

  // Check approximate decoded size before allocating Buffer
  const approxDecodedBytes = Math.ceil((payload.length * 3) / 4);
  if (approxDecodedBytes > maxBytes + 64) {
    const err = new ValidationError(
      `Image exceeds maximum allowed size of ${Math.round(maxBytes / (1024 * 1024))} MB.`,
      'IMAGE_TOO_LARGE'
    );
    err.statusCode = 413;
    throw err;
  }

  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(payload) || payload.length % 4 === 1) {
    throw new ValidationError('imageBase64 is not valid base64 data.', 'INVALID_IMAGE');
  }

  const buf = Buffer.from(payload, 'base64');
  if (buf.byteLength === 0) {
    throw new ValidationError('Decoded image payload is empty.', 'INVALID_IMAGE');
  }
  if (buf.byteLength > maxBytes) {
    const err = new ValidationError(
      `Image exceeds maximum allowed size of ${Math.round(maxBytes / (1024 * 1024))} MB.`,
      'IMAGE_TOO_LARGE'
    );
    err.statusCode = 413;
    throw err;
  }

  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

export function sha256Hex(data) {
  return crypto.createHash('sha256').update(data).digest('hex');
}

export function validateTopicTags(tags) {
  if (tags === undefined || tags === null) return [];
  if (!Array.isArray(tags)) {
    throw new ValidationError('topicTags must be an array of strings.', 'INVALID_TOPIC_TAGS');
  }
  return tags
    .slice(0, 12)
    .map((t) => sanitizeString(String(t ?? ''), 48))
    .filter(Boolean);
}

export function validateThumbnailDataUrl(value) {
  if (value === undefined || value === null || value === '') return '';
  if (typeof value !== 'string') {
    throw new ValidationError('thumbnailDataUrl must be a string.', 'INVALID_THUMBNAIL');
  }
  const trimmed = value.trim();
  if (trimmed.length > 100_000) {
    throw new ValidationError('thumbnailDataUrl exceeds 100,000 character limit.', 'INVALID_THUMBNAIL');
  }
  if (!/^data:image\/(png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=]+$/.test(trimmed)) {
    throw new ValidationError(
      'thumbnailDataUrl must be a valid base64 PNG, JPEG, or WebP data URL.',
      'INVALID_THUMBNAIL'
    );
  }
  return trimmed;
}

export function validateSha256Hex(value, fieldName = 'sha256') {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value.trim())) {
    throw new ValidationError(
      `${fieldName} must be a 64-character lowercase hexadecimal SHA-256 digest.`,
      'INVALID_SHA256'
    );
  }
  return value.trim();
}
