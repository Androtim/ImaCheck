import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { GoogleAuth } from 'google-auth-library';

const BUCKET_RE = /^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$/;
const GCS_RW_SCOPE = 'https://www.googleapis.com/auth/devstorage.read_write';

let sharedAuth = null;

/**
 * Parses a gs://bucket/path/to/object URI into { bucket, objectPath }.
 * Returns null for invalid URIs or traversal segments.
 */
export function parseGsUri(uri) {
  if (typeof uri !== 'string') return null;
  const trimmed = uri.trim();
  if (!trimmed.startsWith('gs://')) return null;

  const rest = trimmed.slice('gs://'.length);
  const slashIdx = rest.indexOf('/');
  if (slashIdx <= 0) return null;

  const bucket = rest.slice(0, slashIdx);
  const objectPath = rest.slice(slashIdx + 1).replace(/^\/+/, '');
  if (!BUCKET_RE.test(bucket) || !objectPath) return null;

  const segments = objectPath.split('/');
  if (segments.some((s) => s === '' || s === '.' || s === '..')) return null;

  return { bucket, objectPath };
}

export function buildGcsMediaUrl(bucket, objectPath) {
  return `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(bucket)}/o/${encodeURIComponent(objectPath)}?alt=media`;
}

export function buildGcsUploadUrl(bucket, objectPath) {
  return `https://storage.googleapis.com/upload/storage/v1/b/${encodeURIComponent(bucket)}/o?uploadType=media&name=${encodeURIComponent(objectPath)}`;
}

export function buildGcsObjectUrl(bucket, objectPath) {
  return `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(bucket)}/o/${encodeURIComponent(objectPath)}`;
}

export async function getGcsAccessToken() {
  if (!sharedAuth) {
    sharedAuth = new GoogleAuth({ scopes: [GCS_RW_SCOPE] });
  }
  const token = await sharedAuth.getAccessToken();
  return typeof token === 'string' ? token : token?.token || null;
}

/**
 * Fetches a GCS object over HTTPS using Application Default Credentials (ADC).
 */
export async function fetchGcsObject(
  gsUri,
  { fetchFn = fetch, getAccessToken = getGcsAccessToken, signal } = {}
) {
  const parsed = parseGsUri(gsUri);
  if (!parsed) {
    throw new Error('Invalid GCS URI');
  }

  const url = buildGcsMediaUrl(parsed.bucket, parsed.objectPath);
  const headers = {};

  if (typeof getAccessToken === 'function') {
    try {
      const token = await getAccessToken();
      if (token) {
        headers.Authorization = `Bearer ${token}`;
      }
    } catch {
      // Fall through without auth header (allows public buckets if ADC is absent)
    }
  }

  return await fetchFn(url, {
    method: 'GET',
    headers,
    signal,
  });
}

/**
 * Uploads a buffer to GCS via the JSON simple media upload endpoint using ADC.
 */
export async function uploadGcsObject(
  gsUri,
  buffer,
  contentType = 'application/octet-stream',
  { fetchFn = fetch, getAccessToken = getGcsAccessToken, signal } = {}
) {
  const parsed = parseGsUri(gsUri);
  if (!parsed) {
    throw new Error('Invalid GCS URI');
  }

  const url = buildGcsUploadUrl(parsed.bucket, parsed.objectPath);
  const headers = {
    'Content-Type': contentType,
  };

  if (typeof getAccessToken === 'function') {
    const token = await getAccessToken();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
  }

  const resp = await fetchFn(url, {
    method: 'POST',
    headers,
    body: buffer,
    signal,
  });

  if (!resp.ok) {
    throw new Error(`GCS upload failed with HTTP ${resp.status}`);
  }
  return { ok: true, gsUri, status: resp.status };
}

/**
 * Deletes an object from GCS via ADC, cleanly ignoring HTTP 404 (already deleted).
 */
export async function deleteGcsObject(
  gsUri,
  { fetchFn = fetch, getAccessToken = getGcsAccessToken, signal } = {}
) {
  const parsed = parseGsUri(gsUri);
  if (!parsed) {
    return { ok: false, ignored: true };
  }

  const url = buildGcsObjectUrl(parsed.bucket, parsed.objectPath);
  const headers = {};

  if (typeof getAccessToken === 'function') {
    try {
      const token = await getAccessToken();
      if (token) {
        headers.Authorization = `Bearer ${token}`;
      }
    } catch {
      // ignore
    }
  }

  const resp = await fetchFn(url, {
    method: 'DELETE',
    headers,
    signal,
  });

  if (resp.status === 404) {
    return { ok: true, notFound: true };
  }
  if (!resp.ok) {
    throw new Error(`GCS delete failed with HTTP ${resp.status}`);
  }
  return { ok: true, status: resp.status };
}

/**
 * Streams a GCS object directly to disk via an atomic temp file rename
 * so multi-100MB teacher ONNX weights never buffer wholly in RAM.
 */
export async function downloadGcsFileAtomic(
  gsUri,
  destPath,
  { fetchFn = fetch, getAccessToken = getGcsAccessToken, signal } = {}
) {
  const resp = await fetchGcsObject(gsUri, { fetchFn, getAccessToken, signal });
  if (!resp.ok) {
    throw new Error(`GCS download failed with HTTP ${resp.status}`);
  }

  const dir = path.dirname(destPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${destPath}.tmp.${process.pid}.${Date.now()}`;

  try {
    if (resp.body) {
      const readable = Readable.fromWeb(resp.body);
      const writable = fs.createWriteStream(tmpPath);
      await pipeline(readable, writable);
    } else {
      const buf = Buffer.from(await resp.arrayBuffer());
      fs.writeFileSync(tmpPath, buf);
    }
    fs.renameSync(tmpPath, destPath);
    return destPath;
  } catch (err) {
    try {
      if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch {
      // ignore cleanup errors
    }
    throw err;
  }
}
