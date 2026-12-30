import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const ROOT_DIR = path.resolve(__dirname, '..');

function loadFirebaseConfig() {
  const configPath = path.join(ROOT_DIR, 'firebase-applet-config.json');
  const raw = fs.readFileSync(configPath, 'utf8');
  const parsed = JSON.parse(raw);
  if (!parsed.firestoreDatabaseId) {
    throw new Error('firebase-applet-config.json is missing firestoreDatabaseId');
  }
  return parsed;
}

export const FIREBASE_CONFIG = loadFirebaseConfig();

export function parseIntEnv(name, fallback, min = 0, max = 1_000_000) {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number.parseInt(raw, 10);
  if (!Number.isFinite(n) || n < min || n > max) return fallback;
  return n;
}

export function getAdminEmails() {
  const emails = new Set(['androtim2006@gmail.com']);
  const extra = process.env.ADMIN_EMAILS || '';
  for (const part of extra.split(',')) {
    const trimmed = part.trim().toLowerCase();
    if (trimmed) emails.add(trimmed);
  }
  return emails;
}

export function isTestMemoryMode() {
  // Strictly forbidden on Cloud Run (when K_SERVICE is set).
  if (process.env.K_SERVICE) {
    return false;
  }
  return process.env.IMACHECK_TEST_STORE === 'memory';
}

export function getRuntimeConfig() {
  const isCloudRun = Boolean(process.env.K_SERVICE);
  const port = parseIntEnv('PORT', 8080, 0, 65535);
  const host = isCloudRun ? '0.0.0.0' : '127.0.0.1';

  const verifyAiEnabled =
    process.env.GOOGLE_VERIFY_AI_ENABLED === 'true' &&
    Boolean((process.env.GOOGLE_VERIFY_AI_ENDPOINT || '').trim());

  const allowedOrigins = (process.env.ALLOWED_ORIGINS || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);

  return {
    isCloudRun,
    port,
    host,
    serverVersion: '0.1.0',
    firebase: FIREBASE_CONFIG,
    adminEmails: getAdminEmails(),
    allowedOrigins,
    deepCheckAnonDailyLimit: parseIntEnv('DEEP_CHECK_ANON_DAILY_LIMIT', 25, 1, 100000),
    defaultUserDailyLimit: parseIntEnv('DEFAULT_USER_DAILY_LIMIT', 60, 1, 100000),
    defaultContributorDailyLimit: parseIntEnv('DEFAULT_CONTRIBUTOR_DAILY_LIMIT', 100, 1, 100000),
    defaultCoreTrustedDailyLimit: parseIntEnv('DEFAULT_CORE_TRUSTED_DAILY_LIMIT', 250, 1, 100000),
    deepCheckBurstPerMin: parseIntEnv('DEEP_CHECK_BURST_PER_MIN', 30, 1, 10000),
    verifyAiEnabled,
    verifyAiEndpoint: (process.env.GOOGLE_VERIFY_AI_ENDPOINT || '').trim(),
    verifyAiApiKey: (process.env.GOOGLE_VERIFY_AI_API_KEY || '').trim(),
    pythonMlWorkerUrl: (process.env.PYTHON_ML_WORKER_URL || '').trim().replace(/\/+$/, ''),
    pythonMlWorkerToken: (process.env.PYTHON_ML_WORKER_TOKEN || '').trim(),
    maxImageBytes: 10 * 1024 * 1024,
    maxVideoFrames: 12,
    maxVideoPayloadBytes: 25 * 1024 * 1024,
    modelsDir: path.join(ROOT_DIR, 'public', 'models'),
    onnxModelPath: (process.env.ONNX_MODEL_PATH || '').trim(),
    webDistDir: path.join(ROOT_DIR, 'web', 'dist'),
    testMemoryMode: isTestMemoryMode(),
  };
}

export function utcDateString(date = new Date()) {
  return date.toISOString().slice(0, 10);
}

export function utcMonthString(date = new Date()) {
  return date.toISOString().slice(0, 7);
}
