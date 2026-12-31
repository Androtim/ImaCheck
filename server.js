import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pathToFileURL } from 'node:url';
import express from 'express';
import cors from 'cors';
import helmet from 'helmet';

import { getRuntimeConfig } from './backend/config.js';
import { createStore } from './backend/store.js';
import { OnlineModelService } from './backend/onlineModel.js';
import { OnnxInferenceEngine } from './backend/onnxEngine.js';
import { PrivacyRateLimiter } from './backend/rateLimit.js';
import { createAuthMiddleware } from './backend/auth.js';
import { ValidationError } from './backend/validation.js';
import { fetchGcsObject, parseGsUri } from './backend/gcs.js';
import { createPublicRouter } from './backend/routes/public.js';
import { createUserRouter } from './backend/routes/user.js';
import { createAdminRouter } from './backend/routes/admin.js';

const SAFE_MODEL_FILENAME_RE = /^[a-zA-Z0-9._-]+\.(onnx|json)$/;

function isOriginAllowed(origin, allowedOrigins) {
  if (!origin) return true; // Non-browser clients, curl, mobile apps, same-origin
  if (
    origin.startsWith('chrome-extension://') ||
    origin.startsWith('moz-extension://') ||
    origin.startsWith('safari-web-extension://') ||
    origin.startsWith('http://localhost:') ||
    origin.startsWith('http://127.0.0.1:') ||
    origin === 'http://localhost' ||
    origin === 'http://127.0.0.1'
  ) {
    return true;
  }
  if (allowedOrigins.includes('*') || allowedOrigins.includes(origin)) {
    return true;
  }
  if (origin.startsWith('https://')) {
    return true;
  }
  return false;
}

export async function createApp(options = {}) {
  const config = options.config || getRuntimeConfig();
  const store = options.store || createStore(config);
  const onlineModel = options.onlineModel || new OnlineModelService();
  const onnxEngine =
    options.onnxEngine ||
    new OnnxInferenceEngine({
      modelsDir: config.modelsDir,
      modelPath: config.onnxModelPath,
      teacherGcsUri: config.teacherGcsUri,
      teacherLocalPath: config.teacherLocalPath,
      teacherCachePath: config.teacherCachePath,
      teacherInputSize: config.teacherInputSize,
      teacherInputSizeExplicit: config.teacherInputSizeExplicit,
      teacherVersion: config.teacherVersion,
      modelsGcsBucket: config.modelsGcsBucket,
      fetchFn: options.gcsFetchFn,
      getAccessToken: options.gcsGetAccessToken,
    });
  const rateLimiter = options.rateLimiter || new PrivacyRateLimiter(config);

  // Only permit injecting a test tokenVerifier in local test memory mode (never on Cloud Run)
  const tokenVerifier =
    !process.env.K_SERVICE && config.testMemoryMode ? options.tokenVerifier : undefined;

  const auth = createAuthMiddleware({ store, config, tokenVerifier });

  // Hydrate AnalyticOnlineHead from approved/auto_approved Firestore submissions
  // and initialize local ONNX model (Cloud Teacher GCS download runs asynchronously in background).
  await Promise.all([onlineModel.hydrateFromStore(store), onnxEngine.init()]);

  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  app.use(
    helmet({
      contentSecurityPolicy: false,
      crossOriginEmbedderPolicy: false,
      crossOriginOpenerPolicy: { policy: 'same-origin-allow-popups' },
      crossOriginResourcePolicy: { policy: 'cross-origin' },
    })
  );

  app.use(
    cors({
      origin(origin, callback) {
        if (isOriginAllowed(origin, config.allowedOrigins)) {
          return callback(null, true);
        }
        return callback(null, false);
      },
      methods: ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'],
      allowedHeaders: ['Content-Type', 'Authorization', 'X-Requested-With'],
      maxAge: 86400,
    })
  );

  // Allow up to 25 MB JSON payload for multi-keyframe video Deep Check (/api/deep-check-video);
  // single-image endpoints strictly enforce <= 10 MB decoded image bytes.
  app.use(express.json({ limit: '25mb' }));

  // Mount locked API contract routes
  app.use(
    '/api',
    createPublicRouter({
      store,
      config,
      onlineModel,
      onnxEngine,
      rateLimiter,
      auth,
      releasesFetchFn: options.releasesFetchFn,
    })
  );
  app.use(
    '/api',
    createUserRouter({
      store,
      config,
      onlineModel,
      auth,
      gcsFetchFn: options.gcsFetchFn,
      gcsGetAccessToken: options.gcsGetAccessToken,
    })
  );
  app.use(
    '/api/admin',
    createAdminRouter({
      store,
      config,
      onlineModel,
      onnxEngine,
      auth,
      gcsFetchFn: options.gcsFetchFn,
      gcsGetAccessToken: options.gcsGetAccessToken,
    })
  );

  // 404 handler for unknown /api routes
  app.use('/api', (_req, res) => {
    return res.status(404).json({
      ok: false,
      error: 'API endpoint not found.',
      code: 'NOT_FOUND',
    });
  });

  // Strict filename & path traversal guard on /models/* BEFORE static & GCS proxy
  app.use('/models', (req, res, next) => {
    const rawUrl = (req.originalUrl || req.url || '').split('?')[0];
    if (
      rawUrl.includes('..') ||
      /%2e/i.test(rawUrl) ||
      /%2f/i.test(rawUrl) ||
      /%5c/i.test(rawUrl) ||
      rawUrl.includes('\\')
    ) {
      return res.status(400).json({
        ok: false,
        error: 'Invalid model filename',
        code: 'INVALID_MODEL_FILENAME',
      });
    }

    const candidate = req.path.replace(/^\/+/, '');
    if (!candidate || candidate.includes('/') || !SAFE_MODEL_FILENAME_RE.test(candidate)) {
      return res.status(400).json({
        ok: false,
        error: 'Invalid model filename',
        code: 'INVALID_MODEL_FILENAME',
      });
    }
    return next();
  });

  // Serve real binary .onnx models & manifest.json BEFORE web/dist static and SPA fallback!
  app.use(
    '/models',
    express.static(config.modelsDir, {
      index: false,
      fallthrough: true,
      setHeaders(res, filePath) {
        if (filePath.endsWith('.onnx')) {
          res.setHeader('Content-Type', 'application/octet-stream');
          res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
          res.setHeader('Cache-Control', 'public, max-age=3600');
        } else if (filePath.endsWith('.json')) {
          res.setHeader('Content-Type', 'application/json; charset=utf-8');
          res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
          res.setHeader('Cache-Control', 'public, max-age=300');
        }
      },
    })
  );

  // Optional GCS-backed /models/:filename streaming proxy for large downloadable models (e.g. Standard v2.0.0)
  app.get('/models/:filename', async (req, res, next) => {
    const filename = req.params.filename || '';
    if (!SAFE_MODEL_FILENAME_RE.test(filename)) {
      return res.status(400).json({
        ok: false,
        error: 'Invalid model filename',
        code: 'INVALID_MODEL_FILENAME',
      });
    }

    if (
      filename === 'manifest.json' &&
      config.modelsGcsBucket &&
      typeof onnxEngine.checkAndReloadFromLatestPointer === 'function'
    ) {
      await onnxEngine.checkAndReloadFromLatestPointer({ force: false }).catch(() => {});
    }

    const effectiveGcsPrefix =
      typeof onnxEngine.getEffectiveModelsGcsPrefix === 'function'
        ? onnxEngine.getEffectiveModelsGcsPrefix(config.modelsGcsPrefix)
        : config.modelsGcsPrefix;

    if (!effectiveGcsPrefix) {
      return next();
    }

    const gcsUri = `${effectiveGcsPrefix}/${filename}`;
    if (!parseGsUri(gcsUri)) {
      return next();
    }

    try {
      const gcsResp = await fetchGcsObject(gcsUri, {
        fetchFn: options.gcsFetchFn,
        getAccessToken: options.gcsGetAccessToken,
      });

      if (gcsResp.status === 404) {
        return res.status(404).json({
          ok: false,
          error: 'Model file not found',
          code: 'MODEL_NOT_FOUND',
        });
      }

      if (!gcsResp.ok) {
        return res.status(502).json({
          ok: false,
          error: 'Upstream model storage temporarily unavailable',
          code: 'MODEL_STORAGE_ERROR',
        });
      }

      res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
      if (filename.endsWith('.onnx')) {
        res.setHeader('Content-Type', 'application/octet-stream');
        res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
      } else {
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        res.setHeader('Cache-Control', 'no-cache');
      }

      const contentLength = gcsResp.headers.get('content-length');
      if (contentLength) {
        res.setHeader('Content-Length', contentLength);
      }

      if (gcsResp.body) {
        const readable = Readable.fromWeb(gcsResp.body);
        readable.on('error', () => {
          if (!res.headersSent) {
            res.status(502).json({
              ok: false,
              error: 'Model stream interrupted',
              code: 'MODEL_STREAM_ERROR',
            });
          } else {
            res.end();
          }
        });
        return readable.pipe(res);
      }

      const buf = Buffer.from(await gcsResp.arrayBuffer());
      return res.status(200).send(buf);
    } catch {
      return res.status(502).json({
        ok: false,
        error: 'Upstream model storage temporarily unavailable',
        code: 'MODEL_STORAGE_ERROR',
      });
    }
  });

  // Missing /models/* paths MUST return HTTP 404 JSON — NEVER fall through to index.html!
  app.use('/models', (_req, res) => {
    return res.status(404).json({
      ok: false,
      error: 'Model file not found',
      code: 'MODEL_NOT_FOUND',
    });
  });

  // Static SPA hosting from web/dist with SPA fallback for non-/api, non-/models GET routes
  const webDistDir = config.webDistDir;
  const indexHtmlPath = path.join(webDistDir, 'index.html');
  app.use(
    express.static(webDistDir, {
      index: 'index.html',
      maxAge: '1h',
    })
  );

  app.get('*', (req, res, next) => {
    if (req.path.startsWith('/api') || req.path.startsWith('/models')) return next();
    if (fs.existsSync(indexHtmlPath)) {
      return res.sendFile(indexHtmlPath);
    }
    return res.status(200).json({
      ok: true,
      service: 'imacheck',
      message: 'ImaCheck API is running. Build web/dist to serve the web application.',
    });
  });

  // Centralized error handler — never leaks stack traces or secrets
  app.use((err, _req, res, _next) => {
    if (err instanceof ValidationError) {
      return res.status(err.statusCode || 400).json({
        ok: false,
        error: err.message,
        code: err.code || 'VALIDATION_ERROR',
      });
    }

    if (err && (err.type === 'entity.too.large' || err.status === 413)) {
      return res.status(413).json({
        ok: false,
        error: 'Request payload exceeds maximum allowed size.',
        code: 'PAYLOAD_TOO_LARGE',
      });
    }

    if (err && err.type === 'entity.parse.failed') {
      return res.status(400).json({
        ok: false,
        error: 'Malformed JSON request body.',
        code: 'INVALID_JSON',
      });
    }

    console.error('[ImaCheck] Unhandled API error:', err?.code || err?.name || 'Error');
    return res.status(500).json({
      ok: false,
      error: 'Internal server error.',
      code: 'INTERNAL_ERROR',
    });
  });

  return { app, store, onlineModel, onnxEngine, config };
}

export async function startServer(options = {}) {
  const { app, store, onlineModel, onnxEngine, config } = await createApp(options);
  const port = options.port !== undefined ? options.port : config.port;
  const host = options.host || config.host;

  return await new Promise((resolve, reject) => {
    const server = app.listen(port, host, () => {
      const address = server.address();
      const actualPort = typeof address === 'object' && address ? address.port : port;
      console.log(`ImaCheck server listening at http://localhost:${actualPort}`);
      resolve({ server, port: actualPort, host, app, store, onlineModel, onnxEngine, config });
    });
    server.on('error', reject);
  });
}

const isMainModule =
  process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isMainModule) {
  startServer().catch((err) => {
    console.error('[ImaCheck] Failed to start server:', err?.message || 'Startup error');
    process.exit(1);
  });
}
