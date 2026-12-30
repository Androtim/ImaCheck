import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import express from 'express';
import cors from 'cors';
import helmet from 'helmet';

import { getRuntimeConfig } from './backend/config.js';
import { createStore } from './backend/store.js';
import { OnlineModelService } from './backend/onlineModel.js';
import { PrivacyRateLimiter } from './backend/rateLimit.js';
import { createAuthMiddleware } from './backend/auth.js';
import { ValidationError } from './backend/validation.js';
import { createPublicRouter } from './backend/routes/public.js';
import { createUserRouter } from './backend/routes/user.js';
import { createAdminRouter } from './backend/routes/admin.js';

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
  // Allow HTTPS Cloud Run / self-hosted origins cleanly for cross-origin extension & web clients
  if (origin.startsWith('https://')) {
    return true;
  }
  return false;
}

export async function createApp(options = {}) {
  const config = options.config || getRuntimeConfig();
  const store = options.store || createStore(config);
  const onlineModel = options.onlineModel || new OnlineModelService();
  const rateLimiter = options.rateLimiter || new PrivacyRateLimiter(config);

  // Only permit injecting a test tokenVerifier in local test memory mode (never on Cloud Run)
  const tokenVerifier =
    !process.env.K_SERVICE && config.testMemoryMode ? options.tokenVerifier : undefined;

  const auth = createAuthMiddleware({ store, config, tokenVerifier });

  // Hydrate AnalyticOnlineHead from approved/auto_approved Firestore submissions on startup
  await onlineModel.hydrateFromStore(store);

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

  // Allow up to 15 MB JSON body to accommodate 10 MB binary image base64 encoding;
  // decoded byte size is strictly enforced at <= 10 MB by decodeBase64Image().
  app.use(express.json({ limit: '15mb' }));

  // Mount locked API contract routes
  app.use('/api', createPublicRouter({ store, config, onlineModel, rateLimiter, auth }));
  app.use('/api', createUserRouter({ store, config, onlineModel, auth }));
  app.use('/api/admin', createAdminRouter({ store, config, onlineModel, auth }));

  // 404 handler for unknown /api routes
  app.use('/api', (_req, res) => {
    return res.status(404).json({
      ok: false,
      error: 'API endpoint not found.',
      code: 'NOT_FOUND',
    });
  });

  // Static SPA hosting from web/dist with SPA fallback for non-/api GET routes
  const webDistDir = config.webDistDir;
  const indexHtmlPath = path.join(webDistDir, 'index.html');
  app.use(
    express.static(webDistDir, {
      index: 'index.html',
      maxAge: '1h',
    })
  );

  app.get('*', (req, res, next) => {
    if (req.path.startsWith('/api')) return next();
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
        error: 'Request payload exceeds maximum allowed size (10 MB image limit).',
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

  return { app, store, onlineModel, config };
}

export async function startServer(options = {}) {
  const { app, store, onlineModel, config } = await createApp(options);
  const port = options.port !== undefined ? options.port : config.port;
  const host = options.host || config.host;

  return await new Promise((resolve, reject) => {
    const server = app.listen(port, host, () => {
      const address = server.address();
      const actualPort = typeof address === 'object' && address ? address.port : port;
      console.log(`ImaCheck server listening at http://localhost:${actualPort}`);
      resolve({ server, port: actualPort, host, app, store, onlineModel, config });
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
