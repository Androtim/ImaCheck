# Self-Hosting Guide

Anyone can run a private **ImaCheck Deep Check** server on their own infrastructure (home server, VPS, Docker host, or Google Cloud Run) and connect the **Web App**, **Chrome/Firefox Extension**, and **Android App** via the **Custom Self-Hosted Server URL** setting.

---

## 1. Prerequisites

- **Git** & **Docker** (or **Node.js 20+**)
- Optional **Hugging Face** access to download exported model weights / ONNX manifest (note: OpenFake-trained weights carry **`CC-BY-NC-4.0`** non-commercial terms; see [../LICENSE](../LICENSE))
- Optional **Firestore / Firebase Admin** credentials if you want to enable the 2-tier Contributor Queue & Admin Analytics on your own instance (ephemeral Deep Check works **without** Firestore)

---

## 2. Quickstart with Docker

Build and run the backend + Web App bundle from the repository root:

```bash
# 1. Clone the repository
git clone https://github.com/Androtim/ImaCheck.git
cd ImaCheck

# 2. Create your local environment file (never commit .env)
cat <<'EOF' > .env
PORT=8080
NODE_ENV=production
# Optional: comma-separated allowed origins (web + chrome-extension:// + moz-extension://)
CORS_ALLOWED_ORIGINS=http://localhost:8080
# Optional: custom Hugging Face repo or local model directory
MODEL_DIR=/app/models
# Optional: disable Firestore if running stateless ephemeral Deep Check only
STATELESS_MODE=true
VERIFY_AI_ENABLED=false
EOF

# 3. Build the Web UI and run with Docker (or Node directly)
npm install
npm --prefix web install
npm --prefix web run build
```

Example `Dockerfile` pattern (if packaging your own container):

```dockerfile
FROM node:20-slim
WORKDIR /app
COPY package*.json ./
RUN npm ci --omit=dev
COPY server.js ./
COPY shared ./shared
COPY web/dist ./web/dist
# Optional: mount or copy CC-BY-NC-4.0 model weights into /app/models
ENV PORT=8080
EXPOSE 8080
CMD ["node", "server.js"]
```

Run the container:

```bash
docker build -t imacheck-server .
docker run -d --name imacheck \
  -p 8080:8080 \
  --env-file .env \
  -v $(pwd)/models:/app/models:ro \
  imacheck-server
```

Verify health:

```bash
curl -s http://localhost:8080/api/health
```

---

## 3. Fetching Model Weights from Hugging Face Hub

If you want to host the Teacher / Analytic Head / Student ONNX manifest locally:

```bash
pip install huggingface_hub
# Replace <HF_ORG_OR_USER>/<IMACHECK_WEIGHTS_REPO> with the published model repo
huggingface-cli download <HF_ORG_OR_USER>/<IMACHECK_WEIGHTS_REPO> --local-dir ./models
```

> **Licensing Reminder**: Weights trained on `ComplexDataLab/OpenFake` are licensed under **`CC-BY-NC-4.0`** (non-commercial use with attribution). For commercial deployments, retrain using commercially licensed datasets via the `ml/` dataset adapter.

---

## 4. Deploying to Google Cloud Run (`europe-west1`)

ImaCheck includes a pre-configured [`.gcloudignore`](../.gcloudignore) that excludes `ml/`, `android/`, `extension/`, `docs/`, `.git/`, `.env*`, and build caches while **preserving `node_modules/` and `web/dist/`**.

```bash
# Build web frontend first
npm --prefix web run build

# Deploy to Cloud Run (europe-west1 for EU GDPR residency)
gcloud run deploy imacheck-api \
  --source . \
  --project gen-lang-client-0686305779 \
  --region europe-west1 \
  --allow-unauthenticated \
  --set-env-vars "NODE_ENV=production,FIRESTORE_DATABASE_ID=imacheck-db,VERIFY_AI_ENABLED=false"
```

---

## 5. Connecting Clients to Your Custom Server URL

Once your server is reachable over HTTPS (or `http://localhost:8080` for local testing):

1. **Web App (`web/`)**:
   - Open **Settings -> Inference & Server** -> enter your base URL (e.g., `https://imacheck.example.com`) and optional API key.
2. **Browser Extension (`extension/`)**:
   - Click the ImaCheck toolbar icon -> **Settings** -> toggle **Custom Server URL** -> paste `https://imacheck.example.com` and click **Test Connection**.
   - Ensure your server's `CORS_ALLOWED_ORIGINS` allows your extension origin (`chrome-extension://<id>` / `moz-extension://<uuid>`) or use explicit header auth.
3. **Android App (`android/`)**:
   - Open **Settings -> Deep Check Server** -> enter your `https://` endpoint -> tap **Verify Endpoint**.

---

## 6. Hardening Checklist for Public Self-Hosted Instances

- Terminate TLS behind Caddy, Nginx, Traefik, or Cloud Run HTTPS (avoid plain HTTP over public networks).
- Keep `RATE_LIMIT_MAX` enabled to protect GPU/CPU inference endpoints from abuse.
- Verify no raw images are written to disk or application logs.
- Restrict `/api/admin/*` routes with Firebase Auth or a strong admin bearer token.
