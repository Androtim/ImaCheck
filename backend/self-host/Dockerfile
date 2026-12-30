# Self-hosting Dockerfile for ImaCheck Node.js API + Web SPA.
# Placed strictly inside backend/self-host/ so Cloud Run root deploys use Node.js buildpacks directly.
FROM node:22-slim

ENV NODE_ENV=production \
    PORT=8080

WORKDIR /app

# Copy shared core package and root backend
COPY shared/ ./shared/
COPY package.json server.js firebase-applet-config.json ./
COPY backend/ ./backend/

RUN npm install --omit=dev

# Optional pre-built web/dist if present in build context
COPY web/ ./web/

USER node

EXPOSE 8080

CMD ["npm", "start"]
