import { build } from 'esbuild';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const SRC = path.join(ROOT, 'src');
const DIST = path.join(ROOT, 'dist');

const pkg = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'),
);

/**
 * Deterministic CRC32 for PNG chunk generation (zero external dependencies).
 */
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  const combined = Buffer.concat([typeBuf, data]);
  crcBuf.writeUInt32BE(crc32(combined), 0);
  return Buffer.concat([len, combined, crcBuf]);
}

/**
 * Deterministically renders a minimalist archival ink reticle/frame mark PNG (#161614 / #F7F6F2).
 */
function renderDeterministicPng(size) {
  const raw = Buffer.alloc(size * (1 + size * 4));
  const cx = (size - 1) / 2;
  const cy = (size - 1) / 2;
  const half = size * 0.45;
  const cornerR = Math.max(1.5, size * 0.14);

  for (let y = 0; y < size; y++) {
    const rowStart = y * (1 + size * 4);
    raw[rowStart] = 0; // filter type 0
    for (let x = 0; x < size; x++) {
      const p = rowStart + 1 + x * 4;
      const dx = Math.max(0, Math.abs(x - cx) - (half - cornerR));
      const dy = Math.max(0, Math.abs(y - cy) - (half - cornerR));
      const dist = Math.hypot(dx, dy) - cornerR;

      if (dist > 0.6) {
        raw[p] = 0;
        raw[p + 1] = 0;
        raw[p + 2] = 0;
        raw[p + 3] = 0;
        continue;
      }

      const nx = (x - cx) / size;
      const ny = (y - cy) / size;
      const ax = Math.abs(nx);
      const ay = Math.abs(ny);
      const radial = Math.hypot(nx, ny);
      const stroke = Math.max(0.06, 1.35 / size);

      // Minimalist Leica-style viewfinder frame corners + optical center ring
      const inCornerH =
        ay >= 0.23 && ay <= 0.23 + stroke && ax >= 0.11 && ax <= 0.28;
      const inCornerV =
        ax >= 0.23 && ax <= 0.23 + stroke && ay >= 0.11 && ay <= 0.28;
      const inRing = Math.abs(radial - 0.13) <= stroke * 0.72;

      if (inCornerH || inCornerV || inRing) {
        // Archival off-white reticle (#F7F6F2)
        raw[p] = 247;
        raw[p + 1] = 246;
        raw[p + 2] = 242;
        raw[p + 3] = 255;
      } else {
        // Archival matte charcoal ink (#161614)
        raw[p] = 22;
        raw[p + 1] = 22;
        raw[p + 2] = 20;
        raw[p + 3] = dist > -0.35 ? Math.round(255 * (0.65 - dist)) : 255;
      }
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const compressed = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function createManifest(target) {
  const icons = {
    '16': 'icons/icon-16.png',
    '32': 'icons/icon-32.png',
    '48': 'icons/icon-48.png',
    '128': 'icons/icon-128.png',
  };

  const base = {
    manifest_version: 3,
    name: 'ImaCheck — AI Media Verifier',
    short_name: 'ImaCheck',
    version: pkg.version,
    description:
      'Local-first AI image & video provenance (C2PA, PNG ComfyUI/SD, XMP) and on-device forensic verifier with unobtrusive corner pills.',
    icons,
    action: {
      default_title: 'ImaCheck AI Verifier',
      default_popup: 'popup.html',
      default_icon: icons,
    },
    options_ui: {
      page: 'options.html',
      open_in_tab: true,
    },
    permissions: ['storage', 'alarms', 'activeTab'],
    host_permissions: ['https://*/*', 'http://*/*'],
    content_scripts: [
      {
        matches: ['https://*/*', 'http://*/*'],
        js: ['content.js'],
        run_at: 'document_idle',
      },
    ],
  };

  if (target === 'chrome') {
    return {
      ...base,
      minimum_chrome_version: '120',
      background: {
        service_worker: 'background.js',
        type: 'module',
      },
    };
  }

  return {
    ...base,
    background: {
      scripts: ['background.js'],
      type: 'module',
    },
    browser_specific_settings: {
      gecko: {
        id: 'imacheck@androtim.github.io',
        strict_min_version: '128.0',
        data_collection_permissions: {
          required: ['none'],
          optional: ['websiteContent'],
        },
      },
    },
  };
}

async function buildTarget(target) {
  const outDir = path.join(DIST, target);
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(outDir, 'icons'), { recursive: true });

  // 1. Deterministic PNG icons
  for (const size of [16, 32, 48, 128]) {
    fs.writeFileSync(
      path.join(outDir, 'icons', `icon-${size}.png`),
      renderDeterministicPng(size),
    );
  }

  // 2. Copy static HTML & CSS
  for (const asset of ['popup.html', 'popup.css', 'options.html', 'options.css']) {
    fs.copyFileSync(path.join(SRC, asset), path.join(outDir, asset));
  }

  // 3. Deterministic esbuild bundles (unminified for AMO readability & deterministic output)
  const commonEsbuild = {
    bundle: true,
    minify: false,
    sourcemap: false,
    legalComments: 'none',
    platform: 'browser',
    target: target === 'chrome' ? ['chrome120'] : ['firefox128'],
    define: {
      __IMACHECK_TARGET__: JSON.stringify(target),
      __IMACHECK_VERSION__: JSON.stringify(pkg.version),
    },
    logLevel: 'silent',
  };

  await build({
    ...commonEsbuild,
    entryPoints: [path.join(SRC, 'background.ts')],
    outfile: path.join(outDir, 'background.js'),
    format: 'esm',
  });

  await build({
    ...commonEsbuild,
    entryPoints: [
      path.join(SRC, 'content.ts'),
      path.join(SRC, 'popup.ts'),
      path.join(SRC, 'options.ts'),
    ],
    outdir: outDir,
    format: 'iife',
  });

  // 4. Write target manifest.json
  const manifest = createManifest(target);
  fs.writeFileSync(
    path.join(outDir, 'manifest.json'),
    `${JSON.stringify(manifest, null, 2)}\n`,
    'utf8',
  );

  // 5. Print deterministic checksum summary
  const bgHash = createHash('sha256')
    .update(fs.readFileSync(path.join(outDir, 'background.js')))
    .digest('hex')
    .slice(0, 12);
  const contentHash = createHash('sha256')
    .update(fs.readFileSync(path.join(outDir, 'content.js')))
    .digest('hex')
    .slice(0, 12);

  console.log(
    `[imacheck] built dist/${target}/ (background.js:${bgHash}, content.js:${contentHash})`,
  );
}

const arg = process.argv.find((a) => a.startsWith('--target='));
const targetArg = arg ? arg.split('=')[1] : 'all';

if (targetArg === 'chrome') {
  await buildTarget('chrome');
} else if (targetArg === 'firefox') {
  await buildTarget('firefox');
} else if (targetArg === 'all') {
  await buildTarget('chrome');
  await buildTarget('firefox');
} else {
  console.error(`Unknown target: ${targetArg}`);
  process.exit(1);
}
