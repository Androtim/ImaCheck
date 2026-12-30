import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST = path.join(ROOT, 'dist');
const RELEASE_DIR = path.join(DIST, 'releases');

const pkg = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'),
);

fs.mkdirSync(RELEASE_DIR, { recursive: true });

function normalizeTimestamps(dirPath) {
  const fixedDate = new Date('2026-01-01T00:00:00.000Z');
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      normalizeTimestamps(full);
    } else {
      fs.utimesSync(full, fixedDate, fixedDate);
    }
  }
  fs.utimesSync(dirPath, fixedDate, fixedDate);
}

for (const target of ['chrome', 'firefox']) {
  const targetDir = path.join(DIST, target);
  if (!fs.existsSync(targetDir)) {
    throw new Error(`Missing dist/${target}. Run build:all first.`);
  }
  normalizeTimestamps(targetDir);
  const zipPath = path.join(
    RELEASE_DIR,
    `imacheck-${target}-v${pkg.version}.zip`,
  );
  if (fs.existsSync(zipPath)) fs.unlinkSync(zipPath);

  const files = [];
  const walk = (dir, rel = '') => {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
      const nextRel = rel ? `${rel}/${e.name}` : e.name;
      const full = path.join(dir, e.name);
      if (e.isDirectory()) walk(full, nextRel);
      else files.push(nextRel);
    }
  };
  walk(targetDir);

  execFileSync('zip', ['-X', '-9', zipPath, ...files], {
    cwd: targetDir,
    stdio: 'inherit',
  });
  console.log(`[imacheck] created reproducible archive: ${zipPath}`);
}
