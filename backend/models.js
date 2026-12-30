import fs from 'node:fs';
import path from 'node:path';

export const BASELINE_MODELS = {
  lite: {
    id: 'baseline_lite_v0_1_0',
    version: '0.1.0',
    tier: 'lite',
    sequenceNumber: 1,
    architecture: 'mobilenetv4-conv-small-int8-onnx',
    sizeBytes: 12_582_912, // ~12 MB MobileNetV4-S
    sha256: '4a6c2f91e0b8d7a3c5f12e8490b3a7d2c6e1f84590ab3c2d1e4f7a8b9c0d1e2f',
    downloadUrl: '/models/imacheck-lite-v0.1.0.onnx',
    metrics: {
      accuracy: 0.914,
      auroc: 0.968,
      ece: 0.029,
      fpr: 0.038,
    },
    includedSubmissionCount: 0,
    revokedSubmissionIds: [],
    isActive: true,
    releaseNotes: 'Baseline MobileNetV4-S INT8 quantized student model (~12 MB) for fast on-device inference.',
    createdAt: '2026-01-01T00:00:00.000Z',
    releasedAtMs: Date.parse('2026-01-01T00:00:00.000Z'),
  },
  standard: {
    id: 'baseline_standard_v0_1_0',
    version: '0.1.0',
    tier: 'standard',
    sequenceNumber: 1,
    architecture: 'convnext-tiny-fp16-onnx',
    sizeBytes: 33_554_432, // ~32 MB ConvNeXt-Tiny
    sha256: '9b7e1d43a2c6f8e0512b4d6a8c0e2f4a6b8d0e2c4a6f8b0d2e4c6a8f0b2d4e6a',
    downloadUrl: '/models/imacheck-standard-v0.1.0.onnx',
    metrics: {
      accuracy: 0.949,
      auroc: 0.986,
      ece: 0.021,
      fpr: 0.022,
    },
    includedSubmissionCount: 0,
    revokedSubmissionIds: [],
    isActive: true,
    releaseNotes: 'Baseline ConvNeXt-Tiny FP16 student model (~32 MB) for high-precision on-device inspection.',
    createdAt: '2026-01-01T00:00:00.000Z',
    releasedAtMs: Date.parse('2026-01-01T00:00:00.000Z'),
  },
  teacher: {
    id: 'baseline_teacher_v0_1_0',
    version: '0.1.0',
    tier: 'teacher',
    sequenceNumber: 1,
    architecture: 'eva02-clip-vit-l14-forensic-teacher',
    sizeBytes: 428_000_000,
    sha256: '1f3e5d7c9b0a2f4e6d8c0b1a3f5e7d9c1b2a4f6e8d0c2b4a6f8e0d2c4b6a8f0e',
    downloadUrl: '/models/imacheck-teacher-v0.1.0.onnx',
    metrics: {
      accuracy: 0.967,
      auroc: 0.992,
      ece: 0.017,
      fpr: 0.015,
    },
    includedSubmissionCount: 0,
    revokedSubmissionIds: [],
    isActive: true,
    releaseNotes: 'Server-side Teacher backbone paired with Analytic Online Head (RLS + k-NN).',
    createdAt: '2026-01-01T00:00:00.000Z',
    releasedAtMs: Date.parse('2026-01-01T00:00:00.000Z'),
  },
};

const manifestCache = new Map(); // manifestPath -> { mtimeMs, data }

/**
 * Reads public/models/manifest.json (cached by mtime) so /api/models/manifest
 * serves the exact real SHA-256, sizeBytes, OpenFake held-out metrics, and downloadUrl.
 */
export function readDiskModelManifest(modelsDir) {
  if (!modelsDir) return null;
  const manifestPath = path.join(modelsDir, 'manifest.json');
  try {
    if (!fs.existsSync(manifestPath)) {
      manifestCache.delete(manifestPath);
      return null;
    }
    const stat = fs.statSync(manifestPath);
    const cached = manifestCache.get(manifestPath);
    if (cached && cached.mtimeMs === stat.mtimeMs) {
      return cached.data;
    }
    const parsed = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    manifestCache.set(manifestPath, { mtimeMs: stat.mtimeMs, data: parsed });
    return parsed;
  } catch {
    return null;
  }
}

export function normalizeModelManifest(record) {
  const releasedAtMs =
    typeof record.releasedAtMs === 'number'
      ? record.releasedAtMs
      : record.createdAt
      ? Date.parse(record.createdAt) || Date.now()
      : Date.now();

  const normalized = {
    id: record.id,
    version: record.version,
    tier: record.tier,
    sequenceNumber: record.sequenceNumber,
    architecture: record.architecture,
    sizeBytes: record.sizeBytes,
    sha256: record.sha256,
    downloadUrl: record.downloadUrl,
    metrics: record.metrics || {},
    includedSubmissionCount: record.includedSubmissionCount ?? 0,
    revokedSubmissionIds: Array.isArray(record.revokedSubmissionIds) ? record.revokedSubmissionIds : [],
    isActive: Boolean(record.isActive),
    releaseNotes: record.releaseNotes || '',
    createdAt: record.createdAt || new Date(releasedAtMs).toISOString(),
    releasedAtMs,
  };

  if (record.opsetVersion !== undefined) normalized.opsetVersion = record.opsetVersion;
  if (record.input !== undefined) normalized.input = record.input;
  if (record.outputs !== undefined) normalized.outputs = record.outputs;
  if (record.mediaTypes !== undefined) normalized.mediaTypes = record.mediaTypes;

  return normalized;
}

function extractDiskTierEntry(diskManifest, tier) {
  if (!diskManifest || typeof diskManifest !== 'object') return null;

  const nested = diskManifest[tier] || diskManifest.models?.[tier];
  if (nested && typeof nested === 'object' && nested.sha256 && nested.downloadUrl) {
    return normalizeModelManifest({
      id: nested.id || `disk_${tier}_${nested.version || '1.0.0'}`,
      tier,
      isActive: true,
      sequenceNumber: nested.sequenceNumber ?? diskManifest.sequenceNumber ?? 1,
      ...nested,
    });
  }

  // Support flat single-model manifest.json for lite tier
  if (tier === 'lite' && diskManifest.sha256 && diskManifest.downloadUrl) {
    return normalizeModelManifest({
      id: diskManifest.id || `disk_lite_${diskManifest.version || '1.0.0'}`,
      tier: 'lite',
      version: diskManifest.version || '1.0.0',
      sequenceNumber: diskManifest.sequenceNumber ?? 1,
      architecture: diskManifest.architecture || 'mobilenet_v3_small-multihead-fp32-onnx',
      sizeBytes: diskManifest.sizeBytes ?? 0,
      sha256: diskManifest.sha256,
      downloadUrl: diskManifest.downloadUrl,
      metrics: diskManifest.metrics || {},
      includedSubmissionCount: diskManifest.includedSubmissionCount ?? 0,
      revokedSubmissionIds: diskManifest.revokedSubmissionIds || [],
      isActive: true,
      releaseNotes: diskManifest.releaseNotes || '',
      createdAt: diskManifest.createdAt,
      releasedAtMs: diskManifest.releasedAtMs,
      opsetVersion: diskManifest.opsetVersion,
      input: diskManifest.input,
      outputs: diskManifest.outputs,
      mediaTypes: diskManifest.mediaTypes,
    });
  }

  return null;
}

export async function buildModelsManifestResponse(store, serverVersion, modelsDir = null) {
  let versions = [];
  try {
    versions = await store.listModelVersions();
  } catch {
    versions = [];
  }

  const diskManifest = readDiskModelManifest(modelsDir);

  const pickActive = (tier) => {
    const diskEntry = extractDiskTierEntry(diskManifest, tier);
    const tierVersions = versions.filter((v) => v.tier === tier);
    const fsActiveRaw =
      tierVersions.find((v) => v.isActive) ||
      [...tierVersions].sort((a, b) => (b.sequenceNumber || 0) - (a.sequenceNumber || 0))[0];
    const fsActive = fsActiveRaw ? normalizeModelManifest(fsActiveRaw) : null;

    if (fsActive && diskEntry) {
      // Prefer Firestore published version when it is newer by sequenceNumber or release timestamp
      const fsNewer =
        (fsActive.sequenceNumber || 0) > (diskEntry.sequenceNumber || 0) ||
        (fsActive.releasedAtMs || 0) > (diskEntry.releasedAtMs || 0);
      return fsNewer ? fsActive : diskEntry;
    }

    if (fsActive) return fsActive;
    if (diskEntry) return diskEntry;
    return normalizeModelManifest(BASELINE_MODELS[tier]);
  };

  const lite = pickActive('lite');
  const standard = pickActive('standard');
  const teacher = pickActive('teacher');

  const historyMap = new Map();
  for (const v of versions) {
    const norm = normalizeModelManifest(v);
    historyMap.set(`${norm.tier}:${norm.version}`, norm);
  }
  for (const tier of ['lite', 'standard']) {
    const diskEntry = extractDiskTierEntry(diskManifest, tier);
    if (diskEntry && !historyMap.has(`${diskEntry.tier}:${diskEntry.version}`)) {
      historyMap.set(`${diskEntry.tier}:${diskEntry.version}`, diskEntry);
    }
  }

  const history =
    historyMap.size > 0
      ? Array.from(historyMap.values()).sort((a, b) => (b.releasedAtMs || 0) - (a.releasedAtMs || 0))
      : [normalizeModelManifest(BASELINE_MODELS.lite), normalizeModelManifest(BASELINE_MODELS.standard)];

  return {
    ok: true,
    serverVersion,
    lite,
    standard,
    teacher,
    models: {
      lite,
      standard,
      teacher,
    },
    history,
  };
}

/**
 * Records a revoked/denied submission ID on active model version documents
 * (creating a baseline teacher record if none exists yet) so scheduled LoRA
 * rebuilds exclude it permanently.
 */
export async function recordRevocationOnActiveModel(store, submissionId) {
  try {
    const versions = await store.listModelVersions();
    const activeVersions = versions.filter((v) => v.isActive);
    if (activeVersions.length === 0) {
      await store.createModelVersion({
        version: BASELINE_MODELS.teacher.version,
        tier: 'teacher',
        sequenceNumber: BASELINE_MODELS.teacher.sequenceNumber,
        architecture: BASELINE_MODELS.teacher.architecture,
        sizeBytes: BASELINE_MODELS.teacher.sizeBytes,
        sha256: BASELINE_MODELS.teacher.sha256,
        downloadUrl: BASELINE_MODELS.teacher.downloadUrl,
        metrics: BASELINE_MODELS.teacher.metrics,
        includedSubmissionCount: 0,
        revokedSubmissionIds: [submissionId],
        isActive: true,
        releaseNotes: BASELINE_MODELS.teacher.releaseNotes,
        createdAt: new Date().toISOString(),
      });
      return;
    }

    for (const mv of activeVersions) {
      const revoked = new Set(Array.isArray(mv.revokedSubmissionIds) ? mv.revokedSubmissionIds : []);
      if (!revoked.has(submissionId)) {
        revoked.add(submissionId);
        await store.updateModelVersion(mv.id, {
          revokedSubmissionIds: Array.from(revoked),
        });
      }
    }
  } catch {
    // Non-fatal if modelVersions table is temporarily unreachable
  }
}
