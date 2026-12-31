import { GoogleAuth } from 'google-auth-library';
import { ValidationError } from './validation.js';

const SYSTEM_CONSOLIDATION_DOC_ID = 'consolidation';
const ACTIVE_JOB_LOCK_MS = 3 * 60 * 60 * 1000; // 3 hours
const CLOUD_PLATFORM_SCOPE = 'https://www.googleapis.com/auth/cloud-platform';

export const DEFAULT_CURRENT_ARCHITECTURE = Object.freeze({
  teacherBackbone: 'swinv2-base',
  teacherParamsM: 87.2,
  headHiddenDim: 512,
  extraResidualBlocks: 0,
  loraRank: 8,
});

export const DEFAULT_CONSOLIDATION_HISTORY = Object.freeze([
  Object.freeze({
    version: '2.0.0',
    numSamples: 50000,
    meanAccuracy: 0.9765,
    coreAccuracy: 0.991,
    redditAccuracy: 0.962,
    timestamp: '2026-12-31T15:08:00.525Z',
  }),
]);

let sharedRunAuth = null;
let fallbackState = null;

export function createDefaultConsolidationState() {
  return {
    threshold: 250,
    autoTriggerEnabled: false,
    cooldownHours: 24,
    lastRunAt: null,
    lastPromotedVersion: '2.0.0',
    lastBaselineApprovedCount: 0,
    activeJob: null,
    currentArchitecture: { ...DEFAULT_CURRENT_ARCHITECTURE },
    history: DEFAULT_CONSOLIDATION_HISTORY.map((h) => ({ ...h })),
  };
}

function normalizeState(raw) {
  const defaults = createDefaultConsolidationState();
  if (!raw || typeof raw !== 'object') return defaults;

  return {
    threshold:
      Number.isInteger(raw.threshold) && raw.threshold >= 50 && raw.threshold <= 2000
        ? raw.threshold
        : defaults.threshold,
    autoTriggerEnabled:
      typeof raw.autoTriggerEnabled === 'boolean'
        ? raw.autoTriggerEnabled
        : defaults.autoTriggerEnabled,
    cooldownHours:
      Number.isInteger(raw.cooldownHours) && raw.cooldownHours >= 1 && raw.cooldownHours <= 168
        ? raw.cooldownHours
        : defaults.cooldownHours,
    lastRunAt: typeof raw.lastRunAt === 'string' && raw.lastRunAt ? raw.lastRunAt : null,
    lastPromotedVersion:
      typeof raw.lastPromotedVersion === 'string' && raw.lastPromotedVersion
        ? raw.lastPromotedVersion
        : defaults.lastPromotedVersion,
    lastBaselineApprovedCount:
      Number.isFinite(Number(raw.lastBaselineApprovedCount)) && Number(raw.lastBaselineApprovedCount) >= 0
        ? Number(raw.lastBaselineApprovedCount)
        : defaults.lastBaselineApprovedCount,
    activeJob: raw.activeJob && typeof raw.activeJob === 'object' ? { ...raw.activeJob } : null,
    currentArchitecture: {
      ...defaults.currentArchitecture,
      ...(raw.currentArchitecture && typeof raw.currentArchitecture === 'object'
        ? raw.currentArchitecture
        : {}),
    },
    history:
      Array.isArray(raw.history) && raw.history.length > 0
        ? raw.history.map((h) => ({ ...h }))
        : defaults.history,
  };
}

export async function loadConsolidationState(store) {
  try {
    if (store && typeof store.getSystemDoc === 'function') {
      const existing = await store.getSystemDoc(SYSTEM_CONSOLIDATION_DOC_ID);
      if (existing) {
        return normalizeState(existing);
      }
      const seeded = createDefaultConsolidationState();
      await store.setSystemDoc(SYSTEM_CONSOLIDATION_DOC_ID, seeded);
      return seeded;
    }
  } catch {
    // Graceful in-memory fallback when Firestore is offline in tests
  }
  if (!fallbackState) {
    fallbackState = createDefaultConsolidationState();
  }
  return normalizeState(fallbackState);
}

export async function saveConsolidationState(store, state) {
  const normalized = normalizeState(state);
  try {
    if (store && typeof store.setSystemDoc === 'function') {
      await store.setSystemDoc(SYSTEM_CONSOLIDATION_DOC_ID, normalized);
      return normalized;
    }
  } catch {
    // Graceful in-memory fallback
  }
  fallbackState = normalized;
  return normalized;
}

/**
 * Pure pre-train capacity planner mirroring ml/imacheck_ml/continual/capacity_planner.py.
 * Evaluates scaling history & batch volume to recommend one of:
 *   - "upgrade_backbone" (accuracy plateau under >=1.5x data growth)
 *   - "expand_head_and_lora" (hard-slice gap > 4% or >=500 new verified samples)
 *   - "lora_merge" (standard LoRA consolidation merge with adaptive rank 8/16/32)
 */
export function computeNextArchitecturePlan({
  history = DEFAULT_CONSOLIDATION_HISTORY,
  newApprovedSinceLastRun = 0,
  currentArchitecture = DEFAULT_CURRENT_ARCHITECTURE,
} = {}) {
  const curr = {
    ...DEFAULT_CURRENT_ARCHITECTURE,
    ...(currentArchitecture && typeof currentArchitecture === 'object' ? currentArchitecture : {}),
  };
  const currBlocks = Math.max(0, Number(curr.extraResidualBlocks || 0));
  const newSamples = Math.max(0, Number(newApprovedSinceLastRun || 0));
  const hist = Array.isArray(history) ? history : [];

  // 1. Check accuracy plateau across >= 3 runs
  if (hist.length >= 3) {
    const first = hist[hist.length - 3];
    const last = hist[hist.length - 1];
    const firstSamples = Number(first?.numSamples || 0);
    const lastSamples = Number(last?.numSamples || 0);
    const dataGrowth = firstSamples > 0 ? lastSamples / firstSamples : 0;
    const accGain = Number(last?.meanAccuracy || 0) - Number(first?.meanAccuracy || 0);
    const lastAcc = Number(last?.meanAccuracy || 0);

    if (dataGrowth >= 1.5 && accGain < 0.004 && lastAcc < 0.985) {
      const nextBlocks = Math.min(currBlocks + 1, 2);
      return {
        action: 'upgrade_backbone',
        teacherBackbone: 'swinv2-large',
        teacherParamsM: 197.0,
        headHiddenDim: 768,
        extraResidualBlocks: nextBlocks,
        loraRank: 16,
        reason: `Accuracy plateau detected (+${(accGain * 100).toFixed(2)}% over ${dataGrowth.toFixed(2)}x data growth with ${(lastAcc * 100).toFixed(2)}% < 98.5%); upgrading teacher backbone to swinv2-large (197M).`,
      };
    }
  }

  // 2. Check hard-slice gap (coreAccuracy - redditAccuracy > 0.04) OR large batch (>= 500)
  const latest = hist.length > 0 ? hist[hist.length - 1] : null;
  const hardSliceGap =
    latest &&
    Number.isFinite(Number(latest.coreAccuracy)) &&
    Number.isFinite(Number(latest.redditAccuracy))
      ? Number(latest.coreAccuracy) - Number(latest.redditAccuracy)
      : 0;

  if ((hardSliceGap > 0.04 || newSamples >= 500) && currBlocks < 2) {
    const nextBlocks = currBlocks + 1;
    const loraRank = newSamples >= 750 ? 32 : 16;
    return {
      action: 'expand_head_and_lora',
      teacherBackbone: curr.teacherBackbone,
      teacherParamsM: curr.teacherParamsM,
      headHiddenDim: 768,
      extraResidualBlocks: nextBlocks,
      loraRank,
      reason:
        hardSliceGap > 0.04
          ? `Hard-slice gap (${(hardSliceGap * 100).toFixed(2)}% > 4.0%) between core and reddit splits; expanding head to 768d + residual block #${nextBlocks}.`
          : `Large verified batch (${newSamples} >= 500 new samples); expanding head to 768d + residual block #${nextBlocks}.`,
    };
  }

  // 3. Default LoRA merge with adaptive rank
  const loraRank = newSamples >= 750 ? 32 : newSamples >= 250 ? 16 : 8;
  return {
    action: 'lora_merge',
    teacherBackbone: curr.teacherBackbone,
    teacherParamsM: curr.teacherParamsM,
    headHiddenDim: curr.headHiddenDim,
    extraResidualBlocks: currBlocks,
    loraRank,
    reason: `Standard LoRA merge (rank ${loraRank}) on ${curr.teacherBackbone} with ${newSamples} new verified samples.`,
  };
}

export async function getCloudRunAccessToken({ fetchFn = fetch } = {}) {
  try {
    if (!sharedRunAuth) {
      sharedRunAuth = new GoogleAuth({ scopes: [CLOUD_PLATFORM_SCOPE] });
    }
    const token = await sharedRunAuth.getAccessToken();
    const str = typeof token === 'string' ? token : token?.token || null;
    if (str) return str;
  } catch {
    // Fall through to GCE metadata server
  }

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    try {
      const resp = await fetchFn(
        'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token',
        {
          headers: { 'Metadata-Flavor': 'Google' },
          signal: controller.signal,
        }
      );
      if (resp.ok) {
        const data = await resp.json();
        return data?.access_token || null;
      }
    } finally {
      clearTimeout(timer);
    }
  } catch {
    return null;
  }
  return null;
}

async function countLiveApprovedSubmissions(store, onlineModel) {
  try {
    if (store && typeof store.listAllSubmissions === 'function') {
      const subs = await store.listAllSubmissions();
      return subs.filter((s) => s.status === 'approved' || s.status === 'auto_approved').length;
    }
  } catch {
    // Fall back to AnalyticOnlineHead sampleCount
  }
  return onlineModel ? Number(onlineModel.getStats().sampleCount || 0) : 0;
}

function isRunningJobWithinLockWindow(activeJob, nowMs = Date.now()) {
  if (!activeJob || activeJob.state !== 'running') return false;
  const startedMs = Date.parse(activeJob.startedAt || '');
  if (!Number.isFinite(startedMs)) return true;
  return nowMs - startedMs < ACTIVE_JOB_LOCK_MS;
}

/**
 * Polls Cloud Run Job Execution status via REST API if an execution is currently running
 * so finished jobs automatically clear the concurrency lock.
 */
export async function refreshActiveJobState(
  state,
  { store, fetchFn = fetch, getAccessToken = getCloudRunAccessToken } = {}
) {
  if (!state.activeJob || state.activeJob.state !== 'running') {
    return state;
  }

  const startedMs = Date.parse(state.activeJob.startedAt || '');
  if (Number.isFinite(startedMs) && Date.now() - startedMs >= ACTIVE_JOB_LOCK_MS) {
    const updated = {
      ...state,
      activeJob: { ...state.activeJob, state: 'failed', finishedAt: new Date().toISOString() },
    };
    return await saveConsolidationState(store, updated);
  }

  const execName = state.activeJob.executionName || '';
  if (!execName.startsWith('projects/')) {
    return state;
  }

  try {
    const token = typeof getAccessToken === 'function' ? await getAccessToken({ fetchFn }) : null;
    if (!token) return state;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const resp = await fetchFn(`https://run.googleapis.com/v2/${execName}`, {
        method: 'GET',
        headers: { Authorization: `Bearer ${token}` },
        signal: controller.signal,
      });
      if (!resp.ok) return state;
      const data = await resp.json();

      const completedCond = Array.isArray(data?.conditions)
        ? data.conditions.find((c) => c.type === 'Completed')
        : null;

      let nextJobState = 'running';
      if (completedCond?.state === 'CONDITION_SUCCEEDED' || (data?.succeededCount > 0 && data?.completionTime)) {
        nextJobState = 'succeeded';
      } else if (completedCond?.state === 'CONDITION_FAILED' || data?.failedCount > 0 || data?.cancelledCount > 0) {
        nextJobState = 'failed';
      }

      if (nextJobState !== 'running') {
        const updated = {
          ...state,
          activeJob: {
            ...state.activeJob,
            state: nextJobState,
            finishedAt: data?.completionTime || new Date().toISOString(),
          },
        };
        return await saveConsolidationState(store, updated);
      }
    } finally {
      clearTimeout(timer);
    }
  } catch {
    // Non-fatal: keep existing state
  }

  return state;
}

export async function buildConsolidationStatus({
  store,
  onlineModel,
  fetchFn = fetch,
  getAccessToken = getCloudRunAccessToken,
}) {
  let state = await loadConsolidationState(store);
  state = await refreshActiveJobState(state, { store, fetchFn, getAccessToken });

  const approvedCount = await countLiveApprovedSubmissions(store, onlineModel);
  const newApprovedSinceLastRun = Math.max(0, approvedCount - state.lastBaselineApprovedCount);

  const nextPlan = computeNextArchitecturePlan({
    history: state.history,
    newApprovedSinceLastRun,
    currentArchitecture: state.currentArchitecture,
  });

  return {
    ok: true,
    newApprovedSinceLastRun,
    threshold: state.threshold,
    autoTriggerEnabled: state.autoTriggerEnabled,
    cooldownHours: state.cooldownHours,
    lastRunAt: state.lastRunAt,
    lastPromotedVersion: state.lastPromotedVersion,
    activeJob: state.activeJob,
    currentArchitecture: state.currentArchitecture,
    nextPlan,
  };
}

export async function updateConsolidationConfig({ store, onlineModel, patch = {} }) {
  const state = await loadConsolidationState(store);
  const next = { ...state };
  let changed = false;

  if (patch.threshold !== undefined) {
    const val = Number(patch.threshold);
    if (!Number.isInteger(val) || val < 50 || val > 2000) {
      throw new ValidationError(
        'threshold must be an integer between 50 and 2000.',
        'INVALID_THRESHOLD'
      );
    }
    next.threshold = val;
    changed = true;
  }

  if (patch.autoTriggerEnabled !== undefined) {
    if (typeof patch.autoTriggerEnabled !== 'boolean') {
      throw new ValidationError(
        'autoTriggerEnabled must be a boolean.',
        'INVALID_AUTO_TRIGGER'
      );
    }
    next.autoTriggerEnabled = patch.autoTriggerEnabled;
    changed = true;
  }

  if (patch.cooldownHours !== undefined) {
    const val = Number(patch.cooldownHours);
    if (!Number.isInteger(val) || val < 1 || val > 168) {
      throw new ValidationError(
        'cooldownHours must be an integer between 1 and 168.',
        'INVALID_COOLDOWN_HOURS'
      );
    }
    next.cooldownHours = val;
    changed = true;
  }

  if (!changed) {
    throw new ValidationError(
      'Provide at least one config field: threshold, autoTriggerEnabled, or cooldownHours.',
      'EMPTY_CONFIG_PATCH'
    );
  }

  await saveConsolidationState(store, next);
  return await buildConsolidationStatus({ store, onlineModel });
}

export async function triggerConsolidationJob({
  triggeredBy = 'admin',
  force = false,
  store,
  onlineModel,
  config,
  env = process.env,
  fetchFn = fetch,
  getAccessToken = getCloudRunAccessToken,
} = {}) {
  let state = await loadConsolidationState(store);
  state = await refreshActiveJobState(state, { store, fetchFn, getAccessToken });

  const nowMs = Date.now();
  const nowIso = new Date(nowMs).toISOString();

  // 1. Concurrency lock (reject with 409 if activeJob is running & started < 3h ago)
  if (isRunningJobWithinLockWindow(state.activeJob, nowMs)) {
    const err = new ValidationError(
      'A consolidation job is already running. Wait for completion before triggering another run.',
      'CONSOLIDATION_JOB_RUNNING'
    );
    err.statusCode = 409;
    throw err;
  }

  // 2. Cooldown lock when !force
  if (!force && state.lastRunAt) {
    const lastMs = Date.parse(state.lastRunAt);
    if (Number.isFinite(lastMs)) {
      const elapsedHours = (nowMs - lastMs) / 3_600_000;
      if (elapsedHours < state.cooldownHours) {
        const remaining = (state.cooldownHours - elapsedHours).toFixed(1);
        const err = new ValidationError(
          `Consolidation cooldown active (${remaining}h remaining). Pass force: true to override.`,
          'CONSOLIDATION_COOLDOWN_ACTIVE'
        );
        err.statusCode = 409;
        throw err;
      }
    }
  }

  const approvedCount = await countLiveApprovedSubmissions(store, onlineModel);
  const newApprovedSinceLastRun = Math.max(0, approvedCount - state.lastBaselineApprovedCount);
  const nextPlan = computeNextArchitecturePlan({
    history: state.history,
    newApprovedSinceLastRun,
    currentArchitecture: state.currentArchitecture,
  });

  const jobName = (env.IMACHECK_CONSOLIDATION_JOB_NAME || config?.consolidationJobName || '').trim();
  const jobRegion = (env.IMACHECK_CONSOLIDATION_JOB_REGION || config?.consolidationJobRegion || '').trim();
  const project = (env.GOOGLE_CLOUD_PROJECT || env.GCP_PROJECT || config?.gcpProjectId || '').trim();

  let mode = 'dry_run';
  let executionName = `dry-run-${nowMs}`;

  if (jobName && jobRegion && project) {
    mode = 'cloud_run_job';
    const token = typeof getAccessToken === 'function' ? await getAccessToken({ fetchFn }) : null;
    if (!token) {
      throw new Error('Unable to acquire Google Cloud ADC access token for Cloud Run Jobs API');
    }

    const url = `https://run.googleapis.com/v2/projects/${encodeURIComponent(project)}/locations/${encodeURIComponent(jobRegion)}/jobs/${encodeURIComponent(jobName)}:run`;
    const resp = await fetchFn(url, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        overrides: {
          containerOverrides: [
            {
              env: [
                { name: 'IMACHECK_TRIGGERED_BY', value: String(triggeredBy) },
                { name: 'IMACHECK_PLANNED_ACTION', value: String(nextPlan.action) },
                { name: 'IMACHECK_PLANNED_LORA_RANK', value: String(nextPlan.loraRank) },
                { name: 'IMACHECK_PLANNED_HEAD_DIM', value: String(nextPlan.headHiddenDim) },
                {
                  name: 'IMACHECK_PLANNED_EXTRA_BLOCKS',
                  value: String(nextPlan.extraResidualBlocks),
                },
              ],
            },
          ],
        },
      }),
    });

    if (!resp.ok) {
      const err = new Error(`Cloud Run Jobs API returned HTTP ${resp.status}`);
      err.statusCode = 502;
      throw err;
    }

    const data = await resp.json().catch(() => ({}));
    executionName =
      data?.metadata?.name ||
      data?.name ||
      `projects/${project}/locations/${jobRegion}/jobs/${jobName}/executions/run-${nowMs}`;
  }

  const nextState = {
    ...state,
    lastRunAt: nowIso,
    activeJob: {
      executionName,
      state: 'running',
      startedAt: nowIso,
      triggeredBy,
      plannedAction: nextPlan.action,
    },
  };

  await saveConsolidationState(store, nextState);
  const status = await buildConsolidationStatus({ store, onlineModel, fetchFn, getAccessToken });

  return {
    ok: true,
    triggered: true,
    mode,
    executionName,
    status,
  };
}

/**
 * Non-blocking auto-trigger hook called when a submission is auto_approved or manually approved.
 * Fires ONLY if autoTriggerEnabled === true, newApprovedSinceLastRun >= threshold,
 * no job is running, and cooldown has elapsed.
 */
export async function maybeAutoTriggerConsolidation({
  store,
  onlineModel,
  config,
  env = process.env,
  fetchFn = fetch,
  getAccessToken = getCloudRunAccessToken,
} = {}) {
  try {
    let state = await loadConsolidationState(store);
    if (!state.autoTriggerEnabled) {
      return { triggered: false, reason: 'auto_trigger_disabled' };
    }

    state = await refreshActiveJobState(state, { store, fetchFn, getAccessToken });
    const nowMs = Date.now();
    if (isRunningJobWithinLockWindow(state.activeJob, nowMs)) {
      return { triggered: false, reason: 'job_already_running' };
    }

    if (state.lastRunAt) {
      const lastMs = Date.parse(state.lastRunAt);
      if (Number.isFinite(lastMs) && (nowMs - lastMs) / 3_600_000 < state.cooldownHours) {
        return { triggered: false, reason: 'cooldown_active' };
      }
    }

    const approvedCount = await countLiveApprovedSubmissions(store, onlineModel);
    const newApprovedSinceLastRun = Math.max(0, approvedCount - state.lastBaselineApprovedCount);
    if (newApprovedSinceLastRun < state.threshold) {
      return { triggered: false, reason: 'below_threshold', newApprovedSinceLastRun };
    }

    const result = await triggerConsolidationJob({
      triggeredBy: 'auto',
      force: false,
      store,
      onlineModel,
      config,
      env,
      fetchFn,
      getAccessToken,
    });

    if (store && typeof store.createAuditLog === 'function') {
      await store.createAuditLog({
        actorId: 'system:auto-consolidation',
        action: 'auto_trigger_consolidation_job',
        targetType: 'consolidation',
        targetId: result.executionName,
        details: {
          mode: result.mode,
          newApprovedSinceLastRun,
          threshold: state.threshold,
          plannedAction: result.status?.nextPlan?.action || null,
        },
        createdAt: new Date().toISOString(),
      });
    }

    return result;
  } catch (err) {
    console.error('[ImaCheck] Auto-trigger consolidation skipped:', err?.code || err?.message || 'error');
    return { triggered: false, reason: err?.code || 'error' };
  }
}
