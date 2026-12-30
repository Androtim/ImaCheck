import type {
  LocalModelState,
  ManualDownloadInfo,
  ModelManifest,
  UpdatePromptDecision,
} from './types.js';

export const UPDATE_PROMPT_COOLDOWN_HOURS = 12;
export const UPDATE_PROMPT_BEHIND_THRESHOLD = 5;

const MS_PER_HOUR = 3_600_000;

/**
 * Evaluates whether the client should surface a non-intrusive model update prompt.
 *
 * Policy:
 * - Never forces download on every open.
 * - Prompts when `updatesBehind >= 5` OR (`updatesBehind >= 1` AND `hoursSinceLastPrompt >= 12`),
 *   unless dismissed for `latestManifest.version` or blocked by `wifiOnly` when off Wi-Fi.
 * - Always exposes manual download metadata (`sizeBytes`, `version`, `updatesBehind`, `tier`, etc.).
 */
export function evaluateModelUpdatePrompt(
  localState: LocalModelState,
  latestManifest: ModelManifest,
  nowMs: number = Date.now(),
): UpdatePromptDecision {
  const updatesBehind =
    localState.installedVersion === latestManifest.version
      ? 0
      : Math.max(0, latestManifest.sequenceNumber - localState.installedSequence);

  const hoursSinceLastPrompt =
    localState.lastPromptedAtMs === null
      ? null
      : Math.max(0, (nowMs - localState.lastPromptedAtMs) / MS_PER_HOUR);

  const manualDownload: ManualDownloadInfo = {
    version: latestManifest.version,
    tier: latestManifest.tier,
    sizeBytes: latestManifest.sizeBytes,
    updatesBehind,
    downloadUrl: latestManifest.downloadUrl,
    sha256: latestManifest.sha256,
  };

  if (updatesBehind <= 0) {
    return {
      shouldPrompt: false,
      reason: 'up_to_date',
      updatesBehind: 0,
      hoursSinceLastPrompt,
      canDownloadManually: false,
      manualDownload,
    };
  }

  if (localState.dismissedVersion === latestManifest.version) {
    return {
      shouldPrompt: false,
      reason: 'dismissed_version',
      updatesBehind,
      hoursSinceLastPrompt,
      canDownloadManually: true,
      manualDownload,
    };
  }

  if (localState.wifiOnly && localState.isOnWifi === false) {
    return {
      shouldPrompt: false,
      reason: 'wifi_required',
      updatesBehind,
      hoursSinceLastPrompt,
      canDownloadManually: true,
      manualDownload,
    };
  }

  if (updatesBehind >= UPDATE_PROMPT_BEHIND_THRESHOLD) {
    return {
      shouldPrompt: true,
      reason: 'updates_behind_threshold',
      updatesBehind,
      hoursSinceLastPrompt,
      canDownloadManually: true,
      manualDownload,
    };
  }

  if (
    hoursSinceLastPrompt === null ||
    hoursSinceLastPrompt >= UPDATE_PROMPT_COOLDOWN_HOURS
  ) {
    return {
      shouldPrompt: true,
      reason: 'cooldown_elapsed',
      updatesBehind,
      hoursSinceLastPrompt,
      canDownloadManually: true,
      manualDownload,
    };
  }

  return {
    shouldPrompt: false,
    reason: 'cooldown_active',
    updatesBehind,
    hoursSinceLastPrompt,
    canDownloadManually: true,
    manualDownload,
  };
}
