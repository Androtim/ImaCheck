export type ScanMode = 'local-first' | 'auto-uncertain' | 'auto-always';

export type ModelTier = 'lite' | 'standard';

export type MediaType = 'Photo' | 'Screenshot/UI' | 'Meme' | '3D/Game';

export type CalibratedState =
  | 'verified_ai'
  | 'likely_ai'
  | 'uncertain'
  | 'likely_real';

export interface SiteRuleMap {
  /** Domain -> true (force enabled) or false (disabled on this domain) */
  [hostname: string]: boolean;
}

export interface DeviceProfile {
  email: string;
  role: string;
}

export interface ModelArtifactSpec {
  filename: string;
  url: string;
  sizeMb: number;
  sha256: string;
  inputSize?: number;
}

export interface ModelManifestInfo {
  latestVersion: string;
  updatesBehind: number;
  releasedAt: string;
  liteUrl: string;
  liteFilename: string;
  liteSizeMb: number;
  liteSha256: string;
  liteInputSize: number;
  standardUrl: string;
  standardFilename: string;
  standardSizeMb: number;
  standardSha256: string;
  standardInputSize: number;
  releaseNotes: string;
}

export interface ImaCheckSettings {
  masterEnabled: boolean;
  defaultMode: ScanMode;
  modelTier: ModelTier;
  /** Default Cloud Run or user self-hosted base/endpoint URL */
  deepCheckServerUrl: string;
  /** Explicit consent required before auto-sending images in Auto Uncertain / Always Deep Check */
  deepCheckAutoConsent: boolean;
  /** Model manifest endpoint for OTA updates */
  modelManifestUrl: string;
  /** Contribute / feedback portal URL */
  contributeUrl: string;
  /** Optional device token (`imk_...`) for 1-click contributions */
  deviceToken: string;
  /** Cached profile returned from GET /api/me/profile */
  deviceProfile: DeviceProfile | null;
  /** Per-site enable/disable overrides keyed by hostname */
  siteOverrides: SiteRuleMap;
  /** Installed ONNX model version (null = built-in forensic scorer) */
  installedModelVersion: string | null;
  installedModelTier: ModelTier | null;
  installedModelFilename: string | null;
  installedModelSha256: string | null;
  /** Smart update prompt tracking: show banner when >=5 updates behind or >=12h since last prompt */
  lastModelCheckAt: number;
  lastUpdatePromptAt: number;
  updateBannerDismissedForVersion: string | null;
  latestManifest: ModelManifestInfo | null;
}

export const DEFAULT_SERVER_BASE_URL =
  'https://imacheck-855271205467.europe-west1.run.app';
export const DEFAULT_DEEP_CHECK_URL = DEFAULT_SERVER_BASE_URL;
export const DEFAULT_MODEL_MANIFEST_URL = `${DEFAULT_SERVER_BASE_URL}/api/models/manifest`;
export const DEFAULT_CONTRIBUTE_URL = `${DEFAULT_SERVER_BASE_URL}/contribute`;
export const TOKEN_SETTINGS_URL = 'https://imacheck-app.cloud.run/settings';
export const TWELVE_HOURS_MS = 12 * 60 * 60 * 1000;
export const UPDATES_BEHIND_THRESHOLD = 5;

export const DEFAULT_SETTINGS: ImaCheckSettings = {
  masterEnabled: true,
  defaultMode: 'local-first',
  modelTier: 'lite',
  deepCheckServerUrl: DEFAULT_DEEP_CHECK_URL,
  deepCheckAutoConsent: false,
  modelManifestUrl: DEFAULT_MODEL_MANIFEST_URL,
  contributeUrl: DEFAULT_CONTRIBUTE_URL,
  deviceToken: '',
  deviceProfile: null,
  siteOverrides: {},
  installedModelVersion: null,
  installedModelTier: null,
  installedModelFilename: null,
  installedModelSha256: null,
  lastModelCheckAt: 0,
  lastUpdatePromptAt: 0,
  updateBannerDismissedForVersion: null,
  latestManifest: null,
};

export interface ProvenanceFinding {
  kind: 'c2pa' | 'png_ai_chunk' | 'xmp_digital_source' | 'software_tag' | 'camera_exif';
  label: string;
  detail: string;
  aiCertain: boolean;
  aiHint: boolean;
}

export interface ProvenanceResult {
  checked: boolean;
  format: 'jpeg' | 'png' | 'webp' | 'isobmff' | 'video' | 'unknown';
  hasC2pa: boolean;
  hasPngGenMetadata: boolean;
  digitalSourceType: string | null;
  generatorName: string | null;
  cameraMakeModel: string | null;
  aiVerified: boolean;
  aiHint: boolean;
  findings: ProvenanceFinding[];
  summary: string;
}

export interface ForensicSignals {
  highFreqAttenuation: number; // 0..1
  noiseUniformity: number; // 0..1
  saturationAnomaly: number; // 0..1
  edgeMicroContrast: number; // 0..1
  flatColorRatio: number; // 0..1
}

export interface ForensicResult {
  engine: 'onnx' | 'canvas-forensic';
  modelTier: ModelTier | 'builtin';
  aiProbability: number; // 0..1
  confidence: number; // 0..1
  mediaType: MediaType;
  signals: ForensicSignals;
  elapsedMs: number;
  embeddingDim?: number;
}

export interface VideoFrameSample {
  frameIndex: number;
  timestampSec: number;
  aiProbability: number;
  confidence: number;
  mediaType: MediaType;
  engine: 'onnx' | 'canvas-forensic';
}

export interface DeepCheckResult {
  ok: boolean;
  offlineFallback: boolean;
  aiProbability?: number;
  provider?: string;
  explanation?: string;
  error?: string;
}

export interface ContributeResult {
  ok: boolean;
  appliedLive: boolean;
  statusLabel: string;
  submissionId?: string;
  error?: string;
}

export interface ActiveTabInspection {
  imageUrl?: string;
  imageBase64Jpeg?: string;
  sha256Hex: string;
  mediaType: MediaType;
  sourceApp: string;
  localScore: number;
  pillLabel: string;
}

export interface CalibratedVerdict {
  targetKind: 'image' | 'video';
  state: CalibratedState;
  pillLabel: string;
  aiPercent: number;
  provenance: ProvenanceResult;
  forensic: ForensicResult;
  deepCheck: DeepCheckResult | null;
  modeUsed: ScanMode;
  explanation: string;
  videoFrames?: VideoFrameSample[];
}

export interface TabScanStats {
  hostname: string;
  scanned: number;
  verifiedAi: number;
  likelyAi: number;
  uncertain: number;
  likelyReal: number;
}

export type RuntimeRequest =
  | { type: 'FETCH_IMAGE_BYTES'; url: string }
  | {
      type: 'DEEP_CHECK_IMAGE';
      imageUrl: string;
      sha256Hex: string;
      imageBase64Jpeg?: string;
      width: number;
      height: number;
      mediaType: MediaType;
      localScore: number;
    }
  | { type: 'FETCH_DEVICE_PROFILE'; token?: string }
  | {
      type: 'CONTRIBUTE_MEDIA';
      label: 'real' | 'ai';
      imageBase64Jpeg?: string;
      imageUrl?: string;
      sha256Hex: string;
      mediaType: MediaType;
      sourceApp: string;
      localScore: number;
    }
  | { type: 'SET_ACTIVE_INSPECTION'; inspection: ActiveTabInspection }
  | { type: 'GET_ACTIVE_INSPECTION'; tabId: number }
  | { type: 'CHECK_MODEL_MANIFEST'; force?: boolean }
  | { type: 'DOWNLOAD_MODEL'; tier: ModelTier }
  | { type: 'DISMISS_UPDATE_BANNER'; version: string }
  | { type: 'REPORT_TAB_STATS'; stats: TabScanStats }
  | { type: 'GET_TAB_STATS'; tabId: number }
  | { type: 'OPEN_OPTIONS' }
  | { type: 'PING' };

export type RuntimeResponse<T = unknown> =
  | { ok: true; data: T }
  | { ok: false; error: string };
