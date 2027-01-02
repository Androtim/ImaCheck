export type VerdictBand = 'VERIFIED_AI' | 'LIKELY_AI' | 'UNCERTAIN' | 'LIKELY_REAL';

export type MediaType =
  | 'photo'
  | 'screenshot_ui'
  | 'meme_text'
  | 'art_3d_game'
  | 'photo_of_screen';

export type DeepCheckMode = 'local_first' | 'auto_uncertain' | 'auto_always';

export type ModelTier = 'lite' | 'standard' | 'teacher';

export type UserRole = 'user' | 'contributor' | 'core_trusted' | 'admin';

export type ImageFormat = 'jpeg' | 'png' | 'webp' | 'unknown';

export type ProvenanceSignalKind =
  | 'c2pa'
  | 'synthid'
  | 'png_text'
  | 'xmp_iptc'
  | 'exif_software'
  | 'exif_camera';

export interface ProvenanceSignal {
  kind: ProvenanceSignalKind;
  source: string;
  label: string;
  value?: string;
  indicatesAi: boolean;
  confidence: number;
  generator?: string;
}

export type C2paSignatureStatus =
  | 'signed_structure_present'
  | 'unsigned_claim_only'
  | 'none';

export interface ProvenanceResult {
  format: ImageFormat;
  hasC2pa: boolean;
  c2paSignatureStatus?: C2paSignatureStatus;
  hasVerifiedAiProvenance: boolean;
  hasStrongAiMetadata: boolean;
  c2paClaims: string[];
  generators: string[];
  cameraHints: string[];
  pngTextEntries: Record<string, string>;
  signals: ProvenanceSignal[];
  summary: string;
}

export interface MlPrediction {
  aiProbability: number;
  confidence?: number;
  mediaType?: MediaType;
  modelVersion?: string;
  modelTier?: ModelTier;
  embedding?: number[];
  featuresSummary?: Record<string, number>;
}

export interface DeepCheckResult {
  aiProbability: number;
  confidence: number;
  hasSynthId?: boolean;
  synthIdConfidence?: number;
  mediaType?: MediaType;
  modelVersion?: string;
  modelTier?: ModelTier;
  explanation?: string;
  checkedAtMs?: number;
}

export interface CombinedVerdict {
  band: VerdictBand;
  aiProbability: number;
  confidence: number;
  mediaType: MediaType;
  basis: 'provenance' | 'deep_check' | 'local_ml' | 'hybrid';
  caveats: string[];
  reasons: string[];
  provenance: ProvenanceResult;
  usedDeepCheck: boolean;
}

export interface DeepCheckEscalationDecision {
  shouldEscalate: boolean;
  reason:
    | 'offline_fallback'
    | 'quota_exhausted_fallback'
    | 'already_deep_checked'
    | 'local_first_mode'
    | 'auto_uncertain_triggered'
    | 'auto_uncertain_confident_skip'
    | 'auto_always_triggered';
  effectiveMode: DeepCheckMode;
}

export interface ModelManifest {
  version: string;
  tier: ModelTier;
  sequenceNumber: number;
  sizeBytes: number;
  sha256?: string;
  downloadUrl?: string;
  releasedAtMs: number;
  releaseNotes?: string;
}

export interface LocalModelState {
  installedVersion: string | null;
  installedSequence: number;
  tier: ModelTier;
  lastPromptedAtMs: number | null;
  dismissedVersion: string | null;
  wifiOnly: boolean;
  isOnWifi?: boolean;
}

export interface ManualDownloadInfo {
  version: string;
  tier: ModelTier;
  sizeBytes: number;
  updatesBehind: number;
  downloadUrl?: string;
  sha256?: string;
}

export interface UpdatePromptDecision {
  shouldPrompt: boolean;
  reason:
    | 'up_to_date'
    | 'updates_behind_threshold'
    | 'cooldown_elapsed'
    | 'dismissed_version'
    | 'cooldown_active'
    | 'wifi_required';
  updatesBehind: number;
  hoursSinceLastPrompt: number | null;
  canDownloadManually: boolean;
  manualDownload: ManualDownloadInfo;
}

export interface SubmissionRecord {
  id: string;
  createdAtMs: number;
  submittedByRole: UserRole;
  label: 0 | 1;
  mediaType: MediaType;
  imageSha256?: string;
  embedding?: number[];
  predictedVerdict?: VerdictBand;
  aiProbability?: number;
  metadataStripped: boolean;
  provenanceSummary?: string;
  notes?: string;
  unlearned?: boolean;
}

export type TemporalConsistencyFlag =
  | 'consistent'
  | 'flicker_detected'
  | 'splice_suspected'
  | 'insufficient_frames';

export interface TemporalConsistencyMetrics {
  framesAnalyzed: number;
  meanEmbeddingJump: number;
  maxEmbeddingJump: number;
  maxJumpTimestampSec: number | null;
  aiProbabilityVolatility: number;
  temporalAnomalyScore: number;
  flag: TemporalConsistencyFlag;
  summary: string;
}

export interface VideoFrameSample {
  frameIndex: number;
  timestampSec: number;
  verdict: CombinedVerdict;
  aiProbability: number;
  mediaType: MediaType;
  embedding?: number[];
  features?: number[];
}

export type VideoFrameVerdict = VideoFrameSample;

export interface VideoSuspiciousSegment {
  startSec: number;
  endSec: number;
  peakAiProbability: number;
}

export interface VideoDetectionResult {
  verdict: VerdictBand;
  aiProbability: number;
  confidence: number;
  frameCount: number;
  suspiciousSegments: VideoSuspiciousSegment[];
  frames: VideoFrameSample[];
  dominantMediaType: MediaType;
  provenance?: ProvenanceResult;
  temporalConsistency?: TemporalConsistencyMetrics;
  caveats: string[];
  summary: string;
}

export type VideoVerdictResult = VideoDetectionResult;


