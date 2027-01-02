package io.imacheck.android.model

import io.imacheck.android.BuildConfig

enum class CalibratedState(val pillPrefix: String) {
    VERIFIED_AI("Verified AI"),
    LIKELY_AI("Likely AI"),
    UNCERTAIN("Uncertain"),
    LIKELY_REAL("Likely Real"),
}

enum class MediaType(val label: String) {
    PHOTO("Photo"),
    SCREENSHOT_UI("Screenshot/UI"),
    MEME("Meme"),
    GAME_3D("3D/Game"),
    HOMESCREEN_UI("Homescreen/UI"),
}

enum class ModelTier(
    val id: String,
    val displayName: String,
    val fileName: String,
    val approxSizeMb: Int,
) {
    LITE("lite", "Lite (~13 MB)", "imacheck_lite.onnx", 13),
    STANDARD("standard", "Standard (~33 MB)", "imacheck_standard.onnx", 33),
}

enum class ScanMode(val label: String) {
    LOCAL_FIRST("Local-first (On-device only)"),
    AUTO_UNCERTAIN("Auto Deep Check (Uncertain only)"),
    AUTO_ALWAYS("Auto Deep Check (Always)"),
}

enum class UpdateChannel(val label: String) {
    STABLE("Stable"),
    BETA("Beta"),
}

data class ProvenanceFinding(
    val kind: String,
    val title: String,
    val detail: String,
    val isAiVerified: Boolean,
)

data class ProvenanceReport(
    val format: String = "unknown",
    val hasC2pa: Boolean = false,
    val c2paSignatureStatus: String = "none", // "signed_structure_present" | "unsigned_claim_only" | "none"
    val hasPngGenMetadata: Boolean = false,
    val digitalSourceType: String? = null,
    val generatorName: String? = null,
    val cameraMakeModel: String? = null,
    val hasGpsExif: Boolean = false,
    val aiVerified: Boolean = false,
    val aiHint: Boolean = false,
    val findings: List<ProvenanceFinding> = emptyList(),
    val summary: String = "No C2PA or AI metadata detected.",
)

data class MlScoreResult(
    val engineName: String,
    val aiProbability: Float,
    val confidence: Float,
    val mediaType: MediaType,
    val delegateUsed: String,
    val elapsedMs: Long,
    val skippedAsHomescreenUi: Boolean = false,
    val sourceWidth: Int = 0,
    val sourceHeight: Int = 0,
    val cropCount: Int = 1,
    val nativeResolutionCrops: Int = 0,
    val embedding: List<Float> = emptyList(),
    val modelTierLabel: String? = null,
    val modelVersion: String? = null,
)

data class VerdictResult(
    val state: CalibratedState,
    val pillLabel: String,
    val aiPercent: Int,
    val provenance: ProvenanceReport,
    val mlScore: MlScoreResult,
    val explanation: String,
    val timestampMs: Long = System.currentTimeMillis(),
)

data class VideoFrameScore(
    val timestampMs: Long,
    val aiProbability: Float,
    val state: CalibratedState,
    val mediaType: MediaType,
    val elapsedMs: Long,
    val embedding: List<Float> = emptyList(),
)

data class SuspiciousSegment(
    val startMs: Long,
    val endMs: Long,
    val peakAiProbability: Float,
    val meanAiProbability: Float,
    val frameCount: Int,
)

data class VideoTemporalConsistency(
    val meanEmbeddingJump: Float = 0f,
    val maxEmbeddingJump: Float = 0f,
    val maxJumpTimestampSec: Float? = null,
    val aiProbabilityVolatility: Float = 0f,
    val temporalFlag: String = "consistent", // "consistent" | "flicker_detected" | "splice_suspected"
    val temporalSummary: String = "Consistent frame-to-frame visual representation.",
)

data class VideoScanResult(
    val durationMs: Long,
    val sampledFrames: Int,
    val frameScores: List<VideoFrameScore>,
    val suspiciousSegments: List<SuspiciousSegment>,
    val trimmedMeanAiProb: Float,
    val peakAiProb: Float,
    val aggregatedAiProb: Float,
    val verdict: VerdictResult,
    val temporalConsistency: VideoTemporalConsistency = VideoTemporalConsistency(),
)

data class ModelManifestInfo(
    val latestVersion: String,
    val updatesBehind: Int,
    val releaseNotes: String,
    val liteUrl: String,
    val liteSha256: String,
    val standardUrl: String,
    val standardSha256: String,
    val liteSizeBytes: Long = 0L,
    val standardSizeBytes: Long = 0L,
)

data class AppPreferences(
    val scanMode: ScanMode = ScanMode.LOCAL_FIRST,
    val modelTier: ModelTier = ModelTier.LITE,
    val useHardwareAcceleration: Boolean = true,
    val skipHomescreenGatekeeper: Boolean = true,
    val deepCheckServerUrl: String = DEFAULT_DEEP_CHECK_URL,
    val deepCheckConsentGranted: Boolean = false,
    val modelManifestUrl: String = DEFAULT_MODEL_MANIFEST_URL,
    val installedModelVersion: String? = BUNDLED_MODEL_VERSION,
    val lastModelCheckAtMs: Long = 0L,
    val lastUpdatePromptAtMs: Long = 0L,
    val dismissedUpdateVersion: String? = null,
    val disclosureAccepted: Boolean = false,
    val updateChannel: UpdateChannel = defaultUpdateChannel(),
    val deviceToken: String? = null,
    val accountEmail: String? = null,
    val accountRole: String? = null,
    val allowedPackages: Set<String> = DEFAULT_ALLOWED_PACKAGES,
) {
    companion object {
        const val BUNDLED_MODEL_VERSION = "2.0.0"
        const val DEFAULT_DEEP_CHECK_URL =
            "https://imacheck-app.cloud.run/api/deep-check"
        const val DEFAULT_MODEL_MANIFEST_URL =
            "https://imacheck-app.cloud.run/api/models/manifest"

        fun defaultUpdateChannel(versionName: String = BuildConfig.VERSION_NAME): UpdateChannel {
            val lower = versionName.lowercase()
            return if (lower.contains("beta") || lower.contains("alpha") || lower.contains("rc")) {
                UpdateChannel.BETA
            } else {
                UpdateChannel.STABLE
            }
        }

        val DEFAULT_ALLOWED_PACKAGES = setOf(
            "com.instagram.android",
            "com.twitter.android",
            "com.reddit.frontpage",
            "com.zhiliaoapp.musically",
            "com.google.android.youtube",
            "com.android.chrome",
            "org.mozilla.firefox",
            "com.whatsapp",
        )
    }
}
