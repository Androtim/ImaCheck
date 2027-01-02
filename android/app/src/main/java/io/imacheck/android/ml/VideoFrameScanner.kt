package io.imacheck.android.ml

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.MediaType
import io.imacheck.android.model.MlScoreResult
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.SuspiciousSegment
import io.imacheck.android.model.VideoFrameScore
import io.imacheck.android.model.VideoScanResult
import io.imacheck.android.model.VideoTemporalConsistency
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin temporal aggregator for video keyframe scores:
 * - Computes evenly spaced sample timestamps (up to 8 keyframes).
 * - Aggregates frame AI probabilities with trimmed-mean + peak-suspicion voting so both
 *   fully synthetic clips AND localized deepfake splices are caught reliably.
 * - Groups contiguous suspicious frames into timestamp segments.
 */
object VideoTemporalAggregator {

    const val DEFAULT_MAX_KEYFRAMES = 8
    const val SUSPICIOUS_FRAME_THRESHOLD = 0.62f
    const val PEAK_SUSPICION_THRESHOLD = 0.72f
    const val STRONG_AI_FRAME_THRESHOLD = 0.68f

    /**
     * Generates up to [maxFrames] evenly spaced timestamps in milliseconds across [durationMs].
     * Uses inset sampling (avoiding black fade-in / fade-out frames at 0% and 100%) when duration >= 1s.
     */
    fun computeSampleTimestampsMs(
        durationMs: Long,
        maxFrames: Int = DEFAULT_MAX_KEYFRAMES,
    ): List<Long> {
        val targetCount = maxFrames.coerceIn(1, DEFAULT_MAX_KEYFRAMES)
        if (durationMs <= 0L) return listOf(0L)
        if (durationMs < 1_000L || targetCount == 1) {
            return listOf(durationMs / 2L)
        }
        val frameCount = min(targetCount, max(2, (durationMs / 750L).toInt().coerceAtLeast(2)))
        val startMs = (durationMs * 0.06).toLong()
        val endMs = (durationMs * 0.94).toLong().coerceAtLeast(startMs)
        if (frameCount == 1 || endMs == startMs) return listOf(startMs)
        val step = (endMs - startMs).toDouble() / (frameCount - 1).toDouble()
        return List(frameCount) { idx ->
            (startMs + (step * idx).toLong()).coerceIn(0L, durationMs)
        }.distinct()
    }

    /**
     * Trimmed mean: when 4+ samples exist, drops the single lowest and single highest probability
     * to reject isolated compression artifacts or fade frames.
     */
    fun computeTrimmedMean(probabilities: List<Float>): Float {
        if (probabilities.isEmpty()) return 0f
        val sorted = probabilities.map { it.coerceIn(0f, 1f) }.sorted()
        val slice = if (sorted.size >= 4) sorted.subList(1, sorted.size - 1) else sorted
        return slice.sum() / slice.size.toFloat()
    }

    /**
     * Groups contiguous sampled frames whose AI probability >= [suspiciousThreshold] into
     * timestamp segments `[startMs, endMs]`.
     */
    fun extractSuspiciousSegments(
        frameScores: List<VideoFrameScore>,
        durationMs: Long,
        suspiciousThreshold: Float = SUSPICIOUS_FRAME_THRESHOLD,
    ): List<SuspiciousSegment> {
        if (frameScores.isEmpty()) return emptyList()
        val ordered = frameScores.sortedBy { it.timestampMs }
        val stepHalfMs = if (ordered.size >= 2) {
            ((ordered.last().timestampMs - ordered.first().timestampMs) / (ordered.size - 1) / 2L)
                .coerceAtLeast(250L)
        } else {
            500L
        }

        val segments = mutableListOf<SuspiciousSegment>()
        var current = mutableListOf<VideoFrameScore>()

        fun flush() {
            if (current.isEmpty()) return
            val rawStart = current.first().timestampMs
            val rawEnd = current.last().timestampMs
            val segStart = (rawStart - stepHalfMs).coerceAtLeast(0L)
            val segEnd = if (durationMs > 0L) {
                (rawEnd + stepHalfMs).coerceAtMost(durationMs)
            } else {
                rawEnd + stepHalfMs
            }
            val peak = current.maxOf { it.aiProbability }
            val mean = current.map { it.aiProbability }.average().toFloat()
            segments += SuspiciousSegment(
                startMs = segStart,
                endMs = segEnd,
                peakAiProbability = peak,
                meanAiProbability = mean,
                frameCount = current.size,
            )
            current = mutableListOf()
        }

        for (frame in ordered) {
            if (frame.aiProbability >= suspiciousThreshold) {
                current += frame
            } else {
                flush()
            }
        }
        flush()
        return segments
    }

    /**
     * Combines trimmed-mean with peak-suspicion voting:
     * - Base score is trimmed mean across all keyframes.
     * - Peak-suspicion voting blends peak AI probability when localized synthetic frames spike
     *   above [PEAK_SUSPICION_THRESHOLD], plus a consensus vote boost when >= 2 frames vote AI.
     */
    fun aggregate(
        frameScores: List<VideoFrameScore>,
        durationMs: Long,
        provenance: ProvenanceReport = ProvenanceReport(
            format = "video",
            summary = "Video keyframe scan (container provenance not embedded).",
        ),
        engineName: String = "Video Keyframe Ensemble",
        delegateUsed: String = "On-Device",
    ): VideoScanResult {
        if (frameScores.isEmpty()) {
            val emptyMl = MlScoreResult(
                engineName = engineName,
                aiProbability = 0.5f,
                confidence = 0.2f,
                mediaType = MediaType.PHOTO,
                delegateUsed = delegateUsed,
                elapsedMs = 0L,
            )
            return VideoScanResult(
                durationMs = durationMs,
                sampledFrames = 0,
                frameScores = emptyList(),
                suspiciousSegments = emptyList(),
                trimmedMeanAiProb = 0.5f,
                peakAiProb = 0.5f,
                aggregatedAiProb = 0.5f,
                verdict = OnnxDetectorEngine.calibrateVerdict(provenance, emptyMl),
            )
        }

        val probs = frameScores.map { it.aiProbability.coerceIn(0f, 1f) }
        val trimmedMean = computeTrimmedMean(probs)
        val peak = probs.maxOrNull() ?: 0f
        val suspiciousProbs = probs.filter { it >= STRONG_AI_FRAME_THRESHOLD }
        val suspiciousVotes = suspiciousProbs.size
        val voteRatio = suspiciousVotes.toFloat() / probs.size.toFloat()

        // Blend trimmed mean with peak-suspicion voting
        var aggregated = when {
            peak >= PEAK_SUSPICION_THRESHOLD && suspiciousVotes >= 2 -> {
                // Multiple high-suspicion keyframes: peak-suspicion + suspicious-cluster consensus
                val suspiciousMean = suspiciousProbs.average().toFloat()
                0.30f * trimmedMean + 0.45f * peak + 0.25f * suspiciousMean
            }
            peak >= PEAK_SUSPICION_THRESHOLD -> {
                // Single localized peak (possible short splice or artifact): conservative peak-aware blend
                0.60f * trimmedMean + 0.40f * peak
            }
            else -> {
                0.85f * trimmedMean + 0.15f * peak
            }
        }.coerceIn(0f, 1f)

        // If majority of frames vote AI, prevent trimmed mean dilution below suspicious boundary
        if (voteRatio >= 0.5f && aggregated < 0.70f) {
            aggregated = max(aggregated, 0.70f)
        }

        val segments = extractSuspiciousSegments(frameScores, durationMs)
        val totalElapsed = frameScores.sumOf { it.elapsedMs }
        val dominantMedia = frameScores
            .groupingBy { it.mediaType }
            .eachCount()
            .maxByOrNull { it.value }
            ?.key ?: MediaType.PHOTO

        val ml = MlScoreResult(
            engineName = "$engineName (${frameScores.size} frames)",
            aiProbability = aggregated,
            confidence = (0.45f + abs(aggregated - 0.5f) * 0.9f).coerceIn(0f, 1f),
            mediaType = dominantMedia,
            delegateUsed = delegateUsed,
            elapsedMs = totalElapsed,
        )
        val baseVerdict = OnnxDetectorEngine.calibrateVerdict(provenance, ml)
        val segmentSummary = if (segments.isEmpty()) {
            "No suspicious timestamp segments detected."
        } else {
            val formatted = segments.joinToString(", ") { seg ->
                "${formatTimestampMs(seg.startMs)}–${formatTimestampMs(seg.endMs)}"
            }
            "Suspicious segments: $formatted"
        }

        val orderedFrames = frameScores.sortedBy { it.timestampMs }
        val temporalConsistency = computeTemporalConsistency(orderedFrames)

        val verdict = baseVerdict.copy(
            explanation = "${frameScores.size} keyframes · trimmed ${(trimmedMean * 100).toInt()}% · " +
                "peak ${(peak * 100).toInt()}% · $segmentSummary",
        )

        return VideoScanResult(
            durationMs = durationMs,
            sampledFrames = frameScores.size,
            frameScores = orderedFrames,
            suspiciousSegments = segments,
            trimmedMeanAiProb = trimmedMean,
            peakAiProb = peak,
            aggregatedAiProb = aggregated,
            verdict = verdict,
            temporalConsistency = temporalConsistency,
        )
    }

    /**
     * Analyzes inter-frame 64-dim L2 embedding cosine jumps and frame-to-frame AI probability
     * volatility across chronologically ordered keyframes to flag:
     * - `splice_suspected`: abrupt localized representation/score discontinuity at a specific timestamp
     * - `flicker_detected`: sustained high frame-to-frame instability (common in diffusion videos)
     * - `consistent`: smooth, temporally coherent frame-to-frame progression
     */
    fun computeTemporalConsistency(
        orderedFrames: List<VideoFrameScore>,
    ): VideoTemporalConsistency {
        if (orderedFrames.size < 2) {
            return VideoTemporalConsistency(
                temporalFlag = "consistent",
                temporalSummary = "Too few frames for inter-frame temporal comparison.",
            )
        }

        val embJumps = mutableListOf<Pair<Float, Float>>() // (jump, timestampSec)
        val probDeltas = mutableListOf<Pair<Float, Float>>() // (absDelta, timestampSec)

        for (i in 1 until orderedFrames.size) {
            val prev = orderedFrames[i - 1]
            val curr = orderedFrames[i]
            val tsSec = curr.timestampMs / 1000f

            val deltaP = abs(curr.aiProbability.coerceIn(0f, 1f) - prev.aiProbability.coerceIn(0f, 1f))
            probDeltas += deltaP to tsSec

            if (prev.embedding.isNotEmpty() && prev.embedding.size == curr.embedding.size) {
                val cosDist = cosineDistance(prev.embedding, curr.embedding)
                embJumps += cosDist to tsSec
            }
        }

        val meanEmbJump = if (embJumps.isNotEmpty()) {
            embJumps.map { it.first }.average().toFloat()
        } else {
            0f
        }
        val maxEmbPair = embJumps.maxByOrNull { it.first }
        val maxEmbJump = maxEmbPair?.first ?: 0f

        val aiVolatility = if (probDeltas.isNotEmpty()) {
            probDeltas.map { it.first }.average().toFloat()
        } else {
            0f
        }
        val maxProbPair = probDeltas.maxByOrNull { it.first }
        val maxProbJump = maxProbPair?.first ?: 0f

        val maxJumpTs = maxEmbPair?.second ?: maxProbPair?.second

        val isSplice = (
            (maxEmbJump >= 0.45f && maxEmbJump >= max(0.05f, meanEmbJump) * 1.75f) ||
                (maxProbJump >= 0.42f && aiVolatility < 0.25f)
            )
        val isFlicker = !isSplice && (aiVolatility >= 0.22f || meanEmbJump >= 0.32f)

        val flag = when {
            isSplice -> "splice_suspected"
            isFlicker -> "flicker_detected"
            else -> "consistent"
        }

        val summary = when (flag) {
            "splice_suspected" -> {
                val atSec = "%.1f".format(maxJumpTs ?: 0f)
                "Abrupt inter-frame jump around ${atSec}s (possible splice or edit)."
            }
            "flicker_detected" ->
                "Elevated frame-to-frame instability (volatility ${(aiVolatility * 100).toInt()}%, common in AI video flicker)."
            else ->
                "Consistent frame-to-frame visual representation."
        }

        return VideoTemporalConsistency(
            meanEmbeddingJump = meanEmbJump,
            maxEmbeddingJump = maxEmbJump,
            maxJumpTimestampSec = maxJumpTs,
            aiProbabilityVolatility = aiVolatility,
            temporalFlag = flag,
            temporalSummary = summary,
        )
    }

    private fun cosineDistance(a: List<Float>, b: List<Float>): Float {
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        val denom = sqrt(normA) * sqrt(normB)
        if (denom < 1e-8) return 0f
        val sim = (dot / denom).toFloat().coerceIn(-1f, 1f)
        return (1f - sim).coerceIn(0f, 2f)
    }

    fun formatTimestampMs(ms: Long): String {
        val totalSec = (ms / 1000L).coerceAtLeast(0L)
        val mins = totalSec / 60L
        val secs = totalSec % 60L
        val tenths = ((ms % 1000L) / 100L).coerceIn(0L, 9L)
        return "%d:%02d.%d".format(mins, secs, tenths)
    }
}

/**
 * Extracts up to 8 evenly spaced keyframes from any Android video URI using
 * [MediaMetadataRetriever], scores each frame through [OnnxDetectorEngine], and aggregates
 * temporal results via [VideoTemporalAggregator].
 */
class VideoFrameScanner(
    private val context: Context,
    private val detectorEngine: OnnxDetectorEngine,
) {
    suspend fun extractThumbnail(uri: Uri): android.graphics.Bitmap? = withContext(Dispatchers.IO) {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever
                .extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull()
                ?.coerceAtLeast(0L) ?: 0L
            val targetUs = if (durationMs > 1_000L) (durationMs * 150L) else 0L
            retriever.getFrameAtTime(targetUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST)
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { retriever.release() }
        }
    }

    suspend fun scanVideoUri(
        uri: Uri,
        prefs: AppPreferences,
        maxFrames: Int = VideoTemporalAggregator.DEFAULT_MAX_KEYFRAMES,
    ): Result<VideoScanResult> = withContext(Dispatchers.IO) {
        runCatching {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(context, uri)
                val durationMs = retriever
                    .extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull()
                    ?.coerceAtLeast(0L) ?: 0L

                val sampleTimesMs = VideoTemporalAggregator.computeSampleTimestampsMs(
                    durationMs = durationMs,
                    maxFrames = maxFrames,
                )

                val frameScores = mutableListOf<VideoFrameScore>()
                var delegateUsed = "On-Device"

                for (tsMs in sampleTimesMs) {
                    val bitmap = retriever.getFrameAtTime(
                        tsMs * 1_000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                    ) ?: retriever.getFrameAtTime(
                        tsMs * 1_000L,
                        MediaMetadataRetriever.OPTION_CLOSEST,
                    ) ?: continue

                    try {
                        val frameVerdict = detectorEngine.analyzeBitmap(
                            bitmap = bitmap,
                            provenance = ProvenanceReport(format = "video_frame"),
                            prefs = prefs.copy(skipHomescreenGatekeeper = false),
                            multiCrop = false,
                        )
                        delegateUsed = frameVerdict.mlScore.delegateUsed
                        frameScores += VideoFrameScore(
                            timestampMs = tsMs,
                            aiProbability = frameVerdict.mlScore.aiProbability,
                            state = frameVerdict.state,
                            mediaType = frameVerdict.mlScore.mediaType,
                            elapsedMs = frameVerdict.mlScore.elapsedMs,
                            embedding = frameVerdict.mlScore.embedding,
                        )
                    } finally {
                        bitmap.recycle()
                    }
                }

                check(frameScores.isNotEmpty()) {
                    "Unable to decode video keyframes from the selected stream."
                }

                VideoTemporalAggregator.aggregate(
                    frameScores = frameScores,
                    durationMs = durationMs,
                    provenance = ProvenanceReport(
                        format = "video",
                        summary = "Analyzed ${frameScores.size} evenly spaced keyframes (${VideoTemporalAggregator.formatTimestampMs(durationMs)} duration).",
                    ),
                    delegateUsed = delegateUsed,
                )
            } finally {
                runCatching { retriever.release() }
            }
        }
    }
}
