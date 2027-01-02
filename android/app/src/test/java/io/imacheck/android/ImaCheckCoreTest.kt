package io.imacheck.android

import androidx.compose.ui.geometry.Offset
import androidx.exifinterface.media.ExifInterface
import io.imacheck.android.camera.AutoRectDetector
import io.imacheck.android.camera.BitmapOrientationHelper
import io.imacheck.android.camera.DetectedQuad
import io.imacheck.android.camera.NormPoint
import io.imacheck.android.camera.PerspectiveWarpProcessor
import io.imacheck.android.camera.QuadSmoother
import io.imacheck.android.ml.DeepCheckClient
import io.imacheck.android.ml.OnnxDetectorEngine
import io.imacheck.android.ml.VideoTemporalAggregator
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.CalibratedState
import io.imacheck.android.model.MediaType
import io.imacheck.android.model.MlScoreResult
import io.imacheck.android.model.ModelManifestInfo
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.ScanMode
import io.imacheck.android.model.UpdateChannel
import io.imacheck.android.model.VideoFrameScore
import io.imacheck.android.network.AccountAdminClient
import io.imacheck.android.network.ConsolidationNextPlan
import io.imacheck.android.overlay.FloatingOverlayService
import io.imacheck.android.overlay.SilentCaptureGate
import io.imacheck.android.overlay.SilentScreenCaptureProvider
import io.imacheck.android.provenance.LocalProvenanceReader
import io.imacheck.android.updater.AppUpdater
import io.imacheck.android.updater.GitHubReleaseCandidate
import io.imacheck.android.updater.SemVer
import io.imacheck.android.updater.UpdateCheckOutcome
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.util.zip.CRC32
import kotlin.math.sqrt

class ImaCheckCoreTest {

    private val provenanceReader = LocalProvenanceReader()

    // -------------------------------------------------------------------------
    // 1. LocalProvenanceReader: ComfyUI PNG tEXt, C2PA caBX, EXIF/GPS Stripping
    // -------------------------------------------------------------------------

    @Test
    fun provenanceReader_detectsSyntheticComfyUiPngTextChunk() {
        val workflowJson = """{"3":{"class_type":"KSampler","inputs":{"seed":42,"model":"ComfyUI_flux"}}}"""
        val pngBytes = buildSyntheticPng(
            extraChunks = listOf(
                "tEXt" to ("workflow\u0000$workflowJson").toByteArray(StandardCharsets.UTF_8),
            ),
        )

        val report = provenanceReader.inspectBytes(pngBytes)

        assertEquals("png", report.format)
        assertTrue("Expected PNG generation metadata flag", report.hasPngGenMetadata)
        assertTrue("Expected aiVerified=true for ComfyUI PNG chunk", report.aiVerified)
        assertEquals("ComfyUI", report.generatorName)
        assertTrue(report.findings.any { it.kind == "png_ai_chunk" && it.isAiVerified })
    }

    @Test
    fun provenanceReader_detectsSignedC2paJumbfAndRejectsSpoofedBareClaim() {
        // 1. Structurally valid signed C2PA JUMBF (jumb + jumd + c2cl + c2cs with COSE_Sign1 0xD2 0x84 + X.509 DER 0x30 0x82)
        val signedJumbf = buildSignedC2paJumbfPayload(
            claimText = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia Adobe Firefly",
        )
        val signedPng = buildSyntheticPng(
            extraChunks = listOf("caBX" to signedJumbf),
        )
        val signedReport = provenanceReader.inspectBytes(signedPng)

        assertEquals("png", signedReport.format)
        assertTrue("Expected hasC2pa=true for signed caBX chunk", signedReport.hasC2pa)
        assertEquals("signed_structure_present", signedReport.c2paSignatureStatus)
        assertEquals("trainedalgorithmicmedia", signedReport.digitalSourceType)
        assertTrue("Expected aiVerified=true for signed C2PA structure", signedReport.aiVerified)
        assertTrue(signedReport.findings.any { it.kind == "c2pa" && it.isAiVerified })

        // 2. Spoofed bare "trainedAlgorithmicMedia" pasted in a plain JPEG COM comment (NO JUMBF/COSE/X.509)
        val spoofedJpeg = buildSyntheticJpegWithComment(
            "DigitalSourceType=trainedAlgorithmicMedia c2pa fake comment",
        )
        val spoofedReport = provenanceReader.inspectBytes(spoofedJpeg)
        assertEquals("jpeg", spoofedReport.format)
        assertEquals("unsigned_claim_only", spoofedReport.c2paSignatureStatus)
        assertFalse(
            "Bare spoofed trainedAlgorithmicMedia string MUST NOT trigger AI Verified",
            spoofedReport.aiVerified,
        )

        // 3. Unsigned caBX chunk without COSE_Sign1 / X.509 must also NOT trigger AI Verified
        val unsignedCabxPng = buildSyntheticPng(
            extraChunks = listOf(
                "caBX" to "jumb\u0000c2pa.assertions\u0000trainedAlgorithmicMedia".toByteArray(StandardCharsets.ISO_8859_1),
            ),
        )
        val unsignedReport = provenanceReader.inspectBytes(unsignedCabxPng)
        assertEquals("unsigned_claim_only", unsignedReport.c2paSignatureStatus)
        assertFalse("Unsigned caBX claim MUST NOT trigger AI Verified", unsignedReport.aiVerified)
    }

    @Test
    fun provenanceReader_detectsAndStripsExifAndGpsFromJpeg() {
        val jpegWithExifGps = buildSyntheticJpegWithExifAndGps()

        val before = provenanceReader.inspectBytes(jpegWithExifGps)
        assertEquals("jpeg", before.format)
        assertEquals("Leica M11", before.cameraMakeModel)
        assertTrue("Expected GPS EXIF to be detected before stripping", before.hasGpsExif)

        val stripped = provenanceReader.stripMetadataForContribution(jpegWithExifGps)
        assertNotNull("Expected stripped JPEG bytes", stripped)

        val after = provenanceReader.inspectBytes(stripped!!)
        assertEquals("jpeg", after.format)
        assertNull("Expected camera EXIF to be stripped", after.cameraMakeModel)
        assertFalse("Expected GPS EXIF to be stripped", after.hasGpsExif)
        assertTrue("Expected stripped output smaller than raw EXIF JPEG", stripped.size < jpegWithExifGps.size)
    }

    @Test
    fun provenanceReader_stripsPngTextAndC2paChunksCleanly() {
        val pngWithMeta = buildSyntheticPng(
            extraChunks = listOf(
                "tEXt" to "prompt\u0000{\"class_type\":\"CLIPTextEncode\"}".toByteArray(StandardCharsets.UTF_8),
                "caBX" to "c2pa trainedAlgorithmicMedia".toByteArray(StandardCharsets.ISO_8859_1),
            ),
        )

        val before = provenanceReader.inspectBytes(pngWithMeta)
        assertTrue(before.hasC2pa)
        assertTrue(before.hasPngGenMetadata)

        val stripped = provenanceReader.stripMetadataForContribution(pngWithMeta)
        assertNotNull(stripped)

        val after = provenanceReader.inspectBytes(stripped!!)
        assertEquals("png", after.format)
        assertFalse("Expected caBX chunk stripped", after.hasC2pa)
        assertFalse("Expected PNG gen metadata stripped", after.hasPngGenMetadata)
        assertFalse("Expected aiVerified cleared after metadata strip", after.aiVerified)
    }

    // -------------------------------------------------------------------------
    // 2. Verdict Calibration Math
    // -------------------------------------------------------------------------

    @Test
    fun calibration_verifiedAiProvenanceOverridesLowMlScore() {
        val provenance = ProvenanceReport(
            format = "png",
            hasPngGenMetadata = true,
            generatorName = "ComfyUI",
            aiVerified = true,
            aiHint = true,
            summary = "Verified AI provenance · ComfyUI",
        )
        val ml = MlScoreResult(
            engineName = "ONNX Lite",
            aiProbability = 0.12f,
            confidence = 0.80f,
            mediaType = MediaType.PHOTO,
            delegateUsed = "NNAPI/NPU",
            elapsedMs = 18L,
        )

        val verdict = OnnxDetectorEngine.calibrateVerdict(provenance, ml)

        assertEquals(CalibratedState.VERIFIED_AI, verdict.state)
        assertEquals("Verified AI", verdict.pillLabel)
        assertEquals(99, verdict.aiPercent)
    }

    @Test
    fun calibration_appliesThresholdsAndMetadataHintBoost() {
        val cleanProv = ProvenanceReport(format = "jpeg")
        val hintProv = ProvenanceReport(format = "jpeg", aiHint = true, generatorName = "Midjourney")

        val likelyReal = OnnxDetectorEngine.calibrateVerdict(
            cleanProv,
            sampleMl(0.22f),
        )
        assertEquals(CalibratedState.LIKELY_REAL, likelyReal.state)
        assertEquals("Likely Real", likelyReal.pillLabel)

        val uncertain = OnnxDetectorEngine.calibrateVerdict(
            cleanProv,
            sampleMl(0.51f),
        )
        assertEquals(CalibratedState.UNCERTAIN, uncertain.state)

        val likelyAi = OnnxDetectorEngine.calibrateVerdict(
            cleanProv,
            sampleMl(0.84f),
        )
        assertEquals(CalibratedState.LIKELY_AI, likelyAi.state)
        assertEquals("Likely AI 84%", likelyAi.pillLabel)

        // Hint boosts 0.52 + 0.22 = 0.74 -> LIKELY_AI
        val hinted = OnnxDetectorEngine.calibrateVerdict(
            hintProv,
            sampleMl(0.52f),
        )
        assertEquals(CalibratedState.LIKELY_AI, hinted.state)
        assertEquals(74, hinted.aiPercent)
    }

    // -------------------------------------------------------------------------
    // 3. Video Temporal Voting & Suspicious Segment Extraction
    // -------------------------------------------------------------------------

    @Test
    fun videoAggregator_computesUpToEightEvenlySpacedKeyframes() {
        val timestamps = VideoTemporalAggregator.computeSampleTimestampsMs(durationMs = 20_000L)
        assertEquals(8, timestamps.size)
        assertTrue("Expected first sample inset from 0ms", timestamps.first() > 0L)
        assertTrue("Expected last sample inset from end", timestamps.last() < 20_000L)
        for (i in 1 until timestamps.size) {
            assertTrue("Expected strictly increasing timestamps", timestamps[i] > timestamps[i - 1])
        }

        val shortClip = VideoTemporalAggregator.computeSampleTimestampsMs(durationMs = 600L)
        assertEquals(listOf(300L), shortClip)
    }

    @Test
    fun videoAggregator_trimmedMeanRejectsIsolatedOutliers() {
        // One extreme outlier (0.99) and one low outlier (0.02) dropped in 6-frame trimmed mean
        val probs = listOf(0.02f, 0.20f, 0.22f, 0.24f, 0.26f, 0.99f)
        val trimmed = VideoTemporalAggregator.computeTrimmedMean(probs)
        assertEquals(0.23f, trimmed, 0.001f)
    }

    @Test
    fun videoAggregator_peakSuspicionVotingFlagsLocalizedDeepfakeSplice() {
        // 8-frame video (16s) with a localized 3-frame AI splice from 6s to 10s
        val frames = listOf(
            frame(1_000L, 0.18f),
            frame(3_000L, 0.21f),
            frame(5_000L, 0.24f),
            frame(7_000L, 0.86f),
            frame(9_000L, 0.91f),
            frame(11_000L, 0.82f),
            frame(13_000L, 0.25f),
            frame(15_000L, 0.19f),
        )

        val result = VideoTemporalAggregator.aggregate(frames, durationMs = 16_000L)

        assertEquals(8, result.sampledFrames)
        assertEquals(0.91f, result.peakAiProb, 0.001f)
        assertEquals(CalibratedState.LIKELY_AI, result.verdict.state)
        assertEquals(1, result.suspiciousSegments.size)
        val seg = result.suspiciousSegments.first()
        assertEquals(3, seg.frameCount)
        assertEquals(0.91f, seg.peakAiProbability, 0.001f)
        assertTrue("Expected segment start <= 7000ms", seg.startMs <= 7_000L)
        assertTrue("Expected segment end >= 11000ms", seg.endMs >= 11_000L)
    }

    @Test
    fun videoAggregator_realVideoYieldsLikelyRealAndNoSuspiciousSegments() {
        val frames = List(8) { i ->
            frame((i + 1) * 1_500L, 0.14f + (i % 3) * 0.03f)
        }

        val result = VideoTemporalAggregator.aggregate(frames, durationMs = 13_500L)

        assertEquals(CalibratedState.LIKELY_REAL, result.verdict.state)
        assertTrue("Expected zero suspicious segments for real video", result.suspiciousSegments.isEmpty())
    }

    @Test
    fun videoAggregator_singleIsolatedSpikeProducesUncertainNotFalseAi() {
        val frames = listOf(
            frame(1_000L, 0.14f),
            frame(3_000L, 0.16f),
            frame(5_000L, 0.15f),
            frame(7_000L, 0.88f), // single isolated glitch/transition spike
            frame(9_000L, 0.15f),
            frame(11_000L, 0.17f),
            frame(13_000L, 0.14f),
            frame(15_000L, 0.16f),
        )

        val result = VideoTemporalAggregator.aggregate(frames, durationMs = 16_000L)

        assertEquals(CalibratedState.UNCERTAIN, result.verdict.state)
        assertEquals(1, result.suspiciousSegments.size)
        assertEquals(1, result.suspiciousSegments.first().frameCount)
    }

    // -------------------------------------------------------------------------
    // 4. 5-Update / 12-Hour Smart Model Update Policy
    // -------------------------------------------------------------------------

    @Test
    fun smartUpdatePolicy_respectsFiveUpdatesAndTwelveHourCadence() {
        val now = 1_750_000_000_000L
        val sixHoursAgo = now - (6L * 60L * 60L * 1000L)
        val thirteenHoursAgo = now - (13L * 60L * 60L * 1000L)

        val minorUpdateManifest = ModelManifestInfo(
            latestVersion = "2.1.0",
            updatesBehind = 2,
            releaseNotes = "Minor calibration",
            liteUrl = "https://models.imacheck.org/lite.onnx",
            liteSha256 = "",
            standardUrl = "https://models.imacheck.org/std.onnx",
            standardSha256 = "",
        )
        val majorBehindManifest = minorUpdateManifest.copy(latestVersion = "2.5.0", updatesBehind = 5)

        // Case A: <5 updates behind AND prompted 6h ago -> do NOT nag user
        val recentPrefs = AppPreferences(
            installedModelVersion = "2.0.0",
            lastUpdatePromptAtMs = sixHoursAgo,
        )
        assertFalse(
            "Should suppress banner when <5 updates behind and <12h since last prompt",
            OnnxDetectorEngine.shouldShowSmartUpdateBanner(recentPrefs, minorUpdateManifest, nowMs = now),
        )

        // Case B: >=5 updates behind -> show banner immediately even if prompted 6h ago
        assertTrue(
            "Should show banner when >=5 updates behind regardless of 12h cooldown",
            OnnxDetectorEngine.shouldShowSmartUpdateBanner(recentPrefs, majorBehindManifest, nowMs = now),
        )

        // Case C: <5 updates behind BUT >=12h elapsed -> show banner
        val stalePrefs = recentPrefs.copy(lastUpdatePromptAtMs = thirteenHoursAgo)
        assertTrue(
            "Should show banner after 12h cooldown elapses",
            OnnxDetectorEngine.shouldShowSmartUpdateBanner(stalePrefs, minorUpdateManifest, nowMs = now),
        )

        // Case D: Dismissed or already installed -> never show banner
        val dismissedPrefs = stalePrefs.copy(dismissedUpdateVersion = "2.5.0")
        assertFalse(
            OnnxDetectorEngine.shouldShowSmartUpdateBanner(dismissedPrefs, majorBehindManifest, nowMs = now),
        )
        val installedPrefs = stalePrefs.copy(installedModelVersion = "2.5.0")
        assertFalse(
            OnnxDetectorEngine.shouldShowSmartUpdateBanner(installedPrefs, majorBehindManifest, nowMs = now),
        )
    }

    @Test
    fun neuralMediaTypeHead_mapsAllFiveLogitClassesViaArgmax() {
        assertEquals(
            MediaType.PHOTO,
            OnnxDetectorEngine.classifyMediaTypeFromLogits(floatArrayOf(3.2f, -1.0f, -0.5f, 0.1f, 0.4f)),
        )
        assertEquals(
            MediaType.SCREENSHOT_UI,
            OnnxDetectorEngine.classifyMediaTypeFromLogits(floatArrayOf(-0.2f, 4.1f, 0.3f, -1.2f, 0.0f)),
        )
        assertEquals(
            MediaType.MEME,
            OnnxDetectorEngine.classifyMediaTypeFromLogits(floatArrayOf(0.1f, 0.2f, 2.9f, -0.4f, -0.8f)),
        )
        assertEquals(
            MediaType.GAME_3D,
            OnnxDetectorEngine.classifyMediaTypeFromLogits(floatArrayOf(-1.1f, 0.0f, 0.2f, 3.7f, 0.1f)),
        )
        // Class 4 = photo_of_screen -> mapped to MediaType.PHOTO
        assertEquals(
            MediaType.PHOTO,
            OnnxDetectorEngine.classifyMediaTypeFromLogits(floatArrayOf(0.2f, -0.3f, -0.4f, 0.1f, 2.8f)),
        )
        assertNull(OnnxDetectorEngine.classifyMediaTypeFromLogits(floatArrayOf(1.0f, 2.0f)))
    }

    @Test
    fun manifestUrlResolver_resolvesRelativePathsAgainstOriginAndPreservesAbsoluteUrls() {
        val manifestUrl = AppPreferences.DEFAULT_MODEL_MANIFEST_URL
        assertEquals(
            "https://imacheck-app.cloud.run/models/imacheck-lite-v2.0.0.onnx",
            OnnxDetectorEngine.resolveManifestAssetUrl(manifestUrl, "/models/imacheck-lite-v2.0.0.onnx"),
        )
        assertEquals(
            "https://cdn.example.org/models/imacheck-standard.onnx",
            OnnxDetectorEngine.resolveManifestAssetUrl(manifestUrl, "https://cdn.example.org/models/imacheck-standard.onnx"),
        )
        assertEquals("2.0.0", AppPreferences().installedModelVersion)
    }

    // -------------------------------------------------------------------------
    // 5. Aspect-Preserving Resize & Native-Resolution 3-Crop Tiling Math
    // -------------------------------------------------------------------------

    @Test
    fun cropTiling_aspectPreservingCenterSquareNeverDistorts() {
        val portrait = OnnxDetectorEngine.computeAspectPreservingCenterSquare(1080, 1920)
        assertEquals(OnnxDetectorEngine.CropRect(left = 0, top = 420, width = 1080, height = 1080), portrait)

        val landscape = OnnxDetectorEngine.computeAspectPreservingCenterSquare(1920, 1080)
        assertEquals(OnnxDetectorEngine.CropRect(left = 420, top = 0, width = 1080, height = 1080), landscape)

        val square = OnnxDetectorEngine.computeAspectPreservingCenterSquare(512, 512)
        assertEquals(OnnxDetectorEngine.CropRect(left = 0, top = 0, width = 512, height = 512), square)
    }

    @Test
    fun cropTiling_nativeCandidateCoordinatesAndVarianceSelection() {
        // 9:16 portrait (1080x1920) -> 5 distinct in-bounds 224x224 native 1:1 tiles
        val portraitCandidates = OnnxDetectorEngine.computeNativeCandidateCrops(1080, 1920, inputSize = 224)
        assertEquals(5, portraitCandidates.size)
        portraitCandidates.forEach { r ->
            assertEquals(224, r.width)
            assertEquals(224, r.height)
            assertTrue("left out of bounds: $r", r.left >= 0 && r.left + r.width <= 1080)
            assertTrue("top out of bounds: $r", r.top >= 0 && r.top + r.height <= 1920)
        }

        // 16:9 landscape (1920x1080) -> 5 distinct in-bounds 224x224 native 1:1 tiles
        val landscapeCandidates = OnnxDetectorEngine.computeNativeCandidateCrops(1920, 1080, inputSize = 224)
        assertEquals(5, landscapeCandidates.size)
        landscapeCandidates.forEach { r ->
            assertEquals(224, r.width)
            assertEquals(224, r.height)
            assertTrue("left out of bounds: $r", r.left >= 0 && r.left + r.width <= 1920)
            assertTrue("top out of bounds: $r", r.top >= 0 && r.top + r.height <= 1080)
        }

        // Image too small (240x240 <= 224 * 1.15 = 257.6) -> no extra native crops
        val small = OnnxDetectorEngine.computeNativeCandidateCrops(240, 240, inputSize = 224)
        assertTrue(small.isEmpty())

        // Variance ranking picks top-2 detail tiles and skips flat regions
        val selected = OnnxDetectorEngine.selectTopDetailCrops(
            candidates = portraitCandidates,
            varianceScores = listOf(0.05f, 0.01f, 0.42f, 0.02f, 0.31f),
            count = 2,
        )
        assertEquals(listOf(portraitCandidates[2], portraitCandidates[4]), selected)
    }

    @Test
    fun cropTiling_multiCropFusionWeightsLogitsAndNormalizesEmbedding() {
        val fused = OnnxDetectorEngine.fuseMultiCropOutputs(
            globalAiLogit = 1.0f,
            nativeAiLogits = listOf(2.0f, 4.0f), // mean = 3.0 -> 0.45*1 + 0.55*3 = 2.10
            globalMediaLogits = floatArrayOf(1.0f, 0.0f, -1.0f, 2.0f, 0.5f),
            nativeMediaLogits = listOf(
                floatArrayOf(0.0f, 2.0f, 1.0f, 0.0f, 1.5f),
                floatArrayOf(2.0f, 0.0f, 1.0f, 2.0f, 0.5f),
            ), // native mean = [1.0, 1.0, 1.0, 1.0, 1.0]
            globalEmbedding = floatArrayOf(3.0f, 0.0f, 0.0f),
            nativeEmbeddings = listOf(
                floatArrayOf(0.0f, 4.0f, 0.0f),
                floatArrayOf(0.0f, 0.0f, 0.0f),
            ),
        )

        assertEquals(2.10f, fused.aiLogit, 0.0001f)
        assertNotNull(fused.mediaLogits)
        // 0.60 * [1.0, 0.0, -1.0, 2.0, 0.5] + 0.40 * [1.0, 1.0, 1.0, 1.0, 1.0]
        assertEquals(1.00f, fused.mediaLogits!![0], 0.0001f)
        assertEquals(0.40f, fused.mediaLogits!![1], 0.0001f)
        assertEquals(-0.20f, fused.mediaLogits!![2], 0.0001f)
        assertEquals(1.60f, fused.mediaLogits!![3], 0.0001f)
        assertEquals(0.70f, fused.mediaLogits!![4], 0.0001f)

        val emb = fused.embedding
        assertNotNull(emb)
        val norm = sqrt(emb!!.fold(0.0) { acc, v -> acc + (v * v) }).toFloat()
        assertEquals("Expected L2-normalized unit embedding", 1.0f, norm, 0.0001f)
        assertEquals(0.6f, emb[0], 0.001f)
        assertEquals(0.8f, emb[1], 0.001f)
    }

    @Test
    fun batteryProtection_idleAutoStopTriggersAfterSixtySeconds() {
        val start = 100_000L
        assertFalse(FloatingOverlayService.shouldTriggerIdleAutoStop(0L, start + 120_000L))
        assertFalse(FloatingOverlayService.shouldTriggerIdleAutoStop(start, start + 59_999L))
        assertTrue(FloatingOverlayService.shouldTriggerIdleAutoStop(start, start + 60_000L))
    }

    // -------------------------------------------------------------------------
    // 6. In-App Self-Updater: SemVer Ordering & Stable / Beta Channel Filtering
    // -------------------------------------------------------------------------

    @Test
    fun semVer_parsesAndOrdersStableAndPreReleaseVersions() {
        val v1Beta2 = SemVer.parse("v1.0.0-beta.2")!!
        val v1Beta3 = SemVer.parse("1.0.0-beta.3")!!
        val v2Beta1 = SemVer.parse("2.0.0-beta.1")!!
        val v2Beta1Debug = SemVer.parse("2.0.0-beta.1-debug")!!
        val v2Beta2 = SemVer.parse("v2.0.0-beta.2")!!
        val v2Rc1 = SemVer.parse("2.0.0-rc.1")!!
        val v2Stable = SemVer.parse("2.0.0")!!

        assertEquals(v2Beta1, v2Beta1Debug)
        assertTrue(v2Stable > v2Rc1)
        assertTrue(v2Rc1 > v2Beta2)
        assertTrue(v2Beta2 > v2Beta1)
        assertTrue(v2Beta1 > v1Beta3)
        assertTrue(v1Beta3 > v1Beta2)
    }

    @Test
    fun appUpdater_filtersStableVsBetaChannelsAndIgnoresDrafts() {
        val betaOnlyReleases = listOf(
            GitHubReleaseCandidate(
                tagName = "v2.0.0-beta.2",
                name = "v2.0.0-beta.2",
                body = "Beta 2",
                prerelease = true,
                draft = false,
                apkName = "imacheck-v2.0.0-beta.2.apk",
                apkDownloadUrl = "https://github.com/Androtim/ImaCheck/releases/download/v2.0.0-beta.2/app.apk",
                apkSizeBytes = 104_857_600L,
            ),
            GitHubReleaseCandidate(
                tagName = "v3.0.0",
                name = "Draft",
                body = "Draft release",
                prerelease = false,
                draft = true,
                apkName = "imacheck-draft.apk",
                apkDownloadUrl = "https://github.com/Androtim/ImaCheck/releases/download/v3.0.0/app.apk",
                apkSizeBytes = 100L,
            ),
        )

        // Stable channel with only prereleases & drafts -> NoStableReleaseYet
        assertEquals(
            UpdateCheckOutcome.NoStableReleaseYet,
            AppUpdater.selectBestRelease(betaOnlyReleases, UpdateChannel.STABLE, "2.0.0-beta.1"),
        )

        // Beta channel picks v2.0.0-beta.2 over current 2.0.0-beta.1
        val betaOutcome = AppUpdater.selectBestRelease(betaOnlyReleases, UpdateChannel.BETA, "2.0.0-beta.1")
        assertTrue(betaOutcome is UpdateCheckOutcome.Available)
        assertEquals("v2.0.0-beta.2", (betaOutcome as UpdateCheckOutcome.Available).release.tagName)

        // Already on 2.0.0-beta.2 -> UpToDate
        val upToDate = AppUpdater.selectBestRelease(betaOnlyReleases, UpdateChannel.BETA, "2.0.0-beta.2-debug")
        assertTrue(upToDate is UpdateCheckOutcome.UpToDate)

        // Once 2.0.0 stable is published, both Stable and Beta select 2.0.0
        val withStable = betaOnlyReleases + GitHubReleaseCandidate(
            tagName = "v2.0.0",
            name = "v2.0.0",
            body = "Stable",
            prerelease = false,
            draft = false,
            apkName = "imacheck-v2.0.0.apk",
            apkDownloadUrl = "https://github.com/Androtim/ImaCheck/releases/download/v2.0.0/app.apk",
            apkSizeBytes = 104_857_600L,
        )
        val stableOutcome = AppUpdater.selectBestRelease(withStable, UpdateChannel.STABLE, "1.0.0")
        assertTrue(stableOutcome is UpdateCheckOutcome.Available)
        assertEquals("v2.0.0", (stableOutcome as UpdateCheckOutcome.Available).release.tagName)
        assertEquals(UpdateChannel.BETA, AppPreferences.defaultUpdateChannel("2.0.0-beta.1"))
        assertEquals(UpdateChannel.STABLE, AppPreferences.defaultUpdateChannel("2.0.0"))
    }

    // -------------------------------------------------------------------------
    // 7. Silent Capture Gating, Frame Hash Dedup & Product Flavor Capabilities
    // -------------------------------------------------------------------------

    @Test
    fun silentCaptureGate_throttlesAndSkipsLaunchersAndNonAllowlistedApps() {
        val allowlist = setOf("com.instagram.android", "com.twitter.android")
        val ownPkg = "io.imacheck.android"

        // Allowlisted app, first capture -> allowed
        assertTrue(
            SilentCaptureGate.shouldCaptureEvent(
                packageName = "com.instagram.android",
                allowedPackages = allowlist,
                ownPackage = ownPkg,
                skipHomescreen = true,
                lastCaptureAtMs = 0L,
                nowMs = 10_000L,
            ),
        )

        // Throttled (< 1,600 ms since last capture) -> blocked
        assertFalse(
            SilentCaptureGate.shouldCaptureEvent(
                packageName = "com.instagram.android",
                allowedPackages = allowlist,
                ownPackage = ownPkg,
                skipHomescreen = true,
                lastCaptureAtMs = 10_000L,
                nowMs = 11_200L,
            ),
        )

        // After >= 1,600 ms -> allowed
        assertTrue(
            SilentCaptureGate.shouldCaptureEvent(
                packageName = "com.instagram.android",
                allowedPackages = allowlist,
                ownPackage = ownPkg,
                skipHomescreen = true,
                lastCaptureAtMs = 10_000L,
                nowMs = 11_650L,
            ),
        )

        // Samsung One UI Launcher & SystemUI -> skipped
        assertTrue(SilentCaptureGate.isLauncherOrSystemPackage("com.sec.android.app.launcher"))
        assertTrue(SilentCaptureGate.isLauncherOrSystemPackage("com.android.systemui"))
        assertFalse(
            SilentCaptureGate.shouldCaptureEvent(
                packageName = "com.sec.android.app.launcher",
                allowedPackages = allowlist,
                ownPackage = ownPkg,
                skipHomescreen = true,
                lastCaptureAtMs = 0L,
                nowMs = 20_000L,
            ),
        )

        // Own package or non-allowlisted banking app -> skipped
        assertFalse(
            SilentCaptureGate.shouldCaptureEvent(
                packageName = ownPkg,
                allowedPackages = allowlist,
                ownPackage = ownPkg,
                skipHomescreen = true,
                lastCaptureAtMs = 0L,
                nowMs = 20_000L,
            ),
        )
        assertFalse(
            SilentCaptureGate.shouldCaptureEvent(
                packageName = "com.chase.sig.android",
                allowedPackages = allowlist,
                ownPackage = ownPkg,
                skipHomescreen = true,
                lastCaptureAtMs = 0L,
                nowMs = 20_000L,
            ),
        )
    }

    @Test
    fun silentCaptureGate_perceptualFrameHashDetectsStaticVsChangedFrames() {
        val w = 36
        val h = 32
        val gradientA = IntArray(w * h) { idx ->
            val x = idx % w
            val v = (x * 7).coerceIn(0, 255)
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        val gradientCopy = gradientA.copyOf()
        val reversedGradient = IntArray(w * h) { idx ->
            val x = idx % w
            val v = ((w - 1 - x) * 7).coerceIn(0, 255)
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }

        val hashA = SilentCaptureGate.computePerceptualFrameHash(gradientA, w, h)
        val hashCopy = SilentCaptureGate.computePerceptualFrameHash(gradientCopy, w, h)
        val hashReversed = SilentCaptureGate.computePerceptualFrameHash(reversedGradient, w, h)

        assertEquals(hashA, hashCopy)
        assertTrue("Expected distinct perceptual hash for changed frame", hashA != hashReversed)
    }

    @Test
    fun flavorConfig_matchesSilentCaptureBridgeCapability() {
        assertEquals(
            BuildConfig.SUPPORTS_ACCESSIBILITY_CAPTURE,
            SilentScreenCaptureProvider.bridge.isSupported,
        )
    }

    @Test
    fun deepCheckClient_formatsCloudTeacherAndLocalEngineLabels() {
        assertEquals(
            "Cloud Teacher (v2.0.0)",
            DeepCheckClient.formatEngineLabel(
                modelTier = "cloud-teacher",
                modelVersion = "2.0.0",
                fallbackEngineName = "Cloud",
                delegateUsed = "Cloud",
            ),
        )
        assertEquals(
            "Local Lite (v1.1.0) · NNAPI/NPU",
            DeepCheckClient.formatEngineLabel(
                modelTier = "lite",
                modelVersion = "1.1.0",
                fallbackEngineName = "ONNX Lite",
                delegateUsed = "NNAPI/NPU",
            ),
        )
        assertEquals(
            "Local Standard (v1.2.0) · CPU",
            DeepCheckClient.formatEngineLabel(
                modelTier = "standard",
                modelVersion = "v1.2.0",
                fallbackEngineName = "ONNX Standard",
                delegateUsed = "CPU",
            ),
        )
    }

    // -------------------------------------------------------------------------
    // 8. Google Sign-In Deep Link, Admin Role Gating & Contribution Payload
    // -------------------------------------------------------------------------

    @Test
    fun accountClient_parsesImacheckConnectDeepLinkAndServerOrigin() {
        assertEquals(
            "imk_live_token_987654321",
            AccountAdminClient.parseConnectDeepLinkToken("imacheck://connect?token=imk_live_token_987654321"),
        )
        assertEquals(
            "tok+abc/12345",
            AccountAdminClient.parseConnectDeepLinkToken("imacheck://connect?foo=1&token=tok%2Babc%2F12345"),
        )
        assertNull(AccountAdminClient.parseConnectDeepLinkToken("https://imacheck.org/connect?token=imk_live_token_987654321"))
        assertNull(AccountAdminClient.parseConnectDeepLinkToken("imacheck://other?token=imk_live_token_987654321"))
        assertNull(AccountAdminClient.parseConnectDeepLinkToken("imacheck://connect?token=short"))

        assertEquals(
            "https://imacheck-app.cloud.run",
            AccountAdminClient.resolveServerOrigin("https://imacheck-app.cloud.run/api/deep-check"),
        )
        assertEquals(
            "https://imacheck-app.cloud.run/settings?app_connect=android",
            AccountAdminClient.buildGoogleSignInUrl("https://imacheck-app.cloud.run/api/deep-check"),
        )
    }

    @Test
    fun accountClient_roleGatesAdminTabAndContributorAccess() {
        assertTrue(AccountAdminClient.shouldShowAdminTab("admin"))
        assertTrue(AccountAdminClient.shouldShowAdminTab("ADMIN"))
        assertFalse(AccountAdminClient.shouldShowAdminTab("core_trusted"))
        assertFalse(AccountAdminClient.shouldShowAdminTab("contributor"))
        assertFalse(AccountAdminClient.shouldShowAdminTab("user"))
        assertFalse(AccountAdminClient.shouldShowAdminTab(null))

        assertTrue(AccountAdminClient.canContribute("imk_123456789", "admin"))
        assertTrue(AccountAdminClient.canContribute("imk_123456789", "core_trusted"))
        assertTrue(AccountAdminClient.canContribute("imk_123456789", "contributor"))
        assertFalse(AccountAdminClient.canContribute("imk_123456789", "user"))
        assertFalse(AccountAdminClient.canContribute(null, "admin"))

        assertEquals("Auto-Approve", AccountAdminClient.formatRoleLabel("core_trusted"))
        assertEquals("Needs Review", AccountAdminClient.formatRoleLabel("contributor"))
        assertEquals("Admin", AccountAdminClient.formatRoleLabel("admin"))
        assertEquals("Standard", AccountAdminClient.formatRoleLabel("user"))
        assertEquals("Standard", AccountAdminClient.formatRoleLabel(null))

        assertEquals(
            "https://imacheck-app.cloud.run/api/admin/submissions/sub_abc123/image",
            AccountAdminClient.buildSubmissionImageUrl("https://imacheck-app.cloud.run/api/deep-check", "sub_abc123"),
        )
    }

    @Test
    fun accountClient_formatsValidContributionPayloadWith64DimEmbedding() {
        val embedding64 = AccountAdminClient.normalizeEmbedding64(
            embedding = emptyList(),
            fallbackSeed = "sample-image".toByteArray(StandardCharsets.UTF_8),
        )
        assertEquals(64, embedding64.size)
        val norm = sqrt(embedding64.fold(0.0) { acc, v -> acc + (v * v) }).toFloat()
        assertEquals(1.0f, norm, 0.001f)

        val json = AccountAdminClient.buildContributionPayloadJson(
            imageBase64 = "ZmFrZUJhc2U2NA==",
            label = "ai",
            mediaType = MediaType.SCREENSHOT_UI,
            sourceMode = "upload",
            sourceApp = "android_app",
            localScore = 0.8725f,
            embedding = embedding64,
            thumbnailDataUrl = "data:image/jpeg;base64,AAAA",
        )

        assertTrue(json.contains("\"gdprConsent\":true"))
        assertTrue(json.contains("\"label\":\"ai\""))
        assertTrue(json.contains("\"mediaType\":\"screenshot_ui\""))
        assertTrue(json.contains("\"sourceMode\":\"upload\""))
        assertTrue(json.contains("\"sourceApp\":\"android_app\""))
        assertTrue(json.contains("\"localScore\":0.8725"))
        assertTrue(json.contains("\"imageBase64\":\"ZmFrZUJhc2U2NA==\""))
        assertTrue(json.contains("\"thumbnailDataUrl\":\"data:image/jpeg;base64,AAAA\""))
        assertTrue(json.contains("\"embedding\":["))
    }

    // -------------------------------------------------------------------------
    // 9. Cloud Teacher Deep Check JSON Request, Live Response Parsing & Policy
    // -------------------------------------------------------------------------

    @Test
    fun deepCheckClient_buildsExactJsonConsentRequestPayload() {
        val reqJson = DeepCheckClient.buildDeepCheckRequestJson(
            imageBase64 = "aGVsbG8=",
            mimeType = "image/jpeg",
            filename = "check.jpg",
            localScore = 0.52f,
        )
        assertTrue(reqJson.contains("\"consentConfirmed\":true"))
        assertTrue(reqJson.contains("\"imageBase64\":\"aGVsbG8=\""))
        assertTrue(reqJson.contains("\"mimeType\":\"image/jpeg\""))
        assertTrue(reqJson.contains("\"filename\":\"check.jpg\""))
        assertTrue(reqJson.contains("\"localScore\":0.5200"))
    }

    @Test
    fun deepCheckClient_parsesLiveCloudTeacherResponsePayload() {
        val liveResponseJson = """
            {
              "ok": true,
              "ml": {
                "aiProbability": 0.9124,
                "confidence": 0.94,
                "modelTier": "cloud-teacher",
                "teacherModelVersion": "2.0.0",
                "modelVersion": "2.0.0",
                "cropCount": 5,
                "nativeResolutionCrops": 4,
                "originalDimensions": { "width": 1200, "height": 675 },
                "mediaType": "photo"
              },
              "verdict": {
                "aiProbability": 0.9124,
                "confidence": 0.94
              },
              "latencyMs": 4722
            }
        """.trimIndent()

        val prov = ProvenanceReport(format = "jpeg")
        val localVerdict = OnnxDetectorEngine.calibrateVerdict(prov, sampleMl(0.51f))

        val cloud = DeepCheckClient.parseDeepCheckResponse(
            body = liveResponseJson,
            provenance = prov,
            localVerdict = localVerdict,
            elapsedMs = 5000L,
        )

        assertEquals(CalibratedState.LIKELY_AI, cloud.state)
        assertEquals(91, cloud.aiPercent)
        assertEquals("Cloud", cloud.mlScore.delegateUsed)
        assertEquals("Cloud Teacher (v2.0.0)", DeepCheckClient.formatEngineLabel(cloud.mlScore))
        assertEquals(5, cloud.mlScore.cropCount)
        assertEquals(4, cloud.mlScore.nativeResolutionCrops)
        assertEquals(1200, cloud.mlScore.sourceWidth)
        assertEquals(675, cloud.mlScore.sourceHeight)
        assertEquals(4722L, cloud.mlScore.elapsedMs)
        assertEquals(MediaType.PHOTO, cloud.mlScore.mediaType)
    }

    @Test
    fun deepCheckClient_shouldAutoDeepCheckRespectsScanModesAndVerifiedProvenance() {
        val cleanProv = ProvenanceReport(format = "jpeg")
        val verifiedProv = ProvenanceReport(format = "png", aiVerified = true)
        val uncertainVerdict = OnnxDetectorEngine.calibrateVerdict(cleanProv, sampleMl(0.50f))
        val likelyRealVerdict = OnnxDetectorEngine.calibrateVerdict(cleanProv, sampleMl(0.18f))

        val localPrefs = AppPreferences(scanMode = ScanMode.LOCAL_FIRST)
        val uncertainPrefs = AppPreferences(scanMode = ScanMode.AUTO_UNCERTAIN)
        val alwaysPrefs = AppPreferences(scanMode = ScanMode.AUTO_ALWAYS)

        assertFalse(DeepCheckClient.shouldAutoDeepCheck(localPrefs, cleanProv, uncertainVerdict))
        assertFalse(DeepCheckClient.shouldAutoDeepCheck(localPrefs, cleanProv, likelyRealVerdict))

        assertTrue(DeepCheckClient.shouldAutoDeepCheck(uncertainPrefs, cleanProv, uncertainVerdict))
        assertFalse(DeepCheckClient.shouldAutoDeepCheck(uncertainPrefs, cleanProv, likelyRealVerdict))

        assertTrue(DeepCheckClient.shouldAutoDeepCheck(alwaysPrefs, cleanProv, uncertainVerdict))
        assertTrue(DeepCheckClient.shouldAutoDeepCheck(alwaysPrefs, cleanProv, likelyRealVerdict))
        assertFalse(DeepCheckClient.shouldAutoDeepCheck(alwaysPrefs, verifiedProv, uncertainVerdict))
    }

    // -------------------------------------------------------------------------
    // 10. Camera PreviewView (FILL_CENTER) Viewport-to-Bitmap Mapping
    // -------------------------------------------------------------------------

    @Test
    fun cameraViewportMapping_mapsS25PortraitViewportIntoCenterCroppedSensorBand() {
        // Galaxy S25 20:9 viewport (1080x2340) viewing upright 3:4 portrait sensor (3000x4000)
        // scale = max(1080/3000=0.36, 2340/4000=0.585) = 0.585
        // visible width fraction = 1080 / (3000 * 0.585) = 1080 / 1755 = 0.61538 -> margins = 0.19231 on each side
        val center = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.5f, 0.5f),
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        assertEquals(0.5f, center.x, 0.0005f)
        assertEquals(0.5f, center.y, 0.0005f)

        val leftEdge = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.0f, 0.5f),
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        val rightEdge = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(1.0f, 0.5f),
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        assertEquals(0.1923f, leftEdge.x, 0.001f)
        assertEquals(0.8077f, rightEdge.x, 0.001f)
        assertEquals(0.5f, leftEdge.y, 0.0005f)
        assertEquals(0.5f, rightEdge.y, 0.0005f)

        // Top/bottom of viewport cover full vertical height [0..1]
        val topLeft = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.0f, 0.0f),
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        val bottomRight = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(1.0f, 1.0f),
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        assertEquals(0.0f, topLeft.y, 0.0005f)
        assertEquals(1.0f, bottomRight.y, 0.0005f)

        // Circle radius mapped accurately: 0.28 * 1080 / (0.585 * 3000) = 0.17231
        val mappedRadius = PerspectiveWarpProcessor.mapViewportRadiusToBitmapNorm(
            radiusNorm = 0.28f,
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        assertEquals(0.1723f, mappedRadius, 0.001f)
    }

    // -------------------------------------------------------------------------
    // 11. Real-Time Auto-Frame Rectangle Detector & QuadSmoother
    // -------------------------------------------------------------------------

    @Test
    fun autoRectDetector_detectsBrightScreenInDarkRoomWithinTolerance() {
        val w = 96
        val h = 128
        val luma = ByteArray(w * h) { 28 }
        // Bright poster/screen covering [0.20..0.80] x [0.22..0.76]
        val x0 = (w * 0.20f).toInt()
        val x1 = (w * 0.80f).toInt()
        val y0 = (h * 0.22f).toInt()
        val y1 = (h * 0.76f).toInt()
        for (y in y0..y1) {
            for (x in x0..x1) {
                luma[y * w + x] = 225.toByte()
            }
        }

        val quad = AutoRectDetector.detectQuad(luma, w, h)
        assertNotNull("Expected AutoRectDetector to lock onto bright screen", quad)
        assertEquals(0.20f, quad!!.topLeft.x, 0.05f)
        assertEquals(0.22f, quad.topLeft.y, 0.05f)
        assertEquals(0.80f, quad.topRight.x, 0.05f)
        assertEquals(0.22f, quad.topRight.y, 0.05f)
        assertEquals(0.80f, quad.bottomRight.x, 0.05f)
        assertEquals(0.76f, quad.bottomRight.y, 0.05f)
        assertEquals(0.20f, quad.bottomLeft.x, 0.05f)
        assertEquals(0.76f, quad.bottomLeft.y, 0.05f)
        assertTrue("Expected high edge confidence", quad.confidence >= 0.70f)
    }

    @Test
    fun autoRectDetector_detectsTiltedOffCenterFramedArtwork() {
        val w = 96
        val h = 128
        val luma = ByteArray(w * h) { 205.toByte() } // light gallery wall
        // Slightly tilted off-center framed artwork (top tilted down-right, darker border + textured interior)
        val tlX = 18f; val tlY = 26f
        val trX = 82f; val trY = 34f
        val brX = 78f; val brY = 98f
        val blX = 14f; val blY = 90f

        for (y in 0 until h) {
            val fy = y.toFloat()
            val tLeft = (fy - tlY) / (blY - tlY)
            val tRight = (fy - trY) / (brY - trY)
            if (tLeft < 0f && tRight < 0f) continue
            if (tLeft > 1f && tRight > 1f) continue
            val leftBound = tlX + (blX - tlX) * tLeft.coerceIn(0f, 1f)
            val rightBound = trX + (brX - trX) * tRight.coerceIn(0f, 1f)
            for (x in 0 until w) {
                val fx = x.toFloat()
                val tTop = (fx - tlX) / (trX - tlX)
                val tBot = (fx - blX) / (brX - blX)
                val topBound = tlY + (trY - tlY) * tTop.coerceIn(0f, 1f)
                val botBound = blY + (brY - blY) * tBot.coerceIn(0f, 1f)
                if (fx >= leftBound && fx <= rightBound && fy >= topBound && fy <= botBound) {
                    val onFrame = (fx - leftBound < 3f) || (rightBound - fx < 3f) ||
                        (fy - topBound < 3f) || (botBound - fy < 3f)
                    luma[y * w + x] = if (onFrame) 30.toByte() else (110 + ((x + y) % 25)).toByte()
                }
            }
        }

        val quad = AutoRectDetector.detectQuad(luma, w, h)
        assertNotNull("Expected AutoRectDetector to detect tilted framed artwork", quad)
        assertEquals(tlX / w, quad!!.topLeft.x, 0.06f)
        assertEquals(tlY / h, quad.topLeft.y, 0.06f)
        assertEquals(trX / w, quad.topRight.x, 0.06f)
        assertEquals(trY / h, quad.topRight.y, 0.06f)
        assertEquals(brX / w, quad.bottomRight.x, 0.06f)
        assertEquals(brY / h, quad.bottomRight.y, 0.06f)
        assertEquals(blX / w, quad.bottomLeft.x, 0.06f)
        assertEquals(blY / h, quad.bottomLeft.y, 0.06f)
    }

    @Test
    fun autoRectDetector_rejectsUniformBlankWall() {
        val w = 96
        val h = 128
        val blankWall = ByteArray(w * h) { idx ->
            val y = idx / w
            (180 + (y / 16)).toByte() // gentle illumination gradient, zero rectangular frame
        }
        assertNull("Expected null on uniform blank wall", AutoRectDetector.detectQuad(blankWall, w, h))
    }

    @Test
    fun quadSmoother_appliesEmaDeadbandHoldAndViewportRoundTrip() {
        val smoother = QuadSmoother(alpha = 0.28f, deadband = 0.008f, holdFrames = 3)
        val q1 = DetectedQuad(
            topLeft = NormPoint(0.20f, 0.20f),
            topRight = NormPoint(0.80f, 0.20f),
            bottomRight = NormPoint(0.80f, 0.80f),
            bottomLeft = NormPoint(0.20f, 0.80f),
            confidence = 0.90f,
        )
        val s1 = smoother.update(q1)
        assertTrue(s1.isLocked)
        assertEquals(0.20f, s1.quad!!.topLeft.x, 0.0001f)

        // Sub-deadband jitter (< 0.008) should stay completely rock-steady
        val jitter = q1.copy(topLeft = NormPoint(0.204f, 0.203f))
        val sJitter = smoother.update(jitter)
        assertEquals(0.20f, sJitter.quad!!.topLeft.x, 0.0001f)
        assertEquals(0.20f, sJitter.quad!!.topLeft.y, 0.0001f)

        // Real motion (> deadband) moves smoothly by alpha = 0.28
        val moved = q1.copy(topLeft = NormPoint(0.30f, 0.20f))
        val sMoved = smoother.update(moved)
        assertEquals(0.228f, sMoved.quad!!.topLeft.x, 0.0005f)

        // Holds lock for 3 missed frames, releases cleanly on 4th missed frame
        repeat(3) {
            val held = smoother.update(null)
            assertTrue("Should hold lock during grace period", held.isLocked)
            assertNotNull(held.quad)
        }
        val released = smoother.update(null)
        assertFalse("Should release lock after holdFrames exceeded", released.isLocked)
        assertNull(released.quad)

        // Round-trip parity: viewport -> bitmap -> viewport on S25 (1080x2340) viewing 3000x4000
        val viewPt = Offset(0.25f, 0.62f)
        val bmpPt = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(viewPt, 1080, 2340, 3000, 4000)
        val roundTrip = AutoRectDetector.mapBitmapNormToViewportNorm(
            pt = NormPoint(bmpPt.x, bmpPt.y),
            viewW = 1080,
            viewH = 2340,
            bmpW = 3000,
            bmpH = 4000,
        )
        assertEquals(viewPt.x, roundTrip.x, 0.001f)
        assertEquals(viewPt.y, roundTrip.y, 0.001f)
    }

    @Test
    fun cameraViewportMapping_mapsLandscapeViewportIntoCenterCroppedLandscapeSensorBand() {
        // Galaxy S25 in landscape (2340x1080) viewing upright landscape 4:3 sensor (4000x3000)
        // scale = max(2340/4000=0.585, 1080/3000=0.36) = 0.585
        // visible height fraction = 1080 / (3000 * 0.585) = 1080 / 1755 = 0.61538 -> top/bottom margin = 0.19231
        val center = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.5f, 0.5f),
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        assertEquals(0.5f, center.x, 0.0005f)
        assertEquals(0.5f, center.y, 0.0005f)

        val topEdge = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.5f, 0.0f),
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        val bottomEdge = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.5f, 1.0f),
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        assertEquals(0.1923f, topEdge.y, 0.001f)
        assertEquals(0.8077f, bottomEdge.y, 0.001f)
        assertEquals(0.5f, topEdge.x, 0.0005f)

        // Left & right cover full horizontal span [0..1] in landscape FILL_CENTER
        val leftEdge = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(0.0f, 0.5f),
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        val rightEdge = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
            pt = Offset(1.0f, 0.5f),
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        assertEquals(0.0f, leftEdge.x, 0.0005f)
        assertEquals(1.0f, rightEdge.x, 0.0005f)

        // Circle radius and round-trip inverse in landscape
        val mappedRadius = PerspectiveWarpProcessor.mapViewportRadiusToBitmapNorm(
            radiusNorm = 0.28f,
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        assertEquals(0.1723f, mappedRadius, 0.001f)

        val viewPt = Offset(0.72f, 0.30f)
        val bmpPt = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(viewPt, 2340, 1080, 4000, 3000)
        val roundTrip = AutoRectDetector.mapBitmapNormToViewportNorm(
            pt = NormPoint(bmpPt.x, bmpPt.y),
            viewW = 2340,
            viewH = 1080,
            bmpW = 4000,
            bmpH = 3000,
        )
        assertEquals(viewPt.x, roundTrip.x, 0.001f)
        assertEquals(viewPt.y, roundTrip.y, 0.001f)
    }

    @Test
    fun bitmapOrientationHelper_mapsAllExifOrientationsAccurately() {
        assertEquals(
            BitmapOrientationHelper.ExifTransform(0, flipHorizontal = false, flipVertical = false),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_NORMAL),
        )
        assertEquals(
            BitmapOrientationHelper.ExifTransform(90),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_ROTATE_90),
        )
        assertEquals(
            BitmapOrientationHelper.ExifTransform(180),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_ROTATE_180),
        )
        assertEquals(
            BitmapOrientationHelper.ExifTransform(270),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_ROTATE_270),
        )
        assertEquals(
            BitmapOrientationHelper.ExifTransform(0, flipHorizontal = true),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_FLIP_HORIZONTAL),
        )
        assertEquals(
            BitmapOrientationHelper.ExifTransform(90, flipHorizontal = true),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_TRANSPOSE),
        )
        assertEquals(
            BitmapOrientationHelper.ExifTransform(270, flipHorizontal = true),
            BitmapOrientationHelper.exifOrientationToTransform(ExifInterface.ORIENTATION_TRANSVERSE),
        )
    }

    // -------------------------------------------------------------------------
    // 12. Model Consolidation & Auto-Scaling API Parsing & Plan Formatting
    // -------------------------------------------------------------------------

    @Test
    fun consolidationStatus_parsesJsonAndFormatsScalingPlanLabels() {
        val sampleJson = """
            {
              "ok": true,
              "newApprovedSinceLastRun": 26,
              "threshold": 250,
              "autoTriggerEnabled": false,
              "cooldownHours": 24,
              "lastRunAt": "2026-12-31T15:00:00.000Z",
              "lastPromotedVersion": "2.0.0",
              "activeJob": null,
              "currentArchitecture": {
                "teacherBackbone": "swinv2-base",
                "teacherParamsM": 87.2,
                "headHiddenDim": 512,
                "extraResidualBlocks": 0,
                "loraRank": 8
              },
              "nextPlan": {
                "action": "lora_merge",
                "teacherBackbone": "swinv2-base",
                "teacherParamsM": 87.2,
                "headHiddenDim": 512,
                "extraResidualBlocks": 0,
                "loraRank": 8,
                "reason": "Below 500 cumulative samples — fast LoRA merge keeps teacher crisp."
              }
            }
        """.trimIndent()

        val status = AccountAdminClient.parseConsolidationStatusJson(sampleJson)
        assertEquals(26, status.newApprovedSinceLastRun)
        assertEquals(250, status.threshold)
        assertFalse(status.autoTriggerEnabled)
        assertEquals(24, status.cooldownHours)
        assertEquals("2.0.0", status.lastPromotedVersion)
        assertNull(status.activeJob)
        assertEquals("swinv2-base", status.currentArchitecture.teacherBackbone)
        assertEquals(87.2, status.currentArchitecture.teacherParamsM, 0.01)
        assertEquals("LoRA r=8 merge", AccountAdminClient.formatConsolidationAction(status.nextPlan))

        val expandHeadPlan = ConsolidationNextPlan(
            action = "expand_head",
            teacherBackbone = "swinv2-base",
            teacherParamsM = 87.2,
            headHiddenDim = 768,
            extraResidualBlocks = 1,
            loraRank = 8,
            reason = "Head saturation detected",
        )
        assertEquals("Expand head (768-d + residual)", AccountAdminClient.formatConsolidationAction(expandHeadPlan))

        val upgradeBackbonePlan = ConsolidationNextPlan(
            action = "upgrade_backbone",
            teacherBackbone = "swinv2-large",
            teacherParamsM = 197.0,
            headHiddenDim = 768,
            extraResidualBlocks = 1,
            loraRank = 16,
            reason = "High dataset diversity",
        )
        assertEquals("Upgrade → SwinV2-Large (197M)", AccountAdminClient.formatConsolidationAction(upgradeBackbonePlan))
    }

    // -------------------------------------------------------------------------
    // 13. 4-Point Perspective Homography Corner Ordering & Target Size
    // -------------------------------------------------------------------------

    @Test
    fun perspectiveWarp_ordersScrambledCornersAndComputesTrapezoidTargetSize() {
        // Scrambled angled monitor trapezoid corners (in 4000x3000 photo)
        val tl = Offset(0.20f, 0.24f)
        val tr = Offset(0.76f, 0.16f)
        val br = Offset(0.84f, 0.78f)
        val bl = Offset(0.14f, 0.74f)

        val ordered = PerspectiveWarpProcessor.orderQuadCorners(listOf(br, bl, tr, tl))
        assertEquals(tl, ordered[0])
        assertEquals(tr, ordered[1])
        assertEquals(br, ordered[2])
        assertEquals(bl, ordered[3])

        // Bottom width = hypot(0.70*4000, 0.04*3000) = hypot(2800, 120) ≈ 2802.6 px (> 2048 -> clamped to 2048!)
        // Right height = hypot(0.08*4000, 0.62*3000) = hypot(320, 1860) ≈ 1887.3 px -> scaled proportionally to ~1379 px
        val (outW, outH) = PerspectiveWarpProcessor.computeQuadWarpTargetSize(
            orderedNormalizedCorners = ordered,
            srcWidth = 4000,
            srcHeight = 3000,
        )
        assertEquals(2048, outW)
        assertTrue("Expected aspect-preserved height around 1379px, got $outH", outH in 1365..1395)

        // Small quad inside a 1000x1000 photo stays unscaled within [64, 2048]
        val smallQuad = listOf(
            Offset(0.30f, 0.25f),
            Offset(0.70f, 0.25f),
            Offset(0.70f, 0.75f),
            Offset(0.30f, 0.75f),
        )
        val (smallW, smallH) = PerspectiveWarpProcessor.computeQuadWarpTargetSize(smallQuad, 1000, 1000)
        assertEquals(400, smallW)
        assertEquals(500, smallH)

        // Tiny degenerate quad clamps safely up to minSide = 64
        val tinyQuad = listOf(
            Offset(0.50f, 0.50f),
            Offset(0.51f, 0.50f),
            Offset(0.51f, 0.51f),
            Offset(0.50f, 0.51f),
        )
        val (tinyW, tinyH) = PerspectiveWarpProcessor.computeQuadWarpTargetSize(tinyQuad, 1000, 1000)
        assertEquals(64, tinyW)
        assertEquals(64, tinyH)
    }

    // -------------------------------------------------------------------------
    // 14. Video Inter-Frame Temporal Consistency (Consistent / Flicker / Splice)
    // -------------------------------------------------------------------------

    @Test
    fun videoTemporalConsistency_classifiesConsistentFlickerAndSpliceAccurately() {
        fun unitVec(primaryIdx: Int): List<Float> = List(64) { idx -> if (idx == primaryIdx) 1f else 0f }

        // 1. Consistent smooth real video (nearly identical embeddings + steady probabilities)
        val smoothFrames = List(6) { i ->
            VideoFrameScore(
                timestampMs = i * 1_000L,
                aiProbability = 0.14f + (i * 0.01f),
                state = CalibratedState.LIKELY_REAL,
                mediaType = MediaType.PHOTO,
                elapsedMs = 30L,
                embedding = unitVec(0),
            )
        }
        val smoothRes = VideoTemporalAggregator.aggregate(smoothFrames, durationMs = 6_000L)
        assertEquals("consistent", smoothRes.temporalConsistency.temporalFlag)
        assertEquals(0f, smoothRes.temporalConsistency.maxEmbeddingJump, 0.001f)
        assertTrue(smoothRes.temporalConsistency.aiProbabilityVolatility < 0.05f)

        // 2. Flickering diffusion video (high frame-to-frame AI score volatility & embedding jitter)
        val flickerProbs = listOf(0.82f, 0.44f, 0.85f, 0.40f, 0.88f, 0.46f)
        val flickerFrames = flickerProbs.mapIndexed { i, p ->
            VideoFrameScore(
                timestampMs = i * 1_000L,
                aiProbability = p,
                state = if (p >= 0.72f) CalibratedState.LIKELY_AI else CalibratedState.UNCERTAIN,
                mediaType = MediaType.PHOTO,
                elapsedMs = 30L,
                embedding = List(64) { k -> if (k == 0) 0.7f else if (k == (i % 2) + 1) 0.714f else 0f },
            )
        }
        val flickerRes = VideoTemporalAggregator.aggregate(flickerFrames, durationMs = 6_000L)
        assertEquals("flicker_detected", flickerRes.temporalConsistency.temporalFlag)
        assertTrue(flickerRes.temporalConsistency.aiProbabilityVolatility >= 0.30f)

        // 3. Localized deepfake splice at t = 4.0s (steady frames then sharp orthogonal jump)
        val spliceFrames = listOf(
            VideoFrameScore(0L, 0.12f, CalibratedState.LIKELY_REAL, MediaType.PHOTO, 30L, unitVec(0)),
            VideoFrameScore(1_000L, 0.14f, CalibratedState.LIKELY_REAL, MediaType.PHOTO, 30L, unitVec(0)),
            VideoFrameScore(2_000L, 0.13f, CalibratedState.LIKELY_REAL, MediaType.PHOTO, 30L, unitVec(0)),
            VideoFrameScore(3_000L, 0.15f, CalibratedState.LIKELY_REAL, MediaType.PHOTO, 30L, unitVec(0)),
            VideoFrameScore(4_000L, 0.91f, CalibratedState.LIKELY_AI, MediaType.PHOTO, 30L, unitVec(1)),
            VideoFrameScore(5_000L, 0.89f, CalibratedState.LIKELY_AI, MediaType.PHOTO, 30L, unitVec(1)),
        )
        val spliceRes = VideoTemporalAggregator.aggregate(spliceFrames, durationMs = 6_000L)
        assertEquals("splice_suspected", spliceRes.temporalConsistency.temporalFlag)
        assertEquals(1.0f, spliceRes.temporalConsistency.maxEmbeddingJump, 0.001f)
        assertEquals(4.0f, spliceRes.temporalConsistency.maxJumpTimestampSec ?: -1f, 0.01f)
        assertTrue(spliceRes.temporalConsistency.temporalSummary.contains("4.0s"))
    }

    // -------------------------------------------------------------------------
    // Helpers for spec-compliant synthetic PNG and JPEG+EXIF+GPS fixtures
    // -------------------------------------------------------------------------

    private fun sampleMl(prob: Float) = MlScoreResult(
        engineName = "Builtin Forensic Scorer",
        aiProbability = prob,
        confidence = 0.72f,
        mediaType = MediaType.PHOTO,
        delegateUsed = "CPU",
        elapsedMs = 15L,
    )

    private fun frame(timestampMs: Long, prob: Float): VideoFrameScore {
        val state = when {
            prob >= 0.68f -> CalibratedState.LIKELY_AI
            prob <= 0.34f -> CalibratedState.LIKELY_REAL
            else -> CalibratedState.UNCERTAIN
        }
        return VideoFrameScore(
            timestampMs = timestampMs,
            aiProbability = prob,
            state = state,
            mediaType = MediaType.PHOTO,
            elapsedMs = 22L,
        )
    }

    private fun buildSyntheticPng(extraChunks: List<Pair<String, ByteArray>>): ByteArray {
        val out = ByteArrayOutputStream()
        // PNG magic signature
        out.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))

        // Minimal 1x1 RGB IHDR chunk
        val ihdr = ByteBuffer.allocate(13).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(1) // width
            putInt(1) // height
            put(8)    // bit depth
            put(2)    // color type: RGB
            put(0)    // compression
            put(0)    // filter
            put(0)    // interlace
        }.array()
        writePngChunk(out, "IHDR", ihdr)

        extraChunks.forEach { (type, data) ->
            writePngChunk(out, type, data)
        }

        writePngChunk(out, "IEND", ByteArray(0))
        return out.toByteArray()
    }

    private fun writePngChunk(out: ByteArrayOutputStream, type: String, data: ByteArray) {
        val typeBytes = type.toByteArray(StandardCharsets.US_ASCII)
        val lenBuf = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(data.size).array()
        val crc = CRC32().apply {
            update(typeBytes)
            update(data)
        }
        val crcBuf = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(crc.value.toInt()).array()
        out.write(lenBuf)
        out.write(typeBytes)
        out.write(data)
        out.write(crcBuf)
    }

    /**
     * Builds a minimal valid JPEG containing an APP1 EXIF segment with IFD0 Make="Leica",
     * Model="M11", and a GPSInfo sub-IFD with Latitude/Longitude rationals (San Francisco).
     */
    private fun buildSyntheticJpegWithExifAndGps(): ByteArray {
        val makeBytes = "Leica\u0000".toByteArray(StandardCharsets.US_ASCII) // 6 bytes
        val ifd0Offset = 8
        val ifd0Entries = 3
        val makeOffset = ifd0Offset + 2 + ifd0Entries * 12 + 4 // 50
        val gpsIfdOffset = makeOffset + makeBytes.size // 56
        val gpsEntries = 4
        val gpsLatOffset = gpsIfdOffset + 2 + gpsEntries * 12 + 4 // 110
        val gpsLonOffset = gpsLatOffset + 24 // 134
        val tiffSize = gpsLonOffset + 24 // 158

        val tiff = ByteBuffer.allocate(tiffSize).order(ByteOrder.LITTLE_ENDIAN).apply {
            // TIFF header
            put('I'.code.toByte())
            put('I'.code.toByte())
            putShort(42)
            putInt(ifd0Offset)

            // IFD0 (offset 8)
            putShort(ifd0Entries.toShort())
            // Entry 1: Make (0x010F), ASCII (2), count 6, offset=makeOffset
            putShort(0x010F)
            putShort(2)
            putInt(makeBytes.size)
            putInt(makeOffset)
            // Entry 2: Model (0x0110), ASCII (2), count 4, inline "M11\0"
            putShort(0x0110)
            putShort(2)
            putInt(4)
            put('M'.code.toByte())
            put('1'.code.toByte())
            put('1'.code.toByte())
            put(0)
            // Entry 3: GPSInfoIFDPointer (0x8825), LONG (4), count 1, offset=gpsIfdOffset
            putShort(0x8825.toShort())
            putShort(4)
            putInt(1)
            putInt(gpsIfdOffset)
            // Next IFD0 offset = 0
            putInt(0)

            // Make string (offset 50)
            put(makeBytes)

            // GPS IFD (offset 56)
            putShort(gpsEntries.toShort())
            // GPSLatitudeRef (0x0001), ASCII (2), count 2, inline "N\0\0\0"
            putShort(0x0001)
            putShort(2)
            putInt(2)
            put('N'.code.toByte())
            put(0)
            put(0)
            put(0)
            // GPSLatitude (0x0002), RATIONAL (5), count 3, offset=gpsLatOffset
            putShort(0x0002)
            putShort(5)
            putInt(3)
            putInt(gpsLatOffset)
            // GPSLongitudeRef (0x0003), ASCII (2), count 2, inline "W\0\0\0"
            putShort(0x0003)
            putShort(2)
            putInt(2)
            put('W'.code.toByte())
            put(0)
            put(0)
            put(0)
            // GPSLongitude (0x0004), RATIONAL (5), count 3, offset=gpsLonOffset
            putShort(0x0004)
            putShort(5)
            putInt(3)
            putInt(gpsLonOffset)
            // Next GPS IFD offset = 0
            putInt(0)

            // GPSLatitude rationals: 37° 46' 30" (offset 110)
            putInt(37); putInt(1)
            putInt(46); putInt(1)
            putInt(30); putInt(1)

            // GPSLongitude rationals: 122° 25' 10" (offset 134)
            putInt(122); putInt(1)
            putInt(25); putInt(1)
            putInt(10); putInt(1)
        }.array()

        val exifHeader = "Exif\u0000\u0000".toByteArray(StandardCharsets.US_ASCII)
        val app1Length = 2 + exifHeader.size + tiff.size

        val jpeg = ByteArrayOutputStream()
        // SOI
        jpeg.write(0xFF); jpeg.write(0xD8)
        // APP1 (EXIF + GPS)
        jpeg.write(0xFF); jpeg.write(0xE1)
        jpeg.write((app1Length shr 8) and 0xFF)
        jpeg.write(app1Length and 0xFF)
        jpeg.write(exifHeader)
        jpeg.write(tiff)
        // Minimal SOS + dummy payload + EOI
        jpeg.write(byteArrayOf(0xFF.toByte(), 0xDA.toByte(), 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00))
        jpeg.write(byteArrayOf(0x00, 0x11, 0x22))
        jpeg.write(0xFF); jpeg.write(0xD9)
        return jpeg.toByteArray()
    }

    private fun buildJumbfBox(type: String, payload: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        val total = 8 + payload.size
        out.write(ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(total).array())
        out.write(type.toByteArray(StandardCharsets.ISO_8859_1))
        out.write(payload)
        return out.toByteArray()
    }

    /**
     * Builds a spec-compliant signed C2PA JUMBF superbox containing:
     * - `jumd` description (`c2pa`)
     * - `c2cl` claim box with [claimText]
     * - `c2cs` signature box with CBOR Tag 18 COSE_Sign1 (`0xD2 0x84`) + x5chain DER X.509 (`0x30 0x82 ... 0x30`)
     */
    private fun buildSignedC2paJumbfPayload(claimText: String): ByteArray {
        val jumdPayload = ByteArrayOutputStream().apply {
            write(ByteArray(16) { 0x63 }) // 16-byte UUID
            write(0x03) // toggles
            write("c2pa\u0000".toByteArray(StandardCharsets.ISO_8859_1))
        }.toByteArray()
        val jumdBox = buildJumbfBox("jumd", jumdPayload)
        val c2clBox = buildJumbfBox("c2cl", claimText.toByteArray(StandardCharsets.UTF_8))

        // Minimal valid ASN.1 DER X.509 SEQUENCE (0x30 0x82 0x00 0x08 0x30 0x06 ...)
        val derCert = byteArrayOf(
            0x30, 0x82.toByte(), 0x00, 0x08,
            0x30, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x02,
        )
        // CBOR Tag 18 (0xD2) + 4-element array (0x84):
        // [0] protected bstr(1): 0x41 0xA0
        // [1] unprotected map(1): { 33 (0x18 0x21): bstr(12) derCert }
        // [2] detached payload: null (0xF6)
        // [3] signature bstr(4): 0x44 0xDE 0xAD 0xBE 0xEF
        val coseSign1 = ByteArrayOutputStream().apply {
            write(0xD2)
            write(0x84)
            write(byteArrayOf(0x41, 0xA0.toByte()))
            write(byteArrayOf(0xA1.toByte(), 0x18, 0x21, 0x4C))
            write(derCert)
            write(0xF6)
            write(byteArrayOf(0x44, 0xDE.toByte(), 0xAD.toByte(), 0xBE.toByte(), 0xEF.toByte()))
        }.toByteArray()
        val c2csBox = buildJumbfBox("c2cs", coseSign1)

        val superPayload = ByteArrayOutputStream().apply {
            write(jumdBox)
            write(c2clBox)
            write(c2csBox)
        }.toByteArray()
        return buildJumbfBox("jumb", superPayload)
    }

    private fun buildSyntheticJpegWithComment(comment: String): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(byteArrayOf(0xFF.toByte(), 0xD8.toByte()))
        val commentBytes = comment.toByteArray(StandardCharsets.UTF_8)
        val segLen = commentBytes.size + 2
        out.write(byteArrayOf(0xFF.toByte(), 0xFE.toByte(), ((segLen shr 8) and 0xFF).toByte(), (segLen and 0xFF).toByte()))
        out.write(commentBytes)
        out.write(byteArrayOf(0xFF.toByte(), 0xDA.toByte(), 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x00))
        out.write(byteArrayOf(0xFF.toByte(), 0xD9.toByte()))
        return out.toByteArray()
    }
}
