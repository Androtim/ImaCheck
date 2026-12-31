package io.imacheck.android.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.CalibratedState
import io.imacheck.android.model.MediaType
import io.imacheck.android.model.MlScoreResult
import io.imacheck.android.model.ModelManifestInfo
import io.imacheck.android.model.ModelTier
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.FloatBuffer
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Manages ONNX Runtime Android inference (Lite ~12MB vs Standard ~32MB),
 * NNAPI / GPU / CPU delegate acceleration (tuned for Snapdragon 8 Elite / Galaxy S25),
 * Stage-1 UI/Homescreen gatekeeper, built-in forensic fallback when `.onnx` files are absent,
 * and 5-update / 12-hour smart OTA update checks.
 */
class OnnxDetectorEngine(private val context: Context) {

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var loadedTier: ModelTier? = null
    private var activeDelegate: String = "CPU"

    private val modelsDir: File
        get() = File(context.filesDir, "models").apply { mkdirs() }

    fun hasLocalOnnxModel(tier: ModelTier): Boolean {
        val downloaded = File(modelsDir, tier.fileName)
        if (downloaded.exists() && downloaded.length() > 0L) return true
        return runCatching {
            context.assets.list("models")?.contains(tier.fileName) == true
        }.getOrDefault(false)
    }

    @Synchronized
    fun ensureSessionLoaded(tier: ModelTier, useHardwareAcceleration: Boolean): Boolean {
        if (session != null && loadedTier == tier) return true

        val modelBytes = readModelBytes(tier) ?: return false
        return runCatching {
            session?.close()
            val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }
            val opts = OrtSession.SessionOptions()
            var delegate = "CPU"

            if (useHardwareAcceleration) {
                // Attempt NNAPI (routes to Hexagon NPU / Adreno GPU on Snapdragon 8 Elite / S25)
                val nnapiAttached = runCatching {
                    opts.addNnapi()
                    true
                }.getOrDefault(false)
                if (nnapiAttached) {
                    delegate = "NNAPI/NPU"
                }
            }
            opts.setIntraOpNumThreads(4)
            session = ortEnv.createSession(modelBytes, opts)
            loadedTier = tier
            activeDelegate = delegate
            true
        }.getOrElse {
            session = null
            loadedTier = null
            activeDelegate = "Builtin-Forensic"
            false
        }
    }

    private fun readModelBytes(tier: ModelTier): ByteArray? {
        val downloaded = File(modelsDir, tier.fileName)
        if (downloaded.exists() && downloaded.length() > 0L) {
            return downloaded.readBytes()
        }
        val directAsset = runCatching {
            context.assets.open("models/${tier.fileName}").use { it.readBytes() }
        }.getOrNull()
        if (directAsset != null) return directAsset

        if (tier == ModelTier.STANDARD) {
            return runCatching {
                context.assets.open("models/${ModelTier.LITE.fileName}").use { it.readBytes() }
            }.getOrNull()
        }
        return null
    }

    /**
     * Stage-1 Gatekeeper: classifies whether the captured image/screen is primarily
     * a Homescreen/Launcher UI or System UI so continuous auto-scan avoids wasted inference
     * and false alerts on app icon grids.
     */
    fun classifyMediaTypeGatekeeper(bitmap: Bitmap): MediaType {
        val scaled = Bitmap.createScaledBitmap(bitmap, 128, 128, true)
        return try {
            val pixels = IntArray(128 * 128)
            scaled.getPixels(pixels, 0, 128, 0, 0, 128, 128)

            var flatRuns = 0
            var crispEdges = 0
            var extremeBw = 0
            val buckets = IntArray(4096)

            for (y in 0 until 128) {
                val row = y * 128
                for (x in 0 until 128) {
                    val c = pixels[row + x]
                    val r = Color.red(c)
                    val g = Color.green(c)
                    val b = Color.blue(c)
                    buckets[((r shr 4) shl 8) or ((g shr 4) shl 4) or (b shr 4)]++
                    if ((r > 242 && g > 242 && b > 242) || (r < 14 && g < 14 && b < 14)) {
                        extremeBw++
                    }
                    if (x > 0) {
                        val prev = pixels[row + x - 1]
                        val diff = abs(r - Color.red(prev)) + abs(g - Color.green(prev)) + abs(b - Color.blue(prev))
                        if (diff <= 3) flatRuns++
                        if (diff > 180) crispEdges++
                    }
                }
            }

            val total = pixels.size.toFloat()
            val flatRatio = flatRuns / total
            val crispRatio = crispEdges / total
            val bwRatio = extremeBw / total
            val activeBuckets = buckets.count { it > 0 }

            when {
                flatRatio > 0.62f && activeBuckets < 240 -> MediaType.HOMESCREEN_UI
                flatRatio > 0.50f && activeBuckets < 320 -> MediaType.SCREENSHOT_UI
                bwRatio > 0.24f && crispRatio > 0.035f -> MediaType.MEME
                flatRatio > 0.36f && activeBuckets < 520 -> MediaType.GAME_3D
                else -> MediaType.PHOTO
            }
        } finally {
            scaled.recycle()
        }
    }

    suspend fun analyzeBitmap(
        bitmap: Bitmap,
        provenance: ProvenanceReport,
        prefs: AppPreferences,
        multiCrop: Boolean = true,
    ): VerdictResult = withContext(Dispatchers.Default) {
        val start = System.currentTimeMillis()
        val mediaType = classifyMediaTypeGatekeeper(bitmap)

        if (prefs.skipHomescreenGatekeeper && mediaType == MediaType.HOMESCREEN_UI && !provenance.aiVerified) {
            val ml = MlScoreResult(
                engineName = "Stage-1 Gatekeeper",
                aiProbability = 0.05f,
                confidence = 0.85f,
                mediaType = mediaType,
                delegateUsed = "Gatekeeper",
                elapsedMs = System.currentTimeMillis() - start,
                skippedAsHomescreenUi = true,
                sourceWidth = bitmap.width,
                sourceHeight = bitmap.height,
                cropCount = 1,
                nativeResolutionCrops = 0,
            )
            return@withContext calibrate(provenance, ml)
        }

        val onnxLoaded = ensureSessionLoaded(prefs.modelTier, prefs.useHardwareAcceleration)
        val ml = if (onnxLoaded && session != null && env != null) {
            runOnnxInference(
                bitmap = bitmap,
                tier = prefs.modelTier,
                installedVersion = prefs.installedModelVersion ?: AppPreferences.BUNDLED_MODEL_VERSION,
                mediaType = mediaType,
                startMs = start,
                multiCrop = multiCrop,
            ) ?: runBuiltinForensicScorer(bitmap, mediaType, start)
        } else {
            runBuiltinForensicScorer(bitmap, mediaType, start)
        }

        calibrate(provenance, ml)
    }

    private data class SingleCropOnnxOutput(
        val aiLogit: Float,
        val mediaLogits: FloatArray?,
        val embedding: FloatArray?,
    )

    private fun resolveModelInputSize(activeSession: OrtSession, inputName: String): Int {
        val fromSession = runCatching {
            val info = activeSession.inputInfo[inputName]?.info as? TensorInfo
            val shape = info?.shape
            if (shape != null && shape.size >= 4 && shape[2] >= 64L && shape[2] == shape[3]) {
                shape[2].toInt()
            } else {
                null
            }
        }.getOrNull()
        if (fromSession != null) return fromSession

        return runCatching {
            val manifestText = context.assets.open("models/manifest.json").bufferedReader().use { it.readText() }
            val shapeArr = JSONObject(manifestText).optJSONObject("lite")
                ?.optJSONObject("input")
                ?.optJSONArray("shape")
            val dim = shapeArr?.optInt(2, DEFAULT_INPUT_SIZE) ?: DEFAULT_INPUT_SIZE
            if (dim >= 64) dim else DEFAULT_INPUT_SIZE
        }.getOrDefault(DEFAULT_INPUT_SIZE)
    }

    private fun extractGlobalSquareBitmap(bitmap: Bitmap, inputSize: Int): Bitmap {
        val rect = computeAspectPreservingCenterSquare(bitmap.width, bitmap.height)
        val square = if (rect.left == 0 && rect.top == 0 && rect.width == bitmap.width && rect.height == bitmap.height) {
            bitmap
        } else {
            Bitmap.createBitmap(bitmap, rect.left, rect.top, rect.width, rect.height)
        }
        return try {
            if (square.width == inputSize && square.height == inputSize) {
                if (square === bitmap) bitmap.copy(Bitmap.Config.ARGB_8888, false) else square
            } else {
                Bitmap.createScaledBitmap(square, inputSize, inputSize, true)
            }
        } finally {
            if (square !== bitmap && (square.width != inputSize || square.height != inputSize)) {
                square.recycle()
            }
        }
    }

    private fun computeRegionLuminanceVariance(bitmap: Bitmap, rect: CropRect): Float {
        val stride = max(4, rect.width / 16)
        val rowBuf = IntArray(rect.width)
        var sum = 0.0
        var sumSq = 0.0
        var n = 0
        var y = rect.top
        val yEnd = (rect.top + rect.height).coerceAtMost(bitmap.height)
        while (y < yEnd) {
            bitmap.getPixels(rowBuf, 0, rect.width, rect.left, y, rect.width, 1)
            var x = 0
            while (x < rect.width) {
                val c = rowBuf[x]
                val luma = (0.299 * Color.red(c) + 0.587 * Color.green(c) + 0.114 * Color.blue(c)) / 255.0
                sum += luma
                sumSq += luma * luma
                n++
                x += stride
            }
            y += stride
        }
        if (n <= 1) return 0f
        val mean = sum / n
        return max(0.0, (sumSq / n) - (mean * mean)).toFloat()
    }

    private fun runSingleCropOnnx(
        activeSession: OrtSession,
        activeEnv: OrtEnvironment,
        inputName: String,
        cropBitmap: Bitmap,
        inputSize: Int,
    ): SingleCropOnnxOutput? {
        val plane = inputSize * inputSize
        val floatBuf = FloatBuffer.allocate(3 * plane)
        val pixels = IntArray(plane)
        cropBitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        for (i in 0 until plane) {
            val c = pixels[i]
            floatBuf.put(i, ((Color.red(c) / 255f) - mean[0]) / std[0])
            floatBuf.put(plane + i, ((Color.green(c) / 255f) - mean[1]) / std[1])
            floatBuf.put(2 * plane + i, ((Color.blue(c) / 255f) - mean[2]) / std[2])
        }
        floatBuf.rewind()

        return OnnxTensor.createTensor(
            activeEnv,
            floatBuf,
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()),
        ).use { tensor ->
            activeSession.run(mapOf(inputName to tensor)).use { result ->
                val rawAi = extractFloatArray(result[0].value) ?: return null
                val aiLogit = if (rawAi.size >= 2) {
                    // Convert 2-class [real, fake] logits to binary log-odds for consistent logit fusion
                    rawAi[1] - rawAi[0]
                } else {
                    rawAi[0]
                }
                val mediaLogits = if (result.size() > 1) {
                    extractFloatArray(result[1].value)?.copyOf()
                } else {
                    null
                }
                val embedding = if (result.size() > 2) {
                    extractFloatArray(result[2].value)?.copyOf()
                } else {
                    null
                }
                SingleCropOnnxOutput(
                    aiLogit = aiLogit,
                    mediaLogits = mediaLogits,
                    embedding = embedding,
                )
            }
        }
    }

    private fun runOnnxInference(
        bitmap: Bitmap,
        tier: ModelTier,
        installedVersion: String,
        mediaType: MediaType,
        startMs: Long,
        multiCrop: Boolean,
    ): MlScoreResult? {
        val activeSession = session ?: return null
        val activeEnv = env ?: return null
        val inputName = activeSession.inputNames.firstOrNull() ?: "input"
        val inputSize = resolveModelInputSize(activeSession, inputName)

        return try {
            // 1. Aspect-preserving center square global crop (no squash/stretch distortion)
            val globalCrop = extractGlobalSquareBitmap(bitmap, inputSize)
            val globalOut = try {
                runSingleCropOnnx(activeSession, activeEnv, inputName, globalCrop, inputSize)
            } finally {
                globalCrop.recycle()
            } ?: return null

            // 2. Optional 2 additional native-resolution 1:1 pixel crops (zero downscaling!)
            val nativeAiLogits = mutableListOf<Float>()
            val nativeMediaLogits = mutableListOf<FloatArray>()
            val nativeEmbeddings = mutableListOf<FloatArray>()

            if (multiCrop) {
                val candidates = computeNativeCandidateCrops(bitmap.width, bitmap.height, inputSize)
                if (candidates.isNotEmpty()) {
                    val variances = candidates.map { rect -> computeRegionLuminanceVariance(bitmap, rect) }
                    val selectedRects = selectTopDetailCrops(candidates, variances, count = 2)
                    for (rect in selectedRects) {
                        val nativeBmp = Bitmap.createBitmap(bitmap, rect.left, rect.top, rect.width, rect.height)
                        try {
                            val out = runSingleCropOnnx(activeSession, activeEnv, inputName, nativeBmp, inputSize)
                            if (out != null) {
                                nativeAiLogits += out.aiLogit
                                out.mediaLogits?.let { nativeMediaLogits += it }
                                out.embedding?.let { nativeEmbeddings += it }
                            }
                        } finally {
                            nativeBmp.recycle()
                        }
                    }
                }
            }

            val fused = fuseMultiCropOutputs(
                globalAiLogit = globalOut.aiLogit,
                nativeAiLogits = nativeAiLogits,
                globalMediaLogits = globalOut.mediaLogits,
                nativeMediaLogits = nativeMediaLogits,
                globalEmbedding = globalOut.embedding,
                nativeEmbeddings = nativeEmbeddings,
            )

            val aiProb = sigmoid(fused.aiLogit)
            val neuralMediaType = fused.mediaLogits?.let { classifyMediaTypeFromLogits(it) }
            val nativeCount = nativeAiLogits.size

            MlScoreResult(
                engineName = "ONNX ${tier.displayName}",
                aiProbability = aiProb.coerceIn(0f, 1f),
                confidence = (0.55f + abs(aiProb - 0.5f) * 0.9f).coerceIn(0f, 1f),
                mediaType = neuralMediaType ?: mediaType,
                delegateUsed = activeDelegate,
                elapsedMs = System.currentTimeMillis() - startMs,
                sourceWidth = bitmap.width,
                sourceHeight = bitmap.height,
                cropCount = 1 + nativeCount,
                nativeResolutionCrops = nativeCount,
                embedding = fused.embedding?.toList() ?: emptyList(),
                modelTierLabel = tier.id,
                modelVersion = installedVersion,
            )
        } catch (_: Throwable) {
            null
        }
    }

    private fun runBuiltinForensicScorer(
        bitmap: Bitmap,
        mediaType: MediaType,
        startMs: Long,
    ): MlScoreResult {
        val w = 192
        val h = 192
        val scaled = extractGlobalSquareBitmap(bitmap, w)
        return try {
            val pixels = IntArray(w * h)
            scaled.getPixels(pixels, 0, w, 0, 0, w, h)
            val luma = FloatArray(pixels.size)
            var satSum = 0f
            var highSat = 0
            for (i in pixels.indices) {
                val c = pixels[i]
                val r = Color.red(c) / 255f
                val g = Color.green(c) / 255f
                val b = Color.blue(c) / 255f
                luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val sat = if (mx > 0f) (mx - mn) / mx else 0f
                satSum += sat
                if (sat > 0.72f) highSat++
            }

            var lapSum = 0f
            var gradSum = 0f
            var lapSqSum = 0f
            var count = 0
            for (y in 1 until h - 1) {
                val row = y * w
                for (x in 1 until w - 1) {
                    val idx = row + x
                    val lap = luma[idx - 1] + luma[idx + 1] + luma[idx - w] + luma[idx + w] - 4f * luma[idx]
                    val gx = luma[idx + 1] - luma[idx - 1]
                    val gy = luma[idx + w] - luma[idx - w]
                    lapSum += abs(lap)
                    lapSqSum += lap * lap
                    gradSum += hypot(gx, gy)
                    count++
                }
            }
            val meanLap = lapSum / max(1, count)
            val meanGrad = gradSum / max(1, count)
            val lapRms = sqrt(lapSqSum / max(1, count))
            val hfAtten = (1f - ((meanLap / max(0.008f, meanGrad)) - 0.35f) / 0.95f).coerceIn(0f, 1f)
            val satAnom = (0.55f * (satSum / pixels.size) + 0.9f * (highSat.toFloat() / pixels.size)).coerceIn(0f, 1f)
            val micro = (lapRms / 0.14f).coerceIn(0f, 1f)
            val z = 1.15f * (hfAtten - 0.5f) + 0.65f * (satAnom - 0.35f) - 0.45f * (micro - 0.45f) - 0.15f
            var aiProb = (1.0 / (1.0 + exp(-z.toDouble()))).toFloat()
            if (mediaType == MediaType.SCREENSHOT_UI || mediaType == MediaType.MEME) {
                aiProb = 0.26f + (aiProb - 0.5f) * 0.35f
            }
            MlScoreResult(
                engineName = "Builtin Forensic Scorer",
                aiProbability = aiProb.coerceIn(0f, 1f),
                confidence = (0.34f + abs(aiProb - 0.5f) * 0.7f).coerceIn(0f, 1f),
                mediaType = mediaType,
                delegateUsed = "CPU-Fallback",
                elapsedMs = System.currentTimeMillis() - startMs,
                sourceWidth = bitmap.width,
                sourceHeight = bitmap.height,
                cropCount = 1,
                nativeResolutionCrops = 0,
            )
        } finally {
            scaled.recycle()
        }
    }

    private fun calibrate(provenance: ProvenanceReport, ml: MlScoreResult): VerdictResult =
        calibrateVerdict(provenance, ml)

    // --- 5-Update / 12-Hour Smart OTA Update Manager ---

    fun shouldShowSmartUpdateBanner(
        prefs: AppPreferences,
        manifest: ModelManifestInfo?,
        nowMs: Long = System.currentTimeMillis(),
    ): Boolean = Companion.shouldShowSmartUpdateBanner(prefs, manifest, nowMs)

    suspend fun fetchModelManifest(manifestUrl: String): Result<ModelManifestInfo> =
        withContext(Dispatchers.IO) {
            runCatching {
                val conn = (URL(manifestUrl).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 8000
                    readTimeout = 8000
                    requestMethod = "GET"
                }
                val body = conn.inputStream.bufferedReader().use { it.readText() }
                parseModelManifestJson(body, manifestUrl)
            }
        }

    suspend fun downloadAndVerifyModel(
        tier: ModelTier,
        manifest: ModelManifestInfo,
    ): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            val urlStr = if (tier == ModelTier.STANDARD) manifest.standardUrl else manifest.liteUrl
            val expectedSha = if (tier == ModelTier.STANDARD) manifest.standardSha256 else manifest.liteSha256
            require(urlStr.startsWith("https://")) { "Model URL must use HTTPS." }

            val bytes = (URL(urlStr).openConnection() as HttpURLConnection).run {
                connectTimeout = 15000
                readTimeout = 30000
                inputStream.use { it.readBytes() }
            }

            if (expectedSha.isNotBlank()) {
                val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
                val hex = digest.joinToString("") { "%02x".format(it) }
                require(hex.equals(expectedSha, ignoreCase = true)) {
                    "SHA-256 mismatch for downloaded ONNX model."
                }
            }

            val tmp = File(modelsDir, "${tier.fileName}.tmp")
            val dest = File(modelsDir, tier.fileName)
            tmp.writeBytes(bytes)
            check(tmp.renameTo(dest)) { "Failed to commit downloaded model file." }
            dest
        }
    }

    fun close() {
        runCatching { session?.close() }
        runCatching { env?.close() }
    }

    data class CropRect(
        val left: Int,
        val top: Int,
        val width: Int,
        val height: Int,
    )

    data class FusedOnnxOutput(
        val aiLogit: Float,
        val mediaLogits: FloatArray?,
        val embedding: FloatArray?,
    )

    companion object {
        const val SMART_UPDATE_MIN_BEHIND = 5
        const val SMART_UPDATE_INTERVAL_MS = 12L * 60L * 60L * 1000L

        fun calibrateVerdict(provenance: ProvenanceReport, ml: MlScoreResult): VerdictResult {
            if (provenance.aiVerified) {
                return VerdictResult(
                    state = CalibratedState.VERIFIED_AI,
                    pillLabel = "Verified AI",
                    aiPercent = 99,
                    provenance = provenance,
                    mlScore = ml,
                    explanation = provenance.summary,
                )
            }
            var prob = ml.aiProbability.coerceIn(0f, 1f)
            if (provenance.aiHint && prob < 0.75f) {
                prob = min(0.92f, prob + 0.22f)
            }
            val pct = (prob * 100f).toInt().coerceIn(0, 100)
            val (state, label) = when {
                prob >= 0.68f -> CalibratedState.LIKELY_AI to "Likely AI $pct%"
                prob <= 0.34f -> CalibratedState.LIKELY_REAL to "Likely Real"
                else -> CalibratedState.UNCERTAIN to "Uncertain"
            }
            return VerdictResult(
                state = state,
                pillLabel = label,
                aiPercent = pct,
                provenance = provenance,
                mlScore = ml,
                explanation = "${ml.engineName} (${ml.delegateUsed}): $pct% AI · ${ml.mediaType.label} (${ml.elapsedMs}ms)",
            )
        }

        fun shouldShowSmartUpdateBanner(
            prefs: AppPreferences,
            manifest: ModelManifestInfo?,
            nowMs: Long = System.currentTimeMillis(),
        ): Boolean {
            if (manifest == null) return false
            if (manifest.latestVersion == prefs.installedModelVersion) return false
            if (manifest.latestVersion == prefs.dismissedUpdateVersion) return false
            val updatesBehindMet = manifest.updatesBehind >= SMART_UPDATE_MIN_BEHIND
            val timeMet = prefs.lastUpdatePromptAtMs == 0L ||
                (nowMs - prefs.lastUpdatePromptAtMs) >= SMART_UPDATE_INTERVAL_MS
            return updatesBehindMet || timeMet
        }

        /**
         * Decodes the 5-class neural Media-Type head (`[1, 5]`):
         * `0=photo, 1=screenshot_ui, 2=meme_text, 3=art_3d_game, 4=photo_of_screen (mapped to PHOTO)`.
         */
        fun classifyMediaTypeFromLogits(logits: FloatArray): MediaType? {
            if (logits.size < 5) return null
            var bestIdx = 0
            var bestVal = logits[0]
            for (i in 1 until 5) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i]
                    bestIdx = i
                }
            }
            return when (bestIdx) {
                0 -> MediaType.PHOTO
                1 -> MediaType.SCREENSHOT_UI
                2 -> MediaType.MEME
                3 -> MediaType.GAME_3D
                4 -> MediaType.PHOTO
                else -> MediaType.PHOTO
            }
        }

        /**
         * Resolves relative manifest download paths (e.g. `/models/imacheck-lite-v1.0.0.onnx`)
         * against the manifest URL's origin while preserving full `https://` URLs verbatim.
         */
        fun resolveManifestAssetUrl(manifestUrl: String, rawDownloadUrl: String): String {
            val trimmed = rawDownloadUrl.trim()
            if (trimmed.isEmpty()) return ""
            if (trimmed.startsWith("https://") || trimmed.startsWith("http://")) return trimmed
            return runCatching {
                URL(URL(manifestUrl), trimmed).toString()
            }.getOrDefault(trimmed)
        }

        /**
         * Parses BOTH nested `/api/models/manifest` JSON (`lite: { version, downloadUrl, sha256, sequenceNumber }`,
         * `standard: { ... }`, or under `models: { lite, standard }`) AND flat manifest JSON.
         */
        fun parseModelManifestJson(body: String, manifestUrl: String): ModelManifestInfo {
            val json = JSONObject(body)
            val modelsObj = json.optJSONObject("models")
            val liteObj = json.optJSONObject("lite") ?: modelsObj?.optJSONObject("lite")
            val stdObj = json.optJSONObject("standard") ?: modelsObj?.optJSONObject("standard")

            val latestVersion = json.optString("latestVersion").ifBlank {
                liteObj?.optString("version").orEmpty().ifBlank {
                    stdObj?.optString("version").orEmpty().ifBlank {
                        json.optString("version", AppPreferences.BUNDLED_MODEL_VERSION)
                    }
                }
            }

            val updatesBehind = when {
                json.has("updatesBehind") -> json.optInt("updatesBehind", 1)
                liteObj != null && liteObj.has("sequenceNumber") -> liteObj.optInt("sequenceNumber", 1)
                json.has("sequenceNumber") -> json.optInt("sequenceNumber", 1)
                else -> 1
            }

            val releaseNotes = json.optString("releaseNotes").ifBlank {
                liteObj?.optString("releaseNotes").orEmpty()
            }.ifBlank { "Updated ONNX weights." }

            val rawLiteUrl = json.optString("liteUrl").ifBlank {
                liteObj?.optString("downloadUrl").orEmpty()
            }
            val rawStdUrl = json.optString("standardUrl").ifBlank {
                stdObj?.optString("downloadUrl").orEmpty().ifBlank { rawLiteUrl }
            }

            val liteSha = json.optString("liteSha256").ifBlank {
                liteObj?.optString("sha256").orEmpty()
            }
            val stdSha = json.optString("standardSha256").ifBlank {
                stdObj?.optString("sha256").orEmpty().ifBlank { liteSha }
            }

            val liteSizeBytes = liteObj?.optLong("sizeBytes", 0L) ?: json.optLong("liteSizeBytes", 0L)
            val stdSizeBytes = stdObj?.optLong("sizeBytes", 0L) ?: json.optLong("standardSizeBytes", 0L)

            return ModelManifestInfo(
                latestVersion = latestVersion,
                updatesBehind = updatesBehind,
                releaseNotes = releaseNotes,
                liteUrl = resolveManifestAssetUrl(manifestUrl, rawLiteUrl),
                liteSha256 = liteSha,
                standardUrl = resolveManifestAssetUrl(manifestUrl, rawStdUrl),
                standardSha256 = stdSha,
                liteSizeBytes = liteSizeBytes,
                standardSizeBytes = stdSizeBytes,
            )
        }

        private fun extractFloatArray(rawOut: Any?): FloatArray? = when (rawOut) {
            is Array<*> -> rawOut.firstOrNull() as? FloatArray
            is FloatArray -> rawOut
            else -> null
        }

        const val DEFAULT_INPUT_SIZE = 224
        const val NATIVE_CROP_MIN_SCALE_RATIO = 1.15f

        fun sigmoid(logit: Float): Float =
            (1.0 / (1.0 + exp(-logit.toDouble()))).toFloat().coerceIn(0f, 1f)

        /**
         * Aspect-preserving center square crop (prevents squashing/stretching portrait 9:16
         * or landscape 16:9 frames before resizing to `inputSize × inputSize`).
         */
        fun computeAspectPreservingCenterSquare(srcW: Int, srcH: Int): CropRect {
            val safeW = srcW.coerceAtLeast(1)
            val safeH = srcH.coerceAtLeast(1)
            val side = min(safeW, safeH)
            val left = (safeW - side) / 2
            val top = (safeH - side) / 2
            return CropRect(left = left, top = top, width = side, height = side)
        }

        /**
         * Generates up to 5 candidate native-resolution `inputSize × inputSize` 1:1 pixel crops
         * (center + 4 inner quadrants) when `min(w, h) >= inputSize` and
         * `max(w, h) > inputSize * 1.15f`.
         */
        fun computeNativeCandidateCrops(
            srcW: Int,
            srcH: Int,
            inputSize: Int = DEFAULT_INPUT_SIZE,
        ): List<CropRect> {
            val minDim = min(srcW, srcH)
            val maxDim = max(srcW, srcH)
            if (minDim < inputSize || maxDim <= (inputSize * NATIVE_CROP_MIN_SCALE_RATIO)) {
                return emptyList()
            }
            val maxLeft = (srcW - inputSize).coerceAtLeast(0)
            val maxTop = (srcH - inputSize).coerceAtLeast(0)
            val centers = listOf(
                0.50f to 0.50f,
                0.30f to 0.30f,
                0.70f to 0.30f,
                0.30f to 0.70f,
                0.70f to 0.70f,
            )
            return centers.map { (cxFrac, cyFrac) ->
                val left = ((srcW * cxFrac) - (inputSize / 2f)).toInt().coerceIn(0, maxLeft)
                val top = ((srcH * cyFrac) - (inputSize / 2f)).toInt().coerceIn(0, maxTop)
                CropRect(left = left, top = top, width = inputSize, height = inputSize)
            }.distinct()
        }

        /**
         * Selects the top [count] native-resolution candidate crops with the highest luminance
         * variance so flat sky/margin patches are skipped.
         */
        fun selectTopDetailCrops(
            candidates: List<CropRect>,
            varianceScores: List<Float>,
            count: Int = 2,
        ): List<CropRect> {
            if (candidates.isEmpty() || count <= 0) return emptyList()
            return candidates.indices
                .sortedByDescending { idx -> varianceScores.getOrElse(idx) { 0f } }
                .take(count)
                .map { candidates[it] }
        }

        /**
         * Fuses global aspect-preserving crop + native-resolution 1:1 crops:
         * - `ai_logit = 0.45 * global + 0.55 * mean(native)`
         * - `media_type_logits = 0.60 * global + 0.40 * mean(native)`
         * - `embedding = L2Normalize(mean(global + natives))`
         */
        fun fuseMultiCropOutputs(
            globalAiLogit: Float,
            nativeAiLogits: List<Float>,
            globalMediaLogits: FloatArray? = null,
            nativeMediaLogits: List<FloatArray> = emptyList(),
            globalEmbedding: FloatArray? = null,
            nativeEmbeddings: List<FloatArray> = emptyList(),
        ): FusedOnnxOutput {
            val fusedAi = if (nativeAiLogits.isEmpty()) {
                globalAiLogit
            } else {
                val meanNativeAi = nativeAiLogits.average().toFloat()
                0.45f * globalAiLogit + 0.55f * meanNativeAi
            }

            val fusedMedia = if (globalMediaLogits != null) {
                val validNatives = nativeMediaLogits.filter { it.size == globalMediaLogits.size }
                if (validNatives.isEmpty()) {
                    globalMediaLogits.copyOf()
                } else {
                    FloatArray(globalMediaLogits.size) { i ->
                        var sum = 0f
                        for (arr in validNatives) sum += arr[i]
                        val meanNative = sum / validNatives.size.toFloat()
                        0.60f * globalMediaLogits[i] + 0.40f * meanNative
                    }
                }
            } else {
                null
            }

            val allEmbeddings = buildList {
                if (globalEmbedding != null && globalEmbedding.isNotEmpty()) add(globalEmbedding)
                for (emb in nativeEmbeddings) {
                    if (emb.isNotEmpty() && (globalEmbedding == null || emb.size == globalEmbedding.size)) {
                        add(emb)
                    }
                }
            }
            val fusedEmbedding = if (allEmbeddings.isEmpty()) {
                null
            } else {
                val dim = allEmbeddings.first().size
                val meanVec = FloatArray(dim)
                for (vec in allEmbeddings) {
                    for (i in 0 until dim) {
                        meanVec[i] += vec[i]
                    }
                }
                val invCount = 1f / allEmbeddings.size.toFloat()
                var normSq = 0.0
                for (i in 0 until dim) {
                    meanVec[i] *= invCount
                    normSq += meanVec[i] * meanVec[i]
                }
                val norm = sqrt(normSq).toFloat()
                if (norm > 1e-8f) {
                    for (i in 0 until dim) meanVec[i] /= norm
                }
                meanVec
            }

            return FusedOnnxOutput(
                aiLogit = fusedAi,
                mediaLogits = fusedMedia,
                embedding = fusedEmbedding,
            )
        }
    }
}
