package io.imacheck.android.ml

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.CalibratedState
import io.imacheck.android.model.MediaType
import io.imacheck.android.model.MlScoreResult
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.ScanMode
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets

/**
 * Cloud Teacher Deep Check client (`POST /api/deep-check`) using the exact JSON contract:
 * `Content-Type: application/json; charset=utf-8` with
 * `{"consentConfirmed": true, "imageBase64": "...", "mimeType": "image/jpeg", "filename": "check.jpg", "localScore": ...}`.
 *
 * Automatically downsamples oversized (> 3.5 MB) camera images to max 2048px JPEG so
 * Cloud Run never rejects with HTTP 413 while preserving full 5-crop native 1:1 resolution.
 */
class DeepCheckClient {

    suspend fun runDeepCheck(
        imageBytes: ByteArray,
        provenance: ProvenanceReport,
        localVerdict: VerdictResult,
        serverUrl: String,
        deviceToken: String? = null,
    ): Result<VerdictResult> = withContext(Dispatchers.IO) {
        runCatching {
            val trimmedUrl = serverUrl.trim()
            require(trimmedUrl.startsWith("https://") || trimmedUrl.startsWith("http://")) {
                "Invalid Deep Check URL."
            }

            val uploadBytes = downsampleIfOversized(imageBytes)
            val b64 = Base64.encodeToString(uploadBytes, Base64.NO_WRAP)
            val requestBody = buildDeepCheckRequestJson(
                imageBase64 = b64,
                mimeType = "image/jpeg",
                filename = "check.jpg",
                localScore = localVerdict.mlScore.aiProbability,
            )

            val conn = (URL(trimmedUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 10_000
                readTimeout = 35_000
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Accept", "application/json")
                setRequestProperty("User-Agent", "ImaCheck-Android")
                if (!deviceToken.isNullOrBlank()) {
                    setRequestProperty("Authorization", "Bearer $deviceToken")
                }
            }

            val startMs = System.currentTimeMillis()
            conn.outputStream.use { out ->
                out.write(requestBody.toByteArray(StandardCharsets.UTF_8))
                out.flush()
            }

            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream)
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            check(code in 200..299) {
                val errMsg = (MiniJson.parse(body) as? Map<*, *>)?.get("error") as? String
                errMsg?.takeIf { it.isNotBlank() } ?: "Deep Check server returned HTTP $code."
            }

            parseDeepCheckResponse(
                body = body,
                provenance = provenance,
                localVerdict = localVerdict,
                elapsedMs = System.currentTimeMillis() - startMs,
            )
        }
    }

    /**
     * Unified convenience entry point for Gallery, Camera, Share Sheet, and Quick Settings 1-tap scans.
     * Encodes [bitmap] as JPEG (quality 90, max side 2048px) when [originalBytesOrNull] is null.
     */
    suspend fun runDeepCheckForBitmap(
        bitmap: Bitmap?,
        originalBytesOrNull: ByteArray?,
        provenance: ProvenanceReport,
        localVerdict: VerdictResult,
        prefs: AppPreferences,
    ): Result<VerdictResult> = withContext(Dispatchers.IO) {
        val bytes = originalBytesOrNull ?: bitmap?.takeIf { !it.isRecycled }?.let {
            encodeBitmapForCloud(it, maxSide = MAX_CLOUD_SIDE_PX, quality = 90)
        }
        if (bytes == null || bytes.isEmpty()) {
            return@withContext Result.failure(IllegalArgumentException("No image bytes available for Deep Check."))
        }
        runDeepCheck(
            imageBytes = bytes,
            provenance = provenance,
            localVerdict = localVerdict,
            serverUrl = prefs.deepCheckServerUrl,
            deviceToken = prefs.deviceToken,
        )
    }

    private fun downsampleIfOversized(rawBytes: ByteArray): ByteArray {
        if (rawBytes.size <= MAX_RAW_UPLOAD_BYTES) return rawBytes
        val decoded = runCatching {
            BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
        }.getOrNull() ?: return rawBytes
        return try {
            encodeBitmapForCloud(decoded, maxSide = MAX_CLOUD_SIDE_PX, quality = 88)
        } finally {
            decoded.recycle()
        }
    }

    companion object {
        const val MAX_RAW_UPLOAD_BYTES = 3_500_000
        const val MAX_CLOUD_SIDE_PX = 2048

        fun encodeBitmapForCloud(
            bitmap: Bitmap,
            maxSide: Int = MAX_CLOUD_SIDE_PX,
            quality: Int = 90,
        ): ByteArray {
            val w = bitmap.width.coerceAtLeast(1)
            val h = bitmap.height.coerceAtLeast(1)
            val largest = maxOf(w, h)
            val target = if (largest > maxSide) {
                val scale = maxSide.toFloat() / largest.toFloat()
                Bitmap.createScaledBitmap(
                    bitmap,
                    (w * scale).toInt().coerceAtLeast(1),
                    (h * scale).toInt().coerceAtLeast(1),
                    true,
                )
            } else {
                bitmap
            }
            return try {
                val out = ByteArrayOutputStream()
                target.compress(Bitmap.CompressFormat.JPEG, quality, out)
                out.toByteArray()
            } finally {
                if (target !== bitmap) target.recycle()
            }
        }

        fun shouldAutoDeepCheck(
            prefs: AppPreferences,
            provenance: ProvenanceReport,
            localVerdict: VerdictResult,
        ): Boolean {
            if (provenance.aiVerified) return false
            return when (prefs.scanMode) {
                ScanMode.LOCAL_FIRST -> false
                ScanMode.AUTO_UNCERTAIN -> localVerdict.state == CalibratedState.UNCERTAIN
                ScanMode.AUTO_ALWAYS -> true
            }
        }

        fun buildDeepCheckRequestJson(
            imageBase64: String,
            mimeType: String = "image/jpeg",
            filename: String = "check.jpg",
            localScore: Float? = null,
        ): String {
            fun esc(s: String): String = buildString(s.length + 8) {
                for (ch in s) {
                    when (ch) {
                        '\\' -> append("\\\\")
                        '"' -> append("\\\"")
                        '\n' -> append("\\n")
                        '\r' -> append("\\r")
                        '\t' -> append("\\t")
                        else -> append(ch)
                    }
                }
            }
            return buildString {
                append("{")
                append("\"consentConfirmed\":true,")
                append("\"imageBase64\":\"").append(esc(imageBase64)).append("\",")
                append("\"mimeType\":\"").append(esc(mimeType)).append("\",")
                append("\"filename\":\"").append(esc(filename)).append("\"")
                if (localScore != null && localScore.isFinite()) {
                    append(",\"localScore\":").append("%.4f".format(localScore.coerceIn(0f, 1f)))
                }
                append("}")
            }
        }

        fun formatEngineLabel(ml: MlScoreResult): String = formatEngineLabel(
            modelTier = ml.modelTierLabel,
            modelVersion = ml.modelVersion,
            fallbackEngineName = ml.engineName,
            delegateUsed = ml.delegateUsed,
        )

        fun formatEngineLabel(
            modelTier: String?,
            modelVersion: String?,
            fallbackEngineName: String,
            delegateUsed: String,
        ): String {
            val tier = modelTier?.trim()?.lowercase().orEmpty()
            val cleanVer = modelVersion?.trim()?.removePrefix("v")?.takeIf { it.isNotEmpty() }
            return when (tier) {
                "cloud-teacher", "teacher", "cloud_teacher" ->
                    "Cloud Teacher (v${cleanVer ?: "2.0.0"})"
                "standard" ->
                    "Local Standard (v${cleanVer ?: AppPreferences.BUNDLED_MODEL_VERSION}) · $delegateUsed"
                "lite" ->
                    "Local Lite (v${cleanVer ?: AppPreferences.BUNDLED_MODEL_VERSION}) · $delegateUsed"
                else ->
                    "$fallbackEngineName ($delegateUsed)"
            }
        }

        fun parseDeepCheckResponse(
            body: String,
            provenance: ProvenanceReport,
            localVerdict: VerdictResult,
            elapsedMs: Long,
        ): VerdictResult {
            val root = (MiniJson.parse(body) as? Map<*, *>)
                ?: throw IllegalArgumentException("Invalid JSON response from Deep Check server.")
            val mlMap = (root["ml"] as? Map<*, *>) ?: root
            val verdictMap = root["verdict"] as? Map<*, *>

            val rawProb = (
                asDouble(mlMap["aiProbability"])
                    ?: asDouble(verdictMap?.get("aiProbability"))
                    ?: asDouble(root["aiProbability"])
                    ?: localVerdict.mlScore.aiProbability.toDouble()
                ).toFloat().coerceIn(0f, 1f)

            val confidence = (
                asDouble(mlMap["confidence"])
                    ?: asDouble(verdictMap?.get("confidence"))
                    ?: 0.85
                ).toFloat().coerceIn(0f, 1f)

            val modelTier = asNonBlankString(mlMap["modelTier"])
                ?: asNonBlankString(root["modelTier"])
                ?: "cloud-teacher"

            val modelVersion = asNonBlankString(mlMap["teacherModelVersion"])
                ?: asNonBlankString(mlMap["modelVersion"])
                ?: asNonBlankString(root["teacherModelVersion"])
                ?: asNonBlankString(root["modelVersion"])
                ?: "2.0.0"

            val cropCount = asInt(mlMap["cropCount"]) ?: localVerdict.mlScore.cropCount
            val nativeResolutionCrops = asInt(mlMap["nativeResolutionCrops"])
                ?: localVerdict.mlScore.nativeResolutionCrops

            val origDims = mlMap["originalDimensions"] as? Map<*, *>
            val srcWidth = asInt(origDims?.get("width")) ?: localVerdict.mlScore.sourceWidth
            val srcHeight = asInt(origDims?.get("height")) ?: localVerdict.mlScore.sourceHeight

            val rawMedia = asNonBlankString(mlMap["mediaType"])?.lowercase().orEmpty()
            val mediaType = when (rawMedia) {
                "screenshot_ui", "screenshot" -> MediaType.SCREENSHOT_UI
                "meme_text", "meme" -> MediaType.MEME
                "art_3d_game", "game_3d", "3d" -> MediaType.GAME_3D
                "photo", "photo_of_screen" -> MediaType.PHOTO
                else -> localVerdict.mlScore.mediaType
            }

            val serverLatency = (
                asLong(root["latencyMs"])
                    ?: asLong(mlMap["elapsedMs"])
                    ?: elapsedMs
                ).coerceAtLeast(1L)

            val engineLabel = formatEngineLabel(
                modelTier = modelTier,
                modelVersion = modelVersion,
                fallbackEngineName = "Cloud Teacher",
                delegateUsed = "Cloud",
            )

            val ml = localVerdict.mlScore.copy(
                engineName = engineLabel,
                aiProbability = rawProb,
                confidence = confidence,
                mediaType = mediaType,
                delegateUsed = "Cloud",
                elapsedMs = serverLatency,
                sourceWidth = srcWidth,
                sourceHeight = srcHeight,
                cropCount = cropCount,
                nativeResolutionCrops = nativeResolutionCrops,
                modelTierLabel = modelTier,
                modelVersion = modelVersion,
            )
            return OnnxDetectorEngine.calibrateVerdict(provenance, ml)
        }

        private fun asDouble(v: Any?): Double? = when (v) {
            is Number -> v.toDouble().takeIf { it.isFinite() }
            is String -> v.toDoubleOrNull()?.takeIf { it.isFinite() }
            else -> null
        }

        private fun asInt(v: Any?): Int? = asDouble(v)?.toInt()

        private fun asLong(v: Any?): Long? = asDouble(v)?.toLong()

        private fun asNonBlankString(v: Any?): String? =
            (v as? String)?.trim()?.takeIf { it.isNotEmpty() }
    }
}

/**
 * Tiny zero-dependency pure-Kotlin JSON parser so DeepCheckClient response parsing
 * executes identically on Android devices and headless JVM unit tests (without Android
 * org.json stub limitations).
 */
internal object MiniJson {
    fun parse(input: String): Any? {
        val parser = Parser(input)
        val value = parser.parseValue()
        return value
    }

    private class Parser(private val s: String) {
        private var pos = 0

        fun parseValue(): Any? {
            skipWs()
            if (pos >= s.length) return null
            return when (s[pos]) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> parseString()
                't' -> { pos += 4; true }
                'f' -> { pos += 5; false }
                'n' -> { pos += 4; null }
                else -> parseNumber()
            }
        }

        private fun parseObject(): Map<String, Any?> {
            val map = LinkedHashMap<String, Any?>()
            pos++ // '{'
            skipWs()
            if (pos < s.length && s[pos] == '}') {
                pos++
                return map
            }
            while (pos < s.length) {
                skipWs()
                if (pos >= s.length || s[pos] != '"') break
                val key = parseString()
                skipWs()
                if (pos < s.length && s[pos] == ':') pos++
                val value = parseValue()
                map[key] = value
                skipWs()
                if (pos < s.length && s[pos] == ',') {
                    pos++
                } else if (pos < s.length && s[pos] == '}') {
                    pos++
                    break
                } else {
                    break
                }
            }
            return map
        }

        private fun parseArray(): List<Any?> {
            val list = ArrayList<Any?>()
            pos++ // '['
            skipWs()
            if (pos < s.length && s[pos] == ']') {
                pos++
                return list
            }
            while (pos < s.length) {
                list += parseValue()
                skipWs()
                if (pos < s.length && s[pos] == ',') {
                    pos++
                } else if (pos < s.length && s[pos] == ']') {
                    pos++
                    break
                } else {
                    break
                }
            }
            return list
        }

        private fun parseString(): String {
            pos++ // opening '"'
            val sb = StringBuilder()
            while (pos < s.length) {
                val ch = s[pos++]
                if (ch == '"') break
                if (ch == '\\' && pos < s.length) {
                    when (val esc = s[pos++]) {
                        '"', '\\', '/' -> sb.append(esc)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            if (pos + 4 <= s.length) {
                                val hex = s.substring(pos, pos + 4)
                                sb.append(hex.toInt(16).toChar())
                                pos += 4
                            }
                        }
                        else -> sb.append(esc)
                    }
                } else {
                    sb.append(ch)
                }
            }
            return sb.toString()
        }

        private fun parseNumber(): Double {
            val start = pos
            while (pos < s.length && s[pos] in "0123456789+-eE.") {
                pos++
            }
            return s.substring(start, pos).toDoubleOrNull() ?: 0.0
        }

        private fun skipWs() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }
    }
}
