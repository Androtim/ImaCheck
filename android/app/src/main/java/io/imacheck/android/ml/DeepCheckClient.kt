package io.imacheck.android.ml

import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.MediaType
import io.imacheck.android.model.MlScoreResult
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.DataOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID

/**
 * Optional Cloud Deep Check client (`/api/deep-check`) used only when the user selects
 * `Uncertain` (AUTO_UNCERTAIN) or `Always` (AUTO_ALWAYS) in Scan Mode.
 * Falls back silently to the local on-device verdict whenever offline or unreachable.
 */
class DeepCheckClient {

    suspend fun runDeepCheck(
        imageBytes: ByteArray,
        provenance: ProvenanceReport,
        localVerdict: VerdictResult,
        serverUrl: String,
    ): Result<VerdictResult> = withContext(Dispatchers.IO) {
        runCatching {
            val trimmedUrl = serverUrl.trim()
            require(trimmedUrl.startsWith("https://") || trimmedUrl.startsWith("http://")) {
                "Invalid Deep Check URL."
            }

            val boundary = "----ImaCheckBoundary${UUID.randomUUID().toString().replace("-", "")}"
            val conn = (URL(trimmedUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 8_000
                readTimeout = 20_000
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
                setRequestProperty("Accept", "application/json")
                setRequestProperty("User-Agent", "ImaCheck-Android")
            }

            val startMs = System.currentTimeMillis()
            DataOutputStream(conn.outputStream).use { out ->
                out.writeBytes("--$boundary\r\n")
                out.writeBytes("Content-Disposition: form-data; name=\"file\"; filename=\"check.jpg\"\r\n")
                out.writeBytes("Content-Type: image/jpeg\r\n\r\n")
                out.write(imageBytes)
                out.writeBytes("\r\n--$boundary--\r\n")
                out.flush()
            }

            val code = conn.responseCode
            check(code in 200..299) { "Deep Check server returned HTTP $code." }
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            parseDeepCheckResponse(
                body = body,
                provenance = provenance,
                localVerdict = localVerdict,
                elapsedMs = System.currentTimeMillis() - startMs,
            )
        }
    }

    companion object {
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
            val root = JSONObject(body)
            val mlObj = root.optJSONObject("ml") ?: root

            val rawProb = when {
                mlObj.has("aiProbability") -> mlObj.optDouble("aiProbability", localVerdict.mlScore.aiProbability.toDouble())
                root.has("aiProbability") -> root.optDouble("aiProbability", localVerdict.mlScore.aiProbability.toDouble())
                else -> localVerdict.mlScore.aiProbability.toDouble()
            }.toFloat().coerceIn(0f, 1f)

            val modelTier = mlObj.optString("modelTier").takeIf { it.isNotBlank() }
                ?: root.optString("modelTier").takeIf { it.isNotBlank() }
                ?: "cloud-teacher"

            val modelVersion = mlObj.optString("teacherModelVersion").takeIf { it.isNotBlank() }
                ?: mlObj.optString("modelVersion").takeIf { it.isNotBlank() }
                ?: root.optString("teacherModelVersion").takeIf { it.isNotBlank() }
                ?: root.optString("modelVersion").takeIf { it.isNotBlank() }
                ?: "2.0.0"

            val rawMedia = mlObj.optString("mediaType", "").lowercase()
            val mediaType = when (rawMedia) {
                "screenshot_ui", "screenshot" -> MediaType.SCREENSHOT_UI
                "meme_text", "meme" -> MediaType.MEME
                "art_3d_game", "game_3d", "3d" -> MediaType.GAME_3D
                "photo", "photo_of_screen" -> MediaType.PHOTO
                else -> localVerdict.mlScore.mediaType
            }

            val serverElapsed = mlObj.optLong("elapsedMs", elapsedMs).coerceAtLeast(1L)
            val engineLabel = formatEngineLabel(
                modelTier = modelTier,
                modelVersion = modelVersion,
                fallbackEngineName = "Cloud Teacher",
                delegateUsed = "Cloud",
            )

            val ml = localVerdict.mlScore.copy(
                engineName = engineLabel,
                aiProbability = rawProb,
                confidence = mlObj.optDouble("confidence", 0.85).toFloat().coerceIn(0f, 1f),
                mediaType = mediaType,
                delegateUsed = "Cloud",
                elapsedMs = serverElapsed,
                modelTierLabel = modelTier,
                modelVersion = modelVersion,
            )
            return OnnxDetectorEngine.calibrateVerdict(provenance, ml)
        }
    }
}
