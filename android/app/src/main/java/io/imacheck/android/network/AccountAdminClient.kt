package io.imacheck.android.network

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import io.imacheck.android.camera.BitmapOrientationHelper
import io.imacheck.android.ml.DeepCheckClient
import io.imacheck.android.ml.MiniJson
import io.imacheck.android.model.MediaType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.net.URLDecoder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import kotlin.math.sqrt

data class UserAccountProfile(
    val uid: String,
    val email: String,
    val displayName: String,
    val role: String,
    val banned: Boolean,
    val dailyLimit: Int,
)

data class ContributionReceipt(
    val id: String,
    val status: String,
    val appliedToOnlineModel: Boolean,
)

data class AdminSubmissionItem(
    val id: String,
    val ownerId: String,
    val contributorEmail: String,
    val label: String,
    val mediaType: String,
    val sourceMode: String,
    val platformTag: String,
    val status: String,
    val appliedToOnlineModel: Boolean,
    val thumbnailDataUrl: String?,
    val createdAt: String,
    val unlearned: Boolean = false,
)

data class AdminContributorItem(
    val uid: String,
    val email: String,
    val displayName: String,
    val role: String,
    val banned: Boolean,
    val rateLimitPerDay: Int,
    val dailyCount: Int,
    val total: Int,
    val approvedCount: Int,
    val deniedCount: Int,
    val pendingCount: Int,
)

data class AdminApplicationItem(
    val id: String,
    val ownerId: String,
    val email: String,
    val displayName: String,
    val reason: String,
    val status: String,
    val createdAt: String,
)

data class AdminOverviewData(
    val onlineHeadSamples: Int,
    val pendingCount: Int,
    val totalSubmissions: Int,
    val activeContributors: Int,
    val submissions: List<AdminSubmissionItem>,
    val contributors: List<AdminContributorItem>,
    val applications: List<AdminApplicationItem> = emptyList(),
)

data class SubmissionDecisionReceipt(
    val submissionId: String,
    val newStatus: String,
    val unlearned: Boolean,
    val onlineHeadSamples: Int?,
)

data class ConsolidationArchitecture(
    val teacherBackbone: String,
    val teacherParamsM: Double,
    val headHiddenDim: Int,
    val extraResidualBlocks: Int,
    val loraRank: Int,
)

data class ConsolidationNextPlan(
    val action: String,
    val teacherBackbone: String,
    val teacherParamsM: Double,
    val headHiddenDim: Int,
    val extraResidualBlocks: Int,
    val loraRank: Int,
    val reason: String,
)

data class ConsolidationJobInfo(
    val state: String,
    val executionName: String?,
    val startedAt: String?,
    val mode: String?,
)

data class ConsolidationStatus(
    val newApprovedSinceLastRun: Int,
    val threshold: Int,
    val autoTriggerEnabled: Boolean,
    val cooldownHours: Int,
    val lastRunAt: String?,
    val lastPromotedVersion: String?,
    val activeJob: ConsolidationJobInfo?,
    val currentArchitecture: ConsolidationArchitecture,
    val nextPlan: ConsolidationNextPlan,
)

data class ConsolidationTriggerReceipt(
    val triggered: Boolean,
    val mode: String,
    val executionName: String?,
    val status: ConsolidationStatus?,
)

/**
 * Authenticated HTTP client for:
 * - 1-tap Google Sign-In (`imacheck://connect?token=...`) & `/api/me/profile`
 * - 1-tap Dataset Contributions (`POST /api/contributions`)
 * - Native Mobile Admin Console (`/api/admin/overview`, `/api/admin/submissions/:id/decide`,
 *   `/api/admin/applications/:id/decide`, `/api/admin/users/:uid/moderation`)
 */
class AccountAdminClient {

    suspend fun fetchProfile(
        serverUrl: String,
        token: String,
    ): Result<UserAccountProfile> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val body = httpRequest(
                url = "$origin/api/me/profile",
                method = "GET",
                token = token,
            )
            val root = JSONObject(body)
            val p = root.optJSONObject("profile") ?: root
            UserAccountProfile(
                uid = p.optString("ownerId", p.optString("id", p.optString("uid", ""))),
                email = p.optString("email", ""),
                displayName = p.optString("displayName", ""),
                role = p.optString("role", "user").ifBlank { "user" },
                banned = p.optBoolean("banned", false),
                dailyLimit = p.optInt("rateLimitPerDay", p.optInt("dailyLimit", 25)),
            )
        }
    }

    suspend fun submitContribution(
        serverUrl: String,
        token: String,
        imageBytes: ByteArray,
        label: String,
        mediaType: MediaType,
        sourceMode: String = "upload",
        sourceApp: String = "android_app",
        localScore: Float? = null,
        embedding: List<Float> = emptyList(),
        thumbnailBitmap: Bitmap? = null,
    ): Result<ContributionReceipt> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            // Send crisp full-res JPEG (<= 2048px, quality 90) so Admin can inspect full-res detail
            val uploadBytes = prepareFullResContributionBytes(imageBytes, thumbnailBitmap)
            val imgBase64 = Base64.encodeToString(uploadBytes, Base64.NO_WRAP)
            val thumbDataUrl = thumbnailBitmap?.let { encodeThumbnailDataUrl(it) }
            val payloadJson = buildContributionPayloadJson(
                imageBase64 = imgBase64,
                label = label,
                mediaType = mediaType,
                sourceMode = sourceMode,
                sourceApp = sourceApp,
                localScore = localScore,
                embedding = normalizeEmbedding64(embedding, uploadBytes),
                thumbnailDataUrl = thumbDataUrl,
            )
            val body = httpRequest(
                url = "$origin/api/contributions",
                method = "POST",
                token = token,
                jsonBody = payloadJson,
            )
            val root = JSONObject(body)
            val sub = root.optJSONObject("submission") ?: root
            ContributionReceipt(
                id = sub.optString("id", ""),
                status = sub.optString("status", "pending"),
                appliedToOnlineModel = sub.optBoolean("appliedToOnlineModel", false),
            )
        }
    }

    suspend fun fetchAdminOverview(
        serverUrl: String,
        token: String,
    ): Result<AdminOverviewData> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val body = httpRequest(
                url = "$origin/api/admin/overview",
                method = "GET",
                token = token,
            )
            val root = JSONObject(body)
            val onlineObj = root.optJSONObject("onlineModel")
            val onlineSamples = onlineObj?.optInt("sampleCount", 0) ?: 0

            val emailByUid = mutableMapOf<String, String>()
            val usersArr = root.optJSONArray("users")
            if (usersArr != null) {
                for (i in 0 until usersArr.length()) {
                    val u = usersArr.optJSONObject(i) ?: continue
                    val uid = u.optString("ownerId", u.optString("id", ""))
                    val email = u.optString("email", "")
                    if (uid.isNotBlank() && email.isNotBlank()) {
                        emailByUid[uid] = email
                    }
                }
            }

            val contributors = mutableListOf<AdminContributorItem>()
            val contribArr = root.optJSONArray("contributors")
            if (contribArr != null) {
                for (i in 0 until contribArr.length()) {
                    val c = contribArr.optJSONObject(i) ?: continue
                    val uid = c.optString("uid", "")
                    val email = c.optString("email", emailByUid[uid].orEmpty())
                    if (uid.isNotBlank() && email.isNotBlank()) {
                        emailByUid[uid] = email
                    }
                    contributors += AdminContributorItem(
                        uid = uid,
                        email = email,
                        displayName = c.optString("displayName", ""),
                        role = c.optString("role", "user"),
                        banned = c.optBoolean("banned", false),
                        rateLimitPerDay = c.optInt("rateLimitPerDay", 0),
                        dailyCount = c.optInt("dailyCount", 0),
                        total = c.optInt("total", 0),
                        approvedCount = c.optInt("approvedCount", 0),
                        deniedCount = c.optInt("deniedCount", 0),
                        pendingCount = c.optInt("pendingCount", 0),
                    )
                }
            }

            val submissions = mutableListOf<AdminSubmissionItem>()
            val subsArr = root.optJSONArray("submissions")
            var pendingCount = 0
            if (subsArr != null) {
                for (i in 0 until subsArr.length()) {
                    val s = subsArr.optJSONObject(i) ?: continue
                    val ownerId = s.optString("ownerId", "")
                    val status = s.optString("status", "pending")
                    if (status == "pending") pendingCount++
                    val thumb = s.optString("thumbnailDataUrl", "")
                        .ifBlank { s.optString("previewDataUrl", "") }
                        .takeIf { it.isNotBlank() }
                    submissions += AdminSubmissionItem(
                        id = s.optString("id", ""),
                        ownerId = ownerId,
                        contributorEmail = emailByUid[ownerId] ?: ownerId.take(12),
                        label = s.optString("label", "ai"),
                        mediaType = s.optString("mediaType", "photo"),
                        sourceMode = s.optString("sourceMode", "upload"),
                        platformTag = s.optString("platformTag", ""),
                        status = status,
                        appliedToOnlineModel = s.optBoolean("appliedToOnlineModel", false),
                        thumbnailDataUrl = thumb,
                        createdAt = s.optString("createdAt", ""),
                    )
                }
            }

            val applications = mutableListOf<AdminApplicationItem>()
            val appsArr = root.optJSONArray("applications")
            if (appsArr != null) {
                for (i in 0 until appsArr.length()) {
                    val a = appsArr.optJSONObject(i) ?: continue
                    val ownerId = a.optString("ownerId", "")
                    applications += AdminApplicationItem(
                        id = a.optString("id", ""),
                        ownerId = ownerId,
                        email = a.optString("email", emailByUid[ownerId].orEmpty()),
                        displayName = a.optString("displayName", ""),
                        reason = a.optString("reason", ""),
                        status = a.optString("status", "pending"),
                        createdAt = a.optString("createdAt", ""),
                    )
                }
            }

            AdminOverviewData(
                onlineHeadSamples = onlineSamples,
                pendingCount = pendingCount,
                totalSubmissions = submissions.size,
                activeContributors = contributors.size,
                submissions = submissions,
                contributors = contributors,
                applications = applications,
            )
        }
    }

    /**
     * Fetches the full-resolution submission image from `GET /api/admin/submissions/{id}/image`.
     * Returns `Pair(uprightBitmap, resolution)` where `resolution` is `"full"` or `"thumbnail"`
     * from the `X-ImaCheck-Image-Resolution` response header.
     */
    suspend fun fetchSubmissionFullImage(
        serverUrl: String,
        token: String,
        submissionId: String,
    ): Result<Pair<Bitmap, String>> = withContext(Dispatchers.IO) {
        runCatching {
            val imageUrl = buildSubmissionImageUrl(serverUrl, submissionId)
            val conn = (URL(imageUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 10_000
                readTimeout = 25_000
                requestMethod = "GET"
                setRequestProperty("Authorization", "Bearer $token")
                setRequestProperty("Accept", "image/*")
                setRequestProperty("User-Agent", "ImaCheck-Android")
            }
            val code = conn.responseCode
            check(code in 200..299) { "Image fetch returned HTTP $code." }
            val resolutionHeader = conn.getHeaderField("X-ImaCheck-Image-Resolution")
                ?.trim()
                ?.lowercase()
                ?.takeIf { it == "full" || it == "thumbnail" }
                ?: "full"
            val rawBytes = conn.inputStream.use { it.readBytes() }
            val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
                ?: throw IllegalStateException("Unable to decode submission image.")
            val upright = BitmapOrientationHelper.applyExifOrientation(rawBytes, decoded)
            upright to resolutionHeader
        }
    }

    suspend fun reviewSubmission(
        serverUrl: String,
        token: String,
        submissionId: String,
        decision: String,
    ): Result<SubmissionDecisionReceipt> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val payload = JSONObject().put("decision", decision).toString()
            val body = httpRequest(
                url = "$origin/api/admin/submissions/$submissionId/decide",
                method = "POST",
                token = token,
                jsonBody = payload,
            )
            val root = JSONObject(body)
            val sub = root.optJSONObject("submission")
            val online = root.optJSONObject("onlineModel")
            SubmissionDecisionReceipt(
                submissionId = submissionId,
                newStatus = sub?.optString("status") ?: if (decision == "approve") "approved" else "denied",
                unlearned = root.optBoolean("unlearned", false),
                onlineHeadSamples = if (online != null && online.has("sampleCount")) {
                    online.optInt("sampleCount")
                } else {
                    null
                },
            )
        }
    }

    suspend fun reviewContributorApplication(
        serverUrl: String,
        token: String,
        appId: String,
        decision: String,
    ): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val payload = JSONObject().put("decision", decision).toString()
            httpRequest(
                url = "$origin/api/admin/applications/$appId/decide",
                method = "POST",
                token = token,
                jsonBody = payload,
            )
            Unit
        }
    }

    suspend fun updateUserModeration(
        serverUrl: String,
        token: String,
        uid: String,
        role: String? = null,
        banned: Boolean? = null,
        rateLimitPerDay: Int? = null,
    ): Result<UserAccountProfile> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val payload = JSONObject().apply {
                if (role != null) put("role", role)
                if (banned != null) put("banned", banned)
                if (rateLimitPerDay != null) put("rateLimitPerDay", rateLimitPerDay)
            }.toString()
            val body = httpRequest(
                url = "$origin/api/admin/users/$uid/moderation",
                method = "POST",
                token = token,
                jsonBody = payload,
            )
            val root = JSONObject(body)
            val p = root.optJSONObject("profile") ?: root
            UserAccountProfile(
                uid = p.optString("ownerId", p.optString("id", uid)),
                email = p.optString("email", ""),
                displayName = p.optString("displayName", ""),
                role = p.optString("role", role ?: "user"),
                banned = p.optBoolean("banned", banned ?: false),
                dailyLimit = p.optInt("rateLimitPerDay", rateLimitPerDay ?: 25),
            )
        }
    }

    suspend fun fetchConsolidationStatus(
        serverUrl: String,
        token: String,
    ): Result<ConsolidationStatus> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val body = httpRequest(
                url = "$origin/api/admin/consolidation/status",
                method = "GET",
                token = token,
            )
            parseConsolidationStatusJson(body)
        }
    }

    suspend fun updateConsolidationConfig(
        serverUrl: String,
        token: String,
        threshold: Int,
        autoTriggerEnabled: Boolean,
        cooldownHours: Int = 24,
    ): Result<ConsolidationStatus> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val payload = JSONObject().apply {
                put("threshold", threshold)
                put("autoTriggerEnabled", autoTriggerEnabled)
                put("cooldownHours", cooldownHours)
            }.toString()
            val body = httpRequest(
                url = "$origin/api/admin/consolidation/config",
                method = "POST",
                token = token,
                jsonBody = payload,
            )
            parseConsolidationStatusJson(body)
        }
    }

    suspend fun triggerConsolidation(
        serverUrl: String,
        token: String,
        force: Boolean = true,
    ): Result<ConsolidationTriggerReceipt> = withContext(Dispatchers.IO) {
        runCatching {
            val origin = resolveServerOrigin(serverUrl)
            val payload = JSONObject().put("force", force).toString()
            val body = httpRequest(
                url = "$origin/api/admin/consolidation/trigger",
                method = "POST",
                token = token,
                jsonBody = payload,
            )
            val root = (MiniJson.parse(body) as? Map<*, *>)
                ?: throw IllegalArgumentException("Invalid trigger response.")
            val statusMap = root["status"] as? Map<*, *>
            val parsedStatus = statusMap?.let { parseConsolidationStatusMap(it) }
            ConsolidationTriggerReceipt(
                triggered = root["triggered"] as? Boolean ?: true,
                mode = (root["mode"] as? String)?.takeIf { it.isNotBlank() } ?: "manual",
                executionName = (root["executionName"] as? String)?.takeIf { it.isNotBlank() },
                status = parsedStatus,
            )
        }
    }

    private fun prepareFullResContributionBytes(
        rawBytes: ByteArray,
        fallbackBitmap: Bitmap?,
    ): ByteArray {
        val decoded = runCatching {
            BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
        }.getOrNull()
        if (decoded != null) {
            return try {
                val upright = BitmapOrientationHelper.applyExifOrientation(rawBytes, decoded)
                try {
                    if (rawBytes.size <= DeepCheckClient.MAX_RAW_UPLOAD_BYTES &&
                        maxOf(upright.width, upright.height) <= DeepCheckClient.MAX_CLOUD_SIDE_PX &&
                        upright === decoded
                    ) {
                        rawBytes
                    } else {
                        DeepCheckClient.encodeBitmapForCloud(
                            bitmap = upright,
                            maxSide = DeepCheckClient.MAX_CLOUD_SIDE_PX,
                            quality = 90,
                        )
                    }
                } finally {
                    if (upright !== decoded) upright.recycle()
                }
            } finally {
                if (!decoded.isRecycled) decoded.recycle()
            }
        }
        return fallbackBitmap?.takeIf { !it.isRecycled }?.let {
            DeepCheckClient.encodeBitmapForCloud(
                bitmap = it,
                maxSide = DeepCheckClient.MAX_CLOUD_SIDE_PX,
                quality = 90,
            )
        } ?: rawBytes
    }

    private fun encodeThumbnailDataUrl(bitmap: Bitmap): String? {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return null
        return runCatching {
            val maxDim = 220f
            val scale = minOf(1f, maxDim / maxOf(bitmap.width, bitmap.height).toFloat())
            val w = (bitmap.width * scale).toInt().coerceAtLeast(32)
            val h = (bitmap.height * scale).toInt().coerceAtLeast(32)
            val scaled = if (scale < 1f) Bitmap.createScaledBitmap(bitmap, w, h, true) else bitmap
            try {
                val out = ByteArrayOutputStream()
                scaled.compress(Bitmap.CompressFormat.JPEG, 76, out)
                val b64 = Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
                "data:image/jpeg;base64,$b64"
            } finally {
                if (scaled !== bitmap) scaled.recycle()
            }
        }.getOrNull()
    }

    private fun httpRequest(
        url: String,
        method: String,
        token: String,
        jsonBody: String? = null,
    ): String {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 10_000
            readTimeout = 20_000
            requestMethod = method
            setRequestProperty("Authorization", "Bearer $token")
            setRequestProperty("Accept", "application/json")
            setRequestProperty("User-Agent", "ImaCheck-Android")
            if (jsonBody != null) {
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
        }
        if (jsonBody != null) {
            conn.outputStream.use { os ->
                os.write(jsonBody.toByteArray(StandardCharsets.UTF_8))
                os.flush()
            }
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream)
        val text = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
        if (code !in 200..299) {
            val apiError = runCatching { JSONObject(text).optString("error") }.getOrNull()
            throw IllegalStateException(
                apiError?.takeIf { it.isNotBlank() } ?: "Server returned HTTP $code",
            )
        }
        return text
    }

    companion object {
        const val FEATURE_DIM = 64

        /**
         * Strips `/api/...` paths from [serverUrl] (e.g. `https://imacheck-app.cloud.run/api/deep-check`)
         * to yield the clean origin (`https://imacheck-app.cloud.run`).
         */
        fun resolveServerOrigin(serverUrl: String): String {
            val trimmed = serverUrl.trim().trimEnd('/')
            return runCatching {
                val u = URL(trimmed)
                val portPart = if (u.port > 0 && u.port != u.defaultPort) ":${u.port}" else ""
                "${u.protocol}://${u.host}$portPart"
            }.getOrElse {
                val apiIdx = trimmed.indexOf("/api/")
                if (apiIdx > 0) trimmed.substring(0, apiIdx) else trimmed
            }
        }

        fun buildGoogleSignInUrl(serverUrl: String): String =
            "${resolveServerOrigin(serverUrl)}/settings?app_connect=android"

        fun buildSubmissionImageUrl(serverUrl: String, submissionId: String): String =
            "${resolveServerOrigin(serverUrl)}/api/admin/submissions/${submissionId.trim()}/image"

        /**
         * Extracts the personal device token from `imacheck://connect?token=...`.
         */
        fun parseConnectDeepLinkToken(uriString: String?): String? {
            if (uriString.isNullOrBlank()) return null
            return runCatching {
                val uri = URI(uriString.trim())
                if (!uri.scheme.equals("imacheck", ignoreCase = true)) return null
                if (!uri.host.equals("connect", ignoreCase = true)) return null
                val rawQuery = uri.rawQuery ?: return null
                for (pair in rawQuery.split('&')) {
                    val eq = pair.indexOf('=')
                    if (eq <= 0) continue
                    val key = URLDecoder.decode(pair.substring(0, eq), StandardCharsets.UTF_8.name())
                    if (key == "token") {
                        val value = URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8.name()).trim()
                        return value.takeIf { it.length >= 8 }
                    }
                }
                null
            }.getOrNull()
        }

        fun shouldShowAdminTab(role: String?): Boolean =
            role?.trim()?.equals("admin", ignoreCase = true) == true

        fun canContribute(deviceToken: String?, role: String?): Boolean {
            if (deviceToken.isNullOrBlank()) return false
            val normalized = role?.trim()?.lowercase() ?: return false
            return normalized in setOf("contributor", "core_trusted", "admin")
        }

        fun formatRoleLabel(role: String?): String = when (role?.trim()?.lowercase()) {
            "admin" -> "Admin"
            "core_trusted" -> "Auto-Approve"
            "contributor" -> "Needs Review"
            else -> "Standard"
        }

        fun mapMediaTypeToApi(mediaType: MediaType): String = when (mediaType) {
            MediaType.PHOTO -> "photo"
            MediaType.SCREENSHOT_UI, MediaType.HOMESCREEN_UI -> "screenshot_ui"
            MediaType.MEME -> "meme_text"
            MediaType.GAME_3D -> "art_3d_game"
        }

        fun normalizeEmbedding64(
            embedding: List<Float>,
            fallbackSeed: ByteArray? = null,
        ): List<Float> {
            if (embedding.size == FEATURE_DIM && embedding.all { it.isFinite() }) {
                return embedding
            }
            val vec = FloatArray(FEATURE_DIM)
            if (embedding.isNotEmpty()) {
                for (i in 0 until FEATURE_DIM) {
                    val v = embedding[i % embedding.size]
                    vec[i] = if (v.isFinite()) v else 0f
                }
            } else {
                val digest = MessageDigest.getInstance("SHA-256")
                    .digest(fallbackSeed ?: byteArrayOf(1, 2, 3, 4))
                for (i in 0 until FEATURE_DIM) {
                    val b = digest[i % digest.size].toInt() and 0xFF
                    vec[i] = ((b / 127.5f) - 1f)
                }
            }
            var normSq = 0.0
            for (v in vec) normSq += v * v
            val norm = sqrt(normSq).toFloat()
            if (norm > 1e-6f) {
                for (i in vec.indices) vec[i] /= norm
            }
            return vec.toList()
        }

        /**
         * Pure-Kotlin JSON serializer for `POST /api/contributions` (works identically on Android
         * runtime and headless JVM unit tests).
         */
        fun buildContributionPayloadJson(
            imageBase64: String,
            label: String,
            mediaType: MediaType,
            sourceMode: String = "upload",
            sourceApp: String = "android_app",
            localScore: Float? = null,
            embedding: List<Float>,
            thumbnailDataUrl: String? = null,
        ): String {
            val normalizedLabel = if (label.equals("real", ignoreCase = true)) "real" else "ai"
            val normalizedSourceMode = when (sourceMode.lowercase()) {
                "camera", "overlay", "extension", "upload" -> sourceMode.lowercase()
                else -> "upload"
            }
            val apiMediaType = mapMediaTypeToApi(mediaType)
            val safeEmbedding = normalizeEmbedding64(embedding)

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
                append("\"gdprConsent\":true,")
                append("\"label\":\"").append(normalizedLabel).append("\",")
                append("\"mediaType\":\"").append(apiMediaType).append("\",")
                append("\"sourceMode\":\"").append(normalizedSourceMode).append("\",")
                append("\"platformTag\":\"").append(esc(sourceApp)).append("\",")
                append("\"sourceApp\":\"").append(esc(sourceApp)).append("\",")
                if (localScore != null && localScore.isFinite()) {
                    append("\"localScore\":").append("%.4f".format(localScore.coerceIn(0f, 1f))).append(",")
                }
                append("\"imageBase64\":\"").append(esc(imageBase64)).append("\",")
                if (!thumbnailDataUrl.isNullOrBlank()) {
                    append("\"thumbnailDataUrl\":\"").append(esc(thumbnailDataUrl)).append("\",")
                }
                append("\"embedding\":[")
                safeEmbedding.forEachIndexed { idx, v ->
                    if (idx > 0) append(',')
                    append("%.6f".format(v))
                }
                append("]}")
            }
        }

        fun formatBackboneName(backbone: String): String = when (backbone.trim().lowercase()) {
            "swinv2-base", "swinv2_base" -> "SwinV2-Base"
            "swinv2-large", "swinv2_large" -> "SwinV2-Large"
            "convnext-tiny", "convnext_tiny" -> "ConvNeXt-Tiny"
            "mobilenetv3-large", "mobilenetv3_large" -> "MobileNetV3-Large"
            else -> backbone.trim().ifBlank { "Teacher" }
        }

        fun formatConsolidationAction(plan: ConsolidationNextPlan): String {
            return when (plan.action.trim().lowercase()) {
                "lora_merge", "lora" -> "LoRA r=${plan.loraRank} merge"
                "expand_head", "head_expand", "grow_head" ->
                    if (plan.extraResidualBlocks > 0) {
                        "Expand head (${plan.headHiddenDim}-d + residual)"
                    } else {
                        "Expand head (${plan.headHiddenDim}-d)"
                    }
                "upgrade_backbone", "backbone_upgrade", "scale_backbone" -> {
                    val paramsLabel = if (plan.teacherParamsM >= 100.0) {
                        "${plan.teacherParamsM.toInt()}M"
                    } else {
                        "%.1fM".format(plan.teacherParamsM)
                    }
                    "Upgrade → ${formatBackboneName(plan.teacherBackbone)} ($paramsLabel)"
                }
                else -> plan.action.replace('_', ' ').replaceFirstChar { it.uppercase() }
            }
        }

        fun parseConsolidationStatusJson(body: String): ConsolidationStatus {
            val root = (MiniJson.parse(body) as? Map<*, *>)
                ?: throw IllegalArgumentException("Invalid consolidation status JSON.")
            val statusRoot = (root["status"] as? Map<*, *>) ?: root
            return parseConsolidationStatusMap(statusRoot)
        }

        private fun parseConsolidationStatusMap(m: Map<*, *>): ConsolidationStatus {
            fun asInt(v: Any?, def: Int): Int = (v as? Number)?.toInt() ?: def
            fun asDouble(v: Any?, def: Double): Double = (v as? Number)?.toDouble() ?: def
            fun asStr(v: Any?, def: String = ""): String = (v as? String)?.trim()?.ifBlank { def } ?: def
            fun asOptStr(v: Any?): String? = (v as? String)?.trim()?.takeIf { it.isNotEmpty() }

            val curArchMap = m["currentArchitecture"] as? Map<*, *>
            val currentArch = ConsolidationArchitecture(
                teacherBackbone = asStr(curArchMap?.get("teacherBackbone"), "swinv2-base"),
                teacherParamsM = asDouble(curArchMap?.get("teacherParamsM"), 87.2),
                headHiddenDim = asInt(curArchMap?.get("headHiddenDim"), 512),
                extraResidualBlocks = asInt(curArchMap?.get("extraResidualBlocks"), 0),
                loraRank = asInt(curArchMap?.get("loraRank"), 8),
            )

            val planMap = m["nextPlan"] as? Map<*, *>
            val nextPlan = ConsolidationNextPlan(
                action = asStr(planMap?.get("action"), "lora_merge"),
                teacherBackbone = asStr(planMap?.get("teacherBackbone"), currentArch.teacherBackbone),
                teacherParamsM = asDouble(planMap?.get("teacherParamsM"), currentArch.teacherParamsM),
                headHiddenDim = asInt(planMap?.get("headHiddenDim"), currentArch.headHiddenDim),
                extraResidualBlocks = asInt(planMap?.get("extraResidualBlocks"), currentArch.extraResidualBlocks),
                loraRank = asInt(planMap?.get("loraRank"), currentArch.loraRank),
                reason = asStr(planMap?.get("reason"), ""),
            )

            val jobMap = m["activeJob"] as? Map<*, *>
            val activeJob = if (jobMap != null) {
                ConsolidationJobInfo(
                    state = asStr(jobMap["state"], "running").lowercase(),
                    executionName = asOptStr(jobMap["executionName"]),
                    startedAt = asOptStr(jobMap["startedAt"]),
                    mode = asOptStr(jobMap["mode"]),
                )
            } else {
                null
            }

            return ConsolidationStatus(
                newApprovedSinceLastRun = asInt(m["newApprovedSinceLastRun"], 0).coerceAtLeast(0),
                threshold = asInt(m["threshold"], 250).coerceAtLeast(1),
                autoTriggerEnabled = m["autoTriggerEnabled"] as? Boolean ?: false,
                cooldownHours = asInt(m["cooldownHours"], 24).coerceAtLeast(1),
                lastRunAt = asOptStr(m["lastRunAt"]),
                lastPromotedVersion = asOptStr(m["lastPromotedVersion"]),
                activeJob = activeJob,
                currentArchitecture = currentArch,
                nextPlan = nextPlan,
            )
        }
    }
}
