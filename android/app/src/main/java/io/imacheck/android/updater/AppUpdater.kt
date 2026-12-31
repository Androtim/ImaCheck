package io.imacheck.android.updater

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.FileProvider
import io.imacheck.android.BuildConfig
import io.imacheck.android.model.UpdateChannel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * Semantic Version parser & comparator supporting `1.0.0`, `v1.0.0-beta.3`, `2.0.0-beta.1`,
 * `2.0.0`, and debug suffixes (`-debug`), where stable > rc > beta > alpha for the same core version.
 */
data class SemVer(
    val major: Int,
    val minor: Int,
    val patch: Int,
    val preLabel: String? = null,
    val preNumber: Int? = null,
) : Comparable<SemVer> {

    val isPreRelease: Boolean
        get() = preLabel != null

    override fun compareTo(other: SemVer): Int {
        if (major != other.major) return major.compareTo(other.major)
        if (minor != other.minor) return minor.compareTo(other.minor)
        if (patch != other.patch) return patch.compareTo(other.patch)

        // Stable release > any pre-release of the same major.minor.patch
        if (preLabel == null && other.preLabel == null) return 0
        if (preLabel == null) return 1
        if (other.preLabel == null) return -1

        val rankA = preLabelRank(preLabel)
        val rankB = preLabelRank(other.preLabel)
        if (rankA != rankB) return rankA.compareTo(rankB)
        if (preLabel != other.preLabel) return preLabel.compareTo(other.preLabel)

        val numA = preNumber ?: 0
        val numB = other.preNumber ?: 0
        return numA.compareTo(numB)
    }

    override fun toString(): String = buildString {
        append("$major.$minor.$patch")
        if (preLabel != null) {
            append("-$preLabel")
            if (preNumber != null) append(".$preNumber")
        }
    }

    companion object {
        private val SEMVER_REGEX = Regex(
            "^v?(\\d+)\\.(\\d+)\\.(\\d+)(?:-([a-zA-Z]+)(?:[.-]?(\\d+))?)?$",
        )

        private fun preLabelRank(label: String): Int = when (label.lowercase()) {
            "alpha" -> 1
            "beta" -> 2
            "rc" -> 3
            else -> 0
        }

        fun parse(raw: String): SemVer? {
            var cleaned = raw.trim()
            if (cleaned.endsWith("-debug", ignoreCase = true)) {
                cleaned = cleaned.dropLast(6)
            }
            val match = SEMVER_REGEX.matchEntire(cleaned) ?: return null
            val major = match.groupValues[1].toIntOrNull() ?: return null
            val minor = match.groupValues[2].toIntOrNull() ?: return null
            val patch = match.groupValues[3].toIntOrNull() ?: return null
            val label = match.groupValues[4].takeIf { it.isNotBlank() }?.lowercase()
            val number = match.groupValues[5].takeIf { it.isNotBlank() }?.toIntOrNull()
            return SemVer(
                major = major,
                minor = minor,
                patch = patch,
                preLabel = label,
                preNumber = number,
            )
        }
    }
}

data class GitHubReleaseCandidate(
    val tagName: String,
    val name: String,
    val body: String,
    val prerelease: Boolean,
    val draft: Boolean,
    val apkName: String?,
    val apkDownloadUrl: String?,
    val apkSizeBytes: Long,
) {
    val sizeMbLabel: String
        get() = if (apkSizeBytes > 0L) {
            "%.1f MB".format(apkSizeBytes.toDouble() / (1024.0 * 1024.0))
        } else {
            "APK"
        }
}

sealed class UpdateCheckOutcome {
    data class Available(
        val release: GitHubReleaseCandidate,
        val version: SemVer,
    ) : UpdateCheckOutcome()

    data class UpToDate(val currentVersion: String) : UpdateCheckOutcome()
    data object NoStableReleaseYet : UpdateCheckOutcome()
    data class Error(val message: String) : UpdateCheckOutcome()
}

/**
 * In-app GitHub Releases self-updater with Stable / Beta channel filtering,
 * streaming APK download into FileProvider cache, and native Android package installer trigger.
 */
object AppUpdater {

    const val GITHUB_RELEASES_API =
        "https://api.github.com/repos/Androtim/ImaCheck/releases?per_page=15"

    fun selectBestRelease(
        candidates: List<GitHubReleaseCandidate>,
        channel: UpdateChannel,
        currentVersionName: String,
    ): UpdateCheckOutcome {
        val publishedWithApk = candidates.filter {
            !it.draft && !it.apkDownloadUrl.isNullOrBlank()
        }

        val channelFiltered = when (channel) {
            UpdateChannel.STABLE -> publishedWithApk.filter { !it.prerelease }
            UpdateChannel.BETA -> publishedWithApk
        }

        if (channelFiltered.isEmpty()) {
            return if (channel == UpdateChannel.STABLE) {
                UpdateCheckOutcome.NoStableReleaseYet
            } else {
                UpdateCheckOutcome.UpToDate(currentVersionName)
            }
        }

        val ranked = channelFiltered.mapNotNull { candidate ->
            SemVer.parse(candidate.tagName)?.let { ver -> candidate to ver }
        }
        if (ranked.isEmpty()) {
            return UpdateCheckOutcome.UpToDate(currentVersionName)
        }

        val (bestRelease, bestVersion) = ranked.maxBy { it.second }
        val currentVersion = SemVer.parse(currentVersionName)

        return if (currentVersion == null || bestVersion > currentVersion) {
            UpdateCheckOutcome.Available(release = bestRelease, version = bestVersion)
        } else {
            UpdateCheckOutcome.UpToDate(currentVersionName)
        }
    }

    suspend fun checkForUpdate(
        channel: UpdateChannel,
        currentVersionName: String = BuildConfig.VERSION_NAME,
    ): UpdateCheckOutcome = withContext(Dispatchers.IO) {
        runCatching {
            val conn = (URL(GITHUB_RELEASES_API).openConnection() as HttpURLConnection).apply {
                connectTimeout = 10_000
                readTimeout = 12_000
                requestMethod = "GET"
                setRequestProperty("Accept", "application/vnd.github+json")
                setRequestProperty("User-Agent", "ImaCheck-Android")
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                return@runCatching UpdateCheckOutcome.Error("GitHub returned HTTP $code.")
            }
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            val arr = JSONArray(body)
            val candidates = mutableListOf<GitHubReleaseCandidate>()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val assets = obj.optJSONArray("assets")
                var apkName: String? = null
                var apkUrl: String? = null
                var apkSize = 0L
                if (assets != null) {
                    for (j in 0 until assets.length()) {
                        val asset = assets.optJSONObject(j) ?: continue
                        val name = asset.optString("name", "")
                        if (name.endsWith(".apk", ignoreCase = true)) {
                            apkName = name
                            apkUrl = asset.optString("browser_download_url", "").takeIf { it.isNotBlank() }
                            apkSize = asset.optLong("size", 0L)
                            break
                        }
                    }
                }
                candidates += GitHubReleaseCandidate(
                    tagName = obj.optString("tag_name", ""),
                    name = obj.optString("name", obj.optString("tag_name", "")),
                    body = obj.optString("body", ""),
                    prerelease = obj.optBoolean("prerelease", false),
                    draft = obj.optBoolean("draft", false),
                    apkName = apkName,
                    apkDownloadUrl = apkUrl,
                    apkSizeBytes = apkSize,
                )
            }
            selectBestRelease(candidates, channel, currentVersionName)
        }.getOrElse { err ->
            UpdateCheckOutcome.Error(err.message ?: "Unable to check GitHub releases offline.")
        }
    }

    suspend fun downloadApk(
        context: Context,
        release: GitHubReleaseCandidate,
        onProgress: (Float) -> Unit,
    ): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            val downloadUrl = release.apkDownloadUrl
                ?: throw IllegalArgumentException("Release has no APK download URL.")
            require(downloadUrl.startsWith("https://")) { "APK URL must use HTTPS." }

            val updatesDir = File(context.cacheDir, "updates").apply { mkdirs() }
            val safeName = (release.apkName ?: "imacheck-${release.tagName}.apk")
                .replace(Regex("[^a-zA-Z0-9._-]"), "_")
            val tmpFile = File(updatesDir, "$safeName.part")
            val destFile = File(updatesDir, safeName)

            val conn = (URL(downloadUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 60_000
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "ImaCheck-Android")
            }
            val totalBytes = conn.contentLengthLong.takeIf { it > 0L } ?: release.apkSizeBytes
            var downloaded = 0L

            conn.inputStream.use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buffer = ByteArray(16 * 1024)
                    while (true) {
                        val read = input.read(buffer)
                        if (read < 0) break
                        output.write(buffer, 0, read)
                        downloaded += read
                        if (totalBytes > 0L) {
                            onProgress((downloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f))
                        }
                    }
                    output.flush()
                }
            }

            if (destFile.exists()) destFile.delete()
            check(tmpFile.renameTo(destFile)) { "Failed to stage downloaded APK." }
            onProgress(1f)
            destFile
        }
    }

    /**
     * Checks `canRequestPackageInstalls()` on API 26+ before launching Android's package installer.
     * Returns `true` when the installer sheet was launched, or `false` if Unknown App Sources
     * settings were opened so the user can grant 1-tap permission.
     */
    fun launchApkInstaller(context: Context, apkFile: File): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
            !context.packageManager.canRequestPackageInstalls()
        ) {
            val settingsIntent = Intent(
                Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                Uri.parse("package:${context.packageName}"),
            ).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(settingsIntent)
            return false
        }

        val apkUri = FileProvider.getUriForFile(
            context,
            "${BuildConfig.APPLICATION_ID}.fileprovider",
            apkFile,
        )
        val installIntent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(apkUri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(installIntent)
        return true
    }
}
