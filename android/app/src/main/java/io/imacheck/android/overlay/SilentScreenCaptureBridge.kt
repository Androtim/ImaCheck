package io.imacheck.android.overlay

import android.content.Context
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.flow.StateFlow

/**
 * Clean flavor boundary between:
 * - `direct` flavor: silent AccessibilityService.takeScreenshot() + TYPE_ACCESSIBILITY_OVERLAY
 *   (zero "Share your screen?" dialog, zero cast status pill, canRetrieveWindowContent=false).
 * - `playStore` flavor: 100% no-op stub with ZERO AccessibilityService references in merged APK.
 */
interface SilentScreenCaptureBridge {
    val isSupported: Boolean
    val isServiceConnected: StateFlow<Boolean>
    val isOverlayActive: StateFlow<Boolean>
    val isAutoScan: StateFlow<Boolean>

    fun isAccessibilityEnabled(context: Context): Boolean
    fun openAccessibilitySettings(context: Context)
    fun openAppInfoSettings(context: Context)

    /**
     * Activates or deactivates the silent floating overlay (zero MediaProjection).
     * Returns true if handled by the connected AccessibilityService.
     */
    fun setContinuousOverlayActive(active: Boolean, autoScan: Boolean): Boolean

    fun setAutoScanMode(autoScan: Boolean)

    /**
     * Grabs 1 silent frame via AccessibilityService.takeScreenshot() and displays the verdict pill.
     * If [showTemporarySeconds] is non-null, hides the pill automatically after that duration.
     */
    fun triggerInstantScan(showTemporarySeconds: Int? = null): Boolean

    /**
     * Displays an already-computed verdict (e.g. from ScreenshotWatcherManager) as a sleek
     * corner pill via TYPE_ACCESSIBILITY_OVERLAY for [durationMs].
     */
    fun showTemporaryVerdict(verdict: VerdictResult, durationMs: Long = 7_000L): Boolean
}

/**
 * Pure-Kotlin gating, throttle, launcher filter, and perceptual frame hash logic shared
 * by silent capture and unit tests.
 */
object SilentCaptureGate {
    const val MIN_CAPTURE_INTERVAL_MS = 1_600L

    private val LAUNCHER_MARKERS = listOf(
        "launcher",
        "systemui",
        "trebuchet",
        "sec.android.app.launcher",
        "miui.home",
        "oneplus.launcher",
        "pixel.launcher",
        "nova",
        "lawnchair",
    )

    fun isLauncherOrSystemPackage(packageName: String?): Boolean {
        if (packageName.isNullOrBlank()) return true
        val lower = packageName.lowercase()
        return LAUNCHER_MARKERS.any { lower.contains(it) }
    }

    fun shouldCaptureEvent(
        packageName: String?,
        allowedPackages: Set<String>,
        ownPackage: String,
        skipHomescreen: Boolean,
        lastCaptureAtMs: Long,
        nowMs: Long,
        minIntervalMs: Long = MIN_CAPTURE_INTERVAL_MS,
    ): Boolean {
        if (packageName.isNullOrBlank() || packageName == ownPackage) return false
        if (skipHomescreen && isLauncherOrSystemPackage(packageName)) return false
        if (allowedPackages.isNotEmpty() && packageName !in allowedPackages) return false
        if (lastCaptureAtMs > 0L && (nowMs - lastCaptureAtMs) < minIntervalMs) return false
        return true
    }

    /**
     * Fast 64-bit difference hash (dHash) over an 8x8 grayscale grid sampled from [pixels]
     * of dimensions [width] x [height], used to skip duplicate static frames without wasting NPU/CPU.
     */
    fun computePerceptualFrameHash(pixels: IntArray, width: Int, height: Int): Long {
        if (pixels.isEmpty() || width <= 0 || height <= 0) return 0L
        val cols = 9
        val rows = 8
        val grid = IntArray(cols * rows)
        for (r in 0 until rows) {
            val y = ((r + 0.5f) * height / rows).toInt().coerceIn(0, height - 1)
            val rowOffset = y * width
            for (c in 0 until cols) {
                val x = ((c + 0.5f) * width / cols).toInt().coerceIn(0, width - 1)
                val idx = rowOffset + x
                val px = if (idx < pixels.size) pixels[idx] else 0
                val red = (px shr 16) and 0xFF
                val green = (px shr 8) and 0xFF
                val blue = px and 0xFF
                grid[r * cols + c] = (red * 299 + green * 587 + blue * 114) / 1000
            }
        }
        var hash = 0L
        var bit = 0
        for (r in 0 until rows) {
            val base = r * cols
            for (c in 0 until 8) {
                if (grid[base + c] >= grid[base + c + 1]) {
                    hash = hash or (1L shl bit)
                }
                bit++
            }
        }
        return hash
    }
}
