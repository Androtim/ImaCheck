package io.imacheck.android.overlay

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.flow.StateFlow

object SilentScreenCaptureProvider {
    val bridge: SilentScreenCaptureBridge = DirectSilentScreenCaptureBridge
}

private object DirectSilentScreenCaptureBridge : SilentScreenCaptureBridge {

    override val isSupported: Boolean = true
    override val isServiceConnected: StateFlow<Boolean> = ImaCheckAccessibilityService.isConnected
    override val isOverlayActive: StateFlow<Boolean> = ImaCheckAccessibilityService.isOverlayActive
    override val isAutoScan: StateFlow<Boolean> = ImaCheckAccessibilityService.isAutoScan

    override fun isAccessibilityEnabled(context: Context): Boolean {
        if (ImaCheckAccessibilityService.isConnected.value) return true
        val expected = ComponentName(context, ImaCheckAccessibilityService::class.java).flattenToString()
        val enabled = Settings.Secure.getString(
            context.contentResolver,
            Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ).orEmpty()
        return enabled.split(':').any { it.equals(expected, ignoreCase = true) }
    }

    override fun openAccessibilitySettings(context: Context) {
        val intent = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }

    override fun openAppInfoSettings(context: Context) {
        val intent = Intent(
            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
            Uri.parse("package:${context.packageName}"),
        ).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }

    override fun setContinuousOverlayActive(active: Boolean, autoScan: Boolean): Boolean {
        val service = ImaCheckAccessibilityService.instanceRef?.get() ?: return false
        service.setContinuousOverlay(active = active, autoScan = autoScan)
        return true
    }

    override fun setAutoScanMode(autoScan: Boolean) {
        ImaCheckAccessibilityService.instanceRef?.get()?.updateAutoScan(autoScan)
    }

    override fun triggerInstantScan(showTemporarySeconds: Int?): Boolean {
        val service = ImaCheckAccessibilityService.instanceRef?.get() ?: return false
        val settleMs = if (showTemporarySeconds != null) 450L else 0L
        return service.triggerInstantScan(
            showTemporarySeconds = showTemporarySeconds,
            settleDelayMs = settleMs,
        )
    }

    override fun showTemporaryVerdict(verdict: VerdictResult, durationMs: Long): Boolean {
        val service = ImaCheckAccessibilityService.instanceRef?.get() ?: return false
        return service.showTemporaryVerdict(verdict = verdict, durationMs = durationMs)
    }
}
