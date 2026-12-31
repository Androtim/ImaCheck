package io.imacheck.android.overlay

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * 100% Google Play Store compliant no-op implementation of [SilentScreenCaptureBridge].
 * Contains ZERO references to AccessibilityService or BIND_ACCESSIBILITY_SERVICE.
 */
object SilentScreenCaptureProvider {
    val bridge: SilentScreenCaptureBridge = PlayStoreNoOpSilentScreenCaptureBridge
}

private object PlayStoreNoOpSilentScreenCaptureBridge : SilentScreenCaptureBridge {

    private val alwaysFalse = MutableStateFlow(false).asStateFlow()

    override val isSupported: Boolean = false
    override val isServiceConnected: StateFlow<Boolean> = alwaysFalse
    override val isOverlayActive: StateFlow<Boolean> = alwaysFalse
    override val isAutoScan: StateFlow<Boolean> = alwaysFalse

    override fun isAccessibilityEnabled(context: Context): Boolean = false

    override fun openAccessibilitySettings(context: Context) = Unit

    override fun openAppInfoSettings(context: Context) {
        val intent = Intent(
            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
            Uri.parse("package:${context.packageName}"),
        ).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }

    override fun setContinuousOverlayActive(active: Boolean, autoScan: Boolean): Boolean = false

    override fun setAutoScanMode(autoScan: Boolean) = Unit

    override fun triggerInstantScan(showTemporarySeconds: Int?): Boolean = false

    override fun showTemporaryVerdict(verdict: VerdictResult, durationMs: Long): Boolean = false
}
