package io.imacheck.android.overlay

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import io.imacheck.android.MainActivity

/**
 * Lightweight 1ms translucent trampoline activity launched from [ImaCheckTileService]:
 * 1. Collapses the Quick Settings shade reliably on Samsung One UI / Android 11–16.
 * 2. If Direct-flavor Silent Capture ([SilentScreenCaptureProvider.bridge]) is connected,
 *    triggers a zero-popup, zero-sharing-pill in-RAM capture after 450ms and finishes immediately!
 * 3. Otherwise falls back cleanly to single-shot MediaProjection via [FloatingOverlayService].
 */
class QuickScanActivity : ComponentActivity() {

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            val svcIntent = Intent(this, FloatingOverlayService::class.java).apply {
                putExtra(FloatingOverlayService.EXTRA_RESULT_CODE, result.resultCode)
                putExtra(FloatingOverlayService.EXTRA_PROJECTION_DATA, result.data)
                putExtra(FloatingOverlayService.EXTRA_SINGLE_SHOT, true)
                putExtra(FloatingOverlayService.EXTRA_AUTO_SCAN, false)
            }
            ContextCompat.startForegroundService(this, svcIntent)
        }
        finish()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Direct flavor fast-path: ZERO "Share your screen?" dialog, ZERO status-bar cast pill
        val bridge = SilentScreenCaptureProvider.bridge
        if (bridge.isSupported && bridge.isServiceConnected.value) {
            val showTempSec = if (bridge.isOverlayActive.value) null else 6
            if (bridge.triggerInstantScan(showTemporarySeconds = showTempSec)) {
                finish()
                return
            }
        }

        // If continuous MediaProjection overlay is already active, trigger an instant scan
        if (FloatingOverlayService.isRunning.value) {
            startService(
                Intent(this, FloatingOverlayService::class.java).apply {
                    action = FloatingOverlayService.ACTION_INSTANT_SCAN
                },
            )
            finish()
            return
        }

        if (!Settings.canDrawOverlays(this)) {
            startActivity(
                Intent(this, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
                },
            )
            finish()
            return
        }

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as? MediaProjectionManager
        if (mpm == null) {
            finish()
            return
        }
        projectionLauncher.launch(mpm.createScreenCaptureIntent())
    }
}
