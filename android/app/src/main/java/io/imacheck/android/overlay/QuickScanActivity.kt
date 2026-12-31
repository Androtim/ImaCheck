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
 * Lightweight transparent single-shot activity launched from [ImaCheckTileService].
 * Requests a one-shot MediaProjection token, triggers [FloatingOverlayService] in
 * single-shot mode (capture 1 frame -> immediately tear down MediaProjection & sharing pill ->
 * display floating corner verdict badge for ~6s), and finishes immediately.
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

        // If continuous overlay is already active, trigger an instant scan without re-prompting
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
