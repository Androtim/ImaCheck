package io.imacheck.android.overlay

import android.app.Activity
import android.app.Notification
import android.app.PendingIntent
import android.app.Service
import android.app.usage.UsageEvents
import android.app.usage.UsageStatsManager
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.IBinder
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.app.NotificationCompat
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.MainActivity
import io.imacheck.android.R
import io.imacheck.android.model.CalibratedState
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.abs

/**
 * Play Store compliant screen-verification overlay service:
 * - Uses FOREGROUND_SERVICE_MEDIA_PROJECTION + SYSTEM_ALERT_WINDOW + PACKAGE_USAGE_STATS (allowlist)
 * - Explicitly uses ZERO AccessibilityService APIs
 * - Supports BOTH Toggle-On Continuous Auto-Scan (with Stage-1 homescreen gatekeeper)
 *   AND One-Tap Instant Scan when paused.
 */
class FloatingOverlayService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var autoScanJob: Job? = null

    private lateinit var windowManager: WindowManager
    private var overlayRoot: LinearLayout? = null
    private var pillTextView: TextView? = null
    private var actionButton: Button? = null
    private var breakdownContainer: LinearLayout? = null
    private var breakdownDetailView: TextView? = null
    private var isBreakdownExpanded = false

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureWidth = 720
    private var captureHeight = 1280

    private var isContinuousAutoScan = true
    private var lastVerdict: VerdictResult? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        _isRunning.value = true
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_INSTANT_SCAN -> {
                serviceScope.launch { performSingleScreenScan(manualTrigger = true) }
                return START_STICKY
            }
            ACTION_TOGGLE_AUTO -> {
                isContinuousAutoScan = !isContinuousAutoScan
                updateOverlayUi()
                if (isContinuousAutoScan) startAutoScanLoop() else autoScanJob?.cancel()
                return START_STICKY
            }
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val projectionData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_PROJECTION_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_PROJECTION_DATA)
        }

        if (resultCode != Activity.RESULT_OK || projectionData == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        setupMediaProjection(resultCode, projectionData)
        mountFloatingPill()
        if (isContinuousAutoScan) {
            startAutoScanLoop()
        }
        return START_STICKY
    }

    private fun buildNotification(): Notification {
        val openAppIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, FloatingOverlayService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, ImaCheckApp.OVERLAY_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle("ImaCheck Overlay Active")
            .setContentText(
                if (isContinuousAutoScan) "Continuous Auto-Scan active on allowlisted apps"
                else "Paused — tap floating pill for One-Tap Instant Scan",
            )
            .setContentIntent(openAppIntent)
            .addAction(0, "Stop", stopIntent)
            .setOngoing(true)
            .build()
    }

    private fun setupMediaProjection(resultCode: Int, data: Intent) {
        val mpm = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = mpm.getMediaProjection(resultCode, data) ?: run {
            stopSelf()
            return
        }
        mediaProjection = projection
        projection.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                stopSelf()
            }
        }, null)

        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        windowManager.defaultDisplay.getRealMetrics(metrics)
        // Downscale 2x for fast, battery-friendly ONNX inference
        captureWidth = (metrics.widthPixels / 2).coerceAtLeast(360)
        captureHeight = (metrics.heightPixels / 2).coerceAtLeast(640)

        val reader = ImageReader.newInstance(
            captureWidth,
            captureHeight,
            PixelFormat.RGBA_8888,
            2,
        )
        imageReader = reader
        virtualDisplay = projection.createVirtualDisplay(
            "ImaCheckCapture",
            captureWidth,
            captureHeight,
            metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            null,
        )
    }

    private fun mountFloatingPill() {
        if (overlayRoot != null) return

        val layoutType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            layoutType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = 24
            y = 220
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        val pillRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(24, 14, 24, 14)
            background = GradientDrawable().apply {
                cornerRadius = 999f
                setColor(Color.parseColor("#EB181816"))
                setStroke(2, Color.parseColor("#55DDD9CE"))
            }
        }

        val pillLabel = TextView(this).apply {
            text = "ImaCheck · Ready"
            setTextColor(Color.parseColor("#F2F0EA"))
            textSize = 12.5f
            setOnClickListener {
                isBreakdownExpanded = !isBreakdownExpanded
                updateOverlayUi()
            }
        }

        val scanOrToggleBtn = Button(this).apply {
            text = if (isContinuousAutoScan) "Auto" else "Scan"
            textSize = 11f
            setPadding(16, 4, 16, 4)
            setOnClickListener {
                if (!isContinuousAutoScan) {
                    serviceScope.launch { performSingleScreenScan(manualTrigger = true) }
                } else {
                    isContinuousAutoScan = false
                    autoScanJob?.cancel()
                    updateOverlayUi()
                }
            }
        }

        pillRow.addView(pillLabel)
        pillRow.addView(scanOrToggleBtn)

        val breakdown = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(24, 18, 24, 18)
            background = GradientDrawable().apply {
                cornerRadius = 20f
                setColor(Color.parseColor("#F2181816"))
                setStroke(2, Color.parseColor("#2E2D29"))
            }
        }

        val detailTv = TextView(this).apply {
            text = "Tap Scan or enable Continuous Auto-Scan on allowlisted apps."
            setTextColor(Color.parseColor("#F2F0EA"))
            textSize = 12f
        }

        val controlsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 12, 0, 0)
        }

        val toggleModeBtn = Button(this).apply {
            text = "Toggle Auto/Manual"
            textSize = 11f
            setOnClickListener {
                isContinuousAutoScan = !isContinuousAutoScan
                if (isContinuousAutoScan) startAutoScanLoop() else autoScanJob?.cancel()
                updateOverlayUi()
            }
        }
        val closeBtn = Button(this).apply {
            text = "Close"
            textSize = 11f
            setOnClickListener { stopSelf() }
        }
        controlsRow.addView(toggleModeBtn)
        controlsRow.addView(closeBtn)

        breakdown.addView(detailTv)
        breakdown.addView(controlsRow)

        root.addView(pillRow)
        root.addView(breakdown)

        // Draggable pill touch handling
        var initialX = 0
        var initialY = 0
        var touchStartX = 0f
        var touchStartY = 0f
        pillRow.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = params.x
                    initialY = params.y
                    touchStartX = event.rawX
                    touchStartY = event.rawY
                    false
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (touchStartX - event.rawX).toInt()
                    val dy = (event.rawY - touchStartY).toInt()
                    if (abs(dx) > 6 || abs(dy) > 6) {
                        params.x = initialX + dx
                        params.y = initialY + dy
                        windowManager.updateViewLayout(root, params)
                        true
                    } else {
                        false
                    }
                }
                else -> false
            }
        }

        overlayRoot = root
        pillTextView = pillLabel
        actionButton = scanOrToggleBtn
        breakdownContainer = breakdown
        breakdownDetailView = detailTv

        windowManager.addView(root, params)
        updateOverlayUi()
    }

    private fun startAutoScanLoop() {
        autoScanJob?.cancel()
        autoScanJob = serviceScope.launch {
            while (isActive && isContinuousAutoScan) {
                performSingleScreenScan(manualTrigger = false)
                delay(2_200L)
            }
        }
    }

    private suspend fun performSingleScreenScan(manualTrigger: Boolean) {
        val app = applicationContext as ImaCheckApp
        val prefs = app.prefsRepo.state.value

        if (!manualTrigger) {
            val fgPkg = queryForegroundPackageName()
            if (fgPkg != null && fgPkg !in prefs.allowedPackages && fgPkg != packageName) {
                pillTextView?.text = "Paused (Non-allowlisted app)"
                return
            }
        }

        val bitmap = captureCurrentFrameBitmap() ?: return
        try {
            val verdict = app.detectorEngine.analyzeBitmap(
                bitmap = bitmap,
                provenance = ProvenanceReport(format = "screen_capture"),
                prefs = prefs,
            )
            if (verdict.mlScore.skippedAsHomescreenUi && !manualTrigger) {
                pillTextView?.text = "Skipped (Homescreen UI)"
            } else {
                lastVerdict = verdict
                updateOverlayUi()
            }
        } finally {
            bitmap.recycle()
        }
    }

    private fun captureCurrentFrameBitmap(): Bitmap? {
        val image = imageReader?.acquireLatestImage() ?: return null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * captureWidth
            val full = Bitmap.createBitmap(
                captureWidth + rowPadding / pixelStride,
                captureHeight,
                Bitmap.Config.ARGB_8888,
            )
            full.copyPixelsFromBuffer(buffer)
            val cropped = Bitmap.createBitmap(full, 0, 0, captureWidth, captureHeight)
            if (cropped !== full) full.recycle()
            cropped
        } finally {
            image.close()
        }
    }

    private fun queryForegroundPackageName(): String? {
        val usm = getSystemService(Context.USAGE_STATS_SERVICE) as? UsageStatsManager ?: return null
        val end = System.currentTimeMillis()
        val events = usm.queryEvents(end - 15_000L, end)
        val event = UsageEvents.Event()
        var lastPkg: String? = null
        while (events.hasNextEvent()) {
            events.getNextEvent(event)
            if (event.eventType == UsageEvents.Event.ACTIVITY_RESUMED) {
                lastPkg = event.packageName
            }
        }
        return lastPkg
    }

    private fun updateOverlayUi() {
        val v = lastVerdict
        val pill = pillTextView ?: return
        val parentRow = pill.parent as? LinearLayout
        val bg = parentRow?.background as? GradientDrawable

        if (v == null) {
            pill.text = if (isContinuousAutoScan) "ImaCheck · Watching" else "ImaCheck · Paused"
            bg?.setColor(Color.parseColor("#EB181816"))
        } else {
            pill.text = v.pillLabel
            val colorHex = when (v.state) {
                CalibratedState.VERIFIED_AI -> "#EE992616"
                CalibratedState.LIKELY_AI -> "#EEB83320"
                CalibratedState.UNCERTAIN -> "#EEA16207"
                CalibratedState.LIKELY_REAL -> "#EE1B6B46"
            }
            bg?.setColor(Color.parseColor(colorHex))
            breakdownDetailView?.text =
                "${v.pillLabel} (${v.mlScore.mediaType.label})\n${v.explanation}\nProvenance: ${v.provenance.summary}"
        }

        actionButton?.text = if (isContinuousAutoScan) "Pause" else "Scan"
        breakdownContainer?.visibility = if (isBreakdownExpanded) View.VISIBLE else View.GONE
    }

    override fun onDestroy() {
        autoScanJob?.cancel()
        serviceScope.cancel()
        overlayRoot?.let { runCatching { windowManager.removeView(it) } }
        overlayRoot = null
        runCatching { virtualDisplay?.release() }
        runCatching { imageReader?.close() }
        runCatching { mediaProjection?.stop() }
        _isRunning.value = false
        super.onDestroy()
    }

    companion object {
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_PROJECTION_DATA = "extra_projection_data"
        const val ACTION_STOP = "io.imacheck.android.ACTION_STOP_OVERLAY"
        const val ACTION_INSTANT_SCAN = "io.imacheck.android.ACTION_INSTANT_SCAN"
        const val ACTION_TOGGLE_AUTO = "io.imacheck.android.ACTION_TOGGLE_AUTO"
        private const val NOTIFICATION_ID = 4107

        private val _isRunning = MutableStateFlow(false)
        val isRunning: StateFlow<Boolean> = _isRunning
    }
}
