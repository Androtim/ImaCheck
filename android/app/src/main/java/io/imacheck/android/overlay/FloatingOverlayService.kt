package io.imacheck.android.overlay

import android.annotation.SuppressLint
import android.app.Activity
import android.app.Notification
import android.app.PendingIntent
import android.app.Service
import android.app.usage.UsageEvents
import android.app.usage.UsageStatsManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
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
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.MainActivity
import io.imacheck.android.R
import io.imacheck.android.ml.DeepCheckClient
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
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.abs

/**
 * Play Store compliant screen-verification overlay service hardened for Android 14/15/16
 * (Samsung Galaxy S25):
 * - Calls `startForeground(..., FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)` strictly BEFORE
 *   `MediaProjectionManager.getMediaProjection(...)`.
 * - Calls `MediaProjection.registerCallback(callback, mainHandler)` strictly BEFORE
 *   `createVirtualDisplay(...)`.
 * - Supports zero-idle-battery single-shot Quick Settings Tile scans (`EXTRA_SINGLE_SHOT`):
 *   captures 1 frame, immediately tears down MediaProjection + foreground sharing pill (~1s),
 *   and displays the floating corner verdict badge for ~6s before stopping itself.
 * - Auto-stops on `ACTION_SCREEN_OFF` (phone lock) and after >60s idle off allowlisted apps.
 * - Uses ZERO AccessibilityService APIs.
 */
class FloatingOverlayService : Service() {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var autoScanJob: Job? = null
    private var singleShotJob: Job? = null

    private lateinit var windowManager: WindowManager
    private var overlayRoot: LinearLayout? = null
    private var pillContainer: LinearLayout? = null
    private var pillLabelView: TextView? = null
    private var expandedPanel: LinearLayout? = null
    private var detailView: TextView? = null
    private var modeChipView: TextView? = null
    private var isExpanded = false

    private var mediaProjection: MediaProjection? = null
    private var projectionCallback: MediaProjection.Callback? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureWidth = 540
    private var captureHeight = 1170
    private var isCaptureVisible = true

    private var isSingleShotMode = false
    private var isSingleShotCaptureComplete = false
    private var isContinuousAutoScan = true
    private var isScanningFrame = false
    private var offAllowlistSinceMs = 0L
    private var lastVerdict: VerdictResult? = null

    private var screenOffReceiverRegistered = false
    private val screenOffReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == Intent.ACTION_SCREEN_OFF) {
                stopSessionCleanly()
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        runCatching {
            ContextCompat.registerReceiver(
                this,
                screenOffReceiver,
                IntentFilter(Intent.ACTION_SCREEN_OFF),
                ContextCompat.RECEIVER_NOT_EXPORTED,
            )
            screenOffReceiverRegistered = true
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSessionCleanly()
                return START_NOT_STICKY
            }
            ACTION_INSTANT_SCAN -> {
                offAllowlistSinceMs = 0L
                serviceScope.launch { performSingleScreenScan(manualTrigger = true) }
                return START_STICKY
            }
            ACTION_SET_AUTO_MODE -> {
                val enableAuto = intent.getBooleanExtra(EXTRA_AUTO_SCAN, !isContinuousAutoScan)
                setAutoScanMode(enableAuto)
                return START_STICKY
            }
            ACTION_TOGGLE_AUTO -> {
                setAutoScanMode(!isContinuousAutoScan)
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
            stopSessionCleanly()
            return START_NOT_STICKY
        }

        isSingleShotMode = intent?.getBooleanExtra(EXTRA_SINGLE_SHOT, false) == true
        isSingleShotCaptureComplete = false
        offAllowlistSinceMs = 0L

        if (isSingleShotMode) {
            isContinuousAutoScan = false
        } else if (intent?.hasExtra(EXTRA_AUTO_SCAN) == true) {
            isContinuousAutoScan = intent.getBooleanExtra(EXTRA_AUTO_SCAN, true)
            _isAutoScan.value = isContinuousAutoScan
        }

        // CRITICAL (Android 14/15/16): startForeground with FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
        // MUST execute BEFORE MediaProjectionManager.getMediaProjection().
        val notification = buildNotification()
        val foregroundStarted = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        }.getOrDefault(false)

        if (!foregroundStarted) {
            stopSessionCleanly()
            return START_NOT_STICKY
        }

        val projectionReady = setupMediaProjection(resultCode, projectionData)
        if (!projectionReady) {
            stopSessionCleanly()
            return START_NOT_STICKY
        }

        if (isSingleShotMode) {
            runSingleShotQuickScan()
            return START_NOT_STICKY
        }

        _isRunning.value = true
        _isAutoScan.value = isContinuousAutoScan
        mountFloatingPill()
        if (isContinuousAutoScan) {
            startAutoScanLoop()
        }
        return START_STICKY
    }

    private fun runSingleShotQuickScan() {
        singleShotJob?.cancel()
        singleShotJob = serviceScope.launch {
            // Brief settle so Quick Settings shade & transparent prompt clear from screen
            delay(280L)

            var captured: Bitmap? = null
            var attempts = 0
            while (isActive && captured == null && attempts < 14) {
                captured = captureCurrentFrameBitmap()
                if (captured == null) {
                    attempts++
                    delay(100L)
                }
            }

            // Immediately tear down MediaProjection & foreground notification so Android's
            // "sharing screen" status pill vanishes right after the single frame (~1s)
            isSingleShotCaptureComplete = true
            teardownMediaProjection()
            stopForegroundCompat()

            val bitmap = captured
            if (bitmap == null) {
                stopSessionCleanly()
                return@launch
            }

            val app = applicationContext as ImaCheckApp
            val prefs = app.prefsRepo.state.value
            val localVerdict: VerdictResult
            val cloudBytes: ByteArray?
            try {
                localVerdict = app.detectorEngine.analyzeBitmap(
                    bitmap = bitmap,
                    provenance = ProvenanceReport(format = "screen_capture"),
                    prefs = prefs.copy(skipHomescreenGatekeeper = false),
                    multiCrop = true,
                )
                cloudBytes = if (DeepCheckClient.shouldAutoDeepCheck(prefs, localVerdict.provenance, localVerdict)) {
                    DeepCheckClient.encodeBitmapForCloud(bitmap)
                } else {
                    null
                }
            } finally {
                bitmap.recycle()
            }

            lastVerdict = localVerdict
            mountFloatingPill()
            updateOverlayUi()

            if (cloudBytes != null) {
                app.deepCheckClient.runDeepCheckForBitmap(
                    bitmap = null,
                    originalBytesOrNull = cloudBytes,
                    provenance = localVerdict.provenance,
                    localVerdict = localVerdict,
                    prefs = prefs,
                ).onSuccess { cloudVerdict ->
                    lastVerdict = cloudVerdict
                    updateOverlayUi()
                }
            }

            // Show floating corner verdict badge for ~6 seconds, then exit cleanly (0% idle drain)
            delay(SINGLE_SHOT_DISPLAY_MS)
            stopSessionCleanly()
        }
    }

    private fun stopForegroundCompat() {
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                stopForeground(STOP_FOREGROUND_REMOVE)
            } else {
                @Suppress("DEPRECATION")
                stopForeground(true)
            }
        }
    }

    private fun stopSessionCleanly() {
        autoScanJob?.cancel()
        autoScanJob = null
        singleShotJob?.cancel()
        singleShotJob = null
        teardownMediaProjection()
        stopForegroundCompat()
        _isRunning.value = false
        stopSelf()
    }

    private fun setAutoScanMode(enableAuto: Boolean) {
        isContinuousAutoScan = enableAuto
        _isAutoScan.value = enableAuto
        offAllowlistSinceMs = 0L
        if (enableAuto) {
            startAutoScanLoop()
        } else {
            autoScanJob?.cancel()
            autoScanJob = null
        }
        updateOverlayUi()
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
        val bodyText = when {
            isSingleShotMode -> "Capturing single frame on-device…"
            isContinuousAutoScan -> "Auto-scanning allowlisted apps on-device"
            else -> "Tap corner badge for one-tap scan"
        }
        return NotificationCompat.Builder(this, ImaCheckApp.OVERLAY_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_imacheck_tile)
            .setContentTitle(if (isSingleShotMode) "ImaCheck Quick Scan" else "ImaCheck Badge Active")
            .setContentText(bodyText)
            .setContentIntent(openAppIntent)
            .addAction(0, "Stop", stopIntent)
            .setOngoing(true)
            .build()
    }

    private fun resolveDisplaySizeAndDensity(): Triple<Int, Int, Int> {
        val densityDpi = resources.displayMetrics.densityDpi.coerceAtLeast(160)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = windowManager.currentWindowMetrics.bounds
            Triple(
                (bounds.width() / 2).coerceAtLeast(360),
                (bounds.height() / 2).coerceAtLeast(640),
                densityDpi,
            )
        } else {
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.getRealMetrics(metrics)
            Triple(
                (metrics.widthPixels / 2).coerceAtLeast(360),
                (metrics.heightPixels / 2).coerceAtLeast(640),
                metrics.densityDpi.coerceAtLeast(160),
            )
        }
    }

    private fun setupMediaProjection(resultCode: Int, data: Intent): Boolean {
        teardownMediaProjection()

        val mpm = getSystemService(MEDIA_PROJECTION_SERVICE) as? MediaProjectionManager ?: return false
        val projection = runCatching {
            mpm.getMediaProjection(resultCode, data)
        }.getOrNull() ?: return false

        mediaProjection = projection

        // CRITICAL (Android 14/15/16): registerCallback MUST be invoked BEFORE createVirtualDisplay().
        val callback = object : MediaProjection.Callback() {
            override fun onStop() {
                mainHandler.post {
                    if (isSingleShotMode && isSingleShotCaptureComplete) {
                        // Expected immediate teardown after single-shot capture; keep verdict badge visible
                        return@post
                    }
                    autoScanJob?.cancel()
                    autoScanJob = null
                    releaseVirtualDisplayAndReader()
                    _isRunning.value = false
                    stopSelf()
                }
            }

            override fun onCapturedContentResize(width: Int, height: Int) {
                if (width <= 0 || height <= 0) return
                mainHandler.post {
                    val targetW = (width / 2).coerceIn(320, 1080)
                    val targetH = (height / 2).coerceIn(320, 2160)
                    if (targetW != captureWidth || targetH != captureHeight) {
                        recreateCaptureSurface(targetW, targetH)
                    }
                }
            }

            override fun onCapturedContentVisibilityChanged(isVisible: Boolean) {
                isCaptureVisible = isVisible
            }
        }
        projectionCallback = callback
        projection.registerCallback(callback, mainHandler)

        val (w, h, densityDpi) = resolveDisplaySizeAndDensity()
        captureWidth = w
        captureHeight = h

        return runCatching {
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
                densityDpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                reader.surface,
                null,
                mainHandler,
            )
            virtualDisplay != null
        }.getOrElse {
            teardownMediaProjection()
            false
        }
    }

    private fun recreateCaptureSurface(newW: Int, newH: Int) {
        val display = virtualDisplay ?: return
        runCatching {
            val oldReader = imageReader
            val newReader = ImageReader.newInstance(newW, newH, PixelFormat.RGBA_8888, 2)
            captureWidth = newW
            captureHeight = newH
            imageReader = newReader
            display.resize(newW, newH, resources.displayMetrics.densityDpi.coerceAtLeast(160))
            display.surface = newReader.surface
            oldReader?.close()
        }
    }

    private fun releaseVirtualDisplayAndReader() {
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
    }

    private fun teardownMediaProjection() {
        releaseVirtualDisplayAndReader()
        val projection = mediaProjection
        val callback = projectionCallback
        if (projection != null && callback != null) {
            runCatching { projection.unregisterCallback(callback) }
        }
        projectionCallback = null
        runCatching { projection?.stop() }
        mediaProjection = null
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun mountFloatingPill() {
        if (overlayRoot != null) return

        val density = resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).toInt()
        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop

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
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = dp(14)
            y = dp(110)
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.END
        }

        val pill = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(8))
            elevation = dp(4).toFloat()
            background = GradientDrawable().apply {
                cornerRadius = dp(999).toFloat()
                setColor(Color.parseColor("#EB18181B"))
                setStroke(dp(1), Color.parseColor("#44FFFFFF"))
            }
        }

        val label = TextView(this).apply {
            text = "Idle"
            setTextColor(Color.WHITE)
            textSize = 12.5f
            paint.isFakeBoldText = true
        }
        pill.addView(label)

        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = GradientDrawable().apply {
                cornerRadius = dp(16).toFloat()
                setColor(Color.parseColor("#F518181B"))
                setStroke(dp(1), Color.parseColor("#33FFFFFF"))
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(6)
            }
        }

        val detail = TextView(this).apply {
            text = "Tap Scan or enable Auto-Scan."
            setTextColor(Color.parseColor("#E4E4E7"))
            textSize = 12f
            maxWidth = dp(220)
        }

        val actionsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(10), 0, 0)
        }

        fun makeChip(text: String, bgHex: String, onClick: () -> Unit): TextView {
            return TextView(this).apply {
                this.text = text
                setTextColor(Color.WHITE)
                textSize = 11.5f
                paint.isFakeBoldText = true
                setPadding(dp(10), dp(6), dp(10), dp(6))
                background = GradientDrawable().apply {
                    cornerRadius = dp(999).toFloat()
                    setColor(Color.parseColor(bgHex))
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    marginEnd = dp(6)
                }
                setOnClickListener { onClick() }
            }
        }

        val scanNowChip = makeChip("Scan", "#27272A") {
            isExpanded = false
            updateOverlayUi()
            serviceScope.launch { performSingleScreenScan(manualTrigger = true) }
        }
        val modeChip = makeChip(if (isContinuousAutoScan) "Auto: On" else "Auto: Off", "#27272A") {
            setAutoScanMode(!isContinuousAutoScan)
        }
        val closeChip = makeChip("Close", "#3F3F46") {
            stopSessionCleanly()
        }

        if (!isSingleShotMode) {
            actionsRow.addView(scanNowChip)
            actionsRow.addView(modeChip)
        }
        actionsRow.addView(closeChip)

        panel.addView(detail)
        panel.addView(actionsRow)

        root.addView(pill)
        root.addView(panel)

        // Flicker-free drag & clean tap detection
        var initialX = 0
        var initialY = 0
        var downRawX = 0f
        var downRawY = 0f
        var isDragging = false

        pill.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = params.x
                    initialY = params.y
                    downRawX = event.rawX
                    downRawY = event.rawY
                    isDragging = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (downRawX - event.rawX).toInt()
                    val dy = (event.rawY - downRawY).toInt()
                    if (!isDragging && (abs(dx) > touchSlop || abs(dy) > touchSlop)) {
                        isDragging = true
                    }
                    if (isDragging) {
                        params.x = (initialX + dx).coerceAtLeast(0)
                        params.y = (initialY + dy).coerceAtLeast(0)
                        runCatching { windowManager.updateViewLayout(root, params) }
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (!isDragging) {
                        if (isSingleShotMode) {
                            isExpanded = !isExpanded
                            updateOverlayUi()
                        } else if (!isContinuousAutoScan && !isExpanded) {
                            serviceScope.launch { performSingleScreenScan(manualTrigger = true) }
                        } else {
                            isExpanded = !isExpanded
                            updateOverlayUi()
                        }
                    }
                    true
                }
                else -> false
            }
        }

        pill.setOnLongClickListener {
            isExpanded = !isExpanded
            updateOverlayUi()
            true
        }

        overlayRoot = root
        pillContainer = pill
        pillLabelView = label
        expandedPanel = panel
        detailView = detail
        modeChipView = modeChip

        runCatching { windowManager.addView(root, params) }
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

    private fun recordIdleAndMaybeAutoStop(skipHomescreenEnabled: Boolean): Boolean {
        if (!skipHomescreenEnabled) {
            offAllowlistSinceMs = 0L
            return false
        }
        val now = System.currentTimeMillis()
        if (offAllowlistSinceMs == 0L) {
            offAllowlistSinceMs = now
            return false
        }
        if (shouldTriggerIdleAutoStop(offAllowlistSinceMs, now)) {
            stopSessionCleanly()
            return true
        }
        return false
    }

    private suspend fun performSingleScreenScan(manualTrigger: Boolean) {
        if (isScanningFrame || !isCaptureVisible) return
        val app = applicationContext as ImaCheckApp
        val prefs = app.prefsRepo.state.value

        if (!manualTrigger) {
            val fgPkg = queryForegroundPackageName()
            if (fgPkg != null && fgPkg !in prefs.allowedPackages && fgPkg != packageName) {
                if (recordIdleAndMaybeAutoStop(prefs.skipHomescreenGatekeeper)) return
                setIdlePillText("Idle")
                return
            }
        }

        val bitmap = captureCurrentFrameBitmap() ?: return
        isScanningFrame = true
        try {
            val verdict = app.detectorEngine.analyzeBitmap(
                bitmap = bitmap,
                provenance = ProvenanceReport(format = "screen_capture"),
                prefs = prefs,
                multiCrop = false,
            )
            if (verdict.mlScore.skippedAsHomescreenUi && !manualTrigger) {
                if (recordIdleAndMaybeAutoStop(prefs.skipHomescreenGatekeeper)) return
                setIdlePillText("Idle")
            } else {
                offAllowlistSinceMs = 0L
                lastVerdict = verdict
                updateOverlayUi()
            }
        } finally {
            isScanningFrame = false
            bitmap.recycle()
        }
    }

    private fun setIdlePillText(text: String) {
        val pill = pillLabelView ?: return
        val bg = pillContainer?.background as? GradientDrawable
        pill.text = text
        bg?.setColor(Color.parseColor("#EB18181B"))
    }

    private fun captureCurrentFrameBitmap(): Bitmap? {
        val image = runCatching { imageReader?.acquireLatestImage() }.getOrNull() ?: return null
        return try {
            val plane = image.planes.firstOrNull() ?: return null
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            if (pixelStride <= 0) return null
            val rowPadding = rowStride - pixelStride * captureWidth
            val fullWidth = captureWidth + rowPadding / pixelStride
            if (fullWidth <= 0 || captureHeight <= 0) return null

            val full = Bitmap.createBitmap(fullWidth, captureHeight, Bitmap.Config.ARGB_8888)
            full.copyPixelsFromBuffer(buffer)
            val cropped = Bitmap.createBitmap(full, 0, 0, captureWidth, captureHeight)
            if (cropped !== full) full.recycle()
            cropped
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { image.close() }
        }
    }

    private fun queryForegroundPackageName(): String? {
        return runCatching {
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
            lastPkg
        }.getOrNull()
    }

    private fun updateOverlayUi() {
        val v = lastVerdict
        val pill = pillLabelView ?: return
        val bg = pillContainer?.background as? GradientDrawable

        if (v == null) {
            pill.text = if (isContinuousAutoScan) "Idle" else "Tap"
            bg?.setColor(Color.parseColor("#EB18181B"))
        } else {
            pill.text = when (v.state) {
                CalibratedState.VERIFIED_AI -> "Verified AI"
                CalibratedState.LIKELY_AI -> "AI ${v.aiPercent}%"
                CalibratedState.UNCERTAIN -> "Uncertain"
                CalibratedState.LIKELY_REAL -> "Real"
            }
            val colorHex = when (v.state) {
                CalibratedState.VERIFIED_AI, CalibratedState.LIKELY_AI -> "#EEDC2626"
                CalibratedState.UNCERTAIN -> "#EED97706"
                CalibratedState.LIKELY_REAL -> "#EE16A34A"
            }
            bg?.setColor(Color.parseColor(colorHex))
            detailView?.text = "${v.pillLabel} · ${v.mlScore.mediaType.label}\n${v.mlScore.delegateUsed} (${v.mlScore.elapsedMs}ms)"
        }

        modeChipView?.text = if (isContinuousAutoScan) "Auto: On" else "Auto: Off"
        expandedPanel?.visibility = if (isExpanded) View.VISIBLE else View.GONE
    }

    override fun onDestroy() {
        if (screenOffReceiverRegistered) {
            runCatching { unregisterReceiver(screenOffReceiver) }
            screenOffReceiverRegistered = false
        }
        autoScanJob?.cancel()
        autoScanJob = null
        singleShotJob?.cancel()
        singleShotJob = null
        serviceScope.cancel()
        overlayRoot?.let { runCatching { windowManager.removeView(it) } }
        overlayRoot = null
        pillContainer = null
        pillLabelView = null
        expandedPanel = null
        detailView = null
        modeChipView = null
        teardownMediaProjection()
        _isRunning.value = false
        super.onDestroy()
    }

    companion object {
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_PROJECTION_DATA = "extra_projection_data"
        const val EXTRA_AUTO_SCAN = "extra_auto_scan"
        const val EXTRA_SINGLE_SHOT = "extra_single_shot"
        const val ACTION_STOP = "io.imacheck.android.ACTION_STOP_OVERLAY"
        const val ACTION_INSTANT_SCAN = "io.imacheck.android.ACTION_INSTANT_SCAN"
        const val ACTION_TOGGLE_AUTO = "io.imacheck.android.ACTION_TOGGLE_AUTO"
        const val ACTION_SET_AUTO_MODE = "io.imacheck.android.ACTION_SET_AUTO_MODE"
        const val IDLE_AUTO_STOP_MS = 60_000L
        const val SINGLE_SHOT_DISPLAY_MS = 6_000L
        private const val NOTIFICATION_ID = 4107

        private val _isRunning = MutableStateFlow(false)
        val isRunning: StateFlow<Boolean> = _isRunning.asStateFlow()

        private val _isAutoScan = MutableStateFlow(true)
        val isAutoScan: StateFlow<Boolean> = _isAutoScan.asStateFlow()

        fun shouldTriggerIdleAutoStop(
            offAllowlistSinceMs: Long,
            nowMs: Long,
            thresholdMs: Long = IDLE_AUTO_STOP_MS,
        ): Boolean = offAllowlistSinceMs > 0L && (nowMs - offAllowlistSinceMs) >= thresholdMs
    }
}
