package io.imacheck.android.overlay

import android.accessibilityservice.AccessibilityService
import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.view.Display
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.widget.LinearLayout
import android.widget.TextView
import androidx.annotation.RequiresApi
import androidx.core.content.ContextCompat
import io.imacheck.android.ImaCheckApp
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
import kotlinx.coroutines.launch
import java.lang.ref.WeakReference
import kotlin.math.abs

/**
 * Direct-flavor silent AccessibilityService:
 * - `canTakeScreenshot="true"`, `canRetrieveWindowContent="false"` (NEVER reads text/passwords/keystrokes).
 * - Uses `AccessibilityService.takeScreenshot()` on Android 11+ (API 30+) for instant, zero-popup,
 *   zero-sharing-pill capture and renders a sleek corner badge via `TYPE_ACCESSIBILITY_OVERLAY`
 *   (no SYSTEM_ALERT_WINDOW needed).
 * - Automatically pauses on `ACTION_SCREEN_OFF` and skips launcher/homescreen & duplicate frames.
 */
class ImaCheckAccessibilityService : AccessibilityService() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var tempDismissJob: Job? = null
    private var pendingInstantJob: Job? = null

    private lateinit var windowManager: WindowManager
    private var overlayRoot: LinearLayout? = null
    private var pillContainer: LinearLayout? = null
    private var pillLabelView: TextView? = null
    private var expandedPanel: LinearLayout? = null
    private var detailView: TextView? = null
    private var modeChipView: TextView? = null
    private var isExpanded = false

    private var currentForegroundPackage: String? = null
    private var lastCaptureAtMs: Long = 0L
    private var lastFrameHash: Long = 0L
    private var isCapturing = false
    private var isScreenLocked = false
    private var lastVerdict: VerdictResult? = null

    private var screenReceiverRegistered = false
    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> {
                    isScreenLocked = true
                    pendingInstantJob?.cancel()
                    if (!_isOverlayActive.value) {
                        unmountOverlayPill()
                    }
                }
                Intent.ACTION_SCREEN_ON, Intent.ACTION_USER_PRESENT -> {
                    isScreenLocked = false
                }
            }
        }
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        instanceRef = WeakReference(this)
        _isConnected.value = true

        runCatching {
            val filter = IntentFilter().apply {
                addAction(Intent.ACTION_SCREEN_OFF)
                addAction(Intent.ACTION_SCREEN_ON)
                addAction(Intent.ACTION_USER_PRESENT)
            }
            ContextCompat.registerReceiver(
                this,
                screenReceiver,
                filter,
                ContextCompat.RECEIVER_NOT_EXPORTED,
            )
            screenReceiverRegistered = true
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null || isScreenLocked) return

        val pkg = event.packageName?.toString()
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED && !pkg.isNullOrBlank()) {
            currentForegroundPackage = pkg
        }

        if (!_isOverlayActive.value || !_isAutoScan.value) return
        if (isCapturing) return

        val app = applicationContext as? ImaCheckApp ?: return
        val prefs = app.prefsRepo.state.value
        val activePkg = currentForegroundPackage ?: pkg
        val now = System.currentTimeMillis()

        if (!SilentCaptureGate.shouldCaptureEvent(
                packageName = activePkg,
                allowedPackages = prefs.allowedPackages,
                ownPackage = packageName,
                skipHomescreen = prefs.skipHomescreenGatekeeper,
                lastCaptureAtMs = lastCaptureAtMs,
                nowMs = now,
            )
        ) {
            if (_isOverlayActive.value && activePkg != null && activePkg != packageName &&
                (activePkg !in prefs.allowedPackages || (prefs.skipHomescreenGatekeeper && SilentCaptureGate.isLauncherOrSystemPackage(activePkg)))
            ) {
                setIdlePillText("Idle")
            }
            return
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            captureSilentFrame(
                manualTrigger = false,
                showTemporarySeconds = null,
            )
        }
    }

    override fun onInterrupt() {
        // No spoken feedback used
    }

    fun setContinuousOverlay(active: Boolean, autoScan: Boolean) {
        tempDismissJob?.cancel()
        tempDismissJob = null
        _isOverlayActive.value = active
        _isAutoScan.value = autoScan
        if (active) {
            lastFrameHash = 0L
            mountOverlayPill()
            updateOverlayUi()
        } else {
            unmountOverlayPill()
        }
    }

    fun updateAutoScan(autoScan: Boolean) {
        _isAutoScan.value = autoScan
        updateOverlayUi()
    }

    fun triggerInstantScan(showTemporarySeconds: Int?, settleDelayMs: Long = 0L): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        pendingInstantJob?.cancel()
        pendingInstantJob = serviceScope.launch {
            if (settleDelayMs > 0L) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    runCatching { performGlobalAction(GLOBAL_ACTION_DISMISS_NOTIFICATION_SHADE) }
                }
                delay(settleDelayMs)
            }
            captureSilentFrame(
                manualTrigger = true,
                showTemporarySeconds = showTemporarySeconds,
            )
        }
        return true
    }

    fun showTemporaryVerdict(verdict: VerdictResult, durationMs: Long): Boolean {
        serviceScope.launch {
            tempDismissJob?.cancel()
            lastVerdict = verdict
            mountOverlayPill()
            updateOverlayUi()
            if (!_isOverlayActive.value) {
                tempDismissJob = serviceScope.launch {
                    delay(durationMs)
                    if (!_isOverlayActive.value) {
                        unmountOverlayPill()
                    }
                }
            }
        }
        return true
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun captureSilentFrame(
        manualTrigger: Boolean,
        showTemporarySeconds: Int?,
    ) {
        if (isCapturing) return
        isCapturing = true
        lastCaptureAtMs = System.currentTimeMillis()

        runCatching {
            takeScreenshot(
                Display.DEFAULT_DISPLAY,
                mainExecutor,
                object : TakeScreenshotCallback {
                    override fun onSuccess(screenshotResult: ScreenshotResult) {
                        val hwBuffer = screenshotResult.hardwareBuffer
                        val colorSpace = screenshotResult.colorSpace
                        val bitmap = try {
                            val wrapped = Bitmap.wrapHardwareBuffer(hwBuffer, colorSpace)
                            try {
                                wrapped?.copy(Bitmap.Config.ARGB_8888, false)
                            } finally {
                                wrapped?.recycle()
                            }
                        } catch (_: Throwable) {
                            null
                        } finally {
                            runCatching { hwBuffer.close() }
                        }

                        if (bitmap == null) {
                            isCapturing = false
                            return
                        }

                        serviceScope.launch {
                            try {
                                processCapturedBitmap(
                                    bitmap = bitmap,
                                    manualTrigger = manualTrigger,
                                    showTemporarySeconds = showTemporarySeconds,
                                )
                            } finally {
                                bitmap.recycle()
                                isCapturing = false
                            }
                        }
                    }

                    override fun onFailure(errorCode: Int) {
                        isCapturing = false
                    }
                },
            )
        }.onFailure {
            isCapturing = false
        }
    }

    private suspend fun processCapturedBitmap(
        bitmap: Bitmap,
        manualTrigger: Boolean,
        showTemporarySeconds: Int?,
    ) {
        val app = applicationContext as? ImaCheckApp ?: return
        val prefs = app.prefsRepo.state.value

        // Skip duplicate static frames during continuous auto-scan via fast perceptual hash
        if (!manualTrigger) {
            val scaled = Bitmap.createScaledBitmap(bitmap, 36, 32, true)
            val hash = try {
                val px = IntArray(36 * 32)
                scaled.getPixels(px, 0, 36, 0, 0, 36, 32)
                SilentCaptureGate.computePerceptualFrameHash(px, 36, 32)
            } finally {
                scaled.recycle()
            }
            if (hash != 0L && hash == lastFrameHash) {
                return
            }
            lastFrameHash = hash
        }

        // 1-tap / Quick Settings manual scans run full native-resolution 3-crop ONNX in-RAM
        // (zero disk writes); continuous auto-scan uses fast single crop for minimal battery.
        val verdict = app.detectorEngine.analyzeBitmap(
            bitmap = bitmap,
            provenance = ProvenanceReport(format = "screen_capture"),
            prefs = if (manualTrigger) prefs.copy(skipHomescreenGatekeeper = false) else prefs,
            multiCrop = manualTrigger,
        )

        if (verdict.mlScore.skippedAsHomescreenUi && !manualTrigger) {
            setIdlePillText("Idle")
            return
        }

        lastVerdict = verdict
        mountOverlayPill()
        updateOverlayUi()

        fun scheduleTemporaryDismiss() {
            if (showTemporarySeconds != null && !_isOverlayActive.value) {
                tempDismissJob?.cancel()
                tempDismissJob = serviceScope.launch {
                    delay(showTemporarySeconds * 1_000L)
                    if (!_isOverlayActive.value) {
                        unmountOverlayPill()
                    }
                }
            }
        }

        // Single-shot / 1-tap manual scans ONLY (never continuous scrolling!):
        // upgrade corner badge with Cloud Teacher if Scan Mode is Uncertain/Always.
        if (manualTrigger && DeepCheckClient.shouldAutoDeepCheck(prefs, verdict.provenance, verdict)) {
            val cloudBytes = DeepCheckClient.encodeBitmapForCloud(bitmap)
            scheduleTemporaryDismiss()
            serviceScope.launch {
                app.deepCheckClient.runDeepCheckForBitmap(
                    bitmap = null,
                    originalBytesOrNull = cloudBytes,
                    provenance = verdict.provenance,
                    localVerdict = verdict,
                    prefs = prefs,
                ).onSuccess { cloudVerdict ->
                    lastVerdict = cloudVerdict
                    mountOverlayPill()
                    updateOverlayUi()
                    scheduleTemporaryDismiss()
                }
            }
        } else {
            scheduleTemporaryDismiss()
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun mountOverlayPill() {
        if (overlayRoot != null) return

        val density = resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).toInt()
        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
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
            text = "Silent on-device verification."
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
            triggerInstantScan(showTemporarySeconds = if (_isOverlayActive.value) null else 6)
        }
        val modeChip = makeChip(if (_isAutoScan.value) "Auto: On" else "Auto: Off", "#27272A") {
            updateAutoScan(!_isAutoScan.value)
        }
        val closeChip = makeChip("Hide", "#3F3F46") {
            setContinuousOverlay(active = false, autoScan = _isAutoScan.value)
        }

        actionsRow.addView(scanNowChip)
        actionsRow.addView(modeChip)
        actionsRow.addView(closeChip)

        panel.addView(detail)
        panel.addView(actionsRow)

        root.addView(pill)
        root.addView(panel)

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
                        if (!_isAutoScan.value && _isOverlayActive.value && !isExpanded) {
                            triggerInstantScan(showTemporarySeconds = null)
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

        val added = runCatching {
            windowManager.addView(root, params)
            true
        }.getOrDefault(false)

        if (!added && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            params.type = WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            runCatching { windowManager.addView(root, params) }
        }
    }

    private fun unmountOverlayPill() {
        isExpanded = false
        overlayRoot?.let { runCatching { windowManager.removeView(it) } }
        overlayRoot = null
        pillContainer = null
        pillLabelView = null
        expandedPanel = null
        detailView = null
        modeChipView = null
    }

    private fun setIdlePillText(text: String) {
        val pill = pillLabelView ?: return
        val bg = pillContainer?.background as? GradientDrawable
        pill.text = text
        bg?.setColor(Color.parseColor("#EB18181B"))
    }

    private fun updateOverlayUi() {
        val v = lastVerdict
        val pill = pillLabelView ?: return
        val bg = pillContainer?.background as? GradientDrawable

        if (v == null) {
            pill.text = if (_isAutoScan.value) "Idle" else "Tap"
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

        modeChipView?.text = if (_isAutoScan.value) "Auto: On" else "Auto: Off"
        expandedPanel?.visibility = if (isExpanded) View.VISIBLE else View.GONE
    }

    override fun onUnbind(intent: Intent?): Boolean {
        cleanup()
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        cleanup()
        super.onDestroy()
    }

    private fun cleanup() {
        if (screenReceiverRegistered) {
            runCatching { unregisterReceiver(screenReceiver) }
            screenReceiverRegistered = false
        }
        tempDismissJob?.cancel()
        pendingInstantJob?.cancel()
        serviceScope.cancel()
        unmountOverlayPill()
        _isOverlayActive.value = false
        _isConnected.value = false
        instanceRef = null
    }

    companion object {
        @Volatile
        var instanceRef: WeakReference<ImaCheckAccessibilityService>? = null
            private set

        private val _isConnected = MutableStateFlow(false)
        val isConnected: StateFlow<Boolean> = _isConnected.asStateFlow()

        private val _isOverlayActive = MutableStateFlow(false)
        val isOverlayActive: StateFlow<Boolean> = _isOverlayActive.asStateFlow()

        private val _isAutoScan = MutableStateFlow(true)
        val isAutoScan: StateFlow<Boolean> = _isAutoScan.asStateFlow()
    }
}
