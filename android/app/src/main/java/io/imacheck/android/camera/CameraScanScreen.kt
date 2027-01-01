package io.imacheck.android.camera

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.RectF
import android.hardware.display.DisplayManager
import android.os.Handler
import android.os.Looper
import android.view.Display
import android.view.Surface
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.displayCutoutPadding
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.compose.LocalLifecycleOwner
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.ui.theme.ImaCheckPalette
import kotlinx.coroutines.launch
import java.io.ByteArrayInputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.hypot
import kotlin.math.roundToInt

enum class CropShapeMode {
    QUAD_RECTANGLE,
    CIRCLE_LASSO,
}

/**
 * Ensures decoded camera, gallery, and shared Bitmaps are rotated upright according to
 * CameraX `rotationDegrees` or JPEG EXIF orientation tags.
 */
object BitmapOrientationHelper {
    data class ExifTransform(
        val rotationDegrees: Int,
        val flipHorizontal: Boolean = false,
        val flipVertical: Boolean = false,
    )

    fun exifOrientationToTransform(orientation: Int): ExifTransform = when (orientation) {
        ExifInterface.ORIENTATION_ROTATE_90 -> ExifTransform(90)
        ExifInterface.ORIENTATION_ROTATE_180 -> ExifTransform(180)
        ExifInterface.ORIENTATION_ROTATE_270 -> ExifTransform(270)
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> ExifTransform(0, flipHorizontal = true)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> ExifTransform(0, flipVertical = true)
        ExifInterface.ORIENTATION_TRANSPOSE -> ExifTransform(90, flipHorizontal = true)
        ExifInterface.ORIENTATION_TRANSVERSE -> ExifTransform(270, flipHorizontal = true)
        else -> ExifTransform(0)
    }

    fun rotateBitmap(
        source: Bitmap,
        degrees: Int,
        flipHorizontal: Boolean = false,
        flipVertical: Boolean = false,
    ): Bitmap {
        val normDeg = ((degrees % 360) + 360) % 360
        if (normDeg == 0 && !flipHorizontal && !flipVertical) return source
        val matrix = Matrix().apply {
            if (flipHorizontal || flipVertical) {
                postScale(if (flipHorizontal) -1f else 1f, if (flipVertical) -1f else 1f)
            }
            if (normDeg != 0) {
                postRotate(normDeg.toFloat())
            }
        }
        val rotated = Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
        if (rotated !== source) {
            source.recycle()
        }
        return rotated
    }

    fun applyExifOrientation(bytes: ByteArray, source: Bitmap): Bitmap {
        val orientation = runCatching {
            ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

        val tf = exifOrientationToTransform(orientation)
        return rotateBitmap(
            source = source,
            degrees = tf.rotationDegrees,
            flipHorizontal = tf.flipHorizontal,
            flipVertical = tf.flipVertical,
        )
    }
}

/**
 * Perspective warp, circular crop, and `PreviewView` (`FILL_CENTER`) viewport-to-sensor
 * coordinate mapping for CameraX captures of screens or printed photos.
 */
object PerspectiveWarpProcessor {

    /**
     * Maps a normalized `[0..1]` overlay point on a `FILL_CENTER` [PreviewView] of dimensions
     * `viewW × viewH` into normalized `[0..1]` coordinates on the upright captured bitmap
     * (`bmpW × bmpH`), eliminating outer sensor margins that were cropped off-screen.
     */
    fun mapViewportNormToBitmapNorm(
        pt: Offset,
        viewW: Int,
        viewH: Int,
        bmpW: Int,
        bmpH: Int,
    ): Offset {
        if (viewW <= 0 || viewH <= 0 || bmpW <= 0 || bmpH <= 0) {
            return Offset(pt.x.coerceIn(0f, 1f), pt.y.coerceIn(0f, 1f))
        }
        val vw = viewW.toFloat()
        val vh = viewH.toFloat()
        val bw = bmpW.toFloat()
        val bh = bmpH.toFloat()

        val scale = maxOf(vw / bw, vh / bh)
        val scaledW = bw * scale
        val scaledH = bh * scale
        val offsetX = (scaledW - vw) / 2f
        val offsetY = (scaledH - vh) / 2f

        val bx = ((pt.x * vw) + offsetX) / scaledW
        val by = ((pt.y * vh) + offsetY) / scaledH
        return Offset(bx.coerceIn(0f, 1f), by.coerceIn(0f, 1f))
    }

    /**
     * Maps a circle radius normalized to `min(viewW, viewH)` on a `FILL_CENTER` [PreviewView]
     * into a radius normalized to `min(bmpW, bmpH)` on the upright captured bitmap.
     */
    fun mapViewportRadiusToBitmapNorm(
        radiusNorm: Float,
        viewW: Int,
        viewH: Int,
        bmpW: Int,
        bmpH: Int,
    ): Float {
        if (viewW <= 0 || viewH <= 0 || bmpW <= 0 || bmpH <= 0) {
            return radiusNorm.coerceIn(0.05f, 0.5f)
        }
        val vw = viewW.toFloat()
        val vh = viewH.toFloat()
        val bw = bmpW.toFloat()
        val bh = bmpH.toFloat()
        val scale = maxOf(vw / bw, vh / bh)
        val rViewPx = radiusNorm * minOf(vw, vh)
        val rBmpPx = rViewPx / scale
        return (rBmpPx / minOf(bw, bh)).coerceIn(0.02f, 0.5f)
    }

    /**
     * Deterministically orders any 4 quad corners into `[TL, TR, BR, BL]` clockwise order
     * so perspective homography never twists even if the user crosses handles.
     */
    fun orderQuadCorners(corners: List<Offset>): List<Offset> {
        if (corners.size != 4) return corners
        val clamped = corners.map { Offset(it.x.coerceIn(0f, 1f), it.y.coerceIn(0f, 1f)) }
        val tl = clamped.minBy { it.x + it.y }
        val remainingAfterTl = clamped.toMutableList().apply { remove(tl) }
        val br = remainingAfterTl.maxBy { it.x + it.y }
        remainingAfterTl.remove(br)
        val tr = remainingAfterTl.maxBy { it.x - it.y }
        remainingAfterTl.remove(tr)
        val bl = remainingAfterTl.first()
        return listOf(tl, tr, br, bl)
    }

    /**
     * Computes natural flat output dimensions `(outW, outH)` from an ordered `[TL, TR, BR, BL]`
     * quad using the longest opposing edge lengths (`max(dist(TL,TR), dist(BL,BR))` and
     * `max(dist(TL,BL), dist(TR,BR))`), preserving aspect ratio and clamping cleanly to `[minSide, maxSide]`.
     */
    fun computeQuadWarpTargetSize(
        orderedNormalizedCorners: List<Offset>,
        srcWidth: Int,
        srcHeight: Int,
        minSide: Int = 64,
        maxSide: Int = 2048,
    ): Pair<Int, Int> {
        if (orderedNormalizedCorners.size != 4 || srcWidth <= 0 || srcHeight <= 0) {
            return minSide to minSide
        }
        val w = srcWidth.toFloat()
        val h = srcHeight.toFloat()
        val tl = orderedNormalizedCorners[0]
        val tr = orderedNormalizedCorners[1]
        val br = orderedNormalizedCorners[2]
        val bl = orderedNormalizedCorners[3]

        val topW = hypot((tr.x - tl.x) * w, (tr.y - tl.y) * h)
        val bottomW = hypot((br.x - bl.x) * w, (br.y - bl.y) * h)
        val leftH = hypot((bl.x - tl.x) * w, (bl.y - tl.y) * h)
        val rightH = hypot((br.x - tr.x) * w, (br.y - tr.y) * h)

        val rawW = maxOf(topW, bottomW).coerceAtLeast(minSide.toFloat())
        val rawH = maxOf(leftH, rightH).coerceAtLeast(minSide.toFloat())

        val largest = maxOf(rawW, rawH)
        val scale = if (largest > maxSide.toFloat()) maxSide.toFloat() / largest else 1f
        val outW = (rawW * scale).roundToInt().coerceIn(minSide, maxSide)
        val outH = (rawH * scale).roundToInt().coerceIn(minSide, maxSide)
        return outW to outH
    }

    /**
     * Performs a real 4-point perspective homography de-warp (`Matrix.setPolyToPoly`)
     * mapping an angled screen/poster quad into a flat, crisp, upright rectangle.
     */
    fun warpQuad(source: Bitmap, normalizedCorners: List<Offset>): Bitmap {
        if (normalizedCorners.size != 4) return source
        val ordered = orderQuadCorners(normalizedCorners)
        val w = source.width.toFloat()
        val h = source.height.toFloat()
        val (outW, outH) = computeQuadWarpTargetSize(
            orderedNormalizedCorners = ordered,
            srcWidth = source.width,
            srcHeight = source.height,
        )

        val srcPts = floatArrayOf(
            ordered[0].x * w, ordered[0].y * h,
            ordered[1].x * w, ordered[1].y * h,
            ordered[2].x * w, ordered[2].y * h,
            ordered[3].x * w, ordered[3].y * h,
        )
        val dstPts = floatArrayOf(
            0f, 0f,
            outW.toFloat(), 0f,
            outW.toFloat(), outH.toFloat(),
            0f, outH.toFloat(),
        )

        val matrix = Matrix()
        val mapped = matrix.setPolyToPoly(srcPts, 0, dstPts, 0, 4)
        if (!mapped) {
            val minX = (ordered.minOf { it.x } * w).toInt().coerceIn(0, source.width - 1)
            val minY = (ordered.minOf { it.y } * h).toInt().coerceIn(0, source.height - 1)
            val maxX = (ordered.maxOf { it.x } * w).toInt().coerceIn(minX + 1, source.width)
            val maxY = (ordered.maxOf { it.y } * h).toInt().coerceIn(minY + 1, source.height)
            return Bitmap.createBitmap(source, minX, minY, (maxX - minX).coerceAtLeast(1), (maxY - minY).coerceAtLeast(1))
        }

        val warped = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(warped)
        val paint = android.graphics.Paint(
            android.graphics.Paint.FILTER_BITMAP_FLAG or android.graphics.Paint.ANTI_ALIAS_FLAG,
        ).apply {
            isAntiAlias = true
            isFilterBitmap = true
            isDither = true
        }
        canvas.drawBitmap(source, matrix, paint)
        return warped
    }

    fun cropCircleBounds(source: Bitmap, centerNorm: Offset, radiusNorm: Float): Bitmap {
        val w = source.width
        val h = source.height
        val cx = (centerNorm.x.coerceIn(0f, 1f) * w).toInt()
        val cy = (centerNorm.y.coerceIn(0f, 1f) * h).toInt()
        val r = (radiusNorm * minOf(w, h)).toInt().coerceAtLeast(32)
        val left = (cx - r).coerceIn(0, w - 1)
        val top = (cy - r).coerceIn(0, h - 1)
        val right = (cx + r).coerceIn(left + 1, w)
        val bottom = (cy + r).coerceIn(top + 1, h)
        val rect = RectF(left.toFloat(), top.toFloat(), right.toFloat(), bottom.toFloat())
        return Bitmap.createBitmap(
            source,
            rect.left.toInt(),
            rect.top.toInt(),
            rect.width().toInt().coerceAtLeast(1),
            rect.height().toInt().coerceAtLeast(1),
        )
    }
}

/**
 * Flagship edge-to-edge full-screen CameraX scanner:
 * - Portrait: top floating translucent bar (Back | Auto · Quad/Circle | Reset) + bottom circular shutter.
 * - Landscape: full-height viewfinder + slim top-edge mode pill + right-side thumb shutter rail.
 * - Never recreates PreviewView on rotation; syncs `targetRotation` via DisplayManager.DisplayListener.
 */
@Composable
fun CameraScanScreen(
    prefs: AppPreferences,
    onResult: (Bitmap, VerdictResult) -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val app = context.applicationContext as ImaCheckApp
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted -> hasCameraPermission = granted }

    val configuration = LocalConfiguration.current
    val isLandscape = configuration.orientation == Configuration.ORIENTATION_LANDSCAPE

    var cropMode by rememberSaveable { mutableStateOf(CropShapeMode.QUAD_RECTANGLE) }
    var autoTrack by rememberSaveable { mutableStateOf(true) }
    var autoLocked by remember { mutableStateOf(false) }
    var viewSize by remember { mutableStateOf(IntSize(1, 1)) }
    var isScanning by remember { mutableStateOf(false) }

    val autoTrackRef = remember { AtomicBoolean(true) }
    val quadModeRef = remember { AtomicBoolean(true) }
    val scanningRef = remember { AtomicBoolean(false) }
    val viewSizeRef = remember { AtomicReference(IntSize(1, 1)) }
    val previewViewRef = remember { AtomicReference<PreviewView?>(null) }
    val lastAnalyzeMs = remember { AtomicLong(0L) }
    val quadSmoother = remember { QuadSmoother() }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    autoTrackRef.set(autoTrack)
    quadModeRef.set(cropMode == CropShapeMode.QUAD_RECTANGLE)
    scanningRef.set(isScanning)
    viewSizeRef.set(viewSize)

    val corners = remember {
        mutableStateListOf(
            Offset(0.14f, 0.18f),
            Offset(0.86f, 0.18f),
            Offset(0.86f, 0.72f),
            Offset(0.14f, 0.72f),
        )
    }
    var circleCenter by remember { mutableStateOf(Offset(0.5f, 0.45f)) }
    var circleRadiusNorm by rememberSaveable { mutableFloatStateOf(0.28f) }
    var activeHandleIndex by remember { mutableStateOf<Int?>(null) }

    val initialRotation = remember {
        val dm = context.getSystemService(Context.DISPLAY_SERVICE) as? DisplayManager
        dm?.getDisplay(Display.DEFAULT_DISPLAY)?.rotation ?: Surface.ROTATION_0
    }

    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setTargetRotation(initialRotation)
            .build()
    }

    val imageAnalysis = remember {
        ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(initialRotation)
            .build()
    }

    fun syncCameraTargetRotation() {
        val dm = context.getSystemService(Context.DISPLAY_SERVICE) as? DisplayManager
        val rot = previewViewRef.get()?.display?.rotation
            ?: dm?.getDisplay(Display.DEFAULT_DISPLAY)?.rotation
            ?: return
        imageCapture.targetRotation = rot
        imageAnalysis.targetRotation = rot
    }

    fun resetSelection() {
        if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
            corners[0] = Offset(0.14f, 0.18f)
            corners[1] = Offset(0.86f, 0.18f)
            corners[2] = Offset(0.86f, 0.72f)
            corners[3] = Offset(0.14f, 0.72f)
            quadSmoother.reset()
            autoTrack = true
            autoTrackRef.set(true)
        } else {
            circleRadiusNorm = if (circleRadiusNorm > 0.32f) 0.18f else circleRadiusNorm + 0.08f
        }
    }

    fun triggerCapture() {
        if (isScanning) return
        syncCameraTargetRotation()
        isScanning = true
        imageCapture.takePicture(
            ContextCompat.getMainExecutor(context),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val bmp = imageProxyToBitmap(image)
                    image.close()
                    if (bmp != null) {
                        scope.launch {
                            val cropped = if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
                                val mappedCorners = corners.map { pt ->
                                    PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
                                        pt = pt,
                                        viewW = viewSize.width,
                                        viewH = viewSize.height,
                                        bmpW = bmp.width,
                                        bmpH = bmp.height,
                                    )
                                }
                                PerspectiveWarpProcessor.warpQuad(bmp, mappedCorners)
                            } else {
                                val mappedCenter = PerspectiveWarpProcessor.mapViewportNormToBitmapNorm(
                                    pt = circleCenter,
                                    viewW = viewSize.width,
                                    viewH = viewSize.height,
                                    bmpW = bmp.width,
                                    bmpH = bmp.height,
                                )
                                val mappedRadius = PerspectiveWarpProcessor.mapViewportRadiusToBitmapNorm(
                                    radiusNorm = circleRadiusNorm,
                                    viewW = viewSize.width,
                                    viewH = viewSize.height,
                                    bmpW = bmp.width,
                                    bmpH = bmp.height,
                                )
                                PerspectiveWarpProcessor.cropCircleBounds(bmp, mappedCenter, mappedRadius)
                            }
                            val verdict = app.detectorEngine.analyzeBitmap(
                                bitmap = cropped,
                                provenance = ProvenanceReport(format = "camera_capture"),
                                prefs = prefs,
                            )
                            if (cropped !== bmp) bmp.recycle()
                            isScanning = false
                            onResult(cropped, verdict)
                        }
                    } else {
                        isScanning = false
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    isScanning = false
                }
            },
        )
    }

    // Dynamically update CameraX targetRotation on EVERY display rotation (0/90/180/270)
    DisposableEffect(context) {
        val dm = context.getSystemService(Context.DISPLAY_SERVICE) as? DisplayManager
        val listener = object : DisplayManager.DisplayListener {
            override fun onDisplayAdded(displayId: Int) = Unit
            override fun onDisplayRemoved(displayId: Int) = Unit
            override fun onDisplayChanged(displayId: Int) {
                if (displayId == Display.DEFAULT_DISPLAY) {
                    syncCameraTargetRotation()
                }
            }
        }
        dm?.registerDisplayListener(listener, Handler(Looper.getMainLooper()))
        onDispose {
            dm?.unregisterDisplayListener(listener)
            analysisExecutor.shutdown()
        }
    }

    LaunchedEffect(configuration.orientation) {
        syncCameraTargetRotation()
        quadSmoother.reset()
        autoLocked = false
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black),
    ) {
        if (!hasCameraPermission) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .statusBarsPadding()
                    .navigationBarsPadding()
                    .padding(24.dp),
                contentAlignment = Alignment.Center,
            ) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = Color(0xFF18181B),
                ) {
                    Column(
                        modifier = Modifier.padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Text(
                            text = "Camera access needed",
                            style = MaterialTheme.typography.titleMedium,
                            color = Color.White,
                        )
                        Button(
                            onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                            shape = CircleShape,
                        ) {
                            Text("Allow Camera")
                        }
                        OutlinedButton(onClick = onClose, shape = CircleShape) {
                            Text("Back", color = Color.White)
                        }
                    }
                }
            }
            return@Box
        }

        // True edge-to-edge full-screen CameraX viewfinder + quad/circle Canvas overlay
        Box(
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged {
                    viewSize = it
                    viewSizeRef.set(it)
                },
        ) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    val previewView = PreviewView(ctx).apply {
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                    }
                    previewViewRef.set(previewView)
                    syncCameraTargetRotation()
                    val mainExec = ContextCompat.getMainExecutor(ctx)
                    imageAnalysis.setAnalyzer(analysisExecutor) { proxy ->
                        try {
                            if (!autoTrackRef.get() || !quadModeRef.get() || scanningRef.get()) {
                                return@setAnalyzer
                            }
                            val now = System.currentTimeMillis()
                            if (now - lastAnalyzeMs.get() < 100L) {
                                return@setAnalyzer
                            }
                            lastAnalyzeMs.set(now)

                            val lumaFrame = extractUprightLumaFromImageProxy(proxy, targetLongSide = 128)
                                ?: return@setAnalyzer
                            val detected = AutoRectDetector.detectQuad(
                                luma = lumaFrame.luma,
                                width = lumaFrame.width,
                                height = lumaFrame.height,
                            )
                            val smooth = quadSmoother.update(detected)
                            val curView = viewSizeRef.get()

                            mainExec.execute {
                                if (!autoTrackRef.get() || !quadModeRef.get()) return@execute
                                val q = smooth.quad
                                if (q != null && smooth.isLocked) {
                                    val mapped = q.asList().map { pt ->
                                        AutoRectDetector.mapBitmapNormToViewportNorm(
                                            pt = pt,
                                            viewW = curView.width,
                                            viewH = curView.height,
                                            bmpW = lumaFrame.sensorUprightW,
                                            bmpH = lumaFrame.sensorUprightH,
                                        )
                                    }
                                    for (i in 0 until 4) {
                                        corners[i] = mapped[i]
                                    }
                                    autoLocked = true
                                } else {
                                    autoLocked = false
                                }
                            }
                        } finally {
                            proxy.close()
                        }
                    }

                    val future = ProcessCameraProvider.getInstance(ctx)
                    future.addListener({
                        val provider = future.get()
                        val preview = Preview.Builder().build().also {
                            it.surfaceProvider = previewView.surfaceProvider
                        }
                        runCatching {
                            provider.unbindAll()
                            provider.bindToLifecycle(
                                lifecycleOwner,
                                CameraSelector.DEFAULT_BACK_CAMERA,
                                preview,
                                imageCapture,
                                imageAnalysis,
                            )
                        }
                    }, mainExec)
                    previewView
                },
            )

            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInput(cropMode, viewSize) {
                        detectDragGestures(
                            onDragStart = { start ->
                                val w = viewSize.width.toFloat().coerceAtLeast(1f)
                                val h = viewSize.height.toFloat().coerceAtLeast(1f)
                                if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
                                    var bestIdx: Int? = null
                                    var bestDist = 76f
                                    corners.forEachIndexed { idx, c ->
                                        val d = hypot(c.x * w - start.x, c.y * h - start.y)
                                        if (d < bestDist) {
                                            bestDist = d
                                            bestIdx = idx
                                        }
                                    }
                                    activeHandleIndex = bestIdx
                                    if (bestIdx != null) {
                                        autoTrack = false
                                        autoLocked = false
                                        autoTrackRef.set(false)
                                    }
                                }
                            },
                            onDragEnd = { activeHandleIndex = null },
                            onDrag = { change, dragAmount ->
                                change.consume()
                                val w = viewSize.width.toFloat().coerceAtLeast(1f)
                                val h = viewSize.height.toFloat().coerceAtLeast(1f)
                                if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
                                    val idx = activeHandleIndex ?: return@detectDragGestures
                                    val prev = corners[idx]
                                    corners[idx] = Offset(
                                        (prev.x + dragAmount.x / w).coerceIn(0.03f, 0.97f),
                                        (prev.y + dragAmount.y / h).coerceIn(0.03f, 0.97f),
                                    )
                                } else {
                                    circleCenter = Offset(
                                        (circleCenter.x + dragAmount.x / w).coerceIn(0.12f, 0.88f),
                                        (circleCenter.y + dragAmount.y / h).coerceIn(0.12f, 0.88f),
                                    )
                                }
                            },
                        )
                    },
            ) {
                if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
                    val pts = corners.map { Offset(it.x * size.width, it.y * size.height) }
                    val path = Path().apply {
                        moveTo(pts[0].x, pts[0].y)
                        lineTo(pts[1].x, pts[1].y)
                        lineTo(pts[2].x, pts[2].y)
                        lineTo(pts[3].x, pts[3].y)
                        close()
                    }
                    val strokeColor = if (autoTrack && autoLocked) {
                        ImaCheckPalette.SwitchActiveGreen
                    } else {
                        ImaCheckPalette.ViewfinderLine
                    }
                    val dotColor = if (autoTrack && autoLocked) {
                        ImaCheckPalette.SwitchActiveGreen
                    } else {
                        ImaCheckPalette.ViewfinderAccent
                    }
                    drawPath(path, color = strokeColor, style = Stroke(width = 4f))
                    pts.forEach { pt ->
                        drawCircle(color = ImaCheckPalette.ViewfinderHandleFill, radius = 16f, center = pt)
                        drawCircle(color = strokeColor, radius = 10f, center = pt)
                        drawCircle(color = dotColor, radius = 3.5f, center = pt)
                    }
                } else {
                    val c = Offset(circleCenter.x * size.width, circleCenter.y * size.height)
                    val r = circleRadiusNorm * minOf(size.width, size.height)
                    drawCircle(color = ImaCheckPalette.ViewfinderLine, radius = r, center = c, style = Stroke(width = 3.5f))
                    drawCircle(color = ImaCheckPalette.ViewfinderAccent, radius = 6f, center = c)
                }
            }
        }

        // Controls overlay: adaptive Portrait vs Landscape (NEVER floating over center subject!)
        if (isLandscape) {
            // Top-edge slim glass mode pill (offset slightly left to stay centered over viewfinder)
            Box(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 10.dp, end = 88.dp),
            ) {
                CameraModeGlassPill(
                    cropMode = cropMode,
                    autoTrack = autoTrack,
                    autoLocked = autoLocked,
                    compactHeight = 32.dp,
                    onToggleAuto = {
                        if (cropMode != CropShapeMode.QUAD_RECTANGLE) {
                            cropMode = CropShapeMode.QUAD_RECTANGLE
                            autoTrack = true
                            quadSmoother.reset()
                        } else {
                            autoTrack = !autoTrack
                            if (autoTrack) quadSmoother.reset() else autoLocked = false
                        }
                    },
                    onSelectQuad = { cropMode = CropShapeMode.QUAD_RECTANGLE },
                    onSelectCircle = {
                        cropMode = CropShapeMode.CIRCLE_LASSO
                        autoLocked = false
                    },
                )
            }

            // Right-side translucent vertical shutter rail (under right thumb!)
            Column(
                modifier = Modifier
                    .align(Alignment.CenterEnd)
                    .width(92.dp)
                    .fillMaxHeight()
                    .background(Color(0x9909090B))
                    .statusBarsPadding()
                    .navigationBarsPadding()
                    .displayCutoutPadding()
                    .padding(vertical = 18.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.SpaceBetween,
            ) {
                CameraCircleIconButton(
                    icon = Icons.AutoMirrored.Rounded.ArrowBack,
                    contentDescription = "Back",
                    onClick = onClose,
                )
                CameraShutterButton(
                    size = 64.dp,
                    isScanning = isScanning,
                    onClick = { triggerCapture() },
                )
                CameraCircleIconButton(
                    icon = Icons.Rounded.Refresh,
                    contentDescription = if (cropMode == CropShapeMode.QUAD_RECTANGLE) "Reset" else "Resize circle",
                    onClick = { resetSelection() },
                )
            }
        } else {
            // Portrait Top Bar: Back | Compact Mode Glass Pill | Reset
            Row(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .displayCutoutPadding()
                    .padding(horizontal = 16.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CameraCircleIconButton(
                    icon = Icons.AutoMirrored.Rounded.ArrowBack,
                    contentDescription = "Back",
                    onClick = onClose,
                )
                CameraModeGlassPill(
                    cropMode = cropMode,
                    autoTrack = autoTrack,
                    autoLocked = autoLocked,
                    compactHeight = 34.dp,
                    onToggleAuto = {
                        if (cropMode != CropShapeMode.QUAD_RECTANGLE) {
                            cropMode = CropShapeMode.QUAD_RECTANGLE
                            autoTrack = true
                            quadSmoother.reset()
                        } else {
                            autoTrack = !autoTrack
                            if (autoTrack) quadSmoother.reset() else autoLocked = false
                        }
                    },
                    onSelectQuad = { cropMode = CropShapeMode.QUAD_RECTANGLE },
                    onSelectCircle = {
                        cropMode = CropShapeMode.CIRCLE_LASSO
                        autoLocked = false
                    },
                )
                CameraCircleIconButton(
                    icon = Icons.Rounded.Refresh,
                    contentDescription = if (cropMode == CropShapeMode.QUAD_RECTANGLE) "Reset" else "Resize circle",
                    onClick = { resetSelection() },
                )
            }

            // Portrait Bottom Shutter Bar
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .background(Color(0x8809090B))
                    .navigationBarsPadding()
                    .padding(top = 14.dp, bottom = 20.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                CameraShutterButton(
                    size = 68.dp,
                    isScanning = isScanning,
                    onClick = { triggerCapture() },
                )
                Text(
                    text = if (isScanning) {
                        "Analyzing capture…"
                    } else if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
                        "Tap shutter · Drag corners to adjust"
                    } else {
                        "Tap shutter · Drag circle to aim"
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = Color(0xFFD4D4D8),
                )
            }
        }
    }
}

@Composable
private fun CameraCircleIconButton(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
) {
    Surface(
        modifier = Modifier
            .size(44.dp)
            .clip(CircleShape)
            .clickable(onClick = onClick),
        shape = CircleShape,
        color = Color(0xAA111113),
        border = BorderStroke(1.dp, Color(0x33FFFFFF)),
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = Color.White,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}

@Composable
private fun CameraShutterButton(
    size: Dp,
    isScanning: Boolean,
    onClick: () -> Unit,
) {
    Box(
        modifier = Modifier
            .size(size)
            .clip(CircleShape)
            .border(width = 3.dp, color = Color.White, shape = CircleShape)
            .clickable(enabled = !isScanning, onClick = onClick)
            .padding(5.dp),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .clip(CircleShape)
                .background(if (isScanning) Color(0xCCF4F4F5) else Color.White),
            contentAlignment = Alignment.Center,
        ) {
            if (isScanning) {
                CircularProgressIndicator(
                    strokeWidth = 2.5.dp,
                    color = Color(0xFF09090B),
                    modifier = Modifier.size(24.dp),
                )
            }
        }
    }
}

@Composable
private fun CameraModeGlassPill(
    cropMode: CropShapeMode,
    autoTrack: Boolean,
    autoLocked: Boolean,
    compactHeight: Dp,
    onToggleAuto: () -> Unit,
    onSelectQuad: () -> Unit,
    onSelectCircle: () -> Unit,
) {
    val isQuad = cropMode == CropShapeMode.QUAD_RECTANGLE
    val autoOn = isQuad && autoTrack

    Surface(
        shape = CircleShape,
        color = Color(0xB8111113),
        border = BorderStroke(1.dp, Color(0x33FFFFFF)),
    ) {
        Row(
            modifier = Modifier
                .height(compactHeight)
                .padding(horizontal = 3.dp, vertical = 3.dp),
            horizontalArrangement = Arrangement.spacedBy(2.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            // Auto pill segment
            val autoBg = when {
                autoOn && autoLocked -> ImaCheckPalette.SwitchActiveGreen
                autoOn -> Color(0xFFF4F4F5)
                else -> Color.Transparent
            }
            val autoInk = when {
                autoOn && autoLocked -> Color.White
                autoOn -> Color(0xFF09090B)
                else -> Color(0xFFD4D4D8)
            }
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(autoBg)
                    .clickable(onClick = onToggleAuto)
                    .padding(horizontal = 11.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Auto",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = if (autoOn) FontWeight.Bold else FontWeight.Medium,
                    color = autoInk,
                    maxLines = 1,
                )
            }

            // Subtle divider dot
            Box(
                modifier = Modifier
                    .padding(horizontal = 2.dp)
                    .size(3.dp)
                    .clip(CircleShape)
                    .background(Color(0x55FFFFFF)),
            )

            // Quad segment
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(if (isQuad) Color(0xFFF4F4F5) else Color.Transparent)
                    .clickable(onClick = onSelectQuad)
                    .padding(horizontal = 11.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Quad",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = if (isQuad) FontWeight.Bold else FontWeight.Medium,
                    color = if (isQuad) Color(0xFF09090B) else Color(0xFFD4D4D8),
                    maxLines = 1,
                )
            }

            // Circle segment
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(if (!isQuad) Color(0xFFF4F4F5) else Color.Transparent)
                    .clickable(onClick = onSelectCircle)
                    .padding(horizontal = 11.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Circle",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = if (!isQuad) FontWeight.Bold else FontWeight.Medium,
                    color = if (!isQuad) Color(0xFF09090B) else Color(0xFFD4D4D8),
                    maxLines = 1,
                )
            }
        }
    }
}

private data class UprightLumaFrame(
    val luma: ByteArray,
    val width: Int,
    val height: Int,
    val sensorUprightW: Int,
    val sensorUprightH: Int,
)

/**
 * Downsamples the CameraX `ImageAnalysis` Y-plane directly into an upright grayscale buffer
 * with `rotationDegrees` applied on-the-fly — zero JPEG decode, zero Bitmap allocation.
 */
private fun extractUprightLumaFromImageProxy(
    proxy: ImageProxy,
    targetLongSide: Int = 128,
): UprightLumaFrame? {
    val yPlane = proxy.planes.firstOrNull() ?: return null
    val srcW = proxy.width
    val srcH = proxy.height
    if (srcW <= 0 || srcH <= 0) return null

    val rotation = ((proxy.imageInfo.rotationDegrees % 360) + 360) % 360
    val swapped = rotation == 90 || rotation == 270
    val uprightSensorW = if (swapped) srcH else srcW
    val uprightSensorH = if (swapped) srcW else srcH

    val scale = targetLongSide.toFloat() / maxOf(uprightSensorW, uprightSensorH).toFloat()
    val outW = (uprightSensorW * scale).toInt().coerceAtLeast(32)
    val outH = (uprightSensorH * scale).toInt().coerceAtLeast(32)

    val buf = yPlane.buffer
    val rowStride = yPlane.rowStride
    val pixelStride = yPlane.pixelStride
    val limit = buf.limit()
    val out = ByteArray(outW * outH)

    for (dy in 0 until outH) {
        val uy = ((dy + 0.5f) * uprightSensorH / outH).toInt().coerceIn(0, uprightSensorH - 1)
        val outRow = dy * outW
        for (dx in 0 until outW) {
            val ux = ((dx + 0.5f) * uprightSensorW / outW).toInt().coerceIn(0, uprightSensorW - 1)
            val sx: Int
            val sy: Int
            when (rotation) {
                90 -> {
                    sx = uy
                    sy = srcH - 1 - ux
                }
                180 -> {
                    sx = srcW - 1 - ux
                    sy = srcH - 1 - uy
                }
                270 -> {
                    sx = srcW - 1 - uy
                    sy = ux
                }
                else -> {
                    sx = ux
                    sy = uy
                }
            }
            val srcIdx = sy * rowStride + sx * pixelStride
            out[outRow + dx] = if (srcIdx in 0 until limit) buf.get(srcIdx) else 0
        }
    }

    return UprightLumaFrame(
        luma = out,
        width = outW,
        height = outH,
        sensorUprightW = uprightSensorW,
        sensorUprightH = uprightSensorH,
    )
}

private fun imageProxyToBitmap(proxy: ImageProxy): Bitmap? {
    val buffer = proxy.planes.firstOrNull()?.buffer ?: return null
    val bytes = ByteArray(buffer.remaining())
    buffer.get(bytes)
    val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return null
    val rotation = proxy.imageInfo.rotationDegrees
    return if (rotation != 0) {
        BitmapOrientationHelper.rotateBitmap(decoded, rotation)
    } else {
        BitmapOrientationHelper.applyExifOrientation(bytes, decoded)
    }
}
