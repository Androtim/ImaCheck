package io.imacheck.android.camera

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.RectF
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.ProvenanceReport
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.ui.theme.ImaCheckPalette
import io.imacheck.android.ui.theme.imaCheckFilterChipBorder
import io.imacheck.android.ui.theme.imaCheckFilterChipColors
import kotlinx.coroutines.launch
import kotlin.math.hypot

enum class CropShapeMode {
    QUAD_RECTANGLE,
    CIRCLE_LASSO,
}

/**
 * Perspective warp and circular crop utility for CameraX captures of screens or printed photos.
 */
object PerspectiveWarpProcessor {
    fun warpQuad(source: Bitmap, normalizedCorners: List<Offset>): Bitmap {
        if (normalizedCorners.size != 4) return source
        val w = source.width.toFloat()
        val h = source.height.toFloat()
        val outW = 512
        val outH = 512

        val srcPts = floatArrayOf(
            normalizedCorners[0].x * w, normalizedCorners[0].y * h,
            normalizedCorners[1].x * w, normalizedCorners[1].y * h,
            normalizedCorners[2].x * w, normalizedCorners[2].y * h,
            normalizedCorners[3].x * w, normalizedCorners[3].y * h,
        )
        val dstPts = floatArrayOf(
            0f, 0f,
            outW.toFloat(), 0f,
            outW.toFloat(), outH.toFloat(),
            0f, outH.toFloat(),
        )

        val matrix = Matrix().apply {
            setPolyToPoly(srcPts, 0, dstPts, 0, 4)
        }
        val warped = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(warped)
        canvas.drawBitmap(source, matrix, android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG))
        return warped
    }

    fun cropCircleBounds(source: Bitmap, centerNorm: Offset, radiusNorm: Float): Bitmap {
        val w = source.width
        val h = source.height
        val cx = (centerNorm.x * w).toInt()
        val cy = (centerNorm.y * h).toInt()
        val r = (radiusNorm * minOf(w, h)).toInt().coerceAtLeast(32)
        val rect = RectF(
            (cx - r).coerceIn(0, w - 1).toFloat(),
            (cy - r).coerceIn(0, h - 1).toFloat(),
            (cx + r).coerceIn(1, w).toFloat(),
            (cy + r).coerceIn(1, h).toFloat(),
        )
        return Bitmap.createBitmap(
            source,
            rect.left.toInt(),
            rect.top.toInt(),
            rect.width().toInt().coerceAtLeast(1),
            rect.height().toInt().coerceAtLeast(1),
        )
    }
}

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

    var cropMode by remember { mutableStateOf(CropShapeMode.QUAD_RECTANGLE) }
    var viewSize by remember { mutableStateOf(IntSize(1, 1)) }
    var isScanning by remember { mutableStateOf(false) }

    val corners = remember {
        mutableStateListOf(
            Offset(0.14f, 0.18f),
            Offset(0.86f, 0.18f),
            Offset(0.86f, 0.72f),
            Offset(0.14f, 0.72f),
        )
    }
    var circleCenter by remember { mutableStateOf(Offset(0.5f, 0.45f)) }
    var circleRadiusNorm by remember { mutableFloatStateOf(0.28f) }
    var activeHandleIndex by remember { mutableStateOf<Int?>(null) }

    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .build()
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (!hasCameraPermission) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(20.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant)
                    .padding(24.dp),
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text(
                        text = "Camera access needed",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Button(
                        onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                        shape = CircleShape,
                    ) {
                        Text("Allow Camera")
                    }
                    OutlinedButton(onClick = onClose, shape = CircleShape) {
                        Text("Back")
                    }
                }
            }
        } else {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(20.dp))
                    .onSizeChanged { viewSize = it },
            ) {
                AndroidView(
                    modifier = Modifier.fillMaxSize(),
                    factory = { ctx ->
                        val previewView = PreviewView(ctx)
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
                                )
                            }
                        }, ContextCompat.getMainExecutor(ctx))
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
                                        var bestDist = 72f
                                        corners.forEachIndexed { idx, c ->
                                            val d = hypot(c.x * w - start.x, c.y * h - start.y)
                                            if (d < bestDist) {
                                                bestDist = d
                                                bestIdx = idx
                                            }
                                        }
                                        activeHandleIndex = bestIdx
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
                                            (prev.x + dragAmount.x / w).coerceIn(0.04f, 0.96f),
                                            (prev.y + dragAmount.y / h).coerceIn(0.04f, 0.96f),
                                        )
                                    } else {
                                        circleCenter = Offset(
                                            (circleCenter.x + dragAmount.x / w).coerceIn(0.15f, 0.85f),
                                            (circleCenter.y + dragAmount.y / h).coerceIn(0.15f, 0.85f),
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
                        drawPath(path, color = ImaCheckPalette.ViewfinderLine, style = Stroke(width = 3.5f))
                        pts.forEach { pt ->
                            drawCircle(color = ImaCheckPalette.ViewfinderHandleFill, radius = 16f, center = pt)
                            drawCircle(color = ImaCheckPalette.ViewfinderLine, radius = 10f, center = pt)
                            drawCircle(color = ImaCheckPalette.ViewfinderAccent, radius = 3.5f, center = pt)
                        }
                    } else {
                        val c = Offset(circleCenter.x * size.width, circleCenter.y * size.height)
                        val r = circleRadiusNorm * minOf(size.width, size.height)
                        drawCircle(color = ImaCheckPalette.ViewfinderLine, radius = r, center = c, style = Stroke(width = 3.5f))
                        drawCircle(color = ImaCheckPalette.ViewfinderAccent, radius = 6f, center = c)
                    }
                }

                Row(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .padding(top = 12.dp)
                        .background(Color.Black.copy(alpha = 0.65f), CircleShape)
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    val quadSelected = cropMode == CropShapeMode.QUAD_RECTANGLE
                    val circleSelected = cropMode == CropShapeMode.CIRCLE_LASSO
                    FilterChip(
                        selected = quadSelected,
                        onClick = { cropMode = CropShapeMode.QUAD_RECTANGLE },
                        label = { Text("Quad") },
                        leadingIcon = if (quadSelected) {
                            { Icon(Icons.Rounded.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                        } else null,
                        colors = imaCheckFilterChipColors(darkTheme = true),
                        border = imaCheckFilterChipBorder(selected = quadSelected, darkTheme = true),
                        shape = CircleShape,
                    )
                    FilterChip(
                        selected = circleSelected,
                        onClick = { cropMode = CropShapeMode.CIRCLE_LASSO },
                        label = { Text("Circle") },
                        leadingIcon = if (circleSelected) {
                            { Icon(Icons.Rounded.Check, contentDescription = null, modifier = Modifier.size(16.dp)) }
                        } else null,
                        colors = imaCheckFilterChipColors(darkTheme = true),
                        border = imaCheckFilterChipBorder(selected = circleSelected, darkTheme = true),
                        shape = CircleShape,
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                OutlinedButton(
                    onClick = onClose,
                    shape = CircleShape,
                    modifier = Modifier.height(48.dp),
                ) {
                    Text("Back")
                }

                Button(
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp),
                    shape = CircleShape,
                    enabled = !isScanning,
                    onClick = {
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
                                                PerspectiveWarpProcessor.warpQuad(bmp, corners.toList())
                                            } else {
                                                PerspectiveWarpProcessor.cropCircleBounds(bmp, circleCenter, circleRadiusNorm)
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
                    },
                ) {
                    Text(if (isScanning) "Checking…" else "Capture")
                }

                FilledTonalButton(
                    shape = CircleShape,
                    modifier = Modifier.height(48.dp),
                    onClick = {
                        if (cropMode == CropShapeMode.QUAD_RECTANGLE) {
                            corners[0] = Offset(0.14f, 0.18f)
                            corners[1] = Offset(0.86f, 0.18f)
                            corners[2] = Offset(0.86f, 0.72f)
                            corners[3] = Offset(0.14f, 0.72f)
                        } else {
                            circleRadiusNorm = if (circleRadiusNorm > 0.32f) 0.18f else circleRadiusNorm + 0.08f
                        }
                    },
                ) {
                    Text(if (cropMode == CropShapeMode.QUAD_RECTANGLE) "Reset" else "Size")
                }
            }
        }
    }
}

private fun imageProxyToBitmap(proxy: ImageProxy): Bitmap? {
    val buffer = proxy.planes.firstOrNull()?.buffer ?: return null
    val bytes = ByteArray(buffer.remaining())
    buffer.get(bytes)
    return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
}
