package io.imacheck.android.camera

import androidx.compose.ui.geometry.Offset
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class NormPoint(val x: Float, val y: Float) {
    fun toOffset(): Offset = Offset(x, y)
}

data class DetectedQuad(
    val topLeft: NormPoint,
    val topRight: NormPoint,
    val bottomRight: NormPoint,
    val bottomLeft: NormPoint,
    val confidence: Float,
) {
    fun asList(): List<NormPoint> = listOf(topLeft, topRight, bottomRight, bottomLeft)
}

data class QuadSmoothState(
    val quad: DetectedQuad?,
    val isLocked: Boolean,
)

/**
 * Pure-Kotlin real-time luminance quadrilateral detector (zero OpenCV / zero Android deps):
 * - Runs on a downsampled upright grayscale Y-plane (`~96×128`).
 * - Computes Sobel Gx/Gy edge energy + adaptive thresholding.
 * - Combines directional edge-projection peak search with 2-pass trimmed linear line fitting
 *   and 4-line algebraic intersection to detect both axis-aligned AND tilted perspective quads
 *   (screens, posters, artwork, documents) while rejecting blank walls and tiny noise.
 */
object AutoRectDetector {

    const val MIN_AREA_RATIO = 0.12f
    const val MAX_AREA_RATIO = 0.94f
    const val MIN_CONFIDENCE = 0.42f

    /**
     * Exact inverse of `PerspectiveWarpProcessor.mapViewportNormToBitmapNorm` for `FILL_CENTER`:
     * maps upright sensor-normalized `(0..1, 0..1)` coordinates onto the visible `PreviewView`
     * viewport `(0..1, 0..1)` so the drawn overlay aligns pixel-accurately with the live preview.
     */
    fun mapBitmapNormToViewportNorm(
        pt: NormPoint,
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

        val vx = ((pt.x * scaledW) - offsetX) / vw
        val vy = ((pt.y * scaledH) - offsetY) / vh
        return Offset(vx.coerceIn(0.01f, 0.99f), vy.coerceIn(0.01f, 0.99f))
    }

    /**
     * Detects the dominant rectangular / perspective-quad subject in an upright grayscale
     * luminance buffer (`luma.size >= width * height`, unsigned bytes `0..255`).
     * Returns `null` on blank walls, low-contrast scenes, or when no valid quad is found.
     */
    fun detectQuad(luma: ByteArray, width: Int, height: Int): DetectedQuad? {
        if (width < 24 || height < 24 || luma.size < width * height) return null

        val size = width * height
        val gx = FloatArray(size)
        val gy = FloatArray(size)
        val mag = FloatArray(size)

        var magSum = 0.0
        var magSqSum = 0.0
        var maxMag = 0f
        var interiorCount = 0

        for (y in 1 until height - 1) {
            val row = y * width
            val prev = row - width
            val next = row + width
            for (x in 1 until width - 1) {
                val tl = luma[prev + x - 1].toInt() and 0xFF
                val tc = luma[prev + x].toInt() and 0xFF
                val tr = luma[prev + x + 1].toInt() and 0xFF
                val ml = luma[row + x - 1].toInt() and 0xFF
                val mr = luma[row + x + 1].toInt() and 0xFF
                val bl = luma[next + x - 1].toInt() and 0xFF
                val bc = luma[next + x].toInt() and 0xFF
                val br = luma[next + x + 1].toInt() and 0xFF

                val dx = (-tl + tr - 2 * ml + 2 * mr - bl + br).toFloat()
                val dy = (-tl - 2 * tc - tr + bl + 2 * bc + br).toFloat()
                val m = abs(dx) + abs(dy)
                val idx = row + x
                gx[idx] = dx
                gy[idx] = dy
                mag[idx] = m
                if (m > maxMag) maxMag = m
                magSum += m
                magSqSum += m * m
                interiorCount++
            }
        }

        // Reject uniform / very low contrast frames (blank walls, dark pocket, etc.)
        if (interiorCount == 0 || maxMag < 55f) return null
        val meanMag = (magSum / interiorCount).toFloat()
        val variance = max(0.0, (magSqSum / interiorCount) - (meanMag * meanMag))
        val stdMag = sqrt(variance).toFloat()
        if (stdMag < 10f) return null

        val edgeThresh = max(48f, meanMag + 1.1f * stdMag)

        // Build directional edge projections (smoothed to handle tilted edges gracefully)
        val colRaw = FloatArray(width)
        val rowRaw = FloatArray(height)
        for (y in 2 until height - 2) {
            val row = y * width
            for (x in 2 until width - 2) {
                val idx = row + x
                val ax = abs(gx[idx])
                val ay = abs(gy[idx])
                if (mag[idx] >= edgeThresh) {
                    if (ax >= ay * 0.55f) colRaw[x] += ax
                    if (ay >= ax * 0.55f) rowRaw[y] += ay
                }
            }
        }

        val colSmooth = smooth1D(colRaw, radius = 2)
        val rowSmooth = smooth1D(rowRaw, radius = 2)

        // Gather candidate edge positions for left, right, top, bottom
        val leftCandidates = findPeakIndices(colSmooth, start = 2, end = (width * 0.48f).toInt(), maxPeaks = 4)
        val rightCandidates = findPeakIndices(colSmooth, start = (width * 0.52f).toInt(), end = width - 3, maxPeaks = 4)
        val topCandidates = findPeakIndices(rowSmooth, start = 2, end = (height * 0.48f).toInt(), maxPeaks = 4)
        val bottomCandidates = findPeakIndices(rowSmooth, start = (height * 0.52f).toInt(), end = height - 3, maxPeaks = 4)

        // Also include outermost strong-edge quantile bounds to catch steep tilted quads
        val outerBounds = findStrongEdgeEnvelope(mag, width, height, edgeThresh)
        val xLefts = (leftCandidates + listOfNotNull(outerBounds?.first)).distinct().filter { it in 2 until width - 4 }
        val xRights = (rightCandidates + listOfNotNull(outerBounds?.second)).distinct().filter { it in 4 until width - 2 }
        val yTops = (topCandidates + listOfNotNull(outerBounds?.third)).distinct().filter { it in 2 until height - 4 }
        val yBots = (bottomCandidates + listOfNotNull(outerBounds?.fourth)).distinct().filter { it in 4 until height - 2 }

        if (xLefts.isEmpty() || xRights.isEmpty() || yTops.isEmpty() || yBots.isEmpty()) return null

        // Score candidate boxes by 4-side perimeter edge continuity & contrast
        val minW = (width * 0.24f).toInt()
        val minH = (height * 0.24f).toInt()
        val frameArea = (width * height).toFloat()
        val supportThresh = edgeThresh * 0.60f

        var bestScore = -1f
        var bestBox: IntArray? = null

        for (xL in xLefts) {
            for (xR in xRights) {
                val bw = xR - xL
                if (bw < minW) continue
                for (yT in yTops) {
                    for (yB in yBots) {
                        val bh = yB - yT
                        if (bh < minH) continue
                        val areaRatio = (bw * bh).toFloat() / frameArea
                        if (areaRatio < MIN_AREA_RATIO || areaRatio > MAX_AREA_RATIO) continue

                        val topSup = segmentEdgeSupport(mag, width, height, xL, yT, xR, yT, supportThresh, band = 3)
                        val botSup = segmentEdgeSupport(mag, width, height, xL, yB, xR, yB, supportThresh, band = 3)
                        val leftSup = segmentEdgeSupport(mag, width, height, xL, yT, xL, yB, supportThresh, band = 3)
                        val rightSup = segmentEdgeSupport(mag, width, height, xR, yT, xR, yB, supportThresh, band = 3)

                        val minSide = min(min(topSup, botSup), min(leftSup, rightSup))
                        val meanSide = (topSup + botSup + leftSup + rightSup) / 4f
                        if (minSide < 0.28f || meanSide < 0.44f) continue

                        // Slight preference for coherent larger outer frames over tiny interior boxes
                        val score = meanSide * 0.70f + minSide * 0.25f + areaRatio * 0.05f
                        if (score > bestScore) {
                            bestScore = score
                            bestBox = intArrayOf(xL, yT, xR, yB)
                        }
                    }
                }
            }
        }

        val box = bestBox ?: return null
        val xL = box[0]
        val yT = box[1]
        val xR = box[2]
        val yB = box[3]

        // Refine each of the 4 sides with 2-pass trimmed linear line-fit for tilted perspective quads
        val bandY = max(4, (yB - yT) / 6).coerceAtMost(14)
        val bandX = max(4, (xR - xL) / 6).coerceAtMost(14)
        val padX = max(2, (xR - xL) / 10)
        val padY = max(2, (yB - yT) / 10)

        val topLine = fitHorizontalEdgeLine(
            gy = gy,
            mag = mag,
            width = width,
            height = height,
            xStart = xL + padX,
            xEnd = xR - padX,
            yApprox = yT,
            band = bandY,
            thresh = edgeThresh * 0.60f,
        )
        val botLine = fitHorizontalEdgeLine(
            gy = gy,
            mag = mag,
            width = width,
            height = height,
            xStart = xL + padX,
            xEnd = xR - padX,
            yApprox = yB,
            band = bandY,
            thresh = edgeThresh * 0.60f,
        )
        val leftLine = fitVerticalEdgeLine(
            gx = gx,
            mag = mag,
            width = width,
            height = height,
            yStart = yT + padY,
            yEnd = yB - padY,
            xApprox = xL,
            band = bandX,
            thresh = edgeThresh * 0.60f,
        )
        val rightLine = fitVerticalEdgeLine(
            gx = gx,
            mag = mag,
            width = width,
            height = height,
            yStart = yT + padY,
            yEnd = yB - padY,
            xApprox = xR,
            band = bandX,
            thresh = edgeThresh * 0.60f,
        )

        // Intersect the 4 fitted lines -> exact 4 perspective corners
        val tl = intersectHV(topLine, leftLine) ?: return null
        val tr = intersectHV(topLine, rightLine) ?: return null
        val br = intersectHV(botLine, rightLine) ?: return null
        val bl = intersectHV(botLine, leftLine) ?: return null

        val normTl = NormPoint((tl.first / width).coerceIn(0.01f, 0.99f), (tl.second / height).coerceIn(0.01f, 0.99f))
        val normTr = NormPoint((tr.first / width).coerceIn(0.01f, 0.99f), (tr.second / height).coerceIn(0.01f, 0.99f))
        val normBr = NormPoint((br.first / width).coerceIn(0.01f, 0.99f), (br.second / height).coerceIn(0.01f, 0.99f))
        val normBl = NormPoint((bl.first / width).coerceIn(0.01f, 0.99f), (bl.second / height).coerceIn(0.01f, 0.99f))

        val quadPts = listOf(normTl, normTr, normBr, normBl)
        if (!isConvexClockwiseQuad(quadPts)) return null

        val quadArea = polygonArea(quadPts)
        if (quadArea < MIN_AREA_RATIO || quadArea > MAX_AREA_RATIO) return null

        // Re-verify final fitted quad perimeter edge support
        val finalSupport = (
            segmentEdgeSupport(mag, width, height, tl.first.toInt(), tl.second.toInt(), tr.first.toInt(), tr.second.toInt(), supportThresh, band = 2) +
                segmentEdgeSupport(mag, width, height, tr.first.toInt(), tr.second.toInt(), br.first.toInt(), br.second.toInt(), supportThresh, band = 2) +
                segmentEdgeSupport(mag, width, height, br.first.toInt(), br.second.toInt(), bl.first.toInt(), bl.second.toInt(), supportThresh, band = 2) +
                segmentEdgeSupport(mag, width, height, bl.first.toInt(), bl.second.toInt(), tl.first.toInt(), tl.second.toInt(), supportThresh, band = 2)
            ) / 4f

        val confidence = finalSupport.coerceIn(0f, 1f)
        if (confidence < MIN_CONFIDENCE) return null

        return DetectedQuad(
            topLeft = normTl,
            topRight = normTr,
            bottomRight = normBr,
            bottomLeft = normBl,
            confidence = confidence,
        )
    }

    // Horizontal line: y = slope * x + intercept
    private data class HLine(val slope: Float, val intercept: Float)

    // Vertical line: x = slope * y + intercept
    private data class VLine(val slope: Float, val intercept: Float)

    private fun fitHorizontalEdgeLine(
        gy: FloatArray,
        mag: FloatArray,
        width: Int,
        height: Int,
        xStart: Int,
        xEnd: Int,
        yApprox: Int,
        band: Int,
        thresh: Float,
    ): HLine {
        val xs = mutableListOf<Float>()
        val ys = mutableListOf<Float>()
        val yMin = (yApprox - band).coerceIn(1, height - 2)
        val yMax = (yApprox + band).coerceIn(1, height - 2)

        for (x in xStart.coerceIn(1, width - 2)..xEnd.coerceIn(1, width - 2)) {
            var bestY = -1
            var bestStrength = thresh
            for (y in yMin..yMax) {
                val idx = y * width + x
                val s = abs(gy[idx]) * 0.7f + mag[idx] * 0.3f
                if (s >= bestStrength) {
                    bestStrength = s
                    bestY = y
                }
            }
            if (bestY >= 0) {
                xs += x.toFloat()
                ys += bestY.toFloat()
            }
        }
        val (slope, intercept) = fitTrimmedLine(xs, ys, fallbackIntercept = yApprox.toFloat())
        return HLine(slope = slope.coerceIn(-0.45f, 0.45f), intercept = intercept)
    }

    private fun fitVerticalEdgeLine(
        gx: FloatArray,
        mag: FloatArray,
        width: Int,
        height: Int,
        yStart: Int,
        yEnd: Int,
        xApprox: Int,
        band: Int,
        thresh: Float,
    ): VLine {
        val ys = mutableListOf<Float>()
        val xs = mutableListOf<Float>()
        val xMin = (xApprox - band).coerceIn(1, width - 2)
        val xMax = (xApprox + band).coerceIn(1, width - 2)

        for (y in yStart.coerceIn(1, height - 2)..yEnd.coerceIn(1, height - 2)) {
            var bestX = -1
            var bestStrength = thresh
            val row = y * width
            for (x in xMin..xMax) {
                val idx = row + x
                val s = abs(gx[idx]) * 0.7f + mag[idx] * 0.3f
                if (s >= bestStrength) {
                    bestStrength = s
                    bestX = x
                }
            }
            if (bestX >= 0) {
                ys += y.toFloat()
                xs += bestX.toFloat()
            }
        }
        val (slope, intercept) = fitTrimmedLine(ys, xs, fallbackIntercept = xApprox.toFloat())
        return VLine(slope = slope.coerceIn(-0.45f, 0.45f), intercept = intercept)
    }

    /**
     * 2-pass trimmed ordinary least squares (`dep = slope * indep + intercept`) that drops
     * the worst 25% residual outliers before the final fit.
     */
    private fun fitTrimmedLine(
        indep: List<Float>,
        dep: List<Float>,
        fallbackIntercept: Float,
    ): Pair<Float, Float> {
        if (indep.size < 4) return 0f to fallbackIntercept
        val (m1, b1) = ols(indep, dep) ?: return 0f to fallbackIntercept
        val residuals = indep.indices.map { i -> i to abs(dep[i] - (m1 * indep[i] + b1)) }
            .sortedBy { it.second }
        val keepCount = max(4, (residuals.size * 3) / 4)
        val inlierX = ArrayList<Float>(keepCount)
        val inlierY = ArrayList<Float>(keepCount)
        for (k in 0 until keepCount) {
            val idx = residuals[k].first
            inlierX += indep[idx]
            inlierY += dep[idx]
        }
        return ols(inlierX, inlierY) ?: (m1 to b1)
    }

    private fun ols(xs: List<Float>, ys: List<Float>): Pair<Float, Float>? {
        val n = xs.size
        if (n < 2) return null
        var sumX = 0.0
        var sumY = 0.0
        for (i in 0 until n) {
            sumX += xs[i]
            sumY += ys[i]
        }
        val meanX = sumX / n
        val meanY = sumY / n
        var num = 0.0
        var den = 0.0
        for (i in 0 until n) {
            val dx = xs[i] - meanX
            num += dx * (ys[i] - meanY)
            den += dx * dx
        }
        if (den < 1e-4) return 0f to meanY.toFloat()
        val m = (num / den).toFloat()
        val b = (meanY - m * meanX).toFloat()
        return m to b
    }

    // Solve y = mh * x + bh and x = mv * y + bv
    private fun intersectHV(hLine: HLine, vLine: VLine): Pair<Float, Float>? {
        val det = 1f - (hLine.slope * vLine.slope)
        if (abs(det) < 1e-3f) return null
        val y = (hLine.slope * vLine.intercept + hLine.intercept) / det
        val x = vLine.slope * y + vLine.intercept
        if (!x.isFinite() || !y.isFinite()) return null
        return x to y
    }

    private fun smooth1D(arr: FloatArray, radius: Int): FloatArray {
        val out = FloatArray(arr.size)
        for (i in arr.indices) {
            val lo = (i - radius).coerceAtLeast(0)
            val hi = (i + radius).coerceAtMost(arr.lastIndex)
            var sum = 0f
            for (k in lo..hi) sum += arr[k]
            out[i] = sum / (hi - lo + 1)
        }
        return out
    }

    private fun findPeakIndices(arr: FloatArray, start: Int, end: Int, maxPeaks: Int): List<Int> {
        val lo = start.coerceIn(1, arr.lastIndex - 1)
        val hi = end.coerceIn(lo, arr.lastIndex - 1)
        var maxVal = 0f
        for (i in lo..hi) if (arr[i] > maxVal) maxVal = arr[i]
        if (maxVal <= 0f) return emptyList()

        val peaks = mutableListOf<Pair<Int, Float>>()
        for (i in lo..hi) {
            val v = arr[i]
            if (v >= maxVal * 0.25f && v >= arr[i - 1] && v >= arr[i + 1]) {
                peaks += i to v
            }
        }
        val selected = mutableListOf<Int>()
        for ((idx, _) in peaks.sortedByDescending { it.second }) {
            if (selected.all { abs(it - idx) >= 4 }) {
                selected += idx
                if (selected.size >= maxPeaks) break
            }
        }
        return selected
    }

    private data class IntQuadBounds(val first: Int, val second: Int, val third: Int, val fourth: Int)

    private fun findStrongEdgeEnvelope(
        mag: FloatArray,
        width: Int,
        height: Int,
        edgeThresh: Float,
    ): IntQuadBounds? {
        val xs = mutableListOf<Int>()
        val ys = mutableListOf<Int>()
        for (y in 2 until height - 2) {
            val row = y * width
            for (x in 2 until width - 2) {
                if (mag[row + x] >= edgeThresh) {
                    xs += x
                    ys += y
                }
            }
        }
        if (xs.size < 16) return null
        xs.sort()
        ys.sort()
        val loIdx = (xs.size * 0.03f).toInt().coerceIn(0, xs.lastIndex)
        val hiIdx = (xs.size * 0.97f).toInt().coerceIn(0, xs.lastIndex)
        return IntQuadBounds(xs[loIdx], xs[hiIdx], ys[loIdx], ys[hiIdx])
    }

    private fun segmentEdgeSupport(
        mag: FloatArray,
        width: Int,
        height: Int,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        thresh: Float,
        band: Int,
    ): Float {
        val steps = max(8, max(abs(x1 - x0), abs(y1 - y0)))
        var hits = 0
        val horiz = abs(x1 - x0) >= abs(y1 - y0)
        for (s in 0..steps) {
            val t = s.toFloat() / steps.toFloat()
            val px = (x0 + (x1 - x0) * t).toInt().coerceIn(1, width - 2)
            val py = (y0 + (y1 - y0) * t).toInt().coerceIn(1, height - 2)
            var found = false
            for (d in -band..band) {
                val sx = if (horiz) px else (px + d).coerceIn(1, width - 2)
                val sy = if (horiz) (py + d).coerceIn(1, height - 2) else py
                if (mag[sy * width + sx] >= thresh) {
                    found = true
                    break
                }
            }
            if (found) hits++
        }
        return hits.toFloat() / (steps + 1).toFloat()
    }

    private fun isConvexClockwiseQuad(pts: List<NormPoint>): Boolean {
        if (pts.size != 4) return false
        var positive = 0
        var negative = 0
        for (i in 0 until 4) {
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            val c = pts[(i + 2) % 4]
            val cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
            if (abs(cross) < 1e-4f) return false
            if (cross > 0f) positive++ else negative++
        }
        return positive == 4 || negative == 4
    }

    private fun polygonArea(pts: List<NormPoint>): Float {
        var sum = 0f
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            sum += (a.x * b.y) - (b.x * a.y)
        }
        return abs(sum) * 0.5f
    }
}

/**
 * Exponential moving average (`alpha = 0.28f`) + deadband (`< 0.008f`) + 3-frame lock hold
 * smoother so auto-tracked corners move fluidly with camera motion and stay rock-steady
 * when the user holds still.
 */
class QuadSmoother(
    private val alpha: Float = 0.28f,
    private val deadband: Float = 0.008f,
    private val holdFrames: Int = 3,
) {
    private var smoothed: DetectedQuad? = null
    private var missedFrames: Int = 0

    fun reset() {
        smoothed = null
        missedFrames = 0
    }

    fun update(detected: DetectedQuad?): QuadSmoothState {
        if (detected == null) {
            missedFrames++
            val current = smoothed
            return if (current != null && missedFrames <= holdFrames) {
                QuadSmoothState(quad = current, isLocked = true)
            } else {
                smoothed = null
                QuadSmoothState(quad = null, isLocked = false)
            }
        }

        missedFrames = 0
        val prev = smoothed
        if (prev == null) {
            smoothed = detected
            return QuadSmoothState(quad = detected, isLocked = true)
        }

        val next = DetectedQuad(
            topLeft = smoothPoint(prev.topLeft, detected.topLeft),
            topRight = smoothPoint(prev.topRight, detected.topRight),
            bottomRight = smoothPoint(prev.bottomRight, detected.bottomRight),
            bottomLeft = smoothPoint(prev.bottomLeft, detected.bottomLeft),
            confidence = prev.confidence + alpha * (detected.confidence - prev.confidence),
        )
        smoothed = next
        return QuadSmoothState(quad = next, isLocked = true)
    }

    private fun smoothPoint(cur: NormPoint, target: NormPoint): NormPoint {
        val dist = hypot(target.x - cur.x, target.y - cur.y)
        if (dist < deadband) return cur
        return NormPoint(
            x = cur.x + alpha * (target.x - cur.x),
            y = cur.y + alpha * (target.y - cur.y),
        )
    }
}
