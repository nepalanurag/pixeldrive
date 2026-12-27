package com.pixeldrive.agent.agent

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlin.coroutines.resume
import kotlin.math.abs

/** Pixel crop rectangle in source bitmap coordinates (exclusive right/bottom). */
data class CropBounds(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val width: Int get() = (right - left).coerceAtLeast(0)
    val height: Int get() = (bottom - top).coerceAtLeast(0)
}

/**
 * Pure-JVM detector for uniform low-variance dark or solid letterbox/pillarbox bars
 * (e.g. Google Maps photo viewer, Google Photos, Instagram/X full-screen media).
 */
object LetterboxCropper {
    const val DEFAULT_MIN_BAR_FRACTION = 0.12f
    const val DEFAULT_MAX_VARIANCE = 18.0
    const val DEFAULT_COLOR_TOLERANCE = 18.0

    fun detectContentBounds(
        pixels: IntArray,
        width: Int,
        height: Int,
        minBarFraction: Float = DEFAULT_MIN_BAR_FRACTION,
        maxVariance: Double = DEFAULT_MAX_VARIANCE,
        colorTolerance: Double = DEFAULT_COLOR_TOLERANCE,
    ): CropBounds {
        if (width <= 8 || height <= 8 || pixels.size < width * height) {
            return CropBounds(0, 0, width.coerceAtLeast(0), height.coerceAtLeast(0))
        }
        val rowStep = (width / 64).coerceAtLeast(1)
        val colStep = (height / 64).coerceAtLeast(1)

        fun rowStats(y: Int): Pair<Double, Double> {
            val base = y * width
            var sum = 0.0
            var sumSq = 0.0
            var count = 0
            var x = 0
            while (x < width) {
                val c = pixels[base + x]
                val luma = ((c ushr 16) and 0xFF) * 0.299 +
                    ((c ushr 8) and 0xFF) * 0.587 +
                    (c and 0xFF) * 0.114
                sum += luma
                sumSq += luma * luma
                count++
                x += rowStep
            }
            val mean = sum / count
            val variance = (sumSq / count - mean * mean).coerceAtLeast(0.0)
            return mean to variance
        }

        fun colStats(x: Int): Pair<Double, Double> {
            var sum = 0.0
            var sumSq = 0.0
            var count = 0
            var y = 0
            while (y < height) {
                val c = pixels[y * width + x]
                val luma = ((c ushr 16) and 0xFF) * 0.299 +
                    ((c ushr 8) and 0xFF) * 0.587 +
                    (c and 0xFF) * 0.114
                sum += luma
                sumSq += luma * luma
                count++
                y += colStep
            }
            val mean = sum / count
            val variance = (sumSq / count - mean * mean).coerceAtLeast(0.0)
            return mean to variance
        }

        val topEdgeMean = rowStats(0).first
        var top = 0
        while (top < height) {
            val (mean, variance) = rowStats(top)
            if (variance <= maxVariance && abs(mean - topEdgeMean) <= colorTolerance) top++ else break
        }
        val botEdgeMean = rowStats(height - 1).first
        var botBar = 0
        while (botBar < height - top) {
            val (mean, variance) = rowStats(height - 1 - botBar)
            if (variance <= maxVariance && abs(mean - botEdgeMean) <= colorTolerance) botBar++ else break
        }

        val minHBar = (height * minBarFraction).toInt()
        val cropTop = if (top >= minHBar) top else 0
        val cropBottom = if (botBar >= minHBar) height - botBar else height
        val (finalTop, finalBottom) = if (cropBottom - cropTop >= height / 4) cropTop to cropBottom else 0 to height

        val leftEdgeMean = colStats(0).first
        var left = 0
        while (left < width) {
            val (mean, variance) = colStats(left)
            if (variance <= maxVariance && abs(mean - leftEdgeMean) <= colorTolerance) left++ else break
        }
        val rightEdgeMean = colStats(width - 1).first
        var rightBar = 0
        while (rightBar < width - left) {
            val (mean, variance) = colStats(width - 1 - rightBar)
            if (variance <= maxVariance && abs(mean - rightEdgeMean) <= colorTolerance) rightBar++ else break
        }

        val minWBar = (width * minBarFraction).toInt()
        val cropLeft = if (left >= minWBar) left else 0
        val cropRight = if (rightBar >= minWBar) width - rightBar else width
        val (finalLeft, finalRight) = if (cropRight - cropLeft >= width / 4) cropLeft to cropRight else 0 to width

        return CropBounds(finalLeft, finalTop, finalRight, finalBottom)
    }

    /** Crops uniform letterbox/pillarbox bars from [src]. Returns [src] untouched if no bar > 12%. */
    fun cropBitmap(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        if (w <= 8 || h <= 8) return src
        // Sample at ~1/4 resolution for fast bar detection (<3 ms), then scale bounds back.
        val sampleLong = 256
        val longEdge = maxOf(w, h)
        val scale = if (longEdge > sampleLong) sampleLong.toFloat() / longEdge else 1f
        val sw = (w * scale).toInt().coerceAtLeast(1)
        val sh = (h * scale).toInt().coerceAtLeast(1)
        val sample = if (scale < 1f) Bitmap.createScaledBitmap(src, sw, sh, false) else src
        val pixels = IntArray(sw * sh)
        sample.getPixels(pixels, 0, sw, 0, 0, sw, sh)
        if (sample !== src) sample.recycle()

        val sb = detectContentBounds(pixels, sw, sh)
        if (sb.left == 0 && sb.top == 0 && sb.right == sw && sb.bottom == sh) return src

        val left = (sb.left / scale).toInt().coerceIn(0, w - 1)
        val top = (sb.top / scale).toInt().coerceIn(0, h - 1)
        val right = (sb.right / scale).toInt().coerceIn(left + 1, w)
        val bottom = (sb.bottom / scale).toInt().coerceIn(top + 1, h)
        if (right - left < w / 4 || bottom - top < h / 4) return src
        return Bitmap.createBitmap(src, left, top, right - left, bottom - top)
    }
}

/** One detected OCR text line with bounding box in source pixel coordinates. */
data class OcrLineBox(
    val text: String,
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
) {
    val centerY: Int get() = (top + bottom) / 2
    val height: Int get() = (bottom - top).coerceAtLeast(1)
}

/** Pure-JVM spatial row/column grouper for dense menus, receipts, and photo overlays. */
object OcrLayoutGrouper {
    const val DEFAULT_MAX_CHARS = 1200

    fun formatGrouped(lines: List<OcrLineBox>, maxChars: Int = DEFAULT_MAX_CHARS): String {
        val clean = lines.map { it.copy(text = it.text.replace(Regex("\\s+"), " ").trim()) }
            .filter { it.text.isNotEmpty() }
        if (clean.isEmpty() || maxChars <= 0) return ""
        val sortedHeights = clean.map { it.height }.sorted()
        val medianH = sortedHeights[sortedHeights.size / 2].coerceAtLeast(8)
        val rowTolerance = (medianH * 0.55).toInt().coerceAtLeast(12)

        val rows = mutableListOf<MutableList<OcrLineBox>>()
        val rowCenterY = mutableListOf<Int>()
        for (line in clean.sortedWith(compareBy<OcrLineBox> { it.centerY }.thenBy { it.left })) {
            var placed = false
            for (i in rows.indices) {
                if (abs(line.centerY - rowCenterY[i]) <= rowTolerance) {
                    rows[i].add(line)
                    rowCenterY[i] = rows[i].map { it.centerY }.average().toInt()
                    placed = true
                    break
                }
            }
            if (!placed) {
                rows.add(mutableListOf(line))
                rowCenterY.add(line.centerY)
            }
        }

        val sb = StringBuilder()
        val colGapThreshold = (medianH * 1.4).toInt().coerceAtLeast(24)
        for (row in rows) {
            row.sortBy { it.left }
            val rowStr = buildString {
                var prevRight = -1
                for ((idx, item) in row.withIndex()) {
                    if (idx > 0) {
                        val gap = item.left - prevRight
                        append(if (gap >= colGapThreshold) " | " else " ")
                    }
                    append(item.text)
                    prevRight = item.right
                }
            }.trim()
            if (rowStr.isEmpty()) continue
            if (sb.isNotEmpty()) {
                if (sb.length + 1 + rowStr.length > maxChars) {
                    val remain = maxChars - sb.length - 1
                    if (remain > 8) sb.append('\n').append(rowStr.take(remain))
                    break
                }
                sb.append('\n')
            }
            if (rowStr.length > maxChars && sb.isEmpty()) {
                sb.append(rowStr.take(maxChars))
                break
            }
            sb.append(rowStr)
        }
        return sb.toString()
    }
}

/**
 * Bundled, 100% offline ML Kit Latin OCR engine for dense screen reading
 * (menu boards, receipts, photo viewers, fine print).
 * Lazily initialized on demand and releasable on TRIM_MEMORY_UI_HIDDEN or 60 s idle.
 */
class ScreenOcrEngine {
    companion object {
        const val IDLE_RELEASE_MS = 60_000L
    }

    private val lock = Any()
    private var recognizer: com.google.mlkit.vision.text.TextRecognizer? = null
    @Volatile private var lastUsedMs: Long = 0L

    private fun getOrCreateRecognizer(): com.google.mlkit.vision.text.TextRecognizer = synchronized(lock) {
        lastUsedMs = System.currentTimeMillis()
        recognizer ?: TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS).also {
            recognizer = it
        }
    }

    suspend fun extractText(bitmap: Bitmap, maxChars: Int = OcrLayoutGrouper.DEFAULT_MAX_CHARS): String =
        withContext(Dispatchers.Default) {
            if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return@withContext ""
            val client = getOrCreateRecognizer()
            val image = InputImage.fromBitmap(bitmap, 0)
            val boxes = suspendCancellableCoroutine<List<OcrLineBox>> { cont ->
                client.process(image)
                    .addOnSuccessListener { result ->
                        val lines = mutableListOf<OcrLineBox>()
                        for (block in result.textBlocks) {
                            for (line in block.lines) {
                                val box = line.boundingBox ?: continue
                                lines.add(
                                    OcrLineBox(
                                        text = line.text,
                                        left = box.left,
                                        top = box.top,
                                        right = box.right,
                                        bottom = box.bottom,
                                    )
                                )
                            }
                        }
                        if (cont.isActive) cont.resume(lines)
                    }
                    .addOnFailureListener {
                        if (cont.isActive) cont.resume(emptyList())
                    }
            }
            OcrLayoutGrouper.formatGrouped(boxes, maxChars)
        }

    /** Releases ML Kit client if idle for >= [IDLE_RELEASE_MS]. */
    fun maybeReleaseIdle(nowMs: Long = System.currentTimeMillis()): Boolean = synchronized(lock) {
        if (recognizer != null && lastUsedMs > 0L && nowMs - lastUsedMs >= IDLE_RELEASE_MS) {
            releaseLocked()
            true
        } else false
    }

    fun releaseClient() = synchronized(lock) { releaseLocked() }

    private fun releaseLocked() {
        val old = recognizer
        recognizer = null
        lastUsedMs = 0L
        runCatching { old?.close() }
    }

    fun close() = releaseClient()
}
