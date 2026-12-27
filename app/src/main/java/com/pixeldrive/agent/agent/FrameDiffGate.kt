package com.pixeldrive.agent.agent

import com.pixeldrive.agent.nativecore.NativeCore

enum class GateResult { CHANGED, UNCHANGED, SETTLED }

/**
 * EdgeTPU-class frame-diff settle gate. An INT8 luma comparison at 1-5 ms
 * (with NEON-accelerated MAE telemetry via [NativeCore.frameDiffMae]):
 * frames that differ from the previous frame are CHANGED; a screen that stays
 * still for [settleFrames] checks is SETTLED and ready for the VLM.
 */
class FrameDiffGate(
    private val pixelThreshold: Int = 24,
    private val minChangedFraction: Double = 0.003,
    private val settleFrames: Int = 2,
) {
    private var previous: ByteArray? = null
    private var stableCount = 0
    var lastChangedFraction: Double = 1.0
        private set
    var lastMae: Float = 255f
        private set

    fun reset() {
        previous = null
        stableCount = 0
        lastChangedFraction = 1.0
        lastMae = 255f
    }

    fun submit(gray: ByteArray): GateResult {
        require(gray.isNotEmpty()) { "empty frame" }
        val prev = previous
        if (prev == null || prev.size != gray.size) {
            previous = gray.copyOf()
            stableCount = 0
            lastChangedFraction = 1.0
            lastMae = 255f
            return GateResult.CHANGED
        }
        lastMae = NativeCore.frameDiffMae(prev, gray)
        var changed = 0
        for (i in gray.indices) {
            val d = (gray[i].toInt() and 0xff) - (prev[i].toInt() and 0xff)
            if (d >= pixelThreshold || d <= -pixelThreshold) changed++
        }
        val fraction = changed.toDouble() / gray.size
        lastChangedFraction = fraction
        if (fraction >= minChangedFraction) {
            previous = gray.copyOf()
            stableCount = 0
            return GateResult.CHANGED
        }
        stableCount++
        return if (stableCount >= settleFrames) GateResult.SETTLED else GateResult.UNCHANGED
    }

    companion object {
        /** Pure ARGB -> luma downscale. Grid size must be at least 1x1. */
        fun grayFromArgb(pixels: IntArray, width: Int, height: Int, gridW: Int, gridH: Int): ByteArray {
            require(width > 0 && height > 0 && gridW > 0 && gridH > 0)
            require(pixels.size >= width * height)
            val out = ByteArray(gridW * gridH)
            for (gy in 0 until gridH) {
                val y0 = gy * height / gridH
                val y1 = maxOf(y0 + 1, (gy + 1) * height / gridH)
                for (gx in 0 until gridW) {
                    val x0 = gx * width / gridW
                    val x1 = maxOf(x0 + 1, (gx + 1) * width / gridW)
                    var sum = 0L
                    var count = 0
                    for (y in y0 until minOf(y1, height)) {
                        val row = y * width
                        for (x in x0 until minOf(x1, width)) {
                            val c = pixels[row + x]
                            val r = (c shr 16) and 0xff
                            val g = (c shr 8) and 0xff
                            val b = c and 0xff
                            sum += (299 * r + 587 * g + 114 * b) / 1000
                            count++
                        }
                    }
                    out[gy * gridW + gx] = if (count == 0) 0 else (sum / count).toByte()
                }
            }
            return out
        }
    }
}

/**
 * Pure-JVM AccessibilityService.takeScreenshot() cooldown & FLAG_SECURE manager.
 * - Enforces >= 1,050 ms minimum interval (or platform interval when higher).
 * - On ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT (3), reuses cached capture if < 1,500 ms old.
 * - On ERROR_TAKE_SCREENSHOT_SECURE_WINDOW (6), caches package for 60 s and skips all captures on it.
 */
class ScreenshotCapturePolicy(
    private val minIntervalMs: Long = DEFAULT_MIN_INTERVAL_MS,
    private val maxCacheReuseAgeMs: Long = DEFAULT_CACHE_REUSE_AGE_MS,
    private val secureBlacklistMs: Long = DEFAULT_SECURE_BLACKLIST_MS,
) {
    private var lastCaptureAtMs: Long = Long.MIN_VALUE
    private val secureUntilByPackage = mutableMapOf<String, Long>()

    fun isPackageSecureBlocked(packageName: String?, nowMs: Long): Boolean {
        val pkg = packageName?.trim()?.lowercase().orEmpty()
        if (pkg.isEmpty()) return false
        val until = secureUntilByPackage[pkg] ?: return false
        if (nowMs >= until) {
            secureUntilByPackage.remove(pkg)
            return false
        }
        return true
    }

    fun canCapture(packageName: String?, nowMs: Long): Boolean {
        if (isPackageSecureBlocked(packageName, nowMs)) return false
        return lastCaptureAtMs == Long.MIN_VALUE || (nowMs - lastCaptureAtMs) >= minIntervalMs
    }

    fun canReuseCached(nowMs: Long): Boolean =
        lastCaptureAtMs != Long.MIN_VALUE && (nowMs - lastCaptureAtMs) < maxCacheReuseAgeMs

    fun recordSuccess(nowMs: Long) {
        lastCaptureAtMs = nowMs
    }

    /** Returns true if cached capture should be reused (for INTERVAL_TIME_SHORT). */
    fun recordError(packageName: String?, errorCode: Int, nowMs: Long): Boolean = when (errorCode) {
        ERROR_INTERVAL_TIME_SHORT -> canReuseCached(nowMs)
        ERROR_SECURE_WINDOW -> {
            val pkg = packageName?.trim()?.lowercase().orEmpty()
            if (pkg.isNotEmpty()) secureUntilByPackage[pkg] = nowMs + secureBlacklistMs
            false
        }
        else -> false
    }

    companion object {
        const val DEFAULT_MIN_INTERVAL_MS = 1_050L
        const val DEFAULT_CACHE_REUSE_AGE_MS = 1_500L
        const val DEFAULT_SECURE_BLACKLIST_MS = 60_000L
        const val ERROR_INTERVAL_TIME_SHORT = 3
        const val ERROR_SECURE_WINDOW = 6
    }
}

/**
 * Pure-JVM selector for scoped unlabeled-node auto-cropping:
 * picks at most [MAX_CROPS] (6) unlabeled clickable nodes, skipping media containers > 45% screen height.
 */
object UnlabeledCropSelector {
    const val MAX_CROPS = 6
    const val MAX_HEIGHT_FRACTION = 0.45f

    data class NodeRect(
        val index: Int,
        val isClickable: Boolean,
        val label: String,
        val left: Int,
        val top: Int,
        val right: Int,
        val bottom: Int,
    )

    fun select(nodes: List<NodeRect>, screenHeight: Int): List<NodeRect> {
        if (screenHeight <= 0) return emptyList()
        val maxH = (screenHeight * MAX_HEIGHT_FRACTION).toInt()
        return nodes
            .asSequence()
            .filter { it.isClickable && it.label.isBlank() }
            .filter { it.right > it.left && it.bottom > it.top }
            .filter { (it.bottom - it.top) <= maxH }
            .take(MAX_CROPS)
            .toList()
    }
}
