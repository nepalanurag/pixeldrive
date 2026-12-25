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
