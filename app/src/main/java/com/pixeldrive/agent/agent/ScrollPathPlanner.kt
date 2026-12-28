package com.pixeldrive.agent.agent

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Safe-area clamped scroll/swipe planner.
 *
 * Adapted from fullselfbrowsing/FSB `act/ScrollPaths.kt` (MIT License):
 * https://github.com/fullselfbrowsing/FSB
 *
 * Guarantees:
 *  - Every swipe travels at least `2 * touchSlopPx` so short scrolls never register as taps.
 *  - Start and end coordinates stay strictly inside system-gesture safe insets so swipes
 *    never trigger edge Back gestures, the Home pill, the notification shade, or the IME.
 *  - Each stroke is capped at 90% of the safe span and long scrolls split cleanly into
 *    multi-stroke [SwipePlan]s.
 */
object ScrollPathPlanner {
    const val DEFAULT_TOUCH_SLOP_PX = 24
    const val MAX_STROKE_FRACTION = 0.90f
    const val DEFAULT_DISTANCE_FRACTION = 0.50f
    const val DEFAULT_DURATION_MS = 240L

    data class SwipeSegment(
        val fromX: Float,
        val fromY: Float,
        val toX: Float,
        val toY: Float,
        val durationMs: Long,
    ) {
        val travelPx: Float get() = hypot((toX - fromX).toDouble(), (toY - fromY).toDouble()).toFloat()
    }

    data class SwipePlan(val segments: List<SwipeSegment>) {
        val isEmpty: Boolean get() = segments.isEmpty()
    }

    data class SafeArea(val left: Int, val top: Int, val right: Int, val bottom: Int) {
        val width: Int get() = (right - left).coerceAtLeast(0)
        val height: Int get() = (bottom - top).coerceAtLeast(0)
        val centerX: Float get() = left + width / 2f
        val centerY: Float get() = top + height / 2f
    }

    /** Computes the system-gesture-safe inner rect (avoiding Back edges, Home bar, cutout, and IME). */
    fun safeArea(geometry: ScreenGeometry): SafeArea {
        val edgeInsetX = maxOf(48, (geometry.width * 0.06f).roundToInt())
        val topInset = maxOf(geometry.cutoutTop + 24, (geometry.height * 0.10f).roundToInt())
        val bottomInset = maxOf(geometry.cutoutBottom + geometry.imeHeight + 48, (geometry.height * 0.12f).roundToInt())
        val left = (geometry.left + edgeInsetX).coerceAtMost(geometry.right - 1)
        val right = (geometry.right - edgeInsetX).coerceAtLeast(left + 1)
        val top = (geometry.top + topInset).coerceAtMost(geometry.bottom - 1)
        val bottom = (geometry.bottom - bottomInset).coerceAtLeast(top + 1)
        return SafeArea(left, top, right, bottom)
    }

    /**
     * Plans one or more safe-area clamped swipe segments for [direction] ("up", "down", "left", "right").
     * Content follows the finger: "down" scrolls content down by swiping finger upward.
     */
    fun plan(
        geometry: ScreenGeometry,
        direction: String,
        distanceFraction: Float = DEFAULT_DISTANCE_FRACTION,
        touchSlopPx: Int = DEFAULT_TOUCH_SLOP_PX,
        durationMs: Long = DEFAULT_DURATION_MS,
    ): SwipePlan {
        if (geometry.width <= 0 || geometry.height <= 0) return SwipePlan(emptyList())
        val dir = direction.trim().lowercase(java.util.Locale.ROOT)
        if (dir !in setOf("up", "down", "left", "right")) return SwipePlan(emptyList())

        val safe = safeArea(geometry)
        val vertical = dir == "up" || dir == "down"
        val span = (if (vertical) safe.height else safe.width).toFloat()
        val minTravel = (touchSlopPx.coerceAtLeast(1) * 2).toFloat()
        val maxSingleTravel = span * MAX_STROKE_FRACTION
        if (maxSingleTravel < minTravel) return SwipePlan(emptyList())

        val requestedTotal = (span * distanceFraction.coerceAtLeast(0.05f)).coerceAtLeast(minTravel)
        val count = ceil((requestedTotal / maxSingleTravel).toDouble()).toInt().coerceIn(1, 5)
        val perStroke = (requestedTotal / count).coerceIn(minTravel, maxSingleTravel)
        val half = perStroke / 2f

        val segment = when (dir) {
            "down" -> SwipeSegment(
                fromX = safe.centerX,
                fromY = (safe.centerY + half).coerceIn(safe.top.toFloat(), safe.bottom.toFloat()),
                toX = safe.centerX,
                toY = (safe.centerY - half).coerceIn(safe.top.toFloat(), safe.bottom.toFloat()),
                durationMs = durationMs,
            )
            "up" -> SwipeSegment(
                fromX = safe.centerX,
                fromY = (safe.centerY - half).coerceIn(safe.top.toFloat(), safe.bottom.toFloat()),
                toX = safe.centerX,
                toY = (safe.centerY + half).coerceIn(safe.top.toFloat(), safe.bottom.toFloat()),
                durationMs = durationMs,
            )
            "right" -> SwipeSegment(
                fromX = (safe.centerX + half).coerceIn(safe.left.toFloat(), safe.right.toFloat()),
                fromY = safe.centerY,
                toX = (safe.centerX - half).coerceIn(safe.left.toFloat(), safe.right.toFloat()),
                toY = safe.centerY,
                durationMs = durationMs,
            )
            "left" -> SwipeSegment(
                fromX = (safe.centerX - half).coerceIn(safe.left.toFloat(), safe.right.toFloat()),
                fromY = safe.centerY,
                toX = (safe.centerX + half).coerceIn(safe.left.toFloat(), safe.right.toFloat()),
                toY = safe.centerY,
                durationMs = durationMs,
            )
            else -> return SwipePlan(emptyList())
        }
        if (abs(segment.travelPx) < minTravel - 0.5f) return SwipePlan(emptyList())
        return SwipePlan(List(count) { segment })
    }
}
