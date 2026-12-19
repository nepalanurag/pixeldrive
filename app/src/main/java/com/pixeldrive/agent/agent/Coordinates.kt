package com.pixeldrive.agent.agent

data class IntPoint(val x: Int, val y: Int)

/** Screen geometry from WindowManager.currentWindowMetrics.bounds plus rotation. */
data class ScreenGeometry(
    val left: Int = 0,
    val top: Int = 0,
    val right: Int,
    val bottom: Int,
    val rotation: Int = 0,
    val imeHeight: Int = 0,
    val cutoutTop: Int = 0,
    val cutoutBottom: Int = 0,
) {
    val width: Int get() = right - left
    val height: Int get() = bottom - top
    val isLandscape: Boolean get() = width > height
}

/**
 * All model coordinates are normalized 0..1000 against the full window bounds.
 * Portrait, landscape, display cutout and open IME states all use the same
 * bounds that came from WindowManager.currentWindowMetrics.
 */
object CoordinateMapper {
    const val SCALE = 1000

    fun toPixels(nx: Int, ny: Int, geometry: ScreenGeometry): IntPoint? {
        if (geometry.width <= 0 || geometry.height <= 0) return null
        if (nx !in 0..SCALE || ny !in 0..SCALE) return null
        var x = geometry.left + ((nx.toLong() * (geometry.width - 1)) / SCALE).toInt()
        var y = geometry.top + ((ny.toLong() * (geometry.height - 1)) / SCALE).toInt()
        // Keep taps off the display cutout area when a top or bottom inset is reported.
        if (geometry.cutoutTop > 0) y = maxOf(y, geometry.cutoutTop)
        if (geometry.cutoutBottom > 0) y = minOf(y, geometry.bottom - geometry.cutoutBottom)
        x = x.coerceIn(geometry.left, geometry.right - 1)
        y = y.coerceIn(geometry.top, geometry.bottom - 1)
        return IntPoint(x, y)
    }

    fun toNormalized(x: Int, y: Int, geometry: ScreenGeometry): IntPoint? {
        if (geometry.width <= 1 || geometry.height <= 1) return null
        if (x !in geometry.left until geometry.right || y !in geometry.top until geometry.bottom) return null
        val nx = ((x - geometry.left).toDouble() * SCALE / (geometry.width - 1)).toInt().coerceIn(0, SCALE)
        val ny = ((y - geometry.top).toDouble() * SCALE / (geometry.height - 1)).toInt().coerceIn(0, SCALE)
        return IntPoint(nx, ny)
    }

    fun contains(point: IntPoint, geometry: ScreenGeometry): Boolean =
        point.x in geometry.left until geometry.right && point.y in geometry.top until geometry.bottom
}

data class CaptureState(
    val packageName: String,
    val geometry: ScreenGeometry,
    val rotation: Int = geometry.rotation,
    val capturedAtMs: Long = 0L,
)

/**
 * Coordinate invariant: just before dispatchGesture(), the foreground package,
 * current window bounds and rotation must match the captured screenshot state.
 */
object CaptureGuard {
    fun canDispatch(
        foregroundPackage: String?,
        foregroundGeometry: ScreenGeometry,
        capture: CaptureState?,
    ): Boolean {
        if (capture == null || foregroundPackage.isNullOrBlank()) return false
        if (capture.packageName.isBlank() || foregroundPackage != capture.packageName) return false
        if (capture.rotation != foregroundGeometry.rotation) return false
        if (capture.geometry.width != foregroundGeometry.width) return false
        if (capture.geometry.height != foregroundGeometry.height) return false
        if (capture.geometry.left != foregroundGeometry.left || capture.geometry.top != foregroundGeometry.top) return false
        return true
    }
}
