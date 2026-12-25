package com.pixeldrive.agent.system

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.View
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Canvas visual feedback layer: glowing blue tap ring, green node box flash
 * and Guide Mode (red oval, yellow arrow, red "Here" badge). It never taps.
 */
class FeedbackView(context: Context) : View(context) {
    private val d = resources.displayMetrics.density
    private val handler = Handler(Looper.getMainLooper())
    private data class RingMark(val x: Float, val y: Float, val start: Long)
    private data class BoxMark(val rect: RectF, val start: Long)
    private data class GuideMark(val rect: RectF, val label: String, val start: Long)

    private var ring: RingMark? = null
    private var box: BoxMark? = null
    private var guide: GuideMark? = null

    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val guidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; color = 0xFFFFD60A.toInt() }
    private val badgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL; color = 0xFFFF3B30.toInt() }
    private val badgeText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 14 * d
        typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }
    private val path = Path()

    private val ticker = object : Runnable {
        override fun run() {
            invalidate()
            val now = SystemClock.uptimeMillis()
            if (ring != null || box != null || guide != null) {
                if (ring != null && now - ring!!.start > 850L) ring = null
                if (box != null && now - box!!.start > 600L) box = null
                handler.postDelayed(this, 16L)
            }
        }
    }

    fun showTapRing(x: Float, y: Float) {
        ring = RingMark(x, y, SystemClock.uptimeMillis())
        box = null
        guide = null
        handler.removeCallbacks(ticker)
        handler.post(ticker)
    }

    fun flashNode(rect: RectF) {
        box = BoxMark(RectF(rect), SystemClock.uptimeMillis())
        ring = null
        guide = null
        handler.removeCallbacks(ticker)
        handler.post(ticker)
    }

    fun showGuide(rect: RectF, label: String) {
        guide = GuideMark(RectF(rect), label.ifBlank { "Here" }, SystemClock.uptimeMillis())
        ring = null
        box = null
        handler.removeCallbacks(ticker)
        handler.post(ticker)
    }

    fun clear() {
        ring = null
        box = null
        guide = null
        handler.removeCallbacks(ticker)
        invalidate()
    }

    override fun onDetachedFromWindow() {
        handler.removeCallbacks(ticker)
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val now = SystemClock.uptimeMillis()

        ring?.let { r ->
            val t = ((now - r.start) / 620f).coerceIn(0f, 1f)
            val ease = 1f - (1f - t) * (1f - t)
            var outerRadius = 0f
            for (layer in 0..2) {
                val radius = (12f + 26f * ease) * d * (1f + layer * .18f)
                outerRadius = radius
                val alpha = ((1f - t) * (140 - layer * 35)).roundToInt().coerceIn(0, 255)
                ringPaint.color = Color.argb(alpha, 52, 122, 255)
                ringPaint.strokeWidth = (7 - layer * 2) * d
                canvas.drawCircle(r.x, r.y, radius, ringPaint)
            }
            fillPaint.color = Color.argb((1f - t * .5f).times(255).roundToInt().coerceIn(0, 255), 52, 122, 255)
            canvas.drawCircle(r.x, r.y, 8 * d, fillPaint)
            ringPaint.color = Color.argb((255 * (1f - t)).roundToInt().coerceIn(0, 255), 255, 255, 255)
            ringPaint.strokeWidth = 1.6f * d
            canvas.drawCircle(r.x, r.y, outerRadius, ringPaint)
        }

        box?.let { b ->
            val t = ((now - b.start) / 520f).coerceIn(0f, 1f)
            val a = (1f - t).coerceIn(0f, 1f)
            fillPaint.color = Color.argb((a * 50).roundToInt(), 52, 199, 89)
            canvas.drawRoundRect(b.rect, 8 * d, 8 * d, fillPaint)
            boxPaint.color = Color.argb((a * 255).roundToInt(), 52, 199, 89)
            boxPaint.strokeWidth = 3 * d
            canvas.drawRoundRect(b.rect, 8 * d, 8 * d, boxPaint)
        }

        guide?.let { g ->
            val rect = g.rect
            val inflate = 8 * d
            val oval = RectF(rect.left - inflate, rect.top - inflate, rect.right + inflate, rect.bottom + inflate)
            guidePaint.color = 0xCCFFFFFF.toInt()
            guidePaint.strokeWidth = 7 * d
            canvas.drawOval(oval, guidePaint)
            guidePaint.color = 0xFFFF3B30.toInt()
            guidePaint.strokeWidth = 4.5f * d
            canvas.drawOval(oval, guidePaint)

            // Yellow pointer arrow from below-right toward the outlined target.
            val targetX = oval.centerX() + min(oval.width() * .22f, 44 * d)
            val targetY = oval.centerY() + min(oval.height() * .22f, 44 * d)
            val tailX = (oval.right + 34 * d).coerceAtMost(width - 20 * d)
            val tailY = (oval.bottom + 54 * d).coerceAtMost(height - 20 * d)
            arrowPaint.strokeWidth = 5 * d
            arrowPaint.strokeCap = Paint.Cap.ROUND
            canvas.drawLine(tailX, tailY, targetX, targetY, arrowPaint)
            val angle = kotlin.math.atan2((targetY - tailY).toDouble(), (targetX - tailX).toDouble())
            val head = 16 * d
            for (side in listOf(-1, 1)) {
                val a = angle + Math.PI + side * 0.45
                canvas.drawLine(
                    targetX, targetY,
                    targetX + (head * kotlin.math.cos(a)).toFloat(),
                    targetY + (head * kotlin.math.sin(a)).toFloat(),
                    arrowPaint,
                )
            }

            // Badge above the oval; flip cleanly below the oval when near the top status bar.
            val text = g.label
            val textWidth = badgeText.measureText(text)
            val bw = textWidth + 20 * d
            val bh = 26 * d
            val statusSafeTop = 48 * d
            val left = (oval.left).coerceIn(8 * d, (width - bw - 8 * d).coerceAtLeast(8 * d))
            val aboveTop = oval.top - bh - 8 * d
            val top = if (aboveTop < statusSafeTop) {
                (oval.bottom + 10 * d).coerceAtMost((height - bh - 8 * d).coerceAtLeast(statusSafeTop))
            } else {
                aboveTop.coerceIn(statusSafeTop, (height - bh - 8 * d).coerceAtLeast(statusSafeTop))
            }
            canvas.drawRoundRect(left, top, left + bw, top + bh, bh / 2f, bh / 2f, badgePaint)
            val baseline = top + bh / 2f - (badgeText.descent() + badgeText.ascent()) / 2f
            canvas.drawText(text, left + bw / 2f, baseline, badgeText)
        }
    }
}
