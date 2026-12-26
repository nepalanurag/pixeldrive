package com.pixeldrive.agent.agent

import kotlin.math.max
import kotlin.math.min

/** Normalized `[0..1000]` bounding box tagged with source (`ax`, `ocr`, `icon`). */
data class SomCandidate(
    val label: String,
    val bounds: NormalizedRect,
    val source: String, // "ax" | "ocr" | "icon"
    val score: Float = 1.0f,
    val kind: String = "tap",
)

/** Numbered Set-of-Marks element handed to the model and validated before tapping. */
data class SomMark(
    val id: Int,
    val label: String,
    val bounds: NormalizedRect,
    val source: String,
    val kind: String = "tap",
)

/** Pure-JVM detector deciding when AccessibilityNodeInfo is sparse/canvas-heavy. */
object SomSparseDetector {
    const val MIN_LABELED_NODES = 5
    const val CANVAS_AREA_THRESHOLD = 0.40f

    fun isSparse(packageName: String?, nodes: List<PickNode>): Boolean {
        val pkg = packageName.orEmpty().lowercase()
        val labeled = nodes.count { it.label.isNotBlank() }
        if (labeled < MIN_LABELED_NODES) return true
        val hasCanvasApp = pkg.contains("maps") || pkg.contains("tiktok") || pkg.contains("musically") ||
            pkg.contains("instagram") || pkg.contains("webview")
        val largeUnlabeled = nodes.any { n ->
            val area = ((n.bounds.right - n.bounds.left).coerceAtLeast(0) *
                (n.bounds.bottom - n.bounds.top).coerceAtLeast(0)).toFloat() / 1_000_000f
            area >= CANVAS_AREA_THRESHOLD && (n.label.isBlank() || n.label.equals("View", ignoreCase = true) ||
                n.label.equals("ImageView", ignoreCase = true))
        }
        return largeUnlabeled || (hasCanvasApp && labeled < 10)
    }
}

/**
 * Pure-JVM IoU Non-Maximum Suppression merger combining AccessibilityNodeInfo
 * elements with offline OCR / icon_detect_v3 (MIT YOLOv9-E) visual detections.
 * Strictly validates predicted tap IDs against `{1..N}` before dispatch.
 */
object SomNmsMerger {
    const val DEFAULT_IOU_THRESHOLD = 0.45f
    const val DEFAULT_MAX_MARKS = 32

    fun iou(a: NormalizedRect, b: NormalizedRect): Float {
        val ix1 = max(a.left, b.left)
        val iy1 = max(a.top, b.top)
        val ix2 = min(a.right, b.right)
        val iy2 = min(a.bottom, b.bottom)
        val iw = (ix2 - ix1).coerceAtLeast(0)
        val ih = (iy2 - iy1).coerceAtLeast(0)
        val inter = (iw * ih).toFloat()
        if (inter <= 0f) return 0f
        val areaA = ((a.right - a.left).coerceAtLeast(0) * (a.bottom - a.top).coerceAtLeast(0)).toFloat()
        val areaB = ((b.right - b.left).coerceAtLeast(0) * (b.bottom - b.top).coerceAtLeast(0)).toFloat()
        val union = areaA + areaB - inter
        return if (union > 0f) inter / union else 0f
    }

    /**
     * Merges candidates preferring `ax` over `ocr` over `icon`, then higher confidence score.
     * Assigns contiguous 1-based mark IDs `{1..N}` capped at [maxMarks].
     */
    fun merge(
        candidates: List<SomCandidate>,
        iouThreshold: Float = DEFAULT_IOU_THRESHOLD,
        maxMarks: Int = DEFAULT_MAX_MARKS,
    ): List<SomMark> {
        fun priority(source: String): Int = when (source) {
            "ax" -> 3
            "ocr" -> 2
            else -> 1
        }
        val sorted = candidates
            .filter { (it.bounds.right - it.bounds.left) > 4 && (it.bounds.bottom - it.bounds.top) > 4 }
            .sortedWith(compareByDescending<SomCandidate> { priority(it.source) }.thenByDescending { it.score })
        val kept = mutableListOf<SomCandidate>()
        for (c in sorted) {
            if (kept.size >= maxMarks) break
            if (kept.none { iou(it.bounds, c.bounds) >= iouThreshold }) {
                kept.add(c)
            }
        }
        return kept.mapIndexed { idx, c ->
            SomMark(
                id = idx + 1,
                label = c.label.ifBlank { "element ${idx + 1}" },
                bounds = c.bounds,
                source = c.source,
                kind = c.kind,
            )
        }
    }

    /** Strictly validates a model-predicted SoM tap ID against active `{1..marks.size}`. */
    fun resolveValidTap(id: Int, marks: List<SomMark>): SomMark? {
        if (id < 1 || id > marks.size) return null
        return marks[id - 1]
    }
}
