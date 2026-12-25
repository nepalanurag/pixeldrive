package com.pixeldrive.agent.nativecore

import android.graphics.Bitmap
import android.util.Log
import com.pixeldrive.agent.agent.AccessibilityMatchPolicy
import com.pixeldrive.agent.agent.AgentLoopPolicy
import com.pixeldrive.agent.agent.ElementZonePolicy
import com.pixeldrive.agent.agent.NormalizedRect
import com.pixeldrive.agent.agent.PickNode
import com.pixeldrive.agent.agent.SemanticShortlist

/** Output of native C++20 spatial clustering, zone classification, and hybrid ranking. */
data class RankedNodeInfo(
    val index: Int,
    val score: Double,
    val zones: String,
    val clusterContext: String,
)

/**
 * Safe JNI bridge to `libpixeldrive_core.so` (C++20 + ARM64 NEON).
 * Falls back cleanly to equivalent Kotlin logic when running on host JVM unit tests.
 */
object NativeCore {
    private const val TAG = "PixelDriveNative"
    const val LUMA_W = 36
    const val LUMA_H = 64
    const val LUMA_SIZE = LUMA_W * LUMA_H

    val isLoaded: Boolean = try {
        System.loadLibrary("pixeldrive_core")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    } catch (_: SecurityException) {
        false
    }

    @Volatile var lastVisionPrepUs: Long = 0L
        private set
    @Volatile var lastRankerUs: Long = 0L
        private set
    @Volatile var lastScreenDiffUs: Long = 0L
        private set

    init {
        if (isLoaded) {
            runCatching { Log.i(TAG, "libpixeldrive_core.so loaded (C++20 + ARM64 NEON)") }
        }
    }

    @JvmStatic private external fun nativeDownscaleAndLuma(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        outGray36x64: ByteArray,
    ): Boolean

    @JvmStatic private external fun nativeFrameDiffMae(prev: ByteArray, curr: ByteArray): Float

    @JvmStatic private external fun nativeRankAndCluster(
        goal: String,
        indices: IntArray,
        labels: Array<String>,
        kinds: Array<String>,
        contexts: Array<String>,
        viewIds: Array<String>,
        bounds4: IntArray,
        checkedState: IntArray,
        selectedState: IntArray,
        limit: Int,
        outOrder: IntArray,
        outScores: DoubleArray,
        outZones: Array<String?>,
        outContexts: Array<String?>,
    ): Int

    @JvmStatic private external fun nativeScreenHash(
        pkg: String,
        indices: IntArray,
        labels: Array<String>,
        kinds: Array<String>,
        contexts: Array<String>,
        bounds4: IntArray,
        checkedState: IntArray,
        selectedState: IntArray,
    ): Long

    @JvmStatic private external fun nativeTransitionSummary(
        changed: Boolean,
        switchChange: String,
        repeatedTap: Boolean,
        beforeTitle: String,
        afterTitle: String,
        beforeLabels: Array<String>,
        beforeKinds: Array<String>,
        beforeBounds4: IntArray,
        afterLabels: Array<String>,
        afterKinds: Array<String>,
        afterBounds4: IntArray,
    ): String

    @JvmStatic private external fun nativeTextMatchScore(label: String, query: String): Int

    @JvmStatic private external fun nativeNormalizeText(raw: String): String

    @JvmStatic private external fun nativeBoundedLevenshtein(a: String, b: String, maxDist: Int): Int

    @JvmStatic private external fun nativeLoadLayaTokenizer(path: String): Long

    @JvmStatic private external fun nativeEncodeLaya(handle: Long, text: String): IntArray

    @JvmStatic private external fun nativeDestroyLayaTokenizer(handle: Long)

    fun loadLayaTokenizer(path: String): Long {
        if (!isLoaded || path.isBlank()) return 0L
        return runCatching { nativeLoadLayaTokenizer(path) }.getOrDefault(0L)
    }

    fun encodeLaya(handle: Long, text: String): IntArray {
        if (!isLoaded || handle == 0L || text.isEmpty()) return IntArray(0)
        return runCatching { nativeEncodeLaya(handle, text) }.getOrDefault(IntArray(0))
    }

    fun destroyLayaTokenizer(handle: Long) {
        if (!isLoaded || handle == 0L) return
        runCatching { nativeDestroyLayaTokenizer(handle) }
    }

    /**
     * Single-pass bilinear resize into [dstScaled] plus 36x64 grayscale luma extraction
     * into [outGray36x64] with zero intermediate Bitmap or IntArray allocations.
     */
    fun downscaleAndLuma(src: Bitmap, dstScaled: Bitmap, outGray36x64: ByteArray): Boolean {
        if (!isLoaded || outGray36x64.size < LUMA_SIZE) return false
        val t0 = System.nanoTime()
        val ok = runCatching { nativeDownscaleAndLuma(src, dstScaled, outGray36x64) }.getOrDefault(false)
        lastVisionPrepUs = (System.nanoTime() - t0) / 1000L
        return ok
    }

    /** NEON-accelerated mean absolute error in [0, 255] with exact Kotlin fallback. */
    fun frameDiffMae(prev: ByteArray, curr: ByteArray): Float {
        if (prev.isEmpty() || prev.size != curr.size) return 255f
        if (isLoaded) {
            return runCatching { nativeFrameDiffMae(prev, curr) }.getOrElse { fallbackMae(prev, curr) }
        }
        return fallbackMae(prev, curr)
    }

    private fun fallbackMae(prev: ByteArray, curr: ByteArray): Float {
        var sum = 0L
        for (i in prev.indices) {
            val d = (curr[i].toInt() and 0xFF) - (prev[i].toInt() and 0xFF)
            sum += if (d < 0) -d else d
        }
        return sum.toFloat() / prev.size.toFloat()
    }

    /** Native spatial clustering + zone classification + BM25/trigram/Levenshtein ranking. */
    fun rankAndCluster(goal: String, nodes: List<PickNode>, limit: Int): List<RankedNodeInfo> {
        if (nodes.isEmpty() || limit <= 0) return emptyList()
        val t0 = System.nanoTime()
        val result = if (isLoaded) {
            runCatching {
                val n = nodes.size
                val indices = IntArray(n)
                val labels = Array(n) { "" }
                val kinds = Array(n) { "" }
                val contexts = Array(n) { "" }
                val viewIds = Array(n) { "" }
                val bounds4 = IntArray(n * 4)
                val checked = IntArray(n) { -1 }
                val selected = IntArray(n) { -1 }
                for (i in 0 until n) {
                    val node = nodes[i]
                    indices[i] = node.index
                    labels[i] = node.label
                    kinds[i] = node.kind
                    contexts[i] = node.context.orEmpty()
                    viewIds[i] = node.viewId.orEmpty()
                    bounds4[i * 4] = node.bounds.left
                    bounds4[i * 4 + 1] = node.bounds.top
                    bounds4[i * 4 + 2] = node.bounds.right
                    bounds4[i * 4 + 3] = node.bounds.bottom
                    checked[i] = when (node.checked) {
                        true -> 1
                        false -> 0
                        null -> -1
                    }
                    selected[i] = when (node.selected) {
                        true -> 1
                        false -> 0
                        null -> -1
                    }
                }
                val cap = minOf(limit, n)
                val outOrder = IntArray(cap)
                val outScores = DoubleArray(cap)
                val outZones = arrayOfNulls<String>(cap)
                val outContexts = arrayOfNulls<String>(cap)
                val count = nativeRankAndCluster(
                    goal, indices, labels, kinds, contexts, viewIds, bounds4, checked, selected,
                    cap, outOrder, outScores, outZones, outContexts,
                )
                List(count.coerceIn(0, cap)) { i ->
                    RankedNodeInfo(
                        index = outOrder[i],
                        score = outScores[i],
                        zones = outZones[i].orEmpty(),
                        clusterContext = outContexts[i].orEmpty(),
                    )
                }
            }.getOrElse { fallbackRankAndCluster(goal, nodes, limit) }
        } else {
            fallbackRankAndCluster(goal, nodes, limit)
        }
        lastRankerUs = (System.nanoTime() - t0) / 1000L
        return result
    }

    private fun fallbackRankAndCluster(goal: String, nodes: List<PickNode>, limit: Int): List<RankedNodeInfo> {
        val ranked = SemanticShortlist.shortlist(goal, nodes, { FloatArray(0) }, limit)
        return ranked.map { node ->
            RankedNodeInfo(
                index = node.index,
                score = 0.0,
                zones = ElementZonePolicy.zoneTagsFromBounds(node.bounds).joinToString(", "),
                clusterContext = node.context.orEmpty(),
            )
        }
    }

    /** 64-bit FNV-1a structural screen hash with exact Kotlin fallback. */
    fun screenHash(pkg: String?, nodes: List<PickNode>): Long {
        val t0 = System.nanoTime()
        val p = pkg.orEmpty()
        val hash = if (isLoaded) {
            runCatching {
                val n = nodes.size
                val indices = IntArray(n)
                val labels = Array(n) { "" }
                val kinds = Array(n) { "" }
                val contexts = Array(n) { "" }
                val bounds4 = IntArray(n * 4)
                val checked = IntArray(n) { -1 }
                val selected = IntArray(n) { -1 }
                for (i in 0 until n) {
                    val node = nodes[i]
                    indices[i] = node.index
                    labels[i] = node.label
                    kinds[i] = node.kind
                    contexts[i] = node.context.orEmpty()
                    bounds4[i * 4] = node.bounds.left
                    bounds4[i * 4 + 1] = node.bounds.top
                    bounds4[i * 4 + 2] = node.bounds.right
                    bounds4[i * 4 + 3] = node.bounds.bottom
                    checked[i] = when (node.checked) {
                        true -> 1
                        false -> 0
                        null -> -1
                    }
                    selected[i] = when (node.selected) {
                        true -> 1
                        false -> 0
                        null -> -1
                    }
                }
                nativeScreenHash(p, indices, labels, kinds, contexts, bounds4, checked, selected)
            }.getOrElse { fallbackScreenHash(p, nodes) }
        } else {
            fallbackScreenHash(p, nodes)
        }
        lastScreenDiffUs = (System.nanoTime() - t0) / 1000L
        return hash
    }

    private fun fallbackScreenHash(pkg: String, nodes: List<PickNode>): Long {
        var h = -3750763034362895579L // 14695981039346656037ULL
        val prime = 1099511628211L
        fun mixByte(b: Int) {
            h = (h xor (b and 0xFF).toLong()) * prime
        }
        fun mixInt(v: Int) {
            mixByte(v); mixByte(v ushr 8); mixByte(v ushr 16); mixByte(v ushr 24)
        }
        fun mixStr(s: String) {
            for (b in s.toByteArray(Charsets.UTF_8)) mixByte(b.toInt())
            mixByte(0xFF)
        }
        mixStr(pkg)
        for (n in nodes) {
            mixInt(n.index)
            mixStr(n.label)
            mixStr(n.kind)
            mixInt(when (n.checked) { true -> 1; false -> 0; null -> -1 })
            mixInt(when (n.selected) { true -> 1; false -> 0; null -> -1 })
            mixStr(n.context.orEmpty())
            mixInt(n.bounds.centerX)
            mixInt(n.bounds.centerY)
        }
        return h
    }

    /** Concise before/after screen transition string for unseen-app History. */
    fun transitionSummary(
        changed: Boolean,
        switchChange: String?,
        repeatedTap: Boolean,
        beforeTitle: String?,
        afterTitle: String?,
        beforeNodes: List<PickNode>,
        afterNodes: List<PickNode>,
    ): String {
        val t0 = System.nanoTime()
        val summary = if (isLoaded) {
            runCatching {
                val bn = beforeNodes.size
                val bLabels = Array(bn) { beforeNodes[it].label }
                val bKinds = Array(bn) { beforeNodes[it].kind }
                val bBounds = IntArray(bn * 4)
                for (i in 0 until bn) {
                    val r = beforeNodes[i].bounds
                    bBounds[i * 4] = r.left; bBounds[i * 4 + 1] = r.top; bBounds[i * 4 + 2] = r.right; bBounds[i * 4 + 3] = r.bottom
                }
                val an = afterNodes.size
                val aLabels = Array(an) { afterNodes[it].label }
                val aKinds = Array(an) { afterNodes[it].kind }
                val aBounds = IntArray(an * 4)
                for (i in 0 until an) {
                    val r = afterNodes[i].bounds
                    aBounds[i * 4] = r.left; aBounds[i * 4 + 1] = r.top; aBounds[i * 4 + 2] = r.right; aBounds[i * 4 + 3] = r.bottom
                }
                nativeTransitionSummary(
                    changed, switchChange.orEmpty(), repeatedTap,
                    beforeTitle.orEmpty(), afterTitle.orEmpty(),
                    bLabels, bKinds, bBounds, aLabels, aKinds, aBounds,
                )
            }.getOrElse {
                AgentLoopPolicy.formatTransitionEffect(
                    changed, switchChange, repeatedTap, beforeTitle, afterTitle,
                    beforeNodes.any { it.kind == "edit" }, afterNodes.any { it.kind == "edit" },
                )
            }
        } else {
            AgentLoopPolicy.formatTransitionEffect(
                changed, switchChange, repeatedTap, beforeTitle, afterTitle,
                beforeNodes.any { it.kind == "edit" }, afterNodes.any { it.kind == "edit" },
            )
        }
        lastScreenDiffUs = (System.nanoTime() - t0) / 1000L
        return summary
    }

    /** Fast ASCII-folded label match score with Kotlin fallback. */
    fun textMatchScore(label: String, query: String): Int? {
        if (isLoaded) {
            val score = runCatching { nativeTextMatchScore(label, query) }.getOrNull()
            if (score != null) return if (score >= 0) score else null
        }
        return AccessibilityMatchPolicy.labelScoreKotlin(label, query)
    }

    fun normalizeText(raw: String): String {
        if (isLoaded) {
            runCatching { nativeNormalizeText(raw) }.getOrNull()?.let { return it }
        }
        return AccessibilityMatchPolicy.normalize(raw)
    }

    fun boundedLevenshtein(a: String, b: String, maxDist: Int = 3): Int {
        if (isLoaded) {
            runCatching { nativeBoundedLevenshtein(a, b, maxDist) }.getOrNull()?.let { return it }
        }
        val la = a.length
        val lb = b.length
        if (kotlin.math.abs(la - lb) > maxDist) return maxDist + 1
        var prev = IntArray(lb + 1) { it }
        var curr = IntArray(lb + 1)
        for (i in 1..la) {
            curr[0] = i
            var rowMin = curr[0]
            for (j in 1..lb) {
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                val v = minOf(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
                curr[j] = v
                if (v < rowMin) rowMin = v
            }
            if (rowMin > maxDist) return maxDist + 1
            val tmp = prev; prev = curr; curr = tmp
        }
        return if (prev[lb] <= maxDist) prev[lb] else maxDist + 1
    }
}
