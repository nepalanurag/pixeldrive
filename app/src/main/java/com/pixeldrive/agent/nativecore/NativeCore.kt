package com.pixeldrive.agent.nativecore

import android.graphics.Bitmap
import android.hardware.HardwareBuffer
import android.util.Log
import com.pixeldrive.agent.agent.AccessibilityMatchPolicy
import com.pixeldrive.agent.agent.AgentLoopPolicy
import com.pixeldrive.agent.agent.AppMatch
import com.pixeldrive.agent.agent.AppMatchKind
import com.pixeldrive.agent.agent.ChromeFingerprint
import com.pixeldrive.agent.agent.ElementZonePolicy
import com.pixeldrive.agent.agent.NormalizedRect
import com.pixeldrive.agent.agent.PhoneApp
import com.pixeldrive.agent.agent.PhoneIndex
import com.pixeldrive.agent.agent.PickNode
import com.pixeldrive.agent.agent.ScreenChangeVerifier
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

    @JvmStatic private external fun nativeSwitchAsymmetryFromHardwareBuffer(
        hwBuffer: HardwareBuffer,
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
    ): Float

    @JvmStatic private external fun nativeCropFromHardwareBuffer(
        hwBuffer: HardwareBuffer,
        rects4: IntArray,
        dstBitmaps: Array<Bitmap?>,
    ): Int

    @JvmStatic private external fun nativeSwitchAsymmetryFlipped(
        preAsym: Float,
        postAsym: Float,
        minMagnitude: Float,
    ): Boolean

    @JvmStatic private external fun nativeStridedRgbaMae(
        prev: ByteArray,
        prevStrideBytes: Int,
        curr: ByteArray,
        currStrideBytes: Int,
        width: Int,
        height: Int,
    ): Float

    fun switchAsymmetryFromHardwareBuffer(
        hwBuffer: HardwareBuffer,
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
    ): Float {
        if (!isLoaded) return Float.NaN
        return runCatching {
            nativeSwitchAsymmetryFromHardwareBuffer(hwBuffer, left, top, right, bottom)
        }.getOrDefault(Float.NaN)
    }

    fun cropFromHardwareBuffer(
        hwBuffer: HardwareBuffer,
        rects4: IntArray,
        dstBitmaps: Array<Bitmap?>,
    ): Int {
        if (!isLoaded || rects4.size < 4 || dstBitmaps.isEmpty()) return 0
        return runCatching {
            nativeCropFromHardwareBuffer(hwBuffer, rects4, dstBitmaps)
        }.getOrDefault(0)
    }

    fun switchAsymmetryFlipped(
        preAsym: Float,
        postAsym: Float,
        minMagnitude: Float = 25f,
    ): Boolean {
        if (isLoaded) {
            return runCatching {
                nativeSwitchAsymmetryFlipped(preAsym, postAsym, minMagnitude)
            }.getOrDefault(false)
        }
        return kotlin.math.abs(preAsym) > minMagnitude &&
            kotlin.math.abs(postAsym) > minMagnitude &&
            (preAsym * postAsym < 0f)
    }

    fun stridedRgbaMae(
        prev: ByteArray,
        prevStrideBytes: Int,
        curr: ByteArray,
        currStrideBytes: Int,
        width: Int,
        height: Int,
    ): Float {
        if (width <= 0 || height <= 0) return 255f
        val rowBytes = width * 4
        if (prevStrideBytes < rowBytes || currStrideBytes < rowBytes) return 255f
        if (isLoaded) {
            return runCatching {
                nativeStridedRgbaMae(prev, prevStrideBytes, curr, currStrideBytes, width, height)
            }.getOrDefault(255f)
        }
        var sum = 0L
        val total = rowBytes.toLong() * height.toLong()
        for (y in 0 until height) {
            val po = y * prevStrideBytes
            val co = y * currStrideBytes
            for (i in 0 until rowBytes) {
                val d = (curr[co + i].toInt() and 0xff) - (prev[po + i].toInt() and 0xff)
                sum += if (d < 0) -d else d
            }
        }
        return if (total == 0L) 0f else sum.toFloat() / total.toFloat()
    }

    /** Pure-JVM fallback matching C++ switch_luminance_asymmetry (15% inset, left/right 35% bands). */
    fun switchLuminanceAsymmetry(
        rgba: ByteArray,
        srcW: Int,
        srcH: Int,
        strideBytes: Int,
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
    ): Float {
        if (srcW <= 0 || srcH <= 0 || strideBytes < srcW * 4) return 0f
        val x0 = left.coerceIn(0, srcW)
        val y0 = top.coerceIn(0, srcH)
        val x1 = right.coerceIn(x0, srcW)
        val y1 = bottom.coerceIn(y0, srcH)
        val rw = x1 - x0
        val rh = y1 - y0
        if (rw < 6 || rh < 4) return 0f
        val ix = (rw * 0.15f).toInt()
        val iy = (rh * 0.15f).toInt()
        val inX0 = x0 + ix
        val inX1 = x1 - ix
        val inY0 = y0 + iy
        val inY1 = y1 - iy
        val inW = inX1 - inX0
        if (inW < 3 || inY1 <= inY0) return 0f
        val bandW = maxOf(1, (inW * 0.35f).toInt())
        fun meanLuma(bx0: Int, bx1: Int): Float {
            var sum = 0L
            var count = 0L
            for (y in inY0 until inY1) {
                val row = y * strideBytes
                for (x in bx0 until bx1) {
                    val o = row + x * 4
                    val r = rgba[o].toInt() and 0xff
                    val g = rgba[o + 1].toInt() and 0xff
                    val b = rgba[o + 2].toInt() and 0xff
                    sum += (77 * r + 150 * g + 29 * b) shr 8
                    count++
                }
            }
            return if (count == 0L) 0f else sum.toFloat() / count.toFloat()
        }
        return meanLuma(inX1 - bandW, inX1) - meanLuma(inX0, inX0 + bandW)
    }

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

    @JvmStatic private external fun nativeChromeFingerprintHash(
        pkg: String,
        roles: Array<String>,
        viewIds: Array<String>,
        labels: Array<String>,
        bounds4: IntArray,
        classNames: Array<String>,
        flags: IntArray,
    ): Long

    @JvmStatic private external fun nativeResolveAppMatch(
        query: String,
        labels: Array<String>,
        packages: Array<String>,
        aliasesJoined: Array<String>,
        denied: BooleanArray,
        outKind: IntArray,
        outScore: FloatArray,
    ): Int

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
                fallbackTransitionSummary(
                    changed, switchChange, repeatedTap, beforeTitle, afterTitle, beforeNodes, afterNodes,
                )
            }
        } else {
            fallbackTransitionSummary(
                changed, switchChange, repeatedTap, beforeTitle, afterTitle, beforeNodes, afterNodes,
            )
        }
        lastScreenDiffUs = (System.nanoTime() - t0) / 1000L
        return summary
    }

    private fun fallbackTransitionSummary(
        changed: Boolean,
        switchChange: String?,
        repeatedTap: Boolean,
        beforeTitle: String?,
        afterTitle: String?,
        beforeNodes: List<PickNode>,
        afterNodes: List<PickNode>,
    ): String {
        val base = AgentLoopPolicy.formatTransitionEffect(
            changed, switchChange, repeatedTap, beforeTitle, afterTitle,
            beforeNodes.any { it.kind == "edit" }, afterNodes.any { it.kind == "edit" },
        )
        if (!changed || switchChange != null || base != "screen changed") return base
        val diff = ScreenChangeVerifier.diff(
            beforePackage = null,
            afterPackage = null,
            beforeTitle = beforeTitle,
            afterTitle = afterTitle,
            beforeNodes = beforeNodes,
            afterNodes = afterNodes,
        )
        return if (diff.hadEffect) diff.compactSummary() else base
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

    /**
     * 64-bit FNV-1a stable-chrome hash matching [ChromeFingerprint.hashLong].
     * Ready for callers (e.g. `ChromeFingerprint.hashLong`) to delegate to native C++20.
     */
    fun chromeFingerprintHash(
        packageName: String?,
        nodes: List<ChromeFingerprint.ChromeNode>,
    ): Long {
        if (!isLoaded || nodes.isEmpty()) return ChromeFingerprint.hashLong(packageName, nodes)
        return runCatching {
            val n = nodes.size
            val roles = Array(n) { "" }
            val viewIds = Array(n) { "" }
            val labels = Array(n) { "" }
            val bounds4 = IntArray(n * 4)
            val classNames = Array(n) { "" }
            val flags = IntArray(n)
            for (i in 0 until n) {
                val node = nodes[i]
                roles[i] = node.role
                viewIds[i] = node.viewId.orEmpty()
                labels[i] = node.label
                bounds4[i * 4] = node.bounds.left
                bounds4[i * 4 + 1] = node.bounds.top
                bounds4[i * 4 + 2] = node.bounds.right
                bounds4[i * 4 + 3] = node.bounds.bottom
                classNames[i] = node.className
                var f = 0
                if (node.isScrollable) f = f or 1
                if (node.isSelected) f = f or 2
                if (node.isTransientWindow) f = f or 4
                flags[i] = f
            }
            nativeChromeFingerprintHash(
                packageName.orEmpty(),
                roles,
                viewIds,
                labels,
                bounds4,
                classNames,
                flags,
            )
        }.getOrElse { ChromeFingerprint.hashLong(packageName, nodes) }
    }

    /**
     * Offline app-index matcher matching [PhoneIndex.resolveApp] semantics in a single JNI call.
     * Falls back cleanly to pure Kotlin [PhoneIndex.resolveApp] on host JVM tests or error.
     *
     * Intentionally not wired into [PhoneIndex.resolveApp] yet for three reasons:
     * 1. **Fallback recursion:** the `!isLoaded` / error fallback delegates back into
     *    `PhoneIndex(apps, emptyList()).resolveApp(...)`, so direct wiring would recurse infinitely
     *    without a re-entrancy guard or inline pure-Kotlin fallback.
     * 2. **Redundant work / delimiter hazard:** [PhoneIndex] already precomputes `indexedApps`
     *    (`normalizedPackage`, `packageTokens`, `candidates`), whereas this entrypoint rebuilds
     *    raw string arrays, crosses JNI, splits `aliasesJoined` on `'\n'` (unsafe if an alias
     *    contains `'\n'`), and re-normalizes every app per call.
     * 3. **Parity gaps in `text_matcher.cpp`:** native matching uses ASCII-only case folding and
     *    word boundaries (vs `Locale.ROOT`) and breaks Step 2 ties by UTF-8 byte `size()` / byte
     *    order instead of Kotlin UTF-16 `label.length` / `compareTo`.
     */
    fun resolveAppMatch(
        query: String,
        apps: List<PhoneApp>,
        isDenied: (String) -> Boolean = { false },
    ): AppMatch? {
        if (query.isBlank() || apps.isEmpty()) return null
        if (!isLoaded) return PhoneIndex(apps, emptyList()).resolveApp(query, null, isDenied)
        return runCatching {
            val n = apps.size
            val labels = Array(n) { "" }
            val packages = Array(n) { "" }
            val aliasesJoined = Array(n) { "" }
            val denied = BooleanArray(n)
            for (i in 0 until n) {
                val app = apps[i]
                labels[i] = app.label
                packages[i] = app.packageName
                aliasesJoined[i] = app.aliases.joinToString("\n")
                denied[i] = isDenied(app.packageName)
            }
            val outKind = IntArray(1)
            val outScore = FloatArray(1)
            val idx = nativeResolveAppMatch(query, labels, packages, aliasesJoined, denied, outKind, outScore)
            if (idx !in apps.indices) {
                null
            } else {
                val kind = if (outKind[0] == 1) AppMatchKind.EXACT else AppMatchKind.FUZZY
                AppMatch(apps[idx], kind, outScore[0])
            }
        }.getOrElse { PhoneIndex(apps, emptyList()).resolveApp(query, null, isDenied) }
    }
}
