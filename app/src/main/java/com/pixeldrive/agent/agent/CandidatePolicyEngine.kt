package com.pixeldrive.agent.agent

import android.content.Context
import android.os.SystemClock
import com.pixeldrive.agent.ModelPaths
import java.io.File
import kotlin.math.exp

/** Fixed-shape packed tensor inputs for Laya-Android (`batch=1`, `seq=768`, `cands=24`). */
class PackedLayaInput(
    val inputIds: IntArray,
    val attentionMask: IntArray,
    val markerPos: IntArray,
    val markerMask: IntArray,
    val qtype: IntArray,
    val seqLength: Int,
    val candidateCount: Int,
    val truncated: Boolean,
)

/**
 * Pure formatting, serialization, calibration, and fixed-shape sequence packing
 * matching `Byun11/laya-android` (`src/candidates.py` + `src/serialization.py`).
 */
object LayaCandidateFormatter {
    const val MAX_SEQ_LEN = 768
    const val MAX_CANDIDATES = 24
    const val CALIBRATED_TEMPERATURE_CHOICE = 1.1609286f
    const val PAD_ID = 0
    const val EOS_ID = 1
    const val MASK_ID = 4

    const val Q_OP = "Which operation should be performed next?"
    const val Q_TARGET = "Which UI element should be targeted?"

    /** Exact 12-item operation enum order (indices 0..11) from `src/serialization.py` `OP_DESC`. */
    val OP_DESC: List<String> = listOf(
        "tap a UI element",               // 0: CLICK
        "long-press a UI element",        // 1: LONG_PRESS
        "scroll up",                      // 2: SCROLL_UP
        "scroll down",                    // 3: SCROLL_DOWN
        "scroll left",                    // 4: SCROLL_LEFT
        "scroll right",                   // 5: SCROLL_RIGHT
        "launch an app by name",          // 6: OPEN_APP
        "type text into the focused field", // 7: INPUT_TEXT
        "press the system back button",   // 8: BACK
        "go to the home screen",          // 9: HOME
        "wait for the screen to update",  // 10: WAIT
        "the goal is complete; stop",     // 11: DONE
    )

    private val whitespace = Regex("\\s+")

    private fun clean(raw: String?, maxChars: Int): String =
        raw?.replace(whitespace, " ")?.trim()?.take(maxChars).orEmpty()

    private fun classNameFor(kind: String): String = when (kind.trim().lowercase()) {
        "edit" -> "EditText"
        "switch" -> "Switch"
        "tap" -> "Button"
        else -> "TextView"
    }

    /** Formats one node as `"<label[:40] or '-'> (<class>) <flags>"`. */
    fun formatNode(node: PickNode): String {
        val label = clean(node.label, 40).ifEmpty { "-" }
        val cls = classNameFor(node.kind)
        val flags = buildList {
            if (node.kind.equals("edit", ignoreCase = true)) add("edit")
            if (node.checked == true) add("on")
            if (node.selected == true) add("selected")
        }
        return if (flags.isEmpty()) "$label ($cls)" else "$label ($cls) ${flags.joinToString(" ")}"
    }

    fun format(nodes: List<PickNode>): List<String> = nodes.map { formatNode(it) }

    private fun jsonQuote(s: String): String {
        val sb = StringBuilder(s.length + 2)
        sb.append('"')
        for (ch in s) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) {
                    sb.append(String.format("\\u%04x", ch.code))
                } else {
                    sb.append(ch)
                }
            }
        }
        sb.append('"')
        return sb.toString()
    }

    /**
     * Serializes screen state matching `src/serialization.py` / Python `json.dumps(ensure_ascii=False)`:
     * `{"goal": ..., "history": [...], "ui": ["[0] ...", ...]}` with spaced `": "` / `", "` separators.
     */
    fun serializeState(goal: String, history: List<String>, formattedNodes: List<String>): String {
        val histJson = history.joinToString(", ", "[", "]") { jsonQuote(it) }
        val uiJson = formattedNodes.indices.joinToString(", ", "[", "]") { i ->
            jsonQuote("[$i] ${formattedNodes[i]}")
        }
        return "{\"goal\": ${jsonQuote(goal)}, \"history\": $histJson, \"ui\": $uiJson}"
    }

    /** Temperature-scaled softmax over `logits[0 until count]`. */
    fun calibratedSoftmax(
        logits: FloatArray,
        count: Int,
        temperature: Float = CALIBRATED_TEMPERATURE_CHOICE,
    ): FloatArray {
        val n = count.coerceIn(0, logits.size)
        if (n == 0) return FloatArray(0)
        val invT = if (temperature.isFinite() && temperature > 0f) 1.0 / temperature else 1.0
        var maxScaled = Double.NEGATIVE_INFINITY
        for (i in 0 until n) {
            val v = logits[i].toDouble() * invT
            if (v > maxScaled) maxScaled = v
        }
        val out = FloatArray(n)
        var sum = 0.0
        for (i in 0 until n) {
            val e = exp((logits[i].toDouble() * invT) - maxScaled)
            out[i] = e.toFloat()
            sum += e
        }
        if (sum > 0.0 && sum.isFinite()) {
            val invSum = 1.0 / sum
            for (i in 0 until n) {
                out[i] = (out[i].toDouble() * invSum).toFloat()
            }
        }
        return out
    }

    /**
     * Packs `[1] + encode("choice question: " + instruction) + [1] + ([4] + encode(" " + opt))* + [1] + encode(stateJson) + [1]`.
     * Records each `[4]` marker position in `markerPos` and truncates only `stateJson` tokens before final `[1]` if total > [maxSeqLen].
     */
    fun packLayaSequence(
        encode: (String) -> IntArray,
        instruction: String,
        options: List<String>,
        stateJson: String,
        maxSeqLen: Int = MAX_SEQ_LEN,
        maxCandidates: Int = MAX_CANDIDATES,
    ): PackedLayaInput {
        val inputIds = IntArray(maxSeqLen) // PAD_ID = 0
        val attentionMask = IntArray(maxSeqLen)
        val markerPos = IntArray(maxCandidates)
        val markerMask = IntArray(maxCandidates)
        val insIds = encode("choice question: $instruction")
        val stateIds = encode(stateJson)
        val (cursor, recordedCandidates, truncated) = packLayaSequenceInto(
            encode = encode,
            instructionIds = insIds,
            options = options,
            stateIds = stateIds,
            outInputIds = inputIds,
            outAttentionMask = attentionMask,
            outMarkerPos = markerPos,
            outMarkerMask = markerMask,
            maxSeqLen = maxSeqLen,
            maxCandidates = maxCandidates,
        )
        return PackedLayaInput(
            inputIds = inputIds,
            attentionMask = attentionMask,
            markerPos = markerPos,
            markerMask = markerMask,
            qtype = intArrayOf(0),
            seqLength = cursor,
            candidateCount = recordedCandidates,
            truncated = truncated,
        )
    }

    /** Pre-packs the static prefix (`[1] + instructionIds + [1] + ([4] + optIds)* + [1]`) for reuse across steps. */
    internal class CachedLayaHeader(
        val headerIds: IntArray,
        val markerPos: IntArray,
        val markerMask: IntArray,
        val candidateCount: Int,
    )

    internal fun packLayaHeader(
        encode: (String) -> IntArray,
        instructionIds: IntArray,
        options: List<String>,
        maxSeqLen: Int = MAX_SEQ_LEN,
        maxCandidates: Int = MAX_CANDIDATES,
    ): CachedLayaHeader {
        val tmpIds = IntArray(maxSeqLen)
        val markerPos = IntArray(maxCandidates)
        val markerMask = IntArray(maxCandidates)
        val (headLen, recordedCandidates) = writeHeaderInto(
            encode = encode,
            instructionIds = instructionIds,
            options = options,
            outInputIds = tmpIds,
            outAttentionMask = null,
            outMarkerPos = markerPos,
            outMarkerMask = markerMask,
            maxSeqLen = maxSeqLen,
            maxCandidates = maxCandidates,
        )
        return CachedLayaHeader(
            headerIds = tmpIds.copyOf(headLen),
            markerPos = markerPos,
            markerMask = markerMask,
            candidateCount = recordedCandidates,
        )
    }

    /** Writes a cached header plus pre-encoded `stateIds` and trailing `[1]` directly into caller scratch buffers. */
    internal fun packLayaWithCachedHeader(
        header: CachedLayaHeader,
        stateIds: IntArray,
        outInputIds: IntArray,
        outAttentionMask: IntArray,
        maxSeqLen: Int = MAX_SEQ_LEN,
    ): Int {
        val headLen = minOf(header.headerIds.size, maxSeqLen)
        System.arraycopy(header.headerIds, 0, outInputIds, 0, headLen)
        outAttentionMask.fill(1, 0, headLen)
        val stateRoom = (maxSeqLen - 1 - headLen).coerceAtLeast(0)
        val usedState = minOf(stateIds.size, stateRoom)
        if (usedState > 0) {
            System.arraycopy(stateIds, 0, outInputIds, headLen, usedState)
            outAttentionMask.fill(1, headLen, headLen + usedState)
        }
        var cursor = headLen + usedState
        if (cursor < maxSeqLen) {
            outInputIds[cursor] = EOS_ID
            outAttentionMask[cursor] = 1
            cursor++
        }
        if (cursor < maxSeqLen) {
            outInputIds.fill(0, cursor, maxSeqLen)
            outAttentionMask.fill(0, cursor, maxSeqLen)
        }
        return cursor
    }

    /** Writes a packed sequence directly into caller-owned scratch arrays without intermediate boxing. */
    internal fun packLayaSequenceInto(
        encode: (String) -> IntArray,
        instructionIds: IntArray,
        options: List<String>,
        stateIds: IntArray,
        outInputIds: IntArray,
        outAttentionMask: IntArray,
        outMarkerPos: IntArray,
        outMarkerMask: IntArray,
        maxSeqLen: Int = MAX_SEQ_LEN,
        maxCandidates: Int = MAX_CANDIDATES,
    ): Triple<Int, Int, Boolean> {
        val (headLen, recordedCandidates) = writeHeaderInto(
            encode = encode,
            instructionIds = instructionIds,
            options = options,
            outInputIds = outInputIds,
            outAttentionMask = outAttentionMask,
            outMarkerPos = outMarkerPos,
            outMarkerMask = outMarkerMask,
            maxSeqLen = maxSeqLen,
            maxCandidates = maxCandidates,
        )
        if (recordedCandidates < maxCandidates) {
            outMarkerPos.fill(0, recordedCandidates, maxCandidates)
            outMarkerMask.fill(0, recordedCandidates, maxCandidates)
        }
        val stateRoom = (maxSeqLen - 1 - headLen).coerceAtLeast(0)
        val usedState = minOf(stateIds.size, stateRoom)
        val truncated = usedState < stateIds.size
        if (usedState > 0) {
            System.arraycopy(stateIds, 0, outInputIds, headLen, usedState)
            outAttentionMask.fill(1, headLen, headLen + usedState)
        }
        var cursor = headLen + usedState
        if (cursor < maxSeqLen) {
            outInputIds[cursor] = EOS_ID
            outAttentionMask[cursor] = 1
            cursor++
        }
        if (cursor < maxSeqLen) {
            outInputIds.fill(0, cursor, maxSeqLen)
            outAttentionMask.fill(0, cursor, maxSeqLen)
        }
        return Triple(cursor, recordedCandidates, truncated)
    }

    private fun writeHeaderInto(
        encode: (String) -> IntArray,
        instructionIds: IntArray,
        options: List<String>,
        outInputIds: IntArray,
        outAttentionMask: IntArray?,
        outMarkerPos: IntArray,
        outMarkerMask: IntArray,
        maxSeqLen: Int,
        maxCandidates: Int,
    ): Pair<Int, Int> {
        var headLen = 0
        if (headLen < maxSeqLen) {
            outInputIds[headLen] = EOS_ID
            if (outAttentionMask != null) outAttentionMask[headLen] = 1
            headLen++
        }
        val insCopy = minOf(instructionIds.size, maxSeqLen - headLen)
        if (insCopy > 0) {
            System.arraycopy(instructionIds, 0, outInputIds, headLen, insCopy)
            outAttentionMask?.fill(1, headLen, headLen + insCopy)
            headLen += insCopy
        }
        if (headLen < maxSeqLen) {
            outInputIds[headLen] = EOS_ID
            if (outAttentionMask != null) outAttentionMask[headLen] = 1
            headLen++
        }

        val limitOpts = minOf(options.size, maxCandidates)
        var recordedCandidates = 0
        for (i in 0 until limitOpts) {
            if (headLen >= maxSeqLen - 1) break
            outMarkerPos[i] = headLen
            outMarkerMask[i] = 1
            outInputIds[headLen] = MASK_ID
            if (outAttentionMask != null) outAttentionMask[headLen] = 1
            headLen++
            recordedCandidates++
            val optIds = encode(" ${options[i]}")
            val room = (maxSeqLen - 1) - headLen
            val copyLen = minOf(optIds.size, room)
            if (copyLen > 0) {
                System.arraycopy(optIds, 0, outInputIds, headLen, copyLen)
                outAttentionMask?.fill(1, headLen, headLen + copyLen)
                headLen += copyLen
            }
        }
        if (headLen < maxSeqLen) {
            outInputIds[headLen] = EOS_ID
            if (outAttentionMask != null) outAttentionMask[headLen] = 1
            headLen++
        }
        return headLen to recordedCandidates
    }
}

/** Single forward-pass typed decision from an optional Laya-Android policy model. */
data class PolicyDecision(
    val pick: RouterPick,
    val operationConfidence: Float,
    val targetConfidence: Float,
    val latencyMs: Long,
)

/**
 * Strict confidence gate ensuring only calibrated non-generative actions
 * bypass Gemma 4 E2B. Generative or low-confidence predictions always defer.
 */
object PolicyConfidenceGate {
    const val MIN_OPERATION_CONFIDENCE = 0.85f
    const val MIN_TARGET_CONFIDENCE = 0.80f

    fun shouldAccept(pick: RouterPick, opConf: Float, targetConf: Float): Boolean {
        if (!opConf.isFinite() || opConf < MIN_OPERATION_CONFIDENCE) return false
        return when (pick) {
            is RouterPick.Tap -> targetConf.isFinite() && targetConf >= MIN_TARGET_CONFIDENCE
            is RouterPick.Scroll,
            RouterPick.Back,
            RouterPick.Home,
            is RouterPick.Done,
            -> true
            is RouterPick.Type,
            is RouterPick.OpenApp,
            RouterPick.Look,
            is RouterPick.Ask,
            is RouterPick.Answer,
            is RouterPick.Invalid,
            -> false
        }
    }
}

/** Pluggable inference backend for Laya-Android 322M (mmBERT-base) policy models. */
interface CandidatePolicyBackend : AutoCloseable {
    fun predict(
        goal: String,
        foregroundPackage: String?,
        candidates: List<String>,
        nodes: List<PickNode>,
        history: List<String>,
    ): PolicyDecision?
}

/**
 * Zero-overhead pluggable hook for optional `models/laya_android.tflite` + `models/laya_tokenizer.bin`.
 * When either file is absent, [isAvailable] is false and [decide] returns null
 * in <0.1 ms with zero allocations so Gemma 4 E2B handles every step directly.
 */
class CandidatePolicyEngine internal constructor(
    private val modelFileProvider: () -> File?,
    private val backendFactory: (File) -> CandidatePolicyBackend? = { null },
    private val cacheInvalidator: (() -> Unit)? = null,
) : AutoCloseable {
    constructor(context: Context) : this(CompanionFileCache(context.applicationContext ?: context))

    private constructor(cache: CompanionFileCache) : this(
        modelFileProvider = { cache.resolveModel() },
        backendFactory = { modelFile ->
            cache.resolveTokenizer()?.let { tokFile ->
                LiteRtCandidatePolicyBackend.create(cache.context, modelFile, tokFile)
            }
        },
        cacheInvalidator = { cache.invalidate() },
    )

    private class CompanionFileCache(val context: Context) {
        private val lock = Any()
        private var checkedAtMs = 0L
        private var hasChecked = false
        private var cachedModel: File? = null
        private var cachedTokenizer: File? = null

        fun resolveModel(): File? {
            val nowMs = System.nanoTime() / 1_000_000L
            synchronized(lock) {
                if (hasChecked && nowMs - checkedAtMs in 0 until COMPANION_CACHE_TTL_MS) {
                    return cachedModel
                }
            }
            val model = resolveCompanionFile(context, ModelPaths.UI_POLICY)
            val tok = if (model != null) resolveCompanionFile(context, ModelPaths.UI_POLICY_TOKENIZER) else null
            val resolved = if (model != null && tok != null) model else null
            synchronized(lock) {
                checkedAtMs = nowMs
                hasChecked = true
                cachedModel = resolved
                cachedTokenizer = if (resolved != null) tok else null
            }
            return resolved
        }

        fun resolveTokenizer(): File? = synchronized(lock) { cachedTokenizer }

        fun invalidate() = synchronized(lock) {
            hasChecked = false
            cachedModel = null
            cachedTokenizer = null
            checkedAtMs = 0L
        }
    }

    companion object {
        private const val COMPANION_CACHE_TTL_MS = 30_000L

        fun resolveCompanionFile(context: Context, relativePath: String): File? =
            listOfNotNull(
                File(context.filesDir, relativePath),
                context.getExternalFilesDir(null)?.let { File(it, relativePath) },
            ).firstOrNull { it.isFile && it.length() > 0L }
    }

    @Volatile private var closed = false
    @Volatile private var backend: CandidatePolicyBackend? = null
    @Volatile private var backendAttempted = false

    val isAvailable: Boolean
        get() = !closed && modelFileProvider() != null

    /** Clears any cached companion-file lookup so newly added or removed model files are re-checked immediately. */
    fun invalidateAvailabilityCache() {
        cacheInvalidator?.invoke()
    }

    fun decide(
        goal: String,
        foregroundPackage: String?,
        nodes: List<PickNode>,
        history: List<String>,
    ): PolicyDecision? {
        if (closed || nodes.isEmpty()) return null
        val file = modelFileProvider() ?: return null
        val activeBackend = backend ?: synchronized(this) {
            if (closed) return null
            backend ?: if (backendAttempted) null else {
                backendAttempted = true
                runCatching { backendFactory(file) }.getOrNull().also {
                    backend = it
                    if (it == null) cacheInvalidator?.invoke()
                }
            }
        } ?: return null

        val started = SystemClock.elapsedRealtime()
        val cappedNodes = if (nodes.size > LayaCandidateFormatter.MAX_CANDIDATES) {
            nodes.take(LayaCandidateFormatter.MAX_CANDIDATES)
        } else nodes
        val candidates = LayaCandidateFormatter.format(cappedNodes)
        val raw = runCatching {
            activeBackend.predict(goal, foregroundPackage, candidates, cappedNodes, history)
        }.getOrNull() ?: return null
        if (!PolicyConfidenceGate.shouldAccept(raw.pick, raw.operationConfidence, raw.targetConfidence)) {
            return null
        }
        val elapsed = if (raw.latencyMs > 0L) raw.latencyMs else (SystemClock.elapsedRealtime() - started)
        return raw.copy(latencyMs = elapsed)
    }

    override fun close() {
        closed = true
        cacheInvalidator?.invoke()
        val old = synchronized(this) {
            val b = backend
            backend = null
            b
        }
        runCatching { old?.close() }
    }
}
