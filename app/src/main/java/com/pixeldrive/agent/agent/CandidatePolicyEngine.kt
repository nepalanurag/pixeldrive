package com.pixeldrive.agent.agent

import android.content.Context
import android.os.SystemClock
import com.pixeldrive.agent.ModelPaths
import java.io.File

/**
 * Pure candidate descriptor formatter matching the Byun11/laya-android
 * accessibility-tree schema: `role | label | context | state | bounds`.
 */
object LayaCandidateFormatter {
    private val whitespace = Regex("\\s+")

    private fun clean(raw: String?, maxChars: Int): String =
        raw?.replace(whitespace, " ")?.trim()?.take(maxChars).orEmpty()

    fun formatNode(node: PickNode): String {
        val role = clean(node.kind.ifBlank { "tap" }, 16)
        val label = clean(node.label, 64)
        val context = clean(node.context, 64)
        val state = buildList {
            if (node.checked != null) add("checked=${node.checked}")
            if (node.selected != null) add("selected=${node.selected}")
        }.joinToString(",")
        val b = node.bounds
        val bounds = "${b.left},${b.top},${b.right},${b.bottom}"
        return "$role | $label | $context | $state | $bounds"
    }

    fun format(nodes: List<PickNode>): List<String> = nodes.map { formatNode(it) }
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
 * Zero-overhead pluggable hook for optional `models/laya_android.tflite`.
 * When the model file is absent, [isAvailable] is false and [decide] returns null
 * in <0.1 ms with zero allocations so Gemma 4 E2B handles every step directly.
 */
class CandidatePolicyEngine internal constructor(
    private val modelFileProvider: () -> File?,
    private val backendFactory: (File) -> CandidatePolicyBackend? = { null },
) : AutoCloseable {
    constructor(context: Context) : this(
        modelFileProvider = {
            val rel = ModelPaths.UI_POLICY
            listOfNotNull(
                File(context.filesDir, rel),
                context.getExternalFilesDir(null)?.let { File(it, rel) },
            ).firstOrNull { it.isFile && it.length() > 0L }
        },
        backendFactory = { null },
    )

    @Volatile private var closed = false
    @Volatile private var backend: CandidatePolicyBackend? = null
    @Volatile private var backendAttempted = false

    val isAvailable: Boolean
        get() = !closed && modelFileProvider() != null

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
                runCatching { backendFactory(file) }.getOrNull().also { backend = it }
            }
        } ?: return null

        val started = SystemClock.elapsedRealtime()
        val candidates = LayaCandidateFormatter.format(nodes)
        val raw = runCatching {
            activeBackend.predict(goal, foregroundPackage, candidates, nodes, history)
        }.getOrNull() ?: return null
        if (!PolicyConfidenceGate.shouldAccept(raw.pick, raw.operationConfidence, raw.targetConfidence)) {
            return null
        }
        val elapsed = if (raw.latencyMs > 0L) raw.latencyMs else (SystemClock.elapsedRealtime() - started)
        return raw.copy(latencyMs = elapsed)
    }

    override fun close() {
        closed = true
        val old = synchronized(this) {
            val b = backend
            backend = null
            b
        }
        runCatching { old?.close() }
    }
}
