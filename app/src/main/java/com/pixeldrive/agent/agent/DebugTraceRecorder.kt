package com.pixeldrive.agent.agent

import android.content.Context
import com.pixeldrive.agent.BuildConfig
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/**
 * Pure-JVM rolling JSONL flight recorder writer with sensitive-text redaction.
 * Rotates `session.jsonl` -> `session.jsonl.1` when size would exceed [maxBytes].
 */
class TraceLogWriter(
    private val dir: File,
    private val maxBytes: Long = DEFAULT_MAX_BYTES,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    private val lock = Any()
    val currentFile: File get() = File(dir, "session.jsonl")
    val backupFile: File get() = File(dir, "session.jsonl.1")

    private fun toJsonValue(key: String, value: Any?): Any = when (value) {
        null -> JSONObject.NULL
        is Map<*, *> -> JSONObject().apply {
            for ((mk, mv) in value) {
                val kStr = mk?.toString() ?: continue
                put(kStr, toJsonValue(kStr, mv))
            }
        }
        is List<*> -> JSONArray().apply {
            for (item in value) put(toJsonValue(key, item))
        }
        else -> redactIfSensitive(key, value) ?: JSONObject.NULL
    }

    fun append(event: String, fields: Map<String, Any?>) {
        val obj = JSONObject()
        obj.put("ts", clock())
        obj.put("event", event)
        for ((k, v) in fields) {
            obj.put(k, toJsonValue(k, v))
        }
        val bytes = (obj.toString() + "\n").toByteArray(Charsets.UTF_8)
        synchronized(lock) {
            runCatching {
                if (!dir.exists()) dir.mkdirs()
                val cur = currentFile
                if (cur.exists() && cur.length() + bytes.size > maxBytes) {
                    val bak = backupFile
                    if (bak.exists()) bak.delete()
                    cur.renameTo(bak)
                }
                cur.appendBytes(bytes)
            }
        }
    }

    private fun redactIfSensitive(key: String, value: Any?): Any? {
        if (value !is String) return value
        return redactText(key, value)
    }

    companion object {
        const val DEFAULT_MAX_BYTES = 5L * 1024 * 1024L
        private val sensitiveKeyRegex = Regex("(?i)(?:password|passwd|passcode|\\bpin\\b|\\bcvv\\b|secret|(?:auth|access|refresh|id|api)_?token|\\bssn\\b|card)")
        private val sensitiveInlineRegex = Regex(
            """(?i)\b(?:password|passwd|passcode|pin\s*code|cvv|ssn)\s*(?:is|:|=)?\s*\S+"""
        )
        private val longDigitCardRegex = Regex("""\b(?:\d[ -]?){13,19}\b""")

        fun redactText(key: String, raw: String): String {
            if (sensitiveKeyRegex.containsMatchIn(key)) return "[REDACTED]"
            var out = raw
            out = sensitiveInlineRegex.replace(out) { m ->
                val head = m.value.substringBefore(' ').substringBefore(':').substringBefore('=')
                "$head [REDACTED]"
            }
            out = longDigitCardRegex.replace(out, "[REDACTED_CARD]")
            return out
        }
    }
}

/**
 * Debug-only, 100% offline structured flight recorder writing JSONL events to
 * `getExternalFilesDir("traces")/session.jsonl`. Strictly a no-op in release builds.
 */
object DebugTraceRecorder {
    private val enabled: Boolean get() = BuildConfig.DEBUG
    private val executor by lazy {
        Executors.newSingleThreadExecutor { r ->
            Thread(r, "pd-debug-trace").apply { isDaemon = true }
        }
    }
    @Volatile private var writer: TraceLogWriter? = null

    fun init(context: Context) {
        if (!enabled) return
        val dir = runCatching { context.getExternalFilesDir("traces") }.getOrNull() ?: return
        writer = TraceLogWriter(dir)
    }

    private fun emit(event: String, fields: Map<String, Any?>) {
        if (!enabled) return
        val w = writer ?: return
        runCatching { executor.execute { w.append(event, fields) } }
    }

    fun wakeHit(mode: String, threshold: Float, score: Float, wakeWord: String) {
        emit(
            "wake_hit",
            mapOf(
                "mode" to mode,
                "threshold" to threshold.toDouble(),
                "score" to score.toDouble(),
                "wakeWord" to wakeWord,
            ),
        )
    }

    fun wakeMiss(peakRms: Double, tokens: List<String>, mode: String, threshold: Float, score: Float) {
        emit(
            "wake_miss",
            mapOf(
                "peakRms" to peakRms,
                "tokens" to tokens,
                "mode" to mode,
                "threshold" to threshold.toDouble(),
                "score" to score.toDouble(),
            ),
        )
    }

    fun commandStart(source: String, text: String, foregroundPkg: String?, screenTitle: String?) {
        emit(
            "command_start",
            mapOf(
                "source" to source,
                "text" to text.take(240),
                "foregroundPkg" to foregroundPkg,
                "screenTitle" to screenTitle?.take(80),
            ),
        )
    }

    fun step(
        tier: String,
        stepIndex: Int,
        pick: String,
        tapLabel: String? = null,
        method: String? = null,
        beforePkg: String? = null,
        afterPkg: String? = null,
        beforeTitle: String? = null,
        afterTitle: String? = null,
        ms: Long = 0L,
        incident: String? = null,
        sensitive: Boolean = false,
    ) {
        emit(
            "step",
            mapOf(
                "tier" to tier,
                "stepIndex" to stepIndex,
                "pick" to if (sensitive) "[REDACTED]" else pick.take(160),
                "tapLabel" to if (sensitive) "[REDACTED]" else tapLabel?.take(80),
                "method" to method,
                "beforePkg" to beforePkg,
                "afterPkg" to afterPkg,
                "beforeTitle" to beforeTitle?.take(80),
                "afterTitle" to afterTitle?.take(80),
                "ms" to ms,
                "incident" to incident?.take(160),
            ),
        )
    }

    fun confirmGate(kind: String, actionLabel: String, approved: Boolean?, promptShown: String) {
        emit(
            "confirm_gate",
            mapOf(
                "kind" to kind,
                "actionLabel" to actionLabel.take(80),
                "approved" to approved,
                "promptShown" to promptShown.take(160),
            ),
        )
    }

    /**
     * Debug-only training/eval snapshot capturing compact (tree, intent, action) tuples
     * for offline replay evaluation (`tools/pd_offline_eval.py`) and SFT/GRPO distillation.
     * Skips denied or sensitive screens completely and redacts all string payloads.
     */
    fun trainingStep(
        goal: String,
        stepIndex: Int,
        foregroundPkg: String?,
        screenTitle: String?,
        keyboardVisible: Boolean,
        focusedElement: String?,
        visibleText: String?,
        nodes: List<PickNode>,
        history: List<String>,
        actionJson: String,
        ok: Boolean,
        screenChanged: Boolean,
        afterPkg: String?,
        afterTitle: String?,
        ms: Long,
        sensitive: Boolean = false,
    ) {
        if (sensitive || SecurityGuardrails.isDeniedPackage(foregroundPkg) || SecurityGuardrails.isDeniedPackage(afterPkg)) return
        val compactElements = nodes.take(NpuAgentPrompt.MAX_ELEMENTS).map { n ->
            mapOf(
                "i" to n.index,
                "label" to n.label.replace(Regex("\\s+"), " ").trim().take(70),
                "kind" to n.kind,
                "checked" to n.checked,
                "selected" to n.selected,
                "zone" to (n.zone ?: ElementZonePolicy.zoneTagsFromBounds(n.bounds).joinToString(",")),
                "bounds" to listOf(n.bounds.left, n.bounds.top, n.bounds.right, n.bounds.bottom),
            )
        }
        emit(
            "train_step",
            mapOf(
                "goal" to goal.take(240),
                "stepIndex" to stepIndex,
                "foregroundPkg" to foregroundPkg,
                "screenTitle" to screenTitle?.take(80),
                "keyboardVisible" to keyboardVisible,
                "focusedElement" to focusedElement?.take(60),
                "visibleText" to visibleText?.take(260),
                "elements" to compactElements,
                "history" to history.takeLast(4).map { it.take(140) },
                "action" to actionJson.take(220),
                "ok" to ok,
                "screenChanged" to screenChanged,
                "afterPkg" to afterPkg,
                "afterTitle" to afterTitle?.take(80),
                "ms" to ms,
            ),
        )
    }

    fun commandFinish(ok: Boolean, cancelled: Boolean, message: String, badge: String, elapsedMs: Long) {
        emit(
            "command_finish",
            mapOf(
                "ok" to ok,
                "cancelled" to cancelled,
                "message" to message.take(160),
                "badge" to badge.take(80),
                "elapsedMs" to elapsedMs,
            ),
        )
    }
}
