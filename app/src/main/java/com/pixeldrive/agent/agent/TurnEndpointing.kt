package com.pixeldrive.agent.agent

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import java.util.Locale

/**
 * Fixed-size 16 kHz mono float ring buffer (default 8 seconds = 512 KB, zero GC churn)
 * feeding trailing audio context into Pipecat Smart Turn v3.2 on speech pauses.
 */
class AudioRingBuffer(val capacitySamples: Int = DEFAULT_CAPACITY_SAMPLES) {
    private val buffer = FloatArray(capacitySamples)
    private var writeIdx = 0
    private var totalWritten = 0

    @Synchronized
    fun write(samples: FloatArray, count: Int = samples.size) {
        val n = count.coerceIn(0, samples.size)
        for (i in 0 until n) {
            buffer[writeIdx] = samples[i]
            writeIdx = (writeIdx + 1) % capacitySamples
        }
        totalWritten = (totalWritten + n).coerceAtMost(capacitySamples)
    }

    @Synchronized
    fun size(): Int = totalWritten

    @Synchronized
    fun snapshot(): FloatArray {
        val out = FloatArray(totalWritten)
        if (totalWritten == 0) return out
        if (totalWritten < capacitySamples) {
            System.arraycopy(buffer, 0, out, 0, totalWritten)
        } else {
            val tail = capacitySamples - writeIdx
            System.arraycopy(buffer, writeIdx, out, 0, tail)
            if (writeIdx > 0) {
                System.arraycopy(buffer, 0, out, tail, writeIdx)
            }
        }
        return out
    }

    @Synchronized
    fun clear() {
        writeIdx = 0
        totalWritten = 0
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        const val WINDOW_SECONDS = 8
        const val DEFAULT_CAPACITY_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
    }
}

/**
 * Pure-JVM semantic turn-endpointing state machine combining Silero VAD v6.2 pauses
 * with Pipecat Smart Turn v3.2 probability (`threshold = 0.5`, `maxSilence = 2.0 s`,
 * `preRoll = 0.5 s`).
 */
class TurnEndpointStateMachine(
    private val turnThreshold: Float = DEFAULT_TURN_THRESHOLD,
    private val maxSilenceMs: Long = DEFAULT_MAX_SILENCE_MS,
    val preRollMs: Long = DEFAULT_PRE_ROLL_MS,
    private val shortCommitMs: Long = FastPartialCommitPolicy.STABLE_MS,
) {
    enum class Decision {
        HOLD_LISTENING,
        COMMIT_SHORT_FAST,
        COMMIT_TURN_COMPLETE,
        COMMIT_MAX_SILENCE_FALLBACK,
    }

    private var lastSpeechAtMs: Long = 0L
    private var inSpeech: Boolean = false
    private val shortTracker = FastPartialCommitPolicy.Tracker(shortCommitMs)

    fun onSpeechFrame(nowMs: Long) {
        inSpeech = true
        lastSpeechAtMs = nowMs
    }

    fun onPartial(partial: String, nowMs: Long) {
        shortTracker.onPartial(partial, nowMs)
    }

    fun evaluatePause(
        nowMs: Long,
        partialTranscript: String,
        smartTurnScore: Float? = null,
    ): Decision {
        val text = partialTranscript.trim()
        if (text.isEmpty()) return Decision.HOLD_LISTENING
        if (FastPartialCommitPolicy.isEligible(text) && shortTracker.matchesCurrent(text) && shortTracker.isReadyToCommit(nowMs)) {
            return Decision.COMMIT_SHORT_FAST
        }
        val silenceMs = if (lastSpeechAtMs > 0L) (nowMs - lastSpeechAtMs).coerceAtLeast(0L) else 0L
        if (silenceMs >= maxSilenceMs) return Decision.COMMIT_MAX_SILENCE_FALLBACK
        if (smartTurnScore != null) {
            return if (smartTurnScore >= turnThreshold) Decision.COMMIT_TURN_COMPLETE else Decision.HOLD_LISTENING
        }
        // Fallback linguistic heuristic when Smart Turn weights are absent on device:
        // hold mid-sentence clauses ending in prepositions/articles/conjunctions open.
        if (!inSpeech) return Decision.HOLD_LISTENING
        return if (isLikelyIncomplete(text)) Decision.HOLD_LISTENING else Decision.COMMIT_TURN_COMPLETE
    }

    fun reset() {
        inSpeech = false
        lastSpeechAtMs = 0L
        shortTracker.reset()
    }

    companion object {
        const val DEFAULT_TURN_THRESHOLD = 0.5f
        const val DEFAULT_MAX_SILENCE_MS = 2_000L
        const val DEFAULT_PRE_ROLL_MS = 500L

        private val trailingIncompleteWords = setOf(
            "to", "the", "a", "an", "for", "in", "on", "at", "of", "with",
            "and", "or", "by", "about", "into", "from", "say", "saying",
            "near", "like", "then", "than", "my", "your", "this", "that",
        )
        private val incompleteSingleVerbs = setOf(
            "open", "call", "text", "search", "find", "email", "type", "navigate",
        )
        private val punctRegex = Regex("[.!?,;:\"]+")
        private val whitespaceRegex = Regex("\\s+")

        fun isLikelyIncomplete(raw: String): Boolean {
            val cleaned = raw.lowercase(Locale.ROOT)
                .replace(punctRegex, " ")
                .replace(whitespaceRegex, " ")
                .trim()
            if (cleaned.isEmpty()) return true
            val words = cleaned.split(' ')
            if (words.size == 1 && words[0] in incompleteSingleVerbs) {
                return true
            }
            return words.last() in trailingIncompleteWords
        }
    }
}

/**
 * Lightweight Silero VAD v6.2 gate reusing sherpa-onnx's bundled `libonnxruntime.so`
 * and `Vad` API (zero extra runtime RAM tax). Degrades gracefully if `silero_vad.onnx`
 * is not present on device.
 */
class SileroVadGate(private val context: Context) {
    private var vad: Vad? = null

    fun ensureLoaded(): Boolean {
        if (vad != null) return true
        val model = resolveModel("models/silero_vad.onnx") ?: return false
        return runCatching {
            val cfg = VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = model.absolutePath,
                    threshold = 0.5f,
                    minSilenceDuration = 0.25f,
                    minSpeechDuration = 0.15f,
                    windowSize = 512,
                ),
                sampleRate = AudioRingBuffer.SAMPLE_RATE,
                numThreads = 1,
                provider = "cpu",
                debug = false,
            )
            vad = Vad(assetManager = null, config = cfg)
            Log.i("PixelDriveVoice", "Silero VAD loaded from ${model.name} (reusing sherpa-onnx ORT)")
            true
        }.getOrElse { e ->
            Log.w("PixelDriveVoice", "Silero VAD init skipped: ${e.javaClass.simpleName}: ${e.message}")
            false
        }
    }

    fun isSpeech(pcm16k: FloatArray): Boolean {
        val v = vad ?: return true
        return runCatching {
            v.acceptWaveform(pcm16k)
            v.isSpeechDetected()
        }.getOrDefault(true)
    }

    fun reset() {
        runCatching { vad?.reset() }
    }

    fun close() {
        runCatching { vad?.release() }
        vad = null
    }

    private fun resolveModel(rel: String): File? {
        val candidates = listOfNotNull(
            File(context.filesDir, rel),
            context.getExternalFilesDir(null)?.let { File(it, rel) },
        )
        return candidates.firstOrNull { it.isFile && it.length() > 0L }
    }
}
