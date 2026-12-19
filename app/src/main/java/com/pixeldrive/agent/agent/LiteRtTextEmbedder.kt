package com.pixeldrive.agent.agent

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.InputData
import com.pixeldrive.agent.agent.skill.TextEmbedder
import java.io.File
import kotlin.math.sqrt

/**
 * Real semantic embedder using LiteRT-LM 0.20.x EmbeddingGemma-300m.
 * On Android (Pixel 11, Tensor G6) it runs strictly on the NPU backend; if the
 * NPU engine cannot start, embedding returns empty so callers fall back to the
 * local hashed n-gram embedder. Host JVM unit tests may use the CPU backend
 * because they do not have a Tensor NPU. The native engine is released by
 * [releaseNative], which the residency manager calls on idle eviction and
 * onTrimMemory().
 */
class LiteRtTextEmbedder(
    private val modelFile: File,
    private val cacheDir: File,
) : TextEmbedder, AutoCloseable {
    private val lock = Any()
    private var engine: EmbeddingEngine? = null

    @Volatile var backendName: String? = null
        private set
    @Volatile private var lastFailure: String? = null

    fun lastError(): String? = lastFailure

    override fun embed(text: String): FloatArray = synchronized(lock) {
        val input = text.trim()
        if (input.isEmpty()) return FloatArray(0)
        if (!modelFile.isFile || modelFile.length() == 0L) {
            lastFailure = "model-missing"
            return FloatArray(0)
        }
        val e = try {
            ensureEngine()
        } catch (t: Throwable) {
            lastFailure = "${t.javaClass.simpleName}: ${t.message ?: "no message"}"
            null
        } ?: return FloatArray(0)
        return try {
            val response = e.computeEmbedding(
                listOf(InputData.Text(input.take(MAX_INPUT_CHARS))),
                EmbeddingOptions(),
            )
            normalize(response.embedding)
        } catch (t: Throwable) {
            lastFailure = t.javaClass.simpleName
            FloatArray(0)
        }
    }

    private fun ensureEngine(): EmbeddingEngine {
        engine?.let { return it }
        cacheDir.mkdirs()
        val configs = buildList {
            add("NPU" to EmbeddingEngineConfig(
                modelPath = modelFile.absolutePath,
                backend = Backend.NPU(),
                cacheDir = cacheDir.absolutePath,
            ))
            if (!isAndroidRuntime()) {
                // Host JVM unit tests have no Tensor NPU; the app never uses CPU.
                add("CPU" to EmbeddingEngineConfig(
                    modelPath = modelFile.absolutePath,
                    backend = Backend.CPU(),
                    cacheDir = cacheDir.absolutePath,
                ))
            }
        }
        var last: Throwable? = null
        for ((name, config) in configs) {
            var candidate: EmbeddingEngine? = null
            try {
                candidate = EmbeddingEngine(config)
                candidate.initialize()
                engine = candidate
                backendName = name
                lastFailure = null
                if (isAndroidRuntime()) {
                    runCatching {
                        android.util.Log.i("PixelDriveRouter", "EmbeddingGemma ready backend=$name model=${modelFile.name}")
                    }
                }
                return candidate
            } catch (t: Throwable) {
                last = t
                runCatching { candidate?.close() }
            }
        }
        throw last ?: IllegalStateException("No LiteRT-LM embedding backend available")
    }

    private fun normalize(values: FloatArray): FloatArray {
        if (values.isEmpty()) return values
        var norm = 0.0
        for (v in values) norm += v * v
        norm = sqrt(norm)
        if (norm <= 0.0 || !norm.isFinite()) return values
        return FloatArray(values.size) { (values[it] / norm).toFloat() }
    }

    /** Closes the native EmbeddingGemma engine so its memory is returned to the OS. */
    fun releaseNative() = synchronized(lock) {
        runCatching { engine?.close() }
        engine = null
        backendName = null
    }

    override fun close() {
        releaseNative()
    }

    private fun isAndroidRuntime(): Boolean =
        System.getProperty("java.vm.name").orEmpty().contains("Dalvik", ignoreCase = true) ||
            System.getProperty("java.runtime.name").orEmpty().contains("Android", ignoreCase = true)

    private companion object {
        const val MAX_INPUT_CHARS = 2048
    }
}
