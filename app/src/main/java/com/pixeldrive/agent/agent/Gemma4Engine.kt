package com.pixeldrive.agent.agent

import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.pixeldrive.agent.AgentModels
import java.io.File

/**
 * Process-wide resident Gemma 4 E2B Tensor G6 multimodal engine shared by
 * [TpuRouter] (text-first accessibility steps) and [LiteRtVisionEngine]
 * (screenshot steps). The 3.45 GB weights load once into the single
 * [ModelSlot.NPU_AGENT] residency slot, so text and vision calls never swap
 * models or count the weights twice.
 *
 * The text decoder always runs on Backend.NPU(nativeLibraryDir = app lib dir).
 * Vision first tries Backend.NPU too; if the Tensor G6 bundle rejects an NPU
 * vision encoder, only visionBackend falls back to Backend.GPU() and the text
 * decoder stays on NPU. There is no CPU fallback for the text decoder.
 */
internal object Gemma4SharedEngine {
    const val TAG = "PixelDriveGemma4"
    const val MAX_NUM_TOKENS = 2048
    const val MAX_NUM_IMAGES = 1
    private const val CACHE_SUBDIR = "litertlm-gemma4"

    private val lock = Any()
    private val hookLock = Any()
    private val beforeReleaseHooks = mutableListOf<Pair<Any, () -> Unit>>()
    private var engine: Engine? = null
    private var loadedPath: String? = null

    /** Monotonically increasing counter incremented on every engine load or release. */
    @Volatile var generation: Long = 0L
        private set
    @Volatile var backendName: String? = null
        private set
    @Volatile var visionBackendName: String? = null
        private set
    @Volatile var visionBackendFallback: Boolean = false
        private set
    @Volatile var initMs: Long = 0L
        private set
    @Volatile var lastError: String? = null
        private set

    /**
     * Register a callback invoked strictly before the native [Engine] is closed.
     * Callbacks must NOT acquire [Gemma4SharedEngine]'s lock or re-enter [ensureEngine].
     */
    fun registerBeforeRelease(owner: Any, callback: () -> Unit) = synchronized(hookLock) {
        beforeReleaseHooks.removeAll { it.first === owner }
        beforeReleaseHooks.add(owner to callback)
    }

    fun unregisterBeforeRelease(owner: Any) = synchronized(hookLock) {
        beforeReleaseHooks.removeAll { it.first === owner }
    }

    private fun runBeforeReleaseHooks() {
        val hooks = synchronized(hookLock) { beforeReleaseHooks.map { it.second } }
        hooks.forEach { runCatching { it() } }
    }

    fun ensureEngine(file: File, nativeLibraryDir: String, cacheDir: File): Engine? = synchronized(lock) {
        val existing = engine
        if (existing != null && loadedPath == file.absolutePath) return existing
        releaseLocked()
        val cache = File(cacheDir, CACHE_SUBDIR).apply { mkdirs() }
        val libDir = nativeLibraryDir.trim()
        val started = SystemClock.elapsedRealtime()
        fun config(vision: Backend): EngineConfig = EngineConfig(
            modelPath = file.absolutePath,
            backend = Backend.NPU(nativeLibraryDir = libDir),
            visionBackend = vision,
            maxNumTokens = MAX_NUM_TOKENS,
            maxNumImages = MAX_NUM_IMAGES,
            cacheDir = cache.absolutePath,
        )

        // Preferred path: text decoder and vision encoder both on the Tensor G6 NPU.
        var candidate: Engine? = null
        val npuError: Throwable
        try {
            candidate = Engine(config(Backend.NPU(nativeLibraryDir = libDir)))
            candidate.initialize()
            engine = candidate
            loadedPath = file.absolutePath
            generation++
            backendName = "NPU"
            visionBackendName = "NPU"
            visionBackendFallback = false
            initMs = SystemClock.elapsedRealtime() - started
            lastError = null
            bindReleaseHookLocked()
            Log.i(
                TAG,
                "LiteRT-LM Gemma 4 E2B ready backend=NPU visionBackend=NPU visionBackendFallback=false " +
                    "model=${file.name} nativeLibraryDir=${libDir.ifBlank { "(default)" }} initMs=$initMs",
            )
            return candidate
        } catch (e: Throwable) {
            npuError = e
            runCatching { candidate?.close() }
            Log.w(
                TAG,
                "LiteRT-LM Gemma 4 E2B init failed backend=NPU visionBackend=NPU model=${file.name} " +
                    "after ${SystemClock.elapsedRealtime() - started} ms; retrying visionBackend=GPU with text backend=NPU: " +
                    "${e.javaClass.simpleName}: ${e.message}",
            )
        }

        // Fallback: vision encoder on GPU only; text decoder stays strictly on NPU.
        try {
            candidate = Engine(config(Backend.GPU()))
            candidate.initialize()
            engine = candidate
            loadedPath = file.absolutePath
            generation++
            backendName = "NPU"
            visionBackendName = "GPU"
            visionBackendFallback = true
            initMs = SystemClock.elapsedRealtime() - started
            lastError = null
            bindReleaseHookLocked()
            Log.i(
                TAG,
                "LiteRT-LM Gemma 4 E2B ready backend=NPU visionBackend=GPU visionBackendFallback=true " +
                    "model=${file.name} nativeLibraryDir=${libDir.ifBlank { "(default)" }} initMs=$initMs",
            )
            return candidate
        } catch (e: Throwable) {
            runCatching { candidate?.close() }
            backendName = null
            visionBackendName = null
            visionBackendFallback = false
            initMs = SystemClock.elapsedRealtime() - started
            lastError = "${e.javaClass.simpleName}: ${e.message}"
            Log.e(
                TAG,
                "LiteRT-LM Gemma 4 E2B init failed backend=NPU visionBackend=GPU model=${file.name} " +
                    "initMs=$initMs (text decoder must stay NPU; no CPU fallback): " +
                    "${e.javaClass.simpleName}: ${e.message}; " +
                    "NPU vision attempt: ${npuError.javaClass.simpleName}: ${npuError.message}",
                e,
            )
            return null
        }
    }

    private fun bindReleaseHookLocked() {
        if (AgentModels.initialized) {
            AgentModels.nativeHooks.bind(ModelSlot.NPU_AGENT, this) { release() }
        }
    }

    fun release() = synchronized(lock) { releaseLocked() }

    private fun releaseLocked() {
        val old = engine
        if (old != null) {
            runBeforeReleaseHooks()
        }
        engine = null
        loadedPath = null
        generation++
        if (old != null) {
            Log.i(TAG, "LiteRT-LM Gemma 4 E2B engine released")
            runCatching { old.close() }
        }
        // Do not report a previous successful backend/init time after unload.
        backendName = null
        visionBackendName = null
        visionBackendFallback = false
        initMs = 0L
    }

    fun isLoaded(file: File): Boolean = synchronized(lock) {
        engine != null && loadedPath == file.absolutePath
    }

    fun summary(): String =
        "backend=${backendName ?: "none"} visionBackend=${visionBackendName ?: "none"} " +
            "visionBackendFallback=$visionBackendFallback initMs=$initMs"
}
