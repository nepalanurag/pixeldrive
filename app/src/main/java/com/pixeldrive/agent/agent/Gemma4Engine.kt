package com.pixeldrive.agent.agent

import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.pixeldrive.agent.AgentModels
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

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
    private val failedPaths = mutableSetOf<String>()

    /** Checked in streaming/inference callbacks for deadlock-free cancellation without closing Engine. */
    val abortRequested = AtomicBoolean(false)

    @Volatile private var npuCloseThread: Thread? = null

    /** Single-threaded executor serializing conversation.close() off the AccessibilityService main thread. */
    private val npuCloseExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "pd-npu-close").apply {
            isDaemon = true
            npuCloseThread = this
        }
    }

    fun requestAbort() {
        abortRequested.set(true)
    }

    fun clearAbort() {
        abortRequested.set(false)
    }

    fun isAbortRequested(): Boolean = abortRequested.get()

    /** Schedules conversation.close() off the main thread while keeping the resident Engine warm. */
    fun scheduleConversationClose(closeBlock: () -> Unit) {
        npuCloseExecutor.execute { runCatching { closeBlock() } }
    }

    /**
     * Waits for all previously scheduled `pd-npu-close` conversation closes to finish
     * before tearing down the native [Engine], preventing use-after-free SIGSEGV inside
     * `nativeDeleteConversation`.
     */
    fun flushConversationCloses(timeoutMs: Long = 5_000L) {
        if (Thread.currentThread() === npuCloseThread) return
        val fence = npuCloseExecutor.submit {}
        try {
            fence.get(timeoutMs, TimeUnit.MILLISECONDS)
        } catch (e: Throwable) {
            Log.w(TAG, "Timed out waiting for pending conversation closes before Engine.close()", e)
        }
    }

    /** Returns true if [file] previously failed to load during this process lifetime. */
    fun hasFailed(file: File): Boolean = synchronized(lock) { file.absolutePath in failedPaths }

    /** Clears recorded load failures (useful for tests or manual retries). */
    fun clearFailures() = synchronized(lock) { failedPaths.clear() }

    /** Returns the highest-priority candidate file that exists, is non-empty, and has not failed. */
    fun selectPreferredModel(candidates: List<File>): File? = synchronized(lock) {
        candidates.firstOrNull { it.isFile && it.length() > 0L && it.absolutePath !in failedPaths }
            ?: candidates.firstOrNull { it.isFile && it.length() > 0L }
    }

    /** Human-friendly active model name (`E4B` / `E2B` / filename). */
    val activeModelName: String? get() = loadedPath?.let { File(it).name }

    /**
     * Monotonically increasing counter incremented on every engine load or release.
     */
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
        val fallback = if (file.absolutePath in failedPaths) null else tryInitLocked(file, nativeLibraryDir, cacheDir)
        return fallback
    }

    /**
     * Tries each candidate bundle in preference order (e.g., E4B first, E2B second).
     * Any candidate that fails to initialize is recorded in [failedPaths] so subsequent
     * steps immediately reuse the working fallback without retrying a broken bundle.
     */
    fun ensurePreferredEngine(candidates: List<File>, nativeLibraryDir: String, cacheDir: File): Engine? = synchronized(lock) {
        val existing = engine
        if (existing != null && loadedPath != null && candidates.any { it.absolutePath == loadedPath }) {
            return existing
        }
        val ordered = candidates.filter { it.isFile && it.length() > 0L && it.absolutePath !in failedPaths }
        for (file in ordered) {
            val loaded = tryInitLocked(file, nativeLibraryDir, cacheDir)
            if (loaded != null) return loaded
            failedPaths.add(file.absolutePath)
            Log.w(TAG, "Marking ${file.name} as failed for this session; falling back to next candidate if available")
        }
        return null
    }

    private fun tryInitLocked(file: File, nativeLibraryDir: String, cacheDir: File): Engine? {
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
        val modelTag = if (file.name.contains("E4B", ignoreCase = true)) "E4B" else "E2B"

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
                "LiteRT-LM Gemma 4 $modelTag ready backend=NPU visionBackend=NPU visionBackendFallback=false " +
                    "model=${file.name} nativeLibraryDir=${libDir.ifBlank { "(default)" }} initMs=$initMs",
            )
            return candidate
        } catch (e: Throwable) {
            npuError = e
            runCatching { candidate?.close() }
            Log.w(
                TAG,
                "LiteRT-LM Gemma 4 $modelTag init failed backend=NPU visionBackend=NPU model=${file.name} " +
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
                "LiteRT-LM Gemma 4 $modelTag ready backend=NPU visionBackend=GPU visionBackendFallback=true " +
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
                "LiteRT-LM Gemma 4 $modelTag init failed backend=NPU visionBackend=GPU model=${file.name} " +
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
            flushConversationCloses()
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
