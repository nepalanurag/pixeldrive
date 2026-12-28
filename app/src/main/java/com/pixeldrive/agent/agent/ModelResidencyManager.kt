package com.pixeldrive.agent.agent

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

enum class ModelSlot(val label: String, val vlm: Boolean = false) {
    KWS("Keyword spotter"),
    EMBEDDING_GEMMA("EmbeddingGemma-300m"),
    UI_POLICY("Laya-Android-322M"),
    NPU_AGENT("Gemma-4-E2B-NPU"),
    /** Compatibility alias only; production residency uses the single shared NPU_AGENT slot. */
    NPU_VISION("Gemma-4-E2B-Vision (shared)", vlm = true),
}

data class ModelSpec(
    val slot: ModelSlot,
    val fileName: String,
    val estimatedRssBytes: Long,
    val idleUnloadMs: Long = 90_000L,
    val alwaysResident: Boolean = false,
)

fun interface ModelHandle {
    fun close()
}

/**
 * Registry of real native-release callbacks. Engines bind their close/release
 * function under their model slot; the residency manager's eviction handle
 * invokes the registered callback so idle unload and onTrimMemory free native
 * model memory instead of keeping it until the session ends.
 */
class ModelNativeHooks {
    private val lock = Any()
    private val hooks = mutableMapOf<ModelSlot, MutableList<Pair<Any, () -> Unit>>>()

    fun bind(slot: ModelSlot, owner: Any, release: () -> Unit) = synchronized(lock) {
        val list = hooks.getOrPut(slot) { mutableListOf() }
        list.removeAll { it.first === owner }
        list.add(owner to release)
    }

    fun unbind(slot: ModelSlot, owner: Any) = synchronized(lock) {
        val list = hooks[slot] ?: return@synchronized
        list.removeAll { it.first === owner }
        if (list.isEmpty()) hooks.remove(slot)
    }

    fun isBound(slot: ModelSlot): Boolean = synchronized(lock) {
        hooks[slot]?.isNotEmpty() == true
    }

    /** Invokes every registered release callback for [slot]. */
    fun release(slot: ModelSlot): Boolean {
        val callbacks = synchronized(lock) {
            hooks[slot]?.map { it.second } ?: emptyList()
        }
        callbacks.forEach { callback -> runCatching { callback() } }
        return callbacks.isNotEmpty()
    }

    fun releaseAll() {
        ModelSlot.entries.forEach { release(it) }
    }
}

/**
 * Keeps total resident model memory under a budget, unloads idle models,
 * handles onTrimMemory levels and hot-swaps NPU models when needed.
 */
class ModelResidencyManager(
    specs: List<ModelSpec>,
    private val maxRssBytes: Long,
    private val clock: () -> Long = { System.nanoTime() / 1_000_000 },
    private val loader: (ModelSlot, ModelSpec) -> ModelHandle,
) {
    private data class Entry(
        val spec: ModelSpec,
        var handle: ModelHandle? = null,
        var inUse: Int = 0,
        var lastUsedAt: Long = 0L,
        var loading: Boolean = false,
        var closing: Boolean = false,
    )

    private val entries = specs.associate { it.slot to Entry(it) }
    private val lock = ReentrantLock()
    private val cond = lock.newCondition()

    @Volatile var totalRssBytes: Long = 0L
        private set
    @Volatile var loadCount: Int = 0
        private set
    @Volatile var unloadCount: Int = 0
        private set

    fun isLoaded(slot: ModelSlot): Boolean = lock.withLock { entries[slot]?.handle != null }

    fun loadedSlots(): Set<ModelSlot> = lock.withLock {
        entries.values.filter { it.handle != null }.map { it.spec.slot }.toSet()
    }

    fun spec(slot: ModelSlot): ModelSpec? = entries[slot]?.spec

    /** Acquire a handle for [slot], loading lazily and evicting idle LRU models if needed. */
    fun acquire(slot: ModelSlot): ModelHandle? {
        val entry = entries[slot] ?: return null
        val toClose = mutableListOf<Pair<Entry, ModelHandle>>()
        var reserved = false
        lock.withLock {
            while (entry.loading || entry.closing) {
                try {
                    cond.await()
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return null
                }
            }

            if (entry.handle != null) {
                entry.inUse++
                entry.lastUsedAt = clock()
                return entry.handle
            }

            // Hot-swap: only one vision model stays loaded.
            if (entry.spec.slot.vlm) {
                for (other in entries.values) {
                    if (other.spec.slot != slot && other.spec.slot.vlm && other.handle != null && other.inUse == 0) {
                        detachLocked(other)?.let { toClose += it }
                    }
                }
            }

            // Evict idle models (LRU first) until the new model fits the RSS budget.
            while (totalRssBytes + entry.spec.estimatedRssBytes > maxRssBytes) {
                val candidate = entries.values
                    .filter { it.spec.slot != slot && it.handle != null && it.inUse == 0 && !it.spec.alwaysResident }
                    .minByOrNull { it.lastUsedAt }
                    ?: break
                detachLocked(candidate)?.let { toClose += it }
            }
            if (totalRssBytes + entry.spec.estimatedRssBytes <= maxRssBytes) {
                entry.loading = true
                totalRssBytes += entry.spec.estimatedRssBytes
                reserved = true
            }
        }

        // Release evicted native memory outside the lock before loading the new model.
        closeDetached(toClose)

        if (!reserved) return null

        var committed = false
        return try {
            val handle = loader(slot, entry.spec)
            lock.withLock {
                entry.lastUsedAt = clock()
                entry.handle = handle
                entry.inUse = 1
                entry.loading = false
                loadCount++
                committed = true
                cond.signalAll()
            }
            handle
        } catch (_: Exception) {
            null
        } finally {
            if (!committed) {
                lock.withLock {
                    if (entry.loading) {
                        totalRssBytes = (totalRssBytes - entry.spec.estimatedRssBytes).coerceAtLeast(0)
                        entry.loading = false
                        cond.signalAll()
                    }
                }
            }
        }
    }

    fun release(slot: ModelSlot) {
        lock.withLock {
            val entry = entries[slot] ?: return@withLock
            if (entry.inUse > 0) entry.inUse--
            entry.lastUsedAt = clock()
        }
    }

    /** Unload idle models whose idle timeout elapsed. Returns unloaded slots. */
    fun tick(): Set<ModelSlot> {
        val unloaded = mutableSetOf<ModelSlot>()
        val toClose = mutableListOf<Pair<Entry, ModelHandle>>()
        lock.withLock {
            val now = clock()
            for (entry in entries.values) {
                if (entry.handle == null) continue
                if (entry.inUse > 0 || entry.spec.alwaysResident) continue
                if (now - entry.lastUsedAt >= entry.spec.idleUnloadMs) {
                    detachLocked(entry)?.let {
                        toClose += it
                        unloaded += entry.spec.slot
                    }
                }
            }
        }
        closeDetached(toClose)
        return unloaded
    }

    /**
     * ComponentCallbacks2.onTrimMemory mirror.
     * Levels: 10 RUNNING_LOW, 15 RUNNING_CRITICAL, 40 BACKGROUND, 80 COMPLETE.
     */
    fun onTrimMemory(level: Int): Set<ModelSlot> {
        if (level < 10) return emptySet()
        val unloaded = mutableSetOf<ModelSlot>()
        val toClose = mutableListOf<Pair<Entry, ModelHandle>>()
        lock.withLock {
            when {
                level >= 80 -> for (entry in entries.values) {
                    if (entry.handle != null && entry.inUse == 0) {
                        detachLocked(entry)?.let { toClose += it; unloaded += entry.spec.slot }
                    }
                }
                level >= 40 -> for (entry in entries.values) {
                    if (entry.handle != null && entry.inUse == 0 && !entry.spec.alwaysResident) {
                        detachLocked(entry)?.let { toClose += it; unloaded += entry.spec.slot }
                    }
                }
                level >= 15 -> for (entry in entries.values) {
                    if (entry.handle != null && entry.inUse == 0 && !entry.spec.alwaysResident) {
                        detachLocked(entry)?.let { toClose += it; unloaded += entry.spec.slot }
                    }
                }
                level >= 10 -> for (entry in entries.values) {
                    if (entry.handle != null && entry.inUse == 0 && entry.spec.slot.vlm) {
                        detachLocked(entry)?.let { toClose += it; unloaded += entry.spec.slot }
                    }
                }
            }
        }
        closeDetached(toClose)
        return unloaded
    }

    /** Unloads one idle slot immediately, invoking its native release hook. */
    fun unload(slot: ModelSlot): Boolean {
        val detached = lock.withLock {
            val entry = entries[slot] ?: return false
            if (entry.handle == null || entry.inUse > 0) return false
            detachLocked(entry)
        } ?: return false
        closeDetached(listOf(detached))
        return true
    }

    fun unloadAll() {
        val toClose = mutableListOf<Pair<Entry, ModelHandle>>()
        lock.withLock {
            for (entry in entries.values) {
                if (entry.handle != null && entry.inUse == 0) {
                    detachLocked(entry)?.let { toClose += it }
                }
            }
        }
        closeDetached(toClose)
    }

    private fun detachLocked(entry: Entry): Pair<Entry, ModelHandle>? {
        val handle = entry.handle ?: return null
        entry.handle = null
        entry.closing = true
        totalRssBytes = (totalRssBytes - entry.spec.estimatedRssBytes).coerceAtLeast(0)
        unloadCount++
        return entry to handle
    }

    private fun closeDetached(detached: List<Pair<Entry, ModelHandle>>) {
        if (detached.isEmpty()) return
        for ((entry, handle) in detached) {
            try {
                runCatching { handle.close() }
            } finally {
                lock.withLock {
                    entry.closing = false
                    cond.signalAll()
                }
            }
        }
    }
}

enum class BusTask { CPU_KWS, TPU_ROUTER, TPU_VISION }

/** Strict serial bus shared by KWS audio and Tensor G6 NPU inference. */
class ModelBusScheduler {
    private val lock = ReentrantLock()
    @Volatile var current: BusTask? = null
        private set
    @Volatile var maxConcurrent = 0
        private set
    @Volatile private var aborted = false

    fun <T> runExclusive(task: BusTask, block: () -> T): T {
        lock.lock()
        try {
            maxConcurrent = maxOf(maxConcurrent, 1)
            current = task
            aborted = false
            return block()
        } finally {
            current = null
            lock.unlock()
        }
    }

    /** Immediate abort hook for in-flight NPU decoding (<150 ms). */
    fun abortInFlight() {
        aborted = true
    }

    val isAborted: Boolean get() = aborted

    fun resetAbort() {
        aborted = false
    }
}
