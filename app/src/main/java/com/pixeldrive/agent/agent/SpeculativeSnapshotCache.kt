package com.pixeldrive.agent.agent

/**
 * Short-lived cache for the accessibility tree prefetched while the user is
 * still speaking. Prefetch is throttled to once per 400 ms and a snapshot is
 * valid for 800 ms on the same foreground package.
 */
class SpeculativeSnapshotCache(
    private val minIntervalMs: Long = 400L,
    private val maxAgeMs: Long = 800L,
) {
    private data class Entry(val packageName: String?, val nodes: List<PickNode>, val at: Long)

    private var lastPrefetchAt: Long? = null
    private var entry: Entry? = null

    @Synchronized
    fun shouldPrefetch(now: Long): Boolean {
        val last = lastPrefetchAt ?: return true
        return now - last >= minIntervalMs
    }

    @Synchronized
    fun markPrefetched(now: Long) {
        lastPrefetchAt = now
    }

    @Synchronized
    fun store(packageName: String?, nodes: List<PickNode>, now: Long) {
        if (nodes.isNotEmpty()) entry = Entry(packageName, nodes, now)
    }

    /** Returns and consumes a fresh snapshot for [packageName], or null. */
    @Synchronized
    fun take(packageName: String?, now: Long): List<PickNode>? {
        val current = entry ?: return null
        entry = null
        if (current.packageName != packageName) return null
        val age = now - current.at
        if (age !in 0..maxAgeMs) return null
        return current.nodes
    }

    @Synchronized
    fun clear() {
        entry = null
        lastPrefetchAt = null
    }
}
