package com.pixeldrive.agent.agent

import kotlinx.coroutines.delay

/**
 * Two-phase monotonic screen-settle waiter.
 *
 * Adapted from fullselfbrowsing/FSB `act/SettledWait.kt` (MIT License):
 * https://github.com/fullselfbrowsing/FSB
 *
 * Phase 1 (when [baseline] is provided): waits up to [firstChangeMs] for the first
 * non-empty snapshot whose signature differs from [baseline].
 * Phase 2: waits until the snapshot stays unchanged for [quietMs] using a monotonic
 * nanosecond clock, truncating the final sleep right to the end of [quietMs] instead
 * of overshooting by a full [sampleMs] poll interval. Transient empty reads never
 * overwrite [lastGood] or mask a real UI change.
 */
class SettledWait(
    private val nowNs: () -> Long = { System.nanoTime() },
    private val sleepMs: suspend (Long) -> Unit = { delay(it) },
) {
    data class Snapshot<T>(val signature: String, val value: T)

    data class Outcome<T>(
        val signature: String?,
        val value: T?,
        val changedFromBaseline: Boolean,
        val settled: Boolean,
        val elapsedMs: Long,
        val polls: Int,
    )

    suspend fun <T> await(
        baseline: String? = null,
        maxWaitMs: Long = DEFAULT_MAX_WAIT_MS,
        firstChangeMs: Long = DEFAULT_FIRST_CHANGE_MS,
        quietMs: Long = DEFAULT_QUIET_MS,
        sampleMs: Long = DEFAULT_SAMPLE_MS,
        read: suspend () -> Snapshot<T>?,
    ): Outcome<T> {
        val startNs = nowNs()
        val deadlineNs = startNs + maxWaitMs.coerceAtLeast(0L) * NS_PER_MS
        val firstChangeDeadlineNs = startNs + firstChangeMs.coerceIn(0L, maxWaitMs.coerceAtLeast(0L)) * NS_PER_MS
        val quietNs = quietMs.coerceAtLeast(0L) * NS_PER_MS
        val sample = sampleMs.coerceAtLeast(1L)

        var lastGood: Snapshot<T>? = null
        var sawChange = baseline == null
        var lastChangeNs = startNs
        var polls = 0

        while (true) {
            val current = read()
            polls++
            val now = nowNs()

            if (current != null && current.signature.isNotEmpty()) {
                val prev = lastGood
                if (prev == null) {
                    lastGood = current
                    if (baseline != null && current.signature != baseline) {
                        sawChange = true
                        lastChangeNs = now
                    } else if (baseline == null) {
                        lastChangeNs = now
                    }
                } else if (current.signature != prev.signature) {
                    lastGood = current
                    if (baseline == null || current.signature != baseline) {
                        sawChange = true
                    }
                    lastChangeNs = now
                }
            }

            if (sawChange && lastGood != null) {
                val quietElapsedNs = now - lastChangeNs
                if (quietElapsedNs >= quietNs) {
                    return Outcome(
                        signature = lastGood.signature,
                        value = lastGood.value,
                        changedFromBaseline = baseline != null && lastGood.signature != baseline,
                        settled = true,
                        elapsedMs = (now - startNs) / NS_PER_MS,
                        polls = polls,
                    )
                }
            }

            if (now >= deadlineNs) {
                return Outcome(
                    signature = lastGood?.signature,
                    value = lastGood?.value,
                    changedFromBaseline = baseline != null && lastGood != null && lastGood.signature != baseline,
                    settled = false,
                    elapsedMs = (now - startNs) / NS_PER_MS,
                    polls = polls,
                )
            }

            if (!sawChange && now >= firstChangeDeadlineNs) {
                return Outcome(
                    signature = lastGood?.signature,
                    value = lastGood?.value,
                    changedFromBaseline = false,
                    settled = lastGood != null,
                    elapsedMs = (now - startNs) / NS_PER_MS,
                    polls = polls,
                )
            }

            val remainingTotalMs = ((deadlineNs - now) + NS_PER_MS - 1L) / NS_PER_MS
            val targetSleepMs = if (sawChange && lastGood != null) {
                val remainingQuietMs = ((quietNs - (now - lastChangeNs)) + NS_PER_MS - 1L) / NS_PER_MS
                minOf(sample, remainingQuietMs.coerceAtLeast(1L), remainingTotalMs.coerceAtLeast(1L))
            } else {
                val remainingFirstMs = ((firstChangeDeadlineNs - now) + NS_PER_MS - 1L) / NS_PER_MS
                minOf(sample, remainingFirstMs.coerceAtLeast(1L), remainingTotalMs.coerceAtLeast(1L))
            }
            sleepMs(targetSleepMs.coerceAtLeast(1L))
        }
    }

    companion object {
        const val DEFAULT_MAX_WAIT_MS = 900L
        const val DEFAULT_FIRST_CHANGE_MS = 320L
        const val DEFAULT_QUIET_MS = 140L
        const val DEFAULT_SAMPLE_MS = 45L
        private const val NS_PER_MS = 1_000_000L

        /** Virtual-clock instance for deterministic, zero-wall-time JVM unit tests. */
        fun virtualClock(): Pair<SettledWait, () -> Long> {
            var virtualNs = 0L
            val waiter = SettledWait(
                nowNs = { virtualNs },
                sleepMs = { ms -> virtualNs += ms.coerceAtLeast(0L) * NS_PER_MS },
            )
            return waiter to { virtualNs / NS_PER_MS }
        }
    }
}
