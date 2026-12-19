package com.pixeldrive.agent

/** One Start tap can resume once, even if Android sends several service callbacks. */
internal class ControlsWait(var deadline: Long = 0L) {
    enum class Result { IDLE, ENABLE, WAIT, READY, TIMEOUT }

    fun begin(now: Long) {
        deadline = now + RECONNECT_MS
    }

    fun advance(now: Long, connected: Boolean, enabled: Boolean): Result {
        val result = when {
            deadline == 0L -> Result.IDLE
            !enabled -> Result.ENABLE
            now >= deadline -> Result.TIMEOUT
            connected -> Result.READY
            else -> Result.WAIT
        }
        if (result != Result.WAIT) deadline = 0L
        return result
    }

    private companion object {
        const val RECONNECT_MS = 5_000L
    }
}
