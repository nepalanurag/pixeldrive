package com.pixeldrive.agent.agent

data class TriggerConditions(
    val screenInteractive: Boolean,
    val keyguardLocked: Boolean,
    val proximityCovered: Boolean,
)

/** False-trigger-proof Quick Tap guard. */
object TriggerGuard {
    fun allowQuickTap(conditions: TriggerConditions): Boolean =
        conditions.screenInteractive && !conditions.keyguardLocked && !conditions.proximityCovered

    fun denyReason(conditions: TriggerConditions): String? = when {
        !conditions.screenInteractive -> "Screen is off"
        conditions.keyguardLocked -> "Screen is locked"
        conditions.proximityCovered -> "Proximity sensor is covered"
        else -> null
    }
}

/** Dismiss the pill silently after the configured quiet interval (default 12 s). */
class SilenceTracker(private val silenceMs: Long = 12_000L) {
    private var lastSpeechAt: Long? = null
    private var listening = false

    fun start(now: Long) {
        listening = true
        lastSpeechAt = now
    }

    fun onSpeech(at: Long) {
        if (listening) lastSpeechAt = at
    }

    fun isListening(): Boolean = listening

    fun elapsedSinceSpeech(now: Long): Long = lastSpeechAt?.let { (now - it).coerceAtLeast(0) } ?: 0L

    fun shouldDismiss(now: Long): Boolean =
        listening && lastSpeechAt != null && now - lastSpeechAt!! >= silenceMs

    /** Returns true once when the silence threshold is crossed. */
    fun dismissIfSilent(now: Long): Boolean {
        if (!shouldDismiss(now)) return false
        listening = false
        return true
    }

    fun stop() {
        listening = false
        lastSpeechAt = null
    }
}

data class CancelSignal(val cancelled: Boolean, val latencyMs: Long, val token: Long)

/**
 * Human takeover. Any touch interaction or Stop tap invalidates the active
 * action token immediately, so in-flight decoding cannot dispatch a gesture.
 */
class TakeoverController(private val maxCancelMs: Long = 150L) {
    private var token = 0L
    private var startedAt = 0L
    private var active = false
    private var suppressTouchUntilMs = Long.MIN_VALUE

    fun beginAction(now: Long): Long {
        token++
        startedAt = now
        active = true
        return token
    }

    /** Suppresses PixelDrive's own overlay Send tap / IME-dismiss touches briefly. */
    fun suppressTouchFor(now: Long, durationMs: Long = OVERLAY_SEND_GRACE_MS) {
        val until = now + durationMs.coerceAtLeast(0L)
        if (until > suppressTouchUntilMs) suppressTouchUntilMs = until
    }

    fun isTouchSuppressed(now: Long): Boolean =
        suppressTouchUntilMs != Long.MIN_VALUE && now < suppressTouchUntilMs

    fun isCurrent(actionToken: Long): Boolean = actionToken == token

    /** Call from onAccessibilityEvent(TYPE_TOUCH_INTERACTION_START). */
    fun onUserTouch(now: Long, force: Boolean = false): CancelSignal {
        if (!force && isTouchSuppressed(now)) {
            return CancelSignal(false, 0L, token)
        }
        val wasActive = active
        val latency = if (wasActive) (now - startedAt).coerceAtLeast(0) else 0L
        token++ // invalidate all older work at once
        active = false
        return CancelSignal(wasActive, latency, token)
    }

    /** Returns false if the action was pre-empted while it was in flight. */
    fun finishAction(actionToken: Long): Boolean {
        if (actionToken != token) return false
        active = false
        return true
    }

    fun isActive(): Boolean = active
    fun cancellationBudgetMs(): Long = maxCancelMs

    companion object {
        const val OVERLAY_SEND_GRACE_MS = 600L
    }
}

private const val KEYCODE_VOLUME_DOWN = 25
private const val KEYCODE_VOLUME_UP = 24

/**
 * Pure-JVM policy for the physical Volume-Down kill switch.
 * When idle (`!isBusy`), returns `consume = false` immediately so media volume and shortcuts work natively.
 * When busy, consumes both ACTION_DOWN (0) and ACTION_UP (1) for KEYCODE_VOLUME_DOWN and triggers abort on DOWN.
 */
object VolumeDownKillSwitch {
    data class Decision(val consume: Boolean, val triggerAbort: Boolean)

    fun evaluate(isBusy: Boolean, keyCode: Int, action: Int): Decision {
        if (!isBusy || keyCode != KEYCODE_VOLUME_DOWN) return Decision(consume = false, triggerAbort = false)
        return Decision(consume = true, triggerAbort = action == 0)
    }
}

/** Optional Vol Up + Vol Down chord trigger handled by the AccessibilityService. */
class VolumeChordDetector(private val windowMs: Long = 600L) {
    private var upAt = Long.MIN_VALUE
    private var downAt = Long.MIN_VALUE

    /** @param action 0 = ACTION_DOWN, 1 = ACTION_UP. */
    fun onKey(keyCode: Int, action: Int, now: Long): Boolean {
        if (action != 0) return false
        return when (keyCode) {
            KEYCODE_VOLUME_UP -> {
                upAt = now
                downAt != Long.MIN_VALUE && now - downAt in 0..windowMs
            }
            KEYCODE_VOLUME_DOWN -> {
                downAt = now
                upAt != Long.MIN_VALUE && now - upAt in 0..windowMs
            }
            else -> false
        }
    }

    fun reset() {
        upAt = Long.MIN_VALUE
        downAt = Long.MIN_VALUE
    }
}
