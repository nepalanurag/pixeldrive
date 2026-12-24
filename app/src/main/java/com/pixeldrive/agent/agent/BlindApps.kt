package com.pixeldrive.agent.agent

/** Tier 0 opaque apps: hands-free keyword swiping with zero screenshots. */
enum class BlindApp(val packages: Set<String>) {
    TIKTOK(setOf("com.zhiliaoapp.musically", "com.ss.android.ugc.trill")),
    INSTAGRAM_REELS(setOf("com.instagram.android")),
    YOUTUBE_SHORTS(setOf("com.google.android.youtube"));

    companion object {
        fun forPackage(pkg: String?): BlindApp? =
            pkg?.let { p -> entries.firstOrNull { p in it.packages } }
    }
}

enum class BlindAction { NEXT, PREVIOUS, LIKE, PAUSE, BACK, STOP }

enum class WakeWord { HEY_PIXEL, PIXEL }

enum class GestureType { SWIPE_UP, SWIPE_DOWN, DOUBLE_TAP, TAP }

data class BlindGesture(
    val type: GestureType,
    val fromX: Int,
    val fromY: Int,
    val toX: Int,
    val toY: Int,
    val durationMs: Long,
    val normalized: Boolean = true,
)

object BlindAppPolicy {
    /** 600 ms keyword cooldown prevents double swipes from one spoken word. */
    class KwsCooldown(private val cooldownMs: Long = 600L) {
        private var lastAcceptedAt = Long.MIN_VALUE

        fun tryAccept(now: Long): Boolean {
            if (lastAcceptedAt != Long.MIN_VALUE && now - lastAcceptedAt < cooldownMs) return false
            lastAcceptedAt = now
            return true
        }

        fun reset() { lastAcceptedAt = Long.MIN_VALUE }
    }

    /**
     * Guard for direct KWS actions and blind dispatch. STOP always works; denied
     * foreground apps block all other direct actions, including BACK.
     */
    fun allowsAction(foregroundDenied: Boolean, app: BlindApp?, action: BlindAction): Boolean = when {
        action == BlindAction.STOP -> true
        foregroundDenied -> false
        action == BlindAction.BACK -> true
        else -> app != null
    }

    fun parseKeyword(raw: String): BlindAction? {
        val text = CommandParser.normalize(raw).replace("@", "")
        return when (text) {
            "next", "next video", "next one", "skip", "swipe up", "up" -> BlindAction.NEXT
            "previous", "prev", "previous video", "last video", "swipe down", "down" -> BlindAction.PREVIOUS
            "like", "heart", "double tap" -> BlindAction.LIKE
            "pause", "play", "resume", "pause video", "play video" -> BlindAction.PAUSE
            "back", "go back" -> BlindAction.BACK
            "stop", "stop listening", "hands free off", "hands-free off" -> BlindAction.STOP
            else -> null
        }
    }

    /**
     * Normalize a sherpa-onnx wake-word result ("@hey_pixel", "@pixel", or BPE tokens).
     * Strictly matches Pixel wake phrases only so media words never wake command STT.
     */
    fun parseWakeWord(raw: String): WakeWord? {
        val cleaned = raw.lowercase().replace("▁", "").replace("@", "").replace("_", " ")
            .replace(Regex("\\s+"), "").trim()
        return when {
            cleaned == "heypixel" || cleaned.contains("heypixel") -> WakeWord.HEY_PIXEL
            cleaned == "pixel" -> WakeWord.PIXEL
            else -> null
        }
    }

    /**
     * Normalize a sherpa-onnx keyword result. The BPE model returns tokens such
     * as "▁N E X T" or an @keyword label; both map to a BlindAction.
     */
    fun parseKwsOutput(raw: String): BlindAction? {
        if (parseWakeWord(raw) != null) return null
        val cleaned = raw.lowercase().replace("▁", "").replace("@", "").replace(" ", "").trim()
        if (cleaned.isEmpty()) return null
        return when {
            cleaned == "next" || cleaned.contains("next") -> BlindAction.NEXT
            cleaned == "previous" || cleaned.startsWith("prev") -> BlindAction.PREVIOUS
            cleaned == "like" || cleaned.contains("like") -> BlindAction.LIKE
            cleaned == "pause" || cleaned.contains("pause") -> BlindAction.PAUSE
            cleaned == "back" || cleaned.contains("back") -> BlindAction.BACK
            cleaned == "stop" || cleaned.contains("stop") -> BlindAction.STOP
            else -> parseKeyword(raw)
        }
    }

    /**
     * Normalized 0..1000 swipe geometry. No screenshot or accessibility node is read.
     * Vertical feeds (TikTok, Reels, Shorts) advance with an upward swipe.
     */
    fun gestureFor(app: BlindApp, action: BlindAction, geometry: ScreenGeometry? = null): BlindGesture? = when (action) {
        BlindAction.NEXT -> BlindGesture(GestureType.SWIPE_UP, 500, 760, 500, 260, 220)
        BlindAction.PREVIOUS -> BlindGesture(GestureType.SWIPE_DOWN, 500, 280, 500, 760, 220)
        BlindAction.LIKE -> BlindGesture(GestureType.DOUBLE_TAP, 500, 500, 500, 500, 45)
        BlindAction.PAUSE -> BlindGesture(GestureType.TAP, 500, 500, 500, 500, 45)
        BlindAction.BACK -> null // handled by GLOBAL_ACTION_BACK
        BlindAction.STOP -> null // ends blind mode
    }
}

/**
 * Normal SpeechRecognizer stays active in every app by default. Hands-free KWS is
 * opt-in and only replaces STT inside TikTok, Instagram Reels and YouTube Shorts.
 */
object VoiceModePolicy {
    fun useBlindKws(foregroundPackage: String?, handsFreeEnabled: Boolean): Boolean =
        handsFreeEnabled && BlindApp.forPackage(foregroundPackage) != null
}

