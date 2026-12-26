package com.pixeldrive.agent.agent

/** Deterministic Tier 1A commands that never touch an AI model. */
sealed interface InstantCommand {
    data object AndroidVersion : InstantCommand
    data object BatteryLevel : InstantCommand
    data object GoBack : InstantCommand
    data object GoHome : InstantCommand
    data object NotificationPanel : InstantCommand
    data object QuickSettings : InstantCommand
    data object Recents : InstantCommand
    data object ClearAllApps : InstantCommand
    data object LockScreen : InstantCommand
    data object TakeScreenshot : InstantCommand
    data class OpenSettings(val page: SettingsPage) : InstantCommand
    data class OpenApp(val query: String) : InstantCommand
    data class NavigateMaps(
        val query: String,
        val directions: Boolean = true,
        val travelMode: String? = null,
    ) : InstantCommand
    data class WhatsAppChat(val contact: String) : InstantCommand
    data class WhatsAppCall(val contact: String) : InstantCommand
    data class SetTimer(val seconds: Int, val label: String) : InstantCommand
    data object ShowTimers : InstantCommand
    data object DismissTimer : InstantCommand
    data class SetAlarm(val hour: Int, val minute: Int) : InstantCommand
    data object ShowAlarms : InstantCommand
    data object DismissAlarm : InstantCommand
    data class CallContact(val contact: String) : InstantCommand
    data class SmsDraft(val contact: String, val message: String) : InstantCommand
    data class EmailDraft(val contact: String, val subject: String? = null, val body: String = "") : InstantCommand
    data class CalendarEvent(val title: String, val startMillis: Long, val endMillis: Long) : InstantCommand
    data class Flashlight(val on: Boolean) : InstantCommand
    data class Volume(val action: VolumeAction) : InstantCommand
    data class SetVolumePercent(val percent: Int) : InstantCommand
    data class RingerMode(val mode: RingerModeAction) : InstantCommand
    data object VideoCamera : InstantCommand
    data object SelfieCamera : InstantCommand
    data object InternetPanel : InstantCommand
    data class MediaControl(val action: MediaAction) : InstantCommand
    data class StoredIntentMatch(val intent: StoredIntent) : InstantCommand
}

enum class MediaAction { PLAY, PAUSE, PLAY_PAUSE, NEXT, PREVIOUS }
enum class VolumeAction { UP, DOWN, MUTE, UNMUTE }
enum class RingerModeAction { SILENT, VIBRATE, NORMAL }

enum class SettingsPage {
    WIFI, BLUETOOTH, DISPLAY, SOUND, BATTERY, BATTERY_SAVER, APPS, GENERAL,
    LOCATION, SECURITY, ACCESSIBILITY, ABOUT_PHONE, DATA_USAGE, NIGHT_DISPLAY, NFC,
}

/**
 * Pure parser facade for Tier 1A instant commands. All built-in and stored
 * intent matching lives in [FastIntentRegistry]; anything unknown returns null
 * and escalates.
 */
object CommandParser {
    private val nonAppOpenExact = setOf(
        "it", "this", "that", "these", "those", "this one", "that one",
        "next", "previous", "prev", "last", "first", "1st",
        "video", "clip", "reel", "short", "one", "item", "result", "option",
    )
    private val nonAppOpenDemonstrative = Regex("""^(?:this|that|these|those)\s+.+$""")
    private val nonAppOpenOrdinalItem = Regex(
        """^(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last|next|previous|prev)\s+(?:one|item|result|option|photo|picture|pic|image|video|clip|reel|short|post|tweet|thread|link|tab|email|message|chat|notification|song|track|card|place|match|story|comment|file)$"""
    )

    internal fun isNonAppOpenTarget(rawTarget: String): Boolean {
        val target = normalize(rawTarget)
        if (target in nonAppOpenExact) return true
        if (nonAppOpenDemonstrative.matches(target)) return true
        if (nonAppOpenOrdinalItem.matches(target)) return true
        return false
    }

    private val politePrefix = Regex(
        """^(?:you\s+can|can\s+you|could\s+you|would\s+you|please|just)\s+(?=\S)""",
        RegexOption.IGNORE_CASE,
    )

    fun normalize(raw: String): String = raw.trim().lowercase()
        .replace(Regex("""[!?,.;:]+$"""), "")
        .replace(Regex("""\s+"""), " ")
        .trim()

    /** Strips leading conversational wrappers ("you can ", "can you ", "could you ", "please ", "just "). */
    fun stripPolitePrefix(raw: String): String {
        var out = raw.trim()
        while (true) {
            val next = politePrefix.replaceFirst(out, "").trim()
            if (next == out) break
            out = next
        }
        return out
    }

    fun parse(
        raw: String,
        storedIntents: List<StoredIntent> = emptyList(),
        contacts: ContactIndex = ContactIndex.EMPTY,
        nowMillis: Long = System.currentTimeMillis(),
    ): InstantCommand? {
        val parsed = FastIntentRegistry.parse(raw, storedIntents, contacts, nowMillis)
        if (parsed is InstantCommand.OpenApp && isNonAppOpenTarget(parsed.query)) {
            return null
        }
        return parsed
    }

    fun durationSeconds(value: Double, unit: String): Int {
        val factor = when {
            unit.startsWith("h") -> 3600.0
            unit.startsWith("m") -> 60.0
            else -> 1.0
        }
        return Math.round(value * factor).toInt()
    }
}

/**
 * Lightweight app-aware ASR phonetic normalizer run before CommandParser.
 * Only repairs high-confidence app-scoped homophones observed on-device.
 */
object AsrNormalizer {
    private val leadingTabSlip = Regex(
        """^tab\s+(?!(?:bar|key|switch|switcher|list|view|menu)\b)""",
        RegexOption.IGNORE_CASE,
    )
    private val leadingHopingSlip = Regex(
        """^hoping\s+(?=(?:the|that|this|my|a|an|first|1st|second|2nd|third|3rd|last|tweet|post|photo|picture|pic|video|chat|message|thread|item|settings|camera|photos|youtube|whatsapp|twitter|maps|chrome)\b)""",
        RegexOption.IGNORE_CASE,
    )
    private val universalToItTweet = Regex(
        """^((?:open|tap|click|read|view|like|unlike|repost|retweet|bookmark|reply(?:\s+to)?)\s+(?:on\s+)?(?:that|this)(?:\s+(?:first|1st|second|last))?)\s+to\s+it\b""",
        RegexOption.IGNORE_CASE,
    )
    private val tapOkaySlip = Regex(
        """^(tap|click|press|hit|select)\s+(?:on\s+)?okay$""",
        RegexOption.IGNORE_CASE,
    )
    private val twitterDemoTweetSlip = Regex("""\b(that|this)\s+(?:wait|to\s+it|to\s+eat)\b""", RegexOption.IGNORE_CASE)
    private val twitterToIt = Regex("""\bto\s+(?:it|eat)\b""", RegexOption.IGNORE_CASE)
    private val showPhotoSlip = Regex("""\bso\s+(photos?|pictures?|pics?)\b""", RegexOption.IGNORE_CASE)

    fun normalize(raw: String, foregroundPackage: String?): String {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return trimmed
        val pkg = foregroundPackage.orEmpty().lowercase()
        var out = trimmed
        out = leadingTabSlip.replaceFirst(out, "tap ")
        out = leadingHopingSlip.replaceFirst(out, "open ")
        if (pkg.isEmpty() || pkg == "com.twitter.android" || pkg.endsWith(".twitter.android") || pkg == "com.x.android") {
            out = universalToItTweet.replace(out) { m -> "${m.groupValues[1]} tweet" }
        }
        out = tapOkaySlip.replace(out) { m -> "${m.groupValues[1]} ok" }
        if (pkg == "com.twitter.android" || pkg.endsWith(".twitter.android")) {
            out = twitterDemoTweetSlip.replace(out) { m -> "${m.groupValues[1]} tweet" }
            out = twitterToIt.replace(out, "tweet")
        }
        if (pkg.contains("camera") || pkg.contains("photos")) {
            out = showPhotoSlip.replace(out) { m -> "show ${m.groupValues[1]}" }
        }
        return out
    }
}

/**
 * Short-term conversational verb carry-over for follow-ups like "this one as well"
 * or "do it again" inside the same foreground app within [WINDOW_MS]. Resolved
 * commands re-enter submit() and ConfirmationPolicy normally.
 */
object VerbCarryOver {
    const val WINDOW_MS = 20_000L

    private val carryPhrases = Regex(
        """^(?:(?:and\s+)?(?:this|that)\s+one\s+(?:as\s+well|too|also)|same\s+thing|do\s+(?:it|that)\s+again|repeat\s+(?:it|that))$""",
        RegexOption.IGNORE_CASE,
    )
    private val leadingVerbRegex = Regex(
        """^(?:please\s+|can\s+you\s+|could\s+you\s+)?(delete|remove|trash|erase|archive|like|unlike|bookmark|save|mute|unmute|share|pin|unpin|hide|block|report|star|flag|open|tap|click)\b""",
        RegexOption.IGNORE_CASE,
    )

    fun isCarryOverPhrase(raw: String): Boolean =
        carryPhrases.matches(CommandParser.normalize(raw))

    fun extractVerb(goal: String): String? =
        leadingVerbRegex.find(CommandParser.normalize(goal))?.groupValues?.get(1)?.lowercase()

    fun resolve(
        raw: String,
        lastVerb: String?,
        lastPackage: String?,
        currentPackage: String?,
        elapsedMs: Long,
    ): String? {
        if (!isCarryOverPhrase(raw)) return null
        val verb = lastVerb?.trim()?.lowercase()?.takeIf { it.isNotEmpty() } ?: return null
        if (lastPackage.isNullOrBlank() || lastPackage != currentPackage) return null
        if (elapsedMs !in 0L..WINDOW_MS) return null
        return "$verb this one"
    }
}
