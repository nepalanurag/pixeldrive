package com.pixeldrive.agent.agent

import java.util.Locale

/** Text-only episodic record of a single verified successful turn (zero screenshots stored). */
data class Episode(
    val app: String,
    val screenType: String,
    val entityTitle: String?,
    val visibleTabs: List<String>,
    val lastCommand: String,
    val outcome: String,
)

/**
 * Fixed-capacity text-only ring buffer carrying short-term active screen context
 * across follow-up commands (e.g., "go to this", "show me the menu", "check reviews").
 * Only updated on verified SUCCESS outcomes.
 */
class EpisodicMemory(private val maxTurns: Int = 4) {
    private val ring = ArrayDeque<Episode>()

    fun recordSuccess(
        app: String,
        screenType: String,
        entityTitle: String?,
        visibleTabs: List<String>,
        lastCommand: String,
        outcome: String,
    ) {
        val cleanApp = app.trim().take(48)
        val cleanType = screenType.trim().take(32).ifEmpty { "screen" }
        val cleanEntity = entityTitle?.replace(Regex("\\s+"), " ")?.trim()?.take(64)?.takeIf { it.isNotEmpty() }
        val cleanTabs = visibleTabs.map { it.trim().take(24) }.filter { it.isNotEmpty() }.distinct().take(6)
        val cleanCmd = lastCommand.replace(Regex("\\s+"), " ").trim().take(80)
        val cleanOutcome = outcome.replace(Regex("\\s+"), " ").trim().take(64)
        ring.addLast(Episode(cleanApp, cleanType, cleanEntity, cleanTabs, cleanCmd, cleanOutcome))
        while (ring.size > maxTurns.coerceAtLeast(1)) {
            ring.removeFirst()
        }
    }

    fun latest(): Episode? = ring.lastOrNull()

    fun all(): List<Episode> = ring.toList()

    fun clear() = ring.clear()

    /** Compact ~150-200 token block injected into TpuRouter and LiteRtVisionEngine prompts. */
    fun formatBlock(
        maxChars: Int = 600,
        currentApp: String? = null,
        goal: String = "",
    ): String {
        val cur = latest() ?: return ""
        if (!currentApp.isNullOrBlank() &&
            !cur.app.equals(currentApp, ignoreCase = true) &&
            !DeicticResolver.isDeicticEntityQuery(goal) &&
            !DeicticResolver.isDeicticNavigation(goal)
        ) {
            return ""
        }
        val sb = StringBuilder()
        sb.append("app=").append(cur.app)
        sb.append(" type=").append(cur.screenType)
        if (!cur.entityTitle.isNullOrBlank()) sb.append(" entity=\"").append(cur.entityTitle).append('"')
        if (cur.visibleTabs.isNotEmpty()) sb.append(" tabs=").append(cur.visibleTabs.joinToString("/"))
        sb.append(" last=\"").append(cur.lastCommand).append(" -> ").append(cur.outcome).append('"')
        if (ring.size > 1) {
            val earlier = ring.dropLast(1).joinToString("; ") {
                val e = it.entityTitle?.let { t -> "[$t]" }.orEmpty()
                "${it.app}$e:${it.lastCommand.take(28)}"
            }
            if (earlier.isNotEmpty() && sb.length + earlier.length + 10 <= maxChars) {
                sb.append(" prev=").append(earlier)
            }
        }
        return sb.toString().take(maxChars)
    }
}

/** Pure-JVM deictic phrase & active-screen classifier. */
object DeicticResolver {
    private val deicticPlaces = setOf(
        "this", "here", "that", "it", "there",
        "this place", "this restaurant", "this store", "this shop", "this cafe",
        "this spot", "this location", "that place", "that restaurant", "that store",
        "this one", "that one", "current place", "current location",
    )
    private val deicticNavRegex = Regex(
        """^(?:(?:go|navigate|drive|take\s+me|get\s+directions|show\s+directions|directions|route)\s+(?:to\s+)?)(this|here|that|it|there|this\s+(?:place|restaurant|store|shop|cafe|spot|location)|that\s+(?:place|restaurant|store)|this\s+one|that\s+one)$"""
    )
    private val deicticEntityRegex = Regex(
        """\b(?:menu|reviews?|photos?|board|hours?|directions|about|updates?|ratings?|prices?)\b"""
    )
    private val knownTabLabels = setOf(
        "overview", "menu", "reviews", "photos", "about", "updates",
        "directions", "start", "call", "save", "share", "posts",
        "replies", "media", "likes", "highlights", "videos", "shorts",
    )

    fun isDeicticPlace(raw: String): Boolean {
        val norm = raw.lowercase(Locale.ROOT)
            .replace(Regex("[.!?,'\"]+"), "")
            .replace(Regex("\\s+"), " ")
            .trim()
            .removePrefix("the ")
            .removePrefix("to ")
            .trim()
        return norm in deicticPlaces
    }

    fun isDeicticNavigation(raw: String): Boolean {
        val norm = CommandParser.stripPolitePrefix(
            raw.lowercase(Locale.ROOT)
                .replace(Regex("[.!?,'\"]+"), "")
                .replace(Regex("\\s+"), " ")
                .trim()
        )
        return deicticNavRegex.matches(norm)
    }

    fun isDeicticEntityQuery(raw: String): Boolean =
        deicticEntityRegex.containsMatchIn(raw.lowercase(Locale.ROOT))

    fun extractVisibleTabs(nodes: List<PickNode>): List<String> =
        nodes.mapNotNull { n ->
            val l = n.label.trim()
            if (l.lowercase(Locale.ROOT) in knownTabLabels) l else null
        }.distinct().take(6)

    fun inferScreenType(appPkg: String?, title: String?, tabs: List<String>): String {
        val pkg = appPkg.orEmpty().lowercase(Locale.ROOT)
        val t = title.orEmpty().lowercase(Locale.ROOT)
        val tabSet = tabs.map { it.lowercase(Locale.ROOT) }.toSet()
        return when {
            pkg.contains("maps") && ("directions" in tabSet || "menu" in tabSet || "reviews" in tabSet) -> "place_card"
            pkg.contains("photos") || t.contains("photo") -> "photo_viewer"
            pkg.contains("settings") -> "settings"
            pkg.contains("whatsapp") || pkg.contains("messaging") -> "chat"
            pkg.contains("twitter") || pkg.contains("reddit") || pkg.contains("instagram") -> "feed"
            "posts" in tabSet || "replies" in tabSet -> "profile_or_feed"
            else -> "screen"
        }
    }
}
