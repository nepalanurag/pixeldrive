package com.pixeldrive.agent.agent

import java.util.Locale

/** One raw authority entry extracted from an Android IntentFilter. */
internal data class RawDeepLinkAuthority(
    val host: String?,
    val wildcard: Boolean = false,
)

/** Raw data extracted from an Android IntentFilter before pure normalization. */
internal data class RawDeepLinkFilter(
    val schemes: List<String?> = emptyList(),
    val authorities: List<RawDeepLinkAuthority> = emptyList(),
)

/** One normalized scheme/host pair produced by filter parsing. */
internal data class DeepLinkFilterMatch(
    val scheme: String,
    val host: String?,
)

/** One launcher activity supplied by a [PhoneIndexSource]. */
internal data class LauncherAppEntry(
    val packageName: String,
    val activityName: String?,
    val label: String,
)

/** One ACTION_VIEW activity resolved by a [PhoneIndexSource]. */
internal data class ResolvedDeepLinkActivity(
    val packageName: String,
    val activityName: String?,
    val filter: RawDeepLinkFilter?,
)

/** Platform seam so PhoneIndex refresh and discovery rules are testable on the host JVM. */
internal interface PhoneIndexSource {
    fun launcherApps(): List<LauncherAppEntry>
    fun applicationLabel(packageName: String): String
    fun resolveDeepLink(queryUri: String, category: String): List<ResolvedDeepLinkActivity>
}

/**
 * Pure deep-link discovery rules: filter parsing, category variants, candidate
 * scheme/host generation, and deduplicated query construction. No Android calls.
 */
internal object DeepLinkDiscoveryRules {
    const val CATEGORY_BROWSABLE = "android.intent.category.BROWSABLE"
    const val CATEGORY_DEFAULT = "android.intent.category.DEFAULT"
    val CATEGORY_VARIANTS: List<String> = listOf(CATEGORY_BROWSABLE, CATEGORY_DEFAULT)

    private val COMMON_DEEP_LINK_SCHEMES = listOf(
        "http", "https", "geo", "mailto", "tel", "sms", "smsto", "market",
        "whatsapp", "instagram", "tiktok", "youtube", "vnd.youtube", "spotify", "maps",
        "google.navigation", "fb", "twitter", "snapchat", "telegram", "signal", "reddit",
        "linkedin", "discord", "slack", "twitch", "pinterest", "audible", "kindle",
        "amazon", "flipkart", "calendar", "clock", "camera", "photos",
        "settings", "drive", "gmail", "chrome", "fb-messenger", "messenger",
    )
    private val COMMON_DEEP_LINK_HOSTS = listOf(
        "www.instagram.com", "instagram.com", "www.youtube.com", "youtube.com", "youtu.be",
        "www.tiktok.com", "tiktok.com", "wa.me", "api.whatsapp.com", "www.whatsapp.com",
        "open.spotify.com", "spotify.com", "maps.google.com", "maps.app.goo.gl", "goo.gl",
        "www.facebook.com", "m.facebook.com", "fb.com", "twitter.com", "x.com",
        "www.linkedin.com", "www.amazon.com", "www.flipkart.com", "www.reddit.com",
        "www.snapchat.com", "t.me", "telegram.me", "signal.me",
        "www.google.com", "google.com", "play.google.com",
        "www.netflix.com", "www.uber.com", "www.zomato.com", "www.swiggy.com",
        "www.myntra.com", "www.booking.com", "www.airbnb.com",
        "discord.com", "www.discord.com", "www.twitch.tv",
    )
    private val GENERIC_SCHEME_WORDS = setOf(
        "com", "org", "net", "android", "google", "apps", "app", "mobile", "official",
        "the", "user", "client",
    )
    private val NON_SCHEME_CHAR = Regex("[^a-z0-9+.-]")
    private val NON_ALNUM = Regex("[^a-z0-9]")
    private val WHITESPACE = Regex("""\s+""")

    fun normalizeSchemes(raw: Iterable<String?>): List<String> =
        raw.mapNotNull { value ->
            value?.trim()?.lowercase(Locale.ROOT)
                ?.takeIf { FastIntentRegistry.isSafeDeepLinkScheme(it) }
        }.distinct()

    fun normalizeHosts(raw: Iterable<RawDeepLinkAuthority>): List<String?> {
        val out = linkedSetOf<String?>()
        for (authority in raw) {
            val rawHost = authority.host?.trim()?.lowercase(Locale.ROOT).orEmpty()
            if (rawHost.isEmpty() || rawHost.contains("..") || FastIntentRegistry.containsControlChars(rawHost)) continue
            val bareHost = when {
                rawHost.startsWith("*.") -> rawHost.substring(2)
                rawHost.startsWith(".") -> rawHost.substring(1)
                else -> rawHost
            }
            if (!FastIntentRegistry.isValidHost(bareHost, allowWildcard = false, requireDot = false)) continue
            val wildcard = authority.wildcard || rawHost.startsWith(".") || rawHost.startsWith("*.")
            out.add(if (wildcard) "*.$bareHost" else bareHost)
        }
        return out.toList()
    }

    fun parseFilter(
        filter: RawDeepLinkFilter?,
        fallbackScheme: String,
        fallbackHost: String?,
    ): List<DeepLinkFilterMatch> {
        val safeFallbackScheme = fallbackScheme.trim().lowercase(Locale.ROOT)
            .takeIf { FastIntentRegistry.isSafeDeepLinkScheme(it) }
        val schemes = if (filter == null) {
            listOfNotNull(safeFallbackScheme)
        } else {
            normalizeSchemes(filter.schemes).ifEmpty { listOfNotNull(safeFallbackScheme) }
        }
        if (schemes.isEmpty()) return emptyList()
        val hosts: List<String?> = if (filter == null) {
            val cleanHost = fallbackHost?.trim()?.lowercase(Locale.ROOT)
                ?.takeIf { FastIntentRegistry.isValidHost(it, allowWildcard = false, requireDot = false) }
            listOf(cleanHost)
        } else {
            normalizeHosts(filter.authorities).ifEmpty { listOf(null) }
        }
        return schemes.flatMap { effectiveScheme ->
            hosts.map { host -> DeepLinkFilterMatch(effectiveScheme, host) }
        }
    }

    fun candidateSchemes(app: PhoneApp): List<String> {
        if (app.packageName.isBlank() || FastIntentRegistry.isDeniedPackage(app.packageName)) return emptyList()
        val out = linkedSetOf<String>()
        fun add(raw: String) {
            val scheme = NON_SCHEME_CHAR.replace(raw.lowercase(Locale.ROOT), "")
            if (scheme !in GENERIC_SCHEME_WORDS && FastIntentRegistry.isSafeDeepLinkScheme(scheme)) {
                out.add(scheme)
            }
        }
        add(app.packageName.substringAfterLast('.'))
        app.packageName.split('.').forEach(::add)
        add(WHITESPACE.replace(app.label, ""))
        return out.toList()
    }

    fun candidateHosts(app: PhoneApp): List<String> {
        if (app.packageName.isBlank() || FastIntentRegistry.isDeniedPackage(app.packageName)) return emptyList()
        val out = linkedSetOf<String>()
        fun add(raw: String) {
            val token = NON_ALNUM.replace(raw.lowercase(Locale.ROOT), "")
            if (token.length in 3..32 && token !in GENERIC_SCHEME_WORDS) {
                out.add("$token.com")
                out.add("www.$token.com")
            }
        }
        add(app.packageName.substringAfterLast('.'))
        add(app.label)
        return out.toList()
    }

    fun queryUris(apps: Collection<PhoneApp>): List<String> {
        val queryUris = linkedSetOf<String>()
        // Common schemes are probed with two harmless hosts so host-specific
        // custom-scheme filters (for example whatsapp://send) are found too.
        for (scheme in COMMON_DEEP_LINK_SCHEMES) {
            queryUris.add("$scheme://open")
            queryUris.add("$scheme://send")
        }
        for (app in apps) {
            if (app.packageName.isBlank() || FastIntentRegistry.isDeniedPackage(app.packageName)) continue
            for (scheme in candidateSchemes(app)) queryUris.add("$scheme://open")
            for (host in candidateHosts(app)) queryUris.add("https://$host")
        }
        // Host-specific app links need a real host to match their intent filter.
        for (host in COMMON_DEEP_LINK_HOSTS) queryUris.add("https://$host")
        return queryUris.toList()
    }
}

/** One verified deep-link template discovered for an installed package. */
data class VerifiedDeepLinkEntry(
    val packageName: String,
    val uriTemplate: String,
    val description: String,
    val afterFiringNote: String = "",
    val embedding: FloatArray = FloatArray(0),
)

/**
 * GUI-Hopper-style Reciprocal Rank Fusion (RRF) retriever over verified deep links.
 * Restricts candidates to [targetPackage] when provided, fuses lexical BM25-like overlap
 * with optional embedding cosine similarity, and caps results at [topK] (default 10)
 * so small models never drown in full-catalog noise.
 */
object DeepLinkRetriever {
    private const val RRF_K = 60.0
    private const val MAX_DIRECT_JUMP_GOAL_LENGTH = 200
    private val WHITESPACE_REGEX = Regex("""\s+""")
    private val RISKY_GOAL_REGEX = Regex(
        """(?i)\b(?:send|reply|post|tweet|comment|delete|remove|call|block|unfollow)\b"""
    )
    private val MULTI_STEP_REGEX = Regex("""(?i)\b(?:then|after\s+that)\b""")
    private val OPEN_VERB_REGEX = Regex("""(?i)\b(?:open|show|go\s+to|check|view|launch)\b""")
    private val STATIC_STOP_TOKENS = setOf(
        "open", "feed", "youtube", "twitter", "instagram", "tiktok", "spotify", "reddit",
    )

    private fun tokenize(text: String): Set<String> {
        val out = LinkedHashSet<String>()
        val len = text.length
        var start = -1
        for (i in 0..len) {
            val ch = if (i < len) text[i] else ' '
            val isWord = ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9'
            if (isWord) {
                if (start < 0) start = i
            } else if (start >= 0) {
                if (i - start >= 2) {
                    out.add(text.substring(start, i).lowercase(Locale.ROOT))
                }
                start = -1
            }
        }
        return out
    }

    private fun lexicalScore(queryTokens: Set<String>, entry: VerifiedDeepLinkEntry): Double {
        if (queryTokens.isEmpty()) return 0.0
        val docTokens = tokenize("${entry.description} ${entry.uriTemplate} ${entry.afterFiringNote}")
        if (docTokens.isEmpty()) return 0.0
        var hits = 0.0
        for (qt in queryTokens) {
            when {
                qt in docTokens -> hits += 1.0
                qt.length >= 4 && docTokens.any { it.startsWith(qt) || qt.startsWith(it) } -> hits += 0.6
            }
        }
        return hits / queryTokens.size
    }

    fun retrieve(
        goal: String,
        catalog: List<VerifiedDeepLinkEntry>,
        targetPackage: String? = null,
        goalEmbedding: FloatArray = FloatArray(0),
        topK: Int = 10,
    ): List<VerifiedDeepLinkEntry> {
        if (catalog.isEmpty() || topK <= 0) return emptyList()
        if (goal.isBlank() && goalEmbedding.isEmpty()) return emptyList()
        val hasTarget = !targetPackage.isNullOrBlank()
        if (hasTarget && FastIntentRegistry.isDeniedPackage(targetPackage)) return emptyList()
        val scoped = catalog.filter { entry ->
            (!hasTarget || entry.packageName.equals(targetPackage, ignoreCase = true)) &&
                !FastIntentRegistry.isDeniedPackage(entry.packageName) &&
                FastIntentRegistry.isSafeDeepLinkTemplate(entry.uriTemplate)
        }
        if (scoped.isEmpty()) return emptyList()
        val qTokens = tokenize(goal)
        val lexRankMap = HashMap<VerifiedDeepLinkEntry, Int>(scoped.size)
        if (qTokens.isNotEmpty()) {
            val lexRanked = scoped
                .mapNotNull { entry ->
                    val score = lexicalScore(qTokens, entry)
                    if (score > 0.0) entry to score else null
                }
                .sortedByDescending { it.second }
            lexRanked.forEachIndexed { idx, (entry, _) -> lexRankMap[entry] = idx + 1 }
        }
        val semRankMap = HashMap<VerifiedDeepLinkEntry, Int>()
        if (goalEmbedding.isNotEmpty()) {
            val semRanked = scoped
                .filter { it.embedding.isNotEmpty() && it.embedding.size == goalEmbedding.size }
                .map { it to com.pixeldrive.agent.agent.skill.EmbeddingCodec.cosine(goalEmbedding, it.embedding) }
                .filter { it.second > 0.25 }
                .sortedByDescending { it.second }
            semRanked.forEachIndexed { idx, (entry, _) -> semRankMap[entry] = idx + 1 }
        }
        return scoped
            .mapNotNull { entry ->
                val lr = lexRankMap[entry]
                val sr = semRankMap[entry]
                if (lr == null && sr == null) return@mapNotNull null
                val rrf = (if (lr != null) 1.0 / (RRF_K + lr) else 0.0) +
                    (if (sr != null) 1.0 / (RRF_K + sr) else 0.0)
                entry to rrf
            }
            .sortedByDescending { it.second }
            .take(topK)
            .map { it.first }
    }

    /** Result of a verified, read-only direct deep-link jump ready for ACTION_VIEW dispatch. */
    data class DirectDeepLinkJump(
        val packageName: String,
        val resolvedUri: String,
        val label: String,
        val description: String,
    )

    private class AppAliasSpec(
        val packages: List<String>,
        val aliases: List<String>,
    ) {
        val aliasRegexes: List<Regex> = aliases
            .filter { it.length >= 2 }
            .map { alias -> Regex("""(?:^|\b)${Regex.escape(alias)}(?:\b|$)""") }
    }

    private val APP_SPECS = listOf(
        AppAliasSpec(
            packages = listOf("com.google.android.youtube", "app.revanced.android.youtube"),
            aliases = listOf("youtube", "yt"),
        ),
        AppAliasSpec(
            packages = listOf("com.twitter.android"),
            aliases = listOf("twitter", "x"),
        ),
        AppAliasSpec(
            packages = listOf("com.zhiliaoapp.musically", "com.ss.android.ugc.trill"),
            aliases = listOf("tiktok", "tik tok"),
        ),
        AppAliasSpec(
            packages = listOf("com.spotify.music"),
            aliases = listOf("spotify"),
        ),
        AppAliasSpec(
            packages = listOf("com.instagram.android"),
            aliases = listOf("instagram", "insta", "ig"),
        ),
        AppAliasSpec(
            packages = listOf("com.reddit.frontpage"),
            aliases = listOf("reddit"),
        ),
    )
    private val ALIAS_TO_SPEC: Map<String, AppAliasSpec> = buildMap {
        for (spec in APP_SPECS) {
            for (alias in spec.aliases) put(alias, spec)
        }
    }

    private val SEARCH_APP_FOR_REGEX = Regex(
        """(?i)^(?:please\s+)?(?:search|look\s+up|find)\s+(?:on\s+|in\s+)?(youtube|yt|twitter|tiktok|tik\s+tok|spotify|instagram|insta|reddit)\s+(?:for\s+)?(.+)$"""
    )
    private val SEARCH_FOR_ON_APP_REGEX = Regex(
        """(?i)^(?:please\s+)?(?:search|look\s+up|find)\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+(youtube|yt|twitter|tiktok|tik\s+tok|spotify|instagram|insta|reddit)$"""
    )

    /** Builds the read-only verified deep-link catalog scoped strictly to installed, non-denied packages. */
    fun verifiedCatalogForInstalled(installedPackages: Set<String>): List<VerifiedDeepLinkEntry> {
        val out = mutableListOf<VerifiedDeepLinkEntry>()
        fun pickPkg(candidates: List<String>): String? =
            candidates.firstOrNull { it in installedPackages && !FastIntentRegistry.isDeniedPackage(it) }

        pickPkg(listOf("com.google.android.youtube", "app.revanced.android.youtube"))?.let { pkg ->
            out += VerifiedDeepLinkEntry(pkg, "https://www.youtube.com/results?search_query={query}", "Search YouTube videos", "Tap video title to play")
            out += VerifiedDeepLinkEntry(pkg, "https://www.youtube.com/feed/subscriptions", "Open YouTube subscriptions feed")
            out += VerifiedDeepLinkEntry(pkg, "https://www.youtube.com/feed/history", "Open YouTube watch history")
            out += VerifiedDeepLinkEntry(pkg, "https://www.youtube.com/shorts", "Open YouTube Shorts feed")
        }
        pickPkg(listOf("com.twitter.android"))?.let { pkg ->
            out += VerifiedDeepLinkEntry(pkg, "https://twitter.com/search?q={query}", "Search Twitter posts and accounts")
            out += VerifiedDeepLinkEntry(pkg, "https://twitter.com/notifications", "Open Twitter notifications")
            out += VerifiedDeepLinkEntry(pkg, "https://twitter.com/messages", "Open Twitter messages DMs inbox")
        }
        pickPkg(listOf("com.zhiliaoapp.musically", "com.ss.android.ugc.trill"))?.let { pkg ->
            out += VerifiedDeepLinkEntry(pkg, "https://www.tiktok.com/search?q={query}", "Search TikTok videos and creators")
        }
        pickPkg(listOf("com.spotify.music"))?.let { pkg ->
            out += VerifiedDeepLinkEntry(pkg, "spotify:search:{query}", "Search Spotify songs artists playlists")
        }
        pickPkg(listOf("com.instagram.android"))?.let { pkg ->
            out += VerifiedDeepLinkEntry(pkg, "https://www.instagram.com/explore/", "Open Instagram explore feed")
            out += VerifiedDeepLinkEntry(pkg, "https://www.instagram.com/direct/inbox/", "Open Instagram direct messages DMs inbox")
        }
        pickPkg(listOf("com.reddit.frontpage"))?.let { pkg ->
            out += VerifiedDeepLinkEntry(pkg, "https://www.reddit.com/search/?q={query}", "Search Reddit posts and communities")
        }
        return out
    }

    private fun resolveTargetPackageForAlias(aliasRaw: String, installedPackages: Set<String>): String? {
        val norm = WHITESPACE_REGEX.replace(aliasRaw.trim().lowercase(Locale.ROOT), " ")
        val spec = ALIAS_TO_SPEC[norm] ?: return null
        return spec.packages.firstOrNull { it in installedPackages && !FastIntentRegistry.isDeniedPackage(it) }
    }

    private fun detectMentionedPackage(goal: String, installedPackages: Set<String>): String? {
        val lower = goal.lowercase(Locale.ROOT)
        var matchedSpec: AppAliasSpec? = null
        for (spec in APP_SPECS) {
            if (spec.aliasRegexes.any { it.containsMatchIn(lower) }) {
                // Reject ambiguous multi-app goals so the NPU agent can disambiguate.
                if (matchedSpec != null) return null
                matchedSpec = spec
            }
        }
        return matchedSpec?.packages?.firstOrNull {
            it in installedPackages && !FastIntentRegistry.isDeniedPackage(it)
        }
    }

    /**
     * Matches a high-confidence, read-only direct deep-link jump (e.g. "open my YouTube subscriptions",
     * "search YouTube for lofi hip hop", "open Twitter notifications") using [retrieve] RRF ranking.
     * Never fires on risky/external actions or uninstalled/denied packages.
     */
    fun matchDirectJump(
        goal: String,
        installedPackages: Set<String>,
        goalEmbedding: FloatArray = FloatArray(0),
    ): DirectDeepLinkJump? {
        val trimmed = goal.trim()
        if (trimmed.length < 6 || trimmed.length > MAX_DIRECT_JUMP_GOAL_LENGTH) return null
        if (FastIntentRegistry.containsControlChars(trimmed)) return null
        if (ConfirmationPolicy.detect(trimmed) != null) return null
        if (RISKY_GOAL_REGEX.containsMatchIn(trimmed) || MULTI_STEP_REGEX.containsMatchIn(trimmed)) {
            return null
        }
        val catalog = verifiedCatalogForInstalled(installedPackages)
        if (catalog.isEmpty()) return null

        val searchMatchA = SEARCH_APP_FOR_REGEX.find(trimmed)
        val searchMatchB = if (searchMatchA == null) SEARCH_FOR_ON_APP_REGEX.find(trimmed) else null
        if (searchMatchA != null || searchMatchB != null) {
            val appAlias = searchMatchA?.groupValues?.get(1) ?: searchMatchB!!.groupValues[2]
            val query = (searchMatchA?.groupValues?.get(2) ?: searchMatchB!!.groupValues[1]).trim()
            val pkg = resolveTargetPackageForAlias(appAlias, installedPackages) ?: return null
            if (query.isEmpty() || query.length > 120 || FastIntentRegistry.containsControlChars(query)) return null
            val hits = retrieve(trimmed, catalog, targetPackage = pkg, goalEmbedding = goalEmbedding, topK = 5)
            val entry = hits.firstOrNull { "{query}" in it.uriTemplate } ?: return null
            val encoded = if (entry.uriTemplate.startsWith("spotify:")) {
                java.net.URLEncoder.encode(query, "UTF-8").replace("+", "%20")
            } else {
                java.net.URLEncoder.encode(query, "UTF-8")
            }
            val uri = entry.uriTemplate.replace("{query}", encoded)
            if (!FastIntentRegistry.isSafeIntentUri(uri)) return null
            return DirectDeepLinkJump(
                packageName = pkg,
                resolvedUri = uri,
                label = "Searching $query",
                description = entry.description,
            )
        }

        val targetPkg = detectMentionedPackage(trimmed, installedPackages) ?: return null
        if (!OPEN_VERB_REGEX.containsMatchIn(trimmed)) return null
        val staticCatalog = catalog.filter { "{query}" !in it.uriTemplate && it.packageName == targetPkg }
        if (staticCatalog.isEmpty()) return null
        val hits = retrieve(trimmed, staticCatalog, targetPackage = targetPkg, goalEmbedding = goalEmbedding, topK = 5)
        val best = hits.firstOrNull() ?: return null
        val qTokens = tokenize(trimmed)
        val subTokens = tokenize(best.description) - STATIC_STOP_TOKENS
        if (subTokens.none { st -> qTokens.any { qt -> qt == st || (qt.length >= 4 && st.startsWith(qt)) } }) {
            return null
        }
        if (!FastIntentRegistry.isSafeIntentUri(best.uriTemplate)) return null
        return DirectDeepLinkJump(
            packageName = targetPkg,
            resolvedUri = best.uriTemplate,
            label = best.description,
            description = best.description,
        )
    }
}


