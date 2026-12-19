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
        "http", "https", "geo", "mailto", "tel", "sms", "smsto", "market", "content", "file",
        "whatsapp", "instagram", "tiktok", "youtube", "spotify", "maps", "fb", "twitter",
        "snapchat", "telegram", "signal", "reddit", "linkedin", "amazon", "flipkart",
        "paytm", "phonepe", "gpay", "upi", "calendar", "clock", "camera", "photos",
        "settings", "drive", "gmail", "chrome", "fb-messenger", "messenger",
    )
    private val COMMON_DEEP_LINK_HOSTS = listOf(
        "www.instagram.com", "instagram.com", "www.youtube.com", "youtube.com", "youtu.be",
        "www.tiktok.com", "tiktok.com", "wa.me", "api.whatsapp.com", "www.whatsapp.com",
        "open.spotify.com", "spotify.com", "maps.google.com", "maps.app.goo.gl", "goo.gl",
        "www.facebook.com", "m.facebook.com", "fb.com", "twitter.com", "x.com",
        "www.linkedin.com", "www.amazon.com", "www.flipkart.com", "www.reddit.com",
        "www.snapchat.com", "t.me", "telegram.me", "signal.me", "paytm.com", "phonepe.com",
        "gpay.app.goo.gl", "www.google.com", "google.com", "play.google.com",
        "www.netflix.com", "www.uber.com", "www.zomato.com", "www.swiggy.com",
        "www.myntra.com", "www.booking.com", "www.airbnb.com",
    )
    private val GENERIC_SCHEME_WORDS = setOf(
        "com", "org", "net", "android", "google", "apps", "app", "mobile", "official",
        "the", "user", "client",
    )

    fun normalizeSchemes(raw: Iterable<String?>): List<String> =
        raw.mapNotNull { value ->
            value?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() }
        }.distinct()

    fun normalizeHosts(raw: Iterable<RawDeepLinkAuthority>): List<String?> {
        val out = linkedSetOf<String?>()
        for (authority in raw) {
            val rawHost = authority.host?.trim()?.lowercase(Locale.ROOT).orEmpty()
            if (rawHost.isEmpty()) continue
            val bareHost = rawHost.removePrefix("*.").trimStart('.')
            if (bareHost.isEmpty()) continue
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
        val scheme = fallbackScheme.trim().lowercase(Locale.ROOT)
        val schemes = if (filter == null) {
            listOf(scheme).filter { it.isNotEmpty() }
        } else {
            normalizeSchemes(filter.schemes).ifEmpty { listOf(scheme).filter { it.isNotEmpty() } }
        }
        if (schemes.isEmpty()) return emptyList()
        val hosts: List<String?> = if (filter == null) {
            listOf(fallbackHost?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() })
        } else {
            normalizeHosts(filter.authorities).ifEmpty { listOf(null) }
        }
        return schemes.flatMap { effectiveScheme ->
            hosts.map { host -> DeepLinkFilterMatch(effectiveScheme, host) }
        }
    }

    fun candidateSchemes(app: PhoneApp): List<String> {
        val out = linkedSetOf<String>()
        fun add(raw: String) {
            val scheme = raw.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9+.-]"), "")
            if (scheme.length in 2..32 && scheme.first().isLetter() && scheme !in GENERIC_SCHEME_WORDS) {
                out.add(scheme)
            }
        }
        add(app.packageName.substringAfterLast('.'))
        app.packageName.split('.').forEach(::add)
        add(app.label.replace(Regex("\\s+"), ""))
        return out.toList()
    }

    fun candidateHosts(app: PhoneApp): List<String> {
        val out = linkedSetOf<String>()
        fun add(raw: String) {
            val token = raw.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9]"), "")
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
            for (scheme in candidateSchemes(app)) queryUris.add("$scheme://open")
            for (host in candidateHosts(app)) queryUris.add("https://$host")
        }
        // Host-specific app links need a real host to match their intent filter.
        for (host in COMMON_DEEP_LINK_HOSTS) queryUris.add("https://$host")
        return queryUris.toList()
    }
}
