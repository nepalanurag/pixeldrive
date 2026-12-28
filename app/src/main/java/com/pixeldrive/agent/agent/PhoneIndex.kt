package com.pixeldrive.agent.agent

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.database.ContentObserver
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.provider.ContactsContract
import android.provider.Settings
import android.util.Log
import java.text.Normalizer
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

/** One ACTION_VIEW scheme/host pair discovered from an installed app's intent filters. */
data class DeepLinkPattern(
    val scheme: String,
    val host: String? = null,
    val activityName: String? = null,
)

/** Result of matching a URI against the local deep-link index. */
data class DeepLinkMatch(
    val app: PhoneApp,
    val pattern: DeepLinkPattern,
) {
    val packageName: String get() = app.packageName
    val activityName: String? get() = pattern.activityName
}

/** One launchable application indexed from PackageManager. */
data class PhoneApp(
    val label: String,
    val packageName: String,
    val activityName: String? = null,
    val aliases: List<String> = emptyList(),
    val deepLinks: List<DeepLinkPattern> = emptyList(),
)

/** One standard Android Settings destination indexed alongside launchable apps. */
data class SettingsDestination(
    val label: String,
    val action: String,
    val page: SettingsPage,
    val aliases: List<String> = emptyList(),
)

enum class AppMatchKind { EXACT, FUZZY, SEMANTIC }

data class AppMatch(val app: PhoneApp, val kind: AppMatchKind, val score: Float)

/**
 * Local, offline index of launchable apps and standard Android Settings pages.
 * Names come from PackageManager.queryIntentActivities(); no app-name list is
 * hardcoded. Resolution is literal-only: exact aliases/labels first, then
 * high-confidence fuzzy prefix/edit matching (>= 0.80). It never calls an
 * embedder, so unrelated commands cannot launch an app by semantic accident.
 */
class PhoneIndex(
    apps: List<PhoneApp>,
    settingsDestinations: List<SettingsDestination>,
) {
    val apps: List<PhoneApp> = apps
        .filter { it.packageName.isNotBlank() && it.label.isNotBlank() }
        .distinctBy { it.packageName }
        .sortedBy { it.label.lowercase() }

    val settingsDestinations: List<SettingsDestination> = settingsDestinations.sortedBy { it.label.lowercase() }

    private val appsByPackage: Map<String, PhoneApp> = this.apps.associateBy { it.packageName }
    private val indexedApps: List<IndexedApp> = this.apps.map { app ->
        IndexedApp(
            app = app,
            normalizedPackage = normalizeQuery(app.packageName),
            packageTokens = packageTokens(app.packageName),
            candidates = candidateStrings(app),
        )
    }
    private val deepLinksByScheme: Map<String, List<Pair<PhoneApp, DeepLinkPattern>>> = run {
        val map = HashMap<String, MutableList<Pair<PhoneApp, DeepLinkPattern>>>()
        for (app in this.apps) {
            for (pattern in app.deepLinks) {
                val scheme = pattern.scheme.trim().lowercase(Locale.ROOT)
                if (scheme.isNotEmpty()) map.getOrPut(scheme) { mutableListOf() }.add(app to pattern)
            }
        }
        map
    }
    fun appLabels(): List<String> = apps.map { it.label }.distinctBy { it.lowercase(Locale.ROOT) }

    /** Distinct deep-link schemes discovered for one installed package. */
    fun deepLinkSchemesFor(packageName: String): List<String> =
        appsByPackage[packageName]?.deepLinks
            ?.map { it.scheme.trim().lowercase(Locale.ROOT) }
            ?.filter { it.isNotEmpty() }
            ?.distinct()
            ?.sorted()
            .orEmpty()

    /**
     * Resolves a URI against the in-RAM deep-link index. Exact hosts win over
     * wildcard hosts, which win over scheme-only handlers. No PackageManager call.
     */
    fun resolveDeepLink(uri: String): DeepLinkMatch? {
        val parsed = parseDeepLinkUri(uri) ?: return null
        return bestDeepLinkMatch(deepLinksByScheme[parsed.scheme].orEmpty(), parsed)
    }

    /** Resolves a URI only against one package's discovered deep-link patterns. */
    fun resolveDeepLink(uri: String, packageName: String): DeepLinkMatch? {
        val parsed = parseDeepLinkUri(uri) ?: return null
        val candidates = deepLinksByScheme[parsed.scheme].orEmpty()
            .filter { it.first.packageName == packageName }
        return bestDeepLinkMatch(candidates, parsed)
    }

    private fun bestDeepLinkMatch(
        candidates: List<Pair<PhoneApp, DeepLinkPattern>>,
        parsed: ParsedDeepLinkUri,
    ): DeepLinkMatch? {
        var best: DeepLinkMatch? = null
        var bestScore = -1
        for ((app, pattern) in candidates) {
            val score = deepLinkHostScore(pattern.host, parsed.host)
            if (score < 0) continue
            if (score > bestScore || (score == bestScore && best != null && app.packageName < best.app.packageName)) {
                bestScore = score
                best = DeepLinkMatch(app, pattern)
            }
        }
        return best
    }

    private data class ParsedDeepLinkUri(val scheme: String, val host: String?)

    private fun parseDeepLinkUri(raw: String): ParsedDeepLinkUri? {
        val trimmed = raw.trim()
        val colon = trimmed.indexOf(':')
        if (colon <= 0) return null
        val scheme = trimmed.substring(0, colon).lowercase(Locale.ROOT)
        if (!DEEP_LINK_SCHEME_REGEX.matches(scheme)) return null
        val rest = trimmed.substring(colon + 1)
        val host = if (rest.startsWith("//")) {
            val authority = rest.removePrefix("//")
                .substringBefore('/')
                .substringBefore('?')
                .substringBefore('#')
            val hostPart = authority.substringAfterLast('@').substringBefore(':')
            hostPart.lowercase(Locale.ROOT).takeIf { it.isNotBlank() }
        } else null
        return ParsedDeepLinkUri(scheme, host)
    }

    private fun deepLinkHostScore(patternHost: String?, uriHost: String?): Int {
        val pattern = patternHost?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() } ?: return 1
        if (uriHost.isNullOrBlank()) return -1
        if (pattern.startsWith("*.")) {
            val suffix = pattern.removePrefix("*.")
            return if (suffix.isNotEmpty() && uriHost.endsWith(".$suffix")) 2 else -1
        }
        return if (uriHost == pattern) 3 else -1
    }

    fun settingsFor(page: SettingsPage): SettingsDestination? =
        settingsDestinations.firstOrNull { it.page == page }

    @Suppress("UNUSED_PARAMETER")
    fun resolveApp(
        query: String,
        embedder: ((String) -> FloatArray)? = null,
        isDenied: (String) -> Boolean = { false },
    ): AppMatch? {
        val queryTrimmed = query.trim()
        val qNorm = normalizeQuery(queryTrimmed)
        val qCompact = compact(qNorm)
        if (qNorm.isEmpty() || qCompact.isEmpty()) return null
        val pool = indexedApps.filterNot { isDenied(it.app.packageName) }
        if (pool.isEmpty()) return null

        // 1. Exact label, alias, package name or package tail.
        pool.firstOrNull { entry ->
            entry.candidates.isNotEmpty() && (
                entry.app.packageName.equals(queryTrimmed, ignoreCase = true) ||
                    entry.normalizedPackage == qNorm ||
                    entry.candidates.any { cand -> cand.normalized == qNorm || cand.compact == qCompact }
                )
        }?.let { return AppMatch(it.app, AppMatchKind.EXACT, 1f) }

        // 1b. Exact match after stripping a common platform/vendor prefix (e.g. "Google Maps" -> "Maps").
        val unprefixed = VENDOR_PREFIX_REGEX.replaceFirst(qNorm, "").trim()
        if (unprefixed.isNotEmpty() && unprefixed != qNorm) {
            val uCompact = compact(unprefixed)
            pool.firstOrNull { entry ->
                entry.candidates.any { cand -> cand.normalized == unprefixed || cand.compact == uCompact }
            }?.let { return AppMatch(it.app, AppMatchKind.EXACT, 0.98f) }
        }

        // 1c. Exact match on a distinctive package-name segment (e.g. "twitter" -> com.twitter.android).
        if (qNorm.length >= 3 && !qNorm.contains(' ')) {
            pool.firstOrNull { entry ->
                entry.packageTokens.any { it == qNorm || it == qCompact }
            }?.let { return AppMatch(it.app, AppMatchKind.EXACT, 0.96f) }
        }

        // 2. High-confidence fuzzy label/alias/package matching only (>= 0.80).
        val qTokens = splitNonEmptySpaces(qNorm)
        return pool.mapNotNull { entry ->
            val best = entry.candidates.maxOfOrNull { cand -> fuzzyScore(qNorm, qCompact, qTokens, cand) } ?: 0f
            if (best >= FUZZY_MIN) AppMatch(entry.app, AppMatchKind.FUZZY, best) else null
        }.sortedWith(
            compareByDescending<AppMatch> { it.score }.thenBy { it.app.label.length }.thenBy { it.app.label },
        ).firstOrNull()
    }

    private class IndexedApp(
        val app: PhoneApp,
        val normalizedPackage: String,
        val packageTokens: List<String>,
        val candidates: List<Candidate>,
    )

    private class Candidate(val normalized: String, val compact: String, val tokens: List<String>)

    private fun candidateStrings(app: PhoneApp): List<Candidate> {
        val strings = buildSet {
            add(app.label)
            addAll(app.aliases)
            add(packageWords(app.packageName))
            add(app.packageName.substringAfterLast('.'))
        }
        return strings.mapNotNull { raw ->
            val n = normalizeQuery(raw)
            if (n.isEmpty()) null else Candidate(n, compact(n), splitNonEmptySpaces(n))
        }
    }

    private fun fuzzyScore(qNorm: String, qCompact: String, qTokens: List<String>, cand: Candidate): Float {
        val cNorm = cand.normalized
        val cCompact = cand.compact
        if (cNorm.isEmpty() || cCompact.isEmpty()) return 0f
        if (cNorm == qNorm || cCompact == qCompact) return 1f

        // Prefix or containment on either normal or compact (space-free) forms.
        if (qCompact.length >= 3 && cCompact.startsWith(qCompact)) return 0.88f
        if (cCompact.length >= 3 && qCompact.startsWith(cCompact)) return 0.82f
        if (qCompact.length >= 3 && cCompact.contains(qCompact)) return 0.80f

        if (qTokens.isNotEmpty() && cand.tokens.isNotEmpty()) {
            val hits = qTokens.count { it in cand.tokens }
            if (hits == qTokens.size) return 0.86f
        }

        // Typo tolerance via normalized Levenshtein similarity on compact strings.
        val distance = levenshtein(qCompact, cCompact)
        val similarity = 1f - distance.toFloat() / max(qCompact.length, cCompact.length)
        return if (similarity >= FUZZY_MIN) similarity else 0f
    }

    companion object {
        private const val TAG = "PixelDriveApps"
        private const val MAX_DEEP_LINKS_PER_APP = 64
        private const val FUZZY_MIN = 0.80f

        private val DEEP_LINK_SCHEME_REGEX = Regex("[a-z][a-z0-9+.-]*")
        private val VENDOR_PREFIX_REGEX = Regex("^(?:google|android|samsung|microsoft)\\s+")
        private val NON_ALNUM_REGEX = Regex("[^a-z0-9]+")
        private val STOP_WORDS_REGEX = Regex("\\b(?:the|app|application|please|open|launch|start)\\b")
        private val ALIAS_BRAND_REGEX = Regex("(?i)\\b(?:google|samsung|android|official|mobile|app)\\b")
        private val CAMEL_BOUNDARY_REGEX = Regex("(?<=[a-z0-9])(?=[A-Z])")
        private val PKG_SEP_REGEX = Regex("[_\\-.]+")

        private val GENERIC_SETTINGS_LABELS = setOf(
            "settings", "display", "sound", "apps", "battery", "location", "notifications",
        )

        private val DEFAULT_SETTINGS: List<SettingsDestination> = listOf(
            SettingsDestination("Wi-Fi", Settings.ACTION_WIFI_SETTINGS, SettingsPage.WIFI, listOf("wifi", "wi-fi", "wireless", "internet")),
            SettingsDestination("Bluetooth", Settings.ACTION_BLUETOOTH_SETTINGS, SettingsPage.BLUETOOTH, listOf("bluetooth")),
            SettingsDestination("Display", Settings.ACTION_DISPLAY_SETTINGS, SettingsPage.DISPLAY, listOf("display", "screen", "brightness", "dark mode", "dark theme")),
            SettingsDestination("Sound", Settings.ACTION_SOUND_SETTINGS, SettingsPage.SOUND, listOf("sound", "volume", "speaker")),
            SettingsDestination("Battery", Intent.ACTION_POWER_USAGE_SUMMARY, SettingsPage.BATTERY, listOf("battery", "battery usage")),
            SettingsDestination("Battery saver", Settings.ACTION_BATTERY_SAVER_SETTINGS, SettingsPage.BATTERY_SAVER, listOf("battery saver", "power saving")),
            SettingsDestination("Apps", Settings.ACTION_APPLICATION_SETTINGS, SettingsPage.APPS, listOf("apps", "applications", "app info")),
            SettingsDestination("Settings", Settings.ACTION_SETTINGS, SettingsPage.GENERAL, listOf("settings", "system settings", "preferences")),
            SettingsDestination("Location", Settings.ACTION_LOCATION_SOURCE_SETTINGS, SettingsPage.LOCATION, listOf("location", "gps", "location services")),
            SettingsDestination("Security", Settings.ACTION_SECURITY_SETTINGS, SettingsPage.SECURITY, listOf("security", "lock screen")),
            SettingsDestination("Accessibility", Settings.ACTION_ACCESSIBILITY_SETTINGS, SettingsPage.ACCESSIBILITY, listOf("accessibility")),
            SettingsDestination("About phone", Settings.ACTION_DEVICE_INFO_SETTINGS, SettingsPage.ABOUT_PHONE, listOf("about phone", "about device", "device info")),
            SettingsDestination("Data usage", Settings.ACTION_DATA_USAGE_SETTINGS, SettingsPage.DATA_USAGE, listOf("data usage", "mobile data", "network usage")),
            SettingsDestination("Night display", Settings.ACTION_NIGHT_DISPLAY_SETTINGS, SettingsPage.NIGHT_DISPLAY, listOf("night display", "night light", "blue light")),
            SettingsDestination("NFC", Settings.ACTION_NFC_SETTINGS, SettingsPage.NFC, listOf("nfc")),
        )

        private class SettingsAliasIndex(
            val page: SettingsPage,
            val normalized: List<String>,
            val compact: List<String>,
            val goalAliases: List<String>,
        )

        private val SETTINGS_ALIASES: List<SettingsAliasIndex> = DEFAULT_SETTINGS
            .filter { it.page != SettingsPage.GENERAL }
            .map { dest ->
                val normalized = dest.aliases.map { NON_ALNUM_REGEX.replace(it.lowercase(Locale.ROOT), " ").trim() }
                SettingsAliasIndex(
                    page = dest.page,
                    normalized = normalized,
                    compact = normalized.map { it.replace(" ", "") },
                    goalAliases = normalized.filter { it.length >= 3 },
                )
            }

        private val KEYWORD_ALIASES: List<Pair<String, List<String>>> = listOf(
            "camera" to listOf("camera", "cam"),
            "camcorder" to listOf("camera", "camcorder"),
            "clock" to listOf("clock", "alarm", "timer"),
            "photo" to listOf("photos", "photo", "gallery"),
            "gallery" to listOf("gallery", "photos", "photo"),
            "map" to listOf("maps", "map", "navigation"),
            "message" to listOf("messages", "message", "messaging", "sms", "texts"),
            "sms" to listOf("messages", "message", "sms"),
            "phone" to listOf("phone", "dialer"),
            "dialer" to listOf("dialer", "phone"),
            "setting" to listOf("settings", "settings app"),
            "calendar" to listOf("calendar", "events"),
            "contact" to listOf("contacts", "people"),
            "calculator" to listOf("calculator", "calc"),
            "file" to listOf("files", "file manager", "documents"),
            "browser" to listOf("browser", "internet"),
            "chrome" to listOf("browser", "chrome"),
            "music" to listOf("music", "music player"),
            "youtube" to listOf("youtube", "videos"),
            "twitter" to listOf("twitter", "x"),
            "instagram" to listOf("instagram", "insta"),
            "whatsapp" to listOf("whatsapp", "whats app"),
            "spotify" to listOf("spotify", "music"),
        )

        @Volatile private var cached: PhoneIndex? = null
        private val refreshExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "phone-index-refresh").apply { isDaemon = true }
        }

        /** Builds the index off the main thread so app startup is never blocked by discovery. */
        fun warmAsync(context: Context) {
            val app = context.applicationContext
            runCatching { refreshExecutor.execute { runCatching { refresh(app) } } }
        }

        /** Rebuilds after a package change without blocking the broadcast receiver. */
        fun refreshAsync(context: Context) = warmAsync(context)

        /** Returns the singleton index, building it from PackageManager on first use. */
        fun get(context: Context): PhoneIndex {
            cached?.let { return it }
            synchronized(this) {
                cached?.let { return it }
                val built = build(AndroidPhoneIndexSource(context.applicationContext))
                cached = built
                return built
            }
        }

        /** Rebuilds the index after a package install/remove/update. */
        fun refresh(context: Context): PhoneIndex =
            refresh(AndroidPhoneIndexSource(context.applicationContext))

        /** Shared refresh path; tests supply a pure [PhoneIndexSource]. */
        internal fun refresh(source: PhoneIndexSource): PhoneIndex {
            synchronized(this) {
                val built = build(source)
                cached = built
                return built
            }
        }

        internal fun cachedForTest(): PhoneIndex? = cached

        internal fun clearCacheForTest() {
            synchronized(this) { cached = null }
        }

        internal fun build(source: PhoneIndexSource): PhoneIndex {
            val appsByPackage = LinkedHashMap<String, PhoneApp>()
            for (entry in source.launcherApps()) {
                val pkg = entry.packageName
                if (pkg.isBlank()) continue
                val appLabel = source.applicationLabel(pkg)
                val label = appLabel.ifEmpty { entry.label }.ifEmpty { pkg }
                val existing = appsByPackage[pkg]
                if (existing == null || (existing.label == pkg && label != pkg)) {
                    appsByPackage[pkg] = PhoneApp(
                        label = label.take(64),
                        packageName = pkg,
                        activityName = entry.activityName,
                        aliases = commonAliases(label, pkg),
                    )
                }
            }
            // Discover ACTION_VIEW deep links locally and attach them to each app.
            val deepLinks = runCatching { discoverDeepLinks(source, appsByPackage) }.getOrElse { error ->
                Log.w(TAG, "Deep-link discovery skipped: ${error.javaClass.simpleName}: ${error.message}")
                emptyMap()
            }
            for ((pkg, patterns) in deepLinks) {
                val existing = appsByPackage[pkg]
                if (existing != null) {
                    appsByPackage[pkg] = existing.copy(deepLinks = patterns)
                } else {
                    val label = source.applicationLabel(pkg).ifEmpty { pkg }
                    appsByPackage[pkg] = PhoneApp(
                        label = label.take(64),
                        packageName = pkg,
                        aliases = commonAliases(label, pkg),
                        deepLinks = patterns,
                    )
                }
            }
            val index = PhoneIndex(appsByPackage.values.toList(), defaultSettings())
            Log.i(
                TAG,
                "PhoneIndex built apps=${index.apps.size} settings=${index.settingsDestinations.size} " +
                    "deepLinks=${index.apps.sumOf { it.deepLinks.size }}",
            )
            return index
        }

        private fun discoverDeepLinks(
            source: PhoneIndexSource,
            apps: Map<String, PhoneApp>,
        ): Map<String, List<DeepLinkPattern>> {
            val queryUris = DeepLinkDiscoveryRules.queryUris(apps.values)
            val out = HashMap<String, MutableList<DeepLinkPattern>>()
            // Query each category separately: Android requires every intent category
            // to exist in the filter, so a BROWSABLE-only or DEFAULT-only filter must
            // still be discovered.
            for (queryUri in queryUris) {
                val fallbackScheme = queryUri.substringBefore(':').lowercase(Locale.ROOT)
                val fallbackHost = if (queryUri.contains("://")) {
                    queryUri.substringAfter("://").substringBefore('/').substringBefore('?')
                        .lowercase(Locale.ROOT).takeIf { it.isNotBlank() }
                } else null
                for (category in DeepLinkDiscoveryRules.CATEGORY_VARIANTS) {
                    for (activity in source.resolveDeepLink(queryUri, category)) {
                        val pkg = activity.packageName
                        if (pkg.isBlank()) continue
                        val matches = DeepLinkDiscoveryRules.parseFilter(
                            activity.filter, fallbackScheme, fallbackHost,
                        )
                        for (match in matches) {
                            val pattern = DeepLinkPattern(match.scheme, match.host, activity.activityName)
                            val list = out.getOrPut(pkg) { mutableListOf() }
                            if (list.size >= MAX_DEEP_LINKS_PER_APP) continue
                            if (list.none {
                                    it.scheme == pattern.scheme && it.host == pattern.host &&
                                        it.activityName == pattern.activityName
                                }
                            ) list.add(pattern)
                        }
                    }
                }
            }
            return out.mapValues { (_, list) ->
                list.sortedWith(compareBy<DeepLinkPattern> { it.scheme }.thenBy { it.host ?: "" })
                    .take(MAX_DEEP_LINKS_PER_APP)
            }
        }

        internal fun defaultSettings(): List<SettingsDestination> = DEFAULT_SETTINGS

        /**
         * Maps a single toggle target (for example "dark mode", "wi-fi", "bluetooth")
         * to its universal Android Settings destination using [defaultSettings] aliases.
         */
        fun settingsPageForToggleTarget(rawLabel: String): SettingsPage? {
            val norm = NON_ALNUM_REGEX.replace(rawLabel.lowercase(Locale.ROOT), " ").trim()
            if (norm.isEmpty()) return null
            val compact = norm.replace(" ", "")
            for (entry in SETTINGS_ALIASES) {
                for (i in entry.normalized.indices) {
                    if (entry.normalized[i] == norm || entry.compact[i] == compact) return entry.page
                }
            }
            return null
        }

        /**
         * Matches compound/navigation goals targeting a known Android Settings page or toggle
         * (e.g. "find Display and open Dark theme") without naming another installed app.
         */
        fun settingsPageForGoal(goal: String, installedLabels: List<String> = emptyList()): SettingsPage? {
            val norm = NON_ALNUM_REGEX.replace(goal.lowercase(Locale.ROOT), " ").trim()
            if (norm.isEmpty()) return null
            for (raw in installedLabels) {
                val app = NON_ALNUM_REGEX.replace(raw.lowercase(Locale.ROOT), " ").trim()
                if (app.length >= 4 && app !in GENERIC_SETTINGS_LABELS && containsWordPhrase(norm, app)) {
                    return null
                }
            }
            for (entry in SETTINGS_ALIASES) {
                if (entry.goalAliases.any { containsWordPhrase(norm, it) }) {
                    return entry.page
                }
            }
            return null
        }

        private fun containsWordPhrase(haystack: String, phrase: String): Boolean {
            var idx = haystack.indexOf(phrase)
            while (idx >= 0) {
                val startOk = idx == 0 || haystack[idx - 1] == ' '
                val end = idx + phrase.length
                val endOk = end == haystack.length || haystack[end] == ' '
                if (startOk && endOk) return true
                idx = haystack.indexOf(phrase, idx + 1)
            }
            return false
        }

        /**
         * Builds common spoken aliases from the label and package name only.
         * The generic keyword rules map standard Android app concepts (camera,
         * clock, photos, messages, maps, camera, browser) to any matching app.
         */
        /** True when the query exactly names a visible control, so a row tap must win over app launch. */
        fun isExactVisibleRow(query: String, visibleLabel: String?): Boolean {
            if (visibleLabel.isNullOrBlank()) return false
            val q = normalizeQuery(query)
            return q.isNotEmpty() && q == normalizeQuery(visibleLabel)
        }

        internal fun commonAliases(label: String, packageName: String): List<String> {
            val out = linkedSetOf<String>()
            fun add(raw: String) {
                val normalized = normalizeQuery(raw)
                if (normalized.isNotEmpty()) out.add(normalized)
            }
            add(label)
            add(ALIAS_BRAND_REGEX.replace(label, " ").trim())
            add(packageWords(packageName))
            add(packageName.substringAfterLast('.'))
            val pkgLower = packageName.lowercase(Locale.ROOT)
            if (pkgLower == "com.twitter.android") {
                add("twitter"); add("x"); add("tweet")
            }
            if (pkgLower == "com.zhiliaoapp.musically" || pkgLower == "com.ss.android.ugc.trill") {
                add("tiktok"); add("tik tok")
            }
            val haystack = "${label.lowercase(Locale.ROOT)} $pkgLower"
            for ((needle, aliases) in KEYWORD_ALIASES) {
                if (haystack.contains(needle)) aliases.forEach(::add)
            }
            return out.toList()
        }

        private val boilerplatePackageTokens = setOf(
            "com", "org", "net", "io", "ai", "app", "apps", "android", "google", "mobile", "client", "revanced", "ugc", "lite",
        )

        private fun packageTokens(packageName: String): List<String> =
            packageName.lowercase(Locale.ROOT)
                .split('.')
                .map { it.trim() }
                .filter { it.length >= 3 && it !in boilerplatePackageTokens }

        private fun packageWords(packageName: String): String =
            PKG_SEP_REGEX.replace(
                CAMEL_BOUNDARY_REGEX.replace(packageName.substringAfterLast('.'), " "),
                " ",
            ).trim()

        private fun normalizeQuery(raw: String): String {
            val stripped = STOP_WORDS_REGEX.replace(raw.trim().lowercase(Locale.ROOT), " ")
            return NON_ALNUM_REGEX.replace(stripped, " ").trim()
        }

        private fun splitNonEmptySpaces(value: String): List<String> =
            if (value.isEmpty()) emptyList() else value.split(' ').filter { it.isNotEmpty() }

        private fun compact(value: String): String = value.replace(" ", "")

        private fun levenshtein(a: String, b: String): Int {
            if (a == b) return 0
            if (a.isEmpty()) return b.length
            if (b.isEmpty()) return a.length
            var prev = IntArray(b.length + 1) { it }
            var cur = IntArray(b.length + 1)
            for (i in 1..a.length) {
                cur[0] = i
                for (j in 1..b.length) {
                    val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                    cur[j] = min(min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + cost)
                }
                val tmp = prev
                prev = cur
                cur = tmp
            }
            return prev[b.length]
        }
    }
}

/** Android PackageManager adapter for [PhoneIndexSource]. */
private class AndroidPhoneIndexSource(context: Context) : PhoneIndexSource {
    private val pm = context.packageManager

    override fun launcherApps(): List<LauncherAppEntry> {
        val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val resolved = runCatching {
            pm.queryIntentActivities(launcher, PackageManager.ResolveInfoFlags.of(0L))
        }.getOrDefault(emptyList())
        return resolved.mapNotNull { ri ->
            val info = ri.activityInfo ?: return@mapNotNull null
            val pkg = info.packageName ?: return@mapNotNull null
            if (pkg.isBlank()) return@mapNotNull null
            val appLabel = applicationLabel(pkg)
            val activityLabel = runCatching { ri.loadLabel(pm).toString().trim() }.getOrNull().orEmpty()
            LauncherAppEntry(pkg, info.name, appLabel.ifEmpty { activityLabel }.ifEmpty { pkg })
        }
    }

    override fun applicationLabel(packageName: String): String = runCatching {
        val appInfo = pm.getApplicationInfo(packageName, PackageManager.ApplicationInfoFlags.of(0L))
        pm.getApplicationLabel(appInfo).toString().trim()
    }.getOrNull().orEmpty()

    override fun resolveDeepLink(queryUri: String, category: String): List<ResolvedDeepLinkActivity> {
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(queryUri)).addCategory(category)
        val resolved = runCatching {
            pm.queryIntentActivities(
                intent,
                PackageManager.ResolveInfoFlags.of(PackageManager.GET_RESOLVED_FILTER.toLong()),
            )
        }.getOrDefault(emptyList())
        return resolved.mapNotNull { ri ->
            val info = ri.activityInfo ?: return@mapNotNull null
            val pkg = info.packageName ?: return@mapNotNull null
            if (pkg.isBlank()) return@mapNotNull null
            val filter = ri.filter
            val rawFilter = if (filter == null) null else {
                val schemes = mutableListOf<String?>()
                val schemeIt = filter.schemesIterator()
                if (schemeIt != null) {
                    while (schemeIt.hasNext()) schemes.add(schemeIt.next())
                }
                val authorities = mutableListOf<RawDeepLinkAuthority>()
                val authorityIt = filter.authoritiesIterator()
                if (authorityIt != null) {
                    while (authorityIt.hasNext()) {
                        val entry = authorityIt.next() ?: continue
                        val host = entry.host
                        val wildcard = host?.startsWith(".") == true || host?.startsWith("*.") == true || runCatching {
                            val scheme = schemes.firstOrNull { !it.isNullOrBlank() }
                                ?.trim()?.lowercase(Locale.ROOT) ?: "https"
                            val bare = host?.removePrefix("*.")?.trimStart('.').orEmpty()
                            bare.isNotEmpty() && filter.hasDataAuthority(Uri.parse("$scheme://probe.$bare"))
                        }.getOrDefault(false)
                        authorities.add(RawDeepLinkAuthority(host, wildcard))
                    }
                }
                RawDeepLinkFilter(schemes, authorities)
            }
            ResolvedDeepLinkActivity(pkg, info.name, rawFilter)
        }
    }
}

/** One contact kept in RAM for STT biasing and dial/SMS/email resolution. */
data class ContactRecord(
    val displayName: String,
    val number: String? = null,
    val email: String? = null,
)

/**
 * In-RAM contact snapshot. No disk cache and no network: names come from the
 * local ContactsContract provider only when READ_CONTACTS is granted.
 */
class ContactIndex(val contacts: List<ContactRecord> = emptyList()) {
    private class IndexedContact(
        val record: ContactRecord,
        val normalized: String,
        val tokens: List<String>,
    )

    private val indexed: List<IndexedContact> = contacts.map { record ->
        val norm = normalize(record.displayName)
        IndexedContact(record, norm, splitSpaces(norm))
    }

    private val maxContactWords: Int = indexed
        .maxOfOrNull { it.normalized.count { ch -> ch == ' ' } + 1 }
        ?.coerceIn(1, 6) ?: 1

    fun displayNames(): List<String> {
        val seen = HashSet<String>(indexed.size)
        val out = ArrayList<String>(indexed.size)
        for (entry in indexed) {
            if (entry.record.displayName.isNotBlank() && seen.add(entry.normalized)) {
                out.add(entry.record.displayName)
            }
        }
        return out
    }

    fun resolve(query: String): ContactRecord? {
        val q = normalize(query)
        if (q.isEmpty()) return null
        val qTokens = splitSpaces(q)
        var best: ContactRecord? = null
        var bestScore = 0
        for (entry in indexed) {
            val score = resolveScore(entry, q, qTokens)
            if (score > bestScore) {
                bestScore = score
                best = entry.record
            }
        }
        return best
    }

    /** Resolves a recipient only when the best contact match is unique (no score tie). */
    fun resolveUnique(query: String): ContactRecord? {
        val q = normalize(query)
        if (q.isEmpty()) return null
        val qTokens = splitSpaces(q)
        var best: ContactRecord? = null
        var bestScore = 0
        var tied = false
        for (entry in indexed) {
            val score = resolveScore(entry, q, qTokens)
            if (score > bestScore) {
                bestScore = score
                best = entry.record
                tied = false
            } else if (score > 0 && score == bestScore) {
                tied = true
            }
        }
        return if (bestScore > 0 && !tied) best else null
    }

    private fun resolveScore(entry: IndexedContact, q: String, qTokens: List<String>): Int {
        val n = entry.normalized
        if (n.isEmpty()) return 0
        val nTokens = entry.tokens
        return when {
            n == q -> 100
            n.startsWith("$q ") -> 80
            qTokens.isNotEmpty() && qTokens.all { it in nTokens } -> 70
            n.contains(q) -> 60
            q.contains(n) -> 50
            else -> 0
        }
    }

    private fun prefixMatchScore(entry: IndexedContact, q: String, qTokens: List<String>): Int {
        val n = entry.normalized
        if (n.isEmpty()) return 0
        val nTokens = entry.tokens
        return when {
            n == q -> 100
            n.startsWith("$q ") -> 80
            qTokens.isNotEmpty() && qTokens.all { it in nTokens } -> 70
            else -> 0
        }
    }

    fun phone(contact: String): String? {
        val raw = contact.trim()
        if (raw.isEmpty()) return null
        if (looksLikePhone(raw)) return raw
        return resolveUnique(raw)?.number
    }

    fun email(contact: String): String? {
        val raw = contact.trim()
        if (raw.isEmpty()) return null
        if (raw.contains("@")) return raw
        return resolveUnique(raw)?.email
    }

    /** Splits "Sam Carter hello there" into the longest uniquely matching contact and the rest. */
    fun longestPrefixMatch(text: String): Pair<ContactRecord, String>? {
        val words = text.trim().split(WHITESPACE_REGEX).filter { it.isNotEmpty() }
        if (words.isEmpty() || indexed.isEmpty()) return null
        for (n in minOf(maxContactWords, words.size) downTo 1) {
            val candidate = words.take(n).joinToString(" ")
            val q = normalize(candidate)
            if (q.isEmpty()) continue
            val qTokens = splitSpaces(q)
            var best: ContactRecord? = null
            var bestScore = 0
            var tied = false
            for (entry in indexed) {
                val score = prefixMatchScore(entry, q, qTokens)
                if (score > bestScore) {
                    bestScore = score
                    best = entry.record
                    tied = false
                } else if (score > 0 && score == bestScore) {
                    tied = true
                }
            }
            if (bestScore > 0) {
                if (tied) return null
                val match = best ?: return null
                return match to words.drop(n).joinToString(" ")
            }
        }
        return null
    }

    companion object {
        val EMPTY = ContactIndex(emptyList())

        private val WHITESPACE_REGEX = Regex("\\s+")
        private val DIACRITICS_REGEX = Regex("\\p{M}+")
        private val NON_UNICODE_ALNUM_REGEX = Regex("[^\\p{L}\\p{N}]+")
        private val PHONE_REGEX = Regex("""^[+\d][\d\s\-()]{4,}$""")

        private fun splitSpaces(value: String): List<String> =
            if (value.isEmpty()) emptyList() else value.split(' ').filter { it.isNotEmpty() }

        internal fun normalize(raw: String): String {
            val folded = NON_UNICODE_ALNUM_REGEX.replace(
                DIACRITICS_REGEX.replace(Normalizer.normalize(raw, Normalizer.Form.NFD), "").lowercase(Locale.ROOT),
                " ",
            )
            return folded.trim()
        }

        private fun looksLikePhone(raw: String): Boolean = PHONE_REGEX.matches(raw)
    }
}

/** Loads and refreshes the in-RAM contact snapshot; never prompts for permission. */
object ContactStore {
    private const val TAG = "PixelDriveApps"
    private const val MAX_CONTACTS = 100
    private val WHITESPACE_REGEX = Regex("\\s+")

    @Volatile private var cached: ContactIndex? = null
    @Volatile private var dirty = true
    @Volatile private var observerRegistered = false
    private val lock = Any()
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "contact-cache").apply { isDaemon = true }
    }

    fun hasPermission(context: Context): Boolean =
        context.checkSelfPermission(Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED

    /** Returns the cached snapshot, loading it on first use when permission is granted. */
    fun get(context: Context): ContactIndex {
        if (!hasPermission(context)) return ContactIndex.EMPTY
        cached?.let { if (!dirty) return it }
        return synchronized(lock) {
            if (!hasPermission(context)) return ContactIndex.EMPTY
            cached?.let { if (!dirty) return it }
            val loaded = load(context)
            cached = loaded
            dirty = false
            loaded
        }
    }

    /** Non-blocking RAM snapshot for the fast path; null when no load has completed yet. */
    fun snapshot(context: Context): ContactIndex? {
        if (!hasPermission(context)) return ContactIndex.EMPTY
        return cached
    }

    /** Force-reloads contacts; call on session start or after a contacts change. */
    fun refresh(context: Context): ContactIndex {
        if (!hasPermission(context)) {
            cached = ContactIndex.EMPTY
            dirty = false
            return ContactIndex.EMPTY
        }
        return synchronized(lock) {
            val loaded = load(context)
            cached = loaded
            dirty = false
            loaded
        }
    }

    fun refreshAsync(context: Context) {
        if (!hasPermission(context)) return
        val app = context.applicationContext
        runCatching { executor.execute { runCatching { refresh(app) } } }
    }

    fun invalidate() {
        dirty = true
    }

    /** Refreshes the cache when the local contacts provider changes. */
    fun registerObserver(context: Context) {
        if (observerRegistered) return
        synchronized(lock) {
            if (observerRegistered) return
            val app = context.applicationContext
            val observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
                override fun onChange(selfChange: Boolean) {
                    dirty = true
                    if (hasPermission(app)) refreshAsync(app)
                }
            }
            runCatching {
                app.contentResolver.registerContentObserver(ContactsContract.Contacts.CONTENT_URI, true, observer)
            }
            observerRegistered = true
        }
    }

    internal fun resetForTest() {
        synchronized(lock) {
            cached = null
            dirty = true
        }
    }

    private fun load(context: Context): ContactIndex {
        if (!hasPermission(context)) return ContactIndex.EMPTY
        val resolver = context.contentResolver
        data class Row(val id: Long, val name: String, val starred: Int, val times: Int)
        val rows = mutableListOf<Row>()
        runCatching {
            // Keep TIMES_CONTACTED for compatibility with providers that still populate it.
            @Suppress("DEPRECATION")
            val projection = arrayOf(
                ContactsContract.Contacts._ID,
                ContactsContract.Contacts.DISPLAY_NAME,
                ContactsContract.Contacts.STARRED,
                ContactsContract.Contacts.TIMES_CONTACTED,
            )
            resolver.query(
                ContactsContract.Contacts.CONTENT_URI,
                projection,
                "${ContactsContract.Contacts.DISPLAY_NAME} IS NOT NULL AND ${ContactsContract.Contacts.DISPLAY_NAME} != ''",
                null,
                null,
            )?.use { c ->
                val idIdx = c.getColumnIndex(ContactsContract.Contacts._ID)
                val nameIdx = c.getColumnIndex(ContactsContract.Contacts.DISPLAY_NAME)
                val starIdx = c.getColumnIndex(ContactsContract.Contacts.STARRED)
                @Suppress("DEPRECATION")
                val timesIdx = c.getColumnIndex(ContactsContract.Contacts.TIMES_CONTACTED)
                while (c.moveToNext() && rows.size < 1000) {
                    if (idIdx < 0 || nameIdx < 0) continue
                    val name = c.getString(nameIdx)?.let { WHITESPACE_REGEX.replace(it, " ") }?.trim().orEmpty()
                    if (name.isEmpty()) continue
                    rows.add(
                        Row(
                            id = c.getLong(idIdx),
                            name = name.take(64),
                            starred = if (starIdx >= 0) c.getInt(starIdx) else 0,
                            times = if (timesIdx >= 0) c.getInt(timesIdx) else 0,
                        )
                    )
                }
            }
        }
        val top = rows
            .sortedWith(
                compareByDescending<Row> { it.starred > 0 }
                    .thenByDescending { it.times }
                    .thenBy { it.name.lowercase(Locale.ROOT) }
            )
            .take(MAX_CONTACTS)
        val phones = mutableMapOf<Long, String>()
        val emails = mutableMapOf<Long, String>()
        if (top.isNotEmpty()) {
            val ids = top.map { it.id }
            val placeholders = ids.joinToString(",") { "?" }
            val args = ids.map { it.toString() }.toTypedArray()
            runCatching {
                resolver.query(
                    ContactsContract.CommonDataKinds.Phone.CONTENT_URI,
                    arrayOf(
                        ContactsContract.CommonDataKinds.Phone.CONTACT_ID,
                        ContactsContract.CommonDataKinds.Phone.NUMBER,
                    ),
                    "${ContactsContract.CommonDataKinds.Phone.CONTACT_ID} IN ($placeholders)",
                    args,
                    null,
                )?.use { c ->
                    val idIdx = c.getColumnIndex(ContactsContract.CommonDataKinds.Phone.CONTACT_ID)
                    val numIdx = c.getColumnIndex(ContactsContract.CommonDataKinds.Phone.NUMBER)
                    while (c.moveToNext()) {
                        if (idIdx < 0 || numIdx < 0) continue
                        val id = c.getLong(idIdx)
                        val number = c.getString(numIdx)?.trim().orEmpty()
                        if (number.isNotEmpty() && !phones.containsKey(id)) phones[id] = number
                    }
                }
            }
            runCatching {
                resolver.query(
                    ContactsContract.CommonDataKinds.Email.CONTENT_URI,
                    arrayOf(
                        ContactsContract.CommonDataKinds.Email.CONTACT_ID,
                        ContactsContract.CommonDataKinds.Email.ADDRESS,
                    ),
                    "${ContactsContract.CommonDataKinds.Email.CONTACT_ID} IN ($placeholders)",
                    args,
                    null,
                )?.use { c ->
                    val idIdx = c.getColumnIndex(ContactsContract.CommonDataKinds.Email.CONTACT_ID)
                    val addrIdx = c.getColumnIndex(ContactsContract.CommonDataKinds.Email.ADDRESS)
                    while (c.moveToNext()) {
                        if (idIdx < 0 || addrIdx < 0) continue
                        val id = c.getLong(idIdx)
                        val address = c.getString(addrIdx)?.trim().orEmpty()
                        if (address.isNotEmpty() && !emails.containsKey(id)) emails[id] = address
                    }
                }
            }
        }
        val contacts = top.map { ContactRecord(it.name, phones[it.id], emails[it.id]) }
        Log.i(TAG, "Contact cache loaded contacts=${contacts.size}")
        return ContactIndex(contacts)
    }
}

/** Pure view-id tail humanizer used by accessibility nodes without text/description. */
object AccessibilityLabels {
    private val CAMEL_BOUNDARY_REGEX = Regex("(?<=[a-z0-9])(?=[A-Z])")
    private val ACRONYM_BOUNDARY_REGEX = Regex("(?<=[A-Z])(?=[A-Z][a-z])")
    private val VIEW_ID_SEP_REGEX = Regex("[_\\-.]+")
    private val WHITESPACE_REGEX = Regex("\\s+")

    private val genericViewIds = setOf(
        "icon", "image", "img", "view", "item", "layout", "container", "root", "content",
        "group", "list", "recycler", "cell", "parent", "child", "widget", "button",
    )

    fun humanizeViewId(viewId: String?): String? {
        val raw = viewId?.trim().orEmpty()
        if (raw.isEmpty()) return null
        val tail = raw.substringAfterLast('/').substringAfterLast(':')
        if (tail.isEmpty()) return null
        val spaced = WHITESPACE_REGEX.replace(
            VIEW_ID_SEP_REGEX.replace(
                ACRONYM_BOUNDARY_REGEX.replace(
                    CAMEL_BOUNDARY_REGEX.replace(tail, " "),
                    " ",
                ),
                " ",
            ),
            " ",
        ).trim().lowercase(Locale.ROOT)
        if (spaced.isEmpty() || spaced.all { it.isDigit() }) return null
        if (spaced in genericViewIds) return null
        return spaced.take(64)
    }
}

/** Pure helpers for generic list navigation synonyms ("open the first one", "next"). */
object ListNavigation {
    private val TRAILING_BRACKET_REGEX = Regex("\\s*\\[[^\\]]*]\\s*$")
    private val NON_ALNUM_REGEX = Regex("[^a-z0-9]+")

    fun isLauncherPackage(packageName: String?): Boolean {
        val pkg = packageName?.lowercase(Locale.ROOT)?.trim().orEmpty()
        if (pkg.isEmpty()) return false
        return pkg.contains("nexuslauncher") || pkg.contains("launcher") || pkg.contains("trebuchet") || pkg.contains("lawnchair")
    }
    private val chromeLabels = setOf(
        "back", "navigate up", "up", "close", "cancel", "clear", "clear query", "more options",
        "more", "menu", "overflow menu", "options", "search", "search settings", "profile", "account",
        "settings", "filter", "sort", "share", "favorite", "favorites", "directions", "layers",
        "home", "explore", "saved", "tabs", "mic", "voice search", "open navigation drawer",
        "show navigation drawer", "navigation drawer", "map type", "my location", "recenter", "current location",
        "recents", "recent apps", "see all", "show all", "select", "edit", "done",
        "notifications", "notifications tab", "creations", "creations new content", "create",
        "collections", "photos", "for you", "following", "subscriptions", "library", "you",
        "inbox", "messages", "grok", "communities", "scroll to top", "add tab", "new posts", "new tweets", "show new posts", "x",
        "post options", "tweet options", "post", "new post", "compose", "create post", "create tweet",
        "unmute", "mute", "repost", "retweet", "like", "unlike", "reply", "bookmark", "remove bookmark",
        "comment", "share post", "copy link", "updates", "got it", "dismiss", "not now", "learn more",
        "free up space", "turn on backup", "backed up", "backing up",
    )

    private val nextControlLabels = setOf(
        "next", "next one", "next item", "next page", "next photo", "next picture", "next button",
        "forward", "forward button", "arrow forward",
    )

    private val prevControlLabels = setOf(
        "previous", "previous one", "previous item", "previous page", "previous photo", "previous picture",
        "previous button", "prev", "prev button",
    )

    enum class NextGesture { VERTICAL_FORWARD, HORIZONTAL_FORWARD }

    private fun norm(label: String): String =
        NON_ALNUM_REGEX.replace(
            TRAILING_BRACKET_REGEX.replace(label.lowercase(Locale.ROOT), ""),
            " ",
        ).trim()

    fun isChromeLabel(label: String): Boolean {
        val n = norm(label)
        if (n in chromeLabels) return true
        return n.startsWith("creations ") || n.endsWith(" navigation drawer") ||
            n.endsWith(" tab") || n.startsWith("show navigation ") || n.startsWith("open navigation ") ||
            n.endsWith(" options") || n.endsWith(" menu") || n.startsWith("signed in as ") ||
            n.contains(" backed up") || n.contains(" backing up") || n.contains(" storage used")
    }

    fun isNextControlLabel(label: String): Boolean = norm(label) in nextControlLabels

    fun isPrevControlLabel(label: String): Boolean = norm(label) in prevControlLabels

    private fun isChromeBand(node: PickNode): Boolean {
        val h = (node.bounds.bottom - node.bounds.top).coerceAtLeast(0)
        // Top app bar / chip row (small height near top) and bottom tab navigation bar.
        if (node.bounds.top < 170 && h < 160) return true
        if (node.bounds.bottom > 900 && node.bounds.top > 780) return true
        return false
    }

    private val memoryHeaderRegex = Regex(
        """^(?:featured|memories|spotlight|highlights)\b|\byears?\s+ago\b|^selfies\s+\d{4}$|^best\s+of\b|^trip\s+to\b"""
    )
    private val adBadgeRegex = Regex(
        """(?i)(?:^|[\s,·•|(\[])(?:ad|ads|promoted|sponsored|advertisement)(?:$|[\s,·•|)\]])"""
    )
    private val mediaOnlyLabels = setOf(
        "image", "photo", "video", "embedded video", "play video", "gif", "media",
        "picture", "media preview", "video player", "tweet photo", "post image",
        "play", "unmute", "mute",
    )
    private val mediaOnlyRegex = Regex(
        """^(?:embedded|play|pause|watch)\s+(?:video|gif|media|clip|photo|image)$"""
    )
    private val mediaViewIdRegex = Regex(
        """(?i)(?:media|image|photo|video|player|tweet_media|card_media|media_container)"""
    )
    private val goalMediaCue = Regex(
        """(?i)\b(?:photo|picture|pic|image|video|gif|media|clip|reel|short|thumbnail)\b"""
    )
    private val handleOnlyRegex = Regex("""^@[a-zA-Z0-9_]{1,30}$""")
    private val profileViewIdRegex = Regex(
        """(?i)(?:profile_image|profile_header|avatar|user_image|user_name|author_name|screen_name|header_profile|tweet_header)"""
    )
    private val feedActionLabelRegex = Regex(
        """^(?:like|unlike|repost|retweet|reply|bookmark|share|comment|impressions|views|quote)(?:\s+\d.*)?$"""
    )
    private val feedActionViewIdRegex = Regex(
        """(?i)(?:inline_like|inline_retweet|inline_repost|inline_reply|inline_bookmark|like_button|retweet_button|repost_button|reply_button|bookmark_button)"""
    )

    fun isFeaturedOrMemoryLabel(label: String): Boolean =
        memoryHeaderRegex.containsMatchIn(norm(label))

    fun isAdOrPromoted(label: String, context: String? = null): Boolean =
        adBadgeRegex.containsMatchIn(label) || (!context.isNullOrBlank() && adBadgeRegex.containsMatchIn(context))

    /** True for feed action buttons (Like, Repost, Reply, Bookmark, Share, Views). */
    fun isFeedActionLabel(label: String, viewId: String? = null): Boolean {
        val n = norm(label)
        if (feedActionLabelRegex.matches(n)) return true
        val id = viewId.orEmpty()
        return id.isNotEmpty() && feedActionViewIdRegex.containsMatchIn(id)
    }

    /** True for author avatar/name/handle profile-header links that open a profile instead of a post. */
    fun isAuthorProfileLink(node: PickNode): Boolean {
        val trimmed = node.label.trim()
        val n = norm(trimmed)
        if (handleOnlyRegex.matches(trimmed)) return true
        if (n == "profile" || n == "avatar" || n.endsWith(" profile") || n.endsWith(" avatar") || n.startsWith("view profile")) {
            return true
        }
        val id = node.viewId.orEmpty()
        return id.isNotEmpty() && profileViewIdRegex.containsMatchIn(id)
    }

    private fun authorMatches(authorQuery: String, label: String, context: String?): Boolean {
        val q = norm(authorQuery.removePrefix("@"))
        if (q.isEmpty()) return false
        val hay = norm(listOfNotNull(label, context).joinToString(" "))
        if (hay.isEmpty()) return false
        val tokens = hay.split(' ').filter { it.isNotEmpty() }
        val qTokens = q.split(' ').filter { it.isNotEmpty() }
        if (qTokens.all { qt -> tokens.any { t -> t == qt || (qt.length >= 4 && t.startsWith(qt)) } }) return true
        return q.length >= 3 && hay.replace(" ", "").contains(q.replace(" ", ""))
    }

    /**
     * Picks a post/tweet body card (skipping promoted ads, media-only nodes, chrome,
     * and author profile-header links). When [author] is provided, requires a match
     * against the card's label or context so the wrong post is never opened.
     */
    fun pickPost(nodes: List<PickNode>, author: String? = null, allowMedia: Boolean = false): PickNode? {
        val candidates = nodes.filter { n ->
            n.kind == "tap" && n.label.isNotBlank() &&
                !isChromeLabel(n.label) &&
                !isFeedActionLabel(n.label, n.viewId) &&
                !isAuthorProfileLink(n) &&
                !isFeaturedOrMemoryLabel(n.label) &&
                !isAdOrPromoted(n.label, n.context) &&
                (allowMedia || !isMediaOnlyNode(n.label, n.viewId))
        }
        if (candidates.isEmpty()) return null
        val scoped = if (!author.isNullOrBlank()) {
            candidates.filter { authorMatches(author, it.label, it.context) }
        } else candidates
        if (scoped.isEmpty()) return null
        val inViewport = scoped.filterNot { isChromeBand(it) }
        val pool = inViewport.ifEmpty { scoped }
        return pool.sortedWith(
            compareBy<PickNode> {
                if (it.bounds.top < 160) 1 else 0
            }.thenBy {
                val height = (it.bounds.bottom - it.bounds.top).coerceAtLeast(0)
                val area = (it.bounds.right - it.bounds.left).coerceAtLeast(0) * height
                when {
                    height >= 120 && area >= 60_000 -> 0
                    area >= 20_000 -> 1
                    else -> 2
                }
            }
                .thenBy { it.bounds.top }
                .thenBy { it.bounds.left }
        ).firstOrNull()
    }

    private val tweetInlineChromeLabels = setOf(
        "show original", "show translation", "translate post", "translate tweet",
        "see translation", "show more", "show less", "ad", "promoted", "sponsored",
    )

    /** Skips inline translation/expand/ad link children inside tweet cards so opening opens the thread. */
    fun isTweetInlineChromeLabel(label: String): Boolean {
        val n = norm(label)
        return n in tweetInlineChromeLabels || n.startsWith("show original") || n.startsWith("show translation") ||
            n.startsWith("translate post") || n.startsWith("translate tweet") || n.startsWith("see translation")
    }

    private fun actionVerbMatches(verb: String, node: PickNode): Boolean {
        val v = verb.lowercase(Locale.ROOT)
        val n = norm(node.label)
        val base = n.substringBefore(' ')
        return when (v) {
            "like" -> base == "like" && node.selected != true && node.checked != true && !n.contains("liked")
            "unlike" -> base == "unlike" || n.contains("unlike") || n.contains("liked") ||
                ((base == "like" || n.startsWith("like ")) && (node.selected == true || node.checked == true))
            "repost", "retweet" -> base == "repost" || base == "retweet"
            "bookmark" -> base == "bookmark"
            else -> base == v
        }
    }

    /**
     * Picks a feed action button (Like/Unlike/Repost/Bookmark), scoped to [author] when given
     * (or [preferredAuthor] for unliking the most recently liked post), and ignoring top-edge
     * clipped headerless action bars from scrolled-off posts.
     */
    fun pickFeedAction(
        nodes: List<PickNode>,
        verb: String,
        author: String? = null,
        preferredAuthor: String? = null,
    ): PickNode? {
        val matchingVerb = nodes.filter { it.kind == "tap" && actionVerbMatches(verb, it) }
        if (matchingVerb.isEmpty()) return null
        val unclipped = matchingVerb.filterNot { it.bounds.top < 190 && it.context.isNullOrBlank() }
        val pool = if (!author.isNullOrBlank()) {
            unclipped.filter { !it.context.isNullOrBlank() && authorMatches(author, "", it.context) }
        } else {
            val preferred = if (!preferredAuthor.isNullOrBlank() && verb.equals("unlike", ignoreCase = true)) {
                unclipped.filter { !it.context.isNullOrBlank() && authorMatches(preferredAuthor, "", it.context) }
            } else emptyList()
            val fullyVisible = unclipped.filter { it.bounds.top >= 190 && it.bounds.bottom <= 900 }
            val withContext = fullyVisible.filter { !it.context.isNullOrBlank() }
            preferred.ifEmpty { withContext.ifEmpty { fullyVisible.ifEmpty { unclipped } } }
        }
        if (pool.isEmpty()) return null
        return if (!author.isNullOrBlank()) {
            pool.minByOrNull { it.bounds.top }
        } else {
            // Primary visible post's action bar sits cleanly below the top header and closest to center.
            pool.minByOrNull { kotlin.math.abs(it.bounds.centerY - 560) }
        }
    }

    /** True for embedded media nodes (images/videos/GIFs) that open a lightbox rather than a thread. */
    fun isMediaOnlyNode(label: String, viewId: String? = null): Boolean {
        val n = norm(label)
        if (n in mediaOnlyLabels || mediaOnlyRegex.matches(n)) return true
        val id = viewId.orEmpty()
        return id.isNotEmpty() && mediaViewIdRegex.containsMatchIn(id)
    }

    fun goalRequestsMedia(goal: String): Boolean = goalMediaCue.containsMatchIn(goal)

    /** True when tapping a tall feed/tweet card should target its upper text band instead of center media. */
    fun shouldUseTextBandTap(node: PickNode, allowMedia: Boolean = false, packageName: String? = null): Boolean {
        if (allowMedia) return false
        val height = (node.bounds.bottom - node.bounds.top).coerceAtLeast(0)
        return height > 260 && (packageName == "com.twitter.android" || height > 320)
    }

    /**
     * Computes a safe upper text-band tap point for tall tweet/feed cards so tapping
     * does not hit embedded media in the vertical midpoint, the left avatar, or the right menu.
     */
    fun safeTapPoint(node: PickNode, packageName: String? = null): Pair<Int, Int> {
        val height = (node.bounds.bottom - node.bounds.top).coerceAtLeast(0)
        val width = (node.bounds.right - node.bounds.left).coerceAtLeast(0)
        if (height > 260 && (packageName == "com.twitter.android" || height > 320)) {
            val x = (node.bounds.left + (width * 0.35).toInt()).coerceIn(node.bounds.left, node.bounds.right)
            // Stay safely below the author header row (~top 22%) and above embedded media.
            val yOffset = (height * 0.28).toInt().coerceIn(72, 130)
            val y = (node.bounds.top + yOffset).coerceIn(node.bounds.top, node.bounds.bottom)
            return x to y
        }
        return node.bounds.centerX to node.bounds.centerY
    }

    /**
     * Picks the first real content card/tile after excluding top/bottom navigation chrome,
     * app-bar icons, generic tab labels, Featured/Memories carousel cards, promoted/ad cards,
     * and (unless [allowMedia] is true) embedded media-only nodes.
     * Prefers main-viewport cards over tiny chrome.
     */
    fun pickFirst(nodes: List<PickNode>, allowMedia: Boolean = false): PickNode? {
        val nonChromeLabel = nodes.filter { it.kind == "tap" && it.label.isNotBlank() && !isChromeLabel(it.label) }
        if (nonChromeLabel.isEmpty()) return null
        val nonActionOrProfile = nonChromeLabel.filterNot {
            isFeedActionLabel(it.label, it.viewId) || isAuthorProfileLink(it)
        }.ifEmpty { nonChromeLabel }
        val inViewport = nonActionOrProfile.filterNot { isChromeBand(it) }
        val nonFeatured = inViewport.filterNot { isFeaturedOrMemoryLabel(it.label) }
        val nonAd = nonFeatured.filterNot { isAdOrPromoted(it.label, it.context) }
        val nonMedia = if (allowMedia) nonAd else nonAd.filterNot { isMediaOnlyNode(it.label, it.viewId) }
        val pool = nonMedia.ifEmpty { nonAd.ifEmpty { nonFeatured.ifEmpty { inViewport.ifEmpty { nonActionOrProfile } } } }
        return pool.sortedWith(
            compareBy<PickNode> {
                if (it.bounds.top < 160) 1 else 0
            }.thenBy {
                val height = (it.bounds.bottom - it.bounds.top).coerceAtLeast(0)
                val area = (it.bounds.right - it.bounds.left).coerceAtLeast(0) * height
                when {
                    height >= 120 && area >= 60_000 -> 0
                    area >= 20_000 -> 1
                    else -> 2
                }
            }
                .thenBy { it.bounds.top }
                .thenBy { it.bounds.left }
        ).firstOrNull()
    }

    /** Chooses a vertical scroll for lists/grids and a horizontal swipe for single-item viewers. */
    fun nextGesture(nodes: List<PickNode>, verticalFeed: Boolean = false): NextGesture {
        if (verticalFeed) return NextGesture.VERTICAL_FORWARD
        val content = nodes.filter {
            it.kind == "tap" && it.label.isNotBlank() && !isChromeLabel(it.label) && !isNextControlLabel(it.label)
        }
        val rowBuckets = content.map { it.bounds.centerY / 80 }.distinct().size
        return if (content.size >= 4 && rowBuckets >= 3) NextGesture.VERTICAL_FORWARD
        else NextGesture.HORIZONTAL_FORWARD
    }
}

/**
 * Pure-JVM policy for picking a tweet/post body text child inside a tall feed card
 * without accidentally tapping the author header, @handle, avatar, timestamp, or media.
 */
object TweetClickPolicy {
    data class TextCandidate(
        val id: Int,
        val text: String,
        val viewId: String?,
        val bounds: NormalizedRect,
        val clickable: Boolean,
    )

    private val authorHeaderViewIdRegex = Regex(
        """(?i)(?:user_?name|screen_?name|profile|avatar|author|header|badge)"""
    )
    private val preferredBodyViewIdRegex = Regex(
        """(?i)(?:tweet_content_text|tweet_text|status_text|body_text|post_text)"""
    )
    private val relativeTimestampRegex = Regex(
        """(?i)^(?:·\s*)?(?:\d+\s*(?:s|m|h|d|w|mo|y|sec|min|hr|day|wk)|just\s+now|yesterday)(?:\s+ago)?$"""
    )
    private val inlineTimestampSuffixRegex = Regex(
        """(?i)\s*[·•]\s*\d+\s*(?:s|m|h|d|w)\s*$"""
    )
    private val whitespaceRegex = Regex("\\s+")

    fun isAuthorOrHeaderViewId(viewId: String?): Boolean {
        val id = viewId.orEmpty()
        return id.isNotEmpty() && authorHeaderViewIdRegex.containsMatchIn(id)
    }

    fun isPreferredBodyViewId(viewId: String?): Boolean {
        val id = viewId.orEmpty()
        return id.isNotEmpty() && preferredBodyViewIdRegex.containsMatchIn(id)
    }

    fun isTimestampOnly(text: String): Boolean =
        relativeTimestampRegex.matches(text.trim())

    fun isAuthorOrHeaderText(
        text: String,
        inTopHeaderBand: Boolean,
        hasTextBelow: Boolean,
        knownAuthor: String? = null,
    ): Boolean {
        val t = whitespaceRegex.replace(text, " ").trim()
        if (t.isEmpty()) return true
        if (t.startsWith("@") && !t.contains(' ')) return true
        if (isTimestampOnly(t)) return true
        if (!knownAuthor.isNullOrBlank()) {
            val ka = whitespaceRegex.replace(knownAuthor.lowercase(Locale.ROOT), " ").trim()
            val tl = inlineTimestampSuffixRegex.replace(t.lowercase(Locale.ROOT), "").trim()
            if (ka.length in 2..42 && !ka.contains('.') && (tl == ka || tl.startsWith("$ka @") || tl.startsWith("$ka ·"))) {
                return true
            }
        }
        if (inTopHeaderBand && hasTextBelow) return true
        if (inTopHeaderBand && t.contains(" @") && t.length <= 60) return true
        if (inTopHeaderBand && !t.contains(' ') && !t.any { it in ".!?,:;" } && t.length <= 28) return true
        return false
    }

    /**
     * Picks the safest tweet body text child inside [cardBounds], skipping author/header/profile
     * nodes and embedded media/chrome. Prefers clickable `tweet_content_text`/`tweet_text` nodes
     * below the top 22% header band; falls back to the longest safe non-clickable body text node
     * below the header so callers can tap its exact bounds via `text_band_tap`.
     */
    fun pickBestTweetBodyChild(
        cardBounds: NormalizedRect,
        candidates: List<TextCandidate>,
        knownAuthor: String? = null,
    ): TextCandidate? {
        val cardHeight = (cardBounds.bottom - cardBounds.top).coerceAtLeast(1)
        val headerCutoffY = cardBounds.top + (cardHeight * 0.22).toInt()
        val safePool = candidates.filter { c ->
            val txt = whitespaceRegex.replace(c.text, " ").trim()
            txt.length >= 3 &&
                !ListNavigation.isMediaOnlyNode(txt, c.viewId) &&
                !ListNavigation.isChromeLabel(txt) &&
                !ListNavigation.isTweetInlineChromeLabel(txt) &&
                !isAuthorOrHeaderViewId(c.viewId) &&
                !(txt.startsWith("@") && !txt.contains(' ')) &&
                !isTimestampOnly(txt)
        }
        if (safePool.isEmpty()) return null
        val hasTextBelow = safePool.any { it.bounds.top >= headerCutoffY && it.text.trim().length >= 6 }
        val filtered = safePool.filterNot { c ->
            val inTopHeaderBand = c.bounds.top < headerCutoffY
            isAuthorOrHeaderText(c.text, inTopHeaderBand, hasTextBelow, knownAuthor)
        }
        if (filtered.isEmpty()) return null
        return filtered.maxByOrNull { c ->
            val txtLen = c.text.trim().length.coerceAtMost(120)
            var score = txtLen
            if (isPreferredBodyViewId(c.viewId)) score += 300
            if (c.bounds.top >= headerCutoffY) score += 200
            if (c.clickable) score += 100
            score - (c.bounds.top - cardBounds.top) / 16
        }
    }
}
