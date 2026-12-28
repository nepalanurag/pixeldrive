package com.pixeldrive.agent.agent

import android.content.Intent
import android.net.Uri
import android.provider.AlarmClock
import android.provider.CalendarContract
import android.provider.MediaStore
import android.provider.Settings
import java.util.Calendar
import java.util.Locale

/**
 * Pure description of a native Android intent built by the instant fast path.
 * Unit tests assert this structure without touching the Android runtime.
 */
data class FastIntentSpec(
    val action: String,
    val dataUri: String? = null,
    val packageName: String? = null,
    val extras: Map<String, Any?> = emptyMap(),
    val requiresConfirmation: Boolean = false,
) {
    fun isSafeToLaunch(): Boolean {
        if (!FastIntentRegistry.isSafeStoredAction(action)) return false
        val trimmedPkg = packageName?.trim()?.takeIf { it.isNotEmpty() }
        if (trimmedPkg != null && (!FastIntentRegistry.isSafePackageName(trimmedPkg) || FastIntentRegistry.isDeniedPackage(trimmedPkg))) {
            return false
        }
        val trimmedUri = dataUri?.trim()?.takeIf { it.isNotEmpty() }
        if (trimmedUri != null && !FastIntentRegistry.isSafeIntentUri(trimmedUri, allowCalendarContent = true)) {
            return false
        }
        return true
    }

    fun toIntent(): Intent {
        if (!FastIntentRegistry.isSafeStoredAction(action)) {
            throw SecurityException("Blocked or invalid intent action")
        }
        val intent = Intent(action)
        val trimmedUri = dataUri?.trim()?.takeIf { it.isNotEmpty() }
        if (trimmedUri != null) {
            if (!FastIntentRegistry.isSafeIntentUri(trimmedUri, allowCalendarContent = true)) {
                throw SecurityException("Blocked or invalid intent URI")
            }
            intent.data = Uri.parse(trimmedUri)
        }
        val trimmedPkg = packageName?.trim()?.takeIf { it.isNotEmpty() }
        if (trimmedPkg != null) {
            if (!FastIntentRegistry.isSafePackageName(trimmedPkg) || FastIntentRegistry.isDeniedPackage(trimmedPkg)) {
                throw SecurityException("Blocked or invalid target package")
            }
            intent.setPackage(trimmedPkg)
        }
        for ((key, value) in extras) {
            if (key.isBlank()) continue
            when (value) {
                null -> Unit
                is String -> intent.putExtra(key, value)
                is Boolean -> intent.putExtra(key, value)
                is Int -> intent.putExtra(key, value)
                is Long -> intent.putExtra(key, value)
                is Array<*> -> intent.putExtra(key, value.filterIsInstance<String>().toTypedArray())
                else -> intent.putExtra(key, value.toString())
            }
        }
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return intent
    }
}

/**
 * Central registry for the zero-AI, zero-network instant fast path. It parses
 * built-in Android intents and user-stored shortcuts, and builds native intent
 * specs for [Tier1AExecutor]. All matching is deterministic and local.
 */
object FastIntentRegistry {
    private const val CALENDAR_EVENTS_URI = "content://com.android.calendar/events"
    private const val MAX_RAW_LENGTH = 512
    private const val MAX_NORMALIZED_LENGTH = 160
    private const val MAX_URI_LENGTH = 2048
    private val HEX_DIGITS = "0123456789ABCDEF".toCharArray()
    private val ALLOWED_TRAVEL_MODES = setOf("driving", "walking", "bicycling", "transit")
    private val STANDARD_PUBLIC_SCHEMES = setOf("http", "https", "geo", "tel", "sms", "smsto", "mailto")
    private val AMBIGUOUS_OPEN_TARGETS = setOf(
        "app", "application", "apps", "a", "an", "the", "my", "some", "any",
    )
    private val NON_RECIPIENT_FIRST_WORDS = setOf(
        "me", "my", "the", "a", "an", "that", "this", "it", "him", "her", "them", "someone",
    )
    private val BLOCKED_SCHEMES = setOf(
        "javascript", "vbscript", "data", "blob", "file", "content", "intent", "android-app",
        "package", "shell", "adb", "system", "root", "about", "view-source", "jar", "ftp",
        "ldap", "ldaps", "gopher", "dict", "devtools", "chrome-devtools", "chrome-extension",
        "moz-extension", "res", "asset", "android_asset", "android_res",
        "upi", "paytm", "phonepe", "gpay", "tez", "bhim", "venmo", "cashapp", "paypal", "zelle",
    )
    private val BLOCKED_INTENT_ACTIONS = setOf(
        Intent.ACTION_CALL,
        "android.intent.action.CALL_PRIVILEGED",
        "android.intent.action.CALL_EMERGENCY",
        Intent.ACTION_DELETE,
        "android.intent.action.UNINSTALL_PACKAGE",
        "android.intent.action.INSTALL_PACKAGE",
        "android.intent.action.INSTALL_FAILURE",
        "android.intent.action.FACTORY_RESET",
        "android.intent.action.MASTER_CLEAR",
        "android.intent.action.REBOOT",
        "android.intent.action.SHUTDOWN",
        "android.intent.action.REQUEST_SHUTDOWN",
        "com.android.internal.intent.action.REQUEST_SHUTDOWN",
        "android.app.action.ADD_DEVICE_ADMIN",
        "android.app.action.DEVICE_POLICY_MANAGER_STATE_CHANGED",
        "android.settings.APPLICATION_DEVELOPMENT_SETTINGS",
        "android.provider.Telephony.SMS_DELIVER",
    )
    /** Additional banking, brokerage, credit union, UPI, BNPL, and crypto packages beyond [SecurityGuardrails]. */
    private val EXTRA_DENIED_PACKAGES = setOf(
        "com.td", "com.tdbank", "com.td.mbanking", "com.usbank.mobilebanking",
        "com.pnc.ecommerce.mobile", "com.truist.mobile", "com.bmo.mobile",
        "com.regions.mobbanking", "com.huntington.m", "com.key.android",
        "com.citizensbank.mobile", "com.sofi.mobile", "com.chime.banking",
        "com.varo.mobile", "com.navyfederal.android", "com.fidelity.android",
        "com.vanguard.android", "com.etrade.mobilepro.activity", "com.robinhood.android",
        "com.webull.android", "com.tdameritrade.mobile3", "com.acorns.android",
        "com.betterment.android", "com.wealthfront.android", "com.creditkarma.mobile",
        "com.intuit.mint", "com.intuit.turbotax.mobile",
        "com.americanexpress.android.acctsvcs.us", "com.synchrony.mysynchrony",
        "com.barclaycardus", "com.marcus.android", "com.goldmansachs.marcus",
        "com.google.android.apps.nbu.paisa.user", "com.phonepe.app", "net.one97.paytm",
        "in.org.npci.upiapp", "com.zellepay.zelle", "com.klarna.android",
        "com.affirm.central", "com.afterpay.app", "com.transferwise.android",
        "com.remitly.androidapp", "com.westernunion.android.mtapp",
        "com.hsbc.hsbcukmobilebanking", "com.natwest.mobile", "com.santander.app",
        "com.starlingbank.android", "com.db.pw.mobilebanking", "com.ing.mobile",
        "com.commbank.netbank", "com.anz.android.gomoney", "com.westpac.banking",
        "com.scotiabank.banking", "com.rbc.mobile.android", "com.cibc.android.mobi",
        "com.icici.imobile", "com.csam.icici.bank.imobile", "com.snapwork.hdfc",
        "com.sbi.lotusintouch", "com.axis.mobile", "io.metamask",
        "com.wallet.crypto.trustapp", "com.crypto.multiwallet", "com.okinc.okex.gp",
        "com.gemini.android.app", "com.phantom.wallet", "co.mona.android",
        "com.ledger.live", "exodusmovement.exodus", "org.toshi", "com.plaid.link",
        "com.paypal.here", "com.braintreepayments", "com.squareup",
    )
    private val EXTRA_DENIED_SUBSTRINGS = listOf(
        "mobilebanking", "mobbanking", "netbank", "mbanking", "upiapp", "paytm", "phonepe",
        "robinhood", "fidelity", "vanguard", "etrade", "webull", "americanexpress",
        "creditkarma", "turbotax", "metamask", "trustwallet", "barclays", "scotiabank",
        "commbank", "westpac", "santander", "natwest", "starlingbank", "klarna",
        "afterpay", "remitly", "westernunion", "zellepay", "bankofscotland", "lloydsbank",
        "chasebank", "citimobile", "bankmobile", "cryptowallet", "ledgerlive",
        "exoduswallet", "navyfederal",
    )
    private val EXTRA_DENIED_SEGMENTS = setOf(
        "tdbank", "usbank", "truist", "hsbc", "hdfc", "icici", "bhim", "upi",
        "sofi", "chime", "amex", "zelle", "paisa", "revolut", "monzo", "n26",
        "affirm", "schwab", "usaa", "plaid", "venmo", "stripe", "citibank",
    )
    private val PACKAGE_NAME_REGEX = Regex("""^[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z0-9_]+)+$""")
    private val SCHEME_REGEX = Regex("""^[a-z][a-z0-9+.-]{1,31}$""")
    private val HOST_LABEL_REGEX = Regex("""^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$""")
    private val INTENT_ACTION_REGEX = Regex("""^[a-zA-Z][a-zA-Z0-9._-]{2,127}$""")
    private val TEMPLATE_PLACEHOLDER_REGEX = Regex("""\{[a-zA-Z0-9_]+\}""")
    private val WHITESPACE_REGEX = Regex("""\s+""")
    private val WALKING_SUFFIX_REGEX = Regex("""(?i)\s+(?:by\s+foot|on\s+foot|walking)$""")
    private val WALKING_PHRASE_REGEX = Regex("""(?i)\b(?:by\s+foot|on\s+foot|walking)\b""")
    private val TIME_OF_DAY_REGEX = Regex("""^(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.?|p\.m\.?)?$""")
    private val EMAIL_SUBJECT_REGEX = Regex("""^subject\s+(.+?)(?:\s+body\s+(.+))?$""")
    private val APP_SPECIFIER_REGEX = Regex(
        """\b(?:on|via|through)\s+(?:whatsapp|telegram|signal|messenger|slack|gmail|outlook)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val PHONE_TOKEN_REGEX = Regex("""^[+\d][\d\-()]{4,}$""")
    private val RECIPIENT_SEPARATOR_REGEX = Regex("""^(.+?)\s+(?:saying|that)\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val SINGLE_WORD_RECIPIENT_REGEX = Regex("""^[a-z][a-z0-9._-]{1,28}$""", RegexOption.IGNORE_CASE)
    private val LEAD_IN_REGEX = Regex("""^(?:saying|that)\s+""", RegexOption.IGNORE_CASE)
    private val ARTICLE_PREFIX_REGEX = Regex("""^(?:a|an)\s+""")
    private val SETTINGS_PAGE_EXACT: Map<String, SettingsPage> = mapOf(
        "wifi" to SettingsPage.WIFI,
        "wi-fi" to SettingsPage.WIFI,
        "wireless" to SettingsPage.WIFI,
        "bluetooth" to SettingsPage.BLUETOOTH,
        "display" to SettingsPage.DISPLAY,
        "display brightness" to SettingsPage.DISPLAY,
        "brightness" to SettingsPage.DISPLAY,
        "dark mode" to SettingsPage.DISPLAY,
        "dark theme" to SettingsPage.DISPLAY,
        "sound" to SettingsPage.SOUND,
        "sound and vibration" to SettingsPage.SOUND,
        "volume" to SettingsPage.SOUND,
        "audio" to SettingsPage.SOUND,
        "battery" to SettingsPage.BATTERY,
        "battery usage" to SettingsPage.BATTERY,
        "battery saver" to SettingsPage.BATTERY_SAVER,
        "power saving" to SettingsPage.BATTERY_SAVER,
        "app" to SettingsPage.APPS,
        "apps" to SettingsPage.APPS,
        "app info" to SettingsPage.APPS,
        "application" to SettingsPage.APPS,
        "applications" to SettingsPage.APPS,
        "location" to SettingsPage.LOCATION,
        "location services" to SettingsPage.LOCATION,
        "gps" to SettingsPage.LOCATION,
        "security" to SettingsPage.SECURITY,
        "lock screen" to SettingsPage.SECURITY,
        "accessibility" to SettingsPage.ACCESSIBILITY,
        "about phone" to SettingsPage.ABOUT_PHONE,
        "about device" to SettingsPage.ABOUT_PHONE,
        "about this phone" to SettingsPage.ABOUT_PHONE,
        "about this device" to SettingsPage.ABOUT_PHONE,
        "device info" to SettingsPage.ABOUT_PHONE,
        "device information" to SettingsPage.ABOUT_PHONE,
        "data usage" to SettingsPage.DATA_USAGE,
        "mobile data" to SettingsPage.DATA_USAGE,
        "night display" to SettingsPage.NIGHT_DISPLAY,
        "night light" to SettingsPage.NIGHT_DISPLAY,
        "blue light" to SettingsPage.NIGHT_DISPLAY,
        "nfc" to SettingsPage.NFC,
        "preferences" to SettingsPage.GENERAL,
        "settings" to SettingsPage.GENERAL,
    )
    private val SETTINGS_PAGE_ACTIONS: Map<SettingsPage, String> = mapOf(
        SettingsPage.WIFI to Settings.ACTION_WIFI_SETTINGS,
        SettingsPage.BLUETOOTH to Settings.ACTION_BLUETOOTH_SETTINGS,
        SettingsPage.DISPLAY to Settings.ACTION_DISPLAY_SETTINGS,
        SettingsPage.SOUND to Settings.ACTION_SOUND_SETTINGS,
        SettingsPage.BATTERY to Intent.ACTION_POWER_USAGE_SUMMARY,
        SettingsPage.BATTERY_SAVER to Settings.ACTION_BATTERY_SAVER_SETTINGS,
        SettingsPage.APPS to Settings.ACTION_APPLICATION_SETTINGS,
        SettingsPage.GENERAL to Settings.ACTION_SETTINGS,
        SettingsPage.LOCATION to Settings.ACTION_LOCATION_SOURCE_SETTINGS,
        SettingsPage.SECURITY to Settings.ACTION_SECURITY_SETTINGS,
        SettingsPage.ACCESSIBILITY to Settings.ACTION_ACCESSIBILITY_SETTINGS,
        SettingsPage.ABOUT_PHONE to Settings.ACTION_DEVICE_INFO_SETTINGS,
        SettingsPage.DATA_USAGE to Settings.ACTION_DATA_USAGE_SETTINGS,
        SettingsPage.NIGHT_DISPLAY to Settings.ACTION_NIGHT_DISPLAY_SETTINGS,
        SettingsPage.NFC to Settings.ACTION_NFC_SETTINGS,
    )

    internal fun containsControlChars(text: String): Boolean {
        for (i in 0 until text.length) {
            val ch = text[i]
            if (ch == '\u0000' || (ch.code < 0x20 && ch != '\t' && ch != '\n' && ch != '\r') || ch.code == 0x7F) {
                return true
            }
        }
        return false
    }

    /** Unified sensitive-package check combining [SecurityGuardrails] with banking/finance/crypto gaps. */
    internal fun isDeniedPackage(pkg: String?): Boolean {
        if (pkg.isNullOrBlank()) return false
        val p = pkg.trim().lowercase(Locale.ROOT)
        if (SecurityGuardrails.isDeniedPackage(p)) return true
        if (p in EXTRA_DENIED_PACKAGES) return true
        if (EXTRA_DENIED_SUBSTRINGS.any { p.contains(it) }) return true
        var start = 0
        for (i in 0..p.length) {
            val ch = if (i < p.length) p[i] else '.'
            if (ch == '.' || ch == '_' || ch == '-') {
                if (i > start && p.substring(start, i) in EXTRA_DENIED_SEGMENTS) return true
                start = i + 1
            }
        }
        return false
    }

    internal fun isSafePackageName(pkg: String): Boolean =
        pkg.length in 3..255 && !containsControlChars(pkg) && PACKAGE_NAME_REGEX.matches(pkg)

    internal fun isSafeDeepLinkScheme(rawScheme: String?): Boolean {
        val scheme = rawScheme?.trim()?.lowercase(Locale.ROOT) ?: return false
        return SCHEME_REGEX.matches(scheme) && scheme !in BLOCKED_SCHEMES
    }

    internal fun isValidHost(
        rawHost: String,
        allowWildcard: Boolean = false,
        requireDot: Boolean = false,
    ): Boolean {
        val trimmed = rawHost.trim().lowercase(Locale.ROOT)
        if (trimmed.isEmpty() || trimmed.length > 253) return false
        val host = if (allowWildcard && trimmed.startsWith("*.")) trimmed.substring(2) else trimmed
        if (host.isEmpty() || host.startsWith('.') || host.endsWith('.') || host.contains("..")) return false
        if (requireDot && '.' !in host) return false
        var start = 0
        var lastLabel = ""
        for (i in 0..host.length) {
            if (i == host.length || host[i] == '.') {
                if (i == start) return false
                val label = host.substring(start, i)
                if (label.length !in 1..63 || !HOST_LABEL_REGEX.matches(label)) return false
                lastLabel = label
                start = i + 1
            }
        }
        // Reject raw numeric/IPv4 targets for public http(s) URLs.
        if (requireDot && lastLabel.none { it in 'a'..'z' }) return false
        return true
    }

    internal fun isStandardPublicScheme(rawUri: String): Boolean {
        val colon = rawUri.indexOf(':')
        if (colon <= 0) return false
        return rawUri.substring(0, colon).trim().lowercase(Locale.ROOT) in STANDARD_PUBLIC_SCHEMES
    }

    internal fun isSafeIntentUri(rawUri: String, allowCalendarContent: Boolean = false): Boolean {
        val trimmed = rawUri.trim()
        if (trimmed.isEmpty() || trimmed.length > MAX_URI_LENGTH || containsControlChars(trimmed)) return false
        if (allowCalendarContent && trimmed == CALENDAR_EVENTS_URI) return true
        val colon = trimmed.indexOf(':')
        if (colon <= 0) return false
        val scheme = trimmed.substring(0, colon).lowercase(Locale.ROOT)
        if (!isSafeDeepLinkScheme(scheme)) return false
        val rest = trimmed.substring(colon + 1)
        if (rest.isBlank()) return false
        if (scheme == "http" || scheme == "https") {
            if (!rest.startsWith("//")) return false
            val afterSlashes = rest.substring(2)
            val authorityEnd = afterSlashes.indexOfFirst { it == '/' || it == '?' || it == '#' }
                .let { if (it < 0) afterSlashes.length else it }
            val authority = afterSlashes.substring(0, authorityEnd)
            if (authority.isEmpty() || authority.contains('@') || authority.contains('\\') || authority.any { it.isWhitespace() }) {
                return false
            }
            val portSep = authority.indexOf(':')
            val host = if (portSep >= 0) {
                val portStr = authority.substring(portSep + 1)
                val port = portStr.toIntOrNull() ?: return false
                if (port !in 1..65535 || portStr.length > 5 || authority.indexOf(':', portSep + 1) >= 0) return false
                authority.substring(0, portSep)
            } else {
                authority
            }
            return isValidHost(host, allowWildcard = false, requireDot = true)
        }
        if (rest.startsWith("//")) {
            val afterSlashes = rest.substring(2)
            if (afterSlashes.isBlank() || afterSlashes.startsWith('/')) return false
        }
        return true
    }

    internal fun isSafeDeepLinkTemplate(template: String): Boolean {
        if (template.isBlank() || containsControlChars(template)) return false
        val probe = TEMPLATE_PLACEHOLDER_REGEX.replace(template, "x")
        return isSafeIntentUri(probe, allowCalendarContent = false)
    }

    internal fun isSafeStoredAction(action: String): Boolean {
        val trimmed = action.trim()
        if (trimmed.isEmpty() || trimmed.length > 128 || containsControlChars(trimmed)) return false
        if (trimmed in BLOCKED_INTENT_ACTIONS) return false
        return '.' in trimmed && INTENT_ACTION_REGEX.matches(trimmed)
    }

    private val version = Regex(
        """^(?:what(?:'s| is)?|which|show|tell me)(?: the)? android version(?: (?:is this|am i (?:running|on)|do i have))?\??$|^android version\??$|^(?:what )?android (?:version )?am i (?:running|on)\??$"""
    )
    private val versionPhrase = Regex(
        """^(?!.*\b(?:update|upgrade|install|download|open|tap|click|and|then)\b).*\b(?:android|os)\s+version\b.*$"""
    )
    private val battery = Regex(
        """^(?:what(?:'s| is)|show|check|tell me)(?: the| my)? battery(?: (?:level|percentage|percent|status))?\??$|^battery(?: (?:level|percentage|percent|status))?\??$|^how much battery(?: (?:do i have|is left|left))?\??$|^(?:is|are)\s+(?:my|the)\s+(?:phone|device|battery)\s+charging\??$|^am\s+i\s+charging\??$"""
    )
    private val batteryPhrase = Regex(
        """^(?!.*\b(?:open|go\s+to|settings|saver|usage|health|optimize|drain|and|then)\b).*\bbattery\b.*\b(?:percent(?:age)?|level|charge|charging|left)\b.*$"""
    )
    private val back = Regex("""^(?:(?:go|navigate|take me|press|come)\s+)?back(?:\s+(?:a|one)\s+(?:page|screen|step)|\s+up)?$|^previous\s+(?:page|screen)$""")
    private val home = Regex("""^(?:go|navigate|return|take me)(?: to)?(?: the)? home(?: screen)?$|^home(?: screen)?$|^press home$""")
    private val closeCurrent = Regex(
        """^(?:close|exit|quit)\s+(?:it|this|that|the\s+(?:app|camera|screen|window|page))$"""
    )
    private val open = Regex("""^(?:open|launch|start)\s+(?:the\s+)?(?:app\s+)?(.+?)(?:\s+app)?$""")
    private val showPhotos = Regex(
        """^(?:show|open|view|see|display)\s+(?:me\s+)?(?:the\s+|my\s+)?(?:photos?|pictures?|gallery|photo\s+gallery)$"""
    )
    private val mapsDirections = Regex(
        """^(?:(?:get|show|give(?:\s+me)?|show\s+me)\s+)?(?:the\s+)?(?:(walking|driving|biking|cycling|transit)\s+)?(?:directions|route)\s+to\s+(?:the\s+)?(.+?)(?:\s+on\s+(?:google\s+)?maps)?$""" +
            """|^(?:navigate|drive|(walk)|take\s+me)\s+to\s+(?:the\s+)?(.+?)(?:\s+on\s+(?:google\s+)?maps)?$""" +
            """|^how\s+do\s+i\s+get\s+to\s+(?:the\s+)?(.+?)(?:\s+on\s+(?:google\s+)?maps)?$""" +
            """|^go\s+to\s+the\s+(library|cafe|coffee\s+shop|restaurant|store|grocery\s+store|pharmacy|hospital|park|museum|airport|gym|bank|station|mall|bakery|hotel|bar|market)$"""
    )
    private val mapsSearch = Regex(
        """^(?:find|search(?:\s+for)?|look\s+up)\s+(?:the\s+)?(.+?)\s+(?:on|in)\s+(?:google\s+)?maps$""" +
            """|^(?:open\s+)?(?:google\s+)?maps\s+(?:to|for)\s+(.+)$""" +
            """|^go\s+to\s+(?:the\s+)?(.+?)\s+on\s+(?:google\s+)?maps$"""
    )
    private val notificationPanel = Regex(
        """^(?:go\s+to|open|show|pull\s+down|bring\s+up)(?:\s+the)?\s+(?:notification\s+(?:panel|shade)|notifications?|shade)$"""
    )
    private val quickSettings = Regex(
        """^(?:go\s+to|open|show|pull\s+down|bring\s+up)(?:\s+the)?\s+(?:quick\s+settings(?:\s+panel)?|qs\s+panel)$"""
    )
    private val recents = Regex(
        """^(?:(?:go\s+to|open|show|view)(?:\s+the)?\s+)?(?:recent\s+apps?|recents?)$"""
    )
    private val clearAllApps = Regex(
        """^(?:clear|close|dismiss|kill|swipe\s+away)\s+(?:all\s+(?:the\s+)?|my\s+|every\s+)?(?:active\s+|open\s+|running\s+|recent\s+|background\s+)?apps$"""
    )
    private val lockScreen = Regex(
        """^lock$|^lock\s+(?:the\s+)?(?:screen|phone|device)$|^lock\s+my\s+phone$"""
    )
    private val screenshot = Regex(
        """^(?:take|capture|grab|get)\s+(?:a\s+)?screenshot$|^screenshot$"""
    )
    private val mediaPause = Regex(
        """^(?:pause|pause\s+(?:the\s+)?(?:video|music|song|audio|playback|media))$"""
    )
    private val mediaPlay = Regex(
        """^(?:play|resume|play\s+(?:the\s+)?(?:video|music|song|audio|playback|media)|resume\s+(?:the\s+)?(?:video|music|song|audio|playback|media))$"""
    )
    private val mediaPlayPause = Regex(
        """^(?:play\s+pause|play\s+or\s+pause|toggle\s+(?:play|playback|media))$"""
    )
    private val mediaNext = Regex(
        """^(?:next\s+(?:track|song|music|audio|media|playback)|skip\s+(?:track|song|music|audio)|skip\s+to\s+(?:the\s+)?next\s+(?:track|song|music)|go\s+to\s+(?:the\s+)?next\s+(?:track|song|music))$"""
    )
    private val mediaPrevious = Regex(
        """^(?:(?:previous|prev)\s+(?:track|song|music|audio|media|playback)|(?:go\s+)?back\s+(?:to\s+)?(?:the\s+)?(?:previous|prev)\s+(?:track|song|music)|go\s+to\s+(?:the\s+)?(?:previous|prev)\s+(?:track|song|music))$"""
    )
    private val settingsPage = Regex(
        """^(?:(?:go\s+to|open|show|launch)\s+)?(?:the\s+)?(?:system\s+)?(wi-?fi|bluetooth|display(?:\s+brightness)?|sound(?:\s+and\s+vibration)?|volume|battery\s+saver|power\s+saving|battery(?:\s+usage)?|apps?|app\s+info|applications?|location(?:\s+services)?|gps|security|accessibility|about\s+(?:this\s+)?(?:phone|device)|device\s+info(?:rmation)?|data\s+usage|mobile\s+data|night\s+display|night\s+light|nfc|preferences|settings)(?:\s+(?:settings|page|menu|app))?$""" +
            """|^(?:(?:go\s+to|open|show|launch)\s+)?(?:the\s+)?(brightness|dark\s+mode|dark\s+theme|blue\s+light|lock\s+screen|wireless|audio)\s+(?:settings|page|menu)$"""
    )
    private val waCall = Regex("""^(?:call|phone|ring)\s+(.+?)\s+(?:on|with|via)\s+whatsapp$|^whatsapp\s+call\s+(.+)$|^call\s+whatsapp\s+(.+)$""")
    private val waChat = Regex("""^(?:message|text|chat with|chat|send (?:a )?(?:message|text) to|whatsapp)\s+(.+?)\s+(?:on|via|through)\s+whatsapp$|^whatsapp\s+(?:message|text|chat(?: with)?)\s+(.+)$""")
    private val timer = Regex("""^(?:set|start|create)?\s*(?:a\s+)?timer(?:\s+for)?\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)(?:\s+(\d+)\s*(seconds?|secs?|s))?$|^set\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*(second|sec|minute|min|hour|hr)s?\s+timer$""")
    private val showTimers = Regex("""^(?:show|open|view|see|list|check)\s+(?:my\s+|the\s+)?timers?$|^what\s+timers?\s+(?:do\s+i\s+have|are\s+running|are\s+set)$|^timers?$""")
    private val dismissTimer = Regex("""^(?:dismiss|cancel|stop|turn\s+off|kill)\s+(?:the\s+|my\s+)?timers?$""")
    private val setAlarm = Regex("""^(?:(?:set|create|add)\s+)?(?:an?\s+)?alarm(?:\s+(?:for|at))?\s+(.+)$|^wake\s+me\s+up\s+at\s+(.+)$""")
    private val showAlarms = Regex("""^(?:show|open|view|see|list|check)\s+(?:my\s+|the\s+)?alarms?$|^what\s+alarms?\s+(?:do\s+i\s+have|are\s+set)$|^alarms?$""")
    private val dismissAlarm = Regex("""^(?:dismiss|cancel|stop|turn\s+off|kill)\s+(?:the\s+|my\s+)?alarms?$""")
    private val flashlightOn = Regex("""^(?:turn\s+on|switch\s+on|enable)\s+(?:the\s+)?(?:flashlight|torch)$|^(?:flashlight|torch)\s+on$""")
    private val flashlightOff = Regex("""^(?:turn\s+off|switch\s+off|disable)\s+(?:the\s+)?(?:flashlight|torch)$|^(?:flashlight|torch)\s+off$""")
    private val volumeUp = Regex("""^(?:turn\s+)?volume\s+up$|^(?:increase|raise|turn\s+up)\s+(?:the\s+)?volume$|^louder$|^turn\s+it\s+up$""")
    private val volumeDown = Regex("""^(?:turn\s+)?volume\s+down$|^(?:decrease|lower|turn\s+down)\s+(?:the\s+)?volume$|^quieter$|^turn\s+it\s+down$""")
    private val mute = Regex("""^mute$|^mute\s+(?:the\s+)?(?:volume|sound|audio)$|^silence$""")
    private val unmute = Regex("""^unmute$|^unmute\s+(?:the\s+)?(?:volume|sound|audio)$|^unsilence$""")
    private val setVolumePercent = Regex("""^(?:set\s+)?volume(?:\s+to)?\s+(\d{1,3})\s*(?:%|percent)?$""")
    private val ringerMode = Regex("""^(?:set\s+)?(?:ringer|phone)\s+(?:to\s+)?(silent|vibrate|normal|ring)$|^(silent|vibrate|ring|normal)\s+mode$""")
    private val callContact = Regex("""^(?:call|dial|phone)\s+(.+)$""")
    private val smsDraft = Regex("""^(?:text|sms)\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val emailDraft = Regex("""^(?:send\s+(?:an?\s+)?)?(?:email|mail)\s+(?:to\s+)?(.+)$""")
    private val calendarVerb = Regex("""^(?:schedule|create|add|new|make)\s+(.+)$""")
    private val calendarEventPrefix = Regex("""^(?:calendar\s+)?event\s+""")
    private val calendarTime = Regex("""^(.+?)\s+(?:(today|tomorrow)\s+)?(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight)$""")
    private val videoCamera = Regex("""^(?:video\s+camera|open\s+video\s+camera|start\s+video\s+camera)$""")
    private val selfieCamera = Regex("""^(?:take\s+(?:a\s+)?selfie|capture\s+(?:a\s+)?selfie|selfie|front\s+camera\s+selfie)$""")
    private val internetPanel = Regex(
        """^(?:open\s+)?(?:internet|connectivity)\s+(?:panel|settings|quick\s+settings)$|""" +
            """^(?:turn\s+(?:on|off)|enable|disable)\s+wi-?fi$|^wi-?fi\s+panel$|^open\s+internet\s+panel$"""
    )
    private val bluetoothQuick = Regex(
        """^(?:turn\s+(?:on|off)|enable|disable)\s+bluetooth$|^bluetooth\s+panel$|^open\s+bluetooth\s+panel$"""
    )

    fun parse(
        raw: String,
        storedIntents: List<StoredIntent> = emptyList(),
        contacts: ContactIndex = ContactIndex.EMPTY,
        nowMillis: Long = System.currentTimeMillis(),
    ): InstantCommand? {
        if (raw.isEmpty() || raw.length > MAX_RAW_LENGTH || containsControlChars(raw)) return null
        val text = CommandParser.stripPolitePrefix(CommandParser.normalize(raw))
        if (text.isEmpty() || text.length > MAX_NORMALIZED_LENGTH) return null

        // User-stored shortcuts and deep links win over generic built-ins.
        matchStored(text, storedIntents)?.let { return InstantCommand.StoredIntentMatch(it) }

        if (version.matches(text) || versionPhrase.matches(text)) return InstantCommand.AndroidVersion
        if (battery.matches(text) || batteryPhrase.matches(text)) return InstantCommand.BatteryLevel
        if (back.matches(text)) return InstantCommand.GoBack
        if (home.matches(text) || closeCurrent.matches(text)) return InstantCommand.GoHome
        if (notificationPanel.matches(text)) return InstantCommand.NotificationPanel
        if (quickSettings.matches(text)) return InstantCommand.QuickSettings
        if (clearAllApps.matches(text)) return InstantCommand.ClearAllApps
        if (recents.matches(text)) return InstantCommand.Recents
        if (lockScreen.matches(text)) return InstantCommand.LockScreen
        if (screenshot.matches(text)) return InstantCommand.TakeScreenshot
        if (mediaPause.matches(text)) return InstantCommand.MediaControl(MediaAction.PAUSE)
        if (mediaPlay.matches(text)) return InstantCommand.MediaControl(MediaAction.PLAY)
        if (mediaPlayPause.matches(text)) return InstantCommand.MediaControl(MediaAction.PLAY_PAUSE)
        if (mediaNext.matches(text)) return InstantCommand.MediaControl(MediaAction.NEXT)
        if (mediaPrevious.matches(text)) return InstantCommand.MediaControl(MediaAction.PREVIOUS)

        // Alarms and timers.
        if (showTimers.matches(text)) return InstantCommand.ShowTimers
        if (dismissTimer.matches(text)) return InstantCommand.DismissTimer
        if (showAlarms.matches(text)) return InstantCommand.ShowAlarms
        if (dismissAlarm.matches(text)) return InstantCommand.DismissAlarm
        setAlarm.matchEntire(text)?.let { m ->
            val timeText = m.groupValues[1].ifBlank { m.groupValues[2] }.trim()
            parseTimeOfDay(timeText)?.let { (hour, minute) ->
                return InstantCommand.SetAlarm(hour, minute)
            }
        }
        parseTimer(text)?.let { return it }

        // System controls.
        if (flashlightOn.matches(text)) return InstantCommand.Flashlight(true)
        if (flashlightOff.matches(text)) return InstantCommand.Flashlight(false)
        if (volumeUp.matches(text)) return InstantCommand.Volume(VolumeAction.UP)
        if (volumeDown.matches(text)) return InstantCommand.Volume(VolumeAction.DOWN)
        if (mute.matches(text)) return InstantCommand.Volume(VolumeAction.MUTE)
        if (unmute.matches(text)) return InstantCommand.Volume(VolumeAction.UNMUTE)
        setVolumePercent.matchEntire(text)?.let { m ->
            val percent = m.groupValues[1].toIntOrNull()
            if (percent != null && percent in 0..100) return InstantCommand.SetVolumePercent(percent)
        }
        ringerMode.matchEntire(text)?.let { m ->
            val rawMode = m.groupValues[1].ifBlank { m.groupValues[2] }
            val mode = when (rawMode) {
                "silent" -> RingerModeAction.SILENT
                "vibrate" -> RingerModeAction.VIBRATE
                else -> RingerModeAction.NORMAL
            }
            return InstantCommand.RingerMode(mode)
        }

        // Connectivity panels.
        if (internetPanel.matches(text)) return InstantCommand.InternetPanel
        if (bluetoothQuick.matches(text)) return InstantCommand.OpenSettings(SettingsPage.BLUETOOTH)

        settingsPage.matchEntire(text)?.let { m ->
            val key = m.groupValues[1].ifBlank { m.groupValues[2] }
            return InstantCommand.OpenSettings(settingsPageFor(key))
        }

        // Messaging and calling.
        waCall.matchEntire(text)?.let { m ->
            val who = m.groupValues[1].ifBlank { m.groupValues[2] }.ifBlank { m.groupValues[3] }.trim()
            if (who.isNotBlank() && who.length <= 60 && !containsMultiStepConnector(who) && who.any { it.isLetterOrDigit() }) {
                return InstantCommand.WhatsAppCall(who)
            }
        }
        waChat.matchEntire(text)?.let { m ->
            val who = m.groupValues[1].ifBlank { m.groupValues[2] }.trim()
            if (who.isNotBlank() && who.length <= 60 && !containsMultiStepConnector(who) && who.any { it.isLetterOrDigit() }) {
                return InstantCommand.WhatsAppChat(who)
            }
        }
        parseSms(text, contacts, raw)?.let { return it }
        parseEmail(text, contacts)?.let { return it }
        callContact.matchEntire(text)?.let { m ->
            val who = m.groupValues[1].trim()
            if (who.isNotBlank() && who.length <= 60 && !containsMultiStepConnector(who) &&
                !who.contains("whatsapp") && who.any { it.isLetterOrDigit() }
            ) {
                return InstantCommand.CallContact(who)
            }
        }

        // Calendar and camera modes.
        parseCalendarEvent(text, nowMillis)?.let { return it }
        if (videoCamera.matches(text)) return InstantCommand.VideoCamera
        if (selfieCamera.matches(text)) return InstantCommand.SelfieCamera

        if (showPhotos.matches(text)) return InstantCommand.OpenApp("photos")
        mapsDirections.matchEntire(text)?.let { m ->
            val modeWord = m.groupValues[1].ifBlank { m.groupValues[3] }
            val travelMode = when (modeWord) {
                "walking", "walk" -> "walking"
                "biking", "cycling" -> "bicycling"
                "driving" -> "driving"
                "transit" -> "transit"
                else -> null
            }
            val rawPlace = m.groupValues[2]
                .ifBlank { m.groupValues[4] }
                .ifBlank { m.groupValues[5] }
                .ifBlank { m.groupValues[6] }
                .trim()
            val place = WALKING_SUFFIX_REGEX.replace(rawPlace, "").trim()
            val finalMode = travelMode ?: if (WALKING_PHRASE_REGEX.containsMatchIn(rawPlace)) "walking" else null
            if (place.isNotBlank() && place.any { it.isLetterOrDigit() } &&
                !containsMultiStepConnector(place) && !DeicticResolver.isDeicticPlace(place)
            ) {
                return InstantCommand.NavigateMaps(place, directions = true, travelMode = finalMode)
            }
        }
        mapsSearch.matchEntire(text)?.let { m ->
            val place = m.groupValues[1].ifBlank { m.groupValues[2] }.ifBlank { m.groupValues[3] }.trim()
            if (place.isNotBlank() && place.any { it.isLetterOrDigit() } &&
                !containsMultiStepConnector(place) && !DeicticResolver.isDeicticPlace(place)
            ) {
                return InstantCommand.NavigateMaps(place, directions = false)
            }
        }
        open.matchEntire(text)?.let { m ->
            val target = m.groupValues[1].trim()
            if (target.isNotBlank() && target.length <= 48 &&
                target !in AMBIGUOUS_OPEN_TARGETS &&
                target.any { it.isLetterOrDigit() } &&
                !containsMultiStepConnector(target)
            ) {
                return InstantCommand.OpenApp(target)
            }
        }
        return null
    }

    private fun containsMultiStepConnector(text: String): Boolean =
        text.contains(" and ") || text.contains(" then ") || text.contains(" after that ")

    /** Exact normalized trigger/alias match against the in-RAM stored intents. */
    fun matchStored(text: String, storedIntents: List<StoredIntent>): StoredIntent? {
        if (storedIntents.isEmpty()) return null
        val normalized = CommandParser.normalize(text)
        if (normalized.isEmpty()) return null
        for (intent in storedIntents) {
            if (CommandParser.normalize(intent.trigger) == normalized) return intent
            for (alias in intent.aliases) {
                if (CommandParser.normalize(alias) == normalized) return intent
            }
        }
        return null
    }

    /** Builds a native intent description for commands that launch an Android intent. */
    fun buildIntentSpec(
        command: InstantCommand,
        contacts: ContactIndex = ContactIndex.EMPTY,
        deepLinkResolver: ((String) -> DeepLinkMatch?)? = null,
    ): FastIntentSpec? = when (command) {
        is InstantCommand.SetTimer -> if (command.seconds in 1..86_400) {
            FastIntentSpec(
                action = AlarmClock.ACTION_SET_TIMER,
                extras = mapOf(
                    AlarmClock.EXTRA_LENGTH to command.seconds,
                    AlarmClock.EXTRA_MESSAGE to command.label,
                    AlarmClock.EXTRA_SKIP_UI to true,
                ),
            )
        } else null
        InstantCommand.ShowTimers -> FastIntentSpec(AlarmClock.ACTION_SHOW_TIMERS)
        InstantCommand.DismissTimer -> FastIntentSpec(AlarmClock.ACTION_DISMISS_TIMER)
        is InstantCommand.SetAlarm -> if (command.hour in 0..23 && command.minute in 0..59) {
            FastIntentSpec(
                action = AlarmClock.ACTION_SET_ALARM,
                extras = mapOf(
                    AlarmClock.EXTRA_HOUR to command.hour,
                    AlarmClock.EXTRA_MINUTES to command.minute,
                    AlarmClock.EXTRA_SKIP_UI to true,
                ),
            )
        } else null
        InstantCommand.ShowAlarms -> FastIntentSpec(AlarmClock.ACTION_SHOW_ALARMS)
        InstantCommand.DismissAlarm -> FastIntentSpec(
            action = AlarmClock.ACTION_DISMISS_ALARM,
            extras = mapOf(AlarmClock.EXTRA_ALARM_SEARCH_MODE to AlarmClock.ALARM_SEARCH_MODE_NEXT),
        )
        is InstantCommand.CallContact -> contacts.phone(command.contact)
            ?.trim()?.takeIf { it.isNotEmpty() && !containsControlChars(it) }
            ?.let { dialSpec(it) }
        is InstantCommand.SmsDraft -> if (command.message.length <= 500 && !containsControlChars(command.message)) {
            contacts.phone(command.contact)
                ?.trim()?.takeIf { it.isNotEmpty() && !containsControlChars(it) }
                ?.let { smsSpec(it, command.message) }
        } else null
        is InstantCommand.EmailDraft -> {
            val subjectOk = command.subject == null || !containsControlChars(command.subject)
            val bodyOk = !containsControlChars(command.body)
            if (subjectOk && bodyOk) {
                contacts.email(command.contact)
                    ?.trim()?.takeIf { it.contains('@') && !containsControlChars(it) }
                    ?.let { emailSpec(it, command.subject, command.body) }
            } else null
        }
        is InstantCommand.CalendarEvent -> if (
            command.title.isNotBlank() && !containsControlChars(command.title) &&
            command.startMillis > 0L && command.endMillis >= command.startMillis
        ) {
            FastIntentSpec(
                action = Intent.ACTION_INSERT,
                dataUri = CALENDAR_EVENTS_URI,
                extras = mapOf(
                    CalendarContract.Events.TITLE to command.title,
                    CalendarContract.EXTRA_EVENT_BEGIN_TIME to command.startMillis,
                    CalendarContract.EXTRA_EVENT_END_TIME to command.endMillis,
                ),
            )
        } else null
        InstantCommand.VideoCamera -> FastIntentSpec(MediaStore.INTENT_ACTION_VIDEO_CAMERA)
        InstantCommand.SelfieCamera -> FastIntentSpec(
            action = MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA,
            extras = mapOf(
                "android.intent.extras.CAMERA_FACING" to 1,
                "android.intent.extras.LENS_FACING_FRONT" to 1,
                "android.intent.extra.USE_FRONT_CAMERA" to true,
            ),
        )
        is InstantCommand.NavigateMaps -> if (command.query.isNotBlank() && !containsControlChars(command.query)) {
            mapsSpec(command.query, command.directions, command.travelMode)
        } else null
        InstantCommand.InternetPanel -> FastIntentSpec(Settings.Panel.ACTION_INTERNET_CONNECTIVITY)
        is InstantCommand.OpenSettings -> SETTINGS_PAGE_ACTIONS[command.page]?.let { FastIntentSpec(it) }
        is InstantCommand.StoredIntentMatch -> {
            val stored = command.intent
            if (!isSafeStoredAction(stored.action)) return null
            val explicitPkg = stored.packageName?.trim()?.takeIf { it.isNotEmpty() }
            if (explicitPkg != null && (!isSafePackageName(explicitPkg) || isDeniedPackage(explicitPkg))) {
                return null
            }
            val uri = stored.dataUri?.trim()?.takeIf { it.isNotEmpty() }
            if (uri != null && !isSafeIntentUri(uri, allowCalendarContent = false)) return null
            val deepLink = if (stored.action == Intent.ACTION_VIEW && uri != null && deepLinkResolver != null) {
                deepLinkResolver(uri)
            } else null
            val resolvedPkg = deepLink?.app?.packageName?.trim()?.takeIf { it.isNotEmpty() }
            if (resolvedPkg != null && (!isSafePackageName(resolvedPkg) || isDeniedPackage(resolvedPkg))) {
                return null
            }
            if (explicitPkg == null && stored.action == Intent.ACTION_VIEW && uri != null &&
                deepLinkResolver != null && resolvedPkg == null && !isStandardPublicScheme(uri)
            ) {
                return null
            }
            FastIntentSpec(
                action = stored.action,
                dataUri = uri,
                packageName = explicitPkg ?: resolvedPkg,
                extras = stored.extras,
                requiresConfirmation = stored.requiresConfirmation,
            )
        }
        else -> null
    }

    fun dialSpec(number: String): FastIntentSpec =
        FastIntentSpec(action = Intent.ACTION_DIAL, dataUri = "tel:${encodeUriPart(number)}")

    fun smsSpec(number: String, message: String): FastIntentSpec =
        FastIntentSpec(
            action = Intent.ACTION_SENDTO,
            dataUri = "smsto:${encodeUriPart(number)}",
            extras = mapOf("sms_body" to message),
        )

    fun emailSpec(address: String, subject: String?, body: String): FastIntentSpec {
        val extras = linkedMapOf<String, Any?>()
        if (!subject.isNullOrBlank()) extras[Intent.EXTRA_SUBJECT] = subject
        if (body.isNotBlank()) extras[Intent.EXTRA_TEXT] = body
        return FastIntentSpec(
            action = Intent.ACTION_SENDTO,
            dataUri = "mailto:${encodeUriPart(address)}",
            extras = extras,
        )
    }

    fun mapsSpec(query: String, directions: Boolean = true, travelMode: String? = null): FastIntentSpec =
        if (directions) {
            val safeMode = travelMode?.trim()?.lowercase(Locale.ROOT)?.takeIf { it in ALLOWED_TRAVEL_MODES }
            val modeParam = safeMode?.let { "&travelmode=$it" }.orEmpty()
            FastIntentSpec(
                action = Intent.ACTION_VIEW,
                dataUri = "https://www.google.com/maps/dir/?api=1&destination=${encodeUriPart(query)}$modeParam",
            )
        } else {
            FastIntentSpec(action = Intent.ACTION_VIEW, dataUri = "geo:0,0?q=${encodeUriPart(query)}")
        }

    internal fun encodeUriPart(raw: String): String {
        val out = StringBuilder(raw.length + 8)
        for (byte in raw.toByteArray(Charsets.UTF_8)) {
            val value = byte.toInt() and 0xFF
            val ch = value.toChar()
            if (value < 128 && (ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9' || ch in "-._~@+")) {
                out.append(ch)
            } else {
                out.append('%').append(HEX_DIGITS[value ushr 4]).append(HEX_DIGITS[value and 0x0F])
            }
        }
        return out.toString()
    }

    internal fun parseTimeOfDay(raw: String): Pair<Int, Int>? {
        val t = raw.trim().lowercase(Locale.ROOT).replace(WHITESPACE_REGEX, " ")
        if (t == "noon") return 12 to 0
        if (t == "midnight") return 0 to 0
        val m = TIME_OF_DAY_REGEX.matchEntire(t) ?: return null
        var hour = m.groupValues[1].toIntOrNull() ?: return null
        val minute = m.groupValues[2].ifBlank { "0" }.toIntOrNull() ?: return null
        if (minute !in 0..59) return null
        val suffix = m.groupValues[3].replace(".", "")
        if (suffix.isNotEmpty()) {
            if (hour !in 1..12) return null
            if (suffix == "am") {
                if (hour == 12) hour = 0
            } else {
                if (hour != 12) hour += 12
            }
        } else if (hour !in 0..23) {
            return null
        }
        return hour to minute
    }

    private fun parseTimer(text: String): InstantCommand.SetTimer? {
        val m = timer.matchEntire(text) ?: return null
        val groups = m.groupValues
        if (groups[5].isNotBlank()) {
            val base = groups[5].toDoubleOrNull()?.takeIf { it.isFinite() && it in 0.0..86_400.0 } ?: return null
            val seconds = CommandParser.durationSeconds(base, groups[6])
            if (seconds !in 1..86_400) return null
            return InstantCommand.SetTimer(seconds, "Timer")
        }
        val base = groups[1].toDoubleOrNull()?.takeIf { it.isFinite() && it in 0.0..86_400.0 } ?: return null
        val extra = if (groups[3].isNotBlank()) {
            groups[3].toIntOrNull()?.takeIf { it in 0..86_400 } ?: return null
        } else 0
        val baseSeconds = CommandParser.durationSeconds(base, groups[2])
        if (baseSeconds !in 0..86_400) return null
        val seconds = baseSeconds + extra
        if (seconds !in 1..86_400) return null
        return InstantCommand.SetTimer(seconds, "Timer")
    }

    private fun parseSms(text: String, contacts: ContactIndex, raw: String = text): InstantCommand.SmsDraft? {
        val m = smsDraft.matchEntire(text) ?: return null
        val rest = m.groupValues[1].trim()
        if (rest.isEmpty() || containsAppSpecifier(rest)) return null
        val strippedRaw = CommandParser.stripPolitePrefix(raw.trim())
        val rawRest = smsDraft.matchEntire(strippedRaw)?.groupValues?.get(1)?.trim() ?: rest
        val (recipient, message) = splitRecipient(rest, contacts, rawRest)
        if (recipient.isBlank() || message.isBlank()) return null
        if (message.length > 500) return null
        return InstantCommand.SmsDraft(recipient, message)
    }

    private fun parseEmail(text: String, contacts: ContactIndex): InstantCommand.EmailDraft? {
        val m = emailDraft.matchEntire(text) ?: return null
        val rest = m.groupValues[1].trim()
        if (rest.isEmpty() || containsAppSpecifier(rest)) return null
        val (recipient, remainder) = splitRecipientAllowEmpty(rest, contacts)
        if (recipient.isBlank()) return null
        val hasAddress = recipient.contains("@")
        val knownContact = contacts.resolveUnique(recipient) != null
        val explicitAbout = remainder.trim().startsWith("about ")
        if (!hasAddress && !knownContact && !explicitAbout) return null
        var subject: String? = null
        var body = remainder.trim()
        val subjectMatch = EMAIL_SUBJECT_REGEX.matchEntire(body)
        if (subjectMatch != null) {
            subject = subjectMatch.groupValues[1].trim()
            body = subjectMatch.groupValues[2].trim()
        } else if (body.startsWith("about ")) {
            subject = body.removePrefix("about ").trim()
            body = ""
        }
        if (body.length > 1000 || (subject?.length ?: 0) > 200) return null
        return InstantCommand.EmailDraft(recipient, subject, body)
    }

    private fun containsAppSpecifier(rest: String): Boolean = APP_SPECIFIER_REGEX.containsMatchIn(rest)

    private fun splitRecipient(rest: String, contacts: ContactIndex, rawRest: String = rest): Pair<String, String> {
        val (recipient, remainder) = splitRecipientAllowEmpty(rest, contacts, rawRest)
        return recipient to remainder.trim()
    }

    private fun splitRecipientAllowEmpty(rest: String, contacts: ContactIndex, rawRest: String = rest): Pair<String, String> {
        contacts.longestPrefixMatch(rest)?.let { (_, remainder) ->
            val matched = rest.substring(0, rest.length - remainder.length).trim()
            if (matched.isNotEmpty()) return matched to stripLeadIn(remainder.trim())
        }
        val words = rest.split(WHITESPACE_REGEX).filter { it.isNotEmpty() }
        if (words.isEmpty()) return "" to ""
        if (words.first().contains("@")) {
            return words.first() to words.drop(1).joinToString(" ")
        }
        if (PHONE_TOKEN_REGEX.matches(words.first())) {
            return words.first() to words.drop(1).joinToString(" ")
        }
        val separator = RECIPIENT_SEPARATOR_REGEX.matchEntire(rest)
        if (separator != null) {
            val recipient = separator.groupValues[1].trim()
            val remainder = separator.groupValues[2].trim()
            if (recipient.isNotEmpty() && remainder.isNotEmpty()) {
                val anyMatch = contacts.resolve(recipient) != null
                if (!anyMatch || contacts.resolveUnique(recipient) != null) return recipient to remainder
                return "" to ""
            }
        }
        // Even with a populated contact index, keep clear single-word "text <Name> <msg>"
        // (when the second word is lowercase, avoiding splitting multi-word names like "Unknown Person")
        // and "email <Name> about <subject>" patterns so Tier 1A fails fast instead of hitting NPU.
        val firstWord = words.first()
        val rawWords = rawRest.split(WHITESPACE_REGEX).filter { it.isNotEmpty() }
        val secondWordIsCapitalized = rawWords.size >= 2 && rawWords[1].firstOrNull()?.isUpperCase() == true
        val clearAbout = words.size >= 3 && words[1].equals("about", ignoreCase = true)
        val clearSingleWordSms = contacts.contacts.isNotEmpty() && words.size >= 2 && !secondWordIsCapitalized &&
            SINGLE_WORD_RECIPIENT_REGEX.matches(firstWord) &&
            firstWord.lowercase(Locale.ROOT) !in NON_RECIPIENT_FIRST_WORDS
        if (clearAbout || clearSingleWordSms) {
            return firstWord to stripLeadIn(words.drop(1).joinToString(" "))
        }
        if (contacts.contacts.isNotEmpty()) return "" to ""
        if (words.size == 1) return words.first() to ""
        return words.first() to words.drop(1).joinToString(" ")
    }

    private fun stripLeadIn(remainder: String): String = LEAD_IN_REGEX.replaceFirst(remainder, "").trim()

    private fun parseCalendarEvent(text: String, nowMillis: Long): InstantCommand.CalendarEvent? {
        var rest = text
        val verb = calendarVerb.matchEntire(rest)
        val hadVerb = verb != null
        if (verb != null) rest = verb.groupValues[1].trim()
        if (!hadVerb && !calendarEventPrefix.containsMatchIn(rest)) return null
        rest = ARTICLE_PREFIX_REGEX.replaceFirst(rest, "")
        rest = calendarEventPrefix.replaceFirst(rest, "")
        val m = calendarTime.matchEntire(rest) ?: return null
        val title = m.groupValues[1].trim().trim('"', '\'')
        if (title.isEmpty() || title.length > 80) return null
        val dayOffset = if (m.groupValues[2] == "tomorrow") 1 else 0
        val (hour, minute) = parseTimeOfDay(m.groupValues[3]) ?: return null
        val cal = Calendar.getInstance()
        cal.timeInMillis = nowMillis
        cal.set(Calendar.HOUR_OF_DAY, hour)
        cal.set(Calendar.MINUTE, minute)
        cal.set(Calendar.SECOND, 0)
        cal.set(Calendar.MILLISECOND, 0)
        cal.add(Calendar.DAY_OF_YEAR, dayOffset)
        if (dayOffset == 0 && cal.timeInMillis <= nowMillis) cal.add(Calendar.DAY_OF_YEAR, 1)
        val start = cal.timeInMillis
        return InstantCommand.CalendarEvent(title, start, start + 60 * 60 * 1000L)
    }

    private fun settingsPageFor(word: String): SettingsPage =
        SETTINGS_PAGE_EXACT[word] ?: when {
            word.startsWith("wi") -> SettingsPage.WIFI
            word.startsWith("bluetooth") -> SettingsPage.BLUETOOTH
            word.startsWith("display") -> SettingsPage.DISPLAY
            word.startsWith("sound") || word.startsWith("volume") || word.startsWith("audio") -> SettingsPage.SOUND
            word.startsWith("battery saver") || word.startsWith("power saving") -> SettingsPage.BATTERY_SAVER
            word.startsWith("battery") -> SettingsPage.BATTERY
            word.startsWith("app") -> SettingsPage.APPS
            word.startsWith("location") || word == "gps" -> SettingsPage.LOCATION
            word.startsWith("security") || word.startsWith("lock screen") -> SettingsPage.SECURITY
            word == "accessibility" -> SettingsPage.ACCESSIBILITY
            word.startsWith("about") || word.startsWith("device info") -> SettingsPage.ABOUT_PHONE
            word.startsWith("data usage") || word.startsWith("mobile data") -> SettingsPage.DATA_USAGE
            word.startsWith("night") || word.startsWith("blue light") -> SettingsPage.NIGHT_DISPLAY
            word == "nfc" -> SettingsPage.NFC
            else -> SettingsPage.GENERAL
        }
}
