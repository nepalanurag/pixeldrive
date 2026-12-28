package com.pixeldrive.agent.agent

import android.content.Context
import android.os.SystemClock
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.ModelPaths
import com.pixeldrive.agent.agent.skill.EmbeddingCodec
import com.pixeldrive.agent.agent.skill.HashedNgramEmbedder
import com.pixeldrive.agent.agent.skill.SkillDistiller
import com.pixeldrive.agent.agent.skill.SkillDistillSuggestion
import com.pixeldrive.agent.agent.skill.TextEmbedder
import com.pixeldrive.agent.agent.skill.VerifiedTrajectory
import com.pixeldrive.agent.nativecore.NativeCore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

/** One action returned by the Gemma 4 E2B NPU screen-control agent. */
sealed interface RouterPick {
    data class Tap(val index: Int, val label: String? = null) : RouterPick
    data class Type(val index: Int?, val text: String, val submit: Boolean = false) : RouterPick
    data class Scroll(val direction: String) : RouterPick
    data class OpenApp(val app: String) : RouterPick
    data object Back : RouterPick
    data object Home : RouterPick
    data object Look : RouterPick
    data class Ask(val text: String) : RouterPick
    data class Answer(val text: String) : RouterPick
    data class Done(val text: String? = null) : RouterPick
    /** Recognized action with missing required fields; runtime feeds this back in History. */
    data class Invalid(val reason: String) : RouterPick
}

/** Parsed agent step including optional compact working-memory note. */
data class ParsedRouterPick(
    val pick: RouterPick,
    val note: String? = null,
)

/** One visible non-sensitive text item collected from the accessibility tree. */
data class ScreenTextItem(
    val text: String,
    val isClickable: Boolean = false,
    val isEditable: Boolean = false,
    val isPassword: Boolean = false,
    val isSensitive: Boolean = false,
)

/**
 * Pure read-only screen-text extractor so Gemma 4 E2B can read percentages,
 * statuses, ratings, distances, and snippets without taking a VLM screenshot.
 */
object ScreenTextExtractor {
    const val DEFAULT_MAX_CHARS = 260
    const val DELTA_MAX_CHARS = 180
    private val whitespace = Regex("\\s+")

    fun extract(items: List<ScreenTextItem>, maxChars: Int = DEFAULT_MAX_CHARS): String {
        if (items.isEmpty() || maxChars <= 0) return ""
        val seen = HashSet<String>()
        val sb = StringBuilder(minOf(maxChars, 256))
        for (item in items) {
            if (item.isClickable || item.isEditable || item.isPassword || item.isSensitive) continue
            val clean = NpuAgentPrompt.sanitizeForModel(item.text.replace(whitespace, " ").trim(), 120)
            if (clean.isEmpty()) continue
            val informative = clean.length >= 2 || clean.any { it.isDigit() || it == '%' }
            if (!informative) continue
            val key = clean.lowercase()
            if (!seen.add(key)) continue
            val sep = if (sb.isEmpty()) "" else " | "
            if (sb.length + sep.length + clean.length > maxChars) {
                val remaining = maxChars - sb.length - sep.length
                if (remaining >= 12) {
                    sb.append(sep).append(NpuAgentPrompt.sanitizeForModel(clean, remaining))
                }
                break
            }
            sb.append(sep).append(clean)
        }
        return sb.toString()
    }
}

/**
 * Pure pre-execution verification and node-first click fallback decision
 * shared by PixelDriveWindows and JVM unit tests.
 */
object NodeClickPolicy {
    enum class Outcome { ACTION_CLICK, COORD_FALLBACK, ABORT_PRECHECK }

    fun labelMatches(liveLabel: String?, expectedLabel: String): Boolean {
        val exp = AccessibilityMatchPolicy.normalize(expectedLabel)
        if (exp.isEmpty()) return true
        val live = AccessibilityMatchPolicy.normalize(liveLabel.orEmpty())
        if (live.isEmpty()) return false
        if (live == exp || live.contains(exp) || exp.contains(live)) return true
        val expTokens = exp.split(' ').filter { it.length >= 3 }.toSet()
        val liveTokens = live.split(' ').filter { it.length >= 3 }.toSet()
        return expTokens.isNotEmpty() && expTokens.intersect(liveTokens).isNotEmpty()
    }

    fun decide(verified: Boolean, actionClickSucceeded: Boolean): Outcome = when {
        !verified -> Outcome.ABORT_PRECHECK
        actionClickSucceeded -> Outcome.ACTION_CLICK
        else -> Outcome.COORD_FALLBACK
    }

    fun withinBoundsTolerance(candidate: NormalizedRect, target: NormalizedRect): Boolean =
        kotlin.math.abs(candidate.centerX - target.centerX) <= 90 &&
            kotlin.math.abs(candidate.centerY - target.centerY) <= 110

    /**
     * Verifies a switch target when `interactiveNodes()` pairs a row container's label
     * with its right-aligned Switch descendant's bounds. Accepts either the row label
     * alongside the descendant rect or a row-sized ancestor label for a Switch node.
     */
    fun matchesSwitchRow(
        target: PickNode,
        candidateBounds: NormalizedRect,
        ownLabel: String?,
        ancestorLabels: List<String> = emptyList(),
    ): Boolean {
        if (!withinBoundsTolerance(candidateBounds, target.bounds)) return false
        if (labelMatches(ownLabel, target.label)) return true
        if (target.kind == "switch") {
            return ancestorLabels.any { labelMatches(it, target.label) }
        }
        return false
    }
}

/**
 * Dia-style editable focus priority:
 * 1) Focused EditText
 * 2) EditText nearest to the last tap point
 * 3) Remaining editable nodes in top-to-bottom reading order.
 */
object FocusInputRanker {
    data class EditableCandidate(
        val index: Int,
        val isFocused: Boolean,
        val centerX: Int,
        val centerY: Int,
        val top: Int,
        val left: Int,
    )

    fun pickBest(
        candidates: List<EditableCandidate>,
        lastTapX: Int? = null,
        lastTapY: Int? = null,
    ): EditableCandidate? {
        if (candidates.isEmpty()) return null
        candidates.firstOrNull { it.isFocused }?.let { return it }
        if (lastTapX != null && lastTapY != null) {
            return candidates.minByOrNull { c ->
                val dx = (c.centerX - lastTapX).toLong()
                val dy = (c.centerY - lastTapY).toLong()
                dx * dx + dy * dy
            }
        }
        return candidates.sortedWith(compareBy<EditableCandidate> { it.top }.thenBy { it.left }).firstOrNull()
    }
}

/** Parses deterministic in-app search macros ("search for X", "open Y and search for X"). */
object SearchInAppMacro {
    data class Spec(val query: String)

    private val searchInAppRegex = Regex(
        """(?i)^(?:please\s+)?(?:search(?:\s+for)?|look\s+up|find)\s+(.+?)(?:\s+(?:here|in\s+app|in\s+this\s+app))?$"""
    )

    fun parse(raw: String): Spec? {
        val t = raw.trim().trim('.', '!', '?')
        if (t.isEmpty() || t.contains("google maps", ignoreCase = true) || t.contains("on maps", ignoreCase = true)) return null
        if (t.contains(" and ", ignoreCase = true) || t.contains(" then ", ignoreCase = true)) return null
        val m = searchInAppRegex.matchEntire(t) ?: return null
        val q = m.groupValues[1].trim()
        if (q.isEmpty() || q.length > 80 || DeicticResolver.isDeicticPlace(q) || MenuControlGuard.wantsPlaceMenu(t)) return null
        return Spec(q)
    }
}

/**
 * OpenPhoneUse-style per-app dynamic tip injector (`addTips`). Appends concise,
 * app-specific guidance once per package per run instead of bloating the global prompt.
 */
object AppTipsProvider {
    // Stock Android app hints adapted from fullselfbrowsing/FSB `record/PackageGuides.kt` (MIT License).
    private const val MAPS_TIP =
        "Maps: Prefer place Menu tab/chip over Overflow menu; stop immediately once active nav (Exit navigation/ETA bar) appears."
    private const val CHAT_TIP =
        "Chat: If the contact is visible, tap their row; otherwise tap Search or New chat (never New contact/group); once focused, type directly. Verify chat header before composing."
    private const val TWITTER_TIP =
        "Twitter: Tap tweet text body to open a post, not the author avatar/handle. Dismiss popups with Back."
    private const val TIKTOK_TIP =
        "TikTok: Use scroll up/down for next/previous video; use Search icon for queries."
    private const val GMAIL_TIP =
        "Gmail: Tap Compose for new email or Search in mail to find threads; verify recipient before Send."
    private const val YOUTUBE_TIP =
        "YouTube: Tap Search icon to query videos; tap video title/card to play and emit done once playing."
    private const val SETTINGS_TIP =
        "Settings: Use Search settings at the top for buried toggles; tap row text to open a sub-page and the switch widget only to toggle."
    private const val CLOCK_TIP =
        "Clock: Switch bottom tabs (Alarm, Clock, Timer, Stopwatch) first; use the '+' FAB to add an alarm or timer."
    private const val CALCULATOR_TIP =
        "Calculator: Tap digit and operator buttons in sequence, then '=' to evaluate and read the result from Text."
    private const val CALENDAR_TIP =
        "Calendar: Use the '+' FAB to create an event or Search to find existing events; verify date/time before Save."
    private const val CONTACTS_TIP =
        "Contacts: Use Search contacts at the top to find a person before tapping Call or Message."
    private const val PHOTOS_TIP =
        "Photos: Tap a photo thumbnail to open it; use Search tab for people/places/dates; Delete requires Move to trash confirm."
    private const val FILES_TIP =
        "Files: Use Browse categories (Downloads, Images, Documents) or Search at the top to locate files."
    private const val PLAY_STORE_TIP =
        "Play Store: Tap Search tab or search bar, type the app name with submit=true, and confirm before Install/Uninstall."
    private const val KEEP_TIP =
        "Keep: Tap '+' or Take a note at the bottom to create a note; use Search your notes at the top to find existing notes."

    fun tipForPackage(packageName: String?): String? {
        val pkg = packageName.orEmpty().lowercase(java.util.Locale.ROOT)
        return when {
            pkg.contains("maps") -> MAPS_TIP
            pkg == "com.whatsapp" || pkg == "com.google.android.apps.messaging" || pkg == "org.thoughtcrime.securesms" -> CHAT_TIP
            pkg == "com.twitter.android" -> TWITTER_TIP
            pkg == "com.zhiliaoapp.musically" || pkg == "com.ss.android.ugc.trill" -> TIKTOK_TIP
            pkg == "com.google.android.gm" -> GMAIL_TIP
            pkg == "com.google.android.youtube" || pkg == "app.revanced.android.youtube" -> YOUTUBE_TIP
            pkg == "com.android.settings" -> SETTINGS_TIP
            pkg == "com.google.android.deskclock" || pkg.endsWith(".deskclock") -> CLOCK_TIP
            pkg == "com.google.android.calculator" || pkg.endsWith(".calculator2") -> CALCULATOR_TIP
            pkg == "com.google.android.calendar" -> CALENDAR_TIP
            pkg == "com.google.android.contacts" -> CONTACTS_TIP
            pkg == "com.google.android.apps.photos" -> PHOTOS_TIP
            pkg == "com.google.android.apps.nbu.files" || pkg == "com.android.documentsui" || pkg == "com.google.android.documentsui" -> FILES_TIP
            pkg == "com.android.vending" -> PLAY_STORE_TIP
            pkg == "com.google.android.keep" -> KEEP_TIP
            else -> null
        }
    }

    class Tracker {
        private val shown = mutableSetOf<String>()
        fun consume(packageName: String?): String? {
            val pkg = packageName?.trim()?.lowercase(java.util.Locale.ROOT)?.takeIf { it.isNotEmpty() } ?: return null
            val tip = tipForPackage(pkg) ?: return null
            return if (shown.add(pkg)) tip else null
        }
        fun reset() = shown.clear()
    }
}

/** Pure-JVM 2-identical-read stability predicate preventing taps during UI transitions. */
object ScreenStabilityPolicy {
    const val POLL_MS = 100L
    const val MAX_WAIT_MS = 500L

    fun isStable(previousSignature: String?, currentSignature: String): Boolean =
        previousSignature != null && previousSignature.isNotEmpty() && previousSignature == currentSignature
}

/**
 * Deterministic 64-bit FNV-1a stable-chrome fingerprint over static top/bottom chrome nodes.
 * Excludes scrollable containers and transient system windows (IME, accessibility overlays)
 * and strips volatile digits/badge words so identical screens match across feed scroll updates.
 */
object ChromeFingerprint {
    private const val FNV_OFFSET_BASIS = -3750763034362895579L // 0xcbf29ce484222325UL
    private const val FNV_PRIME = 1099511628211L               // 0x100000001b3UL
    private const val TOP_CHROME_MAX_Y = 180                   // 18% of 0..1000
    private const val BOTTOM_CHROME_MIN_Y = 850                // 85% of 0..1000
    private const val QUANTIZE_STEP = 16

    private val scrollableClasses = setOf(
        "recyclerview", "listview", "viewpager2", "nestedscrollview", "webview",
    )
    private val badgeTokenRegex = Regex("""(?i)\b\d+\+(?!\w)|\b\d+\b|\bunread\b|\bnew\b""")
    private val whitespaceRegex = Regex("""\s+""")

    data class ChromeNode(
        val role: String,
        val viewId: String?,
        val label: String,
        val bounds: NormalizedRect,
        val isScrollable: Boolean = false,
        val isSelected: Boolean = false,
        val className: String = "",
        val isTransientWindow: Boolean = false,
    )

    fun viewIdTail(viewId: String?): String {
        val raw = viewId?.trim().orEmpty()
        if (raw.isEmpty()) return ""
        val idIdx = raw.lastIndexOf(":id/")
        if (idIdx >= 0 && idIdx + 4 < raw.length) return raw.substring(idIdx + 4).lowercase(java.util.Locale.ROOT)
        val slashIdx = raw.lastIndexOf('/')
        return (if (slashIdx >= 0 && slashIdx + 1 < raw.length) raw.substring(slashIdx + 1) else raw)
            .lowercase(java.util.Locale.ROOT)
    }

    fun normalizeLabel(raw: String): String =
        raw.replace(badgeTokenRegex, " ")
            .replace(whitespaceRegex, " ")
            .trim()
            .lowercase(java.util.Locale.ROOT)

    fun isExcludedScrollable(className: String, role: String, isScrollable: Boolean): Boolean {
        if (isScrollable) return true
        val cls = className.lowercase(java.util.Locale.ROOT)
        val r = role.lowercase(java.util.Locale.ROOT)
        return scrollableClasses.any { cls.contains(it) || r.contains(it) }
    }

    private fun quantize(v: Int): Int = (v / QUANTIZE_STEP) * QUANTIZE_STEP

    fun hash(packageName: String?, nodes: List<ChromeNode>): String =
        java.lang.Long.toUnsignedString(hashLong(packageName, nodes), 16).padStart(16, '0')

    private val inNativeHash = ThreadLocal.withInitial { false }

    private fun isAsciiForNative(s: String?): Boolean {
        if (s == null) return true
        for (i in 0 until s.length) {
            val code = s[i].code
            if (code >= 0x80 || (code < 0x20 && code != 0x09 && code != 0x0A && code != 0x0D)) {
                return false
            }
        }
        return true
    }

    private fun canUseNativeHash(packageName: String?, nodes: List<ChromeNode>): Boolean {
        if (!NativeCore.isLoaded || nodes.isEmpty()) return false
        if (!isAsciiForNative(packageName)) return false
        for (n in nodes) {
            if (!isAsciiForNative(n.role) || !isAsciiForNative(n.viewId) ||
                !isAsciiForNative(n.label) || !isAsciiForNative(n.className)
            ) return false
        }
        return true
    }

    fun hashLong(packageName: String?, nodes: List<ChromeNode>): Long {
        if (inNativeHash.get() != true && canUseNativeHash(packageName, nodes)) {
            inNativeHash.set(true)
            try {
                return NativeCore.chromeFingerprintHash(packageName, nodes)
            } finally {
                inNativeHash.set(false)
            }
        }
        return hashLongKotlin(packageName, nodes)
    }

    private fun hashLongKotlin(packageName: String?, nodes: List<ChromeNode>): Long {
        val tuples = nodes
            .asSequence()
            .filterNot { it.isTransientWindow }
            .filterNot { isExcludedScrollable(it.className, it.role, it.isScrollable) }
            .filter { it.bounds.top <= TOP_CHROME_MAX_Y || it.bounds.bottom >= BOTTOM_CHROME_MIN_Y }
            .map { n ->
                val role = n.role.trim().lowercase(java.util.Locale.ROOT)
                val idTail = viewIdTail(n.viewId)
                val normLabel = normalizeLabel(n.label)
                val qx = quantize(n.bounds.centerX)
                val qy = quantize(n.bounds.centerY)
                "$role|$idTail|$normLabel|$qx|$qy|${if (n.isSelected) 1 else 0}"
            }
            .sorted()
            .joinToString(";")
        val input = "${packageName.orEmpty().trim().lowercase(java.util.Locale.ROOT)}|$tuples"
        return fnv1a64(input)
    }

    fun fnv1a64(text: String): Long {
        var h = FNV_OFFSET_BASIS
        for (b in text.toByteArray(Charsets.UTF_8)) {
            h = h xor (b.toLong() and 0xffL)
            h *= FNV_PRIME
        }
        return h
    }
}

/**
 * Pure-JVM pre-/post-replay guards for ActTree cached trajectories.
 */
object ActTreeCachePolicy {
    const val MAX_DRIFT_DP = 48f
    const val POST_REPLAY_TIMEOUT_MS = 400L
    const val MIN_NODE_DELTA_RATIO = 0.15

    data class TargetCandidate(
        val id: Int,
        val label: String,
        val viewId: String?,
        val className: String,
        val parentViewId: String?,
        val isClickable: Boolean,
        val isEditable: Boolean,
        val centerXPx: Int,
        val centerYPx: Int,
    )

    data class CachedTarget(
        val label: String,
        val viewIdTail: String = "",
        val className: String = "",
        val parentViewIdTail: String = "",
        val requireEditable: Boolean = false,
        val centerXPx: Int = -1,
        val centerYPx: Int = -1,
    )

    fun matchTarget(
        cached: CachedTarget,
        candidates: List<TargetCandidate>,
        density: Float,
    ): TargetCandidate? {
        val maxDriftPx = MAX_DRIFT_DP * density.coerceAtLeast(1f)
        val cachedNormLabel = ChromeFingerprint.normalizeLabel(cached.label)
        val cachedId = cached.viewIdTail.trim().lowercase(java.util.Locale.ROOT)
        val cachedParentId = cached.parentViewIdTail.trim().lowercase(java.util.Locale.ROOT)
        val cachedClass = cached.className.trim().lowercase(java.util.Locale.ROOT)

        val matched = candidates.filter { c ->
            val roleOk = if (cached.requireEditable) c.isEditable else (c.isClickable || c.isEditable)
            if (!roleOk) return@filter false
            val classOk = cachedClass.isEmpty() || c.className.lowercase(java.util.Locale.ROOT) == cachedClass
            if (!classOk) return@filter false
            val idTail = ChromeFingerprint.viewIdTail(c.viewId)
            val normLabel = ChromeFingerprint.normalizeLabel(c.label)
            val idOk = cachedId.isNotEmpty() && idTail == cachedId
            val labelOk = cachedNormLabel.isNotEmpty() && normLabel == cachedNormLabel
            if (!idOk && !labelOk) return@filter false
            if (cached.centerXPx >= 0 && cached.centerYPx >= 0) {
                val dx = (c.centerXPx - cached.centerXPx).toDouble()
                val dy = (c.centerYPx - cached.centerYPx).toDouble()
                if (kotlin.math.hypot(dx, dy) > maxDriftPx) return@filter false
            }
            true
        }
        return when {
            matched.isEmpty() -> null
            matched.size == 1 -> matched.first()
            cachedParentId.isNotEmpty() -> matched.singleOrNull {
                ChromeFingerprint.viewIdTail(it.parentViewId) == cachedParentId
            }
            else -> null
        }
    }

    fun postReplayVerified(
        beforeChromeHash: String,
        afterChromeHash: String,
        targetStateMutated: Boolean,
        beforeNodeKeys: Set<String>,
        afterNodeKeys: Set<String>,
    ): Boolean {
        if (beforeChromeHash.isNotEmpty() && afterChromeHash.isNotEmpty() && beforeChromeHash != afterChromeHash) return true
        if (targetStateMutated) return true
        val union = (beforeNodeKeys union afterNodeKeys).size
        if (union == 0) return false
        val symDiff = (beforeNodeKeys union afterNodeKeys).size - (beforeNodeKeys intersect afterNodeKeys).size
        return symDiff.toDouble() / union.toDouble() >= MIN_NODE_DELTA_RATIO
    }
}

/**
 * Lightweight <1 ms non-convergence detector tracking (chromeHash, actionType, targetSignature) pairs.
 * Trips [lsCloseActive] when >= [maxUnchangedRepeats] identical transitions produce zero state delta,
 * suppressing memory caches and app tips for the stuck screen and marking [taintedByRecovery] for the goal.
 */
class ActionStateLoopTracker(private val maxUnchangedRepeats: Int = 2) {
    enum class Verdict { OK, RECOVER_HINT, STOP }
    data class Result(val verdict: Verdict, val hint: String? = null, val lsCloseTripped: Boolean = false)

    private val unchangedCounts = mutableMapOf<String, Int>()
    private var lastChromeHash: String? = null

    var lsCloseActive: Boolean = false
        private set

    var taintedByRecovery: Boolean = false
        private set

    fun shouldSuppressMemoryAndTips(): Boolean = lsCloseActive

    fun onChromeTransition(newChromeHash: String) {
        if (newChromeHash.isNotEmpty() && lastChromeHash != null && newChromeHash != lastChromeHash) {
            unchangedCounts.clear()
            lsCloseActive = false
        }
        if (newChromeHash.isNotEmpty()) lastChromeHash = newChromeHash
    }

    fun record(screenHash: String, actionSignature: String, screenChanged: Boolean): Result {
        val parts = actionSignature.split(':', limit = 2)
        return record(
            chromeHash = screenHash,
            actionType = parts.firstOrNull().orEmpty(),
            targetSignature = parts.getOrElse(1) { actionSignature },
            stateDelta = screenChanged,
        )
    }

    fun record(
        chromeHash: String,
        actionType: String,
        targetSignature: String,
        stateDelta: Boolean,
    ): Result {
        if (stateDelta || (chromeHash.isNotEmpty() && lastChromeHash != null && chromeHash != lastChromeHash)) {
            unchangedCounts.clear()
            lsCloseActive = false
            if (chromeHash.isNotEmpty()) lastChromeHash = chromeHash
            return Result(Verdict.OK)
        }
        if (chromeHash.isNotEmpty()) lastChromeHash = chromeHash
        val key = "$chromeHash|${actionType.lowercase(java.util.Locale.ROOT).trim()}|${targetSignature.lowercase(java.util.Locale.ROOT).trim()}"
        val count = (unchangedCounts[key] ?: 0) + 1
        unchangedCounts[key] = count
        return when {
            count >= maxUnchangedRepeats -> {
                lsCloseActive = true
                taintedByRecovery = true
                Result(
                    Verdict.STOP,
                    "LS_CLOSE: repeated '$actionType:$targetSignature' caused no UI change ($count times)",
                    lsCloseTripped = true,
                )
            }
            else -> Result(
                Verdict.RECOVER_HINT,
                "'$actionType:$targetSignature' left screen unchanged; try scrolling, pressing back, or a different control",
                lsCloseTripped = false,
            )
        }
    }

    fun reset() {
        unchangedCounts.clear()
        lastChromeHash = null
        lsCloseActive = false
        taintedByRecovery = false
    }
}

/** Detects active Google Maps turn-by-turn navigation so loops stop right after Start. */
object MapsNavigationDetector {
    private val navCueLabels = setOf(
        "exit navigation", "stop navigation", "re-center", "recenter", "close navigation",
    )
    private val navTextRegex = Regex(
        """(?i)\b(?:exit\s+navigation|stop\s+navigation|re-?center|head\s+(?:north|south|east|west)|turn\s+(?:left|right)|continue\s+straight|arrive\s+at)\b|\b\d+\s*min\s*·\s*\d+(?:\.\d+)?\s*(?:mi|km|ft|m)\b"""
    )

    fun isActiveNavigationUi(
        packageName: String?,
        nodes: List<PickNode>,
        visibleText: String? = null,
    ): Boolean {
        val pkg = packageName.orEmpty().lowercase(java.util.Locale.ROOT)
        if (!pkg.contains("maps")) return false
        if (nodes.any { n -> n.label.trim().lowercase(java.util.Locale.ROOT) in navCueLabels }) return true
        return !visibleText.isNullOrBlank() && navTextRegex.containsMatchIn(visibleText)
    }

    fun isStartDirectionsGoal(goal: String): Boolean =
        Regex("""(?i)\b(?:start|begin|go)\b.*\b(?:directions?|nav(?:igation)?|route)\b|\bstart\s+navigation\b|\bstart\s+the\s+directions\b""").containsMatchIn(goal)
}

/** Parses compound "tap X and tell me Y" goals into tap + AskScreen/OCR stages. */
object CompoundVisualGoalParser {
    data class TapAndAsk(val tapTarget: String, val askGoal: String)

    private val pattern = Regex(
        """(?i)^(?:please\s+)?(?:tap|click|open|select|press)\s+(?:on\s+)?(?:the\s+)?(.+?)\s+(?:and\s+then|then|and)\s+((?:tell\s+me|read|check|describe|explain|summarize|what(?:'s|\s+is)|show\s+me)\s+.+)$"""
    )

    fun parse(raw: String): TapAndAsk? {
        val m = pattern.matchEntire(raw.trim().trim('.', '!', '?')) ?: return null
        val target = m.groupValues[1].trim()
        val ask = m.groupValues[2].trim()
        if (target.isEmpty() || ask.isEmpty()) return null
        return TapAndAsk(target, ask)
    }
}

/** Guards "Show me the menu" from tapping Android/Maps overflow menus ("More options"). */
object MenuControlGuard {
    private val placeMenuGoalRegex = Regex(
        """(?i)\b(?:show|open|view|check|see|find|read)\s+(?:me\s+)?(?:the\s+)?(?:food\s+|drink\s+|restaurant\s+)?menu\b"""
    )
    private val overflowLabels = setOf(
        "more options", "overflow menu", "overflow", "options", "open navigation drawer", "navigation drawer",
    )
    private val overflowViewIdRegex = Regex("""(?i)(?:overflow|more_options|menu_button|nav_drawer|toolbar_menu)""")

    fun wantsPlaceMenu(goal: String): Boolean = placeMenuGoalRegex.containsMatchIn(goal)

    fun isOverflowMenuControl(label: String, viewId: String? = null): Boolean {
        val l = label.replace(Regex("\\s+"), " ").trim().lowercase(java.util.Locale.ROOT)
        if (l in overflowLabels) return true
        val id = viewId.orEmpty()
        return id.isNotEmpty() && overflowViewIdRegex.containsMatchIn(id)
    }
}

/** Detects active live voice/video call UIs so confirmed calls auto-finish cleanly. */
object CallStateDetector {
    private val inCallPackages = setOf(
        "com.google.android.dialer",
        "com.android.incallui",
        "com.android.server.telecom",
    )
    private val activeCallControls = setOf(
        "end call", "hang up", "leave call", "decline", "end",
    )
    private val activeCallTextRegex = Regex(
        """(?i)\b(?:calling\b|ringing\b|dialing\b|connecting\s*\.{2,}|end\s+call|leave\s+call|in\s+call)\b"""
    )

    fun isActiveCallUi(
        packageName: String?,
        nodes: List<PickNode>,
        visibleText: String? = null,
    ): Boolean {
        val labels = nodes.map { it.label.lowercase().trim() }
        val hasEndControl = labels.any { l -> activeCallControls.any { c -> l == c || l.startsWith("$c ") } }
        val hasMute = labels.any { it == "mute" || it.startsWith("mute ") || it == "unmute" }
        val hasSpeaker = labels.any { it == "speaker" || it.startsWith("speaker ") || it.contains("speakerphone") }
        val hasVideoOrAudio = labels.any { it.contains("video") || it.contains("camera") || it.contains("audio") || it.contains("call") }
        if (packageName in inCallPackages && (hasEndControl || (hasMute && hasSpeaker))) return true
        if (hasEndControl && (hasMute || hasSpeaker)) return true
        if (hasMute && hasSpeaker && hasVideoOrAudio) return true
        if (!visibleText.isNullOrBlank() && activeCallTextRegex.containsMatchIn(visibleText)) {
            if (packageName in inCallPackages || packageName == "com.whatsapp" || hasMute || hasEndControl) return true
        }
        return false
    }
}

/** Stops in-app actions that unexpectedly escape into Play Store or a browser. */
object AppEscapePolicy {
    private val escapePackages = setOf(
        "com.android.vending",
        "com.android.chrome",
        "com.brave.browser",
        "org.mozilla.firefox",
        "com.microsoft.emmx",
        "com.sec.android.app.sbrowser",
        "com.opera.browser",
    )
    private val allowedIntentRegex = Regex(
        """(?i)\b(?:play\s+store|app\s+store|store|install|download|browser|chrome|brave|firefox|edge|link|website|web|url|article|open\s+browser)\b"""
    )

    fun isUnexpectedEscape(goal: String, startPackage: String?, currentPackage: String?): Boolean {
        if (startPackage.isNullOrBlank() || currentPackage.isNullOrBlank()) return false
        if (startPackage == currentPackage) return false
        if (startPackage in escapePackages) return false
        if (currentPackage !in escapePackages) return false
        return !allowedIntentRegex.containsMatchIn(goal)
    }
}

/** Compact vertical spatial-zone tags for Elements so Gemma 4 E2B reads layout on unseen apps. */
object ElementZonePolicy {
    fun zoneTagsFromBounds(bounds: NormalizedRect): List<String> {
        val vert = when {
            bounds.centerY < 300 -> "top"
            bounds.centerY > 700 -> "bot"
            else -> "mid"
        }
        return if (bounds.top < 160 || bounds.bottom > 920) listOf(vert, "edge") else listOf(vert)
    }

    fun zoneTags(bounds: NormalizedRect): List<String> = zoneTagsFromBounds(bounds)

    fun zoneTags(node: PickNode): List<String> {
        val pre = node.zone?.trim()
        if (!pre.isNullOrEmpty()) return pre.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        return zoneTagsFromBounds(node.bounds)
    }
}

/** Guards against empty dictation goals and dumping screen-scraped VisibleText into inputs. */
object DictationPolicy {
    const val EMPTY_DICTATION_PROMPT = "What would you like me to type?"
    private val emptyDictationRegex = Regex(
        """(?i)^(?:type|enter|write|input)(?:\s+(?:in|into|on))?(?:\s+(?:the|that|this|a|an))?(?:\s+[a-z0-9_-]+){0,4}\s+(?:saying|that\s+says|with\s+text|reading)\s*$"""
    )

    fun isEmptyDictation(goal: String): Boolean {
        val cleaned = CommandParser.stripPolitePrefix(CommandParser.normalize(goal))
        return emptyDictationRegex.matches(cleaned)
    }

    fun isScreenScrapedText(typedText: String, goal: String, visibleText: String?): Boolean {
        val typed = typedText.trim()
        if (typed.isEmpty()) return false
        val goalLower = goal.lowercase()
        val typedLower = typed.lowercase()
        if (goalLower.contains(typedLower)) return false
        if (typed.contains(" | ") && !goal.contains(" | ")) {
            val vtLower = visibleText.orEmpty().lowercase()
            val segments = typed.split(" | ").map { it.trim().lowercase() }.filter { it.length >= 3 }
            if (vtLower.isNotEmpty() && segments.any { vtLower.contains(it) }) return true
            if (segments.size >= 2) return true
        }
        if (!visibleText.isNullOrBlank() && typed.length >= 18) {
            val vtLower = visibleText.lowercase()
            if (vtLower.contains(typedLower)) return true
        }
        return false
    }
}

/** Detects when a like/unlike feed action accidentally opened a reply composer or media lightbox. */
object FeedActionEscapePolicy {
    private val replyComposerCue = Regex(
        """(?i)\b(?:post\s+your\s+reply|replying\s+to|write\s+a\s+comment|add\s+a\s+comment|compose|new\s+post)\b"""
    )
    private val mediaLightboxCue = Regex(
        """(?i)(?:media_viewer|photo_viewer|image_viewer|lightbox|fullscreen_media)"""
    )

    fun isUnexpectedOverlayAfterReaction(
        verb: String,
        preHasEdit: Boolean,
        postNodes: List<PickNode>,
        postVisibleText: String?,
        keyboardVisible: Boolean,
    ): Boolean {
        val v = verb.lowercase()
        if (v != "like" && v != "unlike") return false
        if (!preHasEdit && (keyboardVisible || postNodes.any { it.kind == "edit" && replyComposerCue.containsMatchIn(it.label) })) {
            return true
        }
        if (!postVisibleText.isNullOrBlank() && !preHasEdit && replyComposerCue.containsMatchIn(postVisibleText)) {
            return true
        }
        return postNodes.any { n -> mediaLightboxCue.containsMatchIn(n.viewId.orEmpty()) }
    }
}

/**
 * Picks a safe clickable/custom AccessibilityAction when native ACTION_CLICK returns
 * false or the node is not directly clickable, before falling back to raw coordinates.
 */
object CustomAccessibilityActionPolicy {
    data class ActionCandidate(val id: Int, val label: String?)

    private val unsafeLabels = Regex(
        """(?i)\b(?:delete|remove|trash|erase|dismiss|close|report|block|mute|uninstall|buy|pay|transfer|send|post|reply|call|share|copy)\b"""
    )
    private val safeOpenVerbPrefix = Regex(
        """(?i)^(?:open|view|show|read|expand|select|activate|play)\b"""
    )
    private val safeClickLabels = Regex(
        """(?i)\b(?:open|click|tap|select|activate|play|expand|view|show|toggle|switch|check|launch)\b"""
    )

    fun pickActionId(
        actions: List<ActionCandidate>,
        targetLabel: String,
        actionClickId: Int = 16,
        actionSelectId: Int = 4,
    ): Int? {
        if (actions.isEmpty()) return null
        val targetNorm = AccessibilityMatchPolicy.normalize(targetLabel)
        val targetTokens = targetNorm.split(' ').filter { it.length >= 3 }.toSet()
        // 1. Safe custom action whose label overlaps the target or is a click/open verb.
        for (a in actions) {
            if (a.id == actionClickId) continue
            val label = a.label?.trim().orEmpty()
            if (label.isEmpty()) continue
            val isExplicitOpen = safeOpenVerbPrefix.containsMatchIn(label) &&
                !Regex("""(?i)\b(?:delete|remove|trash|erase|report|block|mute|uninstall|buy|pay|transfer|send)\b""").containsMatchIn(label)
            if (!isExplicitOpen && unsafeLabels.containsMatchIn(label)) continue
            if (safeClickLabels.containsMatchIn(label)) return a.id
            val tokens = AccessibilityMatchPolicy.normalize(label).split(' ').filter { it.length >= 3 }.toSet()
            if (targetTokens.isNotEmpty() && tokens.intersect(targetTokens).isNotEmpty()) return a.id
        }
        // 2. Fallback to standard ACTION_SELECT if explicitly exposed.
        if (actions.any { it.id == actionSelectId }) return actionSelectId
        return null
    }
}

/** One visible accessibility element offered to the NPU screen agent. */
data class PickNode(
    val index: Int,
    val label: String,
    val kind: String,
    val checked: Boolean? = null,
    val selected: Boolean? = null,
    val context: String? = null,
    val bounds: NormalizedRect = NormalizedRect(500, 500, 500, 500),
    val viewId: String? = null,
    val zone: String? = null,
)

/** Live phone context sent to Gemma 4 E2B so it avoids focused fields, wrong sub-pages, and keyboard-covered controls. */
data class PhoneState(
    val foregroundPackage: String? = null,
    val keyboardVisible: Boolean = false,
    val focusedElement: String? = null,
    val screenTitle: String? = null,
    val visibleText: String? = null,
    val workingNote: String? = null,
    val incident: String? = null,
    val activeContext: String? = null,
    val appTip: String? = null,
)

/**
 * Pure zero-false-positive matching policy for the deterministic accessibility fast path.
 * Never lets a short or generic label (like "Mode" or "Wireless") match a longer
 * multi-word query (like "dark mode") inside the no-AI tap/switch shortcut.
 */
object AccessibilityMatchPolicy {
    private val dashes = Regex("[\\u2010-\\u2015\\u2212]")
    private val okayWord = Regex("\\bokay\\b", RegexOption.IGNORE_CASE)
    private val spaces = Regex("\\s+")

    fun normalize(raw: String): String = raw.lowercase()
        .replace(dashes, "-")
        .replace(okayWord, "ok")
        .replace(spaces, " ")
        .trim()

    fun compact(raw: String): String = normalize(raw).replace("-", "").replace(" ", "")

    fun labelScore(label: String, query: String): Int? =
        if (NativeCore.isLoaded) NativeCore.textMatchScore(label, query) else labelScoreKotlin(label, query)

    internal fun labelScoreKotlin(label: String, query: String): Int? =
        TextTargetMatcher.score(label, query)
}

/** Pure <1% visible-area filter for noisy accessibility nodes. */
object NodeVisibilityPolicy {
    const val MIN_SCREEN_AREA_FRACTION = 0.01

    fun isTiny(visibleWidth: Int, visibleHeight: Int, screenWidth: Int, screenHeight: Int): Boolean {
        if (screenWidth <= 0 || screenHeight <= 0) return false
        val visibleArea = visibleWidth.coerceAtLeast(0).toLong() * visibleHeight.coerceAtLeast(0).toLong()
        val screenArea = screenWidth.toLong() * screenHeight.toLong()
        return visibleArea * 100 < screenArea
    }

    fun shouldKeepNode(
        kind: String,
        namedControl: Boolean,
        visibleWidth: Int,
        visibleHeight: Int,
        screenWidth: Int,
        screenHeight: Int,
    ): Boolean {
        if (!isTiny(visibleWidth, visibleHeight, screenWidth, screenHeight)) return true
        return kind == "edit" || kind == "switch" || namedControl
    }
}

/** One completed turn kept in the short cross-turn session memory. */
data class RecentTurn(
    val goal: String,
    val foregroundApp: String?,
    val outcome: String,
)

/**
 * Pure decisions for the model-driven NPU loop. The loop never rejects `look`
 * just because accessibility nodes exist, never blocks `ask`/`answer`/`done`
 * at any step, and only stops early for the repeated unchanged-tap look rule.
 */
enum class AutoLookDecision { NONE, LOOK, STOP }

object AgentLoopPolicy {
    const val MAX_LOOKS_PER_GOAL = 3
    const val MAX_GUARD_REJECTIONS_PER_SCREEN = 2
    const val MAX_CONSECUTIVE_NO_PROGRESS = 3
    const val MAX_FAILED_OPEN_APP = 2
    const val MAX_CONSECUTIVE_SCROLLS = 3
    const val SWITCH_SETTLE_INITIAL_MS = 240L
    const val SWITCH_SETTLE_POLL_MS = 120L
    const val SWITCH_SETTLE_MAX_MS = 950L
    const val SWITCH_SETTLE_STABLE_POLLS = 2

    private val singleActionUiRegex = Regex(
        "(?i)^(?:tap|click|press|select|open|dismiss|accept|allow|continue|got\\s+it|ok|okay|go\\s+back|come\\s+back|back\\s+up|previous\\s+screen)(?:\\s+.+)?$"
    )
    private val singleScrollGoalRegex = Regex(
        "(?i)^(?:scroll|swipe)(?:\\s+(?:up|down|left|right))?(?:\\s+(?:a\\s+bit|slightly|the\\s+(?:screen|page)|this\\s+(?:screen|page)))?$"
    )
    private val voiceSearchCueRegex = Regex(
        "(?i)\\b(?:voice\\s+search|audio\\s+search|microphone|mic|record\\s+audio|speak\\s+to\\s+search)\\b"
    )

    /** True for simple one-step scroll commands with no repeat cue ("keep", "until", "more"). */
    private val feedContentGoalRegex = Regex(
        """(?i)\b(?:post|tweet|feed|timeline|thread|story|reel|video|comment|reply|like|repost|bookmark|first\s+one)\b"""
    )
    private val accountAuthControlRegex = Regex(
        """(?i)\b(?:add\s+an?\s+account|create\s+(?:a\s+)?new\s+account|log\s*in|sign\s*in|switch\s+account|sign\s*up|register)\b"""
    )
    private val actionableSearchChatVerbRegex = Regex(
        """(?i)\b(?:send|message|text|dm|search|find|chat|write|tell|look\s+up)\b"""
    )
    private val genericClarificationRegex = Regex(
        """(?i)^(?:what\s+do\s+you\s+mean|which\s+one(?:\s+do\s+you\s+mean)?|can\s+you\s+clarify|please\s+clarify)\??$"""
    )

    private val singleMessageDeleteRegex = Regex(
        """(?i)\b(?:delete|remove|erase)\s+(?:the\s+|that\s+|this\s+|my\s+)?(?:last\s+|latest\s+)?message\b"""
    )
    private val bulkChatWipeRegex = Regex(
        """(?i)\b(?:clear\s+chat|clear\s+all\s+messages|clear\s+all|export\s+chat|clear\s+history)\b"""
    )
    private val pureTypeGoalRegex = Regex(
        """(?i)^(?:please\s+)?(?:type|write|enter)\s+.+$"""
    )
    private val sendFollowUpRegex = Regex(
        """(?i)\b(?:and\s+then|then|and)\s+(?:send|submit|post|tweet|search|press\s+enter)\b"""
    )
    private val deleteConfirmControlRegex = Regex(
        """(?i)^(?:move\s+to\s+(?:trash|bin)|delete(?:\s+photo|\s+forever)?|current\s+photo\s+only|both\s+photos)$"""
    )
    private val noSearchResultsRegex = Regex(
        """(?i)\b(?:no\s+results?\s+found|no\s+matches?\s+found|couldn't\s+find\s+any|no\s+chats,?\s+contacts\s+or\s+messages)\b"""
    )

    fun isSingleMessageDeleteGoal(goal: String): Boolean = singleMessageDeleteRegex.containsMatchIn(goal)

    fun isBulkChatWipeControl(label: String): Boolean = bulkChatWipeRegex.containsMatchIn(label)

    fun isPureTypeGoal(goal: String): Boolean {
        val g = goal.trim().trim('.', '!', '?')
        return pureTypeGoalRegex.matches(g) && !sendFollowUpRegex.containsMatchIn(g)
    }

    fun isDeleteConfirmControl(label: String): Boolean = deleteConfirmControlRegex.matches(label.trim())

    fun isPostDeleteConfirmationText(visibleText: String?): Boolean {
        val t = visibleText?.lowercase().orEmpty()
        return t.contains("moved to trash") || t.contains("moved to bin") || t.contains("photo deleted")
    }

    fun isNoSearchResultsText(visibleText: String?): Boolean =
        !visibleText.isNullOrBlank() && noSearchResultsRegex.containsMatchIn(visibleText)

    private val createContactOrGroupControlRegex = Regex(
        """(?i)^(?:new\s+(?:contact|group|community|event|broadcast)|add\s+(?:a\s+)?contact|create\s+(?:a\s+)?(?:contact|group|community))$"""
    )
    private val sendOrMessageGoalRegex = Regex(
        """(?i)\b(?:send|message|text|dm|whatsapp|reply|chat)\b"""
    )
    private val explicitCreateContactOrGroupGoalRegex = Regex(
        """(?i)\b(?:new|add|create|save)\s+(?:a\s+)?(?:contact|group|community|event)\b"""
    )

    fun isFeedOrContentGoal(goal: String): Boolean = feedContentGoalRegex.containsMatchIn(goal)

    fun isAccountOrAuthControl(label: String): Boolean = accountAuthControlRegex.containsMatchIn(label)

    fun isCreateContactOrGroupControl(label: String): Boolean =
        createContactOrGroupControlRegex.matches(label.replace(Regex("\\s+"), " ").trim())

    fun isSendOrMessageGoal(goal: String): Boolean =
        sendOrMessageGoalRegex.containsMatchIn(goal) && !explicitCreateContactOrGroupGoalRegex.containsMatchIn(goal)

    /** True when the model punted a clear actionable request while a Search / New chat button is visible. */
    fun shouldRejectActionableAsk(goal: String, askText: String, nodes: List<PickNode>): Boolean {
        val g = goal.trim()
        if (g.split(Regex("\\s+")).size < 3 || !actionableSearchChatVerbRegex.containsMatchIn(g)) return false
        if (!genericClarificationRegex.matches(askText.trim())) return false
        return nodes.any { n ->
            val l = n.label.lowercase()
            n.kind == "edit" || l.contains("search") || l.contains("new chat") || l.contains("new message") || l.contains("compose")
        }
    }

    /** Humanizes noisy accessibility/view-id guide labels (e.g. "search action bar" -> "Search"). */
    fun humanizeGuideLabel(rawLabel: String?): String {
        val raw = rawLabel?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
        if (raw.isEmpty()) return ""
        val cleaned = raw
            .replace(Regex("(?i)\\b(?:action\\s*bar|toolbar|widget|container|layout|view|button|icon)\\b"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        val chosen = cleaned.ifEmpty { raw }
        return chosen.replaceFirstChar { if (it.isLowerCase()) it.titlecase(java.util.Locale.ROOT) else it.toString() }.take(28)
    }

    fun isSingleScrollGoal(goal: String): Boolean {
        val g = CommandParser.stripPolitePrefix(goal.trim().trim('.', '!', '?'))
        if (g.isEmpty() || compoundConnector.containsMatchIn(g)) return false
        return singleScrollGoalRegex.matches(g)
    }

    /** True for single-step tap/open/modal-dismiss/scroll/back requests with no compound follow-up clause. */
    fun isSingleActionUiGoal(goal: String): Boolean {
        val g = CommandParser.stripPolitePrefix(goal.trim().trim('.', '!', '?'))
        if (g.isEmpty() || compoundConnector.containsMatchIn(g)) return false
        if (isSingleToggleGoal(g) || isSearchOnlyGoal(g)) return false
        if (Regex("(?i)^(?:open|launch|start)\\s+(?:settings|chrome|maps|youtube|whatsapp|twitter|x|photos|camera)\\b").matches(g)) {
            return false
        }
        return singleActionUiRegex.matches(g) ||
            singleScrollGoalRegex.matches(g) ||
            Regex("(?i)^(?:come\\s+back|go\\s+back|back\\s+up|previous\\s+screen)$").matches(g)
    }

    /** True when the goal explicitly names the tapped node (for example "tap grok" -> "Grok", "tap okay" -> "OK"). */
    fun matchesExplicitTarget(goal: String, nodeLabel: String): Boolean {
        val g = AccessibilityMatchPolicy.normalize(goal).replace(Regex("[^a-z0-9]+"), " ").trim()
        val l = AccessibilityMatchPolicy.normalize(nodeLabel).replace(Regex("[^a-z0-9]+"), " ").trim()
        if (g.isEmpty() || l.isEmpty()) return false
        return Regex("""(?:^|\s)${Regex.escape(l)}(?:$|\s)""").containsMatchIn(g)
    }

    private val fabDistractorLabels = setOf(
        "post", "new post", "compose", "create post", "create tweet", "create",
        "camera", "shutter", "take photo", "search", "add", "new message", "new chat", "record",
    )
    private val explicitTapGoalRegex = Regex(
        """(?i)^(?:please\s+)?(?:tap|click|press|open)\s+(?:on\s+)?(?:the\s+)?(.+)$"""
    )
    private val genericTapTargetRegex = Regex(
        """(?i)^(?:(?:this|that|it|one|first|1st|second|2nd|third|3rd|next|previous|last)\b.*|(?:photo|picture|pic|image|video|tweet|post|thread|settings|home|back|camera|app))$"""
    )

    fun isFabOrToolbarDistractor(label: String): Boolean =
        label.lowercase().replace(Regex("[^a-z0-9]+"), " ").trim() in fabDistractorLabels

    /** Extracts a concrete named target from standalone "tap/open <target>" goals. */
    fun extractExplicitTapTarget(goal: String): String? {
        val g = goal.trim().trim('.', '!', '?')
        if (g.isEmpty() || compoundConnector.containsMatchIn(g)) return null
        if (isSingleToggleGoal(g) || isSearchOnlyGoal(g) || isSingleItemOpenGoal(g)) return null
        val raw = explicitTapGoalRegex.matchEntire(g)?.groupValues?.get(1)?.trim() ?: return null
        if (raw.isEmpty() || raw.length > 48 || genericTapTargetRegex.matches(raw)) return null
        return raw
    }

    /** True when the model tries to tap an unrelated FAB/toolbar icon after missing a named target. */
    fun isTargetMissDistractor(goal: String, tappedLabel: String, nodes: List<PickNode>): Boolean {
        val target = extractExplicitTapTarget(goal) ?: return false
        if (!isFabOrToolbarDistractor(tappedLabel)) return false
        if (matchesExplicitTarget(target, tappedLabel) || matchesExplicitTarget(tappedLabel, target)) return false
        val targetNorm = AccessibilityMatchPolicy.normalize(target)
        val presentOnScreen = nodes.any { n ->
            AccessibilityMatchPolicy.labelScore(n.label, targetNorm) != null ||
                (!n.context.isNullOrBlank() && AccessibilityMatchPolicy.labelScore(n.context, targetNorm) != null)
        }
        return !presentOnScreen
    }

    fun shouldStopForScrollCap(consecutiveScrolls: Int): Boolean =
        consecutiveScrolls >= MAX_CONSECUTIVE_SCROLLS

    /** Detects repeated identical states or an A-B-A-B oscillation loop. */
    fun detectScreenCycle(historyHashes: List<String>, currentHash: String): Boolean {
        val count = historyHashes.count { it == currentHash }
        if (count >= 3) return true
        val n = historyHashes.size
        if (n >= 3 && historyHashes[n - 1] != currentHash &&
            historyHashes[n - 2] == currentHash && historyHashes[n - 3] == historyHashes[n - 1]
        ) {
            return true
        }
        return false
    }

    fun allowDoneWithoutChange(
        anySideEffect: Boolean,
        alreadySatisfiedSwitch: Boolean,
        informational: Boolean,
    ): Boolean = informational || anySideEffect || alreadySatisfiedSwitch

    /** Blocks tapping voice/mic search buttons when the user did not ask for voice input. */
    fun isVoiceSearchControl(label: String, viewId: String?): Boolean {
        val combined = "$label ${viewId.orEmpty()}".lowercase()
        return voiceSearchCueRegex.containsMatchIn(combined)
    }

    private val compoundConnector = Regex("(?i)\\b(?:and|then|after\\s+that)\\b")
    private val singleItemOpenRegex = Regex(
        "(?i)^(?:please\\s+)?(?:open|tap|click|select|choose|pick|play|watch)\\s+(?:on\\s+)?(?:the\\s+|that\\s+|this\\s+)?(?:first|1st|second|2nd|third|3rd|top|latest|last)\\s+(?:one|item|result|option|photo|picture|pic|image|video|clip|reel|short|post|tweet|thread|message|chat|email|place|match)$"
    )
    private val repeatedActionCue = Regex(
        "(?i)\\b(?:twice|two\\s+times|three\\s+times|again|multiple|keep|repeat|next|previous|prev|scroll|swipe|volume\\s+(?:up|down)|louder|quieter|zoom\\s+(?:in|out)|brighter|dimmer)\\b"
    )

    private val singleSearchGoalRegex = Regex(
        "(?i)^(?:please\\s+)?(?:(?:open|launch|start)\\s+(?:the\\s+)?[a-z0-9 ._-]{2,36}\\s+(?:and\\s+|,\\s*))?(?:search|look\\s+up)\\s+(?:for\\s+)?.+$"
    )
    private val searchFollowUpRegex = Regex(
        "(?i)(?:,\\s*|\\s+)(?:then|and\\s+then|after\\s+that|and\\s+(?:play|open|tap|click|select|tell|send|type|press|check|scroll|pick|call|message|book|order|buy|navigate|start\\s+directions))\\b"
    )

    /** True for pure search goals with no post-search follow-up action. */
    fun isSearchOnlyGoal(goal: String): Boolean {
        val g = goal.trim().trim('.', '!', '?')
        if (g.isEmpty()) return false
        if (searchFollowUpRegex.containsMatchIn(g)) return false
        return singleSearchGoalRegex.matches(g)
    }

    /** True for single-item open/select goals that are complete once the content viewer opens. */
    fun isSingleItemOpenGoal(goal: String): Boolean {
        val g = goal.trim().trim('.', '!', '?')
        if (g.isEmpty() || compoundConnector.containsMatchIn(g)) return false
        return singleItemOpenRegex.matches(g)
    }

    /** True when consecutive failed/no-progress steps on the same screen should stop the loop. */
    fun shouldStopForNoProgress(consecutiveNoProgress: Int, failedOpenAppCount: Int): Boolean =
        consecutiveNoProgress >= MAX_CONSECUTIVE_NO_PROGRESS || failedOpenAppCount >= MAX_FAILED_OPEN_APP
    private val singleToggleOn = Regex("(?i)^(?:please\\s+)?(?:turn\\s+on|switch\\s+on|enable)\\s+(.+)$")
    private val singleToggleOff = Regex("(?i)^(?:please\\s+)?(?:turn\\s+off|switch\\s+off|disable)\\s+(.+)$")
    private val singleToggleFlip = Regex("(?i)^(?:please\\s+)?(?:toggle|flip)\\s+(.+)$")
    private val singleSwitchExplicit = Regex("(?i)^(?:please\\s+)?switch\\s+(.+?)\\s+(on|off)$")

    fun allowsRepeatedTap(goal: String): Boolean = repeatedActionCue.containsMatchIn(goal)

    /**
     * True when the model tries to tap an editable field that is already focused
     * (matching [focusedElement], or already tapped once while the keyboard is visible).
     */
    fun isAlreadyFocusedEditTap(
        node: PickNode,
        focusedElement: String?,
        keyboardVisible: Boolean,
        alreadyTappedElement: Boolean,
    ): Boolean {
        if (node.kind != "edit") return false
        val focused = focusedElement?.trim().orEmpty()
        if (focused.isNotEmpty() && NodeClickPolicy.labelMatches(focused, node.label)) return true
        if (!keyboardVisible) return false
        if (alreadyTappedElement) return true
        return node.label.contains("search", ignoreCase = true) && (
            focused.isEmpty() ||
                focused.equals("EditText", ignoreCase = true) ||
                focused.contains("search", ignoreCase = true)
            )
    }

    /** Concise <=100-char recovery hint instructing the model to type instead of re-tapping a focused edit field. */
    fun alreadyFocusedEditHint(node: PickNode): String {
        val label = node.label.replace(Regex("\\s+"), " ").trim().take(24)
        return "Field [${node.index}] '$label' is focused; emit type action directly instead of tap"
    }

    /**
     * Stable element lock key across an entire goal: (packageName, normalizedLabel, boundsCenter).
     * Intentionally omits screenTitle so leaving and re-entering the same app cannot bypass it.
     */
    fun tapElementKey(packageName: String?, label: String, centerX: Int, centerY: Int): String =
        "${packageName.orEmpty().lowercase().trim()}|${label.lowercase().trim()}|$centerX,$centerY"

    /**
     * Formats tap outcome for model History without misleadingly implying failure on the
     * first tap of an in-place control (shutter, play/pause, like, save).
     */
    fun formatTapEffect(changed: Boolean, switchChange: String?, repeatedTap: Boolean): String = buildString {
        if (switchChange != null) {
            append(if (changed) "screen changed" else "tapped")
            append(", switch ").append(switchChange)
            append(", state now ").append(switchChange.substringAfter("->"))
        } else if (changed) {
            append("screen changed")
        } else if (repeatedTap) {
            append("screen unchanged")
        } else {
            append("tapped")
        }
    }

    /**
     * Records concrete before/after screen titles (for example "Legal Disclaimer -> Draw Games")
     * or newly opened input/chat states so Gemma 4 E2B can verify completion on unseen apps in 1 step.
     */
    fun formatTransitionEffect(
        changed: Boolean,
        switchChange: String?,
        repeatedTap: Boolean,
        beforeTitle: String? = null,
        afterTitle: String? = null,
        beforeHasEdit: Boolean = false,
        afterHasEdit: Boolean = false,
    ): String {
        val base = formatTapEffect(changed, switchChange, repeatedTap)
        if (!changed || switchChange != null) return base
        val bt = beforeTitle?.replace(Regex("\\s+"), " ")?.trim()?.take(36)?.takeIf { it.isNotEmpty() }
        val at = afterTitle?.replace(Regex("\\s+"), " ")?.trim()?.take(36)?.takeIf { it.isNotEmpty() }
        return when {
            bt != null && at != null && !bt.equals(at, ignoreCase = true) -> "$bt -> $at"
            at != null && !at.equals(bt, ignoreCase = true) -> "screen changed; now on $at"
            !beforeHasEdit && afterHasEdit -> "screen changed; now in chat"
            else -> base
        }
    }

    /** True when the repeat-tap guard should finish ok=true instead of failing. */
    fun repeatTapShouldSucceed(
        goal: String,
        lastTappedLabel: String?,
        anyTapSucceeded: Boolean,
        switchFlipped: Boolean,
    ): Boolean = switchFlipped || (
        anyTapSucceeded && !lastTappedLabel.isNullOrBlank() && matchesExplicitTarget(goal, lastTappedLabel)
    )

    fun desiredSwitchState(goal: String): Boolean? {
        val g = goal.trim()
        if (g.isEmpty() || compoundConnector.containsMatchIn(g) || allowsRepeatedTap(g)) return null
        singleSwitchExplicit.matchEntire(g)?.let { return it.groupValues[2].equals("on", ignoreCase = true) }
        if (singleToggleOn.matches(g)) return true
        if (singleToggleOff.matches(g)) return false
        return null
    }

    fun isSingleToggleGoal(goal: String): Boolean {
        val g = goal.trim()
        if (g.isEmpty() || compoundConnector.containsMatchIn(g) || allowsRepeatedTap(g)) return false
        return singleToggleOn.matches(g) || singleToggleOff.matches(g) ||
            singleToggleFlip.matches(g) || singleSwitchExplicit.matches(g)
    }

    private val explicitToggleVerbRegex = Regex(
        """(?i)\b(?:turn\s+on|turn\s+off|switch\s+on|switch\s+off|toggle|flip|enable|disable|uncheck|check\s+the)\b"""
    )
    private val explicitOpenNavVerbRegex = Regex(
        """(?i)\b(?:open|go\s+to|show|view|enter|navigate\s+to|bring\s+up|head\s+to)\b"""
    )

    private fun finalClause(goal: String): String =
        goal.trim().trim('.', '!', '?')
            .split(Regex("(?i)\\b(?:and\\s+then|then|and)\\b"))
            .lastOrNull()?.trim().orEmpty()

    /** True when the goal (or final clause) explicitly requests flipping a toggle/switch state. */
    fun wantsToggleAction(goal: String): Boolean {
        val clause = finalClause(goal)
        return clause.isNotEmpty() && explicitToggleVerbRegex.containsMatchIn(clause)
    }

    /** True when the goal (or final clause) asks to open/navigate to a page rather than flip a switch. */
    fun wantsOpenNavigation(goal: String): Boolean {
        val clause = finalClause(goal)
        return clause.isNotEmpty() && explicitOpenNavVerbRegex.containsMatchIn(clause) && !wantsToggleAction(goal)
    }

    /** True when tapping a Settings two-target switch row should open its left sub-page, not flip the switch. */
    fun shouldOpenTwoTargetRow(goal: String, nodeKind: String, nodeChecked: Boolean?): Boolean =
        isSwitchNode(nodeKind, nodeChecked) && wantsOpenNavigation(goal)

    private fun extractOpenSubpageTarget(goal: String): String? {
        if (!wantsOpenNavigation(goal)) return null
        val targetPhrase = finalClause(goal)
            .replace(Regex("(?i)^(?:open|go\\s+to|show|view|enter|navigate\\s+to|bring\\s+up|head\\s+to)\\s+(?:the\\s+)?"), "")
            .replace(Regex("(?i)\\s+(?:settings|page|menu|screen)$"), "")
            .trim()
        return targetPhrase.takeIf { it.isNotEmpty() }
    }

    /**
     * True when a non-toggle "open <target>" goal is ALREADY on the requested sub-page
     * (e.g. `screenTitle == "Dark theme"` with `"Use dark theme"` visible), so the agent
     * exits immediately with 0 switch taps instead of toggling it off and back on.
     */
    fun isOpenSubpageSatisfied(
        goal: String,
        screenTitle: String?,
        nodes: List<PickNode>,
    ): Boolean {
        val target = extractOpenSubpageTarget(goal) ?: return false
        val title = screenTitle?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
        if (title.isEmpty() || !NodeClickPolicy.labelMatches(title, target)) return false
        val exactTitle = AccessibilityMatchPolicy.normalize(title) == AccessibilityMatchPolicy.normalize(target)
        val hasUseToggle = nodes.any { n ->
            isSwitchNode(n.kind, n.checked) &&
                n.label.trim().lowercase(java.util.Locale.ROOT).startsWith("use ") &&
                NodeClickPolicy.labelMatches(n.label, target)
        }
        return exactTitle || hasUseToggle
    }

    /**
     * True when tapping [nodeLabel] would flip the main toggle switch on a sub-page
     * that a non-toggle "open <target>" goal is already displaying.
     */
    fun isSubpageMainToggle(
        goal: String,
        screenTitle: String?,
        nodeKind: String,
        nodeChecked: Boolean?,
        nodeLabel: String,
    ): Boolean {
        if (!isSwitchNode(nodeKind, nodeChecked)) return false
        val target = extractOpenSubpageTarget(goal) ?: return false
        val title = screenTitle?.trim().orEmpty()
        if (title.isEmpty() || !NodeClickPolicy.labelMatches(title, target)) return false
        val l = nodeLabel.replace(Regex("\\s+"), " ").trim().lowercase(java.util.Locale.ROOT)
        return (l.startsWith("use ") && NodeClickPolicy.labelMatches(l, target)) || l == "switch widget"
    }

    /**
     * True when opening a two-target row navigated to a new screen whose title matches
     * the requested open target (so the agent stops instead of wandering into sub-switches).
     */
    fun isOpenSubpageSatisfied(
        goal: String,
        tappedLabel: String,
        beforeTitle: String?,
        afterTitle: String?,
    ): Boolean {
        val targetPhrase = extractOpenSubpageTarget(goal) ?: return false
        if (afterTitle.isNullOrBlank() || afterTitle.equals(beforeTitle, ignoreCase = true)) return false
        return NodeClickPolicy.labelMatches(afterTitle, tappedLabel) &&
            NodeClickPolicy.labelMatches(afterTitle, targetPhrase)
    }

    /** True once a verified switch flip satisfies a single toggle goal or final clause of a compound toggle goal. */
    fun isToggleSatisfied(goal: String, switchChange: String?, switchLabel: String? = null): Boolean {
        if (switchChange.isNullOrBlank() || !wantsToggleAction(goal)) return false
        if (isSingleToggleGoal(goal)) {
            return when (desiredSwitchState(goal)) {
                true -> switchChange.endsWith("->on")
                false -> switchChange.endsWith("->off")
                null -> switchChange == "off->on" || switchChange == "on->off"
            }
        }
        val flipped = switchChange == "off->on" || switchChange == "on->off"
        if (!flipped || switchLabel.isNullOrBlank()) return false
        val finalClause = goal.trim().trim('.', '!', '?')
            .split(Regex("(?i)\\b(?:and\\s+then|then|and)\\b"))
            .lastOrNull()?.trim().orEmpty()
        if (finalClause.isEmpty()) return false
        val desiredOn = Regex("(?i)\\b(?:turn\\s+on|switch\\s+on|enable)\\b").containsMatchIn(finalClause)
        val desiredOff = Regex("(?i)\\b(?:turn\\s+off|switch\\s+off|disable)\\b").containsMatchIn(finalClause)
        val stateOk = when {
            desiredOn -> switchChange.endsWith("->on")
            desiredOff -> switchChange.endsWith("->off")
            else -> true
        }
        return stateOk && NodeClickPolicy.labelMatches(switchLabel, finalClause.replace(Regex("(?i)^(?:open|find|toggle|flip|turn\\s+on|turn\\s+off|switch\\s+on|switch\\s+off|enable|disable|tap|click)\\s+"), ""))
    }

    fun canLook(lookCount: Int): Boolean = lookCount < MAX_LOOKS_PER_GOAL

    fun isSwitchNode(kind: String, checked: Boolean?): Boolean = kind == "switch" || checked != null

    /**
     * Stop polling after a switch tap when the checked state flipped, when the screen
     * changed and held stable for a poll (recreate/redraw settled), or at the wait cap.
     */
    fun stopSwitchSettle(
        elapsedMs: Long,
        switchChanged: Boolean,
        changedFromBefore: Boolean,
        stablePolls: Int,
        maxMs: Long = SWITCH_SETTLE_MAX_MS,
    ): Boolean = switchChanged || (changedFromBefore && stablePolls >= SWITCH_SETTLE_STABLE_POLLS) || elapsedMs >= maxMs

    fun isTerminalPick(pick: RouterPick): Boolean =
        pick is RouterPick.Done || pick is RouterPick.Ask || pick is RouterPick.Answer

    fun doneMessage(pick: RouterPick.Done): String =
        pick.text?.trim()?.takeIf { it.isNotEmpty() } ?: "Done"

    /** No single-action heuristic ends a goal; only the model's done/ask/answer ends it. */
    @Suppress("UNUSED_PARAMETER")
    fun finishesAfterAction(pick: RouterPick, actionOk: Boolean): Boolean = false

    fun autoLookDecision(
        unchangedRepeats: Int,
        visionAvailable: Boolean,
        lookUsedOnScreen: Boolean,
        lookCount: Int,
    ): AutoLookDecision = when {
        unchangedRepeats < 2 -> AutoLookDecision.NONE
        visionAvailable && !lookUsedOnScreen && canLook(lookCount) -> AutoLookDecision.LOOK
        else -> AutoLookDecision.STOP
    }
}

/**
 * Semantic shortlist for the NPU prompt. Ranks visible accessibility nodes with
 * EmbeddingGemma cosine similarity plus lexical overlap, and always keeps key
 * on-screen affordances (edits, search, send/confirm, camera shutter/switch, switches).
 * Screens with <= SHORTLIST_SIZE nodes skip EmbeddingGemma entirely and return
 * every node in top-to-bottom, left-to-right order (~1 ms).
 */
object SemanticShortlist {
    private val stopWords = setOf(
        "tap", "click", "press", "open", "launch", "start", "go", "to", "the", "a", "an", "on", "off", "in", "of",
        "and", "then", "type", "enter", "write", "input", "scroll", "swipe", "up", "down", "left", "right",
        "turn", "enable", "disable", "switch", "toggle", "select", "choose", "option", "for", "it", "is", "at",
        "with", "from", "into", "app", "bar", "button", "field", "box", "my", "me", "this", "that", "current",
        "flip", "front", "back", "rear", "selfie", "picture", "photo",
    )

    private val cameraControlRegex = Regex(
        "(?i)(?:shutter|camera[_ ]?switch|switch (?:to )?(?:front|rear|back) camera|flip camera|" +
            "take .*photo|take photo|capture|record(?:ing)?|start recording|stop recording|front camera|rear camera|back camera|video mode)"
    )
    private val searchRegex = Regex("(?i)\\bsearch\\b")
    private val sendConfirmRegex = Regex("(?i)^(?:send|send message|send now|confirm|ok|okay|yes|done|submit|reply|post)$")
    private val deleteRegex = Regex("(?i)^(?:trash|delete(?:\\s+\\w+)?|remove(?:\\s+\\w+)?|move\\s+to\\s+(?:trash|bin))$")

    fun isKeyAffordance(node: PickNode): Boolean {
        if (node.kind == "edit" || node.kind == "switch") return true
        val label = node.label.replace(Regex("\\s+"), " ").trim()
        if (searchRegex.containsMatchIn(label)) return true
        if (sendConfirmRegex.matches(label)) return true
        if (deleteRegex.matches(label)) return true
        if (cameraControlRegex.containsMatchIn(label)) return true
        val id = node.viewId.orEmpty().lowercase()
        return id.contains("shutter") || id.contains("camera_switch") || id.contains("record") ||
            id.contains("send") || id.contains("search") || id.contains("edit") ||
            id.contains("trash") || id.contains("delete")
    }

    private fun normalize(text: String): String = text.lowercase().replace(Regex("[^a-z0-9]+"), " ").trim()

    private fun tokens(text: String): List<String> =
        normalize(text).split(' ').filter { it.length >= 2 && it !in stopWords }

    private fun lexicalScore(goal: String, label: String): Double {
        val g = normalize(goal)
        val l = normalize(label)
        if (g.isEmpty() || l.isEmpty()) return 0.0
        if (g == l) return 1.0
        val phrase = if (l.length >= 3 && g.contains(l) || g.length >= 3 && l.contains(g)) 0.6 else 0.0
        val wanted = tokens(goal)
        if (wanted.isEmpty()) return phrase
        val have = tokens(label).toSet()
        val overlap = wanted.count { w -> have.any { t -> t == w || (w.length >= 4 && (t.startsWith(w) || w.startsWith(t))) } }
        val ratio = overlap.toDouble() / wanted.size
        return maxOf(phrase, ratio)
    }

    private val spatialOrder = compareBy<PickNode> { it.bounds.top }.thenBy { it.bounds.left }.thenBy { it.index }

    private fun lexicalText(node: PickNode): String =
        listOfNotNull(node.label.takeIf { it.isNotBlank() }, node.context?.takeIf { it.isNotBlank() })
            .joinToString(" ")

    /**
     * Returns up to [limit] nodes in spatial order.
     * Small screens (<= limit) return every node without any embedding work.
     * Large screens rank lexically over label + context first; EmbeddingGemma is
     * used only when lexical scoring found no strong match. Key affordances stay.
     */
    fun shortlist(
        goal: String,
        nodes: List<PickNode>,
        embed: (String) -> FloatArray,
        limit: Int = NpuAgentPrompt.SHORTLIST_SIZE,
        extraKeep: (PickNode) -> Boolean = { false },
    ): List<PickNode> {
        if (nodes.isEmpty() || limit <= 0) return emptyList()
        val cap = limit
        if (nodes.size <= cap) return nodes.sortedWith(spatialOrder)
        val lexicalByNode = nodes.map { it to lexicalScore(goal, lexicalText(it)) }
        val topLexical = lexicalByNode.maxOfOrNull { it.second } ?: 0.0
        val strongLexical = topLexical >= 0.5
        val goalVec = if (strongLexical) FloatArray(0) else runCatching { embed(goal) }.getOrDefault(FloatArray(0))
        val scored = lexicalByNode.map { (node, lexical) ->
            val text = lexicalText(node)
            val labelVec = if (strongLexical || text.isBlank()) FloatArray(0)
            else runCatching { embed(text) }.getOrDefault(FloatArray(0))
            val semantic = if (goalVec.isNotEmpty() && labelVec.isNotEmpty()) {
                EmbeddingCodec.cosine(goalVec, labelVec)
            } else 0.0
            val kindBoost = when (node.kind) {
                "edit" -> 0.02
                "switch" -> 0.01
                else -> 0.0
            }
            val affordanceBoost = if (isKeyAffordance(node)) 0.05 else 0.0
            val semanticAvailable = goalVec.isNotEmpty() && labelVec.isNotEmpty() && labelVec.any { it != 0f }
            val score = if (semanticAvailable) semantic * 0.9 + lexical * 0.1 + kindBoost + affordanceBoost
            else lexical + kindBoost + affordanceBoost
            node to score
        }
        val top = scored.sortedWith(
            compareByDescending<Pair<PickNode, Double>> { it.second }.thenBy { it.first.index }
        ).map { it.first }.take(cap).toMutableList()
        for (node in nodes) {
            if (!isKeyAffordance(node) || top.any { it.index == node.index }) continue
            if (top.size < cap) {
                top.add(node)
            } else {
                val drop = top.indexOfLast { !isKeyAffordance(it) }
                if (drop >= 0) top[drop] = node else top.add(node)
            }
        }
        for (node in nodes) {
            if (!extraKeep(node) || top.any { it.index == node.index }) continue
            if (top.size < cap) {
                top.add(node)
            } else {
                val drop = top.indexOfLast { !isKeyAffordance(it) && !extraKeep(it) }
                if (drop >= 0) top[drop] = node else top.add(node)
            }
        }
        return top.sortedWith(spatialOrder)
    }
}

/** Caps uncached EmbeddingGemma calls per screen step so busy screens stay fast. */
internal class EmbeddingBudget(private val max: Int) {
    private var used = 0

    fun tryTake(): Boolean {
        if (used >= max) return false
        used++
        return true
    }

    val remaining: Int get() = (max - used).coerceAtLeast(0)
}

/**
 * One general prompt and JSON protocol for Gemma 4 E2B on the Tensor G6 NPU.
 * Every step receives (Goal, App, Keyboard/Focused, Elements, History) and
 * returns one compact JSON action. There are no locked per-phase schemas and
 * no per-app playbooks, so the model reasons step by step, can inspect the
 * screenshot with `look`, stop with `done`, or ask/answer with `ask`/`answer`.
 */
object NpuAgentPrompt {
    const val MAX_ELEMENTS = 40
    const val SHORTLIST_SIZE = 24
    const val MAX_HISTORY_LINES = 12
    const val FULL_VERBATIM_HISTORY = 3
    const val WARM_DELTA_HISTORY_LINES = 2
    const val MAX_NOTE_CHARS = 60
    const val MAX_INCIDENT_CHARS = 120
    const val MAX_FOLDED_HISTORY_CHARS = 110

    private val appLaunchClauseRegex = Regex(
        "(?i)^(?:open|launch|start)\\s+(?:the\\s+)?(?:app\\s+)?(.+?)(?=\\s+(?:and|then|after\\s+that)\\b|$)"
    )
    private val compoundRegex = Regex("(?i)\\b(?:and|then|after\\s+that)\\b")
    private val settingsLikeTargetRegex = Regex(
        "(?i)^(?:the\\s+)?(?:notification(?:s|\\s+panel|\\s+shade)?|quick\\s+settings|recents?|wi-?fi|bluetooth|display|sound|battery(?:\\s+saver)?|apps?|modes?|network|internet|location|security|privacy|about)\\b"
    )
    private val pureVisualRegex = Regex("(?i)\\b(?:tap|click|press|touch)\\s+(?:the\\s+)?(?:center|middle)\\b|\\bcenter of (?:the )?screen\\b|\\buse vision\\b")
    private val informationalRegex = Regex(
        "(?i)^(?:what|who|when|where|why|how|which|is|are|was|were|does|do|did|can|could|would|should|will|tell\\s+me|explain|describe|define|summarize|summarise|translate|calculate|compute|convert|list|name|give\\s+me|compare)\\b"
    )
    private val actionVerbRegex = Regex(
        "(?i)\\b(?:tap|click|press|touch|open|launch|start|scroll|swipe|type|enter|write|search|go|navigate|turn|toggle|switch|enable|disable|set|delete|remove|erase|send|post|tweet|call|dial|play|pause|resume|take|record|flip|close|exit|quit|show\\s+me|find|select|choose|pick|buy|purchase|pay|install|uninstall|share|download|upload|edit|move|copy|paste|add|create|save|refresh|like|follow|comment|skip|next|previous|back|home|message|text|reply|submit|order|book|schedule|remind|wake|lock|unlock|volume|brightness)\\b"
    )
    private val deleteConfirmButtonRegex = Regex("(?i)^(?:move\\s+to\\s+(?:trash|bin)|delete|remove|confirm|ok|okay|yes)$")

    private fun normalizeText(text: String): String =
        text.lowercase().replace(Regex("[^a-z0-9]+"), " ").trim()

    /**
     * Strips lone UTF-16 surrogates and illegal JSON control characters, and truncates
     * strictly on valid code-point boundaries so JNI `GetStringUTFChars` never feeds
     * malformed UTF-8 into liblitertlm_jni.so's nlohmann::json parser (SIGABRT error 101).
     */
    fun sanitizeForModel(raw: String, maxChars: Int = Int.MAX_VALUE): String {
        if (raw.isEmpty() || maxChars <= 0) return ""
        val sb = StringBuilder(minOf(raw.length, maxChars))
        var i = 0
        while (i < raw.length && sb.length < maxChars) {
            val ch = raw[i]
            if (Character.isHighSurrogate(ch)) {
                if (i + 1 < raw.length && Character.isLowSurrogate(raw[i + 1])) {
                    if (sb.length + 2 > maxChars) break
                    sb.append(ch).append(raw[i + 1])
                    i += 2
                    continue
                }
                i++
                continue
            }
            if (Character.isLowSurrogate(ch)) {
                i++
                continue
            }
            if ((ch.code in 0x00..0x08) || ch == '\u000B' || ch == '\u000C' ||
                (ch.code in 0x0E..0x1F) || ch.code == 0x7F
            ) {
                i++
                continue
            }
            sb.append(ch)
            i++
        }
        return sb.toString()
    }

    /** Extracts the app name from an "open/launch X ..." goal, matching installed apps dynamically. */
    fun extractAppLaunchTarget(goal: String, installedApps: List<String> = emptyList()): String? {
        val g = goal.trim()
        val m = appLaunchClauseRegex.find(g) ?: return null
        var target = m.groupValues[1].trim().trim('"', '\'')
        target = target.replace(Regex("(?i)\\s+app$"), "").trim()
        if (target.isEmpty() || target.length > 48) return null
        if (settingsLikeTargetRegex.containsMatchIn(target)) return null
        val normTarget = normalizeText(target)
        if (normTarget.isEmpty() || normTarget in setOf("the", "a", "an", "this", "that")) return null
        val matched = installedApps.firstOrNull { normalizeText(it) == normTarget }
            ?: installedApps.firstOrNull {
                val n = normalizeText(it)
                n.isNotEmpty() && (n.startsWith(normTarget) || (normTarget.length >= 4 && normTarget.startsWith(n)))
            }
            ?: installedApps.firstOrNull {
                val n = normalizeText(it)
                normTarget.length >= 4 && n.contains(normTarget)
            }
        if (matched != null) return matched
        val tail = g.substring(minOf(g.length, m.range.last + 1))
        return target.takeIf { compoundRegex.containsMatchIn(tail) }
    }

    fun isAppLaunchGoal(goal: String, installedApps: List<String> = emptyList()): Boolean =
        extractAppLaunchTarget(goal, installedApps) != null

    fun isPurelyVisualGoal(goal: String): Boolean = pureVisualRegex.containsMatchIn(goal)

    /** True for general/informational questions that Gemma 4 E2B answers directly (no UI action). */
    fun isInformationalQuestion(goal: String): Boolean {
        val g = goal.trim()
        if (g.isEmpty()) return false
        if (ScreenQuestionClassifier.requiresScreenshot(g)) return false
        if (actionVerbRegex.containsMatchIn(g)) return false
        return informationalRegex.containsMatchIn(g)
    }

    data class CompoundOpen(val app: String, val rest: String)

    /** Parses "open <app> and <action>" so the app can launch immediately via Tier 1A. */
    fun parseCompoundOpen(goal: String): CompoundOpen? {
        val g = goal.trim()
        val m = Regex("(?i)^(?:open|launch|start)\\s+(?:the\\s+)?(?:app\\s+)?(.+?)(?:\\s+(?:and|then|after\\s+that)\\s+|,\\s*)(.+)$")
            .matchEntire(g) ?: return null
        val app = m.groupValues[1].trim().trim('"', '\'', ',')
        val rest = m.groupValues[2].trim()
        if (app.isEmpty() || app.length > 48 || rest.isEmpty()) return null
        if (settingsLikeTargetRegex.containsMatchIn(app)) return null
        return CompoundOpen(app, rest)
    }

    /** Explicit confirmation button in a delete dialog (for example "Move to trash"). */
    fun deleteConfirmControl(nodes: List<PickNode>): PickNode? = nodes.firstOrNull { n ->
        n.kind != "edit" && deleteConfirmButtonRegex.matches(n.label.replace(Regex("\\s+"), " ").trim())
    }

    private val singleWordCommands = setOf(
        "back", "home", "scroll", "up", "down", "left", "right", "top", "bottom", "next", "previous",
        "prev", "refresh", "reload", "retry", "stop", "cancel", "close", "mute", "unmute", "flashlight", "torch",
        "record", "shutter", "flip", "search", "delete", "send", "share", "reply",
        "play", "pause", "resume", "skip", "like", "unlike", "follow", "unfollow", "save", "copy", "paste",
        "undo", "redo", "swipe", "enter", "submit", "screenshot", "capture", "snap", "selfie", "clear",
        "bookmark", "forward", "archive", "subscribe", "repost", "retweet", "comment", "call", "post", "tweet",
        "done", "confirm",
    )

    private fun matchesWordOrLabel(goalWord: String, label: String): Boolean {
        val compactGoal = goalWord.filter { it.isLetterOrDigit() }
        if (compactGoal.isEmpty()) return false
        val lower = label.lowercase()
        val compactLabel = lower.filter { it.isLetterOrDigit() }
        if (compactLabel == compactGoal) return true
        val tokens = lower.split(Regex("[^a-z0-9]+")).filter { it.isNotEmpty() }
        if (tokens.any { it == compactGoal }) return true
        return compactGoal.length >= 4 && tokens.any { it.startsWith(compactGoal) }
    }

    /**
     * Matches the prompt rule: a single word that is not a known command, a matching
     * word/label on screen, or an installed app name is unclear (for example "Slip"),
     * so the agent should ask instead of tapping.
     */
    fun isUnclearSingleWord(goal: String, nodes: List<PickNode>, installedApps: List<String>): Boolean {
        val g = goal.trim().lowercase().trim('.', '!', '?', ',', ':', ';', '"', '\'')
        if (g.isEmpty() || g.any { it.isWhitespace() } || g.length < 2 || g.none { it.isLetter() }) return false
        if (g in singleWordCommands) return false
        val labels = buildList {
            nodes.forEach { n -> add(n.label); n.context?.let { add(it) } }
            addAll(installedApps)
        }
        return labels.none { matchesWordOrLabel(g, it) }
    }

    /** True for the tap-like visual actions that can satisfy a visual step. */
    fun isTapLikeAction(action: AgentAction): Boolean =
        action is AgentAction.Tap || action is AgentAction.DoubleTap || action is AgentAction.LongPress

    fun systemPrompt(): String = buildString {
        append("Android screen agent. Reply with one JSON object only.\n")
        append("Given Goal, App, Screen, Text, Note, Incident, Keyboard/Focused, Elements, and History, pick ONE action (optional \"note\"<=60 chars remembers progress):\n")
        append("{\"action\":\"tap\",\"index\":3,\"label\":\"<exact label>\"} {\"action\":\"type\",\"index\":2,\"text\":\"<words>\",\"submit\":true} {\"action\":\"scroll\",\"direction\":\"down\"} {\"action\":\"open_app\",\"app\":\"<app>\"} {\"action\":\"back\"} {\"action\":\"home\"} {\"action\":\"look\"} {\"action\":\"done\",\"text\":\"Done\"} {\"action\":\"ask\",\"text\":\"What do you mean?\"} {\"action\":\"answer\",\"text\":\"Paris\"}\n")
        append("Output minimal zero-whitespace JSON with \"action\" first; omit default/empty fields (no submit:false, no empty note).\n")
        append("Decide in this order: (1) COMPLETION CHECK FIRST: if History achieved Goal (dismissed, opened, flipped, scrolled) or screen/Text satisfies Goal (compose box ready; answered by Text), emit {\"action\":\"done\",\"text\":\"Done\"} (or answer) immediately; never explore tabs or repeat a succeeded tap (shutter/capture, like, save, or a switch that already flipped (switch off->on or switch on->off)), even if the screen stayed the same: emit done and never tap that switch again. (2) use ask only for ambiguous/gibberish goals. Unclear Goal \"blorp\" -> {\"action\":\"ask\",\"text\":\"What do you mean?\"}. (3) for unnamed visual items (\"that video\", \"this photo\") missing from Elements/Text, choose {\"action\":\"look\"} for a screenshot. (4) act via tap, type (\"submit\":true for search; NEVER copy Text), scroll, open_app (name, never package; on Home if missing), back, or home. Deictic (\"this\",\"here\",\"menu\",\"reviews\"): act on current entity tabs (Directions/Menu/Photos/Reviews), never search \"this\". tap needs Elements index+label (top/mid/bot, edge=clipped). Never tap an unrelated switch or Clear chat/all/Export chat for single-message delete. Read Text before look; use look when Elements are empty/unlabeled (element/View/ImageView) or visual (videos, photos, icons, feed cards, menus). Never guess random buttons. Use answer for direct questions. Fix Incident instead of repeating screen unchanged/tapped. Never invent an index. Example: {\"action\":\"tap\",\"index\":10,\"label\":\"Display & touch\"}.")
    }

    private val knownAppNames = mapOf(
        "com.android.settings" to "Settings",
        "com.whatsapp" to "WhatsApp",
        "com.google.android.apps.maps" to "Google Maps",
        "com.android.chrome" to "Chrome",
        "com.twitter.android" to "X",
        "com.reddit.frontpage" to "Reddit",
        "com.google.android.gm" to "Gmail",
        "com.google.android.youtube" to "YouTube",
        "app.revanced.android.youtube" to "YouTube",
        "com.google.android.GoogleCamera" to "Camera",
        "com.google.android.deskclock" to "Clock",
        "com.google.android.calendar" to "Calendar",
        "com.google.android.apps.messaging" to "Messages",
        "com.google.android.dialer" to "Phone",
    )

    /** Converts a package name (like `com.whatsapp` or `com.google.android.apps.nexuslauncher`) into a human-readable label. */
    fun humanAppName(pkgOrName: String?, resolvedLabel: String? = null): String {
        val raw = pkgOrName?.trim().orEmpty()
        if (ListNavigation.isLauncherPackage(raw)) return "Home"
        val resolved = resolvedLabel?.trim().orEmpty()
        if (resolved.isNotEmpty() && !resolved.contains('.')) return resolved
        knownAppNames[raw.lowercase(java.util.Locale.ROOT)]?.let { return it }
        if (raw.isEmpty()) return "none"
        if (!raw.contains('.')) return raw
        val tail = raw.substringAfterLast('.').replace(Regex("[_-]+"), " ").trim()
        return tail.ifEmpty { raw }.replaceFirstChar { if (it.isLowerCase()) it.titlecase(java.util.Locale.ROOT) else it.toString() }
    }

    private fun appendSemiStaticContext(sb: StringBuilder, state: PhoneState) {
        val activeCtx = state.activeContext?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, 600) }
        if (!activeCtx.isNullOrEmpty()) sb.append("ActiveContext: ").append(activeCtx).append('\n')
        val tip = state.appTip?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, 200) }
        if (!tip.isNullOrEmpty()) sb.append("Tip: ").append(tip).append('\n')
    }

    private fun appendPhoneState(
        sb: StringBuilder,
        effectiveForeground: String?,
        state: PhoneState,
        textMaxChars: Int = ScreenTextExtractor.DEFAULT_MAX_CHARS,
    ) {
        // MobiInfer KV-prefix canonicalization (P_f || P_s || P_d): emit semi-static
        // context/tips before volatile per-step screen fields so warm KV prefixes stay valid.
        appendSemiStaticContext(sb, state)
        sb.append("App: ")
        if (effectiveForeground.isNullOrBlank()) sb.append("none\n")
        else sb.append(sanitizeForModel(humanAppName(effectiveForeground), 80)).append('\n')
        val screen = state.screenTitle?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, 60) }
        if (!screen.isNullOrEmpty()) sb.append("Screen: ").append(screen).append('\n')
        val visibleText = state.visibleText?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, textMaxChars) }
        if (!visibleText.isNullOrEmpty()) sb.append("Text: ").append(visibleText).append('\n')
        val note = state.workingNote?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, MAX_NOTE_CHARS) }
        if (!note.isNullOrEmpty()) sb.append("Note: ").append(note).append('\n')
        val incident = state.incident?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, MAX_INCIDENT_CHARS) }
        if (!incident.isNullOrEmpty()) sb.append("Incident: ").append(incident).append('\n')
        sb.append("Keyboard: ").append(if (state.keyboardVisible) "visible" else "hidden").append('\n')
        val focused = state.focusedElement?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, 60) }
            ?.takeIf { it.isNotEmpty() } ?: "none"
        sb.append("Focused: ").append(focused).append('\n')
    }

    /**
     * Folds history older than [keepVerbatim] into one compact line ("Earlier: ...")
     * so multi-step flows stay well within the 2,048-token budget.
     */
    fun foldHistory(history: List<String>, keepVerbatim: Int): Pair<String?, List<String>> {
        if (history.size <= keepVerbatim) return null to history
        val older = history.dropLast(keepVerbatim)
        val recent = history.takeLast(keepVerbatim)
        val compactItems = older.map { line ->
            val cleaned = sanitizeForModel(line.replace(Regex("\\s+"), " ").trim(), 120)
            val stepPrefix = Regex("^(\\d+)\\.\\s*(.+)$").matchEntire(cleaned)
            val body = (stepPrefix?.groupValues?.get(2) ?: cleaned)
                // Drop literal bracketed indices like "[10]" so stale indices aren't echoed into warm deltas.
                .replace(Regex("\\[\\d+\\]\\s*"), "")
                .replace(" -> ok (screen changed)", "(ok)")
                .replace(" -> ok (tapped)", "(tapped)")
                .replace(" -> ok (screen unchanged)", "(unchanged)")
                .replace(" -> ok", "(ok)")
                .replace(" -> failed", "(fail)")
                .replace(Regex("\\s+"), " ")
                .trim()
                .take(36)
            val num = stepPrefix?.groupValues?.get(1)
            if (num != null) "$num:$body" else body
        }
        val folded = buildString {
            // Keep the most recent older entries if the summary exceeds MAX_FOLDED_HISTORY_CHARS.
            val picked = ArrayDeque<String>()
            var len = 0
            for (item in compactItems.asReversed()) {
                val add = item.length + if (picked.isEmpty()) 0 else 2
                if (len + add > MAX_FOLDED_HISTORY_CHARS && picked.isNotEmpty()) break
                picked.addFirst(item)
                len += add
            }
            if (picked.size < compactItems.size) append("...; ")
            append(picked.joinToString("; "))
        }.take(MAX_FOLDED_HISTORY_CHARS + 5)
        return folded.takeIf { it.isNotBlank() } to recent
    }

    private fun appendElements(sb: StringBuilder, nodes: List<PickNode>) {
        val orderedNodes = nodes.sortedWith(
            compareBy<PickNode> { it.bounds.top }.thenBy { it.bounds.left }.thenBy { it.index }
        )
        sb.append("Elements:\n")
        if (orderedNodes.isEmpty()) sb.append("none\n")
        else {
            orderedNodes.forEach { n ->
                val tags = mutableListOf<String>()
                tags.add(sanitizeForModel(n.kind.ifBlank { "tap" }, 20))
                if (n.kind == "switch" && n.checked != null) tags.add("checked=${n.checked}")
                if (n.selected != null) tags.add("selected=${n.selected}")
                tags.addAll(ElementZonePolicy.zoneTags(n))
                val label = sanitizeForModel(n.label.replace(Regex("\\s+"), " ").trim(), 70)
                sb.append("${n.index}: $label [${tags.joinToString(", ")}]")
                val context = n.context?.replace(Regex("\\s+"), " ")?.trim()?.let { sanitizeForModel(it, 96) }
                if (!context.isNullOrEmpty()) sb.append(" (in: $context)")
                sb.append('\n')
            }
        }
    }

    private fun appendHistory(sb: StringBuilder, history: List<String>, keepVerbatim: Int) {
        sb.append("History:\n")
        val (earlier, recent) = foldHistory(history, keepVerbatim)
        if (earlier != null) {
            sb.append("Earlier: ").append(sanitizeForModel(earlier, MAX_FOLDED_HISTORY_CHARS + 8)).append('\n')
        }
        if (recent.isEmpty()) sb.append("none\n")
        else recent.forEach { sb.append(sanitizeForModel(it.replace(Regex("\\s+"), " ").trim(), 180)).append('\n') }
    }

    /** Full state for a fresh conversation: Goal, phone state, recent turns, Elements, and folded History. */
    fun prompt(
        goal: String,
        foregroundPackage: String?,
        nodes: List<PickNode>,
        history: List<String>,
        installedApps: List<String> = emptyList(),
        recentTurns: List<RecentTurn> = emptyList(),
        phoneState: PhoneState? = null,
    ): String = buildString {
        val cleanGoal = goal.trim().replace(Regex("\\s+"), " ").take(300)
        val state = phoneState ?: PhoneState(foregroundPackage = foregroundPackage)
        val effectiveForeground = state.foregroundPackage?.takeIf { it.isNotBlank() } ?: foregroundPackage
        append("Goal: ").append(cleanGoal).append('\n')
        appendPhoneState(this, effectiveForeground, state, ScreenTextExtractor.DEFAULT_MAX_CHARS)
        if (recentTurns.isNotEmpty()) {
            append("Recent turns:\n")
            recentTurns.takeLast(3).forEach { turn ->
                val g = turn.goal.replace(Regex("\\s+"), " ").trim().take(100)
                val app = turn.foregroundApp?.take(40) ?: "unknown"
                val out = turn.outcome.replace(Regex("\\s+"), " ").trim().take(80)
                append("- goal: ").append(g).append(" | app: ").append(app).append(" | outcome: ").append(out).append('\n')
            }
        }
        appendElements(this, nodes)
        appendHistory(this, history, FULL_VERBATIM_HISTORY)
    }

    /** Compact warm-turn update: anchored Goal, App/Screen/Text/Note/Incident/Keyboard/Focused, Elements, and folded History. */
    fun deltaPrompt(
        foregroundPackage: String?,
        nodes: List<PickNode>,
        history: List<String>,
        phoneState: PhoneState? = null,
        goal: String = "",
    ): String = buildString {
        val cleanGoal = goal.trim().replace(Regex("\\s+"), " ").take(300)
        if (cleanGoal.isNotEmpty()) append("Goal: ").append(cleanGoal).append('\n')
        val state = phoneState ?: PhoneState(foregroundPackage = foregroundPackage)
        val effectiveForeground = state.foregroundPackage?.takeIf { it.isNotBlank() } ?: foregroundPackage
        appendPhoneState(this, effectiveForeground, state, ScreenTextExtractor.DELTA_MAX_CHARS)
        appendElements(this, nodes)
        appendHistory(this, history, WARM_DELTA_HISTORY_LINES)
    }

    /** Warm reuse sends the compact delta; a fresh conversation always gets the full prompt. */
    fun turnPrompt(useWarmReuse: Boolean, fullPrompt: String, deltaPrompt: String?): String =
        if (useWarmReuse && deltaPrompt != null) deltaPrompt else fullPrompt

    fun parse(raw: String?): RouterPick = parseWithNote(raw).pick

    fun parseWithNote(raw: String?): ParsedRouterPick {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty()) return ParsedRouterPick(RouterPick.Look)
        val start = trimmed.indexOf('{')
        if (start < 0) return ParsedRouterPick(RouterPick.Look)
        val end = trimmed.lastIndexOf('}')
        // A cut-off JSON object is a failed step, not a request for a screenshot.
        if (end <= start) return ParsedRouterPick(RouterPick.Invalid("malformed JSON"))
        val o = runCatching { JSONObject(trimmed.substring(start, end + 1)) }.getOrNull()
            ?: return ParsedRouterPick(RouterPick.Invalid("malformed JSON"))
        val note = o.optString("note", "").replace(Regex("\\s+"), " ").trim()
            .takeIf { it.isNotEmpty() }
            ?.let { sanitizeForModel(it, MAX_NOTE_CHARS) }
        val actionRaw = o.optString("action", "").trim()
        val action = actionRaw.lowercase().substringBefore(' ').trim().trim('"', ':', ',', '.')
        fun phraseAfter(vararg prefixes: String): String {
            var s = actionRaw.trim()
            for (p in prefixes.sortedByDescending { it.length }) {
                if (s.startsWith(p, ignoreCase = true)) {
                    s = s.substring(p.length).trim().trim('"', '\'')
                    break
                }
            }
            return s
        }
        fun firstIndexInAction(): Int =
            Regex("\\b(\\d{1,2})\\b").find(actionRaw)?.groupValues?.get(1)?.toIntOrNull() ?: -1
        if (action.isNotEmpty()) {
            val pick = when (action) {
                "tap", "click", "press" -> {
                    val rawIndex = o.optInt("index", o.optInt("target", o.optInt("tap", -1)))
                    val index = if (rawIndex in 1..80) rawIndex else firstIndexInAction()
                    val label = o.optString("label", "").trim().takeIf { it.isNotEmpty() && it.length <= 80 }
                    if (index in 1..80) RouterPick.Tap(index, label)
                    else if (label != null) RouterPick.Tap(-1, label)
                    else RouterPick.Invalid("tap needs index and label from Elements")
                }
                "type", "enter", "write", "input" -> {
                    val index = o.optInt("index", -1).takeIf { it in 1..80 }
                    val text = o.optString("text", "").trim().ifEmpty {
                        phraseAfter("type", "enter", "write", "input", "the words", "the word")
                    }
                    val submit = o.optBoolean("submit", false)
                    if (text.isNotEmpty() && text.length <= 1024) RouterPick.Type(index, text, submit)
                    else RouterPick.Invalid("type needs text")
                }
                "scroll", "swipe" -> {
                    val rawDir = o.optString("direction", o.optString("scroll", "")).lowercase()
                    val direction = rawDir.takeIf { it in setOf("up", "down", "left", "right") }
                        ?: Regex("(?i)\\b(up|down|left|right)\\b").find(actionRaw)?.groupValues?.get(1)?.lowercase()
                    if (direction != null) RouterPick.Scroll(direction)
                    else RouterPick.Invalid("scroll needs direction up, down, left, or right")
                }
                "open_app", "open", "launch" -> {
                    val rawApp = o.optString("app", o.optString("open_app", "")).trim()
                    val app = rawApp
                        .replace(Regex("(?i)^app\\s*:\\s*"), "")
                        .replace(Regex("(?i)^(?:open|launch|start)\\s+(?:the\\s+)?(?:app\\s+)?"), "")
                        .trim().trim(':', '"', '\'', ' ', ',', '.').ifEmpty {
                        phraseAfter("open app", "open_app", "launch", "open")
                    }
                    if (app.isNotEmpty() && app.length <= 64) RouterPick.OpenApp(app)
                    else RouterPick.Invalid("open_app needs an app name")
                }
                "back" -> RouterPick.Back
                "home" -> RouterPick.Home
                "look", "escalate_vision", "escalate", "vision" -> RouterPick.Look
                "done", "finish", "stop" -> {
                    val text = o.optString("text", "").trim().takeIf { it.isNotEmpty() && it.length <= 512 }
                    RouterPick.Done(text)
                }
                "ask" -> {
                    // Schema keeps `text` optional, so accept a bare ask with a neutral question.
                    val text = o.optString("text", "").trim().ifEmpty { phraseAfter("ask") }
                        .ifEmpty { "What do you mean?" }
                    if (text.length <= 1024) RouterPick.Ask(text)
                    else RouterPick.Invalid("ask text too long")
                }
                "answer", "say", "respond" -> {
                    val text = o.optString("text", "").trim().ifEmpty { phraseAfter("answer", "say", "respond") }
                    if (text.isNotEmpty() && text.length <= 4096) RouterPick.Answer(text)
                    else RouterPick.Invalid("answer needs text")
                }
                else -> RouterPick.Look
            }
            return ParsedRouterPick(pick, note)
        }
        // Legacy picker JSON is accepted for compatibility with older prompts.
        if (o.has("tap")) {
            val index = o.optInt("tap", -1)
            return ParsedRouterPick(if (index in 1..80) RouterPick.Tap(index) else RouterPick.Look, note)
        }
        if (o.has("type")) {
            val index = o.optInt("type", -1).takeIf { it in 1..80 }
            val text = o.optString("text", "").trim()
            val submit = o.optBoolean("submit", false)
            return ParsedRouterPick(if (text.isNotEmpty() && text.length <= 1024) RouterPick.Type(index, text, submit) else RouterPick.Look, note)
        }
        if (o.has("scroll")) {
            val direction = o.optString("scroll", "").lowercase()
            return ParsedRouterPick(
                if (direction in setOf("up", "down", "left", "right")) RouterPick.Scroll(direction) else RouterPick.Look,
                note,
            )
        }
        if (o.has("open_app")) {
            val app = o.optString("open_app", "").trim()
            return ParsedRouterPick(if (app.isNotEmpty() && app.length <= 64) RouterPick.OpenApp(app) else RouterPick.Look, note)
        }
        if (o.has("escalate_vision") || o.has("escalate")) return ParsedRouterPick(RouterPick.Look, note)
        if (o.has("answer")) {
            val text = o.optString("answer", "").trim()
            return ParsedRouterPick(if (text.isNotEmpty() && text.length <= 4096) RouterPick.Answer(text) else RouterPick.Look, note)
        }
        if (o.optBoolean("done", false)) return ParsedRouterPick(RouterPick.Done(), note)
        return ParsedRouterPick(RouterPick.Look, note)
    }

    /** Static fallback schema for every step: only `action` is required. */
    fun responseFormat(): ResponseFormat = ResponseFormat.json(SCHEMA)

    /**
     * Generates a constrained per-screen JSON schema from the live shortlist:
     *  - omits "tap" when [nodes] is empty
     *  - omits "type" when [hasEditable] is false
     *  - omits "look" when [canLook] is false (vision unavailable or look cap reached)
     *  - constrains "index" to the exact shortlisted element indices when non-empty
     */
    fun schemaJson(nodes: List<PickNode>, hasEditable: Boolean, canLook: Boolean): String {
        val actions = buildList {
            if (nodes.isNotEmpty()) add("tap")
            if (hasEditable) add("type")
            add("scroll")
            add("open_app")
            add("back")
            add("home")
            if (canLook) add("look")
            add("done")
            add("ask")
            add("answer")
        }
        val actionEnum = actions.joinToString(",") { "\"$it\"" }
        val indices = nodes.map { it.index }.distinct().sorted()
        val indexProp = if (indices.isNotEmpty()) {
            "\"index\":{\"type\":\"integer\",\"enum\":[${indices.joinToString(",")}]},"
        } else ""
        return """{"type":"object","properties":{"action":{"type":"string","enum":[$actionEnum]},$indexProp"label":{"type":"string"},"text":{"type":"string"},"submit":{"type":"boolean"},"direction":{"type":"string","enum":["up","down","left","right"]},"app":{"type":"string"},"note":{"type":"string"}},"required":["action"],"additionalProperties":false}"""
    }

    fun responseFormat(nodes: List<PickNode>, hasEditable: Boolean, canLook: Boolean): ResponseFormat =
        ResponseFormat.json(schemaJson(nodes, hasEditable, canLook))

    private const val SCHEMA = """{"type":"object","properties":{"action":{"type":"string","enum":["tap","type","scroll","open_app","back","home","look","done","ask","answer"]},"index":{"type":"integer"},"label":{"type":"string"},"text":{"type":"string"},"submit":{"type":"boolean"},"direction":{"type":"string","enum":["up","down","left","right"]},"app":{"type":"string"},"note":{"type":"string"}},"required":["action"],"additionalProperties":false}"""
}

/**
 * General guard against a small model tapping an unrelated switch on the wrong
 * sub-page (for example tapping "Use wireless debugging" when the Goal says
 * "toggle dark mode"). Checks label + row context + current screen title for
 * lexical/stem/compact overlap, with optional EmbeddingGemma cosine fallback for
 * synonyms. Never blocks navigation rows or generic switches inside a matching page.
 */
object SwitchTargetGuard {
    private const val SEMANTIC_THRESHOLD = 0.62
    const val FAST_PATH_SEMANTIC_THRESHOLD = 0.72
    const val FAST_PATH_MIN_MARGIN = 0.06
    private val nonWord = Regex("[^a-z0-9]+")
    private val genericWords = setOf(
        "a", "an", "and", "app", "as", "at", "can", "could", "disable", "do", "enable", "flip",
        "for", "from", "go", "in", "into", "is", "it", "launch", "me", "my", "now", "of", "off",
        "on", "open", "option", "please", "press", "setting", "settings", "show", "start", "switch",
        "tap", "that", "the", "then", "this", "to", "toggle", "turn", "up", "use", "with", "would",
        "you", "mode", "modes", "screen", "page", "button",
    )

    private fun words(raw: String): List<String> = raw.lowercase()
        .replace(nonWord, " ")
        .trim()
        .split(' ')
        .filter { it.length >= 2 && it !in genericWords }

    private fun compact(raw: String): String = raw.lowercase().replace(nonWord, "")

    /** True when the switch belongs to the Goal; false only when clearly unrelated. */
    fun isPlausible(
        goal: String,
        switchLabel: String,
        switchContext: String? = null,
        screenTitle: String? = null,
        semanticSimilarity: (() -> Double)? = null,
    ): Boolean {
        val goalWords = words(goal)
        // Goals with no specific noun (for example "toggle it" or "turn it off") cannot be checked lexically.
        if (goalWords.isEmpty()) return true
        val haystackRaw = listOfNotNull(switchLabel, switchContext, screenTitle)
            .filter { it.isNotBlank() }
            .joinToString(" ")
        if (haystackRaw.isBlank()) return true
        val targetWords = words(haystackRaw)
        if (goalWords.any { gw ->
                targetWords.any { tw ->
                    tw == gw || (gw.length >= 4 && tw.length >= 4 && (tw.startsWith(gw) || gw.startsWith(tw)))
                }
            }
        ) return true
        val goalCompact = compact(goalWords.joinToString(""))
        val targetCompact = compact(haystackRaw)
        if (goalCompact.length >= 3 && targetCompact.contains(goalCompact)) return true
        for (gw in goalWords) {
            if (gw.length >= 4 && targetCompact.contains(gw)) return true
        }
        if (semanticSimilarity != null) {
            val sim = runCatching { semanticSimilarity() }.getOrDefault(0.0)
            if (sim >= SEMANTIC_THRESHOLD) return true
        }
        return false
    }

    /**
     * High-threshold semantic switch selection for the on-screen fast path when exact
     * lexical matching misses (for example "toggle dark mode" while on the "Dark theme"
     * screen with a "Use dark theme" switch). Returns null if ambiguous or below threshold.
     */
    fun pickSemanticSwitch(
        goalLabel: String,
        screenTitle: String?,
        nodes: List<PickNode>,
        embed: (String) -> FloatArray,
        threshold: Double = FAST_PATH_SEMANTIC_THRESHOLD,
        minMargin: Double = FAST_PATH_MIN_MARGIN,
    ): PickNode? {
        val switches = nodes.filter { AgentLoopPolicy.isSwitchNode(it.kind, it.checked) }
        if (switches.isEmpty()) return null
        val qVec = runCatching { embed(goalLabel) }.getOrDefault(FloatArray(0))
        if (qVec.isEmpty()) return null
        // Generic switch labels like "On" / "switch widget" inherit meaning from their screen title.
        val screenMatchesGoal = !screenTitle.isNullOrBlank() &&
            AccessibilityMatchPolicy.labelScore(screenTitle, goalLabel) != null
        val scored = switches.mapNotNull { node ->
            val clean = node.label.lowercase().trim()
            val text = if (clean in setOf("switch widget", "on", "off", "toggle", "use", "switch")) {
                screenTitle.orEmpty()
            } else {
                listOfNotNull(node.label, node.context).joinToString(" ")
            }
            if (text.isBlank()) return@mapNotNull null
            val tVec = runCatching { embed(text) }.getOrDefault(FloatArray(0))
            if (tVec.isEmpty()) return@mapNotNull null
            node to EmbeddingCodec.cosine(qVec, tVec)
        }.sortedByDescending { it.second }
        if (scored.isEmpty()) {
            // Exact matching screen title with a single switch (for example "Dark theme" page) is unambiguous.
            return if (screenMatchesGoal && switches.size == 1) switches.single() else null
        }
        val best = scored[0]
        if (best.second < threshold) {
            return if (screenMatchesGoal && switches.size == 1) switches.single() else null
        }
        // Duplicate widget rows sharing identical bounds (e.g. "Use dark theme" + "switch widget") count as one target.
        val secondDistinct = scored.drop(1).firstOrNull { (n, _) ->
            n.bounds.centerX != best.first.bounds.centerX || n.bounds.centerY != best.first.bounds.centerY
        }
        if (secondDistinct != null && best.second - secondDistinct.second < minMargin) return null
        return best.first
    }
}

/** Suppresses duplicate trailing voice transcripts arriving right after a completed action. */
object VoiceDedupPolicy {
    const val POST_ACTION_MIC_RESUME_DELAY_MS = 600L
    const val DUPLICATE_SUPPRESS_MS = 1500L

    fun normalize(raw: String): String = raw.lowercase()
        .replace(Regex("[^a-z0-9]+"), " ")
        .trim()

    fun isDuplicate(
        incoming: String,
        lastCompleted: String?,
        elapsedMs: Long,
        windowMs: Long = DUPLICATE_SUPPRESS_MS,
    ): Boolean {
        if (lastCompleted.isNullOrBlank() || elapsedMs < 0L || elapsedMs > windowMs) return false
        val a = normalize(incoming)
        val b = normalize(lastCompleted)
        return a.isNotEmpty() && a == b
    }
}

/**
 * Tracks warm KV-prefix reuse for the Gemma 4 E2B agent conversation.
 * The conversation stays warm across steps of one goal until the model file or
 * goal changes, a generation error resets it, or the step cap is reached.
 */
internal data class WarmReuseDecision(
    val reuse: Boolean,
    val resetReason: String?,
)

internal class WarmConversationTracker(private val maxSteps: Int = MAX_WARM_STEPS) {
    var key: String? = null
        private set
    var hasConversation: Boolean = false
        private set
    var lastResetReason: String? = null
        private set
    var reuseCount: Int = 0
        private set

    /** Decides whether the next agent step may reuse the warm conversation. */
    fun decide(key: String, stepNumber: Int): WarmReuseDecision {
        val active = hasConversation
        val resetReason = when {
            !active -> null
            this.key != key -> "new_goal"
            stepNumber >= maxSteps -> "step_cap"
            else -> null
        }
        if (resetReason != null) reset(resetReason)
        if (!active && lastResetReason == null) lastResetReason = "new_goal"
        return WarmReuseDecision(
            reuse = active && resetReason == null,
            resetReason = resetReason,
        )
    }

    fun markConversation(key: String) {
        hasConversation = true
        this.key = key
    }

    fun markReused() {
        reuseCount++
    }

    fun onReuseFailure() = reset("generation_error")

    fun onError() = reset("generation_error")

    fun onResetRequested(reason: String = "new_goal") = reset(reason)

    private fun reset(reason: String) {
        hasConversation = false
        key = null
        lastResetReason = reason
    }

    companion object {
        const val MAX_WARM_STEPS = 6
    }
}

/**
 * Holds at most one pre-warmed standby NPU Conversation keyed by (modelPath, systemPrompt).
 * Step 1 of the next voice command claims it synchronously instead of creating a cold session.
 */
internal class StandbyConversationSlot<T> {
    private var item: T? = null
    private var path: String? = null
    private var systemPrompt: String? = null
    var hitCount: Int = 0
        private set

    val isReady: Boolean get() = item != null

    /** Stores [value] as standby and returns any displaced conversation for closing. */
    fun store(path: String, systemPrompt: String?, value: T): T? {
        val displaced = item
        item = value
        this.path = path
        this.systemPrompt = systemPrompt
        return displaced
    }

    /** Claims the standby conversation if key matches; returns (claimed, staleToClose). */
    fun claim(path: String, systemPrompt: String?): Pair<T?, T?> {
        val held = item ?: return null to null
        item = null
        val match = this.path == path && this.systemPrompt == systemPrompt
        this.path = null
        this.systemPrompt = null
        return if (match) {
            hitCount++
            held to null
        } else {
            null to held
        }
    }

    fun matches(path: String, systemPrompt: String?): Boolean =
        item != null && this.path == path && this.systemPrompt == systemPrompt

    fun clear(): T? {
        val held = item
        item = null
        path = null
        systemPrompt = null
        return held
    }
}

/**
 * Tier 1B on-device NPU brain:
 *  - Gemma 4 E2B unified multimodal Google Tensor G6 bundle through LiteRT-LM 0.20.x
 *    Backend.NPU(), shared with [LiteRtVisionEngine] through [Gemma4SharedEngine];
 *    thinking is disabled and responses are short constrained JSON;
 *  - EmbeddingGemma-300m through LiteRT-LM EmbeddingEngine for semantic skill retrieval
 *    and semantic UI node shortlisting, with a hashed n-gram fallback when the model is absent.
 * The text decoder only runs on the Tensor NPU. There is no CPU fallback for the agent.
 */
class TpuRouter internal constructor(
    private val filesDir: File,
    private val externalFilesDir: File?,
    private val dataDir: File,
    private val cacheDir: File,
    private val nativeLibraryDir: String = "",
) : AutoCloseable {
    constructor(context: Context) : this(
        filesDir = context.filesDir,
        externalFilesDir = context.getExternalFilesDir(null),
        dataDir = File(context.applicationInfo.dataDir),
        cacheDir = context.cacheDir,
        nativeLibraryDir = context.applicationInfo.nativeLibraryDir ?: "",
    )

    private val lock = Any()
    @Volatile private var closed = false
    private var activeConversation: Conversation? = null
    private var activeConversationPath: String? = null
    private var activeConversationSystem: String? = null
    private val standbySlot = StandbyConversationSlot<Conversation>()
    private val warmTracker = WarmConversationTracker()
    @Volatile var lastWarmReuse: Boolean = false
        private set
    @Volatile var lastWarmFallbackFresh: Boolean = false
        private set
    @Volatile var lastStandbyHit: Boolean = false
        private set
    @Volatile var lastDynamicSchemaFallback: Boolean = false
        private set
    private var dynamicSchemaUnsupportedPath: String? = null
    private var dynamicSchemaUnsupportedGeneration: Long = -1L
    @Volatile var lastPromptChars: Int = 0
        private set
    @Volatile var lastNote: String? = null
        private set
    private var lastError: String? = null

    private val nodeEmbeddingCache = object : LinkedHashMap<String, FloatArray>(256, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?): Boolean = size > 384
    }

    /** True when the Gemma 4 E2B Tensor G6 multimodal bundle is installed. */
    val hasRouterModel: Boolean get() = resolveRouterCandidates().isNotEmpty()

    fun resolveRouterCandidates(): List<File> =
        ModelPaths.ROUTER_CANDIDATES.mapNotNull { resolveModel(it) }

    fun resolvePreferredRouterModel(): File? =
        Gemma4SharedEngine.selectPreferredModel(resolveRouterCandidates())
    val hasEmbeddingModel: Boolean get() = semanticEmbedder != null

    private val semanticEmbedder: LiteRtTextEmbedder? = resolveModel(ModelPaths.EMBEDDING)?.let { file ->
        LiteRtTextEmbedder(file, File(cacheDir, "litertlm-embed"))
    }
    private val fallbackEmbedder = HashedNgramEmbedder(256)

    /** Backend chosen by the loaded EmbeddingGemma engine (NPU on device; CPU only in host JVM tests). */
    val embeddingBackend: String? get() = semanticEmbedder?.backendName

    /** Last semantic embedder failure, useful for diagnostics and tests. */
    val embeddingError: String? get() = semanticEmbedder?.lastError()

    val embedder: TextEmbedder = object : TextEmbedder {
        override fun embed(text: String): FloatArray {
            val semantic = semanticEmbedder ?: return fallbackEmbedder.embed(text)
            if (!AgentModels.initialized) {
                return semantic.embed(text).takeIf { it.isNotEmpty() } ?: fallbackEmbedder.embed(text)
            }
            val acquired = AgentModels.residency.acquire(ModelSlot.EMBEDDING_GEMMA)
            if (acquired == null) return fallbackEmbedder.embed(text)
            return try {
                semantic.embed(text).takeIf { it.isNotEmpty() } ?: fallbackEmbedder.embed(text)
            } finally {
                AgentModels.residency.release(ModelSlot.EMBEDDING_GEMMA)
            }
        }
    }

    init {
        Gemma4SharedEngine.registerBeforeRelease(this) { releaseRouterEngine() }
        AgentModels.nativeHooks.bind(ModelSlot.NPU_AGENT, this) { releaseRouterEngine() }
        AgentModels.nativeHooks.bind(ModelSlot.EMBEDDING_GEMMA, this) {
            semanticEmbedder?.releaseNative()
        }
    }

    fun resolveModel(relativePath: String): File? {
        val candidates = buildList {
            add(File(filesDir, relativePath))
            externalFilesDir?.let { add(File(it, relativePath)) }
            add(File(dataDir, relativePath))
        }
        return candidates.firstOrNull { it.isFile && it.length() > 0 }
    }

    internal fun embedCached(text: String): FloatArray {
        val key = text.lowercase().replace(whitespaceRegex, " ").trim()
        if (key.isEmpty()) return FloatArray(0)
        synchronized(nodeEmbeddingCache) { nodeEmbeddingCache[key]?.let { return it } }
        val vec = runCatching { embedder.embed(key) }.getOrDefault(FloatArray(0))
        synchronized(nodeEmbeddingCache) { nodeEmbeddingCache[key] = vec }
        return vec
    }

    /** Hybrid native spatial clustering + ranking fused with EmbeddingGemma cosine similarity. */
    fun shortlist(goal: String, nodes: List<PickNode>, limit: Int = NpuAgentPrompt.SHORTLIST_SIZE): List<PickNode> {
        if (nodes.isEmpty() || limit <= 0) return emptyList()
        val nativeRanked = NativeCore.rankAndCluster(goal, nodes, nodes.size)
        val byIndex = nativeRanked.associateBy { it.index }
        val enriched = nodes.map { n ->
            val info = byIndex[n.index]
            if (info == null) n else n.copy(
                zone = info.zones.takeIf { it.isNotBlank() } ?: n.zone,
                context = n.context?.takeIf { it.isNotBlank() } ?: info.clusterContext.takeIf { it.isNotBlank() },
            )
        }
        val spatialOrder = compareBy<PickNode> { it.bounds.top }.thenBy { it.bounds.left }.thenBy { it.index }
        if (enriched.size <= limit) return enriched.sortedWith(spatialOrder)
        val topNativeScore = nativeRanked.maxOfOrNull { it.score } ?: 0.0
        if (NativeCore.isLoaded && topNativeScore >= 1.5) {
            val enrichedByIdx = enriched.associateBy { it.index }
            val top = nativeRanked.take(limit).mapNotNull { enrichedByIdx[it.index] }.toMutableList()
            retainKeyAffordances(top, enriched, limit)
            return top.sortedWith(spatialOrder)
        }
        val budget = EmbeddingBudget(MAX_UNCACHED_EMBEDDINGS)
        val embed: (String) -> FloatArray = { text ->
            val key = text.lowercase().replace(whitespaceRegex, " ").trim()
            val cached = if (key.isEmpty()) null else synchronized(nodeEmbeddingCache) { nodeEmbeddingCache[key] }
            when {
                cached != null -> cached
                budget.tryTake() -> embedCached(text)
                else -> FloatArray(0)
            }
        }
        return SemanticShortlist.shortlist(goal, enriched, embed, limit)
    }

    /**
     * Run one Gemma 4 E2B NPU screen-agent step. The model sees the goal, app,
     * phone state, shortlisted accessibility elements, and step history; it
     * returns one JSON action from the unified protocol constrained to valid
     * on-screen actions and shortlisted element indices.
     */
    suspend fun agentStep(
        goal: String,
        foregroundPackage: String?,
        nodes: List<PickNode>,
        history: List<String>,
        installedApps: List<String> = emptyList(),
        recentTurns: List<RecentTurn> = emptyList(),
        phoneState: PhoneState? = null,
        canLook: Boolean = true,
        foregroundAppLabel: String? = null,
        precomputedShortlist: List<PickNode>? = null,
    ): RouterPick? {
        val file = resolvePreferredRouterModel() ?: return null
        return withContext(Dispatchers.IO) {
            if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return@withContext null
            try {
                AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                    val started = SystemClock.elapsedRealtime()
                    val shortlistStarted = SystemClock.elapsedRealtime()
                    val shortlist = if (NpuAgentPrompt.isInformationalQuestion(goal)) {
                        emptyList()
                    } else {
                        precomputedShortlist ?: shortlist(goal, nodes)
                    }
                    val shortlistMs = SystemClock.elapsedRealtime() - shortlistStarted
                    val rankerUs = NativeCore.lastRankerUs
                    val hasEditable = nodes.any { it.kind == "edit" }
                    val displayForeground = NpuAgentPrompt.humanAppName(foregroundPackage, foregroundAppLabel)
                    val state = PhoneState(
                        foregroundPackage = displayForeground,
                        keyboardVisible = phoneState?.keyboardVisible == true,
                        focusedElement = phoneState?.focusedElement,
                        screenTitle = phoneState?.screenTitle,
                        visibleText = phoneState?.visibleText,
                        workingNote = phoneState?.workingNote,
                        incident = phoneState?.incident,
                        activeContext = phoneState?.activeContext,
                        appTip = phoneState?.appTip,
                    )
                    val stepNumber = history.size + 1
                    val dynamicFormat = NpuAgentPrompt.responseFormat(shortlist, hasEditable = hasEditable, canLook = canLook)
                    val staticFormat = NpuAgentPrompt.responseFormat()
                    val npuStarted = SystemClock.elapsedRealtime()
                    val raw = generateWithProviders(
                        file = file,
                        promptProvider = {
                            NpuAgentPrompt.prompt(
                                goal, displayForeground, shortlist, history, installedApps, recentTurns, state,
                            )
                        },
                        responseFormat = dynamicFormat,
                        maxOutputTokens = 160,
                        systemPrompt = NpuAgentPrompt.systemPrompt(),
                        continueConversation = true,
                        conversationKey = goal.trim().replace(whitespaceRegex, " ").lowercase(),
                        stepNumber = stepNumber,
                        deltaPromptProvider = {
                            NpuAgentPrompt.deltaPrompt(displayForeground, shortlist, history, state, goal)
                        },
                        fallbackResponseFormat = staticFormat,
                    )
                    val npuMs = SystemClock.elapsedRealtime() - npuStarted
                    if (raw != null) lastError = null
                    if (raw == null) {
                        android.util.Log.i(
                            "PixelDriveRouter",
                            "NPU step=$stepNumber shortlistMs=$shortlistMs rankerUs=$rankerUs native=${NativeCore.isLoaded} npuMs=$npuMs in ${SystemClock.elapsedRealtime() - started} ms nodes=${nodes.size} shortlist=${shortlist.size} foreground=$foregroundPackage promptChars=$lastPromptChars warmReuse=${lastWarmReuse} standbyHit=${lastStandbyHit} dynFallback=${lastDynamicSchemaFallback} warmFallbackFresh=${lastWarmFallbackFresh} action=null",
                        )
                        return@runExclusive null
                    }
                    val parsedWithNote = NpuAgentPrompt.parseWithNote(raw)
                    val parsed = parsedWithNote.pick
                    lastNote = parsedWithNote.note
                    if ((parsed as? RouterPick.Invalid)?.reason == "malformed JSON") {
                        // Cut-off JSON is a generation error: drop the warm context before the retry.
                        synchronized(lock) {
                            closeActiveConversationLocked()
                            warmTracker.onError()
                        }
                    }
                    android.util.Log.i(
                        "PixelDriveRouter",
                        "NPU step=$stepNumber shortlistMs=$shortlistMs rankerUs=$rankerUs native=${NativeCore.isLoaded} npuMs=$npuMs in ${SystemClock.elapsedRealtime() - started} ms nodes=${nodes.size} shortlist=${shortlist.size} foreground=$foregroundPackage promptChars=$lastPromptChars warmReuse=${lastWarmReuse} standbyHit=${lastStandbyHit} dynFallback=${lastDynamicSchemaFallback} warmFallbackFresh=${lastWarmFallbackFresh} note=${lastNote.orEmpty()} action=$parsed raw=${raw.replace('\n', ' ').take(160)}",
                    )
                    parsed
                }
            } catch (e: Exception) {
                lastError = "${e.javaClass.simpleName}: ${e.message}"
                android.util.Log.w("PixelDriveRouter", "NPU agent step failed", e)
                null
            } finally {
                AgentModels.residency.release(ModelSlot.NPU_AGENT)
            }
        }
    }

    /** Gemma 4 E2B distillation request for a verified trajectory; null when unavailable. */
    suspend fun suggestSkillDistillation(goal: String, trajectory: VerifiedTrajectory): SkillDistillSuggestion? {
        val file = resolvePreferredRouterModel() ?: return null
        return withContext(Dispatchers.IO) {
            if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return@withContext null
            try {
                AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                    val prompt = buildDistillPrompt(goal, trajectory)
                    val raw = generate(file, prompt, distillResponseFormat(), maxOutputTokens = 256)
                        ?: return@runExclusive null
                    SkillDistiller.parseSuggestion(raw)
                }
            } catch (e: Exception) {
                lastError = e.javaClass.simpleName
                null
            } finally {
                AgentModels.residency.release(ModelSlot.NPU_AGENT)
            }
        }
    }

    private fun buildDistillPrompt(goal: String, trajectory: VerifiedTrajectory): String = buildString {
        append("Compile a reusable Android skill from this verified trajectory. Reply with JSON only: ")
        append("{\"canonical_intent\":\"...\",\"intent_templates\":[\"...\"],\"param_schema\":[{\"name\":\"duration_seconds\",\"type\":\"DURATION_SECONDS\",\"required\":true,\"description\":\"...\"}]}. ")
        append("Allowed types: DURATION_SECONDS, INT, STRING, QUERY, CONTACT. Use no markdown. ")
        append("Target package: ${trajectory.targetPackage}. Goal: ${goal.take(240)}. ")
        append("Steps: ")
        append(trajectory.steps.joinToString("; ") { s ->
            val fallback = "${s.x ?: ""},${s.y ?: ""}"
            val detail = s.textTemplate ?: s.anchorText ?: s.viewId ?: fallback
            "${s.action}(${detail.take(80)})"
        }.take(700))
    }

    private fun generate(
        file: File,
        prompt: String,
        responseFormat: ResponseFormat? = null,
        maxOutputTokens: Int? = null,
        systemPrompt: String? = null,
        continueConversation: Boolean = false,
        conversationKey: String? = null,
        stepNumber: Int = 1,
        deltaPrompt: String? = null,
        fallbackResponseFormat: ResponseFormat? = null,
    ): String? = generateWithProviders(
        file = file,
        promptProvider = { prompt },
        responseFormat = responseFormat,
        maxOutputTokens = maxOutputTokens,
        systemPrompt = systemPrompt,
        continueConversation = continueConversation,
        conversationKey = conversationKey,
        stepNumber = stepNumber,
        deltaPromptProvider = { deltaPrompt },
        fallbackResponseFormat = fallbackResponseFormat,
    )

    private fun generateWithProviders(
        file: File,
        promptProvider: () -> String,
        responseFormat: ResponseFormat? = null,
        maxOutputTokens: Int? = null,
        systemPrompt: String? = null,
        continueConversation: Boolean = false,
        conversationKey: String? = null,
        stepNumber: Int = 1,
        deltaPromptProvider: (() -> String?)? = null,
        fallbackResponseFormat: ResponseFormat? = null,
    ): String? {
        // Leaf-lock discipline: ALWAYS acquire/ensure the shared engine OUTSIDE TpuRouter.lock
        // because Gemma4SharedEngine.beforeRelease invokes releaseRouterEngine() which acquires lock.
        synchronized(lock) {
            lastWarmReuse = false
            lastWarmFallbackFresh = false
            lastStandbyHit = false
            lastDynamicSchemaFallback = false
            lastPromptChars = 0
        }
        val e = try {
            Gemma4SharedEngine.ensurePreferredEngine(resolveRouterCandidates(), nativeLibraryDir, cacheDir)
        } catch (err: Throwable) {
            synchronized(lock) {
                closeActiveConversationLocked()
                closeStandbyConversationLocked()
                warmTracker.onResetRequested("engine_unavailable")
                lastError = "${err.javaClass.simpleName}: ${err.message}"
            }
            return null
        }
        if (e == null) {
            synchronized(lock) {
                closeActiveConversationLocked()
                closeStandbyConversationLocked()
                warmTracker.onResetRequested("engine_unavailable")
                lastError = Gemma4SharedEngine.lastError ?: "Gemma 4 E2B engine unavailable"
            }
            android.util.Log.w(
                "PixelDriveRouter",
                "Gemma 4 E2B NPU engine unavailable: ${Gemma4SharedEngine.summary()} error=$lastError",
            )
            return null
        }
        var builtPrompt: String? = null
        var builtDelta: String? = null
        var deltaComputed = false
        fun fullPrompt(): String = builtPrompt ?: promptProvider().also { builtPrompt = it }
        fun deltaOrFull(): String {
            if (!deltaComputed) {
                deltaComputed = true
                builtDelta = deltaPromptProvider?.invoke()
            }
            return builtDelta ?: fullPrompt()
        }
        return synchronized(lock) {
            try {
                val engineGeneration = Gemma4SharedEngine.generation
                val hasDistinctFallback = fallbackResponseFormat != null && fallbackResponseFormat !== responseFormat
                val schemaLatched = hasDistinctFallback &&
                    dynamicSchemaUnsupportedPath == file.absolutePath &&
                    dynamicSchemaUnsupportedGeneration == engineGeneration
                val primaryFormat = if (schemaLatched) {
                    lastDynamicSchemaFallback = true
                    fallbackResponseFormat
                } else {
                    responseFormat
                }
                val secondaryFormat = if (schemaLatched) null else fallbackResponseFormat

                val warm = continueConversation && conversationKey != null
                var reuse = false
                if (warm) {
                    val decision = warmTracker.decide(conversationKey, stepNumber)
                    reuse = decision.reuse && activeConversation != null &&
                        activeConversationPath == file.absolutePath && activeConversationSystem == systemPrompt
                    if (reuse) {
                        val deltaTurn = deltaOrFull()
                        val usedTokens = runCatching { activeConversation?.getTokenCount() ?: 0 }.getOrDefault(0)
                        // Conservative char-to-token estimate (~3 chars/token) + max output headroom.
                        val estimatedTurnTokens = (deltaTurn.length / 3) + (maxOutputTokens ?: 160) + 64
                        if (usedTokens > 0 && usedTokens + estimatedTurnTokens >= Gemma4SharedEngine.MAX_NUM_TOKENS) {
                            android.util.Log.i(
                                "PixelDriveRouter",
                                "Warm conversation budget nearly full ($usedTokens + ~$estimatedTurnTokens >= ${Gemma4SharedEngine.MAX_NUM_TOKENS}); resetting proactively",
                            )
                            warmTracker.onResetRequested("token_budget")
                            closeActiveConversationLocked()
                            reuse = false
                        }
                    } else {
                        if (decision.reuse) warmTracker.onResetRequested("stale_conversation")
                        closeActiveConversationLocked()
                    }
                } else {
                    closeActiveConversationLocked()
                    warmTracker.onResetRequested("ephemeral")
                }
                if (reuse) {
                    try {
                        val turn = deltaOrFull()
                        lastPromptChars = turn.length
                        val text = sendWithSchemaFallbackLocked(
                            activeConversation!!,
                            turn,
                            primaryFormat,
                            secondaryFormat,
                            file.absolutePath,
                            engineGeneration,
                        )
                        lastWarmReuse = true
                        warmTracker.markReused()
                        return text
                    } catch (err: Throwable) {
                        closeActiveConversationLocked()
                        warmTracker.onReuseFailure()
                        lastError = "${err.javaClass.simpleName}: ${err.message}"
                        android.util.Log.w(
                            "PixelDriveRouter",
                            "Gemma 4 E2B warm conversation reuse failed; retrying fresh conversation: ${err.javaClass.simpleName}: ${err.message}",
                            err,
                        )
                        lastWarmFallbackFresh = true
                    }
                }
                fun newConversation(): Conversation = e.createConversation(
                    ConversationConfig(
                        systemInstruction = systemPrompt?.let { Contents.of(Content.Text(it)) },
                        enableResponseFormat = responseFormat != null || fallbackResponseFormat != null,
                        maxOutputToken = maxOutputTokens,
                        // Gemma 4 E2B can emit thinking; disable it for fast screen actions.
                        thinkingConfig = ThinkingConfig(enableThinking = false),
                        samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                    )
                )
                val conversation = if (warm) {
                    val (claimed, stale) = standbySlot.claim(file.absolutePath, systemPrompt)
                    if (stale != null) runCatching { stale.close() }
                    if (claimed != null) {
                        lastStandbyHit = true
                        claimed
                    } else {
                        newConversation()
                    }
                } else {
                    newConversation()
                }
                val ephemeral = !warm
                var conversationReplaced = false
                if (warm) {
                    activeConversation = conversation
                    activeConversationPath = file.absolutePath
                    activeConversationSystem = systemPrompt
                    warmTracker.markConversation(conversationKey)
                }
                // Fresh conversation (first step or warm fallback) always gets the full prompt.
                val turn = fullPrompt()
                lastPromptChars = turn.length
                try {
                    return try {
                        sendConversationLocked(conversation, turn, primaryFormat)
                    } catch (schemaErr: Throwable) {
                        if (secondaryFormat == null || secondaryFormat === primaryFormat) throw schemaErr
                        if (Gemma4SharedEngine.isAbortRequested() || schemaErr is java.util.concurrent.CancellationException) {
                            throw schemaErr
                        }
                        android.util.Log.w(
                            "PixelDriveRouter",
                            "Dynamic schema rejected by LiteRT-LM; retrying fresh conversation with static schema: ${schemaErr.javaClass.simpleName}: ${schemaErr.message}",
                        )
                        lastDynamicSchemaFallback = true
                        conversationReplaced = true
                        if (warm) {
                            closeActiveConversationLocked()
                        } else {
                            runCatching { conversation.close() }
                        }
                        val retryConv = newConversation()
                        if (warm) {
                            activeConversation = retryConv
                            activeConversationPath = file.absolutePath
                            activeConversationSystem = systemPrompt
                            warmTracker.markConversation(conversationKey)
                        }
                        try {
                            sendConversationLocked(retryConv, turn, secondaryFormat).also {
                                // Latch only after static schema succeeds so transient faults never disable dynamic schemas.
                                dynamicSchemaUnsupportedPath = file.absolutePath
                                dynamicSchemaUnsupportedGeneration = engineGeneration
                            }
                        } finally {
                            if (ephemeral) runCatching { retryConv.close() }
                        }
                    }
                } finally {
                    if (ephemeral && !conversationReplaced) runCatching { conversation.close() }
                }
            } catch (err: Throwable) {
                closeActiveConversationLocked()
                warmTracker.onError()
                lastError = "${err.javaClass.simpleName}: ${err.message}"
                android.util.Log.w(
                    "PixelDriveRouter",
                    "Gemma 4 E2B NPU generate failed; warm conversation reset: ${err.javaClass.simpleName}: ${err.message}",
                    err,
                )
                null
            }
        }
    }

    private fun sendWithSchemaFallbackLocked(
        conversation: Conversation,
        prompt: String,
        responseFormat: ResponseFormat?,
        fallbackResponseFormat: ResponseFormat?,
        modelPath: String,
        engineGeneration: Long,
    ): String {
        return try {
            sendConversationLocked(conversation, prompt, responseFormat)
        } catch (e: Throwable) {
            if (fallbackResponseFormat == null || fallbackResponseFormat === responseFormat) throw e
            if (Gemma4SharedEngine.isAbortRequested() || e is java.util.concurrent.CancellationException) throw e
            android.util.Log.w(
                "PixelDriveRouter",
                "Dynamic schema rejected by LiteRT-LM; falling back to static schema: ${e.javaClass.simpleName}: ${e.message}",
            )
            lastDynamicSchemaFallback = true
            sendConversationLocked(conversation, prompt, fallbackResponseFormat).also {
                dynamicSchemaUnsupportedPath = modelPath
                dynamicSchemaUnsupportedGeneration = engineGeneration
            }
        }
    }

    private fun sendConversationLocked(
        conversation: Conversation,
        prompt: String,
        responseFormat: ResponseFormat?,
    ): String {
        if (Gemma4SharedEngine.isAbortRequested()) {
            throw java.util.concurrent.CancellationException("NPU abort requested")
        }
        val safePrompt = NpuAgentPrompt.sanitizeForModel(prompt)
        val message = if (responseFormat != null) {
            conversation.sendMessage(safePrompt, responseFormat = responseFormat)
        } else conversation.sendMessage(safePrompt)
        if (Gemma4SharedEngine.isAbortRequested()) {
            throw java.util.concurrent.CancellationException("NPU abort requested")
        }
        return message.contents.contents
            .filterIsInstance<Content.Text>()
            .joinToString("") { it.text }
            .trim()
    }

    private fun closeActiveConversationLocked(forceSync: Boolean = false) {
        val old = activeConversation
        activeConversation = null
        activeConversationPath = null
        activeConversationSystem = null
        if (old != null) {
            if (!forceSync && android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
                Gemma4SharedEngine.scheduleConversationClose { old.close() }
            } else {
                runCatching { old.close() }
            }
        }
    }

    private fun closeStandbyConversationLocked(forceSync: Boolean = false) {
        val old = standbySlot.clear() ?: return
        if (!forceSync && android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            Gemma4SharedEngine.scheduleConversationClose { old.close() }
        } else {
            runCatching { old.close() }
        }
    }

    /** Drop the active multi-step conversation; leaves standby ready for the next goal unless [dropStandby]. */
    fun resetAgentConversation(dropStandby: Boolean = false) = synchronized(lock) {
        closeActiveConversationLocked()
        if (dropStandby) closeStandbyConversationLocked()
        warmTracker.onResetRequested("new_goal")
    }

    /** Conversation-only cleanup: [Gemma4SharedEngine] and residency own engine lifetime. */
    private fun releaseRouterEngineLocked() {
        closeActiveConversationLocked(forceSync = true)
        closeStandbyConversationLocked(forceSync = true)
        warmTracker.onResetRequested("engine_release")
    }

    /**
     * Pre-creates a single standby NPU Conversation with systemPrompt() right after
     * engine warm-up or goal completion so Step 1 of the next voice command avoids
     * cold Conversation creation. Always runs under [BusTask.TPU_ROUTER].
     */
    fun warmStandbyConversation(): Boolean {
        if (closed) return false
        val file = resolvePreferredRouterModel() ?: return false
        if (!AgentModels.initialized) return false
        if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return false
        return try {
            AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                if (closed) return@runExclusive false
                val sys = NpuAgentPrompt.systemPrompt()
                if (synchronized(lock) { standbySlot.matches(file.absolutePath, sys) }) {
                    return@runExclusive true
                }
                // Always call ensureEngine OUTSIDE TpuRouter.lock to avoid AB-BA deadlock.
                val e = Gemma4SharedEngine.ensurePreferredEngine(resolveRouterCandidates(), nativeLibraryDir, cacheDir) ?: return@runExclusive false
                synchronized(lock) {
                    if (closed) return@runExclusive false
                    if (standbySlot.matches(file.absolutePath, sys)) return@runExclusive true
                    // Keep only one resident conversation at a time after a goal finishes.
                    closeActiveConversationLocked()
                    val started = SystemClock.elapsedRealtime()
                    val conv = e.createConversation(
                        ConversationConfig(
                            systemInstruction = Contents.of(Content.Text(sys)),
                            prefillPrefaceOnInit = true,
                            enableResponseFormat = true,
                            maxOutputToken = 160,
                            thinkingConfig = ThinkingConfig(enableThinking = false),
                            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                        )
                    )
                    standbySlot.store(file.absolutePath, sys, conv)?.let { runCatching { it.close() } }
                    android.util.Log.i(
                        "PixelDriveRouter",
                        "Standby NPU conversation pre-warmed in ${SystemClock.elapsedRealtime() - started} ms",
                    )
                    true
                }
            }
        } catch (e: Throwable) {
            android.util.Log.w("PixelDriveRouter", "Standby NPU conversation pre-warm failed: ${e.javaClass.simpleName}: ${e.message}")
            false
        } finally {
            AgentModels.residency.release(ModelSlot.NPU_AGENT)
        }
    }

    /**
     * Warms the shared Gemma 4 E2B NPU engine in the background so the first
     * complex command does not pay the model init cost. Uses the single
     * [ModelSlot.NPU_AGENT] residency slot and bus lock as [agentStep].
     */
    fun warmAgentEngine(): Boolean {
        if (closed) return false
        val file = resolvePreferredRouterModel() ?: return false
        if (!AgentModels.initialized) return false
        if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return false
        val loaded = try {
            AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                if (closed) return@runExclusive false
                if (Gemma4SharedEngine.isLoaded(file)) return@runExclusive true
                val started = SystemClock.elapsedRealtime()
                // Always call ensureEngine OUTSIDE TpuRouter.lock to avoid AB-BA deadlock.
                val engine = Gemma4SharedEngine.ensurePreferredEngine(resolveRouterCandidates(), nativeLibraryDir, cacheDir)
                if (engine == null) {
                    synchronized(lock) { lastError = Gemma4SharedEngine.lastError }
                    return@runExclusive false
                }
                android.util.Log.i(
                    "PixelDriveRouter",
                    "Gemma 4 E2B NPU pre-warm ready ${Gemma4SharedEngine.summary()} elapsedMs=${SystemClock.elapsedRealtime() - started}",
                )
                true
            }
        } catch (e: Throwable) {
            synchronized(lock) { lastError = "${e.javaClass.simpleName}: ${e.message}" }
            android.util.Log.w("PixelDriveRouter", "Gemma 4 E2B NPU pre-warm failed: ${e.javaClass.simpleName}: ${e.message}")
            false
        } finally {
            AgentModels.residency.release(ModelSlot.NPU_AGENT)
        }
        if (loaded) warmStandbyConversation()
        return loaded
    }

    /** Warms EmbeddingGemma on NPU in the background so semantic switch fast paths run warm. */
    fun warmEmbeddingEngine(): Boolean {
        if (closed || semanticEmbedder == null) return false
        return runCatching {
            val vec = embedder.embed("dark mode")
            vec.isNotEmpty()
        }.getOrDefault(false)
    }

    /** Releases this router's conversation; the shared engine stays owned by residency. */
    fun releaseRouterEngine() = synchronized(lock) { releaseRouterEngineLocked() }

    /** Releases both native engines owned by this router. */
    fun releaseNative() {
        synchronized(lock) { releaseRouterEngineLocked() }
        semanticEmbedder?.releaseNative()
    }

    override fun close() {
        closed = true
        Gemma4SharedEngine.unregisterBeforeRelease(this)
        releaseNative()
        AgentModels.nativeHooks.unbind(ModelSlot.NPU_AGENT, this)
        AgentModels.nativeHooks.unbind(ModelSlot.EMBEDDING_GEMMA, this)
    }

    fun lastError(): String? = lastError

    companion object {
        private const val MAX_UNCACHED_EMBEDDINGS = 4
        private val whitespaceRegex = Regex("\\s+")

        /**
         * Ensures key affordances (edit, switch, search, send, delete, camera controls)
         * from [allNodes] stay inside [top] (up to [limit]) by replacing lowest-ranked
         * non-key entries from the tail. Shared by the native fast path and JVM tests.
         */
        internal fun retainKeyAffordances(
            top: MutableList<PickNode>,
            allNodes: List<PickNode>,
            limit: Int,
        ) {
            if (limit <= 0) return
            for (node in allNodes) {
                if (!SemanticShortlist.isKeyAffordance(node) || top.any { it.index == node.index }) continue
                if (top.size < limit) {
                    top.add(node)
                } else {
                    val drop = top.indexOfLast { !SemanticShortlist.isKeyAffordance(it) }
                    if (drop >= 0) top[drop] = node
                }
            }
        }

        private const val DISTILL_SCHEMA = """{"type":"object","properties":{"canonical_intent":{"type":"string"},"intent_templates":{"type":"array","items":{"type":"string"}},"param_schema":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"type":{"type":"string"},"required":{"type":"boolean"},"default":{"type":"string"},"description":{"type":"string"}},"required":["name","type"]}}}}"""

        fun distillResponseFormat(): ResponseFormat = ResponseFormat.json(DISTILL_SCHEMA)
    }
}
