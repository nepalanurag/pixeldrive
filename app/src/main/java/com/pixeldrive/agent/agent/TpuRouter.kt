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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

/** One action returned by the Gemma 4 E2B NPU screen-control agent. */
sealed interface RouterPick {
    data class Tap(val index: Int, val label: String? = null) : RouterPick
    data class Type(val index: Int?, val text: String) : RouterPick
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
)

/** Live phone context sent to Gemma 4 E2B so it avoids focused fields and keyboard-covered controls. */
data class PhoneState(
    val foregroundPackage: String? = null,
    val keyboardVisible: Boolean = false,
    val focusedElement: String? = null,
)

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
    const val SWITCH_SETTLE_INITIAL_MS = 240L
    const val SWITCH_SETTLE_POLL_MS = 120L
    const val SWITCH_SETTLE_MAX_MS = 950L
    const val SWITCH_SETTLE_STABLE_POLLS = 2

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
    const val WARM_DELTA_HISTORY_LINES = 2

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
        val m = Regex("(?i)^(?:open|launch|start)\\s+(?:the\\s+)?(?:app\\s+)?(.+?)\\s+(?:and|then|after\\s+that)\\s+(.+)$")
            .matchEntire(g) ?: return null
        val app = m.groupValues[1].trim().trim('"', '\'')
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
        "refresh", "reload", "retry", "stop", "cancel", "close", "mute", "unmute", "flashlight", "torch",
        "record", "shutter", "flip", "search", "delete", "send", "share", "reply",
    )

    /**
     * Matches the prompt rule: a single word that is not on screen or an installed app
     * name is unclear (for example "Slip"), so the agent should ask instead of tapping.
     */
    fun isUnclearSingleWord(goal: String, nodes: List<PickNode>, installedApps: List<String>): Boolean {
        val g = goal.trim().lowercase().trim('.', '!', '?', ',', ':', ';', '"', '\'')
        if (g.isEmpty() || g.any { it.isWhitespace() } || g.length < 2 || g.none { it.isLetter() }) return false
        if (g in singleWordCommands) return false
        val labels = buildList {
            nodes.forEach { n -> add(n.label); n.context?.let { add(it) } }
            addAll(installedApps)
        }
        return labels.none { it.contains(g, ignoreCase = true) }
    }

    /** True for the tap-like visual actions that can satisfy a visual step. */
    fun isTapLikeAction(action: AgentAction): Boolean =
        action is AgentAction.Tap || action is AgentAction.DoubleTap || action is AgentAction.LongPress

    fun systemPrompt(): String = buildString {
        append("Android screen agent. Reply with one JSON object only.\n")
        append("Given Goal, App, Keyboard/Focused, Elements, and History, pick ONE action:\n")
        append("{\"index\":3,\"label\":\"<exact label>\",\"action\":\"tap\"} {\"text\":\"<words>\",\"action\":\"type\"} (index focuses) {\"direction\":\"down\",\"action\":\"scroll\"} {\"app\":\"<app>\",\"action\":\"open_app\"} {\"action\":\"back\"} {\"action\":\"home\"} {\"action\":\"look\"} {\"text\":\"Done\",\"action\":\"done\"} {\"text\":\"What do you mean?\",\"action\":\"ask\"} {\"text\":\"Paris\",\"action\":\"answer\"}\n")
        append("Decide in this order: (1) if the current screen already satisfies Goal (toggle in requested state; chat open with compose box ready), reply {\"text\":\"Done\",\"action\":\"done\"} without tapping; for a stateless toggle goal like \"toggle dark mode\", if History shows the target switch already flipped (switch off->on or switch on->off), the goal is satisfied: reply {\"text\":\"Done\",\"action\":\"done\"} immediately and never tap that switch again. (2) if Goal is unclear, misheard, or a single word that is not an exact Element label or app name, reply {\"text\":\"What do you mean?\",\"action\":\"ask\"} and do not tap random controls. (3) if Goal refers to an unnamed visual item like \"that video\" or \"this photo\" and Elements do not show it, choose {\"action\":\"look\"} (not open_app or tap) to see the screenshot. (4) otherwise act with tap, type, scroll, open_app, back, or home: tap uses an Elements index and exact label, type needs text, scroll needs direction, open_app needs app. look sees the screenshot when Elements are empty, unlabeled, or the target is visual (videos, photos, icons, feed cards, menus). ask when Goal lacks info (what message to send) or is impossible; when in doubt, choose ask. Never guess random buttons. answer for direct questions. History: never repeat an action marked screen unchanged. Never invent an index. Example tap: {\"index\":10,\"label\":\"Display & touch\",\"action\":\"tap\"}. Unclear Goal \"blorp\" -> {\"text\":\"What do you mean?\",\"action\":\"ask\"}.")
    }

    private fun appendPhoneState(sb: StringBuilder, effectiveForeground: String?, state: PhoneState) {
        sb.append("App: ")
        if (effectiveForeground.isNullOrBlank()) sb.append("none\n") else sb.append(effectiveForeground).append('\n')
        sb.append("Keyboard: ").append(if (state.keyboardVisible) "visible" else "hidden").append('\n')
        val focused = state.focusedElement?.replace(Regex("\\s+"), " ")?.trim()?.take(60)
            ?.takeIf { it.isNotEmpty() } ?: "none"
        sb.append("Focused: ").append(focused).append('\n')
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
                tags.add(n.kind.ifBlank { "tap" })
                if (n.kind == "switch" && n.checked != null) tags.add("checked=${n.checked}")
                if (n.selected != null) tags.add("selected=${n.selected}")
                val label = n.label.replace(Regex("\\s+"), " ").trim().take(70)
                sb.append("${n.index}: $label [${tags.joinToString(", ")}]")
                val context = n.context?.replace(Regex("\\s+"), " ")?.trim()?.take(60)
                if (!context.isNullOrEmpty()) sb.append(" (in: $context)")
                sb.append('\n')
            }
        }
    }

    private fun appendHistory(sb: StringBuilder, history: List<String>, limit: Int) {
        sb.append("History:\n")
        val recent = history.takeLast(limit)
        if (recent.isEmpty()) sb.append("none\n")
        else recent.forEach { sb.append(it.replace(Regex("\\s+"), " ").trim().take(180)).append('\n') }
    }

    /** Full state for a fresh conversation: Goal, phone state, recent turns, Elements, and full History. */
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
        appendPhoneState(this, effectiveForeground, state)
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
        appendHistory(this, history, MAX_HISTORY_LINES)
    }

    /** Compact warm-turn update: only current App/Keyboard/Focused, Elements, and the last 2 History lines. */
    fun deltaPrompt(
        foregroundPackage: String?,
        nodes: List<PickNode>,
        history: List<String>,
        phoneState: PhoneState? = null,
    ): String = buildString {
        val state = phoneState ?: PhoneState(foregroundPackage = foregroundPackage)
        val effectiveForeground = state.foregroundPackage?.takeIf { it.isNotBlank() } ?: foregroundPackage
        appendPhoneState(this, effectiveForeground, state)
        appendElements(this, nodes)
        appendHistory(this, history, WARM_DELTA_HISTORY_LINES)
    }

    /** Warm reuse sends the compact delta; a fresh conversation always gets the full prompt. */
    fun turnPrompt(useWarmReuse: Boolean, fullPrompt: String, deltaPrompt: String?): String =
        if (useWarmReuse && deltaPrompt != null) deltaPrompt else fullPrompt

    fun parse(raw: String?): RouterPick {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty()) return RouterPick.Look
        val start = trimmed.indexOf('{')
        if (start < 0) return RouterPick.Look
        val end = trimmed.lastIndexOf('}')
        // A cut-off JSON object is a failed step, not a request for a screenshot.
        if (end <= start) return RouterPick.Invalid("malformed JSON")
        val o = runCatching { JSONObject(trimmed.substring(start, end + 1)) }.getOrNull()
            ?: return RouterPick.Invalid("malformed JSON")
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
            return when (action) {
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
                    if (text.isNotEmpty() && text.length <= 1024) RouterPick.Type(index, text)
                    else RouterPick.Invalid("type needs text")
                }
                "scroll", "swipe" -> {
                    val rawDir = o.optString("direction", o.optString("scroll", "")).lowercase()
                    val direction = rawDir.takeIf { it in setOf("up", "down", "left", "right") }
                        ?: Regex("\\b(up|down|left|right)\\b").find(actionRaw)?.groupValues?.get(1)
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
        }
        // Legacy picker JSON is accepted for compatibility with older prompts.
        if (o.has("tap")) {
            val index = o.optInt("tap", -1)
            return if (index in 1..80) RouterPick.Tap(index) else RouterPick.Look
        }
        if (o.has("type")) {
            val index = o.optInt("type", -1).takeIf { it in 1..80 }
            val text = o.optString("text", "").trim()
            return if (text.isNotEmpty() && text.length <= 1024) RouterPick.Type(index, text) else RouterPick.Look
        }
        if (o.has("scroll")) {
            val direction = o.optString("scroll", "").lowercase()
            return if (direction in setOf("up", "down", "left", "right")) RouterPick.Scroll(direction)
            else RouterPick.Look
        }
        if (o.has("open_app")) {
            val app = o.optString("open_app", "").trim()
            return if (app.isNotEmpty() && app.length <= 64) RouterPick.OpenApp(app) else RouterPick.Look
        }
        if (o.has("escalate_vision") || o.has("escalate")) return RouterPick.Look
        if (o.has("answer")) {
            val text = o.optString("answer", "").trim()
            return if (text.isNotEmpty() && text.length <= 4096) RouterPick.Answer(text) else RouterPick.Look
        }
        if (o.optBoolean("done", false)) return RouterPick.Done()
        return RouterPick.Look
    }

    /** One unified schema for every step: only `action` is required. */
    fun responseFormat(): ResponseFormat = ResponseFormat.json(SCHEMA)

    private const val SCHEMA = """{"type":"object","properties":{"index":{"type":"integer"},"label":{"type":"string"},"text":{"type":"string"},"direction":{"type":"string","enum":["up","down","left","right"]},"app":{"type":"string"},"action":{"type":"string","enum":["tap","type","scroll","open_app","back","home","look","done","ask","answer"]}},"required":["action"],"additionalProperties":false}"""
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
    private val warmTracker = WarmConversationTracker()
    @Volatile var lastWarmReuse: Boolean = false
        private set
    @Volatile var lastWarmFallbackFresh: Boolean = false
        private set
    @Volatile var lastPromptChars: Int = 0
        private set
    private var lastError: String? = null

    private val nodeEmbeddingCache = object : LinkedHashMap<String, FloatArray>(256, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?): Boolean = size > 384
    }

    /** True when the Gemma 4 E2B Tensor G6 multimodal bundle is installed. */
    val hasRouterModel: Boolean get() = resolveModel(ModelPaths.ROUTER) != null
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

    private fun embedCached(text: String): FloatArray {
        val key = text.lowercase().replace(Regex("\\s+"), " ").trim()
        if (key.isEmpty()) return FloatArray(0)
        synchronized(nodeEmbeddingCache) { nodeEmbeddingCache[key]?.let { return it } }
        val vec = runCatching { embedder.embed(key) }.getOrDefault(FloatArray(0))
        synchronized(nodeEmbeddingCache) { nodeEmbeddingCache[key] = vec }
        return vec
    }

    /** Fast spatial shortlist; screens with <= SHORTLIST_SIZE nodes skip embeddings. */
    fun shortlist(goal: String, nodes: List<PickNode>, limit: Int = NpuAgentPrompt.SHORTLIST_SIZE): List<PickNode> {
        val budget = EmbeddingBudget(MAX_UNCACHED_EMBEDDINGS)
        val embed: (String) -> FloatArray = { text ->
            val key = text.lowercase().replace(Regex("\\s+"), " ").trim()
            val cached = if (key.isEmpty()) null else synchronized(nodeEmbeddingCache) { nodeEmbeddingCache[key] }
            when {
                cached != null -> cached
                budget.tryTake() -> embedCached(text)
                else -> FloatArray(0)
            }
        }
        return SemanticShortlist.shortlist(goal, nodes, embed, limit)
    }

    /**
     * Run one Gemma 4 E2B NPU screen-agent step. The model sees the goal, app,
     * phone state, shortlisted accessibility elements, and step history; it
     * returns one JSON action from the unified protocol. The shared engine and
     * warm KV prefix stay on the Tensor NPU across steps of the same goal.
     */
    suspend fun agentStep(
        goal: String,
        foregroundPackage: String?,
        nodes: List<PickNode>,
        history: List<String>,
        installedApps: List<String> = emptyList(),
        recentTurns: List<RecentTurn> = emptyList(),
        phoneState: PhoneState? = null,
    ): RouterPick? {
        val file = resolveModel(ModelPaths.ROUTER) ?: return null
        return withContext(Dispatchers.IO) {
            if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return@withContext null
            try {
                AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                    val started = SystemClock.elapsedRealtime()
                    val shortlistStarted = SystemClock.elapsedRealtime()
                    val shortlist = if (NpuAgentPrompt.isInformationalQuestion(goal)) emptyList() else shortlist(goal, nodes)
                    val shortlistMs = SystemClock.elapsedRealtime() - shortlistStarted
                    val state = PhoneState(
                        foregroundPackage = foregroundPackage,
                        keyboardVisible = phoneState?.keyboardVisible == true,
                        focusedElement = phoneState?.focusedElement,
                    )
                    val prompt = NpuAgentPrompt.prompt(
                        goal, foregroundPackage, shortlist, history, installedApps, recentTurns, state,
                    )
                    val deltaPrompt = NpuAgentPrompt.deltaPrompt(foregroundPackage, shortlist, history, state)
                    val stepNumber = history.size + 1
                    val npuStarted = SystemClock.elapsedRealtime()
                    val raw = generate(
                        file,
                        prompt,
                        NpuAgentPrompt.responseFormat(),
                        maxOutputTokens = 160,
                        systemPrompt = NpuAgentPrompt.systemPrompt(),
                        continueConversation = true,
                        conversationKey = goal.trim().replace(Regex("\\s+"), " ").lowercase(),
                        stepNumber = stepNumber,
                        deltaPrompt = deltaPrompt,
                    )
                    val npuMs = SystemClock.elapsedRealtime() - npuStarted
                    if (raw != null) lastError = null
                    if (raw == null) {
                        android.util.Log.i(
                            "PixelDriveRouter",
                            "NPU step=$stepNumber shortlistMs=$shortlistMs npuMs=$npuMs in ${SystemClock.elapsedRealtime() - started} ms nodes=${nodes.size} shortlist=${shortlist.size} foreground=$foregroundPackage promptChars=$lastPromptChars warmReuse=${lastWarmReuse} warmFallbackFresh=${lastWarmFallbackFresh} action=null",
                        )
                        return@runExclusive null
                    }
                    val parsed = NpuAgentPrompt.parse(raw)
                    if ((parsed as? RouterPick.Invalid)?.reason == "malformed JSON") {
                        // Cut-off JSON is a generation error: drop the warm context before the retry.
                        synchronized(lock) {
                            closeActiveConversationLocked()
                            warmTracker.onError()
                        }
                    }
                    android.util.Log.i(
                        "PixelDriveRouter",
                        "NPU step=$stepNumber shortlistMs=$shortlistMs npuMs=$npuMs in ${SystemClock.elapsedRealtime() - started} ms nodes=${nodes.size} shortlist=${shortlist.size} foreground=$foregroundPackage promptChars=$lastPromptChars warmReuse=${lastWarmReuse} warmFallbackFresh=${lastWarmFallbackFresh} action=$parsed raw=${raw.replace('\n', ' ').take(160)}",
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
        val file = resolveModel(ModelPaths.ROUTER) ?: return null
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
    ): String? = synchronized(lock) {
        lastWarmReuse = false
        lastWarmFallbackFresh = false
        lastPromptChars = 0
        try {
            val e = Gemma4SharedEngine.ensureEngine(file, nativeLibraryDir, cacheDir)
            if (e == null) {
                closeActiveConversationLocked()
                warmTracker.onResetRequested("engine_unavailable")
                lastError = Gemma4SharedEngine.lastError ?: "Gemma 4 E2B engine unavailable"
                android.util.Log.w(
                    "PixelDriveRouter",
                    "Gemma 4 E2B NPU engine unavailable: ${Gemma4SharedEngine.summary()} error=$lastError",
                )
                return null
            }
            val warm = continueConversation && conversationKey != null
            var reuse = false
            if (warm) {
                val decision = warmTracker.decide(conversationKey!!, stepNumber)
                reuse = decision.reuse && activeConversation != null &&
                    activeConversationPath == file.absolutePath && activeConversationSystem == systemPrompt
                if (!reuse) {
                    if (decision.reuse) warmTracker.onResetRequested("stale_conversation")
                    closeActiveConversationLocked()
                }
            } else {
                closeActiveConversationLocked()
                warmTracker.onResetRequested("ephemeral")
            }
            if (reuse) {
                try {
                    val turn = NpuAgentPrompt.turnPrompt(useWarmReuse = true, fullPrompt = prompt, deltaPrompt = deltaPrompt)
                    lastPromptChars = turn.length
                    val text = sendConversationLocked(activeConversation!!, turn, responseFormat)
                    lastWarmReuse = true
                    warmTracker.markReused()
                    return text
                } catch (e: Throwable) {
                    closeActiveConversationLocked()
                    warmTracker.onReuseFailure()
                    lastError = "${e.javaClass.simpleName}: ${e.message}"
                    android.util.Log.w(
                        "PixelDriveRouter",
                        "Gemma 4 E2B warm conversation reuse failed; retrying fresh conversation: ${e.javaClass.simpleName}: ${e.message}",
                        e,
                    )
                    lastWarmFallbackFresh = true
                }
            }
            val conversation = e.createConversation(
                ConversationConfig(
                    systemInstruction = systemPrompt?.let { Contents.of(Content.Text(it)) },
                    enableResponseFormat = responseFormat != null,
                    maxOutputToken = maxOutputTokens,
                    // Gemma 4 E2B can emit thinking; disable it for fast screen actions.
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                    samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                )
            )
            val ephemeral = !warm
            if (warm) {
                activeConversation = conversation
                activeConversationPath = file.absolutePath
                activeConversationSystem = systemPrompt
                warmTracker.markConversation(conversationKey!!)
            }
            // Fresh conversation (first step or warm fallback) always gets the full prompt.
            val turn = NpuAgentPrompt.turnPrompt(useWarmReuse = false, fullPrompt = prompt, deltaPrompt = deltaPrompt)
            lastPromptChars = turn.length
            try {
                return sendConversationLocked(conversation, turn, responseFormat)
            } finally {
                if (ephemeral) runCatching { conversation.close() }
            }
        } catch (e: Throwable) {
            closeActiveConversationLocked()
            warmTracker.onError()
            lastError = "${e.javaClass.simpleName}: ${e.message}"
            android.util.Log.w(
                "PixelDriveRouter",
                "Gemma 4 E2B NPU generate failed; warm conversation reset: ${e.javaClass.simpleName}: ${e.message}",
                e,
            )
            null
        }
    }

    private fun sendConversationLocked(
        conversation: Conversation,
        prompt: String,
        responseFormat: ResponseFormat?,
    ): String {
        val message = if (responseFormat != null) {
            conversation.sendMessage(prompt, responseFormat = responseFormat)
        } else conversation.sendMessage(prompt)
        return message.contents.contents
            .filterIsInstance<Content.Text>()
            .joinToString("") { it.text }
            .trim()
    }

    private fun closeActiveConversationLocked() {
        val old = activeConversation
        activeConversation = null
        activeConversationPath = null
        activeConversationSystem = null
        if (old != null) runCatching { old.close() }
    }

    /** Drop the multi-step Gemma 4 E2B conversation; call at the start of each new goal. */
    fun resetAgentConversation() = synchronized(lock) {
        closeActiveConversationLocked()
        warmTracker.onResetRequested("new_goal")
    }

    /** Conversation-only cleanup: [Gemma4SharedEngine] and residency own engine lifetime. */
    private fun releaseRouterEngineLocked() {
        closeActiveConversationLocked()
        warmTracker.onResetRequested("engine_release")
    }

    /**
     * Warms the shared Gemma 4 E2B NPU engine in the background so the first
     * complex command does not pay the model init cost. Uses the single
     * [ModelSlot.NPU_AGENT] residency slot and bus lock as [agentStep].
     */
    fun warmAgentEngine(): Boolean {
        if (closed) return false
        val file = resolveModel(ModelPaths.ROUTER) ?: return false
        if (!AgentModels.initialized) return false
        if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return false
        return try {
            AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                synchronized(lock) {
                    if (closed) return@runExclusive false
                    if (Gemma4SharedEngine.isLoaded(file)) return@runExclusive true
                    val started = SystemClock.elapsedRealtime()
                    Gemma4SharedEngine.ensureEngine(file, nativeLibraryDir, cacheDir) ?: run {
                        lastError = Gemma4SharedEngine.lastError
                        return@runExclusive false
                    }
                    android.util.Log.i(
                        "PixelDriveRouter",
                        "Gemma 4 E2B NPU pre-warm ready ${Gemma4SharedEngine.summary()} elapsedMs=${SystemClock.elapsedRealtime() - started}",
                    )
                    true
                }
            }
        } catch (e: Throwable) {
            lastError = "${e.javaClass.simpleName}: ${e.message}"
            android.util.Log.w("PixelDriveRouter", "Gemma 4 E2B NPU pre-warm failed: ${e.javaClass.simpleName}: ${e.message}")
            false
        } finally {
            AgentModels.residency.release(ModelSlot.NPU_AGENT)
        }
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
        releaseNative()
        AgentModels.nativeHooks.unbind(ModelSlot.NPU_AGENT, this)
        AgentModels.nativeHooks.unbind(ModelSlot.EMBEDDING_GEMMA, this)
    }

    fun lastError(): String? = lastError

    companion object {
        private const val MAX_UNCACHED_EMBEDDINGS = 4

        private const val DISTILL_SCHEMA = """{"type":"object","properties":{"canonical_intent":{"type":"string"},"intent_templates":{"type":"array","items":{"type":"string"}},"param_schema":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"type":{"type":"string"},"required":{"type":"boolean"},"default":{"type":"string"},"description":{"type":"string"}},"required":["name","type"]}}}}"""

        fun distillResponseFormat(): ResponseFormat = ResponseFormat.json(DISTILL_SCHEMA)
    }
}
