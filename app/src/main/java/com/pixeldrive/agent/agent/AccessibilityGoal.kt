package com.pixeldrive.agent.agent

/** Zero-AI accessibility intents matched directly against the visible accessibility tree. */
enum class CameraAction { TOGGLE, FLIP_FRONT, FLIP_BACK, SHUTTER, START_RECORDING, STOP_RECORDING, DELETE_LAST_PHOTO }

sealed interface AccessibilityGoal {
    data class Tap(val label: String, val preferSwitch: Boolean = false, val desiredOn: Boolean? = null) : AccessibilityGoal
    data class Scroll(val direction: String) : AccessibilityGoal
    data object Refresh : AccessibilityGoal
    data object ShowLastPhoto : AccessibilityGoal
    data class TypeText(val text: String) : AccessibilityGoal
    data object ClearField : AccessibilityGoal
    data class Search(val text: String) : AccessibilityGoal
    data class Camera(val action: CameraAction) : AccessibilityGoal
    data class CameraSequence(val actions: List<CameraAction>) : AccessibilityGoal
    data object Next : AccessibilityGoal
    data object Previous : AccessibilityGoal
    data object FirstItem : AccessibilityGoal
    data class OpenPost(val author: String? = null) : AccessibilityGoal
    data class FeedAction(val verb: String, val author: String? = null) : AccessibilityGoal
}

/** Deterministic parser for natural camera commands. */
object CameraCommandParser {
    private val flipFront = Regex(
        """^(?:flip|switch|change|turn)\s+(?:the\s+)?camera\s+(?:to\s+)?(?:the\s+)?(?:front|selfie)(?:\s+camera)?$|""" +
            """^(?:switch|flip)\s+(?:to\s+)?(?:the\s+)?(?:front|selfie)(?:\s+camera)?$|""" +
            """^(?:use|open)\s+(?:the\s+)?(?:front|selfie)\s+camera$""", RegexOption.IGNORE_CASE
    )
    private val flipBack = Regex(
        """^(?:flip|switch|change|turn)\s+(?:the\s+)?camera\s+(?:to\s+)?(?:the\s+)?(?:back|rear)(?:\s+camera)?$|""" +
            """^(?:switch|flip)\s+(?:to\s+)?(?:the\s+)?(?:back|rear)(?:\s+camera)?$|""" +
            """^(?:use|open)\s+(?:the\s+)?(?:back|rear)\s+camera$""", RegexOption.IGNORE_CASE
    )
    private val toggle = Regex(
        """^(?:flip|switch|toggle|swap|turn)\s+(?:the\s+)?(?:camera|it)(?:\s+around)?$|""" +
            """^(?:flip|switch|swap|turn)\s+around$|""" +
            """^flip\s+(?:the\s+)?(?:front|rear)\s+camera$|""" +
            """^switch\s+(?:the\s+)?camera$""", RegexOption.IGNORE_CASE
    )
    private val shutter = Regex(
        """^(?:click|take|capture|shoot|snap)\s+(?:a\s+|the\s+)?(?:picture|photo|pic|shot|image|snap)$|""" +
            """^(?:click|take|capture)\s+(?:a\s+)?(?:photo|picture|pic)$|""" +
            """^(?:take|capture)\s+(?:the\s+)?photo$|""" +
            """^(?:snap\s+it|take\s+the\s+shot|press\s+(?:the\s+)?shutter|shutter)$""", RegexOption.IGNORE_CASE
    )
    private val startRecording = Regex(
        """^(?:start|begin)\s+(?:a\s+)?(?:video\s+)?record(?:ing)?$|""" +
            """^record\s+(?:a\s+)?video$|^start\s+video\s+recording$""", RegexOption.IGNORE_CASE
    )
    private val stopRecording = Regex(
        """^(?:stop|end|finish)\s+(?:the\s+)?(?:video\s+)?record(?:ing)?$|""" +
            """^stop\s+video\s+recording$""", RegexOption.IGNORE_CASE
    )

    private val openCameraPrefix = Regex(
        """^(?:(?:open|launch|start)\s+(?:the\s+)?camera(?:\s+app)?(?:\s+(?:and\s+then|and|then))?\s+|camera\s+(?:and\s+then\s+|and\s+|then\s+)?)(?=\S)""",
        RegexOption.IGNORE_CASE,
    )

    private fun matchSingleAction(text: String): CameraAction? = when {
        flipFront.matches(text) -> CameraAction.FLIP_FRONT
        flipBack.matches(text) -> CameraAction.FLIP_BACK
        toggle.matches(text) -> CameraAction.TOGGLE
        shutter.matches(text) -> CameraAction.SHUTTER
        startRecording.matches(text) -> CameraAction.START_RECORDING
        stopRecording.matches(text) -> CameraAction.STOP_RECORDING
        else -> null
    }

    fun parse(raw: String): CameraAction? {
        val text = CommandParser.normalize(raw)
        if (text.isEmpty()) return null
        matchSingleAction(text)?.let { return it }
        val rest = openCameraPrefix.replaceFirst(text, "").trim()
        if (rest.isNotEmpty() && rest != text) {
            return matchSingleAction(rest)
        }
        return null
    }

    private data class SequencePattern(val regex: Regex, val actions: List<CameraAction>)
    private data class SequenceHit(val start: Int, val end: Int, val actions: List<CameraAction>)

    private val deleteLastPhoto = Regex(
        """\b(?:(?:delete|remove|trash|erase|discard)\s+(?:(?:the|that|this)\s+)?(?:photo|picture|pic|image|shot)\b(?:(?:\s+(?:that|which))?\s*(?:(?:it|you|i)\s+)?(?:just\s+)?(?:took|clicked|captured))?|(?:delete|remove|trash)\s+(?:it|that|that one|this one)|move\s+(?:it|that|this)\s+to\s+trash)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val sequencePatterns = listOf(
        SequencePattern(deleteLastPhoto, listOf(CameraAction.DELETE_LAST_PHOTO)),
        SequencePattern(
            Regex("""\btake\s+(?:a\s+)?selfie\b""", RegexOption.IGNORE_CASE),
            listOf(CameraAction.FLIP_FRONT, CameraAction.SHUTTER),
        ),
        SequencePattern(
            Regex(
                """\b(?:(?:flip|switch|change|turn)\s+(?:the\s+)?camera\s+(?:to\s+)?(?:the\s+)?(?:front|selfie)(?:\s+camera)?|(?:flip|switch)\s+(?:to\s+)?(?:the\s+)?(?:front|selfie)(?:\s+camera)?|(?:use|open)\s+(?:the\s+)?(?:front|selfie)\s+camera)\b""",
                RegexOption.IGNORE_CASE,
            ),
            listOf(CameraAction.FLIP_FRONT),
        ),
        SequencePattern(
            Regex(
                """\b(?:(?:flip|switch|change|turn)\s+(?:the\s+)?camera\s+(?:to\s+)?(?:the\s+)?(?:back|rear)(?:\s+camera)?|(?:flip|switch)\s+(?:to\s+)?(?:the\s+)?(?:back|rear)(?:\s+camera)?|(?:use|open)\s+(?:the\s+)?(?:back|rear)\s+camera)\b""",
                RegexOption.IGNORE_CASE,
            ),
            listOf(CameraAction.FLIP_BACK),
        ),
        SequencePattern(
            Regex(
                """\b(?:(?:flip|switch|toggle|swap|turn)\s+(?:the\s+)?(?:camera|it)(?:\s+around)?|(?:flip|switch|swap|turn)\s+around|flip\s+(?:the\s+)?(?:front|rear)\s+camera|switch\s+(?:the\s+)?camera)\b""",
                RegexOption.IGNORE_CASE,
            ),
            listOf(CameraAction.TOGGLE),
        ),
        SequencePattern(
            Regex(
                """\b(?:(?:click|take|capture|shoot|snap)\s+(?:a\s+|the\s+)?(?:picture|photo|pic|shot|image|snap)|snap\s+it|take\s+the\s+shot|press\s+(?:the\s+)?shutter|shutter)\b""",
                RegexOption.IGNORE_CASE,
            ),
            listOf(CameraAction.SHUTTER),
        ),
    )

    /**
     * Parses a multi-step camera workflow such as "flip to selfie click picture
     * and then delete the photo that it just took". Returns actions in spoken order,
     * or null unless the whole phrase is only camera/delete steps and connectors.
     */
    fun parseSequence(raw: String): List<CameraAction>? {
        val rawNorm = raw.lowercase()
            .replace(Regex("""[!?,.;:]+"""), " ")
            .replace(Regex("""\s+"""), " ")
            .trim()
        val stripped = openCameraPrefix.replaceFirst(rawNorm, "").trim()
        val text = if (stripped.isNotEmpty()) stripped else rawNorm
        if (text.isEmpty() || text.length > 220) return null
        val hits = mutableListOf<SequenceHit>()
        for (pattern in sequencePatterns) {
            pattern.regex.findAll(text).forEach { match ->
                if (match.value.isNotBlank()) {
                    hits.add(SequenceHit(match.range.first, match.range.last, pattern.actions))
                }
            }
        }
        if (hits.isEmpty()) return null
        val selected = mutableListOf<SequenceHit>()
        for (hit in hits.sortedWith(compareBy<SequenceHit> { it.start }.thenByDescending { it.end - it.start })) {
            if (selected.none { it.start <= hit.end && hit.start <= it.end }) selected.add(hit)
        }
        val ordered = selected.sortedBy { it.start }
        val actions = ordered.flatMap { it.actions }
        if (actions.size < 2) return null
        val leftover = StringBuilder(text)
        for (hit in ordered.sortedByDescending { it.start }) {
            leftover.replace(hit.start, hit.end + 1, " ")
        }
        val fillers = setOf("and", "then", "after", "that", "please", "now", "also", "finally", "next", "just")
        val remaining = leftover.toString().trim().split(Regex("""\s+""")).filter { it.isNotBlank() }
        if (remaining.any { it !in fillers }) return null
        return actions
    }
}

object AccessibilityGoalParser {
    private val scroll = Regex(
        """^(?:scroll|swipe)\s+(up|down|left|right)(?:\s+(?:a\s+bit|slightly|the\s+(?:screen|page)|this\s+(?:screen|page)))?$""",
        RegexOption.IGNORE_CASE,
    )
    private val bareScroll = Regex(
        """^(?:keep\s+)?scroll(?:ing)?(?:\s+more)?$""",
        RegexOption.IGNORE_CASE,
    )
    private val clearField = Regex(
        """^(?:clear|erase|empty)\s+(?:the\s+|that\s+|this\s+|my\s+)?(?:text|field|text\s+box|input|message)(?:\s+box)?$""",
        RegexOption.IGNORE_CASE,
    )
    private val refresh = Regex(
        """^(?:(?:refresh|reload)(?:\s+(?:the\s+|this\s+|my\s+)?(?:feed|page|screen|timeline|app))?|pull\s+(?:down\s+)?to\s+refresh)$""",
        RegexOption.IGNORE_CASE,
    )
    private val showLastPhoto = Regex(
        """^(?:show|open|view|see)\s+(?:me\s+)?(?:the\s+|that\s+|my\s+|last\s+)?(?:picture|photo|pic|image|shot)(?:\s+(?:that\s+|which\s+)?(?:we|i|you)\s+(?:just\s+)?(?:took|clicked|captured|snapped)|\s+(?:just\s+)?taken)?$""",
        RegexOption.IGNORE_CASE,
    )
    private val nextItem = Regex(
        """^(?:(?:scroll|swipe|go|move|jump)\s+(?:to\s+)?(?:the\s+)?next(?:\s+(?:one|item|page|photo|picture|video|clip|reel|short))?|(?:show|open|play)\s+(?:me\s+)?(?:the\s+)?next(?:\s+(?:one|item|page|photo|picture|video|clip|reel|short))?|skip(?:\s+(?:to\s+)?(?:the\s+)?(?:next\s+)?(?:this\s+|the\s+)?(?:video|clip|reel|short|one|item))?|next(?:\s+(?:one|item|page|photo|picture|video|clip|reel|short))?)$""",
        RegexOption.IGNORE_CASE,
    )
    private val prevItem = Regex(
        """^(?:(?:scroll|swipe|go|move|jump)\s+(?:back\s+)?(?:to\s+)?(?:the\s+)?(?:previous|prev|last)(?:\s+(?:one|item|page|photo|picture|video|clip|reel|short))?|(?:show|open|play)\s+(?:me\s+)?(?:the\s+)?(?:previous|prev|last)(?:\s+(?:one|item|page|photo|picture|video|clip|reel|short))?|(?:previous|prev|last)(?:\s+(?:one|item|page|photo|picture|video|clip|reel|short))?)$""",
        RegexOption.IGNORE_CASE,
    )
    private val firstItem = Regex(
        """^(?:(?:open|tap|click|select|choose|pick|play|watch)\s+(?:on\s+)?(?:the\s+|that\s+|this\s+)?(?:first|1st)(?:\s+(?:one|item|result|option|photo|picture|pic|image|video|clip|reel|short|post|tweet|thread|place|match))?|(?:the\s+|that\s+|this\s+)?first\s+(?:one|item|result|option|photo|picture|pic|image|video|clip|reel|short|post|tweet|thread))$""",
        RegexOption.IGNORE_CASE,
    )
    private val openPost = Regex(
        """^(?:open|tap|click|read|view)\s+(?:on\s+)?(?:the\s+|that\s+|this\s+)?(?:tweet|post|thread)(?:\s+(?:from|by)\s+(.+))?$""",
        RegexOption.IGNORE_CASE,
    )
    private val feedAction = Regex(
        """^(like|unlike|repost|retweet|bookmark)\s+(?:on\s+)?(?:the\s+|that\s+|this\s+)?(?:tweet|post)(?:\s+(?:from|by)\s+(.+))?$""",
        RegexOption.IGNORE_CASE,
    )
    private val typeText = Regex(
        """^(?:type|enter|write|input)\s+(?:the\s+)?(?:text\s+)?["']?(.+?)["']?$""",
        RegexOption.IGNORE_CASE,
    )
    private val search = Regex(
        """^(?:search|look\s+up)\s+(?:for\s+)?["']?(.+?)["']?$""",
        RegexOption.IGNORE_CASE,
    )
    private val compoundSearchFollowUp = Regex(
        """(?i)(?:,\s*|\s+)(?:then|and\s+then|after\s+that|and\s+(?:play|open|tap|click|select|tell|send|type|press|check|scroll|pick))\b"""
    )
    private val turnOn = Regex("""^(?:turn\s+on|switch\s+on|enable)\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val turnOff = Regex("""^(?:turn\s+off|switch\s+off|disable)\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val toggle = Regex("""^(?:toggle|switch)\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val switchState = Regex("""^switch\s+(.+?)\s+(on|off)$""", RegexOption.IGNORE_CASE)
    private val tap = Regex("""^(?:tap|click|press)\s+(?:on\s+)?(.+)$""", RegexOption.IGNORE_CASE)
    private val goTo = Regex("""^go\s+to\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val openRow = Regex("""^(?:open|launch|start)\s+(.+)$""", RegexOption.IGNORE_CASE)
    private val trailing = Regex(
        """\s+(?:switch|toggle|button|setting|icon|tab|option|item)$""",
        RegexOption.IGNORE_CASE,
    )
    private val leading = Regex("""^(?:the|this|that|a|an)\s+""", RegexOption.IGNORE_CASE)

    fun parse(raw: String): AccessibilityGoal? {
        val text = CommandParser.stripPolitePrefix(CommandParser.normalize(raw))
        if (text.isEmpty() || text.length > 160) return null
        CameraCommandParser.parse(text)?.let { return AccessibilityGoal.Camera(it) }
        CameraCommandParser.parseSequence(text)?.let { return AccessibilityGoal.CameraSequence(it) }
        scroll.matchEntire(text)?.let { return AccessibilityGoal.Scroll(it.groupValues[1].lowercase()) }
        if (bareScroll.matches(text)) return AccessibilityGoal.Scroll("down")
        if (refresh.matches(text)) return AccessibilityGoal.Refresh
        if (clearField.matches(text)) return AccessibilityGoal.ClearField
        if (showLastPhoto.matches(text)) return AccessibilityGoal.ShowLastPhoto
        if (nextItem.matches(text)) return AccessibilityGoal.Next
        if (prevItem.matches(text)) return AccessibilityGoal.Previous
        if (firstItem.matches(text)) return AccessibilityGoal.FirstItem
        feedAction.matchEntire(text)?.let { m ->
            val verb = m.groupValues[1].lowercase()
            val author = m.groupValues[2].trim().trim('"', '\'').takeIf { it.isNotEmpty() && it.length <= 48 && !hasMultiStepConnector(it) }
            if (m.groupValues[2].isBlank() || author != null) return AccessibilityGoal.FeedAction(verb, author)
        }
        openPost.matchEntire(text)?.let { m ->
            val author = m.groupValues[1].trim().trim('"', '\'').takeIf { it.isNotEmpty() && it.length <= 48 && !hasMultiStepConnector(it) }
            if (m.groupValues[1].isBlank() || author != null) return AccessibilityGoal.OpenPost(author)
        }
        typeText.matchEntire(text)?.let { m ->
            val text = m.groupValues[1].trim()
            if (text.isNotEmpty() && text.length <= 2048) return AccessibilityGoal.TypeText(text)
        }
        search.matchEntire(text)?.let { m ->
            val query = m.groupValues[1].trim()
            val hasFollowUp = compoundSearchFollowUp.containsMatchIn(query)
            if (query.isNotEmpty() && query.length <= 120 && !hasFollowUp) return AccessibilityGoal.Search(query)
        }
        switchState.matchEntire(text)?.let { m ->
            val label = cleanLabel(m.groupValues[1]) ?: return null
            return AccessibilityGoal.Tap(label, preferSwitch = true, desiredOn = m.groupValues[2].equals("on", true))
        }
        turnOn.matchEntire(text)?.let { m ->
            val label = cleanLabel(m.groupValues[1]) ?: return null
            return AccessibilityGoal.Tap(label, preferSwitch = true, desiredOn = true)
        }
        turnOff.matchEntire(text)?.let { m ->
            val label = cleanLabel(m.groupValues[1]) ?: return null
            return AccessibilityGoal.Tap(label, preferSwitch = true, desiredOn = false)
        }
        toggle.matchEntire(text)?.let { m ->
            val label = cleanLabel(m.groupValues[1]) ?: return null
            return AccessibilityGoal.Tap(label, preferSwitch = true)
        }
        tap.matchEntire(text)?.let { m ->
            val rawTarget = m.groupValues[1].trim()
            val preferSwitch = Regex("""(?i)\s+(?:switch|toggle)$""").containsMatchIn(rawTarget)
            val label = cleanLabel(rawTarget) ?: return null
            return AccessibilityGoal.Tap(label, preferSwitch = preferSwitch)
        }
        goTo.matchEntire(text)?.let { m ->
            val label = cleanLabel(m.groupValues[1]) ?: return null
            return AccessibilityGoal.Tap(label)
        }
        openRow.matchEntire(text)?.let { m ->
            val label = cleanLabel(m.groupValues[1]) ?: return null
            return AccessibilityGoal.Tap(label)
        }
        return null
    }

    private val bareDemonstrative = setOf(
        "it", "this", "that", "these", "those", "this one", "that one", "one",
    )
    private val genericMediaOrItemNouns = setOf(
        "video", "clip", "reel", "short", "photo", "picture", "post", "link", "item", "result", "option", "one", "card",
    )
    private val leadingDemonstrative = Regex("""^(?:this|that|these|those)\s+(.+)$""", RegexOption.IGNORE_CASE)

    private fun isAmbiguousReference(raw: String): Boolean {
        val trimmed = raw.trim().trim('"', '\'').lowercase()
        if (trimmed in bareDemonstrative) return true
        val match = leadingDemonstrative.matchEntire(trimmed) ?: return false
        val rest = trailing.replace(match.groupValues[1].trim(), "").trim()
        return rest in genericMediaOrItemNouns
    }

    private fun hasMultiStepConnector(text: String): Boolean =
        Regex("""(?i)\s+(?:and|then|after\s+that|next)\s+""").containsMatchIn(text)

    private fun cleanLabel(raw: String): String? {
        if (isAmbiguousReference(raw)) return null
        var label = raw.trim().trim('"', '\'')
        while (true) {
            val next = trailing.replace(leading.replaceFirst(label, "").trim(), "").trim()
            if (next == label) break
            label = next
        }
        return label.takeIf { it.isNotEmpty() && it.length <= 80 && !hasMultiStepConnector(label) }
    }
}

/** Natural session-stop phrases; kept separate from in-app commands like "stop recording" or "close it". */
object SessionCommands {
    private val stopPhrases = setOf(
        "stop", "stop listening", "stop assistant", "stop the assistant",
        "close assistant", "close the assistant", "dismiss", "dismiss assistant",
        "exit assistant", "quit assistant", "shut down assistant", "turn off assistant",
    )
    private val closePhrases = setOf(
        "close assistant", "close the assistant", "exit assistant", "quit assistant",
        "shut down assistant", "turn off assistant", "stop assistant", "stop the assistant",
    )

    fun isStop(raw: String): Boolean = CommandParser.normalize(raw) in stopPhrases

    /** Phrases that end the whole session even while a confirmation prompt is open. */
    fun isAssistantClose(raw: String): Boolean = CommandParser.normalize(raw) in closePhrases
}
