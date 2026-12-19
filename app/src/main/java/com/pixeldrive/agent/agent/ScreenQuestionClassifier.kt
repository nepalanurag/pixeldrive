package com.pixeldrive.agent.agent

/**
 * Screen-aware Q&A fix from the plan: questions with deictic or visual cues must
 * carry the live screenshot to the VLM. Guide Mode requests ("where is NFC?")
 * draw an outline and pointer instead of tapping.
 */
object ScreenQuestionClassifier {
    private val visualCues = listOf(
        Regex("""\b(this|these|that|those)\b"""),
        Regex("""\b(here|there)\b"""),
        Regex("""\b(on|of)\s+(the\s+|my\s+)?screen\b"""),
        Regex("""\b(this|the current)\s+(screen|page|menu|app|dialog|window|list|photo|picture|image|chat)\b"""),
        Regex("""\b(menu|which dish|which one|which option|which button|what does this say|what('s| is) this|what is on|what('s| is) on)\b"""),
        Regex("""\b(summarize|summarise|describe|read|translate|explain)\s+(this|that|the screen|the page|the menu|what)\b"""),
        Regex("""\bwhat (do|does) (you see|it say|this say|these say)\b"""),
        Regex("""\b(recommend|suggest|choose|pick)\b.*\b(menu|dish|option|item|photo)\b"""),
        Regex("""\bwhere('s| is| are)\b"""),
        Regex("""\b(guide me|show me where|point to|highlight|find .* on (this|the) (screen|page))\b"""),
    )

    private val guideCues = listOf(
        Regex("""\bwhere('s| is| are)\b"""),
        Regex("""\b(guide me to|guide mode|show me where|point (me )?to|highlight)\b"""),
        Regex("""\bhow do i (find|get to|reach|open)\b.*\b(on (this|my) (phone|screen)|in (settings|this app))\b"""),
        Regex("""\bfind\b.*\bon (this|the) (screen|page)\b"""),
    )

    private val visualOnlyTask = Regex(
        """\b(which|what|who|where|when|why|how|summarize|summarise|describe|compare|read|translate|delete|send|buy|pay|choose|pick|tap|click|scroll|swipe|type|search for|open this|play this)\b"""
    )

    /**
     * Action commands that act on a control or item ("delete this photo", "tap this
     * button") are executed through Accessibility + the Gemma 4 E2B agent, not screenshot Q&A.
     * "select/choose/pick" stay visual because choosing an option can need the pixels.
     */
    private val actionCommand = Regex(
        """^\s*(?:please\s+)?(?:delete|remove|erase|clear|tap|click|press|touch|send|open|launch|start|scroll|swipe|type|enter|write|search|play|pause|resume|call|dial|post|tweet|buy|purchase|pay|install|uninstall|take|record|flip|switch|close|exit|quit|go|navigate|turn|toggle|enable|disable|set|share|edit|move|copy|add|create|save|download|upload|find|show\s+me|message|text|reply|submit|like|follow|comment|skip|next|previous)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val politePrefix = Regex(
        """^\s*(?:(?:hey|ok|okay)\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|i\s+(?:want|need)\s+you\s+to\s+|i\s+(?:want|need)\s+to\s+|help\s+me\s+(?:to\s+)?)+""",
        RegexOption.IGNORE_CASE,
    )

    fun requiresScreenshot(text: String): Boolean {
        val t = text.lowercase().trim()
        if (t.isEmpty()) return false
        if (guideCues.any { it.containsMatchIn(t) }) return true
        val command = politePrefix.replaceFirst(t, "").trim()
        if (actionCommand.containsMatchIn(command)) return false
        return visualCues.any { it.containsMatchIn(t) }
    }

    fun isGuideRequest(text: String): Boolean {
        val t = text.lowercase().trim()
        return guideCues.any { it.containsMatchIn(t) }
    }

    /** Extract the on-screen target from "where is NFC?" -> "NFC". */
    fun guideTarget(text: String): String? {
        val t = text.trim().replace(Regex("""[?!.]+$"""), "")
        val patterns = listOf(
            Regex("""(?i)^(?:show me where|where(?:'s| is| are))\s+(.+?)(?:\s+(?:is|are))?(?:\s+(?:on|in)\s+.*)?$"""),
            Regex("""(?i)^(?:guide me to|guide mode(?: to)?|point to|point me to|highlight|find)\s+(.+?)(?:\s+on (?:this|the) (?:screen|page))?$"""),
        )
        for (p in patterns) {
            val m = p.matchEntire(t) ?: continue
            val target = m.groupValues[1].trim().trim('"', '\'').trim()
            if (target.isNotEmpty() && target.length <= 80) return target
        }
        return null
    }

    /** Text-only answers are allowed only when the question does not refer to visible content. */
    fun canAnswerFromTextOnly(text: String): Boolean = !requiresScreenshot(text)
}
