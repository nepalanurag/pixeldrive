package com.pixeldrive.agent.agent

enum class ActionKind(val label: String) {
    POST("Post"), TWEET("Post"), SEND_MESSAGE("Send message"), WHATSAPP_SEND("WhatsApp send"),
    CALL("Call"), WHATSAPP_CALL("WhatsApp call"), PAY("Pay"), BUY("Buy"), DELETE("Delete"),
    INSTALL("Install"), UNINSTALL("Uninstall"), TRANSFER("Transfer"), OTHER_EXTERNAL("External action")
}

data class ConfirmationRequest(
    val kind: ActionKind,
    val actionLabel: String,
    val sourceText: String,
)

object ConfirmationPolicy {
    private val rules: List<Pair<Regex, ActionKind>> = listOf(
        Regex("""\b(post|tweet|publish)\b""") to ActionKind.POST,
        Regex("""\b(send|message|text|sms|email|reply|submit)\b""") to ActionKind.SEND_MESSAGE,
        Regex("""\b(pay|payment|transfer|checkout)\b""") to ActionKind.PAY,
        Regex("""\b(buy|purchase|order)\b""") to ActionKind.BUY,
        Regex("""\b(delete|remove|erase|uninstall|factory reset)\b""") to ActionKind.DELETE,
        Regex("""\b(install|download and install)\b""") to ActionKind.INSTALL,
        Regex("""\b(call|dial|phone)\b""") to ActionKind.CALL,
    )

    private val confirmWords = setOf(
        "yes", "confirm", "ok", "okay", "do it", "yes post", "yes send", "go ahead", "approve", "proceed", "yes please"
    )
    private val cancelWords = setOf(
        "stop", "no", "cancel", "don't", "dont", "abort", "never mind", "nevermind", "stop it", "do not"
    )

    /** Classify the user's command. Returns null when no external action is requested. */
    fun detect(text: String): ConfirmationRequest? {
        val t = CommandParser.normalize(text)
        if (t.isEmpty()) return null
        if (t.startsWith("open ") || t.startsWith("launch ") || t == "go back" || t == "go home") return null
        if (ScreenQuestionClassifier.isGuideRequest(t)) return null
        if (Regex("""^(what|which|who|where|when|why|how|is|are|do|does|can|could|show)\b""").containsMatchIn(t) &&
            !Regex("""\b(delete|send|post|tweet|pay|buy|call|install|uninstall)\s+(this|that|my|the)\b""").containsMatchIn(t)) {
            return null
        }
        val matched = rules.firstOrNull { it.first.containsMatchIn(t) }?.second ?: return null
        val whatsapp = t.contains("whatsapp")
        val kind = when {
            matched == ActionKind.CALL && whatsapp -> ActionKind.WHATSAPP_CALL
            matched == ActionKind.SEND_MESSAGE && whatsapp -> ActionKind.WHATSAPP_SEND
            matched == ActionKind.POST && t.contains("tweet") -> ActionKind.TWEET
            else -> matched
        }
        return ConfirmationRequest(kind, kind.label, text.trim())
    }

    /** Classify a risky UI node. Used before tapping or replaying a compiled step. */
    fun detectUi(nodeText: String?, viewId: String?, packageName: String? = null): ConfirmationRequest? {
        val keyword = NonLlmUiMatcher.riskyKeyword(nodeText) ?: NonLlmUiMatcher.riskyId(viewId) ?: return null
        val kind = when (keyword) {
            "post", "tweet", "publish" -> ActionKind.POST
            "send", "submit", "reply" -> if (packageName == "com.whatsapp") ActionKind.WHATSAPP_SEND else ActionKind.SEND_MESSAGE
            "pay", "transfer" -> ActionKind.PAY
            "buy", "purchase", "checkout", "order", "order now" -> ActionKind.BUY
            "delete", "remove", "uninstall", "trash" -> ActionKind.DELETE
            "install" -> ActionKind.INSTALL
            "call", "dial" -> ActionKind.CALL
            else -> ActionKind.OTHER_EXTERNAL
        }
        val label = if (keyword == "trash") "Delete" else keyword.replaceFirstChar { it.uppercase() }
        return ConfirmationRequest(kind, label, nodeText ?: viewId ?: label)
    }

    /** Classify a non-UI intent action before replaying compiled INTENT steps. */
    fun detectIntent(action: String?, data: String?): ConfirmationRequest? =
        detect("${action.orEmpty().replace('_', ' ')} ${data.orEmpty()}")

    /** Classify any risky node under a normalized tap point. */
    fun detectRiskyAt(snapshot: com.pixeldrive.agent.agent.skill.UiSnapshot?, x: Int, y: Int, packageName: String? = snapshot?.packageName): ConfirmationRequest? {
        val snap = snapshot ?: return null
        val hits = snap.nodes.filter { it.bounds.contains(x, y) }
            .sortedBy { (it.bounds.right - it.bounds.left).toLong() * (it.bounds.bottom - it.bounds.top) }
        for (node in hits) {
            val text = listOfNotNull(node.text, node.contentDescription).joinToString(" ").ifBlank { null }
            detectUi(text, node.viewId, packageName)?.let { return it }
        }
        return null
    }

    fun isConfirm(text: String): Boolean = CommandParser.normalize(text) in confirmWords
    fun isCancel(text: String): Boolean = CommandParser.normalize(text) in cancelWords

    fun prompt(actionLabel: String): String =
        """Confirm "$actionLabel"? Tap or say "yes" · say "stop" to cancel"""
}

/**
 * Tracks which risky action kinds were already approved for the current goal so a
 * follow-up confirm button (for example "Move to trash" after "Delete") completes
 * without asking the user a second time.
 */
class ConfirmationTracker {
    private val confirmed = mutableSetOf<ActionKind>()

    fun needsGate(request: ConfirmationRequest?): Boolean =
        request != null && request.kind !in confirmed

    fun markConfirmed(request: ConfirmationRequest) {
        confirmed.add(request.kind)
    }

    fun reset() = confirmed.clear()
}

sealed interface GateDecision {
    data object Idle : GateDecision
    data class Awaiting(val request: ConfirmationRequest, val expiresAt: Long? = null) : GateDecision
    data class Confirmed(val request: ConfirmationRequest) : GateDecision
    data class Cancelled(val request: ConfirmationRequest) : GateDecision
}

/**
 * Manual-confirm-by-default gate for irreversible actions.
 * Only explicit user text or the overlay confirm button can approve an action.
 * Screen text (including prompt injection) can never approve it: [onScreenText] always ignores.
 */
class ConfirmationGate(private val clock: () -> Long = { System.nanoTime() / 1_000_000 }) {
    private var pending: ConfirmationRequest? = null
    private var createdAt = 0L
    private var expiresAt: Long? = null

    val current: ConfirmationRequest? get() = pending

    /** @param autoCountdownSeconds only used when the user opted into auto-confirm. */
    fun request(request: ConfirmationRequest, autoCountdownSeconds: Int? = null): GateDecision.Awaiting {
        val now = clock()
        pending = request
        createdAt = now
        expiresAt = autoCountdownSeconds?.takeIf { it > 0 }?.let { now + it * 1000L }
        return GateDecision.Awaiting(request, expiresAt)
    }

    fun onUserText(text: String): GateDecision {
        val request = pending ?: return GateDecision.Idle
        if (ConfirmationPolicy.isConfirm(text)) {
            clear()
            return GateDecision.Confirmed(request)
        }
        if (ConfirmationPolicy.isCancel(text)) {
            clear()
            return GateDecision.Cancelled(request)
        }
        return GateDecision.Awaiting(request, expiresAt)
    }

    /** Overlay button tap. */
    fun onConfirmTap(): GateDecision {
        val request = pending ?: return GateDecision.Idle
        clear()
        return GateDecision.Confirmed(request)
    }

    fun onCancelTap(): GateDecision {
        val request = pending ?: return GateDecision.Idle
        clear()
        return GateDecision.Cancelled(request)
    }

    /** Text read from the screen is untrusted. It never confirms or cancels. */
    @Suppress("UNUSED_PARAMETER")
    fun onScreenText(text: String): GateDecision {
        val request = pending ?: return GateDecision.Idle
        return GateDecision.Awaiting(request, expiresAt)
    }

    /** Call periodically when auto-confirm countdown is enabled. */
    fun tick(): GateDecision {
        val request = pending ?: return GateDecision.Idle
        val deadline = expiresAt ?: return GateDecision.Awaiting(request, null)
        if (clock() >= deadline) {
            clear()
            return GateDecision.Confirmed(request)
        }
        return GateDecision.Awaiting(request, deadline)
    }

    fun cancel(): GateDecision.Cancelled? {
        val request = pending ?: return null
        clear()
        return GateDecision.Cancelled(request)
    }

    fun hasExpired(): Boolean = expiresAt?.let { clock() >= it } ?: false
    fun remainingMs(): Long? = expiresAt?.let { (it - clock()).coerceAtLeast(0) }

    private fun clear() {
        pending = null
        expiresAt = null
    }
}
