package com.pixeldrive.agent.agent

enum class ActionKind(val label: String) {
    POST("Post"), TWEET("Post"), SEND_MESSAGE("Send message"), WHATSAPP_SEND("WhatsApp send"),
    CALL("Call"), WHATSAPP_CALL("WhatsApp call"), PAY("Pay"), BUY("Buy"), DELETE("Delete"),
    UPLOAD("Upload"), INSTALL("Install"), UNINSTALL("Uninstall"), TRANSFER("Transfer"),
    PERMISSION_GRANT("Grant permission"), OTHER_EXTERNAL("External action")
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
        Regex("""\b(transfer)\b""") to ActionKind.TRANSFER,
        Regex("""\b(pay|payment|checkout)\b""") to ActionKind.PAY,
        Regex("""\b(buy|purchase|order)\b""") to ActionKind.BUY,
        Regex("""\b(uninstall)\b""") to ActionKind.UNINSTALL,
        Regex("""\b(delete|remove|erase|factory reset)\b""") to ActionKind.DELETE,
        Regex("""\b(install|download and install)\b""") to ActionKind.INSTALL,
        Regex("""\b(call|dial|phone)\b""") to ActionKind.CALL,
    )

    private val multiStepConnector = Regex("""(?:\s+(?:and|then|after\s+that)\s+|[,;])""")
    private val politeRequestPrefix = Regex("""^(?:can|could|would|will)\s+you\s+(?:please\s+)?""")
    private val questionPrefix = Regex("""^(what|which|who|where|when|why|how|is|are|do|does|show)\b""")
    private val explicitQuestionAction = Regex(
        """\b(delete|remove|erase|send|reply|post|tweet|publish|pay|transfer|buy|purchase|order|call|dial|install|uninstall)\s+(this|that|my|the|all|it|him|her|them)\b"""
    )

    private val readExistingPost = Regex(
        """^(?:please\s+)?(?:open|tap|click|select|choose|pick|read|view|see|show(?:\s+me)?)\s+(?:on\s+)?(?:the|that|this)\s+(?:(?:first|1st|second|2nd|third|3rd|next|previous|last|top|latest)\s+)?(?:post|tweet|thread)(?:\s+(?:by|from)\s+[\w@. -]+)?$"""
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
        if (t == "go back" || t == "go home") return null
        val hasMultiStep = multiStepConnector.containsMatchIn(t)
        if (!hasMultiStep && readExistingPost.matches(t)) return null
        val isOpenLaunch = t.startsWith("open ") || t.startsWith("launch ")
        if (isOpenLaunch && !hasMultiStep) return null
        if (!hasMultiStep && ScreenQuestionClassifier.isGuideRequest(t)) return null
        val withoutPolite = politeRequestPrefix.replaceFirst(t, "").trim()
        val isPoliteRequest = withoutPolite != t
        if (!isPoliteRequest && questionPrefix.containsMatchIn(t) && !explicitQuestionAction.containsMatchIn(t)) {
            return null
        }
        val scanText = if (isOpenLaunch) {
            // Skip the "open <app>" prefix so app names like "open Mail" or "open PayPal"
            // do not false-trigger while compound clauses like "open WhatsApp and send hi" do.
            multiStepConnector.split(withoutPolite).drop(1).joinToString(" ").trim()
        } else {
            withoutPolite
        }
        if (scanText.isEmpty()) return null
        val matched = rules.firstOrNull { it.first.containsMatchIn(scanText) }?.second ?: return null
        val whatsapp = t.contains("whatsapp")
        val kind = when {
            matched == ActionKind.CALL && whatsapp -> ActionKind.WHATSAPP_CALL
            matched == ActionKind.SEND_MESSAGE && whatsapp -> ActionKind.WHATSAPP_SEND
            matched == ActionKind.POST && scanText.contains("tweet") -> ActionKind.TWEET
            else -> matched
        }
        return ConfirmationRequest(kind, kind.label, text.trim())
    }

    private val destructiveBulkUiRegex = Regex(
        """(?i)\b(?:clear\s+chat|clear\s+all\s+messages|clear\s+history|empty\s+trash|erase\s+all|factory\s+reset|reset)\b"""
    )
    private val externalUploadUiRegex = Regex(
        """(?i)\b(?:upload|save\s+to\s+drive|export\s+chat|back\s*up|backup)\b"""
    )
    private val benignSearchClearUiRegex = Regex(
        """(?i)^(?:clear|clear\s+(?:text|query|search|input|all)|reset\s+filters?)$"""
    )
    private val safeDismissSystemButtonRegex = Regex(
        """(?i)^(?:cancel|deny|don't\s+allow|dont\s+allow|never|no|close|dismiss|back|not\s+now|done|open)$"""
    )

    /**
     * System-screen classifier adapted from fullselfbrowsing/FSB `safety/EffectClassifier.kt` (MIT License).
     * Catches unlabeled confirmation buttons on Android's PermissionController and PackageInstaller
     * (for example "While using the app", "Only this time", "Update", or uninstall "OK").
     */
    fun systemScreenKind(packageName: String?, nodeText: String? = null): ActionKind? {
        val pkg = packageName?.trim()?.lowercase().orEmpty()
        if (pkg.isEmpty()) return null
        val text = nodeText?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
        if (text.isNotEmpty() && safeDismissSystemButtonRegex.matches(text)) return null
        return when {
            pkg.endsWith(".permissioncontroller") || pkg.contains("permissioncontroller") ->
                ActionKind.PERMISSION_GRANT
            pkg.endsWith(".packageinstaller") || pkg.contains("packageinstaller") ->
                if (text.contains("uninstall", ignoreCase = true) || text.contains("remove", ignoreCase = true))
                    ActionKind.UNINSTALL
                else
                    ActionKind.INSTALL
            else -> null
        }
    }

    /** Classify a risky UI node. Used before tapping or replaying a compiled step. */
    fun detectUi(nodeText: String?, viewId: String?, packageName: String? = null): ConfirmationRequest? {
        val rawText = nodeText?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
        if (rawText.isNotEmpty() && !benignSearchClearUiRegex.matches(rawText)) {
            if (destructiveBulkUiRegex.containsMatchIn(rawText)) {
                return ConfirmationRequest(ActionKind.DELETE, ActionKind.DELETE.label, nodeText ?: viewId ?: "Delete")
            }
            if (externalUploadUiRegex.containsMatchIn(rawText)) {
                return ConfirmationRequest(ActionKind.UPLOAD, ActionKind.UPLOAD.label, nodeText ?: viewId ?: "Upload")
            }
        }
        systemScreenKind(packageName, rawText)?.let { sysKind ->
            val label = rawText.takeIf { it.isNotEmpty() } ?: sysKind.label
            return ConfirmationRequest(sysKind, sysKind.label, label)
        }
        val keyword = NonLlmUiMatcher.riskyKeyword(nodeText) ?: NonLlmUiMatcher.riskyId(viewId) ?: return null
        val kind = when (keyword) {
            "post", "tweet", "publish" -> ActionKind.POST
            "send", "submit", "reply" -> if (packageName == "com.whatsapp") ActionKind.WHATSAPP_SEND else ActionKind.SEND_MESSAGE
            "transfer" -> ActionKind.TRANSFER
            "pay" -> ActionKind.PAY
            "buy", "purchase", "checkout", "order", "order now" -> ActionKind.BUY
            "uninstall" -> ActionKind.UNINSTALL
            "delete", "remove", "trash" -> ActionKind.DELETE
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
