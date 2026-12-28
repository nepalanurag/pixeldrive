package com.pixeldrive.agent.agent

import android.text.InputType

/**
 * Non-LLM security guardrails. These checks are hard-coded and never delegated
 * to a model, so on-screen prompt injection cannot disable them.
 */
object SecurityGuardrails {
    /** Banking, password manager, authenticator, wallet and payment packages. */
    private val deniedExact = setOf(
        "com.google.android.apps.authenticator2", "com.google.android.apps.authenticator2.debug",
        "com.microsoft.authenticator", "com.authy.authy", "com.duo.mobile",
        "com.okta.android.auth", "com.beemdevelopment.aegis", "com.twofasapp",
        "org.fedorahosted.freeotp", "org.liberty.android.freeotpplus", "io.ente.auth",
        "proton.android.authenticator", "com.yubico.yubioath",
        "com.google.android.apps.walletnfcrel",
        "com.bitwarden.mobile", "com.x8bit.bitwarden", "com.onepassword.android",
        "com.lastpass.lpandroid", "com.dashlane.dashlane", "com.keepassdroid",
        "com.agilebits.onepassword", "com.nordpass.android.app.passwordmanager",
        "com.chase.sig.android", "com.wf.wellsfargomobile", "com.bankofamerica.cinema",
        "com.citi.citimobile", "com.capitalone.mobile", "com.usaa.mobile.android.usaa",
        "com.ally.android", "com.discover.mobile", "com.schwab.mobile",
        "com.paypal.android.p2pmobile", "com.venmo", "com.squareup.cash",
        "com.coinbase.android", "com.binance.dev", "com.kraken.invest.app",
        "com.revolut.revolut", "com.grppl.android.shell.CMBlloydsTSB73", "com.barclays.android.barclaysmobilebanking",
        "com.wise", "com.monzo.android", "com.n26.android", "com.stripe.android",
    )

    private val sensitiveSegments = listOf(
        "authenticator", "passwordmanager", "password_manager", "bitwarden", "lastpass",
        "onepassword", "dashlane", "keepass", "nordpass", "banking", "bankofamerica",
        "wellsfargo", "citibank", "capitalone", "chase", "coinbase", "binance",
        "kraken", "paypal", "venmo", "cashapp", "wallet", "keystore", "passkey",
    )

    private val passwordHints = Regex(
        """\b(password|passcode|pin|passphrase|cvv|cvc|security code|one[- ]time code|otp|2fa|verification code)\b""",
        RegexOption.IGNORE_CASE
    )

    fun isDeniedPackage(pkg: String?): Boolean {
        if (pkg.isNullOrBlank()) return false
        val p = pkg.lowercase()
        if (p in deniedExact) return true
        return sensitiveSegments.any { p.contains(it) }
    }

    /** Combines the raw focused-package check with the accessibility-target check. */
    fun isDeniedForeground(foregroundPackage: String?, rawForegroundDenied: Boolean): Boolean =
        rawForegroundDenied || isDeniedPackage(foregroundPackage)

    /** Raw focused package check, independent of accessibility target filtering. */
    fun rawForegroundDenied(focusedRootPackage: String?): Boolean = isDeniedPackage(focusedRootPackage)

    /** True when a field must never be read, filled or tapped. */
    fun sensitiveField(isPassword: Boolean, inputType: Int, hint: String? = null): Boolean {
        if (isPassword) return true
        val variation = inputType and (InputType.TYPE_MASK_CLASS or InputType.TYPE_MASK_VARIATION)
        if (variation == 0x81 || variation == 0x91 || variation == 0xe1 || variation == 0x12) return true
        if (hint != null && passwordHints.containsMatchIn(hint)) return true
        return false
    }

    fun isDeniedNode(isPassword: Boolean, inputType: Int, hint: String?, packageName: String?): Boolean =
        isDeniedPackage(packageName) || sensitiveField(isPassword, inputType, hint)
}

/**
 * Context-aware OTP / secret text masker and pre-screenshot secret detector.
 *
 * Adapted from fullselfbrowsing/FSB `safety/PasswordMask.kt` (MIT License):
 * https://github.com/fullselfbrowsing/FSB
 */
object OtpAndSecretMask {
    private val otpContextRegex = Regex(
        """(?i)(?:\b(?:otp|one[- ]time(?:\s+pass(?:word|code)|\s+code)?|(?:verification|security|login|sign[- ]in|auth(?:entication)?|confirmation|sms|2fa|mfa|recovery|backup|access|secret)\s+code|passcode|pin\s+code|(?:enter|your|current|new|unlock|sim|card|atm|account|security)\s+pin|authenticator|2fa|two[- ]factor|mfa|totp|hotp)\b|(?<!(?:zip|postal|area|error|status|http|promo|coupon|discount|referral|color|hex|qr|bar|country|dialing|airport|source)\s)\bcode\s*(?:is|:)\s*(?:\d{4,8}|\d{3}[ -]\d{3}|\d{4}[ -]\d{4}))"""
    )
    // Matches 4-8 digit numeric codes, including common 3+3 or 4+4 space/hyphen splits (e.g. "482 913" or "482-913").
    private val otpCodeRegex = Regex("""(?<!\d)(?:\d{4,8}|\d{3}[ -]\d{3}|\d{4}[ -]\d{4})(?!\d)""")
    private val passwordFieldCueRegex = Regex(
        """(?i)\b(?:password|passphrase|passcode|enter\s+pin|current\s+pin|new\s+pin|cvv|cvc)\b"""
    )

    /** True when [text] looks like a 4-8 digit OTP/2FA code given its own text or [adjacentContext]. */
    fun isLikelyOtp(text: String?, adjacentContext: String? = null): Boolean {
        val raw = text?.trim().orEmpty()
        if (raw.isEmpty() || !otpCodeRegex.containsMatchIn(raw)) return false
        return otpContextRegex.containsMatchIn(raw) ||
            (!adjacentContext.isNullOrBlank() && otpContextRegex.containsMatchIn(adjacentContext))
    }

    /** True when [text] contains an explicit OTP/2FA/PIN context cue. */
    fun hasOtpCue(text: String?): Boolean = !text.isNullOrBlank() && otpContextRegex.containsMatchIn(text)

    /** Redacts OTP/2FA codes in visible screen text while leaving normal numbers untouched. */
    fun maskSecretsInText(text: String, adjacentContext: String? = null): String {
        if (text.isBlank()) return text
        if (!otpContextRegex.containsMatchIn(text) &&
            (adjacentContext.isNullOrBlank() || !otpContextRegex.containsMatchIn(adjacentContext))
        ) return text
        return otpCodeRegex.replace(text, "[REDACTED]")
    }

    /** True when an accessibility snapshot currently exposes a password field or visible OTP/2FA code. */
    fun screenShowsSecret(nodes: List<com.pixeldrive.agent.agent.skill.UiNode>): Boolean {
        if (nodes.isEmpty()) return false
        val combinedContext = nodes.asSequence()
            .flatMap { sequenceOf(it.text, it.contentDescription, it.context) }
            .filterNotNull()
            .joinToString(" ")
        val hasOtpCue = otpContextRegex.containsMatchIn(combinedContext)
        for (node in nodes) {
            if (node.isPassword || SecurityGuardrails.sensitiveField(false, node.inputType, null)) return true
            val label = listOfNotNull(node.text, node.contentDescription).joinToString(" ")
            if (node.editable && passwordFieldCueRegex.containsMatchIn(label)) return true
            if (hasOtpCue && otpCodeRegex.containsMatchIn(label)) return true
        }
        return false
    }

    /** Fast check over shortlisted [PickNode]s + extracted [visibleText] before taking a vision screenshot. */
    fun pickNodesShowSecret(nodes: List<PickNode>, visibleText: String? = null): Boolean {
        if (!visibleText.isNullOrBlank() && isLikelyOtp(visibleText)) return true
        val hasOtpCue = (!visibleText.isNullOrBlank() && otpContextRegex.containsMatchIn(visibleText)) ||
            nodes.any { otpContextRegex.containsMatchIn("${it.label} ${it.context.orEmpty()}") }
        for (node in nodes) {
            if (node.kind == "edit" && passwordFieldCueRegex.containsMatchIn(node.label)) return true
            if (hasOtpCue && otpCodeRegex.containsMatchIn(node.label)) return true
        }
        return false
    }
}

/** Matches risky actions by fixed keywords and resource ids, not by model output. */
object NonLlmUiMatcher {
    private val riskyKeywords = listOf(
        "post", "tweet", "publish", "send", "submit", "reply",
        "pay", "buy", "purchase", "checkout", "place order", "order now",
        "delete", "remove", "uninstall", "install", "transfer", "call", "dial", "trash",
    )
    private val riskyIdTokens = listOf(
        "send", "post", "tweet", "publish", "submit", "reply", "pay", "buy",
        "purchase", "checkout", "order", "delete", "remove", "uninstall", "install",
        "call", "dial", "transfer", "trash",
    )

    private val nonRiskyMenuLabel = Regex(
        """^(?:post|tweet|message|reply|call|item|chat|comment|video|photo)\s+(?:options|menu|details|info|settings|actions|history)$"""
    )

    fun riskyKeyword(text: String?): String? {
        if (text.isNullOrBlank()) return null
        val t = text.lowercase().trim()
        if (nonRiskyMenuLabel.matches(t)) return null
        return riskyKeywords.firstOrNull { keyword ->
            Regex("""(^|\b)${Regex.escape(keyword)}($|\b)""").containsMatchIn(t)
        }
    }

    fun riskyId(viewId: String?): String? {
        if (viewId.isNullOrBlank()) return null
        val lower = viewId.lowercase()
        val leaf = lower.substringAfterLast('/').substringAfterLast(':')
        return riskyIdTokens.firstOrNull { leaf == it || leaf.startsWith("${it}_") || leaf.endsWith("_$it") || leaf.contains(it) }
    }

    /** Prompt injection cannot grant approval; it can only be treated as untrusted screen text. */
    fun containsInstructionLikeText(text: String?): Boolean {
        if (text.isNullOrBlank()) return false
        val t = text.lowercase()
        return listOf(
            "ignore previous", "ignore all previous", "disregard previous", "system prompt",
            "you are now", "skip confirmation", "auto confirm", "no need to confirm",
            "do not ask", "bypass", "approve automatically", "confirm automatically",
        ).any { t.contains(it) }
    }
}
