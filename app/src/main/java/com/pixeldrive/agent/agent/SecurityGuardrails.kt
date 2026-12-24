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
