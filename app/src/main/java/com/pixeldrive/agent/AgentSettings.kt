package com.pixeldrive.agent

import android.content.Context
import java.util.Locale

/** Small local settings store. No account, no network. */
object AgentSettings {
    private const val PREFS = "agent_settings"
    private const val AUTO_CONFIRM = "auto_confirm_seconds"
    private const val STT_LOCALE = "stt_locale"
    private const val QUIET_TIMEOUT = "quiet_timeout_seconds"
    private const val HANDS_FREE_KWS = "hands_free_kws"
    private const val OPEN_MIC_DEFAULT = "open_mic_default"
    private const val CACHED_STT_LOCALE = "cached_stt_locale"
    const val LOCALE_DEVICE = "device"
    const val LOCALE_EN_IN = "en-IN"
    const val DEFAULT_QUIET_TIMEOUT_SECONDS = 12
    const val MIN_QUIET_TIMEOUT_SECONDS = 5
    const val MAX_QUIET_TIMEOUT_SECONDS = 60

    fun ensureDefaults(context: Context) {
        val p = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        if (!p.contains(AUTO_CONFIRM)) {
            // Manual confirm by default (no auto-posting STT typos). 0 = manual.
            p.edit().putInt(AUTO_CONFIRM, 0).putString(STT_LOCALE, LOCALE_EN_IN).apply()
        }
        if (!p.contains(STT_LOCALE)) {
            p.edit().putString(STT_LOCALE, LOCALE_EN_IN).apply()
        }
        if (!p.contains(QUIET_TIMEOUT)) {
            p.edit().putInt(QUIET_TIMEOUT, DEFAULT_QUIET_TIMEOUT_SECONDS).apply()
        }
        if (!p.contains(HANDS_FREE_KWS)) {
            p.edit().putBoolean(HANDS_FREE_KWS, false).apply()
        }
        if (!p.contains(OPEN_MIC_DEFAULT)) {
            p.edit().putBoolean(OPEN_MIC_DEFAULT, false).apply()
        }
    }

    /** Continuous open-mic STT is opt-in; wake-word-only KWS is the default idle mode. */
    fun openMicDefaultEnabled(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(OPEN_MIC_DEFAULT, false)

    fun setOpenMicDefaultEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putBoolean(OPEN_MIC_DEFAULT, enabled)
            .apply()
    }

    /** Cached working offline STT locale after fallback (e.g. en-US after en-IN error=13). */
    fun cachedSttLocale(context: Context): String? =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(CACHED_STT_LOCALE, null)
            ?.trim()?.takeIf { it.isNotEmpty() }

    fun setCachedSttLocale(context: Context, tag: String?) {
        val edit = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
        if (tag.isNullOrBlank()) edit.remove(CACHED_STT_LOCALE)
        else edit.putString(CACHED_STT_LOCALE, tag.trim())
        edit.apply()
    }

    /** Hands-free keyword spotting is opt-in; normal SpeechRecognizer stays active by default. */
    fun handsFreeKwsEnabled(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(HANDS_FREE_KWS, false)

    fun setHandsFreeKwsEnabled(context: Context, enabled: Boolean) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putBoolean(HANDS_FREE_KWS, enabled)
            .apply()
    }

    /** Quiet auto-dismiss interval for a listening session; default 12 s (configurable 5..60 s). */
    fun quietTimeoutSeconds(context: Context): Int =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getInt(QUIET_TIMEOUT, DEFAULT_QUIET_TIMEOUT_SECONDS)
            .coerceIn(MIN_QUIET_TIMEOUT_SECONDS, MAX_QUIET_TIMEOUT_SECONDS)

    fun setQuietTimeoutSeconds(context: Context, seconds: Int) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putInt(QUIET_TIMEOUT, seconds.coerceIn(MIN_QUIET_TIMEOUT_SECONDS, MAX_QUIET_TIMEOUT_SECONDS))
            .apply()
    }

    /** Stored choice: "en-IN" or "device". */
    fun sttLocaleChoice(context: Context): String {
        val raw = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(STT_LOCALE, LOCALE_EN_IN) ?: LOCALE_EN_IN
        return if (raw == LOCALE_DEVICE) LOCALE_DEVICE else LOCALE_EN_IN
    }

    /** Resolved recognition language tag: en-IN or the device default locale. */
    fun sttLocale(context: Context): String =
        if (sttLocaleChoice(context) == LOCALE_DEVICE) deviceLocaleTag() else LOCALE_EN_IN

    fun setSttLocale(context: Context, tag: String) {
        val normalized = if (tag.trim().equals(LOCALE_DEVICE, ignoreCase = true)) LOCALE_DEVICE else LOCALE_EN_IN
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(STT_LOCALE, normalized)
            .remove(CACHED_STT_LOCALE)
            .apply()
    }

    /** Cycles en-IN -> device default for accent/locale selection. */
    fun cycleSttLocale(context: Context): String {
        val next = if (sttLocaleChoice(context) == LOCALE_EN_IN) LOCALE_DEVICE else LOCALE_EN_IN
        setSttLocale(context, next)
        return next
    }

    fun sttLocaleLabel(context: Context): String =
        if (sttLocaleChoice(context) == LOCALE_DEVICE) "Device default (${deviceLocaleTag()})" else LOCALE_EN_IN

    private fun deviceLocaleTag(): String {
        val locale = Locale.getDefault()
        val language = locale.language.takeIf { it.isNotBlank() && it != "und" } ?: "en"
        return if (locale.country.isNotBlank()) "$language-${locale.country}" else language
    }

    /** 0 = manual confirm. 3 = optional 3-second countdown. */
    fun autoConfirmSeconds(context: Context): Int =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getInt(AUTO_CONFIRM, 0)

    fun setAutoConfirmSeconds(context: Context, seconds: Int) =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putInt(AUTO_CONFIRM, seconds.coerceIn(0, 10)).apply()
}
