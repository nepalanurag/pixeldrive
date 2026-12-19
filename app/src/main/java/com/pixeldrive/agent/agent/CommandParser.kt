package com.pixeldrive.agent.agent

/** Deterministic Tier 1A commands that never touch an AI model. */
sealed interface InstantCommand {
    data object AndroidVersion : InstantCommand
    data object BatteryLevel : InstantCommand
    data object GoBack : InstantCommand
    data object GoHome : InstantCommand
    data object NotificationPanel : InstantCommand
    data object QuickSettings : InstantCommand
    data object Recents : InstantCommand
    data object LockScreen : InstantCommand
    data object TakeScreenshot : InstantCommand
    data class OpenSettings(val page: SettingsPage) : InstantCommand
    data class OpenApp(val query: String) : InstantCommand
    data class NavigateMaps(val query: String) : InstantCommand
    data class WhatsAppChat(val contact: String) : InstantCommand
    data class WhatsAppCall(val contact: String) : InstantCommand
    data class SetTimer(val seconds: Int, val label: String) : InstantCommand
    data object ShowTimers : InstantCommand
    data object DismissTimer : InstantCommand
    data class SetAlarm(val hour: Int, val minute: Int) : InstantCommand
    data object ShowAlarms : InstantCommand
    data object DismissAlarm : InstantCommand
    data class CallContact(val contact: String) : InstantCommand
    data class SmsDraft(val contact: String, val message: String) : InstantCommand
    data class EmailDraft(val contact: String, val subject: String? = null, val body: String = "") : InstantCommand
    data class CalendarEvent(val title: String, val startMillis: Long, val endMillis: Long) : InstantCommand
    data class Flashlight(val on: Boolean) : InstantCommand
    data class Volume(val action: VolumeAction) : InstantCommand
    data class SetVolumePercent(val percent: Int) : InstantCommand
    data class RingerMode(val mode: RingerModeAction) : InstantCommand
    data object VideoCamera : InstantCommand
    data object SelfieCamera : InstantCommand
    data object InternetPanel : InstantCommand
    data class MediaControl(val action: MediaAction) : InstantCommand
    data class StoredIntentMatch(val intent: StoredIntent) : InstantCommand
}

enum class MediaAction { PLAY, PAUSE, PLAY_PAUSE, NEXT, PREVIOUS }
enum class VolumeAction { UP, DOWN, MUTE, UNMUTE }
enum class RingerModeAction { SILENT, VIBRATE, NORMAL }

enum class SettingsPage {
    WIFI, BLUETOOTH, DISPLAY, SOUND, BATTERY, BATTERY_SAVER, APPS, GENERAL,
    LOCATION, SECURITY, ACCESSIBILITY, ABOUT_PHONE, DATA_USAGE, NIGHT_DISPLAY, NFC,
}

/**
 * Pure parser facade for Tier 1A instant commands. All built-in and stored
 * intent matching lives in [FastIntentRegistry]; anything unknown returns null
 * and escalates.
 */
object CommandParser {
    fun normalize(raw: String): String = raw.trim().lowercase()
        .replace(Regex("""[!?,.;:]+$"""), "")
        .replace(Regex("""\s+"""), " ")
        .trim()

    fun parse(
        raw: String,
        storedIntents: List<StoredIntent> = emptyList(),
        contacts: ContactIndex = ContactIndex.EMPTY,
        nowMillis: Long = System.currentTimeMillis(),
    ): InstantCommand? = FastIntentRegistry.parse(raw, storedIntents, contacts, nowMillis)

    fun durationSeconds(value: Double, unit: String): Int {
        val factor = when {
            unit.startsWith("h") -> 3600.0
            unit.startsWith("m") -> 60.0
            else -> 1.0
        }
        return Math.round(value * factor).toInt()
    }
}
