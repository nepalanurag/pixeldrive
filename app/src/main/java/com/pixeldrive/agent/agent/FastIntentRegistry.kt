package com.pixeldrive.agent.agent

import android.content.Intent
import android.net.Uri
import android.provider.AlarmClock
import android.provider.CalendarContract
import android.provider.MediaStore
import android.provider.Settings
import java.util.Calendar
import java.util.Locale

/**
 * Pure description of a native Android intent built by the instant fast path.
 * Unit tests assert this structure without touching the Android runtime.
 */
data class FastIntentSpec(
    val action: String,
    val dataUri: String? = null,
    val packageName: String? = null,
    val extras: Map<String, Any?> = emptyMap(),
    val requiresConfirmation: Boolean = false,
) {
    fun toIntent(): Intent {
        val intent = Intent(action)
        if (!dataUri.isNullOrBlank()) intent.data = Uri.parse(dataUri)
        if (!packageName.isNullOrBlank()) intent.setPackage(packageName)
        for ((key, value) in extras) {
            when (value) {
                null -> Unit
                is String -> intent.putExtra(key, value)
                is Boolean -> intent.putExtra(key, value)
                is Int -> intent.putExtra(key, value)
                is Long -> intent.putExtra(key, value)
                is Array<*> -> intent.putExtra(key, value.filterIsInstance<String>().toTypedArray())
                else -> intent.putExtra(key, value.toString())
            }
        }
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return intent
    }
}

/**
 * Central registry for the zero-AI, zero-network instant fast path. It parses
 * built-in Android intents and user-stored shortcuts, and builds native intent
 * specs for [Tier1AExecutor]. All matching is deterministic and local.
 */
object FastIntentRegistry {
    private const val CALENDAR_EVENTS_URI = "content://com.android.calendar/events"

    private val version = Regex(
        """^(?:what(?:'s| is)?|which|show|tell me)(?: the)? android version(?: (?:is this|am i (?:running|on)|do i have))?\??$|^android version\??$|^(?:what )?android (?:version )?am i (?:running|on)\??$"""
    )
    private val versionPhrase = Regex(
        """^(?!.*\b(?:update|upgrade|install|download|open|tap|click|and|then)\b).*\b(?:android|os)\s+version\b.*$"""
    )
    private val battery = Regex(
        """^(?:what(?:'s| is)|show|check|tell me)(?: the| my)? battery(?: (?:level|percentage|percent|status))?\??$|^battery(?: (?:level|percentage|percent|status))?\??$|^how much battery(?: (?:do i have|is left|left))?\??$|^(?:is|are)\s+(?:my|the)\s+(?:phone|device|battery)\s+charging\??$|^am\s+i\s+charging\??$"""
    )
    private val batteryPhrase = Regex(
        """^(?!.*\b(?:open|go\s+to|settings|saver|usage|health|optimize|drain|and|then)\b).*\bbattery\b.*\b(?:percent(?:age)?|level|charge|charging|left)\b.*$"""
    )
    private val back = Regex("""^(?:(?:go|navigate|take me|press|come)\s+)?back(?:\s+(?:a|one)\s+(?:page|screen|step)|\s+up)?$|^previous\s+(?:page|screen)$""")
    private val home = Regex("""^(?:go|navigate|return|take me)(?: to)?(?: the)? home(?: screen)?$|^home(?: screen)?$|^press home$""")
    private val closeCurrent = Regex(
        """^(?:close|exit|quit)\s+(?:it|this|that|the\s+(?:app|camera|screen|window|page))$"""
    )
    private val open = Regex("""^(?:open|launch|start)\s+(?:the\s+)?(?:app\s+)?(.+?)(?:\s+app)?$""")
    private val showPhotos = Regex(
        """^(?:show|open|view|see|display)\s+(?:me\s+)?(?:the\s+|my\s+)?(?:photos?|pictures?|gallery|photo\s+gallery)$"""
    )
    private val mapsDirections = Regex(
        """^(?:(?:get|show|give(?:\s+me)?|show\s+me)\s+)?(?:the\s+)?(?:(walking|driving|biking|cycling|transit)\s+)?(?:directions|route)\s+to\s+(?:the\s+)?(.+?)(?:\s+on\s+(?:google\s+)?maps)?$""" +
            """|^(?:navigate|drive|(walk)|take\s+me)\s+to\s+(?:the\s+)?(.+?)(?:\s+on\s+(?:google\s+)?maps)?$""" +
            """|^how\s+do\s+i\s+get\s+to\s+(?:the\s+)?(.+?)(?:\s+on\s+(?:google\s+)?maps)?$""" +
            """|^go\s+to\s+the\s+(library|cafe|coffee\s+shop|restaurant|store|grocery\s+store|pharmacy|hospital|park|museum|airport|gym|bank|station|mall|bakery|hotel|bar|market)$"""
    )
    private val mapsSearch = Regex(
        """^(?:find|search(?:\s+for)?|look\s+up)\s+(?:the\s+)?(.+?)\s+(?:on|in)\s+(?:google\s+)?maps$""" +
            """|^(?:open\s+)?(?:google\s+)?maps\s+(?:to|for)\s+(.+)$""" +
            """|^go\s+to\s+(?:the\s+)?(.+?)\s+on\s+(?:google\s+)?maps$"""
    )
    private val notificationPanel = Regex(
        """^(?:go\s+to|open|show|pull\s+down|bring\s+up)(?:\s+the)?\s+(?:notification\s+(?:panel|shade)|notifications?|shade)$"""
    )
    private val quickSettings = Regex(
        """^(?:go\s+to|open|show|pull\s+down|bring\s+up)(?:\s+the)?\s+(?:quick\s+settings(?:\s+panel)?|qs\s+panel)$"""
    )
    private val recents = Regex(
        """^(?:(?:go\s+to|open|show|view)(?:\s+the)?\s+)?(?:recent\s+apps?|recents?)$"""
    )
    private val clearAllApps = Regex(
        """^(?:clear|close|dismiss|kill|swipe\s+away)\s+(?:all\s+(?:the\s+)?|my\s+|every\s+)?(?:active\s+|open\s+|running\s+|recent\s+|background\s+)?apps$"""
    )
    private val lockScreen = Regex(
        """^lock$|^lock\s+(?:the\s+)?(?:screen|phone|device)$|^lock\s+my\s+phone$"""
    )
    private val screenshot = Regex(
        """^(?:take|capture|grab|get)\s+(?:a\s+)?screenshot$|^screenshot$"""
    )
    private val mediaPause = Regex(
        """^(?:pause|pause\s+(?:the\s+)?(?:video|music|song|audio|playback|media))$"""
    )
    private val mediaPlay = Regex(
        """^(?:play|resume|play\s+(?:the\s+)?(?:video|music|song|audio|playback|media)|resume\s+(?:the\s+)?(?:video|music|song|audio|playback|media))$"""
    )
    private val mediaPlayPause = Regex(
        """^(?:play\s+pause|play\s+or\s+pause|toggle\s+(?:play|playback|media))$"""
    )
    private val mediaNext = Regex(
        """^(?:next\s+(?:track|song|music|audio|media|playback)|skip\s+(?:track|song|music|audio)|skip\s+to\s+(?:the\s+)?next\s+(?:track|song|music)|go\s+to\s+(?:the\s+)?next\s+(?:track|song|music))$"""
    )
    private val mediaPrevious = Regex(
        """^(?:(?:previous|prev)\s+(?:track|song|music|audio|media|playback)|(?:go\s+)?back\s+(?:to\s+)?(?:the\s+)?(?:previous|prev)\s+(?:track|song|music)|go\s+to\s+(?:the\s+)?(?:previous|prev)\s+(?:track|song|music))$"""
    )
    private val settingsPage = Regex(
        """^(?:(?:go\s+to|open|show|launch)\s+)?(?:the\s+)?(?:system\s+)?(wi-?fi|bluetooth|display|sound|volume|battery\s+saver|battery(?:\s+usage)?|apps?|applications?|location(?:\s+services)?|gps|security|accessibility|about\s+(?:phone|device)|device\s+info|data\s+usage|night\s+display|night\s+light|nfc|settings)(?:\s+(?:settings|page|menu|app))?$"""
    )
    private val waCall = Regex("""^(?:call|phone|ring)\s+(.+?)\s+(?:on|with|via)\s+whatsapp$|^whatsapp\s+call\s+(.+)$|^call\s+whatsapp\s+(.+)$""")
    private val waChat = Regex("""^(?:message|text|chat with|chat|send (?:a )?(?:message|text) to|whatsapp)\s+(.+?)\s+(?:on|via|through)\s+whatsapp$|^whatsapp\s+(?:message|text|chat(?: with)?)\s+(.+)$""")
    private val timer = Regex("""^(?:set|start|create)?\s*(?:a\s+)?timer(?:\s+for)?\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)(?:\s+(\d+)\s*(seconds?|secs?|s))?$|^set\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*(second|sec|minute|min|hour|hr)s?\s+timer$""")
    private val showTimers = Regex("""^(?:show|open|view|see|list|check)\s+(?:my\s+|the\s+)?timers?$|^what\s+timers?\s+(?:do\s+i\s+have|are\s+running|are\s+set)$|^timers?$""")
    private val dismissTimer = Regex("""^(?:dismiss|cancel|stop|turn\s+off|kill)\s+(?:the\s+|my\s+)?timers?$""")
    private val setAlarm = Regex("""^(?:set|create|add)\s+(?:an?\s+)?alarm(?:\s+for)?\s+(.+)$|^wake\s+me\s+up\s+at\s+(.+)$""")
    private val showAlarms = Regex("""^(?:show|open|view|see|list|check)\s+(?:my\s+|the\s+)?alarms?$|^what\s+alarms?\s+(?:do\s+i\s+have|are\s+set)$|^alarms?$""")
    private val dismissAlarm = Regex("""^(?:dismiss|cancel|stop|turn\s+off|kill)\s+(?:the\s+|my\s+)?alarms?$""")
    private val flashlightOn = Regex("""^(?:turn\s+on|switch\s+on|enable)\s+(?:the\s+)?(?:flashlight|torch)$|^(?:flashlight|torch)\s+on$""")
    private val flashlightOff = Regex("""^(?:turn\s+off|switch\s+off|disable)\s+(?:the\s+)?(?:flashlight|torch)$|^(?:flashlight|torch)\s+off$""")
    private val volumeUp = Regex("""^(?:turn\s+)?volume\s+up$|^(?:increase|raise|turn\s+up)\s+(?:the\s+)?volume$|^louder$|^turn\s+it\s+up$""")
    private val volumeDown = Regex("""^(?:turn\s+)?volume\s+down$|^(?:decrease|lower|turn\s+down)\s+(?:the\s+)?volume$|^quieter$|^turn\s+it\s+down$""")
    private val mute = Regex("""^mute$|^mute\s+(?:the\s+)?(?:volume|sound|audio)$|^silence$""")
    private val unmute = Regex("""^unmute$|^unmute\s+(?:the\s+)?(?:volume|sound|audio)$|^unsilence$""")
    private val setVolumePercent = Regex("""^(?:set\s+)?volume(?:\s+to)?\s+(\d{1,3})\s*(?:%|percent)?$""")
    private val ringerMode = Regex("""^(?:set\s+)?(?:ringer|phone)\s+(?:to\s+)?(silent|vibrate|normal|ring)$|^(silent|vibrate|ring|normal)\s+mode$""")
    private val callContact = Regex("""^(?:call|dial|phone)\s+(.+)$""")
    private val smsDraft = Regex("""^(?:text|sms)\s+(.+)$""")
    private val emailDraft = Regex("""^(?:send\s+(?:an?\s+)?)?(?:email|mail)\s+(?:to\s+)?(.+)$""")
    private val calendarVerb = Regex("""^(?:schedule|create|add|new|make)\s+(.+)$""")
    private val calendarEventPrefix = Regex("""^(?:calendar\s+)?event\s+""")
    private val calendarTime = Regex("""^(.+?)\s+(?:(today|tomorrow)\s+)?(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight)$""")
    private val videoCamera = Regex("""^(?:video\s+camera|open\s+video\s+camera|start\s+video\s+camera)$""")
    private val selfieCamera = Regex("""^(?:take\s+(?:a\s+)?selfie|capture\s+(?:a\s+)?selfie|selfie|front\s+camera\s+selfie)$""")
    private val internetPanel = Regex(
        """^(?:open\s+)?(?:internet|connectivity)\s+(?:panel|settings|quick\s+settings)$|""" +
            """^(?:turn\s+(?:on|off)|enable|disable)\s+wi-?fi$|^wi-?fi\s+panel$|^open\s+internet\s+panel$"""
    )
    private val bluetoothQuick = Regex(
        """^(?:turn\s+(?:on|off)|enable|disable)\s+bluetooth$|^bluetooth\s+panel$|^open\s+bluetooth\s+panel$"""
    )

    fun parse(
        raw: String,
        storedIntents: List<StoredIntent> = emptyList(),
        contacts: ContactIndex = ContactIndex.EMPTY,
        nowMillis: Long = System.currentTimeMillis(),
    ): InstantCommand? {
        val text = CommandParser.stripPolitePrefix(CommandParser.normalize(raw))
        if (text.isEmpty() || text.length > 160) return null

        // User-stored shortcuts and deep links win over generic built-ins.
        matchStored(text, storedIntents)?.let { return InstantCommand.StoredIntentMatch(it) }

        if (version.matches(text) || versionPhrase.matches(text)) return InstantCommand.AndroidVersion
        if (battery.matches(text) || batteryPhrase.matches(text)) return InstantCommand.BatteryLevel
        if (back.matches(text)) return InstantCommand.GoBack
        if (home.matches(text) || closeCurrent.matches(text)) return InstantCommand.GoHome
        if (notificationPanel.matches(text)) return InstantCommand.NotificationPanel
        if (quickSettings.matches(text)) return InstantCommand.QuickSettings
        if (clearAllApps.matches(text)) return InstantCommand.ClearAllApps
        if (recents.matches(text)) return InstantCommand.Recents
        if (lockScreen.matches(text)) return InstantCommand.LockScreen
        if (screenshot.matches(text)) return InstantCommand.TakeScreenshot
        if (mediaPause.matches(text)) return InstantCommand.MediaControl(MediaAction.PAUSE)
        if (mediaPlay.matches(text)) return InstantCommand.MediaControl(MediaAction.PLAY)
        if (mediaPlayPause.matches(text)) return InstantCommand.MediaControl(MediaAction.PLAY_PAUSE)
        if (mediaNext.matches(text)) return InstantCommand.MediaControl(MediaAction.NEXT)
        if (mediaPrevious.matches(text)) return InstantCommand.MediaControl(MediaAction.PREVIOUS)

        // Alarms and timers.
        if (showTimers.matches(text)) return InstantCommand.ShowTimers
        if (dismissTimer.matches(text)) return InstantCommand.DismissTimer
        if (showAlarms.matches(text)) return InstantCommand.ShowAlarms
        if (dismissAlarm.matches(text)) return InstantCommand.DismissAlarm
        setAlarm.matchEntire(text)?.let { m ->
            val timeText = m.groupValues[1].ifBlank { m.groupValues[2] }.trim()
            parseTimeOfDay(timeText)?.let { (hour, minute) ->
                return InstantCommand.SetAlarm(hour, minute)
            }
        }
        parseTimer(text)?.let { return it }

        // System controls.
        if (flashlightOn.matches(text)) return InstantCommand.Flashlight(true)
        if (flashlightOff.matches(text)) return InstantCommand.Flashlight(false)
        if (volumeUp.matches(text)) return InstantCommand.Volume(VolumeAction.UP)
        if (volumeDown.matches(text)) return InstantCommand.Volume(VolumeAction.DOWN)
        if (mute.matches(text)) return InstantCommand.Volume(VolumeAction.MUTE)
        if (unmute.matches(text)) return InstantCommand.Volume(VolumeAction.UNMUTE)
        setVolumePercent.matchEntire(text)?.let { m ->
            val percent = m.groupValues[1].toIntOrNull()
            if (percent != null && percent in 0..100) return InstantCommand.SetVolumePercent(percent)
        }
        ringerMode.matchEntire(text)?.let { m ->
            val rawMode = m.groupValues[1].ifBlank { m.groupValues[2] }
            val mode = when (rawMode) {
                "silent" -> RingerModeAction.SILENT
                "vibrate" -> RingerModeAction.VIBRATE
                else -> RingerModeAction.NORMAL
            }
            return InstantCommand.RingerMode(mode)
        }

        // Connectivity panels.
        if (internetPanel.matches(text)) return InstantCommand.InternetPanel
        if (bluetoothQuick.matches(text)) return InstantCommand.OpenSettings(SettingsPage.BLUETOOTH)

        settingsPage.matchEntire(text)?.let { m ->
            return InstantCommand.OpenSettings(settingsPageFor(m.groupValues[1]))
        }

        // Messaging and calling.
        waCall.matchEntire(text)?.let { m ->
            val who = (m.groupValues[1].ifBlank { m.groupValues[2].ifBlank { m.groupValues[3] } }).trim()
            if (who.isNotBlank()) return InstantCommand.WhatsAppCall(who)
        }
        waChat.matchEntire(text)?.let { m ->
            val who = (m.groupValues[1].ifBlank { m.groupValues[2] }).trim()
            if (who.isNotBlank()) return InstantCommand.WhatsAppChat(who)
        }
        parseSms(text, contacts, raw)?.let { return it }
        parseEmail(text, contacts)?.let { return it }
        callContact.matchEntire(text)?.let { m ->
            val who = m.groupValues[1].trim()
            if (who.isNotBlank() && who.length <= 60 && !containsMultiStepConnector(who) && !who.contains("whatsapp")) {
                return InstantCommand.CallContact(who)
            }
        }

        // Calendar and camera modes.
        parseCalendarEvent(text, nowMillis)?.let { return it }
        if (videoCamera.matches(text)) return InstantCommand.VideoCamera
        if (selfieCamera.matches(text)) return InstantCommand.SelfieCamera

        if (showPhotos.matches(text)) return InstantCommand.OpenApp("photos")
        mapsDirections.matchEntire(text)?.let { m ->
            val modeWord = m.groupValues[1].ifBlank { m.groupValues[3] }.lowercase(Locale.ROOT)
            val travelMode = when (modeWord) {
                "walking", "walk" -> "walking"
                "biking", "cycling" -> "bicycling"
                "driving" -> "driving"
                "transit" -> "transit"
                else -> null
            }
            val rawPlace = listOf(m.groupValues[2], m.groupValues[4], m.groupValues[5], m.groupValues[6])
                .firstOrNull { it.isNotBlank() }?.trim().orEmpty()
            val place = rawPlace.replace(Regex("""(?i)\s+(?:by\s+foot|on\s+foot|walking)$"""), "").trim()
            val finalMode = travelMode ?: if (rawPlace.contains(Regex("""(?i)\b(?:by\s+foot|on\s+foot|walking)\b"""))) "walking" else null
            if (place.isNotBlank() && !containsMultiStepConnector(place) && !DeicticResolver.isDeicticPlace(place)) {
                return InstantCommand.NavigateMaps(place, directions = true, travelMode = finalMode)
            }
        }
        mapsSearch.matchEntire(text)?.let { m ->
            val place = (1..3).map { m.groupValues[it] }.firstOrNull { it.isNotBlank() }?.trim().orEmpty()
            if (place.isNotBlank() && !containsMultiStepConnector(place) && !DeicticResolver.isDeicticPlace(place)) {
                return InstantCommand.NavigateMaps(place, directions = false)
            }
        }
        open.matchEntire(text)?.let { m ->
            val target = m.groupValues[1].trim()
            if (target.isNotBlank() && target.length <= 48 && !containsMultiStepConnector(target)) {
                return InstantCommand.OpenApp(target)
            }
        }
        return null
    }

    private fun containsMultiStepConnector(text: String): Boolean =
        text.contains(" and ") || text.contains(" then ") || text.contains(" after that ")

    /** Exact normalized trigger/alias match against the in-RAM stored intents. */
    fun matchStored(text: String, storedIntents: List<StoredIntent>): StoredIntent? {
        if (storedIntents.isEmpty()) return null
        val normalized = CommandParser.normalize(text)
        if (normalized.isEmpty()) return null
        var best: StoredIntent? = null
        var bestLength = -1
        for (intent in storedIntents) {
            val triggers = buildList {
                add(intent.trigger)
                addAll(intent.aliases)
            }
            for (trigger in triggers) {
                val t = CommandParser.normalize(trigger)
                if (t.isNotEmpty() && t == normalized && t.length > bestLength) {
                    best = intent
                    bestLength = t.length
                }
            }
        }
        return best
    }

    /** Builds a native intent description for commands that launch an Android intent. */
    fun buildIntentSpec(
        command: InstantCommand,
        contacts: ContactIndex = ContactIndex.EMPTY,
        deepLinkResolver: ((String) -> DeepLinkMatch?)? = null,
    ): FastIntentSpec? = when (command) {
        is InstantCommand.SetTimer -> FastIntentSpec(
            action = AlarmClock.ACTION_SET_TIMER,
            extras = mapOf(
                AlarmClock.EXTRA_LENGTH to command.seconds,
                AlarmClock.EXTRA_MESSAGE to command.label,
                AlarmClock.EXTRA_SKIP_UI to true,
            ),
        )
        InstantCommand.ShowTimers -> FastIntentSpec(AlarmClock.ACTION_SHOW_TIMERS)
        InstantCommand.DismissTimer -> FastIntentSpec(AlarmClock.ACTION_DISMISS_TIMER)
        is InstantCommand.SetAlarm -> FastIntentSpec(
            action = AlarmClock.ACTION_SET_ALARM,
            extras = mapOf(
                AlarmClock.EXTRA_HOUR to command.hour,
                AlarmClock.EXTRA_MINUTES to command.minute,
                AlarmClock.EXTRA_SKIP_UI to true,
            ),
        )
        InstantCommand.ShowAlarms -> FastIntentSpec(AlarmClock.ACTION_SHOW_ALARMS)
        InstantCommand.DismissAlarm -> FastIntentSpec(
            action = AlarmClock.ACTION_DISMISS_ALARM,
            extras = mapOf(AlarmClock.EXTRA_ALARM_SEARCH_MODE to AlarmClock.ALARM_SEARCH_MODE_NEXT),
        )
        is InstantCommand.CallContact -> contacts.phone(command.contact)?.let { dialSpec(it) }
        is InstantCommand.SmsDraft -> contacts.phone(command.contact)?.let { smsSpec(it, command.message) }
        is InstantCommand.EmailDraft -> contacts.email(command.contact)?.let { emailSpec(it, command.subject, command.body) }
        is InstantCommand.CalendarEvent -> FastIntentSpec(
            action = Intent.ACTION_INSERT,
            dataUri = CALENDAR_EVENTS_URI,
            extras = mapOf(
                CalendarContract.Events.TITLE to command.title,
                CalendarContract.EXTRA_EVENT_BEGIN_TIME to command.startMillis,
                CalendarContract.EXTRA_EVENT_END_TIME to command.endMillis,
            ),
        )
        InstantCommand.VideoCamera -> FastIntentSpec(MediaStore.INTENT_ACTION_VIDEO_CAMERA)
        InstantCommand.SelfieCamera -> FastIntentSpec(
            action = MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA,
            extras = mapOf(
                "android.intent.extras.CAMERA_FACING" to 1,
                "android.intent.extras.LENS_FACING_FRONT" to 1,
                "android.intent.extra.USE_FRONT_CAMERA" to true,
            ),
        )
        is InstantCommand.NavigateMaps -> mapsSpec(command.query, command.directions)
        InstantCommand.InternetPanel -> FastIntentSpec(Settings.Panel.ACTION_INTERNET_CONNECTIVITY)
        is InstantCommand.OpenSettings -> if (command.page == SettingsPage.BLUETOOTH) {
            FastIntentSpec(Settings.ACTION_BLUETOOTH_SETTINGS)
        } else null
        is InstantCommand.StoredIntentMatch -> {
            val stored = command.intent
            val deepLink = if (stored.action == Intent.ACTION_VIEW && !stored.dataUri.isNullOrBlank()) {
                deepLinkResolver?.invoke(stored.dataUri)
            } else null
            FastIntentSpec(
                action = stored.action,
                dataUri = stored.dataUri,
                packageName = stored.packageName ?: deepLink?.app?.packageName,
                extras = stored.extras,
                requiresConfirmation = stored.requiresConfirmation,
            )
        }
        else -> null
    }

    fun dialSpec(number: String): FastIntentSpec =
        FastIntentSpec(action = Intent.ACTION_DIAL, dataUri = "tel:${encodeUriPart(number)}")

    fun smsSpec(number: String, message: String): FastIntentSpec =
        FastIntentSpec(
            action = Intent.ACTION_SENDTO,
            dataUri = "smsto:${encodeUriPart(number)}",
            extras = mapOf("sms_body" to message),
        )

    fun emailSpec(address: String, subject: String?, body: String): FastIntentSpec {
        val extras = linkedMapOf<String, Any?>()
        if (!subject.isNullOrBlank()) extras[Intent.EXTRA_SUBJECT] = subject
        if (body.isNotBlank()) extras[Intent.EXTRA_TEXT] = body
        return FastIntentSpec(
            action = Intent.ACTION_SENDTO,
            dataUri = "mailto:${encodeUriPart(address)}",
            extras = extras,
        )
    }

    fun mapsSpec(query: String, directions: Boolean = true, travelMode: String? = null): FastIntentSpec =
        if (directions) {
            val modeParam = travelMode?.takeIf { it.isNotBlank() }?.let { "&travelmode=${encodeUriPart(it)}" }.orEmpty()
            FastIntentSpec(
                action = Intent.ACTION_VIEW,
                dataUri = "https://www.google.com/maps/dir/?api=1&destination=${encodeUriPart(query)}$modeParam",
            )
        } else {
            FastIntentSpec(action = Intent.ACTION_VIEW, dataUri = "geo:0,0?q=${encodeUriPart(query)}")
        }

    internal fun encodeUriPart(raw: String): String {
        val out = StringBuilder()
        for (byte in raw.toByteArray(Charsets.UTF_8)) {
            val value = byte.toInt() and 0xFF
            val ch = value.toChar()
            if (value < 128 && (ch.isLetterOrDigit() || ch in "-._~@+")) {
                out.append(ch)
            } else {
                out.append('%').append(String.format(Locale.ROOT, "%02X", value))
            }
        }
        return out.toString()
    }

    internal fun parseTimeOfDay(raw: String): Pair<Int, Int>? {
        val t = raw.trim().lowercase(Locale.ROOT).replace(Regex("\\s+"), " ")
        if (t == "noon") return 12 to 0
        if (t == "midnight") return 0 to 0
        val m = Regex("""^(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.?|p\.m\.?)?$""").matchEntire(t) ?: return null
        var hour = m.groupValues[1].toIntOrNull() ?: return null
        val minute = m.groupValues[2].ifBlank { "0" }.toIntOrNull() ?: return null
        if (minute !in 0..59) return null
        val suffix = m.groupValues[3].replace(".", "")
        if (suffix.isNotEmpty()) {
            if (hour !in 1..12) return null
            if (suffix == "am") {
                if (hour == 12) hour = 0
            } else {
                if (hour != 12) hour += 12
            }
        } else if (hour !in 0..23) {
            return null
        }
        return hour to minute
    }

    private fun parseTimer(text: String): InstantCommand.SetTimer? {
        val m = timer.matchEntire(text) ?: return null
        val groups = m.groupValues
        if (groups[5].isNotBlank()) {
            val seconds = CommandParser.durationSeconds(groups[5].toDouble(), groups[6])
            if (seconds !in 1..86_400) return null
            return InstantCommand.SetTimer(seconds, "Timer")
        }
        val seconds = CommandParser.durationSeconds(groups[1].toDouble(), groups[2]) +
            if (groups[3].isNotBlank()) groups[3].toInt() else 0
        if (seconds !in 1..86_400) return null
        return InstantCommand.SetTimer(seconds, "Timer")
    }

    private fun parseSms(text: String, contacts: ContactIndex, raw: String = text): InstantCommand.SmsDraft? {
        val m = smsDraft.matchEntire(text) ?: return null
        val rest = m.groupValues[1].trim()
        if (rest.isEmpty() || containsAppSpecifier(rest)) return null
        val rawRest = smsDraft.matchEntire(raw.trim())?.groupValues?.get(1)?.trim() ?: rest
        val (recipient, message) = splitRecipient(rest, contacts, rawRest)
        if (recipient.isBlank() || message.isBlank()) return null
        if (message.length > 500) return null
        return InstantCommand.SmsDraft(recipient, message)
    }

    private fun parseEmail(text: String, contacts: ContactIndex): InstantCommand.EmailDraft? {
        val m = emailDraft.matchEntire(text) ?: return null
        val rest = m.groupValues[1].trim()
        if (rest.isEmpty() || containsAppSpecifier(rest)) return null
        val (recipient, remainder) = splitRecipientAllowEmpty(rest, contacts)
        if (recipient.isBlank()) return null
        val hasAddress = recipient.contains("@")
        val knownContact = contacts.resolveUnique(recipient) != null
        val explicitAbout = remainder.trim().startsWith("about ")
        if (!hasAddress && !knownContact && !explicitAbout) return null
        var subject: String? = null
        var body = remainder.trim()
        val subjectMatch = Regex("""^subject\s+(.+?)(?:\s+body\s+(.+))?$""").matchEntire(body)
        if (subjectMatch != null) {
            subject = subjectMatch.groupValues[1].trim()
            body = subjectMatch.groupValues[2].trim()
        } else if (body.startsWith("about ")) {
            subject = body.removePrefix("about ").trim()
            body = ""
        }
        if (body.length > 1000 || (subject?.length ?: 0) > 200) return null
        return InstantCommand.EmailDraft(recipient, subject, body)
    }

    private fun containsAppSpecifier(rest: String): Boolean =
        Regex("""\b(?:on|via|through)\s+(?:whatsapp|telegram|signal|messenger|slack|gmail|outlook)\b""", RegexOption.IGNORE_CASE)
            .containsMatchIn(rest)

    private fun splitRecipient(rest: String, contacts: ContactIndex, rawRest: String = rest): Pair<String, String> {
        val (recipient, remainder) = splitRecipientAllowEmpty(rest, contacts, rawRest)
        return recipient to remainder.trim()
    }

    private fun splitRecipientAllowEmpty(rest: String, contacts: ContactIndex, rawRest: String = rest): Pair<String, String> {
        contacts.longestPrefixMatch(rest)?.let { (_, remainder) ->
            val matched = rest.substring(0, rest.length - remainder.length).trim()
            if (matched.isNotEmpty()) return matched to stripLeadIn(remainder.trim())
        }
        val words = rest.split(Regex("\\s+")).filter { it.isNotEmpty() }
        if (words.isEmpty()) return "" to ""
        if (words.first().contains("@")) {
            return words.first() to words.drop(1).joinToString(" ")
        }
        if (Regex("""^[+\d][\d\-()]{4,}$""").matches(words.first())) {
            return words.first() to words.drop(1).joinToString(" ")
        }
        val separator = Regex("""^(.+?)\s+(?:saying|that)\s+(.+)$""", RegexOption.IGNORE_CASE)
            .matchEntire(rest)
        if (separator != null) {
            val recipient = separator.groupValues[1].trim()
            val remainder = separator.groupValues[2].trim()
            if (recipient.isNotEmpty() && remainder.isNotEmpty()) {
                val anyMatch = contacts.resolve(recipient) != null
                if (!anyMatch || contacts.resolveUnique(recipient) != null) return recipient to remainder
                return "" to ""
            }
        }
        // Even with a populated contact index, keep clear single-word "text <Name> <msg>"
        // (when the second word is lowercase, avoiding splitting multi-word names like "Unknown Person")
        // and "email <Name> about <subject>" patterns so Tier 1A fails fast instead of hitting NPU.
        val firstWord = words.first()
        val rawWords = rawRest.split(Regex("\\s+")).filter { it.isNotEmpty() }
        val secondWordIsCapitalized = rawWords.size >= 2 && rawWords[1].firstOrNull()?.isUpperCase() == true
        val clearAbout = words.size >= 3 && words[1].equals("about", ignoreCase = true)
        val clearSingleWordSms = contacts.contacts.isNotEmpty() && words.size >= 2 && !secondWordIsCapitalized &&
            firstWord.matches(Regex("""^[a-z][a-z0-9._-]{1,28}$""", RegexOption.IGNORE_CASE)) &&
            firstWord.lowercase(Locale.ROOT) !in setOf("me", "my", "the", "a", "an", "that", "this", "it", "him", "her", "them", "someone")
        if (clearAbout || clearSingleWordSms) {
            return firstWord to stripLeadIn(words.drop(1).joinToString(" "))
        }
        if (contacts.contacts.isNotEmpty()) return "" to ""
        if (words.size == 1) return words.first() to ""
        return words.first() to words.drop(1).joinToString(" ")
    }

    private fun stripLeadIn(remainder: String): String =
        remainder.replaceFirst(Regex("""^(?:saying|that)\s+""", RegexOption.IGNORE_CASE), "").trim()

    private fun parseCalendarEvent(text: String, nowMillis: Long): InstantCommand.CalendarEvent? {
        var rest = text
        val verb = calendarVerb.matchEntire(rest)
        val hadVerb = verb != null
        if (verb != null) rest = verb.groupValues[1].trim()
        if (!hadVerb && !calendarEventPrefix.containsMatchIn(rest)) return null
        rest = rest.replaceFirst(Regex("""^(?:a|an)\s+"""), "")
        rest = rest.replaceFirst(calendarEventPrefix, "")
        val m = calendarTime.matchEntire(rest) ?: return null
        val title = m.groupValues[1].trim().trim('"', '\'')
        if (title.isEmpty() || title.length > 80) return null
        val dayOffset = if (m.groupValues[2] == "tomorrow") 1 else 0
        val (hour, minute) = parseTimeOfDay(m.groupValues[3]) ?: return null
        val cal = Calendar.getInstance()
        cal.timeInMillis = nowMillis
        cal.set(Calendar.HOUR_OF_DAY, hour)
        cal.set(Calendar.MINUTE, minute)
        cal.set(Calendar.SECOND, 0)
        cal.set(Calendar.MILLISECOND, 0)
        cal.add(Calendar.DAY_OF_YEAR, dayOffset)
        if (dayOffset == 0 && cal.timeInMillis <= nowMillis) cal.add(Calendar.DAY_OF_YEAR, 1)
        val start = cal.timeInMillis
        return InstantCommand.CalendarEvent(title, start, start + 60 * 60 * 1000L)
    }

    private fun settingsPageFor(word: String): SettingsPage = when {
        word.startsWith("wi") -> SettingsPage.WIFI
        word.startsWith("bluetooth") -> SettingsPage.BLUETOOTH
        word == "display" -> SettingsPage.DISPLAY
        word.startsWith("sound") || word.startsWith("volume") -> SettingsPage.SOUND
        word.startsWith("battery saver") -> SettingsPage.BATTERY_SAVER
        word.startsWith("battery") -> SettingsPage.BATTERY
        word.startsWith("app") -> SettingsPage.APPS
        word.startsWith("location") || word == "gps" -> SettingsPage.LOCATION
        word == "security" -> SettingsPage.SECURITY
        word == "accessibility" -> SettingsPage.ACCESSIBILITY
        word.startsWith("about") || word.startsWith("device info") -> SettingsPage.ABOUT_PHONE
        word.startsWith("data usage") -> SettingsPage.DATA_USAGE
        word.startsWith("night") -> SettingsPage.NIGHT_DISPLAY
        word == "nfc" -> SettingsPage.NFC
        else -> SettingsPage.GENERAL
    }
}
