package com.pixeldrive.agent.agent

import android.accessibilityservice.AccessibilityService
import android.content.ActivityNotFoundException
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.session.MediaSessionManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.ContactsContract
import android.provider.Settings
import android.util.Log
import android.view.KeyEvent
import com.pixeldrive.agent.system.PixelDriveWindows

/** Executes deterministic Tier 1A commands in 1 to 50 ms with zero AI calls. */
class Tier1AExecutor(
    private val ax: PixelDriveWindows,
    private val embedder: ((String) -> FloatArray)? = null,
    private val overlayHider: ((Boolean) -> Unit)? = null,
) {
    data class Result(val success: Boolean, val message: String, val startedApp: String? = null)

    private val packageManager get() = ax.packageManager
    private val context get() = ax as android.content.Context
    // Always read the live singleton so apps installed later are immediately launchable.
    private val index: PhoneIndex get() = PhoneIndex.get(ax)

    fun execute(command: InstantCommand): Result {
        if (SecurityGuardrails.isDeniedForeground(ax.foregroundPackage(), ax.isForegroundDenied())) {
            return Result(false, "This app is blocked by security guardrails.")
        }
        return when (command) {
            InstantCommand.AndroidVersion ->
                Result(true, "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
            InstantCommand.BatteryLevel -> {
                val bm = context.getSystemService(BatteryManager::class.java)
                val sticky = context.registerReceiver(null, android.content.IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                val rawLevel = sticky?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
                val rawScale = sticky?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
                val pctFromIntent = if (rawLevel >= 0 && rawScale > 0) (rawLevel * 100) / rawScale else -1
                val pct = (bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: -1)
                    .takeIf { it in 0..100 } ?: pctFromIntent
                val status = sticky?.getIntExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_UNKNOWN)
                    ?: BatteryManager.BATTERY_STATUS_UNKNOWN
                val plugged = sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
                val msg = BatteryStatusFormatter.format(pct, status, plugged)
                if (msg != null) Result(true, msg) else Result(false, "Battery level is not available.")
            }
            InstantCommand.GoBack -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_BACK)
                Result(ok, if (ok) "Went back" else "Could not go back")
            }
            InstantCommand.GoHome -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_HOME)
                Result(ok, if (ok) "Home" else "Could not go home")
            }
            InstantCommand.NotificationPanel -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_NOTIFICATIONS)
                Result(ok, if (ok) "Notifications" else "Could not open notifications")
            }
            InstantCommand.QuickSettings -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_QUICK_SETTINGS)
                Result(ok, if (ok) "Quick settings" else "Could not open quick settings")
            }
            InstantCommand.Recents -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_RECENTS)
                Result(ok, if (ok) "Recent apps" else "Could not open recent apps")
            }
            InstantCommand.ClearAllApps -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_RECENTS)
                if (!ok) Result(false, "Could not open recent apps")
                else Result(true, "Opened recent apps")
            }
            InstantCommand.LockScreen -> {
                val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_LOCK_SCREEN)
                Result(ok, if (ok) "Locked" else "Could not lock the screen")
            }
            InstantCommand.TakeScreenshot -> takeScreenshot()
            is InstantCommand.OpenSettings -> openSettings(command.page)
            is InstantCommand.OpenApp -> openApp(command.query)
            is InstantCommand.NavigateMaps -> openMaps(command.query, command.directions, command.travelMode)
            is InstantCommand.WhatsAppChat -> whatsApp(command.contact, call = false)
            is InstantCommand.WhatsAppCall -> whatsApp(command.contact, call = true)
            is InstantCommand.SetTimer -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command),
                "Timer set for ${formatDuration(command.seconds)}",
                "No clock app can set a timer.",
            )
            InstantCommand.ShowTimers -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Timers", "No clock app can show timers.",
            )
            InstantCommand.DismissTimer -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Timer dismissed", "No clock app can dismiss the timer.",
            )
            is InstantCommand.SetAlarm -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command),
                "Alarm set for ${formatAlarm(command.hour, command.minute)}",
                "No clock app can set an alarm.",
            )
            InstantCommand.ShowAlarms -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Alarms", "No clock app can show alarms.",
            )
            InstantCommand.DismissAlarm -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Alarm dismissed", "No clock app can dismiss the alarm.",
            )
            is InstantCommand.CallContact -> dial(command.contact)
            is InstantCommand.SmsDraft -> smsDraft(command.contact, command.message)
            is InstantCommand.EmailDraft -> emailDraft(command.contact, command.subject, command.body)
            is InstantCommand.CalendarEvent -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Event draft", "No calendar app can open an event draft.",
            )
            is InstantCommand.Flashlight -> setTorch(command.on)
            is InstantCommand.Volume -> adjustVolume(command.action)
            is InstantCommand.SetVolumePercent -> setVolumePercent(command.percent)
            is InstantCommand.RingerMode -> setRingerMode(command.mode)
            InstantCommand.VideoCamera -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Video camera", "No video camera app is available.",
            )
            InstantCommand.SelfieCamera -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Selfie camera", "No camera app is available.",
            )
            InstantCommand.InternetPanel -> startSpecResult(
                FastIntentRegistry.buildIntentSpec(command), "Internet panel", "Could not open the internet panel.",
            )
            is InstantCommand.MediaControl -> mediaControl(command.action)
            is InstantCommand.StoredIntentMatch -> {
                val stored = command.intent
                val resolver: (String) -> DeepLinkMatch? = { uri ->
                    runCatching { StoredIntentStore.get(ax).resolveDeepLink(uri, stored.packageName) }.getOrNull()
                }
                startSpecResult(
                    FastIntentRegistry.buildIntentSpec(command, deepLinkResolver = resolver),
                    "Shortcut", "No app can run that shortcut.",
                )
            }
        }
    }

    private fun startSpecResult(spec: FastIntentSpec?, successMessage: String, failureMessage: String): Result =
        if (startSpec(spec)) Result(true, successMessage) else Result(false, failureMessage)

    private fun startSpec(spec: FastIntentSpec?): Boolean {
        if (spec == null) return false
        val pkg = spec.packageName
        if (!pkg.isNullOrBlank() && SecurityGuardrails.isDeniedPackage(pkg)) return false
        return start(spec.toIntent())
    }

    /**
     * Pure-JVM policy gating LauncherApps shortcut access behind `hasShortcutHostPermission()`.
     * When false (e.g., user keeps Gemini as default VoiceInteractionService), falls back cleanly
     * with zero SecurityException to DeepLinkRetriever / PhoneIndex / ACTION_VIEW / ACTION_SEND.
     */
    object LauncherShortcutPolicy {
        fun canQueryOrLaunch(hasShortcutHostPermission: Boolean): Boolean = hasShortcutHostPermission
        fun shouldFallbackToStandardIntents(hasShortcutHostPermission: Boolean): Boolean = !hasShortcutHostPermission
    }

    fun tryLaunchAppShortcut(packageName: String, labelQuery: String): Boolean {
        if (SecurityGuardrails.isDeniedPackage(packageName)) return false
        val launcherApps = context.getSystemService(android.content.pm.LauncherApps::class.java) ?: return false
        val hasPerm = runCatching { launcherApps.hasShortcutHostPermission() }.getOrDefault(false)
        if (!LauncherShortcutPolicy.canQueryOrLaunch(hasPerm)) return false
        return try {
            val query = android.content.pm.LauncherApps.ShortcutQuery()
                .setPackage(packageName)
                .setQueryFlags(
                    android.content.pm.LauncherApps.ShortcutQuery.FLAG_MATCH_DYNAMIC or
                        android.content.pm.LauncherApps.ShortcutQuery.FLAG_MATCH_MANIFEST or
                        android.content.pm.LauncherApps.ShortcutQuery.FLAG_MATCH_PINNED,
                )
            val user = android.os.Process.myUserHandle()
            val shortcuts = launcherApps.getShortcuts(query, user).orEmpty()
            val needle = labelQuery.trim().lowercase(java.util.Locale.ROOT)
            val match = shortcuts.firstOrNull {
                it.shortLabel?.toString()?.lowercase(java.util.Locale.ROOT)?.contains(needle) == true ||
                    it.longLabel?.toString()?.lowercase(java.util.Locale.ROOT)?.contains(needle) == true
            } ?: return false
            launcherApps.startShortcut(packageName, match.id, null, null, user)
            true
        } catch (_: SecurityException) {
            false
        } catch (_: IllegalStateException) {
            false
        }
    }

    private fun takeScreenshot(): Result {
        if (overlayHider != null) {
            overlayHider.invoke(true)
            // Give WindowManager time to hide the floating pill before the capture.
            runCatching { Thread.sleep(40) }
        }
        val ok = ax.performGlobalAction(AccessibilityService.GLOBAL_ACTION_TAKE_SCREENSHOT)
        if (overlayHider != null) {
            Handler(Looper.getMainLooper()).postDelayed({ overlayHider.invoke(false) }, 250)
        }
        return if (ok) Result(true, "Screenshot") else Result(false, "Could not take a screenshot.")
    }

    private fun setTorch(on: Boolean): Result {
        val cm = context.getSystemService(CameraManager::class.java)
            ?: return Result(false, "Flashlight is unavailable.")
        val cameraId = runCatching {
            val ids = cm.cameraIdList
            val back = ids.firstOrNull { id ->
                val c = cm.getCameraCharacteristics(id)
                c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true &&
                    c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            }
            back ?: ids.firstOrNull { id ->
                cm.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            }
        }.getOrNull() ?: return Result(false, "This phone has no flashlight.")
        return try {
            cm.setTorchMode(cameraId, on)
            Log.i("PixelDriveApps", "Flashlight on=$on camera=$cameraId")
            Result(true, if (on) "Flashlight on" else "Flashlight off")
        } catch (e: Exception) {
            Log.w("PixelDriveApps", "Flashlight failed on=$on: ${e.javaClass.simpleName}: ${e.message}")
            Result(false, "Could not turn ${if (on) "on" else "off"} the flashlight.")
        }
    }

    private fun adjustVolume(action: VolumeAction): Result {
        val am = context.getSystemService(AudioManager::class.java)
            ?: return Result(false, "Audio controls are unavailable.")
        val ok = runCatching {
            when (action) {
                VolumeAction.UP -> am.adjustStreamVolume(
                    AudioManager.STREAM_MUSIC, AudioManager.ADJUST_RAISE, AudioManager.FLAG_SHOW_UI,
                )
                VolumeAction.DOWN -> am.adjustStreamVolume(
                    AudioManager.STREAM_MUSIC, AudioManager.ADJUST_LOWER, AudioManager.FLAG_SHOW_UI,
                )
                VolumeAction.MUTE -> am.adjustStreamVolume(
                    AudioManager.STREAM_MUSIC, AudioManager.ADJUST_MUTE, 0,
                )
                VolumeAction.UNMUTE -> am.adjustStreamVolume(
                    AudioManager.STREAM_MUSIC, AudioManager.ADJUST_UNMUTE, 0,
                )
            }
            true
        }.getOrDefault(false)
        val label = when (action) {
            VolumeAction.UP -> "Volume up"
            VolumeAction.DOWN -> "Volume down"
            VolumeAction.MUTE -> "Muted"
            VolumeAction.UNMUTE -> "Unmuted"
        }
        return if (ok) Result(true, label) else Result(false, "Could not change the volume.")
    }

    private fun setVolumePercent(percent: Int): Result {
        val am = context.getSystemService(AudioManager::class.java)
            ?: return Result(false, "Audio controls are unavailable.")
        val ok = runCatching {
            val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
            val target = Math.round(percent / 100f * max).coerceIn(0, max)
            am.setStreamVolume(AudioManager.STREAM_MUSIC, target, 0)
            true
        }.getOrDefault(false)
        return if (ok) Result(true, "Volume $percent%") else Result(false, "Could not set the volume.")
    }

    private fun setRingerMode(mode: RingerModeAction): Result {
        val am = context.getSystemService(AudioManager::class.java)
            ?: return Result(false, "Audio controls are unavailable.")
        return executeRingerMode(
            mode = mode,
            setRingerMode = { am.ringerMode = it },
            openSoundSettings = {
                start(Intent(RingerModeFallbackPolicy.settingsAction()).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            },
            log = { Log.w("PixelDriveApps", it) },
        )
    }

    private fun formatAlarm(hour: Int, minute: Int): String =
        String.format(java.util.Locale.US, "%02d:%02d", hour, minute)

    private fun mediaControl(action: MediaAction): Result {
        val label = when (action) {
            MediaAction.PLAY -> "Play"
            MediaAction.PAUSE -> "Pause"
            MediaAction.PLAY_PAUSE -> "Play/pause"
            MediaAction.NEXT -> "Next"
            MediaAction.PREVIOUS -> "Previous"
        }
        val audio = context.getSystemService(AudioManager::class.java)
        val app = BlindApp.forPackage(ax.foregroundPackage())
        val runner = MediaControlRunner(
            foregroundApp = { app },
            isMusicActive = { runCatching { audio?.isMusicActive == true }.getOrDefault(false) },
            dispatchKeyEvent = { keyCode, keyAction ->
                runCatching {
                    audio?.dispatchMediaKeyEvent(KeyEvent(keyAction, keyCode))
                    audio != null
                }.getOrDefault(false)
            },
            sessionHandled = { mediaSessionHandled() },
            fallback = { gesture -> dispatchBlindGesture(gesture) },
        )
        val outcome = runner.execute(action)
        Log.i(
            "PixelDriveApps",
            "MediaControl action=$action blind=${app != null} keyDispatched=${outcome.dispatched} " +
                "handled=${outcome.sessionHandled} fallback=${outcome.fallback?.type}",
        )
        return if (outcome.dispatched) Result(true, label) else Result(false, "Media control is unavailable.")
    }

    /**
     * Tell whether a media session is likely to receive the next/previous media key.
     * Returns null when the platform gives no usable signal, so the runner uses the
     * playback-state heuristic instead.
     */
    @Suppress("DEPRECATION")
    private fun mediaSessionHandled(): Boolean? {
        val msm = runCatching { context.getSystemService(MediaSessionManager::class.java) }.getOrNull()
        val activeSessionPackages: List<String>? = if (msm == null) {
            null
        } else {
            // Permission-free Session2 probe (available on Android 13 to 16).
            val tokens = runCatching { msm.session2Tokens }.getOrNull()
            if (!tokens.isNullOrEmpty()) {
                tokens.mapNotNull { it.packageName }
            } else {
                // Available when the app holds media-control or notification-listener access.
                runCatching { msm.getActiveSessions(null) }.getOrNull()?.mapNotNull { it.packageName }
            }
        }
        val audio = context.getSystemService(AudioManager::class.java)
        val playbackContentTypes = runCatching { audio?.activePlaybackConfigurations }.getOrNull()
            .orEmpty()
            .mapNotNull { config ->
                runCatching { config.audioAttributes }.getOrNull()
                    ?.takeIf { it.usage == AudioAttributes.USAGE_MEDIA }
                    ?.contentType
            }
        val app = BlindApp.forPackage(ax.foregroundPackage())
        val musicActive = runCatching { audio?.isMusicActive == true }.getOrDefault(false)
        val handled = MediaControls.sessionHandledFrom(activeSessionPackages, playbackContentTypes, app, musicActive)
        Log.i(
            "PixelDriveApps",
            "MediaSession probe sessions=$activeSessionPackages contentTypes=$playbackContentTypes " +
                "app=$app musicActive=$musicActive -> handled=$handled",
        )
        return handled
    }

    private fun dispatchBlindGesture(gesture: BlindGesture) {
        val geometry = ax.currentGeometry()
        val from = CoordinateMapper.toPixels(gesture.fromX, gesture.fromY, geometry) ?: return
        val to = CoordinateMapper.toPixels(gesture.toX, gesture.toY, geometry) ?: return
        when (gesture.type) {
            GestureType.SWIPE_UP, GestureType.SWIPE_DOWN ->
                ax.dispatchSwipe(from.x.toFloat(), from.y.toFloat(), to.x.toFloat(), to.y.toFloat(), gesture.durationMs)
            GestureType.DOUBLE_TAP -> ax.dispatchDoubleTap(from.x.toFloat(), from.y.toFloat())
            GestureType.TAP -> ax.dispatchTap(from.x.toFloat(), from.y.toFloat(), gesture.durationMs)
        }
    }

    private fun openApp(query: String): Result {
        val q = CommandParser.normalize(query).replace(Regex("""\b(app|application)\b"""), "").trim()
        if (q.isEmpty()) return Result(false, "Which app?")
        val match = index.resolveApp(q, embedder) { pkg -> SecurityGuardrails.isDeniedPackage(pkg) }
            ?: return Result(false, "I could not find an app called $query.")
        if (match.kind == AppMatchKind.SEMANTIC) {
            val visible = runCatching { ax.findNodeForAction(q, preferSwitch = false) }.getOrNull()
            if (visible != null && PhoneIndex.isExactVisibleRow(q, visible.label)) {
                Log.i("PixelDriveApps", "Deferring semantic app match '${q.take(40)}' to visible row '${visible.label.take(40)}'")
                return Result(false, "${visible.label} is visible on screen.")
            }
        }
        val app = match.app
        if (SecurityGuardrails.isDeniedPackage(app.packageName)) {
            return Result(false, "${app.label} is blocked by security guardrails.")
        }
        Log.i(
            "PixelDriveApps",
            "PhoneIndex '${q.take(40)}' -> ${app.label} (${app.packageName}) via ${match.kind} score=%.2f".format(match.score),
        )
        val opened = launchPackage(app) ?: return Result(false, "Could not open ${app.label}.")
        return Result(true, "Opened ${opened.first}", opened.second)
    }

    private fun openSettings(page: SettingsPage): Result {
        val destination = index.settingsFor(page)
            ?: return Result(false, "That Settings page is unavailable.")
        val intent = Intent(destination.action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val label = if (page == SettingsPage.GENERAL) destination.label else "${destination.label} settings"
        return if (start(intent)) Result(true, "Opened $label", "com.android.settings")
        else Result(false, "Could not open $label.")
    }

    private fun launchPackage(app: PhoneApp): Pair<String, String>? {
        val intent = packageManager.getLaunchIntentForPackage(app.packageName) ?: app.activityName?.let { activity ->
            Intent(Intent.ACTION_MAIN)
                .addCategory(Intent.CATEGORY_LAUNCHER)
                .setClassName(app.packageName, activity)
        } ?: return null
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED)
        return if (start(intent)) app.label to app.packageName else null
    }

    private fun openMaps(query: String, directions: Boolean = true, travelMode: String? = null): Result {
        val trimmed = query.trim()
        if (trimmed.isEmpty()) return Result(false, "Where should I navigate?")
        val maps = FastIntentRegistry.mapsSpec(trimmed, directions, travelMode).toIntent()
        val mapsPackage = index.resolveApp("maps", embedder)?.app?.packageName
        val pkgIntent = mapsPackage?.let { Intent(maps).setPackage(it) }
        val opened = (pkgIntent != null && start(pkgIntent)) || start(maps)
        val label = when {
            directions && travelMode == "walking" -> "Walking directions to $trimmed"
            directions -> "Directions to $trimmed"
            else -> "Searching $trimmed on Maps"
        }
        return if (opened) Result(true, label, mapsPackage)
        else Result(false, "No maps app is available.")
    }

    private fun dial(contact: String): Result {
        val number = ContactStore.get(context).phone(contact) ?: resolvePhone(contact)
            ?: return Result(false, "I could not find $contact.")
        val intent = FastIntentRegistry.dialSpec(number).toIntent()
        return if (start(intent)) Result(true, "Dialing $contact") else Result(false, "Could not open the dialer.")
    }

    private fun smsDraft(contact: String, message: String): Result {
        val number = ContactStore.get(context).phone(contact) ?: resolvePhone(contact)
            ?: return Result(false, "I could not find a phone number for $contact.")
        val spec = FastIntentRegistry.smsSpec(number, message)
        return if (startSpec(spec)) Result(true, "SMS draft to $contact")
        else Result(false, "No messaging app can open a draft.")
    }

    private fun emailDraft(contact: String, subject: String?, body: String): Result {
        val address = ContactStore.get(context).email(contact)
            ?: contact.takeIf { it.contains("@") }
            ?: return Result(false, "I could not find an email address for $contact.")
        val spec = FastIntentRegistry.emailSpec(address, subject, body)
        return if (startSpec(spec)) Result(true, "Email draft to $contact")
        else Result(false, "No email app can open a draft.")
    }

    private fun whatsApp(contact: String, call: Boolean): Result {
        val digits = (ContactStore.get(context).phone(contact) ?: resolvePhone(contact))
            ?.filter { it.isDigit() }
            ?: return Result(false, "I could not find a phone number for $contact.")
        if (digits.length < 5) return Result(false, "The phone number for $contact is not valid.")
        val action = if (call) "call" else "send"
        val uri = Uri.parse("whatsapp://$action?phone=$digits")
        val waPackage = index.resolveApp("whatsapp", embedder)?.app?.packageName
        if (waPackage != null) {
            val wa = Intent(Intent.ACTION_VIEW, uri).setPackage(waPackage).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            if (start(wa)) {
                return Result(true, if (call) "Calling $contact on WhatsApp" else "Opening WhatsApp chat with $contact")
            }
        }
        if (call) {
            val fallback = Intent(Intent.ACTION_DIAL, Uri.parse("tel:$digits")).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            if (start(fallback)) return Result(true, "Opening the dialer for $contact")
        }
        return Result(false, "WhatsApp is not available on this device.")
    }

    private fun resolvePhone(contact: String): String? {
        val raw = contact.trim()
        if (raw.isEmpty()) return null
        if (Regex("""^[+\d][\d\s\-()]{4,}$""").matches(raw)) return raw
        return try {
            val uri = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Phone.CONTENT_FILTER_URI, Uri.encode(raw))
            context.contentResolver.query(uri, arrayOf(ContactsContract.CommonDataKinds.Phone.NUMBER), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        } catch (_: SecurityException) {
            null
        }
    }

    private fun formatDuration(seconds: Int): String {
        val h = seconds / 3600
        val m = (seconds % 3600) / 60
        val s = seconds % 60
        return buildList {
            if (h > 0) add("$h hour${if (h == 1) "" else "s"}")
            if (m > 0) add("$m minute${if (m == 1) "" else "s"}")
            if (s > 0) add("$s second${if (s == 1) "" else "s"}")
        }.joinToString(" ")
    }

    private fun start(intent: Intent): Boolean = try {
        context.startActivity(intent)
        true
    } catch (_: ActivityNotFoundException) {
        false
    } catch (_: SecurityException) {
        false
    } catch (_: RuntimeException) {
        false
    }

    companion object {
        /** Production entry point used by setRingerMode(); kept pure for unit tests. */
        internal fun executeRingerMode(
            mode: RingerModeAction,
            setRingerMode: (Int) -> Unit,
            openSoundSettings: () -> Boolean,
            log: (String) -> Unit = {},
        ): Tier1AExecutor.Result = RingerModeFallbackPolicy.apply(mode, setRingerMode, openSoundSettings, log)
    }
}

/** Ringer-mode execution with the Do Not Disturb SecurityException fallback. */
internal object RingerModeFallbackPolicy {
    fun settingsAction(): String = Settings.ACTION_SOUND_SETTINGS

    private fun targetMode(mode: RingerModeAction): Int = when (mode) {
        RingerModeAction.SILENT -> AudioManager.RINGER_MODE_SILENT
        RingerModeAction.VIBRATE -> AudioManager.RINGER_MODE_VIBRATE
        RingerModeAction.NORMAL -> AudioManager.RINGER_MODE_NORMAL
    }

    private fun label(mode: RingerModeAction): String = when (mode) {
        RingerModeAction.SILENT -> "Silent mode"
        RingerModeAction.VIBRATE -> "Vibrate mode"
        RingerModeAction.NORMAL -> "Ring mode"
    }

    fun apply(
        mode: RingerModeAction,
        setRingerMode: (Int) -> Unit,
        openSoundSettings: () -> Boolean,
        log: (String) -> Unit = {},
    ): Tier1AExecutor.Result = try {
        setRingerMode(targetMode(mode))
        Tier1AExecutor.Result(true, label(mode))
    } catch (e: SecurityException) {
        log("Ringer mode=$mode denied: ${e.javaClass.simpleName}: ${e.message}")
        val opened = openSoundSettings()
        Tier1AExecutor.Result(false, message(mode, opened))
    } catch (e: RuntimeException) {
        log("Ringer mode=$mode failed: ${e.javaClass.simpleName}: ${e.message}")
        Tier1AExecutor.Result(false, "Could not change the ringer mode.")
    }

    fun message(mode: RingerModeAction, settingsOpened: Boolean): String {
        val prefix = when (mode) {
            RingerModeAction.SILENT -> "Silent mode needs Do Not Disturb access."
            RingerModeAction.VIBRATE -> "Vibrate mode needs Do Not Disturb access."
            RingerModeAction.NORMAL -> "Could not leave silent mode without Do Not Disturb access."
        }
        val suffix = if (settingsOpened) {
            " Opened Sound settings."
        } else {
            " Open Sound settings and allow Do Not Disturb access."
        }
        return prefix + suffix
    }
}

/** Pure formatter for 0-step BatteryManager queries (level + charging state). */
object BatteryStatusFormatter {
    fun format(percent: Int, status: Int, plugged: Int): String? {
        if (percent !in 0..100) return null
        val isCharging = status == android.os.BatteryManager.BATTERY_STATUS_CHARGING || plugged != 0
        val state = when {
            status == android.os.BatteryManager.BATTERY_STATUS_FULL -> "full"
            isCharging -> "charging"
            status == android.os.BatteryManager.BATTERY_STATUS_DISCHARGING ||
                status == android.os.BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "not charging"
            else -> null
        }
        return if (state != null) "Battery is at $percent% ($state)" else "Battery is at $percent%"
    }
}
