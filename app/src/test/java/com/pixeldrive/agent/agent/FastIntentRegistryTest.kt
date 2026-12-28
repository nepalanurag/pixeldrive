package com.pixeldrive.agent.agent

import android.content.Intent
import android.provider.AlarmClock
import android.provider.CalendarContract
import android.provider.MediaStore
import android.provider.Settings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.Calendar

class FastIntentRegistryTest {
    private val contacts = ContactIndex(
        listOf(
            ContactRecord("Mom", "+1 555 0102", "mom@example.com"),
            ContactRecord("Sam Carter", "+1 555 0100", "sam@example.com"),
            ContactRecord("Alice", "+1 555 0103", "alice@example.com"),
        )
    )

    @Test fun flashlightVolumeAndRingerParseInstantly() {
        assertEquals(InstantCommand.Flashlight(true), CommandParser.parse("turn on flashlight"))
        assertEquals(InstantCommand.Flashlight(false), CommandParser.parse("turn off flashlight"))
        assertEquals(InstantCommand.Flashlight(true), CommandParser.parse("flashlight on"))
        assertEquals(InstantCommand.Flashlight(false), CommandParser.parse("flashlight off"))
        assertEquals(InstantCommand.Flashlight(true), CommandParser.parse("turn on torch"))
        assertEquals(InstantCommand.Flashlight(false), CommandParser.parse("turn off torch"))

        assertEquals(InstantCommand.Volume(VolumeAction.UP), CommandParser.parse("volume up"))
        assertEquals(InstantCommand.Volume(VolumeAction.DOWN), CommandParser.parse("volume down"))
        assertEquals(InstantCommand.Volume(VolumeAction.UP), CommandParser.parse("louder"))
        assertEquals(InstantCommand.Volume(VolumeAction.DOWN), CommandParser.parse("quieter"))
        assertEquals(InstantCommand.Volume(VolumeAction.MUTE), CommandParser.parse("mute"))
        assertEquals(InstantCommand.Volume(VolumeAction.UNMUTE), CommandParser.parse("unmute"))
        assertEquals(InstantCommand.SetVolumePercent(50), CommandParser.parse("set volume to 50%"))
        assertEquals(InstantCommand.SetVolumePercent(100), CommandParser.parse("set volume to 100 percent"))
        assertEquals(InstantCommand.SetVolumePercent(0), CommandParser.parse("volume 0"))
        assertNull(CommandParser.parse("set volume to 101%"))
        assertEquals(InstantCommand.RingerMode(RingerModeAction.SILENT), CommandParser.parse("silent mode"))
        assertEquals(InstantCommand.RingerMode(RingerModeAction.VIBRATE), CommandParser.parse("vibrate mode"))
        assertEquals(InstantCommand.RingerMode(RingerModeAction.NORMAL), CommandParser.parse("ring mode"))
        // Existing Settings behavior stays intact.
        assertEquals(InstantCommand.OpenSettings(SettingsPage.SOUND), CommandParser.parse("volume"))
    }

    @Test fun alarmsTimersAndScreenshotParseInstantly() {
        assertEquals(InstantCommand.SetAlarm(7, 30), CommandParser.parse("set an alarm for 7:30 am"))
        assertEquals(InstantCommand.SetAlarm(20, 0), CommandParser.parse("set alarm for 8 pm"))
        assertEquals(InstantCommand.SetAlarm(0, 0), CommandParser.parse("set an alarm for 12 am"))
        assertEquals(InstantCommand.SetAlarm(12, 0), CommandParser.parse("set alarm for 12 pm"))
        assertEquals(InstantCommand.SetAlarm(19, 30), CommandParser.parse("set an alarm for 7:30 pm"))
        assertNull(CommandParser.parse("set an alarm for 25:00"))
        assertEquals(InstantCommand.ShowAlarms, CommandParser.parse("show alarms"))
        assertEquals(InstantCommand.DismissAlarm, CommandParser.parse("dismiss alarm"))
        assertEquals(InstantCommand.DismissAlarm, CommandParser.parse("turn off alarm"))
        assertEquals(InstantCommand.ShowTimers, CommandParser.parse("show timers"))
        assertEquals(InstantCommand.DismissTimer, CommandParser.parse("dismiss timer"))
        assertEquals(InstantCommand.DismissTimer, CommandParser.parse("stop timer"))
        assertEquals(InstantCommand.TakeScreenshot, CommandParser.parse("take a screenshot"))
        assertEquals(InstantCommand.TakeScreenshot, CommandParser.parse("screenshot"))
        assertEquals(InstantCommand.LockScreen, CommandParser.parse("lock screen"))
        assertEquals(InstantCommand.LockScreen, CommandParser.parse("lock my phone"))
    }

    @Test fun smsEmailAndDialerParseWithContactCache() {
        assertEquals(
            InstantCommand.SmsDraft("mom", "i'm on my way"),
            CommandParser.parse("text mom I'm on my way", contacts = contacts),
        )
        assertEquals(
            InstantCommand.SmsDraft("sam carter", "hello there"),
            CommandParser.parse("text Sam Carter hello there", contacts = contacts),
        )
        assertEquals(
            InstantCommand.SmsDraft("mom", "running late"),
            CommandParser.parse("sms mom running late", contacts = contacts),
        )
        assertNull(CommandParser.parse("text mom"))
        // Without contacts the first word is the recipient fallback.
        assertEquals(
            InstantCommand.SmsDraft("mom", "hello there"),
            CommandParser.parse("text mom hello there"),
        )

        assertEquals(
            InstantCommand.EmailDraft("alice", null, "hello there"),
            CommandParser.parse("email Alice hello there", contacts = contacts),
        )
        assertEquals(
            InstantCommand.EmailDraft("alice", "meeting", ""),
            CommandParser.parse("send an email to Alice about meeting", contacts = contacts),
        )
        assertEquals(
            InstantCommand.EmailDraft("bob@example.com", "hi", "hello"),
            CommandParser.parse("email bob@example.com subject hi body hello"),
        )
        assertNull(CommandParser.parse("email settings", contacts = contacts))

        assertEquals(InstantCommand.CallContact("mom"), CommandParser.parse("call Mom"))
        assertEquals(InstantCommand.CallContact("5551234"), CommandParser.parse("dial 5551234"))
        assertEquals(InstantCommand.WhatsAppCall("mom"), CommandParser.parse("call Mom on WhatsApp"))
    }

    @Test fun calendarCameraMapsAndConnectivityParseInstantly() {
        val cal = Calendar.getInstance()
        cal.set(2026, Calendar.JANUARY, 15, 10, 0, 0)
        cal.set(Calendar.MILLISECOND, 0)
        val now = cal.timeInMillis

        val meeting = CommandParser.parse("schedule meeting at 3 pm", nowMillis = now)
        assertTrue(meeting is InstantCommand.CalendarEvent)
        meeting as InstantCommand.CalendarEvent
        assertEquals("meeting", meeting.title)
        val start = Calendar.getInstance().apply { timeInMillis = meeting.startMillis }
        assertEquals(2026, start.get(Calendar.YEAR))
        assertEquals(Calendar.JANUARY, start.get(Calendar.MONTH))
        assertEquals(15, start.get(Calendar.DAY_OF_MONTH))
        assertEquals(15, start.get(Calendar.HOUR_OF_DAY))
        assertEquals(0, start.get(Calendar.MINUTE))
        assertEquals(60 * 60 * 1000L, meeting.endMillis - meeting.startMillis)

        val dentist = CommandParser.parse("create calendar event dentist tomorrow at 9:30 am", nowMillis = now)
        assertTrue(dentist is InstantCommand.CalendarEvent)
        dentist as InstantCommand.CalendarEvent
        assertEquals("dentist", dentist.title)
        val dentistStart = Calendar.getInstance().apply { timeInMillis = dentist.startMillis }
        assertEquals(16, dentistStart.get(Calendar.DAY_OF_MONTH))
        assertEquals(9, dentistStart.get(Calendar.HOUR_OF_DAY))
        assertEquals(30, dentistStart.get(Calendar.MINUTE))

        val nextDay = CommandParser.parse("schedule meeting at 9 am", nowMillis = now)
        assertTrue(nextDay is InstantCommand.CalendarEvent)
        val nextStart = Calendar.getInstance().apply { timeInMillis = (nextDay as InstantCommand.CalendarEvent).startMillis }
        assertEquals(16, nextStart.get(Calendar.DAY_OF_MONTH))
        assertEquals(9, nextStart.get(Calendar.HOUR_OF_DAY))

        // Camera recording is handled by the deterministic CameraCommandParser path.
        assertNull(CommandParser.parse("record a video"))
        assertNull(CommandParser.parse("record video"))
        assertEquals(
            AccessibilityGoal.Camera(CameraAction.START_RECORDING),
            AccessibilityGoalParser.parse("record a video"),
        )
        assertEquals(
            AccessibilityGoal.Camera(CameraAction.START_RECORDING),
            AccessibilityGoalParser.parse("record video"),
        )
        assertEquals(InstantCommand.VideoCamera, CommandParser.parse("video camera"))
        assertEquals(InstantCommand.VideoCamera, CommandParser.parse("open video camera"))
        assertEquals(InstantCommand.VideoCamera, CommandParser.parse("start video camera"))
        assertEquals(InstantCommand.SelfieCamera, CommandParser.parse("take a selfie"))
        assertEquals(InstantCommand.SelfieCamera, CommandParser.parse("selfie"))
        assertEquals(InstantCommand.NavigateMaps("central station", directions = true), CommandParser.parse("directions to central station"))
        assertEquals(InstantCommand.NavigateMaps("ferry building", directions = true), CommandParser.parse("get directions to Ferry Building"))
        assertEquals(InstantCommand.NavigateMaps("san francisco airport", directions = true), CommandParser.parse("take me to San Francisco Airport"))
        assertEquals(InstantCommand.NavigateMaps("airport", directions = true), CommandParser.parse("navigate to airport"))
        assertEquals(InstantCommand.NavigateMaps("starbucks", directions = false), CommandParser.parse("find Starbucks on Google Maps"))
        assertEquals(InstantCommand.NavigateMaps("coffee", directions = false), CommandParser.parse("search for coffee in Google Maps"))
        assertEquals(InstantCommand.InternetPanel, CommandParser.parse("open internet panel"))
        assertEquals(InstantCommand.InternetPanel, CommandParser.parse("turn on wifi"))
        assertEquals(InstantCommand.InternetPanel, CommandParser.parse("turn off wifi"))
        assertEquals(InstantCommand.InternetPanel, CommandParser.parse("enable wifi"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BLUETOOTH), CommandParser.parse("turn on bluetooth"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BLUETOOTH), CommandParser.parse("open bluetooth panel"))
        // Existing settings routes stay unchanged.
        assertEquals(InstantCommand.OpenSettings(SettingsPage.WIFI), CommandParser.parse("go to wifi settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BLUETOOTH), CommandParser.parse("go to bluetooth settings"))
    }

    @Test fun nativeIntentSpecsAreBuiltDeterministically() {
        val timer = FastIntentRegistry.buildIntentSpec(InstantCommand.SetTimer(90, "Timer"))!!
        assertEquals(AlarmClock.ACTION_SET_TIMER, timer.action)
        assertEquals(90, timer.extras[AlarmClock.EXTRA_LENGTH])
        assertEquals("Timer", timer.extras[AlarmClock.EXTRA_MESSAGE])
        assertEquals(true, timer.extras[AlarmClock.EXTRA_SKIP_UI])

        val alarm = FastIntentRegistry.buildIntentSpec(InstantCommand.SetAlarm(7, 30))!!
        assertEquals(AlarmClock.ACTION_SET_ALARM, alarm.action)
        assertEquals(7, alarm.extras[AlarmClock.EXTRA_HOUR])
        assertEquals(30, alarm.extras[AlarmClock.EXTRA_MINUTES])
        assertEquals(true, alarm.extras[AlarmClock.EXTRA_SKIP_UI])
        assertEquals(AlarmClock.ACTION_SHOW_TIMERS, FastIntentRegistry.buildIntentSpec(InstantCommand.ShowTimers)!!.action)
        assertEquals(AlarmClock.ACTION_DISMISS_TIMER, FastIntentRegistry.buildIntentSpec(InstantCommand.DismissTimer)!!.action)
        assertEquals(AlarmClock.ACTION_SHOW_ALARMS, FastIntentRegistry.buildIntentSpec(InstantCommand.ShowAlarms)!!.action)
        assertEquals(AlarmClock.ACTION_DISMISS_ALARM, FastIntentRegistry.buildIntentSpec(InstantCommand.DismissAlarm)!!.action)

        val dial = FastIntentRegistry.buildIntentSpec(InstantCommand.CallContact("mom"), contacts)!!
        assertEquals(Intent.ACTION_DIAL, dial.action)
        assertEquals("tel:+1%20555%200102", dial.dataUri)

        val sms = FastIntentRegistry.buildIntentSpec(InstantCommand.SmsDraft("mom", "hi there"), contacts)!!
        assertEquals(Intent.ACTION_SENDTO, sms.action)
        assertEquals("smsto:+1%20555%200102", sms.dataUri)
        assertEquals("hi there", sms.extras["sms_body"])

        val email = FastIntentRegistry.buildIntentSpec(InstantCommand.EmailDraft("alice", "meeting", "hello"), contacts)!!
        assertEquals(Intent.ACTION_SENDTO, email.action)
        assertEquals("mailto:alice@example.com", email.dataUri)
        assertEquals("meeting", email.extras[Intent.EXTRA_SUBJECT])
        assertEquals("hello", email.extras[Intent.EXTRA_TEXT])

        val event = FastIntentRegistry.buildIntentSpec(
            InstantCommand.CalendarEvent("dentist", 1_000L, 3_601_000L)
        )!!
        assertEquals(Intent.ACTION_INSERT, event.action)
        assertEquals("content://com.android.calendar/events", event.dataUri)
        assertEquals("dentist", event.extras[CalendarContract.Events.TITLE])
        assertEquals(1_000L, event.extras[CalendarContract.EXTRA_EVENT_BEGIN_TIME])
        assertEquals(3_601_000L, event.extras[CalendarContract.EXTRA_EVENT_END_TIME])

        val video = FastIntentRegistry.buildIntentSpec(InstantCommand.VideoCamera)!!
        assertEquals(MediaStore.INTENT_ACTION_VIDEO_CAMERA, video.action)

        val selfie = FastIntentRegistry.buildIntentSpec(InstantCommand.SelfieCamera)!!
        assertEquals(MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA, selfie.action)
        assertEquals(1, selfie.extras["android.intent.extras.CAMERA_FACING"])
        assertEquals(true, selfie.extras["android.intent.extra.USE_FRONT_CAMERA"])

        val maps = FastIntentRegistry.buildIntentSpec(InstantCommand.NavigateMaps("central station", directions = true))!!
        assertEquals(Intent.ACTION_VIEW, maps.action)
        assertEquals("https://www.google.com/maps/dir/?api=1&destination=central%20station", maps.dataUri)

        val mapsSearch = FastIntentRegistry.buildIntentSpec(InstantCommand.NavigateMaps("starbucks", directions = false))!!
        assertEquals(Intent.ACTION_VIEW, mapsSearch.action)
        assertEquals("geo:0,0?q=starbucks", mapsSearch.dataUri)

        // Unresolved single-word SMS and "email X about Y" still route to Tier 1A so they fail fast instead of hitting NPU.
        assertEquals(
            InstantCommand.SmsDraft("testcontactqa", "running late"),
            FastIntentRegistry.parse("text TestContactQA running late", contacts = contacts),
        )
        assertEquals(
            InstantCommand.EmailDraft("testcontactqa", "test", ""),
            FastIntentRegistry.parse("email TestContactQA about test", contacts = contacts),
        )

        val internet = FastIntentRegistry.buildIntentSpec(InstantCommand.InternetPanel)!!
        assertEquals(Settings.Panel.ACTION_INTERNET_CONNECTIVITY, internet.action)
        val bluetooth = FastIntentRegistry.buildIntentSpec(InstantCommand.OpenSettings(SettingsPage.BLUETOOTH))!!
        assertEquals(Settings.ACTION_BLUETOOTH_SETTINGS, bluetooth.action)
    }

    @Test fun storedDeepLinkUsesLocalPhoneIndexPackage() {
        val index = PhoneIndex(
            listOf(
                PhoneApp(
                    "NewBank",
                    "com.example.newbank",
                    deepLinks = listOf(DeepLinkPattern("newbank", null, "com.example.newbank.Main")),
                ),
            ),
            PhoneIndex.defaultSettings(),
        )
        val stored = StoredIntent(
            trigger = "open my bank",
            action = Intent.ACTION_VIEW,
            dataUri = "newbank://account/123",
        )
        val spec = FastIntentRegistry.buildIntentSpec(
            InstantCommand.StoredIntentMatch(stored),
            deepLinkResolver = { uri -> index.resolveDeepLink(uri) },
        )
        assertNotNull(spec)
        assertEquals(Intent.ACTION_VIEW, spec!!.action)
        assertEquals("newbank://account/123", spec.dataUri)
        assertEquals("com.example.newbank", spec.packageName)

        val explicit = stored.copy(packageName = "com.example.explicit")
        val explicitSpec = FastIntentRegistry.buildIntentSpec(
            InstantCommand.StoredIntentMatch(explicit),
            deepLinkResolver = { uri -> index.resolveDeepLink(uri) },
        )
        assertEquals("com.example.explicit", explicitSpec!!.packageName)
    }

    @Test fun storedDeepLinkUsesInjectedResolver() {
        val stored = StoredIntent(
            trigger = "open my bank",
            action = Intent.ACTION_VIEW,
            dataUri = "newbank://account/123",
        )
        val spec = FastIntentRegistry.buildIntentSpec(
            InstantCommand.StoredIntentMatch(stored),
            deepLinkResolver = { uri ->
                if (uri == "newbank://account/123") {
                    DeepLinkMatch(
                        PhoneApp("NewBank", "com.example.newbank"),
                        DeepLinkPattern("newbank", null, "com.example.newbank.Main"),
                    )
                } else null
            },
        )
        assertNotNull(spec)
        assertEquals("com.example.newbank", spec!!.packageName)
    }

    @Test fun multiWordContactsUsePrefixAndTokenMatchingWithoutBlindFirstWordSplit() {
        val work = ContactIndex(
            listOf(
                ContactRecord("John Smith (Work)", "+1 555 0110", "john.work@example.com"),
            )
        )
        assertEquals(
            InstantCommand.SmsDraft("john smith", "hello there"),
            CommandParser.parse("text John Smith hello there", contacts = work),
        )
        assertEquals(
            InstantCommand.SmsDraft("smith", "hello there"),
            CommandParser.parse("text Smith hello there", contacts = work),
        )
        assertEquals(
            InstantCommand.EmailDraft("john smith", "meeting", ""),
            CommandParser.parse("email John Smith about meeting", contacts = work),
        )
        assertEquals(
            InstantCommand.SmsDraft("unknown person", "hello there"),
            CommandParser.parse("text Unknown Person saying hello there", contacts = work),
        )
        // With contacts loaded, an unresolved recipient without a separator must not be
        // split on the first word; the NPU agent handles it instead.
        assertNull(CommandParser.parse("text Unknown Person hello there", contacts = work))
        assertNull(CommandParser.parse("email Unknown Person hello there", contacts = work))
        assertNull(CommandParser.parse("email settings hello there", contacts = work))

        val ambiguous = ContactIndex(
            listOf(
                ContactRecord("John Smith (Work)", "+1 555 0110", "john.work@example.com"),
                ContactRecord("John Smith (Home)", "+1 555 0111", "john.home@example.com"),
            )
        )
        assertNull(CommandParser.parse("text John Smith hello there", contacts = ambiguous))
        assertNull(CommandParser.parse("text John Smith saying hello there", contacts = ambiguous))
        assertNull(CommandParser.parse("text John Smith that hello there", contacts = ambiguous))
        assertNull(CommandParser.parse("email John Smith hello there", contacts = ambiguous))
        assertNull(CommandParser.parse("email John Smith saying hello there", contacts = ambiguous))
    }

    @Test fun compoundConnectorsRejectFastIntentHijacking() {
        assertNull(CommandParser.parse("open camera then take a photo"))
        assertNull(CommandParser.parse("open camera after that take a photo"))
        assertNull(CommandParser.parse("navigate to airport then open camera"))
        assertNull(CommandParser.parse("call mom then text alice"))
        assertNull(CommandParser.parse("call mom after that text alice"))
        assertEquals(
            NpuAgentPrompt.CompoundOpen("camera", "take a photo"),
            NpuAgentPrompt.parseCompoundOpen("open camera then take a photo"),
        )
        assertEquals(
            AccessibilityGoal.Camera(CameraAction.SHUTTER),
            AccessibilityGoalParser.parse("take a photo"),
        )
    }

    @Test fun storedIntentsMatchAliasesAndKeepConfirmationPolicy() {
        val stored = StoredIntent(
            id = 7L,
            trigger = "open garage",
            aliases = listOf("garage door"),
            action = Intent.ACTION_VIEW,
            dataUri = "myapp://garage",
            packageName = "com.example.garage",
            extras = mapOf("source" to "pixel"),
            requiresConfirmation = true,
        )
        assertEquals(
            InstantCommand.StoredIntentMatch(stored),
            CommandParser.parse("open garage", storedIntents = listOf(stored)),
        )
        assertEquals(
            InstantCommand.StoredIntentMatch(stored),
            CommandParser.parse("Garage Door!", storedIntents = listOf(stored)),
        )
        assertNull(CommandParser.parse("garage door now", storedIntents = listOf(stored)))

        val spec = FastIntentRegistry.buildIntentSpec(InstantCommand.StoredIntentMatch(stored))!!
        assertEquals(Intent.ACTION_VIEW, spec.action)
        assertEquals("myapp://garage", spec.dataUri)
        assertEquals("com.example.garage", spec.packageName)
        assertEquals("pixel", spec.extras["source"])
        assertTrue(spec.requiresConfirmation)

        val decision = EscalationLadder.decide(
            "open garage", "com.android.launcher", storedIntents = listOf(stored),
        )
        assertEquals(Tier.TIER1A_INSTANT, decision.tier)
        assertTrue(decision.requiresConfirmation)
        assertEquals(ActionKind.OTHER_EXTERNAL, decision.confirmation!!.kind)

        val dialShortcut = stored.copy(
            id = 8L,
            trigger = "open gate",
            aliases = emptyList(),
            action = Intent.ACTION_DIAL,
            dataUri = "tel:123",
            requiresConfirmation = false,
        )
        val dialDecision = EscalationLadder.decide(
            "open gate", "com.android.launcher", storedIntents = listOf(dialShortcut),
        )
        assertTrue(dialDecision.requiresConfirmation)
        assertEquals(ActionKind.CALL, dialDecision.confirmation!!.kind)
    }

    @Test fun storedIntentCodecRoundTripsExtrasAndAliases() {
        val extras = mapOf("a" to "one", "b" to "two")
        assertEquals(extras, StoredIntentCodec.decodeExtras(StoredIntentCodec.encodeExtras(extras)))
        assertEquals(emptyMap<String, String>(), StoredIntentCodec.decodeExtras("not json"))
        val aliases = listOf("open garage", "garage door")
        assertEquals(aliases, StoredIntentCodec.decodeAliases(StoredIntentCodec.encodeAliases(aliases)))
        assertEquals(emptyList<String>(), StoredIntentCodec.decodeAliases(null))
    }

    @Test fun recentTurnsFormattingKeepsLastThreeCompactTurns() {
        val nodes = listOf(PickNode(1, "Send", "tap"))
        val turns = listOf(
            RecentTurn("first goal", "com.app.one", "ok: first outcome"),
            RecentTurn("second goal", "com.app.two", "ok: second outcome"),
            RecentTurn("third goal", "com.app.three", "failed: third outcome"),
            RecentTurn("message mom", "com.whatsapp", "ok: Opened WhatsApp chat"),
        )
        val prompt = NpuAgentPrompt.prompt(
            goal = "tell her I'm on my way",
            foregroundPackage = "com.whatsapp",
            nodes = nodes,
            history = emptyList(),
            installedApps = emptyList(),
            recentTurns = turns,
        )
        assertTrue(prompt.contains("Recent turns:"))
        assertFalse(prompt.contains("first goal"))
        assertTrue(prompt.contains("- goal: second goal | app: com.app.two | outcome: ok: second outcome"))
        assertTrue(prompt.contains("- goal: third goal | app: com.app.three | outcome: failed: third outcome"))
        assertTrue(prompt.contains("- goal: message mom | app: com.whatsapp | outcome: ok: Opened WhatsApp chat"))
        assertTrue(prompt.contains("Goal: tell her I'm on my way"))

        val noTurns = NpuAgentPrompt.prompt("open camera", "com.android.camera", nodes, emptyList())
        assertFalse(noTurns.contains("Recent turns:"))
    }

    @Test fun allSettingsPagesBuildIntentSpecsAndSafeOfflineAliasesParse() {
        val expectedActions = mapOf(
            SettingsPage.WIFI to Settings.ACTION_WIFI_SETTINGS,
            SettingsPage.BLUETOOTH to Settings.ACTION_BLUETOOTH_SETTINGS,
            SettingsPage.DISPLAY to Settings.ACTION_DISPLAY_SETTINGS,
            SettingsPage.SOUND to Settings.ACTION_SOUND_SETTINGS,
            SettingsPage.BATTERY to Intent.ACTION_POWER_USAGE_SUMMARY,
            SettingsPage.BATTERY_SAVER to Settings.ACTION_BATTERY_SAVER_SETTINGS,
            SettingsPage.APPS to Settings.ACTION_APPLICATION_SETTINGS,
            SettingsPage.GENERAL to Settings.ACTION_SETTINGS,
            SettingsPage.LOCATION to Settings.ACTION_LOCATION_SOURCE_SETTINGS,
            SettingsPage.SECURITY to Settings.ACTION_SECURITY_SETTINGS,
            SettingsPage.ACCESSIBILITY to Settings.ACTION_ACCESSIBILITY_SETTINGS,
            SettingsPage.ABOUT_PHONE to Settings.ACTION_DEVICE_INFO_SETTINGS,
            SettingsPage.DATA_USAGE to Settings.ACTION_DATA_USAGE_SETTINGS,
            SettingsPage.NIGHT_DISPLAY to Settings.ACTION_NIGHT_DISPLAY_SETTINGS,
            SettingsPage.NFC to Settings.ACTION_NFC_SETTINGS,
        )
        assertEquals(SettingsPage.entries.toSet(), expectedActions.keys)
        for ((page, expectedAction) in expectedActions) {
            val spec = FastIntentRegistry.buildIntentSpec(InstantCommand.OpenSettings(page))
            assertNotNull("Expected spec for $page", spec)
            assertEquals(expectedAction, spec!!.action)
            assertTrue(spec.isSafeToLaunch())
        }

        assertEquals(InstantCommand.OpenSettings(SettingsPage.BATTERY_SAVER), FastIntentRegistry.parse("open power saving"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.DATA_USAGE), FastIntentRegistry.parse("open mobile data"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.APPS), FastIntentRegistry.parse("open app info"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.ABOUT_PHONE), FastIntentRegistry.parse("about this phone"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.ABOUT_PHONE), FastIntentRegistry.parse("device information"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.SOUND), FastIntentRegistry.parse("sound and vibration"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.SOUND), FastIntentRegistry.parse("open audio settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.WIFI), FastIntentRegistry.parse("open wireless settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.DISPLAY), FastIntentRegistry.parse("open dark mode settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.DISPLAY), FastIntentRegistry.parse("open brightness settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.NIGHT_DISPLAY), FastIntentRegistry.parse("open blue light settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.SECURITY), FastIntentRegistry.parse("open lock screen settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.GENERAL), FastIntentRegistry.parse("open preferences"))
        // Ambiguous toggles must stay on the AccessibilityGoal path instead of opening Settings.
        assertNull(FastIntentRegistry.parse("turn on dark mode"))
        assertEquals(InstantCommand.LockScreen, FastIntentRegistry.parse("lock screen"))
    }

    @Test fun alarmsTimersMapsAndSmsEdgeCasesAreHardened() {
        assertEquals(InstantCommand.SetAlarm(7, 30), FastIntentRegistry.parse("alarm for 7:30 am"))
        assertEquals(InstantCommand.SetAlarm(20, 0), FastIntentRegistry.parse("set an alarm at 8 pm"))
        assertNull(FastIntentRegistry.parse("set a timer for 9999999999999 seconds"))
        assertNull(FastIntentRegistry.parse("set a timer for 1 minute 99999999999 seconds"))
        assertNull(FastIntentRegistry.parse("set a 9999999999999 second timer"))
        assertNull(FastIntentRegistry.parse("set a timer for 0 seconds"))

        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.SetTimer(0, "Timer")))
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.SetTimer(86_401, "Timer")))
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.SetAlarm(24, 0)))
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.SetAlarm(7, 60)))
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.CalendarEvent("  ", 1_000L, 2_000L)))
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.CalendarEvent("Meeting", 2_000L, 1_000L)))
        assertTrue(FastIntentRegistry.buildIntentSpec(InstantCommand.CalendarEvent("Meeting", 1_000L, 2_000L))!!.isSafeToLaunch())

        // buildIntentSpec preserves valid travelMode and mapsSpec strips invalid/injected modes.
        val walking = FastIntentRegistry.buildIntentSpec(
            InstantCommand.NavigateMaps("ferry building", directions = true, travelMode = "walking")
        )!!
        assertEquals(
            "https://www.google.com/maps/dir/?api=1&destination=ferry%20building&travelmode=walking",
            walking.dataUri,
        )
        val injectedMode = FastIntentRegistry.mapsSpec("ferry building", directions = true, travelMode = "walking&evil=1")
        assertEquals(
            "https://www.google.com/maps/dir/?api=1&destination=ferry%20building",
            injectedMode.dataUri,
        )
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.NavigateMaps("   ", directions = true)))
        assertEquals("hello%20world", FastIntentRegistry.encodeUriPart("hello world"))
        assertEquals("+1%20555%200102", FastIntentRegistry.encodeUriPart("+1 555 0102"))
        assertEquals("caf%C3%A9", FastIntentRegistry.encodeUriPart("café"))

        // Capitalized "Text" preserves raw casing so multi-word unknown recipients are not split blindly.
        assertNull(FastIntentRegistry.parse("Text Unknown Person hello there", contacts = contacts))
        assertNull(FastIntentRegistry.parse("please text Unknown Person hello there", contacts = contacts))
    }

    @Test fun parseRejectsBlankAmbiguousOversizedAndControlCharQueries() {
        for (bad in listOf(
            "",
            "   ",
            "open a",
            "open an",
            "open the",
            "open my",
            "open some",
            "open ---",
            "call ---",
            "whatsapp call ---",
            "open camera\u0000",
            "text mom hi\u0007",
            "open " + "a".repeat(520),
        )) {
            assertNull("Expected null for: $bad", FastIntentRegistry.parse(bad))
        }
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.SmsDraft("mom", "bad\u0000msg"), contacts))
        assertNull(FastIntentRegistry.buildIntentSpec(InstantCommand.EmailDraft("alice", "bad\u0000subj", "body"), contacts))
    }

    @Test fun unsafeActionsSchemesMalformedUrisAndUnresolvableTargetsAreBlocked() {
        val blockedActions = listOf(
            Intent.ACTION_CALL,
            "android.intent.action.CALL_PRIVILEGED",
            "android.intent.action.CALL_EMERGENCY",
            Intent.ACTION_DELETE,
            "android.intent.action.UNINSTALL_PACKAGE",
            "android.intent.action.INSTALL_PACKAGE",
            "android.intent.action.FACTORY_RESET",
            "android.intent.action.REBOOT",
            "android.app.action.ADD_DEVICE_ADMIN",
            "",
            "NOT_AN_ACTION",
        )
        for (action in blockedActions) {
            val stored = StoredIntent(trigger = "shortcut", action = action)
            assertNull("Expected blocked action: $action", FastIntentRegistry.buildIntentSpec(InstantCommand.StoredIntentMatch(stored)))
            assertFalse(FastIntentSpec(action = action).isSafeToLaunch())
        }

        val blockedUris = listOf(
            "javascript:alert(1)",
            "vbscript:msgbox(1)",
            "data:text/html,<script>alert(1)</script>",
            "file:///data/data/com.pixeldrive.agent/databases/x",
            "content://com.android.contacts/people",
            "content://com.android.calendar/events",
            "intent://scan/#Intent;scheme=zxing;end",
            "android-app://com.android.settings",
            "package:com.pixeldrive.agent",
            "upi://pay?pa=alice@upi",
            "paytm://pay",
            "phonepe://pay",
            "gpay://upi",
            "https://google.com@evil.com/phish",
            "https://evil.com\\@good.com",
            "https://",
            "whatsapp://",
            "http://localhost/admin",
            "http://127.0.0.1/admin",
            "http://example.com:99999/x",
            "https://example.com/ok\u0000",
        )
        for (uri in blockedUris) {
            val stored = StoredIntent(trigger = "bad uri", action = Intent.ACTION_VIEW, dataUri = uri)
            assertNull("Expected blocked URI: $uri", FastIntentRegistry.buildIntentSpec(InstantCommand.StoredIntentMatch(stored)))
        }

        for (badPkg in listOf("bad pkg/name", "com..evil", "x", "com.evil\u0000.app")) {
            val stored = StoredIntent(
                trigger = "bad pkg",
                action = Intent.ACTION_VIEW,
                dataUri = "https://example.com",
                packageName = badPkg,
            )
            assertNull("Expected blocked package: $badPkg", FastIntentRegistry.buildIntentSpec(InstantCommand.StoredIntentMatch(stored)))
        }

        // Unresolvable custom scheme is rejected when a resolver is present, while public https still passes.
        val unresolvableCustom = StoredIntent(trigger = "custom", action = Intent.ACTION_VIEW, dataUri = "mystery://item/1")
        assertNull(
            FastIntentRegistry.buildIntentSpec(
                InstantCommand.StoredIntentMatch(unresolvableCustom),
                deepLinkResolver = { null },
            )
        )
        val publicHttps = StoredIntent(trigger = "site", action = Intent.ACTION_VIEW, dataUri = "https://example.com/docs")
        assertNotNull(
            FastIntentRegistry.buildIntentSpec(
                InstantCommand.StoredIntentMatch(publicHttps),
                deepLinkResolver = { null },
            )
        )

        // Direct FastIntentSpec.toIntent() fails closed on blocked URI/package/action.
        for (spec in listOf(
            FastIntentSpec(action = Intent.ACTION_VIEW, dataUri = "javascript:alert(1)"),
            FastIntentSpec(action = Intent.ACTION_VIEW, dataUri = "https://example.com", packageName = "com.chase.sig.android"),
            FastIntentSpec(action = Intent.ACTION_DELETE, dataUri = "package:com.example.app"),
        )) {
            assertFalse(spec.isSafeToLaunch())
            try {
                spec.toIntent()
                fail("Expected SecurityException for $spec")
            } catch (_: SecurityException) {
                // Expected fail-closed behavior.
            }
        }
    }

    @Test fun bankingAndFinancePackagesAreBlockedConsistentlyAcrossRegistryAndDeepLinks() {
        val deniedPackages = listOf(
            "com.chase.sig.android",
            "com.robinhood.android",
            "com.fidelity.android",
            "com.vanguard.android",
            "com.sofi.mobile",
            "com.chime.banking",
            "com.phonepe.app",
            "net.one97.paytm",
            "in.org.npci.upiapp",
            "com.google.android.apps.nbu.paisa.user",
            "io.metamask",
            "com.td",
            "com.hsbc.hsbcukmobilebanking",
            "com.vendor.mobilebanking.prod",
            "com.example.hsbc.app",
        )
        for (pkg in deniedPackages) {
            assertTrue("Expected denied: $pkg", FastIntentRegistry.isDeniedPackage(pkg))
            val stored = StoredIntent(
                trigger = "open finance",
                action = Intent.ACTION_VIEW,
                dataUri = "https://example.com",
                packageName = pkg,
            )
            assertNull("StoredIntent must block $pkg", FastIntentRegistry.buildIntentSpec(InstantCommand.StoredIntentMatch(stored)))
            val viaResolver = StoredIntent(trigger = "open finance", action = Intent.ACTION_VIEW, dataUri = "customapp://home")
            assertNull(
                "Resolver must block $pkg",
                FastIntentRegistry.buildIntentSpec(
                    InstantCommand.StoredIntentMatch(viaResolver),
                    deepLinkResolver = {
                        DeepLinkMatch(PhoneApp("Finance", pkg), DeepLinkPattern("customapp", null, "$pkg.Main"))
                    },
                ),
            )
            assertTrue("candidateSchemes must be empty for $pkg", DeepLinkDiscoveryRules.candidateSchemes(PhoneApp("Finance", pkg)).isEmpty())
            assertTrue("candidateHosts must be empty for $pkg", DeepLinkDiscoveryRules.candidateHosts(PhoneApp("Finance", pkg)).isEmpty())
        }

        // Benign consumer apps and synthetic test fixtures remain allowed.
        for (allowed in listOf(
            "com.google.android.youtube",
            "com.google.android.apps.maps",
            "com.google.android.apps.discover",
            "com.instagram.android",
            "com.spotify.music",
            "com.example.newbank",
        )) {
            assertFalse("Must stay allowed: $allowed", FastIntentRegistry.isDeniedPackage(allowed))
        }

        // DeepLinkDiscoveryRules never probes risky/payment schemes or denied apps.
        val uris = DeepLinkDiscoveryRules.queryUris(
            listOf(PhoneApp("Chase", "com.chase.sig.android"), PhoneApp("Robinhood", "com.robinhood.android"))
        )
        for (forbiddenPrefix in listOf("file://", "content://", "upi://", "paytm://", "phonepe://", "gpay://", "https://robinhood.com", "robinhood://")) {
            assertFalse("queryUris must not contain $forbiddenPrefix", uris.any { it.startsWith(forbiddenPrefix) })
        }
        assertTrue("vnd.youtube://open" in uris)
        assertTrue("google.navigation://open" in uris)

        // Scheme & host validation filters unsafe entries in normalizeSchemes / normalizeHosts / parseFilter.
        assertEquals(
            listOf("https", "spotify"),
            DeepLinkDiscoveryRules.normalizeSchemes(listOf("https", "javascript", "file", "content", "intent", "upi", "bad scheme", "1bad", "spotify")),
        )
        assertEquals(
            listOf("www.example.com", "*.example.org", "open"),
            DeepLinkDiscoveryRules.normalizeHosts(
                listOf(
                    RawDeepLinkAuthority("www.example.com"),
                    RawDeepLinkAuthority("*.example.org"),
                    RawDeepLinkAuthority("open"),
                    RawDeepLinkAuthority("bad host.com"),
                    RawDeepLinkAuthority("user@evil.com"),
                    RawDeepLinkAuthority("evil.com/path"),
                    RawDeepLinkAuthority("..example.com"),
                    RawDeepLinkAuthority("*."),
                )
            ),
        )
        assertTrue(DeepLinkDiscoveryRules.parseFilter(null, "javascript", "evil.com").isEmpty())
        assertTrue(DeepLinkDiscoveryRules.parseFilter(null, "file", null).isEmpty())

        // DeepLinkRetriever enforces package blocking, template validation, and ambiguity rejection.
        val catalog = listOf(
            VerifiedDeepLinkEntry("com.chase.sig.android", "https://www.chase.com/account", "Open Chase account balance"),
            VerifiedDeepLinkEntry("com.robinhood.android", "https://robinhood.com/stocks", "Open Robinhood stocks"),
            VerifiedDeepLinkEntry("com.google.android.youtube", "javascript:alert({query})", "Search YouTube videos"),
            VerifiedDeepLinkEntry("com.google.android.youtube", "https://{host}/evil", "Open YouTube redirect"),
            VerifiedDeepLinkEntry("com.google.android.youtube", "https://www.youtube.com/feed/subscriptions", "Open YouTube subscriptions feed"),
        )
        val filtered = DeepLinkRetriever.retrieve("open youtube chase robinhood account subscriptions", catalog)
        assertEquals(listOf("https://www.youtube.com/feed/subscriptions"), filtered.map { it.uriTemplate })
        assertTrue(DeepLinkRetriever.retrieve("open account", catalog, targetPackage = "com.chase.sig.android").isEmpty())
        assertTrue(DeepLinkRetriever.retrieve("   ", catalog).isEmpty())

        val installed = setOf("com.google.android.youtube", "com.twitter.android", "com.chase.sig.android")
        assertNull(DeepLinkRetriever.matchDirectJump("check Twitter and YouTube notifications", installed))
        assertNull(DeepLinkRetriever.matchDirectJump("search YouTube for cats then open maps", installed))
        assertNull(DeepLinkRetriever.matchDirectJump("open YouTube subscriptions\u0000", installed))
        assertNull(DeepLinkRetriever.matchDirectJump("open " + "YouTube ".repeat(35) + "subscriptions", installed))
        assertNotNull(DeepLinkRetriever.matchDirectJump("open YouTube subscriptions", installed))
    }
}
