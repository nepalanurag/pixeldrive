package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CommandParserTest {
    @Test fun systemQueriesAreInstant() {
        assertEquals(InstantCommand.AndroidVersion, CommandParser.parse("What Android version is this?"))
        assertEquals(InstantCommand.AndroidVersion, CommandParser.parse("android version"))
        assertEquals(InstantCommand.BatteryLevel, CommandParser.parse("what's the battery level?"))
        assertEquals(InstantCommand.BatteryLevel, CommandParser.parse("How much battery do I have"))
    }

    @Test fun backAndHome() {
        assertEquals(InstantCommand.GoBack, CommandParser.parse("go back"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("Back!"))
        assertEquals(InstantCommand.GoHome, CommandParser.parse("go home"))
        assertEquals(InstantCommand.GoHome, CommandParser.parse("Home screen"))
        assertEquals(InstantCommand.GoHome, CommandParser.parse("close it"))
        assertEquals(InstantCommand.GoHome, CommandParser.parse("close the app"))
        assertNull(CommandParser.parse("close assistant"))
        assertTrue(SessionCommands.isStop("stop"))
        assertTrue(SessionCommands.isStop("close assistant"))
        assertTrue(SessionCommands.isStop("Stop listening"))
        assertTrue(!SessionCommands.isStop("stop recording"))
        assertTrue(!SessionCommands.isStop("close it"))
        assertTrue(SessionCommands.isAssistantClose("close assistant"))
        assertTrue(SessionCommands.isAssistantClose("stop assistant"))
        assertTrue(!SessionCommands.isAssistantClose("stop"))
        assertTrue(!SessionCommands.isAssistantClose("cancel"))
    }

    @Test fun openAppParsing() {
        assertEquals(InstantCommand.OpenApp("spotify"), CommandParser.parse("Open Spotify"))
        assertEquals(InstantCommand.OpenApp("google maps"), CommandParser.parse("launch Google Maps"))
        assertEquals(InstantCommand.OpenApp("chrome"), CommandParser.parse("launch Chrome"))
        assertEquals(InstantCommand.OpenApp("whatsapp"), CommandParser.parse("open WhatsApp"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.GENERAL), CommandParser.parse("open the settings app"))
        assertNull(CommandParser.parse("open spotify and play jazz"))
        assertEquals(InstantCommand.OpenApp("camera"), CommandParser.parse("open camera"))
        // "open Modes" is a general open command; Tier1A misses and the NPU agent taps the Settings row.
        assertEquals(InstantCommand.OpenApp("modes"), CommandParser.parse("open Modes"))
        assertEquals(InstantCommand.OpenApp("photos"), CommandParser.parse("show me the photos"))
    }

    @Test fun instantSystemActionsAndSettings() {
        assertEquals(InstantCommand.NotificationPanel, CommandParser.parse("go to notification panel"))
        assertEquals(InstantCommand.NotificationPanel, CommandParser.parse("open notifications"))
        assertEquals(InstantCommand.QuickSettings, CommandParser.parse("go to quick settings"))
        assertEquals(InstantCommand.Recents, CommandParser.parse("go to recents"))
        assertEquals(InstantCommand.Recents, CommandParser.parse("show recent apps"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.WIFI), CommandParser.parse("go to wifi settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BLUETOOTH), CommandParser.parse("go to bluetooth settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.DISPLAY), CommandParser.parse("open display settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.SOUND), CommandParser.parse("go to sound settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BATTERY), CommandParser.parse("go to battery settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BATTERY_SAVER), CommandParser.parse("go to battery saver settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.APPS), CommandParser.parse("go to apps settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.GENERAL), CommandParser.parse("go to settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.LOCATION), CommandParser.parse("go to location settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.SECURITY), CommandParser.parse("open security settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.ACCESSIBILITY), CommandParser.parse("go to accessibility settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.ABOUT_PHONE), CommandParser.parse("about phone"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.DATA_USAGE), CommandParser.parse("open data usage settings"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.NIGHT_DISPLAY), CommandParser.parse("night display"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.NFC), CommandParser.parse("nfc settings"))
        // "go to <target>" must never be hijacked by Google Maps.
        assertEquals(InstantCommand.OpenSettings(SettingsPage.WIFI), CommandParser.parse("go to wifi settings"))
        assertNull(CommandParser.parse("go to central station"))
        assertEquals(
            InstantCommand.NavigateMaps("central station", directions = true),
            CommandParser.parse("take me to central station"),
        )
    }

    @Test fun accessibilityGoalParsingStripsSuffixesAndHandlesSwitchRows() {
        assertEquals(
            AccessibilityGoal.Tap("data saver", preferSwitch = true),
            AccessibilityGoalParser.parse("tap the Data Saver switch"),
        )
        assertEquals(
            AccessibilityGoal.Tap("wi-fi", preferSwitch = true, desiredOn = true),
            AccessibilityGoalParser.parse("turn on the Wi-Fi switch"),
        )
        assertEquals(
            AccessibilityGoal.Tap("battery saver", preferSwitch = true, desiredOn = true),
            AccessibilityGoalParser.parse("turn on battery saver"),
        )
        assertEquals(
            AccessibilityGoal.Tap("bluetooth", preferSwitch = true, desiredOn = false),
            AccessibilityGoalParser.parse("turn off Bluetooth"),
        )
        assertEquals(
            AccessibilityGoal.Tap("save"),
            AccessibilityGoalParser.parse("tap the Save button"),
        )
        assertEquals(AccessibilityGoal.Tap("modes"), AccessibilityGoalParser.parse("open Modes"))
        assertNull(AccessibilityGoalParser.parse("open WhatsApp and send hello to Alice"))
        assertEquals(AccessibilityGoal.Scroll("down"), AccessibilityGoalParser.parse("scroll down"))
        assertEquals(AccessibilityGoal.TypeText("hello world"), AccessibilityGoalParser.parse("type hello world"))
        assertEquals(AccessibilityGoal.Search("coffee shops"), AccessibilityGoalParser.parse("search for coffee shops"))
        assertNull(AccessibilityGoalParser.parse("tap the search bar then type hello"))
        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("next"))
        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("next photo"))
        assertEquals(AccessibilityGoal.FirstItem, AccessibilityGoalParser.parse("open the first one"))
        assertEquals(AccessibilityGoal.FirstItem, AccessibilityGoalParser.parse("tap the first result"))
    }

    @Test fun cameraCommandsParseDeterministically() {
        assertEquals(InstantCommand.OpenApp("camera"), CommandParser.parse("open camera"))
        assertEquals(CameraAction.FLIP_FRONT, CameraCommandParser.parse("flip the camera to the front"))
        assertEquals(CameraAction.FLIP_FRONT, CameraCommandParser.parse("switch camera to selfie"))
        assertEquals(CameraAction.FLIP_FRONT, CameraCommandParser.parse("switch to the front camera"))
        assertEquals(CameraAction.FLIP_BACK, CameraCommandParser.parse("flip the camera to the back"))
        assertEquals(CameraAction.FLIP_BACK, CameraCommandParser.parse("switch camera to rear"))
        assertEquals(CameraAction.TOGGLE, CameraCommandParser.parse("flip the camera"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("click a picture"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("take a photo"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("take a picture"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("snap a pic"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("shutter"))
        assertEquals(CameraAction.TOGGLE, CameraCommandParser.parse("flip it around"))
        assertEquals(CameraAction.TOGGLE, CameraCommandParser.parse("turn it around"))
        assertEquals(CameraAction.TOGGLE, CameraCommandParser.parse("swap camera"))
        assertEquals(CameraAction.START_RECORDING, CameraCommandParser.parse("start recording"))
        assertEquals(CameraAction.START_RECORDING, CameraCommandParser.parse("start video recording"))
        assertEquals(CameraAction.STOP_RECORDING, CameraCommandParser.parse("stop recording"))
        assertEquals(AccessibilityGoal.Camera(CameraAction.SHUTTER), AccessibilityGoalParser.parse("click a picture"))
        assertEquals(AccessibilityGoal.Camera(CameraAction.SHUTTER), AccessibilityGoalParser.parse("snap a pic"))
        assertEquals(AccessibilityGoal.Camera(CameraAction.FLIP_FRONT), AccessibilityGoalParser.parse("flip the camera to the front"))
        assertEquals(AccessibilityGoal.Camera(CameraAction.TOGGLE), AccessibilityGoalParser.parse("flip it around"))
        assertNull(CameraCommandParser.parse("open camera"))
    }

    @Test fun compoundCameraWorkflowsParseDeterministically() {
        val full = listOf(
            CameraAction.FLIP_FRONT,
            CameraAction.SHUTTER,
            CameraAction.DELETE_LAST_PHOTO,
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(full),
            AccessibilityGoalParser.parse("flip to selfie click picture and then delete the photo that it just took"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(full),
            AccessibilityGoalParser.parse("flip to selfie, click a picture and then delete the photo it just took"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(full),
            AccessibilityGoalParser.parse("switch to front camera take a photo then delete it"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(full),
            AccessibilityGoalParser.parse("take a selfie and delete it"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(listOf(CameraAction.SHUTTER, CameraAction.DELETE_LAST_PHOTO)),
            AccessibilityGoalParser.parse("click picture and delete the photo that it just took"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(listOf(CameraAction.SHUTTER, CameraAction.DELETE_LAST_PHOTO)),
            AccessibilityGoalParser.parse("take a photo and then delete that picture"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(listOf(CameraAction.FLIP_FRONT, CameraAction.SHUTTER)),
            AccessibilityGoalParser.parse("flip to selfie click picture"),
        )
        assertEquals(
            AccessibilityGoal.CameraSequence(listOf(CameraAction.FLIP_BACK, CameraAction.SHUTTER)),
            AccessibilityGoalParser.parse("switch to back camera and take a picture"),
        )
        // Single actions stay on the existing single-action path.
        assertEquals(AccessibilityGoal.Camera(CameraAction.SHUTTER), AccessibilityGoalParser.parse("click a picture"))
        assertNull(CameraCommandParser.parseSequence("click a picture"))
        assertNull(CameraCommandParser.parseSequence("delete the photo that it just took"))
        assertNull(CameraCommandParser.parseSequence("open WhatsApp and send hello to Alice"))
        assertNull(CameraCommandParser.parseSequence("flip to selfie and open settings"))
    }

    @Test fun voiceTranscriptReranksAgainstScreenAndApps() {
        assertEquals(
            "open WhatsApp",
            TranscriptReranker.rerank(
                listOf("open what's app", "open WhatsApp", "open wats app"),
                listOf("WhatsApp", "Chrome", "Messages"),
            ),
        )
        assertEquals(
            "open modes",
            TranscriptReranker.rerank(
                listOf("open moots", "open modes", "open moats"),
                listOf("Modes", "Network & internet", "Settings"),
            ),
        )
        assertEquals("", TranscriptReranker.rerank(emptyList(), listOf("WhatsApp")))
        assertEquals("go back", TranscriptReranker.rerank(listOf("go back"), listOf("WhatsApp")))
    }

    @Test fun mapsAndWhatsApp() {
        assertEquals(InstantCommand.NavigateMaps("central station", directions = true), CommandParser.parse("Navigate to Central Station"))
        assertEquals(InstantCommand.NavigateMaps("central station", directions = false), CommandParser.parse("go to central station on Google Maps"))
        assertEquals(InstantCommand.NavigateMaps("airport", directions = true), CommandParser.parse("directions to airport"))
        assertEquals(InstantCommand.NavigateMaps("airport", directions = true), CommandParser.parse("drive to airport"))
        assertEquals(InstantCommand.NavigateMaps("airport", directions = false), CommandParser.parse("maps to airport"))
        assertEquals(InstantCommand.NavigateMaps("coffee", directions = false), CommandParser.parse("open maps for coffee"))
        assertEquals(InstantCommand.NavigateMaps("ferry building", directions = true), CommandParser.parse("get directions to Ferry Building"))
        assertEquals(InstantCommand.NavigateMaps("sfo", directions = true), CommandParser.parse("how do I get to SFO"))
        assertEquals(InstantCommand.NavigateMaps("golden gate park", directions = true), CommandParser.parse("route to Golden Gate Park"))
        assertEquals(InstantCommand.NavigateMaps("starbucks", directions = false), CommandParser.parse("find Starbucks on Google Maps"))
        assertEquals(InstantCommand.WhatsAppCall("mom"), CommandParser.parse("call Mom on WhatsApp"))
        assertEquals(InstantCommand.WhatsAppCall("dad"), CommandParser.parse("whatsapp call Dad"))
        assertEquals(InstantCommand.WhatsAppChat("alice"), CommandParser.parse("message Alice on WhatsApp"))
        assertEquals(InstantCommand.WhatsAppChat("bob"), CommandParser.parse("whatsapp chat with Bob"))
    }

    @Test fun timerParsing() {
        assertEquals(InstantCommand.SetTimer(420, "Timer"), CommandParser.parse("set a timer for 7 min"))
        assertEquals(InstantCommand.SetTimer(300, "Timer"), CommandParser.parse("set a timer for 5 minutes"))
        assertEquals(InstantCommand.SetTimer(90, "Timer"), CommandParser.parse("set timer for 1 minute 30 seconds"))
        assertEquals(InstantCommand.SetTimer(45, "Timer"), CommandParser.parse("set a 45 second timer"))
        assertEquals(InstantCommand.SetTimer(7200, "Timer"), CommandParser.parse("timer for 2 hours"))
        assertNull(CommandParser.parse("set a timer"))
    }

    @Test fun unknownCommandsEscalate() {
        assertNull(CommandParser.parse("which dish on this menu is vegetarian?"))
        assertNull(CommandParser.parse("order me a taxi"))
        assertNull(CommandParser.parse(""))
    }

    @Test fun screenAwareQaClassifierAttachesScreenshot() {
        for (q in listOf(
            "which dish on this menu is good?",
            "what does this say?",
            "summarize this page",
            "what is on my screen",
            "where is NFC?",
            "select the second option here",
            "is this photo edited?",
        )) {
            assertTrue("Expected screenshot for: $q", ScreenQuestionClassifier.requiresScreenshot(q))
        }
        for (q in listOf("what is the capital of France?", "tell me a joke", "what's 2 plus 2")) {
            assertTrue("Text-only should stay text-only: $q", ScreenQuestionClassifier.canAnswerFromTextOnly(q))
        }
        for (q in listOf(
            "delete this photo", "delete the last photo", "remove this item", "tap this button", "send this message",
            "can you delete this photo", "I want to remove this item", "could you tap this button", "please delete this photo",
        )) {
            assertFalse("Action commands must not route to screenshot Q&A: $q", ScreenQuestionClassifier.requiresScreenshot(q))
        }
        for (q in listOf("describe this photo", "read this menu", "what is on screen", "how do I delete this photo")) {
            assertTrue("Visual questions still use the VLM: $q", ScreenQuestionClassifier.requiresScreenshot(q))
        }
    }

    @Test fun universalMediaCommandsAndVideoNavigationParseInstantly() {
        assertEquals(InstantCommand.MediaControl(MediaAction.PAUSE), CommandParser.parse("pause"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PAUSE), CommandParser.parse("pause video"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PAUSE), CommandParser.parse("pause music"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PLAY), CommandParser.parse("play"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PLAY), CommandParser.parse("resume"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PLAY), CommandParser.parse("play video"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PLAY), CommandParser.parse("resume music"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PLAY_PAUSE), CommandParser.parse("play pause"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("next track"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("next song"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("next music"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("next audio"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("skip track"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("go to the next song"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PREVIOUS), CommandParser.parse("previous track"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PREVIOUS), CommandParser.parse("previous song"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PREVIOUS), CommandParser.parse("prev track"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PREVIOUS), CommandParser.parse("previous audio"))
        assertNull(CommandParser.parse("play jazz"))
        // UI/video navigation stays on the instant accessibility path, not the media-key path.
        assertNull(CommandParser.parse("next"))
        assertNull(CommandParser.parse("next video"))
        assertNull(CommandParser.parse("scroll to the next video"))

        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("scroll to the next video"))
        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("next video"))
        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("skip video"))
        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("go to the next one"))
        assertEquals(AccessibilityGoal.Previous, AccessibilityGoalParser.parse("previous video"))
        assertEquals(AccessibilityGoal.Previous, AccessibilityGoalParser.parse("go back to the previous video"))
        assertEquals(AccessibilityGoal.Previous, AccessibilityGoalParser.parse("last video"))
    }

    @Test fun guideTargets() {
        assertTrue(ScreenQuestionClassifier.isGuideRequest("Where is NFC?"))
        assertEquals("NFC", ScreenQuestionClassifier.guideTarget("Where is NFC?"))
        assertEquals("Bluetooth", ScreenQuestionClassifier.guideTarget("show me where Bluetooth is in settings"))
        assertEquals("Airplane mode", ScreenQuestionClassifier.guideTarget("guide me to Airplane mode"))
        assertEquals("NFC", ScreenQuestionClassifier.guideTarget("Where is NFC on this screen?"))
    }

    @Test fun videoAndListReferencesNeverMisrouteToOpenAppOrGenericTap() {
        // Explicit first-item requests resolve to AccessibilityGoal.FirstItem, never OpenApp.
        for (phrase in listOf(
            "Play the first video", "open the first video", "open the first one", "tap the first clip",
            "click on the first picture", "tap on the first one", "open the first tweet", "open the first post",
            "tap on that first tweet", "tap that first post",
        )) {
            assertNull("Must not route to OpenApp: $phrase", CommandParser.parse(phrase))
            assertEquals("Expected FirstItem for: $phrase", AccessibilityGoal.FirstItem, AccessibilityGoalParser.parse(phrase))
        }
        // Demonstratives escalate cleanly instead of becoming OpenApp("that video") or Tap("video").
        for (phrase in listOf("Open that video", "open this photo", "open that one", "open it", "open that")) {
            assertNull("Must not route to OpenApp: $phrase", CommandParser.parse(phrase))
            assertNull("Must not route to blind generic Tap: $phrase", AccessibilityGoalParser.parse(phrase))
        }
        // Next/previous never route to OpenApp.
        for (phrase in listOf("next", "previous", "open next", "open previous", "open the next video")) {
            assertNull("Must not route to OpenApp: $phrase", CommandParser.parse(phrase))
        }
        assertEquals(AccessibilityGoal.Next, AccessibilityGoalParser.parse("next"))
        assertEquals(AccessibilityGoal.Previous, AccessibilityGoalParser.parse("previous"))
        // Camera shutter without article still matches deterministically.
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("take photo"))
        assertEquals(AccessibilityGoal.Camera(CameraAction.SHUTTER), AccessibilityGoalParser.parse("take photo"))
        // Real app names and Settings rows remain intact.
        assertEquals(InstantCommand.OpenApp("modes"), CommandParser.parse("open Modes"))
        assertEquals(AccessibilityGoal.Tap("modes"), AccessibilityGoalParser.parse("open Modes"))
        assertEquals(InstantCommand.OpenApp("camera"), CommandParser.parse("open camera"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.WIFI), CommandParser.parse("go to wifi settings"))
    }

    @Test fun confirmationPolicyGatesCompoundsPoliteRequestsAndSeparatesKinds() {
        assertEquals(ActionKind.WHATSAPP_SEND, ConfirmationPolicy.detect("open WhatsApp and send hello to Alice")?.kind)
        assertEquals(ActionKind.WHATSAPP_CALL, ConfirmationPolicy.detect("open WhatsApp and call Mom")?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detect("open Photos and delete the last photo")?.kind)
        assertEquals(ActionKind.INSTALL, ConfirmationPolicy.detect("open Play Store and install Signal")?.kind)
        assertEquals(ActionKind.UNINSTALL, ConfirmationPolicy.detect("open Settings and uninstall Chrome")?.kind)
        assertEquals(ActionKind.TRANSFER, ConfirmationPolicy.detect("open PayPal and transfer 50 dollars")?.kind)
        assertEquals(ActionKind.BUY, ConfirmationPolicy.detect("open Amazon and buy airpods")?.kind)
        assertEquals(ActionKind.POST, ConfirmationPolicy.detect("open X and post hello world")?.kind)
        assertEquals(ActionKind.PAY, ConfirmationPolicy.detect("open GPay, pay Bob 20 dollars")?.kind)

        // Single launches and safe compound opens stay ungated.
        for (safe in listOf(
            "open Mail", "open Messages", "open PayPal", "open Call of Duty",
            "open Settings and turn on dark mode", "what is a payment gateway?", "how do I send a message?",
            "where is the delete button?",
            "tap on that first tweet", "open the first post", "tap on that tweet from Alice",
        )) {
            assertNull("Expected no gate for: $safe", ConfirmationPolicy.detect(safe))
        }
        assertEquals(ActionKind.SEND_MESSAGE, ConfirmationPolicy.detect("open the first tweet and reply hello")?.kind)
        assertEquals(ActionKind.TWEET, ConfirmationPolicy.detect("tweet hello world")?.kind)

        // Polite requests cannot bypass confirmation.
        assertEquals(ActionKind.SEND_MESSAGE, ConfirmationPolicy.detect("can you send hello to Alice")?.kind)
        assertEquals(ActionKind.CALL, ConfirmationPolicy.detect("could you call Mom")?.kind)
        assertEquals(ActionKind.TRANSFER, ConfirmationPolicy.detect("would you please transfer 20 dollars")?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detect("can you delete all photos")?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detect("show me where Delete is and delete it")?.kind)

        // Distinct UI action kinds prevent ConfirmationTracker cross-approval.
        assertEquals(ActionKind.UNINSTALL, ConfirmationPolicy.detectUi("Uninstall", null, "com.android.settings")?.kind)
        assertEquals(ActionKind.TRANSFER, ConfirmationPolicy.detectUi("Transfer", null, "com.example.bank")?.kind)
        val tracker = ConfirmationTracker()
        val deleteReq = ConfirmationPolicy.detectUi("Delete", null, "com.example.app")!!
        tracker.markConfirmed(deleteReq)
        assertTrue(tracker.needsGate(ConfirmationPolicy.detectUi("Uninstall", null, "com.example.app")))
        val payReq = ConfirmationPolicy.detectUi("Pay", null, "com.example.app")!!
        tracker.markConfirmed(payReq)
        assertTrue(tracker.needsGate(ConfirmationPolicy.detectUi("Transfer", null, "com.example.app")))

        // Harmless overflow/menu labels containing risky nouns must not trigger a gate,
        // while real action buttons remain gated.
        assertNull(ConfirmationPolicy.detectUi("Post options", null, "com.twitter.android"))
        assertNull(ConfirmationPolicy.detectUi("Call history", null, "com.google.android.dialer"))
        assertEquals(ActionKind.POST, ConfirmationPolicy.detectUi("Post", null, "com.twitter.android")?.kind)
        assertEquals(ActionKind.POST, ConfirmationPolicy.detectUi("Post reply", null, "com.twitter.android")?.kind)
    }

    @Test fun compoundSearchDoesNotSwallowFollowUpClause() {
        assertEquals(AccessibilityGoal.Search("coffee near me"), AccessibilityGoalParser.parse("search for coffee near me"))
        assertNull(
            "compound search + play must flow to the multi-step NPU loop",
            AccessibilityGoalParser.parse("search for lofi beats, then play the first video"),
        )
        assertNull(
            "compound search + tap must flow to the multi-step NPU loop",
            AccessibilityGoalParser.parse("search for lofi beats and play the first video"),
        )
    }

    @Test fun scrollRefreshBackCameraPreviewAndAsrNormalization() {
        assertEquals(AccessibilityGoal.Scroll("down"), AccessibilityGoalParser.parse("scroll"))
        assertEquals(AccessibilityGoal.Scroll("down"), AccessibilityGoalParser.parse("keep scrolling"))
        assertEquals(AccessibilityGoal.Scroll("down"), AccessibilityGoalParser.parse("scroll more"))
        assertEquals(AccessibilityGoal.Refresh, AccessibilityGoalParser.parse("refresh"))
        assertEquals(AccessibilityGoal.Refresh, AccessibilityGoalParser.parse("reload"))
        assertEquals(AccessibilityGoal.Refresh, AccessibilityGoalParser.parse("refresh feed"))
        assertEquals(AccessibilityGoal.Refresh, AccessibilityGoalParser.parse("pull to refresh"))

        assertEquals(InstantCommand.GoBack, CommandParser.parse("come back"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("back up"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("previous screen"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("go back"))
        assertNull("backup phrase must not trigger GoBack", CommandParser.parse("back up my photos"))

        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("open the camera and then take a picture"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("open camera and take a photo"))
        assertEquals(
            listOf(CameraAction.FLIP_FRONT, CameraAction.SHUTTER),
            CameraCommandParser.parseSequence("open the camera and take a selfie"),
        )
        assertEquals(AccessibilityGoal.ShowLastPhoto, AccessibilityGoalParser.parse("show me the picture that we just took"))
        assertEquals(AccessibilityGoal.ShowLastPhoto, AccessibilityGoalParser.parse("show me that picture"))
        assertEquals(AccessibilityGoal.ShowLastPhoto, AccessibilityGoalParser.parse("show photo"))

        assertEquals("Tap on that first tweet", AsrNormalizer.normalize("Tap on that first to it", "com.twitter.android"))
        assertEquals("Tap on that first tweet", AsrNormalizer.normalize("Tap on that first to eat", "com.twitter.android"))
        assertEquals("Tap on that first to it", AsrNormalizer.normalize("Tap on that first to it", "com.android.settings"))
        assertEquals("show photo", AsrNormalizer.normalize("so photo", "com.google.android.GoogleCamera"))
        assertEquals("show picture", AsrNormalizer.normalize("so picture", "com.google.android.apps.photos"))
    }

    @Test fun verbCarryOverBatteryChargingAndConfirmationPreservation() {
        assertEquals("delete", VerbCarryOver.extractVerb("Delete this picture"))
        assertEquals("remove", VerbCarryOver.extractVerb("Please remove the photo"))
        assertEquals(
            "delete this one",
            VerbCarryOver.resolve("this one as well", "delete", "com.google.android.apps.photos", "com.google.android.apps.photos", 5_000L),
        )
        assertEquals(
            "delete this one",
            VerbCarryOver.resolve("do it again", "delete", "com.google.android.apps.photos", "com.google.android.apps.photos", 19_999L),
        )
        assertNull(
            "expired carry-over must not fire",
            VerbCarryOver.resolve("this one too", "delete", "com.google.android.apps.photos", "com.google.android.apps.photos", 20_001L),
        )
        assertNull(
            "cross-app carry-over must not fire",
            VerbCarryOver.resolve("this one as well", "delete", "com.google.android.apps.photos", "com.twitter.android", 2_000L),
        )
        // Carried-over destructive action must still trigger ConfirmationPolicy.
        val carried = VerbCarryOver.resolve("this one as well", "delete", "com.google.android.apps.photos", "com.google.android.apps.photos", 1_000L)!!
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detect(carried)?.kind)

        // Direct 0-step battery & charging queries.
        for (q in listOf(
            "what's my battery",
            "what's my battery percentage?",
            "check my battery percentage",
            "how much battery do I have",
            "is my phone charging",
            "is my phone charging?",
            "am I charging?",
        )) {
            assertEquals("Expected BatteryLevel for: $q", InstantCommand.BatteryLevel, CommandParser.parse(q))
        }
        assertEquals(InstantCommand.OpenSettings(SettingsPage.GENERAL), CommandParser.parse("open settings"))
        assertEquals(
            "Battery is at 84% (charging)",
            BatteryStatusFormatter.format(84, android.os.BatteryManager.BATTERY_STATUS_CHARGING, 1),
        )
        assertEquals(
            "Battery is at 100% (full)",
            BatteryStatusFormatter.format(100, android.os.BatteryManager.BATTERY_STATUS_FULL, 1),
        )
        assertEquals(
            "Battery is at 62% (not charging)",
            BatteryStatusFormatter.format(62, android.os.BatteryManager.BATTERY_STATUS_DISCHARGING, 0),
        )
        assertNull(BatteryStatusFormatter.format(-1, android.os.BatteryManager.BATTERY_STATUS_UNKNOWN, 0))
    }
}
