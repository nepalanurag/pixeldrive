package com.pixeldrive.agent.agent

import android.os.BatteryManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Comprehensive day-to-day usage, wake-word, tweet-targeting, safety, and ASR
 * regression matrix covering real Pixel 11 workflows.
 */
class DayToDayUsageTest {
    private fun node(
        index: Int,
        label: String,
        kind: String = "tap",
        context: String? = null,
        viewId: String? = null,
        top: Int = index * 80,
        bottom: Int = index * 80 + 70,
        left: Int = 20,
        right: Int = 980,
    ) = PickNode(index, label, kind, context = context, viewId = viewId, bounds = NormalizedRect(left, top, right, bottom))

    // ---- Workstream 1: Wake word & passive idle stay-alive -----------------

    @Test fun kwsLoopOnlyResetsOnKeywordHitAndSeparatesWakeFromBlind() {
        assertFalse("blank decode chunk must NOT reset transducer state", KwsLoopPolicy.shouldResetAndBreak(""))
        assertFalse("whitespace decode chunk must NOT reset transducer state", KwsLoopPolicy.shouldResetAndBreak("   "))
        assertTrue("keyword hit must reset and break decode loop", KwsLoopPolicy.shouldResetAndBreak("@hey_pixel"))
        assertTrue(KwsLoopPolicy.WAKE_SCORE >= 1.5f)
        assertTrue(KwsLoopPolicy.WAKE_THRESHOLD < KwsLoopPolicy.BLIND_THRESHOLD)
        assertTrue(KwsLoopPolicy.shouldKeepIdleWakeAlive(isWakeKws = true, autoDismissOnSilence = false))
        assertFalse(KwsLoopPolicy.shouldKeepIdleWakeAlive(isWakeKws = true, autoDismissOnSilence = true))
        assertFalse(KwsLoopPolicy.shouldKeepIdleWakeAlive(isWakeKws = false, autoDismissOnSilence = false))
    }

    @Test fun wakeKeywordsAndBlindKeywordsAssetsAreStrictlyIsolated() {
        val kwsDir = java.io.File("src/main/assets/models/kws")
        val blindLines = java.io.File(kwsDir, "keywords.txt").readLines().filter { it.isNotBlank() }
        val wakeLines = java.io.File(kwsDir, "wake_keywords.txt").readLines().filter { it.isNotBlank() }
        assertTrue("blind keywords must include the 7 commands", blindLines.size == 7)
        assertFalse("blind keywords must not contain @hey_pixel", blindLines.any { it.contains("@hey_pixel") || it.contains("@pixel") })
        assertEquals(13, wakeLines.size)
        assertTrue(wakeLines.any { it.endsWith("@hey_pixel") })
        assertTrue(wakeLines.any { it.endsWith("@pixel") })
        for (forbidden in listOf("@next", "@previous", "@like", "@pause", "@back", "@stop")) {
            assertFalse("wake keywords must exclude $forbidden", wakeLines.any { it.contains(forbidden) })
        }
        // Every wake token must exist in tokens.txt.
        val validTokens = java.io.File(kwsDir, "tokens.txt").readLines()
            .mapNotNull { it.split(' ').firstOrNull()?.takeIf(String::isNotEmpty) }.toSet()
        for (line in wakeLines) {
            val tokens = line.split(' ').filter { !it.startsWith("@") }
            for (tok in tokens) {
                assertTrue("Unknown BPE token '$tok' in wake_keywords.txt", tok in validTokens)
            }
        }
    }

    // ---- Workstream 2: Tweet media filtering, text-band tap, author match --

    @Test fun pickFirstSkipsMediaNodesAndAdsAndSafeTapAvoidsCenterLightbox() {
        assertTrue(ListNavigation.isMediaOnlyNode("Image"))
        assertTrue(ListNavigation.isMediaOnlyNode("Embedded video"))
        assertTrue(ListNavigation.isMediaOnlyNode("Play video"))
        assertTrue(ListNavigation.isMediaOnlyNode("GIF"))
        assertTrue(ListNavigation.isMediaOnlyNode("Card", "com.twitter.android:id/tweet_media_container"))
        assertFalse(ListNavigation.isMediaOnlyNode("Python 3.14 is out today", "com.twitter.android:id/tweet_text"))

        val feedNodes = listOf(
            node(1, "Grok Build works", context = "@grok Ad Build agents", top = 190, bottom = 520),
            node(2, "Image", viewId = "com.twitter.android:id/media_container", top = 530, bottom = 820),
            node(3, "PSF", context = "@thepsf Python Software Foundation announces release", top = 525, bottom = 880),
        )
        assertEquals(3, ListNavigation.pickFirst(feedNodes, allowMedia = false)?.index)
        assertFalse(ListNavigation.goalRequestsMedia("Tap on that first tweet"))
        assertTrue(ListNavigation.goalRequestsMedia("Open that photo"))

        val tallMediaTweet = PickNode(
            index = 3, label = "PSF", kind = "tap",
            context = "@thepsf Python 3.14 released",
            bounds = NormalizedRect(0, 220, 1000, 740), // height = 520
        )
        assertTrue(ListNavigation.shouldUseTextBandTap(tallMediaTweet, allowMedia = false, packageName = "com.twitter.android"))
        assertFalse(ListNavigation.shouldUseTextBandTap(tallMediaTweet, allowMedia = true, packageName = "com.twitter.android"))
        val (tapX, tapY) = ListNavigation.safeTapPoint(tallMediaTweet, "com.twitter.android")
        assertTrue("tapX must avoid left avatar and right overflow menu: $tapX", tapX in 250..500)
        assertTrue("tapY must land in body band below header and above center media (480): $tapY", tapY in 320..380)

        // TweetClickPolicy must skip author header/handle/avatar/timestamp nodes in favor of body text.
        val cardBounds = NormalizedRect(0, 220, 1000, 740)
        val bodyWinner = TweetClickPolicy.pickBestTweetBodyChild(
            cardBounds = cardBounds,
            knownAuthor = "Ministry of Memes",
            candidates = listOf(
                TweetClickPolicy.TextCandidate(1, "Ministry of Memes", "com.twitter.android:id/tweet_header_name", NormalizedRect(140, 230, 520, 270), clickable = true),
                TweetClickPolicy.TextCandidate(2, "@MemersOfNepal", "com.twitter.android:id/screen_name", NormalizedRect(530, 230, 760, 270), clickable = true),
                TweetClickPolicy.TextCandidate(3, "3h", "com.twitter.android:id/timestamp", NormalizedRect(770, 230, 820, 270), clickable = false),
                TweetClickPolicy.TextCandidate(4, "Ministry of Memes", null, NormalizedRect(140, 232, 520, 272), clickable = true),
                TweetClickPolicy.TextCandidate(5, "Avatar", "com.twitter.android:id/avatar", NormalizedRect(20, 230, 120, 320), clickable = true),
                TweetClickPolicy.TextCandidate(6, "Why this, any expert here, pls reason", "com.twitter.android:id/tweet_content_text", NormalizedRect(140, 340, 960, 420), clickable = true),
                TweetClickPolicy.TextCandidate(7, "Image", "com.twitter.android:id/media_container", NormalizedRect(140, 430, 960, 700), clickable = true),
            ),
        )
        assertEquals(6, bodyWinner?.id)

        // Even when the body text child is non-clickable, return it (not the clickable author header).
        val nonClickableBody = TweetClickPolicy.pickBestTweetBodyChild(
            cardBounds = cardBounds,
            knownAuthor = "Ministry of Memes",
            candidates = listOf(
                TweetClickPolicy.TextCandidate(1, "Ministry of Memes", null, NormalizedRect(140, 232, 520, 272), clickable = true),
                TweetClickPolicy.TextCandidate(2, "Breaking news update from today", null, NormalizedRect(140, 340, 960, 410), clickable = false),
            ),
        )
        assertEquals(2, nonClickableBody?.id)

        // Author display name resolves cleanly.
        val resolved = AgentRuntime.resolveNpuTap(RouterPick.Tap(-1, "PSF"), feedNodes)
        assertEquals(3, resolved?.index)
    }

    // ---- Workstream 3: Live call, app escape, target miss, ASR -------------

    @Test fun liveCallAutoFinishAppEscapeAndTargetMissGuards() {
        // Active call detection must trigger on live calls, NOT normal chat headers.
        assertTrue(
            CallStateDetector.isActiveCallUi(
                "com.whatsapp",
                listOf(node(1, "Mute"), node(2, "Speaker"), node(3, "End call")),
                "Calling…",
            ),
        )
        assertTrue(
            CallStateDetector.isActiveCallUi(
                "com.google.android.dialer",
                listOf(node(1, "End call"), node(2, "Mute"), node(3, "Speaker")),
            ),
        )
        assertFalse(
            "Pre-call WhatsApp chat header must not trigger active call finish",
            CallStateDetector.isActiveCallUi(
                "com.whatsapp",
                listOf(node(1, "Video call"), node(2, "Voice call"), node(3, "Message")),
                "Mummy",
            ),
        )

        // Unexpected app escapes to Play Store / browser abort immediately.
        assertTrue(AppEscapePolicy.isUnexpectedEscape("Unlike that tweet", "com.twitter.android", "com.android.vending"))
        assertTrue(AppEscapePolicy.isUnexpectedEscape("Tap on that tweet", "com.twitter.android", "com.brave.browser"))
        assertFalse(AppEscapePolicy.isUnexpectedEscape("Open Play Store and install Signal", "com.twitter.android", "com.android.vending"))
        assertFalse(AppEscapePolicy.isUnexpectedEscape("Open this link in browser", "com.twitter.android", "com.brave.browser"))
        assertFalse(AppEscapePolicy.isUnexpectedEscape("Open YouTube", "com.google.android.apps.nexuslauncher", "com.google.android.youtube"))

        // Target-miss distractor guard blocks hallucinated + Post FAB and Camera/Shutter.
        val xFeed = listOf(node(1, "Post"), node(2, "Home"), node(3, "Explore"))
        assertTrue(AgentLoopPolicy.isTargetMissDistractor("Tap on PSF", "Post", xFeed))
        assertFalse(AgentLoopPolicy.isTargetMissDistractor("Tap on Post", "Post", xFeed))
        val waScreen = listOf(node(1, "Camera"), node(2, "Search"), node(3, "Chats"))
        assertTrue(AgentLoopPolicy.isTargetMissDistractor("Tap on Mummy", "Camera", waScreen))
        assertTrue(AgentLoopPolicy.isTargetMissDistractor("Tap on Mummy", "Search", waScreen))
        assertFalse(AgentLoopPolicy.isTargetMissDistractor("Tap on Camera", "Camera", waScreen))
    }

    // ---- Workstream 4: Day-to-day command & ASR regression matrix ----------

    @Test fun dayToDaySystemCommunicationSocialCameraAndSearchMatrix() {
        // System & quick controls
        assertEquals(InstantCommand.BatteryLevel, CommandParser.parse("what's my battery percentage"))
        assertEquals(InstantCommand.BatteryLevel, CommandParser.parse("is my phone charging"))
        assertEquals("Battery is at 78% (charging)", BatteryStatusFormatter.format(78, BatteryManager.BATTERY_STATUS_CHARGING, 1))
        assertEquals(InstantCommand.AndroidVersion, CommandParser.parse("what android version am i running"))
        assertEquals(InstantCommand.InternetPanel, CommandParser.parse("turn on wi-fi"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.BLUETOOTH), CommandParser.parse("bluetooth settings"))
        assertEquals(AccessibilityGoal.Tap("dark mode", preferSwitch = true, desiredOn = true), AccessibilityGoalParser.parse("turn on dark mode"))
        assertEquals(InstantCommand.Volume(VolumeAction.UP), CommandParser.parse("volume up"))
        assertEquals(InstantCommand.Volume(VolumeAction.DOWN), CommandParser.parse("volume down"))
        assertEquals(InstantCommand.Volume(VolumeAction.MUTE), CommandParser.parse("mute"))
        assertEquals(InstantCommand.Flashlight(true), CommandParser.parse("turn on flashlight"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("come back"))
        assertEquals(InstantCommand.GoHome, CommandParser.parse("go home"))
        assertEquals(InstantCommand.Recents, CommandParser.parse("recent apps"))
        assertEquals(InstantCommand.NotificationPanel, CommandParser.parse("open notifications"))
        assertEquals(InstantCommand.QuickSettings, CommandParser.parse("open quick settings"))

        // Communication & safety gates
        assertEquals(InstantCommand.CallContact("mom"), CommandParser.parse("call mom"))
        assertNotNull(ConfirmationPolicy.detect("open whatsapp and call mom"))
        assertEquals(ActionKind.WHATSAPP_CALL, ConfirmationPolicy.detect("open whatsapp and call mom")?.kind)
        assertEquals(ActionKind.WHATSAPP_SEND, ConfirmationPolicy.detect("open whatsapp and send hello to mom")?.kind)
        assertTrue(ConfirmationPolicy.isCancel("stop"))
        assertTrue(SecurityGuardrails.isDeniedPackage("com.paypal.android.p2pmobile"))
        assertTrue(SecurityGuardrails.sensitiveField(true, 0, "Password"))

        // Social, ASR & media
        assertEquals("Unlike that tweet", AsrNormalizer.normalize("Unlike that wait", "com.twitter.android"))
        assertEquals("Open that tweet", AsrNormalizer.normalize("Open that to it", "com.twitter.android"))
        assertEquals("Tap on that first tweet", AsrNormalizer.normalize("Tap on that first to it", "com.twitter.android"))
        assertEquals(AccessibilityGoal.Refresh, AccessibilityGoalParser.parse("refresh feed"))
        assertEquals(AccessibilityGoal.Scroll("down"), AccessibilityGoalParser.parse("scroll"))
        assertEquals(AccessibilityGoal.FirstItem, AccessibilityGoalParser.parse("tap on that first tweet"))
        assertTrue(WakeWordIdlePolicy.shouldUseWakeOnly(openMicDefault = false, speakerMediaActive = true, headsetConnected = false, explicitlyInvoked = false, followUpActive = false))
        assertTrue(AmbientChatterGate.isLikelyChatter("Your computer takes around 400"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PAUSE), CommandParser.parse("pause"))
        assertEquals(InstantCommand.MediaControl(MediaAction.PLAY), CommandParser.parse("resume"))
        assertEquals(InstantCommand.MediaControl(MediaAction.NEXT), CommandParser.parse("next song"))

        // Camera & Photos
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("open the camera and take a picture"))
        assertEquals(CameraAction.FLIP_FRONT, CameraCommandParser.parse("flip to front camera"))
        assertEquals(CameraAction.FLIP_BACK, CameraCommandParser.parse("switch to back camera"))
        assertEquals(AccessibilityGoal.ShowLastPhoto, AccessibilityGoalParser.parse("show me that picture"))
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detect("delete the last photo")?.kind)

        // Search, Settings jumps, Calendar/Clock/Timer/Alarm & VerbCarryOver
        assertEquals(AccessibilityGoal.Search("coffee near me"), AccessibilityGoalParser.parse("search for coffee near me"))
        assertEquals(InstantCommand.OpenSettings(SettingsPage.DISPLAY), CommandParser.parse("display settings"))
        assertEquals(InstantCommand.SetTimer(300, "Timer"), CommandParser.parse("set a timer for 5 minutes"))
        assertEquals(InstantCommand.SetAlarm(7, 30), CommandParser.parse("set an alarm for 7:30 am"))
        assertEquals(
            "delete this one",
            VerbCarryOver.resolve("this one as well", "delete", "com.google.android.apps.photos", "com.google.android.apps.photos", 3_000L),
        )
        assertNull(SttBiasing.clean(listOf("Mummy"), 40).takeIf { it.isEmpty() })
        assertTrue(SttBiasing.compose(listOf("Mummy"), emptyList(), listOf("WhatsApp")).contains("Mummy"))
    }

    @Test fun politePrefixesSpokenAliasesClearAppsAndAuthorScopedFeedActions() {
        // Polite prefix stripping and broadened instant queries
        assertEquals(InstantCommand.GoBack, CommandParser.parse("You can go back"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("Could you please go back"))
        assertEquals(InstantCommand.AndroidVersion, CommandParser.parse("What's Android version is"))
        assertEquals(InstantCommand.AndroidVersion, CommandParser.parse("tell me the OS version"))
        assertEquals(InstantCommand.BatteryLevel, CommandParser.parse("can you check how much battery charge is left"))
        assertEquals(InstantCommand.ClearAllApps, CommandParser.parse("Clear all the apps"))
        assertEquals(InstantCommand.ClearAllApps, CommandParser.parse("close all apps"))
        assertFalse(AmbientChatterGate.isLikelyChatter("Clear all the apps"))

        // ASR normalizer repairs (tab->tap except tab management, hoping->open, to it->tweet)
        assertEquals("tap ok", AsrNormalizer.normalize("Tab okay", "com.calottery.app"))
        assertEquals("new tab", AsrNormalizer.normalize("new tab", "com.android.chrome"))
        assertEquals("open that tweet by Dexerto", AsrNormalizer.normalize("Hoping that tweet by Dexerto", "com.twitter.android"))
        assertEquals("open that tweet", AsrNormalizer.normalize("open that to it", null))
        assertEquals(AccessibilityGoal.OpenPost("dexerto"), AccessibilityGoalParser.parse("Hoping that tweet by Dexerto".let { AsrNormalizer.normalize(it, "com.twitter.android") }))
        assertEquals(AccessibilityGoal.OpenPost(null), AccessibilityGoalParser.parse("Open that tweet"))
        assertEquals(AccessibilityGoal.FeedAction("like", "evan"), AccessibilityGoalParser.parse("Like the tweet from Evan"))

        // Author-scoped Like ignores top-edge clipped Dexerto Like 53K and likes centered Evan tweet
        val feedWithLikes = listOf(
            node(1, "Like 53K", context = null, viewId = "com.twitter.android:id/inline_like", top = 120, bottom = 180),
            node(2, "@dexerto", context = "Dexerto", viewId = "com.twitter.android:id/profile_header", top = 210, bottom = 260),
            node(3, "Like 12", context = "@evan Evan Shipped the new build", viewId = "com.twitter.android:id/inline_like", top = 540, bottom = 600),
            node(4, "Lee", context = "@lee Building fast mobile agents", viewId = "com.twitter.android:id/tweet_text", top = 640, bottom = 820),
            node(5, "Image", context = "@lee Building fast mobile agents", viewId = "com.twitter.android:id/media_container", top = 720, bottom = 860),
            node(6, "Dexerto", context = "@dexerto Ad Promoted deal", viewId = "com.twitter.android:id/tweet_text", top = 270, bottom = 390),
        )
        assertEquals(3, ListNavigation.pickFeedAction(feedWithLikes, "like", "evan")?.index)
        assertNull(ListNavigation.pickFeedAction(feedWithLikes, "like", "nonexistent"))
        assertEquals(3, ListNavigation.pickFeedAction(feedWithLikes, "like", null)?.index)
        // OpenPost skips profile header link (#2), promoted ad (#6), media-only (#5), and action buttons (#1/#3)
        assertEquals(4, ListNavigation.pickPost(feedWithLikes, author = "lee")?.index)
        assertEquals(4, ListNavigation.pickPost(feedWithLikes, author = null)?.index)
        assertNull(ListNavigation.pickPost(feedWithLikes, author = "dexerto"))

        // Unexpected reply composer after Like aborts cleanly
        assertTrue(
            FeedActionEscapePolicy.isUnexpectedOverlayAfterReaction(
                verb = "like",
                preHasEdit = false,
                postNodes = listOf(node(1, "Post your reply", kind = "edit")),
                postVisibleText = "Replying to @evan",
                keyboardVisible = true,
            ),
        )
        assertFalse(
            FeedActionEscapePolicy.isUnexpectedOverlayAfterReaction(
                verb = "like",
                preHasEdit = false,
                postNodes = feedWithLikes,
                postVisibleText = "Evan Shipped the new build",
                keyboardVisible = false,
            ),
        )
    }
}
