package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MediaSpeechGuardTest {
    @Test fun wakePrefixStripsAndExecutesRemainderNormally() {
        assertEquals("open camera", MediaSpeechGuard.filter("pixel open camera", true, false))
        assertEquals("pause", MediaSpeechGuard.filter("hey pixel pause", true, false))
        assertEquals("next video", MediaSpeechGuard.filter("ok pixel next video", true, false))
        assertEquals("pause", MediaSpeechGuard.filter("okay pixel, pause", true, false))
        assertEquals("stop assistant", MediaSpeechGuard.filter("pixel, stop assistant", true, false))
        assertEquals(
            "what is the capital of france",
            MediaSpeechGuard.filter("hey pixel what is the capital of france", true, false),
        )
        assertNull("wake prefix alone has no command", MediaSpeechGuard.filter("pixel", true, false))
        assertNull("pixelated is not a wake prefix", MediaSpeechGuard.filter("pixelated video", true, false))
        for (punctuation in listOf("pixel.", "pixel!", "pixel?", "pixel;", "pixel—", "pixel…", "hey pixel, ...")) {
            assertNull("punctuation-only remainder must drop: $punctuation", MediaSpeechGuard.filter(punctuation, true, false))
        }
    }

    @Test fun pendingConfirmationRepliesPassWhileSpeakerMediaPlays() {
        for (reply in listOf("yes", "no", "cancel", "stop")) {
            assertEquals(reply, MediaSpeechGuard.filter(reply, true, false, pendingConfirmation = true))
        }
        assertEquals("yes", MediaSpeechGuard.filter("pixel yes", true, false, pendingConfirmation = true))
        assertEquals("stop assistant", MediaSpeechGuard.filter("stop assistant", true, false, pendingConfirmation = true))
        assertEquals("close assistant", MediaSpeechGuard.filter("close assistant", true, false, pendingConfirmation = true))
        for (strict in listOf("confirm", "ok", "yes please", "abort", "never mind")) {
            assertNull("only yes/no/cancel/stop are pending replies: $strict", MediaSpeechGuard.filter(strict, true, false, true))
        }
        assertNull(
            "long narration still drops during a confirmation gate",
            MediaSpeechGuard.filter("this is a long story about the algorithm", true, false, pendingConfirmation = true),
        )
        assertNull(
            "confirmation words are not direct commands without a pending gate",
            MediaSpeechGuard.filter("yes", true, false),
        )
    }

    @Test fun speakerMediaRequiresWakePrefixOrExplicitClose() {
        assertEquals("open camera", MediaSpeechGuard.filter("pixel open camera", true, false))
        assertEquals("like this video", MediaSpeechGuard.filter("hey pixel like this video", true, false))
        assertEquals("stop assistant", MediaSpeechGuard.filter("stop assistant", true, false))
        assertEquals("close assistant", MediaSpeechGuard.filter("close assistant", true, false))
        val dropped = listOf(
            "like", "next", "back", "home", "play", "pause", "resume", "mute", "unmute",
            "volume up", "volume down", "next video", "scroll to the next video",
            "open this", "open camera", "open whatsapp", "open google photos", "call mom",
            "flashlight on", "take a screenshot", "yes", "no", "cancel", "stop",
            "stop the assistant", "close the assistant", "confirm", "ok", "yes please",
        )
        for (phrase in dropped) {
            assertNull("speaker media must drop un-prefixed TikTok phrase: $phrase", MediaSpeechGuard.filter(phrase, true, false))
        }
    }

    @Test fun shouldShowPartialSuppressesSpeakerNarrationUnlessWoken() {
        assertFalse(MediaSpeechGuard.shouldShowPartial("like this video", true, false))
        assertFalse(MediaSpeechGuard.shouldShowPartial("open this", true, false))
        assertFalse(MediaSpeechGuard.shouldShowPartial("next", true, false))
        assertFalse(MediaSpeechGuard.shouldShowPartial("yes", true, false))
        assertTrue(MediaSpeechGuard.shouldShowPartial("pixel like this video", true, false))
        assertTrue(MediaSpeechGuard.shouldShowPartial("hey pixel open camera", true, false))
        assertTrue("pending confirmation may show its reply", MediaSpeechGuard.shouldShowPartial("yes", true, false, pendingConfirmation = true))
        assertTrue("headset media passes partials", MediaSpeechGuard.shouldShowPartial("like", true, true))
        assertTrue("media off passes partials", MediaSpeechGuard.shouldShowPartial("like", false, false))
        assertFalse(MediaSpeechGuard.shouldShowPartial("   ", false, false))
    }

    @Test fun longTikTokNarrationIsDroppedWhileSpeakerMediaPlays() {
        val dropped = listOf(
            "this is a long story about how the algorithm works and why you should follow me",
            "what is the capital of france",
            "open whatsapp and send a message to my friend",
            "like this video and subscribe to my channel",
            "stop",
            "next video please wait for the end",
            "hey there everyone welcome back to my channel",
        )
        for (sentence in dropped) {
            assertNull("should drop: $sentence", MediaSpeechGuard.filter(sentence, true, false))
        }
    }

    @Test fun mediaOffOrHeadsetConnectedPassesEverythingThrough() {
        val longSentence = "this is a long sentence that must pass through when media is not on the speaker"
        assertEquals(longSentence, MediaSpeechGuard.filter(longSentence, false, false))
        assertEquals(longSentence, MediaSpeechGuard.filter(longSentence, true, true))
        assertEquals("what is the capital of france", MediaSpeechGuard.filter("what is the capital of france", false, false))
        assertFalse(MediaSpeechGuard.shouldFilter(false, false))
        assertFalse(MediaSpeechGuard.shouldFilter(true, true))
        assertTrue(MediaSpeechGuard.shouldFilter(true, false))
    }

    @Test fun activeMediaStopsContinuousSttAndUsesWakeOnlyWithStickyCooldown() {
        assertFalse(MediaSpeechGuard.shouldKeepSessionAlive(true))
        assertFalse(MediaSpeechGuard.shouldKeepSessionAlive(false))

        assertTrue(MediaSpeechGuard.shouldUseWakeOnly(speakerMediaActive = true, headsetConnected = false, explicitlyInvoked = false))
        assertFalse(MediaSpeechGuard.shouldUseWakeOnly(speakerMediaActive = true, headsetConnected = true, explicitlyInvoked = false))
        assertFalse(MediaSpeechGuard.shouldUseWakeOnly(speakerMediaActive = true, headsetConnected = false, explicitlyInvoked = true))
        assertFalse(MediaSpeechGuard.shouldUseWakeOnly(speakerMediaActive = false, headsetConnected = false, explicitlyInvoked = false))

        var now = 1_000L
        val tracker = MediaPlaybackTracker(cooldownMs = 2_800L, clock = { now })
        assertFalse(tracker.isEffectivelyActive(fallbackActive = false))
        tracker.onCallbackState(true)
        assertTrue(tracker.isEffectivelyActive(fallbackActive = false))
        // Stop playback: stays sticky for 2.8 s to cover silent cuts/transitions.
        tracker.onCallbackState(false)
        now = 3_799L
        assertTrue("sticky cooldown keeps media guard active", tracker.isEffectivelyActive(fallbackActive = false))
        now = 3_800L
        assertFalse("cooldown expired", tracker.isEffectivelyActive(fallbackActive = false))

        assertTrue(MediaPlaybackTracker.isMediaUsage(android.media.AudioAttributes.USAGE_MEDIA))
        assertTrue(MediaPlaybackTracker.isMediaUsage(android.media.AudioAttributes.USAGE_GAME))
        assertTrue(MediaPlaybackTracker.isMediaUsage(android.media.AudioAttributes.USAGE_UNKNOWN))
        assertFalse(MediaPlaybackTracker.isMediaUsage(android.media.AudioAttributes.USAGE_NOTIFICATION))

        assertFalse(MediaSpeechGuard.isValidUtterance(""))
        assertFalse(MediaSpeechGuard.isValidUtterance("..."))
        assertFalse(MediaSpeechGuard.isValidUtterance("uh"))
        assertFalse(MediaSpeechGuard.isValidUtterance("hmm"))
        assertFalse(MediaSpeechGuard.isValidUtterance("a"))
        assertTrue(MediaSpeechGuard.isValidUtterance("scroll"))
        assertTrue(MediaSpeechGuard.isValidUtterance("go back"))

        assertEquals(WakeWord.HEY_PIXEL, BlindAppPolicy.parseWakeWord("▁HE Y ▁PI X EL"))
        assertEquals(WakeWord.HEY_PIXEL, BlindAppPolicy.parseWakeWord("@hey_pixel"))
        assertEquals(WakeWord.PIXEL, BlindAppPolicy.parseWakeWord("@pixel"))
        assertNull(BlindAppPolicy.parseWakeWord("next"))
        assertNull("wake words must not trigger blind actions", BlindAppPolicy.parseKwsOutput("@hey_pixel"))
    }

    @Test fun defaultWakeKwsFollowUpWindowAndAmbientChatterGate() {
        assertEquals(7_000L, WakeWordIdlePolicy.FOLLOW_UP_WINDOW_MS)
        // Default idle (openMicDefault=false) uses WAKE_KWS even when media is off.
        assertTrue(WakeWordIdlePolicy.shouldUseWakeOnly(openMicDefault = false, speakerMediaActive = false, headsetConnected = false, explicitlyInvoked = false, followUpActive = false))
        assertFalse(WakeWordIdlePolicy.shouldUseWakeOnly(openMicDefault = false, speakerMediaActive = false, headsetConnected = false, explicitlyInvoked = true, followUpActive = false))
        assertFalse(WakeWordIdlePolicy.shouldUseWakeOnly(openMicDefault = false, speakerMediaActive = false, headsetConnected = false, explicitlyInvoked = false, followUpActive = true))
        assertFalse(WakeWordIdlePolicy.shouldUseWakeOnly(openMicDefault = true, speakerMediaActive = false, headsetConnected = false, explicitlyInvoked = false, followUpActive = false))
        // Speaker media without headset always forces WAKE_KWS unless invoked or in follow-up window.
        assertTrue(WakeWordIdlePolicy.shouldUseWakeOnly(openMicDefault = true, speakerMediaActive = true, headsetConnected = false, explicitlyInvoked = false, followUpActive = false))

        // Ambient chatter must be dropped before NPU.
        for (chatter in listOf(
            "Your computer takes around 400",
            "It's because I do not like the outside",
            "Sam is message on the box said",
            "Take yourself some relief and go to come with me",
            "I think we should grab dinner later tonight",
        )) {
            assertTrue("Expected chatter rejection: $chatter", AmbientChatterGate.isLikelyChatter(chatter))
        }
        // Real commands, questions, short fragments, carry-overs, and app/UI labels must pass.
        for (cmd in listOf(
            "Slip",
            "Scroll",
            "Open the camera and take a picture",
            "Open YouTube and search for lofi beats, then play the first video",
            "What's my battery percentage?",
            "Is my phone charging?",
            "Tap on that first tweet",
            "Delete this picture",
            "This one as well",
            "Like this video",
            "Message Alice on WhatsApp",
            "hey pixel open maps",
        )) {
            assertFalse("Expected command to pass: $cmd", AmbientChatterGate.isLikelyChatter(cmd))
        }
        assertFalse(
            "explicit installed app name passes",
            AmbientChatterGate.isLikelyChatter("let us check Spotify right now", installedAppLabels = listOf("Spotify")),
        )

        // TakeoverController 600 ms grace window ignores overlay Send tap, but force=true always aborts.
        val takeover = TakeoverController()
        val t = takeover.beginAction(1_000L)
        takeover.suppressTouchFor(1_000L, TakeoverController.OVERLAY_SEND_GRACE_MS)
        assertFalse(takeover.onUserTouch(1_200L).cancelled)
        assertTrue(takeover.isCurrent(t))
        assertTrue("systemui force abort must bypass grace window", takeover.onUserTouch(1_250L, force = true).cancelled)
        assertFalse(takeover.isCurrent(t))
        val t2 = takeover.beginAction(2_000L)
        takeover.suppressTouchFor(2_000L, 600L)
        assertTrue("real touch after grace window cancels", takeover.onUserTouch(2_601L).cancelled)
        assertFalse(takeover.isCurrent(t2))
    }
}
