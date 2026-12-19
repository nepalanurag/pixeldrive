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

    @Test fun activeMediaKeepsTheQuietSessionAlive() {
        assertTrue(MediaSpeechGuard.shouldKeepSessionAlive(true))
        assertFalse(MediaSpeechGuard.shouldKeepSessionAlive(false))
    }
}
