package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AudioVoicePolicyTest {
    @Test fun blindAppsMapPackagesAndKeywords() {
        assertEquals(BlindApp.TIKTOK, BlindApp.forPackage("com.zhiliaoapp.musically"))
        assertEquals(BlindApp.INSTAGRAM_REELS, BlindApp.forPackage("com.instagram.android"))
        assertEquals(BlindApp.YOUTUBE_SHORTS, BlindApp.forPackage("com.google.android.youtube"))
        assertNull(BlindApp.forPackage("com.android.settings"))

        assertEquals(BlindAction.NEXT, BlindAppPolicy.parseKeyword("next"))
        assertEquals(BlindAction.NEXT, BlindAppPolicy.parseKwsOutput("▁N E X T"))
        assertEquals(BlindAction.NEXT, BlindAppPolicy.parseKwsOutput("@next"))
        assertEquals(BlindAction.PREVIOUS, BlindAppPolicy.parseKwsOutput("▁P R E V I O U S"))
        assertEquals(BlindAction.LIKE, BlindAppPolicy.parseKwsOutput("▁L I KE"))
        assertEquals(BlindAction.PAUSE, BlindAppPolicy.parseKwsOutput("pause"))
        assertEquals(BlindAction.BACK, BlindAppPolicy.parseKwsOutput("back"))
        assertEquals(BlindAction.STOP, BlindAppPolicy.parseKwsOutput("stop"))
        assertNull(BlindAppPolicy.parseKwsOutput("banana"))

        assertFalse(BlindAppPolicy.allowsAction(true, BlindApp.TIKTOK, BlindAction.NEXT))
        assertFalse(BlindAppPolicy.allowsAction(true, null, BlindAction.BACK))
        assertTrue(BlindAppPolicy.allowsAction(true, null, BlindAction.STOP))
        assertTrue(BlindAppPolicy.allowsAction(false, null, BlindAction.BACK))
        assertFalse(BlindAppPolicy.allowsAction(false, null, BlindAction.NEXT))
        assertTrue(BlindAppPolicy.allowsAction(false, BlindApp.TIKTOK, BlindAction.NEXT))

        val next = BlindAppPolicy.gestureFor(BlindApp.TIKTOK, BlindAction.NEXT)!!
        assertEquals(GestureType.SWIPE_UP, next.type)
        assertTrue(next.toY < next.fromY)
        val prev = BlindAppPolicy.gestureFor(BlindApp.TIKTOK, BlindAction.PREVIOUS)!!
        assertEquals(GestureType.SWIPE_DOWN, prev.type)
        assertEquals(GestureType.DOUBLE_TAP, BlindAppPolicy.gestureFor(BlindApp.INSTAGRAM_REELS, BlindAction.LIKE)!!.type)
        assertNull(BlindAppPolicy.gestureFor(BlindApp.YOUTUBE_SHORTS, BlindAction.BACK))
    }

    @Test fun handsFreeKwsIsOptInForInstagramAndYouTube() {
        assertFalse(VoiceModePolicy.useBlindKws("com.instagram.android", handsFreeEnabled = false))
        assertFalse(VoiceModePolicy.useBlindKws("com.google.android.youtube", handsFreeEnabled = false))
        assertFalse(VoiceModePolicy.useBlindKws("com.zhiliaoapp.musically", handsFreeEnabled = false))
        assertTrue(VoiceModePolicy.useBlindKws("com.instagram.android", handsFreeEnabled = true))
        assertTrue(VoiceModePolicy.useBlindKws("com.google.android.youtube", handsFreeEnabled = true))
        assertFalse(VoiceModePolicy.useBlindKws("com.android.settings", handsFreeEnabled = true))
    }

    @Test fun universalMediaControlsMapKeysAndBlindFallbacks() {
        assertEquals(android.view.KeyEvent.KEYCODE_MEDIA_PLAY, MediaControls.keyCode(MediaAction.PLAY))
        assertEquals(android.view.KeyEvent.KEYCODE_MEDIA_PAUSE, MediaControls.keyCode(MediaAction.PAUSE))
        assertEquals(android.view.KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE, MediaControls.keyCode(MediaAction.PLAY_PAUSE))
        assertEquals(android.view.KeyEvent.KEYCODE_MEDIA_NEXT, MediaControls.keyCode(MediaAction.NEXT))
        assertEquals(android.view.KeyEvent.KEYCODE_MEDIA_PREVIOUS, MediaControls.keyCode(MediaAction.PREVIOUS))
        assertEquals(GestureType.TAP, MediaControls.blindFallback(BlindApp.INSTAGRAM_REELS, MediaAction.PAUSE)!!.type)
        assertEquals(GestureType.SWIPE_UP, MediaControls.blindFallback(BlindApp.TIKTOK, MediaAction.NEXT)!!.type)
        assertEquals(GestureType.SWIPE_DOWN, MediaControls.blindFallback(BlindApp.YOUTUBE_SHORTS, MediaAction.PREVIOUS)!!.type)
        assertNull(MediaControls.blindFallback(null, MediaAction.PLAY))
    }

    private fun mediaRunner(
        app: BlindApp?,
        active: List<Boolean>,
        handled: Boolean?,
        events: MutableList<String>,
    ): MediaControlRunner {
        var activeCalls = 0
        return MediaControlRunner(
            foregroundApp = { app },
            isMusicActive = { active.getOrElse(activeCalls++) { active.lastOrNull() ?: false } },
            dispatchKeyEvent = { keyCode, keyAction ->
                events.add("${if (keyAction == android.view.KeyEvent.ACTION_DOWN) "down" else "up"}:$keyCode")
                true
            },
            sessionHandled = { handled },
            fallback = { gesture -> events.add("fallback:${gesture.type}") },
            sleepMs = { events.add("sleep:$it") },
        )
    }

    @Test fun nextPreviousDispatchMediaKeyFirstThenFallbackOnlyInVerticalFeeds() {
        // Outside vertical feeds: media key only, never a gesture.
        val normalEvents = mutableListOf<String>()
        val normal = mediaRunner(null, listOf(true, true), true, normalEvents)
            .execute(MediaAction.NEXT)
        assertTrue(normal.dispatched)
        assertNull(normal.fallback)
        assertEquals(listOf("down:87", "up:87"), normalEvents)

        // Vertical feed with a media session handling the key: media key first, no fallback, no sleep.
        val handledEvents = mutableListOf<String>()
        val handled = mediaRunner(BlindApp.TIKTOK, listOf(true, true), true, handledEvents)
            .execute(MediaAction.NEXT)
        assertTrue(handled.dispatched)
        assertNull(handled.fallback)
        assertEquals(listOf("down:87", "up:87"), handledEvents)
        assertEquals(true, handled.sessionHandled)

        // YouTube Shorts runs inside YouTube, which has its own media session: never double-advance.
        val shortsEvents = mutableListOf<String>()
        val shorts = mediaRunner(BlindApp.YOUTUBE_SHORTS, listOf(true, true), true, shortsEvents)
            .execute(MediaAction.NEXT)
        assertNull(shorts.fallback)
        assertEquals(listOf("down:87", "up:87"), shortsEvents)

        // Vertical feed with no media session: media key first, then swipe fallback.
        for ((app, action, expectedGesture, expectedKey) in listOf(
            listOf(BlindApp.TIKTOK, MediaAction.NEXT, GestureType.SWIPE_UP, 87),
            listOf(BlindApp.YOUTUBE_SHORTS, MediaAction.PREVIOUS, GestureType.SWIPE_DOWN, 88),
        )) {
            val events = mutableListOf<String>()
            val outcome = mediaRunner(app as BlindApp, listOf(true, true), false, events)
                .execute(action as MediaAction)
            assertTrue(outcome.dispatched)
            assertEquals(expectedGesture, outcome.fallback?.type)
            assertEquals(false, outcome.sessionHandled)
            assertEquals(
                listOf("down:$expectedKey", "up:$expectedKey", "fallback:$expectedGesture"),
                events,
            )
        }

        // No session probe: a playback state change means a session handled it; no change falls back.
        val changedEvents = mutableListOf<String>()
        val changed = mediaRunner(BlindApp.INSTAGRAM_REELS, listOf(false, true), null, changedEvents)
            .execute(MediaAction.NEXT)
        assertNull(changed.fallback)
        assertEquals(listOf("down:87", "up:87", "sleep:30"), changedEvents)

        val unchangedEvents = mutableListOf<String>()
        val unchanged = mediaRunner(BlindApp.INSTAGRAM_REELS, listOf(false, false), null, unchangedEvents)
            .execute(MediaAction.NEXT)
        assertEquals(GestureType.SWIPE_UP, unchanged.fallback?.type)
        assertEquals(listOf("down:87", "up:87", "sleep:30", "fallback:SWIPE_UP"), unchangedEvents)

        // No probe while audio is active: do not risk a double advance.
        val activeEvents = mutableListOf<String>()
        val active = mediaRunner(BlindApp.TIKTOK, listOf(true, true), null, activeEvents)
            .execute(MediaAction.NEXT)
        assertNull(active.fallback)
        assertEquals(listOf("down:87", "up:87", "sleep:30"), activeEvents)

        // A partial key dispatch is not reported as success and never falls back.
        val partialEvents = mutableListOf<String>()
        val partial = MediaControlRunner(
            foregroundApp = { BlindApp.TIKTOK },
            isMusicActive = { true },
            dispatchKeyEvent = { keyCode, keyAction ->
                partialEvents.add("${if (keyAction == android.view.KeyEvent.ACTION_DOWN) "down" else "up"}:$keyCode")
                keyAction == android.view.KeyEvent.ACTION_UP
            },
            sessionHandled = { false },
            fallback = { gesture -> partialEvents.add("fallback:${gesture.type}") },
            sleepMs = { partialEvents.add("sleep:$it") },
        ).execute(MediaAction.NEXT)
        assertFalse(partial.dispatched)
        assertNull(partial.fallback)
        assertEquals(listOf("down:87", "up:87"), partialEvents)
    }

    @Test fun mediaSessionProbeDistinguishesOwnSessionFromNoSession() {
        val music = android.media.AudioAttributes.CONTENT_TYPE_MUSIC
        val unknown = android.media.AudioAttributes.CONTENT_TYPE_UNKNOWN
        assertEquals(
            true,
            MediaControls.sessionHandledFrom(listOf("com.google.android.youtube"), listOf(unknown), BlindApp.YOUTUBE_SHORTS, true),
        )
        assertEquals(false, MediaControls.sessionHandledFrom(emptyList(), listOf(unknown), BlindApp.TIKTOK, true))
        // A music app playing in the background owns a media session; do not swipe the feed.
        assertEquals(true, MediaControls.sessionHandledFrom(null, listOf(music), BlindApp.TIKTOK, true))
        // A vertical feed's own video player (CONTENT_TYPE_UNKNOWN) has no media session.
        assertEquals(false, MediaControls.sessionHandledFrom(null, listOf(unknown), BlindApp.TIKTOK, true))
        assertEquals(false, MediaControls.sessionHandledFrom(null, listOf(unknown), BlindApp.INSTAGRAM_REELS, true))
        // YouTube Shorts runs inside YouTube, which has a media session: never double-advance.
        assertEquals(true, MediaControls.sessionHandledFrom(null, listOf(unknown), BlindApp.YOUTUBE_SHORTS, true))
        assertNull(MediaControls.sessionHandledFrom(null, emptyList(), BlindApp.TIKTOK, true))
        assertEquals(false, MediaControls.sessionHandledFrom(null, emptyList(), BlindApp.TIKTOK, false))
    }

    @Test fun playPauseKeepsMediaKeyFirstAndFallsBackWithoutDoubleToggling() {
        // Pause handled by the media session: no center-tap fallback.
        val pauseEvents = mutableListOf<String>()
        val pause = mediaRunner(BlindApp.TIKTOK, listOf(true, false), null, pauseEvents)
            .execute(MediaAction.PAUSE)
        assertTrue(pause.dispatched)
        assertNull(pause.fallback)
        assertEquals(listOf("down:127", "up:127"), pauseEvents)

        // Play while silent in a feed: key first, then tap fallback.
        val playEvents = mutableListOf<String>()
        val play = mediaRunner(BlindApp.INSTAGRAM_REELS, listOf(false, false, false), null, playEvents)
            .execute(MediaAction.PLAY)
        assertTrue(play.dispatched)
        assertEquals(GestureType.TAP, play.fallback?.type)
        assertEquals(listOf("down:126", "up:126", "sleep:30", "fallback:TAP"), playEvents)
    }

    @Test fun kwsCooldownIs600ms() {
        val cooldown = BlindAppPolicy.KwsCooldown(600)
        assertTrue(cooldown.tryAccept(1000))
        assertFalse(cooldown.tryAccept(1001))
        assertFalse(cooldown.tryAccept(1599))
        assertTrue(cooldown.tryAccept(1600))
        cooldown.reset()
        assertTrue(cooldown.tryAccept(1601))
    }

    @Test fun quickTapFalseTriggerGuards() {
        assertTrue(TriggerGuard.allowQuickTap(TriggerConditions(true, false, false)))
        assertFalse(TriggerGuard.allowQuickTap(TriggerConditions(false, false, false)))
        assertEquals("Screen is off", TriggerGuard.denyReason(TriggerConditions(false, false, false)))
        assertFalse(TriggerGuard.allowQuickTap(TriggerConditions(true, true, false)))
        assertEquals("Screen is locked", TriggerGuard.denyReason(TriggerConditions(true, true, false)))
        assertFalse(TriggerGuard.allowQuickTap(TriggerConditions(true, false, true)))
        assertEquals("Proximity sensor is covered", TriggerGuard.denyReason(TriggerConditions(true, false, true)))
    }

    @Test fun silenceAutoDismissAfter2500ms() {
        val tracker = SilenceTracker(2500)
        tracker.start(0)
        assertFalse(tracker.dismissIfSilent(2499))
        tracker.onSpeech(500)
        assertFalse(tracker.dismissIfSilent(2999))
        assertTrue(tracker.dismissIfSilent(3000))
        assertFalse(tracker.isListening())
        assertFalse(tracker.dismissIfSilent(10000))
    }

    @Test fun quietAutoDismissDefaultsToTwelveSeconds() {
        val tracker = SilenceTracker()
        tracker.start(0)
        assertFalse(tracker.dismissIfSilent(11_999))
        tracker.onSpeech(2_000)
        assertFalse(tracker.dismissIfSilent(13_999))
        assertTrue(tracker.dismissIfSilent(14_000))
        assertFalse(tracker.isListening())
    }

    @Test fun humanTakeoverCancelsWithin150ms() {
        val takeover = TakeoverController(150)
        val token = takeover.beginAction(1000)
        assertTrue(takeover.isCurrent(token))
        val signal = takeover.onUserTouch(1080)
        assertTrue(signal.cancelled)
        assertEquals(80, signal.latencyMs)
        assertTrue(signal.latencyMs <= takeover.cancellationBudgetMs())
        assertFalse(takeover.isCurrent(token))
        assertFalse(takeover.finishAction(token))
        // Idle touch does not claim to cancel an action.
        val idle = takeover.onUserTouch(5000)
        assertFalse(idle.cancelled)
    }

    @Test fun rawDeniedForegroundBlocksEvenWhenAccessibilityTargetIsFilteredOut() {
        assertTrue(SecurityGuardrails.isDeniedForeground(null, rawForegroundDenied = true))
        assertTrue(SecurityGuardrails.isDeniedForeground("com.chase.sig.android", rawForegroundDenied = false))
        assertFalse(SecurityGuardrails.isDeniedForeground("com.instagram.android", rawForegroundDenied = false))
    }

    @Test fun volumeChordTriggerWithinWindow() {
        val chord = VolumeChordDetector(600)
        assertFalse(chord.onKey(24, 0, 1000))
        assertFalse(chord.onKey(24, 1, 1010)) // up event ignored
        assertTrue(chord.onKey(25, 0, 1300))
        chord.reset()
        assertFalse(chord.onKey(24, 0, 5000))
        assertFalse(chord.onKey(25, 0, 5700))
        chord.reset()
        assertFalse(chord.onKey(25, 0, 8000))
        assertTrue(chord.onKey(24, 0, 8200))
    }
}
