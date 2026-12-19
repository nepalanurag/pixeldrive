package com.pixeldrive.agent.agent

import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.speech.SpeechRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceAudioEffectsTest {
    private class FakeCommAudio(
        var mode: Int = AudioManager.MODE_NORMAL,
        var devices: List<CommAudioDevice> = listOf(
            CommAudioDevice(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER),
            CommAudioDevice(AudioDeviceInfo.TYPE_BUILTIN_EARPIECE),
        ),
        var setDeviceResult: Boolean = true,
    ) {
        val modeWrites = mutableListOf<Int>()
        val setDevices = mutableListOf<CommAudioDevice>()
        var clearCalls = 0

        fun guard(logs: MutableList<String>) = CommunicationAudioGuard(
            getMode = { mode },
            setMode = { mode = it; modeWrites.add(it) },
            availableDevices = { devices },
            setCommunicationDevice = { setDevices.add(it); setDeviceResult },
            clearCommunicationDevice = { clearCalls++ },
            log = { logs.add(it) },
        )
    }

    private class FakeEffect(
        private val enableResult: Boolean = true,
    ) : AudioEffectHandle {
        var enabled = false
        var released = false
        var enableCalls = 0
        var releaseCalls = 0

        override fun setEnabled(enabled: Boolean): Boolean {
            enableCalls++
            this.enabled = enabled && enableResult
            return enableResult
        }

        override fun release() {
            releaseCalls++
            released = true
        }
    }

    @Test fun communicationAudioGuardAcquiresSpeakerAndRestores() {
        val fake = FakeCommAudio(mode = AudioManager.MODE_NORMAL)
        val logs = mutableListOf<String>()
        val guard = fake.guard(logs)

        guard.acquire()
        assertEquals(AudioManager.MODE_IN_COMMUNICATION, fake.mode)
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION), fake.modeWrites)
        assertEquals(listOf(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER), fake.setDevices.map { it.type })
        assertEquals(0, fake.clearCalls)
        assertTrue(logs.contains("CommAudio mode=IN_COMMUNICATION speaker=true"))

        guard.release()
        assertEquals(AudioManager.MODE_NORMAL, fake.mode)
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION, AudioManager.MODE_NORMAL), fake.modeWrites)
        assertEquals(1, fake.clearCalls)
        assertTrue(logs.contains("CommAudio restored"))
    }

    @Test fun communicationAudioGuardIsNoOpDuringRealCall() {
        for (mode in listOf(
            AudioManager.MODE_IN_CALL,
            AudioManager.MODE_RINGTONE,
            AudioManager.MODE_IN_COMMUNICATION,
        )) {
            val fake = FakeCommAudio(mode = mode)
            val logs = mutableListOf<String>()
            val guard = fake.guard(logs)

            guard.acquire()
            assertEquals(mode, fake.mode)
            assertTrue(fake.modeWrites.isEmpty())
            assertTrue(fake.setDevices.isEmpty())
            assertEquals(0, fake.clearCalls)
            assertTrue(logs.isEmpty())

            guard.release()
            assertEquals(mode, fake.mode)
            assertTrue(fake.modeWrites.isEmpty())
            assertEquals(0, fake.clearCalls)
            assertTrue(logs.isEmpty())
        }
    }

    @Test fun communicationAudioGuardKeepsConnectedHeadsetRoute() {
        for (headsetType in listOf(
            AudioDeviceInfo.TYPE_WIRED_HEADSET,
            AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
            AudioDeviceInfo.TYPE_USB_HEADSET,
            AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
            AudioDeviceInfo.TYPE_BLE_HEADSET,
        )) {
            val fake = FakeCommAudio(
                devices = listOf(
                    CommAudioDevice(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER),
                    CommAudioDevice(headsetType),
                ),
            )
            val logs = mutableListOf<String>()
            val guard = fake.guard(logs)

            guard.acquire()
            assertEquals(AudioManager.MODE_IN_COMMUNICATION, fake.mode)
            assertTrue(fake.setDevices.isEmpty())
            assertTrue(logs.contains("CommAudio mode=IN_COMMUNICATION speaker=false"))

            guard.release()
            assertEquals(AudioManager.MODE_NORMAL, fake.mode)
            assertEquals(1, fake.clearCalls)
            assertTrue(logs.contains("CommAudio restored"))
        }
    }

    @Test fun communicationAudioGuardReleaseIsIdempotent() {
        val fake = FakeCommAudio()
        val logs = mutableListOf<String>()
        val guard = fake.guard(logs)

        guard.release()
        assertTrue(fake.modeWrites.isEmpty())
        assertEquals(0, fake.clearCalls)
        assertTrue(logs.isEmpty())

        guard.acquire()
        guard.acquire()
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION), fake.modeWrites)
        assertEquals(1, fake.setDevices.size)

        guard.release()
        guard.release()
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION, AudioManager.MODE_NORMAL), fake.modeWrites)
        assertEquals(1, fake.clearCalls)
        assertEquals(1, logs.count { it == "CommAudio restored" })
    }

    @Test fun communicationAudioGuardHoldsAcrossRepeatedAcquiresInOneSession() {
        val fake = FakeCommAudio()
        val logs = mutableListOf<String>()
        val guard = fake.guard(logs)
        val sessionOwner = Any()

        // One command session can restart its pipe many times without touching AudioManager.
        repeat(4) { guard.acquire(sessionOwner) }
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION), fake.modeWrites)
        assertEquals(1, fake.setDevices.size)
        assertEquals(0, fake.clearCalls)
        assertEquals(1, logs.count { it == "CommAudio mode=IN_COMMUNICATION speaker=true" })

        guard.release(sessionOwner)
        assertEquals(AudioManager.MODE_NORMAL, fake.mode)
        assertEquals(1, fake.clearCalls)
        assertEquals(1, logs.count { it == "CommAudio restored" })
    }

    @Test fun communicationAudioGuardTreatsUsbDeviceAsNonHeadset() {
        assertFalse(isHeadsetType(AudioDeviceInfo.TYPE_USB_DEVICE))
        assertTrue(isHeadsetType(AudioDeviceInfo.TYPE_USB_HEADSET))
        assertTrue(isHeadsetType(AudioDeviceInfo.TYPE_WIRED_HEADSET))
        assertTrue(isHeadsetType(AudioDeviceInfo.TYPE_WIRED_HEADPHONES))
        assertTrue(isHeadsetType(AudioDeviceInfo.TYPE_BLUETOOTH_SCO))
        assertTrue(isHeadsetType(AudioDeviceInfo.TYPE_BLUETOOTH_A2DP))
        assertTrue(isHeadsetType(AudioDeviceInfo.TYPE_BLE_HEADSET))

        val fake = FakeCommAudio(
            devices = listOf(
                CommAudioDevice(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER),
                CommAudioDevice(AudioDeviceInfo.TYPE_USB_DEVICE),
            ),
        )
        val logs = mutableListOf<String>()
        val guard = fake.guard(logs)

        guard.acquire()
        assertEquals(AudioManager.MODE_IN_COMMUNICATION, fake.mode)
        assertEquals(listOf(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER), fake.setDevices.map { it.type })
        assertTrue(logs.contains("CommAudio mode=IN_COMMUNICATION speaker=true"))

        guard.release()
        assertEquals(AudioManager.MODE_NORMAL, fake.mode)
        assertEquals(1, fake.clearCalls)
    }

    @Test fun communicationAudioGuardTransfersOwnershipToNewCapture() {
        val fake = FakeCommAudio()
        val logs = mutableListOf<String>()
        val guard = fake.guard(logs)
        val first = Any()
        val second = Any()

        guard.acquire(first)
        guard.acquire(second)
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION), fake.modeWrites)
        assertEquals(1, fake.setDevices.size)

        // The old capture's cleanup must not restore audio while the new capture owns it.
        guard.release(first)
        assertEquals(AudioManager.MODE_IN_COMMUNICATION, fake.mode)
        assertEquals(0, fake.clearCalls)
        assertFalse(logs.contains("CommAudio restored"))

        guard.release(second)
        assertEquals(AudioManager.MODE_NORMAL, fake.mode)
        assertEquals(1, fake.clearCalls)
        assertEquals(1, logs.count { it == "CommAudio restored" })
    }

    @Test fun aecAndNsAttachEnableAndReleaseCleanly() {
        val aec = FakeEffect()
        val ns = FakeEffect()
        val logs = mutableListOf<String>()
        val session = AudioEffectSession(
            createAec = { aec },
            createNs = { ns },
            log = { logs.add(it) },
        )
        assertTrue(session.attachAndEnable())
        assertTrue(session.aecEnabled)
        assertTrue(session.nsEnabled)
        assertTrue(aec.enabled)
        assertTrue(ns.enabled)
        assertTrue(logs.any { it.contains("aec=true ns=true") })

        session.release()
        assertTrue(session.released)
        assertFalse(session.aecEnabled)
        assertFalse(session.nsEnabled)
        assertTrue(aec.released)
        assertTrue(ns.released)
        assertEquals(1, aec.releaseCalls)
        assertEquals(1, ns.releaseCalls)

        // Double release must not touch the native handles again.
        session.release()
        assertEquals(1, aec.releaseCalls)
        assertEquals(1, ns.releaseCalls)
    }

    @Test fun missingOrFailedEffectsLogFalseAndReleaseFailedHandles() {
        val ns = FakeEffect(enableResult = false)
        val logs = mutableListOf<String>()
        val session = AudioEffectSession(
            createAec = { null },
            createNs = { ns },
            log = { logs.add(it) },
        )
        assertFalse(session.attachAndEnable())
        assertFalse(session.aecEnabled)
        assertFalse(session.nsEnabled)
        assertTrue(ns.released)
        assertEquals(1, ns.releaseCalls)
        assertTrue(logs.any { it.contains("aec=false ns=false") })
    }

    @Test fun audioSourcePipePolicyFallsBackOnceOnFirstError() {
        assertFalse(SttAudioSourcePolicy.shouldUsePipe(32, false))
        assertTrue(SttAudioSourcePolicy.shouldUsePipe(33, false))
        assertFalse(SttAudioSourcePolicy.shouldUsePipe(33, true))

        assertTrue(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_AUDIO, usingPipe = true, fallbackTried = false,
            )
        )
        assertTrue(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_CLIENT, usingPipe = true, fallbackTried = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_AUDIO, usingPipe = true, fallbackTried = true,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_AUDIO, usingPipe = false, fallbackTried = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS, usingPipe = true, fallbackTried = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, usingPipe = true, fallbackTried = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, usingPipe = true, fallbackTried = false,
            )
        )
        assertTrue(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_SERVER_DISCONNECTED, usingPipe = true, fallbackTried = false,
            )
        )
        // Normal silence / no-match results must keep using the AEC/NS pipe.
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_NO_MATCH, usingPipe = true, fallbackTried = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackOnError(
                SpeechRecognizer.ERROR_SPEECH_TIMEOUT, usingPipe = true, fallbackTried = false,
            )
        )
        // A writer that exits before the recognizer starts listening must recover via mic.
        assertEquals(
            CommandPipeExitPolicy.Recovery.START_STANDARD_MIC,
            CommandPipeExitPolicy.onWriterExit(stopRequested = false, listeningStarted = false),
        )
        assertEquals(
            CommandPipeExitPolicy.Recovery.NONE,
            CommandPipeExitPolicy.onWriterExit(stopRequested = true, listeningStarted = false),
        )
        assertEquals(
            CommandPipeExitPolicy.Recovery.NONE,
            CommandPipeExitPolicy.onWriterExit(stopRequested = false, listeningStarted = true),
        )
        assertEquals(
            CommandPipeExitPolicy.Recovery.NONE,
            CommandPipeExitPolicy.onWriterExit(stopRequested = true, listeningStarted = true),
        )
        assertTrue(
            CommandPipeExitPolicy.shouldStartStandardMicFallback(
                generationMatches = true,
                tokenMatches = true,
                commandMode = true,
                paused = false,
                commandPipeCleared = true,
                listeningStarted = false,
            )
        )
        assertFalse(
            CommandPipeExitPolicy.shouldStartStandardMicFallback(
                generationMatches = false,
                tokenMatches = true,
                commandMode = true,
                paused = false,
                commandPipeCleared = true,
                listeningStarted = false,
            )
        )
        assertFalse(
            CommandPipeExitPolicy.shouldStartStandardMicFallback(
                generationMatches = true,
                tokenMatches = false,
                commandMode = true,
                paused = false,
                commandPipeCleared = true,
                listeningStarted = false,
            )
        )
        assertFalse(
            CommandPipeExitPolicy.shouldStartStandardMicFallback(
                generationMatches = true,
                tokenMatches = true,
                commandMode = true,
                paused = true,
                commandPipeCleared = true,
                listeningStarted = false,
            )
        )
        assertFalse(
            CommandPipeExitPolicy.shouldStartStandardMicFallback(
                generationMatches = true,
                tokenMatches = true,
                commandMode = true,
                paused = false,
                commandPipeCleared = false,
                listeningStarted = false,
            )
        )
        assertFalse(
            CommandPipeExitPolicy.shouldStartStandardMicFallback(
                generationMatches = true,
                tokenMatches = true,
                commandMode = true,
                paused = false,
                commandPipeCleared = true,
                listeningStarted = true,
            )
        )
    }

    @Test fun audioSourcePipeCommitsFinalFlaggedPartial() {
        assertTrue(SttPartialResultPolicy.isFinalPartial(usingPipe = true, finalFlag = true))
        assertFalse(SttPartialResultPolicy.isFinalPartial(usingPipe = true, finalFlag = false))
        assertFalse(SttPartialResultPolicy.isFinalPartial(usingPipe = false, finalFlag = true))

        assertTrue(
            SttPartialResultPolicy.shouldCommit(
                usingPipe = true, finalFlag = true, alreadyDelivered = false, text = "open camera",
            )
        )
        assertFalse(
            SttPartialResultPolicy.shouldCommit(
                usingPipe = true, finalFlag = false, alreadyDelivered = false, text = "open camera",
            )
        )
        assertFalse(
            SttPartialResultPolicy.shouldCommit(
                usingPipe = true, finalFlag = true, alreadyDelivered = true, text = "open camera",
            )
        )
        assertFalse(
            SttPartialResultPolicy.shouldCommit(
                usingPipe = true, finalFlag = true, alreadyDelivered = false, text = "  ",
            )
        )
        assertFalse(
            SttPartialResultPolicy.shouldCommit(
                usingPipe = false, finalFlag = true, alreadyDelivered = false, text = "open camera",
            )
        )

        assertTrue(
            SttPartialResultPolicy.shouldUseLastPartialFallback(
                usingPipe = true, alreadyDelivered = false, candidatesEmpty = true, lastPartial = "open camera",
            )
        )
        assertFalse(
            SttPartialResultPolicy.shouldUseLastPartialFallback(
                usingPipe = true, alreadyDelivered = false, candidatesEmpty = false, lastPartial = "open camera",
            )
        )
        assertTrue(
            SttPartialResultPolicy.shouldUseEndOfSpeechFallback(
                usingPipe = true, alreadyDelivered = false, lastPartial = "open camera",
            )
        )
        assertFalse(
            SttPartialResultPolicy.shouldUseEndOfSpeechFallback(
                usingPipe = false, alreadyDelivered = false, lastPartial = "open camera",
            )
        )
        assertTrue(SttPartialResultPolicy.END_OF_SPEECH_FALLBACK_MS in 300L..700L)
    }

    @Test fun transcriptRerankerFoldsAccentsAndContactBiasing() {
        assertEquals(
            "call jose garcia",
            TranscriptReranker.rerank(
                listOf("call maria lopez", "call jose garcia"),
                listOf("José García"),
            ),
        )
    }

    @Test fun transcriptRerankerShortBiasMatchesWholeWordsOnly() {
        // Short biases must not match inside unrelated words.
        assertEquals(
            "open settings",
            TranscriptReranker.rerank(listOf("open settings", "open logo"), listOf("Go")),
        )
        assertEquals(
            "open settings",
            TranscriptReranker.rerank(listOf("open settings", "open alarm"), listOf("Al")),
        )
        assertEquals(
            "open settings",
            TranscriptReranker.rerank(listOf("open settings", "open window"), listOf("In")),
        )
        assertEquals(
            "open settings",
            TranscriptReranker.rerank(listOf("open settings", "open atv"), listOf("TV")),
        )
        // Whole-token matches still bias short words.
        assertEquals(
            "go home",
            TranscriptReranker.rerank(listOf("open settings", "go home"), listOf("Go")),
        )
        assertEquals(
            "message al",
            TranscriptReranker.rerank(listOf("open alarm", "message al"), listOf("Al")),
        )
        assertEquals(
            "sign in",
            TranscriptReranker.rerank(listOf("open settings", "sign in"), listOf("In")),
        )
        assertEquals(
            "open smart tv",
            TranscriptReranker.rerank(listOf("open settings", "open smart tv"), listOf("TV")),
        )
    }

    @Test fun audioSourcePipeDoesNotFallbackOnTimeoutsWhileMusicActive() {
        var streak = 0
        streak = SttAudioSourcePolicy.nextTimeoutStreak(
            streak, usingPipe = true, error = SpeechRecognizer.ERROR_NO_MATCH,
            speechEnergySeen = true, transcriptDelivered = false, musicActive = true,
        )
        assertEquals(0, streak)
        streak = SttAudioSourcePolicy.nextTimeoutStreak(
            streak, usingPipe = true, error = SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
            speechEnergySeen = true, transcriptDelivered = false, musicActive = true,
        )
        assertEquals(0, streak)
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = false, timeoutStreak = 2,
                speechEnergySeen = true, transcriptDelivered = false, musicActive = true,
            )
        )
        // Once media stops, the normal timeout fallback still works.
        assertTrue(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = false, timeoutStreak = 2,
                speechEnergySeen = true, transcriptDelivered = false, musicActive = false,
            )
        )
        assertEquals(
            1,
            SttAudioSourcePolicy.nextTimeoutStreak(
                0, usingPipe = true, error = SpeechRecognizer.ERROR_NO_MATCH,
                speechEnergySeen = true, transcriptDelivered = false, musicActive = false,
            ),
        )
    }

    @Test fun audioModeNamesAreStableForDebugState() {
        assertEquals("NORMAL", audioModeName(AudioManager.MODE_NORMAL))
        assertEquals("IN_COMMUNICATION", audioModeName(AudioManager.MODE_IN_COMMUNICATION))
        assertEquals("IN_CALL", audioModeName(AudioManager.MODE_IN_CALL))
        assertEquals("RINGTONE", audioModeName(AudioManager.MODE_RINGTONE))
    }

    @Test fun silentPipeFallsBackAfterTwoTimeoutsWithSpeechEnergyAndNoTranscript() {
        assertEquals(0.02, SttAudioSourcePolicy.SPEECH_ENERGY_THRESHOLD, 0.0001)
        assertEquals(2, SttAudioSourcePolicy.PIPE_TIMEOUT_FALLBACK_COUNT)
        var streak = 0
        streak = SttAudioSourcePolicy.nextTimeoutStreak(
            streak, usingPipe = true, error = SpeechRecognizer.ERROR_NO_MATCH,
            speechEnergySeen = true, transcriptDelivered = false,
        )
        assertEquals(1, streak)
        streak = SttAudioSourcePolicy.nextTimeoutStreak(
            streak, usingPipe = true, error = SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
            speechEnergySeen = true, transcriptDelivered = false,
        )
        assertEquals(2, streak)
        assertTrue(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = false, timeoutStreak = streak,
                speechEnergySeen = true, transcriptDelivered = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = true, timeoutStreak = streak,
                speechEnergySeen = true, transcriptDelivered = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = false, fallbackTried = false, timeoutStreak = streak,
                speechEnergySeen = true, transcriptDelivered = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = false, timeoutStreak = 1,
                speechEnergySeen = true, transcriptDelivered = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = false, timeoutStreak = streak,
                speechEnergySeen = false, transcriptDelivered = false,
            )
        )
        assertFalse(
            SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                usingPipe = true, fallbackTried = false, timeoutStreak = streak,
                speechEnergySeen = true, transcriptDelivered = true,
            )
        )
        assertEquals(
            0,
            SttAudioSourcePolicy.nextTimeoutStreak(
                streak, usingPipe = true, error = SpeechRecognizer.ERROR_NO_MATCH,
                speechEnergySeen = false, transcriptDelivered = false,
            ),
        )
        assertEquals(
            0,
            SttAudioSourcePolicy.nextTimeoutStreak(
                streak, usingPipe = true, error = SpeechRecognizer.ERROR_AUDIO,
                speechEnergySeen = true, transcriptDelivered = false,
            ),
        )
        assertEquals(
            0,
            SttAudioSourcePolicy.nextTimeoutStreak(
                streak, usingPipe = false, error = SpeechRecognizer.ERROR_NO_MATCH,
                speechEnergySeen = true, transcriptDelivered = false,
            ),
        )
    }

    @Test fun biasingPrioritizesScreenThenContactsThenAppsWithinCap() {
        val screen = (1..50).map { "Screen $it" }
        val contacts = (1..80).map { "Contact $it" }
        val apps = (1..100).map { "App $it" }
        val composed = SttBiasing.compose(screen, contacts, apps)
        assertEquals(SttBiasing.MAX_STRINGS, composed.size)
        assertEquals("Screen 1", composed.first())
        assertTrue(composed.take(40).all { it.startsWith("Screen ") })
        assertTrue(composed.drop(40).take(60).all { it.startsWith("Contact ") })
        assertTrue(composed.drop(100).all { it.startsWith("App ") })
        assertTrue(composed.contains("Contact 60"))
        assertFalse(composed.contains("Contact 61"))
        assertTrue(composed.contains("App 50"))
        assertFalse(composed.contains("App 51"))

        // Dedupe is case-insensitive and whitespace is cleaned.
        val deduped = SttBiasing.compose(
            listOf("  WhatsApp  ", "whatsapp"),
            listOf("Mom", "mom"),
            listOf("WhatsApp", "Chrome"),
        )
        assertEquals(listOf("WhatsApp", "Mom", "Chrome"), deduped)
    }

    @Test fun contactIndexResolvesNamesPhonesEmailsAndPrefixes() {
        val index = ContactIndex(
            listOf(
                ContactRecord("Sam Carter", "+1 555 0100", "sam@example.com"),
                ContactRecord("José García", "+1 555 0101", "jose@example.com"),
                ContactRecord("Mom", "+1 555 0102", null),
            )
        )
        assertEquals("Sam Carter", index.resolve("sam")?.displayName)
        assertEquals("Sam Carter", index.resolve("Sam Carter")?.displayName)
        assertEquals("José García", index.resolve("jose garcia")?.displayName)
        assertEquals("+1 555 0100", index.phone("Sam Carter"))
        assertEquals("+1 555 0102", index.phone("mom"))
        assertEquals("+1 999 0000", index.phone("+1 999 0000"))
        assertEquals("sam@example.com", index.email("sam"))
        assertEquals("typed@example.com", index.email("typed@example.com"))
        assertNull(index.phone("Unknown Person"))

        val sam = index.longestPrefixMatch("Sam Carter hello there")
        assertNotNull(sam)
        assertEquals("Sam Carter", sam!!.first.displayName)
        assertEquals("hello there", sam.second)
        val mom = index.longestPrefixMatch("mom i'm on my way")
        assertNotNull(mom)
        assertEquals("Mom", mom!!.first.displayName)
        assertEquals("i'm on my way", mom.second)
        assertNull(index.longestPrefixMatch("nobody here"))
    }

    @Test fun contactIndexMatchesMultiWordPrefixesAndDetectsAmbiguity() {
        val work = ContactRecord("John Smith (Work)", "+1 555 0110", "john.work@example.com")
        val home = ContactRecord("John Smith (Home)", "+1 555 0111", "john.home@example.com")
        val unique = ContactIndex(listOf(work))
        val hit = unique.longestPrefixMatch("John Smith hello there")
        assertNotNull(hit)
        assertEquals("John Smith (Work)", hit!!.first.displayName)
        assertEquals("hello there", hit.second)
        assertEquals(work, unique.resolveUnique("John Smith"))

        val ambiguous = ContactIndex(listOf(work, home))
        assertNull(ambiguous.longestPrefixMatch("John Smith hello there"))
        assertNull(ambiguous.resolveUnique("John Smith"))
        assertNotNull(ambiguous.resolve("John Smith"))
        assertNull(ambiguous.phone("John Smith"))
        assertNull(ambiguous.email("John Smith"))
    }

    @Test fun speculativeSnapshotCacheThrottlesAndExpires() {
        val cache = SpeculativeSnapshotCache(minIntervalMs = 400L, maxAgeMs = 800L)
        val nodes = listOf(PickNode(1, "Send", "tap"))
        assertTrue(cache.shouldPrefetch(1_000L))
        cache.markPrefetched(1_000L)
        assertFalse(cache.shouldPrefetch(1_399L))
        assertTrue(cache.shouldPrefetch(1_400L))

        cache.store("com.example.chat", nodes, 1_000L)
        assertEquals(nodes, cache.take("com.example.chat", 1_800L))
        // Consumed once.
        assertNull(cache.take("com.example.chat", 1_800L))

        cache.store("com.example.chat", nodes, 1_000L)
        assertNull(cache.take("com.example.other", 1_200L))
        cache.store("com.example.chat", nodes, 1_000L)
        assertNull(cache.take("com.example.chat", 1_801L))

        cache.clear()
        assertTrue(cache.shouldPrefetch(2_000L))
        assertNull(cache.take("com.example.chat", 2_000L))
    }
}
