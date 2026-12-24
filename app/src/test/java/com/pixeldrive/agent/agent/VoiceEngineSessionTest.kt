package com.pixeldrive.agent.agent

import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.SpeechRecognizer
import kotlinx.coroutines.Job
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.FileDescriptor

class VoiceEngineSessionTest {
    private class FakeCommAudio {
        var mode: Int = AudioManager.MODE_NORMAL
        val modeWrites = mutableListOf<Int>()
        var clearCalls = 0

        val guard = CommunicationAudioGuard(
            getMode = { mode },
            setMode = { mode = it; modeWrites.add(it) },
            availableDevices = { listOf(CommAudioDevice(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER)) },
            setCommunicationDevice = { true },
            clearCommunicationDevice = { clearCalls++ },
            log = {},
        )
    }

    private class FakeRecognizer : VoiceRecognizer {
        var listener: RecognitionListener? = null
        var starts = 0
        var cancels = 0
        var destroys = 0

        override fun setRecognitionListener(listener: RecognitionListener) {
            this.listener = listener
        }

        override fun startListening(intent: Any) {
            starts++
        }

        override fun cancel() {
            cancels++
        }

        override fun destroy() {
            destroys++
        }
    }

    private class FakePipeEnd : CommandPipeEnd {
        override val fileDescriptor: FileDescriptor = FileDescriptor()
        override val parcelFileDescriptor: ParcelFileDescriptor? = null
        var closed = false

        override fun close() {
            closed = true
        }
    }

    private class QueuedMainPoster : MainPoster {
        private val queue = ArrayDeque<Runnable>()

        override fun isMainThread(): Boolean = true

        override fun post(runnable: Runnable): Boolean {
            queue.addLast(runnable)
            return true
        }

        override fun postDelayed(runnable: Runnable, delayMillis: Long): Boolean {
            queue.addLast(runnable)
            return true
        }

        override fun removeCallbacks(runnable: Runnable) {
            queue.remove(runnable)
        }

        fun drain() {
            while (queue.isNotEmpty()) queue.removeFirst().run()
        }
    }

    private class NoopCallback : VoiceEngine.Callback {
        override fun onKeyword(keyword: String) = Unit
        override fun onSpeechActivity() = Unit
        override fun onStatus(status: String) = Unit
    }

    @Test fun voiceEngineSessionHoldsGuardAcrossPipeRestartsAndReleasesAtLifecycleBoundaries() {
        val audio = FakeCommAudio()
        val recognizer = FakeRecognizer()
        val main = QueuedMainPoster()
        val pipes = mutableListOf<Pair<FakePipeEnd, FakePipeEnd>>()
        lateinit var engine: VoiceEngine
        engine = VoiceEngine(
            context = null,
            callback = NoopCallback(),
            phoneIndexProvider = { PhoneIndex(emptyList(), emptyList()) },
            audioManager = null,
            commAudio = audio.guard,
            micPermission = { true },
            sttAvailable = { true },
            localeProvider = { "en-IN" },
            contactRefresh = {},
            contactsProvider = { emptyList() },
            recognizerFactory = { recognizer },
            commandIntentFactory = { _, _ -> Any() },
            pipeFactory = {
                val read = FakePipeEnd()
                val write = FakePipeEnd()
                pipes += read to write
                read to write
            },
            pipeJobFactory = { pipe, currentRecognizer, generation, token ->
                pipe.listeningStarted = true
                engine.onCommandPipeReady(pipe, currentRecognizer, generation, token)
                Job().also { job ->
                    job.invokeOnCompletion {
                        pipe.read.close()
                        pipe.write.close()
                    }
                }
            },
            sdkInt = 33,
            main = main,
        )

        assertTrue(engine.startCommandCapture())
        main.drain()
        assertEquals(VoiceEngine.Mode.COMMAND, engine.currentMode())
        assertEquals(AudioManager.MODE_IN_COMMUNICATION, audio.mode)
        assertEquals(listOf(AudioManager.MODE_IN_COMMUNICATION), audio.modeWrites)
        assertEquals(0, audio.clearCalls)
        assertEquals(1, recognizer.starts)
        assertTrue(engine.isUsingAudioSourcePipe())
        assertEquals(1, pipes.size)

        // Real CommandPipeSession teardown and restart must not release or re-acquire the guard.
        repeat(3) { restart ->
            engine.stopCommandPipe()
            assertFalse(engine.isUsingAudioSourcePipe())
            val listener = recognizer.listener ?: error("recognition listener was not attached")
            listener.onError(SpeechRecognizer.ERROR_NO_MATCH)
            main.drain()
            assertEquals(restart + 2, recognizer.starts)
            assertTrue(engine.isUsingAudioSourcePipe())
            assertEquals(restart + 2, pipes.size)
            assertEquals(AudioManager.MODE_IN_COMMUNICATION, audio.mode)
            assertEquals(1, audio.modeWrites.size)
            assertEquals(0, audio.clearCalls)
        }

        engine.pauseCommandCapture()
        main.drain()
        assertTrue(engine.isPaused())
        assertEquals(AudioManager.MODE_NORMAL, audio.mode)
        assertEquals(1, audio.clearCalls)
        assertTrue(pipes.all { (read, write) -> read.closed && write.closed })

        assertTrue(engine.resumeCommandCapture())
        main.drain()
        assertFalse(engine.isPaused())
        assertEquals(AudioManager.MODE_IN_COMMUNICATION, audio.mode)
        assertEquals(
            listOf(
                AudioManager.MODE_IN_COMMUNICATION,
                AudioManager.MODE_NORMAL,
                AudioManager.MODE_IN_COMMUNICATION,
            ),
            audio.modeWrites,
        )
        assertEquals(5, recognizer.starts)
        assertTrue(engine.isUsingAudioSourcePipe())

        engine.stop()
        main.drain()
        assertEquals(VoiceEngine.Mode.NONE, engine.currentMode())
        assertEquals(AudioManager.MODE_NORMAL, audio.mode)
        assertEquals(2, audio.clearCalls)

        assertTrue(engine.startCommandCapture())
        main.drain()
        assertEquals(AudioManager.MODE_IN_COMMUNICATION, audio.mode)
        assertEquals(6, recognizer.starts)
        engine.close()
        main.drain()
        assertEquals(AudioManager.MODE_NORMAL, audio.mode)
        assertEquals(3, audio.clearCalls)
    }

    @Test fun errorRecoveryHandlesPermissionDisconnectClientAndBusyCleanly() {
        val audio = FakeCommAudio()
        val recognizers = mutableListOf<FakeRecognizer>()
        val statuses = mutableListOf<String>()
        val main = QueuedMainPoster()
        val engine = VoiceEngine(
            context = null,
            callback = object : VoiceEngine.Callback {
                override fun onKeyword(keyword: String) = Unit
                override fun onSpeechActivity() = Unit
                override fun onStatus(status: String) { statuses += status }
            },
            phoneIndexProvider = { PhoneIndex(emptyList(), emptyList()) },
            audioManager = null,
            commAudio = audio.guard,
            micPermission = { true },
            sttAvailable = { true },
            localeProvider = { "en-IN" },
            contactRefresh = {},
            contactsProvider = { emptyList() },
            recognizerFactory = { FakeRecognizer().also(recognizers::add) },
            commandIntentFactory = { _, _ -> Any() },
            pipeFactory = { null },
            sdkInt = 31,
            main = main,
        )

        assertTrue(engine.startCommandCapture())
        main.drain()
        assertEquals(1, recognizers.size)
        assertEquals(1, recognizers[0].starts)

        // ERROR_RECOGNIZER_BUSY cancels and reuses the same recognizer.
        recognizers[0].listener!!.onError(SpeechRecognizer.ERROR_RECOGNIZER_BUSY)
        main.drain()
        assertEquals(1, recognizers.size)
        assertEquals(1, recognizers[0].cancels)
        assertEquals(2, recognizers[0].starts)

        // ERROR_SERVER_DISCONNECTED recreates the dead recognizer binding.
        recognizers[0].listener!!.onError(SpeechRecognizer.ERROR_SERVER_DISCONNECTED)
        main.drain()
        assertEquals(2, recognizers.size)
        assertEquals(1, recognizers[0].destroys)
        assertEquals(1, recognizers[1].starts)

        // ERROR_CLIENT on standard mic also recreates the recognizer.
        recognizers[1].listener!!.onError(SpeechRecognizer.ERROR_CLIENT)
        main.drain()
        assertEquals(3, recognizers.size)
        assertEquals(1, recognizers[1].destroys)
        assertEquals(1, recognizers[2].starts)

        // ERROR_INSUFFICIENT_PERMISSIONS releases audio, stops recognizer, and clears COMMAND mode.
        recognizers[2].listener!!.onError(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS)
        main.drain()
        assertEquals(VoiceEngine.Mode.NONE, engine.currentMode())
        assertEquals(AudioManager.MODE_NORMAL, audio.mode)
        assertEquals(1, recognizers[2].destroys)
        assertTrue(statuses.contains("Microphone permission is required."))

        engine.close()
        main.drain()
    }

    @Test fun transcriptRerankerIgnoresEmptyNormalizedCandidates() {
        assertEquals(
            "WhatsApp",
            TranscriptReranker.rerank(listOf("!!!", "WhatsApp"), listOf("WhatsApp")),
        )
    }

    @Test fun cachedSttLocaleSkipsFailedProbeOnSubsequentSessions() {
        val audio = FakeCommAudio()
        val recognizer = FakeRecognizer()
        val main = QueuedMainPoster()
        var savedLocale: String? = null
        val engine = VoiceEngine(
            context = null,
            callback = NoopCallback(),
            phoneIndexProvider = { PhoneIndex(emptyList(), emptyList()) },
            audioManager = null,
            commAudio = audio.guard,
            micPermission = { true },
            sttAvailable = { true },
            localeProvider = { "en-IN" },
            cachedLocaleProvider = { savedLocale },
            cachedLocaleSaver = { savedLocale = it },
            contactRefresh = {},
            contactsProvider = { emptyList() },
            recognizerFactory = { recognizer },
            commandIntentFactory = { _, _ -> Any() },
            pipeFactory = { null },
            sdkInt = 31,
            main = main,
        )
        assertTrue(engine.startCommandCapture())
        main.drain()
        assertEquals("en-IN", engine.currentEffectiveLocaleForTest())
        recognizer.listener!!.onError(SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE)
        main.drain()
        assertTrue("fallback locale must be cached", !savedLocale.isNullOrBlank() && savedLocale != "en-IN")
        val cached = savedLocale!!
        engine.stop()
        main.drain()
        assertTrue(engine.startCommandCapture())
        main.drain()
        assertEquals(cached, engine.currentEffectiveLocaleForTest())
        engine.close()
        main.drain()
    }
}
