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
}
