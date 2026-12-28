package com.pixeldrive.agent.agent

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioPlaybackConfiguration
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.session.MediaSession
import com.pixeldrive.agent.system.PixelDriveNotificationListener
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.KeywordSpotter
import com.k2fsa.sherpa.onnx.KeywordSpotterConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.AgentSettings
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.FileDescriptor
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt
import java.text.Normalizer

/**
 * On-device audio pipeline:
 *  - Android's built-in on-device SpeechRecognizer for command STT (accent-aware
 *    locale, 5 n-best hypotheses reranked against screen labels, contacts and
 *    installed apps, biasing strings and 500 ms complete-silence endpointing);
 *  - API 33+ feeds AEC/NS-cleaned 16 kHz mono PCM through a pipe via
 *    RecognizerIntent.EXTRA_AUDIO_SOURCE, with automatic fallback to the standard
 *    microphone input if the recognizer rejects the audio source;
 *  - sherpa-onnx KeywordSpotter (6 MB) only when the user opts into hands-free
 *    mode for TikTok/Reels/Shorts.
 * It never records or writes audio to flash.
 */
/** Main-thread posting seam so the VoiceEngine session lifecycle is testable on the host JVM. */
internal interface MainPoster {
    fun isMainThread(): Boolean
    fun post(runnable: Runnable): Boolean
    fun postDelayed(runnable: Runnable, delayMillis: Long): Boolean
    fun removeCallbacks(runnable: Runnable)
}

private class HandlerMainPoster : MainPoster {
    private val handler = Handler(Looper.getMainLooper())
    override fun isMainThread(): Boolean = Looper.myLooper() == Looper.getMainLooper()
    override fun post(runnable: Runnable): Boolean = handler.post(runnable)
    override fun postDelayed(runnable: Runnable, delayMillis: Long): Boolean = handler.postDelayed(runnable, delayMillis)
    override fun removeCallbacks(runnable: Runnable) = handler.removeCallbacks(runnable)
}

/** Recognizer seam so VoiceEngine restarts can be driven without Android services. */
internal interface VoiceRecognizer {
    fun setRecognitionListener(listener: RecognitionListener)
    fun startListening(intent: Any)
    fun cancel()
    fun destroy()
}

private class AndroidVoiceRecognizer(private val real: SpeechRecognizer) : VoiceRecognizer {
    override fun setRecognitionListener(listener: RecognitionListener) = real.setRecognitionListener(listener)
    override fun startListening(intent: Any) { real.startListening(intent as Intent) }
    override fun cancel() = real.cancel()
    override fun destroy() = real.destroy()
}

/** One end of the AEC/NS audio pipe. */
internal interface CommandPipeEnd {
    val fileDescriptor: FileDescriptor
    val parcelFileDescriptor: ParcelFileDescriptor?
    fun close()
}

private class ParcelPipeEnd(private val pfd: ParcelFileDescriptor) : CommandPipeEnd {
    override val fileDescriptor: FileDescriptor get() = pfd.fileDescriptor
    override val parcelFileDescriptor: ParcelFileDescriptor? get() = pfd
    override fun close() { runCatching { pfd.close() } }
}

class VoiceEngine internal constructor(
    private val context: Context?,
    private val callback: Callback,
    private val screenLabelsProvider: () -> List<String> = { emptyList() },
    private val phoneIndexProvider: () -> PhoneIndex = { PhoneIndex.get(requireNotNull(context)) },
    private val audioManager: AudioManager? = context?.getSystemService(AudioManager::class.java),
    private val commAudio: CommunicationAudioGuard = communicationAudioGuard(requireNotNull(audioManager)),
    private val micPermission: () -> Boolean = {
        context?.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    },
    private val sttAvailable: () -> Boolean = {
        context != null && runCatching { SpeechRecognizer.isOnDeviceRecognitionAvailable(context) }.getOrDefault(false)
    },
    private val localeProvider: () -> String = {
        context?.let { AgentSettings.sttLocale(it) } ?: AgentSettings.LOCALE_EN_IN
    },
    private val cachedLocaleProvider: () -> String? = {
        context?.let { AgentSettings.cachedSttLocale(it) }
    },
    private val cachedLocaleSaver: (String) -> Unit = { tag ->
        context?.let { AgentSettings.setCachedSttLocale(it, tag) }
    },
    private val contactRefresh: () -> Unit = {
        context?.let { runCatching { ContactStore.refreshAsync(it) } }
    },
    private val contactsProvider: () -> List<String> = {
        context?.let { runCatching { ContactStore.get(it).displayNames() }.getOrDefault(emptyList()) }.orEmpty()
    },
    private val recognizerFactory: (Context?) -> VoiceRecognizer? = { ctx ->
        ctx?.let {
            runCatching { AndroidVoiceRecognizer(SpeechRecognizer.createOnDeviceSpeechRecognizer(it)) }.getOrNull()
        }
    },
    private val commandIntentFactory: ((Boolean, ParcelFileDescriptor?) -> Any)? = null,
    private val pipeFactory: (() -> Pair<CommandPipeEnd, CommandPipeEnd>?)? = null,
    private val pipeJobFactory: ((CommandPipeSession, VoiceRecognizer, Long, Long) -> Job)? = null,
    private val sdkInt: Int = Build.VERSION.SDK_INT,
    private val main: MainPoster = HandlerMainPoster(),
    private val playbackTracker: MediaPlaybackTracker = MediaPlaybackTracker(clock = { SystemClock.uptimeMillis() }),
    private val onMediaStateChanged: (Boolean) -> Unit = {},
) : AutoCloseable {
    interface Callback {
        fun onKeyword(keyword: String)
        fun onWakeWord(wakeWord: WakeWord) {}
        fun onSpeechActivity()
        fun onStatus(status: String)
        /** Text from the system on-device recognizer. */
        fun onTranscript(text: String) {}
        /** Optional live partial transcript while speech is still being captured. */
        fun onPartialTranscript(text: String) {}
    }

    enum class Mode { NONE, BLIND_KWS, WAKE_KWS, COMMAND }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var job: Job? = null
    @Volatile private var loopGeneration = 0L
    @Volatile private var mode = Mode.NONE
    private var wakeSpotter: KeywordSpotter? = null
    private var blindSpotter: KeywordSpotter? = null
    private var commandAudio: AudioRecord? = null
    private var audioEffects: AudioEffectSession? = null
    private val commandAudioOwner = Any()

    internal class CommandPipeSession(
        val read: CommandPipeEnd,
        val write: CommandPipeEnd,
    ) {
        @Volatile var active = true
        @Volatile var stopRequested = false
        @Volatile var listeningStarted = false
        @Volatile var recorder: AudioRecord? = null
        @Volatile var recorderStopped = false
        @Volatile var recorderReleased = false
        val recorderLock = Any()
        @Volatile var speechEnergySeen = false
        @Volatile var job: Job? = null
    }

    @Volatile private var commandPipe: CommandPipeSession? = null
    @Volatile private var usingAudioSourcePipe = false
    @Volatile private var audioSourceFallbackTried = false
    @Volatile private var pipeTimeoutStreak = 0
    @Volatile private var systemRecognizer: VoiceRecognizer? = null
    @Volatile private var systemRestart: Runnable? = null
    private val biasingRefreshRunning = AtomicBoolean(false)
    @Volatile private var biasingRefreshPending = false
    @Volatile private var activeBiasing: List<String> = emptyList()
    @Volatile private var activeScreenLabels: List<String> = emptyList()
    @Volatile private var activeContactNames: List<String> = emptyList()
    @Volatile private var activeAppNames: List<String> = emptyList()
    @Volatile private var effectiveLocale: String = AgentSettings.LOCALE_EN_IN
    @Volatile private var localeFallbackTried = false
    @Volatile private var paused = false
    @Volatile private var listenerToken = 0L
    @Volatile private var pipeFinalDelivered = false
    @Volatile private var lastPartialText = ""
    private var partialCommit: Runnable? = null
    private var fastPartialCommit: Runnable? = null
    private val fastPartialTracker = FastPartialCommitPolicy.Tracker()
    private val turnEndpoint = TurnEndpointStateMachine()
    private val audioRing = AudioRingBuffer()
    private val sileroVad by lazy { context?.let { SileroVadGate(it) } }
    private val muteState = MusicMuteStateMachine()
    private val pausedMediaTokens = mutableSetOf<MediaSession.Token>()
    private var speakerBleedCheck: Runnable? = null
    @Volatile private var lastReportedMediaActive = false
    @Volatile private var explicitVoiceSession = false
    private var audioFocusRequest: AudioFocusRequest? = null
    private var audioFocusHeld = false
    private val playbackCallback: AudioManager.AudioPlaybackCallback? =
        if (sdkInt >= Build.VERSION_CODES.O && audioManager != null) {
            object : AudioManager.AudioPlaybackCallback() {
                override fun onPlaybackConfigChanged(configs: MutableList<AudioPlaybackConfiguration>) {
                    val hasMedia = configs.any { cfg ->
                        val usage = runCatching { cfg.audioAttributes.usage }.getOrDefault(AudioAttributes.USAGE_UNKNOWN)
                        MediaPlaybackTracker.isMediaUsage(usage)
                    }
                    val prev = lastReportedMediaActive
                    playbackTracker.onCallbackState(hasMedia)
                    val nowActive = playbackTracker.isEffectivelyActive(fallbackActive = isMusicActiveRaw())
                    lastReportedMediaActive = nowActive
                    if (prev != nowActive) {
                        Log.i("PixelDriveVoice", "Speaker media playback active=$nowActive (callback=$hasMedia)")
                        onMediaStateChanged(nowActive)
                    }
                }
            }
        } else null

    init {
        AgentModels.nativeHooks.bind(ModelSlot.KWS, this) { releaseKwsNative() }
        val cb = playbackCallback
        val am = audioManager
        if (cb != null && am != null) {
            runCatching {
                am.registerAudioPlaybackCallback(cb, Handler(Looper.getMainLooper()))
                val initial = am.activePlaybackConfigurations.any { cfg ->
                    val usage = runCatching { cfg.audioAttributes.usage }.getOrDefault(AudioAttributes.USAGE_UNKNOWN)
                    MediaPlaybackTracker.isMediaUsage(usage)
                }
                playbackTracker.onCallbackState(initial)
                lastReportedMediaActive = playbackTracker.isEffectivelyActive(fallbackActive = isMusicActiveRaw())
            }
        }
    }

    /** Test/diagnostic hooks for KWS native model lifecycle. */
    fun kwsLoaded(): Boolean = wakeSpotter != null || blindSpotter != null
    fun prepareKwsForTest(): Boolean = runCatching { ensureSpotter(wakeOnly = true); wakeSpotter != null }.getOrDefault(false)

    fun currentMode(): Mode = mode
    internal fun currentEffectiveLocaleForTest(): String = effectiveLocale
    fun isPaused(): Boolean = paused
    fun isUsingAudioSourcePipe(): Boolean = usingAudioSourcePipe

    private fun isMusicActiveRaw(): Boolean = runCatching { audioManager?.isMusicActive == true }.getOrDefault(false)

    private fun isHeadsetConnected(): Boolean = runCatching {
        audioManager?.getDevices(AudioManager.GET_DEVICES_OUTPUTS)?.any { isHeadsetType(it.type) } == true
    }.getOrDefault(false)

    fun setExplicitVoiceSession(active: Boolean) {
        explicitVoiceSession = active
    }

    /** True while USAGE_MEDIA / USAGE_GAME / USAGE_UNKNOWN playback is active or within the sticky post-media cooldown. */
    fun isSpeakerMediaActive(): Boolean {
        val active = playbackTracker.isEffectivelyActive(fallbackActive = isMusicActiveRaw())
        lastReportedMediaActive = active
        return active
    }

    private fun isMusicActive(): Boolean = isSpeakerMediaActive()

    /** Notify VoiceEngine of the submitted command so pause/stop/mute skip auto-resume/unmute. */
    fun noteSubmittedCommand(text: String) {
        muteState.markCommand(text)
    }

    /** Request exclusive transient audio focus + MediaController pause + TikTok speaker-bleed mute fallback. */
    fun requestCommandAudioFocus(): Boolean {
        val am = audioManager ?: return false
        if (audioFocusHeld) return true
        val ok = if (sdkInt >= Build.VERSION_CODES.O) {
            val req = audioFocusRequest ?: AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE)
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANT)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAcceptsDelayedFocusGain(false)
                .setWillPauseWhenDucked(true)
                .setOnAudioFocusChangeListener { }
                .build()
                .also { audioFocusRequest = it }
            runCatching { am.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED }.getOrDefault(false)
        } else {
            @Suppress("DEPRECATION")
            runCatching {
                am.requestAudioFocus(null, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE) ==
                    AudioManager.AUDIOFOCUS_REQUEST_GRANTED
            }.getOrDefault(false)
        }
        audioFocusHeld = ok
        val paused = context?.let { ctx ->
            runCatching { PixelDriveNotificationListener.pauseActivePlayingMedia(ctx) }.getOrDefault(emptyList())
        }.orEmpty()
        if (paused.isNotEmpty()) {
            synchronized(pausedMediaTokens) { pausedMediaTokens.addAll(paused) }
        }
        scheduleSpeakerBleedMuteCheck()
        Log.i("PixelDriveVoice", "AudioFocus exclusive requested granted=$ok pausedSessions=${paused.size}")
        return ok
    }

    private fun scheduleSpeakerBleedMuteCheck() {
        cancelSpeakerBleedMuteCheck()
        val check = Runnable {
            speakerBleedCheck = null
            if (mode != Mode.COMMAND || paused) return@Runnable
            val am = audioManager ?: return@Runnable
            if (!isSpeakerMediaActive()) return@Runnable
            val alreadyMuted = runCatching { am.isStreamMute(AudioManager.STREAM_MUSIC) }.getOrDefault(false)
            if (muteState.enterCommandMute(alreadyMuted)) {
                runCatching { am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_MUTE, 0) }
                Log.i("PixelDriveVoice", "TikTok/Reels fallback: temporarily muted STREAM_MUSIC during COMMAND")
            }
        }
        speakerBleedCheck = check
        if (main.isMainThread()) main.postDelayed(check, 120L)
        else main.post { main.postDelayed(check, 120L) }
    }

    private fun cancelSpeakerBleedMuteCheck() {
        val pending = speakerBleedCheck ?: return
        speakerBleedCheck = null
        if (main.isMainThread()) main.removeCallbacks(pending)
        else main.post { main.removeCallbacks(pending) }
    }

    private fun restoreMusicAndMediaAfterCommand() {
        cancelSpeakerBleedMuteCheck()
        val am = audioManager
        if (am != null && muteState.exitCommandUnmute()) {
            runCatching { am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_UNMUTE, 0) }
            Log.i("PixelDriveVoice", "Restored STREAM_MUSIC volume after COMMAND")
        }
        val toResume = synchronized(pausedMediaTokens) {
            if (pausedMediaTokens.isEmpty()) emptySet()
            else {
                val copy = pausedMediaTokens.toSet()
                pausedMediaTokens.clear()
                copy
            }
        }
        if (toResume.isNotEmpty() && !muteState.lastCommandWasPauseOrStop) {
            context?.let { ctx ->
                runCatching { PixelDriveNotificationListener.resumeMediaSessions(ctx, toResume) }
            }
        }
        muteState.resetCommandFlags()
    }

    /** Abandon transient audio focus, restore temporary music mute, and selectively resume paused media. */
    fun abandonCommandAudioFocus() {
        restoreMusicAndMediaAfterCommand()
        if (!audioFocusHeld) return
        audioFocusHeld = false
        val am = audioManager ?: return
        if (sdkInt >= Build.VERSION_CODES.O) {
            audioFocusRequest?.let { runCatching { am.abandonAudioFocusRequest(it) } }
        } else {
            @Suppress("DEPRECATION")
            runCatching { am.abandonAudioFocus(null) }
        }
        Log.i("PixelDriveVoice", "AudioFocus exclusive abandoned")
    }

    private fun hasMicPermission(): Boolean = micPermission()

    fun startCommandCapture(): Boolean {
        if (!hasMicPermission()) {
            callback.onStatus("Microphone permission is required.")
            return false
        }
        stopLoop()
        val generation = ++loopGeneration
        mode = Mode.COMMAND
        paused = false
        audioSourceFallbackTried = false
        pipeTimeoutStreak = 0
        effectiveLocale = cachedLocaleProvider()?.takeIf { it.isNotBlank() } ?: localeProvider()
        localeFallbackTried = false
        contactRefresh()
        if (!systemSttAvailable()) {
            mode = Mode.NONE
            callback.onStatus("On-device speech recognition is unavailable on this phone.")
            Log.w("PixelDriveVoice", "STT engine unavailable: system on-device SpeechRecognizer missing")
            return false
        }
        // Hold communication audio for the whole command session, not per pipe restart.
        commAudio.acquire(commandAudioOwner)
        Log.i("PixelDriveVoice", "STT engine active: System On-Device STT (SpeechRecognizer)")
        refreshBiasingAsync()
        main.post {
            if (loopGeneration == generation && mode == Mode.COMMAND) startSystemCommandCapture(generation)
        }
        return true
    }

    private fun systemSttAvailable(): Boolean = sttAvailable()

    private data class BiasingSnapshot(
        val biasing: List<String>,
        val screen: List<String>,
        val contacts: List<String>,
        val apps: List<String>,
    )

    /** Visible screen labels, contacts and installed app names for accent-aware biasing. */
    private fun composeBiasingStrings(): BiasingSnapshot {
        val screen = SttBiasing.clean(runCatching { screenLabelsProvider() }.getOrDefault(emptyList()), 40)
        // Read the live index so apps installed after startup are biased immediately.
        val apps = SttBiasing.clean(runCatching { phoneIndexProvider().appLabels() }.getOrDefault(emptyList()), 80)
        val contacts = SttBiasing.clean(runCatching { contactsProvider() }.getOrDefault(emptyList()), 60)
        val combined = (screen + contacts + apps)
            .distinctBy { it.lowercase(Locale.ROOT) }
            .take(SttBiasing.MAX_STRINGS)
        return BiasingSnapshot(
            biasing = combined,
            screen = screen,
            contacts = contacts,
            apps = apps,
        )
    }

    /** Runs the 600-node screen-label Binder walk and index lookup off Main, coalescing overlapping requests. */
    private fun refreshBiasingAsync() {
        if (!scope.isActive) return
        biasingRefreshPending = true
        if (!biasingRefreshRunning.compareAndSet(false, true)) return
        val launched = runCatching {
            scope.launch(Dispatchers.IO) {
                try {
                    while (isActive && biasingRefreshPending && mode == Mode.COMMAND && !paused) {
                        biasingRefreshPending = false
                        val snapshot = composeBiasingStrings()
                        if (isActive && mode == Mode.COMMAND && !paused) {
                            activeBiasing = snapshot.biasing
                            activeScreenLabels = snapshot.screen
                            activeContactNames = snapshot.contacts
                            activeAppNames = snapshot.apps
                            logSttConfig(snapshot)
                        }
                    }
                } finally {
                    biasingRefreshRunning.set(false)
                    if (isActive && biasingRefreshPending && mode == Mode.COMMAND && !paused) {
                        refreshBiasingAsync()
                    }
                }
            }
        }.isSuccess
        if (!launched) biasingRefreshRunning.set(false)
    }

    internal fun systemCommandIntent(
        usePipe: Boolean = false,
        audioSource: ParcelFileDescriptor? = null,
    ): Intent {
        val locale = effectiveLocale
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE, locale)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, locale)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            .putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 5)
            .putExtra(RecognizerIntent.EXTRA_BIASING_STRINGS, ArrayList(activeBiasing))
            .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 500L)
            .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 500L)
        if (usePipe && audioSource != null) {
            intent.putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, audioSource)
            intent.putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
            intent.putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
            intent.putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, SAMPLE_RATE)
        }
        return intent
    }

    private fun logSttConfig(snapshot: BiasingSnapshot? = null) {
        val biasingSize = snapshot?.biasing?.size ?: activeBiasing.size
        val screenSize = snapshot?.screen?.size ?: activeScreenLabels.size
        val contactSize = snapshot?.contacts?.size ?: activeContactNames.size
        val appSize = snapshot?.apps?.size ?: activeAppNames.size
        Log.i(
            "PixelDriveVoice",
            "System STT config locale=$effectiveLocale maxResults=5 biasing=$biasingSize " +
                "(screen=$screenSize contacts=$contactSize apps=$appSize) " +
                "offline=true endpointMs=500",
        )
    }

    private fun startSystemCommandCapture(generation: Long) {
        if (loopGeneration != generation || mode != Mode.COMMAND || paused) return
        stopSystemRecognizer()
        val token = ++listenerToken
        refreshBiasingAsync()
        val recognizer = try {
            recognizerFactory(context)
        } catch (t: Throwable) {
            Log.w("PixelDriveVoice", "System on-device STT unavailable: ${t.javaClass.simpleName}", t)
            null
        }
        if (recognizer == null) {
            mode = Mode.NONE
            commAudio.release(commandAudioOwner)
            callback.onStatus("On-device speech recognition is unavailable on this phone.")
            return
        }
        systemRecognizer = recognizer
        beginSystemListening(recognizer, generation, token)
    }

    /** Prepares the AEC/NS pipe off the main thread, then starts the recognizer on main. */
    private fun beginSystemListening(recognizer: VoiceRecognizer, generation: Long, token: Long) {
        if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
        val wantPipe = SttAudioSourcePolicy.shouldUsePipe(sdkInt, audioSourceFallbackTried)
        if (!wantPipe) {
            startListening(recognizer, generation, token, usingPipe = false, pipeRead = null)
            return
        }
        val pair = runCatching { pipeFactory?.invoke() ?: createParcelPipe() }.getOrNull()
        if (pair == null) {
            Log.w("PixelDriveVoice", "Command STT audio pipe unavailable; using standard mic input")
            startListening(recognizer, generation, token, usingPipe = false, pipeRead = null)
            return
        }
        val pipe = CommandPipeSession(pair.first, pair.second)
        commandPipe = pipe
        pipe.job = pipeJobFactory?.invoke(pipe, recognizer, generation, token)
            ?: scope.launch(Dispatchers.IO) { runCommandPipe(pipe, recognizer, generation, token) }
    }

    private fun createParcelPipe(): Pair<CommandPipeEnd, CommandPipeEnd>? {
        val pair = ParcelFileDescriptor.createPipe()
        if (pair.size < 2) return null
        return ParcelPipeEnd(pair[0]) to ParcelPipeEnd(pair[1])
    }

    internal fun onCommandPipeReady(
        pipe: CommandPipeSession,
        recognizer: VoiceRecognizer,
        generation: Long,
        token: Long,
    ) {
        val shouldStart = synchronized(pipe) {
            if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) {
                false
            } else if (commandPipe !== pipe || !pipe.active) {
                false
            } else {
                pipe.listeningStarted = true
                true
            }
        }
        if (!shouldStart) return
        startListening(recognizer, generation, token, usingPipe = true, pipeRead = pipe.read.parcelFileDescriptor)
    }

    private fun startListening(
        recognizer: VoiceRecognizer,
        generation: Long,
        token: Long,
        usingPipe: Boolean,
        pipeRead: ParcelFileDescriptor?,
    ) {
        if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
        usingAudioSourcePipe = usingPipe
        resetUtteranceState()
        attachRecognitionListener(recognizer, generation, token, usingPipe)
        callback.onStatus("Listening...")
        val intent = commandIntentFactory?.invoke(usingPipe, pipeRead) ?: systemCommandIntent(usingPipe, pipeRead)
        runCatching { recognizer.startListening(intent) }.onFailure { t ->
            Log.w("PixelDriveVoice", "System STT start failed: ${t.javaClass.simpleName}", t)
            stopCommandPipe()
            if (usingPipe && SttAudioSourcePolicy.shouldFallbackOnError(
                    SpeechRecognizer.ERROR_CLIENT, usingPipe, audioSourceFallbackTried,
                )
            ) {
                audioSourceFallbackTried = true
                Log.w(
                    "PixelDriveVoice",
                    "System STT EXTRA_AUDIO_SOURCE start failed (${t.javaClass.simpleName}); falling back to standard mic input",
                )
                stopSystemRecognizer()
                scheduleSystemRestart(generation, 60L)
            } else {
                stopSystemRecognizer()
                mode = Mode.NONE
                commAudio.release(commandAudioOwner)
                callback.onStatus("On-device speech recognition is unavailable on this phone.")
            }
        }
    }

    private fun attachRecognitionListener(
        recognizer: VoiceRecognizer,
        generation: Long,
        token: Long,
        usingPipe: Boolean,
    ) {
        recognizer.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
                callback.onStatus("Listening...")
            }
            override fun onBeginningOfSpeech() {
                if (token == listenerToken && loopGeneration == generation && mode == Mode.COMMAND && !paused) callback.onSpeechActivity()
            }
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {
                if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
                if (usingPipe && lastPartialText.isNotBlank() && !pipeFinalDelivered) {
                    schedulePartialCommit(generation, token)
                }
            }
            override fun onError(error: Int) {
                if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
                val pipeEnergySeen = commandPipe?.speechEnergySeen == true
                val musicActive = isMusicActive()
                cancelPartialCommit()
                cancelFastPartialCommit()
                if (SttAudioSourcePolicy.isTimeoutError(error) &&
                    SttPartialResultPolicy.shouldCommitOnTimeout(pipeFinalDelivered, lastPartialText)
                ) {
                    val chosen = TranscriptReranker.rerank(listOf(lastPartialText.trim()), activeBiasing)
                    if (chosen.isNotEmpty() && MediaSpeechGuard.isValidUtterance(chosen)) {
                        pipeFinalDelivered = true
                        pipeTimeoutStreak = 0
                        lastPartialText = ""
                        stopCommandPipe()
                        Log.i("PixelDriveVoice", "System STT -> ${chosen.take(120)} (timeout partial commit, error=$error)")
                        muteState.markCommand(chosen)
                        callback.onSpeechActivity()
                        callback.onTranscript(chosen)
                        scheduleSystemRestart(generation, 60L)
                        return
                    }
                }
                if (SttAudioSourcePolicy.shouldFallbackOnError(error, usingPipe, audioSourceFallbackTried)) {
                    audioSourceFallbackTried = true
                    pipeTimeoutStreak = 0
                    Log.w(
                        "PixelDriveVoice",
                        "System STT EXTRA_AUDIO_SOURCE error=$error; falling back to standard mic input",
                    )
                    stopCommandPipe()
                    stopSystemRecognizer()
                    scheduleSystemRestart(generation, 60L)
                    return
                }
                if (SttAudioSourcePolicy.isTimeoutError(error)) {
                    pipeTimeoutStreak = SttAudioSourcePolicy.nextTimeoutStreak(
                        pipeTimeoutStreak, usingPipe, error, pipeEnergySeen, pipeFinalDelivered, musicActive,
                    )
                } else {
                    pipeTimeoutStreak = 0
                }
                if (SttAudioSourcePolicy.shouldFallbackAfterTimeouts(
                        usingPipe, audioSourceFallbackTried, pipeTimeoutStreak, pipeEnergySeen, pipeFinalDelivered,
                        musicActive,
                    )
                ) {
                    audioSourceFallbackTried = true
                    pipeTimeoutStreak = 0
                    Log.w(
                        "PixelDriveVoice",
                        "System STT pipe saw speech energy but no transcript for ${SttAudioSourcePolicy.PIPE_TIMEOUT_FALLBACK_COUNT} timeouts; falling back to standard mic input",
                    )
                    stopCommandPipe()
                    stopSystemRecognizer()
                    scheduleSystemRestart(generation, 60L)
                    return
                }
                stopCommandPipe()
                if (error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
                    stopSystemRecognizer()
                    mode = Mode.NONE
                    commAudio.release(commandAudioOwner)
                    callback.onStatus("Microphone permission is required.")
                    return
                }
                if ((error == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ||
                        error == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE) && !localeFallbackTried) {
                    localeFallbackTried = true
                    val fallback = deviceLocaleTag()
                    if (fallback != effectiveLocale) {
                        Log.w("PixelDriveVoice", "System STT locale=$effectiveLocale unavailable (error=$error); retrying locale=$fallback")
                        effectiveLocale = fallback
                        runCatching { cachedLocaleSaver(fallback) }
                        scheduleSystemRestart(generation, 60L)
                        return
                    }
                }
                Log.w("PixelDriveVoice", "System STT error=$error locale=$effectiveLocale")
                when (error) {
                    SpeechRecognizer.ERROR_SERVER_DISCONNECTED,
                    SpeechRecognizer.ERROR_CLIENT -> {
                        stopSystemRecognizer()
                        scheduleSystemRestart(generation, 250L)
                    }
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> {
                        runCatching { systemRecognizer?.cancel() }
                        scheduleSystemRestart(generation, 300L)
                    }
                    else -> scheduleSystemRestart(generation, 120L)
                }
            }
            override fun onPartialResults(partialResults: Bundle?) {
                if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
                val candidates = partialResults
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    .orEmpty().mapNotNull { it?.trim() }.filter { it.isNotEmpty() }.take(5)
                val text = candidates.firstOrNull().orEmpty()
                val finalPartial = SttPartialResultPolicy.isFinalPartial(
                    usingPipe,
                    partialResults?.getBoolean(SttPartialResultPolicy.FINAL_RESULT_EXTRA, false) == true,
                )
                if (text.isNotEmpty()) {
                    lastPartialText = text
                    callback.onSpeechActivity()
                    if (!finalPartial) callback.onPartialTranscript(text)
                    val changed = fastPartialTracker.onPartial(text, SystemClock.uptimeMillis())
                    turnEndpoint.onSpeechFrame(SystemClock.uptimeMillis())
                    turnEndpoint.onPartial(text, SystemClock.uptimeMillis())
                    if (changed) {
                        cancelFastPartialCommit()
                        if (FastPartialCommitPolicy.isEligible(text)) {
                            scheduleFastPartialCommit(generation, token, text)
                        }
                    }
                }
                if (SttPartialResultPolicy.shouldCommit(
                        usingPipe,
                        partialResults?.getBoolean(SttPartialResultPolicy.FINAL_RESULT_EXTRA, false) == true,
                        pipeFinalDelivered,
                        text,
                    )
                ) {
                    cancelPartialCommit()
                    cancelFastPartialCommit()
                    pipeFinalDelivered = true
                    pipeTimeoutStreak = 0
                    val chosen = TranscriptReranker.rerank(candidates, activeBiasing)
                    stopCommandPipe()
                    Log.i(
                        "PixelDriveVoice",
                        "System STT -> ${chosen.take(120)} (final partial, biasing=${activeBiasing.size})",
                    )
                    if (chosen.isNotEmpty()) {
                        if (MediaSpeechGuard.isValidUtterance(chosen)) callback.onTranscript(chosen)
                        else Log.d("PixelDriveVoice", "Dropped sub-threshold partial fragment '${chosen.take(24)}'")
                    }
                    scheduleSystemRestart(generation, 60L)
                }
            }
            override fun onResults(results: Bundle?) {
                if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return
                cancelPartialCommit()
                if (usingPipe && pipeFinalDelivered) return
                stopCommandPipe()
                val candidates = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    .orEmpty().mapNotNull { it?.trim() }.filter { it.isNotEmpty() }.take(5)
                var text = if (candidates.isNotEmpty()) {
                    TranscriptReranker.rerank(candidates, activeBiasing)
                } else ""
                val usedPartial = SttPartialResultPolicy.shouldUseLastPartialFallback(
                    usingPipe, pipeFinalDelivered, candidates.isEmpty(), lastPartialText,
                )
                if (usedPartial) text = TranscriptReranker.rerank(listOf(lastPartialText.trim()), activeBiasing)
                callback.onSpeechActivity()
                if (text.isNotEmpty()) {
                    pipeTimeoutStreak = 0
                    if (MediaSpeechGuard.isValidUtterance(text)) {
                        val source = if (usedPartial) "partial fallback" else "${candidates.size} results"
                        Log.i(
                            "PixelDriveVoice",
                            "System STT -> ${text.take(120)} ($source, biasing=${activeBiasing.size})",
                        )
                        callback.onTranscript(text)
                    } else {
                        Log.d("PixelDriveVoice", "Dropped sub-threshold transcript '${text.take(24)}'")
                    }
                }
                scheduleSystemRestart(generation, 60L)
            }
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
    }

    /**
     * Android's on-device recognizer can end a piped session with an empty
     * onResults after delivering the utterance as a partial flagged
     * `final_result=true`. Commit that partial if the final result never arrives.
     */
    private fun schedulePartialCommit(generation: Long, token: Long) {
        if (!main.isMainThread()) {
            main.post { schedulePartialCommit(generation, token) }
            return
        }
        cancelPartialCommit()
        val commit = Runnable {
            partialCommit = null
            if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return@Runnable
            if (!SttPartialResultPolicy.shouldUseEndOfSpeechFallback(
                    usingAudioSourcePipe, pipeFinalDelivered, lastPartialText,
                )
            ) return@Runnable
            val chosen = TranscriptReranker.rerank(listOf(lastPartialText.trim()), activeBiasing)
            // onEndOfSpeech has already fired (SpeechRecognizer closed speech); commit immediately
            // without adding a dead 2-second stall.
            pipeFinalDelivered = true
            pipeTimeoutStreak = 0
            stopCommandPipe()
            Log.i(
                "PixelDriveVoice",
                "System STT -> ${chosen.take(120)} (end-of-speech partial, biasing=${activeBiasing.size})",
            )
            callback.onSpeechActivity()
            if (chosen.isNotEmpty()) {
                if (MediaSpeechGuard.isValidUtterance(chosen)) callback.onTranscript(chosen)
                else Log.d("PixelDriveVoice", "Dropped sub-threshold end-of-speech fragment '${chosen.take(24)}'")
            }
            scheduleSystemRestart(generation, 60L)
        }
        partialCommit = commit
        main.postDelayed(commit, SttPartialResultPolicy.END_OF_SPEECH_FALLBACK_MS)
    }

    private fun scheduleFastPartialCommit(generation: Long, token: Long, expectedText: String) {
        val commit = Runnable {
            fastPartialCommit = null
            if (token != listenerToken || loopGeneration != generation || mode != Mode.COMMAND || paused) return@Runnable
            if (pipeFinalDelivered) return@Runnable
            if (!fastPartialTracker.matchesCurrent(expectedText)) return@Runnable
            pipeFinalDelivered = true
            pipeTimeoutStreak = 0
            cancelPartialCommit()
            val chosen = expectedText.trim()
            stopCommandPipe()
            Log.i("PixelDriveVoice", "System STT -> ${chosen.take(60)} (fast partial early commit)")
            callback.onSpeechActivity()
            muteState.markCommand(chosen)
            callback.onTranscript(chosen)
            scheduleSystemRestart(generation, 60L)
        }
        fastPartialCommit = commit
        if (main.isMainThread()) main.postDelayed(commit, FastPartialCommitPolicy.STABLE_MS)
        else main.post { main.postDelayed(commit, FastPartialCommitPolicy.STABLE_MS) }
    }

    private fun cancelFastPartialCommit() {
        val pending = fastPartialCommit ?: return
        fastPartialCommit = null
        if (main.isMainThread()) main.removeCallbacks(pending)
        else main.post { main.removeCallbacks(pending) }
    }

    private fun cancelPartialCommit() {
        val pending = partialCommit ?: return
        partialCommit = null
        if (main.isMainThread()) main.removeCallbacks(pending)
        else main.post { main.removeCallbacks(pending) }
    }

    private fun resetUtteranceState() {
        cancelPartialCommit()
        cancelFastPartialCommit()
        fastPartialTracker.reset()
        turnEndpoint.reset()
        pipeFinalDelivered = false
        lastPartialText = ""
    }

    private fun deviceLocaleTag(): String {
        val locale = Locale.getDefault()
        val language = locale.language.takeIf { it.isNotBlank() && it != "und" } ?: "en"
        return if (locale.country.isNotBlank()) "$language-${locale.country}" else language
    }

    /** Pauses microphone capture while an action executes; keeps the command session and recognizer alive. */
    fun pauseCommandCapture() {
        if (mode != Mode.COMMAND) return
        val wasPaused = paused
        paused = true
        biasingRefreshPending = false
        cancelPartialCommit()
        cancelFastPartialCommit()
        stopCommandPipe()
        abandonCommandAudioFocus()
        commAudio.release(commandAudioOwner)
        val pauseToken = ++listenerToken
        val pendingRestart = systemRestart
        systemRestart = null
        val rec = systemRecognizer
        if (main.isMainThread()) {
            pendingRestart?.let { main.removeCallbacks(it) }
            if (rec != null && !wasPaused) {
                cancelOrDestroyRecognizer(rec)
            }
        } else {
            main.post {
                pendingRestart?.let { main.removeCallbacks(it) }
                if (rec != null && !wasPaused && systemRecognizer === rec && listenerToken == pauseToken) {
                    cancelOrDestroyRecognizer(rec)
                }
            }
        }
    }

    private fun cancelOrDestroyRecognizer(rec: VoiceRecognizer) {
        runCatching { rec.cancel() }.onFailure {
            Log.w("PixelDriveVoice", "System STT cancel failed; dropping recognizer: ${it.javaClass.simpleName}")
            if (systemRecognizer === rec) systemRecognizer = null
            runCatching { rec.destroy() }
        }
    }

    /** Immediately resumes listening after a paused action, reusing the bound recognizer when available. */
    fun resumeCommandCapture(): Boolean {
        if (mode != Mode.COMMAND) return false
        val wasPaused = paused
        paused = false
        commAudio.acquire(commandAudioOwner)
        val generation = loopGeneration
        refreshBiasingAsync()
        main.post {
            if (loopGeneration != generation || mode != Mode.COMMAND || paused) return@post
            callback.onStatus("Listening...")
            val existing = systemRecognizer
            if (existing != null) {
                if (!wasPaused) cancelOrDestroyRecognizer(existing)
                val reusable = systemRecognizer
                if (reusable != null) {
                    stopCommandPipe()
                    val nextToken = ++listenerToken
                    beginSystemListening(reusable, generation, nextToken)
                    return@post
                }
            }
            startSystemCommandCapture(generation)
        }
        return true
    }

    private fun scheduleSystemRestart(generation: Long, delayMs: Long) {
        if (loopGeneration != generation || mode != Mode.COMMAND || paused) return
        if (MediaSpeechGuard.shouldUseWakeOnly(isSpeakerMediaActive(), isHeadsetConnected(), explicitVoiceSession)) {
            Log.i("PixelDriveVoice", "Skipping STT restart while speaker media is active (wake-word-only mode)")
            return
        }
        scheduleSystemRestartMain(generation, delayMs)
    }

    private fun scheduleSystemRestartMain(generation: Long, delayMs: Long) {
        if (!main.isMainThread()) {
            main.post { scheduleSystemRestartMain(generation, delayMs) }
            return
        }
        if (loopGeneration != generation || mode != Mode.COMMAND || paused) return
        systemRestart?.let { main.removeCallbacks(it) }
        val restart = Runnable {
            systemRestart = null
            if (loopGeneration != generation || mode != Mode.COMMAND || paused) return@Runnable
            val recognizer = systemRecognizer
            if (recognizer == null) {
                startSystemCommandCapture(generation)
                return@Runnable
            }
            refreshBiasingAsync()
            // Reuse the bound recognizer: destroying and recreating it on every
            // restart can make the recognition service report ERROR_SERVER_DISCONNECTED.
            stopCommandPipe()
            val nextToken = ++listenerToken
            beginSystemListening(recognizer, generation, nextToken)
        }
        systemRestart = restart
        main.postDelayed(restart, delayMs)
    }

    private fun stopSystemRecognizer() {
        cancelPartialCommit()
        pipeFinalDelivered = false
        lastPartialText = ""
        stopCommandPipe()
        listenerToken++
        systemRestart?.let { main.removeCallbacks(it) }
        systemRestart = null
        val recognizer = systemRecognizer
        systemRecognizer = null
        if (recognizer != null) {
            runCatching { recognizer.cancel() }
            runCatching { recognizer.destroy() }
        }
    }

    private fun stopSystemStt() {
        if (main.isMainThread()) stopSystemRecognizer()
        else main.post { stopSystemRecognizer() }
    }

    fun startBlindKws(): Boolean = startKwsMode(Mode.BLIND_KWS, wakeOnly = false, "Hands-free keywords ready")

    /**
     * Wake-word-only listening while speaker media is active (strictly "hey pixel" / "pixel").
     * Never keeps continuous SpeechRecognizer STT hot over video dialogue.
     */
    fun startWakeKws(): Boolean = startKwsMode(Mode.WAKE_KWS, wakeOnly = true, "Say \"Hey Pixel\" or tap")

    private fun startKwsMode(targetMode: Mode, wakeOnly: Boolean, readyStatus: String): Boolean {
        if (!hasMicPermission()) {
            callback.onStatus("Microphone permission is required.")
            return false
        }
        stopLoop()
        val generation = ++loopGeneration
        paused = false
        mode = targetMode
        val owner = Any()
        job = scope.launch {
            val acquired = runCatching { AgentModels.residency.acquire(ModelSlot.KWS) != null }.getOrDefault(false)
            if (!acquired) {
                callback.onStatus("Keyword spotter unavailable.")
                if (loopGeneration == generation && mode == targetMode) mode = Mode.NONE
                return@launch
            }
            var recorder: AudioRecord? = null
            try {
                val kwsEngine = ensureSpotter(wakeOnly = wakeOnly)
                // Passive WAKE_KWS avoids MODE_IN_COMMUNICATION so Spatial Audio does not glitch.
                recorder = newRecorder(owner, useCommAudio = !wakeOnly)
                commandAudio = recorder
                runKwsLoop(kwsEngine, recorder, targetMode, wakeOnly, readyStatus)
            } catch (_: Throwable) {
                callback.onStatus("Keyword spotter unavailable.")
            } finally {
                if (recorder != null) {
                    if (commandAudio === recorder) commandAudio = null
                    runCatching { recorder.stop() }
                    runCatching { recorder.release() }
                    if (commandAudio == null) releaseAudioEffects()
                }
                if (!wakeOnly) commAudio.release(owner)
                runCatching { AgentModels.residency.release(ModelSlot.KWS) }
                if (loopGeneration == generation && mode == targetMode) mode = Mode.NONE
            }
        }
        return true
    }

    fun stop() {
        stopLoop()
        abandonCommandAudioFocus()
        runCatching { sileroVad?.close() }
        paused = false
        mode = Mode.NONE
    }

    private fun stopLoop() {
        ++loopGeneration
        biasingRefreshPending = false
        cancelFastPartialCommit()
        cancelSpeakerBleedMuteCheck()
        restoreMusicAndMediaAfterCommand()
        job?.cancel()
        job = null
        stopCommandPipe()
        val old = commandAudio
        commandAudio = null
        if (old != null) {
            runCatching { old.stop() }
            runCatching { old.release() }
        }
        releaseAudioEffects()
        commAudio.release()
        stopSystemStt()
    }

    @SuppressLint("MissingPermission")
    private fun buildRecorder(useVoiceCommunication: Boolean = true): AudioRecord {
        if (!hasMicPermission()) throw SecurityException("RECORD_AUDIO permission is required")
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(3200)
        val fmt = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(SAMPLE_RATE)
            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
            .build()
        return AudioRecord.Builder()
            // VOICE_COMMUNICATION enables platform AEC for command/blind modes; VOICE_RECOGNITION tunes far-field speech without MODE_IN_COMMUNICATION or Spatial Audio glitches.
            .setAudioSource(
                if (useVoiceCommunication) MediaRecorder.AudioSource.VOICE_COMMUNICATION
                else MediaRecorder.AudioSource.VOICE_RECOGNITION
            )
            .setAudioFormat(fmt)
            .setBufferSizeInBytes(minBuf * 2)
            .build()
    }

    /** Creates, attaches AEC/NS and starts a recorder for keyword spotting. */
    private fun newRecorder(owner: Any, useCommAudio: Boolean = true): AudioRecord {
        if (useCommAudio) commAudio.acquire(owner)
        val recorder = try {
            buildRecorder(useVoiceCommunication = useCommAudio)
        } catch (t: Throwable) {
            if (useCommAudio) commAudio.release(owner)
            throw t
        }
        try {
            releaseAudioEffects()
            if (useCommAudio) {
                val session = attachAudioEffects(recorder)
                audioEffects = session
            }
            recorder.startRecording()
        } catch (t: Throwable) {
            releaseAudioEffects()
            runCatching { recorder.release() }
            if (useCommAudio) commAudio.release(owner)
            throw t
        }
        return recorder
    }

    private fun attachAudioEffects(recorder: AudioRecord): AudioEffectSession {
        val session = createAndroidAudioEffectSession(recorder.audioSessionId)
        session.attachAndEnable()
        return session
    }

    private fun releaseAudioEffects() {
        releaseAudioEffects(audioEffects)
    }

    private fun releaseAudioEffects(session: AudioEffectSession?) {
        if (session == null) return
        if (session === audioEffects) audioEffects = null
        runCatching { session.release() }
    }

    /**
     * Owns the pipe writer on Dispatchers.IO. AudioRecord creation and AEC/NS
     * attachment stay off the main thread; cleanup owns release/close in finally
     * after read() returns.
     */
    private suspend fun runCommandPipe(
        pipe: CommandPipeSession,
        recognizer: VoiceRecognizer,
        generation: Long,
        token: Long,
    ) {
        var recorder: AudioRecord? = null
        var effects: AudioEffectSession? = null
        var ready = false
        var owned = false
        try {
            if (!pipe.active) return
            val rec = buildRecorder()
            recorder = rec
            if (!pipe.active) return
            val session = attachAudioEffects(rec)
            effects = session
            if (!pipe.active) return
            rec.startRecording()
            if (!pipe.active) return
            pipe.recorder = rec
            ready = true
            main.post { onCommandPipeReady(pipe, recognizer, generation, token) }
            val fd = pipe.write.fileDescriptor
            runCatching {
                val flags = Os.fcntlInt(fd, OsConstants.F_GETFL, 0)
                Os.fcntlInt(fd, OsConstants.F_SETFL, flags or OsConstants.O_NONBLOCK)
            }.onFailure {
                Log.w("PixelDriveVoice", "Command STT pipe non-blocking mode failed: ${it.javaClass.simpleName}")
            }
            val buffer = ByteArray(PIPE_READ_CHUNK_BYTES)
            while (kotlinx.coroutines.currentCoroutineContext().isActive && pipe.active) {
                val n = rec.read(buffer, 0, buffer.size)
                if (n <= 0) break
                if (pcm16Rms(buffer, n) > SttAudioSourcePolicy.SPEECH_ENERGY_THRESHOLD) {
                    pipe.speechEnergySeen = true
                }
                var offset = 0
                while (offset < n && kotlinx.coroutines.currentCoroutineContext().isActive && pipe.active) {
                    try {
                        val written = Os.write(fd, buffer, offset, n - offset)
                        if (written <= 0) break
                        offset += written
                    } catch (e: ErrnoException) {
                        if (e.errno == OsConstants.EINTR) continue
                        if (e.errno == OsConstants.EAGAIN) {
                            delay(PIPE_WRITE_RETRY_MS)
                            continue
                        }
                        throw e
                    }
                }
            }
        } catch (t: Throwable) {
            if (pipe.active) {
                Log.w("PixelDriveVoice", "Command STT audio pipe writer stopped: ${t.javaClass.simpleName}")
            }
        } finally {
            val recovery = synchronized(pipe) {
                pipe.active = false
                owned = commandPipe === pipe
                if (owned) {
                    commandPipe = null
                    usingAudioSourcePipe = false
                }
                CommandPipeExitPolicy.onWriterExit(
                    stopRequested = pipe.stopRequested,
                    listeningStarted = pipe.listeningStarted,
                )
            }
            val rec = recorder
            if (rec != null) {
                synchronized(pipe.recorderLock) {
                    pipe.recorderReleased = true
                    if (!pipe.recorderStopped) {
                        pipe.recorderStopped = true
                        runCatching { rec.stop() }
                    }
                    runCatching { rec.release() }
                }
            }
            releaseAudioEffects(effects)
            runCatching { pipe.write.close() }
            runCatching { pipe.read.close() }
            when (recovery) {
                CommandPipeExitPolicy.Recovery.START_STANDARD_MIC -> main.post {
                    if (CommandPipeExitPolicy.shouldStartStandardMicFallback(
                            generationMatches = loopGeneration == generation,
                            tokenMatches = token == listenerToken,
                            commandMode = mode == Mode.COMMAND,
                            paused = paused,
                            commandPipeCleared = commandPipe == null,
                            listeningStarted = pipe.listeningStarted,
                        )
                    ) {
                        Log.w("PixelDriveVoice", "Command STT audio pipe ended before listening started; using standard mic input")
                        startListening(recognizer, generation, token, usingPipe = false, pipeRead = null)
                    }
                }
                CommandPipeExitPolicy.Recovery.NONE -> Unit
            }
        }
    }

    private fun stopPipeRecorder(pipe: CommandPipeSession, rec: AudioRecord) {
        synchronized(pipe.recorderLock) {
            if (pipe.recorderReleased || pipe.recorderStopped) return
            pipe.recorderStopped = true
            runCatching { rec.stop() }
        }
    }

    /** Stops capture and signals shutdown off Main; the IO writer's finally owns release/close. */
    internal fun stopCommandPipe() {
        val pipe = commandPipe
        if (pipe != null) {
            val rec: AudioRecord? = synchronized(pipe) {
                if (commandPipe === pipe) {
                    commandPipe = null
                    usingAudioSourcePipe = false
                }
                val shouldStop = pipe.active
                pipe.stopRequested = true
                pipe.active = false
                if (shouldStop) pipe.recorder else null
            }
            pipe.job?.cancel()
            if (rec != null) {
                if (main.isMainThread()) {
                    scope.launch(Dispatchers.IO) { stopPipeRecorder(pipe, rec) }
                } else {
                    stopPipeRecorder(pipe, rec)
                }
            }
        } else {
            usingAudioSourcePipe = false
            commandPipe = null
        }
    }

    private fun pcm16Rms(buffer: ByteArray, length: Int): Double {
        var sum = 0.0
        var samples = 0
        var i = 0
        while (i + 1 < length) {
            val sample = ((buffer[i].toInt() and 0xFF) or (buffer[i + 1].toInt() shl 8)).toShort()
            val v = sample / 32768f
            sum += v * v
            samples++
            i += 2
        }
        return if (samples == 0) 0.0 else sqrt(sum / samples)
    }

    private fun ensureSpotter(wakeOnly: Boolean): KeywordSpotter {
        if (wakeOnly) wakeSpotter?.let { return it } else blindSpotter?.let { return it }
        val file = if (wakeOnly) KWS_WAKE_KEYWORDS else KWS_KEYWORDS
        val score = if (wakeOnly) KwsLoopPolicy.WAKE_SCORE else KwsLoopPolicy.BLIND_SCORE
        val threshold = if (wakeOnly) KwsLoopPolicy.WAKE_THRESHOLD else KwsLoopPolicy.BLIND_THRESHOLD
        val config = KeywordSpotterConfig(
            featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
            modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = KWS_ENCODER,
                    decoder = KWS_DECODER,
                    joiner = KWS_JOINER,
                ),
                tokens = KWS_TOKENS,
                numThreads = 1,
                provider = "cpu",
                debug = false,
            ),
            maxActivePaths = if (wakeOnly) KwsLoopPolicy.WAKE_MAX_ACTIVE_PATHS else 4,
            keywordsFile = file,
            keywordsScore = score,
            keywordsThreshold = threshold,
            numTrailingBlanks = 1,
        )
        val ctx = context ?: error("Context required for keyword spotter")
        val created = KeywordSpotter(assetManager = ctx.assets, config = config)
        if (wakeOnly) wakeSpotter = created else blindSpotter = created
        Log.i(
            "PixelDriveVoice",
            "KWS loaded mode=${if (wakeOnly) "WAKE_KWS" else "BLIND_KWS"} file=$file score=$score threshold=$threshold",
        )
        return created
    }

    /** Runs in BLIND_KWS or WAKE_KWS mode: continuous keyword spotting with zero screenshots. */
    private suspend fun runKwsLoop(
        engine: KeywordSpotter,
        recorder: AudioRecord,
        targetMode: Mode,
        wakeOnly: Boolean,
        readyStatus: String,
    ) {
        val stream = engine.createStream()
        val chunk = ShortArray(1600)
        val samples = FloatArray(chunk.size)
        val chunkMs = (chunk.size * 1000L) / SAMPLE_RATE
        var hadNonSilent = false
        var silentMs = 0L
        var idleResetDone = false
        var burstPeakRms = 0.0
        var burstMissLogged = false
        var lastMissLogMs = 0L
        var lastTokens = emptyList<String>()
        callback.onStatus(readyStatus)
        try {
            while (mode == targetMode && currentCoroutineContextActive()) {
                val n = recorder.read(chunk, 0, chunk.size)
                if (n <= 0) continue
                var energy = 0.0
                for (i in 0 until n) {
                    val v = chunk[i] / 32768f
                    samples[i] = v
                    energy += (v * v).toDouble()
                }
                val rms = sqrt(energy / n)
                val stepMs = if (n == chunk.size) chunkMs else (n * 1000L) / SAMPLE_RATE
                if (!wakeOnly && rms > 0.02) callback.onSpeechActivity()
                if (wakeOnly) {
                    if (rms >= KwsLoopPolicy.IDLE_SILENCE_RMS) {
                        hadNonSilent = true
                        silentMs = 0L
                        idleResetDone = false
                        if (rms > burstPeakRms) {
                            burstPeakRms = rms
                            burstMissLogged = false
                        }
                    } else {
                        silentMs += stepMs
                        val nowMs = SystemClock.elapsedRealtime()
                        if (!burstMissLogged && KwsLoopPolicy.shouldLogMiss(burstPeakRms, silentMs, nowMs - lastMissLogMs)) {
                            burstMissLogged = true
                            lastMissLogMs = nowMs
                            val tokStr = lastTokens.takeLast(12).joinToString(" ")
                            Log.d(
                                "PixelDriveVoice",
                                "WAKE_KWS miss peakRms=${String.format(java.util.Locale.ROOT, "%.4f", burstPeakRms)} tokens=[$tokStr]",
                            )
                            DebugTraceRecorder.wakeMiss(
                                peakRms = burstPeakRms,
                                tokens = lastTokens.takeLast(12),
                                mode = targetMode.name,
                                threshold = KwsLoopPolicy.WAKE_THRESHOLD,
                                score = KwsLoopPolicy.WAKE_SCORE,
                            )
                            burstPeakRms = 0.0
                            lastTokens = emptyList()
                        }
                        if (KwsLoopPolicy.shouldResetForIdleSilence(hadNonSilent, silentMs, idleResetDone)) {
                            engine.reset(stream)
                            idleResetDone = true
                            hadNonSilent = false
                            burstPeakRms = 0.0
                            lastTokens = emptyList()
                        }
                    }
                }
                stream.acceptWaveform(if (n == samples.size) samples else samples.copyOf(n), SAMPLE_RATE)
                while (engine.isReady(stream)) {
                    engine.decode(stream)
                    val result = engine.getResult(stream)
                    if (wakeOnly && result.tokens.isNotEmpty()) {
                        lastTokens = result.tokens.toList()
                    }
                    // Keep transducer state intact across chunks; reset and break ONLY on a hit.
                    if (KwsLoopPolicy.shouldResetAndBreak(result.keyword)) {
                        engine.reset(stream)
                        hadNonSilent = false
                        silentMs = 0L
                        idleResetDone = true
                        burstPeakRms = 0.0
                        burstMissLogged = false
                        lastTokens = emptyList()
                        if (wakeOnly) {
                            val wake = BlindAppPolicy.parseWakeWord(result.keyword)
                            if (wake != null) {
                                Log.i("PixelDriveVoice", "Wake word detected: $wake")
                                DebugTraceRecorder.wakeHit(
                                    mode = targetMode.name,
                                    threshold = KwsLoopPolicy.WAKE_THRESHOLD,
                                    score = KwsLoopPolicy.WAKE_SCORE,
                                    wakeWord = wake.name,
                                )
                                callback.onSpeechActivity()
                                callback.onWakeWord(wake)
                            }
                        } else {
                            val matched = BlindAppPolicy.parseKwsOutput(result.keyword)
                            if (matched != null) {
                                callback.onSpeechActivity()
                                callback.onKeyword(matched.name.lowercase())
                            }
                        }
                        break
                    }
                }
            }
        } finally {
            runCatching { stream.release() }
        }
    }

    private suspend fun currentCoroutineContextActive(): Boolean =
        kotlinx.coroutines.currentCoroutineContext().isActive

    private fun releaseAudio() {
        stopCommandPipe()
        val old = commandAudio
        commandAudio = null
        runCatching { old?.stop() }
        runCatching { old?.release() }
        releaseAudioEffects()
    }

    override fun close() {
        val cb = playbackCallback
        val am = audioManager
        if (cb != null && am != null && sdkInt >= Build.VERSION_CODES.O) {
            runCatching { am.unregisterAudioPlaybackCallback(cb) }
        }
        stopLoop()
        stopSystemStt()
        abandonCommandAudioFocus()
        paused = false
        mode = Mode.NONE
        releaseAudio()
        commAudio.release()
        releaseKwsNative()
        AgentModels.nativeHooks.unbind(ModelSlot.KWS, this)
        scope.cancel()
    }

    private fun releaseKwsNative() {
        runCatching { wakeSpotter?.release() }
        runCatching { blindSpotter?.release() }
        wakeSpotter = null
        blindSpotter = null
    }

    companion object {
        const val SAMPLE_RATE = 16000
        private const val PIPE_READ_CHUNK_BYTES = SAMPLE_RATE * 2 / 50 // 640 B = 20 ms at 16 kHz PCM16 mono
        private const val PIPE_WRITE_RETRY_MS = 5L
        private const val KWS_DIR = "models/kws/"
        private const val KWS_ENCODER = KWS_DIR + "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        private const val KWS_DECODER = KWS_DIR + "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        private const val KWS_JOINER = KWS_DIR + "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        private const val KWS_TOKENS = KWS_DIR + "tokens.txt"
        const val KWS_KEYWORDS = KWS_DIR + "keywords.txt"
        const val KWS_WAKE_KEYWORDS = KWS_DIR + "wake_keywords.txt"
    }
}

/**
 * Pure policy for finalizing utterances from the API 33+ audio-source pipe.
 * The platform recognizer delivers the finalized utterance as a partial flagged
 * `final_result=true`, then may end the session with an empty onResults.
 */
object SttPartialResultPolicy {
    const val FINAL_RESULT_EXTRA = "final_result"
    const val END_OF_SPEECH_FALLBACK_MS = 300L

    fun isFinalPartial(usingPipe: Boolean, finalFlag: Boolean): Boolean = usingPipe && finalFlag

    fun shouldCommit(
        usingPipe: Boolean,
        finalFlag: Boolean,
        alreadyDelivered: Boolean,
        text: String,
    ): Boolean = usingPipe && finalFlag && !alreadyDelivered && text.isNotBlank()

    fun shouldUseLastPartialFallback(
        usingPipe: Boolean,
        alreadyDelivered: Boolean,
        candidatesEmpty: Boolean,
        lastPartial: String,
    ): Boolean = usingPipe && !alreadyDelivered && candidatesEmpty && lastPartial.isNotBlank()

    fun shouldUseEndOfSpeechFallback(
        usingPipe: Boolean,
        alreadyDelivered: Boolean,
        lastPartial: String,
    ): Boolean = usingPipe && !alreadyDelivered && lastPartial.isNotBlank()

    /** Never drop a valid partial transcript when SpeechRecognizer times out after a pause. */
    fun shouldCommitOnTimeout(
        alreadyDelivered: Boolean,
        lastPartial: String,
    ): Boolean = !alreadyDelivered && lastPartial.isNotBlank()
}

/** Pure policy for the API 33+ EXTRA_AUDIO_SOURCE pipe and its one-time fallback. */
internal object CommandPipeExitPolicy {
    enum class Recovery { NONE, START_STANDARD_MIC }

    fun onWriterExit(stopRequested: Boolean, listeningStarted: Boolean): Recovery =
        if (!stopRequested && !listeningStarted) Recovery.START_STANDARD_MIC else Recovery.NONE

    fun shouldStartStandardMicFallback(
        generationMatches: Boolean,
        tokenMatches: Boolean,
        commandMode: Boolean,
        paused: Boolean,
        commandPipeCleared: Boolean,
        listeningStarted: Boolean,
    ): Boolean = generationMatches && tokenMatches && commandMode && !paused && commandPipeCleared &&
        !listeningStarted
}

object SttAudioSourcePolicy {
    const val SPEECH_ENERGY_THRESHOLD = 0.02
    const val PIPE_TIMEOUT_FALLBACK_COUNT = 2

    fun shouldUsePipe(sdkInt: Int, fallbackTried: Boolean): Boolean = sdkInt >= 33 && !fallbackTried

    fun shouldFallbackOnError(error: Int, usingPipe: Boolean, fallbackTried: Boolean): Boolean {
        if (!usingPipe || fallbackTried) return false
        // Normal silence/no-match outcomes must keep the AEC/NS pipe active.
        // Only errors that indicate the audio source itself was rejected fall back once.
        return error == SpeechRecognizer.ERROR_AUDIO ||
            error == SpeechRecognizer.ERROR_CLIENT ||
            error == SpeechRecognizer.ERROR_SERVER ||
            error == SpeechRecognizer.ERROR_SERVER_DISCONNECTED
    }

    fun isTimeoutError(error: Int): Boolean =
        error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT

    fun nextTimeoutStreak(
        current: Int,
        usingPipe: Boolean,
        error: Int,
        speechEnergySeen: Boolean,
        transcriptDelivered: Boolean,
        musicActive: Boolean = false,
    ): Int {
        if (!usingPipe || !isTimeoutError(error) || musicActive) return 0
        if (transcriptDelivered || !speechEnergySeen) return 0
        return current + 1
    }

    fun shouldFallbackAfterTimeouts(
        usingPipe: Boolean,
        fallbackTried: Boolean,
        timeoutStreak: Int,
        speechEnergySeen: Boolean,
        transcriptDelivered: Boolean,
        musicActive: Boolean = false,
    ): Boolean = usingPipe && !fallbackTried && !musicActive && !transcriptDelivered && speechEnergySeen &&
        timeoutStreak >= PIPE_TIMEOUT_FALLBACK_COUNT
}

/**
 * Sticky media-playback tracker backed by AudioPlaybackCallback (USAGE_MEDIA,
 * USAGE_GAME, USAGE_UNKNOWN) plus isMusicActive fallback. Holds true for
 * [cooldownMs] after playback stops so brief silent cuts, pauses, or Reel/Short
 * transitions never open a false-trigger gap.
 */
class MediaPlaybackTracker(
    val cooldownMs: Long = POST_MEDIA_COOLDOWN_MS,
    private val clock: () -> Long = { SystemClock.uptimeMillis() },
) {
    @Volatile private var callbackActive = false
    @Volatile private var lastActiveAtMs = Long.MIN_VALUE

    fun onCallbackState(active: Boolean, nowMs: Long = clock()) {
        callbackActive = active
        if (active) lastActiveAtMs = nowMs
    }

    fun isPlayingNow(fallbackActive: Boolean = false): Boolean = callbackActive || fallbackActive

    fun isEffectivelyActive(fallbackActive: Boolean = false, nowMs: Long = clock()): Boolean {
        if (callbackActive || fallbackActive) {
            lastActiveAtMs = nowMs
            return true
        }
        if (lastActiveAtMs == Long.MIN_VALUE) return false
        val elapsed = nowMs - lastActiveAtMs
        return elapsed in 0 until cooldownMs
    }

    fun reset() {
        callbackActive = false
        lastActiveAtMs = Long.MIN_VALUE
    }

    companion object {
        const val POST_MEDIA_COOLDOWN_MS = 2_800L

        fun isMediaUsage(usage: Int): Boolean =
            usage == AudioAttributes.USAGE_MEDIA ||
                usage == AudioAttributes.USAGE_GAME ||
                usage == AudioAttributes.USAGE_UNKNOWN
    }
}

/**
 * Pure speaker-bleed policy for voice transcripts while media plays on the phone
 * speaker. Un-prefixed speech is dropped unless it is an explicit confirmation
 * reply (with a pending gate) or an explicit stop/close assistant command.
 */
object MediaSpeechGuard {
    private val wakePrefix = Regex(
        """^(?:hey\s+pixel|okay\s+pixel|ok\s+pixel|pixel)\b[\s,:\-]*(.*)$""",
        RegexOption.IGNORE_CASE,
    )
    private val nonAlnumSpaceRegex = Regex("[^a-z0-9\\s]")
    private val whitespaceRegex = Regex("\\s+")
    private val fillerFragments = setOf("uh", "um", "umm", "er", "ah", "hmm", "hm", "oh", "eh", "mm")
    private val pendingReplies = setOf("yes", "no", "cancel", "stop")
    private val explicitClose = setOf("stop assistant", "close assistant")

    fun shouldFilter(isMusicActive: Boolean, headsetConnected: Boolean): Boolean =
        isMusicActive && !headsetConnected

    /** Stop continuous SpeechRecognizer STT during speaker media playback. */
    @Suppress("UNUSED_PARAMETER")
    fun shouldKeepSessionAlive(isMusicActive: Boolean): Boolean = false

    /** Switch to wake-word-only listening when speaker media is active without explicit invocation. */
    fun shouldUseWakeOnly(
        speakerMediaActive: Boolean,
        headsetConnected: Boolean,
        explicitlyInvoked: Boolean = false,
    ): Boolean = speakerMediaActive && !headsetConnected && !explicitlyInvoked

    /** Rejects empty, punctuation-only, or 0-word ambient noise fragments before routing. */
    fun isValidUtterance(raw: String): Boolean {
        val cleaned = raw.lowercase(Locale.ROOT).replace(nonAlnumSpaceRegex, " ")
            .replace(whitespaceRegex, " ").trim()
        if (cleaned.isEmpty()) return false
        val words = cleaned.split(' ').filter { it.isNotEmpty() }
        if (words.isEmpty()) return false
        if (words.size == 1) {
            val w = words[0]
            if (w in fillerFragments) return false
            if (w.length < 2 && w.none { it.isDigit() }) return false
        }
        return true
    }

    /** True when a live partial transcript may be shown on the overlay. */
    fun shouldShowPartial(
        raw: String,
        isMusicActive: Boolean,
        headsetConnected: Boolean,
        pendingConfirmation: Boolean = false,
    ): Boolean {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return false
        if (!shouldFilter(isMusicActive, headsetConnected)) return true
        if (pendingConfirmation) return true
        return wakePrefix.matchEntire(trimmed) != null
    }

    /** Returns the command to execute, or null when speaker media narration must be dropped. */
    fun filter(
        raw: String,
        isMusicActive: Boolean,
        headsetConnected: Boolean,
        pendingConfirmation: Boolean = false,
    ): String? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null
        if (!shouldFilter(isMusicActive, headsetConnected)) return trimmed
        val normalized = CommandParser.normalize(trimmed)
        if (pendingConfirmation && normalized in pendingReplies) return trimmed
        if (normalized in explicitClose) return trimmed
        val wake = wakePrefix.matchEntire(trimmed)
        if (wake != null) {
            val rest = wake.groupValues[1].trim().trimStart(',', ':', '-', ' ').trim()
            return rest.takeIf { it.any(Char::isLetterOrDigit) }
        }
        return null
    }
}

/** Pure biasing composition: screen labels first, then contacts, then installed apps. */
object SttBiasing {
    const val MAX_STRINGS = 150
    private val whitespaceRegex = Regex("\\s+")

    internal fun clean(labels: List<String>, limit: Int): List<String> = labels
        .mapNotNull { raw ->
            raw.replace(whitespaceRegex, " ").trim().take(48).takeIf { it.isNotEmpty() }
        }
        .distinctBy { it.lowercase(Locale.ROOT) }
        .take(limit)

    fun compose(
        screenLabels: List<String>,
        contactNames: List<String>,
        appLabels: List<String>,
    ): List<String> {
        val screen = clean(screenLabels, 40)
        val contacts = clean(contactNames, 60)
        val apps = clean(appLabels, 80)
        return (screen + contacts + apps)
            .distinctBy { it.lowercase(Locale.ROOT) }
            .take(MAX_STRINGS)
    }
}

/**
 * Reranks n-best SpeechRecognizer hypotheses against visible screen labels,
 * contacts and installed app names so accent variants pick the expected command words.
 */
object TranscriptReranker {
    private val combiningMarksRegex = Regex("\\p{Mn}+")
    private val nonAlnumRegex = Regex("[^a-z0-9]+")

    private fun normalize(text: String): String =
        Normalizer.normalize(text.lowercase(Locale.ROOT), Normalizer.Form.NFD)
            .replace(combiningMarksRegex, "")
            .replace(nonAlnumRegex, " ")
            .trim()

    fun rerank(candidates: List<String>, biasing: List<String>): String {
        val cleaned = candidates.mapNotNull { it.trim().takeIf { t -> t.isNotEmpty() } }
        if (cleaned.isEmpty()) return ""
        if (cleaned.size == 1) return cleaned[0]
        val biases = biasing.map { normalize(it) }.filter { it.isNotEmpty() }.distinct()
        val scored = cleaned.mapIndexed { index, candidate ->
            val norm = normalize(candidate)
            val tokens = norm.split(' ').filter { it.isNotEmpty() }.toSet()
            var score = 0.05 * (cleaned.size - index) / cleaned.size
            for (bias in biases) {
                val biasTokens = bias.split(' ').filter { it.isNotEmpty() }
                if (biasTokens.isEmpty()) continue
                if (norm == bias) {
                    score += 3.0
                } else if (norm.isNotEmpty() && bias.length >= 4 && (norm.contains(bias) || bias.contains(norm))) {
                    score += 2.0
                } else {
                    val hits = biasTokens.count { it in tokens }
                    if (hits > 0) score += 1.5 * hits / biasTokens.size
                }
            }
            candidate to score
        }
        return scored.sortedWith(compareByDescending<Pair<String, Double>> { it.second }.thenBy { cleaned.indexOf(it.first) }).first().first
    }
}

/** Pure policy for sherpa-onnx KWS stream resets and passive idle stay-alive. */
object KwsLoopPolicy {
    const val WAKE_SCORE = 2.6f
    const val WAKE_THRESHOLD = 0.10f
    const val WAKE_MAX_ACTIVE_PATHS = 8
    const val BLIND_SCORE = 1.5f
    const val BLIND_THRESHOLD = 0.25f
    const val IDLE_SILENCE_RMS = 0.008
    const val IDLE_RESET_MS = 2_000L
    const val MISS_MIN_PEAK_RMS = 0.015
    const val MISS_SILENCE_MS = 500L
    const val MISS_LOG_INTERVAL_MS = 1_500L

    /** Only reset and break out of the transducer decode loop on an actual keyword hit. */
    fun shouldResetAndBreak(keyword: String): Boolean = keyword.isNotBlank()

    /** Resets the transducer beam once when returning to idle silence after speech/noise. */
    fun shouldResetForIdleSilence(hadNonSilent: Boolean, silentMs: Long, alreadyReset: Boolean): Boolean =
        hadNonSilent && !alreadyReset && silentMs >= IDLE_RESET_MS

    /** Rate-limited miss diagnostic after a speech burst finishes without a wake hit. */
    fun shouldLogMiss(peakRms: Double, silentMs: Long, elapsedSinceLastLogMs: Long): Boolean =
        peakRms >= MISS_MIN_PEAK_RMS && silentMs >= MISS_SILENCE_MS && elapsedSinceLastLogMs >= MISS_LOG_INTERVAL_MS

    /** Keeps passive wake-word listening alive past 12 s quiet timeout unless quick-tap auto-dismiss is set. */
    fun shouldKeepIdleWakeAlive(isWakeKws: Boolean, autoDismissOnSilence: Boolean): Boolean =
        isWakeKws && !autoDismissOnSilence
}

/** Idle voice-mode policy: WAKE_KWS by default unless user enabled open-mic or is in an active follow-up window. */
object WakeWordIdlePolicy {
    const val FOLLOW_UP_WINDOW_MS = 7_000L

    fun shouldUseWakeOnly(
        openMicDefault: Boolean,
        speakerMediaActive: Boolean,
        headsetConnected: Boolean,
        explicitlyInvoked: Boolean,
        followUpActive: Boolean,
    ): Boolean {
        if (explicitlyInvoked || followUpActive) return false
        if (speakerMediaActive && !headsetConnected) return true
        return !openMicDefault
    }
}

/**
 * Drops long declarative ambient room chatter during active STT windows (for example
 * "Your computer takes around 400" or "It's because I do not like the outside") while
 * passing commands, questions, short fragments, carry-over phrases, and app/UI targets.
 */
object AmbientChatterGate {
    private val wakePrefix = Regex("""^(?:hey|ok|okay)\s+pixel\b|^pixel\b""", RegexOption.IGNORE_CASE)
    private val chatterOpener = Regex(
        """^(?:it'?s\s+because|i\s+think|i\s+don'?t|i\s+do\s+not|i\s+didn'?t|you\s+know|your\s+computer|he\s+said|she\s+said|they\s+said|we\s+are|we\s+were|that'?s\s+why|because\s+i)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val questionStarter = setOf(
        "what", "what's", "whats", "which", "who", "where", "when", "why", "how",
        "is", "are", "can", "could", "would", "will", "do", "does", "did", "am",
    )
    private val strongVerbs = setOf(
        "open", "launch", "start", "close", "exit", "quit", "tap", "click", "press", "hit",
        "select", "choose", "pick", "pause", "resume", "skip", "stop", "mute", "unmute",
        "turn", "toggle", "switch", "enable", "disable", "flip", "capture", "shoot", "snap",
        "record", "delete", "remove", "trash", "erase", "send", "reply", "call", "dial", "ring",
        "email", "mail", "navigate", "drive", "directions", "find", "look", "show", "view", "see",
        "read", "check", "tell", "summarize", "summarise", "explain", "describe", "translate",
        "set", "create", "add", "schedule", "remind", "scroll", "swipe", "refresh", "reload",
        "lock", "screenshot", "type", "write", "enter", "input", "buy", "purchase", "order",
        "clear", "pay", "transfer", "install", "uninstall", "share", "copy", "paste", "download", "upload",
        "bookmark", "unlike", "follow", "repost", "retweet", "zoom", "back", "home",
        "timer", "alarm", "flashlight", "torch", "volume", "louder", "quieter", "brightness",
        "silent", "vibrate", "battery", "charging", "wifi", "wi-fi", "bluetooth", "nfc", "dark",
        "camera", "selfie", "settings", "next", "previous", "prev", "first", "second", "third",
    )
    private val navPhrase = Regex("""\b(?:go\s+(?:back|home|to\s+(?:settings|wi-?fi|bluetooth|display|battery|home))|come\s+back)\b""")
    private val ambiguousVerbs = setOf("like", "message", "text", "post", "tweet", "play", "search")
    private val nonImperativePrev = setOf(
        "is", "was", "were", "are", "not", "don't", "dont", "do", "my", "his", "her", "their", "our", "your", "the", "a", "an",
    )
    private val takeTargets = setOf("photo", "picture", "pic", "selfie", "shot", "video", "screenshot")
    private val carryOverPhrases = Regex(
        """^(?:(?:and\s+)?(?:this|that)\s+one\s+(?:as\s+well|too|also)|same\s+thing|do\s+(?:it|that)\s+again|repeat\s+(?:it|that))$""",
        RegexOption.IGNORE_CASE,
    )
    private val nonWordRegex = Regex("[^a-z0-9'\\s-]")
    private val whitespaceRegex = Regex("\\s+")
    private val unconditionalQuestionStarters = setOf(
        "can", "could", "would", "what", "what's", "whats", "where", "who", "how", "which", "when", "why",
    )

    private fun isWordChar(c: Char): Boolean =
        (c in 'a'..'z') || (c in 'A'..'Z') || (c in '0'..'9') || c == '_'

    private fun containsWordBounded(haystack: String, needle: String): Boolean {
        if (needle.isEmpty() || needle.length > haystack.length) return false
        val firstIsWord = isWordChar(needle[0])
        val lastIsWord = isWordChar(needle[needle.length - 1])
        var fromIndex = 0
        while (fromIndex <= haystack.length - needle.length) {
            val idx = haystack.indexOf(needle, fromIndex)
            if (idx < 0) return false
            val leftPrevIsWord = idx > 0 && isWordChar(haystack[idx - 1])
            val rightEnd = idx + needle.length
            val rightNextIsWord = rightEnd < haystack.length && isWordChar(haystack[rightEnd])
            if ((leftPrevIsWord != firstIsWord) && (lastIsWord != rightNextIsWord)) {
                return true
            }
            fromIndex = idx + 1
        }
        return false
    }

    fun isLikelyChatter(
        raw: String,
        installedAppLabels: List<String> = emptyList(),
        screenLabels: List<String> = emptyList(),
    ): Boolean {
        val cleaned = raw.trim().lowercase(Locale.ROOT)
            .replace(nonWordRegex, " ")
            .replace(whitespaceRegex, " ")
            .trim()
        if (cleaned.isEmpty()) return true
        if (wakePrefix.containsMatchIn(cleaned)) return false
        if (carryOverPhrases.matches(cleaned)) return false
        val words = cleaned.split(' ').filter { it.isNotEmpty() }
        // Keep short utterances (1-3 words) so single words like "Slip" still get Ask("What do you mean?").
        if (words.size <= 3) return false
        if (chatterOpener.containsMatchIn(cleaned)) return true
        // Questions and polite requests pass immediately.
        if (words[0] in questionStarter && (cleaned.contains("battery") || cleaned.contains("charging") ||
                cleaned.contains("version") || cleaned.contains("screen") || cleaned.contains("capital") ||
                words[0] in unconditionalQuestionStarters ||
                raw.trim().endsWith("?"))
        ) {
            return false
        }
        // "take" counts as a command only with a phone capture/nav object (drops "take yourself some relief...").
        if ("take" in words && words.any { it in takeTargets }) return false
        if (navPhrase.containsMatchIn(cleaned)) return false
        if (words.any { it in strongVerbs }) return false
        for (i in words.indices) {
            val w = words[i]
            if (w in ambiguousVerbs) {
                val prev = if (i > 0) words[i - 1] else null
                if (prev == null || prev !in nonImperativePrev) return false
            }
        }
        // Allow utterances explicitly naming an installed app or visible UI target.
        for (label in installedAppLabels) {
            val norm = label.lowercase(Locale.ROOT).trim()
            if (norm.length >= 3 && containsWordBounded(cleaned, norm)) return false
        }
        for (label in screenLabels) {
            val norm = label.lowercase(Locale.ROOT).trim()
            if (norm.length >= 4 && containsWordBounded(cleaned, norm)) return false
        }
        return true
    }
}

/**
 * Pure-JVM policy for early-committing unambiguous single-shot voice commands
 * when a partial transcript stays unchanged for [STABLE_MS] ms.
 */
object FastPartialCommitPolicy {
    const val STABLE_MS = 400L

    private val stripPunctuationRegex = Regex("[.!?,'\"]+")
    private val whitespaceRegex = Regex("\\s+")
    private val eligibleCommands = setOf(
        "scroll down",
        "scroll up",
        "go back",
        "go home",
        "pause",
        "stop",
        "mute",
        "unmute",
        "next",
    )

    fun normalize(raw: String): String = raw.lowercase(Locale.ROOT)
        .replace(stripPunctuationRegex, "")
        .replace(whitespaceRegex, " ")
        .trim()

    fun isEligible(raw: String): Boolean = normalize(raw) in eligibleCommands

    class Tracker(private val stableMs: Long = STABLE_MS) {
        private var currentNorm: String = ""
        private var sinceMs: Long = 0L

        /** Records a partial transcript. Returns true when the normalized text changed. */
        fun onPartial(raw: String, nowMs: Long): Boolean {
            val norm = normalize(raw)
            if (norm == currentNorm) return false
            currentNorm = norm
            sinceMs = nowMs
            return true
        }

        fun matchesCurrent(raw: String): Boolean =
            currentNorm.isNotEmpty() && normalize(raw) == currentNorm

        fun isReadyToCommit(nowMs: Long): Boolean =
            currentNorm in eligibleCommands && (nowMs - sinceMs) >= stableMs

        fun reset() {
            currentNorm = ""
            sinceMs = 0L
        }
    }
}

/**
 * Pure-JVM state machine guarding temporary STREAM_MUSIC mute during Mode.COMMAND
 * so PixelDrive never unmutes a phone the user already had muted and skips unmute/resume
 * when the spoken command itself was mute / pause / stop.
 */
class MusicMuteStateMachine {
    var mutedMusicForCommand: Boolean = false
        private set
    var lastCommandWasMute: Boolean = false
        private set
    var lastCommandWasPauseOrStop: Boolean = false
        private set

    fun enterCommandMute(alreadyMuted: Boolean): Boolean {
        if (mutedMusicForCommand || alreadyMuted) return false
        mutedMusicForCommand = true
        return true
    }

    fun markCommand(raw: String) {
        val norm = FastPartialCommitPolicy.normalize(raw)
        if (norm == "mute" || norm.startsWith("mute ")) {
            lastCommandWasMute = true
        }
        if (norm == "pause" || norm.startsWith("pause ") || norm == "stop" || norm.startsWith("stop ")) {
            lastCommandWasPauseOrStop = true
        }
    }

    fun exitCommandUnmute(): Boolean {
        val shouldUnmute = mutedMusicForCommand && !lastCommandWasMute
        mutedMusicForCommand = false
        return shouldUnmute
    }

    fun resetCommandFlags() {
        lastCommandWasMute = false
        lastCommandWasPauseOrStop = false
    }
}
