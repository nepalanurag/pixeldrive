package com.pixeldrive.agent.agent

import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AudioEffect
import android.media.audiofx.NoiseSuppressor
import android.util.Log

/** Small testable wrapper around one Android audio effect instance. */
interface AudioEffectHandle {
    fun setEnabled(enabled: Boolean): Boolean
    fun release()
}

/**
 * Owns the hardware AcousticEchoCanceler and NoiseSuppressor attached to one
 * AudioRecord session. Attach and enable are best-effort: a missing effect is
 * logged as false and never blocks recording.
 */
class AudioEffectSession(
    private val createAec: () -> AudioEffectHandle?,
    private val createNs: () -> AudioEffectHandle?,
    private val log: (String) -> Unit = { Log.i("PixelDriveVoice", it) },
) {
    private var aec: AudioEffectHandle? = null
    private var ns: AudioEffectHandle? = null

    var aecEnabled: Boolean = false
        private set
    var nsEnabled: Boolean = false
        private set
    var released: Boolean = false
        private set

    fun attachAndEnable(): Boolean {
        if (released) return false
        aec = runCatching { createAec() }.getOrNull()
        aecEnabled = aec?.let { handle ->
            runCatching { handle.setEnabled(true) }.getOrDefault(false)
        } == true
        if (!aecEnabled) {
            runCatching { aec?.release() }
            aec = null
        }
        ns = runCatching { createNs() }.getOrNull()
        nsEnabled = ns?.let { handle ->
            runCatching { handle.setEnabled(true) }.getOrDefault(false)
        } == true
        if (!nsEnabled) {
            runCatching { ns?.release() }
            ns = null
        }
        log("Audio effects aec=$aecEnabled ns=$nsEnabled")
        return aecEnabled || nsEnabled
    }

    fun release() {
        if (released) return
        released = true
        runCatching { aec?.release() }
        runCatching { ns?.release() }
        aec = null
        ns = null
        aecEnabled = false
        nsEnabled = false
    }
}

/** Small device wrapper so [CommunicationAudioGuard] can be tested without Android audio services. */
internal data class CommAudioDevice(val type: Int, val token: Any? = null)

/** True only for real audio headsets; USB charging/ADB devices must not skip speaker routing. */
internal fun isHeadsetType(type: Int): Boolean = when (type) {
    AudioDeviceInfo.TYPE_WIRED_HEADSET,
    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
    AudioDeviceInfo.TYPE_USB_HEADSET,
    AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
    AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
    AudioDeviceInfo.TYPE_BLE_HEADSET,
    -> true
    else -> false
}

/** Human-readable AudioManager mode for logs and the debug state provider. */
internal fun audioModeName(mode: Int): String = when (mode) {
    AudioManager.MODE_NORMAL -> "NORMAL"
    AudioManager.MODE_RINGTONE -> "RINGTONE"
    AudioManager.MODE_IN_CALL -> "IN_CALL"
    AudioManager.MODE_IN_COMMUNICATION -> "IN_COMMUNICATION"
    else -> "MODE_$mode"
}

/**
 * Puts the phone into communication audio mode for the whole command-listening
 * session (or while the blind KWS recorder is active). This gives the hardware
 * echo canceller the speaker playback reference, like a VoIP call, without
 * overriding a real call or a connected headset.
 */
internal class CommunicationAudioGuard(
    private val getMode: () -> Int,
    private val setMode: (Int) -> Unit,
    private val availableDevices: () -> List<CommAudioDevice>,
    private val setCommunicationDevice: (CommAudioDevice) -> Boolean,
    private val clearCommunicationDevice: () -> Unit,
    private val log: (String) -> Unit = { Log.i("PixelDriveVoice", it) },
) {
    private var acquired = false
    private var owner: Any? = null
    private var previousMode = AudioManager.MODE_NORMAL

    @Synchronized
    fun acquire(owner: Any? = null) {
        if (acquired) {
            if (owner != null) this.owner = owner
            return
        }
        val currentMode = runCatching { getMode() }.getOrDefault(AudioManager.MODE_NORMAL)
        if (currentMode == AudioManager.MODE_IN_CALL ||
            currentMode == AudioManager.MODE_RINGTONE ||
            currentMode == AudioManager.MODE_IN_COMMUNICATION
        ) {
            return
        }
        previousMode = currentMode
        if (runCatching { setMode(AudioManager.MODE_IN_COMMUNICATION) }.isFailure) return
        acquired = true
        this.owner = owner
        val devices = runCatching { availableDevices() }.getOrDefault(emptyList())
        val hasHeadset = devices.any { isHeadsetType(it.type) }
        val speaker = if (hasHeadset) null else {
            devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
        }
        val speakerSelected = speaker != null &&
            runCatching { setCommunicationDevice(speaker) }.getOrDefault(false)
        log("CommAudio mode=IN_COMMUNICATION speaker=$speakerSelected")
    }

    @Synchronized
    fun release(owner: Any? = null) {
        if (!acquired) return
        if (owner != null && this.owner !== owner) return
        acquired = false
        this.owner = null
        runCatching { setMode(previousMode) }
        runCatching { clearCommunicationDevice() }
        log("CommAudio restored")
    }
}

/** Builds a guard backed by the real Android AudioManager. */
internal fun communicationAudioGuard(
    audioManager: AudioManager,
    log: (String) -> Unit = { Log.i("PixelDriveVoice", it) },
): CommunicationAudioGuard = CommunicationAudioGuard(
    getMode = { audioManager.mode },
    setMode = { audioManager.mode = it },
    availableDevices = {
        audioManager.availableCommunicationDevices.map { CommAudioDevice(it.type, it) }
    },
    setCommunicationDevice = { device ->
        val real = device.token as? AudioDeviceInfo
        real != null && audioManager.setCommunicationDevice(real)
    },
    clearCommunicationDevice = { audioManager.clearCommunicationDevice() },
    log = log,
)

/** Adapts a real Android AudioEffect (AEC or NS) to [AudioEffectHandle]. */
internal class AndroidAudioEffectHandle(
    private val effect: AudioEffect,
) : AudioEffectHandle {
    override fun setEnabled(enabled: Boolean): Boolean {
        val status = runCatching { effect.setEnabled(enabled) }.getOrDefault(AudioEffect.ERROR)
        return status == AudioEffect.SUCCESS || runCatching { effect.enabled == enabled }.getOrDefault(false)
    }

    override fun release() {
        runCatching { effect.release() }
    }
}

/** Builds the real hardware AEC/NS session for an AudioRecord session id. */
internal fun createAndroidAudioEffectSession(
    sessionId: Int,
    log: (String) -> Unit = { Log.i("PixelDriveVoice", it) },
): AudioEffectSession = AudioEffectSession(
    createAec = {
        if (AcousticEchoCanceler.isAvailable()) {
            AcousticEchoCanceler.create(sessionId)?.let { AndroidAudioEffectHandle(it) }
        } else null
    },
    createNs = {
        if (NoiseSuppressor.isAvailable()) {
            NoiseSuppressor.create(sessionId)?.let { AndroidAudioEffectHandle(it) }
        } else null
    },
    log = { message -> log("$message session=$sessionId") },
)
