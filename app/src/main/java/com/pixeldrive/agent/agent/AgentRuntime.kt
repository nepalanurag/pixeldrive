package com.pixeldrive.agent.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityService.GestureResultCallback
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.RectF
import android.media.AudioManager
import android.net.Uri
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.AgentSettings
import com.pixeldrive.agent.agent.skill.AnchorResolver
import com.pixeldrive.agent.agent.skill.HealResult
import com.pixeldrive.agent.agent.skill.ResolvedAnchor
import com.pixeldrive.agent.agent.skill.SelfHealingExecutor
import com.pixeldrive.agent.agent.skill.Skill
import com.pixeldrive.agent.agent.skill.SkillDistiller
import com.pixeldrive.agent.agent.skill.SkillMatcher
import com.pixeldrive.agent.agent.skill.SkillStep
import com.pixeldrive.agent.agent.skill.SkillStore
import com.pixeldrive.agent.agent.skill.SkillUiDriver
import com.pixeldrive.agent.agent.skill.StepAnchor
import com.pixeldrive.agent.agent.skill.StepPostCondition
import com.pixeldrive.agent.agent.skill.StepPreCondition
import com.pixeldrive.agent.agent.skill.Tier2Healer
import com.pixeldrive.agent.agent.skill.TrajectoryStep
import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import com.pixeldrive.agent.agent.skill.VerifiedTrajectory
import com.pixeldrive.agent.nativecore.NativeCore
import com.pixeldrive.agent.system.AgentOverlay
import com.pixeldrive.agent.system.PixelDriveEditor
import com.pixeldrive.agent.system.PixelDriveWindows
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resume

private sealed interface LookOutcome {
    data class Answered(val text: String, val done: Boolean = false, val asked: Boolean = false) : LookOutcome
    data class Executed(val summary: String, val ok: Boolean) : LookOutcome
    data class Failed(val reason: String) : LookOutcome
    data object Stop : LookOutcome
}

/**
 * The on-device agent runtime: voice/text -> zero-AI-first escalation ladder
 * -> overlays -> gestures -> self-healing skills. It owns no network client.
 */
class AgentRuntime(
    private val ax: PixelDriveWindows,
    private val overlay: AgentOverlay,
    private val autoDismissOnSilence: Boolean,
    private val onEnd: (String?) -> Unit,
) : AgentOverlay.Listener, VoiceEngine.Callback {
    companion object {
        @Volatile var active: AgentRuntime? = null
            private set
        private const val TAG = "PixelDriveLocal"
        private const val MAX_VLM_STEPS = 6
        private const val MAX_NPU_STEPS = 10
        private const val MAX_LOOK_STEPS = AgentLoopPolicy.MAX_LOOKS_PER_GOAL
        private const val CONTENT_REFRESH_THROTTLE_MS = 400L
        private const val VISION_STANDBY_DEFER_MS = 1_000L

        private val allowedSkillActions = setOf(
            "TAP", "CLICK", "DOUBLE_TAP", "LONG_PRESS", "TYPE", "SWIPE",
            "KEY", "OPEN_APP", "WAIT", "INTENT", "APP_FUNCTION",
        )

        /** Reject unsafe, non-executable, looping, unverified-toggle, informational, or OPEN_APP-only trajectories. */
        internal fun shouldCompileNpuSkill(
            goal: String,
            targetPackage: String?,
            trajectory: List<TrajectoryStep>,
            switchFlipped: Boolean = true,
            hadRejectedSwitch: Boolean = false,
        ): Boolean {
            if (trajectory.isEmpty()) return false
            if (hadRejectedSwitch) return false
            if (targetPackage.isNullOrBlank() || SecurityGuardrails.isDeniedPackage(targetPackage)) return false
            if (NpuAgentPrompt.isInformationalQuestion(goal)) return false
            val isToggleGoal = Regex("(?i)\\b(?:toggle|turn\\s+(?:on|off)|enable|disable|switch\\s+(?:on|off))\\b")
                .containsMatchIn(goal)
            if (isToggleGoal && !switchFlipped) return false
            val actions = trajectory.map { it.action.uppercase() }
            if (actions.any { it !in allowedSkillActions }) return false
            if (actions.all { it == "OPEN_APP" }) return false
            val tapCounts = mutableMapOf<String, Int>()
            for (step in trajectory) {
                if (SecurityGuardrails.isDeniedPackage(step.prePackage) ||
                    SecurityGuardrails.isDeniedPackage(step.postPackage)
                ) return false
                val action = step.action.uppercase()
                if (action in setOf("TAP", "CLICK", "DOUBLE_TAP", "LONG_PRESS")) {
                    val hasAnchor = !step.anchorText.isNullOrBlank() || !step.viewId.isNullOrBlank() ||
                        !step.contentDescription.isNullOrBlank() || !step.className.isNullOrBlank()
                    val hasCoord = step.x != null && step.y != null && step.x in 0..1000 && step.y in 0..1000
                    if (!hasAnchor && !hasCoord) return false
                    val tapKey = "${step.anchorText.orEmpty().lowercase()}|${step.x},${step.y}"
                    val count = (tapCounts[tapKey] ?: 0) + 1
                    tapCounts[tapKey] = count
                    // Never persist a stuck loop repeating the same tap 3+ times.
                    if (count >= 3) return false
                }
                if (action == "TYPE" && step.textTemplate.isNullOrEmpty()) return false
            }
            return true
        }

        /** Report a switch's checked transition, preferring exact label+kind+viewId over label alone. */
        internal fun switchEffect(before: PickNode, afterNodes: List<PickNode>): String? {
            val beforeChecked = before.checked ?: return null
            val after = (if (before.viewId != null) {
                afterNodes.firstOrNull {
                    it.checked != null && it.label == before.label && it.kind == before.kind && it.viewId == before.viewId
                }
            } else null)
                ?: afterNodes.firstOrNull { it.checked != null && it.label == before.label && it.kind == before.kind }
                ?: afterNodes.firstOrNull { it.checked != null && it.label == before.label }
                ?: return null
            val afterChecked = after.checked ?: return null
            if (afterChecked == beforeChecked) return null
            return "${if (beforeChecked) "on" else "off"}->${if (afterChecked) "on" else "off"}"
        }

        /** Resolve a tap by the model's element index first; labels are only a fallback. */
        internal fun resolveNpuTap(pick: RouterPick.Tap, nodes: List<PickNode>): PickNode? {
            val byIndex = if (pick.index > 0) nodes.firstOrNull { it.index == pick.index } else null
            if (byIndex != null) return byIndex
            fun norm(s: String): String = s.lowercase().replace(Regex("[^a-z0-9]+"), " ").trim()
            val cleanedLabel = pick.label?.replace(Regex("(?i)\\s*\\[[^\\]]*\\]\\s*$"), "").orEmpty()
            val wanted = norm(cleanedLabel)
            if (wanted.isNotEmpty()) {
                nodes.firstOrNull { norm(it.label) == wanted }?.let { return it }
                val partial = nodes.filter {
                    val n = norm(it.label)
                    n.isNotEmpty() && (n.contains(wanted) || wanted.contains(n))
                }.minByOrNull { kotlin.math.abs(norm(it.label).length - wanted.length) }
                if (partial != null) return partial
                val wantedTokens = wanted.split(' ').filter { it.length >= 2 }
                if (wantedTokens.isNotEmpty()) {
                    nodes.maxByOrNull { n ->
                        val tokens = norm(n.label).split(' ').filter { it.length >= 2 }
                        if (tokens.isEmpty()) 0.0 else wantedTokens.count { it in tokens } / wantedTokens.size.toDouble()
                    }?.takeIf { n ->
                        val tokens = norm(n.label).split(' ').filter { it.length >= 2 }
                        wantedTokens.count { it in tokens } * 2 >= wantedTokens.size && tokens.isNotEmpty()
                    }?.let { return it }
                }
            }
            return null
        }
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val router by lazy { TpuRouter(ax) }
    private val npuVision by lazy { LiteRtVisionEngine(ax) }
    private val ocrEngine by lazy { ScreenOcrEngine() }
    private val episodicMemory = EpisodicMemory(maxTurns = 4)
    private val proceduralMemory by lazy { ProceduralMemoryStore(ax) }
    private var lastTapPoint: Pair<Int, Int>? = null
    private val lastExecutedSteps = mutableListOf<String>()
    @Volatile private var currentGoalTaintedByRecovery = false
    @Volatile private var currentGoalChromeHash = ""
    private val tier1a by lazy {
        Tier1AExecutor(
            ax,
            embedder = { text -> router.embedder.embed(text) },
            overlayHider = { hidden -> overlay.setHiddenForCapture(hidden) },
        )
    }
    private val appFunctions by lazy { AppFunctionsBridge(ax) }
    private val voice: VoiceEngine? = runCatching {
        VoiceEngine(
            ax,
            this,
            { runCatching { ax.visibleLabels(40) }.getOrDefault(emptyList()) },
            onMediaStateChanged = {
                scope.launch { if (running) refreshVoiceMode(force = false) }
            },
        )
    }.getOrNull()
    private val gate = ConfirmationGate()
    private val takeover = TakeoverController()
    private val audioManager by lazy { ax.getSystemService(AudioManager::class.java) }
    private val silence = SilenceTracker(AgentSettings.quietTimeoutSeconds(ax) * 1000L)
    private val kwsCooldown = BlindAppPolicy.KwsCooldown(600L)
    private var lastVisionGray: ByteArray? = null
    private val policyEngine by lazy { CandidatePolicyEngine(ax) }
    private val main = android.os.Handler(Looper.getMainLooper())

    @Volatile private var processJob: Job? = null
    private var micResumeJob: Job? = null
    private var countdownJob: Job? = null
    private var silenceJob: Job? = null
    @Volatile private var standbyTextWarmJob: Job? = null
    @Volatile private var standbyVisionWarmJob: Job? = null
    @Volatile private var lastContentRefreshAtMs: Long = 0L
    @Volatile private var running = false
    @Volatile private var generation = 0L
    @Volatile private var micPausedForAction = false
    private var lastVoiceKey: String? = null
    private var lastCompletedVoiceCommand: String? = null
    private var lastCompletedVoiceAtMs: Long = 0L
    private var pendingConfirmWasFromVoice = false
    @Volatile private var explicitVoiceActive = false
    @Volatile private var followUpUntilMs = 0L
    @Volatile private var initiatedSystemUiUntilMs = 0L
    @Volatile private var guideForegroundPackage: String? = null
    @Volatile private var answerForegroundPackage: String? = null
    @Volatile private var pendingConfirm: PendingConfirm? = null
    private var lastActionVerb: String? = null
    private var lastActionPackage: String? = null
    private var lastActionAtMs: Long = 0L
    private var lastLikedAuthor: String? = null
    private var vlmSummaries = mutableListOf<String>()
    private val recentTurns = ArrayDeque<RecentTurn>()
    private var currentGoal: String = ""
    private var currentForeground: String? = null
    private var currentCommandStartedMs: Long = 0L
    private val speculativeSnapshots = SpeculativeSnapshotCache()

    private data class PendingConfirm(
        val request: ConfirmationRequest,
        val continuation: CancellableContinuation<Boolean>,
        val packageName: String?,
    )

    private data class PreOpened(val app: String, val packageName: String?)

    fun start() {
        active = this
        running = true
        micPausedForAction = false
        val speakerMediaNow = isMusicActive() && !isHeadsetConnected()
        val openMicDefault = AgentSettings.openMicDefaultEnabled(ax)
        explicitVoiceActive = openMicDefault && !speakerMediaNow
        followUpUntilMs = 0L
        voice?.setExplicitVoiceSession(explicitVoiceActive)
        if (explicitVoiceActive && !autoDismissOnSilence) {
            voice?.requestCommandAudioFocus()
        }
        overlay.setListener(this)
        overlay.setState(
            AgentOverlay.State.LISTENING,
            if (explicitVoiceActive) "Listening…" else "Say \"Hey Pixel\" or tap",
            "",
        )
        silence.start(SystemClock.uptimeMillis())
        DebugTraceRecorder.init(ax)
        lastContentRefreshAtMs = 0L
        refreshVoiceMode(force = true)
        runCatching { ContactStore.refreshAsync(ax) }
        // Warm Gemma 4 E2B on the Tensor NPU in the background so the first complex
        // command hits a warm shared engine without delaying STT startup.
        scope.launch(Dispatchers.IO) {
            if (!running) return@launch
            runCatching { StoredIntentStore.get(ax).all() }
            if (!running) return@launch
            val started = SystemClock.elapsedRealtime()
            val ok = runCatching { router.warmAgentEngine() }.getOrDefault(false)
            if (ok) Log.i(TAG, "NPU pre-warm ready in ${SystemClock.elapsedRealtime() - started} ms (background) nativeCoreLoaded=${NativeCore.isLoaded}")
            else Log.i(TAG, "NPU pre-warm skipped in ${SystemClock.elapsedRealtime() - started} ms nativeCoreLoaded=${NativeCore.isLoaded}")
            if (!running) return@launch
            val embedStarted = SystemClock.elapsedRealtime()
            val embedOk = runCatching { router.warmEmbeddingEngine() }.getOrDefault(false)
            if (embedOk) Log.i(TAG, "EmbeddingGemma pre-warm ready in ${SystemClock.elapsedRealtime() - embedStarted} ms (background)")
            else Log.i(TAG, "EmbeddingGemma pre-warm skipped in ${SystemClock.elapsedRealtime() - embedStarted} ms")
            if (!running || !visionAvailable() || processJob?.isActive == true || takeover.isActive() || Gemma4SharedEngine.isAbortRequested()) {
                return@launch
            }
            val vStarted = SystemClock.elapsedRealtime()
            val vOk = runCatching { npuVision.warmStandbyVisionConversation() }.getOrDefault(false)
            Log.i(TAG, "Vision standby pre-warm ok=$vOk in ${SystemClock.elapsedRealtime() - vStarted} ms")
        }
        // Tick the configurable quiet auto-dismiss (default 12 s); idle model unloads run on AgentApplication's background ticker.
        silenceJob = scope.launch {
            while (running && isActive) {
                delay(250)
                val now = SystemClock.uptimeMillis()
                // Waiting on a confirmation or a user-paused mic is not active work:
                // let a long-unanswered gate or paused session auto-dismiss cleanly.
                val busy = (processJob?.isActive == true && pendingConfirm == null) || overlay.isTyping()
                if (KwsLoopPolicy.shouldKeepIdleWakeAlive(voice?.currentMode() == VoiceEngine.Mode.WAKE_KWS, autoDismissOnSilence)) {
                    silence.onSpeech(now)
                }
                if (!busy && followUpUntilMs > 0L && now >= followUpUntilMs && !AgentSettings.openMicDefaultEnabled(ax)) {
                    followUpUntilMs = 0L
                    explicitVoiceActive = false
                    voice?.setExplicitVoiceSession(false)
                    voice?.abandonCommandAudioFocus()
                    Log.i(TAG, "Follow-up STT window expired; returning to WAKE_KWS")
                    refreshVoiceMode(force = true)
                }
                if (busy || MediaSpeechGuard.shouldKeepSessionAlive(isMusicActive())) {
                    silence.onSpeech(now)
                    continue
                }
                if (silence.dismissIfSilent(now)) {
                    Log.i(TAG, "Quiet auto-dismiss after ${AgentSettings.quietTimeoutSeconds(ax)}s")
                    voice?.abandonCommandAudioFocus()
                    explicitVoiceActive = false
                    voice?.setExplicitVoiceSession(false)
                    endSession(if (autoDismissOnSilence) "Silence" else "Quiet timeout")
                    return@launch
                }
            }
        }
    }

    fun endSession(reason: String? = null) {
        if (!running) return
        running = false
        active = null
        micPausedForAction = false
        explicitVoiceActive = false
        voice?.setExplicitVoiceSession(false)
        voice?.abandonCommandAudioFocus()
        recentTurns.clear()
        episodicMemory.clear()
        currentGoal = ""
        currentForeground = null
        lastVisionGray = null
        speculativeSnapshots.clear()
        cancelInFlight()
        silenceJob?.cancel()
        scope.cancel()
        voice?.stop()
        // Free idle native model memory now, then close the engines that own it.
        runCatching { AgentModels.residency.unloadAll() }
        runCatching { policyEngine.close() }
        runCatching { ocrEngine.close() }
        runCatching { proceduralMemory.close() }
        runCatching { npuVision.close() }
        runCatching { router.close() }
        runCatching { voice?.close() }
        runCatching { overlay.close() }
        onEnd.invoke(reason)
    }

    // ---- Overlay callbacks -------------------------------------------------

    override fun onOverlayInteract() {
        takeover.suppressTouchFor(SystemClock.uptimeMillis(), TakeoverController.OVERLAY_SEND_GRACE_MS)
    }

    override fun onOverlayText(text: String) {
        takeover.suppressTouchFor(SystemClock.uptimeMillis(), TakeoverController.OVERLAY_SEND_GRACE_MS)
        if (pendingConfirm != null) {
            if (SessionCommands.isAssistantClose(text)) {
                overlay.showTranscript(text.trim())
                endSession("Stopped")
                return
            }
            if (ConfirmationPolicy.isConfirm(text)) { resolveConfirm(true); return }
            if (ConfirmationPolicy.isCancel(text)) { resolveConfirm(false); return }
            // Untrusted or unrelated text never approves the gate.
            return
        }
        if (SessionCommands.isStop(text)) {
            overlay.showTranscript(text.trim())
            endSession("Stopped")
            return
        }
        submit(text, fromOverlay = true)
    }

    override fun onMicTap() {
        val v = voice ?: return
        if (v.currentMode() == VoiceEngine.Mode.COMMAND && !v.isPaused() && !micPausedForAction) {
            explicitVoiceActive = false
            v.setExplicitVoiceSession(false)
            v.abandonCommandAudioFocus()
            v.stop()
            overlay.showTranscript("Mic off")
        } else {
            micPausedForAction = false
            explicitVoiceActive = true
            v.setExplicitVoiceSession(true)
            v.requestCommandAudioFocus()
            when {
                v.currentMode() == VoiceEngine.Mode.COMMAND && v.isPaused() -> v.resumeCommandCapture()
                v.currentMode() != VoiceEngine.Mode.COMMAND -> v.startCommandCapture()
                else -> v.resumeCommandCapture()
            }
            silence.onSpeech(SystemClock.uptimeMillis())
            overlay.onNewSpeechStarted("Listening…")
        }
    }

    override fun onConfirmTap() {
        resolveConfirm(true)
    }

    override fun onCancelTap() {
        resolveConfirm(false)
    }

    override fun onStopTap() {
        endSession("Stopped")
    }

    override fun onTypingChanged(typing: Boolean) {
        // Typing is human takeover for in-flight work, but a confirmation gate must stay
        // alive so the user can type "yes" or "stop" into the overlay.
        if (typing) {
            if (pendingConfirm == null) {
                processJob?.cancel()
                generation++
            }
            answerForegroundPackage = null
            overlay.clearAnswer()
            pauseMicForAction()
        } else if (running && micPausedForAction && (pendingConfirm != null || processJob?.isActive != true)) {
            resumeMicAfterAction("typing")
        }
    }

    // ---- Voice callbacks (background thread -> main) ----------------------

    override fun onKeyword(keyword: String) {
        scope.launch {
            val action = BlindAppPolicy.parseKwsOutput(keyword) ?: return@launch
            if (!kwsCooldown.tryAccept(SystemClock.uptimeMillis())) return@launch
            handleBlindAction(action)
        }
    }

    override fun onWakeWord(wakeWord: WakeWord) {
        scope.launch {
            if (!running) return@launch
            val v = voice ?: return@launch
            if (!kwsCooldown.tryAccept(SystemClock.uptimeMillis())) return@launch
            Log.i(TAG, "Wake word '$wakeWord' triggered command STT with transient AudioFocus")
            micPausedForAction = false
            explicitVoiceActive = true
            v.setExplicitVoiceSession(true)
            v.requestCommandAudioFocus()
            silence.onSpeech(SystemClock.uptimeMillis())
            overlay.onNewSpeechStarted("Listening…")
            v.startCommandCapture()
        }
    }

    override fun onSpeechActivity() {
        silence.onSpeech(SystemClock.uptimeMillis())
    }

    override fun onTranscript(text: String) {
        silence.onSpeech(SystemClock.uptimeMillis())
        val trimmed = text.trim()
        if (!running) return
        if (!MediaSpeechGuard.isValidUtterance(trimmed)) {
            Log.d(TAG, "Dropped empty/ambient voice fragment '${trimmed.take(24)}'")
            return
        }
        val filtered = MediaSpeechGuard.filter(
            trimmed,
            isMusicActive = isMusicActive() && !explicitVoiceActive,
            headsetConnected = isHeadsetConnected(),
            pendingConfirmation = pendingConfirm != null,
        )
        if (filtered == null) {
            Log.d(TAG, "MediaSpeechGuard dropped speaker-media narration '${trimmed.take(40)}'")
            return
        }
        val command = filtered
        // Abandon transient focus right after final transcript delivery so paused media can resume.
        explicitVoiceActive = false
        voice?.setExplicitVoiceSession(false)
        voice?.abandonCommandAudioFocus()
        if (pendingConfirm != null) {
            overlay.showTranscript(command)
            when {
                SessionCommands.isAssistantClose(command) -> {
                    Log.i(TAG, "Session close command '${command.take(40)}'")
                    endSession("Stopped")
                }
                ConfirmationPolicy.isConfirm(command) -> resolveConfirm(true)
                ConfirmationPolicy.isCancel(command) -> resolveConfirm(false)
                else -> Unit
            }
            return
        }
        if (SessionCommands.isStop(command)) {
            Log.i(TAG, "Session stop command '${command.take(40)}'")
            overlay.showTranscript(command)
            endSession("Stopped")
            return
        }
        val nowMs = SystemClock.uptimeMillis()
        if (VoiceDedupPolicy.isDuplicate(command, lastCompletedVoiceCommand, nowMs - lastCompletedVoiceAtMs)) {
            Log.i(TAG, "Dropped duplicate voice transcript '${command.take(40)}' (${nowMs - lastCompletedVoiceAtMs} ms after completion)")
            return
        }
        val appLabels = runCatching { PhoneIndex.get(ax).appLabels() }.getOrDefault(emptyList())
        val screenLabels = runCatching { ax.visibleLabels(40) }.getOrDefault(emptyList())
        if (AmbientChatterGate.isLikelyChatter(command, appLabels, screenLabels)) {
            Log.i(TAG, "AmbientChatterGate dropped '${command.take(60)}'")
            return
        }
        // Keep a short follow-up STT window open after this command finishes.
        followUpUntilMs = nowMs + WakeWordIdlePolicy.FOLLOW_UP_WINDOW_MS
        // Pause synchronously before SpeechRecognizer schedules its next restart.
        pauseMicForAction()
        pendingConfirmWasFromVoice = true
        scope.launch { submit(command, fromOverlay = false) }
    }

    override fun onStatus(status: String) {
        scope.launch {
            if (!running) return@launch
            if (status.startsWith("Listening", ignoreCase = true) &&
                processJob?.isActive != true &&
                pendingConfirm == null &&
                !takeover.isActive()
            ) {
                overlay.setState(AgentOverlay.State.LISTENING, status, "", clearAnswer = false)
            } else {
                overlay.showTranscript(status)
            }
        }
    }

    /** Debug state for the debug-only ADB ContentProvider. */
    fun voiceModeName(): String = voice?.currentMode()?.name ?: VoiceEngine.Mode.NONE.name

    fun usingAudioSourcePipe(): Boolean = voice?.isUsingAudioSourcePipe() == true

    private fun isMusicActive(): Boolean =
        voice?.isSpeakerMediaActive() ?: runCatching { audioManager?.isMusicActive == true }.getOrDefault(false)

    private fun isHeadsetConnected(): Boolean = runCatching {
        audioManager?.getDevices(AudioManager.GET_DEVICES_OUTPUTS)?.any { isHeadsetType(it.type) } == true
    }.getOrDefault(false)

    override fun onPartialTranscript(text: String) {
        val showPartial = MediaSpeechGuard.shouldShowPartial(
            text,
            isMusicActive = isMusicActive() && !explicitVoiceActive,
            headsetConnected = isHeadsetConnected(),
            pendingConfirmation = pendingConfirm != null,
        )
        if (!showPartial) return
        val now = SystemClock.uptimeMillis()
        if (running && processJob?.isActive != true && !takeover.isActive() && pendingConfirm == null &&
            speculativeSnapshots.shouldPrefetch(now)
        ) {
            speculativeSnapshots.markPrefetched(now)
            val pkg = ax.foregroundPackage()
            scope.launch(Dispatchers.Default) {
                if (!running) return@launch
                val nodes = runCatching { ax.interactiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }.getOrDefault(emptyList())
                if (nodes.isNotEmpty()) speculativeSnapshots.store(pkg, nodes, SystemClock.uptimeMillis())
            }
        }
        scope.launch {
            if (!running) return@launch
            if (processJob?.isActive == true || takeover.isActive()) return@launch
            overlay.onNewSpeechStarted(text)
        }
    }

    // ---- Human takeover / events ------------------------------------------

    fun onUserTouch(reason: String = "touch", force: Boolean = false) {
        val now = SystemClock.uptimeMillis()
        val signal = takeover.onUserTouch(now, force = force)
        if (!force && takeover.isTouchSuppressed(now)) {
            Log.d(TAG, "Ignored overlay/IME touch ($reason) inside grace window")
            return
        }
        explicitVoiceActive = false
        followUpUntilMs = 0L
        voice?.setExplicitVoiceSession(false)
        voice?.abandonCommandAudioFocus()
        speculativeSnapshots.clear()
        cancelInFlight()
        if (pendingConfirm != null) resolveConfirm(false)
        pauseMicForAction()
        overlay.clearFeedback()
        overlay.setState(AgentOverlay.State.DONE, "Paused", "")
        Log.i(TAG, "Human takeover ($reason) cancel latency=${signal.latencyMs} ms active=${signal.cancelled} micPaused=$micPausedForAction")
    }

    fun onConfigurationChanged() {
        refreshVoiceMode(force = false)
    }

    fun onAccessibilityEvent(event: AccessibilityEvent) {
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED &&
            event.packageName?.toString() == "com.android.systemui" &&
            processJob?.isActive == true &&
            SystemClock.uptimeMillis() > initiatedSystemUiUntilMs
        ) {
            val cls = event.className?.toString().orEmpty()
            if (!cls.contains("Toast", ignoreCase = true)) {
                Log.i(TAG, "User opened SystemUI/notification shade ($cls) during active run; aborting")
                onUserTouch("systemui_shade", force = true)
                return
            }
        }
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            val eventPkg = event.packageName?.toString()
            if (!eventPkg.isNullOrBlank() && eventPkg != ax.packageName) {
                val guidePkg = guideForegroundPackage
                if (guidePkg != null && eventPkg != guidePkg) {
                    guideForegroundPackage = null
                    overlay.clearFeedback()
                }
                val answerPkg = answerForegroundPackage
                if (answerPkg != null && eventPkg != answerPkg) {
                    answerForegroundPackage = null
                    overlay.clearAnswer()
                }
            }
        }
        val isWindowChange = event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED ||
            event.eventType == AccessibilityEvent.TYPE_WINDOWS_CHANGED
        val isContentChange = event.eventType == AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED
        if (isWindowChange || isContentChange) {
            if (isContentChange && event.packageName?.toString() == ax.packageName) return
            val pending = pendingConfirm
            if (pending != null && pending.packageName != null) {
                val fgNow = ax.foregroundPackage()
                if (pending.packageName != fgNow) {
                    resolveConfirm(false)
                }
                val now = SystemClock.uptimeMillis()
                if (!micPausedForAction && (isWindowChange || now - lastContentRefreshAtMs >= CONTENT_REFRESH_THROTTLE_MS)) {
                    refreshVoiceMode(force = false, precomputedPkg = fgNow)
                }
            } else if (!micPausedForAction) {
                val now = SystemClock.uptimeMillis()
                if (isWindowChange || now - lastContentRefreshAtMs >= CONTENT_REFRESH_THROTTLE_MS) {
                    refreshVoiceMode(force = false)
                }
            }
        }
    }

    // ---- Input entry -------------------------------------------------------

    fun submit(rawText: String, fromOverlay: Boolean = false) {
        val initialFg = ax.foregroundPackage()
        val keyboardWasVisible = fromOverlay || overlay.isTyping() || ax.keyboardVisible()
        if (fromOverlay) {
            takeover.suppressTouchFor(SystemClock.uptimeMillis(), TakeoverController.OVERLAY_SEND_GRACE_MS)
        }
        val normalized = AsrNormalizer.normalize(rawText.trim(), initialFg)
        val carried = VerbCarryOver.resolve(
            normalized,
            lastActionVerb,
            lastActionPackage,
            initialFg,
            SystemClock.uptimeMillis() - lastActionAtMs,
        )
        val text = carried ?: normalized
        if (!MediaSpeechGuard.isValidUtterance(text) || !running) return
        if (carried != null) {
            Log.i(TAG, "VerbCarryOver '${normalized.take(40)}' -> '${carried.take(40)}' (fg=$initialFg)")
        } else if (text != rawText.trim()) {
            Log.i(TAG, "AsrNormalizer '${rawText.trim().take(48)}' -> '${text.take(48)}' (fg=$initialFg)")
        }
        if (SessionCommands.isStop(text)) {
            overlay.showTranscript(text)
            endSession("Stopped")
            return
        }
        if (DictationPolicy.isEmptyDictation(text)) {
            cancelInFlight()
            pauseMicForAction()
            overlay.clearAnswer()
            overlay.showTranscript(text)
            currentGoal = text
            val askToken = takeover.beginAction(SystemClock.uptimeMillis())
            overlay.showAnswer(DictationPolicy.EMPTY_DICTATION_PROMPT, append = false)
            finish(askToken, true, "Question", "")
            return
        }
        cancelInFlight()
        Gemma4SharedEngine.clearAbort()
        pauseMicForAction()
        lastExecutedSteps.clear()
        lastTapPoint = null
        currentGoalTaintedByRecovery = false
        val submitSnap = runCatching {
            ax.captureStepSnapshot(maxNodes = 0, includeNodes = false, includeText = false)
        }.getOrNull()
        currentGoalChromeHash = submitSnap?.chromeHash.orEmpty()
        voice?.noteSubmittedCommand(text)
        overlay.clearAnswer()
        overlay.showTranscript(text)
        currentGoal = text
        currentForeground = submitSnap?.foregroundPackage ?: initialFg
        if (!pendingConfirmWasFromVoice) {
            lastCompletedVoiceCommand = null
            lastCompletedVoiceAtMs = 0L
        }
        val fromVoice = pendingConfirmWasFromVoice
        pendingConfirmWasFromVoice = false
        currentCommandStartedMs = SystemClock.elapsedRealtime()
        val traceSource = when {
            fromOverlay -> "overlay"
            fromVoice -> "voice"
            else -> "assist"
        }
        DebugTraceRecorder.commandStart(
            source = traceSource,
            text = text,
            foregroundPkg = currentForeground,
            screenTitle = submitSnap?.screenTitle,
        )
        val token = takeover.beginAction(SystemClock.uptimeMillis())
        processJob = scope.launch {
            val started = SystemClock.elapsedRealtime()
            try {
                if (submitSnap?.foregroundDenied == true || (submitSnap == null && ax.isForegroundDenied())) {
                    finish(token, false, "Blocked: restricted app.", "")
                    return@launch
                }
                var foreground = submitSnap?.foregroundPackage ?: initialFg
                // Prefer RAM snapshots so the first command never queries contacts or SQLite on Main.
                val contacts = runCatching {
                    ContactStore.snapshot(ax) ?: withContext(Dispatchers.IO) { ContactStore.get(ax) }
                }.getOrDefault(ContactIndex.EMPTY)
                val storedStore = runCatching { StoredIntentStore.get(ax) }.getOrNull()
                val storedIntents = runCatching {
                    storedStore?.cached() ?: withContext(Dispatchers.IO) { storedStore?.all() ?: emptyList() }
                }.getOrDefault(emptyList())
                val instant = CommandParser.parse(text, storedIntents, contacts)
                if (instant == null && DeicticResolver.isDeicticNavigation(text)) {
                    val onScreenNav = withContext(Dispatchers.Default) {
                        ax.findNodeForAction("Directions", preferSwitch = false)
                            ?: ax.findNodeForAction("Start", preferSwitch = false)
                    }
                    if (onScreenNav != null) {
                        val clickRes = withContext(Dispatchers.Default) { ax.clickMatchVerified(onScreenNav) }
                        if (clickRes.verified) {
                            val ok = if (clickRes.ok) {
                                overlay.showTapRing(onScreenNav.rect.exactCenterX(), onScreenNav.rect.exactCenterY())
                                true
                            } else {
                                val lr = clickRes.liveRect ?: onScreenNav.rect
                                dispatchTapAwait(lr.exactCenterX(), lr.exactCenterY()).also {
                                    if (it) overlay.showTapRing(lr.exactCenterX(), lr.exactCenterY())
                                }
                            }
                            val elapsed = SystemClock.elapsedRealtime() - started
                            Log.i(TAG, "Deictic nav tapped '${onScreenNav.label}' method=${clickRes.method} ok=$ok in $elapsed ms")
                            finish(token, ok, if (ok) "Opened ${onScreenNav.label}" else "Could not open ${onScreenNav.label}.", "Accessibility · $elapsed ms")
                            return@launch
                        }
                    }
                }
                val compoundVisual = if (instant == null) CompoundVisualGoalParser.parse(text) else null
                if (compoundVisual != null && !compoundVisual.tapTarget.equals("display", ignoreCase = true) &&
                    !compoundVisual.tapTarget.equals("dark theme", ignoreCase = true)
                ) {
                    val found = withContext(Dispatchers.Default) { ax.findNodeForAction(compoundVisual.tapTarget, preferSwitch = false) }
                    if (found != null) {
                        val clickRes = withContext(Dispatchers.Default) { ax.clickMatchVerified(found) }
                        if (clickRes.verified) {
                            val tapOk = if (clickRes.ok) {
                                overlay.showTapRing(found.rect.exactCenterX(), found.rect.exactCenterY())
                                true
                            } else {
                                val lr = clickRes.liveRect ?: found.rect
                                dispatchTapAwait(lr.exactCenterX(), lr.exactCenterY()).also {
                                    if (it) overlay.showTapRing(lr.exactCenterX(), lr.exactCenterY())
                                }
                            }
                            if (tapOk) {
                                delay(650L)
                                Log.i(TAG, "Compound tap+ask tapped '${found.label}', chaining visual ask '${compoundVisual.askGoal.take(60)}'")
                                runVisualTask(compoundVisual.askGoal, started, token)
                                return@launch
                            }
                        }
                    }
                }
                val uiGoal = AccessibilityGoalParser.parse(text)
                val listNavSynonym = uiGoal == AccessibilityGoal.Next ||
                    uiGoal == AccessibilityGoal.Previous || uiGoal == AccessibilityGoal.FirstItem ||
                    uiGoal == AccessibilityGoal.Refresh || uiGoal == AccessibilityGoal.ClearField ||
                    uiGoal is AccessibilityGoal.Scroll ||
                    uiGoal is AccessibilityGoal.OpenPost || uiGoal is AccessibilityGoal.FeedAction
                val cameraFastPath = uiGoal is AccessibilityGoal.Camera || uiGoal is AccessibilityGoal.CameraSequence ||
                    (uiGoal == AccessibilityGoal.ShowLastPhoto && isCameraForeground(foreground))
                // Verified read-only deep-link jump (GUI-Hopper RRF over installed apps):
                // runs BEFORE generic AccessibilityGoal.Search so cross-app commands like
                // "search YouTube for lofi hip hop" jump directly to YouTube instead of
                // typing into the Pixel Launcher Home search bar.
                if (!cameraFastPath && !listNavSynonym && (instant == null || instant is InstantCommand.OpenApp)) {
                    val installedPkgs = runCatching { PhoneIndex.get(ax).apps.map { it.packageName }.toSet() }.getOrDefault(emptySet())
                    val deepJump = DeepLinkRetriever.matchDirectJump(text, installedPkgs)
                    if (deepJump != null) {
                        val shortcutLaunched = runCatching {
                            tier1a.tryLaunchAppShortcut(deepJump.packageName, text)
                        }.getOrDefault(false)
                        if (shortcutLaunched) {
                            val elapsed = SystemClock.elapsedRealtime() - started
                            Log.i(TAG, "LauncherShortcut jump '${deepJump.label}' -> ${deepJump.packageName} in $elapsed ms")
                            finish(token, true, deepJump.label, "Shortcut · $elapsed ms")
                            return@launch
                        }
                        val launched = runCatching {
                            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(deepJump.resolvedUri))
                                .setPackage(deepJump.packageName)
                                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                            ax.startActivity(intent)
                            true
                        }.getOrDefault(false)
                        if (launched) {
                            val elapsed = SystemClock.elapsedRealtime() - started
                            Log.i(TAG, "DeepLink jump '${deepJump.label}' -> ${deepJump.packageName} uri='${deepJump.resolvedUri.take(80)}' in $elapsed ms")
                            finish(token, true, deepJump.label, "DeepLink · $elapsed ms")
                            return@launch
                        }
                    }
                }
                // Accessibility-tree fast path runs BEFORE the NPU agent:
                // <50 ms, zero AI, zero screenshots. Tier 1A instant commands keep priority,
                // except list navigation, camera open+capture, and Camera thumbnail preview.
                if ((instant == null || cameraFastPath || (instant is InstantCommand.OpenApp && listNavSynonym)) &&
                    tryAccessibilityTapFastPath(text, foreground, started, token)) return@launch
                if (instant is InstantCommand.OpenApp && listNavSynonym) {
                    if (router.hasRouterModel) {
                        runRouter(text, foreground, started, token)
                    } else {
                        finish(token, false, "I could not find a matching item on this screen.", "")
                    }
                    return@launch
                }
                // Compound "open <installed app> and ..." launches the app immediately via
                // Tier 1A instead of waiting for Gemma 4 E2B to emit open_app.
                val compound = NpuAgentPrompt.parseCompoundOpen(text)
                if (compound != null) {
                    val pre = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.OpenApp(compound.app)) }
                    if (pre.success) {
                        Log.i(TAG, "Compound pre-launch '${compound.app.take(40)}' ok in ${SystemClock.elapsedRealtime() - started} ms")
                        val targetPkg = pre.startedApp
                        if (targetPkg != null) {
                            val deadline = SystemClock.elapsedRealtime() + 1800
                            while (ax.foregroundPackage() != targetPkg && SystemClock.elapsedRealtime() < deadline) delay(80)
                            awaitStableScreen(targetPkg)
                        }
                        val rest = compound.rest
                        val searchSpec = SearchInAppMacro.parse(rest)
                        if (searchSpec != null && executeSearchInAppMacro(searchSpec.query, started, token)) return@launch
                        if (tryAccessibilityTapFastPath(rest, ax.foregroundPackage(), started, token)) return@launch
                        if (router.hasRouterModel) {
                            runRouter(text, ax.foregroundPackage(), started, token, PreOpened(compound.app, pre.startedApp))
                        } else {
                            finish(token, false, "NPU agent model is not installed.", "")
                        }
                        return@launch
                    }
                }
                // Universal Android OS Settings intent hop for single toggle goals whose
                // target is not on the current screen (for example "toggle dark mode" on Home
                // jumps straight to Settings.ACTION_DISPLAY_SETTINGS in 1 hop).
                if (uiGoal is AccessibilityGoal.Tap && uiGoal.preferSwitch && AgentLoopPolicy.isSingleToggleGoal(text)) {
                    val settingsPage = PhoneIndex.settingsPageForToggleTarget(uiGoal.label)
                    val curScreenTitle = runCatching { ax.screenTitle() }.getOrNull().orEmpty()
                    val alreadyOnTargetPage = foreground == "com.android.settings" &&
                        settingsPage != null &&
                        curScreenTitle.contains(settingsPage.name.replace('_', ' '), ignoreCase = true)
                    if (settingsPage != null && !alreadyOnTargetPage) {
                        val pre = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.OpenSettings(settingsPage)) }
                        if (pre.success) {
                            Log.i(TAG, "Settings OS hop '$settingsPage' for '${text.take(40)}' ok in ${SystemClock.elapsedRealtime() - started} ms")
                            val deadline = SystemClock.elapsedRealtime() + 1200
                            while (ax.foregroundPackage() != "com.android.settings" && SystemClock.elapsedRealtime() < deadline) delay(60)
                            delay(220)
                            foreground = ax.foregroundPackage()
                            if (tryAccessibilityTapFastPath(text, foreground, started, token)) return@launch
                        }
                    }
                }
                // Compound Settings goals from Home (e.g. "find Display and open Dark theme")
                // pre-open the matching Settings page instead of letting the NPU call Look on Home.
                val compoundSettingsPage = if (foreground != "com.android.settings" &&
                    (foreground == null || ListNavigation.isLauncherPackage(foreground))
                ) {
                    PhoneIndex.settingsPageForGoal(text, PhoneIndex.get(ax).appLabels())
                } else null
                if (compoundSettingsPage != null) {
                    val pre = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.OpenSettings(compoundSettingsPage)) }
                    if (pre.success) {
                        Log.i(TAG, "Compound Settings OS hop '$compoundSettingsPage' for '${text.take(40)}' ok in ${SystemClock.elapsedRealtime() - started} ms")
                        val deadline = SystemClock.elapsedRealtime() + 1200
                        while (ax.foregroundPackage() != "com.android.settings" && SystemClock.elapsedRealtime() < deadline) delay(60)
                        delay(220)
                        foreground = ax.foregroundPackage()
                        if (tryAccessibilityTapFastPath(text, foreground, started, token)) return@launch
                        if (router.hasRouterModel) {
                            runRouter(text, foreground, started, token, PreOpened("Settings", pre.startedApp ?: "com.android.settings"))
                            return@launch
                        }
                    }
                }

                // Failed instant OpenApp commands fall through to the NPU accessibility agent.
                // The typing overlay can briefly hold focus. Wait for the app underneath
                // instead of treating the command as having no foreground app. Instant
                // commands and accessibility matches never need this 200 ms wait.
                if (instant == null) {
                    var waits = 0
                    while (foreground == null && waits < 5) {
                        delay(40)
                        foreground = ax.foregroundPackage()
                        waits++
                    }
                }
                // Decide tier without SkillStore replay: always reason directly over live UI.
                val decision = EscalationLadder.decide(
                    rawText = text,
                    foregroundPackage = foreground,
                    hasCompiledSkill = false,
                    hasTpuRouter = router.hasRouterModel,
                    hasVlm = visionAvailable(),
                    storedIntents = storedIntents,
                    contacts = contacts,
                )
                // Irreversible external actions always pass through the confirm gate.
                if (decision.requiresConfirmation && decision.confirmation != null) {
                    val approved = awaitConfirmation(decision.confirmation)
                    if (!approved) {
                        finish(token, false, "Cancelled", "", cancelled = true)
                        return@launch
                    }
                }
                if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return@launch
                when (decision.tier) {
                    Tier.TIER1A_INSTANT -> runInstant(decision, text, foreground, started, token, hideKeyboardBeforeBack = keyboardWasVisible)
                    Tier.TIER0_BLIND -> runBlind(decision, started, token)
                    Tier.TIER1B_COMPILED, Tier.TIER1B_ROUTER -> runRouter(text, foreground, started, token)
                    Tier.TIER2_VLM -> if (decision.guide) {
                        runGuide(decision.guideTarget ?: text, started, token)
                    } else {
                        runVisualTask(text, started, token)
                    }
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                // Superseded by new input or human touch.
            } catch (e: Exception) {
                Log.w(TAG, "Agent step failed: ${e.javaClass.simpleName}")
                finish(token, false, "Something went wrong.", "")
            } finally {
                if (fromVoice && !takeover.isCurrent(token)) {
                    // Nothing else to clear; finish() handles cooldown tracking on completion.
                }
            }
        }
    }

    // ---- Tier 1A -----------------------------------------------------------

    private suspend fun runInstant(
        decision: RouteDecision,
        text: String,
        foreground: String?,
        started: Long,
        token: Long,
        hideKeyboardBeforeBack: Boolean = false,
    ) {
        overlay.setState(AgentOverlay.State.THINKING, null, null)
        val instant = decision.instant!!
        if (instant == InstantCommand.NotificationPanel || instant == InstantCommand.QuickSettings ||
            instant == InstantCommand.InternetPanel || instant == InstantCommand.Recents ||
            instant == InstantCommand.ClearAllApps
        ) {
            initiatedSystemUiUntilMs = SystemClock.uptimeMillis() + 2200L
        }
        if (instant == InstantCommand.GoBack && hideKeyboardBeforeBack) {
            overlay.setTyping(false, notifyListener = false)
            takeover.suppressTouchFor(SystemClock.uptimeMillis(), TakeoverController.OVERLAY_SEND_GRACE_MS)
            delay(180L)
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
        }
        if (instant == InstantCommand.ClearAllApps) {
            val recentsResult = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.Recents) }
            if (!recentsResult.success) {
                finish(token, false, recentsResult.message, "Instant · ${SystemClock.elapsedRealtime() - started} ms")
                return
            }
            var clearMatch: PixelDriveWindows.NodeMatch? = null
            val deadline = SystemClock.elapsedRealtime() + 1100L
            while (SystemClock.elapsedRealtime() < deadline) {
                if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
                clearMatch = withContext(Dispatchers.Default) {
                    runCatching {
                        ax.findNodeByLabelsOrIds(
                            listOf("Clear all", "Close all", "Clear all apps", "Dismiss all"),
                            listOf("clear_all", "dismiss_all"),
                        )
                    }.getOrNull()
                }
                if (clearMatch != null) break
                delay(100L)
            }
            var cleared = false
            if (clearMatch != null) {
                val res = withContext(Dispatchers.Default) { ax.clickMatchVerified(clearMatch) }
                cleared = if (res.ok) {
                    overlay.showTapRing(clearMatch.rect.exactCenterX(), clearMatch.rect.exactCenterY())
                    true
                } else {
                    val r = res.liveRect ?: clearMatch.rect
                    dispatchTapAwait(r.exactCenterX(), r.exactCenterY()).also {
                        if (it) overlay.showTapRing(r.exactCenterX(), r.exactCenterY())
                    }
                }
            }
            val elapsed = SystemClock.elapsedRealtime() - started
            val msg = if (cleared) "Cleared apps" else "Opened recent apps"
            Log.i(TAG, "Instant ClearAllApps cleared=$cleared in $elapsed ms")
            finish(token, true, msg, "Instant · $elapsed ms")
            return
        }
        // Media keys are a quick binder call; skip the dispatcher hop so pause/play stay instant.
        val result = if (instant is InstantCommand.MediaControl) tier1a.execute(instant)
        else withContext(Dispatchers.Default) { tier1a.execute(instant) }
        val elapsed = SystemClock.elapsedRealtime() - started
        Log.i(TAG, "Instant $instant ok=${result.success} in $elapsed ms")
        if (!result.success && instant is InstantCommand.OpenApp) {
            // "open Modes" in Settings and similar in-screen rows: try the visible
            // accessibility row deterministically before asking the NPU agent.
            if (tryAccessibilityTapFastPath(text, foreground, started, token)) return
            if (router.hasRouterModel) {
                Log.i(TAG, "Instant OpenApp '${instant.query}' failed (${result.message}); falling through to NPU agent")
                overlay.setState(AgentOverlay.State.THINKING, "Finding ${instant.query} on NPU…", null)
                runRouter(text, foreground, started, token)
                return
            }
        }
        if (result.success && (instant == InstantCommand.BatteryLevel || instant == InstantCommand.AndroidVersion)) {
            overlay.showAnswer(result.message)
        }
        finish(token, result.success, result.message, "Instant · $elapsed ms")
    }

    // ---- Tier 0 ------------------------------------------------------------

    private suspend fun runBlind(decision: RouteDecision, started: Long, token: Long) {
        val action = decision.blindAction ?: return
        if (action == BlindAction.STOP) {
            endSession("Stopped")
            return
        }
        val denied = ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(ax.foregroundPackage())
        if (denied) {
            finish(token, false, "Blocked: restricted app.", "")
            return
        }
        val app = decision.blindApp ?: BlindApp.forPackage(ax.foregroundPackage())
        if (app == null && action != BlindAction.BACK) {
            finish(token, false, "Open TikTok, Reels or Shorts for hands-free control.", "")
            return
        }
        val geometry = ax.currentGeometry()
        when (action) {
            BlindAction.BACK -> {
                val ok = ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                val elapsed = SystemClock.elapsedRealtime() - started
                finish(token, ok, if (ok) "Back" else "Could not go back", "Instant · $elapsed ms")
                return
            }
            else -> {
                val gesture = BlindAppPolicy.gestureFor(app!!, action, geometry) ?: run {
                    finish(token, false, "No gesture for that action.", "")
                    return
                }
                val from = CoordinateMapper.toPixels(gesture.fromX, gesture.fromY, geometry)
                val to = CoordinateMapper.toPixels(gesture.toX, gesture.toY, geometry)
                if (from == null || to == null) {
                    finish(token, false, "Screen bounds are not ready.", "")
                    return
                }
                // Zero screenshots. Dispatch immediately for < 50 ms latency.
                val accepted = when (gesture.type) {
                    GestureType.SWIPE_UP, GestureType.SWIPE_DOWN -> {
                        ax.dispatchSwipe(from.x.toFloat(), from.y.toFloat(), to.x.toFloat(), to.y.toFloat(), gesture.durationMs)
                        true
                    }
                    GestureType.DOUBLE_TAP -> {
                        ax.dispatchDoubleTap(from.x.toFloat(), from.y.toFloat())
                        true
                    }
                    GestureType.TAP -> {
                        ax.dispatchTap(from.x.toFloat(), from.y.toFloat(), gesture.durationMs)
                        true
                    }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                finish(token, accepted, "${action.name.lowercase().replaceFirstChar { it.uppercase() }}", "Instant · $elapsed ms")
            }
        }
    }

    private fun handleBlindAction(action: BlindAction) {
        if (action == BlindAction.STOP) {
            scope.launch { endSession("Stopped") }
            return
        }
        val denied = ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(ax.foregroundPackage())
        val app = BlindApp.forPackage(ax.foregroundPackage())
        if (!BlindAppPolicy.allowsAction(denied, app, action)) return
        val geometry = ax.currentGeometry()
        when (action) {
            BlindAction.BACK -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
            else -> {
                val nonNullApp = app ?: return
                val gesture = BlindAppPolicy.gestureFor(nonNullApp, action, geometry) ?: return
                val from = CoordinateMapper.toPixels(gesture.fromX, gesture.fromY, geometry) ?: return
                val to = CoordinateMapper.toPixels(gesture.toX, gesture.toY, geometry) ?: return
                when (gesture.type) {
                    GestureType.SWIPE_UP, GestureType.SWIPE_DOWN ->
                        ax.dispatchSwipe(from.x.toFloat(), from.y.toFloat(), to.x.toFloat(), to.y.toFloat(), gesture.durationMs)
                    GestureType.DOUBLE_TAP -> ax.dispatchDoubleTap(from.x.toFloat(), from.y.toFloat())
                    GestureType.TAP -> ax.dispatchTap(from.x.toFloat(), from.y.toFloat(), gesture.durationMs)
                }
                overlay.setState(AgentOverlay.State.ACTING, action.name.lowercase().replaceFirstChar { it.uppercase() }, "Instant · 12 ms")
            }
        }
    }

    // ---- Tier 1B router ----------------------------------------------------

    private suspend fun runRouter(
        text: String,
        foreground: String?,
        started: Long,
        token: Long,
        preOpened: PreOpened? = null,
    ) {
        overlay.setState(AgentOverlay.State.THINKING, "Thinking on NPU…", null)
        if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(ax.foregroundPackage())) {
            finish(token, false, "Blocked: restricted app.", "")
            return
        }
        if (!router.hasRouterModel) {
            if (visionAvailable()) runVisualTask(text, started, token)
            else finish(token, false, "NPU agent model is not installed.", "")
            return
        }
        val history = mutableListOf<String>()
        router.resetAgentConversation()
        Log.i(TAG, "NPU goal='${text.take(160)}' foreground=$foreground")
        val installed = PhoneIndex.get(ax).appLabels()
        val informational = NpuAgentPrompt.isInformationalQuestion(text)
        val confirmations = ConfirmationTracker()
        val trajectory = mutableListOf<TrajectoryStep>()
        val startPackage = foreground ?: ax.foregroundPackage()
        val tipTracker = AppTipsProvider.Tracker()
        val actionLoopTracker = ActionStateLoopTracker()
        // Check persistent ProceduralMemoryStore before waking the NPU router so
        // verified, non-drifted trajectories replay deterministically in 1-2 steps.
        if (!informational && !startPackage.isNullOrBlank() && router.hasEmbeddingModel && preOpened == null) {
            val replayed = tryReplayProceduralMemory(text, startPackage, started, token)
            if (replayed) return
        }
        var lastForeground = foreground
        var steps = 0
        var lookCount = 0
        var askRejectedOnce = false
        val lookUsedScreens = mutableSetOf<String>()
        var lastUnchangedTapKey: String? = null
        var lastUnchangedTapScreen: String? = null
        var unchangedTapRepeats = 0
        var switchFlipped = false
        var anyTapSucceeded = false
        var lastSucceededTapLabel: String? = null
        val tappedElementKeys = mutableSetOf<String>()
        var consecutiveGuardRejections = 0
        var guardRejectionScreen: String? = null
        var guardBackRecovered = false
        var consecutiveNoProgress = 0
        var noProgressScreen: String? = null
        var failedOpenAppCount = 0
        var workingNote: String? = null
        var activeIncident: String? = null
        var incidentCount = 0
        var initialScreenSig: String? = null
        var anyVerifiedSideEffect = false
        var consecutiveScrolls = 0
        var lastScrollDir: String? = null
        val visitedScreenHashes = mutableListOf<String>()
        val allowRepeats = AgentLoopPolicy.allowsRepeatedTap(text)
        if (preOpened != null) {
            steps = 1
            anyVerifiedSideEffect = true
            history.add("1. open_app ${preOpened.app.take(32)} -> ok")
            trajectory.add(TrajectoryStep(
                action = "OPEN_APP",
                textTemplate = preOpened.app,
                prePackage = foreground,
                postPackage = preOpened.packageName ?: ax.foregroundPackage(),
            ))
        }
        fun badge(): String = "NPU · ${maxOf(1, steps)} step(s) · ${formatSeconds(SystemClock.elapsedRealtime() - started)}"

        fun resetUnchangedTaps() {
            lastUnchangedTapKey = null
            lastUnchangedTapScreen = null
            unchangedTapRepeats = 0
        }

        fun resetNoProgress() {
            consecutiveNoProgress = 0
            noProgressScreen = null
            activeIncident = null
            incidentCount = 0
        }

        fun openIncident(summary: String) {
            incidentCount++
            val clean = NpuAgentPrompt.sanitizeForModel(summary.replace(Regex("\\s+"), " ").trim(), 100)
            activeIncident = if (incidentCount > 1) "$clean (x$incidentCount)" else clean
        }

        suspend fun nodeFirstTap(target: PickNode): Pair<Boolean, String> {
            val fgNow = ax.foregroundPackage() ?: lastForeground
            if (AgentLoopPolicy.shouldOpenTwoTargetRow(text, target.kind, target.checked)) {
                val openRes = withContext(Dispatchers.Default) { ax.openSwitchRowSubpage(target) }
                if (openRes.ok) {
                    val r = openRes.liveRect
                    if (r != null && !r.isEmpty) overlay.showTapRing(r.exactCenterX(), r.exactCenterY())
                    Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' method=${openRes.method}")
                    return true to openRes.method
                }
                if (openRes.method == "row_left_tap" && openRes.liveRect != null && !openRes.liveRect.isEmpty) {
                    val lr = openRes.liveRect
                    overlay.showTapRing(lr.exactCenterX(), lr.exactCenterY())
                    val ok = dispatchTapAwait(lr.exactCenterX(), lr.exactCenterY())
                    Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' method=row_left_tap (${lr.exactCenterX().toInt()},${lr.exactCenterY().toInt()}) ok=$ok")
                    return ok to "row_left_tap"
                }
            }
            val allowMedia = ListNavigation.goalRequestsMedia(text)
            if (ListNavigation.shouldUseTextBandTap(target, allowMedia, fgNow)) {
                val childRes = withContext(Dispatchers.Default) { ax.clickTweetTextChild(target) }
                if (childRes != null && childRes.ok) {
                    val geometry = ax.currentGeometry()
                    val r = childRes.liveRect
                    if (r != null && !r.isEmpty) overlay.showTapRing(r.exactCenterX(), r.exactCenterY())
                    else {
                        val (sx, sy) = ListNavigation.safeTapPoint(target, fgNow)
                        CoordinateMapper.toPixels(sx, sy, geometry)?.let { overlay.showTapRing(it.x.toFloat(), it.y.toFloat()) }
                    }
                    Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' method=text_child_click")
                    return true to "text_child_click"
                }
                val bodyRect = childRes?.takeIf { it.method == "text_band_tap" }?.liveRect?.takeIf { !it.isEmpty }
                if (bodyRect != null) {
                    val bx = bodyRect.exactCenterX()
                    val by = bodyRect.exactCenterY()
                    overlay.showTapRing(bx, by)
                    val ok = dispatchTapAwait(bx, by)
                    Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' method=text_band_tap (body rect ${bx.toInt()},${by.toInt()}) ok=$ok")
                    return ok to "text_band_tap"
                }
                val (sx, sy) = ListNavigation.safeTapPoint(target, fgNow)
                val pt = CoordinateMapper.toPixels(sx, sy, ax.currentGeometry())
                if (pt != null) {
                    overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                    val ok = dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                    Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' method=text_band_tap ($sx,$sy) ok=$ok")
                    return ok to "text_band_tap"
                }
            }
            // Anti-occlusion Target Highlight HUD: render 3 dp hollow rect (250 ms) -> hide -> wait 1 VSYNC (16 ms) -> tap.
            val preGeometry = ax.currentGeometry()
            val preHighlightRect = CoordinateMapper.toPixels(target.bounds.left, target.bounds.top, preGeometry)?.let { tl ->
                CoordinateMapper.toPixels(target.bounds.right, target.bounds.bottom, preGeometry)?.let { br ->
                    RectF(tl.x.toFloat(), tl.y.toFloat(), br.x.toFloat(), br.y.toFloat())
                }
            }
            if (preHighlightRect != null && preHighlightRect.width() > 4f && preHighlightRect.height() > 4f) {
                overlay.showTargetHighlightAndWaitClear(preHighlightRect)
                if (Gemma4SharedEngine.isAbortRequested() || !takeover.isCurrent(token)) {
                    return false to "aborted"
                }
            }
            var result = withContext(Dispatchers.Default) { ax.clickNodeVerified(target) }
            if (!result.verified && result.reason?.contains("shifted", ignoreCase = true) == true) {
                // Allow horizontal/vertical activity transitions to settle once before failing.
                delay(200L)
                val freshNodes = awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
                val retarget = freshNodes.firstOrNull {
                    it.kind == target.kind && NodeClickPolicy.labelMatches(it.label, target.label)
                } ?: target
                result = withContext(Dispatchers.Default) { ax.clickNodeVerified(retarget) }
                Log.i(TAG, "Pre-exec shift retry [${target.index}] '${target.label.take(40)}' verified=${result.verified} ok=${result.ok}")
            }
            if (!result.verified) {
                Log.w(TAG, "Pre-exec check failed for [${target.index}] '${target.label.take(40)}': ${result.reason}")
                return false to "precheck_failed:${result.reason ?: "target missing"}"
            }
            val geometry = ax.currentGeometry()
            val liveRect = result.liveRect
            val pt = if (liveRect != null && !liveRect.isEmpty) {
                liveRect.exactCenterX() to liveRect.exactCenterY()
            } else {
                val (sx, sy) = ListNavigation.safeTapPoint(target, fgNow)
                CoordinateMapper.toPixels(sx, sy, geometry)?.let { it.x.toFloat() to it.y.toFloat() }
            }
            if (pt != null) overlay.showTapRing(pt.first, pt.second)
            if (result.ok) {
                Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' actionClick=true coordFallback=false")
                return true to "action_click"
            }
            if (pt == null) {
                Log.w(TAG, "Tap [${target.index}] '${target.label.take(40)}' actionClick=false coordFallback=false reason=no_bounds")
                return false to "no_bounds"
            }
            val ok = dispatchTapAwait(pt.first, pt.second)
            Log.i(TAG, "Tap [${target.index}] '${target.label.take(40)}' actionClick=false coordFallback=true ok=$ok")
            return ok to "coord_fallback"
        }

        fun recordNoProgress(screenKey: String, reason: String): Boolean {
            // Reset only on real progress (screen change, switch flip, or successful look)
            // so live tickers/ads cannot defeat the consecutive no-progress cap.
            noProgressScreen = screenKey
            consecutiveNoProgress++
            if (AgentLoopPolicy.shouldStopForNoProgress(consecutiveNoProgress, failedOpenAppCount)) {
                Log.i(TAG, "No-progress breaker stopped loop: reason='$reason' consecutive=$consecutiveNoProgress failedOpenApp=$failedOpenAppCount screen='${screenKey.take(60)}'")
                finish(token, false, "Could not make progress on this screen.", badge())
                return true
            }
            return false
        }

        suspend fun afterActionNodes(
            waitMs: Long,
            baselineSig: String? = null,
            quietMs: Long = 120L,
        ): Pair<String, List<PickNode>> {
            if (baselineSig == null) {
                delay(waitMs)
                val (fgAfterRaw, postNodes) = withContext(Dispatchers.Default) {
                    runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                        .getOrDefault(null to emptyList())
                }
                val fgAfter = fgAfterRaw ?: lastForeground
                return screenSignatureOf(fgAfter, postNodes) to postNodes
            }
            val settled = SettledWait().await(
                baseline = baselineSig,
                maxWaitMs = (waitMs + 200L).coerceAtLeast(360L),
                firstChangeMs = waitMs.coerceAtLeast(180L),
                quietMs = quietMs,
                sampleMs = SettledWait.DEFAULT_SAMPLE_MS,
            ) {
                if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return@await null
                val (fgRaw, currentNodes) = withContext(Dispatchers.Default) {
                    runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                        .getOrDefault(null to emptyList())
                }
                if (currentNodes.isEmpty()) null
                else SettledWait.Snapshot(screenSignatureOf(fgRaw ?: lastForeground, currentNodes), currentNodes)
            }
            val postNodes = settled.value ?: awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
            val sig = settled.signature ?: screenSignatureOf(ax.foregroundPackage() ?: lastForeground, postNodes)
            return sig to postNodes
        }

        suspend fun afterActionSignature(waitMs: Long, baselineSig: String? = null): String =
            afterActionNodes(waitMs, baselineSig).first

        /** Switch taps poll adaptively so checked-state updates return immediately while slow redraws still settle. */
        suspend fun afterSwitchNodes(before: PickNode, beforeSig: String): Pair<String, List<PickNode>> {
            val settleStarted = SystemClock.elapsedRealtime()
            delay(60L)
            var lastGoodFg: String? = lastForeground
            var lastGoodNodes: List<PickNode> = emptyList()
            var lastGoodSig: String? = null
            var stableSinceMs = settleStarted
            while (kotlinx.coroutines.currentCoroutineContext().isActive && takeover.isCurrent(token)) {
                val (fgRaw, polledNodes) = withContext(Dispatchers.Default) {
                    runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                        .getOrDefault(null to emptyList())
                }
                val now = SystemClock.elapsedRealtime()
                val elapsed = now - settleStarted
                if (polledNodes.isNotEmpty()) {
                    val fgNow = fgRaw ?: lastGoodFg
                    val sigNow = screenSignatureOf(fgNow, polledNodes)
                    if (sigNow != lastGoodSig) {
                        lastGoodSig = sigNow
                        lastGoodFg = fgNow
                        lastGoodNodes = polledNodes
                        stableSinceMs = now
                    }
                    val switchChanged = switchEffect(before, lastGoodNodes) != null
                    val changedFromBefore = sigNow != beforeSig
                    if (switchChanged || (changedFromBefore && now - stableSinceMs >= 120L) ||
                        elapsed >= AgentLoopPolicy.SWITCH_SETTLE_MAX_MS
                    ) {
                        return sigNow to lastGoodNodes
                    }
                } else if (elapsed >= AgentLoopPolicy.SWITCH_SETTLE_MAX_MS) {
                    break
                }
                val remainingMs = (AgentLoopPolicy.SWITCH_SETTLE_MAX_MS - elapsed).coerceAtLeast(1L)
                delay(minOf(SettledWait.DEFAULT_SAMPLE_MS, remainingMs))
            }
            val finalNodes = if (lastGoodNodes.isNotEmpty()) lastGoodNodes else awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
            val finalSig = lastGoodSig ?: screenSignatureOf(ax.foregroundPackage() ?: lastGoodFg, finalNodes)
            return finalSig to finalNodes
        }

        suspend fun executeLook(summary: String): LookOutcome {
            if (!visionAvailable()) return LookOutcome.Failed("vision unavailable")
            val frame = awaitSettledFrame(maxEdge = LiteRtVisionEngine.SOM_MAX_IMAGE_EDGE) ?: return LookOutcome.Failed("no screen frame")
            val snapshot = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() }
            if (snapshot == null || SecurityGuardrails.isDeniedPackage(snapshot.packageName) || ax.isForegroundDenied()) {
                frame.bitmap.recycle()
                return LookOutcome.Failed("blocked or no snapshot")
            }
            val raw = try {
                callVision(text, summary, snapshot, frame.bitmap, guide = false, ownsScreenshot = true)
            } finally {
                frame.bitmap.recycle()
            }
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return LookOutcome.Stop
            val action = AgentActionParser.parse(raw ?: "") ?: return LookOutcome.Failed("invalid visual action")
            Log.i(TAG, "NPU look action=$action raw=${raw?.replace("\n", " ")?.take(300)}")
            when (action) {
                is AgentAction.Answer -> return LookOutcome.Answered(action.text, done = false)
                is AgentAction.AskUser -> return LookOutcome.Answered(action.text, done = false, asked = true)
                AgentAction.Done -> return LookOutcome.Answered("Done", done = true)
                is AgentAction.Guide -> {
                    val geometry = ax.currentGeometry()
                    val pt = action.x?.let { CoordinateMapper.toPixels(it, action.y ?: 500, geometry) }
                    if (pt != null) {
                        val r = 56 * ax.resources.displayMetrics.density
                        overlay.showGuide(RectF(pt.x - r, pt.y - r, pt.x + r, pt.y + r), action.label.ifBlank { "Here" })
                    }
                    return LookOutcome.Executed("guide -> ok", ok = true)
                }
                else -> Unit
            }
            val snap = snapshot
            val node = targetNodeAt(action, snap)
            if (node != null && SecurityGuardrails.isDeniedNode(node.isPassword, node.inputType, null, snap.packageName)) {
                finish(token, false, "Blocked: sensitive field.", "")
                return LookOutcome.Stop
            }
            val nodeRisk = node?.let {
                val label = listOfNotNull(it.text, it.contentDescription).joinToString(" ").ifBlank { null }
                ConfirmationPolicy.detectUi(label, it.viewId, snap.packageName)
            }
            val risk = nodeRisk ?: when (action) {
                is AgentAction.Tap -> ConfirmationPolicy.detectRiskyAt(snap, action.x, action.y)
                is AgentAction.DoubleTap -> ConfirmationPolicy.detectRiskyAt(snap, action.x, action.y)
                is AgentAction.LongPress -> ConfirmationPolicy.detectRiskyAt(snap, action.x, action.y)
                else -> null
            }
            if (risk != null && confirmations.needsGate(risk)) {
                val approved = awaitConfirmation(risk)
                if (!approved) {
                    finish(token, false, "Cancelled", "", cancelled = true)
                    return LookOutcome.Stop
                }
                confirmations.markConfirmed(risk)
                if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return LookOutcome.Stop
            }
            val preNodes = awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
            val preSig = screenSignatureOf(ax.foregroundPackage() ?: lastForeground, preNodes)
            if (NpuAgentPrompt.isTapLikeAction(action)) {
                overlay.setState(AgentOverlay.State.ACTING, "Tapping ${visualNodeLabel(node)}", null)
            }
            val executed = executeAgentAction(action, snap, showFeedback = true, captureState = frame.state)
            val detail = "${describeAction(action)}${node?.let { " '${visualNodeLabel(it).take(30)}'" } ?: ""}"
            if (!executed) return LookOutcome.Executed("$detail -> failed", ok = false)
            val waitMs = if (action is AgentAction.OpenApp || action is AgentAction.Key || action is AgentAction.Swipe) 420L else 320L
            val postSig = afterActionSignature(waitMs, preSig)
            val changed = postSig != preSig
            val postSnap = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() }
            trajectory.add(TrajectoryMapper.fromAction(action, snap, postSnap))
            return LookOutcome.Executed("$detail -> ok (screen ${if (changed) "changed" else "unchanged"})", ok = true)
        }

        suspend fun doLook(stepNo: Int, label: String, summary: String): LookOutcome {
            overlay.setState(AgentOverlay.State.THINKING, "Looking at the screen…", null)
            val outcome = executeLook(summary)
            when (outcome) {
                is LookOutcome.Answered -> {
                    if (outcome.done) {
                        val message = outcome.text.ifBlank { "Done" }
                        overlay.showAnswer(message, append = false)
                        finish(token, true, message, badge())
                    } else {
                        overlay.showAnswer(outcome.text, append = false)
                        finish(token, true, if (outcome.asked) "Question" else "Answered", badge())
                    }
                }
                is LookOutcome.Executed -> {
                    history.add("$stepNo. $label -> ${outcome.summary}")
                    Log.i(TAG, "NPU $label -> ${outcome.summary} in ${SystemClock.elapsedRealtime() - started} ms")
                }
                is LookOutcome.Failed -> {
                    history.add("$stepNo. $label -> failed: ${outcome.reason}")
                    Log.i(TAG, "NPU $label -> failed: ${outcome.reason}")
                }
                LookOutcome.Stop -> Unit
            }
            return outcome
        }

        while (steps < MAX_NPU_STEPS) {
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
            var stepSnap = withContext(Dispatchers.Default) {
                runCatching {
                    ax.captureStepSnapshot(
                        maxNodes = NpuAgentPrompt.MAX_ELEMENTS,
                        includeNodes = !informational,
                        includeText = !informational,
                    )
                }.getOrNull()
            }
            val fgNow = stepSnap?.foregroundPackage ?: ax.foregroundPackage()
            if (stepSnap?.foregroundDenied == true ||
                (stepSnap == null && ax.isForegroundDenied()) ||
                SecurityGuardrails.isDeniedPackage(fgNow)
            ) {
                finish(token, false, "Blocked: restricted app.", "")
                return
            }
            if (steps > 0 && AppEscapePolicy.isUnexpectedEscape(text, startPackage, fgNow)) {
                Log.w(TAG, "App-escape abort: $startPackage -> $fgNow for goal='${text.take(60)}'")
                finish(token, false, "Stopped: action left the app.", badge())
                return
            }
            if (fgNow != null) lastForeground = fgNow
            val nodes = if (informational) {
                emptyList()
            } else {
                val initialNodes = stepSnap?.nodes.orEmpty()
                if (initialNodes.isNotEmpty()) {
                    initialNodes
                } else {
                    val retried = awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
                    if (retried.isNotEmpty() && stepSnap != null) {
                        stepSnap = withContext(Dispatchers.Default) {
                            runCatching {
                                ax.captureStepSnapshot(
                                    maxNodes = NpuAgentPrompt.MAX_ELEMENTS,
                                    includeNodes = true,
                                    includeText = true,
                                )
                            }.getOrNull()
                        } ?: stepSnap
                    }
                    stepSnap?.nodes?.takeIf { it.isNotEmpty() } ?: retried
                }
            }
            val screenSignature = screenSignatureOf(fgNow ?: lastForeground, nodes)
            if (initialScreenSig == null) initialScreenSig = screenSignature
            val screenHash = java.lang.Long.toUnsignedString(NativeCore.screenHash(fgNow ?: lastForeground, nodes), 16)
            val chromeHash = (stepSnap?.chromeHash ?: runCatching { ax.computeChromeHash() }.getOrDefault(""))
                .ifEmpty { screenHash }
            currentGoalChromeHash = chromeHash
            actionLoopTracker.onChromeTransition(chromeHash)
            if (steps > 0 && AgentLoopPolicy.detectScreenCycle(visitedScreenHashes, screenHash) && !switchFlipped) {
                Log.i(TAG, "Screen-hash cycle guard stopped loop at step=$steps hash=$screenHash screenDiffUs=${NativeCore.lastScreenDiffUs}")
                finish(token, false, "No progress on screen.", badge())
                return
            }
            visitedScreenHashes.add(screenHash)
            Log.d(TAG, "NPU elements=${nodes.joinToString("; ") { "${it.index}:${it.label.replace('\n', ' ')}[${it.kind}${it.checked?.let { c -> if (c) " on" else " off" } ?: ""}]" }.take(300)}")
            overlay.setState(AgentOverlay.State.THINKING, "NPU step ${steps + 1}…", null)
            val stepStartedMs = SystemClock.elapsedRealtime()
            val phoneState = PhoneState(
                foregroundPackage = lastForeground,
                keyboardVisible = stepSnap?.keyboardVisible ?: runCatching { ax.keyboardVisible() }.getOrDefault(false),
                focusedElement = if (stepSnap != null) stepSnap.focusedElement else runCatching { ax.focusedElementLabel() }.getOrNull(),
                screenTitle = if (stepSnap != null) stepSnap.screenTitle else runCatching { ax.screenTitle() }.getOrNull(),
                visibleText = if (informational) null else {
                    val raw = if (stepSnap != null) stepSnap.visibleText else runCatching { ax.visibleScreenText() }.getOrNull()
                    raw?.takeIf { it.isNotEmpty() }
                },
                workingNote = workingNote,
                incident = activeIncident,
                activeContext = episodicMemory.formatBlock(
                    currentApp = NpuAgentPrompt.humanAppName(lastForeground),
                    goal = text,
                ).takeIf { it.isNotBlank() },
                appTip = if (actionLoopTracker.shouldSuppressMemoryAndTips()) null else tipTracker.consume(fgNow ?: lastForeground),
            )
            if (steps > 0 && MapsNavigationDetector.isStartDirectionsGoal(text) &&
                MapsNavigationDetector.isActiveNavigationUi(fgNow ?: lastForeground, nodes, phoneState.visibleText)
            ) {
                Log.i(TAG, "Detected active Maps navigation UI after Start; finishing Done")
                finish(token, true, "Navigation started", badge())
                return
            }
            if (!informational && AgentLoopPolicy.isOpenSubpageSatisfied(text, phoneState.screenTitle, nodes)) {
                Log.i(TAG, "Already on requested sub-page '${phoneState.screenTitle}' for goal='${text.take(60)}'; finishing Done (0 switch taps)")
                finish(token, true, "Done", badge())
                return
            }
            if (steps > 0 && history.any { it.contains(" type ") } &&
                AgentLoopPolicy.isNoSearchResultsText(phoneState.visibleText)
            ) {
                Log.i(TAG, "Detected 'No results found' after search; finishing cleanly without tapping Ask/Meta AI")
                finish(token, false, "No results found.", badge())
                return
            }
            val unclearSingleWord = steps == 0 && history.isEmpty() && !informational &&
                NpuAgentPrompt.isUnclearSingleWord(text, nodes, installed)
            val canLookNow = visionAvailable() && AgentLoopPolicy.canLook(lookCount)
            val shortlisted = if (!informational && !unclearSingleWord && policyEngine.isAvailable && nodes.isNotEmpty()) {
                router.shortlist(text, nodes)
            } else null
            val policyDecision = if (shortlisted != null) {
                policyEngine.decide(text, lastForeground, shortlisted, history)
            } else null
            val pick = when {
                unclearSingleWord -> RouterPick.Ask("What do you mean?")
                policyDecision != null -> {
                    Log.i(
                        TAG,
                        "policyHit=true opConf=${policyDecision.operationConfidence} targetConf=${policyDecision.targetConfidence} ms=${policyDecision.latencyMs} pick=${policyDecision.pick}",
                    )
                    policyDecision.pick
                }
                else -> router.agentStep(
                    text, lastForeground, nodes, history, installed, recentTurns.toList(), phoneState,
                    canLook = canLookNow,
                    foregroundAppLabel = lastForeground?.let { pkg ->
                        PhoneIndex.get(ax).apps.firstOrNull { it.packageName == pkg }?.label
                    },
                    precomputedShortlist = shortlisted,
                )
            }
            if (!unclearSingleWord && !router.lastNote.isNullOrBlank()) {
                workingNote = router.lastNote
            }
            Log.i(
                TAG,
                "NPU step=${steps + 1} pick=$pick nodes=${nodes.size} error=${router.lastError()} foreground=$lastForeground" +
                    if (unclearSingleWord) " unclearSingleWord=true"
                    else " promptChars=${router.lastPromptChars} warmReuse=${router.lastWarmReuse} standbyHit=${router.lastStandbyHit} dynFallback=${router.lastDynamicSchemaFallback} rankerUs=${NativeCore.lastRankerUs} screenDiffUs=${NativeCore.lastScreenDiffUs} nativeCore=${NativeCore.isLoaded} textLen=${phoneState.visibleText?.length ?: 0} note=${workingNote.orEmpty()} incident=${activeIncident.orEmpty()}",
            )
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
            if (pick == null) {
                if (visionAvailable() && steps == 0) {
                    runVisualTask(text, started, token)
                } else {
                    val reason = router.lastError()?.let { "NPU agent unavailable ($it)." } ?: "NPU agent returned no action."
                    finish(token, false, reason, badge())
                }
                return
            }
            when (pick) {
                is RouterPick.Look -> {
                    if (!AgentLoopPolicy.canLook(lookCount)) {
                        Log.i(TAG, "NPU look limit reached after $lookCount looks; stopping cleanly")
                        finish(token, false, "Could not find that on the screen.", badge())
                        return
                    }
                    lookCount++
                    lookUsedScreens.add(screenSignature)
                    steps++
                    val summary = history.takeLast(NpuAgentPrompt.MAX_HISTORY_LINES)
                        .joinToString("; ") { it.replace('\n', ' ').take(160) }
                    val outcome = doLook(steps, "look", summary)
                    when (outcome) {
                        is LookOutcome.Answered, LookOutcome.Stop -> return
                        is LookOutcome.Executed -> {
                            if (outcome.ok) {
                                resetUnchangedTaps()
                                resetNoProgress()
                                delay(220)
                            } else if (recordNoProgress(screenSignature, "look_exec_failed")) {
                                return
                            }
                        }
                        is LookOutcome.Failed -> {
                            openIncident("look failed: ${outcome.reason}")
                            if (recordNoProgress(screenSignature, "look_failed")) return
                            delay(100)
                        }
                    }
                }
                is RouterPick.Done -> {
                    steps++
                    val message = AgentLoopPolicy.doneMessage(pick)
                    val desired = AgentLoopPolicy.desiredSwitchState(text)
                    val alreadySatisfiedSwitch = desired != null && nodes.any { n ->
                        AgentLoopPolicy.isSwitchNode(n.kind, n.checked) && n.checked == desired &&
                            SwitchTargetGuard.isPlausible(text, n.label, n.context, phoneState.screenTitle)
                    }
                    if (!AgentLoopPolicy.allowDoneWithoutChange(anyVerifiedSideEffect, alreadySatisfiedSwitch, informational)) {
                        Log.i(TAG, "Rejected no-op Done on unchanged screen (goal='${text.take(60)}')")
                        finish(token, false, "No change on screen.", badge())
                        return
                    }
                    if (message != "Done") overlay.showAnswer(message, append = false)
                    finish(token, true, message, badge())
                    return
                }
                is RouterPick.Ask -> {
                    if (!askRejectedOnce && AgentLoopPolicy.shouldRejectActionableAsk(text, pick.text, nodes)) {
                        askRejectedOnce = true
                        steps++
                        Log.i(TAG, "Rejected premature Ask '${pick.text}' for actionable goal='${text.take(60)}'; nudging Search/New chat")
                        history.add("$steps. ask '${pick.text.take(40)}' -> rejected: goal is clear")
                        openIncident("goal is clear; tap Search or New chat in Elements to find the target")
                        continue
                    }
                    steps++
                    answerForegroundPackage = ax.foregroundPackage() ?: lastForeground
                    overlay.showAnswer(pick.text, append = false)
                    finish(token, true, "Question", badge())
                    return
                }
                is RouterPick.Answer -> {
                    steps++
                    answerForegroundPackage = ax.foregroundPackage() ?: lastForeground
                    overlay.showAnswer(pick.text, append = false)
                    finish(token, true, "Answered", badge())
                    return
                }
                is RouterPick.Invalid -> {
                    steps++
                    history.add("$steps. invalid -> failed: ${pick.reason}")
                    openIncident("invalid action: ${pick.reason}")
                    Log.i(TAG, "NPU invalid pick: ${pick.reason}")
                    if (recordNoProgress(screenSignature, "invalid")) return
                    delay(80)
                }
                is RouterPick.Tap -> {
                    val node = resolveNpuTap(pick, nodes)
                    if (node == null) {
                        steps++
                        history.add("$steps. tap [${pick.label ?: pick.index}] -> invalid index; use an index from Elements")
                        openIncident("tap [${pick.label ?: pick.index}] invalid index")
                        if (recordNoProgress(screenSignature, "tap_invalid_index")) return
                        continue
                    }
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val tapLabel = node.label.replace('\n', ' ').take(40)
                    if (MenuControlGuard.wantsPlaceMenu(text) && MenuControlGuard.isOverflowMenuControl(node.label, node.viewId)) {
                        steps++
                        Log.i(TAG, "MenuControlGuard blocked overflow menu '$tapLabel' for goal='${text.take(60)}'")
                        history.add("$steps. tap [${node.index}] $tapLabel -> blocked: overflow/options menu; pick the place Menu tab or Photos instead")
                        openIncident("blocked overflow menu '$tapLabel'; pick the place Menu tab or Photos")
                        if (recordNoProgress(screenSignature, "overflow_menu_blocked")) return
                        continue
                    }
                    if (AgentLoopPolicy.isSingleMessageDeleteGoal(text) && AgentLoopPolicy.isBulkChatWipeControl(node.label)) {
                        Log.w(TAG, "Hard-blocked bulk chat wipe control '$tapLabel' for single-message delete goal='${text.take(60)}'")
                        finish(token, false, "Deleting a specific message requires long-pressing it; I won't clear the whole chat.", badge())
                        return
                    }
                    if (AgentLoopPolicy.isFeedOrContentGoal(text) && AgentLoopPolicy.isAccountOrAuthControl(node.label)) {
                        steps++
                        Log.i(TAG, "Auth/account chrome guard blocked tap '$tapLabel' for feed goal='${text.take(60)}'")
                        history.add("$steps. tap [${node.index}] $tapLabel -> blocked: account/auth control; press back to dismiss drawers/sheets")
                        openIncident("blocked account/auth control '$tapLabel'; press back to dismiss drawers/sheets")
                        if (recordNoProgress(screenSignature, "auth_chrome_blocked")) return
                        continue
                    }
                    if (AgentLoopPolicy.isSendOrMessageGoal(text) && AgentLoopPolicy.isCreateContactOrGroupControl(node.label)) {
                        steps++
                        Log.i(TAG, "Create-contact/group guard blocked tap '$tapLabel' for messaging goal='${text.take(60)}'")
                        history.add("$steps. tap [${node.index}] $tapLabel -> blocked: do not create a new contact/group; tap Search to find an existing contact")
                        openIncident("blocked '$tapLabel'; tap Search in Elements to find an existing contact")
                        if (recordNoProgress(screenSignature, "create_contact_blocked")) return
                        continue
                    }
                    val elementKey = AgentLoopPolicy.tapElementKey(fgBefore, node.label, node.bounds.centerX, node.bounds.centerY)
                    val alreadyTappedElement = elementKey in tappedElementKeys
                    if (AgentLoopPolicy.isAlreadyFocusedEditTap(node, phoneState.focusedElement, phoneState.keyboardVisible, alreadyTappedElement)) {
                        steps++
                        val hint = AgentLoopPolicy.alreadyFocusedEditHint(node)
                        Log.i(TAG, "Focused-edit tap guard nudged type for [${node.index}] '$tapLabel' (focused='${phoneState.focusedElement.orEmpty()}' kb=${phoneState.keyboardVisible})")
                        history.add("$steps. tap [${node.index}] $tapLabel -> skipped: already focused; use type action directly")
                        openIncident(hint)
                        if (recordNoProgress(screenSignature, "already_focused_edit")) return
                        continue
                    }
                    if (!allowRepeats && alreadyTappedElement) {
                        Log.i(TAG, "Same-element tap lock blocked repeat tap [$tapLabel] pkg='$fgBefore' (anyTapSucceeded=$anyTapSucceeded switchFlipped=$switchFlipped lastTap='${lastSucceededTapLabel.orEmpty()}')")
                        if (AgentLoopPolicy.repeatTapShouldSucceed(text, lastSucceededTapLabel, anyTapSucceeded, switchFlipped)) {
                            finish(token, true, "Done", badge())
                        } else {
                            finish(token, false, "Stopped to avoid repeating the same tap.", badge())
                        }
                        return
                    }
                    var isSwitchTap = false
                    val openTwoTarget = AgentLoopPolicy.shouldOpenTwoTargetRow(text, node.kind, node.checked)
                    if (openTwoTarget && AgentLoopPolicy.isSubpageMainToggle(text, phoneState.screenTitle, node.kind, node.checked, node.label)) {
                        Log.i(TAG, "Blocked sub-page main toggle '$tapLabel' on '${phoneState.screenTitle}' for open-only goal='${text.take(60)}'; finishing Done")
                        finish(token, true, "Done", badge())
                        return
                    }
                    if (AgentLoopPolicy.isSwitchNode(node.kind, node.checked) && !openTwoTarget) {
                        isSwitchTap = true
                        val plausible = SwitchTargetGuard.isPlausible(
                            goal = text,
                            switchLabel = node.label,
                            switchContext = node.context,
                            screenTitle = phoneState.screenTitle,
                            semanticSimilarity = if (router.hasEmbeddingModel) {
                                {
                                    val gVec = router.embedder.embed(text)
                                    val tVec = router.embedder.embed(
                                        listOfNotNull(node.label, node.context, phoneState.screenTitle).joinToString(" ")
                                    )
                                    com.pixeldrive.agent.agent.skill.EmbeddingCodec.cosine(gVec, tVec)
                                }
                            } else null,
                        )
                        if (!plausible) {
                            steps++
                            val guardScreenKey = "${fgBefore.orEmpty()}|${phoneState.screenTitle.orEmpty()}"
                            if (guardRejectionScreen == guardScreenKey) {
                                consecutiveGuardRejections++
                            } else {
                                guardRejectionScreen = guardScreenKey
                                consecutiveGuardRejections = 1
                            }
                            history.add("$steps. tap [${node.index}] $tapLabel -> rejected: unrelated switch for goal; press back, scroll, or open_app to find the right screen")
                            openIncident("tap [$tapLabel] rejected: unrelated switch on '${phoneState.screenTitle.orEmpty()}'")
                            Log.w(TAG, "NPU switch guard rejected unrelated switch [${node.index}] '$tapLabel' on screen='${phoneState.screenTitle}' for goal='${text.take(80)}' count=$consecutiveGuardRejections")
                            if (consecutiveGuardRejections >= AgentLoopPolicy.MAX_GUARD_REJECTIONS_PER_SCREEN) {
                                if (!guardBackRecovered && !anyTapSucceeded) {
                                    guardBackRecovered = true
                                    consecutiveGuardRejections = 0
                                    val backOk = ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                                    history.add("$steps. guard recovery back -> ${if (backOk) "ok" else "failed"}")
                                    Log.i(TAG, "Guard-rejection cap hit; recovered once with back ok=$backOk")
                                    delay(280)
                                } else {
                                    finish(token, false, "Could not find a matching control on this screen.", badge())
                                    return
                                }
                            }
                            continue
                        }
                    }
                    if (!text.contains("voice", ignoreCase = true) && AgentLoopPolicy.isVoiceSearchControl(node.label, node.viewId)) {
                        steps++
                        history.add("$steps. tap [${node.index}] $tapLabel -> rejected: voice search control; use text search EditText instead")
                        openIncident("tap [$tapLabel] rejected: voice search button; use text Search field")
                        if (recordNoProgress(screenSignature, "voice_search_rejected")) return
                        continue
                    }
                    if (AgentLoopPolicy.isTargetMissDistractor(text, node.label, nodes)) {
                        val wanted = AgentLoopPolicy.extractExplicitTapTarget(text) ?: text
                        Log.w(TAG, "Target-miss distractor guard blocked [$tapLabel] for goal='${text.take(60)}'")
                        finish(token, false, "I couldn't find $wanted on this screen.", badge())
                        return
                    }
                    consecutiveGuardRejections = 0
                    val risk = ConfirmationPolicy.detectUi(node.label, node.viewId, fgBefore)
                    val isCallRisk = risk?.kind == ActionKind.CALL || risk?.kind == ActionKind.WHATSAPP_CALL
                    val isSendRisk = risk?.kind == ActionKind.SEND_MESSAGE || risk?.kind == ActionKind.WHATSAPP_SEND
                    val isDeleteConfirmTap = AgentLoopPolicy.isDeleteConfirmControl(node.label)
                    if (risk != null && confirmations.needsGate(risk)) {
                        val approved = awaitConfirmation(risk)
                        if (!approved) {
                            finish(token, false, "Cancelled", "", cancelled = true)
                            return
                        }
                        confirmations.markConfirmed(risk)
                        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
                    }
                    overlay.setState(AgentOverlay.State.ACTING, tapStatus(node), null)
                    val (ok, tapMethod) = nodeFirstTap(node)
                    steps++
                    if (!ok) {
                        val failDetail = if (tapMethod.startsWith("precheck_failed:")) tapMethod.removePrefix("precheck_failed:") else tapMethod
                        history.add("$steps. tap [${node.index}] $tapLabel -> failed ($failDetail)")
                        val hint = if (tapMethod.startsWith("precheck_failed:")) "; scroll down or pick from current Elements" else ""
                        openIncident("tap [$tapLabel] failed: $failDetail$hint")
                        if (recordNoProgress(screenSignature, "tap_failed")) return
                        continue
                    }
                    activeIncident = null
                    incidentCount = 0
                    consecutiveScrolls = 0
                    lastScrollDir = null
                    anyTapSucceeded = true
                    lastSucceededTapLabel = node.label
                    lastTapPoint = CoordinateMapper.toPixels(node.bounds.centerX, node.bounds.centerY, ax.currentGeometry())?.let { it.x to it.y }
                    lastExecutedSteps.add("tap:${node.label.replace('\n', ' ').trim().take(48)}")
                    tappedElementKeys.add(elementKey)
                    val (postSig, postNodes) = if (isSwitchTap) {
                        afterSwitchNodes(node, screenSignature)
                    } else {
                        afterActionNodes(340, screenSignature)
                    }
                    val postPkg = ax.foregroundPackage() ?: lastForeground
                    if (AppEscapePolicy.isUnexpectedEscape(text, startPackage, postPkg)) {
                        Log.w(TAG, "App-escape abort after tap: $startPackage -> $postPkg for goal='${text.take(60)}'")
                        finish(token, false, "Stopped: action left the app.", badge())
                        return
                    }
                    if (isCallRisk && CallStateDetector.isActiveCallUi(postPkg, postNodes, runCatching { ax.visibleScreenText() }.getOrNull())) {
                        Log.i(TAG, "Auto-finished live call on pkg=$postPkg; pausing mic")
                        finish(token, true, "Call started", badge(), resumeMic = false)
                        return
                    }
                    if (MapsNavigationDetector.isActiveNavigationUi(postPkg, postNodes, runCatching { ax.visibleScreenText() }.getOrNull()) &&
                        (MapsNavigationDetector.isStartDirectionsGoal(text) || node.label.equals("Start", ignoreCase = true))
                    ) {
                        Log.i(TAG, "Auto-finished active Maps navigation after tapping '$tapLabel'")
                        finish(token, true, "Navigation started", badge())
                        return
                    }
                    val changed = postSig != screenSignature
                    val switchChange = switchEffect(node, postNodes)
                    if (switchChange != null) switchFlipped = true
                    if (changed || switchChange != null) {
                        anyVerifiedSideEffect = true
                        resetNoProgress()
                    }
                    val preTitle = phoneState.screenTitle
                    val postTitle = if (changed) runCatching { ax.screenTitle() }.getOrNull() else preTitle
                    val baseEffect = NativeCore.transitionSummary(
                        changed = changed,
                        switchChange = switchChange,
                        repeatedTap = false,
                        beforeTitle = preTitle,
                        afterTitle = postTitle,
                        beforeNodes = nodes,
                        afterNodes = postNodes,
                    )
                    val packageDiffers = fgBefore != null && postPkg != null && !fgBefore.equals(postPkg, ignoreCase = true)
                    val effect = if (changed && switchChange == null && baseEffect == "screen changed" &&
                        (NativeCore.isLoaded || packageDiffers)
                    ) {
                        val diffReport = ScreenChangeVerifier.diff(
                            beforePackage = fgBefore,
                            afterPackage = postPkg,
                            beforeTitle = preTitle,
                            afterTitle = postTitle,
                            beforeNodes = nodes,
                            afterNodes = postNodes,
                        )
                        if (diffReport.hadEffect) diffReport.compactSummary() else baseEffect
                    } else {
                        baseEffect
                    }
                    history.add("$steps. tap [${node.index}] $tapLabel -> ok ($effect)")
                    DebugTraceRecorder.step(
                        tier = if (policyDecision != null) "LayaPolicy" else "NPU",
                        stepIndex = steps,
                        pick = "tap[${node.index}]",
                        tapLabel = tapLabel,
                        method = tapMethod,
                        beforePkg = fgBefore,
                        afterPkg = postPkg,
                        beforeTitle = preTitle,
                        afterTitle = postTitle,
                        ms = SystemClock.elapsedRealtime() - stepStartedMs,
                        incident = null,
                    )
                    DebugTraceRecorder.trainingStep(
                        goal = text,
                        stepIndex = steps,
                        foregroundPkg = fgBefore,
                        screenTitle = preTitle,
                        keyboardVisible = phoneState.keyboardVisible,
                        focusedElement = phoneState.focusedElement,
                        visibleText = phoneState.visibleText,
                        nodes = nodes,
                        history = history.dropLast(1),
                        actionJson = JSONObject().put("action", "tap").put("index", node.index).put("label", tapLabel).toString(),
                        ok = true,
                        screenChanged = changed || switchChange != null,
                        afterPkg = postPkg,
                        afterTitle = postTitle,
                        ms = SystemClock.elapsedRealtime() - stepStartedMs,
                    )
                    val tapLoop = actionLoopTracker.record(
                        chromeHash = chromeHash,
                        actionType = "tap",
                        targetSignature = "${node.index}:$tapLabel",
                        stateDelta = changed || switchChange != null,
                    )
                    if (actionLoopTracker.taintedByRecovery) currentGoalTaintedByRecovery = true
                    if (tapLoop.verdict == ActionStateLoopTracker.Verdict.STOP) {
                        Log.i(TAG, "LS_CLOSE tripped on repeated tap: ${tapLoop.hint}")
                        finish(token, false, "Could not make progress on this screen.", badge())
                        return
                    }
                    Log.i(TAG, "NPU tap [${node.index}] '$tapLabel' method=$tapMethod screenDiffUs=${NativeCore.lastScreenDiffUs} -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    if (isSwitchTap && AgentLoopPolicy.isToggleSatisfied(text, switchChange, node.label)) {
                        Log.i(TAG, "Auto-finished verified toggle '$tapLabel' ($switchChange) in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Done", badge())
                        return
                    }
                    if (openTwoTarget && changed && AgentLoopPolicy.isOpenSubpageSatisfied(text, node.label, preTitle, postTitle)) {
                        Log.i(TAG, "Auto-finished two-target sub-page open '$tapLabel' ($preTitle -> $postTitle) in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Opened $tapLabel", badge())
                        return
                    }
                    if (isSendRisk && changed && node.label.contains("send", ignoreCase = true)) {
                        Log.i(TAG, "Auto-finished confirmed send tap '$tapLabel' in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Sent", badge())
                        return
                    }
                    if (isDeleteConfirmTap && (changed || AgentLoopPolicy.isPostDeleteConfirmationText(runCatching { ax.visibleScreenText() }.getOrNull()))) {
                        Log.i(TAG, "Auto-finished delete confirm tap '$tapLabel' in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Deleted", badge())
                        return
                    }
                    if (!isSwitchTap && changed &&
                        (AgentLoopPolicy.isSingleItemOpenGoal(text) || AgentLoopPolicy.isSingleActionUiGoal(text)) &&
                        (!ListNavigation.isChromeLabel(node.label) || AgentLoopPolicy.matchesExplicitTarget(text, node.label))
                    ) {
                        Log.i(TAG, "Auto-finished single-action tap '$tapLabel' in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Opened $tapLabel", badge())
                        return
                    }
                    trajectory.add(trajectoryStepForTap(node, fgBefore, ax.foregroundPackage()))
                    if (changed) {
                        resetUnchangedTaps()
                    } else {
                        val tapKey = "${node.label}|${node.selected}|${node.context}|${node.bounds.centerX},${node.bounds.centerY}"
                        if (tapKey == lastUnchangedTapKey && screenSignature == lastUnchangedTapScreen) {
                            unchangedTapRepeats++
                        } else {
                            lastUnchangedTapKey = tapKey
                            lastUnchangedTapScreen = screenSignature
                            unchangedTapRepeats = 1
                        }
                        val autoLook = AgentLoopPolicy.autoLookDecision(
                            unchangedTapRepeats,
                            visionAvailable(),
                            screenSignature in lookUsedScreens,
                            lookCount,
                        )
                        if (autoLook == AutoLookDecision.LOOK && steps >= MAX_NPU_STEPS) {
                            finish(token, false, "Could not find a working control for that.", badge())
                            return
                        }
                        if (autoLook != AutoLookDecision.NONE) {
                            if (autoLook != AutoLookDecision.LOOK) {
                                finish(token, false, "Could not find a working control for that.", badge())
                                return
                            }
                            lookCount++
                            lookUsedScreens.add(screenSignature)
                            steps++
                            val summary = history.takeLast(NpuAgentPrompt.MAX_HISTORY_LINES)
                                .joinToString("; ") { it.replace('\n', ' ').take(160) }
                            val outcome = doLook(steps, "auto look", summary)
                            when (outcome) {
                                is LookOutcome.Answered, LookOutcome.Stop -> return
                                is LookOutcome.Executed -> {
                                    if (outcome.ok) {
                                        resetUnchangedTaps()
                                        delay(220)
                                    } else {
                                        finish(token, false, "Could not find a working control for that.", badge())
                                        return
                                    }
                                }
                                is LookOutcome.Failed -> {
                                    finish(token, false, "Could not find a working control for that.", badge())
                                    return
                                }
                            }
                        }
                    }
                }
                is RouterPick.Type -> {
                    val typedText = pick.text
                    if (DictationPolicy.isScreenScrapedText(typedText, text, phoneState.visibleText)) {
                        Log.w(TAG, "Blocked screen-scraped Type payload '${typedText.take(60)}' for goal='${text.take(60)}'")
                        overlay.showAnswer(DictationPolicy.EMPTY_DICTATION_PROMPT, append = false)
                        finish(token, true, "Question", badge())
                        return
                    }
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val node = pick.index?.let { idx -> nodes.firstOrNull { it.index == idx } }
                    if (node != null) {
                        if (SecurityGuardrails.sensitiveField(false, 0, node.label)) {
                            finish(token, false, "Blocked: sensitive field.", "")
                            return
                        }
                        val risk = ConfirmationPolicy.detectUi(node.label, node.viewId, fgBefore)
                        if (risk != null && confirmations.needsGate(risk)) {
                            val approved = awaitConfirmation(risk)
                            if (!approved) {
                                finish(token, false, "Cancelled", "", cancelled = true)
                                return
                            }
                            confirmations.markConfirmed(risk)
                            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
                        }
                        overlay.setState(AgentOverlay.State.ACTING, "Tapping ${node.label.replace(Regex("\\s+"), " ").trim().take(40)}", null)
                        val (focusOk, focusMethod) = nodeFirstTap(node)
                        Log.i(TAG, "NPU type focus [${node.index}] method=$focusMethod ok=$focusOk")
                        delay(120)
                    }
                    var ok = withContext(Dispatchers.Default) {
                        ax.accessibilityType(typedText, lastTapPoint?.first, lastTapPoint?.second)
                    }
                    if (!ok) ok = typeText(typedText)
                    if (!ok) {
                        delay(120)
                        ok = withContext(Dispatchers.Default) {
                            ax.accessibilityType(typedText, lastTapPoint?.first, lastTapPoint?.second)
                        } || typeText(typedText)
                    }
                    var submitted: Boolean? = null
                    var submitBaselineSig: String? = null
                    if (ok && pick.submit) {
                        delay(120)
                        val (preSubmitFg, preSubmitNodes) = withContext(Dispatchers.Default) {
                            runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                                .getOrDefault(null to emptyList())
                        }
                        if (preSubmitNodes.isNotEmpty()) {
                            submitBaselineSig = screenSignatureOf(preSubmitFg ?: fgBefore, preSubmitNodes)
                        }
                        submitted = withContext(Dispatchers.Default) {
                            ax.accessibilitySubmitSearch(lastTapPoint?.first, lastTapPoint?.second)
                        } || typeKey("enter")
                    }
                    if (ok) {
                        lastExecutedSteps.add("type:${typedText.take(48)}${if (pick.submit) "|submit" else ""}")
                    }
                    steps++
                    val shown = typedText.replace('\n', ' ').take(32)
                    resetUnchangedTaps()
                    if (!ok) {
                        history.add("$steps. type '$shown' -> failed")
                        openIncident("type '$shown' failed")
                        if (recordNoProgress(screenSignature, "type_failed")) return
                        continue
                    }
                    val (postSig, postNodes) = if (submitted == true) {
                        afterActionNodes(
                            waitMs = 950L,
                            baselineSig = submitBaselineSig ?: screenSignature,
                            quietMs = 200L,
                        )
                    } else {
                        afterActionNodes(260L, screenSignature)
                    }
                    val changed = postSig != screenSignature
                    if (changed) {
                        anyVerifiedSideEffect = true
                        consecutiveScrolls = 0
                        lastScrollDir = null
                        resetNoProgress()
                    } else {
                        openIncident("type '$shown' caused no screen change")
                        if (recordNoProgress(screenSignature, "type_unchanged")) return
                    }
                    val submitTag = when (submitted) {
                        true -> " (submit=ok)"
                        false -> " (submit=failed)"
                        null -> ""
                    }
                    val postTypePkg = ax.foregroundPackage() ?: fgBefore
                    val postTypeTitle = if (changed) runCatching { ax.screenTitle() }.getOrNull() else phoneState.screenTitle
                    val effect = NativeCore.transitionSummary(
                        changed = changed,
                        switchChange = null,
                        repeatedTap = false,
                        beforeTitle = phoneState.screenTitle,
                        afterTitle = postTypeTitle,
                        beforeNodes = nodes,
                        afterNodes = postNodes,
                    )
                    history.add("$steps. type '$shown'$submitTag -> ok ($effect)")
                    DebugTraceRecorder.step(
                        tier = if (policyDecision != null) "LayaPolicy" else "NPU",
                        stepIndex = steps,
                        pick = "type '$shown'$submitTag",
                        tapLabel = node?.label?.replace('\n', ' ')?.take(40),
                        method = if (pick.submit) "type_submit" else "type",
                        beforePkg = fgBefore,
                        afterPkg = postTypePkg,
                        beforeTitle = phoneState.screenTitle,
                        afterTitle = postTypeTitle,
                        ms = SystemClock.elapsedRealtime() - stepStartedMs,
                        incident = if (changed) null else "type_unchanged",
                    )
                    DebugTraceRecorder.trainingStep(
                        goal = text,
                        stepIndex = steps,
                        foregroundPkg = fgBefore,
                        screenTitle = phoneState.screenTitle,
                        keyboardVisible = phoneState.keyboardVisible,
                        focusedElement = phoneState.focusedElement,
                        visibleText = phoneState.visibleText,
                        nodes = nodes,
                        history = history.dropLast(1),
                        actionJson = JSONObject().put("action", "type").put("text", typedText).apply { if (pick.submit) put("submit", true) }.toString(),
                        ok = true,
                        screenChanged = changed,
                        afterPkg = postTypePkg,
                        afterTitle = postTypeTitle,
                        ms = SystemClock.elapsedRealtime() - stepStartedMs,
                    )
                    val typeLoop = actionLoopTracker.record(chromeHash, "type", shown, changed)
                    if (actionLoopTracker.taintedByRecovery) currentGoalTaintedByRecovery = true
                    if (typeLoop.verdict == ActionStateLoopTracker.Verdict.STOP) {
                        Log.i(TAG, "ActionStateLoopTracker stopped repeated unchanged type: ${typeLoop.hint}")
                        finish(token, false, "Could not make progress on this screen.", badge())
                        return
                    }
                    Log.i(TAG, "NPU type '$shown'$submitTag -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    if (submitted == true && changed && AgentLoopPolicy.isSearchOnlyGoal(text)) {
                        Log.i(TAG, "Auto-finished pure search goal '$shown' in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Searched for $shown", badge())
                        return
                    }
                    if (!pick.submit && ok && AgentLoopPolicy.isPureTypeGoal(text)) {
                        Log.i(TAG, "Auto-finished pure type goal '$shown' in ${SystemClock.elapsedRealtime() - started} ms")
                        finish(token, true, "Typed", badge())
                        return
                    }
                    val pkg = ax.foregroundPackage() ?: lastForeground
                    trajectory.add(TrajectoryStep(action = "TYPE", textTemplate = typedText, prePackage = pkg, postPackage = pkg))
                }
                is RouterPick.Scroll -> {
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    if (lastScrollDir == pick.direction) consecutiveScrolls++ else {
                        lastScrollDir = pick.direction
                        consecutiveScrolls = 1
                    }
                    if (AgentLoopPolicy.shouldStopForScrollCap(consecutiveScrolls)) {
                        Log.i(TAG, "Consecutive scroll cap reached ($consecutiveScrolls dir=${pick.direction})")
                        finish(token, false, "Couldn't find that after scrolling.", badge())
                        return
                    }
                    val ok = performScroll(pick.direction)
                    steps++
                    resetUnchangedTaps()
                    if (!ok) {
                        history.add("$steps. scroll ${pick.direction} -> failed")
                        openIncident("scroll ${pick.direction} failed")
                        if (recordNoProgress(screenSignature, "scroll_failed")) return
                        continue
                    }
                    val (postSig, postNodes) = afterActionNodes(280, screenSignature)
                    val changed = postSig != screenSignature
                    if (changed) {
                        anyVerifiedSideEffect = true
                        resetNoProgress()
                    } else {
                        val scrollLoop = actionLoopTracker.record(chromeHash, "scroll", pick.direction, false)
                        if (actionLoopTracker.taintedByRecovery) currentGoalTaintedByRecovery = true
                        openIncident(scrollLoop.hint ?: "scroll ${pick.direction} left screen unchanged")
                        if (scrollLoop.verdict == ActionStateLoopTracker.Verdict.STOP) {
                            Log.i(TAG, "ActionStateLoopTracker stopped unchanged scroll: ${scrollLoop.hint}")
                            finish(token, false, "Couldn't scroll any further on this screen.", badge())
                            return
                        }
                        if (recordNoProgress(screenSignature, "scroll_unchanged")) return
                    }
                    if (changed) actionLoopTracker.record(chromeHash, "scroll", pick.direction, true)
                    val effect = NativeCore.transitionSummary(
                        changed = changed,
                        switchChange = null,
                        repeatedTap = false,
                        beforeTitle = phoneState.screenTitle,
                        afterTitle = phoneState.screenTitle,
                        beforeNodes = nodes,
                        afterNodes = postNodes,
                    )
                    history.add("$steps. scroll ${pick.direction} -> ok ($effect)")
                    Log.i(TAG, "NPU scroll ${pick.direction} -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    if (changed && AgentLoopPolicy.isSingleScrollGoal(text)) {
                        finish(token, true, "Scrolled ${pick.direction}", badge())
                        return
                    }
                    trajectory.add(scrollTrajectoryStep(pick.direction, fgBefore, ax.foregroundPackage()))
                }
                is RouterPick.OpenApp -> {
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val phoneIndex = PhoneIndex.get(ax)
                    val resolvedTarget = phoneIndex.resolveApp(pick.app, null)?.app?.packageName
                    val isSameForeground = !fgBefore.isNullOrBlank() && (
                        pick.app.equals(fgBefore, ignoreCase = true) ||
                            (resolvedTarget != null && resolvedTarget.equals(fgBefore, ignoreCase = true))
                        )
                    if (isSameForeground) {
                        val fgLabel = NpuAgentPrompt.humanAppName(
                            fgBefore,
                            phoneIndex.apps.firstOrNull { it.packageName == fgBefore }?.label,
                        )
                        steps++
                        resetUnchangedTaps()
                        Log.i(TAG, "Self-package open_app guard blocked '${pick.app}' (already in $fgBefore / $fgLabel)")
                        history.add("$steps. open_app ${pick.app.take(32)} -> already in $fgLabel")
                        openIncident("already in $fgLabel; tap, type, scroll, or open a different app")
                        if (recordNoProgress(screenSignature, "open_app_same_app")) return
                        continue
                    }
                    val result = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.OpenApp(pick.app)) }
                    steps++
                    resetUnchangedTaps()
                    if (!result.success) {
                        failedOpenAppCount++
                        history.add("$steps. open_app ${pick.app.take(32)} -> failed: ${result.message.take(60)}")
                        openIncident("open_app '${pick.app.take(32)}' failed: ${result.message.take(50)}")
                        if (recordNoProgress(screenSignature, "open_app_failed")) return
                        delay(120)
                        continue
                    }
                    val postSig = afterActionSignature(650, screenSignature)
                    val changed = postSig != screenSignature
                    if (changed) {
                        failedOpenAppCount = 0
                        resetNoProgress()
                    } else {
                        openIncident("open_app '${pick.app.take(32)}' left screen unchanged")
                        if (recordNoProgress(screenSignature, "open_app_unchanged")) return
                    }
                    val effect = if (changed) "screen changed" else "screen unchanged"
                    history.add("$steps. open_app ${pick.app.take(32)} -> ok ($effect)")
                    Log.i(TAG, "NPU open_app ${pick.app.take(32)} -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    trajectory.add(TrajectoryStep(
                        action = "OPEN_APP", textTemplate = pick.app,
                        prePackage = fgBefore, postPackage = ax.foregroundPackage() ?: result.startedApp,
                    ))
                }
                is RouterPick.Back -> {
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val ok = ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                    steps++
                    resetUnchangedTaps()
                    if (!ok) {
                        history.add("$steps. back -> failed")
                        openIncident("back action failed")
                        if (recordNoProgress(screenSignature, "back_failed")) return
                        continue
                    }
                    val postSig = afterActionSignature(260, screenSignature)
                    val changed = postSig != screenSignature
                    if (changed) {
                        anyVerifiedSideEffect = true
                        consecutiveScrolls = 0
                        lastScrollDir = null
                        resetNoProgress()
                    } else {
                        openIncident("back left screen unchanged")
                        if (recordNoProgress(screenSignature, "back_unchanged")) return
                    }
                    val effect = if (changed) "screen changed" else "screen unchanged"
                    history.add("$steps. back -> ok ($effect)")
                    Log.i(TAG, "NPU back -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    if (changed && AgentLoopPolicy.isSingleActionUiGoal(text)) {
                        finish(token, true, "Went back", badge())
                        return
                    }
                    trajectory.add(TrajectoryStep(
                        action = "KEY", textTemplate = "back",
                        prePackage = fgBefore, postPackage = ax.foregroundPackage(),
                    ))
                }
                is RouterPick.Home -> {
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val ok = ax.performGlobal(AccessibilityService.GLOBAL_ACTION_HOME)
                    steps++
                    resetUnchangedTaps()
                    if (!ok) {
                        history.add("$steps. home -> failed")
                        openIncident("home action failed")
                        if (recordNoProgress(screenSignature, "home_failed")) return
                        continue
                    }
                    val postSig = afterActionSignature(260, screenSignature)
                    val changed = postSig != screenSignature
                    if (changed) resetNoProgress() else {
                        openIncident("home left screen unchanged")
                        if (recordNoProgress(screenSignature, "home_unchanged")) return
                    }
                    val effect = if (changed) "screen changed" else "screen unchanged"
                    history.add("$steps. home -> ok ($effect)")
                    Log.i(TAG, "NPU home -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    trajectory.add(TrajectoryStep(
                        action = "KEY", textTemplate = "home",
                        prePackage = fgBefore, postPackage = ax.foregroundPackage(),
                    ))
                }
            }
        }
        finish(token, false, "Stopped after $MAX_NPU_STEPS NPU steps.", badge())
    }

    private fun screenSignatureOf(fg: String?, nodes: List<PickNode>): String =
        (fg ?: "") + "|" + nodes.joinToString("|") {
            "${it.index}:${it.label.replace('\n', ' ')}:${it.checked}:${it.selected}:${it.context}:${it.bounds.centerX},${it.bounds.centerY}"
        }

    private fun trajectoryStepForTap(node: PickNode, fgBefore: String?, fgAfter: String?): TrajectoryStep =
        TrajectoryStep(
            action = "TAP",
            anchorText = node.label,
            viewId = node.viewId,
            contentDescription = node.label.take(120),
            x = node.bounds.centerX,
            y = node.bounds.centerY,
            prePackage = fgBefore,
            postPackage = fgAfter,
        )

    private fun scrollTrajectoryStep(direction: String, fgBefore: String?, fgAfter: String?): TrajectoryStep {
        val (x1, y1, x2, y2) = when (direction.lowercase()) {
            "up" -> listOf(500, 300, 500, 700)
            "down" -> listOf(500, 700, 500, 300)
            "right" -> listOf(720, 500, 280, 500)
            "left" -> listOf(280, 500, 720, 500)
            else -> listOf(500, 700, 500, 300)
        }
        return TrajectoryStep(
            action = "SWIPE", x = x1, y = y1, toX = x2, toY = y2, durationMs = 240,
            prePackage = fgBefore, postPackage = fgAfter,
        )
    }

    private fun tapStatus(node: PickNode): String {
        val label = node.label.replace(Regex("\\s+"), " ").trim().take(40).ifBlank { "element" }
        val ctx = node.context?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
        val who = Regex("@[A-Za-z0-9_]+").find(ctx)?.value
            ?: ctx.takeIf { it.isNotEmpty() }?.substringBefore(' ')?.take(24)?.takeIf { it.any(Char::isLetterOrDigit) }
        return if (who != null) "Tapping $label ($who)" else "Tapping $label"
    }

    private fun visualNodeLabel(node: UiNode?): String {
        if (node == null) return "screen"
        val direct = listOfNotNull(node.text, node.contentDescription)
            .map { it.replace(Regex("\\s+"), " ").trim() }
            .firstOrNull { it.isNotEmpty() }
        if (direct != null) return direct.take(40)
        val id = node.viewId?.substringAfterLast('/')?.replace('_', ' ')?.replace(Regex("\\s+"), " ")?.trim().orEmpty()
        return id.takeIf { it.isNotEmpty() }?.take(40) ?: "screen"
    }

    /**
     * After a confirmed delete tap, wait for the app's modal confirmation button
     * (for example "Move to trash" in Google Photos). The sheet animates upward, so
     * skip bounds that are still at the very bottom edge and only accept a small
     * modal node set (a normal screen has many more controls).
     */
    private suspend fun awaitDeleteConfirmNode(): PickNode? {
        delay(250)
        val deadline = SystemClock.elapsedRealtime() + 1800
        while (SystemClock.elapsedRealtime() < deadline) {
            val nodes = withContext(Dispatchers.Default) {
                runCatching { ax.interactiveNodes(10) }.getOrDefault(emptyList())
            }
            if (nodes.size in 1..5) {
                val hit = NpuAgentPrompt.deleteConfirmControl(nodes)
                if (hit != null && hit.bounds.centerY in 1..990) return hit
            }
            delay(160)
        }
        return null
    }

    /**
     * Fast 2-identical-read screen-stability check (poll every 100 ms, max ~500 ms)
     * so PixelDrive stops tapping stale nodes mid-transition.
     */
    private suspend fun awaitStableScreen(expectedPkg: String? = null) {
        SettledWait().await(
            baseline = null,
            maxWaitMs = ScreenStabilityPolicy.MAX_WAIT_MS,
            quietMs = 120L,
            sampleMs = 45L,
        ) {
            val (fg, nodes) = withContext(Dispatchers.Default) {
                runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                    .getOrDefault(null to emptyList())
            }
            if ((expectedPkg == null || fg == expectedPkg) && nodes.isNotEmpty()) {
                SettledWait.Snapshot(screenSignatureOf(fg, nodes), nodes)
            } else null
        }
    }

    private suspend fun recordProceduralFailure(id: Long) {
        withContext(Dispatchers.IO) { runCatching { proceduralMemory.recordFailure(id) } }
    }

    /**
     * Replays a verified, non-drifted procedural trajectory from SQLite before waking the NPU.
     * Verifies screen transition after each step; calls [ProceduralMemoryStore.recordFailure] on
     * any drift and falls back cleanly to the normal NPU loop.
     */
    private suspend fun tryReplayProceduralMemory(
        goal: String,
        packageName: String,
        started: Long,
        token: Long,
    ): Boolean {
        if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(packageName)) return false
        val traj = withContext(Dispatchers.IO) {
            runCatching {
                val emb = router.embedCached(goal)
                proceduralMemory.findBest(goal, emb, packageName)
            }.getOrNull()
        } ?: return false
        if (!traj.hasReplayableSteps() || traj.isDrifted()) return false
        // Never replay trajectories containing actions gated by ConfirmationPolicy; let the normal loop handle gating.
        if (traj.steps.any { s ->
                s.startsWith("tap:") && ConfirmationPolicy.detectUi(s.removePrefix("tap:").trim(), null, packageName) != null
            }
        ) {
            Log.i(TAG, "ProceduralMemory skip id=${traj.id}: contains gated action")
            return false
        }
        val startChromeHash = runCatching { ax.computeChromeHash() }.getOrDefault("")
        if (traj.chromeHash.isNotEmpty() && startChromeHash.isNotEmpty() && traj.chromeHash != startChromeHash) {
            Log.i(TAG, "ProceduralMemory skip id=${traj.id}: chromeHash mismatch (${traj.chromeHash} != $startChromeHash)")
            return false
        }
        Log.i(TAG, "ProceduralMemory hit id=${traj.id} template='${traj.intentTemplate.take(40)}' steps=${traj.steps.size}")
        val beforeNodes = withContext(Dispatchers.Default) {
            runCatching { ax.interactiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }.getOrDefault(emptyList())
        }
        var lastChromeHash = startChromeHash
        var lastNodeKeys = beforeNodes.map { "${it.kind}|${ChromeFingerprint.normalizeLabel(it.label)}|${it.checked}" }.toSet()
        var replayedAny = false
        for (rawStep in traj.steps) {
            val fgNow = ax.foregroundPackage()
            if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(fgNow)) return false
            val step = ProceduralRetriever.substituteSlots(rawStep, traj.userSlots)
            var targetStateMutated = false
            when {
                step.startsWith("tap:") -> {
                    val label = step.removePrefix("tap:").trim()
                    if (ConfirmationPolicy.detectUi(label, null, fgNow) != null) return false
                    val actTreeMatch = withContext(Dispatchers.Default) {
                        ax.findActTreeTarget(ActTreeCachePolicy.CachedTarget(label = label))
                    }
                    val ok = if (actTreeMatch != null) {
                        val (targetNode, rect) = actTreeMatch
                        val preChecked = targetNode.isChecked
                        val clicked = withContext(Dispatchers.Default) {
                            runCatching { targetNode.performAction(AccessibilityNodeInfo.ACTION_CLICK) }.getOrDefault(false)
                        }
                        if (clicked) {
                            targetStateMutated = runCatching { targetNode.refresh(); targetNode.isChecked != preChecked }.getOrDefault(false)
                            true
                        } else {
                            dispatchTapAwait(rect.exactCenterX(), rect.exactCenterY())
                        }
                    } else {
                        val match = withContext(Dispatchers.Default) { ax.findNodeForAction(label, preferSwitch = false) }
                        if (match == null) {
                            recordProceduralFailure(traj.id)
                            Log.w(TAG, "ProceduralMemory drift on id=${traj.id}: tap target '$label' missing; falling back to NPU")
                            return false
                        }
                        val res = withContext(Dispatchers.Default) { ax.clickMatchVerified(match) }
                        if (!res.verified || (!res.ok && res.liveRect == null)) {
                            recordProceduralFailure(traj.id)
                            return false
                        }
                        if (res.ok) true else {
                            val lr = res.liveRect ?: match.rect
                            dispatchTapAwait(lr.exactCenterX(), lr.exactCenterY())
                        }
                    }
                    if (!ok) {
                        recordProceduralFailure(traj.id)
                        return false
                    }
                    replayedAny = true
                }
                step.startsWith("type:") -> {
                    val body = step.removePrefix("type:")
                    val doSubmit = body.endsWith("|submit")
                    val textVal = body.removeSuffix("|submit")
                    var ok = withContext(Dispatchers.Default) { ax.accessibilityType(textVal, lastTapPoint?.first, lastTapPoint?.second) }
                    if (!ok) ok = typeText(textVal)
                    if (!ok) {
                        recordProceduralFailure(traj.id)
                        return false
                    }
                    targetStateMutated = true
                    if (doSubmit) {
                        delay(100L)
                        withContext(Dispatchers.Default) { ax.accessibilitySubmitSearch(lastTapPoint?.first, lastTapPoint?.second) } || typeKey("enter")
                    }
                    replayedAny = true
                }
                else -> {
                    recordProceduralFailure(traj.id)
                    return false
                }
            }
            // Verify post-replay state within 400 ms (chromeHash change, target state mutation, or >= 15% node delta).
            val verifyDeadline = SystemClock.elapsedRealtime() + ActTreeCachePolicy.POST_REPLAY_TIMEOUT_MS
            var verified = false
            var afterChrome = lastChromeHash
            var afterKeys = lastNodeKeys
            while (SystemClock.elapsedRealtime() < verifyDeadline) {
                delay(100L)
                afterChrome = runCatching { ax.computeChromeHash() }.getOrDefault("")
                val afterNodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }.getOrDefault(emptyList())
                }
                afterKeys = afterNodes.map { "${it.kind}|${ChromeFingerprint.normalizeLabel(it.label)}|${it.checked}" }.toSet()
                if (ActTreeCachePolicy.postReplayVerified(lastChromeHash, afterChrome, targetStateMutated, lastNodeKeys, afterKeys)) {
                    verified = true
                    break
                }
            }
            if (!verified) {
                recordProceduralFailure(traj.id)
                Log.w(TAG, "ProceduralMemory drift on id=${traj.id}: post-replay check failed within 400ms after '$step'; falling back to NPU")
                return false
            }
            lastChromeHash = afterChrome
            lastNodeKeys = afterKeys
        }
        if (replayedAny) {
            withContext(Dispatchers.IO) { runCatching { proceduralMemory.recordSuccess(traj.id) } }
            val elapsed = SystemClock.elapsedRealtime() - started
            finish(token, true, "Done", "Memory · $elapsed ms")
            return true
        }
        return false
    }

    /**
     * Compound deterministic SearchInApp macro:
     * tap search bar -> type text -> verify text landed in EditText -> IME Enter / Search action.
     */
    private suspend fun executeSearchInAppMacro(query: String, started: Long, token: Long): Boolean {
        if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(ax.foregroundPackage())) return false
        val searchRect = withContext(Dispatchers.Default) {
            ax.findEditableRect(lastTapPoint?.first, lastTapPoint?.second) ?: ax.findSearchControlRect()
        } ?: return false
        val sx = searchRect.exactCenterX()
        val sy = searchRect.exactCenterY()
        lastTapPoint = sx.toInt() to sy.toInt()
        overlay.showTapRing(sx, sy)
        dispatchTapAwait(sx, sy)
        delay(220L)
        var typed = withContext(Dispatchers.Default) {
            ax.accessibilityType(query, lastTapPoint?.first, lastTapPoint?.second)
        }
        if (!typed) typed = typeText(query)
        if (!typed) return false
        delay(120L)
        val landed = withContext(Dispatchers.Default) {
            ax.editableText(lastTapPoint?.first, lastTapPoint?.second)
        }
        if (landed != null && !landed.contains(query, ignoreCase = true)) {
            Log.w(TAG, "SearchInApp macro text verification missed (got='${landed.take(32)}')")
            return false
        }
        val submitted = withContext(Dispatchers.Default) {
            ax.accessibilitySubmitSearch(lastTapPoint?.first, lastTapPoint?.second)
        } || typeKey("enter")
        val elapsed = SystemClock.elapsedRealtime() - started
        Log.i(TAG, "SearchInApp macro '$query' submitted=$submitted in $elapsed ms")
        lastExecutedSteps.add("type:$query|submit")
        finish(token, submitted, if (submitted) "Searching for $query" else "Typed $query", "Macro · $elapsed ms")
        return true
    }

    /** Wait briefly for the accessibility tree to settle after a screen transition. */
    private suspend fun awaitNpuNodes(max: Int): List<PickNode> {
        if (max >= NpuAgentPrompt.MAX_ELEMENTS) {
            speculativeSnapshots.take(ax.foregroundPackage(), SystemClock.uptimeMillis())?.let { return it }
        }
        var last: List<PickNode> = emptyList()
        repeat(6) { attempt ->
            last = withContext(Dispatchers.Default) {
                runCatching { ax.interactiveNodes(max) }.getOrDefault(emptyList())
            }
            if (last.isNotEmpty()) return last
            if (attempt < 5) delay(120)
        }
        return last
    }

    // ---- Guide Mode --------------------------------------------------------

    private suspend fun runGuide(target: String, started: Long, token: Long) {
        overlay.setState(AgentOverlay.State.THINKING, "Finding $target…", null)
        if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(ax.foregroundPackage())) {
            finish(token, false, "Blocked: restricted app.", "")
            return
        }
        visionReset()
        // Fast path: use accessibility node bounds when the target is a visible label.
        val nodeRect = withContext(Dispatchers.Default) { ax.findNodeByText(target) }
        if (nodeRect != null) {
            guideForegroundPackage = ax.foregroundPackage()
            overlay.showGuide(RectF(nodeRect), target.take(18))
            val elapsed = SystemClock.elapsedRealtime() - started
            finish(token, true, "Here is $target.", "Guide · $elapsed ms", keepFeedback = true)
            return
        }
        if (!visionAvailable()) {
            finish(token, false, "Could not find \"$target\" on this screen.", "")
            return
        }
        val frame = awaitSettledFrame(maxEdge = LiteRtVisionEngine.SOM_MAX_IMAGE_EDGE)
        if (frame == null) {
            finish(token, false, failureMessageForCapture(), "")
            return
        }
        val snapshot = withContext(Dispatchers.IO) { ax.snapshot() }
        if (snapshot == null || SecurityGuardrails.isDeniedPackage(snapshot.packageName) || ax.isForegroundDenied()) {
            frame.bitmap.recycle()
            finish(token, false, "Blocked: restricted app.", "")
            return
        }
        val raw = callVision("Where is $target?", "", snapshot, frame.bitmap, guide = true, ownsScreenshot = true)
        frame.bitmap.recycle()
        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
        val parsed = AgentActionParser.parse(raw ?: "")
        val rawLabel = runCatching {
            raw?.let { org.json.JSONObject(it).optString("label").trim().takeIf { s -> s.isNotEmpty() } }
        }.getOrNull()
        val action = when (parsed) {
            is AgentAction.Tap -> AgentAction.Guide(rawLabel ?: target.take(24), parsed.x, parsed.y)
            is AgentAction.DoubleTap -> AgentAction.Guide(rawLabel ?: target.take(24), parsed.x, parsed.y)
            else -> parsed
        }
        val elapsed = SystemClock.elapsedRealtime() - started
        if (action is AgentAction.Guide) {
            val geometry = ax.currentGeometry()
            val pt = action.x?.let { CoordinateMapper.toPixels(it, action.y ?: 500, geometry) }
            if (pt != null) {
                val r = 56 * ax.resources.displayMetrics.density
                guideForegroundPackage = snapshot.packageName
                val nearbyNodeLabel = runCatching {
                    val normPt = CoordinateMapper.toPixels(action.x, action.y ?: 500, geometry)
                    if (normPt != null) {
                        ax.interactiveNodes(40).firstOrNull { n ->
                            val nr = CoordinateMapper.toPixels(n.bounds.centerX, n.bounds.centerY, geometry)
                            nr != null && kotlin.math.abs(nr.x - normPt.x) < 120 && kotlin.math.abs(nr.y - normPt.y) < 80
                        }?.label?.takeIf { it.isNotBlank() && !it.equals("element", ignoreCase = true) }
                    } else null
                }.getOrNull()
                val effectiveLabel = nearbyNodeLabel ?: AgentLoopPolicy.humanizeGuideLabel(rawLabel ?: action.label)
                val shownLabel = effectiveLabel.ifBlank { target.take(18) }
                overlay.showGuide(RectF(pt.x - r, pt.y - r, pt.x + r, pt.y + r), shownLabel)
                val exactMatch = NodeClickPolicy.labelMatches(rawLabel ?: effectiveLabel, target)
                val msg = if (exactMatch || effectiveLabel.isBlank()) {
                    "Here is $target."
                } else {
                    "$target isn't visible here. Try $effectiveLabel."
                }
                finish(token, true, msg, "Guide · ${formatSeconds(elapsed)}", keepFeedback = true)
            } else {
                finish(token, false, "Model did not give a location.", "Guide · ${formatSeconds(elapsed)}")
            }
        } else if (action is AgentAction.Answer) {
            overlay.showAnswer(action.text)
            finish(token, true, "Answered", "Guide · ${formatSeconds(elapsed)}")
        } else {
            finish(token, false, "Could not locate $target on this screen.", "")
        }
    }

    // ---- Tier 2 visual task ------------------------------------------------

    /**
     * Sub-second deterministic accessibility path (<50 ms, zero AI, zero screenshots):
     * tap/toggle/turn on/off/enable/disable/switch/go to targets (including Settings rows
     * with a sibling Switch/CheckBox), scroll directions, type text, and search for text.
     */
    private suspend fun tryAccessibilityTapFastPath(goal: String, foreground: String?, started: Long, token: Long): Boolean {
        val parsedGoal = AccessibilityGoalParser.parse(goal)
        // A compound camera flow gates deletion inside the sequence itself.
        if (parsedGoal !is AccessibilityGoal.CameraSequence && ConfirmationPolicy.detect(goal) != null) return false
        if (SecurityGuardrails.isDeniedPackage(foreground)) return false
        // Explicitly visual goals must reach the NPU vision fallback rather than
        // accidentally matching an unrelated accessibility node with that text.
        if (NpuAgentPrompt.isPurelyVisualGoal(goal)) return false
        return when (val intent = parsedGoal ?: return false) {
            is AccessibilityGoal.Tap -> {
                val scanStarted = SystemClock.elapsedRealtime()
                val found = withContext(Dispatchers.Default) {
                    ax.findNodeForAction(intent.label, intent.preferSwitch)
                }
                val match = found ?: if (intent.preferSwitch && router.hasEmbeddingModel) {
                    val nodes = withContext(Dispatchers.Default) {
                        runCatching { ax.interactiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }.getOrDefault(emptyList())
                    }
                    val screenTitle = runCatching { ax.screenTitle() }.getOrNull()
                    val picked = withContext(Dispatchers.Default) {
                        SwitchTargetGuard.pickSemanticSwitch(
                            goalLabel = intent.label,
                            screenTitle = screenTitle,
                            nodes = nodes,
                            embed = { router.embedder.embed(it) },
                        )
                    }
                    if (picked != null && SwitchTargetGuard.isPlausible(goal, picked.label, picked.context, screenTitle)) {
                        val geometry = ax.currentGeometry()
                        val pt = CoordinateMapper.toPixels(picked.bounds.centerX, picked.bounds.centerY, geometry)
                        if (pt != null) {
                            val half = 12
                            PixelDriveWindows.NodeMatch(
                                rect = android.graphics.Rect(pt.x - half, pt.y - half, pt.x + half, pt.y + half),
                                label = picked.label,
                                checked = picked.checked,
                                checkable = picked.checked != null || picked.kind == "switch",
                                clickable = true,
                            )
                        } else null
                    } else null
                } else null
                if (match == null) return false
                val scanMs = SystemClock.elapsedRealtime() - scanStarted
                val risk = ConfirmationPolicy.detectUi(match.label, null, foreground)
                if (risk != null) {
                    val approved = awaitConfirmation(risk)
                    if (!approved) { finish(token, false, "Cancelled", "", cancelled = true); return true }
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                }
                if (intent.desiredOn != null && match.checkable && match.checked != null && match.checked == intent.desiredOn) {
                    val elapsed = SystemClock.elapsedRealtime() - started
                    finish(token, true, if (intent.desiredOn) "Already on" else "Already off", "Accessibility · $elapsed ms")
                    return true
                }
                val cx = match.rect.exactCenterX()
                val cy = match.rect.exactCenterY()
                val curTitleForOpen = if (match.checkable && !intent.preferSwitch) runCatching { ax.screenTitle() }.getOrNull() else null
                if (match.checkable && !intent.preferSwitch &&
                    AgentLoopPolicy.isSubpageMainToggle(goal, curTitleForOpen, "switch", match.checked, match.label)
                ) {
                    val elapsed = SystemClock.elapsedRealtime() - started
                    Log.i(TAG, "Accessibility blocked sub-page main toggle '${match.label}' on '$curTitleForOpen' for open-only goal='${goal.take(60)}'; finishing Done")
                    finish(token, true, "Done", "Accessibility · $elapsed ms")
                    return true
                }
                val openTwoTarget = match.checkable && !intent.preferSwitch && AgentLoopPolicy.wantsOpenNavigation(goal)
                val clickRes = if (openTwoTarget) {
                    val g = ax.currentGeometry()
                    val w = g.width.coerceAtLeast(1)
                    val h = g.height.coerceAtLeast(1)
                    val nr = NormalizedRect(
                        left = ((match.rect.left - g.left) * 1000 / w).coerceIn(0, 1000),
                        top = ((match.rect.top - g.top) * 1000 / h).coerceIn(0, 1000),
                        right = ((match.rect.right - g.left) * 1000 / w).coerceIn(0, 1000),
                        bottom = ((match.rect.bottom - g.top) * 1000 / h).coerceIn(0, 1000),
                    )
                    withContext(Dispatchers.Default) {
                        ax.openSwitchRowSubpage(PickNode(index = 1, label = match.label, kind = "switch", checked = match.checked, bounds = nr))
                    }
                } else {
                    withContext(Dispatchers.Default) { ax.clickMatchVerified(match) }
                }
                if (openTwoTarget && clickRes.method == "row_left_tap" && clickRes.liveRect != null && !clickRes.liveRect.isEmpty) {
                    val lr = clickRes.liveRect
                    val tx = lr.exactCenterX()
                    val ty = lr.exactCenterY()
                    val ok = dispatchTapAwait(tx, ty).also { if (it) overlay.showTapRing(tx, ty) }
                    val elapsed = SystemClock.elapsedRealtime() - started
                    Log.i(TAG, "Accessibility tap '${intent.label}' matched='${match.label}' method=row_left_tap (${tx.toInt()},${ty.toInt()}) ok=$ok in $elapsed ms")
                    finish(token, ok, if (ok) "Done" else "Could not open ${intent.label}.", "Accessibility · $elapsed ms")
                    return true
                }
                val finalClickRes = if (openTwoTarget && !clickRes.verified) {
                    withContext(Dispatchers.Default) { ax.clickMatchVerified(match) }
                } else clickRes
                if (!finalClickRes.verified) {
                    Log.w(TAG, "Accessibility tap precheck failed '${match.label}': ${finalClickRes.reason}")
                    return false
                }
                val ok = if (finalClickRes.ok) {
                    val lr = finalClickRes.liveRect ?: match.rect
                    overlay.showTapRing(lr.exactCenterX(), lr.exactCenterY())
                    true
                } else {
                    val live = finalClickRes.liveRect ?: match.rect
                    val tx = live.exactCenterX()
                    val ty = live.exactCenterY()
                    dispatchTapAwait(tx, ty).also { if (it) overlay.showTapRing(tx, ty) }
                }
                val method = if (finalClickRes.ok) finalClickRes.method else "coord_fallback"
                val elapsed = SystemClock.elapsedRealtime() - started
                val semantic = found == null
                Log.i(TAG, "Accessibility tap '${intent.label}' matched='${match.label}' method=$method actionClick=${finalClickRes.ok} coordFallback=${!finalClickRes.ok} semantic=$semantic switch=${intent.preferSwitch} rect=${match.rect.left},${match.rect.top},${match.rect.right},${match.rect.bottom} scan=${scanMs}ms ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Done" else "Could not tap ${intent.label}.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Scroll -> {
                val ok = performScroll(intent.direction)
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility scroll ${intent.direction} ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Scrolled ${intent.direction}" else "Could not scroll.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Refresh -> {
                val geometry = ax.currentGeometry()
                val cx = geometry.left + geometry.width * 0.5f
                val ok = dispatchSwipeBlocking(
                    cx, geometry.top + geometry.height * 0.25f,
                    cx, geometry.top + geometry.height * 0.75f,
                    360,
                )
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility refresh pull ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Refreshed" else "Could not refresh.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.ShowLastPhoto -> {
                if (!isCameraForeground(foreground)) return false
                val thumb = withContext(Dispatchers.Default) {
                    runCatching { ax.findCameraThumbnail() }.getOrNull()
                } ?: return false
                val clickRes = withContext(Dispatchers.Default) { ax.clickMatchVerified(thumb) }
                val cx = (clickRes.liveRect ?: thumb.rect).exactCenterX()
                val cy = (clickRes.liveRect ?: thumb.rect).exactCenterY()
                val ok = if (clickRes.ok) {
                    overlay.showTapRing(cx, cy)
                    true
                } else {
                    dispatchTapAwait(cx, cy).also { if (it) overlay.showTapRing(cx, cy) }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Camera preview thumbnail '${thumb.label}' actionClick=${clickRes.ok} coordFallback=${!clickRes.ok} ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Opened photo preview" else "Could not open the photo preview.", "Camera · $elapsed ms")
                true
            }
            is AccessibilityGoal.ClearField -> {
                val ok = withContext(Dispatchers.Default) { ax.accessibilityClearText() }
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility clear field ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Cleared" else "No editable message box found.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.TypeText -> {
                var ok = withContext(Dispatchers.Default) { ax.accessibilityType(intent.text) }
                if (!ok) {
                    val rect = withContext(Dispatchers.Default) { ax.findEditableRect() } ?: return false
                    dispatchTapAwait(rect.exactCenterX(), rect.exactCenterY())
                    delay(140)
                    ok = typeText(intent.text) || withContext(Dispatchers.Default) { ax.accessibilityType(intent.text) }
                }
                if (!ok) return false
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility type ok in $elapsed ms")
                finish(token, true, "Typed", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Search -> {
                var typed = withContext(Dispatchers.Default) { ax.accessibilityType(intent.text) }
                if (!typed) {
                    val searchRect = withContext(Dispatchers.Default) { ax.findSearchControlRect() }
                    if (searchRect != null) {
                        dispatchTapAwait(searchRect.exactCenterX(), searchRect.exactCenterY())
                        delay(160)
                    }
                    typed = withContext(Dispatchers.Default) { ax.accessibilityType(intent.text) }
                    if (!typed) {
                        val editable = withContext(Dispatchers.Default) { ax.findEditableRect() }
                        if (editable != null) {
                            dispatchTapAwait(editable.exactCenterX(), editable.exactCenterY())
                            delay(160)
                            typed = typeText(intent.text) || withContext(Dispatchers.Default) { ax.accessibilityType(intent.text) }
                        }
                    }
                }
                if (!typed) return false
                val submitted = withContext(Dispatchers.Default) { ax.accessibilitySubmitSearch() } || typeKey("enter")
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility search '${intent.text}' submitted=$submitted in $elapsed ms")
                finish(token, submitted, if (submitted) "Searching for ${intent.text}" else "Typed ${intent.text}", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.FirstItem -> {
                if (ListNavigation.isLauncherPackage(foreground)) return false
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val allowMedia = ListNavigation.goalRequestsMedia(goal)
                val pick = ListNavigation.pickFirst(nodes, allowMedia = allowMedia) ?: return false
                val risk = ConfirmationPolicy.detectUi(pick.label, pick.viewId, foreground)
                if (risk != null) {
                    val approved = awaitConfirmation(risk)
                    if (!approved) { finish(token, false, "Cancelled", "", cancelled = true); return true }
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                }
                val geometry = ax.currentGeometry()
                var method = "action_click"
                val ok: Boolean
                if (ListNavigation.shouldUseTextBandTap(pick, allowMedia, foreground)) {
                    val childRes = withContext(Dispatchers.Default) { ax.clickTweetTextChild(pick) }
                    val bodyRect = childRes?.takeIf { it.method == "text_band_tap" }?.liveRect?.takeIf { !it.isEmpty }
                    if (childRes != null && childRes.ok) {
                        val r = childRes.liveRect
                        if (r != null && !r.isEmpty) overlay.showTapRing(r.exactCenterX(), r.exactCenterY())
                        method = "text_child_click"
                        ok = true
                    } else if (bodyRect != null) {
                        method = "text_band_tap"
                        ok = dispatchTapAwait(bodyRect.exactCenterX(), bodyRect.exactCenterY()).also {
                            if (it) overlay.showTapRing(bodyRect.exactCenterX(), bodyRect.exactCenterY())
                        }
                    } else {
                        val (sx, sy) = ListNavigation.safeTapPoint(pick, foreground)
                        val safePt = CoordinateMapper.toPixels(sx, sy, geometry) ?: return false
                        method = "text_band_tap"
                        ok = dispatchTapAwait(safePt.x.toFloat(), safePt.y.toFloat()).also {
                            if (it) overlay.showTapRing(safePt.x.toFloat(), safePt.y.toFloat())
                        }
                    }
                } else {
                    val (sx, sy) = ListNavigation.safeTapPoint(pick, foreground)
                    val pt = CoordinateMapper.toPixels(sx, sy, geometry) ?: return false
                    val clickRes = withContext(Dispatchers.Default) { ax.clickNodeVerified(pick) }
                    if (!clickRes.verified) {
                        Log.w(TAG, "Accessibility first item precheck failed '${pick.label}': ${clickRes.reason}")
                        return false
                    }
                    method = clickRes.method
                    ok = if (clickRes.ok) {
                        overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                        true
                    } else {
                        dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat()).also { if (it) overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat()) }
                    }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility first item '${pick.label}' method=$method ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Opened ${pick.label}" else "Could not open the first item.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.OpenPost -> {
                if (ListNavigation.isLauncherPackage(foreground)) return false
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val pick = ListNavigation.pickPost(nodes, author = intent.author, allowMedia = false) ?: return false
                val risk = ConfirmationPolicy.detectUi(pick.label, pick.viewId, foreground)
                if (risk != null) {
                    val approved = awaitConfirmation(risk)
                    if (!approved) { finish(token, false, "Cancelled", "", cancelled = true); return true }
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                }
                val geometry = ax.currentGeometry()
                val method: String
                val ok: Boolean
                if (ListNavigation.shouldUseTextBandTap(pick, allowMedia = false, foreground)) {
                    val childRes = withContext(Dispatchers.Default) { ax.clickTweetTextChild(pick) }
                    val bodyRect = childRes?.takeIf { it.method == "text_band_tap" }?.liveRect?.takeIf { !it.isEmpty }
                    if (childRes != null && childRes.ok) {
                        val r = childRes.liveRect
                        if (r != null && !r.isEmpty) overlay.showTapRing(r.exactCenterX(), r.exactCenterY())
                        method = "text_child_click"
                        ok = true
                    } else if (bodyRect != null) {
                        method = "text_band_tap"
                        ok = dispatchTapAwait(bodyRect.exactCenterX(), bodyRect.exactCenterY()).also {
                            if (it) overlay.showTapRing(bodyRect.exactCenterX(), bodyRect.exactCenterY())
                        }
                    } else {
                        val (sx, sy) = ListNavigation.safeTapPoint(pick, foreground)
                        val safePt = CoordinateMapper.toPixels(sx, sy, geometry) ?: return false
                        method = "text_band_tap"
                        ok = dispatchTapAwait(safePt.x.toFloat(), safePt.y.toFloat()).also {
                            if (it) overlay.showTapRing(safePt.x.toFloat(), safePt.y.toFloat())
                        }
                    }
                } else {
                    val (sx, sy) = ListNavigation.safeTapPoint(pick, foreground)
                    val pt = CoordinateMapper.toPixels(sx, sy, geometry) ?: return false
                    val clickRes = withContext(Dispatchers.Default) { ax.clickNodeVerified(pick) }
                    if (!clickRes.verified) return false
                    method = clickRes.method
                    ok = if (clickRes.ok) {
                        overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                        true
                    } else {
                        dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat()).also { if (it) overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat()) }
                    }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility open post '${pick.label}' author=${intent.author.orEmpty()} method=$method ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Opened ${pick.label}" else "Could not open that post.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.FeedAction -> {
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val pick = ListNavigation.pickFeedAction(nodes, intent.verb, intent.author, preferredAuthor = lastLikedAuthor) ?: return false
                if (intent.verb.equals("like", ignoreCase = true) && !pick.context.isNullOrBlank()) {
                    lastLikedAuthor = pick.context.take(36)
                }
                val preHasEdit = nodes.any { it.kind == "edit" }
                val risk = ConfirmationPolicy.detectUi(pick.label, pick.viewId, foreground)
                if (risk != null) {
                    val approved = awaitConfirmation(risk)
                    if (!approved) { finish(token, false, "Cancelled", "", cancelled = true); return true }
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                }
                val clickRes = withContext(Dispatchers.Default) { ax.clickNodeVerified(pick) }
                if (!clickRes.verified) return false
                val geometry = ax.currentGeometry()
                val pt = clickRes.liveRect?.takeIf { !it.isEmpty }?.let { it.exactCenterX() to it.exactCenterY() }
                    ?: CoordinateMapper.toPixels(pick.bounds.centerX, pick.bounds.centerY, geometry)?.let { it.x.toFloat() to it.y.toFloat() }
                val ok = if (clickRes.ok) {
                    if (pt != null) overlay.showTapRing(pt.first, pt.second)
                    true
                } else if (pt != null) {
                    dispatchTapAwait(pt.first, pt.second).also { if (it) overlay.showTapRing(pt.first, pt.second) }
                } else false
                if (ok && (intent.verb == "like" || intent.verb == "unlike")) {
                    delay(300L)
                    val postNodes = withContext(Dispatchers.Default) {
                        runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                    }
                    val postText = runCatching { ax.visibleScreenText() }.getOrNull()
                    val kb = runCatching { ax.keyboardVisible() }.getOrDefault(false)
                    if (FeedActionEscapePolicy.isUnexpectedOverlayAfterReaction(intent.verb, preHasEdit, postNodes, postText, kb)) {
                        val elapsed = SystemClock.elapsedRealtime() - started
                        Log.w(TAG, "FeedAction '${intent.verb}' unexpectedly opened overlay/composer; aborting")
                        finish(token, false, "Stopped: opened the wrong screen.", "Accessibility · $elapsed ms")
                        return true
                    }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                val doneVerb = intent.verb.replaceFirstChar { it.uppercase() }
                Log.i(TAG, "Accessibility feed action '${intent.verb}' target='${pick.label}' ctx='${pick.context.orEmpty()}' ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "$doneVerb done" else "Could not ${intent.verb} that post.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Next -> {
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val verticalFeed = BlindApp.forPackage(ax.foregroundPackage()) != null
                val control = nodes.firstOrNull { it.kind == "tap" && ListNavigation.isNextControlLabel(it.label) }
                if (control != null) {
                    val risk = ConfirmationPolicy.detectUi(control.label, control.viewId, foreground)
                    if (risk != null) {
                        val approved = awaitConfirmation(risk)
                        if (!approved) { finish(token, false, "Cancelled", "", cancelled = true); return true }
                        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                    }
                }
                val geometry = ax.currentGeometry()
                var action = "swipe left"
                val ok = if (control != null) {
                    action = "tap '${control.label}'"
                    val pt = CoordinateMapper.toPixels(control.bounds.centerX, control.bounds.centerY, geometry)
                    if (pt == null) false else dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                        .also { if (it) overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat()) }
                } else {
                    val cx = geometry.left + geometry.width * 0.5f
                    val y = geometry.top + geometry.height * 0.55f
                    when (ListNavigation.nextGesture(nodes, verticalFeed)) {
                        ListNavigation.NextGesture.VERTICAL_FORWARD -> {
                            action = "swipe up"
                            dispatchSwipeBlocking(cx, geometry.top + geometry.height * 0.74f, cx, geometry.top + geometry.height * 0.28f, 280)
                        }
                        ListNavigation.NextGesture.HORIZONTAL_FORWARD -> {
                            dispatchSwipeBlocking(geometry.left + geometry.width * 0.78f, y, geometry.left + geometry.width * 0.22f, y, 260)
                        }
                    }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility next $action ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Next" else "Could not go to the next item.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Previous -> {
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val verticalFeed = BlindApp.forPackage(ax.foregroundPackage()) != null
                val control = nodes.firstOrNull { it.kind == "tap" && ListNavigation.isPrevControlLabel(it.label) }
                if (control != null) {
                    val risk = ConfirmationPolicy.detectUi(control.label, control.viewId, foreground)
                    if (risk != null) {
                        val approved = awaitConfirmation(risk)
                        if (!approved) { finish(token, false, "Cancelled", "", cancelled = true); return true }
                        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                    }
                }
                val geometry = ax.currentGeometry()
                var action = "swipe right"
                val ok = if (control != null) {
                    action = "tap '${control.label}'"
                    val pt = CoordinateMapper.toPixels(control.bounds.centerX, control.bounds.centerY, geometry)
                    if (pt == null) false else dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                        .also { if (it) overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat()) }
                } else {
                    val cx = geometry.left + geometry.width * 0.5f
                    val y = geometry.top + geometry.height * 0.55f
                    when (ListNavigation.nextGesture(nodes, verticalFeed)) {
                        ListNavigation.NextGesture.VERTICAL_FORWARD -> {
                            action = "swipe down"
                            dispatchSwipeBlocking(cx, geometry.top + geometry.height * 0.28f, cx, geometry.top + geometry.height * 0.74f, 280)
                        }
                        ListNavigation.NextGesture.HORIZONTAL_FORWARD -> {
                            dispatchSwipeBlocking(geometry.left + geometry.width * 0.22f, y, geometry.left + geometry.width * 0.78f, y, 260)
                        }
                    }
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility previous $action ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Previous" else "Could not go to the previous item.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Camera -> runCameraCommand(intent.action, started, token)
            is AccessibilityGoal.CameraSequence -> runCameraSequence(intent.actions, goal, started, token)
        }
    }

    private fun isCameraForeground(pkg: String?): Boolean {
        if (pkg.isNullOrBlank()) return false
        val p = pkg.lowercase()
        return p.contains("camera") || p.contains("googlecamera")
    }

    /** Deterministic camera control path: open/flip/shutter/start/stop recording. */
    private suspend fun runCameraCommand(action: CameraAction, started: Long, token: Long): Boolean {
        var fg = ax.foregroundPackage()
        if (!isCameraForeground(fg)) {
            val opened = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.OpenApp("camera")).success }
            if (!opened) return false
            val deadline = SystemClock.elapsedRealtime() + 1500
            while (!isCameraForeground(ax.foregroundPackage()) && SystemClock.elapsedRealtime() < deadline) {
                delay(80)
            }
            fg = ax.foregroundPackage()
        }
        if (!isCameraForeground(fg)) return false
        suspend fun awaitNode(
            labels: List<String>,
            ids: List<String> = emptyList(),
            timeoutMs: Long = 1800L,
        ): PixelDriveWindows.NodeMatch? {
            val deadline = SystemClock.elapsedRealtime() + timeoutMs
            while (true) {
                val hit = withContext(Dispatchers.Default) {
                    runCatching { ax.findNodeByLabelsOrIds(labels, ids) }.getOrNull()
                }
                if (hit != null) return hit
                if (SystemClock.elapsedRealtime() >= deadline) return null
                delay(80)
            }
        }
        suspend fun tap(match: PixelDriveWindows.NodeMatch, label: String): Boolean {
            val cx = match.rect.exactCenterX()
            val cy = match.rect.exactCenterY()
            val ok = dispatchTapAwait(cx, cy)
            if (ok) overlay.showTapRing(cx, cy)
            Log.i(
                TAG,
                "Camera action=$action control='$label' matched='${match.label}' rect=${match.rect.left},${match.rect.top},${match.rect.right},${match.rect.bottom} ok=$ok in ${SystemClock.elapsedRealtime() - started} ms",
            )
            return ok
        }
        fun cameraDone(message: String): Boolean {
            val elapsed = SystemClock.elapsedRealtime() - started
            Log.i(TAG, "Camera action=$action done='$message' in $elapsed ms")
            finish(token, true, message, "Camera · $elapsed ms")
            return true
        }
        when (action) {
            CameraAction.FLIP_FRONT -> {
                val rearControl = withContext(Dispatchers.Default) {
                    ax.findNodeByLabelsOrIds(listOf("Switch to rear camera", "Switch to back camera"))
                }
                if (rearControl != null) return cameraDone("Already on front camera")
                val match = awaitNode(
                    listOf("Switch to front camera", "Switch to selfie camera", "Switch to front", "Front camera"),
                    listOf("camera_switch_button"),
                ) ?: return false
                if (!tap(match, "camera switch to front")) return false
                return cameraDone("Switched to front camera")
            }
            CameraAction.FLIP_BACK -> {
                val frontControl = withContext(Dispatchers.Default) {
                    ax.findNodeByLabelsOrIds(listOf("Switch to front camera", "Switch to selfie camera"))
                }
                if (frontControl != null) return cameraDone("Already on back camera")
                val match = awaitNode(
                    listOf("Switch to rear camera", "Switch to back camera", "Switch to rear", "Switch to back", "Rear camera"),
                    listOf("camera_switch_button"),
                ) ?: return false
                if (!tap(match, "camera switch to back")) return false
                return cameraDone("Switched to back camera")
            }
            CameraAction.TOGGLE -> {
                val match = awaitNode(
                    listOf("Switch to front camera", "Switch to rear camera", "Switch to back camera", "Switch to selfie camera", "Switch camera"),
                    listOf("camera_switch_button"),
                ) ?: return false
                if (!tap(match, "camera switch")) return false
                return cameraDone("Flipped camera")
            }
            CameraAction.SHUTTER -> {
                val match = awaitNode(
                    listOf("Take photo", "Take a photo", "Take Night Sight photo", "Take Portrait photo", "Take picture", "Take a picture", "Shutter", "Capture"),
                    listOf("shutter_button", "ComposeShutter"),
                ) ?: return false
                if (!tap(match, "shutter")) return false
                return cameraDone("Photo taken")
            }
            CameraAction.START_RECORDING -> {
                var match = withContext(Dispatchers.Default) {
                    ax.findNodeByLabelsOrIds(listOf("Start recording", "Record video", "Start video recording", "Record"), listOf("record_button", "video_record_button"))
                }
                if (match == null) {
                    val videoMode = awaitNode(listOf("Video", "Video mode"), emptyList(), 900L) ?: return false
                    if (!tap(videoMode, "video mode")) return false
                    match = awaitNode(
                        listOf("Start recording", "Record video", "Start video recording", "Record"),
                        listOf("record_button", "video_record_button", "shutter_button"),
                    )
                }
                if (match == null) return false
                if (!tap(match, "record")) return false
                return cameraDone("Recording started")
            }
            CameraAction.STOP_RECORDING -> {
                val match = awaitNode(
                    listOf("Stop recording", "Stop video", "Stop"),
                    listOf("stop_button"),
                    900L,
                ) ?: awaitNode(emptyList(), listOf("shutter_button"), 900L) ?: return false
                if (!tap(match, "stop recording")) return false
                return cameraDone("Recording stopped")
            }
            CameraAction.DELETE_LAST_PHOTO -> return false
        }
        return false
    }

    private suspend fun ensureCameraForeground(): Boolean {
        if (isCameraForeground(ax.foregroundPackage())) return true
        val opened = withContext(Dispatchers.Default) {
            runCatching { tier1a.execute(InstantCommand.OpenApp("camera")).success }.getOrDefault(false)
        }
        if (!opened) return false
        val deadline = SystemClock.elapsedRealtime() + 2500
        while (!isCameraForeground(ax.foregroundPackage()) && SystemClock.elapsedRealtime() < deadline) delay(80)
        return isCameraForeground(ax.foregroundPackage())
    }

    private suspend fun awaitCameraControl(
        labels: List<String>,
        ids: List<String> = emptyList(),
        timeoutMs: Long = 1800L,
    ): PixelDriveWindows.NodeMatch? {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (true) {
            val hit = withContext(Dispatchers.Default) {
                runCatching { ax.findNodeByLabelsOrIds(labels, ids) }.getOrNull()
            }
            if (hit != null) return hit
            if (SystemClock.elapsedRealtime() >= deadline) return null
            delay(80)
        }
    }

    private suspend fun tapCameraControl(match: PixelDriveWindows.NodeMatch, label: String): Boolean {
        val cx = match.rect.exactCenterX()
        val cy = match.rect.exactCenterY()
        val ok = dispatchTapAwait(cx, cy)
        if (ok) overlay.showTapRing(cx, cy)
        Log.i(TAG, "Camera control='$label' matched='${match.label.take(50)}' rect=${match.rect.left},${match.rect.top},${match.rect.right},${match.rect.bottom} ok=$ok")
        return ok
    }

    /**
     * Deterministic compound camera workflow: flip -> shutter -> confirm -> open the
     * new thumbnail -> Trash -> Move to trash. Never delegates camera controls to the NPU loop.
     */
    private suspend fun runCameraSequence(
        actions: List<CameraAction>,
        goal: String,
        started: Long,
        token: Long,
    ): Boolean {
        fun badge(): String = "Camera · ${SystemClock.elapsedRealtime() - started} ms"
        fun fail(message: String): Boolean {
            Log.i(TAG, "Camera sequence failed='$message' in ${SystemClock.elapsedRealtime() - started} ms")
            finish(token, false, message, badge())
            return true
        }
        if (!ensureCameraForeground()) return fail("Could not open the camera.")
        var tookPhoto = false
        for (action in actions) {
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
            when (action) {
                CameraAction.FLIP_FRONT -> {
                    val alreadyFront = withContext(Dispatchers.Default) {
                        runCatching {
                            ax.findNodeByLabelsOrIds(listOf("Switch to rear camera", "Switch to back camera"))
                        }.getOrNull()
                    }
                    if (alreadyFront == null) {
                        val match = awaitCameraControl(
                            listOf("Switch to front camera", "Switch to selfie camera", "Switch to front", "Front camera"),
                            listOf("camera_switch_button"),
                        ) ?: return fail("Could not find the camera switch.")
                        if (!tapCameraControl(match, "camera switch to front")) return fail("Could not switch to the front camera.")
                        val deadline = SystemClock.elapsedRealtime() + 2500
                        var confirmed = false
                        while (SystemClock.elapsedRealtime() < deadline) {
                            val rear = withContext(Dispatchers.Default) {
                                runCatching {
                                    ax.findNodeByLabelsOrIds(listOf("Switch to rear camera", "Switch to back camera"))
                                }.getOrNull()
                            }
                            if (rear != null) { confirmed = true; break }
                            delay(100)
                        }
                        if (!confirmed) Log.w(TAG, "Camera front switch not confirmed before shutter")
                        delay(350)
                    }
                }
                CameraAction.FLIP_BACK -> {
                    val alreadyBack = withContext(Dispatchers.Default) {
                        runCatching {
                            ax.findNodeByLabelsOrIds(listOf("Switch to front camera", "Switch to selfie camera"))
                        }.getOrNull()
                    }
                    if (alreadyBack == null) {
                        val match = awaitCameraControl(
                            listOf("Switch to rear camera", "Switch to back camera", "Switch to rear", "Switch to back", "Rear camera"),
                            listOf("camera_switch_button"),
                        ) ?: return fail("Could not find the camera switch.")
                        if (!tapCameraControl(match, "camera switch to back")) return fail("Could not switch to the back camera.")
                        delay(500)
                    }
                }
                CameraAction.TOGGLE -> {
                    val match = awaitCameraControl(
                        listOf("Switch to front camera", "Switch to rear camera", "Switch to back camera", "Switch to selfie camera", "Switch camera"),
                        listOf("camera_switch_button"),
                    ) ?: return fail("Could not find the camera switch.")
                    if (!tapCameraControl(match, "camera switch")) return fail("Could not flip the camera.")
                    delay(500)
                }
                CameraAction.SHUTTER -> {
                    val match = awaitCameraControl(
                        listOf("Take photo", "Take a photo", "Take Night Sight photo", "Take Portrait photo", "Take picture", "Take a picture", "Shutter", "Capture"),
                        listOf("shutter_button", "ComposeShutter"),
                        2200L,
                    ) ?: return fail("Could not find the shutter button.")
                    val preShutterSig = if (!actions.contains(CameraAction.DELETE_LAST_PHOTO)) {
                        val (fg, nodes) = withContext(Dispatchers.Default) {
                            runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                                .getOrDefault(null to emptyList())
                        }
                        if (nodes.isNotEmpty()) screenSignatureOf(fg, nodes) else null
                    } else null
                    if (!tapCameraControl(match, "shutter")) return fail("Could not take the photo.")
                    tookPhoto = true
                    if (actions.contains(CameraAction.DELETE_LAST_PHOTO)) {
                        // Keep conservative full shutter wait when delete follows so we never open the prior photo.
                        delay(1400)
                    } else {
                        SettledWait().await(
                            baseline = preShutterSig,
                            maxWaitMs = 1400L,
                            firstChangeMs = 650L,
                            quietMs = 200L,
                            sampleMs = 60L,
                        ) {
                            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) {
                                return@await SettledWait.Snapshot("abort", Unit)
                            }
                            val (fg, nodes) = withContext(Dispatchers.Default) {
                                runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                                    .getOrDefault(null to emptyList())
                            }
                            if (nodes.isEmpty()) null else SettledWait.Snapshot(screenSignatureOf(fg, nodes), Unit)
                        }
                    }
                    Log.i(TAG, "Camera sequence shutter captured in ${SystemClock.elapsedRealtime() - started} ms")
                }
                CameraAction.DELETE_LAST_PHOTO -> {
                    if (!tookPhoto) return fail("I only delete a photo I just took.")
                    val request = ConfirmationPolicy.detect(goal)
                        ?: ConfirmationRequest(ActionKind.DELETE, "Delete", goal)
                    val approved = awaitConfirmation(request)
                    if (!approved) {
                        Log.i(TAG, "Camera sequence delete cancelled after photo capture")
                        finish(token, false, "Cancelled", badge(), cancelled = true)
                        return true
                    }
                    if (!deleteLastPhotoInGallery()) return fail("Could not delete the photo.")
                    Log.i(TAG, "Camera sequence delete completed in ${SystemClock.elapsedRealtime() - started} ms")
                }
                else -> return fail("That camera action is not supported in a sequence.")
            }
        }
        val elapsed = SystemClock.elapsedRealtime() - started
        val message = when {
            actions.contains(CameraAction.DELETE_LAST_PHOTO) -> "Photo taken and deleted"
            actions.contains(CameraAction.SHUTTER) -> "Photo taken"
            actions.any { it == CameraAction.FLIP_FRONT } -> "Switched to front camera"
            else -> "Done"
        }
        Log.i(TAG, "Camera sequence done='$message' in $elapsed ms")
        finish(token, true, message, "Camera · $elapsed ms")
        return true
    }

    /** Opens the just-taken photo from the camera thumbnail and moves it to trash. */
    private suspend fun deleteLastPhotoInGallery(): Boolean {
        val thumb = awaitCameraControl(listOf("Photo gallery", "Gallery", "Photo thumbnail"), listOf("thumbnail_button"), 1800L)
        if (thumb == null) {
            Log.w(TAG, "Gallery thumbnail not found in camera")
            return false
        }
        if (!tapCameraControl(thumb, "photo gallery")) return false
        var deleteControl: PixelDriveWindows.NodeMatch? = null
        val locateDeadline = SystemClock.elapsedRealtime() + 4500
        while (SystemClock.elapsedRealtime() < locateDeadline) {
            val fg = ax.foregroundPackage()
            if (fg != null && !isCameraForeground(fg)) {
                deleteControl = withContext(Dispatchers.Default) {
                    runCatching {
                        ax.findNodeByLabelsOrIds(listOf("Delete", "Trash", "Move to trash"), listOf("delete", "trash"))
                    }.getOrNull()
                }
                if (deleteControl != null) break
            }
            delay(120)
        }
        val trash = deleteControl
        if (trash == null) {
            Log.w(TAG, "Gallery delete control not found foreground=${ax.foregroundPackage()}")
            return false
        }
        val (preTrashFg, preTrashNodes) = withContext(Dispatchers.Default) {
            runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                .getOrDefault(null to emptyList())
        }
        val preTrashSig = if (preTrashNodes.isNotEmpty()) screenSignatureOf(preTrashFg, preTrashNodes) else null
        if (!tapCameraControl(trash, "gallery delete")) return false
        var confirm: PixelDriveWindows.NodeMatch? = null
        val confirmDeadline = SystemClock.elapsedRealtime() + 2200
        while (SystemClock.elapsedRealtime() < confirmDeadline) {
            val moveToTrash = withContext(Dispatchers.Default) {
                runCatching { ax.findNodeByLabelsOrIds(listOf("Move to trash", "Move to bin")) }.getOrNull()
            }
            if (moveToTrash != null) { confirm = moveToTrash; break }
            val other = withContext(Dispatchers.Default) {
                runCatching { ax.findNodeByLabelsOrIds(listOf("Delete", "Remove", "Confirm", "OK")) }.getOrNull()
            }
            if (other != null &&
                (kotlin.math.abs(other.rect.centerX() - trash.rect.centerX()) > 60 ||
                    kotlin.math.abs(other.rect.centerY() - trash.rect.centerY()) > 60)
            ) {
                confirm = other
                break
            }
            delay(120)
        }
        val preDeleteSig: String?
        if (confirm != null) {
            val (preConfirmFg, preConfirmNodes) = withContext(Dispatchers.Default) {
                runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                    .getOrDefault(null to emptyList())
            }
            preDeleteSig = if (preConfirmNodes.isNotEmpty()) screenSignatureOf(preConfirmFg, preConfirmNodes) else preTrashSig
            if (!tapCameraControl(confirm, "gallery delete confirm")) return false
            Log.i(TAG, "Camera sequence delete confirm='${confirm.label.take(40)}'")
        } else {
            preDeleteSig = preTrashSig
            Log.i(TAG, "Camera sequence delete had no confirmation dialog")
        }
        SettledWait().await(
            baseline = preDeleteSig,
            maxWaitMs = 650L,
            firstChangeMs = 450L,
            quietMs = 120L,
            sampleMs = SettledWait.DEFAULT_SAMPLE_MS,
        ) {
            val (fg, nodes) = withContext(Dispatchers.Default) {
                runCatching { ax.foregroundAndInteractiveNodes(NpuAgentPrompt.MAX_ELEMENTS) }
                    .getOrDefault(null to emptyList())
            }
            if (nodes.isEmpty()) null else SettledWait.Snapshot(screenSignatureOf(fg, nodes), Unit)
        }
        return true
    }

    private suspend fun performScroll(direction: String): Boolean {
        val plan = ScrollPathPlanner.plan(ax.currentGeometry(), direction, durationMs = 240L)
        if (plan.isEmpty) return false
        var ok = true
        for ((idx, seg) in plan.segments.withIndex()) {
            if (idx > 0) delay(90L)
            ok = dispatchSwipeBlocking(seg.fromX, seg.fromY, seg.toX, seg.toY, seg.durationMs)
            if (!ok) return false
        }
        return ok
    }

    private suspend fun runVisualTask(goal: String, started: Long, token: Long) {
        if (!visionAvailable()) {
            finish(token, false, "Screen understanding is not installed on this phone.", "")
            return
        }
        overlay.setState(AgentOverlay.State.THINKING, "Looking at the screen…", null)
        visionReset()
        vlmSummaries = mutableListOf()
        val confirmations = ConfirmationTracker()
        val trajectory = VisualTrajectoryRecorder()
        var finalVerified = false
        var lastMessage = "Couldn't complete that on screen."
        val startPackage = ax.foregroundPackage()
        for (stepIndex in 0 until MAX_VLM_STEPS) {
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
            val isAskScreen = ScreenQuestionClassifier.requiresScreenshot(goal)
            val targetEdge = if (isAskScreen) {
                LiteRtVisionEngine.ASK_SCREEN_CROPPED_MAX_EDGE
            } else {
                LiteRtVisionEngine.SOM_MAX_IMAGE_EDGE
            }
            val frame = awaitSettledFrame(
                maxEdge = targetEdge,
                autoCropLetterbox = isAskScreen,
                extractOcr = isAskScreen,
            ) ?: run {
                finish(token, false, failureMessageForCapture(), "")
                return
            }
            val snapshot = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() }
            if (snapshot == null || SecurityGuardrails.isDeniedPackage(snapshot.packageName) || ax.isForegroundDenied()) {
                frame.bitmap.recycle()
                finish(token, false, "Blocked: restricted app.", "")
                return
            }
            val summary = vlmSummaries.mapIndexed { i, s -> "${i + 1}. ${s.replace('\n', ' ').take(400)}" }.joinToString("\n")
            val raw = callVision(
                goal,
                summary,
                snapshot,
                frame.bitmap,
                guide = false,
                ocrText = frame.ocrText,
                activeContext = episodicMemory.formatBlock(
                    currentApp = NpuAgentPrompt.humanAppName(snapshot.packageName),
                    goal = goal,
                ).takeIf { it.isNotBlank() },
                forceMaxEdge = targetEdge,
                ownsScreenshot = true,
            )
            frame.bitmap.recycle()
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
            val action = AgentActionParser.parse(raw ?: "")
            Log.i(TAG, "VLM action=$action raw=${raw?.replace("\n", "\\n")?.take(500)}")
            if (action == null) {
                finish(token, false, "The visual model is unavailable or gave an invalid step.", "")
                return
            }
            when (action) {
                is AgentAction.Answer -> {
                    overlay.showAnswer(action.text, append = false)
                    lastMessage = "Answered"
                    finalVerified = true
                    break
                }
                is AgentAction.Guide -> {
                    val geometry = ax.currentGeometry()
                    val pt = action.x?.let { CoordinateMapper.toPixels(it, action.y ?: 500, geometry) }
                    if (pt != null) {
                        val r = 56 * ax.resources.displayMetrics.density
                        overlay.showGuide(RectF(pt.x - r, pt.y - r, pt.x + r, pt.y + r), action.label.ifBlank { "Here" })
                    }
                    lastMessage = "Here"
                    break
                }
                is AgentAction.Done -> {
                    finalVerified = true
                    lastMessage = "Done"
                    break
                }
                is AgentAction.Wait -> { delay(action.ms.coerceAtMost(2000)); continue }
                is AgentAction.AskUser -> {
                    overlay.showAnswer(action.text, append = false)
                    lastMessage = "Answered"
                    finalVerified = true
                    break
                }
                else -> {
                    val snap = snapshot
                    val node = targetNodeAt(action, snap)
                    if (node != null && SecurityGuardrails.isDeniedNode(node.isPassword, node.inputType, null, snap.packageName)) {
                        finish(token, false, "Blocked: sensitive field.", "")
                        return
                    }
                    val nodeRisk = node?.let {
                        val text = listOfNotNull(it.text, it.contentDescription).joinToString(" ").ifBlank { null }
                        ConfirmationPolicy.detectUi(text, it.viewId, snap.packageName)
                    }
                    val risk = nodeRisk ?: when (action) {
                        is AgentAction.Tap -> ConfirmationPolicy.detectRiskyAt(snap, action.x, action.y)
                        is AgentAction.DoubleTap -> ConfirmationPolicy.detectRiskyAt(snap, action.x, action.y)
                        is AgentAction.LongPress -> ConfirmationPolicy.detectRiskyAt(snap, action.x, action.y)
                        else -> null
                    }
                    if (risk != null && confirmations.needsGate(risk)) {
                        val approved = awaitConfirmation(risk)
                        if (!approved) {
                            finish(token, false, "Cancelled", "", cancelled = true)
                            return
                        }
                        confirmations.markConfirmed(risk)
                        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
                    }
                    if (NpuAgentPrompt.isTapLikeAction(action)) {
                        overlay.setState(AgentOverlay.State.ACTING, "Tapping ${visualNodeLabel(node)}", null)
                    }
                    val executed = executeAgentAction(action, snap, showFeedback = true, captureState = frame.state)
                    if (!executed) {
                        finish(token, false, "Could not perform the next action.", "")
                        return
                    }
                    vlmSummaries.add(AgentActionParser.extractSummary(raw ?: "").ifBlank { describeAction(action) })
                    overlay.setState(AgentOverlay.State.ACTING, "Step ${stepIndex + 1}…", null)
                    delay(220)
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
                    val postSnap = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() }
                    val postPkg = postSnap?.packageName ?: ax.foregroundPackage()
                    if (AppEscapePolicy.isUnexpectedEscape(goal, startPackage, postPkg)) {
                        Log.w(TAG, "VLM app-escape abort: $startPackage -> $postPkg for goal='${goal.take(60)}'")
                        finish(token, false, "Stopped: action left the app.", "${maxOf(1, trajectory.size + 1)} step(s)")
                        return
                    }
                    if ((risk?.kind == ActionKind.CALL || risk?.kind == ActionKind.WHATSAPP_CALL)) {
                        val postNodes = runCatching { ax.interactiveNodes(24) }.getOrDefault(emptyList())
                        if (CallStateDetector.isActiveCallUi(postPkg, postNodes, runCatching { ax.visibleScreenText() }.getOrNull())) {
                            Log.i(TAG, "VLM auto-finished live call on pkg=$postPkg; pausing mic")
                            finish(token, true, "Call started", "${maxOf(1, trajectory.size + 1)} step(s)", resumeMic = false)
                            return
                        }
                    }
                    trajectory.recordStep(action, snap, postSnap)
                }
            }
        }
        val elapsed = SystemClock.elapsedRealtime() - started
        val badge = "${maxOf(1, trajectory.size)} step(s) · ${formatSeconds(elapsed)}"
        val ok = finalVerified || lastMessage == "Answered"
        val finalMsg = if (!ok && lastMessage == "Done") "Couldn't complete that on screen." else lastMessage
        finish(token, ok, finalMsg, badge,
            keepFeedback = lastMessage == "Here")
    }

    /** True when the shared Gemma 4 E2B Tensor G6 multimodal bundle is installed. */
    private fun npuVisionSelected(): Boolean = npuVision.hasModel()

    /** Screen understanding runs only on the shared Gemma 4 E2B Tensor G6 engine. */
    private fun visionAvailable(): Boolean = npuVisionSelected()

    private fun visionReset() {
        npuVision.resetConversation()
    }

    private suspend fun callVision(
        goal: String,
        summary: String,
        snapshot: UiSnapshot?,
        screenshot: Bitmap,
        guide: Boolean = false,
        maxTokens: Int = 192,
        ocrText: String? = null,
        activeContext: String? = null,
        forceMaxEdge: Int = 0,
        ownsScreenshot: Boolean = false,
    ): String? {
        return withContext(Dispatchers.IO) {
            val started = SystemClock.elapsedRealtime()
            if (!npuVisionSelected()) return@withContext null
            val prompt = LiteRtVisionEngine.buildPrompt(
                goal,
                summary,
                snapshot,
                guide,
                ocrText = ocrText,
                activeContext = activeContext,
            )
            val generated = AgentModels.scheduler.runExclusive(BusTask.TPU_VISION) {
                npuVision.generate(prompt, screenshot, maxTokens, snapshot, forceMaxEdge = forceMaxEdge, ownsScreenshot = ownsScreenshot)
            }
            val reply = generated?.trim()
            Log.i(
                TAG,
                "VLM ${SystemClock.elapsedRealtime() - started} ms engine=Gemma4-E2B-NPU standbyHit=${npuVision.lastVisionStandbyHit} ocrChars=${ocrText?.length ?: 0} ${npuVision.backendSummary()} prompt=${prompt.length} generated=${generated?.take(100)} reply=${reply?.take(140)}",
            )
            reply
        }
    }

    private suspend fun executeAgentAction(
        action: AgentAction,
        snapshot: UiSnapshot?,
        showFeedback: Boolean,
        captureState: CaptureState?,
    ): Boolean {
        val geometry = ax.currentGeometry()
        val pkgNow = ax.foregroundPackage()
        if (SecurityGuardrails.isDeniedPackage(pkgNow) || ax.isForegroundDenied()) {
            Log.w(TAG, "Dispatch rejected: restricted package pkgNow=$pkgNow denied=${ax.isForegroundDenied()}")
            return false
        }
        return when (action) {
            is AgentAction.Tap, is AgentAction.DoubleTap, is AgentAction.LongPress -> {
                val x = when (action) { is AgentAction.Tap -> action.x; is AgentAction.DoubleTap -> action.x; is AgentAction.LongPress -> action.x }
                val y = when (action) { is AgentAction.Tap -> action.y; is AgentAction.DoubleTap -> action.y; is AgentAction.LongPress -> action.y }
                // Coordinate invariant: foreground package and window bounds must match capture.
                if (!CaptureGuard.canDispatch(pkgNow, geometry, captureState)) {
                    Log.w(TAG, "Dispatch rejected: capture guard pkgNow=$pkgNow capturePkg=${captureState?.packageName} geom=${geometry.width}x${geometry.height}@${geometry.rotation} captureGeom=${captureState?.geometry?.width}x${captureState?.geometry?.height}@${captureState?.rotation}")
                    return false
                }
                val pt = CoordinateMapper.toPixels(x, y, geometry)
                if (pt == null) {
                    Log.w(TAG, "Dispatch rejected: invalid coordinates ($x,$y) geom=${geometry.width}x${geometry.height}")
                    return false
                }
                if (showFeedback) overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                val ok = when (action) {
                    is AgentAction.DoubleTap -> dispatchDoubleTapBlocking(pt.x.toFloat(), pt.y.toFloat())
                    is AgentAction.LongPress -> dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat(), 600)
                    else -> dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                }
                Log.i(TAG, "Dispatch ${action.javaClass.simpleName} ($x,$y)->(${pt.x},${pt.y}) ok=$ok")
                ok
            }
            is AgentAction.Swipe -> {
                if (!CaptureGuard.canDispatch(pkgNow, geometry, captureState)) {
                    Log.w(TAG, "Dispatch rejected: capture guard (swipe) pkgNow=$pkgNow capturePkg=${captureState?.packageName}")
                    return false
                }
                val from = CoordinateMapper.toPixels(action.fromX, action.fromY, geometry) ?: return false
                val to = CoordinateMapper.toPixels(action.toX, action.toY, geometry) ?: return false
                dispatchSwipeBlocking(from.x.toFloat(), from.y.toFloat(), to.x.toFloat(), to.y.toFloat(), action.durationMs)
            }
            is AgentAction.Scroll -> {
                if (!CaptureGuard.canDispatch(pkgNow, geometry, captureState)) {
                    Log.w(TAG, "Dispatch rejected: capture guard (scroll) pkgNow=$pkgNow capturePkg=${captureState?.packageName}")
                    return false
                }
                val plan = ScrollPathPlanner.plan(geometry, action.direction, durationMs = 400L)
                if (plan.isEmpty) return false
                var ok = true
                for ((idx, seg) in plan.segments.withIndex()) {
                    if (idx > 0) delay(90L)
                    ok = dispatchSwipeBlocking(seg.fromX, seg.fromY, seg.toX, seg.toY, seg.durationMs)
                    Log.i(TAG, "Dispatch Scroll ${action.direction} [${idx + 1}/${plan.segments.size}] (${seg.fromX.toInt()},${seg.fromY.toInt()})->(${seg.toX.toInt()},${seg.toY.toInt()}) ok=$ok")
                    if (!ok) return false
                }
                ok
            }
            is AgentAction.TypeText -> typeText(action.text)
            is AgentAction.Key -> when (action.key) {
                "back" -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                "home" -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_HOME)
                "enter" -> typeKey("enter")
                "tab" -> typeKey("tab")
                "delete" -> typeKey("delete")
                "backspace" -> typeKey("backspace")
                "escape" -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                else -> false
            }
            is AgentAction.OpenApp -> tier1a.execute(InstantCommand.OpenApp(action.name)).success
            is AgentAction.AppFunction -> {
                if (SecurityGuardrails.isDeniedPackage(action.targetPackage)) return false
                val approved = awaitConfirmation(
                    ConfirmationRequest(
                        ActionKind.OTHER_EXTERNAL,
                        "Run ${action.functionIdentifier} in ${action.targetPackage}",
                        "app_function:${action.targetPackage}/${action.functionIdentifier}",
                    )
                )
                if (!approved) return false
                withContext(Dispatchers.IO) {
                    appFunctions.execute(action.targetPackage, action.functionIdentifier, action.params).ok
                }
            }
            is AgentAction.Wait -> { delay(action.ms.coerceAtMost(3000)); true }
            is AgentAction.Done, is AgentAction.Answer, is AgentAction.Guide, is AgentAction.AskUser -> true
        }
    }

    private fun typeKey(key: String): Boolean {
        val target = ax.target() ?: return false
        return runCatching {
            PixelDriveEditor.apply(ax, target, JSONObject().put("key", key), null)
        }.getOrDefault(false)
    }

    private fun typeText(text: String): Boolean {
        val target = ax.target() ?: return false
        if (target.editor?.isPassword == true) return false
        return runCatching {
            PixelDriveEditor.apply(ax, target, JSONObject().put("text", text), text)
        }.getOrDefault(false)
    }

    private fun targetNodeAt(action: AgentAction, snapshot: UiSnapshot?): UiNode? =
        TrajectoryMapper.targetNodeAt(action, snapshot)

    private fun describeAction(action: AgentAction): String = when (action) {
        is AgentAction.Tap -> "tap(${action.x},${action.y})"
        is AgentAction.DoubleTap -> "double_tap(${action.x},${action.y})"
        is AgentAction.LongPress -> "long_press(${action.x},${action.y})"
        is AgentAction.Swipe -> "swipe(${action.fromX},${action.fromY}->${action.toX},${action.toY})"
        is AgentAction.TypeText -> "type(${action.text.take(24)})"
        is AgentAction.Key -> "key(${action.key})"
        is AgentAction.OpenApp -> "open_app(${action.name})"
        is AgentAction.Scroll -> "scroll(${action.direction})"
        is AgentAction.Wait -> "wait(${action.ms})"
        else -> action.toString()
    }

    private data class CapturedFrame(val bitmap: Bitmap, val state: CaptureState, val ocrText: String? = null)

    // ---- Frame gate / capture ---------------------------------------------

    /**
     * Captures a settled frame and records the exact package/geometry/rotation
     * at the moment the frame was acquired. Gesture dispatch must match it.
     */
    private fun failureMessageForCapture(): String = "Could not read the screen. Try again."

    private suspend fun accessibilityScreenshot(): Bitmap? = withTimeoutOrNull(1400L) {
        suspendCancellableCoroutine<Bitmap?> { cont ->
            ax.takeScreenshotBitmap { bitmap -> if (cont.isActive) cont.resume(bitmap) }
        }
    }

    private suspend fun grabScreenBitmap(): Bitmap? {
        val shot = accessibilityScreenshot()
        if (shot == null) Log.w(TAG, "Accessibility screenshot returned no frame")
        return shot
    }

    private suspend fun awaitSettledFrame(
        maxEdge: Int = LiteRtVisionEngine.DEFAULT_MAX_IMAGE_EDGE,
        autoCropLetterbox: Boolean = false,
        extractOcr: Boolean = false,
    ): CapturedFrame? {
        suspend fun captureOnce(): Pair<Bitmap, CaptureState>? {
            val geometry = ax.currentGeometry()
            var pkg = ax.foregroundPackage()
            var waits = 0
            while (pkg == null && waits < 4) {
                delay(40)
                pkg = ax.foregroundPackage()
                waits++
            }
            if (pkg == null) {
                Log.w(TAG, "No target foreground package (rawDenied=${ax.isForegroundDenied()})")
                return null
            }
            if (SecurityGuardrails.isDeniedPackage(pkg) || ax.isForegroundDenied()) {
                Log.w(TAG, "Capture blocked for restricted package $pkg")
                return null
            }
            val preNodes = runCatching { ax.interactiveNodes(24) }.getOrDefault(emptyList())
            val preText = runCatching { ax.visibleScreenText(240) }.getOrNull()
            if (OtpAndSecretMask.pickNodesShowSecret(preNodes, preText)) {
                Log.w(TAG, "Capture blocked: visible password or OTP/2FA secret detected on $pkg")
                return null
            }
            val bitmap = grabScreenBitmap() ?: run { Log.w(TAG, "No screen frame for $pkg"); return null }
            return bitmap to CaptureState(pkg, geometry, geometry.rotation, SystemClock.uptimeMillis())
        }
        overlay.setHiddenForCapture(true)
        try {
            delay(40)
            val pair = withContext(Dispatchers.IO) { captureOnce() } ?: return null
            val rawCaptured = pair.first
            val state = pair.second
            val current = if (autoCropLetterbox) {
                val cropped = withContext(Dispatchers.Default) { LetterboxCropper.cropBitmap(rawCaptured) }
                if (cropped !== rawCaptured) {
                    Log.i(TAG, "Letterbox auto-crop: ${rawCaptured.width}x${rawCaptured.height} -> ${cropped.width}x${cropped.height}")
                    rawCaptured.recycle()
                }
                cropped
            } else rawCaptured
            val ocrText = if (extractOcr) {
                val ocrStart = SystemClock.elapsedRealtime()
                val textOut = runCatching { ocrEngine.extractText(current) }.getOrDefault("")
                Log.i(TAG, "MLKit OCR extracted ${textOut.length} chars on ${current.width}x${current.height} in ${SystemClock.elapsedRealtime() - ocrStart} ms")
                textOut.takeIf { it.isNotBlank() }
            } else null
            val longEdge = maxOf(current.width, current.height)
            val dstW = if (longEdge <= maxEdge) current.width else (current.width * maxEdge.toFloat() / longEdge).toInt().coerceAtLeast(1)
            val dstH = if (longEdge <= maxEdge) current.height else (current.height * maxEdge.toFloat() / longEdge).toInt().coerceAtLeast(1)
            val prepStartNs = System.nanoTime()
            val gray = ByteArray(NativeCore.LUMA_SIZE)
            var nativeUsed = false
            val scaled: Bitmap = if (NativeCore.isLoaded && current.config == Bitmap.Config.ARGB_8888) {
                val dst = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
                nativeUsed = NativeCore.downscaleAndLuma(current, dst, gray)
                if (nativeUsed) {
                    current.recycle()
                    dst
                } else {
                    dst.recycle()
                    val fallback = if (longEdge <= maxEdge) current else Bitmap.createScaledBitmap(current, dstW, dstH, true).also { current.recycle() }
                    val fallbackGray = graySample(fallback)
                    fallbackGray.copyInto(gray, 0, 0, minOf(gray.size, fallbackGray.size))
                    fallback
                }
            } else {
                val fallback = if (longEdge <= maxEdge) current else Bitmap.createScaledBitmap(current, dstW, dstH, true).also { current.recycle() }
                val fallbackGray = graySample(fallback)
                fallbackGray.copyInto(gray, 0, 0, minOf(gray.size, fallbackGray.size))
                fallback
            }
            // On-demand accessibility screenshots are rate-limited, so take exactly one frame per step.
            val prevGray = lastVisionGray
            val mae = if (prevGray != null && prevGray.size == gray.size) NativeCore.frameDiffMae(prevGray, gray) else 0f
            lastVisionGray = gray
            val prepMs = (System.nanoTime() - prepStartNs) / 1_000_000.0
            Log.i(TAG, "vision_prep native=$nativeUsed ms=${String.format(java.util.Locale.US, "%.2f", prepMs)} mae=${String.format(java.util.Locale.US, "%.2f", mae)} src=${state.geometry.width}x${state.geometry.height} dst=${scaled.width}x${scaled.height}")
            return CapturedFrame(scaled, state, ocrText)
        } finally {
            overlay.setHiddenForCapture(false)
        }
    }

    private fun graySample(bitmap: Bitmap, gridW: Int = 36, gridH: Int = 64): ByteArray {
        val small = Bitmap.createScaledBitmap(bitmap, gridW, gridH, false)
        val pixels = IntArray(gridW * gridH)
        small.getPixels(pixels, 0, gridW, 0, 0, gridW, gridH)
        if (small !== bitmap) small.recycle()
        return FrameDiffGate.grayFromArgb(pixels, gridW, gridH, gridW, gridH)
    }

    // ---- Gesture blocking helpers (called from IO threads) ----------------

    /**
     * Suspend tap that waits for the accessibility gesture callback, so callers only
     * report success after the tap actually completes. Used by the NPU loop, camera
     * controls, delete follow-up, and visual actions.
     */
    private suspend fun dispatchTapAwait(x: Float, y: Float, durationMs: Long = 45): Boolean {
        overlay.setPassthrough(true)
        try {
            // Allow WindowManager to commit FLAG_NOT_TOUCHABLE before injecting the gesture (3 frames at 60 Hz).
            delay(48)
            val ok = withTimeoutOrNull(1600) {
                suspendCancellableCoroutine<Boolean> { cont ->
                    val accepted = ax.dispatchTap(x, y, durationMs) { result ->
                        if (cont.isActive) cont.resume(result)
                    }
                    Log.i(TAG, "dispatchTap ($x,$y) accepted=$accepted")
                    if (!accepted && cont.isActive) cont.resume(false)
                }
            } ?: false
            delay(40)
            return ok
        } finally {
            overlay.setPassthrough(false)
        }
    }

    private fun dispatchTapBlocking(x: Float, y: Float, durationMs: Long = 45): Boolean {
        val started = SystemClock.uptimeMillis()
        // Gesture dispatch and its callback both run on the main looper. If this helper is
        // called on main, dispatch directly and return acceptance; waiting on a latch would
        // block the main thread and deadlock the callback until timeout.
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            overlay.setPassthrough(true)
            // Let WindowManager apply the pass-through flag before injecting the gesture.
            main.postDelayed({
                val accepted = ax.dispatchTap(x, y, durationMs) { result ->
                    if (!result) Log.w(TAG, "dispatchTap callback failed ($x,$y)")
                }
                Log.i(TAG, "dispatchTap (main) ($x,$y) accepted=$accepted")
                main.postDelayed({ overlay.setPassthrough(false) }, durationMs + 220)
            }, 100)
            return true
        }
        val latch = CountDownLatch(1)
        var ok = false
        main.post {
            overlay.setPassthrough(true)
            main.postDelayed({
                val accepted = ax.dispatchTap(x, y, durationMs) { result -> ok = result; latch.countDown() }
                main.postDelayed({ overlay.setPassthrough(false) }, durationMs + 220)
                if (!accepted) { ok = false; latch.countDown() }
            }, 100)
        }
        val completed = latch.await(1600, TimeUnit.MILLISECONDS)
        Log.i(TAG, "dispatchTap ($x,$y) completed=$completed ok=$ok waited=${SystemClock.uptimeMillis() - started}ms")
        return completed && ok
    }

    private fun dispatchDoubleTapBlocking(x: Float, y: Float): Boolean {
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            overlay.setPassthrough(true)
            main.postDelayed({
                val accepted = ax.dispatchDoubleTap(x, y) { result ->
                    if (!result) Log.w(TAG, "dispatchDoubleTap callback failed ($x,$y)")
                }
                Log.i(TAG, "dispatchDoubleTap (main) ($x,$y) accepted=$accepted")
                main.postDelayed({ overlay.setPassthrough(false) }, 420)
            }, 100)
            return true
        }
        val latch = CountDownLatch(1)
        var ok = false
        main.post {
            overlay.setPassthrough(true)
            main.postDelayed({
                val accepted = ax.dispatchDoubleTap(x, y) { result -> ok = result; latch.countDown() }
                main.postDelayed({ overlay.setPassthrough(false) }, 420)
                if (!accepted) { ok = false; latch.countDown() }
            }, 100)
        }
        return latch.await(1600, TimeUnit.MILLISECONDS) && ok
    }

    private fun dispatchSwipeBlocking(x1: Float, y1: Float, x2: Float, y2: Float, ms: Long): Boolean {
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            overlay.setPassthrough(true)
            main.postDelayed({
                val accepted = ax.dispatchSwipe(x1, y1, x2, y2, ms) { result ->
                    if (!result) Log.w(TAG, "dispatchSwipe callback failed ($x1,$y1->$x2,$y2)")
                }
                Log.i(TAG, "dispatchSwipe (main) ($x1,$y1->$x2,$y2) accepted=$accepted")
                main.postDelayed({ overlay.setPassthrough(false) }, ms + 320)
            }, 100)
            return true
        }
        val latch = CountDownLatch(1)
        var ok = false
        main.post {
            overlay.setPassthrough(true)
            main.postDelayed({
                val accepted = ax.dispatchSwipe(x1, y1, x2, y2, ms) { result -> ok = result; latch.countDown() }
                main.postDelayed({ overlay.setPassthrough(false) }, ms + 320)
                if (!accepted) { ok = false; latch.countDown() }
            }, 100)
        }
        return latch.await(1800, TimeUnit.MILLISECONDS) && ok
    }

    // ---- Confirmation gate -------------------------------------------------

    private suspend fun awaitConfirmation(request: ConfirmationRequest): Boolean {
        val foreground = ax.foregroundPackage()
        return suspendCancellableCoroutine { cont ->
            cont.invokeOnCancellation {
                val cleanup = {
                    if (pendingConfirm?.continuation === cont) {
                        pendingConfirm = null
                        countdownJob?.cancel()
                        gate.cancel()
                        overlay.hideConfirm()
                    }
                }
                if (Looper.myLooper() == Looper.getMainLooper()) cleanup() else main.post(cleanup)
            }
            main.post {
                if (!cont.isActive || !running) return@post
                pendingConfirm?.let { old ->
                    if (old.continuation.isActive) old.continuation.resume(false)
                }
                pendingConfirm = PendingConfirm(request, cont, foreground)
                val autoSeconds = AgentSettings.autoConfirmSeconds(ax).takeIf { it > 0 }
                gate.request(request, autoSeconds)
                val prompt = ConfirmationPolicy.prompt(request.actionLabel)
                Log.i(TAG, "ConfirmationGate shown: ${request.kind} action='${request.actionLabel}' package=$foreground source='${request.sourceText.take(80)}'")
                DebugTraceRecorder.confirmGate(
                    kind = request.kind.name,
                    actionLabel = request.actionLabel,
                    approved = null,
                    promptShown = prompt,
                )
                overlay.showConfirm(prompt, autoSeconds)
                // The gate needs the user's voice ("yes" / "stop"), so resume listening while waiting.
                resumeMicAfterAction("confirmation prompt")
                countdownJob?.cancel()
                if (autoSeconds != null) {
                    countdownJob = scope.launch {
                        while (isActive) {
                            delay(100)
                            val decision = gate.tick()
                            if (decision is GateDecision.Confirmed) {
                                resolveConfirm(true)
                                break
                            }
                            val remaining = gate.remainingMs()
                            val secs = if (remaining != null) ((remaining + 999) / 1000).toInt() else null
                            overlay.updateConfirmCountdown(prompt, secs)
                        }
                    }
                }
            }
        }
    }

    private fun resolveConfirm(approved: Boolean) {
        val pending = pendingConfirm ?: return
        pendingConfirm = null
        countdownJob?.cancel()
        if (approved) gate.onConfirmTap() else gate.onCancelTap()
        DebugTraceRecorder.confirmGate(
            kind = pending.request.kind.name,
            actionLabel = pending.request.actionLabel,
            approved = approved,
            promptShown = "",
        )
        overlay.hideConfirm()
        overlay.setState(if (approved) AgentOverlay.State.THINKING else AgentOverlay.State.DONE,
            if (approved) "Confirmed" else "Cancelled", null)
        if (approved) pauseMicForAction()
        if (pending.continuation.isActive) pending.continuation.resume(approved)
    }

    // ---- Helpers -----------------------------------------------------------

    /** Releases lazy ML Kit OCR client on TRIM_MEMORY_UI_HIDDEN or after 60 s idle. */
    fun releaseIdleOcr(force: Boolean = false) {
        if (force) ocrEngine.releaseClient() else ocrEngine.maybeReleaseIdle()
    }

    /** True while an agent command/action loop is actively running (gates Volume-Down kill switch). */
    fun isBusy(): Boolean = takeover.isActive() || processJob?.isActive == true

    /**
     * Deadlock-free physical Volume-Down kill switch abort.
     * Sets abort flag checked in LiteRT-LM callbacks, cancels active coroutine job,
     * hides HUD/feedback, and serializes conversation.close() off the main thread while
     * keeping the resident Gemma 4 Engine warm.
     */
    fun emergencyAbort() {
        Log.w(TAG, "Emergency abort triggered (Volume-Down kill switch)")
        Gemma4SharedEngine.requestAbort()
        takeover.onUserTouch(SystemClock.uptimeMillis(), force = true)
        cancelInFlight()
        Gemma4SharedEngine.scheduleConversationClose {
            router.resetAgentConversation()
        }
        overlay.setState(AgentOverlay.State.DONE, "Stopped", "")
        resumeMicAfterAction("volume-down abort")
    }

    private fun cancelInFlight() {
        generation++
        processJob?.cancel()
        processJob = null
        micResumeJob?.cancel()
        micResumeJob = null
        standbyTextWarmJob?.cancel()
        standbyTextWarmJob = null
        standbyVisionWarmJob?.cancel()
        standbyVisionWarmJob = null
        if (Looper.myLooper() == Looper.getMainLooper()) {
            runCatching { npuVision.abort() }
        } else {
            main.post { runCatching { npuVision.abort() } }
        }
        overlay.clearFeedback()
    }

    private fun finish(
        token: Long,
        success: Boolean,
        message: String,
        badge: String,
        keepFeedback: Boolean = false,
        cancelled: Boolean = false,
        resumeMic: Boolean = true,
    ) {
        if (!takeover.isCurrent(token)) return
        val goal = currentGoal
        if (goal.isNotBlank() && !cancelled) {
            val finishedAt = SystemClock.uptimeMillis()
            lastCompletedVoiceCommand = VoiceDedupPolicy.normalize(goal)
            lastCompletedVoiceAtMs = finishedAt
            VerbCarryOver.extractVerb(goal)?.let { verb ->
                lastActionVerb = verb
                lastActionPackage = ax.foregroundPackage() ?: currentForeground
                lastActionAtMs = finishedAt
            }
            if (explicitVoiceActive || followUpUntilMs > 0L) {
                followUpUntilMs = finishedAt + WakeWordIdlePolicy.FOLLOW_UP_WINDOW_MS
            }
            val outcome = (if (success) "ok: " else "failed: ") +
                message.replace(Regex("\\s+"), " ").trim().take(80)
            recentTurns.addLast(RecentTurn(goal.take(160), ax.foregroundPackage() ?: currentForeground, outcome))
            while (recentTurns.size > 3) recentTurns.removeFirst()
            if (success) {
                val fgPkg = ax.foregroundPackage() ?: currentForeground
                val title = runCatching { ax.screenTitle() }.getOrNull()
                val tabs = runCatching { DeicticResolver.extractVisibleTabs(ax.interactiveNodes(24)) }.getOrDefault(emptyList())
                val appLabel = NpuAgentPrompt.humanAppName(fgPkg)
                val screenType = DeicticResolver.inferScreenType(fgPkg, title, tabs)
                episodicMemory.recordSuccess(
                    app = appLabel,
                    screenType = screenType,
                    entityTitle = title,
                    visibleTabs = tabs,
                    lastCommand = goal,
                    outcome = message,
                )
                if (!fgPkg.isNullOrBlank() && router.hasEmbeddingModel && !currentGoalTaintedByRecovery) {
                    val savedChromeHash = currentGoalChromeHash
                    scope.launch(Dispatchers.IO) {
                        runCatching {
                            val emb = router.embedCached(goal)
                            proceduralMemory.save(
                                ProceduralTrajectory(
                                    packageName = fgPkg,
                                    appVersion = "",
                                    intentTemplate = goal.take(120),
                                    screenSignature = screenType,
                                    steps = lastExecutedSteps.toList().ifEmpty { listOf(message.take(80)) },
                                    embedding = emb,
                                    chromeHash = savedChromeHash,
                                    taintedByRecovery = false,
                                )
                            )
                        }
                    }
                } else if (currentGoalTaintedByRecovery) {
                    Log.i(TAG, "Skipping ProceduralMemory save: session taintedByRecovery=true")
                }
            }
        }
        Log.i(TAG, "Finish ok=$success cancelled=$cancelled '$message' [$badge]")
        val elapsedMs = if (currentCommandStartedMs > 0L) SystemClock.elapsedRealtime() - currentCommandStartedMs else 0L
        currentCommandStartedMs = 0L
        DebugTraceRecorder.commandFinish(
            ok = success,
            cancelled = cancelled,
            message = message,
            badge = badge,
            elapsedMs = elapsedMs,
        )
        takeover.finishAction(token)
        if (!keepFeedback) overlay.clearFeedback()
        val uiState = when {
            cancelled || success -> AgentOverlay.State.DONE
            else -> AgentOverlay.State.ERROR
        }
        overlay.setState(uiState, message, badge)
        if (resumeMic) {
            resumeMicAfterAction("action", delayMs = VoiceDedupPolicy.POST_ACTION_MIC_RESUME_DELAY_MS)
        } else {
            followUpUntilMs = 0L
            explicitVoiceActive = false
            voice?.setExplicitVoiceSession(false)
            voice?.abandonCommandAudioFocus()
            voice?.stop()
        }
        standbyTextWarmJob?.cancel()
        standbyVisionWarmJob?.cancel()
        standbyTextWarmJob = null
        standbyVisionWarmJob = null
        if (running && router.hasRouterModel) {
            val textJob = scope.launch(Dispatchers.IO) {
                delay(120L)
                if (!running || !isActive || processJob?.isActive == true || Gemma4SharedEngine.isAbortRequested()) return@launch
                runCatching { router.warmStandbyConversation() }
            }
            standbyTextWarmJob = textJob
            if (visionAvailable()) {
                standbyVisionWarmJob = scope.launch(Dispatchers.IO) {
                    // Defer vision standby init past text warmup and a follow-up grace window
                    // so rapid follow-up text commands are never blocked on ModelBusScheduler.
                    delay(VISION_STANDBY_DEFER_MS)
                    textJob.join()
                    if (!running || !isActive || processJob?.isActive == true || takeover.isActive() || Gemma4SharedEngine.isAbortRequested()) {
                        return@launch
                    }
                    runCatching { npuVision.warmStandbyVisionConversation() }
                }
            }
        }
    }

    /** Pauses microphone capture while an action executes and keeps the session alive. */
    private fun pauseMicForAction() {
        micResumeJob?.cancel()
        micResumeJob = null
        if (micPausedForAction) return
        val v = voice ?: return
        when (v.currentMode()) {
            VoiceEngine.Mode.COMMAND -> {
                micPausedForAction = true
                v.pauseCommandCapture()
                Log.i(TAG, "Mic paused while action executes")
            }
            VoiceEngine.Mode.BLIND_KWS, VoiceEngine.Mode.WAKE_KWS -> {
                micPausedForAction = true
                v.stop()
                Log.i(TAG, "Mic paused while action executes (kws=${v.currentMode()})")
            }
            VoiceEngine.Mode.NONE -> Unit
        }
    }

    /** Resumes continuous listening after an optional cooldown to avoid trailing echo/double-triggers. */
    private fun resumeMicAfterAction(reason: String, delayMs: Long = 0L) {
        if (!running || !micPausedForAction) return
        micResumeJob?.cancel()
        if (delayMs > 0L) {
            micResumeJob = scope.launch {
                delay(delayMs)
                if (!running || !micPausedForAction || processJob?.isActive == true) return@launch
                micPausedForAction = false
                silence.onSpeech(SystemClock.uptimeMillis())
                Log.i(TAG, "Mic resumed after $reason (${delayMs}ms cooldown)")
                refreshVoiceMode(force = true)
            }
            return
        }
        micPausedForAction = false
        silence.onSpeech(SystemClock.uptimeMillis())
        Log.i(TAG, "Mic resumed after $reason")
        refreshVoiceMode(force = true)
    }

    private fun refreshVoiceMode(force: Boolean, precomputedPkg: String? = null) {
        if (micPausedForAction) return
        val v = voice ?: return
        val now = SystemClock.uptimeMillis()
        lastContentRefreshAtMs = now
        val pkg = precomputedPkg ?: ax.foregroundPackage()
        val handsFree = VoiceModePolicy.useBlindKws(pkg, AgentSettings.handsFreeKwsEnabled(ax))
        val openMicDefault = AgentSettings.openMicDefaultEnabled(ax)
        val followUpActive = followUpUntilMs > now
        val speakerMedia = if (handsFree) false else isMusicActive()
        val headset = if (handsFree) false else isHeadsetConnected()
        val wakeOnly = !handsFree && WakeWordIdlePolicy.shouldUseWakeOnly(
            openMicDefault = openMicDefault,
            speakerMediaActive = speakerMedia,
            headsetConnected = headset,
            explicitlyInvoked = explicitVoiceActive,
            followUpActive = followUpActive,
        )
        val key = "$pkg|$handsFree|$wakeOnly|$explicitVoiceActive|$followUpActive"
        if (!force && key == lastVoiceKey) return
        lastVoiceKey = key
        when {
            handsFree -> {
                if (v.currentMode() != VoiceEngine.Mode.BLIND_KWS) {
                    v.abandonCommandAudioFocus()
                    v.startBlindKws()
                    if (pendingConfirm == null && !takeover.isActive() && processJob?.isActive != true) {
                        overlay.setState(AgentOverlay.State.LISTENING, "Hands-free: next, previous, like, pause, back, stop", "")
                    }
                }
            }
            wakeOnly -> {
                if (v.currentMode() != VoiceEngine.Mode.WAKE_KWS) {
                    val reason = if (speakerMedia && !headset) "speaker media" else "idle default"
                    Log.i(TAG, "Switching to wake-word-only KWS ($reason)")
                    v.abandonCommandAudioFocus()
                    v.startWakeKws()
                    if (pendingConfirm == null && !takeover.isActive() && processJob?.isActive != true) {
                        overlay.setState(AgentOverlay.State.LISTENING, "Say \"Hey Pixel\" or tap", "", clearAnswer = false)
                    }
                }
            }
            else -> {
                val resuming = when {
                    v.currentMode() == VoiceEngine.Mode.COMMAND && v.isPaused() -> {
                        v.resumeCommandCapture()
                        true
                    }
                    v.currentMode() != VoiceEngine.Mode.COMMAND -> {
                        v.startCommandCapture()
                        true
                    }
                    else -> false
                }
                if (resuming && processJob?.isActive != true && pendingConfirm == null && !takeover.isActive()) {
                    overlay.setState(AgentOverlay.State.LISTENING, "Listening…", "", clearAnswer = false)
                }
            }
        }
    }

    private fun rectPx(node: UiNode): RectF {
        val g = ax.currentGeometry()
        val l = g.left + node.bounds.left * g.width / 1000f
        val t = g.top + node.bounds.top * g.height / 1000f
        val r = g.left + node.bounds.right * g.width / 1000f
        val b = g.top + node.bounds.bottom * g.height / 1000f
        return RectF(l, t, r, b)
    }

    private fun renderTemplate(template: String, params: Map<String, String>): String {
        var out = template
        for ((k, v) in params) out = out.replace("{$k}", v)
        return out
    }

    private fun formatSeconds(ms: Long): String {
        val s = ms / 1000.0
        return if (s < 10) String.format(java.util.Locale.US, "%.1f s", s) else "${(ms / 1000)} s"
    }
}

/** Records one trajectory step per executed visual action. */
internal class VisualTrajectoryRecorder {
    private val entries = mutableListOf<TrajectoryStep>()

    val steps: List<TrajectoryStep> get() = entries
    val size: Int get() = entries.size

    fun isNotEmpty(): Boolean = entries.isNotEmpty()

    fun recordSingleStep(action: AgentAction, preSnap: UiSnapshot) {
        entries.add(TrajectoryMapper.fromAction(action, preSnap, null))
    }

    fun recordStep(action: AgentAction, preSnap: UiSnapshot, postSnap: UiSnapshot?) {
        entries.add(TrajectoryMapper.fromAction(action, preSnap, postSnap))
    }
}
