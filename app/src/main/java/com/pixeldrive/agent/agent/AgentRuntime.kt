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
    data class Answered(val text: String, val done: Boolean = false) : LookOutcome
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
    private val store by lazy { SkillStore.get(ax) }
    private val router by lazy { TpuRouter(ax) }
    private val npuVision by lazy { LiteRtVisionEngine(ax) }
    private val tier1a by lazy {
        Tier1AExecutor(
            ax,
            embedder = { text -> router.embedder.embed(text) },
            overlayHider = { hidden -> overlay.setHiddenForCapture(hidden) },
        )
    }
    private val appFunctions by lazy { AppFunctionsBridge(ax) }
    private val voice: VoiceEngine? = runCatching {
        VoiceEngine(ax, this, { runCatching { ax.visibleLabels(40) }.getOrDefault(emptyList()) })
    }.getOrNull()
    private val matcher by lazy {
        val embedder = router.embedder
        SkillMatcher(embedder, SkillDistiller(embedder))
    }
    private val gate = ConfirmationGate()
    private val takeover = TakeoverController()
    private val audioManager by lazy { ax.getSystemService(AudioManager::class.java) }
    private val silence = SilenceTracker(AgentSettings.quietTimeoutSeconds(ax) * 1000L)
    private val kwsCooldown = BlindAppPolicy.KwsCooldown(600L)
    private val frameGate = FrameDiffGate()
    private val distiller by lazy { SkillDistiller(router.embedder) }
    private val main = android.os.Handler(Looper.getMainLooper())

    private var processJob: Job? = null
    private var distillJob: Job? = null
    private var countdownJob: Job? = null
    private var silenceJob: Job? = null
    @Volatile private var running = false
    @Volatile private var generation = 0L
    @Volatile private var micPausedForAction = false
    private var lastVoiceKey: String? = null
    private var pendingConfirm: PendingConfirm? = null
    private var vlmSummaries = mutableListOf<String>()
    private val recentTurns = ArrayDeque<RecentTurn>()
    private var currentGoal: String = ""
    private var currentForeground: String? = null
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
        overlay.setListener(this)
        overlay.setState(AgentOverlay.State.LISTENING, "Listening…", "")
        silence.start(SystemClock.uptimeMillis())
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
            if (ok) Log.i(TAG, "NPU pre-warm ready in ${SystemClock.elapsedRealtime() - started} ms (background)")
            else Log.i(TAG, "NPU pre-warm skipped in ${SystemClock.elapsedRealtime() - started} ms")
        }
        // Tick idle unloads and the configurable quiet auto-dismiss (default 12 s).
        silenceJob = scope.launch {
            while (running && isActive) {
                delay(250)
                runCatching { AgentModels.residency.tick() }
                val now = SystemClock.uptimeMillis()
                // Waiting on a confirmation or a user-paused mic is not active work:
                // let a long-unanswered gate or paused session auto-dismiss cleanly.
                val busy = (processJob?.isActive == true && pendingConfirm == null) || overlay.isTyping()
                if (busy || MediaSpeechGuard.shouldKeepSessionAlive(isMusicActive())) {
                    silence.onSpeech(now)
                    continue
                }
                if (silence.dismissIfSilent(now)) {
                    Log.i(TAG, "Quiet auto-dismiss after ${AgentSettings.quietTimeoutSeconds(ax)}s")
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
        recentTurns.clear()
        currentGoal = ""
        currentForeground = null
        speculativeSnapshots.clear()
        cancelInFlight()
        silenceJob?.cancel()
        scope.cancel()
        voice?.stop()
        // Free idle native model memory now, then close the engines that own it.
        runCatching { AgentModels.residency.unloadAll() }
        runCatching { npuVision.close() }
        runCatching { router.close() }
        runCatching { voice?.close() }
        runCatching { overlay.close() }
        onEnd?.invoke(reason)
    }

    // ---- Overlay callbacks -------------------------------------------------

    override fun onOverlayText(text: String) {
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
        submit(text)
    }

    override fun onMicTap() {
        val v = voice ?: return
        if (v.currentMode() == VoiceEngine.Mode.COMMAND && !v.isPaused() && !micPausedForAction) {
            v.stop()
            overlay.showTranscript("Mic off")
        } else {
            micPausedForAction = false
            when {
                v.currentMode() == VoiceEngine.Mode.COMMAND && v.isPaused() -> v.resumeCommandCapture()
                v.currentMode() != VoiceEngine.Mode.COMMAND -> v.startCommandCapture()
                else -> v.resumeCommandCapture()
            }
            silence.onSpeech(SystemClock.uptimeMillis())
            overlay.setState(AgentOverlay.State.LISTENING, "Listening…")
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

    override fun onSpeechActivity() {
        silence.onSpeech(SystemClock.uptimeMillis())
    }

    override fun onTranscript(text: String) {
        silence.onSpeech(SystemClock.uptimeMillis())
        val trimmed = text.trim()
        if (!running) return
        if (trimmed.isEmpty()) {
            overlay.setState(AgentOverlay.State.LISTENING, "Didn't catch that. Try again.", "")
            return
        }
        val filtered = MediaSpeechGuard.filter(
            trimmed,
            isMusicActive = isMusicActive(),
            headsetConnected = isHeadsetConnected(),
            pendingConfirmation = pendingConfirm != null,
        )
        if (filtered == null) {
            Log.d(TAG, "MediaSpeechGuard dropped speaker-media narration '${trimmed.take(40)}'")
            return
        }
        val command = filtered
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
        // Pause synchronously before SpeechRecognizer schedules its next restart.
        pauseMicForAction()
        scope.launch { submit(command) }
    }

    override fun onStatus(status: String) {
        scope.launch { if (running) overlay.showTranscript(status) }
    }

    /** Debug state for the debug-only ADB ContentProvider. */
    fun voiceModeName(): String = voice?.currentMode()?.name ?: VoiceEngine.Mode.NONE.name

    fun usingAudioSourcePipe(): Boolean = voice?.isUsingAudioSourcePipe() == true

    private fun isMusicActive(): Boolean = runCatching { audioManager?.isMusicActive == true }.getOrDefault(false)

    private fun isHeadsetConnected(): Boolean = runCatching {
        audioManager?.getDevices(AudioManager.GET_DEVICES_OUTPUTS)?.any { isHeadsetType(it.type) } == true
    }.getOrDefault(false)

    override fun onPartialTranscript(text: String) {
        val showPartial = MediaSpeechGuard.shouldShowPartial(
            text,
            isMusicActive = isMusicActive(),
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
            overlay.showTranscript(text)
        }
    }

    // ---- Human takeover / events ------------------------------------------

    fun onUserTouch() {
        val now = SystemClock.uptimeMillis()
        val signal = takeover.onUserTouch(now)
        speculativeSnapshots.clear()
        cancelInFlight()
        if (pendingConfirm != null) resolveConfirm(false)
        pauseMicForAction()
        overlay.clearFeedback()
        overlay.setState(AgentOverlay.State.DONE, "Paused", "")
        Log.i(TAG, "Human takeover cancel latency=${signal.latencyMs} ms active=${signal.cancelled} micPaused=$micPausedForAction")
    }

    fun onConfigurationChanged() {
        refreshVoiceMode(force = false)
    }

    fun onAccessibilityEvent(event: AccessibilityEvent) {
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED ||
            event.eventType == AccessibilityEvent.TYPE_WINDOWS_CHANGED ||
            event.eventType == AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED) {
            refreshVoiceMode(force = false)
            val pending = pendingConfirm
            if (pending != null && pending.packageName != null && pending.packageName != ax.foregroundPackage()) {
                resolveConfirm(false)
            }
        }
    }

    // ---- Input entry -------------------------------------------------------

    fun submit(rawText: String) {
        val text = rawText.trim()
        if (text.isEmpty() || !running) return
        if (SessionCommands.isStop(text)) {
            overlay.showTranscript(text)
            endSession("Stopped")
            return
        }
        cancelInFlight()
        pauseMicForAction()
        overlay.showTranscript(text)
        currentGoal = text
        currentForeground = ax.foregroundPackage()
        val token = takeover.beginAction(SystemClock.uptimeMillis())
        processJob = scope.launch {
            val started = SystemClock.elapsedRealtime()
            if (ax.isForegroundDenied()) {
                finish(token, false, "Blocked: restricted app.", "")
                return@launch
            }
            var foreground = ax.foregroundPackage()
            // Prefer RAM snapshots so the first command never queries contacts or SQLite on Main.
            val contacts = runCatching {
                ContactStore.snapshot(ax) ?: withContext(Dispatchers.IO) { ContactStore.get(ax) }
            }.getOrDefault(ContactIndex.EMPTY)
            val storedStore = runCatching { StoredIntentStore.get(ax) }.getOrNull()
            val storedIntents = runCatching {
                storedStore?.cached() ?: withContext(Dispatchers.IO) { storedStore?.all() ?: emptyList() }
            }.getOrDefault(emptyList())
            val instant = CommandParser.parse(text, storedIntents, contacts)
            val uiGoal = AccessibilityGoalParser.parse(text)
            val listNavSynonym = uiGoal == AccessibilityGoal.Next ||
                uiGoal == AccessibilityGoal.Previous || uiGoal == AccessibilityGoal.FirstItem
            // Accessibility-tree fast path runs BEFORE the NPU agent:
            // <50 ms, zero AI, zero screenshots. Tier 1A instant commands keep priority,
            // except "open the first one" in a list must not be hijacked by app matching.
            if ((instant == null || (instant is InstantCommand.OpenApp && listNavSynonym)) &&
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
                        val deadline = SystemClock.elapsedRealtime() + 1500
                        while (ax.foregroundPackage() != targetPkg && SystemClock.elapsedRealtime() < deadline) delay(80)
                    }
                    val rest = compound.rest
                    if (tryAccessibilityTapFastPath(rest, ax.foregroundPackage(), started, token)) return@launch
                    if (router.hasRouterModel) {
                        runRouter(text, ax.foregroundPackage(), started, token, PreOpened(compound.app, pre.startedApp))
                    } else {
                        finish(token, false, "NPU agent model is not installed.", "")
                    }
                    return@launch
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
            // Decide deterministic tiers first: zero-AI-first commands must not pay embedder cost.
            val preliminary = EscalationLadder.decide(
                rawText = text,
                foregroundPackage = foreground,
                hasCompiledSkill = false,
                hasTpuRouter = router.hasRouterModel,
                hasVlm = visionAvailable(),
                storedIntents = storedIntents,
                contacts = contacts,
            )
            var decision = preliminary
            var skillMatch: com.pixeldrive.agent.agent.skill.SkillMatch? = null
            if (EscalationLadder.requiresSkillLookup(preliminary) && !SecurityGuardrails.isDeniedPackage(foreground)) {
                skillMatch = withContext(Dispatchers.Default) { findSkillMatch(text, foreground) }
                if (skillMatch != null) {
                    decision = EscalationLadder.decide(
                        rawText = text,
                        foregroundPackage = foreground,
                        hasCompiledSkill = true,
                        hasTpuRouter = router.hasRouterModel,
                        hasVlm = visionAvailable(),
                        storedIntents = storedIntents,
                        contacts = contacts,
                    )
                }
            }
            // Irreversible external actions always pass through the confirm gate.
            if (decision.requiresConfirmation && decision.confirmation != null) {
                val approved = awaitConfirmation(decision.confirmation)
                if (!approved) {
                    finish(token, false, "Cancelled", "")
                    return@launch
                }
            }
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return@launch
            try {
                when (decision.tier) {
                    Tier.TIER1A_INSTANT -> runInstant(decision, text, foreground, started, token)
                    Tier.TIER0_BLIND -> runBlind(decision, started, token)
                    Tier.TIER1B_COMPILED -> {
                        val match = skillMatch
                        if (match == null) finish(token, false, "Skill match is missing.", "")
                        else runCompiled(match, text, started, token)
                    }
                    Tier.TIER1B_ROUTER -> runRouter(text, foreground, started, token)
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
            }
        }
    }

    private fun findSkillMatch(text: String, foreground: String?): com.pixeldrive.agent.agent.skill.SkillMatch? {
        return runCatching {
            val skills = store.all()
            if (skills.isEmpty()) return null
            matcher.findBest(text, foreground, versionCodeOf(foreground), skills)
        }.getOrNull()
    }

    private fun versionCodeOf(pkg: String?): Long {
        if (pkg == null) return -1L
        return runCatching {
            @Suppress("DEPRECATION")
            ax.packageManager.getPackageInfo(pkg, 0).longVersionCode
        }.getOrDefault(-1L)
    }

    // ---- Tier 1A -----------------------------------------------------------

    private suspend fun runInstant(decision: RouteDecision, text: String, foreground: String?, started: Long, token: Long) {
        overlay.setState(AgentOverlay.State.THINKING, null, null)
        val instant = decision.instant!!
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

    // ---- Tier 1B compiled skills / self-heal ------------------------------

    private suspend fun runCompiled(match: com.pixeldrive.agent.agent.skill.SkillMatch, goal: String, started: Long, token: Long) {
        overlay.setState(AgentOverlay.State.THINKING, "Replaying compiled skill…", null)
        val driver = AccessibilitySkillDriver(token)
        val healer = CameraVlmHealer(token)
        val executor = SelfHealingExecutor(store, driver, healer, clock = { SystemClock.elapsedRealtime() })
        val result = withContext(Dispatchers.IO) {
            executor.replay(match.skill, match.params, goal)
        }
        val elapsed = SystemClock.elapsedRealtime() - started
        val badge = if (result.usedTier2) "Healed · ${formatSeconds(elapsed)}" else "${result.stepsExecuted} step(s) · ${formatSeconds(elapsed)}"
        if (result.success) {
            finish(token, true, if (result.healed) "Skill healed and saved." else "Done", badge)
        } else {
            finish(token, false, "Skill replay stopped safely at step ${(result.haltedAtStep ?: 0) + 1}.", badge)
        }
    }

    private inner class AccessibilitySkillDriver(private val token: Long) : SkillUiDriver {
        private val confirmations = ConfirmationTracker()

        override fun snapshot(): UiSnapshot? = ax.snapshot()

        override fun isActive(): Boolean = takeover.isCurrent(token)

        override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
            if (!isActive()) return false
            val pkg = ax.foregroundPackage()
            if (SecurityGuardrails.isDeniedPackage(pkg) || ax.isForegroundDenied()) return false
            val action = step.action.uppercase()
            val node = resolved?.node
            if (node != null && SecurityGuardrails.isDeniedNode(node.isPassword, node.inputType, null, pkg)) return false
            val nodeRisk = node?.let {
                val text = listOfNotNull(it.text, it.contentDescription).joinToString(" ").ifBlank { null }
                ConfirmationPolicy.detectUi(text, it.viewId, pkg)
            }
            val risk = nodeRisk ?: when (action) {
                "TAP", "CLICK", "DOUBLE_TAP", "LONG_PRESS" -> {
                    val coord = step.anchors.filterIsInstance<StepAnchor.NormalizedCoord>().firstOrNull()
                    if (coord != null) ConfirmationPolicy.detectRiskyAt(ax.snapshot(), coord.x, coord.y, pkg) else null
                }
                "INTENT" -> ConfirmationPolicy.detectIntent(step.intentAction, step.intentData)
                "APP_FUNCTION" -> ConfirmationRequest(
                    ActionKind.OTHER_EXTERNAL,
                    "Run ${step.intentAction ?: "app function"}",
                    "app_function:${step.intentData.orEmpty()}",
                )
                else -> null
            }
            if (risk != null && confirmations.needsGate(risk)) {
                val ok = runBlocking { awaitConfirmation(risk) }
                if (!ok || !isActive()) return false
                confirmations.markConfirmed(risk)
            }
            if (node != null) overlay.flashNode(rectPx(node))
            if (!isActive()) return false
            return when (action) {
                "INTENT" -> {
                    val intentAction = step.intentAction ?: return false
                    val intent = Intent(intentAction).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    step.intentData?.let { intent.data = Uri.parse(it) }
                    runCatching { ax.startActivity(intent) }.isSuccess
                }
                "OPEN_APP" -> {
                    val name = renderTemplate(step.textTemplate ?: "", params)
                    tier1a.execute(InstantCommand.OpenApp(name)).success
                }
                "KEY" -> {
                    val key = renderTemplate(step.textTemplate ?: "", params).lowercase()
                    when (key) {
                        "back" -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                        "home" -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_HOME)
                        "enter", "tab", "delete", "backspace" -> typeKey(key)
                        "escape" -> ax.performGlobal(AccessibilityService.GLOBAL_ACTION_BACK)
                        else -> false
                    }
                }
                "TYPE" -> typeText(renderTemplate(step.textTemplate ?: "", params))
                "WAIT" -> {
                    val end = SystemClock.uptimeMillis() + (step.durationMs ?: 300).coerceIn(0, 3000)
                    while (SystemClock.uptimeMillis() < end) {
                        if (!isActive()) return false
                        Thread.sleep(minOf(25, maxOf(1, end - SystemClock.uptimeMillis())))
                    }
                    isActive()
                }
                "APP_FUNCTION" -> {
                    val function = step.intentAction ?: return false
                    val obj = runCatching { JSONObject(step.intentData ?: "") }.getOrNull() ?: return false
                    val targetPackage = obj.optString("package")
                    if (SecurityGuardrails.isDeniedPackage(targetPackage)) return false
                    val argsObj = obj.optJSONObject("args") ?: JSONObject()
                    val args = argsObj.keys().asSequence().associateWith { argsObj.optString(it) }
                    if (!isActive()) return false
                    runBlocking { appFunctions.execute(targetPackage, function, args).ok }
                }
                "TAP", "CLICK", "DOUBLE_TAP", "LONG_PRESS" -> {
                    val geometry = ax.currentGeometry()
                    if (node != null) {
                        val nodeInfo = ax.findNodeMatching(node)
                        val clicked = nodeInfo?.let { n ->
                            runCatching {
                                if (n.isClickable) n.performAction(AccessibilityNodeInfo.ACTION_CLICK) else false
                            }.getOrDefault(false)
                        } ?: false
                        if (clicked && isActive()) return true
                    }
                    val coord = step.anchors.filterIsInstance<StepAnchor.NormalizedCoord>().firstOrNull()
                        ?: node?.bounds?.let { StepAnchor.NormalizedCoord(it.centerX, it.centerY) }
                        ?: return false
                    val pt = CoordinateMapper.toPixels(coord.x, coord.y, geometry) ?: return false
                    val g = ax.currentGeometry()
                    val pkgNow = ax.foregroundPackage()
                    if (SecurityGuardrails.isDeniedPackage(pkgNow) || ax.isForegroundDenied()) return false
                    if (pkgNow.isNullOrBlank() || g.width != geometry.width || g.height != geometry.height ||
                        g.rotation != geometry.rotation || g.left != geometry.left || g.top != geometry.top) return false
                    overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                    when (action) {
                        "DOUBLE_TAP" -> dispatchDoubleTapBlocking(pt.x.toFloat(), pt.y.toFloat())
                        "LONG_PRESS" -> dispatchTapBlocking(pt.x.toFloat(), pt.y.toFloat(), 600)
                        else -> dispatchTapBlocking(pt.x.toFloat(), pt.y.toFloat())
                    }
                }
                "SWIPE" -> {
                    val coords = step.anchors.filterIsInstance<StepAnchor.NormalizedCoord>()
                    if (coords.size < 2) return false
                    val geometry = ax.currentGeometry()
                    val from = CoordinateMapper.toPixels(coords[0].x, coords[0].y, geometry) ?: return false
                    val to = CoordinateMapper.toPixels(coords[1].x, coords[1].y, geometry) ?: return false
                    dispatchSwipeBlocking(from.x.toFloat(), from.y.toFloat(), to.x.toFloat(), to.y.toFloat(), step.durationMs ?: 220)
                }
                else -> false
            }
        }

        override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long): Boolean {
            val deadline = SystemClock.uptimeMillis() + timeoutMs
            while (true) {
                if (!isActive()) return false
                val snap = ax.snapshot()
                if (snap != null && predicate(snap)) return true
                if (SystemClock.uptimeMillis() >= deadline) return false
                Thread.sleep(50)
            }
        }
    }

    private inner class CameraVlmHealer(private val token: Long) : Tier2Healer {
        override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
            if (!takeover.isCurrent(token)) return HealResult.Failed
            if (!visionAvailable()) return HealResult.Failed
            return runBlocking { healSuspend(skill, failedStepIndex, goal, token) }
        }
    }

    private suspend fun healSuspend(skill: Skill, failedStepIndex: Int, goal: String, token: Long): HealResult {
        if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(ax.foregroundPackage())) return HealResult.Failed
        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return HealResult.Failed
        visionReset()
        val confirmations = ConfirmationTracker()
        val newSteps = mutableListOf<SkillStep>()
        for (i in 0 until MAX_VLM_STEPS) {
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return HealResult.Failed
            val frame = awaitSettledFrame() ?: return HealResult.Failed
            val snapshot = withContext(Dispatchers.IO) { ax.snapshot() }
            if (snapshot == null || SecurityGuardrails.isDeniedPackage(snapshot.packageName) || ax.isForegroundDenied()) {
                frame.bitmap.recycle()
                return HealResult.Failed
            }
            val raw = callVision(
                goal = "$goal (self-heal from step ${failedStepIndex + 1})",
                summary = newSteps.joinToString("; ") { it.action },
                snapshot = snapshot,
                screenshot = frame.bitmap,
                guide = false,
            )
            frame.bitmap.recycle()
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return HealResult.Failed
            val action = AgentActionParser.parse(raw ?: return HealResult.Failed) ?: return HealResult.Failed
            if (action is AgentAction.Done || action is AgentAction.Answer) {
                val after = withContext(Dispatchers.IO) { ax.snapshot() } ?: return HealResult.Failed
                if (newSteps.isEmpty()) return HealResult.Failed
                return if (!SecurityGuardrails.isDeniedPackage(after.packageName) &&
                    (after.packageName == skill.targetPackage || after.packageName.isNotBlank())) HealResult.Healed(newSteps)
                else HealResult.Failed
            }
            val targetNode = targetNodeAt(action, snapshot)
            if (targetNode != null) {
                if (SecurityGuardrails.isDeniedNode(targetNode.isPassword, targetNode.inputType, null, snapshot.packageName)) {
                    return HealResult.Failed
                }
            }
            val risk = targetNode?.let {
                val text = listOfNotNull(it.text, it.contentDescription).joinToString(" ").ifBlank { null }
                ConfirmationPolicy.detectUi(text, it.viewId, snapshot.packageName)
            } ?: when (action) {
                is AgentAction.Tap -> ConfirmationPolicy.detectRiskyAt(snapshot, action.x, action.y)
                is AgentAction.DoubleTap -> ConfirmationPolicy.detectRiskyAt(snapshot, action.x, action.y)
                is AgentAction.LongPress -> ConfirmationPolicy.detectRiskyAt(snapshot, action.x, action.y)
                else -> null
            }
            if (risk != null && confirmations.needsGate(risk)) {
                if (!awaitConfirmation(risk)) return HealResult.Failed
                confirmations.markConfirmed(risk)
            }
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return HealResult.Failed
            val step = agentActionToSkillStep(action, i, snapshot) ?: return HealResult.Failed
            if (!executeAgentAction(action, snapshot, showFeedback = true, captureState = frame.state)) return HealResult.Failed
            newSteps.add(step)
            delay(260)
        }
        return HealResult.Failed
    }

    private fun agentActionToSkillStep(action: AgentAction, index: Int, snapshot: UiSnapshot?): SkillStep? {
        val t = TrajectoryMapper.fromAction(action, snapshot)
        val actionName = when (action) {
            is AgentAction.DoubleTap -> "DOUBLE_TAP"
            is AgentAction.LongPress -> "LONG_PRESS"
            else -> t.action
        }
        val anchors = buildList {
            if (action is AgentAction.AppFunction) {
                if (t.intentAction != null) add(StepAnchor.IntentAction(t.intentAction, t.intentData))
            }
            if (t.viewId != null || t.contentDescription != null || t.className != null || t.anchorText != null) {
                add(StepAnchor.NodeAnchor(t.viewId, t.contentDescription, t.className, t.anchorText))
            }
            if (action is AgentAction.Swipe) {
                t.x?.let { x -> t.y?.let { y -> add(StepAnchor.NormalizedCoord(x, y)) } }
                t.toX?.let { x -> t.toY?.let { y -> add(StepAnchor.NormalizedCoord(x, y)) } }
            } else if (t.x != null && t.y != null) {
                add(StepAnchor.NormalizedCoord(t.x, t.y))
            }
        }
        if (anchors.isEmpty() && action !is AgentAction.TypeText && action !is AgentAction.Key &&
            action !is AgentAction.OpenApp && action !is AgentAction.Wait && action !is AgentAction.AppFunction) return null
        return SkillStep(
            id = "healed_${index + 1}",
            action = actionName,
            anchors = anchors,
            textTemplate = t.textTemplate,
            intentAction = t.intentAction,
            intentData = t.intentData,
            durationMs = t.durationMs,
            pre = StepPreCondition(
                expectedPackage = t.prePackage ?: snapshot?.packageName,
                requiredAnchor = anchors.firstOrNull { it is StepAnchor.NodeAnchor },
                expectedWindowHash = t.preWindowHash,
            ),
            post = StepPostCondition(
                expectedPackage = t.prePackage ?: snapshot?.packageName,
                expectedWindowHash = t.postWindowHash,
            ),
        )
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
        var lastForeground = foreground
        var steps = 0
        var lookCount = 0
        val lookUsedScreens = mutableSetOf<String>()
        var lastUnchangedTapKey: String? = null
        var lastUnchangedTapScreen: String? = null
        var unchangedTapRepeats = 0
        if (preOpened != null) {
            steps = 1
            history.add("1. open_app ${preOpened.app.take(32)} -> ok")
            trajectory.add(TrajectoryStep(
                action = "OPEN_APP",
                textTemplate = preOpened.app,
                prePackage = foreground,
                postPackage = preOpened.packageName ?: ax.foregroundPackage(),
            ))
        }
        fun badge(extra: Int = 0): String = "NPU · ${maxOf(1, steps + extra)} step(s) · ${formatSeconds(SystemClock.elapsedRealtime() - started)}"

        fun resetUnchangedTaps() {
            lastUnchangedTapKey = null
            lastUnchangedTapScreen = null
            unchangedTapRepeats = 0
        }

        suspend fun afterActionNodes(waitMs: Long): Pair<String, List<PickNode>> {
            delay(waitMs)
            val fgAfter = ax.foregroundPackage() ?: lastForeground
            val postNodes = awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
            return screenSignatureOf(fgAfter, postNodes) to postNodes
        }

        suspend fun afterActionSignature(waitMs: Long): String = afterActionNodes(waitMs).first

        fun switchEffect(before: PickNode, afterNodes: List<PickNode>): String? {
            val beforeChecked = before.checked ?: return null
            val after = afterNodes.firstOrNull { it.checked != null && it.label == before.label && it.kind == before.kind }
                ?: afterNodes.firstOrNull { it.checked != null && it.label == before.label }
                ?: return null
            val afterChecked = after.checked ?: return null
            if (afterChecked == beforeChecked) return null
            return "${if (beforeChecked) "on" else "off"}->${if (afterChecked) "on" else "off"}"
        }

        /** Switch taps poll briefly so checked-state updates and Activity redraws settle. */
        suspend fun afterSwitchNodes(before: PickNode, beforeSig: String): Pair<String, List<PickNode>> {
            delay(AgentLoopPolicy.SWITCH_SETTLE_INITIAL_MS)
            var elapsed = AgentLoopPolicy.SWITCH_SETTLE_INITIAL_MS
            var previousSig: String? = null
            var stablePolls = 0
            var fgAfter = ax.foregroundPackage() ?: lastForeground
            var postNodes = awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
            var sig = screenSignatureOf(fgAfter, postNodes)
            while (true) {
                val switchChanged = switchEffect(before, postNodes) != null
                val changedFromBefore = sig != beforeSig
                val stable = if (previousSig != null && sig == previousSig) stablePolls + 1 else 0
                if (AgentLoopPolicy.stopSwitchSettle(elapsed, switchChanged, changedFromBefore, stable)) break
                stablePolls = stable
                previousSig = sig
                delay(AgentLoopPolicy.SWITCH_SETTLE_POLL_MS)
                elapsed += AgentLoopPolicy.SWITCH_SETTLE_POLL_MS
                fgAfter = ax.foregroundPackage() ?: lastForeground
                postNodes = awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
                sig = screenSignatureOf(fgAfter, postNodes)
            }
            return sig to postNodes
        }

        suspend fun executeLook(summary: String): LookOutcome {
            if (!visionAvailable()) return LookOutcome.Failed("vision unavailable")
            val frame = awaitSettledFrame() ?: return LookOutcome.Failed("no screen frame")
            val snapshot = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() }
            if (snapshot == null || SecurityGuardrails.isDeniedPackage(snapshot.packageName) || ax.isForegroundDenied()) {
                frame.bitmap.recycle()
                return LookOutcome.Failed("blocked or no snapshot")
            }
            val raw = try {
                callVision(text, summary, snapshot, frame.bitmap, guide = false)
            } finally {
                frame.bitmap.recycle()
            }
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return LookOutcome.Stop
            val action = AgentActionParser.parse(raw ?: "") ?: return LookOutcome.Failed("invalid visual action")
            Log.i(TAG, "NPU look action=$action raw=${raw?.replace("\n", " ")?.take(300)}")
            when (action) {
                is AgentAction.Answer -> return LookOutcome.Answered(action.text, done = false)
                is AgentAction.AskUser -> return LookOutcome.Answered(action.text, done = false)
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
                    finish(token, false, "Cancelled", "")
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
            val postSig = afterActionSignature(waitMs)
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
                        finish(token, true, "Answered", badge())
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
            val fgNow = ax.foregroundPackage()
            if (ax.isForegroundDenied() || SecurityGuardrails.isDeniedPackage(fgNow)) {
                finish(token, false, "Blocked: restricted app.", "")
                return
            }
            if (fgNow != null) lastForeground = fgNow
            val nodes = if (informational) emptyList() else awaitNpuNodes(NpuAgentPrompt.MAX_ELEMENTS)
            val screenSignature = screenSignatureOf(fgNow ?: lastForeground, nodes)
            Log.d(TAG, "NPU elements=${nodes.joinToString("; ") { "${it.index}:${it.label.replace('\n', ' ')}[${it.kind}${it.checked?.let { c -> if (c) " on" else " off" } ?: ""}]" }.take(300)}")
            overlay.setState(AgentOverlay.State.THINKING, "NPU step ${steps + 1}…", null)
            val phoneState = PhoneState(
                foregroundPackage = lastForeground,
                keyboardVisible = runCatching { ax.keyboardVisible() }.getOrDefault(false),
                focusedElement = runCatching { ax.focusedElementLabel() }.getOrNull(),
            )
            val unclearSingleWord = steps == 0 && history.isEmpty() && !informational &&
                NpuAgentPrompt.isUnclearSingleWord(text, nodes, installed)
            val pick = if (unclearSingleWord) {
                RouterPick.Ask("What do you mean?")
            } else {
                router.agentStep(
                    text, lastForeground, nodes, history, installed, recentTurns.toList(), phoneState,
                )
            }
            Log.i(
                TAG,
                "NPU step=${steps + 1} pick=$pick nodes=${nodes.size} error=${router.lastError()} foreground=$lastForeground" +
                    if (unclearSingleWord) " unclearSingleWord=true"
                    else " promptChars=${router.lastPromptChars} warmReuse=${router.lastWarmReuse}",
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
                                delay(220)
                            }
                        }
                        is LookOutcome.Failed -> delay(100)
                    }
                }
                is RouterPick.Done -> {
                    val message = AgentLoopPolicy.doneMessage(pick)
                    if (message != "Done") overlay.showAnswer(message, append = false)
                    if (steps > 0 && takeover.isCurrent(token)) compileNpuSkill(text, trajectory)
                    finish(token, true, message, badge(extra = 1))
                    return
                }
                is RouterPick.Ask -> {
                    overlay.showAnswer(pick.text, append = false)
                    finish(token, true, "Question", badge())
                    return
                }
                is RouterPick.Answer -> {
                    overlay.showAnswer(pick.text, append = false)
                    finish(token, true, "Answered", badge())
                    return
                }
                is RouterPick.Invalid -> {
                    steps++
                    history.add("$steps. invalid -> failed: ${pick.reason}")
                    Log.i(TAG, "NPU invalid pick: ${pick.reason}")
                    delay(80)
                }
                is RouterPick.Tap -> {
                    val node = resolveNpuTap(pick, nodes)
                    if (node == null) {
                        steps++
                        history.add("$steps. tap [${pick.label ?: pick.index}] -> invalid index; use an index from Elements")
                        continue
                    }
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val tapLabel = node.label.replace('\n', ' ').take(40)
                    val risk = ConfirmationPolicy.detectUi(node.label, node.viewId, fgBefore)
                    if (risk != null && confirmations.needsGate(risk)) {
                        val approved = awaitConfirmation(risk)
                        if (!approved) {
                            finish(token, false, "Cancelled", "")
                            return
                        }
                        confirmations.markConfirmed(risk)
                        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
                    }
                    val geometry = ax.currentGeometry()
                    val pt = CoordinateMapper.toPixels(node.bounds.centerX, node.bounds.centerY, geometry)
                    if (pt == null) {
                        steps++
                        history.add("$steps. tap [${node.index}] $tapLabel -> failed: no bounds")
                        continue
                    }
                    overlay.setState(AgentOverlay.State.ACTING, tapStatus(node), null)
                    overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                    val ok = dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                    steps++
                    if (!ok) {
                        history.add("$steps. tap [${node.index}] $tapLabel -> failed")
                        continue
                    }
                    val (postSig, postNodes) = if (AgentLoopPolicy.isSwitchNode(node.kind, node.checked)) {
                        afterSwitchNodes(node, screenSignature)
                    } else {
                        afterActionNodes(340)
                    }
                    val changed = postSig != screenSignature
                    val switchChange = switchEffect(node, postNodes)
                    val effect = buildString {
                        append(if (changed) "screen changed" else "screen unchanged")
                        if (switchChange != null) {
                            append(", switch ").append(switchChange)
                            append(", state now ").append(switchChange.substringAfter("->"))
                        }
                    }
                    history.add("$steps. tap [${node.index}] $tapLabel -> ok ($effect)")
                    Log.i(TAG, "NPU tap [${node.index}] '$tapLabel' -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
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
                    val node = pick.index?.let { idx -> nodes.firstOrNull { it.index == idx } }
                    if (node != null) {
                        val geometry = ax.currentGeometry()
                        val pt = CoordinateMapper.toPixels(node.bounds.centerX, node.bounds.centerY, geometry)
                        if (pt != null) {
                            overlay.setState(AgentOverlay.State.ACTING, "Tapping ${node.label.replace(Regex("\\s+"), " ").trim().take(40)}", null)
                            dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                            delay(100)
                        }
                    }
                    var ok = withContext(Dispatchers.Default) { ax.accessibilityType(typedText) }
                    if (!ok) ok = typeText(typedText)
                    if (!ok) {
                        delay(120)
                        ok = withContext(Dispatchers.Default) { ax.accessibilityType(typedText) } || typeText(typedText)
                    }
                    steps++
                    val shown = typedText.replace('\n', ' ').take(32)
                    resetUnchangedTaps()
                    if (!ok) {
                        history.add("$steps. type '$shown' -> failed")
                        continue
                    }
                    val postSig = afterActionSignature(260)
                    val changed = postSig != screenSignature
                    val effect = if (changed) "screen changed" else "screen unchanged"
                    history.add("$steps. type '$shown' -> ok ($effect)")
                    Log.i(TAG, "NPU type '$shown' -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    val pkg = ax.foregroundPackage() ?: lastForeground
                    trajectory.add(TrajectoryStep(action = "TYPE", textTemplate = typedText, prePackage = pkg, postPackage = pkg))
                }
                is RouterPick.Scroll -> {
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val ok = performScroll(pick.direction)
                    steps++
                    resetUnchangedTaps()
                    if (!ok) {
                        history.add("$steps. scroll ${pick.direction} -> failed")
                        continue
                    }
                    val postSig = afterActionSignature(280)
                    val changed = postSig != screenSignature
                    val effect = if (changed) "screen changed" else "screen unchanged"
                    history.add("$steps. scroll ${pick.direction} -> ok ($effect)")
                    Log.i(TAG, "NPU scroll ${pick.direction} -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
                    trajectory.add(scrollTrajectoryStep(pick.direction, fgBefore, ax.foregroundPackage()))
                }
                is RouterPick.OpenApp -> {
                    val fgBefore = ax.foregroundPackage() ?: lastForeground
                    val result = withContext(Dispatchers.Default) { tier1a.execute(InstantCommand.OpenApp(pick.app)) }
                    steps++
                    resetUnchangedTaps()
                    if (!result.success) {
                        history.add("$steps. open_app ${pick.app.take(32)} -> failed: ${result.message.take(60)}")
                        delay(120)
                        continue
                    }
                    delay(650)
                    val postSig = afterActionSignature(60)
                    val changed = postSig != screenSignature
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
                        continue
                    }
                    val postSig = afterActionSignature(260)
                    val changed = postSig != screenSignature
                    val effect = if (changed) "screen changed" else "screen unchanged"
                    history.add("$steps. back -> ok ($effect)")
                    Log.i(TAG, "NPU back -> ok ($effect) in ${SystemClock.elapsedRealtime() - started} ms")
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
                        continue
                    }
                    val postSig = afterActionSignature(260)
                    val changed = postSig != screenSignature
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

    /** Compile a verified NPU multi-step trajectory into the local SQLite SkillStore. */
    private suspend fun compileNpuSkill(goal: String, trajectory: List<TrajectoryStep>) {
        if (trajectory.isEmpty()) return
        runCatching {
            val snap = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() } ?: return
            val pkg = snap.packageName
            if (pkg.isBlank() || SecurityGuardrails.isDeniedPackage(pkg) || ax.isForegroundDenied()) return
            val verified = VerifiedTrajectory(
                goal = goal,
                targetPackage = pkg,
                versionCode = snap.versionCode,
                steps = trajectory.toList(),
                finalStateVerified = true,
                paramSchema = emptyList(),
                canonicalIntent = null,
                intentTemplates = listOf(goal),
            )
            val skill = distiller.distill(verified) ?: return
            if (store.all().none { it.canonicalIntent == skill.canonicalIntent && it.targetPackage == skill.targetPackage }) {
                store.save(skill)
                Log.i(TAG, "Compiled NPU skill id=${skill.skillId} steps=${skill.steps.size} package=$pkg")
            }
        }.onFailure { Log.w(TAG, "NPU skill compile failed: ${it.javaClass.simpleName}: ${it.message}") }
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
            overlay.showGuide(RectF(nodeRect), target.take(18))
            val elapsed = SystemClock.elapsedRealtime() - started
            finish(token, true, "Here is $target.", "Guide · $elapsed ms", keepFeedback = true)
            return
        }
        if (!visionAvailable()) {
            finish(token, false, "Could not find \"$target\" on this screen.", "")
            return
        }
        val frame = awaitSettledFrame()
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
        val raw = callVision("Where is $target?", "", snapshot, frame.bitmap, guide = true)
        frame.bitmap.recycle()
        if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
        val parsed = AgentActionParser.parse(raw ?: "")
        val action = when (parsed) {
            is AgentAction.Tap -> AgentAction.Guide(target.take(24), parsed.x, parsed.y)
            is AgentAction.DoubleTap -> AgentAction.Guide(target.take(24), parsed.x, parsed.y)
            else -> parsed
        }
        val elapsed = SystemClock.elapsedRealtime() - started
        if (action is AgentAction.Guide) {
            val geometry = ax.currentGeometry()
            val pt = action.x?.let { CoordinateMapper.toPixels(it, action.y ?: 500, geometry) }
            if (pt != null) {
                val r = 56 * ax.resources.displayMetrics.density
                overlay.showGuide(RectF(pt.x - r, pt.y - r, pt.x + r, pt.y + r), action.label.ifBlank { target.take(18) })
            }
            if (pt != null) finish(token, true, "Here is $target.", "Guide · ${formatSeconds(elapsed)}", keepFeedback = true)
            else finish(token, false, "Model did not give a location.", "Guide · ${formatSeconds(elapsed)}")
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
                val match = found ?: return false
                val scanMs = SystemClock.elapsedRealtime() - scanStarted
                val risk = ConfirmationPolicy.detectUi(match.label, null, foreground)
                if (risk != null) {
                    val approved = awaitConfirmation(risk)
                    if (!approved) { finish(token, false, "Cancelled", ""); return true }
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return true
                }
                if (intent.desiredOn != null && match.checkable && match.checked != null && match.checked == intent.desiredOn) {
                    val elapsed = SystemClock.elapsedRealtime() - started
                    finish(token, true, if (intent.desiredOn) "Already on" else "Already off", "Accessibility · $elapsed ms")
                    return true
                }
                val cx = match.rect.exactCenterX()
                val cy = match.rect.exactCenterY()
                val ok = dispatchTapAwait(cx, cy)
                val elapsed = SystemClock.elapsedRealtime() - started
                if (ok) overlay.showTapRing(cx, cy)
                Log.i(TAG, "Accessibility tap '${intent.label}' matched='${match.label}' switch=${intent.preferSwitch} rect=${match.rect.left},${match.rect.top},${match.rect.right},${match.rect.bottom} scan=${scanMs}ms ok=$ok in $elapsed ms")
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
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val pick = ListNavigation.pickFirst(nodes) ?: return false
                val geometry = ax.currentGeometry()
                val pt = CoordinateMapper.toPixels(pick.bounds.centerX, pick.bounds.centerY, geometry) ?: return false
                val ok = dispatchTapAwait(pt.x.toFloat(), pt.y.toFloat())
                if (ok) overlay.showTapRing(pt.x.toFloat(), pt.y.toFloat())
                val elapsed = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "Accessibility first item '${pick.label}' ok=$ok in $elapsed ms")
                finish(token, ok, if (ok) "Opened ${pick.label}" else "Could not open the first item.", "Accessibility · $elapsed ms")
                true
            }
            is AccessibilityGoal.Next -> {
                val nodes = withContext(Dispatchers.Default) {
                    runCatching { ax.interactiveNodes(40) }.getOrDefault(emptyList())
                }
                val verticalFeed = BlindApp.forPackage(ax.foregroundPackage()) != null
                val control = nodes.firstOrNull { it.kind == "tap" && ListNavigation.isNextControlLabel(it.label) }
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
                    if (!tapCameraControl(match, "shutter")) return fail("Could not take the photo.")
                    tookPhoto = true
                    delay(1400)
                    Log.i(TAG, "Camera sequence shutter captured in ${SystemClock.elapsedRealtime() - started} ms")
                }
                CameraAction.DELETE_LAST_PHOTO -> {
                    if (!tookPhoto) return fail("I only delete a photo I just took.")
                    val request = ConfirmationPolicy.detect(goal)
                        ?: ConfirmationRequest(ActionKind.DELETE, "Delete", goal)
                    val approved = awaitConfirmation(request)
                    if (!approved) {
                        Log.i(TAG, "Camera sequence delete cancelled after photo capture")
                        finish(token, false, "Cancelled", badge())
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
        if (confirm != null) {
            if (!tapCameraControl(confirm, "gallery delete confirm")) return false
            Log.i(TAG, "Camera sequence delete confirm='${confirm.label.take(40)}'")
        } else {
            Log.i(TAG, "Camera sequence delete had no confirmation dialog")
        }
        delay(650)
        return true
    }

    private suspend fun performScroll(direction: String): Boolean {
        val g = ax.currentGeometry()
        val cx = g.left + g.width / 2f
        val cy = g.top + g.height / 2f
        val dx = g.width * 0.22f
        val dy = g.height * 0.20f
        val (x1, y1, x2, y2) = when (direction.lowercase()) {
            // Content follows the finger: scroll down means swipe up.
            "up" -> listOf(cx, cy - dy, cx, cy + dy)
            "down" -> listOf(cx, cy + dy, cx, cy - dy)
            "right" -> listOf(cx + dx, cy, cx - dx, cy)
            "left" -> listOf(cx - dx, cy, cx + dx, cy)
            else -> return false
        }
        return dispatchSwipeBlocking(x1, y1, x2, y2, 240)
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
        var lastMessage = "Done"
        for (stepIndex in 0 until MAX_VLM_STEPS) {
            if (!kotlinx.coroutines.currentCoroutineContext().isActive || !takeover.isCurrent(token)) return
            val frame = awaitSettledFrame() ?: run {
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
            val raw = callVision(goal, summary, snapshot, frame.bitmap, guide = false)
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
                            finish(token, false, "Cancelled", "")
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
                    trajectory.recordStep(action, snap, postSnap)
                }
            }
        }
        val elapsed = SystemClock.elapsedRealtime() - started
        // Compile a skill only after final-state verification (never aborted/failed runs).
        var refine: Pair<VerifiedTrajectory, Skill>? = null
        if (finalVerified && trajectory.isNotEmpty() && takeover.isCurrent(token)) {
            runCatching {
                val snap = withContext(Dispatchers.IO) { runCatching { ax.snapshot() }.getOrNull() }
                if (snap != null && !SecurityGuardrails.isDeniedPackage(snap.packageName) && !ax.isForegroundDenied()) {
                    val verified = VerifiedTrajectory(
                        goal = goal,
                        targetPackage = snap.packageName,
                        versionCode = snap.versionCode,
                        steps = trajectory.steps,
                        finalStateVerified = true,
                        paramSchema = emptyList(),
                        canonicalIntent = null, // distiller canonicalises numbers for reuse and dedupe
                        intentTemplates = listOf(goal),
                    )
                    val skill = distiller.distill(verified)
                    if (skill != null && store.all().none { it.canonicalIntent == skill.canonicalIntent && it.targetPackage == skill.targetPackage }) {
                        store.save(skill)
                        refine = verified to skill
                    }
                }
            }
        }
        val badge = "${maxOf(1, trajectory.size)} step(s) · ${formatSeconds(elapsed)}"
        finish(token, finalVerified || lastMessage == "Answered", lastMessage, badge,
            keepFeedback = lastMessage == "Here")
        val pendingRefine = refine
        if (pendingRefine != null && router.hasRouterModel) {
            scheduleDistillRefinement(goal, pendingRefine.first, pendingRefine.second)
        }
    }

    /** Background Gemma 4 E2B refinement once the interaction is idle; deterministic skill stays valid on failure. */
    private fun scheduleDistillRefinement(goal: String, trajectory: VerifiedTrajectory, skill: Skill) {
        if (!running) return
        distillJob?.cancel()
        distillJob = scope.launch {
            delay(1200)
            if (!running || takeover.isActive() || processJob?.isActive == true || pendingConfirm != null) return@launch
            val suggestion = runCatching { router.suggestSkillDistillation(goal, trajectory) }.getOrNull() ?: return@launch
            val refinedTrajectory = SkillDistiller.applySuggestion(trajectory, suggestion)
            val refined = runCatching { distiller.distill(refinedTrajectory) }.getOrNull() ?: return@launch
            val existing = store.all().firstOrNull { it.skillId == skill.skillId } ?: return@launch
            store.update(refined.copy(
                skillId = existing.skillId,
                useCount = existing.useCount,
                successCount = existing.successCount,
                healCount = existing.healCount,
                createdAt = existing.createdAt,
                lastUsedAt = existing.lastUsedAt,
            ))
        }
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
    ): String? {
        return withContext(Dispatchers.IO) {
            val started = SystemClock.elapsedRealtime()
            if (!npuVisionSelected()) return@withContext null
            val prompt = LiteRtVisionEngine.buildPrompt(goal, summary, snapshot, guide)
            val generated = AgentModels.scheduler.runExclusive(BusTask.TPU_VISION) {
                npuVision.generate(prompt, screenshot, maxTokens, snapshot)
            }
            val reply = generated?.trim()
            Log.i(
                TAG,
                "VLM ${SystemClock.elapsedRealtime() - started} ms engine=Gemma4-E2B-NPU ${npuVision.backendSummary()} prompt=${prompt.length} generated=${generated?.take(100)} reply=${reply?.take(140)}",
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
                val x = when (action) { is AgentAction.Tap -> action.x; is AgentAction.DoubleTap -> action.x; is AgentAction.LongPress -> action.x; else -> 0 }
                val y = when (action) { is AgentAction.Tap -> action.y; is AgentAction.DoubleTap -> action.y; is AgentAction.LongPress -> action.y; else -> 0 }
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
                val cx = geometry.left + geometry.width / 2
                val cy = geometry.top + geometry.height / 2
                val unit = geometry.width / 10f
                val (dx, dy) = when (action.direction) {
                    "up" -> 0f to 4f
                    "left" -> -2f to 0f
                    "right" -> 2f to 0f
                    else -> 0f to -4f
                }
                val x2 = (cx + dx * unit).coerceIn(geometry.left.toFloat(), (geometry.right - 1).toFloat())
                val y2 = (cy + dy * unit).coerceIn(geometry.top.toFloat(), (geometry.bottom - 1).toFloat())
                val ok = dispatchSwipeBlocking(cx.toFloat(), cy.toFloat(), x2, y2, 400)
                Log.i(TAG, "Dispatch Scroll ${action.direction} ($cx,$cy)->($x2,$y2) ok=$ok")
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

    private data class CapturedFrame(val bitmap: Bitmap, val state: CaptureState)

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

    private suspend fun awaitSettledFrame(): CapturedFrame? {
        suspend fun captureOnce(): Pair<Bitmap, CaptureState>? {
            val geometry = ax.currentGeometry()
            var pkg = ax.foregroundPackage()
            var waits = 0
            while (pkg == null && waits < 4) {
                Thread.sleep(40)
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
            val bitmap = grabScreenBitmap() ?: run { Log.w(TAG, "No screen frame for $pkg"); return null }
            return bitmap to CaptureState(pkg, geometry, geometry.rotation, SystemClock.uptimeMillis())
        }
        overlay.setHiddenForCapture(true)
        try {
            delay(40)
            val pair = withContext(Dispatchers.IO) { captureOnce() } ?: return null
            val current = pair.first
            val state = pair.second
            // On-demand accessibility screenshots are rate-limited, so take exactly one frame per step.
            frameGate.submit(graySample(current))
            frameGate.reset()
            val longEdge = maxOf(current.width, current.height)
            if (longEdge <= 768) return CapturedFrame(current, state)
            val scale = 768f / longEdge
            val scaled = Bitmap.createScaledBitmap(current, (current.width * scale).toInt().coerceAtLeast(1),
                (current.height * scale).toInt().coerceAtLeast(1), true)
            current.recycle()
            return CapturedFrame(scaled, state)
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
            delay(100)
            val ok = withTimeoutOrNull(1600) {
                suspendCancellableCoroutine<Boolean> { cont ->
                    val accepted = ax.dispatchTap(x, y, durationMs) { result ->
                        if (cont.isActive) cont.resume(result)
                    }
                    Log.i(TAG, "dispatchTap ($x,$y) accepted=$accepted")
                    if (!accepted && cont.isActive) cont.resume(false)
                }
            } ?: false
            delay(120)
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
            main.post {
                pendingConfirm?.let { old ->
                    if (old.continuation.isActive) old.continuation.resume(false)
                }
                pendingConfirm = PendingConfirm(request, cont, foreground)
                val autoSeconds = AgentSettings.autoConfirmSeconds(ax).takeIf { it > 0 }
                gate.request(request, autoSeconds)
                val prompt = ConfirmationPolicy.prompt(request.actionLabel)
                Log.i(TAG, "ConfirmationGate shown: ${request.kind} action='${request.actionLabel}' package=$foreground source='${request.sourceText.take(80)}'")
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
                cont.invokeOnCancellation {
                    if (pendingConfirm?.continuation === cont) {
                        pendingConfirm = null
                        countdownJob?.cancel()
                        gate.cancel()
                        overlay.hideConfirm()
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
        overlay.hideConfirm()
        overlay.setState(if (approved) AgentOverlay.State.THINKING else AgentOverlay.State.DONE,
            if (approved) "Confirmed" else "Cancelled", null)
        if (approved) pauseMicForAction()
        if (pending.continuation.isActive) pending.continuation.resume(approved)
    }

    // ---- Helpers -----------------------------------------------------------

    private fun cancelInFlight() {
        generation++
        processJob?.cancel()
        processJob = null
        distillJob?.cancel()
        distillJob = null
        if (Looper.myLooper() == Looper.getMainLooper()) {
            runCatching { npuVision.abort() }
        } else {
            main.post { runCatching { npuVision.abort() } }
        }
        overlay.clearFeedback()
    }

    private fun finish(token: Long, success: Boolean, message: String, badge: String, keepFeedback: Boolean = false) {
        if (!takeover.isCurrent(token)) return
        val goal = currentGoal
        if (goal.isNotBlank()) {
            val outcome = (if (success) "ok: " else "failed: ") +
                message.replace(Regex("\\s+"), " ").trim().take(80)
            recentTurns.addLast(RecentTurn(goal.take(160), ax.foregroundPackage() ?: currentForeground, outcome))
            while (recentTurns.size > 3) recentTurns.removeFirst()
        }
        Log.i(TAG, "Finish ok=$success '$message' [$badge]")
        takeover.finishAction(token)
        if (!keepFeedback) overlay.clearFeedback()
        overlay.setState(
            if (success) AgentOverlay.State.DONE else AgentOverlay.State.ERROR,
            message,
            badge,
        )
        resumeMicAfterAction("action")
    }

    /** Pauses microphone capture while an action executes and keeps the session alive. */
    private fun pauseMicForAction() {
        if (micPausedForAction) return
        val v = voice ?: return
        when (v.currentMode()) {
            VoiceEngine.Mode.COMMAND -> {
                micPausedForAction = true
                v.pauseCommandCapture()
                Log.i(TAG, "Mic paused while action executes")
            }
            VoiceEngine.Mode.BLIND_KWS -> {
                micPausedForAction = true
                v.stop()
                Log.i(TAG, "Mic paused while action executes (hands-free)")
            }
            VoiceEngine.Mode.NONE -> Unit
        }
    }

    /** Resumes the continuous listening session as soon as the action finishes. */
    private fun resumeMicAfterAction(reason: String) {
        if (!running || !micPausedForAction) return
        micPausedForAction = false
        silence.onSpeech(SystemClock.uptimeMillis())
        Log.i(TAG, "Mic resumed after $reason")
        refreshVoiceMode(force = true)
    }

    private fun refreshVoiceMode(force: Boolean) {
        if (micPausedForAction) return
        val v = voice ?: return
        val pkg = ax.foregroundPackage()
        val handsFree = VoiceModePolicy.useBlindKws(pkg, AgentSettings.handsFreeKwsEnabled(ax))
        val key = "$pkg|$handsFree"
        if (!force && key == lastVoiceKey) return
        lastVoiceKey = key
        // Normal SpeechRecognizer stays active across all apps by default; KWS is opt-in.
        if (handsFree) {
            if (v.currentMode() != VoiceEngine.Mode.BLIND_KWS) {
                v.startBlindKws()
                overlay.setState(AgentOverlay.State.LISTENING, "Hands-free: next, previous, like, pause, back, stop", "")
            }
        } else {
            when {
                v.currentMode() == VoiceEngine.Mode.COMMAND && v.isPaused() -> v.resumeCommandCapture()
                v.currentMode() != VoiceEngine.Mode.COMMAND -> v.startCommandCapture()
                else -> Unit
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
