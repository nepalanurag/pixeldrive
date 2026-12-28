package com.pixeldrive.agent.agent

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.ModelPaths
import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import java.io.ByteArrayOutputStream
import java.io.File

/** Decision returned by [WarmVisionCacheTracker] before running one visual turn. */
internal enum class WarmVisionAction {
    /** Reuse the prefilled static-prefix template via [Conversation.clone]. */
    CLONE_WARM,
    /** Create and prefill a new static-prefix template, then clone it. */
    CREATE_AND_CLONE,
    /** Run a fresh one-shot conversation with the same separated static/dynamic prompt. */
    FALLBACK_FRESH,
}

/**
 * Pure cache-state tracker for Gemma 4 E2B visual grounding.
 *
 * LiteRT-LM 0.20.1 exposes [Conversation.clone] and `prefillPrefaceOnInit = true`,
 * but does NOT support rolling back vision tokens (`SetCurrentStep` rejects rollback
 * of vision/audio tokens) and runs with `maxNumImages = 1` / `maxNumTokens = 2048`.
 * Therefore we cache ONLY the text-only static system instruction in a template
 * conversation and clone it for every image turn, closing each clone immediately.
 */
internal class WarmVisionCacheTracker(
    private val maxPrefixTokens: Int = MAX_PREFIX_TOKENS,
) {
    enum class State { EMPTY, WARM, CLONE_UNSUPPORTED }

    var state: State = State.EMPTY
        private set
    var cacheKey: String? = null
        private set
    var hitCount: Int = 0
        private set
    var missCount: Int = 0
        private set
    var fallbackCount: Int = 0
        private set
    var lastMode: String = "none"
        private set
    var lastResetReason: String? = null
        private set
    var prefixTokenCount: Int = -1
        private set

    fun prepare(key: String, allowClone: Boolean = true): WarmVisionAction {
        if (!allowClone) {
            fallbackCount++
            lastMode = "fallback"
            return WarmVisionAction.FALLBACK_FRESH
        }
        if (state == State.CLONE_UNSUPPORTED && cacheKey == key) {
            fallbackCount++
            lastMode = "fallback"
            return WarmVisionAction.FALLBACK_FRESH
        }
        if (state == State.WARM && cacheKey == key) {
            return WarmVisionAction.CLONE_WARM
        }
        if (cacheKey != null && cacheKey != key) {
            lastResetReason = "key_changed"
        }
        return WarmVisionAction.CREATE_AND_CLONE
    }

    fun onTemplateCreated(key: String, prefixTokens: Int) {
        prefixTokenCount = prefixTokens
        if (prefixTokens > maxPrefixTokens) {
            state = State.CLONE_UNSUPPORTED
            cacheKey = key
            lastResetReason = "prefix_too_large"
            lastMode = "fallback"
            fallbackCount++
            return
        }
        state = State.WARM
        cacheKey = key
        missCount++
        lastMode = "miss"
    }

    fun onCloneHit() {
        hitCount++
        lastMode = "hit"
    }

    fun onCloneFailure(key: String, reason: String) {
        state = State.CLONE_UNSUPPORTED
        cacheKey = key
        lastResetReason = reason
        lastMode = "fallback"
        fallbackCount++
    }

    fun onFallbackUsed(reason: String? = null) {
        if (reason != null) lastResetReason = reason
        lastMode = "fallback"
        fallbackCount++
    }

    fun onReset(reason: String = "engine_release") {
        state = State.EMPTY
        cacheKey = null
        prefixTokenCount = -1
        lastResetReason = reason
    }

    companion object {
        /** Leaves >= 1280 tokens for image tokens, dynamic prompt, and output inside maxNumTokens=2048. */
        const val MAX_PREFIX_TOKENS = 768
    }
}

/**
 * Tier 2 NPU vision fallback: Gemma 4 E2B unified multimodal Tensor G6 bundle
 * through LiteRT-LM. It shares one resident [Gemma4SharedEngine] with [TpuRouter]
 * so text and vision steps never reload weights. The text decoder stays on
 * Backend.NPU(); vision tries NPU first and falls back to GPU vision only.
 * It runs only for visual-only screens (unlabeled icons, photos, menus, visual Q&A).
 * There is no CPU fallback for the text decoder.
 *
 * Warm caching: a single text-only template [Conversation] holds the static
 * system instruction (`prefillPrefaceOnInit = true`) and is cloned per image turn
 * so vision tokens never accumulate past `maxNumImages = 1` or `maxNumTokens = 2048`.
 */
class LiteRtVisionEngine(private val context: Context) : AutoCloseable {
    private val lock = Any()
    // Leaf lock for the cached template conversation so Gemma4SharedEngine's
    // before-release callback can close the template without lock-order inversion.
    private val templateLock = Any()
    private var warmTemplate: Conversation? = null
    private var warmTemplateKey: String? = null
    private val standbySlot = StandbyConversationSlot<Conversation>()
    private val warmCache = WarmVisionCacheTracker()
    @Volatile var lastVisionStandbyHit: Boolean = false
        private set
    @Volatile private var abortRequested = false
    private val nativeLibraryDir: String = context.applicationInfo.nativeLibraryDir ?: ""

    init {
        Gemma4SharedEngine.registerBeforeRelease(this) { invalidateWarmTemplate("engine_release") }
    }

    fun routerCandidates(): List<File> = ModelPaths.ROUTER_CANDIDATES.mapNotNull { resolveModel(it) }
    fun modelFile(): File? = Gemma4SharedEngine.selectPreferredModel(routerCandidates())
    fun hasModel(): Boolean = routerCandidates().isNotEmpty()

    private fun resolveModel(relativePath: String): File? {
        val candidates = listOfNotNull(
            File(context.filesDir, relativePath),
            context.getExternalFilesDir(null)?.let { File(it, relativePath) },
        )
        return candidates.firstOrNull { it.isFile && it.length() > 0 }
    }

    fun isAvailable(): Boolean = hasModel()

    fun availabilityMessage(): String =
        if (hasModel()) "Gemma 4 E2B NPU vision is ready."
        else "Gemma 4 E2B Tensor G6 multimodal bundle is not installed. Run scripts/download_models.sh and push it to the app."

    fun backendSummary(): String = Gemma4SharedEngine.summary()

    /**
     * Run one visual step on the shared Gemma 4 E2B engine. Returns null when the
     * bundle is missing or the run fails. There is no CPU fallback for the text decoder.
     */
    fun generate(
        prompt: String,
        screenshot: Bitmap?,
        maxTokens: Int = DEFAULT_MAX_OUTPUT_TOKENS,
        snapshot: UiSnapshot? = null,
        forceMaxEdge: Int = 0,
        ownsScreenshot: Boolean = false,
    ): String? {
        val file = modelFile() ?: return null
        abortRequested = false
        return synchronized(lock) {
            var acquired = false
            try {
                if (AgentModels.initialized) {
                    if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return@synchronized null
                    acquired = true
                }
                val e = Gemma4SharedEngine.ensurePreferredEngine(routerCandidates(), nativeLibraryDir, context.cacheDir)
                    ?: run {
                        invalidateWarmTemplate("engine_unavailable")
                        return@synchronized null
                    }
                val generation = Gemma4SharedEngine.generation
                val goal = TASK_LINE.find(prompt)?.groupValues?.getOrNull(1).orEmpty()
                val isQuestion = prompt.contains("Task type: question", ignoreCase = true)
                val marks = if (isQuestion) emptyList() else SetOfMarks.select(snapshot, goal)
                val defaultEdge = if (marks.isNotEmpty()) SOM_MAX_IMAGE_EDGE else DEFAULT_MAX_IMAGE_EDGE
                val edge = (when {
                    forceMaxEdge > 0 -> forceMaxEdge
                    customMaxImageEdge > 0 -> customMaxImageEdge
                    else -> defaultEdge
                }).coerceIn(MIN_IMAGE_EDGE, MAX_IMAGE_EDGE)
                val imageBytes = screenshot?.let { prepareImageJpeg(it, marks, edge, ownsBitmap = ownsScreenshot) }
                val (rawStaticSystem, rawDynamicTurn) = splitPromptForCache(prompt)
                val staticSystem = NpuAgentPrompt.sanitizeForModel(rawStaticSystem)
                val dynamicTurn = NpuAgentPrompt.sanitizeForModel(rawDynamicTurn)
                val cacheKey = "${file.absolutePath}|g=$generation|p=${staticSystem.hashCode()}"
                val contents = if (imageBytes != null) {
                    Contents.of(Content.ImageBytes(imageBytes), Content.Text(dynamicTurn))
                } else {
                    Contents.of(Content.Text(dynamicTurn))
                }

                val started = SystemClock.elapsedRealtime()
                val npuBackend = Gemma4SharedEngine.backendName == "NPU"
                val allowClone = maxTokens == DEFAULT_MAX_OUTPUT_TOKENS && !npuBackend
                var cacheMode = if (npuBackend) "direct_npu" else "fallback"
                var cloneMs = 0L
                var prefixTokens = -1
                var totalTokens = -1
                var extracted: String? = null
                lastVisionStandbyHit = false

                val dynamicFormat = when {
                    isQuestion -> questionResponseFormat()
                    marks.isNotEmpty() -> markedResponseFormat(marks.size)
                    else -> responseFormat()
                }
                val staticFormat = responseFormat()

                val cloneAttempt = if (allowClone) {
                    acquireClonedConversation(e, staticSystem, cacheKey)
                } else null

                if (cloneAttempt != null) {
                    cacheMode = cloneAttempt.mode
                    cloneMs = cloneAttempt.cloneMs
                    prefixTokens = cloneAttempt.prefixTokens
                    val conv = cloneAttempt.conversation
                    try {
                        val message = conv.sendMessage(contents)
                        totalTokens = runCatching { conv.getTokenCount() }.getOrDefault(-1)
                        extracted = extractText(message)
                    } catch (err: Throwable) {
                        Log.w(
                            "PixelDriveVlm",
                            "Gemma 4 E2B warm vision clone send failed; disabling clone cache for this engine and retrying fresh: ${err.javaClass.simpleName}: ${err.message}",
                        )
                        invalidateWarmTemplate("clone_send_failed")
                        synchronized(templateLock) { warmCache.onCloneFailure(cacheKey, "clone_send_failed") }
                    } finally {
                        runCatching { conv.close() }
                    }
                }

                if (extracted == null && !abortRequested) {
                    cacheMode = if (npuBackend) "direct_npu" else "fallback"
                    val (claimedStandby, staleStandby) = synchronized(templateLock) {
                        standbySlot.claim(file.absolutePath, staticSystem)
                    }
                    if (staleStandby != null) runCatching { staleStandby.close() }
                    val fresh = if (claimedStandby != null && maxTokens == DEFAULT_MAX_OUTPUT_TOKENS) {
                        lastVisionStandbyHit = true
                        claimedStandby
                    } else {
                        if (claimedStandby != null) runCatching { claimedStandby.close() }
                        e.createConversation(
                            ConversationConfig(
                                systemInstruction = Contents.of(Content.Text(staticSystem)),
                                enableResponseFormat = true,
                                maxOutputToken = maxTokens,
                                thinkingConfig = ThinkingConfig(enableThinking = false),
                                samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                            )
                        )
                    }
                    try {
                        val message = fresh.sendMessage(contents, responseFormat = dynamicFormat)
                        totalTokens = runCatching { fresh.getTokenCount() }.getOrDefault(-1)
                        extracted = extractText(message)
                    } catch (schemaErr: Throwable) {
                        runCatching { fresh.close() }
                        Log.w(
                            "PixelDriveVlm",
                            "Vision dynamic schema rejected; retrying once on fresh conversation with static schema: ${schemaErr.javaClass.simpleName}: ${schemaErr.message}",
                        )
                        val retry = e.createConversation(
                            ConversationConfig(
                                systemInstruction = Contents.of(Content.Text(staticSystem)),
                                enableResponseFormat = true,
                                maxOutputToken = maxTokens,
                                thinkingConfig = ThinkingConfig(enableThinking = false),
                                samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                            )
                        )
                        try {
                            val message = retry.sendMessage(contents, responseFormat = staticFormat)
                            totalTokens = runCatching { retry.getTokenCount() }.getOrDefault(-1)
                            extracted = extractText(message)
                        } finally {
                            runCatching { retry.close() }
                        }
                    } finally {
                        runCatching { fresh.close() }
                    }
                }

                val rawExtracted = extracted.orEmpty()
                val text = normalizeExtraction(rawExtracted, prompt, marks, snapshot?.packageName.orEmpty(), snapshot) ?: rawExtracted
                val totalMs = SystemClock.elapsedRealtime() - started
                Log.i(
                    "PixelDriveVlm",
                    "Gemma 4 E2B vision generate done in $totalMs ms visionCache=$cacheMode standbyHit=$lastVisionStandbyHit prefixTokens=$prefixTokens totalTokens=$totalTokens cloneMs=$cloneMs " +
                        "maxEdge=$edge marks=${marks.size} dynChars=${dynamicTurn.length} sysChars=${staticSystem.length} image=${imageBytes?.size ?: 0} ${Gemma4SharedEngine.summary()} " +
                        "extracted=${rawExtracted.replace('\n', ' ').take(160)} reply=${text.replace('\n', ' ').take(160)}",
                )
                if (abortRequested) null else text.takeIf { it.isNotBlank() }
            } catch (e: Throwable) {
                Log.e(
                    "PixelDriveVlm",
                    "Gemma 4 E2B vision failed ${Gemma4SharedEngine.summary()} (text decoder has no CPU fallback): ${e.javaClass.simpleName}: ${e.message}",
                    e,
                )
                null
            } finally {
                if (acquired) AgentModels.residency.release(ModelSlot.NPU_AGENT)
            }
        }
    }

    private data class CloneResult(
        val conversation: Conversation,
        val mode: String,
        val cloneMs: Long,
        val prefixTokens: Int,
    )

    private fun acquireClonedConversation(
        engine: com.google.ai.edge.litertlm.Engine,
        staticSystem: String,
        cacheKey: String,
    ): CloneResult? = synchronized(templateLock) {
        val action = warmCache.prepare(cacheKey, allowClone = true)
        if (action == WarmVisionAction.FALLBACK_FRESH) return null
        val t0 = SystemClock.elapsedRealtime()
        var mode = "hit"
        if (action == WarmVisionAction.CREATE_AND_CLONE || warmTemplate == null || warmTemplateKey != cacheKey) {
            closeTemplateLocked()
            mode = "miss"
            try {
                val created = engine.createConversation(
                    ConversationConfig(
                        systemInstruction = Contents.of(Content.Text(staticSystem)),
                        prefillPrefaceOnInit = true,
                        enableResponseFormat = false,
                        maxOutputToken = DEFAULT_MAX_OUTPUT_TOKENS,
                        thinkingConfig = ThinkingConfig(enableThinking = false),
                        samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                    )
                )
                val prefixTokens = runCatching { created.getTokenCount() }.getOrDefault(-1)
                warmCache.onTemplateCreated(cacheKey, prefixTokens)
                if (warmCache.state == WarmVisionCacheTracker.State.CLONE_UNSUPPORTED) {
                    runCatching { created.close() }
                    return null
                }
                warmTemplate = created
                warmTemplateKey = cacheKey
            } catch (err: Throwable) {
                Log.w(
                    "PixelDriveVlm",
                    "Gemma 4 E2B warm vision template init failed; falling back to fresh conversation: ${err.javaClass.simpleName}: ${err.message}",
                )
                closeTemplateLocked()
                warmCache.onCloneFailure(cacheKey, "template_init_failed")
                return null
            }
        }
        val template = warmTemplate ?: return null
        return try {
            val cloned = template.clone()
            if (mode == "hit") warmCache.onCloneHit()
            CloneResult(
                conversation = cloned,
                mode = mode,
                cloneMs = SystemClock.elapsedRealtime() - t0,
                prefixTokens = warmCache.prefixTokenCount,
            )
        } catch (err: Throwable) {
            Log.w(
                "PixelDriveVlm",
                "Gemma 4 E2B warm vision clone() failed; falling back to fresh conversation: ${err.javaClass.simpleName}: ${err.message}",
            )
            closeTemplateLocked()
            warmCache.onCloneFailure(cacheKey, "clone_failed")
            null
        }
    }

    private fun extractText(message: com.google.ai.edge.litertlm.Message): String =
        message.contents.contents
            .filterIsInstance<Content.Text>()
            .joinToString("") { it.text }
            .trim()

    private fun closeTemplateLocked() {
        val old = warmTemplate
        warmTemplate = null
        warmTemplateKey = null
        if (old != null) runCatching { old.close() }
    }

    private fun closeStandbyLocked() {
        standbySlot.clear()?.let { runCatching { it.close() } }
    }

    private fun invalidateWarmTemplate(reason: String) = synchronized(templateLock) {
        closeTemplateLocked()
        closeStandbyLocked()
        warmCache.onReset(reason)
    }

    /**
     * Pre-creates a single standby NPU vision Conversation with [VISION_SYSTEM_PROMPT]
     * under [BusTask.TPU_VISION]. Calls [Gemma4SharedEngine.ensureEngine] strictly outside
     * the leaf lock so engine release hooks can never deadlock.
     */
    fun warmStandbyVisionConversation(): Boolean {
        val file = modelFile() ?: return false
        if (!AgentModels.initialized) return false
        if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return false
        return try {
            AgentModels.scheduler.runExclusive(BusTask.TPU_VISION) {
                val sys = NpuAgentPrompt.sanitizeForModel(VISION_SYSTEM_PROMPT)
                if (synchronized(templateLock) { standbySlot.matches(file.absolutePath, sys) }) return@runExclusive true
                val e = Gemma4SharedEngine.ensurePreferredEngine(routerCandidates(), nativeLibraryDir, context.cacheDir) ?: return@runExclusive false
                val conv = e.createConversation(
                    ConversationConfig(
                        systemInstruction = Contents.of(Content.Text(sys)),
                        prefillPrefaceOnInit = true,
                        enableResponseFormat = true,
                        maxOutputToken = DEFAULT_MAX_OUTPUT_TOKENS,
                        thinkingConfig = ThinkingConfig(enableThinking = false),
                        samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                    )
                )
                val displaced = synchronized(templateLock) { standbySlot.store(file.absolutePath, sys, conv) }
                if (displaced != null) runCatching { displaced.close() }
                true
            }
        } catch (err: Throwable) {
            Log.w("PixelDriveVlm", "Standby vision conversation pre-warm failed: ${err.javaClass.simpleName}: ${err.message}")
            false
        } finally {
            AgentModels.residency.release(ModelSlot.NPU_AGENT)
        }
    }

    fun resetConversation() {
        // Keep the standby vision conversation warm across visionReset() calls;
        // it is released only in invalidateWarmTemplate() on engine release / close().
    }

    fun abort() {
        abortRequested = true
        Gemma4SharedEngine.requestAbort()
        if (AgentModels.initialized) AgentModels.scheduler.abortInFlight()
    }

    override fun close() {
        // The shared Gemma 4 E2B engine is owned by Gemma4SharedEngine and the
        // residency slot; closing this view releases only its cached template.
        abortRequested = true
        Gemma4SharedEngine.unregisterBeforeRelease(this)
        invalidateWarmTemplate("closed")
    }

    /**
     * Scales once to [maxEdge] (no-op when already <= [maxEdge]), then draws
     * Set-of-Marks badges at the final resolution so badges stay sharp and we
     * avoid redundant downscaling or extra full-size bitmap copies.
     * Mutates [bitmap] in place only when [ownsBitmap] is true (and it is mutable ARGB_8888).
     */
    private fun prepareImageJpeg(
        bitmap: Bitmap,
        marks: List<UiNode>,
        maxEdge: Int,
        ownsBitmap: Boolean = false,
    ): ByteArray {
        val longEdge = maxOf(bitmap.width, bitmap.height)
        val scaled = if (longEdge > maxEdge) {
            val s = maxEdge.toFloat() / longEdge
            Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * s).toInt().coerceAtLeast(1),
                (bitmap.height * s).toInt().coerceAtLeast(1),
                true,
            )
        } else bitmap
        var drawn: Bitmap? = null
        try {
            val target = if (marks.isNotEmpty()) {
                val mutateInPlace = (ownsBitmap || scaled !== bitmap) &&
                    scaled.isMutable &&
                    scaled.config == Bitmap.Config.ARGB_8888
                drawn = runCatching { SetOfMarks.drawBadges(scaled, marks, mutateInPlace = mutateInPlace) }.getOrNull()
                drawn ?: scaled
            } else scaled
            val out = ByteArrayOutputStream(JPEG_BUFFER_INITIAL_BYTES)
            target.compress(Bitmap.CompressFormat.JPEG, 86, out)
            return out.toByteArray()
        } finally {
            if (drawn != null && drawn !== scaled && drawn !== bitmap) runCatching { drawn.recycle() }
            if (scaled !== bitmap) runCatching { scaled.recycle() }
        }
    }

    companion object {
        /** Aligned with AgentRuntime.awaitSettledFrame() for raw screenshot questions. */
        const val DEFAULT_MAX_IMAGE_EDGE = 768
        /** High-res edge for cropped AskScreen captures (menus, receipts, dense boards). */
        const val ASK_SCREEN_CROPPED_MAX_EDGE = 1024
        /** Smaller long edge when Set-of-Marks badges are drawn (~30% fewer vision prefill tokens). */
        const val SOM_MAX_IMAGE_EDGE = 640
        const val MIN_IMAGE_EDGE = 256
        const val MAX_IMAGE_EDGE = 1024
        const val DEFAULT_MAX_OUTPUT_TOKENS = 192
        const val NEAREST_NODE_SNAP_DIST = 35
        private const val JPEG_BUFFER_INITIAL_BYTES = 65536

        /** Optional override for Pixel 11 benchmarking (0 = auto: 640 SoM / 768 raw). */
        @Volatile var customMaxImageEdge: Int = 0
        @Volatile var maxImageEdge: Int = DEFAULT_MAX_IMAGE_EDGE

        val VISION_SYSTEM_PROMPT: String = staticSystemPrompt()

        fun questionResponseFormat(): ResponseFormat = ResponseFormat.json(questionSchemaJson())

        fun questionSchemaJson(): String =
            """{"type":"object","properties":{"action":{"type":"string","enum":["answer","done"]},"text":{"type":"string"}},"required":["action","text"],"additionalProperties":false}"""

        fun markedResponseFormat(markCount: Int): ResponseFormat = ResponseFormat.json(markedSchemaJson(markCount))

        fun markedSchemaJson(markCount: Int): String {
            val count = markCount.coerceAtLeast(0)
            val indexProp = if (count > 0) {
                val values = (0..count).joinToString(",")
                """{"type":"integer","enum":[$values]}"""
            } else {
                """{"type":"integer"}"""
            }
            return """{"type":"object","properties":{"index":$indexProp,"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"x":{"type":"integer"},"y":{"type":"integer"},"target":{"type":"string"},"text":{"type":"string"},"answer":{"type":"string"},"done":{"type":"boolean"}},"required":["index","target","done"],"additionalProperties":false}"""
        }

        fun responseFormat(): ResponseFormat = ResponseFormat.json(
            """{"type":"object","properties":{"index":{"type":"integer"},"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"x":{"type":"integer"},"y":{"type":"integer"},"target":{"type":"string"},"text":{"type":"string"},"answer":{"type":"string"},"done":{"type":"boolean"}},"required":["index","target","done"],"additionalProperties":false}"""
        )

        /**
         * Compact invariant system prompt kept short to cut prefill tokens on Tensor G6 NPU.
         * Never contains per-step goal, history, element lists, or fake box_2d placeholders.
         */
        fun staticSystemPrompt(): String = buildString {
            append("Android visual grounder. Reply with ONE JSON object only.\n")
            append("Fields: index (1-based from Elements, primary; 0 if none), ")
            append("box_2d ([y1, x1, y2, x2] in 0..1000, y first), ")
            append("x, y (0..1000 fallback), target (short label), text (for type tasks), ")
            append("answer (short answer or clarifying question), done (true only if already complete).\n")
            append("For question tasks answer in answer; for guide tasks locate without tapping.\n")
            append("If ActiveContext is set and the Task uses deictic wording (\"this\", \"here\", \"menu\", \"reviews\", \"board\"), ground on the current entity's tabs/buttons or OCR Text rather than suggesting a new search.\n")
            append("STOP RULE: If an unnamed visual item (\"that video\", \"this photo\") is ambiguous or no element matches, do NOT tap unrelated icons/apps; return index 0, target \"ask\", answer \"Which one do you mean?\".")
        }

        /** Per-step dynamic turn sent with the screenshot against [staticSystemPrompt]. */
        fun buildDynamicTurn(
            goal: String,
            summary: String,
            snapshot: UiSnapshot?,
            guide: Boolean,
            marks: List<UiNode> = SetOfMarks.select(snapshot),
        ): String = buildString {
            val g = goal.trim().replaceFirstChar { it.uppercase() }
            val taskType = classifyTaskType(g, guide)
            append("Task type: ").append(taskType).append('\n')
            append("Task: ").append(g.take(400)).append('\n')
            if (summary.isNotBlank()) append("History: ").append(summary.trim().take(500)).append('\n')
            if (marks.isNotEmpty()) {
                append("Elements (numbered Set-of-Marks badges):\n")
                marks.forEachIndexed { i, node ->
                    append(SetOfMarks.promptLine(i + 1, node)).append('\n')
                }
            }
            if (guide) append("Guide mode: find the target on screen without activating any control.\n")
            append(userInstructionForType(taskType))
        }

        /**
         * Splits a combined prompt produced by [buildPrompt] into the cached static
         * system instruction and the compact dynamic per-step user turn (without
         * duplicating the cached Fields / STOP RULE / JSON footer lines).
         */
        internal fun splitPromptForCache(prompt: String): Pair<String, String> {
            val staticSys = staticSystemPrompt()
            val taskLine = TASK_LINE.find(prompt) ?: return staticSys to prompt.trim()
            val taskType = TASK_TYPE_LINE.find(prompt)?.groupValues?.getOrNull(1)?.lowercase()
            val afterTask = prompt.substring(taskLine.range.first).trim()
            val footerMarkers = listOf("\nJSON shape:", "\nUnclear task shape:", "\nRespond with only the JSON")
            val cutAt = footerMarkers.mapNotNull { marker ->
                afterTask.indexOf(marker).takeIf { it >= 0 }
            }.minOrNull()
            val body = (if (cutAt != null) afterTask.substring(0, cutAt) else afterTask).trim()
            val cue = taskType?.let { userInstructionForType(it) } ?: userInstruction(prompt)
            val dynamic = buildString {
                if (taskType != null) append("Task type: ").append(taskType).append('\n')
                append(body).append('\n')
                append(cue)
            }
            return staticSys to dynamic
        }

        private fun classifyTaskType(goal: String, guide: Boolean): String {
            val isQuestion = !guide && (goal.endsWith("?") || Regex("(?i)^(?:what|which|where|who|how|why|when|is|are|can|does|do)\\b").containsMatchIn(goal))
            val isType = Regex("(?i)\\b(?:type|enter|write|input)\\b").containsMatchIn(goal)
            return when {
                guide -> "guide"
                isQuestion -> "question"
                isType -> "type"
                else -> "tap"
            }
        }

        private fun userInstructionForType(taskType: String): String = when (taskType) {
            "question" -> "Answer the question from the screen."
            "type" -> "Extract the words to type."
            "guide" -> "Find the target on the screen."
            else -> "Find the tap target on the screen."
        }

        /**
         * Concise Gemma 4 multimodal JSON prompt. Numbered Set-of-Marks elements
         * are the primary grounding path; native Gemma 4 box_2d uses y-first
         * [y1, x1, y2, x2] coordinates normalized to 0..1000, with x/y only as
         * a final fallback when no index or box matches.
         */
        fun buildPrompt(
            goal: String,
            summary: String,
            snapshot: UiSnapshot?,
            guide: Boolean,
            marks: List<UiNode> = SetOfMarks.select(snapshot),
            ocrText: String? = null,
            activeContext: String? = null,
        ): String = buildString {
            val g = goal.trim().replaceFirstChar { it.uppercase() }
            val taskType = classifyTaskType(g, guide)
            val isQuestion = taskType == "question"
            val isType = taskType == "type"
            append("You are a visual grounding assistant for an Android screen. Return only one JSON object.\n")
            append("Task type: ").append(taskType).append('\n')
            if (isQuestion) {
                append("For a question, put a short answer about the screen in answer.\n")
            } else {
                append("Fields: index: element number from Elements when a marked element matches (primary); ")
                append("box_2d: [y1, x1, y2, x2] in 0..1000 around the target when index is 0 or absent (y comes first); ")
                append("x and y: 0..1000 center point fallback; target: short label for the target; ")
                if (isType) append("text: words to type; ")
                append("answer: short answer for questions or clarifying questions (leave empty for normal action tasks); done: true only when the task is already complete.\n")
                append("STOP RULE (highest priority): If the Task refers to an unnamed visual item (for example \"that video\", \"this photo\", \"that one\") and multiple candidates or no clear item matches the Task, do NOT tap any unrelated icon, app, or folder. Set index 0, x 0, y 0, box_2d [0,0,0,0], target:\"ask\", and answer:\"Which one do you mean?\".\n")
            }
            append("\nTask: ").append(g.take(400)).append("\n")
            if (!activeContext.isNullOrBlank()) append("ActiveContext: ").append(activeContext.trim().take(600)).append('\n')
            if (!ocrText.isNullOrBlank()) append("OCR Text (high-res):\n").append(ocrText.trim().take(1200)).append('\n')
            if (summary.isNotBlank()) append("History: ").append(summary.trim().take(500)).append('\n')
            if (marks.isNotEmpty()) {
                append("\nElements (numbered Set-of-Marks badges):\n")
                marks.forEachIndexed { i, node ->
                    append(SetOfMarks.promptLine(i + 1, node)).append('\n')
                }
            }
            if (guide) append("Guide mode: find the target on screen without activating any control.\n")
            append("\nJSON shape: {\"index\":0,\"box_2d\":[100,100,300,500],\"x\":0,\"y\":0,\"target\":\"\",\"text\":\"\",\"answer\":\"\",\"done\":false}\n")
            if (!isQuestion && !guide) {
                append("Unclear task shape: {\"index\":0,\"box_2d\":[0,0,0,0],\"x\":0,\"y\":0,\"target\":\"ask\",\"text\":\"\",\"answer\":\"Which one do you mean?\",\"done\":false}\n")
            }
            append("Respond with only the JSON object. Do not include text outside JSON.")
        }

        /** User turn paired with [buildPrompt]; uses the prompt task type instead of stale markers. */
        internal fun userInstruction(prompt: String): String = when {
            prompt.contains("Task type: question", ignoreCase = true) -> "Answer the question from the screen."
            prompt.contains("Task type: type", ignoreCase = true) -> "Extract the words to type."
            prompt.contains("Task type: guide", ignoreCase = true) -> "Find the target on the screen."
            else -> "Find the tap target on the screen."
        }

        private val DEICTIC_PHRASE = Regex(
            "(?i)\\b(?:that|this|these|those)\\s+([a-z][a-z0-9 -]{0,30})"
        )
        private val TASK_LINE = Regex("(?m)^Task:\\s*(.+)$")
        private val TASK_TYPE_LINE = Regex("(?mi)^Task type:\\s*(\\w+)")
        private val CLAUSE_BREAK_WORDS = setOf(
            "on", "in", "at", "to", "from", "for", "with", "and", "then", "of",
            "by", "near", "under", "above", "next", "here", "there", "please",
        )
        private val GENERIC_VISUAL_NOUNS = setOf(
            "one", "ones", "thing", "things", "item", "items", "stuff", "option", "options",
            "button", "icon", "control", "switch", "toggle", "field", "box", "tab", "page", "screen",
        )
        private val PHRASE_STOPWORDS = setOf("the", "and", "for", "from", "with", "please", "your", "our", "its")
        private val MEDIA_NOUNS = setOf(
            "video", "videos", "clip", "clips", "short", "shorts", "reel", "reels", "movie", "episode", "stream",
            "photo", "photos", "picture", "pictures", "pic", "pics", "image", "images",
            "post", "posts", "tweet", "tweets", "media",
        )
        private val VIDEO_CUE_REGEX = Regex(
            "(?i)\\b(?:\\d{1,2}:\\d{2}(?!\\s*(?:am|pm)\\b)|\\d+(?:\\.\\d+)?[kmb]?\\s+views?|\\d+\\s*(?:sec|second|min|minute|hr|hour|day|wk|week|mo|month|yr|year)s?\\s+ago|video|clip|short|reel|thumbnail|player|watch|duration|episode|stream|livestream|live)\\b"
        )
        private val PHOTO_CUE_REGEX = Regex(
            "(?i)\\b(?:photo|picture|image|img[_ -]?\\d|dcim|gallery|album|camera|screenshot|taken\\s+on|media)\\b"
        )
        private val POST_CUE_REGEX = Regex(
            "(?i)\\b(?:post|tweet|thread|repost|retweet|reply|\\d+\\s*(?:s|m|h|d|w|mo|y)\\s+ago|status)\\b"
        )
        private val NON_CONTENT_UI_LABELS = setOf(
            "send", "like", "share", "reply", "comment", "subscribe", "follow", "search", "settings",
            "home", "back", "next", "previous", "close", "cancel", "done", "ok", "yes", "no", "menu",
            "more", "more options", "gmail", "chrome", "phone", "messages", "camera", "discover",
        )

        private fun hasMediaMetadataCue(noun: String, evidence: String, rawLabel: String, packageName: String): Boolean {
            if (noun !in MEDIA_NOUNS) return false
            if (isLauncherPackage(packageName)) return false
            val trimmedLabel = rawLabel.trim().lowercase()
            if (trimmedLabel in NON_CONTENT_UI_LABELS) return false
            return when (noun) {
                "video", "videos", "clip", "clips", "short", "shorts", "reel", "reels", "movie", "episode", "stream" ->
                    VIDEO_CUE_REGEX.containsMatchIn(evidence)
                "photo", "photos", "picture", "pictures", "pic", "pics", "image", "images" ->
                    PHOTO_CUE_REGEX.containsMatchIn(evidence)
                "post", "posts", "tweet", "tweets" ->
                    POST_CUE_REGEX.containsMatchIn(evidence)
                else -> VIDEO_CUE_REGEX.containsMatchIn(evidence) ||
                    PHOTO_CUE_REGEX.containsMatchIn(evidence) ||
                    POST_CUE_REGEX.containsMatchIn(evidence)
            }
        }

        private fun isLauncherPackage(packageName: String): Boolean {
            val pkg = packageName.trim().lowercase()
            return pkg.contains("launcher") || pkg.endsWith(".home") || pkg == "com.google.android.googlequicksearchbox"
        }

        private fun isLargeTitledContentCard(
            noun: String,
            mark: UiNode,
            resolvedLabel: String,
            packageName: String,
        ): Boolean {
            if (noun !in MEDIA_NOUNS) return false
            if (packageName.isBlank() || isLauncherPackage(packageName)) return false
            val trimmedLabel = resolvedLabel.trim().lowercase()
            if (trimmedLabel in NON_CONTENT_UI_LABELS) return false
            val w = (mark.bounds.right.coerceIn(0, 1000) - mark.bounds.left.coerceIn(0, 1000))
            val h = (mark.bounds.bottom.coerceIn(0, 1000) - mark.bounds.top.coerceIn(0, 1000))
            val isCardSized = w >= 400 && h >= 160
            val wordCount = trimmedLabel.split(Regex("\\s+")).count { it.any { c -> c.isLetterOrDigit() } }
            return isCardSized && wordCount >= 3
        }

        /**
         * A deictic goal ("that video", "this photo") has no clear target when the
         * picked element lacks both the referenced noun and any structural cue for it
         * (e.g., video duration/views/video_info_view, or a large multi-word content
         * card inside a non-launcher app). This avoids false rejections on titled media
         * cards like "How I Built a Robot" while still blocking blind guesses on Home
         * launcher icons, Discover, or "Send".
         */
        internal fun needsVisualClarification(
            prompt: String,
            resolvedLabel: String,
            mark: UiNode? = null,
            modelTarget: String = "",
            packageName: String = "",
        ): Boolean {
            val goal = TASK_LINE.find(prompt)?.groupValues?.getOrNull(1)?.lowercase() ?: return false
            val phrase = DEICTIC_PHRASE.find(goal)?.groupValues?.getOrNull(1) ?: return false
            val phraseTokens = phrase.split(Regex("\\s+"))
                .map { it.trim('.', ',', '!', '?', ':', ';', '"', '\'') }
                .takeWhile { it.isNotEmpty() && it !in CLAUSE_BREAK_WORDS }
            val words = phraseTokens.filter { it.length >= 3 && it !in PHRASE_STOPWORDS }
            val specific = words.filter { it !in GENERIC_VISUAL_NOUNS }
            if (specific.isEmpty()) return false

            val label = resolvedLabel.lowercase()
            val evidence = buildString {
                append(label)
                if (mark != null) {
                    mark.text?.let { append(' ').append(it) }
                    mark.contentDescription?.let { append(' ').append(it) }
                    mark.viewId?.substringAfterLast('/')?.replace('_', ' ')?.replace('-', ' ')
                        ?.let { append(' ').append(it) }
                    mark.context?.let { append(' ').append(it) }
                } else if (modelTarget.isNotBlank()) {
                    append(' ').append(modelTarget)
                }
            }.lowercase()

            return specific.none { noun ->
                evidence.contains(noun) ||
                    hasMediaMetadataCue(noun, evidence, resolvedLabel, packageName) ||
                    (mark != null && isLargeTitledContentCard(noun, mark, resolvedLabel, packageName))
            }
        }

        /** Parses `box_2d: [y1, x1, y2, x2]` (normalized 0..1000, y first) into an x/y center. */
        private fun box2dCenter(o: org.json.JSONObject): Pair<Int, Int>? {
            val box = o.optJSONArray("box_2d") ?: return null
            if (box.length() != 4) return null
            val y1 = box.optDouble(0, Double.NaN)
            val x1 = box.optDouble(1, Double.NaN)
            val y2 = box.optDouble(2, Double.NaN)
            val x2 = box.optDouble(3, Double.NaN)
            if (!y1.isFinite() || !x1.isFinite() || !y2.isFinite() || !x2.isFinite()) return null
            if (y1 !in 0.0..1000.0 || x1 !in 0.0..1000.0 || y2 !in 0.0..1000.0 || x2 !in 0.0..1000.0) return null
            val top = minOf(y1, y2)
            val bottom = maxOf(y1, y2)
            val left = minOf(x1, x2)
            val right = maxOf(x1, x2)
            if (bottom - top <= 0.0 || right - left <= 0.0) return null
            // Reject degenerate full-screen boxes (e.g. [100,100,999,999] -> screen center).
            if ((bottom - top) * (right - left) > 750_000.0) return null
            val centerX = ((left + right) / 2.0).toInt()
            val centerY = ((top + bottom) / 2.0).toInt()
            return centerX to centerY
        }

        /**
         * When index == 0 (or omitted) returns raw normalized (x, y), snaps to the center
         * of an interactive node containing (x, y) or within [maxDist] normalized units (0..1000).
         */
        internal fun snapToNearestNode(
            x: Int,
            y: Int,
            snapshot: UiSnapshot?,
            maxDist: Int = NEAREST_NODE_SNAP_DIST,
        ): Triple<Int, Int, String>? {
            val nodes = snapshot?.nodes ?: return null
            var bestNode: UiNode? = null
            var bestDistSq = Double.MAX_VALUE
            for (n in nodes) {
                if (n.isPassword || !(n.clickable || n.editable || n.checked != null)) continue
                val l = n.bounds.left.coerceIn(0, 1000)
                val t = n.bounds.top.coerceIn(0, 1000)
                val r = n.bounds.right.coerceIn(0, 1000)
                val b = n.bounds.bottom.coerceIn(0, 1000)
                if (r <= l || b <= t) continue
                val dx = when {
                    x < l -> (l - x).toDouble()
                    x > r -> (x - r).toDouble()
                    else -> 0.0
                }
                val dy = when {
                    y < t -> (t - y).toDouble()
                    y > b -> (y - b).toDouble()
                    else -> 0.0
                }
                val edgeDistSq = dx * dx + dy * dy
                if (edgeDistSq <= (maxDist * maxDist).toDouble()) {
                    val cx = n.bounds.centerX - x
                    val cy = n.bounds.centerY - y
                    val scoreDist = if (edgeDistSq == 0.0) (cx * cx + cy * cy).toDouble() * 0.001 else edgeDistSq
                    if (scoreDist < bestDistSq) {
                        bestDistSq = scoreDist
                        bestNode = n
                    }
                }
            }
            val hit = bestNode ?: return null
            return Triple(hit.bounds.centerX, hit.bounds.centerY, SetOfMarks.labelOf(hit))
        }

        /** Convert Gemma 4 visual-grounding fields into the runtime's compact JSON action format. */
        internal fun normalizeExtraction(
            raw: String,
            prompt: String,
            marks: List<UiNode> = emptyList(),
            packageName: String = "",
            snapshot: UiSnapshot? = null,
        ): String? {
            val trimmed = raw.trim()
            val json = AgentActionParser.extractJsonObject(trimmed) ?: run {
                val start = trimmed.indexOf('{')
                val end = trimmed.lastIndexOf('}')
                if (start < 0 || end <= start) return null
                trimmed.substring(start, end + 1)
            }
            val o = runCatching { org.json.JSONObject(json) }.getOrNull() ?: return null
            val rawAction = o.optString("action", "").trim().lowercase()
            if (rawAction == "answer") {
                val ansText = o.optString("text", "").ifBlank { o.optString("answer", "") }.trim()
                if (ansText.isNotEmpty()) {
                    return org.json.JSONObject().put("action", "answer").put("text", ansText.take(4096)).toString()
                }
            } else if (rawAction == "done") {
                return org.json.JSONObject().put("action", "done").toString()
            }
            val target = o.optString("target", "").ifBlank { o.optString("label", "") }.trim()
            val rawIndex = o.optInt("index", o.optInt("element", -1))
            val mark = rawIndex.takeIf { it in 1..marks.size }?.let { marks[it - 1] }
            val boxCenter = if (mark == null) box2dCenter(o) else null
            val rawX = o.optInt("x", -1)
            val rawY = o.optInt("y", -1)
            var x = mark?.bounds?.centerX ?: boxCenter?.first ?: rawX
            var y = mark?.bounds?.centerY ?: boxCenter?.second ?: rawY
            var resolvedLabel = mark?.let { SetOfMarks.labelOf(it) } ?: target
            val text = o.optString("text", "").trim()
            val answer = o.optString("answer", "").trim()
            val validPoint = x in 0..1000 && y in 0..1000 && !(x == 0 && y == 0)
            if (mark == null && validPoint && (rawIndex <= 0)) {
                val snapped = snapToNearestNode(x, y, snapshot)
                if (snapped != null) {
                    x = snapped.first
                    y = snapped.second
                    if (resolvedLabel.isBlank()) resolvedLabel = snapped.third
                    runCatching {
                        Log.i("PixelDriveVlm", "snapped_node=${snapped.third.take(40)} -> ($x,$y)")
                    }
                }
            }
            val explicitDone = o.optBoolean("done", false)
            val doneByTarget = !validPoint && target.lowercase() in setOf("done", "finished", "complete", "completed", "none")
            val done = explicitDone || (doneByTarget && (!o.has("done") || o.optBoolean("done", false)))
            val taskType = TASK_TYPE_LINE.find(prompt)?.groupValues?.getOrNull(1)?.lowercase()
            val guide = taskType == "guide" || prompt.contains("Guide mode", ignoreCase = true)
            val questionTask = if (taskType != null) {
                taskType == "question"
            } else {
                Regex("(?i)(?:^|\\n)Task:\\s*(?:what|which|where|who|how|why|when|is|are|can|does|do)\\b").containsMatchIn(prompt)
            }
            // Only the Task line counts: the prompt header "Task type: ..." mentions "type" too.
            val goalLower = TASK_LINE.find(prompt)?.groupValues?.getOrNull(1)?.lowercase() ?: prompt.lowercase()
            fun action(a: String, block: org.json.JSONObject.() -> Unit = {}): String =
                org.json.JSONObject().put("action", a).apply(block).toString()
            if (target.equals("ask", ignoreCase = true) || target.equals("clarify", ignoreCase = true)) {
                return action("ask") {
                    put("text", answer.ifBlank { "Which one do you mean?" }.take(200))
                }
            }
            if (guide && validPoint) return action("guide") {
                put("x", x); put("y", y); put("label", resolvedLabel.take(40))
                if (mark != null) put("index", rawIndex)
            }
            if (questionTask && answer.isNotEmpty()) return action("answer") { put("text", answer.take(4096)) }
            if (text.isNotEmpty() && Regex("(?i)\\b(?:type|enter|write|input)\\b").containsMatchIn(goalLower)) {
                return action("type") { put("text", text.take(4096)) }
            }
            if (done) return action("done")
            if (!guide && needsVisualClarification(prompt, resolvedLabel, mark, target, packageName)) {
                return action("ask") { put("text", "Which one do you mean?") }
            }
            if (validPoint) return action("tap") {
                put("x", x); put("y", y); put("label", resolvedLabel.take(60))
                if (mark != null) put("index", rawIndex)
            }
            return null
        }
    }
}

/** Pure badge bounding rectangle used for collision-free Set-of-Marks placement. */
internal data class BadgeRect(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    fun overlapArea(other: BadgeRect): Float {
        val ox = (minOf(right, other.right) - maxOf(left, other.left)).coerceAtLeast(0f)
        val oy = (minOf(bottom, other.bottom) - maxOf(top, other.top)).coerceAtLeast(0f)
        return ox * oy
    }
}

/** Pure Set-of-Marks selection plus badge drawing for Gemma 4 E2B visual grounding. */
internal object SetOfMarks {
    const val MAX_MARKS = 24
    private const val COMPACT_ICON_AREA = 60_000L
    private const val MAIN_CONTENT_TOP = 160
    private const val BOTTOM_NAV_TOP = 860
    private const val TOP_CHROME_RESERVE = 6
    private const val BOTTOM_NAV_RESERVE = 5
    private const val BOUND_TOLERANCE = 10
    private val whitespace = Regex("\\s+")
    private val nonWord = Regex("[^a-z0-9]+")
    private val genericClasses = setOf("View", "ViewGroup", "FrameLayout", "LinearLayout", "RelativeLayout")
    private val goalStopWords = setOf(
        "the", "and", "for", "from", "with", "tap", "click", "press", "open", "play", "watch",
        "show", "find", "that", "this", "these", "those", "one", "first", "second", "third",
        "please", "app", "button", "icon", "screen", "page",
    )

    private fun goalTokens(goal: String): Set<String> =
        goal.lowercase().split(nonWord).filter { it.length >= 3 && it !in goalStopWords }.toSet()

    private fun matchesGoal(node: UiNode, tokens: Set<String>): Boolean {
        if (tokens.isEmpty()) return false
        val text = buildString {
            node.text?.let { append(it).append(' ') }
            node.contentDescription?.let { append(it).append(' ') }
            node.viewId?.substringAfterLast('/')?.replace('_', ' ')?.replace('-', ' ')?.let { append(it).append(' ') }
            node.context?.let { append(it) }
        }.lowercase()
        return tokens.any { text.contains(it) }
    }

    private fun clampedKey(node: UiNode): String {
        val b = node.bounds
        return "${b.left.coerceIn(0, 1000)},${b.top.coerceIn(0, 1000)},${b.right.coerceIn(0, 1000)},${b.bottom.coerceIn(0, 1000)}"
    }

    private fun visibleArea(node: UiNode): Long {
        val b = node.bounds
        val cw = (b.right.coerceIn(0, 1000) - b.left.coerceIn(0, 1000)).coerceAtLeast(0)
        val ch = (b.bottom.coerceIn(0, 1000) - b.top.coerceIn(0, 1000)).coerceAtLeast(0)
        return cw.toLong() * ch.toLong()
    }

    /** Higher means richer semantic label so wrapper views never displace labeled controls. */
    private fun labelQuality(node: UiNode): Int {
        val direct = listOfNotNull(node.text, node.contentDescription).any { it.trim().isNotEmpty() }
        if (direct) return 3
        val id = node.viewId?.substringAfterLast('/')?.trim().orEmpty()
        if (id.isNotEmpty()) return 2
        val cls = node.className?.substringAfterLast('.')?.trim().orEmpty()
        if (cls.isNotEmpty() && cls !in genericClasses) return 1
        return 0
    }

    /** Keeps labeled controls and compact unlabeled icons ahead of large blank wrapper containers. */
    private fun selectionPriority(node: UiNode): Int {
        val quality = labelQuality(node)
        val area = visibleArea(node)
        return when {
            node.editable -> 5
            quality >= 3 -> 4
            quality == 2 -> 3
            area <= COMPACT_ICON_AREA -> 2
            quality == 1 -> 1
            else -> 0
        }
    }

    fun select(snapshot: UiSnapshot?, goal: String = ""): List<UiNode> {
        val nodes = snapshot?.nodes ?: return emptyList()
        val eligible = nodes.asSequence()
            .filter { it.clickable || it.editable }
            .filter { !it.isPassword }
            .filter { node ->
                val b = node.bounds
                if (b.left < -BOUND_TOLERANCE || b.top < -BOUND_TOLERANCE ||
                    b.right > 1000 + BOUND_TOLERANCE || b.bottom > 1000 + BOUND_TOLERANCE
                ) return@filter false
                val area = visibleArea(node)
                area in 1L until 700_000L
            }
            // Pick the richest/editable node when two nodes share exact bounds.
            .groupBy { clampedKey(it) }
            .values
            .map { group ->
                group.maxWith(
                    compareBy<UiNode> { labelQuality(it) }
                        .thenBy { if (it.editable) 1 else 0 }
                        .thenBy { listOfNotNull(it.text, it.contentDescription).joinToString("").length }
                )
            }

        val readingOrder = compareBy<UiNode> { it.bounds.top.coerceIn(0, 1000) }
            .thenBy { it.bounds.left.coerceIn(0, 1000) }
            .thenBy { labelOf(it) }

        val chosen = if (eligible.size <= MAX_MARKS) {
            eligible
        } else {
            val tokens = goalTokens(goal)
            val priorityOrder = compareByDescending<UiNode> { selectionPriority(it) }
                .thenByDescending { if (visibleArea(it) >= 40_000L) 1 else 0 }
                .thenBy { it.bounds.top.coerceIn(0, 1000) }
                .thenBy { it.bounds.left.coerceIn(0, 1000) }

            val picked = linkedSetOf<UiNode>()
            // 1. Always preserve explicit goal-matching elements and editables first.
            eligible.filter { matchesGoal(it, tokens) }
                .sortedWith(priorityOrder)
                .take(MAX_MARKS)
                .forEach { picked.add(it) }

            // 2. Balance regions so top chrome / chip rows cannot starve main-content feed cards.
            val topChrome = eligible.filter { it !in picked && it.bounds.top.coerceIn(0, 1000) < MAIN_CONTENT_TOP }
                .sortedWith(priorityOrder)
            val mainContent = eligible.filter {
                val t = it.bounds.top.coerceIn(0, 1000)
                it !in picked && t in MAIN_CONTENT_TOP until BOTTOM_NAV_TOP
            }.sortedWith(priorityOrder)
            val bottomNav = eligible.filter { it !in picked && it.bounds.top.coerceIn(0, 1000) >= BOTTOM_NAV_TOP }
                .sortedWith(priorityOrder)

            val topQuota = if (mainContent.isNotEmpty()) TOP_CHROME_RESERVE else MAX_MARKS
            val bottomQuota = if (mainContent.isNotEmpty()) BOTTOM_NAV_RESERVE else MAX_MARKS
            val mainQuota = (MAX_MARKS - picked.size - minOf(topChrome.size, topQuota) - minOf(bottomNav.size, bottomQuota))
                .coerceAtLeast(0)

            mainContent.take(mainQuota).forEach { if (picked.size < MAX_MARKS) picked.add(it) }
            topChrome.take(topQuota).forEach { if (picked.size < MAX_MARKS) picked.add(it) }
            bottomNav.take(bottomQuota).forEach { if (picked.size < MAX_MARKS) picked.add(it) }

            // 3. Backfill any remaining slots from highest-priority leftovers.
            if (picked.size < MAX_MARKS) {
                eligible.filter { it !in picked }
                    .sortedWith(priorityOrder)
                    .forEach { if (picked.size < MAX_MARKS) picked.add(it) }
            }
            picked.toList()
        }
        return chosen.sortedWith(readingOrder)
    }

    fun labelOf(node: UiNode): String {
        val direct = listOfNotNull(node.text, node.contentDescription)
            .map { it.replace(whitespace, " ").trim() }
            .firstOrNull { it.isNotEmpty() }
        if (direct != null) return direct.take(60)
        val id = node.viewId?.substringAfterLast('/')?.replace('_', ' ')?.replace('-', ' ')
            ?.replace(whitespace, " ")?.trim().orEmpty()
        if (id.isNotEmpty()) return id.take(60)
        val cls = node.className?.substringAfterLast('.')?.trim().orEmpty()
        return if (cls.isNotEmpty() && cls != "View") cls.take(60) else "element"
    }

    fun stateOf(node: UiNode): String {
        val parts = mutableListOf<String>()
        if (node.editable) parts.add("edit") else if (node.clickable) parts.add("tap")
        if (node.checked != null) parts.add("checked=${node.checked}")
        if (node.selected != null) parts.add("selected=${node.selected}")
        if (parts.isEmpty()) parts.add("element")
        return parts.joinToString(", ")
    }

    private fun contextOf(node: UiNode): String? = (
        node.context ?: node.viewId?.substringAfterLast('/')?.replace('_', ' ')?.replace('-', ' ')
        )?.replace(whitespace, " ")?.trim()?.takeIf { it.isNotEmpty() }?.take(36)

    fun promptLine(index: Int, node: UiNode): String = buildString {
        val label = labelOf(node).replace(whitespace, " ").trim().take(48)
        append(index).append(": ")
        append(label)
        append(" [").append(stateOf(node)).append("]")
        append(" @").append(node.bounds.centerX).append(',').append(node.bounds.centerY)
        val ctx = contextOf(node)
        if (ctx != null && !ctx.equals(label, ignoreCase = true)) {
            append(" (in: ").append(ctx).append(')')
        }
    }

    /**
     * Picks the best badge rectangle anchored to [node] inside `[0..canvasW, 0..canvasH]`
     * that avoids overlapping already-placed badges. Pure JVM helper for unit tests.
     */
    internal fun placeBadgeRect(
        node: UiNode,
        badgeW: Float,
        badgeH: Float,
        canvasW: Float,
        canvasH: Float,
        placed: List<BadgeRect>,
    ): BadgeRect {
        val maxX = (canvasW - badgeW).coerceAtLeast(0f)
        val maxY = (canvasH - badgeH).coerceAtLeast(0f)
        val l = node.bounds.left.coerceIn(0, 1000) / 1000f * canvasW
        val t = node.bounds.top.coerceIn(0, 1000) / 1000f * canvasH
        val r = node.bounds.right.coerceIn(0, 1000) / 1000f * canvasW
        val b = node.bounds.bottom.coerceIn(0, 1000) / 1000f * canvasH
        val candidates = listOf(
            l to t,
            (r - badgeW) to t,
            l to (b - badgeH),
            (r - badgeW) to (b - badgeH),
            (l + badgeW + 2f) to t,
            l to (t + badgeH + 2f),
        ).map { (cx, cy) ->
            val x = cx.coerceIn(0f, maxX)
            val y = cy.coerceIn(0f, maxY)
            BadgeRect(x, y, x + badgeW, y + badgeH)
        }
        return candidates.minByOrNull { cand ->
            placed.sumOf { it.overlapArea(cand).toDouble() }
        } ?: candidates.first()
    }

    fun drawBadges(bitmap: Bitmap, marks: List<UiNode>, mutateInPlace: Boolean = false): Bitmap {
        if (marks.isEmpty()) return bitmap
        val copy = if (mutateInPlace && bitmap.isMutable && bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, true) ?: return bitmap
        }
        val canvas = Canvas(copy)
        val width = copy.width.toFloat()
        val height = copy.height.toFloat()
        val textSize = (minOf(width, height) / 26f).coerceIn(18f, 36f)
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            this.textSize = textSize
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.LEFT
        }
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xDD111111.toInt()
            style = Paint.Style.FILL
        }
        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 2.5f
        }
        val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 2.0f
        }
        val textHeight = textPaint.descent() - textPaint.ascent()
        val pad = textSize * 0.25f
        val placed = mutableListOf<BadgeRect>()
        marks.forEachIndexed { i, node ->
            val roleColor = when {
                node.editable -> 0xFF22C55E.toInt()       // green: editable
                node.checked != null -> 0xFF3B82F6.toInt() // blue: checkable/switch
                else -> 0xFFF59E0B.toInt()                 // amber: clickable tap/other
            }
            val bl = node.bounds.left.coerceIn(0, 1000) / 1000f * width
            val bt = node.bounds.top.coerceIn(0, 1000) / 1000f * height
            val br = node.bounds.right.coerceIn(0, 1000) / 1000f * width
            val bb = node.bounds.bottom.coerceIn(0, 1000) / 1000f * height
            boxPaint.color = roleColor
            borderPaint.color = roleColor
            canvas.drawRect(bl, bt, br, bb, boxPaint)

            val label = "[${i + 1}]"
            val textWidth = textPaint.measureText(label)
            val badgeW = textWidth + pad * 2
            val badgeH = textHeight + pad * 2
            val rect = placeBadgeRect(node, badgeW, badgeH, width, height, placed)
            placed.add(rect)
            val rf = RectF(rect.left, rect.top, rect.right, rect.bottom)
            canvas.drawRoundRect(rf, pad * 1.5f, pad * 1.5f, bgPaint)
            canvas.drawRoundRect(rf, pad * 1.5f, pad * 1.5f, borderPaint)
            canvas.drawText(label, rect.left + pad, rect.top + pad - textPaint.ascent(), textPaint)
        }
        return copy
    }
}
