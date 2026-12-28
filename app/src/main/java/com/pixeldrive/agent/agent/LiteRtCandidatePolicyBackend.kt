package com.pixeldrive.agent.agent

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.nativecore.NativeCore
import java.io.File

/**
 * On-device LiteRT backend for Laya-Android (`laya_android.tflite` + `laya_tokenizer.bin`).
 *
 * Loads with [Accelerator.NPU] first and falls back cleanly to [Accelerator.CPU] (XNNPACK).
 * Runs under [AgentModels.residency] (`ModelSlot.UI_POLICY`) and [AgentModels.scheduler]
 * (`BusTask.TPU_ROUTER`), implementing the speed-optimized two-stage decision flow.
 */
class LiteRtCandidatePolicyBackend private constructor(
    private val context: Context,
    private val modelFile: File,
    private val tokenizerFile: File,
) : CandidatePolicyBackend {
    companion object {
        private const val TAG = "PixelDrivePolicy"
        const val SIGNATURE_NAME = "serving_default"

        // FlatBuffer tensor names emitted by litert-torch export (`laya_android.tflite`).
        const val INPUT_IDS_TENSOR = "serving_default_args_0"
        const val INPUT_ATTENTION_MASK_TENSOR = "serving_default_args_1"
        const val INPUT_MARKER_POS_TENSOR = "serving_default_args_2"
        const val INPUT_MARKER_MASK_TENSOR = "serving_default_args_3"
        const val INPUT_QTYPE_TENSOR = "serving_default_args_4"
        const val OUTPUT_LOGITS_TENSOR = "serving_default_output_0_output"
        const val OUTPUT_ACT_LOGITS_TENSOR = "serving_default_output_1_output"

        // Laya-Android OP_DESC indices (0..11).
        const val OP_CLICK = 0
        const val OP_LONG_PRESS = 1
        const val OP_SCROLL_UP = 2
        const val OP_SCROLL_DOWN = 3
        const val OP_SCROLL_LEFT = 4
        const val OP_SCROLL_RIGHT = 5
        const val OP_OPEN_APP = 6
        const val OP_INPUT_TEXT = 7
        const val OP_BACK = 8
        const val OP_HOME = 9
        const val OP_WAIT = 10
        const val OP_DONE = 11

        fun create(context: Context, modelFile: File, tokenizerFile: File): LiteRtCandidatePolicyBackend? {
            if (!modelFile.isFile || modelFile.length() == 0L) return null
            if (!tokenizerFile.isFile || tokenizerFile.length() == 0L) return null
            if (!NativeCore.isLoaded) {
                Log.w(TAG, "libpixeldrive_core.so not loaded; Laya policy disabled")
                return null
            }
            return LiteRtCandidatePolicyBackend(context.applicationContext, modelFile, tokenizerFile)
        }
    }

    private val lock = Any()
    @Volatile private var closed = false
    @Volatile private var tokenizerHandle = 0L
    @Volatile private var compiledModel: CompiledModel? = null
    @Volatile private var inputBuffers: List<TensorBuffer>? = null
    @Volatile private var outputBuffers: List<TensorBuffer>? = null
    @Volatile var activeAccelerator: String = "NONE"
        private set

    // Static token caches & reusable scratch buffers (guarded by lock).
    private var cachedTokenHandle = 0L
    private var cachedOpHeader: LayaCandidateFormatter.CachedLayaHeader? = null
    private var cachedQTargetIds: IntArray? = null
    private var logitsOutputIndex = -1
    private val scratchInputIds = IntArray(LayaCandidateFormatter.MAX_SEQ_LEN)
    private val scratchAttentionMask = IntArray(LayaCandidateFormatter.MAX_SEQ_LEN)
    private val scratchMarkerPos = IntArray(LayaCandidateFormatter.MAX_CANDIDATES)
    private val scratchMarkerMask = IntArray(LayaCandidateFormatter.MAX_CANDIDATES)
    private val scratchQtype = intArrayOf(0)

    init {
        if (AgentModels.initialized) {
            AgentModels.nativeHooks.bind(ModelSlot.UI_POLICY, this) { releaseNativeResources() }
        }
    }

    private fun ensureLoadedLocked(): Boolean {
        if (closed) return false
        if (compiledModel != null && tokenizerHandle != 0L) return true
        if (tokenizerHandle == 0L) {
            val h = NativeCore.loadLayaTokenizer(tokenizerFile.absolutePath)
            if (h == 0L) {
                Log.w(TAG, "Failed to load Laya tokenizer: ${tokenizerFile.name}")
                return false
            }
            tokenizerHandle = h
        }
        val model = createCompiledModel() ?: run {
            releaseNativeResources()
            return false
        }
        val inBufs = runCatching { model.createInputBuffers(0) }.getOrNull()
        val outBufs = runCatching { model.createOutputBuffers(0) }.getOrNull()
        if (inBufs == null || inBufs.size < 5 || outBufs == null || outBufs.size < 2) {
            inBufs?.forEach { runCatching { it.close() } }
            outBufs?.forEach { runCatching { it.close() } }
            runCatching { model.close() }
            releaseNativeResources()
            Log.w(TAG, "Unexpected Laya tensor buffer count: in=${inBufs?.size} out=${outBufs?.size}")
            return false
        }
        compiledModel = model
        inputBuffers = inBufs
        outputBuffers = outBufs
        logitsOutputIndex = -1
        return true
    }

    private fun ensureStaticTokensLocked(tok: Long): Pair<LayaCandidateFormatter.CachedLayaHeader, IntArray> {
        val existingOp = cachedOpHeader
        val existingTgt = cachedQTargetIds
        if (cachedTokenHandle == tok && existingOp != null && existingTgt != null) {
            return existingOp to existingTgt
        }
        val encodeFn: (String) -> IntArray = { s -> NativeCore.encodeLaya(tok, s) }
        val qOpIds = encodeFn("choice question: ${LayaCandidateFormatter.Q_OP}")
        val opHeader = LayaCandidateFormatter.packLayaHeader(
            encode = encodeFn,
            instructionIds = qOpIds,
            options = LayaCandidateFormatter.OP_DESC,
        )
        val qTargetIds = encodeFn("choice question: ${LayaCandidateFormatter.Q_TARGET}")
        cachedTokenHandle = tok
        cachedOpHeader = opHeader
        cachedQTargetIds = qTargetIds
        return opHeader to qTargetIds
    }

    private fun resolveXnnPackWeightCacheFile(): File? {
        val baseCache = context.cacheDir ?: return null
        val dir = File(baseCache, "litert-laya")
        if (!dir.exists() && !dir.mkdirs()) return null
        if (!dir.isDirectory || !dir.canWrite()) return null
        val safeName = modelFile.name.replace(Regex("[^A-Za-z0-9._-]"), "_")
        return File(dir, "$safeName.${modelFile.length()}.${modelFile.lastModified()}.xnnpack_cache")
    }

    private fun createCompiledModel(): CompiledModel? {
        val nativeDir = context.applicationInfo?.nativeLibraryDir
        // Prefer Tensor G6 NPU first; fall back cleanly to CPU (XNNPACK).
        val npuAttempt = runCatching {
            val envOpts = if (!nativeDir.isNullOrBlank()) {
                mapOf(
                    Environment.Option.DispatchLibraryDir to nativeDir,
                    Environment.Option.CompilerPluginLibraryDir to nativeDir,
                )
            } else emptyMap()
            val env = Environment.create(context, envOpts)
            val opts = CompiledModel.Options(Accelerator.NPU).apply { disableAutoFallbackToCpu() }
            CompiledModel.create(modelFile.absolutePath, opts, env)
        }.onFailure { err ->
            Log.i(TAG, "Laya NPU init unavailable (${err.message}); falling back to CPU XNNPACK")
        }.getOrNull()
        if (npuAttempt != null) {
            activeAccelerator = "NPU"
            Log.i(TAG, "Laya-Android ready backend=NPU model=${modelFile.name}")
            return npuAttempt
        }
        val weightCacheFile = runCatching { resolveXnnPackWeightCacheFile() }.getOrNull()
        val cachedCpu = if (weightCacheFile != null) {
            runCatching {
                val opts = CompiledModel.Options(Accelerator.CPU).apply {
                    cpuOptions = CompiledModel.CpuOptions(
                        numThreads = 4,
                        xnnPackFlags = null,
                        xnnPackWeightCachePath = weightCacheFile.absolutePath,
                    )
                }
                CompiledModel.create(modelFile.absolutePath, opts)
            }.onFailure { err ->
                runCatching { weightCacheFile.delete() }
                Log.w(TAG, "Laya CPU XNNPACK weight cache init failed (${err.message}); retrying uncached")
            }.getOrNull()
        } else null
        if (cachedCpu != null) {
            activeAccelerator = "CPU"
            Log.i(TAG, "Laya-Android ready backend=CPU(XNNPACK,cached) model=${modelFile.name}")
            return cachedCpu
        }
        return runCatching {
            val opts = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = 4, xnnPackFlags = null, xnnPackWeightCachePath = null)
            }
            CompiledModel.create(modelFile.absolutePath, opts)
        }.onSuccess {
            activeAccelerator = "CPU"
            Log.i(TAG, "Laya-Android ready backend=CPU(XNNPACK) model=${modelFile.name}")
        }.onFailure { err ->
            Log.w(TAG, "Laya-Android failed to load on CPU: ${err.message}")
        }.getOrNull()
    }

    private fun runPassLocked(
        inputIds: IntArray,
        attentionMask: IntArray,
        markerPos: IntArray,
        markerMask: IntArray,
    ): FloatArray? {
        val model = compiledModel ?: return null
        val inBufs = inputBuffers ?: return null
        val outBufs = outputBuffers ?: return null
        inBufs[0].writeInt(inputIds)      // serving_default_args_0 [1, 768]
        inBufs[1].writeInt(attentionMask) // serving_default_args_1 [1, 768]
        inBufs[2].writeInt(markerPos)     // serving_default_args_2 [1, 24]
        inBufs[3].writeInt(markerMask)    // serving_default_args_3 [1, 24]
        inBufs[4].writeInt(scratchQtype)  // serving_default_args_4 [1]
        model.run(inBufs, outBufs, 0)
        // Cache logits ([1, 24]) vs act_logits ([1, 2]) slot index after the first pass.
        val cachedIdx = logitsOutputIndex
        if (cachedIdx in outBufs.indices) {
            return outBufs[cachedIdx].readFloat()
        }
        val o0 = outBufs[0].readFloat()
        return if (o0.size >= LayaCandidateFormatter.MAX_CANDIDATES) {
            logitsOutputIndex = 0
            o0
        } else {
            logitsOutputIndex = 1
            outBufs[1].readFloat()
        }
    }

    override fun predict(
        goal: String,
        foregroundPackage: String?,
        candidates: List<String>,
        nodes: List<PickNode>,
        history: List<String>,
    ): PolicyDecision? {
        if (closed || nodes.isEmpty() || !AgentModels.initialized) return null
        val handle = AgentModels.residency.acquire(ModelSlot.UI_POLICY) ?: return null
        return try {
            AgentModels.scheduler.runExclusive(BusTask.TPU_ROUTER) {
                synchronized(lock) {
                    if (!ensureLoadedLocked()) return@synchronized null
                    val tok = tokenizerHandle
                    if (tok == 0L) return@synchronized null

                    val started = SystemClock.elapsedRealtime()
                    val encodeFn: (String) -> IntArray = { s -> NativeCore.encodeLaya(tok, s) }
                    val (opHeader, qTargetIds) = ensureStaticTokensLocked(tok)
                    val stateJson = LayaCandidateFormatter.serializeState(goal, history.takeLast(3), candidates)
                    val stateIds = encodeFn(stateJson)

                    // Pass 1: operation (12 options) using cached static prefix and shared stateIds.
                    LayaCandidateFormatter.packLayaWithCachedHeader(
                        header = opHeader,
                        stateIds = stateIds,
                        outInputIds = scratchInputIds,
                        outAttentionMask = scratchAttentionMask,
                    )
                    val opLogits = runPassLocked(
                        inputIds = scratchInputIds,
                        attentionMask = scratchAttentionMask,
                        markerPos = opHeader.markerPos,
                        markerMask = opHeader.markerMask,
                    ) ?: return@synchronized null
                    val opProbs = LayaCandidateFormatter.calibratedSoftmax(
                        opLogits,
                        LayaCandidateFormatter.OP_DESC.size,
                        LayaCandidateFormatter.CALIBRATED_TEMPERATURE_CHOICE,
                    )
                    var opIdx = 0
                    var opConf = Float.NEGATIVE_INFINITY
                    for (i in opProbs.indices) {
                        if (opProbs[i] > opConf) {
                            opConf = opProbs[i]
                            opIdx = i
                        }
                    }

                    // Defer immediately on low confidence or generative/wait ops (1 pass only).
                    if (!opConf.isFinite() || opConf < PolicyConfidenceGate.MIN_OPERATION_CONFIDENCE) {
                        return@synchronized null
                    }
                    when (opIdx) {
                        OP_LONG_PRESS, OP_OPEN_APP, OP_INPUT_TEXT, OP_WAIT -> return@synchronized null
                        OP_SCROLL_UP -> return@synchronized PolicyDecision(
                            RouterPick.Scroll("up"), opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_SCROLL_DOWN -> return@synchronized PolicyDecision(
                            RouterPick.Scroll("down"), opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_SCROLL_LEFT -> return@synchronized PolicyDecision(
                            RouterPick.Scroll("left"), opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_SCROLL_RIGHT -> return@synchronized PolicyDecision(
                            RouterPick.Scroll("right"), opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_BACK -> return@synchronized PolicyDecision(
                            RouterPick.Back, opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_HOME -> return@synchronized PolicyDecision(
                            RouterPick.Home, opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_DONE -> return@synchronized PolicyDecision(
                            RouterPick.Done("Done"), opConf, 0f, SystemClock.elapsedRealtime() - started,
                        )
                        OP_CLICK -> Unit
                        else -> return@synchronized null
                    }

                    // Pass 2: target (up to 24 shortlisted nodes), reusing cached Q_TARGET and stateIds.
                    val (_, recordedCandidates, _) = LayaCandidateFormatter.packLayaSequenceInto(
                        encode = encodeFn,
                        instructionIds = qTargetIds,
                        options = candidates,
                        stateIds = stateIds,
                        outInputIds = scratchInputIds,
                        outAttentionMask = scratchAttentionMask,
                        outMarkerPos = scratchMarkerPos,
                        outMarkerMask = scratchMarkerMask,
                    )
                    val tgtLogits = runPassLocked(
                        inputIds = scratchInputIds,
                        attentionMask = scratchAttentionMask,
                        markerPos = scratchMarkerPos,
                        markerMask = scratchMarkerMask,
                    ) ?: return@synchronized null
                    val validCount = minOf(nodes.size, recordedCandidates)
                    if (validCount <= 0) return@synchronized null
                    val tgtProbs = LayaCandidateFormatter.calibratedSoftmax(
                        tgtLogits,
                        validCount,
                        LayaCandidateFormatter.CALIBRATED_TEMPERATURE_CHOICE,
                    )
                    var tIdx = 0
                    var tConf = Float.NEGATIVE_INFINITY
                    for (i in tgtProbs.indices) {
                        if (tgtProbs[i] > tConf) {
                            tConf = tgtProbs[i]
                            tIdx = i
                        }
                    }
                    if (!tConf.isFinite() || tConf < PolicyConfidenceGate.MIN_TARGET_CONFIDENCE) {
                        return@synchronized null
                    }
                    val targetNode = nodes[tIdx]
                    PolicyDecision(
                        pick = RouterPick.Tap(targetNode.index, targetNode.label),
                        operationConfidence = opConf,
                        targetConfidence = tConf,
                        latencyMs = SystemClock.elapsedRealtime() - started,
                    )
                }
            }
        } finally {
            AgentModels.residency.release(ModelSlot.UI_POLICY)
            @Suppress("UNUSED_EXPRESSION")
            handle
        }
    }

    private fun releaseNativeResources() {
        synchronized(lock) {
            inputBuffers?.forEach { runCatching { it.close() } }
            inputBuffers = null
            outputBuffers?.forEach { runCatching { it.close() } }
            outputBuffers = null
            runCatching { compiledModel?.close() }
            compiledModel = null
            logitsOutputIndex = -1
            cachedTokenHandle = 0L
            cachedOpHeader = null
            cachedQTargetIds = null
            val th = tokenizerHandle
            tokenizerHandle = 0L
            if (th != 0L) NativeCore.destroyLayaTokenizer(th)
            activeAccelerator = "NONE"
        }
    }

    override fun close() {
        closed = true
        if (AgentModels.initialized) {
            AgentModels.nativeHooks.unbind(ModelSlot.UI_POLICY, this)
        }
        releaseNativeResources()
    }
}
