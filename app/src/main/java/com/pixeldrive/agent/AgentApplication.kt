package com.pixeldrive.agent

import android.app.Application
import android.content.BroadcastReceiver
import android.content.ComponentCallbacks2
import android.content.Intent
import android.content.IntentFilter
import com.pixeldrive.agent.agent.ContactStore
import com.pixeldrive.agent.agent.PhoneIndex
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

/**
 * Application entry point. It schedules weekly Skill Store hygiene with
 * WorkManager and forwards onTrimMemory to the ModelResidencyManager.
 */
class AgentApplication : Application() {
    private val packageReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: android.content.Context?, intent: Intent?) {
            runCatching { PhoneIndex.refreshAsync(this@AgentApplication) }
        }
    }

    override fun onCreate() {
        super.onCreate()
        AgentModels.init(this)
        AgentSettings.ensureDefaults(this)
        runCatching { PhoneIndex.warmAsync(this) }
        runCatching { ContactStore.registerObserver(this) }
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_PACKAGE_ADDED)
            addAction(Intent.ACTION_PACKAGE_REMOVED)
            addAction(Intent.ACTION_PACKAGE_REPLACED)
            addAction(Intent.ACTION_PACKAGE_CHANGED)
            addDataScheme("package")
        }
        runCatching { registerReceiver(packageReceiver, filter, RECEIVER_NOT_EXPORTED) }
        SkillPruneScheduler.schedule(this)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        AgentModels.residency.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            com.pixeldrive.agent.agent.AgentRuntime.active?.releaseIdleOcr(force = true)
        } else {
            com.pixeldrive.agent.agent.AgentRuntime.active?.releaseIdleOcr(force = false)
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        AgentModels.residency.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_COMPLETE)
    }

    override fun onTerminate() {
        super.onTerminate()
        AgentModels.idleTicker.shutdownNow()
    }
}

object AgentModels {
    /** Native engine release hooks bound by VoiceEngine and TpuRouter. */
    val nativeHooks = com.pixeldrive.agent.agent.ModelNativeHooks()
    @Volatile private var application: Application? = null
    lateinit var residency: com.pixeldrive.agent.agent.ModelResidencyManager
        private set
    lateinit var scheduler: com.pixeldrive.agent.agent.ModelBusScheduler
        private set
    lateinit var idleTicker: ScheduledExecutorService
        private set
    @Volatile var initialized = false
        private set

    fun init(app: Application) {
        if (initialized) return
        synchronized(this) {
            if (initialized) return
            application = app
            scheduler = com.pixeldrive.agent.agent.ModelBusScheduler()
            residency = buildResidency()
            idleTicker = Executors.newSingleThreadScheduledExecutor { r ->
                Thread(r, "model-residency-tick").apply { isDaemon = true }
            }
            idleTicker.scheduleAtFixedRate({
                runCatching { residency.tick() }
            }, 5, 5, TimeUnit.SECONDS)
            initialized = true
        }
    }

    /**
     * Builds the production residency manager with real native release handles.
     * Exposed so host tests exercise the exact loader wiring used by [init].
     */
    fun buildResidency(clock: () -> Long = { System.nanoTime() / 1_000_000 }): com.pixeldrive.agent.agent.ModelResidencyManager {
        val specs = listOf(
            com.pixeldrive.agent.agent.ModelSpec(
                com.pixeldrive.agent.agent.ModelSlot.KWS, "models/kws/keywords.txt", 6L * 1024 * 1024,
                alwaysResident = true,
            ),
            com.pixeldrive.agent.agent.ModelSpec(
                com.pixeldrive.agent.agent.ModelSlot.EMBEDDING_GEMMA, ModelPaths.EMBEDDING, 320L * 1024 * 1024,
                idleUnloadMs = 180_000L,
            ),
            com.pixeldrive.agent.agent.ModelSpec(
                com.pixeldrive.agent.agent.ModelSlot.UI_POLICY, ModelPaths.UI_POLICY, 680L * 1024 * 1024,
                idleUnloadMs = 180_000L,
            ),
            com.pixeldrive.agent.agent.ModelSpec(
                com.pixeldrive.agent.agent.ModelSlot.NPU_AGENT, ModelPaths.ROUTER, 3_600L * 1024 * 1024,
                idleUnloadMs = 180_000L,
            ),
        )
        return com.pixeldrive.agent.agent.ModelResidencyManager(
            specs = specs,
            // One shared Gemma 4 E2B NPU engine (text + vision) plus EmbeddingGemma fits on Tensor G6.
            maxRssBytes = 6_000L * 1024 * 1024,
            clock = clock,
            loader = { slot, _ ->
                com.pixeldrive.agent.agent.ModelHandle { nativeHooks.release(slot) }
            },
        )
    }

    fun requireApp(): Application = application ?: throw IllegalStateException("AgentModels not initialized")
}

/** Model file locations in app-internal storage (see scripts/download_models.sh). */
object ModelPaths {
    const val EMBEDDING = "models/embeddinggemma-300m.litertlm"
    /** Preferred Gemma 4 E4B multimodal Tensor G6 bundle (falls back cleanly to E2B if absent or fails). */
    const val ROUTER_E4B = "models/Gemma4-E4B-IT_Tensor_G6.litertlm"
    /** Verified Gemma 4 E2B multimodal screen agent on the Tensor G6 NPU. */
    const val ROUTER_E2B = "models/gemma-4-E2B-it_Google_Tensor_G6.litertlm"
    /** Default alias kept for existing residency specs and compatibility. */
    const val ROUTER = ROUTER_E2B
    /** Opt-in flag: E4B loaded on NPU (2.8s init) but regressed to 6.8-9.6s/text & 23.9s/vision on LiteRT-LM 0.20.1 without MTP. */
    @Volatile var preferE4B: Boolean = false
    /** Ordered preference list: verified fast E2B by default; E4B first when opted in. */
    val ROUTER_CANDIDATES: List<String>
        get() = if (preferE4B) listOf(ROUTER_E4B, ROUTER_E2B) else listOf(ROUTER_E2B, ROUTER_E4B)
    /** Optional Laya-Android 322M accessibility-tree typed-decision policy. */
    const val UI_POLICY = "models/laya_android.tflite"
    /** Compact LTOK v1 Metaspace+BPE tokenizer matching ByunByun/laya-android. */
    const val UI_POLICY_TOKENIZER = "models/laya_tokenizer.bin"
    /** Compatibility alias: vision reuses the same resident Gemma 4 engine. */
    const val NPU_VISION = ROUTER
}
