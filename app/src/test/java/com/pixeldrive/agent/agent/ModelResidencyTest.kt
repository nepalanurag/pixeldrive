package com.pixeldrive.agent.agent

import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.ModelPaths
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class ModelResidencyTest {
    private class FakeHandle : ModelHandle {
        var closed = false
        override fun close() { closed = true }
    }

    private val mb = 1024L * 1024L
    private val specs = listOf(
        ModelSpec(ModelSlot.KWS, "kws", 5 * mb, idleUnloadMs = 60_000, alwaysResident = true),
        ModelSpec(ModelSlot.EMBEDDING_GEMMA, "embed", 300 * mb, idleUnloadMs = 60_000),
        ModelSpec(ModelSlot.NPU_AGENT, "agent", 300 * mb, idleUnloadMs = 60_000),
        ModelSpec(ModelSlot.NPU_VISION, "vision", 300 * mb, idleUnloadMs = 60_000),
    )

    private fun manager(clock: () -> Long, budgetMb: Long = 1000, loader: (ModelSlot, ModelSpec) -> ModelHandle = { _, _ -> FakeHandle() }) =
        ModelResidencyManager(specs, budgetMb * mb, clock, loader)

    @Test fun modelSlotsAreNpuAndKwsOnly() {
        assertEquals(setOf("KWS", "EMBEDDING_GEMMA", "UI_POLICY", "NPU_AGENT", "NPU_VISION"), ModelSlot.values().map { it.name }.toSet())
        val spec = ModelSpec(ModelSlot.NPU_VISION, "x", 1)
        assertEquals(90_000L, spec.idleUnloadMs)
        assertTrue(ModelSlot.NPU_VISION.vlm)
        assertEquals(setOf("CPU_KWS", "TPU_ROUTER", "TPU_VISION"), BusTask.values().map { it.name }.toSet())
    }

    @Test fun visionIdleUnloadAtTimeoutButNotWhileInUse() {
        var now = 0L
        val handles = mutableMapOf<ModelSlot, FakeHandle>()
        val m = manager({ now }) { slot, _ -> FakeHandle().also { handles[slot] = it } }
        val h = m.acquire(ModelSlot.NPU_VISION)
        assertNotNull(h)
        assertTrue(m.isLoaded(ModelSlot.NPU_VISION))
        assertEquals(300 * mb, m.totalRssBytes)
        assertEquals(1, m.loadCount)

        now = 65_000
        assertTrue("in-use model must not be unloaded", m.tick().isEmpty())
        assertTrue(m.isLoaded(ModelSlot.NPU_VISION))

        m.release(ModelSlot.NPU_VISION)
        now = 65_000 + 59_999
        assertTrue(m.tick().isEmpty())
        now += 1
        assertEquals(setOf(ModelSlot.NPU_VISION), m.tick())
        assertFalse(m.isLoaded(ModelSlot.NPU_VISION))
        assertTrue(handles[ModelSlot.NPU_VISION]!!.closed)
        assertEquals(0L, m.totalRssBytes)
        assertEquals(1, m.unloadCount)
    }

    @Test fun idleLruEvictionAndTrimMemory() {
        var now = 0L
        val lru = manager({ now }, budgetMb = 600)
        lru.acquire(ModelSlot.EMBEDDING_GEMMA)!!; lru.release(ModelSlot.EMBEDDING_GEMMA)
        now += 10
        lru.acquire(ModelSlot.NPU_AGENT)!!; lru.release(ModelSlot.NPU_AGENT)
        now += 10
        // Budget 600 is full; acquiring vision evicts the LRU idle embedding slot.
        assertNotNull(lru.acquire(ModelSlot.NPU_VISION))
        assertFalse(lru.isLoaded(ModelSlot.EMBEDDING_GEMMA))
        assertTrue(lru.isLoaded(ModelSlot.NPU_AGENT))
        assertTrue(lru.isLoaded(ModelSlot.NPU_VISION))
        lru.release(ModelSlot.NPU_VISION)
        assertTrue(lru.totalRssBytes <= 600 * mb)

        // Trim levels with enough budget that all four models stay resident.
        now = 0L
        val m = manager({ now }, budgetMb = 1200)
        assertNotNull(m.acquire(ModelSlot.KWS)); m.release(ModelSlot.KWS)
        assertNotNull(m.acquire(ModelSlot.NPU_AGENT)); m.release(ModelSlot.NPU_AGENT)
        assertNotNull(m.acquire(ModelSlot.NPU_VISION)); m.release(ModelSlot.NPU_VISION)
        // Level 10 drops only idle vision models.
        assertEquals(setOf(ModelSlot.NPU_VISION), m.onTrimMemory(10))
        assertTrue(m.isLoaded(ModelSlot.NPU_AGENT))
        assertTrue(m.isLoaded(ModelSlot.KWS))
        // Level 40 drops other idle models except always-resident ones.
        assertNotNull(m.acquire(ModelSlot.NPU_VISION)); m.release(ModelSlot.NPU_VISION)
        val unloaded40 = m.onTrimMemory(40)
        assertTrue(ModelSlot.NPU_VISION in unloaded40)
        assertTrue(ModelSlot.NPU_AGENT in unloaded40)
        assertTrue(m.isLoaded(ModelSlot.KWS))
        // In-use models survive trim; idle ones unload at complete trim.
        assertNotNull(m.acquire(ModelSlot.NPU_VISION))
        val trimInUse = m.onTrimMemory(80)
        assertFalse(ModelSlot.NPU_VISION in trimInUse)
        assertTrue(m.isLoaded(ModelSlot.NPU_VISION))
        m.release(ModelSlot.NPU_VISION)
        assertTrue(ModelSlot.NPU_VISION in m.onTrimMemory(80))
    }

    @Test fun alwaysResidentBlocksEvictionAndLoadFailureIsGraceful() {
        var now = 0L
        val residentSpecs = listOf(
            ModelSpec(ModelSlot.KWS, "kws", 500 * mb, alwaysResident = true),
            ModelSpec(ModelSlot.NPU_VISION, "vision", 600 * mb),
        )
        val m = ModelResidencyManager(residentSpecs, 1000 * mb, { now }) { _, _ -> FakeHandle() }
        m.acquire(ModelSlot.KWS)!!; m.release(ModelSlot.KWS)
        assertNull(m.acquire(ModelSlot.NPU_VISION))
        assertFalse(m.isLoaded(ModelSlot.NPU_VISION))
        assertEquals(500 * mb, m.totalRssBytes)

        val failing = ModelResidencyManager(residentSpecs.take(1), 3000 * mb, { now }) { _, _ -> throw IllegalStateException("no model") }
        assertNull(failing.acquire(ModelSlot.KWS))
        assertEquals(0L, failing.totalRssBytes)
        assertEquals(0, failing.loadCount)
    }

    @Test fun nativeReleaseHooksCloseAndReopenHandlesOnEvictionAndTrim() {
        var now = 0L
        val hooks = ModelNativeHooks()
        val owner = Any()
        var active = false
        var opens = 0
        var closes = 0
        hooks.bind(ModelSlot.NPU_VISION, owner) {
            if (active) { active = false; closes++ }
        }
        val m = manager({ now }) { slot, _ ->
            if (slot == ModelSlot.NPU_VISION) { active = true; opens++ }
            ModelHandle { hooks.release(slot) }
        }
        assertNotNull(m.acquire(ModelSlot.NPU_VISION))
        assertTrue(active)
        m.release(ModelSlot.NPU_VISION)

        now = 60_000
        assertEquals(setOf(ModelSlot.NPU_VISION), m.tick())
        assertFalse("idle eviction must release the native handle", active)
        assertEquals(1, closes)

        assertNotNull(m.acquire(ModelSlot.NPU_VISION))
        assertTrue(active)
        assertEquals(2, opens)
        m.release(ModelSlot.NPU_VISION)

        assertEquals(setOf(ModelSlot.NPU_VISION), m.onTrimMemory(10))
        assertFalse(active)
        assertEquals(2, closes)
        assertNotNull(m.acquire(ModelSlot.NPU_VISION))
        assertTrue(active)
        assertEquals(3, opens)
        m.release(ModelSlot.NPU_VISION)
        assertEquals(setOf(ModelSlot.NPU_VISION), m.onTrimMemory(80))
        assertFalse(active)
        assertEquals(3, closes)
        hooks.unbind(ModelSlot.NPU_VISION, owner)
        assertFalse(hooks.isBound(ModelSlot.NPU_VISION))
    }

    @Test fun busSchedulerSerializesAndAborts() {
        val scheduler = ModelBusScheduler()
        val active = AtomicInteger(0)
        val maxActive = AtomicInteger(0)
        val started = CountDownLatch(1)
        val threads = (1..2).map { i ->
            Thread {
                scheduler.runExclusive(if (i == 1) BusTask.CPU_KWS else BusTask.TPU_VISION) {
                    val now = active.incrementAndGet()
                    maxActive.accumulateAndGet(now) { a, b -> maxOf(a, b) }
                    started.countDown()
                    Thread.sleep(60)
                    active.decrementAndGet()
                }
            }.also { it.start() }
        }
        assertTrue(started.await(2, TimeUnit.SECONDS))
        threads.forEach { it.join(2000) }
        assertEquals("KWS and vision sections must never overlap", 1, maxActive.get())
        assertEquals(1, scheduler.maxConcurrent)
        assertNull(scheduler.current)
        scheduler.abortInFlight()
        assertTrue(scheduler.isAborted)
        scheduler.resetAbort()
        assertFalse(scheduler.isAborted)
    }

    @Test fun productionResidencyUsesUnifiedGemma4SlotAndReleasesRealHook() {
        var now = 0L
        val m = AgentModels.buildResidency { now }
        val agentSpec = m.spec(ModelSlot.NPU_AGENT)
        assertNotNull(agentSpec)
        assertEquals(ModelPaths.ROUTER, agentSpec!!.fileName)
        assertEquals(3_600L * mb, agentSpec.estimatedRssBytes)
        assertNull("production must not reserve a separate NPU_VISION slot", m.spec(ModelSlot.NPU_VISION))
        assertNull("NPU_VISION must not load the weights a second time", m.acquire(ModelSlot.NPU_VISION))

        val owner = Any()
        var agentOpen = false
        var agentReleases = 0
        AgentModels.nativeHooks.bind(ModelSlot.NPU_AGENT, owner) {
            if (agentOpen) {
                agentOpen = false
                agentReleases++
            }
        }
        try {
            // 1. Idle eviction after the configured timeout runs the shared NPU release hook.
            agentOpen = true
            assertNotNull(m.acquire(ModelSlot.NPU_AGENT))
            m.release(ModelSlot.NPU_AGENT)
            now += agentSpec.idleUnloadMs - 1
            assertTrue("Gemma 4 E2B must stay loaded before its idle timeout", m.tick().isEmpty())
            assertTrue(agentOpen)
            now += 1
            assertEquals(setOf(ModelSlot.NPU_AGENT), m.tick())
            assertFalse("idle eviction must invoke the native release hook", agentOpen)
            assertEquals(1, agentReleases)

            // 2. RUNNING_LOW keeps the shared text/vision agent; COMPLETE releases it.
            agentOpen = true
            assertNotNull(m.acquire(ModelSlot.NPU_AGENT))
            m.release(ModelSlot.NPU_AGENT)
            assertTrue(
                m.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW).isEmpty()
            )
            assertTrue(agentOpen)
            val trimmed = m.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE)
            assertTrue(ModelSlot.NPU_AGENT in trimmed)
            assertFalse("TRIM_MEMORY_COMPLETE must invoke the shared NPU release hook", agentOpen)
            assertEquals(2, agentReleases)
        } finally {
            m.unloadAll()
            AgentModels.nativeHooks.unbind(ModelSlot.NPU_AGENT, owner)
        }
    }

    @Test fun modelPathsAndProductionResidencyPointToSingleGemma4Model() {
        val gemma = "models/gemma-4-E2B-it_Google_Tensor_G6.litertlm"
        assertEquals(gemma, ModelPaths.ROUTER)
        assertEquals(gemma, ModelPaths.NPU_VISION)
        val m = AgentModels.buildResidency()
        val npuSpecs = ModelSlot.values().mapNotNull { m.spec(it) }
            .filter { it.slot == ModelSlot.NPU_AGENT || it.slot == ModelSlot.NPU_VISION || it.slot.vlm }
        assertEquals(1, npuSpecs.size)
        assertEquals(ModelSlot.NPU_AGENT, npuSpecs.single().slot)
        assertEquals(gemma, npuSpecs.single().fileName)
        assertEquals(3_600L * mb, npuSpecs.sumOf { it.estimatedRssBytes })
        assertNotNull(m.spec(ModelSlot.KWS))
        assertNotNull(m.spec(ModelSlot.EMBEDDING_GEMMA))
    }
}
