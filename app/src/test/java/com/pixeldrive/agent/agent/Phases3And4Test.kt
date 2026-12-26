package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class Phases3And4Test {

    @Test fun audioRingBufferKeepsTrailingWindowInOrder() {
        val ring = AudioRingBuffer(capacitySamples = 5)
        ring.write(floatArrayOf(1f, 2f, 3f))
        assertEquals(listOf(1f, 2f, 3f), ring.snapshot().toList())
        ring.write(floatArrayOf(4f, 5f, 6f, 7f))
        assertEquals(listOf(3f, 4f, 5f, 6f, 7f), ring.snapshot().toList())
        ring.clear()
        assertEquals(0, ring.size())
    }

    @Test fun turnEndpointStateMachineFastCommitsHoldsMidSentenceAndFallsBack() {
        val sm = TurnEndpointStateMachine(turnThreshold = 0.5f, maxSilenceMs = 2_000L, shortCommitMs = 400L)
        sm.onSpeechFrame(1_000L)
        sm.onPartial("scroll down", 1_000L)
        assertEquals(TurnEndpointStateMachine.Decision.COMMIT_SHORT_FAST, sm.evaluatePause(1_450L, "scroll down"))

        sm.reset()
        sm.onSpeechFrame(2_000L)
        sm.onPartial("show me the directions to", 2_000L)
        // Smart Turn says incomplete (0.2 < 0.5) -> HOLD.
        assertEquals(
            TurnEndpointStateMachine.Decision.HOLD_LISTENING,
            sm.evaluatePause(2_500L, "show me the directions to", smartTurnScore = 0.2f),
        )
        // Heuristic fallback without model also holds trailing "to" open.
        assertEquals(
            TurnEndpointStateMachine.Decision.HOLD_LISTENING,
            sm.evaluatePause(2_600L, "show me the directions to", smartTurnScore = null),
        )
        // Smart Turn says complete (0.8 >= 0.5) -> COMMIT.
        assertEquals(
            TurnEndpointStateMachine.Decision.COMMIT_TURN_COMPLETE,
            sm.evaluatePause(2_700L, "show me the directions to lafayette cafe", smartTurnScore = 0.8f),
        )
        // Max silence (2.0 s) ALWAYS commits fallback even if Smart Turn is low.
        assertEquals(
            TurnEndpointStateMachine.Decision.COMMIT_MAX_SILENCE_FALLBACK,
            sm.evaluatePause(4_050L, "show me the directions to", smartTurnScore = 0.1f),
        )
    }

    @Test fun hybridSomDetectsSparseMergesByPriorityAndValidatesIds() {
        val sparseMapsNodes = listOf(
            PickNode(1, "Search", "tap", bounds = NormalizedRect(20, 40, 980, 120)),
            PickNode(2, "Directions", "tap", bounds = NormalizedRect(40, 820, 300, 900)),
        )
        assertTrue(SomSparseDetector.isSparse("com.google.android.apps.maps", sparseMapsNodes))
        assertFalse(
            SomSparseDetector.isSparse(
                "com.android.settings",
                (1..8).map { i -> PickNode(i, "Row $i", "tap", bounds = NormalizedRect(0, i * 100, 1000, i * 100 + 80)) },
            ),
        )

        val merged = SomNmsMerger.merge(
            listOf(
                SomCandidate("Directions", NormalizedRect(40, 820, 300, 900), "ax", 1.0f),
                SomCandidate("Dir", NormalizedRect(45, 822, 295, 898), "ocr", 0.99f), // overlaps ax -> suppressed
                SomCandidate("Menu", NormalizedRect(320, 820, 560, 900), "ocr", 0.92f),
                SomCandidate("Icon", NormalizedRect(600, 820, 720, 900), "icon", 0.80f),
            ),
        )
        assertEquals(3, merged.size)
        assertEquals("Directions", merged[0].label)
        assertEquals("ax", merged[0].source)
        assertEquals("Menu", merged[1].label)
        assertEquals("Icon", merged[2].label)
        assertNotNull(SomNmsMerger.resolveValidTap(1, merged))
        assertNull(SomNmsMerger.resolveValidTap(0, merged))
        assertNull(SomNmsMerger.resolveValidTap(4, merged))
    }

    @Test fun matryoshkaVectorsHybridRetrievalSlotsAndDriftFallback() {
        val raw = FloatArray(512) { if (it < 4) 1f else 0f }
        val mrl = MatryoshkaVector.truncateAndNormalize(raw, dim = 256)
        assertEquals(256, mrl.size)
        var normSq = 0f
        for (v in mrl) normSq += v * v
        assertEquals(1.0f, sqrt(normSq), 1e-4f)
        assertEquals(1.0f, MatryoshkaVector.cosine(mrl, MatryoshkaVector.fromBytes(MatryoshkaVector.toBytes(mrl))), 1e-5f)

        val slotOut = ProceduralRetriever.substituteSlots(
            "walking directions to {place}",
            mapOf("place" to "Lafayette Cafe"),
        )
        assertEquals("walking directions to Lafayette Cafe", slotOut)

        val embGood = FloatArray(256) { if (it == 0) 1f else 0f }
        val embOther = FloatArray(256) { if (it == 1) 1f else 0f }
        val goodTraj = ProceduralTrajectory(
            id = 1,
            packageName = "com.google.android.apps.maps",
            appVersion = "11",
            intentTemplate = "walking directions to {place}",
            screenSignature = "place_card",
            steps = listOf("tap Directions", "tap Walking", "tap Start"),
            embedding = embGood,
            successes = 3,
            failures = 0,
        )
        val driftedTraj = goodTraj.copy(id = 2, failures = 3, successes = 1)
        assertTrue(driftedTraj.isDrifted())
        val otherTraj = goodTraj.copy(id = 3, intentTemplate = "open settings wifi", embedding = embOther)

        val hit = ProceduralRetriever.bestMatch(
            query = "walking directions to Lafayette Cafe",
            queryEmbedding = embGood,
            packageName = "com.google.android.apps.maps",
            candidates = listOf(driftedTraj, otherTraj, goodTraj),
        )
        assertEquals(1L, hit?.id)
    }
}
