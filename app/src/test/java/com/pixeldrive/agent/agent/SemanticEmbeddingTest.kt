package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.HashedNgramEmbedder
import com.pixeldrive.agent.agent.skill.ParamSlot
import com.pixeldrive.agent.agent.skill.ParamType
import com.pixeldrive.agent.agent.skill.SkillDistiller
import com.pixeldrive.agent.agent.skill.SkillMatcher
import com.pixeldrive.agent.agent.skill.TrajectoryStep
import com.pixeldrive.agent.agent.skill.VerifiedTrajectory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** Real EmbeddingGemma semantic retrieval checks, run on the host JVM via LiteRT-LM JVM. */
class SemanticEmbeddingTest {
    private val pkg = "com.example.clock"

    private fun modelFile(): File? = listOf(
        File("models/embeddinggemma-300m.litertlm"),
        File("../models/embeddinggemma-300m.litertlm"),
        File("app/../models/embeddinggemma-300m.litertlm"),
    ).firstOrNull { it.isFile && it.length() > 0 }

    private fun timerTrajectory() = VerifiedTrajectory(
        goal = "set a timer for 10 minutes",
        targetPackage = pkg,
        versionCode = 100,
        steps = listOf(
            TrajectoryStep(action = "tap", anchorText = "Timer", viewId = "$pkg:id/timer_btn",
                x = 200, y = 150, prePackage = pkg, postNodeText = "Set timer"),
            TrajectoryStep(action = "type", anchorText = "Seconds", viewId = "$pkg:id/input",
                x = 400, y = 400, textTemplate = "Timer {duration_seconds}", prePackage = pkg, postNodeText = "Set"),
            TrajectoryStep(action = "tap", anchorText = "Set", viewId = "$pkg:id/set",
                x = 800, y = 900, prePackage = pkg, postNodeText = "Timer running"),
        ),
        finalStateVerified = true,
        paramSchema = listOf(ParamSlot("duration_seconds", ParamType.DURATION_SECONDS)),
        intentTemplates = listOf("set a timer for {duration_seconds} seconds"),
    )

    @Test fun tpuRouterEmbedderUsesRealEmbeddingGemmaNotHashedFallback() {
        val model = modelFile()
        assumeTrue("EmbeddingGemma model not downloaded (run scripts/download_models.sh embeddings)", model != null)
        val repoRoot = requireNotNull(model).parentFile?.parentFile
            ?: error("cannot infer repository root from ${model.absolutePath}")
        val cache = Files.createTempDirectory("router-embed-test").toFile()
        val router = TpuRouter(
            filesDir = repoRoot,
            externalFilesDir = null,
            dataDir = cache,
            cacheDir = cache,
        )
        try {
            assertTrue("TpuRouter must resolve the real EmbeddingGemma model", router.hasEmbeddingModel)
            val query = "start a 5 minute countdown"
            val vec = router.embedder.embed(query)
            assertFalse("TpuRouter embedder failed: ${router.embeddingError}", vec.isEmpty())
            assertNotNull(
                "TpuRouter silently used HashedNgramEmbedder instead of LiteRT EmbeddingGemma",
                router.embeddingBackend,
            )
            assertTrue(
                "TpuRouter embedder returned ${vec.size} dims; the 256-dim hash fallback must not be used",
                vec.size == 768,
            )
            val hashed = HashedNgramEmbedder(256).embed(query)
            assertFalse("TpuRouter embedder must not return the hash fallback", vec.contentEquals(hashed))

            // The router embedding must match a directly constructed LiteRtTextEmbedder
            // on the same model (proves the real EmbeddingEngine path, not a fallback).
            val direct = LiteRtTextEmbedder(requireNotNull(model), File(cache, "direct"))
            try {
                val directVec = direct.embed(query)
                assertFalse("direct LiteRtTextEmbedder failed: ${direct.lastError()}", directVec.isEmpty())
                assertEquals(768, directVec.size)
                var dot = 0.0
                for (i in vec.indices) dot += vec[i] * directVec[i]
                assertTrue("TpuRouter vector must match LiteRtTextEmbedder (cosine=$dot)", dot > 0.999)
            } finally {
                direct.close()
            }

            val distiller = SkillDistiller(router.embedder, { "skill-router-timer" }, { 1000L })
            val skill = distiller.distill(timerTrajectory())!!
            val match = SkillMatcher(router.embedder, distiller)
                .findBest(query, pkg, 100, listOf(skill))
            assertNotNull("TpuRouter.embedder must retrieve the compiled timer skill", match)
            assertEquals("300", match!!.params["duration_seconds"])
            assertTrue("semantic score should be high, got ${match.score}", match.score > 0.5)
        } finally {
            router.close()
            cache.deleteRecursively()
        }
    }

    @Test fun embeddingGemmaMatchesParaphrasedIntentToCompiledSkill() {
        val model = modelFile()
        assumeTrue("EmbeddingGemma model not downloaded (run scripts/download_models.sh embeddings)", model != null)
        val cache = Files.createTempDirectory("litert-embed-test").toFile()
        val embedder = LiteRtTextEmbedder(requireNotNull(model)!!, cache)
        try {
            val vec = embedder.embed("start a 5 minute countdown")
            assertFalse("EmbeddingGemma failed: ${embedder.lastError()}", vec.isEmpty())
            assertEquals("EmbeddingGemma-300m must return 768-dim vectors", 768, vec.size)
            assertNotNull("EmbeddingGemma backend must start", embedder.backendName)
            assertTrue(embedder.backendName == "CPU" || embedder.backendName == "NPU")

            val distiller = SkillDistiller(embedder, { "skill-timer" }, { 1000L })
            val skill = distiller.distill(timerTrajectory())!!
            assertEquals("set a timer for # minutes", skill.canonicalIntent)
            val matcher = SkillMatcher(embedder, distiller)
            val match = matcher.findBest("start a 5 minute countdown", pkg, 100, listOf(skill))
            assertNotNull(
                "Real semantic retrieval must match the paraphrase (dim=${vec.size}, backend=${embedder.backendName})",
                match,
            )
            assertEquals("300", match!!.params["duration_seconds"])
            assertTrue("semantic score should be high, got ${match.score}", match.score > 0.5)
        } finally {
            embedder.close()
            cache.deleteRecursively()
        }
    }

    @Test fun hashedNgramBaselineMissesTheSameParaphrase() {
        val hash = HashedNgramEmbedder(256)
        val distiller = SkillDistiller(hash, { "skill-timer" }, { 1000L })
        val skill = distiller.distill(timerTrajectory())!!
        val match = SkillMatcher(hash, distiller).findBest("start a 5 minute countdown", pkg, 100, listOf(skill))
        assertNull("the old hashed baseline should not match this paraphrase", match)
    }
}
