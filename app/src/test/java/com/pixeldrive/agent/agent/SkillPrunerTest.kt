package com.pixeldrive.agent.agent.skill

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SkillPrunerTest {
    private fun skill(
        id: String,
        pkg: String = "com.example.app",
        lastUsedAt: Long = 100L,
        useCount: Int = 10,
        successCount: Int = 9,
        healCount: Int = 0,
    ) = Skill(
        skillId = id,
        canonicalIntent = "do $id",
        targetPackage = pkg,
        compiledVersionCode = 1,
        paramSchema = emptyList(),
        embeddingFp16 = ByteArray(512),
        steps = listOf(
            SkillStep(
                id = "s1", action = "TAP",
                anchors = listOf(StepAnchor.NodeAnchor(viewId = "$pkg:id/btn", text = "Go")),
            )
        ),
        intentTemplates = listOf("do $id"),
        useCount = useCount, successCount = successCount, healCount = healCount, lastUsedAt = lastUsedAt,
    )

    @Test fun deadPackagePruned() {
        val decision = SkillPruner.plan(
            listOf(skill("a", pkg = "com.installed"), skill("b", pkg = "com.uninstalled")),
            installedPackages = setOf("com.installed"),
        )
        assertEquals(setOf("b"), decision.deleteIds)
        assertEquals("package_uninstalled", decision.reasons["b"])
    }

    @Test fun chronicallyFailingAfterTwoHealsPruned() {
        val skills = listOf(
            skill("failing", useCount = 10, successCount = 2, healCount = 2),
            skill("borderline", useCount = 10, successCount = 5, healCount = 2), // 50% is not < 50%
            skill("oneHeal", useCount = 10, successCount = 1, healCount = 1),
            skill("fresh", useCount = 0, successCount = 0, healCount = 5), // successRate 1.0 until used
        )
        val decision = SkillPruner.plan(skills, setOf("com.example.app"))
        assertEquals(setOf("failing"), decision.deleteIds)
        assertEquals("low_success_after_heals", decision.reasons["failing"])
    }

    @Test fun lruSoftLimitAndHardCap() {
        val skills = (1..25).map { skill("s$it", lastUsedAt = it.toLong()) }
        val decision = SkillPruner.plan(
            skills,
            installedPackages = setOf("com.example.app"),
            sizeOf = { 1_000_000L },
            maxBytes = 25_000_000L,
            softLimitBytes = 5_000_000L,
        )
        assertEquals(20, decision.deleteIds.size)
        assertTrue(decision.deleteIds.containsAll((1..20).map { "s$it" }))
        assertEquals(20_000_000L, decision.bytesFreed)
        assertTrue(decision.reasons.values.all { it == "lru_soft_limit" })

        val big = (1..5).map { skill("b$it", lastUsedAt = it.toLong()) }
        val hard = SkillPruner.plan(
            big,
            installedPackages = setOf("com.example.app"),
            sizeOf = { 10_000_000L },
            maxBytes = 25_000_000L,
            softLimitBytes = 100_000_000L,
        )
        assertEquals(setOf("b1", "b2", "b3"), hard.deleteIds)
        assertTrue(hard.reasons.values.all { it == "hard_cap" })
        assertFalse(hard.deleteIds.contains("b5"))
    }

    @Test fun estimateBytesIsCompact() {
        val b = SkillPruner.estimateBytes(skill("x"))
        assertTrue("estimate=$b", b in 500L..2000L)
    }
}
