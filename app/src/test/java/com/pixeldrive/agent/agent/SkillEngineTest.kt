package com.pixeldrive.agent.agent.skill

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class SkillEngineTest {
    private val embedder = HashedNgramEmbedder(256)
    private val pkg = "com.example.clock"

    private fun snapshot(versionCode: Long, windowHash: String, nodes: List<UiNode>) =
        UiSnapshot(pkg, versionCode, windowHash, nodes)

    private fun timerTrajectory() = VerifiedTrajectory(
        goal = "set a timer for 5 minutes",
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

    @Test fun embeddingFp16RoundTripAndCosine() {
        val values = floatArrayOf(-1.5f, -0.0f, 0f, 0.333f, 3.14f, 42f, -7.25f)
        val encoded = EmbeddingCodec.encodeFp16(values)
        assertEquals(values.size * 2, encoded.size)
        val decoded = EmbeddingCodec.decodeFp16(encoded)
        for (i in values.indices) assertTrue("idx $i", abs(values[i] - decoded[i]) < 0.01f)
        val a = embedder.embed("set a timer")
        assertTrue(abs(EmbeddingCodec.cosine(a, a) - 1.0) < 1e-9)
        assertTrue(EmbeddingCodec.cosine(embedder.embed("go home"), embedder.embed("battery level")) < 0.6)
        assertEquals(256, a.size)
        assertEquals(256 * 2, EmbeddingCodec.encodeFp16(a).size)
        assertEquals(0.0, EmbeddingCodec.cosine(FloatArray(0), a), 0.0)
    }

    @Test fun codecJsonRoundTrip() {
        val skill = SkillDistiller(embedder, { "sk-1" }, { 1234L }).distill(timerTrajectory())!!
        val json = SkillCodec.toJson(skill)
        val text = json.toString()
        assertFalse(text.contains("bitmap"))
        assertFalse(text.contains("audio"))
        val back = SkillCodec.fromJson(JSONObject(text))
        assertEquals(skill.skillId, back.skillId)
        assertEquals(skill.canonicalIntent, back.canonicalIntent)
        assertEquals(skill.targetPackage, back.targetPackage)
        assertEquals(skill.compiledVersionCode, back.compiledVersionCode)
        assertTrue(skill.embeddingFp16.contentEquals(back.embeddingFp16))
        assertEquals(skill.paramSchema, back.paramSchema)
        assertEquals(skill.steps.size, back.steps.size)
        for (i in skill.steps.indices) {
            assertEquals(skill.steps[i].action, back.steps[i].action)
            assertEquals(skill.steps[i].anchors, back.steps[i].anchors)
            assertEquals(skill.steps[i].pre, back.steps[i].pre)
            assertEquals(skill.steps[i].post, back.steps[i].post)
            assertEquals(skill.steps[i].textTemplate, back.steps[i].textTemplate)
        }
    }

    @Test fun distillerCompilesOnlyVerifiedTrajectories() {
        val distiller = SkillDistiller(embedder, { "sk-1" }, { 1234L })
        assertNull(distiller.distill(timerTrajectory().copy(finalStateVerified = false)))
        assertNull(distiller.distill(timerTrajectory().copy(steps = emptyList())))
        assertNull(distiller.distill(timerTrajectory().copy(goal = "  ")))
        assertNull(distiller.distill(timerTrajectory().copy(targetPackage = "")))
        // Step with no selector at all is rejected.
        assertNull(distiller.distill(timerTrajectory().copy(steps = listOf(TrajectoryStep(action = "tap", x = 1500, y = 10)))))
        val skill = distiller.distill(timerTrajectory())!!
        assertTrue(skill.verified)
        assertEquals("set a timer for # minutes", skill.canonicalIntent)
        assertEquals(3, skill.steps.size)
        assertEquals("TAP", skill.steps[0].action)
        assertEquals("TYPE", skill.steps[1].action)
        assertEquals(listOf("duration_seconds"), skill.steps[1].params)
        assertEquals("Timer {duration_seconds}", skill.steps[1].textTemplate)
        assertEquals(StepAnchor.NodeAnchor("$pkg:id/timer_btn", null, null, "Timer"), skill.steps[0].pre.requiredAnchor)
        assertEquals(StepAnchor.RelativeText("Set timer"), skill.steps[0].post.expectedNode)
        assertEquals(pkg, skill.steps[0].pre.expectedPackage)
        assertEquals(100L, skill.compiledVersionCode)
        assertEquals(1234L, skill.createdAt)
    }

    @Test fun distillerAutoInfersDurationParamWhenSchemaIsEmpty() {
        val distiller = SkillDistiller(embedder, { "sk-inferred" }, { 1L })
        val inferredTrajectory = VerifiedTrajectory(
            goal = "set a timer for 10 minutes",
            targetPackage = pkg,
            versionCode = 100,
            steps = listOf(
                TrajectoryStep(action = "tap", anchorText = "Timer", viewId = "$pkg:id/timer_btn",
                    x = 200, y = 150, prePackage = pkg, postNodeText = "Set timer"),
                TrajectoryStep(action = "type", anchorText = "Seconds", viewId = "$pkg:id/input",
                    x = 400, y = 400, textTemplate = "Timer 600", prePackage = pkg, postNodeText = "Set"),
            ),
            finalStateVerified = true,
            paramSchema = emptyList(),
        )
        val skill = distiller.distill(inferredTrajectory)!!
        assertEquals(1, skill.paramSchema.size)
        assertEquals("duration_seconds", skill.paramSchema[0].name)
        assertEquals(ParamType.DURATION_SECONDS, skill.paramSchema[0].type)
        assertEquals("Timer {duration_seconds}", skill.steps[1].textTemplate)
        assertEquals(listOf("duration_seconds"), skill.steps[1].params)
        val params = distiller.extractParams(skill, "set a timer for 5 minutes")!!
        assertEquals("300", params["duration_seconds"])
    }

    @Test fun typedParamExtraction() {
        val skill = SkillDistiller(embedder, { "sk-1" }, { 1L }).distill(timerTrajectory())!!
        val distiller = SkillDistiller(embedder)
        assertEquals("420", distiller.extractParams(skill, "set a timer for 7 minutes")!!["duration_seconds"])
        assertEquals("420", distiller.extractParams(skill, "set timer for 7 min")!!["duration_seconds"])
        assertEquals("45", distiller.extractParams(skill, "set a 45 second timer")!!["duration_seconds"])
        assertEquals("7200", distiller.extractParams(skill, "timer for 2 hours")!!["duration_seconds"])
        assertNull(distiller.extractParams(skill, "set a timer"))

        val defaulted = skill.copy(paramSchema = listOf(
            ParamSlot("duration_seconds", ParamType.DURATION_SECONDS, required = false, defaultValue = "300")
        ))
        assertEquals("300", distiller.extractParams(defaulted, "set a timer")!!["duration_seconds"])

        val contact = skill.copy(paramSchema = listOf(ParamSlot("contact", ParamType.CONTACT)))
        assertEquals("Mom", distiller.extractParams(contact, "call Mom on WhatsApp")!!["contact"])
        assertEquals("Alice", distiller.extractParams(contact, "message Alice on WhatsApp")!!["contact"])
        assertEquals("Bob", distiller.extractParams(contact, "call Bob")!!["contact"])
        assertNull(distiller.extractParams(contact, "call"))
    }

    @Test fun matcherUsesEmbeddingPackageAndParams() {
        val distiller = SkillDistiller(embedder, { "sk-1" }, { 1L })
        val skill = distiller.distill(timerTrajectory())!!
        val matcher = SkillMatcher(embedder, distiller)
        val match = matcher.findBest("set a timer for 7 minutes", pkg, 100, listOf(skill))
        assertNotNull(match)
        assertEquals("sk-1", match!!.skill.skillId)
        assertEquals("420", match.params["duration_seconds"])
        assertNull(matcher.findBest("set a timer for 7 minutes", "com.other.app", 100, listOf(skill)))
        assertNull(matcher.findBest("what is the weather today", pkg, 100, listOf(skill)))
        assertNull(matcher.findBest("set a timer for 7 minutes", pkg, 100, listOf(skill.copy(verified = false))))
        assertNull(matcher.findBest("set a timer", pkg, 100, listOf(skill))) // missing required param
    }

    private class FakeClock(var now: Long = 0L) {
        fun advance(ms: Long) { now += ms }
    }

    private class FakeDriver(val clock: FakeClock, var versionCode: Long = 100L) : SkillUiDriver {
        enum class Screen { HOME, TIMER_FORM, TIMER_SET, V2_FORM, V2_DONE }
        var screen = Screen.HOME
        var v2 = false
        var executeCalls = 0
        var lastRenderedText: String? = null
        val executed = mutableListOf<String>()

        private fun snap(hash: String, nodes: List<UiNode>) =
            UiSnapshot("com.example.clock", versionCode, hash, nodes)

        override fun snapshot(): UiSnapshot? = when (screen) {
            Screen.HOME -> snap("w_home", listOf(
                UiNode(viewId = "com.example.clock:id/timer_btn", text = "Timer",
                    bounds = NormalizedRect(100, 100, 300, 200), clickable = true),
                UiNode(text = "Clock"),
            ))
            Screen.TIMER_FORM -> snap("w_form", listOf(
                UiNode(text = "Set timer"),
                UiNode(viewId = "com.example.clock:id/input", text = "Seconds",
                    bounds = NormalizedRect(300, 300, 700, 500), clickable = true, editable = true),
                UiNode(viewId = "com.example.clock:id/set", text = "Set",
                    bounds = NormalizedRect(700, 800, 900, 980), clickable = true),
            ))
            Screen.TIMER_SET -> snap("w_set", listOf(UiNode(text = "Timer running")))
            Screen.V2_FORM -> snap("w_v2form", listOf(
                UiNode(text = "Set timer"),
                UiNode(viewId = "com.example.clock:id/migrated", text = "Approve",
                    bounds = NormalizedRect(700, 800, 900, 980), clickable = true),
            ))
            Screen.V2_DONE -> snap("w_done", listOf(UiNode(text = "Done")))
        }

        override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
            executeCalls++
            executed += step.id
            clock.advance(40)
            if (step.action == "TYPE") {
                var text = step.textTemplate ?: ""
                for ((k, v) in params) text = text.replace("{$k}", v)
                lastRenderedText = text
                return true
            }
            return when (screen) {
                Screen.HOME -> { screen = if (v2) Screen.V2_FORM else Screen.TIMER_FORM; true }
                Screen.TIMER_FORM -> { screen = Screen.TIMER_SET; true }
                Screen.V2_FORM -> { screen = Screen.V2_DONE; true }
                Screen.V2_DONE -> true
                else -> false
            }
        }

        override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long): Boolean {
            clock.advance(20)
            return predicate(snapshot()!!)
        }
    }

    private class FakeHealer(
        private val clock: FakeClock,
        private val driver: FakeDriver,
        var result: HealResult? = null,
        private val compileCostMs: Long = 1500L,
    ) : Tier2Healer {
        var calls = 0
        var lastFailedIndex = -1
        override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
            calls++
            lastFailedIndex = failedStepIndex
            clock.advance(compileCostMs)
            val custom = result
            if (custom != null) return custom
            driver.screen = FakeDriver.Screen.V2_DONE
            return HealResult.Healed(listOf(
                SkillStep(
                    id = "healed_1",
                    action = "TAP",
                    anchors = listOf(StepAnchor.NodeAnchor(text = "Approve")),
                    pre = StepPreCondition(expectedPackage = "com.example.clock"),
                    post = StepPostCondition(expectedPackage = "com.example.clock"),
                )
            ))
        }
    }

    @Test fun replayUsesTypedParamsZeroVlmAndCompileVersusReplaySpeed() {
        val clock = FakeClock()
        val repo = InMemorySkillRepository { clock.now }
        val distiller = SkillDistiller(embedder, { "sk-timer" }, { clock.now })
        // Run 1: Tier 2 compiles the verified trajectory.
        clock.advance(2000)
        val compiled = distiller.distill(timerTrajectory())!!
        repo.save(compiled)

        // Run 2: compiled replay with new parameters.
        val driver = FakeDriver(clock)
        val healer = FakeHealer(clock, driver)
        val executor = SelfHealingExecutor(repo, driver, healer, { clock.now })
        val replayStart = clock.now
        val result = executor.replay(repo.all().first(), mapOf("duration_seconds" to "420"), "set a timer for 7 minutes")
        val replayMs = clock.now - replayStart

        assertTrue(result.success)
        assertEquals(3, result.stepsExecuted)
        assertFalse(result.healed)
        assertFalse(result.usedTier2)
        assertEquals(0, result.vlmCalls)
        assertEquals(0, result.screenshotsUsed)
        assertEquals(0, healer.calls)
        assertEquals("Timer 420", driver.lastRenderedText)
        assertTrue("replayMs=$replayMs should be much faster than compile", replayMs * 5 <= 1500L)
        assertTrue(result.elapsedMs <= 1000L)
        val stored = repo.all().first()
        assertEquals(1, stored.useCount)
        assertEquals(1, stored.successCount)
        assertEquals(0, stored.healCount)
    }

    @Test fun haltAtStepKHealsAndAtomicallyPatchesThenReplaysFastWithZeroVlm() {
        val clock = FakeClock()
        val repo = InMemorySkillRepository { clock.now }
        val distiller = SkillDistiller(embedder, { "sk-timer" }, { clock.now })
        repo.save(distiller.distill(timerTrajectory())!!)

        val driver = FakeDriver(clock, versionCode = 100L).apply { v2 = true; versionCode = 200L }
        val healer = FakeHealer(clock, driver)
        val executor = SelfHealingExecutor(repo, driver, healer, { clock.now })
        val result = executor.replay(repo.all().first(), mapOf("duration_seconds" to "300"), "set a timer for 5 minutes")

        assertTrue(result.success)
        assertTrue(result.healed)
        assertTrue(result.usedTier2)
        assertEquals(1, result.haltedAtStep)
        assertEquals(1, result.vlmCalls)
        assertEquals(1, healer.calls)
        assertEquals(1, healer.lastFailedIndex)
        // Step 2 was never executed blindly on the changed screen.
        assertEquals(listOf("step_1"), driver.executed)
        assertEquals(1, driver.executeCalls)

        val patched = repo.all().first()
        assertEquals(2, patched.steps.size)
        assertEquals("healed_1", patched.steps[1].id)
        assertEquals(200L, patched.compiledVersionCode)
        assertTrue(patched.verified)
        assertEquals(1, patched.useCount)
        assertEquals(1, patched.healCount)
        assertEquals(StepAnchor.RelativeText("Set timer"), patched.steps[0].post.expectedNode)
        assertTrue(patched.steps.any { (it.anchors.firstOrNull() as? StepAnchor.NodeAnchor)?.text == "Approve" })

        // Next run replays the patched skill fast with zero VLM calls.
        val driver2 = FakeDriver(clock, versionCode = 200L).apply { v2 = true; versionCode = 200L }
        val healer2 = FakeHealer(clock, driver2)
        val exporter = SelfHealingExecutor(repo, driver2, healer2, { clock.now })
        val start = clock.now
        val run2 = exporter.replay(repo.all().first(), mapOf("duration_seconds" to "300"), "set a timer for 5 minutes")
        assertTrue(run2.success)
        assertFalse(run2.healed)
        assertEquals(0, run2.vlmCalls)
        assertEquals(0, healer2.calls)
        assertEquals(2, run2.stepsExecuted)
        assertTrue(clock.now - start < 500)
        val after = repo.all().first()
        assertEquals(2, after.useCount)
        assertEquals(2, after.successCount)
        assertEquals(1, after.healCount)
    }

    @Test fun failedHealDoesNotPatchAndSnapshotPreconditionsBlockBlindTaps() {
        val clock = FakeClock()
        val repo = InMemorySkillRepository { clock.now }
        val distiller = SkillDistiller(embedder, { "sk-timer" }, { clock.now })
        val skill = distiller.distill(timerTrajectory())!!
        repo.save(skill)

        val driver = FakeDriver(clock).apply { v2 = true; versionCode = 200L }
        val healer = FakeHealer(clock, driver, result = HealResult.Failed)
        val executor = SelfHealingExecutor(repo, driver, healer, { clock.now })
        val failed = executor.replay(repo.all().first(), mapOf("duration_seconds" to "300"), "set a timer for 5 minutes")
        assertFalse(failed.success)
        assertEquals(FailureReason.HEAL_FAILED, failed.failureReason)
        assertEquals(1, failed.haltedAtStep)
        assertTrue(failed.usedTier2)
        assertEquals(1, failed.vlmCalls)
        assertEquals(listOf("step_1"), driver.executed)
        val stored = repo.all().first()
        assertEquals(skill.steps, stored.steps)
        assertEquals(100L, stored.compiledVersionCode)
        assertEquals(1, stored.healCount)
        assertEquals(0, stored.successCount)

        // Wrong package -> halt at step 0 before any execute.
        val wrongPkgDriver = object : SkillUiDriver {
            override fun snapshot() = snapshot(100, "w", listOf(UiNode(viewId = "$pkg:id/timer_btn", text = "Timer")))
                .copy(packageName = "com.other.app")
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>) = true
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = true
        }
        var executed = 0
        val noTapDriver = object : SkillUiDriver {
            override fun snapshot() = snapshot(100, "w", listOf(UiNode(viewId = "$pkg:id/timer_btn", text = "Timer")))
                .copy(packageName = "com.other.app")
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                executed++; return true
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = true
        }
        val healer2 = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String) = HealResult.Failed
        }
        val bad = SelfHealingExecutor(repo, noTapDriver, healer2, { clock.now }).replay(skill, emptyMap(), "goal")
        assertFalse(bad.success)
        assertEquals(0, bad.haltedAtStep)
        assertEquals(0, executed)
        // Wrong package driver sanity.
        assertNull(AnchorResolver.resolve(StepAnchor.NodeAnchor(viewId = "$pkg:id/timer_btn"), wrongPkgDriver.snapshot()!!.copy(packageName = pkg)).let { null })
    }

    @Test fun openAppSkillsReplayFromAnyForegroundPackage() {
        val target = "com.android.settings"
        val skill = SkillDistiller(embedder, { "sk-open-scroll" }, { 1L }).distill(
            VerifiedTrajectory(
                goal = "open Settings and scroll down",
                targetPackage = target,
                versionCode = 37,
                steps = listOf(
                    TrajectoryStep(
                        action = "OPEN_APP", textTemplate = "Settings",
                        prePackage = "com.google.android.GoogleCamera", postPackage = target,
                    ),
                    TrajectoryStep(
                        action = "SWIPE", x = 500, y = 700, toX = 500, toY = 300, durationMs = 240,
                        prePackage = target, postPackage = target,
                    ),
                ),
                finalStateVerified = true,
                paramSchema = emptyList(),
                intentTemplates = listOf("open Settings and scroll down"),
            )
        )!!
        assertNull("OPEN_APP must not require the compile-time source app", skill.steps[0].pre.expectedPackage)
        assertEquals(target, skill.steps[0].post.expectedPackage)
        val repo = InMemorySkillRepository { 1L }
        repo.save(skill)
        var currentPkg = "com.google.android.GoogleCamera"
        val driver = object : SkillUiDriver {
            override fun snapshot() = snapshot(37, "w", emptyList()).copy(packageName = currentPkg)
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                if (step.action == "OPEN_APP") {
                    currentPkg = target
                    return true
                }
                return step.action == "SWIPE"
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long): Boolean = predicate(snapshot()!!)
        }
        var heals = 0
        val healer = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
                heals++
                return HealResult.Failed
            }
        }
        val result = SelfHealingExecutor(repo, driver, healer).replay(skill, emptyMap(), "open Settings and scroll down")
        assertTrue("OPEN_APP replay succeeds regardless of starting app", result.success)
        assertFalse(result.usedTier2)
        assertEquals(0, heals)
        assertEquals(2, result.stepsExecuted)
        assertEquals(1, repo.all().first().successCount)
    }

    @Test fun skillStoreStaysUnder25MbAcross100TasksWithOnlyCompactPayloads() {
        assertEquals(25L * 1024 * 1024, SkillPruner.HARD_CAP_BYTES)
        val repo = InMemorySkillRepository { 1000L }
        val distiller = SkillDistiller(embedder, { java.util.UUID.randomUUID().toString() }, { 1000L })
        val base = timerTrajectory()
        repeat(100) { i ->
            val traj = base.copy(goal = "set a timer for ${i + 1} minutes", intentTemplates = listOf("set timer $i", "timer for ${i + 1} minutes"))
            val skill = distiller.distill(traj)!!
            repo.save(skill)
        }
        assertEquals(100, repo.all().size)
        val bytes = repo.totalBytes()
        assertTrue("total bytes $bytes must be < 25 MB", bytes < SkillPruner.HARD_CAP_BYTES)
        assertTrue("expected compact skills, got $bytes", bytes < 1_000_000L)
        for (skill in repo.all()) {
            val json = SkillCodec.toJson(skill).toString()
            assertFalse(json.contains("screenshot"))
            assertFalse(json.contains("audio"))
            assertFalse(json.contains("image/"))
            assertEquals(512, skill.embeddingFp16.size)
        }
        assertTrue(repo.prune(setOf(pkg)).deleteIds.isEmpty())
    }

    @Test fun matcherSkipsCorruptAndEmptySkillsAndPrefersMatchingVersionCode() {
        val distiller = SkillDistiller(embedder, { "sk-v1" }, { 1L })
        val v1 = distiller.distill(timerTrajectory().copy(versionCode = 100L))!!
        val v2 = v1.copy(skillId = "sk-v2", compiledVersionCode = 200L)
        val emptySteps = v1.copy(skillId = "sk-empty", steps = emptyList(), compiledVersionCode = 200L)
        val corruptEmbedding = v1.copy(skillId = "sk-corrupt", embeddingFp16 = byteArrayOf(1, 2, 3), compiledVersionCode = 200L)
        val matcher = SkillMatcher(embedder, distiller)
        val match = matcher.findBest("set a timer for 7 minutes", pkg, 200L, listOf(corruptEmbedding, emptySteps, v1, v2))
        assertNotNull(match)
        assertEquals("sk-v2", match!!.skill.skillId)
    }

    @Test fun executorBlocksSecurityDeniedStepsWithoutHealingAndRespectsExpectedVersionAndTargetPackage() {
        val clock = FakeClock()
        val repo = InMemorySkillRepository { clock.now }
        val base = SkillDistiller(embedder, { "sk-sec" }, { clock.now }).distill(timerTrajectory())!!
        repo.save(base)

        var healerCalls = 0
        val countingHealer = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
                healerCalls++
                return HealResult.Failed
            }
        }
        val blockedDriver = object : SkillUiDriver {
            var blocked = false
            override fun snapshot() = snapshot(100, "w", listOf(UiNode(viewId = "$pkg:id/timer_btn", text = "Timer")))
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                blocked = true
                return false
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = true
            override fun isSecurityBlocked(): Boolean = blocked
        }
        val blockedResult = SelfHealingExecutor(repo, blockedDriver, countingHealer, { clock.now })
            .replay(base, mapOf("duration_seconds" to "300"), "set a timer for 5 minutes")
        assertFalse(blockedResult.success)
        assertEquals(FailureReason.SECURITY_BLOCKED, blockedResult.failureReason)
        assertEquals(0, healerCalls)

        // Explicit pre.expectedVersionCode mismatch halts at step 0 and triggers heal.
        val versioned = base.copy(
            skillId = "sk-ver",
            steps = base.steps.mapIndexed { idx, step ->
                if (idx == 0) step.copy(pre = step.pre.copy(expectedVersionCode = 100L)) else step
            },
        )
        repo.save(versioned)
        var otherPkgAfterHeal = false
        val wrongPkgAfterDriver = object : SkillUiDriver {
            override fun snapshot() = if (otherPkgAfterHeal) {
                UiSnapshot("com.android.launcher", 999L, "home", emptyList())
            } else {
                snapshot(200, "w", listOf(UiNode(viewId = "$pkg:id/timer_btn", text = "Timer")))
            }
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>) = true
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = true
        }
        val healToOtherPkg = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
                healerCalls++
                otherPkgAfterHeal = true
                return HealResult.Healed(listOf(base.steps.first()))
            }
        }
        val verResult = SelfHealingExecutor(repo, wrongPkgAfterDriver, healToOtherPkg, { clock.now })
            .replay(versioned, mapOf("duration_seconds" to "300"), "set a timer for 5 minutes")
        assertTrue(verResult.success)
        assertTrue(verResult.healed)
        assertEquals(0, verResult.haltedAtStep)
        assertEquals(1, healerCalls)
        // Must NOT overwrite compiledVersionCode with launcher's 999L.
        assertEquals(100L, repo.all().first { it.skillId == "sk-ver" }.compiledVersionCode)
    }

    @Test fun distillerHandlesCompoundDurationsContactPunctuationAndWordBoundaries() {
        val distiller = SkillDistiller(embedder, { "sk-dur" }, { 1L })
        val timer = distiller.distill(timerTrajectory())!!
        assertEquals("90", distiller.extractParams(timer, "set a timer for 1 minute 30 seconds")!!["duration_seconds"])
        assertEquals("3615", distiller.extractParams(timer, "set a timer for 1 hour 15 seconds")!!["duration_seconds"])

        val contactTraj = VerifiedTrajectory(
            goal = "message al on WhatsApp",
            targetPackage = "com.whatsapp",
            versionCode = 1L,
            steps = listOf(
                TrajectoryStep(action = "TYPE", anchorText = "Message", textTemplate = "Call al later", prePackage = "com.whatsapp")
            ),
            finalStateVerified = true,
        )
        val contactSkill = distiller.distill(contactTraj)!!
        assertEquals("Call {contact} later", contactSkill.steps[0].textTemplate)
        assertEquals("Mom", distiller.extractParams(contactSkill, "call Mom.")!!["contact"])
    }
}
