package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.AnchorResolver
import com.pixeldrive.agent.agent.skill.HashedNgramEmbedder
import com.pixeldrive.agent.agent.skill.HealResult
import com.pixeldrive.agent.agent.skill.InMemorySkillRepository
import com.pixeldrive.agent.agent.skill.NormalizedRect
import com.pixeldrive.agent.agent.skill.ParamType
import com.pixeldrive.agent.agent.skill.ResolvedAnchor
import com.pixeldrive.agent.agent.skill.SelfHealingExecutor
import com.pixeldrive.agent.agent.skill.Skill
import com.pixeldrive.agent.agent.skill.SkillDistiller
import com.pixeldrive.agent.agent.skill.SkillStep
import com.pixeldrive.agent.agent.skill.SkillUiDriver
import com.pixeldrive.agent.agent.skill.StepAnchor
import com.pixeldrive.agent.agent.skill.Tier2Healer
import com.pixeldrive.agent.agent.skill.TrajectoryStep
import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import com.pixeldrive.agent.agent.skill.VerifiedTrajectory
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TrajectoryAndRoutingTest {
    private val embedder = HashedNgramEmbedder(256)
    private val pkg = "com.example.clock"

    private fun snap(hash: String, nodes: List<UiNode> = emptyList()) =
        UiSnapshot(pkg, 100, hash, nodes)

    @Test fun trajectoryMapperToDistillerPreservesSwipeWaitAppFunctionAndPostConditions() {
        val before = snap(
            "w_home",
            listOf(
                UiNode(
                    viewId = "$pkg:id/timer_btn", text = "Timer",
                    bounds = NormalizedRect(100, 100, 300, 200), clickable = true,
                ),
            ),
        )
        val form = snap("w_form")
        val scrolled = snap("w_scrolled")
        val waited = snap("w_waited")
        val function = snap("w_function")
        val steps = listOf(
            TrajectoryMapper.fromAction(AgentAction.Tap(200, 150), before, form),
            TrajectoryMapper.fromAction(AgentAction.TypeText("Timer 600"), form, scrolled),
            TrajectoryMapper.fromAction(AgentAction.Swipe(500, 760, 500, 260, 220), scrolled, waited),
            TrajectoryMapper.fromAction(AgentAction.Wait(300), waited, function),
            TrajectoryMapper.fromAction(
                AgentAction.AppFunction("com.spotify.music", "start_playback", mapOf("query" to "jazz")),
                function, function,
            ),
        )
        val trajectory = VerifiedTrajectory(
            goal = "set a timer for 10 minutes",
            targetPackage = pkg,
            versionCode = 100,
            steps = steps,
            finalStateVerified = true,
            paramSchema = emptyList(),
            canonicalIntent = "set timer",
            intentTemplates = listOf("set timer {duration_seconds}"),
        )
        val skill = SkillDistiller(embedder, { "sk-round-trip" }, { 1L }).distill(trajectory)
        assertNotNull(skill)
        skill!!
        assertEquals(listOf("TAP", "TYPE", "SWIPE", "WAIT", "APP_FUNCTION"), skill.steps.map { it.action })
        assertEquals("duration_seconds", skill.paramSchema.single().name)
        assertEquals(ParamType.DURATION_SECONDS, skill.paramSchema.single().type)
        assertEquals("Timer {duration_seconds}", skill.steps[1].textTemplate)
        assertEquals(listOf("duration_seconds"), skill.steps[1].params)
        assertTrue(skill.steps[1].anchors.isEmpty())
        assertEquals("w_home", skill.steps[0].pre.expectedWindowHash)
        assertEquals("w_form", skill.steps[0].post.expectedWindowHash)
        val swipeAnchors = skill.steps[2].anchors.filterIsInstance<StepAnchor.NormalizedCoord>()
        assertEquals(2, swipeAnchors.size)
        assertEquals(500, swipeAnchors[0].x)
        assertEquals(760, swipeAnchors[0].y)
        assertEquals(500, swipeAnchors[1].x)
        assertEquals(260, swipeAnchors[1].y)
        assertEquals(220L, skill.steps[2].durationMs)
        assertEquals("WAIT", skill.steps[3].action)
        assertTrue(skill.steps[3].anchors.isEmpty())
        assertEquals(300L, skill.steps[3].durationMs)
        assertTrue(skill.steps[4].anchors.any { it is StepAnchor.IntentAction })
        val appFunction = skill.steps[4].anchors.first { it is StepAnchor.IntentAction } as StepAnchor.IntentAction
        assertEquals("start_playback", appFunction.action)
        assertEquals("com.spotify.music", JSONObject(appFunction.dataUri!!).optString("package"))
        // Anchorless TYPE and WAIT steps are executable; swipe's normalized coordinates survive without UI nodes.
        val executorSnapshot = snap("w_any")
        assertNotNull(AnchorResolver.resolveAny(skill.steps[2].anchors, executorSnapshot))
        assertNull(AnchorResolver.resolveAny(skill.steps[3].anchors, executorSnapshot))
    }

    @Test fun emptySchemaInferenceAppliesDistillerSuggestionAndParsesSafely() {
        val raw = """{"canonical_intent":"set timer","intent_templates":["start a {duration_seconds} second timer"],
            "param_schema":[{"name":"duration_seconds","type":"DURATION_SECONDS","required":true,"description":"seconds"},
            {"name":"bad name","type":"STRING"},{"name":"x","type":"NOT_A_TYPE"}]}"""
        val suggestion = SkillDistiller.parseSuggestion(raw)!!
        assertEquals("set timer", suggestion.canonicalIntent)
        assertEquals(listOf("start a {duration_seconds} second timer"), suggestion.intentTemplates)
        assertEquals(1, suggestion.paramSchema.size)
        assertEquals("duration_seconds", suggestion.paramSchema.single().name)
        assertNull(SkillDistiller.parseSuggestion("not json"))
        assertNull(SkillDistiller.parseSuggestion("{}"))

        val trajectory = VerifiedTrajectory(
            goal = "set a timer for 10 minutes",
            targetPackage = pkg,
            versionCode = 100,
            steps = listOf(
                TrajectoryStep(action = "TYPE", textTemplate = "Timer 600", prePackage = pkg, postWindowHash = "w_done"),
            ),
            finalStateVerified = true,
            paramSchema = emptyList(),
            canonicalIntent = null,
        )
        val applied = SkillDistiller.applySuggestion(trajectory, suggestion)
        val skill = SkillDistiller(embedder).distill(applied)!!
        assertEquals("duration_seconds", skill.paramSchema.single().name)
        assertEquals("Timer {duration_seconds}", skill.steps.single().textTemplate)
        assertEquals("set timer", skill.canonicalIntent)
        assertEquals(listOf("start a {duration_seconds} second timer"), skill.intentTemplates)
        assertEquals("w_done", skill.steps.single().post.expectedWindowHash)
    }

    @Test fun executorReplaysAnchorlessStepsAndStopsOnHumanTakeover() {
        val clock = 10L
        val repo = InMemorySkillRepository { clock }
        val skill = SkillDistiller(embedder, { "sk-anchorless" }, { clock }).distill(
            VerifiedTrajectory(
                goal = "type hello",
                targetPackage = pkg,
                versionCode = 100,
                steps = listOf(
                    TrajectoryStep(action = "TYPE", textTemplate = "hello", prePackage = pkg, preWindowHash = "w"),
                    TrajectoryStep(action = "WAIT", durationMs = 100, prePackage = pkg, preWindowHash = "w"),
                ),
                finalStateVerified = true,
            ),
        )!!
        repo.save(skill)
        var active = true
        var executions = 0
        val driver = object : SkillUiDriver {
            override fun snapshot() = snap("w")
            override fun isActive() = active
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                executions++
                return true
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = predicate(snap("w"))
        }
        var healCalls = 0
        val healer = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
                healCalls++
                return HealResult.Failed
            }
        }
        val ok = SelfHealingExecutor(repo, driver, healer, { clock }).replay(skill, emptyMap(), "type hello")
        assertTrue(ok.success)
        assertEquals(2, ok.stepsExecuted)
        assertEquals(2, executions)
        assertEquals(0, healCalls)

        // Swipe-only skill executes via normalized anchors even without clickable nodes.
        val swipeSkill = SkillDistiller(embedder, { "sk-swipe" }, { clock }).distill(
            VerifiedTrajectory(
                goal = "scroll down",
                targetPackage = pkg,
                versionCode = 100,
                steps = listOf(TrajectoryStep(action = "SWIPE", x = 500, y = 760, toX = 500, toY = 260, durationMs = 220, prePackage = pkg)),
                finalStateVerified = true,
            ),
        )!!
        repo.save(swipeSkill)
        var swipeStep: SkillStep? = null
        val swipeDriver = object : SkillUiDriver {
            override fun snapshot() = snap("w")
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                swipeStep = step
                return true
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = predicate(snap("w"))
        }
        val swipeResult = SelfHealingExecutor(repo, swipeDriver, healer, { clock }).replay(swipeSkill, emptyMap(), "scroll down")
        assertTrue(swipeResult.success)
        assertEquals(2, swipeStep!!.anchors.filterIsInstance<StepAnchor.NormalizedCoord>().size)
        assertEquals(220L, swipeStep!!.durationMs)

        // Human takeover after one step cancels replay without healing or executing the second step.
        val twoStep = SkillDistiller(embedder, { "sk-cancel" }, { clock }).distill(
            VerifiedTrajectory(
                goal = "run timer",
                targetPackage = pkg,
                versionCode = 100,
                steps = listOf(
                    TrajectoryStep(action = "TAP", anchorText = "Timer", viewId = "$pkg:id/timer", x = 200, y = 150, prePackage = pkg),
                    TrajectoryStep(action = "TAP", anchorText = "Set", viewId = "$pkg:id/set", x = 800, y = 900, prePackage = pkg),
                ),
                finalStateVerified = true,
            ),
        )!!
        repo.save(twoStep)
        var cancelActive = true
        var cancelExecutions = 0
        var cancelHeals = 0
        val snapWithNodes = snap(
            "w",
            listOf(
                UiNode(viewId = "$pkg:id/timer", text = "Timer", bounds = NormalizedRect(100, 100, 300, 200), clickable = true),
                UiNode(viewId = "$pkg:id/set", text = "Set", bounds = NormalizedRect(700, 800, 900, 980), clickable = true),
            ),
        )
        val cancelDriver = object : SkillUiDriver {
            override fun snapshot() = snapWithNodes
            override fun isActive() = cancelActive
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                cancelExecutions++
                return true
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long): Boolean {
                cancelActive = false // simulate human touch during post-condition wait
                return false
            }
        }
        val cancelHealer = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
                cancelHeals++
                return HealResult.Failed
            }
        }
        val cancelled = SelfHealingExecutor(repo, cancelDriver, cancelHealer, { clock })
            .replay(twoStep, emptyMap(), "run timer")
        assertFalse(cancelled.success)
        assertEquals(com.pixeldrive.agent.agent.skill.FailureReason.CANCELLED, cancelled.failureReason)
        assertEquals(1, cancelExecutions)
        assertEquals(0, cancelHeals)
    }

    @Test fun mapperToDistillerToExecutorRoundTripExecutesAllStepTypes() {
        val home = snap(
            "w_home",
            listOf(
                UiNode(
                    viewId = "$pkg:id/timer_btn", text = "Timer",
                    bounds = NormalizedRect(100, 100, 300, 200), clickable = true,
                ),
            ),
        )
        val form = snap("w_form")
        val typed = snap("w_typed")
        val swiped = snap("w_swiped")
        val waited = snap("w_waited")
        val done = snap("w_done")
        val steps = listOf(
            TrajectoryMapper.fromAction(AgentAction.Tap(200, 150), home, form),
            TrajectoryMapper.fromAction(AgentAction.TypeText("Timer 600"), form, typed),
            TrajectoryMapper.fromAction(AgentAction.Swipe(500, 760, 500, 260, 220), typed, swiped),
            TrajectoryMapper.fromAction(AgentAction.Wait(300), swiped, waited),
            TrajectoryMapper.fromAction(
                AgentAction.AppFunction("com.spotify.music", "start_playback", mapOf("query" to "jazz")),
                waited, done,
            ),
        )
        val skill = SkillDistiller(embedder, { "sk-e2e" }, { 1L }).distill(
            VerifiedTrajectory(
                goal = "set a timer for 10 minutes",
                targetPackage = pkg,
                versionCode = 100,
                steps = steps,
                finalStateVerified = true,
                paramSchema = emptyList(),
            ),
        )!!

        // JSON persistence keeps swipe/wait durations and the intent anchor payload.
        val encoded = com.pixeldrive.agent.agent.skill.SkillCodec.fromJson(
            com.pixeldrive.agent.agent.skill.SkillCodec.toJson(skill),
        )
        assertEquals(220L, encoded.steps[2].durationMs)
        assertEquals(300L, encoded.steps[3].durationMs)
        assertEquals("start_playback", encoded.steps[4].intentAction)
        val encodedIntent = encoded.steps[4].anchors.filterIsInstance<StepAnchor.IntentAction>().single()
        assertEquals("com.spotify.music", JSONObject(encodedIntent.dataUri!!).optString("package"))

        val repo = InMemorySkillRepository { 10L }
        repo.save(skill)
        val states = listOf(home, form, typed, swiped, waited, done)
        var index = 0
        val executed = mutableListOf<SkillStep>()
        val seenParams = mutableListOf<Map<String, String>>()
        val driver = object : SkillUiDriver {
            override fun snapshot() = states[index]
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean {
                executed += step
                seenParams += params
                index++
                return true
            }
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = predicate(states[index])
        }
        val failingHealer = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String) = HealResult.Failed
        }
        val result = SelfHealingExecutor(repo, driver, failingHealer, { 10L })
            .replay(skill, mapOf("duration_seconds" to "600"), "set a timer for 10 minutes")
        assertTrue(result.success)
        assertEquals(5, result.stepsExecuted)
        assertEquals(0, result.vlmCalls)
        assertEquals(listOf("TAP", "TYPE", "SWIPE", "WAIT", "APP_FUNCTION"), executed.map { it.action })
        assertEquals("Timer {duration_seconds}", executed[1].textTemplate)
        assertEquals("600", seenParams[1]["duration_seconds"])
        assertEquals(220L, executed[2].durationMs)
        assertEquals(500, executed[2].anchors.filterIsInstance<StepAnchor.NormalizedCoord>()[0].x)
        assertEquals(260, executed[2].anchors.filterIsInstance<StepAnchor.NormalizedCoord>()[1].y)
        assertEquals(300L, executed[3].durationMs)
        val intent = executed[4].anchors.filterIsInstance<StepAnchor.IntentAction>().single()
        assertEquals("start_playback", intent.action)
        val intentData = JSONObject(intent.dataUri!!)
        assertEquals("com.spotify.music", intentData.optString("package"))
        assertEquals("jazz", intentData.getJSONObject("args").optString("query"))
    }

    @Test fun executorCancelsWithoutPatchWhenTakeoverEndsDuringHeal() {
        val repo = InMemorySkillRepository { 10L }
        val skill = SkillDistiller(embedder, { "sk-heal-cancel" }, { 10L }).distill(
            VerifiedTrajectory(
                goal = "run timer",
                targetPackage = pkg,
                versionCode = 100,
                steps = listOf(
                    TrajectoryStep(action = "TAP", anchorText = "Timer", viewId = "$pkg:id/timer", x = 200, y = 150, prePackage = pkg, preWindowHash = "w"),
                ),
                finalStateVerified = true,
            ),
        )!!
        repo.save(skill)
        var active = true
        var healerCalls = 0
        val driver = object : SkillUiDriver {
            override fun snapshot() = snap(
                "w",
                listOf(UiNode(viewId = "$pkg:id/timer", text = "Timer", bounds = NormalizedRect(100, 100, 300, 200), clickable = true)),
            )
            override fun isActive() = active
            override fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean = false
            override fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long) = false
        }
        val healer = object : Tier2Healer {
            override fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult {
                healerCalls++
                active = false // human takeover while Tier 2 heal is running
                return HealResult.Healed(
                    listOf(SkillStep(id = "healed_1", action = "TAP", anchors = listOf(StepAnchor.NodeAnchor(text = "Set"))))
                )
            }
        }
        val result = SelfHealingExecutor(repo, driver, healer, { 10L }).replay(skill, emptyMap(), "run timer")
        assertFalse(result.success)
        assertEquals(com.pixeldrive.agent.agent.skill.FailureReason.CANCELLED, result.failureReason)
        assertEquals(1, healerCalls)
        assertEquals(skill.steps, repo.all().single().steps)
    }

    @Test fun postConditionUsesStepPostPackageAcrossApps() {
        val launcher = UiSnapshot(
            "com.google.android.apps.nexuslauncher", 1, "w_launcher",
            listOf(
                UiNode(
                    viewId = "com.google.android.apps.nexuslauncher:id/spotify", text = "Spotify",
                    bounds = NormalizedRect(100, 100, 300, 200), clickable = true,
                ),
            ),
        )
        val spotify = UiSnapshot("com.spotify.music", 1, "w_spotify", emptyList())
        val steps = listOf(
            TrajectoryMapper.fromAction(AgentAction.Tap(200, 150), launcher, spotify),
            TrajectoryMapper.fromAction(AgentAction.Wait(120), spotify, spotify),
        )
        val skill = SkillDistiller(embedder, { "sk-cross-app" }, { 1L }).distill(
            VerifiedTrajectory(
                goal = "open spotify",
                targetPackage = "com.spotify.music",
                versionCode = 1,
                steps = steps,
                finalStateVerified = true,
            ),
        )!!
        assertEquals("com.google.android.apps.nexuslauncher", skill.steps[0].pre.expectedPackage)
        assertEquals("com.spotify.music", skill.steps[0].post.expectedPackage)
        assertEquals("com.spotify.music", skill.steps[1].pre.expectedPackage)
        assertEquals("com.spotify.music", skill.steps[1].post.expectedPackage)
    }

    @Test fun visualTrajectoryRecordsOneEntryPerExecutedAction() {
        val pre = snap("w_before")
        val mid = snap("w_mid")
        val post = snap("w_after")
        val single = VisualTrajectoryRecorder()
        single.recordSingleStep(AgentAction.Tap(500, 500), pre)
        assertEquals(1, single.size)
        assertEquals(1, single.steps.size)
        val singleStep = single.steps.single()
        assertEquals("TAP", singleStep.action)
        assertEquals("w_before", singleStep.preWindowHash)
        assertNull(singleStep.postWindowHash)

        val multi = VisualTrajectoryRecorder()
        multi.recordStep(AgentAction.Tap(500, 500), pre, mid)
        multi.recordStep(AgentAction.TypeText("hello"), mid, post)
        assertEquals(2, multi.size)
        assertEquals(2, multi.steps.size)
        assertEquals(listOf("TAP", "TYPE"), multi.steps.map { it.action })
        assertEquals("w_before", multi.steps[0].preWindowHash)
        assertEquals("w_mid", multi.steps[0].postWindowHash)
        assertEquals("w_mid", multi.steps[1].preWindowHash)
        assertEquals("w_after", multi.steps[1].postWindowHash)
    }

    @Test fun npuAgentAndVisionResponseFormatsExist() {
        val format = NpuAgentPrompt.responseFormat()
        assertNotNull(format)
        assertNotNull(LiteRtVisionEngine.responseFormat())
        assertNotNull(TpuRouter.distillResponseFormat())
        val schema = JSONObject(format.schemaOrPattern)
        val required = schema.getJSONArray("required")
        assertEquals(1, required.length())
        assertEquals("action", required.getString(0))
        assertFalse(schema.getBoolean("additionalProperties"))
        val actionSchema = format.schemaOrPattern
        for (action in listOf("tap", "type", "scroll", "open_app", "back", "home", "look", "done", "ask", "answer")) {
            assertTrue("unified schema must include $action", actionSchema.contains("\"$action\""))
        }
        assertFalse("escalate_vision is only a parse alias, not the prompt enum", actionSchema.contains("escalate_vision"))
        val settingsNodes = listOf(PickNode(1, "Search Settings", "tap"), PickNode(9, "Modes", "tap"))
        val prompt = NpuAgentPrompt.prompt("open Modes", "com.android.settings", settingsNodes, emptyList())
        assertTrue(prompt.contains("Goal: open Modes"))
        assertTrue(prompt.contains("App: com.android.settings"))
        assertTrue(prompt.contains("Elements:"))
        assertTrue(prompt.contains("History:"))
        assertFalse(prompt.contains("App playbook:"))
        val system = NpuAgentPrompt.systemPrompt()
        assertTrue(system.contains("look"))
        assertTrue(system.contains("screenshot"))
        assertTrue(system.contains("ask"))
        assertTrue(system.contains("answer"))
        val nextNodes = listOf(PickNode(3, "Search", "tap"), PickNode(4, "Chats", "tap"))
        val nextPrompt = NpuAgentPrompt.prompt(
            "open WhatsApp and tap the search bar", "com.whatsapp", nextNodes,
            listOf("1. open_app WhatsApp -> ok (screen changed)"),
        )
        assertTrue(nextPrompt.contains("Goal: open WhatsApp and tap the search bar"))
        assertTrue(nextPrompt.contains("3: Search [tap, mid]"))
    }

    @Test fun shouldCompileNpuSkillRejectsUnsafeIncompleteOrOpenAppOnlyTrajectories() {
        val openSettings = TrajectoryStep(action = "OPEN_APP", textTemplate = "Settings", prePackage = "com.launcher", postPackage = "com.android.settings")
        val tapDisplay = TrajectoryStep(action = "TAP", anchorText = "Display & touch", x = 500, y = 400, prePackage = "com.android.settings", postPackage = "com.android.settings")
        val tapDark = TrajectoryStep(action = "TAP", anchorText = "Use dark theme", x = 500, y = 300, prePackage = "com.android.settings", postPackage = "com.android.settings")

        assertTrue(
            "valid multi-step trajectory compiles",
            AgentRuntime.shouldCompileNpuSkill("open Settings and turn on dark mode", "com.android.settings", listOf(openSettings, tapDisplay, tapDark)),
        )
        assertFalse(
            "empty trajectory rejected",
            AgentRuntime.shouldCompileNpuSkill("toggle dark mode", "com.android.settings", emptyList()),
        )
        assertFalse(
            "denied target package rejected",
            AgentRuntime.shouldCompileNpuSkill("open Settings", "com.chase.sig.android", listOf(tapDisplay)),
        )
        assertFalse(
            "denied step prePackage rejected",
            AgentRuntime.shouldCompileNpuSkill(
                "tap Display", "com.android.settings",
                listOf(tapDisplay.copy(prePackage = "com.bitwarden.mobile")),
            ),
        )
        assertFalse(
            "denied step postPackage rejected",
            AgentRuntime.shouldCompileNpuSkill(
                "tap Display", "com.android.settings",
                listOf(tapDisplay.copy(postPackage = "com.google.android.apps.authenticator2")),
            ),
        )
        assertFalse(
            "OPEN_APP-only trajectory rejected so pre-opened compound goals do not compile hollow skills",
            AgentRuntime.shouldCompileNpuSkill("open Settings and turn on dark mode", "com.android.settings", listOf(openSettings)),
        )
        assertFalse(
            "informational question rejected",
            AgentRuntime.shouldCompileNpuSkill("what is the capital of France?", "com.android.settings", listOf(tapDisplay)),
        )
        assertFalse(
            "non-executable ASK/ANSWER/LOOK/INVALID steps rejected",
            AgentRuntime.shouldCompileNpuSkill("find photo", "com.example.app", listOf(tapDisplay, TrajectoryStep(action = "ASK", textTemplate = "Which one?"))),
        )
        assertFalse(
            "anchorless and coordless TAP rejected",
            AgentRuntime.shouldCompileNpuSkill("tap something", "com.android.settings", listOf(TrajectoryStep(action = "TAP", prePackage = "com.android.settings"))),
        )
        assertFalse(
            "empty TYPE step rejected",
            AgentRuntime.shouldCompileNpuSkill("type hello", "com.example.app", listOf(TrajectoryStep(action = "TYPE", textTemplate = "", prePackage = "com.example.app"))),
        )
        assertFalse(
            "unverified toggle goal with no flipped switch rejected",
            AgentRuntime.shouldCompileNpuSkill("toggle dark mode", "com.android.settings", listOf(tapDisplay, tapDark), switchFlipped = false),
        )
        assertFalse(
            "trajectory with a rejected unrelated switch tap rejected",
            AgentRuntime.shouldCompileNpuSkill("toggle dark mode", "com.android.settings", listOf(tapDisplay, tapDark), switchFlipped = true, hadRejectedSwitch = true),
        )
        val stuckTap = TrajectoryStep(action = "TAP", anchorText = "Use wireless debugging", x = 848, y = 188, prePackage = "com.android.settings")
        assertFalse(
            "stuck loop repeating the same tap 3+ times rejected",
            AgentRuntime.shouldCompileNpuSkill("toggle dark mode", "com.android.settings", listOf(stuckTap, stuckTap, stuckTap), switchFlipped = true),
        )
    }
}
