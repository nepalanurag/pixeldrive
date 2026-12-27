package com.pixeldrive.agent.agent.skill

import kotlin.math.max

/** Resolves ranked multi-anchor selectors against an Accessibility node snapshot. */
object AnchorResolver {
    fun resolve(anchor: StepAnchor, snapshot: UiSnapshot): UiNode? = when (anchor) {
        is StepAnchor.IntentAction -> null // handled directly by the driver
        is StepAnchor.NodeAnchor -> bestNode(anchor, snapshot.nodes)
        is StepAnchor.RelativeText -> snapshot.nodes.firstOrNull { node ->
            node.text?.let { normalize(it) == normalize(anchor.text) } == true
        } ?: snapshot.nodes.firstOrNull { node ->
            node.text?.contains(anchor.text, ignoreCase = true) == true ||
                node.contentDescription?.contains(anchor.text, ignoreCase = true) == true
        }
        is StepAnchor.NormalizedCoord -> snapshot.nodes
            .filter { it.clickable && it.bounds.contains(anchor.x, anchor.y) }
            .minByOrNull { distanceToCenter(it, anchor.x, anchor.y) }
    }

    fun resolveAny(anchors: List<StepAnchor>, snapshot: UiSnapshot): ResolvedAnchor? {
        for (anchor in anchors) {
            if (anchor is StepAnchor.IntentAction) return ResolvedAnchor(anchor, null)
            val node = resolve(anchor, snapshot)
            if (node != null) return ResolvedAnchor(anchor, node)
            // Normalized coordinates are the final ranked fallback; they stay executable even
            // when the app update removed the semantic node.
            if (anchor is StepAnchor.NormalizedCoord) return ResolvedAnchor(anchor, null)
        }
        return null
    }

    fun matchesNode(anchor: StepAnchor, snapshot: UiSnapshot): Boolean =
        anchor is StepAnchor.IntentAction || resolve(anchor, snapshot) != null

    private fun bestNode(anchor: StepAnchor.NodeAnchor, nodes: List<UiNode>): UiNode? {
        var best: UiNode? = null
        var bestScore = 0
        for (node in nodes) {
            var score = 0
            if (anchor.viewId != null && node.viewId == anchor.viewId) score += 4
            if (anchor.contentDescription != null && node.contentDescription == anchor.contentDescription) score += 3
            if (anchor.className != null && node.className == anchor.className) score += 1
            if (anchor.text != null && node.text == anchor.text) score += 3
            // At least one strong semantic field (id, description or text) must match.
            if (score > bestScore && score >= 3) {
                bestScore = score
                best = node
            }
        }
        return best
    }

    private fun distanceToCenter(node: UiNode, x: Int, y: Int): Int =
        kotlin.math.abs(node.bounds.centerX - x) + kotlin.math.abs(node.bounds.centerY - y)

    private fun normalize(s: String) = s.trim().lowercase().replace(Regex("""\s+"""), " ")
}

data class ResolvedAnchor(val anchor: StepAnchor, val node: UiNode?)

data class SkillMatch(val skill: Skill, val score: Double, val params: Map<String, String>)

/** Finds the best compiled skill for an utterance using the fp16 embedding index. */
class SkillMatcher(
    private val embedder: TextEmbedder,
    private val distiller: SkillDistiller = SkillDistiller(embedder),
    private val threshold: Double = 0.55,
) {
    fun findBest(utterance: String, foregroundPackage: String?, versionCode: Long, skills: List<Skill>): SkillMatch? {
        if (utterance.isBlank()) return null
        val queryVec = embedder.embed(utterance)
        if (queryVec.isEmpty()) return null
        var best: SkillMatch? = null
        for (skill in skills) {
            if (!skill.verified || skill.steps.isEmpty()) continue
            if (skill.embeddingFp16.isEmpty() || skill.embeddingFp16.size % 2 != 0) continue
            if (foregroundPackage != null && skill.targetPackage != foregroundPackage) continue
            val score = EmbeddingCodec.cosine(queryVec, skill.embedding())
            if (score < threshold) continue
            val params = distiller.extractParams(skill, utterance) ?: continue
            val versionMatches = versionCode > 0 && skill.compiledVersionCode == versionCode
            val bestVersionMatches = best != null && versionCode > 0 && best.skill.compiledVersionCode == versionCode
            val better = best == null ||
                score > best.score + 1e-6 ||
                (kotlin.math.abs(score - best.score) <= 1e-6 && versionMatches && !bestVersionMatches)
            if (better) best = SkillMatch(skill, score, params)
        }
        return best
    }
}

interface SkillUiDriver {
    /** Accessibility-only snapshot. No screenshot is taken during compiled replay. */
    fun snapshot(): UiSnapshot?
    fun execute(step: SkillStep, resolved: ResolvedAnchor?, params: Map<String, String>): Boolean
    fun waitFor(predicate: (UiSnapshot) -> Boolean, timeoutMs: Long): Boolean
    /** False after human takeover, new input, or session end. */
    fun isActive(): Boolean = true
    /** True when execution was halted by SecurityGuardrails or a rejected ConfirmationGate. */
    fun isSecurityBlocked(): Boolean = false
}

sealed interface HealResult {
    data class Healed(val newSteps: List<SkillStep>) : HealResult
    data object Failed : HealResult
}

interface Tier2Healer {
    /**
     * Halt replay at step k, capture the live screen and run the NPU vision model with the
     * remaining goal. Must only return Healed after final-state verification.
     */
    fun heal(skill: Skill, failedStepIndex: Int, params: Map<String, String>, goal: String): HealResult
}

enum class FailureReason { NO_SNAPSHOT, PRE_CONDITION_MISMATCH, ACTION_FAILED, POST_CONDITION_TIMEOUT, HEAL_FAILED, CANCELLED, SECURITY_BLOCKED }

data class ExecutionResult(
    val success: Boolean,
    val stepsExecuted: Int,
    val healed: Boolean,
    val haltedAtStep: Int? = null,
    val usedTier2: Boolean = false,
    val screenshotsUsed: Int = 0,
    val screenshotsAtCompile: Int = 0,
    val vlmCalls: Int = 0,
    val vlmCallsAtCompile: Int = 0,
    val elapsedMs: Long = 0L,
    val failureReason: FailureReason? = null,
)

/**
 * Self-healing executor:
 *  - verify every pre_condition before the step;
 *  - verify every post_condition within 1.5 s after the step;
 *  - on mismatch halt at step k (zero blind taps);
 *  - invoke Tier 2 for the remaining goal;
 *  - on verified completion atomically patch steps k..n and compiled_version_code.
 */
class SelfHealingExecutor(
    private val repo: SkillRepository,
    private val driver: SkillUiDriver,
    private val healer: Tier2Healer,
    private val clock: () -> Long = { System.nanoTime() / 1_000_000 },
    private val postConditionTimeoutMs: Long = 1500L,
) {
    fun replay(skill: Skill, params: Map<String, String>, goal: String): ExecutionResult {
        val started = clock()
        var stepsExecuted = 0
        var healed = false
        var usedTier2 = false
        var vlmCalls = 0
        var haltedAt: Int? = null

        fun record(result: ExecutionResult): ExecutionResult {
            val current = repo.all().firstOrNull { it.skillId == skill.skillId } ?: skill
            val attempts = current.useCount + 1
            repo.update(
                current.copy(
                    useCount = attempts,
                    successCount = current.successCount + if (result.success) 1 else 0,
                    healCount = current.healCount + (if (result.usedTier2) 1 else 0),
                    lastUsedAt = clock(),
                )
            )
            return result
        }

        var stepIndex = 0
        while (stepIndex < skill.steps.size) {
            if (!driver.isActive()) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.CANCELLED))
            }
            val step = skill.steps[stepIndex]
            val snapshot = driver.snapshot()
            if (snapshot == null) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.NO_SNAPSHOT))
            }
            val pre = step.pre
            val expectedPkg = pre.expectedPackage ?: skill.targetPackage
            val launchesApp = step.action.equals("OPEN_APP", ignoreCase = true)
            // An OPEN_APP step launches its target from any foreground app.
            if (!launchesApp && snapshot.packageName != expectedPkg) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            if (!launchesApp && pre.expectedVersionCode != null && snapshot.versionCode != pre.expectedVersionCode) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            if (pre.expectedWindowHash != null && snapshot.windowHash != pre.expectedWindowHash) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            val requiredAnchor = pre.requiredAnchor
            val resolved = AnchorResolver.resolveAny(step.anchors, snapshot)
            if (requiredAnchor != null && !AnchorResolver.matchesNode(requiredAnchor, snapshot)) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            // A step with no executable selector is a pre-condition mismatch: never blind tap.
            val actionName = step.action.uppercase()
            val anchorlessAllowed = actionName in setOf("INTENT", "OPEN_APP", "KEY", "TYPE", "WAIT", "APP_FUNCTION")
            val actionAnchor = anchorlessAllowed || resolved != null
            if (!actionAnchor || (step.anchors.isNotEmpty() && resolved == null)) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            if (!driver.isActive()) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.CANCELLED))
            }

            if (driver.isSecurityBlocked()) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.SECURITY_BLOCKED))
            }
            val ok = try { driver.execute(step, resolved, params) } catch (_: Exception) { false }
            if (driver.isSecurityBlocked()) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.SECURITY_BLOCKED))
            }
            if (!driver.isActive()) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.CANCELLED))
            }
            if (!ok) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            stepsExecuted++

            // Verify post-condition within 1.5 s.
            val post = step.post
            val verified = driver.waitFor({ after ->
                val pkgOk = post.expectedPackage == null || after.packageName == post.expectedPackage
                val hashOk = post.expectedWindowHash == null || after.windowHash == post.expectedWindowHash
                val nodeOk = post.expectedNode == null || AnchorResolver.matchesNode(post.expectedNode, after)
                pkgOk && hashOk && nodeOk
            }, postConditionTimeoutMs)
            if (!driver.isActive()) {
                return record(fail(stepIndex, stepsExecuted, started, FailureReason.CANCELLED))
            }
            if (!verified) {
                haltedAt = stepIndex
                return healFrom(skill, params, goal, stepIndex, stepsExecuted, started, ::record, vlmCalls)
            }
            stepIndex++
        }
        return record(
            ExecutionResult(
                success = true,
                stepsExecuted = stepsExecuted,
                healed = false,
                usedTier2 = usedTier2,
                vlmCalls = vlmCalls,
                elapsedMs = clock() - started,
            )
        )
    }

    private fun healFrom(
        skill: Skill,
        params: Map<String, String>,
        goal: String,
        stepIndex: Int,
        stepsExecutedSoFar: Int,
        started: Long,
        record: (ExecutionResult) -> ExecutionResult,
        priorVlmCalls: Int,
    ): ExecutionResult {
        val haltedAt = stepIndex
        if (!driver.isActive()) {
            return record(fail(stepIndex, stepsExecutedSoFar, started, FailureReason.CANCELLED))
        }
        val outcome = try {
            healer.heal(skill, stepIndex, params, goal)
        } catch (_: Exception) {
            HealResult.Failed
        }
        if (!driver.isActive()) {
            return record(fail(stepIndex, stepsExecutedSoFar, started, FailureReason.CANCELLED))
        }
        val vlmCalls = priorVlmCalls + 1
        if (outcome is HealResult.Healed && outcome.newSteps.isNotEmpty()) {
            val after = driver.snapshot()
            val newVersion = after?.takeIf { it.packageName == skill.targetPackage }?.versionCode ?: skill.compiledVersionCode
            val patched = skill.copy(
                steps = skill.steps.take(stepIndex) + outcome.newSteps,
                compiledVersionCode = newVersion,
                verified = true,
                lastUsedAt = clock(),
            )
            if (!patched.taintedByRecovery) {
                repo.update(patched) // atomic SQLite transaction in the Android implementation
            }
            return record(
                ExecutionResult(
                    success = true,
                    stepsExecuted = stepsExecutedSoFar + outcome.newSteps.size,
                    healed = true,
                    haltedAtStep = haltedAt,
                    usedTier2 = true,
                    vlmCalls = vlmCalls,
                    elapsedMs = clock() - started,
                )
            )
        }
        return record(
            ExecutionResult(
                success = false,
                stepsExecuted = stepsExecutedSoFar,
                healed = false,
                haltedAtStep = haltedAt,
                usedTier2 = true,
                vlmCalls = vlmCalls,
                elapsedMs = clock() - started,
                failureReason = FailureReason.HEAL_FAILED,
            )
        )
    }

    private fun fail(step: Int, executed: Int, started: Long, reason: FailureReason) = ExecutionResult(
        success = false,
        stepsExecuted = executed,
        healed = false,
        haltedAtStep = step,
        elapsedMs = clock() - started,
        failureReason = reason,
    )
}
