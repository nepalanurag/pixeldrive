package com.pixeldrive.agent.agent.skill

interface SkillRepository {
    fun all(): List<Skill>
    fun findings(packageName: String): List<Skill>
    fun save(skill: Skill)
    fun update(skill: Skill)
    fun delete(skillId: String)
    fun totalBytes(): Long
}

data class PruneDecision(
    val deleteIds: Set<String>,
    val bytesFreed: Long,
    val reasons: Map<String, String>,
)

/** Pure storage-hygiene policy for the <= 25 MB Skill Store. */
object SkillPruner {
    const val HARD_CAP_BYTES = 25L * 1024 * 1024
    const val SOFT_LIMIT_BYTES = 20L * 1024 * 1024
    const val MIN_SUCCESS_RATE = 0.5
    const val MIN_HEALS_BEFORE_PRUNE = 2

    fun plan(
        skills: List<Skill>,
        installedPackages: Set<String>,
        sizeOf: (Skill) -> Long = { estimateBytes(it) },
        maxBytes: Long = HARD_CAP_BYTES,
        softLimitBytes: Long = SOFT_LIMIT_BYTES,
    ): PruneDecision {
        val reasons = linkedMapOf<String, String>()
        var remaining = skills.toList()

        // 1. Uninstalled packages.
        val afterDead = remaining.filter { skill ->
            if (skill.targetPackage !in installedPackages) {
                reasons[skill.skillId] = "package_uninstalled"
                false
            } else true
        }
        remaining = afterDead

        // 2. Chronically failing skills after at least two heals.
        remaining = remaining.filter { skill ->
            if (skill.healCount >= MIN_HEALS_BEFORE_PRUNE && skill.successRate < MIN_SUCCESS_RATE) {
                reasons[skill.skillId] = "low_success_after_heals"
                false
            } else true
        }

        // 3. LRU until under the 20 MB soft limit.
        fun total(list: List<Skill>) = list.sumOf(sizeOf)
        var mutable = remaining.toMutableList()
        while (total(mutable) > softLimitBytes) {
            val victim = mutable.minByOrNull { it.lastUsedAt } ?: break
            mutable.remove(victim)
            reasons[victim.skillId] = "lru_soft_limit"
        }
        // 4. Hard 25 MB ceiling.
        while (total(mutable) > maxBytes) {
            val victim = mutable.minByOrNull { it.lastUsedAt } ?: break
            mutable.remove(victim)
            reasons[victim.skillId] = "hard_cap"
        }

        val kept = mutable.map { it.skillId }.toSet()
        val deleted = skills.filter { it.skillId !in kept }
        return PruneDecision(
            deleteIds = deleted.map { it.skillId }.toSet(),
            bytesFreed = deleted.sumOf(sizeOf),
            reasons = reasons,
        )
    }

    /** ~1-3 KB per skill: JSON template + fp16 embedding. No screenshots or audio. */
    fun estimateBytes(skill: Skill): Long {
        var bytes = 512L + skill.embeddingFp16.size + skill.canonicalIntent.toByteArray().size
        bytes += skill.intentTemplates.sumOf { it.toByteArray().size + 8L }
        bytes += skill.paramSchema.sumOf { (it.name.length + it.description.length + 32).toLong() }
        for (step in skill.steps) {
            bytes += 160L + (step.textTemplate?.length ?: 0) + (step.intentAction?.length ?: 0)
            for (anchor in step.anchors) {
                bytes += when (anchor) {
                    is StepAnchor.IntentAction -> 48L + anchor.action.length + (anchor.dataUri?.length ?: 0)
                    is StepAnchor.NodeAnchor -> 64L + (anchor.viewId?.length ?: 0) + (anchor.contentDescription?.length ?: 0) +
                        (anchor.className?.length ?: 0) + (anchor.text?.length ?: 0)
                    is StepAnchor.RelativeText -> 24L + anchor.text.length
                    is StepAnchor.NormalizedCoord -> 24L
                }
            }
        }
        return bytes
    }
}

/** In-memory repository used by tests and as a cache. */
class InMemorySkillRepository(private val clock: () -> Long = { System.currentTimeMillis() }) : SkillRepository {
    private val map = linkedMapOf<String, Skill>()

    @Synchronized override fun all(): List<Skill> = map.values.toList()
    @Synchronized override fun findings(packageName: String): List<Skill> =
        map.values.filter { it.targetPackage == packageName }

    @Synchronized override fun save(skill: Skill) { map[skill.skillId] = skill.copy(lastUsedAt = maxOf(skill.lastUsedAt, 0)) }
    @Synchronized override fun update(skill: Skill) { map[skill.skillId] = skill }
    @Synchronized override fun delete(skillId: String) { map.remove(skillId) }
    @Synchronized override fun totalBytes(): Long = map.values.sumOf { SkillPruner.estimateBytes(it) }

    @Synchronized fun prune(installedPackages: Set<String>): PruneDecision {
        val decision = SkillPruner.plan(map.values.toList(), installedPackages)
        decision.deleteIds.forEach { map.remove(it) }
        return decision
    }
}
