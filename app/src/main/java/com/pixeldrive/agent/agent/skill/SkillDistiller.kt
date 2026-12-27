package com.pixeldrive.agent.agent.skill

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

data class SkillDistillSuggestion(
    val canonicalIntent: String? = null,
    val intentTemplates: List<String> = emptyList(),
    val paramSchema: List<ParamSlot> = emptyList(),
)

/**
 * Local Procedural Self-Improvement compiler. It only distills trajectories
 * whose final state was verified. Aborted and failed runs never compile.
 */
class SkillDistiller(
    private val embedder: TextEmbedder,
    private val idGenerator: () -> String = { UUID.randomUUID().toString() },
    private val clock: () -> Long = { System.currentTimeMillis() },
) {
    fun distill(trajectory: VerifiedTrajectory): Skill? {
        if (!trajectory.finalStateVerified || trajectory.taintedByRecovery) return null
        if (trajectory.steps.isEmpty() || trajectory.goal.isBlank() || trajectory.targetPackage.isBlank()) return null
        val goal = trajectory.goal.trim()
        val embedding = embedder.embed(canonicalise(goal))
        if (embedding.isEmpty()) return null
        val inferred = inferParameters(goal)
        val schema = trajectory.paramSchema.ifEmpty { inferred.map { it.slot } }
        val paramNames = schema.map { it.name }.toSet()
        val steps = trajectory.steps.mapIndexed { index, s ->
            val action = s.action.uppercase()
            val anchors = buildList {
                if (s.intentAction != null) add(StepAnchor.IntentAction(s.intentAction, s.intentData))
                if (s.viewId != null || s.contentDescription != null || s.className != null || s.anchorText != null) {
                    add(StepAnchor.NodeAnchor(s.viewId, s.contentDescription, s.className, s.anchorText))
                }
                if (s.anchorText != null && s.viewId != null) add(StepAnchor.RelativeText(s.anchorText))
                if (action == "SWIPE") {
                    if (s.x != null && s.y != null && s.x in 0..1000 && s.y in 0..1000) {
                        add(StepAnchor.NormalizedCoord(s.x, s.y))
                    }
                    if (s.toX != null && s.toY != null && s.toX in 0..1000 && s.toY in 0..1000) {
                        add(StepAnchor.NormalizedCoord(s.toX, s.toY))
                    }
                } else if (s.x != null && s.y != null && s.x in 0..1000 && s.y in 0..1000) {
                    add(StepAnchor.NormalizedCoord(s.x, s.y))
                }
            }
            val anchorlessAllowed = action in setOf("TYPE", "KEY", "OPEN_APP", "WAIT", "INTENT", "APP_FUNCTION")
            if (anchors.isEmpty() && !anchorlessAllowed) return null
            val matchingInferred = inferred.filter { it.slot.name in paramNames }
            val template = s.textTemplate?.let { rewriteTemplate(it, matchingInferred) }
            val referenced = template?.let { t -> paramNames.filter { t.contains("{$it}") } } ?: emptyList()
            val opensApp = action == "OPEN_APP"
            SkillStep(
                id = "step_${index + 1}",
                action = action,
                anchors = anchors,
                params = referenced,
                textTemplate = template,
                intentAction = s.intentAction,
                intentData = s.intentData,
                durationMs = s.durationMs,
                pre = StepPreCondition(
                    // OPEN_APP can start from any foreground app; only the result must be the target.
                    expectedPackage = if (opensApp) null else (s.prePackage ?: trajectory.targetPackage),
                    requiredAnchor = anchors.firstOrNull {
                        it is StepAnchor.NodeAnchor || it is StepAnchor.RelativeText || it is StepAnchor.IntentAction
                    },
                    expectedWindowHash = s.preWindowHash,
                ),
                post = StepPostCondition(
                    expectedPackage = if (opensApp) trajectory.targetPackage else (s.postPackage ?: trajectory.targetPackage),
                    expectedWindowHash = s.postWindowHash,
                    expectedNode = s.postNodeText?.let { StepAnchor.RelativeText(it) },
                ),
            )
        }
        val templates = trajectory.intentTemplates.ifEmpty { listOf(goal) }
        return Skill(
            skillId = idGenerator(),
            canonicalIntent = trajectory.canonicalIntent ?: canonicalise(goal),
            targetPackage = trajectory.targetPackage,
            compiledVersionCode = trajectory.versionCode,
            paramSchema = schema,
            embeddingFp16 = EmbeddingCodec.encodeFp16(embedding),
            steps = steps,
            intentTemplates = templates,
            verified = true,
            createdAt = clock(),
            lastUsedAt = clock(),
        )
    }

    /**
     * Extract typed parameters from a new utterance ("set a timer for 7 minutes").
     * Returns null when a required parameter is missing.
     */
    fun extractParams(skill: Skill, utterance: String): Map<String, String>? {
        val text = utterance.trim()
        val result = linkedMapOf<String, String>()
        for (slot in skill.paramSchema) {
            val value = when (slot.type) {
                ParamType.DURATION_SECONDS -> {
                    val m = Regex("""(?i)(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b(?:\s+(\d+)\s*(seconds?|secs?|s)\b)?""")
                        .find(text)
                    if (m != null) {
                        val n = m.groupValues[1].toDouble()
                        val unit = m.groupValues[2].lowercase()
                        val factor = if (unit.startsWith("h")) 3600 else if (unit.startsWith("m")) 60 else 1
                        val extraSeconds = if (m.groupValues[3].isNotBlank() && factor > 1) m.groupValues[3].toLong() else 0L
                        (Math.round(n * factor) + extraSeconds).coerceAtMost(Int.MAX_VALUE.toLong()).toInt().toString()
                    } else slot.defaultValue
                }
                ParamType.INT -> Regex("""-?\d+""").find(text)?.value ?: slot.defaultValue
                ParamType.CONTACT -> {
                    val m = Regex("""(?i)(?:call|message|text|chat with|send (?:a )?(?:message|text) to|to|with)\s+([\p{L}\p{N} .'-]+?)(?:\s+(?:on|via|through|about|saying)\b|$)""")
                        .find(text)
                    m?.groupValues?.get(1)?.trim()?.trimEnd('.', ',', '!', '?', ';', ':')?.takeIf { it.isNotEmpty() } ?: slot.defaultValue
                }
                ParamType.QUERY, ParamType.STRING -> extractGenericSlot(slot, text) ?: slot.defaultValue
            }
            if (value.isNullOrBlank()) {
                if (slot.required) return null
            } else result[slot.name] = value.trim()
        }
        return result
    }

    private data class InferredParam(val slot: ParamSlot, val literals: List<String>)

    /** Infers typed slots from the goal when the trajectory did not declare a schema. */
    private fun inferParameters(goal: String): List<InferredParam> {
        val out = mutableListOf<InferredParam>()
        val duration = Regex("""(?i)(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b""")
            .find(goal)
        if (duration != null) {
            val n = duration.groupValues[1].toDouble()
            val unit = duration.groupValues[2].lowercase()
            val factor = if (unit.startsWith("h")) 3600 else if (unit.startsWith("m")) 60 else 1
            val seconds = Math.round(n * factor).toInt().toString()
            val literals = buildList {
                add(seconds)
                val raw = duration.groupValues[1]
                if (raw == seconds) add(raw)
            }.distinct()
            out += InferredParam(
                ParamSlot("duration_seconds", ParamType.DURATION_SECONDS, description = "Duration in seconds"),
                literals,
            )
        }
        val contact = Regex("""(?i)(?:call|message|text|chat with|send (?:a )?(?:message|text) to)\s+([\p{L}\p{N} .'-]+?)(?:\s+(?:on|via|through|about|saying)\b|$)""")
            .find(goal)?.groupValues?.get(1)?.trim()?.trimEnd('.', ',', '!', '?', ';', ':')
        if (!contact.isNullOrBlank()) {
            out += InferredParam(
                ParamSlot("contact", ParamType.CONTACT, description = "Recipient name"),
                listOf(contact),
            )
        }
        return out
    }

    private fun rewriteTemplate(template: String, inferred: List<InferredParam>): String {
        if (inferred.isEmpty()) return template
        var out = template
        for (param in inferred) {
            for (literal in param.literals) {
                if (literal.isBlank()) continue
                val token = if (literal.all { it.isDigit() }) {
                    Regex("(?<!\\{)\\b${Regex.escape(literal)}\\b(?!\\})")
                } else {
                    Regex("(?<!\\{)\\b${Regex.escape(literal)}\\b(?!\\})", RegexOption.IGNORE_CASE)
                }
                out = out.replace(token, "{${param.slot.name}}")
            }
        }
        return out
    }

    private fun extractGenericSlot(slot: ParamSlot, text: String): String? {
        val patterns = listOf(
            Regex("""(?i)["“]([^"”]{1,80})["”]"""),
            Regex("""(?i)(?:search for|look up|find|for|to|named|called)\s+(.+?)(?:\s+(?:in|on|and|for)\b.*)?$"""),
            Regex("""(?i)^(?:open|set|start|create)\s+(.+)$"""),
        )
        for (p in patterns) {
            val v = p.find(text)?.groupValues?.get(1)?.trim()
            if (!v.isNullOrBlank()) return v
        }
        return text.takeUnless { it.isBlank() }
    }

    companion object {
        fun canonicalise(goal: String): String =
            goal.lowercase().replace(Regex("""\b\d+\b"""), "#").replace(Regex("""\s+"""), " ").trim()

        /** Parses a Gemma 4 E2B JSON distillation suggestion; invalid output returns null. */
        fun parseSuggestion(raw: String): SkillDistillSuggestion? {
            val start = raw.indexOf('{')
            val end = raw.lastIndexOf('}')
            if (start < 0 || end <= start) return null
            val json = runCatching { JSONObject(raw.substring(start, end + 1)) }.getOrNull() ?: return null
            val canonical = json.optString("canonical_intent").trim().takeIf { it.isNotBlank() && it.length <= 120 }
            val templates = mutableListOf<String>()
            val templateArray = json.optJSONArray("intent_templates")
            if (templateArray != null) {
                for (i in 0 until minOf(templateArray.length(), 6)) {
                    val value = templateArray.optString(i).trim()
                    if (value.isNotBlank() && value.length <= 120) templates += value
                }
            }
            val slots = mutableListOf<ParamSlot>()
            val schemaArray = json.optJSONArray("param_schema")
            val nameRegex = Regex("^[a-z][a-z0-9_]{0,31}$")
            if (schemaArray != null) {
                for (i in 0 until minOf(schemaArray.length(), 8)) {
                    val slot = schemaArray.optJSONObject(i) ?: continue
                    val name = slot.optString("name").trim()
                    if (!nameRegex.matches(name) || slots.any { it.name == name }) continue
                    val typeName = slot.optString("type").trim().uppercase()
                    val type = runCatching { ParamType.valueOf(typeName) }.getOrNull() ?: continue
                    val default = slot.optString("default").trim().takeIf { it.isNotBlank() && it.length <= 120 }
                    val description = slot.optString("description").trim().take(80)
                    slots += ParamSlot(name, type, slot.optBoolean("required", true), default, description)
                }
            }
            if (canonical == null && templates.isEmpty() && slots.isEmpty()) return null
            return SkillDistillSuggestion(canonical, templates, slots)
        }

        /** Applies a validated Gemma 4 E2B suggestion without discarding verified trajectory data. */
        fun applySuggestion(trajectory: VerifiedTrajectory, suggestion: SkillDistillSuggestion): VerifiedTrajectory =
            trajectory.copy(
                paramSchema = if (suggestion.paramSchema.isNotEmpty()) suggestion.paramSchema else trajectory.paramSchema,
                canonicalIntent = trajectory.canonicalIntent ?: suggestion.canonicalIntent,
                intentTemplates = if (suggestion.intentTemplates.isNotEmpty()) {
                    (trajectory.intentTemplates + suggestion.intentTemplates).distinct().take(6)
                } else trajectory.intentTemplates,
            )
    }
}
