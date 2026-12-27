package com.pixeldrive.agent.agent.skill

import com.pixeldrive.agent.agent.CoordinateMapper
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.sqrt

enum class ParamType { STRING, INT, DURATION_SECONDS, CONTACT, QUERY }

data class ParamSlot(
    val name: String,
    val type: ParamType,
    val required: Boolean = true,
    val defaultValue: String? = null,
    val description: String = "",
)

/** FP16 embedding stored as a compact BLOB. Nothing else is needed for matching. */
object EmbeddingCodec {
    fun encodeFp16(values: FloatArray): ByteArray {
        val out = ByteArray(values.size * 2)
        for (i in values.indices) {
            val bits = floatToHalf(values[i]) and 0xffff
            out[i * 2] = (bits and 0xff).toByte()
            out[i * 2 + 1] = ((bits shr 8) and 0xff).toByte()
        }
        return out
    }

    fun decodeFp16(bytes: ByteArray): FloatArray {
        require(bytes.size % 2 == 0)
        val out = FloatArray(bytes.size / 2)
        for (i in out.indices) {
            val bits = (bytes[i * 2].toInt() and 0xff) or ((bytes[i * 2 + 1].toInt() and 0xff) shl 8)
            out[i] = halfToFloat(bits)
        }
        return out
    }

    private fun floatToHalf(value: Float): Int {
        val bits = java.lang.Float.floatToIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        var exponent = ((bits ushr 23) and 0xff) - 127 + 15
        var mantissa = bits and 0x7fffff
        if (exponent <= 0) {
            if (exponent < -10) return sign
            mantissa = (mantissa or 0x800000) ushr (1 - exponent)
            return sign or ((mantissa + 0x1000) ushr 13)
        }
        if (exponent >= 31) return sign or 0x7c00
        val half = sign or (exponent shl 10) or ((mantissa + 0x1000) ushr 13)
        return if (half and 0x7c00 == 0x7c00) sign or 0x7c00 else half
    }

    private fun halfToFloat(half: Int): Float {
        val sign = (half and 0x8000) shl 16
        val exponent = (half ushr 10) and 0x1f
        val mantissa = half and 0x03ff
        val bits = when (exponent) {
            0 -> if (mantissa == 0) sign else {
                var m = mantissa
                var e = -14
                while ((m and 0x400) == 0) { m = m shl 1; e-- }
                sign or ((e + 127) shl 23) or ((m and 0x3ff) shl 13)
            }
            31 -> sign or 0x7f800000 or (mantissa shl 13)
            else -> sign or ((exponent - 15 + 127) shl 23) or (mantissa shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }

    fun cosine(a: FloatArray, b: FloatArray): Double {
        if (a.isEmpty() || b.isEmpty() || a.size != b.size) return 0.0
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (i in a.indices) {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        if (na == 0.0 || nb == 0.0) return 0.0
        return dot / (sqrt(na) * sqrt(nb))
    }
}

fun interface TextEmbedder {
    fun embed(text: String): FloatArray
}

/** Deterministic on-device fallback when EmbeddingGemma-300m is not installed. */
class HashedNgramEmbedder(private val dimension: Int = 256) : TextEmbedder {
    override fun embed(text: String): FloatArray {
        val vec = FloatArray(dimension)
        val normalized = text.lowercase().trim().replace(Regex("""\s+"""), " ")
        if (normalized.isEmpty()) return vec
        val words = normalized.split(' ')
        val features = mutableListOf<String>()
        features += words
        for (i in 0 until words.size - 1) features += words[i] + "_" + words[i + 1]
        for (w in words) {
            if (w.length >= 3) {
                for (i in 0..w.length - 3) features += w.substring(i, i + 3)
            }
        }
        for (f in features) {
            var h = 1125899906842597L
            for (c in f) h = 31 * h + c.code
            val idx = ((h ushr 1) % dimension).toInt()
            val sign = if (h < 0) -1f else 1f
            vec[idx] += sign
        }
        var norm = 0.0
        for (v in vec) norm += v * v
        norm = sqrt(norm)
        if (norm > 0.0) for (i in vec.indices) vec[i] = (vec[i] / norm).toFloat()
        return vec
    }
}

data class NormalizedRect(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val centerX: Int get() = (left + right) / 2
    val centerY: Int get() = (top + bottom) / 2
    fun contains(x: Int, y: Int): Boolean = x in left..right && y in top..bottom
    fun normalizedCoordinates(): Pair<Int, Int> {
        val cx = ((centerX.toDouble() / CoordinateMapper.SCALE)).toInt().coerceIn(0, CoordinateMapper.SCALE)
        val cy = ((centerY.toDouble() / CoordinateMapper.SCALE)).toInt().coerceIn(0, CoordinateMapper.SCALE)
        return cx to cy
    }
}

/** ANCHOR 1: direct Android Intent / AppFunction (UI-update immune). */
/** ANCHOR 2: semantic AccessibilityNodeInfo fields. */
/** ANCHOR 3: relative text match. */
/** ANCHOR 4: normalized 0..1000 coordinates. */
sealed interface StepAnchor {
    data class IntentAction(val action: String, val dataUri: String? = null) : StepAnchor
    data class NodeAnchor(
        val viewId: String? = null,
        val contentDescription: String? = null,
        val className: String? = null,
        val text: String? = null,
    ) : StepAnchor
    data class RelativeText(val text: String) : StepAnchor
    data class NormalizedCoord(val x: Int, val y: Int) : StepAnchor
}

data class UiNode(
    val viewId: String? = null,
    val contentDescription: String? = null,
    val className: String? = null,
    val text: String? = null,
    val bounds: NormalizedRect = NormalizedRect(0, 0, 0, 0),
    val clickable: Boolean = false,
    val editable: Boolean = false,
    val isPassword: Boolean = false,
    val inputType: Int = 0,
    val selected: Boolean? = null,
    val checked: Boolean? = null,
    val context: String? = null,
)

data class UiSnapshot(
    val packageName: String,
    val versionCode: Long,
    val windowHash: String,
    val nodes: List<UiNode>,
    val focusedEditableText: String? = null,
)

data class StepPreCondition(
    val expectedPackage: String? = null,
    val expectedVersionCode: Long? = null,
    val requiredAnchor: StepAnchor? = null,
    val expectedWindowHash: String? = null,
)

data class StepPostCondition(
    val expectedPackage: String? = null,
    val expectedWindowHash: String? = null,
    val expectedNode: StepAnchor? = null,
)

data class SkillStep(
    val id: String,
    val action: String,
    val anchors: List<StepAnchor>,
    val params: List<String> = emptyList(),
    val textTemplate: String? = null,
    val intentAction: String? = null,
    val intentData: String? = null,
    val durationMs: Long? = null,
    val pre: StepPreCondition = StepPreCondition(),
    val post: StepPostCondition = StepPostCondition(),
)

data class Skill(
    val skillId: String,
    val canonicalIntent: String,
    val targetPackage: String,
    val compiledVersionCode: Long,
    val paramSchema: List<ParamSlot>,
    val embeddingFp16: ByteArray,
    val steps: List<SkillStep>,
    val intentTemplates: List<String> = emptyList(),
    val verified: Boolean = true,
    val useCount: Int = 0,
    val successCount: Int = 0,
    val healCount: Int = 0,
    val lastUsedAt: Long = 0L,
    val createdAt: Long = 0L,
    val taintedByRecovery: Boolean = false,
) {
    val successRate: Double get() = if (useCount == 0) 1.0 else successCount.toDouble() / useCount
    fun embedding(): FloatArray = EmbeddingCodec.decodeFp16(embeddingFp16)
}

data class TrajectoryStep(
    val action: String,
    val anchorText: String? = null,
    val viewId: String? = null,
    val contentDescription: String? = null,
    val className: String? = null,
    val x: Int? = null,
    val y: Int? = null,
    val toX: Int? = null,
    val toY: Int? = null,
    val durationMs: Long? = null,
    val preWindowHash: String? = null,
    val postWindowHash: String? = null,
    val textTemplate: String? = null,
    val intentAction: String? = null,
    val intentData: String? = null,
    val prePackage: String? = null,
    val postPackage: String? = null,
    val postNodeText: String? = null,
)

data class VerifiedTrajectory(
    val goal: String,
    val targetPackage: String,
    val versionCode: Long,
    val steps: List<TrajectoryStep>,
    val finalStateVerified: Boolean,
    val paramSchema: List<ParamSlot> = emptyList(),
    val canonicalIntent: String? = null,
    val intentTemplates: List<String> = emptyList(),
    val taintedByRecovery: Boolean = false,
)

/** JSON codec used by SQLite (no screenshots, no audio, bounded strings only). */
object SkillCodec {
    fun toJson(skill: Skill): JSONObject {
        val root = JSONObject()
        root.put("skill_id", skill.skillId)
        root.put("canonical_intent", skill.canonicalIntent)
        root.put("target_package", skill.targetPackage)
        root.put("compiled_version_code", skill.compiledVersionCode)
        root.put("verified", skill.verified)
        root.put("use_count", skill.useCount)
        root.put("success_count", skill.successCount)
        root.put("heal_count", skill.healCount)
        root.put("last_used_at", skill.lastUsedAt)
        root.put("created_at", skill.createdAt)
        root.put("tainted_by_recovery", skill.taintedByRecovery)
        root.put("embedding_fp16", java.util.Base64.getEncoder().encodeToString(skill.embeddingFp16))
        root.put("param_schema", JSONArray().apply {
            for (p in skill.paramSchema) put(JSONObject().put("name", p.name).put("type", p.type.name)
                .put("required", p.required).put("default", p.defaultValue).put("description", p.description))
        })
        root.put("intent_templates", JSONArray(skill.intentTemplates))
        root.put("steps", JSONArray().apply {
            for (s in skill.steps) put(stepToJson(s))
        })
        return root
    }

    fun fromJson(root: JSONObject): Skill {
        val schema = root.optJSONArray("param_schema") ?: JSONArray()
        val params = (0 until schema.length()).map { i ->
            val p = schema.getJSONObject(i)
            ParamSlot(
                p.getString("name"),
                ParamType.valueOf(p.getString("type")),
                p.optBoolean("required", true),
                if (p.isNull("default")) null else p.optString("default"),
                p.optString("description"),
            )
        }
        val templates = root.optJSONArray("intent_templates") ?: JSONArray()
        val stepsJson = root.optJSONArray("steps") ?: JSONArray()
        return Skill(
            skillId = root.getString("skill_id"),
            canonicalIntent = root.getString("canonical_intent"),
            targetPackage = root.getString("target_package"),
            compiledVersionCode = root.getLong("compiled_version_code"),
            paramSchema = params,
            embeddingFp16 = runCatching { java.util.Base64.getDecoder().decode(root.optString("embedding_fp16", "")) }.getOrDefault(ByteArray(0)),
            steps = (0 until stepsJson.length()).map { stepFromJson(stepsJson.getJSONObject(it)) },
            intentTemplates = (0 until templates.length()).map { templates.getString(it) },
            verified = root.optBoolean("verified", true),
            useCount = root.optInt("use_count", 0),
            successCount = root.optInt("success_count", 0),
            healCount = root.optInt("heal_count", 0),
            lastUsedAt = root.optLong("last_used_at", 0),
            createdAt = root.optLong("created_at", 0),
            taintedByRecovery = root.optBoolean("tainted_by_recovery", false),
        )
    }

    private fun stepToJson(s: SkillStep): JSONObject = JSONObject().apply {
        put("id", s.id)
        put("action", s.action)
        put("params", JSONArray(s.params))
        put("text_template", s.textTemplate ?: JSONObject.NULL)
        put("intent_action", s.intentAction ?: JSONObject.NULL)
        put("intent_data", s.intentData ?: JSONObject.NULL)
        put("duration_ms", s.durationMs ?: JSONObject.NULL)
        put("anchors", JSONArray().apply { for (a in s.anchors) put(anchorToJson(a)) })
        put("pre", JSONObject().apply {
            put("package", s.pre.expectedPackage ?: JSONObject.NULL)
            put("version_code", s.pre.expectedVersionCode ?: JSONObject.NULL)
            put("window_hash", s.pre.expectedWindowHash ?: JSONObject.NULL)
            put("required_anchor", s.pre.requiredAnchor?.let(::anchorToJson) ?: JSONObject.NULL)
        })
        put("post", JSONObject().apply {
            put("package", s.post.expectedPackage ?: JSONObject.NULL)
            put("window_hash", s.post.expectedWindowHash ?: JSONObject.NULL)
            put("expected_node", s.post.expectedNode?.let(::anchorToJson) ?: JSONObject.NULL)
        })
    }

    private fun stepFromJson(o: JSONObject): SkillStep {
        val arr = o.optJSONArray("anchors") ?: JSONArray()
        val pre = o.optJSONObject("pre") ?: JSONObject()
        val post = o.optJSONObject("post") ?: JSONObject()
        return SkillStep(
            id = o.getString("id"),
            action = o.getString("action"),
            anchors = (0 until arr.length()).mapNotNull { anchorFromJson(arr.optJSONObject(it)) },
            params = o.optJSONArray("params")?.let { a -> (0 until a.length()).map { a.getString(it) } } ?: emptyList(),
            textTemplate = o.optString("text_template").takeIf { !o.isNull("text_template") },
            intentAction = o.optString("intent_action").takeIf { !o.isNull("intent_action") },
            intentData = o.optString("intent_data").takeIf { !o.isNull("intent_data") },
            durationMs = if (o.isNull("duration_ms")) null else o.optLong("duration_ms"),
            pre = StepPreCondition(
                expectedPackage = pre.optString("package").takeIf { !pre.isNull("package") },
                expectedVersionCode = if (pre.isNull("version_code")) null else pre.optLong("version_code"),
                requiredAnchor = pre.optJSONObject("required_anchor")?.let(::anchorFromJson),
                expectedWindowHash = pre.optString("window_hash").takeIf { !pre.isNull("window_hash") },
            ),
            post = StepPostCondition(
                expectedPackage = post.optString("package").takeIf { !post.isNull("package") },
                expectedWindowHash = post.optString("window_hash").takeIf { !post.isNull("window_hash") },
                expectedNode = post.optJSONObject("expected_node")?.let(::anchorFromJson),
            ),
        )
    }

    private fun anchorToJson(a: StepAnchor): JSONObject = when (a) {
        is StepAnchor.IntentAction -> JSONObject().put("type", "intent").put("action", a.action).put("data", a.dataUri ?: JSONObject.NULL)
        is StepAnchor.NodeAnchor -> JSONObject().put("type", "node").put("view_id", a.viewId ?: JSONObject.NULL)
            .put("content_description", a.contentDescription ?: JSONObject.NULL)
            .put("class_name", a.className ?: JSONObject.NULL).put("text", a.text ?: JSONObject.NULL)
        is StepAnchor.RelativeText -> JSONObject().put("type", "text").put("text", a.text)
        is StepAnchor.NormalizedCoord -> JSONObject().put("type", "coord").put("x", a.x).put("y", a.y)
    }

    private fun anchorFromJson(o: JSONObject?): StepAnchor? {
        if (o == null) return null
        fun opt(key: String): String? = if (o.isNull(key)) null else o.optString(key).takeIf { it.isNotEmpty() }
        return when (o.optString("type")) {
            "intent" -> StepAnchor.IntentAction(o.getString("action"), opt("data"))
            "node" -> StepAnchor.NodeAnchor(opt("view_id"), opt("content_description"), opt("class_name"), opt("text"))
            "text" -> opt("text")?.let { StepAnchor.RelativeText(it) }
            "coord" -> StepAnchor.NormalizedCoord(o.optInt("x"), o.optInt("y"))
            else -> null
        }
    }
}
