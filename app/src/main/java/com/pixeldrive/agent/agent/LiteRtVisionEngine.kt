package com.pixeldrive.agent.agent

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.pixeldrive.agent.AgentModels
import com.pixeldrive.agent.ModelPaths
import com.pixeldrive.agent.agent.skill.UiSnapshot
import java.io.ByteArrayOutputStream
import java.io.File

/**
 * Tier 2 NPU vision fallback: Gemma 4 E2B unified multimodal Tensor G6 bundle
 * through LiteRT-LM. It shares one resident [Gemma4SharedEngine] with [TpuRouter]
 * so text and vision steps never reload weights. The text decoder stays on
 * Backend.NPU(); vision tries NPU first and falls back to GPU vision only.
 * It runs only for visual-only screens (unlabeled icons, photos, menus, visual Q&A).
 * There is no CPU fallback for the text decoder.
 */
class LiteRtVisionEngine(private val context: Context) : AutoCloseable {
    private val lock = Any()
    @Volatile private var abortRequested = false
    private val nativeLibraryDir: String = context.applicationInfo.nativeLibraryDir ?: ""

    fun modelFile(): File? = resolveModel(ModelPaths.NPU_VISION)
    fun hasModel(): Boolean = modelFile() != null

    private fun resolveModel(relativePath: String): File? {
        val candidates = listOfNotNull(
            File(context.filesDir, relativePath),
            context.getExternalFilesDir(null)?.let { File(it, relativePath) },
        )
        return candidates.firstOrNull { it.isFile && it.length() > 0 }
    }

    fun isAvailable(): Boolean = hasModel()

    fun availabilityMessage(): String =
        if (hasModel()) "Gemma 4 E2B NPU vision is ready."
        else "Gemma 4 E2B Tensor G6 multimodal bundle is not installed. Run scripts/download_models.sh and push it to the app."

    fun backendSummary(): String = Gemma4SharedEngine.summary()

    /**
     * Run one visual step on the shared Gemma 4 E2B engine. Returns null when the
     * bundle is missing or the run fails. There is no CPU fallback for the text decoder.
     */
    fun generate(
        prompt: String,
        screenshot: Bitmap?,
        maxTokens: Int = 192,
        snapshot: UiSnapshot? = null,
    ): String? {
        val file = modelFile() ?: return null
        abortRequested = false
        return synchronized(lock) {
            var acquired = false
            try {
                if (AgentModels.initialized) {
                    if (AgentModels.residency.acquire(ModelSlot.NPU_AGENT) == null) return@synchronized null
                    acquired = true
                }
                val e = Gemma4SharedEngine.ensureEngine(file, nativeLibraryDir, context.cacheDir)
                    ?: return@synchronized null
                val marks = SetOfMarks.select(snapshot)
                val annotated = if (screenshot != null && marks.isNotEmpty()) {
                    runCatching { SetOfMarks.drawBadges(screenshot, marks) }.getOrNull() ?: screenshot
                } else screenshot
                val imageBytes = annotated?.let { bitmapToJpeg(it, 640) }
                if (annotated != null && annotated !== screenshot) runCatching { annotated.recycle() }
                val started = SystemClock.elapsedRealtime()
                val conversation = e.createConversation(
                    ConversationConfig(
                        systemInstruction = Contents.of(Content.Text(prompt)),
                        enableResponseFormat = false,
                        maxOutputToken = maxTokens,
                        // Gemma 4 E2B can emit thinking blocks; disable them for screen grounding.
                        thinkingConfig = ThinkingConfig(enableThinking = false),
                        samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                    )
                )
                try {
                    val userText = userInstruction(prompt)
                    val contents = if (imageBytes != null) {
                        Contents.of(Content.ImageBytes(imageBytes), Content.Text(userText))
                    } else {
                        Contents.of(Content.Text(userText))
                    }
                    val message = conversation.sendMessage(contents)
                    val extracted = message.contents.contents
                        .filterIsInstance<Content.Text>()
                        .joinToString("") { it.text }
                        .trim()
                    val text = normalizeExtraction(extracted, prompt, marks) ?: extracted
                    Log.i(
                        "PixelDriveVlm",
                        "Gemma 4 E2B vision generate done in ${SystemClock.elapsedRealtime() - started} ms promptChars=${prompt.length} image=${imageBytes?.size ?: 0} ${Gemma4SharedEngine.summary()} extracted=${extracted.replace('\n', ' ').take(160)} reply=${text.replace('\n', ' ').take(160)}",
                    )
                    if (abortRequested) null else text.takeIf { it.isNotBlank() }
                } finally {
                    runCatching { conversation.close() }
                }
            } catch (e: Throwable) {
                Log.e(
                    "PixelDriveVlm",
                    "Gemma 4 E2B vision failed ${Gemma4SharedEngine.summary()} (text decoder has no CPU fallback): ${e.javaClass.simpleName}: ${e.message}",
                    e,
                )
                null
            } finally {
                if (acquired) AgentModels.residency.release(ModelSlot.NPU_AGENT)
            }
        }
    }

    fun resetConversation() {
        // Each generate() creates a fresh conversation, so there is no carried KV state.
    }

    fun abort() {
        abortRequested = true
        if (AgentModels.initialized) AgentModels.scheduler.abortInFlight()
    }

    override fun close() {
        // The shared Gemma 4 E2B engine is owned by Gemma4SharedEngine and the
        // residency slot; closing this view must not tear it down for the router.
        abortRequested = true
    }

    private fun bitmapToJpeg(bitmap: Bitmap, maxEdge: Int): ByteArray {
        val longEdge = maxOf(bitmap.width, bitmap.height)
        val scaled = if (longEdge > maxEdge) {
            val s = maxEdge.toFloat() / longEdge
            Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * s).toInt().coerceAtLeast(1),
                (bitmap.height * s).toInt().coerceAtLeast(1),
                true,
            )
        } else bitmap
        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 86, out)
        if (scaled !== bitmap) scaled.recycle()
        return out.toByteArray()
    }

    companion object {
        fun responseFormat(): ResponseFormat = ResponseFormat.json(
            """{"type":"object","properties":{"index":{"type":"integer"},"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"x":{"type":"integer"},"y":{"type":"integer"},"target":{"type":"string"},"text":{"type":"string"},"answer":{"type":"string"},"done":{"type":"boolean"},"action":{"type":"string"}}}"""
        )

        /**
         * Concise Gemma 4 multimodal JSON prompt. Numbered Set-of-Marks elements
         * are the primary grounding path; native Gemma 4 box_2d uses y-first
         * [y1, x1, y2, x2] coordinates normalized to 0..1000, with x/y only as
         * a final fallback when no index or box matches.
         */
        fun buildPrompt(
            goal: String,
            summary: String,
            snapshot: UiSnapshot?,
            guide: Boolean,
            marks: List<UiNode> = SetOfMarks.select(snapshot),
        ): String = buildString {
            val g = goal.trim().replaceFirstChar { it.uppercase() }
            val isQuestion = !guide && (g.endsWith("?") || Regex("(?i)^(?:what|which|where|who|how|why|when|is|are|can|does|do)\\b").containsMatchIn(g))
            val isType = Regex("(?i)\\b(?:type|enter|write|input)\\b").containsMatchIn(g)
            val taskType = when {
                guide -> "guide"
                isQuestion -> "question"
                isType -> "type"
                else -> "tap"
            }
            append("You are a visual grounding assistant for an Android screen. Return only one JSON object.\n")
            append("Task type: ").append(taskType).append('\n')
            if (isQuestion) {
                append("For a question, put a short answer about the screen in answer.\n")
            } else {
                append("Fields: index: element number from Elements when a marked element matches (primary); ")
                append("box_2d: [y1, x1, y2, x2] in 0..1000 around the target when index is 0 or absent (y comes first); ")
                append("x and y: 0..1000 center point fallback; target: short label for the target; ")
                if (isType) append("text: words to type; ")
                append("answer: short answer for questions or clarifying questions (leave empty for normal action tasks); done: true only when the task is already complete.\n")
                append("STOP RULE (highest priority): If the Task refers to an unnamed visual item (for example \"that video\", \"this photo\", \"that one\") or no marked element clearly matches the Task, do NOT tap any icon, app, or folder. Set index 0, x 0, y 0, box_2d [0,0,0,0], target:\"ask\", and answer:\"Which one do you mean?\".\n")
            }
            append("\nTask: ").append(g.take(400)).append("\n")
            if (summary.isNotBlank()) append("History: ").append(summary.trim().take(500)).append('\n')
            if (marks.isNotEmpty()) {
                append("\nElements (numbered Set-of-Marks badges):\n")
                marks.forEachIndexed { i, node ->
                    append(SetOfMarks.promptLine(i + 1, node)).append('\n')
                }
            }
            if (guide) append("Guide mode: find the target on screen without activating any control.\n")
            append("\nJSON shape: {\"index\":0,\"box_2d\":[100,100,300,500],\"x\":0,\"y\":0,\"target\":\"\",\"text\":\"\",\"answer\":\"\",\"done\":false}\n")
            if (!isQuestion && !guide) {
                append("Unclear task shape: {\"index\":0,\"box_2d\":[0,0,0,0],\"x\":0,\"y\":0,\"target\":\"ask\",\"text\":\"\",\"answer\":\"Which one do you mean?\",\"done\":false}\n")
            }
            append("Respond with only the JSON object. Do not include text outside JSON.")
        }

        /** User turn paired with [buildPrompt]; uses the prompt task type instead of stale markers. */
        internal fun userInstruction(prompt: String): String = when {
            prompt.contains("Task type: question", ignoreCase = true) -> "Answer the question from the screen."
            prompt.contains("Task type: type", ignoreCase = true) -> "Extract the words to type."
            prompt.contains("Task type: guide", ignoreCase = true) -> "Find the target on the screen."
            else -> "Find the tap target on the screen."
        }

        private val DEICTIC_PHRASE = Regex("(?i)\\b(?:that|this|these|those)\\s+([a-z][a-z0-9 -]{0,30})")
        private val TASK_LINE = Regex("(?m)^Task:\\s*(.+)$")
        private val GENERIC_VISUAL_NOUNS = setOf(
            "one", "ones", "thing", "things", "item", "items", "stuff", "option", "options",
            "button", "icon", "control", "switch", "toggle", "field", "box", "tab", "page", "screen",
        )
        private val PHRASE_STOPWORDS = setOf("the", "and", "for", "from", "with", "please", "your", "our", "its")

        /**
         * A deictic goal ("that video", "this photo") has no clear target when the
         * picked label does not mention the referenced noun. Ask instead of tapping
         * an unrelated control, even if the model ignored the STOP RULE.
         */
        internal fun needsVisualClarification(prompt: String, resolvedLabel: String): Boolean {
            val goal = TASK_LINE.find(prompt)?.groupValues?.getOrNull(1)?.lowercase() ?: return false
            val phrase = DEICTIC_PHRASE.find(goal)?.groupValues?.getOrNull(1) ?: return false
            val words = phrase.split(Regex("\\s+"))
                .map { it.trim('.', ',', '!', '?', ':', ';', '"', '\'') }
                .filter { it.length >= 3 && it !in PHRASE_STOPWORDS }
            val specific = words.filter { it !in GENERIC_VISUAL_NOUNS }
            if (specific.isEmpty()) return false
            val label = resolvedLabel.lowercase()
            return specific.none { label.contains(it) }
        }

        /** Parses `box_2d: [y1, x1, y2, x2]` (normalized 0..1000, y first) into an x/y center. */
        private fun box2dCenter(o: org.json.JSONObject): Pair<Int, Int>? {
            val box = o.optJSONArray("box_2d") ?: return null
            if (box.length() != 4) return null
            val y1 = box.optDouble(0, Double.NaN)
            val x1 = box.optDouble(1, Double.NaN)
            val y2 = box.optDouble(2, Double.NaN)
            val x2 = box.optDouble(3, Double.NaN)
            if (!y1.isFinite() || !x1.isFinite() || !y2.isFinite() || !x2.isFinite()) return null
            if (y1 !in 0.0..1000.0 || x1 !in 0.0..1000.0 || y2 !in 0.0..1000.0 || x2 !in 0.0..1000.0) return null
            val top = minOf(y1, y2)
            val bottom = maxOf(y1, y2)
            val left = minOf(x1, x2)
            val right = maxOf(x1, x2)
            if (bottom - top <= 0.0 || right - left <= 0.0) return null
            val centerX = ((left + right) / 2.0).toInt()
            val centerY = ((top + bottom) / 2.0).toInt()
            return centerX to centerY
        }

        /** Convert Gemma 4 visual-grounding fields into the runtime's compact JSON action format. */
        internal fun normalizeExtraction(
            raw: String,
            prompt: String,
            marks: List<UiNode> = emptyList(),
        ): String? {
            val trimmed = raw.trim()
            val start = trimmed.indexOf('{')
            val end = trimmed.lastIndexOf('}')
            if (start < 0 || end <= start) return null
            val o = runCatching { org.json.JSONObject(trimmed.substring(start, end + 1)) }.getOrNull() ?: return null
            val target = o.optString("target", "").ifBlank { o.optString("label", "") }.trim()
            val rawIndex = o.optInt("index", o.optInt("element", -1))
            val mark = rawIndex.takeIf { it in 1..marks.size }?.let { marks[it - 1] }
            val boxCenter = if (mark == null) box2dCenter(o) else null
            val rawX = o.optInt("x", -1)
            val rawY = o.optInt("y", -1)
            val x = mark?.bounds?.centerX ?: boxCenter?.first ?: rawX
            val y = mark?.bounds?.centerY ?: boxCenter?.second ?: rawY
            val resolvedLabel = mark?.let { SetOfMarks.labelOf(it) } ?: target
            val text = o.optString("text", "").trim()
            val answer = o.optString("answer", "").trim()
            val done = o.optBoolean("done", false) || target.lowercase() in setOf("done", "finished", "complete", "completed", "none")
            val guide = prompt.contains("Guide mode", ignoreCase = true)
            val questionTask = prompt.contains("Task type: question", ignoreCase = true) ||
                Regex("(?i)(?:^|\\n)Task:\\s*(?:what|which|where|who|how|why|when|is|are|can|does|do)\\b").containsMatchIn(prompt)
            // Only the Task line counts: the prompt header "Task type: ..." mentions "type" too.
            val goalLower = TASK_LINE.find(prompt)?.groupValues?.getOrNull(1)?.lowercase() ?: prompt.lowercase()
            fun action(a: String, block: org.json.JSONObject.() -> Unit = {}): String =
                org.json.JSONObject().put("action", a).apply(block).toString()
            val validPoint = x in 0..1000 && y in 0..1000 && !(x == 0 && y == 0)
            if (target.equals("ask", ignoreCase = true) || target.equals("clarify", ignoreCase = true)) {
                return action("ask") {
                    put("text", answer.ifBlank { "Which one do you mean?" }.take(200))
                }
            }
            if (guide && validPoint) return action("guide") {
                put("x", x); put("y", y); put("label", resolvedLabel.take(40))
                if (mark != null) put("index", rawIndex)
            }
            if (questionTask && answer.isNotEmpty()) return action("answer") { put("text", answer.take(4096)) }
            if (text.isNotEmpty() && Regex("(?i)\\b(?:type|enter|write|input)\\b").containsMatchIn(goalLower)) {
                return action("type") { put("text", text.take(4096)) }
            }
            if (done) return action("done")
            if (!guide && needsVisualClarification(prompt, resolvedLabel)) {
                return action("ask") { put("text", "Which one do you mean?") }
            }
            if (validPoint) return action("tap") {
                put("x", x); put("y", y); put("label", resolvedLabel.take(60))
                if (mark != null) put("index", rawIndex)
            }
            return null
        }
    }
}

/** Pure Set-of-Marks selection plus badge drawing for Gemma 4 E2B visual grounding. */
internal object SetOfMarks {
    const val MAX_MARKS = 24
    private val whitespace = Regex("\\s+")

    fun select(snapshot: UiSnapshot?): List<UiNode> {
        val nodes = snapshot?.nodes ?: return emptyList()
        return nodes.asSequence()
            .filter { it.clickable || it.editable }
            .filter { !it.isPassword }
            .filter { node ->
                val b = node.bounds
                val w = b.right - b.left
                val h = b.bottom - b.top
                w > 0 && h > 0 && b.left >= 0 && b.top >= 0 && b.right <= 1000 && b.bottom <= 1000 &&
                    w.toLong() * h.toLong() < 700_000L
            }
            .sortedWith(compareBy<UiNode> { it.bounds.top }.thenBy { it.bounds.left }.thenBy { labelOf(it) })
            .distinctBy { "${it.bounds.left},${it.bounds.top},${it.bounds.right},${it.bounds.bottom}" }
            .take(MAX_MARKS)
            .toList()
    }

    fun labelOf(node: UiNode): String {
        val direct = listOfNotNull(node.text, node.contentDescription)
            .map { it.replace(whitespace, " ").trim() }
            .firstOrNull { it.isNotEmpty() }
        if (direct != null) return direct.take(60)
        val id = node.viewId?.substringAfterLast('/')?.replace('_', ' ')?.replace(whitespace, " ")?.trim().orEmpty()
        if (id.isNotEmpty()) return id.take(60)
        val cls = node.className?.substringAfterLast('.')?.trim().orEmpty()
        return if (cls.isNotEmpty() && cls != "View") cls.take(60) else "element"
    }

    fun stateOf(node: UiNode): String {
        val parts = mutableListOf<String>()
        if (node.editable) parts.add("edit") else if (node.clickable) parts.add("tap")
        if (node.checked != null) parts.add("checked=${node.checked}")
        if (node.selected != null) parts.add("selected=${node.selected}")
        if (parts.isEmpty()) parts.add("element")
        return parts.joinToString(", ")
    }

    private fun contextOf(node: UiNode): String? = (
        node.context ?: node.viewId?.substringAfterLast('/')?.replace('_', ' ')
        )?.replace(whitespace, " ")?.trim()?.takeIf { it.isNotEmpty() }?.take(36)

    fun promptLine(index: Int, node: UiNode): String = buildString {
        append(index).append(": ")
        append(labelOf(node).replace(whitespace, " ").trim().take(48))
        append(" [").append(stateOf(node)).append("]")
        append(" @").append(node.bounds.centerX).append(',').append(node.bounds.centerY)
        val ctx = contextOf(node)
        if (ctx != null) append(" (in: ").append(ctx).append(')')
    }

    fun drawBadges(bitmap: Bitmap, marks: List<UiNode>): Bitmap {
        val copy = bitmap.copy(Bitmap.Config.ARGB_8888, true) ?: return bitmap
        if (marks.isEmpty()) return copy
        val canvas = Canvas(copy)
        val width = copy.width.toFloat()
        val height = copy.height.toFloat()
        val textSize = (minOf(width, height) / 28f).coerceIn(18f, 40f)
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            this.textSize = textSize
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.LEFT
        }
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xCC111111.toInt() }
        val textHeight = textPaint.descent() - textPaint.ascent()
        marks.forEachIndexed { i, node ->
            val label = "[${i + 1}]"
            val textWidth = textPaint.measureText(label)
            val pad = textSize * 0.25f
            val bx = (node.bounds.left / 1000f * width).coerceIn(0f, (width - textWidth - pad * 2).coerceAtLeast(0f))
            val by = (node.bounds.top / 1000f * height).coerceIn(0f, (height - textHeight - pad * 2).coerceAtLeast(0f))
            canvas.drawRoundRect(RectF(bx, by, bx + textWidth + pad * 2, by + textHeight + pad * 2), pad * 1.5f, pad * 1.5f, bgPaint)
            canvas.drawText(label, bx + pad, by + pad - textPaint.ascent(), textPaint)
        }
        return copy
    }
}
