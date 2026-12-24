package com.pixeldrive.agent.agent

import org.json.JSONArray
import org.json.JSONObject

/** Normalized 0..1000 action emitted by NPU vision or a compiled skill step. */
sealed interface AgentAction {
    data class Tap(val x: Int, val y: Int) : AgentAction
    data class DoubleTap(val x: Int, val y: Int) : AgentAction
    data class LongPress(val x: Int, val y: Int) : AgentAction
    data class Swipe(val fromX: Int, val fromY: Int, val toX: Int, val toY: Int, val durationMs: Long = 240) : AgentAction
    data class Scroll(val direction: String) : AgentAction
    data class TypeText(val text: String) : AgentAction
    data class Key(val key: String) : AgentAction
    data class OpenApp(val name: String) : AgentAction
    /** Android 17 AppFunction call (functionId + string args); requires confirm gate. */
    data class AppFunction(val targetPackage: String, val functionIdentifier: String, val params: Map<String, String> = emptyMap()) : AgentAction
    data class Answer(val text: String) : AgentAction
    data class Guide(val label: String, val x: Int? = null, val y: Int? = null) : AgentAction
    data class Wait(val ms: Long) : AgentAction
    data class AskUser(val text: String) : AgentAction
    data object Done : AgentAction
}

object AgentActionParser {
    private val toolCallRegex = Regex("""<tool_call>\s*(.*?)\s*</tool_call>""", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    private val summaryRegex = Regex("""<summary>(.*?)</summary>""", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    private val fnRegex = Regex("""^(tap|click|double_tap|long_press|swipe|guide)\s*\(([^)]*)\)$""", RegexOption.IGNORE_CASE)

    private fun coord(v: Int?): Int? = v?.takeIf { it in 0..1000 }

    /** Natural-language step summary from the vision reply, for task history. */
    fun extractSummary(raw: String): String =
        summaryRegex.find(raw)?.groupValues?.get(1)?.replace(Regex("\\s+"), " ")?.trim().orEmpty()

    /** Parse `<tool_call>` actions plus JSON actions and `tap(x, y)` lines. */
    fun parse(raw: String): AgentAction? {
        val text = raw.substringAfterLast("</think>", raw).trim()
        if (text.isEmpty()) return null
        toolCallRegex.find(raw)?.groupValues?.get(1)?.trim()?.let { block ->
            extractJsonObject(block)?.let { json -> parseJson(json)?.let { return it } }
        }
        extractJsonObject(text)?.let { json -> parseJson(json)?.let { return it } }
        if (text != raw) extractJsonObject(raw)?.let { json -> parseJson(json)?.let { return it } }

        val fn = fnRegex.matchEntire(text.trim('`', ' ', '\n'))
        if (fn != null) {
            val nums = fn.groupValues[2].split(',').mapNotNull { it.trim().toIntOrNull() }
            return when (fn.groupValues[1].lowercase()) {
                "tap", "click" -> if (nums.size >= 2) coord(nums[0])?.let { x -> coord(nums[1])?.let { y -> AgentAction.Tap(x, y) } } else null
                "double_tap" -> if (nums.size >= 2) coord(nums[0])?.let { x -> coord(nums[1])?.let { y -> AgentAction.DoubleTap(x, y) } } else null
                "long_press" -> if (nums.size >= 2) coord(nums[0])?.let { x -> coord(nums[1])?.let { y -> AgentAction.LongPress(x, y) } } else null
                "swipe" -> if (nums.size >= 4) {
                    val a = coord(nums[0]); val b = coord(nums[1]); val c = coord(nums[2]); val d = coord(nums[3])
                    if (a != null && b != null && c != null && d != null) AgentAction.Swipe(a, b, c, d) else null
                } else null
                else -> null
            }
        }
        return when (text.lowercase().trim('`', ' ', '\n')) {
            "done", "stop", "finish" -> AgentAction.Done
            else -> null
        }
    }

    /** Extracts the first balanced JSON object, so trailing prose or a second object cannot merge into it. */
    internal fun extractJsonObject(text: String): String? {
        val start = text.indexOf('{')
        if (start < 0) return null
        var depth = 0
        var inString = false
        var escaped = false
        for (i in start until text.length) {
            val c = text[i]
            when (c) {
                '"' -> if (!escaped) inString = !inString
                '\\' -> if (inString) escaped = !escaped
                '{' -> if (!inString) depth++
                '}' -> if (!inString) {
                    depth--
                    if (depth == 0) return text.substring(start, i + 1)
                }
            }
            if (c != '\\') escaped = false
        }
        return null
    }

    private fun pair(a: JSONArray?): Pair<Int, Int>? {
        if (a == null || a.length() < 2 || a.isNull(0) || a.isNull(1)) return null
        val xf = a.optDouble(0)
        val yf = a.optDouble(1)
        if (xf.isNaN() || yf.isNaN()) return null
        val x = Math.round(xf).toInt()
        val y = Math.round(yf).toInt()
        return if (x in 0..1000 && y in 0..1000) x to y else null
    }

    private fun parseOfficial(o: JSONObject): AgentAction? = when (val kind = o.optString("action_type", "").lowercase()) {
        "click", "tap" -> pair(o.optJSONArray("coordinate"))?.let { AgentAction.Tap(it.first, it.second) }
        "double_tap", "doubletap" -> pair(o.optJSONArray("coordinate"))?.let { AgentAction.DoubleTap(it.first, it.second) }
        "long_press", "longpress" -> pair(o.optJSONArray("coordinate"))?.let { AgentAction.LongPress(it.first, it.second) }
        "drag" -> {
            val from = pair(o.optJSONArray("start_coordinate"))
            val to = pair(o.optJSONArray("end_coordinate"))
            if (from != null && to != null) {
                AgentAction.Swipe(from.first, from.second, to.first, to.second,
                    o.optLong("duration_ms", 400).coerceIn(40, 2000))
            } else null
        }
        "scroll" -> {
            val dir = o.optString("direction", "down").lowercase()
            if (dir in setOf("up", "down", "left", "right")) AgentAction.Scroll(dir) else null
        }
        "input_text", "type_text", "type" -> {
            val text = o.optString("text", "")
            if (text.isEmpty() || text.length > 4096) null else AgentAction.TypeText(text)
        }
        "answer" -> {
            val text = o.optString("text", "").trim()
            if (text.isEmpty() || text.length > 8192) null else AgentAction.Answer(text)
        }
        "navigate_home" -> AgentAction.Key("home")
        "navigate_back" -> AgentAction.Key("back")
        "keyboard_enter" -> AgentAction.Key("enter")
        "wait" -> AgentAction.Wait(o.optLong("ms", 500).coerceIn(0, 3000))
        "status" -> {
            val status = o.optString("goal_status", "complete").lowercase()
            if (status == "infeasible") AgentAction.Answer("I could not complete that.") else AgentAction.Done
        }
        else -> null
    }

    private fun parseJson(json: String): AgentAction? = try {
        val o = JSONObject(json)
        if (o.has("action_type")) return parseOfficial(o)
        val action = o.optString("action", o.optString("type", "")).lowercase()
        when (action) {
            "tap", "click" -> {
                val x = coord(o.optInt("x", -1)); val y = coord(o.optInt("y", -1))
                if (x != null && y != null) AgentAction.Tap(x, y) else null
            }
            "double_tap", "doubletap" -> {
                val x = coord(o.optInt("x", -1)); val y = coord(o.optInt("y", -1))
                if (x != null && y != null) AgentAction.DoubleTap(x, y) else null
            }
            "long_press", "longpress" -> {
                val x = coord(o.optInt("x", -1)); val y = coord(o.optInt("y", -1))
                if (x != null && y != null) AgentAction.LongPress(x, y) else null
            }
            "swipe", "scroll", "drag" -> {
                if (action == "scroll" && o.has("direction") && !o.has("to_x") && !o.has("to_y")) {
                    val dir = o.optString("direction", "").lowercase()
                    if (dir in setOf("up", "down", "left", "right")) return AgentAction.Scroll(dir)
                }
                val fx = coord(o.optInt("from_x", o.optInt("x", -1)))
                val fy = coord(o.optInt("from_y", o.optInt("y", -1)))
                val tx = coord(o.optInt("to_x", -1)); val ty = coord(o.optInt("to_y", -1))
                if (fx != null && fy != null && tx != null && ty != null)
                    AgentAction.Swipe(fx, fy, tx, ty, o.optLong("duration_ms", 240).coerceIn(40, 2000))
                else null
            }
            "type", "type_text", "input_text" -> {
                val text = o.optString("text", "")
                if (text.isEmpty() || text.length > 4096) null else AgentAction.TypeText(text)
            }
            "key", "press_key" -> {
                val key = o.optString("key", "").lowercase()
                if (key in setOf("back", "home", "enter", "tab", "delete", "backspace", "escape")) AgentAction.Key(key) else null
            }
            "open_app", "open" -> {
                val name = o.optString("app", o.optString("name", "")).trim()
                if (name.isEmpty() || name.length > 64) null else AgentAction.OpenApp(name)
            }
            "app_function", "appfunction" -> {
                val pkg = o.optString("package", o.optString("target_package", "")).trim()
                val fn = o.optString("function", o.optString("function_id", "")).trim()
                if (pkg.isEmpty() || fn.isEmpty() || pkg.length > 128 || fn.length > 200) return null
                if (SecurityGuardrails.isDeniedPackage(pkg)) return null
                val params = linkedMapOf<String, String>()
                val args = o.optJSONObject("args") ?: o.optJSONObject("params")
                if (args != null) {
                    val keys = args.keys()
                    var count = 0
                    while (keys.hasNext() && count < 16) {
                        val k = keys.next()
                        val v = args.opt(k)?.toString()?.take(512) ?: continue
                        params[k.take(64)] = v
                        count++
                    }
                }
                AgentAction.AppFunction(pkg, fn, params)
            }
            "answer", "say", "respond" -> {
                val text = o.optString("text", "").trim()
                if (text.isEmpty() || text.length > 8192) null else AgentAction.Answer(text)
            }
            "guide", "point", "highlight" -> {
                val label = o.optString("label", o.optString("text", "Here")).take(24)
                AgentAction.Guide(label, o.optInt("x", -1).takeIf { it in 0..1000 }, o.optInt("y", -1).takeIf { it in 0..1000 })
            }
            "wait", "sleep" -> AgentAction.Wait(o.optLong("ms", 300).coerceIn(0, 5000))
            "ask", "confirm", "ask_user" -> AgentAction.AskUser(o.optString("text", "").ifBlank { "Confirm?" }.take(200))
            "done", "finish", "stop" -> AgentAction.Done
            else -> null
        }
    } catch (_: Exception) {
        null
    }
}
