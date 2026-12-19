package com.pixeldrive.agent.agent

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NpuPromptTest {
    private val apps = listOf("WhatsApp", "Chrome", "Spotify", "Camera")

    private fun node(index: Int, label: String, kind: String = "tap", viewId: String? = null) =
        PickNode(index, label, kind, viewId = viewId)

    @Test fun unifiedSchemaRequiresOnlyActionAndParsesEveryAction() {
        val schema = JSONObject(NpuAgentPrompt.responseFormat().schemaOrPattern)
        val required = schema.getJSONArray("required")
        assertEquals(1, required.length())
        assertEquals("action", required.getString(0))
        assertFalse("only action is required", schema.has("anyOf"))
        assertTrue(schema.getBoolean("additionalProperties") == false)
        val properties = schema.getJSONObject("properties")
        assertEquals(
            setOf("index", "label", "text", "direction", "app", "action"),
            properties.keys().asSequence().toSet(),
        )
        assertEquals("integer", properties.getJSONObject("index").getString("type"))
        assertEquals("string", properties.getJSONObject("label").getString("type"))
        assertEquals("string", properties.getJSONObject("text").getString("type"))
        assertEquals("string", properties.getJSONObject("app").getString("type"))
        val directions = properties.getJSONObject("direction").getJSONArray("enum").let { arr ->
            (0 until arr.length()).map { arr.getString(it) }.toSet()
        }
        assertEquals(setOf("up", "down", "left", "right"), directions)
        val actions = properties.getJSONObject("action").getJSONArray("enum").let { arr ->
            (0 until arr.length()).map { arr.getString(it) }.toSet()
        }
        assertEquals(
            setOf("tap", "type", "scroll", "open_app", "back", "home", "look", "done", "ask", "answer"),
            actions,
        )

        assertEquals(
            RouterPick.Tap(3, "Display & touch"),
            NpuAgentPrompt.parse("""{"action":"tap","index":3,"label":"Display & touch"}"""),
        )
        assertEquals(RouterPick.Tap(-1, "Wi-Fi"), NpuAgentPrompt.parse("""{"action":"tap","label":"Wi-Fi"}"""))
        assertEquals(
            RouterPick.Type(7, "hello world"),
            NpuAgentPrompt.parse("""{"action":"type","index":7,"text":"hello world"}"""),
        )
        assertEquals(RouterPick.Type(null, "hello"), NpuAgentPrompt.parse("""{"action":"type hello"}"""))
        assertEquals(RouterPick.Scroll("down"), NpuAgentPrompt.parse("""{"action":"scroll","direction":"down"}"""))
        assertEquals(RouterPick.OpenApp("Spotify"), NpuAgentPrompt.parse("""{"action":"open_app","app":"Spotify"}"""))
        assertEquals(RouterPick.Back, NpuAgentPrompt.parse("""{"action":"back"}"""))
        assertEquals(RouterPick.Home, NpuAgentPrompt.parse("""{"action":"home"}"""))
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse("""{"action":"look"}"""))
        assertEquals(
            "escalate_vision is a backwards-compatible alias for look",
            RouterPick.Look,
            NpuAgentPrompt.parse("""{"action":"escalate_vision"}"""),
        )
        assertEquals(RouterPick.Done("Dark theme enabled"), NpuAgentPrompt.parse("""{"action":"done","text":"Dark theme enabled"}"""))
        assertEquals(RouterPick.Done(null), NpuAgentPrompt.parse("""{"action":"done"}"""))
        assertEquals(RouterPick.Ask("What should I send?"), NpuAgentPrompt.parse("""{"action":"ask","text":"What should I send?"}"""))
        assertEquals(RouterPick.Ask("What do you mean?"), NpuAgentPrompt.parse("""{"action":"ask"}"""))
        assertEquals(RouterPick.Answer("Paris"), NpuAgentPrompt.parse("""{"action":"answer","text":"Paris"}"""))
        // A bare tap is recognized but missing its target fields; the loop feeds it back in History.
        assertTrue(NpuAgentPrompt.parse("""{"action":"tap"}""") is RouterPick.Invalid)
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse("not json"))
        assertTrue(NpuAgentPrompt.parse("{\"text") is RouterPick.Invalid)
        assertTrue(NpuAgentPrompt.parse("{\"action\":\"tap\"") is RouterPick.Invalid)
    }

    @Test fun systemPromptIsCompactAndTeachesModelDrivenDecisions() {
        val prompt = NpuAgentPrompt.systemPrompt()
        val words = prompt.split(Regex("\\s+")).filter { it.isNotBlank() }.size
        assertTrue("system prompt holds the static rules once and stays bounded, was $words", words in 210..320)
        for (token in listOf(
            "Goal", "App", "Keyboard", "Focused", "Elements", "History",
            "tap", "type", "scroll", "open_app", "back", "home",
            "look", "screenshot", "done", "ask", "answer",
            "screen unchanged", "Never guess random buttons", "compose box",
            "Decide in this order", "already flipped", "switch off->on", "switch on->off",
            "never tap that switch again", "Unclear Goal",
        )) {
            assertTrue("system prompt must teach '$token': $prompt", prompt.contains(token))
        }
        assertFalse(prompt.contains("playbook", ignoreCase = true))
        assertFalse(prompt.contains("escalate_vision"))
    }

    @Test fun warmDeltaPromptIsCompactAndFreshFallbackUsesFullPrompt() {
        val nodes = listOf(
            PickNode(1, "Use dark theme", "switch", checked = true, bounds = NormalizedRect(100, 300, 900, 380)),
            PickNode(2, "Standard", "switch", checked = true, bounds = NormalizedRect(100, 100, 900, 180)),
        )
        val history = listOf(
            "1. tap [10] Display & touch -> ok (screen changed)",
            "2. tap [8] Dark theme -> ok (screen changed)",
            "3. tap [5] Use dark theme -> ok (screen changed, switch off->on, state now on)",
        )
        val turns = listOf(
            RecentTurn("first goal", "com.app.one", "ok: first"),
            RecentTurn("toggle dark mode", "com.android.settings", "ok: second"),
        )
        val state = PhoneState("com.android.settings", keyboardVisible = false, focusedElement = null)
        val full = NpuAgentPrompt.prompt(
            "toggle dark mode", "com.android.settings", nodes, history, recentTurns = turns, phoneState = state,
        )
        val delta = NpuAgentPrompt.deltaPrompt("com.android.settings", nodes, history, state)

        assertTrue(full.contains("Goal: toggle dark mode"))
        assertTrue(full.contains("Recent turns:"))
        assertTrue(full.contains("1. tap [10] Display & touch"))
        assertTrue(full.contains("3. tap [5] Use dark theme"))
        assertFalse("static rules live in systemPrompt, not the user turn", full.contains("Decide in this order"))
        assertFalse(full.contains("Unclear Goal"))
        assertFalse(full.contains("Direct question"))
        assertFalse(full.contains("Next JSON action"))
        assertFalse(full.contains("Never guess random buttons"))
        assertFalse(
            "direct-question guidance is static, not repeated in the user turn",
            NpuAgentPrompt.prompt("what is the capital of France?", "com.android.settings", emptyList(), emptyList())
                .contains("Direct question"),
        )

        assertTrue(delta.contains("App: com.android.settings"))
        assertTrue(delta.contains("Keyboard: hidden"))
        assertTrue(delta.contains("Focused: none"))
        assertTrue(delta.contains("1: Use dark theme [switch, checked=true]"))
        assertTrue(delta.contains("3. tap [5] Use dark theme -> ok (screen changed, switch off->on, state now on)"))
        assertTrue(delta.contains("2. tap [8] Dark theme -> ok (screen changed)"))
        assertFalse("delta drops older history already in the KV cache", delta.contains("1. tap [10] Display & touch"))
        assertFalse(delta.contains("Goal:"))
        assertFalse(delta.contains("Recent turns:"))
        assertFalse(delta.contains("Decide in this order"))
        assertTrue("delta must be much smaller than the full prompt", delta.length < full.length)

        assertEquals("warm reuse sends the compact delta", delta, NpuAgentPrompt.turnPrompt(useWarmReuse = true, fullPrompt = full, deltaPrompt = delta))
        assertEquals("fresh conversation sends the full prompt", full, NpuAgentPrompt.turnPrompt(useWarmReuse = false, fullPrompt = full, deltaPrompt = delta))
        assertEquals("warm reuse without a delta falls back to the full prompt", full, NpuAgentPrompt.turnPrompt(useWarmReuse = true, fullPrompt = full, deltaPrompt = null))
    }

    @Test fun switchSettlementPolicyStopsOnChangeOrSettledScreen() {
        assertTrue(AgentLoopPolicy.isSwitchNode("switch", null))
        assertTrue(AgentLoopPolicy.isSwitchNode("tap", false))
        assertFalse(AgentLoopPolicy.isSwitchNode("tap", null))

        assertEquals(240L, AgentLoopPolicy.SWITCH_SETTLE_INITIAL_MS)
        assertEquals(120L, AgentLoopPolicy.SWITCH_SETTLE_POLL_MS)
        assertEquals(950L, AgentLoopPolicy.SWITCH_SETTLE_MAX_MS)
        assertEquals(2, AgentLoopPolicy.SWITCH_SETTLE_STABLE_POLLS)

        assertFalse(
            "no change yet keeps polling",
            AgentLoopPolicy.stopSwitchSettle(240, switchChanged = false, changedFromBefore = false, stablePolls = 0),
        )
        assertFalse(
            "one stable poll after a change is not settled yet",
            AgentLoopPolicy.stopSwitchSettle(360, switchChanged = false, changedFromBefore = true, stablePolls = 1),
        )
        assertTrue(
            "checked state flipped stops polling",
            AgentLoopPolicy.stopSwitchSettle(360, switchChanged = true, changedFromBefore = false, stablePolls = 0),
        )
        assertTrue(
            "changed and stable for two polls stops after redraw",
            AgentLoopPolicy.stopSwitchSettle(480, switchChanged = false, changedFromBefore = true, stablePolls = 2),
        )
        assertFalse(
            "unchanged stable screen keeps polling",
            AgentLoopPolicy.stopSwitchSettle(480, switchChanged = false, changedFromBefore = false, stablePolls = 2),
        )
        assertTrue(
            "wait cap stops polling",
            AgentLoopPolicy.stopSwitchSettle(950, switchChanged = false, changedFromBefore = false, stablePolls = 0),
        )
    }

    @Test fun semanticShortlistRanksSynonymsAndRetainsKeyAffordances() {
        val embed: (String) -> FloatArray = { text ->
            val t = text.lowercase()
            when {
                listOf("photo", "picture", "shutter", "capture", "night sight").any { t.contains(it) } ->
                    floatArrayOf(1f, 0f, 0f, 0f)
                listOf("camera", "flip", "switch to front", "selfie").any { t.contains(it) } ->
                    floatArrayOf(0f, 1f, 0f, 0f)
                listOf("search", "message", "chat", "send", "avishek", "mom").any { t.contains(it) } ->
                    floatArrayOf(0f, 0f, 1f, 0f)
                else -> floatArrayOf(0f, 0f, 0f, 1f)
            }
        }
        val nodes = listOf(
            node(1, "Settings", viewId = "com.example:id/settings"),
            node(2, "Switch to front camera", viewId = "com.example:id/camera_switch_button"),
            node(3, "Wi-Fi", "switch"),
            node(4, "Take Night Sight photo", viewId = "com.example:id/shutter_button"),
            node(5, "Ask Meta AI or Search", "edit", viewId = "com.example:id/search_src_text"),
            node(6, "Avishek", viewId = "com.example:id/chat"),
            node(7, "Bluetooth", viewId = "com.example:id/bluetooth"),
            node(8, "Send", viewId = "com.example:id/send"),
            node(9, "Photo", viewId = "com.example:id/mode_photo"),
            node(10, "Video", viewId = "com.example:id/mode_video"),
            node(11, "Network", viewId = "com.example:id/network"),
            node(12, "Battery", viewId = "com.example:id/battery"),
        )

        val picture = SemanticShortlist.shortlist("click a picture", nodes, embed, limit = 10)
        assertTrue("shortlist respects limit", picture.size <= 10)
        assertTrue("synonym shutter control ranked", picture.any { it.index in setOf(4, 9) })
        assertTrue("key camera switch retained", picture.any { it.index == 2 })
        assertTrue("edit field retained", picture.any { it.index == 5 })
        assertTrue("send button retained", picture.any { it.index == 8 })
        assertTrue("switch retained", picture.any { it.index == 3 })

        val flip = SemanticShortlist.shortlist("flip the camera to the front", nodes, embed, limit = 10)
        assertTrue("camera switch retained", flip.any { it.index == 2 })

        val message = SemanticShortlist.shortlist("message Mom", nodes, embed, limit = 10)
        assertTrue("edit/search affordance retained for messaging", message.any { it.index == 5 })
        assertTrue("send affordance retained for messaging", message.any { it.index == 8 })
        assertTrue("chat candidate retained semantically", message.any { it.index == 6 })

        val limited = SemanticShortlist.shortlist(
            "change settings",
            (1..30).map { i -> node(i, "Row $i", "tap") } + listOf(
                node(31, "Search", "edit"), node(32, "Send"), node(33, "Switch to front camera"),
                node(34, "Take photo"), node(35, "Wi-Fi", "switch"),
            ),
            embed,
            limit = 10,
        )
        assertEquals(10, limited.size)
        assertEquals(setOf(31, 32, 33, 34, 35), limited.map { it.index }.filter { it in 31..35 }.toSet())

        val crowded = SemanticShortlist.shortlist(
            "change settings",
            (1..12).map { i -> node(i, "Mode $i", "switch") } + listOf(
                node(20, "Message", "edit", viewId = "com.example:id/entry"),
                node(21, "Send"),
            ),
            embed,
            limit = 10,
        )
        assertTrue("edit/send must never be dropped when the shortlist is full", crowded.any { it.index == 20 })
        assertTrue("send must never be dropped when the shortlist is full", crowded.any { it.index == 21 })
    }

    @Test fun naturalSynonymShortlistUsesSemanticsOverLiteralOverlap() {
        val embed: (String) -> FloatArray = { text ->
            val t = text.lowercase()
            when {
                listOf("flip", "around", "switch to", "rear camera", "front camera", "rotate").any { t.contains(it) } ->
                    floatArrayOf(1f, 0f, 0f)
                listOf("snap", "pic", "photo", "shutter", "capture").any { t.contains(it) } ->
                    floatArrayOf(0f, 1f, 0f)
                listOf("next", "forward", "first", "one").any { t.contains(it) } ->
                    floatArrayOf(0f, 0f, 1f)
                else -> floatArrayOf(0f, 0f, 0f)
            }
        }
        val nodes = listOf(
            node(1, "Bluetooth", "switch"),
            node(2, "Switch to rear camera", viewId = "com.example:id/camera_switch_button"),
            node(3, "Take photo", viewId = "com.example:id/shutter_button"),
            node(4, "Search", "edit", viewId = "com.example:id/search"),
            node(5, "Send", viewId = "com.example:id/send"),
            node(6, "Wi-Fi", "switch"),
            node(7, "Central Station", viewId = "com.example:id/result_row"),
        )
        val flip = SemanticShortlist.shortlist("flip it around", nodes, embed, limit = 5)
        assertTrue("flip it around maps semantically to a camera switch", flip.any { it.index == 2 })
        assertTrue(flip.any { it.index == 3 })
        val snap = SemanticShortlist.shortlist("snap a pic", nodes, embed, limit = 5)
        assertTrue("snap a pic maps semantically to the shutter", snap.any { it.index == 3 })
        assertTrue("camera switch remains available as a key affordance", snap.any { it.index == 2 })
        assertNotNull(ListNavigation.pickFirst(nodes))
        assertEquals(7, ListNavigation.pickFirst(listOf(nodes[3], nodes[0], nodes[6], nodes[1]))?.index)
    }

    @Test fun shortlistSkipsEmbeddingsForScreensUpTo24Nodes() {
        var calls = 0
        val countingEmbed: (String) -> FloatArray = { calls++; floatArrayOf(1f, 0f) }
        val small = (1..24).map { i ->
            PickNode(i, "Row $i", "tap", bounds = NormalizedRect(50, i * 30, 950, i * 30 + 20))
        }
        val all = SemanticShortlist.shortlist("something unrelated", small, countingEmbed)
        assertEquals("24 nodes <= SHORTLIST_SIZE return every node without embeddings", 24, all.size)
        assertEquals("screens <= 24 nodes skip EmbeddingGemma completely", 0, calls)
        assertTrue("shortlist is top-to-bottom, left-to-right", all.zipWithNext().all { (a, b) ->
            a.bounds.top < b.bounds.top || (a.bounds.top == b.bounds.top && a.bounds.left <= b.bounds.left)
        })
        assertEquals(24, NpuAgentPrompt.SHORTLIST_SIZE)

        val large = (1..25).map { i -> node(i, "Row $i") }
        SemanticShortlist.shortlist("something unrelated", large, countingEmbed)
        assertTrue("screens > 24 nodes may use EmbeddingGemma", calls > 0)

        val budget = EmbeddingBudget(4)
        var taken = 0
        while (budget.tryTake()) taken++
        assertEquals("uncached embeddings are capped at 4 per step", 4, taken)
        assertEquals(0, budget.remaining)
    }

    @Test fun generalOpenAppTargetsAnyInstalledAppWithoutHardcodedList() {
        assertEquals("Spotify", NpuAgentPrompt.extractAppLaunchTarget("open Spotify and play jazz", apps))
        assertEquals("WhatsApp", NpuAgentPrompt.extractAppLaunchTarget("open WhatsApp and send hello to Avishek", apps))
        assertEquals("MyBank", NpuAgentPrompt.extractAppLaunchTarget("open MyBank and check balance", apps))
        assertNull("visible settings rows are not app launches", NpuAgentPrompt.extractAppLaunchTarget("open Modes", apps))
        assertNull(NpuAgentPrompt.extractAppLaunchTarget("turn on Wi-Fi", apps))
        assertEquals(RouterPick.OpenApp("Any App"), NpuAgentPrompt.parse("""{"action":"open_app","app":"Any App"}"""))
        assertEquals("Spotify", NpuAgentPrompt.parse("""{"action":"open_app","app":"open Spotify"}""").let { (it as RouterPick.OpenApp).app })
    }

    @Test fun compoundOpenParsesInstalledAppAndRest() {
        assertEquals(
            NpuAgentPrompt.CompoundOpen("camera", "flip it around"),
            NpuAgentPrompt.parseCompoundOpen("open camera and flip it around"),
        )
        assertEquals(
            NpuAgentPrompt.CompoundOpen("camera", "flip it around"),
            NpuAgentPrompt.parseCompoundOpen("open the camera and flip it around"),
        )
        assertEquals(
            NpuAgentPrompt.CompoundOpen("WhatsApp", "send hello to Alice"),
            NpuAgentPrompt.parseCompoundOpen("open WhatsApp and send hello to Alice"),
        )
        assertNull(NpuAgentPrompt.parseCompoundOpen("open camera"))
        assertNull(NpuAgentPrompt.parseCompoundOpen("open Modes and tap Save"))
    }

    @Test fun promptIncludesUnifiedFieldsAndPhoneStateWithoutPlaybooks() {
        val nodes = listOf(
            PickNode(1, "Unlike", "tap", selected = true, context = "@bob Another post", bounds = NormalizedRect(100, 800, 200, 900)),
            PickNode(2, "Like", "tap", selected = false, context = "@alice Just shipped", bounds = NormalizedRect(100, 100, 200, 200)),
            PickNode(4, "Wi-Fi", "switch", checked = true, selected = true, bounds = NormalizedRect(300, 100, 500, 150)),
            PickNode(3, "Reply", "tap", bounds = NormalizedRect(500, 100, 600, 200)),
        )
        val visible = NpuAgentPrompt.prompt(
            "like a tweet from Alice", "com.twitter.android", nodes, emptyList(),
            phoneState = PhoneState("com.twitter.android", keyboardVisible = true, focusedElement = "Search"),
        )
        assertTrue(visible.contains("Goal: like a tweet from Alice"))
        assertTrue(visible.contains("App: com.twitter.android"))
        assertTrue(visible.contains("Keyboard: visible"))
        assertTrue(visible.contains("Focused: Search"))
        val like = visible.indexOf("2: Like [tap, selected=false] (in: @alice Just shipped)")
        val wifi = visible.indexOf("4: Wi-Fi [switch, checked=true, selected=true]")
        val reply = visible.indexOf("3: Reply [tap]")
        val unlike = visible.indexOf("1: Unlike [tap, selected=true] (in: @bob Another post)")
        assertTrue("selected/context fields must be formatted: $visible", like >= 0)
        assertTrue("switch state must be formatted", wifi >= 0)
        assertTrue("unlike state/context must be formatted", unlike >= 0)
        assertTrue("rows are sorted top-to-bottom, left-to-right", like < wifi && wifi < reply && reply < unlike)
        assertFalse("AppPlaybooks must not be injected", visible.contains("App playbook:"))

        val stateOnly = NpuAgentPrompt.prompt(
            "type hello", null, listOf(node(1, "Search", "edit")), emptyList(),
            phoneState = PhoneState("com.whatsapp", keyboardVisible = true, focusedElement = "Search"),
        )
        assertTrue(stateOnly.contains("App: com.whatsapp"))
        assertTrue(stateOnly.contains("Keyboard: visible"))
        assertTrue(stateOnly.contains("Focused: Search"))

        val fallback = NpuAgentPrompt.prompt(
            "type hello", "com.android.settings", emptyList(), emptyList(),
            phoneState = PhoneState(foregroundPackage = null),
        )
        assertTrue(fallback.contains("App: com.android.settings"))
        assertTrue(fallback.contains("Keyboard: hidden"))
        assertTrue(fallback.contains("Focused: none"))
        assertTrue(fallback.contains("Elements:\nnone"))
    }

    @Test fun recentTurnsAndHistoryStayCompact() {
        val nodes = (1..10).map { i -> node(i, "Row $i") }
        val turns = listOf(
            RecentTurn("first goal", "com.app.one", "ok: first outcome"),
            RecentTurn("second goal", "com.app.two", "ok: second outcome"),
            RecentTurn("third goal", "com.app.three", "failed: third outcome"),
            RecentTurn("message mom", "com.whatsapp", "ok: Opened WhatsApp chat"),
        )
        val prompt = NpuAgentPrompt.prompt(
            "turn off wifi", "com.android.settings", nodes,
            listOf("1. tap [1] Wi-Fi -> ok (screen changed)"),
            recentTurns = turns,
        )
        assertTrue(prompt.contains("Recent turns:"))
        assertFalse(prompt.contains("first goal"))
        assertTrue(prompt.contains("- goal: second goal | app: com.app.two | outcome: ok: second outcome"))
        assertTrue(prompt.contains("- goal: message mom | app: com.whatsapp | outcome: ok: Opened WhatsApp chat"))
        assertTrue(prompt.contains("1. tap [1] Wi-Fi -> ok (screen changed)"))
        assertTrue("prompt stays compact", prompt.length < 2600)

        val question = NpuAgentPrompt.prompt("what is the capital of France?", "com.android.settings", emptyList(), emptyList())
        assertTrue(question.contains("Goal: what is the capital of France?"))
        assertFalse(question.contains("Direct question"))
        val system = NpuAgentPrompt.systemPrompt()
        assertTrue(system.contains("direct question"))
        assertTrue(system.contains("answer"))
        assertTrue(NpuAgentPrompt.isInformationalQuestion("what is the capital of France?"))
        assertFalse(NpuAgentPrompt.isInformationalQuestion("delete this photo"))
        assertFalse(NpuAgentPrompt.isInformationalQuestion("tap this button"))
    }

    @Test fun runtimeLoopPolicyAllowsLookAskAnswerAndMultiStepProgress() {
        val labeled = listOf(
            node(1, "Display & touch"),
            node(2, "Sound & vibration"),
            node(3, "Dark theme"),
            node(4, "Search settings"),
        )
        // look is accepted on a labeled screen and only capped by the per-goal limit.
        assertTrue(labeled.isNotEmpty())
        assertTrue(AgentLoopPolicy.canLook(0))
        assertTrue(AgentLoopPolicy.canLook(1))
        assertTrue(AgentLoopPolicy.canLook(2))
        assertFalse("look calls are capped at 3 per goal", AgentLoopPolicy.canLook(3))
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse("""{"action":"look"}"""))

        // ask, answer, and done are terminal at any step and never phase-gated.
        assertTrue(AgentLoopPolicy.isTerminalPick(RouterPick.Ask("What does Slip mean?")))
        assertTrue(AgentLoopPolicy.isTerminalPick(RouterPick.Answer("Paris")))
        assertTrue(AgentLoopPolicy.isTerminalPick(RouterPick.Done("Dark theme enabled")))
        assertFalse(AgentLoopPolicy.isTerminalPick(RouterPick.Tap(1, "Display & touch")))
        assertFalse(AgentLoopPolicy.isTerminalPick(RouterPick.Look))
        assertEquals("Dark theme enabled", AgentLoopPolicy.doneMessage(RouterPick.Done("Dark theme enabled")))
        assertEquals("Done", AgentLoopPolicy.doneMessage(RouterPick.Done(null)))

        // A navigation tap in a multi-step toggle goal must not finish the goal early.
        assertFalse(AgentLoopPolicy.finishesAfterAction(RouterPick.Tap(1, "Display & touch"), actionOk = true))
        assertFalse(AgentLoopPolicy.finishesAfterAction(RouterPick.Scroll("down"), actionOk = true))

        // Repeated unchanged taps trigger one look on a fresh screen, otherwise a clean stop.
        assertEquals(AutoLookDecision.NONE, AgentLoopPolicy.autoLookDecision(1, true, false, 0))
        assertEquals(AutoLookDecision.LOOK, AgentLoopPolicy.autoLookDecision(2, true, false, 0))
        assertEquals(AutoLookDecision.STOP, AgentLoopPolicy.autoLookDecision(2, true, lookUsedOnScreen = true, 1))
        assertEquals(AutoLookDecision.STOP, AgentLoopPolicy.autoLookDecision(2, visionAvailable = false, false, 0))
        assertEquals(AutoLookDecision.STOP, AgentLoopPolicy.autoLookDecision(2, true, false, lookCount = 3))
    }

    @Test fun unclearSingleWordGoalIsDetectedAgainstElementsAndApps() {
        val nodes = listOf(node(1, "Camera"), node(2, "Display & touch"), node(3, "Dark theme"))
        assertTrue(NpuAgentPrompt.isUnclearSingleWord("Slip", nodes, listOf("Phone", "Messages", "Camera")))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("Camera", nodes, emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("Slip", nodes, listOf("Slip")))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("display", nodes, emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("back", nodes, emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("open camera", nodes, emptyList()))
    }

    @Test fun pickNodeStateAndTinyVisibilityFilter() {
        assertTrue(NodeVisibilityPolicy.isTiny(10, 10, 1000, 2000))
        assertFalse(NodeVisibilityPolicy.shouldKeepNode("tap", namedControl = false, 10, 10, 1000, 2000))
        assertTrue(NodeVisibilityPolicy.shouldKeepNode("edit", namedControl = false, 10, 10, 1000, 2000))
        assertTrue(NodeVisibilityPolicy.shouldKeepNode("switch", namedControl = false, 10, 10, 1000, 2000))
        assertTrue(NodeVisibilityPolicy.shouldKeepNode("tap", namedControl = true, 10, 10, 1000, 2000))
        assertFalse(NodeVisibilityPolicy.isTiny(100, 200, 1000, 2000))
        assertTrue(NodeVisibilityPolicy.shouldKeepNode("tap", namedControl = false, 100, 200, 1000, 2000))
        assertTrue(NodeVisibilityPolicy.isTiny(99, 200, 1000, 2000))
        assertFalse(NodeVisibilityPolicy.shouldKeepNode("tap", namedControl = false, 99, 200, 1000, 2000))
    }

    @Test fun deleteConfirmControlStillRecognizesModalConfirm() {
        assertNotNull(NpuAgentPrompt.deleteConfirmControl(listOf(node(1, "Move to trash"), node(2, "Cancel"))))
        assertNull(NpuAgentPrompt.deleteConfirmControl(listOf(node(1, "Trash"), node(2, "Share"))))
    }

    @Test fun resolveNpuTapPrefersIndexOverDuplicateLabel() {
        val nodes = listOf(
            PickNode(1, "Like", "tap", selected = false, context = "@alice First", bounds = NormalizedRect(100, 400, 200, 500)),
            PickNode(2, "Like", "tap", selected = false, context = "@bob Second", bounds = NormalizedRect(100, 700, 200, 800)),
        )
        assertEquals(2, AgentRuntime.resolveNpuTap(RouterPick.Tap(2, "Like"), nodes)?.index)
        assertEquals(1, AgentRuntime.resolveNpuTap(RouterPick.Tap(-1, "Like"), nodes)?.index)
        assertEquals(1, AgentRuntime.resolveNpuTap(RouterPick.Tap(99, "Like"), nodes)?.index)
    }

    @Test fun visionSetOfMarksPromptAndIndexResolution() {
        val snapshot = UiSnapshot(
            "com.twitter.android", 1, "w",
            listOf(
                UiNode(viewId = "root", bounds = NormalizedRect(0, 0, 1000, 1000), clickable = true),
                UiNode(text = "Send", bounds = NormalizedRect(800, 900, 950, 980), clickable = true, selected = true),
                UiNode(text = "Like", bounds = NormalizedRect(100, 400, 200, 500), clickable = true, selected = false),
                UiNode(text = "Search", bounds = NormalizedRect(100, 50, 900, 150), editable = true),
                UiNode(text = "Password", bounds = NormalizedRect(100, 700, 500, 780), clickable = true, isPassword = true),
            ),
        )
        val marks = SetOfMarks.select(snapshot)
        assertEquals("full-screen container and password nodes are skipped", 3, marks.size)
        assertEquals(listOf("Search", "Like", "Send"), marks.map { SetOfMarks.labelOf(it) })
        val prompt = LiteRtVisionEngine.buildPrompt("Tap Send", "", snapshot, false)
        assertTrue(prompt.contains("index:"))
        assertTrue(prompt.contains("1: Search [edit] @500,100"))
        assertTrue(prompt.contains("2: Like [tap, selected=false] @150,450"))
        assertTrue(prompt.contains("3: Send [tap, selected=true] @875,940"))

        val byIndex = LiteRtVisionEngine.normalizeExtraction("""{"index":3,"target":"wrong","x":1,"y":1}""", prompt, marks)!!
        val tap = AgentActionParser.parse(byIndex) as AgentAction.Tap
        assertEquals("index resolves to the matching SoM node center X", 875, tap.x)
        assertEquals("index resolves to the matching SoM node center Y", 940, tap.y)
        assertTrue(byIndex.contains("\"label\":\"Send\""))

        val fallback = LiteRtVisionEngine.normalizeExtraction("""{"index":99,"x":321,"y":654,"target":"icon"}""", prompt, marks)!!
        val fallbackTap = AgentActionParser.parse(fallback) as AgentAction.Tap
        assertEquals(321, fallbackTap.x)
        assertEquals(654, fallbackTap.y)

        val labelled = LiteRtVisionEngine.normalizeExtraction("""{"index":2}""", prompt, marks)!!
        assertTrue(labelled.contains("\"label\":\"Like\""))
    }
}
