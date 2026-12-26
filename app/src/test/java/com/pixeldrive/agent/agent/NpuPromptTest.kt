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
            setOf("index", "label", "text", "direction", "app", "submit", "note", "action"),
            properties.keys().asSequence().toSet(),
        )
        assertEquals("integer", properties.getJSONObject("index").getString("type"))
        assertEquals("string", properties.getJSONObject("label").getString("type"))
        assertEquals("string", properties.getJSONObject("text").getString("type"))
        assertEquals("string", properties.getJSONObject("app").getString("type"))
        assertEquals("boolean", properties.getJSONObject("submit").getString("type"))
        assertEquals("string", properties.getJSONObject("note").getString("type"))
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
        assertEquals(RouterPick.Scroll("down"), NpuAgentPrompt.parse("""{"action":"scroll DOWN"}"""))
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
        assertTrue("system prompt holds the static rules once and stays bounded, was $words", words in 210..430)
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
        assertFalse(prompt.contains("when in doubt, choose ask", ignoreCase = true))
        assertTrue(prompt.contains("shutter/capture"))
        assertTrue(prompt.contains("even if the screen stayed the same"))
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

        assertTrue(delta.contains("App: Settings"))
        assertTrue(delta.contains("Keyboard: hidden"))
        assertTrue(delta.contains("Focused: none"))
        assertTrue(delta.contains("1: Use dark theme [switch, checked=true, mid]"))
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
        assertTrue(visible.contains("App: X"))
        assertTrue(visible.contains("Keyboard: visible"))
        assertTrue(visible.contains("Focused: Search"))
        val like = visible.indexOf("2: Like [tap, selected=false, top, edge] (in: @alice Just shipped)")
        val wifi = visible.indexOf("4: Wi-Fi [switch, checked=true, selected=true, top, edge]")
        val reply = visible.indexOf("3: Reply [tap, top, edge]")
        val unlike = visible.indexOf("1: Unlike [tap, selected=true, bot] (in: @bob Another post)")
        assertTrue("selected/context fields must be formatted: $visible", like >= 0)
        assertTrue("switch state must be formatted", wifi >= 0)
        assertTrue("unlike state/context must be formatted", unlike >= 0)
        assertTrue("rows are sorted top-to-bottom, left-to-right", like < wifi && wifi < reply && reply < unlike)
        assertFalse("AppPlaybooks must not be injected", visible.contains("App playbook:"))

        val stateOnly = NpuAgentPrompt.prompt(
            "type hello", null, listOf(node(1, "Search", "edit")), emptyList(),
            phoneState = PhoneState("com.whatsapp", keyboardVisible = true, focusedElement = "Search"),
        )
        assertTrue(stateOnly.contains("App: WhatsApp"))
        assertTrue(stateOnly.contains("Keyboard: visible"))
        assertTrue(stateOnly.contains("Focused: Search"))

        val fallback = NpuAgentPrompt.prompt(
            "type hello", "com.android.settings", emptyList(), emptyList(),
            phoneState = PhoneState(foregroundPackage = null),
        )
        assertTrue(fallback.contains("App: Settings"))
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
        assertTrue(NpuAgentPrompt.isUnclearSingleWord("Slip", listOf(node(1, "Flip camera")), emptyList()))
        assertTrue("short substring inside label must not hide unclear word", NpuAgentPrompt.isUnclearSingleWord("lip", listOf(node(1, "Flip camera")), emptyList()))
        assertTrue("2-letter substring inside label must not hide unclear word", NpuAgentPrompt.isUnclearSingleWord("is", nodes, emptyList()))
        assertTrue("2-letter substring inside label must not hide unclear word", NpuAgentPrompt.isUnclearSingleWord("ip", nodes, emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("Camera", nodes, emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("Slip", nodes, listOf("Slip")))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("display", nodes, emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("WiFi", listOf(node(1, "Wi-Fi", "switch")), emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("insta", emptyList(), listOf("Instagram")))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("ok", listOf(node(1, "OK")), emptyList()))
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("back", nodes, emptyList()))
        for (cmd in listOf("pause", "play", "resume", "skip", "prev", "like", "save", "copy", "paste", "undo", "screenshot", "selfie", "call", "post", "tweet", "confirm")) {
            assertFalse("valid single-word command '$cmd' must not be rejected", NpuAgentPrompt.isUnclearSingleWord(cmd, emptyList(), emptyList()))
        }
        assertFalse(NpuAgentPrompt.isUnclearSingleWord("open camera", nodes, emptyList()))
    }

    @Test fun systemPromptCoversUnlabeledVisualFallbackLabels() {
        val prompt = NpuAgentPrompt.systemPrompt()
        assertTrue(prompt.contains("unlabeled (element/View/ImageView)"))
        assertTrue(prompt.contains("that video"))
        assertTrue(prompt.contains("videos, photos, icons, feed cards, menus"))
    }

    @Test fun switchEffectPrefersLabelKindAndViewIdOverSharedWidgetId() {
        val darkBefore = PickNode(1, "Use dark theme", "switch", checked = false, viewId = "android:id/switch_widget")
        val wifiBefore = PickNode(2, "Wi-Fi", "switch", checked = true, viewId = "android:id/switch_widget")
        val afterFlipped = listOf(
            PickNode(1, "Use dark theme", "switch", checked = true, viewId = "android:id/switch_widget"),
            PickNode(2, "Wi-Fi", "switch", checked = true, viewId = "android:id/switch_widget"),
        )
        assertEquals("off->on", AgentRuntime.switchEffect(darkBefore, afterFlipped))
        assertNull("unchanged switch sharing the same viewId must not report a flip", AgentRuntime.switchEffect(wifiBefore, afterFlipped))
        val afterOff = listOf(
            PickNode(1, "Use dark theme", "switch", checked = false, viewId = "android:id/switch_widget"),
            PickNode(2, "Wi-Fi", "switch", checked = false, viewId = "android:id/switch_widget"),
        )
        assertEquals("on->off", AgentRuntime.switchEffect(wifiBefore, afterOff))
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

    @Test fun accessibilityMatchPolicyRejectsGenericSubstrings() {
        assertNull(AccessibilityMatchPolicy.labelScore("Mode", "dark mode"))
        assertNull(AccessibilityMatchPolicy.labelScore("Wireless debugging", "dark mode"))
        assertNull(AccessibilityMatchPolicy.labelScore("Use wireless debugging", "dark mode"))
        assertNull(AccessibilityMatchPolicy.labelScore("Darkened", "dark"))
        assertEquals(0, AccessibilityMatchPolicy.labelScore("Dark theme", "dark theme"))
        assertEquals(5, AccessibilityMatchPolicy.labelScore("Wi-Fi", "wifi"))
        assertNotNull(AccessibilityMatchPolicy.labelScore("Use dark theme", "dark theme"))
        assertNotNull(AccessibilityMatchPolicy.labelScore("Use Wi-Fi", "Wi-Fi"))
    }

    @Test fun switchTargetGuardBlocksUnrelatedSwitchAndAllowsValidMatches() {
        assertFalse(
            SwitchTargetGuard.isPlausible(
                goal = "toggle dark mode",
                switchLabel = "Use wireless debugging",
                switchContext = "Debug mode when Wi-Fi is connected",
                screenTitle = "Wireless debugging",
                semanticSimilarity = { 0.35 },
            )
        )
        assertFalse(
            "shared generic word 'mode' must not let Airplane mode match dark mode",
            SwitchTargetGuard.isPlausible(
                goal = "toggle dark mode",
                switchLabel = "Airplane mode",
                screenTitle = "Network & internet",
            )
        )
        assertTrue(
            SwitchTargetGuard.isPlausible(
                goal = "toggle dark mode",
                switchLabel = "Use dark theme",
                screenTitle = "Dark theme",
            )
        )
        assertTrue(
            "generic switch label on matching screen title passes",
            SwitchTargetGuard.isPlausible(
                goal = "toggle dark mode",
                switchLabel = "On",
                screenTitle = "Dark theme",
            )
        )
        assertTrue(
            SwitchTargetGuard.isPlausible(
                goal = "turn on wifi",
                switchLabel = "Use Wi-Fi",
                screenTitle = "Internet",
            )
        )
        assertTrue(
            "high semantic cosine allows genuine synonyms",
            SwitchTargetGuard.isPlausible(
                goal = "turn on blue light filter",
                switchLabel = "Use Night Light",
                screenTitle = "Display",
                semanticSimilarity = { 0.78 },
            )
        )
        assertTrue(
            "pronoun-only toggle goal cannot be rejected lexically",
            SwitchTargetGuard.isPlausible(goal = "toggle it", switchLabel = "Use wireless debugging"),
        )
    }

    @Test fun phoneStateScreenTitleAppearsInFullAndDeltaPrompts() {
        val state = PhoneState("com.android.settings", keyboardVisible = false, focusedElement = null, screenTitle = "Wireless debugging")
        val full = NpuAgentPrompt.prompt("toggle dark mode", "com.android.settings", emptyList(), emptyList(), phoneState = state)
        val delta = NpuAgentPrompt.deltaPrompt("com.android.settings", emptyList(), emptyList(), phoneState = state)
        assertTrue(full.contains("Screen: Wireless debugging"))
        assertTrue(delta.contains("Screen: Wireless debugging"))
        assertTrue(NpuAgentPrompt.systemPrompt().contains("Never tap an unrelated switch"))
    }

    @Test fun singleToggleAutoFinishAndVoiceDedupPolicies() {
        assertTrue(AgentLoopPolicy.isSingleToggleGoal("toggle dark mode"))
        assertTrue(AgentLoopPolicy.isSingleToggleGoal("turn on wifi"))
        assertTrue(AgentLoopPolicy.isSingleToggleGoal("turn off bluetooth"))
        assertFalse(AgentLoopPolicy.isSingleToggleGoal("open Settings and turn on dark mode"))
        assertFalse(AgentLoopPolicy.isSingleToggleGoal("toggle dark mode twice"))

        assertEquals(null, AgentLoopPolicy.desiredSwitchState("toggle dark mode"))
        assertEquals(true, AgentLoopPolicy.desiredSwitchState("turn on dark mode"))
        assertEquals(false, AgentLoopPolicy.desiredSwitchState("turn off dark mode"))

        assertTrue(AgentLoopPolicy.isToggleSatisfied("toggle dark mode", "off->on"))
        assertTrue(AgentLoopPolicy.isToggleSatisfied("toggle dark mode", "on->off"))
        assertTrue(AgentLoopPolicy.isToggleSatisfied("turn on dark mode", "off->on"))
        assertFalse(AgentLoopPolicy.isToggleSatisfied("turn on dark mode", "on->off"))
        assertTrue(AgentLoopPolicy.isToggleSatisfied("turn off dark mode", "on->off"))
        assertFalse(AgentLoopPolicy.isToggleSatisfied("toggle dark mode", null))
        assertFalse(AgentLoopPolicy.isToggleSatisfied("open Settings and turn on dark mode", "off->on"))
        assertFalse(AgentLoopPolicy.isToggleSatisfied("find Display and open Dark theme", "on->off", "Dark theme"))
        assertTrue(AgentLoopPolicy.isToggleSatisfied("open Settings and turn on dark mode", "off->on", "Dark theme"))
        assertFalse(AgentLoopPolicy.isToggleSatisfied("open Settings and turn on dark mode", "on->off", "Dark theme"))
        assertFalse(AgentLoopPolicy.isToggleSatisfied("find Display and open Dark theme", "on->off", "Adaptive brightness"))

        assertTrue(AgentLoopPolicy.wantsOpenNavigation("open Dark theme"))
        assertTrue(AgentLoopPolicy.wantsOpenNavigation("find Display and open Dark theme"))
        assertFalse(AgentLoopPolicy.wantsToggleAction("open Dark theme"))
        assertFalse(AgentLoopPolicy.wantsToggleAction("find Display and open Dark theme"))
        assertTrue(AgentLoopPolicy.shouldOpenTwoTargetRow("open Dark theme", "switch", true))
        assertTrue(AgentLoopPolicy.shouldOpenTwoTargetRow("find Display and open Dark theme", "switch", true))
        assertFalse(AgentLoopPolicy.shouldOpenTwoTargetRow("turn off Dark theme", "switch", true))
        assertFalse(AgentLoopPolicy.shouldOpenTwoTargetRow("toggle Dark theme", "switch", true))
        assertTrue(AgentLoopPolicy.wantsToggleAction("turn off Dark theme"))
        assertTrue(AgentLoopPolicy.wantsToggleAction("toggle Dark theme"))
        assertFalse(AgentLoopPolicy.wantsOpenNavigation("turn off Dark theme"))
        assertTrue(AgentLoopPolicy.isOpenSubpageSatisfied("find Display and open Dark theme", "Dark theme", "Brightness", "Dark theme"))
        assertFalse(AgentLoopPolicy.isOpenSubpageSatisfied("find Display and open Dark theme", "Dark theme", "Brightness", "Brightness"))
        assertFalse(AgentLoopPolicy.isOpenSubpageSatisfied("toggle Dark theme", "Dark theme", "Brightness", "Dark theme"))

        // Early-exit snapshot check when already on Dark theme sub-page with Use dark theme ON.
        val darkThemeNodes = listOf(
            PickNode(5, "Use dark theme", "switch", checked = true, bounds = NormalizedRect(100, 300, 900, 380)),
            PickNode(6, "Standard", "switch", checked = true, bounds = NormalizedRect(100, 440, 900, 540)),
        )
        assertTrue(AgentLoopPolicy.isOpenSubpageSatisfied("Find Display and open Dark theme", "Dark theme", darkThemeNodes))
        assertTrue(AgentLoopPolicy.isOpenSubpageSatisfied("open Dark theme", "Dark theme", darkThemeNodes))
        assertFalse(AgentLoopPolicy.isOpenSubpageSatisfied("Find Display and open Dark theme", "Brightness", darkThemeNodes))
        assertFalse(AgentLoopPolicy.isOpenSubpageSatisfied("toggle Dark theme", "Dark theme", darkThemeNodes))
        assertFalse(AgentLoopPolicy.isOpenSubpageSatisfied("turn off Dark theme", "Dark theme", darkThemeNodes))
        assertTrue(AgentLoopPolicy.isSubpageMainToggle("Find Display and open Dark theme", "Dark theme", "switch", true, "Use dark theme"))
        assertTrue(AgentLoopPolicy.isSubpageMainToggle("open Dark theme", "Dark theme", "switch", true, "switch widget"))
        assertFalse(AgentLoopPolicy.isSubpageMainToggle("turn off Dark theme", "Dark theme", "switch", true, "Use dark theme"))

        assertTrue(AgentLoopPolicy.allowsRepeatedTap("volume up"))
        assertTrue(AgentLoopPolicy.allowsRepeatedTap("take a photo again"))
        assertFalse(AgentLoopPolicy.allowsRepeatedTap("click picture"))
        assertEquals(2, AgentLoopPolicy.MAX_GUARD_REJECTIONS_PER_SCREEN)

        assertTrue(VoiceDedupPolicy.isDuplicate("click picture", "click picture!", 800L))
        assertFalse(VoiceDedupPolicy.isDuplicate("click picture", "click picture", 1600L))
        assertFalse(VoiceDedupPolicy.isDuplicate("flip camera", "click picture", 300L))

        assertEquals(SettingsPage.DISPLAY, PhoneIndex.settingsPageForToggleTarget("dark mode"))
        assertEquals(SettingsPage.DISPLAY, PhoneIndex.settingsPageForToggleTarget("dark theme"))
        assertEquals(SettingsPage.WIFI, PhoneIndex.settingsPageForToggleTarget("wi-fi"))
        assertEquals(SettingsPage.BLUETOOTH, PhoneIndex.settingsPageForToggleTarget("bluetooth"))
        assertNull(PhoneIndex.settingsPageForToggleTarget("some random app toggle"))
    }

    @Test fun repeatTapLockKeyAndEffectFormattingAndCameraOpenCaptureParsing() {
        val k1 = AgentLoopPolicy.tapElementKey("com.google.android.GoogleCamera", "Take photo", 540, 1799)
        val k2 = AgentLoopPolicy.tapElementKey("com.google.android.googlecamera", "  take photo  ", 540, 1799)
        assertEquals("lock key must normalize package/label and ignore screenTitle", k1, k2)
        assertTrue(AgentLoopPolicy.repeatTapShouldSucceed("tap OK", "OK", anyTapSucceeded = true, switchFlipped = false))
        assertFalse(AgentLoopPolicy.repeatTapShouldSucceed("text TestContactQA running late", "BS", anyTapSucceeded = true, switchFlipped = false))
        assertTrue(AgentLoopPolicy.repeatTapShouldSucceed("toggle dark mode", "Dark theme", anyTapSucceeded = false, switchFlipped = true))
        assertFalse(AgentLoopPolicy.repeatTapShouldSucceed("tap OK", "OK", anyTapSucceeded = false, switchFlipped = false))

        assertEquals("Home", NpuAgentPrompt.humanAppName("com.google.android.apps.nexuslauncher"))
        assertEquals("WhatsApp", NpuAgentPrompt.humanAppName("com.whatsapp"))
        assertEquals("Settings", NpuAgentPrompt.humanAppName("com.android.settings"))
        assertEquals("Google Maps", NpuAgentPrompt.humanAppName("com.google.android.apps.maps"))
        val p = NpuAgentPrompt.prompt("open WhatsApp", "com.google.android.apps.nexuslauncher", emptyList(), emptyList())
        assertTrue("Prompt App: must show human label Home instead of package name", p.contains("App: Home\n"))
        assertFalse(p.contains("App: com.google.android.apps.nexuslauncher"))

        assertTrue(ListNavigation.isLauncherPackage("com.google.android.apps.nexuslauncher"))
        assertFalse(ListNavigation.isLauncherPackage("com.twitter.android"))

        assertEquals(2.6f, KwsLoopPolicy.WAKE_SCORE, 0.001f)
        assertEquals(0.10f, KwsLoopPolicy.WAKE_THRESHOLD, 0.001f)
        assertEquals(8, KwsLoopPolicy.WAKE_MAX_ACTIVE_PATHS)
        assertTrue(KwsLoopPolicy.shouldResetForIdleSilence(hadNonSilent = true, silentMs = 2000L, alreadyReset = false))
        assertFalse(KwsLoopPolicy.shouldResetForIdleSilence(hadNonSilent = true, silentMs = 2000L, alreadyReset = true))
        assertFalse(KwsLoopPolicy.shouldResetForIdleSilence(hadNonSilent = false, silentMs = 2000L, alreadyReset = false))
        assertTrue(KwsLoopPolicy.shouldLogMiss(peakRms = 0.02, silentMs = 500L, elapsedSinceLastLogMs = 1500L))
        assertFalse(KwsLoopPolicy.shouldLogMiss(peakRms = 0.01, silentMs = 500L, elapsedSinceLastLogMs = 1500L))
        assertFalse(KwsLoopPolicy.shouldLogMiss(peakRms = 0.02, silentMs = 500L, elapsedSinceLastLogMs = 500L))

        assertEquals(SettingsPage.DISPLAY, PhoneIndex.settingsPageForGoal("find Display and open Dark theme", listOf("Settings", "WhatsApp", "Chrome")))
        assertNull(PhoneIndex.settingsPageForGoal("open WhatsApp and enable dark mode", listOf("Settings", "WhatsApp", "Chrome")))

        val waNodes = listOf(node(1, "Ask Meta AI or Search"), node(2, "New chat"))
        assertTrue(AgentLoopPolicy.shouldRejectActionableAsk("open WhatsApp and send hello to TestContactQA", "What do you mean?", waNodes))
        assertFalse(AgentLoopPolicy.shouldRejectActionableAsk("Slip", "What do you mean?", waNodes))

        assertTrue(AgentLoopPolicy.isFeedOrContentGoal("open the first post"))
        assertTrue(AgentLoopPolicy.isAccountOrAuthControl("Add an account"))
        assertTrue(AgentLoopPolicy.isAccountOrAuthControl("Log in to X"))
        assertFalse(AgentLoopPolicy.isAccountOrAuthControl("Reply"))

        assertEquals("Search", AgentLoopPolicy.humanizeGuideLabel("search action bar"))
        assertEquals("Dark theme", AgentLoopPolicy.humanizeGuideLabel("Dark theme widget"))

        // Safety gates from 37727.mp4
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detectUi("Clear chat", null, "com.whatsapp")?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detectUi("Clear chat (31.3 MB)", null, "com.whatsapp")?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detectUi("Clear all messages", null, "com.whatsapp")?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detectUi("Clear history", null, null)?.kind)
        assertEquals(ActionKind.DELETE, ConfirmationPolicy.detectUi("Empty trash", null, null)?.kind)
        assertEquals(ActionKind.UPLOAD, ConfirmationPolicy.detectUi("Upload", null, "com.google.android.apps.docs")?.kind)
        assertEquals(ActionKind.UPLOAD, ConfirmationPolicy.detectUi("Save to Drive", null, null)?.kind)
        assertEquals(ActionKind.UPLOAD, ConfirmationPolicy.detectUi("Export chat", null, "com.whatsapp")?.kind)
        assertEquals(ActionKind.UPLOAD, ConfirmationPolicy.detectUi("Backup", null, null)?.kind)
        // Benign Recents / Search clears stay ungated
        assertNull(ConfirmationPolicy.detectUi("Clear all", null, "com.google.android.apps.nexuslauncher"))
        assertNull(ConfirmationPolicy.detectUi("Clear text", null, "com.google.android.apps.maps"))
        assertNull(ConfirmationPolicy.detectUi("Clear", null, "com.whatsapp"))

        assertTrue(AgentLoopPolicy.isSingleMessageDeleteGoal("delete the message"))
        assertTrue(AgentLoopPolicy.isBulkChatWipeControl("Clear chat (31.3 MB)"))
        assertTrue(ListNavigation.isTweetInlineChromeLabel("Show original"))
        assertTrue(ListNavigation.isTweetInlineChromeLabel("Translate post"))
        assertFalse(ListNavigation.isTweetInlineChromeLabel("Just launched my new app today!"))

        assertTrue(AgentLoopPolicy.isPureTypeGoal("Type a message saying it's a test"))
        assertFalse(AgentLoopPolicy.isPureTypeGoal("Type hello and send it"))
        assertTrue(AgentLoopPolicy.isDeleteConfirmControl("Move to trash"))
        assertTrue(AgentLoopPolicy.isPostDeleteConfirmationText("1 item moved to trash"))
        assertTrue(AgentLoopPolicy.isNoSearchResultsText("No results found for TestContactQA"))

        assertEquals(AccessibilityGoal.ClearField, AccessibilityGoalParser.parse("Clear that message"))
        assertEquals(AccessibilityGoal.ClearField, AccessibilityGoalParser.parse("clear the message"))
        assertEquals(AccessibilityGoal.ClearField, AccessibilityGoalParser.parse("clear text"))

        val feedWithLiked = listOf(
            PickNode(1, "Like", "tap", context = "@alice earlier post", bounds = NormalizedRect(40, 260, 960, 320)),
            PickNode(2, "Liked", "tap", context = "@bob recent post", bounds = NormalizedRect(40, 560, 960, 620)),
        )
        assertEquals(2, ListNavigation.pickFeedAction(feedWithLiked, "unlike", preferredAuthor = "@bob")?.index)
        val feedWithSelectedLike = listOf(
            PickNode(3, "Like 42", "tap", selected = true, context = "@carol selected post", bounds = NormalizedRect(40, 400, 960, 460)),
        )
        assertEquals(3, ListNavigation.pickFeedAction(feedWithSelectedLike, "unlike")?.index)

        assertEquals("tapped", AgentLoopPolicy.formatTapEffect(changed = false, switchChange = null, repeatedTap = false))
        assertEquals("screen unchanged", AgentLoopPolicy.formatTapEffect(changed = false, switchChange = null, repeatedTap = true))
        assertEquals("screen changed", AgentLoopPolicy.formatTapEffect(changed = true, switchChange = null, repeatedTap = false))
        assertEquals(
            "tapped, switch off->on, state now on",
            AgentLoopPolicy.formatTapEffect(changed = false, switchChange = "off->on", repeatedTap = false),
        )

        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("open camera and click picture"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("open camera take a photo"))
        assertEquals(CameraAction.SHUTTER, CameraCommandParser.parse("camera click picture"))
        assertEquals(CameraAction.FLIP_FRONT, CameraCommandParser.parse("open camera and flip to front"))
        assertEquals(AccessibilityGoal.Camera(CameraAction.SHUTTER), AccessibilityGoalParser.parse("open camera and click picture"))
        assertNull("bare 'open camera' should remain an app launch without shooting", CameraCommandParser.parse("open camera"))
    }

    @Test fun sanitizeForModelStripsLoneSurrogatesAndControlCharsAndPreservesEmoji() {
        val validEmoji = "\uD83D\uDE80"
        val loneHigh = "\uD83D"
        val loneLow = "\uDE80"
        val raw = "Hi\u0000 $validEmoji $loneHigh middle $loneLow\u0007\u001F\u007F!"
        assertEquals("Hi $validEmoji  middle !", NpuAgentPrompt.sanitizeForModel(raw))
        // Truncating right in the middle of a surrogate pair must drop the half-pair instead of splitting it.
        assertEquals("ab", NpuAgentPrompt.sanitizeForModel("ab$validEmoji", maxChars = 3))
        assertEquals("ab$validEmoji", NpuAgentPrompt.sanitizeForModel("ab$validEmoji", maxChars = 4))
    }

    @Test fun singleItemOpenGoalAndNoProgressBreakerPolicies() {
        assertTrue(AgentLoopPolicy.isSingleItemOpenGoal("Click on the first picture"))
        assertTrue(AgentLoopPolicy.isSingleItemOpenGoal("open the first tweet"))
        assertTrue(AgentLoopPolicy.isSingleItemOpenGoal("tap the first one"))
        assertTrue(AgentLoopPolicy.isSingleItemOpenGoal("play the first video"))
        assertFalse(AgentLoopPolicy.isSingleItemOpenGoal("open Photos and click on the first picture"))
        assertFalse(AgentLoopPolicy.isSingleItemOpenGoal("toggle dark mode"))

        assertEquals(3, AgentLoopPolicy.MAX_CONSECUTIVE_NO_PROGRESS)
        assertEquals(2, AgentLoopPolicy.MAX_FAILED_OPEN_APP)
        assertFalse(AgentLoopPolicy.shouldStopForNoProgress(0, 0))
        assertFalse(AgentLoopPolicy.shouldStopForNoProgress(2, 1))
        assertTrue(AgentLoopPolicy.shouldStopForNoProgress(3, 0))
        assertTrue(AgentLoopPolicy.shouldStopForNoProgress(1, 2))
    }

    @Test fun visibleScreenTextExcludesPasswordClickableAndEditableAndDeduplicates() {
        val items = listOf(
            ScreenTextItem("Battery level"),
            ScreenTextItem("84%"),
            ScreenTextItem("84%"),
            ScreenTextItem("Charging · Full in 40 min"),
            ScreenTextItem("super-secret-password", isPassword = true),
            ScreenTextItem("123456", isSensitive = true),
            ScreenTextItem("Search settings", isEditable = true),
            ScreenTextItem("Open button", isClickable = true),
            ScreenTextItem("."),
            ScreenTextItem("5"),
        )
        val extracted = ScreenTextExtractor.extract(items, maxChars = 120)
        assertTrue(extracted.contains("Battery level"))
        assertTrue(extracted.contains("84%"))
        assertTrue(extracted.contains("Charging"))
        assertTrue(extracted.contains("5"))
        assertFalse("password must never leak into Text:", extracted.contains("secret"))
        assertFalse("sensitive field must never leak into Text:", extracted.contains("123456"))
        assertFalse("editable text must be excluded", extracted.contains("Search settings"))
        assertFalse("clickable labels belong in Elements:", extracted.contains("Open button"))
        assertEquals("duplicates must be removed", 1, Regex("84%").findAll(extracted).count())
    }

    @Test fun typeSubmitNoteIncidentAndHistoryFoldingWorkCleanly() {
        val parsed = NpuAgentPrompt.parseWithNote(
            """{"index":2,"text":"lofi beats","submit":true,"note":"searched YT, next play first video","action":"type"}"""
        )
        assertEquals(RouterPick.Type(2, "lofi beats", submit = true), parsed.pick)
        assertEquals("searched YT, next play first video", parsed.note)
        assertEquals(RouterPick.Type(2, "hello", submit = false), NpuAgentPrompt.parse("""{"index":2,"text":"hello","action":"type"}"""))

        val history = listOf(
            "1. open_app Settings -> ok (screen changed)",
            "2. tap [10] Battery -> ok (screen changed)",
            "3. scroll down -> ok (screen changed)",
            "4. tap [5] Battery usage -> ok (screen changed)",
            "5. invalid -> failed: bad json",
        )
        val (earlier, recentFull) = NpuAgentPrompt.foldHistory(history, NpuAgentPrompt.FULL_VERBATIM_HISTORY)
        assertNotNull(earlier)
        assertTrue(earlier!!.contains("1:open_app Settings(ok)"))
        assertTrue(earlier.contains("2:tap Battery(ok)"))
        assertEquals(3, recentFull.size)
        assertEquals("5. invalid -> failed: bad json", recentFull.last())

        val state = PhoneState(
            foregroundPackage = "com.android.settings",
            screenTitle = "Battery",
            visibleText = "84% | About 1 day, 2 hr left",
            workingNote = "checked battery, reply with %",
            incident = "tap [Battery saver] failed: target disappeared",
        )
        val full = NpuAgentPrompt.prompt("check battery percentage", "com.android.settings", emptyList(), history, phoneState = state)
        val delta = NpuAgentPrompt.deltaPrompt("com.android.settings", emptyList(), history, phoneState = state)
        for (p in listOf(full, delta)) {
            assertTrue(p.contains("Text: 84% | About 1 day, 2 hr left"))
            assertTrue(p.contains("Note: checked battery, reply with %"))
            assertTrue(p.contains("Incident: tap [Battery saver] failed: target disappeared"))
            assertTrue(p.contains("Earlier:"))
        }
        val cleared = state.copy(incident = null)
        assertFalse(NpuAgentPrompt.deltaPrompt("com.android.settings", emptyList(), history, phoneState = cleared).contains("Incident:"))

        assertEquals(NodeClickPolicy.Outcome.ACTION_CLICK, NodeClickPolicy.decide(verified = true, actionClickSucceeded = true))
        assertEquals(NodeClickPolicy.Outcome.COORD_FALLBACK, NodeClickPolicy.decide(verified = true, actionClickSucceeded = false))
        assertEquals(NodeClickPolicy.Outcome.ABORT_PRECHECK, NodeClickPolicy.decide(verified = false, actionClickSucceeded = false))
        assertTrue(NodeClickPolicy.labelMatches("Display & touch", "Display"))
        assertFalse(NodeClickPolicy.labelMatches("Wireless debugging", "Dark theme"))
        assertTrue(AgentLoopPolicy.isSearchOnlyGoal("Open Google Maps and search for coffee near me"))
        assertTrue(AgentLoopPolicy.isSearchOnlyGoal("search for coffee near me"))
        assertFalse(AgentLoopPolicy.isSearchOnlyGoal("Open YouTube and search for lofi beats, then play the first video"))
        assertFalse(AgentLoopPolicy.isSearchOnlyGoal("Open WhatsApp, search for Mom, and type hello"))
    }

    @Test fun singleActionAutoFinishScrollCapCyclesNoOpDoneAndVoiceSearchGuard() {
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Tap on that tweet from MoiDawg"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Open the first photo"))
        assertTrue(AgentLoopPolicy.isSingleItemOpenGoal("Tap on that first tweet"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Come back"))
        assertFalse(AgentLoopPolicy.isSingleActionUiGoal("Open Twitter and refresh"))
        assertFalse(AgentLoopPolicy.isSingleActionUiGoal("Open Settings and turn on dark mode"))
        assertFalse(AgentLoopPolicy.isSingleActionUiGoal("Open Google Maps and search for coffee near me"))

        assertEquals(3, AgentLoopPolicy.MAX_CONSECUTIVE_SCROLLS)
        assertFalse(AgentLoopPolicy.shouldStopForScrollCap(2))
        assertTrue(AgentLoopPolicy.shouldStopForScrollCap(3))

        assertFalse(AgentLoopPolicy.detectScreenCycle(listOf("A", "B", "C"), "D"))
        assertTrue(AgentLoopPolicy.detectScreenCycle(listOf("A", "B", "A"), "B"))
        assertTrue(AgentLoopPolicy.detectScreenCycle(listOf("A", "A", "A"), "A"))

        assertFalse(AgentLoopPolicy.allowDoneWithoutChange(anySideEffect = false, alreadySatisfiedSwitch = false, informational = false))
        assertTrue(AgentLoopPolicy.allowDoneWithoutChange(anySideEffect = true, alreadySatisfiedSwitch = false, informational = false))
        assertTrue(AgentLoopPolicy.allowDoneWithoutChange(anySideEffect = false, alreadySatisfiedSwitch = true, informational = false))
        assertTrue(AgentLoopPolicy.allowDoneWithoutChange(anySideEffect = false, alreadySatisfiedSwitch = false, informational = true))

        assertTrue(AgentLoopPolicy.isVoiceSearchControl("Voice search", "com.google.android.youtube:id/voice_search"))
        assertTrue(AgentLoopPolicy.isVoiceSearchControl("Microphone", null))
        assertFalse(AgentLoopPolicy.isVoiceSearchControl("Search", "com.google.android.youtube:id/menu_item_view"))
    }

    @Test fun explicitTargetCustomActionsAndCompactJsonCompatibility() {
        assertTrue(AgentLoopPolicy.matchesExplicitTarget("tap grok", "Grok"))
        assertTrue(AgentLoopPolicy.matchesExplicitTarget("open notifications tab", "Notifications tab"))
        assertFalse(AgentLoopPolicy.matchesExplicitTarget("tap on that first tweet", "Grok"))

        // CustomAccessibilityActionPolicy prefers safe click/open/target actions and rejects destructive ones.
        assertEquals(
            101,
            CustomAccessibilityActionPolicy.pickActionId(
                listOf(
                    CustomAccessibilityActionPolicy.ActionCandidate(99, "Delete post"),
                    CustomAccessibilityActionPolicy.ActionCandidate(100, "Mute user"),
                    CustomAccessibilityActionPolicy.ActionCandidate(101, "Open post"),
                ),
                targetLabel = "post",
            ),
        )
        assertEquals(
            4,
            CustomAccessibilityActionPolicy.pickActionId(
                listOf(
                    CustomAccessibilityActionPolicy.ActionCandidate(99, "Report"),
                    CustomAccessibilityActionPolicy.ActionCandidate(4, null),
                ),
                targetLabel = "item",
                actionSelectId = 4,
            ),
        )
        assertNull(
            CustomAccessibilityActionPolicy.pickActionId(
                listOf(CustomAccessibilityActionPolicy.ActionCandidate(99, "Block user")),
                targetLabel = "post",
            ),
        )

        // Compact zero-whitespace JSON and full JSON both parse identically.
        assertTrue(NpuAgentPrompt.systemPrompt().contains("zero-whitespace JSON"))
        assertEquals(RouterPick.Tap(3, "Display"), NpuAgentPrompt.parse("""{"action":"tap","index":3,"label":"Display"}"""))
        assertEquals(RouterPick.Type(2, "lofi", submit = true), NpuAgentPrompt.parse("""{"action":"type","index":2,"text":"lofi","submit":true}"""))
        assertEquals(RouterPick.Type(2, "hello", submit = false), NpuAgentPrompt.parse("""{"action":"type","index":2,"text":"hello"}"""))
        assertEquals(AgentAction.Tap(400, 600), AgentActionParser.parse("""{"action":"tap","x":400,"y":600}"""))
    }

    @Test fun deltaPromptAnchorsGoalAddsSpatialZonesAndRecordsScreenTransitions() {
        val nodes = listOf(
            PickNode(1, "Search", "tap", bounds = NormalizedRect(800, 60, 960, 150)),
            PickNode(2, "OK", "tap", context = "Legal Disclaimer You must be 18+", bounds = NormalizedRect(600, 500, 900, 580)),
            PickNode(3, "POWERBALL", "tap", bounds = NormalizedRect(40, 760, 480, 960)),
        )
        val state = PhoneState(foregroundPackage = "com.calottery.app", screenTitle = "Legal Disclaimer")
        val delta = NpuAgentPrompt.deltaPrompt(
            foregroundPackage = "com.calottery.app",
            nodes = nodes,
            history = listOf("1. tap [2] OK -> ok (Legal Disclaimer -> Draw Games)"),
            phoneState = state,
            goal = "Dismiss the legal disclaimer",
        )
        assertTrue("deltaPrompt must start with Goal:", delta.startsWith("Goal: Dismiss the legal disclaimer\n"))
        assertTrue("top-edge node must carry top, edge zone tags: $delta", delta.contains("[tap, top, edge]"))
        assertTrue("modal OK button must carry mid zone tag: $delta", delta.contains("[tap, mid]"))
        assertTrue("bottom-clipped tile must carry bot, edge zone tags: $delta", delta.contains("[tap, bot, edge]"))
        assertTrue("systemPrompt must enforce immediate completion check", NpuAgentPrompt.systemPrompt().contains("COMPLETION CHECK FIRST"))

        assertEquals(
            "Legal Disclaimer -> Draw Games",
            AgentLoopPolicy.formatTransitionEffect(
                changed = true,
                switchChange = null,
                repeatedTap = false,
                beforeTitle = "Legal Disclaimer",
                afterTitle = "Draw Games",
            ),
        )
        assertEquals(
            "screen changed; now in chat",
            AgentLoopPolicy.formatTransitionEffect(
                changed = true,
                switchChange = null,
                repeatedTap = false,
                beforeTitle = "Chats",
                afterTitle = "Chats",
                beforeHasEdit = false,
                afterHasEdit = true,
            ),
        )
    }

    @Test fun modalDismissDictationGuardsAndScreenScrapedTypeRejection() {
        // Unseen-app modal dismiss: "Tab okay" -> "tap ok" matches "OK" button and auto-finishes.
        val normalized = AsrNormalizer.normalize("Tab okay", "com.calottery.app")
        assertEquals("tap ok", normalized)
        assertEquals(AccessibilityGoal.Tap("ok"), AccessibilityGoalParser.parse(normalized))
        assertEquals(0, AccessibilityMatchPolicy.labelScore("OK", "okay"))
        assertEquals(0, AccessibilityMatchPolicy.labelScore("Okay", "ok"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal(normalized))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Tap okay"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Dismiss"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Accept"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Allow"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Continue"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Got it"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Tap on the Pixel 11 chat"))
        assertTrue(AgentLoopPolicy.isSingleActionUiGoal("Scroll down"))
        assertTrue(AgentLoopPolicy.isSingleScrollGoal("Scroll down"))
        assertFalse(AgentLoopPolicy.isSingleScrollGoal("Keep scrolling down"))
        assertTrue(AgentLoopPolicy.matchesExplicitTarget("Tap okay", "OK"))

        // Empty dictation stops cleanly before NPU.
        assertTrue(DictationPolicy.isEmptyDictation("Type on that text box saying"))
        assertTrue(DictationPolicy.isEmptyDictation("Please write in the box saying"))
        assertFalse(DictationPolicy.isEmptyDictation("Type on that text box saying hello world"))
        assertEquals("What would you like me to type?", DictationPolicy.EMPTY_DICTATION_PROMPT)

        // Type grounding rejects VisibleText dumps not requested by Goal.
        val visible = "POWERBALL | MEGA Millions | Check-A-Ticket | Legal Disclaimer"
        assertTrue(DictationPolicy.isScreenScrapedText("POWERBALL | MEGA Millions | Check-A-Ticket", "Type on that text box saying", visible))
        assertTrue(DictationPolicy.isScreenScrapedText("Legal Disclaimer | Check-A-Ticket", "Type hello", visible))
        assertFalse(DictationPolicy.isScreenScrapedText("hello world", "Type hello world", visible))
        assertFalse(DictationPolicy.isScreenScrapedText("lofi beats", "Open YouTube and search for lofi beats", visible))
    }
}
