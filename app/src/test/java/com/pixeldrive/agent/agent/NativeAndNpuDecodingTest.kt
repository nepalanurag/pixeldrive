package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import com.pixeldrive.agent.nativecore.NativeCore
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NativeAndNpuDecodingTest {
    private fun node(
        index: Int,
        label: String,
        kind: String = "tap",
        context: String? = null,
        top: Int = 200,
        bottom: Int = 300,
        left: Int = 40,
        right: Int = 960,
        checked: Boolean? = null,
        zone: String? = null,
    ) = PickNode(
        index = index,
        label = label,
        kind = kind,
        checked = checked,
        context = context,
        bounds = NormalizedRect(left, top, right, bottom),
        zone = zone,
    )

    @Test fun dynamicSchemaConstrainsActionsAndExactIndices() {
        val nodes = listOf(
            node(9, "Battery"),
            node(2, "Display & touch"),
            node(5, "Search", kind = "edit"),
        )
        val json = JSONObject(NpuAgentPrompt.schemaJson(nodes, hasEditable = true, canLook = true))
        val props = json.getJSONObject("properties")
        val actions = props.getJSONObject("action").getJSONArray("enum")
        val actionSet = (0 until actions.length()).map { actions.getString(it) }.toSet()
        assertTrue(actionSet.containsAll(setOf("tap", "type", "scroll", "open_app", "back", "home", "look", "done", "ask", "answer")))
        val indexEnum = props.getJSONObject("index").getJSONArray("enum")
        assertEquals(listOf(2, 5, 9), (0 until indexEnum.length()).map { indexEnum.getInt(it) })

        // No editable field + look cap reached => omit "type" and "look".
        val noEditNoLook = JSONObject(NpuAgentPrompt.schemaJson(listOf(node(4, "OK")), hasEditable = false, canLook = false))
        val props2 = noEditNoLook.getJSONObject("properties")
        val actions2 = (0 until props2.getJSONObject("action").getJSONArray("enum").length())
            .map { props2.getJSONObject("action").getJSONArray("enum").getString(it) }.toSet()
        assertTrue("tap" in actions2)
        assertFalse("type must be omitted without editable fields", "type" in actions2)
        assertFalse("look must be omitted when vision unavailable or capped", "look" in actions2)
        assertEquals(listOf(4), listOf(props2.getJSONObject("index").getJSONArray("enum").getInt(0)))

        // Empty nodes => omit "tap" and "index".
        val emptyJson = JSONObject(NpuAgentPrompt.schemaJson(emptyList(), hasEditable = false, canLook = true))
        val emptyProps = emptyJson.getJSONObject("properties")
        val emptyActions = (0 until emptyProps.getJSONObject("action").getJSONArray("enum").length())
            .map { emptyProps.getJSONObject("action").getJSONArray("enum").getString(it) }.toSet()
        assertFalse("tap" in emptyActions)
        assertFalse("type" in emptyActions)
        assertTrue("look" in emptyActions)
        assertFalse(emptyProps.has("index"))
        assertNotNull(NpuAgentPrompt.responseFormat(nodes, hasEditable = true, canLook = true))
    }

    @Test fun standbyConversationSlotClaimReplaceMismatchAndClearLifecycle() {
        val slot = StandbyConversationSlot<String>()
        assertFalse(slot.isReady)
        assertEquals(null to null, slot.claim("m1", "sys1"))

        assertNull(slot.store("m1", "sys1", "conv-A"))
        assertTrue(slot.isReady)
        assertTrue(slot.matches("m1", "sys1"))
        assertFalse(slot.matches("m2", "sys1"))

        // Replacing returns displaced conversation for closing.
        assertEquals("conv-A", slot.store("m1", "sys1", "conv-B"))
        val (claimed, stale) = slot.claim("m1", "sys1")
        assertEquals("conv-B", claimed)
        assertNull(stale)
        assertEquals(1, slot.hitCount)
        assertFalse(slot.isReady)

        // Mismatch claim drops stale conversation and returns it to close.
        slot.store("m1", "sys1", "conv-C")
        val (miss, dropped) = slot.claim("m1", "sys-changed")
        assertNull(miss)
        assertEquals("conv-C", dropped)
        assertFalse(slot.isReady)

        slot.store("m1", "sys1", "conv-D")
        assertEquals("conv-D", slot.clear())
        assertFalse(slot.isReady)
    }

    @Test fun nativeCoreFallbackParityMatchesContractsOnHostJvm() {
        val a = ByteArray(NativeCore.LUMA_SIZE) { 100 }
        val b = ByteArray(NativeCore.LUMA_SIZE) { 100 }
        assertEquals(0f, NativeCore.frameDiffMae(a, b), 0.001f)
        b.fill(125)
        assertEquals(25f, NativeCore.frameDiffMae(a, b), 0.001f)

        val gate = FrameDiffGate()
        assertEquals(GateResult.CHANGED, gate.submit(a))
        assertEquals(GateResult.CHANGED, gate.submit(b))
        assertEquals(25f, gate.lastMae, 0.001f)

        val before = listOf(node(1, "Legal Disclaimer"), node(2, "OK", top = 500, bottom = 580))
        val after = listOf(node(1, "POWERBALL"), node(2, "MEGA Millions"))
        val h1 = NativeCore.screenHash("gov.ca.lot.caLotteryApp", before)
        val h2 = NativeCore.screenHash("gov.ca.lot.caLotteryApp", after)
        val h3 = NativeCore.screenHash("com.other.app", before)
        assertEquals(h1, NativeCore.screenHash("gov.ca.lot.caLotteryApp", before))
        assertNotEquals(h1, h2)
        assertNotEquals(h1, h3)

        assertEquals(
            "Legal Disclaimer -> Draw Games",
            NativeCore.transitionSummary(true, null, false, "Legal Disclaimer", "Draw Games", before, after),
        )
        assertEquals(
            "screen changed, switch off->on, state now on",
            NativeCore.transitionSummary(true, "off->on", false, "", "", before, after),
        )
        assertEquals("tapped", NativeCore.transitionSummary(false, null, false, "A", "A", before, before))
        assertEquals("screen unchanged", NativeCore.transitionSummary(false, null, true, "A", "A", before, before))

        val ranked = NativeCore.rankAndCluster("ok", before, 2)
        assertEquals(2, ranked.size)
        assertTrue(ranked.any { it.index == 2 && it.zones.contains("mid") })

        assertEquals(0, NativeCore.textMatchScore("OK", "okay"))
        assertEquals(5, NativeCore.textMatchScore("Wi-Fi", "wifi"))
        assertNull(NativeCore.textMatchScore("Wireless debugging", "dark mode"))
        assertEquals(1, NativeCore.boundedLevenshtein("bluetooth", "bluetoth", 2))
        assertTrue(NativeCore.boundedLevenshtein("wireless", "dark", 2) > 2)

        // Pre-tagged native zone propagates directly into ElementZonePolicy and prompt output.
        val modalOk = node(2, "OK", context = "Legal Disclaimer", zone = "modal, mid")
        assertEquals(listOf("modal", "mid"), ElementZonePolicy.zoneTags(modalOk))
        val prompt = NpuAgentPrompt.prompt("tap ok", "gov.ca.lot.caLotteryApp", listOf(modalOk), emptyList())
        assertTrue(prompt.contains("2: OK [tap, modal, mid] (in: Legal Disclaimer)"))
    }

    @Test fun shortlistRetainsKeyAffordancesOnNativeFastPath() {
        val regular = (1..26).map { i -> node(i, "Card item $i") }
        val searchBox = node(27, "Search bar", kind = "edit")
        val darkSwitch = node(28, "Dark theme", kind = "switch", checked = false)
        val all = regular + searchBox + darkSwitch
        val top = regular.take(24).toMutableList()
        TpuRouter.retainKeyAffordances(top, all, limit = 24)
        assertEquals(24, top.size)
        assertTrue("editable key affordance must be retained", top.any { it.index == 27 })
        assertTrue("switch key affordance must be retained", top.any { it.index == 28 })
    }

    @Test fun visionDynamicSchemasAndNearestNodeSnapping() {
        // Question-only schema
        val qJson = JSONObject(LiteRtVisionEngine.questionSchemaJson())
        val qProps = qJson.getJSONObject("properties")
        val qActions = qProps.getJSONObject("action").getJSONArray("enum")
        assertEquals(listOf("answer", "done"), (0 until qActions.length()).map { qActions.getString(it) })
        assertNotNull(LiteRtVisionEngine.questionResponseFormat())

        // Mark-constrained 0..N schema
        val mJson = JSONObject(LiteRtVisionEngine.markedSchemaJson(4))
        val idxEnum = mJson.getJSONObject("properties").getJSONObject("index").getJSONArray("enum")
        assertEquals(listOf(0, 1, 2, 3, 4), (0 until idxEnum.length()).map { idxEnum.getInt(it) })
        assertNotNull(LiteRtVisionEngine.markedResponseFormat(4))

        // Question schema response normalizes seamlessly
        assertEquals(
            AgentAction.Answer("Battery is 84%"),
            AgentActionParser.parse(
                LiteRtVisionEngine.normalizeExtraction("""{"action":"answer","text":"Battery is 84%"}""", "Task type: question\nTask: What is battery?")!!
            ),
        )

        // index == 0 nearest-node snapping (within 35 normalized units vs >35)
        val uiBtn = UiNode(
            text = "Subscribe", contentDescription = null, viewId = null,
            className = "Button", clickable = true, editable = false,
            bounds = NormalizedRect(200, 400, 400, 460),
        )
        val snap = UiSnapshot(packageName = "com.example.app", versionCode = 1L, windowHash = "h1", nodes = listOf(uiBtn))
        val snappedInside = LiteRtVisionEngine.snapToNearestNode(220, 410, snap)
        assertNotNull(snappedInside)
        assertEquals(Triple(300, 430, "Subscribe"), snappedInside)

        val snappedNear = LiteRtVisionEngine.snapToNearestNode(425, 430, snap) // 25 units from right edge
        assertNotNull(snappedNear)
        assertEquals(Triple(300, 430, "Subscribe"), snappedNear)

        assertNull(LiteRtVisionEngine.snapToNearestNode(450, 430, snap)) // 50 units > 35

        // End-to-end normalizeExtraction snaps index == 0 raw coordinates to node center.
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            raw = """{"index":0,"x":420,"y":430,"target":"","done":false}""",
            prompt = "Task type: tap\nTask: Tap Subscribe",
            marks = emptyList(),
            packageName = "com.example.app",
            snapshot = snap,
        )
        assertEquals(AgentAction.Tap(300, 430), AgentActionParser.parse(normalized!!))
    }

    @Test fun layaCandidateFormatterAndPolicyConfidenceGate() {
        val nodes = listOf(
            node(1, "Use dark theme", kind = "switch", context = "Dark theme", checked = false, top = 300, bottom = 380),
            node(2, "OK", kind = "tap", context = "Legal Disclaimer", top = 500, bottom = 580),
            node(3, "Search messages", kind = "edit", checked = true, top = 120, bottom = 180)
                .copy(selected = true),
            node(4, "", kind = "tap", top = 600, bottom = 680),
        )
        val formatted = LayaCandidateFormatter.format(nodes)
        assertEquals(4, formatted.size)
        assertEquals("Use dark theme (Switch)", formatted[0])
        assertEquals("OK (Button)", formatted[1])
        assertEquals("Search messages (EditText) edit on selected", formatted[2])
        assertEquals("- (Button)", formatted[3])

        // Verify OP_DESC exact 12-item order and state JSON format.
        assertEquals(12, LayaCandidateFormatter.OP_DESC.size)
        assertEquals("tap a UI element", LayaCandidateFormatter.OP_DESC[0])
        assertEquals("the goal is complete; stop", LayaCandidateFormatter.OP_DESC[11])
        val rawState = LayaCandidateFormatter.serializeState("tap ok/cancel", listOf("OPEN_APP App"), formatted)
        assertTrue("Expected Python json.dumps() spaced separators", rawState.startsWith("{\"goal\": \"tap ok/cancel\", \"history\": [\"OPEN_APP App\"], \"ui\": [\"[0] Use dark theme (Switch)\", "))
        val stateJson = JSONObject(rawState)
        assertEquals("tap ok/cancel", stateJson.getString("goal"))
        assertEquals("[1] OK (Button)", stateJson.getJSONArray("ui").getString(1))

        // Verify calibratedSoftmax sums to 1.0 and temperature scales probabilities.
        val logits = floatArrayOf(2.0f, 1.0f, 0.0f, -999f)
        val probs = LayaCandidateFormatter.calibratedSoftmax(logits, count = 3, temperature = 1.1609286f)
        assertEquals(3, probs.size)
        assertEquals(1.0f, probs.sum(), 1e-4f)
        assertTrue(probs[0] > probs[1] && probs[1] > probs[2])

        // Verify packLayaSequence layout, markers, padding, and state-only truncation.
        val stubEncode: (String) -> IntArray = { s -> IntArray(s.length.coerceAtLeast(1)) { 100 + it } }
        val packed = LayaCandidateFormatter.packLayaSequence(
            encode = stubEncode,
            instruction = "Which?",
            options = listOf("a", "bc"),
            stateJson = "{\"goal\":\"ok\"}",
            maxSeqLen = 768,
            maxCandidates = 24,
        )
        assertEquals(768, packed.inputIds.size)
        assertEquals(768, packed.attentionMask.size)
        assertEquals(24, packed.markerPos.size)
        assertEquals(24, packed.markerMask.size)
        assertEquals(0, packed.qtype[0])
        assertEquals(1, packed.inputIds[0]) // [EOS/CLS]
        assertEquals(2, packed.candidateCount)
        assertEquals(4, packed.inputIds[packed.markerPos[0]])
        assertEquals(4, packed.inputIds[packed.markerPos[1]])
        assertEquals(1, packed.markerMask[0])
        assertEquals(1, packed.markerMask[1])
        assertEquals(0, packed.markerMask[2])
        assertEquals(1, packed.inputIds[packed.seqLength - 1])
        assertEquals(0, packed.inputIds[packed.seqLength])
        assertFalse(packed.truncated)

        val truncatedPacked = LayaCandidateFormatter.packLayaSequence(
            encode = stubEncode,
            instruction = "Q",
            options = listOf("opt0"),
            stateJson = "x".repeat(900),
            maxSeqLen = 768,
            maxCandidates = 24,
        )
        assertTrue(truncatedPacked.truncated)
        assertEquals(768, truncatedPacked.seqLength)
        assertEquals(1, truncatedPacked.inputIds[767])

        // High-confidence non-generative actions accepted
        assertTrue(PolicyConfidenceGate.shouldAccept(RouterPick.Tap(2, "OK"), 0.90f, 0.85f))
        assertTrue(PolicyConfidenceGate.shouldAccept(RouterPick.Scroll("down"), 0.88f, 0.0f))
        assertTrue(PolicyConfidenceGate.shouldAccept(RouterPick.Back, 0.95f, 0.0f))
        assertTrue(PolicyConfidenceGate.shouldAccept(RouterPick.Home, 0.85f, 0.0f))
        assertTrue(PolicyConfidenceGate.shouldAccept(RouterPick.Done("Done"), 0.92f, 0.0f))

        // Low confidence or generative actions always deferred to Gemma 4 E2B
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.Tap(2, "OK"), 0.84f, 0.95f))
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.Tap(2, "OK"), 0.95f, 0.79f))
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.Type(1, "hello"), 0.99f, 0.99f))
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.OpenApp("Maps"), 0.99f, 0.99f))
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.Look, 0.99f, 0.99f))
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.Ask("?"), 0.99f, 0.99f))
        assertFalse(PolicyConfidenceGate.shouldAccept(RouterPick.Answer("42"), 0.99f, 0.99f))

        // Missing model returns null with zero overhead
        val missingEngine = CandidatePolicyEngine(modelFileProvider = { null })
        assertFalse(missingEngine.isAvailable)
        assertNull(missingEngine.decide("tap ok", "com.example.app", nodes, emptyList()))
        missingEngine.close()
    }

    @Test fun switchRowPrecheckMatchesRowLabelAndRightAlignedSwitchBounds() {
        val rowTarget = node(
            index = 8,
            label = "Dark theme",
            kind = "switch",
            checked = false,
            left = 780,
            top = 520,
            right = 936,
            bottom = 600,
        )
        val rowContainerBounds = NormalizedRect(0, 480, 1000, 640) // centerX = 500 (dx = 358 > 90)
        val switchDescBounds = NormalizedRect(780, 520, 936, 600) // centerX = 858 (dx = 0)

        // Old check against row bounds alone would fail because dx = 358 > 90.
        assertFalse(NodeClickPolicy.withinBoundsTolerance(rowContainerBounds, rowTarget.bounds))
        assertFalse(NodeClickPolicy.matchesSwitchRow(rowTarget, rowContainerBounds, "Dark theme"))

        // Row label paired with right-aligned Switch descendant bounds passes.
        assertTrue(NodeClickPolicy.matchesSwitchRow(rowTarget, switchDescBounds, "Dark theme"))

        // Switch widget with generic/empty own label passes via row-sized ancestor label.
        assertTrue(
            NodeClickPolicy.matchesSwitchRow(
                target = rowTarget,
                candidateBounds = switchDescBounds,
                ownLabel = "Switch",
                ancestorLabels = listOf("Dark theme"),
            ),
        )

        // Shifted bounds or mismatched label still fails safely.
        val shiftedSwitchBounds = NormalizedRect(780, 740, 936, 820) // dy = 220 > 110
        assertFalse(NodeClickPolicy.matchesSwitchRow(rowTarget, shiftedSwitchBounds, "Dark theme"))
        assertFalse(
            NodeClickPolicy.matchesSwitchRow(
                target = rowTarget,
                candidateBounds = switchDescBounds,
                ownLabel = "Switch",
                ancestorLabels = listOf("Wireless debugging"),
            ),
        )
        // Non-switch tap target does not fall back to ancestor labels.
        val tapTarget = rowTarget.copy(kind = "tap")
        assertFalse(
            NodeClickPolicy.matchesSwitchRow(
                target = tapTarget,
                candidateBounds = switchDescBounds,
                ownLabel = "Switch",
                ancestorLabels = listOf("Dark theme"),
            ),
        )
    }
}
