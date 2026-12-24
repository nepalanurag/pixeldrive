package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.NormalizedRect
import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Gemma4VisionTest {
    private fun snapshot(): UiSnapshot = UiSnapshot(
        packageName = "com.example.app",
        versionCode = 1,
        windowHash = "w",
        nodes = listOf(
            UiNode(viewId = "root", bounds = NormalizedRect(0, 0, 1000, 1000), clickable = true),
            UiNode(text = "Search", bounds = NormalizedRect(100, 50, 900, 150), editable = true),
            UiNode(text = "Like", bounds = NormalizedRect(100, 400, 200, 500), clickable = true, selected = false),
            UiNode(text = "Send", bounds = NormalizedRect(800, 900, 950, 980), clickable = true, selected = true),
            UiNode(text = "Password", bounds = NormalizedRect(100, 700, 500, 780), clickable = true, isPassword = true),
        ),
    )

    @Test fun box2dUsesYFirstCoordinatesWhenIndexIsAbsent() {
        val square = LiteRtVisionEngine.normalizeExtraction(
            """{"box_2d":[100,200,300,400],"target":"icon"}""",
            "Task: tap the icon",
        )
        assertNotNull(square)
        val squareJson = JSONObject(square!!)
        assertEquals("tap", squareJson.getString("action"))
        assertEquals(300, squareJson.getInt("x"))
        assertEquals(200, squareJson.getInt("y"))
        assertEquals("icon", squareJson.getString("label"))

        val nonSquare = LiteRtVisionEngine.normalizeExtraction(
            """{"box_2d":[200,100,400,700],"target":"button"}""",
            "Task: tap the button",
        )
        assertNotNull(nonSquare)
        val nonSquareJson = JSONObject(nonSquare!!)
        assertEquals("tap", nonSquareJson.getString("action"))
        assertEquals("centerX must use x1/x2 (indices 1 and 3), not y values", 400, nonSquareJson.getInt("x"))
        assertEquals("centerY must use y1/y2 (indices 0 and 2), not x values", 300, nonSquareJson.getInt("y"))
    }

    @Test fun setOfMarksIndexTakesPrecedenceOverBox2dAndRawCoordinates() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        assertEquals(listOf("Search", "Like", "Send"), marks.map { SetOfMarks.labelOf(it) })
        val prompt = LiteRtVisionEngine.buildPrompt("Tap the Like button", "", snap, false, marks)
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"index":2,"box_2d":[0,0,100,100],"x":1,"y":1,"target":"wrong"}""",
            prompt,
            marks,
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("tap", parsed.getString("action"))
        assertEquals(150, parsed.getInt("x"))
        assertEquals(450, parsed.getInt("y"))
        assertEquals(2, parsed.getInt("index"))
        assertEquals("Like", parsed.getString("label"))
    }

    @Test fun missingOrZeroIndexFallsBackToBox2dThenRawCoordinates() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Tap the icon", "", snap, false, marks)

        val zeroIndex = LiteRtVisionEngine.normalizeExtraction(
            """{"index":0,"box_2d":[100,200,300,400],"x":1,"y":1}""",
            prompt,
            marks,
        )
        assertNotNull(zeroIndex)
        val zeroJson = JSONObject(zeroIndex!!)
        assertEquals("tap", zeroJson.getString("action"))
        assertEquals(300, zeroJson.getInt("x"))
        assertEquals(200, zeroJson.getInt("y"))

        val absentIndex = LiteRtVisionEngine.normalizeExtraction(
            """{"box_2d":[100,200,300,400],"x":1,"y":1}""",
            prompt,
            marks,
        )
        assertNotNull(absentIndex)
        val absentJson = JSONObject(absentIndex!!)
        assertEquals("tap", absentJson.getString("action"))
        assertEquals(300, absentJson.getInt("x"))
        assertEquals(200, absentJson.getInt("y"))

        val invalidBox = LiteRtVisionEngine.normalizeExtraction(
            """{"index":0,"box_2d":[0,0,0,0],"x":321,"y":654}""",
            prompt,
            marks,
        )
        assertNotNull(invalidBox)
        val invalidJson = JSONObject(invalidBox!!)
        assertEquals("tap", invalidJson.getString("action"))
        assertEquals(321, invalidJson.getInt("x"))
        assertEquals(654, invalidJson.getInt("y"))
    }

    @Test fun answerExtractionReturnsAnswerAction() {
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"answer":"Water boils at 100 C"}""",
            "Task: what temperature does water boil at?",
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("answer", parsed.getString("action"))
        assertEquals("Water boils at 100 C", parsed.getString("text"))
    }

    @Test fun strayAnswerDoesNotOverrideValidActionTarget() {
        val snapshot = snapshot()
        val marks = SetOfMarks.select(snapshot)
        val prompt = LiteRtVisionEngine.buildPrompt("Toggle dark mode", "", snapshot, false, marks)
        assertTrue(prompt.contains("Task type: tap"))
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"index":2,"target":"Like","answer":"Gmail"}""",
            prompt,
            marks,
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("tap", parsed.getString("action"))
        assertEquals("Like", parsed.getString("label"))
    }

    @Test fun typeExtractionReturnsTypeActionForTypeTask() {
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"text":"hello"}""",
            "Task: type hello",
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("type", parsed.getString("action"))
        assertEquals("hello", parsed.getString("text"))
    }

    @Test fun tapTaskWithTextValueDoesNotBecomeType() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Tap Send", "", snap, false, marks)
        assertTrue(prompt.contains("Task type: tap"))
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"index":3,"target":"Send","text":"Send","done":false}""",
            prompt,
            marks,
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("tap", parsed.getString("action"))
        assertEquals("Send", parsed.getString("label"))
    }

    @Test fun targetAskReturnsAskActionWithQuestion() {
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"index":0,"x":0,"y":0,"target":"ask","answer":"Which video do you mean?"}""",
            "Task: Open that video",
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("ask", parsed.getString("action"))
        assertEquals("Which video do you mean?", parsed.getString("text"))
    }

    @Test fun deicticGoalWithUnrelatedTapAsksForClarification() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Open that video", "", snap, false, marks)
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"index":3,"box_2d":[100,100,300,500],"target":"Send"}""",
            prompt,
            marks,
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("ask", parsed.getString("action"))
        assertEquals("Which one do you mean?", parsed.getString("text"))

        val matched = LiteRtVisionEngine.normalizeExtraction(
            """{"index":3,"target":"Send"}""",
            LiteRtVisionEngine.buildPrompt("Tap that Send button", "", snap, false, marks),
            marks,
        )
        assertNotNull(matched)
        assertEquals("tap", JSONObject(matched!!).getString("action"))
    }

    @Test fun doneExtractionHandlesBooleanAndTargetDone() {
        val explicit = LiteRtVisionEngine.normalizeExtraction("""{"done":true}""", "Task: close the dialog")
        assertNotNull(explicit)
        assertEquals("done", JSONObject(explicit!!).getString("action"))

        val byTarget = LiteRtVisionEngine.normalizeExtraction("""{"target":"done"}""", "Task: close the dialog")
        assertNotNull(byTarget)
        assertEquals("done", JSONObject(byTarget!!).getString("action"))
    }

    @Test fun buildPromptUsesGemma4JsonBox2dAndIndexInstructions() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Tap Send", "History line", snap, false, marks)
        val compact = prompt.replace(Regex("\\s+"), " ")

        assertTrue(prompt.contains("JSON", ignoreCase = true))
        assertTrue(compact.contains("box_2d"))
        assertTrue(compact.contains("[y1, x1, y2, x2]"))
        assertTrue(compact.contains("index"))
        assertTrue(compact.contains("x") && compact.contains("y"))
        assertTrue(compact.contains("answer"))
        assertTrue(compact.contains("done"))
        assertTrue(compact.contains("STOP RULE"))
        assertTrue(compact.contains("Unclear task shape"))
        assertFalse(prompt.contains("YAML", ignoreCase = true))

        val i1 = prompt.indexOf("1: Search")
        val i2 = prompt.indexOf("2: Like")
        val i3 = prompt.indexOf("3: Send")
        assertTrue("first marked element must be listed", i1 >= 0)
        assertTrue("second marked element must follow the first", i2 > i1)
        assertTrue("third marked element must follow the second", i3 > i2)
    }

    @Test fun promptTaskTypeMatchesUserInstruction() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val questionPrompt = LiteRtVisionEngine.buildPrompt("What does this screen show?", "", snap, false, marks)
        assertTrue(questionPrompt.contains("Task type: question"))
        assertEquals("Answer the question from the screen.", LiteRtVisionEngine.userInstruction(questionPrompt))

        val typePrompt = LiteRtVisionEngine.buildPrompt("Type hello", "", snap, false, marks)
        assertTrue(typePrompt.contains("Task type: type"))
        assertEquals("Extract the words to type.", LiteRtVisionEngine.userInstruction(typePrompt))

        val tapPrompt = LiteRtVisionEngine.buildPrompt("Tap Send", "", snap, false, marks)
        assertTrue(tapPrompt.contains("Task type: tap"))
        assertEquals("Find the tap target on the screen.", LiteRtVisionEngine.userInstruction(tapPrompt))

        val guidePrompt = LiteRtVisionEngine.buildPrompt("Where is Send?", "", snap, true, marks)
        assertTrue(guidePrompt.contains("Task type: guide"))
        assertEquals("Find the target on the screen.", LiteRtVisionEngine.userInstruction(guidePrompt))
    }

    @Test fun guideModeWithValidBox2dReturnsGuideAction() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Where is Settings?", "", snap, true, marks)
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"box_2d":[100,200,300,400],"target":"Settings"}""",
            prompt,
            marks,
        )
        assertNotNull(normalized)
        val parsed = JSONObject(normalized!!)
        assertEquals("guide", parsed.getString("action"))
        assertEquals(300, parsed.getInt("x"))
        assertEquals(200, parsed.getInt("y"))
        assertEquals("Settings", parsed.getString("label"))
    }

    @Test fun staticSystemPromptAndDynamicTurnAreCleanlySeparated() {
        val staticSys = LiteRtVisionEngine.staticSystemPrompt()
        assertTrue(staticSys.contains("box_2d"))
        assertTrue(staticSys.contains("[y1, x1, y2, x2]"))
        assertTrue(staticSys.contains("STOP RULE"))
        assertTrue(staticSys.contains("Which one do you mean?"))
        assertFalse("compact prompt must not embed placeholder box coordinates", staticSys.contains("[100,100,300,500]"))
        assertFalse("static prefix must not embed per-step Task:", staticSys.contains("\nTask:"))
        assertFalse("static prefix must not embed Task type:", staticSys.contains("Task type:"))
        assertFalse("static prefix must not trigger Guide mode detection", staticSys.contains("Guide mode", ignoreCase = true))
        assertFalse(staticSys.contains("Elements ("))
        assertFalse(staticSys.contains("History:"))

        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val combined = LiteRtVisionEngine.buildPrompt("Tap Send", "1. opened app", snap, false, marks)
        val (sys, dyn) = LiteRtVisionEngine.splitPromptForCache(combined)
        assertEquals(staticSys, sys)
        assertTrue(dyn.contains("Task type: tap"))
        assertTrue(dyn.contains("Task: Tap Send"))
        assertTrue(dyn.contains("History: 1. opened app"))
        assertTrue(dyn.contains("1: Search"))
        assertTrue(dyn.contains("Find the tap target on the screen."))
        assertFalse("dynamic turn must drop cached footer", dyn.contains("JSON shape:"))
        assertFalse("dynamic turn must drop cached footer", dyn.contains("Unclear task shape:"))
        assertFalse("dynamic turn must not duplicate cached STOP RULE", dyn.contains("STOP RULE"))
        assertFalse("dynamic turn must not duplicate cached Fields spec", dyn.contains("Fields: index:"))

        val dynDirect = LiteRtVisionEngine.buildDynamicTurn("What is shown?", "", snap, false, marks)
        assertTrue(dynDirect.contains("Task type: question"))
        assertTrue(dynDirect.contains("Answer the question from the screen."))
        assertFalse(dynDirect.contains("STOP RULE"))
    }

    @Test fun warmVisionCacheTrackerReusesPrefixAndDisablesOnCloneFailure() {
        val tracker = WarmVisionCacheTracker(maxPrefixTokens = 768)
        assertEquals(WarmVisionAction.CREATE_AND_CLONE, tracker.prepare("m|g=1|p=10"))
        tracker.onTemplateCreated("m|g=1|p=10", prefixTokens = 210)
        assertEquals(WarmVisionCacheTracker.State.WARM, tracker.state)
        assertEquals(1, tracker.missCount)

        assertEquals(WarmVisionAction.CLONE_WARM, tracker.prepare("m|g=1|p=10"))
        tracker.onCloneHit()
        assertEquals(1, tracker.hitCount)
        assertEquals("hit", tracker.lastMode)

        // Engine reload / generation bump invalidates the warm template.
        assertEquals(WarmVisionAction.CREATE_AND_CLONE, tracker.prepare("m|g=2|p=10"))
        assertEquals("key_changed", tracker.lastResetReason)

        // Clone failure falls back cleanly for the failing engine generation.
        tracker.onCloneFailure("m|g=2|p=10", "clone_failed")
        assertEquals(WarmVisionAction.FALLBACK_FRESH, tracker.prepare("m|g=2|p=10"))
        assertEquals("fallback", tracker.lastMode)

        // A new engine generation retries warm caching automatically.
        assertEquals(WarmVisionAction.CREATE_AND_CLONE, tracker.prepare("m|g=3|p=10"))

        // Oversized prefix refuses caching so 2048-token budget stays safe.
        tracker.onTemplateCreated("m|g=3|p=10", prefixTokens = 900)
        assertEquals(WarmVisionCacheTracker.State.CLONE_UNSUPPORTED, tracker.state)
        assertEquals("prefix_too_large", tracker.lastResetReason)
        assertEquals(WarmVisionAction.FALLBACK_FRESH, tracker.prepare("m|g=3|p=10"))

        // Reset clears back to EMPTY.
        tracker.onReset("engine_release")
        assertEquals(WarmVisionCacheTracker.State.EMPTY, tracker.state)
        assertEquals(WarmVisionAction.CREATE_AND_CLONE, tracker.prepare("m|g=3|p=10"))
    }

    @Test fun deicticVideoGoalAllowsTitledVideoCardsButBlocksHomeAndSend() {
        val youtubeSnap = UiSnapshot(
            packageName = "com.google.android.youtube",
            versionCode = 1,
            windowHash = "yt",
            nodes = listOf(
                UiNode(
                    text = "Cooking Pasta in 10 Minutes",
                    contentDescription = "Cooking Pasta in 10 Minutes - 12:34 - 50K views",
                    bounds = NormalizedRect(0, 120, 1000, 480),
                    clickable = true,
                ),
                UiNode(
                    text = "Homemade Bread",
                    viewId = "com.google.android.youtube:id/video_info_view",
                    bounds = NormalizedRect(0, 500, 1000, 820),
                    clickable = true,
                ),
                UiNode(text = "Gmail", bounds = NormalizedRect(50, 860, 200, 960), clickable = true),
                UiNode(text = "Discover", bounds = NormalizedRect(250, 860, 450, 960), clickable = true),
                UiNode(text = "Send", bounds = NormalizedRect(500, 860, 650, 960), clickable = true),
            ),
        )
        val marks = SetOfMarks.select(youtubeSnap)
        val deicticPrompt = LiteRtVisionEngine.buildPrompt("Open that video", "", youtubeSnap, false, marks)

        val byDuration = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"Cooking Pasta in 10 Minutes"}""", deicticPrompt, marks)!!
        )
        assertEquals("tap", byDuration.getString("action"))
        assertEquals(1, byDuration.getInt("index"))

        val byViewId = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":2,"target":"Homemade Bread"}""", deicticPrompt, marks)!!
        )
        assertEquals("tap", byViewId.getString("action"))
        assertEquals(2, byViewId.getInt("index"))

        val homeIcon = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":3,"target":"Gmail"}""", deicticPrompt, marks)!!
        )
        assertEquals("ask", homeIcon.getString("action"))

        val discover = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":4,"target":"Discover"}""", deicticPrompt, marks)!!
        )
        assertEquals("ask", discover.getString("action"))

        val sendBtn = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":5,"target":"Send"}""", deicticPrompt, marks)!!
        )
        assertEquals("ask", sendBtn.getString("action"))

        // Preposition clause breaks prevent "top" from falsely matching unrelated controls.
        val clausePrompt = LiteRtVisionEngine.buildPrompt("Open that video on the top", "", youtubeSnap, false, marks)
        assertTrue(LiteRtVisionEngine.needsVisualClarification(clausePrompt, "Top news", null, "Top news"))

        // Non-deictic ordinal command ("first video") is allowed directly.
        val firstPrompt = LiteRtVisionEngine.buildPrompt("Play the first video", "", youtubeSnap, false, marks)
        val firstTap = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"Cooking Pasta in 10 Minutes"}""", firstPrompt, marks)!!
        )
        assertEquals("tap", firstTap.getString("action"))

        // Photo card metadata cue works similarly for "this photo".
        val photosSnap = UiSnapshot(
            packageName = "com.google.android.apps.photos",
            versionCode = 1,
            windowHash = "ph",
            nodes = listOf(
                UiNode(contentDescription = "Photo taken on May 1, 2026", bounds = NormalizedRect(0, 150, 320, 450), clickable = true),
                UiNode(text = "Settings", bounds = NormalizedRect(700, 50, 950, 120), clickable = true),
            ),
        )
        val photoMarks = SetOfMarks.select(photosSnap)
        val photoPrompt = LiteRtVisionEngine.buildPrompt("Open this photo", "", photosSnap, false, photoMarks)
        assertEquals("tap", JSONObject(LiteRtVisionEngine.normalizeExtraction("""{"index":2,"target":"Photo"}""", photoPrompt, photoMarks)!!).getString("action"))
        assertEquals("ask", JSONObject(LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"Settings"}""", photoPrompt, photoMarks)!!).getString("action"))

        // Titled large video card without literal "video"/duration/viewId still taps inside a non-launcher app,
        // while the exact same card inside a launcher/Discover surface is still blocked.
        val titledCard = UiNode(text = "How I Built a Robot", bounds = NormalizedRect(0, 180, 1000, 500), clickable = true)
        val robotSnap = UiSnapshot(
            packageName = "com.google.android.youtube",
            versionCode = 1,
            windowHash = "rb",
            nodes = listOf(titledCard),
        )
        val robotMarks = SetOfMarks.select(robotSnap)
        val robotPrompt = LiteRtVisionEngine.buildPrompt("Open that video", "", robotSnap, false, robotMarks)
        assertEquals(
            "tap",
            JSONObject(LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"How I Built a Robot"}""", robotPrompt, robotMarks, "com.google.android.youtube")!!).getString("action"),
        )
        assertEquals(
            "ask",
            JSONObject(LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"How I Built a Robot"}""", robotPrompt, robotMarks, "com.google.android.apps.nexuslauncher")!!).getString("action"),
        )
        assertEquals(
            "ask",
            JSONObject(LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"How I Built a Robot"}""", robotPrompt, robotMarks, "com.google.android.googlequicksearchbox")!!).getString("action"),
        )
    }

    @Test fun setOfMarksTopChromeChipsDoNotStarveMainContentFeedCards() {
        val topChips = (0 until 22).map { i ->
            UiNode(
                text = "Chip $i",
                bounds = NormalizedRect((i % 11) * 90, 40 + (i / 11) * 50, (i % 11) * 90 + 80, 82 + (i / 11) * 50),
                clickable = true,
            )
        }
        val videoCards = (0 until 4).map { i ->
            UiNode(
                text = "How I Built Item $i",
                bounds = NormalizedRect(0, 200 + i * 160, 1000, 350 + i * 160),
                clickable = true,
            )
        }
        val bottomTab = UiNode(text = "Library", bounds = NormalizedRect(700, 900, 950, 970), clickable = true)
        val snap = UiSnapshot(
            packageName = "com.google.android.youtube",
            versionCode = 1,
            windowHash = "chips",
            nodes = topChips + videoCards + listOf(bottomTab),
        )
        val marks = SetOfMarks.select(snap, goal = "Open that video")
        assertEquals(SetOfMarks.MAX_MARKS, marks.size)
        val cardLabels = marks.map { SetOfMarks.labelOf(it) }
        assertTrue("all main-content video cards must survive top chip rows: $cardLabels", videoCards.all { SetOfMarks.labelOf(it) in cardLabels })
        assertTrue("bottom nav tab must survive top chip rows", "Library" in cardLabels)
    }

    @Test fun setOfMarksGoalMatchingKeepsTargetedChipEvenWhenDense() {
        val topChips = (0 until 22).map { i ->
            UiNode(
                text = if (i == 20) "Podcasts" else "Chip $i",
                bounds = NormalizedRect((i % 11) * 90, 40 + (i / 11) * 50, (i % 11) * 90 + 80, 82 + (i / 11) * 50),
                clickable = true,
            )
        }
        val videoCards = (0 until 6).map { i ->
            UiNode(
                text = "Video Card $i",
                bounds = NormalizedRect(0, 200 + i * 110, 1000, 300 + i * 110),
                clickable = true,
            )
        }
        val snap = UiSnapshot(
            packageName = "com.google.android.youtube",
            versionCode = 1,
            windowHash = "goal",
            nodes = topChips + videoCards,
        )
        val marks = SetOfMarks.select(snap, goal = "Tap Podcasts")
        assertTrue("goal-matching node must survive dense feed balancing", marks.any { SetOfMarks.labelOf(it) == "Podcasts" })
    }

    @Test fun doneTargetWithValidMarkAndDoneFalseTapsTheDoneButton() {
        val snap = UiSnapshot(
            packageName = "com.example.editor",
            versionCode = 1,
            windowHash = "ed",
            nodes = listOf(
                UiNode(text = "Done", bounds = NormalizedRect(800, 40, 960, 110), clickable = true),
            ),
        )
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Tap Done", "", snap, false, marks)
        val parsed = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":1,"target":"Done","done":false}""", prompt, marks)!!
        )
        assertEquals("tap", parsed.getString("action"))
        assertEquals(880, parsed.getInt("x"))
        assertEquals(75, parsed.getInt("y"))
        assertEquals("Done", parsed.getString("label"))
    }

    @Test fun normalizeExtractionUsesBalancedJsonWithTrailingBraces() {
        val snap = snapshot()
        val marks = SetOfMarks.select(snap)
        val prompt = LiteRtVisionEngine.buildPrompt("Tap Like", "", snap, false, marks)
        val parsed = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":2,"target":"Like"} (note: {ignored})""", prompt, marks)!!
        )
        assertEquals("tap", parsed.getString("action"))
        assertEquals(150, parsed.getInt("x"))
        assertEquals(450, parsed.getInt("y"))
    }

    @Test fun setOfMarksPrefersLabeledNodesOverWrapperAndRespectsEdgeTolerance() {
        val snap = UiSnapshot(
            packageName = "com.example.feed",
            versionCode = 1,
            windowHash = "f",
            nodes = listOf(
                // Identical bounds: "FrameLayout" sorts before "Like" alphabetically, but "Like" must win.
                UiNode(className = "android.widget.FrameLayout", bounds = NormalizedRect(100, 200, 300, 300), clickable = true),
                UiNode(text = "Like", bounds = NormalizedRect(100, 200, 300, 300), clickable = true),
                // Slight Android rounding/edge overflow (-3, 1004) must be kept.
                UiNode(text = "Card", bounds = NormalizedRect(-3, 350, 1004, 600), clickable = true),
            ),
        )
        val marks = SetOfMarks.select(snap)
        assertEquals(listOf("Like", "Card"), marks.map { SetOfMarks.labelOf(it) })
    }

    @Test fun setOfMarksPrioritizesLabeledAndCompactIconsWhenOverMaxMarks() {
        val hugeUnlabeled = (0 until 10).map { i ->
            UiNode(className = "android.widget.FrameLayout", bounds = NormalizedRect(0, i * 20, 1000, i * 20 + 200), clickable = true)
        }
        val labeledBottom = UiNode(text = "Subscriptions", bounds = NormalizedRect(500, 900, 750, 980), clickable = true)
        val compactUnlabeledIcon = UiNode(className = "android.widget.ImageView", bounds = NormalizedRect(900, 40, 980, 110), clickable = true)
        val fillerLabeled = (0 until 22).map { i ->
            UiNode(text = "Item $i", bounds = NormalizedRect(0, 100 + i * 30, 400, 128 + i * 30), clickable = true)
        }
        val snap = UiSnapshot(
            packageName = "com.example.dense",
            versionCode = 1,
            windowHash = "d",
            nodes = hugeUnlabeled + fillerLabeled + listOf(labeledBottom, compactUnlabeledIcon),
        )
        val marks = SetOfMarks.select(snap)
        assertEquals(SetOfMarks.MAX_MARKS, marks.size)
        assertTrue("bottom labeled nav tab must survive truncation", marks.any { SetOfMarks.labelOf(it) == "Subscriptions" })
        assertTrue("compact unlabeled icon must beat huge blank container", marks.any { it.bounds == compactUnlabeledIcon.bounds })
        // Returned marks stay in reading order (top-to-bottom).
        val tops = marks.map { it.bounds.top.coerceIn(0, 1000) }
        assertEquals(tops.sorted(), tops)
    }

    @Test fun setOfMarksPromptLineSkipsRedundantViewIdContext() {
        val node = UiNode(viewId = "com.example:id/like-button", bounds = NormalizedRect(100, 200, 180, 280), clickable = true)
        assertEquals("like button", SetOfMarks.labelOf(node))
        val line = SetOfMarks.promptLine(1, node)
        assertFalse("viewId context must not duplicate label: $line", line.contains("(in: like button)"))
    }

    @Test fun setOfMarksBadgePlacementAvoidsOverlap() {
        val n1 = UiNode(bounds = NormalizedRect(100, 100, 220, 180), clickable = true)
        val n2 = UiNode(bounds = NormalizedRect(100, 100, 220, 180), clickable = true)
        val r1 = SetOfMarks.placeBadgeRect(n1, 40f, 24f, 400f, 800f, emptyList())
        val r2 = SetOfMarks.placeBadgeRect(n2, 40f, 24f, 400f, 800f, listOf(r1))
        assertEquals(0f, r1.overlapArea(r2), 0.001f)
    }

    @Test fun maxImageEdgeMatchesRuntimeFrameScale() {
        assertEquals(768, LiteRtVisionEngine.DEFAULT_MAX_IMAGE_EDGE)
    }

    @Test fun agentActionParserEmptyAskFallsBackToConfirm() {
        val action = AgentActionParser.parse("""{"action":"ask","text":""}""")
        assertEquals(AgentAction.AskUser("Confirm?"), action)
    }

    @Test fun degenerateFullScreenBox2dIsRejected() {
        val normalized = LiteRtVisionEngine.normalizeExtraction(
            """{"index":0,"box_2d":[100,100,999,999],"x":0,"y":0,"target":"toggle dark mode","done":false}""",
            "Task: toggle dark mode",
        )
        assertNull("full-screen degenerate box_2d must not tap screen center", normalized)
    }

    @Test fun launcherBatteryWidgetWithClockTimeDoesNotMatchVideo() {
        val battery = UiNode(
            text = "Pixel 11 67% The remaining battery life is about Until Tue 4:15 PM",
            bounds = NormalizedRect(513, 194, 957, 375),
            clickable = true,
        )
        assertTrue(
            "home launcher battery widget with wall-clock time must ask instead of tapping",
            LiteRtVisionEngine.needsVisualClarification(
                prompt = "Task: Open that video",
                resolvedLabel = battery.text!!,
                mark = battery,
                packageName = "com.google.android.apps.nexuslauncher",
            ),
        )
        assertTrue(
            "even without launcher package, AM/PM clock time is not a video duration",
            LiteRtVisionEngine.needsVisualClarification(
                prompt = "Task: Open that video",
                resolvedLabel = battery.text!!,
                mark = null,
                packageName = "com.example.widget",
            ),
        )
    }
}
