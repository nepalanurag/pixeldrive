package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.NormalizedRect
import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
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
}
