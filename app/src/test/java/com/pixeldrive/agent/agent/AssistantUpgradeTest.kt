package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AssistantUpgradeTest {

    @Test fun fastPartialCommitPolicyMatchesUnambiguousSingleShotCommands() {
        val yes = listOf("scroll down", "Scroll up!", "go back", "go home", "pause", "stop", "mute", "unmute", "next")
        yes.forEach { assertTrue("expected eligible: $it", FastPartialCommitPolicy.isEligible(it)) }

        val no = listOf("open whatsapp", "scroll down more", "directions to golden gate", "play", "next video", "")
        no.forEach { assertFalse("expected ineligible: $it", FastPartialCommitPolicy.isEligible(it)) }

        val tracker = FastPartialCommitPolicy.Tracker(stableMs = 400L)
        assertTrue(tracker.onPartial("scroll down", 1000L))
        assertFalse(tracker.isReadyToCommit(1200L))
        assertFalse(tracker.onPartial("Scroll down.", 1250L))
        assertTrue(tracker.isReadyToCommit(1400L))
        assertTrue(tracker.onPartial("scroll down and stop", 1410L))
        assertFalse(tracker.isReadyToCommit(2000L))
    }

    @Test fun musicMuteStateMachineProtectsUserMuteAndSkipsUnmuteOrResume() {
        // Already muted -> must NOT mute or unmute.
        val m1 = MusicMuteStateMachine()
        assertFalse(m1.enterCommandMute(alreadyMuted = true))
        assertFalse(m1.mutedMusicForCommand)
        assertFalse(m1.exitCommandUnmute())

        // Normal command -> mute then restore.
        val m2 = MusicMuteStateMachine()
        assertTrue(m2.enterCommandMute(alreadyMuted = false))
        assertFalse(m2.enterCommandMute(alreadyMuted = false))
        m2.markCommand("what is my battery")
        assertFalse(m2.lastCommandWasMute)
        assertFalse(m2.lastCommandWasPauseOrStop)
        assertTrue(m2.exitCommandUnmute())
        assertFalse(m2.mutedMusicForCommand)

        // Spoken "mute" -> do NOT unmute on exit.
        val m3 = MusicMuteStateMachine()
        assertTrue(m3.enterCommandMute(alreadyMuted = false))
        m3.markCommand("mute")
        assertTrue(m3.lastCommandWasMute)
        assertFalse(m3.exitCommandUnmute())

        // Spoken "pause" / "stop" -> mark flag to skip auto-resume.
        val m4 = MusicMuteStateMachine()
        m4.markCommand("pause the video")
        assertTrue(m4.lastCommandWasPauseOrStop)
        m4.resetCommandFlags()
        assertFalse(m4.lastCommandWasPauseOrStop)
        m4.markCommand("stop")
        assertTrue(m4.lastCommandWasPauseOrStop)
    }

    @Test fun letterboxCropperDetectsBarsExceeding12PercentAndPreservesSafeFrames() {
        val w = 100
        val h = 100
        val pixels = IntArray(w * h)
        // Dark top 20% and bottom 20% bars; varied colorful content in middle 60%.
        for (y in 0 until h) {
            for (x in 0 until w) {
                pixels[y * w + x] = if (y < 20 || y >= 80) {
                    0xFF0A0A0A.toInt()
                } else {
                    val v = ((x * 7 + y * 13) and 0xFF)
                    (0xFF000000.toInt()) or (v shl 16) or ((255 - v) shl 8) or ((x * 3) and 0xFF)
                }
            }
        }
        val cropped = LetterboxCropper.detectContentBounds(pixels, w, h)
        assertEquals(0, cropped.left)
        assertEquals(100, cropped.right)
        assertEquals(20, cropped.top)
        assertEquals(80, cropped.bottom)

        // Small 8% bars (< 12%) should NOT be cropped.
        val smallBars = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                smallBars[y * w + x] = if (y < 8 || y >= 92) {
                    0xFF000000.toInt()
                } else {
                    val v = ((x * 5 + y * 11) and 0xFF)
                    (0xFF000000.toInt()) or (v shl 16) or ((255 - v) shl 8) or v
                }
            }
        }
        val noCrop = LetterboxCropper.detectContentBounds(smallBars, w, h)
        assertEquals(CropBounds(0, 0, w, h), noCrop)

        // Entirely blank solid frame must NOT collapse to empty.
        val blank = IntArray(w * h) { 0xFF101010.toInt() }
        assertEquals(CropBounds(0, 0, w, h), LetterboxCropper.detectContentBounds(blank, w, h))

        // Side pillarbox bars (20% each side) should crop horizontally.
        val pillar = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                pillar[y * w + x] = if (x < 20 || x >= 80) {
                    0xFF141414.toInt()
                } else {
                    val v = ((x * 17 + y * 23) and 0xFF)
                    (0xFF000000.toInt()) or (v shl 16) or (v shl 8) or (255 - v)
                }
            }
        }
        val pillarCrop = LetterboxCropper.detectContentBounds(pillar, w, h)
        assertEquals(20, pillarCrop.left)
        assertEquals(80, pillarCrop.right)
    }

    @Test fun ocrLayoutGrouperSortsRowsColumnsAndCapsLength() {
        val lines = listOf(
            OcrLineBox("\$14.50", left = 400, top = 102, right = 490, bottom = 126),
            OcrLineBox("Pad Thai", left = 20, top = 100, right = 180, bottom = 125),
            OcrLineBox("Green Curry", left = 20, top = 160, right = 210, bottom = 186),
            OcrLineBox("\$16.00", left = 400, top = 162, right = 495, bottom = 188),
        )
        val grouped = OcrLayoutGrouper.formatGrouped(lines, maxChars = 1200)
        assertEquals("Pad Thai | \$14.50\nGreen Curry | \$16.00", grouped)

        val capped = OcrLayoutGrouper.formatGrouped(
            (0 until 40).map { i -> OcrLineBox("Menu Item $i Description Deluxe", 20, i * 40, 500, i * 40 + 24) },
            maxChars = 120,
        )
        assertTrue("capped length ${capped.length} must be <= 120", capped.length <= 120)
    }

    @Test fun fastIntentRegistryBlocksDeicticPlacesAndKeepsRealDestinations() {
        assertTrue(DeicticResolver.isDeicticPlace("this"))
        assertTrue(DeicticResolver.isDeicticPlace("here"))
        assertTrue(DeicticResolver.isDeicticPlace("this restaurant"))
        assertTrue(DeicticResolver.isDeicticNavigation("go to this"))
        assertTrue(DeicticResolver.isDeicticNavigation("navigate to this"))
        assertTrue(DeicticResolver.isDeicticNavigation("take me here"))
        assertFalse(DeicticResolver.isDeicticPlace("Trader Joe's"))

        assertNull(FastIntentRegistry.parse("navigate to this"))
        assertNull(FastIntentRegistry.parse("take me here"))
        assertNull(FastIntentRegistry.parse("directions to this place"))
        assertNull(FastIntentRegistry.parse("find this restaurant on Google Maps"))

        val realSearch = FastIntentRegistry.parse("go to Trader Joe's on Google Maps")
        assertNotNull(realSearch)
        assertTrue(realSearch is InstantCommand.NavigateMaps)
        assertEquals("trader joe's", (realSearch as InstantCommand.NavigateMaps).query)
        assertFalse(realSearch.directions)

        val realDir = FastIntentRegistry.parse("directions to Golden Gate Park")
        assertNotNull(realDir)
        assertTrue(realDir is InstantCommand.NavigateMaps)
        assertTrue((realDir as InstantCommand.NavigateMaps).directions)
    }

    @Test fun episodicMemoryRingBufferAndFormatBlock() {
        val mem = EpisodicMemory(maxTurns = 4)
        assertEquals("", mem.formatBlock())
        for (i in 1..5) {
            mem.recordSuccess(
                app = "Google Maps",
                screenType = "place_card",
                entityTitle = "Cafe $i",
                visibleTabs = listOf("Overview", "Menu", "Reviews"),
                lastCommand = "search cafe $i",
                outcome = "Opened Cafe $i",
            )
        }
        assertEquals(4, mem.all().size)
        assertEquals("Cafe 2", mem.all().first().entityTitle)
        assertEquals("Cafe 5", mem.latest()?.entityTitle)
        val block = mem.formatBlock()
        assertTrue(block.contains("app=Google Maps"))
        assertTrue(block.contains("type=place_card"))
        assertTrue(block.contains("entity=\"Cafe 5\""))
        assertTrue(block.contains("tabs=Overview/Menu/Reviews"))
        assertTrue(block.length <= 600)
        // Cross-app non-deictic goals suppress unrelated previous-app context.
        assertEquals("", mem.formatBlock(currentApp = "WhatsApp", goal = "open WhatsApp and send hello to Bob"))
        assertTrue(mem.formatBlock(currentApp = "WhatsApp", goal = "show me the menu").contains("Cafe 5"))
    }
}
