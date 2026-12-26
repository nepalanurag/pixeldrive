package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class Phase2FixesTest {

    @Test fun mapsDirectionsHandlesArticlesLibraryAndWalkingMode() {
        val cafe = FastIntentRegistry.parse("Show me the directions to Lafayette Cafe")
        assertEquals(InstantCommand.NavigateMaps("lafayette cafe", directions = true, travelMode = null), cafe)

        val lib = FastIntentRegistry.parse("Go to the library")
        assertEquals(InstantCommand.NavigateMaps("library", directions = true, travelMode = null), lib)

        val walk1 = FastIntentRegistry.parse("walking directions to Golden Gate Park")
        assertEquals(InstantCommand.NavigateMaps("golden gate park", directions = true, travelMode = "walking"), walk1)

        val walk2 = FastIntentRegistry.parse("walk to Ferry Building")
        assertEquals(InstantCommand.NavigateMaps("ferry building", directions = true, travelMode = "walking"), walk2)

        val walk3 = FastIntentRegistry.parse("directions to Lafayette Cafe on foot")
        assertEquals(InstantCommand.NavigateMaps("lafayette cafe", directions = true, travelMode = "walking"), walk3)

        val specWalk = FastIntentRegistry.mapsSpec("Lafayette Cafe", directions = true, travelMode = "walking")
        assertTrue(specWalk.dataUri!!.contains("destination=Lafayette%20Cafe"))
        assertTrue(specWalk.dataUri!!.contains("&travelmode=walking"))

        val specDefault = FastIntentRegistry.mapsSpec("Lafayette Cafe", directions = true, travelMode = null)
        assertFalse(specDefault.dataUri!!.contains("travelmode="))
    }

    @Test fun sttTimeoutCommitsValidPartialInsteadOfDropping() {
        assertTrue(SttPartialResultPolicy.shouldCommitOnTimeout(alreadyDelivered = false, lastPartial = "show me the directions to lafayette cafe"))
        assertFalse(SttPartialResultPolicy.shouldCommitOnTimeout(alreadyDelivered = true, lastPartial = "scroll down"))
        assertFalse(SttPartialResultPolicy.shouldCommitOnTimeout(alreadyDelivered = false, lastPartial = "   "))
    }

    @Test fun mapsNavigationDetectorIdentifiesActiveNavigationUi() {
        val navNodes = listOf(PickNode(1, "Exit navigation", "tap"), PickNode(2, "Re-center", "tap"))
        assertTrue(MapsNavigationDetector.isActiveNavigationUi("com.google.android.apps.maps", navNodes))
        assertTrue(MapsNavigationDetector.isActiveNavigationUi("com.google.android.apps.maps", emptyList(), "Turn left on Market St · 12 min · 0.6 mi"))
        assertFalse(MapsNavigationDetector.isActiveNavigationUi("com.google.android.apps.maps", listOf(PickNode(1, "Directions", "tap")), "Lafayette Cafe 4.6 stars"))
        assertFalse(MapsNavigationDetector.isActiveNavigationUi("com.android.settings", navNodes))
        assertTrue(MapsNavigationDetector.isStartDirectionsGoal("Start the directions"))
        assertTrue(MapsNavigationDetector.isStartDirectionsGoal("start navigation"))
        assertFalse(MapsNavigationDetector.isStartDirectionsGoal("Show me the menu"))
    }

    @Test fun compoundVisualGoalParserAndMenuControlGuard() {
        val parsed = CompoundVisualGoalParser.parse("tap Menu and tell me the price of Pad Thai")
        assertNotNull(parsed)
        assertEquals("Menu", parsed!!.tapTarget)
        assertEquals("tell me the price of Pad Thai", parsed.askGoal)

        val photoAsk = CompoundVisualGoalParser.parse("open the first photo and read what's on the board")
        assertNotNull(photoAsk)
        assertEquals("first photo", photoAsk!!.tapTarget)

        assertNull(CompoundVisualGoalParser.parse("open WhatsApp"))

        assertTrue(MenuControlGuard.wantsPlaceMenu("Show me the menu"))
        assertTrue(MenuControlGuard.wantsPlaceMenu("open menu"))
        assertFalse(MenuControlGuard.wantsPlaceMenu("go to settings"))

        assertTrue(MenuControlGuard.isOverflowMenuControl("More options", null))
        assertTrue(MenuControlGuard.isOverflowMenuControl("Options", null))
        assertTrue(MenuControlGuard.isOverflowMenuControl("Menu", "com.google.android.apps.maps:id/overflow_menu_button"))
        assertFalse(MenuControlGuard.isOverflowMenuControl("Menu", "com.google.android.apps.maps:id/place_menu_tab"))
    }

    @Test fun gemma4ModelSelectionPrefersE4BAndFallsBackToE2B() {
        val tmpDir = java.nio.file.Files.createTempDirectory("pd_e4b_test").toFile()
        try {
            val e4b = File(tmpDir, "Gemma4-E4B-IT_Tensor_G6.litertlm").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val e2b = File(tmpDir, "gemma-4-E2B-it_Google_Tensor_G6.litertlm").apply { writeBytes(byteArrayOf(4, 5, 6)) }
            Gemma4SharedEngine.clearFailures()
            assertEquals(e4b.absolutePath, Gemma4SharedEngine.selectPreferredModel(listOf(e4b, e2b))?.absolutePath)
            assertEquals(e2b.absolutePath, Gemma4SharedEngine.selectPreferredModel(listOf(File(tmpDir, "missing.litertlm"), e2b))?.absolutePath)
        } finally {
            Gemma4SharedEngine.clearFailures()
            tmpDir.deleteRecursively()
        }
    }
}
