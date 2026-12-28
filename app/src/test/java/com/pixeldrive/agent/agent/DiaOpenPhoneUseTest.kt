package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DiaOpenPhoneUseTest {

    @Test fun focusInputRankerPrioritizesFocusedThenNearestThenReadingOrder() {
        val candidates = listOf(
            FocusInputRanker.EditableCandidate(index = 0, isFocused = false, centerX = 500, centerY = 100, top = 80, left = 100),
            FocusInputRanker.EditableCandidate(index = 1, isFocused = false, centerX = 500, centerY = 600, top = 580, left = 100),
            FocusInputRanker.EditableCandidate(index = 2, isFocused = true, centerX = 500, centerY = 900, top = 880, left = 100),
        )
        // Focused always wins even if farther from last tap.
        assertEquals(2, FocusInputRanker.pickBest(candidates, lastTapX = 500, lastTapY = 100)?.index)

        // When none is focused, nearest to last tap wins.
        val unfocused = candidates.map { it.copy(isFocused = false) }
        assertEquals(1, FocusInputRanker.pickBest(unfocused, lastTapX = 510, lastTapY = 590)?.index)

        // When no last tap point exists, reading order (top, left) wins.
        assertEquals(0, FocusInputRanker.pickBest(unfocused, null, null)?.index)
    }

    @Test fun searchInAppMacroParsesInAppQueriesAndSkipsMapsAndMenus() {
        assertEquals("lofi beats", SearchInAppMacro.parse("search for lofi beats")?.query)
        assertEquals("coffee", SearchInAppMacro.parse("find coffee in this app")?.query)
        assertNull(SearchInAppMacro.parse("find Starbucks on Google Maps"))
        assertNull(SearchInAppMacro.parse("show me the menu"))
        assertNull(SearchInAppMacro.parse("search for cats and open first"))
    }

    @Test fun appTipsProviderInjectsOncePerPackageAndStaysTargeted() {
        val tracker = AppTipsProvider.Tracker()
        val firstMaps = tracker.consume("com.google.android.apps.maps")
        assertNotNull(firstMaps)
        assertTrue(firstMaps!!.contains("Menu tab"))
        assertNull(tracker.consume("com.google.android.apps.maps"))

        val firstWa = tracker.consume("com.whatsapp")
        assertNotNull(firstWa)
        assertTrue(firstWa!!.contains("chat header"))
        assertTrue(firstWa.contains("Search or New chat"))
        assertNull(tracker.consume("com.whatsapp"))

        assertNotNull(tracker.consume("com.android.settings"))
        assertNull(tracker.consume("com.example.unknownapp"))
        tracker.reset()
        assertNotNull(tracker.consume("com.whatsapp"))
    }

    @Test fun screenStabilityRequiresTwoIdenticalNonEmptySignatures() {
        assertFalse(ScreenStabilityPolicy.isStable(null, "sigA"))
        assertFalse(ScreenStabilityPolicy.isStable("", ""))
        assertFalse(ScreenStabilityPolicy.isStable("sigA", "sigB"))
        assertTrue(ScreenStabilityPolicy.isStable("sigA", "sigA"))
    }

    @Test fun proceduralTrajectoryRequiresConcreteStepsForReplay() {
        val nonReplayable = ProceduralTrajectory(
            packageName = "com.android.settings",
            appVersion = "",
            intentTemplate = "open Dark theme",
            screenSignature = "settings",
            steps = listOf("Done"),
        )
        assertFalse(nonReplayable.hasReplayableSteps())

        val replayable = nonReplayable.copy(steps = listOf("tap:Display & touch", "tap:Dark theme"))
        assertTrue(replayable.hasReplayableSteps())
        assertFalse(replayable.isDrifted())
        assertTrue(replayable.copy(failures = 2, successes = 1).isDrifted())
    }
}
