package com.pixeldrive.agent.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class WarmConversationTest {
    private val goal = "open settings and scroll down"

    @Test fun warmConversationReusesWithinGoalUntilStepCap() {
        val tracker = WarmConversationTracker()
        assertFalse("first step has no warm conversation", tracker.decide(goal, 1).reuse)
        tracker.markConversation(goal)

        val second = tracker.decide(goal, 2)
        assertTrue("same goal reuses warm KV prefix across steps", second.reuse)
        tracker.markReused()
        assertEquals(1, tracker.reuseCount)

        assertTrue("step 5 stays inside the warm window", tracker.decide(goal, 5).reuse)
        val sixth = tracker.decide(goal, 6)
        assertFalse("step >= 6 resets to stay inside the context window", sixth.reuse)
        assertEquals("step_cap", sixth.resetReason)
        assertFalse(tracker.hasConversation)
    }

    @Test fun newGoalResetsWarmConversation() {
        val tracker = WarmConversationTracker()
        tracker.decide(goal, 1)
        tracker.markConversation(goal)
        assertTrue(tracker.decide(goal, 2).reuse)

        val nextGoal = tracker.decide("open camera", 1)
        assertFalse("a new goal must not reuse the old conversation", nextGoal.reuse)
        assertEquals("new_goal", nextGoal.resetReason)
        assertFalse(tracker.hasConversation)
        assertEquals("new_goal", tracker.lastResetReason)

        tracker.markConversation("open camera")
        assertTrue(tracker.decide("open camera", 2).reuse)
    }

    @Test fun generationErrorResetsWarmConversationAndNextStepStartsFresh() {
        val tracker = WarmConversationTracker()
        tracker.decide(goal, 1)
        tracker.markConversation(goal)
        tracker.onError()

        assertFalse(tracker.hasConversation)
        assertEquals("generation_error", tracker.lastResetReason)
        val afterError = tracker.decide(goal, 2)
        assertFalse("first step after an error must create a fresh conversation", afterError.reuse)
    }

    @Test fun reuseFailureResetsForFreshRetry() {
        val tracker = WarmConversationTracker()
        tracker.decide(goal, 1)
        tracker.markConversation(goal)
        tracker.onReuseFailure()
        assertFalse(tracker.hasConversation)
        assertEquals("generation_error", tracker.lastResetReason)
        assertFalse(tracker.decide(goal, 2).reuse)

        tracker.markConversation(goal)
        assertTrue("same goal still reuses warm conversation on the next turn", tracker.decide(goal, 3).reuse)
    }

    @Test fun resetRequestCoversNewGoalAndEngineRelease() {
        val tracker = WarmConversationTracker()
        tracker.markConversation(goal)
        tracker.onResetRequested("new_goal")
        assertFalse(tracker.hasConversation)
        assertEquals("new_goal", tracker.lastResetReason)
        val first = tracker.decide(goal, 1)
        assertFalse(first.reuse)

        tracker.markConversation(goal)
        tracker.onResetRequested("engine_release")
        assertFalse(tracker.hasConversation)
        assertEquals("engine_release", tracker.lastResetReason)
    }

    @Test fun preOpenedCompoundGoalStartsFreshAtStepTwoAndReusesWarmCache() {
        val tracker = WarmConversationTracker()
        val compoundGoal = "open settings and turn on dark mode"
        // Pre-opened compound goal starts with history = ["1. open_app Settings -> ok"], so first agent stepNumber = 2.
        val first = tracker.decide(compoundGoal, stepNumber = 2)
        assertFalse("first model call after pre-open must send the full prompt", first.reuse)
        tracker.markConversation(compoundGoal)

        val second = tracker.decide(compoundGoal, stepNumber = 3)
        assertTrue("subsequent step reuses warm KV prefix with delta prompt", second.reuse)
        tracker.markReused()
        assertEquals(1, tracker.reuseCount)

        assertTrue(tracker.decide(compoundGoal, stepNumber = 5).reuse)
        val capped = tracker.decide(compoundGoal, stepNumber = 6)
        assertFalse("step >= 6 resets to stay inside token budget", capped.reuse)
        assertEquals("step_cap", capped.resetReason)
    }
}
