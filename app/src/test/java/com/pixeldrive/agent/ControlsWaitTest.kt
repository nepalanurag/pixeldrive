package com.pixeldrive.agent

import com.pixeldrive.agent.ControlsWait.Result.*
import org.junit.Assert.assertEquals
import org.junit.Test

class ControlsWaitTest {
    private val wait = ControlsWait().apply { begin(100) }

    @Test fun connectedServiceStartsImmediatelyAndOnlyOnce() {
        assertEquals(READY, wait.advance(100, connected = true, enabled = true))
        assertEquals(IDLE, wait.advance(101, connected = true, enabled = true))
    }

    @Test fun enabledServiceResumesAfterRebindEvenAcrossRecreation() {
        assertEquals(WAIT, wait.advance(100, connected = false, enabled = true))
        val restored = ControlsWait(wait.deadline)
        assertEquals(WAIT, restored.advance(350, connected = false, enabled = true))
        assertEquals(READY, restored.advance(400, connected = true, enabled = true))
        assertEquals(IDLE, restored.advance(500, connected = true, enabled = true))
    }

    @Test fun disabledServiceNeedsSetupEvenIfItWasPreviouslyEnabled() {
        assertEquals(WAIT, wait.advance(100, connected = false, enabled = true))
        assertEquals(ENABLE, wait.advance(110, connected = false, enabled = false))
        assertEquals(IDLE, wait.advance(120, connected = true, enabled = true))
    }

    @Test fun repeatedCallbacksDoNotExtendWaitOrStartAfterTimeout() {
        val deadline = wait.deadline
        assertEquals(WAIT, wait.advance(deadline - 1, connected = false, enabled = true))
        assertEquals(TIMEOUT, wait.advance(deadline, connected = false, enabled = true))
        assertEquals(IDLE, wait.advance(deadline + 1, connected = true, enabled = true))
        wait.begin(deadline + 2)
        assertEquals(READY, wait.advance(deadline + 2, connected = true, enabled = true))
    }
}
