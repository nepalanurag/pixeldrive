package com.pixeldrive.agent.system

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs

class CursorIdleTest {
    @Test fun rocksSmoothlyAcrossTheLoopAndResetsWhenHidden() {
        val idle = CursorIdle()
        assertEquals(0f, idle.angle(0), 0f)
        assertEquals(-3.5f, idle.angle(1200), .001f)
        assertEquals(3.5f, idle.angle(3600), .001f)
        for (ms in 500L..5300L) {
            assertTrue(abs(idle.angle(ms)) < 4f)
            assertTrue(abs(idle.angle(ms) - idle.angle(ms - 1)) < .007f)
        }
        idle.move(5000, 200)
        idle.reset()
        assertEquals(0f, idle.angle(0), 0f)
        assertEquals(CursorIdle().angle(600), idle.angle(600), 0f)
    }

    @Test fun glidesAndTapsEaseOutAndBackEvenWhenInterrupted() {
        val idle = CursorIdle()
        fun move(at: Long, duration: Long) {
            val pose = idle.angle(at)
            val previous = idle.angle(at - 1)
            idle.move(at, duration)
            assertEquals(pose, idle.angle(at), 0f)
            assertEquals(pose - previous, idle.angle(at + 1) - pose, .002f)
        }
        move(550, 200)
        assertEquals(CursorIdle().angle(625) * .5f, idle.angle(625), .001f)
        move(625, 190)
        assertEquals(0f, idle.angle(700), 0f)
        assertEquals(0f, idle.angle(1000), 0f)
        move(1300, 100)
        assertEquals(0f, idle.angle(1500), 0f)
        assertTrue(abs(idle.angle(1650)) < .02f)
        assertEquals(CursorIdle().angle(2120), idle.angle(2120), .001f)
    }
}
