package com.pixeldrive.agent.system

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs

class VoiceBarsTest {
    private val silence = DoubleArray(VoiceSpectrum.BANDS)
    private val peak = doubleArrayOf(0.0, 0.0, 1.0, 0.0, 0.0)

    @Test fun briefPeakRisesSmoothlyAndSettlesInSilence() {
        val bars = VoiceBars()
        assertFalse(bars.level(silence, 0))
        assertTrue(bars.level(peak, 1000))
        assertEquals(0f, bars.heights[2], 0f)
        assertTrue(bars.advance(1016))
        assertTrue(bars.heights[2] in 0.01f..0.2f)
        bars.advance(1040)
        val atRelease = bars.heights[2]
        // One 40 ms sample. Reversing the target should preserve the upward velocity.
        assertFalse(bars.level(silence, 1040))
        assertTrue(bars.advance(1056))
        assertTrue(bars.heights[2] > atRelease)
        assertTrue(bars.advance(1076))
        assertTrue(bars.heights[2] in 0.2f..0.3f)
        assertTrue(bars.advance(1160))
        assertTrue(bars.heights[2] < atRelease)
        assertFalse(bars.advance(1400))
        assertTrue(bars.heights.all { it == 0f })
        assertFalse(bars.level(silence, 1440))
    }

    @Test fun motionIsIndependentOfDisplayFrameRate() {
        fun sample(interval: Long): FloatArray {
            val bars = VoiceBars()
            bars.level(doubleArrayOf(1.0, .5, 0.0, .25, .75), 0)
            for (ms in 1L..128L) {
                if (ms == 40L) bars.level(doubleArrayOf(1.0, .5, 0.0, 1.0, 0.0), ms)
                if (ms % interval == 0L) bars.advance(ms)
            }
            return bars.heights
        }
        val heights = sample(16)
        assertArrayEquals(heights, sample(8), .0001f)
        assertArrayEquals(heights, sample(32), .0001f)
        assertTrue(heights[0] in 0.6f..0.8f)
        assertEquals(heights[0] / 2, heights[1], .0001f)
        assertEquals(0f, heights[2], 0f)
    }

    @Test fun growthAndShrinkageStaySmoothAndStopAtRest() {
        val bars = VoiceBars()
        fun transition(start: Long, levels: DoubleArray) {
            val target = levels[2].toFloat()
            assertTrue(bars.level(levels, start))
            // At 60 Hz even a full-scale change should travel less than 13% in one frame.
            for (frame in 1..25) {
                val previous = bars.heights[2]
                bars.advance(start + frame * 17L)
                val height = bars.heights[2]
                assertTrue(height in 0f..1f)
                assertTrue(abs(height - previous) < .13f)
                if (frame == 12) assertTrue(abs(height - target) in 0.05f..0.15f)
            }
            assertEquals(target, bars.heights[2], 0f)
            assertFalse(bars.advance(start + 450))
            assertFalse(bars.level(levels, start + 480))
        }
        transition(0, peak)
        transition(5000, silence)
    }
}
