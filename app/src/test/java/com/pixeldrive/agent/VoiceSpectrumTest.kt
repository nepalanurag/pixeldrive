package com.pixeldrive.agent.system

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.sin

class VoiceSpectrumTest {
    private fun tone(rate: Int, hz: Int, peak: Int): ByteArray {
        val frames = rate / 25
        val pcm = ByteBuffer.allocate(frames * 2).order(ByteOrder.LITTLE_ENDIAN)
        repeat(frames) { pcm.putShort((peak * sin(2 * PI * hz * it / rate)).toInt().toShort()) }
        return pcm.array()
    }

    @Test fun pitchMovesFromLowToHighAtDeviceRates() {
        for (rate in listOf(16000, 32000, 44100, 48000, 96000)) {
            val meter = VoiceSpectrum(rate)
            listOf(280, 500, 1000, 1900, 3600).forEachIndexed { i, hz ->
                val levels = meter.add(tone(rate, hz, 5000))
                assertEquals(i, levels.indices.maxBy { levels[it] })
                assertTrue(levels[i] > .9)
                assertTrue(levels.all { it in 0.0..1.0 })
            }
        }
    }

    @Test fun ignoresQuietNoiseAndSettlesAfterSpeech() {
        val meter = VoiceSpectrum(48000)
        fun signal(peak: Int) = meter.add(tone(meter.rate, 500, peak)).max()
        assertEquals(0.0, signal(100), 0.0)
        val quiet = signal(400)
        assertTrue(quiet > 0 && quiet < signal(2400))
        assertEquals(0.0, signal(0), 0.0)
    }

    @Test fun combinesFourWebRtcBlocksPerUpdate() {
        val meter = VoiceSpectrum(48000)
        val block = ByteArray(480 * 2)
        repeat(3) { assertNull(meter.add(block)) }
        assertEquals(VoiceSpectrum.BANDS, meter.add(block).size)
        assertNull(meter.add(block))
    }
}
