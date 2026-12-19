package com.pixeldrive.agent.agent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CoordinatesAndFrameGateTest {
    private val portrait = ScreenGeometry(0, 0, 1080, 2400, rotation = 0)
    private val landscape = ScreenGeometry(0, 0, 2400, 1080, rotation = 1)
    private val cutout = ScreenGeometry(0, 0, 1440, 3120, rotation = 0, cutoutTop = 120)
    private val imeOpen = ScreenGeometry(0, 0, 1080, 2400, rotation = 0, imeHeight = 900)

    @Test fun portraitMappingMatchesNormalized1000() {
        assertEquals(IntPoint(0, 0), CoordinateMapper.toPixels(0, 0, portrait))
        assertEquals(IntPoint(1079, 2399), CoordinateMapper.toPixels(1000, 1000, portrait))
        assertEquals(IntPoint(539, 1199), CoordinateMapper.toPixels(500, 500, portrait))
        assertNull(CoordinateMapper.toPixels(-1, 500, portrait))
        assertNull(CoordinateMapper.toPixels(500, 1001, portrait))
        val n = CoordinateMapper.toNormalized(540, 1200, portrait)!!
        assertEquals(500, n.x)
        assertEquals(500, n.y)
        assertNull(CoordinateMapper.toNormalized(-1, 5, portrait))
    }

    @Test fun landscapeCutoutAndOpenImeStayInsideBounds() {
        val l = CoordinateMapper.toPixels(1000, 1000, landscape)!!
        assertEquals(2399, l.x)
        assertEquals(1079, l.y)
        val c = CoordinateMapper.toPixels(500, 0, cutout)!!
        assertTrue(c.y >= 120)
        assertTrue(CoordinateMapper.contains(c, cutout))
        val i = CoordinateMapper.toPixels(500, 700, imeOpen)!!
        assertTrue(CoordinateMapper.contains(i, imeOpen))
        // Round trip survives rotation.
        val p = CoordinateMapper.toPixels(250, 750, landscape)!!
        val back = CoordinateMapper.toNormalized(p.x, p.y, landscape)!!
        assertTrue(kotlin.math.abs(back.x - 250) <= 1)
        assertTrue(kotlin.math.abs(back.y - 750) <= 1)
    }

    @Test fun captureGuardRejectsPackageBoundsAndRotationMismatch() {
        val capture = CaptureState("com.example.app", portrait, rotation = 0)
        assertTrue(CaptureGuard.canDispatch("com.example.app", portrait, capture))
        assertFalse(CaptureGuard.canDispatch("com.other.app", portrait, capture))
        assertFalse(CaptureGuard.canDispatch("com.example.app", landscape, capture))
        assertFalse(CaptureGuard.canDispatch("com.example.app", ScreenGeometry(0, 0, 1080, 2200), capture))
        assertFalse(CaptureGuard.canDispatch("com.example.app", portrait, null))
        assertFalse(CaptureGuard.canDispatch(null, portrait, capture))
        assertFalse(CaptureGuard.canDispatch("com.example.app", portrait, capture.copy(rotation = 1)))
    }

    @Test fun frameDiffGateSettlesStaticFramesAndDetectsChange() {
        val gate = FrameDiffGate(pixelThreshold = 24, minChangedFraction = 0.003, settleFrames = 2)
        val a = ByteArray(512) { 40 }
        val b = ByteArray(512) { 40 }.apply { for (i in 0 until 10) this[i] = 120 }
        assertEquals(GateResult.CHANGED, gate.submit(a)) // first frame establishes baseline
        assertEquals(GateResult.UNCHANGED, gate.submit(a))
        assertEquals(GateResult.SETTLED, gate.submit(a))
        assertEquals(GateResult.CHANGED, gate.submit(b)) // screen changed
        assertEquals(GateResult.UNCHANGED, gate.submit(b))
        assertEquals(GateResult.SETTLED, gate.submit(b))
        // One-pixel noise below minChangedFraction stays settled.
        val noisy = b.copyOf().apply { this[511] = 100 }
        assertEquals(GateResult.SETTLED, gate.submit(noisy))
        gate.reset()
        assertEquals(GateResult.CHANGED, gate.submit(noisy))
    }

    @Test fun grayDownscaleUsesLuma() {
        val pixels = IntArray(4) { 0xFFFF0000.toInt() } // red
        val gray = FrameDiffGate.grayFromArgb(pixels, 2, 2, 1, 1)
        assertArrayEquals(byteArrayOf(76.toByte()), gray)
        val white = IntArray(4) { 0xFFFFFFFF.toInt() }
        assertEquals(255.toByte(), FrameDiffGate.grayFromArgb(white, 2, 2, 1, 1)[0])
    }
}
