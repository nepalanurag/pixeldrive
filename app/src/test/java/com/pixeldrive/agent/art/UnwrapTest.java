// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import org.junit.Test;

import static org.junit.Assert.*;

public class UnwrapTest {
    private final UnwrapMotion motion = new UnwrapMotion(1, false);
    private final UnwrapMotion.Frame frame = new UnwrapMotion.Frame();

    @Test public void partialTearCanBePickedUpOnEitherSide() {
        for (float turn : new float[]{0, 1.95f, 3.14f, -2.1f}) {
            UnwrapMotion m = new UnwrapMotion(1, false);
            m.resize(412, 829);
            m.layout(315, 179);
            m.advance(400, true);
            m.sample(frame);
            assertFalse(m.down(206, 414));
            m.move(206 + turn * frame.bag.radius / 1.9f, 414);
            m.up(0, 0);
            m.sample(frame);
            assertEquals(0, m.torn(), .001f);
            float x = frame.dotX, y = frame.dotY;
            assertTrue(m.down(x, y));
            m.advance(SetupTokens.SQUARE_MS, true);
            float end = 206 + frame.bag.radius * UnwrapMotion.END;
            m.move((x+end)/2, y);
            m.move(x, y);
            m.up(0,0);
            m.advance(3000, true);
            m.sample(frame);
            assertEquals(.5f, m.torn(), .001f);
            assertTrue(m.down(frame.dotX, frame.dotY));
            assertTrue(m.move(end, frame.dotY));
            assertTrue(m.opening());
            assertFalse(m.down(x, y));
        }
    }

    @Test public void introTapsAdvanceTheGreetingAndStillWaitForNext() {
        motion.open();
        motion.advance(350 + UnwrapMotion.INTRO, true);
        for (float cue : new float[]{UnwrapMotion.HI, UnwrapMotion.DESCRIPTION, UnwrapMotion.BUTTON}) {
            motion.advanceIntro();
            assertEquals(cue, motion.introTime(), .001f);
        }
        motion.advance(30000, true);
        assertFalse(motion.needsFrames());
        assertTrue(motion.done());
        assertEquals(UnwrapMotion.READ, motion.introTime(), .001f);
    }

    @Test public void accessibleActivationAndReducedMotionReachTheSameGreeting() {
        motion.resize(400, 700);
        motion.layout(270, 179);
        motion.open();
        motion.advance(182, true);
        assertTrue(motion.torn() > 0 && motion.torn() < 1);
        motion.advance(0, false);
        motion.sample(frame);
        assertTrue(motion.done());
        assertEquals(0, frame.bag.radius, 0);
        assertEquals(270, frame.cursor.y, .01f);
        motion.rest();
        motion.sample(frame);
        assertEquals(270, frame.cursor.y, .01f);
    }

    @Test public void theCursorLandsOnItsOutlineAndBouncesTwice() {
        motion.resize(412, 829);
        motion.layout(315, 179);
        motion.open();
        motion.advance(350 + SetupTokens.POUR_MS, true);
        float[] vertices = UnwrapMesh.cursor().vertices;
        int landings = 0;
        boolean grounded = false;
        while (motion.introTime() < 0) {
            motion.sample(frame);
            float[] r = frame.cursor.rotation;
            float bottom = 0;
            for (int i = 0; i < vertices.length; i += UnwrapMesh.STRIDE) {
                if (vertices[i+6] > .5f) continue;
                float y = r[1]*vertices[i] + r[4]*vertices[i+1] + r[7]*vertices[i+2];
                bottom = Math.max(bottom, -y*frame.squash / (1 + frame.taper*y));
            }
            float gap = (frame.floor - frame.cursor.y) / frame.cursor.radius - bottom;
            assertTrue("cursor penetrated the floor", gap > -.025f);
            if (frame.contact == 1) {
                assertTrue("cursor hovered on impact", gap < .025f);
                if (!grounded) landings++;
            }
            grounded = frame.contact == 1;
            motion.advance(1000f / 120, true);
        }
        assertEquals(3, landings);
    }

    @Test public void everyMeshHasFiniteNormalsAndValidTriangles() {
        for (UnwrapMesh m : new UnwrapMesh[]{UnwrapMesh.pouch(false), UnwrapMesh.pouch(true),
                UnwrapMesh.cursor(), UnwrapMesh.knot(), UnwrapMesh.tile()}) {
            for (short i : m.indices) assertTrue(Short.toUnsignedInt(i)*UnwrapMesh.STRIDE < m.vertices.length);
            for (float v : m.vertices) assertTrue(Float.isFinite(v));
        }
    }
}
