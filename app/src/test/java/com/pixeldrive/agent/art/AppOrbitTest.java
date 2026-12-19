package com.pixeldrive.agent.art;

import org.junit.Test;

import static org.junit.Assert.*;

/** Exercise the motion used for rendering and hit testing without a GL context. */
public class AppOrbitTest {
    private final AppOrbit orbit = new AppOrbit();
    private final UnwrapMotion.ObjectPose[] tiles = new UnwrapMotion.ObjectPose[AppOrbit.COUNT];

    public AppOrbitTest() {
        orbit.resize(400, 400);
        for (int i = 0; i < tiles.length; i++) tiles[i] = new UnwrapMotion.ObjectPose();
        advance(1.4f);
    }

    private void advance(float seconds) {
        while (seconds > 0) {
            float dt = Math.min(.01f, seconds);
            orbit.advance(dt, true);
            seconds -= dt;
        }
        orbit.sample(tiles);
    }

    @Test public void tilesCircleMascotAndStayInsideTheStage() {
        assertFalse(orbit.touch(200, 200));
        boolean inFront = false, behind = false;
        for (int step = 0; step < 240; step++) {
            advance(.1f);
            for (UnwrapMotion.ObjectPose tile : tiles) {
                assertTrue(tile.radius > 0);
                assertTrue(Math.hypot(tile.x - 200, tile.y - 200) > 95);
                assertTrue(Math.abs(tile.x - 200) + tile.radius < 200);
                assertTrue(Math.abs(tile.y - 200) + tile.radius < 200);
            }
            inFront |= tiles[0].z > 40;
            behind |= tiles[0].z < -40;
        }
        assertTrue(inFront && behind);
    }

    @Test public void tapFlipsOneTileAndFlickMovesTheRing() {
        AppOrbitTest idle = new AppOrbitTest();
        UnwrapMotion.ObjectPose tapped = tiles[0];
        assertTrue(orbit.touch(tapped.x, tapped.y));
        orbit.release(0, 0, true);
        advance(.14f);
        idle.advance(.14f);
        assertTrue(Math.abs(tapped.rotation[8] - idle.tiles[0].rotation[8]) > .7f);
        assertEquals(tiles[1].rotation[8], idle.tiles[1].rotation[8], .001f);
        assertTrue(orbit.touch(tapped.x, tapped.y));
        float dx = (tapped.y - 200) * .68f, dy = (200 - tapped.x) * .68f;
        orbit.drag(tapped.x + dx, tapped.y + dy);
        advance(.04f);
        float x = tapped.x, y = tapped.y;
        orbit.release(dx * 13, dy * 13, false);
        advance(.1f);
        assertTrue(Math.hypot(tapped.x - x, tapped.y - y) > 22);
        assertFalse(orbit.holding());
    }

    @Test public void reducedMotionShowsAllEightTilesAtRest() {
        orbit.advance(0, false);
        orbit.sample(tiles);
        for (UnwrapMotion.ObjectPose tile : tiles) assertTrue(tile.radius > 0);
        float x = tiles[0].x;
        orbit.advance(1, false);
        orbit.sample(tiles);
        assertEquals(x, tiles[0].x, 0);
    }
}
