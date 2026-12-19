// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import static java.lang.Math.*;
import static com.pixeldrive.agent.art.UnwrapMotion.ease;

/** One orbit for the whole ring. Hit testing only selects which double-sided tile to flip on a tap. */
final class AppOrbit {
    static final int COUNT = 8;
    private static final float TAU = (float)(2 * PI);
    private float cx, cy, radius, lastX, lastY;
    private boolean animated;
    private final Tile[] tiles = new Tile[COUNT];
    private float time, phase, speed, tilt, tiltSpeed, direction = -1, bank;
    private boolean onRing;
    private int pressed;
    private float tangentX, tangentY;

    AppOrbit() {
        for (int i = 0; i < tiles.length; i++) tiles[i] = new Tile();
    }

    void resize(int w, int h) {
        cx = w * .5f;
        cy = h * .5f;
        radius = min(w, h) * .186f;
    }

    boolean holding() { return onRing; }

    boolean touch(float px, float py) {
        if (radius <= 0) return false;
        float x = lastX = (px - cx) / radius, y = lastY = (cy - py) / radius;
        double distance = hypot(x, y);
        float front = -10;
        pressed = -1;
        for (int i = 0; i < tiles.length; i++) {
            Tile t = tiles[i];
            if (t.size < .2f || hypot(t.shownX - x, t.shownY - y) > t.size * 1.18f || t.z <= front) continue;
            if (t.z < 0 && distance < .91) continue;
            front = t.z;
            pressed = i;
        }
        onRing = pressed >= 0 || (distance >= 1 && distance <= 2.37);
        if (onRing) {
            float r = max(.4f, (float) distance);
            tangentX = -y / r;
            tangentY = x / r;
        }
        return onRing;
    }

    void drag(float px, float py) {
        speed = tiltSpeed = 0;
        float fromX = lastX, fromY = lastY;
        float x = lastX = (px - cx) / radius, y = lastY = (cy - py) / radius;
        float angle = (float) atan2(fromX*y - fromY*x, fromX*x + fromY*y);
        float r = (float) hypot(x,y), previous = (float) hypot(fromX,fromY);
        // Near the centre the polar angle is unstable. Let a straight swipe continue through it.
        float around = ease(.3f, .85f, min(r,previous));
        turn(around*angle + (1-around)*(x-fromX)*.62f, (r-previous)*.55f);
        if (r > .6f) {
            tangentX = -y/r;
            tangentY = x/r;
        }
    }

    private void turn(float angle, float lean) {
        phase += clamp(angle, -.66f, .66f);
        tilt = clamp(tilt + lean, -.95f, .95f);
    }

    private void toss(float vx, float vy) {
        speed = clamp(vx * .62f, -7.4f, 7.4f);
        if (abs(speed) > .35f) direction = signum(speed);
        tiltSpeed = clamp(vy * .84f, -4, 4);
    }

    void release(float pixelsX, float pixelsY, boolean tap) {
        float vx = pixelsX / radius, vy = -pixelsY / radius;
        if (tap && pressed >= 0) tiles[pressed].spin += TAU;
        else if (!tap && hypot(vx, vy) > .1) {
            float along = tangentX*vx + tangentY*vy;
            // A flick through the diameter still gives the ring a push.
            if (abs(along) < .25f * hypot(vx,vy)) along = abs(vx) > abs(vy) ? vx : vy;
            toss(along, tangentY*vx - tangentX*vy);
        }
        onRing = false;
    }

    private static float clamp(float value, float low, float high) {
        return max(low, min(high, value));
    }

    void advance(float dt, boolean animate) {
        animated = animate;
        if (!animate) {
            speed = tilt = tiltSpeed = time = phase = bank = 0;
        } else {
            time += dt;
            float drag = (float) exp(-1.44f * dt);
            phase = (phase + direction * .29f * dt + speed * (1 - drag) / 1.44f) % TAU;
            speed *= drag;
            bank += (.3f * speed - bank) * (1 - (float) exp(-12 * dt));
            tiltSpeed -= (9 * tilt + 4 * tiltSpeed) * dt;
            tilt = clamp(tilt + tiltSpeed * dt, -.95f, .95f);
        }
        float angle = .29f + .12f * (float) sin(.53f * time) + .56f * tilt;
        float incline = .55f + .12f * (float) cos(.76f * time) + .49f * tilt;
        float cosA = (float) cos(angle), sinA = (float) sin(angle);
        for (int i = 0; i < tiles.length; i++) {
            Tile t = tiles[i];
            float a = phase + TAU * (.29f - (float)i / COUNT);
            float stretch = 1.85f + .07f * (float) sin(i + time);
            float x = stretch * (float) cos(a), y = stretch * (float) sin(a);
            t.z = -y * (float) sin(incline);
            y *= (float) cos(incline);
            t.x = x*cosA - y*sinA;
            t.y = x*sinA + y*cosA;
            t.spin = animate ? t.spin * (float) exp(-4.8f * dt) : 0;
        }
    }

    void sample(UnwrapMotion.ObjectPose[] out) {
        float entrance = animated ? time / 1.04f : 2;
        for (int i = 0; i < tiles.length; i++) {
            Tile t = tiles[i];
            float u = entrance - .044f * i;
            float fly = ease(.12f, .63f, u) + .065f * (ease(.53f,.7f,u) - ease(.7f,.92f,u));
            float turn = (float) sin(time * .77f + i * 5) * .38f + bank;
            // A different tile slowly turns over at each beat. Both faces carry the same mark.
            float beat = (time * .48f + .8f + i * .125f) % 2;
            if (time > 0) turn += .5f * TAU * (ease(.86f, 1.14f, beat) + ease(1.72f, 2, beat));
            t.size = (.428f + .041f * t.z) * fly;
            t.shownX = t.x * fly;
            t.shownY = t.y * fly;
            out[i].place(cx + radius * t.shownX, cy - radius * t.shownY, radius * t.size,
                turn + t.spin + (1 - fly) * 2, .24f * (float) sin(i * 3.2f + time),
                .225f * (float) cos(1.6f * i + time * .9f) - .10f * t.x);
            out[i].z = radius * (t.z * fly - (1 - fly) * 1.2f);
        }
    }

    private static final class Tile {
        float x, y, z, size, spin, shownX, shownY;
    }
}
