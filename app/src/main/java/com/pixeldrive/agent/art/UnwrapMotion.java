// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import static java.lang.Math.*;

/** One clock for the gesture, the two pieces of foil and the cursor. Positions are screen pixels, rotations radians.
 *  The tear belongs to the pouch: lifting a finger leaves a cut and a new place to pick it up. */
final class UnwrapMotion {
    static final float SEAM = .79f, START = -.88f, END = .93f;
    static final float FLIGHT = SetupTokens.POUR_MS + SetupTokens.STAND_MS;
    static final float INTRO = FLIGHT + SetupTokens.FLY_MS;
    // Each hold starts after the previous fade is complete. Taps seek these same cues.
    static final float HI = SetupTokens.INTRO_PAUSE_MS;
    static final float DESCRIPTION = HI + SetupTokens.REVEAL_MS + SetupTokens.GREETING_HOLD_MS;
    static final float BUTTON = DESCRIPTION + SetupTokens.REVEAL_MS + SetupTokens.DESCRIPTION_HOLD_MS;
    static final float READ = BUTTON + SetupTokens.REVEAL_MS;
    private static final float HOLD = INTRO + READ;
    private static final float FOIL_GONE = 1.14f;
    private static final float PI_F = (float) PI;
    private final float dp;
    private final Frame hit = new Frame();
    private float cx, cy, radius, floor, introY, introRadius;
    private static final float TURN = 1.9f, TILT = 1.5f, MAX_TILT = 1.14f;
    private float clock, idleTime, yaw = -.38f, pitch = .09f, roll = -.048f;
    private float spin, tiltSpeed, direction = 1;
    private float gripX, gripY, gripCut, squareAt, squareYaw, squarePitch, squareRoll, face;
    private boolean holding, tearing, square;
    private final boolean floating;
    private float cut;
    private float elapsed = -1, sweep, skipped;

    UnwrapMotion(float density, boolean floating) {
        dp = density;
        this.floating = floating;
        if (floating) {
            rest();
            yaw = pitch = 0;
        }
    }

    float angularSpeed() { return spin; }
    float age() { return idleTime * .001f; }
    void replay() { idleTime = 0; }

    void resize(int width, int height) {
        cx = width * .5f;
        cy = height * .51f;
        radius = min(SetupTokens.SIZE_UNWRAP * dp * .5f, min(width * .37f, height * .265f));
        floor = height * .88f;
    }

    /** Measured by the page, independently of GL surface creation and font scaling. */
    void layout(float middleY, float diameter) {
        introY = middleY;
        introRadius = diameter * .5f / .92f;
    }

    boolean opening() { return elapsed >= 0; }
    boolean needsFoil() { return !floating && elapsed < SetupTokens.POUR_MS * FOIL_GONE + sweep; }
    private float end() { return HOLD + sweep; }
    boolean done() { return elapsed >= end(); }
    boolean needsFrames() { return floating || !done(); }
    boolean holding() { return holding; }
    boolean landed() { return elapsed >= SetupTokens.POUR_MS + sweep; }
    float torn() { return cut; }
    float introTime() { return elapsed - sweep - INTRO; }

    void rest() {
        elapsed = end();
        cut = 1;
    }

    void advanceIntro() {
        float t = introTime();
        if (t < 0 || t >= BUTTON) return;
        float cue = t < HI ? HI : t < DESCRIPTION ? DESCRIPTION : BUTTON;
        skipped += cue - t;
        elapsed = INTRO + sweep + cue;
    }

    /** A grip on the seam gives haptic feedback. A grip on the body just holds the rotation. */
    boolean down(float x, float y) {
        if (radius <= 0) return false;
        if (floating) {
            if (introRadius <= 0) return false;
            sample(hit);
            if (hypot(x - hit.cursor.x, y - hit.cursor.y) > introRadius + 12 * dp) return false;
            grabCursor(x, y);
            return false;
        } else {
            if (opening()) return false;
            sample(hit);
        }
        holding = true;
        spin = tiltSpeed = 0;
        gripX = x; gripY = y; gripCut = cut;
        tearing = hypot(hit.dotX - x, hit.dotY - y) <= SetupTokens.SIZE_TEAR_TARGET * dp * .5f;
        if (tearing && !square) align();
        return tearing;
    }

    private void grabCursor(float x, float y) {
        yaw %= 2 * PI_F;
        holding = true;
        spin = tiltSpeed = 0;
        gripX = x;
        gripY = y;
    }

    private void align() {
        square = true;
        squareAt = clock;
        squareYaw = yaw; squarePitch = pitch; squareRoll = roll;
        face = round(yaw / PI_F) * PI_F;   // the near side, even when the back is facing us
    }

    /** Only crossing the far seam starts the reveal. */
    boolean move(float x, float y) {
        if (!holding) return false;
        if (tearing) {
            // The dot may move left as an edge-on bag squares up. Keep the grip and aim for the right seam.
            float travel = max(dp * 12, cx + END * radius - gripX);
            if (cut == 0 && x - gripX < dp * 5) return false;  // a press with a little jitter still allows orbit
            float drag = clamp((x - gripX) / travel);
            cut = max(cut, mix(gripCut, 1, drag));
            if (cut >= .965f) { open(); return true; }
        } else if (floating || cut == 0) {
            square = false;
            float size = floating ? introRadius : radius;
            yaw += (x - gripX) * TURN / size;
            pitch = max(-MAX_TILT, min(MAX_TILT, pitch + (y - gripY) * TILT / size));
            gripX = x; gripY = y;
        }
        return false;
    }

    /** VelocityTracker supplies the finger's release velocity in pixels per second, including batched moves. */
    void up(float vx, float vy) {
        if (holding && !tearing && !square && (floating || cut == 0)) {
            float size = floating ? introRadius : radius;
            float limit = floating ? 20 : 17;
            spin = max(-limit, min(limit, vx * TURN / size));
            tiltSpeed = max(-7, min(7, vy * TILT / size));
            if (floating) {
                // Aim for the whole turn nearest the projected stopping point, in either direction.
                float turn = 2 * PI_F;
                face = round((yaw + spin * .5f) / turn) * turn;
            } else if (abs(spin) > .4f) direction = signum(spin);
        }
        holding = false;
        tearing = false;
    }

    /** Keyboard and accessibility activation sweep the remaining seam automatically. */
    void open() {
        if (opening()) return;
        if (!square) align();
        up(0, 0);
        gripCut = cut;
        sweep = (1 - cut) * 350;
        elapsed = 0;
    }

    void advance(float ms, boolean animate) {
        if (floating) {
            advanceIdle(ms, animate);
            return;
        }
        if (done()) return;
        if (animate) clock += ms;
        if (opening()) {
            elapsed = animate ? min(end(), elapsed + ms) : end();
            cut = mix(gripCut, 1, ease(0, 90 + sweep, elapsed));
        }
        if (square) {
            float s = animate ? ease(0, SetupTokens.SQUARE_MS, clock - squareAt) : 1;
            yaw = mix(squareYaw, face, s);
            pitch = squarePitch * (1 - s);
            roll = squareRoll * (1 - s);
            if (!holding && !opening() && cut == 0 && clock - squareAt > 2200) square = false;
        } else if (!holding && animate) {
            float dt = ms * .001f, t = clock * .001f;
            // Integrate the slowing spin over the whole frame. Keep coasting in the direction of the toss.
            float target = direction * (.16f + .52f * sq((float) sin(yaw)));
            float drag = 1.65f, lost = (spin - target) * (1 - (float) exp(-drag * dt));
            yaw = (yaw + target * dt + lost / drag) % (2 * PI_F);
            spin -= lost;
            level(.12f * (float) cos(t * 1.1f), dt);
            roll = mix(roll, -.043f * (float) cos(t * .81f), min(1, 3 * dt));
        }
    }

    /** Tilt has stops. A critically damped spring carries a diagonal flick back to upright. */
    private void level(float rest, float dt) {
        float offset = pitch - rest;
        float drift = (tiltSpeed + 5 * offset) * dt, decay = (float) exp(-5 * dt);
        pitch = rest + (offset + drift) * decay;
        tiltSpeed = (tiltSpeed - 5 * drift) * decay;
        if (abs(pitch) > MAX_TILT) { pitch = copySign(MAX_TILT, pitch); tiltSpeed = 0; }
    }

    private void advanceIdle(float ms, boolean animate) {
        if (!animate) {
            clock = spin = tiltSpeed = 0; idleTime = 2000;
            if (!holding) yaw = pitch = face = 0;
            return;
        }
        idleTime += ms; // He still breathes and blinks while held.
        if (holding) return;
        clock += ms;
        // Carry the release velocity into the turn. Solve the damped spring over the whole frame
        // so a fast flick travels just as far on a 60 Hz display as it does at 120 Hz.
        float dt = ms * .001f, rate = 3.6f;
        float offset = yaw - face, drift = (spin + rate * offset) * dt, decay = (float) exp(-rate * dt);
        yaw = face + (offset + drift) * decay;
        spin = (spin - rate * drift) * decay;
        level(0, dt);
    }

    static final class ObjectPose {
        final float[] rotation = new float[9];
        float x, y, z, radius, yaw, pitch, roll;
        void place(float centerX, float centerY, float size, float turn, float tilt, float lean) {
            x = centerX; y = centerY; z = 0; radius = size;
            yaw = turn; pitch = tilt; roll = lean;
            // Rz Rx Ry, columns in GL order. Projection of the grip uses these very columns.
            float a = (float) cos(turn), b = (float) sin(turn), c = (float) cos(tilt), d = (float) sin(tilt);
            float e = (float) cos(lean), f = (float) sin(lean);
            rotation[0] = e*a - f*d*b; rotation[1] = f*a + e*d*b; rotation[2] = -c*b;
            rotation[3] = -f*c; rotation[4] = e*c; rotation[5] = d;
            rotation[6] = e*b + f*d*a; rotation[7] = f*b - e*d*a; rotation[8] = c*a;
        }
    }

    /** Filled in place on the render thread. The UI thread also samples it for hit testing. */
    static final class Frame {
        final ObjectPose bag = new ObjectPose(), cursor = new ObjectPose();
        float focal, floor, dotX, dotY, dotRadius, pulse, cut, tip, side, strip, mouth, light, glow, contact;
        float squash, taper, bend, eyes, rightEye, lookX, lookY;
    }

    void sample(Frame f) {
        f.focal = max(1, 7 * radius);
        if (floating) {
            f.bag.radius = f.dotRadius = 0;
            f.light = 1;
            f.floor = introY + introRadius;
            idle(f);
            return;
        }
        float time = max(0, elapsed - sweep);
        float pour = time / SetupTokens.POUR_MS;
        float turn = ease(.16f, .60f, pour), lift = ease(.10f, .52f, pour);
        float away = ease(.68f, FOIL_GONE, pour);
        float bob = .026f * (float) sin(clock * .002f) * (square ? 1 - ease(0, SetupTokens.SQUARE_MS, clock - squareAt) : 1);
        // The pouch dips under his weight for an instant before the lip lets go.
        float tug = pulse(pour, .505f, .642f, .765f);
        float height = mix(cy, radius * 1.12f, lift) + (bob + .11f * tug) * radius;
        float lean = .19f * turn + .58f * away - .16f * (float) sin(PI * turn) - .07f * tug;
        float tilt = 2.93f * turn + .12f * (float) sin(2 * PI * turn);
        f.floor = floor;
        f.glow = 1 - ease(.42f, .74f, (time - FLIGHT) / SetupTokens.FLY_MS);
        f.cut = cut;
        f.side = cos(square ? face : yaw) < 0 ? -1 : 1;
        f.strip = ease(.065f, .39f, pour);
        f.mouth = ease(.04f, .47f, pour) + .09f * tug;
        f.bag.place(cx - radius * (.15f * turn + .85f * away), height - radius * 2.8f * away,
            radius * (1 - .17f * lift), yaw + .28f * (float) sin(PI * turn), pitch + tilt, roll + lean);

        float[] r = f.bag.rotation;
        // Ease through the middle of the seal at the instant the near face changes.
        float grip = mix(START, END, cut);
        // Start at the notch, follow the grip and tear through the last bit of weld only on release.
        f.tip = mix(-1, grip + .055f, ease(0, .10f, cut)) + .15f * ease(.96f, 1, cut);
        float u = grip * f.side * ease(0, .18f, abs((float) cos(yaw)));
        float x = UnwrapMesh.filmX(u, SEAM), yGrip = UnwrapMesh.filmY(u, SEAM), z = UnwrapMesh.filmZ(u, SEAM, f.side);
        float k = radius / (1 - radius * (r[2]*x + r[5]*yGrip + r[8]*z) / f.focal);
        f.dotX = f.bag.x + k * (r[0]*x + r[3]*yGrip + r[6]*z);
        f.dotY = f.bag.y - k * (r[1]*x + r[4]*yGrip + r[7]*z);
        f.dotRadius = opening() ? 0 : dp * SetupTokens.SIZE_TEAR_DOT * .5f;
        f.pulse = (clock % 1420) / 1420;
        if (away >= 1) f.bag.radius = 0;
        f.cursor.radius = 0;
        f.contact = 0;
        if (pour < .12f) return;

        // The cursor stays small in the foil. The lip lets go just before he tumbles into the light.
        float free = ease(.62f, .835f, pour);
        float size = radius * mix(.246f, .50f, free);
        f.light = .48f + .52f * free;
        if (pour < 1) {
            fall(f, pour, height, turn, free, size);
        } else if (time < FLIGHT) {
            recover(f, (time - SetupTokens.POUR_MS) / SetupTokens.STAND_MS, size);
        } else if (time < INTRO) {
            fly(f, (time - FLIGHT) / SetupTokens.FLY_MS, size);
        } else {
            introduce(f, introTime());
        }
        // In flight the centre follows its own path, independent of the body's changing outline.
        // Only the floor can push that path up. The contact shadow follows the resulting air gap.
        ObjectPose e = f.cursor;
        float ground = floor - e.radius * UnwrapMesh.support(e.rotation, f.squash, f.taper);
        e.y = min(ground, e.y);
        f.contact = contact(ground - e.y, e.radius);
    }

    private static float contact(float gap, float size) { return 1 / (1 + 2.8f * gap / max(1, size)); }

    private static final float LAND_X = -.28f, LAND_ROLL = 1.03f, LAND_YAW = -.38f, LAND_PITCH = .26f;
    private static final float HEAD_TILT = .115f;

    private void fall(Frame f, float pour, float height, float turn, float free, float size) {
        float t = clamp((pour - .43f) / .57f);
        float travel = .78f * sq(clamp(t / .44f));
        float[] r = f.bag.rotation;
        float inside = radius * (-.15f * turn + .83f * r[3] * travel);
        float x = mix(inside, size * (LAND_X + .84f * (1 - t)), free);
        float lip = pulse(pour, .55f, .695f, .78f);
        float falling = ease(.82f, 1, pour);
        f.squash = 1 + .22f * lip - .105f * pulse(pour, .70f, .78f, .86f) + .23f * falling;
        f.taper = .14f * lip + .055f * falling;
        f.bend = .055f * falling;
        f.eyes = f.rightEye = 1 + .19f * free - 1.08f * ease(.93f, .995f, pour);
        f.lookX = f.lookY = 0;
        float y = mix(height, floor - 1.17f * size, sq(t));
        f.cursor.place(cx + x, y, size, mix(-2.72f, LAND_YAW, ease(.30f, .90f, pour)),
            LAND_PITCH + .17f * lip, mix(-2.5f, LAND_ROLL, t));
        f.cursor.z = radius * (.83f * r[5] * travel - .045f) * (1 - free);
    }

    private void recover(Frame f, float t, float size) {
        float hit = impact(t, 0, .053f, .128f);
        float bounce = pulse(t, .118f, .227f, .34f);
        float second = impact(t, .34f, .38f, .454f);
        float wind = pulse(t, .487f, .56f, .645f);
        float hop = pulse(t, .621f, .698f, .775f);
        float stand = ease(.57f, .782f, t);
        float catchFeet = impact(t, .775f, .813f, .892f);
        float settle = pulse(t, .82f, .887f, .99f);

        // A passive bounce onto his side, then a deliberate hop to get upright. Both arcs use the
        // same gravity. Leave the floor as the compressed body catches up to the rising centre.
        float rebound = 1.82f - 63 * sq(t - .225f);
        float getUp = 1.38f - 63 * sq(t - .694f);
        float y = floor - size * max(0, max(rebound, getUp));
        float coast = 1 - sq(1 - clamp(t / .45f));
        float x = size * ((LAND_X - .45f * coast) * (1 - stand) - .10f * wind
            + .09f * pulse(t, .67f, .83f, 1));
        float lean = (LAND_ROLL + .46f * coast) * (1 - stand) - .12f * bounce + .19f * wind
            - .25f * pulse(t, .66f, .79f, .90f) + HEAD_TILT * ease(.79f, .93f, t);
        float yaw = LAND_YAW * (1 - ease(.405f, .737f, t)) + .14f * hop;
        float pitch = LAND_PITCH * (1 - ease(.473f, .675f, t)) + .22f * hit + .17f * wind
            - .14f * hop + .18f * catchFeet - .055f * settle;
        f.cursor.place(cx + x, y, size, yaw, pitch, lean);

        f.squash = 1 + .23f * sq(1 - clamp(t / .053f)) - .44f * hit
            + .185f * pulse(t, .066f, .133f, .22f) - .04f * bounce
            + .105f * pulse(t, .237f, .34f, .38f) - .24f * second
            + .065f * pulse(t, .388f, .447f, .516f) - .20f * wind
            + .20f * pulse(t, .57f, .645f, .745f) - .165f * catchFeet + .071f * settle;
        // The top keeps moving after the base hits the floor.
        f.taper = .055f * (1 - ease(0, .04f, t)) - .16f * pulse(t, 0, .07f, .134f)
            + .13f * pulse(t, .076f, .151f, .24f) - .08f * (second + wind)
            + .115f * pulse(t, .607f, .676f, .78f) - .07f * catchFeet + .032f * settle;
        f.bend = .055f * (1 - ease(0, .055f, t)) - .15f * pulse(t, 0, .084f, .185f)
            + .08f * bounce - .12f * wind + .16f * hop - .08f * catchFeet;

        // One eye peeks open before the other. The gaze leads the turn towards the viewer.
        float wide = .16f * pulse(t, .642f, .866f, 1);
        f.eyes = .11f + .89f * ease(.162f, .28f, t) + wide;
        f.rightEye = .11f + .89f * ease(.27f, .363f, t) + wide;
        f.lookX = .048f * pulse(t, .40f, .554f, .72f);
        f.lookY = 0;
    }

    private void fly(Frame f, float t, float size) {
        // Hold eye contact, blink, spot the destination, then wind up in the opposite direction.
        float blink = ease(.012f, .047f, t) - ease(.081f, .13f, t);
        float up = pulse(t, .147f, .244f, .61f);
        float coil = pulse(t, .226f, .355f, .434f);
        float push = pulse(t, .363f, .444f, .607f);
        float bank = pulse(t, .382f, .543f, .824f);
        float brake = pulse(t, .705f, .82f, .896f);
        float bob = pulse(t, .823f, .902f, 1);
        f.eyes = f.rightEye = 1 - .90f * (blink + coil);
        f.lookX = .042f * up;
        f.lookY = .071f * pulse(t, .122f, .172f, .524f);
        f.squash = 1 + .06f * up - .40f * coil + .36f * push - .152f * brake + .064f * bob;
        f.taper = -.12f * coil + .145f * pulse(t, .39f, .473f, .613f) - .07f * brake;
        f.bend = -.09f * coil + .26f * push - .11f * bank - .052f * brake;
        float pitch = -.31f * up + .34f * coil - .16f * bank + .14f * brake;
        float yaw = .12f * up + .23f * push - .24f * bank;
        float lean = HEAD_TILT * (1 - ease(0, .2f, t)) - .105f * up + .17f * coil
            - .28f * push + .265f * bank - .13f * bob;

        // Enter the arc at speed, then coast into a small overshoot above the greeting.
        float u = clamp((t - .43f) / .39f);
        float launch = 1 - sq(1 - u) * (1 + .68f * u);
        // Stay planted throughout the crouch, even when the destination is only a short hop away.
        float y = u == 0 ? floor : mix(floor - size, introY, launch) + introRadius * (.095f * bob - .092f * brake);
        float x = radius * (.33f * bank - .077f * coil) - .11f * introRadius * brake;
        f.cursor.place(cx + x, y, mix(size, introRadius, ease(.425f, .817f, t)), yaw, pitch, lean);
    }

    /** A little nod on "Hi", a breath and blink between thoughts, then a glance at Next. */
    private void introduce(Frame f, float ms) {
        // Fast-forward the words without skipping through a blink or snapping to another pose.
        float t = ms - skipped, moving = 1 - ease(BUTTON, READ, ms);
        float nod = pulse(t, HI - 180, HI + 120, HI + 470) * moving;
        float lift = pulse(t, HI + 155, HI + 595, HI + 1500) * moving;
        float breathe = (float) sin(t * .00215f) * ease(0, 1400, t) * moving;
        float blink = (pulse(t, 2820, 2880, 3010) + pulse(t, 7080, 7150, 7280)) * moving;
        float glance = pulse(ms, BUTTON, BUTTON + 175, READ);
        float y = .055f * nod - .056f * lift + .032f * breathe - .025f * glance;
        f.cursor.place(cx, introY + introRadius * y, introRadius, .07f * lift - .05f * breathe,
            .15f * nod - .06f * lift + .098f * glance, -.115f * lift + .06f * breathe);
        f.squash = 1 - .061f * nod + .034f * lift - .019f * breathe;
        f.taper = -.035f * nod + .016f * lift;
        f.bend = .028f * lift;
        f.eyes = f.rightEye = 1 - .91f * blink + .095f * lift;
        f.lookX = 0;
        f.lookY = -.05f * glance;
    }

    /** Small, out-of-phase movements keep the face alive between throws. The eyes lead the head. */
    private void idle(Frame f) {
        float t = clock * .001f, breath = (float) sin(idleTime * .00236f);
        float sway = (float) sin(t * 1.58f), turn = (float) sin(t * 1.19f);
        float glance = pulse(t % 8, 1.6f, 1.84f, 2.55f) - pulse(t % 8, 5.1f, 5.32f, 6.15f);
        float beat = idleTime % 12300;
        float blink = pulse(beat, 1020, 1090, 1220) + pulse(beat, 4640, 4705, 4840)
            + pulse(beat, 8760, 8830, 8960) + pulse(beat, 9060, 9120, 9230);
        f.cursor.place(cx + .022f * sway * introRadius, introY - .059f * breath * introRadius,
            introRadius, yaw + .15f * turn, pitch - .066f * sway, .095f * (float) sin(t * 1.88f));
        f.squash = 1 + .021f * breath;
        f.taper = .012f * breath;
        f.bend = .014f * sway;
        f.eyes = f.rightEye = 1 - .92f * blink;
        f.lookX = .034f * glance - .025f * turn;
        f.lookY = -.021f * sway;
        f.glow = f.contact = 0;
    }

    private static float clamp(float x) { return max(0, min(1, x)); }
    private static float mix(float a, float b, float t) { return a + (b - a) * t; }
    private static float sq(float v) { return v * v; }
    static float ease(float a, float b, float v) {
        float t = clamp((v - a) / (b - a));
        return t * t * (3 - 2 * t);
    }
    private static float pulse(float t, float start, float peak, float end) {
        return ease(start, peak, t) - ease(peak, end, t);
    }
    /** Carry the incoming velocity into the squash, then ease out of the compressed pose. */
    private static float impact(float t, float start, float peak, float end) {
        float u = clamp((t - start) / (peak - start));
        return u * (2 - u) - ease(peak, end, t);
    }
}
