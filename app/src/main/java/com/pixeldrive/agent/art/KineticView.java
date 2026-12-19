// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import android.animation.ValueAnimator;
import android.content.Context;
import android.opengl.GLSurfaceView;
import android.os.SystemClock;
import android.view.MotionEvent;
import android.view.VelocityTracker;

/** One display clock and one finger, for the pouch and companion. */
abstract class KineticView extends GLSurfaceView {
    private final Runnable frame = this::advance;
    private VelocityTracker velocity;
    private int pointer = -1;
    private long lastFrame;
    private boolean visible;

    KineticView(Context context) {
        super(context);
        setEGLContextClientVersion(3);
    }

    boolean needsFrames() { return true; }
    abstract void tick(float ms, boolean animate);
    abstract boolean grab(float x, float y);
    abstract void drag(float x, float y);
    abstract void lift(float vx, float vy, boolean released);

    @Override public void onVisibilityAggregated(boolean shown) {
        super.onVisibilityAggregated(shown);
        visible = shown;
        pauseFrames();
        if (shown && needsFrames()) postOnAnimation(frame);
    }

    @Override protected void onDetachedFromWindow() {
        visible = false;
        pauseFrames();
        super.onDetachedFromWindow();
    }

    final void pauseFrames() {
        removeCallbacks(frame);
        lastFrame = 0;
        release(false);
    }

    final void restart() {
        pauseFrames();
        if (visible) postOnAnimation(frame);
    }

    private void advance() {
        if (!visible || !needsFrames()) return;
        long now = SystemClock.uptimeMillis();
        boolean animate = ValueAnimator.areAnimatorsEnabled();
        float ms = lastFrame == 0 ? 0 : Math.min(64, now - lastFrame);
        lastFrame = now;
        tick(ms, animate);
        requestRender();
        if (visible && needsFrames() && animate) postOnAnimation(frame);
    }

    @Override public boolean onTouchEvent(MotionEvent event) {
        int action = event.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) {
            release(false);
            if (!grab(event.getX(), event.getY())) return false;
            getParent().requestDisallowInterceptTouchEvent(true);
            pointer = event.getPointerId(0);
            velocity = VelocityTracker.obtain();
            velocity.addMovement(event);
        } else {
            if (velocity == null) return false;
            velocity.addMovement(event);
            int i = event.findPointerIndex(pointer);
            if (action == MotionEvent.ACTION_CANCEL || i < 0 || (action == MotionEvent.ACTION_POINTER_UP && i == event.getActionIndex())) {
                release(false);
            } else if (action == MotionEvent.ACTION_MOVE || action == MotionEvent.ACTION_UP) {
                drag(event.getX(i), event.getY(i));
                if (action == MotionEvent.ACTION_UP) release(true);
            }
        }
        if (!ValueAnimator.areAnimatorsEnabled()) advance();
        return true;
    }

    private void release(boolean toss) {
        if (velocity == null) return;
        float vx = 0, vy = 0;
        if (toss && ValueAnimator.areAnimatorsEnabled()) {
            velocity.computeCurrentVelocity(1000);
            vx = velocity.getXVelocity(pointer);
            vy = velocity.getYVelocity(pointer);
        }
        velocity.recycle();
        velocity = null;
        pointer = -1;
        lift(vx, vy, toss);
        if (getParent() != null) getParent().requestDisallowInterceptTouchEvent(false);
    }
}
