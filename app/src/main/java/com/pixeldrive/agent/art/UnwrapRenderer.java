// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import android.content.res.Resources;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.drawable.Drawable;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import java.util.function.Consumer;
import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

import static android.opengl.GLES30.*;
import static com.pixeldrive.agent.art.SetupGl.*;
import static com.pixeldrive.agent.art.UnwrapMotion.ease;
import com.pixeldrive.agent.R;
import com.pixeldrive.agent.art.DriveView.Scene;

/** The GL thread owns the meshes and programs. No bitmap reads, buffer uploads or mesh creation during a drag. */
final class UnwrapRenderer implements GLSurfaceView.Renderer {
    private final Resources resources;
    private final UnwrapMotion motion;
    private final UnwrapMotion.Frame frame = new UnwrapMotion.Frame();
    private final Consumer<String> failed;
    private int model, screen, object, rotation, part, tear, body, face, illumination;
    private int quad, viewport, rect, pulse, floorLight, dotColor;
    private int width, height;
    private Geometry bag, ribbon, cursor, knot, tile;
    private final Scene scene;
    // The UI advances the orbit under the same lock as the character. GL draws a snapshot.
    final AppOrbit orbit;
    private final UnwrapMotion.ObjectPose[] tiles;
    private int effects, cell;
    private float size, age, speed;
    volatile boolean live;

    UnwrapRenderer(Resources resources, UnwrapMotion motion, Scene scene, Consumer<String> failed) {
        this.resources = resources;
        this.scene = scene;
        this.motion = motion;
        this.failed = failed;
        orbit = scene == Scene.ACCESS ? new AppOrbit() : null;
        tiles = new UnwrapMotion.ObjectPose[orbit == null ? 0 : AppOrbit.COUNT];
        for (int i = 0; i < tiles.length; i++) tiles[i] = new UnwrapMotion.ObjectPose();
    }

    @Override public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        try {
            model = program(UnwrapShaders.VERTEX, UnwrapShaders.FRAGMENT);
            screen = glGetUniformLocation(model, "screen");
            object = glGetUniformLocation(model, "object");
            rotation = glGetUniformLocation(model, "rotation");
            part = glGetUniformLocation(model, "part");
            tear = glGetUniformLocation(model, "tear");
            body = glGetUniformLocation(model, "body");
            face = glGetUniformLocation(model, "face");
            illumination = glGetUniformLocation(model, "illumination");
            effects = glGetUniformLocation(model, "scene");
            quad = program(UnwrapShaders.QUAD, UnwrapShaders.OVERLAY);
            viewport = glGetUniformLocation(quad, "screen");
            rect = glGetUniformLocation(quad, "rect");
            pulse = glGetUniformLocation(quad, "pulse");
            floorLight = glGetUniformLocation(quad, "floorLight");
            dotColor = glGetUniformLocation(quad, "dotColor");
            boolean needsFoil;
            synchronized (motion) { needsFoil = motion.needsFoil(); }
            bag = ribbon = null;
            if (needsFoil) {
                bag = new Geometry(UnwrapMesh.pouch(false));
                ribbon = new Geometry(UnwrapMesh.pouch(true));
                glUseProgram(model);
                glUniform3f(glGetUniformLocation(model, "stamp"),
                    UnwrapMesh.MARK_X, UnwrapMesh.MARK_Y, UnwrapMesh.MARK_SIZE);
                Bitmap mask = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888);
                Drawable mark = resources.getDrawable(R.drawable.pixel_mark, null);
                mark.setBounds(0, 0, mask.getWidth(), mask.getHeight());
                mark.draw(new Canvas(mask));
                uploadPrint(mask);
            }
            cursor = new Geometry(UnwrapMesh.cursor());
            if (scene == Scene.SIGN_IN) knot = new Geometry(UnwrapMesh.knot());
            if (orbit != null) {
                cell = glGetUniformLocation(model, "cell");
                tile = new Geometry(UnwrapMesh.tile());
                uploadPrint(AppTiles.atlas());
            }
            glClearColor(0, 0, 0, 1);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        } catch (IllegalStateException e) {
            model = 0;
            failed.accept(e.getMessage());
        }
    }

    // Only one print per scene, either the satin mask or the atlas of app icons.
    private void uploadPrint(Bitmap print) {
        int[] name = new int[1];
        glGenTextures(1, name, 0);
        glBindTexture(GL_TEXTURE_2D, name[0]);
        GLUtils.texImage2D(GL_TEXTURE_2D, 0, print, 0);
        print.recycle();
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    }

    @Override public void onSurfaceChanged(GL10 gl, int w, int h) {
        width = w; height = h;
        glViewport(0, 0, w, h);
        size = Math.min(w, h);
        synchronized (motion) {
            motion.resize(w, h);
            switch (scene) {
                case SIGN_IN -> motion.layout(h*.50f, size*.46f);
                case ACCESS -> {
                    motion.layout(h*.5f, size*.28f);
                    orbit.resize(w, h);
                    orbit.advance(0, android.animation.ValueAnimator.areAnimatorsEnabled());
                }
                case HOME -> motion.layout(h*.50f, size*.42f);
                case WELCOME -> { /* Layout follows the measured greeting. */ }
            }
        }
    }

    @Override public void onDrawFrame(GL10 gl) {
        if (model == 0) return;
        synchronized (motion) {
            motion.sample(frame);
            if (orbit != null) orbit.sample(tiles);
            age = motion.age();
            speed = motion.angularSpeed();
        }
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        UnwrapMotion.ObjectPose pouch = frame.bag, character = frame.cursor;
        if (scene == Scene.HOME) overlay(width*.5f, height*.5f, size, size, live ? -4 : -3);
        if (frame.glow > 0) {
            float pool = Math.min(width * .54f, height * .41f);
            overlay(width * .5f, frame.floor, pool, pool * .174f, -1 - frame.contact);
        }
        glEnable(GL_DEPTH_TEST);
        glUseProgram(model);
        glUniform3f(screen, width, height, frame.focal);
        glUniform4f(tear, frame.tip, frame.side, frame.strip, frame.mouth);
        if (pouch.radius > 0 && bag != null) {
            // Only a torn bag can show the uncoated inside of a sheet.
            if (frame.cut == 0) glEnable(GL_CULL_FACE);
            draw(bag, pouch, 0);
            if (frame.strip < 1) draw(ribbon, pouch, 1);
        } else if (bag != null) {
            bag.release();
            ribbon.release();
            bag = ribbon = null;
        }
        if (character.radius > 0) {
            glUniform1f(illumination, frame.light);
            glEnable(GL_CULL_FACE);
            if (scene == Scene.SIGN_IN) {
                float exposure = .68f * (ease(.26f,.335f,age) - ease(.335f,.412f,age))
                    + ease(.38f,.515f,age) - .21f * (ease(.50f,.55f,age) - ease(.55f,.645f,age));
                float spin = 6.283f * ease(0,.9f,age) + .115f*(float)Math.sin(age*1.6f) - .03f*speed;
                glUniform2f(effects, exposure, spin);
                frame.lookY += .265f * ease(.12f,.39f,age);
                frame.lookX -= .055f * ease(.12f,.39f,age);
            } else if (orbit != null) {
                for (int i = 0; i < tiles.length; i++) {
                    if (tiles[i].radius < 1) continue;
                    glUniform2f(cell, i % 4, i / 4);
                    draw(tile, tiles[i], 4);
                }
            }
            glUniform3f(body, frame.squash, frame.taper, frame.bend);
            glUniform4f(face, frame.eyes, frame.rightEye, frame.lookX, frame.lookY);
            if (scene == Scene.SIGN_IN) {
                draw(knot, character, 3);
                glEnable(GL_BLEND);
                glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            }
            draw(cursor, character, 2);
            glDisable(GL_BLEND);
        }
        glDisable(GL_CULL_FACE);
        glBindVertexArray(0);
        glDisable(GL_DEPTH_TEST);
        if (frame.dotRadius > 0) {
            float size = frame.dotRadius * 6.6f;   // the dot in its inner half, its ripple out to the edge (OVERLAY)
            overlay(frame.dotX, frame.dotY, size, size, frame.pulse);
        }
    }

    private void draw(Geometry mesh, UnwrapMotion.ObjectPose pose, int piece) {
        glUniform4f(object, pose.x, pose.y, pose.radius, pose.z);
        glUniformMatrix3fv(rotation, 1, false, pose.rotation, 0);
        glUniform1i(part, piece);
        mesh.draw();
    }

    private void overlay(float x, float y, float w, float h, float phase) {
        glEnable(GL_BLEND);
        glUseProgram(quad);
        glUniform2f(viewport, width, height);
        glUniform4f(rect, x, y, w, h);
        glUniform1f(pulse, phase);
        int c = SetupTokens.COLOR_TEAR_DOT;
        glUniform3f(dotColor, ((c >> 16) & 0xff) / 255f, ((c >> 8) & 0xff) / 255f, (c & 0xff) / 255f);
        if (phase < 0) {
            float spread = frame.cursor.radius / (float) Math.sqrt(Math.max(.5f, frame.squash));
            glUniform3f(floorLight, frame.glow, (frame.cursor.x - x) / w, w / Math.max(1, spread));
        }
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glDisable(GL_BLEND);
    }
}
