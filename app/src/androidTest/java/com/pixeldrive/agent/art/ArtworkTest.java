package com.pixeldrive.agent.art;

import static android.opengl.EGL14.*;
import static android.opengl.GLES30.*;
import static org.junit.Assert.*;

import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import org.junit.Test;

/** Render the same mesh offscreen for the launcher, RemoteViews and control overlays.
 * After running this test, refresh the packaged resource with
 * adb exec-out run-as com.pixeldrive.agent.debug cat cache/cursor.png > app/src/main/res/drawable-nodpi/cursor.png
 */
public class ArtworkTest {
    @Test public void renderCursor() throws Exception {
        EGLDisplay display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        assertTrue(eglInitialize(display, null, 0, null, 0));
        EGLConfig[] configs = new EGLConfig[1];
        int[] spec = {EGL_RENDERABLE_TYPE, 0x40, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_DEPTH_SIZE, 16, EGL_NONE};
        assertTrue(eglChooseConfig(display, spec, 0, configs, 0, 1, new int[1], 0));
        int size = 1536;
        EGLContext context = eglCreateContext(display, configs[0], EGL_NO_CONTEXT, new int[]{EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE}, 0);
        EGLSurface surface = eglCreatePbufferSurface(display, configs[0], new int[]{EGL_WIDTH, size, EGL_HEIGHT, size, EGL_NONE}, 0);
        try {
            assertTrue(eglMakeCurrent(display, surface, surface, context));
            UnwrapMotion motion = new UnwrapMotion(size / 300f, true);
            var app = InstrumentationRegistry.getInstrumentation().getTargetContext();
            UnwrapRenderer renderer = new UnwrapRenderer(app.getResources(), motion, DriveView.Scene.WELCOME, org.junit.Assert::fail);
            renderer.onSurfaceCreated(null, null);
            renderer.onSurfaceChanged(null, size, size);
            motion.layout(size*.5f, size*.93f);
            glClearColor(0,0,0,0);
            renderer.onDrawFrame(null);
            ByteBuffer pixels = ByteBuffer.allocateDirect(size * size * 4);
            glReadPixels(0,0,size,size,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
            assertEquals(GL_NO_ERROR, glGetError());
            Bitmap image = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
            image.copyPixelsFromBuffer(pixels);
            assertEquals(0, image.getPixel(0,0));
            assertNotEquals(0, image.getPixel(size/2,size/2));
            Matrix transform = new Matrix();
            transform.setScale(.25f, -.25f);
            Bitmap icon = Bitmap.createBitmap(image, 0, 0, size, size, transform, true);
            File cache = app.getCacheDir();
            try (FileOutputStream out = new FileOutputStream(new File(cache, "cursor.png"))) {
                assertTrue(icon.compress(Bitmap.CompressFormat.PNG, 100, out));
            }
        } finally {
            eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroySurface(display, surface);
            eglDestroyContext(display, context);
            eglTerminate(display);
        }
    }
}
