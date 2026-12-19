// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static android.opengl.GLES30.*;

/** Shared indexed geometry and shader compilation. Each view owns one EGL context. */
final class SetupGl {
    private SetupGl() {}

    private static int shader(int type, String source) {
        int handle = glCreateShader(type);
        glShaderSource(handle, source);
        glCompileShader(handle);
        int[] ok = new int[1];
        glGetShaderiv(handle, GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) throw new IllegalStateException(glGetShaderInfoLog(handle));
        return handle;
    }

    static int program(String vertex, String fragment) {
        int handle = glCreateProgram();
        int vs = shader(GL_VERTEX_SHADER, vertex), fs = shader(GL_FRAGMENT_SHADER, fragment);
        glAttachShader(handle, vs);
        glAttachShader(handle, fs);
        glLinkProgram(handle);
        glDeleteShader(vs);
        glDeleteShader(fs);
        int[] ok = new int[1];
        glGetProgramiv(handle, GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) throw new IllegalStateException(glGetProgramInfoLog(handle));
        return handle;
    }

    static final class Geometry {
        final int vao, count;
        private final int[] id = new int[3];
        Geometry(UnwrapMesh mesh) {
            glGenVertexArrays(1, id, 0);
            glGenBuffers(2, id, 1);
            vao = id[0]; count = mesh.indices.length;
            glBindVertexArray(vao);
            int size = mesh.vertices.length * Float.BYTES;
            glBindBuffer(GL_ARRAY_BUFFER, id[1]);
            glBufferData(GL_ARRAY_BUFFER, size, ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
                .asFloatBuffer().put(mesh.vertices).flip(), GL_STATIC_DRAW);
            size = count * Short.BYTES;
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, id[2]);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, size, ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
                .asShortBuffer().put(mesh.indices).flip(), GL_STATIC_DRAW);
            int stride = UnwrapMesh.STRIDE * Float.BYTES;
            for (int i = 0; i < 3; i++) {
                glEnableVertexAttribArray(i);
                glVertexAttribPointer(i, i == 2 ? 2 : 3, GL_FLOAT, false, stride, i * 3 * Float.BYTES);
            }
            glBindVertexArray(0);
        }

        void draw() {
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, 0);
        }

        void release() {
            glDeleteVertexArrays(1, id, 0);
            glDeleteBuffers(2, id, 1);
        }
    }
}
