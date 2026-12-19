// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

import static java.lang.Math.*;

/** Indexed surfaces, built once per GL context. Each vertex carries position, outward normal and flat pattern
 *  coordinates. The pattern stays registered to the film as it bends, including at the tear. */
final class UnwrapMesh {
    static final int STRIDE = 8;
    // Location of the satin mark on the unrolled front sheet.
    static final float MARK_X = .674f, MARK_Y = -.637f, MARK_SIZE = .304f;
    final float[] vertices;
    final short[] indices;
    private final int cols, rows;
    private int nextIndex;

    UnwrapMesh(int x, int y, int sheets) {
        cols = x + 1; rows = y + 1;
        vertices = new float[cols * rows * sheets * STRIDE];
        indices = new short[x * y * sheets * 6];
    }

    private int index(int sheet, int x, int y) { return (sheet * rows + y) * cols + x; }

    void point(int sheet, int x, int y, float px, float py, float pz, float u, float v) {
        int i = index(sheet, x, y), p = STRIDE * i;
        vertices[p] = px; vertices[p+1] = py; vertices[p+2] = pz;
        vertices[p+6] = u; vertices[p+7] = v;
        if (x == 0 || y == 0) return;
        indices[nextIndex++] = (short) (i - cols - 1);
        indices[nextIndex++] = (short) (i - cols);
        indices[nextIndex++] = (short) i;
        indices[nextIndex++] = (short) (i - cols - 1);
        indices[nextIndex++] = (short) i;
        indices[nextIndex++] = (short) (i - 1);
    }

    void normal(int sheet, int x, int y, float nx, float ny, float nz) {
        int p = index(sheet, x, y) * STRIDE;
        vertices[p+3] = nx; vertices[p+4] = ny; vertices[p+5] = nz;
    }

    /** Smoothed surface normals from the actual relief, wrapping longitude on a closed surface. */
    void normals(int sheet, int side, boolean wrap) {
        float[] p = vertices;
        for (int y = 0; y < rows; y++) for (int x = 0; x < cols; x++) {
            int i = index(sheet, x, y) * STRIDE;
            if (wrap && (y == 0 || y == rows - 1)) {
                p[i+5] = y == 0 ? -1 : 1;
                continue;
            }
            int l = index(sheet, x == 0 ? wrap ? cols - 2 : 0 : x - 1, y) * STRIDE;
            int r = index(sheet, x == cols - 1 ? wrap ? 1 : x : x + 1, y) * STRIDE;
            int b = index(sheet, x, max(0, y - 1)) * STRIDE;
            int t = index(sheet, x, min(rows - 1, y + 1)) * STRIDE;
            float ax = p[r] - p[l], ay = p[r+1] - p[l+1], az = p[r+2] - p[l+2];
            float bx = p[t] - p[b], by = p[t+1] - p[b+1], bz = p[t+2] - p[b+2];
            float nx = ay*bz - az*by, ny = az*bx - ax*bz, nz = ax*by - ay*bx;
            float scale = side / (float) sqrt(nx*nx + ny*ny + nz*nz);
            p[i+3] = nx * scale; p[i+4] = ny * scale; p[i+5] = nz * scale;
        }
    }

    static UnwrapMesh pouch(boolean strip) {
        int w = 144, h = strip ? 18 : 128;
        UnwrapMesh mesh = new UnwrapMesh(w, h, 2);
        for (int s = 0; s < 2; s++) {
            int side = 1 - 2*s;
            for (int i = 0; i <= w; i++) {
                float x = 2f * i / w - 1;
                float tear = .005f * wave(i * 14.53f) + .003f * wave(i * 1.78f);
                for (int j = 0; j <= h; j++) {
                    int row = strip ? j : h - j;
                    float span = (strip ? 1 : -1) - UnwrapMotion.SEAM;
                    float y = UnwrapMotion.SEAM + (row == 0 ? tear : span * row / h);
                    mesh.point(s, i, j, filmX(x, y), filmY(x, y), filmZ(x, y, side), x, y);
                }
            }
            mesh.normals(s, side, false);
        }
        // The back has the same flat pattern. Reverse its winding so sealed bags can cull hidden triangles.
        for (int i = mesh.indices.length / 2; i < mesh.indices.length; i += 3) {
            short a = mesh.indices[i];
            mesh.indices[i] = mesh.indices[i + 1];
            mesh.indices[i + 1] = a;
        }
        return mesh;
    }

    private static float wave(float x) { return (float) sin(x); }

    // The two faces meet along a narrow heat weld. Give the weld a slight twist and a V notch.
    static float filmX(float x, float y) {
        float notch = .042f * max(0, 1 - abs(y - UnwrapMotion.SEAM) * 26);
        return x * (1 - .027f * (1 - y*y) + .007f * wave(11*y + x) - notch);
    }

    static float filmY(float x, float y) {
        return y * (1 - .025f * (1 - x*x) + .008f * wave(9*x - y));
    }

    static float filmZ(float x, float y, float side) {
        float edge = min(1 - abs(x), 1 - abs(y));
        float warp = .047f * x*y + .022f * wave(6*x + 3*y) + .013f * wave(12*y - 7*x);
        return warp + side * (loft(x * side, y, side > 0) + min(.004f, edge * .4f));
    }

    /** A tapered crease running inward from a weld, with a smaller counter-fold along one side. */
    private static float crease(float along, float across, float width, float reach) {
        float u = along / reach, v = across / (width * (.5f + u));
        return max(0, 1 - u) * (1 / (1 + v*v) - .55f / (1 + (v - 1.8f)*(v - 1.8f)));
    }

    private static float loft(float x, float y, boolean front) {
        float l = .926f + x, r = .926f - x, b = .91f + y, t = .752f - y;
        float d = min(min(l, r), min(b, t));
        if (d <= 0) return 0;
        // Air under laminated film. The corners collapse before the middle of each side.
        float air = (float) sqrt(l * r * b * t);
        float puff = .392f * air + .032f * min(1, d * 10);
        float folds = .017f * wave(4*x + y*3) + .010f * wave(7*y - 4*x + wave(5*y))
            + .006f * wave(12*x + 2*wave(y*3) + y*5);
        folds += .083f * crease(l, b - .14f - .87f*l - .05f*l*wave(6*l), .062f, 1.20f)
            - .068f * crease(b, l - .11f - .46f*b, .055f, .76f)
            + .075f * crease(r, b - .13f - .49f*r, .060f, .85f)
            - .057f * crease(r, b - .05f - .28f*r, .04f, .77f)
            + .085f * crease(t, r - .09f - .56f*t - .055f*t*wave(7*t), .068f, 1.09f)
            - .061f * crease(t, l - .08f - .83f*t, .055f, .69f)
            + .056f * crease(l, t - .14f - .35f*l, .041f, .86f)
            - .055f * crease(b, x + .20f - .31f*b, .053f, .71f)
            + .040f * crease(t, x - .12f + .17f*t, .046f, .62f);
        // Short tension wrinkles run across the seals and die out toward the centre.
        float fine = wave(37*x + 19*y + 3*wave(8*y - x*4)) + wave(44*y - 17*x + 2*wave(11*x + y));
        folds += (.0054f * fine + .0028f * wave(81*y + 23*x + wave(17*x))) / (1 + 74*d*d);
        // Soften the corner crease across the whole patch to keep glare off the lettering.
        if (front) {
            float distance = (float) hypot(x - MARK_X, y - MARK_Y) / MARK_SIZE;
            folds *= .08f + .92f * UnwrapMotion.ease(.44f, .94f, distance);
        }
        return max(.004f, puff + folds * min(1, 12*d));
    }

    private static final int SIDES = 28;

    // Sweep a rounded section along an XY path, with tangent (cos a, sin a). The ends can taper to poles.
    private static void section(UnwrapMesh mesh, int sheet, int row, double x, double y, double z,
                                double a, double radius, double cap) {
        for (int i = 0; i <= SIDES; i++) {
            double b = 2 * PI * i / SIDES, outward = cos(b) * cos(cap), along = sin(cap);
            double nx = sin(a) * outward + cos(a) * along;
            double ny = -cos(a) * outward + sin(a) * along;
            double nz = -sin(b) * cos(cap);
            mesh.point(sheet, i, row, (float) (x + radius * nx), (float) (y + radius * ny),
                (float) (z + radius * nz), 0, 0);
            mesh.normal(sheet, i, row, (float) nx, (float) ny, (float) nz);
        }
    }

    /** Six equal arcs. Each dives under its two neighbours, leaving a hexagonal window in the middle. */
    static UnwrapMesh knot() {
        UnwrapMesh m = new UnwrapMesh(SIDES, 64, 6);
        for (int s = 0; s < 6; s++) {
            double turn = s * PI/3;
            for (int j = 0; j <= 64; j++) {
                double a = PI * (.151 + .849 * max(0, min(j-5, 31)) / 31.);
                double x = .194 * cos(a), y = .241 + .194 * sin(a) - min(23, max(0, j - 36)) * .0153;
                double z = .053 - .105 * (1 - UnwrapMotion.ease(4, 24, j) + UnwrapMotion.ease(44, 59, j));
                double cap = (min(0, j - 5) + max(0, j - 59)) * PI/10;
                section(m, s, j, x*cos(turn) - y*sin(turn), x*sin(turn) + y*cos(turn),
                    z, a + PI/2 + turn, .062, cap);
            }
        }
        return m;
    }

    // Pip is a soft rounded pixel tile with two eyes. The squircle outline is sampled
    // uniformly by longitude, and the same immutable shape is reused in every scene.
    private static final float CX = 0f, CY = .02f;
    private static final int LONGITUDE = 112, LATITUDE = 40;

    /** Inflate the outline around the face. Use the same immutable geometry in all scenes. */
    private static final UnwrapMesh CURSOR = makeCursor();
    static UnwrapMesh cursor() { return CURSOR; }

    private static UnwrapMesh makeCursor() {
        UnwrapMesh mesh = new UnwrapMesh(LONGITUDE, LATITUDE, 3);
        for (int i = 0; i <= LONGITUDE; i++) {
            double angle = 2 * PI * i / LONGITUDE;
            float c = (float) cos(angle), s = (float) sin(angle);
            // A rounded square (superellipse) outline instead of the old navigation arrow.
            float dx = copySign((float) Math.pow(abs(c), .444f), c) * .82f;
            float dy = copySign((float) Math.pow(abs(s), .444f), s) * .82f;
            for (int j = 0; j <= LATITUDE; j++) {
                double lat = PI * (j / (double) LATITUDE - .5);
                float z = (float) sin(lat), r = (float) cos(lat);
                float depth = .5f + (.22f - .18f * (dx*dx + dy*dy)) * r*r;
                mesh.point(0, i, j, CX + dx*r, CY + dy*r, depth*z, 0, 0);
                float x = (float) cos(angle) * r, y = (float) sin(angle) * r;
                for (int eye = 1; eye <= 2; eye++) {
                    mesh.point(eye, i, j, CX + (eye == 1 ? -.20f : .20f) + x*.082f,
                        CY + .015f + y*.128f, .49f + z*.060f, eye, x);
                }
            }
        }
        for (int s = 0; s < 3; s++) mesh.normals(s, 1, true);
        return mesh;
    }

    /** Project a sparse sample of the actual shell onto the floor normal. Unlike a
     * sphere the cursor has different contact heights on its tip and either foot. */
    static float support(float[] rotation, float squash, float taper) {
        float low = 0;
        for (int j = 0; j <= LATITUDE; j += 2) for (int i = 0; i < LONGITUDE; i += 4) {
            int p = (j * (LONGITUDE+1) + i) * STRIDE;
            float[] v = CURSOR.vertices;
            low = max(low, -rotation[1]*v[p] - rotation[4]*v[p+1] - rotation[7]*v[p+2]);
        }
        return low * squash / (1 - low * taper);
    }

    /** Softly bevelled squircle. Longitude continues around the rim, including a complete rear face. */
    static UnwrapMesh tile() {
        int w = 64, h = 26;
        UnwrapMesh m = new UnwrapMesh(w, h, 1);
        for (int i = 0; i <= w; i++) {
            double a = 2 * PI * i / w;
            double r = pow(pow(cos(a), 4) + pow(sin(a), 4), -.25);
            for (int j = 0; j <= h; j++) {
                double b = PI * (j / (double) h - .5);
                double extent = r * pow(cos(b), .46);
                double z = .32 * copySign(pow(abs(sin(b)), .53), b);
                m.point(0, i, j, (float) (extent * cos(a)), (float) (extent * sin(a)), (float) z, 0, 0);
            }
        }
        m.normals(0, 1, true);
        return m;
    }
}
