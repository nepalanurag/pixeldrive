// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art;

/** The film is lit in camera space. Reflections slide over the folds even when the user holds the pouch still
 *  and turns it a degree at a time. All lighting is local, including the studio reflected in the foil. */
final class UnwrapShaders {
    private UnwrapShaders() {}

    static final String VERTEX = """
        #version 300 es
        precision highp float;
        layout(location=0) in vec3 point;
        layout(location=1) in vec3 normal;
        layout(location=2) in vec2 pattern;
        uniform vec3 screen;      // width, height, focal distance
        uniform vec4 object;      // centre in pixels, model radius and depth
        uniform mat3 rotation;
        uniform vec4 tear;        // tip along the seam (-1 to 1), facing side, detached strip, opening
        uniform vec3 body;        // vertical stretch, taper, lean
        uniform vec4 face;        // left and right lid opening, gaze
        uniform highp int part;   // foil, ribbon, cursor, orb knot, app tile
        uniform vec2 scene;    // lamp exposure, twist
        out vec3 N, V, local, core;
        out vec2 uv;

        // Both lips share their edge with the ribbon until the tear reaches this column.
        vec3 bend(vec3 p, vec2 st, float side) {
            float x = st.x * tear.y;
            float free = max(0., tear.x - x);
            float loose = smoothstep(0., .13, free);
            if (part == 1) {
                float arc = min(free * 2.4, 3.8);
                float lift = .20 * (1. - cos(arc)) + .13 * free;
                float flutter = tear.z * (6. - x*2.);
                float ribbon = p.y - .895;
                p.y += lift + tear.z * (2.45 + .72*x) + ribbon*(cos(flutter)-1.);
                p.x += tear.y * (.10*free + 1.7*tear.z);
                p.z += tear.y * (.21*sin(arc) + .18*free + .48*tear.z + ribbon*sin(flutter));
            } else {
                float lip = loose * smoothstep(.34, .8, st.y) * (1. - pow(abs(x), 4.));
                p.y -= lip * (.035 + .088*side*tear.y);
                p.z += side * lip * (.083 + .28*tear.w);
                p.x *= 1. - .095*lip*tear.w;
            }
            return p;
        }

        void blink(inout vec3 p, inout vec3 n) {
            float lid = pattern.x < 1.5 ? face.x : face.y;
            float arch = .040 * (1. - smoothstep(.1, .63, lid));
            p.y = .035 + (p.y - .035)*lid + arch*(.25 - pattern.y*pattern.y);
            n.y /= lid;
            n.x += 2.*arch*pattern.y/.080*n.y;
            // Slide the eyes along the convex cheek as they lead a head turn.
            p.z -= .45 * dot(p.xy - vec2(0.,.035) + .5*face.zw, face.zw);
            p.xy += face.zw;
            n.xy += .45*n.z*face.zw;
        }

        // Deform the whole character in gravity space, even when he's upside down. The area of each
        // horizontal slice scales by the reciprocal of its change in height, preserving the volume.
        void squash(inout vec3 p, inout vec3 n) {
            float width = 1. + body.y * p.y;
            float spread = inversesqrt(body.x);
            float vertical = body.x / (width*width);
            vec2 slope = spread * body.y * p.xz + vec2(body.z * (.85 + p.y), 0.);
            p.xz *= width * spread;
            p.x += body.z * p.y * (.85 + .5*p.y);
            p.y *= body.x / width;
            // Inverse transpose of the deformation keeps highlights travelling over the soft surface.
            n.xz /= width * spread;
            n.y = (n.y - dot(n.xz, slope)) / vertical;
        }

        void main() {
            vec3 p = point, n = normal;
            if (part == 2 && pattern.x > .5) blink(p, n);
            if (part == 3) {
                float c = cos(scene.y), s = sin(scene.y);
                mat2 spin = mat2(c,s,-s,c);
                p.xy = spin*p.xy*.635 + vec2(-.135,.014);
                n.xy = spin*n.xy;
            }
            if (part < 2 && tear.x > -1.) {
                // Transport the two surface tangents through the same deformation as the vertex.
                float s = sign(n.z);
                vec3 dx = vec3(.002, 0., -.002*n.x/n.z);
                vec3 dy = vec3(0., .002, -.002*n.y/n.z);
                p = bend(point, pattern, s);
                vec3 a = bend(point + dx, pattern + dx.xy, s) - p;
                vec3 b = bend(point + dy, pattern + dy.xy, s) - p;
                n = cross(a, b) * s;
            }
            local = p;
            p = rotation * p;
            n = rotation * n;
            if (part == 2 || part == 3) squash(p, n);
            vec3 camera = p * object.z;
            camera.z += object.w;
            V = vec3(0., 0., screen.z) - camera;
            vec3 ray = normalize(V * rotation);
            core = local - dot(ray, local)*ray;
            N = normalize(n);
            uv = pattern;
            vec2 center = vec2(1., -1.) * (2. * object.xy / screen.xy - 1.);
            float w = 1. - camera.z / screen.z;
            gl_Position = vec4(center*w + camera.xy*2./screen.xy, -camera.z*2./screen.z, w);
        }
        """;

    static final String PEARL = """
        vec3 cursor(vec3 n, vec3 v) {
            vec3 light = normalize(vec3(-.52,.74,.63));
            float facing = clamp(dot(n,v), 0., 1.);
            float key = max(0., dot(light,n));
            float sheen = max(0., dot(n,normalize(light+v)));
            if (uv.x > .5) {
                float glint = max(0., dot(n, normalize(vec3(-.34,.48,.81))));
                return vec3(.047,.043,.068) + .047*key + .11*pow(sheen,24.)
                    + .71*pow(glint,135.) + .046*(1.-facing);
            }
            vec3 pearl = mix(vec3(.52,.59,.79), vec3(.956,.967,1.), .63*facing + .51*key);
            pearl += .107*pow(sheen,22.) + vec3(.027,.017,.014)*key;
            pearl += vec3(.18,.18,.21)*pow(1.-facing,3.);
            pearl += vec3(.095,.041,.024)*max(0.,-n.y)*(.3 + .7*facing);
            return pearl;
        }
        """;

    static final String FRAGMENT = """
        #version 300 es
        precision highp float;
        in vec3 N, V, local, core;
        uniform vec2 scene;
        in vec2 uv;
        uniform highp int part;
        uniform float illumination;
        uniform sampler2D printMap;
        uniform mat3 rotation;
        uniform vec3 stamp;
        uniform vec2 cell;
        uniform vec4 tear;
        out vec4 color;

        float band(float x, float width, float feather) {
            return 1. - smoothstep(width, width + feather, abs(x));
        }

        // A white sweep, black flags and long photographic strip lights reflected by the silver backing.
        float studio(vec3 r) {
            float wall = .20 + .44*smoothstep(-.75,.77,r.y) + .12*r.z;
            wall += .21*band(r.x + .35*r.y + .43, .17,.38);
            wall -= .24*band(r.y - .29*r.x + .38, .077,.21);
            wall -= .32*band(r.x + .21*r.y - .51, .06,.22);
            wall += .63*band(r.x + .26*r.y + .68, .037,.14);
            wall += .49*band(r.x - .13*r.y - .78, .028,.073);
            wall += .52*band(r.y + .25*r.x - .69, .04,.19);
            wall += .29*band(r.y - .16*r.x + .84, .007,.06);
            wall += .30*band(r.y + .48*r.x - .22, .023,.13)*smoothstep(.15,.85,r.z);
            return max(.105, wall);
        }

        // A satin patch on the front film softens the reflections under the circled F.
        vec3 satinMark(vec3 metal, vec3 n, float grain) {
            vec2 st = (uv - stamp.xy) * vec2(1.,-1.) / stamp.z + .5;
            if (dot(n,rotation[2]) <= 0. || any(greaterThan(abs(st-.5),vec2(.5)))) return metal;
            float mark = texture(printMap,st).a;
            float diffuse = dot(n,normalize(vec3(-.55,.8,.55)));
            vec3 satin = vec3(.88,.89,.93) + .12*diffuse + .15*grain;
            return mix(metal, satin, .57*mark);
        }

        vec3 foil(vec3 n, vec3 v) {
            float facing = dot(n,v);
            if (facing < 0.) return vec3(.085,.088,.124) + .23*abs(n.y) + .07*uv.y;
            vec2 edge = 1. - abs(uv);
            float seam = min(edge.x / .074, min(edge.y / .09, (1.-uv.y)/.248));
            float seal = 1. - smoothstep(.91, 1.07, seam);
            // Pressed ribs and a fine double scored border on the welds.
            float phase = (edge.y < .245 && uv.y > 0. ? edge.y : min(edge.x,edge.y)) * 397.;
            float ribs = sin(phase) * (1.-smoothstep(1.1,3.4,fwidth(phase)));
            float border = band(seam - .87, .018,.048) + .68*band(seam - .105, .019,.051);
            vec3 r = reflect(-v,n);
            vec3 rolled = normalize(r + seal*.036*ribs*vec3(.81,.5,0.));
            float silver = .32 + .493*studio(rolled);

            // Path length through a varying transparent film over metal. Different optical wavelengths
            // peak at different viewing angles. A second, broader diffraction order follows the film grain.
            float thickness = 1. + .047*sin(5.*uv.x + 3.*uv.y) + .032*sin(7.*uv.y - uv.x*2.);
            float path = thickness * sqrt(2.18 - (1. - facing*facing));
            vec3 interference = cos(19.*path * vec3(.83,1.,1.17) + vec3(1.,1.9,3.3));
            vec3 spectrum = cos(vec3(0.,2.094,4.189) + 6.*r.x + 4.7*r.y + 3.*uv.x - 1.5*uv.y);
            vec3 hue = .36*interference + 1.02*spectrum;
            vec3 metal = vec3(.998,.997,1.04)*silver;
            metal += (.078 + .068*band(path-1.43,.022,.036) - .023*seal)*hue*(1. - smoothstep(.80,1.1,silver));
            metal += .15*band(rolled.y + .3*rolled.x - .53, .007, .041);
            metal += .13*pow(1. - facing, 3.)*vec3(.86,.95,1.);
            metal = mix(metal, vec3(.75,.76,.82), .28*seal);
            metal += seal*.041*ribs + .136*border;
            metal -= .115*band(seam - 1., .027,.063);
            // Fine surface tooth below the specular coating.
            vec3 grain = fract(uv.xyx * vec3(147.26,228.62,314.17));
            grain += dot(grain,grain.yzx + 33.33);
            float tooth = fract((grain.x+grain.y)*grain.z)-.5;
            metal += .026*tooth;

            // Perforations line up with the real split and stop where the film has separated.
            float score = band(uv.y - .79, .0025,.002);
            float dash = band(fract(uv.x * 13.) - .5,.22,.045);
            float intact = step(tear.x, uv.x*tear.y);
            metal *= 1. - .66*score*dash*intact;
            if (part == 0) metal = satinMark(metal,n,tooth);
            return clamp(metal, .035, 1.);
        }

        """ + PEARL + """
        vec4 xray(vec3 pearl, float facing, vec3 n) {
            float rim=1.-facing;
            vec3 blue=vec3(.054,.48,.98);
            vec3 ice=vec3(.61,.956,1.);
            float glow=exp(-8.*abs(length(core)-.26));
            // Emissive, premultiplied shell. The opaque, depth-tested weave shows through the centre.
            float veil=.29+.64*smoothstep(.46,1.,rim);
            float caustic=sin(9.*local.x+5.*local.z+2.*sin(local.y*6.))*sin(8.*local.y-3.*local.x);
            float haze=sin(local.y*17.+caustic*4.)*sin(17.*local.z+2.*local.x);
            vec3 lit=vec3(.01,.098,.189)+blue*(.54*glow+.40*rim+.07*caustic+.035*haze)
                + ice*(1.04*pow(rim,2.23)+.51*pow(max(0.,dot(n,normalize(vec3(-.66,.75,.39)))),12.));
            lit+=vec3(.19,.54,.72)*pow(1.-abs(caustic),10.)*(.26*glow+.14*rim);
            if (uv.x>.5) {
                lit=vec3(.003,.042,.084)+ice*(.89*pow(rim,1.52)+.88*pow(max(0.,dot(n,normalize(vec3(-.4,.4,.84)))),80.));
                veil=1.;
            }
            // Soft, directional kick across the whole shell while the lamp comes up to power.
            float kick=4.*scene.x*(1.-scene.x);
            vec4 c=mix(vec4(pearl,1.),vec4(lit,veil),scene.x);
            c.rgb+=ice*kick*(.067+.29*pow(max(0.,dot(n,normalize(vec3(-.6,.65,.49)))),2.));
            return c;
        }

        vec3 tile(vec3 pearl, vec3 n) {
            // Reverse the print on the back in object space so it reads normally from behind.
            vec2 coord=vec2(local.x*sign(local.z),-local.y)*.5+.5;
            vec2 size=vec2(.25,.5);
            vec2 st=(cell+clamp(coord,vec2(.025),vec2(.975)))*size;
            vec4 ink=texture(printMap,st);
            float shade=texture(printMap,st-vec2(0,.009)).a;
            pearl *= 1.-.13*shade;
            return pearl*(1.-ink.a)+ink.rgb*(.935+.085*n.y-.036*n.x)+.025*ink.a;
        }

        void main() {
            vec3 n = normalize(N), v = normalize(V);
            if (part < 2) {
                color = vec4(foil(n,v),1.);
                return;
            }
            float facing = clamp(dot(n,v),0.,1.);
            float shine = max(0.,dot(n,normalize(vec3(-.39,.69,.7)+v)));
            vec3 pearl = cursor(n,v);
            if (part == 3) {
                pearl = vec3(.09,.358,.682) + vec3(1.35,1.,.74)*pow(1.-facing,.93)
                    + vec3(.24,.34,.37)*max(0.,n.y) + .39*pow(shine,12.);
            } else if (part == 4) pearl = tile(pearl,n);
            color = part == 2 && scene.x > 0. ? xray(pearl, facing, n) : vec4(pearl*illumination, 1.);
        }
        """;

    static final String QUAD = """
        #version 300 es
        uniform vec2 screen;
        uniform vec4 rect;
        out vec2 uv;
        void main() {
            uv = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2. - 1.;
            vec2 xy = (rect.xy + uv * rect.zw) / screen;
            gl_Position = vec4(2.*xy.x-1., 1.-2.*xy.y, 0., 1.);
        }
        """;

    static final String OVERLAY = """
        #version 300 es
        precision highp float;
        in vec2 uv;
        uniform float pulse;
        uniform vec3 floorLight;   // strength, shadow centre and inverse width
        uniform vec3 dotColor;     // the tear dot's fill (SetupTokens.COLOR_TEAR_DOT)
        out vec4 color;
        void main() {
            float d = length(uv);
            if (pulse < -2.5) {
                // Polished blue button. Reflect a narrow softbox along its upper rim.
                float r = d / .488;
                float edge = 1. - smoothstep(.994, 1., r);
                float rim = smoothstep(.91,1.,r);
                float light = clamp(.5 - uv.y - .35*uv.x,0.,1.);
                vec3 base = mix(vec3(.055,.17,.55), vec3(.14,.54,1.),light);
                base += vec3(.035,.095,.18)*(1.-r*r);
                base *= 1.-.45*rim;
                base += vec3(.40,.68,1.) * rim * (.18 + .75*light);
                base += vec3(.42,.53,.65)*(1.-smoothstep(.0,.012,abs(r-.98)))*light;
                vec2 shadow = uv - vec2(-.04,.016);
                base *= 1.-.34*exp(-24.*dot(shadow, shadow));
                if (pulse < -3.5) base = vec3(base.b, .59*base.g, .78*base.g);
                color = vec4(base*edge,1.);
            } else if (pulse < 0.) {
                // A grazing pool of light on the black floor and a tighter contact shadow on impact.
                float pool = max(0., exp(-4.5*d*d) - .012);
                vec2 contact = vec2((uv.x - floorLight.y)*floorLight.z, uv.y*7.4);
                float occlusion = exp(-dot(contact,contact)) * (-pulse - 1.);
                color = vec4(vec3(.20,.21,.27)*pool*(1.-occlusion)*floorLight.x, 1.);
            } else {
                // The dot is drawn in the inner half of this square (r, twice d); the ripple goes out across all of it,
                // to twice the reach it had in a square half this size.
                float r = 2.*d;
                float aa = fwidth(r);
                float radius = .302 + .032*sin(6.283*pulse);
                float ink = 1.-smoothstep(radius-aa, radius+aa,r);
                float edge = 1.-smoothstep(radius+.064-aa,radius+.064+aa,r);
                float ripple = 1.-smoothstep(.016, .016+fwidth(d), abs(d - .2 - .74*pulse));
                // A soft glow of the dot's own color around it, breathing with the pulse, so it reads on any part of the
                // pouch; the ripple goes out in that color too.
                float glow = exp(-pow(max(0., r - radius) / .38, 2.)) * (.7 + .2*sin(6.283*pulse)) * (1. - smoothstep(.85, 1., r));
                float ring = max(edge, ripple*(1.-pulse)*.92);
                vec3 rgb = edge > 0. ? mix(vec3(1.), dotColor, ink) : mix(dotColor, vec3(1.), .35);
                color = vec4(rgb, max(ring, glow));
            }
        }
        """;
}
