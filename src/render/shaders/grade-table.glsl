// The table of the HDR grade: what becomes of a light once it leaves the anime pass. Each node goes through
// the look (the LUT stack and its softened toe) and the compression toward the display, up to the clip at its
// peak, which the pass does itself: a corner there would not survive the interpolation.
//
// rgb: the PQ code. a: half the slope of the compression, d ln(shown) / d ln(look), 1 where colors follow the
// curve of grays: the pass puts the grain back on this side of it.
//
// Written in front by render/grade_pass.cpp: KG_NODES, KG_LOOK, KG_DISPLAY and KG_VIVID (what the table goes
// through), KG_MOVED (the sliders of the LUTs moved from 0), and kg_stack(), the LUTs chained at their strengths,
// through kg_lut(). Under KG_VIVID, the stack only reaches colors through the curve of grays (kg_axis_gray) and
// what its sliders add: the table does not walk it with the sliders at 0.

// A LUT at the PQ code c, trilinear. The texture unit interpolates with weights of 8 bits: over the nineteen
// steps of the stack, they moved a color by 0.1 dE on average, more than the table itself (0.06).
vec3 kg_lut(sampler3D lut, vec3 at, float last) {
    at = clamp(at, 0.0, 1.0) * last;
    ivec3 lo = min(ivec3(at), ivec3(last) - 1);
    vec3 t = at - vec3(lo);
    vec3 a = mix(texelFetch(lut, lo, 0).rgb, texelFetch(lut, lo + ivec3(1, 0, 0), 0).rgb, t.x);
    vec3 b = mix(texelFetch(lut, lo + ivec3(0, 1, 0), 0).rgb, texelFetch(lut, lo + ivec3(1, 1, 0), 0).rgb, t.x);
    vec3 c = mix(texelFetch(lut, lo + ivec3(0, 0, 1), 0).rgb, texelFetch(lut, lo + ivec3(1, 0, 1), 0).rgb, t.x);
    vec3 d = mix(texelFetch(lut, lo + ivec3(0, 1, 1), 0).rgb, texelFetch(lut, lo + ivec3(1, 1, 1), 0).rgb, t.x);
    return clamp(mix(mix(a, b, t.y), mix(c, d, t.y), t.z), 0.0, 1.0);
}

//@KG_STACK@

#if KG_LOOK

// --- The look ---

// The stack, then its softened toe (docs/anime-hdr.md). The base LUT rendered everything below RGB 16 black
// (0.30 nit rendered at 0.02): night details disappeared. Below RGB 48 (where the stack is almost the
// identity), the image leaves the stack for a toe of slope 1.3 in log (the stack had 2), hue kept; the stack
// takes back its whole share between RGB 32 and RGB 48. Pure black stays true black: 0 below RGB 4, whole toe
// from RGB 8. The thresholds are the 8-bit codes of a source at gamma 2.4, on the RGB maximum: (c / 255)^2.4
// * kg_toe, the source's lifted white. Same computation: render/output_tune.h.
// `first`: where the strengths of the stack start in kg_mix.
vec3 kg_look(vec3 n, vec3 code, int first) {
    vec3 graded = kg_nits(kg_stack(code, first));
    float join = 1.8167e-2 * kg_toe;  // RGB 48
    float m = kg_max(n);
    if (m >= join) return graded;
    m = max(m, 1e-9);
    float toe = join * pow(m / join, 1.3) * smoothstep(4.6693e-5 * kg_toe, 2.4644e-4 * kg_toe, m);  // RGB 4 and 8
    float share = smoothstep(log(6.8654e-3 * kg_toe), log(join), log(m));  // RGB 32
    return mix(n * (toe / m), graded, share);
}

#endif  // KG_LOOK

#if KG_DISPLAY

// --- The compression toward the display ---

// The HDR output announces its real maximum (--hdr-metadata): the compositor has nothing left to compress,
// and this brings the LUT stack back to the display. The stack was tuned by eye under the compression KWin
// applied without metadata (modified Reinhard on ICtCp intensity, from 10,000 nits toward the peak, KWin's
// colormanagement.glsl): the same curve serves here, its top (kg_curve) set for a surface's white to come out
// at the "Surface white" setting (render/output_tune.h). Without a stack, the curve is the identity. The
// compositor puts PQ white (203 nits) at kg_reference: k = kg_reference / 203.
const mat3 KG_TO_LMS = mat3(1688.0, 683.0, 99.0, 2146.0, 2951.0, 309.0, 262.0, 462.0, 3688.0) / 4096.0;
// Its inverse, in double, rounded to float.
const mat3 KG_FROM_LMS = mat3( 3.436606694, -0.791329556, -0.025949900,
                              -2.506452119,  1.983600452, -0.098913715,
                               0.069845424, -0.192270896,  1.124863614);

vec3 kg_compress(vec3 n, float curve) {
    float k = kg_reference / 203.0;
    vec3 lms = kg_code(KG_TO_LMS * (n * k));
    float intensity = 0.5 * (lms.x + lms.y);
    float rel = kg_nits(vec3(intensity)).x / kg_reference;
    float in_range = 10000.0 * k / kg_reference;
    float out_range = curve / kg_reference;
    float v = (out_range * (1.0 + in_range) - in_range) / (in_range * in_range);
    rel = rel * (1.0 + rel * v) / (1.0 + rel);
    float mapped = kg_code(vec3(rel * kg_reference)).x;
    // ICtCp: Ct and Cp kept, the intensity changed; L', M' and S' move together by this difference.
    return max(KG_FROM_LMS * kg_nits(lms + (mapped - intensity)), 0.0) * (kg_gain / k);
}

// Anime gamut expansion: the render stays almost entirely within the source's BT.709 (99% of pixels over 25
// frames), while the HDR display shows P3. Like libplacebo's "saturation" mode, a color read in BT.709 is
// placed back on the P3 primaries; here only for the kg_gamut share, and weighted: nothing on grays and pale
// tones (BT.709 saturation below 0.15), nothing on the skin hue band (faces do not turn orange, nor brick red
// in the shade). BT.2020 luminance is kept: only the color expands.
const mat3 KG_2020_TO_709 = mat3( 1.6604910, -0.1245505, -0.0181508,
                                 -0.5876411,  1.1328999, -0.1005789,
                                 -0.0728499, -0.0083494,  1.1187297);
const mat3 KG_709_AS_P3 = mat3(0.7538330, 0.0457438, -0.0012103,
                               0.1985974, 0.9417772,  0.0176017,
                               0.0475696, 0.0124790,  0.9836086);

vec3 kg_expand(vec3 n) {
    vec3 c = KG_2020_TO_709 * n;
    float hi = kg_max(c);
    float d = hi - min(c.r, min(c.g, c.b));
    if (hi <= 1e-6) return n;
    // A color already slightly outside BT.709 (a negative channel, what the stack makes of vivid blues) is
    // expanded like the others: the expansion is linear, continuous at the boundary. Left as is, it switched
    // from one grain to the next between "expanded" and "not expanded" (23 nits of blue difference on a flat
    // blue area) and made patches.
    float sat = min(d / hi, 1.0);
    // Returned before the hue, which divides by d: a gray has none.
    if (sat <= 0.15) return n;
    // HSV hue (0 to 1): anime skin sits between orange-red and orange-yellow. In linear light, its HSV
    // saturation already goes from 0.5 to 0.8 (an SDR skin (255, 199, 158): 0.65, 0.74 after the stack);
    // beyond 0.9, these are clear reds and oranges (fire, hair), expanded.
    float hue = hi == c.r ? mod((c.g - c.b) / d, 6.0) / 6.0
                          : (hi == c.g ? ((c.b - c.r) / d + 2.0) / 6.0 : ((c.r - c.g) / d + 4.0) / 6.0);
    float skin = smoothstep(0.0, 0.03, hue) * (1.0 - smoothstep(0.11, 0.15, hue)) * (1.0 - smoothstep(0.85, 0.95, sat));
    // The shade of a skin leans to red, past hue 0 at dusk: (209, 136, 136) gained 1.7 times its chroma when
    // the lit skin beside it gained 1.3.
    float turned = hue > 0.5 ? hue - 1.0 : hue;
    float shade = smoothstep(-0.045, -0.015, turned) * (1.0 - smoothstep(0.03, 0.06, turned)) * (1.0 - smoothstep(0.82, 0.95, sat));
    vec3 wide = mix(n, KG_709_AS_P3 * c, kg_gamut * smoothstep(0.15, 0.60, sat) * (1.0 - max(skin, shade)));
    float y = dot(wide, KG_LUMA);
    return y > 1e-9 ? wide * (dot(n, KG_LUMA) / y) : n;
}

#if KG_VIVID

// --- The light, the hue and the saturation of colors ---

// The stack and the compression give each color a light of its own: a pastel green twice that of the source, pink
// hair or a skin at dusk 1.35 times, a violet of magic no more than it had; they turn the hues (13 degrees on a
// violet, 28 on a dark color), triple the chroma of dark stone, and carry all that is vivid to the edge of P3,
// where 60 and 100 % of saturation look the same. The three are set here from the color of the pixel alone.

// What the display gives a gray of light y before the look, on the curve of render/output_tune.h (curved_gray).
float kg_gray(float y) {
    float at = clamp(kg_node(vec3(y)).x, 0.0, float(KG_NODES - 1) - 1e-3);
    int i = int(at);
    return mix(kg_axis_gray[i], kg_axis_gray[i + 1], at - float(i));
}

const mat3 KG_LMS_TO_LAB = mat3(0.2104542553,  0.7936177850, -0.0040720468,
                                1.9779984951, -2.4285922050,  0.4505937099,
                                0.0259040371,  0.7827717662, -0.8086757660);
const mat3 KG_LAB_TO_LMS = mat3(1.0,  0.3963377774,  0.2158037573,
                                1.0, -0.1055613458, -0.0638541728,
                                1.0, -0.0894841775, -1.2914855480);

vec3 kg_lab(vec3 n) {
    return pow(max(n * KG_RGB_TO_LMS, vec3(0.0)), vec3(1.0 / 3.0)) * KG_LMS_TO_LAB;
}

const mat3 KG_709_TO_2020 = mat3(0.6274040, 0.0690970, 0.0163916,
                                 0.3292820, 0.9195400, 0.0880132,
                                 0.0433136, 0.0113612, 0.8955950);
const mat3 KG_2020_TO_P3 = mat3( 1.3435783, -0.0652975,  0.0028218,
                                -0.2821797,  1.0757879, -0.0195985,
                                -0.0613986, -0.0104905,  1.0167767);

float kg_least(vec3 c) {
    return min(c.r, min(c.g, c.b));
}

// The light of a color of lightness 1 in Oklab.
vec3 kg_tinted(vec2 ab) {
    vec3 q = vec3(1.0, ab) * KG_LAB_TO_LMS;
    return (q * q * q) * KG_LMS_TO_RGB;
}

// How much further P3 goes than BT.709 at this hue (radians; render/gamut_widening.h).
float kg_wide(float hue) {
    float at = fract(hue / 6.28318531) * 180.0;
    int i = int(at);
    return mix(kg_widening[i % 180], kg_widening[(i + 1) % 180], at - float(i));
}

#if KG_MOVED
// What the sliders of the LUTs make of the chroma: that of the stack at their strengths, over that at rest.
float kg_moved(vec3 source) {
    vec3 code = kg_code(source);
    vec3 now = kg_lab(kg_compress(kg_look(source, code, 0), kg_curve));
    vec3 rest = kg_lab(kg_compress(kg_look(source, code, KG_SLOTS), kg_curve_rest));
    // The hundredth: the stack barely tints grays, not by the same share from one strength to another.
    return (length(now.yz) / max(now.x, 1e-6) + 0.01) / (length(rest.yz) / max(rest.x, 1e-6) + 0.01);
}
#endif

// `source`: the light before the look.
vec3 kg_vivid(vec3 source) {
    vec3 c = max(KG_2020_TO_709 * source, 0.0);
    float hi = kg_max(c);
    if (hi <= 1e-6) return vec3(0.0);
    float light = dot(source, KG_LUMA);
    float lo = kg_least(c);
    float d = max(hi - lo, 1e-9);
    // Hue in turns, from -0.5 to 0.5: 0 red, 0.083 orange, 0.167 yellow. Saturation and `code` on the codes of
    // the source (gamma 2.4, 1 at its lifted white).
    float hue = (hi == c.r ? (c.g - c.b) / d : (hi == c.g ? (c.b - c.r) / d + 2.0 : (c.r - c.g) / d + 4.0)) / 6.0;
    if (hue > 0.5) hue -= 1.0;
    float saturation = 1.0 - pow(lo / hi, 1.0 / 2.4);
    float code = pow(hi / kg_toe, 1.0 / 2.4);

    // The light: a color gets the gain of the gray whose level lies between its luminance and its brightest
    // channel, nearer the latter; nearer the former on skins, which would shine.
    float warm = smoothstep(-0.07, -0.015, hue) * (1.0 - smoothstep(0.115, 0.165, hue));
    float skin = warm * (1.0 - smoothstep(0.55, 0.85, saturation));
    float level = light * pow(hi / light, mix(0.80, 0.35, skin));
    float gray = kg_gray(level);
    float wanted = light / level * gray;
    // A vivid color at the top of its channel is a light: up to 30 % more, the darker the color the more.
    float room = max(1.0 - wanted / kg_ends.x, 0.0);
    wanted *= exp(0.30 * smoothstep(0.35, 0.95, saturation) * smoothstep(0.55, 1.0, code) * room * room);

    // The chroma, over the lightness (Oklab), and the share it makes of that of the purest color of its tint in
    // BT.709: the light without its gray. The hue stays the source's.
    vec3 lab = kg_lab(source);
    float own = length(lab.yz) / lab.x;
    vec2 way = own > 1e-6 ? lab.yz / (own * lab.x) : vec2(1.0, 0.0);
    float angle = atan(way.y, way.x);
    vec3 purest = kg_lab(KG_709_TO_2020 * (c - lo));
    float most = max(length(purest.yz) / max(purest.x, 1e-6), 1e-6);
    float share = min(own / most, 1.0);

    // The dark vivid colors, blood or night, get up to 57 % more light than grays, the purer the more: the stack
    // doubled it on a red and a blue alone, flat from one shade to the next, then in a step.
    wanted *= exp(0.45 * clamp(log(hi / light) / 1.3, 0.0, 1.0) * pow(share, 2.5) * smoothstep(0.03, 0.17, code) *
                  (1.0 - smoothstep(0.40, 0.90, code)));

    // The gain of the chroma: 1.8 times at most, 1.3 to 1.6 on skins and browns, about half of that in the dark,
    // where stone and wood turned blood red, and less near white.
    float flesh = smoothstep(-0.21, 0.42, angle) * (1.0 - smoothstep(1.47, 2.02, angle));
    float force = mix(mix(0.40, 0.45, flesh), 1.0, smoothstep(0.08, mix(0.30, 0.42, flesh), code)) *
                  mix(1.0, 0.78, smoothstep(0.65, 1.0, code));
#if KG_MOVED
    float moved = mix(1.0, kg_moved(source), smoothstep(0.18, 0.37, code));
#else
    float moved = 1.0;
#endif
    // The same law for the color and for the purest of its tint, in shares of the edge of P3: the second lands on
    // it, and the first comes as close as it is pure. What is vivid keeps its shades.
    vec2 pure = vec2(share, 1.0);
    vec2 gain = mix(0.80 * mix(vec2(0.65), vec2(1.0), smoothstep(0.0, 0.25, pure)),
                    0.32 + 0.25 * smoothstep(0.35, 0.90, pure), flesh);
    float wide = kg_wide(angle);
    vec2 grown = pure * (1.0 + force * gain) * max(moved, 1.0) / wide;
    float reached = grown.x;
    if (grown.y > 1.0) reached *= pow(1.0 + pow(grown.x, 6.0) * (1.0 - pow(grown.y, -6.0)), -1.0 / 6.0);
    reached *= min(moved, 1.0);
    float chroma = d > 1e-5 * hi ? most * wide * reached : own;

    vec3 o = kg_tinted(way * chroma);
    if (kg_least(KG_2020_TO_P3 * o) < 0.0) {
        // kg_wide rounds the corners of the edges: back inside P3, at the same hue.
        float inside = 0.0;
        float outside = chroma;
        for (int i = 0; i < 14; i++) {
            float middle = 0.5 * (inside + outside);
            if (kg_least(KG_2020_TO_P3 * kg_tinted(way * middle)) < 0.0) outside = middle;
            else inside = middle;
        }
        o = kg_tinted(way * inside);
    }
    o = max(o, 0.0) * (wanted / dot(o, KG_LUMA));

    // A soft end below the display's peak for what the brightest channel has above the gray of this level.
    float m = kg_max(o);
    float knee = clamp(gray, 0.8 * kg_ends.y, 0.999 * kg_ends.y);
    float over = kg_ends.y - knee;
    return m > knee ? o * ((knee + over * (1.0 - exp((knee - m) / over))) / m) : o;
}

#endif  // KG_VIVID

// What the display makes of a light after the look, of light `source` before it.
vec3 kg_shown(vec3 n, vec3 source) {
#if KG_VIVID
    return kg_vivid(source);
#else
    return kg_expand(kg_compress(n, kg_curve));
#endif
}

#endif  // KG_DISPLAY

// --- The nodes ---

// Between two nodes the table reads a straight line, which stays above a curve that bends upward: the toe came
// out 1 dE too light at RGB 7. Each node is moved against the bend by a twelfth of its second difference along
// each axis, the best line through the curve rather than through its nodes (least squares, second order). Over
// ten real frames, the mean gap falls by 12 to 59 %.
//
// A tile holds KG_BOX nodes a side and one more on each face, in shared memory; each of its 8 x 16 threads takes
// 4 of them.
const int KG_BOX = 8;
const int KG_BOXED = KG_BOX + 2;
shared vec3 kg_codes[KG_BOXED * KG_BOXED * KG_BOXED];

int kg_place(ivec3 p) {
    return ((p.z + 1) * KG_BOXED + p.y + 1) * KG_BOXED + p.x + 1;
}

vec3 kg_light(ivec3 p) {
    return vec3(kg_axis_nits[p.x], kg_axis_nits[p.y], kg_axis_nits[p.z]);
}

// The light of a node after the look; before it where colors follow the curve of grays.
vec3 kg_seen(ivec3 p) {
    vec3 n = kg_light(p);
#if KG_LOOK && !KG_VIVID
    n = kg_look(n, vec3(kg_axis_code[p.x], kg_axis_code[p.y], kg_axis_code[p.z]), 0);
#endif
    return n;
}

vec3 kg_shown_code(vec3 n, vec3 source) {
#if KG_DISPLAY
    n = kg_shown(n, source);
#endif
    return kg_code(n);
}

float kg_slope(vec3 n, vec3 source) {
#if KG_VIVID
    // The light follows the curve of grays: grain keeps its contrast in the source, neither the curve's nor
    // the compression's.
    return 1.0;
#elif KG_DISPLAY
    float above = dot(kg_shown(n * 1.05, source * 1.05), KG_LUMA);
    float below = dot(kg_shown(n / 1.05, source / 1.05), KG_LUMA);
    if (below > 1e-6) return log(above / below) / (2.0 * log(1.05));
#endif
    return 1.0;
}

void kg_build() {
    const ivec3 origin = ivec3(gl_WorkGroupID) * KG_BOX;
    const ivec3 last = ivec3(KG_NODES - 1);
    const ivec3 first = ivec3(gl_LocalInvocationID.x, gl_LocalInvocationID.y % 8u, gl_LocalInvocationID.y / 8u * 4u);
    float slope[4];
    for (int i = 0; i < 4; i++) {
        ivec3 p = first + ivec3(0, 0, i);
        ivec3 node = min(origin + p, last);
        vec3 n = kg_seen(node);
        kg_codes[kg_place(p)] = kg_shown_code(n, kg_light(node));
        slope[i] = kg_slope(n, kg_light(node));
    }
    // The six faces around the tile, 64 nodes each.
    const uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
    for (uint i = gl_LocalInvocationIndex; i < uint(6 * KG_BOX * KG_BOX); i += threads) {
        int face = int(i) / (KG_BOX * KG_BOX);
        ivec3 p = ivec3((face & 1) == 0 ? -1 : KG_BOX, int(i) % KG_BOX, (int(i) / KG_BOX) % KG_BOX);
        p = face < 2 ? p : (face < 4 ? p.yxz : p.yzx);
        ivec3 node = clamp(origin + p, ivec3(0), last);
        kg_codes[kg_place(p)] = kg_shown_code(kg_seen(node), kg_light(node));
    }
    barrier();
    for (int i = 0; i < 4; i++) {
        ivec3 p = first + ivec3(0, 0, i);
        ivec3 node = origin + p;
        if (any(greaterThan(node, last))) return;
        vec3 code = kg_codes[kg_place(p)];
        vec3 bend = vec3(0.0);
        for (int axis = 0; axis < 3; axis++) {
            if (node[axis] == 0 || node[axis] == last[axis]) continue;
            ivec3 along = ivec3(equal(ivec3(axis), ivec3(0, 1, 2)));
            bend += kg_codes[kg_place(p - along)] - 2.0 * code + kg_codes[kg_place(p + along)];
        }
        imageStore(KG_TABLE, node, vec4(clamp(code - bend / 12.0, 0.0, 1.0), 0.5 * slope[i]));
    }
}
