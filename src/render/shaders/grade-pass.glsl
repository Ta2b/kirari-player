// The HDR grade in one compute pass: the light of each pixel, the anime pass, one read of the table that holds
// the look and the compression toward the display (grade-table.glsl), the OLED true black and the clip at the
// display's peak. Toward an SDR screen, the PQ rendering is brought back to SDR per pixel, without a table.
//
// Written in front by render/grade_pass.cpp: KG_WIDE and KG_HIGH (the pixels of a tile), KG_EACH (those of a
// thread, a block), KG_NODES, the parts in use (KG_TABLED, KG_CLEAN, KG_BLACK, KG_SDR, KG_EMIT) and
// kg_source(), the light of a pixel of the image.
//
// Two parts read around the pixel: the grain (6 pixels away) and the true black (blocks of 8). Each tile
// computes the luminance of its pixels and of its margin once, in shared memory.
#if KG_BLACK
#define KG_MARGIN 8
#elif KG_CLEAN
#define KG_MARGIN 6
#else
#define KG_MARGIN 0
#endif
#define KG_ROW (KG_WIDE + 2 * KG_MARGIN)
#define KG_ROWS (KG_HIGH + 2 * KG_MARGIN)
#define KG_BLOCK_ROW (KG_WIDE / 8 + 2)
#define KG_BLOCK_ROWS (KG_HIGH / 8 + 2)

#if KG_CLEAN
shared float kg_luma[KG_ROW * KG_ROWS];
#endif
#if KG_BLACK
shared uint kg_blocks[KG_BLOCK_ROW * KG_BLOCK_ROWS];
#endif

// --- The anime pass ---

// The player's HDR grade ("anime HDR" method): a fixed lift (the same in all shots: a skin, a wall, a shirt
// keep their level from one shot to the next), deep blacks according to the series, the punch (contrast,
// saturation), a shoulder below the peak. Nits of BT.2020 in and out.
const mat3 KG_RGB_TO_LMS = mat3(0.6166884418, 0.3601590705, 0.0230432935,
                                0.2651401962, 0.6358564847, 0.0990302336,
                                0.1001506451, 0.2040043234, 0.6963246774);
const mat3 KG_LMS_TO_RGB = mat3(2.1401404110, -1.2463559505, 0.1064317259,
                                -0.8848324528, 2.1631727207, -0.2783615921,
                                -0.0485790580, -0.4544909080, 1.5023562946);
const vec3 KG_OK_L = vec3(0.2104542553, 0.7936177850, -0.0040720468);

vec3 kg_oklab(vec3 q, float level, float k) {
    vec3 r = vec3(level) + (q - vec3(level)) * k;
    return (r * r * r) * KG_LMS_TO_RGB;
}

// Saturation around the gray of the same Oklab lightness, luminance kept: less of it where a channel would
// leave BT.2020.
vec3 kg_saturate(vec3 c, float y, float k) {
    vec3 q = pow(max(c * KG_RGB_TO_LMS, vec3(0.0)), vec3(1.0 / 3.0));
    float level = dot(KG_OK_L, q);
    vec3 o = kg_oklab(q, level, k);
    if (min(min(o.r, o.g), o.b) < 0.0) {
        float lo = 1.0;
        float hi = k;
        for (int i = 0; i < 8; i++) {
            float mid = 0.5 * (lo + hi);
            vec3 t = kg_oklab(q, level, mid);
            if (min(min(t.r, t.g), t.b) < 0.0) hi = mid; else lo = mid;
        }
        o = kg_oklab(q, level, lo);
    }
    o = max(o, vec3(0.0));
    float after = dot(o, KG_LUMA);
    return after > 1e-9 ? o * (y / after) : c;
}

vec3 kg_anime(vec3 c) {
    c *= kg_lift;
    // Black toe on the brightest channel: the hue does not move.
    float u = max(1.0 - kg_max(c) / kg_shadow_knee, 0.0);
    c *= 1.0 - kg_deep * u * u;
    if (kg_punch != 0.0 || kg_chroma != 1.0) {
        float y = dot(c, KG_LUMA);
        if (y > 1e-4) {
            if (kg_punch != 0.0) {
                // The exponent slides from 0.40 (below the pivot) to 0.55 (above) instead of jumping at x = 1:
                // the value was continuous, the slope was not (a Mach band in grey gradients around the pivot).
                float x = y / kg_pivot;
                float gain = pow(x, kg_punch * mix(0.40, 0.55, smoothstep(0.7, 1.4, x)));
                c *= gain;
                y *= gain;
            }
            if (kg_chroma != 1.0)
                c = kg_saturate(c, y, 1.0 + (kg_chroma - 1.0) * (1.0 - 0.6 * smoothstep(0.35 * kg_peak, kg_peak, y)));
        }
    }
    // Soft shoulder toward the peak: slope 1 at the knee, never above the top.
    float m = kg_max(c);
    float knee = 0.80 * kg_peak;
    if (m > knee) c *= (knee + (kg_peak - knee) * (1.0 - exp(-(m - knee) / (kg_peak - knee)))) / m;
    return c;
}

// --- The tile ---

vec4 kg_pixel(ivec2 p, ivec2 last) {
    return texelFetch(KG_IMAGE, clamp(p, ivec2(0), last), 0) * kg_scale;
}

// The light of the pixel t of the tile and its margin, for its neighbors.
void kg_share(ivec2 t, vec3 n) {
#if KG_CLEAN
    kg_luma[t.y * KG_ROW + t.x] = max(dot(n, KG_LUMA), 1e-4);
#endif
#if KG_BLACK
    // Positive floats sort like the bits that hold them.
    atomicMax(kg_blocks[(t.y / 8) * KG_BLOCK_ROW + t.x / 8], floatBitsToUint(max(kg_max(n), 0.0)));
#endif
}

// The pixel i of the margin: the full rows above and below the tile, then the columns on its sides.
ivec2 kg_margin(uint i) {
    const uint row = uint(KG_ROW);
    const uint margin = uint(KG_MARGIN);
    if (i < 2u * margin * row) {
        uint y = i / row;
        return ivec2(i % row, y < margin ? y : y + uint(KG_HIGH));
    }
    i -= 2u * margin * row;
    uint x = i % (2u * margin);
    return ivec2(x < margin ? x : x + uint(KG_WIDE), margin + i / (2u * margin));
}

// --- Table, grain ---

#if KG_TABLED
// The nodes are where a polynomial of the logarithm puts them (render/grade_axis.h).
vec4 kg_read(vec3 n) {
    vec3 l = log2(max(n, 0.0) + kg_axis_shift);
    vec3 node = kg_axis_low.x + l * (kg_axis_low.y + l * (kg_axis_low.z + l * (kg_axis_high.x + l * kg_axis_high.y)));
    return textureLod(KG_TABLE, (node + 0.5) / float(KG_NODES), 0.0);
}
#endif

#if KG_CLEAN
// The stack stretches shadow grain (x1.4 to x2) and the small variations of skin and bright flat areas (x3 to
// 3.5), and 8-bit steps with them. The pixel is brought to its neighborhood's luminance (3 x 3 points every 6
// pixels), goes through the stack, then gets its relative difference back as is: the stack gives the
// neighborhood's color and level, grain and steps keep their original contrast. The neighborhood is the
// points' mean where they spread like grain, the pixel itself where they spread like an edge (the linear
// model of a guided image filter): with the plain mean, a flat drifted by up to 13 % over the 6 pixels before
// an edge, and a small dark dot left eight ghosts around it. A difference above 20 % keeps the whole stack;
// smooth transition between the two.
//
// The difference goes back through the compression: a step of the logarithm of the light moves the code by its
// slope there (in the table) times that of ST 2084, a cubic fitted to 1 %. Against the exact computation, under
// 0.4 dE up to a difference of 6 %, where the neighborhood starts to lose its share.
vec3 kg_clean(vec3 n, ivec2 at) {
    const int here = (at.y + KG_MARGIN) * KG_ROW + at.x + KG_MARGIN;
    float y = kg_luma[here];
    float mean = 0.0;  // of the points' differences with the pixel
    float square = 0.0;
    for (int j = -6; j <= 6; j += 6)
        for (int i = -6; i <= 6; i += 6) {
            float d = kg_luma[here + j * KG_ROW + i] - y;
            mean += d;
            square += d * d;
        }
    mean /= 9.0;
    // Grain: 4 codes of 255 (gamma 2.4, lifted white), 0.03765 y (233.45 / y)^0.41667; its square divides.
    const float grain = 2.0 * log2(0.03765) + 0.83334 * log2(233.45);
    float level = log2(y);
    float spread = max(square / 9.0 - mean * mean, 0.0) * exp2(-1.16666 * level - grain);
    float near = max(y + mean / (1.0 + spread * spread), 1e-4);
    float apart = (level - log2(near)) * 0.69314718;  // ln(pixel / neighborhood)
    float w = 1.0 - smoothstep(0.06, 0.20, abs(apart));
    if (w <= 0.0) return kg_read(n).rgb;
    vec4 t = kg_read(n * (near / y));
    vec3 e = t.rgb;
    e += (2.0 * t.a * apart) * e * (0.431732 + e * (0.309955 * e - 0.619494));
    return w < 1.0 ? mix(kg_read(n).rgb, e, w) : e;
}
#endif

// --- True black ---

#if KG_BLACK
// OLED true black: m = max(the pixel's brightest channel, the 8 x 8 local max), in nits of the look's output;
// the local max is read bilinearly between blocks: an isolated noise pixel does not flicker from one frame to
// the next, and block edges do not show. gain = smoothstep(kg_black.x, kg_black.y, m): 0 below the first (the
// pixel is 0), then a C1 toe that joins the identity at the second (output = m * gain: slope 0 at black, 1 at
// the end); R, G and B receive the same gain: the hue does not move.
//
// The largest light of the anime pass at this place.
float kg_around(ivec2 at, ivec2 origin, ivec2 last) {
    vec2 f = (vec2(at) + 0.5) / 8.0 + 0.5;
    ivec2 lo = ivec2(f);
    f -= vec2(lo);
    // The image ends on its last block, on the four sides.
    ivec2 first = ivec2(equal(origin, ivec2(0)));
    ivec2 end = (last - origin) / 8 + 1;
    ivec2 a = clamp(lo, first, end);
    ivec2 b = clamp(lo + 1, first, end);
    vec4 m = uintBitsToFloat(uvec4(kg_blocks[a.y * KG_BLOCK_ROW + a.x], kg_blocks[a.y * KG_BLOCK_ROW + b.x],
                                   kg_blocks[b.y * KG_BLOCK_ROW + a.x], kg_blocks[b.y * KG_BLOCK_ROW + b.x]));
    return mix(mix(m.x, m.y, f.x), mix(m.z, m.w, f.x), f.y);
}
#endif

// --- SDR output ---

#if KG_SDR
// The HDR render (anime grade) brought back to SDR without touching colors: on the RGB maximum (the hue
// stays), identity up to 90% of surface white (kg_tm.x), then an extended Reinhard that puts the shot's
// highlight margin (kg_tm.y) at SDR white. The knee was at 70%, a surface white came out at 85% (light gray);
// at 90%, it comes out at 95%, and highlights keep the last 5%. Colors outside BT.709 go toward their
// luminance.
vec3 kg_to_sdr(vec3 n) {
    const mat3 to709 = mat3( 1.6604910, -0.1245505, -0.0181508,
                            -0.5876411,  1.1328999, -0.1005789,
                            -0.0728499, -0.0083494,  1.1187297);
    vec3 c = to709 * n / kg_tm.x;
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float lo = min(c.r, min(c.g, c.b));
    if (lo < 0.0) c = y > 0.0 ? vec3(y) + (c - vec3(y)) * (y / (y - lo)) : vec3(0.0);
    const float k = 0.90;
    float m = kg_max(c);
    if (m > k) {
        float u = (m - k) / (1.0 - k);
        float top = max((kg_tm.y / kg_tm.x - k) / (1.0 - k), 1.001);
        c *= (k + (1.0 - k) * min(u * (1.0 + u / (top * top)) / (1.0 + u), 1.0)) / m;
    }
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / kg_sdr_gamma));
}
#endif

// --- Emitters ---

#if KG_EMIT
// The mask of the emitter detector (emitters.hook, experimental) comes in the image's alpha. kg_emit: the
// share of the rise, 1 for the heat map, a surface's white and the display's peak; kg_ratio: displayed nits
// per nit of the PQ signal.

// Heat map of the mask (--emitters-mask): dark gray background to read the scene, blue/magenta from 1.5% to
// spot any false positive, cyan/green/yellow/orange/red/white toward 100%.
vec3 kg_heat(vec3 n, float m) {
    float y = clamp(dot(n, KG_LUMA) / max(kg_emit.z, 50.0), 0.0, 1.0);
    vec3 bg = vec3(pow(y, 0.6) * 0.14);
    if (m < 0.015) return bg * 400.0;
    vec3 col;
    if (m < 0.12) {
        col = mix(vec3(0.08, 0.12, 0.85), vec3(0.0, 0.75, 0.95), (m - 0.015) / 0.105);
    } else if (m < 0.35) {
        col = mix(vec3(0.0, 0.75, 0.95), vec3(0.15, 0.95, 0.25), (m - 0.12) / 0.23);
    } else if (m < 0.70) {
        col = mix(vec3(0.95, 0.92, 0.05), vec3(1.0, 0.30, 0.0), (m - 0.35) / 0.35);
    } else {
        col = mix(vec3(1.0, 0.15, 0.05), vec3(1.0, 1.0, 1.0), (m - 0.70) / 0.30);
    }
    return mix(bg, col, smoothstep(0.015, 0.05, m)) * 400.0;
}

// Soft rise of emitters in the margin above surfaces, from their white toward the display's peak, with hue
// kept and a soft shoulder below the peak (never hard per-channel clipping).
vec3 kg_rise(vec3 n, float m) {
    float headroom = max(kg_emit.w / max(kg_emit.z, 50.0), 1.0);
    if (headroom <= 1.001 || m <= 1e-4) return n;
    n *= pow(headroom, clamp(m * kg_emit.x, 0.0, 1.25));
    float hi = kg_max(n);
    float knee = 0.88 * kg_emit.w;
    if (hi > knee) {
        float room = max(kg_emit.w - knee, 1e-3);
        n *= (knee + room * (1.0 - exp(-(hi - knee) / room))) / hi;
    }
    return n;
}
#endif

// --- The pass ---

// The pixel `at` of the tile, of light n after the anime pass, once the luminances around it are shared.
void kg_finish(ivec2 at, ivec2 origin, ivec2 last, vec3 n, float mask) {
    if (any(greaterThan(origin + at, last))) return;
#if KG_TABLED && KG_CLEAN
    vec3 e = kg_clean(n, at);
#elif KG_TABLED
    vec3 e = kg_read(n).rgb;
#endif
#if KG_BLACK
    float around = kg_around(at, origin, last);
#if KG_TABLED
    // The thresholds are those of the look's output, brought through the compression like the image (kg_black);
    // under the light kg_dark, a pixel may be below the second one.
    if (max(kg_max(n), around) < kg_dark) {
        vec3 v = kg_nits(e);
        float m = max(kg_max(v), kg_max(kg_nits(kg_read(vec3(around)).rgb)));
        e = kg_code(v * smoothstep(kg_black.x, kg_black.y, m));
    }
#else
    n *= smoothstep(kg_black.x, kg_black.y, max(kg_max(n), around));
#endif
#endif
#if KG_SDR
    vec3 e = kg_to_sdr(n);
#elif !KG_TABLED
    vec3 e = kg_code(n);
#endif
#if KG_EMIT
    vec3 shown = kg_nits(e) * kg_ratio;
    e = kg_code((kg_emit.y > 0.5 ? kg_heat(shown, mask) : kg_rise(shown, mask)) / kg_ratio);
#endif
#if KG_TABLED
    // Above the display's peak (kg_top: its code and its nits), the three channels scale together: a clip per
    // channel after the gamut expansion would turn a saturated color's hue.
    if (kg_max(e) > kg_top.x) {
        vec3 v = kg_nits(e);
        e = kg_code(v * (kg_top.y / kg_max(v)));
    }
#endif
    imageStore(KG_OUT, origin + at, vec4(e, 1.0));
}

void kg_grade() {
    const ivec2 origin = ivec2(gl_WorkGroupID.xy) * ivec2(KG_WIDE, KG_HIGH);
    const ivec2 last = kg_size - 1;
    const ivec2 each = KG_EACH;
    const ivec2 corner = ivec2(gl_LocalInvocationID.xy) * each;
    vec3 n[KG_EACH_COUNT];
    float mask[KG_EACH_COUNT];
    for (int p = 0; p < KG_EACH_COUNT; p++) {
        vec4 px = kg_pixel(origin + corner + ivec2(p % each.x, p / each.x), last);
        n[p] = kg_anime(kg_source(px.rgb));
        mask[p] = clamp(px.a, 0.0, 1.0);
    }
#if KG_MARGIN > 0
    const uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
#if KG_BLACK
    for (uint i = gl_LocalInvocationIndex; i < uint(KG_BLOCK_ROW * KG_BLOCK_ROWS); i += threads) kg_blocks[i] = 0u;
    barrier();
#endif
    for (int p = 0; p < KG_EACH_COUNT; p++) kg_share(corner + ivec2(p % each.x, p / each.x) + KG_MARGIN, n[p]);
    for (uint i = gl_LocalInvocationIndex; i < uint(KG_ROW * KG_ROWS - KG_WIDE * KG_HIGH); i += threads) {
        ivec2 t = kg_margin(i);
        kg_share(t, kg_anime(kg_source(kg_pixel(origin + t - KG_MARGIN, last).rgb)));
    }
    barrier();
#endif
    for (int p = 0; p < KG_EACH_COUNT; p++)
        kg_finish(corner + ivec2(p % each.x, p / each.x), origin, last, n[p], mask[p]);
}
