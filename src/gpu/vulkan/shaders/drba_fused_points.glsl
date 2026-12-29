// What the feeders of the glues of fused DistilDRBA sample (drba_fused_glue_teams.comp, drba_fused_glue_columns.comp): the
// points of the input X of a block, and the order of their channels. Included after drba_fused_glue.glsl and
// fused_rows.glsl; the includer declares PART and its values, FEEDERS, SPREAD, USEFUL, MATRIX_GROUP and MATRIX_LANE.
// KIRARI_POINT_HALVES: a point waits in float16, which it is stored in; Mesa's compiler then asks the texture units for
// halves, in half of the registers.
#ifndef KIRARI_DRBA_FUSED_POINTS_GLSL
#define KIRARI_DRBA_FUSED_POINTS_GLSL

// An invocation has a column of the strip: a point in each of the two rows of a step, or in one of them if there are two
// feeders.
const uint POINTS = 2u / FEEDERS;
uint row_of(uint q) { return FEEDERS == 1u ? q : MATRIX_GROUP; }
ivec2 input_at(Spot at, uint q) {
  return ivec2(2 * at.x * int(USEFUL) - 1 + int(MATRIX_LANE), 2 * at.y + int(row_of(q)));
}
vec2 centre_of(Spot at, uint q) { return vec2(max(input_at(at, q), ivec2(0))) + 0.5; }

#ifdef KIRARI_POINT_HALVES
#define POINT1 float16_t
#define POINT3 f16vec3
#define POINT4 f16vec4
#define SAMPLED3(v) f16vec3(v)
#define SAMPLED4(v) f16vec4(v)
#else
#define POINT1 float
#define POINT3 vec3
#define POINT4 vec4
#define SAMPLED3(v) v
#define SAMPLED4(v) v
#endif

float half_tau;
uint side;  // the image that moves with the middle one

// Of each point: the flows of the next step; those of this one, the colours, the encodings by four channels, the mask
// and the attributes of the block before.
vec4 flow_ahead[2];
vec4 flow_here[2];
POINT3 colors[2][3];
POINT4 encodings[2][12];
POINT1 found[2][9];

// The channels of X that a feeder writes, eight at a time. The others are zeros.
const uint GIVEN = PART == FIXED ? 8u : (PART == MOVING ? 7u : 1u);

void ask_flows(Spot at) {
  if (PART != MOVING) return;
  [[unroll]] for (uint q = 0u; q < POINTS; ++q) flow_ahead[q] = x_flow(centre_of(at, q));
}

void ask_points(Spot at) {
  [[unroll]] for (uint q = 0u; q < POINTS; ++q) {
    const vec2 centre = centre_of(at, q);
    if (PART == FIXED) {
      [[unroll]] for (uint n = 0u; n < 3u; ++n) {
        colors[q][n] = SAMPLED3(color_at(n, centre));
        [[unroll]] for (uint i = 0u; i < 4u; ++i)
          encodings[q][4u * n + i] = SAMPLED4(encoding_at(n, i, centre * float(SPREAD)));
      }
    } else if (PART == MOVING) {
      const vec4 flow = flow_ahead[q];
      flow_here[q] = flow;
      colors[q][0] = SAMPLED3(color_at(1u, centre + flow.xy));
      colors[q][1] = SAMPLED3(color_at(side, centre + flow.zw));
      [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        encodings[q][i] = SAMPLED4(encoding_at(1u, i, centre + flow.xy));
        encodings[q][4u + i] = SAMPLED4(encoding_at(side, i, centre + flow.zw));
      }
#ifdef KIRARI_POINT_HALVES
      const float seen[9] = x_found(centre);
      [[unroll]] for (uint i = 0u; i < 9u; ++i) found[q][i] = float16_t(seen[i]);
#else
      found[q] = x_found(centre);
#endif
    }
  }
}

#ifdef KIRARI_POINT_HALVES
uvec4 eight(f16vec4 a, f16vec4 b) {
  return uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw));
}
// Before zeros, four channels, or one. In words: the optimiser folds packFloat2x16 of a constant into an invalid one.
uvec4 four(f16vec4 a) { return uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), 0u, 0u); }
uvec4 one(float a) { return uvec4(packHalf2x16(vec2(a, 0.0)), 0u, 0u, 0u); }
#else
uvec4 eight(vec4 a, vec4 b) {
  return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}
#define four(a) eight(a, vec4(0.0))
#define one(a) eight(vec4(a, 0.0, 0.0, 0.0), vec4(0.0))
#endif

// A channel goes where drba_glue_weights (nets/drba/glue.cpp) expects it among the tiles. The includer says where a point
// goes, place_of, and puts eight of its channels there, PUT_EIGHT.
void store_points(int t, Spot at) {
  [[unroll]] for (uint q = 0u; q < POINTS; ++q) {
    const int x = input_at(at, q).x;
    const bool inside = drawn(at) && x >= 0 && x < int(pc.width);
    uvec4 w[8];
    if (PART == FIXED) {
      [[unroll]] for (uint i = 0u; i < 6u; ++i) w[i] = eight(encodings[q][2u * i], encodings[q][2u * i + 1u]);
      w[6] = eight(POINT4(colors[q][0], 0.0), POINT4(colors[q][1], 0.0));
      w[7] = four(POINT4(colors[q][2], 0.0));
    } else if (PART == MOVING) {
      [[unroll]] for (uint i = 0u; i < 4u; ++i) w[i] = eight(encodings[q][2u * i], encodings[q][2u * i + 1u]);
      w[4] = eight(POINT4(colors[q][0], 2.0 * half_tau), POINT4(colors[q][1], found[q][0]));
      w[5] = eight(SAMPLED4(flow_here[q]), POINT4(found[q][1], found[q][2], found[q][3], found[q][4]));
      w[6] = four(POINT4(found[q][5], found[q][6], found[q][7], found[q][8]));
    } else {
      w[0] = one(2.0 * half_tau);
    }
    const uint to = place_of(t, row_of(q), MATRIX_LANE);
    [[unroll]] for (uint i = 0u; i < GIVEN; ++i) PUT_EIGHT(to, i, inside ? w[i] : uvec4(0u));
  }
}

#endif  // KIRARI_DRBA_FUSED_POINTS_GLSL
