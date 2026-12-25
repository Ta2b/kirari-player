// ArtCNN in one dispatch (artcnn.comp): the activations on their way from a layer to the next, and the three
// wide layers. A wide layer is a 3 × 3 of all the channels through Winograd F(2,3) in both directions: for
// two rows of two columns, sixteen products of the channels instead of thirty-six. The layer before leaves
// its rows at the four vertical points. The products are made by the lanes (artcnn_lanes.glsl) or by the
// matrix units of the card (artcnn_tiles.glsl).
#ifndef KIRARI_ARTCNN_WIDE_GLSL
#define KIRARI_ARTCNN_WIDE_GLSL

// --- From a layer to the next ---

// The last two rows of the lane that a wide layer has read, for each of the three. The first layer leaves
// its own in held[0]; the one that a wide layer leaves is always held[1] (turn_held).
f16vec2 held[3][2][8];

void turn_held() {
  const f16vec2 was[2][8] = held[1];
  held[1] = held[2];
  held[2] = was;
}

void store_acts(uint plane, f16vec2 v[8]) {
  [[unroll]] for (uint e = 0u; e < 2u; ++e)
    acts[act_at(plane, 2u * part + e, side, pair + 2u)] =
        uvec4(packFloat2x16(v[4u * e]), packFloat2x16(v[4u * e + 1u]), packFloat2x16(v[4u * e + 2u]),
              packFloat2x16(v[4u * e + 3u]));
}

// Two new rows at the points of the next wide layer, with the two before them.
void give_wide(inout f16vec2 was[2][8], f16vec2 n[2][8]) {
  f16vec2 p[4][8];
  [[unroll]] for (uint i = 0u; i < 8u; ++i) {
    p[0][i] = was[0][i] - n[0][i];
    p[1][i] = was[1][i] + n[0][i];
    p[2][i] = n[0][i] - was[1][i];
    p[3][i] = n[1][i] - was[1][i];
  }
  [[unroll]] for (uint k = 0u; k < 4u; ++k) store_acts(k, p[k]);
  was = n;
}

// --- Wide layers ---

#ifdef KIRARI_ARTCNN_TILES
#include "artcnn_tiles.glsl"
#else
#include "artcnn_lanes.glsl"
#endif

// The wide layer k, 0 to 2: its rows y and y + 1, of the column x.
void wide_layer(uint k, int y, int x, bool rim, out f16vec2 n[2][8]) {
  wide_rows(k, n);
  [[unroll]] for (uint r = 0u; r < 2u; ++r)
    [[unroll]] for (uint i = 0u; i < 8u; ++i) n[r][i] = max(n[r][i], f16vec2(0.0));
  if (rim) keep_inside(n, y, x);
}

#endif  // KIRARI_ARTCNN_WIDE_GLSL
