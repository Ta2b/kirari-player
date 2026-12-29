// The input of a 3 × 3 Conv with stride 1 through Winograd F(4×W, 3×3) (Lavin and Gray, 2015), by tiles of
// four output rows by TILE_W columns: 24 products instead of 72 for two columns, 36 instead of 144 for four.
// The points are 0, ∞, ±√½ and ±√2, or 0, ∞ and ±1 for two columns. The square of √½ is the inverse of that of
// √2: the transforms stay near 1 and lose less in float16 than with 0, ±1, ±2.
//
// The six row points come in three stages of two: (0, ∞), then ±√½, then ±√2; the last two in a loop, whose
// code serves twice: the instruction cache of a Radeon holds 32 KB (GPUOpen, "RDNA Architecture"). Shared by
// net_conv_matrix_wino.glsl and net_conv_lane_wino.glsl, which declare TILE_W and the constants of
// net_conv_shape.glsl before it.
//
// The arrays of both shaders are globals, not parameters: RADV's front end takes seconds per pipeline to see
// through the copies that a call makes of each (Mesa 26.3).
#ifndef KIRARI_NET_WINO_TILES_GLSL
#define KIRARI_NET_WINO_TILES_GLSL

const uint TILE_H = 4u;  // output rows of a tile
const uint MAX_W = 4u;   // output columns at most
const uint COLUMN_POINTS = TILE_W + 2u;
const uint POINTS = 2u * COLUMN_POINTS;  // points of a stage

#include "net_conv_padding.glsl"

layout(std430, binding = 0) readonly buffer Source { uvec4 v[]; } src4;  // packs of eight float16 channels

// The point of pair 1 or 2, and its square: of the pair of a loop, a scalar of the compiler.
float pair_point(uint pair) { return pair == 1u ? 0.70710678 : 1.41421356; }
float pair_square(uint pair) { return pair == 1u ? 0.5 : 2.0; }

// The place of a row of the image n in the input, for a row beyond the last one that of any other, and the end of
// the rows that count, the others being zeros. The includer that finds them elsewhere defines both.
#ifndef KIRARI_SOURCE_ROW
#define KIRARI_SOURCE_ROW(n, row) ((n) * HIN + min(row, HIN - 1u))
#define KIRARI_SOURCE_END HIN
#endif

f16vec2 taps[6];           // six values in a row, for transform_pair
f16vec2 risen[2][6][4];    // [row point of the stage][window column][pair of channels], by transform_rows
f16vec2 later[2][6][4];    // the same, of the last stage
uvec4 transformed[2][6];  // [row point of the stage][column point], by transform_columns

// The two points of a pair for the six taps. ends: 0 and ∞, pair 0; otherwise the point and its opposite, which
// leave the first and the last value aside.
void transform_pair(const bool ends, uint pair, out f16vec2 first, out f16vec2 second) {
  if (ends) {
    first = fma(taps[2], f16vec2(-2.5), taps[0] + taps[4]);
    second = fma(taps[3], f16vec2(-2.5), taps[1] + taps[5]);
  } else {
    // Halves from the start: a card would convert them in every lane.
    const f16vec2 other = f16vec2(pair == 1u ? -2.0hf : -0.5hf);
    const f16vec2 point = f16vec2(pair == 1u ? 0.70710678hf : 1.41421356hf);
    const f16vec2 even = fma(taps[2], other, taps[4]);
    const f16vec2 odd = fma(taps[1], other, taps[3]);
    first = fma(odd, point, even);
    second = fma(odd, -point, even);
  }
}

// The pack q of eight input channels of the tile whose window starts at (x0, y0), at the two row points of the
// stage; with both, at those of the last stage as well, which reads the same rows. ends: the stage of 0 and ∞,
// stage 0. Before the first row or column, x0 and y0 wrap above every size. inside: the window lies in the image.
// Column by column: a window read whole would hold three times the registers.
void transform_rows(const bool ends, uint stage, uint n, uint x0, uint y0, uint q, const bool inside, const bool both) {
  const uint first_row = ends ? 0u : 1u;
  const uint last_row = ends ? 5u : 4u;
  // Inside, the bounds change nothing: they let the compiler prove that an address does not overflow, and
  // fold the columns into the reads.
  const uint column = min(x0, WIN - 1u) * (CXP / 8u);
  [[unroll]] for (uint c = 0u; c < COLUMN_POINTS; ++c) {
    uvec4 window[6];
    [[unroll]] for (uint r = first_row; r <= last_row; ++r) {
      const uint row = KIRARI_SOURCE_ROW(n, y0 + r) * WIN * (CXP / 8u) + q;
      if (inside) {
        window[r] = src4.v[row + column + c * (CXP / 8u)];
      } else {
        const uint known = (y0 + r < KIRARI_SOURCE_END ? 0xFFFFFFFFu : 0u) & (x0 + c < WIN ? 0xFFFFFFFFu : 0u);
        window[r] = src4.v[row + min(x0 + c, WIN - 1u) * (CXP / 8u)] & known;
      }
      if (CIN % 16u != 0u) window[r] = known_channels(window[r], q);
    }
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      [[unroll]] for (uint r = first_row; r <= last_row; ++r) taps[r] = entry(unpackFloat2x16(window[r][k]));
      transform_pair(ends, stage, risen[0][c][k], risen[1][c][k]);
      if (both) transform_pair(false, 2u, later[0][c][k], later[1][c][k]);
    }
  }
}

// Then at every column point.
void transform_columns() {
  [[unroll]] for (uint u = 0u; u < 2u; ++u) {
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      [[unroll]] for (uint c = 0u; c < COLUMN_POINTS; ++c) taps[c] = risen[u][c][k];
      if (TILE_W == 2u) {
        transformed[u][0][k] = packFloat2x16(taps[0] - taps[2]);
        transformed[u][1][k] = packFloat2x16(taps[3] - taps[1]);
        transformed[u][2][k] = packFloat2x16(taps[1] + taps[2]);
        transformed[u][3][k] = packFloat2x16(taps[2] - taps[1]);
      } else {
        [[unroll]] for (uint pair = 0u; pair < COLUMN_POINTS / 2u; ++pair) {
          f16vec2 first, second;
          transform_pair(pair == 0u, pair, first, second);
          transformed[u][2u * pair][k] = packFloat2x16(first);
          transformed[u][2u * pair + 1u][k] = packFloat2x16(second);
        }
      }
    }
  }
}
void transform_tile(const bool ends, uint stage, uint n, uint x0, uint y0, uint q, const bool inside) {
  transform_rows(ends, stage, n, x0, y0, q, inside, false);
  transform_columns();
}
#endif  // KIRARI_NET_WINO_TILES_GLSL
