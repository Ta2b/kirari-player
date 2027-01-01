// The last layer of a block of fused RIFE, a 4 × 4 ConvTranspose of stride 2, with the DepthToSpace after it, on
// cooperative matrices of 16 × 16 × 16 with float sums: what rife_fused_tables_matrix.comp and
// rife_fused_motion_matrix.comp share (the counterpart of gpu/nvidia/nets/rife/head_direct.cuh).
//
// The layer is a 2 × 2 convolution of the corners between the features: the four outputs around a corner read the
// same four features, each with its own weights, and the DepthToSpace makes a square of 4 × 4 pixels of them. The
// values of these pixels that the network uses fill TILES matrices of sixteen corners by sixteen values
// (nets/rife/ends.cpp gives their order).
//
// The features are cut in strips of sixteen corners, whose rows follow each other in one list, a strip after the
// other; the row of zeros under a strip is also the one above the next. A group takes its share of this list, one row
// per step: the row ends the corners above it and begins those below it. A step reads the next row from the memory
// while the matrices multiply, and writes what the one before made; one barrier ends it.
//
// The weights stay in the registers of the subgroups: one makes a tile of outputs or several (OUTS), or two share them
// (SPLIT), one for the features above the corners, whose sums go to the other through the shared memory.
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef KIRARI_MATRIX_EMULATED
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#endif

// Subgroups of 32 invocations required by the host.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint CIN = 64;    // channels of the features, a multiple of 16
layout(constant_id = 3) const uint OUTS = 1;    // tiles of outputs of a subgroup
layout(constant_id = 4) const uint SPLIT = 1;   // subgroups that share them: 1 or 2
layout(constant_id = 5) const uint B_COLS = 0;  // 1: the tiles of the weights stored in columns

layout(std430, binding = 0) readonly restrict buffer Feature { uvec4 v[]; } feature;
// The tiles of the weights: [tile of outputs][feature above, below][left, right][input channels / 16].
layout(std430, binding = 1) readonly restrict buffer Weights { float16_t v[]; } weights;
layout(std430, binding = 2) readonly restrict buffer Bias { float v[]; } bias;  // of the TILES tiles, sixteen times

layout(push_constant) uniform Push {
  uint f_height;  // of the features
  uint f_width;
} pc;

const uint TILES = KIRARI_CORNER_TILES;
const uint KT = CIN / 16u;                               // tiles of sixteen input channels
const uint HELD = 2u * KT * OUTS * (3u - SPLIT);         // of weights, by subgroup
const uint SHARES = gl_WorkGroupSize.x / (32u * SPLIT);  // of the outputs, in a group
const uint WINDOW = 17u;                                 // features around the corners of a row

// Shared memory, in uvec4: two rows of features, by packs of eight channels and an empty one (no bank conflict
// between the rows of a tile); the sums that the subgroups hand over, for two steps; then the outputs of each.
const uint PACKS = 2u * KT;
const uint PITCH = PACKS + 1u;
const uint ROW = WINDOW * PITCH;
const uint GIVEN = 64u * OUTS * SHARES * (SPLIT - 1u);
const uint GIVEN_AT = 2u * ROW;
const uint OWN_AT = GIVEN_AT + 2u * GIVEN;
shared uvec4 scratch[OWN_AT + 32u * OUTS * SHARES];
#define MATRIX_INPUT_STRIDE PITCH
#define KIRARI_MATRIX_ACC16
#include "net_matrix.glsl"

// The first tile of outputs of the subgroup, whether it multiplies the features below the corners, and its tiles of
// weights: [tile of outputs][left, right][input channels / 16], of the features above, then of those below.
uint tile;
bool below;
uint held_tile(uint i) {
  const uint half_ = SPLIT == 1u ? i / (HELD / 2u) : (below ? 1u : 0u);
  const uint in_half = SPLIT == 1u ? i % (HELD / 2u) : i;
  const uint o = in_half / (2u * KT);
  return (min(tile + o, TILES - 1u) * 2u + half_) * 2u * KT + in_half % (2u * KT);
}

// A row of the list: its strip, and its row there. Before the list, a strip that does not exist.
#define Spot ivec2

// By the includer. ask: what the writes of the next step need, by the o-th tile of the subgroup, at a row of corners.
// write: two uvec4 for each corner of a tile, one per invocation, sixteen halves.
void ask(uint o, uint tile, Spot at);
void write(uint o, uint tile, uvec4 values, Spot at);
// The first of the 4 × 4 pixels of the corner that the invocation writes.
ivec2 corner_pixel(Spot at) { return 4 * ivec2(16 * at.x + int(MATRIX_LANE / 2u), at.y) - 2; }

int rows, strips;

Spot spot(int i) {
  const int strip = (i + rows) / rows - 1;
  return Spot(strip, i - strip * rows);
}

// Pack p of a row of features: the packs of a feature, then those of the next one.
uvec4 feature_pack(Spot at, uint p) {
  const int x = 16 * at.x - 1 + int(p / PACKS);
  const bool inside = at.x >= 0 && at.x < strips && at.y < int(pc.f_height) && x >= 0 && x < int(pc.f_width);
  const uvec4 v = feature.v[inside ? (uint(at.y) * pc.f_width + uint(x)) * PACKS + p % PACKS : 0u];
  return inside ? v : uvec4(0u);
}
const uint READS = (WINDOW * PACKS + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x;
uvec4 ahead[READS];
uint pack_of(uint q) { return min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, WINDOW * PACKS - 1u); }
void ask_features(Spot at) {
  [[unroll]] for (uint q = 0u; q < READS; ++q) ahead[q] = feature_pack(at, pack_of(q));
}
void store_features(uint n) {
  [[unroll]] for (uint q = 0u; q < READS; ++q) {
    const uint p = pack_of(q);
    scratch[(n & 1u) * ROW + p / PACKS * PITCH + p % PACKS] = ahead[q];
  }
}

void main() {
  rows = int(pc.f_height) + 1;
  strips = int(pc.f_width) / 16 + 1;
  const int length = rows * strips, groups = int(gl_NumWorkGroups.x), g = int(gl_WorkGroupID.x);
  const int start = g * (length / groups) + min(g, length % groups);
  const int count = length / groups + (g < length % groups ? 1 : 0);

  const uint share = MATRIX_GROUP / SPLIT;
  const bool above = MATRIX_GROUP % SPLIT == 0u;  // multiplies the features above the corners
  below = MATRIX_GROUP % SPLIT == SPLIT - 1u;     // those below, and writes
  // The last subgroups may have fewer tiles of outputs than the others, or none.
  tile = (gl_WorkGroupID.y * SHARES + share) * OUTS;
  const bool mine = tile < TILES;
  const uint own = OWN_AT + 32u * OUTS * share;
  const uint given = GIVEN_AT + 64u * OUTS * share;

  ask_features(spot(start - 1));
  MatrixWeights held[HELD];
  [[unroll]] for (uint i = 0u; i < HELD; ++i) held[i] = matrix_weights(held_tile(i));
  barrier();
  const uint BELOW = SPLIT == 1u ? HELD / 2u : 0u;
  MatrixFloats base[OUTS];
  [[unroll]] for (uint o = 0u; o < OUTS; ++o)
    MATRIX_LOAD(base[o], bias.v, 16u * min(tile + o, TILES - 1u), 16u * TILES)

  MatrixSums open[OUTS];  // of the corners below the row of a step
  [[unroll]] for (uint o = 0u; o < OUTS; ++o) open[o] = matrix_sums(0.0);
  store_features(0u);
  barrier();
  // Step n multiplies the row start - 1 + n of the features, which ends the corners above it, those of the same row
  // of the list.
  [[dont_unroll]] for (int n = 0; n < count + 2; ++n) {
    const uint now = uint(n);
    const int i = start - 1 + n;
    if (n > 1 && below) {
      [[unroll]] for (uint o = 0u; o < OUTS; ++o)
        if (tile + o < TILES) write(o, tile + o, scratch[own + 32u * o + MATRIX_LANE], spot(i - 1));
    }
    if (n > 0 && n <= count && below) {
      [[unroll]] for (uint o = 0u; o < OUTS; ++o)
        if (tile + o < TILES) ask(o, tile + o, spot(i));
    }
    matrix_barrier();
    if (n < count) ask_features(spot(i + 1));
    if (n <= count && mine) {
      MatrixSums done[OUTS];
      [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
        if (SPLIT == 1u) done[o] = open[o];
        open[o] = matrix_sums(0.0);
      }
      [[unroll]] for (uint v = 0u; v < 2u; ++v) {
        KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < KT; ++k) {
          const MatrixInput a = matrix_input((now & 1u) * ROW + v * PITCH + 2u * k);
          [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
            const uint t = (2u * o + v) * KT + k;
            if (SPLIT == 1u) done[o] = matrix_multiply_add(a, held[BELOW + t], done[o]);
            open[o] = matrix_multiply_add(a, held[t], open[o]);
          }
        }
      }
      [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
        MatrixFloats f;
        if (SPLIT == 1u) {
          f = matrix_floats(done[o]);
        } else {
          // The products of the features above go to the subgroup of those below, one step later.
          if (above) matrix_floats_to_scratch(matrix_floats(open[o]), given + (now & 1u) * GIVEN + 64u * o);
          if (below) {
            f = matrix_floats_from_scratch(given + (1u - (now & 1u)) * GIVEN + 64u * o);
            const MatrixFloats last = matrix_floats(open[o]);
            [[unroll]] for (uint e = 0u; e < MATRIX_VALUES(f); ++e) MATRIX_VALUE(f, e) += MATRIX_VALUE(last, e);
          }
        }
        if (n > 0 && below) {
          MatrixHalves h;
          [[unroll]] for (uint e = 0u; e < MATRIX_VALUES(h); ++e)
            MATRIX_VALUE(h, e) =
                float16_t(clamp(MATRIX_VALUE(f, e) + MATRIX_VALUE(base[o], e), -65504.0, 65504.0));
          matrix_to_scratch(h, own + 32u * o);
        }
      }
    }
    if (n < count) store_features(now + 1u);
    barrier();
  }
}
