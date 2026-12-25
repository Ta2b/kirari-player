// The first Conv of a block (3 × 3 of stride 2, bias, LeakyRelu) on an input that the kernel makes itself, on
// cooperative matrices of 16 × 16 × 16 (rife_fused_glue_matrix.comp, tfix_fused_entry_matrix.comp; the counterpart of
// gpu/nvidia/nets/rife/glue.cuh). The input never goes through the card's memory.
//
// The output is cut in strips of USEFUL columns, whose rows follow each other in one list, below a row of zeros at the
// top of each: what the Conv reads outside the input. A group takes its share of this list, one output row per
// step, which ends with two more rows of the input.
//
// The texture units work while the matrices multiply. What says where to sample the images is asked for two steps
// ahead, the images one step ahead: a step asks, multiplies the two rows that the one before left in shared memory,
// then stores those that the texture units returned meanwhile. One barrier ends it.
//
// The weights stay in the registers of the subgroups. Those that make the same sixteen columns share the channels of
// the output.
//
// This file: the list of rows and the shared memory. The includer first gives KT, the tiles of sixteen channels of the
// input, KIRARI_ENTRY_SIZE, its width and height, and KIRARI_ENTRY_AT, where the output starts in its buffer, in
// halves; then what a point is: ask_flows, ask_points, store_points and what they need first, start_points.
// fused_entry_conv.glsl ends the kernel.
#ifndef KIRARI_FUSED_ENTRY_ROWS_GLSL
#define KIRARI_FUSED_ENTRY_ROWS_GLSL

layout(constant_id = 3) const uint COUT = 16;   // channels of the output, a multiple of 16
layout(constant_id = 4) const uint SHARES = 1;  // subgroups that share them
layout(constant_id = 5) const uint B_COLS = 0;  // 1: the tiles of the weights stored in columns

// The output, COUT halves per pixel.
layout(std430, binding = 1) writeonly buffer Head { float16_t v[]; } head;
layout(std430, binding = 1) writeonly buffer Head4 { uvec4 v[]; } head4;
// The tiles of the weights: [tap][input channels / 16][output channels / 16].
layout(std430, binding = 2) readonly buffer Weights { float16_t v[]; } weights;
// The biases, sixteen times, a row after the other, then the slope of the LeakyRelu, between 0 and 1.
layout(std430, binding = 3) readonly buffer Bias { float v[]; } bias;

const uint COLUMNS = gl_WorkGroupSize.x / (32u * SHARES);  // tiles of sixteen columns of a strip
const uint ACROSS = 16u * COLUMNS;
const uint USEFUL = ACROSS - 1u;    // the last column lacks an input
const uint SAMPLED = 2u * ACROSS;   // columns of the input
const uint TURNS = SHARES == 1u ? 2u : 1u;  // points of the input per invocation and per step
const uint OUTS = COUT / (16u * SHARES);    // of a subgroup, tiles of sixteen output channels
const uint HELD = 9u * KT * OUTS;           // and of weights

// Shared memory, in uvec4: the two rows of a step, twice, two uvec4 per point and tile of channels; then a tile of
// outputs per subgroup.
const uint ROW = 2u * SAMPLED;
const uint OWN_AT = 4u * KT * ROW;
shared uvec4 scratch[OWN_AT + 32u * (gl_WorkGroupSize.x / 32u)];
#include "net_matrix.glsl"

// The tiles of the weights of the subgroup, and how many go through the shared memory at once.
uint tiles;  // of outputs, before its own
uint held_tile(uint i) { return i / OUTS * (COUT / 16u) + tiles + i % OUTS; }

// --- The list of rows ---

int rows, columns;  // of the output
int strips;

// A row: its strip, and its row there, -1 for the zeros above the strip. Outside the list, a strip that does not
// exist.
#define Spot ivec2
Spot spot(int i) {
  const int turn = rows + 1;
  const int strip = (i + turn) / turn - 1;
  return Spot(strip, i - strip * turn - 1);
}
bool drawn(Spot at) { return at.x >= 0 && at.x < strips && at.y >= 0; }

// --- The points of the input ---

// A point of the input of the invocation: its column in the strip, and its row of the two.
uvec2 point_of(uint q) {
  const uint i = gl_LocalInvocationIndex + q * gl_WorkGroupSize.x;
  return uvec2(i % SAMPLED, i / SAMPLED);
}
ivec2 input_at(Spot at, uvec2 point) {
  return ivec2(2 * at.x * int(USEFUL) - 1 + int(point.x), 2 * at.y + int(point.y));
}

// The place in shared memory of a point: the rows of a step, by tiles of channels, then the even columns before the odd
// ones, so that the sixteen points that a tap reads follow each other.
uint row_at(uint n, uint row, uint k, uint x) {
  return (((n & 1u) * 2u + row) * KT + k) * ROW + 2u * ((x & 1u) * ACROSS + (x >> 1u));
}

// The two halves of the sixteen channels of a point. The points next to each other start by the one or by the other:
// eight of them then fill the banks of the shared memory.
void put(uint at, uvec4 low, uvec4 high) {
  const uint turn = at >> 3u & 1u;
  scratch[at + turn] = turn == 0u ? low : high;
  scratch[at + 1u - turn] = turn == 0u ? high : low;
}

#endif  // KIRARI_FUSED_ENTRY_ROWS_GLSL
