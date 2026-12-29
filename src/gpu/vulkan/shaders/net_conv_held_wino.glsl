// 3 × 3 Conv of stride 1 by Winograd, F(4, 3) on the rows and F(2, 3) on the columns (Lavin and Gray,
// arXiv:1509.09308), whose transformed weights stay in the registers of a group: 24 products for eight pixels instead
// of 72 (net/conv_held_wino.h). On packed halves, or with KIRARI_HELD_FLOATS on floats, for the cards that only store
// halves. The rows take the points 0, ±3/4, ±3/2 and infinity, those of
// CUDA's (gpu/nvidia/kernels/conv/winograd.cuh).
//
// A group goes down strips of ACROSS cells of 4 × 2 pixels. In each step the pixels of one unit, a cell of the strip,
// enter shared memory at the 24 points, the unit before is multiplied, and the one before that leaves. Every
// invocation multiplies, at one point; the first ones also bring the pixels in, the next ones also take them out. They
// do so after the products: the pixels that they ask for as a step begins come meanwhile, and nothing that waits for
// memory stays from a step to the next.
//
// Shared memory holds two units, one that the products read while the other is written; or a single one, for twice the
// cells across: a barrier in the middle of the step, and the sums wait for it in the registers.
//
// The buffers are reached by address: NVIDIA's compiler tests each access through a binding against its size.
//
// To be compiled without spirv-opt: it merges the weights into the loop, and NVIDIA's compiler then keeps them in
// memory (192 channels on a T4: 1.97 ms instead of 0.14).
#extension GL_EXT_buffer_reference2 : require
#define KIRARI_NET_F16
#include "net_tensor.glsl"
#extension GL_EXT_control_flow_attributes : require
#ifdef KIRARI_HELD_FLOATS
#define KIRARI_PAIRS_OF_FLOATS
#define VALUES vec2
// Where the output is written: packHalf2x16 rounds as each driver likes, the conversion to the nearest half.
#define WORD f16vec2
#define HALVES(v) f16vec2(clamp(v, vec2(-65504.0), vec2(65504.0)))
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define VALUES f16vec2
#define WORD uint
#define HALVES(v) packFloat2x16(v)
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
layout(constant_id = 30) const uint OUTS = 1;    // packs of eight output channels of a group; 0: four channels
layout(constant_id = 32) const uint PARTS = 1;   // of the input channels, each to invocations of its own
layout(constant_id = 33) const uint ACROSS = 1;  // cells of a strip
layout(constant_id = 34) const uint SAME = 0;    // 1: the residual is x
layout(constant_id = 35) const uint PAIRS = 1;   // of output channels of an invocation
layout(constant_id = 36) const uint RUN = 4;     // packs of eight input channels of a sum of halves
layout(constant_id = 37) const uint SIGNS = 0;   // 1: see net_activated_pair.glsl
layout(constant_id = 38) const uint SPACE = 0;   // 2: the four channels are the phases of an image twice as large
layout(constant_id = 39) const uint SLOTS = 2;   // units that shared memory holds, 1 or 2
#include "net_activated_pair.glsl"

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer WordsOut { WORD v; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Floats { float v; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Fours { uvec4 v; };
layout(push_constant) uniform Push {
  Words x;
  Fours weights;  // [share][sixteen bytes of values][invocation]
  Floats bias;
  Words residual;
  WordsOut y;
} pc;

const uint ALONG = 6u, POINTS = 4u * ALONG;  // the points of the rows; of a cell
const uint MINE = CIN / 8u / PARTS;          // packs of eight input channels of an invocation
const uint HELD = 8u * MINE * PAIRS;         // its weights, for the two channels of a pair
const uint SIDE = OUTS == 0u ? 2u : 4u * OUTS;  // pairs of output channels of a group
const uint OWNERS = SIDE / PAIRS;            // invocations of a point and of a part
const uint SPOTS = POINTS * PARTS;
const uint BROAD = 4u * ACROSS;              // pixels of a strip

// The input of the units at the points: by cells, packs of an invocation, points and parts. With one place more than
// the points and the parts need, the packs fall in different banks.
const uint PITCH = SPOTS + 1u;
#ifdef KIRARI_HELD_FLOATS
const uint TAKEN = SLOTS * ACROSS * MINE * PITCH;
shared vec4 taken[2u * TAKEN];  // the first four channels of every pack, then the others
#else
shared uvec4 taken[SLOTS * ACROSS * MINE * PITCH];
#endif
// Their sums: by cells, points, parts and pairs of output channels.
const uint SPREAD = SPOTS * SIDE + SIDE;
#ifdef KIRARI_HELD_FLOATS
shared vec2 sums[SLOTS * ACROSS * SPREAD];
#else
shared uint sums[SLOTS * ACROSS * SPREAD];
#endif

// The pair e of channels of the pack at `at`; the sums at `at`.
#ifdef KIRARI_HELD_FLOATS
void take(uint at, uint e, vec2 v) {
  at += e / 2u * TAKEN;
  taken[at][e % 2u * 2u] = v.x;
  taken[at][e % 2u * 2u + 1u] = v.y;
}
void taken_pack(uint at, out vec2 v[4]) {
  const vec4 a = taken[at], b = taken[at + TAKEN];
  v[0] = a.xy, v[1] = a.zw, v[2] = b.xy, v[3] = b.zw;
}
vec2 sums_at(uint at) { return sums[at]; }
void add_up(uint at, vec2 v) { sums[at] = v; }
vec2 stored(uint v) { return unpackHalf2x16(v); }
#else
void take(uint at, uint e, f16vec2 v) { taken[at][e] = packFloat2x16(v); }
void taken_pack(uint at, out f16vec2 v[4]) {
  const uvec4 a = taken[at];
  [[unroll]] for (uint e = 0u; e < 4u; ++e) v[e] = unpackFloat2x16(a[e]);
}
f16vec2 sums_at(uint at) { return unpackFloat2x16(sums[at]); }
void add_up(uint at, f16vec2 v) { sums[at] = packFloat2x16(v); }
f16vec2 stored(uint v) { return unpackFloat2x16(v); }
#endif

// --- The units ---

const uint STRIPS = (WOUT + BROAD - 1u) / BROAD;
const uint ROWS = (HOUT + 1u) / 2u;          // of cells
const uint LIST = N * STRIPS * (ROWS + 1u);  // units of a share of the output channels

struct Spot {
  uint image, strip;
  int row;  // -1: before the first one of a strip, where only the two rows of pixels that it shares are taken
};
Spot spot(uint unit) {
  const uint strip = unit / (ROWS + 1u);
  return Spot(strip / STRIPS, strip % STRIPS, int(unit % (ROWS + 1u)) - 1);
}
Spot after(Spot s) {
  const bool down = s.row + 1 < int(ROWS), right = s.strip + 1u < STRIPS;
  return Spot(down || right ? s.image : min(s.image + 1u, N - 1u), down ? s.strip : (right ? s.strip + 1u : 0u),
              down ? s.row + 1 : -1);
}

// --- The input ---

const uint INPUTS = CIN / 2u;         // pairs of input channels
const uint TAKERS = ACROSS * INPUTS;  // invocations that bring the pixels in: a cell and a pair each
const float A = 0.75, B = 1.5, A2 = A * A, B2 = B * B;

uint pixels[12];   // two rows of a taker, the unit's own
VALUES kept[12];  // the two rows before them, at the points of the rows

int taker_cell() { return int(gl_LocalInvocationIndex / INPUTS); }
int taker_pair() { return int(gl_LocalInvocationIndex % INPUTS); }
// The six columns of every cell are in the image.
bool columns_inside(Spot at) { return at.strip > 0u && (at.strip + 1u) * BROAD < WIN; }
bool rows_inside(Spot at) { return at.row >= 0 && 2 * at.row + 2 < int(HIN); }

void ask_rows(Spot at) {
  const int words = int(CXP / 2u), wide = int(WIN) * words, first = int(at.strip * BROAD) - 1;
  const int upper = (int(at.image * HIN) + clamp(2 * at.row + 1, 0, int(HIN) - 1)) * wide;
  const int lower = (int(at.image * HIN) + clamp(2 * at.row + 2, 0, int(HIN) - 1)) * wide;
  if (columns_inside(at)) {
    const int mine = taker_cell() * 4 * words + taker_pair();
    Words a = pc.x + (upper + first * words + mine), b = pc.x + (lower + first * words + mine);
    [[unroll]] for (int k = 0; k < 6; ++k) pixels[k] = (a + k * words).v;
    [[unroll]] for (int k = 0; k < 6; ++k) pixels[6 + k] = (b + k * words).v;
  } else {
    [[unroll]] for (int k = 0; k < 6; ++k) {
      const int column = clamp(first + taker_cell() * 4 + k, 0, int(WIN) - 1) * words + taker_pair();
      pixels[k] = (pc.x + (upper + column)).v;
      pixels[6 + k] = (pc.x + (lower + column)).v;
    }
  }
}

// The rows asked for, at the points of the rows, then at those of the columns too with the rows before them, in the half
// `slot` of shared memory.
void take_rows(Spot at, uint slot) {
  if (!columns_inside(at) || !rows_inside(at)) {
    const int x = int(at.strip * BROAD) - 1 + taker_cell() * 4;
    [[unroll]] for (int k = 0; k < 12; ++k) {
      const int y = 2 * at.row + 1 + k / 6;
      if (y < 0 || y >= int(HIN) || x + k % 6 < 0 || x + k % 6 >= int(WIN)) pixels[k] = 0u;
    }
  }
  const VALUES a = VALUES(A), b = VALUES(B), a2 = VALUES(A2), b2 = VALUES(B2), both = VALUES(A2 * B2);
  VALUES fresh[12];
  [[unroll]] for (uint r = 0u; r < 2u; ++r) {
    VALUES d[6];
    [[unroll]] for (uint k = 0u; k < 6u; ++k) d[k] = entry_pair(stored(pixels[6u * r + k]));
    const VALUES t0 = fma(-b2, d[2], d[4]), t1 = fma(-b2, d[1], d[3]);
    const VALUES t2 = fma(-a2, d[2], d[4]), t3 = fma(-a2, d[1], d[3]);
    fresh[6u * r] = fma(both, d[0], fma(-a2, d[2], t0));
    fresh[6u * r + 1u] = fma(a, t1, t0);
    fresh[6u * r + 2u] = fma(-a, t1, t0);
    fresh[6u * r + 3u] = fma(b, t3, t2);
    fresh[6u * r + 4u] = fma(-b, t3, t2);
    fresh[6u * r + 5u] = fma(both, d[1], fma(-a2 - b2, d[3], d[5]));
  }
  // The points 0, 1, -1 and infinity of the columns.
  const uint pair = uint(taker_pair()), pack = pair / 4u, e = pair % 4u;
  const uint to = ((slot * ACROSS + uint(taker_cell())) * MINE + pack % MINE) * PITCH + pack / MINE;
  [[unroll]] for (uint p = 0u; p < ALONG; ++p) {
    take(to + p * PARTS, e, kept[p] - fresh[p]);
    take(to + (ALONG + p) * PARTS, e, kept[6u + p] + fresh[p]);
    take(to + (2u * ALONG + p) * PARTS, e, fresh[p] - kept[6u + p]);
    take(to + (3u * ALONG + p) * PARTS, e, kept[6u + p] - fresh[6u + p]);
  }
  kept = fresh;
}

// --- The products ---

VALUES held[HELD];

void hold(uint share) {
#ifdef KIRARI_HELD_FLOATS
  const uint each = 2u;  // pairs of values in sixteen bytes
#else
  const uint each = 4u;
#endif
  Fours mine = pc.weights + int(share * (HELD / each) * gl_WorkGroupSize.x + gl_LocalInvocationIndex);
  [[unroll]] for (uint k = 0u; k < HELD / each; ++k) {
    const uvec4 v = (mine + int(k * gl_WorkGroupSize.x)).v;
#ifdef KIRARI_HELD_FLOATS
    held[2u * k] = uintBitsToFloat(v.xy), held[2u * k + 1u] = uintBitsToFloat(v.zw);
#else
    [[unroll]] for (uint e = 0u; e < 4u; ++e) held[4u * k + e] = unpackFloat2x16(v[e]);
#endif
  }
}

VALUES even[PAIRS], odd[PAIRS], total[PAIRS];

// Adds the pack k of an invocation. A pack per call and no loop over them: NVIDIA's compiler leaves such a loop in
// place where an invocation has a single pair of outputs, with the weights in memory (T4: six to thirteen times
// slower), and Mesa looks for each weight behind sixteen branches where the count of a loop depends on another's.
void add_pack(uint k, uint at) {
  if (k >= MINE) return;
  VALUES v[4];
  taken_pack(at + k * PITCH, v);
  [[unroll]] for (uint e = 0u; e < 4u; ++e) {
    const VALUES d = v[e];
    const uint w = (k * 8u + e * 2u) * PAIRS;
    const bool starts = k % RUN == 0u && e == 0u;
    [[unroll]] for (uint q = 0u; q < PAIRS; ++q)
      even[q] = starts ? d.xx * held[w + q] : fma(d.xx, held[w + q], even[q]);
    [[unroll]] for (uint q = 0u; q < PAIRS; ++q)
      odd[q] = starts ? d.yy * held[w + PAIRS + q] : fma(d.yy, held[w + PAIRS + q], odd[q]);
  }
  if (k % RUN == RUN - 1u || k + 1u == MINE)
    [[unroll]] for (uint q = 0u; q < PAIRS; ++q)
      total[q] = k < RUN ? even[q] + odd[q] : total[q] + (even[q] + odd[q]);
}

VALUES done[ACROSS * PAIRS];  // the sums of a unit; with a single one in shared memory, until the one before has left it

void put_sums(uint to) {
  [[unroll]] for (uint c = 0u; c < ACROSS; ++c)
    [[unroll]] for (uint q = 0u; q < PAIRS; ++q)
      add_up((to * ACROSS + c) * SPREAD + gl_LocalInvocationIndex * PAIRS + q, done[c * PAIRS + q]);
}

void multiply(uint from, uint to) {
  const uint lane = gl_LocalInvocationIndex;
  [[unroll]] for (uint c = 0u; c < ACROSS; ++c) {
    const uint at = (from * ACROSS + c) * MINE * PITCH + lane / OWNERS;
    add_pack(0u, at), add_pack(1u, at), add_pack(2u, at), add_pack(3u, at);
    add_pack(4u, at), add_pack(5u, at), add_pack(6u, at), add_pack(7u, at);
    add_pack(8u, at), add_pack(9u, at), add_pack(10u, at), add_pack(11u, at);
    [[unroll]] for (uint q = 0u; q < PAIRS; ++q) done[c * PAIRS + q] = total[q];
  }
  if (SLOTS == 2u) put_sums(to);
}

// --- The output ---

// The invocations that take the pixels out come after those that bring them in: a cell, a row and a pair of output
// channels each.
const uint WRITERS = ACROSS * 2u * SIDE;
const uint WRITERS_AT = (TAKERS + 31u) / 32u * 32u;
uint writer() {
  const uint size = gl_WorkGroupSize.x;
  return (gl_LocalInvocationIndex + size - WRITERS_AT % size) % size;
}

VALUES base;      // the biases of a writer
uint residual[4];  // of the unit that it writes

// A writer has its four pixels in the image, whatever its cell and its row.
bool cells_inside(Spot at) { return (at.strip + 1u) * BROAD <= WOUT && 2 * at.row + 2 <= int(HOUT); }
// Its first pixel, in the image or not.
int first_pixel(Spot at, uint i) {
  return (int(at.image * HOUT) + 2 * at.row + int(i / SIDE % 2u)) * int(WOUT) +
         int(at.strip * BROAD + i / (2u * SIDE) * 4u);
}
// The first of the four words that it writes, and the step from one to the next.
int first_word(Spot at, uint share, uint i) {
  const int pixel = first_pixel(at, i);
  // A row of pixels makes two of the image, a pair of phases each, a word for two values.
  if (SPACE == 2u) return 2 * pixel - pixel % int(WOUT) + int(i % SIDE * WOUT);
  return pixel * int(CYP / 2u) + int(share * SIDE + i % SIDE);
}
bool in_image(Spot at, uint i, uint k) {
  return at.strip * BROAD + i / (2u * SIDE) * 4u + k < WOUT && uint(2 * at.row) + i / SIDE % 2u < HOUT;
}

void ask_residual(Spot at, uint share, uint i) {
  const int words = int((SAME == 1u ? CXP : CRP) / 2u), pair = int(share * SIDE + i % SIDE);
  Words from = (SAME == 1u ? pc.x : pc.residual) + (first_pixel(at, i) * words + pair);
  if (cells_inside(at)) {
    [[unroll]] for (int k = 0; k < 4; ++k) residual[k] = (from + k * words).v;
  } else {
    [[unroll]] for (uint k = 0u; k < 4u; ++k) residual[k] = in_image(at, i, k) ? (from + int(k) * words).v : 0u;
  }
}

void write_pixels(Spot at, uint share, uint slot, uint i) {
  const uint o = i % SIDE, lower = i / SIDE % 2u, row = ALONG * PARTS * SIDE;
  // Upper row: the points 1 + (-1) + 0; lower row: 1 - (-1) - infinity.
  const VALUES sign_ = VALUES(lower == 1u ? -1.0 : 1.0);
  const uint from = (slot * ACROSS + i / (2u * SIDE)) * SPREAD + o, third = from + lower * 3u * row;
  VALUES m[6];
  [[unroll]] for (uint p = 0u; p < ALONG; ++p) {
    VALUES s, t;
    [[unroll]] for (uint part = 0u; part < PARTS; ++part) {
      const uint k = (p * PARTS + part) * SIDE;
      const VALUES one = sums_at(from + row + k);
      const VALUES two = sums_at(from + 2u * row + k) + sums_at(third + k);
      s = part == 0u ? one : s + one;
      t = part == 0u ? two : t + two;
    }
    m[p] = fma(t, sign_, s);
  }
  const VALUES s1 = m[1] + m[2], d1 = m[1] - m[2], s2 = m[3] + m[4], d2 = m[3] - m[4];
  VALUES v[4];
  v[0] = m[0] + s1 + s2 + base;
  v[1] = fma(d1, VALUES(A), fma(d2, VALUES(B), base));
  v[2] = fma(s1, VALUES(A2), fma(s2, VALUES(B2), base));
  v[3] = fma(d1, VALUES(A * A2), fma(d2, VALUES(B * B2), m[5] + base));
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    if (RESIDUAL == 1u) v[k] += stored(residual[k]);
    v[k] = activated(v[k]);
  }
  const int words = SPACE == 2u ? 1 : int(CYP / 2u);
  WordsOut to = pc.y + first_word(at, share, i);
  if (cells_inside(at)) {
    [[unroll]] for (int k = 0; k < 4; ++k) (to + k * words).v = HALVES(v[k]);
  } else {
    [[unroll]] for (uint k = 0u; k < 4u; ++k)
      if (in_image(at, i, k)) (to + int(k) * words).v = HALVES(v[k]);
  }
}

// --- The steps ---

void main() {
  const uint shares = COUT / (2u * SIDE), all = shares * LIST, groups = gl_NumWorkGroups.x, g = gl_WorkGroupID.x;
  uint unit = g * (all / groups) + min(g, all % groups);
  const uint end = unit + all / groups + (g < all % groups ? 1u : 0u);
  const uint i = writer();
  const bool takes = gl_LocalInvocationIndex < TAKERS, writes = i < WRITERS;
  // A share of the output channels after the other, most often one.
  [[dont_unroll]] while (unit < end) {
    const uint share = unit / LIST, first = unit % LIST, count = min(end - unit, LIST - first);
    Spot enters = spot(first), leaves = enters;
    hold(share);
    if (takes) {
      // The two rows that the first unit has in common with the one before it, in the same strip.
      const Spot above = Spot(enters.image, enters.strip, enters.row - 1);
      ask_rows(above);
      take_rows(above, SLOTS - 1u);
    }
    const int channel = int((share * SIDE + i % SIDE) * 2u);
    base = VALUES((pc.bias + channel).v, (pc.bias + (channel + 1)).v);
    // The unit t enters in step t, is multiplied in the next one and leaves in the one after.
    bool products = false;
    [[dont_unroll]] for (uint t = 0u; t < count + 2u; ++t) {
      const uint slot = SLOTS == 2u ? t & 1u : 0u, other = SLOTS == 2u ? slot ^ 1u : 0u;
      if (takes) ask_rows(enters);
      else if (writes && RESIDUAL == 1u && t >= 2u && leaves.row >= 0) ask_residual(leaves, share, i);
      if (products) multiply(other, slot);
      if (SLOTS == 1u) {
        if (!takes && writes && t >= 2u && leaves.row >= 0) write_pixels(leaves, share, 0u, i);
        barrier();
        if (products) put_sums(0u);
        if (takes) take_rows(enters, 0u);
      } else if (takes) {
        take_rows(enters, slot);
      } else if (writes && t >= 2u && leaves.row >= 0) {
        write_pixels(leaves, share, other, i);
      }
      products = t < count && enters.row >= 0;
      enters = after(enters);
      if (t >= 2u) leaves = after(leaves);
      barrier();
    }
    unit += count;
  }
}
