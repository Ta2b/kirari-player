// The products of a 3 × 3 Conv of stride 2 whose weights stay in the registers of a group, on packed halves: what the
// engine's kernel (net_conv_held_stride_f16p.comp) and the glue of RIFE's last block (rife_fused_glue_held.comp) have
// in common. Named before the include: PAIRS, the pairs of input channels; SEATS, the invocations of eight output
// channels, one per pair at least; OWNERS, the packs of eight output channels of the group, of SEATS × OWNERS
// invocations; ROUNDS.
//
// An invocation keeps its share from the first step to the last: the nine taps from two input channels to eight
// outputs. A group goes down a strip of four columns, a row of the output per step, for which two rows of the input
// enter shared memory. The products end the sums of the row and begin those of the row below. In the next step, the
// sums of the row are added up across the input channels.
const uint COLS = 4u, SEEN = 2u * COLS + 1u;  // columns of the output, of the input
const uint WORDS = 4u * OWNERS;               // pairs of output channels of the group

// The input of a step, [pair of channels][columns 2k and 2k + 1 of the strip][row][column]. Nobody reads what the
// invocations without a pair find there, nor what they make of it.
//
// Before they leave the registers, the sums of two or four pairs (ROUNDS: 1 or 2) are added up from invocation to
// invocation, each one keeping a half, then a quarter of the outputs. In shared memory: [two or four pairs][eight
// outputs][part of them][four words, by columns then by outputs].
const uint QUADS = COLS + 1u, SUMS = COLS * OWNERS + 1u;
const uint JOINED = 1u << ROUNDS, KEPT = 4u >> ROUNDS, GATHERED = (PAIRS + JOINED - 1u) / JOINED;
shared uvec4 inputs[SEATS * QUADS];
shared uvec4 sums[SEATS / JOINED * SUMS];

// [tap][channel of the pair][two outputs], in the order in which the rounds hand them over (held_stride_weights).
const uint HELD = 9u * 2u * 4u;
f16vec2 held[HELD];
f16vec2 now[COLS][4], next[COLS][4];  // the sums of the row of the step, of the row below
uvec4 entered[QUADS];

void read_inputs() {
  const uint pair = gl_LocalInvocationIndex % SEATS;
  // An invocation without a pair hands zeros over where the rounds make it a term of a sum.
  const bool nothing = PAIRS % JOINED != 0u && pair >= PAIRS;
  [[unroll]] for (uint k = 0u; k < QUADS; ++k) entered[k] = nothing ? uvec4(0u) : inputs[pair * QUADS + k];
}

void begin_strip() {
  [[unroll]] for (uint c = 0u; c < COLS; ++c)
    [[unroll]] for (uint e = 0u; e < 4u; ++e) next[c][e] = f16vec2(0.0);
}

// Each of the three rows of taps has its sum, of six products: a sum in halves loses less when it is short.
void multiply(uint column) {
  f16vec2 first[4], second[4], third[4];
  [[unroll]] for (uint dx = 0u; dx < 3u; ++dx) {
    const uint x = 2u * column + dx;
    const f16vec2 upper = unpackFloat2x16(entered[x / 2u][x % 2u]);
    const f16vec2 lower = unpackFloat2x16(entered[x / 2u][2u + x % 2u]);
    [[unroll]] for (uint c = 0u; c < 2u; ++c) {
      const f16vec2 u = c == 0u ? upper.xx : upper.yy, l = c == 0u ? lower.xx : lower.yy;
      const uint at = (dx * 2u + c) * 4u;
      const bool starts = at == 0u;
      [[unroll]] for (uint e = 0u; e < 4u; ++e)
        second[e] = starts ? held[at + 24u + e] * u : fma(held[at + 24u + e], u, second[e]);
      [[unroll]] for (uint e = 0u; e < 4u; ++e)
        third[e] = starts ? held[at + 48u + e] * l : fma(held[at + 48u + e], l, third[e]);
      [[unroll]] for (uint e = 0u; e < 4u; ++e) first[e] = starts ? held[at + e] * l : fma(held[at + e], l, first[e]);
    }
  }
  [[unroll]] for (uint e = 0u; e < 4u; ++e) {
    now[column][e] = next[column][e] + (second[e] + third[e]);
    next[column][e] = first[e];
  }
}

f16vec2 handed(f16vec2 v, uint apart) {
  return unpackFloat2x16(subgroupShuffleXor(packFloat2x16(v), apart));
}

void leave_sums() {
  const uint pair = gl_LocalInvocationIndex % SEATS;
  uint part = 0u;  // of the eight outputs, that the invocation keeps
  if (ROUNDS >= 1u) {
    part = pair & 1u;
    [[unroll]] for (uint c = 0u; c < COLS; ++c)
      [[unroll]] for (uint e = 0u; e < 2u; ++e) now[c][e] += handed(now[c][2u + e], 1u);
  }
  if (ROUNDS >= 2u) {
    part = 2u * part + (pair >> 1u & 1u);
    [[unroll]] for (uint c = 0u; c < COLS; ++c) now[c][0] += handed(now[c][1], 2u);
  }
  const uint at = pair / JOINED * SUMS + (gl_LocalInvocationIndex / SEATS * JOINED + part) * KEPT;
  [[unroll]] for (uint i = 0u; i < KEPT; ++i) {
    uvec4 v;
    [[unroll]] for (uint e = 0u; e < 4u; ++e) v[e] = packFloat2x16(now[i * JOINED + e / KEPT][e % KEPT]);
    sums[at + i] = v;
  }
}

// A pair of outputs of the group (WORDS), in a column of the strip, without its bias. By runs: a sum in halves loses
// less among values of its size.
f16vec2 gathered(uint column, uint word) {
  const uint run = 6u;
  const uint at = (word / 4u * JOINED + word % 4u / KEPT) * KEPT + column / JOINED;
  const uint e = column % JOINED * KEPT + word % KEPT;
  f16vec2 total;
  [[unroll]] for (uint first = 0u; first < GATHERED; first += run) {
    f16vec2 some = unpackFloat2x16(sums[first * SUMS + at][e]);
    [[unroll]] for (uint k = 1u; k < run; ++k)
      if (first + k < GATHERED) some += unpackFloat2x16(sums[(first + k) * SUMS + at][e]);
    total = first == 0u ? some : total + some;
  }
  return total;
}
