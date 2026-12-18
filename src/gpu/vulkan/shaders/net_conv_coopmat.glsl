// 2D Conv through cooperative matrices (VK_KHR_cooperative_matrix), as an implicit product: M = the output
// pixels, N = the output channels rounded to 16, K = kh × kw × cinp (cinp: input channels stored in Nhwc16).
// Each subgroup computes TM tiles of 16 pixels for all the tiles of 16 channels; a workgroup of WG
// invocations holds WG / SGS of them. The product advances in steps: one tap (ky, kx) and one package of KC
// channels (KC divides cinp). The step's matrix A (KC channels of BM pixels, zero outside the frame and
// beyond cin) is copied into shared memory, double-buffered: the copy for the next step starts before the
// products of the current step, a single barrier per step. The rows of A are spaced by KC / 8 + 1 uvec4 from
// KC = 32, against bank conflicts. B (KC × Np, weights stored by net/weights.cpp, matrix_weights) is read
// from the buffer, or also copied into shared memory and double-buffered (SHARED_B, at the autotuner's
// choice). With KIRARI_COOPMAT_TILED_B ("_tb" modules), B is stored as contiguous 16 × 16 tiles
// (matrix_weights_tiled): each coopMatLoad of B reads 512 bytes in one block instead of 16 rows of 32 bytes
// with pitch Np. With B_COLS, each tile is also stored in columns (matrix_weights_columns) and read that way:
// on RDNA 3, where each lane of a WMMA holds a column of B, its 16 halves are contiguous and read in two
// 16-byte reads instead of 16 reads of 2 bytes (RADV, ACO). Products in float16, sums in float. The epilogue
// (bias, residual, activation, SPAN gate when RESIDUAL = 2) goes tile by tile through shared memory, then
// writes the output in its layout and type, in its place after the fused DepthToSpace when SPACE > 1. With
// DIRECT_EPI (float sums only), a full tile stays in registers: the sums start from the bias, the residual is
// added to them by a product with the identity (stored after the bias), the activation is done element by
// element and the float16 tile is written with one coopMatStore; the last, incomplete tile takes the path
// through shared memory again. float16 input in Nhwc16 required (the host only offers this variant then).
// With SPLIT > 1 (split of K, for small frames where the grid does not fill the device), each group only goes
// through one slice of the steps and writes its raw sums into the work buffer; net_conv_reduce adds them and
// applies the epilogue, as for the split direct Conv. Reference: lower/op_window.cpp (eval_conv).
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#include "net_tensor.glsl"
#include "net_activation.glsl"

// "_acc16" variant (KIRARI_COOPMAT_ACC16): sums in float16, when the driver advertises these tiles; GeForce
// cards compute them twice as fast as float sums.
#ifdef KIRARI_COOPMAT_ACC16
#define ACC_T float16_t
#else
#define ACC_T float
#endif

// "_m8" variant (KIRARI_COOPMAT_M8): tiles of 8 pixels, those of Intel Xe2's XMX (8 × 16 × 16, f16 → f32): A
// of 8 × 16, sums of 8 × 16, B of 16 × 16 stored as elsewhere. Sums in float, neither HALO nor DIRECT_EPI:
// the module only declares the types of this tile. The host requires subgroups of 16 (net/conv_m8.cpp).
#ifdef KIRARI_COOPMAT_M8
#ifdef KIRARI_COOPMAT_ACC16
#error "KIRARI_COOPMAT_M8 : sommes en float seulement"
#endif
#define KIRARI_TILE_M 8
#else
#define KIRARI_TILE_M 16
#endif

// "_tb" modules (KIRARI_COOPMAT_TILED_B): weights stored by 16 × 16 tiles (net/weights.h,
// matrix_weights_tiled). Tile (k / 16, j) starts at k × NP + j × 256 halves, at the same place as the 16 rows
// of K that carry it in the matrix layout: the SHARED_B copy does not change, only the index and the pitch of
// the reads of B change.
#ifdef KIRARI_COOPMAT_TILED_B
#ifdef KIRARI_COOPMAT_M8
#error "KIRARI_COOPMAT_TILED_B : tuiles 16 × 16 × 16 seulement"
#endif
const uint TILED_B = 1u;
#else
const uint TILED_B = 0u;
#endif

layout(local_size_x_id = 31) in;

#include "net_conv_shape.glsl"
layout(constant_id = 30) const uint TM = 2;
layout(constant_id = 32) const uint SGS = 32;
layout(constant_id = 33) const uint KC = 16;
layout(constant_id = 34) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 35) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 36) const uint SHARED_B = 0;   // 1: the step's B in shared memory, like A
// 1: epilogue in registers (at the autotuner's choice); the host only offers it for a float16 output in
// Nhwc16 without DepthToSpace or gate, a float16 residual in Nhwc16, no PRelu, and COUT a multiple of 16. The
// bias is then stored as 16 identical rows of NP floats, followed by the 16 × 16 identity in float16.
layout(constant_id = 37) const uint DIRECT_EPI = 0;
// 1: 2D tiles with a halo (at the autotuner's choice, stride 1 or 2 and SHARED_B = 0 required). A group
// covers SUBGROUPS × TM rows of 16 pixels; for each package of KC channels, the window of these rows and of
// their halo ((KH − 1) × DH rows, (KW − 1) × DW columns, at the Conv's stride) is copied once into shared
// memory, then the KH × KW taps read their shifted A tiles there, instead of one copy per tap. With stride 2,
// each row of the window is stored even columns then odd ones, like the input tile of the CUDA kernels
// (gpu/nvidia/kernels/conv/conv.cuh): the 16 pixels of an A tile stay neighbours, read with a stride of one
// pixel.
layout(constant_id = 38) const uint HALO = 0;
// Tiles of 16 output channels per group (channel split): 0, all of them; otherwise NTG, a divisor of NT, and
// the grid in z counts N × NT / NTG groups (the frame, then the share of the channels).
layout(constant_id = 39) const uint NTG = 0;
// Slices of K (split of K): 1, none; otherwise the grid in z counts SPLIT times N × NT / NTW groups, the
// slice first, and each group goes through the steps [s × STEPS / SPLIT, (s + 1) × STEPS / SPLIT). The host
// only offers it with HALO = 0 and DIRECT_EPI = 0, never in the _m8 variant.
layout(constant_id = 40) const uint SPLIT = 1;
// 1: weights stored by 16 × 16 tiles and in columns within each tile (net/weights.h, matrix_weights_columns;
// trial --vk-weights-columns, Target::weights_columns). Same order of tiles as TILED_B, so the same SHARED_B
// copy; only the reading direction of each tile changes.
layout(constant_id = 41) const uint B_COLS = 0;
// 1: the epilogue through shared memory writes eight float16 channels of a pixel at once (16 bytes, the rows
// of store_output of the CUDA kernels) when the output is in float16 and in Nhwc16 without DepthToSpace,
// instead of one half per invocation; same values, same rounding (to_half4), so the same output. Recipe
// Target::store16, set on cooperative matrices (backend.cpp); constant 41 is too, at 0 without weights in
// columns.
layout(constant_id = 42) const uint STORE16 = 0;

const uint NT = (COUT + 15u) / 16u;
const uint NP = NT * 16u;
const uint NTW = NTG == 0u ? NT : NTG;  // channel tiles of the group
const uint SUBGROUPS = gl_WorkGroupSize.x / SGS;
const uint TPIX = KIRARI_TILE_M;                   // pixels of a tile: rows of A and of the sums
const uint TC = TPIX * 16u;                     // values of a sum tile
const uint BM = SUBGROUPS * TM * TPIX;
const uint QA = KC / 8u;                        // uvec4 of channels per pixel and per step
const uint AS = QA + (QA / 4u + 1u) / 2u;      // pitch of a row of A, in uvec4 (+1 from KC = 32)
const uint ROWS = SUBGROUPS * TM;               // HALO: rows of 16 pixels of a group
const uint HWID = 15u * SW + (KW - 1u) * DW + 1u;  // HALO: width of the window
const uint HEVEN = SW == 2u ? (HWID + 1u) / 2u : HWID;  // HALO, stride 2: even columns, stored first
const uint HPIX = ((ROWS - 1u) * SH + (KH - 1u) * DH + 1u) * HWID;  // HALO: pixels of the window
const uint ABUF = (HALO == 1u ? HPIX : BM) * AS;  // one buffer of A
// Channels of K per tap: those of x padded to 16. CXP is only the pixel pitch of x, wider when x is a slice
// of channels of its parent (Split output, Concat input stored in place).
const uint CKP = (CIN + 15u) / 16u * 16u;
const uint CSTEPS = CKP / KC;
const uint TAPS = KH * KW;
const uint STEPS = TAPS * CSTEPS;
const uint QB = KC * NP / 8u;                   // uvec4 of B per step
const uint BBUF = SHARED_B == 1u ? QB : 1u;     // one buffer of B
// Read of B from the weight buffer, in halves: start of tile (k, j) (k a multiple of 16) and pitch.
const uint B_TILES = (TILED_B == 1u || B_COLS == 1u) ? 1u : 0u;
const uint B_STRIDE = B_TILES == 1u ? 16u : NP;
uint b_at(uint k, uint j) { return k * NP + j * (B_TILES == 1u ? 256u : 16u); }
// The same in shared memory (SHARED_B), in uvec4, row c16 of the step.
const uint BS_STRIDE = B_TILES == 1u ? 2u : NP / 8u;
uint bs_at(uint buf, uint c16, uint j) { return buf * BBUF + c16 * (NP / 8u) + j * (B_TILES == 1u ? 32u : 2u); }
// A tile of B, in the direction of its storage (the direction of a coopMatLoad is a module constant).
#define KIRARI_LOAD_B(b, buf, at, stride)                                       \
  if (B_COLS == 1u) {                                                          \
    coopMatLoad(b, buf, at, stride, gl_CooperativeMatrixLayoutColumnMajor);    \
  } else {                                                                     \
    coopMatLoad(b, buf, at, stride, gl_CooperativeMatrixLayoutRowMajor);       \
  }

layout(std430, binding = 0) readonly buffer Source { uvec4 v[]; } src4;
layout(std430, binding = 1) readonly buffer Weights { float16_t w[]; } weights;
layout(std430, binding = 1) readonly buffer WeightsV { uvec4 v[]; } weights4;
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
layout(std430, binding = 2) readonly buffer BiasH { float16_t v[]; } bias_h;  // identity of DIRECT_EPI
layout(std430, binding = 3) readonly buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 4) readonly buffer ResQ { uvec4 v[]; } res4;    // STORE16: eight float16
layout(std430, binding = 5) writeonly buffer DstQ { uvec4 v[]; } dst4;  // STORE16: eight float16
#ifndef KIRARI_COOPMAT_M8
// Partial sums of the split of K, stored as net_conv_reduce reads them.
layout(std430, binding = 6) writeonly buffer Partial { float v[]; } partial;
#endif

// A single A buffer for the halo tiles of a single package of channels: the second would never be written,
// and its shared memory would keep groups off the SM.
const uint ABUFS = HALO == 1u && CSTEPS == 1u ? 1u : 2u;
shared uvec4 tile_a[ABUFS * ABUF];
shared uvec4 tile_b[2u * BBUF];
shared float tile_c[SUBGROUPS * TC];

// The half-floats of index ≥ valid of a package of 8 (one uvec4) set to zero.
uvec4 keep_halves(uvec4 v, uint valid) {
  for (uint k = 0u; k < 4u; ++k) {
    if (2u * k >= valid) {
      v[k] = 0u;
    } else if (2u * k + 1u >= valid) {
      v[k] &= 0xFFFFu;
    }
  }
  return v;
}

// x at pixel (y, x) and channel c, for the SPAN gate (output of the shape of x).
float source_at(uint n, uint c, uint y, uint x) {
  uint e = ((n * HIN + y) * WIN + x) * CXP + c;
  vec2 h = unpackHalf2x16(src4.v[e / 8u][(e % 8u) / 2u]);
  return (e & 1u) == 0u ? h.x : h.y;
}

// The epilogue of a sum of channel co (bias if not already summed, residual, activation, SPAN gate), read
// into r for the residual when the caller already has it.
float finish(float sum, uint n, uint co, uint oy, uint ox, TDesc rd, float r) {
#if defined(KIRARI_COOPMAT_ACC16) || defined(KIRARI_COOPMAT_M8)
  // The float16 sums, like those of the _m8 variant, never start from the bias (initialization under #if
  // below): it is always added here, whatever DIRECT_EPI.
  float v = sum + bias.v[co];
#else
  float v = sum + (DIRECT_EPI == 1u ? 0.0 : bias.v[co]);  // bias already summed
#endif
  if (RESIDUAL == 1u) v += r;
  v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
  if (RESIDUAL == 2u) v *= source_at(n, co, oy, ox) + r;
  return v;
}

// float16 output in Nhwc16 without DepthToSpace (STORE16): eight contiguous channels of a pixel, aligned on
// 16 bytes (CYP a multiple of 16, channel views at offsets that are multiples of 16); residual read likewise
// if it is stored that way.
const bool WIDE_OUT = STORE16 == 1u && TY == 1u && LY == 1u && SPACE <= 1u && SPLIT == 1u;
// Partial sums of the split of K stored in columns in tile_c (see the epilogue); the M8 module never writes
// partials.
#ifndef KIRARI_COOPMAT_M8
const bool PARTIAL_COLS = SPLIT > 1u;
// Output in Nchw (that of a network, stored in planes): the tile stored in columns too, so that neighbouring
// invocations write neighbouring pixels of the same plane; stored in rows, each wrote into another plane
// (with a DepthToSpace fused in DCR order too). Same values, same output.
const bool COLS_OUT = LY == 0u && SPLIT == 1u;
#else
const bool PARTIAL_COLS = false;
const bool COLS_OUT = false;
#endif
const bool WIDE_RES = TR == 1u && LR == 1u && RESIDUAL != 0u;

// STORE16: the eight channels c0… of pixel p of the tile (sums in tile_c from e0), one 16-byte write; the end
// of a tile beyond COUT, channel by channel.
void store8(uint n, uint p, uint c0, uint e0, TDesc yd, TDesc rd) {
  const uint oy = p / WOUT;
  const uint ox = p % WOUT;
  float r[8];
  if (WIDE_RES && c0 + 8u <= COUT) {
    const uvec4 q = res4.v[t_index(rd, n, c0, oy, ox) / 8u];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      const vec2 h = unpackHalf2x16(q[k]);
      r[2u * k] = h.x;
      r[2u * k + 1u] = h.y;
    }
  } else {
    [[unroll]] for (uint c = 0u; c < 8u; ++c)
      r[c] = RESIDUAL != 0u && c0 + c < COUT ? KIRARI_LOAD(res, TR, t_index(rd, n, c0 + c, oy, ox)) : 0.0;
  }
  float v[8];
  [[unroll]] for (uint c = 0u; c < 8u; ++c)
    v[c] = c0 + c < COUT ? finish(tile_c[e0 + c], n, c0 + c, oy, ox, rd, r[c]) : 0.0;
  if (c0 + 8u <= COUT) {
    const f16vec4 a = to_half4(vec4(v[0], v[1], v[2], v[3]));
    const f16vec4 b = to_half4(vec4(v[4], v[5], v[6], v[7]));
    dst4.v[t_index(yd, n, c0, oy, ox) / 8u] =
        uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw));
    return;
  }
  for (uint c = 0u; c < 8u && c0 + c < COUT; ++c) KIRARI_STORE(dst, TY, t_index(yd, n, c0 + c, oy, ox), v[c])
}

// A of step s in buffer buf: consecutive invocations on consecutive uvec4 of a pixel, then of the next pixel
// (contiguous reads when KC = cinp). Package i (pixel i / QA, eight channels) of A at step s: its index in
// src4, or kNoA outside the frame and beyond CIN (zero).
const uint kNoA = 0xFFFFFFFFu;
uint a_index(uint i, uint n, uint first_pixel, uint s) {
  uint c0 = (s % CSTEPS) * KC;
  uint tap = s / CSTEPS;
  uint ky = tap / KW;
  uint kx = tap % KW;
  uint c = c0 + (i % QA) * 8u;
  uint p = first_pixel + i / QA;
  int iy = int((p / WOUT) * SH + ky * DH) - int(PT);
  int ix = int((p % WOUT) * SW + kx * DW) - int(PL);
  bool inside = p < HOUT * WOUT && c < CIN && iy >= 0 && iy < int(HIN) && ix >= 0 && ix < int(WIN);
  return inside ? (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c) / 8u : kNoA;
}

// The package read (raw, read at index 0 for kNoA) as the tile takes it: zero outside the frame, halves
// beyond CIN set to zero.
uvec4 a_value(uvec4 raw, uint at, uint i, uint s) {
  const uint c = (s % CSTEPS) * KC + (i % QA) * 8u;
  if (at == kNoA) return uvec4(0u);
  return CIN % 8u != 0u && c + 8u > CIN ? keep_halves(raw, CIN - c) : raw;
}

void stage_a(uint buf, uint n, uint first_pixel, uint s) {
  for (uint i = gl_LocalInvocationIndex; i < BM * QA; i += gl_WorkGroupSize.x) {
    const uint at = a_index(i, n, first_pixel, s);
    tile_a[buf * ABUF + (i / QA) * AS + i % QA] = a_value(src4.v[at == kNoA ? 0u : at], at, i, s);
  }
}

// Packages of A per invocation and per step: those of the next step read into registers before the step's
// products, unconditionally (index 0 for a zero package, chosen afterwards), and stored into shared memory
// after them. Stored as soon as read (stage_a), each package made its read wait before the products, which
// the compiler cannot move ahead of the store (same shared array); a conditional read also made it wait at
// the exit of its branch (RADV ISA). The memory latency was only hidden by the other groups, rare on small
// grids.
const uint A_PER = (BM * QA + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x;

// HALO: the column of the window stored at place h of its row, and the place of column w (stride 2: the pairs
// first).
uint halo_column(uint h) { return SW == 2u ? (h < HEVEN ? 2u * h : 2u * (h - HEVEN) + 1u) : h; }
uint halo_place(uint w) { return SW == 2u ? (w & 1u) * HEVEN + (w >> 1u) : w; }

// HALO: package i (point i / QA of the window, eight channels) of channel package chunk, for the group's
// output rows row0… and its columns x0…: its index in src4, or kNoA outside the frame and beyond CIN (zero).
uint halo_index(uint i, uint n, uint row0, uint x0, uint chunk) {
  uint hp = i / QA;
  uint c = chunk * KC + (i % QA) * 8u;
  int iy = int(row0 * SH + hp / HWID) - int(PT);
  int ix = int(x0 * SW + halo_column(hp % HWID)) - int(PL);
  bool inside = c < CIN && iy >= 0 && iy < int(HIN) && ix >= 0 && ix < int(WIN);
  return inside ? (((n * HIN + uint(iy)) * WIN + uint(ix)) * CXP + c) / 8u : kNoA;
}

// The package read (raw, read at index 0 for kNoA) as the window takes it.
uvec4 halo_value(uvec4 raw, uint at, uint i, uint chunk) {
  const uint c = chunk * KC + (i % QA) * 8u;
  if (at == kNoA) return uvec4(0u);
  return CIN % 8u != 0u && c + 8u > CIN ? keep_halves(raw, CIN - c) : raw;
}

// HALO: the window of channel package chunk in buffer buf, in one go (the first one).
void stage_halo(uint buf, uint n, uint row0, uint x0, uint chunk) {
  for (uint i = gl_LocalInvocationIndex; i < HPIX * QA; i += gl_WorkGroupSize.x) {
    const uint at = halo_index(i, n, row0, x0, chunk);
    tile_a[buf * ABUF + (i / QA) * AS + i % QA] = halo_value(src4.v[at == kNoA ? 0u : at], at, i, chunk);
  }
}

// HALO, at most four subgroups of one row tile each (TM = 1) and several channel packages: the next window
// read into registers before the products of the current package and stored after them, like A_PER, and the
// taps unrolled. Stored as soon as read (stage_halo), it made its reads wait before the products. RIFE 4.25
// and DistilDRBA at 1080p, RTX 4070 Ti, per-dispatch profile: 128 → 128 at 34 × 60, 24.6 → 18.4 µs; 192 → 192
// at 17 × 30, 20 → 13 µs. Elsewhere, they cost more than they hid: with TM = 2, 64 → 64 at 136 × 240, 45.1 →
// 46.1 µs, and 32 → 32 at 272 × 480 (a single package), 41.5 → 50.7 µs; with eight subgroups (192 → 192 at 34
// × 60, 60 KiB shared, one group per SM), 35.3 → 41.0 µs. The earlier path stays there.
const bool AHEAD = HALO == 1u && TM == 1u && SUBGROUPS <= 4u && CSTEPS > 1u;
const uint H_PER = AHEAD ? (HPIX * QA + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x : 1u;
// B of step s in buffer buf: its KC rows of NP weights follow each other in the weight buffer (its KC / 16
// rows of tiles with TILED_B), copied in one block.
uint b_index(uint s, uint i) {
  return ((s / CSTEPS) * CKP + (s % CSTEPS) * KC) * (NP / 8u) + i;
}

void stage_b(uint buf, uint s) {
  for (uint i = gl_LocalInvocationIndex; i < QB; i += gl_WorkGroupSize.x) tile_b[buf * BBUF + i] = weights4.v[b_index(s, i)];
}

// B of the next step (SHARED_B) in registers during the products, like A (A_PER).
const uint B_PER = SHARED_B == 1u ? (QB + gl_WorkGroupSize.x - 1u) / gl_WorkGroupSize.x : 1u;

void main() {
  // The stored output: that of the fused DepthToSpace when SPACE > 1.
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  const uint zs = N * (NT / NTW);            // groups in z of a slice of K
  const uint split = gl_WorkGroupID.z / zs;  // slice of K of the group
  const uint s_begin = split * STEPS / SPLIT;
  const uint s_end = (split + 1u) * STEPS / SPLIT;
  uint n = (gl_WorkGroupID.z % zs) % N;
  uint j0 = ((gl_WorkGroupID.z % zs) / N) * NTW;  // first channel tile of the group
  uint first_pixel = gl_WorkGroupID.x * BM;
  uint sg = gl_SubgroupID;
  // HALO: group (x, y) covers columns x0… x0 + 15 of rows row0… row0 + ROWS − 1.
  uint x0 = gl_WorkGroupID.x * 16u;
  uint row0 = gl_WorkGroupID.y * ROWS;

  coopmat<ACC_T, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseAccumulator> acc[TM * NTW];
  [[unroll]] for (uint i = 0u; i < TM * NTW; ++i) {
    acc[i] = coopmat<ACC_T, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseAccumulator>(0.0);
  }
#if !defined(KIRARI_COOPMAT_ACC16) && !defined(KIRARI_COOPMAT_M8)
  if (DIRECT_EPI == 1u) {
    // The sums start from the bias (16 identical rows), added this way without a matrix addition.
    [[unroll]] for (uint i = 0u; i < TM * NTW; ++i)
      coopMatLoad(acc[i], bias.v, (j0 + i % NTW) * 16u, NP, gl_CooperativeMatrixLayoutRowMajor);
  }
#endif
#ifndef KIRARI_COOPMAT_M8
  if (HALO == 1u) {
    stage_halo(0u, n, row0, x0, 0u);
    barrier();
    for (uint chunk = 0u; chunk < CSTEPS; ++chunk) {
      uint buf = chunk & 1u;
      const bool more = chunk + 1u < CSTEPS;
      uvec4 next_h[H_PER];
      uint next_at[H_PER];
      if (AHEAD) {
        [[unroll]] for (uint q = 0u; q < H_PER; ++q) {
          // Beyond the last package, the last one, and after the last channel package, index 0: reads and
          // stores without conditions, which a branch would push down after the products.
          const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, HPIX * QA - 1u);
          next_at[q] = more ? halo_index(i, n, row0, x0, chunk + 1u) : kNoA;
          next_h[q] = src4.v[next_at[q] == kNoA ? 0u : next_at[q]];
        }
      } else if (more) {
        stage_halo(buf ^ 1u, n, row0, x0, chunk + 1u);
      }
      // The products of one tap on the window of buf. Unrolled (AHEAD), like DistilDRBA's "resident" kernels
      // in CUDA (gpu/nvidia/nets/drba/coarse.cu, TapUnroll), the compiler moves the reads of B of one tap
      // ahead of the products of the previous one, as far as its registers allow.
#define KIRARI_HALO_TAP(tap)                                                                                    \
  {                                                                                                             \
    uint ky = (tap) / KW;                                                                                       \
    uint kx = (tap) % KW;                                                                                       \
    uint k0 = (tap) * CKP + chunk * KC;                                                                         \
    [[unroll]] for (uint c16 = 0u; c16 < KC; c16 += 16u) {                                                     \
      coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a[TM];                                       \
      [[unroll]] for (uint t = 0u; t < TM; ++t) {                                                              \
        uint hp = ((sg * TM + t) * SH + ky * DH) * HWID + halo_place(kx * DW);                                  \
        coopMatLoad(a[t], tile_a, buf * ABUF + hp * AS + c16 / 8u, AS, gl_CooperativeMatrixLayoutRowMajor);    \
      }                                                                                                         \
      [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {                                                          \
        uint j = j0 + jl;                                                                                       \
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;                                         \
        KIRARI_LOAD_B(b, weights.w, b_at(k0 + c16, j), B_STRIDE)                                               \
        [[unroll]] for (uint t = 0u; t < TM; ++t) acc[t * NTW + jl] = coopMatMulAdd(a[t], b, acc[t * NTW + jl]); \
      }                                                                                                         \
    }                                                                                                           \
  }
      if (AHEAD) {
        [[unroll]] for (uint tap = 0u; tap < TAPS; ++tap) KIRARI_HALO_TAP(tap)
        [[unroll]] for (uint q = 0u; q < H_PER; ++q) {
          const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, HPIX * QA - 1u);
          // The other buffer, closed by the previous package's barrier, is no longer read after the last
          // package.
          tile_a[(buf ^ 1u) * ABUF + (i / QA) * AS + i % QA] = halo_value(next_h[q], next_at[q], i, chunk + 1u);
        }
      } else {
        for (uint tap = 0u; tap < TAPS; ++tap) KIRARI_HALO_TAP(tap)
      }
#undef KIRARI_HALO_TAP
      barrier();
    }
  }
#endif
  if (HALO == 0u) stage_a(0u, n, first_pixel, s_begin);
  if (SHARED_B == 1u) stage_b(0u, s_begin);
  if (HALO == 0u) barrier();
  for (uint s = s_begin; s < (HALO == 1u ? 0u : s_end); ++s) {
    uint buf = (s - s_begin) & 1u;
    // The other buffer was read at step s − 1, before the barrier that closed it.
    const bool more = s + 1u < s_end;
    uvec4 next_a[A_PER];
    uint next_at[A_PER];
    [[unroll]] for (uint q = 0u; q < A_PER; ++q) {
      // Beyond the last package, the last one (same value, same place): reads and stores without conditions,
      // which a branch would push down after the products.
      const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, BM * QA - 1u);
      next_at[q] = more ? a_index(i, n, first_pixel, s + 1u) : kNoA;
      next_a[q] = src4.v[next_at[q] == kNoA ? 0u : next_at[q]];
    }
    uvec4 next_b[B_PER];
    if (SHARED_B == 1u) {
      // At the last step, the current step read again (valid index), stored into a buffer that nothing reads.
      const uint sb = more ? s + 1u : s;
      [[unroll]] for (uint q = 0u; q < B_PER; ++q)
        next_b[q] = weights4.v[b_index(sb, min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, QB - 1u))];
    }
    uint k0 = (s / CSTEPS) * CKP + (s % CSTEPS) * KC;
    [[unroll]] for (uint c16 = 0u; c16 < KC; c16 += 16u) {
      coopmat<float16_t, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseA> a[TM];
      [[unroll]] for (uint t = 0u; t < TM; ++t) {
        coopMatLoad(a[t], tile_a, buf * ABUF + (sg * TM + t) * TPIX * AS + c16 / 8u, AS,
                    gl_CooperativeMatrixLayoutRowMajor);
      }
      uint k = k0 + c16;
      [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {
        uint j = j0 + jl;
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;
        if (SHARED_B == 1u) {
          KIRARI_LOAD_B(b, tile_b, bs_at(buf, c16, j), BS_STRIDE)
        } else {
          KIRARI_LOAD_B(b, weights.w, b_at(k, j), B_STRIDE)
        }
        [[unroll]] for (uint t = 0u; t < TM; ++t) acc[t * NTW + jl] = coopMatMulAdd(a[t], b, acc[t * NTW + jl]);
      }
    }
    [[unroll]] for (uint q = 0u; q < A_PER; ++q) {
      const uint i = min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, BM * QA - 1u);
      // Without a condition on more: the other buffer, closed by the previous step's barrier, is no longer
      // read after the last step.
      tile_a[(buf ^ 1u) * ABUF + (i / QA) * AS + i % QA] = a_value(next_a[q], next_at[q], i, s + 1u);
    }
    if (SHARED_B == 1u) {
      [[unroll]] for (uint q = 0u; q < B_PER; ++q) {
        tile_b[(buf ^ 1u) * BBUF + min(gl_LocalInvocationIndex + q * gl_WorkGroupSize.x, QB - 1u)] = next_b[q];
      }
    }
    barrier();
  }
  [[unroll]] for (uint t = 0u; t < TM; ++t) {
    // The pixels of the tile: count consecutive pixels from p0 (a row of 16 with HALO).
    const uint oy_h = row0 + sg * TM + t;
    const uint p0 = HALO == 1u ? oy_h * WOUT + x0 : first_pixel + (sg * TM + t) * TPIX;
    const uint count = HALO == 1u ? (oy_h < HOUT && x0 < WOUT ? min(16u, WOUT - x0) : 0u)
                                  : (p0 < HOUT * WOUT ? min(TPIX, HOUT * WOUT - p0) : 0u);
#if !defined(KIRARI_COOPMAT_ACC16) && !defined(KIRARI_COOPMAT_M8)
    if (DIRECT_EPI == 1u && count == 16u) {
      [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {
        uint j = j0 + jl;
        // Through selections, as below: acc[t * NTW + jl] indexed by t (loop not unrolled) stores all of acc
        // in scratch memory as soon as there are more than 8 tiles, 16,384 bytes per subgroup at TM = 4 and
        // 64 channels (ACO, RADV on RDNA 3, Mesa 25.2.8, null device).
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> v = acc[0];
        [[unroll]] for (uint i = 1u; i < TM * NTW; ++i) {
          if (i == t * NTW + jl) v = acc[i];
        }
        if (RESIDUAL == 1u) {
          // v + r without the matrix addition (which the 2023 spirv-opt cannot optimize): the residual tile,
          // as A, multiplied by the identity.
          coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> r;
          coopMatLoad(r, res_h.v, (n * HOUT * WOUT + p0) * CRP + j * 16u, CRP,
                      gl_CooperativeMatrixLayoutRowMajor);
          coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> id;
          coopMatLoad(id, bias_h.v, 32u * NP, 16u, gl_CooperativeMatrixLayoutRowMajor);
          v = coopMatMulAdd(r, id, v);
        }
        if (ACT != kActNone) {
          for (int e = 0; e < v.length(); ++e) v[e] = net_activate(ACT, v[e], ALPHA, LO, HI, 0.0);
        }
        // Clamped like to_half of the other outputs: coopmat<float16_t>(v) would give ±Inf beyond ±65,504 on
        // full tiles, while the incomplete tile of the same layer writes ±65,504.
        for (int e = 0; e < v.length(); ++e) v[e] = isnan(v[e]) ? v[e] : clamp(v[e], -65504.0, 65504.0);
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> vh =
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(v);
        coopMatStore(vh, dst_h.v, (n * HOUT * WOUT + p0) * CYP + j * 16u, CYP,
                     gl_CooperativeMatrixLayoutRowMajor);
      }
      continue;
    }
#endif
    [[unroll]] for (uint jl = 0u; jl < NTW; ++jl) {
      uint j = j0 + jl;
      // The tile taken by constant indices: this loop and the one over t do not unroll (their write loops
      // have a length unknown at compile time), and a single access indexed by a variable is enough for NIR
      // to store all of acc in scratch memory beyond 256 bytes (more than 8 float sum tiles), loaded then
      // stored at each step of K (RADV ISA on RDNA 3 and 4). These selections, on the other hand, unroll.
      coopmat<ACC_T, gl_ScopeSubgroup, KIRARI_TILE_M, 16, gl_MatrixUseAccumulator> cur = acc[0];
      [[unroll]] for (uint i = 1u; i < TM * NTW; ++i) {
        if (i == t * NTW + jl) cur = acc[i];
      }
      // Split of K: the tile stored in columns (channel by channel, 16 contiguous pixels), so that
      // neighbouring invocations write neighbouring pixels of the partial buffer, stored in Nchw; stored in
      // rows, each wrote with the stride of a whole plane (HOUT × WOUT floats). The direction of a
      // coopMatStore is fixed at compile time, hence the two calls.
#ifdef KIRARI_COOPMAT_ACC16
      coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sum =
          coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(cur);
      // A float16 sum that overflowed is ±Inf (then NaN at the next computation): clamped before the
      // epilogue.
      for (int e = 0; e < sum.length(); ++e) sum[e] = clamp(sum[e], -60000.0, 60000.0);
      if (PARTIAL_COLS || COLS_OUT) {
        coopMatStore(sum, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutColumnMajor);
      } else {
        coopMatStore(sum, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutRowMajor);
      }
#else
      if (PARTIAL_COLS || COLS_OUT) {
        coopMatStore(cur, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutColumnMajor);
      } else {
        coopMatStore(cur, tile_c, sg * TC, 16u, gl_CooperativeMatrixLayoutRowMajor);
      }
#endif
      subgroupMemoryBarrierShared();
      subgroupBarrier();
#ifndef KIRARI_COOPMAT_M8
      if (PARTIAL_COLS) {
        // e = channel × 16 + pixel (column layout of tile_c).
        for (uint e = gl_SubgroupInvocationID; e < TC; e += gl_SubgroupSize) {
          const uint pl = e % 16u;
          const uint co = j * 16u + e / 16u;
          if (pl < count && co < COUT) {
            const uint p = p0 + pl;
            partial.v[((split * N + n) * COUT + co) * (HOUT * WOUT) + p] = tile_c[sg * TC + e];
          }
        }
        subgroupBarrier();
        continue;
      }
#endif
      if (WIDE_OUT) {
        // Two packages of eight channels per pixel of the tile, one per invocation.
        for (uint q = gl_SubgroupInvocationID; q < TC / 8u; q += gl_SubgroupSize) {
          const uint c0 = j * 16u + (q % 2u) * 8u;
          if (q / 2u < count && c0 < COUT) store8(n, p0 + q / 2u, c0, sg * TC + q * 8u, yd, rd);
        }
        subgroupBarrier();
        continue;
      }
      for (uint e = gl_SubgroupInvocationID; e < TC; e += gl_SubgroupSize) {
        // e = pixel × 16 + channel, or channel × 16 + pixel in columns (COLS_OUT).
        const uint pl = COLS_OUT ? e % 16u : e / 16u;
        uint p = p0 + pl;
        uint co = j * 16u + (COLS_OUT ? e / 16u : e % 16u);
        if (pl < count && co < COUT) {
          uint oy = p / WOUT;
          uint ox = p % WOUT;
          const float r = RESIDUAL != 0u ? KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox)) : 0.0;
          const float v = finish(tile_c[sg * TC + e], n, co, oy, ox, rd, r);
          KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), v)
        }
      }
      subgroupBarrier();
    }
  }
}
