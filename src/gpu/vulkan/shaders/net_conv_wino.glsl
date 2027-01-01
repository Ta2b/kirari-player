// 3 × 3 Conv with stride 1 through Winograd F(2×2, 3×3) (Lavin and Gray, 2015), for GPUs without matrix units
// (integrated Arc of Core Ultra, Radeon RDNA2, UHD): 16 products per 2 × 2 pixel tile and per (cin, cout)
// pair instead of 36, i.e. 2.25 times fewer. Each invocation computes an output tile for QUADS × 4 channels:
// the 4 × 4 input tile two channels at a time (one uint, two float16; eight channels per uvec4 with one quad
// and cin a multiple of 8), V = Bᵀ d B, then M += U ⊙ V with U = G g Gᵀ computed by the host
// (net/weights.cpp, winograd_weights, stored [block][cin][position][quad] as vec4, read identically by the
// whole workgroup), finally Y = Aᵀ M A and the epilogue of net_conv.glsl (bias, residual or SPAN gate,
// activation, fused DepthToSpace). float16 input in Nhwc16, a single group; the padding channels are not
// read. The autotuner compares its output with the direct kernel. KIRARI_CONV_PACKED variant (fp16 compute,
// like net_conv_f16p): U in float16, V and the products in f16vec, summed in packages of 16 channels then
// added to M in float. WT > 1 (winograd_tiles variant): WT neighbouring tiles on the row per invocation, like
// the register blocking of the CUDA kernels (Rows rows per warp): each weight read serves WT times instead of
// once, and the columns shared by two tiles are only read once. Each tile sums in the same order as with WT
// 1.
#include "net_tensor.glsl"
#include "net_activation.glsl"
#extension GL_EXT_control_flow_attributes : require
#ifdef KIRARI_CONV_PACKED
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define WINO_D f16vec2
#define WINO_UNPACK unpackFloat2x16
#define WINO_SCALAR float16_t
#else
#define WINO_D vec2
#define WINO_UNPACK unpackHalf2x16
#define WINO_SCALAR float
#endif
#ifdef KIRARI_CONV_PACKED
#define KIRARI_ENTRY_HALVES
#endif
#include "net_conv_entry.glsl"

layout(local_size_x_id = 31) in;

layout(constant_id = 0) const uint TX = 1;
layout(constant_id = 1) const uint TY = 0;
layout(constant_id = 2) const uint TR = 0;
layout(constant_id = 3) const uint LX = 1;
layout(constant_id = 4) const uint LY = 0;
layout(constant_id = 5) const uint LR = 0;
layout(constant_id = 6) const uint CXP = 16;
layout(constant_id = 7) const uint CYP = 16;
layout(constant_id = 8) const uint CRP = 16;
layout(constant_id = 9) const uint N = 1;
layout(constant_id = 10) const uint CIN = 1;
layout(constant_id = 11) const uint HIN = 1;
layout(constant_id = 12) const uint WIN = 1;
layout(constant_id = 13) const uint COUT = 1;
layout(constant_id = 14) const uint HOUT = 1;
layout(constant_id = 15) const uint WOUT = 1;
// 16 to 21 (kernel, stride, dilation): 3 × 3, stride 1, no dilation, checked by the host.
layout(constant_id = 22) const uint PT = 1;
layout(constant_id = 23) const uint PL = 1;
layout(constant_id = 25) const uint ACT = 0;
layout(constant_id = 26) const float ALPHA = 0.0;
layout(constant_id = 27) const float LO = 0.0;
layout(constant_id = 28) const float HI = 0.0;
layout(constant_id = 29) const uint RESIDUAL = 0;
layout(constant_id = 30) const uint QUADS = 1;
// 31: the workgroup size; 32 (PIX of net_conv.glsl): 1.
layout(constant_id = 33) const uint SPACE = 0;      // fused DepthToSpace: blocks of SPACE × SPACE
layout(constant_id = 34) const uint SPACE_CRD = 0;  // 1: CRD order, 0: DCR
layout(constant_id = 35) const uint WT_SET = 0;     // 2 × 2 tiles per invocation, side by side on the row; 0: one

const uint WT = WT_SET == 0u ? 1u : WT_SET;
const uint BLOCKS = (COUT + 4u * QUADS - 1u) / (4u * QUADS);
const uint TILES_W = (WOUT + 2u * WT - 1u) / (2u * WT);  // groups of WT tiles
const uint TILES_H = (HOUT + 1u) / 2u;
const uint COLS = 2u * WT + 2u;                          // input columns read

KIRARI_NET_BUFFER(0, src, readonly)
layout(std430, binding = 0) readonly buffer SourceU { uint v[]; } src_u;  // two float16 per uint
layout(std430, binding = 0) readonly buffer SourceQ { uvec4 v[]; } src_q;  // eight float16
#ifdef KIRARI_CONV_PACKED
layout(std430, binding = 1) readonly restrict buffer Weights { f16vec4 w[]; } weights;
#else
layout(std430, binding = 1) readonly restrict buffer Weights { vec4 w[]; } weights;
#endif
layout(std430, binding = 2) readonly restrict buffer Bias { float v[]; } bias;
layout(std430, binding = 3) readonly restrict buffer Slope { float v[]; } slope;
KIRARI_NET_BUFFER(4, res, readonly)
KIRARI_NET_BUFFER(5, dst, writeonly)
layout(std430, binding = 5) writeonly buffer DestinationQ { f16vec4 v[]; } dst_q;  // four float16

void main() {
  const TDesc xd = TDesc(N, CIN, HIN, WIN, LX, CXP);
  const uint sb = SPACE > 1u ? SPACE : 1u;
  const TDesc yd = TDesc(N, COUT / (sb * sb), HOUT * sb, WOUT * sb, LY, CYP);
  const TDesc rd = TDesc(N, COUT, HOUT, WOUT, LR, CRP);
  // The tile groups of all rows one after the other: a narrow row (RIFE, 60 pixels, 30 tiles) no longer
  // leaves half of a 64-invocation group without work.
  const uint g = gl_GlobalInvocationID.x;
  if (g >= TILES_W * TILES_H) return;
  const uint tx = g % TILES_W;
  const uint oy0 = (g / TILES_W) * 2u;
  const uint n = gl_WorkGroupID.z / BLOCKS;
  const uint blk = gl_WorkGroupID.z % BLOCKS;
  const uint ox0 = tx * 2u * WT;

  // The 4 rows and COLS input columns of the WT tiles: first uint of each row and each column (CXP / 2 uint
  // per pixel), and which ones fall within the frame; outside it, zeros.
  uint row_at[4];
  uint col_at[COLS];
  bool row_in[4];
  bool col_in[COLS];
  [[unroll]] for (uint r = 0u; r < 4u; ++r) {
    const int iy = int(oy0 + r) - int(PT);
    row_in[r] = iy >= 0 && iy < int(HIN);
    row_at[r] = row_in[r] ? (n * HIN + uint(iy)) * WIN * (CXP / 2u) : 0u;
  }
  [[unroll]] for (uint c = 0u; c < COLS; ++c) {
    const int ix = int(ox0 + c) - int(PL);
    col_in[c] = ix >= 0 && ix < int(WIN);
    col_at[c] = col_in[c] ? uint(ix) * (CXP / 2u) : 0u;
  }

  // m[(t × 16 + p) × QUADS + q]: tile t, position p, quad q.
  vec4 m[16 * QUADS * WT];
  [[unroll]] for (uint a = 0u; a < 16u * QUADS * WT; ++a) m[a] = vec4(0.0);
#ifdef KIRARI_CONV_PACKED
  f16vec4 part[16 * QUADS * WT];
  [[unroll]] for (uint a = 0u; a < 16u * QUADS * WT; ++a) part[a] = f16vec4(0.0);
#endif
  const uint pairs = CIN / 2u;
  // cin a multiple of 8, one quad and one tile: the eight channels of a pixel in one uvec4 read (16 bytes,
  // like the CUDA kernels), then their four pairs in the same order as a read by pairs. Beyond one quad or
  // one tile, the 4 × COLS kept uvec4 add up to already numerous sums: lavapipe loses 30 to 60 % there (gains
  // 7 to 23 % with one quad); one read per pair, as before.
  const uint STEP = CIN % 8u == 0u && QUADS == 1u && WT == 1u ? 4u : 1u;
  for (uint cb = 0u; cb < (STEP == 4u ? pairs : pairs + 1u); cb += STEP) {
    uvec4 e8[4 * COLS];
    if (STEP == 4u) {
      [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        [[unroll]] for (uint c = 0u; c < COLS; ++c)
        {
          // Unguarded read (row_at, col_at at 0 outside the frame), discarded afterwards: as in
          // net_conv.glsl.
          const uvec4 x = src_q.v[(row_at[r] + col_at[c] + cb) / 4u];
          e8[r * COLS + c] = row_in[r] && col_in[c] ? x : uvec4(0u);
        }
      }
    }
    [[unroll]] for (uint h = 0u; h < STEP; ++h) {
      // Two channels per uint; the last one alone when cin is odd.
      const uint cp = cb + h;
      const bool single = cp == pairs;
      if (single && CIN % 2u == 0u) break;
      const uint ci = cp * 2u;
      WINO_D e[4 * COLS];
      [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        [[unroll]] for (uint c = 0u; c < COLS; ++c) {
          WINO_D v = WINO_D(0.0);
          if (STEP == 4u) {
            v = WINO_UNPACK(e8[r * COLS + c][h]);
          } else if (!single) {
            const WINO_D x = WINO_UNPACK(src_u.v[row_at[r] + col_at[c] + cp]);
            v = row_in[r] && col_in[c] ? x : WINO_D(0.0);
          } else if (row_in[r] && col_in[c]) {
            const uint iy = oy0 + r - PT;
            const uint ix = ox0 + c - PL;
            v.x = WINO_SCALAR(KIRARI_LOAD(src, TX, t_index(xd, n, ci, iy, ix)));
          }
          e[r * COLS + c] = entry(v);
        }
      }
      WINO_D d[16 * WT];
      [[unroll]] for (uint t = 0u; t < WT; ++t) {
        // V = Bᵀ d B: the rows, then the columns; Bᵀ = [1 0 -1 0 ; 0 1 1 0 ; 0 -1 1 0 ; 0 1 0 -1].
        [[unroll]] for (uint c = 0u; c < 4u; ++c) {
          const WINO_D d0 = e[c + 2u * t];
          const WINO_D d1 = e[COLS + c + 2u * t];
          const WINO_D d2 = e[2u * COLS + c + 2u * t];
          const WINO_D d3 = e[3u * COLS + c + 2u * t];
          d[t * 16u + c] = d0 - d2;
          d[t * 16u + 4u + c] = d1 + d2;
          d[t * 16u + 8u + c] = d2 - d1;
          d[t * 16u + 12u + c] = d1 - d3;
        }
        [[unroll]] for (uint r = 0u; r < 4u; ++r) {
          const uint b = t * 16u + r * 4u;
          const WINO_D t0 = d[b];
          const WINO_D t1 = d[b + 1u];
          const WINO_D t2 = d[b + 2u];
          const WINO_D t3 = d[b + 3u];
          d[b] = t0 - t2;
          d[b + 1u] = t1 + t2;
          d[b + 2u] = t2 - t1;
          d[b + 3u] = t1 - t3;
        }
      }
      const uint w0 = (blk * CIN + ci) * 16u * QUADS;
#ifdef KIRARI_CONV_PACKED
      [[unroll]] for (uint p = 0u; p < 16u; ++p) {
        [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
          const f16vec4 wx = weights.w[w0 + p * QUADS + q];
          const f16vec4 wy = single ? f16vec4(0.0) : weights.w[w0 + (16u + p) * QUADS + q];
          [[unroll]] for (uint t = 0u; t < WT; ++t) {
            part[(t * 16u + p) * QUADS + q] += d[t * 16u + p].x * wx;
            if (!single) part[(t * 16u + p) * QUADS + q] += d[t * 16u + p].y * wy;
          }
        }
      }
      // Every 16 channels, and at the last one: the float16 sums go to float.
      if (cp % 8u == 7u || cp + 1u >= pairs + (CIN % 2u)) {
        [[unroll]] for (uint a = 0u; a < 16u * QUADS * WT; ++a) {
          m[a] += clamp(vec4(part[a]), vec4(-60000.0), vec4(60000.0));  // clamped float16 sum
          part[a] = f16vec4(0.0);
        }
      }
#else
      [[unroll]] for (uint p = 0u; p < 16u; ++p) {
        [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
          const vec4 wx = weights.w[w0 + p * QUADS + q];
          const vec4 wy = single ? vec4(0.0) : weights.w[w0 + (16u + p) * QUADS + q];
          [[unroll]] for (uint t = 0u; t < WT; ++t) {
            m[(t * 16u + p) * QUADS + q] += d[t * 16u + p].x * wx;
            if (!single) m[(t * 16u + p) * QUADS + q] += d[t * 16u + p].y * wy;
          }
        }
      }
#endif
    }
  }

  [[unroll]] for (uint t = 0u; t < WT; ++t) {
    [[unroll]] for (uint q = 0u; q < QUADS; ++q) {
      // Y = Aᵀ M A, Aᵀ = [1 1 1 0 ; 0 1 -1 -1]: the rows, then the columns.
      vec4 s[8];
      [[unroll]] for (uint c = 0u; c < 4u; ++c) {
        const vec4 m0 = m[(t * 16u + c) * QUADS + q];
        const vec4 m1 = m[(t * 16u + 4u + c) * QUADS + q];
        const vec4 m2 = m[(t * 16u + 8u + c) * QUADS + q];
        const vec4 m3 = m[(t * 16u + 12u + c) * QUADS + q];
        s[c] = m0 + m1 + m2;
        s[4u + c] = m1 - m2 - m3;
      }
      vec4 y[4];
      [[unroll]] for (uint u = 0u; u < 2u; ++u) {
        y[u * 2u] = s[u * 4u] + s[u * 4u + 1u] + s[u * 4u + 2u];
        y[u * 2u + 1u] = s[u * 4u + 1u] - s[u * 4u + 2u] - s[u * 4u + 3u];
      }
      [[unroll]] for (uint u = 0u; u < 2u; ++u) {
        const uint oy = oy0 + u;
        if (oy >= HOUT) break;
        [[unroll]] for (uint w = 0u; w < 2u; ++w) {
          const uint ox = ox0 + 2u * t + w;
          if (ox >= WOUT) break;
          // Four contiguous float16 channels in Nhwc16: one 8-byte write instead of four of 2 (the 16-byte
          // rows of the CUDA epilogues), same roundings as to_half.
          const uint c4 = blk * 4u * QUADS + 4u * q;
          const bool packed_store = TY == 1u && LY == 1u && SPACE <= 1u && c4 + 3u < COUT;
          vec4 o4 = vec4(0.0);
          [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const uint co = c4 + k;
            if (co >= COUT) continue;
            float v = y[u * 2u + w][k] + bias.v[co];
            if (RESIDUAL == 1u) v += KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
            v = net_activate(ACT, v, ALPHA, LO, HI, ACT == kActPrelu ? slope.v[co] : 0.0);
            // SPAN gate: output of the shape of x, read at the same element.
            if (RESIDUAL == 2u) v *= KIRARI_LOAD(src, TX, t_index(xd, n, co, oy, ox)) + KIRARI_LOAD(res, TR, t_index(rd, n, co, oy, ox));
            if (packed_store) {
              o4[k] = v;
            } else {
              KIRARI_STORE(dst, TY, t_index_space(yd, sb, SPACE_CRD == 1u, n, co, oy, ox), v)
            }
          }
          if (packed_store) dst_q.v[t_index(yd, n, c4, oy, ox) / 4u] = to_half4(o4);
        }
      }
    }
  }
}
