// Fused TemporalFix (kernels/spec/tfix_fused.h): after block 2, the input of the confidence head and the
// final blend. Block 2's flow is enlarged up to the image and each support is moved by it twice, without a
// full-size buffer between the two: once per tile in shared memory for the head (its blur reduced to half
// resolution), once at the pixel for the blend. Reference: tools/temporalfix/fused_reference.py.
//
// Level-2 glue and head fused (TfixShape::flow_compact, conf_ld of 24): conf_kernel writes the head's input
// without the time or the padding, which the fused head redoes, and stores its blur by pairs of halves; block
// 2's flow is read separately (tfix::level2_flow). Same halves, same sums in the same order as the
// interleaved path, kept for an unfused glue or head and chosen at compile time.
#include "gpu/nvidia/nets/tfix/tfix_fused.cuh"

namespace kirari::gpu::cuda {
namespace {

using tfix::Axis;
using tfix::half_ptr;

__constant__ int kFrame[kernels::kTfixSupports] = {0, 1, 2, 4, 5, 6};
__constant__ float kTimes[kernels::kTfixSupports] = {-1.0F,           -0.66650390625F, -0.333251953125F,
                                                     0.333251953125F, 0.66650390625F,  1.0F};

// Block 2 of a support at point (qy, qx) of level 2: its output flow (input flow + enlarged Y2) and its mask.
struct Last {
  tfix::View y;         // the support's Y2
  tfix::FlowView flow;  // the input flow of the support's block 2
  int yh, yw, h2, w2;
};

template <bool Compact>
__device__ Last last_of(const TfixShape& s, int k) {
  Last l;
  l.yh = s.yh[2];
  l.yw = s.yw[2];
  l.h2 = s.lh[2];
  l.w2 = s.lw[2];
  l.y = tfix::view(s, s.y[2], s.yld, static_cast<long long>(l.yh) * l.yw, k);
  l.flow = tfix::level2_flow<Compact>(s, static_cast<long long>(l.h2) * l.w2, k);
  return l;
}

// Flow x, flow y, mask at point (qy, qx) of level 2.
__device__ void last_at(const Last& l, int qy, int qx, float (&v)[3]) {
  const Axis bx = tfix::resize_axis(qx, l.yw, l.w2);
  const Axis by = tfix::resize_axis(qy, l.yh, l.h2);
  float n[4][3];
  tfix::load_point(l.y, static_cast<long long>(by.i0) * l.yw + bx.i0, n[0]);
  tfix::load_point(l.y, static_cast<long long>(by.i0) * l.yw + bx.i1, n[1]);
  tfix::load_point(l.y, static_cast<long long>(by.i1) * l.yw + bx.i0, n[2]);
  tfix::load_point(l.y, static_cast<long long>(by.i1) * l.yw + bx.i1, n[3]);
  for (int c = 0; c < 3; ++c) v[c] = warp::lerp2(n[0][c], n[1][c], n[2][c], n[3][c], bx, by);
  const float2 f = l.flow.v.pair(l.flow.c, static_cast<long long>(qy) * l.w2 + qx);
  v[0] += f.x;
  v[1] += f.y;
}

// The confidence head: a tile of 16 × 16 level-2 points per block, one support per blockIdx.z.
constexpr int kConfTile = 16;
constexpr int kLowSide = kConfTile + 4;       // level 2: the tile, two more on each side
constexpr int kFullSide = 2 * kConfTile + 4;  // image: 2 × the tile, two more on each side (blur)
constexpr int kConfCompactLd = 24;            // the head's input without the time (channel 24) or the padding

// Compact (TfixShape::flow_compact): the six halves of a cell (12 bytes) written then read by three pairs,
// half the shared memory accesses of the blur, which made 216 of 2 bytes per thread.
template <bool Compact>
__device__ __forceinline__ void clear_cell(__half* cell) {
  if constexpr (Compact) {
    auto* pairs = reinterpret_cast<__half2*>(cell);
    for (int c = 0; c < 3; ++c) pairs[c] = __float2half2_rn(0.0F);
  } else {
    for (int c = 0; c < 6; ++c) cell[c] = __float2half_rn(0.0F);
  }
}

// Flow x, y, mask, then the support moved at point (py, px) of the image (in planes).
template <bool Compact>
__device__ __forceinline__ void write_cell(__half* cell, float fx, float fy, float mask, const TfixShape& s,
                                           const __half* image, long long plane, int py, int px) {
  if constexpr (Compact) {
    const tfix::ZeroTap tap =
        tfix::zero_tap(static_cast<float>(px) + fx, static_cast<float>(py) + fy, s.height, s.width);
    float sampled[kernels::kTfixImage];
    for (int c = 0; c < kernels::kTfixImage; ++c) sampled[c] = tfix::zero_sample(image + c * plane, tap);
    auto* pairs = reinterpret_cast<__half2*>(cell);
    pairs[0] = __halves2half2(__float2half_rn(fx), __float2half_rn(fy));
    pairs[1] = __halves2half2(__float2half_rn(mask), __float2half_rn(sampled[0]));
    pairs[2] = __halves2half2(__float2half_rn(sampled[1]), __float2half_rn(sampled[2]));
  } else {
    cell[0] = __float2half_rn(fx);
    cell[1] = __float2half_rn(fy);
    cell[2] = __float2half_rn(mask);
    const tfix::ZeroTap tap =
        tfix::zero_tap(static_cast<float>(px) + fx, static_cast<float>(py) + fy, s.height, s.width);
    for (int c = 0; c < kernels::kTfixImage; ++c)
      cell[3 + c] = __float2half_rn(tfix::zero_sample(image + c * plane, tap));
  }
}

// down += w · cell, channel by channel in the same order.
template <bool Compact>
__device__ __forceinline__ void add_cell(const __half* cell, float w, float (&down)[6]) {
  if constexpr (Compact) {
    const auto* pairs = reinterpret_cast<const __half2*>(cell);
    float value[6];
    for (int j = 0; j < 3; ++j) {
      const float2 f = __half22float2(pairs[j]);
      value[2 * j] = f.x;
      value[2 * j + 1] = f.y;
    }
    for (int ch = 0; ch < 6; ++ch) down[ch] += w * value[ch];
  } else {
    for (int ch = 0; ch < 6; ++ch) down[ch] += w * __half2float(cell[ch]);
  }
}

// The head's input at point (y, x) of level 2 from the reduced blur down, and the averaged mask. Compact: at
// stride 24, without the time the head redoes.
template <bool Compact>
__device__ __forceinline__ void write_conf(const TfixShape& s, const Last& l, int k, int y, int x,
                                           const float (&down)[6]) {
  const float hx = warp::rounded(0.5F * warp::rounded(down[0]));
  const float hy = warp::rounded(0.5F * warp::rounded(down[1]));
  const long long lplane = static_cast<long long>(l.h2) * l.w2;
  const long long at = static_cast<long long>(y) * l.w2 + x;
  const __half* center = tfix::pyramid(s, kernels::kTfixCenter, 2);
  const __half* support = tfix::pyramid(s, kFrame[k], 2);
  const tfix::View out = tfix::view(s, s.conf_in, s.conf_ld, lplane, k);
  __half o[kernels::kTfixConf];
#pragma unroll
  for (int c = 0; c < kernels::kTfixImage; ++c) {
    const float ci = __half2float(center[c * lplane + at]);
    const float wi = warp::rounded(down[3 + c]);
    o[c] = center[c * lplane + at];
    o[3 + c] = __float2half_rn(wi);
    o[6 + c] = __float2half_rn(fabsf(wi - ci));
  }
  const tfix::ZeroTap tap =
      tfix::zero_tap(static_cast<float>(x) + hx, static_cast<float>(y) + hy, l.h2, l.w2);
#pragma unroll
  for (int c = 0; c < kernels::kTfixTraits; ++c) {
    const long long from = (kernels::kTfixImage + c) * lplane;
    const float cf = __half2float(center[from + at]);
    const float wf = warp::rounded(tfix::zero_sample(support + from, tap));
    o[9 + c] = center[from + at];
    o[13 + c] = __float2half_rn(wf);
    o[17 + c] = __float2half_rn(fabsf(wf - cf));
  }
  o[21] = __float2half_rn(hx);
  o[22] = __float2half_rn(hy);
  o[23] = __float2half_rn(sqrtf(hx * hx + hy * hy));
  o[24] = __float2half_rn(kTimes[k]);
  if constexpr (Compact)
    tfix::store_point<kernels::kTfixConf, kConfCompactLd>(out, at, o);
  else
    tfix::store_point(out, at, o);
  half_ptr(s.zone, s.mask_half)[k * lplane + at] = __float2half_rn(down[2]);
}

template <bool Compact>
__global__ void __launch_bounds__(kConfTile* kConfTile) conf_kernel(TfixShape s) {
  __shared__ float low[kLowSide][kLowSide][3];
  // Flow x, y, mask, moved support (3): values already rounded to FP16, kept in FP16 without loss. Half the
  // shared memory of float: four blocks per SM instead of two.
  __shared__ __align__(16) __half full[kFullSide][kFullSide][6];
  const int k = static_cast<int>(blockIdx.z);
  const Last l = last_of<Compact>(s, k);
  const int tx0 = static_cast<int>(blockIdx.x) * kConfTile;
  const int ty0 = static_cast<int>(blockIdx.y) * kConfTile;
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int threads = static_cast<int>(blockDim.x * blockDim.y);

  // 1. Block 2's flow and mask over the level-2 region the tile reads.
  for (int i = tid; i < kLowSide * kLowSide; i += threads) {
    const int qy = ty0 - 2 + i / kLowSide;
    const int qx = tx0 - 2 + i % kLowSide;
    if (qy < 0 || qy >= l.h2 || qx < 0 || qx >= l.w2) continue;
    float v[3];
    last_at(l, qy, qx, v);
    for (int c = 0; c < 3; ++c) low[i / kLowSide][i % kLowSide][c] = v[c];
  }
  __syncthreads();

  // 2. At full size: the flow enlarged ×2 (FP16 like the graph), the enlarged mask, the moved support;
  // zero outside the image (the blur's border).
  const __half* image = tfix::net_image(s, kFrame[k]);
  const long long plane = static_cast<long long>(s.height) * s.width;
  for (int i = tid; i < kFullSide * kFullSide; i += threads) {
    const int py = 2 * ty0 - 2 + i / kFullSide;
    const int px = 2 * tx0 - 2 + i % kFullSide;
    __half* cell = full[i / kFullSide][i % kFullSide];
    if (py < 0 || py >= s.height || px < 0 || px >= s.width) {
      clear_cell<Compact>(cell);
      continue;
    }
    const Axis ax = tfix::resize_axis(px, l.w2, s.width);
    const Axis ay = tfix::resize_axis(py, l.h2, s.height);
    // The neighbours are in the gathered region (clamped to the level, which contains it).
    const int r0 = ay.i0 - (ty0 - 2);
    const int r1 = ay.i1 - (ty0 - 2);
    const int c0 = ax.i0 - (tx0 - 2);
    const int c1 = ax.i1 - (tx0 - 2);
    float v[3];
    for (int c = 0; c < 3; ++c)
      v[c] = warp::lerp2(low[r0][c0][c], low[r0][c1][c], low[r1][c0][c], low[r1][c1][c], ax, ay);
    const float fx = warp::rounded(2.0F * v[0]);
    const float fy = warp::rounded(2.0F * v[1]);
    write_cell<Compact>(cell, fx, fy, v[2], s, image, plane, py, px);
  }
  __syncthreads();

  // 3. One thread per level-2 point: the 5 × 5 blur reduced ×2 of the six planes, then the head's Concat.
  const int x = tx0 + static_cast<int>(threadIdx.x);
  const int y = ty0 + static_cast<int>(threadIdx.y);
  if (x >= l.w2 || y >= l.h2) return;
  float down[6] = {};
#pragma unroll 1  // unrolled, the blur keeps 36 cells in registers (more than 230 under nvcc)
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      const float w = tfix::half_kernel(r) * tfix::half_kernel(c);
      add_cell<Compact>(full[2 * static_cast<int>(threadIdx.y) + r][2 * static_cast<int>(threadIdx.x) + c], w,
                        down);
    }
  }
  write_conf<Compact>(s, l, k, y, x, down);
}

// The blend: a tile of 32 × 8 network pixels per block; block 2's flow and the confidence (the head's output
// plus the averaged mask) of the six supports first gathered over the level-2 region it reads.
constexpr int kBlendW = 32;
constexpr int kBlendH = 8;
constexpr int kBlendLowW = kBlendW / 2 + 3;
constexpr int kBlendLowH = kBlendH / 2 + 3;

// net_out: the network's buffer at half size; null, the table's output.
template <bool Compact>
__global__ void __launch_bounds__(kBlendW* kBlendH, 1) blend_kernel(TfixShape s, __half* net_out) {
  __shared__ float low[kernels::kTfixSupports][kBlendLowH][kBlendLowW][3];
  const int px0 = static_cast<int>(blockIdx.x) * kBlendW;
  const int py0 = static_cast<int>(blockIdx.y) * kBlendH;
  const int qx0 = px0 / 2 - 1;
  const int qy0 = py0 / 2 - 1;
  const int h2 = s.lh[2];
  const int w2 = s.lw[2];
  const long long lplane = static_cast<long long>(h2) * w2;
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int threads = static_cast<int>(blockDim.x * blockDim.y);
  const __half* mask = half_ptr(s.zone, s.mask_half);
  for (int i = tid; i < kernels::kTfixSupports * kBlendLowH * kBlendLowW; i += threads) {
    const int k = i / (kBlendLowH * kBlendLowW);
    const int r = (i / kBlendLowW) % kBlendLowH;
    const int c = i % kBlendLowW;
    const int qy = qy0 + r;
    const int qx = qx0 + c;
    if (qy < 0 || qy >= h2 || qx < 0 || qx >= w2) continue;
    float v[3];
    last_at(last_of<Compact>(s, k), qy, qx, v);
    const long long point = static_cast<long long>(qy) * w2 + qx;
    const tfix::View conf = tfix::view(s, s.conf_out, s.conf_out_ld, lplane, k);
    low[k][r][c][0] = v[0];
    low[k][r][c][1] = v[1];
    low[k][r][c][2] = conf.get(0, point) + __half2float(mask[k * lplane + point]);
  }
  __syncthreads();
  const int x = px0 + static_cast<int>(threadIdx.x);
  const int y = py0 + static_cast<int>(threadIdx.y);
  if (x >= s.width || y >= s.height) return;
  const Axis ax = tfix::resize_axis(x, w2, s.width);
  const Axis ay = tfix::resize_axis(y, h2, s.height);
  const int r0 = ay.i0 - qy0;
  const int r1 = ay.i1 - qy0;
  const int c0 = ax.i0 - qx0;
  const int c1 = ax.i1 - qx0;
  const long long plane = static_cast<long long>(s.height) * s.width;
  const long long at = static_cast<long long>(y) * s.width + x;
  const __half* center = tfix::net_image(s, kernels::kTfixCenter);
  __half* out = net_out != nullptr ? net_out : half_ptr(s.table->out);
  float num[3] = {};
  float sum_a = 0.0F;
  float sum_s = 0.0F;
  for (int k = 0; k < kernels::kTfixSupports; ++k) {
    float v[3];
    for (int c = 0; c < 3; ++c)
      v[c] = warp::lerp2(low[k][r0][c0][c], low[k][r0][c1][c], low[k][r1][c0][c], low[k][r1][c1][c], ax, ay);
    const float fx = warp::rounded(2.0F * v[0]);
    const float fy = warp::rounded(2.0F * v[1]);
    const tfix::ZeroTap tap =
        tfix::zero_tap(static_cast<float>(x) + fx, static_cast<float>(y) + fy, s.height, s.width);
    float w = tfix::sigmoid(v[2]) * tap.valid;
    // A non-finite head output (it writes without a bound) gave NaN, through lerp2 or the sigmoid, then a NaN
    // pixel at SPAN's input: the support no longer counts, and without a support the output is the input
    // image.
    if (!isfinite(w)) w = 0.0F;
    const float sk = tfix::sigmoid((w - 0.60009765625F) * 12.0F);
    const float a = w * sk;
    const __half* image = tfix::net_image(s, kFrame[k]);
    for (int c = 0; c < kernels::kTfixImage; ++c)
      num[c] += a * tfix::zero_sample(image + c * plane, tap);  // GridSample in FP32, like the graph
    sum_a += a;
    sum_s += sk;
  }
  const float den = fmaxf(sum_a + 1.0F, 1.0132789611816406e-06F);
  const float g = tfix::sigmoid((sum_s - 0.5F) * 4.0F);
  for (int c = 0; c < kernels::kTfixImage; ++c) {
    const float i = __half2float(center[c * plane + at]);
    out[c * plane + at] = __float2half_rn(i + g * ((i + num[c]) / den - i));
  }
}

// Half size: the middle work image plus the network's difference from its averaged image, enlarged ×2
// (half-pixel linear Resize, scale 2).
__global__ void half_out_kernel(TfixShape s) {
  const int wide = 2 * s.width;
  const int tall = 2 * s.height;
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= wide || y >= tall) return;
  const Axis ax = warp::coarse_axis(x, 0.5F, s.width);
  const Axis ay = warp::coarse_axis(y, 0.5F, s.height);
  const long long plane = static_cast<long long>(s.height) * s.width;
  const long long big = static_cast<long long>(tall) * wide;
  const __half* net = half_ptr(s.zone, s.net_out);
  const __half* pooled = tfix::net_image(s, kernels::kTfixCenter);
  const __half* rgb = half_ptr(s.table->rgb[kernels::kTfixCenter]);
  __half* out = half_ptr(s.table->out);
  for (int c = 0; c < kernels::kTfixImage; ++c) {
    const auto delta = [&](int yy, int xx) {
      const long long i = c * plane + static_cast<long long>(yy) * s.width + xx;
      return __half2float(net[i]) - __half2float(pooled[i]);
    };
    const float d = warp::lerp2(delta(ay.i0, ax.i0), delta(ay.i0, ax.i1), delta(ay.i1, ax.i0),
                                delta(ay.i1, ax.i1), ax, ay);
    const long long at = c * big + static_cast<long long>(y) * wide + x;
    out[at] = __float2half_rn(__half2float(rgb[at]) + d);
  }
}

dim3 grid_for(int width, int height, int tile_w, int tile_h, int z) {
  return {static_cast<unsigned>((width + tile_w - 1) / tile_w),
          static_cast<unsigned>((height + tile_h - 1) / tile_h), static_cast<unsigned>(z)};
}

}  // namespace

cudaError_t launch_tfix_conf(const TfixShape& shape, cudaStream_t stream) {
  const dim3 grid = grid_for(shape.lw[2], shape.lh[2], kConfTile, kConfTile, kernels::kTfixSupports);
  // The separate flow and stride 24 go together (TfixWindowEngine::run).
  if (shape.flow_compact != (shape.native && shape.conf_ld == kConfCompactLd)) return cudaErrorInvalidValue;
  if (shape.flow_compact)
    conf_kernel<true><<<grid, dim3(kConfTile, kConfTile), 0, stream>>>(shape);
  else
    conf_kernel<false><<<grid, dim3(kConfTile, kConfTile), 0, stream>>>(shape);
  return cudaGetLastError();
}

cudaError_t launch_tfix_blend(const TfixShape& shape, cudaStream_t stream) {
  // The output: the work image, or at half size the network's buffer, carried over afterwards.
  __half* out = shape.half ? static_cast<__half*>(shape.zone) + shape.net_out : nullptr;
  const dim3 grid = grid_for(shape.width, shape.height, kBlendW, kBlendH, 1);
  if (shape.flow_compact)
    blend_kernel<true><<<grid, dim3(kBlendW, kBlendH), 0, stream>>>(shape, out);
  else
    blend_kernel<false><<<grid, dim3(kBlendW, kBlendH), 0, stream>>>(shape, out);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess || !shape.half) return e;
  half_out_kernel<<<grid_for(2 * shape.width, 2 * shape.height, 16, 16, 1), dim3(16, 16), 0, stream>>>(shape);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
