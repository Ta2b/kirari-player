// The glue of fused TemporalFix (kernels/spec/tfix_fused.h): X_level (1 or 2) of a support at a point of the
// level, from the previous block's output and the frames. Read by the glue kernel (tfix_fused_kernels.cu) and
// by the first convolution of a block that computes it on the fly (tfix_glue_conv.cu).
#pragma once

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/nets/tfix/tfix_fused.cuh"

namespace kirari::gpu::cuda::tfix {

// The times of the supports (kernels::kTfixTime).
static __constant__ float kTimes[kernels::kTfixSupports] = {
    -1.0F, -0.66650390625F, -0.333251953125F, 0.333251953125F, 0.66650390625F, 1.0F};

// The previous block's output (its Resize to its level, then the glue's ×2 Resize) at level point (ay, ax) of
// the starting level.
struct Previous {
  const __half* y;     // Y_{l-1} of this support, 11 channels yh × yw
  const __half* flow;  // the flow given to the previous block; null at level 1: block 0 has none
  int flow_ld;
  int yh, yw;  // Y_{l-1}
  int sh, sw;  // the starting level
};
__device__ __forceinline__ Previous previous_of(const TfixShape& s, int level, int k) {
  Previous p;
  p.yh = s.yh[level - 1];
  p.yw = s.yw[level - 1];
  p.sh = s.lh[level - 1];
  p.sw = s.lw[level - 1];
  p.y = s.y[level - 1] + static_cast<long long>(k) * p.yh * p.yw * TfixShape::kOut;
  p.flow_ld = s.flow_ld[level - 1];
  p.flow = level == 1 ? nullptr : s.flow[level - 1] + static_cast<long long>(k) * p.sh * p.sw * p.flow_ld;
  return p;
}

// At the starting point (qy, qx): enlarged Y (11 channels), plus the input flow on channels 0 and 1.
__device__ __forceinline__ void previous_at(const Previous& p, int qy, int qx, float (&v)[kernels::kTfixY]) {
  const Axis bx = resize_axis(qx, p.yw, p.sw);
  const Axis by = resize_axis(qy, p.yh, p.sh);
  const auto point = [&](int y, int x) {
    return p.y + (static_cast<long long>(y) * p.yw + x) * TfixShape::kOut;
  };
  float n[4][kernels::kTfixY];
  load_point(point(by.i0, bx.i0), n[0]);
  load_point(point(by.i0, bx.i1), n[1]);
  load_point(point(by.i1, bx.i0), n[2]);
  load_point(point(by.i1, bx.i1), n[3]);
#pragma unroll
  for (int c = 0; c < kernels::kTfixY; ++c) v[c] = warp::lerp2(n[0][c], n[1][c], n[2][c], n[3][c], bx, by);
  if (p.flow == nullptr) return;
  const float2 f = __half22float2(
      *reinterpret_cast<const __half2*>(p.flow + (static_cast<long long>(qy) * p.sw + qx) * p.flow_ld));
  v[0] += f.x;
  v[1] += f.y;
}

// The 11 channels at the target point whose axes are given: the glue's ×2 Resize.
__device__ __forceinline__ void previous_resized(const Previous& p, const Axis& ax, const Axis& ay,
                                                 float (&v)[kernels::kTfixY]) {
  float n[4][kernels::kTfixY];
  previous_at(p, ay.i0, ax.i0, n[0]);
  previous_at(p, ay.i0, ax.i1, n[1]);
  previous_at(p, ay.i1, ax.i0, n[2]);
  previous_at(p, ay.i1, ax.i1, n[3]);
#pragma unroll
  for (int c = 0; c < kernels::kTfixY; ++c) v[c] = warp::lerp2(n[0][c], n[1][c], n[2][c], n[3][c], ax, ay);
}

// The image and the features of a frame at a position of a level, zeros outside, into the channels from
// `image` and from `traits` on.
__device__ __forceinline__ void sampled(const Level& level, float x, float y, int image, int traits,
                                        __half (&o)[kernels::kTfixX]) {
  const auto pair = [&](std::uint32_t word, int c) {
    const __half2 v = resident::as_half2(word);
    o[c] = __low2half(v);
    o[c + 1] = __high2half(v);
  };
  const Texel colours = texel(level.colours, x, y);
  pair(colours.pair(0), image);
  o[image + 2] = __low2half(resident::as_half2(colours.pair(1)));
  pair(texel(level.traits[0], x, y).pair(0), traits);
  pair(texel(level.traits[1], x, y).pair(0), traits + 2);
}

// X_level of support k at point (x, y) of the level, into o.
__device__ __forceinline__ void glue_point(const TfixShape& s, int level, int k, int x, int y,
                                           __half (&o)[kernels::kTfixX]) {
  const Previous p = previous_of(s, level, k);
  // The flow enlarged ×2 (Resize then Mul 2 in FP16, like the graph), then the support moved by it.
  float prev[kernels::kTfixY];
  previous_resized(p, resize_axis(x, p.sw, s.lw[level]), resize_axis(y, p.sh, s.lh[level]), prev);
  const __half fx = __float2half_rn(2.0F * prev[0]);
  const __half fy = __float2half_rn(2.0F * prev[1]);
  o[24] = fx;
  o[25] = fy;
  o[15] = __float2half_rn(prev[2]);
#pragma unroll
  for (int c = 0; c < 8; ++c) o[16 + c] = __float2half_rn(prev[3 + c]);

  const float px = static_cast<float>(x) + 0.5F, py = static_cast<float>(y) + 0.5F;
  sampled(s.table->frames[kernels::kTfixCenter].levels[level - 1], px, py, 0, 6, o);
  sampled(s.table->frames[frame_of(k)].levels[level - 1], px + __half2float(fx), py + __half2float(fy), 3, 10,
          o);
  o[14] = __float2half_rn(kTimes[k]);
}

}  // namespace kirari::gpu::cuda::tfix
