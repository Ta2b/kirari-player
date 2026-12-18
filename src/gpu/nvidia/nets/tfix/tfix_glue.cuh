// The glue of fused TemporalFix (kernels/spec/tfix_fused.h): X_level (1 or 2) of a support at a point of the
// level, from the previous block's output and the pyramids. Read by the glue kernel (tfix_fused_kernels.cu)
// and by the first convolution of a block that computes it on the fly (tfix_glue_conv.cu): the same halves,
// to the bit.
#pragma once

#include "gpu/nvidia/nets/tfix/tfix_fused.cuh"

namespace kirari::gpu::cuda::tfix {

// The previous block's output (its Resize to its level, then the glue's ×2 Resize) at level point (ay, ax) of
// the starting level: channel c of Y, read at the four neighbours.
struct Previous {
  View y;         // Y_{l-1} of this support, 11 channels yh × yw
  View flow;      // X_{l-1} of this support (input flow of the previous block: channels 24 and 25)
  bool has_flow;  // false at level 1: block 0 has no input flow
  int yh, yw;     // Y_{l-1}
  int sh, sw;     // the starting level
};

// At the starting point (qy, qx): enlarged Y (11 channels), plus the input flow on channels 0 and 1.
__device__ __forceinline__ void previous_at(const Previous& p, int qy, int qx, float (&v)[kernels::kTfixY]) {
  const Axis bx = resize_axis(qx, p.yw, p.sw);
  const Axis by = resize_axis(qy, p.yh, p.sh);
  float n[4][kernels::kTfixY];
  load_point(p.y, static_cast<long long>(by.i0) * p.yw + bx.i0, n[0]);
  load_point(p.y, static_cast<long long>(by.i0) * p.yw + bx.i1, n[1]);
  load_point(p.y, static_cast<long long>(by.i1) * p.yw + bx.i0, n[2]);
  load_point(p.y, static_cast<long long>(by.i1) * p.yw + bx.i1, n[3]);
#pragma unroll
  for (int c = 0; c < kernels::kTfixY; ++c) v[c] = warp::lerp2(n[0][c], n[1][c], n[2][c], n[3][c], bx, by);
  if (!p.has_flow) return;
  const float2 f = p.flow.pair(24, static_cast<long long>(qy) * p.sw + qx);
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

// X_level of support k (image frame of the window, at instant time) at point (x, y) of the level, into o.
__device__ __forceinline__ void glue_point(const TfixShape& s, int level, int k, int frame, float time, int x,
                                           int y, __half (&o)[kernels::kTfixX]) {
  const int dh = s.lh[level];
  const int dw = s.lw[level];
  Previous p;
  p.yh = s.yh[level - 1];
  p.yw = s.yw[level - 1];
  p.sh = s.lh[level - 1];
  p.sw = s.lw[level - 1];
  const long long src_plane = static_cast<long long>(p.sh) * p.sw;
  p.y = view(s, s.y[level - 1], s.yld, static_cast<long long>(p.yh) * p.yw, k);
  // The input flow of block 1 (X1: 26 channels); block 0 has none.
  p.has_flow = level != 1;
  p.flow = view(s, s.x[1], s.xld[1], src_plane, k);
  const Axis ax = resize_axis(x, p.sw, dw);
  const Axis ay = resize_axis(y, p.sh, dh);

  const long long plane = static_cast<long long>(dh) * dw;
  const long long at = static_cast<long long>(y) * dw + x;
  // The flow enlarged ×2 (Resize then Mul 2 in FP16, like the graph), then the support moved by it.
  float prev[kernels::kTfixY];
  previous_resized(p, ax, ay, prev);
  const __half fx = __float2half_rn(2.0F * prev[0]);
  const __half fy = __float2half_rn(2.0F * prev[1]);
  o[24] = fx;
  o[25] = fy;
  o[15] = __float2half_rn(prev[2]);
#pragma unroll
  for (int c = 0; c < 8; ++c) o[16 + c] = __float2half_rn(prev[3 + c]);

  const __half* center = pyramid(s, kernels::kTfixCenter, level);
  const __half* support = pyramid(s, frame, level);
  const ZeroTap tap =
      zero_tap(static_cast<float>(x) + __half2float(fx), static_cast<float>(y) + __half2float(fy), dh, dw);
#pragma unroll
  for (int c = 0; c < kernels::kTfixPyramid; ++c) {
    const int to_center = c < kernels::kTfixImage ? c : 3 + c;      // 0-2 then 6-9
    const int to_warped = c < kernels::kTfixImage ? 3 + c : 7 + c;  // 3-5 then 10-13
    o[to_center] = center[c * plane + at];
    o[to_warped] = __float2half_rn(zero_sample(support + c * plane, tap));
  }
  o[14] = __float2half_rn(time);
}

}  // namespace kirari::gpu::cuda::tfix
