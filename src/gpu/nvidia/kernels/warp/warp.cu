// The final warp and its companions (warp.h), modelled on kernels/ref/warp.cpp: the blend of two images along
// the motion of their pair, the instant that keeps the poses at each point of the motion, and the histogram
// of the largest displacements.
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/warp/image.cuh"
#include "gpu/nvidia/kernels/warp/motion.cuh"
#include "gpu/nvidia/kernels/warp/warp.h"
#include "kernels/spec/poses.h"
#include "kernels/spec/warp.h"
#include "kernels/spec/warp_pan.h"

namespace kirari::gpu::cuda {
namespace {

using warp::MotionTap;
using warp::MotionWindow;

// Four rows of 32 pixels: a warp reads one row of each image, in consecutive words. Eight blocks per SM, that
// is 64 registers per thread.
constexpr int kBlockX = 32;
constexpr int kBlockY = 4;
constexpr int kBlocksPerSm = 8;

dim3 grid_for(int width, int height, dim3 block) {
  return dim3((static_cast<unsigned>(width) + block.x - 1U) / block.x,
              (static_cast<unsigned>(height) + block.y - 1U) / block.y);
}

MotionWindow window_of(const WarpBlendParams& p) {
  return {p.plane_width, p.window_x, p.window_y, p.window_width, p.window_height};
}

// --- The weight of a ---
//
// The blend law adds logits; they are kept here in base 2, whose logarithm and exponential are one
// instruction each.

constexpr float kLn2 = 0.693147180559945F;

__device__ __forceinline__ float logit(float mask) {
  const float m = fminf(fmaxf(mask, kernels::kMaskEpsilon), 1.0F - kernels::kMaskEpsilon);
  return ptx::log2_fast(m) - ptx::log2_fast(1.0F - m);
}

// The linear cross-fade at t: ln((1 − t) / t), zero at t = 1/2.
__device__ __forceinline__ float cross_fade(float t) {
  return ptx::log2_fast(1.0F - t) - ptx::log2_fast(t);
}

__device__ __forceinline__ float weight_of(float z) {
  return ptx::inverse_fast(1.0F + ptx::exp2_fast(-z));
}

// Under half a pixel of displacement (dx, dy), z slides toward the cross-fade (kernels::slow_fade_weight,
// rewritten here: nvcc does not call a constexpr host function).
__device__ __forceinline__ float slow_fade(float z, float fade, float dx, float dy) {
  const float d = ptx::sqrt_fast(dx * dx + dy * dy);
  const float s =
      fminf(fmaxf((d - kernels::kSlowFadeLo) / (kernels::kSlowFadeHi - kernels::kSlowFadeLo), 0.0F), 1.0F);
  const float w = s * s * (3.0F - 2.0F * s);
  return w * z + (1.0F - w) * fade;
}

// --- The warp ---

// Which instant the motion has, against the output's.
enum class Law : std::uint8_t {
  kDirect,  // the same: the flow and the mask serve as they are
  kMiddle,  // the middle of the pair: the flow scaled to the output's instant, the mask through the blend law
  kPoses,   // the middle, and an instant per pixel (pose_field)
};

// The parameters, and what the host works out once for every pixel.
struct WarpTask {
  WarpBlendParams in;
  MotionWindow window;
  warp::Image image;
  float2 to_image;   // image pixels per pixel of the motion
  float2 to_motion;  // the inverse
  float4 pan_flow;   // the flow of a translation of one image pixel, at the instant of the motion
  float fade;        // cross_fade(time)
};

// The global motion (kernels/spec/warp_pan.h; pan: dx, dy, reliable) in place of the flow read, where the
// flow is small and close to it.
__device__ __forceinline__ float4 follow_pan(const WarpTask& w, const float3& pan, const float4& f) {
  const float4 g =
      make_float4(w.pan_flow.x * pan.x, w.pan_flow.y * pan.y, w.pan_flow.z * pan.x, w.pan_flow.w * pan.y);
  const float size = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
  const float apart =
      fmaxf(fmaxf(fabsf(f.x - g.x), fabsf(f.y - g.y)), fmaxf(fabsf(f.z - g.z), fabsf(f.w - g.w)));
  const bool follows = pan.z >= 0.5F && size < kernels::kPanFlowLimit && apart < kernels::kPanAgreement;
  return make_float4(follows ? g.x : f.x, follows ? g.y : f.y, follows ? g.z : f.z, follows ? g.w : f.w);
}

// The instant of the pixel in the field of launch_pose_field, bilinear between the points of the motion.
__device__ __forceinline__ float pose_at(const WarpTask& w, float u, float v) {
  const MotionTap t = warp::motion_tap({w.window.width, 0, 0, w.window.width, w.window.height}, u, v);
  const float* field = w.in.pose_field;
  return warp::blend(__ldg(field + t.p00), __ldg(field + t.p01), __ldg(field + t.p10), __ldg(field + t.p11),
                     t.wx, t.wy);
}

__device__ __forceinline__ void store(const WarpBlendParams& p, int x, int y, float r, float g, float b) {
  const __half hr = __float2half_rn(r);
  const __half hg = __float2half_rn(g);
  const __half hb = __float2half_rn(b);
  if (p.surface.object != 0) {
    store_ring(p.surface, x, y, hr, hg, hb);
    return;
  }
  auto* out = static_cast<__half*>(p.out) + (y * p.width + x);
  const std::size_t plane = static_cast<std::size_t>(p.width) * static_cast<unsigned>(p.height);
  out[0] = hr;
  out[plane] = hg;
  out[2 * plane] = hb;
}

template <bool kCubic, Law kLaw, bool kPan>
__global__ void __launch_bounds__(kBlockX* kBlockY, kBlocksPerSm) warp_blend(WarpTask w) {
  const int x = static_cast<int>(blockIdx.x * kBlockX + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kBlockY + threadIdx.y);
  if (x >= w.image.width || y >= w.image.height) return;
  const auto* flow = static_cast<const uint2*>(w.in.flow);
  const auto* mask = static_cast<const __half*>(w.in.mask);
  const float px = static_cast<float>(x);
  const float py = static_cast<float>(y);
  const float u = (px + 0.5F) * w.to_motion.x - 0.5F;
  const float v = (py + 0.5F) * w.to_motion.y - 0.5F;
  const MotionTap here = warp::motion_tap(w.window, u, v);
  float4 f = warp::flow_at(flow, here);
  float3 pan = make_float3(0.0F, 0.0F, 0.0F);
  if constexpr (kPan) {
    pan = make_float3(__ldg(w.in.pan), __ldg(w.in.pan + 1), __ldg(w.in.pan + 2));
    f = follow_pan(w, pan, f);
  }
  float weight;
  if constexpr (kLaw == Law::kDirect) {
    weight = warp::mask_at(mask, here);
    if constexpr (kPan) weight = weight_of(slow_fade(logit(weight), w.fade, f.z - f.x, f.w - f.y));
  } else {
    float t = w.in.time;
    float fade = w.fade;
    if constexpr (kLaw == Law::kPoses) {
      t = pose_at(w, u, v);
      fade = cross_fade(t);
    }
    // The point of the middle that passes through the pixel at t, and its displacement over the pair.
    const MotionTap there =
        warp::motion_tap(w.window, u - ((1.0F - t) * f.x + t * f.z), v - ((1.0F - t) * f.y + t * f.w));
    float4 g = warp::flow_at(flow, there);
    if constexpr (kPan) g = follow_pan(w, pan, g);
    const float dx = g.z - g.x;
    const float dy = g.w - g.y;
    float z = kernels::kBlendLawA * logit(warp::mask_at(mask, there)) + kernels::kBlendLawB * fade +
              kernels::kBlendLawC / kLn2;
    if constexpr (kPan) z = slow_fade(z, fade, dx, dy);
    weight = weight_of(z);
    f = make_float4(-t * dx, -t * dy, (1.0F - t) * dx, (1.0F - t) * dy);
  }
  const float ax = px + w.to_image.x * f.x;
  const float ay = py + w.to_image.y * f.y;
  const float bx = px + w.to_image.x * f.z;
  const float by = py + w.to_image.y * f.w;
  const float3 a = warp::image_at<kCubic>(w.image, static_cast<const __half*>(w.in.a), ax, ay);
  const float3 b = warp::image_at<kCubic>(w.image, static_cast<const __half*>(w.in.b), bx, by);
  const float rest = 1.0F - weight;
  store(w.in, x, y, a.x * weight + b.x * rest, a.y * weight + b.y * rest, a.z * weight + b.z * rest);
}

// --- The instant that keeps the poses ---

// keeping_poses of ref/warp.cpp at a point of the motion, whose flow is read there.
__global__ void __launch_bounds__(kBlockX* kBlockY, kBlocksPerSm)
    pose_field(WarpBlendParams p, MotionWindow window, float* out) {
  const int x = static_cast<int>(blockIdx.x * kBlockX + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kBlockY + threadIdx.y);
  if (x >= window.width || y >= window.height) return;
  const auto* flow = static_cast<const uint2*>(p.flow);
  const auto* previous = static_cast<const uint2*>(p.previous_flow);
  const float u = static_cast<float>(x);
  const float v = static_cast<float>(y);
  const float4 f =
      warp::flow_point(flow, static_cast<unsigned>((window.y + y) * window.stride + window.x + x));
  const float t = p.time;
  float tp = t;
#pragma unroll
  for (int k = 0; k < kernels::kPoseIterations; ++k) {
    const float4 g = warp::flow_at(flow, warp::motion_tap(window, u - ((1.0F - tp) * f.x + tp * f.z),
                                                          v - ((1.0F - tp) * f.y + tp * f.w)));
    const float dx = g.z - g.x;
    const float dy = g.w - g.y;
    float before = 0.0F;
    if (previous != nullptr) {
      const float ax = u - tp * dx;
      const float ay = v - tp * dy;
      float qx = ax;
      float qy = ay;
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const float4 back = warp::flow_at(previous, warp::motion_tap(window, qx, qy));
        qx = ax - back.z;
        qy = ay - back.w;
      }
      const float4 q = warp::flow_at(previous, warp::motion_tap(window, qx, qy));
      before = ptx::sqrt_fast((q.z - q.x) * (q.z - q.x) + (q.w - q.y) * (q.w - q.y));
    }
    const float now = ptx::sqrt_fast(dx * dx + dy * dy);
    const float r =
        (before + kernels::kPoseEpsilon) * ptx::inverse_fast(before + now + 2.0F * kernels::kPoseEpsilon);
    // kernels::pose_time, rewritten here: nvcc does not call a constexpr host function.
    const float timed = t < 0.5F ? 2.0F * t * r : 1.0F - 2.0F * (1.0F - t) * r;
    tp = fminf(fmaxf(timed, kernels::kPoseTimeLimit), 1.0F - kernels::kPoseTimeLimit);
  }
  out[y * window.width + x] = tp;
}

// --- The largest displacements ---

constexpr int kFlowSide = 16;
static_assert(kernels::kFlowBins == kFlowSide * kFlowSide);  // a bin per thread, to clear and to add

__global__ void __launch_bounds__(kFlowSide* kFlowSide, kPixelBlocksPerSm) flow_max(FlowMaxParams p) {
  const int x = static_cast<int>(blockIdx.x * kFlowSide + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kFlowSide + threadIdx.y);
  __shared__ unsigned int bins[kernels::kFlowBins];
  const int tid = static_cast<int>(threadIdx.y * kFlowSide + threadIdx.x);
  bins[tid] = 0U;
  __syncthreads();
  if (x < p.window_width && y < p.window_height) {
    const float4 f =
        warp::flow_point(static_cast<const uint2*>(p.flow),
                         static_cast<unsigned>((p.window_y + y) * p.plane_width + p.window_x + x));
    const float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    // Same bin as kernels::flow_bin (the quarter pixel is exact in floating point).
    const float scaled = m * 4.0F;
    atomicAdd(&bins[scaled >= 255.0F ? 255 : static_cast<int>(scaled)], 1U);
  }
  __syncthreads();
  // The block's histogram is added to the pair's.
  if (bins[tid] != 0U) atomicAdd(&p.result[tid], bins[tid]);
}

// --- Launchers ---

template <bool kCubic, Law kLaw>
void run_warp(const WarpTask& w, cudaStream_t stream) {
  const dim3 block(kBlockX, kBlockY);
  const dim3 grid = grid_for(w.image.width, w.image.height, block);
  if (kLaw != Law::kPoses && w.in.pan != nullptr)
    warp_blend<kCubic, kLaw, kLaw != Law::kPoses><<<grid, block, 0, stream>>>(w);
  else
    warp_blend<kCubic, kLaw, false><<<grid, block, 0, stream>>>(w);
}

template <Law kLaw>
void run_warp(const WarpTask& w, cudaStream_t stream) {
  if (w.in.cubic)
    run_warp<true, kLaw>(w, stream);
  else
    run_warp<false, kLaw>(w, stream);
}

// The two images, of the same size: their rows start on 8 bytes when their planes do and the width is a
// multiple of four halves.
warp::Image image_of(const WarpBlendParams& p) {
  const auto address = reinterpret_cast<std::uintptr_t>(p.a) | reinterpret_cast<std::uintptr_t>(p.b);
  const bool words = address % sizeof(uint2) == 0 && p.width % 4 == 0;
  const auto inner = [words](int n, int points) {
    return words && n >= points ? static_cast<unsigned>(n - points + 1) : 0U;
  };
  return {
      p.width,           p.height,          static_cast<float>(p.width - 1), static_cast<float>(p.height - 1),
      inner(p.width, 8), inner(p.height, 4)};
}

}  // namespace

cudaError_t launch_warp_blend(const WarpBlendParams& params, cudaStream_t stream) {
  if (params.keep_poses && params.pose_field == nullptr) return cudaErrorInvalidValue;
  const float2 to_image =
      make_float2(static_cast<float>(params.width) / static_cast<float>(params.window_width),
                  static_cast<float>(params.height) / static_cast<float>(params.window_height));
  const float2 to_motion = make_float2(1.0F / to_image.x, 1.0F / to_image.y);
  const float s = params.pan_time;
  const WarpTask task{.in = params,
                      .window = window_of(params),
                      .image = image_of(params),
                      .to_image = to_image,
                      .to_motion = to_motion,
                      .pan_flow = make_float4(-s * to_motion.x, -s * to_motion.y, (1.0F - s) * to_motion.x,
                                              (1.0F - s) * to_motion.y),
                      .fade = std::log2((1.0F - params.time) / params.time)};
  if (params.keep_poses)
    run_warp<Law::kPoses>(task, stream);
  else if (params.from_middle)
    run_warp<Law::kMiddle>(task, stream);
  else
    run_warp<Law::kDirect>(task, stream);
  return cudaGetLastError();
}

cudaError_t launch_pose_field(const WarpBlendParams& params, float* out, cudaStream_t stream) {
  const dim3 block(kBlockX, kBlockY);
  pose_field<<<grid_for(params.window_width, params.window_height, block), block, 0, stream>>>(
      params, window_of(params), out);
  return cudaGetLastError();
}

cudaError_t launch_flow_max(const FlowMaxParams& params, cudaStream_t stream) {
  const dim3 block(kFlowSide, kFlowSide);
  flow_max<<<grid_for(params.window_width, params.window_height, block), block, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
