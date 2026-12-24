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
  const float left = static_cast<float>(p.window_x) + 0.5F;
  const float top = static_cast<float>(p.window_y) + 0.5F;
  return {left, top, left + static_cast<float>(p.window_width - 1),
          top + static_cast<float>(p.window_height - 1)};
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
  warp::Planes images[2];
  float2 to_image;   // image pixels per pixel of the motion
  float2 to_motion;  // the inverse
  float2 first;      // where the first pixel falls in the motion, in texels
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

// The instant of the pixel in the field of launch_pose_field, bilinear between the points of the motion; (u,
// v) in texels of the motion.
__device__ __forceinline__ float pose_at(const WarpTask& w, float u, float v) {
  const int width = w.in.window_width;
  const warp::Tap t =
      warp::tap_at(0, 0, u - w.window.left, v - w.window.top, {0, 0, width, w.in.window_height});
  const float* top = w.in.pose_field + t.y0 * width;
  const float* bottom = w.in.pose_field + t.y1 * width;
  return warp::blend(__ldg(top + t.x0), __ldg(top + t.x1), __ldg(bottom + t.x0), __ldg(bottom + t.x1), t.wx,
                     t.wy);
}

__device__ __forceinline__ void store(const WarpBlendParams& p, int x, int y, float r, float g, float b) {
  if (p.surface.object != 0) {
    store_ring(p.surface, x, y, r, g, b);
    return;
  }
  auto* out = static_cast<__half*>(p.out) + (y * p.width + x);
  const std::size_t plane = static_cast<std::size_t>(p.width) * static_cast<unsigned>(p.height);
  out[0] = __float2half_rn(r);
  out[plane] = __float2half_rn(g);
  out[2 * plane] = __float2half_rn(b);
}

// The pixel of the thread, out of the special registers at each call: the reads of the images take all the
// registers of a thread, which keeps none for it.
__device__ __forceinline__ int2 own_pixel() {
  unsigned bx, by, tx, ty;
  asm volatile("mov.u32 %0, %%ctaid.x; mov.u32 %1, %%ctaid.y; mov.u32 %2, %%tid.x; mov.u32 %3, %%tid.y;"
               : "=r"(bx), "=r"(by), "=r"(tx), "=r"(ty));
  return make_int2(static_cast<int>(bx * kBlockX + tx), static_cast<int>(by * kBlockY + ty));
}

template <bool kCubic, Law kLaw, bool kPan>
__global__ void __launch_bounds__(kBlockX* kBlockY, kBlocksPerSm) warp_blend(const WarpTask w) {
  const auto [x, y] = own_pixel();
  if (x >= w.image.width || y >= w.image.height) return;
  const cudaTextureObject_t flow = w.in.motion.flow;
  const cudaTextureObject_t mask = w.in.motion.mask;
  const float px = static_cast<float>(x);
  const float py = static_cast<float>(y);
  const float u = fmaf(px, w.to_motion.x, w.first.x);
  const float v = fmaf(py, w.to_motion.y, w.first.y);
  const float2 here = w.window.clamped(u, v);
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
    const float2 there = w.window.clamped(u - ((1.0F - t) * f.x + t * f.z), v - ((1.0F - t) * f.y + t * f.w));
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
  warp::Taken<kCubic> c[2];
  warp::colours_at<kCubic>(w.image, w.images,
                           make_float4(px + w.to_image.x * f.x, py + w.to_image.y * f.y,
                                       px + w.to_image.x * f.z, py + w.to_image.y * f.w),
                           c);
  const float other = 1.0F - weight;
  const auto mixed = [&](auto a, auto b) { return warp::float_of(a) * weight + warp::float_of(b) * other; };
  const int2 to = own_pixel();
  store(w.in, to.x, to.y, mixed(c[0].r, c[1].r), mixed(c[0].g, c[1].g), mixed(c[0].b, c[1].b));
}

// --- The instant that keeps the poses ---

// keeping_poses of ref/warp.cpp at a point of the motion, whose flow is read there. The flows between the
// points are blended in FP32: where two motions are nearly nothing, the instant magnifies what the texture
// units round.
__global__ void __launch_bounds__(kBlockX* kBlockY, kBlocksPerSm)
    pose_field(const FlowPoints motion, const void* previous, const float t, float* out) {
  const int x = static_cast<int>(blockIdx.x * kBlockX + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kBlockY + threadIdx.y);
  if (x >= motion.window_width || y >= motion.window_height) return;
  const float u = static_cast<float>(x);
  const float v = static_cast<float>(y);
  const float4 f = warp::flow_point(motion, motion.flow, x, y);
  float tp = t;
#pragma unroll
  for (int k = 0; k < kernels::kPoseIterations; ++k) {
    const float4 g = warp::flow_at(motion, motion.flow, u - ((1.0F - tp) * f.x + tp * f.z),
                                   v - ((1.0F - tp) * f.y + tp * f.w));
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
        const float4 back = warp::flow_at(motion, previous, qx, qy);
        qx = ax - back.z;
        qy = ay - back.w;
      }
      const float4 q = warp::flow_at(motion, previous, qx, qy);
      before = ptx::sqrt_fast((q.z - q.x) * (q.z - q.x) + (q.w - q.y) * (q.w - q.y));
    }
    const float now = ptx::sqrt_fast(dx * dx + dy * dy);
    const float r =
        (before + kernels::kPoseEpsilon) * ptx::inverse_fast(before + now + 2.0F * kernels::kPoseEpsilon);
    // kernels::pose_time, rewritten here: nvcc does not call a constexpr host function.
    const float timed = t < 0.5F ? 2.0F * t * r : 1.0F - 2.0F * (1.0F - t) * r;
    tp = fminf(fmaxf(timed, kernels::kPoseTimeLimit), 1.0F - kernels::kPoseTimeLimit);
  }
  out[y * motion.window_width + x] = tp;
}

// --- The largest displacements ---

constexpr int kFlowSide = 16;
static_assert(kernels::kFlowBins == kFlowSide * kFlowSide);  // a bin per thread, to clear and to add

__global__ void __launch_bounds__(kFlowSide* kFlowSide, kPixelBlocksPerSm)
    flow_max(const FlowPoints motion, unsigned int* result) {
  const int x = static_cast<int>(blockIdx.x * kFlowSide + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kFlowSide + threadIdx.y);
  __shared__ unsigned int bins[kernels::kFlowBins];
  const int tid = static_cast<int>(threadIdx.y * kFlowSide + threadIdx.x);
  bins[tid] = 0U;
  __syncthreads();
  if (x < motion.window_width && y < motion.window_height) {
    const float4 f = warp::flow_point(motion, motion.flow, x, y);
    const float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    // Same bin as kernels::flow_bin (the quarter pixel is exact in floating point).
    const float scaled = m * 4.0F;
    atomicAdd(&bins[scaled >= 255.0F ? 255 : static_cast<int>(scaled)], 1U);
  }
  __syncthreads();
  // The block's histogram is added to the pair's.
  if (bins[tid] != 0U) atomicAdd(&result[tid], bins[tid]);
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
    return words && n >= points ? static_cast<float>(n - points + 2) : 0.0F;
  };
  return {.width = p.width,
          .height = p.height,
          .right = static_cast<float>(p.width - 1),
          .bottom = static_cast<float>(p.height - 1),
          .inner_right = inner(p.width, 8),
          .inner_bottom = inner(p.height, 4),
          .row = static_cast<unsigned>(p.width) / 4U};
}

warp::Planes planes_of(const void* image, int width, int height) {
  const auto* first = static_cast<const __half*>(image);
  const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(width) * height;
  return {{first, first + plane, first + 2 * plane}};
}

}  // namespace

cudaError_t launch_warp_blend(const WarpBlendParams& params, cudaStream_t stream) {
  if (params.keep_poses && params.pose_field == nullptr) return cudaErrorInvalidValue;
  const float2 to_image =
      make_float2(static_cast<float>(params.width) / static_cast<float>(params.window_width),
                  static_cast<float>(params.height) / static_cast<float>(params.window_height));
  const float2 to_motion = make_float2(1.0F / to_image.x, 1.0F / to_image.y);
  const float s = params.pan_time;
  const MotionWindow window = window_of(params);
  const WarpTask task{
      .in = params,
      .window = window,
      .image = image_of(params),
      .images = {planes_of(params.a, params.width, params.height),
                 planes_of(params.b, params.width, params.height)},
      .to_image = to_image,
      .to_motion = to_motion,
      .first = make_float2(window.left + 0.5F * to_motion.x - 0.5F, window.top + 0.5F * to_motion.y - 0.5F),
      .pan_flow =
          make_float4(-s * to_motion.x, -s * to_motion.y, (1.0F - s) * to_motion.x, (1.0F - s) * to_motion.y),
      .fade = std::log2((1.0F - params.time) / params.time)};
  if (params.keep_poses)
    run_warp<Law::kPoses>(task, stream);
  else if (params.from_middle)
    run_warp<Law::kMiddle>(task, stream);
  else
    run_warp<Law::kDirect>(task, stream);
  return cudaGetLastError();
}

cudaError_t launch_pose_field(const FlowPoints& motion, const void* previous, float time, float* out,
                              cudaStream_t stream) {
  const dim3 block(kBlockX, kBlockY);
  pose_field<<<grid_for(motion.window_width, motion.window_height, block), block, 0, stream>>>(
      motion, previous, time, out);
  return cudaGetLastError();
}

cudaError_t launch_flow_max(const FlowPoints& motion, unsigned int* result, cudaStream_t stream) {
  const dim3 block(kFlowSide, kFlowSide);
  flow_max<<<grid_for(motion.window_width, motion.window_height, block), block, 0, stream>>>(motion, result);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
