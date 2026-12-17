// "Fused" DistilDRBA: the network (v2 lite, three blocks at scales 16, 8 and 4) cut into four pieces (the
// encoder, in a batch of three images, and blocks 0 to 2, low-resolution convolutions) linked by our glue
// kernels, CUDA or Vulkan, for everything that is not a convolution (image reductions, choice of the pair's
// side, Resize, DepthToSpace, flow, grid, GridSample, Concat, masked blend). This file gives the shape of the
// split and the layout of the intermediate tensors; the kernels read it.
//
// Scales (reduce): s0, s1, s2 = 4 t, 2 t, t for t = 4 (normal graph: 16, 8, 4) or t = 8 (flow at scale 0.5,
// 4K: 32, 16, 8). The encoder works on the images reduced by t, like block 2.
//   - X_k: input of block k, at resolution 1/s_k of the padded image;
//   - Y_k: output of block k, 52 channels at half that resolution (before DepthToSpace);
//     Z_k (13 channels: flow 4, mask 1, attributes 8) is its DepthToSpace.
// The flow, mask and attributes of block k are doubled to enter block k + 1; those of block 2 are upscaled ×t
// to full resolution.
//
// Layout of the channels of X_1 and X_2 (109, that of the ONNX graph):
//   0-8 reduced images 0, 1, 2, 9-56 reduced encodings f0, f1, f2 (16 channels each), 57-59 warped image 1,
//   60-62 warped image of the chosen side, 63-78 warped f1, 79-94 warped f of the chosen side, 95 time,
//   96 mask, 97-104 attributes, 105-108 flow.
// X_0 (58 channels): 0-8 reduced images, 9-56 reduced encodings, 57 time.
//
// The encoder's input (batch of 3 × 3 planes, the images reduced by t) and its output (3 × 16 planes) are
// addressed INSIDE X_2, at planes 0-8 and 9-56: these 57 channels do not have to be copied.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

inline constexpr int kDrbaFusedBlocks = 3;
inline constexpr int kDrbaFusedInputPlanes = 7;  // pair01 and pair12 (kernels/spec/distil_drba.h)
inline constexpr int kDrbaFusedFirstChannels = 58;
inline constexpr int kDrbaFusedNextChannels = 109;
inline constexpr int kDrbaFusedOutChannels = 52;  // channels of Y_k, before DepthToSpace
inline constexpr int kDrbaFusedEncodeChannels = 16;
inline constexpr int kDrbaFusedImagePlanes = 9;    // three reduced RGB images
inline constexpr int kDrbaFusedEncodePlanes = 48;  // three encodings of 16 channels
inline constexpr int kDrbaFusedTimeChannel = 95;   // X_1 and X_2
// The first channels of each X_k, reduced images and encodings, that the block's head sums once per pair: 48
// of the 57 fixed ones, at the stride of 16 of the matrices and of Nhwc16, like the head cache of the CUDA
// engine (nets/drba/tail.cuh).
inline constexpr int kDrbaFusedFixedChannels = 48;
// The channels of Y_2 that the end reads: the flow (Z 0-3) and the mask (Z 4), four DepthToSpace phases each,
// i.e. Y 0-19; the last block only computes those (like the CUDA engine's final projection,
// nets/drba/tail.cuh). The planes of Y_2 keep their place: that of channel c does not depend on the total.
inline constexpr int kDrbaFusedReadChannels = 20;

// The split: t, the smallest of the three reduction factors (4 or 8).
struct DrbaFusedPlan {
  int tail = 4;
  friend bool operator==(const DrbaFusedPlan&, const DrbaFusedPlan&) = default;
};

constexpr bool drba_fused_plan_valid(const DrbaFusedPlan& plan) {
  return plan.tail == 4 || plan.tail == 8;
}

// Input reduction of block k: 4 t, 2 t, t.
constexpr int drba_fused_reduce(const DrbaFusedPlan& plan, int k) {
  return plan.tail << (2 - k);
}

// A padded size the split accepts: each Y_k is whole, hence a multiple of 2 s_0 (32 or 64).
constexpr bool drba_fused_size_valid(const DrbaFusedPlan& plan, int height, int width) {
  if (!drba_fused_plan_valid(plan) || height <= 0 || width <= 0) return false;
  const int d = 2 * drba_fused_reduce(plan, 0);
  return height % d == 0 && width % d == 0;
}

// Shape of a C × H × W tensor (the batch is 1).
struct DrbaFusedDims {
  int channels = 0;
  int height = 0;
  int width = 0;
  constexpr std::int64_t elements() const { return static_cast<std::int64_t>(channels) * height * width; }
};

constexpr DrbaFusedDims drba_fused_x(const DrbaFusedPlan& plan, int k, int height, int width) {
  const int d = drba_fused_reduce(plan, k);
  return {k == 0 ? kDrbaFusedFirstChannels : kDrbaFusedNextChannels, height / d, width / d};
}

constexpr DrbaFusedDims drba_fused_y(const DrbaFusedPlan& plan, int k, int height, int width) {
  const int d = 2 * drba_fused_reduce(plan, k);
  return {kDrbaFusedOutChannels, height / d, width / d};
}

// The intermediate buffers of one execution, stored one after the other in a zone (in bytes, FP16): X_k then
// Y_k of each block. Each start is a multiple of 256 bytes.
struct DrbaFusedLayout {
  std::array<std::size_t, kDrbaFusedBlocks> x{};
  std::array<std::size_t, kDrbaFusedBlocks> y{};
  std::size_t bytes = 0;
};

constexpr std::size_t drba_fused_align(std::size_t bytes) {
  return (bytes + 255U) / 256U * 256U;
}

constexpr DrbaFusedLayout drba_fused_layout(const DrbaFusedPlan& plan, int height, int width) {
  DrbaFusedLayout layout;
  std::size_t at = 0;
  const auto take = [&at](std::int64_t elements) {
    const std::size_t begin = at;
    at += drba_fused_align(static_cast<std::size_t>(elements) * 2U);
    return begin;
  };
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    layout.x[i] = take(drba_fused_x(plan, k, height, width).elements());
    layout.y[i] = take(drba_fused_y(plan, k, height, width).elements());
  }
  layout.bytes = at;
  return layout;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
