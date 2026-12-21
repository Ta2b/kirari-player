// "Fused" RIFE: the network cut into small pieces (the encoder and blocks 0 to N-1, low-resolution
// convolutions) linked by our glue kernels, CUDA or Vulkan, for everything that works at full resolution
// (DepthToSpace, Resize, flow, grid, GridSample, Concat, masked blend). This file gives the shape of the
// split and the layout of the intermediate tensors; the kernels and their CPU reference
// (kernels/ref/rife_fused.h) read it.
//
// Block k of the network (RIFE 4.22 lite: 4 blocks; 4.25: 5) receives input X_k at resolution 1/d_k of the
// padded image (input Resize of scale 1/d_k) and outputs Y_k, 52 channels at half that resolution (before the
// DepthToSpace); the DepthToSpace's output, Z_k (13 channels: flow 4, mask 1, attributes 8), gets back to
// full resolution through a Resize of factor d_k (none for the last block, d = 1). A block's input reduction
// and output upscale are therefore the same d_k (8, 8, 4, 2, 1 for 4.25; 8, 4, 2, 1 for 4.22 lite). In
// between, the block's convolutions work at 1/(4 d_k): two stride-2 convolutions, then a transposed one that
// goes back up to 1/(2 d_k).
//
// Layout of the 28 channels of X_k, k ≥ 1 (that of the ONNX graph):
//   0-2 warped image A, 3-5 warped image B, 6-9 warped encoding of A, 10-13 warped encoding of B,
//   14 instant, 15 mask, 16-23 attributes (these three from block k-1), 24-27 accumulated flow × (1/d_k).
// X_0 has 15 channels: images A and B, encodings of A and B, instant, without warp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep
#include "kernels/spec/warp.h"

namespace kirari::kernels {

inline constexpr int kFusedMaxBlocks = 5;
inline constexpr int kFusedInputPlanes = 11;    // RIFE v1's input (kernels/spec/rife.h)
inline constexpr int kFusedEncodePlanes = 8;    // encoding of A (4 planes) then of B (4 planes)
inline constexpr int kFusedFirstChannels = 15;  // channels of X_0
inline constexpr int kFusedNextChannels = 28;   // channels of X_k, k ≥ 1
inline constexpr int kFusedOutChannels = 52;    // channels of Y_k, before DepthToSpace
inline constexpr int kFusedFlowChannels = 4;
inline constexpr int kFusedAttributeChannels = 9;  // mask then 8 attributes

// The split: number of blocks and input reduction of each.
struct RifeFusedPlan {
  int blocks = 0;
  std::array<int, kFusedMaxBlocks> reduce{};
  friend bool operator==(const RifeFusedPlan&, const RifeFusedPlan&) = default;
};

// The final warp of both images (the end of the network, image only) follows RifeWarp (spec/warp.h); the glue
// between blocks stays bilinear, like the graph.

// The strongest input reduction of a block: the first block of RIFE 4.25 and 4.22 lite works at 1/8.
inline constexpr int kFusedMaxReduce = 8;

// A split the kernels can do: 2 to 5 blocks, reduction 8, 4, 2 or 1 (powers of two), the first at least 2
// (X_0 is a 2 × 2 mean), the last 1 (Z at full resolution).
constexpr bool rife_fused_plan_valid(const RifeFusedPlan& plan) {
  if (plan.blocks < 2 || plan.blocks > kFusedMaxBlocks) return false;
  for (int k = 0; k < plan.blocks; ++k) {
    const int d = plan.reduce[static_cast<std::size_t>(k)];
    if (d < 1 || d > kFusedMaxReduce || (d & (d - 1)) != 0) return false;
  }
  return plan.reduce[0] >= 2 && plan.reduce[static_cast<std::size_t>(plan.blocks - 1)] == 1;
}

// A padded size the split accepts: each block's convolutions fit exactly (height and width multiples of 4
// d_k), so each Y_k is whole. With RIFE's padding (64), any size works.
constexpr bool rife_fused_size_valid(const RifeFusedPlan& plan, int height, int width) {
  if (!rife_fused_plan_valid(plan) || height <= 0 || width <= 0) return false;
  for (int k = 0; k < plan.blocks; ++k) {
    const int d = 4 * plan.reduce[static_cast<std::size_t>(k)];
    if (height % d != 0 || width % d != 0) return false;
  }
  return true;
}

constexpr int rife_fused_block_channels(int k) {
  return k == 0 ? kFusedFirstChannels : kFusedNextChannels;
}

// Shape of a C × H × W tensor (the batch is 1).
struct FusedDims {
  int channels = 0;
  int height = 0;
  int width = 0;
  constexpr std::int64_t elements() const { return static_cast<std::int64_t>(channels) * height * width; }
};

constexpr FusedDims rife_fused_x(const RifeFusedPlan& plan, int k, int height, int width) {
  const int d = plan.reduce[static_cast<std::size_t>(k)];
  return {rife_fused_block_channels(k), height / d, width / d};
}

constexpr FusedDims rife_fused_y(const RifeFusedPlan& plan, int k, int height, int width) {
  const int d = 2 * plan.reduce[static_cast<std::size_t>(k)];
  return {kFusedOutChannels, height / d, width / d};
}

// The intermediate buffers of one execution, stored one after the other in a zone (in bytes, FP16): the
// pair's encoding, then X_k and Y_k of each block. Each start is a multiple of 256 bytes.
struct RifeFusedLayout {
  std::size_t encode = 0;
  std::array<std::size_t, kFusedMaxBlocks> x{};
  std::array<std::size_t, kFusedMaxBlocks> y{};
  std::size_t bytes = 0;
};

constexpr std::size_t fused_align(std::size_t bytes) {
  return (bytes + 255U) / 256U * 256U;
}

// Channels stored per pixel of a tensor of C channels in HWC8 format (FP16, that of the native blocks): C
// rounded up to the multiple of 8 (15 → 16, 28 → 32, 52 → 56).
constexpr int rife_fused_hwc8_pitch(int channels) {
  return (channels + 7) / 8 * 8;
}

// Channels of an X_k stored in Nhwc16 (Vulkan, read without a copy by the block's head): C rounded up to the
// multiple of 16 (15 → 16, 28 → 32).
constexpr int rife_fused_nhwc16_pitch(int channels) {
  return (channels + 15) / 16 * 16;
}

// The buffers a backend never touches, left out of the layout (the native CUDA blocks, nets/rife/engine.cpp):
// x_pitch[k] > 0 stores X_k at that many values per pixel (the last block computed on the fly only keeps its
// accumulated flow), < 0 does not store it (a block before computed on the fly writes nothing there); y_last
// leaves out the Y of the last block, whose last layer does the end without writing it.
struct RifeFusedUnused {
  std::array<int, kFusedMaxBlocks> x_pitch{};
  bool y_last = false;
};

// hwc8: X_k and Y_k stored per pixel with stride rife_fused_hwc8_pitch (the native blocks, nets/rife/net.h),
// otherwise in planes. x_nhwc16: the space of X_k counted with stride rife_fused_nhwc16_pitch. y_pitch > 0:
// that of Y_k, except for the last block, counted at that many values per pixel of Y (Vulkan, stored by
// phase). unused: the buffers left out; an empty one starts where the next begins.
constexpr RifeFusedLayout rife_fused_layout(const RifeFusedPlan& plan, int height, int width,
                                            bool hwc8 = false, bool x_nhwc16 = false,
                                            std::int64_t y_pitch = 0, const RifeFusedUnused& unused = {}) {
  RifeFusedLayout layout;
  std::size_t at = 0;
  const auto take = [&at](std::int64_t elements) {
    const std::size_t begin = at;
    at += fused_align(static_cast<std::size_t>(elements) * 2U);
    return begin;
  };
  layout.encode = take(std::int64_t{kFusedEncodePlanes} * height * width);
  for (int k = 0; k < plan.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    FusedDims x = rife_fused_x(plan, k, height, width);
    FusedDims y = rife_fused_y(plan, k, height, width);
    if (hwc8) {
      x.channels = rife_fused_hwc8_pitch(x.channels);
      y.channels = rife_fused_hwc8_pitch(y.channels);
    }
    if (x_nhwc16) x.channels = rife_fused_nhwc16_pitch(x.channels);
    if (y_pitch > 0 && k + 1 < plan.blocks) y.channels = static_cast<int>(y_pitch);
    if (unused.x_pitch[i] != 0) x.channels = unused.x_pitch[i] > 0 ? unused.x_pitch[i] : 0;
    if (unused.y_last && k + 1 == plan.blocks) y.channels = 0;
    layout.x[i] = take(x.elements());
    layout.y[i] = take(y.elements());
  }
  layout.bytes = at;
  return layout;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
