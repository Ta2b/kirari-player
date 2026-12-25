// "Fused" DistilDRBA: the network (v2 lite, three blocks at scales 16, 8 and 4) cut into four pieces (the
// encoder, one image at a time, and blocks 0 to 2, low-resolution convolutions) linked by our glue
// kernels, CUDA or Vulkan, for everything that is not a convolution (image reductions, choice of the pair's
// side, Resize, DepthToSpace, flow, grid, GridSample, Concat, masked blend). This file gives the shape of the
// split and the layout of the intermediate tensors; the kernels read it.
//
// Scales (reduce): s0, s1, s2 = 16, 8, 4. The encoder works on the images reduced by 4, like block 2.
//   - X_k: input of block k, at resolution 1/s_k of the padded image;
//   - Y_k: output of block k, 52 channels at half that resolution (before DepthToSpace);
//     Z_k (13 channels: flow 4, mask 1, attributes 8) is its DepthToSpace.
// The flow, mask and attributes of block k are doubled to enter block k + 1; those of block 2 are upscaled ×4
// to full resolution.
//
// Layout of the channels of X_1 and X_2 (109, that of the ONNX graph):
//   0-8 reduced images 0, 1, 2, 9-56 reduced encodings f0, f1, f2 (16 channels each), 57-59 warped image 1,
//   60-62 warped image of the chosen side, 63-78 warped f1, 79-94 warped f of the chosen side, 95 time,
//   96 mask, 97-104 attributes, 105-108 flow.
// X_0 (58 channels): 0-8 reduced images, 9-56 reduced encodings, 57 time.
//
// Vulkan stores all of X_0, but of X_1 and X_2 only their first 57 channels, those that do not depend on the
// instant (drba_fused_stored), the three images and their encodings each in its slot (gpu/image_ring.h). The
// encoder reads an image and writes its encoding inside X_2: they do not have to be copied.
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
inline constexpr int kDrbaFusedImages = 3;
inline constexpr int kDrbaFusedEncodeChannels = 16;
inline constexpr int kDrbaFusedImagePlanes = 9;    // three reduced RGB images
inline constexpr int kDrbaFusedEncodePlanes = 48;  // three encodings of 16 channels
inline constexpr int kDrbaFusedTimeChannel = 95;   // X_1 and X_2
// The first channels of each X_k, reduced images and encodings, that Vulkan's block heads sum once per pair:
// 48 of the 57 fixed ones, at the stride of 16 of the matrices and of Nhwc16. CUDA sums all 57 once
// (gpu/nvidia/nets/drba/glue.h).
inline constexpr int kDrbaFusedFixedChannels = 48;
// The channels of Y_2 that the end reads: the flow (Z 0-3) and the mask (Z 4), four DepthToSpace phases each,
// i.e. Y 0-19; the last block only computes those. The planes of Y_2 keep their place: that of channel c does
// not depend on the total.
inline constexpr int kDrbaFusedReadChannels = 20;

// The smallest of the three reductions, that of the encoder and of block 2.
inline constexpr int kDrbaFusedReduce = 4;

// Input reduction of block k: 16, 8, 4.
constexpr int drba_fused_reduce(int k) {
  return kDrbaFusedReduce << (2 - k);
}

// A padded size the split accepts: the residual layers of each block, at a quarter of X_k, are whole, hence a
// multiple of 4 s_0 (64).
constexpr bool drba_fused_size_valid(int height, int width) {
  if (height <= 0 || width <= 0) return false;
  constexpr int kMultiple = 4 * drba_fused_reduce(0);
  return height % kMultiple == 0 && width % kMultiple == 0;
}

// Shape of a C × H × W tensor (the batch is 1).
struct DrbaFusedDims {
  int channels = 0;
  int height = 0;
  int width = 0;
  constexpr std::int64_t elements() const { return static_cast<std::int64_t>(channels) * height * width; }
};

constexpr DrbaFusedDims drba_fused_x(int k, int height, int width) {
  const int d = drba_fused_reduce(k);
  return {k == 0 ? kDrbaFusedFirstChannels : kDrbaFusedNextChannels, height / d, width / d};
}

constexpr DrbaFusedDims drba_fused_y(int k, int height, int width) {
  const int d = 2 * drba_fused_reduce(k);
  return {kDrbaFusedOutChannels, height / d, width / d};
}

// What Vulkan keeps of X_k in planes: all of X_0, the images and the encodings of the others.
constexpr DrbaFusedDims drba_fused_stored(int k, int height, int width) {
  DrbaFusedDims x = drba_fused_x(k, height, width);
  if (k > 0) x.channels = kDrbaFusedImagePlanes + kDrbaFusedEncodePlanes;
  return x;
}

// The intermediate buffers of one execution, stored one after the other in a zone (in bytes, FP16): what is
// stored of X_k then Y_k of each block. Each start is a multiple of 256 bytes.
struct DrbaFusedLayout {
  std::array<std::size_t, kDrbaFusedBlocks> x{};
  std::array<std::size_t, kDrbaFusedBlocks> y{};
  std::size_t bytes = 0;
};

constexpr std::size_t drba_fused_align(std::size_t bytes) {
  return (bytes + 255U) / 256U * 256U;
}

constexpr DrbaFusedLayout drba_fused_layout(int height, int width) {
  DrbaFusedLayout layout;
  std::size_t at = 0;
  const auto take = [&at](std::int64_t elements) {
    const std::size_t begin = at;
    at += drba_fused_align(static_cast<std::size_t>(elements) * 2U);
    return begin;
  };
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    layout.x[i] = take(drba_fused_stored(k, height, width).elements());
    layout.y[i] = take(drba_fused_y(k, height, width).elements());
  }
  layout.bytes = at;
  return layout;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
