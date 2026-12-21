// RIFE's input contract: centered mod-64 padding, edge values, constant layers, and inverse crop of the
// output.
//
// WHAT THE PLAYER DOES. RIFE receives the RGB already ingested by the chain (the source's conversion, its
// matrix, its range and its chroma are the ingestion's, not RIFE's): rife_frames.comp and rife_input (CUDA)
// place a and b in the rife_geometry window, and the edge is 0 in RGB (the chain's black, kStudioBlack in
// gpu/vulkan/backend/io/slice.cpp), whatever the source's range. The output is not converted back to YUV:
// rife_crop on the RGB. The grid constants (planes 7 to 10) and the instant (plane 6) are below.
//
// Tests: tests/unit/kernels/rife_test.cpp.
#pragma once

#include <cstdint>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep
#include "kernels/spec/resample.h"

namespace kirari::kernels {

// RIFE works on dimensions that are multiples of 64 (vsmlrt.py, tilesize_requirement, for 4.25 and 4.22
// lite).
inline constexpr int kRifeAlign = 64;

// The image's window in the padded tensors.
struct RifeGeometry {
  int width = 0;  // image source
  int height = 0;
  int padded_width = 0;  // rounded up to the multiple
  int padded_height = 0;
  int left = 0;  // left edge: half of the padding, rounded down to even
  int top = 0;
};

// The window of a w × h image in a pw × ph padded tensor: left = ((pw − w) / 2) & ~1, centered like
// AddBorders, but even to keep the 4:2:0 chroma aligned. The rest of the padding goes to the right and
// bottom. The backends read it on the tensors they are given.
constexpr RifeGeometry rife_window(int width, int height, int padded_width, int padded_height) {
  return {.width = width,
          .height = height,
          .padded_width = padded_width,
          .padded_height = padded_height,
          .left = ((padded_width - width) / 2) & ~1,
          .top = ((padded_height - height) / 2) & ~1};
}

// pw = ceil(w / align) × align.
constexpr RifeGeometry rife_geometry(int width, int height, int align = kRifeAlign) {
  return rife_window(width, height, (width + align - 1) / align * align,
                     (height + align - 1) / align * align);
}

// A pw × ph tensor can receive the w × h image: multiples of 64, at least as large.
constexpr bool rife_fits(int width, int height, int padded_width, int padded_height) {
  return width > 0 && height > 0 && padded_width >= width && padded_height >= height &&
         padded_width % kRifeAlign == 0 && padded_height % kRifeAlign == 0;
}

// RIFE's v1 input (vsmlrt get_rife_input): 11 pw × ph planes, in fp16.
//   0-2: image a in RGB, 3-5: image b, 6: instant t,
//   7: X grid = 2x / (pw − 1) − 1, 8: Y grid = 2y / (ph − 1) − 1,
//   9: 2 / (pw − 1), 10: 2 / (ph − 1).
inline constexpr int kRifeInputChannels = 11;
// v2 input (vs-mlrt's rife_v2 folder): planes 0 to 6 only, the grid is computed in the graph.
inline constexpr int kRifeV2InputChannels = 7;
constexpr bool is_rife_input_planes(std::int64_t planes) {
  return planes == kRifeInputChannels || planes == kRifeV2InputChannels;
}
inline constexpr int kRifeChannelA = 0;
inline constexpr int kRifeChannelB = 3;
inline constexpr int kRifeChannelTime = 6;
inline constexpr int kRifeChannelMeshX = 7;
inline constexpr int kRifeChannelMeshY = 8;
inline constexpr int kRifeChannelStepX = 9;
inline constexpr int kRifeChannelStepY = 10;

constexpr float rife_mesh(int i, int n) {
  return 2.0F * static_cast<float>(i) / static_cast<float>(n - 1) - 1.0F;
}

constexpr float rife_mesh_step(int n) {
  return 2.0F / static_cast<float>(n - 1);
}

// Output: padded RGB → padded YUV (same conversion as at the input), then crop of the window (left, top,
// width, height).

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
