// What the launches of a TemporalFix window share (docs/temporalfix.md): the frames, and the flow of the last
// block. C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/tfix/frame.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {

// The launches are captured once in a graph, while the frames change at every window: they find them in this
// table, in the memory of the card, copied before them.
struct Table {
  Frame frames[kernels::kTfixFrames];  // NOLINT(modernize-avoid-c-arrays): read in the kernels
  const void* rgb = nullptr;           // the middle frame, three planes in FP16: what the window corrects
  void* out = nullptr;
};

// The frame of the window that a support is.
__host__ __device__ constexpr int frame_of(int support) {
  return support < kernels::kTfixCenter ? support : support + 1;
}

// For each support, the flow that leads from the middle frame to it and the mask that comes with it, at half
// the size of the network's image: what the last block returned, four times smaller, enlarged, plus the flow
// that it was given.
struct LastFlow {
  static constexpr int kPoint = 32;  // bytes: sixteen halves, the flow and the mask first
  const char* table = nullptr;
  int table_height = 0, table_width = 0;
  const char* given = nullptr;  // two halves
  int step = 4;                 // bytes from a point of `given` to the next
  int height = 0, width = 0;
  float down = 0.F, across = 0.F;  // of the table, points per point

  void scale() {
    down = static_cast<float>(table_height) / static_cast<float>(height);
    across = static_cast<float>(table_width) / static_cast<float>(width);
  }
  __host__ __device__ long next_table() const {
    return static_cast<long>(table_height) * table_width * kPoint;
  }
  __host__ __device__ long next_given() const { return static_cast<long>(height) * width * step; }
};

}  // namespace kirari::gpu::cuda::tfix
