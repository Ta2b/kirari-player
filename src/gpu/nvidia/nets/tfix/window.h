// What the launches of a TemporalFix window share (docs/temporalfix.md): its frames, the middle one laid out
// for the kernels that read it point by point, and the places where each launch leaves something to the
// following ones. C++20: read by nvcc too.
#pragma once

#include <array>
#include <cstddef>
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

// For each support, one after the other, the flow that leads from the middle frame to it once a block is
// done, at the size of the input of this block: what the block returned, enlarged four times, plus the flow
// that it was given.
struct BlockFlow {
  static constexpr int kGiven = 4;  // bytes of a point: two halves
  // The output of the block that each half of a point of the table holds, −1 for a zero: the flow, its mask,
  // then, for a load of sixteen bytes, the eight features. Nobody reads those of the last block: its points
  // stop before them.
  static constexpr std::array<int, 16> kOrder{0, 1, 2, -1, -1, -1, -1, -1, 3, 4, 5, 6, 7, 8, 9, 10};
  static constexpr int kPoint = 2 * static_cast<int>(kOrder.size());  // bytes, with the features
  char* table = nullptr;
  int point = kPoint;  // bytes: all of them, or half
  int table_height = 0, table_width = 0;
  char* given = nullptr;  // null for the first block
  int height = 0, width = 0;
  float down = 0.F, across = 0.F;  // of the table, points per point

  __host__ __device__ long next_table() const {
    return static_cast<long>(table_height) * table_width * point;
  }
  __host__ __device__ long next_given() const { return static_cast<long>(height) * width * kGiven; }
};

// The middle frame at the size of the input of a block, sixteen bytes per point: halves, three colours, zero,
// four features. There is a column of zeros on each side of it.
struct Centre {
  char* points = nullptr;  // from the first of these columns on
  int height = 0, width = 0;
  int row = 0;  // bytes from a row to the next: the size of a line of the caches
};

struct Places {
  Table* table = nullptr;                             // where the engine copies it
  std::array<Centre, 2> centre;                       // for the blocks 1 and 2
  std::array<BlockFlow, kernels::kTfixLevels> flows;  // of the blocks
  void* confidence = nullptr;  // a plane in FP16 per support, of the size of the last input
  std::size_t bytes = 0;       // all of this
};
// The places of a window of height × width of the network from `zone` on, aligned to 256 bytes.
Places places_at(void* zone, int height, int width);

cudaError_t launch_centre(const Places& places, cudaStream_t stream);

}  // namespace kirari::gpu::cuda::tfix
