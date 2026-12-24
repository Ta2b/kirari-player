// The inputs of the GridNet, in GMFSS's fusion: the softmax splatting of an instant (kernels/spec/gmfss.h),
// where both sides push their image and their features by their motions, and the IFNet's image. First an
// index of the six motions: for each pixel, the sources that reach it and their weights. Then the sums, for
// some rows of an input at a time: those that a wave of layers asks for (nets/gmfss/resident.cu), or all of
// them (RTX 20). Reference: kernels/ref/gmfss.cpp, the port of softsplat.py (CuPy). C++20: read by nvcc too.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/kernels/conv/ring.h"

namespace kirari::gpu::cuda::splat {

inline constexpr int kLevels = 3;  // at one, a half and a quarter of the size of the fusion

// What a side pushes, in halves.
struct Side {
  const void* image = nullptr;                  // three planes, at the first level
  std::array<const void*, kLevels> features{};  // by groups of eight channels: [group][row][column][8]
  std::array<const void*, kLevels> motions{};   // three planes: along x, along y, metric; for an instant of 1
};

struct Index;  // of a motion (nets/gmfss/splat.cu)

class GridInputs {
 public:
  // height × width: the first level; channels: of the features of a side, at each level, by whole groups
  // of 32. Null, and error filled, if a size goes beyond what the index holds or on a CUDA error (memory).
  static std::unique_ptr<GridInputs> create(int height, int width, const std::array<int, kLevels>& channels,
                                            std::string& error);

  // The index of an instant t of [0, 1]: the first side goes there from 0, the second one from 1.
  cudaError_t index(cudaStream_t stream, const std::array<Side, 2>& sides, float t) const;
  // For the IFNet: that instant on the card, a half; and where to write its image, three planes.
  const void* instant() const { return memory_.as<char>() + counted() - sizeof(int); }
  void* middle() const { return middle_.as<void>(); }

  // Some rows of an input, from the index and what both sides push there. Input 0, from their images: sixteen
  // channels, the image of the first side, the IFNet's, the second side's, then zeros. Input 1 + level, from
  // their features: those of the first side, then those of the second.
  void fill(cudaStream_t stream, int input, const void* first, const void* second, const resident::Place& to,
            bands::Rows rows) const;
  bands::Cost cost(int input) const;

 private:
  GridInputs(int height, int width, const std::array<int, kLevels>& channels);
  Index of(int side, int level) const;
  // The bytes of what starts at zero: the counts, the crowds of each motion, then the instant.
  std::int64_t counted() const { return (counts_ + 2 * kLevels + 1) * std::int64_t{sizeof(int)}; }

  int height_, width_;
  std::array<int, kLevels> channels_;
  std::int64_t counts_ = 0;                          // of all the motions
  std::array<std::int64_t, kLevels> first_count_{};  // of the first side; the second one follows
  std::array<std::int64_t, kLevels> first_byte_{};   // of the rest of the index, likewise
  std::array<std::int64_t, kLevels> bytes_{};        // of the rest of the index of a motion
  DeviceBuffer memory_, middle_;
};

}  // namespace kirari::gpu::cuda::splat
