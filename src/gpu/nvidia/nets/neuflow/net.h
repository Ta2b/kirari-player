// NeuFlow v2 under CUDA (docs/cuda-kernels.md), in GMFlow's place in the GMFSS pair
// (nets/neuflow/pair_flow.cpp): both directions of the motion between two images, in one pass. Without
// std::expected: nvcc reads this header in C++20.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "onnx/neuflow.h"

namespace kirari::gpu::cuda {

class NeuflowNet {
 public:
  virtual ~NeuflowNet() = default;
  // height × width: the images, multiples of 32. Nothing, and error filled, if the kernels do not take the
  // weights or the size, or if memory runs out. The weights go through stream.
  static std::unique_ptr<NeuflowNet> create(const onnx::NeuflowWeights& weights, int height, int width,
                                            cudaStream_t stream, std::string& error);
  virtual std::int64_t workspace_bytes() const = 0;
  // images: [2][3][height][width] FP16 in [0, 1]. flow: [2][x, y][height][width] FP32, in pixels, from the
  // first to the second then back; it may be the images. What an image alone gives stays in the slot of its
  // place, and swapped exchanges the two slots; reuse: the first image is there already. Capturable in a CUDA
  // graph.
  virtual cudaError_t run(cudaStream_t stream, const void* images, float* flow, bool reuse,
                          bool swapped) const = 0;
};

}  // namespace kirari::gpu::cuda
