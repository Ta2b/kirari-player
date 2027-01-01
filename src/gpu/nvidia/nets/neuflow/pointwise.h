// A 1 × 1 convolution over cells or tokens for the native NeuFlow (docs/cuda-kernels.md), on the kernel of
// GMFlow's backbone (nets/gmflow/backbone.cuh). C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>
#include <string>

#include "gpu/nvidia/device_buffer.h"
#include "onnx/gmflow_backbone.h"

namespace kirari::gpu::cuda::neuflow {

class Pointwise {
 public:
  // height × width cells. Its inputs and its outputs are multiples of 64. False, and error filled, otherwise
  // or on a CUDA error. The weights go through stream.
  bool build(const onnx::GmflowConv& conv, int height, int width, cudaStream_t stream, std::string& error);
  // in: [height][width][cin] FP16; out: [height][width][cout], distinct from it.
  cudaError_t run(cudaStream_t stream, const void* in, void* out) const;

 private:
  DeviceBuffer weights_, bias_, w_scale_;
  int cin_ = 0, cout_ = 0, height_ = 0, width_ = 0;
  bool int8_ = false;
};

}  // namespace kirari::gpu::cuda::neuflow
