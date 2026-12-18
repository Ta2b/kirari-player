// A CUDA backend tensor read by its stages: its device address, its dimensions and the shapes they expect
// (FP16 planes, the chain's RGB frame).
#pragma once

#include <cstdint>

#include "gpu/tensor.h"

namespace kirari::gpu::cuda {

// The device address: handle + offset.
inline void* tensor_address(const Tensor& tensor) {
  return reinterpret_cast<void*>(tensor.handle + tensor.offset);  // NOLINT(performance-no-int-to-ptr)
}

inline int width_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[3]);
}

inline int height_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[2]);
}

// FP16 1 × channels × h × w, non-empty; channels 0: any.
inline bool fp16_planes(const Tensor& tensor, std::int64_t channels) {
  return tensor.type == TensorType::F16 && tensor.handle != 0 && tensor.shape.dims[0] == 1 &&
         (channels == 0 || tensor.shape.dims[1] == channels) && tensor.shape.dims[1] > 0 &&
         tensor.shape.dims[2] > 0 && tensor.shape.dims[3] > 0;
}

// The chain's planar RGB frame 1 × 3 × height × width, in FP16.
inline bool rgb_tensor(const Tensor& tensor, int width, int height) {
  return tensor.type == TensorType::F16 && tensor.shape.dims[0] == 1 && tensor.shape.dims[1] == 3 &&
         tensor.shape.dims[2] == height && tensor.shape.dims[3] == width && tensor.handle != 0;
}

}  // namespace kirari::gpu::cuda
