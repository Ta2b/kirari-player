// Un tenseur du backend CUDA lu par ses étages : son adresse sur l'appareil, ses dimensions et les formes
// qu'ils attendent (plans FP16, image RGB de la chaîne).
#pragma once

#include <cstdint>

#include "gpu/tensor.h"

namespace kirari::gpu::cuda {

// L'adresse sur l'appareil : handle + offset.
inline void* tensor_address(const Tensor& tensor) {
  return reinterpret_cast<void*>(tensor.handle + tensor.offset);  // NOLINT(performance-no-int-to-ptr)
}

inline int width_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[3]);
}

inline int height_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[2]);
}

// FP16 1 × channels × h × w, non vide ; channels 0 : quelconque.
inline bool fp16_planes(const Tensor& tensor, std::int64_t channels) {
  return tensor.type == TensorType::F16 && tensor.handle != 0 && tensor.shape.dims[0] == 1 &&
         (channels == 0 || tensor.shape.dims[1] == channels) && tensor.shape.dims[1] > 0 &&
         tensor.shape.dims[2] > 0 && tensor.shape.dims[3] > 0;
}

// L'image RGB planaire 1 × 3 × height × width de la chaîne, en FP16.
inline bool rgb_tensor(const Tensor& tensor, int width, int height) {
  return tensor.type == TensorType::F16 && tensor.shape.dims[0] == 1 && tensor.shape.dims[1] == 3 &&
         tensor.shape.dims[2] == height && tensor.shape.dims[3] == width && tensor.handle != 0;
}

}  // namespace kirari::gpu::cuda
