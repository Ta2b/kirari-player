// Tensors resident on a backend's device: what engines (backend.h) and kernels (kernel_ops.h) read and write.
#pragma once

#include <array>
#include <cstdint>

namespace kirari::gpu {

enum class TensorType : std::uint8_t { F32, F16, U8, I8 };

// NCHW shape.
struct Shape {
  std::array<std::int64_t, 4> dims{};
  friend bool operator==(const Shape&, const Shape&) = default;
};

// The dense size of a tensor, the same bound for all backends: each dimension in [1, 2^24], at most 2^32
// elements. 0: shape refused or unknown type.
inline constexpr std::int64_t kMaxTensorDim = std::int64_t{1} << 24;
inline constexpr std::uint64_t kMaxTensorElements = std::uint64_t{1} << 32;
constexpr std::uint64_t tensor_element_bytes(TensorType type) {
  switch (type) {
    case TensorType::F32:
      return 4;
    case TensorType::F16:
      return 2;
    case TensorType::U8:
    case TensorType::I8:
      return 1;
  }
  return 0;
}
constexpr std::uint64_t dense_tensor_bytes(TensorType type, const Shape& shape) {
  std::uint64_t count = 1;
  for (const std::int64_t d : shape.dims) {
    if (d <= 0 || d > kMaxTensorDim) return 0;
    count *= static_cast<std::uint64_t>(d);
    if (count > kMaxTensorElements) return 0;
  }
  return count * tensor_element_bytes(type);
}

// Tensor resident on the backend's device. Does not necessarily own its memory.
struct Tensor {
  TensorType type = TensorType::F16;
  Shape shape;
  std::uintptr_t handle = 0;  // CUdeviceptr, VkBuffer…
  std::uint64_t offset = 0;
};

// The planes [first, first + count) of a tensor 1 × C × h × w, which follow each other in its memory.
inline Tensor channel_slice(const Tensor& whole, std::int64_t first, std::int64_t count) {
  Tensor slice = whole;
  const std::int64_t plane = whole.shape.dims[2] * whole.shape.dims[3];
  slice.shape.dims[1] = count;
  slice.offset += static_cast<std::uint64_t>(first * plane) * tensor_element_bytes(whole.type);
  return slice;
}

// Memory of a tensor allocated by Backend::alloc_tensor, freed at its destruction; it must be destroyed
// before the Backend that allocated it.
class TensorBuffer {
 public:
  virtual ~TensorBuffer() = default;
  virtual const Tensor& tensor() const = 0;
};

}  // namespace kirari::gpu
