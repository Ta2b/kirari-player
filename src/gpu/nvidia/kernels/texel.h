// Images of four bytes per texel in linear memory, each with the texture through which the card interpolates
// it where a kernel asks (kernels/texel.cuh): colours on ten bits each, or two halves. C++20: read by nvcc
// too.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>

#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda {

enum class Texels : std::uint8_t { kColours, kHalves };

// The texels from a row to the next one: the card takes rows of a multiple of 32 bytes.
__host__ __device__ constexpr int texel_row(int width) {
  return (width + 7) / 8 * 8;
}

class Textures {
 public:
  struct Image {
    int height = 0, width = 0;
    Texels texels = Texels::kHalves;
  };
  Textures() = default;
  ~Textures();
  Textures(const Textures&) = delete;
  Textures& operator=(const Textures&) = delete;

  // Once: the images, one after the other in memory.
  cudaError_t create(std::span<const Image> images);
  // The texels from an image to the next one, when it has this size.
  static std::size_t stride(int height, int width);

  std::uint32_t* texels(std::size_t image) const { return texels_[image]; }
  cudaTextureObject_t texture(std::size_t image) const { return textures_[image]; }

 private:
  DeviceBuffer memory_;
  std::vector<std::uint32_t*> texels_;
  std::vector<cudaTextureObject_t> textures_;
};

}  // namespace kirari::gpu::cuda
