// Images in linear memory, each with the texture through which the card interpolates it where a kernel asks
// (kernels/texel.cuh): a word per texel, colours on ten bits each or two halves; or two words, colours in
// halves. C++20: read by nvcc too.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>

#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda {

enum class Texels : std::uint8_t { kColours, kHalves, kColoursInHalves };
__host__ __device__ constexpr int texel_words(Texels texels) {
  return texels == Texels::kColoursInHalves ? 2 : 1;
}
// What a fetch reads past the borders: their texels again, or zeros.
enum class Outside : std::uint8_t { kRepeated, kZeros };

// The texels from a row to the next one: the card takes rows of a multiple of 32 bytes.
__host__ __device__ constexpr int texel_row(int width) {
  return (width + 7) / 8 * 8;
}

// A texture on texels of the caller, whose address is a multiple of 512 bytes. To destroy.
struct TexelImage {
  int height = 0, width = 0;
  Texels texels = Texels::kHalves;
};
cudaError_t texture_on(const std::uint32_t* texels, const TexelImage& image, Outside outside,
                       cudaTextureObject_t& to);

class Textures {
 public:
  using Image = TexelImage;
  Textures() = default;
  ~Textures();
  Textures(const Textures&) = delete;
  Textures& operator=(const Textures&) = delete;

  // Once: the images, one after the other in memory.
  cudaError_t create(std::span<const Image> images);
  // The words from an image to the next one, when it has this size.
  static std::size_t stride(int height, int width, Texels texels = Texels::kHalves);

  std::uint32_t* texels(std::size_t image) const { return texels_[image]; }
  cudaTextureObject_t texture(std::size_t image) const { return textures_[image]; }

 private:
  DeviceBuffer memory_;
  std::vector<std::uint32_t*> texels_;
  std::vector<cudaTextureObject_t> textures_;
};

}  // namespace kirari::gpu::cuda
