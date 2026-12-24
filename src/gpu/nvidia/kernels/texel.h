// Images in linear memory, each with the texture through which the card interpolates it where a kernel asks
// (kernels/texel.cuh): a word per texel, colours on ten bits each or two halves; two words, colours in
// halves; or a half alone. C++20: read by nvcc too.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>

#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda {

enum class Texels : std::uint8_t { kColours, kHalves, kColoursInHalves, kOneHalf };
__host__ __device__ constexpr int texel_bytes(Texels texels) {
  return texels == Texels::kColoursInHalves ? 8 : texels == Texels::kOneHalf ? 2 : 4;
}
// What a fetch reads past the borders: their texels again, or zeros.
enum class Outside : std::uint8_t { kRepeated, kZeros };

// The texels from a row to the next one: the card takes rows of a multiple of 32 bytes.
__host__ __device__ constexpr int texel_row(int width, Texels texels = Texels::kHalves) {
  const int step = texels == Texels::kOneHalf ? 16 : 8;
  return (width + step - 1) / step * step;
}

// A texture on texels of the caller, whose address is a multiple of 512 bytes. To destroy.
struct TexelImage {
  int height = 0, width = 0;
  Texels texels = Texels::kHalves;
  bool operator==(const TexelImage&) const = default;
};
cudaError_t texture_on(const void* texels, const TexelImage& image, Outside outside, cudaTextureObject_t& to);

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

// The textures of images that others own, each made the first time it is asked for: launches go round the
// same few images. That of a freed image serves again if another of the same size takes its place in memory.
class KeptTextures {
 public:
  KeptTextures() = default;
  ~KeptTextures() { clear(); }
  KeptTextures(const KeptTextures&) = delete;
  KeptTextures& operator=(const KeptTextures&) = delete;

  cudaError_t on(const void* texels, const TexelImage& image, cudaTextureObject_t& to);
  void clear();  // once no launch reads them any more

 private:
  struct Kept {
    const void* texels;
    TexelImage image;
    cudaTextureObject_t texture;
  };

  std::vector<Kept> kept_;
};

}  // namespace kirari::gpu::cuda
