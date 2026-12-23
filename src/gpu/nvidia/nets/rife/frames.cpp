// The memory and the textures of a pair (frames.h).
#include "gpu/nvidia/nets/rife/frames.h"

#include <cstddef>

namespace kirari::gpu::cuda::rife {

std::unique_ptr<Frames> Frames::create(int height, int width, cudaError_t& error) {
  std::unique_ptr<Frames> frames(new Frames());
  std::array<Textures::Image, std::size_t{2} * kTextures> images;
  images.fill({.height = height, .width = width, .texels = Texels::kHalves});
  images[0].texels = images[kTextures].texels = Texels::kColours;
  error = frames->textures_.create(images);
  if (error != cudaSuccess) return nullptr;
  for (std::size_t i = 0; i < 2; ++i) {
    const std::size_t first = i * kTextures;
    Frame& frame = frames->frames_[i];
    frame.texels.colours[0] = frames->textures_.texels(first);
    frame.texels.pairs[0] = frames->textures_.texels(first + 1);
    for (std::size_t k = 0; k < kTextures; ++k) frame.textures[k] = frames->textures_.texture(first + k);
  }
  return frames;
}

}  // namespace kirari::gpu::cuda::rife
