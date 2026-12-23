// The memory and the textures of a trio (frames.h).
#include "gpu/nvidia/nets/drba/frames.h"

#include <cstddef>
#include <vector>

namespace kirari::gpu::cuda::drba {

std::unique_ptr<Frames> Frames::create(int height, int width, cudaError_t& error) {
  // Of a frame: at the size of the encoding then at half of it, the colours and the pairs; at a quarter, the
  // colours.
  constexpr std::size_t kSize = 1 + kPairs, kFrame = 2 * kSize + 1;
  std::vector<Textures::Image> images;
  for (std::size_t i = 0; i < kImages * kFrame; ++i) {
    const std::size_t size = i % kFrame / kSize;
    images.push_back({.height = height >> size,
                      .width = width >> size,
                      .texels = i % kFrame % kSize == 0 ? Texels::kColours : Texels::kHalves});
  }
  std::unique_ptr<Frames> frames(new Frames());
  error = frames->textures_.create(images);
  if (error != cudaSuccess) return nullptr;
  for (std::size_t i = 0; i < kImages; ++i) {
    Frame& frame = frames->frames_[i];
    for (std::size_t size = 0; size < kLevels; ++size) {
      const std::size_t colours = i * kFrame + size * kSize;
      Image& image = frame.blocks[kLevels - 1 - size];
      frame.texels.colours[size] = frames->textures_.texels(colours);
      image.colours = frames->textures_.texture(colours);
      const std::size_t pairs = (size < 2 ? colours : i * kFrame) + 1;
      if (size < 2) frame.texels.pairs[size] = frames->textures_.texels(pairs);
      for (std::size_t k = 0; k < kPairs; ++k) image.encoding[k] = frames->textures_.texture(pairs + k);
    }
  }
  return frames;
}

}  // namespace kirari::gpu::cuda::drba
