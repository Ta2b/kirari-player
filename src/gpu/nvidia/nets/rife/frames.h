// The two images of a pair and their encodings as RIFE's assembly reads them (nets/rife/glue.h): textures,
// which the card interpolates at the positions asked. Twelve bytes per pixel: the colours on ten bits each,
// then the four channels of the encoding by twos, in halves. For the blocks only: the created image is warped
// from the images themselves (nets/rife/image.h, kernels/warp/warp.h).
#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/rife/encoder.h"

namespace kirari::gpu::cuda::rife {

inline constexpr int kTextures = 3;  // the colours, the channels 0 and 1 of the encoding, 2 and 3

struct Frame {
  Encoded texels;
  std::array<cudaTextureObject_t, kTextures> textures{};
};

class Frames {
 public:
  // Two images of height × width. Null on a CUDA error.
  static std::unique_ptr<Frames> create(int height, int width, cudaError_t& error);

  const Frame& at(unsigned slot) const { return frames_[slot]; }

 private:
  Frames() = default;

  Textures textures_;
  std::array<Frame, 2> frames_;
};

}  // namespace kirari::gpu::cuda::rife
