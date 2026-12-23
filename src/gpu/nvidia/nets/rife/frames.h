// The two images of a pair and their encodings as RIFE's assembly reads them (nets/rife/glue.h): textures,
// which the card interpolates at the positions asked. Twelve bytes per pixel: the colours on ten bits each,
// then the four channels of the encoding by twos, on sixteen signed bits. For the blocks only: the created
// image is warped from the images themselves (nets/rife/image.h, kernels/warp/warp.h).
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda::rife {

inline constexpr int kTextures = 3;  // the colours, the channels 0 and 1 of the encoding, 2 and 3

// An encoding is stored over this one, clamped: the largest value seen is 7.2, on the scene of the verdict.
inline constexpr float kEncodingScale = 8.F;

// An image: the texels the encoder writes, four bytes each, row by row, and the textures they make.
struct Frame {
  std::array<std::uint32_t*, kTextures> texels{};
  std::array<cudaTextureObject_t, kTextures> textures{};
};

class Frames {
 public:
  // Two images of height × width. Null on a CUDA error.
  static std::unique_ptr<Frames> create(int height, int width, cudaError_t& error);
  ~Frames();
  Frames(const Frames&) = delete;
  Frames& operator=(const Frames&) = delete;

  const Frame& at(unsigned slot) const { return frames_[slot]; }

 private:
  Frames() = default;
  cudaError_t allocate(int height, int width);

  DeviceBuffer memory_;
  std::array<Frame, 2> frames_;
};

}  // namespace kirari::gpu::cuda::rife
