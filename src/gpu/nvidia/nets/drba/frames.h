// The three images of a trio and their encodings as DistilDRBA's assembly reads them (nets/drba/glue.h):
// textures, which the card interpolates at the positions asked. The colours on ten bits each, the sixteen
// channels of the encoding by twos, in halves: thirty-six bytes per point of the encoding. For the blocks
// only: the created image is warped from the images themselves (nets/rife/image.h, kernels/warp/warp.h).
#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/rife/encoder.h"

namespace kirari::gpu::cuda::drba {

inline constexpr int kPairs = 8;                // textures of an encoding
inline constexpr int kLevels = 3, kImages = 3;  // the sizes of a block's input, the coarsest first
inline constexpr int kFirstSpread = 4;          // points of the encoding for one of the first block

// An image at the size of a block.
struct Image {
  cudaTextureObject_t colours = 0;
  cudaTextureObject_t encoding[kPairs] = {};  // NOLINT(modernize-avoid-c-arrays): read in a kernel
};

struct Frame {
  rife::Encoded texels;
  // As the blocks read it. The first one has the encoding at its full size, whose points it reads by means of
  // four, at their common corner.
  std::array<Image, kLevels> blocks;
};

class Frames {
 public:
  // height × width: of the encoding, multiples of 4. Null on a CUDA error.
  static std::unique_ptr<Frames> create(int height, int width, cudaError_t& error);

  const Frame& at(unsigned slot) const { return frames_[slot]; }

 private:
  Frames() = default;

  Textures textures_;
  std::array<Frame, kImages> frames_;
};

}  // namespace kirari::gpu::cuda::drba
