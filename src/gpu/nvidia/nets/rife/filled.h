// An input of RIFE or of DistilDRBA as the backend filled it (KernelOps::rife_input, rife_frames): what an
// engine knows of its two images besides its planes.
#pragma once

#include <array>

#include "gpu/tensor.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda::rife {

struct Filled {
  kernels::Window window;        // of the images in the input
  std::array<Tensor, 2> frames;  // where they are, if not in its planes: handles that are not null
  bool in_place() const { return frames[0].handle != 0; }
};

}  // namespace kirari::gpu::cuda::rife
