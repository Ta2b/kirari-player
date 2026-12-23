// The convolutions of a block of GMFSS's IFNet (docs/engines.md, "GMFSS's networks"): a first
// one of stride 2 and a last one, transposed, on the common kernels (kernels/conv/plan.h), and between them
// those of the interpolation networks, second convolution (kernels/conv/down.h) and residual layers
// (kernels/conv/residual.h). C++20: read by nvcc too.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda {

class GmfssIfnetBlock {
 public:
  // Channels per pixel, in halves, of its input and of its output.
  static constexpr int kPitchIn = 16;
  static constexpr int kPitchOut = 24;

  virtual ~GmfssIfnetBlock() = default;
  // height × width: of the input, multiples of 4; twice the output's. The weights go through stream, which
  // the caller waits for. Null, and error filled, if a layer goes beyond what the kernels do or on a CUDA
  // error.
  static std::unique_ptr<GmfssIfnetBlock> create(const RifeNativePiece& piece, int height, int width,
                                                 cudaStream_t stream, std::string& error);
  // Of the output of the first convolution, which run keeps where it is told.
  virtual std::size_t work_bytes() const = 0;
  virtual cudaError_t run(cudaStream_t stream, const void* in, void* work, void* out) const = 0;
};

}  // namespace kirari::gpu::cuda
