// The encoder of RIFE and of DistilDRBA on CUDA: four convolutions, an image in, what the assembly of the
// blocks samples out (nets/rife/frames.h, nets/drba/frames.h). One of stride 2 from the three colours to 16
// channels, two that keep them, a transposed one back to the size of the first with 4 channels, or 16 for
// DistilDRBA, which works on an image reduced first. C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda::rife {

// The texels of an image (kernels/texel.h). The channels of the encoding by twos, an image for each pair, one
// after the other in memory.
struct Encoded {
  // NOLINTBEGIN(modernize-avoid-c-arrays): read in a kernel
  std::uint32_t* colours[3] = {};
  std::uint32_t* pairs[2] = {};  // at the size of the encoding, then reduced by 2
  // NOLINTEND(modernize-avoid-c-arrays)
};

// An image to encode: three planes in FP16 at the size of window, its place in what the network reads, zeros
// around it. Even: its sides, and what is above it and at its left.
struct Source {
  const void* planes = nullptr;
  kernels::Window window;
};

class Encoder {
 public:
  virtual ~Encoder() = default;
  // height × width: of the encoding, both even. reduce: how many times larger the image is, 1 for RIFE, 4 or
  // 8 for DistilDRBA, whose colours are then also given reduced by 2 and by 4 more, and its encoding by 2.
  // The weights go through stream. Null on a CUDA error, or cudaErrorInvalidValue if the layers are not those
  // above.
  static std::unique_ptr<Encoder> create(std::span<const RifeNativeConv> layers, int height, int width,
                                         int reduce, cudaStream_t stream, cudaError_t& error);

  virtual std::int64_t workspace_bytes() const = 0;
  virtual cudaError_t run(cudaStream_t stream, const Source& image, const Encoded& to,
                          void* workspace) const = 0;
};

}  // namespace kirari::gpu::cuda::rife
