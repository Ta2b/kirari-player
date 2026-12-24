// The encoder of TemporalFix on CUDA (docs/temporalfix.md), once per frame: the image that the network sees,
// kept as texels, and four convolutions of 3 × 3, the first of stride 2, from this image to four features at
// half its size, which the reduced sizes are made from (nets/tfix/frame.h). C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda::tfix {

class Encoder {
 public:
  virtual ~Encoder() = default;
  // height × width: of the image, both even. half: the frames are twice as large, and the image is the mean
  // of their pixels by fours. The weights go through stream. Null on a CUDA error, or cudaErrorInvalidValue
  // if the layers are not those above.
  static std::unique_ptr<Encoder> create(const RifeNativePiece& layers, int height, int width, bool half,
                                         cudaStream_t stream, cudaError_t& error);

  virtual std::int64_t encoded_bytes() const = 0;
  // frame: three planes in FP16. encoded: four halves per point.
  virtual cudaError_t run(cudaStream_t stream, const void* frame, std::uint32_t* colours,
                          void* encoded) const = 0;
};

}  // namespace kirari::gpu::cuda::tfix
