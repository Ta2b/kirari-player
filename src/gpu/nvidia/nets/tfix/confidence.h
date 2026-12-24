// The confidence of TemporalFix on CUDA (docs/temporalfix.md): how far each point of a support, once moved by
// the flow of the last block, can be trusted next to the middle frame. A kernel puts the two side by side at
// half the network's size, 25 channels per point (nets/tfix/confidence_input.cuh), another one makes the
// three convolutions (nets/tfix/confidence_head.cuh), for the six supports in a band of columns (bands.h).
// C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/tfix/bands.h"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix {

// What the head reads of the supports, but the time, the same everywhere: halves. The planes of a band have
// its columns (Band), the middle frame has them all.
struct Planes {
  const char* centre = nullptr;  // eight per point, from the column −1 on (Centre)
  char* moved = nullptr;         // eight: three colours, the flow down, four traits
  char* apart = nullptr;         // eight: |moved - centre|, and the norm of the flow for its fourth
  char* tail = nullptr;          // two: the flow across, the mask that the output adds
  long centre_row = 0;           // bytes from a row to the next
  // The same, then from a support to the next, in the planes of eight; four times less in the last one.
  long row16 = 0, next16 = 0;
  int left = -1, columns = 0;
};

class Confidence {
 public:
  virtual ~Confidence() = default;
  // head: its layers. height × width: of the network. The weights go through stream. Null on a CUDA error, or
  // cudaErrorInvalidValue if the layers are not 25 > 32 > 32 > 1 with one slope.
  static std::unique_ptr<Confidence> create(std::span<const RifeNativeConv> head, int height, int width,
                                            cudaStream_t stream, cudaError_t& error);
  // Of the planes of a band, which nobody reads after its head.
  virtual std::int64_t workspace_bytes(const Band& band) const = 0;
  // From the flow of the last block to Places::confidence, before the sigmoid, for the columns of the head's
  // strips. The middle frame is laid out before (launch_centre).
  virtual cudaError_t run(cudaStream_t stream, const Places& places, const Band& band,
                          void* workspace) const = 0;
};

}  // namespace kirari::gpu::cuda::tfix
