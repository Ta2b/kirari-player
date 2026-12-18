// What is seen of a native GMFSS network (docs/engines.md), the fusion's GridNet or the pair: pieces whose
// sums are chosen separately (nets/gmfss/plan.cuh). Header without std::expected: it is read by nvcc in
// C++20.
#pragma once

#include <cstdint>
#include <span>

#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda {

class GmfssNativeParts {
 public:
  virtual ~GmfssNativeParts() = default;
  // The sums of each piece (precisions[piece]), the head apart; they hold for the following launches.
  virtual void use(std::span<const RifeNativePrecision> precisions) = 0;
  // Frees the weights stored for the tiles that the set sums do not use: use must not change them any more.
  virtual void trim() = 0;
  virtual std::int64_t workspace_bytes() const = 0;
};

}  // namespace kirari::gpu::cuda
