// Dernier bloc du DistilDRBA v2 lite, du X2 HWC8 au flot et au masque HWC8.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <memory>
#include <span>

#include "gpu/cuda/backend/rife_native_net.h"

namespace kirari::gpu::cuda {

class DrbaTailNative {
 public:
  /*
  DPCT1109:1: Virtual functions cannot be called in SYCL device code. You need to adjust the code.
  */
  virtual ~DrbaTailNative() = default;

  static std::unique_ptr<DrbaTailNative> create(std::span<const RifeNativeConv> layers,
                                                dpct::queue_ptr stream, dpct::err0& error);

  static constexpr int kOutputPitch = 24;

  // reuse désigne les mêmes images, comme D6.
  virtual dpct::err0 enqueue(dpct::queue_ptr stream, const void* input, void* output, bool reuse) const = 0;
};

}  // namespace kirari::gpu::cuda
