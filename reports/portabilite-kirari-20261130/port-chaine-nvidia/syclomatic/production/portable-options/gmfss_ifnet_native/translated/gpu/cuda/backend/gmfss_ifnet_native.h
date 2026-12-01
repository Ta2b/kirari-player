#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/rife_native_net.h"

namespace kirari::gpu::cuda {

// IFNet de la fusion GMFSS. Entrées A/B et sortie en trois plans FP16, instant scalaire FP16.
class GmfssIfnetNative {
 public:
  /*
  DPCT1109:1: Virtual functions cannot be called in SYCL device code. You need to adjust the code.
  */
  virtual ~GmfssIfnetNative() = default;
  static std::unique_ptr<GmfssIfnetNative> create(const std::array<RifeNativePiece, 4>& pieces, int height,
                                                  int width, dpct::queue_ptr stream, std::string& error);
  virtual dpct::err0 run(dpct::queue_ptr stream, const void* a, const void* b, const void* time,
                         void* out) const = 0;
};

}  // namespace kirari::gpu::cuda
