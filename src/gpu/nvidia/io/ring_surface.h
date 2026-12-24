// A ring slot as seen by the CUDA kernels: the surface and its packing. The kernels write it through
// store_ring and store_ring_four (pixel_kernels.cuh), the only write functions of the ring.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

enum class RingPacking : std::uint32_t {
  Rgba16,   // RGBA16 UNORM, 8 bytes per pixel (kernels/spec/color.h, unorm16)
  Rgb10a2,  // RGB10A2 UNORM, 4 bytes per pixel (kernels/spec/ring_pack.h)
};

struct RingSurface {
  cudaSurfaceObject_t object = 0;  // 0: no slot
  RingPacking packing = RingPacking::Rgba16;
  bool dither = false;  // RGB10A2 only: fixed TPDF dithering per pixel
};

}  // namespace kirari::gpu::cuda
