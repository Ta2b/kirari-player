// Debanding of a source's RGB image, at its size, before SPAN (KernelOps::deband): inspired by libplacebo's
// pl_shader_deband (one iteration), but with integer offsets, a fixed noise per pixel, no grain and no
// bilinear read, like its reference kernels/ref/deband.cpp and the Vulkan shader. Done once per source
// instead of on each frame presented in 4K, and before the network sharpens the steps of an 8-bit gradient.
#pragma once

#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// libplacebo's radius and threshold (pl_deband_default_params: 16 pixels, 3 / 1000 of the code): a pixel
// takes the mean of four points drawn within its radius as long as it stays below the threshold, channel by
// channel; a real line differs more and stays sharp.
inline constexpr float kDebandRadius = 16.0F;
inline constexpr float kDebandThreshold = 3.0F / 1000.0F;

struct DebandParams {
  const void* in = nullptr;  // 1 × 3 × height × width, FP16, values in [0, 1]
  void* out = nullptr;       // same shape, distinct from in
  int width = 0;
  int height = 0;
};

cudaError_t launch_deband(const DebandParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
