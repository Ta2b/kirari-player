// Référence du banc C32. Un checkout CUDA récent fournit le résiduel dans le halo.
#include <cstring>

#include "gpu/cuda/backend/rife_native_plan.h"

#if __has_include("gpu/cuda/backend/rife_native_resident.cuh")
#include "gpu/cuda/backend/rife_native_resident.cuh"
#endif

namespace rn = kirari::gpu::cuda::rife_native;

extern "C" void rife_residual_pack(const void* weight, void* packed) {
  rn::Dense d;
  d.cout = d.cin = 32;
  const auto* first = static_cast<const __half*>(weight);
  d.w.assign(first, first + 32 * 9 * 32);
  const auto words = rn::packed_weights(d, 32);
  std::memcpy(packed, words.data(), words.size() * sizeof(words[0]));
}

extern "C" bool rife_residual_uses_halo() {
#if __has_include("gpu/cuda/backend/rife_native_resident.cuh")
  return true;
#else
  return false;
#endif
}

extern "C" int rife_residual_native(const void* input, const void* weight, const float* bias,
                                    const float* slope, void* output, int height, int width,
                                    cudaStream_t stream) {
  static constexpr int rows = 2;
  const dim3 grid((width + rn::kTW - 1) / rn::kTW, (height + rn::kWarps * rows - 1) / (rn::kWarps * rows));
  const int shared = rn::smem_bytes(32, 32, 3, 1, rows);
  rn::Params p;
  p.in = p.skip = static_cast<const __half*>(input);
  p.in_ld = p.skip_ld = p.out_ld = p.out_ch = p.cin = 32;
  p.ih = p.oh = height;
  p.iw = p.ow = width;
  p.out = static_cast<__half*>(output);
  p.w = static_cast<const uint4*>(weight);
  p.bias = bias;
  p.slope = slope;
#if __has_include("gpu/cuda/backend/rife_native_resident.cuh")
  rn::resident::launch<rows, rn::Acc::kF32>(grid, shared, stream, p);
#else
  rn::conv_kernel<32, 32, 3, 1, rows, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>
      <<<grid, rn::kThreads, shared, stream>>>(p);
#endif
  return cudaGetLastError();
}
