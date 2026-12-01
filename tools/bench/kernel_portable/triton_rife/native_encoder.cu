// Pont de banc vers le mode FP32 compact de l'encodeur CUDA.
#include <algorithm>
#include <cstring>

#include "gpu/cuda/backend/rife_native_plan.h"

namespace rn = kirari::gpu::cuda::rife_native;
using kirari::gpu::cuda::RifeNativeSums;

extern "C" void rife_encode_pack(const void* matrix, void* packed) {
  rn::Dense w;
  w.cin = w.cout = 16;
  const auto* first = static_cast<const __half*>(matrix);
  w.w.assign(first, first + 16 * 9 * 16);
  const auto words = rn::packed_weights(w, 16);
  std::memcpy(packed, words.data(), words.size() * sizeof(words[0]));
}

extern "C" int rife_encode_native(const void* x, const void* weights, const float* bias,
                                 const float* slope, void* y, int h, int w, int stage,
                                 cudaStream_t stream) {
  const bool image = stage == 0;
  const bool output = stage == 2;
  const auto kind = image ? rn::Kind::kImage : output ? rn::Kind::kPlanes4 : rn::Kind::kSame;
  const int rows = image || output ? 1 : 2;
  const rn::Config cfg{.kc = 16, .ct = 16, .rows = rows};
  const auto launch = image || output ? rn::pick_compact_encoder(RifeNativeSums::kF32, kind, cfg)
                                      : rn::pick_for(RifeNativeSums::kF32, kind, 16, 16, rows, false);
  if (!launch) return cudaErrorInvalidValue;

  rn::Params p;
  p.in = static_cast<const __half*>(x);
  p.in_plane = 4L * h * w;
  p.ih = image ? 2 * h : h;
  p.iw = image ? 2 * w : w;
  p.in_ld = p.cin = 16;
  p.out = static_cast<__half*>(y);
  p.oh = h;
  p.ow = w;
  p.out_ld = output ? 4 : 16;
  p.out_ch = 16;
  p.w = static_cast<const uint4*>(weights);
  p.bias = bias;
  p.slope = output ? nullptr : slope;
  const int tile_h = rn::kWarps * rows;
  const dim3 grid((w + rn::kTW - 1) / rn::kTW, (h + tile_h - 1) / tile_h);
  using Rgb = rn::Geometry<3, 2, 1>;
  const auto shared = image ? std::max(Rgb::kIR * Rgb::kIC * static_cast<int>(sizeof(uint2)),
                                       tile_h * rn::kTW * 24 * static_cast<int>(sizeof(__half)))
                            : rn::smem_bytes(16, 16, 3, 1, rows);
  launch(grid, shared, stream, p);
  return cudaGetLastError();
}
