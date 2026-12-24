// The native FP16 SPAN judged on the card at load time (docs/cuda-kernels.md): its kernels are also compiled
// for the RTX 50 without ever having run there in front of us. A test frame goes through the loaded network;
// the top-left corner of its output is compared with the CPU f32 SPAN (span_fp8::forward), a computation
// written separately, on the same crop. Below kNativeCheckDb, loading is refused and the player moves to the
// next SPAN variant (load_span, app/play/live/chain_setup.cpp).
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "core/types.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/span_fp8/package.h"

namespace kirari::gpu::cuda {

// The FP16 reference of the kernels matches FP32 at 78.8 dB (docs/cuda-kernels.md); the FP8 network stays
// around 50 dB. The native kernels sum in f16, like TensorRT FP16: expected between the two (the rounding of
// an f16 sum is much finer than that of E4M3), to check at the first bench (--compare). Wrong kernels on an
// architecture fall much lower.
inline constexpr double kNativeCheckDb = 50.0;
// Side of the judged input crop: 64 pixels, a half plane of 32 of which a b5f48 keeps 15 exact rows.
inline constexpr int kNativeCheckSide = 64;

// The test frame at pixel (x, y) of plane c, before FP16 rounding: ramps, waves and steps, in [0, 1].
float native_check_pattern(int c, int y, int x);

// The judged crop and the processor's computation of it: the same for every kernel a load tries.
struct NativeReference {
  int side = 0;   // of the input crop
  int exact = 0;  // side of the output corner the crop computes like the whole frame; 0: frame too small
  std::vector<std::uint16_t> crop;  // 3 × side × side, FP16
  std::vector<float> output;        // 3 × 2·side × 2·side
};
NativeReference native_reference(const span_fp8::Package& package, int height, int width);

// net is created for height × width, its area bound. Returns the PSNR (peak 1) of the card's output against
// the reference, nullopt if the frame is too small for a crop to keep an exact pixel; refusal
// VendorCallFailed if a CUDA call fails, or if the output differs (below kNativeCheckDb, or not finite).
std::expected<std::optional<double>, Refusal> check_native(SpanFp8Net& net, const NativeReference& reference,
                                                           int height, int width);

}  // namespace kirari::gpu::cuda
