// The sums of TemporalFix's native convolutions (nets/tfix, docs/temporalfix.md); every other network sums in
// FP32. Header without CUDA: the host tests read it.
#pragma once

#include <cstdint>

namespace kirari::gpu::cuda {

// The sums of the convolutions: f16 (the full tensor core throughput of GeForce cards), mixed (each tap in
// f16, the taps between them in f32, at f16 throughput), f32 (half the throughput on GeForce).
enum class ConvSums : std::uint8_t { kF16, kMixed, kF32 };

}  // namespace kirari::gpu::cuda
