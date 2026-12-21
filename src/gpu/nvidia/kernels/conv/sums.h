// The sums of the native convolutions (native RIFE, native GMFSS, docs/engines.md). Header without CUDA: the
// host tests read it.
#pragma once

#include <cstdint>

namespace kirari::gpu::cuda {

// The sums of the convolutions: f16 (the full tensor core throughput of GeForce cards), mixed (each tap in
// f16, the taps between them in f32, at f16 throughput), f32 (half the throughput on GeForce).
enum class ConvSums : std::uint8_t { kF16, kMixed, kF32 };
// The sums of the layers of a piece: the head (the last layer of a RIFE block, the encoding of its encoder; a
// layer that writes an output of a GMFSS network) can sum more finely than the others.
struct RifeNativePrecision {
  ConvSums body = ConvSums::kF16;
  ConvSums head = ConvSums::kF16;
};

}  // namespace kirari::gpu::cuda
