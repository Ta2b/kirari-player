// The sums of the native convolutions (native RIFE, native GMFSS, docs/engines.md) and what the tuning bench
// tolerates from one to another. Header without CUDA: the host tests read it.
#pragma once

#include <algorithm>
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

// The tuning bench compares each shape of a layer with the reference shape; the order of the sums changes
// from one to the other. It tolerates, as a fraction of the peak of the reference output, what this order
// explains: one f16 rounding per term at most in f16 (1/16), one per tap in mixed (1/32), only the output
// rounding in f32 (1/128). A layout or read defect differs by the order of the peak.
constexpr float bench_tolerance(ConvSums sums) {
  switch (sums) {
    case ConvSums::kF16:
      return 1.F / 16.F;
    case ConvSums::kMixed:
      return 1.F / 32.F;
    case ConvSums::kF32:
      return 1.F / 128.F;
  }
  return 0.F;
}

// Does a shape whose largest difference from the reference is diff, for a peak peak (at least 1e-3), differ
// too much? A non-finite difference (NaN from an unwritten output, infinity) too.
constexpr bool bench_differs(float peak, float diff, ConvSums sums) {
  return !(diff <= std::max(peak, 1e-3F) * bench_tolerance(sums));
}

}  // namespace kirari::gpu::cuda
