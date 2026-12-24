// The rule that keeps a SPAN kernel tried at load time against the current one (engine.cpp: the resident
// Winograd, its f16 sums around the blocks, the vertical one), without CUDA:
// tests/unit/gpu/span_kernel_trial_test.cpp. Both are timed at each load in three ABBA rounds on the trial
// image; a candidate whose sums differ is only worth its different bits if the median of its rounds is at
// least 2 % faster, 4 % for the f16 sums, otherwise the current one stays. So the card itself tells whether
// it sums in f32 at half the rate: no list of cards.
#pragma once

namespace kirari::gpu::cuda::span_trial {

// Parity of a candidate against the current path on the trial image, below which it is refused.
inline constexpr double kParityDb = 50.0;
// The candidate's median time against the reference's: at most this ratio.
inline constexpr float kRequiredRatio = 0.98F;
// That of the f16 sums around the blocks: the 3 dB they cost (docs/cuda-kernels.md) must buy more than the
// noise of a measurement. A card that sums in f32 at the full rate gains 1 to 3 % from them, and keeps the
// more faithful picture; at half the rate, it is 6 % or more.
inline constexpr float kRequiredRatioRuns = 0.96F;

struct KernelTrial {
  double db = 0.0;
  float reference_ms = 0.F, native_ms = 0.F;
  bool same_bits = false;
};

constexpr bool faster_enough(const KernelTrial& trial, float required = kRequiredRatio) {
  return trial.reference_ms > 0.F && trial.native_ms < required * trial.reference_ms;
}

}  // namespace kirari::gpu::cuda::span_trial
