// The steps of a batch of GMFSS splats (nets/gmfss/backend.cpp, soft_splat): how many FP32 sum planes of each
// job go in one step, so that a step's sums stay in half the L2 on a card that has at least 32 MB of it.
// Pure, tested without a GPU (tests/unit/gpu/gmfss_stage_test.cpp).
#pragma once

#include <cstddef>
#include <span>

namespace kirari::gpu::cuda::gmfss_splat {

inline constexpr std::size_t kAlignment = 256;
inline constexpr std::size_t kChannelsPerPass = 4;  // the four planes in splat_all's shared memory

constexpr std::size_t aligned_bytes(std::size_t bytes) {
  return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

// Number of channels in a step, or zero if the cache cannot even hold one complete pass. The last step can be
// incomplete, as in the ordinary splat.
constexpr int stage_channels(std::size_t plane, int channels, std::size_t budget) {
  if (plane == 0 || channels <= 0) return 0;
  const std::size_t slots = (budget / kAlignment * kAlignment) / sizeof(float) / plane;
  if (slots <= 1) return 0;
  const std::size_t usable = slots - 1;
  if (static_cast<std::size_t>(channels) <= usable) return channels;
  return static_cast<int>(usable / kChannelsPerPass * kChannelsPerPass);
}

// The channels of each step of job i (planes[i]: its plane in samples, channels[i]: its pushed planes) into
// steps[i]: within budget when budget is not zero and a complete pass of every job fits there; otherwise each
// job whole, one step per job on a buffer the size of the largest, rather than the whole batch at once (1.8
// GiB of sums for a 1920 × 1088 fusion). Returns whether the steps stay in L2. A job without a channel keeps
// 0.
constexpr bool stage_jobs(std::span<const std::size_t> planes, std::span<const int> channels,
                          std::size_t budget, std::span<int> steps) {
  bool in_l2 = budget != 0;
  for (std::size_t i = 0; i < channels.size() && in_l2; ++i) {
    steps[i] = stage_channels(planes[i], channels[i], budget);
    in_l2 = steps[i] != 0;
  }
  if (in_l2) return true;
  for (std::size_t i = 0; i < channels.size(); ++i) steps[i] = channels[i] > 0 ? channels[i] : 0;
  return false;
}

}  // namespace kirari::gpu::cuda::gmfss_splat
