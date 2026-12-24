// The rule that keeps a SPAN kernel tried at load time (gpu/nvidia/nets/span/kernel_trial.h), without a GPU:
// a candidate with other sums is kept only when it is at least 2 % faster than the path in place, 4 % for the
// f16 sums around the blocks.
#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/span/kernel_trial.h"

using kirari::gpu::cuda::span_trial::faster_enough;
using kirari::gpu::cuda::span_trial::KernelTrial;
using kirari::gpu::cuda::span_trial::kRequiredRatioRuns;

TEST_CASE("SPAN trial: the vertical Winograd is set aside when it is not faster", "[gpu][span_trial]") {
  CHECK_FALSE(faster_enough(KernelTrial{.db = 60, .reference_ms = 5.0F, .native_ms = 5.1F}));
  CHECK_FALSE(faster_enough(KernelTrial{.db = 60, .reference_ms = 5.0F, .native_ms = 5.0F}));
  CHECK_FALSE(faster_enough(KernelTrial{.db = 60, .reference_ms = 5.0F, .native_ms = 4.95F}));
}

TEST_CASE("SPAN trial: a gain of 2 % or more keeps the candidate", "[gpu][span_trial]") {
  CHECK(faster_enough(KernelTrial{.db = 60, .reference_ms = 5.0F, .native_ms = 4.8F}));
  CHECK(faster_enough(KernelTrial{.db = 55, .reference_ms = 8.3F, .native_ms = 7.0F}));
}

TEST_CASE("SPAN trial: the f16 sums around the blocks have to gain 4 %", "[gpu][span_trial]") {
  // b5f48 at 1080p on an L4: at the full rate of f32, then at half of it.
  CHECK_FALSE(
      faster_enough(KernelTrial{.db = 62, .reference_ms = 7.04F, .native_ms = 6.86F}, kRequiredRatioRuns));
  CHECK(faster_enough(KernelTrial{.db = 62, .reference_ms = 7.63F, .native_ms = 6.86F}, kRequiredRatioRuns));
}

TEST_CASE("SPAN trial: a reference without a time keeps the direct path", "[gpu][span_trial]") {
  CHECK_FALSE(faster_enough(KernelTrial{.db = 60, .reference_ms = 0.F, .native_ms = 0.F}));
}
