// The KIRARI_AB_ bench variables (trial_options.h, kTrialEnv) that change what the CUDA backend's kernels
// compute: the kernel verdict's key carries the ones set (engines/kernel_verdict.h), so that a bench pass is
// judged apart from playback with the default kernels.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

// A variable and its value; null: not set.
struct BenchVariable {
  std::string_view name;
  const char* value = nullptr;
};

// The variables read by the CUDA kernels, with their values in this process; read once.
std::span<const BenchVariable> cuda_bench_variables();

// "KIRARI_AB_ORDERED_REDUCTIONS=1,KIRARI_AB_TFIX_SUMS=f32": the variables set, in their order; empty if none
// is.
std::string bench_text(std::span<const BenchVariable> variables);

// bench_text of cuda_bench_variables.
std::string cuda_bench_text();

}  // namespace kirari::app::play
