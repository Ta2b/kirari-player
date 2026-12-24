// The KIRARI_AB_ bench variables (trial_options.h, kTrialEnv): all of them for the log and the report, and
// those that change what the CUDA backend's kernels compute. The kernel verdict's key carries the latter
// (engines/kernel_verdict.h), so that a bench pass is judged apart from playback with the default kernels.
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

// The others: the presentation's and the Vulkan backend's.
std::span<const BenchVariable> other_bench_variables();

// "KIRARI_AB_SPAN_L1_INPUT=0,KIRARI_AB_ORDERED_REDUCTIONS=1": the variables set, in their order; empty if
// none is.
std::string bench_text(std::span<const BenchVariable> variables);

// bench_text of cuda_bench_variables.
std::string cuda_bench_text();
// bench_text of every variable.
std::string all_bench_text();

}  // namespace kirari::app::play
