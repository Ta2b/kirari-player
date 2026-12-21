// The bench variables of the CUDA kernels (bench_env.h).
#include "app/play/player/bench_env.h"

#include <array>
#include <cstdlib>

namespace kirari::app::play {

std::span<const BenchVariable> cuda_bench_variables() {
  // Each one read where the CUDA backend reads it (src/gpu/nvidia); the presentation and Vulkan variables do
  // not change the CUDA kernels, and KIRARI_AB_GMFSS_PACKED_SPLATS only changes the playback stage, which
  // the verdict pass does not take.
  static const std::array variables{
      BenchVariable{"KIRARI_AB_SPAN_GATE_CAT", std::getenv("KIRARI_AB_SPAN_GATE_CAT")},  // env: bench
      BenchVariable{"KIRARI_AB_SPAN_L1_INPUT", std::getenv("KIRARI_AB_SPAN_L1_INPUT")},  // env: bench
      BenchVariable{"KIRARI_AB_SPAN_SHARP1_WINOGRAD",
                    std::getenv("KIRARI_AB_SPAN_SHARP1_WINOGRAD")},                      // env: bench
      BenchVariable{"KIRARI_AB_RIFE_TUNE", std::getenv("KIRARI_AB_RIFE_TUNE")},          // env: bench
      BenchVariable{"KIRARI_AB_WARP_PAN_ONCE", std::getenv("KIRARI_AB_WARP_PAN_ONCE")},  // env: bench
      BenchVariable{"KIRARI_AB_ORDERED_REDUCTIONS",
                    std::getenv("KIRARI_AB_ORDERED_REDUCTIONS")},                // env: bench
      BenchVariable{"KIRARI_AB_TFIX_SUMS", std::getenv("KIRARI_AB_TFIX_SUMS")},  // env: bench
      BenchVariable{"KIRARI_AB_GMFLOW_ATTN_PADDING",
                    std::getenv("KIRARI_AB_GMFLOW_ATTN_PADDING")},  // env: bench
      BenchVariable{"KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER",
                    std::getenv("KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER")},  // env: bench
      BenchVariable{"KIRARI_AB_GMFLOW_GLOBAL_PREFETCH",
                    std::getenv("KIRARI_AB_GMFLOW_GLOBAL_PREFETCH")},  // env: bench
      BenchVariable{"KIRARI_AB_GMFLOW_MLP_COMPACT96",
                    std::getenv("KIRARI_AB_GMFLOW_MLP_COMPACT96")},                            // env: bench
      BenchVariable{"KIRARI_AB_GMFLOW_MLP_PAIRS", std::getenv("KIRARI_AB_GMFLOW_MLP_PAIRS")},  // env: bench
      BenchVariable{"KIRARI_AB_GMFLOW_MLP_STRICT64",
                    std::getenv("KIRARI_AB_GMFLOW_MLP_STRICT64")},  // env: bench
      BenchVariable{"KIRARI_AB_GMFSS_FEATURE_WIDTH",
                    std::getenv("KIRARI_AB_GMFSS_FEATURE_WIDTH")},                             // env: bench
      BenchVariable{"KIRARI_AB_GMFSS_GRID_TAIL", std::getenv("KIRARI_AB_GMFSS_GRID_TAIL")},    // env: bench
      BenchVariable{"KIRARI_AB_GMFSS_SPLAT_CROP", std::getenv("KIRARI_AB_GMFSS_SPLAT_CROP")},  // env: bench
  };
  return variables;
}

std::string bench_text(std::span<const BenchVariable> variables) {
  std::string text;
  for (const BenchVariable& variable : variables) {
    if (variable.value == nullptr) continue;
    if (!text.empty()) text += ',';
    text += variable.name;
    text += '=';
    text += variable.value;
  }
  return text;
}

std::string cuda_bench_text() {
  return bench_text(cuda_bench_variables());
}

}  // namespace kirari::app::play
