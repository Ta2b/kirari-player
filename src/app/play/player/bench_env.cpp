// The bench variables set in this process (bench_env.h).
#include "app/play/player/bench_env.h"

#include <array>
#include <cstdlib>

namespace kirari::app::play {

std::span<const BenchVariable> cuda_bench_variables() {
  // Each one read where the CUDA backend reads it (src/gpu/nvidia); the presentation and Vulkan variables do
  // not change the CUDA kernels.
  static const std::array variables{
      BenchVariable{"KIRARI_AB_SPAN_GATE_CAT", std::getenv("KIRARI_AB_SPAN_GATE_CAT")},  // env: bench
      BenchVariable{"KIRARI_AB_SPAN_DIRECT_GATE_CAT",
                    std::getenv("KIRARI_AB_SPAN_DIRECT_GATE_CAT")},                      // env: bench
      BenchVariable{"KIRARI_AB_SPAN_L1_INPUT", std::getenv("KIRARI_AB_SPAN_L1_INPUT")},  // env: bench
      BenchVariable{"KIRARI_AB_SPAN_SHARP1_WINOGRAD",
                    std::getenv("KIRARI_AB_SPAN_SHARP1_WINOGRAD")},  // env: bench
      BenchVariable{"KIRARI_AB_ORDERED_REDUCTIONS",
                    std::getenv("KIRARI_AB_ORDERED_REDUCTIONS")},  // env: bench
  };
  return variables;
}

std::span<const BenchVariable> other_bench_variables() {
  static const std::array variables{
      BenchVariable{"KIRARI_AB_VK_F16P_FLUSH", std::getenv("KIRARI_AB_VK_F16P_FLUSH")},      // env: bench
      BenchVariable{"KIRARI_AB_VK_ATOMIC_FLOAT", std::getenv("KIRARI_AB_VK_ATOMIC_FLOAT")},  // env: bench
      BenchVariable{"KIRARI_AB_VK_F16_DOT2", std::getenv("KIRARI_AB_VK_F16_DOT2")},          // env: bench
      BenchVariable{"KIRARI_AB_VK_RESIDENT", std::getenv("KIRARI_AB_VK_RESIDENT")},          // env: bench
      BenchVariable{"KIRARI_AB_VK_ARTCNN", std::getenv("KIRARI_AB_VK_ARTCNN")},              // env: bench
      BenchVariable{"KIRARI_AB_VK_LANE_WINO", std::getenv("KIRARI_AB_VK_LANE_WINO")},        // env: bench
      BenchVariable{"KIRARI_AB_VK_MATRIX_WINO", std::getenv("KIRARI_AB_VK_MATRIX_WINO")},    // env: bench
      BenchVariable{"KIRARI_AB_VK_MATRIX_RESIDENT",
                    std::getenv("KIRARI_AB_VK_MATRIX_RESIDENT")},                                // env: bench
      BenchVariable{"KIRARI_AB_VK_MATRIX_M8", std::getenv("KIRARI_AB_VK_MATRIX_M8")},            // env: bench
      BenchVariable{"KIRARI_AB_VK_RELAY", std::getenv("KIRARI_AB_VK_RELAY")},                    // env: bench
      BenchVariable{"KIRARI_AB_VK_PIPELINE_STATS", std::getenv("KIRARI_AB_VK_PIPELINE_STATS")},  // env: bench
      BenchVariable{"KIRARI_AB_SWAP_DEPTH", std::getenv("KIRARI_AB_SWAP_DEPTH")},                // env: bench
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

std::string all_bench_text() {
  std::string text = cuda_bench_text();
  const std::string others = bench_text(other_bench_variables());
  if (!text.empty() && !others.empty()) text += ',';
  return text + others;
}

}  // namespace kirari::app::play
