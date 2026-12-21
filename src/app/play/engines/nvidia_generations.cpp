// The table of NVIDIA generations (nvidia_generations.h).
#include "app/play/engines/nvidia_generations.h"

#include <algorithm>
#include <array>

namespace kirari::app::play {
namespace {

constexpr std::array<std::string_view, 1> kTuring{"sm75"};
constexpr std::array<std::string_view, 3> kAmpere{"sm80", "sm86", "sm87"};
constexpr std::array<std::string_view, 1> kAda{"sm89"};
constexpr std::array<std::string_view, 1> kHopper{"sm90"};
constexpr std::array<std::string_view, 2> kBlackwell{"sm100", "sm120"};

constexpr std::array kRows{
    GenerationRow{.generation = NvidiaGeneration::Turing,
                  .name = "Turing (RTX 20; the GTX 16 goes through Vulkan)",
                  .archs = kTuring,
                  .span_native = true,
                  .measured = "nothing",
                  .deduced = "the native FP16 SPAN and the fixed native blends of Ada (mma "
                             "m16n8k8 instead of m16n8k16, synchronous copies instead of cp.async); no FP8, "
                             "no fast GMFlow (Ada kernels)"},
    GenerationRow{
        .generation = NvidiaGeneration::Ampere,
        .name = "Ampere (RTX 30, RTX A)",
        .archs = kAmpere,
        .span_native = true,
        .measured = "nothing",
        .deduced = "native FP16 SPAN (same instructions as Ada, sm 8.6 and 8.7) and the fixed native blends "
                   "of Ada; no hardware FP8, no fast GMFlow (tuned for Ada)"},
    GenerationRow{.generation = NvidiaGeneration::Ada,
                  .name = "Ada (RTX 40, RTX Ada)",
                  .archs = kAda,
                  .span_native = true,
                  .gmflow_fast = true,
                  .measured = "RTX 4070 Ti: native SPAN 9.3 ms at 1080p, fixed native blends (RIFE, GMFSS, "
                              "TemporalFix, DistilDRBA), fast GMFlow −10 %",
                  .deduced = "the other Ada cards, scaled by their throughput (data/gpu_tiers.toml)"},
    GenerationRow{.generation = NvidiaGeneration::Hopper,
                  .name = "Hopper (H100, H200)",
                  .archs = kHopper,
                  .measured = "nothing",
                  .deduced = "no native SPAN and no fast GMFlow (Ada kernels)"},
    GenerationRow{.generation = NvidiaGeneration::Blackwell,
                  .name = "Blackwell (RTX 50, RTX PRO)",
                  .archs = kBlackwell,
                  .span_native = true,
                  .measured = "nothing",
                  .deduced = "native SPAN (same instructions as Ada) and the fixed blends of Ada; no "
                             "FP8 until a measurement justifies it, no fast GMFlow (Ada kernels)"},
};

}  // namespace

std::span<const GenerationRow> nvidia_generations() {
  return kRows;
}

std::optional<GenerationRow> generation_of_arch(std::string_view arch) {
  for (const GenerationRow& row : kRows)
    if (std::ranges::find(row.archs, arch) != row.archs.end()) return row;
  return std::nullopt;
}

}  // namespace kirari::app::play
