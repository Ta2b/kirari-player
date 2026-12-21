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
    GenerationRow{.generation = NvidiaGeneration::Turing, .archs = kTuring, .span_native = true},
    GenerationRow{.generation = NvidiaGeneration::Ampere, .archs = kAmpere, .span_native = true},
    GenerationRow{.generation = NvidiaGeneration::Ada, .archs = kAda, .span_native = true},
    GenerationRow{.generation = NvidiaGeneration::Hopper, .archs = kHopper},
    GenerationRow{.generation = NvidiaGeneration::Blackwell, .archs = kBlackwell, .span_native = true},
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
