// The table of NVIDIA generations (nvidia_generations.h).
#include "app/play/engines/nvidia_generations.h"

#include <algorithm>
#include <array>

namespace kirari::app::play {
namespace {

// The native SPAN follows SpanFp8Net::supported_fp16_device: sm 8.0 (A100) and sm 10.0 (B200) are outside
// it, their rows apart from their generation's.
constexpr std::array<std::string_view, 1> kTuring{"sm75"};
constexpr std::array<std::string_view, 1> kAmpereData{"sm80"};
constexpr std::array<std::string_view, 2> kAmpere{"sm86", "sm87"};
constexpr std::array<std::string_view, 1> kAda{"sm89"};
constexpr std::array<std::string_view, 1> kHopper{"sm90"};
constexpr std::array<std::string_view, 1> kBlackwellData{"sm100"};
constexpr std::array<std::string_view, 1> kBlackwell{"sm120"};

constexpr std::array kRows{
    GenerationRow{.archs = kTuring, .span_native = true},
    GenerationRow{.archs = kAmpereData},
    GenerationRow{.archs = kAmpere, .span_native = true},
    GenerationRow{.archs = kAda, .span_native = true},
    GenerationRow{.archs = kHopper},
    GenerationRow{.archs = kBlackwellData},
    GenerationRow{.archs = kBlackwell, .span_native = true},
};

}  // namespace

std::optional<GenerationRow> generation_of_arch(std::string_view arch) {
  for (const GenerationRow& row : kRows)
    if (std::ranges::find(row.archs, arch) != row.archs.end()) return row;
  return std::nullopt;
}

}  // namespace kirari::app::play
