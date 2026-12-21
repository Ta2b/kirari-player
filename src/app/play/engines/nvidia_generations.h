// What Auto takes from each NVIDIA generation: one row per generation, its architectures and whether the
// native SPAN is presumed there (cuda_arch.cpp). The backend decides at creation (gpu/nvidia/card_rules.h);
// this table only lets the menu presume it before a backend opens. Each card's tier stays that of
// data/gpu_tiers.toml (its FP16 matrix throughput compared with the 4070 Ti).
#pragma once

#include <optional>
#include <span>
#include <string_view>

namespace kirari::app::play {

struct GenerationRow {
  std::span<const std::string_view> archs;  // "sm75", "sm86"…
  bool span_native = false;                 // native SPAN FP16 (SpanFp8Net::supported_fp16_device)
};

// An architecture's row ("sm89"); nothing for an architecture outside the table (before Turing, unknown).
std::optional<GenerationRow> generation_of_arch(std::string_view arch);

}  // namespace kirari::app::play
