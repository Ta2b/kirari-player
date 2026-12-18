// What Auto takes from each NVIDIA generation: one row per generation, what the card can do for Kirari and,
// for each choice, whether it is measured or deduced. Only Ada is measured (RTX 4070 Ti, the measurement
// machine's card); the others are deduced from their architecture compared with Ada. Each card's tier stays
// that of data/gpu_tiers.toml (its FP16 matrix throughput compared with the 4070 Ti).
#pragma once

#include <optional>
#include <span>
#include <string_view>

namespace kirari::app::play {

enum class NvidiaGeneration : unsigned char { Turing, Ampere, Ada, Hopper, Blackwell };

struct GenerationRow {
  NvidiaGeneration generation;
  std::string_view name;
  std::span<const std::string_view> archs;  // "sm75", "sm86"…
  bool span_native = false;                 // native SPAN FP16 (SpanFp8Net::supported_fp16_device)
  bool gmflow_fast = false;                 // fast GMFlow's f16 kernels (nets/gmflow/pair_flow_net.cpp)
  std::string_view measured;                // what is measured on this generation
  std::string_view deduced;                 // what is deduced, and from what
};

// All generations, from the oldest to the most recent.
std::span<const GenerationRow> nvidia_generations();
// An architecture's row ("sm89"); nothing for an architecture outside the table (before Turing, unknown).
std::optional<GenerationRow> generation_of_arch(std::string_view arch);

}  // namespace kirari::app::play
