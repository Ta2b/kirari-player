// The performance tier of a graphics card, for automatic settings (docs/ARCHITECTURE.md). It comes from
// data/gpu_tiers.toml, embedded in the player: rules per family ("rtx 4070", "rx 7900", "arc a7"…), the first
// one that matches wins; an unknown card gets an estimate by vendor, VRAM and matrix units. These are
// estimates, which the menu lets the user change (Video > General). Nothing here changes a setting.
#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/gpu_facts.h"
#include "core/gpu_device.h"
#include "core/types.h"

namespace kirari::app::play {

enum class Tier : std::uint8_t { Economy, Fast, Normal, Quality, Ultra };
inline constexpr int kTierCount = 5;

struct TierRule {
  GpuVendor vendor = GpuVendor::Other;
  std::vector<std::string> contains;  // lower case, all required
  Tier tier = Tier::Normal;
  bool integrated = false;
  bool vulkan = false;  // ranked for Vulkan (an NVIDIA card without Tensor cores), not for CUDA
};

struct TierTable {
  std::vector<TierRule> rules;
};

// Reads a data/gpu_tiers.toml. Refusal for malformed TOML, an unknown vendor or tier, a rule without
// `contains`.
std::expected<TierTable, Refusal> parse_tier_table(std::string_view toml);
// The embedded table (the repository file data/gpu_tiers.toml).
const TierTable& builtin_tier_table();
// The raw embedded text (data/gpu_tiers.toml).
extern const std::string_view kGpuTiersToml;

struct TierEstimate {
  Tier tier = Tier::Fast;
  bool matched = false;     // a rule of the table: otherwise an estimate from the facts
  bool integrated = false;  // iGPU
  // Ranked by CUDA throughput: an NVIDIA row not marked `vulkan`, or an unknown NVIDIA card with Tensor
  // cores.
  bool cuda_ranked = false;
};

// The card's tier: a rule of the table, otherwise an estimate by vendor, VRAM, matrix units (Tensor cores,
// WMMA). The name is normalized (lowercase, without "(tm)" or "(r)").
TierEstimate estimate_tier(const TierTable& table, const GpuFacts& gpu);
inline TierEstimate estimate_tier(const GpuFacts& gpu) {
  return estimate_tier(builtin_tier_table(), gpu);
}

// Is the card's tier one lower under Vulkan? A card ranked by its CUDA throughput, above Fast.
bool lowered_under_vulkan(const TierEstimate& estimate);
// The estimated tier for the engine that plays (lowered_under_vulkan). The rows already ranked for Vulkan
// (GTX 1080 Ti, TITAN), AMD and Intel are left as they are: their Vulkan throughput against the reference
// card is not measured (docs/engines.md). The wizard, the menu and playback all take it here.
Tier estimate_for_engine(const TierTable& table, const GpuFacts& gpu, bool on_cuda);
inline Tier estimate_for_engine(const GpuFacts& gpu, bool on_cuda) {
  return estimate_for_engine(builtin_tier_table(), gpu, on_cuda);
}

// The card that renders in a machine with several, by name: the RTX, which plays with CUDA, rather than an
// integrated card or one of its tier, but not rather than a discrete card of a higher tier, which would then
// copy its frames to its own screen. Only a card the table names counts as stronger. Empty, the system's
// choice: a single card, or no RTX.
std::string preferred_card(std::span<const GpuFacts> cards);

}  // namespace kirari::app::play
