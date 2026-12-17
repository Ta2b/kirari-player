// The performance tier of a graphics card, for automatic settings (docs/ARCHITECTURE.md). It comes from
// data/gpu_tiers.toml, embedded in the player: rules per family ("rtx 4070", "rx 7900", "arc a7"…), the first
// one that matches wins; an unknown card gets an estimate by vendor, VRAM and matrix units. These are
// estimates, which the menu lets the user change (Video > General). Nothing here changes a setting.
#pragma once

#include <cstdint>
#include <expected>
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
  std::vector<std::string> contains;  // en minuscules, toutes requises
  Tier tier = Tier::Normal;
  bool integrated = false;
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
};

// The card's tier: a rule of the table, otherwise an estimate by vendor, VRAM, matrix units (Tensor cores,
// WMMA). The name is normalized (lowercase, without "(tm)" or "(r)").
TierEstimate estimate_tier(const TierTable& table, const GpuFacts& gpu);
inline TierEstimate estimate_tier(const GpuFacts& gpu) {
  return estimate_tier(builtin_tier_table(), gpu);
}

}  // namespace kirari::app::play
