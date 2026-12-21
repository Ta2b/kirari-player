// The two precision levels of the native kernels: Balance and Quality. SPAN sums in f32 at both
// (span_variants.h); Quality also turns off the f16 sums the other networks keep for speed (strict_precision,
// docs/engines.md). A missing level gives way to Balance. The INT8 Performance level is retired: a
// play.toml that names it reads as Balance (settings_schema.cpp).
#pragma once

#include <cstdint>
#include <string_view>

namespace kirari::app::play {

enum class PrecisionTier : std::uint8_t { Balanced, Quality };
inline constexpr int kPrecisionTierCount = 2;

constexpr std::string_view name(PrecisionTier tier) {  // the play.toml key
  return tier == PrecisionTier::Quality ? "quality" : "balanced";
}

constexpr std::string_view label(PrecisionTier tier) {  // menu translation key (i18n::tr)
  return tier == PrecisionTier::Quality ? "Quality" : "Balance";
}

// What the level sums in f32, with the FP16 weights and activations. English, a translation key for the menu.
constexpr std::string_view precision_text(PrecisionTier tier) {
  return tier == PrecisionTier::Quality ? "f32 sums wherever possible" : "f32 sums for SPAN";
}

// The levels the machine can deliver: Balance always, Quality with the native SPAN kernels (span_tiers).
struct TierSupport {
  bool quality = false;
  constexpr bool has(PrecisionTier tier) const { return tier == PrecisionTier::Balanced || quality; }
  // The requested level if it is delivered, Balance otherwise.
  constexpr PrecisionTier effective(PrecisionTier tier) const {
    return has(tier) ? tier : PrecisionTier::Balanced;
  }
  friend constexpr bool operator==(const TierSupport&, const TierSupport&) = default;
};

}  // namespace kirari::app::play
