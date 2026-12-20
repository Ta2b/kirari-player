// The three precision levels of SPAN: Performance (INT8, under Vulkan), Balance (FP16), Quality (FP16 with
// f32 sums, native kernels). A level only changes the file the chain loads; a missing level, or one the
// engine refuses, gives way to Balance, the network as shipped.
#pragma once

#include <cstdint>
#include <string_view>

namespace kirari::app::play {

enum class PrecisionTier : std::uint8_t { Performance, Balanced, Quality };
inline constexpr int kPrecisionTierCount = 3;

constexpr std::string_view name(PrecisionTier tier) {  // the play.toml key
  switch (tier) {
    case PrecisionTier::Performance:
      return "performance";
    case PrecisionTier::Balanced:
      return "balanced";
    case PrecisionTier::Quality:
      return "quality";
  }
  return "balanced";
}

constexpr std::string_view label(PrecisionTier tier) {  // menu translation key (i18n::tr)
  switch (tier) {
    case PrecisionTier::Performance:
      return "Performance";
    case PrecisionTier::Balanced:
      return "Balance";
    case PrecisionTier::Quality:
      return "Quality";
  }
  return "Balance";
}

// The computing precision of the level: "INT8", "FP16", "FP16 · f32 sums" (the Quality notch keeps the FP16
// weights and activations, its sums in f32: span_variants.h). English, a translation key for the menu.
constexpr std::string_view precision_text(PrecisionTier tier) {
  switch (tier) {
    case PrecisionTier::Performance:
      return "INT8";
    case PrecisionTier::Balanced:
      return "FP16";
    case PrecisionTier::Quality:
      return "FP16 · f32 sums";
  }
  return "FP16";
}

// The levels the machine can deliver: Balance (FP16) always; Performance needs the INT8 SPAN and a Vulkan
// engine that computes it, Quality the native SPAN kernels with f32 sums (span_tiers).
struct TierSupport {
  bool performance = false;
  bool quality = false;
  constexpr bool has(PrecisionTier tier) const {
    return tier == PrecisionTier::Balanced || (tier == PrecisionTier::Performance ? performance : quality);
  }
  // The requested level if it is delivered, Balance otherwise.
  constexpr PrecisionTier effective(PrecisionTier tier) const {
    return has(tier) ? tier : PrecisionTier::Balanced;
  }
  constexpr bool any_choice() const { return performance || quality; }
  friend constexpr bool operator==(const TierSupport&, const TierSupport&) = default;
};

}  // namespace kirari::app::play
