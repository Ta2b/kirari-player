// Les trois crans de précision de SPAN : Performance (INT8, sous Vulkan), Équilibre (FP16), Qualité (FP16 à
// sommes f32, noyaux natifs). Un cran ne change que le fichier que la chaîne charge ; un cran absent, ou que
// le moteur refuse, laisse la place à Équilibre, le réseau tel que livré.
#pragma once

#include <cstdint>
#include <string_view>

namespace kirari::app::play {

enum class PrecisionTier : std::uint8_t { Performance, Balanced, Quality };
inline constexpr int kPrecisionTierCount = 3;

constexpr std::string_view name(PrecisionTier tier) {  // la clé de play.toml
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

constexpr std::string_view label(PrecisionTier tier) {  // clé de traduction du menu (i18n::tr)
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

// La précision de calcul du cran : « INT8 », « FP16 », « FP32 ».
constexpr std::string_view precision_text(PrecisionTier tier) {
  switch (tier) {
    case PrecisionTier::Performance:
      return "INT8";
    case PrecisionTier::Balanced:
      return "FP16";
    case PrecisionTier::Quality:
      return "FP32";
  }
  return "FP16";
}

// Les crans que le poste peut rendre : Équilibre (FP16) l'est toujours ; Performance demande le SPAN INT8 et
// un moteur Vulkan qui le calcule, Qualité les noyaux natifs de SPAN à sommes f32 (span_tiers).
struct TierSupport {
  bool performance = false;
  bool quality = false;
  constexpr bool has(PrecisionTier tier) const {
    return tier == PrecisionTier::Balanced || (tier == PrecisionTier::Performance ? performance : quality);
  }
  // Le cran demandé s'il est rendu, Équilibre sinon.
  constexpr PrecisionTier effective(PrecisionTier tier) const {
    return has(tier) ? tier : PrecisionTier::Balanced;
  }
  constexpr bool any_choice() const { return performance || quality; }
  friend constexpr bool operator==(const TierSupport&, const TierSupport&) = default;
};

}  // namespace kirari::app::play
