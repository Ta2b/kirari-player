// Les deux crans de précision de SPAN (Équilibre, Qualité) : FP16, et FP16 à sommes f32. Un cran ne change
// que le paquet que la chaîne charge ; un cran absent, ou que le moteur refuse, laisse la place à Équilibre,
// le réseau tel que livré. Le cran Performance (FP8) est retiré (docs/decisions.md) : « performance » dans
// un ancien play.toml se relit Équilibre.
#pragma once

#include <cstdint>
#include <string_view>

namespace kirari::app::play {

enum class PrecisionTier : std::uint8_t { Balanced, Quality };
inline constexpr int kPrecisionTierCount = 2;

constexpr std::string_view name(PrecisionTier tier) {  // la clé de play.toml
  switch (tier) {
    case PrecisionTier::Balanced:
      return "balanced";
    case PrecisionTier::Quality:
      return "quality";
  }
  return "balanced";
}

constexpr std::string_view label(PrecisionTier tier) {  // clé de traduction du menu (i18n::tr)
  switch (tier) {
    case PrecisionTier::Balanced:
      return "Balance";
    case PrecisionTier::Quality:
      return "Quality";
  }
  return "Balance";
}

// La précision de calcul du cran : « FP16 », « FP32 ».
constexpr std::string_view precision_text(PrecisionTier tier) {
  switch (tier) {
    case PrecisionTier::Balanced:
      return "FP16";
    case PrecisionTier::Quality:
      return "FP32";
  }
  return "FP16";
}

// Les crans que le poste peut rendre : Équilibre (FP16) l'est toujours ; Qualité demande les noyaux natifs
// de SPAN à sommes f32 (span_tiers).
struct TierSupport {
  bool quality = false;
  constexpr bool has(PrecisionTier tier) const { return tier == PrecisionTier::Balanced || quality; }
  // Le cran demandé s'il est rendu, Équilibre sinon.
  constexpr PrecisionTier effective(PrecisionTier tier) const {
    return has(tier) ? tier : PrecisionTier::Balanced;
  }
  friend constexpr bool operator==(const TierSupport&, const TierSupport&) = default;
};

}  // namespace kirari::app::play
