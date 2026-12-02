// Le facteur d'interpolation : sa forme (entier ou demi), ses bornes et son texte. Lu de la ligne de commande
// (--rife-factor), de play.toml et du menu ; la chaîne le prend tel quel.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "core/profile.h"

namespace kirari::app::play {

namespace limits {
inline constexpr core::Range<int> kRifeFactor{0, 10};
}  // namespace limits

// Interpolation par défaut : ×3. Sur la RTX 4070 Ti, une paire qui bouge coûte 2 RIFE à 720p et
// 3 SPAN, environ 31 ms sur 41,7 : 8 images sautées sur 25 s d'ouverture, contre 304 à ×4.
inline constexpr int kDefaultRifeFactor = 3;

// Un facteur d'interpolation écrit « 3 », « 1.5 » ou « 1,5 » : num / den, den valant 1 ou 2 (une
// moitié : num impair de 3 à 19). Rien hors de 0 à 10 ou pour une autre fraction.
struct Factor {
  int num = 0;
  int den = 1;
  friend bool operator==(const Factor&, const Factor&) = default;
};
std::optional<Factor> parse_factor(std::string_view text);
// Le facteur est-il permis (0 ou 1 : aucune interpolation) ?
bool valid_factor(Factor factor);
// Le facteur pour un journal, en français quelle que soit la langue de l'interface : « ×3 », « ×2,5 », «
// ×3,44 ».
std::string factor_log(Factor factor);

}  // namespace kirari::app::play
