// La méthode « HDR anime » par plan (--anime-shots, actif par défaut ; la sortie SDR seule, la sortie HDR
// garde la marge entière : render::steady_hdr). Sa marge des éclats (la luminance moyenne de la scène,
// fs_apl) est fixée par la pré-analyse, une fois par plan, et change à l'image de coupe (audit F3 : un glissé
// après la coupe se voit, un changement à la coupe est masqué par elle). Les surfaces gardent le même
// relèvement d'un plan à l'autre, sans exposition par plan (C41-01, render::kAnimeLift).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "media/shot_cutter.h"
#include "render/grade_params.h"

namespace kirari::app::play {

inline constexpr std::int64_t kAnimeGlideUs = 250'000;  // le glissé d'un même plan mieux connu

// La médiane des APL des plans connus (nits) ; 0 sans plan.
double series_apl_of(const std::vector<media::Shot>& shots);

// La série des noirs profonds que le grade montre : la médiane connue, reprise à une coupe seulement. Elle
// s'affine tant que la pré-analyse avance ; reprise aussitôt, l'ombre bougeait au milieu d'un plan. Un écart
// sous 1 % ne compte pas. Vrai si shown a changé.
bool series_at_cut(double known, double& shown, bool cut);

// Une lumière de scène qui change vraiment : 3 % de luminance moyenne, 2 points de part claire.
bool light_moved(const render::SceneLight& now, const render::SceneLight& was);

// --- Les plans à venir ---

// Le grade d'un plan à venir, tel que la lumière de la scène le recevra à sa coupe : dès from_us, sa lumière
// (aucune en sortie HDR) et la série des noirs profonds.
struct ShotAhead {
  std::int64_t from_us = 0;
  std::optional<render::SceneLight> light;
  double series_apl = 0.0;
  friend bool operator==(const ShotAhead&, const ShotAhead&) = default;
};
// Ce que le grade reçoit pour le plan qui vient, et comment il passe au suivant.
struct ShotAheadFrom {
  std::optional<render::SceneLight> light;
  double series_shown = 0.0;
  double series_known = 0.0;
  bool anime = false;  // --anime-shots : la lumière de chaque plan à sa coupe, exacte
  bool hdr = false;    // sortie HDR : pas de lumière de scène (render::steady_hdr)
};
inline constexpr std::size_t kShotsAhead = 8;
inline constexpr std::int64_t kShotsAheadUs = 1'000'000;
// Les plans qui suivent celui qui finit à end_us : à une vraie coupe, sans trou de plus de 0,1 s, commencés
// moins de kShotsAheadUs après end_us, au plus kShotsAhead. Chacun reçoit la lumière que le grade lui donnera
// à sa coupe : la sienne sous --anime-shots, sinon celle d'avant tant qu'elle ne bouge pas vraiment
// (light_moved) ; la série reprise à la coupe (series_at_cut). Un plan sans vraie coupe (le point de reprise
// d'une analyse) arrête la liste : sa lumière glisse depuis la précédente.
std::vector<ShotAhead> shots_ahead(std::span<const media::Shot> shots, std::int64_t end_us,
                                   const ShotAheadFrom& from);

// Ce que la méthode tient d'un plan : sa lumière.
struct AnimeShotLook {
  render::SceneLight light;
  friend bool operator==(const AnimeShotLook&, const AnimeShotLook&) = default;
};

// D'un plan à l'autre : à une coupe, le nouveau plan aussitôt (à l'image de coupe) ; hors coupe (le même
// plan mieux connu, la jointure de deux analyses, un fondu), un glissé de kAnimeGlideUs depuis la valeur
// montrée (B42-08).
class AnimeGlide {
 public:
  void aim(const AnimeShotLook& target, std::int64_t now_us, bool cut);
  AnimeShotLook at(std::int64_t now_us) const;
  bool gliding(std::int64_t now_us) const;
  bool known() const { return known_; }

 private:
  AnimeShotLook from_;
  AnimeShotLook to_;
  std::int64_t start_us_ = 0;
  bool known_ = false;
};

}  // namespace kirari::app::play
