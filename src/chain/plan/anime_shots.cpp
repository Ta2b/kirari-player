// La méthode « HDR anime » par plan ; le contrat est dans anime_shots.h.
#include "chain/plan/anime_shots.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>

#include "render/grade_params.h"

namespace kirari::app::play {

double series_apl_of(const std::vector<media::Shot>& shots) {
  std::vector<double> apl;
  apl.reserve(shots.size());
  for (const media::Shot& s : shots)
    if (s.meta.apl_mean_nits > 0.0) apl.push_back(s.meta.apl_mean_nits);
  if (apl.empty()) return 0.0;
  const auto mid = apl.begin() + static_cast<std::ptrdiff_t>(apl.size() / 2);
  std::nth_element(apl.begin(), mid, apl.end());
  return *mid;
}

bool series_at_cut(double known, double& shown, bool cut) {
  if (!cut || std::abs(known - shown) <= 0.01 * std::max(shown, 1.0)) return false;
  shown = known;
  return true;
}

bool light_moved(const render::SceneLight& now, const render::SceneLight& was) {
  return std::abs(now.apl_nits - was.apl_nits) > std::max(0.03 * was.apl_nits, 0.25) ||
         std::abs(now.lit - was.lit) > 0.02;
}

std::vector<ShotAhead> shots_ahead(std::span<const media::Shot> shots, std::int64_t end_us,
                                   const ShotAheadFrom& from) {
  constexpr std::int64_t kJoinUs = 100'000;
  std::vector<ShotAhead> out;
  // Triés par début sans chevauchement, les plans le sont aussi par fin : le premier qui finit après end_us
  // suit celui qui finit à end_us, même plus court que 0,1 s.
  const auto next =
      std::ranges::partition_point(shots, [end_us](const media::Shot& s) { return s.end_us <= end_us; });
  std::optional<render::SceneLight> light = from.light;
  double series = from.series_shown;
  std::int64_t previous_end = end_us;
  for (auto it = next; it != shots.end() && out.size() < kShotsAhead; ++it) {
    const media::Shot& shot = *it;
    if (!shot.cut_before || shot.start_us - previous_end > kJoinUs || shot.start_us >= end_us + kShotsAheadUs)
      break;
    const render::SceneLight own{.apl_nits = shot.first.apl_nits, .lit = shot.first.lit};
    if (from.hdr) {
      light.reset();
    } else if (from.anime || !light || light_moved(own, *light)) {
      light = own;
    }
    series_at_cut(from.series_known, series, true);
    out.push_back({.from_us = shot.start_us, .light = light, .series_apl = series});
    previous_end = shot.end_us;
  }
  return out;
}

void AnimeGlide::aim(const AnimeShotLook& target, std::int64_t now_us, bool cut) {
  if (!known_ || cut) {
    // Une coupe (ou la première valeur) : le nouveau plan à l'image de coupe, sans glissé après elle.
    from_ = target;
    to_ = target;
    start_us_ = now_us - kAnimeGlideUs;
    known_ = true;
    return;
  }
  // B42-08 : hors coupe (le même plan mieux connu, la jointure de deux analyses, un fondu), la valeur glisse
  // de celle montrée vers la nouvelle ; le glissé en cours repart d'où il en est.
  if (target == to_) return;
  from_ = at(now_us);
  to_ = target;
  start_us_ = now_us;
}

AnimeShotLook AnimeGlide::at(std::int64_t now_us) const {
  if (!gliding(now_us)) return to_;
  const double x =
      std::clamp(static_cast<double>(now_us - start_us_) / static_cast<double>(kAnimeGlideUs), 0.0, 1.0);
  const double t = x * x * (3.0 - 2.0 * x);
  return AnimeShotLook{.light = {.apl_nits = std::lerp(from_.light.apl_nits, to_.light.apl_nits, t),
                                 .lit = std::lerp(from_.light.lit, to_.light.lit, t)}};
}

bool AnimeGlide::gliding(std::int64_t now_us) const {
  return known_ && now_us - start_us_ < kAnimeGlideUs;
}

}  // namespace kirari::app::play
