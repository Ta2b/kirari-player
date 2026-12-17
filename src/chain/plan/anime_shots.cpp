// The "anime HDR" method per shot; the contract is in anime_shots.h.
#include "chain/plan/anime_shots.h"

#include <algorithm>
#include <cmath>
#include <iterator>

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

void AnimeGlide::aim(const AnimeShotLook& target, std::int64_t now_us, bool cut) {
  if (!known_ || cut) {
    // A cut (or the first value): the new shot at the cut frame, without a glide after it.
    from_ = target;
    to_ = target;
    start_us_ = now_us - kAnimeGlideUs;
    known_ = true;
    return;
  }
  // Outside a cut (the same shot better known, the seam between two analyses, a fade), the value glides from
  // the shown one toward the new one; a glide in progress restarts from where it is.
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
