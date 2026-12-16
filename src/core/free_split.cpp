// Coût fixe et coût marginal du mode Rapide (free_split.h).
#include "core/free_split.h"

#include <algorithm>

namespace kirari::core {

void follow_cost(double& estimate, double sample, bool starting) {
  if (starting) {
    estimate += FreeSplit::kStartFollow * (sample - estimate);  // démarrage : vite, dans les deux sens
  } else if (sample > estimate) {
    estimate += FreeSplit::kRise * (sample - estimate);  // une scène lourde : tout de suite
  } else {
    estimate += FreeSplit::kFall * (sample - estimate);  // une scène légère : lentement
  }
}

namespace {

// Une mesure bornée à `rise` fois l'estimation, hors démarrage et tant que rien n'est estimé.
double capped(double sample, double estimate, bool starting, double rise) {
  return starting || estimate <= 0.0 ? sample : std::min(sample, rise * estimate);
}

}  // namespace

void FreeSplit::observe(const PairSplit& pair, bool starting, std::int64_t cap_us, double rise, bool heavy) {
  if (pair.head_us <= 0) return;
  const auto head = static_cast<double>(std::min(pair.head_us, 2 * cap_us));
  double& marginal = heavy ? heavy_marginal_us_ : marginal_us_;
  if (pair.head_source) {
    // La source seule : elle porte tout le coût fixe, et rien ne mesure une image interpolée.
    observe_fixed(head, starting, rise);
    return;
  }
  double image = 0.0;  // le coût d'une image interpolée de cette paire
  if (pair.tail_images > 0 && pair.tail_us > 0) {
    image = static_cast<double>(std::min(pair.tail_us, cap_us * pair.tail_images)) / pair.tail_images;
    image = capped(image, marginal, starting, rise);
    if (marginal <= 0.0) {
      marginal = image;
    } else {
      follow_cost(marginal, image, starting);
    }
  } else {
    // Une image seule : son coût propre n'est pas mesuré, celui des paires d'avant le remplace.
    image = marginal > 0.0 ? marginal : marginal_us_;
    if (image <= 0.0) return;
  }
  observe_fixed(std::max(head - image, 0.0), starting, rise);
}

void FreeSplit::observe_fixed(double fixed, bool starting, double rise) {
  if (fixed_known_) {
    follow_cost(fixed_us_, capped(fixed, fixed_us_, starting, rise), starting);
  } else {
    fixed_us_ = fixed;
    fixed_known_ = true;
  }
}

double FreeSplit::marginal_us(bool heavy, double heavy_guess) const {
  if (!heavy) return marginal_us_ > 0.0 ? marginal_us_ : heavy_marginal_us_;
  return heavy_marginal_us_ > 0.0 ? std::max(heavy_marginal_us_, marginal_us_) : marginal_us_ * heavy_guess;
}

}  // namespace kirari::core
