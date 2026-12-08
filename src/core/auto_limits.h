// Les bornes de l'Auto (l'interpolation en mode Instantané, core/free_rate.h) : le plus haut multiplicateur
// que l'écran affiche pour une cadence source, et la fréquence que le plafond choisi laisse. Pur.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kirari::core {

// ×10, la borne de la grille et des étages (kMaxInstantsPerPair) : de quoi suivre un écran de 240 Hz jusqu'au
// bout (×10,01 pour 23,976 i/s à fréquence fixe, B12-06).
inline constexpr int kAutoMaxStep = 10;

// Le plus grand multiplicateur entier dont la cadence tient sous la fréquence de l'écran pour une source de
// `source_fps` i/s ; 1 si l'écran ou la cadence sont inconnus. B12-01 : 1 % de marge (24,0 i/s ×6 sur un
// écran annoncé 143,99 Hz, que la vitesse de lecture rattrape).
inline int auto_ceiling(double display_hz, double source_fps) {
  // Hors de [5, 240] i/s : une cadence fausse (VFR, base de temps). NaN échoue aux comparaisons comme 0.
  if (!(display_hz > 0.0) || !(source_fps >= 5.0) || source_fps > 240.0) return 1;
  const double limit = display_hz * 1.01;
  int best = 1;
  for (int step = 2; step <= kAutoMaxStep; ++step) {
    if (source_fps * step <= limit) best = step;
  }
  return best;
}

// La fréquence que le plafond de l'Auto prend pour l'écran : la plus basse du plafond choisi (cap > 0, en
// i/s) et de l'écran ; écran inconnu (<= 0) : inchangé.
inline double auto_limit_hz(double display_hz, int cap) {
  if (display_hz <= 0.0 || cap <= 0) return display_hz;
  return std::min(display_hz, static_cast<double>(cap));
}

// La cadence que la cadence Stable donne vraiment pour un plafond `cap` (i/s) : un nombre entier de
// rafraîchissements par image, le même arrondi que FreeGrid::pair_step (1/32 de période de tolérance). À 165
// Hz, un plafond de 100 à 146 i/s donne 82,5 i/s, et 160 donne 165 (Q5) : le menu le dit. Plafond ou écran
// inconnus (<= 0) : cap tel quel.
inline double steady_cap_fps(double display_hz, int cap) {
  if (!(display_hz > 0.0) || cap <= 0) return cap;
  const auto vsync = static_cast<std::int64_t>(std::llround(1e6 / display_hz));
  const auto gap = static_cast<std::int64_t>(std::llround(1e6 / cap));
  const std::int64_t periods = std::max<std::int64_t>((gap - vsync / 32 + vsync - 1) / vsync, 1);
  return display_hz / static_cast<double>(periods);
}

}  // namespace kirari::core
