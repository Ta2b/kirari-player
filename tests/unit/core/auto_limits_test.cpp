// Les bornes de l'Auto (core/auto_limits.h) : le plus haut multiplicateur que l'écran affiche, le plafond
// choisi.
#include "core/auto_limits.h"

#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using kirari::core::auto_ceiling;
using kirari::core::auto_limit_hz;

TEST_CASE("Auto : le multiplicateur le plus haut que l'écran affiche", "[core][auto_limits]") {
  CHECK(auto_ceiling(165.0, 23.976) == 6);  // 143,86 i/s sous 165 Hz
  CHECK(auto_ceiling(120.0, 23.976) == 5);  // 119,88
  CHECK(auto_ceiling(60.0, 23.976) == 2);
  CHECK(auto_ceiling(144.0, 24.0) == 6);     // B12-01 : 1 % de marge
  CHECK(auto_ceiling(240.0, 23.976) == 10);  // ×10 : la limite des facteurs (B12-06)
  CHECK(auto_ceiling(0.0, 24.0) == 1);
  CHECK(auto_ceiling(165.0, 1000.0) == 1);  // cadence source absurde
  CHECK(auto_ceiling(165.0, 2.0) == 1);
  CHECK(auto_ceiling(std::nan(""), 23.976) == 1);
  CHECK(auto_ceiling(144.0, std::nan("")) == 1);
}

TEST_CASE("Auto : le plafond choisi borne la fréquence, jamais au-dessus de l'écran", "[core][auto_limits]") {
  CHECK(auto_ceiling(auto_limit_hz(165.0, 60), 23.976) == 2);   // ≤ 60 i/s : ×2 (47,95)
  CHECK(auto_ceiling(auto_limit_hz(165.0, 120), 23.976) == 5);  // ≤ 120 i/s : ×5 (119,88)
  CHECK(auto_ceiling(auto_limit_hz(165.0, 0), 23.976) == 6);
  CHECK(auto_limit_hz(0.0, 60) == 0.0);  // écran inconnu : inchangé
}

TEST_CASE("la cadence Stable arrondit le plafond à des périodes entières (Q5)", "[auto_limits]") {
  using kirari::core::steady_cap_fps;
  CHECK(steady_cap_fps(165.0, 120) == Catch::Approx(82.5));
  CHECK(steady_cap_fps(165.0, 146) == Catch::Approx(82.5));
  CHECK(steady_cap_fps(165.0, 160) == Catch::Approx(165.0));  // au-dessus du plafond
  CHECK(steady_cap_fps(144.0, 72) == Catch::Approx(72.0));
  CHECK(steady_cap_fps(0.0, 120) == Catch::Approx(120.0));
  CHECK(steady_cap_fps(165.0, 0) == Catch::Approx(0.0));
}
