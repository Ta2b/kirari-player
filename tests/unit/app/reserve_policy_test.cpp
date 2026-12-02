// La politique de la réserve (reserve_policy.h) : le cran de TemporalFix et SPAN selon les secondes prêtes
// devant l'affichage, changé aux coupes seulement, sauf sous le minimum.
#include "chain/plan/reserve_policy.h"

#include <array>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

namespace {

// Trois crans à 24 i/s (41,7 ms) : Performance tient en direct, Équilibre et Qualité non sans dessins tenus.
constexpr std::array<double, 3> kNew{30.0, 50.0, 70.0};

ReserveCosts costs(double held_share) {
  return ReserveCosts{
      .new_frame_ms = kNew, .held_frame_ms = 2.0, .held_share = held_share, .frame_budget_ms = 41.7};
}

}  // namespace

TEST_CASE("Réserve : coût moyen avec les dessins tenus") {
  CHECK(sustained_ms(costs(0.0), 2) == Catch::Approx(70.0));
  CHECK(sustained_ms(costs(0.5), 2) == Catch::Approx(36.0));
  CHECK(sustained_ms(costs(2.0), 2) == Catch::Approx(2.0));  // part bornée à 1
}

TEST_CASE("Réserve : temps tenu avant le minimum") {
  const ReservePolicy policy;
  // Cran qui tient en direct : la réserve ne baisse jamais.
  CHECK(std::isinf(drain_time_s({.ahead_s = 2.0}, costs(0.0), 0, policy)));
  // 50 ms pour 41,7 : la réserve perd 0,199 s par seconde ; 9 s au-dessus du minimum tiennent ~45 s.
  CHECK(drain_time_s({.ahead_s = 10.0}, costs(0.0), 1, policy) == Catch::Approx(9.0 / (50.0 / 41.7 - 1.0)));
  // Sous le minimum : plus rien.
  CHECK(drain_time_s({.ahead_s = 0.5}, costs(0.0), 1, policy) == 0.0);
}

TEST_CASE("Réserve : le cran ne bouge pas au milieu d'un plan") {
  CHECK(next_cran({.ahead_s = 15.0, .at_cut = false}, costs(0.0), 0, 2) == 0);
  CHECK(next_cran({.ahead_s = 2.0, .at_cut = false}, costs(0.0), 2, 2) == 2);
}

TEST_CASE("Réserve : sous le minimum, on descend tout de suite au cran qui tient en direct") {
  CHECK(next_cran({.ahead_s = 0.5, .at_cut = false}, costs(0.0), 2, 2) == 0);
  // Avec assez de dessins tenus, Qualité tient en direct : rien ne change.
  CHECK(next_cran({.ahead_s = 0.5, .at_cut = false}, costs(0.5), 2, 2) == 2);
  // Jamais plus haut que le cran courant, même si un plus lourd tiendrait.
  CHECK(next_cran({.ahead_s = 0.5, .at_cut = false}, costs(0.5), 1, 2) == 1);
}

TEST_CASE("Réserve : à une coupe, on monte d'un seul cran quand la réserve tient deux plans") {
  // 15 s prêtes : Équilibre tient ~70 s, on monte d'un cran ; pas deux d'un coup.
  CHECK(next_cran({.ahead_s = 15.0, .at_cut = true}, costs(0.0), 0, 2) == 1);
  CHECK(next_cran({.ahead_s = 15.0, .at_cut = true}, costs(0.0), 1, 2) == 2);
  // Jamais au-delà du cran choisi dans les réglages.
  CHECK(next_cran({.ahead_s = 60.0, .at_cut = true}, costs(0.0), 1, 1) == 1);
  // 2 s prêtes : Équilibre ne tiendrait que ~5 s, sous les 8 demandées pour monter.
  CHECK(next_cran({.ahead_s = 2.0, .at_cut = true}, costs(0.0), 0, 2) == 0);
}

TEST_CASE("Réserve : à une coupe, on descend quand le cran ne tient plus un plan") {
  // 1,5 s prêtes : Qualité (70 ms) tient ~0,74 s, Équilibre ~2,5 s ; aucun ne tient 4 s : Performance.
  CHECK(next_cran({.ahead_s = 1.5, .at_cut = true}, costs(0.0), 2, 2) == 0);
  // 3 s prêtes : Qualité tient ~2,96 s (descend), Équilibre ~10 s (gardé).
  CHECK(next_cran({.ahead_s = 3.0, .at_cut = true}, costs(0.0), 2, 2) == 1);
  // Entre les deux seuils, le cran est gardé (hystérésis) : Équilibre tient ~5 s, plus que 4, moins que 8.
  CHECK(next_cran({.ahead_s = 2.0, .at_cut = true}, costs(0.0), 1, 2) == 1);
}

TEST_CASE("Réserve : le plan lu en avance par la pré-analyse") {
  // 2 s prêtes : sans plan connu, Équilibre (~5 s) ne monte pas. Un plan de 1 s en tient 5 de marge : il
  // monte.
  CHECK(next_cran({.ahead_s = 2.0, .at_cut = true}, costs(0.0), 0, 2) == 0);
  CHECK(next_cran({.ahead_s = 2.0, .at_cut = true, .shot = ShotAhead{.length_s = 1.0}}, costs(0.0), 0, 2) ==
        1);
  // Un long plan d'action (20 s, aucun dessin tenu) : Qualité ne le tient pas avec 10 s prêtes, Équilibre
  // oui.
  CHECK(next_cran({.ahead_s = 10.0, .at_cut = true, .shot = ShotAhead{.length_s = 20.0}}, costs(0.0), 2, 2) ==
        1);
  // Le même plan dessiné en deux (moitié de paires tenues) : Qualité tient en direct, on le garde.
  CHECK(next_cran({.ahead_s = 10.0, .at_cut = true, .shot = ShotAhead{.length_s = 20.0, .held_share = 0.5}},
                  costs(0.0), 2, 2) == 2);
}

TEST_CASE("Réserve : sans crans mesurés, le plus léger") {
  CHECK(next_cran({.ahead_s = 15.0, .at_cut = true}, ReserveCosts{}, 2, 2) == 0);
}

}  // namespace kirari::app::play
