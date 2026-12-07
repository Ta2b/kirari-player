// La cadence du mode Instantané sur écran à fréquence fixe (FreeInputs::steady, core/free_grid.h) : Stable
// arrondit le pas à un nombre entier de périodes, Maximale garde le pas moyen du GPU.
#include <cstdint>
#include <map>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"

using namespace kirari::core;

namespace {

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s
constexpr std::int64_t kPeriod = 6'061;         // 165 Hz

SourceStamp stamp(std::uint32_t id, std::int64_t pts) {
  return {.id = {id}, .pts_us = pts, .epoch = 0};
}

// Les écarts entre images consécutives, en périodes d'écran, sur `pairs` paires au pas `step_us`.
std::map<std::int64_t, int> gaps(bool steady, std::int64_t step_us, int pairs = 240,
                                 std::int64_t vsync = kPeriod, std::int64_t min_gap = 0) {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = min_gap > 0 ? min_gap : (vsync > 0 ? vsync : kPeriod),
                          .step_us = step_us,
                          .vsync_period_us = vsync,
                          .vsync_origin_us = 777,
                          .steady = steady};
  std::map<std::int64_t, int> out;
  std::int64_t previous = -1;
  for (std::uint32_t k = 1; k <= static_cast<std::uint32_t>(pairs); ++k) {
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      if (previous >= 0) ++out[(*at.pts_us - previous + kPeriod / 2) / kPeriod];
      previous = *at.pts_us;
    }
  }
  return out;
}

}  // namespace

TEST_CASE("Cadence Stable : un pas d'un peu plus d'une période donne deux périodes à chaque image",
          "[core][free][pacing]") {
  // Séance du 1er décembre (TemporalFix, 165 Hz) : un pas de 6,4 ms.
  const auto steady = gaps(true, 6'400);
  REQUIRE(steady.size() == 1);
  CHECK(steady.begin()->first == 2);
  // Maximale, le comportement d'avant : surtout une période, parfois deux, dans un ordre irrégulier.
  const auto highest = gaps(false, 6'400);
  CHECK(highest.at(1) > highest.at(2));
  CHECK(highest.at(2) > 0);
}

TEST_CASE("Cadence Stable : rien ne change tant que le pas tient dans une période", "[core][free][pacing]") {
  CHECK(gaps(true, 5'000) == gaps(false, 5'000));
  CHECK(gaps(true, kPeriod) == gaps(false, kPeriod));
  // Quelques µs de plus que la période (arrondis du temps de contenu) restent une période.
  const auto rounding = gaps(true, kPeriod + 20);
  REQUIRE(rounding.size() == 1);
  CHECK(rounding.begin()->first == 1);
}

// D04-6 (M7) : un plafond d'une période et quelques µs (arrondis) reste une période en cadence Stable.
TEST_CASE("Cadence Stable : un plafond d'une période et quelques µs garde une période",
          "[core][free][pacing]") {
  const auto capped = gaps(true, 5'000, 240, kPeriod, kPeriod + 20);
  REQUIRE(capped.size() == 1);
  CHECK(capped.begin()->first == 1);
}

// D04-6 (M5) : la phase mesurée de l'écran bouge de quelques µs d'une paire à l'autre (arrondis du retour de
// présentation). Le dernier instant émis, calé sur l'ancienne grille, plus une période tombe alors juste
// après un vsync de la nouvelle : sans la marge d'un huitième de période, l'instant suivant en sauterait un.
TEST_CASE("Cadence Maximale : une phase d'écran qui tremble de 3 µs ne saute aucun vsync",
          "[core][free][pacing]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  std::map<std::int64_t, int> out;
  std::int64_t previous = -1;
  for (std::uint32_t k = 1; k <= 240; ++k) {
    const FreeInputs inputs{.min_gap_us = kPeriod,
                            .step_us = kPeriod,
                            .vsync_period_us = kPeriod,
                            .vsync_origin_us = 777 + (k % 2 == 0 ? 3 : -3)};
    const CadenceStep step = grid.push(stamp(k + 1, k * kSourcePeriod), inputs);
    for (const OutputInstant& at : step.instants()) {
      if (previous >= 0) ++out[(*at.pts_us - previous + kPeriod / 2) / kPeriod];
      previous = *at.pts_us;
    }
  }
  CAPTURE(out);
  REQUIRE_FALSE(out.empty());
  CHECK(out.rbegin()->first == 1);  // une image à chaque vsync, aucune tenue deux
}

TEST_CASE("Cadence Stable : sans effet en VRR", "[core][free][pacing]") {
  FreeGrid steady;
  FreeGrid highest;
  steady.push(stamp(1, 0), {});
  highest.push(stamp(1, 0), {});
  for (std::uint32_t k = 1; k <= 48; ++k) {
    const FreeInputs vrr{.min_gap_us = kPeriod, .step_us = 7'300};
    FreeInputs vrr_steady = vrr;
    vrr_steady.steady = true;
    const CadenceStep step_a = steady.push(stamp(k + 1, k * kSourcePeriod), vrr_steady);
    const CadenceStep step_b = highest.push(stamp(k + 1, k * kSourcePeriod), vrr);
    const auto a = step_a.instants();  // vues sur les étapes, gardées vivantes
    const auto b = step_b.instants();
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) CHECK(a[i].pts_us == b[i].pts_us);
  }
}

TEST_CASE("Cadence Stable : l'hystérésis ne redescend qu'avec une marge", "[core][free][pacing]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const auto push = [&](std::uint32_t k, std::int64_t step_us) {
    grid.push(stamp(k + 1, k * kSourcePeriod), FreeInputs{.min_gap_us = kPeriod,
                                                          .step_us = step_us,
                                                          .vsync_period_us = kPeriod,
                                                          .vsync_origin_us = 777,
                                                          .steady = true});
  };
  push(1, 6'400);
  CHECK(grid.steady_periods() == 2);
  push(2, 5'700);  // sous une période, mais pas assez : le pas mesuré oscille
  CHECK(grid.steady_periods() == 2);
  push(3, 5'500);  // sous 92 % d'une période : une période
  CHECK(grid.steady_periods() == 1);
  push(4, 13'000);  // une scène lourde : trois périodes tout de suite
  CHECK(grid.steady_periods() == 3);
  grid.reset();
  CHECK(grid.steady_periods() == 1);
}

TEST_CASE("Écran fixe : un plafond entre une et deux périodes garde sa cadence moyenne",
          "[core][free][pacing]") {
  // 144 i/s sur un écran fixe de 165 Hz : deux périodes à chaque image donnaient 82,5 i/s.
  const std::int64_t cap = 1'000'000 / 144;
  const auto highest = gaps(false, 3'000, 240, kPeriod, cap);
  int frames = 0;
  std::int64_t periods = 0;
  for (const auto& [n, count] : highest) {
    CHECK(n >= 1);
    frames += count;
    periods += n * count;
  }
  const double mean_us = static_cast<double>(periods * kPeriod) / frames;
  CHECK(mean_us == Catch::Approx(static_cast<double>(cap)).epsilon(0.03));
  CHECK(highest.at(1) > highest.at(2));
  // Stable : un nombre entier de périodes, le plus petit qui tient le plafond.
  const auto steady = gaps(true, 3'000, 240, kPeriod, cap);
  REQUIRE(steady.size() == 1);
  CHECK(steady.begin()->first == 2);
}
