// Pourcentage de la préparation d'un moteur : au temps écoulé, étapes du constructeur Vulkan, planchers des
// repères, durée attendue sans préparation mesurée.
#include "app/play/ui/build_progress.h"

#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

namespace kirari::app::play {
namespace {

using Catch::Matchers::WithinAbs;
constexpr std::int64_t kS = 1'000'000;

TEST_CASE("La barre avance au temps écoulé et n'atteint 100 % qu'à la fin", "[app][build]") {
  BuildProgress progress(60.0, 10 * kS);
  CHECK(progress.fraction(10 * kS) == 0.0F);
  CHECK_THAT(progress.fraction(40 * kS), WithinAbs(0.5, 1e-4));
  CHECK_THAT(progress.fraction(64 * kS), WithinAbs(0.9, 1e-4));
  const float late = progress.fraction(130 * kS);  // bien au-delà de la durée attendue
  CHECK(late > 0.95F);
  CHECK(late < 0.99F);
  CHECK(progress.fraction(1000 * kS) <= 0.99F);
  CHECK(progress.fraction(131 * kS) >= late);  // ne recule pas
  progress.finish();
  CHECK(progress.fraction(131 * kS) == 1.0F);
}

TEST_CASE("Une construction bien plus longue que prévu passe en barre sans pourcentage (B24-08)",
          "[app][build]") {
  BuildProgress progress(60.0, 10 * kS);
  CHECK_FALSE(progress.overdue(40 * kS));
  CHECK_FALSE(progress.overdue(100 * kS));  // 90 s écoulées : exactement une fois et demie
  CHECK(progress.overdue(101 * kS));
  progress.finish();
  CHECK_FALSE(progress.overdue(1000 * kS));
}

TEST_CASE("Le décompte part de la durée attendue puis suit la vitesse observée", "[app][build]") {
  BuildProgress progress(100.0, 0);
  CHECK_THAT(progress.remaining_seconds(20 * kS), WithinAbs(80.0, 1e-6));  // sans étapes : au temps
  CHECK(progress.remaining_seconds(150 * kS) == 0.0);
  // Les étapes disent 50 % à 20 s : deux fois plus vite que prévu. Total pondéré 0,5 × 100 + 0,5 × 40.
  progress.marker(0.50F, "noyaux : 18 / 37");
  CHECK_THAT(progress.remaining_seconds(20 * kS), WithinAbs(50.0, 1e-4));
  // Une étape lente qui piétine fait remonter l'estimation, comme une copie de fichiers.
  CHECK(progress.remaining_seconds(60 * kS) > progress.remaining_seconds(20 * kS) - 40.0);
  progress.finish();
  CHECK(progress.remaining_seconds(60 * kS) == 0.0);
}

TEST_CASE("Les étapes du constructeur Vulkan font suivre la barre et le décompte", "[app][build]") {
  BuildProgress progress(60.0, 0);
  progress.marker(0.40F, "noyaux : 12 / 37");
  CHECK(progress.stepped());
  // 150 s réelles contre 60 attendues : au double du temps prévu, la barre dit toujours l'étape.
  CHECK_THAT(progress.fraction(120 * kS), WithinAbs(0.40, 1e-6));
  CHECK(progress.remaining_seconds(120 * kS) > 0.0);
  CHECK(build_stage_text("noyaux : 12 / 37") == "Measuring kernels");
  CHECK(build_stage_text("porte : 2 / 3") == "Checking quality");
}

TEST_CASE("Sans étapes du constructeur, seuls les repères du début et de la fin servent de plancher",
          "[app][build]") {
  BuildProgress progress(100.0, 0);
  progress.marker(0.10F, "import");
  CHECK(progress.fraction(kS) == 0.10F);
  progress.marker(0.85F, "mesure du temps");  // un repère du milieu : ignoré
  CHECK(progress.fraction(kS) == 0.10F);
  progress.marker(1.0F, "terminé");  // 99 % au plus avant le résultat
  CHECK(progress.fraction(kS) == 0.99F);
}

TEST_CASE("Sans préparation mesurée, la durée par défaut est allongée au-delà de 720p", "[app][build]") {
  CHECK_THAT(expected_build_seconds(720 * 1280), WithinAbs(kDefaultBuildSeconds, 1e-9));
  // Une entrée plus petite ne raccourcit pas la durée.
  CHECK_THAT(expected_build_seconds(540 * 960), WithinAbs(kDefaultBuildSeconds, 1e-9));
  // 1440p : quatre fois les pixels de 720p, allongée en pixels^0,8.
  CHECK_THAT(expected_build_seconds(1440 * 2560), WithinAbs(kDefaultBuildSeconds * 3.0314, 1e-2));
  // La durée donnée par l'appelant (GMFSS) : à 720p telle quelle, plus longue au-delà.
  CHECK_THAT(expected_build_seconds(720 * 1280, 170.0), WithinAbs(170.0, 1e-9));
  CHECK(expected_build_seconds(1152 * 1920, 170.0) > 170.0);
}

}  // namespace
}  // namespace kirari::app::play
