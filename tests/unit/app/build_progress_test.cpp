// Percentage of an engine's preparation: by elapsed time, Vulkan builder steps, marker floors, expected
// duration without a measured preparation.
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
  const float late = progress.fraction(130 * kS);  // well past the expected duration
  CHECK(late > 0.95F);
  CHECK(late < 0.99F);
  CHECK(progress.fraction(1000 * kS) <= 0.99F);
  CHECK(progress.fraction(131 * kS) >= late);  // does not go back
  progress.finish();
  CHECK(progress.fraction(131 * kS) == 1.0F);
}

TEST_CASE("Une construction bien plus longue que prévu passe en barre sans pourcentage (B24-08)",
          "[app][build]") {
  BuildProgress progress(60.0, 10 * kS);
  CHECK_FALSE(progress.overdue(40 * kS));
  CHECK_FALSE(progress.overdue(100 * kS));  // 90 s elapsed: exactly one and a half times
  CHECK(progress.overdue(101 * kS));
  progress.finish();
  CHECK_FALSE(progress.overdue(1000 * kS));
}

TEST_CASE("Le décompte part de la durée attendue puis suit la vitesse observée", "[app][build]") {
  BuildProgress progress(100.0, 0);
  CHECK_THAT(progress.remaining_seconds(20 * kS), WithinAbs(80.0, 1e-6));  // without steps: by time
  CHECK(progress.remaining_seconds(150 * kS) == 0.0);
  // The steps say 50% at 20 s: twice as fast as planned. Weighted total 0.5 × 100 + 0.5 × 40.
  progress.marker(0.50F, "noyaux : 18 / 37");
  CHECK_THAT(progress.remaining_seconds(20 * kS), WithinAbs(50.0, 1e-4));
  // A slow step that stalls pushes the estimate back up, like a file copy.
  CHECK(progress.remaining_seconds(60 * kS) > progress.remaining_seconds(20 * kS) - 40.0);
  progress.finish();
  CHECK(progress.remaining_seconds(60 * kS) == 0.0);
}

TEST_CASE("Les étapes du constructeur Vulkan font suivre la barre et le décompte", "[app][build]") {
  BuildProgress progress(60.0, 0);
  progress.marker(0.40F, "noyaux : 12 / 37");
  CHECK(progress.stepped());
  // 150 real seconds against 60 expected: at twice the planned time, the bar still shows the step.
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
  progress.marker(0.85F, "mesure du temps");  // a marker in the middle: ignored
  CHECK(progress.fraction(kS) == 0.10F);
  progress.marker(1.0F, "terminé");  // 99% at most before the result
  CHECK(progress.fraction(kS) == 0.99F);
}

TEST_CASE("Sans préparation mesurée, la durée par défaut est allongée au-delà de 720p", "[app][build]") {
  CHECK_THAT(expected_build_seconds(720 * 1280), WithinAbs(kDefaultBuildSeconds, 1e-9));
  // A smaller input does not shorten the duration.
  CHECK_THAT(expected_build_seconds(540 * 960), WithinAbs(kDefaultBuildSeconds, 1e-9));
  // 1440p: four times the pixels of 720p, lengthened by pixels^0.8.
  CHECK_THAT(expected_build_seconds(1440 * 2560), WithinAbs(kDefaultBuildSeconds * 3.0314, 1e-2));
  // The duration given by the caller (GMFSS): as is at 720p, longer beyond.
  CHECK_THAT(expected_build_seconds(720 * 1280, 170.0), WithinAbs(170.0, 1e-9));
  CHECK(expected_build_seconds(1152 * 1920, 170.0) > 170.0);
}

}  // namespace
}  // namespace kirari::app::play
