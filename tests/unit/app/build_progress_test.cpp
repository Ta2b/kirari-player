// Percentage of an engine's preparation: by elapsed time, Vulkan builder steps, marker floors, expected
// duration without a measured preparation.
#include "app/play/ui/build_progress.h"

#include <cstdint>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "app/play/player/player_engines.h"

namespace kirari::app::play {
namespace {

using Catch::Matchers::WithinAbs;
constexpr std::int64_t kS = 1'000'000;

TEST_CASE("The bar advances with elapsed time and only reaches 100% at the end", "[app][build]") {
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

TEST_CASE("A build much longer than planned switches to a bar without percentage (B24-08)", "[app][build]") {
  BuildProgress progress(60.0, 10 * kS);
  CHECK_FALSE(progress.overdue(40 * kS));
  CHECK_FALSE(progress.overdue(100 * kS));  // 90 s elapsed: exactly one and a half times
  CHECK(progress.overdue(101 * kS));
  progress.finish();
  CHECK_FALSE(progress.overdue(1000 * kS));
}

TEST_CASE("The countdown starts from the expected duration then follows the observed speed", "[app][build]") {
  BuildProgress progress(100.0, 0);
  CHECK_THAT(progress.remaining_seconds(20 * kS), WithinAbs(80.0, 1e-6));  // without steps: by time
  CHECK(progress.remaining_seconds(150 * kS) == 0.0);
  // The steps say 50% at 20 s: twice as fast as planned. Whole duration 0.5 × 100 + 0.5 × 40 = 70, half of it
  // left.
  progress.marker(0.50F, "kernels: 18 / 37");
  CHECK_THAT(progress.remaining_seconds(20 * kS), WithinAbs(35.0, 1e-4));
  // A step that stalls pushes the estimate up, like a file copy (D38-01: it stayed at 30 s whatever the
  // wait).
  CHECK(progress.remaining_seconds(60 * kS) > progress.remaining_seconds(20 * kS));
  CHECK_THAT(progress.remaining_seconds(60 * kS), WithinAbs(55.0, 1e-4));
  progress.finish();
  CHECK(progress.remaining_seconds(60 * kS) == 0.0);
}

TEST_CASE("The Vulkan builder's steps make the bar and the countdown follow", "[app][build]") {
  BuildProgress progress(60.0, 0);
  progress.marker(0.40F, "kernels: 12 / 37");
  CHECK(progress.stepped());
  // 150 real seconds against 60 expected: at twice the planned time, the bar still shows the step.
  CHECK_THAT(progress.fraction(120 * kS), WithinAbs(0.40, 1e-6));
  CHECK(progress.remaining_seconds(120 * kS) > 0.0);
  CHECK(build_stage_text("pipelines: 5 / 12") == "Compiling the kernels");
  CHECK(build_stage_text("kernels: 12 / 37") == "Measuring kernels");
  CHECK(build_stage_text("gate: 2 / 3") == "Checking quality");
  // F38-11: the builder's other words are translated too, an unknown one is not shown raw.
  CHECK(build_stage_text("import") == "Reading the model");
  CHECK(build_stage_text("lowered") == "Writing the kernels");
  CHECK(build_stage_text("something new").empty());
}

TEST_CASE("The pipelines created move the bar too", "[app][build]") {
  BuildProgress progress(60.0, 0);
  progress.marker(0.20F, "pipelines: 6 / 12");
  CHECK(progress.stepped());
  CHECK_THAT(progress.fraction(kS), WithinAbs(0.20, 1e-6));
}

TEST_CASE("The bar does not go back when the builder's steps take over from the time", "[app][build]") {
  BuildProgress progress(20.0, 0);
  CHECK_THAT(progress.fraction(8 * kS), WithinAbs(0.40, 1e-4));
  progress.marker(0.12F, "kernels: 5 / 37");  // slower than planned
  CHECK_THAT(progress.fraction(9 * kS), WithinAbs(0.40, 1e-4));
  progress.marker(0.55F, "kernels: 20 / 37");
  CHECK_THAT(progress.fraction(30 * kS), WithinAbs(0.55, 1e-4));
  // The countdown follows the steps, not the fraction held on screen.
  CHECK(progress.remaining_seconds(30 * kS) > 0.0);
}

TEST_CASE("Without builder steps, only the start and end marks serve as a floor", "[app][build]") {
  BuildProgress progress(100.0, 0);
  progress.marker(0.10F, "import");
  CHECK(progress.fraction(kS) == 0.10F);
  progress.marker(0.85F, "timing");  // a marker in the middle: ignored
  CHECK(progress.fraction(kS) == 0.10F);
  progress.marker(1.0F, "done");  // 99% at most before the result
  CHECK(progress.fraction(kS) == 0.99F);
}

TEST_CASE("Without a measured build, the default duration is lengthened beyond 720p", "[app][build]") {
  CHECK_THAT(expected_build_seconds(720 * 1280), WithinAbs(kDefaultBuildSeconds, 1e-9));
  // A smaller input does not shorten the duration.
  CHECK_THAT(expected_build_seconds(540 * 960), WithinAbs(kDefaultBuildSeconds, 1e-9));
  // 1440p: four times the pixels of 720p, lengthened by pixels^0.8.
  CHECK_THAT(expected_build_seconds(1440 * 2560), WithinAbs(kDefaultBuildSeconds * 3.0314, 1e-2));
  // The duration given by the caller (GMFSS): as is at 720p, longer beyond.
  CHECK_THAT(expected_build_seconds(720 * 1280, 170.0), WithinAbs(170.0, 1e-9));
  CHECK(expected_build_seconds(1152 * 1920, 170.0) > 170.0);
}

TEST_CASE("A first preparation announces no duration, a measured one does", "[app][build]") {
  const BuildProgress progress(170.0, 0);
  EngineLabel engine{.name = "GMFSS", .expected_s = 170.0};
  const std::string first = preparation_text(engine, progress, 20 * kS).str();
  CHECK(first.contains("0:20 elapsed"));
  CHECK_FALSE(first.contains("left"));
  engine.expected_known = true;
  // 150 s left, shown rounded up to the minute beyond two.
  CHECK(preparation_text(engine, progress, 20 * kS).str().contains("3:00 left"));
}

TEST_CASE("D38-01: a build ten times longer than planned does not promise its end in seconds",
          "[app][build]") {
  BuildProgress progress(60.0, 0);
  progress.marker(0.50F, "kernels: 18 / 37");
  // Still at half after ten minutes: far more than the 30 s the expected duration alone would leave.
  CHECK(progress.remaining_seconds(600 * kS) > 300.0);
  progress.marker(0.90F, "gate: 2 / 3");
  CHECK(progress.remaining_seconds(600 * kS) > 50.0);
}

}  // namespace
}  // namespace kirari::app::play
