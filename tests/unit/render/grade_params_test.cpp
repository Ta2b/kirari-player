// decide_grade(): the values of the guided anime grade's //!PARAM (anime-hdr-params.hook) for a given route,
// source and display.
#include "render/grade_params.h"

#include <cmath>
#include <limits>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace kirari::render {
namespace {

using Catch::Approx;

GradeContext pq_context(core::HdrMode route, double peak = 1000.0) {
  return GradeContext{
      .route = route, .source_hdr = false, .output_pq = true, .enabled = true, .peak_nits = peak};
}

// The response of the grade sliders (grade_params.cpp): power 0.7 over the travel, end stop pushed by `gain`.
double resp(double x, double hi, double gain) {
  return gain * hi * std::pow(x / hi, 0.7);
}

}  // namespace

TEST_CASE("native route: source white at 203 nits, paper white at half the peak") {
  GradeSettings settings;
  settings.shadows = 0.5;
  const auto decision = decide_grade(settings, pq_context(core::HdrMode::Native, 800.0));
  REQUIRE(decision);
  CHECK(decision->mode == GradeMode::Native);
  const GradeParams& p = decision->params;
  CHECK(p.peak == 800.0);
  CHECK(p.paper == 400.0);  // half the peak
  CHECK(p.adapt == 1.0);
  CHECK(p.sdr_white == 203.0);
  CHECK(p.shadows == Approx(resp(0.5, 0.8, 1.2)));
  CHECK(p.black_hi == 0.0);  // without true black
}

// The SDR output has no grade of its own anymore: it takes the PQ grade brought back to SDR (sdr_tonemap).
TEST_CASE("SDR output: no grade of its own, the anime method brings the PQ grade back to it") {
  GradeSettings settings;
  for (const core::HdrMode route : {core::HdrMode::Off, core::HdrMode::Native}) {
    auto context = pq_context(route);
    context.output_pq = false;
    const auto decision = decide_grade(settings, context);
    REQUIRE(decision);
    CHECK(decision->mode == GradeMode::Neutral);
  }
}

TEST_CASE("SDR mode on an HDR10 output is graded at paper white") {
  GradeSettings settings;
  const auto off = decide_grade(settings, pq_context(core::HdrMode::Off));
  REQUIRE(off);
  CHECK(off->mode == GradeMode::Native);
  CHECK(off->params.adapt == 0.0);
  CHECK(off->params.paper == 203.0);  // the fixed paper white
  // Under a low peak, paper white stays at 75% of the peak.
  const auto low = decide_grade(settings, pq_context(core::HdrMode::Off, 200.0));
  REQUIRE(low);
  CHECK(low->params.paper == 150.0);
  // An HDR source in SDR mode stays neutral.
  auto hdr_source = pq_context(core::HdrMode::Off);
  hdr_source.source_hdr = true;
  CHECK(decide_grade(settings, hdr_source)->mode == GradeMode::Neutral);
}

TEST_CASE("the grade stays neutral outside its conditions") {
  GradeSettings settings;
  auto context = pq_context(core::HdrMode::Native);
  context.enabled = false;
  CHECK(decide_grade(settings, context)->mode == GradeMode::Neutral);
  settings.grade = false;
  CHECK(decide_grade(settings, pq_context(core::HdrMode::Native))->mode == GradeMode::Neutral);
}

TEST_CASE("an HDR source is not graded") {
  GradeSettings settings;
  auto context = pq_context(core::HdrMode::Native);
  context.source_hdr = true;
  CHECK(decide_grade(settings, context)->mode == GradeMode::Neutral);
}

TEST_CASE("the pep of the anime pass and the scene's light") {
  GradeSettings settings;
  settings.anime_contrast = 150;
  settings.anime_saturation = 80;
  settings.scene_light = SceneLight{.apl_nits = 40.0, .lit = 0.1};
  const auto decision = decide_grade(settings, pq_context(core::HdrMode::Native));
  REQUIRE(decision);
  const GradeParams& p = decision->params;
  CHECK(p.an_punch == Approx(0.5));
  CHECK(p.an_chroma == Approx(0.8));
  CHECK(p.fs_apl == Approx(40.0));
  CHECK(p.an_lift == kAnimeLift);
  // Without known light: the average luminance stays unknown, the lift fixed.
  const auto plain = decide_grade(GradeSettings{}, pq_context(core::HdrMode::Native));
  REQUIRE(plain);
  CHECK(plain->params.fs_apl < 0.0);
  CHECK(plain->params.an_lift == kAnimeLift);
}

TEST_CASE("an out-of-range setting is refused, naming the field") {
  GradeSettings settings;
  settings.black_lo = 51.0;
  auto refused = decide_grade(settings, pq_context(core::HdrMode::Native));
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  CHECK(refused.error().detail.starts_with("grade.black_lo"));
  settings = GradeSettings{};
  settings.shadows = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(check_grade_settings(settings));
  CHECK_FALSE(decide_grade(GradeSettings{}, pq_context(core::HdrMode::Native, 99.0)));
}

TEST_CASE("a float slider pushed to its bound keeps the grade") {
  // 0.8f read back as a double is 0.800000012: at the end of the Deep blacks slider, the whole grade was
  // refused.
  GradeSettings settings;
  settings.shadows = static_cast<double>(0.8F);
  CHECK(check_grade_settings(settings));
  CHECK(decide_grade(settings, pq_context(core::HdrMode::Native)));
  settings.shadows = 0.81;
  CHECK_FALSE(check_grade_settings(settings));
}

TEST_CASE("true black: thresholds drawn from the measured ramp") {
  // Source black lifted to 0.02 nit, then one step every 0.01 nit.
  std::vector<double> ramp(kBlackRampSteps);
  for (std::size_t k = 0; k < ramp.size(); ++k) ramp[k] = 0.02 + 0.01 * static_cast<double>(k);
  const auto two = black_thresholds(ramp, 2.0);
  REQUIRE(two);
  CHECK(two->lo == Approx(0.025));  // between black and the first step
  CHECK(two->hi == Approx(0.04));   // the second step
  const auto half = black_thresholds(ramp, 2.5);
  REQUIRE(half);
  CHECK(half->hi == Approx(0.045));
  // Flat or failed: nothing.
  CHECK_FALSE(black_thresholds(std::vector<double>(kBlackRampSteps, 0.0), 2.0));
  CHECK_FALSE(black_thresholds(std::vector<double>{0.1}, 2.0));
  // A raised output, the first step above the thresholds' range: nothing, rather than a decision that
  // refuses the whole grade (E23-11).
  for (std::size_t k = 0; k < ramp.size(); ++k) ramp[k] = 60.0 + static_cast<double>(k);
  CHECK_FALSE(black_thresholds(ramp, 2.0));
}

TEST_CASE("grade settings: the anime pass's percentages out of range are refused (E23-12)", "[render]") {
  GradeSettings settings;
  CHECK(check_grade_settings(settings));
  settings.anime_contrast = 300;
  CHECK_FALSE(check_grade_settings(settings));
  settings.anime_contrast = 200;
  settings.anime_saturation = -10;
  CHECK_FALSE(check_grade_settings(settings));
}

TEST_CASE("anime SDR output: surfaces at SDR white, headroom for the shot's highlights, true black kept",
          "[render]") {
  GradeParams p;
  p.peak = 800.0;
  p.paper = 400.0;
  p.sdr_white = 203.0;
  p.an_lift = 1.15;
  p.black_lo = 0.1;
  p.black_hi = 2.0;
  p.fs_apl = 10.0;        // dark scene: the whole margin
  p.look_mixes[0] = 1.0;  // the HDR stack
  p.look_mixes[10] = 0.5;
  p.look_pq = 1.0;
  p.emit_strength = 1.0;
  p.emit_view = 1.0;
  sdr_tonemap(p);
  CHECK(p.look_mixes[0] == 0.0);
  CHECK(p.look_mixes[10] == 0.0);
  CHECK(p.look_pq == 0.0);
  CHECK(p.emit_strength == 0.0);
  CHECK(p.emit_view == 0.0);
  CHECK(p.sdr_tm == 1.0);
  // The true black announced by the panel also applies on an SDR output.
  CHECK(p.black_lo == 0.1);
  CHECK(p.black_hi == 2.0);
  CHECK(p.tm_white == Approx(203.0 * 1.15));
  CHECK(p.tm_top == Approx(800.0));
  p.fs_apl = 203.0;  // very bright scene: half the peak
  sdr_tonemap(p);
  CHECK(p.tm_top == Approx(400.0));
  p.peak = 200.0;  // never below the surfaces
  sdr_tonemap(p);
  CHECK(p.tm_top == Approx(1.25 * p.tm_white));
}

// In SDR output, the per-shot exposure was canceled by tm_white, which followed an_lift. Decision: stable
// surfaces, per-shot exposure removed. A surface comes out at the same level of SDR white in a dark or bright
// shot; only the highlight margin (tm_top) follows the shot.
TEST_CASE("anime SDR output: surfaces do not move from one shot to the next (C41-01)", "[render]") {
  const auto sdr_anime = [](double apl) {
    GradeSettings s;
    s.scene_light = SceneLight{.apl_nits = apl, .lit = 0.1};
    const auto d = decide_grade(s, pq_context(core::HdrMode::Native));
    REQUIRE(d);
    GradeParams p = d->params;
    sdr_tonemap(p);
    return p;
  };
  const GradeParams dark = sdr_anime(5.0);
  const GradeParams bright = sdr_anime(150.0);
  CHECK(dark.an_lift == kAnimeLift);
  CHECK(bright.an_lift == kAnimeLift);
  CHECK(dark.tm_white == bright.tm_white);
  CHECK(dark.tm_top > bright.tm_top);
}

}  // namespace kirari::render
