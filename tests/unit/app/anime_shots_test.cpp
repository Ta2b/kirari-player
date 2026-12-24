// --anime-shots: the "anime HDR" method decided per shot, eased at cuts (anime_shots.h), and the exposure the
// grade receives (GradeParams::an_lift).
#include "chain/plan/anime_shots.h"

#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/live/chain.h"
#include "app/play/settings/settings.h"
#include "render/grade_params.h"

namespace kirari::app::play {
namespace {

using Catch::Approx;

media::Shot shot_of(float apl) {
  media::Shot s;
  s.apl_mean_nits = apl;
  return s;
}

render::GradeContext pq_context() {
  return render::GradeContext{.route = core::HdrMode::Native,
                              .source_hdr = false,
                              .output_pq = true,
                              .enabled = true,
                              .peak_nits = 1000.0};
}

}  // namespace

TEST_CASE("anime per shot: the series is the median of the known APLs", "[app][anime]") {
  CHECK(series_apl_of({}) == 0.0);
  CHECK(series_apl_of({shot_of(10.0F), shot_of(0.0F), shot_of(80.0F), shot_of(30.0F)}) == Approx(30.0));
}

TEST_CASE("anime per shot: the deep-black series changes at a cut only", "[app][anime]") {
  double shown = 0.0;
  CHECK_FALSE(series_at_cut(40.0, shown, false));  // the pre-analysis refines it in the middle of a shot:
                                                   // nothing
  CHECK(shown == 0.0);
  CHECK(series_at_cut(40.0, shown, true));
  CHECK(shown == 40.0);
  CHECK_FALSE(series_at_cut(40.3, shown, true));  // less than 1%: nothing to redo
  CHECK(shown == 40.0);
  CHECK_FALSE(series_at_cut(60.0, shown, false));
  CHECK(series_at_cut(60.0, shown, true));
  CHECK(shown == 60.0);
}

TEST_CASE("anime per shot: a cut changes at the cut frame, without sliding after it", "[app][anime]") {
  AnimeGlide glide;
  CHECK_FALSE(glide.known());
  const AnimeShotLook dark{.light = {.apl_nits = 10.0, .lit = 0.0}};
  const AnimeShotLook bright{.light = {.apl_nits = 90.0, .lit = 0.4}};
  glide.aim(dark, 1'000'000, true);  // the first shot
  CHECK(glide.at(1'000'000) == dark);
  CHECK_FALSE(glide.gliding(1'000'000));
  glide.aim(bright, 2'000'000, true);  // the cut: at once
  CHECK_FALSE(glide.gliding(2'000'000));
  CHECK(glide.at(2'000'000) == bright);
  // The same shot better known (or the join of two analyses) eases towards its new value; the easing never
  // used to happen.
  AnimeShotLook better = bright;
  better.light.apl_nits = 70.0;
  glide.aim(better, 2'100'000, false);
  CHECK(glide.gliding(2'100'000));
  CHECK(glide.at(2'100'000) == bright);
  const AnimeShotLook half = glide.at(2'100'000 + (kAnimeGlideUs / 2));
  CHECK(half.light.apl_nits < 90.0);
  CHECK(half.light.apl_nits > 70.0);
  CHECK_FALSE(glide.gliding(2'100'000 + kAnimeGlideUs));
  CHECK(glide.at(2'100'000 + kAnimeGlideUs) == better);
  // The same target value again restarts nothing.
  glide.aim(better, 2'500'000, false);
  CHECK_FALSE(glide.gliding(2'500'000));
}

// Per-shot exposure is removed; surfaces keep the same lift whatever the shot's light.
TEST_CASE("anime per shot: surfaces keep the fixed lift, whatever the scene", "[app][anime]") {
  render::GradeSettings s;
  for (const double apl : {5.0, 30.0, 150.0}) {
    s.scene_light = render::SceneLight{.apl_nits = apl, .lit = 0.1};
    const auto decision = render::decide_grade(s, pq_context());
    REQUIRE(decision.has_value());
    CHECK(decision->params.an_lift == render::kAnimeLift);
  }
}

TEST_CASE(
    "anime per shot: in HDR, brightness follows neither the shot nor the scene; in SDR, only the headroom",
    "[app][anime]") {
  // Trial feedback: per-shot exposure and the highlight headroom by scene, amplified by the LUT stack, made
  // the same set jump from one shot to the next. The slab limits bright scenes.
  PlaySettings s;
  s.hdr_native = true;
  const render::GradeChoice still = grade_of(s, 1000);
  REQUIRE(still.pq.has_value());
  REQUIRE(still.sdr_anime.has_value());
  s.grade_values.scene_light = render::SceneLight{.apl_nits = 150.0, .lit = 0.6};  // a very bright scene
  const render::GradeChoice bright = grade_of(s, 1000);
  REQUIRE(bright.pq.has_value());
  REQUIRE(bright.sdr_anime.has_value());
  CHECK(bright.pq->an_lift == Approx(render::kAnimeLift));
  CHECK(bright.pq->fs_apl < 0.0);  // unknown key: the highlight headroom at the peak
  CHECK(*bright.pq == *still.pq);
  // SDR output keeps the per-shot highlight headroom; its surfaces do not move.
  CHECK(bright.sdr_anime->an_lift == still.sdr_anime->an_lift);
  CHECK(bright.sdr_anime->tm_white == still.sdr_anime->tm_white);
  CHECK(bright.sdr_anime->tm_top < still.sdr_anime->tm_top);
}

// The anime's SDR output does not have the LUT stack (calibrated for PQ codes), PQ output does; an HDR source
// is not graded.
TEST_CASE("anime: SDR output cuts the LUT stack, PQ output keeps it", "[app][anime]") {
  PlaySettings s;
  s.hdr_native = true;
  const render::GradeChoice choice = grade_of(s, 1000);
  REQUIRE(choice.pq.has_value());
  REQUIRE(choice.sdr_anime.has_value());
  bool any_look = false;
  for (const double mix : choice.pq->look_mixes) any_look = any_look || mix > 0.0;
  CHECK(any_look);  // the default stack
  for (const double mix : choice.sdr_anime->look_mixes) CHECK(mix == 0.0);
  CHECK(choice.sdr_anime->look_pq == 0.0);
  CHECK(choice.sdr_anime->sdr_tm == 1.0);
  CHECK(choice.pq->sdr_tm == 0.0);
  const render::GradeChoice hdr_source = grade_of(s, 1000, {}, {}, true);
  CHECK_FALSE(hdr_source.pq.has_value());
  CHECK_FALSE(hdr_source.sdr_anime.has_value());
}

TEST_CASE("anime: the SDR output does not follow the display's HDR peak", "[app][anime]") {
  // A display in HDR in the system, whose peak the content sees falls to 203 nits (KDE's SDR brightness at
  // the panel's peak): its shoulder started under the lifted white, and the SDR image lost its whites.
  PlaySettings s;
  s.hdr_native = GENERATE(false, true);
  const render::GradeChoice reference = grade_of(s, 1000);
  REQUIRE(reference.sdr_anime.has_value());
  CHECK(reference.sdr_anime->peak == render::grade_limits::kDefaultPeakNits);
  for (const int peak : {203, 250, 400, 1600}) {
    CAPTURE(peak);
    const render::GradeChoice choice = grade_of(s, peak);
    REQUIRE(choice.sdr_anime.has_value());
    CHECK(*choice.sdr_anime == *reference.sdr_anime);
    REQUIRE(choice.pq.has_value());
    CHECK(choice.pq->peak == peak);
  }
  s.true_hdr_peak = 250;  // set by hand: the HDR output's too
  CHECK(*grade_of(s, 1000).sdr_anime == *reference.sdr_anime);
}

TEST_CASE("anime: the pep in % becomes the grade's contrast and saturation", "[app][anime]") {
  render::GradeSettings s;
  const auto plain = render::decide_grade(s, pq_context());
  REQUIRE(plain.has_value());
  CHECK(plain->params.an_punch == Approx(0.0));
  CHECK(plain->params.an_chroma == Approx(1.0));
  s.anime_contrast = 150;
  s.anime_saturation = 120;
  const auto peps = render::decide_grade(s, pq_context());
  REQUIRE(peps.has_value());
  CHECK(peps->params.an_punch == Approx(0.5));
  CHECK(peps->params.an_chroma == Approx(1.2));
}

}  // namespace kirari::app::play
