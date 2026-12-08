// SPAN de b en avance (UpscaleSetup::span_early, le défaut en lecture) dans l'étage gpu (upscale_span.cpp)
// sur le banc sans GPU (upscale_rig.h) : SPAN de b enfilé à l'arrivée de la paire, avant ce que la suivante
// enfile (TemporalFix de c sous DistilDRBA), les mêmes images en sortie ; avec plusieurs voies, le grade
// avant le warp part sur la voie du warp.
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "chain/run/source_grade.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
namespace {

test::FakeEngine temporal_engine() {
  return {"temporalfix",
          {"input_3", "input_0", "input_1", "input_2", "input_4", "input_5", "input_6", "features_0",
           "features_1", "features_2", "features_3", "features_4", "features_5", "features_6"},
          {"output"}};
}

test::FakeEngine temporal_encoder() {
  return {"temporalencoder", {"input"}, {"features"}};
}

void use_temporal(UpscaleSetup& s, test::FakeEngine& fix, test::FakeEngine& encoder) {
  s.temporal_fix = &fix;
  s.temporal_encoder = &encoder;
  s.temporal_features = 16;
}

// Le rang dans le journal de la n-ième entrée qui commence par prefix ; la taille du journal sinon.
std::size_t rank_of(const std::vector<std::string>& log, std::string_view prefix, std::size_t nth = 1) {
  std::size_t seen = 0;
  for (std::size_t i = 0; i < log.size(); ++i) {
    if (log[i].starts_with(prefix) && ++seen == nth) return i;
  }
  return log.size();
}

// Note la voie du backend à chaque grade : celle où l'étage l'a enfilé.
class LaneGrader final : public SourceGrader {
 public:
  explicit LaneGrader(const test::FakeBackend& backend) : backend_(backend) {}
  std::expected<bool, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& /*rgb*/, bool /*debanded*/,
                                     const GradedSource& /*source*/) override {
    lanes.push_back(backend_.lane());
    return true;
  }
  std::vector<gpu::Lane> lanes;  // lu une fois l'étage arrêté

 private:
  const test::FakeBackend& backend_;
};

}  // namespace

TEST_CASE("Étage gpu : SPAN de b en avance, sous DistilDRBA SPAN de b passe avant TemporalFix de la suivante",
          "[app][stage][temporal]") {
  const bool early = GENERATE(false, true);
  INFO("SPAN de b à l'arrivée de la paire : " << early);
  Rig rig;
  test::FakeEngine fix = temporal_engine();
  test::FakeEngine encoder = temporal_encoder();
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba_motion;
  s.drba_motion = true;
  s.warp_after_span = true;
  s.span_early = early;
  use_temporal(s, fix, encoder);
  rig.start(std::move(s));
  rig.feed(1, 8);
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"});
  CHECK(rig.backend.count("engine drba_motion") == 3);
  CHECK(rig.backend.count("engine span") == 4);
  // SPAN de 1 part à sa sortie, sans paire ; celui de 2 suit la fenêtre de 3 sans l'essai, la précède avec.
  const std::vector<std::string> log = rig.backend.log();
  const std::size_t span_b = rank_of(log, "engine span", 2);
  const std::size_t window_c = rank_of(log, "temporalfix 3,");
  REQUIRE(span_b < log.size());
  REQUIRE(window_c < log.size());
  CHECK((span_b < window_c) == early);
}

TEST_CASE("Étage gpu : SPAN de b en avance, RIFE et TemporalFix différé, mêmes images et mêmes grades",
          "[app][stage][temporal]") {
  const bool early = GENERATE(false, true);
  INFO("SPAN de b à l'arrivée de la paire : " << early);
  Rig rig;
  test::FakeEngine fix = temporal_engine();
  test::FakeEngine encoder = temporal_encoder();
  auto grader = std::make_shared<LaneGrader>(rig.backend);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.span_early = early;
  s.grader = grader;
  use_temporal(s, fix, encoder);
  rig.start(std::move(s));
  rig.feed(1, 8);
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"});
  CHECK(rig.backend.count("engine span") == 4);
  CHECK(grader->lanes.size() == 4);
  for (const RingFrame& frame : rig.sink.frames()) CHECK(frame.graded);
  // TemporalFix de b avant SPAN de b : SPAN lit l'image stabilisée.
  const std::vector<std::string> log = rig.backend.log();
  CHECK(rank_of(log, "temporalfix 2,") < rank_of(log, "engine span", 2));
}

TEST_CASE("Étage gpu : SPAN de b en avance, le grade avant le warp part sur la voie du warp",
          "[app][stage]") {
  const bool early = GENERATE(false, true);
  const bool one_lane = GENERATE(false, true);
  INFO("SPAN de b à l'arrivée de la paire : " << early << ", une voie : " << one_lane);
  Rig rig;
  rig.backend.offer_lanes(3);
  auto grader = std::make_shared<LaneGrader>(rig.backend);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.span_early = early;
  s.one_lane = one_lane;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"});
  REQUIRE(grader->lanes.size() == 4);
  // La première source, sans paire, est gradée à sa sortie, sur la voie de l'agrandissement.
  CHECK(grader->lanes.front() == gpu::Lane::Upscale);
  const auto on_warp = std::ranges::count(grader->lanes, gpu::Lane::Interpolate);
  CHECK(on_warp == (early && !one_lane ? 3 : 0));
  CHECK(std::ranges::count(grader->lanes, gpu::Lane::Measure) == 0);
}

}  // namespace kirari::app::play
