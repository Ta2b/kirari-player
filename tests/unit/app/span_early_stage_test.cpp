// SPAN of b ahead (UpscaleSetup::span_early, the default in playback) in the gpu stage (upscale_span.cpp) on
// the rig without a GPU (upscale_rig.h): SPAN of b queued when the pair arrives, before what the next one
// queues (TemporalFix of c under DistilDRBA), the same output frames; with several lanes, the grade before
// the warp goes on the warp's lane.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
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

// The rank in the log of the n-th entry starting with prefix; the log's size otherwise.
std::size_t rank_of(const std::vector<std::string>& log, std::string_view prefix, std::size_t nth = 1) {
  std::size_t seen = 0;
  for (std::size_t i = 0; i < log.size(); ++i) {
    if (log[i].starts_with(prefix) && ++seen == nth) return i;
  }
  return log.size();
}

// Notes the backend lane at each grade: the one where the stage queued it.
class LaneGrader final : public SourceGrader {
 public:
  explicit LaneGrader(const test::FakeBackend& backend) : backend_(backend) {}
  std::expected<std::uint32_t, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& /*rgb*/,
                                              bool /*debanded*/, const GradedSource& /*source*/) override {
    lanes.push_back(backend_.lane());
    return 1U;
  }
  std::vector<gpu::Lane> lanes;  // read once the stage is stopped

 private:
  const test::FakeBackend& backend_;
};

// Takes the frames given ahead (SourceGrader::feed) into an image of its own, slot 62, then grades those that
// answer says: the third grade (source 3) is left to the screen, or refused, when it does not.
class FedGrader final : public SourceGrader {
 public:
  enum class Third { Graded, LeftToScreen, Refused };
  explicit FedGrader(Third third) : third_(third) {}
  std::expected<bool, Refusal> feed(int width, int height, const Write& write) override {
    const RingSlotDesc image{.index = 62, .width = width, .height = height};
    ready_ += 2;
    if (auto ok = write({.slot = &image, .sync = {.wait_value = ready_ - 1, .signal_value = ready_}}); !ok)
      return std::unexpected(ok.error());
    fed_ = true;
    return true;
  }
  std::expected<std::uint32_t, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& /*rgb*/,
                                              bool /*debanded*/, const GradedSource& source) override {
    fed.push_back(std::exchange(fed_, false));
    pts.push_back(source.pts_us);
    if (pts.size() != 3 || third_ == Third::Graded) return 1U;
    if (third_ == Third::LeftToScreen) return 0U;
    return std::unexpected(Refusal{.code = RefusalCode::VendorCallFailed, .detail = "trial"});
  }
  std::vector<bool> fed;  // for each grade: its frame was there; read once the stage is stopped
  std::vector<std::int64_t> pts;

 private:
  Third third_;
  std::uint64_t ready_ = 1;
  bool fed_ = false;
};

}  // namespace

TEST_CASE("gpu stage: b's SPAN ahead, under DistilDRBA b's SPAN goes before the next one's TemporalFix",
          "[app][stage][temporal]") {
  const bool early = GENERATE(false, true);
  INFO("b's SPAN when the pair arrives: " << early);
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
  // SPAN of 1 leaves at its output, without a pair; 2's follows 3's window without the trial, precedes it
  // with it.
  const std::vector<std::string> log = rig.backend.log();
  const std::size_t span_b = rank_of(log, "engine span", 2);
  const std::size_t window_c = rank_of(log, "temporalfix 3,");
  REQUIRE(span_b < log.size());
  REQUIRE(window_c < log.size());
  CHECK((span_b < window_c) == early);
}

TEST_CASE("gpu stage: b's SPAN ahead, RIFE and deferred TemporalFix, same frames and same grades",
          "[app][stage][temporal]") {
  const bool early = GENERATE(false, true);
  INFO("b's SPAN when the pair arrives: " << early);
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
  // TemporalFix of b before SPAN of b: SPAN reads the stabilized frame.
  const std::vector<std::string> log = rig.backend.log();
  CHECK(rank_of(log, "temporalfix 2,") < rank_of(log, "engine span", 2));
}

TEST_CASE("gpu stage: b's SPAN ahead, the grade before the warp goes on the warp's lane", "[app][stage]") {
  const bool early = GENERATE(false, true);
  const bool one_lane = GENERATE(false, true);
  INFO("b's SPAN when the pair arrives: " << early << ", one lane: " << one_lane);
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
  // The first source, without a pair, is graded at its output, on the upscaling lane.
  CHECK(grader->lanes.front() == gpu::Lane::Upscale);
  const auto on_warp = std::ranges::count(grader->lanes, gpu::Lane::Interpolate);
  CHECK(on_warp == (early && !one_lane ? 3 : 0));
  CHECK(std::ranges::count(grader->lanes, gpu::Lane::Measure) == 0);
}

// The grade is asked for at the pair's first warp, behind the next frame's ingestion and RIFE: its input
// leaves with SPAN, in front of them.
TEST_CASE("gpu stage: b's SPAN ahead goes into the grade's input, before RIFE and the next frame",
          "[app][stage]") {
  const bool early = GENERATE(false, true);
  INFO("b's SPAN when the pair arrives: " << early);
  Rig rig;
  auto grader = std::make_shared<FedGrader>(FedGrader::Third::Graded);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.span_early = early;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"});
  for (const RingFrame& frame : rig.sink.frames()) CHECK(frame.graded);
  CHECK(rig.backend.count("engine span") == 4);
  // The first source, without a pair, is graded at its output.
  CHECK(grader->fed == (early ? std::vector<bool>{false, true, true, true} : std::vector<bool>(4, false)));
  const std::vector<std::string> log = rig.backend.log();
  CHECK(rig.backend.count("write 62") == (early ? 3U : 0U));
  if (early) {
    CHECK(rank_of(log, "write 62") < rank_of(log, "engine rife_motion"));
    CHECK(rank_of(log, "write 62") < rank_of(log, "ingest 3"));
  }
}

TEST_CASE("gpu stage: a frame given to the grade and left ungraded goes through SPAN again", "[app][stage]") {
  const auto third = GENERATE(FedGrader::Third::LeftToScreen, FedGrader::Third::Refused);
  Rig rig;
  auto grader = std::make_shared<FedGrader>(third);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.span_early = true;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"});
  CHECK(frames[2].graded != 0);
  CHECK(frames[4].graded == 0);  // source 3
  // Refused, the grade stops: source 4 goes into its tensor. Left to the screen, source 4 is graded again,
  // and source 3 with it for their warp (SpanStage::pair).
  const bool stops = third == FedGrader::Third::Refused;
  CHECK((frames[6].graded == 0) == stops);
  const std::vector<std::string> log = rig.backend.log();
  CHECK(rig.backend.count("write 62") == (stops ? 2U : 3U));
  // Source 2, graded in place, is done again without the grade for the warp of 2 and 3.
  CHECK(rig.backend.count("engine span") == 6U);
}

}  // namespace kirari::app::play
