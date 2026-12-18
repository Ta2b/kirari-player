// The grade before the warp (source_grade.h) in the gpu stage, on the rig without a GPU (upscale_rig.h): one
// grade per SPAN, none for a held drawing, the frames marked as graded for the screen (RingFrame::graded),
// and SPAN's tiles (upscale_tiles.h) that start from the output before the grade, or in place without it.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/player/links.h"
#include "chain/run/source_grade.h"
#include "core/clock.h"
#include "kernels/spec/span_tiles.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
namespace {

enum class Answer { Graded, Nothing, Refused };

class CountingGrader final : public SourceGrader {
 public:
  explicit CountingGrader(Answer answer) : answer_(answer) {}
  std::expected<bool, Refusal> grade(gpu::KernelOps& /*ops*/, const gpu::Tensor& rgb, bool /*debanded*/,
                                     const GradedSource& source) override {
    ++calls;
    grade_pts.push_back(source.pts_us);
    graded.push_back(rgb.handle);  // read by the test once the stage is stopped
    if (answer_ == Answer::Refused)
      return std::unexpected(Refusal{.code = RefusalCode::FeatureUnavailable, .detail = "essai"});
    return answer_ == Answer::Graded;
  }
  std::atomic<int> calls{0};
  std::vector<std::int64_t> grade_pts;
  std::vector<std::uintptr_t> graded;  // the tensors graded in place

 private:
  Answer answer_;
};

// Motion RIFE ×2, warp after SPAN, six sources of which 3 holds 2's drawing: SPAN on 1, 2, 4, 5 and 6.
// Without SPAN (span false): slots at the working size.
std::vector<RingFrame> play(Rig& rig, std::shared_ptr<SourceGrader> grader, bool warp_after_span = true,
                            bool span = true) {
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);
  UpscaleSetup s = rig.setup(true);
  if (!span) {
    s.engine = nullptr;
    s.slots = rig.slots(4, kWidth, kHeight);
  }
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = warp_after_span;
  s.grader = std::move(grader);
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(10));  // six sources, one frame between each pair outside the held drawing
  rig.stage.reset();
  return rig.sink.frames();
}

// A clock without a value: playback (tiles only serve in playback), nothing is late.
struct IdleClock final : MasterClock {
  ClockSnapshot snapshot() const override { return {}; }
};

// The difference of each 16 × 16 block of the 320 × 180 working image (20 × 12): a drawing that changes in
// the top-left corner block, nothing elsewhere; each pair is then computed by tiles.
std::vector<std::uint32_t> corner_blocks() {
  std::vector<std::uint32_t> blocks(20 * 12, 0);
  blocks[0] = 1000;
  return blocks;
}

// The native SPAN's grid on the 320 × 180 working image: 64 × 16 tiles.
constexpr kernels::SpanTileGrid kTileGrid{.tile_w = 64,
                                          .tile_h = 16,
                                          .cols = 5,
                                          .rows = 12,
                                          .reach_cols = 1,
                                          .reach_rows = 1,
                                          .shift_step = 2,
                                          .scale = 2};

}  // namespace

TEST_CASE("Étage gpu : grade avant le warp, un grade par SPAN et toutes les images gradées", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  const std::vector<RingFrame> frames = play(rig, grader);
  CHECK(grader->calls == static_cast<int>(rig.backend.count("engine span")));
  CHECK(grader->calls == 5);  // the held drawing reuses 2's graded buffer
  for (const RingFrame& frame : frames) CHECK(frame.graded);
}

TEST_CASE("Étage gpu : Smooth grade le futur dessin à son propre pts", "[app][stage][smooth]") {
  const std::uint32_t hold = GENERATE(2U, 4U);
  Rig rig;
  rig.live->set_keep_poses(false);
  for (std::uint32_t k = 1; k < hold; ++k) rig.backend.score(SourceId{k}, SourceId{k + 1}, 0.0, 10);
  for (std::uint32_t k = 3; k <= hold; ++k) rig.backend.score(SourceId{2}, SourceId{k}, 0.0, 10);
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.smooth_drawings = true;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, hold + 2);
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
  REQUIRE(rig.collect(1 + 2 * (hold - 1) + 2 + 2));
  rig.stage.reset();
  CHECK(grader->grade_pts ==
        std::vector<std::int64_t>{kPeriodUs, (hold + 1) * kPeriodUs, (hold + 2) * kPeriodUs});
}

TEST_CASE("Étage gpu : SPAN de B en avance, le grade et les passes RIFE gardent leur place", "[app][stage]") {
  const bool ahead = GENERATE(false, true);
  INFO("SPAN de B en avance : " << ahead);
  Rig rig;
  rig.live->set_keep_poses(false);
  rig.backend.motion_max(40.0F);
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1}, 1);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.span_early = ahead;
  s.warp_after_span = true;
  s.grader = grader;
  rig.start(std::move(s));

  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // the only slot is taken by A
  REQUIRE(logged(rig, "rife_input"));
  // SPAN of B, then the pair's RIFE passes, all without a slot (upscale_early.cpp), ahead or not.
  REQUIRE(logged(rig, "engine span", 2));
  REQUIRE(logged(rig, "engine rife_motion", 3));
  REQUIRE(rig.collect(5));  // returns A's slot, lets B and the three intermediate instants out
  rig.stage.reset();
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 50'000, 60'000, 70'000, 80'000});
  using Pair = std::pair<std::uint32_t, std::uint32_t>;
  CHECK(rig.backend.warp_pairs() == std::vector<Pair>{{1, 2}, {1, 2}, {1, 2}});
  CHECK(rig.backend.count("engine span") == 2);
  CHECK(rig.backend.count("engine rife_motion") == 3);
  CHECK(rig.backend.rife_ts() == std::vector<float>{0.5F, 0.25F, 0.75F});
  CHECK(grader->calls == 2);
  for (const RingFrame& frame : rig.sink.frames()) CHECK(frame.graded);
}

TEST_CASE("Étage gpu : un refus du SPAN de B en avance est attribué à SPAN", "[app][stage]") {
  using namespace std::chrono_literals;
  Rig rig;
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.span_early = true;
  s.warp_after_span = true;
  rig.start(std::move(s));
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.backend.refuse_engine("span");
  rig.feed(2, 2);
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (rig.reported().empty() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  rig.stage.reset();
  const auto reported = rig.reported();
  REQUIRE(reported.size() == 1);
  CHECK(blamed_stage_key(reported[0].key) == kSpanRefusalKey);
  CHECK(rig.sink.frames().size() == 1);  // no further slot was promised
  CHECK(rig.backend.count("engine rife_motion") == 0);
}

TEST_CASE("Étage gpu : grade avant le warp, rien à grader, l'écran garde le grade", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Nothing);
  const std::vector<RingFrame> frames = play(rig, grader);
  CHECK(grader->calls == 5);
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
}

TEST_CASE("Étage gpu : grade avant le warp refusé, l'étage cesse de grader et la lecture continue",
          "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Refused);
  const std::vector<RingFrame> frames = play(rig, grader);
  CHECK(grader->calls == 1);
  CHECK(rig.reported().empty());
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
}

TEST_CASE("Étage gpu : grade avant le warp sans SPAN, chaque source copiée puis gradée", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  const std::vector<RingFrame> frames = play(rig, grader, false, false);
  CHECK(grader->calls == 6);  // one copy per source, held drawing included: RIFE reads the sources, not them
  for (const RingFrame& frame : frames) CHECK(frame.graded);
}

// Without SPAN, TemporalFix no longer cuts the grade before the warp: each stabilized source is copied then
// graded once, and the screen has nothing left to grade (the grade right after TemporalFix).
TEST_CASE("Étage gpu : grade avant le warp sans SPAN avec TemporalFix, une fois par source", "[app][stage]") {
  Rig rig;
  test::FakeEngine fix{
      "temporalfix",
      {"input_3", "input_0", "input_1", "input_2", "input_4", "input_5", "input_6", "features_0",
       "features_1", "features_2", "features_3", "features_4", "features_5", "features_6"},
      {"output"}};
  test::FakeEngine encoder{"temporalencoder", {"input"}, {"features"}};
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true);
  s.engine = nullptr;
  s.slots = rig.slots(4, kWidth, kHeight);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.temporal_fix = &fix;
  s.temporal_encoder = &encoder;
  s.temporal_features = 16;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
  REQUIRE(rig.collect(11));  // six sources and one frame between each pair
  rig.stage.reset();
  CHECK(rig.backend.count("engine temporalfix") == 6);
  CHECK(grader->calls == 6);
  for (const RingFrame& frame : rig.sink.frames()) CHECK(frame.graded);
}

// DistilDRBA without SPAN, in its motion variant (chain_setup.cpp, build_drba): the warp reads the graded
// copies, the grade runs once per source instead of each displayed frame.
TEST_CASE("Étage gpu : grade avant le warp sans SPAN sous DistilDRBA mouvement", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true);
  s.engine = nullptr;
  s.slots = rig.slots(4, kWidth, kHeight);
  s.rife = nullptr;
  s.distil_drba = &rig.drba_motion;
  s.drba_motion = true;
  s.grader = grader;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(5));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3"});
  CHECK(rig.backend.count("engine drba_motion") == 2);
  CHECK(rig.backend.count("warp_blend") + rig.backend.count("warp_blend_ring") == 2);
  CHECK(grader->calls >= 3);  // one graded copy per source read, none per frame created
  CHECK(grader->calls <= 4);
  for (const RingFrame& frame : rig.sink.frames()) CHECK(frame.graded);
}

TEST_CASE("Étage gpu : grade avant le warp sans warp après SPAN, l'écran grade", "[app][stage]") {
  Rig rig;
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  const std::vector<RingFrame> frames = play(rig, grader, false);
  for (const RingFrame& frame : frames) CHECK_FALSE(frame.graded);
}

// PC trial: native SPAN in 4K, warp after SPAN, grade before the warp; no frame by tiles, since the grade
// rewrote the previous output in place. It is now copied before the grade, and the tiles start from the copy:
// from the third source on (the first has no previous one, the second follows a grade without a copy), never
// from a graded buffer.
TEST_CASE("Étage gpu : grade avant le warp, les tuiles de SPAN partent de la sortie d'avant le grade",
          "[app][stage]") {
  Rig rig;
  IdleClock clock;
  rig.span.offer_tiles(kTileGrid);
  rig.backend.offer_blocks(corner_blocks(), 20);
  auto grader = std::make_shared<CountingGrader>(Answer::Graded);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  s.grader = grader;
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 6);
  REQUIRE(rig.collect(11));  // six sources and one frame between each pair
  rig.stage.reset();
  CHECK(grader->calls == 6);
  // Sources 3 to 6, each with its pair's measurement.
  const std::vector<std::uintptr_t>& from = rig.span.tiles_from();
  CHECK(from.size() == 4);
  for (const std::uintptr_t handle : from) {
    CHECK(handle != 0U);
    CHECK(std::ranges::find(grader->graded, handle) == grader->graded.end());
  }
}

// SPAN alone, without interpolation: the screen grades, and the tiles are done in place, in the output that
// already holds the previous one (no previous tensor given to the engine).
TEST_CASE("Étage gpu : SPAN seul, les tuiles se font sur place", "[app][stage]") {
  Rig rig;
  IdleClock clock;
  rig.span.offer_tiles(kTileGrid);
  rig.backend.offer_blocks(corner_blocks(), 20);
  UpscaleSetup s = rig.setup(false);
  s.grader = std::make_shared<CountingGrader>(Answer::Graded);
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 6);
  REQUIRE(rig.collect(6));
  rig.stage.reset();
  const std::vector<std::uintptr_t>& from = rig.span.tiles_from();
  CHECK(from.size() == 5);  // sources 2 to 6
  for (const std::uintptr_t handle : from) CHECK(handle == 0U);
}

}  // namespace kirari::app::play
