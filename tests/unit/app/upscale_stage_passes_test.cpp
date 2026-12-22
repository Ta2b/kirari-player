// The gpu stage, what it pays and what it writes in two Fast cases: motion RIFE without "keep poses" at a
// single instant outside the middle, and DistilDRBA whose output in charge of writing b becomes late while it
// waits for a slot; and the first pair of a shot with poses, which waits for its own measurement.
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "captured_log.h"
#include "chain/run/live_settings.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
using namespace std::chrono_literals;

namespace {

// A clock the test moves while the gpu thread reads it (like late_fate_stage_test.cpp).
struct JumpClock final : MasterClock {
  mutable std::mutex mutex;
  ClockSnapshot value;
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex);
    return value;
  }
  void jump(std::int64_t media_us) {
    const std::scoped_lock lock(mutex);
    value.media_us = media_us;
    value.host_us = host_now_us();
  }
};

}  // namespace

TEST_CASE("gpu stage: RIFE motion without poses, an instant off the middle, a single pass per pair (B09-01)",
          "[app][stage]") {
  Rig rig;
  rig.live->set_keep_poses(false);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 2});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 5);  // four pairs: t = 2/3, then 1/3 and the source, twice
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2-3", "3", "3-4", "4-5", "5"});
  CHECK(rig.backend.count("warp_blend") == 4);
  // Before: 8 (the middle pass, which nothing read, then the instant's).
  CHECK(rig.backend.count("engine rife_motion") == 4);
}

// The encoding kept by the fused RIFE: the stage tells the engine about another instant of the same frames
// (next_times_only) and the following pair (next_pair_follows), never across a cut or a skipped pair.
TEST_CASE("gpu stage: RIFE ×3, the encoding reused at the next instants and at the following pair",
          "[app][stage]") {
  const int lanes = GENERATE(1, 3);  // one or two input buffers in turn
  Rig rig;
  rig.backend.offer_lanes(lanes);
  rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
  rig.feed(1, 4);  // three pairs, two instants each
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  INFO(lanes << " lane(s)");
  CHECK(rig.backend.count("engine rife") == 6);
  CHECK(rig.rife.times_only() == 3);  // the second instant of each pair
  CHECK(rig.rife.follows() == 2);     // the first instant of (2,3) and of (3,4)
}

TEST_CASE("gpu stage: RIFE ×2, B's encoding reused for A, forgotten at the cut", "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{3}, SourceId{4}, 0.5, 1000);  // scene cut: (3,4) without a pass
  rig.start(rig.setup(true));
  rig.feed(1, 6);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4", "4-5", "5", "5-6", "6"});
  CHECK(rig.backend.count("engine rife") == 4);
  CHECK(rig.rife.times_only() == 0);  // one instant per pair
  // (2,3) follows (1,2) and (5,6) follows (4,5); (4,5) follows nothing, the previous pass was (2,3).
  CHECK(rig.rife.follows() == 2);
}

// Fast, fate of late frames judged (late_fate), two frames per pair: (2, 3) is a held drawing, instant t =
// 1/2 of pair (1, 2) must write b. It is judged Write, waits for the only slot, then becomes late during the
// wait: Late. Source 2, still on time, must then be written; before, it came out Same and 2 was never shown.
TEST_CASE("gpu stage: DistilDRBA, held b passed late while waiting for a slot, source 2 is written (B09-03)",
          "[app][stage]") {
  Rig rig;
  JumpClock clock;
  clock.value =
      ClockSnapshot{.media_us = 0, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 20'000, host_now_us());
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);  // (b, after) held
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  s.skip_held = true;
  s.late_fate = true;
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // source 1 holds the only slot
  rig.feed(3, 3);                  // the pair (1, 2) is prepared on time, b waits for the slot
  // The measurements of (2, 3) read back: the pair (1, 2) is decided. Whether the clock jumps before or after
  // b's first judgement, source 2 must be written.
  REQUIRE(logged(rig, "scores_take"));
  clock.jump(70'000);  // instant 1/2 (60,000) has passed, source 2 (80,000) has not
  rig.release_all();
  rig.feed(4, 5);
  (void)rig.collect(4, true, 1500ms);
  rig.stage.reset();
  const std::vector<std::string> shape = shape_of(rig.sink.frames());
  REQUIRE(shape.size() >= 2);
  CHECK(shape[1] == "2");
}

TEST_CASE("gpu stage: RIFE motion with poses, the first pair of a shot waits for its measurement (C09-04)",
          "[app][stage]") {
  // A shot that starts with strong motion: without a previous pair to decide, the first pair measures its own
  // and has RIFE at each instant, instead of the extrapolated middle (doubled outlines).
  Rig rig;
  rig.live->set_keep_poses(true);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(40.0F);
  rig.feed(1, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  // (1,2): the middle, its awaited measurement (strong), RIFE at 1/3 and 2/3. (2,3) waits for its own
  // measurement too (F10-02): likewise.
  CHECK(rig.backend.count("engine rife_motion") == 3 + 3);
  CHECK(rig.backend.count("flow_max_start") == 2);
  CHECK(rig.backend.count("flow_max_take") == 2);
  CHECK(rig.backend.count("flow_max_now") == 0);
}

// A strong pair after a calm one is decided on its own middle, not on the calm pair before it: decided late,
// it kept the extrapolated middle at 1/3 and 2/3 (doubled outlines at every start of motion).
TEST_CASE("gpu stage: RIFE motion ×3, a strong pair after a calm one runs RIFE at each instant (F10-02)",
          "[app][stage]") {
  const bool poses = GENERATE(false, true);
  Rig rig;
  rig.live->set_keep_poses(poses);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(2.0F);  // (1,2) calm: its middle alone
  rig.feed(1, 2);
  REQUIRE(rig.collect(3));
  REQUIRE(rig.backend.count("engine rife_motion") == 1);
  rig.backend.motion_max(40.0F);  // (2,3) strong
  rig.feed(3, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  INFO((poses ? "poses kept" : "without poses"));
  // (2,3): its middle, then RIFE at 1/3 and 2/3.
  CHECK(rig.backend.count("engine rife_motion") == 1 + 3);
}

TEST_CASE("gpu stage: RIFE motion with poses, the middle of a strong pair after a held drawing follows RIFE",
          "[app][stage]") {
  // A drawing on twos that moves fast: (1,2) strong, (2,3) held, (3,4) strong. Instants 1/4 and 3/4 of (3,4)
  // are RIFE at the exact instant; the middle kept the poses (b from 1/2) and the frame at 3/4 went
  // backwards.
  Rig rig;
  rig.live->set_keep_poses(true);
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);  // held drawing
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(40.0F);
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(rig.backend.count("warp_blend_poses") + rig.backend.count("warp_blend_poses_ring") == 0);
}

namespace {

// Two pairs of RIFE motion, played to the end: the final log says what they took.
void play_two_pairs(bool poses, Factor factor, float motion) {
  Rig rig;
  rig.live->set_keep_poses(poses);
  UpscaleSetup s = rig.setup(true, factor);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(motion);
  rig.feed(1, 3);
  REQUIRE(rig.collect(static_cast<std::size_t>((2 * factor.num / factor.den) + 1)));
}

}  // namespace

TEST_CASE("gpu stage: RIFE motion, each readback of the motion is timed in the log", "[app][stage]") {
  const auto [poses, factor, readbacks] = GENERATE(table<bool, Factor, std::string>({
      // Each pair waits for its own measurement.
      {true, {.num = 3, .den = 1}, "(2)"},
      // Read back at the next pair: the last measurement never is.
      {true, {.num = 2, .den = 1}, "(1)"},
      // Each pair is decided on its middle.
      {false, {.num = 3, .den = 1}, "(2)"},
  }));
  const test::CapturedLog log;
  play_two_pairs(poses, factor, 2.0F);
  INFO((poses ? "poses kept, x" : "without poses, x") << factor.num);
  CHECK(log.line("host profile · wait from motion").ends_with(readbacks));
}

TEST_CASE("gpu stage: RIFE motion, the log counts each pair by its passes", "[app][stage]") {
  struct Case {
    bool poses;
    Factor factor;
    float motion;  // of both pairs, in pixels
    std::string counts;
  };
  const auto played = GENERATE(values<Case>({
      {true, {.num = 3, .den = 1}, 2.0F, "2 passes; 2 pairs with one pass, 0 with several (of which 0"},
      {true, {.num = 3, .den = 1}, 40.0F, "6 passes; 0 pairs with one pass, 2 with several (of which 0"},
      {true, {.num = 2, .den = 1}, 40.0F, "2 passes; 2 pairs with one pass, 0 with several (of which 0"},
      {false, {.num = 3, .den = 1}, 2.0F, "2 passes; 2 pairs with one pass, 0 with several (of which 0"},
      // The second pair starts strong: no middle pass.
      {false, {.num = 3, .den = 1}, 40.0F, "5 passes; 0 pairs with one pass, 2 with several (of which 1"},
      {false, {.num = 2, .den = 1}, 40.0F, "2 passes; 2 pairs with one pass, 0 with several (of which 0"},
      // A single instant, off the middle: its pass alone.
      {false, {.num = 3, .den = 2}, 2.0F, "2 passes; 2 pairs with one pass, 0 with several (of which 0"},
  }));
  const test::CapturedLog log;
  play_two_pairs(played.poses, played.factor, played.motion);
  INFO((played.poses ? "poses kept, x" : "without poses, x")
       << played.factor.num << "/" << played.factor.den);
  CHECK(log.line("RIFE motion:").starts_with("RIFE motion: " + played.counts));
}

// Passes on arrival (upscale_early.cpp): a strong pair queues all its RIFE passes before having a slot for
// its first frame.
TEST_CASE("gpu stage: strong RIFE motion, the pair's passes queued before its slot", "[app][stage]") {
  Rig rig;
  rig.live->set_keep_poses(false);
  UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1}, 1);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.backend.motion_max(40.0F);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // source 1 holds the only slot
  // (1,2): the middle, its measurement (strong), then RIFE at 1/4 and 3/4, all without a slot.
  REQUIRE(logged(rig, "engine rife_motion", 3));
  CHECK(rig.backend.count("warp_blend") == 0);
  rig.feed(3, 3);
  REQUIRE(rig.collect(9));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "1-2", "1-2", "2", "2-3", "2-3", "2-3", "3"});
  // (2,3) follows a strong pair: RIFE straight away at the three instants, without a middle.
  CHECK(rig.backend.count("engine rife_motion") == 3 + 3);
  CHECK(rig.backend.count("warp_blend") == 6);
}

}  // namespace kirari::app::play
