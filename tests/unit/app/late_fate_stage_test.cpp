// "One frame at a time" producer (UpscaleSetup::late_fate): each instant is compared with the clock predicted
// just before it is computed. Here, the clock jumps while the pair waits for a slot: with late_fate, its past
// instants are neither computed nor written; without it, they come out late.
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "chain/run/live_settings.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
using namespace std::chrono_literals;

namespace {

// A clock the test moves while the gpu thread reads it.
struct MovingClock final : MasterClock {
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

struct Played {
  std::vector<std::string> shape;
  std::size_t rife = 0;
  std::size_t span = 0;
  std::size_t drba = 0;
};

Played play(bool late_fate, bool drba = false) {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = 0, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 6'060, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = late_fate;
  if (drba) {
    s.rife = nullptr;
    s.distil_drba = &rig.drba_motion;
    s.drba_motion = true;
    s.warp_after_span = true;
  }
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  if (drba) rig.feed(2, 2);              // DistilDRBA waits for the next frame to show source 1
  REQUIRE(rig.collect(1, false));        // the only slot is held
  rig.feed(drba ? 3 : 2, drba ? 3 : 2);  // the pair (1, 2) is prepared on time, then waits for the slot
  // The pair (1, 2) prepared (RIFE input written, or the next one's measurements started for DistilDRBA): it
  // waits for the slot. A condition, not a fixed wait: on a loaded machine, 150 ms was not always enough.
  REQUIRE(logged(rig, drba ? "scores_start 2 3" : "rife_input"));
  clock.jump(10'000'000);  // the clock passes the pair during the wait
  rig.release_all();
  (void)rig.collect(4, true, 400ms);
  rig.stage.reset();
  return Played{.shape = shape_of(rig.sink.frames()),
                .rife = rig.backend.count("engine rife"),
                .span = rig.backend.count("engine span"),
                .drba = rig.backend.count("engine drba_motion")};
}

}  // namespace

TEST_CASE("gpu stage: Fast keeps B's SPAN when all its intermediates pass", "[app][stage][free]") {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 6'060, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));
  REQUIRE(logged(rig, "rife_input"));

  // The two instants 46,060 and 66,060 are late. B (80,000), past the last instant, comes out as the source
  // in its place (free_grid.h); it still stays the left source of the pair (B, C).
  clock.jump(70'000);
  rig.release_all();
  const auto until = std::chrono::steady_clock::now() + 2s;
  while (!rig.stage->idle() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(1ms);
  REQUIRE(rig.stage->idle());
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 80'000});
  CHECK(rig.backend.count("engine rife_motion") == 0);

  clock.jump(70'000);
  rig.feed(3, 3);
  REQUIRE(rig.collect(2));
  rig.stage.reset();
  const auto pairs = rig.backend.warp_pairs();
  REQUIRE_FALSE(pairs.empty());
  CHECK(pairs.front() == std::pair<std::uint32_t, std::uint32_t>{2, 3});
  CHECK(rig.backend.count("engine span") == 3);
}

TEST_CASE("gpu stage: Fast, an instant that passed during the wait is neither computed nor written",
          "[app][stage][free]") {
  const Played late = play(true);
  CHECK(late.shape == std::vector<std::string>{"1"});
  CHECK(late.rife == 0);
  CHECK(late.span == 1);  // source 2 late: without a warp after SPAN, nothing reads its SPAN
}

TEST_CASE("gpu stage: Fast, DistilDRBA does not compute an already past instant either (A09-07)",
          "[app][stage][free]") {
  const Played late = play(true, true);
  CHECK(late.shape == std::vector<std::string>{"1"});
  CHECK(late.drba == 0);
  const Played old = play(false, true);
  INFO("shape " << old.shape.size() << ", passes " << old.drba);
  REQUIRE(old.shape.size() >= 2);
  CHECK(old.shape[1] == "1-2");
  CHECK(old.drba >= 1);
}

TEST_CASE("gpu stage: Fast without late_fate, the pair still comes out, late", "[app][stage][free]") {
  const Played old = play(false);
  INFO("shape " << old.shape.size() << ", rife " << old.rife << ", span " << old.span);
  REQUIRE(old.shape.size() >= 2);
  CHECK(old.shape.front() == "1");
  CHECK(old.shape[1] == "1-2");  // computed and written after its instant
  CHECK(old.rife >= 1);
}

TEST_CASE("gpu stage: Fast, B's SPAN ahead forces neither a RIFE pass nor a late write",
          "[app][stage][free]") {
  const bool ahead = GENERATE(false, true);
  const bool expired = GENERATE(false, true);
  const bool source_on_grid = GENERATE(false, true);
  INFO("lead " << ahead << ", delay " << expired << ", source on the grid " << source_on_grid);
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, source_on_grid ? 20'000 : 6'060, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.span_early = ahead;
  s.warp_after_span = true;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // A keeps the only slot
  REQUIRE(logged(rig, "rife_input"));
  // B past the last instant is on the grid either way (free_grid.h): its SPAN goes ahead whenever allowed.
  const bool enqueued = ahead;
  if (enqueued) REQUIRE(logged(rig, "engine span", 2));
  CHECK(rig.backend.count("engine span") == (enqueued ? 2 : 1));
  CHECK(rig.backend.count("engine rife_motion") == 0);

  if (expired) clock.jump(10'000'000);
  rig.release_all();
  if (expired) {
    const auto until = std::chrono::steady_clock::now() + 2s;
    while (!rig.stage->idle() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(1ms);
    REQUIRE(rig.stage->idle());
    CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000});
    CHECK(rig.backend.count("engine rife_motion") == 0);
  } else {
    // Off the grid's step, B still comes out after the last instant, as the source in its place.
    REQUIRE(rig.collect(source_on_grid ? 3 : 4));
    const std::vector<std::int64_t> pts = source_on_grid
                                              ? std::vector<std::int64_t>{40'000, 60'000, 80'000}
                                              : std::vector<std::int64_t>{40'000, 46'060, 66'060, 80'000};
    CHECK(pts_of(rig.sink.frames()) == pts);
    CHECK(rig.backend.rife_ts() == std::vector<float>{0.5F});
    CHECK(rig.backend.count("engine rife_motion") == 1);
  }
  rig.stage.reset();
  if (!expired || source_on_grid) CHECK(rig.backend.count("engine span") == 2);
}

TEST_CASE("gpu stage: Fast, copying a pose always waits for the slot", "[app][stage][free]") {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 20'000, host_now_us());
  rig.live->set_keep_poses(true);
  rig.backend.offer_ahead(false);
  rig.backend.score(SourceId{1}, SourceId{2}, 0.0, 10);
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.skip_held = true;
  s.span_early = true;
  s.warp_after_span = true;
  rig.start(std::move(s), &clock);
  rig.feed(1, 3);
  REQUIRE(rig.collect(1, false));
  REQUIRE(logged(rig, "scores_now 2 3"));
  CHECK(rig.backend.count("engine span") == 1);
  CHECK(rig.backend.count("engine rife_motion") == 0);
  REQUIRE(rig.collect(2));
  rig.stage.reset();
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 100'000});
  CHECK(rig.backend.count("engine span") == 2);
  CHECK(rig.backend.count("engine rife_motion") == 0);
}

}  // namespace kirari::app::play
