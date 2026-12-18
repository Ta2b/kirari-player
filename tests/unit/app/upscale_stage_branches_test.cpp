// The gpu stage branches found without a test: the frame DistilDRBA skips then takes back as the previous
// frame (keep_skipped and its bridge); pair debugging (pair_marks.h).
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "chain/run/pair_marks.h"
#include "doubles.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace std::chrono_literals;
using namespace upscale_test;

// Per-pair scale (upscale_half.cpp): a strongly moving pair moves its instants to the second RIFE, on reduced
// a and b; the measured middle and calm pairs stay with the full RIFE, and the number of passes does not
// change.
TEST_CASE("Étage gpu : échelle par paire, les instants des paires fortes passent au RIFE à demi-taille",
          "[app][stage][pair_scale]") {
  const bool poses = GENERATE(false, true);
  INFO((poses ? "poses gardées" : "sans poses"));
  const auto run = [poses](bool halves) {
    Rig rig;
    test::FakeEngine half{"rife_half", {"input"}, {"flow", "mask"}};
    rig.live->set_keep_poses(poses);
    UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
    s.rife_motion_half = halves ? &half : nullptr;
    rig.start(std::move(s));
    rig.feed(1, 4);
    REQUIRE(rig.collect(10));
    // Weak motion: nothing moves to the second RIFE.
    CHECK(rig.backend.count("engine rife_half") == 0);
    CHECK(rig.backend.count("resample") == 0);
    rig.backend.motion_max(40.0F);
    rig.feed(5, 7);
    REQUIRE(rig.collect(19));
    rig.stage.reset();
    CHECK(rig.reported().empty());
    return std::pair{rig.backend.count("engine rife_motion"), rig.backend.count("engine rife_half")};
  };
  const auto [whole, none] = run(false);
  const auto [kept, halved] = run(true);
  CHECK(none == 0);
  CHECK(halved > 0);
  CHECK(kept < whole);
  CHECK(kept + halved == whole);
}

// Fewer passes on strong pairs (strong_middle, rife_plan.h): with poses, a strong pair whose middle extended
// at ⅓ and ⅔ stays below the threshold only has its middle pass; stronger, RIFE runs again at each instant,
// with or without the option.
TEST_CASE("Étage gpu : moins de passes sur les paires fortes, les instants proches du milieu s'en déduisent",
          "[app][stage][strong_middle]") {
  const auto run = [](bool on, float motion) {
    Rig rig;
    rig.live->set_keep_poses(true);
    rig.live->set_strong_middle(on);
    UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
    s.rife_width = 320;  // the rig's working size: threshold of 15 × 180 / 720 = 3.75 px
    s.rife_height = 180;
    rig.start(std::move(s));
    rig.feed(1, 4);
    REQUIRE(rig.collect(10));
    rig.backend.motion_max(motion);
    rig.feed(5, 8);
    REQUIRE(rig.collect(22));
    rig.stage.reset();
    CHECK(rig.reported().empty());
    return rig.backend.count("engine rife_motion");
  };
  // 7.5 px: extended by 2.5 px at ⅓ and ⅔, below the threshold.
  CHECK(run(true, 7.5F) < run(false, 7.5F));
  // 15 px: extended by 5 px, RIFE runs again.
  CHECK(run(true, 15.0F) == run(false, 15.0F));
}

// A clock the test changes while the stage reads it.
struct SwitchedClock final : MasterClock {
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex);
    return value;
  }
  void set(const ClockSnapshot& next) {
    const std::scoped_lock lock(mutex);
    value = next;
  }
  mutable std::mutex mutex;
  ClockSnapshot value;
};

TEST_CASE("Étage gpu : DistilDRBA, une image sautée pour retard devient l'image d'avant de la reprise",
          "[app][stage]") {
  Rig rig;
  SwitchedClock clock;  // first without a value: nothing is skipped
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1));
  // The clock far ahead: frame 2, ingested ahead behind 1, is skipped as soon as 3 is there.
  clock.set(ClockSnapshot{
      .media_us = 10'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true});
  rig.feed(3, 3);
  for (int i = 0; i < 200 && rig.live->skipped() == 0; ++i) std::this_thread::sleep_for(5ms);
  REQUIRE(rig.live->skipped() == 1);
  clock.set(ClockSnapshot{});
  rig.feed(4, 6);
  (void)rig.collect(6, true, 500ms);
  rig.stage.reset();
  // Frame 2 is neither computed nor shown; 3 starts again alone, then the pairs resume.
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "3", "3-4", "4", "4-5", "5"});
  // It is not read again: its frame, ingested behind 1, serves as the previous frame, and the bridge measures
  // it against the resume frame to know whether a cut separates them.
  CHECK(rig.backend.count("ingest 2") == 1);
  CHECK(rig.backend.count("scores_start 2 3") == 1);
  CHECK(rig.backend.count("engine drba") == 2);
  CHECK(rig.live->skipped() == 1);
  CHECK(rig.credits.load() == 5);  // 6 waits for its next one
  CHECK(rig.reported().empty());
}

TEST_CASE("Étage gpu : débogage des paires, la coupe et le dessin tenu notés, rien quand il est éteint",
          "[app][stage]") {
  const bool on = GENERATE(true, false);
  Rig rig;
  rig.live->set_pair_marks(on);
  rig.backend.score(SourceId{3}, SourceId{4}, 0.5, 1000);  // scene cut
  rig.backend.score(SourceId{5}, SourceId{6}, 0.0, 10);    // held drawing
  rig.start(rig.setup(true));
  rig.feed(1, 6);
  REQUIRE(rig.collect(9));
  rig.stage.reset();
  const PairMarks& marks = rig.live->pair_marks();
  if (on) {
    CHECK(marks.at(0, 160'000) == PairVerdict::Cut);   // (3, 4): b at 160 ms
    CHECK(marks.at(0, 140'000) == PairVerdict::Cut);   // in the interval, after a
    CHECK(marks.at(0, 240'000) == PairVerdict::Held);  // (5, 6)
  } else {
    CHECK_FALSE(marks.at(0, 160'000));
    CHECK_FALSE(marks.at(0, 240'000));
  }
  CHECK_FALSE(marks.at(0, 120'000));  // a of the cut: the pair (2, 3) moves
  CHECK_FALSE(marks.at(0, 80'000));
  CHECK_FALSE(marks.at(1, 160'000));    // another epoch
  CHECK(rig.live->counts().held == 1);  // the counters do not change
}

}  // namespace kirari::app::play
