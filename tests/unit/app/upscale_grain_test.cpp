// AV1 grain on a held drawing in the gpu stage (upscale_fate.cpp): the display puts it back on each frame it
// receives, so a held drawing is written again at each output, from SPAN's kept output and without a pass; a
// source without grain is still left on screen.
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "chain/run/live_settings.h"
#include "chain/run/upscale_stage.h"
#include "core/film_grain.h"
#include "upscale_rig.h"

namespace kirari::app::play {
namespace {

using namespace upscale_test;

// Sources first to last, each with its own grain.
void feed_grained(Rig& rig, std::uint32_t first, std::uint32_t last) {
  for (std::uint32_t id = first; id <= last; ++id) {
    DecodedFrame frame = test::host_frame(id, kWidth, kHeight, static_cast<std::int64_t>(id) * kPeriodUs, 0);
    frame.grain = std::make_shared<Av1Grain>(Av1Grain{.seed = id, .num_y_points = 1});
    const bool pushed = rig.push(std::move(frame));
    REQUIRE(pushed);
  }
}

// Sources first to last are one drawing.
void hold(Rig& rig, std::uint32_t first, std::uint32_t last) {
  for (std::uint32_t left = first; left < last; ++left) {
    for (std::uint32_t right = left + 1; right <= last; ++right)
      rig.backend.score(SourceId{left}, SourceId{right}, 0.0, 0);
  }
}

// The grain each frame gets: the seed of its source, and the instant that renews it.
std::set<std::pair<std::uint64_t, std::uint64_t>> grains(const std::vector<RingFrame>& frames) {
  std::set<std::pair<std::uint64_t, std::uint64_t>> out;
  for (const RingFrame& f : frames) {
    REQUIRE(f.grain);
    out.emplace(f.grain->seed, f.grain_salt);
  }
  return out;
}

}  // namespace

TEST_CASE("AV1 grain: a held drawing is written again, without a SPAN pass", "[app][stage][grain]") {
  struct Case {
    bool grain = true;
    bool shown = true;  // the Film grain setting above 0
    std::vector<std::string> shape;
  };
  for (const Case& c : {Case{.shape = {"1", "2", "3", "4"}}, Case{.shown = false, .shape = {"1"}},
                        Case{.grain = false, .shape = {"1"}}}) {
    CAPTURE(c.grain, c.shown);
    Rig rig;
    hold(rig, 1, 4);
    rig.live->set_film_grain(c.shown);
    UpscaleSetup s = rig.setup(false);
    s.skip_held = true;
    rig.start(std::move(s));
    if (c.grain) {
      feed_grained(rig, 1, 4);
    } else {
      rig.feed(1, 4);
    }
    REQUIRE(rig.collect(c.shape.size()));
    REQUIRE(drained(rig));
    rig.stage.reset();
    const std::vector<RingFrame> frames = rig.sink.frames();
    CHECK(shape_of(frames) == c.shape);
    CHECK(rig.backend.count("engine span") == 1);
    if (c.grain) CHECK(grains(frames).size() == frames.size());
    CHECK(rig.reported().empty());
  }
}

TEST_CASE("AV1 grain: a held drawing is written again under each interpolation", "[app][stage][grain]") {
  for (const std::string engine : {"rife", "rife_motion", "drba"}) {
    CAPTURE(engine);
    Rig rig;
    hold(rig, 1, 5);
    rig.live->set_film_grain(true);
    UpscaleSetup s = rig.setup(true);
    s.skip_held = true;
    if (engine != "rife") s.rife = nullptr;
    if (engine == "rife_motion") s.rife_motion = &rig.motion;
    if (engine == "drba") s.distil_drba = &rig.drba;
    rig.start(std::move(s));
    feed_grained(rig, 1, 5);
    rig.stage->post(StreamEnd{.epoch = 0});
    REQUIRE(rig.collect(5));
    rig.stage.reset();
    CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3", "4", "5"});
    CHECK(grains(rig.sink.frames()).size() == 5);
    CHECK(rig.backend.count("engine span") == 1);
    CHECK(rig.backend.count("engine " + engine) == 0);
  }
}

// Sources 1 and 2 are one drawing, 3 another: with the poses kept, the pair (2, 3) has no pass, 2 until 1/2
// then 3. Each instant is written, the grain of its own source on it.
TEST_CASE("AV1 grain: the copy of a pose is written at each instant", "[app][stage][grain]") {
  for (const bool after_span : {false, true}) {
    CAPTURE(after_span);
    Rig rig;
    hold(rig, 1, 2);
    rig.live->set_keep_poses(true);
    rig.live->set_film_grain(true);
    UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1}, 8);
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
    s.warp_after_span = after_span;
    s.skip_held = true;
    rig.start(std::move(s));
    feed_grained(rig, 1, 3);
    REQUIRE(rig.collect(6));
    rig.stage.reset();
    const std::vector<RingFrame> frames = rig.sink.frames();
    CHECK(shape_of(frames) == std::vector<std::string>{"1", "2", "2", "3", "3", "3"});
    CHECK(pts_of(frames) == std::vector<std::int64_t>{40'000, 80'000, 90'000, 100'000, 110'000, 120'000});
    CHECK(grains(frames).size() == frames.size());
    REQUIRE(frames.size() == 6);
    CHECK(frames[2].grain->seed == 2);
    CHECK(frames[3].grain->seed == 3);
    CHECK(frames[5].grain_salt == 0);  // the source at its own instant: the decoder's grain
    CHECK(rig.backend.count("engine span") == 2);
    CHECK(rig.backend.count("engine rife_motion") == 0);
  }
}

// 2 and 3 are one drawing, 1 and 4 others: DistilDRBA holds 3 before 1/2 of (3, 4), and 2 from 1/2 of (1, 2).
TEST_CASE("AV1 grain: the held sides of DistilDRBA are written at each instant", "[app][stage][grain]") {
  for (const bool after_span : {false, true}) {
    CAPTURE(after_span);
    Rig rig;
    hold(rig, 2, 3);
    rig.live->set_film_grain(true);
    UpscaleSetup s = rig.setup(true, Factor{.num = 4, .den = 1}, 16);
    s.rife = nullptr;
    s.distil_drba = after_span ? &rig.drba_motion : &rig.drba;
    s.drba_motion = after_span;
    s.warp_after_span = after_span;
    s.skip_held = true;
    rig.start(std::move(s));
    feed_grained(rig, 1, 4);
    rig.stage->post(StreamEnd{.epoch = 0});
    REQUIRE(rig.collect(10));
    rig.stage.reset();
    const std::vector<RingFrame> frames = rig.sink.frames();
    CHECK(shape_of(frames) ==
          std::vector<std::string>{"1", "1-2", "2", "2", "2", "3", "3", "3-4", "3-4", "4"});
    CHECK(pts_of(frames) == std::vector<std::int64_t>{40'000, 50'000, 60'000, 70'000, 80'000, 120'000,
                                                      130'000, 140'000, 150'000, 160'000});
    CHECK(grains(frames).size() == frames.size());
    // The passes: 1/4 of (1, 2), then 1/2 and 3/4 of (3, 4).
    CHECK(rig.backend.count(after_span ? "engine drba_motion" : "engine drba") == 3);
    // SPAN on each new drawing, and on each created frame when the warp comes before it.
    CHECK(rig.backend.count("engine span") == (after_span ? 3 : 3 + 3));
    CHECK(rig.reported().empty());
  }
}

}  // namespace kirari::app::play
