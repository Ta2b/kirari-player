// Smooth ("Smooth held drawings"): a drawing held for two to six sources, followed by a new drawing, blends
// into a single motion. u is linear over the whole hold; the gpu stage interpolates a → b through the hold,
// keeps the sources' rhythm beyond six, and leaves a cut as is.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "chain/run/live_settings.h"
#include "chain/run/rife_plan.h"
#include "core/clock.h"
#include "core/film_grain.h"
#include "core/messages.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;

namespace {

// The hold 1, 2 … n (source 1 held for n frames), then a new n + 1: the held pairs, and Smooth's measurements
// against the first copy (2) up to the last.
void hold(Rig& rig, std::uint32_t n) {
  for (std::uint32_t k = 1; k < n; ++k) rig.backend.score(SourceId{k}, SourceId{k + 1}, 0.0, 0);
  for (std::uint32_t k = 3; k <= n; ++k) rig.backend.score(SourceId{2}, SourceId{k}, 0.0, 0);
}

// Motion RIFE, ×2, with or without a warp after SPAN.
UpscaleSetup smooth_setup(Rig& rig, bool smooth, bool spanned = false) {
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.smooth_drawings = smooth;
  s.warp_after_span = spanned;
  return s;
}

// Pushes 1 … last, then the end of the stream: the stage, which reads up to five frames ahead, returns
// everything.
void play(Rig& rig, std::uint32_t last) {
  rig.feed(1, last);
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
}

bool has_t(const std::vector<float>& ts, double u) {
  return std::ranges::any_of(ts, [u](float t) { return std::abs(static_cast<double>(t) - u) < 1e-6; });
}

}  // namespace

TEST_CASE("Smooth: T3, u linear to 1e-9 and continuous over the whole hold, from two to six sources",
          "[free][drawings]") {
  for (std::uint32_t n = 2; n <= kSmoothMaxHold; ++n) {
    CAPTURE(n);
    // The hold goes from a (position 0) to b (position n); u = position / n, continuous from one pair to the
    // next.
    for (int k = 1; k <= 1000 * static_cast<int>(n); ++k) {
      const double position = static_cast<double>(k) / 1000.0;  // ]0, n]
      const auto rank = static_cast<std::uint32_t>(std::ceil(position) - 1.0);
      const double t = position - static_cast<double>(rank);
      CHECK(std::abs(smooth_hold_u(t, rank, n) - position / static_cast<double>(n)) < 1e-9);
    }
    for (std::uint32_t rank = 0; rank + 1 < n; ++rank)
      CHECK(smooth_hold_u(1.0, rank, n) == smooth_hold_u(0.0, rank + 1, n));
    CHECK(smooth_hold_u(1.0, n - 1, n) == 1.0);
  }
  STATIC_REQUIRE(smooth_extra_frames(true) == kSmoothMaxHold - 2);
  STATIC_REQUIRE(smooth_extra_frames(false) == 0);
}

TEST_CASE("gpu stage: Smooth, the hold (1, 2) melts into the motion from 1 to 3", "[app][stage][smooth]") {
  const bool smooth = GENERATE(false, true);
  const bool spanned = GENERATE(false, true);  // warp after SPAN: SPAN of 3 done ahead, once
  INFO("smooth " << smooth << ", warp after SPAN " << spanned);
  Rig rig;
  rig.backend.score(SourceId{1}, SourceId{2}, 0.0, 0);  // 2 holds 1's drawing; 3 is new
  rig.start(smooth_setup(rig, smooth, spanned));
  play(rig, 4);
  const std::size_t expected = smooth ? 7 : 6;
  REQUIRE(rig.collect(expected));
  rig.stage.reset();
  const std::vector<RingFrame> frames = rig.sink.frames();
  // One SPAN per source shown or read, hold 2 reuses 1's: 1, 3, 4.
  if (spanned) CHECK(rig.backend.count("engine span") == 3);
  if (!smooth) {
    CHECK(shape_of(frames) == std::vector<std::string>{"1", "2", "2-3", "3", "3-4", "4"});
    return;
  }
  // The held source 2 does not come out as is: at its pts, the frame halfway from 1 to 3.
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "1-3", "1-3", "2-3", "3", "3-4", "4"});
  CHECK(pts_of(frames) ==
        std::vector<std::int64_t>{40'000, 60'000, 80'000, 100'000, 120'000, 140'000, 160'000});
  // What goes with the picture follows the same motion: toward 3 from its first instant, then toward 4.
  CHECK_FALSE(frames[0].between);
  CHECK(frames[2].between == Between{.from_us = 40'000, .to_us = 120'000, .at = 0.5});
  CHECK(frames[3].between == Between{.from_us = 80'000, .to_us = 120'000, .at = 0.75});
  CHECK_FALSE(frames[4].between);
  CHECK(frames[5].between == Between{.from_us = 120'000, .to_us = 160'000, .at = 0.5});
  // The warp of pair (1, 3): 1/4 and 1/2 on the middle pass. Pair (2, 3) resumes at 3/4: RIFE estimates that
  // instant itself (a single frame, no middle pass to serve it).
  const std::vector<float> warps = rig.backend.warp_ts();
  REQUIRE(warps.size() >= 2);
  CHECK(warps[0] == 0.25F);
  CHECK(warps[1] == 0.5F);
  const std::vector<float> rife = rig.backend.rife_ts();
  CHECK(std::ranges::find(rife, 0.75F) != rife.end());
}

TEST_CASE("gpu stage: Smooth, a hold of three to six sources melts into a single motion",
          "[app][stage][smooth]") {
  const std::uint32_t n = GENERATE(3U, 4U, 5U, 6U);
  const bool spanned = GENERATE(false, true);
  INFO("hold of " << n << " sources, warp after SPAN " << spanned);
  Rig rig;
  hold(rig, n);
  rig.start(smooth_setup(rig, true, spanned));
  const std::uint32_t b = n + 1;
  play(rig, b + 1);
  // 1 alone, then two frames per leading pair, the last pair (n, b), b, and the pair (b, b + 1).
  const std::size_t expected = 1 + 2 * (n - 1) + 2 + 2;
  REQUIRE(rig.collect(expected));
  rig.stage.reset();
  const std::vector<RingFrame> frames = rig.sink.frames();
  std::vector<std::string> shape{"1"};
  for (std::uint32_t k = 1; k < n; ++k) {
    const std::string middle = std::to_string(k) + "-" + std::to_string(b);
    shape.insert(shape.end(), {middle, middle});  // no copy comes out as is
  }
  shape.insert(shape.end(), {std::to_string(n) + "-" + std::to_string(b), std::to_string(b),
                             std::to_string(b) + "-" + std::to_string(b + 1), std::to_string(b + 1)});
  CHECK(shape_of(frames) == shape);
  // Each output at its instant, at the half period: the output rhythm does not move.
  const std::vector<std::int64_t> pts = pts_of(frames);
  for (std::size_t i = 0; i < pts.size(); ++i)
    CHECK(pts[i] == kPeriodUs + static_cast<std::int64_t>(i) * 20'000);
  // Each counts in the pair that made it, the one its instant falls in, whatever drawing it goes to.
  for (const RingFrame& f : frames) CHECK(f.pair.value == (f.pts_us + kPeriodUs - 1) / kPeriodUs);
  // The hold's instants: (k + 1/2) / n and (k + 1) / n, up to the last half pair (n - 1/2) / n.
  std::vector<float> ts = rig.backend.warp_ts();
  const std::vector<float> rife = rig.backend.rife_ts();
  ts.insert(ts.end(), rife.begin(), rife.end());
  for (std::uint32_t k = 0; k < n; ++k) {
    CAPTURE(k);
    CHECK(has_t(ts, (k + 0.5) / n));
    if (k + 1 < n) CHECK(has_t(ts, (k + 1.0) / n));
  }
  // All leading pairs read b, never the next copy.
  for (const auto& [left, right] : rig.backend.rife_pairs()) {
    if (left >= 1 && left < n) CHECK(right == b);
  }
  // Warp after SPAN: SPAN of 1, of b once ahead, and of b + 1; the copies reuse 1's.
  if (spanned) CHECK(rig.backend.count("engine span") == 3);
  // A new drawing looked for behind the next one: one measurement per copy beyond the second, and b.
  CHECK(rig.backend.count("scores_now 2 " + std::to_string(b)) == 1);
}

TEST_CASE("gpu stage: Smooth, no two frames of a hold share their AV1 grain", "[app][stage][smooth]") {
  Rig rig;
  hold(rig, 4);
  rig.start(smooth_setup(rig, true));
  for (std::uint32_t id = 1; id <= 6; ++id) {
    DecodedFrame frame = test::host_frame(id, kWidth, kHeight, id * kPeriodUs);
    Av1Grain grain;
    grain.seed = id;
    frame.grain = std::make_shared<const Av1Grain>(grain);
    REQUIRE(rig.push(std::move(frame)));
  }
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
  REQUIRE(rig.collect(11));
  rig.stage.reset();
  // What the display draws the grain from (render/film_grain.h).
  std::set<std::pair<std::uint64_t, double>> drawn;
  for (const RingFrame& f : rig.sink.frames()) {
    REQUIRE(f.grain);
    drawn.emplace(f.grain->seed, static_cast<double>(f.t_num) / static_cast<double>(f.t_den));
  }
  CHECK(drawn.size() == 11);
}

TEST_CASE("gpu stage: Smooth at x1.5, a late pair of a hold goes on without going back",
          "[app][stage][smooth]") {
  // Every other pair of x1.5 has no instant at its source. Late, pair (3, 4) loses the only one it has.
  const bool spanned = GENERATE(false, true);
  INFO("warp after SPAN " << spanned);
  Rig rig;
  hold(rig, 4);
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  UpscaleSetup s = smooth_setup(rig, true, spanned);
  rig.live->set_rife_factor({.num = 3, .den = 2});
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 8);  // the stage waits for five sources behind the pair (3, 4)
  REQUIRE(rig.collect(4));
  clock.jump(148'000);
  rig.feed(9, 9);
  REQUIRE(rig.collect(5));
  rig.stage.reset();
  const std::vector<RingFrame> frames = rig.sink.frames();
  REQUIRE(frames.size() >= 5);
  CHECK(frames[3].pts_us == 120'000);
  // At its source, 3/4 of the way to 5: neither an instant already shown, nor the held drawing.
  CHECK(frames[4].pts_us == 160'000);
  CHECK(shape_of(frames)[4] == "3-5");
  std::vector<float> ts = rig.backend.warp_ts();
  const std::vector<float> rife = rig.backend.rife_ts();
  ts.insert(ts.end(), rife.begin(), rife.end());
  CHECK(has_t(ts, 0.75));
  for (std::size_t k = 1; k < frames.size(); ++k) CHECK(frames[k].pts_us > frames[k - 1].pts_us);
}

TEST_CASE("gpu stage: Smooth, a hold of seven sources keeps the copy", "[app][stage][smooth]") {
  Rig rig;
  hold(rig, 7);
  rig.start(smooth_setup(rig, true));
  play(rig, 9);
  REQUIRE(rig.collect(11));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7", "7-8", "8", "8-9", "9"});
}

TEST_CASE("gpu stage: Smooth, a cut at the end of the hold keeps the sources' rhythm",
          "[app][stage][smooth]") {
  Rig rig;
  hold(rig, 3);
  rig.backend.score(SourceId{2}, SourceId{4}, 0.9, 1000);  // 4 opens another shot
  rig.backend.score(SourceId{3}, SourceId{4}, 0.9, 1000);
  rig.start(smooth_setup(rig, true));
  play(rig, 5);
  REQUIRE(rig.collect(6));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3", "4", "4-5", "5"});
}

TEST_CASE("gpu stage: Smooth off, a hold of three sources keeps its rhythm", "[app][stage][smooth]") {
  Rig rig;
  hold(rig, 3);
  rig.start(smooth_setup(rig, false));
  play(rig, 5);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3", "3-4", "4", "4-5", "5"});
}

TEST_CASE("gpu stage: Smooth, the end of the stream in the middle of a hold keeps the copy",
          "[app][stage][smooth]") {
  Rig rig;
  hold(rig, 4);
  rig.start(smooth_setup(rig, true));
  play(rig, 4);  // b never arrives
  REQUIRE(rig.collect(4));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3", "4"});
}

}  // namespace kirari::app::play
