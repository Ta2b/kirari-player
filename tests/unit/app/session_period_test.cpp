// Measured screen period (SDL does not give it): presentation is on demand, so the measured intervals follow
// the frame rate and not the screen's.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "doubles.h"

namespace kirari::app::play {
namespace {

using test::ring_frame;

TEST_CASE("Measured period: a 25 fps frame on 200 Hz leaves on time, not one frame too early",
          "[app][session]") {
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  screen.period_us = 5'000;  // each presentation moves the screen forward 5 ms
  Session session(SessionConfig{}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));  // priming: 0 on screen
  const std::int64_t start_us = screen.now_us;
  clock.value = {.media_us = 0, .host_us = start_us, .rate = 1.0, .valid = true};

  constexpr std::int64_t kFrameUs = 40'000;
  std::int64_t next_pts = kFrameUs;
  std::int64_t last_pts = 0;
  std::vector<std::int64_t> early_us;     // how far ahead of the on-screen clock each new frame is
  std::vector<std::int64_t> interval_us;  // between two new frames, on screen
  std::int64_t last_shown_us = screen.now_us;
  while (last_pts < 40 * kFrameUs) {
    const std::int64_t media_us = screen.now_us - start_us;
    // gpu keeps three frames ahead, like the ring.
    while (next_pts <= media_us + 3 * kFrameUs) {
      session.handle(ring_frame(static_cast<std::uint32_t>(next_pts / kFrameUs % 8), next_pts));
      next_pts += kFrameUs;
    }
    const std::size_t before = screen.shown.size();
    REQUIRE(session.tick(screen.now_us));
    if (screen.shown.size() == before) {
      screen.now_us += 1'000;  // nothing presented: the loop comes back a millisecond later
      continue;
    }
    REQUIRE(screen.shown.back().frame);
    const std::int64_t pts = screen.shown.back().frame->pts_us;
    if (pts == last_pts) continue;
    early_us.push_back(pts - (screen.now_us - start_us));
    interval_us.push_back(screen.now_us - last_shown_us);
    last_shown_us = screen.now_us;
    last_pts = pts;
  }
  REQUIRE(early_us.size() >= 39);
  // The median of presentation intervals was 40 ms: the next frame became due one frame too early and frames
  // left in pairs, 5 ms then 75 ms.
  for (const std::int64_t early : early_us) CHECK(early < kFrameUs / 2);
  for (std::size_t i = 1; i < interval_us.size(); ++i) {
    CHECK(interval_us[i] >= 35'000);
    CHECK(interval_us[i] <= 45'000);
  }
}

}  // namespace
struct OutputRate final : StatsSource {
  std::int64_t period_us = 0;
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::int64_t output_period_us() const override { return period_us; }
};

// A variable-rate file announces its fastest rate: on a slow passage, the source has no frame where that rate
// expects one, and the counter opened the "playback is struggling" of the interface.
TEST_CASE("Smoothness: a slow passage of a VFR file misses nothing", "[app][session]") {
  constexpr std::int64_t kNominal = 41'708;
  constexpr std::int64_t kSlow = 500'000;
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  screen.period_us = 6'000;
  OutputRate rate;
  rate.period_us = kNominal;
  Session session(SessionConfig{.display_period_us = 6'000, .extra = &rate}, stages, screen, clock);
  std::uint32_t slot = 0;
  const auto show = [&](std::int64_t pts, std::int64_t spacing) {
    RingFrame frame = ring_frame(slot++ % 8, pts);
    frame.spacing_us = spacing;
    screen.now_us += 1'000'000;
    clock.value = {.media_us = pts, .host_us = screen.now_us, .rate = 1.0, .valid = true};
    session.handle(frame);
    REQUIRE(session.tick(screen.now_us));
    REQUIRE(screen.shown.back().frame);
    REQUIRE(screen.shown.back().frame->pts_us == pts);
  };
  show(0, 0);
  show(kNominal, kNominal);
  std::int64_t pts = kNominal;
  for (int k = 0; k < 6; ++k) show(pts += kSlow, kSlow);
  CHECK(session.stats().missing == 0);
  // A frame of the slow passage that did not appear is one miss, and one at the announced rate too.
  show(pts += 2 * kSlow, kSlow);
  CHECK(session.stats().missing == 1);
  show(pts += 2 * kNominal, kNominal);
  CHECK(session.stats().missing == 2);
}

TEST_CASE("Fixed cadence: the composition is kept only if the frame can be presented again",
          "[app][session]") {
  const auto redraws = [](std::int64_t output_us, bool steady, std::int64_t floor_us) {
    test::FakeStages stages;
    test::FakeScreen screen;
    test::FakeClock clock;
    screen.period_us = 6'000;
    OutputRate rate;
    rate.period_us = output_us;
    Session session(SessionConfig{.display_period_us = 6'000, .extra = &rate}, stages, screen, clock);
    session.set_steady_cadence(steady);
    session.set_vrr_floor(floor_us);
    session.handle(ring_frame(0, 0));
    REQUIRE(session.tick(screen.now_us));
    REQUIRE(!screen.shown.empty());
    return screen.shown.back().redraws;
  };
  CHECK_FALSE(redraws(6'000, false, 0));       // neither fixed frame rate nor floor: never presented again
  CHECK_FALSE(redraws(6'000, true, 0));        // interpolation at the screen's pace: each frame is new
  CHECK(redraws(41'708, true, 0));             // 24 fps on 165 Hz: presented again at each period
  CHECK(redraws(0, true, 0));                  // unknown frame rate: kept
  CHECK_FALSE(redraws(6'000, false, 20'833));  // VRR, output above the 48 Hz floor
  CHECK(redraws(41'708, false, 20'833));       // VRR, 24 fps below the floor
}

// The FPS counter or the bar on screen, at 165 Hz: they go out with the next frame when one comes at each
// period, and the composition kept for them would be a full-screen copy for nothing.
TEST_CASE("Interface and OSD: the composition is kept only if they can go out between two frames",
          "[app][session][overlay]") {
  struct Case {
    std::int64_t output_us = 6'000;
    bool steady = true;
    bool ui = false;
    bool pause = false;
  };
  const auto redraws = [](const Case& c) {
    test::FakeStages stages;
    test::FakeScreen screen;
    test::FakeClock clock;
    screen.period_us = 6'000;
    OutputRate rate;
    rate.period_us = c.output_us;
    Session session(SessionConfig{.display_period_us = 6'000, .stats = {.fps = !c.ui}, .extra = &rate},
                    stages, screen, clock);
    session.set_steady_cadence(c.steady);
    const auto* bar = reinterpret_cast<const ImDrawData*>(&screen);  // never read by the double
    const UiFrame ui{.draw = c.ui ? bar : nullptr, .changed = c.ui};
    for (std::uint32_t frame = 0; frame < 4; ++frame) {
      session.handle(ring_frame(frame, frame * 6'000));
      REQUIRE(session.tick(screen.now_us, ui));
      if (frame == 0) clock.value = {.media_us = 0, .host_us = screen.now_us, .rate = 1.0, .valid = true};
    }
    REQUIRE(screen.shown.size() == 4);
    REQUIRE(screen.shown.back().frame->pts_us == 18'000);
    REQUIRE(screen.shown.back().osd.empty() == c.ui);
    if (c.pause) {
      session.command(cmd::Pause{});
      REQUIRE(session.tick(screen.now_us, UiFrame{.draw = bar, .changed = true}));
      REQUIRE(screen.shown.size() == 5);
    }
    return screen.shown.back().redraws;
  };
  for (const bool ui : {false, true}) {
    INFO((ui ? "interface" : "OSD"));
    CHECK_FALSE(redraws({.ui = ui}));
    CHECK_FALSE(redraws({.steady = false, .ui = ui}));
    CHECK(redraws({.ui = ui, .pause = true}));
    CHECK(redraws({.output_us = 41'708, .ui = ui}));                   // 24 fps on 165 Hz
    CHECK(redraws({.output_us = 41'708, .steady = false, .ui = ui}));  // the interface keeps its own pace
    CHECK(redraws({.output_us = 0, .ui = ui}));                        // unknown frame rate
  }
}

TEST_CASE("Fixed cadence: a re-presented frame keeps the composition for one second", "[app][session]") {
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  screen.period_us = 6'000;
  OutputRate rate;
  rate.period_us = 6'000;
  Session session(SessionConfig{.display_period_us = 6'000, .extra = &rate}, stages, screen, clock);
  session.set_steady_cadence(true);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  CHECK_FALSE(screen.shown.back().redraws);
  screen.now_us += 6'000;
  REQUIRE(session.tick(screen.now_us));  // nothing new, the period passed: presented again
  REQUIRE(screen.shown.size() == 2);
  screen.now_us += 6'000;
  REQUIRE(session.tick(screen.now_us));
  CHECK(screen.shown.back().redraws);  // a missed frame: the next one keeps its composition
  screen.now_us += 1'100'000;
  REQUIRE(session.tick(screen.now_us));
  CHECK_FALSE(screen.shown.back().redraws);  // more than a second without presenting again: forgotten
  screen.now_us += 6'000;
  REQUIRE(session.tick(screen.now_us));
  CHECK(screen.shown.back().redraws);  // the previous re-presentation makes it kept again
}

}  // namespace kirari::app::play
