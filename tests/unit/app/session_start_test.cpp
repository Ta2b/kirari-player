// Playback start: the clock and --seconds start when the first frame is rendered, not when it is chosen.
// Under lavapipe without a cache, this first render compiles the shaders (more than a second): started
// before, the clock ran meanwhile and playback skipped its frames.
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "doubles.h"

namespace kirari::app::play {
namespace {

using test::ring_frame;

TEST_CASE("Start: the clock starts after the first render, --seconds counts from there and quits",
          "[app][session]") {
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{.stop_after_us = 1'000'000}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  screen.period_us = 1'200'000;  // the first render takes 1.2 s
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(stages.log.size() == 1);
  CHECK(stages.log.front() == "play 0 0");
  const std::int64_t shown_us = screen.now_us;
  clock.value = {.media_us = 0, .host_us = shown_us, .rate = 1.0, .valid = true};

  // 1.2 s after the frame was chosen, but barely after its render: playback goes on.
  screen.period_us = 16'667;
  screen.now_us = shown_us + 900'000;
  REQUIRE(session.tick(screen.now_us));
  CHECK_FALSE(session.finished());

  // One second after the render: done, and it is a requested stop, not an end of file that would chain to the
  // next episode.
  screen.now_us = shown_us + 1'000'000;
  REQUIRE(session.tick(screen.now_us));
  CHECK(session.finished());
  CHECK(session.quit_asked());
}

// That render's time is not the delay of the next ones: taken as such, it made a frame due 0.8 s too early.
// Those before it were thrown away, and the screen kept it until the clock came to it.
TEST_CASE("Start: the frame after the first render is the next one, however long this render took",
          "[app][session]") {
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{.display_period_us = 16'667}, stages, screen, clock);
  for (std::uint32_t i = 0; i < 6; ++i) session.handle(ring_frame(i, std::int64_t{i} * 16'667));
  screen.render_us = 800'000;
  REQUIRE(session.tick(screen.now_us));
  clock.value = {.media_us = 0, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  CHECK(session.visible_delay_us() < 16'667);  // what the chain is told

  screen.render_us = 1'000;
  screen.now_us += 8'000;
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.size() == 2);
  REQUIRE(screen.shown.back().frame);
  CHECK(screen.shown.back().frame->pts_us == 16'667);
  CHECK(session.stats().dropped == 0);
}

TEST_CASE("Start: paused before the first render, the clock waits for resume", "[app][session]") {
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  session.command(cmd::Pause{});
  REQUIRE(session.tick(screen.now_us));
  CHECK(stages.log == std::vector<std::string>{"pause"});
  session.command(cmd::Play{});
  CHECK(stages.log == std::vector<std::string>{"pause", "play 0 0"});
}

// Window minimized right at opening, the first frame is not presented. The clock still starts at its render
// (audio plays under the minimized window), and the frame is presented again at the next round.
TEST_CASE("Start: a first frame rendered but not presented starts the clock", "[app][session]") {
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  screen.hidden = true;
  REQUIRE(session.tick(screen.now_us));
  CHECK(stages.log == std::vector<std::string>{"play 0 0"});
  CHECK(screen.shown.size() == 1);
  REQUIRE(session.tick(screen.now_us));
  CHECK(screen.shown.size() == 2);  // not taken as shown: asked for again
  CHECK(stages.log.size() == 1);
}

}  // namespace
}  // namespace kirari::app::play
