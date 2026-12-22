// The interface does not present on its own just before a new frame (app/play/session/overlay_hold.h): the
// pure rule, then Session with a fake screen whose every presentation takes a vblank.
#include "app/play/session/overlay_hold.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

TEST_CASE("Interface: held near the next frame, free between two frames", "[app][overlay]") {
  constexpr std::int64_t kFrame = 41'708;  // 23,976 i/s
  constexpr std::int64_t k144 = 6'944;
  // 144 Hz: free until two screen periods before the next frame.
  CHECK_FALSE(overlay_holds(false, 1'000'000, 1'000'000 + 5'000, kFrame, k144));
  CHECK_FALSE(overlay_holds(false, 1'000'000, 1'000'000 + kFrame - 2 * k144, kFrame, k144));
  CHECK(overlay_holds(false, 1'000'000, 1'000'000 + kFrame - 2 * k144 + 1, kFrame, k144));
  CHECK(overlay_holds(false, 1'000'000, 1'000'000 + kFrame + 3'000, kFrame, k144));  // late frame
  CHECK(overlay_holds(false, 1'000'000, 1'000'000 + kFrame + k144, kFrame, k144));
  // More than one screen period late: the chain does not keep up, the interface presents on its own.
  CHECK_FALSE(overlay_holds(false, 1'000'000, 1'000'000 + kFrame + k144 + 1, kFrame, k144));
  // Interpolation at the screen's refresh rate: always held, the interface follows the frames.
  CHECK(overlay_holds(false, 1'000'000, 1'000'000 + 1, k144, k144));
  // Pause, no frame yet, or no frame any more for kOverlayHoldUs: it goes at once.
  CHECK_FALSE(overlay_holds(true, 1'000'000, 1'000'000 + kFrame - 1, kFrame, k144));
  CHECK_FALSE(overlay_holds(false, 0, 1'000'000, kFrame, k144));
  CHECK_FALSE(overlay_holds(false, 1'000'000, 1'000'000 + kOverlayHoldUs, kFrame, k144));
  // Unknown periods: held as long as playback flows.
  CHECK(overlay_holds(false, 1'000'000, 1'000'000 + 5'000, 0, k144));
  CHECK(overlay_holds(false, 1'000'000, 1'000'000 + 5'000, kFrame, 0));
}

TEST_CASE("Interface: the same frame goes out again unless playback flows at the screen's pace",
          "[app][overlay]") {
  constexpr std::int64_t k165 = 6'060;
  constexpr std::int64_t kNow = 1'000'000 + k165;
  CHECK_FALSE(overlay_repeats(false, 1'000'000, kNow, k165, k165));
  CHECK_FALSE(overlay_repeats(false, 1'000'000, kNow, k165 + k165 / 50, k165));  // rounded rates
  CHECK_FALSE(overlay_repeats(false, 1'000'000, kNow, k165, 16'667));            // more frames than periods
  CHECK(overlay_repeats(false, 1'000'000, kNow, k165 + k165 / 50 + 1, k165));
  CHECK(overlay_repeats(false, 1'000'000, kNow, 0, k165));  // unknown frame rate
  CHECK(overlay_repeats(true, 1'000'000, kNow, k165, k165));
  CHECK(overlay_repeats(false, 1'000'000, 1'000'000 + kOverlayHoldUs, k165, k165));  // no frame any more
  CHECK(overlay_repeats(false, 0, kNow, k165, k165));                                // nor yet

  CHECK_FALSE(repeated_lately(0, 1'000));
  CHECK(repeated_lately(1'000, 1'000 + kRepeatMemoryUs - 1));
  CHECK_FALSE(repeated_lately(1'000, 1'000 + kRepeatMemoryUs));
}

TEST_CASE("Interface: a held change leaves with the frame, only once", "[app][overlay]") {
  OverlayHold hold;
  CHECK_FALSE(hold.note(false, true, true, false).ui);  // held
  CHECK(hold.pending());
  CHECK_FALSE(hold.note(true, false, true, false).osd);                     // the OSD too
  const OverlayHold::Due with_frame = hold.note(false, false, true, true);  // the new frame carries them
  CHECK(with_frame.ui);
  CHECK(with_frame.osd);
  CHECK_FALSE(hold.pending());
  CHECK_FALSE(hold.note(false, false, false, false).ui);  // nothing more afterwards
  CHECK(hold.note(false, true, false, false).ui);         // without holding: at once
}

// 23.976 fps for 3 s, 1 ms rounds, the interface changes every 100 ms (the bar visible), 2 ms before the
// deadline of roughly one frame in two. Each presentation of the fake screen takes 16.667 ms (FIFO).
struct Flow {
  std::size_t alone = 0;  // presentations of the interface alone, without a new frame
  std::int64_t spread_us =
      0;  // the gap between the new frame that left earliest and the one that left latest, against its pts
};
Flow play_with_bar() {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  constexpr std::int64_t kFrame = 41'708;
  const auto* ui = reinterpret_cast<const ImDrawData*>(&screen);  // never read by the double
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us, UiFrame{.draw = ui, .changed = true}));
  clock.value = {.media_us = 0, .host_us = screen.now_us, .rate = 1.0, .epoch = 0, .valid = true};
  const std::int64_t start = screen.now_us;
  Flow flow;
  std::int64_t earliest = INT64_MAX;
  std::int64_t latest = INT64_MIN;
  std::int64_t fed = 0;
  std::int64_t next_ui = start + 100'000;
  while (screen.now_us - start < 3'000'000) {
    const std::int64_t media = screen.now_us - start;
    while ((fed + 1) * kFrame < media + 60'000) {
      ++fed;
      session.handle(ring_frame(static_cast<std::uint32_t>(fed % 6), fed * kFrame));
    }
    const bool changed = screen.now_us >= next_ui;
    if (changed) next_ui += 100'000;
    const std::size_t before = screen.shown.size();
    const std::int64_t at = screen.now_us;
    auto shown = session.tick(at, UiFrame{.draw = ui, .changed = changed});
    REQUIRE(shown);
    if (screen.shown.size() != before) {
      if (*shown && (*shown)->fresh) {
        const std::int64_t offset = (*shown)->host_us - start - (*shown)->pts_us;
        earliest = std::min(earliest, offset);
        latest = std::max(latest, offset);
      } else {
        ++flow.alone;
      }
    } else {
      screen.now_us += 1'000;
    }
  }
  flow.spread_us = latest - earliest;
  return flow;
}

TEST_CASE("Interface: the visible bar shifts no new frame", "[app][overlay][session]") {
  FrenchUi french;
  const Flow flow = play_with_bar();
  INFO("presentations of the interface alone " << flow.alone << ", gap " << flow.spread_us << " µs");
  CHECK(flow.alone == 0);
  // Each frame leaves at the round when it is due (1 ms rounds): none slips by a vblank (16.667 ms).
  CHECK(flow.spread_us <= 2'000);
}

TEST_CASE("The interface requests a presentation when it changes, and one to clear itself",
          "[app][overlay][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  screen.now_us += kOverlayHoldUs;  // no new frame any more: the interface presents on its own
  const std::size_t presents = screen.shown.size();
  const auto* ui = reinterpret_cast<const ImDrawData*>(&screen);  // never read by the double
  REQUIRE(session.tick(screen.now_us, UiFrame{.draw = ui, .changed = true}));
  CHECK(screen.shown.size() == presents + 1);
  CHECK(screen.shown.back().ui);
  REQUIRE(session.tick(screen.now_us, UiFrame{.draw = ui, .changed = false}));
  CHECK(screen.shown.size() == presents + 1);  // unchanged: nothing
  REQUIRE(session.tick(screen.now_us, UiFrame{}));
  CHECK(screen.shown.size() == presents + 2);  // cleared: one presentation without it
  CHECK_FALSE(screen.shown.back().ui);
}

TEST_CASE("Interface: while paused, the change leaves at once", "[app][overlay][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  const auto* ui = reinterpret_cast<const ImDrawData*>(&screen);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  session.command(cmd::TogglePause{});
  REQUIRE(session.tick(screen.now_us));
  const std::size_t presents = screen.shown.size();
  REQUIRE(session.tick(screen.now_us, UiFrame{.draw = ui, .changed = true}));
  CHECK(screen.shown.size() == presents + 1);
  CHECK(screen.shown.back().ui);
}

TEST_CASE("From the input to the presentation that shows it (input_us of --stats)",
          "[app][overlay][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  const auto* ui = reinterpret_cast<const ImDrawData*>(&screen);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  session.command(cmd::TogglePause{});
  REQUIRE(session.tick(screen.now_us));
  const std::int64_t input_at = screen.now_us - 3'000;
  auto shown = session.tick(screen.now_us, UiFrame{.draw = ui, .changed = true, .input_at_us = input_at});
  REQUIRE(shown);
  REQUIRE(*shown);
  // The fake screen presents one period later: 3 ms of waiting, then 16.667 ms.
  CHECK((*shown)->input_us == screen.now_us - input_at);
  CHECK((*shown)->input_us == 3'000 + screen.period_us);
  // The next presentation shows no new input.
  shown = session.tick(screen.now_us, UiFrame{.draw = ui, .changed = true});
  REQUIRE(shown);
  REQUIRE(*shown);
  CHECK((*shown)->input_us == 0);
}

}  // namespace
}  // namespace kirari::app::play
