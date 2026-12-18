// The session and the screen's feedback: write watcher (Screen::watch, written_at, wakes_on_write;
// ring_watcher.h) and measured refresh rate (Screen::vblank_grid).
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "chain/run/frame_latency.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

struct OutputRate final : StatsSource {
  double fps = 164.9;
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  double output_fps() const override { return fps; }
};

struct Rig {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;
  explicit Rig(SessionConfig config) : session(std::move(config), stages, screen, clock) {}
  void run_clock(std::int64_t media_us) {
    clock.value = {.media_us = media_us, .host_us = screen.now_us, .rate = 1.0, .epoch = 0, .valid = true};
  }
  void tick() { REQUIRE(session.tick(screen.now_us)); }
};

}  // namespace

TEST_CASE("Veilleur d'écriture : retard à l'heure exacte, plus de sondage de la tête", "[app][session]") {
  kirari::app::play::FrenchUi french;
  FrameLatency latency;
  Rig rig(SessionConfig{.latency = &latency});
  rig.screen.now_us = 1'000'000;
  rig.screen.unwritten = {0};
  RingFrame first = ring_frame(0, 40'000);
  first.submitted_us = 1'000'000;
  rig.session.handle(first);
  CHECK(rig.screen.watched == std::vector<std::uint32_t>{0});
  rig.tick();
  // The watcher saw it written at 1.012 s; main only sees it at 1.030 s.
  rig.screen.now_us = 1'030'000;
  rig.screen.write(0);
  rig.screen.written_us = {{0, 1'012'000}};
  rig.tick();
  CHECK(latency.us() == 12'000);
  CHECK(rig.screen.written_us.empty());
  // The next head not yet written: without a watcher, main polls every millisecond; with one, it sleeps.
  rig.run_clock(40'000);
  rig.screen.unwritten = {1};
  rig.session.handle(ring_frame(1, 81'708));
  CHECK(rig.session.idle_wait_us(rig.screen.now_us) == 1'000);
  rig.screen.waking = true;
  CHECK(rig.session.idle_wait_us(rig.screen.now_us) == 4'000);
}

// By pts threshold, main wakes half a millisecond (kCadenceSlackUs) before the head's deadline, so as not to
// miss the vsync. Imposed display delay (8 ms): the choice's lead is 16 ms.
TEST_CASE("Attente : réveil une demi-milliseconde avant l'échéance de l'image suivante", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.display_period_us = 16'000, .video_latency_us = 8'000});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.run_clock(0);
  rig.session.handle(ring_frame(1, 19'000));  // due in 3 ms: 19 ms minus the 16 ms lead
  CHECK(rig.session.idle_wait_us(rig.screen.now_us) == 3'000 - kCadenceSlackUs);
}

// By vblank number, the frame becomes due when the presentation instant passes the vblank preceding its own.
// Woken exactly on that vblank, main would still find it early (pick()'s rounding up returns the vblank
// itself): the wait goes one microsecond past it.
TEST_CASE("Attente par numéro de vblank : le réveil tombe juste après le vblank qui rend l'image due",
          "[app][session][present]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.display_period_us = 16'000, .video_latency_us = 8'000, .vsync_index = true});
  rig.screen.grid = core::VblankGrid{.phase_us = 0.0, .period_us = 16'000.0};
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.screen.now_us = 141'000;
  rig.run_clock(141'000);                      // the pts follows host time
  rig.session.handle(ring_frame(1, 160'000));  // vblank 10: due after vblank 9, at 144 ms
  const std::int64_t wait = rig.session.idle_wait_us(rig.screen.now_us);
  CHECK(wait == 3'001);
  rig.screen.now_us += wait;
  rig.tick();
  REQUIRE(rig.screen.shown.back().frame);
  CHECK(rig.screen.shown.back().frame->pts_us == 160'000);
}

TEST_CASE("Synchro sur l'écran : la fréquence mesurée remplace l'annoncée", "[app][session][present]") {
  kirari::app::play::FrenchUi french;
  OutputRate rate;
  Rig rig(
      SessionConfig{.display_period_us = 6061, .display_hz = 165.0, .display_sync = true, .extra = &rate});
  rig.tick();
  REQUIRE(rig.stages.speeds.size() == 1);
  CHECK(rig.stages.speeds[0] == Catch::Approx(165.0 / 164.9).epsilon(1e-9));
  // The presentation feedback measures 164.78 Hz: the speed aligns with the real screen.
  rig.screen.grid = core::VblankGrid{.phase_us = 0.0, .period_us = 1e6 / 164.78};
  rig.session.set_display(6061, 165.0);
  REQUIRE(rig.stages.speeds.size() == 2);
  CHECK(rig.stages.speeds[1] == Catch::Approx(164.78 / 164.9).epsilon(1e-6));
  // A reading within 0.001 Hz: nothing asked again.
  rig.screen.grid->period_us = 1e6 / 164.781;
  rig.session.set_display(6061, 165.0);
  CHECK(rig.stages.speeds.size() == 2);
  // A grid from another mode (more than 2% apart) does not count.
  rig.screen.grid->period_us = 1e6 / 120.0;
  rig.session.set_display(6061, 165.0);
  REQUIRE(rig.stages.speeds.size() == 3);
  CHECK(rig.stages.speeds[2] == Catch::Approx(165.0 / 164.9).epsilon(1e-9));
}

// 24 fps on a measured 60 Hz screen: one frame in two falls between two vblanks; the clock jitters by ±0.6
// ms, and the old choice's threshold falls 0.3 ms from the middle. Each frame holds 3 then 2 vblanks, never
// two equal durations in a row.
std::vector<int> held_vblanks(bool index) {
  Rig rig(SessionConfig{.display_period_us = 16'667, .display_hz = 60.0, .vsync_index = index});
  const double period = 1e6 / 60.0;
  rig.screen.grid = core::VblankGrid{.phase_us = 0.0, .period_us = period};
  std::uint32_t seed = 99;
  const auto jitter = [&] {
    seed = seed * 1'103'515'245U + 12'345U;
    return static_cast<std::int64_t>((seed >> 8U) % 1'201U) - 600;
  };
  std::int64_t next_pts = 0;
  std::uint32_t slot = 0;
  std::vector<int> held;
  std::int64_t shown = -1;
  int count = 0;
  for (int v = 1; v < 3'000; ++v) {
    const auto host = static_cast<std::int64_t>(std::llround(period * v)) + 7'000;
    rig.screen.now_us = host;
    while (next_pts < host + 200'000) {
      rig.session.handle(ring_frame(slot++ % 8, next_pts));
      next_pts += 41'667;
    }
    rig.clock.value = {.media_us = host + jitter(), .host_us = host, .rate = 1.0, .epoch = 0, .valid = true};
    const std::size_t before = rig.screen.shown.size();
    rig.tick();
    if (rig.screen.shown.size() > before && rig.screen.shown.back().frame) {
      const std::int64_t pts = rig.screen.shown.back().frame->pts_us;
      if (pts != shown) {
        if (shown >= 0 && v > 100) held.push_back(count);
        shown = pts;
        count = 0;
      }
    }
    ++count;
  }
  return held;
}

TEST_CASE("Choix par numéro de vblank : 3-2 tenu à 60 Hz malgré la gigue", "[app][session][present]") {
  kirari::app::play::FrenchUi french;
  const std::vector<int> held = held_vblanks(true);
  REQUIRE(held.size() > 1'000);
  int repeats = 0;
  int odd = 0;
  for (std::size_t i = 0; i < held.size(); ++i) {
    if (held[i] != 2 && held[i] != 3) ++odd;
    if (i > 0 && held[i] == held[i - 1]) ++repeats;
  }
  CHECK(odd == 0);
  CHECK(repeats == 0);
  // The old choice, by pts threshold, breaks the pattern under the same conditions.
  const std::vector<int> plain = held_vblanks(false);
  int plain_repeats = 0;
  for (std::size_t i = 1; i < plain.size(); ++i) plain_repeats += plain[i] == plain[i - 1] ? 1 : 0;
  CHECK(plain_repeats > 0);
}

}  // namespace kirari::app::play
