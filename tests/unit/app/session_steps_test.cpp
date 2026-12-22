// Playback session: each case failed before its fix.
#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/session/session.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

constexpr std::int64_t kSourceUs = 41'708;  // 23,976 i/s

struct Rates final : StatsSource {
  std::int64_t source_us = kSourceUs;
  std::int64_t output_us = kSourceUs / 2;
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::int64_t output_period_us() const override { return output_us; }
  std::int64_t source_period_us() const override { return source_us; }
};

// A RIFE ×2 output frame: t = 1/2 between two sources, or a source (t = 0).
RingFrame output_frame(std::uint32_t slot, int k) {
  RingFrame f = ring_frame(slot, k * kSourceUs / 2);
  f.left = SourceId{static_cast<std::uint32_t>(k / 2)};
  f.right = SourceId{static_cast<std::uint32_t>((k + 1) / 2)};
  if (k % 2 != 0) {
    f.t_num = 1;
    f.t_den = 2;
  }
  return f;
}

}  // namespace

TEST_CASE("B13-01: frame by frame with interpolation, the step shows the next source", "[app][session]") {
  FrenchUi french;
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.extra = &rates}, stages, screen, clock);
  for (int k = 0; k < 8; ++k) session.handle(output_frame(static_cast<std::uint32_t>(k), k));
  REQUIRE(session.tick(screen.now_us));  // priming: source 0
  // The clock runs: the frame on screen becomes interpolated k = 1.
  clock.value = {.media_us = 5'000, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame);
  REQUIRE(screen.shown.back().frame->pts_us == kSourceUs / 2);
  REQUIRE(screen.shown.back().frame->t_num == 1);

  session.command(cmd::Pause{});
  clock.value.rate = 0.0;
  session.command(cmd::StepFrame{.direction = 1});
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame);
  const RingFrame stepped = *screen.shown.back().frame;
  CHECK(stepped.t_num == 0);                   // a source, not a RIFE frame
  CHECK(stepped.pts_us == 2 * kSourceUs / 2);  // the next one, k = 2
  // One more step: the source after (k = 4), interpolated k = 3 passed.
  session.command(cmd::StepFrame{.direction = 1});
  REQUIRE(session.tick(screen.now_us));
  CHECK(screen.shown.back().frame->t_num == 0);
  CHECK(screen.shown.back().frame->pts_us == 4 * kSourceUs / 2);
}

TEST_CASE("B13-01: from an interpolated frame, the exact seek targets the next source", "[app][session]") {
  FrenchUi french;
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.extra = &rates}, stages, screen, clock);
  session.handle(output_frame(0, 0));
  session.handle(output_frame(1, 1));  // the next source has not arrived: the step goes through a seek
  REQUIRE(session.tick(screen.now_us));
  clock.value = {.media_us = 5'000, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame->t_num == 1);
  session.command(cmd::Pause{});
  clock.value.rate = 0.0;
  stages.log.clear();
  session.command(cmd::StepFrame{.direction = 1});
  // The middle of the next source (k = 2), not that of the source after it.
  CHECK(std::ranges::find(stages.log, std::format("seek {}", kSourceUs + kSourceUs / 2)) != stages.log.end());
}

TEST_CASE("B13-02: full FIFO (blocked acquisitions), the visible delay counts the queued frame",
          "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  screen.period_us = 6'944;
  Session session(SessionConfig{.display_period_us = 6'944, .swapchain_depth = 2}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  screen.acquire_us = 6'000;  // each acquisition waits for the vsync: the screen's queue is full
  screen.queue_wait_us = 0;   // swap_buffers does not block
  for (int i = 0; i < 60; ++i) {
    session.request_present();
    REQUIRE(session.tick(screen.now_us));
  }
  // (depth − 1) periods in the queue, then half a period until the vsync.
  CHECK(session.visible_delay_us() >= 6'944 + 6'944 / 2);
  // A heavy composition (slow swap_buffers) without an acquisition wait: the queue is not full.
  screen.acquire_us = 0;
  screen.queue_wait_us = 6'000;
  for (int i = 0; i < 60; ++i) {
    session.request_present();
    REQUIRE(session.tick(screen.now_us));
  }
  CHECK(session.visible_delay_us() < 6'944);
}

TEST_CASE("B13-03: the visible delay does not flip on every presentation around the threshold",
          "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  screen.period_us = 6'944;
  Session session(SessionConfig{.display_period_us = 6'944, .swapchain_depth = 2}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  int flips = 0;
  std::int64_t last = session.visible_delay_us();
  for (int i = 0; i < 400; ++i) {
    // One acquisition in two waits for the screen (threshold: a quarter period, 1.736 ms).
    screen.acquire_us = i % 2 == 0 ? 2'000 : 1'000;
    session.request_present();
    REQUIRE(session.tick(screen.now_us));
    const std::int64_t now = session.visible_delay_us();
    if (now != last) ++flips;
    last = now;
  }
  CHECK(flips <= 2);
}

TEST_CASE("B13-04: subtitle gaps are counted per presentation", "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080}, stages, screen,
                  clock);
  session.handle(ring_frame(0, 0));
  session.handle(subs::SubtitleFrame{.pts_us = 500'000, .epoch = 0});  // answer for a frame to come
  REQUIRE(session.tick(screen.now_us));
  const std::size_t presents = screen.shown.size();
  for (int i = 0; i < 100; ++i) {
    screen.now_us += 1'000;
    REQUIRE(session.tick(screen.now_us));  // nothing new, nothing presented
  }
  CHECK(screen.shown.size() == presents);
  CHECK(session.stats().subtitle_gaps <= static_cast<std::int64_t>(presents));
}

TEST_CASE("Pause: a setting made before the ring recomputes the held frame", "[app][session]") {
  FrenchUi french;
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.extra = &rates}, stages, screen, clock);
  for (int k = 0; k < 4; ++k) {
    RingFrame f = output_frame(static_cast<std::uint32_t>(k), k);
    f.graded = 1;  // graded before the warp
    session.handle(f);
  }
  REQUIRE(session.tick(screen.now_us));
  clock.value = {.media_us = 5'000, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame->t_num == 1);  // interpolated k = 1
  session.command(cmd::Pause{});
  clock.value.rate = 0.0;
  stages.log.clear();
  const auto seeks = [&] {
    return std::ranges::count_if(stages.log,
                                 [](const std::string& line) { return line.starts_with("seek"); });
  };
  // A dragged slider: three changes close together, a single seek, 150 ms after the last.
  session.refresh_held(screen.now_us, false);
  session.refresh_held(screen.now_us + 50'000, false);
  session.refresh_held(screen.now_us + 100'000, false);
  REQUIRE(session.tick(screen.now_us + 200'000));
  CHECK(seeks() == 0);
  (void)session.tick(screen.now_us + 260'000);
  CHECK(seeks() == 1);
  // The middle of the interpolated frame's left source, not the next one.
  CHECK(std::ranges::find(stages.log, std::format("seek {}", kSourceUs / 2)) != stages.log.end());
  (void)session.tick(screen.now_us + 600'000);
  CHECK(seeks() == 1);
}

TEST_CASE("Pause: the held frame is recomputed from its own source, whatever moved its pts",
          "[app][session]") {
  // An exact seek gives the frame whose duration holds its target. The source at 1.042 s, 41 ms long in a
  // file whose timestamps are rounded to the millisecond, an average period being 41.708 ms.
  constexpr std::int64_t kStart = 1'042'000;
  constexpr std::int64_t kEnd = 1'083'000;
  RingFrame shown = ring_frame(0, kStart);
  SECTION("an instant after it") {
    shown.pts_us = kStart + 32'800;
    shown.t_num = 4;
    shown.t_den = 5;
  }
  SECTION("the source itself, shown at the vsync before it") {
    shown.pts_us = kStart - 8'000;
  }
  SECTION("the source itself, shown at the vsync after it") {
    shown.pts_us = kStart + 8'000;
  }
  shown.graded = 1;
  FrenchUi french;
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.extra = &rates}, stages, screen, clock);
  session.handle(shown);
  REQUIRE(session.tick(screen.now_us));
  session.command(cmd::Pause{});
  stages.log.clear();
  session.refresh_held(screen.now_us, true);
  (void)session.tick(screen.now_us + 200'000);
  const auto seek =
      std::ranges::find_if(stages.log, [](const std::string& line) { return line.starts_with("seek "); });
  REQUIRE(seek != stages.log.end());
  const std::int64_t target = std::stoll(seek->substr(5));
  CHECK(target >= kStart);
  CHECK(target < kEnd);
}

TEST_CASE("Paused on a source shown at a vsync, what seeks to it again finds it", "[app][session]") {
  // The same file: the source lasts from 1.042 s to 1.083 s, its neighbours start at 1 s and 1.083 s.
  constexpr std::int64_t kStart = 1'042'000;
  constexpr std::int64_t kEnd = 1'083'000;
  const std::int64_t shift_us = GENERATE(-8'000, 0, 8'000);
  INFO("vsync " << shift_us << " us from the source");
  FrenchUi french;
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.extra = &rates}, stages, screen, clock);
  session.handle(ring_frame(0, 1'000'000));
  RingFrame shown = ring_frame(1, kStart + shift_us);
  shown.source_us = kStart;
  session.handle(shown);
  REQUIRE(session.tick(screen.now_us));
  session.command(cmd::StepFrame{.direction = 1});
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame->slot == 1);
  CHECK(session.view().position_us == kStart);
  // A change of track.
  CHECK(session.shown_target_us() > kStart);
  CHECK(session.shown_target_us() < kEnd);
  stages.log.clear();
  const auto target = [&] {
    const auto seek =
        std::ranges::find_if(stages.log, [](const std::string& line) { return line.starts_with("seek "); });
    REQUIRE(seek != stages.log.end());
    return std::stoll(seek->substr(5));
  };
  SECTION("resume") {
    session.command(cmd::Play{});
    CHECK(target() > kStart);
    CHECK(target() < kEnd);
  }
  SECTION("step back") {
    session.command(cmd::StepFrame{.direction = -1});
    CHECK(target() > 1'000'000);
    CHECK(target() < kStart);
  }
  SECTION("step forward, the next source shown at a vsync too") {
    RingFrame next = ring_frame(2, kEnd + 8'000);
    next.source_us = kEnd;
    session.handle(next);
    session.command(cmd::StepFrame{.direction = 1});
    REQUIRE(session.tick(screen.now_us));
    CHECK(stages.log.empty());  // taken from the queue
    CHECK(screen.shown.back().frame->slot == 2);
  }
}

TEST_CASE("Pause: a display setting only recomposes the held frame", "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  session.handle(ring_frame(0, 0));  // graded on screen: graded false
  REQUIRE(session.tick(screen.now_us));
  session.command(cmd::Pause{});
  stages.log.clear();
  const std::size_t shown = screen.shown.size();
  session.refresh_held(screen.now_us, false);
  CHECK(session.tick(screen.now_us + 10'000).value().has_value());  // recomposed
  (void)session.tick(screen.now_us + 400'000);
  CHECK(screen.shown.size() == shown + 1);
  CHECK(std::ranges::none_of(stages.log, [](const std::string& line) { return line.starts_with("seek"); }));
  // The reduction acts in the chain whatever the grade: seek, to the middle of the source on screen (24 fps
  // for want of a measurement).
  session.refresh_held(screen.now_us + 400'000, true);
  (void)session.tick(screen.now_us + 600'000);
  CHECK(std::ranges::find(stages.log, std::format("seek {}", 41'667 / 2)) != stages.log.end());
}

// --- Paused with the audio leading ---

namespace {

// A film paused on its tenth source, `outputs` frames per source. After each seek, the chain delivers the
// frames from the target on, and the audio publishes a stopped clock at the target, as AudioPlayer does.
struct PausedFilm {
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  int outputs;
  Session session;

  PausedFilm(int outputs_per_source, SessionConfig config)
      : outputs(outputs_per_source), session(with_rates(std::move(config)), stages, screen, clock) {
    session.command(cmd::Pause{});
    deliver(10 * kSourceUs);
  }
  SessionConfig with_rates(SessionConfig config) {
    rates.output_us = kSourceUs / outputs;
    config.extra = &rates;
    return config;
  }
  void settle() {
    for (int i = 0; i < 4; ++i) REQUIRE(session.tick(screen.now_us));
  }
  void deliver(std::int64_t target_us) {
    const int first = static_cast<int>(target_us / kSourceUs);
    for (int k = 0; k < 3 * outputs; ++k) {
      RingFrame f = ring_frame(static_cast<std::uint32_t>(k), (first * kSourceUs) + (k * kSourceUs / outputs),
                               session.epoch());
      f.t_num = k % outputs;
      f.t_den = outputs;
      session.handle(f);
    }
    clock.value = {.media_us = target_us,
                   .host_us = screen.now_us,
                   .rate = 0.0,
                   .epoch = session.epoch(),
                   .valid = true};
    settle();
  }
  // The target of the seek asked since the last call, delivered; nothing if none was.
  std::optional<std::int64_t> answer_seek() {
    const auto asked =
        std::ranges::find_if(stages.log, [](const std::string& l) { return l.starts_with("seek "); });
    if (asked == stages.log.end()) {
      settle();
      return std::nullopt;
    }
    const std::int64_t target = std::stoll(asked->substr(5));
    stages.log.clear();
    deliver(target);
    return target;
  }
  void run_from(std::int64_t media_us) {
    clock.value = {
        .media_us = media_us, .host_us = screen.now_us, .rate = 1.0, .epoch = session.epoch(), .valid = true};
    REQUIRE(session.tick(screen.now_us));
  }
  // The source on screen; −1 for an interpolated frame.
  std::int64_t source() const {
    REQUIRE(screen.shown.back().frame);
    const RingFrame& f = *screen.shown.back().frame;
    return f.t_num == 0 ? f.pts_us / kSourceUs : -1;
  }
};

// Fast mode in full screen at 165 Hz and in a window at 60 Hz, then no interpolation in a window at 60 Hz: no
// lock on the display, the audio leads.
struct Paused {
  int outputs;
  SessionConfig config;
};
Paused audio_leads(int which) {
  if (which == 0) return {.outputs = 5, .config = {.display_period_us = 6'060}};
  return {.outputs = which == 1 ? 5 : 1, .config = {.display_period_us = 16'667, .video_latency_us = 32'000}};
}

}  // namespace

TEST_CASE("Paused with the audio leading, each step back goes back one source", "[app][session]") {
  FrenchUi french;
  const int which = GENERATE(0, 1, 2);
  INFO("display " << which);
  Paused setup = audio_leads(which);
  PausedFilm film(setup.outputs, std::move(setup.config));
  for (int k = 1; k <= 4; ++k) {
    film.session.command(cmd::StepFrame{.direction = -1});
    REQUIRE(film.answer_seek());
    CHECK(film.source() == 10 - k);
  }
  // Forward again: the frames after the held one stayed in the queue.
  film.session.command(cmd::StepFrame{.direction = 1});
  CHECK_FALSE(film.answer_seek());
  CHECK(film.source() == 7);
  film.session.command(cmd::StepFrame{.direction = 1});
  CHECK_FALSE(film.answer_seek());
  CHECK(film.source() == 8);
}

TEST_CASE("Paused with the audio leading, a picture setting keeps the held source", "[app][session]") {
  FrenchUi french;
  const int which = GENERATE(0, 1, 2);
  INFO("display " << which);
  Paused setup = audio_leads(which);
  PausedFilm film(setup.outputs, std::move(setup.config));
  for (int k = 0; k < 4; ++k) {
    film.session.refresh_held(film.screen.now_us, true);
    film.screen.now_us += 200'000;
    film.settle();
    REQUIRE(film.answer_seek());
    CHECK(film.source() == 10);
  }
}

TEST_CASE("Paused with the audio leading, a seek holds the image at its target", "[app][session]") {
  FrenchUi french;
  const int which = GENERATE(0, 1, 2);
  INFO("display " << which);
  Paused setup = audio_leads(which);
  PausedFilm film(setup.outputs, std::move(setup.config));
  film.session.command(cmd::Seek{.target_us = (30 * kSourceUs) + 5'000});
  REQUIRE(film.answer_seek());
  CHECK(film.source() == 30);
  film.screen.now_us += 5'000'000;
  film.settle();
  CHECK(film.source() == 30);
}

TEST_CASE("Playback resumed after a step goes on from the held source", "[app][session]") {
  FrenchUi french;
  const int which = GENERATE(0, 1, 2);
  const bool forward = GENERATE(false, true);
  INFO("display " << which << ", last step " << (forward ? "forward" : "back"));
  Paused setup = audio_leads(which);
  PausedFilm film(setup.outputs, std::move(setup.config));
  film.session.command(cmd::StepFrame{.direction = -1});
  REQUIRE(film.answer_seek());
  if (forward) {
    film.session.command(cmd::StepFrame{.direction = 1});
    REQUIRE_FALSE(film.answer_seek());
  }
  const std::int64_t held = forward ? 10 : 9;
  REQUIRE(film.source() == held);
  film.stages.log.clear();
  film.session.command(cmd::Play{});
  CHECK_FALSE(film.session.paused());
  // A step taken from the queue left the audio behind: it comes back by a seek to the same source.
  const std::optional<std::int64_t> sought = film.answer_seek();
  CHECK(sought.has_value() == forward);
  if (sought) CHECK(*sought / kSourceUs == held);
  film.run_from((held * kSourceUs) + (kSourceUs / 2));
  REQUIRE(film.screen.shown.back().frame);
  CHECK(film.screen.shown.back().frame->pts_us >= held * kSourceUs);
  film.run_from((held + 1) * kSourceUs);
  CHECK(film.screen.shown.back().frame->pts_us >= (held + 1) * kSourceUs);
}

}  // namespace kirari::app::play
