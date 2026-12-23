// The session and the clock: resume after pause, end of playback, step back from an interpolated frame,
// appearance vblank. Each case failed before its fix.
#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>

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

constexpr std::int64_t kSourceUs = 41'708;  // 23,976 i/s

struct Rates final : StatsSource {
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::int64_t output_period_us() const override { return kSourceUs / 2; }
  std::int64_t source_period_us() const override { return kSourceUs; }
};

}  // namespace

TEST_CASE("C13-02: resuming restarts the clock where it froze, not at the frame's pts", "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.display_period_us = 16'667}, stages, screen, clock);
  for (std::uint32_t k = 0; k < 16; ++k) session.handle(ring_frame(k, k * kSourceUs));
  REQUIRE(session.tick(screen.now_us));  // amorce
  clock.value = {.media_us = 400'000, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  REQUIRE(session.tick(screen.now_us));
  const std::int64_t shown = screen.shown.back().frame->pts_us;
  REQUIRE(shown != 400'000);  // the shown frame is chosen ahead of the clock
  session.command(cmd::Pause{});
  clock.value = {.media_us = 400'000, .host_us = screen.now_us, .rate = 0.0, .valid = true};  // frozen
  session.command(cmd::Play{});
  CHECK(stages.log.back() == "play 0 400000");
}

TEST_CASE("C13-03: the end waits for the clock to pass the file's duration (longest audio, held card)",
          "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.duration_us = 5'000'000, .display_period_us = 16'667}, stages, screen,
                  clock);
  session.handle(ring_frame(0, 0));
  session.handle(ring_frame(1, kSourceUs));  // the last frame, held until 5 s (end of audio)
  session.handle(StreamEnded{.epoch = 0});
  std::int64_t media = 0;
  while (!session.finished() && media < 6'000'000) {
    clock.value = {.media_us = media, .host_us = screen.now_us, .rate = 1.0, .valid = true};
    (void)session.tick(screen.now_us);
    screen.now_us += 10'000;
    media += 10'000;
  }
  CHECK(media >= 5'000'000);
  CHECK(media < 5'100'000);
}

TEST_CASE("C13-03: clock stopped, the end comes after a one-second grace", "[app][session]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.duration_us = 60'000'000, .display_period_us = 16'667}, stages, screen,
                  clock);
  session.handle(ring_frame(0, 0));
  session.handle(StreamEnded{.epoch = 0});
  clock.value = {.media_us = 0, .host_us = 0, .rate = 1.0, .valid = true};
  (void)session.tick(screen.now_us);
  clock.value.rate = 0.0;  // the clock no longer runs (audio finished, nothing leads)
  while (!session.finished() && screen.now_us < 3'000'000) {
    screen.now_us += 10'000;
    (void)session.tick(screen.now_us);
  }
  CHECK(session.finished());
  CHECK(screen.now_us < 1'100'000);
}

// The sound goes on under the last image. Resumed, the clock is still stopped until the device plays.
TEST_CASE("A pause on the last image does not cut the sound that goes on", "[app][session]") {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.duration_us = 12'000'000, .display_period_us = 16'667}, stages, screen,
                  clock);
  session.handle(ring_frame(0, 0));
  session.handle(ring_frame(1, kSourceUs));
  session.handle(StreamEnded{.epoch = 0, .read = {.played_us = 12'000'000, .all_us = 12'000'000}});
  std::int64_t media = 0;
  double rate = 1.0;
  const auto run = [&](std::int64_t for_us) {
    for (const std::int64_t until = screen.now_us + for_us; screen.now_us < until && !session.finished();) {
      clock.value = {.media_us = media, .host_us = screen.now_us, .rate = rate, .valid = true};
      REQUIRE(session.tick(screen.now_us));
      screen.now_us += 10'000;
      if (rate > 0.0) media += 10'000;
    }
  };
  run(8'000'000);
  REQUIRE_FALSE(session.finished());
  session.command(cmd::Pause{});
  rate = 0.0;
  run(12'000'000);
  session.command(cmd::Play{});
  SECTION("the device opens again, then the sound is heard to its end") {
    run(2'000'000);
    CHECK_FALSE(session.finished());
    rate = 1.0;
    run(3'900'000);
    CHECK_FALSE(session.finished());
    run(1'000'000);
    CHECK(session.finished());
    CHECK(media < 12'100'000);
  }
  SECTION("a sound that never restarts does not hold the image") {
    run(6'000'000);
    CHECK(session.finished());
  }
}

namespace {

// The media time where playback ends, for a file of duration_us whose stream ended after two frames, `read`
// far into the file; the source gave it up first if lost.
struct Ending {
  std::int64_t at_us = 0;
  std::optional<std::int64_t> cut_at_us;
  bool failed = false;
  bool played_out = false;
};
Ending ending(std::int64_t duration_us, const media::ReadExtent& read, bool lost = false,
              std::int64_t played_duration_us = 0) {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(
      SessionConfig{
          .duration_us = duration_us, .played_duration_us = played_duration_us, .display_period_us = 16'667},
      stages, screen, clock);
  session.handle(ring_frame(0, 0));
  session.handle(ring_frame(1, kSourceUs));
  if (lost)
    session.handle(StageRefusal{
        .stage = "source",
        .refusal = {
            .code = RefusalCode::IoFailed, .detail = "packet read, after 24 attempts", .recoverable = true}});
  session.handle(StreamEnded{.epoch = 0, .read = read});
  std::int64_t media = 0;
  for (; !session.finished() && media < 200'000'000; media += 10'000, screen.now_us += 10'000) {
    clock.value = {.media_us = media, .host_us = screen.now_us, .rate = 1.0, .valid = true};
    (void)session.tick(screen.now_us);
  }
  return {.at_us = media,
          .cut_at_us = session.cut_short_at(),
          .failed = session.failure().has_value(),
          .played_out = session.played_out()};
}

}  // namespace

TEST_CASE("A file the source gives up ends once what it read is played", "[app][session]") {
  constexpr std::int64_t kDuration = 600'000'000;
  // Only the picture: the one-second grace, not the rest of the episode.
  const Ending at_once = ending(kDuration, {.played_us = 2 * kSourceUs, .all_us = 2 * kSourceUs}, true);
  CHECK(at_once.failed);  // said, and no next episode
  CHECK_FALSE(at_once.played_out);
  CHECK(at_once.at_us < 1'200'000);
  CHECK_FALSE(at_once.cut_at_us);  // the file itself may be whole
  // The sound read further than the picture is heard to its end; a sign drawn over the whole episode does not
  // hold the frozen picture.
  const Ending heard = ending(kDuration, {.played_us = 4'000'000, .all_us = kDuration}, true);
  CHECK(heard.at_us >= 4'000'000);
  CHECK(heard.at_us < 4'200'000);
}

TEST_CASE("A file cut before its end stops where it stops", "[app][session]") {
  constexpr std::int64_t kDuration = 600'000'000;
  const Ending cut = ending(kDuration, {.played_us = 3'000'000, .all_us = 5'000'000});
  CHECK_FALSE(cut.failed);
  CHECK(cut.played_out);
  CHECK(cut.at_us >= 5'000'000);  // its last line of subtitles stays its time
  CHECK(cut.at_us < 5'200'000);
  CHECK(cut.cut_at_us == 3'000'000);
}

TEST_CASE("Quitting is not the end of the file", "[app][session]") {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.duration_us = 0, .display_period_us = 16'667}, stages, screen, clock);
  session.handle(ring_frame(0, 0));
  CHECK_FALSE(session.played_out());
  session.command(cmd::Quit{});
  CHECK(session.finished());
  CHECK_FALSE(session.played_out());
}

TEST_CASE("A held end card or a longer track is not a cut file", "[app][session]") {
  // Seven seconds that no packet covers: played to the announced duration.
  const Ending card = ending(8'000'000, {.played_us = 1'000'000, .all_us = 1'000'000});
  CHECK(card.at_us >= 8'000'000);
  CHECK(card.at_us < 8'200'000);
  CHECK_FALSE(card.cut_at_us);
  // Credits in the subtitles over a picture that ended thirty seconds before.
  const Ending credits = ending(31'000'000, {.played_us = 1'000'000, .all_us = 31'000'000});
  CHECK(credits.at_us >= 31'000'000);
  CHECK_FALSE(credits.cut_at_us);
}

TEST_CASE("The sound of a picture that ended long before is heard to its end", "[app][session]") {
  const Ending heard = ending(100'000'000, {.played_us = 100'000'000, .all_us = 100'000'000});
  CHECK(heard.at_us >= 100'000'000);
  CHECK(heard.at_us < 100'200'000);
  // The file given up by the source: the sound it read, all the same.
  const Ending lost = ending(600'000'000, {.played_us = 100'000'000, .all_us = 100'000'000}, true);
  CHECK(lost.at_us >= 100'000'000);
  CHECK(lost.at_us < 100'200'000);
  // Without a sound, a line of subtitles or an announced duration holds the last image one minute at most.
  const Ending held = ending(150'000'000, {.played_us = 1'000'000, .all_us = 150'000'000});
  CHECK(held.at_us >= 59'000'000);
  CHECK(held.at_us < 62'000'000);
}

// A sign left open to five minutes in a file of eight seconds: the container's duration is the sign's.
TEST_CASE("A line of subtitles left open past the end is not a cut file", "[app][session]") {
  constexpr std::int64_t kSign = 300'000'000;
  const Ending whole = ending(kSign, {.played_us = 8'000'000, .all_us = 11'000'000}, false, 8'000'000);
  CHECK_FALSE(whole.cut_at_us);
  // Nor held on its last image until the sign's end.
  CHECK(whole.at_us >= 8'000'000);
  CHECK(whole.at_us < 11'200'000);
  // Cut for good, under the same sign.
  const Ending cut = ending(kSign, {.played_us = 3'000'000, .all_us = 3'000'000}, false, 60'000'000);
  CHECK(cut.cut_at_us == 3'000'000);
  CHECK(cut.at_us < 3'200'000);
  // Lengths copied from a longer file: the container's duration still bounds them.
  const Ending copied = ending(8'000'000, {.played_us = 7'900'000, .all_us = 7'900'000}, false, 60'000'000);
  CHECK_FALSE(copied.cut_at_us);
}

namespace {

// A file of 2 s whose timestamps start over at 80 ms: two frames of the first stretch, the clock, and what
// the session asked for.
struct StartsOver {
  static constexpr std::int64_t kEndUs = 2'000'000;
  static constexpr std::int64_t kAgainUs = 80'000;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session{SessionConfig{.duration_us = 60'000'000, .display_period_us = 16'667}, stages, screen,
                  clock};
  std::int64_t media = 0;
  double rate = 1.0;

  void end(std::uint32_t epoch, std::int64_t restarts_us) {
    session.handle(StreamEnded{.epoch = epoch,
                               .read = {.played_us = kEndUs, .all_us = kEndUs, .restarts_us = restarts_us}});
  }
  void run(std::int64_t for_us, std::uint32_t epoch = 0) {
    for (const std::int64_t until = screen.now_us + for_us; screen.now_us < until && !session.finished();) {
      clock.value = {
          .media_us = media, .host_us = screen.now_us, .rate = rate, .epoch = epoch, .valid = true};
      REQUIRE(session.tick(screen.now_us));
      screen.now_us += 10'000;
      if (rate > 0.0) media += 10'000;
    }
  }
  std::ptrdiff_t asked(std::string_view what) const { return std::ranges::count(stages.log, what); }
};

}  // namespace

TEST_CASE("Timestamps that start over: the rest is asked for once the end is heard", "[app][session]") {
  StartsOver file;
  file.session.handle(ring_frame(0, 0));
  file.session.handle(ring_frame(1, kSourceUs));
  file.end(0, StartsOver::kAgainUs);
  file.run(1'900'000);
  CHECK(file.asked("read on") == 0);
  SECTION("then it plays as after a seek, to its own end") {
    file.run(200'000);
    REQUIRE(file.asked("read on") == 1);
    CHECK(file.asked("flush 1") == 1);
    CHECK(file.asked("seek 80000") == 0);
    REQUIRE_FALSE(file.session.finished());
    file.session.handle(ring_frame(2, StartsOver::kAgainUs, 1));
    file.media = StartsOver::kAgainUs;
    file.run(20'000, 1);
    CHECK(file.asked("play 1 80000") == 1);
    file.end(1, kNoPts);
    file.run(1'700'000, 1);
    CHECK_FALSE(file.session.finished());
    file.run(400'000, 1);
    CHECK(file.session.played_out());
    CHECK_FALSE(file.session.cut_short_at());  // the announced duration is not that stretch's
    CHECK(file.asked("read on") == 1);
  }
  SECTION("not under a pause") {
    file.session.command(cmd::Pause{});
    file.rate = 0.0;
    file.run(5'000'000);
    CHECK(file.asked("read on") == 0);
    file.session.command(cmd::Play{});
    file.rate = 1.0;
    file.run(300'000);
    CHECK(file.asked("read on") == 1);
  }
  SECTION("a full mailbox: asked again, never without its flush") {
    file.stages.refuse_flushes = 1;
    file.run(200'000);
    CHECK(file.asked("flush 1 refused") == 1);
    CHECK(file.asked("flush 2") == 1);
    CHECK(file.asked("read on") == 1);
  }
  SECTION("not after a seek") {
    file.session.command(cmd::Seek{.target_us = 500'000});
    file.run(500'000);
    CHECK(file.asked("read on") == 0);
  }
}

TEST_CASE("Timestamps that start over: a seek past the last frame before them goes on", "[app][session]") {
  StartsOver file;
  file.session.handle(ring_frame(0, 0));
  file.run(100'000);
  file.session.command(cmd::Seek{.target_us = 1'990'000});
  file.end(1, StartsOver::kAgainUs);
  file.run(2'000'000);
  CHECK(file.asked("read on") == 1);
}

TEST_CASE("C13-07: previous frame from an interpolated one, the left source", "[app][session]") {
  FrenchUi french;
  Rates rates;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.extra = &rates}, stages, screen, clock);
  for (int k = 0; k < 6; ++k) {
    RingFrame f = ring_frame(static_cast<std::uint32_t>(k), k * kSourceUs / 2);
    if (k % 2 != 0) {
      f.t_num = 1;
      f.t_den = 2;
    }
    session.handle(f);
  }
  REQUIRE(session.tick(screen.now_us));
  // The clock runs up to interpolated k = 3, between sources 1 (k = 2) and 2 (k = 4).
  clock.value = {.media_us = 3 * kSourceUs / 2 - 1'000, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame->t_num == 1);
  REQUIRE(screen.shown.back().frame->pts_us == 3 * kSourceUs / 2);
  session.command(cmd::Pause{});
  clock.value.rate = 0.0;
  stages.log.clear();
  session.command(cmd::StepFrame{.direction = -1});
  // The middle of source 1, shown just before, and not that of source 0.
  CHECK(std::ranges::find(stages.log, std::format("seek {}", kSourceUs + kSourceUs / 2)) != stages.log.end());
}

TEST_CASE("C13-04: by vblank number, the frame appears at its vblank, not one before",
          "[app][session][present]") {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  constexpr std::int64_t kPeriod = 16'667;
  Session session(SessionConfig{.display_period_us = kPeriod, .display_hz = 60.0, .vsync_index = true},
                  stages, screen, clock);
  screen.grid = core::VblankGrid{.phase_us = 0.0, .period_us = static_cast<double>(kPeriod)};
  // Master clock = host clock. Frame 1 is due at vblank 10; frame 0 precedes it.
  session.handle(ring_frame(0, 9 * kPeriod));
  session.handle(ring_frame(1, 10 * kPeriod));
  REQUIRE(session.tick(screen.now_us));  // priming: frame 0
  // Just before vblank 9: a presentation made now appears at vblank 9. The frame for vblank 10 must not leave
  // yet; the old computation counted the average vsync wait twice and sent it.
  screen.now_us = 9 * kPeriod - 2'000;
  clock.value = {.media_us = screen.now_us, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  (void)session.tick(screen.now_us);
  REQUIRE(screen.shown.back().frame);
  CHECK(screen.shown.back().frame->slot == 0);
  // Just after vblank 9: the presentation appears at vblank 10, frame 1 leaves.
  screen.now_us = 9 * kPeriod + 2'000;
  clock.value = {.media_us = screen.now_us, .host_us = screen.now_us, .rate = 1.0, .valid = true};
  session.request_present();
  (void)session.tick(screen.now_us);
  REQUIRE(screen.shown.back().frame);
  CHECK(screen.shown.back().frame->slot == 1);
}

}  // namespace kirari::app::play
