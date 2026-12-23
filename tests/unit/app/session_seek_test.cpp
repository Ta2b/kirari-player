// The session, frame stepping and lost clock commands: step stuck in VFR, Play and Pause refused by a full
// box, resume after steps taken from the queue, seek lost by the source.
#include <algorithm>
#include <optional>
#include <string>
#include <utility>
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

struct SourceRate final : StatsSource {
  std::int64_t period_us = 41'667;
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::int64_t source_period_us() const override { return period_us; }
};

struct Rig {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;
  explicit Rig(SessionConfig config = {}) : session(std::move(config), stages, screen, clock) {}
  void run_clock(std::int64_t media_us, std::uint32_t epoch = 0) {
    clock.value = {
        .media_us = media_us, .host_us = screen.now_us, .rate = 1.0, .epoch = epoch, .valid = true};
  }
  void tick() { REQUIRE(session.tick(screen.now_us)); }
  std::int64_t shown_pts() const {
    REQUIRE(!screen.shown.empty());
    REQUIRE(screen.shown.back().frame);
    return screen.shown.back().frame->pts_us;
  }
  std::ptrdiff_t count(const std::string& line) const { return std::ranges::count(stages.log, line); }
};

}  // namespace

// The announced frame rate (59.94 fps) is higher than the real one (23.976 fps): a step's target falls inside
// the shown frame, the seek returns it as is. The next step starts from the target, and the frame ends up
// changing.
TEST_CASE(
    "Frame by frame in VFR: a step that falls back into the shown frame does not block the next (A13-05)",
    "[app][session]") {
  kirari::app::play::FrenchUi french;
  SourceRate rate;
  rate.period_us = 16'683;
  Rig rig(SessionConfig{.duration_us = 60'000'000, .extra = &rate});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 1025024");
  rig.session.handle(ring_frame(1, 1'000'000, 1));  // the same frame, which lasts 41.7 ms
  rig.tick();
  REQUIRE(rig.shown_pts() == 1'000'000);
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 1041707");  // beyond the end of the shown frame
  rig.session.handle(ring_frame(2, 1'041'708, 2));
  rig.tick();
  CHECK(rig.shown_pts() == 1'041'708);
  // Starting from another frame, the mark is forgotten: the next step starts again from the shown frame.
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 1066732");
}

// The same, from a source shown at the vsync before its pts: the seek gives it back at its own.
TEST_CASE("Frame by frame in VFR: the source shown at a vsync does not block the next step",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  SourceRate rate;
  rate.period_us = 16'683;
  Rig rig(SessionConfig{.duration_us = 60'000'000, .extra = &rate});
  RingFrame shown = ring_frame(0, 994'000);
  shown.source_us = 1'000'000;
  rig.session.handle(shown);
  rig.tick();
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 1025024");
  rig.session.handle(ring_frame(1, 1'000'000, 1));
  rig.tick();
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 1041707");  // beyond the end of the shown frame
}

TEST_CASE("A pause refused by the audio mailbox is repeated on the next turn (A13-06)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 40'000));
  rig.tick();
  rig.run_clock(40'000);
  rig.stages.log.clear();
  rig.stages.refuse_clock = 1;
  rig.session.command(cmd::Pause{});
  CHECK(rig.stages.log == std::vector<std::string>{"pause refused"});
  rig.tick();
  CHECK(rig.stages.log == std::vector<std::string>{"pause refused", "pause"});
  rig.tick();
  CHECK(rig.count("pause") == 1);  // passed: nothing more to repeat
}

TEST_CASE("A refused Play is repeated, and forgotten if the pause comes back first (A13-06)",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 40'000));
  rig.tick();
  rig.session.command(cmd::Pause{});
  rig.stages.log.clear();
  rig.stages.refuse_clock = 1;
  rig.session.command(cmd::Play{});
  CHECK(rig.stages.log == std::vector<std::string>{"play 0 40000 refused"});
  rig.tick();
  CHECK(rig.stages.log.back() == "play 0 40000");
  rig.stages.log.clear();
  rig.stages.refuse_clock = 1;
  rig.session.command(cmd::Pause{});
  rig.session.command(cmd::Play{});  // the refused pause is overtaken: only the resume counts
  rig.tick();
  CHECK(rig.count("play 0 40000") == 1);
  // Nor a repeat at the next round: the audio clock stopped under a "playing" bar.
  rig.tick();
  CHECK(rig.stages.log == std::vector<std::string>{"pause refused", "play 0 40000"});
}

TEST_CASE("Resuming after steps taken from the queue: an exact seek resyncs the audio (A13-07)",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::Pause{});
  rig.session.handle(ring_frame(1, 1'041'667));
  rig.session.command(cmd::StepFrame{.direction = 1});
  rig.tick();
  REQUIRE(rig.shown_pts() == 1'041'667);
  rig.stages.log.clear();
  rig.session.command(cmd::Play{});
  // The middle of the shown source: its start, rounded to the millisecond by the file, would give back the
  // one before.
  CHECK(rig.stages.log == std::vector<std::string>{"pause", "flush 1", "seek 1062500"});
  CHECK_FALSE(rig.session.paused());
  // Without steps in the queue, the resume starts from the shown frame, without a seek.
  rig.session.handle(ring_frame(2, 1'041'667, 1));
  rig.tick();
  rig.session.command(cmd::Pause{});
  rig.stages.log.clear();
  rig.session.command(cmd::Play{});
  CHECK(rig.stages.log == std::vector<std::string>{"play 1 1041667"});
}

TEST_CASE("A seek lost by the source is replayed, more and more slowly (A13-08)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  Refusal lost{RefusalCode::SeekFailed, "lecture : Input/output error"};
  lost.recoverable = true;
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  CHECK(rig.count("seek 5000000") == 1);
  rig.screen.now_us += 1'500'000;
  rig.tick();
  CHECK(rig.count("seek 5000000") == 1);  // not yet
  rig.screen.now_us += 600'000;
  rig.tick();
  CHECK(rig.count("seek 5000000") == 2);
  CHECK(rig.stages.log.back() == "seek 5000000");
  // Lost again: the timeout doubles (4 s).
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  rig.screen.now_us += 3'000'000;
  rig.tick();
  CHECK(rig.count("seek 5000000") == 2);
  rig.screen.now_us += 1'100'000;
  rig.tick();
  CHECK(rig.count("seek 5000000") == 3);
  // The share comes back: the frame arrives, nothing more is replayed.
  rig.session.handle(ring_frame(1, 5'000'000, rig.session.epoch()));
  rig.tick();
  CHECK(rig.shown_pts() == 5'000'000);
  rig.screen.now_us += 20'000'000;
  rig.tick();
  CHECK(rig.count("seek 5000000") == 3);
}

TEST_CASE("A refused seek whose source finds its position again is not replayed (A13-08)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  Refusal lost{RefusalCode::SeekFailed, "lecture"};
  lost.recoverable = true;
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  rig.session.handle(ring_frame(1, 1'000'000, rig.session.epoch()));  // back to the held frame
  rig.screen.now_us += 5'000'000;
  rig.tick();
  CHECK(rig.count("seek 5000000") == 1);
}

}  // namespace kirari::app::play

namespace kirari::app::play {

// An exact seek shows the frame on screen at its target: aimed at the line's start, it shows the frame
// before, without the line, and the "next line" read from that frame is the same one (F25-01).
TEST_CASE("Ctrl+arrows land on the first frame that shows the line (F25-01)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  SourceRate rate;
  rate.period_us = 41'708;
  Rig rig(SessionConfig{.duration_us = 60'000'000, .subtitles = true, .extra = &rate});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.session.handle(
      subs::SubtitleFrame{.pts_us = 1'000'000, .previous_line_us = 200'000, .next_line_us = 10'000'000});
  rig.tick();
  rig.session.command(cmd::Pause{});
  rig.session.command(cmd::SubtitleSeek{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 10041707");
}

}  // namespace kirari::app::play

namespace kirari::app::play {

// A remux whose header duration is short: past it, → goes on instead of coming back to it (F25-06).
TEST_CASE("A seek past a too short duration is not brought back to it (F25-06)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 62'000'000));
  rig.tick();
  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000, .exact = true});
  CHECK(rig.stages.log.back() == "seek 67000000");
}

}  // namespace kirari::app::play

namespace kirari::app::play {

// An exact seek to a chapter shows the image on screen at its start, which begins just before it: paused
// there, the chapter is the one asked for, and the next step leaves it.
TEST_CASE("Paused at the start of a chapter, the player is in it", "[app][session][chapters]") {
  kirari::app::play::FrenchUi french;
  const std::vector<ChapterMark> chapters{
      {.start_us = 0, .title = "Cold open"},
      {.start_us = 90'006'583, .title = "Opening"},
      {.start_us = 180'000'000, .title = "Part A"},
  };
  Rig rig(SessionConfig{.duration_us = 1'440'000'000, .chapters = chapters});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::Pause{});
  rig.session.command(cmd::Seek{.target_us = 90'006'583});
  rig.session.handle(ring_frame(1, 89'965'000, 1));  // a Matroska image: 42 ms, pts to the millisecond
  rig.tick();
  ControlsView view = rig.session.view();
  CHECK(view.position_us == 89'965'000);
  CHECK(chapter_at(view.chapters, view.chapter_us()) == 1U);
  CHECK(chapter_step_target(view.chapters, view.chapter_us(), view.duration_us, 1) == 180'000'000);
  CHECK(chapter_step_target(view.chapters, view.chapter_us(), view.duration_us, -1) == 0);
  // "Skip opening" while paused: the opening is over.
  CHECK(credits_skip_target(view.chapters, view.chapter_us(), view.duration_us) == 180'000'000);
  rig.session.command(cmd::Seek{.target_us = 180'000'000});
  rig.session.handle(ring_frame(2, 179'971'000, 2));
  rig.tick();
  view = rig.session.view();
  CHECK_FALSE(credits_skip_target(view.chapters, view.chapter_us(), view.duration_us));
  // A keyframe seek does not reach its target: the shown image alone says the chapter.
  rig.session.command(cmd::Seek{.target_us = 90'500'000, .exact = false});
  rig.session.handle(ring_frame(3, 85'000'000, 3));
  rig.tick();
  view = rig.session.view();
  CHECK(chapter_at(view.chapters, view.chapter_us()) == 0U);
}

// A held arrow on a long GOP: the fast seek lands on the keyframe nearest its target, which can be behind
// the shown frame. The next repeat starts from the target, not from that keyframe (F25-03).
TEST_CASE("A held arrow never goes back (F25-03)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 600'000'000});
  rig.session.handle(ring_frame(0, 2'000'000));
  rig.tick();
  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000, .exact = false});
  CHECK(rig.stages.log.back() == "seek 7000000 fast");
  rig.session.handle(ring_frame(1, 0, 1));  // the keyframe nearest 7 s, of a 20 s GOP
  rig.tick();
  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000, .exact = false});
  CHECK(rig.stages.log.back() == "seek 12000000 fast");
}

// A chapter reached between two arrows: the second one starts from it, not from where the first one led.
TEST_CASE("An arrow after a jump starts from the jump", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 600'000'000});
  rig.session.handle(ring_frame(0, 100'000'000));
  rig.tick();
  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000, .exact = false});
  CHECK(rig.stages.log.back() == "seek 105000000 fast");
  rig.session.command(cmd::Seek{.target_us = 30'000'000});
  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000, .exact = false});
  CHECK(rig.stages.log.back() == "seek 35000000 fast");
}

TEST_CASE("An arrow after a jump to a subtitle line starts from the line", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 600'000'000, .subtitles = true});
  rig.session.handle(ring_frame(0, 100'000'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 100'000'000});
  rig.tick();
  rig.session.command(cmd::SeekRelative{.delta_us = -5'000'000, .exact = false});
  CHECK(rig.stages.log.back() == "seek 95000000 fast");
  rig.session.handle(ring_frame(1, 95'000'000, 1));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 95'000'000, .epoch = 1, .next_line_us = 140'000'000});
  rig.tick();
  rig.session.command(cmd::SubtitleSeek{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 140041666");  // the first frame that shows the line
  rig.session.command(cmd::SeekRelative{.delta_us = -5'000'000, .exact = false});
  CHECK(rig.stages.log.back() == "seek 135041666 fast");
}

}  // namespace kirari::app::play
