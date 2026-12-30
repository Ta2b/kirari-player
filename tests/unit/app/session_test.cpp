// The main thread's session with doubles: priming, clock, late frames, seek, pause, subtitles, end of stream.
#include "app/play/session/session.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "captured_log.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

struct Rig {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;

  explicit Rig(SessionConfig config = {}) : session(std::move(config), stages, screen, clock) {}

  // The master clock starts from media_us at the screen's current host instant.
  void run_clock(std::int64_t media_us, std::uint32_t epoch = 0) {
    clock.value = {
        .media_us = media_us, .host_us = screen.now_us, .rate = 1.0, .epoch = epoch, .valid = true};
  }
  void tick() {
    auto shown = session.tick(screen.now_us);
    REQUIRE(shown);
  }
  std::int64_t shown_pts() const {
    REQUIRE(!screen.shown.empty());
    REQUIRE(screen.shown.back().frame);
    return screen.shown.back().frame->pts_us;
  }
};

TEST_CASE("Priming: the first frame leaves at once, then the clock starts from its pts", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.begin(0);
  rig.tick();
  CHECK_FALSE(rig.screen.shown.back().frame);  // nothing yet: black frame and OSD
  CHECK(rig.stages.log.empty());

  rig.session.handle(ring_frame(0, 40'000));
  rig.session.handle(ring_frame(1, 80'000));
  rig.tick();
  CHECK(rig.shown_pts() == 40'000);
  CHECK(rig.stages.log == std::vector<std::string>{"play 0 40000"});

  // Clock not valid yet: the frame stays.
  rig.tick();
  CHECK(rig.shown_pts() == 40'000);
  rig.run_clock(80'000);
  rig.tick();
  CHECK(rig.shown_pts() == 80'000);
  REQUIRE(rig.stages.freed.size() == 1);  // slot 0 goes back to gpu, next value
  CHECK(rig.stages.freed[0].slot == 0);
  CHECK(rig.stages.freed[0].semaphore_value == 2);
}

TEST_CASE("An audio clock that never runs gives way to the host clock", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 40'000));
  rig.session.handle(ring_frame(1, 80'000));
  rig.tick();  // priming: the first frame leaves, the clock does not start
  auto lost = [&] { return std::ranges::count(rig.stages.log, "audio lost 0 40000"); };
  // Before the timeout, nothing: a slow audio start is normal.
  rig.screen.now_us += 1'000'000;
  rig.tick();
  CHECK(lost() == 0);
  rig.screen.now_us += 1'000'000;
  rig.tick();
  CHECK(lost() == 0);  // the timeout runs from the first observation
  rig.screen.now_us += 1'000'000;
  rig.tick();
  CHECK(lost() == 1);
  CHECK(rig.session.refusals().size() == 1);  // the notice is visible, not fatal
  CHECK_FALSE(rig.session.finished());
}

TEST_CASE("A frame that waits for a sound no longer coming leaves at once, without a message",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 40'000));
  rig.session.handle(ring_frame(1, 80'000));
  rig.tick();
  rig.stages.exhausted = true;
  rig.tick();
  rig.tick();
  CHECK(std::ranges::count(rig.stages.log, "audio lost 0 40000") == 1);
  CHECK(rig.session.refusals().empty());
}

TEST_CASE("A running clock or a pause is not an audio loss", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 40'000));
  rig.session.handle(ring_frame(1, 80'000));
  rig.tick();
  for (int i = 0; i < 10; ++i) {
    rig.screen.now_us += 1'000'000;
    rig.run_clock(40'000);
    rig.tick();
  }
  CHECK(std::ranges::count_if(rig.stages.log,
                              [](const std::string& l) { return l.starts_with("audio lost"); }) == 0);
}

TEST_CASE("Frames overtaken by the clock are skipped and their slots returned", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  for (std::uint32_t i = 1; i <= 4; ++i) rig.session.handle(ring_frame(i, i * 41'708));
  rig.run_clock(3 * 41'708 + 1000);  // the clock is already on the fourth frame
  rig.tick();
  CHECK(rig.shown_pts() == 3 * 41'708);
  CHECK(rig.session.stats().dropped == 2);
  // Returned: the two skipped (1, 2), then the one being replaced (0).
  REQUIRE(rig.stages.freed.size() == 3);
  CHECK(rig.stages.freed[0].slot == 1);
  CHECK(rig.stages.freed[1].slot == 2);
  CHECK(rig.stages.freed[2].slot == 0);
}

// The clock itself, and the sound, decide (core/timestamp_jump.h): the session says where the frames are.
TEST_CASE("A frame far ahead of the one on screen is asked about, and nothing else is", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  const auto asked = [&] {
    std::vector<std::string> jumps = rig.stages.log;
    std::erase_if(jumps, [](const std::string& line) { return !line.starts_with("jump "); });
    return jumps;
  };
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.run_clock(20'000);
  SECTION("a held image of a variable rate file, up to ten seconds") {
    rig.session.handle(ring_frame(1, 9'000'000));
    rig.tick();
    CHECK(asked().empty());
  }
  SECTION("timestamps that go back") {
    rig.session.handle(ring_frame(1, 30'000'000));
    rig.run_clock(30'000'000);
    rig.tick();
    rig.stages.log.clear();
    rig.session.handle(ring_frame(2, 40'000));
    rig.tick();
    CHECK(asked().empty());
  }
  SECTION("a frame not written yet") {
    rig.session.handle(ring_frame(1, 30'000'000));
    rig.screen.unwritten = {1};
    rig.tick();
    CHECK(asked().empty());
    rig.screen.write(1);
    rig.tick();
    CHECK(asked().size() == 1);
  }
  SECTION("a pause") {
    rig.session.handle(ring_frame(1, 30'000'000));
    rig.session.command(cmd::Pause{});
    rig.tick();
    CHECK(asked().empty());
  }
  SECTION("a jump: the frame shows in the round where the clock follows") {
    rig.session.handle(ring_frame(1, 30'000'000));
    rig.tick();
    CHECK(asked() == std::vector<std::string>{"jump 0 41667 30000000"});
    CHECK(rig.shown_pts() == 0);
    rig.stages.follow_jumps = true;
    rig.run_clock(30'000'000);
    rig.tick();
    CHECK(rig.shown_pts() == 30'000'000);
  }
}

TEST_CASE("A frame not yet written is neither shown nor returned: the screen keeps its own",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.run_clock(0);
  rig.screen.unwritten = {1, 2};
  rig.session.handle(ring_frame(1, 41'708));
  rig.session.handle(ring_frame(2, 83'417));
  rig.session.handle(ring_frame(3, 125'125));
  rig.run_clock(130'000);  // all three are due; 3 is written, but behind 1
  const std::size_t presented = rig.screen.shown.size();
  rig.tick();
  CHECK(rig.screen.shown.size() == presented);  // nothing new to present
  CHECK(rig.stages.freed.empty());
  // 1 written: it alone leaves, 2 still stops it.
  rig.screen.write(1);
  rig.tick();
  CHECK(rig.shown_pts() == 41'708);
  REQUIRE(rig.stages.freed.size() == 1);
  CHECK(rig.stages.freed[0].slot == 0);
  // All written: the most recent is shown, 2 skipped.
  rig.screen.write(2);
  rig.tick();
  CHECK(rig.shown_pts() == 125'125);
  CHECK(rig.session.stats().dropped == 1);
}

TEST_CASE("A render setting recomposes the held frame, even if nothing else moved", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.run_clock(0);
  rig.tick();
  const std::size_t presented = rig.screen.shown.size();
  rig.tick();
  CHECK(rig.screen.shown.size() == presented);  // on-demand presentation: nothing new
  rig.session.request_present();
  rig.tick();
  CHECK(rig.screen.shown.size() == presented + 1);
  rig.tick();
  CHECK(rig.screen.shown.size() == presented + 1);  // only once
}

TEST_CASE("Frame delay: from submission to the write seen by main", "[app][session]") {
  kirari::app::play::FrenchUi french;
  FrameLatency latency;
  Rig rig(SessionConfig{.latency = &latency});
  rig.screen.now_us = 1'000'000;
  rig.screen.unwritten = {0};
  RingFrame first = ring_frame(0, 40'000);
  first.submitted_us = 1'000'000;
  rig.session.handle(first);
  rig.tick();
  CHECK(latency.us() == 0);  // not written yet
  rig.screen.now_us = 1'030'000;
  rig.screen.write(0);
  rig.tick();
  CHECK(latency.us() == 30'000);
  // Without a submission instant: nothing to measure.
  rig.session.handle(ring_frame(1, 81'708));
  rig.tick();
  CHECK(latency.us() == 30'000);
  // Seek: a frame from the past epoch, returned, is no longer measured, even if written later.
  rig.screen.unwritten = {2};
  RingFrame stale = ring_frame(2, 123'417);
  stale.submitted_us = rig.screen.now_us;
  rig.session.handle(stale);
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  rig.screen.now_us += 500'000;
  rig.screen.write(2);
  rig.tick();
  CHECK(latency.us() == 30'000);
}

TEST_CASE("Priming: the first frame waits to be written, the clock too", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.screen.unwritten = {0};
  rig.session.handle(ring_frame(0, 40'000));
  rig.tick();
  CHECK_FALSE(rig.screen.shown.back().frame);
  CHECK(rig.stages.log.empty());
  rig.screen.write(0);
  rig.tick();
  CHECK(rig.shown_pts() == 40'000);
  CHECK(rig.stages.log == std::vector<std::string>{"play 0 40000"});
}

TEST_CASE("Seek: a frame not yet written is returned once written, never before", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.screen.unwritten = {1, 2};
  rig.session.handle(ring_frame(1, 1'041'000));
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  rig.session.handle(ring_frame(2, 1'083'000, 0));  // from before the seek, arrived after
  rig.tick();
  CHECK(rig.stages.freed.empty());
  CHECK(rig.screen.retired.empty());
  rig.screen.write(2);
  rig.tick();
  REQUIRE(rig.stages.freed.size() == 1);
  CHECK(rig.stages.freed[0].slot == 2);
  rig.screen.write(1);
  rig.tick();
  REQUIRE(rig.stages.freed.size() == 2);
  CHECK(rig.stages.freed[1].slot == 1);
  // On stopping, everything is returned, written or not.
  rig.screen.unwritten = {3};
  rig.session.handle(ring_frame(3, 5'000'000, 1));
  rig.session.end();
  CHECK(rig.stages.freed.size() == 4);
}

TEST_CASE("Seek: pause, Flush then Seek, and the past epoch's frames are returned", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.handle(ring_frame(1, 1'041'000));
  rig.stages.log.clear();

  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000});
  CHECK(rig.stages.log == std::vector<std::string>{"pause", "flush 1", "seek 6000000"});
  CHECK(rig.session.epoch() == 1);
  REQUIRE(rig.stages.freed.size() == 1);
  CHECK(rig.stages.freed[0].slot == 1);  // queued, from before the seek
  // A second press starts from the first one's target, not from the displayed frame.
  rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000});
  CHECK(rig.stages.log.back() == "seek 11000000");

  // A late frame from epoch 0 arrives: returned without being shown.
  rig.session.handle(ring_frame(2, 1'083'000, 0));
  CHECK(rig.session.stats().stale == 2);
  rig.tick();
  CHECK(rig.shown_pts() == 1'000'000);  // the old frame stays until the new one

  rig.session.handle(ring_frame(3, 11'000'000, 2));
  rig.tick();
  CHECK(rig.shown_pts() == 11'000'000);
  CHECK(rig.stages.log.back() == "play 2 11000000");
}

// The log places a fault against the last thing the user did.
TEST_CASE("Log: a relative seek is written once per burst, the full screen at each change",
          "[app][session]") {
  const test::CapturedLog log;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  // The held → key: the presses, then the exact stop its release asks for.
  for (int press = 0; press < 3; ++press) rig.session.command(cmd::SeekRelative{.delta_us = 5'000'000});
  rig.session.command(cmd::SeekRelative{.delta_us = 0, .exact = true});
  rig.session.command(cmd::SeekRelative{.delta_us = -5'000'000});
  rig.session.toggle_fullscreen();
  rig.session.toggle_fullscreen();
  const std::vector<std::string> expected{"action: seek +5 s", "action: seek -5 s", "action: full screen on",
                                          "action: full screen off"};
  std::vector<std::string> actions = log.lines;
  std::erase_if(actions, [](const std::string& line) { return !line.starts_with("action: "); });
  CHECK(actions == expected);
}

TEST_CASE("Frame by frame: pause, then an exact seek of one source frame", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.stages.log.clear();

  rig.session.command(cmd::StepFrame{.direction = 1});
  // The middle of the next frame.
  CHECK(rig.stages.log == std::vector<std::string>{"pause", "pause", "flush 1", "seek 1062500"});
  CHECK(rig.session.paused());
  // The repeated key starts from the target, and going back steps down one frame.
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.back() == "seek 1104167");
  rig.session.command(cmd::StepFrame{.direction = -1});
  CHECK(rig.stages.log.back() == "seek 1062500");
}

TEST_CASE("Frame by frame: forward, the next frame of the queue without seek (P3.42)", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::Pause{});
  RingFrame between = ring_frame(1, 1'020'833);  // an interpolated frame (t = 1/2), passed
  between.t_num = 1;
  between.t_den = 2;
  rig.session.handle(between);
  rig.session.handle(ring_frame(2, 1'041'667));
  rig.stages.log.clear();
  rig.session.command(cmd::StepFrame{.direction = 1});
  CHECK(rig.stages.log.empty());  // neither flush nor seek
  rig.tick();
  CHECK(rig.shown_pts() == 1'041'667);
}

TEST_CASE("Seek: a refused Flush does not prevent the Seek, and the whole is replayed until it passes",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.stages.log.clear();

  rig.stages.refuse_flushes = 1;
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  // The source that received its Flush waits for the Seek: it goes despite another box's refusal.
  CHECK(rig.stages.log == std::vector<std::string>{"pause", "flush 1 refused", "seek 5000000"});
  CHECK(rig.session.refusals().size() == 1);

  // The next round, after the timeout, replays Flush then Seek at a new epoch.
  rig.stages.log.clear();
  rig.screen.now_us += 100'000;
  rig.tick();
  CHECK(rig.stages.log == std::vector<std::string>{"pause", "flush 2", "seek 5000000"});
  CHECK(rig.session.epoch() == 2);
  CHECK(rig.session.refusals().size() == 1);  // a single notice, not one per attempt

  // Once successful, it is no longer replayed.
  rig.stages.log.clear();
  rig.screen.now_us += 100'000;
  rig.tick();
  CHECK(rig.stages.log.empty());
}

TEST_CASE("A seek is bounded to the file", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 10'000'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.tick();
  rig.session.command(cmd::SeekRelative{.delta_us = -5'000'000});
  CHECK(rig.stages.log.back() == "seek 0");
  rig.session.command(cmd::Seek{.target_us = 99'000'000});
  CHECK(rig.stages.log.back() == "seek 10000000");
}

TEST_CASE("Pause: the clock stops, resuming restarts from the shown frame", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.session.command(cmd::TogglePause{});
  CHECK(rig.session.paused());
  CHECK(rig.stages.log.back() == "pause");
  rig.session.command(cmd::TogglePause{});
  CHECK_FALSE(rig.session.paused());
  CHECK(rig.stages.log.back() == "play 0 0");
}

TEST_CASE("Seek while paused: the new frame shows, the clock stays stopped", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.session.command(cmd::Pause{});
  rig.session.command(cmd::Seek{.target_us = 2'000'000});
  rig.session.handle(ring_frame(1, 2'000'000, 1));
  rig.stages.log.clear();
  rig.tick();
  CHECK(rig.shown_pts() == 2'000'000);
  CHECK(rig.stages.log.empty());  // no Play
}

TEST_CASE("Subtitles: one request per frame, the frame of the same pts is drawn", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 0));
  rig.session.handle(ring_frame(1, 41'000));
  REQUIRE(rig.stages.requests.size() == 2);
  CHECK(rig.stages.requests[1].pts_us == 41'000);
  CHECK(rig.stages.requests[1].target.width == 1920);
  CHECK(rig.stages.requests[1].target.video_height == 1080);

  // Subtitles that differ from one frame to the next: two identical answers make only one.
  const auto drawn = [](std::int64_t pts_us) {
    auto atlas = std::make_shared<subs::SubtitleAtlas>();
    atlas->generation = static_cast<std::uint64_t>(pts_us);
    return subs::SubtitleFrame{.pts_us = pts_us, .atlas = std::move(atlas), .rects = {subs::SubtitleRect{}}};
  };
  rig.session.handle(drawn(0));
  rig.session.handle(drawn(41'000));
  rig.tick();
  CHECK(rig.screen.shown.back().subtitles_pts == 0);
  rig.run_clock(41'000);
  rig.tick();
  CHECK(rig.screen.shown.back().subtitles_pts == 41'000);
}

TEST_CASE("Subtitles: each vsync of the shown frame has its subtitles, ring full ahead", "[app][session]") {
  kirari::app::play::FrenchUi french;
  // The flicker: frame 0 on screen, three frames ahead in the ring; their answers chased away 0's, which lost
  // its subtitles until the next frame.
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  for (std::uint32_t slot = 0; slot < 4; ++slot) rig.session.handle(ring_frame(slot, slot * 41'000));
  REQUIRE(rig.stages.requests.size() == kMaxSubtitleRequests);
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0});
  rig.tick();  // priming: 0 on screen
  CHECK(rig.screen.shown.back().subtitles_pts == 0);
  for (const auto& request : rig.stages.requests) {
    if (request.pts_us == 0) continue;
    rig.session.handle(subs::SubtitleFrame{.pts_us = request.pts_us});
    for (int vsync = 0; vsync < 7; ++vsync) {  // 24 fps on a 165 Hz screen
      rig.tick();
      CHECK(rig.shown_pts() == 0);
      CHECK(rig.screen.shown.back().subtitles_pts == 0);
    }
  }
  CHECK(rig.session.stats().subtitle_gaps == 0);
}

namespace {
struct PeriodSource final : StatsSource {
  std::vector<OsdLine> rife() const override { return {}; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::int64_t source_period_us() const override { return 41'708; }
};
}  // namespace

TEST_CASE("Subtitles: a frame held for 3 s, the requests follow the source grid", "[app][session]") {
  kirari::app::play::FrenchUi french;
  PeriodSource source;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080, .extra = &source});
  rig.session.handle(ring_frame(0, 0));
  rig.run_clock(0);
  rig.tick();
  std::size_t answered = 0;
  while (rig.screen.now_us < 3'000'000) {
    rig.screen.now_us += 16'667;  // a vsync without a presentation: nothing changes on screen
    rig.tick();
    for (; answered < rig.stages.requests.size(); ++answered)
      rig.session.handle(subs::SubtitleFrame{.pts_us = rig.stages.requests[answered].pts_us});
  }
  REQUIRE(rig.stages.requests.size() >= 70);
  for (std::size_t i = 1; i < rig.stages.requests.size(); ++i) {
    INFO("request " << i);
    CHECK(rig.stages.requests[i].pts_us - rig.stages.requests[i - 1].pts_us == 41'708);
  }
}

TEST_CASE("Subtitles: a line that starts between two frames appears at its instant", "[app][session]") {
  kirari::app::play::FrenchUi french;
  // 24 fps on a 165 Hz screen, without interpolation: the line starts at 60 ms, between the 41 ms frame and
  // the 83 ms frame. Aligned on frames, it would appear with the 83 ms one, 23 ms too late.
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.screen.period_us = 6'061;
  for (std::uint32_t slot = 0; slot < 3; ++slot) rig.session.handle(ring_frame(slot, slot * 41'708));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .next_change_us = 60'000});
  rig.run_clock(0);
  rig.tick();
  // The exact instant is requested ahead, in addition to the frames.
  bool asked = false;
  for (const subs::RenderRequest& request : rig.stages.requests) asked |= request.pts_us == 60'000;
  REQUIRE(asked);
  auto atlas = std::make_shared<subs::SubtitleAtlas>();
  atlas->generation = 7;
  rig.session.handle(
      subs::SubtitleFrame{.pts_us = 60'000, .atlas = std::move(atlas), .rects = {subs::SubtitleRect{}}});
  // The fake screen moves forward one period at each presentation: the frame carrying the line is followed.
  std::int64_t with_line = -1;
  while (rig.screen.now_us < 83'000 && with_line < 0) {
    const bool early = rig.screen.now_us < 50'000;
    rig.screen.now_us += 1'000;
    rig.tick();
    if (!rig.screen.shown.empty() && rig.screen.shown.back().subtitles_pts == 60'000) {
      CHECK_FALSE(early);  // never before its instant
      with_line = rig.shown_pts();
    }
  }
  CHECK(with_line == 41'708);  // on the 41 ms frame, not with the 83 ms one
}

TEST_CASE("Subtitles: a line announced by every frame ahead is requested once", "[app][session]") {
  // The answers of the five frames before the line all announce it.
  constexpr std::int64_t kLine = 230'000;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  const auto requested = [&] {
    return std::ranges::count(rig.stages.requests, kLine, &subs::RenderRequest::pts_us);
  };
  rig.session.handle(ring_frame(0, 0));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .next_change_us = kLine});
  rig.run_clock(0);
  rig.tick();
  REQUIRE(requested() == 1);
  rig.session.handle(subs::SubtitleFrame{.pts_us = kLine});
  for (std::uint32_t slot = 1; slot <= 5; ++slot) {
    rig.session.handle(ring_frame(slot, slot * 41'708));
    rig.session.handle(subs::SubtitleFrame{.pts_us = slot * 41'708, .next_change_us = kLine});
    rig.tick();
  }
  CHECK(requested() == 1);
  // At another size, the answer for that instant is out of date with the others.
  rig.session.set_viewer_subtitles({.scale = 1.5F});
  rig.session.handle(subs::SubtitleFrame{.pts_us = rig.session.view().position_us, .next_change_us = kLine});
  rig.tick();
  CHECK(requested() == 2);
}

TEST_CASE("Subtitles: a line whose request is refused is requested again", "[app][session]") {
  constexpr std::int64_t kLine = 60'000;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 0));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .next_change_us = kLine});
  rig.run_clock(0);
  rig.stages.refuse_subtitles = 1;
  rig.tick();
  REQUIRE(std::ranges::count(rig.stages.requests, kLine, &subs::RenderRequest::pts_us) == 0);
  rig.tick();
  CHECK(std::ranges::count(rig.stages.requests, kLine, &subs::RenderRequest::pts_us) == 1);
}

TEST_CASE("VRR: a held frame is re-presented under the display's floor, not without a floor",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  const auto presented = [](std::int64_t floor_us) {
    Rig rig(SessionConfig{.vrr_floor_us = floor_us});
    rig.session.handle(ring_frame(0, 0));
    rig.session.handle(ring_frame(1, 83'000));
    rig.run_clock(0);
    rig.tick();
    while (rig.screen.now_us < 55'000) {
      rig.screen.now_us += 1'000;
      rig.tick();
    }
    return rig.screen.shown.size();
  };
  CHECK(presented(0) == 1);
  CHECK(presented(18'939) >= 2);  // the fake screen moves forward 16.7 ms per presentation
  // Below the floor, the next one due but not yet written: the held frame is not presented again.
  Rig rig(SessionConfig{.vrr_floor_us = 18'939});
  rig.screen.period_us = 6'061;
  rig.session.handle(ring_frame(0, 0));
  rig.session.handle(ring_frame(1, 7'000));
  rig.screen.unwritten = {1};
  rig.run_clock(0);
  rig.tick();
  const std::size_t presents = rig.screen.shown.size();
  for (; rig.screen.now_us < 14'000; rig.screen.now_us += 500) rig.tick();
  CHECK(rig.screen.shown.size() == presents);
  rig.screen.write(1);
  rig.tick();
  CHECK(rig.shown_pts() == 7'000);
}

TEST_CASE("Presentation on demand: nothing changes, nothing is recomposed", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();  // priming: 0 on screen
  const std::size_t presents = rig.screen.shown.size();
  rig.tick();
  rig.tick();
  CHECK(rig.screen.shown.size() == presents);  // same frame, same OSD: the screen keeps it
  rig.screen.now_us += 300'000;                // the OSD is read again, its text has not changed
  rig.tick();
  CHECK(rig.screen.shown.size() == presents);
  rig.session.handle(ring_frame(1, 41'000));
  rig.run_clock(41'000);
  rig.tick();  // new frame: presented
  CHECK(rig.screen.shown.size() == presents + 1);
  CHECK(rig.shown_pts() == 41'000);
}

TEST_CASE("Fixed cadence: the frame is re-presented at each display period", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.display_period_us = 6'000});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();  // priming: 0 on screen
  const std::size_t presents = rig.screen.shown.size();
  rig.screen.now_us += 6'000;
  rig.tick();
  CHECK(rig.screen.shown.size() == presents);  // on demand: nothing new, nothing presented
  rig.session.set_steady_cadence(true);
  rig.tick();
  CHECK(rig.screen.shown.size() == presents + 1);  // the period has passed: same frame, presented again
  rig.screen.now_us += 2'000;
  rig.tick();
  CHECK(rig.screen.shown.size() == presents + 1);  // not before the next period
  rig.screen.now_us += 3'600;
  rig.tick();
  CHECK(rig.screen.shown.size() == presents + 2);  // within half a millisecond
  CHECK(rig.shown_pts() == 0);
}

// Lines of the chain, as the statistics receive them.
const OsdLine kSpan{.fields = {{"Agrandissement", "SPAN ×2"}}};
const OsdLine kPairs{.fields = {{"Paires", "3"}}, .detail = true};

TEST_CASE("Statistics hidden by default; refusals only go to the statistics", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.chain = {.upscaling = {kSpan}}});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  CHECK(rig.screen.shown.back().osd.empty());
  CHECK_FALSE(rig.session.view().stats);
  rig.screen.now_us += kOverlayHoldUs;  // held frame: the OSD presents on its own (overlay_hold.h)
  rig.session.command(cmd::ToggleOsd{});
  rig.tick();
  REQUIRE_FALSE(rig.screen.shown.back().osd.empty());
  CHECK(rig.screen.shown.back().osd[1] == kSpan);  // after the position
  rig.session.command(cmd::ToggleOsd{});
  rig.session.handle(StageRefusal{.stage = "audio", .refusal = {RefusalCode::AudioDecodeFailed, "paquet"}});
  rig.screen.now_us += 300'000;
  rig.tick();
  CHECK(rig.screen.shown.back().osd.empty());  // not burnt into the frame
  rig.session.command(cmd::ToggleOsd{});
  rig.screen.now_us += 300'000;
  rig.tick();
  REQUIRE_FALSE(rig.screen.shown.back().osd.empty());
  CHECK(rig.screen.shown.back().osd.back() ==
        OsdLine{.fields = {{"", "audio: AudioDecodeFailed paquet"}}, .detail = true});
}

// The digits cannot be read faster, and each new text costs a libass render and an upload.
TEST_CASE("C24-08: statistics that change on every frame are renewed every 250 ms", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.set_stats(StatsSettings{.all = true});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  REQUIRE_FALSE(rig.screen.shown.back().osd.empty());  // the first text: at once
  std::vector<OsdLine> text = rig.screen.shown.back().osd;
  std::int64_t renewed_at_us = rig.screen.now_us;
  int renewed = 0;
  for (int i = 1; i <= 60; ++i) {
    // The position changes with each frame, and so does a refusal of each.
    const std::int64_t media_us = i * 16'667;
    rig.session.handle(ring_frame(static_cast<std::uint32_t>(i % 8), media_us));
    rig.session.handle(
        StageRefusal{.stage = "audio", .refusal = {RefusalCode::AudioDecodeFailed, std::to_string(i)}});
    rig.screen.now_us += 16'667;
    rig.run_clock(media_us);
    const std::int64_t now_us = rig.screen.now_us;
    rig.tick();
    if (rig.screen.shown.back().osd == text) continue;
    text = rig.screen.shown.back().osd;
    CHECK(now_us - renewed_at_us >= 230'000);
    renewed_at_us = now_us;
    ++renewed;
  }
  CHECK(renewed >= 3);
}

TEST_CASE("Measurements show one by one, in the OSD's order", "[app][session]") {
  kirari::app::play::FrenchUi french;
  struct Extra final : StatsSource {
    std::vector<OsdLine> rife() const override { return {kPairs}; }
    std::optional<std::string> memory() override { return std::nullopt; }
  } extra;
  Rig rig(SessionConfig{.file = "e01.mkv",
                        .chain = {.upscaling = {kSpan}, .interpolation = "RIFE ×2"},
                        .tracks = {OsdLine{.fields = {{"Audio", "aac"}}}},
                        .output = "sortie HDR10",
                        .extra = &extra});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  CHECK(rig.screen.shown.back().osd.empty());
  rig.screen.now_us += kOverlayHoldUs;  // held frame: the OSD presents on its own (overlay_hold.h)
  rig.session.set_stats(StatsSettings{.rife = true, .output = true});
  rig.tick();
  REQUIRE(rig.screen.shown.back().osd.size() == 3);
  CHECK(rig.screen.shown.back().osd[0] == OsdLine{.fields = {{"Interpolation", "RIFE ×2"}}});
  CHECK(rig.screen.shown.back().osd[1] == kPairs);
  CHECK(rig.screen.shown.back().osd[2] == OsdLine{.fields = {{"Affichage", "sortie HDR10"}}});
  rig.session.set_stats(StatsSettings{.all = true});
  rig.session.set_tracks({OsdLine{.fields = {{"Audio", "flac"}}}});
  rig.tick();
  const auto& all = rig.screen.shown.back().osd;
  // File, position, track, upscaling, interpolation and its pairs, display and its two lines (no memory).
  REQUIRE(all.size() == 9);
  CHECK(all[0] == OsdLine{.fields = {{"Fichier", "e01.mkv"}}});
  CHECK(all[1].detail);
  CHECK(all[2] == OsdLine{.fields = {{"Audio", "flac"}}});
  CHECK(all[3] == kSpan);
  CHECK(all[5] == kPairs);
  CHECK(all[6] == OsdLine{.fields = {{"Affichage", "sortie HDR10"}}});
  CHECK(all[7].fields[0].label == "Images par seconde");
}

TEST_CASE("The subtitle size goes into the requests, the frame on screen is requested again",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 0));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0});  // answer: nothing to draw
  rig.tick();
  REQUIRE_FALSE(rig.stages.requests.empty());
  CHECK(rig.stages.requests.back().target.font_scale == 1.0F);
  const std::size_t before = rig.stages.requests.size();
  rig.session.set_viewer_subtitles({.scale = 1.5F});
  REQUIRE(rig.stages.requests.size() == before + 1);
  CHECK(rig.stages.requests.back().pts_us == 0);
  CHECK(rig.stages.requests.back().target.font_scale == 1.5F);
}

TEST_CASE("Priming: the first frame waits for its subtitles, at most 100 ms", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  CHECK_FALSE(rig.screen.shown.back().frame);  // not yet: its subtitles request is in flight
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0});
  rig.tick();
  REQUIRE(rig.screen.shown.back().frame);
  CHECK(rig.shown_pts() == 0);

  // Without an answer, it goes anyway after 100 ms.
  Rig late(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  late.session.handle(ring_frame(0, 0));
  late.tick();
  CHECK_FALSE(late.screen.shown.back().frame);
  late.screen.now_us += 150'000;
  late.tick();
  REQUIRE(late.screen.shown.back().frame);
}

TEST_CASE("Volume and audio delay go to the audio thread", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.command(cmd::SetVolume{.gain = 0.5F});
  rig.session.command(cmd::SetAudioDelay{.delay_us = -40'000});
  REQUIRE(rig.stages.log.size() == 2);
  CHECK(rig.stages.log[0] == "volume 0.50");
  CHECK(rig.stages.log[1] == "audio delay -40000");
}

TEST_CASE("A sound setting refused by a full audio box is sent again", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.stages.refuse_audio = 2;
  rig.session.command(cmd::SetVolume{.gain = 0.5F});
  rig.session.command(cmd::SetAudioDelay{.delay_us = -40'000});
  CHECK(rig.stages.log.empty());
  rig.tick();
  REQUIRE(rig.stages.log.size() == 2);
  CHECK(rig.stages.log[0] == "volume 0.50");
  CHECK(rig.stages.log[1] == "audio delay -40000");
  rig.tick();  // passed: not sent twice
  CHECK(rig.stages.log.size() == 2);
}

TEST_CASE("The bar shows the target of a running seek, then the frame", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 100'000'000});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  CHECK(rig.session.view().position_us == 0);
  CHECK(rig.session.view().duration_us == 100'000'000);
  rig.session.command(cmd::Seek{.target_us = 30'000'000});
  CHECK(rig.session.view().position_us == 30'000'000);  // even before the first frame
  rig.session.handle(ring_frame(1, 29'980'000, 1));
  rig.tick();
  CHECK(rig.session.view().position_us == 29'980'000);
}

TEST_CASE("End of stream: playback ends when nothing more arrives", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.session.handle(StreamEnded{.epoch = 0});
  rig.tick();
  CHECK_FALSE(rig.session.finished());
  rig.screen.now_us += 2'000'000;
  rig.tick();
  CHECK(rig.session.finished());
  rig.session.end();
  CHECK(rig.stages.quit_called);
  CHECK(rig.stages.freed.size() == 1);
}

TEST_CASE("Playback duration and deferred full screen", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.stop_after_us = 1'000'000, .fullscreen_after_us = 500'000});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  rig.screen.now_us += 600'000;
  rig.tick();
  CHECK(rig.screen.is_fullscreen);
  CHECK_FALSE(rig.session.finished());
  rig.screen.now_us += 600'000;
  rig.tick();
  CHECK(rig.session.finished());
  CHECK(rig.session.quit_asked());  // a request to quit: no next episode
}

TEST_CASE("The OSD states the time per frame and the skipped frames", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.stats = {.all = true}});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();
  const auto& osd = rig.screen.shown.back().osd;
  REQUIRE(osd.size() == 4);
  CHECK(osd[0].fields[0].value.starts_with("00:00:00.000"));
  CHECK_FALSE(osd[0].detail);  // no file name above it
  CHECK(osd[1] == OsdLine{.fields = {{"Affichage", ""}}});
  // Without a known output period, neither target nor miss.
  CHECK(osd[2] == OsdLine{.fields = {{"Images par seconde", "0,0 FPS"}, {"Manquées", "0"}, {"Sautées", "0"}},
                          .detail = true});
  CHECK(osd[3].fields.back() == OsdField{"Retard (p95)", "0,0 ms"});
}

TEST_CASE("Smoothness: missed frames are read in the pts gap", "[app][session]") {
  kirari::app::play::FrenchUi french;
  FrameStats stats;
  stats.paced(0, 0, 40'000);
  stats.paced(40'000, 1'000, 40'000);
  stats.paced(120'000, 0, 40'000);  // 80,000 never appeared
  CHECK(stats.missing == 1);
  stats.paced(150'000, 0, 40'000);  // earlier than planned: nothing is missing
  CHECK(stats.missing == 1);
  stats.restart_pacing();
  stats.paced(1'000'000, 0, 40'000);  // after a seek: the gap is not a miss
  CHECK(stats.missing == 1);
  stats.paced(1'070'000, 0, 40'000);  // 1.75 periods: one missed
  CHECK(stats.missing == 2);
  stats.paced(1'100'000, -3'000, 0);  // unknown period: nothing counted; being early is not being late
  CHECK(stats.missing == 2);
  CHECK(stats.lag.percentile(100) == 1'000);
  CHECK(stats.lag.latest() == 0);
  // A cut or a held drawing, left without interpolation on purpose: counted separately.
  stats.paced(1'180'000, 0, 40'000, true);
  CHECK(stats.missing == 2);
  CHECK(stats.uninterpolated == 1);
}

TEST_CASE("Smoothness: new frames per second, read again every second", "[app][session]") {
  kirari::app::play::FrenchUi french;
  FrameStats stats;
  for (int k = 0; k <= 60; ++k) stats.presented(100, 1'000'000 + std::int64_t{k} * 16'667, true);
  CHECK(format_fps(stats.shown_fps) == "60,0");
  for (int k = 61; k <= 120; ++k) stats.presented(100, 1'000'000 + std::int64_t{k} * 16'667, k % 2 == 0);
  CHECK(format_fps(stats.shown_fps) == "30,0");  // one presentation in two is a redraw
}

TEST_CASE("Smoothness: a pause or a seek counts neither in the fps nor in the cadence", "[app][session]") {
  kirari::app::play::FrenchUi french;
  constexpr std::int64_t kPeriod = 16'667;
  FrameStats stats;
  std::int64_t now = 1'000'000;
  for (int k = 0; k <= 60; ++k, now += kPeriod) stats.presented(100, now, true);
  CHECK(format_fps(stats.shown_fps) == "60,0");
  // Ten seconds of pause, the interface redrawn: neither fps at zero, nor a ten-second gap.
  stats.hold(true);
  for (int k = 0; k < 600; ++k, now += kPeriod) stats.presented(100, now, false);
  CHECK(format_fps(stats.shown_fps) == "60,0");
  stats.hold(false);
  for (int k = 0; k <= 60; ++k, now += kPeriod) stats.presented(100, now, true);
  CHECK(format_fps(stats.shown_fps) == "60,0");
  CHECK(stats.all_interval.percentile(100) == kPeriod);
  // A seek: waiting for the first frame (two seconds) is not a frame rate gap.
  stats.restart_pacing();
  now += 2'000'000;
  for (int k = 0; k <= 60; ++k, now += kPeriod) stats.presented(100, now, true);
  CHECK(format_fps(stats.shown_fps) == "60,0");
  CHECK(stats.all_interval.percentile(100) == kPeriod);
}

TEST_CASE("Smoothness: a drawing held on purpose counts its instants, a late frame does not",
          "[app][session]") {
  kirari::app::play::FrenchUi french;
  constexpr std::int64_t kPeriod = 16'667;
  // A new frame every three instants (a held drawing, Same outputs skipped): the screen holds the other two,
  // smoothness stays at 60.
  FrameStats held;
  for (int k = 0; k <= 180; k += 3) {
    const std::int64_t at = std::int64_t{k} * kPeriod;
    held.presented(100, 1'000'000 + at, true);
    held.paced(at, 0, kPeriod, k > 0);
  }
  CHECK(held.uninterpolated == 2 * 60);
  CHECK(held.shown_fps > 57.0);
  CHECK(held.shown_fps < 63.0);
  // The same gaps that the GPU could not fill: 20 frames per second, and misses.
  FrameStats late;
  for (int k = 0; k <= 180; k += 3) {
    const std::int64_t at = std::int64_t{k} * kPeriod;
    late.presented(100, 1'000'000 + at, true);
    late.paced(at, 0, kPeriod);
  }
  CHECK(late.missing == 2 * 60);
  CHECK(format_fps(late.shown_fps) == "20,0");
  // Fast mode: a held drawing planned with a single gap of three periods covers three instants.
  FrameStats planned;
  for (int k = 0; k <= 180; k += 3) {
    const std::int64_t at = std::int64_t{k} * kPeriod;
    planned.presented(100, 1'000'000 + at, true);
    planned.paced(at, 0, kPeriod, k > 0, k > 0 ? 3 * kPeriod : 0);
  }
  CHECK(planned.missing == 0);
  CHECK(planned.shown_fps > 57.0);
}

TEST_CASE("Smoothness: the frame that catches up a hiccup does not push the counter beyond the display",
          "[app][session]") {
  // Log of a real playback (165 Hz): 165, then 20 during a hitch, then 240 fps. The frame after the hitch,
  // held on purpose, brings the whole pts gap as held instants.
  constexpr std::int64_t kPeriod = 16'667;
  FrameStats stats;
  stats.presented(100, 1'000'000, true, kPeriod);
  stats.paced(0, 0, kPeriod);
  stats.presented(100, 1'500'000, true, kPeriod);
  stats.paced(1'500'000, 0, kPeriod, true);  // 89 instants held at once
  for (std::int64_t at = 1'500'000 + kPeriod; at <= 2'020'000; at += kPeriod) {
    stats.presented(100, at, true, kPeriod);
    stats.paced(at, 0, kPeriod);
  }
  CHECK(stats.shown_fps > 0.0);
  CHECK(stats.shown_fps <= 61.0);
}

TEST_CASE("Smoothness: whatever the frames, never more than the display's refresh rate", "[app][session]") {
  // 165 Hz, ten minutes of randomly drawn presentations: new or held frames, Fast mode or not, planned gaps,
  // pts gaps (hitches, cuts, forward seeks), skipped presentations.
  constexpr std::int64_t kPeriod = 6'061;
  std::mt19937 random(20261210);
  FrameStats stats;
  std::int64_t now = 1'000'000;
  std::int64_t pts = 0;
  double highest = 0.0;
  int windows = 0;
  for (int k = 0; k < 100'000; ++k) {
    now += kPeriod * std::uniform_int_distribution<std::int64_t>(1, 8)(random);
    const bool fresh = random() % 4 != 0;
    const double before = stats.shown_fps;
    stats.presented(100, now, fresh, kPeriod);
    if (stats.shown_fps != before) ++windows;
    highest = std::max(highest, stats.shown_fps);
    if (!fresh) continue;
    pts += random() % 50 == 0 ? std::uniform_int_distribution<std::int64_t>(50'000, 3'000'000)(random)
                              : kPeriod * std::uniform_int_distribution<std::int64_t>(1, 8)(random);
    const bool on_purpose = random() % 3 == 0;
    const std::int64_t gap =
        random() % 2 == 0 ? kPeriod * std::uniform_int_distribution<std::int64_t>(1, 8)(random) : 0;
    stats.paced(pts, 0, kPeriod, on_purpose, gap);
  }
  CHECK(windows > 300);
  CHECK(highest <= 1e6 / static_cast<double>(kPeriod) + 1.0);
}

TEST_CASE("Smoothness: 165 Hz held, in motion as on a held drawing, read as 165", "[app][session]") {
  constexpr std::int64_t kPeriod = 6'061;
  const auto read = [](int every, bool on_purpose) {
    FrameStats stats;
    for (int k = 0; k <= 3 * 165; k += every) {
      const std::int64_t at = std::int64_t{k} * kPeriod;
      stats.presented(100, 1'000'000 + at, true, kPeriod);
      stats.paced(at, 0, kPeriod, on_purpose && k > 0, k > 0 ? every * kPeriod : 0);
    }
    return stats.shown_fps;
  };
  CHECK(read(1, false) > 160.0);  // one interpolated frame per vsync
  CHECK(read(1, false) <= 166.0);
  CHECK(read(7, true) > 160.0);  // a held drawing planned over seven vsyncs
  CHECK(read(7, true) <= 166.0);
  CHECK(read(7, false) < 30.0);  // the same gaps, unintended: the real frame rate
}

// A chain whose output frame rate is set during the test.
struct OutputRate final : StatsSource {
  double fps = 24000.0 / 1001.0 * 2.5;  // 23.976 fps ×5/2: 59.94 fps
  std::vector<OsdLine> rife() const override { return {}; }
  std::optional<std::string> memory() override { return std::nullopt; }
  double output_fps() const override { return fps; }
};

TEST_CASE("Display sync: the speed follows the output cadence, 1 without resync", "[app][session]") {
  kirari::app::play::FrenchUi french;
  OutputRate rate;
  Rig rig(SessionConfig{.display_hz = 60.0, .display_sync = true, .extra = &rate});
  rig.tick();
  REQUIRE(rig.stages.speeds.size() == 1);
  CHECK(rig.stages.speeds[0] == Catch::Approx(1.001).epsilon(1e-9));
  CHECK(rig.session.speed() == rig.stages.speeds[0]);
  rig.tick();
  CHECK(rig.stages.speeds.size() == 1);  // unchanged: nothing asked again
  rate.fps = 24000.0 / 1001.0 * 3.0;     // faster than the screen: no alignment, audio leads
  rig.tick();
  REQUIRE(rig.stages.speeds.size() == 2);
  CHECK(rig.stages.speeds[1] == 1.0);
  rate.fps = 24000.0 / 1001.0 * 2.5;
  rig.session.set_display_sync(false);
  rig.tick();
  CHECK(rig.stages.speeds.size() == 2);  // cut: the speed stays 1
  // Audio box full: nothing changes, the speed is asked again at the next round.
  rig.session.set_display_sync(true);
  rig.stages.refuse_speed = true;
  rig.tick();
  CHECK(rig.session.speed() == 1.0);
  rig.stages.refuse_speed = false;
  rig.tick();
  CHECK(rig.session.speed() == Catch::Approx(1.001).epsilon(1e-9));
}

TEST_CASE("Display latency: the chosen frame is the one that falls at its appearance", "[app][session]") {
  kirari::app::play::FrenchUi french;
  // 60 Hz, 1 ms render, free queue: the frame appears 1 + 8.3 ms after it is chosen on average; frames are
  // therefore chosen up to 1 + 8.3 + 8.3 = 17.7 ms ahead of the clock. The first render alone does not count.
  Rig rig(SessionConfig{.display_period_us = 16'667});
  rig.session.handle(ring_frame(0, 0));
  rig.tick();  // priming: 0 on screen
  rig.session.handle(ring_frame(1, 1'000));
  rig.run_clock(0);
  rig.tick();
  CHECK(rig.shown_pts() == 1'000);
  rig.session.handle(ring_frame(2, 20'000));
  rig.run_clock(2'000);
  rig.tick();
  CHECK(rig.shown_pts() == 1'000);
  rig.run_clock(3'000);
  rig.tick();
  CHECK(rig.shown_pts() == 20'000);

  // Imposed latency: 30 ms, plus half a period.
  rig.session.set_video_latency(30'000);
  rig.session.handle(ring_frame(3, 55'000));
  rig.run_clock(16'000);
  rig.tick();
  CHECK(rig.shown_pts() == 20'000);
  rig.run_clock(17'000);
  rig.tick();
  CHECK(rig.shown_pts() == 55'000);
}

TEST_CASE("Display latency: full queue, the frame goes after the one already queued", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig(SessionConfig{.display_period_us = 16'667, .swapchain_depth = 2});
  rig.screen.acquire_us = 10'000;  // each acquisition waits for room (FIFO queue full)
  rig.session.handle(ring_frame(0, 0));
  rig.tick();  // amorce
  rig.session.set_steady_cadence(true);
  for (int vsync = 0; vsync < 8; ++vsync) {  // presented again at each period, wait included
    rig.screen.now_us += 16'667;
    rig.tick();
  }
  REQUIRE(rig.screen.shown.size() == 9);
  // One period in the queue, half a period until the vsync, half a period of aim: 33.3 ms.
  rig.session.handle(ring_frame(1, 33'000));
  rig.run_clock(0);
  rig.tick();
  CHECK(rig.shown_pts() == 33'000);
}

}  // namespace
}  // namespace kirari::app::play
