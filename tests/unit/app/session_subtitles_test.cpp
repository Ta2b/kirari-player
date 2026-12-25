// The subtitles of the frame on screen (session_subtitles.cpp): the output size and the player's bar go into
// the requests to subs, it asks for its own again when either changes or when a line is read late, and
// Ctrl+arrows jump to the neighbouring lines.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/player/links.h"
#include "app/play/player/wiring.h"
#include "app/play/session/pixel_shape.h"
#include "app/play/session/session.h"
#include "app/play/ui/controls.h"
#include "doubles.h"
#include "french_ui.h"
#include "subs/subs_messages.h"
#include "subs/subs_worker.h"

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
  explicit Rig(SessionConfig config) : session(std::move(config), stages, screen, clock) {}
  void tick(const UiFrame& ui = {}) { REQUIRE(session.tick(screen.now_us, ui)); }
  // A frame on screen, its subtitles answer received: the situation of a pause.
  void show_first() {
    session.handle(ring_frame(0, 0));
    session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0});
    tick();
    REQUIRE_FALSE(stages.requests.empty());
  }
};

}  // namespace

TEST_CASE("Dialogue raise: the share of the height the bar takes", "[app][session]") {
  CHECK(line_lift(0, 1080) == 0.0F);
  CHECK(line_lift(190, 0) == 0.0F);
  CHECK(line_lift(108, 1080) == Catch::Approx(0.1F));
  CHECK(line_lift(900, 1080) == subs::kMaxLineLift);  // never more than half
}

// Two full-screen drawings at 4K exceed the 4096 every card has: the subtitles were rendered at half size.
TEST_CASE("Subtitles: the atlas grows with what the card's textures allow", "[app][session]") {
  FrenchUi french;
  for (const auto& [card, side] :
       {std::pair{0, 4096}, std::pair{4096, 4096}, std::pair{6000, 6000}, std::pair{32768, 8192}}) {
    Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
    rig.screen.texture_side = card;
    rig.show_first();
    CHECK(rig.stages.requests.back().target.atlas_side == side);
  }
}

TEST_CASE("Subtitles: the window changes size, the frame on screen requests its own again (A24-20)",
          "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  CHECK(rig.stages.requests.back().target.width == 1920);
  const std::size_t before = rig.stages.requests.size();
  rig.tick();  // nothing changed: no further request
  CHECK(rig.stages.requests.size() == before);

  rig.screen.output = {2560, 1440};  // full screen, without a new frame (pause)
  rig.tick();
  REQUIRE(rig.stages.requests.size() == before + 1);
  CHECK(rig.stages.requests.back().pts_us == 0);
  CHECK(rig.stages.requests.back().target.width == 2560);
  CHECK(rig.stages.requests.back().target.height == 1440);
  rig.tick();  // a single request per change
  CHECK(rig.stages.requests.size() == before + 1);
}

TEST_CASE("Pixel shape: a video that goes from 4:3 to 16:9 at the same size is shown at its new shape",
          "[app][session]") {
  FrenchUi french;
  constexpr double kFull = 8.0 / 9.0, kWide = 32.0 / 27.0;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 720, .video_height = 480, .video_sar = kFull});
  const auto show = [&](std::uint32_t slot, std::int64_t pts_us, double shape) {
    RingFrame frame = ring_frame(slot, pts_us);
    frame.sample_aspect = shape;
    rig.session.handle(std::move(frame));
    rig.session.handle(subs::SubtitleFrame{.pts_us = pts_us, .epoch = 0});
    rig.clock.value = {.media_us = pts_us, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
    rig.tick();
    return rig.screen.shown.back().sample_aspect;
  };
  CHECK(show(0, 0, 10.0 / 11.0) == kFull);  // the same shape, written otherwise
  CHECK(rig.stages.requests.back().target.sample_aspect == kFull);
  CHECK(show(1, 41'708, kWide) == kWide);
  CHECK(rig.stages.requests.back().target.sample_aspect == kWide);
  CHECK(show(2, 83'417, 0.0) == kWide);  // nothing said, nothing changes
}

TEST_CASE("Pixel shape: the container's correction holds, an unknown one comes from the frames",
          "[app][session]") {
  PixelShape corrected(1.0);
  corrected.follow(32.0 / 27.0);
  CHECK(corrected.shown() == 1.0);
  PixelShape corrected_stream(1.0, 32.0 / 27.0);
  corrected_stream.follow(32.0 / 27.0);
  CHECK(corrected_stream.shown() == 1.0);
  PixelShape unknown(0.0);
  CHECK(unknown.shown() == 1.0);
  unknown.follow(32.0 / 27.0);
  CHECK(unknown.shown() == 32.0 / 27.0);
}

// A recording that goes from 4:3 to 16:9, resumed in its second part: no frame has the shape of the track.
TEST_CASE("Pixel shape: opened after the change, the frames are followed", "[app][session]") {
  constexpr double kFull = 16.0 / 15.0, kWide = 64.0 / 45.0;
  PixelShape resumed(kFull, kFull);
  CHECK(resumed.shown() == kFull);
  resumed.follow(kWide);
  CHECK(resumed.shown() == kWide);
  resumed.follow(12.0 / 11.0);  // back in the first part, its shape written otherwise
  CHECK(resumed.shown() == kFull);
  FrenchUi french;
  Rig rig(SessionConfig{
      .subtitles = true, .video_width = 720, .video_height = 576, .video_sar = kFull, .stream_sar = kFull});
  RingFrame frame = ring_frame(0, 0);
  frame.sample_aspect = kWide;
  rig.session.handle(std::move(frame));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0});
  rig.clock.value = {.media_us = 0, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
  rig.tick();
  CHECK(rig.screen.shown.back().sample_aspect == kWide);
  CHECK(rig.stages.requests.back().target.sample_aspect == kWide);
}

TEST_CASE("Subtitles: the bar appears, libass raises the dialogue; it leaves, they go back down (A24-19)",
          "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  CHECK(rig.stages.requests.back().target.line_lift == 0.0F);
  const std::size_t before = rig.stages.requests.size();

  const auto* drawn = reinterpret_cast<const ImDrawData*>(&rig.screen);  // never read by the double
  rig.tick(UiFrame{.draw = drawn, .changed = true, .bottom = 108});
  REQUIRE(rig.stages.requests.size() == before + 1);
  CHECK(rig.stages.requests.back().pts_us == 0);
  CHECK(rig.stages.requests.back().target.line_lift == Catch::Approx(0.1F));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 0, .epoch = 0, .line_lift = 0.1F});
  rig.tick(UiFrame{.draw = drawn, .changed = false, .bottom = 108});
  CHECK(rig.stages.requests.size() == before + 1);

  rig.tick();  // the bar has gone
  REQUIRE(rig.stages.requests.size() == before + 2);
  CHECK(rig.stages.requests.back().target.line_lift == 0.0F);
}

// After a seek, no subtitles at all any more, even at the following lines. During preroll, the frame on
// screen is still the one from before the seek; the bar that appears (the arrow shows it) asked again for its
// subtitles at the past epoch. subs drops a past-epoch request without answering: each one stayed counted,
// and after kMaxSubtitleRequests no request went out any more.
TEST_CASE("Subtitles: the bar moving during a jump's preroll does not block requests", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  const std::size_t sought = rig.stages.requests.size();
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  rig.session.handle(ring_frame(1, 5'000'000, 1));  // the seek's first frame, without an answer yet
  REQUIRE(rig.stages.requests.back().epoch == 1);

  // The bar slides: its height changes at every round, before the first frame is shown.
  const auto* drawn = reinterpret_cast<const ImDrawData*>(&rig.screen);  // never read by the double
  for (int bottom = 20; bottom <= 120; bottom += 20)
    rig.tick(UiFrame{.draw = drawn, .changed = true, .bottom = bottom});
  for (std::size_t i = sought; i < rig.stages.requests.size(); ++i) {
    INFO("request " << rig.stages.requests[i].pts_us);
    CHECK(rig.stages.requests[i].epoch == 1);  // a request from before the seek would stay unanswered
  }

  // Epoch 1's answers arrive; the next frames still ask for their subtitles.
  for (const subs::RenderRequest& request : std::vector(rig.stages.requests)) {
    if (request.epoch == 1) rig.session.handle(subs::SubtitleFrame{.pts_us = request.pts_us, .epoch = 1});
  }
  for (std::int64_t i = 1; i <= 6; ++i) {
    const std::size_t before = rig.stages.requests.size();
    const std::int64_t pts = 5'000'000 + (i * 41'708);
    rig.session.handle(ring_frame(static_cast<std::uint32_t>(1 + (i % 3)), pts, 1));
    INFO("image " << i);
    REQUIRE(rig.stages.requests.size() == before + 1);
    CHECK(rig.stages.requests.back().pts_us == pts);
    rig.session.handle(subs::SubtitleFrame{.pts_us = pts, .epoch = 1});
    rig.tick();
  }
}

// A sign drawn over a shot ends at the cut, another starts there. The first source of the new shot is shown
// at the vsync before its pts.
TEST_CASE("Subtitles: a source shown at a vsync before its pts takes the lines of its own instant",
          "[app][session]") {
  FrenchUi french;
  constexpr std::int64_t kCutUs = 1'042'000;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 1'000'000));
  RingFrame cut = ring_frame(1, kCutUs - 8'000);
  cut.source_us = kCutUs;
  rig.session.handle(cut);
  REQUIRE(rig.stages.requests.size() == 2);
  CHECK(rig.stages.requests[1].pts_us == kCutUs);
  const auto drawn = [](std::int64_t pts_us) {
    auto atlas = std::make_shared<subs::SubtitleAtlas>();
    atlas->generation = static_cast<std::uint64_t>(pts_us);
    return subs::SubtitleFrame{.pts_us = pts_us, .atlas = std::move(atlas), .rects = {subs::SubtitleRect{}}};
  };
  rig.session.handle(drawn(1'000'000));
  rig.session.handle(drawn(kCutUs));
  rig.tick();
  REQUIRE(rig.screen.shown.back().subtitles_pts == 1'000'000);
  // The vsync before the cut's pts: the picture and its line change together.
  const std::int64_t due_us = kCutUs - 8'000 - rig.session.visible_delay_us();
  rig.clock.value = {.media_us = due_us, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
  rig.tick();
  REQUIRE(rig.screen.shown.back().frame->slot == 1);
  CHECK(rig.screen.shown.back().subtitles_pts == kCutUs);
  CHECK(rig.session.view().position_us == kCutUs);
}

// A line that starts while a sign follows the picture: the answer of its instant holds the sign too.
TEST_CASE("Subtitles: the requests say where the interpolated picture stands", "[app][session]") {
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  CHECK_FALSE(rig.stages.requests.back().between);
  rig.clock.value = {.media_us = 0, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
  RingFrame middle = ring_frame(1, 10'000);
  middle.between = Between{.from_us = 0, .to_us = 40'000, .at = 0.25};
  rig.session.handle(RingFrame(middle));
  CHECK(rig.stages.requests.back().between == middle.between);
  rig.session.handle(subs::SubtitleFrame{.pts_us = 10'000, .epoch = 0, .next_change_us = 70'000});
  rig.tick();
  REQUIRE(rig.stages.requests.back().pts_us == 70'000);
  CHECK(rig.stages.requests.back().between == Between{.from_us = 40'000, .to_us = 80'000, .at = 0.75});
  // Interpolation turned off: two sources in a row, the script's own instants again.
  rig.session.handle(subs::SubtitleFrame{.pts_us = 70'000, .epoch = 0, .next_change_us = 110'000});
  rig.session.handle(ring_frame(2, 40'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 40'000, .epoch = 0});
  rig.session.handle(ring_frame(3, 80'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 80'000, .epoch = 0});
  rig.tick();
  REQUIRE(rig.stages.requests.back().pts_us == 110'000);
  CHECK_FALSE(rig.stages.requests.back().between);
}

TEST_CASE("Subtitles: turned on while paused, the frame on screen requests its own", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  rig.session.set_subtitles(false);
  const std::size_t before = rig.stages.requests.size();
  // An external file chosen while paused: no seek, so nothing else would request the held frame.
  rig.session.set_subtitles(true);
  REQUIRE(rig.stages.requests.size() == before + 1);
  CHECK(rig.stages.requests.back().pts_us == 0);
}

TEST_CASE("Subtitles: a new delay throws away the answers requested with the old one", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.show_first();
  const auto drawn = [](std::int64_t pts_us, std::uint64_t look) {
    auto atlas = std::make_shared<subs::SubtitleAtlas>();
    atlas->generation = look;
    return subs::SubtitleFrame{.pts_us = pts_us, .atlas = std::move(atlas), .rects = {subs::SubtitleRect{}}};
  };
  rig.session.handle(ring_frame(1, 41'000));  // requested with the old delay, not answered yet
  rig.session.set_subtitle_delay(-500'000);
  CHECK(rig.stages.requests.back().pts_us == 0);
  CHECK(rig.stages.requests.back().delay_us == -500'000);
  // The answer owed for 41 ms arrives first: it is out of date, then the one requested again.
  rig.session.handle(drawn(41'000, 1));
  rig.session.handle(drawn(0, 2));
  rig.tick();
  REQUIRE(rig.screen.shown.back().subtitles_pts == 0);
  rig.clock.value = {.media_us = 41'000, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
  rig.tick();
  // Without an answer of its own at the new delay, the next frame keeps the one requested again.
  CHECK(rig.screen.shown.back().subtitles_pts == 0);
}

TEST_CASE("Subtitles: the neighbouring lines are those of the instant on screen", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.session.handle(
      subs::SubtitleFrame{.pts_us = 1'000'000, .previous_line_us = 200'000, .next_line_us = 1'200'000});
  rig.tick();
  // Requested ahead for the next ring frame: just before the next line starts, it already gives the one
  // after.
  rig.session.handle(ring_frame(1, 1'250'000));
  rig.session.handle(
      subs::SubtitleFrame{.pts_us = 1'250'000, .previous_line_us = 1'200'000, .next_line_us = 4'000'000});
  CHECK(rig.session.subtitle_line(1) == 1'200'000);
  CHECK(rig.session.subtitle_line(-1) == 200'000);
}

// The session and a real SubsWorker, without their threads.
struct SubsRig : Rig {
  MainInbox inbox{kMainInboxBounds};
  MainMail mail{inbox, nullptr};
  std::unique_ptr<subs::SubsWorker> worker;
  std::size_t served = 0;

  SubsRig() : Rig(SessionConfig{.subtitles = true, .video_width = 640, .video_height = 360}) {
    auto created = subs::SubsWorker::create({}, mail, [](std::unique_ptr<subs::SubtitleAtlas>) {});
    REQUIRE(created);
    worker = std::move(*created);
    worker->handle(subs::SelectTrack{.id = 1, .source = subs::TextStream{}});
  }
  // Rounds of main, subs answering each request before the next one.
  void rounds(int count) {
    for (int i = 0; i < count; ++i) {
      for (; served < stages.requests.size(); ++served)
        worker->handle(subs::RenderRequest(stages.requests[served]));
      while (auto message = try_take(inbox)) session.handle(std::move(*message));
      tick();
    }
  }
};

// A jump or a delay changed while paused: the track is read after the request went out, and nothing else asks
// for the held frame again.
TEST_CASE("Subtitles: paused, a line that reaches subs after the answer is drawn", "[app][session]") {
  FrenchUi french;
  SubsRig rig;
  rig.session.command(cmd::Pause{});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.session.handle(ring_frame(1, 1'041'000));  // the ring fills while paused
  rig.rounds(3);
  REQUIRE(rig.stages.requests.size() == 2);
  REQUIRE_FALSE(rig.screen.shown.back().subtitles_drawn);

  for (int i = 0; i < 20; ++i) {
    rig.worker->handle(subs::TrackPacket{
        .track = 1, .packet = {.start_us = 500'000 + i, .duration_us = 2'000'000, .data = "Hello"}});
  }
  rig.rounds(3);
  CHECK(rig.screen.shown.back().subtitles_drawn);
  CHECK(rig.screen.shown.back().subtitles_pts == 1'000'000);
  REQUIRE(rig.stages.requests.size() == 3);  // one request for the twenty lines
  CHECK(rig.stages.requests.back().pts_us == 1'000'000);
  rig.rounds(3);
  CHECK(rig.stages.requests.size() == 3);

  rig.session.command(cmd::StepFrame{.direction = 1});  // that frame's answer missed the line too
  rig.rounds(3);
  REQUIRE(rig.stages.requests.size() == 4);
  CHECK(rig.stages.requests.back().pts_us == 1'041'000);
  CHECK(rig.screen.shown.back().subtitles_drawn);
}

// The line reaches subs before the jump's first frame is shown.
TEST_CASE("Subtitles: paused, a late line waits for the frame of the jump", "[app][session]") {
  FrenchUi french;
  SubsRig rig;
  rig.session.command(cmd::Pause{});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.rounds(2);
  rig.session.command(cmd::Seek{.target_us = 5'000'000});
  rig.worker->handle(Flush{1});
  rig.session.handle(ring_frame(1, 5'000'000, 1));
  rig.screen.unwritten = {1};  // still being written by the gpu
  rig.rounds(1);
  rig.worker->handle(subs::TrackPacket{
      .track = 1, .packet = {.start_us = 4'000'000, .duration_us = 2'000'000, .data = "Hello"}});
  rig.rounds(2);
  rig.screen.write(1);
  rig.rounds(3);
  CHECK(rig.screen.shown.back().subtitles_drawn);
  CHECK(rig.screen.shown.back().subtitles_pts == 5'000'000);
}

// An animated line gives every frame an answer of its own, and the ring can deliver the frame after the
// jump's first one before that one is written.
TEST_CASE("Subtitles: paused, a jump over an animated line keeps the lines of both its frames",
          "[app][session]") {
  FrenchUi french;
  SubsRig rig;
  rig.worker->handle(subs::SelectTrack{
      .id = 1, .source = subs::AssStream{.header = std::string(subs::text_track_header())}});
  rig.worker->handle(
      subs::TrackPacket{.track = 1,
                        .packet = {.start_us = 1'000'000,
                                   .duration_us = 8'000'000,
                                   .data = R"(0,0,Default,,0,0,0,,{\move(100,300,540,300)}Move)"}});
  const bool forward = GENERATE(false, true);
  const bool ahead =
      GENERATE(false, true);  // the next frame and its answer come before the first one's write
  CAPTURE(forward, ahead);
  const std::int64_t from_us = forward ? 2'000'000 : 6'000'000;
  rig.session.command(cmd::Pause{});
  rig.session.handle(ring_frame(0, from_us));
  rig.rounds(3);
  REQUIRE(rig.screen.shown.back().subtitles_pts == from_us);
  REQUIRE(rig.screen.shown.back().subtitles_drawn);

  rig.session.command(cmd::Seek{.target_us = 5'000'000, .exact = true});
  rig.worker->handle(Flush{1});
  rig.screen.unwritten = {1};
  rig.session.handle(ring_frame(1, 5'000'000, 1));
  if (ahead) rig.session.handle(ring_frame(2, 5'041'000, 1));
  rig.rounds(2);
  // The frame from before the jump is still on screen, with its own line.
  CHECK(rig.screen.shown.back().frame->pts_us == from_us);
  CHECK(rig.screen.shown.back().subtitles_pts == from_us);

  rig.screen.write(1);
  rig.rounds(1);
  if (!ahead) rig.session.handle(ring_frame(2, 5'041'000, 1));
  for (int i = 0; i < 20; ++i) {
    rig.screen.now_us += 16'667;
    rig.rounds(1);
  }
  CHECK(rig.screen.shown.back().frame->pts_us == 5'000'000);
  CHECK(rig.screen.shown.back().subtitles_pts == 5'000'000);
  CHECK(rig.screen.shown.back().subtitles_drawn);
}

TEST_CASE("Subtitles: a delay changed before the jump's first frame is that of its lines", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  const std::int64_t to_us = GENERATE(1'000'000, 9'000'000);
  CAPTURE(to_us);
  rig.session.command(cmd::Pause{});
  rig.session.handle(ring_frame(0, 5'000'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 5'000'000});
  rig.tick();
  rig.session.command(cmd::Seek{.target_us = to_us, .exact = true});
  rig.screen.unwritten = {1};
  rig.session.handle(ring_frame(1, to_us, 1));
  rig.session.handle(subs::SubtitleFrame{.pts_us = to_us, .epoch = 1});
  rig.session.set_subtitle_delay(-500'000);
  REQUIRE(rig.stages.requests.back().epoch == 1);
  CHECK(rig.stages.requests.back().pts_us == to_us);
  CHECK(rig.stages.requests.back().delay_us == -500'000);
  rig.screen.write(1);
  rig.tick();
  CHECK(rig.screen.shown.back().frame->pts_us == 5'000'000);  // the first frame waits for its lines
  rig.session.handle(subs::SubtitleFrame{.pts_us = to_us, .epoch = 1});
  rig.tick();
  CHECK(rig.screen.shown.back().frame->pts_us == to_us);
  CHECK(rig.screen.shown.back().subtitles_pts == to_us);
}

// Lines are read a second or two ahead of the picture throughout playback: only the frames requested before
// one of them can miss it. The others keep their answers at the next pause, or an animated line would freeze
// when playback resumes.
TEST_CASE("Subtitles: a pause asks nothing again for a frame requested after the line", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  const auto frame = [&rig](std::uint32_t slot, std::int64_t pts_us) {
    rig.session.handle(ring_frame(slot, pts_us));
    rig.session.handle(subs::SubtitleFrame{.pts_us = pts_us});
  };
  const auto play_to = [&rig](std::int64_t media_us) {
    rig.clock.value = {.media_us = media_us, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
    rig.tick();
    REQUIRE(rig.screen.shown.back().frame->pts_us == media_us);
  };
  frame(0, 1'000'000);
  rig.tick();
  frame(1, 1'040'000);
  rig.session.handle(SubtitlesOutdated{});
  frame(2, 1'080'000);
  play_to(1'040'000);
  std::size_t expected = 3;
  SECTION("requested before") {
    ++expected;
  }
  SECTION("requested after") {
    play_to(1'080'000);
  }
  rig.session.command(cmd::Pause{});
  rig.tick();
  rig.tick();
  CHECK(rig.stages.requests.size() == expected);
}

TEST_CASE("Subtitles: the next line learnt while the same image stays on screen", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.subtitles = true, .video_width = 1920, .video_height = 1080});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 1'000'000});
  rig.tick();
  CHECK_FALSE(rig.session.subtitle_line(1));
  rig.session.handle(ring_frame(1, 1'041'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 1'041'000, .next_line_us = 5'000'000});
  rig.clock.value = {.media_us = 1'041'000, .host_us = rig.screen.now_us, .rate = 1.0, .valid = true};
  rig.tick();
  CHECK(rig.session.subtitle_line(1) == 5'000'000);
}

// A container's lines are only read a second or two ahead of the picture: during a silence, the next one is
// unknown when Ctrl+right is pressed.
TEST_CASE("Ctrl+right: an unknown next line is looked for, and the jump follows", "[app][session]") {
  FrenchUi french;
  Rig rig(SessionConfig{.duration_us = 60'000'000, .subtitles = true, .subtitle_delay_us = 250'000});
  rig.session.handle(ring_frame(0, 1'000'000));
  rig.session.handle(subs::SubtitleFrame{.pts_us = 1'000'000});
  rig.session.command(cmd::Pause{});
  rig.tick();
  const auto jumped = [&rig] {
    return std::ranges::any_of(rig.stages.log,
                               [](const std::string& line) { return line.starts_with("seek"); });
  };

  SECTION("found") {
    rig.session.command(cmd::SubtitleSeek{.direction = 1});
    CHECK(rig.stages.log.back() == "next line 1000000 250000");
    rig.tick();
    CHECK_FALSE(jumped());
    rig.session.handle(subs::SubtitleFrame{.pts_us = 1'000'000, .next_line_us = 40'000'000});
    rig.tick();
    CHECK(jumped());
    CHECK(rig.session.view().position_us >= 40'000'000);
  }
  SECTION("found too late: no surprise jump") {
    rig.session.command(cmd::SubtitleSeek{.direction = 1});
    rig.screen.now_us += kNextLineWaitUs + 1;
    rig.tick();
    rig.session.handle(subs::SubtitleFrame{.pts_us = 1'000'000, .next_line_us = 40'000'000});
    rig.tick();
    CHECK_FALSE(jumped());
  }
  SECTION("another jump replaces it") {
    rig.session.command(cmd::SubtitleSeek{.direction = 1});
    rig.session.command(cmd::Seek{.target_us = 10'000'000});
    rig.session.handle(ring_frame(1, 10'000'000, 1));
    rig.session.handle(subs::SubtitleFrame{.pts_us = 10'000'000, .epoch = 1, .next_line_us = 40'000'000});
    rig.tick();
    rig.tick();
    CHECK(rig.session.view().position_us == 10'000'000);
  }
  SECTION("nothing to look for backward") {
    rig.session.command(cmd::SubtitleSeek{.direction = -1});
    CHECK(std::ranges::none_of(rig.stages.log,
                               [](const std::string& line) { return line.starts_with("next line"); }));
  }
}

}  // namespace kirari::app::play
