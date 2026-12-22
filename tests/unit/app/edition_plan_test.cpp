// An ordered Matroska edition played in its order, by jumps from one part to the next.
#include "app/play/session/edition_plan.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/session/session.h"
#include "doubles.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

// A recap to skip: the edition plays 2 to 3 s, then 0 to 1 s, then 5 to 6 s and 6 to 8 s which extends it.
const std::vector<PlayPart> kParts{{.start_us = 2'000'000, .end_us = 3'000'000},
                                   {.start_us = 0, .end_us = 1'000'000},
                                   {.start_us = 5'000'000, .end_us = 6'000'000},
                                   {.start_us = 6'000'000, .end_us = 8'000'000}};

std::int64_t jump_of(const EditionPlan::Step& step) {
  const auto* jump = std::get_if<EditionPlan::Jump>(&step);
  REQUIRE(jump != nullptr);
  return jump->to_us;
}

bool nothing(const EditionPlan::Step& step) {
  return std::holds_alternative<std::monostate>(step);
}

}  // namespace

TEST_CASE("Ordered edition: the parts in the edition's order, then the end", "[app][chapters]") {
  EditionPlan plan(kParts);
  REQUIRE(plan.active());
  CHECK(jump_of(plan.shown(0, 40'000)) == 2'000'000);  // the file starts before the first part
  CHECK(nothing(plan.shown(0, 40'000)));               // once, while waiting for the jump's frame
  CHECK(nothing(plan.shown(2'000'000, 40'000)));
  CHECK(nothing(plan.shown(2'920'000, 40'000)));
  CHECK(jump_of(plan.shown(2'960'000, 40'000)) == 0);  // the next frame would leave the part
  CHECK(nothing(plan.shown(0, 40'000)));
  CHECK(jump_of(plan.shown(960'000, 40'000)) == 5'000'000);
  CHECK(nothing(plan.shown(5'000'000, 40'000)));
  CHECK(nothing(plan.shown(5'960'000, 40'000)));  // 6 to 8 s extends 5 to 6 s: no seek
  CHECK(nothing(plan.shown(6'000'000, 40'000)));
  CHECK(std::holds_alternative<EditionPlan::End>(plan.shown(7'960'000, 40'000)));
}

TEST_CASE("Ordered edition: a seek goes into the part that contains its target, or to the next",
          "[app][chapters]") {
  EditionPlan plan(kParts);
  CHECK(plan.seek(500'000) == 500'000);  // in the second part
  CHECK(nothing(plan.shown(500'000, 40'000)));
  CHECK(jump_of(plan.shown(960'000, 40'000)) == 5'000'000);
  CHECK(plan.seek(4'000'000) == 5'000'000);           // outside the edition: the next part in the file
  CHECK_FALSE(plan.seek(9'000'000).has_value());      // after the last one: end
  CHECK(EditionPlan().seek(9'000'000) == 9'000'000);  // without an ordered edition: the file
  CHECK(nothing(EditionPlan().shown(9'000'000, 40'000)));
}

TEST_CASE("Ordered edition: a last frame rounded to the millisecond still leaves the part",
          "[app][chapters]") {
  EditionPlan plan({{.start_us = 0, .end_us = 1'000'000}, {.start_us = 5'000'000}});
  CHECK(nothing(plan.shown(0, 41'708)));
  CHECK(nothing(plan.shown(917'000, 41'708)));
  // 958 291 + 41 708 falls 1 µs short of the end: still the part's last frame, not one more to show.
  CHECK(jump_of(plan.shown(958'291, 41'708)) == 5'000'000);
}

TEST_CASE("Ordered edition: a part up to the end of the file ends with it", "[app][chapters]") {
  EditionPlan plan({{.start_us = 1'000'000, .end_us = 2'000'000}, {.start_us = 0}});
  CHECK(jump_of(plan.shown(0, 0)) == 1'000'000);
  CHECK(nothing(plan.shown(1'000'000, 0)));
  CHECK(jump_of(plan.shown(2'000'000, 0)) == 0);
  CHECK(nothing(plan.shown(0, 0)));
  CHECK(nothing(plan.shown(60'000'000, 0)));  // the end of the stream ends playback
}

TEST_CASE("Ordered edition: the session jumps to the start of the edition and ends after the last part",
          "[app][chapters][session]") {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session(SessionConfig{.duration_us = 10'000'000, .parts = kParts}, stages, screen, clock);
  session.begin(0);
  session.handle(ring_frame(0, 0));
  REQUIRE(session.tick(screen.now_us));
  CHECK(std::ranges::contains(stages.log, std::string("seek 2000000")));
  CHECK(session.epoch() == 1);
  session.handle(ring_frame(1, 2'000'000, 1));
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(screen.shown.back().frame);
  CHECK(screen.shown.back().frame->pts_us == 2'000'000);
  CHECK(session.epoch() == 1);  // inside the part: no jump
  CHECK_FALSE(session.finished());
  session.command(cmd::Seek{.target_us = 9'000'000});  // after the last part
  CHECK(session.finished());
}

// --- In the session ---

namespace {

constexpr std::int64_t kSourceUs = 41'708;
constexpr std::int64_t kSmoothUs = 8'342;  // the output's period with interpolation, on a 120 Hz screen

struct Periods final : StatsSource {
  explicit Periods(std::int64_t output) : output_us(output) {}
  std::int64_t output_us;
  std::optional<std::string> rife() const override { return std::nullopt; }
  std::optional<std::string> memory() override { return std::nullopt; }
  std::int64_t output_period_us() const override { return output_us; }
  std::int64_t source_period_us() const override { return kSourceUs; }
};

// A session on an edition, the frames received before their time and the clock at the pace of the rounds.
struct EditionRig {
  Periods periods;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;
  std::uint32_t slot = 0;

  EditionRig(std::vector<PlayPart> parts, std::int64_t output_us, std::int64_t duration_us = 10'000'000)
      : periods(output_us),
        session(SessionConfig{.duration_us = duration_us,
                              .parts = std::move(parts),
                              .display_period_us = 8'333,
                              .extra = &periods},
                stages, screen, clock) {
    screen.period_us = 0;
  }
  void receive(std::initializer_list<std::int64_t> pts) {
    for (const std::int64_t pts_us : pts) session.handle(ring_frame(slot++, pts_us, session.epoch()));
  }
  // The clock runs from from_us to to_us; stops at a jump or at the end.
  void play(std::int64_t from_us, std::int64_t to_us) {
    const std::uint32_t epoch = session.epoch();
    for (std::int64_t media = from_us; media <= to_us; media += 4'000, screen.now_us += 4'000) {
      clock.value = {.media_us = media, .host_us = screen.now_us, .rate = 1.0, .epoch = epoch, .valid = true};
      REQUIRE(session.tick(screen.now_us));
      if (session.epoch() != epoch || session.finished()) return;
    }
  }
  std::int64_t last_shown() const { return screen.shown.back().frame->pts_us; }
  bool sought(std::string_view seek) const { return std::ranges::contains(stages.log, seek); }
};

// 24 frames, then a scene the edition leaves out.
const std::vector<PlayPart> kCut{{.start_us = 0, .end_us = 1'001'000},
                                 {.start_us = 5'005'000, .end_us = 6'006'000}};

}  // namespace

TEST_CASE("Ordered edition: no frame past the end of a part is shown", "[app][chapters][session]") {
  const std::int64_t output_us = GENERATE(kSourceUs, kSmoothUs);
  CAPTURE(output_us);
  EditionRig rig(kCut, output_us);
  rig.receive({875'875, 917'583});
  std::int64_t last_us = 959'291;
  SECTION("the part's last frame is there") {
    rig.receive({959'291});
  }
  SECTION("it leaves on the vsync before its pts") {
    RingFrame last = ring_frame(rig.slot++, 959'291 - 4'000);
    last.source_us = 959'291;
    rig.session.handle(last);
    last_us = last.pts_us;
  }
  SECTION("it never came, the chain was late") {
    last_us = 917'583;
  }
  rig.receive({1'001'000, 1'042'708});
  rig.play(875'875, 1'200'000);
  CHECK(rig.last_shown() == last_us);
  CHECK(rig.sought("seek 5005000"));
}

TEST_CASE("Ordered edition: a part that extends the one before goes on without its last frame",
          "[app][chapters][session]") {
  EditionRig rig({{.start_us = 0, .end_us = 1'001'000}, {.start_us = 1'001'000, .end_us = 2'002'000}},
                 kSmoothUs);
  rig.receive({917'583, 1'001'000, 1'042'708});
  rig.play(917'583, 1'060'000);
  CHECK(rig.last_shown() == 1'042'708);
  CHECK(rig.session.epoch() == 0);
}

TEST_CASE("Ordered edition: a jump onto the frame a part starts in is not made again",
          "[app][chapters][session]") {
  EditionRig rig({{.start_us = 0, .end_us = 1'001'000}, {.start_us = 5'020'000, .end_us = 6'006'000}},
                 kSmoothUs);
  rig.session.command(cmd::Seek{.target_us = 5'020'000, .exact = true});
  rig.receive({5'005'000, 5'046'708});
  rig.play(5'005'000, 5'060'000);
  CHECK(rig.session.epoch() == 1);
  CHECK(rig.last_shown() == 5'046'708);
}

TEST_CASE("Ordered edition: the end of the file leads to the next part", "[app][chapters][session]") {
  constexpr std::int64_t kVideoEndUs = 1'084'417;
  const std::int64_t output_us = GENERATE(kSourceUs, kSmoothUs);
  std::int64_t part_end_us = kVideoEndUs;
  std::int64_t duration_us = kVideoEndUs;
  std::int64_t jump_us = 1'042'708;  // where the jump is expected, at the earliest
  SECTION("a part that ends with the video") {}
  SECTION("a part that ends after it, with the sound") {
    part_end_us = duration_us = jump_us = 3'150'000;
  }
  SECTION("a part that announces more than the file holds") {
    part_end_us = duration_us = 60'000'000;
  }
  EditionRig rig({{.start_us = 500'000, .end_us = part_end_us}, {.start_us = 0, .end_us = 500'000}},
                 output_us, duration_us);
  CAPTURE(output_us, part_end_us);
  rig.receive({500'000, 959'291, 1'001'000, 1'042'708});
  rig.session.handle(StreamEnded{.epoch = 0, .read = {.played_us = kVideoEndUs, .all_us = kVideoEndUs}});
  rig.play(500'000, 5'000'000);
  CHECK(rig.clock.value.media_us + rig.session.visible_delay_us() + kSmoothUs >= jump_us);
  CHECK(rig.last_shown() == 1'042'708);
  CHECK(rig.sought("seek 0"));
  CHECK_FALSE(rig.session.finished());

  // The last part ends the edition, not the file.
  rig.receive({0, 416'667, 458'333, 500'000});
  rig.play(0, 5'000'000);
  CHECK(rig.last_shown() == 458'333);
  CHECK(rig.session.played_out());
}

}  // namespace kirari::app::play
